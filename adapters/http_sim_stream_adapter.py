# adapters/http_sim_stream_adapter.py
#
# Drop-in superset of adapters/http_sim_adapter.py that adds the two feed
# surprises the judge's real API is most likely to spring on event day:
#
#   1. A streaming (SSE) video feed instead of a snapshot poll.
#   2. Frames delivered as raw image bytes from a dedicated endpoint instead
#      of base64-inside-JSON (JSON-base64 at video rates is heavy).
#
# It is a SEPARATE file on purpose: your existing http_sim_adapter.py keeps
# working untouched. Point --adapter at this one (or have event_adapter.py
# select it) only if the spec turns out to need streaming / byte frames.
#
# Same runtime contract as every other adapter:
#     get_frame() / get_telemetry() / send_command(t, s, b) / get_mission_status()

from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any

import numpy as np
import requests

from agent.frame_utils import blank_frame, normalize_frame


class HttpSimStreamAdapter:
    """
    Adapter for a central hackathon sim server (FastAPI dialect modelled on
    Haxerus/find-my-force): X-API-Key auth, /health, a polling OR streaming
    feed, POST submissions, /scores/me.

    Every endpoint path and JSON key is config-driven so on event day you edit
    config (not this file) to match their CHALLENGE.md.

    Feed transport (config `http_sim.feed_mode`):
        poll   - GET /feed/observations?since=&limit= each step (default;
                 identical behaviour to http_sim_adapter.py).
        stream - hold an open SSE connection to /feed/stream in a background
                 thread; the control loop reads the latest observation from a
                 shared slot and never blocks on the network. Use for a live
                 video feed.

    Frame transport (config `http_sim.frame_mode`):
        inline_base64  - frame is a base64 image string in the observation JSON
                         (default).
        image_endpoint - observation carries only metadata; the frame is
                         fetched as raw image bytes from `endpoints.frame`.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        c = self.config.get("http_sim", {}) or {}

        self.base_url = str(c.get("base_url", "http://localhost:8000")).rstrip("/")
        self.api_key = str(c.get("api_key", ""))
        self.timeout = float(c.get("timeout_seconds", 5.0))
        self.max_retries = int(c.get("max_retries", 3))
        self.backoff_seconds = float(c.get("backoff_seconds", 0.5))

        self.feed_mode = str(c.get("feed_mode", "poll")).lower()        # poll | stream
        self.frame_mode = str(c.get("frame_mode", "inline_base64")).lower()
        # inline_base64 | image_endpoint

        ep = c.get("endpoints", {}) or {}
        self.health_path = ep.get("health", "/health")
        self.feed_path = ep.get("feed", "/feed/observations")
        self.stream_path = ep.get("stream", "/feed/stream")
        self.frame_path = ep.get("frame", "/feed/frame")
        self.command_path = ep.get("command", "/submissions/command")
        self.status_path = ep.get("status", "/scores/me")

        keys = c.get("keys", {}) or {}
        self.list_key = keys.get("observations_list", "observations")
        self.cursor_key = keys.get("cursor", "observation_id")
        self.frame_key = keys.get("frame", "frame")           # base64 image field
        self.step_key = keys.get("step", "step")
        self.speed_key = keys.get("speed", "speed")
        # find-my-force wraps each SSE event as
        # {"event": "observation", "data": "<json string>"}. If the real server
        # sends the observation object directly on the data line, set this to ""
        # in config and it is parsed as-is.
        self.stream_data_key = keys.get("stream_data", "data")

        self.image_width = int(c.get("image_width", 640))
        self.image_height = int(c.get("image_height", 480))

        self.session = requests.Session()
        if self.api_key:
            self.session.headers["X-API-Key"] = self.api_key

        self.command_fail_threshold = int(c.get("command_fail_threshold", 5))

        self.step = 0
        self._cursor: str | None = None
        self._latest_obs: dict[str, Any] = {}
        self._failed = False
        self._fail_reason: str | None = None
        self._command_failures = 0
        self._polled_this_step = False

        # Shared with the streaming thread; uncontended in poll mode.
        self._obs_lock = threading.Lock()
        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None

        self._health_check()

        if self.feed_mode == "stream":
            self._start_stream()

    # ---- plumbing ---------------------------------------------------------

    def _health_check(self) -> None:
        try:
            r = self.session.get(self.base_url + self.health_path, timeout=self.timeout)
            r.raise_for_status()
            print(f"[http_sim_stream] connected: {self.base_url} health={r.status_code}")
        except Exception as exc:
            print(
                f"[http_sim_stream] HEALTH CHECK FAILED for "
                f"{self.base_url}{self.health_path}: {exc!r}. "
                f"Check base_url, api_key, server status."
            )

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Returns parsed JSON (dict OR list) on success, None on failure."""
        url = self.base_url + path
        for attempt in range(self.max_retries):
            try:
                r = self.session.request(method, url, timeout=self.timeout, **kwargs)
                if r.status_code == 429:  # rate limited
                    time.sleep(self.backoff_seconds * (attempt + 1))
                    continue
                r.raise_for_status()
                return r.json()
            except requests.RequestException as exc:
                if attempt == self.max_retries - 1:
                    print(f"[http_sim_stream] {method} {path} failed after retries: {exc!r}")
                    return None
                time.sleep(self.backoff_seconds * (attempt + 1))
        return None

    def _request_bytes(self, path: str, **kwargs: Any) -> bytes | None:
        """GET raw bytes (for the image_endpoint frame transport)."""
        url = self.base_url + path
        for attempt in range(self.max_retries):
            try:
                r = self.session.get(url, timeout=self.timeout, **kwargs)
                if r.status_code == 429:
                    time.sleep(self.backoff_seconds * (attempt + 1))
                    continue
                r.raise_for_status()
                return r.content
            except requests.RequestException as exc:
                if attempt == self.max_retries - 1:
                    print(f"[http_sim_stream] GET {path} (bytes) failed after retries: {exc!r}")
                    return None
                time.sleep(self.backoff_seconds * (attempt + 1))
        return None

    def _store_obs(self, obs: dict[str, Any]) -> None:
        with self._obs_lock:
            self._latest_obs = obs
            cursor = obs.get(self.cursor_key)
            if cursor is not None:
                self._cursor = str(cursor)
            self._polled_this_step = True

    def _read_obs(self) -> dict[str, Any]:
        with self._obs_lock:
            return dict(self._latest_obs)

    def _poll_feed(self) -> None:
        """Cursor-based poll; keeps the newest observation."""
        params: dict[str, Any] = {"limit": 50}
        if self._cursor is not None:
            params["since"] = self._cursor

        data = self._request("GET", self.feed_path, params=params)
        if not data:
            return

        # Three legal shapes:
        #   {"observations": [...]}   wrapped list
        #   [...]                     bare array
        #   {...}                     single observation object
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get(self.list_key)
            if items is None:
                items = [data]
            elif not isinstance(items, list):
                items = [items]
        else:
            return

        items = [item for item in items if isinstance(item, dict)]
        if not items:
            return

        self._store_obs(items[-1])

    # ---- streaming transport ----------------------------------------------

    def _start_stream(self) -> None:
        self._stream_thread = threading.Thread(
            target=self._stream_loop,
            name="http_sim_sse",
            daemon=True,
        )
        self._stream_thread.start()
        print(f"[http_sim_stream] streaming feed from {self.base_url}{self.stream_path}")

    def _parse_sse_obs(self, data_line: str) -> dict[str, Any] | None:
        """
        Turn one SSE `data:` payload into an observation dict. Handles both:
          - the observation object directly: {"observation_id": 1, ...}
          - an envelope: {"event": "observation", "data": "<json string>"}
        """
        data_line = data_line.strip()
        if not data_line:
            return None
        try:
            parsed = json.loads(data_line)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None

        inner = parsed.get(self.stream_data_key) if self.stream_data_key else None
        if inner is not None:
            if isinstance(inner, str):
                if not inner.strip():
                    return None
                try:
                    inner = json.loads(inner)
                except json.JSONDecodeError:
                    return None
            return inner if isinstance(inner, dict) else None

        return parsed

    def _stream_loop(self) -> None:
        """Hold an open SSE connection, refilling the slot. Reconnects on drop."""
        url = self.base_url + self.stream_path
        while not self._stream_stop.is_set():
            try:
                # No read timeout on the body: SSE is meant to stay open.
                with self.session.get(
                    url, stream=True, timeout=(self.timeout, None)
                ) as r:
                    r.raise_for_status()
                    for raw_line in r.iter_lines(decode_unicode=True):
                        if self._stream_stop.is_set():
                            return
                        if not raw_line or raw_line.startswith(":"):
                            continue  # blank line or SSE comment/keepalive
                        if raw_line.startswith("data:"):
                            obs = self._parse_sse_obs(raw_line[len("data:"):])
                            if obs is not None:
                                self._store_obs(obs)
            except requests.RequestException as exc:
                if self._stream_stop.is_set():
                    return
                print(f"[http_sim_stream] SSE disconnected, reconnecting: {exc!r}")
                time.sleep(self.backoff_seconds)

    # ---- frame decoding ----------------------------------------------------

    def _decode_inline_frame(self, obs: dict[str, Any]) -> np.ndarray:
        raw = obs.get(self.frame_key)
        frame_bytes: bytes | None = None
        if isinstance(raw, str) and raw:
            try:
                frame_bytes = base64.b64decode(raw)
            except Exception:
                frame_bytes = None
        elif isinstance(raw, (bytes, bytearray)):
            frame_bytes = bytes(raw)

        if frame_bytes is None:
            return blank_frame(width=self.image_width, height=self.image_height)
        return normalize_frame(
            frame=frame_bytes, width=self.image_width, height=self.image_height
        )

    def _fetch_endpoint_frame(self, obs: dict[str, Any]) -> np.ndarray:
        params: dict[str, Any] = {}
        cursor = obs.get(self.cursor_key)
        if cursor is not None:
            params[self.cursor_key] = cursor  # harmless if the server ignores it
        frame_bytes = self._request_bytes(self.frame_path, params=params or None)
        if not frame_bytes:
            return blank_frame(width=self.image_width, height=self.image_height)
        return normalize_frame(
            frame=frame_bytes, width=self.image_width, height=self.image_height
        )

    # ---- runtime contract --------------------------------------------------

    def get_frame(self) -> np.ndarray:
        if self.feed_mode != "stream":
            self._poll_feed()
        obs = self._read_obs()
        if self.frame_mode == "image_endpoint":
            return self._fetch_endpoint_frame(obs)
        return self._decode_inline_frame(obs)

    def get_telemetry(self) -> dict[str, Any]:
        if self.feed_mode != "stream" and not self._polled_this_step:
            self._poll_feed()

        obs = self._read_obs()

        try:
            step = int(obs.get(self.step_key, self.step))
        except (TypeError, ValueError):
            step = self.step
        self.step = max(self.step, step)

        try:
            speed = float(obs.get(self.speed_key, 0.0) or 0.0)
        except (TypeError, ValueError):
            speed = 0.0

        telemetry = dict(obs)
        telemetry.pop(self.frame_key, None)  # never carry the image into logs
        telemetry.update(
            {
                "step": self.step,
                "speed": speed,
                "cue": "unknown",          # real perception must come from pixels
                "scenario": "hackathon_http_stream",
                "adapter": "http_sim_stream",
            }
        )
        return telemetry

    def send_command(self, throttle: float, steering: float, brake: float) -> None:
        payload = {
            "throttle": float(max(0.0, min(1.0, throttle))),
            "steering": float(max(-1.0, min(1.0, steering))),
            "brake": float(max(0.0, min(1.0, brake))),
            "step": self.step,
        }
        result = self._request("POST", self.command_path, json=payload)
        if result is None:
            self._command_failures += 1
            self._fail_reason = f"command_post_failed_x{self._command_failures}"
            if self._command_failures >= self.command_fail_threshold:
                self._failed = True
        else:
            self._command_failures = 0
        self.step += 1
        with self._obs_lock:
            self._polled_this_step = False

    def get_mission_status(self) -> dict[str, Any]:
        if self._failed:
            return {
                "active": False,
                "completed": False,
                "failed": True,
                "reason": self._fail_reason or "unknown",
            }

        data = self._request("GET", self.status_path)
        if data is None:
            return {
                "active": True,
                "completed": False,
                "failed": False,
                "reason": "status_unreachable",
            }

        active = bool(data.get("active", True))
        completed = bool(data.get("completed", False))
        failed = bool(data.get("failed", False))
        if completed or failed:
            active = False

        return {
            "active": active,
            "completed": completed,
            "failed": failed,
            "reason": data.get("reason", "running"),
        }

    def close(self) -> None:
        self._stream_stop.set()
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=2.0)
        self.session.close()
