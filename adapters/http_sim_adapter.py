# adapters/http_sim_adapter.py

from __future__ import annotations

import base64
import time
from typing import Any

import numpy as np
import requests

from agent.frame_utils import blank_frame, normalize_frame


class HttpSimAdapter:
    """
    Adapter for a central hackathon simulation server (the organizers'
    Vancouver/Ottawa dialect): FastAPI on port 8000, X-API-Key auth, polling
    feed, POST submissions, /health, /scores/me.

    Every endpoint path and JSON key is config-driven so that on event day you
    edit config/http_sim.yaml to match their CHALLENGE.md, not this file.

    Runtime contract (same as every other adapter):
        get_frame() / get_telemetry() / send_command(t, s, b) / get_mission_status()
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        c = self.config.get("http_sim", {}) or {}

        self.base_url = str(c.get("base_url", "http://localhost:8000")).rstrip("/")
        self.api_key = str(c.get("api_key", ""))
        self.timeout = float(c.get("timeout_seconds", 5.0))
        self.max_retries = int(c.get("max_retries", 3))
        self.backoff_seconds = float(c.get("backoff_seconds", 0.5))

        ep = c.get("endpoints", {}) or {}
        self.health_path = ep.get("health", "/health")
        self.feed_path = ep.get("feed", "/feed/observations")
        self.command_path = ep.get("command", "/submissions/command")
        self.status_path = ep.get("status", "/scores/me")

        keys = c.get("keys", {}) or {}
        self.list_key = keys.get("observations_list", "observations")
        self.cursor_key = keys.get("cursor", "observation_id")
        self.frame_key = keys.get("frame", "frame")           # base64 image field
        self.step_key = keys.get("step", "step")
        self.speed_key = keys.get("speed", "speed")

        self.image_width = int(c.get("image_width", 640))
        self.image_height = int(c.get("image_height", 480))

        self.session = requests.Session()
        if self.api_key:
            self.session.headers["X-API-Key"] = self.api_key

        # Consecutive command-POST failures before declaring mission failure.
        self.command_fail_threshold = int(c.get("command_fail_threshold", 5))

        self.step = 0
        self._cursor: str | None = None
        self._latest_obs: dict[str, Any] = {}
        self._failed = False
        self._fail_reason: str | None = None
        self._command_failures = 0
        self._polled_this_step = False

        self._health_check()

    # ---- plumbing ---------------------------------------------------------

    def _health_check(self) -> None:
        try:
            r = self.session.get(self.base_url + self.health_path, timeout=self.timeout)
            r.raise_for_status()
            print(f"[http_sim] connected: {self.base_url} health={r.status_code}")
        except Exception as exc:
            # Loud and specific: this is the #1 event-day failure mode.
            print(
                f"[http_sim] HEALTH CHECK FAILED for {self.base_url}{self.health_path}: "
                f"{exc!r}. Check base_url, api_key, server status."
            )

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Returns parsed JSON (dict OR list) on success, None on failure."""
        url = self.base_url + path
        for attempt in range(self.max_retries):
            try:
                r = self.session.request(method, url, timeout=self.timeout, **kwargs)

                if r.status_code == 429:  # rate limited: back off and retry
                    time.sleep(self.backoff_seconds * (attempt + 1))
                    continue

                r.raise_for_status()
                return r.json()

            except requests.RequestException as exc:
                if attempt == self.max_retries - 1:
                    print(f"[http_sim] {method} {path} failed after retries: {exc!r}")
                    return None
                time.sleep(self.backoff_seconds * (attempt + 1))

        return None

    def _poll_feed(self) -> None:
        """Cursor-based poll; keeps the newest observation."""
        params: dict[str, Any] = {"limit": 50}
        if self._cursor is not None:
            params["since"] = self._cursor

        data = self._request("GET", self.feed_path, params=params)
        if not data:
            return

        # BUG FIX: the feed may legally return three shapes and the old code
        # crashed on the bare array (list.get does not exist):
        #   {"observations": [...]}   wrapped list (Vancouver dialect)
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

        self._latest_obs = items[-1]
        cursor = self._latest_obs.get(self.cursor_key)
        if cursor is not None:
            self._cursor = str(cursor)
        self._polled_this_step = True

    # ---- runtime contract --------------------------------------------------

    def get_frame(self) -> np.ndarray:
        self._poll_feed()

        raw = self._latest_obs.get(self.frame_key)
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
            frame=frame_bytes,
            width=self.image_width,
            height=self.image_height,
        )

    def get_telemetry(self) -> dict[str, Any]:
        # BUG FIX: telemetry only refreshed when get_frame polled. The main
        # loop calls get_frame first each step, but a caller that reads
        # telemetry alone (tools, tests, future loops) got stale data forever.
        # Poll at most once per step.
        if not self._polled_this_step:
            self._poll_feed()

        obs = dict(self._latest_obs)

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
                "scenario": "hackathon_http",
                "adapter": "http_sim",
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
            # BUG FIX: this used to set only _fail_reason, never _failed, so
            # the failure branch in get_mission_status was dead code and the
            # agent would run forever against a server ignoring its commands.
            # One transient blip should not kill the mission, so we fail only
            # after N CONSECUTIVE post failures (each already retried
            # max_retries times inside _request).
            self._command_failures += 1
            self._fail_reason = (
                f"command_post_failed_x{self._command_failures}"
            )
            if self._command_failures >= self.command_fail_threshold:
                self._failed = True
        else:
            self._command_failures = 0
        self.step += 1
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
            # Server unreachable is not instant mission failure; agent keeps
            # trying while its safety behavior holds.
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
        self.session.close()
