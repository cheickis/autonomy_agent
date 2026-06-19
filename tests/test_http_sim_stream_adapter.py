# tests/test_http_sim_stream_adapter.py
#
# Exercises adapters/http_sim_stream_adapter.py against a REAL local server
# (stdlib http.server, no FastAPI needed) in all three new combinations:
#   - poll + inline base64        (parity with the original adapter)
#   - stream (SSE) + inline base64 (background thread fills the slot)
#   - poll + image_endpoint        (raw JPEG bytes from a separate endpoint)

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from adapters.http_sim_stream_adapter import HttpSimStreamAdapter


def _jpeg(color_bgr=(0, 200, 0)) -> bytes:
    img = np.full((48, 64, 3), color_bgr, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class FakeStreamServer:
    """Pattern-A server with /feed/stream (SSE) and /feed/frame (bytes)."""

    def __init__(self) -> None:
        self.observation_id = 0
        self.commands_received: list[dict] = []
        state = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def _json(self, code: int, payload) -> None:
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path.startswith("/health"):
                    self._json(200, {"status": "ok"})
                elif self.path.startswith("/feed/observations"):
                    state.observation_id += 1
                    obs = {
                        "observation_id": state.observation_id,
                        "step": state.observation_id,
                        "speed": 1.5,
                        "frame": base64.b64encode(_jpeg()).decode(),
                    }
                    self._json(200, {"observations": [obs]})
                elif self.path.startswith("/feed/frame"):
                    body = _jpeg(color_bgr=(0, 0, 200))
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/feed/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for _ in range(5):
                        state.observation_id += 1
                        obs = {
                            "observation_id": state.observation_id,
                            "step": state.observation_id,
                            "speed": 2.0,
                            "frame": base64.b64encode(_jpeg()).decode(),
                        }
                        envelope = {"event": "observation", "data": json.dumps(obs)}
                        self.wfile.write(f"data: {json.dumps(envelope)}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.01)
                elif self.path.startswith("/scores/me"):
                    self._json(200, {"active": True, "completed": False,
                                     "failed": False, "reason": "running"})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path.startswith("/submissions/command"):
                    state.commands_received.append(payload)
                    self._json(200, {"accepted": True})
                else:
                    self._json(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def server():
    s = FakeStreamServer()
    yield s
    s.stop()


def _cfg(server, **over):
    http_sim = {
        "base_url": f"http://127.0.0.1:{server.port}",
        "api_key": "test-key",
        "timeout_seconds": 2.0,
        "max_retries": 2,
        "backoff_seconds": 0.01,
    }
    http_sim.update(over)
    return {"http_sim": http_sim}


def test_poll_inline_parity(server):
    adapter = HttpSimStreamAdapter(config=_cfg(server))
    frame = adapter.get_frame()
    assert isinstance(frame, np.ndarray) and frame.ndim == 3
    telemetry = adapter.get_telemetry()
    assert telemetry["adapter"] == "http_sim_stream"
    assert telemetry["speed"] == 1.5
    adapter.send_command(0.5, 0.0, 0.0)
    assert server.commands_received[-1]["throttle"] == 0.5
    adapter.close()


def test_image_endpoint_mode(server):
    adapter = HttpSimStreamAdapter(
        config=_cfg(server, frame_mode="image_endpoint")
    )
    frame = adapter.get_frame()  # bytes come from /feed/frame, not the JSON
    assert isinstance(frame, np.ndarray) and frame.shape[2] == 3
    adapter.close()


def test_stream_mode_fills_slot(server):
    adapter = HttpSimStreamAdapter(config=_cfg(server, feed_mode="stream"))
    # The background SSE thread needs a moment to receive the first event.
    deadline = time.monotonic() + 3.0
    speed = 0.0
    while time.monotonic() < deadline:
        speed = adapter.get_telemetry()["speed"]
        if speed == 2.0:
            break
        time.sleep(0.02)
    assert speed == 2.0  # came from the stream, not a poll
    frame = adapter.get_frame()
    assert isinstance(frame, np.ndarray) and frame.ndim == 3
    adapter.close()
