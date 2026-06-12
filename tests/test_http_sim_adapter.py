# tests/test_http_sim_adapter.py
# Runs HttpSimAdapter against a REAL local HTTP server (stdlib http.server)
# that mimics the organizers' Pattern A dialect, with failure injection.
# Covers the three fixed bugs: dead _failed branch, bare-array feed crash,
# stale telemetry without get_frame.

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from adapters.http_sim_adapter import HttpSimAdapter


class FakeOrganizerServer:
    """Controllable Pattern-A-style sim server."""

    def __init__(self) -> None:
        self.feed_shape = "wrapped"   # wrapped | bare_array | single_object
        self.fail_commands = False
        self.observation_id = 0
        self.commands_received: list[dict] = []

        state = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, code: int, payload) -> None:
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path.startswith("/health"):
                    self._send(200, {"status": "ok"})
                elif self.path.startswith("/feed/observations"):
                    state.observation_id += 1
                    obs = {
                        "observation_id": state.observation_id,
                        "step": state.observation_id,
                        "speed": 1.5,
                        "frame": "",
                    }
                    if state.feed_shape == "wrapped":
                        self._send(200, {"observations": [obs]})
                    elif state.feed_shape == "bare_array":
                        self._send(200, [obs])
                    else:
                        self._send(200, obs)
                elif self.path.startswith("/scores/me"):
                    self._send(200, {"active": True, "completed": False,
                                     "failed": False, "reason": "running"})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path.startswith("/submissions/command"):
                    if state.fail_commands:
                        self._send(500, {"error": "injected failure"})
                    else:
                        state.commands_received.append(payload)
                        self._send(200, {"accepted": True})
                else:
                    self._send(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, daemon=True
        )
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def server():
    s = FakeOrganizerServer()
    yield s
    s.stop()


def make_adapter(server: FakeOrganizerServer) -> HttpSimAdapter:
    config = {
        "http_sim": {
            "base_url": f"http://127.0.0.1:{server.port}",
            "api_key": "test-key",
            "timeout_seconds": 2.0,
            "max_retries": 2,
            "backoff_seconds": 0.01,
            "command_fail_threshold": 3,
        }
    }
    return HttpSimAdapter(config=config)


def test_happy_path_wrapped_feed(server):
    adapter = make_adapter(server)
    adapter.get_frame()
    telemetry = adapter.get_telemetry()
    assert telemetry["adapter"] == "http_sim"
    assert telemetry["speed"] == 1.5
    assert telemetry["step"] >= 1
    adapter.send_command(0.5, 0.0, 0.0)
    assert server.commands_received[-1]["throttle"] == 0.5
    status = adapter.get_mission_status()
    assert status["failed"] is False and status["active"] is True
    adapter.close()


def test_bare_array_feed_does_not_crash(server):
    server.feed_shape = "bare_array"
    adapter = make_adapter(server)
    adapter.get_frame()  # crashed with AttributeError before the fix
    telemetry = adapter.get_telemetry()
    assert telemetry["speed"] == 1.5
    adapter.close()


def test_single_object_feed(server):
    server.feed_shape = "single_object"
    adapter = make_adapter(server)
    adapter.get_frame()
    assert adapter.get_telemetry()["speed"] == 1.5
    adapter.close()


def test_telemetry_fresh_without_get_frame(server):
    adapter = make_adapter(server)
    # Never call get_frame: telemetry must still poll and see real data.
    telemetry = adapter.get_telemetry()
    assert telemetry["speed"] == 1.5  # was 0.0 forever before the fix
    adapter.close()


def test_consecutive_command_failures_set_failed(server):
    adapter = make_adapter(server)
    server.fail_commands = True
    for _ in range(3):  # threshold is 3
        adapter.send_command(0.5, 0.0, 0.0)
    status = adapter.get_mission_status()
    assert status["failed"] is True  # the dead branch, now alive
    assert "command_post_failed_x3" in status["reason"]
    adapter.close()


def test_transient_command_failure_recovers(server):
    adapter = make_adapter(server)
    server.fail_commands = True
    adapter.send_command(0.5, 0.0, 0.0)  # 1 failure, below threshold
    server.fail_commands = False
    adapter.send_command(0.5, 0.0, 0.0)  # success resets the counter
    server.fail_commands = True
    adapter.send_command(0.5, 0.0, 0.0)
    adapter.send_command(0.5, 0.0, 0.0)  # 2 consecutive, still below 3
    status = adapter.get_mission_status()
    assert status["failed"] is False
    adapter.close()


def test_unreachable_server_is_not_instant_failure():
    # Health check fails loudly but does not raise; status says unreachable.
    config = {
        "http_sim": {
            "base_url": "http://127.0.0.1:1",  # nothing listens here
            "timeout_seconds": 0.3,
            "max_retries": 1,
            "backoff_seconds": 0.01,
        }
    }
    adapter = HttpSimAdapter(config=config)
    status = adapter.get_mission_status()
    assert status["active"] is True
    assert status["reason"] == "status_unreachable"
    adapter.close()
