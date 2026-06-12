# tests/test_reasoner_health_check.py
# Startup health check tests against a REAL local HTTP server pretending to
# be vLLM's /v1/models endpoint, plus the unreachable case. The check must
# never raise and never block the agent from starting.

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.reasoner import VLMReasoner


class FakeVllm:
    def __init__(self, served_model: str):
        state = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.endswith("/models"):
                    body = json.dumps(
                        {"data": [{"id": state.served_model}]}
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        self.served_model = served_model
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def make_config(base_url: str, model: str) -> dict:
    return {
        "reasoning": {
            "enabled": True,
            "provider": "vllm",
            "model": model,
            "base_url": base_url,
            "api_key": "k",
        }
    }


def test_healthy_server_with_right_model():
    server = FakeVllm("Qwen/Qwen2.5-VL-3B-Instruct")
    try:
        reasoner = VLMReasoner(
            enabled=True,
            config=make_config(
                f"http://127.0.0.1:{server.port}/v1",
                "Qwen/Qwen2.5-VL-3B-Instruct",
            ),
        )
        assert reasoner.server_healthy is True
    finally:
        server.stop()


def test_wrong_model_is_unhealthy_but_does_not_raise(capsys):
    server = FakeVllm("some/other-model")
    try:
        reasoner = VLMReasoner(
            enabled=True,
            config=make_config(
                f"http://127.0.0.1:{server.port}/v1",
                "Qwen/Qwen2.5-VL-3B-Instruct",
            ),
        )
        assert reasoner.server_healthy is False
        assert "does NOT serve" in capsys.readouterr().out
    finally:
        server.stop()


def test_unreachable_server_warns_but_does_not_raise(capsys):
    reasoner = VLMReasoner(
        enabled=True,
        config=make_config("http://127.0.0.1:1/v1", "Qwen/Qwen2.5-VL-3B-Instruct"),
    )
    assert reasoner.server_healthy is False
    assert "UNREACHABLE" in capsys.readouterr().out


def test_mock_provider_skips_the_check():
    reasoner = VLMReasoner(
        enabled=True, config={"reasoning": {"enabled": True, "provider": "mock"}}
    )
    assert reasoner.server_healthy is None


def test_disabled_reasoner_skips_the_check():
    reasoner = VLMReasoner(
        enabled=False,
        config=make_config("http://127.0.0.1:1/v1", "x"),
    )
    assert reasoner.server_healthy is None
