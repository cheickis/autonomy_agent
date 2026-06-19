# tools/mock_sim_server.py
#
# A tiny FastAPI sim server that MIRRORS the judge's backend shape
# (Haxerus/find-my-force: /health, /feed/observations, /feed/stream,
# /submissions/*, /scores/me, X-API-Key auth) but serves SYNTHETIC visual
# puzzles instead of RF signals. Use it to rehearse the full agent loop
# end-to-end before event day, against a real HTTP server.
#
# It exercises every transport http_sim_stream_adapter.py supports:
#   - poll feed            GET /feed/observations?since=&limit=
#   - streaming feed (SSE)  GET /feed/stream
#   - inline base64 frames  (frame field in each observation)
#   - raw byte frames       GET /feed/frame?observation_id=
#   - command submission    POST /submissions/command
#   - mission status        GET /scores/me
#
# Run:
#   uv pip install fastapi "uvicorn[standard]"      # one-time
#   uv run python tools/mock_sim_server.py --port 8000 --api-key test-key
#
# Then point the agent at it (config http_sim.base_url=http://localhost:8000,
# api_key=test-key) and run:
#   uv run python main.py --adapter http --steps 200 --config config/http_sim.yaml
#
# The mission advances one scene per command received and completes after the
# scenario is walked once. Scenes include a "GO RIGHT" text-vs-arrow bait so you
# can confirm the agent reads pixels, not your hopes.

from __future__ import annotations

import argparse
import base64
import json
from typing import Any, Iterator

import cv2
import numpy as np

try:
    import uvicorn
    from fastapi import FastAPI, Header, HTTPException, Query, Request
    from fastapi.responses import Response, StreamingResponse
except ImportError as exc:  # pragma: no cover - dependency hint
    raise SystemExit(
        "mock_sim_server needs FastAPI + uvicorn:\n"
        '  uv pip install fastapi "uvicorn[standard]"'
    ) from exc


# ---- scenario: a sequence of visual puzzles --------------------------------
# Each scene renders one frame. "expect" documents the correct action so you can
# eyeball the run; the server never reveals it to the agent.
SCENARIO: list[dict[str, str]] = [
    {"kind": "color", "color": "green", "label": "GO", "expect": "drive_forward"},
    {"kind": "arrow", "dir": "left", "label": "", "expect": "turn_left"},
    {"kind": "text", "text": "TURN RIGHT", "expect": "turn_right"},
    # Bait: the words say GO RIGHT but it is still a right turn, not "forward".
    {"kind": "text", "text": "GO RIGHT", "expect": "turn_right"},
    {"kind": "arrow", "dir": "right", "label": "RIGHT", "expect": "turn_right"},
    {"kind": "color", "color": "red", "label": "STOP", "expect": "stop"},
    {"kind": "obstacle", "label": "", "expect": "avoid_obstacle"},
    {"kind": "color", "color": "green", "label": "CLEAR", "expect": "drive_forward"},
]

WIDTH, HEIGHT = 640, 480

_COLOR_BGR = {
    "green": (40, 200, 40),
    "red": (40, 40, 210),
    "blue": (200, 120, 40),
    "yellow": (40, 210, 210),
}


def _render_scene(scene: dict[str, str]) -> np.ndarray:
    """Draw one puzzle frame as a BGR uint8 array."""
    frame = np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8)  # dark background
    kind = scene.get("kind")

    if kind == "color":
        color = _COLOR_BGR.get(scene.get("color", "green"), (200, 200, 200))
        cv2.circle(frame, (WIDTH // 2, HEIGHT // 2), 120, color, -1)
    elif kind == "arrow":
        cy = HEIGHT // 2
        if scene.get("dir") == "left":
            cv2.arrowedLine(frame, (440, cy), (200, cy), (240, 240, 240), 24, tipLength=0.4)
        else:
            cv2.arrowedLine(frame, (200, cy), (440, cy), (240, 240, 240), 24, tipLength=0.4)
    elif kind == "text":
        cv2.putText(
            frame, scene.get("text", ""), (60, HEIGHT // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (245, 245, 245), 4, cv2.LINE_AA,
        )
    elif kind == "obstacle":
        # A dark mass filling the lower-center view (trips the obstacle check).
        cv2.rectangle(frame, (160, 200), (480, 480), (15, 15, 15), -1)

    label = scene.get("label")
    if label:
        cv2.putText(
            frame, label, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2, cv2.LINE_AA,
        )
    return frame


def _jpeg_bytes(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


class SimState:
    """Mission state. One scene advances per command received."""

    def __init__(self, total_loops: int = 1) -> None:
        self.total_steps = len(SCENARIO) * max(1, total_loops)
        self.step = 0
        self.commands: list[dict[str, Any]] = []
        self.observation_id = 0

    @property
    def completed(self) -> bool:
        return self.step >= self.total_steps

    def current_scene(self) -> dict[str, str]:
        return SCENARIO[self.step % len(SCENARIO)]

    def current_frame(self) -> np.ndarray:
        return _render_scene(self.current_scene())

    def observation(self, include_frame: bool) -> dict[str, Any]:
        self.observation_id += 1
        scene = self.current_scene()
        obs: dict[str, Any] = {
            "observation_id": self.observation_id,
            "step": self.step,
            "speed": round(1.5 if not self.completed else 0.0, 3),
            "scene_kind": scene.get("kind"),  # metadata only; NOT the answer
        }
        if include_frame:
            obs["frame"] = base64.b64encode(_jpeg_bytes(self.current_frame())).decode()
        return obs


def build_app(api_key: str | None, total_loops: int) -> "FastAPI":
    app = FastAPI(title="mock_sim_server", version="0.1.0")
    state = SimState(total_loops=total_loops)

    def _check_auth(provided: str | None) -> None:
        if api_key and provided != api_key:
            raise HTTPException(status_code=401, detail="bad or missing X-API-Key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "step": state.step, "total_steps": state.total_steps}

    @app.get("/feed/observations")
    def feed_observations(
        x_api_key: str | None = Header(default=None),
        since: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        _check_auth(x_api_key)
        obs = state.observation(include_frame=True)
        return {"observations": [obs], "count": 1, "has_more": not state.completed}

    @app.get("/feed/frame")
    def feed_frame(
        x_api_key: str | None = Header(default=None),
        observation_id: int | None = Query(default=None),
    ) -> "Response":
        _check_auth(x_api_key)
        return Response(content=_jpeg_bytes(state.current_frame()), media_type="image/jpeg")

    @app.get("/feed/stream")
    def feed_stream(x_api_key: str | None = Header(default=None)) -> "StreamingResponse":
        _check_auth(x_api_key)

        def gen() -> Iterator[bytes]:
            # Emit observations as fast as the client reads; keepalive between.
            while True:
                obs = state.observation(include_frame=True)
                envelope = {"event": "observation", "data": json.dumps(obs)}
                yield f"data: {json.dumps(envelope)}\n\n".encode()
                if state.completed:
                    yield b": mission complete keepalive\n\n"
                    return

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/submissions/command")
    async def submit_command(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(x_api_key)
        payload = await request.json()
        state.commands.append(payload)
        # A non-trivial command (any throttle/steer/brake) advances the mission.
        if not state.completed:
            state.step += 1
        return {"accepted": True, "step": state.step, "completed": state.completed}

    @app.get("/scores/me")
    def scores_me(x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        _check_auth(x_api_key)
        return {
            "active": not state.completed,
            "completed": state.completed,
            "failed": False,
            "reason": "complete" if state.completed else "running",
            "score": state.step,
            "commands_received": len(state.commands),
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Mock hackathon sim server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", default="", help="require this X-API-Key (empty = no auth)")
    parser.add_argument("--loops", type=int, default=1, help="times to walk the scenario")
    args = parser.parse_args()

    app = build_app(api_key=args.api_key or None, total_loops=args.loops)
    print(
        f"[mock_sim_server] http://{args.host}:{args.port}  "
        f"auth={'on' if args.api_key else 'off'}  "
        f"scenes={len(SCENARIO)}x{args.loops}"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
