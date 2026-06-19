# adapters/event_adapter.py
#
# ONE event-day entry point. Instead of choosing between hackathon_adapter.py
# (a stub) and http_sim_adapter.py at the CLI, you select a transport in config
# and this adapter delegates to the right concrete adapter. On event day you
# flip a single config key once the spec lands, not the --adapter flag.
#
# It is a thin, new file: it does not touch or replace your existing adapters,
# it just routes to them.
#
#   event:
#     transport: http          # http | http_stream | mavlink_rover | mavlink_copter
#
# All four transports already exist in this repo; this wrapper forwards the
# uniform runtime contract (get_frame / get_telemetry / send_command /
# get_mission_status, plus optional get_depth / close) to whichever is chosen.

from __future__ import annotations

from typing import Any

import numpy as np


_TRANSPORTS = {
    "http",          # adapters/http_sim_adapter.py        (poll, base64 frames)
    "http_stream",   # adapters/http_sim_stream_adapter.py (SSE / byte frames)
    "mavlink_rover", # adapters/mavlink_rover_adapter.py   (MANUAL_CONTROL joystick)
    "mavlink_copter",# adapters/mavlink_copter_adapter.py  (copter-as-rover)
}


class EventAdapter:
    """Routes the agent to the real transport selected in config['event']."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        event_config = self.config.get("event", {}) or {}
        transport = str(event_config.get("transport", "http")).lower()

        if transport not in _TRANSPORTS:
            raise ValueError(
                f"Unknown event.transport={transport!r}. "
                f"Choose one of: {sorted(_TRANSPORTS)}"
            )

        self.transport = transport
        self.inner = self._build_inner(transport)
        print(f"[event_adapter] transport={transport} -> {type(self.inner).__name__}")

    def _build_inner(self, transport: str) -> Any:
        # Lazy imports so an unused transport's optional deps (pymavlink, etc.)
        # never block the others.
        if transport == "http":
            from adapters.http_sim_adapter import HttpSimAdapter

            return HttpSimAdapter(config=self.config)

        if transport == "http_stream":
            from adapters.http_sim_stream_adapter import HttpSimStreamAdapter

            return HttpSimStreamAdapter(config=self.config)

        if transport == "mavlink_rover":
            from adapters.mavlink_rover_adapter import MavlinkRoverAdapter

            return MavlinkRoverAdapter(config=self.config)

        if transport == "mavlink_copter":
            from adapters.mavlink_copter_adapter import MavlinkCopterAdapter

            return MavlinkCopterAdapter(config=self.config)

        raise ValueError(f"Unhandled transport: {transport}")

    # ---- uniform runtime contract (pure delegation) ------------------------

    def get_frame(self) -> np.ndarray:
        return self.inner.get_frame()

    def get_telemetry(self) -> dict[str, Any]:
        return self.inner.get_telemetry()

    def send_command(self, throttle: float, steering: float, brake: float) -> None:
        self.inner.send_command(throttle=throttle, steering=steering, brake=brake)

    def get_mission_status(self) -> dict[str, Any]:
        return self.inner.get_mission_status()

    def get_depth(self) -> Any:
        # Optional: only some transports expose a depth camera. The main loop
        # already guards on hasattr, so forward only when the inner has it.
        if hasattr(self.inner, "get_depth"):
            return self.inner.get_depth()
        return None

    def close(self) -> None:
        if hasattr(self.inner, "close"):
            self.inner.close()
