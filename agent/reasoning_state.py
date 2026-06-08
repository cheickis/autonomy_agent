from __future__ import annotations

from threading import Lock
from typing import Any


class ReasoningState:
    def __init__(self) -> None:
        self._lock = Lock()
        self._latest: dict[str, Any] = {
            "available": False,
            "action": None,
            "confidence": 0.0,
            "reason": None,
            "source": None,
            "frame_id": None,
        }

    def update(
        self,
        result: dict[str, Any],
        frame_id: int | None = None,
    ) -> None:
        """
        Store the latest reasoning result.

        Backward-compatible behavior:
        - If result includes "available", respect it.
        - If result does not include "available" but has an action, treat it as available.

        IMPORTANT: this preserves the FULL reasoner result (puzzle_type, risk,
        observations, source, reason, ...) and only normalizes the four core
        fields. The previous version rebuilt the dict from scratch with six keys
        and silently dropped puzzle_type / risk / observations, which is why the
        dashboard showed NULL puzzle types and an empty puzzle-type chart.
        """
        if frame_id is None:
            frame_id = result.get("frame_id")

        action = result.get("action")
        available = result.get("available")

        if available is None:
            available = action is not None

        with self._lock:
            self._latest = {
                **result,
                "available": bool(available),
                "action": action,
                "confidence": float(result.get("confidence", 0.0)),
                "frame_id": frame_id,
            }

    def get_latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)
