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

    def update(self, result: dict[str, Any], frame_id: int | None = None) -> None:
        with self._lock:
            self._latest = {
                "available": True,
                "action": result.get("action"),
                "confidence": result.get("confidence", 0.0),
                "reason": result.get("reason"),
                "source": result.get("source"),
                "frame_id": frame_id,
            }

    def get_latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)