from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MissionMemory:
    """
    Short-term mission memory.

    This is intentionally simple and explainable:
    - no ML
    - no hidden state magic
    - easy to log/debug in dashboard

    Counter semantics (fixed): stops_seen, obstacles_seen, and turns_taken now
    count EVENTS (entries into a state), not steps spent in a state. Previously
    they incremented every loop step, so "stops_seen: 20" meant "20 steps spent
    stopped," which a judge would misread as "20 stop signs."
    """

    max_events: int = 50
    recent_events: deque[dict[str, Any]] = field(default_factory=deque)
    last_instruction: str | None = None
    last_puzzle_type: str | None = None
    last_reasoning_action: str | None = None
    last_reasoning_confidence: float = 0.0
    last_safety_event: str | None = None
    last_final_state: str | None = None
    mission_phase: str = "start"
    turns_taken: list[str] = field(default_factory=list)
    stops_seen: int = 0
    obstacles_seen: int = 0

    def __post_init__(self) -> None:
        self.recent_events = deque(maxlen=self.max_events)

    def update(
        self,
        *,
        step: int | None,
        raw_state: str,
        final_state: str,
        telemetry: dict[str, Any],
        perception: dict[str, Any],
        reasoning: dict[str, Any],
        arbitration: dict[str, Any],
    ) -> None:
        cue = str(perception.get("cue", "")).lower()
        scenario = str(telemetry.get("scenario", "")).lower()

        reasoning_action = reasoning.get("action")
        reasoning_confidence = float(reasoning.get("confidence", 0.0) or 0.0)
        puzzle_type = reasoning.get("puzzle_type")
        reasoning_reason = reasoning.get("reason")

        if reasoning.get("available"):
            self.last_reasoning_action = reasoning_action
            self.last_reasoning_confidence = reasoning_confidence
            self.last_puzzle_type = puzzle_type

            if reasoning_action in {"turn_left", "turn_right", "stop", "avoid_obstacle"}:
                self.last_instruction = reasoning_action

        # Event-based counting: only count when we ENTER a state, i.e. the final
        # state changed from the previous step. A turn held for 10 steps is one
        # turn event, not ten.
        entered_new_state = final_state != self.last_final_state

        if entered_new_state:
            if final_state in {"turn_left", "turn_right"}:
                self.turns_taken.append(final_state)

            if final_state in {"stop", "emergency_stop"}:
                self.stops_seen += 1
                self.last_safety_event = final_state

            if final_state == "avoid_obstacle":
                self.obstacles_seen += 1
                self.last_safety_event = "avoid_obstacle"

        self.last_final_state = final_state

        self.mission_phase = self._infer_phase(
            cue=cue,
            scenario=scenario,
            raw_state=raw_state,
            final_state=final_state,
        )

        event = {
            "step": step,
            "scenario": scenario,
            "cue": cue,
            "raw_state": raw_state,
            "final_state": final_state,
            "reasoning_action": reasoning_action,
            "reasoning_confidence": reasoning_confidence,
            "reasoning_reason": reasoning_reason,
            "puzzle_type": puzzle_type,
            "arbitration_reason": arbitration.get("reason"),
            "mission_phase": self.mission_phase,
        }

        self.recent_events.append(event)

    def _infer_phase(
        self,
        *,
        cue: str,
        scenario: str,
        raw_state: str,
        final_state: str,
    ) -> str:
        if final_state in {"stop", "emergency_stop"} or cue == "stop":
            return "stopping"

        if final_state == "avoid_obstacle" or cue == "obstacle":
            return "safety_response"

        if final_state in {"turn_left", "turn_right"}:
            return "following_visual_instruction"

        if cue in {"sign", "puzzle", "unknown"}:
            return "interpreting_visual_instruction"

        if final_state == "drive_forward":
            return "navigation"

        return "unknown"

    def snapshot(self) -> dict[str, Any]:
        return {
            "mission_phase": self.mission_phase,
            "last_instruction": self.last_instruction,
            "last_puzzle_type": self.last_puzzle_type,
            "last_reasoning_action": self.last_reasoning_action,
            "last_reasoning_confidence": self.last_reasoning_confidence,
            "last_safety_event": self.last_safety_event,
            "turns_taken": list(self.turns_taken),
            "stops_seen": self.stops_seen,
            "obstacles_seen": self.obstacles_seen,
            "recent_events": list(self.recent_events),
        }
