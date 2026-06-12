from __future__ import annotations

import inspect
import queue
import threading
from typing import Any

from agent.reasoner import VLMReasoner
from agent.reasoning_state import ReasoningState


class ReasoningWorker:
    """
    Background worker for slow VLM reasoning.

    The fast control loop submits selected frames.
    The worker processes them separately and updates ReasoningState.
    """

    def __init__(
        self,
        reasoner: VLMReasoner,
        reasoning_state: ReasoningState,
        max_queue_size: int = 1,
    ):
        self.reasoner = reasoner
        self.reasoning_state = reasoning_state
        self.queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue_size)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._analyze_params = self._get_analyze_params()

    def _get_analyze_params(self) -> set[str] | None:
        """
        Inspect reasoner.analyze once so tests/fakes with a smaller signature
        still work, while the real VLMReasoner can receive the full context.

        Returns None if the signature accepts **kwargs.
        """
        try:
            signature = inspect.signature(self.reasoner.analyze)
        except (TypeError, ValueError):
            return {"frame", "telemetry", "perception", "frame_id"}

        params: set[str] = set()

        for name, parameter in signature.parameters.items():
            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                return None

            if parameter.kind in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }:
                params.add(name)

        return params

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def submit(
        self,
        frame: Any,
        telemetry: dict[str, Any] | None = None,
        perception: dict[str, Any] | None = None,
        frame_id: int | None = None,
    ) -> bool:
        telemetry = telemetry or {}
        perception = perception or {}

        if frame_id is None:
            step = telemetry.get("step")
            if isinstance(step, int):
                frame_id = step

        item = {
            "frame": frame,
            "telemetry": telemetry,
            "perception": perception,
            "frame_id": frame_id,
        }

        try:
            self.queue.put_nowait(item)
            return True

        except queue.Full:
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except queue.Empty:
                pass

            try:
                self.queue.put_nowait(item)
                return True
            except queue.Full:
                return False

    def _analyze_item(self, item: dict[str, Any]) -> dict[str, Any]:
        kwargs = {
            "frame": item["frame"],
            "telemetry": item["telemetry"],
            "perception": item["perception"],
            "frame_id": item["frame_id"],
        }

        if self._analyze_params is not None:
            kwargs = {
                key: value
                for key, value in kwargs.items()
                if key in self._analyze_params
            }

        result = self.reasoner.analyze(**kwargs)

        if not isinstance(result, dict):
            return {
                "available": False,
                "action": None,
                "confidence": 0.0,
                "reason": "reasoner_returned_non_dict",
                "source": "reasoning_worker",
                "frame_id": item.get("frame_id"),
            }

        return result

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                result = self._analyze_item(item)

                result_frame_id = item.get("frame_id")
                if result_frame_id is None:
                    result_frame_id = result.get("frame_id")

                self.reasoning_state.update(
                    result=result,
                    frame_id=result_frame_id,
                )

            except Exception as exc:
                # A failure on one frame must not kill the worker thread.
                print(f"[reasoning_worker] analyze failed, skipping frame: {exc!r}")

            finally:
                self.queue.task_done()