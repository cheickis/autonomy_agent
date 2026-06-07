from __future__ import annotations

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
        """
        Submit a frame for background reasoning.

        If the queue is full, the older frame is dropped and replaced
        by the newest frame. This prevents stale reasoning.
        """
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
        """
        Run the reasoner.

        Compatibility note:
        Some tests use a FakeReasoner whose analyze() method does not accept
        perception yet. We try the newer signature first, then fall back to
        the older signature.
        """
        try:
            return self.reasoner.analyze(
                frame=item["frame"],
                telemetry=item["telemetry"],
                perception=item["perception"],
            )
        except TypeError as exc:
            if "perception" not in str(exc):
                raise

            return self.reasoner.analyze(
                frame=item["frame"],
                telemetry=item["telemetry"],
            )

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

            finally:
                self.queue.task_done()