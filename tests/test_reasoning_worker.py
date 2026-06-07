import time

import numpy as np

from agent.reasoner import VLMReasoner
from agent.reasoning_state import ReasoningState
from agent.reasoning_worker import ReasoningWorker


class FakeReasoner(VLMReasoner):
    def __init__(self):
        super().__init__(enabled=True)

    def analyze(self, frame, telemetry=None):
        return {
            "action": "turn_left",
            "confidence": 0.9,
            "reason": "fake reasoning result",
            "source": "fake_vlm",
        }


def test_reasoning_worker_updates_state():
    reasoning_state = ReasoningState()
    reasoner = FakeReasoner()

    worker = ReasoningWorker(
        reasoner=reasoner,
        reasoning_state=reasoning_state,
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    worker.start()

    submitted = worker.submit(
        frame=frame,
        telemetry={"step": 7},
        frame_id=7,
    )

    assert submitted is True

    time.sleep(0.2)

    latest = reasoning_state.get_latest()

    worker.stop()

    assert latest["available"] is True
    assert latest["action"] == "turn_left"
    assert latest["confidence"] == 0.9
    assert latest["reason"] == "fake reasoning result"
    assert latest["source"] == "fake_vlm"
    assert latest["frame_id"] == 7


def test_reasoning_worker_keeps_latest_frame_when_queue_full():
    reasoning_state = ReasoningState()
    reasoner = FakeReasoner()

    worker = ReasoningWorker(
        reasoner=reasoner,
        reasoning_state=reasoning_state,
        max_queue_size=1,
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    submitted_1 = worker.submit(
        frame=frame,
        telemetry={"step": 1},
        frame_id=1,
    )

    submitted_2 = worker.submit(
        frame=frame,
        telemetry={"step": 2},
        frame_id=2,
    )

    assert submitted_1 is True
    assert submitted_2 is True
    assert worker.queue.qsize() == 1