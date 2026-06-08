import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def _json_default(value: Any) -> Any:
    """
    Fallback encoder for types json.dumps cannot serialize on its own.

    Real perception (OpenCV) and real telemetry (CARLA / sim) introduce numpy
    scalars and arrays into the event dict. Without this, json.dumps raises a
    TypeError and the whole control loop dies the first time a numpy value
    reaches the logger.
    """
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


class AgentLogger:
    def __init__(self, log_dir: str = "logs"):
        Path(log_dir).mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = Path(log_dir) / f"run_{timestamp}.jsonl"

    def log(self, event: dict[str, Any]) -> None:
        event = dict(event)
        event["timestamp"] = datetime.now().isoformat()

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=_json_default) + "\n")
