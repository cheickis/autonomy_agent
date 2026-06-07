import json
from datetime import datetime
from pathlib import Path
from typing import Any


class AgentLogger:
    def __init__(self, log_dir: str = "logs"):
        Path(log_dir).mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = Path(log_dir) / f"run_{timestamp}.jsonl"

    def log(self, event: dict[str, Any]) -> None:
        event = dict(event)
        event["timestamp"] = datetime.now().isoformat()

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")