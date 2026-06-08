# tools/preview_training_sim.py

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml

from adapters.training_sim_adapter import TrainingSimAdapter


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/training_sim.yaml")
    parser.add_argument("--out-dir", default="logs/training_sim_preview")
    args = parser.parse_args()

    config = load_config(args.config)
    adapter = TrainingSimAdapter(config)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save one frame from each scene without running the agent.
    for i, _scene in enumerate(adapter.scenes):
        adapter.scene_index = i
        adapter.scene_step = 0
        adapter._render_current_scene()
        frame = adapter.get_frame()
        path = out_dir / f"scene_{i:02d}_{adapter.current_scene.name}.jpg"
        cv2.imwrite(str(path), frame)
        print(path)

    adapter.close()


if __name__ == "__main__":
    main()
