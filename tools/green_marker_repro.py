# green_marker_repro.py
# Renders the green_marker scene using the REAL TrainingSimAdapter renderer
# and runs the REAL CVPerception on it. No mocks, no synthetic approximations.

import numpy as np
import cv2

from adapters.training_sim_adapter import TrainingSimAdapter
from agent.perception import CVPerception


def make_config(min_blob_fraction: float) -> dict:
    return {
        "perception": {
            "backend": "cv",
            "min_confidence": 0.60,
            "cv": {
                "obstacle_distance_m": 5.0,
                "min_blob_fraction": min_blob_fraction,
                "obstacle_brightness": 45.0,
                "color_to_cue": {
                    "red": "stop",
                    "green": "go",
                    "blue": "left",
                    "yellow": "right",
                },
            },
        },
        "training_sim": {
            "image_width": 640,
            "image_height": 480,
            "use_depth": True,
            "expose_answer_to_mock": False,
            "scenes": [
                {
                    "name": "green_marker",
                    "type": "color_marker",
                    "instruction": "GREEN MEANS GO",
                    "expected_action": "drive_forward",
                    "duration_steps": 50,
                    "success_steps": 5,
                }
            ],
        },
    }


def main() -> None:
    adapter = TrainingSimAdapter(config=make_config(0.03))
    frame = adapter.get_frame()
    depth = adapter.get_depth()

    # Raw facts about the rendered frame.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, np.array([40, 80, 60]), np.array([85, 255, 255]))
    green_fraction = np.count_nonzero(green_mask) / green_mask.size
    marker_hsv = cv2.cvtColor(
        np.uint8([[[0, 180, 0]]]), cv2.COLOR_BGR2HSV
    )[0, 0]
    print(f"marker BGR (0,180,0) -> HSV {tuple(int(v) for v in marker_hsv)}")
    print("detector green bounds: H 40-85, S>=80, V>=60")
    print(f"green pixels passing mask: {np.count_nonzero(green_mask)} "
          f"of {green_mask.size} = {green_fraction:.4f} of frame")
    print(f"implied CV confidence if it fired: "
          f"{min(0.95, 0.5 + green_fraction * 5.0):.3f}")
    print(f"depth min in frame: "
          f"{float(depth[depth > 0.1].min()):.2f} m "
          f"(obstacle threshold 5.0 m)" if depth is not None else "no depth")
    print()

    # Run the real perception at candidate thresholds.
    for threshold in (0.03, 0.02, 0.015, 0.01):
        perceptor = CVPerception(make_config(threshold))
        result = perceptor.analyze(frame=frame, telemetry={"scenario": "x"}, depth=depth)
        print(f"min_blob_fraction={threshold:<6} -> "
              f"cue={result['cue']:<8} confidence={result['confidence']:.3f}")

    # False-positive sweep: every other scene type at the candidate threshold,
    # to confirm lowering the threshold does not make some other scene
    # misfire a color cue.
    print()
    print("false-positive sweep at min_blob_fraction=0.015:")
    scene_specs = [
        ("start_corridor", "drive", "Proceed forward", "drive_forward"),
        ("left_arrow", "direction_sign", "LEFT", "turn_left"),
        ("blocked_path", "blocked_path", "Obstacle ahead", "avoid_obstacle"),
        ("right_text", "text_instruction", "TURN RIGHT", "turn_right"),
        ("green_marker", "color_marker", "GREEN MEANS GO", "drive_forward"),
        ("triangle_choice", "shape_marker", "TRIANGLE = LEFT", "turn_left"),
        ("final_stop", "stop", "STOP", "stop"),
    ]
    for name, stype, instruction, expected in scene_specs:
        cfg = make_config(0.015)
        cfg["training_sim"]["scenes"] = [
            {
                "name": name,
                "type": stype,
                "instruction": instruction,
                "expected_action": expected,
                "duration_steps": 50,
                "success_steps": 5,
            }
        ]
        a = TrainingSimAdapter(config=cfg)
        f = a.get_frame()
        d = a.get_depth()
        p = CVPerception(cfg)
        r = p.analyze(frame=f, telemetry={"scenario": name}, depth=d)
        print(f"  {name:<16} -> cue={r['cue']:<9} confidence={r['confidence']:.3f}")


if __name__ == "__main__":
    main()
