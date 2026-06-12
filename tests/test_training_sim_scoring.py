# tests/test_training_sim_scoring.py
# Regression tests for the safe_slow scoring leniency. Before the fix,
# safe_slow counted as drive_forward in EVERY scene, so GREEN MEANS GO
# "passed" in 5 steps of pure holding. Now the leniency applies only to
# plain "drive" scenes.

from adapters.training_sim_adapter import TrainingSimAdapter


SAFE_SLOW = {"throttle": 0.10, "steering": 0.0, "brake": 0.2}
DRIVE = {"throttle": 0.45, "steering": 0.0, "brake": 0.0}


def make_adapter(scene_type: str, expected: str) -> TrainingSimAdapter:
    return TrainingSimAdapter(
        config={
            "training_sim": {
                "image_width": 640,
                "image_height": 480,
                "use_depth": True,
                "expose_answer_to_mock": False,
                "scenes": [
                    {
                        "name": f"test_{scene_type}",
                        "type": scene_type,
                        "instruction": "x",
                        "expected_action": expected,
                        "duration_steps": 50,
                        "success_steps": 5,
                    }
                ],
            }
        }
    )


def send(adapter: TrainingSimAdapter, command: dict, n: int) -> None:
    for _ in range(n):
        adapter.send_command(**command)


def test_holding_no_longer_completes_color_marker():
    adapter = make_adapter("color_marker", "drive_forward")
    send(adapter, SAFE_SLOW, 20)  # 4x success_steps of pure indecision
    status = adapter.get_mission_status()
    assert status["completed"] is False, (
        "GREEN MEANS GO completed via safe_slow holds; the scoring "
        "leniency leaked outside drive scenes again"
    )


def test_decisive_drive_forward_completes_color_marker():
    adapter = make_adapter("color_marker", "drive_forward")
    send(adapter, SAFE_SLOW, 10)  # holding first must not poison the streak
    send(adapter, DRIVE, 5)
    assert adapter.get_mission_status()["completed"] is True


def test_drive_scene_keeps_cautious_leniency():
    adapter = make_adapter("drive", "drive_forward")
    send(adapter, SAFE_SLOW, 5)
    assert adapter.get_mission_status()["completed"] is True, (
        "plain corridor should still accept cautious forward progress"
    )


def test_holding_resets_streak_in_color_marker():
    adapter = make_adapter("color_marker", "drive_forward")
    send(adapter, DRIVE, 4)       # one short of success_steps
    send(adapter, SAFE_SLOW, 1)   # hold breaks the streak
    send(adapter, DRIVE, 4)       # still one short
    assert adapter.get_mission_status()["completed"] is False
    send(adapter, DRIVE, 1)       # fifth consecutive
    assert adapter.get_mission_status()["completed"] is True


def test_obstacle_leniency_unchanged():
    adapter = make_adapter("blocked_path", "avoid_obstacle")
    # Any evasive action still counts for obstacle scenes.
    send(adapter, {"throttle": 0.0, "steering": 0.0, "brake": 1.0}, 5)
    assert adapter.get_mission_status()["completed"] is True
