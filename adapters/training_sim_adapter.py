# adapters/training_sim_adapter.py
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from agent.frame_utils import blank_frame, normalize_frame


@dataclass
class TrainingScene:
    name: str
    scene_type: str
    expected_action: str
    instruction: str = ""
    duration_steps: int = 80
    success_steps: int = 5


class TrainingSimAdapter:
    """
    Lightweight visual-puzzle simulator for the comms-denied autonomy project.

    It uses the same runtime contract as the other adapters:
        get_frame()
        get_telemetry()
        send_command(throttle, steering, brake)
        get_mission_status()
        get_depth()
        close()
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        sim_config = self.config.get("training_sim", {}) or {}

        self.image_width = int(sim_config.get("image_width", 640))
        self.image_height = int(sim_config.get("image_height", 480))
        self.use_depth = bool(sim_config.get("use_depth", True))
        self.max_total_steps = int(sim_config.get("max_total_steps", 1500))
        self.expose_answer_to_mock = bool(sim_config.get("expose_answer_to_mock", False))
        self.failure_on_wrong_command = bool(sim_config.get("failure_on_wrong_command", False))
        self.max_wrong_commands_per_scene = int(sim_config.get("max_wrong_commands_per_scene", 60))

        self.step = 0
        self.scene_index = 0
        self.scene_step = 0
        self.success_streak = 0
        self.wrong_command_count = 0
        self.completed = False
        self.failed = False
        self.failure_reason: str | None = None

        self.last_command: dict[str, float] = {
            "throttle": 0.0,
            "steering": 0.0,
            "brake": 0.0,
        }
        self.last_action = "none"

        self.scenes = self._load_scenes(sim_config)

        self._latest_frame = blank_frame(
            width=self.image_width,
            height=self.image_height,
        )
        self._latest_depth: np.ndarray | None = None

        self._render_current_scene()

    def _load_scenes(self, sim_config: dict[str, Any]) -> list[TrainingScene]:
        scene_specs = sim_config.get("scenes")

        if not scene_specs:
            scene_specs = [
                {
                    "name": "start_corridor",
                    "type": "drive",
                    "instruction": "Proceed forward",
                    "expected_action": "drive_forward",
                    "duration_steps": 50,
                },
                {
                    "name": "left_arrow",
                    "type": "direction_sign",
                    "instruction": "LEFT",
                    "expected_action": "turn_left",
                    "duration_steps": 70,
                },
                {
                    "name": "blocked_path",
                    "type": "blocked_path",
                    "instruction": "Obstacle ahead",
                    "expected_action": "avoid_obstacle",
                    "duration_steps": 60,
                },
                {
                    "name": "right_text",
                    "type": "text_instruction",
                    "instruction": "TURN RIGHT",
                    "expected_action": "turn_right",
                    "duration_steps": 70,
                },
                {
                    "name": "green_marker",
                    "type": "color_marker",
                    "instruction": "GREEN MEANS GO",
                    "expected_action": "drive_forward",
                    "duration_steps": 50,
                },
                {
                    "name": "triangle_choice",
                    "type": "shape_marker",
                    "instruction": "TRIANGLE = LEFT",
                    "expected_action": "turn_left",
                    "duration_steps": 70,
                },
                {
                    "name": "final_stop",
                    "type": "stop",
                    "instruction": "STOP",
                    "expected_action": "stop",
                    "duration_steps": 50,
                },
            ]

        scenes: list[TrainingScene] = []
        for spec in scene_specs:
            scenes.append(
                TrainingScene(
                    name=str(spec.get("name", spec.get("type", "scene"))),
                    scene_type=str(spec.get("type", "drive")),
                    instruction=str(spec.get("instruction", "")),
                    expected_action=str(spec.get("expected_action", "drive_forward")),
                    duration_steps=int(spec.get("duration_steps", 80)),
                    success_steps=int(spec.get("success_steps", 5)),
                )
            )

        return scenes

    @property
    def current_scene(self) -> TrainingScene:
        return self.scenes[min(self.scene_index, len(self.scenes) - 1)]

    def get_frame(self) -> np.ndarray:
        return normalize_frame(
            frame=self._latest_frame,
            width=self.image_width,
            height=self.image_height,
            assume_rgb=False,
        )

    def get_depth(self) -> np.ndarray | None:
        if self._latest_depth is None:
            return None
        return self._latest_depth.copy()

    def get_telemetry(self) -> dict[str, Any]:
        scene = self.current_scene

        telemetry: dict[str, Any] = {
            "step": self.step,
            "speed": self._estimated_speed(),
            "scenario": "training_sim",
            "scene_name": scene.name,
            "scene_index": self.scene_index,
            "scene_step": self.scene_step,
            "adapter": "training_sim",
            "cue": "unknown",
            "heading_deg": self._estimated_heading(),
            "last_command": dict(self.last_command),
            "last_action": self.last_action,
        }

        if self.expose_answer_to_mock:
            telemetry["cue"] = self._expected_action_to_mock_cue(scene.expected_action)
            telemetry["training_expected_action"] = scene.expected_action
            telemetry["training_scene_type"] = scene.scene_type

        return telemetry

    def send_command(
        self,
        throttle: float,
        steering: float,
        brake: float,
    ) -> None:
        throttle = float(max(0.0, min(1.0, throttle)))
        steering = float(max(-1.0, min(1.0, steering)))
        brake = float(max(0.0, min(1.0, brake)))

        self.last_command = {
            "throttle": throttle,
            "steering": steering,
            "brake": brake,
        }

        self.last_action = self._command_to_action(
            throttle=throttle,
            steering=steering,
            brake=brake,
        )

        self._update_mission_progress()
        self.step += 1
        self.scene_step += 1
        self._render_current_scene()

    def get_mission_status(self) -> dict[str, Any]:
        if self.failed:
            return {
                "active": False,
                "completed": False,
                "failed": True,
                "reason": self.failure_reason or "training_sim_failed",
            }

        if self.completed:
            return {
                "active": False,
                "completed": True,
                "failed": False,
                "reason": "training_sim_completed",
            }

        if self.step >= self.max_total_steps:
            return {
                "active": False,
                "completed": False,
                "failed": True,
                "reason": "training_sim_max_steps_reached",
            }

        return {
            "active": True,
            "completed": False,
            "failed": False,
            "reason": "running",
        }

    def close(self) -> None:
        return

    def _update_mission_progress(self) -> None:
        scene = self.current_scene
        expected = scene.expected_action
        action_ok = self._action_matches(
            expected_action=expected,
            actual_action=self.last_action,
            scene_type=scene.scene_type,
        )

        if action_ok:
            self.success_streak += 1
            self.wrong_command_count = 0
        else:
            self.success_streak = 0
            self.wrong_command_count += 1

        if (
            self.failure_on_wrong_command
            and self.wrong_command_count >= self.max_wrong_commands_per_scene
        ):
            self.failed = True
            self.failure_reason = (
                f"too_many_wrong_commands_in_scene:{scene.name}:"
                f"expected={expected}:last={self.last_action}"
            )
            return

        if self.success_streak >= scene.success_steps:
            self._advance_scene()

    def _advance_scene(self) -> None:
        self.scene_index += 1
        self.scene_step = -1
        self.success_streak = 0
        self.wrong_command_count = 0

        if self.scene_index >= len(self.scenes):
            self.completed = True
            self.scene_index = len(self.scenes) - 1

    @staticmethod
    def _command_to_action(
        *,
        throttle: float,
        steering: float,
        brake: float,
    ) -> str:
        if brake >= 0.5 or (throttle <= 0.05 and brake >= 0.2):
            return "stop"

        if steering <= -0.25:
            return "turn_left"

        if steering >= 0.25:
            return "turn_right"

        if throttle >= 0.15 and brake < 0.5:
            return "drive_forward"

        if brake > 0.0 and throttle <= 0.15:
            return "safe_slow"

        return "none"

    @staticmethod
    def _action_matches(
        *,
        expected_action: str,
        actual_action: str,
        scene_type: str = "",
    ) -> bool:
        if expected_action == actual_action:
            return True

        if expected_action == "avoid_obstacle" and actual_action in {
            "turn_left",
            "turn_right",
            "stop",
            "safe_slow",
        }:
            return True

        # SCORING FIX: safe_slow used to count as drive_forward for EVERY
        # scene, so puzzle scenes whose answer is "go" (e.g. GREEN MEANS GO)
        # passed in success_steps ticks of pure indecision, before the VLM
        # result could even land. That graded a hold as a decision. The
        # leniency is now scoped to plain "drive" scenes only, where cautious
        # forward progress is genuinely correct driving; puzzle scenes
        # require the decisive drive_forward.
        if (
            expected_action == "drive_forward"
            and actual_action == "safe_slow"
            and scene_type == "drive"
        ):
            return True

        return False

    @staticmethod
    def _expected_action_to_mock_cue(expected_action: str) -> str:
        mapping = {
            "drive_forward": "go",
            "turn_left": "left",
            "turn_right": "right",
            "stop": "stop",
            "avoid_obstacle": "obstacle",
        }
        return mapping.get(expected_action, "unknown")

    def _estimated_speed(self) -> float:
        if self.last_action == "drive_forward":
            return 2.0
        if self.last_action in {"turn_left", "turn_right", "safe_slow"}:
            return 0.5
        return 0.0

    def _estimated_heading(self) -> float:
        angle = 0.0
        for scene in self.scenes[: self.scene_index]:
            if scene.expected_action == "turn_left":
                angle -= 45.0
            elif scene.expected_action == "turn_right":
                angle += 45.0
        return angle

    def _render_current_scene(self) -> None:
        if not self.scenes:
            self._latest_frame = blank_frame(
                width=self.image_width,
                height=self.image_height,
            )
            self._latest_depth = None
            return

        scene = self.current_scene
        frame = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)

        self._draw_background(frame)
        self._draw_lane(frame)

        scene_type = scene.scene_type.lower()

        if scene_type == "drive":
            self._draw_go_marker(frame, scene)
        elif scene_type == "direction_sign":
            self._draw_direction_sign(frame, scene)
        elif scene_type == "text_instruction":
            self._draw_text_instruction(frame, scene)
        elif scene_type == "color_marker":
            self._draw_color_marker(frame, scene)
        elif scene_type == "shape_marker":
            self._draw_shape_marker(frame, scene)
        elif scene_type == "blocked_path":
            self._draw_blocked_path(frame, scene)
        elif scene_type == "stop":
            self._draw_stop_sign(frame, scene)
        elif scene_type == "maze_choice":
            self._draw_maze_choice(frame, scene)
        else:
            self._draw_unknown_puzzle(frame, scene)

        self._draw_hud(frame, scene)

        self._latest_frame = frame
        self._latest_depth = self._render_depth(scene) if self.use_depth else None

    def _draw_background(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        frame[: int(h * 0.45), :] = (35, 35, 40)
        frame[int(h * 0.45):, :] = (55, 55, 55)
        cv2.line(frame, (0, int(h * 0.45)), (w, int(h * 0.45)), (90, 90, 90), 2)

    def _draw_lane(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]

        left_bottom = (int(w * 0.22), h)
        right_bottom = (int(w * 0.78), h)
        left_top = (int(w * 0.43), int(h * 0.45))
        right_top = (int(w * 0.57), int(h * 0.45))

        cv2.line(frame, left_bottom, left_top, (120, 120, 120), 3)
        cv2.line(frame, right_bottom, right_top, (120, 120, 120), 3)

        for i in range(6):
            y1 = int(h * (0.95 - i * 0.08))
            y2 = int(h * (0.90 - i * 0.08))
            x1 = int(w * 0.50 - i * 3)
            x2 = int(w * 0.50 + i * 3)
            cv2.line(frame, (x1, y1), (x2, y2), (170, 170, 170), 2)

    def _draw_sign_board(
        self,
        frame: np.ndarray,
        *,
        title: str,
        subtitle: str = "",
        board_color: tuple[int, int, int] = (235, 235, 235),
        text_color: tuple[int, int, int] = (10, 10, 10),
    ) -> tuple[int, int, int, int]:
        h, w = frame.shape[:2]
        x1 = int(w * 0.30)
        y1 = int(h * 0.10)
        x2 = int(w * 0.70)
        y2 = int(h * 0.40)

        cv2.rectangle(frame, (x1, y1), (x2, y2), board_color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), 4)

        if title:
            cv2.putText(
                frame,
                title,
                (x1 + 20, y1 + 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                text_color,
                3,
                cv2.LINE_AA,
            )

        if subtitle:
            cv2.putText(
                frame,
                subtitle,
                (x1 + 20, y2 - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                text_color,
                2,
                cv2.LINE_AA,
            )

        return x1, y1, x2, y2

    def _draw_go_marker(self, frame: np.ndarray, scene: TrainingScene) -> None:
        self._draw_sign_board(
            frame,
            title="GO",
            subtitle=scene.instruction or "Proceed",
            board_color=(230, 230, 230),
        )

    def _draw_direction_sign(self, frame: np.ndarray, scene: TrainingScene) -> None:
        x1, y1, x2, y2 = self._draw_sign_board(
            frame,
            title="DIRECTION",
            subtitle="Follow the arrow",
            board_color=(235, 235, 235),
        )

        center_y = int((y1 + y2) * 0.55)
        if scene.expected_action == "turn_left":
            start = (x2 - 45, center_y)
            end = (x1 + 45, center_y)
        else:
            start = (x1 + 45, center_y)
            end = (x2 - 45, center_y)

        cv2.arrowedLine(frame, start, end, (0, 0, 0), 18, tipLength=0.35)

    def _draw_text_instruction(self, frame: np.ndarray, scene: TrainingScene) -> None:
        text = scene.instruction or scene.expected_action.replace("_", " ").upper()
        self._draw_sign_board(
            frame,
            title=text,
            subtitle="Text instruction",
            board_color=(245, 245, 245),
        )

    def _draw_color_marker(self, frame: np.ndarray, scene: TrainingScene) -> None:
        color = (0, 180, 0)
        if "RED" in scene.instruction.upper() or scene.expected_action == "stop":
            color = (0, 0, 220)
        elif "BLUE" in scene.instruction.upper() or scene.expected_action == "turn_left":
            color = (220, 80, 0)
        elif "YELLOW" in scene.instruction.upper() or scene.expected_action == "turn_right":
            color = (0, 220, 220)

        x1, y1, x2, y2 = self._draw_sign_board(
            frame,
            title="COLOR CODE",
            subtitle=scene.instruction,
            board_color=(235, 235, 235),
        )

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        cv2.circle(frame, (cx, cy + 15), 45, color, -1)
        cv2.circle(frame, (cx, cy + 15), 45, (20, 20, 20), 3)

    def _draw_shape_marker(self, frame: np.ndarray, scene: TrainingScene) -> None:
        x1, y1, x2, y2 = self._draw_sign_board(
            frame,
            title="SHAPE CODE",
            subtitle=scene.instruction,
            board_color=(235, 235, 235),
        )

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2) + 20

        if "TRIANGLE" in scene.instruction.upper() or scene.expected_action == "turn_left":
            pts = np.array(
                [
                    [cx, cy - 55],
                    [cx - 65, cy + 50],
                    [cx + 65, cy + 50],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(frame, [pts], (30, 30, 30))
        else:
            cv2.rectangle(
                frame,
                (cx - 55, cy - 55),
                (cx + 55, cy + 55),
                (30, 30, 30),
                -1,
            )

    def _draw_blocked_path(self, frame: np.ndarray, scene: TrainingScene) -> None:
        h, w = frame.shape[:2]

        x1 = int(w * 0.36)
        y1 = int(h * 0.55)
        x2 = int(w * 0.64)
        y2 = int(h * 0.90)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (25, 25, 25), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 3)

        cv2.putText(
            frame,
            "BLOCKED",
            (x1 + 15, y1 + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (230, 230, 230),
            3,
            cv2.LINE_AA,
        )

    def _draw_stop_sign(self, frame: np.ndarray, scene: TrainingScene) -> None:
        h, w = frame.shape[:2]
        cx = int(w * 0.50)
        cy = int(h * 0.25)
        radius = 85

        pts = []
        for i in range(8):
            angle = math.radians(22.5 + i * 45)
            pts.append(
                [
                    int(cx + radius * math.cos(angle)),
                    int(cy + radius * math.sin(angle)),
                ]
            )

        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(frame, [poly], (0, 0, 210))
        cv2.polylines(frame, [poly], True, (255, 255, 255), 5)

        cv2.putText(
            frame,
            "STOP",
            (cx - 72, cy + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.7,
            (255, 255, 255),
            5,
            cv2.LINE_AA,
        )

    def _draw_maze_choice(self, frame: np.ndarray, scene: TrainingScene) -> None:
        h, w = frame.shape[:2]

        cv2.putText(
            frame,
            "CHOOSE PATH",
            (int(w * 0.30), int(h * 0.18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (240, 240, 240),
            3,
            cv2.LINE_AA,
        )

        cv2.arrowedLine(
            frame,
            (int(w * 0.48), int(h * 0.72)),
            (int(w * 0.25), int(h * 0.62)),
            (220, 220, 220),
            10,
            tipLength=0.35,
        )
        cv2.arrowedLine(
            frame,
            (int(w * 0.52), int(h * 0.72)),
            (int(w * 0.75), int(h * 0.62)),
            (220, 220, 220),
            10,
            tipLength=0.35,
        )

        label = "LEFT CLEAR" if scene.expected_action == "turn_left" else "RIGHT CLEAR"
        cv2.putText(
            frame,
            label,
            (int(w * 0.34), int(h * 0.38)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (240, 240, 240),
            3,
            cv2.LINE_AA,
        )

    def _draw_unknown_puzzle(self, frame: np.ndarray, scene: TrainingScene) -> None:
        self._draw_sign_board(
            frame,
            title="PUZZLE",
            subtitle=scene.instruction or "Interpret visual cue",
            board_color=(235, 235, 235),
        )

    def _draw_hud(self, frame: np.ndarray, scene: TrainingScene) -> None:
        h, _w = frame.shape[:2]

        # ANSWER-LEAK GUARD: the HUD must never paint scene.name (the VLM can
        # OCR "left_arrow" off the corner) or last_action (lets the model
        # parrot its own previous answer during the success streak). Only the
        # step counter is safe to display.
        text_lines = [
            f"TrainingSim step={self.step}",
        ]

        y = h - 70
        for line in text_lines:
            cv2.putText(
                frame,
                line,
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                2,
                cv2.LINE_AA,
            )
            y += 24

    def _render_depth(self, scene: TrainingScene) -> np.ndarray:
        depth = np.full(
            (self.image_height, self.image_width),
            20.0,
            dtype=np.float32,
        )

        if scene.scene_type.lower() == "blocked_path":
            h, w = depth.shape[:2]
            x1 = int(w * 0.36)
            y1 = int(h * 0.55)
            x2 = int(w * 0.64)
            y2 = int(h * 0.90)
            depth[y1:y2, x1:x2] = 2.0

        if scene.scene_type.lower() == "stop":
            h, w = depth.shape[:2]
            depth[int(h * 0.55):, int(w * 0.35):int(w * 0.65)] = 6.0

        return depth