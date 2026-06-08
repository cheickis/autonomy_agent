from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np

from agent.puzzle_schema import (
    VALID_ACTIONS,
    build_reasoning_result,
    clamp_confidence,
    normalize_observations,
    normalize_puzzle_type,
    normalize_risk,
)


class VLMReasoner:
    """
    Vision-language reasoning wrapper.

    Supported providers:
      - disabled: always unavailable
      - mock: deterministic semantic behavior for tests/demo
      - vllm: local OpenAI-compatible vLLM server

    The main loop should not depend on provider-specific details.
    vLLM can fail, timeout, or return invalid JSON without crashing control.
    """

    def __init__(
        self,
        enabled: bool = False,
        provider: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.enabled = enabled
        self.config = config or {}

        reasoning_cfg = self.config.get("reasoning", {}) if self.config else {}

        self.provider = provider or reasoning_cfg.get("provider", "mock")
        self.model = reasoning_cfg.get("model", "llava-hf/llava-1.5-7b-hf")
        self.base_url = reasoning_cfg.get("base_url", "http://localhost:8000/v1")
        self.api_key = reasoning_cfg.get("api_key", "token-abc123")
        self.timeout_seconds = float(reasoning_cfg.get("request_timeout_seconds", 8))
        self.max_output_tokens = int(reasoning_cfg.get("max_output_tokens", 200))

    def analyze(
        self,
        frame: np.ndarray | None = None,
        telemetry: dict[str, Any] | None = None,
        perception: dict[str, Any] | None = None,
        frame_id: int | None = None,
        config: dict[str, Any] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        if config:
            self.config = config

        telemetry = telemetry or {}
        perception = perception or {}

        if frame_id is None:
            step = telemetry.get("step")
            if isinstance(step, int):
                frame_id = step

        if not self.enabled:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason="reasoning_disabled",
                source="disabled",
                puzzle_type="none",
                frame_id=frame_id,
            )

        if self.provider == "disabled":
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason="reasoning_provider_disabled",
                source="disabled",
                puzzle_type="none",
                frame_id=frame_id,
            )

        if self.provider == "mock":
            return self._analyze_mock(
                frame=frame,
                telemetry=telemetry,
                perception=perception,
                frame_id=frame_id,
            )

        if self.provider == "vllm":
            return self._analyze_vllm(
                frame=frame,
                telemetry=telemetry,
                perception=perception,
                frame_id=frame_id,
            )

        return build_reasoning_result(
            available=False,
            action=None,
            confidence=0.0,
            reason=f"unknown_reasoning_provider:{self.provider}",
            source=self.provider,
            puzzle_type="unknown",
            frame_id=frame_id,
        )

    def analyze_frame(
        self,
        frame: np.ndarray | None = None,
        telemetry: dict[str, Any] | None = None,
        perception: dict[str, Any] | None = None,
        frame_id: int | None = None,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.analyze(
            frame=frame,
            telemetry=telemetry,
            perception=perception,
            frame_id=frame_id,
            config=config,
            **kwargs,
        )

    def _analyze_mock(
        self,
        frame: np.ndarray | None,
        telemetry: dict[str, Any],
        perception: dict[str, Any],
        frame_id: int | None,
    ) -> dict[str, Any]:
        reasoning_cfg = self.config.get("reasoning", {}) if self.config else {}
        mock_semantic_demo = bool(reasoning_cfg.get("mock_semantic_demo", False))

        cue = str(perception.get("cue", "")).lower()
        scenario = str(telemetry.get("scenario", "")).lower()
        step = int(telemetry.get("step", 0))

        text = f"{cue} {scenario}"

        if mock_semantic_demo and not cue and not scenario:
            if 10 <= step < 20:
                return build_reasoning_result(
                    available=True,
                    action="turn_left",
                    confidence=0.92,
                    reason="mock_semantic_demo_step_range_left",
                    source="mock_vlm",
                    observations=["legacy demo step range indicates left turn", f"step={step}"],
                    risk="low",
                    puzzle_type="direction_sign",
                    frame_id=frame_id,
                )

            if 30 <= step < 40:
                return build_reasoning_result(
                    available=True,
                    action="turn_right",
                    confidence=0.90,
                    reason="mock_semantic_demo_step_range_right",
                    source="mock_vlm",
                    observations=["legacy demo step range indicates right turn", f"step={step}"],
                    risk="low",
                    puzzle_type="direction_sign",
                    frame_id=frame_id,
                )

            if 50 <= step < 60:
                return build_reasoning_result(
                    available=True,
                    action="stop",
                    confidence=0.95,
                    reason="mock_semantic_demo_step_range_stop",
                    source="mock_vlm",
                    observations=["legacy demo step range indicates stop", f"step={step}"],
                    risk="high",
                    puzzle_type="stop_instruction",
                    frame_id=frame_id,
                )

        if "left" in text:
            return build_reasoning_result(
                available=True,
                action="turn_left",
                confidence=0.90,
                reason="mock_reasoner_detected_left_instruction",
                source="mock_vlm",
                observations=[f"cue={cue}", f"scenario={scenario}", "left instruction detected"],
                risk="low",
                puzzle_type="direction_sign",
                frame_id=frame_id,
            )

        if "right" in text:
            return build_reasoning_result(
                available=True,
                action="turn_right",
                confidence=0.90,
                reason="mock_reasoner_detected_right_instruction",
                source="mock_vlm",
                observations=[f"cue={cue}", f"scenario={scenario}", "right instruction detected"],
                risk="low",
                puzzle_type="direction_sign",
                frame_id=frame_id,
            )

        if "stop" in text:
            return build_reasoning_result(
                available=True,
                action="stop",
                confidence=0.95,
                reason="mock_reasoner_detected_stop_instruction",
                source="mock_vlm",
                observations=[f"cue={cue}", f"scenario={scenario}", "stop instruction detected"],
                risk="high",
                puzzle_type="stop_instruction",
                frame_id=frame_id,
            )

        if "obstacle" in text or "blocked" in text:
            return build_reasoning_result(
                available=True,
                action="avoid_obstacle",
                confidence=0.85,
                reason="mock_reasoner_detected_obstacle",
                source="mock_vlm",
                observations=[f"cue={cue}", f"scenario={scenario}", "obstacle or blocked path detected"],
                risk="high",
                puzzle_type="obstacle",
                frame_id=frame_id,
            )

        if "go" in text:
            return build_reasoning_result(
                available=True,
                action="drive_forward",
                confidence=0.80,
                reason="mock_reasoner_detected_go_instruction",
                source="mock_vlm",
                observations=[f"cue={cue}", f"scenario={scenario}", "go instruction detected"],
                risk="low",
                puzzle_type="none",
                frame_id=frame_id,
            )

        if "puzzle" in text or "unknown" in text:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason="mock_reasoner_puzzle_unknown",
                source="mock_vlm",
                observations=[f"cue={cue}", f"scenario={scenario}", "semantic cue requires real VLM"],
                risk="unknown",
                puzzle_type="unknown",
                frame_id=frame_id,
            )

        return build_reasoning_result(
            available=False,
            action=None,
            confidence=0.0,
            reason="mock_reasoner_no_semantic_instruction",
            source="mock_vlm",
            observations=[f"cue={cue}", f"scenario={scenario}"],
            risk="unknown",
            puzzle_type="none",
            frame_id=frame_id,
        )

    def _analyze_vllm(
        self,
        frame: np.ndarray | None,
        telemetry: dict[str, Any],
        perception: dict[str, Any],
        frame_id: int | None,
    ) -> dict[str, Any]:
        if frame is None:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason="vllm_error:no_frame",
                source="vllm_vlm",
                risk="unknown",
                puzzle_type="unknown",
                frame_id=frame_id,
            )

        try:
            image_url = self._frame_to_data_url(frame)
        except Exception as exc:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_error:frame_encode_failed:{exc}",
                source="vllm_vlm",
                risk="unknown",
                puzzle_type="unknown",
                frame_id=frame_id,
            )

        prompt = self._build_prompt(
            telemetry=telemetry,
            perception=perception,
            frame_id=frame_id,
        )

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url,
                            },
                        },
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": self.max_output_tokens,
        }

        try:
            data = self._post_chat_completion(payload)
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_error:{exc}",
                source="vllm_vlm",
                risk="unknown",
                puzzle_type="unknown",
                frame_id=frame_id,
            )

        return self._parse_vllm_content(content, frame_id=frame_id)

    def _frame_to_data_url(self, frame: np.ndarray) -> str:
        if not isinstance(frame, np.ndarray):
            raise TypeError(f"expected numpy frame, got {type(frame)}")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected HxWx3 frame, got shape={frame.shape}")

        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("cv2.imencode returned false")

        b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def _build_prompt(
        self,
        telemetry: dict[str, Any],
        perception: dict[str, Any],
        frame_id: int | None,
    ) -> str:
        telemetry_json = json.dumps(telemetry, sort_keys=True)
        perception_json = json.dumps(perception, sort_keys=True)

        return f"""
You are the local visual puzzle reasoning module for a communication-denied autonomous vehicle.

Inspect the image and choose the safest high-level action.

Valid actions:
- drive_forward
- turn_left
- turn_right
- stop
- avoid_obstacle

Valid puzzle_type values:
- none
- direction_sign
- text_instruction
- blocked_path
- obstacle
- stop_instruction
- color_marker
- shape_marker
- maze_or_path_choice
- unknown

Valid risk values:
- low
- medium
- high
- unknown

Decision rules:
- Return JSON only.
- Do not include markdown.
- Do not include explanations outside JSON.
- If the image is unclear, use low confidence and puzzle_type "unknown".
- If there is an obstacle, blocked path, danger, or stop sign, prefer stop or avoid_obstacle.
- If there is a clear left/right sign or arrow, choose the matching turn.
- If there is text instruction, follow the instruction only if it is clear.
- If there is a maze/path choice, choose the safest visible path.
- If there is no useful instruction and the path looks safe, choose drive_forward with moderate confidence.

Context:
frame_id: {frame_id}
telemetry: {telemetry_json}
perception: {perception_json}

Required JSON schema:
{{
  "action": "turn_left",
  "confidence": 0.92,
  "reason": "The image shows a clear left arrow sign.",
  "observations": ["left arrow sign", "path appears clear"],
  "risk": "low",
  "puzzle_type": "direction_sign"
}}
""".strip()

    def _post_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        request = urllib.request.Request(
            url=url,
            data=body,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw)

        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"http_{exc.code}:{error_body}") from exc

        except urllib.error.URLError as exc:
            raise RuntimeError(f"connection_failed:{exc}") from exc

    def _parse_vllm_content(
        self,
        content: str,
        frame_id: int | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = self._extract_json(content)
        except Exception as exc:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_bad_json:{exc}",
                source="vllm_vlm",
                risk="unknown",
                puzzle_type="unknown",
                frame_id=frame_id,
            )

        action = parsed.get("action")
        confidence = clamp_confidence(parsed.get("confidence", 0.0))
        reason = str(parsed.get("reason", "vllm_no_reason"))
        observations = normalize_observations(parsed.get("observations", []))
        risk = normalize_risk(parsed.get("risk", "unknown"))
        puzzle_type = normalize_puzzle_type(parsed.get("puzzle_type", "unknown"))

        if action not in VALID_ACTIONS:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_invalid_action:{action}",
                source="vllm_vlm",
                observations=observations,
                risk=risk,
                puzzle_type=puzzle_type,
                frame_id=frame_id,
            )

        return build_reasoning_result(
            available=True,
            action=action,
            confidence=confidence,
            reason=reason,
            source="vllm_vlm",
            observations=observations,
            risk=risk,
            puzzle_type=puzzle_type,
            frame_id=frame_id,
        )

    def _extract_json(self, content: str) -> dict[str, Any]:
        content = content.strip()

        if content.startswith("```"):
            content = content.strip("`")
            content = content.replace("json", "", 1).strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError("no_json_object_found")

        candidate = content[start : end + 1]
        return json.loads(candidate)