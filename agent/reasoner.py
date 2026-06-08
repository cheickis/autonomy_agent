from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


VALID_ACTIONS = {
    "drive_forward",
    "turn_left",
    "turn_right",
    "stop",
    "avoid_obstacle",
}


@dataclass
class ReasoningResult:
    available: bool
    action: str | None
    confidence: float
    reason: str
    source: str = "disabled"
    observations: list[str] | None = None
    risk: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "action": self.action,
            "confidence": self.confidence,
            "reason": self.reason,
            "source": self.source,
            "observations": self.observations or [],
            "risk": self.risk,
        }


class VLMReasoner:
    """
    Vision-language reasoning wrapper.

    Supported providers:
      - disabled: always unavailable
      - mock: deterministic rule-based behavior for tests/demo
      - vllm: local OpenAI-compatible vLLM server

    This class is intentionally safe:
      - vLLM errors do not crash the autonomy loop
      - invalid model JSON does not crash the autonomy loop
      - invalid actions are rejected
      - arbitration still decides whether reasoning is used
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
        self.timeout_seconds = float(
            reasoning_cfg.get("request_timeout_seconds", 8)
        )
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
        """
        Main public method used by ReasoningWorker.

        Keep this signature flexible so older tests/fakes and newer worker
        code remain compatible.
        """
        if config:
            self.config = config

        if not self.enabled:
            return ReasoningResult(
                available=False,
                action=None,
                confidence=0.0,
                reason="reasoning_disabled",
                source="disabled",
            ).to_dict()

        if self.provider == "disabled":
            return ReasoningResult(
                available=False,
                action=None,
                confidence=0.0,
                reason="reasoning_provider_disabled",
                source="disabled",
            ).to_dict()

        if self.provider == "mock":
            return self._analyze_mock(
                frame=frame,
                telemetry=telemetry or {},
                perception=perception or {},
                frame_id=frame_id,
            )

        if self.provider == "vllm":
            return self._analyze_vllm(
                frame=frame,
                telemetry=telemetry or {},
                perception=perception or {},
                frame_id=frame_id,
            )

        return ReasoningResult(
            available=False,
            action=None,
            confidence=0.0,
            reason=f"unknown_reasoning_provider:{self.provider}",
            source=self.provider,
        ).to_dict()

    def analyze_frame(
        self,
        frame: np.ndarray | None = None,
        telemetry: dict[str, Any] | None = None,
        perception: dict[str, Any] | None = None,
        frame_id: int | None = None,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Compatibility alias for older code that may call analyze_frame().
        """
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

            # Legacy semantic demo behavior used by tests:
            # When no semantic cue is available, infer the instruction from step ranges.
            if mock_semantic_demo and not cue and not scenario:
                if 10 <= step < 20:
                    return ReasoningResult(
                        available=True,
                        action="turn_left",
                        confidence=0.92,
                        reason="mock_semantic_demo_step_range_left",
                        source="mock_vlm",
                        observations=[f"step={step}"],
                        risk="low",
                    ).to_dict()

                if 30 <= step < 40:
                    return ReasoningResult(
                        available=True,
                        action="turn_right",
                        confidence=0.9,
                        reason="mock_semantic_demo_step_range_right",
                        source="mock_vlm",
                        observations=[f"step={step}"],
                        risk="low",
                    ).to_dict()

                if 50 <= step < 60:
                    return ReasoningResult(
                        available=True,
                        action="stop",
                        confidence=0.95,
                        reason="mock_semantic_demo_step_range_stop",
                        source="mock_vlm",
                        observations=[f"step={step}"],
                        risk="low",
                    ).to_dict()

            if "left" in text:
                action = "turn_left"
                reason = "mock_reasoner_detected_left_instruction"
                confidence = 0.9
            elif "right" in text:
                action = "turn_right"
                reason = "mock_reasoner_detected_right_instruction"
                confidence = 0.9
            elif "stop" in text:
                action = "stop"
                reason = "mock_reasoner_detected_stop_instruction"
                confidence = 0.95
            elif "obstacle" in text:
                action = "avoid_obstacle"
                reason = "mock_reasoner_detected_obstacle"
                confidence = 0.85
            elif "go" in text:
                action = "drive_forward"
                reason = "mock_reasoner_detected_go_instruction"
                confidence = 0.8
            else:
                return ReasoningResult(
                    available=False,
                    action=None,
                    confidence=0.0,
                    reason="mock_reasoner_no_semantic_instruction",
                    source="mock_vlm",
                ).to_dict()

            return ReasoningResult(
                available=True,
                action=action,
                confidence=confidence,
                reason=reason,
                source="mock_vlm",
                observations=[f"cue={cue}", f"scenario={scenario}"],
                risk="low",
            ).to_dict()

    def _analyze_vllm(
        self,
        frame: np.ndarray | None,
        telemetry: dict[str, Any],
        perception: dict[str, Any],
        frame_id: int | None,
    ) -> dict[str, Any]:
        if frame is None:
            return ReasoningResult(
                available=False,
                action=None,
                confidence=0.0,
                reason="vllm_error:no_frame",
                source="vllm_vlm",
            ).to_dict()

        try:
            image_url = self._frame_to_data_url(frame)
        except Exception as exc:
            return ReasoningResult(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_error:frame_encode_failed:{exc}",
                source="vllm_vlm",
            ).to_dict()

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
            return ReasoningResult(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_error:{exc}",
                source="vllm_vlm",
            ).to_dict()

        return self._parse_vllm_content(content)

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
You are the local vision reasoning module for a communication-denied autonomous vehicle.

Your job is to inspect the image and choose the safest high-level action.

Valid actions:
- drive_forward
- turn_left
- turn_right
- stop
- avoid_obstacle

Rules:
- Return JSON only.
- Do not include markdown.
- Do not include explanations outside JSON.
- If the image is unclear, choose low confidence.
- If there is an obstacle, blocked path, danger, or stop sign, prefer stop or avoid_obstacle.
- If there is a clear left/right sign or arrow, choose the matching turn.
- If there is no useful instruction and the path looks safe, choose drive_forward with moderate confidence.

Context:
frame_id: {frame_id}
telemetry: {telemetry_json}
perception: {perception_json}

Required JSON schema:
{{
  "action": "drive_forward",
  "confidence": 0.0,
  "reason": "short explanation",
  "observations": ["short visual observation"],
  "risk": "low"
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
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
            ) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"http_{exc.code}:{error_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"connection_failed:{exc}") from exc

    def _parse_vllm_content(self, content: str) -> dict[str, Any]:
        try:
            parsed = self._extract_json(content)
        except Exception as exc:
            return ReasoningResult(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_bad_json:{exc}",
                source="vllm_vlm",
            ).to_dict()

        action = parsed.get("action")
        confidence = parsed.get("confidence", 0.0)
        reason = str(parsed.get("reason", "vllm_no_reason"))

        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0

        confidence = max(0.0, min(1.0, confidence))

        if action not in VALID_ACTIONS:
            return ReasoningResult(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_invalid_action:{action}",
                source="vllm_vlm",
            ).to_dict()

        observations = parsed.get("observations", [])
        if not isinstance(observations, list):
            observations = [str(observations)]

        risk = parsed.get("risk")
        if risk is not None:
            risk = str(risk)

        return ReasoningResult(
            available=True,
            action=action,
            confidence=confidence,
            reason=reason,
            source="vllm_vlm",
            observations=[str(item) for item in observations],
            risk=risk,
        ).to_dict()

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