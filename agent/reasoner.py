# agent/reasoner.py

from __future__ import annotations

import base64
import json
import time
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


# Only these telemetry/perception keys may enter the VLM prompt.
#
# WHY THIS EXISTS: dumping raw telemetry into the prompt leaked the answer.
# The training sim's telemetry carries scene_name ("left_arrow"), scene_index,
# and last_action; a real hackathon sim may carry similar hints. If the model
# can read "left_arrow" as text, a correct answer proves nothing about visual
# reasoning, and on event day unknown organizer fields would flow in unseen.
# Answers must only be recoverable from pixels.
PROMPT_TELEMETRY_KEYS = ("step", "speed", "heading")
PROMPT_PERCEPTION_KEYS = ("cue", "confidence", "backend")


def _truncate(text: Any, limit: int = 200) -> str:
    s = str(text)
    return s if len(s) <= limit else s[: limit - 3] + "..."


class VLMReasoner:
    """
    Vision-language reasoning wrapper.

    Supported providers:
      - disabled: always unavailable
      - mock: deterministic semantic behavior for tests/demo
      - vllm: local OpenAI-compatible vLLM server

    The main loop should not depend on provider-specific details.
    vLLM can fail, timeout, or return invalid JSON without crashing control.

    Every result is stamped with:
      - source: provenance ("vllm_vlm" / "mock_vlm" / "disabled")
      - cue_context: the perception cue the analysis was requested for, so
        arbitration can reject results whose context no longer matches
      - latency_seconds (vllm only): measured inference time, for tuning
        arbitration.max_reasoning_age_steps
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
        # Defaults match the real deployment: Qwen2.5-VL-3B on port 8001.
        # Port 8000 belongs to the organizers' sim; never default to it.
        self.model = reasoning_cfg.get("model", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.base_url = reasoning_cfg.get("base_url", "http://localhost:8001/v1")
        self.api_key = reasoning_cfg.get("api_key", "token-abc123")
        self.timeout_seconds = float(reasoning_cfg.get("request_timeout_seconds", 20))
        self.max_output_tokens = int(reasoning_cfg.get("max_output_tokens", 200))

        # STARTUP HEALTH CHECK (vllm only): a dead server otherwise surfaces
        # only as endless holding_for_reasoning rows mid-run. Fail LOUD at
        # startup instead. Non-fatal by design: the agent still runs with its
        # safe degraded behavior; the operator just knows immediately.
        self.server_healthy: bool | None = None
        if self.enabled and self.provider == "vllm":
            self.server_healthy = self._health_check()

    def _health_check(self) -> bool:
        """Ping the vLLM server's /models endpoint. Never raises."""
        import requests

        url = self.base_url.rstrip("/") + "/models"
        banner = "=" * 70
        try:
            r = requests.get(
                url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=3.0,
            )
            r.raise_for_status()
            served = [m.get("id") for m in (r.json().get("data") or [])]
            if self.model in served:
                print(
                    f"[reasoner] vLLM healthy at {self.base_url}, "
                    f"serving {self.model}"
                )
                return True
            print(banner)
            print(
                f"[reasoner] WARNING: vLLM at {self.base_url} is up but does "
                f"NOT serve {self.model!r} (it serves {served}). Every "
                f"request will 404. Fix reasoning.model or restart vLLM."
            )
            print(banner)
            return False
        except Exception as exc:
            print(banner)
            print(
                f"[reasoner] WARNING: vLLM server UNREACHABLE at {url}: "
                f"{exc!r}. The agent will run, but every semantic cue will "
                f"hold at safe_slow forever "
                f"(holding_for_reasoning:no_reasoning_available). Start the "
                f"server, or set reasoning.provider: mock for plumbing runs."
            )
            print(banner)
            return False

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

        cue_context = perception.get("cue")

        if not self.enabled:
            return self._stamp(
                build_reasoning_result(
                    available=False,
                    action=None,
                    confidence=0.0,
                    reason="reasoning_disabled",
                    source="disabled",
                    puzzle_type="none",
                    frame_id=frame_id,
                ),
                cue_context,
            )

        if self.provider == "disabled":
            return self._stamp(
                build_reasoning_result(
                    available=False,
                    action=None,
                    confidence=0.0,
                    reason="reasoning_provider_disabled",
                    source="disabled",
                    puzzle_type="none",
                    frame_id=frame_id,
                ),
                cue_context,
            )

        if self.provider == "mock":
            return self._stamp(
                self._analyze_mock(
                    frame=frame,
                    telemetry=telemetry,
                    perception=perception,
                    frame_id=frame_id,
                ),
                cue_context,
            )

        if self.provider == "vllm":
            return self._stamp(
                self._analyze_vllm(
                    frame=frame,
                    telemetry=telemetry,
                    perception=perception,
                    frame_id=frame_id,
                ),
                cue_context,
            )

        return self._stamp(
            build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"unknown_reasoning_provider:{self.provider}",
                source=str(self.provider),
                puzzle_type="unknown",
                frame_id=frame_id,
            ),
            cue_context,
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

    @staticmethod
    def _stamp(result: dict[str, Any], cue_context: Any) -> dict[str, Any]:
        result["cue_context"] = cue_context
        return result

    # ---- mock provider ----------------------------------------------------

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

    # ---- vllm provider ------------------------------------------------------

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
                reason=f"vllm_error:frame_encode_failed:{_truncate(exc)}",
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

        started = time.monotonic()
        try:
            data = self._post_chat_completion(payload)
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:
            result = build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_error:{_truncate(exc)}",
                source="vllm_vlm",
                risk="unknown",
                puzzle_type="unknown",
                frame_id=frame_id,
            )
            result["latency_seconds"] = round(time.monotonic() - started, 3)
            return result

        latency = round(time.monotonic() - started, 3)
        result = self._parse_vllm_content(content, frame_id=frame_id)
        result["latency_seconds"] = latency
        return result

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
        # WHITELIST ONLY. Raw telemetry leaks answers (scene names, expected
        # actions, organizer hints). See PROMPT_TELEMETRY_KEYS comment above.
        safe_telemetry = {
            key: telemetry.get(key) for key in PROMPT_TELEMETRY_KEYS
            if telemetry.get(key) is not None
        }
        safe_perception = {
            key: perception.get(key) for key in PROMPT_PERCEPTION_KEYS
            if perception.get(key) is not None
        }

        telemetry_json = json.dumps(safe_telemetry, sort_keys=True)
        perception_json = json.dumps(safe_perception, sort_keys=True)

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
- Base your decision ONLY on what is actually visible in the image.
- If NO sign, arrow, text, or obstacle is visible, do not invent one; choose
  drive_forward with puzzle_type "none" if the path looks clear.
- If the image is unclear, use low confidence and puzzle_type "unknown".
- If there is an obstacle, blocked path, danger, or stop sign, prefer stop or avoid_obstacle.
- If there is a clear left/right sign or arrow, choose the matching turn.
- If there is text instruction, follow the instruction only if it is clear.
- If there is a maze/path choice, choose the safest visible path.
- Confidence must reflect your actual certainty; do not default to a high value.

Context (vehicle state only; contains no scene information):
frame_id: {frame_id}
telemetry: {telemetry_json}
perception: {perception_json}

Required JSON format. This shows FORMAT ONLY; every value below is a
placeholder. NEVER copy these placeholders into your answer:
{{
  "action": "<one of: drive_forward, turn_left, turn_right, stop, avoid_obstacle>",
  "confidence": <number 0.0 to 1.0 reflecting actual certainty>,
  "reason": "<one short sentence describing what is actually visible>",
  "observations": ["<visible element>", "<visible element>"],
  "risk": "<one of: low, medium, high, unknown>",
  "puzzle_type": "<one of the valid puzzle_type values>"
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
            raise RuntimeError(f"http_{exc.code}:{_truncate(error_body)}") from exc

        except urllib.error.URLError as exc:
            raise RuntimeError(f"connection_failed:{_truncate(exc)}") from exc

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
                reason=f"vllm_bad_json:{_truncate(exc)}",
                source="vllm_vlm",
                risk="unknown",
                puzzle_type="unknown",
                frame_id=frame_id,
            )

        action = parsed.get("action")
        confidence = clamp_confidence(parsed.get("confidence", 0.0))
        reason = _truncate(parsed.get("reason", "vllm_no_reason"), 300)
        observations = normalize_observations(parsed.get("observations", []))
        risk = normalize_risk(parsed.get("risk", "unknown"))
        puzzle_type = normalize_puzzle_type(parsed.get("puzzle_type", "unknown"))

        if action not in VALID_ACTIONS:
            return build_reasoning_result(
                available=False,
                action=None,
                confidence=0.0,
                reason=f"vllm_invalid_action:{_truncate(action, 50)}",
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