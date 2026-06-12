# Architecture

How the autonomy agent is put together, and the algorithm behind each component.
This documents the **current** build: a two-loop, vision-only system with a real
local VLM. This is the version that completed the full training sim run on real
pixels (no answer leaks, every override labeled `source=vllm_vlm`).

The whole system reduces to one sentence: **a fast rule-based loop drives at
10 Hz and never blocks, while a background VLM interprets hard scenes and
arbitration decides, every step, whose answer to trust.**

## System overview

```mermaid
flowchart TD
    SIM["Simulator adapter<br/>frame + telemetry + depth"]
    LOOP["Fast control loop (run_agent, 10 Hz)"]
    PERC["Perception<br/>frame to cue + confidence"]
    SM["State machine<br/>cue to fast state"]
    GATE["Reasoning gate<br/>worth thinking about?"]
    WORKER["Reasoning worker<br/>(background thread)"]
    VLM["VLM reasoner<br/>Qwen2.5-VL-3B via vLLM :8001"]
    RS[("ReasoningState<br/>latest result, locked")]
    ARB["Arbitration<br/>fast state vs reasoning"]
    CTRL["Controller<br/>state to joystick command"]
    LOG[("JSONL log + frames<br/>full decision trace")]

    SIM --> LOOP --> PERC --> SM --> ARB
    PERC --> GATE -->|"submit frame"| WORKER --> VLM --> RS
    RS -->|"latest"| ARB
    ARB --> CTRL -->|"send_command"| SIM
    LOOP --> LOG
```

Two properties matter most:

1. **The fast loop never waits.** The VLM takes ~1.3 s per inference; the loop
   ticks every 0.1 s. The worker runs in its own thread with a depth-1 queue
   (newest frame wins) and exception isolation, so a slow or crashed inference
   can never stall or kill control.
2. **Steps are time.** `agent.loop_hz` rate-limits the loop, so
   `max_reasoning_age_steps: 18` means a real 1.8 s freshness budget. Without
   this, in-process sims spin at hundreds of Hz and every real VLM result
   arrives "stale".

## Fast loop, per step (`agent/main_loop.py`)

```mermaid
flowchart TD
    A["tick (rate-limited to loop_hz)"] --> B["mission status; stop if inactive"]
    B --> C["read frame, telemetry, optional depth"]
    C --> D["perception: cue + confidence"]
    D --> E["state machine: fast state"]
    D --> F{"reasoning gate fires?"}
    F -->|yes| G["submit frame to worker<br/>(non-blocking)"]
    F -->|no| H
    G --> H["arbitrate fast state vs latest reasoning"]
    E --> H
    H --> I["controller: state to command"]
    I --> J["send command to adapter"]
    J --> K["save frame, log full step trace"]
    K -->|"sleep remainder of tick"| A
```

## Perception (`agent/perception.py`)

Two backends behind one seam, selected by `perception.backend` in config:

- **mock**: reads the cue from telemetry. Development plumbing only; cannot
  work on a real sim and must never be presented as vision.
- **cv**: real pixel work. Geometry and gating, not semantics; its job is to
  catch the easy cases fast and to say "unknown" honestly so the VLM gate fires.

```mermaid
flowchart TD
    F["frame (+ optional depth)"] --> D{"depth available and<br/>nearest &lt; obstacle_distance_m?"}
    D -->|yes| OBS["cue = obstacle<br/>(conf 0.70 to 0.98 by closeness)"]
    D -->|"no depth"| B{"dark mass fills<br/>lower-center view?"}
    B -->|yes| OBS
    D -->|"depth clear"| C
    B -->|no| C{"largest strong color blob<br/>&gt;= min_blob_fraction?"}
    C -->|yes| CUE["cue from color_to_cue map<br/>red stop, green go, blue left, yellow right<br/>conf = 0.5 + 5 x blob fraction"]
    C -->|no| U["cue = unknown (0.30)<br/>which trips the VLM gate"]
```

Tuning note: `min_blob_fraction` is 0.015 in the training sim config because
the green marker covers only 1.85% of the frame (verified empirically by
running the renderer through CVPerception; see `tools/green_marker_repro.py`).

## State machine (`agent/state_machine.py`)

Confidence gate, then a config-driven cue-to-state map
(`perception.cue_to_state`, remappable in YAML on event day). Anything below
`perception.min_confidence` or unmapped falls to `safe_slow`.

| cue | state |
|-----|-------|
| stop | stop |
| obstacle | avoid_obstacle |
| left | turn_left |
| right | turn_right |
| go | drive_forward |
| unknown / unmapped / low confidence | safe_slow |

## Reasoning gate (`agent/reasoning_gate.py`)

Decides whether the current frame is worth a slow, expensive VLM call:

- cue is semantic (`unknown`, `sign`, `puzzle`) -> yes
- perception confidence below `reasoning.min_confidence` -> yes
- otherwise -> no

The two confidence thresholds are different knobs: `reasoning.min_confidence`
gates **escalation to** the VLM; `arbitration.min_reasoning_confidence` gates
**acceptance of** its answer.

## VLM reasoner (`agent/reasoner.py`)

Providers: `vllm` (real: Qwen2.5-VL-3B on port 8001; port 8000 belongs to the
organizers' sim), `mock` (deterministic, for tests), `disabled`.

The prompt is **whitelist-only**: telemetry contributes `step`, `speed`,
`heading` and perception contributes `cue`, `confidence`, `backend`. Nothing
else can enter, because raw telemetry leaked scene names during development and
a correct answer read from text proves nothing about visual reasoning. The JSON
schema in the prompt is placeholder-only with explicit "never copy these
placeholders" and "do not invent signs" rules (a filled-in example caused the
3B model to parrot it on weak-evidence frames).

Every result is stamped with provenance (`source`), the cue it was computed for
(`cue_context`), and measured `latency_seconds`. Malformed output, timeouts, and
server errors all return structured unavailable results; nothing throws into
the worker.

## Arbitration (`agent/arbitration.py`)

The trust decision, every step:

```mermaid
flowchart TD
    A["fast state + latest reasoning"] --> S{"fast state is safety-critical?<br/>stop / avoid_obstacle / emergency_stop"}
    S -->|yes| SAFE["keep fast state<br/>safety_state_has_priority"]
    S -->|no| V{"result available and<br/>action valid?"}
    V -->|no| P
    V -->|yes| CF{"confidence &gt;=<br/>min_reasoning_confidence?"}
    CF -->|no| P
    CF -->|yes| CTX{"cue_context matches<br/>the live cue?"}
    CTX -->|no| P
    CTX -->|yes| AGE{"age &lt;=<br/>max_reasoning_age_steps?"}
    AGE -->|no| P
    AGE -->|yes| OV["reasoning_override:<br/>use the VLM's action"]
    P{"was reasoning requested<br/>this step?"}
    P -->|yes| HOLD["hold at safe_slow<br/>holding_for_reasoning:why"]
    P -->|no| FAST["keep fast state<br/>(named rejection reason)"]
```

Priority order: **safety beats reasoning, context beats freshness, and when in
doubt the agent slows down and thinks** rather than racing past a puzzle. Every
rejection carries a named reason (`reasoning_context_mismatch`,
`reasoning_result_too_old`, ...) that flows into logs, the dashboard, and the
plain-language `decision_explanation`.

Known limitation: cue granularity is coarse. Two different puzzles that both
cue `unknown` will pass the context check, so a stale cross-scene override can
still slip through inside the age window; the age check is the backstop.

## Controller (`agent/controller.py`)

State to joystick command (`throttle` 0..1, `steering` -1..1, `brake` 0..1)
from `controller:` in config, with built-in fallbacks and a hard safety clamp:
`safe_slow` can never exceed 0.1 throttle regardless of config mistakes.
Config note: states sit **directly** under `controller:`; an extra `commands:`
level is silently ignored.

## Mission memory and explanations

`mission_memory.py` keeps short-term, fully inspectable state (event-based
counters: a turn held for 10 steps is one turn, not ten) and infers a mission
phase. `mission_planner.py` turns each step's arbitration outcome into one
plain-language `decision_explanation` sentence, including the hold and
context-mismatch cases. No ML, no hidden state; this is the explainability
layer the judging weights.

## Logging

One JSONL event per step with the full trace: telemetry, perception, raw and
final state, arbitration reason, reasoning action / confidence / source / age /
latency / cue_context, mission context, command, `loop_dt_seconds`, and the
saved frame path. The encoder is numpy-safe. Provenance is never inferred
downstream: the dashboard and CSV display the logged `source` or say it is
unknown.

## Adapters

`adapters/base.py` defines the contract every adapter satisfies:
`get_frame / get_telemetry / send_command / get_mission_status`
(+ optional `get_depth`, `close`).

| Adapter | Purpose |
|---------|---------|
| `mock_adapter.py` | Synthetic scenarios for tests and the demo pipeline |
| `training_sim_adapter.py` | Rendered visual-puzzle scenes (signs, text, color/shape markers, obstacles); answers recoverable only from pixels; HUD paints the step count only (answer-leak guard) |
| `http_sim_adapter.py` | Pattern A organizers' dialect: FastAPI on :8000, X-API-Key, polling feed; every path and JSON key config-driven so event day means editing YAML, not code |
| `mavlink_rover_adapter.py` | Pattern B organizers' dialect: ArduPilot SITL over pymavlink. Rover MANUAL_CONTROL uses y=steering, z=throttle (verified against ArduPilot source); every bring-up stage confirms its own action and fails with a named reason |
| `carla_adapter.py` | CARLA 0.9.x with RGB + depth + collision sensor, synchronous mode |
| `hackathon_adapter.py` | Skeleton for an unknown event-day API |

## Tools

| Tool | Purpose |
|------|---------|
| `tools/test_reasoner.py` | Standalone VLM harness, 4 synthetic scenes; run all 4, never one (single-scene tests hid the prompt-anchoring bug); prints recommended `max_reasoning_age_steps` from measured latency |
| `tools/replay_run.py` | Read-only step-by-step replay of a recorded log (full or compact, paced, filterable); never launches an agent |
| `tools/run_demo.py` | Demo + summary + optional CSV export + optional replay |
| `tools/summarize_run.py` | Aggregate counts for a run log |
| `tools/export_run_csv.py` | Judge-facing CSV including reasoning source, cue context, latency |
| `tools/validate_adapter.py` | Runs an adapter and checks the runtime contract on the produced log |
| `tools/preview_training_sim.py` | One frame per scene without running the agent |
| `tools/green_marker_repro.py` | Deterministic perception-threshold repro |

## Hard principles

- No hard-coded puzzle answers; answers are only recoverable from pixels.
- `expected_action` never appears in telemetry the agent reads; the VLM prompt
  whitelists telemetry keys.
- Mock and oracle output is never dressed up as visual reasoning; provenance is
  labeled honestly in every log row, dashboard card, and CSV row.
- Explainability is a first-class deliverable, not an afterthought.
- Structural fixes before cosmetic ones; every bring-up step verifies its own
  action.

## Known gaps

- No gz-transport video source in the mavlink adapter (needed only if the
  event is Pattern B **with** a camera; the Calgary stack has none).
- No hold-expiry fallback: a dead vLLM server plus a persistent semantic cue
  holds at `safe_slow` indefinitely (visible in logs via named reasons; no
  startup health check in the reasoner yet).
- Cue-context granularity is coarse (see Arbitration).
- `training_sim` scene `duration_steps` is loaded but unused (scenes advance on
  success streak or wrong-command budget).
- `logging.*` config keys (`log_dir`, `frame_dir`, `save_frames`, `enabled`)
  are not yet wired into the loggers; defaults happen to match.
- Adapters do not formally inherit the `SimulatorAdapter` ABC; the runtime
  contract is enforced by `tools/validate_adapter.py` instead.
