# Architecture

How the autonomy agent is put together, and the algorithm behind each component.
This documents the **shipped two-loop build**: a fast rule-based control loop and
a gated background reasoning loop, combined by an arbiter. (An earlier revision of
this file described a single linear loop with a "target version" footnote. That
target is now the system described here.)

The whole system reduces to one sentence: **read a frame, decide what to do,
issue one command, log why, repeat** — with a vision-language model resolving the
scenes the cheap rules cannot, and an arbiter deciding every tick whom to trust.

---

## 1. System architecture

Two loops run concurrently against one shared reasoning slot.

The **fast loop** runs every tick at ~10 Hz and always emits a command. It never
calls the VLM directly and never blocks. The **reasoning loop** runs in a
background thread: it pulls selected frames off a queue, runs the VLM (seconds
per call), and writes the answer into the shared `ReasoningState`. The fast loop's
arbiter reads that slot each tick and decides whether to use it.

```mermaid
flowchart TD
    SIM["Simulator + adapter<br/>get_frame / get_telemetry / send_command"]
    CFG[("Config (YAML)<br/>thresholds, cue map, commands")]
    LOG[("Event logger<br/>JSONL + annotated frame per step")]

    subgraph FAST["FAST CONTROL LOOP  (run_agent, ~10 Hz, never blocks)"]
        direction TB
        PERC["Perception<br/>frame to cue + confidence"]
        SM["State machine<br/>cue to driving state"]
        GATE{"Reasoning gate<br/>worth escalating?"}
        ARB["Arbitration<br/>fast state vs VLM answer"]
        CTRL["Controller<br/>state to joystick command"]
    end

    subgraph SLOW["REASONING LOOP  (background thread)"]
        direction TB
        Q[["Queue (maxsize 1)<br/>latest frame wins"]]
        WORK["Reasoning worker<br/>exception-isolated, restarts"]
        VLM["VLMReasoner<br/>Qwen2.5-VL via vLLM"]
    end

    RSTATE[("ReasoningState<br/>latest answer + cue_context<br/>+ confidence + age + latency")]

    SIM --> PERC --> SM --> ARB --> CTRL -->|send_command| SIM
    PERC --> GATE
    GATE -->|escalate| Q --> WORK --> VLM --> RSTATE
    RSTATE -.->|read each tick| ARB
    CFG -.-> SM
    CFG -.-> GATE
    CFG -.-> ARB
    CFG -.-> CTRL
    ARB --> LOG

    classDef slow fill:#1B2A4A,stroke:#38BDF8,color:#E6EDF7;
    classDef fast fill:#16213A,stroke:#34D399,color:#E6EDF7;
    class PERC,SM,GATE,ARB,CTRL fast;
    class Q,WORK,VLM slow;
```

The adapter is the only component that knows how to talk to a specific simulator
or vehicle. Everything downstream of `get_frame` is target-agnostic.

---

## 2. The fast control loop, step by step

One synchronous pass per tick. The reasoning loop is fed but never waited on.

```mermaid
flowchart TD
    A["Each tick (~10 Hz)"] --> B["Read frame + telemetry (adapter)"]
    B --> C["Perception: frame to cue + confidence"]
    C --> D["State machine: cue to fast state"]
    C --> E{"Gate: escalate to VLM?"}
    E -->|yes| F["Submit frame to reasoning queue<br/>(non-blocking)"]
    E -->|no| G["(skip)"]
    D --> H["Arbitration: combine fast state<br/>with latest VLM answer"]
    F -.-> H
    H --> I["Controller: state to command"]
    I --> J["send_command to adapter"]
    J --> K["Log step: decision, source, reason, frame"]
    K -->|next tick| A
```

---

## 3. Perception (`agent/perception.py`)

Computes cheap pixel statistics and maps them to a **cue** with a confidence. The
CV backend reads real pixels (color blobs, brightness, left/right asymmetry,
depth); a mock backend is available for plumbing runs. If nothing matches, the cue
is `unknown` at low confidence, which is the signal that the scene needs the VLM.

```mermaid
flowchart TD
    F["frame (+ optional depth)"] --> X["compute features:<br/>color blobs, brightness,<br/>L/R asymmetry, depth"]
    X --> R["apply CV rules in priority order"]
    R --> Y{"a rule matched?"}
    Y -->|yes| C["cue = stop / obstacle / left / right / go<br/>with rule confidence"]
    Y -->|no| U["cue = unknown (low confidence)"]
```

Perception is deliberately cheap and **never decides the hard cases itself**. It
either recognizes a clear physical cue (an obstacle, a stop) or defers to the VLM
by emitting `unknown`.

---

## 4. State machine (`agent/state_machine.py`)

A confidence gate, then a config-driven cue-to-state map. Below threshold, or for
any unmapped cue, the state is `safe_slow`. All field access is defensive so a
single malformed packet from a real adapter cannot crash the loop.

```mermaid
flowchart TD
    I["cue + confidence"] --> C{"confidence &gt;= perception.min_confidence?"}
    C -->|no| SS["safe_slow"]
    C -->|yes| M["look up cue in cue_to_state map"]
    M --> H{"cue in map?"}
    H -->|yes| ST["mapped state"]
    H -->|no| SS
```

| cue | state |
|-----|-------|
| stop | stop |
| obstacle | avoid_obstacle |
| left | turn_left |
| right | turn_right |
| go | drive_forward |
| unknown / low confidence | safe_slow |

The map lives in `perception.cue_to_state` in YAML so the real sim's cue
vocabulary can be remapped on event day without editing code.

---

## 5. Reasoning gate (`agent/reasoning_gate.py`)

Decides whether a frame is worth a VLM call. The VLM is expensive, so most frames
should not escalate. A frame escalates if **either**:

- the cue is a *semantic* cue (`unknown`, `sign`, `puzzle` by default), or
- perception confidence is below `reasoning.min_confidence` (default 0.70).

```mermaid
flowchart TD
    I["perception cue + confidence"] --> EN{"reasoning enabled?"}
    EN -->|no| NO["do not call VLM"]
    EN -->|yes| SEM{"cue is a semantic cue?"}
    SEM -->|yes| YES["escalate to VLM"]
    SEM -->|no| CONF{"confidence &lt; reasoning.min_confidence?"}
    CONF -->|yes| YES
    CONF -->|no| NO
```

Note the two thresholds are **different and intentional**:
`reasoning.min_confidence` (0.70) gates *escalation to* the VLM here;
`arbitration.min_reasoning_confidence` (0.65) gates *acceptance of* the VLM's
answer later. They are orthogonal knobs.

---

## 6. Reasoning loop (`agent/reasoning_worker.py`, `agent/reasoner.py`)

A background thread consuming a size-1 queue (newest frame wins; the vehicle
should reason about *now*, not a backlog). The worker is **exception-isolated**: a
single bad frame logs and is skipped, it never kills the thread. On startup the
reasoner pings the vLLM server and prints a loud, non-fatal banner if it is
unreachable or serving the wrong model.

```mermaid
flowchart TD
    SUB["fast loop submits frame<br/>(drops oldest if full)"] --> Q[["Queue (maxsize 1)"]]
    Q --> W["worker: pop frame"]
    W --> TRY{"VLM call"}
    TRY -->|ok| PUB["write ReasoningState:<br/>action, reason, confidence,<br/>cue_context, latency, frame_id"]
    TRY -->|exception| LOGE["log error, skip frame,<br/>thread stays alive"]
    PUB --> W
    LOGE --> W
```

The VLM returns a structured decision: an action, a plain-language reason, a
confidence, observations, and a risk level. The prompt is fed a **telemetry
whitelist** only (step, speed, heading, plus the CV cue and its confidence), never
any ground-truth answer.

---

## 7. Arbitration (`agent/arbitration.py`)

The heart of the system. Every tick it chooses among the safety state, the VLM
answer, and the cautious fallback, and records why.

```mermaid
flowchart TD
    A["fast state + ReasoningState snapshot"] --> SAFE{"fast state is a<br/>safety state?<br/>(stop / avoid_obstacle / emergency_stop)"}
    SAFE -->|yes| US["use safety state<br/>reason = safety_state_has_priority"]
    SAFE -->|no| AVAIL{"a VLM answer exists?"}
    AVAIL -->|no| H1["safe_slow<br/>no_reasoning_available"]
    AVAIL -->|yes| FRESH{"answer age &lt;= max_reasoning_age_steps?"}
    FRESH -->|no| H2["safe_slow<br/>(stale, falls to no_reasoning_available)"]
    FRESH -->|yes| CTX{"answer cue_context == live cue?"}
    CTX -->|no| H3["safe_slow<br/>reasoning_context_mismatch"]
    CTX -->|yes| CONF{"confidence &gt;= min_reasoning_confidence?"}
    CONF -->|no| H4["safe_slow<br/>reasoning_confidence_too_low"]
    CONF -->|yes| OV["override with VLM action<br/>reason = reasoning_override<br/>source = vllm_vlm"]
```

The **context-match** rule is the subtle one. A VLM call started while the camera
saw scene A can land several ticks later, by which time the vehicle may be looking
at scene B. Each answer carries the `cue_context` it was computed under; if that
no longer matches the live cue, the answer is rejected by name rather than applied
to the wrong scene. The acceptance age window is tuned to the measured VLM latency
(~1.1 to 1.4 s at 10 Hz, so answers land ~12 ticks old) against the scene success
window.

---

## 8. Controller (`agent/controller.py`)

Turns the arbitrated state into a joystick command, preferring per-state values
from config and falling back to built-in defaults.

```mermaid
flowchart TD
    I["arbitrated state (+ config)"] --> C{"config defines this state?"}
    C -->|yes| CF["use config command"]
    C -->|no| FB["built-in fallback"]
    CF --> OUT["throttle, steering, brake"]
    FB --> OUT
```

Adapters translate this generic command to their target. The MAVLink rover adapter,
for example, maps it to `MANUAL_CONTROL` axes and clamps brake-dominant commands to
a stop (never reverse) unless `allow_reverse` is explicitly set.

---

## 9. Logging and explainability (`agent/logger.py`, `dashboard/`)

Every tick writes one JSONL row and, when enabled, an annotated frame. Each row
carries the decision, the **source** (`vllm_vlm` / rules / safety, never inferred),
the arbitration reason, a plain-language explanation, and the VLM's confidence,
age, latency, and `cue_context`. The Streamlit dashboard and `tools/replay_run.py`
read these logs so any single decision can be audited after the run: the frame, the
reasoning, and why the answer was used or rejected.

---

## 10. Module map

| File | Responsibility |
|------|----------------|
| `main.py` | Entry point; args, config, launches the loop |
| `agent/main_loop.py` | The fast control loop and orchestration |
| `agent/perception.py` | frame to cue + confidence (CV and mock backends) |
| `agent/state_machine.py` | cue to driving state (config-driven, defensive) |
| `agent/reasoning_gate.py` | whether a frame escalates to the VLM |
| `agent/reasoning_worker.py` | background thread, queue, exception isolation |
| `agent/reasoner.py` | VLM client, prompt, startup health check |
| `agent/reasoning_state.py` | the shared latest-answer slot |
| `agent/arbitration.py` | combines fast state and VLM answer per tick |
| `agent/controller.py` | state to joystick command |
| `agent/mission_memory.py` | mission phase and event counters |
| `agent/logger.py` | JSONL event log + annotated frames |
| `adapters/base.py` | `SimulatorAdapter` interface |
| `adapters/training_sim_adapter.py` | built-in visual-puzzle sim |
| `adapters/http_sim_adapter.py` | FastAPI HTTP sim |
| `adapters/mavlink_rover_adapter.py` | ArduPilot SITL rover over MAVLink |
| `adapters/gz_video_source.py` | gz-transport camera ingest (Pattern B) |
| `adapters/carla_adapter.py` | CARLA (scaffolded) |
| `dashboard/app.py` | decision dashboard |

---

## 11. Known gaps and roadmap

- **Coarse cue granularity.** When two adjacent scenes both present as `unknown`,
  a VLM answer can briefly apply to the wrong one before self-correcting. Bounded
  and observed (~15 ticks in milestone runs); documented, not yet eliminated.
- **Aerial vehicle.** A ground rover is proven end to end. A copter is the same
  adapter pattern (connect, mode, arm, command loop, safe disarm-on-close) in
  GUIDED mode with takeoff/hover/land; it is a roadmap item, deliberately not
  built pre-event to avoid shipping an unproven flight-control path.
- **Multi-vehicle collaboration.** The seam exists (one adapter per vehicle); a
  scout/executor pairing with `vehicle_id` / `vehicle_type` in logs is roadmap.
- **Gazebo GPU rendering.** On the dev laptop Gazebo fell back to CPU rendering,
  throttling the lockstep sim; the agent's camera ingest itself is validated
  (frames received and decoded from the live gimbal camera). Apply GPU offload at
  the venue.
- **Stronger reasoner.** The reasoner is a config line; a larger or faster VLM
  drops in with zero architecture change.
