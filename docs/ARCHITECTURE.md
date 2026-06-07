# Architecture

How the autonomy agent is put together, and the algorithm behind each component.
This documents the **current** (linear, rule-based) build — the version meant to
be understood and explained. See "Current vs target" at the end for what changes
on the way to the competition version.

The whole system reduces to one sentence: **read a frame, work out what to do,
issue one command, log why, repeat.**

## System architecture

The main loop is the orchestrator. Each step it pulls inputs from the simulator
(through an adapter), runs three single-purpose algorithms in sequence, sends one
command back, and logs the step. Config feeds thresholds and command values into
the state machine and controller.

```mermaid
flowchart TD
    SIM["Simulator + adapter<br/>frame, telemetry"]
    LOOP["main loop (run_agent)"]
    PERC["Perception<br/>frame to cue"]
    SM["State machine<br/>cue to state"]
    CTRL["Controller<br/>state to command"]
    CFG[("Config<br/>settings.yaml")]
    LOG[("Event logger<br/>JSONL per step")]

    SIM --> LOOP --> PERC --> SM --> CTRL
    CTRL -->|send_command| SIM
    CFG -.-> SM
    CFG -.-> CTRL
    LOOP --> LOG
```

The adapter is the only component that knows how to talk to a specific simulator.
Swapping `MockAdapter` for a CARLA or challenge-API adapter changes one import;
nothing downstream moves.

## Main loop (`run_agent`)

A fixed number of steps. Each step is a single synchronous pass: read, perceive,
decide, act, log.

```mermaid
flowchart TD
    A["Each step (x N)"] --> B["Read frame + telemetry"]
    B --> C["Perception"]
    C --> D["State machine"]
    D --> E["Controller"]
    E --> F["Send command"]
    F --> G["Log event"]
    G -->|next step| A
```

## Perception (`analyze_frame`)

Computes a few pixel statistics, then checks rules in priority order. The first
rule that matches sets the cue and a confidence; if none match, the cue is
`unknown` with low confidence.

```mermaid
flowchart TD
    F["Compute pixel features<br/>red, green, white-block, L/R red"] --> S{"red_mean &gt; 200?"}
    S -->|yes| STOP["cue = stop (0.95)"]
    S -->|no| O{"white block bright?"}
    O -->|yes| OBS["cue = obstacle (0.90)"]
    O -->|no| T{"one side redder?"}
    T -->|yes| TURN["cue = left / right (0.85)"]
    T -->|no| G{"green_mean &gt; 80?"}
    G -->|yes| GO["cue = go (0.80)"]
    G -->|no| U["cue = unknown (0.30)"]
```

This is the placeholder layer. In the competition version it splits into a cheap
trigger (this kind of cheap check) plus a vision-language model that interprets
the scene — see "Current vs target".

## State machine (`update_state`)

A confidence gate, then a direct cue-to-state map. Anything below the confidence
threshold, or any unrecognized cue, falls to `safe_slow`.

```mermaid
flowchart TD
    I["cue + confidence"] --> C{"confidence &gt;= min?"}
    C -->|no| SS["safe_slow"]
    C -->|yes| M["Map cue to state"]
    M --> ST["state"]
    SS --> ST
```

The mapping:

| cue | state |
|-----|-------|
| stop | stop |
| obstacle | avoid_obstacle |
| left | turn_left |
| right | turn_right |
| go | drive_forward |
| unknown / low confidence | safe_slow |

## Controller (`compute_command`)

Turns the state into a joystick command, preferring the values defined in config
and falling back to built-in defaults if config has nothing for that state.

```mermaid
flowchart TD
    I["state (+ config)"] --> C{"config has this state?"}
    C -->|yes| CF["Use config command"]
    C -->|no| FB["Built-in fallback"]
    CF --> OUT["throttle, steering, brake"]
    FB --> OUT
```

## Module map

| File | Responsibility |
|------|----------------|
| `main.py` | Entry point; parses args, loads config, runs the loop |
| `config.py` | Load and validate `settings.yaml` |
| `agent/main_loop.py` | The orchestration loop |
| `agent/perception.py` | frame -> cue + confidence |
| `agent/state_machine.py` | cue -> driving state |
| `agent/controller.py` | state -> command |
| `agent/logger.py` | Timestamped JSONL event log |
| `adapters/base.py` | `SimulatorAdapter` interface |
| `adapters/mock_adapter.py` | Self-contained synthetic simulator |
| `adapters/carla_adapter.py` | CARLA simulator (planned) |
| `adapters/hackathon_adapter.py` | Challenge API (filled in on event day) |
| `config/settings.yaml` | Thresholds and per-state command values |

## Current vs target

This build is the **linear, rule-based** version: a single synchronous loop, with
perception doing the full classification from pixel rules. It is correct, fast,
and easy to explain — but it pattern-matches fixed cues and would not generalize
to an unseen scenario.

The **competition version** keeps this structure but makes three changes:

1. **Perception splits in two.** A cheap trigger decides *whether* something is
   worth interpreting; a vision-language model does the actual interpretation and
   returns a structured decision (`action`, `reason`, `confidence`). This is what
   generalizes to a fresh scenario instead of matching colors.
2. **The loop becomes two concurrent loops.** A fast control loop runs every tick
   and never blocks; a gated reasoning loop runs the model (seconds) in the
   background and updates a shared decision. Control acts on the latest decision,
   with a fallback when it is stale or low-confidence.
3. **Logging captures the reasoning trace.** Each step records the cue, the
   model's reasoning text, the decision, and the command, plus the annotated
   frame — the explainability that the challenge weights heavily.
