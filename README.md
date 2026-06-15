# autonomy_agent

A vision-based autonomous control agent for comms-denied operation. It ingests
a live camera frame plus telemetry, decides an action with a multi-modal model
when the scene is ambiguous, and emits joystick-style control (throttle,
steering, brake) to a vehicle, with a timestamped reasoning trace for an analyst
to audit afterward.

The same agent core drives multiple vehicles through a thin adapter seam: a
simulated rover, a simulated copter, and a physical ROS2 rover. The control
vocabulary is vehicle-agnostic; each adapter translates it to that vehicle.

## Why it is built this way

The challenge rewards generalization and explainability, not hard-coded answers.
Two design choices follow from that:

- **A fast rule loop that never blocks, plus a gated slow reasoning loop.** Cheap
  per-frame perception runs every tick. Only ambiguous frames escalate to the
  vision-language model (VLM), which runs in a background thread so the control
  loop never stalls waiting on it.
- **Safety-first arbitration with honest provenance.** Safety states (stop,
  avoid_obstacle) outrank everything. Every logged decision records where it came
  from, so a `reasoning_override` is never confused with a rule-based or mock
  decision.

## Repo layout

```
agent/        core loop, arbitration, reasoning gate, state, frame utils
adapters/     one module per vehicle/sim (the swap seam)
config/       one YAML per adapter/scenario; edit configs, not code
dashboard/    Streamlit mission-control dashboard
tools/        helper scripts (gz frame bridge, reasoner test, run summaries)
tests/        pytest suite (no live sim or GPU required)
docs/         PIPELINE.md and supporting notes
```

## Quickstart

```bash
# install
uv sync

# run with the mock adapter and mock reasoner (no GPU, no sim, no network)
uv run python main.py --adapter mock --steps 150 --config config/settings.yaml

# run the milestone: training sim, vision-only, real VLM (start vLLM first)
uv run python main.py --adapter training_sim --steps 500 --config config/training_sim_vlm.yaml
```

## Vehicles and adapters

Select with `--adapter`. Each pairs with a config in `config/`.

| adapter          | config                          | what it drives                                              |
|------------------|---------------------------------|------------------------------------------------------------|
| `mock`           | `settings.yaml`                 | scripted scenarios, no vehicle; pipeline smoke test        |
| `training_sim`   | `training_sim_vlm.yaml`         | internal vision sim; the vision-only VLM milestone         |
| `http`           | `http_sim.yaml`                 | a central HTTP sim server (event Pattern A)                |
| `carla`          | `carla.yaml`                    | CARLA practice                                             |
| `mavlink`        | `mavlink_rover.yaml`            | ArduPilot SITL rover over MAVLink                          |
| `mavlink_copter` | `mavlink_copter.yaml`           | ArduPilot SITL copter; takeoff, altitude hold, fly         |
| `ros_rover`      | `ros_rover.yaml`                | physical ROS2 rover via rosbridge + RealSense              |

The copter adapter makes a copter look like a rover to the agent: it takes off,
holds altitude, and maps throttle to body forward velocity, steering to yaw rate,
brake to hover. Altitude is absorbed by the adapter; the agent never sees it.

## Running the reasoner (three ways)

The reasoner speaks the OpenAI-compatible chat API, so it is portable.

- **Mock** (`provider: mock`): instant scripted reasoning. No GPU, no network.
  Use this to run the full architecture, dashboard, and traces on any machine.
- **Local vLLM** (`provider: vllm`): the real model on your GPU.
  ```bash
  vllm serve Qwen/Qwen2.5-VL-3B-Instruct --port 8001 --api-key token-abc123 \
    --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"image": 1}' --mm-processor-kwargs '{"max_pixels": 1003520}'
  ```
  Needs roughly 12 GB of VRAM. Port 8001 keeps 8000 free for an event sim.
- **Hosted endpoint**: point `reasoning.base_url` at any OpenAI-compatible
  Qwen-VL endpoint and set `reasoning.api_key`. No local GPU required.

To reproduce without a GPU, run any adapter with a config that sets
`reasoning.provider: mock`, or repoint `base_url` at a hosted endpoint.

## Perception

`perception.backend` selects:

- `mock`: emits a fixed cue (used by control-only rehearsals).
- `cv`: real frame perception. Color-blob cues (`color_to_cue`) plus a
  brightness/depth obstacle check. Produces a cue and a confidence.

The color cues are a cheap first pass and are renderer-specific. Thresholds tuned
on one sim do not transfer to a different renderer; on an unfamiliar scene raise
`min_blob_fraction` so frames fall through to `unknown` and let the VLM decide.
The VLM is the part that generalizes; the color layer is a shortcut.

## Arbitration and provenance

Each tick produces a `raw_state` from perception and a `final_state` after
arbitration. The order of precedence:

1. **Safety states win.** A `stop` or `avoid_obstacle` cue overrides everything,
   logged as `safety_state_has_priority`.
2. **Confident, fresh reasoning overrides.** A VLM decision above
   `min_reasoning_confidence` and newer than `max_reasoning_age_steps` becomes
   the final state, logged as `reasoning_override`.
3. **Otherwise hold.** While the gate has requested reasoning but no usable
   result has landed, the agent holds `safe_slow`, logged as
   `holding_for_reasoning:...` with the specific reason
   (`no_reasoning_available`, `reasoning_confidence_too_low`).

`max_reasoning_age_steps` is a latency budget: measured VLM latency times loop
rate, with margin. It prevents a stale decision from acting on an old frame.

## Logging and dashboard

Every tick writes a structured JSONL row binding cue, reasoning, provenance, and
the emitted command, with annotated frames saved alongside. The Streamlit
dashboard replays runs: a persistent scorecard, per-step decision frames, and
step-marker charts, on a dark mission-control theme.

```bash
uv run streamlit run dashboard/app.py
```

## Gazebo video bridge

Gazebo publishes camera frames on a gz-transport Image topic. The gz Python
bindings are system packages and the pip OpenCV wheel has no GStreamer, so a
small out-of-process bridge runs under system python, subscribes to the topic,
and drops each frame into shared memory as a `.npy`. The agent reads it via
`video_source: shm`, keeping the uv venv clean.

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=. /usr/bin/python3 \
  tools/gz_frame_bridge.py <gz_camera_image_topic>
```

See `docs/PIPELINE.md` for the full data flow.

## Testing

```bash
uv run pytest
```

The suite fakes MAVLink, rosbridge, and the sim transports, so it needs no live
SITL, no ROS, and no GPU.

## Status

- Control proven on the SITL rover (MAVLink) and the SITL copter (takeoff,
  relative-altitude hold, fly, land).
- Full vision plus VLM pipeline proven on the copter against real Gazebo frames,
  with the gated reasoning loop and honest provenance visible in the trace.
- Physical ROS2 rover bring-up is the next real-frame test (RealSense over
  rosbridge), which needs none of the gz scaffolding.
