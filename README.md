# Autonomy Agent

A vision-driven autonomy agent for **comms-denied** missions. It reads a camera
frame, decides what to do, sends one joystick-style command, and logs why, ten
times a second, with **no human in the loop and no network link to anyone**.

The whole system reduces to one sentence:

> **See a frame, decide what to do, send one command, log the reason, repeat.**

What makes it more than a rule engine: a slow vision-language model (VLM) reasons
about scenes the rules cannot classify, and an arbiter decides, every tick,
whether to trust the fast rules, the VLM, or neither. Every decision is logged
with its source, so the whole run is auditable after the fact.

---

## The algorithm at a glance

Two loops run at once. A **fast control loop** (10 Hz) always produces a safe
command and never waits for anything. A **reasoning loop** runs the VLM in the
background (about 1 to 1.5 seconds per call) and publishes its answer to a shared
slot. The arbiter combines them.

```mermaid
flowchart TD
    SIM["Simulator + adapter<br/>frame + telemetry"]

    subgraph FAST["FAST LOOP — 10 Hz, never blocks"]
        PERC["Perception (CV)<br/>frame to cue + confidence"]
        SM["State machine<br/>cue to driving state"]
        ARB{"Arbitration<br/>who do we trust this tick?"}
        CTRL["Controller<br/>state to joystick command"]
    end

    subgraph SLOW["REASONING LOOP — background thread, ~1.3 s"]
        GATE{"Reasoning gate<br/>is this worth the VLM?"}
        WORK["Reasoning worker<br/>(queue, exception-isolated)"]
        VLM["VLM (Qwen2.5-VL via vLLM)<br/>returns action + reason + confidence"]
        RSTATE[("Shared reasoning slot<br/>latest answer + context")]
    end

    LOG[("JSONL log + annotated frame<br/>one row per step")]

    SIM --> PERC --> SM --> ARB --> CTRL -->|send_command| SIM
    PERC --> GATE
    GATE -->|"uncertain / semantic cue"| WORK --> VLM --> RSTATE
    GATE -.->|"confident, known cue"| SKIP["skip VLM this frame"]
    RSTATE -.->|"latest answer"| ARB
    ARB --> LOG
```

### How the arbiter decides (every tick)

```mermaid
flowchart TD
    A["fast state + latest VLM answer"] --> S{"Is the fast state<br/>a SAFETY state?<br/>(stop / avoid_obstacle)"}
    S -->|yes| SAFE["Use the safety state.<br/>Safety always wins."]
    S -->|no| F{"Is there a VLM answer<br/>that is fresh, confident,<br/>and context-matched?"}
    F -->|no| HOLD["Hold at safe_slow.<br/>Log the named reason:<br/>no_reasoning_available /<br/>confidence_too_low /<br/>context_mismatch"]
    F -->|yes| USE["Override with the VLM decision.<br/>Log source = vllm_vlm,<br/>plus confidence, age, latency"]
```

Three independent checks gate a VLM answer before it can steer:

1. **Fresh** — computed recently enough (`max_reasoning_age_steps`); a stale
   answer from a previous scene is discarded.
2. **Confident** — at or above `arbitration.min_reasoning_confidence`.
3. **Context-matched** — the answer was computed for the *same* scene cue that is
   live now. An answer computed while the camera saw a left-arrow is rejected by
   name (`reasoning_context_mismatch`) once the scene has changed.

If any check fails, the vehicle does the cautious thing (`safe_slow`) and the log
says exactly why. **It never guesses, and it never bluffs.**

---

## Why two loops

A VLM call takes about a second. A vehicle cannot stop thinking for a second every
time it sees something interesting. So the fast loop keeps the vehicle safe at all
times on cheap pixel rules, and the VLM's slower, smarter answer is folded in only
once it is ready and only if it passes the three gates. The fast loop **owns
safety**; the VLM **earns control**.

---

## Quick start

```bash
# 1. Start the VLM server (separate terminal; needs the GPU)
#    from your vLLM environment:
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --port 8001 \
  --gpu-memory-utilization 0.90 --max-model-len 4096 \
  --max-num-seqs 2 --limit-mm-per-prompt '{"image": 1, "video": 0}'

# 2. Run the agent against the training sim (vision only, real VLM)
uv run python main.py --adapter training_sim --steps 500 \
  --config config/training_sim_vlm.yaml

# 3. Summarize the run
uv run python tools/summarize_run.py

# 4. Open the dashboard to inspect any decision
uv run streamlit run dashboard/app.py
```

The agent prints a health line on startup. If the VLM server is down it says so
loudly and keeps running in a safe degraded mode (it holds at `safe_slow` on any
scene that needs reasoning) rather than failing silently.

---

## Vehicles and simulators

The agent talks to the world through one **adapter interface**, so the same
decision pipeline drives every target. Swapping targets is a config change, not a
code change.

| Adapter | What it is | Status |
|---------|-----------|--------|
| `training_sim` | Built-in scene sim with visual puzzles | Primary test bed |
| `http_sim` | FastAPI HTTP sim (frame + command endpoints) | Tested vs a live server |
| `mavlink` (rover) | ArduPilot SITL ground rover over MAVLink | Drove end to end |
| `carla` | CARLA simulator | Scaffolded |

The agent is **vehicle-agnostic by design**. A ground rover is proven end to end;
an aerial copter is the *same adapter pattern* (MAVLink connect, mode confirm,
arm, command loop, safe disarm-on-close) and is a roadmap item, not yet built.

---

## Setting up Gazebo + SITL (for the MAVLink / camera path)

You only need this if you want to test against ArduPilot SITL and/or a Gazebo
camera (Pattern B). The `training_sim` and `http_sim` paths need none of it.

**Heads-up before you start:** the Gazebo Python bindings are **system apt
packages, not pip wheels**. They are built for the distro's system Python (3.10 on
Ubuntu Jammy), so the gz tools and the camera validator run under **system
`python3.10`, not inside the uv venv**. This trips everyone once; it is expected.

### 1. Install the Gazebo bindings (match your Gazebo version)

```bash
gz sim --version            # check first; package names depend on the version
```

| Gazebo version | apt packages |
|----------------|--------------|
| Harmonic (gz 8.x) | `python3-gz-transport13 python3-gz-msgs10` |
| Garden (gz 7.x)   | `python3-gz-transport12 python3-gz-msgs9` |
| Fortress (gz 6.x) | `python3-ign-transport11 python3-ign-msgs8` (CLI is `ign`) |

```bash
# Harmonic example (also pull system opencv for the validator):
sudo apt install python3-gz-transport13 python3-gz-msgs10 python3-opencv

# verify the bindings import under SYSTEM python (not the venv):
python3.10 -c "import gz.transport13, gz.msgs10; print('bindings ok')"
```

### 2. Two runtime gotchas (already handled in code, noted so you know why)

- **Protobuf compatibility.** The gz message bindings need
  `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`. `adapters/gz_video_source.py`
  sets this itself; if you call the bindings directly, export it first.
- **A custom system OpenCV can shadow the apt one.** If `import cv2` fails with a
  Qt6 symbol error, you have a local `/usr/local` OpenCV build interfering. The
  camera validator avoids cv2 entirely (writes PPM via numpy) for this reason.

### 3. Launch Gazebo + SITL

The challenge stack ships `launch_gz.sh` (Gazebo) and `launch_sitl.sh` (ArduPilot)
as a **pair** — start Gazebo first, then SITL. The ArduPilot plugin runs the sim in
lockstep with the flight controller, so **without SITL connected the world barely
steps** (you will see real-time-factor near 0 and almost no camera frames). That is
expected, not a bug; connect SITL and the rate jumps to normal.

```bash
# Terminal 1: Gazebo. For a camera, use a gimbal-equipped model — copy the world
# and swap the iris_with_ardupilot include for iris_with_gimbal:
cp worlds/compound_ops.sdf worlds/compound_ops_cam.sdf
sed -i 's|model://iris_with_ardupilot|model://iris_with_gimbal|' worlds/compound_ops_cam.sdf
export GZ_SIM_RESOURCE_PATH="$PWD/worlds:$PWD/ardupilot_gazebo/models:$PWD/ardupilot_gazebo/worlds:${GZ_SIM_RESOURCE_PATH:-}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$PWD/ardupilot_gazebo/build:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
gz sim -v4 -r worlds/compound_ops_cam.sdf

# Terminal 2: SITL (connects to the running world; lockstep starts here)
./launch_sitl.sh

# If Gazebo runs slowly (real-time-factor near 0 even after SITL connects), it is
# rendering on CPU. Force the GPU:
#   export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
# then relaunch gz sim. Remember: Gazebo and vLLM both want the GPU — run only one.
```

### 4. Validate the camera feed (15-minute go/no-go)

```bash
gz topic -l | grep -i image          # find the real camera topic name
cd ~/python_ws/autonomy_agent
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python3.10 \
  tools/test_gz_video.py --topic <topic from above>
```

Pass = a climbing frame counter and three `.ppm` frames saved to
`logs/gz_video_test/`; open them and confirm the colors look like the sim.

### 5. Drive the rover (control path, no camera, vLLM off)

```bash
# Terminal 1: pure SITL rover (no Gazebo needed)
sim_vehicle.py -v Rover -f rover-skid --no-rebuild -w --no-mavproxy --mcast \
  -l 32.990,-106.975,1400,0
# Terminal 2: the agent
uv run python main.py --adapter mavlink --steps 200 --config config/mavlink_rover.yaml
```

Success prints the bring-up confirmations in order — heartbeat, GPS fix, MANUAL
confirmed, armed confirmed — then groundspeed climbing in the step telemetry.

---

## Repository layout

| Path | What lives there |
|------|------------------|
| `agent/` | The decision pipeline: perception, state machine, gate, worker, reasoner, arbitration, controller, loop, logging |
| `adapters/` | One file per simulator/vehicle, all behind `SimulatorAdapter` |
| `config/` | YAML configs; pick one with `--config` |
| `dashboard/` | Streamlit decision dashboard |
| `tools/` | Run summary, replay, CSV export, validators |
| `tests/` | Unit and integration tests (`uv run pytest`) |
| `artifacts/` | Committed milestone run logs and frames (evidence) |
| `ARCHITECTURE.md` | Full system architecture with diagrams |
| `demo_script.md` | The 5-minute demo runbook |

---

## Design principles

- **No hard-coded answers.** Cues come from pixels; the VLM generalizes to scenes
  it has never seen. Validated by reordering and rewording every scene and solving
  it cold (see `artifacts/`).
- **Honest provenance.** Every log row is labeled with its decision source
  (`vllm_vlm`, rules, safety). Synthetic or oracle data can never masquerade as a
  real model answer.
- **Safety first, always.** Safety states outrank everything; a stale or unsure
  VLM answer slows the vehicle rather than risking a wrong move.
- **Explainability is a deliverable.** The dashboard and logs exist so a human can
  audit any single decision: the frame, the reason, the confidence, the latency.
