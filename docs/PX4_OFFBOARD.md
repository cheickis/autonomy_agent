# PX4 OFFBOARD quadcopter + 3D control (what was added)

This note records the files added to fly the agent against the **actual
hackathon stack named in the technical guide** — *PX4 SITL on Unreal Engine 5,
a quadcopter, commanded in OFFBOARD mode over MAVLink* — and the 3D control
vocabulary a drone needs (climb/descend, strafe) that a ground rover does not.

Like the earlier `WHAT_I_ADDED.md` work, **nothing existing was modified**.
Every item below is a new, opt-in file; the proven rover/copter paths and the
158-test baseline are untouched (now **187 passed** with the new tests).

## Why this is a new adapter, not a tweak

The shipped `MavlinkCopterAdapter` targets **ArduPilot** (GUIDED mode,
`NAV_TAKEOFF`, `mcast:` SITL). The guide pins the graded stack as **PX4**, whose
offboard model is different enough that reusing the ArduPilot adapter would
faceplant:

| Concern        | ArduPilot adapter (existing) | PX4 adapter (new)                          |
|----------------|------------------------------|--------------------------------------------|
| Autonomous mode| `GUIDED`                     | `OFFBOARD` via `MAV_CMD_DO_SET_MODE` bits  |
| Engage order   | mode → arm → `NAV_TAKEOFF`   | **prime setpoints → OFFBOARD → arm → climb-by-setpoint** |
| Takeoff        | `MAV_CMD_NAV_TAKEOFF`        | raise target altitude, stream the climb    |
| Setpoint cadence| one per agent tick          | **dedicated 20 Hz thread**, never pauses   |
| No-GPS (Hard)  | ArduPilot param tweaks       | **stream your own `VISION_POSITION_ESTIMATE`** |
| Connection     | `mcast:`                     | `udp:127.0.0.1:14540`                      |

PX4 **refuses OFFBOARD unless setpoints are already streaming faster than
~2 Hz**, and it **drops OFFBOARD the instant setpoints (or, in Hard mode, the
external position estimate) pause**. Both rules shape the design below.

## New files

| File | Role |
|------|------|
| `adapters/mavlink_px4_copter_adapter.py` | PX4 OFFBOARD quadcopter adapter |
| `agent/controller_3d.py` | 3D superset of `controller.py` (adds `lift`, `lateral`) |
| `config/mavlink_px4_copter.yaml` | PX4 preset (Easy mode first) |
| `tests/test_mavlink_px4_copter_adapter.py` | fake-PX4 bring-up + control tests |
| `tests/test_controller_3d.py` | proves 3D vocab is 2D-identical for old states |

---

## 1. Bring-up handshake (the PX4-specific order)

The order is the whole point: setpoints must flow *before* the mode switch, and
OFFBOARD must be confirmed *before* arming. Each stage failure sets
`_failed` + `_fail_reason`, surfaced by `get_mission_status`.

```mermaid
flowchart TD
    A["connect (udp:14540)"] --> B{"heartbeat<br/>within timeout?"}
    B -->|no| F1["FAIL no_heartbeat"]
    B -->|yes| EV{"external_vision?<br/>(Hard mode)"}
    EV -->|yes| EVT["start VISION_POSITION_ESTIMATE<br/>stream thread"]
    EV -->|no| SP
    EVT --> SP["start setpoint thread<br/>(hover-at-ground setpoints)"]
    SP --> PRIME["prime: stream for<br/>priming_seconds (>2 Hz)"]
    PRIME --> OFF["MAV_CMD_DO_SET_MODE<br/>custom_mode = OFFBOARD(6)"]
    OFF --> OFFC{"HEARTBEAT main_mode<br/>== OFFBOARD?"}
    OFFC -->|no| F2["FAIL offboard_not_confirmed"]
    OFFC -->|yes| ARM["MAV_CMD_COMPONENT_ARM_DISARM<br/>(retried every 2 s)"]
    ARM --> ARMC{"HEARTBEAT<br/>SAFETY_ARMED?"}
    ARMC -->|no| F3["FAIL arm_timeout"]
    ARMC -->|yes| TO["takeoff: target_alt = takeoff_alt<br/>setpoint thread climbs"]
    TO --> TOC{"LOCAL_POSITION_NED<br/>-z >= 0.95*alt?"}
    TOC -->|no| F4["FAIL takeoff_not_confirmed"]
    TOC -->|yes| RUN["flying — start telemetry thread"]
```

---

## 2. Runtime: three decoupled loops

The control link is kept alive by a thread that is **independent of the agent's
decision loop** — the guide's "decouple slow thinking from fast reflexes"
applied to MAVLink. The decision loop only *updates a target*; it never blocks
the setpoint stream.

```mermaid
flowchart LR
    subgraph DEC["DECISION (agent main loop, ~10 Hz, may be slow)"]
        D1["perceive → reason → arbitrate"] --> D2["send_command(throttle,<br/>steering, brake, lift, lateral)"]
    end
    D2 -->|"writes (locked)"| SLOT[("desired command<br/>+ target_alt")]

    subgraph SPT["SETPOINT THREAD (20 Hz, never pauses)"]
        S1["read desired + target_alt"] --> S2["integrate lift → target_alt"]
        S2 --> S3["map → vx,vy,vz,yaw_rate (BODY_NED)"]
        S3 --> S4["SET_POSITION_TARGET_LOCAL_NED"]
    end
    SLOT -->|"read (locked)"| S1
    S4 -->|MAVLink| PX4["PX4 OFFBOARD"]

    subgraph TEL["TELEMETRY THREAD"]
        T1["recv LOCAL_POSITION_NED / ATTITUDE / HEARTBEAT"] --> T2["update alt, vx, vy, armed, mode"]
    end
    PX4 -->|MAVLink| T1
    T2 -->|"alt (locked)"| SLOT

    subgraph EVT["VISION THREAD (Hard mode only)"]
        E1["latest VIO pose"] --> E2["VISION_POSITION_ESTIMATE"]
    end
    E2 -->|MAVLink| PX4
```

If the decision loop stalls, the setpoint thread keeps re-sending the **last**
desired command, so OFFBOARD never drops.

---

## 3. 3D control mapping

`send_command(throttle, steering, brake, lift=0.0, lateral=0.0)`. The pure
mapping `_body_velocity_setpoint(...)` is unit-tested in isolation.

```mermaid
flowchart TD
    IN["throttle, steering, brake,<br/>lateral, lift"] --> FWD["forward = throttle − brake<br/>(clamp ≥ 0 unless allow_reverse)"]
    IN --> LAT["strafe = clamp(lateral)"]
    IN --> YAW["steer = clamp(steering)"]
    IN --> LIFT["lift ≠ 0 → target_alt += lift·max_climb·dt<br/>(clamped to [min_alt, max_alt])"]
    LIFT --> AE["alt_error = target_alt − current_alt"]
    FWD --> VX["vx = forward · max_speed"]
    LAT --> VY["vy = strafe · max_strafe (+right)"]
    AE  --> VZ["vz = −clamp(gain·alt_error, ±max_climb)<br/>(NED: up is negative)"]
    YAW --> YR["yaw_rate = steer · max_yaw_rate"]
    VX --> OUT["(vx, vy, vz, yaw_rate) in BODY_NED"]
    VY --> OUT
    VZ --> OUT
    YR --> OUT
```

**`lift` is a rate intent, not a position.** A non-zero `lift` drives
`target_alt` up/down; releasing it (`lift = 0`) freezes `target_alt`, so altitude
*sticks* after a climb — the agent can fly up through a gate and stay there.

`controller_3d.compute_command_3d` adds four optional states — `climb`,
`descend`, `strafe_left`, `strafe_right` — and passes through any `lift`/`lateral`
set per-state in config. For every pre-existing 2D state it returns exactly what
`controller.compute_command` returns, with `lift = lateral = 0` (proven by
`test_controller_3d.py`), so ground vehicles and old configs are unaffected.

---

## 4. Hard mode (no GPS) seam

PX4 will not accept position/velocity setpoints until EKF2 has a position
estimate. With no GPS you supply it yourself. The adapter is ready for that
module: set `external_vision: true`, then have the (separate) VIO / optical-flow
module call `publish_vision_estimate(x, y, z, yaw, ...)` whenever it has a fresh
pose. A dedicated thread relays it to PX4 as `VISION_POSITION_ESTIMATE` at
`vision_hz`. Until that module is wired, leave `external_vision: false` and fly
**Easy mode** (PX4's own GPS-backed estimate) to prove arm/takeoff/hover/fly.

```mermaid
flowchart LR
    VIO["VIO / optical-flow module<br/>(next build)"] -->|"publish_vision_estimate()"| SLOT[("latest pose")]
    SLOT --> THR["vision thread @ vision_hz"]
    THR -->|VISION_POSITION_ESTIMATE| EKF["PX4 EKF2"]
    EKF -->|"position estimate"| OFB["OFFBOARD accepts<br/>velocity setpoints"]
```

---

## 5. Wiring & how to run

The adapter flies through the **existing unmodified main loop** today in safe 2D
altitude-hold mode (`lift`/`lateral` default to 0). One wiring step exposes it on
the CLI — add to `main.py` `build_adapter()` and the `--adapter` choices:

```python
if adapter_name == "mavlink_px4":
    from adapters.mavlink_px4_copter_adapter import MavlinkPx4CopterAdapter
    return MavlinkPx4CopterAdapter(config=config)
```

```bash
# Easy mode, control-only first (camera off) — fly first, think later
uv run python main.py --adapter mavlink_px4 --steps 200 \
  --config config/mavlink_px4_copter.yaml
```

To actually **emit** climb/strafe (not just hold altitude), a loop must call
`controller_3d.compute_command_3d` and forward `lift`/`lateral` to
`send_command`. That decision-layer wiring is intentionally left opt-in.

## 6. Verified

- 29 new tests pass (PX4 bring-up order, continuous setpoint streaming, 3D
  mapping incl. strafe + lift-integration, AUTO.LAND on close).
- Full suite: **187 passed**, no regressions.
- Open follow-ups, in order: WebRTC video ingest, then the VIO module behind the
  Hard-mode seam above.
```
