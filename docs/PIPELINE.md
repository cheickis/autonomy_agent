# The full pipeline, one tick at a time

This document walks a single pass through the agent, from a camera frame to a
command on the vehicle, and explains every state you will see in the log. It is
the reference for reading a run and for the demo narration.

## Two loops, one shared state

The agent runs two concurrent loops over a shared reasoning state:

- **Fast control loop (~10 Hz).** Acquires a frame and telemetry, runs cheap
  perception, arbitrates, emits a command. It never blocks on the model.
- **Slow reasoning loop (background thread).** When perception flags an ambiguous
  frame, the VLM is called here. Its result lands in the shared state for the
  fast loop to pick up on a later tick.

This is why the trace shows the agent holding `safe_slow` for a few ticks at the
start of a scene: the fast loop is running while the first VLM call is still in
flight. Holding rather than guessing is the designed behavior.

## Stage 1: frame and telemetry acquisition

The active adapter provides `get_frame()` and `get_telemetry()`.

- `mavlink` / `mavlink_copter`: frame from the configured `video_source`
  (`none`, `shm`, `udp`, `device`, `gz`); telemetry (speed, and for the copter a
  relative altitude from `LOCAL_POSITION_NED`) from the MAVLink stream.
- `ros_rover`: frame decoded from the RealSense compressed color topic;
  telemetry speed from `/odom`, all over rosbridge.
- `training_sim` / `mock`: synthetic frame and telemetry.

For Gazebo, frames arrive out of process: `tools/gz_frame_bridge.py` subscribes
to the gz Image topic and writes `/dev/shm/gz_frame.npy`; the adapter reads it
with `video_source: shm`. A missing or half-written file degrades to a blank
frame rather than crashing.

## Stage 2: perception produces a cue

`CVPerception` reduces the frame to a `cue` plus a `confidence`:

- **Color cues.** Dominant color blobs map through `color_to_cue`
  (e.g. red to stop, green to go). A blob must cover at least
  `min_blob_fraction` of the frame to fire.
- **Obstacle check.** A frame that is too dark (`obstacle_brightness`) or too
  close on depth (`obstacle_distance_m`) yields an `obstacle` cue.
- **Fallthrough.** Anything not confidently classified is `unknown`.

Renderer note: color thresholds are scene-specific. On an unfamiliar renderer,
raise `min_blob_fraction` so frames fall through to `unknown` and reach the VLM,
which is the component that generalizes.

## Stage 3: the reasoning gate

The gate decides whether this frame is worth a VLM call. A cue in
`reasoning.semantic_cues` (`unknown`, `sign`, `puzzle`) below
`reasoning.min_confidence` triggers a request. Confident perception cues
(a clear stop, a clear obstacle) do not call the VLM; they are handled directly.
This keeps the expensive model off the easy frames.

## Stage 4: VLM reasoning (background)

On a request, the reasoner sends the frame and a prompt to the model over the
OpenAI-compatible API (`provider: vllm` for local Qwen2.5-VL-3B, or a hosted
endpoint, or `mock`). It returns a proposed state, a confidence, and a
provenance `source` (`vllm_vlm`, `mock_vlm`, `oracle`). The result is written to
the shared reasoning state, tagged with the step it was produced for so the fast
loop can judge its age.

The VLM never writes commands directly. It only proposes a state that arbitration
may or may not accept.

## Stage 5: arbitration produces the final state

Precedence, highest first:

1. **Safety override.** A `stop` or `avoid_obstacle` cue from perception wins
   outright. Logged `reason=safety_state_has_priority`. The VLM is not consulted
   for the final decision on these frames.
2. **Reasoning override.** A VLM result that is above
   `min_reasoning_confidence` and newer than `max_reasoning_age_steps` becomes
   the final state. Logged `reason=reasoning_override`, `reasoning_used=True`.
3. **Hold for reasoning.** The gate requested reasoning but no usable result is
   available yet. The agent holds `reasoning_pending_state` (`safe_slow`).
   Logged `reason=holding_for_reasoning:<why>`, where `<why>` is:
   - `no_reasoning_available`: the first call has not returned yet.
   - `reasoning_confidence_too_low`: a result returned but below the gate.
4. **Direct mapping.** A confident non-safety cue maps straight to its state.

`max_reasoning_age_steps` is the latency budget: roughly measured VLM latency
times loop rate, with margin. A result older than that is treated as stale and
ignored, so the agent never acts on a decision made about a frame that has
scrolled off.

## Stage 6: controller turns state into a command

The final state indexes the `controller` block, which is normalized and
vehicle-agnostic:

```
drive_forward: throttle 0.45  steering 0.0   brake 0.0
safe_slow:     throttle 0.10  steering 0.0   brake 0.2
turn_left:     throttle 0.25  steering -0.55 brake 0.0
avoid_obstacle:throttle 0.0   steering 0.55  brake 0.35
stop:          throttle 0.0   steering 0.0   brake 1.0
```

## Stage 7: the adapter actuates the vehicle

The adapter scales the normalized command to its vehicle:

- `ros_rover`: a `geometry_msgs/Twist` on `/cmd_vel`; throttle scales by
  `max_linear`, steering by `max_angular`; brake means stop; reverse disabled.
- `mavlink` rover: MANUAL_CONTROL; brake dominance clamps to stop, never reverse.
- `mavlink_copter`: a body-frame velocity-plus-yaw setpoint; throttle scales by
  `max_speed_mps`, steering by `max_yaw_rate_rps`, brake means hover; altitude is
  held separately from the configured takeoff altitude.

## Stage 8: logging

Every tick writes one JSONL row binding `cue`, `phase`, `raw_state`,
`final_state`, `reasoning_used`, `reason`, and the emitted `cmd`, with the
annotated frame saved alongside. That row is the audit unit: it shows what the
agent saw, what it considered, where the decision came from, and what it did.

## Reading a real trace

From a Gazebo copter run over a warehouse:

- Early ticks: `cue=unknown ... holding_for_reasoning:no_reasoning_available`.
  The fast loop is running while the first VLM call is in flight.
- Then: `reasoning_used=True reason=reasoning_override final_state=stop`. The VLM
  returned a confident call and arbitration accepted it.
- Interspersed: `holding_for_reasoning:reasoning_confidence_too_low`. The VLM
  answered but below the gate, so the agent holds slow rather than trust it.

Every transition is attributable to a named cause. Nothing in the command stream
is unexplained, which is the property the analyst dashboard is built to surface.
