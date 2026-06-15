# RUNBOOK: how to run the system

Exact commands for each scenario, in order. Run from the `autonomy_agent` repo
root unless noted. Commands marked SYSTEM use `/usr/bin/python3` on purpose, not
the uv venv.

## Prerequisites

```bash
uv sync                                   # python deps into the venv
# for the real model (optional): a GPU with ~12 GB VRAM and vLLM installed
# for Gazebo video (optional): sudo apt install python3-gz-transport13 python3-gz-msgs10
```

## 0. Start the reasoner

Only needed when a config sets `reasoning.provider: vllm`. Configs with
`provider: mock` need nothing here.

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --port 8001 --api-key token-abc123 \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image": 1}' --mm-processor-kwargs '{"max_pixels": 1003520}'

# confirm it is up
curl -s http://localhost:8001/v1/models -H "Authorization: Bearer token-abc123"
```

## 1. Mock smoke test (no GPU, no sim, no network)

```bash
uv run python main.py --adapter mock --steps 150 --config config/settings.yaml
```

## 2. Training-sim VLM milestone (vision only, real VLM)

Start the reasoner (step 0) first.

```bash
uv run python main.py --adapter training_sim --steps 500 --config config/training_sim_vlm.yaml
```
Pass: every `reasoning_override` row shows the VLM as the source.

## 3. SITL rover, control only (no camera, no VLM)

```bash
# A: firmware
sim_vehicle.py -v Rover -f rover-skid --no-rebuild -w --no-mavproxy --mcast -l 43.6532,-79.3832,80,0
# wait for the EKF / GPS line, then
# B: agent
uv run python main.py --adapter mavlink --steps 200 --config config/mavlink_rover.yaml
```
Pass: heartbeat, GPS OK, MANUAL confirmed, armed, nonzero groundspeed.

## 4. SITL copter, control rehearsal (no camera, no VLM)

```bash
# A: firmware
sim_vehicle.py -v ArduCopter -f quad --no-rebuild -w --no-mavproxy --mcast -l 43.6532,-79.3832,80,0
# B: agent
uv run python main.py --adapter mavlink_copter --steps 80 --config config/mavlink_copter_rehearsal.yaml
```
Pass: GUIDED, EKF ready, armed, takeoff to ~5 m, forward velocity, LAND, disarm.

## 5. Gazebo copter with camera and VLM (the full pipeline)

Four terminals. Start the reasoner (step 0) too. Run from the judge repo root for
terminals A and B, the autonomy_agent root for C and D.

```bash
# A: warehouse world (with the gz env exports)
export GZ_VERSION=harmonic
export GZ_SIM_RESOURCE_PATH="$PWD/worlds:$PWD/ardupilot_gazebo/models:$PWD/ardupilot_gazebo/worlds:${GZ_SIM_RESOURCE_PATH:-}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$PWD/ardupilot_gazebo/build:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
gz sim -v4 -r ardupilot_gazebo/worlds/iris_warehouse.sdf      # press play if paused

# B: SITL connects to that world
./launch_sitl.sh copter

# C: enable the camera, then start the frame bridge (SYSTEM python)
gz topic -t /world/iris_warehouse/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image/enable_streaming \
  -m gz.msgs.Boolean -p "data: true"
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=. /usr/bin/python3 tools/gz_frame_bridge.py \
  /world/iris_warehouse/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image
# wait for: [bridge] frame N ... mean_brightness=XX

# D: agent, with video_source: shm in config/mavlink_copter.yaml
uv run python main.py --adapter mavlink_copter --steps 120 --config config/mavlink_copter.yaml
```
Pass: `cue=unknown` with `reasoning_used=True reason=reasoning_override`.
If the bridge mean_brightness is below 45, lower `obstacle_brightness` first.
If every step is `cue=stop`, raise `min_blob_fraction` (warehouse needs ~0.6).

## 6. Physical ROS2 rover (RealSense over rosbridge)

```bash
# ON THE ROVER (Jetson):
ros2 launch rover_driver challenge_bringup.launch.py
ros2 topic list      # confirm /cmd_vel, /odom, the RealSense compressed color topic

# ON THE LAPTOP: set ros_rover.rosbridge_host to the rover IP in config/ros_rover.yaml
uv run python main.py --adapter ros_rover --steps 200 --config config/ros_rover.yaml
```
Run the first time with the wheels off the ground. `max_linear` is low and
reverse is disabled; the driver's cmd_vel watchdog stops the motors if the stream
drops.

## 7. Dashboard

```bash
uv run streamlit run dashboard/app.py
```

## Troubleshooting (the gotchas we have actually hit)

| symptom                                              | cause                                          | fix                                                            |
|------------------------------------------------------|------------------------------------------------|---------------------------------------------------------------|
| `FAILED (no_heartbeat)`                              | SITL not running on the mcast group            | start SITL first; `pgrep -fa arducopter` to check for one     |
| stuck on `arming...`                                 | EKF not ready / pre-arm not passing            | wait for EKF; the adapter now waits and prints the pre-arm reason |
| takeoff reports `reached 80 m`                       | reading MSL instead of relative altitude       | fixed: altitude comes from `LOCAL_POSITION_NED` (-z)          |
| every step `cue=obstacle`                            | blank or too-dark frame                        | no video reaching the agent, or `obstacle_brightness` too high |
| `video source failed to open: udp`                  | pip OpenCV has no GStreamer                    | use the gz bridge with `video_source: shm` instead            |
| every step `cue=stop` on a real scene               | color cue too sensitive for this renderer      | raise `min_blob_fraction` so frames fall through to the VLM   |
| `No module named 'gz'`                              | wrong interpreter (venv) or protobuf clash     | use `/usr/bin/python3`; set `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` |
| bridge stuck on `waiting for frames`                | sim paused, or camera streaming not enabled    | press play; publish `true` to the camera `enable_streaming`   |
| `safe_slow` forever, `no_reasoning_available`       | vLLM server unreachable                        | start vLLM on 8001; `curl` the `/v1/models` check             |
