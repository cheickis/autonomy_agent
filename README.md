# Autonomy Agent

A lightweight autonomy-agent prototype for communication-denied simulator challenges.

The system uses an adapter-based architecture so the same autonomy loop can run against:

- a mock simulator
- CARLA
- the official hackathon simulator API

## Architecture

```text
Simulator Adapter
      ↓
Frame + Telemetry
      ↓
Perception
      ↓
State Machine
      ↓
Controller
      ↓
Throttle / Steering / Brake Command
      ↓
Logger
```

## Communication-Denied Autonomy Agent Demo

This project demonstrates a layered autonomy architecture for communication-denied operation.

The agent can run without external control. It receives simulator frames and telemetry, performs fast local perception, updates a driving state machine, optionally sends selected frames to a background reasoning worker, arbitrates between fast safety decisions and slower semantic reasoning, and outputs joystick-style commands.

### Architecture

```text
simulator API
→ frame + telemetry
→ perception
→ state machine
→ reasoning gate
→ background VLM reasoning worker
→ reasoning state
→ arbitration
→ joystick command
→ simulator
→ logs + dashboard
```
