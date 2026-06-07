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
