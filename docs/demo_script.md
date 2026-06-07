# Autonomy Agent Demo Script

## Project Goal

This project demonstrates a communication-denied autonomy agent.

The agent receives simulator data, processes live perception and telemetry, makes local decisions, optionally uses background visual reasoning, and sends joystick-style commands without human intervention.

Architecture:

```text
simulator API
→ frame + telemetry
→ perception
→ state machine
→ optional background VLM reasoning
→ arbitration
→ joystick command
→ simulator
→ logs/dashboard
```
