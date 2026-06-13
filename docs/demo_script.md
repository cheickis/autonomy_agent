# Autonomy Agent — Demo Script

A 5-minute live demo of a comms-denied autonomy agent: it reads a camera, reasons
about what it sees, and acts with no human input and no link, and it can prove
every decision it made.

---

## One-line pitch

> When the link dies, the mission can't. This agent sees, reasons, and decides on
> its own, and hands you a receipt for every choice.

---

## Pre-demo checklist (do this before you present)

- [ ] Port 8000 is free (reserved for the organizers' sim).
- [ ] vLLM server is up and warm: `Qwen/Qwen2.5-VL-3B-Instruct` on port 8001.
- [ ] Launch the agent once and **read the health line** — it must say
      `vLLM healthy ... serving Qwen/Qwen2.5-VL-3B-Instruct`. This is itself a demo
      beat: the system announces its own preflight.
- [ ] Dashboard open on the milestone log; slider parked at the green moment.
- [ ] A clean copy of the milestone config ready to edit for the live swap.
- [ ] Gazebo (if used) launched with GPU offload; SITL connected before the agent.

---

## The 5 minutes, mapped to the judging criteria

### 1. Health check — *Technical Implementation* (20 s)
Start the agent. Point at the first line: it pings the VLM and confirms the model
before doing anything. If the server were down, it would say so loudly and run in a
safe degraded mode rather than fail silently. **The system knows its own state.**

### 2. The live mission — *Algorithm* (90 s)
Run a full scenario on vision alone. Narrate from the dashboard as it goes: cues
come from pixels, the fast loop keeps the vehicle safe at 10 Hz, and the VLM is
called only when the scene is genuinely uncertain. No telemetry answers, no
hard-coded responses.

### 3. The green moment — *Algorithm + Storytelling* (60 s)
Scrub to the green-marker scene (milestone step 80). Walk the one decision:
- the agent **held** cautiously while unsure (`safe_slow`),
- it **rejected a stale answer** from the previous scene *by name*
  (`reasoning_context_mismatch`),
- then a **fresh VLM decision** arrived ("green traffic light indicating it is safe
  to proceed", confidence 0.80) and it **drove**.

Every clause of that sentence is one log row. This is the whole thesis in ten
seconds of trace.

### 4. The judge's swap — *Algorithm + Storytelling* (90 s)
The differentiator. Invite a judge to choose changes: reorder scenes, reword an
instruction (e.g. "TURN RIGHT" to "GO RIGHT", or strip the word "LEFT" off an arrow
sign so only the arrow remains). Edit the config live, relaunch, and it solves the
new scenario cold. Most teams demo a happy path; we hand the judges the test.

*(Rehearsed fallback: if the live edit runs long, show the pre-recorded swap run in
`artifacts/swap_rehearsal_20260612.jsonl` — all 7 scenes solved after reordering
and rewording, the "GO RIGHT" bait did not trick it into driving forward.)*

### 5. The receipt — *Technical Implementation + Storytelling* (40 s)
Open any decision in the dashboard or replay tool: the annotated frame, the
plain-language reason, the confidence, the latency, the source, and the scene
context the answer was computed for. Then show a **rejected** answer (step 65):
the system saying *no* is as auditable as it saying *yes*.

### Close — *Entrepreneurial Drive + Feasibility* (20 s)
Trust is the payload. Cloud-free today on a local server; Jetson onboard is the
productization step. The reasoner, the simulator, and the vehicle all sit behind
swappable seams — a rover is proven end to end, a copter is the same adapter
pattern. Every number we showed is a committed artifact, not a claim.

---

## Q&A ammunition

- **"Did you hard-code the answers?"** No, and we tested ourselves: reordered and
  reworded every scene and solved it cold (the swap run). Answers live in pixels.
- **"It called the green marker a traffic light."** Correct generalization, not a
  miss: the observation is honest, the concept ("green means proceed") is right,
  and the action is correct. It reasoned about the scene rather than memorizing it.
- **"What if the VLM is wrong?"** Three gates (fresh, confident, context-matched)
  must all pass before a VLM answer can steer; otherwise the vehicle slows. Safety
  states always outrank the VLM. We have a logged case of the model briefly
  answering wrong on a puzzle, then self-correcting, bounded the whole time.
- **"What about the comms-denied premise with a big model?"** The VLM runs locally,
  no link required. Onboard it is a Jetson with a quantized model; the reasoner is
  a config line, so a stronger or faster model drops in unchanged.
- **"Does it run on a real vehicle?"** Yes — it drove an ArduPilot SITL rover over
  MAVLink with verified bring-up (heartbeat, GPS, mode, arm) and groundspeed to
  1.64 m/s. Emergency stop means stop, and it disarms safely on shutdown.
- **"Known limitation?"** When two scenes both read as `unknown`, a VLM answer can
  briefly apply to the wrong one before self-correcting (~15 ticks, bounded). It is
  documented and on the roadmap to fix with finer cue granularity.

---

## Architecture, one diagram

```text
simulator/vehicle (adapter)
        │  frame + telemetry
        ▼
  ┌─────────────────── FAST LOOP (10 Hz, never blocks) ───────────────────┐
  │  perception → state machine → ARBITRATION → controller → command       │
  └───────────────────────────────▲───────────────────────────────────────┘
        │ escalate uncertain        │ latest answer (fresh? confident? in-context?)
        ▼                           │
  reasoning gate → queue → worker → VLM (Qwen2.5-VL)  ─→  shared answer slot
        (background thread, ~1.3 s, exception-isolated)
        │
        ▼
  JSONL log + annotated frame  →  dashboard / replay  (audit any decision)
```
