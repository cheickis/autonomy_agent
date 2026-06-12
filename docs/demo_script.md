# Demo Script: Comms-Denied Autonomy Agent

Red Team Hacks Toronto, June 20, 2026. Format: 5-minute demo + 2-minute Q&A.
Judging criteria: Entrepreneurial Drive, Algorithm, Technical Implementation,
Feasibility/Scalability, Storytelling.

## The one-sentence pitch

A vehicle that loses comms cannot phone home for help, so ours carries its own
judgment: a fast reflex loop that never blocks, a local vision-language model
that reads the scene, and an arbiter that decides, every tenth of a second,
whose answer to trust, and writes down why.

## Architecture (for the slide)

```text
simulator API
-> frame + telemetry (+ depth)
-> CV perception (cue + confidence)        [fast path, 10 Hz]
-> state machine (fast state)
-> reasoning gate --(hard scenes only)--> background VLM (Qwen2.5-VL-3B, local)
-> arbitration (safety > context > confidence > freshness)
-> joystick command
-> simulator
-> JSONL decision trace + dashboard
```

## Minute-by-minute

### 0:00 to 0:45, the premise (Storytelling)
Comms-denied means no cloud, no operator, no second chances. Everything you
are about to see runs on this laptop: the sim, the perception, and the
3-billion-parameter vision model interpreting the scenes. Nothing leaves the
machine.

### 0:45 to 2:30, live run (Algorithm + Technical Implementation)
Start the agent on the scenario. Narrate the two loops over the dashboard:

- Plain road: fast loop drives on CV alone, VLM idle. "We do not spend seconds
  of model time on scenes a rule can handle in microseconds."
- First puzzle sign: perception says "unknown, low confidence", the gate fires,
  the agent **slows down and thinks** (amber HOLDING FOR REASONING on the
  dashboard), then the override lands: action, model's stated reason, measured
  latency, and the source label VLM REASONING. "That label is earned. Mock or
  debug output labels itself as such; we never dress plumbing up as vision."
- Obstacle: safety priority overrules everything, including a fresh model
  answer. "The model advises; the reflex layer has veto."

### 2:30 to 3:30, the generalization story (Algorithm + Entrepreneurial Drive)
The judges test fresh scenarios, so hard-coding answers is worthless. Two
proofs we generalize:

1. **Live scenario swap**: edit the scenario YAML in front of them (new scene
   order or a new instruction), rerun, agent solves it cold. Answers exist
   only in pixels; telemetry is whitelisted before it can touch the prompt.
2. **The anchoring war story**: our multi-scene harness caught the 3B model
   parroting a filled-in JSON example, claiming a left arrow on an empty road.
   We fixed the prompt, then proved 9/9 across left/right/stop and honest
   low-confidence caution on a plain road. "We test our reasoning layer the
   way you test code, and we kept the receipts."

### 3:30 to 4:30, the decision trace (Storytelling + Feasibility)
Open `tools/replay_run.py` on the run that just happened: every step shows the
cue, both candidate decisions, the arbitration reason in plain English, and the
command. Show one rejected stale result (`reasoning_context_mismatch`): "the
agent refused to act on an answer to a question it was no longer looking at."

### 4:30 to 5:00, feasibility and the road (Feasibility/Scalability)
Same agent, five adapters: mock, our training sim, CARLA, the organizers' HTTP
dialect, and ArduPilot/MAVLink with verified rover axis mapping. Swapping sims
is config, not code. Tier 1 of this stack (reflex loop + depth) runs on a
Jetson Orin Nano; the VLM tier maps onto Orin-class hardware as models shrink.
That is the onboard story, stated honestly: today the VLM runs on this laptop's
GPU, fully offline.

## Q&A ammunition

- "What if the model is wrong?" Arbitration: confidence floor, freshness
  window, context match, and safety veto. Wrong but confident still cannot
  override a detected obstacle.
- "What if the model dies?" Named failure reasons in every log row; the agent
  degrades to safe_slow rather than guessing. Known gap, stated plainly: no
  automatic hold-expiry fallback yet.
- "How do we know you did not hard-code the puzzles?" Telemetry whitelist,
  HUD answer-leak guards, and the scenario swap you just watched.
- "Latency?" Measured, not guessed: ~1.3 s steady state, 3.8 s cold start, and
  the freshness window is tuned from those measurements by a harness that
  prints the recommended value.

## Pre-demo checklist

- [ ] Port 8000 is FREE (kill leftover docker; it answered 404s once before)
- [ ] vLLM up on 8001 BEFORE the run; one `tools/test_reasoner.py` smoke pass
- [ ] Gazebo down while vLLM runs (GPU contention on the 12 GB card)
- [ ] Dashboard open on the correct (latest) log
- [ ] Scenario-swap YAML edit staged and rehearsed
- [ ] Replay command ready: `uv run python tools/replay_run.py --only-overrides`
- [ ] Fallback narrative ready if the live run misbehaves: replay the morning's
      good run, honestly labeled as a recording

## Run-up plan to June 20

1. June 12-13: milestone rerun with installed patches (green_marker must
   complete via reasoning_override, every override source=vllm_vlm); commit
   and push.
2. June 13-14: rover-with-agent run on pure SITL (bring-up prints GPS OK,
   MANUAL confirmed, armed confirmed, then groundspeed in telemetry).
3. June 14-15: team drill, all five: docker compose find-my-force, walk the
   participant flow, fork provenance-hackathon, time the CHALLENGE.md read,
   assign roles (adapter / agent+tuning / dashboard / deck / presenter).
4. June 15-17: pitch deck mapped to the five criteria; two cold rehearsals of
   this script including the live scenario swap; decide go/no-go on writing
   the gz-transport video source for Pattern-B-with-camera.
5. June 18: feature freeze. Jetson Tier 1 table exhibit goes or gets cut today.
6. June 19: full dress rehearsal on a clean clone, exact README paths.
7. June 20: clone to their exact path, venv before launch scripts, Gazebo
   before SITL, wait for the EKF line, watch_status.py always running, agent
   on their sim within 45 minutes, something running before lunch.
