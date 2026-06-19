# What was added (event-readiness hardening)

This note records the new files added to make the agent robust to whatever the
judge's simulator API turns out to be on June 20, plus how to install and run.
**Nothing existing was modified** — every item below is a new, opt-in file.

Context: the judge (`Haxerus`, RedTeamHack.ca) reuses one FastAPI backend shape
across challenges (`find-my-force`: `/health` + `/feed/observations` + `/feed/stream`
+ `/submissions/*` + `/scores`, X-API-Key), but a prior UxS challenge
(`voice-driven-uxs`) used pymavlink/Gazebo instead. So the real interface is not
yet certain, and we keep both bets (HTTP and MAVLink) live until the 72-h spec
drop. See [INTEGRATION_RUNBOOK.md](INTEGRATION_RUNBOOK.md) for the full analysis.

## New files

### 1. `adapters/http_sim_stream_adapter.py`
A superset of your existing `http_sim_adapter.py`. Adds the two feed surprises
the real API is most likely to spring:
- **Streaming feed (SSE)** — `feed_mode: stream` holds an open connection to
  `/feed/stream` in a background thread; the control loop reads the latest frame
  from a shared slot and never blocks on the network (right for a live video feed).
- **Raw-byte frames** — `frame_mode: image_endpoint` fetches image bytes from a
  dedicated endpoint instead of base64-inside-JSON (which is heavy at video rates).

Defaults (`feed_mode: poll`, `frame_mode: inline_base64`) reproduce your current
adapter exactly. Your original adapter is untouched.

### 2. `tools/mock_sim_server.py`
A small FastAPI server that **mirrors the judge's backend shape** but serves
synthetic visual puzzles (colors, arrows, a "GO RIGHT" text-vs-arrow bait,
obstacle). Lets you rehearse the full agent loop end-to-end before event day,
against a real HTTP server. Exercises poll, SSE, inline-base64, and byte-frame
transports.

### 3. `adapters/event_adapter.py`
One event-day entry point. Set `event.transport` to `http` / `http_stream` /
`mavlink_rover` / `mavlink_copter` and it delegates to the right concrete
adapter. Replaces the previous ambiguity of two candidate "real API" adapters.

### 4. `agent/perception_robust.py`
A renderer-robust fast-loop color cue. The existing CV layer uses fixed HSV
cutoffs that "do not transfer to a different renderer"; on the judge's fresh
renderer that starves the VLM. This backend keys on **relative saturation**
(adaptive per-frame threshold + nearest-hue snapping), so it degrades gracefully
across renderers. Opt-in via a one-line factory branch (documented in the file).

### 5. `config/hackathon_event.yaml`
An event preset for the single entry point, tuned for an unfamiliar renderer
(cues allowed to fall through to the VLM; generous reasoning freshness budget).

### Supporting
- `docs/INTEGRATION_RUNBOOK.md` — spec→config mapping + 30-min event-day sequence.
- `tests/test_http_sim_stream_adapter.py` — covers poll, SSE-stream, and
  image-endpoint modes against a real local server. (`158` existing tests still pass.)
- `scripts/install.sh`, `scripts/start.sh` — setup on a fresh laptop and launch.

## Two optional one-line wirings (left for you to review)
Because no existing files were touched, the new pieces are inert until wired:

1. `main.py` `build_adapter()` — add an `"event"` branch returning `EventAdapter`.
2. `agent/perception.py` factory — add a `"cv_robust"` branch returning
   `RobustCVPerception` (else use `perception.backend: cv`).

Snippets for both are in the runbook (§1) and at the top of `perception_robust.py`.

## Verified
- New modules import cleanly; `perception_robust` reads a green marker as `go` @0.92.
- New adapter tests: 3 passed (poll / stream / image-endpoint).
- Full existing suite unchanged: **158 passed**.
