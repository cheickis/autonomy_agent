# Event-Day Integration Runbook

Goal: when the organizers' API spec lands (they said **72 hours before** the
June 20 event), get from "spec in hand" to "agent driving their sim" in **~30
minutes**, by editing **config only** — no code.

This repo is already config-driven. This runbook is the map from *their words* →
*our config keys*. It also records what the judge's prior repos tell us, so you
know which assumptions are confirmed vs. guessed.

---

## 0. What we know about the judge's stack (from their repos)

The judge is `Haxerus` (RedTeamHack.ca). Across challenges they reuse one
backend skeleton, but each challenge changes the payload:

| Repo | Interface | Frames? | Control | Relevance here |
|------|-----------|---------|---------|----------------|
| `find-my-force` | FastAPI: `/health`, `/feed/observations` (+`/feed/stream` SSE), `/submissions/*`, `/scores`, X-API-Key | No (RF signals) | `POST /submissions/classify` (a guess) | **API SHAPE** we cloned for `http_sim` |
| `voice-driven-uxs` | pymavlink over UDP **multicast** (`mcast:`), Gazebo + ArduPilot SITL | No camera | MAVLink GUIDED position targets | **MAVLink path** (our mavlink adapters) |
| `provenance-hackathon` | `POST /verify`, Ed25519 | No | n/a | confirms the org cares about **audit/anti-spoof** |

**Confirmed:** the HTTP shape (feed/observations + stream, submissions, scores,
X-API-Key, cursor `since`+`limit`, `{"observations":[...]}` wrapper).
**Guessed (must verify in their CHALLENGE.md):** that the frame is a base64
`frame` field, that the command endpoint is `/submissions/command` taking
`{throttle,steering,brake}`, and that this challenge is HTTP at all rather than
MAVLink/Gazebo like voice-driven-uxs.

So we keep **both** bets live: `http` / `http_stream` and `mavlink_*`.

---

## 1. First decision: which transport?

Read their spec, then set `event.transport` in `config/hackathon_event.yaml`:

| If the spec says... | Set `event.transport` |
|---------------------|-----------------------|
| "GET frame / POST command over HTTP", base64 image in JSON, snapshot poll | `http` |
| HTTP but a **streaming** video feed (SSE/`text/event-stream`) or a separate image-bytes endpoint | `http_stream` |
| "connect with pymavlink", `mcast:`/`udpin:`, launch Gazebo+SITL, ground vehicle | `mavlink_rover` |
| same but a drone/quad | `mavlink_copter` |

To run the single entry point, register `EventAdapter` once in `main.py`
`build_adapter()` (your call — review first):

```python
if adapter_name == "event":
    from adapters.event_adapter import EventAdapter
    return EventAdapter(config=config)
```

Then: `uv run python main.py --adapter event --config config/hackathon_event.yaml`

---

## 2. HTTP transport: field-by-field mapping

Everything lives under `http_sim:` in `config/hackathon_event.yaml`.

| Their CHALLENGE.md says | Our config key | Notes |
|--------------------------|----------------|-------|
| base URL / host:port | `http_sim.base_url` | strip trailing slash |
| auth header name/value | `http_sim.api_key` | we send it as `X-API-Key`; if they use `Authorization: Bearer`, tell me and I'll add a header-name key |
| feed endpoint path | `endpoints.feed` | e.g. `/feed/observations` |
| SSE stream path | `endpoints.stream` | only if `feed_mode: stream` |
| separate frame-image path | `endpoints.frame` | only if `frame_mode: image_endpoint` |
| command/submit path | `endpoints.command` | |
| score/status path | `endpoints.status` | |
| feed wraps list under key `X` | `keys.observations_list` | `null`/bare-array and single-object are auto-handled |
| pagination cursor field | `keys.cursor` | used for `?since=` |
| image field in observation | `keys.frame` | base64 string |
| step/tick field | `keys.step` | |
| speed/velocity field | `keys.speed` | |
| SSE envelope data field | `keys.stream_data` | set to `""` if each `data:` line is the raw observation object |

**`feed_mode`** (`http_stream` only): `poll` (default) or `stream` (hold an open
SSE connection in a background thread; control loop never blocks on the feed).

**`frame_mode`**: `inline_base64` (frame is base64 in the JSON) or
`image_endpoint` (fetch raw image bytes from `endpoints.frame`).

### Command body shape
If their command body differs from `{throttle, steering, brake, step}`, that is
the one place you may need a 3-line code tweak in the adapter's `send_command`.
Flag it to me and I'll ship a patched `send_command` as a new override.

---

## 3. MAVLink transport: checklist

Under `mavlink:` in the config.

- `connection`: `mcast:` (voice-driven-uxs style) or `udpin:0.0.0.0:14550`.
- `mode_on_start` / `arm_on_start`: match what their brief allows.
- Joystick control is already MANUAL_CONTROL (`mavlink_rover_adapter.py` maps
  y=steering, z=throttle) — that matches "joystick-style control commands".
- **GPS-denied**: this challenge removes GPS (voice-driven-uxs *required* it).
  If it's MAVLink/Gazebo, confirm the EKF converges with a non-GPS source
  (optical flow / visual odometry), not just that it arms. See
  `config/gpsdenied.parm` and the rover GPS-denied config.
- Video over MAVLink/Gazebo: set `video_source` (`udp` / `device` / `shm`) and
  bridge frames in (see `tools/gz_frame_bridge.py`).

---

## 4. Rehearse BEFORE event day (no judge server needed)

Stand up the local mock that mirrors find-my-force and serves synthetic puzzles:

```bash
uv pip install fastapi "uvicorn[standard]"
uv run python tools/mock_sim_server.py --port 8000 --api-key test-key
```

In another terminal, point the config at it (`base_url: http://localhost:8000`,
`api_key: test-key`) and run the loop both ways:

```bash
# poll + base64 (http transport)
uv run python main.py --adapter http --steps 200 --config config/http_sim.yaml

# stream + SSE (http_stream transport) — set feed_mode: stream first
uv run python main.py --adapter event --steps 200 --config config/hackathon_event.yaml
```

You should see commands logged on the server side and the mission complete after
the scenario is walked. The mock includes a "GO RIGHT" text-vs-arrow bait to
confirm the agent reads pixels.

---

## 5. 30-minute event-day sequence

1. Read CHALLENGE.md. Decide transport (§1).
2. Fill `http_sim` (§2) **or** `mavlink` (§3) in `config/hackathon_event.yaml`.
3. Start vLLM on 8001; confirm the health line says it's serving the model.
4. Smoke test: `--steps 20`, watch the first feed poll/stream succeed and one
   command POST get a 2xx.
5. If frames look wrong: check `image_width/height`, `frame_mode`, and whether
   the renderer needs `perception.backend: cv_robust` (unfamiliar colors).
6. If the VLM is starved (all `safe_slow`): raise `max_reasoning_age_steps` or
   `min_blob_fraction`, or drop to a faster model.
7. Full run. The hash-chained JSONL + dashboard is your receipt — that is the
   deliverable the judge's provenance background will reward.

---

## 6. Known assumptions to re-verify the moment the spec lands

- [ ] Is it HTTP at all, or MAVLink/Gazebo like voice-driven-uxs?
- [ ] Auth header name (`X-API-Key` vs `Authorization`)?
- [ ] Frame delivery: base64-in-JSON, byte endpoint, SSE, or MJPEG/RTSP?
- [ ] Command body schema and value ranges (normalized -1..1 vs RC µs)?
- [ ] What counts as mission success in `/scores` (so we detect completion)?
- [ ] Are puzzles adversarial (conflicting text vs. arrow, spoofed cues)?
