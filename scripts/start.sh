#!/usr/bin/env bash
# scripts/start.sh
#
# Launch autonomy_agent. One subcommand per thing you want to run.
#
# Usage:
#   ./scripts/start.sh                 # offline demo: mock adapter, no GPU/sim/net
#   ./scripts/start.sh offline         # same as above (explicit)
#   ./scripts/start.sh agent           # run the loop against a sim (see env vars)
#   ./scripts/start.sh mock-server     # start the local FastAPI mock sim (port 8000)
#   ./scripts/start.sh rehearse        # mock-server + agent, end-to-end, one command
#   ./scripts/start.sh dashboard       # open the Streamlit mission-control dashboard
#   ./scripts/start.sh test            # run the test suite
#
# Env vars (override defaults for `agent`):
#   ADAPTER  (default: http)               e.g. mock | http | event | mavlink
#   CONFIG   (default: config/http_sim.yaml)
#   STEPS    (default: 200)
#   PORT     (default: 8000)               port for the mock server
#   API_KEY  (default: empty = no auth)    X-API-Key the mock server requires

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if ! command -v uv >/dev/null 2>&1; then
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv not found. Run ./scripts/install.sh first." >&2
  exit 1
fi

ADAPTER="${ADAPTER:-http}"
CONFIG="${CONFIG:-config/http_sim.yaml}"
STEPS="${STEPS:-200}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-}"

CMD="${1:-offline}"

case "${CMD}" in
  offline)
    echo "==> offline demo (mock adapter, mock reasoner; no GPU/sim/network)"
    exec uv run python main.py --adapter mock --steps 150 --config config/settings.yaml
    ;;

  agent)
    echo "==> agent: adapter=${ADAPTER} config=${CONFIG} steps=${STEPS}"
    exec uv run python main.py --adapter "${ADAPTER}" --steps "${STEPS}" --config "${CONFIG}"
    ;;

  mock-server)
    echo "==> mock sim server on http://127.0.0.1:${PORT} (auth=${API_KEY:+on}${API_KEY:-off})"
    exec uv run python tools/mock_sim_server.py --port "${PORT}" --api-key "${API_KEY}"
    ;;

  rehearse)
    echo "==> rehearse: starting mock server in the background, then the agent"
    uv run python tools/mock_sim_server.py --port "${PORT}" --api-key "${API_KEY}" &
    SERVER_PID=$!
    # Make sure we always clean up the background server.
    trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT
    # Wait for /health to come up (up to ~10s).
    for _ in $(seq 1 50); do
      if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then break; fi
      sleep 0.2
    done
    echo "==> mock server ready; running agent (adapter=http, config=config/http_sim.yaml)"
    echo "    NOTE: reasoning uses vLLM per that config; with no vLLM on :8001 the"
    echo "    agent runs in safe degraded mode — transport is still exercised."
    uv run python main.py --adapter http --steps "${STEPS}" --config config/http_sim.yaml
    ;;

  dashboard)
    echo "==> Streamlit dashboard (needs the 'dashboard' extra; see install.sh)"
    exec uv run streamlit run dashboard/app.py
    ;;

  test)
    exec uv run pytest -q
    ;;

  -h|--help|help)
    sed -n '2,27p' "${BASH_SOURCE[0]}"
    ;;

  *)
    echo "unknown subcommand: ${CMD}" >&2
    sed -n '2,27p' "${BASH_SOURCE[0]}" >&2
    exit 2
    ;;
esac
