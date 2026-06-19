#!/usr/bin/env bash
# scripts/install.sh
#
# Set up autonomy_agent on a fresh laptop (Linux / macOS).
# Installs uv if missing, then the Python deps from the lockfile.
#
# Usage:
#   ./scripts/install.sh            # core deps + dashboard + mock-server deps
#   ./scripts/install.sh --vlm      # also install the heavy VLM extras (torch)
#   ./scripts/install.sh --no-dash  # skip the Streamlit dashboard extra
#
# It is idempotent: safe to re-run. It does NOT install system packages for
# Gazebo / ROS / vLLM — those are optional and documented in the README.

set -euo pipefail

# Resolve repo root from this script's location, so it works from anywhere.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

WITH_VLM=0
WITH_DASH=1
for arg in "$@"; do
  case "${arg}" in
    --vlm)     WITH_VLM=1 ;;
    --no-dash) WITH_DASH=0 ;;
    -h|--help)
      sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown arg: ${arg}" >&2; exit 2 ;;
  esac
done

echo "==> autonomy_agent install (repo: ${REPO_ROOT})"

# 1. uv (Python toolchain / venv manager)
if ! command -v uv >/dev/null 2>&1; then
  echo "==> uv not found; installing..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Make uv available in this shell for the rest of the script.
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv installed but not on PATH. Open a new shell and re-run, or"
  echo "       add ~/.local/bin to your PATH." >&2
  exit 1
fi
echo "==> uv: $(uv --version)"

# 2. Core + dashboard dependencies (from pyproject + uv.lock, reproducible).
EXTRAS=()
if [[ "${WITH_DASH}" -eq 1 ]]; then EXTRAS+=(--extra dashboard); fi
if [[ "${WITH_VLM}"  -eq 1 ]]; then EXTRAS+=(--extra vlm); fi

echo "==> uv sync ${EXTRAS[*]:-}"
uv sync "${EXTRAS[@]:-}"

# 3. Mock sim server deps (fastapi is not in the lockfile; uvicorn already is).
echo "==> installing mock-server deps (fastapi, uvicorn)"
uv pip install "fastapi" "uvicorn[standard]"

# 4. Smoke check.
echo "==> verifying the install"
uv run python -c "import numpy, cv2, yaml, requests; print('core imports OK')"
uv run python -c "import adapters.http_sim_stream_adapter, adapters.event_adapter, agent.perception_robust; print('agent modules OK')"

echo ""
echo "==> DONE. Next:"
echo "    Run the offline demo:    ./scripts/start.sh demo"
echo "    Run against mock server: ./scripts/start.sh mock   (then, elsewhere) ./scripts/start.sh agent"
echo "    Open the dashboard:      ./scripts/start.sh dashboard"
echo "    Run the test suite:      uv run pytest -q"
