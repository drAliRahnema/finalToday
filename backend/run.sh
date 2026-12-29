#!/usr/bin/env bash
# Start the Future-KL Lab API server.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
elif [[ -x "../../futurekl/backend/.venv/bin/python" && -z "${FINAL_TODAY_SELF_CONTAINED:-}" ]]; then
  # convenient local reuse of the thesis environment when present
  PYTHON="../../futurekl/backend/.venv/bin/python"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8010}"
exec "$PYTHON" -m uvicorn app.main:app --host "$HOST" --port "$PORT" "$@"
