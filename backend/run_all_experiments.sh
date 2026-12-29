#!/usr/bin/env bash
# Run the reproducible experiment pipeline sequentially for all registered models.
# Standard covers all dataset items at default UI settings; grid covers the
# complete UI control-level sweep on the representative item. The full Cartesian
# product (all items x all control combinations) is only enabled with CARTESIAN=1
# because it contains billions of requests and resumes one result at a time.
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif [[ -x "../../futurekl/backend/.venv/bin/python" && -z "${FINAL_TODAY_SELF_CONTAINED:-}" ]]; then
  PY="../../futurekl/backend/.venv/bin/python"
fi
OUT="${OUTPUT:-../final_res}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

MODEL_ARGS=()
if [[ -n "${MODELS:-}" ]]; then
  # MODELS is a comma or space separated list of registered Hugging Face ids.
  IFS=',' read -r -a _models <<< "${MODELS}"
  cleaned=()
  for m in "${_models[@]}"; do
    m="${m#"${m%%[![:space:]]*}"}"
    m="${m%"${m##*[![:space:]]}"}"
    [[ -n "$m" ]] && cleaned+=("$m")
  done
  MODEL_ARGS=(--models "${cleaned[@]}")
fi
INDEX_ARGS=()
if [[ -n "${INDICES:-}" ]]; then
  INDEX_ARGS=(--indices "${INDICES}")
fi

status=0
run_step() {
  echo "==> $*"
  set +e
  "$PY" -B "$@"
  local rc=$?
  set -e
  if (( rc == 1 )); then
    # Missing models or an interrupted sweep mark the run incomplete but must
    # not discard already saved results for local models.
    status=1
  elif (( rc > 1 )); then
    exit "$rc"
  fi
}

if [[ "${SKIP_REFS:-0}" != "1" ]]; then
  run_step run_experiments.py --output "$OUT" --references
fi

run_step run_experiments.py --output "$OUT" --profile standard --resume "${MODEL_ARGS[@]}" "${INDEX_ARGS[@]}"

if [[ -z "${GRID_JSON:-}" ]]; then
  run_step run_experiments.py --output "$OUT" --profile grid --resume "${MODEL_ARGS[@]}" "${INDEX_ARGS[@]}"
else
  run_step run_experiments.py --output "$OUT" --profile grid --resume --grid-json "$GRID_JSON" "${MODEL_ARGS[@]}" "${INDEX_ARGS[@]}"
fi

if [[ "${CARTESIAN:-0}" == "1" ]]; then
  run_step run_experiments.py --output "$OUT" --profile exhaustive --confirm-exhaustive --resume "${MODEL_ARGS[@]}" "${INDEX_ARGS[@]}"
fi

"$PY" -B export_results.py --output "$OUT"
exit "$status"
