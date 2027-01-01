#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-../../futurekl/backend/.venv/bin/python}"
MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
OUT="${OUTPUT:-../final_res/full_dataset_qwen3_0.6b_20261230}"
INDICES="$(seq -s, 0 89)"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export FINAL_TODAY_DEVICE="${FINAL_TODAY_DEVICE:-cuda:1}"

run() {
  "$PY" -B run_experiments.py --output "$OUT" --resume "$@"
}

run --profile standard --models "$MODEL"

run --profile grid --models "$MODEL" --indices "$INDICES" \
  --grid-json '{"task":["methods"],"m":[2,12,48,100],"frac":[0.2],"sink":[4],"max_tokens":[384],"batch_units":[16],"observation_window":[32],"apply_chat_template":[true]}'

run --profile grid --models "$MODEL" --indices "$INDICES" \
  --grid-json '{"task":["methods"],"m":[100],"frac":[0.05,0.2,0.8],"sink":[4],"max_tokens":[384],"batch_units":[16],"observation_window":[32],"apply_chat_template":[true]}'

run --profile grid --models "$MODEL" --indices "$INDICES" \
  --grid-json '{"task":["methods"],"m":[100],"frac":[0.2],"sink":[0,4,8],"max_tokens":[384],"batch_units":[16],"observation_window":[32],"apply_chat_template":[true]}'

run --profile grid --models "$MODEL" --indices "$INDICES" \
  --grid-json '{"task":["methods"],"m":[100],"frac":[0.2],"sink":[4],"max_tokens":[32,384,512],"batch_units":[16],"observation_window":[32],"apply_chat_template":[true]}'

run --profile grid --models "$MODEL" --indices "$INDICES" \
  --grid-json '{"task":["methods"],"m":[100],"frac":[0.2],"sink":[4],"max_tokens":[384],"batch_units":[2,16,32],"observation_window":[32],"apply_chat_template":[true]}'

run --profile grid --models "$MODEL" --indices "$INDICES" \
  --grid-json '{"task":["methods"],"m":[100],"frac":[0.2],"sink":[4],"max_tokens":[384],"batch_units":[16],"observation_window":[4,32,128],"apply_chat_template":[true]}'

run --profile grid --models "$MODEL" --indices "$INDICES" \
  --grid-json '{"task":["methods"],"m":[100],"frac":[0.2],"sink":[4],"max_tokens":[384],"batch_units":[16],"observation_window":[32],"apply_chat_template":[true,false]}'

"$PY" -B export_results.py --output "$OUT"