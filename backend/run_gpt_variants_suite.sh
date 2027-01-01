#!/usr/bin/env bash
# اجرای کامل مجموعهٔ آزمایش‌های گونه‌های GPT.
#
# مرحلهٔ اول (مرجع، آموزش، سلامت، اجرای اصلی) روی یک کارت گرافیک اجرا می‌شود.
# مرحلهٔ دوم (شبکهٔ محورها) به دو نیمه شکسته و هم‌زمان روی دو کارت اجرا می‌شود.
# در پایان دو فایل نیمهٔ شبکه ادغام و گزارش تحلیلی ساخته می‌شود.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-../../futurekl/backend/.venv/bin/python}"
OUT="${OUT:-../final_res/gpt_variants_suite_20261230}"
DEV_A="${DEV_A:-cuda:1}"
DEV_B="${DEV_B:-cuda:0}"
SHARD_A="${SHARD_A:-mha,gqa,mla,swa}"
SHARD_B="${SHARD_B:-moe,ffn,dsa,kv_sharing}"

mkdir -p "$OUT"

echo "== مرحلهٔ ۱: مرجع، آموزش، سلامت، اجرای اصلی =="
FINAL_TODAY_DEVICE="$DEV_A" "$PY" -B run_gpt_variants_suite.py \
  --out "$OUT" --phases reference,train,parity,main --resume

echo "== مرحلهٔ ۲: شبکهٔ محورها (دو نیمهٔ موازی) =="
FINAL_TODAY_DEVICE="$DEV_A" "$PY" -B run_gpt_variants_suite.py \
  --out "$OUT" --phases grid --variants "$SHARD_A" --tag a --resume \
  > "$OUT/grid_a.log" 2>&1 &
PID_A=$!
FINAL_TODAY_DEVICE="$DEV_B" "$PY" -B run_gpt_variants_suite.py \
  --out "$OUT" --phases grid --variants "$SHARD_B" --tag b --resume \
  > "$OUT/grid_b.log" 2>&1 &
PID_B=$!
wait "$PID_A" "$PID_B"

echo "== مرحلهٔ ۳: ادغام نیمه‌ها =="
cat "$OUT/grid_a.jsonl" "$OUT/grid_b.jsonl" > "$OUT/grid.jsonl"

echo "== مرحلهٔ ۴: خروجی و گزارش =="
"$PY" -B run_gpt_variants_suite.py --out "$OUT" --phases export,analysis

echo "تمام شد: $OUT/report.md"
