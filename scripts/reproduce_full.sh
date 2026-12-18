#!/usr/bin/env bash
# End-to-end reproduction script for ClimX UQ Track #1 (r123_m240_uq) and Main Track #27 (r124_m240).
# Streams the pinned full-resolution ClimX dataset from Hugging Face, fits the emulator weights,
# generates the Kaggle submission files, and exports member-0 daily fields as CF NetCDF4.
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

STORE_DIR=${STORE_DIR:-data/store}
WEIGHTS_DIR=${WEIGHTS_DIR:-weights/r123_m240_uq}
OUT_DIR=${OUT_DIR:-outputs}
DAILY_DIR=${DAILY_DIR:-daily_fields/r123_m240_uq}
WORKERS=${WORKERS:-32}
PRESET=${PRESET:-uq}

if [ ! -f "$STORE_DIR/meta.json" ]; then
  echo "[1/3] Preparing int16 band store from Hugging Face (pinned revision)..."
  uv run climx-repro prepare --store "$STORE_DIR" --workers 4
else
  echo "[1/3] Using existing store at $STORE_DIR"
fi

echo "[2/3] Training preset=$PRESET -> $WEIGHTS_DIR"
uv run climx-repro train --preset "$PRESET" --store "$STORE_DIR" --weights "$WEIGHTS_DIR" --workers "$WORKERS"

echo "[3/3] Running inference (UQ + Main + member-0 daily NetCDF4)..."
if [ "$PRESET" = "uq" ]; then
  uv run climx-repro infer \
    --store "$STORE_DIR" \
    --weights "$WEIGHTS_DIR" \
    --out-uq "$OUT_DIR/r123_m240_uq.parquet" \
    --save-daily "$DAILY_DIR" \
    --save-daily-members 0 \
    --workers "$WORKERS"
else
  uv run climx-repro infer \
    --store "$STORE_DIR" \
    --weights "$WEIGHTS_DIR" \
    --out-main "$OUT_DIR/r124_m240.parquet" \
    --save-daily "$DAILY_DIR" \
    --save-daily-members 0 \
    --workers "$WORKERS"
fi
