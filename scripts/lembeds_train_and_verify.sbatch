#!/bin/bash
#SBATCH --job-name=climx_repro
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=gpu_l40s
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=06:00:00
# Train, infer, and verify both UQ #1 (r123_m240_uq) and Main #27 (r124_m240) on lembeds-gpu
# against the exact locked Kaggle submissions using ~/climx/data/store. CPU-only.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

CLIMX_ROOT=${CLIMX_ROOT:-$HOME/climx}
REPRO_DIR=${REPRO_DIR:-$CLIMX_ROOT/repro_package}
STORE_DIR=${STORE_DIR:-$CLIMX_ROOT/data/store}

cd "$REPRO_DIR"
uv sync --frozen -q

echo "=== [1/2] UQ #1 preset (r123_m240_uq) ==="
uv run climx-repro train --preset uq --store "$STORE_DIR" --weights weights/r123_m240_uq --workers 32
uv run climx-repro infer \
  --store "$STORE_DIR" \
  --weights weights/r123_m240_uq \
  --out-uq outputs/r123_m240_uq.parquet \
  --save-daily daily_fields/r123_m240_uq \
  --save-daily-members 0 \
  --workers 32
uv run climx-repro verify \
  --pred outputs/r123_m240_uq.parquet \
  --ref "$CLIMX_ROOT/submissions/r123_m240_uq.parquet"

echo "=== [2/2] Main #27 preset (r124_m240) ==="
uv run climx-repro train --preset main --store "$STORE_DIR" --weights weights/r124_m240 --workers 32
uv run climx-repro infer \
  --store "$STORE_DIR" \
  --weights weights/r124_m240 \
  --out-main outputs/r124_m240.parquet \
  --save-daily daily_fields/r124_m240 \
  --save-daily-members 0 \
  --workers 32
uv run climx-repro verify \
  --pred outputs/r124_m240.parquet \
  --ref "$CLIMX_ROOT/submissions/r124_m240.parquet"
