"""Command-line interface for the ClimX reproducibility package."""
from __future__ import annotations

import argparse
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from .data import HF_REVISION, INDEX_VARS, repack, repack_remote
from .model import PRESETS, infer_model, train_model


def cmd_prepare(a):
    if a.data is not None:
        repack(a.data, a.store, band_rows=a.band_rows, variables=INDEX_VARS)
    else:
        repack_remote(
            a.store,
            raw_dir=a.raw_dir,
            band_rows=a.band_rows,
            variables=INDEX_VARS,
            revision=a.revision,
            keep_raw=a.keep_raw,
            workers=min(a.workers, 4),
        )


def _preset_cfg(a):
    cfg = PRESETS[a.preset]
    if a.members is not None:
        cfg = replace(cfg, members=a.members)
    if a.seed is not None:
        cfg = replace(cfg, seed=a.seed)
    return cfg


def cmd_train(a):
    cfg = _preset_cfg(a)
    train_model(a.store, a.weights, cfg, workers=a.workers)


def cmd_infer(a):
    infer_model(
        a.store,
        a.weights,
        out_main=a.out_main,
        out_uq=a.out_uq,
        save_daily_dir=a.save_daily,
        save_daily_members=a.save_daily_members,
        workers=a.workers,
    )


def cmd_verify(a) -> int:
    pred = pd.read_parquet(a.pred)
    ref = pd.read_parquet(a.ref)
    if list(pred.columns) != list(ref.columns):
        raise SystemExit(f"column mismatch: pred={list(pred.columns)[:5]}... vs ref={list(ref.columns)[:5]}...")
    if pred.shape != ref.shape:
        raise SystemExit(f"shape mismatch: pred={pred.shape} vs ref={ref.shape}")

    val_cols = [c for c in pred.columns if c != "row_id"]
    p_arr = pred[val_cols].to_numpy(dtype=np.float64)
    r_arr = ref[val_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(p_arr).all():
        raise SystemExit("reproduced submission contains non-finite values")
    if not np.array_equal(pred["row_id"].to_numpy(), ref["row_id"].to_numpy()):
        raise SystemExit("row_id mismatch")

    diff = np.abs(p_arr - r_arr)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    corr = float(np.corrcoef(p_arr.ravel(), r_arr.ravel())[0, 1])
    print(f"shape={pred.shape} max_abs_diff={max_diff:.3e} mean_abs_diff={mean_diff:.3e} corr={corr:.12f}")
    if max_diff > a.atol:
        raise SystemExit(f"FAIL: max_abs_diff {max_diff:.3e} > atol {a.atol:.3e}")
    print("PASS")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="climx-repro")
    sub = p.add_subparsers(dest="cmd", required=True)
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

    p_prep = sub.add_parser("prepare", help="build band-major store from local NetCDFs or Hugging Face")
    p_prep.add_argument("--data", default=None, help="local ClimX NetCDF root; omit to stream from Hugging Face")
    p_prep.add_argument("--store", required=True, help="output store directory")
    p_prep.add_argument("--raw-dir", default="data/raw_tmp", help="temp download dir for HF mode")
    p_prep.add_argument("--revision", default=HF_REVISION, help="Hugging Face dataset revision")
    p_prep.add_argument("--keep-raw", action="store_true", help="keep downloaded HF NetCDF files")
    p_prep.add_argument("--band-rows", type=int, default=4)
    p_prep.add_argument("--workers", type=int, default=default_workers)

    p_tr = sub.add_parser("train", help="fit global predictors and per-band quantile weights")
    p_tr.add_argument("--preset", choices=sorted(PRESETS), default="uq")
    p_tr.add_argument("--store", required=True)
    p_tr.add_argument("--weights", required=True)
    p_tr.add_argument("--members", type=int, default=None, help="override ensemble size (default: 240)")
    p_tr.add_argument("--seed", type=int, default=None, help="override random seed (default: 0)")
    p_tr.add_argument("--workers", type=int, default=default_workers)

    p_inf = sub.add_parser("infer", help="run inference from saved weights to submission and/or daily fields")
    p_inf.add_argument("--store", required=True)
    p_inf.add_argument("--weights", required=True)
    p_inf.add_argument("--out-main", default=None, help="output Main Track .parquet path")
    p_inf.add_argument("--out-uq", default=None, help="output UQ Track .parquet or .csv path")
    p_inf.add_argument("--save-daily", default=None, help="optional directory to save daily NetCDF4 fields")
    p_inf.add_argument("--save-daily-members", default=None,
                       help="member indices for --save-daily, e.g. '0', '0-2', '0,5', or 'all' (default: '0')")
    p_inf.add_argument("--workers", type=int, default=default_workers)

    p_ver = sub.add_parser("verify", help="verify a reproduced parquet against a submitted parquet")
    p_ver.add_argument("--pred", required=True)
    p_ver.add_argument("--ref", required=True)
    p_ver.add_argument("--atol", type=float, default=1e-5)

    a = p.parse_args(argv)
    {"prepare": cmd_prepare, "train": cmd_train, "infer": cmd_infer, "verify": cmd_verify}[a.cmd](a)
