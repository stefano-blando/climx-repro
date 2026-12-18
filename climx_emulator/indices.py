"""Fast, vectorised NumPy implementation of the 15 ClimX extreme indices.

Matches the official xclim implementation (IPL-UV/ClimX `indices_xclim.py`) year-by-year
on `(n_days, n_cells)` arrays.

Conventions:
- Temperatures in Kelvin, precipitation in mm/day (`kg m-2 s-1 * 86400`).
- `doy0` is the 0-based day-of-year (0..364 for a noleap calendar).
- Percentile thresholds are `(365, C)` arrays from `percentile_doy`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KG_M2_S_TO_MM_DAY = 86400.0
T0 = 273.15

# Canonical order in the official Kaggle submission schema (`official/kaggle_submission.py`)
CLIMX_INDEX_COLUMNS: tuple[str, ...] = (
    "TXx",
    "TNn",
    "SU",
    "TR",
    "FD",
    "ID",
    "WSDI",
    "CSDI",
    "GSL",
    "Rx5day",
    "CDD",
    "CWD",
    "R95p",
    "R10mm",
    "SDII",
)

# Order used internally by the ported pipeline (note R10mm / SDII order differs from CLIMX_INDEX_COLUMNS)
INDEX_NAMES: tuple[str, ...] = (
    "TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
    "Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm",
)

UQ_QUANTILES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95)


def _forward_runs(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape, dtype=np.int16)
    run = np.zeros(mask.shape[1:], dtype=np.int16)
    for t in range(mask.shape[0]):
        run = (run + 1) * mask[t]
        out[t] = run
    return out


def _backward_runs(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape, dtype=np.int16)
    run = np.zeros(mask.shape[1:], dtype=np.int16)
    for t in range(mask.shape[0] - 1, -1, -1):
        run = (run + 1) * mask[t]
        out[t] = run
    return out


def longest_run(mask: np.ndarray) -> np.ndarray:
    run = np.zeros(mask.shape[1:], dtype=np.int16)
    best = np.zeros(mask.shape[1:], dtype=np.int16)
    for t in range(mask.shape[0]):
        run = (run + 1) * mask[t]
        np.maximum(best, run, out=best)
    return best.astype(np.float32)


def windowed_run_count(mask: np.ndarray, window: int) -> np.ndarray:
    r = _forward_runs(mask)
    s = _backward_runs(mask)
    full = r.astype(np.int32) + s - 1
    return ((full >= window) & mask).sum(axis=0).astype(np.float32)


def percentile_doy(base: np.ndarray, doy0: np.ndarray, per: float, window: int = 5,
                   n_doy: int = 365) -> np.ndarray:
    """Replicate `xclim.core.calendar.percentile_doy` (Hyndman & Fan type 8)."""
    T, C = base.shape
    half = window // 2
    padded = np.full((T + 2 * half, C), np.nan, dtype=np.float64)
    padded[half:half + T] = base
    out = np.empty((n_doy, C), dtype=np.float64)
    for d in range(n_doy):
        idx = np.nonzero(doy0 == d)[0]
        if idx.size == 0:
            out[d] = np.nan
            continue
        offs = (idx[:, None] + np.arange(window)[None, :]).ravel()
        offs = offs[(offs >= half) & (offs < half + T)]
        sample = padded[offs]
        if np.isnan(sample).any():
            out[d] = np.nanpercentile(sample, per, axis=0, method="median_unbiased")
        else:
            out[d] = np.percentile(sample, per, axis=0, method="median_unbiased")
    return out


@dataclass
class Thresholds:
    tx90: np.ndarray
    tn10: np.ndarray
    pr95: np.ndarray


@dataclass
class YearState:
    """Carries the last 4 days of precipitation so Rx5day is continuous across year boundaries."""
    pr_tail: np.ndarray | None = None


def _gsl(tas: np.ndarray, doy0: np.ndarray, thresh: float = T0 + 5.0, window: int = 6,
         mid_doy0: int | None = None) -> np.ndarray:
    n, _ = tas.shape
    if mid_doy0 is None:
        mid_doy0 = 181
    mid_idx = int(np.searchsorted(doy0, mid_doy0))
    warm = tas >= thresh
    s_warm = _backward_runs(warm)
    s_cold = _backward_runs(~warm)

    big = n + 10
    t_idx = np.arange(n)[:, None]
    start = np.where(s_warm >= window, t_idx, big).min(axis=0)
    has_start = start < mid_idx

    end_ok = (s_cold >= window) & (t_idx >= mid_idx) & (t_idx > start[None, :])
    end = np.where(end_ok, t_idx, big).min(axis=0)
    end = np.where(end >= big, n, end)
    length = np.where(has_start, end - start, 0)
    return length.astype(np.float32)


def year_indices(tasmax: np.ndarray, tasmin: np.ndarray, tas: np.ndarray, pr_mm: np.ndarray,
                 doy0: np.ndarray, thr: Thresholds, state: YearState | None = None) -> dict[str, np.ndarray]:
    """Compute all 15 annual indices for one year. Arrays `(n_days, C)`."""
    out: dict[str, np.ndarray] = {}
    d = np.clip(doy0, 0, thr.tx90.shape[0] - 1)
    c = lambda v, a: a.dtype.type(v)

    out["TXx"] = tasmax.max(axis=0).astype(np.float32)
    out["TNn"] = tasmin.min(axis=0).astype(np.float32)
    out["SU"] = (tasmax > c(T0 + 25.0, tasmax)).sum(axis=0).astype(np.float32)
    out["TR"] = (tasmin > c(T0 + 20.0, tasmin)).sum(axis=0).astype(np.float32)
    out["FD"] = (tasmin < c(T0, tasmin)).sum(axis=0).astype(np.float32)
    out["ID"] = (tasmax < c(T0, tasmax)).sum(axis=0).astype(np.float32)
    out["WSDI"] = windowed_run_count(tasmax > thr.tx90[d], 6)
    out["CSDI"] = windowed_run_count(tasmin < thr.tn10[d], 6)
    out["GSL"] = _gsl(tas, doy0, thresh=c(T0 + 5.0, tas))

    if state is not None and state.pr_tail is not None:
        ext = np.concatenate([state.pr_tail, pr_mm], axis=0)
        k0 = state.pr_tail.shape[0]
    else:
        ext, k0 = pr_mm, 0
    cs = np.concatenate([np.zeros((1,) + ext.shape[1:], dtype=np.float64), np.cumsum(ext, axis=0, dtype=np.float64)])
    sums = cs[5:] - cs[:-5]
    first_end = max(k0, 4)
    sums = sums[first_end - 4:]
    out["Rx5day"] = sums.max(axis=0).astype(np.float32)
    if state is not None:
        state.pr_tail = pr_mm[-4:].copy()

    out["CDD"] = longest_run(pr_mm < c(1.0, pr_mm))
    wet = pr_mm >= c(1.0, pr_mm)
    out["CWD"] = longest_run(wet)
    out["R95p"] = np.where(pr_mm > thr.pr95[d], pr_mm, 0.0).sum(axis=0).astype(np.float32)
    nwet = wet.sum(axis=0)
    wsum = np.where(wet, pr_mm, 0.0).sum(axis=0)
    out["SDII"] = np.where(nwet == 0, 0.0, wsum / np.maximum(nwet, 1)).astype(np.float32)
    out["R10mm"] = (pr_mm >= c(10.0, pr_mm)).sum(axis=0).astype(np.float32)
    return out


def compute_thresholds(tasmax_base: np.ndarray, tasmin_base: np.ndarray, pr_base_mm: np.ndarray,
                       doy0_base: np.ndarray) -> Thresholds:
    return Thresholds(
        tx90=percentile_doy(tasmax_base, doy0_base, 90.0).astype(np.float32),
        tn10=percentile_doy(tasmin_base, doy0_base, 10.0).astype(np.float32),
        pr95=percentile_doy(pr_base_mm, doy0_base, 95.0).astype(np.float32),
    )
