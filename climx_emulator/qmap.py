"""Distributional pattern scaling and quantile-knot PIT weather resampling."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_DOY = 365

PROBS = np.array([
    0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.965, 0.98,
    0.99,
])

TEMP_LIKE = {"tas", "tasmax", "tasmin", "psl", "huss", "sfcWind"}
POSITIVE = {"huss", "sfcWind"}
PR_ZERO_MM = 1e-3
TAIL_J = 4
S_CLIP = 30.0


def window_spec(n_win: int = 12, half_width: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Return `(win, blend)` for `n_win` seasonal windows of width `2*half_width+1`."""
    centres = np.round((np.arange(n_win) + 0.5) * N_DOY / n_win - 0.5).astype(int)
    offs = np.arange(-half_width, half_width + 1)
    win = (centres[:, None] + offs[None, :]) % N_DOY

    mu = (np.arange(N_DOY) + 0.5) * n_win / N_DOY - 0.5
    m0 = np.floor(mu).astype(int)
    w = (mu - m0).astype(np.float32)
    blend = np.zeros((N_DOY, n_win), np.float32)
    blend[np.arange(N_DOY), m0 % n_win] += 1 - w
    blend[np.arange(N_DOY), (m0 + 1) % n_win] += w
    return win, blend


WIN, BLEND = window_spec(12, 30)


def to_365(arr: np.ndarray, doy0: np.ndarray) -> np.ndarray:
    """Place one year's `(n_days, C)` values on a 365-day grid."""
    out = np.empty((N_DOY,) + arr.shape[1:], dtype=arr.dtype)
    ok = doy0 < N_DOY
    have = np.zeros(N_DOY, bool)
    out[doy0[ok]] = arr[ok]
    have[doy0[ok]] = True
    if not have.all():
        idx = np.where(have)[0]
        for d in np.where(~have)[0]:
            out[d] = out[idx[np.argmin(np.abs(idx - d))]]
    return out


def from_365(arr365: np.ndarray, doy0: np.ndarray) -> np.ndarray:
    return arr365[np.minimum(doy0, N_DOY - 1)]


def harmonic_basis(n_harm: int = 3) -> np.ndarray:
    d = np.arange(N_DOY)
    cols = [np.ones(N_DOY)]
    for k in range(1, n_harm + 1):
        cols += [np.cos(2 * np.pi * k * d / N_DOY), np.sin(2 * np.pi * k * d / N_DOY)]
    return np.stack(cols, axis=1)


@dataclass
class VarTransform:
    var: str
    clim: np.ndarray | None = None

    def fit_clim(self, years365: list[np.ndarray], n_harm: int = 3):
        if self.var not in TEMP_LIKE:
            return self
        mean_doy = np.mean(np.stack(years365), axis=0)
        Bh = harmonic_basis(n_harm)
        coef, *_ = np.linalg.lstsq(Bh, mean_doy, rcond=None)
        self.clim = (Bh @ coef).astype(np.float32)
        return self

    def fwd(self, x365: np.ndarray) -> np.ndarray:
        if self.var == "pr":
            x = np.where(x365 < PR_ZERO_MM, 0.0, x365)
            return np.cbrt(x).astype(np.float32)
        return (x365 - self.clim).astype(np.float32)

    def inv(self, z365: np.ndarray) -> np.ndarray:
        if self.var == "pr":
            z = np.maximum(z365, 0.0)
            x = z * z * z
            return np.where(x < PR_ZERO_MM, 0.0, x).astype(np.float32)
        x = z365 + self.clim
        if self.var in POSITIVE:
            x = np.maximum(x, 0.0)
        return x.astype(np.float32)


def year_window_quantiles(z365: np.ndarray, win: np.ndarray = WIN,
                          probs: np.ndarray = PROBS) -> np.ndarray:
    """`(365, C) -> (n_win, K, C)` empirical quantiles in each seasonal window."""
    S = np.sort(z365[win], axis=1)
    n_w = S.shape[1]
    pos = probs * (n_w - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n_w - 1)
    f = (pos - lo).astype(np.float32)[None, :, None]
    return S[:, lo] * (1 - f) + S[:, hi] * f


def empirical_tas_knots(z365: np.ndarray, probs: np.ndarray = PROBS) -> np.ndarray:
    """61-day 12-month empirical daily knots for `tas` under `preserve_extremes`."""
    emp = year_window_quantiles(z365, WIN, probs)
    tied = np.any(np.diff(emp, axis=1) <= 0, axis=1, keepdims=True)
    if tied.any():
        ramp = (np.arange(probs.size, dtype=np.float32) * 2e-6)[None, :, None]
        emp = np.where(tied, emp + ramp, emp)
    K_, C_ = emp.shape[1], emp.shape[2]
    return (BLEND @ emp.reshape(12, K_ * C_).astype(np.float32, copy=False)).reshape(N_DOY, K_, C_)


class QuantileModel:
    def __init__(self, n_cols: int, n_cells: int, n_win: int = 12,
                 blend: np.ndarray | None = None, probs: np.ndarray = PROBS):
        self.K = len(probs)
        self.C = n_cells
        self.P = n_cols
        self.n_win = n_win
        self.blend = BLEND if blend is None else blend
        self.XtX = np.zeros((n_cols, n_cols))
        self.XtY = np.zeros((n_cols, n_win * self.K * n_cells))
        self.n = 0
        self.B: np.ndarray | None = None

    @classmethod
    def from_fitted(cls, B: np.ndarray, blend: np.ndarray, probs: np.ndarray = PROBS) -> QuantileModel:
        P, n_win, K, C = B.shape
        obj = cls.__new__(cls)
        obj.K = K
        obj.C = C
        obj.P = P
        obj.n_win = n_win
        obj.blend = blend
        obj.XtX = None
        obj.XtY = None
        obj.n = 0
        obj.B = B.astype(np.float32, copy=False)
        return obj

    def add_year(self, x: np.ndarray, q: np.ndarray, weight: float = 1.0):
        if weight != 1.0:
            s = float(np.sqrt(weight))
            x = x * s
            q = q * s
        self.XtX += np.outer(x, x)
        self.XtY += np.outer(x, q.reshape(-1).astype(np.float64))
        self.n += 1

    def fit(self, ridge: np.ndarray):
        A = self.XtX + np.diag(ridge)
        self.B = np.linalg.solve(A, self.XtY).reshape(self.P, self.n_win, self.K, self.C).astype(np.float32)
        del self.XtY
        return self

    def knots(self, x: np.ndarray, is_pr: bool) -> np.ndarray:
        q = np.tensordot(x.astype(np.float32), self.B, axes=(0, 0))
        q = np.sort(q, axis=1)
        if is_pr:
            q = np.maximum(q, 0.0)
        q = q + (np.arange(self.K, dtype=np.float32) * 1e-6)[None, :, None]
        return q

    def daily_knots(self, qm: np.ndarray) -> np.ndarray:
        out = self.blend @ qm.reshape(self.n_win, self.K * self.C).astype(np.float32, copy=False)
        return out.reshape(N_DOY, self.K, self.C)


def _tail_scales(kd: np.ndarray):
    K = kd.shape[1]
    d_lo = (kd[:, TAIL_J] - kd[:, 0]) / TAIL_J
    d_hi = (kd[:, K - 1] - kd[:, K - 1 - TAIL_J]) / TAIL_J
    return d_lo, d_hi


def _gather(kd: np.ndarray, i: np.ndarray):
    n, K, C = kd.shape
    flat = kd.reshape(-1)
    fi = (np.arange(n, dtype=np.int64)[:, None] * K + i) * C + np.arange(C, dtype=np.int64)[None, :]
    return flat[fi], flat[fi + C]


def to_coord(z365: np.ndarray, kd: np.ndarray) -> np.ndarray:
    K = kd.shape[1]
    idx = (kd <= z365[:, None, :]).sum(axis=1) - 1
    idx = np.clip(idx, 0, K - 2)
    lo, hi = _gather(kd, idx)
    s = idx + (z365 - lo) / (hi - lo)
    d_lo, d_hi = _tail_scales(kd)
    q0, qK = kd[:, 0], kd[:, K - 1]
    s = np.where(z365 > qK, (K - 1) + (z365 - qK) / d_hi, s)
    s = np.where(z365 < q0, (z365 - q0) / d_lo, s)
    return np.clip(s, -S_CLIP, K - 1 + S_CLIP).astype(np.float32)


def from_coord(s: np.ndarray, kd: np.ndarray) -> np.ndarray:
    K = kd.shape[1]
    i = np.clip(np.floor(s).astype(np.int64), 0, K - 2)
    lo, hi = _gather(kd, i)
    z = lo + (s - i) * (hi - lo)
    d_lo, d_hi = _tail_scales(kd)
    z = np.where(s > K - 1, kd[:, K - 1] + (s - (K - 1)) * d_hi, z)
    z = np.where(s < 0, kd[:, 0] + s * d_lo, z)
    return z


def dry_coords(z365: np.ndarray, kd: np.ndarray) -> np.ndarray:
    n, C = z365.shape
    dry = z365 <= 0
    s0 = (kd <= 1e-4).sum(axis=1).astype(np.float32)
    big = np.int32(10_000)
    dist_f = np.empty((n, C), np.int32)
    run = np.full(C, big, np.int32)
    for t in range(n):
        run = np.where(dry[t], np.minimum(run + 1, big), 0)
        dist_f[t] = run
    dist_b = np.empty((n, C), np.int32)
    run = np.full(C, big, np.int32)
    for t in range(n - 1, -1, -1):
        run = np.where(dry[t], np.minimum(run + 1, big), 0)
        dist_b[t] = run
    depth = np.minimum(dist_f, dist_b).astype(np.float32)

    key = np.where(dry, -depth + 1e-3 * np.arange(n)[:, None] / n, np.inf)
    order = np.argsort(key, axis=0, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(n)[:, None].repeat(C, 1), axis=0)
    ndry = dry.sum(axis=0).clip(min=1)
    r = (ranks.astype(np.float32) + 0.5) / ndry[None, :]
    s = r * np.maximum(s0 - 1.0, 0.0)
    return np.where(s0 <= 0, -0.5, s).astype(np.float32)
