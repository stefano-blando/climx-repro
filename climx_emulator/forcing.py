"""Forcing -> two-box predictor model and smoothed historical+SSP GMT helpers."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GHG_NAMES = ["CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AER_NAMES = ["SO2", "SO4_PR", "BC_AX", "BC_N", "OM_NI"]


def _to_ppm_ppb(name: str, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.nanmedian(x)
    if name.startswith("CO2"):
        return x * 1e6 if m < 1e-2 else x
    if name.startswith(("CH4", "N2O")):
        if m < 1e-4:
            return x * 1e9
        if m < 10:
            return x * 1e3
        return x
    if m < 1e-6:
        return x * 1e9
    if m > 20:
        return x / 1e3
    return x


def ghg_erf(ghg: dict[str, np.ndarray], ref: dict[str, float] | None = None) -> tuple[np.ndarray, dict]:
    """Simplified ERF (W m-2) relative to `ref` (default: first value, i.e. 1850)."""
    conc = {k: _to_ppm_ppb(k, v) for k, v in ghg.items() if k in GHG_NAMES}
    if ref is None:
        ref = {k: float(v[0]) for k, v in conc.items()}
    F = np.zeros_like(next(iter(conc.values())))
    if "CO2_LBC" in conc:
        F += 5.35 * np.log(conc["CO2_LBC"] / ref["CO2_LBC"])
    if "CH4_LBC" in conc:
        F += 0.036 * (np.sqrt(conc["CH4_LBC"]) - np.sqrt(ref["CH4_LBC"]))
    if "N2O_LBC" in conc:
        F += 0.12 * (np.sqrt(conc["N2O_LBC"]) - np.sqrt(ref["N2O_LBC"]))
    if "CFC11eq_LBC" in conc:
        F += 0.26 * (conc["CFC11eq_LBC"] - ref["CFC11eq_LBC"])
    if "CF2CL2_LBC" in conc:
        F += 0.32 * (conc["CF2CL2_LBC"] - ref["CF2CL2_LBC"])
    return F, ref


def lowpass(x: np.ndarray, tau: float) -> np.ndarray:
    """First-order response y_t = a y_{t-1} + (1-a) x_t, a = exp(-1/tau); y_0 = x_0."""
    a = np.exp(-1.0 / tau)
    y = np.empty_like(x, dtype=np.float64)
    y[0] = x[0]
    for t in range(1, len(x)):
        y[t] = a * y[t - 1] + (1 - a) * x[t]
    return y


def running_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Centred running mean; near the ends the window shrinks symmetrically."""
    c = np.r_[0.0, np.cumsum(x)]
    i = np.arange(len(x))
    k = np.minimum(np.minimum(i, len(x) - 1 - i), w // 2)
    lo, hi = i - k, i + k + 1
    return (c[hi] - c[lo]) / (hi - lo)


def pool_gmt(g: dict[str, np.ndarray], runs: list[str] | tuple[str, ...], window: int) -> dict[str, np.ndarray]:
    """Smoothed true GMT per run; each SSP is smoothed on historical + SSP."""
    out = {}
    for r in runs:
        if r == "historical":
            out[r] = running_mean(g["true_historical"], window)
        else:
            n = len(g[f"true_{r}"])
            out[r] = running_mean(np.r_[g["true_historical"], g[f"true_{r}"]], window)[-n:]
    return out


@dataclass
class ScenarioForcing:
    name: str
    years: np.ndarray
    ghg: dict[str, np.ndarray]
    aer: dict[str, np.ndarray]
    own_years: np.ndarray | None = None

    def __post_init__(self):
        if self.own_years is None:
            self.own_years = self.years


def concat_hist(hist: ScenarioForcing, ssp: ScenarioForcing) -> ScenarioForcing:
    keep = hist.years < ssp.years[0]
    return ScenarioForcing(
        name=ssp.name,
        years=np.concatenate([hist.years[keep], ssp.years]),
        ghg={k: np.concatenate([hist.ghg[k][keep], ssp.ghg[k]]) for k in ssp.ghg},
        aer={k: np.concatenate([hist.aer[k][keep], ssp.aer[k]]) for k in ssp.aer},
        own_years=ssp.years,
    )


@dataclass
class PredictorModel:
    n_aer_pcs: int = 2
    tau_fast_grid: tuple = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
    tau_slow_grid: tuple = (20.0, 40.0, 70.0, 100.0, 150.0, 250.0, 400.0)
    two_timescales: bool = True
    tau_fast: float = 4.0
    tau_slow: float = 100.0
    erf_ref: dict = field(default_factory=dict)
    aer_mu: dict = field(default_factory=dict)
    aer_sd: dict = field(default_factory=dict)
    aer_loadings: np.ndarray | None = None
    aer_feat_mean: np.ndarray | None = None
    aer_weights: np.ndarray | None = None
    x_mean: np.ndarray | None = None
    x_std: np.ndarray | None = None
    gmt_coef: np.ndarray | None = None
    loso_gmt_mse: float = 0.0
    names: list = field(default_factory=list)

    def _aer_feature_matrix(self, sf: ScenarioForcing) -> np.ndarray:
        cols = []
        for k in AER_NAMES:
            if k not in sf.aer:
                continue
            x = np.log10(np.maximum(sf.aer[k], 0) + self.aer_mu[k])
            cols.append((x - self.aer_sd[k][0]) / self.aer_sd[k][1] * self.aer_weights[None, :])
        return np.concatenate(cols, axis=1)

    def _fit_aerosol_pca(self, scen: list[ScenarioForcing], cell_weights: np.ndarray):
        self.aer_weights = np.sqrt(cell_weights / cell_weights.sum())
        for k in AER_NAMES:
            if k not in scen[0].aer:
                continue
            allv = np.concatenate([s.aer[k][np.isin(s.years, s.own_years)] for s in scen])
            pos = allv[allv > 0]
            floor = float(np.percentile(pos, 5)) if pos.size else 1e-20
            self.aer_mu[k] = floor
            lx = np.log10(np.maximum(allv, 0) + floor)
            self.aer_sd[k] = (float(lx.mean()), float(lx.std() + 1e-12))
        F = np.concatenate([self._aer_feature_matrix(s)[np.isin(s.years, s.own_years)] for s in scen])
        self.aer_feat_mean = F.mean(axis=0)
        Fc = F - self.aer_feat_mean
        G = Fc @ Fc.T
        w, V = np.linalg.eigh(G)
        order = np.argsort(w)[::-1][: self.n_aer_pcs]
        U = V[:, order] / np.sqrt(np.maximum(w[order], 1e-12))
        self.aer_loadings = Fc.T @ U

    def _aer_pcs(self, sf: ScenarioForcing) -> np.ndarray:
        if self.n_aer_pcs == 0:
            return np.zeros((len(sf.years), 0))
        F = self._aer_feature_matrix(sf) - self.aer_feat_mean
        return F @ self.aer_loadings

    def _raw(self, sf: ScenarioForcing, tau_f: float, tau_s: float) -> np.ndarray:
        F, _ = ghg_erf(sf.ghg, self.erf_ref)
        cols = [lowpass(F, tau_f)]
        if self.two_timescales:
            cols.append(lowpass(F, tau_s))
        A = self._aer_pcs(sf)
        for k in range(A.shape[1]):
            cols.append(lowpass(A[:, k], tau_f))
        X = np.stack(cols, axis=1)
        return X[np.isin(sf.years, sf.own_years)]

    def fit(self, scen: list[ScenarioForcing], gmt: list[np.ndarray], cell_weights: np.ndarray):
        _, self.erf_ref = ghg_erf(scen[0].ghg)
        if self.n_aer_pcs:
            self._fit_aerosol_pca(scen, cell_weights)

        best = (np.inf, None)
        grid_s = self.tau_slow_grid if self.two_timescales else (1.0,)
        for tf in self.tau_fast_grid:
            for ts in grid_s:
                if self.two_timescales and ts <= tf * 3:
                    continue
                Xs = [np.column_stack([np.ones(len(g)), self._raw(s, tf, ts)]) for s, g in zip(scen, gmt)]
                err = 0.0
                for i in range(len(scen)):
                    if scen[i].name == "historical":
                        continue
                    Xtr = np.concatenate([x for j, x in enumerate(Xs) if j != i])
                    ytr = np.concatenate([g for j, g in enumerate(gmt) if j != i])
                    c, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
                    err += np.mean((Xs[i] @ c - gmt[i]) ** 2)
                if err < best[0]:
                    best = (err, (tf, ts))
        self.tau_fast, self.tau_slow = best[1]
        self.loso_gmt_mse = float(best[0])

        Xall = np.concatenate([self._raw(s, self.tau_fast, self.tau_slow) for s in scen])
        self.x_mean = Xall.mean(axis=0)
        self.x_std = Xall.std(axis=0) + 1e-12
        Xd = np.column_stack([np.ones(len(Xall)), (Xall - self.x_mean) / self.x_std])
        self.gmt_coef, *_ = np.linalg.lstsq(Xd, np.concatenate(gmt), rcond=None)
        self.names = (["ghg_fast"] + (["ghg_slow"] if self.two_timescales else [])
                      + [f"aer_pc{k + 1}" for k in range(self.n_aer_pcs)])
        return self

    def transform(self, sf: ScenarioForcing) -> np.ndarray:
        X = (self._raw(sf, self.tau_fast, self.tau_slow) - self.x_mean) / self.x_std
        return np.column_stack([np.ones(len(X)), X])

    def predict_gmt(self, sf: ScenarioForcing) -> np.ndarray:
        return self.transform(sf) @ self.gmt_coef

    def group_of_columns(self) -> np.ndarray:
        g = [0, 1] + ([1] if self.two_timescales else []) + [2] * self.n_aer_pcs
        return np.array(g)
