"""Clean training and inference pipeline for the ClimX UQ #1 & Main #27 emulators."""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import xarray as xr

from . import qmap
from .data import INDEX_VARS, Store
from .forcing import PredictorModel, concat_hist, pool_gmt
from .indices import (
    CLIMX_INDEX_COLUMNS,
    INDEX_NAMES,
    UQ_QUANTILES,
    Thresholds,
    YearState,
    compute_thresholds,
    year_indices,
)

_CUM_NOLEAP = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


@dataclass
class EmulatorConfig:
    members: int = 240
    n_aer_pcs: int = 0
    two_timescales: bool = True
    tau_fast: float = 6.0
    tau_slow: float = 20.0
    ridge_ghg: float = 1.0
    ridge_ghg_temp: float = 10.0
    ridge_aer: float = 30.0
    fit_gmt_width: float = 1.0
    temp_n_harm: int = 12
    temp_n_win: int = 36
    temp_hw: int = 12
    template_sigma: float = 0.35
    branch_weights: dict[int, float] = field(default_factory=lambda: {2015: 0.25})
    preserve_extremes: bool = False
    pool_min_year: int = 1850
    base_period: tuple[int, int] = (1961, 1990)
    seed: int = 0
    uq_method: str = "weibull"


PRESETS: dict[str, EmulatorConfig] = {
    "uq": EmulatorConfig(
        members=240,
        temp_hw=12,
        template_sigma=0.35,
        branch_weights={2015: 0.25},
        preserve_extremes=False,
    ),
    "main": EmulatorConfig(
        members=240,
        temp_hw=10,
        template_sigma=0.50,
        branch_weights={2015: 0.50},
        preserve_extremes=True,
    ),
}


def _years_split(years: np.ndarray) -> list[tuple[int, np.ndarray]]:
    return [(int(y), np.nonzero(years == y)[0]) for y in np.unique(years)]


def _build_scenarios(store: Store, names: list[str]):
    forc = store.forcings()
    hist = forc["historical"]
    return {n: hist if n == "historical" else concat_hist(hist, forc[n]) for n in names}


def _fit_predictors(store: Store, train_runs: list[str], n_aer_pcs: int, two_timescales: bool,
                    tau_fast_grid: tuple | None = None, tau_slow_grid: tuple | None = None) -> PredictorModel:
    scen = _build_scenarios(store, train_runs)
    gmt = []
    for r in train_runs:
        g = store.gmt(r)
        yrs = np.unique(store.time(r)[0])
        own = scen[r].own_years
        gmt.append(g[np.isin(yrs, own)])
    kw: dict = {"n_aer_pcs": n_aer_pcs, "two_timescales": two_timescales}
    if tau_fast_grid is not None:
        kw["tau_fast_grid"] = tau_fast_grid
    if tau_slow_grid is not None:
        kw["tau_slow_grid"] = tau_slow_grid
    pm = PredictorModel(**kw)
    pm.fit([scen[r] for r in train_runs], gmt, store.cell_weights())
    return pm


def _make_pool(store: Store, train_runs: list[str], min_year: int) -> list[tuple[str, int]]:
    pool = []
    for r in train_runs:
        yrs = np.unique(store.time(r)[0])
        for yi, y in enumerate(yrs):
            if y >= min_year and (store.time(r)[0] == y).sum() >= 360:
                pool.append((r, yi))
    return pool


def _assign_templates(store: Store, pool: list[tuple[str, int]], scen: dict, train_runs: list[str],
                      target: str, pm: PredictorModel, cfg: EmulatorConfig,
                      tgt_years: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    M = min(cfg.members, len(pool))
    g_run = {r: pm.predict_gmt(scen[r]) for r in train_runs}
    g_pool = np.array([g_run[r][yi] for r, yi in pool])
    g_tgt = pm.predict_gmt(scen[target])
    n_years = len(tgt_years)
    cols = []
    for i in range(n_years):
        w = np.exp(-0.5 * ((g_pool - g_tgt[i]) / cfg.template_sigma) ** 2) + 1e-12
        cols.append(rng.choice(len(pool), M, replace=False, p=w / w.sum()))
    out = np.stack(cols, axis=1)

    if cfg.branch_weights:
        run_years = {r: np.unique(store.time(r)[0]) for r in train_runs}
        by_set = set(cfg.branch_weights)
        pool_by_year: dict[int, list[int]] = {}
        for p, (r, yi) in enumerate(pool):
            if r == "historical":
                continue
            y = int(run_years[r][yi])
            if y in by_set:
                pool_by_year.setdefault(y, []).append(p)
        for i, y in enumerate(tgt_years):
            frac = cfg.branch_weights.get(int(y), 0.0)
            m_br = round(frac * M)
            cands = pool_by_year.get(int(y))
            if cands and m_br > 0:
                out[M - m_br:, i] = [cands[j % len(cands)] for j in range(m_br)]
    return out


def _train_band(args) -> tuple[int, float]:
    b, store_root, weights_root, cfg_d, train_runs, designs, ridge_base, w_fit = args
    cfg = EmulatorConfig(**cfg_d)
    store = Store(store_root)
    t0 = time.time()
    C = store.cells_in_band(b)
    vars_ = [v for v in INDEX_VARS if store.has("historical", v)]

    raw = {r: {v: store.band(r, v, b) for v in vars_} for r in train_runs}
    tinfo = {r: store.time(r) for r in train_runs}
    splits = {r: _years_split(tinfo[r][0]) for r in train_runs}

    yrs_h, doy_h = tinfo["historical"]
    sel = (yrs_h >= cfg.base_period[0]) & (yrs_h <= cfg.base_period[1])
    thr = compute_thresholds(
        raw["historical"]["tasmax"][sel],
        raw["historical"]["tasmin"][sel],
        raw["historical"]["pr"][sel],
        doy_h[sel],
    )

    win_t, blend_t = qmap.window_spec(cfg.temp_n_win, cfg.temp_hw)
    payload: dict[str, np.ndarray] = {
        "tx90": thr.tx90,
        "tn10": thr.tn10,
        "pr95": thr.pr95,
        "blend_temp": blend_t,
    }
    for v in vars_:
        is_temp = v in qmap.TEMP_LIKE
        n_win = cfg.temp_n_win if is_temp else 12
        win = win_t if is_temp else qmap.WIN
        blend = blend_t if is_temp else qmap.BLEND

        hist_years = [qmap.to_365(raw["historical"][v][idx], tinfo["historical"][1][idx])
                      for _, idx in splits["historical"]]
        tr = qmap.VarTransform(v).fit_clim(hist_years, n_harm=cfg.temp_n_harm)
        qm = qmap.QuantileModel(n_cols=len(ridge_base), n_cells=C, n_win=n_win, blend=blend)
        year_idx = 0
        for r in train_runs:
            X = designs[r]
            for i, (_, idx) in enumerate(splits[r]):
                z = tr.fwd(qmap.to_365(raw[r][v][idx], tinfo[r][1][idx]))
                qm.add_year(X[i], qmap.year_window_quantiles(z, win=win), weight=float(w_fit[year_idx]))
                year_idx += 1
        r_v = ridge_base.copy()
        if is_temp:
            r_v[1:1 + (2 if cfg.two_timescales else 1)] = cfg.ridge_ghg_temp
        qm.fit(r_v)
        payload[f"B_{v}"] = qm.B
        if tr.clim is not None:
            payload[f"clim_{v}"] = tr.clim

    np.savez(Path(weights_root) / f"band{b:03d}.npz", **payload)
    return b, time.time() - t0


def train_model(store_dir: str | Path, weights_dir: str | Path, cfg: EmulatorConfig,
                workers: int = 4, log=print) -> Path:
    """Fit global predictors, template assignment, and per-band quantile weights."""
    store = Store(store_dir)
    wdir = Path(weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    train_runs = store.runs
    target = store.meta["test_runs"][0]
    scen = _build_scenarios(store, train_runs + [target])

    # Fit 2-PC GMT model (unpinned timescales) solely for fit_gmt_width training weights
    pm_2pc = _fit_predictors(store, train_runs, n_aer_pcs=2, two_timescales=True)
    centre = float(pm_2pc.predict_gmt(scen[target]).mean())
    gp = pool_gmt({f"true_{r}": store.gmt(r) for r in train_runs}, train_runs, 21)
    g_pool_true = np.concatenate([gp[r] for r in train_runs])
    w_fit = np.exp(-0.5 * ((g_pool_true - centre) / cfg.fit_gmt_width) ** 2)
    log(f"fit_gmt_width={cfg.fit_gmt_width} K around {centre:.2f} K "
        f"(n_eff={w_fit.sum() ** 2 / (w_fit ** 2).sum():.0f}/{len(g_pool_true)})")

    # Fit main 0-PC two-timescale predictor model
    pm = _fit_predictors(
        store, train_runs, n_aer_pcs=cfg.n_aer_pcs, two_timescales=cfg.two_timescales,
        tau_fast_grid=(cfg.tau_fast,), tau_slow_grid=(cfg.tau_slow,),
    )
    designs = {r: pm.transform(scen[r]) for r in train_runs}
    tgt_X = pm.transform(scen[target])
    tsrc = store.meta["test_time_from"]
    tgt_years, tgt_doy0 = store.time(tsrc)
    uy = np.unique(tgt_years)
    pool = _make_pool(store, train_runs, cfg.pool_min_year)
    assign = _assign_templates(store, pool, scen, train_runs, target, pm, cfg, uy)
    log(f"train_runs={train_runs}, target={target}, pool={len(pool)}, members={assign.shape[0]}")

    g = pm.group_of_columns()
    ridge_base = np.where(g == 0, 0.0, np.where(g == 1, cfg.ridge_ghg, cfg.ridge_aer))

    cfg_d = asdict(cfg)
    jobs = [(b, str(store.root), str(wdir), cfg_d, train_runs, designs, ridge_base, w_fit)
            for b in range(store.n_bands)]
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as ex:
            for b, dt in ex.map(_train_band, jobs):
                log(f"  trained band {b + 1}/{store.n_bands} in {dt:.1f}s")
    else:
        for j in jobs:
            b, dt = _train_band(j)
            log(f"  trained band {b + 1}/{store.n_bands} in {dt:.1f}s")

    meta_state = {
        "config": cfg_d,
        "pm": pm,
        "train_runs": train_runs,
        "target": target,
        "designs": designs,
        "tgt_X": tgt_X,
        "tgt_years": tgt_years,
        "tgt_doy0": tgt_doy0,
        "unique_years": uy,
        "pool": pool,
        "assign": assign,
        "n_bands": store.n_bands,
        "nlat": store.nlat,
        "nlon": store.nlon,
    }
    with open(wdir / "global.pkl", "wb") as f:
        pickle.dump(meta_state, f)
    (wdir / "config.json").write_text(json.dumps(cfg_d, indent=2, default=str))

    checksums = []
    for p in sorted(wdir.iterdir()):
        if p.name in ("SHA256SUMS",) or p.is_dir():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        checksums.append(f"{h}  {p.name}")
    (wdir / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    log(f"training complete in {time.time() - t0:.1f}s -> {wdir}")
    return wdir


def parse_member_spec(spec: str | None, n_members: int) -> list[int]:
    """Parse `'0'`, `'0,2'`, `'0-3'`, or `'all'` into sorted unique indices in `[0, n_members)`."""
    if spec is None or spec.strip() == "":
        return []
    s = spec.strip().lower()
    if s == "all":
        return list(range(n_members))
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi >= n_members or lo > hi:
                raise ValueError(f"member range {part!r} out of bounds [0, {n_members - 1}]")
            out.update(range(lo, hi + 1))
        else:
            idx = int(part)
            if idx < 0 or idx >= n_members:
                raise ValueError(f"member index {idx} out of bounds [0, {n_members - 1}]")
            out.add(idx)
    return sorted(out)


def _infer_band(args):
    (b, store_root, weights_root, cfg_d, train_runs, designs, tgt_X, tgt_years, tgt_doy0,
     pool, assign, want_uq, daily_tmp_dir, save_members) = args
    cfg = EmulatorConfig(**cfg_d)
    store = Store(store_root)
    t0 = time.time()
    vars_ = [v for v in INDEX_VARS if store.has("historical", v)]

    w = np.load(Path(weights_root) / f"band{b:03d}.npz")
    thr = Thresholds(tx90=w["tx90"], tn10=w["tn10"], pr95=w["pr95"])
    blend_t = w["blend_temp"]
    trans, models = {}, {}
    for v in vars_:
        clim = w.get(f"clim_{v}")
        trans[v] = qmap.VarTransform(v, clim=clim)
        blend = blend_t if v in qmap.TEMP_LIKE else qmap.BLEND
        models[v] = qmap.QuantileModel.from_fitted(w[f"B_{v}"], blend=blend)

    raw = {r: {v: store.band(r, v, b) for v in vars_} for r in train_runs}
    tinfo = {r: store.time(r) for r in train_runs}
    splits = {r: _years_split(tinfo[r][0]) for r in train_runs}
    C = store.cells_in_band(b)

    pool_s = {v: np.empty((len(pool), qmap.N_DOY, C), np.float16) for v in vars_}
    for p, (r, yi) in enumerate(pool):
        _, idx = splits[r][yi]
        x = designs[r][yi]
        for v in vars_:
            z = trans[v].fwd(qmap.to_365(raw[r][v][idx], tinfo[r][1][idx]))
            kd = models[v].daily_knots(models[v].knots(x, v == "pr"))
            if cfg.preserve_extremes and v == "tas":
                s = qmap.to_coord(z, qmap.empirical_tas_knots(z))
            else:
                s = qmap.to_coord(z, kd)
            if v == "pr":
                s = np.where(z <= 0, qmap.dry_coords(z, kd), s)
            pool_s[v][p] = s
    del raw

    M = assign.shape[0]
    tsplit = _years_split(tgt_years)
    nY = len(tsplit)
    acc = {k: np.zeros((nY, C), np.float64) for k in INDEX_NAMES}
    uq_out = {k: np.empty((len(UQ_QUANTILES), nY, C), np.float32) for k in CLIMX_INDEX_COLUMNS} if want_uq else None
    uq_buf = {k: np.empty((M, C), np.float32) for k in CLIMX_INDEX_COLUMNS} if want_uq else None
    daily_buf = ({m: {v: np.empty((len(tgt_years), C), np.float32) for v in vars_} for m in save_members}
                 if save_members else None)
    states = [YearState() for _ in range(M)]

    for i, (_, idx) in enumerate(tsplit):
        doy = tgt_doy0[idx]
        kds = {v: models[v].daily_knots(models[v].knots(tgt_X[i], v == "pr")) for v in vars_}
        for j in range(M):
            t = assign[j, i]
            day = {}
            for v in vars_:
                z = qmap.from_coord(pool_s[v][t].astype(np.float32), kds[v])
                day[v] = qmap.from_365(trans[v].inv(z), doy)
            if cfg.preserve_extremes:
                lo = np.minimum(day["tasmin"], day["tasmax"])
                hi = np.maximum(day["tasmin"], day["tasmax"])
                day["tasmin"], day["tasmax"] = lo, hi
                day["tas"] = np.clip(day["tas"], lo, hi)
            else:
                day["tasmax"] = np.maximum(day["tasmax"], day["tas"])
                day["tasmin"] = np.minimum(day["tasmin"], day["tas"])
            res = year_indices(day["tasmax"], day["tasmin"], day["tas"], day["pr"], doy, thr, states[j])
            for k in INDEX_NAMES:
                acc[k][i] += res[k]
            if uq_buf is not None:
                for k in CLIMX_INDEX_COLUMNS:
                    uq_buf[k][j] = res[k]
            if daily_buf is not None and j in daily_buf:
                for v in vars_:
                    daily_buf[j][v][idx] = day[v]
        if uq_out is not None:
            for k in CLIMX_INDEX_COLUMNS:
                uq_out[k][:, i, :] = np.quantile(uq_buf[k], UQ_QUANTILES, axis=0, method=cfg.uq_method)

    if daily_buf is not None:
        dtmp = Path(daily_tmp_dir)
        for m, vdict in daily_buf.items():
            np.savez(dtmp / f"m{m:03d}_b{b:03d}.npz", **vdict)

    pred = {k: (acc[k] / M).astype(np.float32) for k in INDEX_NAMES}
    return b, pred, uq_out, time.time() - t0


def _noleap_times(years: np.ndarray, doy0: np.ndarray) -> np.ndarray:
    times = []
    for y, d in zip(years, doy0):
        mo = int(np.searchsorted(_CUM_NOLEAP[1:], int(d), side="right")) + 1
        day = int(d) - int(_CUM_NOLEAP[mo - 1]) + 1
        times.append(cftime.DatetimeNoLeap(int(y), mo, day, 12, 0, 0))
    return np.array(times, dtype=object)


def _assemble_daily_netcdf(store: Store, tgt_years: np.ndarray, tgt_doy0: np.ndarray,
                           save_members: list[int], tmp_dir: Path, out_dir: Path, log=print) -> list[Path]:
    time_coord = _noleap_times(tgt_years, tgt_doy0)
    T = len(time_coord)
    nlat, nlon = store.nlat, store.nlon
    written: list[Path] = []
    for m in save_members:
        arrays = {v: np.empty((T, nlat * nlon), np.float32) for v in INDEX_VARS}
        for b in range(store.n_bands):
            c0 = b * store.band_cells
            c1 = c0 + store.cells_in_band(b)
            z = np.load(tmp_dir / f"m{m:03d}_b{b:03d}.npz")
            for v in INDEX_VARS:
                arrays[v][:, c0:c1] = z[v]
        # Convert precipitation mm/day -> kg m-2 s-1 to match official NorESM2-MM ClimX NetCDF schema
        arrays["pr"] = (arrays["pr"] / np.float32(86400.0)).astype(np.float32)
        ds = xr.Dataset(
            data_vars={
                "tas": (("time", "lat", "lon"), arrays["tas"].reshape(T, nlat, nlon), {"units": "K"}),
                "tasmax": (("time", "lat", "lon"), arrays["tasmax"].reshape(T, nlat, nlon), {"units": "K"}),
                "tasmin": (("time", "lat", "lon"), arrays["tasmin"].reshape(T, nlat, nlon), {"units": "K"}),
                "pr": (("time", "lat", "lon"), arrays["pr"].reshape(T, nlat, nlon), {"units": "kg m-2 s-1"}),
            },
            coords={
                "time": ("time", time_coord),
                "lat": ("lat", store.lat, {"units": "degrees_north"}),
                "lon": ("lon", store.lon, {"units": "degrees_east"}),
            },
            attrs={"source": "climx-repro", "member_index": int(m)},
        )
        out_nc = out_dir / f"member_{m:03d}_ssp245.nc"
        enc = {v: {"zlib": True, "complevel": 4} for v in INDEX_VARS}
        ds.to_netcdf(out_nc, encoding=enc)
        written.append(out_nc)
        log(f"wrote daily NetCDF {out_nc} ({out_nc.stat().st_size / 1e6:.1f} MB)")
    return written


def infer_model(store_dir: str | Path, weights_dir: str | Path, out_main: str | Path | None = None,
                out_uq: str | Path | None = None, save_daily_dir: str | Path | None = None,
                save_daily_members: str | None = None, workers: int = 4, log=print) -> dict:
    """Run inference from pre-fitted weights in `weights_dir` to submission Parquets and/or daily NetCDFs."""
    if out_main is None and out_uq is None and save_daily_dir is None:
        raise ValueError("specify at least one of out_main, out_uq, or save_daily_dir")

    store = Store(store_dir)
    wdir = Path(weights_dir)
    with open(wdir / "global.pkl", "rb") as f:
        gs = pickle.load(f)

    assign = gs["assign"]
    M = int(assign.shape[0])
    save_members = parse_member_spec(save_daily_members or ("0" if save_daily_dir else None), M) if save_daily_dir else []
    tmp_daily = Path(save_daily_dir) / ".tmp_bands" if save_members else None
    if tmp_daily is not None:
        tmp_daily.mkdir(parents=True, exist_ok=True)

    nY = len(gs["unique_years"])
    N = store.n_cells
    want_main = out_main is not None
    want_uq = out_uq is not None
    pred_full = {k: np.empty((nY, N), np.float32) for k in INDEX_NAMES} if want_main else None
    uq_full = {k: np.empty((len(UQ_QUANTILES), nY, N), np.float32) for k in CLIMX_INDEX_COLUMNS} if want_uq else None

    jobs = [
        (b, str(store.root), str(wdir), gs["config"], gs["train_runs"], gs["designs"],
         gs["tgt_X"], gs["tgt_years"], gs["tgt_doy0"], gs["pool"], assign, want_uq,
         str(tmp_daily) if tmp_daily else None, save_members)
        for b in range(store.n_bands)
    ]

    t0 = time.time()
    n_done = 0

    def _collect(res):
        nonlocal n_done
        b, pred, uq_b, dt = res
        n_done += 1
        c0 = b * store.band_cells
        c1 = c0 + store.cells_in_band(b)
        if pred_full is not None:
            for k in INDEX_NAMES:
                pred_full[k][:, c0:c1] = pred[k]
        if uq_full is not None and uq_b is not None:
            for k in CLIMX_INDEX_COLUMNS:
                uq_full[k][:, :, c0:c1] = uq_b[k]
        log(f"  inferred band {b + 1}/{store.n_bands} ({n_done}/{store.n_bands}) in {dt:.1f}s")

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(_infer_band, j) for j in jobs]
            for fu in as_completed(futs):
                _collect(fu.result())
    else:
        for j in jobs:
            _collect(_infer_band(j))

    result: dict = {"seconds": round(time.time() - t0, 2)}
    if out_main is not None:
        df_m = pd.DataFrame({"row_id": np.arange(nY * N, dtype=np.int64)})
        for k in CLIMX_INDEX_COLUMNS:
            v = pred_full[k].reshape(-1).astype(np.float64)
            assert np.isfinite(v).all(), f"{k} has non-finite values"
            df_m[k] = v
        out_m = Path(out_main)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        df_m.to_parquet(out_m, index=False)
        log(f"wrote Main submission {out_m}: {df_m.shape}")
        result["out_main"] = str(out_m)

    if out_uq is not None:
        cols = {"row_id": np.arange(nY * N, dtype=np.int64)}
        for k in CLIMX_INDEX_COLUMNS:
            for qi, q in enumerate(UQ_QUANTILES):
                v = uq_full[k][qi].reshape(-1)
                assert np.isfinite(v).all(), f"{k}_{q} has non-finite values"
                cols[f"{k}_{q}"] = v
        df_u = pd.DataFrame(cols)
        out_u = Path(out_uq)
        out_u.parent.mkdir(parents=True, exist_ok=True)
        if out_u.suffix == ".parquet":
            df_u.to_parquet(out_u, index=False)
        else:
            df_u.to_csv(out_u, index=False, float_format="%.4f")
        log(f"wrote UQ submission {out_u}: {df_u.shape}")
        result["out_uq"] = str(out_u)

    if tmp_daily is not None and save_members:
        daily_files = _assemble_daily_netcdf(
            store, gs["tgt_years"], gs["tgt_doy0"], save_members, tmp_daily, Path(save_daily_dir), log=log
        )
        shutil.rmtree(tmp_daily, ignore_errors=True)
        result["daily_files"] = [str(p) for p in daily_files]

    return result
