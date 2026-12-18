"""Fast synthetic-store verification suite for the ClimX reproducibility package."""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPRO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = REPRO_ROOT.parent

if str(REPRO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPRO_ROOT))

from climx_emulator.cli import main as cli_main
from climx_emulator.data import INDEX_VARS
from climx_emulator.forcing import AER_NAMES, GHG_NAMES, ScenarioForcing
from climx_emulator.indices import CLIMX_INDEX_COLUMNS, UQ_QUANTILES
from climx_emulator.model import PRESETS, _noleap_times, infer_model, train_model


def _make_synthetic_store(store_dir: Path) -> Path:
    """Create a tiny 1-band synthetic Store (`2x2`, 6 hist + 4x3 SSP years) in milliseconds."""
    store_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    nlat, nlon, band_rows, n_bands = 2, 2, 2, 1
    C = nlat * nlon
    lat = np.array([-30.0, 30.0], dtype=float)
    lon = np.array([60.0, 180.0], dtype=float)
    cw = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
    cw = (cw / cw.sum()).ravel()

    hist_years = np.arange(1985, 1991)
    ssp_years = np.arange(2015, 2019)
    runs_spec = [
        ("historical", hist_years, 0.0, 0.0),
        ("ssp126", ssp_years, 0.6, 0.15),
        ("ssp370", ssp_years, 0.9, 0.35),
        ("ssp585", ssp_years, 1.2, 0.55),
    ]
    doy_1yr = np.arange(365, dtype=np.int16)
    seasonal = (8.0 * np.sin(2 * np.pi * doy_1yr / 365.0))[:, None]

    meta = {
        "nlat": nlat, "nlon": nlon, "lat": lat.tolist(), "lon": lon.tolist(),
        "band_rows": band_rows, "n_bands": n_bands, "runs": {},
        "variables": list(INDEX_VARS), "variant": "synthetic",
        "test_runs": ["ssp245"], "test_time_from": "ssp126",
    }
    forc: dict[str, ScenarioForcing] = {}

    for run, yrs, base_warm, slope in runs_spec:
        nY = len(yrs)
        T = nY * 365
        years_daily = np.repeat(yrs, 365)
        doy0_daily = np.tile(doy_1yr, nY)
        np.savez(store_dir / f"{run}__time.npz", years=years_daily, doy0=doy0_daily)
        meta["runs"][run] = {"T": T, "first_year": int(yrs[0]), "last_year": int(yrs[-1])}

        trend = np.repeat(base_warm + slope * np.arange(nY), 365)[:, None]
        tas = (283.0 + seasonal.repeat(nY, axis=0) * 0.0)  # placeholder replaced below
        tas = (283.0 + np.tile(seasonal, (nY, 1)) + trend + rng.normal(0.0, 2.5, (T, C))).astype(np.float32)
        dtr_hi = rng.uniform(1.5, 5.0, (T, C)).astype(np.float32)
        dtr_lo = rng.uniform(1.5, 5.0, (T, C)).astype(np.float32)
        tasmax = (tas + dtr_hi).astype(np.float32)
        tasmin = (tas - dtr_lo).astype(np.float32)
        wet = rng.random((T, C)) > 0.6
        pr = np.where(wet, rng.exponential(4.0, (T, C)), 0.0).astype(np.float32)

        for v, arr in (("tas", tas), ("tasmax", tasmax), ("tasmin", tasmin), ("pr", pr)):
            mm = np.memmap(store_dir / f"{run}__{v}.dat", dtype=np.float32, mode="w+",
                           shape=(n_bands, T, band_rows * nlon))
            mm[0] = arr
            mm.flush()
            del mm

        gmt = np.array([float((tas[i * 365:(i + 1) * 365] @ cw).mean()) for i in range(nY)], dtype=np.float64)
        np.save(store_dir / f"{run}__gmt.npy", gmt)

        t_frac = (yrs - 1985.0) / 35.0
        scale = 1.0 + 0.1 * base_warm
        ghg = {
            "CO2_LBC": 345.0 + 60.0 * t_frac * scale,
            "CH4_LBC": 1650.0 + 250.0 * t_frac * scale,
            "N2O_LBC": 305.0 + 25.0 * t_frac * scale,
            "CFC11eq_LBC": 0.4 + 0.2 * t_frac,
            "CF2CL2_LBC": 0.4 + 0.15 * t_frac,
        }
        aer = {
            k: np.clip(1e-11 * (1.2 - 0.3 * t_frac[:, None] + 0.05 * (idx + 1) * rng.random((nY, C))), 1e-13, None)
            for idx, k in enumerate(AER_NAMES)
        }
        forc[run] = ScenarioForcing(name=run, years=yrs, ghg=ghg, aer=aer)

    t_frac = (ssp_years - 1985.0) / 35.0
    forc["ssp245"] = ScenarioForcing(
        name="ssp245",
        years=ssp_years,
        ghg={
            "CO2_LBC": 345.0 + 60.0 * t_frac * 1.08,
            "CH4_LBC": 1650.0 + 250.0 * t_frac * 1.08,
            "N2O_LBC": 305.0 + 25.0 * t_frac * 1.08,
            "CFC11eq_LBC": 0.4 + 0.2 * t_frac,
            "CF2CL2_LBC": 0.4 + 0.15 * t_frac,
        },
        aer={k: np.full((len(ssp_years), C), 8e-12 * (idx + 1)) for idx, k in enumerate(AER_NAMES)},
    )
    with open(store_dir / "forcings.pkl", "wb") as f:
        pickle.dump(forc, f)
    (store_dir / "meta.json").write_text(json.dumps(meta))
    assert set(GHG_NAMES) == set(forc["ssp245"].ghg)
    return store_dir


@pytest.fixture(scope="module")
def synth_store(tmp_path_factory) -> Path:
    return _make_synthetic_store(tmp_path_factory.mktemp("synth_store"))


def _run_sota_submit(store_dir: Path, out_main: Path, out_uq: Path | None, args: list[str]) -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    runner = """
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from climx_climate_emulator import sota_run
from climx_climate_emulator.official.kaggle_submission import CLIMX_INDEX_COLUMNS
from climx_climate_emulator.sota.data import Store
from climx_climate_emulator.sota.pipeline import emulate

store_dir, out_main, out_uq = sys.argv[1], sys.argv[2], sys.argv[3]
flags = sys.argv[4:]
def _flag(name, default=None, cast=str):
    if name in flags:
        return cast(flags[flags.index(name) + 1])
    return default

a = SimpleNamespace(
    store=store_dir,
    out=out_main,
    uq_out=None if out_uq == "NONE" else out_uq,
    uq_method=_flag("--uq-method", "linear"),
    members=_flag("--members", 32, int),
    n_aer_pcs=_flag("--n-aer-pcs", 2, int),
    ridge_ghg=_flag("--ridge-ghg", 1.0, float),
    ridge_ghg_temp=_flag("--ridge-ghg-temp", None, float),
    ridge_pr=None,
    ridge_aer=_flag("--ridge-aer", 30.0, float),
    smooth_b_temp=0.0,
    smooth_b_pr=0.0,
    template_sigma=_flag("--template-sigma", 0.5, float),
    seed=_flag("--seed", 0, int),
    workers=1,
    gmt_aer_pcs=None,
    tau_fast=_flag("--tau-fast", None, float),
    tau_slow=_flag("--tau-slow", None, float),
    quad_ghg=False,
    jackknife=False,
    template_replace=False,
    template_smooth="--template-smooth" in flags,
    template_gumbel=False,
    template_nearest=False,
    design_gmt_aer_pcs=None,
    orth_gmt_aer_pcs=None,
    local_aer=False,
    knot_blend=None,
    fit_gmt_width=_flag("--fit-gmt-width", None, float),
    local_gmt_width=None,
    anchor_hist=None,
    preserve_extremes="--preserve-extremes" in flags,
    clip_tas_only=False,
    ts_share=None,
    branch_share=None,
    branch_weights=_flag("--branch-weights", None),
    forced_jitter=None,
    neural_knots=None,
    aer_log1p=False,
    temp_sharp=_flag("--temp-sharp", None, int),
    temp_hw=_flag("--temp-hw", None, int),
    etminan_ghg=False,
    pr_one_box=False,
    nhsh_so2=False,
    shared_so2=False,
    land_log10_aer=False,
    knot_avg_pcs=None,
    regional_log_aer=False,
    seed_ensemble=1,
    pool_cv=0.0,
    pool_ll=False,
    pool_nw=None,
    pool_nw_pr=None,
)
store, cfg = Store(a.store), sota_run.config(a)
target = store.meta["test_runs"][0]
sota_run.apply_hooks(a, store, cfg, store.runs, target)
uq_dir = Path(a.uq_out).with_suffix(".uq_cache") if a.uq_out else None
n_years = len(np.unique(store.time(store.meta["test_time_from"])[0]))
if uq_dir is not None:
    sota_run.enable_uq(uq_dir, cfg.members, n_years, method=a.uq_method)
res = emulate(store, store.runs, target, cfg, log=lambda *_: None)
nY, N = res["pred"][CLIMX_INDEX_COLUMNS[0]].shape
df = pd.DataFrame({"row_id": np.arange(nY * N, dtype=np.int64)})
for k in CLIMX_INDEX_COLUMNS:
    df[k] = res["pred"][k].reshape(-1).astype(np.float64)
df.to_parquet(a.out, index=False)
if uq_dir is not None:
    sota_run.write_uq_submission(uq_dir, store, nY, Path(a.uq_out))
"""
    cmd = [sys.executable, "-c", runner, str(store_dir), str(out_main),
           str(out_uq) if out_uq is not None else "NONE", *args]
    res = subprocess.run(cmd, check=False, cwd=str(REPO_ROOT), env=env, text=True, capture_output=True)
    assert res.returncode == 0, f"sota_run failed:\n{res.stdout}\n{res.stderr}"


def test_uq_preset_matches_sota_run_exactly(synth_store: Path, tmp_path: Path):
    pytest.importorskip("climx_climate_emulator.sota_run")
    sota_main = tmp_path / "sota_uq_main.parquet"
    sota_uq = tmp_path / "sota_uq.parquet"
    _run_sota_submit(
        synth_store,
        sota_main,
        sota_uq,
        [
            "--members", "4",
            "--n-aer-pcs", "0",
            "--tau-fast", "6",
            "--tau-slow", "20",
            "--fit-gmt-width", "1.0",
            "--temp-sharp", "36",
            "--temp-hw", "12",
            "--ridge-ghg-temp", "10",
            "--template-smooth",
            "--template-sigma", "0.35",
            "--branch-weights", "0.25,0,0",
            "--uq-method", "weibull",
            "--seed", "0",
        ],
    )

    weights_dir = tmp_path / "weights_uq"
    repro_main = tmp_path / "repro_uq_main.parquet"
    repro_uq = tmp_path / "repro_uq.parquet"
    cfg = replace(PRESETS["uq"], members=4, seed=0)
    train_model(synth_store, weights_dir, cfg, workers=1, log=lambda *_: None)
    infer_model(synth_store, weights_dir, out_main=repro_main, out_uq=repro_uq, workers=1, log=lambda *_: None)

    df_sm = pd.read_parquet(sota_main)
    df_rm = pd.read_parquet(repro_main)
    assert list(df_rm.columns) == ["row_id", *CLIMX_INDEX_COLUMNS]
    assert list(df_rm.columns) == list(df_sm.columns)
    assert df_rm.shape == df_sm.shape
    np.testing.assert_allclose(df_rm.to_numpy(), df_sm.to_numpy(), atol=1e-6, rtol=0.0)

    df_su = pd.read_parquet(sota_uq)
    df_ru = pd.read_parquet(repro_uq)
    expected_uq_cols = ["row_id"] + [f"{k}_{q}" for k in CLIMX_INDEX_COLUMNS for q in UQ_QUANTILES]
    assert list(df_ru.columns) == expected_uq_cols
    assert list(df_ru.columns) == list(df_su.columns)
    assert df_ru.shape == df_su.shape
    np.testing.assert_allclose(df_ru.to_numpy(), df_su.to_numpy(), atol=1e-6, rtol=0.0)


def test_main_preset_matches_sota_run_exactly(synth_store: Path, tmp_path: Path):
    pytest.importorskip("climx_climate_emulator.sota_run")
    sota_main = tmp_path / "sota_main.parquet"
    _run_sota_submit(
        synth_store,
        sota_main,
        None,
        [
            "--members", "4",
            "--n-aer-pcs", "0",
            "--tau-fast", "6",
            "--tau-slow", "20",
            "--fit-gmt-width", "1.0",
            "--temp-sharp", "36",
            "--temp-hw", "10",
            "--ridge-ghg-temp", "10",
            "--template-smooth",
            "--template-sigma", "0.5",
            "--branch-weights", "0.50,0,0",
            "--preserve-extremes",
            "--seed", "0",
        ],
    )

    weights_dir = tmp_path / "weights_main"
    repro_main = tmp_path / "repro_main.parquet"
    cfg = replace(PRESETS["main"], members=4, seed=0)
    train_model(synth_store, weights_dir, cfg, workers=1, log=lambda *_: None)
    infer_model(synth_store, weights_dir, out_main=repro_main, workers=1, log=lambda *_: None)

    df_sm = pd.read_parquet(sota_main)
    df_rm = pd.read_parquet(repro_main)
    assert list(df_rm.columns) == list(df_sm.columns)
    assert df_rm.shape == df_sm.shape
    np.testing.assert_allclose(df_rm.to_numpy(), df_sm.to_numpy(), atol=1e-6, rtol=0.0)


def test_seed_determinism(synth_store: Path, tmp_path: Path):
    outputs = {}
    for label, seed in (("a", 0), ("b", 0), ("c", 1)):
        wdir = tmp_path / f"w_{label}"
        out_uq = tmp_path / f"uq_{label}.parquet"
        train_model(synth_store, wdir, replace(PRESETS["uq"], members=4, seed=seed), workers=1, log=lambda *_: None)
        infer_model(synth_store, wdir, out_uq=out_uq, workers=1, log=lambda *_: None)
        outputs[label] = pd.read_parquet(out_uq)

    np.testing.assert_array_equal(outputs["a"].to_numpy(), outputs["b"].to_numpy())
    assert not np.array_equal(outputs["a"].to_numpy(), outputs["c"].to_numpy())


def test_saved_daily_netcdf_is_scorable_by_official_xclim(synth_store: Path, tmp_path: Path):
    pytest.importorskip("climx_climate_emulator.indices")
    from climx_climate_emulator.indices import compute_indices
    from climx_climate_emulator.sota.data import Store

    wdir = tmp_path / "w_daily"
    daily_dir = tmp_path / "daily"
    out_uq = tmp_path / "uq.parquet"
    train_model(synth_store, wdir, replace(PRESETS["uq"], members=4, seed=0), workers=1, log=lambda *_: None)
    infer_model(synth_store, wdir, out_uq=out_uq, save_daily_dir=daily_dir, save_daily_members="0",
                workers=1, log=lambda *_: None)

    nc_path = daily_dir / "member_000_ssp245.nc"
    assert nc_path.exists()
    assert not (daily_dir / ".tmp_bands").exists()

    ds = xr.open_dataset(nc_path)
    assert list(ds.dims) == ["time", "lat", "lon"]
    assert ds.sizes["time"] == 4 * 365
    assert isinstance(ds["time"].values[0], cftime.DatetimeNoLeap)
    assert (ds["time"].values[0].year, ds["time"].values[0].month, ds["time"].values[0].day) == (2015, 1, 1)
    assert (ds["time"].values[-1].year, ds["time"].values[-1].month, ds["time"].values[-1].day) == (2018, 12, 31)

    for v, unit in (("tas", "K"), ("tasmax", "K"), ("tasmin", "K"), ("pr", "kg m-2 s-1")):
        assert v in ds.data_vars
        assert ds[v].attrs["units"] == unit
        assert np.isfinite(ds[v].values).all()

    assert (ds["tasmin"].values <= ds["tas"].values + 1e-5).all()
    assert (ds["tas"].values <= ds["tasmax"].values + 1e-5).all()
    assert (ds["pr"].values >= 0.0).all()

    st = Store(synth_store)
    hy, hd = st.time("historical")
    h_vars = {v: st.band("historical", v, 0).reshape(len(hy), st.nlat, st.nlon) for v in INDEX_VARS}
    h_vars["pr"] = (h_vars["pr"] / np.float32(86400.0)).astype(np.float32)
    hist = xr.Dataset(
        data_vars={
            "tas": (("time", "lat", "lon"), h_vars["tas"], {"units": "K"}),
            "tasmax": (("time", "lat", "lon"), h_vars["tasmax"], {"units": "K"}),
            "tasmin": (("time", "lat", "lon"), h_vars["tasmin"], {"units": "K"}),
            "pr": (("time", "lat", "lon"), h_vars["pr"], {"units": "kg m-2 s-1"}),
        },
        coords={"time": ("time", _noleap_times(hy, hd)), "lat": st.lat, "lon": st.lon},
    )

    ind = compute_indices(ds.sel(time=slice("2015", "2017")), hist)
    assert list(ind.data_vars) == list(CLIMX_INDEX_COLUMNS)
    for k in CLIMX_INDEX_COLUMNS:
        assert ind[k].dims == ("year", "lat", "lon")
        assert list(ind[k].year.values) == [2015, 2016, 2017]
        assert np.isfinite(ind[k].values).all()
    ds.close()


def test_cli_verify_passes_and_catches_mismatch(synth_store: Path, tmp_path: Path):
    wdir = tmp_path / "w_cli"
    p_ref = tmp_path / "ref.parquet"
    p_bad = tmp_path / "bad.parquet"
    train_model(synth_store, wdir, replace(PRESETS["uq"], members=4, seed=0), workers=1, log=lambda *_: None)
    infer_model(synth_store, wdir, out_uq=p_ref, workers=1, log=lambda *_: None)

    cli_main(["verify", "--pred", str(p_ref), "--ref", str(p_ref)])

    df = pd.read_parquet(p_ref)
    df["TXx_0.5"] = df["TXx_0.5"] + 0.01
    df.to_parquet(p_bad, index=False)
    with pytest.raises(SystemExit):
        cli_main(["verify", "--pred", str(p_bad), "--ref", str(p_ref), "--atol", "1e-5"])
