# ClimX emulator — distributional pattern scaling with warming-matched weather resampling

[![tests](https://github.com/stefano-blando/climx-repro/actions/workflows/tests.yml/badge.svg)](https://github.com/stefano-blando/climx-repro/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

A statistical emulator of the NorESM2-MM Earth-system model, built for the
[ClimX challenge](https://www.kaggle.com/competitions/climx-main-track) (Kaggle, IPL-UV, 2026).
From the greenhouse-gas forcings of a scenario the model never saw (SSP2-4.5, 2015–2100), it generates
daily maps of mean, maximum and minimum temperature and precipitation on the native 192 × 288 grid. These
are scored through 15 ETCCDI climate-extreme indices: region-wise nNSE on the Main Track, CRPS nNSE of
the ensemble quantiles on the Uncertainty-Quantification (UQ) Track.

No neural network, no external climate data, no pretrained weights: the model is fitted only on the
organisers' historical, SSP1-2.6, SSP3-7.0 and SSP5-8.5 runs, trains in about a minute on 32 CPU cores,
and reproduces the final Kaggle submissions bit for bit.

## Results

| Track | Final leaderboard | Score (public = private) | Submission |
|---|---|---|---|
| **UQ Track** | **1st of 27** | CRPS nNSE **0.54325** | `r123_m240_uq` (ref `59758991`) |
| Main Track | 27th of 475 | nNSE **0.10707** | `r124_m240` (ref `59913194`) |

Backup picks: `r109_m240_uq` (0.54323, ref `59363114`) and `r126_m240` (0.10691, ref `59872226`).
Kaggle account: `stefanoblando`.

## How it works, in four steps

1. **Warming from forcings.** A two-box response (6 and 20 years) to the greenhouse-gas radiative forcing
   predicts the global-mean temperature of every target year (no aerosol predictors).
2. **Per-cell quantile regression.** For each grid cell, season and variable, 27 quantiles of the daily
   distribution are regressed on the forcing, with training years weighted by how close their warming is to
   the target's. Temperature slopes are shrunk (ridge) to cut estimation noise.
3. **Warming-matched weather.** Each target year draws 240 real training years whose global warming is close
   to its own, maps their daily weather through the fitted quantiles of the target year, and so keeps
   real day-to-day sequences, spells and links between variables.
4. **Indices per member, then average.** The 15 indices are computed on each of the 240 daily realizations
   and then averaged (Main) or summarised by 9 empirical quantiles (UQ).

Sections 1–7 below give every hyperparameter, the validation history and the commands.

## Quickstart

```bash
uv sync --frozen                                   # Python 3.11, pinned versions
uv run pytest -q                                   # fast tests on a synthetic store (seconds)
bash scripts/reproduce_full.sh                     # full run: data → weights → submission
```

The full run needs about 185 GiB of RAM and 32 CPU cores (no GPU); see section 5.

This repository is the clean reproducibility package. The research history behind it (more than 120 logged runs,
leave-one-scenario-out validation, ablations) lives in a separate working repository.

---

## 1. Model & Hyperparameter Description

The emulator is a purely statistical-physical distributional pattern-scaling and weather-resampling model fitted exclusively on the ClimX NorESM2-MM training scenarios (`historical` 1850–2014 + `ssp126`, `ssp370`, `ssp585` 2015–2100; zero external climate data and zero pretrained models).

### Architecture
1. **Two-box GHG forcing model (`forcing.py`):**
   - Computes simplified Myhre-style effective radiative forcing `F_ghg(t)` from the 5 well-mixed GHGs (`CO2_LBC`, `CH4_LBC`, `N2O_LBC`, `CFC11eq_LBC`, `CF2CL2_LBC`) relative to 1850.
   - Filters `F_ghg` through two first-order exponential boxes with timescales `tau_fast = 6.0 yr` and `tau_slow = 20.0 yr`, standardized over all training years, giving design matrix `[1, z_fast, z_slow]` (0 aerosol PCs).
   - **Why 0 aerosol PCs (`n_aer_pcs = 0`):** Leave-one-scenario-out (LOSO) and SSP2-4.5 experiments showed that adding aerosol emission PCs consistently overfit the 3 training SSP aerosol trajectories and degraded SSP2-4.5 generalization (additionally, SSP2-4.5 ocean aerosol cells drop from 17.7% to 67.8% exact zeros at `2070->2071`, distorting cell-wise `log10` aerosol PCs). Dropping aerosol PCs (`n_aer_pcs = 0`) removed this failure mode on both tracks.

2. **Target-GMT-localized per-cell quantile regression (`qmap.py`, `model.py`):**
   - **Seasonal sharpening (temperature only):** For `tas`, `tasmax`, and `tasmin`, daily climatology is removed using a `12`-harmonic Fourier fit on `historical`, and empirical quantiles at `K = 27` tail-dense probability levels (`0.01 .. 0.99`) are computed in `36` seasonal windows (`±12 d` half-width for UQ, `±10 d` for Main). Precipitation (`pr`, cube-root transformed) keeps the standard 12-month `±30 d` (`61 d`) windows.
   - **Local warming weighting (`fit_gmt_width = 1.0 K`):** A 2-PC `PredictorModel` (LOSO timescales) estimates SSP2-4.5's mean GMT `centre`, and training years are weighted by `exp(-0.5 * ((g_smooth(y) - centre) / 1.0)^2)` using 21-year centred running-mean true GMTs.
   - **Variable-group ridge regularization (`ridge_ghg_temp = 10.0`, `ridge_ghg = 1.0`):** Shrinking temperature forcing slopes (`ridge = 1 -> 10`) reduces per-cell slope estimation variance while keeping precipitation at `ridge = 1.0`. A sweep over `{1, 5, 10, 25, 50, 100}` on the three held-out-scenario folds gave a unimodal curve: `5` and `10` improved both tracks on all three folds, `25` gained more on the interior folds but under-warmed SSP5-8.5, and `50`–`100` over-shrank. `10.0` was selected for both presets (`20.0`, run `r126`, was the Main backup pick).

3. **Smooth GMT-matched weather resampling & 2015 branch sharing (`model.py`):**
   - **PIT weather bank:** Each training year `p` is mapped through its fitted conditional quantile knots to forcing-free knot coordinates `s_{v,p}(doy, cell)` (with spell-depth ranking for dry days on `pr`).
   - **Smooth Gaussian draws without replacement (`M = 240` members, `seed = 0`):** Target year `i` draws `M = 240` distinct template years (~57% of the 423-year training pool, matching the LOSO optimal `192/335` ratio) from probabilities proportional to `exp(-0.5 * ((g_pool - g_tgt[i]) / sigma)^2) + 1e-12` (`sigma = 0.35 K` for UQ, `0.50 K` for Main), eliminating the `2M` uniform-box widening cliff of the public baseline.
   - **2015 branch sharing (per forum ruling `#757634`):** Because all SSPs branch from the same 2014 state, replacing `25%` (`60/240`, UQ) or `50%` (`120/240`, Main) of the 2015 template draws with same-calendar-year `2015` templates from the training SSPs improves early-year skill across all indices.

4. **Track-specific quantile/index aggregation:**
   - **UQ preset (`r123_m240_uq`):** Regression knots for all 4 variables, physical bounds `tasmax = max(tasmax, tas)` and `tasmin = min(tasmin, tas)`, and 9 empirical quantiles (`0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95`) computed per year with `numpy.quantile(..., method="weibull")` to avoid finite-sample under-dispersion.
   - **Main preset (`r124_m240`):** Adds `preserve_extremes` (empirical 61-day `tas` PIT knots + `tas` clipped to `[tasmin, tasmax]` without overwriting `tasmax`/`tasmin`) and averages the 15 ETCCDI indices equally across all 240 realizations.

### Validated Progression (Full-Resolution LOSO CV & Kaggle LB)

| Stage / Run | Key Change | UQ CV (`val126` / `val370`) | UQ LB | Main CV (`val126` / `val370`) | Main LB |
|---|---|---|---|---|---|
| Public baseline port (`r002`, M=32) | 2-PC aerosol, default `2M` box | — | — | `-0.005 / 0.164` | `0.0285` |
| `r062` / `r063` (`M=240`) | `0-PC`, `tau=(6,20)`, `fgw=1.0`, `template_smooth`, `weibull` | `+0.0115 / +0.1003` | `0.54276` | `+0.0422 / +0.1738` | `0.10555` |
| `r099` / `r100` (`M=240`) | `+ temp-sharp 24` (`12` harm), 61-day `GSL` fix | `+0.0118 / +0.1011` | `0.54298` | `+0.0431 / +0.1755` | `0.10605` |
| `r109` / `r104` (`M=240`) | `+ temp-sharp 36`, `branch-weights` (`0.25` / `0.50`) | `+0.0121 / +0.1015` | `0.54323` | `+0.0438 / +0.1761` | `0.10686` |
| **`r123` / `r124` (`M=240`, final)** | **`+ ridge-ghg-temp 10.0`** | **`+0.0120 / +0.1023`** | **`0.54325` (#1)** | **`+0.0437 / +0.1773`** | **`0.10707` (#27)** |

*(Full-resolution CV used `M=192` on 335-year LOSO pools; test inference scales proportionally to `M=240` on the 423-year pool.)*

---

## 2. Environment Setup

Python `3.11` is required (pinned to the official ClimX `environment.yml` package versions).

### Option A: `uv` (recommended)
```bash
uv sync --frozen
```

### Option B: `mamba` / `conda`
```bash
mamba env create -f environment.yml
conda activate climx_repro
```

---

## 3. Data Preparation, Training, Inference & Daily-Field Export

Always cap BLAS threads when running multi-process CPU workers:
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

### Step 1 — Prepare the band-major store (`prepare`)
Either stream the full-resolution dataset directly from Hugging Face (`isp-uv-es/ClimX`, pinned revision `262ab0501be8808e909e768e489926356f6639e8`; packs `int16` bands, keeping only one NetCDF on disk at a time):
```bash
uv run climx-repro prepare --store data/store --workers 4
```
Or pack from an already-downloaded local NetCDF directory (full or lite):
```bash
uv run climx-repro prepare --data /path/to/climx_netcdf --store data/store --workers 4
```

### Step 2 — Train / fit parameters (`train`)
Fits the global predictors, template assignment (`seed=0`), per-band climatologies, 1961–1990 percentile thresholds, and quantile regression weights `B_{v}` into `weights/<tag>/`:
```bash
# UQ Track #1 (r123_m240_uq)
uv run climx-repro train --preset uq --store data/store --weights weights/r123_m240_uq --workers 32

# Main Track #27 (r124_m240, optional)
uv run climx-repro train --preset main --store data/store --weights weights/r124_m240 --workers 32
```

### Step 3 — Inference to submission Parquet and CF-compliant daily fields (`infer`)
Runs inference purely from the saved weights (`global.pkl` + `band*.npz`, no refitting), writes the Kaggle submission Parquet, and optionally exports CF-compliant NetCDF4 daily fields (`tas`, `tasmax`, `tasmin` in `K`, `pr` in `kg m-2 s-1`, `noleap` calendar) directly scorable by `IPL-UV/ClimX`'s `indices_xclim.py`:
```bash
# Reproduce UQ #1 submission + save member-0 daily NetCDF4 fields
uv run climx-repro infer \
  --store data/store \
  --weights weights/r123_m240_uq \
  --out-uq outputs/r123_m240_uq.parquet \
  --save-daily daily_fields/r123_m240_uq \
  --save-daily-members 0 \
  --workers 32
```
Use `--save-daily-members all` (or e.g. `0-9`, `0,5,10`) to export multiple ensemble members' daily fields. To reproduce Main `#27` (`r124_m240`):
```bash
uv run climx-repro infer \
  --store data/store \
  --weights weights/r124_m240 \
  --out-main outputs/r124_m240.parquet \
  --save-daily daily_fields/r124_m240 \
  --save-daily-members 0 \
  --workers 32
```

### Step 4 — Verify against locked submission (`verify`)
```bash
uv run climx-repro verify --pred outputs/r123_m240_uq.parquet --ref /path/to/r123_m240_uq.parquet
```
Or run the full end-to-end script:
```bash
bash scripts/reproduce_full.sh
```

---

## 4. Weights & Fitted Parameters

- Full-resolution fitted weights (`weights/<tag>/`: `global.pkl`, `config.json`, `SHA256SUMS`, and 48 per-band `band000.npz`–`band047.npz` files, about 2.4 GB) are not hosted. `train` regenerates them deterministically from the pinned ClimX dataset in about 64 s on 32 CPU cores and writes `SHA256SUMS`; check with `sha256sum -c weights/<tag>/SHA256SUMS`.

---

## 5. Hardware & Approximate Runtimes

All computation runs on **CPU only** (0 GB GPU memory required; well within the 24 h / 80 GB accelerator / 256 GB RAM limits):

| Step | Hardware | Peak RAM | Approximate Runtime |
|---|---|---|---|
| `prepare` (HF stream -> `int16` store, 192×288) | 8 CPU cores | ~12 GB | ~45–60 min (network bound) |
| `train` (`--preset uq` / `--preset main`, 48 bands) | 32 CPU cores | ~184.4 GiB (combined job `MaxRSS`) | **`~64 s`** (`63.9 s` UQ, `63.8 s` Main) |
| `infer` (`M=240`, `--out-uq`, 48 bands + `member_000_ssp245.nc`) | 32 CPU cores | `184.4 GiB` (`sacct MaxRSS`) | **`~63 min`** (both presets end-to-end: **`02:08:49`**) |
| `infer` (`M=240`, `--out-main`, 48 bands + `member_000_ssp245.nc`) | 32 CPU cores | `184.4 GiB` (`sacct MaxRSS`) | **`~63 min`** (both presets end-to-end: **`02:08:49`**) |

Full-resolution verification (Slurm Job `8947`, `02:08:49` total, `0` GPUs, `ExitCode 0:0`) matched both locked Kaggle submissions bit-exactly: **`max_abs_diff = 0.000e+00`, `mean_abs_diff = 0.000e+00`, `corr = 1.000000000000`** for both `r123_m240_uq.parquet` (`4,755,456 × 136`, daily NetCDF `16.7 GB`) and `r124_m240.parquet` (`4,755,456 × 16`, daily NetCDF `16.7 GB`).

---

## 6. Verification Tests

Run the local test suite against the lite dataset (`12×18`):
```bash
uv run pytest tests/test_repro_package.py -v
```

---

## 7. License & Attribution

Licensed under the **Apache License, Version 2.0** (`LICENSE`). See `NOTICE` for attributions to `maverickss26/climx-sota-main-track` (Apache-2.0) and `IPL-UV/ClimX` (MIT).
