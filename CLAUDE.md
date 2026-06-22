# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this lab is

A CRISP-ML(Q) portfolio lab (`labs/favorita-sales/`) by Oscar Ponce, built on the Kaggle **"Store Sales — Time Series Forecasting"** dataset (Corporación Favorita, Ecuador). It mirrors the FORM of the sibling `labs/censored-demand/` lab (6-phase CRISP-ML(Q), bilingual EN/ES, "Insight —" after each step, dynamic headline, honest-caveat tone) — **not its numbers**. `notes.md` is the dataset dictionary; read it first.

## Thesis (what the lab PROVES) — the most important part

> **"The feature that wins your CV makes you ship the worse model."**

`transactions` (grain store×date) correlates ~0.84 with store sales, dominates feature importance, and gives a brilliant cross-validation score — **but it does not exist for the forecast horizon** (`transactions.csv` ends `2017-08-15`; `test.csv` has no `transactions` column). It's the #1 operational forecasting trap: a contemporaneous covariate that is invalid at inference.

**Central experiment A vs B** on an honest temporal holdout (last 16 days of train, mirroring the real 16-day test window):
- **A_cv** — model with same-day `transactions`, scored with the holdout's true transactions → the optimistic CV a naive modeler reports (the "brag").
- **A_prod** — the *same* model A, but in the holdout `transactions` is hidden as it would be in production (imputed with the last known value) → reality.
- **B** — honest model, only inference-available features (lagged transactions ≥ horizon, calendar, `onpromotion`, oil, sales lags/rolling).
- **Naive / SeasonalNaive** — leak-immune baselines (the trustworthy ceiling).

**The double punch:** (1) `gap = RMSLE(A_prod) − RMSLE(A_cv)` — the leak inflates CV; (2) **selection inversion** — in CV `A < B` (A looks better), in production `A_prod > B` (A is worse). The leak doesn't just lie about a number — *it makes you pick the wrong model.* **And severity is grain-dependent:** devastating at store×day (transactions rank #1, inversion happens), diluted at store×family (rank ~#4, gap negligible). Lesson: **audit leakage at YOUR grain, not by intuition.** All quantitative claims must be computed; nothing hardcoded.

Validated numbers (executed notebook, N_SERIES=300; iterate-on-sample values, not final): store×day gap ≈ **+0.060 RMSLE, transactions rank #1, clear selection inversion** (A_cv 0.1275 vs B 0.1528 vs A_prod 0.1872); store×family gap ≈ **+0.007, rank #4, inversion within noise** (~0.0003 RMSLE, flips between samples). The leak inflates CV ~5× more in high-traffic stores.

## Environment & commands

conda env `ml-exp` (Python 3.11): pandas, numpy, pyarrow, scikit-learn, lightgbm, xgboost, catboost, statsforecast, neuralforecast, pmdarima, prophet, statsmodels, shap, matplotlib, seaborn. Prefer **lightgbm + statsforecast** (`n_jobs=1` inside notebooks — spawn breaks).

```bash
conda activate ml-exp
python scripts/_validate_pipeline.py     # proves the A vs B pipeline on a sample (both grains)
python scripts/build_notebooks.py        # generates the EN + ES notebooks from shared code cells
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb --ExecutePreprocessor.timeout=3600
```

**Workflow (learned the hard way):** validate the full pipeline in `scripts/_validate_*.py` on a sample until the numbers cohere, *then* build notebooks. Notebooks are **generated**, never hand-edited — shared code cells + EN/ES markdown dicts live in `scripts/build_notebooks.py` (pattern: `labs/censored-demand/scripts/build_notebooks.py`); edit the generator and regenerate so the bilingual twin never desyncs. Parametrize `N_SERIES`. **Iterate on a sample; run final numbers on the full set only with an explicit OK.**

## Dataset

Train `2013-01-01`→`2017-08-15`; test `2017-08-16`→`2017-08-31` (16 days, no `sales`). **1782 series** = 54 stores × 33 families. Submit in `sample_submission.csv` format (`id`, `sales`). Metric: **RMSLE** (sales is non-negative; fractional values are valid → use `log1p`).

| file | grain | key columns |
|---|---|---|
| `train.csv` / `test.csv` | date × store_nbr × family | `id`, `date`, `store_nbr`, `family`, `onpromotion`, (`sales` train-only) |
| `stores.csv` | store_nbr | `city`, `state`, `type`, `cluster` |
| `transactions.csv` | date × store_nbr | `transactions` — **train period only; the thesis feature. Never an inference predictor.** |
| `oil.csv` | date | `dcoilwtico` (daily WTI; gaps → `asfreq('D').ffill()`; covers test window → legit covariate) |
| `holidays_events.csv` | date | `type`, `locale`, `locale_name`, `description`, `transferred` |

Domain facts that drive features (from `notes.md`; verify against data, don't hardcode): `transferred=True` holidays behave like normal days — the real celebration is the matching `type=Transfer` row; `Bridge`/`Work Day` adjust the work calendar; public wages pay on the 15th and last day of month; the 2016-04-16 earthquake spiked relief-product sales for weeks. The transfer-resolved national-holiday set is a quality gate in the validator.

## Guardrails (non-negotiable)

- **Zero leakage** — no feature derived from the target or the future. `transactions` same-day is the studied leak; only its lag (≥ horizon) is a legitimate feature.
- **Temporal split only** — holdout ends strictly before the forecast window; never random-split. Mirror the 16-day horizon.
- **Nothing hardcoded** — every number computed in the notebook; the headline rendered by code (`display(Markdown(f"..."))`).
- **No over-claiming** — report where the leak does NOT bite (store×family) as prominently as where it does.
- **Insights directional, not numeric** in the "Insight —" markdown, so they survive re-runs and scale changes.
