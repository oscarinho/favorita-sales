# Favorita Sales — The feature that wins your CV makes you ship the worse model

**A CRISP-ML(Q) study on availability leakage** · Kaggle *Store Sales — Time Series Forecasting* (Corporación Favorita, Ecuador) · by [Oscar Andrés Ponce](https://oscarponce.com)
Bilingual notebooks: [`notebooks/Favorita_Sales_CRISPML.ipynb`](notebooks/Favorita_Sales_CRISPML.ipynb) (EN) · [`notebooks/Favorita_Sales_CRISPML_ES.ipynb`](notebooks/Favorita_Sales_CRISPML_ES.ipynb) (ES)

---

## Headline finding

`transactions` correlates **0.84** with store sales and ranks **#1** in feature importance — so it looks like your best predictor. But it **does not exist for the forecast horizon** (`transactions.csv` ends on the last training day; `test.csv` has no such column). A LightGBM that uses it reports a brilliant cross-validation score and then collapses in production — and the leak doesn't just inflate a number, **it inverts model selection**:

| store×day, LightGBM | RMSLE | |
|---|---|---|
| Naive (lag-16) | 0.3083 | floor |
| **B — honest** (lagged transactions only) | **0.1528** | the real winner |
| **A_cv** — leak, the "brag" (true transactions in holdout) | **0.1275** | looks best in CV |
| **A_prod** — leak, reality (transactions hidden as in production) | **0.1872** | collapses |

**Trust the CV → ship A → pay +0.0344 RMSLE vs B, for free, forever.** The brag→reality gap is **+0.0597 (47% worse than the reported CV)**, and in production even a humble honest `AutoARIMA` (0.1827) beats the leaky model.

## The leak is grain-dependent

`transactions` is a *store*-level ticket count. At the competition's native **store×family** grain it is a weak proxy for any single family, so the trap nearly disappears:

| | store×day | store×family |
|---|---|---|
| gap (brag → reality) | **+0.0597** | +0.0074 |
| `transactions` importance rank | #1 | #4 |
| selection inversion | clear | within noise |

…and it inflates the CV **~5× more in high-traffic stores** (gap +0.098) than in low-traffic ones (+0.020) — it looks best exactly where it will hurt most. **Lesson: audit availability at the grain you actually forecast, not by intuition.**

> ⚠️ **Honest caveat.** The result is the *contrast*, not the absolute RMSLE (which depends on sample, horizon and tuning). We studied one leak (`transactions`) on a sample of series; other contemporaneous signals deserve the same audit. At the fine grain the leak is negligible — we report that plainly.

## Reproduce

```bash
conda activate ml-exp
python scripts/_validate_pipeline.py    # A vs B pipeline on a sample (both grains)
python scripts/build_notebooks.py       # generate the EN + ES notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb --ExecutePreprocessor.timeout=3600
```

Notebooks are **generated** from `scripts/build_notebooks.py` (shared code cells + EN/ES markdown), never hand-edited. Data: the Kaggle competition CSVs in the lab root. See `CLAUDE.md` for the full dataset schema and guardrails.

---

## En español

`transactions` correlaciona **0.84** con las ventas de tienda y es la feature **#1** en importancia — parece tu mejor predictor. Pero **no existe para el horizonte de pronóstico**: un LightGBM que la usa presume un CV brillante y se desploma en producción. Y el leak no solo infla un número: **invierte la selección de modelo**. A grano **tienda-día**, A presume CV **0.1275** (mejor que el honesto B, **0.1528**), pero en producción cae a **0.1872** — peor que B. Confiar en el CV te hace shipear el modelo equivocado: **+0.0344 RMSLE evitable**. El gap brag→realidad es **+0.0597 (47% peor)**.

La severidad **depende del grano**: a tienda×familia el gap cae a +0.0074 y `transactions` pasa a rank #4 (la inversión queda dentro del ruido). Y el leak infla el CV **~5× más en tiendas de alto tráfico**. **Lección: audita la disponibilidad al grano en que vas a forecastear, no por intuición.** El resultado es el *contraste*, no el RMSLE absoluto.
