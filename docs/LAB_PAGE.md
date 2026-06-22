# Página de Lab — Availability Leakage (oscarponce.com/labs/availability-leakage)

Contenido para publicar. Formato bilingüe EN/ES, estructura idéntica a los otros labs:
header → 6 fases CRISP-ML(Q) → business impact → fuentes → navegación.

---

## Header

**Tag (eyebrow):** Time Series · Forecasting · Data Leakage · MLOps

**Title (EN):** 🪤 Availability Leakage — the CV winner you shouldn't ship
**Title (ES):** 🪤 Leakage de Disponibilidad — el ganador del CV que no deberías shipear

**Description (EN):**
A CRISP-ML(Q) study on *availability leakage* using the Kaggle Store Sales dataset
(Corporación Favorita, Ecuador). Headline finding: `transactions` correlates 0.84 with
store sales and tops feature importance, but it doesn't exist at forecast time — so a model
that uses it wins in cross-validation (RMSLE 0.1275) and then collapses in production
(0.1872), losing to an honest model that never used it (0.1528). The leak doesn't inflate a
score — it **inverts model selection**. And its severity is grain-dependent.

**Description (ES):**
Un estudio CRISP-ML(Q) sobre *leakage de disponibilidad* con el dataset de ventas de Favorita
(Kaggle, Ecuador). Hallazgo principal: `transactions` correlaciona 0.84 con las ventas y
encabeza la importancia de features, pero no existe al momento de pronosticar — así que un
modelo que la usa gana en validación cruzada (RMSLE 0.1275) y luego se desploma en producción
(0.1872), perdiendo contra un modelo honesto que nunca la usó (0.1528). El leak no infla un
score — **invierte la selección de modelo**. Y su severidad depende del grano.

### Metadata cards

| | |
|---|---|
| 📊 **Dataset** | Store Sales — Favorita (Kaggle) |
| 📝 **Records / Registros** | 3.0M filas · 1,782 series (54 tiendas × 33 familias) · 2013–2017 |
| 🏭 **Industry / Industria** | Retail · Demand Forecasting · Supply Chain |
| 🎯 **Metric / Métrica** | RMSLE · holdout temporal honesto (16 días) |

### Tech stack

`Python` `pandas` `LightGBM` `XGBoost` `CatBoost` `statsforecast (Naive · SeasonalNaive · ETS · Theta · AutoARIMA)` `scikit-learn` `matplotlib` `CRISP-ML(Q)`

### CTAs

- 📓 **View the notebook / Ver el notebook** → GitHub (`notebooks/Favorita_Sales_CRISPML.ipynb`)
- 🇪🇸 **Versión en español** → `notebooks/Favorita_Sales_CRISPML_ES.ipynb`
- ⭐ **Repo** → github.com/oscarponce/… (favorita-sales)

*(og:image: `assets/hero_leak_inversion.png`)*

---

## 1 · Business Understanding

**EN —** Retailers forecast daily sales per store and product family to drive replenishment,
staffing and promotions. The failure this lab targets isn't a weak model — it's a **leaky
feature that survives every sanity check except one**: availability at inference time. The
decision at stake is *model selection*. If a feature that won't exist in production makes the
wrong model look best in validation, you deploy it and pay the gap on every restock decision.

**ES —** El retail pronostica ventas diarias por tienda y familia para reponer inventario,
asignar personal y planificar promociones. La falla que ataca este lab no es un modelo débil —
es una **feature con leak que pasa todos los chequeos menos uno**: disponibilidad en
inferencia. La decisión en juego es la *selección de modelo*. Si una feature que no existirá en
producción hace que el modelo equivocado parezca el mejor en validación, lo despliegas y pagas
la brecha en cada decisión de reposición.

## 2 · Data Understanding

**EN —** 1,782 series (54 stores × 33 families), train 2013-01-01 → 2017-08-15, test the next
16 days. Quality gates verify against the data, not assumptions: the series count, that
`test.csv` carries no `transactions`, that `transactions.csv` stops at the last training day
and never covers the test window, and the 0.84 correlation that motivates the thesis. We also
resolve the 8 transferred national holidays so the calendar marks the day each was actually
celebrated.

**ES —** 1,782 series (54 tiendas × 33 familias), train 2013-01-01 → 2017-08-15, test los 16
días siguientes. Los quality gates verifican contra los datos: el conteo de series, que
`test.csv` no trae `transactions`, que `transactions.csv` termina el último día de train y
nunca cubre el test, y la correlación 0.84 que motiva la tesis. También resolvemos los 8
feriados nacionales transferidos para que el calendario marque el día real de celebración.

## 3 · Data Preparation

**EN —** Two grains: **store×day** (where `transactions` is a strong same-day signal) and the
competition-native **store×family**. Features avoid leakage by construction — sales lags and
rolling stats shifted ≥ horizon, calendar fields, transfer-resolved holiday flag, oil price
(known for test), `onpromotion` (present in test). The whole contrast is one feature pair:
**A = same-day `transactions` (leak)** vs **B = `transactions` lagged by the horizon (honest)**.

**ES —** Dos granos: **tienda×día** (donde `transactions` es señal fuerte del mismo día) y el
nativo de la competencia, **tienda×familia**. Las features evitan leakage por construcción —
lags y rolling desplazados ≥ horizonte, calendario, flag de feriado transfer-resuelto, precio
del petróleo (conocido para test), `onpromotion` (presente en test). Todo el contraste es un
par de features: **A = `transactions` del mismo día (leak)** vs **B = `transactions` rezagado
por el horizonte (honesto)**.

## 4 · Modeling

**EN —** One strong model (LightGBM) at store×day, evaluated three ways on the honest holdout:
**A_cv** (with the holdout's true transactions — the optimistic CV a modeler reports), **A_prod**
(same model, transactions hidden and imputed with the last known value — reality), and **B**
(honest). A tight model zoo frames it: univariate forecasters (Naive, SeasonalNaive, ETS, Theta,
AutoARIMA via statsforecast) are **immune** to the leak and set the trustworthy ceiling; only
models that ingest exogenous features (LightGBM, XGBoost, CatBoost) can fall for it.

**ES —** Un modelo fuerte (LightGBM) a grano tienda×día, evaluado de tres formas sobre el
holdout honesto: **A_cv** (con las transactions verdaderas — el CV optimista que se reporta),
**A_prod** (el mismo modelo, transactions ocultas e imputadas con el último valor — la
realidad), y **B** (honesto). Un model zoo tight lo enmarca: los univariados (Naive,
SeasonalNaive, ETS, Theta, AutoARIMA vía statsforecast) son **inmunes** y marcan el techo
confiable; solo los modelos que ingieren exógenas (LightGBM, XGBoost, CatBoost) caen en la
trampa.

## 5 · Evaluation

**EN —** The double punch. (1) `gap = A_prod − A_cv = +0.060 RMSLE` — the leak inflates CV by
47%. (2) **Selection inversion** — A beats B in CV (0.1275 < 0.1528) and loses in production
(0.1872 > 0.1528): trusting CV makes you ship the worse model. Even an honest AutoARIMA (0.1827)
beats the leaky model in production. **Grain-dependent:** at store×family the gap shrinks to
+0.007 and `transactions` drops to rank #4 (the inversion is within noise). **Segment-dependent:**
the CV inflation is ~5× larger in high-traffic stores (+0.098 vs +0.020) — it looks best exactly
where it will hurt most.

**ES —** El doble golpe. (1) `gap = A_prod − A_cv = +0.060 RMSLE` — el leak infla el CV 47%.
(2) **Inversión de selección** — A le gana a B en CV (0.1275 < 0.1528) y le pierde en producción
(0.1872 > 0.1528): confiar en el CV te hace shipear el peor modelo. Hasta un AutoARIMA honesto
(0.1827) le gana al modelo con leak en producción. **Depende del grano:** a tienda×familia el
gap cae a +0.007 y `transactions` baja a rank #4 (la inversión queda dentro del ruido).
**Depende del segmento:** la inflación del CV es ~5× mayor en tiendas de alto tráfico (+0.098 vs
+0.020) — se ve mejor justo donde más va a doler.

## 6 · Deployment — business impact

**EN —** The payoff isn't a better model; it's **not shipping the wrong one**. A short
availability audit — for each feature, ask whether it exists at inference, re-score with it
hidden, and check for selection inversions, *at your forecast grain* — turns an invisible,
recurring loss into a one-line check. **Limitations, stated plainly:** absolute RMSLE depends on
sample, horizon and tuning — the contrast is the result, not the numbers; we studied one leak
(`transactions`) on a sample of series; at the fine grain the leak is negligible.

**ES —** El payoff no es un modelo mejor; es **no shipear el equivocado**. Una auditoría corta
de disponibilidad — por cada feature, preguntar si existe en inferencia, re-evaluar
ocultándola, y buscar inversiones de selección, *al grano en que pronosticas* — convierte una
pérdida invisible y recurrente en un chequeo de una línea. **Limitaciones, sin adornos:** el
RMSLE absoluto depende de muestra, horizonte y tuning — el contraste es el resultado, no los
números; estudiamos un leak (`transactions`) sobre una muestra de series; al grano fino el leak
es despreciable.

---

## Fuentes / Sources

- **Dataset:** [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Kaggle, Corporación Favorita).
- **Método:** CRISP-ML(Q) — Studer et al., *Towards CRISP-ML(Q)* (2021).
- **Forecasting clásico:** Nixtla `statsforecast` (Naive, SeasonalNaive, AutoETS, AutoTheta, AutoARIMA).

## Navegación / Navigation

← Labs · [Censored Demand](../censored-demand) · [Retail Demand Forecasting](../demand-forecasting) →
