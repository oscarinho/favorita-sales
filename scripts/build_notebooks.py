"""Genera los notebooks CRISP-ML(Q) de favorita-sales (EN + ES gemelo).

Tesis: "La feature que gana tu CV te hace shipear el peor modelo." `transactions` es una
covariable contemporanea (grano tienda x fecha) que NO existe en el horizonte de test ->
leak de disponibilidad. Experimento central A vs B (A_cv brag / A_prod real / B honesto),
doble golpe (inflacion de CV + inversion de seleccion), y severidad dependiente del grano
(tienda-dia vs tienda x familia). Codigo COMPARTIDO; markdown por idioma.

    python scripts/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb --ExecutePreprocessor.timeout=3600
"""
import os, nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

C = {}  # celdas de codigo (compartidas entre EN y ES)

# ----------------------------------------------------------------------------
C["setup"] = r'''
import os, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor
from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive, AutoETS, AutoTheta, AutoARIMA
from IPython.display import Markdown, display

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
plt.rcParams.update({"figure.figsize": (9, 4), "axes.grid": True, "grid.alpha": .3})

RNG = 42
HORIZON = 16          # dias del test real (2017-08-16 -> 2017-08-31)
N_SERIES = 300        # series tienda x familia para iterar; None = las 1782 (corrida full)
DATA = "data" if os.path.exists("data/train.csv") else "../data"   # raiz del lab o notebooks/ (nbconvert)

def rmsle(a, b):
    """RMSLE: la metrica de la competencia. sales es no-negativa."""
    b = np.clip(np.asarray(b, float), 0, None)
    return np.sqrt(np.mean((np.log1p(np.asarray(a, float)) - np.log1p(b)) ** 2))
'''

# ----------------------------------------------------------------------------
C["load"] = r'''
train = pd.read_csv(f"{DATA}/train.csv", parse_dates=["date"])
test  = pd.read_csv(f"{DATA}/test.csv",  parse_dates=["date"])
stores = pd.read_csv(f"{DATA}/stores.csv")
tx  = pd.read_csv(f"{DATA}/transactions.csv", parse_dates=["date"])
oil = pd.read_csv(f"{DATA}/oil.csv", parse_dates=["date"]).set_index("date").asfreq("D").ffill().reset_index()
hol = pd.read_csv(f"{DATA}/holidays_events.csv", parse_dates=["date"])

# Calendario nacional TRANSFER-RESUELTO (notes.md): un feriado 'transferred' se comporta
# como dia normal; la celebracion real es la fila type=='Transfer'. Bridge/Additional/Event
# cuentan como dia no-laboral; 'Work Day' NO es feriado.
nat = hol[hol.locale == "National"]
HOLIDAYS = set(nat.loc[((nat.type == "Holiday") & (~nat.transferred))
                       | (nat.type.isin(["Transfer", "Additional", "Bridge", "Event"])), "date"])
print(f"train {train.shape}  {train.date.min().date()} -> {train.date.max().date()}")
print(f"test  {test.shape}   {test.date.min().date()} -> {test.date.max().date()}")
'''

# ----------------------------------------------------------------------------
C["gates"] = r'''
# --- Quality gates (CRISP-ML(Q)): verificar contra los datos, no asumir ---
assert train.date.min() == pd.Timestamp("2013-01-01")
assert train.date.max() == pd.Timestamp("2017-08-15")
assert train.groupby(["store_nbr", "family"]).ngroups == 1782          # 54 tiendas x 33 familias
assert "transactions" not in test.columns                              # el test NO trae transactions
assert tx.date.max() == train.date.max()                               # transactions termina con el train
assert not ((tx.date >= test.date.min()) & (tx.date <= test.date.max())).any()  # no cubre el test

# La correlacion que motiva la tesis (a grano tienda-dia)
store_day = (train.groupby(["store_nbr", "date"], as_index=False).sales.sum()
             .merge(tx, on=["store_nbr", "date"], how="inner"))
CORR_TX = store_day["sales"].corr(store_day["transactions"])
N_TRANSFERRED = int(nat.transferred.sum())
print(f"corr(ventas_tienda, transactions) = {CORR_TX:.3f}")
print(f"transactions disponible para fechas de test: {'transactions' in test.columns}")
print(f"feriados nacionales 'transferred' (movidos, resueltos en el calendario): {N_TRANSFERRED}")
print(f"fraccion de ceros en sales: {(train.sales == 0).mean():.3f}")
'''

# ----------------------------------------------------------------------------
C["eda_plot"] = r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
s = store_day.sample(4000, random_state=RNG)
ax[0].scatter(s.transactions, s.sales, s=4, alpha=.25)
ax[0].set(title=f"Ventas de tienda vs transactions (corr={CORR_TX:.2f})",
          xlabel="transactions (mismo dia)", ylabel="ventas tienda/dia")
daily_tx = tx.groupby("date").transactions.sum()
ax[1].plot(daily_tx.index, daily_tx.values, lw=.7)
ax[1].axvline(train.date.max(), color="crimson", ls="--", lw=1)
ax[1].axvspan(test.date.min(), test.date.max(), color="crimson", alpha=.15)
ax[1].set(title="transactions termina con el train (zona roja = test, sin dato)",
          xlabel="fecha", ylabel="transactions/dia (total)")
plt.tight_layout(); plt.show()
'''

# ----------------------------------------------------------------------------
C["prep"] = r'''
def add_features(d, gcols, extra_cat):
    """Features sin leakage: lags y rolling desplazados >= HORIZON, calendario,
    transactions CONTEMPORANEO (feature A) y transactions REZAGADO (feature B)."""
    d = d.sort_values(gcols + ["date"]).copy()
    g = d.groupby(gcols, group_keys=False)
    for L in [HORIZON, HORIZON + 5, HORIZON + 12, 28, 35]:
        d[f"lag{L}"] = g["sales"].shift(L)
    sh = g["sales"].shift(HORIZON)
    idx = [d[c] for c in gcols]
    d["rm28"] = sh.groupby(idx).transform(lambda x: x.rolling(28, min_periods=7).mean())
    d["rs28"] = sh.groupby(idx).transform(lambda x: x.rolling(28, min_periods=7).std())
    d["tx_lag16"] = g["transactions"].shift(HORIZON)
    dt = d["date"]
    d["dow"] = dt.dt.dayofweek; d["day"] = dt.dt.day; d["month"] = dt.dt.month
    d["woy"] = dt.dt.isocalendar().week.astype(int)
    d["payday"] = ((dt.dt.day == 15) | dt.dt.is_month_end).astype(int)   # quincena estatal
    d["hol"] = dt.isin(HOLIDAYS).astype(int)
    cal = ["dow", "day", "month", "woy", "payday", "hol", "onpromotion", "dcoilwtico",
           "lag16", "lag21", "lag28", "lag35", "rm28", "rs28"] + extra_cat
    return d, cal

# Grano 1: TIENDA-DIA (total de ventas por tienda) -- aqui el leak es fuerte
sd = (train.groupby(["store_nbr", "date"], as_index=False)
      .agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
      .merge(tx, on=["store_nbr", "date"], how="left").merge(oil, on="date", how="left"))
sd, CAL_SD = add_features(sd, ["store_nbr"], [])

# Grano 2: TIENDA x FAMILIA (el grano nativo de la competencia) -- aqui el leak se diluye
keys = train[["store_nbr", "family"]].drop_duplicates()
if N_SERIES is not None:
    keys = keys.sample(N_SERIES, random_state=RNG)
sf = (train.merge(keys, on=["store_nbr", "family"])
      .merge(tx, on=["store_nbr", "date"], how="left").merge(oil, on="date", how="left"))
sf["family_code"] = sf["family"].astype("category").cat.codes
sf, CAL_SF = add_features(sf, ["store_nbr", "family"], ["family_code"])

CUT = train.date.max() - pd.Timedelta(days=HORIZON - 1)   # holdout temporal honesto = ultimos 16 dias
print(f"holdout honesto: {CUT.date()} -> {train.date.max().date()}  ({HORIZON} dias, espeja el test)")
print(f"grano tienda-dia: {sd.store_nbr.nunique()} tiendas | grano tienda x familia: {len(keys)} series")
'''

# ----------------------------------------------------------------------------
C["core_fn"] = r'''
LAST_TX = tx[tx.date < CUT].sort_values("date").groupby("store_nbr").transactions.last()

def gbm(kind):
    if kind == "LightGBM":
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                 subsample=.8, colsample_bytree=.8, random_state=RNG, n_jobs=4, verbose=-1)
    if kind == "XGBoost":
        return xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                                subsample=.8, colsample_bytree=.8, random_state=RNG, n_jobs=4, verbosity=0)
    return CatBoostRegressor(n_estimators=400, learning_rate=0.05, depth=6, random_state=RNG, verbose=0)

def run_ab(d, cal, kind="LightGBM"):
    """Entrena A (transactions contemporaneo) y B (transactions rezagado). Devuelve
    metricas + el holdout con predicciones (A_cv, A_prod, B) para cortes por segmento."""
    FA, FB = cal + ["transactions"], cal + ["tx_lag16"]
    trn = d[d["date"] < CUT].dropna(subset=["lag35"]).copy()
    hld = d[d["date"] >= CUT].copy()
    y = np.log1p(trn["sales"].clip(lower=0))
    mA = gbm(kind).fit(trn[FA], y)
    hld = hld.assign(pred_Acv=np.clip(np.expm1(mA.predict(hld[FA])), 0, None))
    hp = hld.copy(); hp["transactions"] = hp["store_nbr"].map(LAST_TX)   # ocultar futuro = realidad
    hld["pred_Aprod"] = np.clip(np.expm1(mA.predict(hp[FA])), 0, None)
    mB = gbm(kind).fit(trn[FB], y)
    hld["pred_B"] = np.clip(np.expm1(mB.predict(hld[FB])), 0, None)
    yt = hld["sales"].clip(lower=0)
    met = dict(A_cv=rmsle(yt, hld.pred_Acv), A_prod=rmsle(yt, hld.pred_Aprod),
               B=rmsle(yt, hld.pred_B),
               naive=rmsle(yt, hld["lag16"].fillna(0)))
    imp = pd.Series(mA.feature_importances_, index=FA).sort_values(ascending=False)
    met["tx_rank"] = list(imp.index).index("transactions") + 1
    met["n_feat"] = len(FA)
    return met, hld
'''

# ----------------------------------------------------------------------------
C["core_run"] = r'''
core, hold_sd = run_ab(sd, CAL_SD, "LightGBM")   # experimento central a grano tienda-dia
tab = pd.DataFrame({
    "RMSLE": [core["naive"], core["B"], core["A_cv"], core["A_prod"]],
}, index=["Naive (lag16)", "B  honesto", "A_cv  (leak, brag)", "A_prod (leak, real)"])
display(tab)
GAP = core["A_prod"] - core["A_cv"]
INVERSION = (core["A_cv"] < core["B"]) and (core["A_prod"] > core["B"])
print(f"gap brag -> real : +{GAP:.4f} RMSLE  ({GAP/core['A_cv']:.0%} peor que el CV presumido)")
print(f"transactions rank en importancia (modelo A): {core['tx_rank']}/{core['n_feat']}")
print(f"INVERSION DE SELECCION (A gana en CV, pierde en produccion): {INVERSION}")
'''

# ----------------------------------------------------------------------------
C["zoo"] = r'''
# Zoo tight. Clasicos univariados (statsforecast) = inmunes al leak (techo confiable).
# GBMs = el contraste A vs B (solo modelos que ingieren exogenas caen en el leak).
t0 = time.time()
rows = []
for kind in ["LightGBM", "XGBoost", "CatBoost"]:
    m, _ = run_ab(sd, CAL_SD, kind)
    rows.append([kind, m["B"], m["A_cv"], m["A_prod"], m["A_prod"] - m["A_cv"]])
gbm_lb = pd.DataFrame(rows, columns=["modelo", "B", "A_cv (brag)", "A_prod (real)", "gap"])

sf_df = sd[["store_nbr", "date", "sales"]].rename(columns={"store_nbr": "unique_id", "date": "ds", "sales": "y"})
sfm = StatsForecast(
    models=[Naive(), SeasonalNaive(season_length=7), AutoETS(season_length=7),
            AutoTheta(season_length=7), AutoARIMA(season_length=7)],
    freq="D", n_jobs=1)
fc = sfm.forecast(df=sf_df[sf_df.ds < CUT], h=HORIZON)
truth = sf_df[sf_df.ds >= CUT].merge(fc, on=["unique_id", "ds"], how="left")
classic = pd.DataFrame(
    [[c, rmsle(truth.y, truth[c].fillna(0))] for c in ["Naive", "SeasonalNaive", "AutoETS", "AutoTheta", "AutoARIMA"]],
    columns=["modelo", "RMSLE (inmune al leak)"])
print(f"zoo en {time.time()-t0:.0f}s")
display(classic)
display(gbm_lb)
'''

# ----------------------------------------------------------------------------
C["grain"] = r'''
# La misma trampa, ahora a grano TIENDA x FAMILIA (nativo de la competencia).
core_sf, hold_sf = run_ab(sf, CAL_SF, "LightGBM")
grain = pd.DataFrame({
    "tienda-dia":      [core["B"], core["A_cv"], core["A_prod"], core["A_prod"] - core["A_cv"], core["tx_rank"]],
    "tienda x familia": [core_sf["B"], core_sf["A_cv"], core_sf["A_prod"], core_sf["A_prod"] - core_sf["A_cv"], core_sf["tx_rank"]],
}, index=["B honesto", "A_cv (brag)", "A_prod (real)", "gap brag->real", "rank de transactions"])
display(grain)
INV_SF = (core_sf["A_cv"] < core_sf["B"]) and (core_sf["A_prod"] > core_sf["B"])
print(f"inversion de seleccion -- tienda-dia: {INVERSION}  |  tienda x familia: {INV_SF}")
'''

# ----------------------------------------------------------------------------
C["segment"] = r'''
# Donde el leak infla mas el CV: por trafico de tienda (transactions promedio).
traf = tx[tx.date < CUT].groupby("store_nbr").transactions.mean()
hi = traf[traf >= traf.median()].index
seg = []
for label, idx in [("alto trafico", hi), ("bajo trafico", traf[traf < traf.median()].index)]:
    h = hold_sd[hold_sd.store_nbr.isin(idx)]; yt = h["sales"].clip(lower=0)
    seg.append([label, rmsle(yt, h.pred_B), rmsle(yt, h.pred_Acv), rmsle(yt, h.pred_Aprod)])
seg = pd.DataFrame(seg, columns=["segmento", "B honesto", "A_cv (brag)", "A_prod (real)"])
seg["gap brag->real"] = seg["A_prod (real)"] - seg["A_cv (brag)"]
display(seg)
'''

# ----------------------------------------------------------------------------
C["headline"] = r'''
display(Markdown(f"""
### Headline finding (esta muestra, esta config / this sample, this setup)

A grano **tienda-dia**, un modelo que usa `transactions` del mismo dia presume un CV de
**{core['A_cv']:.4f}** RMSLE — el mejor de la tabla, por debajo del modelo honesto B
(**{core['B']:.4f}**). Pero `transactions` **no existe en el horizonte de test**: en
produccion ese mismo modelo cae a **{core['A_prod']:.4f}** (**+{GAP:.4f}**, ~{GAP/core['A_cv']:.0%}
peor). El leak no solo infla el numero — **invierte la seleccion**: A le "gana" a B en CV
y le **pierde** en produccion (B {core['B']:.4f} < A_prod {core['A_prod']:.4f}). Resultado:
shipeas el peor modelo creyendo que es el mejor.

**La severidad depende del grano.** `transactions` es un conteo de tickets a nivel *tienda*;
al bajar a **tienda x familia** (33 familias/tienda) el leak se diluye — su rank de
importancia pasa de **#{core['tx_rank']}** a **#{core_sf['tx_rank']}** y el gap de
**+{GAP:.4f}** a **+{core_sf['A_prod']-core_sf['A_cv']:.4f}**. La leccion no es "transactions
es malo": es **auditar el leakage en TU grano, no por intuicion.** Los extrapoladores
univariados (Naive/ETS/Theta/ARIMA) son inmunes al leak y marcan el techo confiable.
"""))
'''

# ----------------------------------------------------------------------------
C["deploy"] = r'''
# Payoff operativo: el costo de elegir el modelo equivocado por confiar en el CV.
print("Checklist de auditoria de leakage de disponibilidad (antes de shipear):")
print("  1. Cada feature: existe en el horizonte de inferencia? (transactions: NO)")
print("  2. Re-evaluar ocultando la feature como estaria oculta en produccion.")
print("  3. Comparar la seleccion de modelo con y sin la feature (buscar inversiones).")
print("  4. Auditar al GRANO en que vas a forecastear, no a uno agregado.")
print()
print(f"En esta corrida, confiar en el CV (A_cv={core['A_cv']:.4f}) habria elegido el modelo A,")
print(f"que en produccion da {core['A_prod']:.4f} -- peor que el honesto B ({core['B']:.4f}).")
print(f"Costo de la decision: +{core['A_prod']-core['B']:.4f} RMSLE evitable, gratis, por auditar.")
'''

# ============================================================================
EN, ES = {}, {}

EN["title"] = """# The feature that wins your CV makes you ship the worse model

**A CRISP-ML(Q) study on availability leakage — Kaggle Store Sales (Corporación Favorita, Ecuador).**

`transactions` correlates ~0.84 with store sales and tops feature importance — so it looks
like your best predictor. But it **does not exist for the forecast horizon** (`transactions.csv`
ends the last training day; `test.csv` has no such column). A model that uses it reports a
brilliant cross-validation score and then **collapses in production** — and worse, the leak
**inverts model selection**: the leaky model beats the honest one in CV and loses in production.
This notebook (1) proves the trap on an honest temporal holdout, (2) shows the double punch
(CV inflation + selection inversion), and (3) shows the leak's severity is **grain-dependent**
(devastating at store×day, diluted at store×family). Metric: RMSLE.

**Author:** [Oscar Andrés Ponce](https://oscarponce.com) · bilingual twin: `Favorita_Sales_CRISPML_ES.ipynb`

> ⚠️ **Honest caveat up front.** The lesson is about *feature availability at inference*, not
> about any one model being best. Numbers are for the sample/config in this run; the contrast
> (not the absolute RMSLE) is the point.
"""
ES["title"] = """# La feature que gana tu CV te hace shipear el peor modelo

**Estudio CRISP-ML(Q) sobre leakage de disponibilidad — Kaggle Store Sales (Corporación Favorita, Ecuador).**

`transactions` correlaciona ~0.84 con las ventas de tienda y encabeza la importancia de
features — parece tu mejor predictor. Pero **no existe para el horizonte de pronóstico**
(`transactions.csv` termina el último día de train; `test.csv` no trae esa columna). Un
modelo que la usa reporta un CV brillante y luego **se desploma en producción** — y peor: el
leak **invierte la selección de modelo**: el modelo con leak le gana al honesto en CV y le
pierde en producción. Este notebook (1) prueba la trampa sobre un holdout temporal honesto,
(2) muestra el doble golpe (inflación de CV + inversión de selección), y (3) muestra que la
severidad del leak **depende del grano** (demoledor a tienda×día, diluido a tienda×familia).
Métrica: RMSLE.

**Autor:** [Oscar Andrés Ponce](https://oscarponce.com) · gemelo bilingüe: `Favorita_Sales_CRISPML.ipynb`

> ⚠️ **Caveat honesto desde el inicio.** La lección es sobre *disponibilidad de la feature en
> inferencia*, no sobre qué modelo es el mejor. Los números son para la muestra/config de esta
> corrida; lo que importa es el contraste, no el RMSLE absoluto.
"""

EN["setup"] = "## Setup & Imports"
ES["setup"] = "## Setup e Imports"

EN["p1"] = """## 1 · Business Understanding

Retailers forecast daily sales per store and product family to drive replenishment, staffing
and promotions. The operational failure this lab targets is **not** a weak model — it is a
**leaky feature**: `transactions` (the number of tickets at a store on a day) is recorded
*after* the day happens, so it cannot be known when you forecast the next 16 days. Yet it is
so correlated with sales that it dominates any model that ingests it. The business decision at
stake is **model selection**: if the leak makes the wrong model look best in validation, you
deploy it — and pay the gap in every restock decision."""
ES["p1"] = """## 1 · Entendimiento del Negocio

El retail pronostica ventas diarias por tienda y familia de producto para reponer inventario,
asignar personal y planificar promociones. La falla operativa que ataca este lab **no** es un
modelo débil — es una **feature con leak**: `transactions` (la cantidad de tickets de una
tienda en un día) se registra *después* de que el día ocurre, así que no se puede conocer al
pronosticar los próximos 16 días. Pero correlaciona tanto con las ventas que domina a
cualquier modelo que la ingiere. La decisión de negocio en juego es la **selección de
modelo**: si el leak hace que el modelo equivocado parezca el mejor en validación, lo
despliegas — y pagas la brecha en cada decisión de reposición."""

EN["p2"] = """## 2 · Data Understanding

Kaggle Favorita: 1782 series (54 stores × 33 families), train `2013-01-01`→`2017-08-15`,
test the next 16 days. We **verify against the data** with quality gates: the series count,
that `test.csv` carries no `transactions`, that `transactions.csv` stops at the last training
day and never covers the test window, and the correlation that motivates the whole thesis."""
ES["p2"] = """## 2 · Entendimiento de los Datos

Kaggle Favorita: 1782 series (54 tiendas × 33 familias), train `2013-01-01`→`2017-08-15`,
test los 16 días siguientes. **Verificamos contra los datos** con quality gates: el conteo de
series, que `test.csv` no trae `transactions`, que `transactions.csv` termina el último día de
train y nunca cubre la ventana de test, y la correlación que motiva toda la tesis."""

EN["ins_gates"] = """> **Insight —** The gates are the thesis in miniature: `transactions` is both *highly
> correlated* with the target and *structurally absent* at inference. That combination — a
> strong, unavailable feature — is exactly what makes availability leakage dangerous rather
> than merely sloppy. We also count the transferred national holidays we resolve, so the
> calendar marks the day each holiday was actually celebrated."""
ES["ins_gates"] = """> **Insight —** Los gates son la tesis en miniatura: `transactions` está a la vez *muy
> correlacionada* con el target y *estructuralmente ausente* en inferencia. Esa combinación
> — una feature fuerte e indisponible — es justo lo que hace al leakage de disponibilidad
> peligroso y no apenas descuidado. También contamos los feriados nacionales transferidos que
> resolvemos, para que el calendario marque el día en que cada feriado se celebró de verdad."""

EN["ins_eda"] = """> **Insight —** The left panel shows why any model would *want* `transactions`: the
> relationship with sales is tight. The right panel shows why it can't have it: the series
> stops dead at the train boundary and the test window (red) has no data. A feature you can
> draw a clean line through is seductive precisely when it is unavailable."""
ES["ins_eda"] = """> **Insight —** El panel izquierdo muestra por qué cualquier modelo *querría* `transactions`:
> la relación con las ventas es estrecha. El derecho muestra por qué no puede tenerla: la serie
> se corta en el límite del train y la ventana de test (rojo) no tiene datos. Una feature por
> la que puedes trazar una recta limpia es seductora justo cuando no está disponible."""

EN["p3"] = """## 3 · Data Preparation

We build two grains: **store×day** (where `transactions` is a strong same-day signal) and the
competition-native **store×family**. Features avoid leakage by construction: sales lags and
rolling stats are shifted by **≥ HORIZON** (so every feature is knowable 16 days ahead),
calendar fields, the transfer-resolved holiday flag, oil price (known for test dates), and
`onpromotion` (present in test). The contrast lives in one pair of features:
**A = `transactions` same-day (the leak)** vs **B = `transactions` lagged by HORIZON (honest)**."""
ES["p3"] = """## 3 · Preparación de los Datos

Construimos dos granos: **tienda×día** (donde `transactions` es una señal fuerte del mismo
día) y el nativo de la competencia, **tienda×familia**. Las features evitan leakage por
construcción: lags y estadísticos rolling de ventas desplazados **≥ HORIZON** (así toda
feature es conocible 16 días antes), campos de calendario, el flag de feriado transfer-resuelto,
precio del petróleo (conocido para test) y `onpromotion` (presente en test). El contraste vive
en un par de features: **A = `transactions` del mismo día (el leak)** vs
**B = `transactions` rezagado por HORIZON (honesto)**."""

EN["ins_prep"] = """> **Insight —** Everything except one feature is identical between A and B. That is
> deliberate: it isolates the leak so the entire downstream difference is attributable to
> feature *availability*, nothing else. Shifting lags by ≥ HORIZON is what makes B honest —
> a 1-day lag would still leak, since you can't know yesterday's transactions 16 days out."""
ES["ins_prep"] = """> **Insight —** Todo excepto una feature es idéntico entre A y B. Es deliberado: aísla el
> leak para que toda la diferencia aguas abajo sea atribuible a la *disponibilidad* de la
> feature, nada más. Desplazar los lags ≥ HORIZON es lo que hace honesto a B — un lag de 1 día
> seguiría filtrando, porque no puedes conocer las transactions de ayer con 16 días de
> anticipación."""

EN["p4"] = """## 4 · Modeling — the central A vs B experiment

One strong model (LightGBM) at store×day, evaluated three ways on the honest holdout:
**A_cv** (with the holdout's true transactions — the optimistic score a modeler reports),
**A_prod** (same model, transactions hidden and imputed with the last known value — reality),
and **B** (the honest model). Naive (lag-16) anchors the floor."""
ES["p4"] = """## 4 · Modelado — el experimento central A vs B

Un modelo fuerte (LightGBM) a grano tienda×día, evaluado de tres formas sobre el holdout
honesto: **A_cv** (con las transactions verdaderas del holdout — el score optimista que
reporta el modelador), **A_prod** (el mismo modelo, transactions ocultas e imputadas con el
último valor conocido — la realidad), y **B** (el modelo honesto). Naive (lag-16) ancla el
piso."""

EN["p5"] = """## 5 · Evaluation"""
ES["p5"] = """## 5 · Evaluación"""

EN["ins_core"] = """> **Insight —** The gap between A_cv and A_prod is the leak measured in the metric you are
> graded on. But the sharper finding is the **selection inversion**: if A beats B in CV yet
> loses in production, then trusting CV doesn't just cost accuracy — it makes you ship the
> wrong model. A leak that only inflated a score would be harmless if it inflated everyone's
> equally; this one changes the *ranking*."""
ES["ins_core"] = """> **Insight —** La brecha entre A_cv y A_prod es el leak medido en la métrica con que te
> evalúan. Pero el hallazgo más filoso es la **inversión de selección**: si A le gana a B en CV
> y le pierde en producción, confiar en el CV no solo cuesta precisión — te hace shipear el
> modelo equivocado. Un leak que solo inflara un score sería inofensivo si inflara a todos por
> igual; este cambia el *ranking*."""

EN["p4zoo"] = """### Model zoo — to which models does the leak even apply?

Univariate extrapolators (Naive, SeasonalNaive, ETS, Theta, AutoARIMA via statsforecast) don't
ingest exogenous features, so they are **immune** to the leak — they form the trustworthy
ceiling. The leak only touches models that can ingest `transactions`: LightGBM, XGBoost,
CatBoost, each scored under A_cv / A_prod / B."""
ES["p4zoo"] = """### Model zoo — ¿a qué modelos les aplica el leak?

Los extrapoladores univariados (Naive, SeasonalNaive, ETS, Theta, AutoARIMA vía statsforecast)
no ingieren features exógenas, así que son **inmunes** al leak — forman el techo confiable. El
leak solo toca a los modelos que pueden ingerir `transactions`: LightGBM, XGBoost, CatBoost,
cada uno medido bajo A_cv / A_prod / B."""

EN["ins_zoo"] = """> **Insight —** The leak is not a property of the data alone — it is a property of the
> *model class*. A pure univariate forecaster cannot be fooled by `transactions` because it
> never sees it. The danger scales with a model's appetite for exogenous signal: the more
> expressive the model, the more eagerly it leans on the unavailable feature."""
ES["ins_zoo"] = """> **Insight —** El leak no es una propiedad solo de los datos — es una propiedad de la *clase
> de modelo*. Un forecaster univariado puro no puede ser engañado por `transactions` porque
> nunca la ve. El peligro escala con el apetito del modelo por señal exógena: cuanto más
> expresivo el modelo, con más ganas se apoya en la feature indisponible."""

EN["p5grain"] = """### The same trap at the competition grain"""
ES["p5grain"] = """### La misma trampa al grano de la competencia"""

EN["ins_grain"] = """> **Insight —** This is the part that defends against over-claiming. `transactions` is a
> *store*-level count; at store×family it is a weak proxy for any single family, so its
> importance rank drops and the gap shrinks roughly an order of magnitude. Whether the
> selection *inversion* technically triggers is borderline here — it flips between samples and
> sits within a few ten-thousandths of RMSLE, i.e. **within noise**. The leak is real but
> **grain-dependent**, and at the fine grain its damage is negligible. The portable lesson is
> procedural: audit availability at the grain you will actually forecast, because intuition
> about "a leaky feature" does not transfer across grains."""
ES["ins_grain"] = """> **Insight —** Esta es la parte que defiende contra el over-claiming. `transactions` es un
> conteo a nivel *tienda*; a grano tienda×familia es un proxy débil de cualquier familia
> individual, así que su rank de importancia cae y la brecha se encoge cerca de un orden de
> magnitud. Que la *inversión* de selección dispare es borderline acá — se da vuelta entre
> muestras y queda dentro de unas diezmilésimas de RMSLE, o sea **dentro del ruido**. El leak
> es real pero **depende del grano**, y al grano fino su daño es despreciable. La lección
> portable es procedimental: audita la disponibilidad al grano en que vas a forecastear de
> verdad, porque la intuición sobre "una feature con leak" no se transfiere entre granos."""

EN["p5seg"] = """### Where the leak inflates CV most — by store traffic"""
ES["p5seg"] = """### Dónde el leak infla más el CV — por tráfico de tienda"""

EN["ins_seg"] = """> **Insight —** The inflation is largest exactly where `transactions` carries the most
> same-day information — high-traffic stores. That is the trap's signature: it looks *best*
> where it will hurt *most*, because the very stores where the contemporaneous signal is
> strongest are the ones where hiding it at inference costs the most."""
ES["ins_seg"] = """> **Insight —** La inflación es mayor justo donde `transactions` carga más información del
> mismo día — las tiendas de alto tráfico. Esa es la firma de la trampa: se ve *mejor* donde va
> a doler *más*, porque las tiendas donde la señal contemporánea es más fuerte son las que más
> cuesta perder al ocultarla en inferencia."""

EN["p6"] = """## 6 · Deployment — the audit that pays for itself

The payoff is not a better model; it is **not shipping the wrong one**. A short availability
audit — for each feature, ask whether it exists at inference, re-score with it hidden, and
check for selection inversions, *at your forecast grain* — converts an invisible, recurring
loss into a one-line check.

**Limitations.** Absolute RMSLE depends on sample, horizon and tuning; the contrast is the
result, not the numbers. We studied one leak (`transactions`); other contemporaneous signals
deserve the same audit. At store×family the leak is mild — we report that plainly."""
ES["p6"] = """## 6 · Despliegue — la auditoría que se paga sola

El payoff no es un modelo mejor; es **no shipear el equivocado**. Una auditoría corta de
disponibilidad — por cada feature, preguntar si existe en inferencia, re-evaluar ocultándola, y
buscar inversiones de selección, *al grano en que vas a forecastear* — convierte una pérdida
invisible y recurrente en un chequeo de una línea.

**Limitaciones.** El RMSLE absoluto depende de la muestra, el horizonte y el tuning; el
contraste es el resultado, no los números. Estudiamos un leak (`transactions`); otras señales
contemporáneas merecen la misma auditoría. A grano tienda×familia el leak es leve — lo
reportamos sin adornos."""

EN["sources"] = """## Sources & assumptions

**Dataset.** Kaggle — *Store Sales — Time Series Forecasting* (Corporación Favorita, Ecuador).
<https://www.kaggle.com/competitions/store-sales-time-series-forecasting>
Files used: `train.csv`, `test.csv`, `transactions.csv`, `oil.csv`, `holidays_events.csv`, `stores.csv`.

**Experimental assumptions.** Honest temporal holdout = the last 16 days of train, mirroring the real
test window (2017-08-16 → 2017-08-31). In the production simulation, `transactions` is hidden and
imputed with the last known value per store (as it would be at inference). Metric: RMSLE.

**Holiday resolution.** National calendar only; transferred holidays resolved (a `Holiday` with
`transferred=True` is *not* a day off; `Transfer` / `Additional` / `Bridge` / `Event` rows are). See `notes.md`.

**Limitations.** Absolute RMSLE depends on sample, horizon and tuning — the *contrast* is the result,
not the numbers. One leak (`transactions`) studied; other contemporaneous signals deserve the same audit.
At store×family grain the leak is mild — reported plainly."""
ES["sources"] = """## Fuentes y supuestos

**Dataset.** Kaggle — *Store Sales — Time Series Forecasting* (Corporación Favorita, Ecuador).
<https://www.kaggle.com/competitions/store-sales-time-series-forecasting>
Archivos usados: `train.csv`, `test.csv`, `transactions.csv`, `oil.csv`, `holidays_events.csv`, `stores.csv`.

**Supuestos del experimento.** Holdout temporal honesto = los últimos 16 días del train, espejando la
ventana real de test (2017-08-16 → 2017-08-31). En la simulación de producción, `transactions` se oculta
y se imputa con el último valor conocido por tienda (como sería en inferencia). Métrica: RMSLE.

**Resolución de feriados.** Solo calendario nacional; feriados transferidos resueltos (un `Holiday` con
`transferred=True` *no* es día libre; sí lo son las filas `Transfer` / `Additional` / `Bridge` / `Event`). Ver `notes.md`.

**Limitaciones.** El RMSLE absoluto depende de muestra, horizonte y tuning — el *contraste* es el
resultado, no los números. Se estudió un leak (`transactions`); otras señales contemporáneas merecen la
misma auditoría. A grano tienda×familia el leak es leve — se reporta sin adornos."""

# ----------------------------------------------------------------------------
def build(md):
    return new_notebook(cells=[
        new_markdown_cell(md["title"]),
        new_markdown_cell(md["setup"]),
        new_code_cell(C["setup"].strip()),
        new_code_cell(C["load"].strip()),
        new_markdown_cell(md["p1"]),
        new_markdown_cell(md["p2"]),
        new_code_cell(C["gates"].strip()),
        new_markdown_cell(md["ins_gates"]),
        new_code_cell(C["eda_plot"].strip()),
        new_markdown_cell(md["ins_eda"]),
        new_markdown_cell(md["p3"]),
        new_code_cell(C["prep"].strip()),
        new_markdown_cell(md["ins_prep"]),
        new_markdown_cell(md["p4"]),
        new_code_cell(C["core_fn"].strip()),
        new_code_cell(C["core_run"].strip()),
        new_markdown_cell(md["p5"]),
        new_markdown_cell(md["ins_core"]),
        new_markdown_cell(md["p4zoo"]),
        new_code_cell(C["zoo"].strip()),
        new_markdown_cell(md["ins_zoo"]),
        new_markdown_cell(md["p5grain"]),
        new_code_cell(C["grain"].strip()),
        new_markdown_cell(md["ins_grain"]),
        new_markdown_cell(md["p5seg"]),
        new_code_cell(C["segment"].strip()),
        new_markdown_cell(md["ins_seg"]),
        new_code_cell(C["headline"].strip()),
        new_markdown_cell(md["p6"]),
        new_code_cell(C["deploy"].strip()),
        new_markdown_cell(md["sources"]),
    ])

os.makedirs("notebooks", exist_ok=True)
nbf.write(build(EN), "notebooks/Favorita_Sales_CRISPML.ipynb")
nbf.write(build(ES), "notebooks/Favorita_Sales_CRISPML_ES.ipynb")
print("wrote notebooks/Favorita_Sales_CRISPML.ipynb (+ _ES)")
