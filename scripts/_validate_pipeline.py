"""Validacion de pipeline — favorita-sales (CRISP-ML(Q)).

TESIS: "La feature que gana tu CV te hace shipear el peor modelo."
`transactions` (grano tienda x fecha) es una covariable CONTEMPORANEA que correlaciona
~0.84 con las ventas de tienda, pero NO existe para el horizonte de test
(transactions.csv termina el 2017-08-15). Es la trampa #1 de forecasting.

Experimento central A vs B sobre un holdout temporal honesto (ultimos HORIZON dias del
train, espejando el test real 2017-08-16..31):
  - A_cv   : modelo con transactions del MISMO dia, evaluado con true transactions en el
             holdout -> el CV optimista que reporta el modelador ingenuo (el "brag").
  - A_prod : el MISMO modelo A, pero en el holdout se oculta transactions como estaria
             oculto en produccion (imputado con el ultimo valor conocido por tienda).
  - B      : modelo honesto, solo features disponibles en inferencia.
  - Naive  : baseline inmune al leak.

El golpe doble:
  (1) gap = RMSLE(A_prod) - RMSLE(A_cv): el leak infla el CV.
  (2) INVERSION DE SELECCION: en CV, A < B (A parece mejor); en produccion, A_prod > B
      (A es peor). El leak no miente un numero — te hace elegir el modelo equivocado.

Y la severidad DEPENDE DEL GRANO: demoledor a tienda-dia (transactions rank #1),
diluido a tienda x familia (rank ~#6). Auditar leakage en TU grano, no por intuicion.

Iterar en muestra. Correr full solo con OK explicito.
    /Users/oscarponce/miniconda3/envs/ml-exp/bin/python scripts/_validate_pipeline.py
"""
import warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import lightgbm as lgb

RNG = 42
N_SERIES = 200      # para el grano tienda x familia. None = las 1782 series (full; preguntar antes)
HORIZON = 16        # dias del test real
DATA = "data"

t0 = time.time()
tr = pd.read_csv(f"{DATA}/train.csv", parse_dates=["date"])
stores = pd.read_csv(f"{DATA}/stores.csv")
tx = pd.read_csv(f"{DATA}/transactions.csv", parse_dates=["date"])
oil = pd.read_csv(f"{DATA}/oil.csv", parse_dates=["date"])
hol = pd.read_csv(f"{DATA}/holidays_events.csv", parse_dates=["date"])

# -------------------------------------------------- quality gates
assert tr.date.min() == pd.Timestamp("2013-01-01") and tr.date.max() == pd.Timestamp("2017-08-15")
assert "transactions" not in pd.read_csv(f"{DATA}/test.csv", nrows=1).columns
assert tx.date.max() == tr.date.max(), "transactions no cubre test (esa es la tesis)"
assert tr.groupby(["store_nbr", "family"]).ngroups == 1782

oil = oil.set_index("date").asfreq("D").ffill().reset_index()
# calendario nacional transfer-resuelto (la trampa de calendario que SI resolvemos)
nat = hol[hol.locale == "National"]
HD = set(nat.loc[((nat.type == "Holiday") & (~nat.transferred))
                 | (nat.type.isin(["Transfer", "Additional", "Bridge", "Event"])), "date"])


def rmsle(a, b):
    b = np.clip(b, 0, None)
    return np.sqrt(np.mean((np.log1p(a) - np.log1p(b)) ** 2))


def add_features(d, gcols, extra_cat):
    """lags >= HORIZON, rolling shift>=HORIZON, calendario, transactions A y B."""
    d = d.sort_values(gcols + ["date"]).copy()
    g = d.groupby(gcols, group_keys=False)
    for L in [HORIZON, HORIZON + 5, HORIZON + 12, 28, 35]:
        d[f"lag{L}"] = g["sales"].shift(L)
    sh = g["sales"].shift(HORIZON)
    idx = [d[c] for c in gcols]
    d["rm28"] = sh.groupby(idx).transform(lambda s: s.rolling(28, min_periods=7).mean())
    d["rs28"] = sh.groupby(idx).transform(lambda s: s.rolling(28, min_periods=7).std())
    d["tx_lag16"] = g["transactions"].shift(HORIZON)
    dt = d["date"]
    d["dow"] = dt.dt.dayofweek; d["day"] = dt.dt.day; d["month"] = dt.dt.month
    d["woy"] = dt.dt.isocalendar().week.astype(int)
    d["payday"] = ((dt.dt.day == 15) | dt.dt.is_month_end).astype(int)
    d["hol"] = dt.isin(HD).astype(int)
    cal = ["dow", "day", "month", "woy", "payday", "hol", "onpromotion", "dcoilwtico",
           "lag16", "lag21", "lag28", "lag35", "rm28", "rs28"] + extra_cat
    return d, cal


def experiment(d, cal, label):
    FA, FB = cal + ["transactions"], cal + ["tx_lag16"]
    cut = d["date"].max() - pd.Timedelta(days=HORIZON - 1)
    trn = d[d["date"] < cut].dropna(subset=["lag35"]).copy()
    hld = d[d["date"] >= cut].copy()
    y = np.log1p(trn["sales"].clip(lower=0)); yh = hld["sales"].clip(lower=0).values

    def fit(F):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                              subsample=.8, colsample_bytree=.8, random_state=RNG,
                              n_jobs=4, verbose=-1)
        m.fit(trn[F], y); return m

    mA = fit(FA)
    pAcv = np.expm1(mA.predict(hld[FA]))
    hp = hld.copy()
    last = tx[tx.date < cut].sort_values("date").groupby("store_nbr").transactions.last()
    hp["transactions"] = hp["store_nbr"].map(last)            # ocultar futuro -> ultimo conocido
    pAprod = np.expm1(mA.predict(hp[FA]))
    mB = fit(FB); pB = np.expm1(mB.predict(hld[FB]))

    r = {"Naive(lag16)": rmsle(yh, hld["lag16"].fillna(0)),
         "B honesto": rmsle(yh, pB),
         "A_cv (brag)": rmsle(yh, pAcv),
         "A_prod (real)": rmsle(yh, pAprod)}
    imp = pd.Series(mA.feature_importances_, index=FA).sort_values(ascending=False)
    txrank = list(imp.index).index("transactions") + 1
    print(f"\n=== {label} | holdout {hld.date.min().date()}->{hld.date.max().date()} ===")
    for k, v in r.items():
        print(f"  {k:16s} {v:.4f}")
    print(f"  gap brag->real : +{r['A_prod (real)'] - r['A_cv (brag)']:.4f}")
    inv = (r["A_cv (brag)"] < r["B honesto"]) and (r["A_prod (real)"] > r["B honesto"])
    print(f"  inversion de seleccion (A gana CV pero pierde en prod): {inv}")
    print(f"  transactions rank en importancia: {txrank}/{len(FA)}")
    return r, txrank


# -------------------------------------------------- grano 1: tienda-dia (leak fuerte)
sd = tr.groupby(["store_nbr", "date"], as_index=False).agg(
    sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
sd = sd.merge(tx, on=["store_nbr", "date"], how="left").merge(oil, on="date", how="left")
print(f"[gate] corr(sales_tienda, transactions) = {sd['sales'].corr(sd['transactions']):.3f}")
sd, cal_sd = add_features(sd, ["store_nbr"], [])
experiment(sd, cal_sd, "GRANO TIENDA-DIA")

# -------------------------------------------------- grano 2: tienda x familia (leak diluido)
keys = tr[["store_nbr", "family"]].drop_duplicates().sample(N_SERIES, random_state=RNG)
sf = tr.merge(keys, on=["store_nbr", "family"]).merge(tx, on=["store_nbr", "date"], how="left")
sf = sf.merge(oil, on="date", how="left")
sf["family_code"] = sf["family"].astype("category").cat.codes
sf, cal_sf = add_features(sf, ["store_nbr", "family"], ["family_code"])
experiment(sf, cal_sf, f"GRANO TIENDA x FAMILIA ({N_SERIES} series)")

print(f"\n[done] {time.time()-t0:.1f}s")
