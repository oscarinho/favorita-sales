"""Validacion del model zoo (tight) — favorita-sales, grano tienda-dia.

Clasicos univariados (statsforecast) = baselines INMUNES al leak -> marcan el techo
confiable. GBMs (LightGBM/XGBoost/CatBoost) = el contraste A vs B (solo los modelos que
ingieren exogenas pueden caer en el leak de `transactions`).

    /Users/oscarponce/miniconda3/envs/ml-exp/bin/python scripts/_validate_zoo.py
"""
import warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor
from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive, AutoETS, AutoTheta, AutoARIMA

RNG = 42
HORIZON = 16
DATA = "data"
t0 = time.time()

tr = pd.read_csv(f"{DATA}/train.csv", parse_dates=["date"])
tx = pd.read_csv(f"{DATA}/transactions.csv", parse_dates=["date"])
oil = pd.read_csv(f"{DATA}/oil.csv", parse_dates=["date"]).set_index("date").asfreq("D").ffill().reset_index()
hol = pd.read_csv(f"{DATA}/holidays_events.csv", parse_dates=["date"])
nat = hol[hol.locale == "National"]
HD = set(nat.loc[((nat.type == "Holiday") & (~nat.transferred))
                 | (nat.type.isin(["Transfer", "Additional", "Bridge", "Event"])), "date"])


def rmsle(a, b):
    b = np.clip(b, 0, None)
    return np.sqrt(np.mean((np.log1p(a) - np.log1p(b)) ** 2))


# -------------------------------------------------- store-day frame
sd = tr.groupby(["store_nbr", "date"], as_index=False).agg(
    sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
sd = sd.merge(tx, on=["store_nbr", "date"], how="left").merge(oil, on="date", how="left")
sd = sd.sort_values(["store_nbr", "date"])
cut = sd["date"].max() - pd.Timedelta(days=HORIZON - 1)

# -------------------------------------------------- GBM features (A vs B)
g = sd.groupby("store_nbr", group_keys=False)
for L in [HORIZON, HORIZON + 5, HORIZON + 12, 28, 35]:
    sd[f"lag{L}"] = g["sales"].shift(L)
shf = g["sales"].shift(HORIZON)
sd["rm28"] = shf.groupby(sd.store_nbr).transform(lambda s: s.rolling(28, min_periods=7).mean())
sd["rs28"] = shf.groupby(sd.store_nbr).transform(lambda s: s.rolling(28, min_periods=7).std())
sd["tx_lag16"] = g["transactions"].shift(HORIZON)
dt = sd["date"]
sd["dow"] = dt.dt.dayofweek; sd["day"] = dt.dt.day; sd["month"] = dt.dt.month
sd["woy"] = dt.dt.isocalendar().week.astype(int)
sd["payday"] = ((dt.dt.day == 15) | dt.dt.is_month_end).astype(int)
sd["hol"] = dt.isin(HD).astype(int)
CAL = ["dow", "day", "month", "woy", "payday", "hol", "onpromotion", "dcoilwtico",
       "lag16", "lag21", "lag28", "lag35", "rm28", "rs28"]
FA, FB = CAL + ["transactions"], CAL + ["tx_lag16"]

trn = sd[sd["date"] < cut].dropna(subset=["lag35"]).copy()
hld = sd[sd["date"] >= cut].copy()
y = np.log1p(trn["sales"].clip(lower=0)); yh = hld["sales"].clip(lower=0).values
last = tx[tx.date < cut].sort_values("date").groupby("store_nbr").transactions.last()
hld_prod = hld.copy(); hld_prod["transactions"] = hld_prod["store_nbr"].map(last)

GBMS = {
    "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                          subsample=.8, colsample_bytree=.8, random_state=RNG, n_jobs=4, verbose=-1),
    "XGBoost": lambda: xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                                        subsample=.8, colsample_bytree=.8, random_state=RNG, n_jobs=4, verbosity=0),
    "CatBoost": lambda: CatBoostRegressor(n_estimators=400, learning_rate=0.05, depth=6,
                                          random_state=RNG, verbose=0),
}
rows = []
for name, ctor in GBMS.items():
    mA = ctor().fit(trn[FA], y)
    acv = rmsle(yh, np.expm1(mA.predict(hld[FA])))
    apr = rmsle(yh, np.expm1(mA.predict(hld_prod[FA])))
    mB = ctor().fit(trn[FB], y)
    b = rmsle(yh, np.expm1(mB.predict(hld[FB])))
    rows.append((name, b, acv, apr))
    print(f"[gbm] {name:9s} B={b:.4f}  A_cv={acv:.4f}  A_prod={apr:.4f}  gap=+{apr-acv:.4f}  "
          f"inversion={(acv < b) and (apr > b)}")

# -------------------------------------------------- statsforecast classics (leak-immune)
sf_df = sd[["store_nbr", "date", "sales"]].rename(
    columns={"store_nbr": "unique_id", "date": "ds", "sales": "y"})
sf_tr = sf_df[sf_df["ds"] < cut]
models = [Naive(), SeasonalNaive(season_length=7), AutoETS(season_length=7),
          AutoTheta(season_length=7), AutoARIMA(season_length=7)]
sf = StatsForecast(models=models, freq="D", n_jobs=1)
fc = sf.forecast(df=sf_tr, h=HORIZON)
truth = sf_df[sf_df["ds"] >= cut].merge(fc, on=["unique_id", "ds"], how="left")
print()
for col in ["Naive", "SeasonalNaive", "AutoETS", "AutoTheta", "AutoARIMA"]:
    print(f"[classic] {col:14s} RMSLE={rmsle(truth['y'].values, truth[col].fillna(0).values):.4f}")

print(f"\n[done] {time.time()-t0:.1f}s")
