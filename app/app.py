"""
Availability Leakage — la feature que gana tu CV te hace shipear el peor modelo.
Demo interactiva (grano tienda-día, Favorita/Kaggle): muestra en vivo cómo `transactions`
infla el CV y luego colapsa en producción, invirtiendo la selección de modelo.

Datos: app/data/store_day.parquet (generado con scripts/make_app_data.py — commitable).
Run local:  streamlit run app/app.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import lightgbm as lgb

st.set_page_config(page_title="Availability Leakage — el ganador del CV que no deberías shipear",
                   page_icon="🪤", layout="wide")
RNG, HORIZON = 42, 16
GREEN, RED, GOLD, MUTE = "#5FB07A", "#D96B5F", "#C9A86A", "#9aa0aa"


@st.cache_data(show_spinner="Cargando datos…")
def load():
    here = Path(__file__).resolve()
    for c in [here.parent / "data" / "store_day.parquet",
              Path("app/data/store_day.parquet"),
              here.parent.parent / "app" / "data" / "store_day.parquet"]:
        if c.exists():
            return pd.read_parquet(c)
    st.error("Falta `app/data/store_day.parquet`. Ejecuta `python scripts/make_app_data.py` (en ml-exp, con los CSV de Kaggle).")
    st.stop()


def add_features(d):
    d = d.sort_values(["store_nbr", "date"]).copy()
    g = d.groupby("store_nbr", group_keys=False)
    for L in [HORIZON, HORIZON + 5, HORIZON + 12, 28, 35]:
        d[f"lag{L}"] = g["sales"].shift(L)
    sh = g["sales"].shift(HORIZON)
    d["rm28"] = sh.groupby(d["store_nbr"]).transform(lambda s: s.rolling(28, min_periods=7).mean())
    d["rs28"] = sh.groupby(d["store_nbr"]).transform(lambda s: s.rolling(28, min_periods=7).std())
    d["tx_lag16"] = g["transactions"].shift(HORIZON)
    dt = d["date"]
    d["dow"], d["day"], d["month"] = dt.dt.dayofweek, dt.dt.day, dt.dt.month
    d["woy"] = dt.dt.isocalendar().week.astype(int)
    d["payday"] = ((dt.dt.day == 15) | dt.dt.is_month_end).astype(int)
    cal = ["dow", "day", "month", "woy", "payday", "hol", "onpromotion", "dcoilwtico",
           "lag16", "lag21", "lag28", "lag35", "rm28", "rs28"]
    return d, cal


def rmsle(a, b):
    b = np.clip(b, 0, None)
    return float(np.sqrt(np.mean((np.log1p(a) - np.log1p(b)) ** 2)))


@st.cache_resource(show_spinner="Entrenando los modelos A (con leak) y B (honesto)…")
def run_experiment():
    d, cal = add_features(load())
    FA, FB = cal + ["transactions"], cal + ["tx_lag16"]
    cut = d["date"].max() - pd.Timedelta(days=HORIZON - 1)
    trn = d[d["date"] < cut].dropna(subset=["lag35"]).copy()
    hld = d[d["date"] >= cut].copy()
    y = np.log1p(trn["sales"].clip(lower=0)); yh = hld["sales"].clip(lower=0).values

    def fit(F):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                              subsample=.8, colsample_bytree=.8, random_state=RNG,
                              n_jobs=2, verbose=-1)
        m.fit(trn[F], y); return m

    import pandas as _pd
    tx = load()[["store_nbr", "date", "transactions"]]
    last = tx[tx.date < cut].sort_values("date").groupby("store_nbr").transactions.last()

    mA = fit(FA)
    pAcv = np.expm1(mA.predict(hld[FA]))
    hp = hld.copy(); hp["transactions"] = hp["store_nbr"].map(last)   # ocultar futuro
    pAprod = np.expm1(mA.predict(hp[FA]))
    mB = fit(FB); pB = np.expm1(mB.predict(hld[FB]))

    res = {"Naive (lag-16)": rmsle(yh, hld["lag16"].fillna(0)),
           "B — honesto": rmsle(yh, pB),
           "A_cv — el brag": rmsle(yh, pAcv),
           "A_prod — la realidad": rmsle(yh, pAprod)}
    imp = _pd.Series(mA.feature_importances_, index=FA).sort_values(ascending=False)
    txrank = list(imp.index).index("transactions") + 1
    return res, txrank, len(FA)


# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("### 🪤 Availability Leakage — el ganador del CV que no deberías shipear")
st.caption("`transactions` (tickets por tienda·día) correlaciona 0.84 con las ventas y lidera la importancia… "
           "pero **no existe cuando pronosticas el futuro**. Mira lo que pasa. "
           "Caso completo: [oscarponce.com/labs/availability-leakage](https://oscarponce.com/labs/availability-leakage)")

res, txrank, nfeat = run_experiment()

st.markdown("**Grano tienda-día** · holdout temporal = últimos 16 días (espeja el test real). "
            f"`transactions` quedó **#{txrank}/{nfeat}** en importancia del modelo A.")

mode = st.radio("Mira el modelo A (el que usa `transactions`) como lo verías en…",
                ["🧪 Validación cruzada (transactions visible)", "🚀 Producción (transactions oculto)"],
                horizontal=True)
a_label = "A_cv — el brag" if mode.startswith("🧪") else "A_prod — la realidad"
a_val = res[a_label]
b_val = res["B — honesto"]

c1, c2, c3 = st.columns(3)
c1.metric("Naive (lag-16)", f"{res['Naive (lag-16)']:.4f}", help="Baseline inmune al leak")
c2.metric("B — honesto", f"{b_val:.4f}", help="Solo features disponibles en inferencia")
c3.metric(f"A — {'CV' if mode.startswith('🧪') else 'Producción'}", f"{a_val:.4f}",
          delta=f"{a_val - b_val:+.4f} vs B", delta_color="inverse")

if mode.startswith("🧪"):
    st.success(f"En **CV**, A ({a_val:.4f}) parece **mejor** que B ({b_val:.4f}). Lo eliges. Lo despliegas. ✅")
else:
    st.error(f"En **producción**, A ({a_val:.4f}) es **peor** que B ({b_val:.4f}) — "
             f"y hasta un Naive/honesto le gana. El CV te hizo elegir el modelo equivocado. ❌")

# barras
order = ["Naive (lag-16)", "B — honesto", "A_cv — el brag", "A_prod — la realidad"]
colors = [MUTE, GREEN, GOLD, RED]
fig = go.Figure(go.Bar(x=order, y=[res[k] for k in order], marker_color=colors,
                       text=[f"{res[k]:.4f}" for k in order], textposition="outside"))
fig.add_hline(y=b_val, line_dash="dot", line_color=GREEN,
              annotation_text="B honesto", annotation_position="right")
fig.update_layout(height=360, margin=dict(t=40, b=20, l=10, r=10), plot_bgcolor="white",
                  paper_bgcolor="white", yaxis_title="RMSLE (menor = mejor)",
                  title="El mismo modelo A: brilla en CV, colapsa en producción")
st.plotly_chart(fig, use_container_width=True)

gap = res["A_prod — la realidad"] - res["A_cv — el brag"]
st.markdown(
    f"**El golpe:** confiar en el CV cuesta **+{gap:.4f} RMSLE** (≈{gap/res['A_cv — el brag']*100:.0f}% peor que lo reportado), "
    "evitable y gratis. El leak no infla un número — **te invierte la decisión**.")
st.info("Audita la disponibilidad **al grano en que pronosticas**: a tienda×familia este mismo leak casi desaparece "
        "(gap +0.007, rank #4). La pregunta por cada feature: *¿esto va a existir cuando pronostique?*")
