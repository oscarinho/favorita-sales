"""
Genera el parquet chico y commitable para la app Streamlit (grano tienda-día, el del leak fuerte).
Ejecuta UNA vez en ml-exp con los CSV de Kaggle en data/:
    /Users/oscarponce/miniconda3/envs/ml-exp/bin/python scripts/make_app_data.py
Deja: app/data/store_day.parquet  (~2 MB, commitable; la app le calcula features al cargar).
"""
import os
import numpy as np
import pandas as pd

DATA = "data"
tr  = pd.read_csv(f"{DATA}/train.csv", parse_dates=["date"])
tx  = pd.read_csv(f"{DATA}/transactions.csv", parse_dates=["date"])
oil = pd.read_csv(f"{DATA}/oil.csv", parse_dates=["date"])
hol = pd.read_csv(f"{DATA}/holidays_events.csv", parse_dates=["date"])

oil = oil.set_index("date").asfreq("D").ffill().reset_index()
nat = hol[hol.locale == "National"]
HD = set(nat.loc[((nat.type == "Holiday") & (~nat.transferred))
                 | (nat.type.isin(["Transfer", "Additional", "Bridge", "Event"])), "date"])

# Grano tienda-día (el del leak fuerte: transactions correlaciona ~0.84 con ventas de tienda)
sd = tr.groupby(["store_nbr", "date"], as_index=False).agg(
    sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
sd = sd.merge(tx, on=["store_nbr", "date"], how="left")
sd = sd.merge(oil, on="date", how="left")
sd["hol"] = sd["date"].isin(HD).astype(int)

sd = sd[["store_nbr", "date", "sales", "onpromotion", "transactions", "dcoilwtico", "hol"]]
os.makedirs("app/data", exist_ok=True)
sd.to_parquet("app/data/store_day.parquet", index=False)
print(f"OK -> app/data/store_day.parquet  filas={len(sd):,}  tiendas={sd.store_nbr.nunique()}  "
      f"rango={sd.date.min().date()}..{sd.date.max().date()}")
print(f"corr(sales, transactions) = {sd['sales'].corr(sd['transactions']):.3f}  (la trampa)")
