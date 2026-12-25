"""Offline check: do Moderate (orange) and Heavy (red) categories appear? Uses 2024 SYNTHETIC test gauge data, not live weather."""
import joblib, numpy as np, pandas as pd
from config import *
from features import build, FEATURES
assert category(1)=="Low" and category(2.5)=="Moderate" and category(10)=="Heavy"   # threshold logic
b = joblib.load(MODEL_FILE)
g = pd.read_csv(GAUGES).merge(pd.read_csv(STATIONS)[["station_id","elevation_m"]], on="station_id")
g = build(g); g = g[pd.to_datetime(g.time).dt.year == 2024]
g["pred"] = np.expm1(b["model"].predict(g[FEATURES])).clip(0); g["cat"] = g.pred.map(category)
print(g.cat.value_counts()); print("max predicted mm/hr:", round(g.pred.max(), 1))
print(g.sort_values("pred", ascending=False)[["time","station_id","rain_mm_per_hr","pred","cat"]].head(5).to_string(index=False))
