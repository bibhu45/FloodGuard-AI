"""Train hourly rain regressor on the provided gauge data. Split by year: train 2021-22, val 2023, test 2024."""
import json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import *
from features import build, FEATURES

def main():
    g = pd.read_csv(GAUGES).merge(pd.read_csv(STATIONS)[["station_id", "elevation_m"]], on="station_id")
    g = build(g); g["year"] = pd.to_datetime(g["time"]).dt.year
    g = g.dropna(subset=["rain_mm_per_hr"])                       # target must be observed; feature NaNs handled by the model
    tr, va, te = g[g.year <= 2022], g[g.year == 2023], g[g.year == 2024]
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=60,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=25, random_state=42)
    m.fit(tr[FEATURES], np.log1p(tr.rain_mm_per_hr))             # log target: rain is heavy-tailed
    pred = lambda d: np.expm1(m.predict(d[FEATURES])).clip(0)
    rep = {"note": "Trained on SYNTHETIC gauge data; scores show the pipeline works, not real-world skill.", "features": FEATURES}
    for name, d in [("val_2023", va), ("test_2024", te)]:
        p, y = pred(d), d.rain_mm_per_hr.values
        hv, ph = y >= 2.5, p >= 2.5
        rep[name] = {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** .5, "R2": r2_score(y, p),
                     "MAE_climatology_baseline": mean_absolute_error(y, np.full_like(y, tr.rain_mm_per_hr.mean())),
                     "category_accuracy": float(np.mean([a == b for a, b in zip(map(category, y), map(category, p))])),
                     "POD_>=2.5": float((hv & ph).sum() / max(hv.sum(), 1)), "FAR_>=2.5": float((~hv & ph).sum() / max(ph.sum(), 1)),
                     "n": int(len(d))}
    base = rep["test_2024"]["MAE"]; imp = {}
    for f in FEATURES:
        s = te[FEATURES].copy(); s[f] = s[f].sample(frac=1, random_state=0).values
        imp[f] = round(mean_absolute_error(te.rain_mm_per_hr, np.expm1(m.predict(s)).clip(0)) - base, 4)
    rep["permutation_importance_MAE_increase"] = imp
    MODELS.mkdir(exist_ok=True); joblib.dump({"model": m, "features": FEATURES}, MODEL_FILE)
    json.dump(rep, open(REPORT_FILE, "w"), indent=2, default=float); print(json.dumps(rep, indent=2, default=float))
if __name__ == "__main__": main()
