import json, joblib, numpy as np, pandas as pd
from config import *
from features import build
from weather import fetch

def load_wards():
    t = pd.read_csv(WARD_TABLE); gj = json.load(open(WARDS_GEOJSON)); return t, gj

def forecast_wards(hours=24, raw=None):
    """raw: optional pre-fetched weather frame (loc_idx, time, RAW cols) - used for offline tests only."""
    bundle = joblib.load(MODEL_FILE); m = bundle["model"]; feats = bundle["features"]
    w, _ = load_wards()
    if raw is None: raw = fetch(w.centre_lat.tolist(), w.centre_lon.tolist())
    raw = raw.merge(w[["ward_id", "mean_elevation_m"]].reset_index().rename(columns={"index": "loc_idx", "mean_elevation_m": "elevation_m"}), on="loc_idx")
    f = build(raw, group="ward_id")
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).floor("h")
    f = f[(pd.to_datetime(f.time) > now) & (pd.to_datetime(f.time) <= now + pd.Timedelta(hours=hours))].copy()
    f["rain_mm_hr"] = np.expm1(m.predict(f[feats])).clip(0)
    f["category"] = f.rain_mm_hr.map(category); f["time"] = pd.to_datetime(f.time)
    f["lead_h"] = ((f.time - now) / pd.Timedelta(hours=1)).astype(int)
    return f[["ward_id", "time", "lead_h", "rain_mm_hr", "category"]], w

def manual_forecast(v):
    """v: dict of the model's raw inputs entered by the user (same for every ward; elevation comes from each ward)."""
    m = joblib.load(MODEL_FILE)["model"]; w, _ = load_wards()
    f = pd.DataFrame({"ward_id": w.ward_id, "elevation_m": w.mean_elevation_m.values})
    for k in ["temp_c", "humidity_pct", "pressure_hpa", "wind_speed_ms", "wind_dir_deg"]: f[k] = v[k]
    f["wind_sin"], f["wind_cos"] = np.sin(np.deg2rad(v["wind_dir_deg"])), np.cos(np.deg2rad(v["wind_dir_deg"]))
    f["hour_sin"], f["hour_cos"] = np.sin(2*np.pi*v["hour"]/24), np.cos(2*np.pi*v["hour"]/24)
    f["dp_3h"], f["dh_3h"] = v["dp_3h"], v["dh_3h"]
    from features import FEATURES
    f["rain_mm_hr"] = np.expm1(m.predict(f[FEATURES])).clip(0); f["category"] = f.rain_mm_hr.map(category)
    f["lead_h"] = 1; f["time"] = pd.Timestamp.now().floor("h")
    return f[["ward_id", "time", "lead_h", "rain_mm_hr", "category"]], w

def example_rows():
    """Real rows from the 2024 synthetic test gauges, used as one-click example inputs."""
    from features import build
    g = pd.read_csv(GAUGES).merge(pd.read_csv(STATIONS)[["station_id", "elevation_m"]], on="station_id")
    g = build(g).dropna(); g = g[g.time >= "2024-01-01"]; g["hour"] = pd.to_datetime(g.time).dt.hour
    pick = lambda target: g.iloc[(g.rain_mm_per_hr - target).abs().argsort().iloc[0]]
    cols = ["temp_c", "humidity_pct", "pressure_hpa", "wind_speed_ms", "wind_dir_deg", "hour", "dp_3h", "dh_3h"]
    return {"Dry hour": pick(0.0)[cols].to_dict(), "Moderate rain hour": pick(5.0)[cols].to_dict(), "Heavy rain hour": pick(30.0)[cols].to_dict()}
