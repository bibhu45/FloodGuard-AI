"""Open-Meteo client. Fetches ONLY the variables the model was trained on (config.API_VARS)."""
import requests, pandas as pd
from config import API_VARS
URL = "https://api.open-meteo.com/v1/forecast"

def fetch(lats, lons, past_days=1, forecast_days=2):
    r = requests.get(URL, timeout=30, params={
        "latitude": ",".join(f"{x:.4f}" for x in lats), "longitude": ",".join(f"{x:.4f}" for x in lons),
        "hourly": ",".join(API_VARS), "wind_speed_unit": "ms", "timezone": "Asia/Kolkata",
        "past_days": past_days, "forecast_days": forecast_days})
    r.raise_for_status()
    js = r.json(); js = js if isinstance(js, list) else [js]
    out = []
    for i, loc in enumerate(js):
        h = loc["hourly"]
        missing = [v for v in API_VARS if v not in h]
        if missing: raise RuntimeError(f"API did not return required variables: {missing}")
        d = pd.DataFrame({"time": h["time"], **{API_VARS[v]: h[v] for v in API_VARS}})
        d["loc_idx"] = i; out.append(d)
    return pd.concat(out, ignore_index=True)       # nulls stay NaN; the model handles NaN (it saw ~2% in training)
