import numpy as np, pandas as pd
RAW = ["temp_c", "humidity_pct", "pressure_hpa", "wind_speed_ms", "wind_dir_deg"]
FEATURES = RAW + ["wind_sin", "wind_cos", "hour_sin", "hour_cos",
                  "dp_3h", "dh_3h", "elevation_m"]
def build(df, group="station_id"):
    """df: columns time, group, RAW..., elevation_m; hourly. Lags use only the past."""
    df = df.sort_values([group, "time"]).copy()
    t = pd.to_datetime(df["time"])
    df["wind_sin"] = np.sin(np.deg2rad(df["wind_dir_deg"])); df["wind_cos"] = np.cos(np.deg2rad(df["wind_dir_deg"]))
    df["hour_sin"] = np.sin(2*np.pi*t.dt.hour/24); df["hour_cos"] = np.cos(2*np.pi*t.dt.hour/24)
    g = df.groupby(group)
    df["dp_3h"] = df["pressure_hpa"] - g["pressure_hpa"].shift(3)
    df["dh_3h"] = df["humidity_pct"] - g["humidity_pct"].shift(3)
    return df
