import json, pandas as pd, plotly.express as px, streamlit as st
from config import *
from predict import forecast_wards, load_wards

st.set_page_config("FloodGuard AI", "🌧️", layout="wide")
st.title(f"🌧️ FloodGuard AI — Area-wise Rainfall Prediction — {CITY_NAME}")
st.warning(f"PROTOTYPE trained on SYNTHETIC data for an imagined {CITY_NAME}-like city. Experimental output — NOT an official forecast or emergency warning.")
if not MODEL_FILE.exists(): st.error("No trained model. Run: python src/train_model.py"); st.stop()

from predict import manual_forecast, example_rows
@st.cache_data(ttl=1800, show_spinner="Fetching weather from Open-Meteo and predicting…")
def run(): return forecast_wards(24)
@st.cache_data
def examples(): return example_rows()
src = st.sidebar.radio("Weather input", ["Live (Open-Meteo)", "Manual entry"])
MANUAL = src.startswith("Manual")
if MANUAL:
    st.sidebar.caption("Enter weather conditions; the model predicts rain for every ward (wards differ by elevation).")
    ex = examples(); keys = ["temp_c", "humidity_pct", "pressure_hpa", "wind_speed_ms", "wind_dir_deg", "hour", "dp_3h", "dh_3h"]
    st.session_state.setdefault("temp_c", 28.0); st.session_state.setdefault("humidity_pct", 70.0)
    for k, d in zip(keys, [28.0, 70.0, 1008.0, 4.0, 250.0, 12, 0.0, 0.0]): st.session_state.setdefault(k, d)
    for name_, vals in ex.items():
        if st.sidebar.button(f"Load example: {name_}"):
            for k in keys: st.session_state[k] = float(vals[k]) if k != "hour" else int(vals[k])
    man = {"temp_c": st.sidebar.slider("Temperature (°C)", 20.0, 36.0, key="temp_c"),
           "humidity_pct": st.sidebar.slider("Humidity (%)", 30.0, 100.0, key="humidity_pct"),
           "pressure_hpa": st.sidebar.slider("Pressure (hPa)", 980.0, 1025.0, key="pressure_hpa"),
           "wind_speed_ms": st.sidebar.slider("Wind speed (m/s)", 0.0, 15.0, key="wind_speed_ms"),
           "wind_dir_deg": st.sidebar.slider("Wind direction (°)", 0.0, 360.0, key="wind_dir_deg"),
           "hour": st.sidebar.slider("Hour of day", 0, 23, key="hour"),
           "dp_3h": st.sidebar.slider("Pressure change over last 3 h (hPa)", -10.0, 10.0, key="dp_3h"),
           "dh_3h": st.sidebar.slider("Humidity change over last 3 h (%)", -30.0, 30.0, key="dh_3h")}
    df, wards = manual_forecast(man)
else:
    if st.sidebar.button("🔄 Refresh prediction"): st.cache_data.clear()
    try: df, wards = run()
    except Exception as e: st.error(f"Could not fetch weather inputs: {e}"); st.stop()

_, gj = load_wards()
name = dict(zip(wards.ward_id, [f["properties"].get("name", i) for i, f in zip(wards.ward_id, gj["features"])]))
H = 1 if MANUAL else st.sidebar.slider("Forecast hour (from now)", 1, 24, 3)
mode = "Rain at this hour" if MANUAL else st.sidebar.radio("Map shows", ["Rain at this hour", "Peak rain in next N hours"])
now = df[df.lead_h == H] if mode.startswith("Rain") else df[df.lead_h <= H].groupby("ward_id", as_index=False).rain_mm_hr.max()
now = now.assign(category=now.rain_mm_hr.map(category), name=now.ward_id.map(name))
st.sidebar.caption(f"Thresholds (mm/hr): Low < {LOW_MAX}, Moderate {LOW_MAX}–{MOD_MAX}, Heavy ≥ {MOD_MAX}")

tab_rain, tab_drain = st.tabs(["🌧️ Rainfall Prediction", "🚰 Drainage Prediction"])
with tab_rain:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast window", "manual scenario" if MANUAL else f"next {H} h"); c2.metric("Highest ward", name[now.loc[now.rain_mm_hr.idxmax(), "ward_id"]], f"{now.rain_mm_hr.max():.1f} mm/hr")
    for c, k in zip((c3, c4), ("Moderate", "Heavy")): c.metric(f"{k} wards", int((now.category == k).sum()), f"Low: {(now.category=='Low').sum()}" if k == "Moderate" else None)

    fig = px.choropleth_map(now, geojson=gj, locations="ward_id", featureidkey="properties.ward_id", color="category",
        color_discrete_map=COLORS, category_orders={"category": ["Low", "Moderate", "Heavy"]},
        hover_name="name", hover_data={"ward_id": False, "rain_mm_hr": ":.2f", "category": True}, map_style="carto-positron",
        center={"lat": wards.centre_lat.mean(), "lon": wards.centre_lon.mean()}, zoom=9.6, opacity=0.75, height=560,
        labels={"rain_mm_hr": "Predicted rain (mm/hr)", "category": "Intensity"})
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title="Rainfall")
    st.plotly_chart(fig, use_container_width=True)

    t1, t2, t3, t4 = st.tabs(["Trend", "Ward comparison", "Distribution", "Drainage stress (secondary)"])
    with t1:
      if MANUAL: st.info("Trend needs the live forecast; manual mode shows one scenario.")
      else:
          tr = df.groupby("time").rain_mm_hr.agg(mean="mean", max="max").reset_index().melt("time")
          st.plotly_chart(px.line(tr, x="time", y="value", color="variable", labels={"value": "mm/hr"}), use_container_width=True)
    with t2: st.plotly_chart(px.bar(now.sort_values("rain_mm_hr"), x="rain_mm_hr", y="name", color="category", color_discrete_map=COLORS, orientation="h", height=600), use_container_width=True)
    with t3: st.plotly_chart(px.histogram(df[df.lead_h <= H], x="rain_mm_hr", color="category", color_discrete_map=COLORS, nbins=40), use_container_width=True)
    with t4:
        st.caption("Indicative rainfall-related risk indicator only — NOT flood depth, NOT inundation extent. = heavier predicted rain × (built-up share + low-elevation rank + river presence).")
        w = wards.set_index("ward_id"); sus = 0.5*w.built_up_fraction + 0.3*(1 - w.mean_elevation_m.rank(pct=True)) + 0.2*(w.river_pixels > 0)
        k = now.set_index("ward_id").rain_mm_hr.clip(upper=25) / 25 * sus
        st.dataframe(k.rename("stress_0to1").round(2).sort_values(ascending=False).rename_axis("ward").reset_index().assign(name=lambda d: d.ward.map(name)), use_container_width=True)

    st.subheader("Ward detail")
    sel = st.selectbox("Ward", now.ward_id, format_func=lambda i: f"{i} – {name[i]}")
    d = df[df.ward_id == sel]; st.plotly_chart(px.bar(d, x="time", y="rain_mm_hr", color="category", color_discrete_map=COLORS, height=300), use_container_width=True)
    with st.expander("Model scores (synthetic test year 2024)"): st.json(json.load(open(REPORT_FILE)))

with tab_drain:
    from drain_ui import render
    render(now, wards, gj, name)
