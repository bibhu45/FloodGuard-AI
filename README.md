# FloodGuard AI (prototype, SYNTHETIC data)
1. `pip install -r requirements.txt`
2. `python src/train_model.py`   (trains on data/gauge_weather_hourly_SYNTHETIC.csv; writes models/)
3. `streamlit run src/app.py`    (needs internet: fetches Open-Meteo forecasts per ward centre)

Design: hourly rain = f(temp, humidity, pressure, wind, hour, 3h pressure/humidity change, elevation).
The same 5 weather variables come from Open-Meteo (config.API_VARS). Split by year; log-target gradient boosting.
Limits: data and wards are synthetic (not real Bhubaneswar); the ward grid sits just south of the Mahanadi and all drains discharge into it; live real weather is applied to a model trained on simulated
weather, so output is a pipeline demo, not a forecast. Swap in real gauges + a real ward GeoJSON (keep a `ward_id`
property and update data/ward_terrain_*.csv) to make it meaningful.

## Drainage Prediction (synthetic prototype)
New tab "Drainage Prediction" in the app. Uses data/FloodGuard_Drain_Capacity_Synthetic.csv, data/FloodGuard_Drain_Connectivity_Synthetic.csv
and the provided DEM (data/synthetic_static_layers.npz). Logic: src/drainage.py (assumptions listed at the top of that file); UI: src/drain_ui.py.
Offline check: `python src/test_drainage.py`
