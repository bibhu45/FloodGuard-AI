# 🌧️ FloodGuard AI

**Area-wise rainfall prediction and drain-level overload warnings for Bhubaneswar**

🔗 **Live demo:** https://floodguard-ai-45.streamlit.app/

> ⚠️ **Prototype on synthetic data.** The training data, ward layout and drainage network are all synthetic. FloodGuard AI is **not** an official weather forecast or emergency warning, and the drainage results do **not** represent real Bhubaneswar infrastructure.

---

## What it does

FloodGuard AI turns a weather forecast into a map of where heavy rain is expected and which drains might overload.

1. **Rainfall prediction (main feature).** A machine learning model predicts hourly rainfall for 24 wards, using live weather from Open-Meteo. Each ward is coloured **green** (low), **orange** (moderate) or **red** (heavy) on an interactive map.
2. **Manual entry.** Enter temperature, humidity, pressure, wind and other values by hand to test what-if scenarios. One-click examples (dry, moderate, heavy rain) are included.
3. **Drainage prediction.** Ward rainfall becomes runoff, which is routed through a synthetic drainage network:
   `local drains → ward collectors → major drains → river outfalls → Mahanadi`.
   **Every drain gets its own warning** (green, orange or red), independent of its neighbours and of the rainfall colour.
4. **Charts and summaries.** Rainfall trend, ward comparison, intensity distribution, ward-wise drainage summary and drain-level details.

## How it works

### Rainfall model
- Trained on hourly gauge data (temperature, humidity, pressure, wind) from 15 synthetic stations, 2021 to 2024.
- Split **by year** to avoid leakage: train 2021–22, validation 2023, test 2024.
- Gradient-boosting regressor on a log-transformed target, because rain is heavy-tailed.
- Features: temperature, humidity, pressure, wind speed, wind direction, hour of day, 3-hour pressure and humidity change, and ward elevation.
- At run time the **same variables** come from the Open-Meteo API. If a variable is missing, the app reports an error and never fills in defaults.

**Test-year results (synthetic 2024 data):** MAE about 0.24 mm/hr (a constant-average guess scores about 0.49), RMSE about 0.68 and R² about 0.82. The model catches only part of the rainy hours of 2.5 mm/hr or more. See `models/metrics.json` for all scores.

| Category | Rain rate (mm/hr) |
|---|---|
| 🟢 Low | below 2.5 |
| 🟠 Moderate | 2.5 to 10 |
| 🔴 Heavy | 10 and above |

These thresholds are project-defined, not official IMD categories.

### Drainage engine
- **Network:** 24 wards × 4 local drains, 24 ward collectors, 6 major drains and 4 outfalls, taken from the two drainage CSV files. Every drain has a capacity of 100 m³/h.
- **Catchments:** each local drain covers one quarter of its ward. Land cover, elevation, slope and flow accumulation come from the provided DEM.
- **Runoff:** rain × service area × land-cover coefficient × (1 + gain × low-lying score).
- **Routing:** each drain's incoming flow is its own runoff plus the outflow of its upstream drains. A drain passes on at most its capacity, and the rest is surcharge, so no water is counted twice. A water-balance check runs in the app.
- **Warnings:** green below 70% of capacity, orange from 70% to 100%, red above 100%.
- Rainfall warnings and drain warnings are computed **separately**. Heavy rain does not automatically mean an overloaded drain.
- The assumptions (service area, coefficients, thresholds, capacity scaling) can be changed in the app.

## Tech stack
Python · scikit-learn · pandas · NumPy · Open-Meteo API · Plotly · Streamlit

## Project structure

```
floodguard_app/
├── src/
│   ├── app.py            # Streamlit app (Rainfall + Drainage tabs)
│   ├── drain_ui.py       # Drainage Prediction tab
│   ├── drainage.py       # Catchments, runoff, routing, warnings, map layout
│   ├── predict.py        # Forecast for wards (live and manual)
│   ├── weather.py        # Open-Meteo client
│   ├── features.py       # Model features
│   ├── train_model.py    # Trains and evaluates the rainfall model
│   ├── config.py         # Paths, thresholds, city settings
│   ├── test_warnings.py  # Offline check of rainfall categories
│   └── test_drainage.py  # Offline check of the drainage engine
├── data/                 # Synthetic gauge, ward, DEM and drainage files
├── models/               # Trained model and metrics
├── tools/relocate_city.py
├── requirements.txt
└── README.md
```

## Run it locally

Requires Python 3.10 or newer. Internet is needed for Live mode.

```bash
git clone https://github.com/bibhu45/FloodGuard-AI.git
cd FloodGuard-AI

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python src/train_model.py      # optional: a trained model is included
streamlit run src/app.py
```

The app opens at `http://localhost:8501`.

**Quick checks without the app:**
```bash
python src/test_warnings.py    # do orange and red categories appear?
python src/test_drainage.py    # drainage engine and water balance
```

**Demo tip:** in the sidebar choose **Manual entry** and click **Load example: Heavy rain hour** to see red wards and drains on any day.

## Data
All data is synthetic and every file is named accordingly.

| File | Content |
|---|---|
| `gauge_weather_hourly_SYNTHETIC.csv`, `stations_SYNTHETIC.csv` | Model training data |
| `wards_SYNTHETIC.geojson`, `ward_terrain_summary_SYNTHETIC.csv` | 24 synthetic ward polygons and terrain |
| `synthetic_static_layers.npz` | DEM, slope, land cover, river mask |
| `FloodGuard_Drain_Capacity_Synthetic.csv`, `FloodGuard_Drain_Connectivity_Synthetic.csv` | Drain capacities and connections |

The ward grid is placed over Bhubaneswar using `tools/relocate_city.py`, just south of the Mahanadi so that no drain is drawn on the river.

## Limitations
- **Synthetic data:** the scores show that the pipeline works, not how accurate it would be on real weather.
- **Mismatch with live weather:** the model learned from simulated weather but receives real Bhubaneswar forecasts, so treat the output as a demo.
- **Wards are not real:** they are 24 synthetic rectangles, not the municipal ward map.
- **Drain layout is schematic:** map lines follow the connectivity file and are not real routes.
- **Uniform 100 m³/h capacity:** collectors and major drains receive water from several drains, so they turn red in light rain. An option in the app scales their capacity.
- **River position is approximate:** the Mahanadi south bank is set by hand from a basemap.
- **No flood depth:** the output is a rainfall-related risk indicator, not inundation extent or water depth.

## Next steps
- Replace the synthetic data with real gauge, radar and satellite rainfall.
- Use real ward boundaries and the municipal drainage network.
- Add hydraulic modelling and flood-depth estimation.
- Add alerts through SMS or WhatsApp.

## Author
Built by **Bibhu**.

## License
Add a license of your choice, for example MIT.
