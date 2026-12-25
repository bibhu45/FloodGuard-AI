from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
GAUGES = DATA / "gauge_weather_hourly_SYNTHETIC.csv"
STATIONS = DATA / "stations_SYNTHETIC.csv"
WARDS_GEOJSON = DATA / "wards_SYNTHETIC.geojson"   # swap for a real Bhubaneswar ward GeoJSON (keep ward_id)
WARD_TABLE = DATA / "ward_terrain_summary_SYNTHETIC.csv"
MODEL_FILE, REPORT_FILE = MODELS / "rain_model.joblib", MODELS / "metrics.json"

# Open-Meteo hourly variable -> training column. Every feature the model uses must be listed here.
API_VARS = {"temperature_2m": "temp_c", "relative_humidity_2m": "humidity_pct",
            "surface_pressure": "pressure_hpa", "wind_speed_10m": "wind_speed_ms",
            "wind_direction_10m": "wind_dir_deg"}
# Rain thresholds (mm/hr), project-defined, not official IMD categories
LOW_MAX, MOD_MAX = 2.5, 10.0
def category(mm):
    return "Low" if mm < LOW_MAX else ("Moderate" if mm < MOD_MAX else "Heavy")
COLORS = {"Low": "#2e9e5b", "Moderate": "#f28c28", "Heavy": "#d62d2d"}

# ---- Drainage (synthetic prototype) ----
DRAIN_CAP_CSV = DATA / "FloodGuard_Drain_Capacity_Synthetic.csv"
DRAIN_CONN_CSV = DATA / "FloodGuard_Drain_Connectivity_Synthetic.csv"
STATIC_LAYERS = DATA / "synthetic_static_layers.npz"     # DEM, slope, land cover, river mask (provided)

CITY_NAME = "Bhubaneswar"        # synthetic ward grid is placed here (see tools/relocate_city.py)
OUTFALL = "Mahanadi river"       # drains discharge here (the CSVs keep their internal ids SEA_OUT_xx / ARABIAN_SEA)
RIVER_SOUTH_BANK_LAT = 20.440    # Mahanadi south bank near Cuttack, read off the basemap (approximate, not survey data). No drain is drawn north of it.
