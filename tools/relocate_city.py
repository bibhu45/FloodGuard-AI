"""Move the synthetic 24-ward grid (and its DEM coordinate axes) to a new city centre. Idempotent.
Only coordinates shift: ward shapes, terrain values and drain data are unchanged (still SYNTHETIC)."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"
TARGET_LON = 85.8245          # grid centre longitude (Bhubaneswar)
TARGET_TOP_LAT = 20.400       # grid north edge: ~4 km south of the Mahanadi south bank (20.440 N, read off the basemap)
gj = json.load(open(D / "wards_SYNTHETIC.geojson")); pts = np.array([p for f in gj["features"] for p in f["geometry"]["coordinates"][0]])
cur_top, cur_lon = pts[:, 1].max(), (pts[:, 0].min() + pts[:, 0].max()) / 2
dlat, dlon = TARGET_TOP_LAT - cur_top, TARGET_LON - cur_lon
if abs(dlat) < 1e-6 and abs(dlon) < 1e-6: print("already at target"); sys.exit()
for f in gj["features"]: f["geometry"]["coordinates"] = [[[round(x + dlon, 6), round(y + dlat, 6)] for x, y in f["geometry"]["coordinates"][0]]]
json.dump(gj, open(D / "wards_SYNTHETIC.geojson", "w"))
t = pd.read_csv(D / "ward_terrain_summary_SYNTHETIC.csv"); t["centre_lat"] = (t.centre_lat + dlat).round(6); t["centre_lon"] = (t.centre_lon + dlon).round(6)
t.to_csv(D / "ward_terrain_summary_SYNTHETIC.csv", index=False)
z = dict(np.load(D / "synthetic_static_layers.npz")); z["lat"] = z["lat"] + dlat; z["lon"] = z["lon"] + dlon
np.savez_compressed(D / "synthetic_static_layers.npz", **z); print(f"shifted by dlat={dlat:.4f}, dlon={dlon:.4f}")
