"""Offline checks for the drainage engine (synthetic)."""
import pandas as pd
from drainage import *
w = pd.read_csv(WARD_TABLE).ward_id
for r in [1.2, 4, 6, 15]:
    wr = pd.DataFrame({"ward_id": w, "rain_mm_hr": r, "category": [category(r)] * 24}); d, s = predict_drains(wr)
    assert s["balance_error"] < 1e-6, "water balance broken"
    print(f"{r:>5} mm/hr", d.warning.value_counts().to_dict(), "| water balance OK")
wr = pd.DataFrame({"ward_id": w, "rain_mm_hr": [12 if i in (0, 1) else 1.0 for i in range(24)]}); wr["category"] = wr.rain_mm_hr.map(category)
d, _ = predict_drains(wr); loc = d[d.drain_type == "local"]
print("Ward W03 (dry) drains:", loc[loc.ward == "W03"].warning.tolist(), "| W01 (heavy):", loc[loc.ward == "W01"].warning.tolist())
