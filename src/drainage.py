"""Drain-level overload prediction on top of the ward rainfall forecast (SYNTHETIC prototype).

Chain: ward rain (mm/hr) -> DEM/land-cover catchment of each local drain -> runoff (m3/hr)
       -> route through connectivity CSV (local -> collector -> major -> sea outlet -> Mahanadi)
       -> utilisation = incoming / capacity -> Green / Orange / Red per drain.

PROTOTYPE ASSUMPTIONS (all adjustable in DrainParams; none are real Bhubaneswar measurements):
 * A real ward is ~40 km2, which would swamp a 100 m3/hr drain at any rain. So each local drain is given a
   notional SERVICE AREA (default 1.5 ha) instead of the full ward area.
 * Local drain D1..D4 = NW, NE, SW, SE quadrant of its ward. Land cover / elevation / slope / flow accumulation
   are area-weighted from the provided DEM pixels in that quadrant (no interpolation).
 * Runoff = rain x service_area x (1 - sea share) x land-cover coefficient x (1 + gain x low-lying score).
 * Ward_NN in the drain CSVs == ward WNN in the ward files.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import json, numpy as np, pandas as pd
from config import *

TIERS = ["local", "ward_collector", "major_drain", "sea_outlet"]
STATUS_ORDER = {"Green": 0, "Orange": 1, "Red": 2}

@dataclass(frozen=True)
class DrainParams:
    service_area_m2: float = 15000.0      # notional area served by one local drain
    c_builtup: float = 0.85               # runoff coefficients by land cover (prototype values)
    c_open: float = 0.35
    c_forest: float = 0.25
    lowlying_gain: float = 0.5            # extra run-on at the most low-lying catchment = +50 %
    collector_cap_mult: float = 1.0       # 1.0 = capacities exactly as in the CSV
    major_cap_mult: float = 1.0
    outlet_cap_mult: float = 1.0
    orange_at: float = 0.70               # utilisation >= this -> Orange
    red_above: float = 1.00               # utilisation >  this -> Red
    pass_excess_downstream: bool = False  # False: a drain passes on at most its capacity; the rest is surcharge

# ------------------------------------------------------------------ network
def ward_key(s):                          # "Ward_07" -> "W07"
    return f"W{int(str(s).split('_')[1]):02d}"

def load_network():
    for p in (DRAIN_CAP_CSV, DRAIN_CONN_CSV):
        if not p.exists(): raise FileNotFoundError(f"Missing drainage file: {p}")
    caps, conn = pd.read_csv(DRAIN_CAP_CSV), pd.read_csv(DRAIN_CONN_CSV)
    need = {"drain_id", "ward_id", "drain_type", "capacity_m3_per_hour", "downstream_drain_id"}
    if not need <= set(caps.columns): raise ValueError(f"Capacity CSV missing columns: {need - set(caps.columns)}")
    if not {"from_drain_id", "to_drain_id"} <= set(conn.columns): raise ValueError("Connectivity CSV needs from_drain_id,to_drain_id")
    if caps.drain_id.duplicated().any(): raise ValueError("Duplicate drain_id in capacity CSV")
    bad_t = set(caps.drain_type) - set(TIERS)
    if bad_t: raise ValueError(f"Unknown drain types: {bad_t}")
    if not (caps.capacity_m3_per_hour > 0).all(): raise ValueError("Capacity must be positive")
    ids, warns = set(caps.drain_id), []
    for c in ("from_drain_id", "to_drain_id"):
        unknown = set(conn[c]) - ids - {"ARABIAN_SEA"}
        if unknown: raise ValueError(f"Connectivity refers to unknown drains: {sorted(unknown)[:5]}")
    # capacity-CSV 'downstream' column vs connectivity CSV (connectivity is the source of truth)
    a = dict(zip(caps.drain_id, caps.downstream_drain_id)); b = conn.groupby("from_drain_id").to_drain_id.agg(list).to_dict()
    for d, down in a.items():
        if b.get(d) != [down]: warns.append(f"{d}: capacity file says '{down}', connectivity file says {b.get(d)}")
    # acyclic + every drain reaches the sea
    nxt = conn.groupby("from_drain_id").to_drain_id.agg(list).to_dict()
    for d in ids:
        seen, cur = set(), [d]
        while cur:
            x = cur.pop()
            if x == "ARABIAN_SEA": continue
            if x in seen and x == d: raise ValueError(f"Cycle in drainage network at {d}")
            seen.add(x); cur += nxt.get(x, [])
        if not any(n == "ARABIAN_SEA" or n in ids for n in nxt.get(d, [])): raise ValueError(f"{d} has no downstream connection")
    return caps, conn, warns

# ------------------------------------------------------------------ DEM catchments
def _inside(poly, y, x):                  # ray casting; poly = [(lon, lat), ...]
    p = np.asarray(poly); X, Y = p[:, 0], p[:, 1]; ins = np.zeros(x.shape, bool)
    for i in range(len(p) - 1):
        cond = ((Y[i] > y) != (Y[i+1] > y)) & (x < (X[i+1]-X[i]) * (y-Y[i]) / (Y[i+1]-Y[i] + 1e-12) + X[i])
        ins ^= cond
    return ins

def _flow_accumulation(elev, land):       # D8 on the provided DEM; sea cells are sinks; no pit filling
    n, m = elev.shape; acc = np.ones((n, m)); acc[~land] = 0
    for flat in np.argsort(-np.where(land, elev, -1).ravel()):
        i, j = divmod(flat, m)
        if not land[i, j]: continue
        best, tgt = 0.0, None
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0 or not (0 <= i+di < n and 0 <= j+dj < m): continue
                drop = (elev[i, j] - elev[i+di, j+dj]) / (1.414 if di and dj else 1.0)
                if drop > best: best, tgt = drop, (i+di, j+dj)
        if tgt: acc[tgt] += acc[i, j]
    return acc

@lru_cache(maxsize=1)
def build_catchments():
    if not STATIC_LAYERS.exists(): raise FileNotFoundError(f"Missing DEM file: {STATIC_LAYERS}")
    z = np.load(STATIC_LAYERS); elev, slope, lc, lat, lon = z["elevation_m"], z["slope_deg"], z["landcover"], z["lat"], z["lon"]
    acc = _flow_accumulation(elev, lc != 0)
    gj = json.load(open(WARDS_GEOJSON)); rows = []
    for ft in gj["features"]:
        wid, ring = ft["properties"]["ward_id"], ft["geometry"]["coordinates"][0]
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]; x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        xm, ym = (x0+x1)/2, (y0+y1)/2
        for k, (q, (ya, yb), (xa, xb)) in enumerate([("NW", (ym, y1), (x0, xm)), ("NE", (ym, y1), (xm, x1)),
                                                      ("SW", (y0, ym), (x0, xm)), ("SE", (y0, ym), (xm, x1))], 1):
            g = (np.arange(8) + .5) / 8; Y, X = np.meshgrid(ya + g*(yb-ya), xa + g*(xb-xa), indexing="ij"); Y, X = Y.ravel(), X.ravel()
            keep = _inside(ring, Y, X); Y, X = Y[keep], X[keep]
            I = np.abs(lat[None, :] - Y[:, None]).argmin(1); J = np.abs(lon[None, :] - X[:, None]).argmin(1)
            L = lc[I, J]; landm = L != 0
            rows.append(dict(drain_id=f"Ward_{int(wid[1:]):02d}_D{k}", ward=wid, quadrant=q, lat=(ya+yb)/2, lon=(xa+xb)/2,
                mean_elev_m=float(elev[I, J][landm].mean()) if landm.any() else np.nan,
                mean_slope_deg=float(slope[I, J][landm].mean()) if landm.any() else np.nan,
                log_accum=float(np.log1p(acc[I, J][landm]).mean()) if landm.any() else np.nan,
                sea_frac=float((~landm).mean()), builtup_frac=float((L == 1).mean()),
                open_frac=float((L == 2).mean()), forest_frac=float((L == 3).mean())))
    c = pd.DataFrame(rows)
    c["elev_rank"] = c.mean_elev_m.rank(pct=True); c["accum_rank"] = c.log_accum.rank(pct=True)
    # low-lying score 0..1: low elevation AND runoff-concentrating terrain (flow accumulation). Not proof of overload.
    c["lowlying_score"] = (0.5*(1 - c.elev_rank) + 0.5*c.accum_rank).fillna(0)
    c["low_lying"] = c.elev_rank <= 1/3
    return c

# ------------------------------------------------------------------ routing
def _route(nodes, edges, own, cap_eff, limited):
    order, indeg = [], {n: 0 for n in nodes}
    for f, t in edges:
        if t in indeg: indeg[t] += 1
    ready = [n for n, d in indeg.items() if d == 0]; out_edges = {}
    for f, t in edges: out_edges.setdefault(f, []).append(t)
    inflow = {n: own.get(n, 0.0) for n in nodes}; outflow, sea = {}, 0.0
    while ready:
        n = ready.pop(); order.append(n)
        outflow[n] = min(inflow[n], cap_eff[n]) if limited else inflow[n]
        for t in out_edges.get(n, []):
            share = outflow[n] / len(out_edges[n])
            if t == "ARABIAN_SEA": sea += share
            else:
                inflow[t] += share; indeg[t] -= 1
                if indeg[t] == 0: ready.append(t)
    if len(order) != len(nodes): raise ValueError("Drainage network has a cycle")
    return inflow, outflow, sea

def predict_drains(ward_rain, params=DrainParams()):
    """ward_rain: DataFrame[ward_id (W01..), rain_mm_hr, category]. Returns (drains_df, summary dict)."""
    caps, conn, warns = load_network(); catch = build_catchments().set_index("drain_id")
    wr = ward_rain.set_index("ward_id")
    missing = {ward_key(w) for w in caps.ward_id if w.startswith("Ward_")} - set(wr.index)
    if missing: raise ValueError(f"No rainfall prediction for wards: {sorted(missing)}")
    d = caps.copy(); d["ward"] = [ward_key(w) if w.startswith("Ward_") else None for w in d.ward_id]
    mult = d.drain_type.map({"local": 1.0, "ward_collector": params.collector_cap_mult, "major_drain": params.major_cap_mult, "sea_outlet": params.outlet_cap_mult})
    d["capacity_eff"] = d.capacity_m3_per_hour * mult
    cap_eff = dict(zip(d.drain_id, d.capacity_eff)); own = {}
    loc = d[d.drain_type == "local"].copy()
    c = catch.loc[loc.drain_id]
    coef = c.builtup_frac*params.c_builtup + c.open_frac*params.c_open + c.forest_frac*params.c_forest
    rain = wr.loc[loc.ward, "rain_mm_hr"].values
    runoff = rain/1000 * params.service_area_m2 * (1 - c.sea_frac.values) * coef.values * (1 + params.lowlying_gain*c.lowlying_score.values)
    own = dict(zip(loc.drain_id, runoff))
    nodes = list(d.drain_id); edges = list(zip(conn.from_drain_id, conn.to_drain_id))
    inflow, outflow, sea = _route(nodes, edges, own, cap_eff, limited=not params.pass_excess_downstream)
    demand, _, _ = _route(nodes, edges, own, cap_eff, limited=False)       # runoff generated upstream, ignoring capacity
    d["rain_mm_hr"] = d.ward.map(wr.rain_mm_hr); d["ward_rain_category"] = d.ward.map(wr.category)
    d["own_runoff_m3h"] = d.drain_id.map(own).fillna(0.0)
    d["incoming_m3h"] = d.drain_id.map(inflow); d["upstream_demand_m3h"] = d.drain_id.map(demand)
    d["outflow_m3h"] = d.drain_id.map(outflow); d["surcharge_m3h"] = (d.incoming_m3h - d.outflow_m3h).clip(lower=0)
    d["utilisation_pct"] = 100 * d.incoming_m3h / d.capacity_eff
    u = d.incoming_m3h / d.capacity_eff
    d["warning"] = np.select([u > params.red_above + 1e-9, u >= params.orange_at - 1e-9], ["Red", "Orange"], "Green")
    ups = conn.groupby("to_drain_id").from_drain_id.agg(lambda s: ", ".join(sorted(s)))
    d["upstream_drains"] = d.drain_id.map(ups).fillna("—"); d["downstream"] = d.drain_id.map(dict(zip(conn.from_drain_id, conn.to_drain_id)))
    d = d.merge(catch[["quadrant", "mean_elev_m", "mean_slope_deg", "lowlying_score", "low_lying"]], left_on="drain_id", right_index=True, how="left")
    d["rain_warning_zone"] = d.ward_rain_category.isin(["Moderate", "Heavy"])
    d["affected_low_lying"] = (d.drain_type == "local") & d.low_lying.fillna(False) & d.rain_warning_zone & (d.warning != "Green")
    gen = sum(own.values()); lost = float(d.surcharge_m3h.sum())
    summ = dict(generated_m3h=gen, to_sea_m3h=sea, surcharge_m3h=lost, balance_error=abs(gen - sea - lost) if not params.pass_excess_downstream else abs(gen - sea),
                network_warnings=warns)
    return d, summ

def ward_summary(d, ward_rain):
    loc = d[d.drain_type == "local"]
    t = loc.groupby("ward").warning.value_counts().unstack(fill_value=0).reindex(columns=["Green", "Orange", "Red"], fill_value=0)
    t.columns = [f"local_{c.lower()}" for c in t.columns]
    col = d[d.drain_type == "ward_collector"].set_index("ward")
    t["collector"] = col.warning; t["collector_util_pct"] = col.utilisation_pct.round(0)
    allw = d[d.ward.notna()].groupby("ward").warning.agg(lambda s: max(s, key=STATUS_ORDER.get))
    t["worst_drain"] = allw
    return t.join(ward_rain.set_index("ward_id")[["rain_mm_hr", "category"]]).reset_index().rename(columns={"index": "ward", "ward": "ward"})

# ------------------------------------------------------------------ map geometry (schematic street-grid layout)
@lru_cache(maxsize=1)
def layout():
    """drain_id -> polyline [(lat, lon), ...]. Orthogonal street-grid schematic that follows the connectivity CSV:
    local drain -> ward-centre node -> collector runs east to its column's trunk -> major trunk runs NORTH along the column
    boundary to a header line -> outfall at the Mahanadi south bank. Nothing is drawn on or north of the river
    (config.RIVER_SOUTH_BANK_LAT). Schematic, not real routes."""
    caps, conn, _ = load_network(); gj = json.load(open(WARDS_GEOJSON)); catch = build_catchments().set_index("drain_id")
    box = {}
    for ft in gj["features"]:
        r = np.array(ft["geometry"]["coordinates"][0]); box[ft["properties"]["ward_id"]] = (r[:, 0].min(), r[:, 0].max(), r[:, 1].min(), r[:, 1].max())
    y_top = max(b[3] for b in box.values()); paths = {}
    if y_top >= RIVER_SOUTH_BANK_LAT - 0.02: raise ValueError("Ward grid is too close to / overlaps the river; run tools/relocate_city.py")
    for r in caps[caps.drain_type == "local"].itertuples():
        x0, x1, y0, y1 = box[ward_key(r.ward_id)]; xc, yc, w, h = (x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0
        q = catch.loc[r.drain_id, "quadrant"]; sx = -1 if q in ("NW", "SW") else 1; sy = 1 if q in ("NW", "NE") else -1
        ya = yc + sy*0.12*h; jx = xc + sx*0.05*w
        paths[r.drain_id] = [(yc + sy*0.34*h, xc + sx*0.38*w), (ya, xc + sx*0.38*w), (ya, jx), (yc, jx), (yc, xc)]
    kids = conn.groupby("to_drain_id").from_drain_id.agg(list); trunk = {}
    for r in caps[caps.drain_type == "ward_collector"].itertuples():
        x0, x1, y0, y1 = box[ward_key(r.ward_id)]; yc = (y0+y1)/2
        paths[r.drain_id] = [(yc, (x0+x1)/2), (yc, x1)]; trunk[r.drain_id] = (x1, yc)
    y_out = RIVER_SOUTH_BANK_LAT - 0.010                                 # outfall points sit just south of the bank
    for j, o in enumerate(sorted(caps[caps.drain_type == "sea_outlet"].drain_id)):
        mj_list = sorted(kids[o]); xo = trunk[kids[mj_list[0]][0]][0]      # outlet above the first feeding trunk
        paths[o] = [(y_out, xo), (y_out + 0.004, xo)]                      # short stub; ends before the river bank
        for m, mj in enumerate(mj_list):
            pts = [trunk[c] for c in kids[mj]]; xT = pts[0][0]; yl = y_top + 0.010 + 0.005*j + 0.003*m
            paths[mj] = [(min(p[1] for p in pts), xT), (yl, xT), (yl, xo), (y_out, xo)]
    out = {k: [p for i, p in enumerate(v) if i == 0 or p != v[i-1]] for k, v in paths.items()}
    assert max(p[0] for v in out.values() for p in v) < RIVER_SOUTH_BANK_LAT, "a drain would be drawn on the river"
    return out
