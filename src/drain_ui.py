"""Streamlit 'Drainage Prediction' section (synthetic prototype)."""
import plotly.graph_objects as go, plotly.express as px, streamlit as st, pandas as pd
from dataclasses import replace
from config import COLORS, CITY_NAME, OUTFALL
from drainage import DrainParams, predict_drains, ward_summary, layout, TIERS

LINE = {"Green": "#00a651", "Orange": "#ff7a00", "Red": "#e60000"}
WIDTH = {"local": 2.5, "ward_collector": 4, "major_drain": 6, "sea_outlet": 7}
TIER_LABEL = {"local": "Local drains", "ward_collector": "Ward collectors", "major_drain": "Major drains", "sea_outlet": "River outfalls"}

def render(now, wards, gj, name):
    st.info(f"🧪 SYNTHETIC PROTOTYPE SIMULATION — the drainage network, capacities and warnings are not verified real-world {CITY_NAME} infrastructure.")
    with st.expander("Drainage assumptions (all adjustable)", expanded=False):
        a, b, c = st.columns(3)
        area = a.number_input("Service area per local drain (m²)", 1000, 100000, 15000, 1000)
        gain = a.slider("Low-lying run-on gain", 0.0, 2.0, 0.5, 0.1)
        orange = b.slider("Orange from (% capacity)", 30, 100, 70, 5) / 100
        red = b.slider("Red above (% capacity)", 80, 200, 100, 5) / 100
        excess = b.checkbox("Pass excess water downstream (otherwise drains pass at most their capacity)", False)
        scale = c.checkbox("Scale collector/major/outlet capacity by number of local drains upstream (4×/16×/32×)", False)
        c.caption("Unchecked = capacities exactly as in the CSV (100 m³/h for every drain).")
    p = DrainParams(service_area_m2=float(area), lowlying_gain=gain, orange_at=orange, red_above=red, pass_excess_downstream=excess,
                    **({"collector_cap_mult": 4.0, "major_cap_mult": 16.0, "outlet_cap_mult": 32.0} if scale else {}))
    try: d, summ = predict_drains(now[["ward_id", "rain_mm_hr", "category"]], p)
    except (FileNotFoundError, ValueError) as e: st.error(f"Drainage prediction unavailable: {e}"); return
    for w in summ["network_warnings"][:3]: st.warning(f"Network data note: {w}")
    n = d.warning.value_counts(); aff = int(d.affected_low_lying.sum())
    k = st.columns(5); k[0].metric("Total drains", len(d)); k[1].metric("🟢 Green", int(n.get("Green", 0))); k[2].metric("🟠 Orange", int(n.get("Orange", 0)))
    k[3].metric("🔴 Red", int(n.get("Red", 0))); k[4].metric("Low-lying local drains affected", aff, help="Local drains in a ward with an orange/red RAINFALL warning, in low-lying terrain, and not green")
    loc = d[d.drain_type == "local"]
    if (loc.warning == "Green").all() and (d[d.drain_type != "local"].warning != "Green").any():
        st.caption("ℹ️ All local drains are normal but upstream drains are not: with the CSV capacities every collector/major/outlet also holds only 100 m³/h while receiving water from several drains. Try the capacity-scaling option above.")

    # ---------------- map: rainfall warning (ward fill) + drainage warning (lines)
    layers = st.multiselect("Drain layers", TIERS, default=TIERS, format_func=TIER_LABEL.get)
    wr = now.assign(name=now.ward_id.map(name))
    fig = px.choropleth_map(wr, geojson=gj, locations="ward_id", featureidkey="properties.ward_id", color="category", color_discrete_map=COLORS,
        category_orders={"category": ["Low", "Moderate", "Heavy"]}, hover_name="name", hover_data={"ward_id": False, "rain_mm_hr": ":.2f"},
        map_style="carto-positron", center={"lat": wards.centre_lat.mean(), "lon": wards.centre_lon.mean()}, zoom=9.4, opacity=0.35, height=640,
        labels={"category": "Rainfall warning", "rain_mm_hr": "Rain (mm/hr)"})
    paths = layout(); sh = d[d.drain_type.isin(layers)]
    def pack(rows):
        lat, lon, txt, mlat, mlon, mtxt = [], [], [], [], [], []
        for r in rows.itertuples():
            t = (f"<b>{r.drain_id}</b> ({TIER_LABEL[r.drain_type]})<br>Incoming {r.incoming_m3h:.0f} of {r.capacity_eff:.0f} m³/h"
                 f"<br>Utilisation {r.utilisation_pct:.0f}% → <b>{r.warning}</b><br>Downstream: {r.downstream}")
            P = paths[r.drain_id]
            lat += [p[0] for p in P] + [None]; lon += [p[1] for p in P] + [None]; txt += [t]*len(P) + [None]
            mlat += [p[0] for p in P]; mlon += [p[1] for p in P]; mtxt += [t]*len(P)
        return lat, lon, txt, mlat, mlon, mtxt
    sel_now = st.session_state.get("dr_drain")
    if sel_now in paths and sel_now in set(sh.drain_id):                      # highlight the drain picked below
        P = paths[sel_now]; fig.add_trace(go.Scattermap(lat=[p[0] for p in P], lon=[p[1] for p in P], mode="lines", line=dict(width=14, color="#00bcd4"), hoverinfo="skip", showlegend=False))
    first = True
    for tier in TIERS:
        if tier not in layers: continue
        t = sh[sh.drain_type == tier]
        if t.empty: continue
        for status in ["Green", "Orange", "Red"]:
            s = t[t.warning == status]
            if s.empty: continue
            lat, lon, txt, mlat, mlon, mtxt = pack(s)
            fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", line=dict(width=WIDTH[tier], color=LINE[status]), text=txt, hoverinfo="text",
                                        name=f"Drain {status.lower()}", legendgroup=status, showlegend=first and status == "Green"))
        lat, lon, txt, mlat, mlon, mtxt = pack(t)                               # black junction dots, hoverable
        fig.add_trace(go.Scattermap(lat=mlat, lon=mlon, mode="markers", marker=dict(size=6 if tier == "local" else 8, color="#111"), text=mtxt, hoverinfo="text",
                                    name="Junction", showlegend=False))
    if "sea_outlet" in layers:                                                  # red triangles = outfalls into the river
        for o in sh[sh.drain_type == "sea_outlet"].itertuples():
            y, x = paths[o.drain_id][0]
            fig.add_trace(go.Scattermap(lat=[y+.005, y-.004, y-.004, y+.005], lon=[x, x-.006, x+.006, x], mode="lines", fill="toself", fillcolor="#e60000",
                line=dict(color="#7a0000", width=1), text=f"<b>{o.drain_id}</b> → {OUTFALL}<br>Utilisation {o.utilisation_pct:.0f}% ({o.warning})", hoverinfo="text", name="River outfall ▲", showlegend=o.drain_id.endswith("01")))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Ward fill = rainfall warning (existing model). Line colour = that drain's own overload warning. Drain layout is a schematic street-grid drawn from the connectivity file (not real routes). Dots = junctions (hover for details), ▲ = outfalls into the Mahanadi (north of the map's drains), cyan halo = drain selected below.")

    # ---------------- ward summary, ward drains, drain details
    st.subheader("Ward-wise drainage risk")
    ws = ward_summary(d, now)
    ws.insert(1, "name", ws.ward.map(name)); st.dataframe(ws.rename(columns={"category": "rain_warning"}).round(1), use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    sel_w = c1.selectbox("Ward", sorted(now.ward_id), format_func=lambda i: f"{i} – {name[i]}", key="dr_ward")
    wd = d[d.ward == sel_w].sort_values(["drain_type", "drain_id"])
    c1.dataframe(wd[["drain_id", "drain_type", "quadrant", "incoming_m3h", "utilisation_pct", "warning", "low_lying"]].round(1), hide_index=True, use_container_width=True)
    sel_d = c2.selectbox("Drain details", list(d.drain_id), index=list(d.drain_id).index(wd.drain_id.iloc[0]) if len(wd) else 0, key="dr_drain")
    r = d[d.drain_id == sel_d].iloc[0]
    c2.markdown(f"#### {r.drain_id}  —  {'🟢' if r.warning=='Green' else '🟠' if r.warning=='Orange' else '🔴'} {r.warning}")
    c2.table(pd.Series({"Ward": r.ward_id, "Drain type": r.drain_type, "Capacity (m³/h)": f"{r.capacity_eff:.0f}",
        "Predicted incoming flow (m³/h)": f"{r.incoming_m3h:.1f}", "Capacity utilisation": f"{r.utilisation_pct:.0f}%",
        "Surcharge / not passed on (m³/h)": f"{r.surcharge_m3h:.1f}", "Warning": r.warning, "Upstream drains": r.upstream_drains,
        "Downstream connection": r.downstream, "Ward rainfall": f"{r.rain_mm_hr:.1f} mm/hr ({r.ward_rain_category})" if pd.notna(r.rain_mm_hr) else "multi-ward drain"}).rename("value"))
    with st.expander("How this is calculated"):
        st.markdown(f"""**Rain → runoff (local drain):** rain (mm/hr) × service area × land-cover coefficient × (1 + gain × low-lying score). The low-lying score (0–1) comes from the provided DEM: low elevation and D8 flow accumulation. Elevation alone never sets a warning.
**Routing:** local → ward collector → major drain → sea outlet → {OUTFALL}, using the connectivity CSV. Each drain's incoming flow = own runoff + outflow of its upstream drains; a drain passes on at most its capacity (the rest is surcharge), so water is never counted twice.
**Warning per drain:** Green < 70 % of capacity, Orange 70–100 %, Red > 100 %. Rainfall warnings and drain warnings are computed separately.""")
        st.caption(f"Water balance check: runoff generated {summ['generated_m3h']:.0f} m³/h = to sea {summ['to_sea_m3h']:.0f} + surcharge {summ['surcharge_m3h']:.0f} m³/h (error {summ['balance_error']:.1e}).")
