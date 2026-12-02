import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="NYC Taxi Demand Explorer", layout="wide")

BASE = Path(__file__).parent
MODELS = {
    "Random Forest": "pred_random_forest",
    "XGBoost": "pred_xgboost",
    "Ridge": "pred_ridge",
    "Historical average (baseline)": "pred_baseline",
}
MIN_TYPICAL = 5
DEFAULT_ZONE = 161


@st.cache_resource
def load_data():
    demand = pd.read_csv(
        BASE / "hourly_demand.csv.gz",
        dtype={"zone_id": "int16", "hour": "int8", "actual_demand": "float32"},
        parse_dates=["date"],
    )
    columns = ["zone_id", "date", "hour", "actual_demand", "historical_avg", "historical_std", "demand_flag"]
    preds = pd.read_csv(
        BASE / "model_predictions.csv.gz",
        usecols=columns + list(MODELS.values()),
        parse_dates=["date"],
        dtype={"zone_id": "int16", "hour": "int8"},
    ).rename(columns={"actual_demand": "actual", "historical_avg": "typical", "historical_std": "hist_std"})
    volatility = pd.read_csv(BASE / "zone_volatility.csv").set_index("zone_id")
    with open(BASE / "taxi_zones.geojson") as f:
        geojson = json.load(f)
    zones = pd.DataFrame([f["properties"] for f in geojson["features"]])
    zones = zones.rename(columns={"LocationID": "zone_id", "zone": "zone_name"})
    zones = zones[["zone_id", "zone_name", "borough"]].drop_duplicates("zone_id").set_index("zone_id")
    return demand, preds, volatility, geojson, zones


demand, preds, volatility, geojson, zones = load_data()
first_day, last_day = preds["date"].min().date(), preds["date"].max().date()

st.title("NYC Taxi Demand Explorer")
st.caption(
    "Hourly yellow-taxi pickups by TLC taxi zone. Models were trained on Jan-Sep 2025 and are shown on the "
    "Oct-Dec 2025 test period. Pick a date and hour, then click a zone on the map."
)

col1, col2, col3, col4 = st.columns([1.2, 2, 2, 2])
with col1:
    date = st.date_input("Date", value=pd.Timestamp("2025-11-14").date(), min_value=first_day, max_value=last_day)
with col2:
    hour = st.slider("Hour of day", 0, 23, 18)
with col3:
    view = st.radio("Map shows", ["Predicted demand", "Actual demand", "Unusual expected demand"], horizontal=True)
with col4:
    model = st.selectbox("Model", list(MODELS))

snap = preds[(preds["date"] == pd.Timestamp(date)) & (preds["hour"] == hour)].copy()
snap["predicted"] = snap[MODELS[model]]
usable = (snap["typical"] >= MIN_TYPICAL) & (snap["hist_std"] > 0)
snap["z"] = np.where(usable, (snap["predicted"] - snap["typical"]) / snap["hist_std"], np.nan)
snap = snap[snap["zone_id"].isin(zones.index)].join(zones, on="zone_id")

max_value = float(max(snap["predicted"].max(), snap["actual"].max(), 1))
view_settings = {
    "Predicted demand": ("predicted", "YlOrRd", (0, max_value)),
    "Actual demand": ("actual", "YlOrRd", (0, max_value)),
    "Unusual expected demand": ("z", "RdBu_r", (-4, 4)),
}
color, scale, color_range = view_settings[view]

map_fig = px.choropleth_map(
    snap,
    geojson=geojson,
    locations="zone_id",
    featureidkey="properties.LocationID",
    color=color,
    color_continuous_scale=scale,
    range_color=color_range,
    hover_name="zone_name",
    hover_data={
        "borough": True,
        "predicted": ":.1f",
        "actual": ":.0f",
        "typical": ":.1f",
        "z": ":.1f",
        "demand_flag": True,
        "zone_id": False,
    },
    labels={
        "predicted": "Predicted",
        "actual": "Actual",
        "typical": "Typical",
        "z": "z-score",
        "demand_flag": "Random Forest flag",
    },
    map_style="carto-positron",
    center={"lat": 40.70, "lon": -73.93},
    zoom=10.2,
    opacity=0.7,
)
map_fig.update_layout(margin=dict(r=0, t=0, l=0, b=0), height=640, coloraxis_colorbar=dict(title=""))
event = st.plotly_chart(map_fig, use_container_width=True, key="zone_map", on_select="rerun", selection_mode="points")

if view == "Unusual expected demand":
    st.caption(
        "z-score = (predicted - typical) / typical std for that zone, weekday and hour. Red = the model expects "
        f"busier than normal, blue = quieter. Zones that typically have fewer than {MIN_TYPICAL} pickups in this "
        "hour are left blank because their z-scores are noise."
    )

st.session_state.setdefault("zone_select", DEFAULT_ZONE)
points = event.get("selection", {}).get("points", []) if event else []
if points:
    clicked = int(points[0]["location"])
    if clicked != st.session_state.get("last_click") and clicked in zones.index:
        st.session_state["zone_select"] = clicked
    st.session_state["last_click"] = clicked
else:
    st.session_state["last_click"] = None

with st.expander("Top 10 zones for this date and hour"):
    sort_column = {"Predicted demand": "predicted", "Actual demand": "actual"}.get(view, "z")
    top = snap.assign(sort_value=snap[sort_column].abs()).nlargest(10, "sort_value")
    table = top[["zone_name", "borough", "predicted", "actual", "typical", "z", "demand_flag"]]
    table = table.rename(columns={
        "zone_name": "Zone",
        "borough": "Borough",
        "predicted": "Predicted",
        "actual": "Actual",
        "typical": "Typical",
        "z": "z-score",
        "demand_flag": "RF flag",
    })
    st.dataframe(table.round(1), hide_index=True)

st.subheader("Zone detail")
zone_id = st.selectbox(
    "Zone (or click one on the map)",
    list(zones.sort_values("zone_name").index),
    key="zone_select",
    format_func=lambda z: f"{zones.loc[z, 'zone_name']} ({zones.loc[z, 'borough']})",
)
zone_name = zones.loc[zone_id, "zone_name"]

zone_year = demand[demand["zone_id"] == zone_id]["actual_demand"]
zone_hours = demand[demand["zone_id"] == zone_id].groupby("hour")["actual_demand"].mean()
volatility_value = volatility["coefficient_of_variation"].get(zone_id)

stat1, stat2, stat3, stat4 = st.columns(4)
stat1.metric("Avg pickups per hour (2025)", f"{zone_year.mean():.1f}")
stat2.metric("Busiest hour of day", f"{zone_hours.idxmax()}:00")
stat3.metric("Max pickups in one hour", f"{zone_year.max():.0f}")
stat4.metric("Volatility (std / mean)", "n/a" if pd.isna(volatility_value) else f"{volatility_value:.2f}")

default_range = (max(first_day, date - timedelta(days=3)), min(last_day, date + timedelta(days=3)))
date_range = st.date_input(
    "Date range for the chart and accuracy table", value=default_range, min_value=first_day, max_value=last_day
)
if len(date_range) != 2:
    st.info("Pick an end date to finish the range.")
    st.stop()
start, end = date_range

period = preds[(preds["date"] >= pd.Timestamp(start)) & (preds["date"] <= pd.Timestamp(end))]
zone_period = period[period["zone_id"] == zone_id].sort_values(["date", "hour"])
time = zone_period["date"] + pd.to_timedelta(zone_period["hour"].astype(int), unit="h")

line_fig = go.Figure()
line_fig.add_trace(go.Scatter(x=time, y=zone_period["actual"], name="Actual", line=dict(color="#3b82f6", width=2)))
line_fig.add_trace(go.Scatter(
    x=time,
    y=zone_period[MODELS[model]],
    name=f"Predicted: {model}",
    line=dict(color="#ea580c", width=2, dash="dot"),
))
line_fig.update_layout(
    title=f"{zone_name}: actual vs. predicted pickups",
    xaxis_title="Time",
    yaxis_title="Pickups per hour",
    legend=dict(orientation="h", y=-0.25),
    margin=dict(t=50),
)
st.plotly_chart(line_fig, use_container_width=True, key="zone_line")

rows = []
for name, column in MODELS.items():
    all_error = period["actual"] - period[column]
    zone_error = all_error[period["zone_id"] == zone_id]
    rows.append({
        "Model": name,
        "This zone MAE": zone_error.abs().mean(),
        "This zone RMSE": np.sqrt((zone_error ** 2).mean()),
        "All zones MAE": all_error.abs().mean(),
        "All zones RMSE": np.sqrt((all_error ** 2).mean()),
    })

st.markdown(f"**Accuracy, {start} to {end}** (pickups per zone-hour; lower is better)")
st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
st.caption("Accuracy is only computed on Oct-Dec 2025, the period the models did not train on.")
