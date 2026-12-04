"""Render monthly pickup totals using the bundled, simplified NYC TLC zone boundaries."""

import json
from bisect import bisect_right
from pathlib import Path

import plotly.graph_objects as go


def pickup_map(counts, month):
    outlines = Path(__file__).parent / "images" / "taxi-zones.geojson"
    zones = json.loads(outlines.read_text(encoding="utf-8"))
    zone_ids = [feature["id"] for feature in zones["features"]]
    totals = counts.set_index("zone")["pickups"]
    pickups = [int(totals.get(int(zone), 0)) for zone in zone_ids]
    thresholds = [10_000, 50_000, 100_000, 250_000]
    colors = ["#e4f2ee", "#a8d9cb", "#60b6a2", "#287e79", "#164e59"]
    # Repeat each colour at both ends of its band to keep the legend discrete.
    scale = [(edge / len(colors), color) for i, color in enumerate(colors)
             for edge in (i, i + 1)]
    layer = go.Choroplethmap(
        geojson=zones,
        locations=zone_ids,
        z=[bisect_right(thresholds, value) for value in pickups],
        zmin=-0.5,
        zmax=4.5,
        customdata=pickups,
        text=[feature["properties"]["name"] for feature in zones["features"]],
        colorscale=scale,
        marker_line_width=0.5,
        marker_line_color="white",
        colorbar=dict(title="Pickups", tickvals=list(range(5)),
                      ticktext=["Below 10k", "10k to <50k", "50k to <100k",
                                "100k to <250k", "250k or more"]),
        hovertemplate="%{text} · zone %{location}<br>%{customdata:,} pickups<extra></extra>",
    )
    figure = go.Figure(layer)
    figure.update_layout(
        title=f"Where did rides start in {month}?",
        map_style="white-bg",
        map_center={"lat": 40.70, "lon": -73.95},
        map_zoom=9,
        height=520,
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    return figure
