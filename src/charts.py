"""Plotly chart builders for the analytics page."""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .style import PALETTE, SEQ

LAYOUT = dict(template="plotly_white", font=dict(family="sans-serif", color=PALETTE["ink"]),
              margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))


def sales_trend(yearly):
    fig = go.Figure()
    for col, name, color in [("ev_sales", "EV sales", PALETTE["ev"]),
                             ("petrol_car_sales", "Petrol sales", PALETTE["petrol"]),
                             ("diesel_car_sales", "Diesel sales", PALETTE["diesel"])]:
        fig.add_scatter(x=yearly["year"], y=yearly[col], mode="lines+markers", name=name,
                        line=dict(color=color, width=3 if col == "ev_sales" else 2))
    fig.update_layout(title="EV vs petrol (and diesel) vehicle sales", yaxis_title="Vehicles sold",
                      xaxis_title="Year", **LAYOUT)
    return fig


def share_trend(yearly, avg_reported):
    fig = go.Figure()
    fig.add_scatter(x=yearly["year"], y=yearly["ev_share_pct"], mode="lines+markers",
                    name="Sales-weighted share (EV ÷ total sales)", line=dict(color=PALETTE["ev"], width=3))
    fig.add_scatter(x=avg_reported["year"], y=avg_reported["ev_market_share"], mode="lines+markers",
                    name="Average of reported ev_market_share (notebook / Power BI)",
                    line=dict(color=PALETTE["accent"], width=2, dash="dot"))
    fig.update_layout(title="EV market share over time", yaxis_title="EV market share (%)",
                      xaxis_title="Year", **LAYOUT)
    return fig


def country_bar(by_country):
    d = by_country.sort_values("ev_share_pct")
    fig = px.bar(d, x="ev_share_pct", y="country", orientation="h", color="ev_share_pct",
                 color_continuous_scale=["#DCFCE7", "#16A34A", "#14532D"],
                 labels={"ev_share_pct": "EV share (%)", "country": ""},
                 title="Country-wise EV adoption (sales-weighted share, selected years)")
    fig.update_layout(coloraxis_showscale=False, height=max(380, 24 * len(d) + 120),
                      margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
    return fig


def region_chart(region_year):
    fig = px.line(region_year, x="year", y="ev_share_pct", color="region", markers=True,
                  color_discrete_sequence=SEQ, labels={"ev_share_pct": "EV share (%)", "year": "Year", "region": "Region"},
                  title="Region-wise EV share over time")
    fig.update_layout(**LAYOUT)
    return fig


def segment_chart(seg_year):
    fig = px.line(seg_year, x="year", y="ev_share_pct", color="vehicle_segment", markers=True,
                  color_discrete_sequence=SEQ, labels={"ev_share_pct": "EV share (%)", "year": "Year",
                                                       "vehicle_segment": "Segment"},
                  title="Vehicle-segment EV share over time")
    fig.update_layout(**LAYOUT)
    return fig


def charging_trend(cy):
    t = cy.groupby("year", as_index=False)["charging_stations"].sum()
    fig = px.area(t, x="year", y="charging_stations", color_discrete_sequence=[PALETTE["ev"]],
                  labels={"charging_stations": "Charging stations", "year": "Year"},
                  title="Charging stations (one value per country-year)")
    fig.update_layout(**LAYOUT)
    return fig


def charging_scatter(cy):
    d = cy[cy["charging_stations"] > 0]
    fig = px.scatter(d, x="charging_stations", y="ev_share_pct", color="region", hover_name="country",
                     hover_data={"year": True}, log_x=True, color_discrete_sequence=SEQ,
                     labels={"charging_stations": "Charging stations (log scale)", "ev_share_pct": "EV share (%)"},
                     title="Charging stations vs EV share (country-years)")
    fig.update_layout(**LAYOUT)
    return fig


def price_chart(cy):
    t = cy.groupby("year", as_index=False)[["fuel_price_usd_per_liter", "electricity_price_usd_per_kwh"]].mean()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=t["year"], y=t["fuel_price_usd_per_liter"], name="Fuel price (USD/litre)",
                    mode="lines+markers", line=dict(color=PALETTE["petrol"], width=3), secondary_y=False)
    fig.add_scatter(x=t["year"], y=t["electricity_price_usd_per_kwh"], name="Electricity price (USD/kWh)",
                    mode="lines+markers", line=dict(color=PALETTE["ev"], width=3), secondary_y=True)
    fig.update_yaxes(title_text="USD per litre", secondary_y=False)
    fig.update_yaxes(title_text="USD per kWh", secondary_y=True)
    fig.update_layout(title="Fuel price vs electricity price (average of selected countries)", **LAYOUT)
    return fig


def adoption_heatmap(cy):
    p = cy.pivot_table(index="country", columns="year", values="ev_share_pct", aggfunc="mean")
    fig = px.imshow(p, aspect="auto", color_continuous_scale=["#F0FDF4", "#16A34A", "#14532D"],
                    labels=dict(color="EV share (%)", x="Year", y=""),
                    title="EV adoption by country and year (sales-weighted EV share, %)")
    fig.update_layout(height=max(380, 22 * len(p) + 120), margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
    return fig
