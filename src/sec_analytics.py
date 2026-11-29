"""Section A: EV Adoption Analytics."""
import streamlit as st

from . import charts, data
from .style import PALETTE, kpi, note, section


def render(df):
    with st.sidebar:
        st.markdown("**Analytics filters**")
        y0, y1 = int(df["year"].min()), int(df["year"].max())
        years = st.slider("Year range", y0, y1, (y0, y1))
        regions = st.multiselect("Region (empty = all)", sorted(df["region"].unique()))
        pool = df[df["region"].isin(regions)] if regions else df
        countries = st.multiselect("Country (empty = all)", sorted(pool["country"].unique()))
        segments = st.multiselect("Vehicle segment (empty = all)", sorted(df["vehicle_segment"].unique()))

    f = data.apply_filters(df, years, regions, countries, segments)
    if f.empty:
        st.warning("No rows match these filters. Widen the selection.")
        return
    cy = data.country_year(f)

    yearly = data.weighted_share(f, "year")
    avg_reported = f.groupby("year", observed=True)["ev_market_share"].mean().reset_index()
    last_year = int(f["year"].max())
    tot_ev, tot_pet = int(f["ev_sales"].sum()), int(f["petrol_car_sales"].sum())
    share_w = f["ev_sales"].sum() / f["total_vehicle_sales"].sum() * 100

    section("Key figures", f"{years[0]}–{years[1]} · {len(f):,} dataset rows after filters")
    c = st.columns(5)
    kpi(c[0], "EV sales", f"{tot_ev:,}", "selected years", PALETTE["ev"])
    kpi(c[1], "Petrol sales", f"{tot_pet:,}", "selected years", PALETTE["petrol"])
    kpi(c[2], "EV share (sales-weighted)", f"{share_w:.1f}%", "EV ÷ total vehicle sales", PALETTE["accent"])
    kpi(c[3], "Avg reported EV share", f"{f['ev_market_share'].mean():.1f}%", "mean of rows (Power BI style)", PALETTE["accent"])
    kpi(c[4], f"Charging stations ({last_year})", f"{int(cy.loc[cy['year'] == last_year, 'charging_stations'].sum()):,}",
        "one value per country", PALETTE["warn"])

    section("Sales and market share", "How EV sales compare with petrol and diesel, and how EV share changes over time.")
    a, b = st.columns(2)
    a.plotly_chart(charts.sales_trend(yearly), width="stretch")
    b.plotly_chart(charts.share_trend(yearly, avg_reported), width="stretch")

    section("Countries, regions and segments")
    by_country = data.weighted_share(f, "country")
    st.plotly_chart(charts.country_bar(by_country), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(charts.region_chart(data.weighted_share(f, ["region", "year"])), width="stretch")
    b.plotly_chart(charts.segment_chart(data.weighted_share(f, ["vehicle_segment", "year"])), width="stretch")

    section("Charging infrastructure and running costs")
    a, b = st.columns(2)
    a.plotly_chart(charts.charging_trend(cy), width="stretch")
    b.plotly_chart(charts.charging_scatter(cy), width="stretch")
    st.plotly_chart(charts.price_chart(cy), width="stretch")

    section("EV adoption across the years", "Each cell is one country in one year.")
    st.plotly_chart(charts.adoption_heatmap(cy), width="stretch")

    with st.expander("Definitions used on this page"):
        st.markdown(
            "- **Sales-weighted EV share** = total EV sales ÷ total vehicle sales for the selection.\n"
            "- **Average reported EV share** = simple mean of the dataset's `ev_market_share` column "
            "(the definition used in the notebook's EDA and the Power BI card).\n"
            "- `charging_stations`, prices and other country-level fields repeat on each of the three "
            "vehicle-segment rows of a country-year, so this page takes **one value per country-year** "
            "before adding them up. (Summing raw rows counts each country three times; the Power BI card "
            "'Total Charging Stations' sums raw rows.)"
        )
