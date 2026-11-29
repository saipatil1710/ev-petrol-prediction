"""Dataset loading + filtering helpers (cached)."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ev_petrol_prediction_dataset_cleaned.csv"


@st.cache_data(show_spinner="Loading dataset...")
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    for c in ["country", "region", "vehicle_segment", "powertrain_type"]:
        df[c] = df[c].astype("category")
    return df


def apply_filters(df, years, regions, countries, segments):
    m = df["year"].between(years[0], years[1])
    if regions:
        m &= df["region"].isin(regions)
    if countries:
        m &= df["country"].isin(countries)
    if segments:
        m &= df["vehicle_segment"].isin(segments)
    return df[m]


def country_year(df: pd.DataFrame, extra_cols=()) -> pd.DataFrame:
    """
    One row per country-year. Fields such as charging_stations, fuel price, electricity price
    are repeated identically across the 3 vehicle segments, so summing them over raw rows
    would count them 3 times. Take one value per country-year first.
    """
    cols = ["charging_stations", "fuel_price_usd_per_liter", "electricity_price_usd_per_kwh",
            "gdp_per_capita", "ev_subsidy_usd", "urban_population_percent",
            "emission_regulation_score", *extra_cols]
    base = df.groupby(["country", "region", "year"], observed=True)[cols].first().reset_index()
    sales = (df.groupby(["country", "year"], observed=True)[["ev_sales", "total_vehicle_sales"]].sum().reset_index())
    out = base.merge(sales, on=["country", "year"])
    out["ev_share_pct"] = out["ev_sales"] / out["total_vehicle_sales"] * 100
    return out


def weighted_share(df: pd.DataFrame, by) -> pd.DataFrame:
    """Sales-weighted EV share (%) = sum(ev_sales) / sum(total_vehicle_sales)."""
    g = df.groupby(by, observed=True)[["ev_sales", "petrol_car_sales", "diesel_car_sales",
                                       "total_vehicle_sales"]].sum().reset_index()
    g["ev_share_pct"] = g["ev_sales"] / g["total_vehicle_sales"] * 100
    return g
