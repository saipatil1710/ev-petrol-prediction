"""Loading saved models and making validated predictions. Models are never retrained here."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
PATHS = {
    "lr_model": MODEL_DIR / "logistic_regression" / "model.joblib",
    "lr_scaler": MODEL_DIR / "logistic_regression" / "scaler.joblib",
    "rf_model": MODEL_DIR / "random_forest" / "model.joblib",
    "meta": MODEL_DIR / "evaluation.json",
}

FEATURES = [
    "fuel_price_usd_per_liter", "electricity_price_usd_per_kwh", "charging_stations",
    "ev_subsidy_usd", "gdp_per_capita", "urban_population_percent", "emission_regulation_score",
]
# label, unit, hard limits (physically/logically valid), step
INPUT_SPEC = {
    "fuel_price_usd_per_liter": ("Fuel price", "USD per litre", 0.05, 5.0, 0.01),
    "electricity_price_usd_per_kwh": ("Electricity price", "USD per kWh", 0.01, 1.0, 0.005),
    "charging_stations": ("Charging stations", "count", 0.0, 10_000_000.0, 1000.0),
    "ev_subsidy_usd": ("EV subsidy", "USD per vehicle", 0.0, 50_000.0, 100.0),
    "gdp_per_capita": ("GDP per capita", "USD", 100.0, 250_000.0, 500.0),
    "urban_population_percent": ("Urban population", "% of population", 0.0, 100.0, 0.5),
    "emission_regulation_score": ("Emission regulation score", "0-100 score", 0.0, 100.0, 0.5),
}


def missing_files() -> list:
    return [str(p.relative_to(ROOT)) for p in PATHS.values() if not p.exists()]


@st.cache_resource(show_spinner="Loading saved models...")
def load_models():
    return {
        "Logistic Regression": (joblib.load(PATHS["lr_scaler"]), joblib.load(PATHS["lr_model"])),
        "Random Forest": (None, joblib.load(PATHS["rf_model"])),
    }


@st.cache_data
def load_meta() -> dict:
    return json.loads(PATHS["meta"].read_text())


def validate_inputs(values: dict) -> list:
    """Return a list of error messages (empty list = all inputs valid)."""
    errors = []
    for f in FEATURES:
        label, unit, lo, hi, _ = INPUT_SPEC[f]
        v = values.get(f)
        if v is None or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
            errors.append(f"{label}: enter a valid number.")
        elif v < lo or v > hi:
            errors.append(f"{label}: must be between {lo:,.2f} and {hi:,.0f} ({unit}).")
    return errors


def out_of_range_warnings(values: dict, meta: dict) -> list:
    """Soft warning when an input lies outside the range the models were trained on."""
    msgs = []
    for f in FEATURES:
        r = meta["input_ranges"][f]
        if values[f] < r["min"] or values[f] > r["max"]:
            msgs.append(f"{INPUT_SPEC[f][0]} ({values[f]:,.2f}) is outside the training range "
                        f"{r['min']:,.2f} to {r['max']:,.2f}; the prediction is an extrapolation.")
    return msgs


def predict(model_name: str, values: dict) -> dict:
    """Same preprocessing as training: LR = StandardScaler then model; RF = raw features."""
    errors = validate_inputs(values)
    if errors:
        raise ValueError("; ".join(errors))
    scaler, model = load_models()[model_name]
    X = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)
    X_in = scaler.transform(X) if scaler is not None else X
    proba = model.predict_proba(X_in)[0]
    cls = int(model.predict(X_in)[0])
    return {"class": cls, "p_dominant": float(proba[1]), "p_not": float(proba[0])}
