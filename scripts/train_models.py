"""
Train and save the two models used by the Streamlit app, and record their evaluation.

Run once locally (the app never retrains):
    python scripts/train_models.py

TWO SETUPS ARE KEPT SEPARATE ON PURPOSE (your two notebooks use different splits):

1) DEPLOYED models  = Notebook 2 ("temporal split")
   - train on years <= 2022, test on 2023-2025
   - Logistic Regression: StandardScaler + class_weight='balanced'
   - Random Forest: 200 trees, class_weight='balanced'
   - No future data is used for training. These are the models behind the prediction page.

2) REPORT-SPLIT reproduction = Notebook 1 ("random split")
   - train_test_split(test_size=0.3, random_state=42), no scaling, no class weights
   - These are the settings that produce the numbers quoted in the Insights Report.
   - Only re-run for evaluation; NOT saved as deployed models.

Everything printed/saved here is computed fresh. Nothing is copied from the report.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ev_petrol_prediction_dataset_cleaned.csv"
MODELS = ROOT / "models"

FEATURES = [
    "fuel_price_usd_per_liter", "electricity_price_usd_per_kwh", "charging_stations",
    "ev_subsidy_usd", "gdp_per_capita", "urban_population_percent", "emission_regulation_score",
]
TARGET = "is_ev_dominant"
RANDOM_STATE = 42


def metrics_block(y_true, y_pred, y_proba=None) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_class1": float(p[1]), "recall_class1": float(r[1]), "f1_class1": float(f[1]),
        "precision_class0": float(p[0]), "recall_class0": float(r[0]), "f1_class0": float(f[0]),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        # The notebooks compute ROC-AUC from hard 0/1 predictions. Keep that number
        # (so it can be compared with the report) and also give the probability-based AUC.
        "roc_auc_from_labels": float(roc_auc_score(y_true, y_pred)),
        "roc_auc_from_probabilities": float(roc_auc_score(y_true, y_proba)) if y_proba is not None else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),  # [[TN,FP],[FN,TP]]
        "support_class0": int(s[0]), "support_class1": int(s[1]),
    }
    return out


def main():
    df = pd.read_csv(DATA).drop_duplicates()
    X, y = df[FEATURES], df[TARGET]

    # ------------------------------------------------------------------ 1) deployed (temporal)
    train_mask, test_mask = df["year"] <= 2022, df["year"] > 2022
    X_train, X_test, y_train, y_test = X[train_mask], X[test_mask], y[train_mask], y[test_mask]
    print(f"[temporal] train {len(X_train)} rows (positives {int(y_train.sum())}), "
          f"test {len(X_test)} rows (positives {int(y_test.sum())})")

    scaler = StandardScaler().fit(X_train)                       # fit on TRAIN only
    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(scaler.transform(X_train), y_train)
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, max_depth=None,
                                class_weight="balanced").fit(X_train, y_train)

    lr_pred = lr.predict(scaler.transform(X_test))
    lr_proba = lr.predict_proba(scaler.transform(X_test))[:, 1]
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]

    joblib.dump(scaler, MODELS / "logistic_regression" / "scaler.joblib", compress=3)
    joblib.dump(lr, MODELS / "logistic_regression" / "model.joblib", compress=3)
    joblib.dump(rf, MODELS / "random_forest" / "model.joblib", compress=3)

    deployed = {
        "description": "Notebook 2: temporal split, train years <= 2022, test years 2023-2025",
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "train_positives": int(y_train.sum()), "test_positives": int(y_test.sum()),
        "logistic_regression": metrics_block(y_test, lr_pred, lr_proba),
        "random_forest": metrics_block(y_test, rf_pred, rf_proba),
        "lr_coefficients_standardised": dict(zip(FEATURES, map(float, lr.coef_[0]))),
        "rf_feature_importance": dict(zip(FEATURES, map(float, rf.feature_importances_))),
    }

    # ------------------------------------------------------------------ 2) report split (random)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=RANDOM_STATE)
    lr_r = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    rf_r = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, max_depth=None).fit(Xtr, ytr)
    report_split = {
        "description": "Notebook 1: random 70/30 split (random_state=42), no scaling, no class weights",
        "train_rows": int(len(Xtr)), "test_rows": int(len(Xte)),
        "train_positives": int(ytr.sum()), "test_positives": int(yte.sum()),
        "logistic_regression": metrics_block(yte, lr_r.predict(Xte), lr_r.predict_proba(Xte)[:, 1]),
        "random_forest": metrics_block(yte, rf_r.predict(Xte), rf_r.predict_proba(Xte)[:, 1]),
        "rf_feature_importance": dict(zip(FEATURES, map(float, rf_r.feature_importances_))),
    }

    # ------------------------------------------------------------------ metadata for the app
    meta = {
        "features": FEATURES, "target": TARGET, "sklearn_version": sklearn.__version__,
        "training_years": "2010-2022 (temporal split)",
        "input_ranges": {f: {"min": float(X_train[f].min()), "max": float(X_train[f].max()),
                             "median": float(X_train[f].median())} for f in FEATURES},
        "dataset": {
            "rows": int(len(df)), "positives": int(y.sum()),
            "share_ev_dominant": float(y.mean()), "share_non_dominant": float(1 - y.mean()),
            "countries": int(df["country"].nunique()), "regions": int(df["region"].nunique()),
            "segments": int(df["vehicle_segment"].nunique()),
            "years": [int(df["year"].min()), int(df["year"].max())],
        },
        "deployed_temporal_split": deployed,
        "report_random_split": report_split,
    }
    (MODELS / "evaluation.json").write_text(json.dumps(meta, indent=2))

    # ------------------------------------------------------------------ console summary
    for name, block in [("DEPLOYED / temporal", deployed), ("REPORT SPLIT / random", report_split)]:
        print(f"\n== {name}: {block['description']}")
        for m in ["logistic_regression", "random_forest"]:
            b = block[m]
            print(f"  {m:20s} acc={b['accuracy']:.4f} P1={b['precision_class1']:.2f} R1={b['recall_class1']:.2f} "
                  f"F1_1={b['f1_class1']:.2f} AUC(labels)={b['roc_auc_from_labels']:.4f} "
                  f"AUC(proba)={b['roc_auc_from_probabilities']:.4f} CM={b['confusion_matrix']}")
    print("\nSaved models + evaluation.json to", MODELS)


if __name__ == "__main__":
    main()
