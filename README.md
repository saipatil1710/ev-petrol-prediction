# 🔋 EV vs Petrol Vehicle Sales: Prediction & Analysis

Interactive Streamlit app for the EV vs Petrol project: EV adoption analytics (25 countries, 5 regions, 3 vehicle segments, 2010–2025), an EV-dominance classifier (Logistic Regression and Random Forest), model performance, and the original Power BI work.

**Live app:** _add your Streamlit URL here after deploying_

> Experimental classification model on the supplied dataset. It is **not** a forecast of real-world EV adoption.

## Pages
1. **EV Adoption Analytics** – EV vs petrol/diesel sales, EV share over time, country / region / segment comparisons, charging infrastructure, fuel vs electricity price, country × year heatmap. Filters: year, region, country, vehicle segment.
2. **ML Predictions** – enter the same seven original inputs, pick Logistic Regression or Random Forest, see the predicted class and probability. Inputs are validated; values outside the training range trigger a warning.
3. **Model Performance & Insights** – accuracy, precision, recall, F1, ROC-AUC, confusion matrices, feature importance, model comparison, class-imbalance and limitation notes.
4. **Power BI Dashboard & Resources** – download the original `dashboard.pdf` and `dashboard.pbix`, the Insights Report and the cleaned dataset.

Model inputs (unchanged): `fuel_price_usd_per_liter`, `electricity_price_usd_per_kwh`, `charging_stations`, `ev_subsidy_usd`, `gdp_per_capita`, `urban_population_percent`, `emission_regulation_score`. Target: `is_ev_dominant`.

## Two notebook setups – kept separate
Your two notebooks evaluate differently, so the app shows them separately instead of blending them.

| | Notebook 1 (report setup) | Notebook 2 (deployed models) |
|---|---|---|
| Split | random 70/30, `random_state=42` | train ≤ 2022, test 2023–2025 |
| Logistic Regression | no scaling, no class weights | `StandardScaler` + `class_weight='balanced'` |
| Random Forest | 200 trees | 200 trees, `class_weight='balanced'` |
| Test rows (EV-dominant) | 360 (6) | 225 (13) |
| Used for predictions? | No (evaluation only) | **Yes** |

The deployed models only see data up to 2022 during training. Re-computed results (from `scripts/train_models.py`, scikit-learn 1.9.1):

| | Accuracy | Precision (EV-dom.) | Recall (EV-dom.) | F1 (EV-dom.) | ROC-AUC (labels / probabilities) |
|---|---:|---:|---:|---:|---:|
| **Deployed**: Logistic Regression | 96.0% | 0.61 | 0.85 | 0.71 | 0.91 / 0.91 |
| **Deployed**: Random Forest | 93.3% | 0.46 | 0.85 | 0.59 | 0.89 / 0.96 |
| Report setup: Logistic Regression | 98.3% | 0.00 | 0.00 | 0.00 | 0.50 / 0.93 |
| Report setup: Random Forest | 98.3% | 0.50 | 0.33 | 0.40 | 0.66 / 0.98 |

The deployed test set has only **13** EV-dominant rows (report setup: 6), so these figures are uncertain.

## Validation against the Insights Report
- ✅ All Random Forest figures in the report reproduce exactly (accuracy 98.3%, ROC-AUC 0.66, precision 0.50, recall 0.33, confusion matrix 352/2/4/2).
- ❌ Logistic Regression (97.2% accuracy, ROC-AUC 0.49) did **not** reproduce: the unscaled model here predicts "not dominant" for every test row (98.3% accuracy, ROC-AUC 0.50). Also tried scikit-learn 1.5.2 with the same result. Unscaled logistic regression is sensitive to library/solver details, but the cause is not confirmed.
- ⚠️ The report calls its confusion matrix the "2023–2025 test set", but its numbers come from the random split (360 rows); the 2023–2025 set has 225 rows.
- ⚠️ The notebook's ROC-AUC is computed from hard 0/1 predictions, not probabilities. Both versions are shown in the app.
- ⚠️ The dataset has **25 countries** (the report text says 10). EV-dominant rows are 22 of 1,200 (1.8%; 98.2% non-dominant); the report mentions both ~98% and 92.5%.
- ⚠️ Charging stations, prices, GDP etc. repeat on each of the 3 segment rows of a country-year. The Power BI "Total Charging Stations" card sums raw rows (17,774,535 for 2025), which counts each country three times. The app counts each country-year once (5,924,845 for 2025). The Power BI file was left unchanged.
- The seven inputs are identical for all three segments of a country-year, while labels can differ (e.g. Sweden 2024), so the models cannot separate segments.

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
To retrain and re-save the models (models are **not** retrained when the app opens):
```bash
python scripts/train_models.py
```
If you change the `scikit-learn` version in `requirements.txt`, re-run this so the saved models match.

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to its own public GitHub repo.
2. Go to https://share.streamlit.io → sign in with GitHub → **Create app**.
3. Pick the repo, branch `main`, main file `app.py` → **Deploy**.
4. To update: commit and push; the app redeploys automatically.

## Structure
```
app.py                    main app + sidebar navigation
src/                      data, charts, models, styling, one file per page
models/                   saved Joblib models, scaler, evaluation.json
data/                     cleaned dataset (used by app) + original v3 dataset
assets/                   dashboard.pdf, dashboard.pbix, original confusion-matrix images
docs/                     Insights Report (PDF/DOCX), both notebooks
scripts/train_models.py   trains, saves, evaluates
.streamlit/config.toml    theme
```
