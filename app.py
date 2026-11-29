"""EV vs Petrol Vehicle Sales - Prediction & Analysis (Streamlit app)."""
import streamlit as st

from src import data, models
from src.style import apply_style, hero

st.set_page_config(page_title="EV vs Petrol: Prediction & Analysis", page_icon="🔋", layout="wide")
apply_style()

PAGES = ["EV Adoption Analytics", "ML Predictions", "Model Performance & Insights",
         "Power BI Dashboard & Resources"]
with st.sidebar:
    st.markdown("### 🔋 EV vs Petrol")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()

hero("🔋 EV vs Petrol Vehicle Sales: Prediction & Analysis",
     "25 countries · 5 regions · 3 vehicle segments · 2010–2025 · EV-dominance classification")

if not data.DATA_PATH.exists():
    st.error(f"Dataset not found at `{data.DATA_PATH.name}`. Make sure the `data/` folder is in the repository.")
    st.stop()
df = data.load_dataset()

if page == "EV Adoption Analytics":
    from src import sec_analytics
    sec_analytics.render(df)
else:
    missing = models.missing_files()
    if page in ("ML Predictions", "Model Performance & Insights") and missing:
        st.error("Model files missing: " + ", ".join(missing) +
                 ". Run `python scripts/train_models.py` and commit the `models/` folder.")
        st.stop()
    if page == "ML Predictions":
        from src import sec_predictions
        sec_predictions.render(df)
    elif page == "Model Performance & Insights":
        from src import sec_performance
        sec_performance.render()
    else:
        from src import sec_resources
        sec_resources.render()

with st.sidebar:
    st.caption("Dataset: ev_vs_petrol_dataset_v3 (project dataset). Experimental model; not a forecast of "
               "real-world EV adoption.")
st.markdown('<div class="footer">Project by Sai Deepak Patil · Built with Python, Pandas, Scikit-learn, Plotly, '
            "Streamlit · Power BI work is available in the resources page.</div>", unsafe_allow_html=True)
