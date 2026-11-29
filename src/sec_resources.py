"""Section D: Power BI Dashboard & Project Resources."""
import streamlit as st

from . import models
from .style import note, section

ROOT = models.ROOT
FILES = [
    ("Power BI dashboard (PDF)", "assets/dashboard.pdf", "application/pdf", "dashboard.pdf"),
    ("Power BI dashboard (PBIX)", "assets/dashboard.pbix", "application/octet-stream", "dashboard.pbix"),
    ("Project Insights Report (PDF)", "docs/EV_Project_Insights_Report.pdf", "application/pdf", "EV_Project_Insights_Report.pdf"),
    ("Project Insights Report (DOCX)", "docs/EV_Project_Insights_Report.docx",
     "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "EV_Project_Insights_Report.docx"),
    ("Cleaned dataset (CSV)", "data/ev_petrol_prediction_dataset_cleaned.csv", "text/csv", "ev_petrol_prediction_dataset_cleaned.csv"),
]


def _button(col, label, rel, mime, name):
    p = ROOT / rel
    if p.exists():
        col.download_button(f"⬇ {label}", data=p.read_bytes(), file_name=name, mime=mime, width="stretch")
    else:
        col.warning(f"{name} not found in this deployment.")


def render():
    section("Power BI Dashboard & Project Resources",
            "The Power BI work complements this app; it is not recreated here.")
    st.markdown(
        "The original project includes a **5-page Power BI dashboard** with slicers and maps: "
        "*Global EV Market Overview*, *Market and Growth Analysis*, *Economic and Infrastructure Overview*, "
        "*Policy and Environmental Impact*, and *Predictive Insights*. Download the PDF to view it without "
        "Power BI, or the PBIX to open and edit it in **Power BI Desktop**."
    )
    a, b = st.columns(2)
    _button(a, *FILES[0][:1], *FILES[0][1:])
    _button(b, *FILES[1][:1], *FILES[1][1:])
    st.write("")
    st.markdown("##### Other project files")
    cols = st.columns(3)
    for col, f in zip(cols, FILES[2:]):
        _button(col, *f[:1], *f[1:])
    note("Note: the Power BI card 'Total Charging Stations' adds the value on every dataset row. Because each "
         "country-year value is repeated on three vehicle-segment rows, that total is three times the "
         "per-country figure. The Streamlit analytics page counts each country-year once.", warn=True)
    st.caption("The two Jupyter notebooks (random-split and temporal-split versions) are in the repository's `docs/` folder.")
