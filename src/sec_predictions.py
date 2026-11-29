"""Section B: Machine Learning Predictions (uses saved models, never retrains)."""
import streamlit as st

from . import data, models
from .style import PALETTE, note, section

STATE_PREFIX = "inp_"


def _init_state(meta):
    for f in models.FEATURES:
        key = STATE_PREFIX + f
        if key not in st.session_state:
            st.session_state[key] = float(meta["input_ranges"][f]["median"])


def render(df):
    meta = models.load_meta()
    _init_state(meta)

    section("Predict EV dominance",
            "Enter the seven model inputs, choose a model, and see the predicted class and probability.")
    note("<b>What the classes mean.</b> <b>EV-dominant (1)</b> = a country / vehicle-segment / year where EVs dominate "
         "sales (in this dataset every EV-dominant row has an EV market share above 50%, and every other row has 50% or less); "
         "<b>non-EV-dominant (0)</b> = all other rows. "
         "This is an <b>experimental classification model</b> trained on the supplied dataset. "
         "It is not a forecast of real-world EV adoption.")
    st.write("")

    with st.expander("Optional: fill the inputs from a real row of the dataset"):
        c1, c2, c3 = st.columns([2, 1, 2])
        country = c1.selectbox("Country", sorted(df["country"].unique()), key="ex_country")
        years = sorted(df.loc[df["country"] == country, "year"].unique())
        year = c2.selectbox("Year", years, index=len(years) - 1, key="ex_year")
        rows = df[(df["country"] == country) & (df["year"] == year)]
        c3.write("")
        if c3.button("Fill inputs from this row"):
            r = rows.iloc[0]
            for f in models.FEATURES:
                st.session_state[STATE_PREFIX + f] = float(r[f])
            st.rerun()
        labels = ", ".join(f"{s}: {'EV-dominant' if v == 1 else 'not dominant'}"
                           for s, v in zip(rows["vehicle_segment"], rows["is_ev_dominant"]))
        st.caption(f"Actual labels in the dataset for {country} {year}: {labels}. "
                   "The seven inputs are identical for all three segments, so the models cannot tell segments apart.")

    left, right = st.columns([3, 2], gap="large")
    values = {}
    with left:
        st.markdown("##### Model inputs")
        cols = st.columns(2)
        for i, f in enumerate(models.FEATURES):
            label, unit, lo, hi, step = models.INPUT_SPEC[f]
            values[f] = cols[i % 2].number_input(
                f"{label} ({unit})", min_value=float(lo), max_value=float(hi),
                step=float(step), key=STATE_PREFIX + f,
                help=f"Allowed range {lo:,.2f} to {hi:,.0f}. Training data covered "
                     f"{meta['input_ranges'][f]['min']:,.2f} to {meta['input_ranges'][f]['max']:,.2f}.",
            )
        model_name = st.radio("Model", ["Random Forest", "Logistic Regression"], horizontal=True)

    errors = models.validate_inputs(values)
    with right:
        st.markdown("##### Result")
        if errors:
            for e in errors:
                st.error(e)
            return
        res = models.predict(model_name, values)
        dominant = res["class"] == 1
        color = PALETTE["ev"] if dominant else PALETTE["petrol"]
        label = "EV-dominant (1)" if dominant else "Non-EV-dominant (0)"
        st.markdown(
            f'<div class="result" style="--c:{color}"><div style="color:#64748B;font-size:.8rem">'
            f'{model_name} predicts</div><div class="cls">{label}</div>'
            f'<div style="margin-top:.4rem">Probability EV-dominant: <b>{res["p_dominant"]:.1%}</b><br>'
            f'Probability non-dominant: <b>{res["p_not"]:.1%}</b></div></div>',
            unsafe_allow_html=True,
        )
        st.progress(min(max(res["p_dominant"], 0.0), 1.0), text="Probability of EV-dominant")
        st.caption("Class = probability above 0.5. Both models were trained with balanced class weights, "
                   "so probabilities are not calibrated real-world likelihoods.")
        other = "Logistic Regression" if model_name == "Random Forest" else "Random Forest"
        o = models.predict(other, values)
        st.caption(f"For comparison, {other}: {'EV-dominant' if o['class'] else 'Non-EV-dominant'} "
                   f"({o['p_dominant']:.1%} EV-dominant).")
        for w in models.out_of_range_warnings(values, meta):
            note("⚠️ " + w, warn=True)

    with st.expander("How reliable is this? Read before sharing a result"):
        d = meta["dataset"]
        t = meta["deployed_temporal_split"]
        st.markdown(
            f"- Only **{d['positives']} of {d['rows']:,}** dataset rows are EV-dominant "
            f"({d['share_ev_dominant']:.1%}); the rest are non-dominant. That imbalance makes accuracy misleading.\n"
            f"- These models were trained on years up to 2022 ({t['train_positives']} EV-dominant training rows) "
            f"and tested on 2023–2025 ({t['test_positives']} EV-dominant test rows). Small counts mean the test "
            "results are uncertain.\n"
            "- Inputs are country-level, so they cannot distinguish vehicle segments.\n"
            "- See **Model Performance & Insights** for precision, recall and confusion matrices."
        )
