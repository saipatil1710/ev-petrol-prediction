"""Section C: Model Performance and Insights."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import models
from .charts import LAYOUT
from .style import PALETTE, kpi, note, section

ROOT = models.ROOT

# Numbers exactly as written in the Project Insights Report (typed in by the project owner's brief).
DOCUMENTED = {
    "Random Forest accuracy": (0.983, "accuracy", "random_forest"),
    "Random Forest ROC-AUC": (0.66, "roc_auc_from_labels", "random_forest"),
    "Random Forest EV-dominant recall": (0.33, "recall_class1", "random_forest"),
    "Random Forest EV-dominant precision": (0.50, "precision_class1", "random_forest"),
    "Logistic Regression accuracy": (0.972, "accuracy", "logistic_regression"),
    "Logistic Regression ROC-AUC": (0.49, "roc_auc_from_labels", "logistic_regression"),
}


def confusion_fig(cm, title, color):
    labels = ["Not dominant", "EV dominant"]
    fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "#FFFFFF"], [1, color]],
                               showscale=False, text=cm, texttemplate="%{text}",
                               textfont=dict(size=22), hovertemplate="Actual %{y}<br>Predicted %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Actual")
    fig.update_xaxes(title="Predicted")
    fig.update_layout(title=title, height=340, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
    return fig


def _metric_table(block):
    rows = []
    for key, name in [("logistic_regression", "Logistic Regression"), ("random_forest", "Random Forest")]:
        m = block[key]
        rows.append({"Model": name, "Accuracy": m["accuracy"], "Precision (EV-dom.)": m["precision_class1"],
                     "Recall (EV-dom.)": m["recall_class1"], "F1 (EV-dom.)": m["f1_class1"],
                     "F1 (macro)": m["f1_macro"], "ROC-AUC (from labels)": m["roc_auc_from_labels"],
                     "ROC-AUC (from probabilities)": m["roc_auc_from_probabilities"]})
    return pd.DataFrame(rows)


def _render_block(block, importance_title_note=""):
    lr, rf = block["logistic_regression"], block["random_forest"]
    st.caption(f"{block['description']} · train {block['train_rows']} rows ({block['train_positives']} EV-dominant) · "
               f"test {block['test_rows']} rows ({block['test_positives']} EV-dominant)")

    for name, m, color in [("Logistic Regression", lr, PALETTE["accent"]), ("Random Forest", rf, PALETTE["ev"])]:
        st.markdown(f"**{name}**")
        c = st.columns(5)
        kpi(c[0], "Accuracy", f"{m['accuracy']:.1%}", "can mislead (imbalance)", "#64748B")
        kpi(c[1], "Precision (EV-dom.)", f"{m['precision_class1']:.2f}", "of predicted EV-dominant, share correct", color)
        kpi(c[2], "Recall (EV-dom.)", f"{m['recall_class1']:.2f}", "of actual EV-dominant, share found", color)
        kpi(c[3], "F1 (EV-dom.)", f"{m['f1_class1']:.2f}", "balance of precision & recall", color)
        kpi(c[4], "ROC-AUC", f"{m['roc_auc_from_labels']:.2f}", f"from labels · {m['roc_auc_from_probabilities']:.2f} from probabilities", color)
        st.write("")

    section("Logistic Regression vs Random Forest")
    st.dataframe(_metric_table(block), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ["Accuracy", "Precision (EV-dom.)", "Recall (EV-dom.)", "F1 (EV-dom.)",
                                          "F1 (macro)", "ROC-AUC (from labels)", "ROC-AUC (from probabilities)"]})
    t = _metric_table(block).melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(t, x="Metric", y="Score", color="Model", barmode="group",
                 color_discrete_map={"Logistic Regression": PALETTE["accent"], "Random Forest": PALETTE["ev"]},
                 title="Metric comparison")
    fig.update_layout(**LAYOUT)
    st.plotly_chart(fig, width="stretch")

    section("Confusion matrices", "Rows = actual class, columns = predicted class.")
    a, b = st.columns(2)
    a.plotly_chart(confusion_fig(lr["confusion_matrix"], "Logistic Regression", PALETTE["accent"]), width="stretch")
    b.plotly_chart(confusion_fig(rf["confusion_matrix"], "Random Forest", PALETTE["ev"]), width="stretch")


def _importance(meta, block_key):
    section("Feature importance")
    block = meta[block_key]
    a, b = st.columns(2)
    rf_imp = pd.Series(block["rf_feature_importance"]).sort_values()
    f1 = px.bar(rf_imp, orientation="h", labels={"value": "Importance", "index": ""},
                title="Random Forest feature importance", color_discrete_sequence=[PALETTE["ev"]])
    f1.update_layout(showlegend=False, **{k: v for k, v in LAYOUT.items() if k != "legend"})
    a.plotly_chart(f1, width="stretch")
    if "lr_coefficients_standardised" in block:
        coef = pd.Series(block["lr_coefficients_standardised"]).sort_values()
        f2 = px.bar(coef, orientation="h", labels={"value": "Coefficient (standardised inputs)", "index": ""},
                    title="Logistic Regression coefficients", color_discrete_sequence=[PALETTE["accent"]])
        f2.update_layout(showlegend=False, **{k: v for k, v in LAYOUT.items() if k != "legend"})
        b.plotly_chart(f2, width="stretch")
    else:
        b.info("Logistic Regression coefficients are shown for the deployed (scaled) model only; this setup was "
               "trained on unscaled inputs, so its raw coefficients are not comparable.")
    st.caption("Importance shows how much a model relied on a feature. It does not prove cause and effect.")


def render():
    meta = models.load_meta()
    d = meta["dataset"]
    section("Model performance and insights", "Read the imbalance and limitation notes before the scores.")
    note(f"<b>Class imbalance.</b> Only {d['positives']} of {d['rows']:,} rows ({d['share_ev_dominant']:.1%}) are "
         f"EV-dominant; {d['share_non_dominant']:.1%} are not. A model that always says 'not dominant' scores about "
         f"{d['share_non_dominant']:.0%} accuracy, so <b>accuracy alone is not evidence of a reliable model</b>. "
         "Look at recall and precision for the EV-dominant class, and note how few positive cases each test set has.",
         warn=True)
    st.write("")

    tab1, tab2, tab3 = st.tabs(["Deployed models (2023–2025 test)", "Report setup (random 30% test)", "Report vs reproduced"])

    with tab1:
        _render_block(meta["deployed_temporal_split"])
        _importance(meta, "deployed_temporal_split")
        note("These are the models behind the prediction page: trained on years up to 2022 and tested on 2023–2025 "
             "(Notebook 2 setup, with feature scaling for Logistic Regression and balanced class weights). "
             f"The test period has only {meta['deployed_temporal_split']['test_positives']} EV-dominant rows, so these "
             "scores are uncertain and may not hold on other data. This is an experimental model, not a validated "
             "forecast of real-world EV adoption.")

    with tab2:
        _render_block(meta["report_random_split"])
        _importance(meta, "report_random_split")
        note("This is the setup that produces the figures in the Insights Report: a random 70/30 split with no "
             "class weights. Because rows from every year appear in both train and test, it is <b>not</b> a "
             "forward-in-time test. These models are re-evaluated here for comparison and are not used for predictions.",
             warn=True)
        with st.expander("Original confusion-matrix images from the notebook"):
            a, b = st.columns(2)
            for col, fn, cap in [(a, "logistic_regression_confusion_matrix_original.png", "Logistic Regression"),
                                 (b, "random_forest_confusion_matrix_original.png", "Random Forest")]:
                p = ROOT / "assets" / fn
                if p.exists():
                    col.image(str(p), caption=cap)

    with tab3:
        st.markdown("Figures from the Insights Report next to what this project computed when re-running the "
                    "random-split notebook setup (`scripts/train_models.py`).")
        rs = meta["report_random_split"]
        rows = []
        for name, (doc, key, model) in DOCUMENTED.items():
            got = rs[model][key]
            ok = abs(got - doc) <= 0.006
            rows.append({"Metric": name, "Report": doc, "Re-computed": round(got, 4),
                         "Match": "✅ reproduced" if ok else "❌ not reproduced"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(
            "**What this shows**\n"
            "- All Random Forest figures reproduce exactly (352 / 2 / 4 / 2 confusion matrix).\n"
            "- The Logistic Regression figures (97.2% accuracy, 0.49 ROC-AUC) did **not** reproduce here: this run's "
            "unscaled Logistic Regression predicts 'not dominant' for every test row (98.3% accuracy, ROC-AUC 0.50). "
            "Unscaled Logistic Regression is sensitive to library versions, which may explain the difference.\n"
            "- The report labels its confusion matrix as the 2023–2025 test set, but its numbers (360 test rows) come from "
            "the random split. The 2023–2025 test set has 225 rows.\n"
            "- The ROC-AUC values in the report were computed from hard 0/1 predictions. Using predicted probabilities "
            "gives different, usually higher, values (shown in the tables above).\n"
            f"- The dataset has {d['countries']} countries (the report text says 10) and {d['share_ev_dominant']:.1%} "
            f"EV-dominant rows ({d['share_non_dominant']:.1%} non-dominant; the report mentions both ~98% and 92.5%)."
        )
