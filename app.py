"""
app.py
Medical Risk Scoring System -- Streamlit Dashboard

Layout:
  - Sidebar: numeric patient inputs (rectangular controls)
  - Main panel: risk card, statistical inference, calibration / ROC charts
  - Footer tabs: privacy notice and terms of use
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from model import (
    FEATURE_COLS,
    MedicalRiskModelPipeline,
    load_and_preprocess_data,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Medical Risk Scoring System",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS
# Palette:
#   Background : #F8FAFC  (slate-50)
#   Card bg    : #FFFFFF
#   Header     : #1E3A8A  (ocean blue)
#   Text base  : #1E293B  (slate-800)
#   Muted text : #64748B  (slate-500)
#   Border     : #E2E8F0  (slate-200)
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
html, body, [data-testid="stAppViewContainer"] {
    background-color: #F8FAFC;
    color: #1E293B;
    font-family: "Inter", "Segoe UI", Arial, sans-serif;
}
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
[data-testid="stAppViewBlockContainer"] {
    padding-top: 1.25rem;
}

/* Site header */
.site-header {
    background-color: #1E3A8A;
    padding: 22px 28px 20px 28px;
    border-radius: 4px;
    margin-bottom: 22px;
}
.site-header h1 {
    color: #FFFFFF;
    font-size: 1.35rem;
    font-weight: 700;
    margin: 0 0 6px 0;
    line-height: 1.35;
}
.site-header p {
    color: #BAD4EE;
    font-size: 0.82rem;
    margin: 0;
    line-height: 1.55;
}

/* Section heading strip */
.section-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 10px;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 6px;
}

/* Probability card */
.risk-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #1E3A8A;
    border-radius: 4px;
    padding: 20px 22px;
    margin-bottom: 18px;
}
.risk-card .rc-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 4px;
}
.risk-card .rc-value {
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 4px;
}
.risk-card .rc-sub {
    font-size: 0.75rem;
    color: #64748B;
    margin-top: 8px;
    line-height: 1.5;
}

/* Risk badge */
.badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 2px;
    margin-top: 8px;
}
.badge-low  { background: #DCFCE7; color: #15803D; }
.badge-mod  { background: #FEF9C3; color: #854D0E; }
.badge-high { background: #FEE2E2; color: #991B1B; }

/* Conformal box */
.cf-box {
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 4px;
    padding: 16px 18px;
    margin-bottom: 14px;
}
.cf-box .cf-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 6px;
}
.cf-box .cf-set {
    font-size: 1rem;
    font-weight: 600;
    color: #1E3A8A;
}
.cf-box .cf-note {
    font-size: 0.73rem;
    color: #64748B;
    margin-top: 5px;
    line-height: 1.45;
}

/* Stat cards */
.stat-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    padding: 13px 14px;
    text-align: center;
}
.stat-card .sc-label {
    font-size: 0.64rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 3px;
}
.stat-card .sc-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: #1E3A8A;
}

/* Sidebar labels */
[data-testid="stSidebar"] label {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: #334155 !important;
}

/* Footer */
.footer-note {
    font-size: 0.7rem;
    color: #94A3B8;
    text-align: center;
    padding-top: 14px;
    border-top: 1px solid #E2E8F0;
    margin-top: 28px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached pipeline (trains once per server process)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading dataset and training models. This runs once.")
def _load_pipeline():
    df = load_and_preprocess_data()
    pipe = MedicalRiskModelPipeline(df)
    pipe.fit()
    return pipe, df


pipeline, df_full = _load_pipeline()


# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        "<div style='font-size:1rem; font-weight:700; color:#1E3A8A; margin-bottom:14px;'>"
        "Patient Clinical Inputs</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:0.73rem; color:#64748B; margin-bottom:16px;'>"
        "Enter the patient's measured clinical values. All fields are required."
        "</div>",
        unsafe_allow_html=True,
    )

    # Empirical dataset medians for initial input baselines
    medians = df_full.median()

    pregnancies    = st.number_input("Pregnancies",                  min_value=0,    max_value=17,    value=int(medians["Pregnancies"]),    step=1)
    glucose        = st.number_input("Glucose (mg/dL)",              min_value=40,   max_value=200,   value=int(round(medians["Glucose"])), step=1)
    blood_pressure = st.number_input("Blood Pressure (mmHg)",        min_value=40,   max_value=130,   value=int(round(medians["BloodPressure"])), step=1)
    skin_thickness = st.number_input("Skin Thickness (mm)",          min_value=7,    max_value=99,    value=int(round(medians["SkinThickness"])), step=1)
    insulin        = st.number_input("Insulin (mu U/mL)",            min_value=14,   max_value=846,   value=int(round(medians["Insulin"])), step=1)
    bmi            = st.number_input("BMI (kg/m2)",                  min_value=15.0, max_value=67.0,  value=float(round(medians["BMI"], 1)), step=0.1, format="%.1f")
    dpf            = st.number_input("Diabetes Pedigree Function",   min_value=0.07, max_value=2.42,  value=float(round(medians["DiabetesPedigreeFunction"], 2)), step=0.01, format="%.2f")
    age            = st.number_input("Age (years)",                  min_value=21,   max_value=81,    value=int(medians["Age"]),            step=1)

    st.markdown(
        "<hr style='border:none; border-top:1px solid #E2E8F0; margin:16px 0;'>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:0.67rem; color:#94A3B8; line-height:1.5;'>"
        "Outputs are statistical estimates only. They do not constitute a clinical "
        "diagnosis. All results must be reviewed by a qualified medical professional."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------

patient_input = {
    "Pregnancies":             int(pregnancies),
    "Glucose":                 float(glucose),
    "BloodPressure":           float(blood_pressure),
    "SkinThickness":           float(skin_thickness),
    "Insulin":                 float(insulin),
    "BMI":                     float(bmi),
    "DiabetesPedigreeFunction": float(dpf),
    "Age":                     int(age),
}

result      = pipeline.predict_patient(patient_input, alpha=0.10)
prob        = result["point_probability"]
risk_level  = result["risk_level"]
pset_labels = result["prediction_set_labels"]


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
<div class="site-header">
    <h1>Calibrated Diabetes Risk Scoring and Statistical Uncertainty Quantification</h1>
    <p>
        Statistical inference via logistic regression (statsmodels) combined with
        a Random Forest predictive engine (scikit-learn) and Split Conformal
        Prediction (MAPIE) to produce risk estimates with finite-sample coverage
        guarantees. Training dataset: Pima Indians Diabetes (N = 768).
        Conformal calibration target: 90% nominal coverage.
    </p>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Section 1 - Patient probability card + conformal set + metrics row
# ---------------------------------------------------------------------------

st.markdown('<div class="section-label">Risk Assessment Output</div>', unsafe_allow_html=True)

card_col, conformal_col, metrics_col = st.columns([1.05, 1.05, 1.9])

# -- Probability card --
with card_col:
    badge_cls  = "badge-low" if risk_level == "Low" else "badge-mod" if risk_level == "Moderate" else "badge-high"
    prob_color = "#15803D"   if risk_level == "Low" else "#854D0E"   if risk_level == "Moderate" else "#991B1B"
    st.markdown(
        f"""
<div class="risk-card">
    <div class="rc-label">Predicted Diabetes Probability</div>
    <div class="rc-value" style="color:{prob_color};">{prob * 100:.1f}%</div>
    <span class="badge {badge_cls}">{risk_level} Risk</span>
    <div class="rc-sub">
        Point estimate from Random Forest classifier.<br>
        Thresholds: Low &lt; 30%, Moderate 30-60%, High &gt; 60%.
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

# -- Conformal prediction set --
with conformal_col:
    if len(pset_labels) == 0:
        set_display = "{ empty set }"
        set_note    = (
            "No class can be asserted at the 90% coverage level. "
            "The feature profile lies outside calibrated bounds."
        )
    elif len(pset_labels) == 1:
        set_display = "{ " + pset_labels[0] + " }"
        set_note    = (
            "Singleton set. At 90% nominal coverage the model "
            "asserts this outcome with statistical confidence."
        )
    else:
        set_display = "{ No Diabetes, Diabetes }"
        set_note    = (
            "Both classes are retained. The model is uncertain "
            "at this feature configuration. Confirmatory testing "
            "is indicated before any clinical decision."
        )

    st.markdown(
        f"""
<div class="cf-box">
    <div class="cf-label">90% Conformal Prediction Set</div>
    <div class="cf-set">{set_display}</div>
    <div class="cf-note">{set_note}</div>
</div>
<div class="cf-box">
    <div class="cf-label">Coverage Guarantee</div>
    <div class="cf-set" style="font-size:0.87rem; color:#1E293B; font-weight:500;">
        The true outcome is contained in the prediction set with
        probability at least 90% under the exchangeability assumption,
        independent of the data distribution.
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

# -- Test-set performance metrics row --
with metrics_col:
    y_pred_test  = pipeline.rf_model.predict(pipeline.X_test)
    y_proba_test = pipeline.rf_model.predict_proba(pipeline.X_test)[:, 1]

    acc  = accuracy_score(pipeline.y_test, y_pred_test)
    roc  = roc_auc_score(pipeline.y_test, y_proba_test)
    prec = precision_score(pipeline.y_test, y_pred_test)
    rec  = recall_score(pipeline.y_test, y_pred_test)
    f1   = f1_score(pipeline.y_test, y_pred_test)

    st.markdown(
        "<div class='section-label' style='margin-bottom:9px;'>"
        "Test Set Performance (n = 154, 20% stratified hold-out)</div>",
        unsafe_allow_html=True,
    )
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    for col, lbl, val in [
        (mc1, "Accuracy",  f"{acc:.3f}"),
        (mc2, "ROC-AUC",   f"{roc:.3f}"),
        (mc3, "Precision", f"{prec:.3f}"),
        (mc4, "Recall",    f"{rec:.3f}"),
        (mc5, "F1 Score",  f"{f1:.3f}"),
    ]:
        with col:
            st.markdown(
                f"""
<div class="stat-card">
    <div class="sc-label">{lbl}</div>
    <div class="sc-value">{val}</div>
</div>
""",
                unsafe_allow_html=True,
            )


st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 2 - Odds Ratios
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="section-label">Statistical Inference: Logistic Regression Odds Ratios</div>',
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='font-size:0.78rem; color:#64748B; margin-bottom:12px;'>"
    "Odds ratios (exp(beta)) and 95% Wald confidence intervals from a statsmodels "
    "Logit model fitted on standardised features. An OR greater than 1 indicates "
    "increased odds of the Diabetes outcome. Dark blue bars: p &lt; 0.05."
    "</p>",
    unsafe_allow_html=True,
)

odds_df  = pipeline.odds_ratio_df.copy()
chart_df = odds_df[odds_df["Feature"] != "const"].reset_index(drop=True)
chart_df = chart_df.sort_values("OddsRatio", ascending=True)
chart_df["sig"] = chart_df["p_value"] < 0.05

bar_colors = ["#1E3A8A" if s else "#94A3B8" for s in chart_df["sig"]]

fig_or = go.Figure()
fig_or.add_trace(
    go.Bar(
        x=chart_df["OddsRatio"],
        y=chart_df["Feature"],
        orientation="h",
        marker_color=bar_colors,
        error_x=dict(
            type="data",
            symmetric=False,
            array=(chart_df["CI_97.5%"] - chart_df["OddsRatio"]).values,
            arrayminus=(chart_df["OddsRatio"] - chart_df["CI_2.5%"]).values,
            color="#475569",
            thickness=1.5,
            width=5,
        ),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "OR: %{x:.3f}<br>"
            "95% CI: [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<br>"
            "p-value: %{customdata[2]:.4f}<extra></extra>"
        ),
        customdata=chart_df[["CI_2.5%", "CI_97.5%", "p_value"]].values,
    )
)
fig_or.add_vline(
    x=1.0,
    line_width=1.5,
    line_dash="dash",
    line_color="#EF4444",
    annotation_text="OR = 1.0 (no effect)",
    annotation_font_size=10,
    annotation_font_color="#EF4444",
    annotation_position="top right",
)
fig_or.update_layout(
    height=330,
    margin=dict(l=0, r=20, t=10, b=30),
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#F8FAFC",
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color="#1E293B"),
    xaxis=dict(title="Odds Ratio (exp(beta))", title_font_size=11, gridcolor="#E2E8F0", zeroline=False),
    yaxis=dict(title="", tickfont_size=12),
    showlegend=False,
)

or_chart_col, or_table_col = st.columns([1.4, 1])

with or_chart_col:
    st.plotly_chart(fig_or, use_container_width=True)  # noqa: deprecated-arg
    st.markdown(
        "<div style='font-size:0.68rem; color:#94A3B8;'>"
        "Dark blue: p &lt; 0.05. Grey: p >= 0.05. "
        "Error bars show 95% Wald confidence intervals."
        "</div>",
        unsafe_allow_html=True,
    )

with or_table_col:
    st.markdown(
        "<div style='font-size:0.7rem; font-weight:700; color:#64748B;"
        " text-transform:uppercase; letter-spacing:0.07em; margin-bottom:8px;'>"
        "Coefficient Table</div>",
        unsafe_allow_html=True,
    )
    disp = odds_df[["Feature", "OddsRatio", "CI_2.5%", "CI_97.5%", "p_value"]].copy()
    disp.columns = ["Feature", "OR", "CI 2.5%", "CI 97.5%", "p-value"]

    def _pval_color(val):
        if val < 0.001:
            return "color: #991B1B; font-weight: 700;"
        if val < 0.05:
            return "color: #1E3A8A; font-weight: 600;"
        return "color: #64748B;"

    styled = disp.style.format(
        {"OR": "{:.3f}", "CI 2.5%": "{:.3f}", "CI 97.5%": "{:.3f}", "p-value": "{:.4f}"}
    ).map(_pval_color, subset=["p-value"])

    st.dataframe(styled, use_container_width=True, height=325, hide_index=True)


st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 3 - Calibration + ROC
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="section-label">Model Calibration: Predicted Risk vs. Observed Outcomes</div>',
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='font-size:0.78rem; color:#64748B; margin-bottom:12px;'>"
    "Reliability diagram: the test set is sorted by predicted probability and "
    "divided into decile bins. Each bin shows mean predicted probability against "
    "the observed fraction of positive outcomes. A perfectly calibrated model "
    "follows the diagonal. The ROC curve is shown alongside."
    "</p>",
    unsafe_allow_html=True,
)

cal_col, roc_col = st.columns(2)

# Reliability diagram
with cal_col:
    n_bins   = 10
    sort_idx = np.argsort(y_proba_test)
    p_sorted = y_proba_test[sort_idx]
    y_sorted = pipeline.y_test[sort_idx]
    bins     = np.array_split(np.arange(len(p_sorted)), n_bins)
    mean_pred = [p_sorted[b].mean() for b in bins]
    frac_pos  = [y_sorted[b].mean() for b in bins]

    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="#CBD5E1", dash="dash", width=1.5),
        name="Perfect calibration",
    ))
    fig_cal.add_trace(go.Scatter(
        x=mean_pred, y=frac_pos,
        mode="lines+markers",
        line=dict(color="#1E3A8A", width=2),
        marker=dict(size=7, color="#1E3A8A"),
        name="Random Forest",
        hovertemplate="Mean predicted: %{x:.3f}<br>Fraction positive: %{y:.3f}<extra></extra>",
    ))
    fig_cal.update_layout(
        height=300,
        margin=dict(l=0, r=10, t=10, b=40),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color="#1E293B"),
        xaxis=dict(title="Mean Predicted Probability", range=[0, 1], gridcolor="#E2E8F0", title_font_size=11),
        yaxis=dict(title="Fraction of Positive Outcomes", range=[0, 1], gridcolor="#E2E8F0", title_font_size=11),
        legend=dict(font_size=10, x=0.02, y=0.96, bgcolor="rgba(248,250,252,0.9)", bordercolor="#E2E8F0", borderwidth=1),
    )
    st.plotly_chart(fig_cal, use_container_width=True)

# ROC curve
with roc_col:
    fpr, tpr, _ = roc_curve(pipeline.y_test, y_proba_test)
    roc_val     = sk_auc(fpr, tpr)

    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="#CBD5E1", dash="dash", width=1.5),
        name="No skill (AUC = 0.50)",
    ))
    fig_roc.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        line=dict(color="#1E3A8A", width=2),
        fill="tozeroy",
        fillcolor="rgba(15, 76, 129, 0.08)",
        name=f"Random Forest (AUC = {roc_val:.3f})",
        hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
    ))
    fig_roc.update_layout(
        height=300,
        margin=dict(l=0, r=10, t=10, b=40),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color="#1E293B"),
        xaxis=dict(title="False Positive Rate", range=[0, 1], gridcolor="#E2E8F0", title_font_size=11),
        yaxis=dict(title="True Positive Rate", range=[0, 1], gridcolor="#E2E8F0", title_font_size=11),
        legend=dict(font_size=10, x=0.28, y=0.12, bgcolor="rgba(248,250,252,0.9)", bordercolor="#E2E8F0", borderwidth=1),
    )
    st.plotly_chart(fig_roc, use_container_width=True)


st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 4 - Legal and compliance tabs
# ---------------------------------------------------------------------------

st.markdown('<div class="section-label">Legal and Compliance</div>', unsafe_allow_html=True)

legal_tab, terms_tab = st.tabs(["Privacy Notice", "Terms and Conditions"])

with legal_tab:
    st.markdown(
        """
**Data Handling and Privacy Notice**

*Effective date: 2025-01-01*

**Scope**

This notice applies to all data entered into the Medical Risk Scoring System
(the "Tool"). The Tool is operated for research and educational purposes only.

**Data collected**

The Tool processes only the clinical parameter values entered by the user in the
sidebar controls during an active browser session. No data is transmitted to
external servers, stored in a database, or retained after the session ends.

**Session data**

Input values are held exclusively in Streamlit session state for the duration of
the active session. No cookies or persistent identifiers are set or read.

**Personally identifiable information**

The Tool does not collect, process, or store any personally identifiable
information (PII). Users must not enter real patient names, identification
numbers, or other identifying information into any input field.

**Third-party services**

The Tool downloads the Pima Indians Diabetes dataset from a public GitHub mirror
operated by Jason Brownlee (machinelearningmastery.com) during initial model
training. No user-entered data is included in that request.

**Your rights**

Because no personal data is retained, data erasure, correction, or access
requests are not applicable. For general enquiries, contact the system
administrator.
"""
    )

with terms_tab:
    st.markdown(
        """
**Terms and Conditions of Use**

*Effective date: 2025-01-01*

**1. Purpose and scope**

The Medical Risk Scoring System is a decision-support research tool developed
to demonstrate statistical modelling and conformal prediction methods on
publicly available clinical data. It is not a regulated medical device and is
not intended for clinical use.

**2. No medical advice**

The outputs of this Tool, including predicted probabilities, risk
classifications, and conformal prediction sets, do not constitute medical
advice, a clinical diagnosis, or a treatment recommendation. All outputs must
be reviewed and interpreted by a qualified medical professional before any
clinical decision is made.

**3. Limitation of liability**

The developers and operators of this Tool accept no liability for any clinical,
financial, or other harm arising from reliance on the Tool's outputs. Use of
the Tool is entirely at the user's own risk.

**4. Data accuracy**

The model was trained on the Pima Indians Diabetes dataset (N = 768), a
historical dataset with known limitations including restricted demographic
representation. Predictive accuracy may not generalise to other populations
or clinical settings.

**5. Regulatory status**

This Tool has not been cleared or approved by any medical device regulatory
authority, including but not limited to the U.S. Food and Drug Administration
(FDA) or the European Medicines Agency (EMA). It must not be used as a
standalone basis for screening, diagnosis, or treatment decisions.

**6. Acceptable use**

Users may use the Tool for educational, research, and methodological evaluation
purposes. Use involving real patient data, binding clinical decisions, or
redistribution without attribution is prohibited.

**7. Governing law**

These terms are governed by the laws of the jurisdiction in which the Tool is
deployed. Disputes arising from use of the Tool are subject to the exclusive
jurisdiction of the relevant courts.

By using the Tool, you confirm that you have read, understood, and agreed to
these Terms and Conditions.
"""
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown(
    "<div class='footer-note'>"
    "Medical Risk Scoring System with Uncertainty Quantification | "
    "Pima Indians Diabetes Dataset (UCI / Brownlee mirror) | "
    "scikit-learn, statsmodels, MAPIE, Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
