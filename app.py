# app.py
# Purpose: Modern, user-friendly Streamlit Web App for Customer Churn Prediction
# Supports both Universal Custom Company Mode (any CSV/TSV/JSON) & IBM Telco Benchmark

import io
import os
import sqlite3
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_loader import load_data
from src.eda import run_eda
from src.evaluate import run_evaluation
from src.predict import (
    DB_PATH,
    MODEL_PATH,
    load_model_bundle,
    log_prediction,
    predict_batch,
    predict_customer,
)
from src.universal_churn import (
    detect_id_columns,
    generate_spotify_demo_df,
    load_uploaded_file,
    predict_universal_batch,
    predict_universal_single,
    train_universal_models,
)

# ---------------------------------------------------------
# Page Setup & Custom CSS Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="ChurnGuard AI | Customer Churn Prediction & Retention Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Clean page spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        box-shadow: 0 10px 25px -10px rgba(30, 58, 138, 0.45);
        margin-bottom: 1.1rem;
    }
    .hero-banner h1 {
        margin: 0 0 0.4rem 0;
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0 0 0.9rem 0;
        color: #dbeafe;
        font-size: 1rem;
        line-height: 1.5;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #ffffff;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* Top Pill Navigation Bar */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        background: #ffffff;
        padding: 0.45rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        gap: 0.4rem;
        flex-wrap: wrap;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label {
        background: transparent;
        padding: 0.42rem 0.9rem;
        border-radius: 8px;
        border: 1px solid transparent;
        transition: all 0.15s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
        background: #eff6ff;
        border-color: #bfdbfe;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 0.85rem 1.05rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    /* Prediction Result Card */
    .result-card {
        padding: 1.15rem 1.4rem;
        border-radius: 14px;
        margin: 0.8rem 0 1rem 0;
        border-left: 6px solid;
    }
    .risk-high {
        background: #fef2f2;
        border-color: #dc2626;
        color: #7f1d1d;
    }
    .risk-medium {
        background: #fffbeb;
        border-color: #d97706;
        color: #78350f;
    }
    .risk-low {
        background: #f0fdf4;
        border-color: #16a34a;
        color: #14532d;
    }
    .result-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .result-sub {
        font-size: 0.95rem;
        margin: 0;
    }

    /* Subtle Step Badge */
    .step-pill {
        display: inline-block;
        background: #dbeafe;
        color: #1e40af;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }

    /* Footer */
    .app-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = "data/customer_churn.csv"
RESULTS_PATH = "models/model_results.csv"
CHART_DIR = "data/eda_charts"


def ensure_assets_ready():
    """Ensure baseline Telco model and EDA charts exist on fresh cloud deploys."""
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Preparing baseline ML model for first-time startup..."):
            run_evaluation(DATA_PATH)
    if not os.path.exists(os.path.join(CHART_DIR, "churn_distribution.png")):
        with st.spinner("Generating EDA charts..."):
            run_eda(DATA_PATH)


def render_result_card(churn, probability, risk_level, model_name=""):
    """Display a clean color-coded prediction summary card."""
    if risk_level == "High Risk":
        css_class, icon = "risk-high", "🔴"
    elif risk_level == "Medium Risk":
        css_class, icon = "risk-medium", "🟡"
    else:
        css_class, icon = "risk-low", "🟢"

    verdict = "Likely to Churn (Leave)" if churn == "Yes" else "Likely to Stay (Retained)"
    model_note = f" • Model: {model_name}" if model_name else ""

    st.markdown(
        f"""
        <div class="result-card {css_class}">
            <div class="result-title">{icon} {verdict} — {risk_level}</div>
            <p class="result-sub">
                Estimated Churn Probability: <b>{probability}%</b> &nbsp;|&nbsp;
                Retention Confidence: <b>{100 - probability:.2f}%</b>{model_note}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_retention_tips(customer, prob_pct):
    """Generate practical retention suggestions based on Telco customer profile."""
    tips = []
    if customer["Contract"] == "Month-to-month":
        tips.append("Offer a 1-year or 2-year contract discount (e.g., 15% off) to lock in retention.")
    if customer["tenure"] < 12:
        tips.append("Customer is in the early onboarding window (< 12 months). Assign proactive check-in support.")
    if customer["OnlineSecurity"] == "No" and customer["InternetService"] != "No":
        tips.append("Bundle free or discounted Online Security for 3 months to increase stickiness.")
    if customer["TechSupport"] == "No" and customer["InternetService"] != "No":
        tips.append("Provide priority Tech Support trial to reduce service frustration.")
    if customer["PaymentMethod"] == "Electronic check":
        tips.append("Encourage switching to auto-pay (bank transfer or credit card) with a small bill credit.")
    if customer["MonthlyCharges"] > 75:
        tips.append("Review current plan and suggest a better-value loyalty tier to reduce bill shock.")

    if not tips:
        if prob_pct >= 40:
            tips.append("Schedule a customer satisfaction call and offer a loyalty reward.")
        else:
            tips.append("Customer appears stable. Continue standard engagement and loyalty perks.")
    return tips


ensure_assets_ready()
bundle = load_model_bundle(MODEL_PATH)

# ---------------------------------------------------------
# Hero Banner & Top Navigation Bar
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>📊 ChurnGuard AI — Customer Churn & Retention Analytics</h1>
        <p>Predict which customers are at risk of leaving before they churn. Works out-of-the-box for Telecom <b>or any custom company dataset</b> (Spotify, Banking, SaaS, E-commerce).</p>
        <div class="badge-row">
            <span class="hero-badge">⚡ 3 ML Models Compared</span>
            <span class="hero-badge">📂 CSV • TSV • JSON Supported</span>
            <span class="hero-badge">🎯 Single & Batch Predictions</span>
            <span class="hero-badge">💡 Retention Recommendations</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top Navigation (always visible on desktop and mobile)
page = st.radio(
    "Navigation",
    [
        "🌐 Any Company (Universal)",
        "🏠 Overview",
        "📈 EDA & Insights",
        "🏆 Model Results",
        "🔍 Predict Customer",
        "📁 Batch CSV (Telco)",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

# Helpful Compact Sidebar
with st.sidebar:
    st.markdown("### ℹ️ Quick Guide")
    st.info(
        "**1. Any Company Mode:** Upload your own CSV/TSV/JSON (e.g., Spotify, Netflix, Gym, Bank) or try the 1-click Spotify Demo.\n\n"
        "**2. Telco Tabs:** Explore pre-trained results on 7,043 IBM Telco customers."
    )
    st.markdown("---")
    st.write(f"**Baseline Model:** `{bundle.get('model_name', 'N/A')}`")
    st.write("**Supported Uploads:** `.csv`, `.tsv`, `.txt`, `.json`")


# =========================================================
# PAGE 1: UNIVERSAL MODE (ANY COMPANY / SPOTIFY / SAAS)
# =========================================================
if page == "🌐 Any Company (Universal)":
    st.markdown("#### Train & Predict Churn on Any Business Dataset")
    st.caption(
        "Upload your customer history file below. Our pipeline automatically cleans missing data, encodes categories, "
        "trains 3 ML models, and builds a custom predictor tailored to your exact columns."
    )

    with st.container(border=True):
        st.markdown('<span class="step-pill">STEP 1 • LOAD YOUR DATA</span>', unsafe_allow_html=True)
        src_col1, src_col2 = st.columns([2.1, 1], gap="large")

        with src_col1:
            file_format = st.selectbox(
                "File Format",
                ["Auto-detect", "CSV (Comma-separated)", "Semicolon CSV (;)", "TSV (Tab-separated)", "JSON (.json)"],
                help="Choose 'Auto-detect' for most files, or specify delimiter if your CSV uses semicolons/tabs.",
            )
            uploaded_custom = st.file_uploader(
                "Upload your historical customer file (must include a churn/cancelled/status column)",
                type=["csv", "tsv", "txt", "json"],
                key="universal_uploader",
            )

        with src_col2:
            st.markdown("**No file ready? Try a live demo:**")
            if st.button("🎵 Load Spotify Streaming Demo", width="stretch"):
                st.session_state["universal_df"] = generate_spotify_demo_df()
                st.session_state["universal_source"] = "Spotify Streaming Demo (600 subscribers)"
                st.session_state.pop("universal_trained", None)
            if st.button("📡 Load Telco Churn Demo", width="stretch"):
                st.session_state["universal_df"] = load_data(DATA_PATH)
                st.session_state["universal_source"] = "IBM Telco Dataset (7,043 customers)"
                st.session_state.pop("universal_trained", None)

    if uploaded_custom is not None:
        try:
            st.session_state["universal_df"] = load_uploaded_file(uploaded_custom, file_format)
            st.session_state["universal_source"] = f"Uploaded file: {uploaded_custom.name}"
            st.session_state.pop("universal_trained", None)
        except Exception as e:
            st.error(f"Could not read uploaded file: {e}")

    custom_df = st.session_state.get("universal_df")

    if custom_df is not None:
        st.success(
            f"Loaded **{st.session_state.get('universal_source')}** — "
            f"**{custom_df.shape[0]:,}** rows × **{custom_df.shape[1]}** columns"
        )
        with st.expander("👀 Preview Dataset (first 10 rows)", expanded=False):
            st.dataframe(custom_df.head(10), width="stretch")

        with st.container(border=True):
            st.markdown('<span class="step-pill">STEP 2 • CONFIGURE COLUMNS & TRAIN</span>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)

            cols_list = list(custom_df.columns)
            default_target_idx = len(cols_list) - 1
            for i, col in enumerate(cols_list):
                if any(k in col.lower() for k in ["churn", "left", "cancel", "exit", "attrition"]):
                    default_target_idx = i
                    break

            with c1:
                target_col = st.selectbox(
                    "Target Column (what to predict)",
                    cols_list,
                    index=default_target_idx,
                    help="Select the column that shows whether each customer left or stayed.",
                )

            unique_vals = [str(v) for v in custom_df[target_col].dropna().unique().tolist()]
            default_pos_idx = 0
            for i, val in enumerate(unique_vals):
                if val.lower() in ["yes", "1", "true", "churn", "churned", "cancelled", "left"]:
                    default_pos_idx = i
                    break

            with c2:
                positive_label = st.selectbox(
                    "Value meaning 'Churned'",
                    unique_vals if unique_vals else ["Yes"],
                    index=default_pos_idx if unique_vals else 0,
                    help="Pick the label in your target column that represents a lost customer.",
                )

            with c3:
                guessed_ids = detect_id_columns(custom_df, target_col=target_col)
                available_drop = [c for c in cols_list if c != target_col]
                drop_cols = st.multiselect(
                    "Ignore ID / Name Columns",
                    options=available_drop,
                    default=[c for c in guessed_ids if c in available_drop],
                    help="IDs, emails, or names don't help ML predict churn and are auto-selected to ignore.",
                )

            if st.button("🚀 Train & Compare 3 ML Models", type="primary"):
                try:
                    with st.spinner("Preprocessing features and training Logistic Regression, Decision Tree & Random Forest..."):
                        trained_bundle = train_universal_models(
                            custom_df, target_col, positive_label, drop_cols=drop_cols
                        )
                    st.session_state["universal_trained"] = trained_bundle
                except Exception as e:
                    st.error(f"Training error: {e}")

        trained = st.session_state.get("universal_trained")
        if trained is not None:
            st.markdown("")
            with st.container(border=True):
                st.markdown('<span class="step-pill">STEP 3 • YOUR MODEL PERFORMANCE</span>', unsafe_allow_html=True)

                best_row = trained["results_df"].loc[trained["results_df"]["F1-Score"].idxmax()]
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Best Model Selected", trained["best_name"])
                k2.metric("Test Accuracy", f"{best_row['Accuracy']}%")
                k3.metric("Test F1-Score", f"{best_row['F1-Score']}%")
                k4.metric("Dataset Churn Rate", f"{trained['churn_rate']}%")

                st.markdown("")
                res_col, imp_col = st.columns(2, gap="large")
                with res_col:
                    st.markdown("**Model Comparison (%)**")
                    st.dataframe(trained["results_df"], width="stretch", hide_index=True)

                    model_bytes = io.BytesIO()
                    joblib.dump(
                        {
                            "pipeline": trained["best_pipeline"],
                            "model_name": trained["best_name"],
                            "feature_names": trained["feature_names"],
                        },
                        model_bytes,
                    )
                    st.download_button(
                        label="💾 Download Your Trained Model (.joblib)",
                        data=model_bytes.getvalue(),
                        file_name="custom_churn_model.joblib",
                        mime="application/octet-stream",
                    )

                with imp_col:
                    st.markdown("**Top Churn Drivers in Your Data**")
                    top_imp = trained["importance_df"].head(8).sort_values("Importance", ascending=True)
                    fig, ax = plt.subplots(figsize=(6, 3.6))
                    ax.barh(top_imp["Feature"], top_imp["Importance"], color="#2563eb")
                    ax.set_xlabel("Importance Score")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

            st.markdown("")
            with st.container(border=True):
                st.markdown('<span class="step-pill">STEP 4 • PREDICT NEW CUSTOMERS</span>', unsafe_allow_html=True)
                tab_one, tab_many = st.tabs(["🔍 Predict Single Customer", "📁 Batch Score New File"])

                with tab_one:
                    st.caption("Fill in details for one customer using your dataset's exact columns:")
                    with st.form("universal_single_form"):
                        form_cols = st.columns(3)
                        user_inputs = {}
                        for idx, field in enumerate(trained["feature_schema"]):
                            col_widget = form_cols[idx % 3]
                            with col_widget:
                                if field["type"] == "numeric":
                                    if field["is_int"]:
                                        user_inputs[field["name"]] = st.number_input(
                                            field["name"],
                                            min_value=int(field["min"]),
                                            max_value=int(max(field["max"] * 2, field["min"] + 10)),
                                            value=int(field["default"]),
                                        )
                                    else:
                                        user_inputs[field["name"]] = st.number_input(
                                            field["name"],
                                            min_value=float(field["min"]),
                                            max_value=float(max(field["max"] * 2, field["min"] + 10.0)),
                                            value=float(round(field["default"], 2)),
                                        )
                                else:
                                    user_inputs[field["name"]] = st.selectbox(
                                        field["name"],
                                        options=field["options"],
                                        index=0,
                                    )

                        submit_one = st.form_submit_button("Predict Customer Churn", type="primary")

                    if submit_one:
                        out = predict_universal_single(
                            trained["best_pipeline"], trained["feature_names"], user_inputs
                        )
                        render_result_card(out["churn"], out["probability"], out["risk_level"], trained["best_name"])
                        st.progress(min(int(out["probability"]), 100))

                with tab_many:
                    st.caption("Upload an unlabelled file of active customers (same columns without target) to score everyone at once.")
                    sample_unlabelled = custom_df[trained["feature_names"]].head(15).to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Sample Template Matching Your Columns",
                        data=sample_unlabelled,
                        file_name="your_company_template.csv",
                        mime="text/csv",
                    )
                    batch_fmt = st.selectbox(
                        "New File Format",
                        ["Auto-detect", "CSV (Comma-separated)", "Semicolon CSV (;)", "TSV (Tab-separated)", "JSON (.json)"],
                        key="universal_batch_fmt",
                    )
                    batch_file = st.file_uploader(
                        "Upload New Customer File for Predictions",
                        type=["csv", "tsv", "txt", "json"],
                        key="universal_batch_file",
                    )
                    if batch_file is not None:
                        try:
                            new_df = load_uploaded_file(batch_file, batch_fmt)
                            pred_out = predict_universal_batch(
                                trained["best_pipeline"], trained["feature_names"], new_df
                            )
                            churn_yes = (pred_out["Predicted_Churn"] == "Yes").sum()
                            high_risk = (pred_out["Risk_Level"] == "High Risk").sum()

                            b1, b2, b3 = st.columns(3)
                            b1.metric("Customers Scored", f"{len(pred_out):,}")
                            b2.metric("Predicted to Churn", f"{churn_yes:,}")
                            b3.metric("High Risk", f"{high_risk:,}")

                            st.dataframe(pred_out.head(50), width="stretch")
                            st.download_button(
                                "⬇️ Download Scored Predictions CSV",
                                data=pred_out.to_csv(index=False).encode("utf-8"),
                                file_name="custom_churn_predictions.csv",
                                mime="text/csv",
                                type="primary",
                            )
                        except Exception as e:
                            st.error(f"Batch prediction error: {e}")


# =========================================================
# PAGE 2: OVERVIEW (TELCO DEMO)
# =========================================================
elif page == "🏠 Overview":
    st.markdown("#### IBM Telco Benchmark Overview")

    df = load_data(DATA_PATH)
    if df is not None:
        df_clean = df.copy()
        df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce").fillna(0)

        total_customers = len(df_clean)
        churned_count = (df_clean["Churn"] == "Yes").sum()
        stayed_count = (df_clean["Churn"] == "No").sum()
        churn_rate = (churned_count / total_customers) * 100
        avg_monthly = df_clean["MonthlyCharges"].mean()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Customers", f"{total_customers:,}")
        col2.metric("Churned Customers", f"{churned_count:,}", f"{churn_rate:.2f}% rate")
        col3.metric("Retained Customers", f"{stayed_count:,}")
        col4.metric("Avg Monthly Charge", f"${avg_monthly:.2f}")

        st.markdown("")
        with st.container(border=True):
            st.markdown("#### How the System Works")
            a, b, c, d = st.columns(4)
            a.info("**1. Clean & Encode**\nHandles blank charges, binary flags, and feature scaling.")
            b.info("**2. Visual EDA**\nSurfaces churn patterns by contract, tenure, and billing.")
            c.info("**3. Compare Models**\nEvaluates Logistic Regression, Decision Tree, and Random Forest.")
            d.info("**4. Predict & Retain**\nScores churn risk and suggests targeted retention offers.")

        st.markdown("#### Dataset Preview (First 15 Rows)")
        st.dataframe(df_clean.head(15), width="stretch")


# =========================================================
# PAGE 3: EDA & INSIGHTS
# =========================================================
elif page == "📈 EDA & Insights":
    st.markdown("#### Exploratory Data Analysis & Churn Drivers")
    st.caption("Visual patterns explaining why customers leave in the Telco benchmark dataset.")

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            st.image(f"{CHART_DIR}/churn_distribution.png", width="stretch")
            st.caption("About 26.5% of customers in the dataset left the service.")
        with st.container(border=True):
            st.image(f"{CHART_DIR}/tenure_vs_churn.png", width="stretch")
            st.caption("Customers with short tenure (0–12 months) churn at a much higher rate.")

    with col2:
        with st.container(border=True):
            st.image(f"{CHART_DIR}/churn_by_contract.png", width="stretch")
            st.caption("Month-to-month contracts show the highest churn compared to 1-year and 2-year plans.")
        with st.container(border=True):
            st.image(f"{CHART_DIR}/monthly_charges_vs_churn.png", width="stretch")
            st.caption("Churned customers generally have higher median monthly charges.")

    col3, col4 = st.columns(2, gap="medium")
    with col3:
        with st.container(border=True):
            st.image(f"{CHART_DIR}/correlation_heatmap.png", width="stretch")
            st.caption("Tenure is negatively correlated with churn; MonthlyCharges is positively correlated.")
    with col4:
        fi_path = f"{CHART_DIR}/feature_importance.png"
        if os.path.exists(fi_path):
            with st.container(border=True):
                st.image(fi_path, width="stretch")
                st.caption("Top churn drivers: TotalCharges, MonthlyCharges, tenure, and Contract.")


# =========================================================
# PAGE 4: MODEL RESULTS
# =========================================================
elif page == "🏆 Model Results":
    st.markdown("#### Machine Learning Model Evaluation (Test Set: 1,409 Customers)")

    if os.path.exists(RESULTS_PATH):
        results_df = pd.read_csv(RESULTS_PATH)
    else:
        results_df = pd.DataFrame(bundle.get("metrics", []))

    if not results_df.empty:
        best_row = results_df.loc[results_df["F1-Score"].idxmax()]
        st.success(
            f"🏆 **Best Performing Model:** {best_row['Model']} — "
            f"Accuracy: **{best_row['Accuracy']}%** | Precision: **{best_row['Precision']}%** | "
            f"Recall: **{best_row['Recall']}%** | F1-Score: **{best_row['F1-Score']}%**"
        )

        with st.container(border=True):
            st.markdown("**Evaluation Metrics Comparison (%)**")
            st.dataframe(results_df, width="stretch", hide_index=True)

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        comp_path = f"{CHART_DIR}/model_comparison.png"
        if os.path.exists(comp_path):
            with st.container(border=True):
                st.image(comp_path, width="stretch")
    with col2:
        cm_path = f"{CHART_DIR}/confusion_matrices.png"
        if os.path.exists(cm_path):
            with st.container(border=True):
                st.image(cm_path, width="stretch")


# =========================================================
# PAGE 5: PREDICT SINGLE CUSTOMER (TELCO)
# =========================================================
elif page == "🔍 Predict Customer":
    st.markdown("#### Predict Churn for a Single Telecom Customer")
    st.caption("Enter customer profile details below to calculate churn probability and retention actions.")

    with st.container(border=True):
        with st.form("single_prediction_form"):
            c1, c2, c3 = st.columns(3, gap="medium")

            with c1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=6)
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])

            with c2:
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

            with c3:
                streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=75.0, step=0.5)
                total_charges = st.number_input(
                    "Total Charges ($)", min_value=0.0, max_value=15000.0, value=float(tenure * monthly_charges), step=10.0
                )

            submitted = st.form_submit_button("🔮 Predict Churn Risk", type="primary")

    if submitted:
        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        res = predict_customer(customer_data)
        log_prediction(customer_data, res)

        render_result_card(res["churn"], res["probability"], res["risk_level"], res["model_used"])
        st.progress(min(int(res["probability"]), 100))

        with st.container(border=True):
            st.markdown("#### 💡 Recommended Retention Actions")
            for tip in get_retention_tips(customer_data, res["probability"]):
                st.write(f"- {tip}")

    if os.path.exists(DB_PATH):
        with st.expander("🗄️ Recent Prediction Logs (SQLite)"):
            conn = sqlite3.connect(DB_PATH)
            logs_df = pd.read_sql_query(
                "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 10", conn
            )
            conn.close()
            st.dataframe(logs_df, width="stretch", hide_index=True)


# =========================================================
# PAGE 6: BATCH CSV PREDICTION (TELCO FORMAT)
# =========================================================
elif page == "📁 Batch CSV (Telco)":
    st.markdown("#### Batch Prediction for Telco-Format CSV Files")
    st.caption(
        "Upload a CSV matching the IBM Telco schema (`customerID` and `Churn` columns are optional). "
        "For any other company's format (Spotify, Banking, SaaS), switch to **🌐 Any Company (Universal)** above."
    )

    with st.container(border=True):
        sample_df = load_data(DATA_PATH)
        if sample_df is not None:
            template_csv = sample_df.drop(columns=["Churn"]).head(20).to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Sample Telco CSV Template (20 rows)",
                data=template_csv,
                file_name="sample_customers_template.csv",
                mime="text/csv",
            )

        uploaded_file = st.file_uploader("Choose a Telco CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            user_df = pd.read_csv(uploaded_file)
            required_cols = set(bundle["feature_names"])
            missing_cols = required_cols - set(user_df.columns)

            if missing_cols:
                st.error(
                    f"Missing required Telco columns: {sorted(missing_cols)}. "
                    "Tip: For another company's dataset, use '🌐 Any Company (Universal)' at the top!"
                )
            else:
                pred_df = predict_batch(user_df)
                churn_yes = (pred_df["Predicted_Churn"] == "Yes").sum()
                high_risk = (pred_df["Risk_Level"] == "High Risk").sum()

                c1, c2, c3 = st.columns(3)
                c1.metric("Rows Processed", f"{len(pred_df):,}")
                c2.metric("Predicted to Churn", f"{churn_yes:,}")
                c3.metric("High Risk Customers", f"{high_risk:,}")

                st.dataframe(pred_df.head(50), width="stretch")

                out_csv = pred_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Predictions CSV",
                    data=out_csv,
                    file_name="churn_predictions_output.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as e:
            st.error(f"Could not process uploaded file: {e}")

# ---------------------------------------------------------
# Clean Footer
# ---------------------------------------------------------
st.markdown(
    '<div class="app-footer">ChurnGuard AI • Intelligent Customer Churn Prediction & Retention Analytics System • B.Tech Final-Year Project</div>',
    unsafe_allow_html=True,
)
