"""
Advanced Clinical Analytics and Model Performance Dashboard.
Provides interactive Plotly visualizations of patient cohorts,
cross-model evaluation benchmarks, and clinical driver importances.
"""
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.database.service import HospitalBackendService
from src.config import RESULTS_PATH, FEATURE_IMPORTANCE_PATH
from src.ui.styles import render_metric_card


def render_analytics_view(service: HospitalBackendService):
    """Renders the comprehensive clinical analytics and model benchmark dashboard."""
    st.markdown("<div class='main-header'>📈 Advanced Clinical Analytics & Model Benchmark</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>In-depth population cohort risk analytics, model comparison scorecards, "
        "and clinical driver interpretability based on real stored data.</div>",
        unsafe_allow_html=True
    )

    tab1, tab2, tab3 = st.tabs([
        "🏥 Patient Cohort Analytics",
        "🎯 Model Performance & Evaluation",
        "🧬 Clinical Feature Importance"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Patient Cohort Analytics (Age, Stay, Meds, Prior Admissions)
    # -------------------------------------------------------------------------
    with tab1:
        st.markdown("### 📊 Inpatient Cohort Risk Patterns")
        df_analytics = service.get_analytics_dataframe(limit=2000)

        if df_analytics.empty:
            st.info("No prediction records found in the database. Go to 'Clinical Prediction' to evaluate patients.")
        else:
            # High-level cohort summary metrics
            tot_patients = len(df_analytics)
            avg_risk = df_analytics["readmission_probability"].mean() * 100
            high_risk_pct = (df_analytics["risk_tier"] == "High Risk").mean() * 100
            avg_stay = df_analytics["time_in_hospital"].dropna().mean() if "time_in_hospital" in df_analytics else 0

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(render_metric_card("Analyzed Cohort Size", f"{tot_patients:,}", "#2b6cb0"), unsafe_allow_html=True)
            with m2:
                st.markdown(render_metric_card("Average Cohort Risk", f"{avg_risk:.1f}%", "#4a5568"), unsafe_allow_html=True)
            with m3:
                st.markdown(render_metric_card("High-Risk Ratio", f"{high_risk_pct:.1f}%", "#e53e3e"), unsafe_allow_html=True)
            with m4:
                st.markdown(render_metric_card("Avg Hospital Stay", f"{avg_stay:.1f} Days", "#319795"), unsafe_allow_html=True)

            st.markdown("---")

            # Chart Row 1: Age Brackets and Length of Stay
            col_a1, col_a2 = st.columns(2)

            with col_a1:
                st.markdown("#### 1. Readmission Risk by Age Bracket")
                if "age_bracket" in df_analytics and not df_analytics["age_bracket"].isna().all():
                    age_order = [
                        "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
                        "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
                    ]
                    age_grp = df_analytics.groupby("age_bracket")["readmission_probability"].agg(["mean", "count"]).reset_index()
                    age_grp["mean_pct"] = age_grp["mean"] * 100
                    # Sort by logical age order
                    age_grp["sort_key"] = age_grp["age_bracket"].apply(lambda x: age_order.index(x) if x in age_order else 99)
                    age_grp = age_grp.sort_values("sort_key")

                    fig_age = px.bar(
                        age_grp,
                        x="age_bracket",
                        y="mean_pct",
                        color="mean_pct",
                        color_continuous_scale="Reds",
                        labels={"age_bracket": "Age Bracket", "mean_pct": "Avg Risk Probability (%)"},
                        text_auto=".1f",
                        title="Average 30-Day Readmission Risk Across Age Brackets"
                    )
                    fig_age.update_layout(height=350, margin=dict(t=40, b=20, l=10, r=10), coloraxis_showscale=False)
                    st.plotly_chart(fig_age, use_container_width=True)

            with col_a2:
                st.markdown("#### 2. Length of Hospital Stay vs Readmission Risk")
                if "time_in_hospital" in df_analytics and not df_analytics["time_in_hospital"].isna().all():
                    fig_stay = px.scatter(
                        df_analytics,
                        x="time_in_hospital",
                        y="readmission_probability",
                        color="risk_tier",
                        color_discrete_map={
                            "High Risk": "#e53e3e",
                            "Moderate Risk": "#dd6b20",
                            "Low Risk": "#38a169"
                        },
                        size="number_diagnoses" if "number_diagnoses" in df_analytics else None,
                        hover_data=["patient_name", "patient_nbr"],
                        labels={
                            "time_in_hospital": "Days in Hospital",
                            "readmission_probability": "Readmission Probability",
                            "risk_tier": "Risk Tier"
                        },
                        title="Hospital Length of Stay vs. Readmission Probability"
                    )
                    fig_stay.add_hline(y=0.60, line_dash="dash", line_color="#e53e3e", annotation_text="High Risk Threshold (60%)")
                    fig_stay.add_hline(y=0.40, line_dash="dash", line_color="#dd6b20", annotation_text="Moderate Risk Threshold (40%)")
                    fig_stay.update_layout(height=350, margin=dict(t=40, b=20, l=10, r=10))
                    st.plotly_chart(fig_stay, use_container_width=True)

            # Chart Row 2: Medications & Prior Admissions
            col_b1, col_b2 = st.columns(2)

            with col_b1:
                st.markdown("#### 3. Insulin Regimen & Medication Count Impact")
                if "insulin" in df_analytics and not df_analytics["insulin"].isna().all():
                    ins_grp = df_analytics.groupby("insulin")["readmission_probability"].agg(["mean", "count"]).reset_index()
                    ins_grp["mean_pct"] = ins_grp["mean"] * 100
                    ins_order = ["No", "Steady", "Up", "Down"]
                    ins_grp["sort_key"] = ins_grp["insulin"].apply(lambda x: ins_order.index(x) if x in ins_order else 99)
                    ins_grp = ins_grp.sort_values("sort_key")

                    fig_ins = px.bar(
                        ins_grp,
                        x="insulin",
                        y="mean_pct",
                        color="insulin",
                        color_discrete_map={"No": "#718096", "Steady": "#3182ce", "Up": "#e53e3e", "Down": "#dd6b20"},
                        labels={"insulin": "Insulin Therapy Status", "mean_pct": "Avg Risk (%)"},
                        text_auto=".1f",
                        title="Readmission Probability by Insulin Regimen (Dosage Titration)"
                    )
                    fig_ins.update_layout(height=350, margin=dict(t=40, b=20, l=10, r=10), showlegend=False)
                    st.plotly_chart(fig_ins, use_container_width=True)

            with col_b2:
                st.markdown("#### 4. Prior Inpatient Hospitalizations Impact")
                if "number_inpatient" in df_analytics and not df_analytics["number_inpatient"].isna().all():
                    # Group prior inpatient into categories: 0, 1, 2, 3+
                    df_analytics["prior_inp_grp"] = df_analytics["number_inpatient"].apply(
                        lambda x: "0 Visits" if x == 0 else ("1 Visit" if x == 1 else ("2 Visits" if x == 2 else "3+ Visits"))
                    )
                    inp_order = ["0 Visits", "1 Visit", "2 Visits", "3+ Visits"]
                    inp_grp = df_analytics.groupby("prior_inp_grp")["readmission_probability"].agg(["mean", "count"]).reset_index()
                    inp_grp["mean_pct"] = inp_grp["mean"] * 100
                    inp_grp["sort_key"] = inp_grp["prior_inp_grp"].apply(lambda x: inp_order.index(x) if x in inp_order else 99)
                    inp_grp = inp_grp.sort_values("sort_key")

                    fig_inp = px.bar(
                        inp_grp,
                        x="prior_inp_grp",
                        y="mean_pct",
                        color="mean_pct",
                        color_continuous_scale="Oranges",
                        labels={"prior_inp_grp": "Prior Inpatient Admissions", "mean_pct": "Avg Readmission Risk (%)"},
                        text_auto=".1f",
                        title="Prior Inpatient Burden vs 30-Day Readmission Risk"
                    )
                    fig_inp.update_layout(height=350, margin=dict(t=40, b=20, l=10, r=10), coloraxis_showscale=False)
                    st.plotly_chart(fig_inp, use_container_width=True)

            # Export Cohort Data as CSV
            st.markdown("---")
            csv_data = df_analytics.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Full Clinical Cohort Dataset (CSV)",
                data=csv_data,
                file_name="patient_readmission_cohort_analytics.csv",
                mime="text/csv",
                use_container_width=True
            )

    # -------------------------------------------------------------------------
    # TAB 2: Model Performance & Benchmark Evaluation
    # -------------------------------------------------------------------------
    with tab2:
        st.markdown("### 🎯 Machine Learning Model Comparison & Evaluation Results")
        st.markdown(
            "Evaluation metrics computed on the **unseen 20% test set (13,994 patients)** "
            "using balanced class weights to handle positive class imbalance (~9% early readmissions)."
        )

        if not RESULTS_PATH.exists():
            st.warning("Model comparison results JSON not found. Please run `python run_pipeline.py`.")
        else:
            with open(RESULTS_PATH, "r") as f:
                model_results = json.load(f)

            # Create cross-model comparison DataFrame
            metrics_list = []
            for m_name, m_data in model_results.items():
                metrics_list.append({
                    "Model": m_name,
                    "Accuracy": m_data["accuracy"] * 100,
                    "ROC-AUC": (m_data["roc_auc"] or 0.0) * 100,
                    "Recall (Sensitivity)": m_data["recall"] * 100,
                    "Precision": m_data["precision"] * 100,
                    "F1-Score": m_data["f1_score"] * 100,
                    "Specificity": m_data["specificity"] * 100
                })
            df_perf = pd.DataFrame(metrics_list)

            # Summary Scorecard Table
            st.markdown("#### 1. Cross-Model Evaluation Scorecard")
            st.dataframe(
                df_perf.style.format({
                    "Accuracy": "{:.2f}%",
                    "ROC-AUC": "{:.2f}%",
                    "Recall (Sensitivity)": "{:.2f}%",
                    "Precision": "{:.2f}%",
                    "F1-Score": "{:.2f}%",
                    "Specificity": "{:.2f}%"
                }).highlight_max(subset=["ROC-AUC", "F1-Score", "Accuracy"], color="#c6f6d5"),
                use_container_width=True,
                hide_index=True
            )

            # Interactive Plotly Grouped Bar Chart
            st.markdown("#### 2. Visual Metric Comparison Across Candidate Classifiers")
            df_melted = df_perf.melt(
                id_vars=["Model"],
                value_vars=["Accuracy", "ROC-AUC", "Recall (Sensitivity)", "Precision", "F1-Score", "Specificity"],
                var_name="Metric",
                value_name="Score (%)"
            )

            fig_compare = px.bar(
                df_melted,
                x="Metric",
                y="Score (%)",
                color="Model",
                barmode="group",
                color_discrete_map={
                    "Random Forest": "#2b6cb0",
                    "Gradient Boosting": "#805ad5",
                    "Logistic Regression": "#319795",
                    "Decision Tree": "#d69e2e"
                },
                title="Model Performance Across Key Clinical Metrics (%)"
            )
            fig_compare.update_layout(height=400, margin=dict(t=40, b=20, l=10, r=10), yaxis_range=[0, 100])
            st.plotly_chart(fig_compare, use_container_width=True)

            # Interactive Confusion Matrix Heatmap
            st.markdown("#### 3. Interactive Confusion Matrix Heatmap")
            chosen_cm_model = st.selectbox("Select model to inspect confusion matrix:", list(model_results.keys()), index=2) # Random Forest

            cm_data = model_results[chosen_cm_model]["confusion_matrix"]
            cm_matrix = cm_data["matrix"]

            labels_x = ["Predicted Negative (0)", "Predicted Positive (1)"]
            labels_y = ["Actual Negative (0)", "Actual Positive (1)"]

            fig_cm = go.Figure(data=go.Heatmap(
                z=cm_matrix,
                x=labels_x,
                y=labels_y,
                colorscale="Blues",
                text=[
                    [f"TN: {cm_data['tn']:,}", f"FP: {cm_data['fp']:,}"],
                    [f"FN: {cm_data['fn']:,}", f"TP: {cm_data['tp']:,}"]
                ],
                texttemplate="%{text}",
                textfont={"size": 18}
            ))
            fig_cm.update_layout(
                title=f"Confusion Matrix: {chosen_cm_model} (Test Set = 13,994 Patients)",
                height=350,
                margin=dict(t=40, b=20, l=20, r=20)
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            # Why Random Forest Won
            st.info(
                "💡 **Model Selection Rationale**: Random Forest was chosen as the primary deployment model because it achieved the "
                "highest **ROC-AUC (0.6400)** and highest **F1-Score (0.2192)** while correctly capturing **53.71% of all readmissions (Recall)**. "
                "In clinical readmission prediction with imbalanced outcomes, maximizing ROC-AUC and Recall prevents high-risk patients from being missed."
            )

    # -------------------------------------------------------------------------
    # TAB 3: Clinical Feature Importance
    # -------------------------------------------------------------------------
    with tab3:
        st.markdown("### 🧬 Top Clinical & Hybrid Feature Drivers")
        st.markdown(
            "Feature importance analysis extracted directly from the fitted Random Forest classifier. "
            "Features with prefix `num__` or `cat__` demonstrate how the hybrid domain features contribute to the decision boundary."
        )

        if not FEATURE_IMPORTANCE_PATH.exists():
            st.warning("Feature importance CSV not found. Please train models first.")
        else:
            fi_df = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(15)

            # Clean readable labels
            readable = []
            categories = []
            for feat in fi_df["feature"]:
                clean = feat.replace("cat__", "").replace("num__", "").replace("_", " ").title()
                readable.append(clean)
                if any(x in feat for x in ["burden", "utilizer", "intensity", "per_day", "age_numeric"]):
                    categories.append("Hybrid Feature (Engineered)")
                else:
                    categories.append("Original Clinical Feature")

            fi_df["Feature Name"] = readable
            fi_df["Feature Family"] = categories

            fig_imp = px.bar(
                fi_df[::-1],
                x="importance",
                y="Feature Name",
                color="Feature Family",
                orientation="h",
                color_discrete_map={
                    "Hybrid Feature (Engineered)": "#2b6cb0",
                    "Original Clinical Feature": "#4a5568"
                },
                title="Top 15 Most Influential Predictive Features (Random Forest MDI)"
            )
            fig_imp.update_layout(
                xaxis_title="Relative Feature Importance Score",
                yaxis_title="",
                height=500,
                margin=dict(t=40, b=20, l=10, r=10)
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            st.caption(
                "• **Hybrid Features** (e.g. `Inpatient Burden Ratio`, `High Utilizer`, `Labs Per Day`, `Treatment Intensity`) "
                "synthesize clinical domain interactions that provide strong predictive signal beyond raw counts."
            )
