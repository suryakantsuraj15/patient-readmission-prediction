"""
Clinical Dashboard and Overview Component with Interactive Plotly Visualizations.
Displays department KPIs, interactive risk distribution charts,
top clinical feature importances, and recent patient activity.
"""
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.database.service import HospitalBackendService
from src.ui.styles import render_metric_card
from src.config import FEATURE_IMPORTANCE_PATH


def render_dashboard_view(service: HospitalBackendService):
    """Renders the executive clinical dashboard with Plotly charts."""
    user = st.session_state.get("user", {})

    st.markdown("<div class='main-header'>🏥 Clinical Overview Dashboard</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='sub-header'>Logged in as: <strong>{user.get('full_name', 'Healthcare Staff')}</strong> "
        f"({user.get('role', 'Staff')}) | Department: Inpatient Diabetic Care</div>",
        unsafe_allow_html=True
    )

    # 1. Fetch live metrics from SQLite database
    patients = service.list_patients(limit=1000)
    predictions = service.get_recent_predictions(limit=1000)
    pending_check_ins = service.get_all_pending_check_ins()
    pending_reports = service.get_pending_report_reviews()

    total_patients = len(patients)
    total_preds = len(predictions)

    high_risk_count = sum(1 for p in predictions if p.get("risk_tier") == "High Risk")
    mod_risk_count = sum(1 for p in predictions if p.get("risk_tier") == "Moderate Risk")
    low_risk_count = sum(1 for p in predictions if p.get("risk_tier") == "Low Risk")
    active_follow_ups = sum(1 for p in predictions if p.get("follow_up_status") in ["Scheduled", "Pending"])

    missed_check_ins = [ci for ci in pending_check_ins if ci.get("submission_date") is None]
    unreviewed_check_ins = [ci for ci in pending_check_ins if ci.get("doctor_review_status") == "Pending Review" and ci.get("submission_date") is not None]
    pending_report_count = len(pending_reports)

    # Clinical Alert Banners if patient action is required
    if missed_check_ins or pending_reports or unreviewed_check_ins:
        st.markdown("#### 🚨 Clinical Care Plan Alerts")
        if missed_check_ins:
            st.warning(
                f"⚠️ **{len(missed_check_ins)} Overdue / Missed Patient Check-In(s)**: "
                f"Patients have not logged their weekly recovery vitals on schedule. Check **Patient Records** to follow up."
            )
        if unreviewed_check_ins:
            st.info(
                f"🩺 **{len(unreviewed_check_ins)} Submitted Check-In(s) Awaiting Review**: "
                f"Patients submitted their weekly telemetry. Open **Patient Records** to record physician review notes."
            )
        if pending_reports:
            st.info(
                f"📋 **{pending_report_count} Uploaded Medical Report(s) Awaiting Evaluation**: "
                f"Patients uploaded post-visit diagnostic documents or consultation slips."
            )

    # 2. Render Metric KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_metric_card("Total Registered Patients", f"{total_patients:,}", "#2b6cb0"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card("Total Predictions Evaluated", f"{total_preds:,}", "#4a5568"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_metric_card("High Risk Identified (>=60%)", f"{high_risk_count:,}", "#e53e3e"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_metric_card("Active Follow-Ups", f"{active_follow_ups:,}", "#319795"), unsafe_allow_html=True)

    kpi2_1, kpi2_2, kpi2_3 = st.columns(3)
    with kpi2_1:
        st.markdown(render_metric_card("Missed Patient Check-Ins", f"{len(missed_check_ins):,}", "#dd6b20" if missed_check_ins else "#718096"), unsafe_allow_html=True)
    with kpi2_2:
        st.markdown(render_metric_card("Check-Ins Awaiting Review", f"{len(unreviewed_check_ins):,}", "#2b6cb0" if unreviewed_check_ins else "#718096"), unsafe_allow_html=True)
    with kpi2_3:
        st.markdown(render_metric_card("Reports Pending Review", f"{pending_report_count:,}", "#805ad5" if pending_report_count else "#718096"), unsafe_allow_html=True)

    # 3. Interactive Plotly Charts Section
    st.markdown("### 📊 Interactive Readmission Analytics")

    if total_preds > 0:
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # Donut Chart for Risk Tier Breakdown
            tier_df = pd.DataFrame([
                {"Risk Tier": "High Risk (>=60%)", "Count": high_risk_count, "Color": "#e53e3e"},
                {"Risk Tier": "Moderate Risk (40-59%)", "Count": mod_risk_count, "Color": "#dd6b20"},
                {"Risk Tier": "Low Risk (<40%)", "Count": low_risk_count, "Color": "#38a169"}
            ])
            # Filter zero count tiers
            tier_df = tier_df[tier_df["Count"] > 0]

            fig_donut = px.pie(
                tier_df,
                values="Count",
                names="Risk Tier",
                hole=0.5,
                color="Risk Tier",
                color_discrete_map={
                    "High Risk (>=60%)": "#e53e3e",
                    "Moderate Risk (40-59%)": "#dd6b20",
                    "Low Risk (<40%)": "#38a169"
                },
                title="Patient Cohort Readmission Risk Distribution"
            )
            fig_donut.update_traces(textinfo="percent+label", pull=[0.05 if "High" in t else 0 for t in tier_df["Risk Tier"]])
            fig_donut.update_layout(showlegend=False, margin=dict(t=40, b=10, l=10, r=10), height=320)
            st.plotly_chart(fig_donut, use_container_width=True)

        with chart_col2:
            # Histogram of Readmission Probabilities
            probs = [p["readmission_probability"] * 100 for p in predictions]
            prob_df = pd.DataFrame({"Readmission Probability (%)": probs})

            fig_hist = px.histogram(
                prob_df,
                x="Readmission Probability (%)",
                nbins=12,
                title="Predicted Readmission Probability Distribution",
                color_discrete_sequence=["#3182ce"]
            )
            fig_hist.add_vline(x=40, line_dash="dash", line_color="#dd6b20", annotation_text="Moderate Risk (40%)")
            fig_hist.add_vline(x=60, line_dash="dash", line_color="#e53e3e", annotation_text="High Risk (60%)")
            fig_hist.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=320, bargap=0.1)
            st.plotly_chart(fig_hist, use_container_width=True)

    # 4. Top Feature Importances from Phase 1 Model
    if FEATURE_IMPORTANCE_PATH.exists():
        st.markdown("### 🧬 Top Clinical & Hybrid Feature Drivers (Phase 1 Model)")
        try:
            fi_df = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(10)
            # Make feature names human-readable for clinicians
            clean_names = []
            for feat in fi_df["feature"]:
                f = feat.replace("cat__", "").replace("num__", "").replace("_", " ").title()
                clean_names.append(f)
            fi_df["Clinical Feature"] = clean_names

            fig_bar = px.bar(
                fi_df[::-1],
                x="importance",
                y="Clinical Feature",
                orientation="h",
                title="Top 10 Influential Clinical Factors in Readmission Prediction",
                color="importance",
                color_continuous_scale="Blues"
            )
            fig_bar.update_layout(
                xaxis_title="Relative Feature Importance (Random Forest)",
                yaxis_title="",
                margin=dict(t=40, b=20, l=10, r=10),
                height=350,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        except Exception as e:
            st.caption(f"Could not render feature importance chart: {e}")

    # 5. Patient Quick Search by Patient ID / MRN
    st.markdown("### 🔍 Patient Quick Lookup")
    dash_search = st.text_input("Look up patient records by Patient ID or MRN:", placeholder="e.g. MRN-100001 or 12345", key="dash_p_search")
    if dash_search.strip():
        found = service.search_patients(dash_search.strip(), limit=5)
        if found:
            for p in found:
                p_preds = service.get_patient_history(p["id"])
                latest_pred = p_preds[0] if p_preds else None
                with st.expander(f"👤 {p['name']} (MRN: {p['patient_nbr']} | ID #{p['id']})", expanded=True):
                    dc1, dc2, dc3 = st.columns(3)
                    with dc1:
                        st.write(f"**Demographics**: {p['age_bracket']}, {p['gender']}")
                        st.write(f"**Race**: {p.get('race', 'Missing')}")
                    with dc2:
                        if latest_pred:
                            st.write(f"**Latest Assessment**: {latest_pred['risk_tier']} ({latest_pred['readmission_risk_percent']})")
                            st.write(f"**Follow-Up Status**: {latest_pred.get('follow_up_status') or 'Pending'}")
                        else:
                            st.write("**Latest Assessment**: *No prior assessments*")
                    with dc3:
                        if st.button("Assess This Patient", key=f"dash_btn_assess_{p['id']}"):
                            st.session_state["selected_patient_id"] = p["id"]
                            st.session_state["active_nav"] = "🔬 Clinical Prediction"
                            st.rerun()
        else:
            st.caption("No registered patients found matching that ID or MRN.")

    # 6. Recent Clinical Prediction Activity Table
    st.markdown("### 🕒 Recent Prediction & Follow-Up Activity")
    recent = service.get_recent_predictions(limit=8)

    if recent:
        table_rows = []
        for r in recent:
            table_rows.append({
                "Date & Time": r["created_at"],
                "Patient MRN": r["patient_nbr"],
                "Patient Name": r["patient_name"],
                "30-Day Readmission": "YES (Class 1)" if r.get("predicted_class") == 1 else "NO (Class 0)",
                "Readmission Risk": r["readmission_risk_percent"],
                "Risk Tier": r["risk_tier"],
                "Follow-Up Date": r.get("follow_up_date") or "Unscheduled",
                "Follow-Up Status": r.get("follow_up_status") or "Pending",
                "Attending Doctor": r.get("doctor_name") or "Unassigned"
            })
        df_recent = pd.DataFrame(table_rows)
        st.dataframe(df_recent, use_container_width=True, hide_index=True)
    else:
        st.info("No prediction activity recorded yet. Go to 'Clinical Prediction' to assess patients.")

    # 6. Clinical Disclaimer Banner
    st.markdown("---")
    st.caption(
        "⚕️ **Clinical Decision Support Disclaimer**: This application and its predictive outputs are intended "
        "solely as assistive decision-support tools for healthcare professionals and care coordinators. "
        "Predictions do not constitute a definitive medical diagnosis and should never supersede clinical judgment or hospital protocol."
    )
