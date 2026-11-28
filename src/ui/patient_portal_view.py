"""
Patient Portal Component.
Dedicated, secure self-service portal for enrolled patients to view their
discharge care plan, manage in-app reminders, submit weekly post-discharge check-ins,
and upload medical consultation slips or lab reports.
Strictly isolated to the authenticated patient's own records.
"""
from pathlib import Path
import streamlit as st
import pandas as pd
from datetime import datetime

from src.database.service import HospitalBackendService
from src.ui.styles import render_metric_card, render_risk_badge


def render_patient_portal_view(service: HospitalBackendService, patient_user: dict):
    """Renders the dedicated Patient Portal interface."""
    patient_id = patient_user["id"]
    patient = service.get_patient(patient_id)

    if not patient:
        st.error("Patient profile not found. Please re-authenticate.")
        return

    # Header and Profile Banner
    st.markdown(
        f"<div class='main-header'>👤 Welcome, {patient['name']}</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<div class='sub-header'>Personal Patient Healthcare & Recovery Portal | MRN: <strong>{patient['patient_nbr']}</strong></div>",
        unsafe_allow_html=True
    )

    # Demographic & Medical Identity Card
    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(render_metric_card("MRN / Patient ID", str(patient["patient_nbr"]), "#2b6cb0"), unsafe_allow_html=True)
        with c2:
            st.markdown(render_metric_card("Blood Group", str(patient.get("blood_group") or "Unknown"), "#c53030"), unsafe_allow_html=True)
        with c3:
            st.markdown(render_metric_card("Demographics", f"{patient['gender']}, {patient['age_bracket']}", "#4a5568"), unsafe_allow_html=True)
        with c4:
            st.markdown(render_metric_card("Contact Phone", str(patient.get("contact_number") or "Not on file"), "#2c7a7b"), unsafe_allow_html=True)

    if patient.get("address"):
        st.caption(f"📍 **Registered Address**: {patient['address']}")

    # 1. Active In-App Reminders & Care Plan Alerts
    reminders = service.get_patient_reminders(patient_id)
    if reminders:
        st.markdown("### 🔔 In-App Reminders & Scheduled Follow-Ups")
        for rem in reminders[:3]:
            st.info(
                f"📅 **{rem['reminder_type']}** (Due: **{rem['due_date']}**) — *Channel: {rem['channel']}*\n\n"
                f"{rem['message_text']}"
            )

    # 2. Latest Discharge Care Plan & Readmission Risk
    history = service.get_patient_history(patient_id)
    latest_pred = history[0] if history else None

    if latest_pred:
        with st.expander("📋 Your Latest Hospital Discharge Plan & Recovery Guidance", expanded=True):
            pc1, pc2 = st.columns([1, 2])
            with pc1:
                st.markdown(f"**Discharge Assessment**: {render_risk_badge(latest_pred['risk_tier'])}", unsafe_allow_html=True)
                st.write(f"**Follow-Up Date**: {latest_pred.get('follow_up_date') or 'Routine follow-up'}")
                st.write(f"**Follow-Up Status**: `{latest_pred.get('follow_up_status') or 'Scheduled'}`")
                st.write(f"**Attending Physician**: {latest_pred.get('doctor_name') or 'Clinical Care Team'}")
            with pc2:
                st.markdown(f"**Clinical Recommendation**:\n> {latest_pred['clinical_recommendation']}")
                if latest_pred.get("follow_up_notes"):
                    st.markdown(f"**Doctor's Discharge Instructions**:\n> {latest_pred['follow_up_notes']}")

    st.markdown("---")

    # Tabs for Patient Functions
    tab1, tab2, tab3 = st.tabs([
        "📝 Weekly Health Check-Ins",
        "📤 Upload Medical & Lab Reports",
        "📜 Past Check-In & Document History"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Weekly Health Check-Ins
    # -------------------------------------------------------------------------
    with tab1:
        st.markdown("### Post-Discharge Weekly Health Telemetry")
        st.write(
            "Logging weekly updates helps your clinical care team monitor your recovery, "
            "review your blood glucose and vital signs, and prevent hospital readmission."
        )

        check_ins = service.get_patient_check_ins(patient_id)

        # If no check-ins scheduled, allow patient to create a check-in slot
        if not check_ins:
            st.info("No post-discharge check-in schedule found for your profile. You can start your Week 1 check-in now.")
            if st.button("Start Weekly Recovery Check-Ins"):
                service.schedule_patient_check_ins(patient_id, num_weeks=4)
                st.success("Scheduled 4 weekly recovery check-in milestones!")
                st.rerun()
            check_ins = service.get_patient_check_ins(patient_id)

        if check_ins:
            # Find check-ins that are pending submission
            pending_check_ins = [ci for ci in check_ins if ci["submission_date"] is None]
            
            if pending_check_ins:
                ci_to_submit = pending_check_ins[0]
                st.markdown(f"#### Log Health Data for Week {ci_to_submit['week_number']} (Scheduled: {ci_to_submit['scheduled_date']})")
                
                with st.form("weekly_check_in_form"):
                    f_col1, f_col2 = st.columns(2)
                    with f_col1:
                        symptom_status = st.selectbox(
                            "Overall Health & Symptoms*",
                            options=["Stable", "Mild Symptoms", "Worsened"],
                            help="Select your general recovery and symptom trend."
                        )
                        visited_doctor = st.selectbox(
                            "Have you visited your primary care doctor since discharge?*",
                            options=["Yes", "No", "Not Yet"]
                        )
                        home_temp = st.number_input(
                            "Body Temperature (°F) (Optional)",
                            min_value=90.0, max_value=110.0, value=98.6, step=0.1
                        )

                    with f_col2:
                        home_sugar = st.number_input(
                            "Fasting or Random Blood Sugar (mg/dL) (Optional)",
                            min_value=20.0, max_value=600.0, value=120.0, step=1.0
                        )
                        bp_c1, bp_c2 = st.columns(2)
                        with bp_c1:
                            home_sys = st.number_input("Systolic BP", min_value=60, max_value=240, value=120, step=1)
                        with bp_c2:
                            home_dia = st.number_input("Diastolic BP", min_value=40, max_value=140, value=80, step=1)

                    patient_notes = st.text_area(
                        "Patient Health Notes / Questions for Doctor",
                        placeholder="e.g. Taking prescribed insulin steadily. Experienced mild dizziness yesterday morning after breakfast."
                    )

                    ci_submit = st.form_submit_button("Submit Weekly Health Update", use_container_width=True)

                    if ci_submit:
                        try:
                            ok = service.submit_patient_check_in(
                                check_in_id=ci_to_submit["id"],
                                patient_id=patient_id,
                                symptom_status=symptom_status,
                                home_blood_sugar=home_sugar,
                                home_systolic_bp=home_sys,
                                home_diastolic_bp=home_dia,
                                home_temperature=home_temp,
                                visited_doctor=visited_doctor,
                                patient_notes=patient_notes.strip() if patient_notes else None
                            )
                            if ok:
                                st.success("Weekly health telemetry submitted successfully! Your doctor has been notified for review.")
                                st.rerun()
                            else:
                                st.error("Could not record check-in. Please try again.")
                        except Exception as e:
                            st.error(f"Submission Error: {e}")
            else:
                st.success("🎉 All scheduled weekly check-ins have been completed! Check the history tab to view your physician's review notes.")

    # -------------------------------------------------------------------------
    # TAB 2: Upload Medical & Lab Reports
    # -------------------------------------------------------------------------
    with tab2:
        st.markdown("### Upload Post-Visit Documents & Laboratory Reports")
        st.write("Upload diagnostic reports, lab test printouts, or doctor follow-up visit slips (PDF, PNG, JPG).")

        with st.form("report_upload_form"):
            report_title = st.text_input("Report Title / Description*", placeholder="e.g. 7-Day Fasting Blood Glucose Lab Slip")
            uploaded_file = st.file_uploader("Select File (PDF or Image)*", type=["pdf", "png", "jpg", "jpeg"])
            upload_notes = st.text_area("Notes for Doctor (Optional)", placeholder="e.g. Test performed at Springfield Diagnostics.")

            file_submit = st.form_submit_button("Upload Document Securely", use_container_width=True)

            if file_submit:
                if not report_title.strip():
                    st.error("Please enter a report title.")
                elif not uploaded_file:
                    st.error("Please select a file to upload.")
                else:
                    try:
                        file_bytes = uploaded_file.read()
                        report_id = service.save_patient_report(
                            patient_id=patient_id,
                            report_title=report_title.strip(),
                            file_bytes=file_bytes,
                            original_filename=uploaded_file.name,
                            uploaded_by="Patient",
                            patient_notes=upload_notes.strip() if upload_notes else None
                        )
                        st.success(f"Report **'{report_title}'** uploaded successfully! Reference ID: `#{report_id}`. Awaiting doctor review.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Upload failed: {e}")

    # -------------------------------------------------------------------------
    # TAB 3: History & Doctor Review Status
    # -------------------------------------------------------------------------
    with tab3:
        st.markdown("### Completed Check-Ins & Doctor Feedback")
        all_cis = service.get_patient_check_ins(patient_id)
        submitted_cis = [ci for ci in all_cis if ci["submission_date"] is not None]

        if submitted_cis:
            ci_rows = []
            for ci in submitted_cis:
                ci_rows.append({
                    "Week": f"Week {ci['week_number']}",
                    "Submitted": ci["submission_date"],
                    "Status": ci["symptom_status"],
                    "Blood Sugar": f"{ci['home_blood_sugar']} mg/dL" if ci.get("home_blood_sugar") else "N/A",
                    "Blood Pressure": f"{ci['home_systolic_bp']}/{ci['home_diastolic_bp']}" if ci.get("home_systolic_bp") else "N/A",
                    "Doctor Visited": ci["visited_doctor"],
                    "Doctor Review": ci["doctor_review_status"],
                    "Doctor Notes": ci.get("doctor_review_notes") or "Pending physician review"
                })
            st.dataframe(pd.DataFrame(ci_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No completed check-ins on file yet.")

        st.markdown("### Uploaded Documents & Clinical Reviews")
        reports = service.get_patient_reports(patient_id)
        if reports:
            rep_rows = []
            for r in reports:
                rep_rows.append({
                    "Ref ID": f"#{r['id']}",
                    "Document Title": r["report_title"],
                    "File Type": r["file_type"].upper(),
                    "Uploaded On": r["uploaded_at"],
                    "Review Status": r["doctor_review_status"],
                    "Doctor Clinical Notes": r.get("doctor_review_notes") or "Awaiting physician evaluation"
                })
            st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

            # Document download/preview section
            st.markdown("##### 📥 Download Uploaded Documents")
            for r in reports:
                f_path = Path(r["file_path"])
                if f_path.exists():
                    with open(f_path, "rb") as f:
                        file_data = f.read()
                    mime_type = "application/pdf" if r["file_type"] == "pdf" else "image/png"
                    st.download_button(
                        label=f"📄 Download {r['report_title']} ({r['file_name']})",
                        data=file_data,
                        file_name=r["file_name"],
                        mime=mime_type,
                        key=f"dl_pat_rep_{r['id']}"
                    )
        else:
            st.info("No documents uploaded yet.")

    # Clinical Disclaimer Banner
    st.markdown("---")
    st.caption(
        "⚕️ **Patient Portal Notice**: This portal is a health tracking and communication support tool for your recovery. "
        "In the event of acute symptoms, severe chest pain, shortness of breath, or emergency conditions, call emergency services (911/112) immediately."
    )
