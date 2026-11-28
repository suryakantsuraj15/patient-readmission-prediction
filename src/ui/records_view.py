"""
Patient Records and Demographic Explorer Component.
Allows healthcare staff to search enrolled patients, inspect profiles,
and view historical encounters and past risk scores.
"""
from pathlib import Path
import streamlit as st
import pandas as pd
from src.database.service import HospitalBackendService
from src.ui.styles import render_risk_badge


def render_records_view(service: HospitalBackendService):
    """Renders the searchable patient records directory."""
    st.markdown("<div class='main-header'>👥 Patient Records Directory</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Search registered patients and review their complete admission history, vitals, check-ins, and diagnostic reports.</div>", unsafe_allow_html=True)

    search_query = st.text_input("🔍 Search by Patient Name or Medical Record Number (MRN):", placeholder="e.g. Eleanor or MRN-100000")

    if search_query.strip():
        patients = service.search_patients(search_query.strip(), limit=50)
    else:
        patients = service.list_patients(limit=100)

    if not patients:
        st.info("No matching patients found in the registry.")
        return

    st.markdown(f"**Found {len(patients)} patient record(s)**")

    for p in patients:
        with st.expander(f"👤 {p['name']} — MRN: {p['patient_nbr']} ({p['age_bracket']}, {p['gender']} | Blood: {p.get('blood_group', 'Unknown')})", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.write(f"**Database ID**: #{p['id']}")
                st.write(f"**Biological Sex**: {p['gender']}")
                st.write(f"**Age Bracket**: {p['age_bracket']}")
            with c2:
                st.write(f"**Race / Ethnicity**: {p.get('race', 'Missing')}")
                st.write(f"**Blood Group**: {p.get('blood_group') or 'Unknown'}")
                st.write(f"**Contact**: {p.get('contact_number') or 'N/A'}")
            with c3:
                st.write(f"**Address**: {p.get('address') or 'Not specified'}")
                st.write(f"**Enrolled On**: {p['created_at']}")
            with c4:
                st.write(f"**Registered By**: {p.get('registered_by_name') or 'Clinical Staff'}")
                if st.button(f"New Assessment for {p['name'].split()[0]}", key=f"btn_assess_{p['id']}"):
                    st.session_state["selected_patient_id"] = p["id"]
                    st.session_state["active_nav"] = "🔬 Clinical Prediction"
                    st.rerun()

            # 1. Past Inpatient Encounters with Vitals
            admissions = service.get_patient_admissions(p["id"])
            if admissions:
                st.markdown("##### 🏥 Prior Hospital Encounters & Clinical Vitals")
                adm_rows = []
                for adm in admissions:
                    bp_val = f"{adm['blood_pressure_systolic']}/{adm['blood_pressure_diastolic']}" if adm.get("blood_pressure_systolic") else "N/A"
                    adm_rows.append({
                        "Encounter Date": adm["created_at"],
                        "Stay (Days)": adm["time_in_hospital"],
                        "Primary Diag": adm["diag_1"],
                        "BP (mmHg)": bp_val,
                        "Heart Rate": f"{adm['heart_rate']} bpm" if adm.get("heart_rate") else "N/A",
                        "SpO2": f"{adm['oxygen_saturation']}%" if adm.get("oxygen_saturation") else "N/A",
                        "Temp": f"{adm['temperature']}°F" if adm.get("temperature") else "N/A",
                        "Blood Sugar": f"{adm['blood_sugar']} mg/dL" if adm.get("blood_sugar") else "N/A",
                        "BMI": f"{adm['bmi']}" if adm.get("bmi") else "N/A",
                        "Specialty": adm.get("medical_specialty", "N/A")
                    })
                st.dataframe(pd.DataFrame(adm_rows), use_container_width=True, hide_index=True)

            # 2. Past Readmission Predictions
            history = service.get_patient_history(p["id"])
            st.markdown("##### 📜 Historical Readmission Assessments & Follow-Up")
            if history:
                rows = []
                for h in history:
                    rows.append({
                        "Audit ID": f"#{h['id']}",
                        "Date": h["created_at"],
                        "30-Day Readmission": "YES (Class 1)" if h.get("predicted_class") == 1 else "NO (Class 0)",
                        "Risk Probability": h["readmission_risk_percent"],
                        "Risk Tier": h["risk_tier"],
                        "Follow-Up Date": h.get("follow_up_date") or "Unscheduled",
                        "Follow-Up Status": h.get("follow_up_status") or "Pending",
                        "Doctor": h.get("doctor_name") or "Clinical Staff"
                    })
                df_h = pd.DataFrame(rows)
                st.dataframe(df_h, use_container_width=True, hide_index=True)

                # Follow-Up Status Updater
                with st.expander(f"📝 Update Follow-Up Status for {p['name']}", expanded=False):
                    pred_choices = {h["id"]: f"Assessment #{h['id']} ({h['created_at']} - {h['risk_tier']})" for h in history}
                    selected_pred_id = st.selectbox(
                        "Select assessment record to update:",
                        options=list(pred_choices.keys()),
                        format_func=lambda x: pred_choices[x],
                        key=f"sel_pred_{p['id']}"
                    )

                    chosen_record = next((h for h in history if h["id"] == selected_pred_id), None)
                    if chosen_record:
                        u_c1, u_c2 = st.columns(2)
                        with u_c1:
                            new_status = st.selectbox(
                                "Follow-Up Outcome / Status*",
                                options=["Scheduled", "Completed", "Readmitted", "Not Readmitted", "Cancelled", "Pending"],
                                index=["Scheduled", "Completed", "Readmitted", "Not Readmitted", "Cancelled", "Pending"].index(
                                    chosen_record.get("follow_up_status") or "Scheduled"
                                ),
                                key=f"status_{p['id']}_{selected_pred_id}"
                            )
                            new_date_str = chosen_record.get("follow_up_date") or ""
                            new_date_input = st.text_input(
                                "Follow-Up Date (YYYY-MM-DD)",
                                value=new_date_str,
                                key=f"date_{p['id']}_{selected_pred_id}"
                            )

                        with u_c2:
                            new_notes = st.text_area(
                                "Clinical Outcome & Follow-Up Notes",
                                value=chosen_record.get("follow_up_notes") or "",
                                key=f"notes_{p['id']}_{selected_pred_id}",
                                height=100
                            )

                        if st.button("💾 Save Follow-Up Record", key=f"btn_save_fu_{p['id']}_{selected_pred_id}"):
                            success = service.update_prediction_follow_up(
                                prediction_id=selected_pred_id,
                                follow_up_date=new_date_input.strip() if new_date_input else None,
                                follow_up_status=new_status,
                                follow_up_notes=new_notes.strip() if new_notes else None
                            )
                            if success:
                                st.success("Follow-up status and outcome saved successfully!")
                                st.rerun()
                            else:
                                st.error("Failed to update follow-up record.")
            else:
                st.caption("No prior readmission risk assessments on file for this patient.")

            # 3. Post-Discharge Weekly Health Check-Ins & Doctor Review
            st.markdown("##### 🩺 Post-Discharge Weekly Check-In Logs")
            check_ins = service.get_patient_check_ins(p["id"])
            if check_ins:
                ci_table = []
                for ci in check_ins:
                    bp_disp = f"{ci['home_systolic_bp']}/{ci['home_diastolic_bp']}" if ci.get("home_systolic_bp") else "N/A"
                    ci_table.append({
                        "Check-In ID": f"#{ci['id']}",
                        "Week": f"Week {ci['week_number']}",
                        "Scheduled Date": ci["scheduled_date"],
                        "Submission Date": ci["submission_date"] or "Pending / Overdue",
                        "Symptom Status": ci["symptom_status"],
                        "Home Sugar": f"{ci['home_blood_sugar']} mg/dL" if ci.get("home_blood_sugar") else "N/A",
                        "Home BP": bp_disp,
                        "Doctor Visited": ci["visited_doctor"],
                        "Review Status": ci["doctor_review_status"],
                        "Doctor Notes": ci.get("doctor_review_notes") or "Awaiting Review"
                    })
                st.dataframe(pd.DataFrame(ci_table), use_container_width=True, hide_index=True)

                # Doctor Review Action for Submitted Check-Ins
                submitted_to_review = [ci for ci in check_ins if ci["submission_date"] is not None]
                if submitted_to_review:
                    with st.expander(f"🩺 Review Submitted Check-In for {p['name']}", expanded=False):
                        ci_options = {ci["id"]: f"Week {ci['week_number']} ({ci['submission_date']} - {ci['symptom_status']})" for ci in submitted_to_review}
                        sel_ci_id = st.selectbox(
                            "Select submitted check-in to review:",
                            options=list(ci_options.keys()),
                            format_func=lambda x: ci_options[x],
                            key=f"sel_ci_rev_{p['id']}"
                        )
                        target_ci = next((ci for ci in submitted_to_review if ci["id"] == sel_ci_id), None)
                        if target_ci:
                            if target_ci.get("patient_notes"):
                                st.info(f"**Patient's Note**: {target_ci['patient_notes']}")
                            ci_review_notes = st.text_area(
                                "Physician Evaluation & Guidance Notes*",
                                value=target_ci.get("doctor_review_notes") or "",
                                key=f"ci_notes_{p['id']}_{sel_ci_id}",
                                placeholder="e.g. Blood pressure and fasting glucose stable. Continue prescribed insulin and hydration."
                            )
                            if st.button("✅ Approve & Save Check-In Review", key=f"btn_ci_rev_{p['id']}_{sel_ci_id}"):
                                if not ci_review_notes.strip():
                                    st.error("Please enter review notes.")
                                else:
                                    service.review_patient_check_in(sel_ci_id, ci_review_notes.strip())
                                    st.success("Check-in review saved successfully!")
                                    st.rerun()
            else:
                st.caption("No weekly post-discharge check-ins scheduled for this patient.")

            # 4. Uploaded Diagnostic & Laboratory Reports & Doctor Review
            st.markdown("##### 📁 Uploaded Medical Documents & Diagnostic Reports")
            reports = service.get_patient_reports(p["id"])
            if reports:
                rep_table = []
                for r in reports:
                    rep_table.append({
                        "Report ID": f"#{r['id']}",
                        "Document Title": r["report_title"],
                        "File Type": r["file_type"].upper(),
                        "Uploaded By": r["uploaded_by"],
                        "Uploaded Date": r["uploaded_at"],
                        "Patient Notes": r.get("patient_notes") or "None",
                        "Review Status": r["doctor_review_status"],
                        "Doctor Notes": r.get("doctor_review_notes") or "Awaiting Evaluation"
                    })
                st.dataframe(pd.DataFrame(rep_table), use_container_width=True, hide_index=True)

                # Download / View button
                rep_cols = st.columns(min(len(reports), 3))
                for i, r in enumerate(reports):
                    f_path = Path(r["file_path"])
                    if f_path.exists():
                        with open(f_path, "rb") as f:
                            f_data = f.read()
                        with rep_cols[i % len(rep_cols)]:
                            mime = "application/pdf" if r["file_type"] == "pdf" else "image/png"
                            st.download_button(
                                label=f"📄 Download {r['report_title'][:20]}",
                                data=f_data,
                                file_name=r["file_name"],
                                mime=mime,
                                key=f"btn_dl_doc_{p['id']}_{r['id']}"
                            )

                # Doctor Review Action for Reports
                with st.expander(f"🔍 Evaluate & Review Uploaded Document for {p['name']}", expanded=False):
                    rep_opts = {r["id"]: f"Report #{r['id']} — {r['report_title']} ({r['doctor_review_status']})" for r in reports}
                    sel_rep_id = st.selectbox(
                        "Select document to review:",
                        options=list(rep_opts.keys()),
                        format_func=lambda x: rep_opts[x],
                        key=f"sel_rep_rev_{p['id']}"
                    )
                    target_rep = next((r for r in reports if r["id"] == sel_rep_id), None)
                    if target_rep:
                        doc_notes_input = st.text_area(
                            "Physician Document Review Notes*",
                            value=target_rep.get("doctor_review_notes") or "",
                            key=f"rep_notes_{p['id']}_{sel_rep_id}",
                            placeholder="e.g. Lab results reviewed: HbA1c 7.4% aligns with post-discharge plan. No dose adjustment needed."
                        )
                        if st.button("✅ Approve & Save Document Review", key=f"btn_rep_rev_{p['id']}_{sel_rep_id}"):
                            if not doc_notes_input.strip():
                                st.error("Please enter review notes.")
                            else:
                                service.review_patient_report(sel_rep_id, doc_notes_input.strip())
                                st.success("Document review saved successfully!")
                                st.rerun()
            else:
                st.caption("No medical or laboratory documents uploaded for this patient yet.")
