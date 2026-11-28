"""
Clinical Assessment and Readmission Prediction Component.
Connects real-time patient admission data with the Phase 1 Random Forest pipeline
and persists the audit outcome in the SQLite database.
"""
import datetime
import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.database.service import HospitalBackendService
from src.ui.styles import render_risk_badge


# Common high-frequency ICD-9 Codes for diabetic inpatient care
COMMON_ICD9_CODES = {
    "428 - Congestive Heart Failure": "428",
    "250.00 - Diabetes Mellitus (Type 2, Uncomplicated)": "250.00",
    "250.02 - Diabetes Mellitus (Uncontrolled)": "250.02",
    "414 - Coronary Atherosclerosis / Ischemic Heart Disease": "414",
    "410 - Acute Myocardial Infarction (Heart Attack)": "410",
    "786 - Respiratory Abnormality / Chest Pain": "786",
    "486 - Pneumonia, Organism Unspecified": "486",
    "491 - Chronic Bronchitis / COPD": "491",
    "401 - Essential Hypertension": "401",
    "584 - Acute Kidney Failure": "584",
    "715 - Osteoarthrosis": "715",
    "Custom Code...": "CUSTOM"
}


def render_predict_view(service: HospitalBackendService):
    """Renders the clinical intake and machine learning prediction view."""
    st.markdown("<div class='main-header'>🔬 Clinical Readmission Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Doctor-guided 30-day readmission risk assessment using the trained Random Forest model.</div>", unsafe_allow_html=True)

    user = st.session_state.get("user", {})
    patients = service.list_patients(limit=500)

    if not patients:
        st.warning("No patients currently registered in the database. Please register a patient first.")
        if st.button("📋 Go to Patient Registration"):
            st.session_state["active_nav"] = "📋 Patient Registration"
            st.rerun()
        return

    # Step 1: Patient Selection & Clinical History Review
    st.markdown("### 1. Select Patient & Review Clinical History")
    sel_col1, sel_col2 = st.columns([3, 1])
    preselected_id = st.session_state.get("selected_patient_id")

    patient_options = {
        p["id"]: f"{p['name']} (MRN: {p['patient_nbr']} | Age: {p['age_bracket']} | {p['gender']})"
        for p in patients
    }

    with sel_col1:
        selected_patient_id = st.selectbox(
            "Choose an enrolled patient for clinical assessment:",
            options=list(patient_options.keys()),
            index=list(patient_options.keys()).index(preselected_id) if preselected_id in patient_options else 0,
            format_func=lambda x: patient_options[x]
        )

    with sel_col2:
        st.write("")
        st.write("")
        if st.button("➕ Register New", use_container_width=True):
            st.session_state["active_nav"] = "📋 Patient Registration"
            st.rerun()

    current_patient = service.get_patient(selected_patient_id)
    if not current_patient:
        st.error("Selected patient could not be retrieved from the database.")
        return

    st.info(
        f"👤 **Patient**: **{current_patient['name']}** | **MRN**: `{current_patient['patient_nbr']}` | "
        f"**Demographics**: {current_patient['age_bracket']}, {current_patient['gender']}, {current_patient.get('race', 'Missing')} | "
        f"**Database ID**: `#{current_patient['id']}`"
    )

    # Review Previous Clinical Records for THIS patient (Isolated by patient_id)
    past_admissions = service.get_patient_admissions(selected_patient_id)
    past_predictions = service.get_patient_history(selected_patient_id)
    has_history = bool(past_admissions or past_predictions)

    with st.expander(
        f"📁 Review Previous Medical Records & Past Predictions for {current_patient['name']} "
        f"({len(past_admissions)} admission(s), {len(past_predictions)} prediction(s))",
        expanded=has_history
    ):
        st.caption(f"🔒 Records isolated strictly by Patient ID #{selected_patient_id} — zero cross-patient data mixing.")

        if past_admissions:
            st.markdown("##### 🏥 Previous Hospital Encounters")
            adm_rows = []
            for adm in past_admissions:
                adm_rows.append({
                    "Encounter Date": adm["created_at"],
                    "Stay (Days)": adm["time_in_hospital"],
                    "Admission Type": f"Code {adm['admission_type_id']}",
                    "Discharge Disp": f"Code {adm['discharge_disposition_id']}",
                    "Primary Diag": adm["diag_1"],
                    "Secondary Diag": adm["diag_2"],
                    "Tertiary Diag": adm["diag_3"],
                    "Total Diags": adm["number_diagnoses"],
                    "Specialty": adm.get("medical_specialty", "N/A")
                })
            st.dataframe(pd.DataFrame(adm_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("• No prior hospital encounters logged for this patient.")

        if past_predictions:
            st.markdown("##### 📈 Earlier Machine Learning Readmission Assessments")
            pred_rows = []
            for pred in past_predictions:
                pred_rows.append({
                    "Date & Time": pred["created_at"],
                    "Predicted 30-Day Readmission": "YES (Class 1)" if pred["predicted_class"] == 1 else "NO (Class 0)",
                    "Model Probability": pred["readmission_risk_percent"],
                    "Risk Tier": pred["risk_tier"],
                    "Follow-up Date": pred.get("follow_up_date") or "Not scheduled",
                    "Follow-up Status": pred.get("follow_up_status") or "Pending",
                    "Attending Doctor": pred.get("doctor_name") or "Clinical Staff"
                })
            st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("• No prior machine learning predictions on file for this patient.")

        if not has_history:
            st.write("ℹ️ *This is the patient's first clinical admission assessment. Complete the form below to establish their baseline readmission risk.*")

    # Step 2: Clinical Admission & Encounter Form
    st.markdown("### 2. Clinical Encounter Data Collection")

    with st.form("clinical_prediction_form"):
        # Section A: Hospitalization & Admission
        st.markdown("#### A. Hospitalization Context")
        col1, col2, col3 = st.columns(3)

        with col1:
            admission_type = st.selectbox(
                "Admission Type*",
                options=[
                    ("1 - Emergency", 1),
                    ("2 - Urgent", 2),
                    ("3 - Elective", 3),
                    ("4 - Newborn / Other", 4)
                ],
                format_func=lambda x: x[0]
            )[1]

            discharge_disposition = st.selectbox(
                "Discharge Disposition*",
                options=[
                    ("1 - Discharged to Home", 1),
                    ("3 - Discharged to Skilled Nursing Facility (SNF)", 3),
                    ("6 - Discharged Home with Home Health", 6),
                    ("2 - Transferred to Short-term Hospital", 2),
                    ("5 - Transferred to Inpatient Care / Other", 5)
                ],
                format_func=lambda x: x[0]
            )[1]

        with col2:
            admission_source = st.selectbox(
                "Admission Source*",
                options=[
                    ("7 - Emergency Room", 7),
                    ("1 - Physician Referral", 1),
                    ("2 - Clinic Referral", 2),
                    ("4 - Transfer from Hospital / Other", 4)
                ],
                format_func=lambda x: x[0]
            )[1]

            time_in_hospital = st.slider("Length of Hospital Stay (Days)*", min_value=1, max_value=14, value=4)

        with col3:
            specialty = st.selectbox(
                "Attending Medical Specialty",
                options=[
                    "InternalMedicine", "Cardiology", "Emergency/Trauma",
                    "Family/GeneralPractice", "Surgery-General", "Nephrology",
                    "Orthopedics", "Radiologist", "Pulmonology", "Missing"
                ]
            )

        # Section B: ICD-9 Diagnoses
        st.markdown("#### B. Diagnoses (ICD-9 Codes)")
        d_col1, d_col2, d_col3, d_col4 = st.columns(4)

        with d_col1:
            d1_choice = st.selectbox("Primary Diagnosis (diag_1)*", list(COMMON_ICD9_CODES.keys()), index=0)
            diag_1 = COMMON_ICD9_CODES[d1_choice]
            if diag_1 == "CUSTOM":
                diag_1 = st.text_input("Enter Primary ICD-9", value="428")

        with d_col2:
            d2_choice = st.selectbox("Secondary Diagnosis (diag_2)*", list(COMMON_ICD9_CODES.keys()), index=1)
            diag_2 = COMMON_ICD9_CODES[d2_choice]
            if diag_2 == "CUSTOM":
                diag_2 = st.text_input("Enter Secondary ICD-9", value="250.00")

        with d_col3:
            d3_choice = st.selectbox("Tertiary Diagnosis (diag_3)*", list(COMMON_ICD9_CODES.keys()), index=8)
            diag_3 = COMMON_ICD9_CODES[d3_choice]
            if diag_3 == "CUSTOM":
                diag_3 = st.text_input("Enter Tertiary ICD-9", value="401")

        with d_col4:
            number_diagnoses = st.number_input("Total Diagnoses Count*", min_value=1, max_value=16, value=7)

        # Section C: Vital Signs & Physical Measurements (Hospital Clinical Telemetry)
        st.markdown("#### C. Vital Signs & Physical Measurements")
        st.caption("Recorded clinical telemetry saved to patient records (isolated from Random Forest dataset features).")
        v_col1, v_col2, v_col3, v_col4 = st.columns(4)

        with v_col1:
            sys_bp = st.number_input("Systolic Blood Pressure (mmHg)", min_value=50, max_value=260, value=125)
            dia_bp = st.number_input("Diastolic Blood Pressure (mmHg)", min_value=30, max_value=160, value=82)
            heart_rate = st.number_input("Heart Rate (bpm)", min_value=30, max_value=220, value=76)

        with v_col2:
            spo2 = st.number_input("Oxygen Saturation SpO2 (%)", min_value=50.0, max_value=100.0, value=98.0, step=0.1)
            temp_f = st.number_input("Temperature (°F)", min_value=90.0, max_value=110.0, value=98.6, step=0.1)
            blood_sugar = st.number_input("Blood Sugar / Glucose (mg/dL)", min_value=20.0, max_value=800.0, value=140.0, step=1.0)

        with v_col3:
            cholesterol = st.number_input("Serum Cholesterol (mg/dL)", min_value=50.0, max_value=700.0, value=195.0, step=1.0)
            height_cm = st.number_input("Height (cm)", min_value=40.0, max_value=250.0, value=170.0, step=0.5)
            weight_kg = st.number_input("Weight (kg)", min_value=10.0, max_value=350.0, value=74.0, step=0.5)

        with v_col4:
            calculated_bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 2) if height_cm > 0 else 0.0
            st.metric("Computed Body Mass Index (BMI)", f"{calculated_bmi} kg/m²")
            bmi_category = "Normal" if calculated_bmi < 25 else "Overweight" if calculated_bmi < 30 else "Obese"
            st.caption(f"Status: **{bmi_category}**")
            med_notes = st.text_input("Vitals Notes", placeholder="e.g. Afebrile, sinus rhythm, stable vitals")

        # Section D: Procedures & Prior Utilization
        st.markdown("#### D. Procedures & Prior Healthcare Utilization")
        u_col1, u_col2, u_col3, u_col4, u_col5, u_col6 = st.columns(6)

        with u_col1:
            num_labs = st.number_input("Lab Procedures", min_value=0, max_value=130, value=45)
        with u_col2:
            num_procs = st.number_input("Non-Lab Procedures", min_value=0, max_value=6, value=1)
        with u_col3:
            num_meds = st.number_input("Medications Prescribed", min_value=1, max_value=80, value=14)
        with u_col4:
            num_out = st.number_input("Prior Outpatient Visits", min_value=0, max_value=40, value=0)
        with u_col5:
            num_em = st.number_input("Prior Emergency Visits", min_value=0, max_value=40, value=0)
        with u_col6:
            num_inp = st.number_input("Prior Inpatient Visits", min_value=0, max_value=20, value=1)

        # Section E: Glycemic Tests & Diabetic Medication Regimen
        st.markdown("#### E. Glycemic Tests & Diabetic Medications")
        g_col1, g_col2, g_col3, g_col4 = st.columns(4)

        with g_col1:
            max_glu = st.selectbox("Glucose Serum Test (max_glu_serum)", ["None", "Norm", ">200", ">300"])
            insulin_status = st.selectbox("Insulin Regimen", ["No", "Steady", "Up", "Down"], index=2)

        with g_col2:
            a1c = st.selectbox("HbA1c Test (A1Cresult)", ["None", "Norm", ">7", ">8"], index=3)
            metformin_status = st.selectbox("Metformin Regimen", ["No", "Steady", "Up", "Down"], index=1)

        with g_col3:
            change = st.selectbox("Medication Dosage Changed (change)", ["No", "Ch"], index=1)
            glipizide_status = st.selectbox("Glipizide Regimen", ["No", "Steady", "Up", "Down"])

        with g_col4:
            diabetes_med = st.selectbox("Diabetes Med Prescribed", ["Yes", "No"], index=0)
            glyburide_status = st.selectbox("Glyburide Regimen", ["No", "Steady", "Up", "Down"])

        # Section F: Follow-Up Planning
        st.markdown("#### F. Post-Discharge Follow-Up Scheduling & Clinical Notes")
        f_col1, f_col2 = st.columns(2)
        default_follow_up = datetime.date.today() + datetime.timedelta(days=7)

        with f_col1:
            follow_up_date = st.date_input(
                "Planned Follow-Up Appointment Date*",
                value=default_follow_up,
                help="Recommended follow-up appointment date for post-discharge review."
            )
            follow_up_status = st.selectbox(
                "Initial Follow-Up Status",
                options=["Scheduled", "Pending"],
                index=0
            )

        with f_col2:
            follow_up_notes = st.text_area(
                "Clinical Follow-Up Notes & Discharge Plan Instructions",
                placeholder="e.g. Inpatient diabetes educator consulted. Schedule 7-day follow-up with attending physician for glycemic review.",
                height=90
            )

        # Hidden or less frequent medications default to 'No'
        other_meds = {
            "repaglinide": "No", "nateglinide": "No", "chlorpropamide": "No",
            "glimepiride": "No", "acetohexamide": "No", "tolbutamide": "No",
            "pioglitazone": "No", "rosiglitazone": "No", "acarbose": "No",
            "miglitol": "No", "troglitazone": "No", "tolazamide": "No",
            "glyburide_metformin": "No", "glipizide_metformin": "No",
            "glimepiride_pioglitazone": "No", "metformin_rosiglitazone": "No",
            "metformin_pioglitazone": "No"
        }

        predict_submit = st.form_submit_button(
            "⚡ Calculate 30-Day Readmission Risk & Save Encounter",
            use_container_width=True
        )

    # Step 3: Handle Prediction & Display Guidance
    if predict_submit:
        admission_data = {
            "admission_type_id": admission_type,
            "discharge_disposition_id": discharge_disposition,
            "admission_source_id": admission_source,
            "time_in_hospital": time_in_hospital,
            "medical_specialty": specialty,
            "diag_1": diag_1,
            "diag_2": diag_2,
            "diag_3": diag_3,
            "number_diagnoses": number_diagnoses,
            "blood_pressure_systolic": int(sys_bp) if sys_bp else None,
            "blood_pressure_diastolic": int(dia_bp) if dia_bp else None,
            "heart_rate": int(heart_rate) if heart_rate else None,
            "oxygen_saturation": float(spo2) if spo2 else None,
            "temperature": float(temp_f) if temp_f else None,
            "blood_sugar": float(blood_sugar) if blood_sugar else None,
            "cholesterol": float(cholesterol) if cholesterol else None,
            "height": float(height_cm) if height_cm else None,
            "weight": float(weight_kg) if weight_kg else None,
            "bmi": calculated_bmi,
            "medical_history_notes": med_notes.strip() if med_notes else None
        }

        clinical_data = {
            "num_lab_procedures": num_labs,
            "num_procedures": num_procs,
            "num_medications": num_meds,
            "number_outpatient": num_out,
            "number_emergency": num_em,
            "number_inpatient": num_inp,
            "max_glu_serum": max_glu,
            "a1c_result": a1c,
            "insulin": insulin_status,
            "metformin": metformin_status,
            "glipizide": glipizide_status,
            "glyburide": glyburide_status,
            "change": change,
            "diabetes_med": diabetes_med,
            **other_meds
        }

        try:
            with st.spinner("Processing Random Forest prediction & saving clinical encounter..."):
                result = service.record_admission_and_predict(
                    patient_id=selected_patient_id,
                    admission_data=admission_data,
                    clinical_data=clinical_data,
                    doctor_id=user.get("id"),
                    follow_up_date=str(follow_up_date),
                    follow_up_status=follow_up_status,
                    follow_up_notes=follow_up_notes.strip() if follow_up_notes else None
                )

            # Extract prediction metrics
            prob = result["readmission_probability"]
            tier = result["risk_tier"]
            pred_class = result["predicted_class"]
            prob_percent = prob * 100

            st.markdown("---")
            st.markdown("### 🎯 Machine Learning Clinical Prediction Result")

            # Patient header
            st.markdown(
                f"**Patient Assessment**: {current_patient['name']} | MRN: `{current_patient['patient_nbr']}` | "
                f"Encounter #{result['medical_admission_id']} | Audit Record: `#{result['prediction_id']}`"
            )

            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                # Interactive Plotly Gauge Indicator
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(prob_percent, 1),
                    number={'suffix': "%", 'font': {'size': 36}},
                    title={'text': "30-Day Readmission Probability", 'font': {'size': 18}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "#1a365d", 'thickness': 0.3},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 40], 'color': "rgba(56, 161, 105, 0.35)"},
                            {'range': [40, 60], 'color': "rgba(221, 107, 32, 0.35)"},
                            {'range': [60, 100], 'color': "rgba(229, 62, 62, 0.35)"}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 4},
                            'thickness': 0.8,
                            'value': round(prob_percent, 1)
                        }
                    }
                ))
                fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)

                st.markdown(f"**Assigned Risk Tier**: {render_risk_badge(tier)}", unsafe_allow_html=True)
                st.caption("Model: Random Forest Ensemble (150 Decision Trees, Balanced Weights)")

            with res_col2:
                # Detailed Readmission Classification & Target Explanation
                st.markdown("##### 🩺 Predicted Readmission Category")
                if pred_class == 1:
                    st.error(
                        "**Predicted Outcome**: **Readmission Within 30 Days (Class 1 / High Likelihood)**\n\n"
                        "The machine learning model classifies this encounter as high probability for hospital readmission "
                        "within the standard 30-day CMS HRRP window."
                    )
                else:
                    st.success(
                        "**Predicted Outcome**: **No 30-Day Readmission (Class 0 / Standard Discharge)**\n\n"
                        "The machine learning model classifies this encounter as unlikely to require unplanned inpatient readmission "
                        "within 30 days of discharge."
                    )

                st.markdown(
                    f"**Genuine Model Output**: Readmission Probability = **{prob_percent:.1f}%** "
                    f"*(Raw model probability: `{prob:.4f}`)*"
                )

                st.markdown("##### 📋 Documented Risk Tier Thresholds")
                st.markdown(
                    """
                    | Risk Tier | Probability Range | Primary Clinical Pathway |
                    | :--- | :--- | :--- |
                    | **🟢 Low Risk** | `< 40.0%` | Routine outpatient follow-up within 30 days |
                    | **🟡 Medium Risk** | `40.0% - 59.9%` | Telehealth check within 7-14 days; medication adherence review |
                    | **🔴 High Risk** | `≥ 60.0%` | Intensive follow-up within 48-72h to 7 days; medication reconciliation |
                    """
                )

            # Clinical Factors Section
            st.markdown("#### 🔍 Relevant Clinical Factors Contributing to Score")
            st.caption("Identified from patient clinical profile and dataset feature distributions (no individual causal claims implied):")

            factors = []
            if num_inp > 0:
                factors.append(f"• **Prior Inpatient Utilization**: Patient has **{num_inp} prior inpatient hospitalization(s)**, which is one of the strongest statistical predictors of 30-day readmission.")
            if a1c in [">7", ">8"]:
                factors.append(f"• **Suboptimal Glycemic Control**: Elevated **HbA1c ({a1c})** indicates chronic uncontrolled hyperglycemia, increasing risk of acute metabolic complications.")
            if change == "Ch" or insulin_status in ["Up", "Down"]:
                factors.append(f"• **Medication Regimen Instability**: Active **dosage titration or medication changes ({insulin_status} insulin / {change} change)** during hospital stay indicate ongoing disease titration.")
            if time_in_hospital > 5:
                factors.append(f"• **Extended Inpatient Stay**: Length of stay is **{time_in_hospital} days** (above cohort median), reflecting clinical complexity or slow stabilization.")
            if discharge_disposition == 3:
                factors.append("• **Discharge Destination (SNF)**: Transfer to a Skilled Nursing Facility correlates with heightened post-acute vulnerability.")
            if discharge_disposition == 6:
                factors.append("• **Home Health Care Required**: Discharge with home health services signifies elevated post-discharge support needs.")
            if num_meds >= 15:
                factors.append(f"• **Polypharmacy Index**: Patient is prescribed **{num_meds} concurrent medications**, elevating potential for adverse drug interactions and non-adherence.")

            if not factors:
                factors.append("• **Favorable Profile**: Patient exhibits low prior hospital utilization, stable discharge destination, and manageable medication complexity.")

            for f in factors:
                st.markdown(f)

            # Tailored Discharge & Health Guidance Section
            st.markdown("#### 🏥 Actionable Clinical Discharge & Health Guidance")
            st.caption("Decision-support recommendations tailored to the predicted risk tier:")

            if tier == "High Risk":
                st.error(
                    "### 🔴 High-Risk Patient Care Pathway\n"
                    "1. **Treating Clinician Review**: Attending physician must personally review and verify the discharge summary and treatment plan prior to final sign-off.\n"
                    "2. **Urgent Follow-Up Scheduling**: Arrange an in-person or clinical visit within **48 to 72 hours (maximum 7 days)** post-discharge.\n"
                    "3. **Medication Reconciliation**: Conduct comprehensive bedside medication reconciliation with the clinical pharmacist to resolve polypharmacy and ensure patient understanding of insulin dosing.\n"
                    "4. **Caregiver & Home Health Assessment**: Verify that the patient has adequate family/caregiver support, reliable transportation, and home health nursing scheduled.\n"
                    "5. **Warning Signs & Emergency Protocol**: Clearly educate the patient on red-flag warning signs (blood glucose $>300$ mg/dL, hypoglycemic episodes, chest tightness, fever, acute dyspnea) and provide a 24/7 direct hospital triage telephone number."
                )
            elif tier == "Moderate Risk":
                st.warning(
                    "### 🟡 Medium-Risk Patient Care Pathway\n"
                    "1. **Discharge Instruction Review**: Review discharge instructions and disease management goals with the patient and primary care nurse.\n"
                    "2. **Follow-Up Appointment**: Schedule a formal outpatient follow-up or telehealth check-in within **7 to 14 days**.\n"
                    "3. **Medication Adherence Review**: Review medication adherence, prescription refills, and correct insulin injection technique prior to discharge.\n"
                    "4. **Patient Education**: Provide written education on daily blood glucose monitoring, target glucose ranges, and dietary guidelines.\n"
                    "5. **Early Warning Contact**: Instruct the patient on symptoms requiring early medical attention before complications require emergency care."
                )
            else:
                st.success(
                    "### 🟢 Low-Risk Patient Care Pathway\n"
                    "1. **Standard Discharge Plan**: Proceed with clinician-approved standard hospital discharge protocol.\n"
                    "2. **Medication Adherence**: Instruct patient to take all prescribed maintenance medications strictly as directed.\n"
                    "3. **Routine Outpatient Follow-Up**: Schedule routine primary care follow-up appointment within **30 days**.\n"
                    "4. **Lifestyle & Self-Care Guidance**: Reinforce healthcare team recommendations regarding balanced nutrition, hydration, and safe physical activity.\n"
                    "5. **Standard Contact Protocol**: Provide standard outpatient clinic contact details if new symptoms develop or current condition changes."
                )

            st.caption("ℹ️ *Note: These are general clinical decision-support suggestions, not automated prescriptions. The attending physician must review and approve all final orders.*")

            # Recorded Follow-up Summary
            st.markdown("#### 📅 Recorded Follow-Up Plan")
            st.markdown(
                f"- **Planned Follow-Up Date**: `{follow_up_date}`\n"
                f"- **Initial Status**: `{follow_up_status}`\n"
                f"- **Clinical Notes**: {follow_up_notes if follow_up_notes else '*None recorded.*'}\n"
                f"- **Outcome Tracking**: Doctor can update the subsequent follow-up outcome (e.g. Completed, Readmitted, Not Readmitted) in **Patient Records** or **Prediction History**."
            )

            # Clinical Decision Support Disclaimer
            st.info(
                "⚕️ **Clinical Decision-Support Disclaimer**: This risk score is generated solely as an educational and assistive "
                "decision-support recommendation for hospital clinicians and multidisciplinary care teams. "
                "It does not constitute a definitive medical diagnosis and should never supersede professional clinical judgment "
                "or hospital care protocols."
            )

            st.success(f"Encounter, prediction, and follow-up plan safely recorded in SQLite for patient **{current_patient['name']}**!")

        except Exception as e:
            st.error(f"Prediction or Database Error: {str(e)}")
