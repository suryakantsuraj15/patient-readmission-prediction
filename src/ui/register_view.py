"""
Patient Demographic Registration Component.
Allows healthcare staff to enroll new patients with validation before clinical assessment.
"""
import streamlit as st
import random
from src.database.service import HospitalBackendService
from src.config import AGE_MIDPOINT_MAP, VALID_BLOOD_GROUPS, PATIENT_DEMO_PASSWORD


def render_register_view(service: HospitalBackendService):
    """Renders the patient enrollment form."""
    st.markdown("<div class='main-header'>📋 Patient Registration</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Enroll a new patient into the hospital registry with demographic, contact, and portal access credentials.</div>", unsafe_allow_html=True)

    user = st.session_state.get("user", {})

    with st.container():
        with st.form("patient_reg_form"):
            col1, col2 = st.columns(2)

            with col1:
                suggested_mrn = f"MRN-{random.randint(100000, 999999)}"
                patient_nbr = st.text_input(
                    "Medical Record Number (MRN / Patient ID)*",
                    value=suggested_mrn,
                    help="Unique hospital identifier for this patient."
                )
                full_name = st.text_input("Patient Full Name*", placeholder="e.g. Robert Williams")
                gender = st.selectbox("Biological Sex*", options=["Female", "Male"])
                blood_group = st.selectbox("Blood Group", options=sorted(list(VALID_BLOOD_GROUPS)))

            with col2:
                age_options = list(AGE_MIDPOINT_MAP.keys())
                age_bracket = st.selectbox("Age Bracket*", options=age_options, index=6) # default [60-70)
                race = st.selectbox("Race / Ethnicity", options=["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Missing"])
                contact = st.text_input("Contact Phone Number (SMS/WhatsApp)", placeholder="+1-555-0144")
                portal_pwd = st.text_input(
                    "Patient Portal Password (Optional)",
                    value=PATIENT_DEMO_PASSWORD,
                    type="password",
                    help="Allows patient to sign in to their dedicated Patient Portal. Defaults to Patient@123"
                )

            address = st.text_area("Residential Address / City", placeholder="e.g. 742 Evergreen Terrace, Springfield", height=70)

            submit = st.form_submit_button("Register Patient in Database", use_container_width=True)

            if submit:
                if not patient_nbr.strip() or not full_name.strip():
                    st.error("MRN and Patient Full Name are required fields.")
                else:
                    patient_data = {
                        "patient_nbr": patient_nbr.strip(),
                        "name": full_name.strip(),
                        "gender": gender,
                        "age_bracket": age_bracket,
                        "race": race,
                        "blood_group": blood_group,
                        "address": address.strip() if address else None,
                        "contact_number": contact.strip() if contact else None
                    }
                    try:
                        patient_id = service.register_patient(
                            patient_data,
                            registered_by=user.get("id"),
                            portal_password=portal_pwd.strip() if portal_pwd else PATIENT_DEMO_PASSWORD
                        )
                        st.session_state["just_registered_patient"] = {
                            "id": patient_id,
                            "name": full_name.strip(),
                            "patient_nbr": patient_nbr.strip()
                        }
                        st.session_state["selected_patient_id"] = patient_id
                        st.success(f"Patient **{full_name}** successfully enrolled! Database Patient ID: **#{patient_id}** (MRN: {patient_nbr})")
                    except ValueError as e:
                        st.error(f"Validation Error: {str(e)}")
                    except Exception as e:
                        st.error(f"Database Error: {str(e)}")

        # Post-registration direct action button
        if "just_registered_patient" in st.session_state:
            reg_pat = st.session_state["just_registered_patient"]
            st.divider()
            st.markdown(f"#### 🚀 Quick Action for {reg_pat['name']}")
            c1, c2 = st.columns([2, 1])
            with c1:
                st.info(f"Patient **{reg_pat['name']}** (MRN: **{reg_pat['patient_nbr']}**) is selected. Proceed directly to enter their clinical encounter vitals and compute 30-day readmission risk.")
            with c2:
                if st.button(f"🩺 Open Medical Details & Prediction", type="primary", use_container_width=True):
                    st.session_state["nav_selection"] = "🩺 Clinical Prediction"
                    st.session_state["selected_patient_id"] = reg_pat["id"]
                    del st.session_state["just_registered_patient"]
                    st.rerun()

