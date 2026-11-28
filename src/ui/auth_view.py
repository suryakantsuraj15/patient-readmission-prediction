"""
Authentication and Provider Login Component.
Handles role-based session login, quick demonstration logins, and staff registration.
"""
import streamlit as st
from src.database.service import HospitalBackendService
from src.config import DEMO_PASSWORD, ADMIN_PASSWORD, PATIENT_DEMO_PASSWORD


def render_login_view(service: HospitalBackendService):
    """Renders the secure provider and patient authentication interface."""
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("<div class='main-header' style='text-align: center;'>🏥 Hospital Healthcare Portal</div>", unsafe_allow_html=True)
        st.markdown("<div class='sub-header' style='text-align: center;'>Connected Doctor & Patient Decision Support Ecosystem</div>", unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["🔐 Staff / Doctor Login", "👤 Patient Portal Login", "📝 Register New Staff"])

        # Tab 1: Staff / Doctor Login
        with tab1:
            st.markdown("### Healthcare Provider Sign-In")

            # Quick Demo Provider Selector for Viva / Demonstrations
            st.markdown("##### ⚡ Quick Demonstration Login")
            demo_account = st.selectbox(
                "Select a pre-seeded staff account for evaluation:",
                options=[
                    ("-- Enter credentials manually --", None, None),
                    ("Dr. Sarah Smith, MD (Attending Physician)", "dr_smith", DEMO_PASSWORD),
                    ("Dr. Rajesh Patel, MD (Cardiologist)", "dr_patel", DEMO_PASSWORD),
                    ("Emily Johnson, RN (Clinical Nurse)", "nurse_johnson", DEMO_PASSWORD),
                    ("System Administrator (IT / Records)", "admin", ADMIN_PASSWORD)
                ],
                format_func=lambda x: x[0]
            )

            with st.form("login_form"):
                default_user = demo_account[1] if demo_account[1] else ""
                default_pass = demo_account[2] if demo_account[2] else ""

                username = st.text_input("Username / Provider ID", value=default_user)
                password = st.text_input("Password", value=default_pass, type="password")
                submit = st.form_submit_button("Sign In to Clinical Portal", use_container_width=True)

                if submit:
                    if not username or not password:
                        st.error("Please enter both username and password.")
                    else:
                        user = service.authenticate_user(username, password)
                        if user:
                            st.session_state["authenticated"] = True
                            st.session_state["user"] = user
                            st.success(f"Welcome, {user['full_name']} ({user['role']})!")
                            st.rerun()
                        else:
                            st.error("Invalid credentials. Please verify your username and password.")

        # Tab 2: Patient Portal Login
        with tab2:
            st.markdown("### Patient Access Portal")
            st.caption("Secure personal portal to view discharge care plan, log weekly check-ins, and upload reports.")

            # Quick Demo Patient Selector
            demo_patients = service.list_patients(limit=10)
            patient_options = [("-- Enter MRN manually --", "")]
            for p in demo_patients:
                patient_options.append((f"{p['name']} (MRN: {p['patient_nbr']})", p['patient_nbr']))

            selected_demo_pat = st.selectbox(
                "Select registered patient for evaluation:",
                options=patient_options,
                format_func=lambda x: x[0],
                key="demo_patient_select"
            )

            with st.form("patient_login_form"):
                default_pat_nbr = selected_demo_pat[1]
                default_pat_pwd = PATIENT_DEMO_PASSWORD if default_pat_nbr else ""

                pat_nbr_input = st.text_input("Patient Medical Record Number (MRN)", value=default_pat_nbr)
                pat_pwd_input = st.text_input("Portal Access Password", value=default_pat_pwd, type="password")
                pat_submit = st.form_submit_button("Sign In to Patient Portal", use_container_width=True)

                if pat_submit:
                    if not pat_nbr_input or not pat_pwd_input:
                        st.error("Please enter both MRN and Portal Password.")
                    else:
                        patient = service.authenticate_patient(pat_nbr_input, pat_pwd_input)
                        if patient:
                            st.session_state["authenticated"] = True
                            st.session_state["user"] = patient
                            st.success(f"Welcome, {patient['name']}! Accessing your personal portal...")
                            st.rerun()
                        else:
                            st.error("Invalid MRN or password. Pre-registered patients default password is: Patient@123")

        # Tab 3: Register New Staff
        with tab3:
            st.markdown("### Register New Healthcare Staff")
            with st.form("register_user_form"):
                new_full_name = st.text_input("Full Name (e.g. Dr. Alan Grant, MD)")
                new_role = st.selectbox("Clinical Role", ["Doctor", "Nurse", "Admin", "Researcher"])
                new_username = st.text_input("Desired Username")
                new_email = st.text_input("Hospital Email Address")
                new_password = st.text_input("Password (min 6 characters)", type="password")
                new_password_confirm = st.text_input("Confirm Password", type="password")
                
                reg_submit = st.form_submit_button("Create Account", use_container_width=True)

                if reg_submit:
                    if new_password != new_password_confirm:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            user_data = {
                                "username": new_username,
                                "password": new_password,
                                "full_name": new_full_name,
                                "role": new_role,
                                "email": new_email
                            }
                            created = service.register_user(user_data)
                            st.success(f"Account successfully created for {created['full_name']}! You may now sign in.")
                        except Exception as e:
                            st.error(f"Registration failed: {str(e)}")
