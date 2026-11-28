"""
Patient Readmission Prediction System - Main Streamlit Application.
Integrates Phase 1 Hybrid Feature Engineering ML Pipeline with Phase 2 SQLite Backend.
"""
import streamlit as st
from pathlib import Path
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.service import HospitalBackendService
from src.ui.styles import HEALTHCARE_CSS
from src.ui.auth_view import render_login_view
from src.ui.dashboard_view import render_dashboard_view
from src.ui.register_view import render_register_view
from src.ui.predict_view import render_predict_view
from src.ui.records_view import render_records_view
from src.ui.history_view import render_history_view
from src.ui.analytics_view import render_analytics_view
from src.ui.patient_portal_view import render_patient_portal_view


# Configure Streamlit page
st.set_page_config(
    page_title="Patient Readmission Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom healthcare styling
st.markdown(HEALTHCARE_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_backend_service() -> HospitalBackendService:
    """Instantiates and caches the singleton backend service and ML pipeline."""
    return HospitalBackendService()


def init_session_state():
    """Initializes default Streamlit session state variables."""
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "user" not in st.session_state:
        st.session_state["user"] = None
    if "active_nav" not in st.session_state:
        st.session_state["active_nav"] = "📊 Clinical Dashboard"


def render_sidebar(service: HospitalBackendService):
    """Renders the healthcare navigation sidebar with user badge and controls."""
    user = st.session_state.get("user", {})
    is_patient = user.get("role") == "Patient"

    with st.sidebar:
        st.markdown("## 🏥 CarePredict AI")
        st.caption("Clinical Decision Support for 30-Day Readmission Risk")
        st.markdown("---")

        if is_patient:
            # Patient Profile Badge
            st.markdown(
                f"""
                <div class='user-chip'>
                    <strong>{user.get('name', 'Patient')}</strong><br/>
                    <span style='color: #4a5568;'>MRN: {user.get('patient_nbr', 'N/A')}</span><br/>
                    <span style='color: #2b6cb0; font-size: 0.8rem; font-weight: 600;'>Role: Enrolled Patient</span>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.markdown("---")
            st.markdown("### 👤 Patient Portal")
            st.caption("View your recovery care plan, submit weekly check-ins, and upload doctor consultation reports.")
            if st.button("🚪 Sign Out of Portal", use_container_width=True):
                st.session_state["authenticated"] = False
                st.session_state["user"] = None
                st.session_state["active_nav"] = "📊 Clinical Dashboard"
                st.rerun()
            st.markdown("---")
            st.caption("• Secure Patient Session")
            st.caption("• Isolated Medical Records")
            return

        # Staff User Profile Badge
        st.markdown(
            f"""
            <div class='user-chip'>
                <strong>{user.get('full_name', 'Provider')}</strong><br/>
                <span style='color: #4a5568;'>Role: {user.get('role', 'Staff')}</span><br/>
                <span style='color: #718096; font-size: 0.78rem;'>{user.get('email', '')}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Navigation Options
        nav_options = [
            "📊 Clinical Dashboard",
            "📈 Advanced Analytics",
            "📋 Patient Registration",
            "🔬 Clinical Prediction",
            "👥 Patient Records",
            "📜 Prediction History"
        ]

        current_idx = 0
        if st.session_state["active_nav"] in nav_options:
            current_idx = nav_options.index(st.session_state["active_nav"])

        selected_page = st.radio(
            "Navigation Menu",
            options=nav_options,
            index=current_idx
        )
        st.session_state["active_nav"] = selected_page

        st.markdown("---")
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["user"] = None
            st.session_state["active_nav"] = "📊 Clinical Dashboard"
            st.rerun()

        st.markdown("---")
        st.caption("• Model: Random Forest (150 trees)")
        st.caption("• Features: Hybrid Clinical & Statistical")
        st.caption("• Database: SQLite (ACID compliant)")
        st.caption("• Architecture: MCA Project Standard")


def main():
    init_session_state()
    service = get_backend_service()

    # Guard: Require Authentication
    if not st.session_state["authenticated"]:
        render_login_view(service)
        return

    # Check for direct quick-action navigation
    if "nav_selection" in st.session_state:
        st.session_state["active_nav"] = st.session_state.pop("nav_selection")

    # Render Sidebar
    render_sidebar(service)

    user = st.session_state.get("user", {})

    # Route Patient to dedicated Patient Portal
    if user.get("role") == "Patient":
        render_patient_portal_view(service, user)
        return

    # Healthcare Staff Navigation
    active_page = st.session_state["active_nav"]

    if active_page == "📊 Clinical Dashboard":
        render_dashboard_view(service)
    elif active_page == "📈 Advanced Analytics":
        render_analytics_view(service)
    elif active_page == "📋 Patient Registration":
        render_register_view(service)
    elif active_page == "🔬 Clinical Prediction":
        render_predict_view(service)
    elif active_page == "👥 Patient Records":
        render_records_view(service)
    elif active_page == "📜 Prediction History":
        render_history_view(service)


if __name__ == "__main__":
    main()
