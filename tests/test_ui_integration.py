"""
UI Integration and End-to-End Test Suite for Phase 3 Streamlit Application.
Tests UI module imports, session state handling, authentication flow,
and end-to-end prediction generation through the backend service.
"""
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import init_db
from src.database.service import HospitalBackendService


class TestStreamlitIntegration(unittest.TestCase):
    """Verifies that all Phase 3 UI views and ML integrations function correctly."""

    @classmethod
    def setUpClass(cls):
        """Setup isolated test database for UI integration."""
        cls.test_db_path = PROJECT_ROOT / "database" / "test_ui_readmission.db"
        if cls.test_db_path.exists():
            cls.test_db_path.unlink()
        init_db(cls.test_db_path)
        cls.service = HospitalBackendService(db_path=cls.test_db_path)

        # Create test doctor
        cls.doctor = cls.service.register_user({
            "username": "dr_ui_tester",
            "password": "TestPassword123!",
            "full_name": "Dr. UI Tester, MD",
            "role": "Doctor",
            "email": "dr.ui.tester@hospital.org"
        })

    @classmethod
    def tearDownClass(cls):
        """Clean up test database."""
        if cls.test_db_path.exists():
            cls.test_db_path.unlink()

    def test_01_ui_modules_importability(self):
        """Ensure all UI views import without syntax or runtime dependency errors."""
        try:
            import src.ui.styles as styles
            import src.ui.auth_view as auth_view
            import src.ui.dashboard_view as dashboard_view
            import src.ui.register_view as register_view
            import src.ui.predict_view as predict_view
            import src.ui.records_view as records_view
            import src.ui.history_view as history_view
            import src.ui.patient_portal_view as patient_portal_view
            import app
            self.assertTrue(hasattr(styles, "HEALTHCARE_CSS"))
            self.assertTrue(callable(auth_view.render_login_view))
            self.assertTrue(callable(dashboard_view.render_dashboard_view))
            self.assertTrue(callable(register_view.render_register_view))
            self.assertTrue(callable(predict_view.render_predict_view))
            self.assertTrue(callable(records_view.render_records_view))
            self.assertTrue(callable(history_view.render_history_view))
            self.assertTrue(callable(patient_portal_view.render_patient_portal_view))
        except Exception as e:
            self.fail(f"Failed to import UI modules: {e}")

    def test_02_e2e_patient_registration_and_prediction(self):
        """Test full clinical workflow: Register patient -> Input clinical data -> ML inference -> DB check."""
        # 1. Register patient
        patient_data = {
            "patient_nbr": "MRN-UI-9999",
            "name": "E2E Test Patient",
            "gender": "Female",
            "age_bracket": "[70-80)",
            "race": "Caucasian",
            "contact_number": "+1-555-9876"
        }
        patient_id = self.service.register_patient(patient_data, registered_by=self.doctor["id"])
        self.assertIsInstance(patient_id, int)

        # 2. Predict using Phase 1 Random Forest pipeline
        admission_data = {
            "admission_type_id": 1,
            "discharge_disposition_id": 1,
            "admission_source_id": 7,
            "time_in_hospital": 4,
            "medical_specialty": "InternalMedicine",
            "diag_1": "428",
            "diag_2": "250.00",
            "diag_3": "401",
            "number_diagnoses": 6
        }
        clinical_data = {
            "num_lab_procedures": 40,
            "num_procedures": 1,
            "num_medications": 12,
            "number_outpatient": 0,
            "number_emergency": 0,
            "number_inpatient": 1,
            "max_glu_serum": "None",
            "a1c_result": ">8",
            "insulin": "Steady",
            "change": "No",
            "diabetes_med": "Yes"
        }

        result = self.service.record_admission_and_predict(
            patient_id=patient_id,
            admission_data=admission_data,
            clinical_data=clinical_data,
            doctor_id=self.doctor["id"]
        )

        self.assertIn("readmission_probability", result)
        self.assertGreaterEqual(result["readmission_probability"], 0.0)
        self.assertLessEqual(result["readmission_probability"], 1.0)
        self.assertIn(result["risk_tier"], ["Low Risk", "Moderate Risk", "High Risk"])

        # 3. Check dashboard metrics reflect the new data
        recent = self.service.get_recent_predictions(limit=10)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["patient_nbr"], "MRN-UI-9999")

    def test_03_doctor_to_patient_to_prediction_workflow(self):
        """
        Verify the complete Doctor -> Patient -> History Review -> ML Prediction -> Follow-Up Workflow:
        1. Doctor authentication.
        2. Patient registration and lookup.
        3. Prior admission and prediction review.
        4. Machine Learning prediction execution with follow-up scheduling.
        5. Verification of 30-day binary readmission classification and probability.
        6. Follow-up status update and historical persistence.
        """
        # 1. Doctor authenticates
        doc_auth = self.service.authenticate_user("dr_ui_tester", "TestPassword123!")
        self.assertIsNotNone(doc_auth)
        self.assertEqual(doc_auth["role"], "Doctor")

        # 2. Register patient
        pid = self.service.register_patient({
            "patient_nbr": "MRN-FLOW-101",
            "name": "Clara Higgins",
            "gender": "Female",
            "age_bracket": "[60-70)",
            "race": "Caucasian"
        }, registered_by=doc_auth["id"])

        # 3. Verify prior history is initially empty
        admissions_before = self.service.get_patient_admissions(pid)
        history_before = self.service.get_patient_history(pid)
        self.assertEqual(len(admissions_before), 0)
        self.assertEqual(len(history_before), 0)

        # 4. Doctor submits clinical encounter with follow-up plan
        adm_data = {
            "admission_type_id": 1,
            "discharge_disposition_id": 3,  # SNF
            "admission_source_id": 7,
            "time_in_hospital": 6,
            "diag_1": "428",
            "diag_2": "250.02",
            "diag_3": "401",
            "number_diagnoses": 8
        }
        clin_data = {
            "num_lab_procedures": 55,
            "num_procedures": 2,
            "num_medications": 16,
            "number_inpatient": 2,
            "max_glu_serum": "None",
            "a1c_result": ">8",
            "insulin": "Up",
            "change": "Ch",
            "diabetes_med": "Yes"
        }

        pred_res = self.service.record_admission_and_predict(
            patient_id=pid,
            admission_data=adm_data,
            clinical_data=clin_data,
            doctor_id=doc_auth["id"],
            follow_up_date="2026-11-10",
            follow_up_status="Scheduled",
            follow_up_notes="High clinical complexity; scheduled for SNF post-discharge outreach."
        )

        # 5. Verify prediction outputs
        self.assertIn(pred_res["predicted_class"], [0, 1])
        self.assertGreaterEqual(pred_res["readmission_probability"], 0.0)
        self.assertLessEqual(pred_res["readmission_probability"], 1.0)
        self.assertIn(pred_res["risk_tier"], ["Low Risk", "Moderate Risk", "High Risk"])
        self.assertEqual(pred_res["follow_up_date"], "2026-11-10")
        self.assertEqual(pred_res["follow_up_status"], "Scheduled")

        # 6. Verify subsequent lookup displays the previous records
        admissions_after = self.service.get_patient_admissions(pid)
        history_after = self.service.get_patient_history(pid)
        self.assertEqual(len(admissions_after), 1)
        self.assertEqual(len(history_after), 1)
        self.assertEqual(history_after[0]["patient_nbr"], "MRN-FLOW-101")
        self.assertEqual(history_after[0]["doctor_name"], "Dr. UI Tester, MD")

        # 7. Doctor records post-discharge follow-up outcome
        updated = self.service.update_prediction_follow_up(
            prediction_id=pred_res["prediction_id"],
            follow_up_date="2026-11-10",
            follow_up_status="Completed",
            follow_up_notes="Patient completed follow-up visit. Glycemic control adjusted."
        )
        self.assertTrue(updated)

        refreshed = self.service.get_patient_history(pid)
        self.assertEqual(refreshed[0]["follow_up_status"], "Completed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
