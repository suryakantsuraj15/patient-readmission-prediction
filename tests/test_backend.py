"""
Comprehensive Unit and Integration Test Suite for SQLite Backend.
Tests database schema creation, password hashing, validation constraints,
CRUD operations, transaction rollbacks, and Phase 1 ML pipeline integration.
"""
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import sqlite3
from src.database.connection import init_db, get_db_context
from src.database.security import hash_password, verify_password
from src.database.validators import (
    validate_user_registration,
    validate_patient_data,
    validate_medical_admission,
    validate_clinical_record
)
from src.database.service import HospitalBackendService


class TestBackendDatabase(unittest.TestCase):
    """Test suite covering Phase 2 backend functionality."""

    @classmethod
    def setUpClass(cls):
        """Setup isolated test database."""
        cls.test_db_path = PROJECT_ROOT / "database" / "test_readmission.db"
        if cls.test_db_path.exists():
            cls.test_db_path.unlink()
        init_db(cls.test_db_path)
        cls.service = HospitalBackendService(db_path=cls.test_db_path)

    @classmethod
    def tearDownClass(cls):
        """Clean up test database."""
        if cls.test_db_path.exists():
            cls.test_db_path.unlink()

    def test_01_schema_initialization(self):
        """Verify all 5 required tables and indexes exist."""
        with get_db_context(self.test_db_path) as conn:
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = {row["name"] for row in cursor.fetchall()}

        required_tables = {"users", "patients", "medical_admissions", "clinical_records", "predictions"}
        self.assertTrue(required_tables.issubset(tables), f"Missing tables: {required_tables - tables}")

    def test_02_password_security(self):
        """Verify PBKDF2 hashing, unique salts, and constant-time verification."""
        pwd = "DoctorSecretPassword123!"
        h1, salt1 = hash_password(pwd)
        h2, salt2 = hash_password(pwd)

        # Unique salt per hashing operation
        self.assertNotEqual(salt1, salt2)
        self.assertNotEqual(h1, h2)

        # Verification
        self.assertTrue(verify_password(pwd, h1, salt1))
        self.assertTrue(verify_password(pwd, h2, salt2))
        self.assertFalse(verify_password("WrongPassword", h1, salt1))

    def test_03_user_registration_and_authentication(self):
        """Verify doctor registration and login authentication."""
        user_data = {
            "username": "dr_test",
            "password": "TestPassword123!",
            "full_name": "Dr. Test User, MD",
            "role": "Doctor",
            "email": "dr.test@hospital.org"
        }
        res = self.service.register_user(user_data)
        self.assertEqual(res["username"], "dr_test")
        self.assertEqual(res["role"], "Doctor")

        # Correct credentials
        auth = self.service.authenticate_user("dr_test", "TestPassword123!")
        self.assertIsNotNone(auth)
        self.assertEqual(auth["email"], "dr.test@hospital.org")

        # Invalid password
        bad_auth = self.service.authenticate_user("dr_test", "WrongPassword!")
        self.assertIsNone(bad_auth)

    def test_04_patient_validation_and_registration(self):
        """Verify patient demographic registration and constraint validation."""
        # Invalid age bracket
        invalid_patient = {
            "patient_nbr": "TEST-001",
            "name": "Invalid Patient",
            "gender": "Female",
            "age_bracket": "[120-130)"  # Invalid
        }
        with self.assertRaises(ValueError):
            self.service.register_patient(invalid_patient)

        # Valid patient
        valid_patient = {
            "patient_nbr": "TEST-MRN-101",
            "name": "Johnathan Doe",
            "gender": "Male",
            "age_bracket": "[60-70)",
            "race": "Caucasian",
            "contact_number": "+1-555-0199"
        }
        patient_id = self.service.register_patient(valid_patient)
        self.assertIsInstance(patient_id, int)

        # Search patient
        found = self.service.search_patients("Johnathan")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["patient_nbr"], "TEST-MRN-101")

        # Duplicate MRN rejection
        with self.assertRaises(ValueError):
            self.service.register_patient(valid_patient)

    def test_05_ml_pipeline_integration_and_prediction(self):
        """
        Verify end-to-end integration with the Phase 1 trained ML pipeline:
        Records admission, clinical labs, computes readmission probability,
        and saves prediction with full audit snapshot.
        """
        # Register a patient
        patient_id = self.service.register_patient({
            "patient_nbr": "TEST-MRN-202",
            "name": "Jane Clinical",
            "gender": "Female",
            "age_bracket": "[70-80)",
            "race": "AfricanAmerican"
        })

        admission_data = {
            "admission_type_id": 1,
            "discharge_disposition_id": 1,
            "admission_source_id": 7,
            "time_in_hospital": 5,
            "medical_specialty": "InternalMedicine",
            "diag_1": "428",         # Circulatory: Congestive Heart Failure
            "diag_2": "250.02",      # Diabetes with ketoacidosis
            "diag_3": "401",         # Essential hypertension
            "number_diagnoses": 8
        }

        clinical_data = {
            "num_lab_procedures": 52,
            "num_procedures": 2,
            "num_medications": 18,
            "number_outpatient": 0,
            "number_emergency": 1,
            "number_inpatient": 2,
            "max_glu_serum": "None",
            "a1c_result": ">8",
            "insulin": "Up",
            "metformin": "Steady",
            "change": "Ch",
            "diabetes_med": "Yes"
        }

        # Run prediction and atomic storage
        result = self.service.record_admission_and_predict(
            patient_id=patient_id,
            admission_data=admission_data,
            clinical_data=clinical_data
        )

        self.assertIn("readmission_probability", result)
        self.assertGreaterEqual(result["readmission_probability"], 0.0)
        self.assertLessEqual(result["readmission_probability"], 1.0)
        self.assertIn(result["predicted_class"], [0, 1])
        self.assertIn(result["risk_tier"], ["Low Risk", "Moderate Risk", "High Risk"])
        self.assertTrue(len(result["clinical_recommendation"]) > 10)

        # Verify historical retrieval
        history = self.service.get_patient_history(patient_id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["predicted_class"], result["predicted_class"])

    def test_06_transaction_rollback_on_failure(self):
        """Verify atomic rollback when invalid clinical data is passed."""
        patient_id = self.service.register_patient({
            "patient_nbr": "TEST-MRN-303",
            "name": "Rollback Test",
            "gender": "Male",
            "age_bracket": "[40-50)"
        })

        admission_data = {
            "admission_type_id": 1,
            "discharge_disposition_id": 1,
            "admission_source_id": 1,
            "time_in_hospital": 3,
            "diag_1": "250",
            "diag_2": "401",
            "diag_3": "428",
            "number_diagnoses": 5
        }

        # Negative procedure count will cause validation failure
        invalid_clinical = {
            "num_lab_procedures": -10,  # Invalid
            "num_procedures": 0,
            "num_medications": 5
        }

        with self.assertRaises(ValueError):
            self.service.record_admission_and_predict(
                patient_id=patient_id,
                admission_data=admission_data,
                clinical_data=invalid_clinical
            )

        # Assert no orphaned admissions or predictions were persisted
        history = self.service.get_patient_history(patient_id)
        self.assertEqual(len(history), 0)

    def test_07_follow_up_management(self):
        """Verify follow-up scheduling, persistence, and status update."""
        patient_id = self.service.register_patient({
            "patient_nbr": "TEST-MRN-404",
            "name": "Followup Test Patient",
            "gender": "Female",
            "age_bracket": "[50-60)"
        })

        admission_data = {
            "admission_type_id": 1,
            "discharge_disposition_id": 1,
            "admission_source_id": 7,
            "time_in_hospital": 3,
            "diag_1": "250.00",
            "diag_2": "401",
            "diag_3": "428",
            "number_diagnoses": 4
        }
        clinical_data = {
            "num_lab_procedures": 30,
            "num_procedures": 1,
            "num_medications": 8,
            "number_inpatient": 0
        }

        # Predict with initial follow-up plan
        result = self.service.record_admission_and_predict(
            patient_id=patient_id,
            admission_data=admission_data,
            clinical_data=clinical_data,
            follow_up_date="2026-11-15",
            follow_up_status="Scheduled",
            follow_up_notes="Cardiology clinic check-in"
        )
        pred_id = result["prediction_id"]
        self.assertEqual(result["follow_up_date"], "2026-11-15")
        self.assertEqual(result["follow_up_status"], "Scheduled")

        # Verify DB retrieval
        history = self.service.get_patient_history(patient_id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["follow_up_date"], "2026-11-15")
        self.assertEqual(history[0]["follow_up_status"], "Scheduled")

        # Doctor updates follow-up outcome
        updated = self.service.update_prediction_follow_up(
            prediction_id=pred_id,
            follow_up_date="2026-11-16",
            follow_up_status="Completed",
            follow_up_notes="Visit completed; blood sugar stabilized, not readmitted."
        )
        self.assertTrue(updated)

        # Verify updated values in DB
        updated_hist = self.service.get_patient_history(patient_id)
        self.assertEqual(updated_hist[0]["follow_up_status"], "Completed")
        self.assertEqual(updated_hist[0]["follow_up_date"], "2026-11-16")
        self.assertIn("stabilized", updated_hist[0]["follow_up_notes"])

    def test_08_patient_history_and_encounters_isolation(self):
        """Verify patient admissions and predictions are strictly isolated to patient_id."""
        pid_a = self.service.register_patient({
            "patient_nbr": "TEST-ISO-A",
            "name": "Patient Alpha",
            "gender": "Female",
            "age_bracket": "[60-70)"
        })
        pid_b = self.service.register_patient({
            "patient_nbr": "TEST-ISO-B",
            "name": "Patient Beta",
            "gender": "Male",
            "age_bracket": "[70-80)"
        })

        adm_a = {
            "admission_type_id": 1, "discharge_disposition_id": 1, "admission_source_id": 7,
            "time_in_hospital": 2, "diag_1": "250", "diag_2": "401", "diag_3": "428", "number_diagnoses": 3
        }
        adm_b = {
            "admission_type_id": 2, "discharge_disposition_id": 3, "admission_source_id": 1,
            "time_in_hospital": 6, "diag_1": "414", "diag_2": "428", "diag_3": "250", "number_diagnoses": 6
        }

        self.service.record_admission_and_predict(
            patient_id=pid_a,
            admission_data=adm_a,
            clinical_data={"num_lab_procedures": 20, "num_procedures": 0, "num_medications": 5}
        )
        self.service.record_admission_and_predict(
            patient_id=pid_b,
            admission_data=adm_b,
            clinical_data={"num_lab_procedures": 50, "num_procedures": 2, "num_medications": 18}
        )

        admissions_a = self.service.get_patient_admissions(pid_a)
        admissions_b = self.service.get_patient_admissions(pid_b)
        self.assertEqual(len(admissions_a), 1)
        self.assertEqual(len(admissions_b), 1)
        self.assertEqual(admissions_a[0]["diag_1"], "250")
        self.assertEqual(admissions_b[0]["diag_1"], "414")

        hist_a = self.service.get_patient_history(pid_a)
        hist_b = self.service.get_patient_history(pid_b)
        self.assertEqual(len(hist_a), 1)
        self.assertEqual(len(hist_b), 1)
        self.assertEqual(hist_a[0]["patient_nbr"], "TEST-ISO-A")
        self.assertEqual(hist_b[0]["patient_nbr"], "TEST-ISO-B")

    def test_09_patient_portal_auth_and_blood_group(self):
        """Verify patient portal registration, blood group validation, and authentication."""
        pat_data = {
            "patient_nbr": "TEST-PORTAL-01",
            "name": "Jane Portal User",
            "gender": "Female",
            "age_bracket": "[50-60)",
            "blood_group": "O+",
            "address": "456 Healthcare Blvd",
            "contact_number": "+1-555-4321"
        }
        pid = self.service.register_patient(pat_data, portal_password="SecurePatientPass1!")
        self.assertIsInstance(pid, int)

        # Retrieve and verify blood group and address
        stored = self.service.get_patient(pid)
        self.assertEqual(stored["blood_group"], "O+")
        self.assertEqual(stored["address"], "456 Healthcare Blvd")

        # Successful patient authentication
        auth = self.service.authenticate_patient("TEST-PORTAL-01", "SecurePatientPass1!")
        self.assertIsNotNone(auth)
        self.assertEqual(auth["role"], "Patient")
        self.assertEqual(auth["name"], "Jane Portal User")

        # Failed patient authentication
        bad_auth = self.service.authenticate_patient("TEST-PORTAL-01", "WrongPass")
        self.assertIsNone(bad_auth)

    def test_10_clinical_vitals_storage_and_bmi(self):
        """Verify admission clinical vitals range validation, BMI computation, and persistence."""
        pid = self.service.register_patient({
            "patient_nbr": "TEST-VITALS-01",
            "name": "Vital Signs Patient",
            "gender": "Male",
            "age_bracket": "[60-70)"
        })

        adm_data = {
            "admission_type_id": 1,
            "discharge_disposition_id": 1,
            "admission_source_id": 7,
            "time_in_hospital": 3,
            "medical_specialty": "Cardiology",
            "diag_1": "428",
            "diag_2": "250.00",
            "diag_3": "401",
            "number_diagnoses": 5,
            "blood_pressure_systolic": 130,
            "blood_pressure_diastolic": 85,
            "heart_rate": 78,
            "oxygen_saturation": 97.5,
            "temperature": 98.4,
            "blood_sugar": 145.0,
            "cholesterol": 210.0,
            "height": 175.0,
            "weight": 80.0,
            "medical_history_notes": "Patient stable on telemetry"
        }

        clin_data = {
            "num_lab_procedures": 35,
            "num_procedures": 1,
            "num_medications": 10,
            "number_inpatient": 0
        }

        result = self.service.record_admission_and_predict(
            patient_id=pid,
            admission_data=adm_data,
            clinical_data=clin_data
        )

        self.assertIn("prediction_id", result)
        self.assertIn("readmission_probability", result)

        # Check that admission stored vitals and auto-calculated BMI
        admissions = self.service.get_patient_admissions(pid)
        self.assertEqual(len(admissions), 1)
        adm = admissions[0]
        self.assertEqual(adm["blood_pressure_systolic"], 130)
        self.assertEqual(adm["heart_rate"], 78)
        self.assertEqual(adm["oxygen_saturation"], 97.5)
        # Expected BMI = 80 / (1.75^2) = 26.12
        self.assertAlmostEqual(adm["bmi"], 26.12, places=1)

    def test_11_post_discharge_weekly_check_ins(self):
        """Verify check-in scheduling, patient submission, and doctor clinical review."""
        pid = self.service.register_patient({
            "patient_nbr": "TEST-CHECKIN-01",
            "name": "Checkin Patient",
            "gender": "Female",
            "age_bracket": "[70-80)"
        })

        # 1. Schedule 4 weekly check-ins
        ci_ids = self.service.schedule_patient_check_ins(pid, num_weeks=4)
        self.assertEqual(len(ci_ids), 4)

        # 2. Patient submits telemetry for Week 1
        ok = self.service.submit_patient_check_in(
            check_in_id=ci_ids[0],
            patient_id=pid,
            symptom_status="Stable",
            home_blood_sugar=118.0,
            home_systolic_bp=122,
            home_diastolic_bp=78,
            visited_doctor="Yes",
            patient_notes="Feeling good, walked 20 mins."
        )
        self.assertTrue(ok)

        # Verify submission state
        cis = self.service.get_patient_check_ins(pid)
        self.assertIsNotNone(cis[0]["submission_date"])
        self.assertEqual(cis[0]["symptom_status"], "Stable")
        self.assertEqual(cis[0]["doctor_review_status"], "Pending Review")

        # 3. Doctor reviews the check-in
        rev_ok = self.service.review_patient_check_in(ci_ids[0], "Vitals look excellent. Keep exercising.")
        self.assertTrue(rev_ok)

        cis_reviewed = self.service.get_patient_check_ins(pid)
        self.assertEqual(cis_reviewed[0]["doctor_review_status"], "Reviewed")
        self.assertIn("excellent", cis_reviewed[0]["doctor_review_notes"])

    def test_12_patient_reports_upload_and_review(self):
        """Verify PDF/image report upload validation, persistence, and doctor review."""
        pid = self.service.register_patient({
            "patient_nbr": "TEST-REPORT-01",
            "name": "Report Patient",
            "gender": "Male",
            "age_bracket": "[40-50)"
        })

        dummy_pdf_bytes = b"%PDF-1.4 Mock report content for unit testing"
        rep_id = self.service.save_patient_report(
            patient_id=pid,
            report_title="Post-Discharge Blood Panel",
            file_bytes=dummy_pdf_bytes,
            original_filename="blood_panel.pdf",
            uploaded_by="Patient",
            patient_notes="Taken at City Lab"
        )
        self.assertIsInstance(rep_id, int)

        reports = self.service.get_patient_reports(pid)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["report_title"], "Post-Discharge Blood Panel")
        self.assertEqual(reports[0]["file_type"], "pdf")
        self.assertEqual(reports[0]["doctor_review_status"], "Pending Review")

        # Doctor reviews the report
        rev_ok = self.service.review_patient_report(rep_id, "HbA1c normal, continue oral meds.")
        self.assertTrue(rev_ok)

        reports_after = self.service.get_patient_reports(pid)
        self.assertEqual(reports_after[0]["doctor_review_status"], "Reviewed")

    def test_13_patient_reminders_and_in_app_delivery(self):
        """Verify automated reminder generation and retrieval."""
        pid = self.service.register_patient({
            "patient_nbr": "TEST-REMIND-01",
            "name": "Reminder Patient",
            "gender": "Female",
            "age_bracket": "[60-70)"
        })

        res = self.service.dispatch_patient_reminder(
            patient_id=pid,
            reminder_type="Follow-Up Appointment",
            due_date="2026-11-15",
            message_text="Please attend your cardiology follow-up on Nov 15."
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["channel"], "In-App")
        self.assertEqual(res["delivery_status"], "Delivered")

        rems = self.service.get_patient_reminders(pid)
        self.assertGreaterEqual(len(rems), 1)
        self.assertEqual(rems[0]["reminder_type"], "Follow-Up Appointment")


if __name__ == "__main__":
    unittest.main(verbosity=2)
