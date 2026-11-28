"""
Test suite for Phase 4 Advanced Analytics and Model Performance Benchmarks.
Tests analytics queries, model evaluation results loading, and CSV export.
"""
import sys
import unittest
import json
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.database.connection import init_db
from src.database.service import HospitalBackendService
from src.config import RESULTS_PATH, FEATURE_IMPORTANCE_PATH


class TestAdvancedAnalytics(unittest.TestCase):
    """Test suite for analytics queries, model benchmark results, and exports."""

    @classmethod
    def setUpClass(cls):
        """Setup isolated test database."""
        cls.test_db_path = PROJECT_ROOT / "database" / "test_analytics_readmission.db"
        if cls.test_db_path.exists():
            cls.test_db_path.unlink()
        init_db(cls.test_db_path)
        cls.service = HospitalBackendService(db_path=cls.test_db_path)

        # Register doctor and patient
        cls.doc = cls.service.register_user({
            "username": "dr_analytics",
            "password": "Password123!",
            "full_name": "Dr. Analytics, MD",
            "role": "Doctor",
            "email": "dr.analytics@hospital.org"
        })

        cls.patient_id = cls.service.register_patient({
            "patient_nbr": "MRN-ANALYTICS-1",
            "name": "Analytics Patient",
            "gender": "Female",
            "age_bracket": "[60-70)",
            "race": "Caucasian"
        }, registered_by=cls.doc["id"])

        # Create sample prediction
        cls.service.record_admission_and_predict(
            patient_id=cls.patient_id,
            admission_data={
                "admission_type_id": 1,
                "discharge_disposition_id": 1,
                "admission_source_id": 7,
                "time_in_hospital": 5,
                "medical_specialty": "InternalMedicine",
                "diag_1": "428",
                "diag_2": "250.00",
                "diag_3": "401",
                "number_diagnoses": 6
            },
            clinical_data={
                "num_lab_procedures": 45,
                "num_procedures": 1,
                "num_medications": 14,
                "number_inpatient": 2,
                "a1c_result": ">8",
                "insulin": "Up"
            },
            doctor_id=cls.doc["id"]
        )

    @classmethod
    def tearDownClass(cls):
        """Clean up test database."""
        if cls.test_db_path.exists():
            cls.test_db_path.unlink()

    def test_01_analytics_dataframe_query(self):
        """Verify get_analytics_dataframe returns enriched denormalized cohort records."""
        df = self.service.get_analytics_dataframe()
        self.assertFalse(df.empty)
        self.assertEqual(len(df), 1)

        # Verify critical joined clinical columns exist
        expected_cols = [
            "prediction_id", "readmission_probability", "risk_tier",
            "patient_nbr", "age_bracket", "gender",
            "time_in_hospital", "number_diagnoses",
            "num_lab_procedures", "num_medications",
            "number_inpatient", "insulin"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns, f"Missing column in analytics dataframe: {col}")

        # Check values
        self.assertEqual(df.iloc[0]["patient_nbr"], "MRN-ANALYTICS-1")
        self.assertEqual(df.iloc[0]["time_in_hospital"], 5)
        self.assertEqual(df.iloc[0]["number_inpatient"], 2)

    def test_02_model_benchmark_results_available(self):
        """Verify model_comparison_results.json exists and has valid metrics for all 4 models."""
        self.assertTrue(RESULTS_PATH.exists(), f"Missing results path: {RESULTS_PATH}")
        with open(RESULTS_PATH, "r") as f:
            results = json.load(f)

        expected_models = {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}
        self.assertEqual(set(results.keys()), expected_models)

        for model_name, m in results.items():
            self.assertIn("accuracy", m)
            self.assertIn("roc_auc", m)
            self.assertIn("recall", m)
            self.assertIn("precision", m)
            self.assertIn("f1_score", m)
            self.assertIn("confusion_matrix", m)
            self.assertGreaterEqual(m["roc_auc"], 0.5)

    def test_03_feature_importance_csv_available(self):
        """Verify feature_importance.csv exists with valid columns and rows."""
        self.assertTrue(FEATURE_IMPORTANCE_PATH.exists(), f"Missing feature importance path: {FEATURE_IMPORTANCE_PATH}")
        df_fi = pd.read_csv(FEATURE_IMPORTANCE_PATH)
        self.assertIn("feature", df_fi.columns)
        self.assertIn("importance", df_fi.columns)
        self.assertGreater(len(df_fi), 10)

    def test_04_csv_export_serialization(self):
        """Verify cohort analytics data serializes cleanly to CSV bytes."""
        df = self.service.get_analytics_dataframe()
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        self.assertIsInstance(csv_bytes, bytes)
        self.assertGreater(len(csv_bytes), 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
