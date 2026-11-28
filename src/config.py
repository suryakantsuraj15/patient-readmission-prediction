"""
Configuration module for Patient Readmission Prediction System.
Defines file paths, column names, clinical categorization rules, and ML hyperparameters.
"""
import os
from pathlib import Path

# Base Paths (Configurable via Environment Variables)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "diabetic_data.csv")))
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
BEST_MODEL_PATH = MODELS_DIR / "best_model_pipeline.joblib"
RESULTS_PATH = MODELS_DIR / "model_comparison_results.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"

# Safe local demo credentials (configurable via Environment Variables)
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "Password123!")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "AdminPassword123!")
PATIENT_DEMO_PASSWORD = os.getenv("PATIENT_DEMO_PASSWORD", "Patient123!")

# Upload Storage Configuration
UPLOADS_DIR = PROJECT_ROOT / "database" / "uploads" / "reports"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Notification Service Configuration (Optional external gateways; default fallback is In-App)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER", "")
WHATSAPP_ENABLED = os.getenv("WHATSAPP_ENABLED", "false").lower() == "true"

# Blood Groups
VALID_BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-", "Unknown"]

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Target configuration
TARGET_COLUMN = "readmitted"
# Target mode: "30_day" maps '<30' -> 1 (early readmission) and others -> 0 (standard CMS HRRP metric)
# "all" maps '<30' or '>30' -> 1 and 'NO' -> 0
TARGET_MODE = "30_day"

# Clinical Exclusion Criteria
# Discharge disposition IDs corresponding to Expired (death) or Hospice Care
# These patients cannot clinically be readmitted to the hospital.
EXCLUDED_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]

# Columns with zero clinical variance or uninformative identifiers
COLUMNS_TO_DROP = [
    "encounter_id",       # Unique encounter identifier (causes leakage/overfitting)
    "patient_nbr",        # Patient ID (used for deduplication, dropped before modeling)
    "weight",             # >96% missing data ('?')
    "payer_code",         # Administrative billing code with ~40% missing data
    "examide",            # Zero variance (100% 'No')
    "citoglipton",        # Zero variance (100% 'No')
]

# 21 Active Diabetic Medications monitored in the clinical study
MEDICATION_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone"
]

# Age Bracket to Ordinal Numeric Midpoint Mapping
AGE_MIDPOINT_MAP = {
    "[0-10)": 5,
    "[10-20)": 15,
    "[20-30)": 25,
    "[30-40)": 35,
    "[40-50)": 45,
    "[50-60)": 55,
    "[60-70)": 65,
    "[70-80)": 75,
    "[80-90)": 85,
    "[90-100)": 95
}

# Top Medical Specialties to keep (infrequent specialties grouped into 'Other')
TOP_MEDICAL_SPECIALTIES = [
    "InternalMedicine",
    "Emergency/Trauma",
    "Family/GeneralPractice",
    "Cardiology",
    "Surgery-General",
    "Nephrology",
    "Orthopedics",
    "Orthopedics-Reconstructive",
    "Radiologist",
    "Pulmonology"
]
