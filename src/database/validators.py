"""
Validation Module for Clinical and Authentication Data.
Ensures incoming data strictly conforms to database constraints
and real clinical dataset specifications before SQL execution.
"""
from pathlib import Path
import re
from typing import Dict, Any, List
from src.config import AGE_MIDPOINT_MAP, MEDICATION_COLUMNS, VALID_BLOOD_GROUPS

VALID_ROLES = {"Doctor", "Nurse", "Admin", "Researcher"}
VALID_GENDERS = {"Female", "Male"}
VALID_RACES = {"Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Missing"}
VALID_AGE_BRACKETS = set(AGE_MIDPOINT_MAP.keys())
VALID_GLUCOSE = {"None", "Norm", ">200", ">300"}
VALID_A1C = {"None", "Norm", ">7", ">8"}
VALID_MED_STATUS = {"No", "Steady", "Up", "Down"}
VALID_CHANGE = {"No", "Ch"}
VALID_DIABETES_MED = {"Yes", "No"}
VALID_SYMPTOM_STATUSES = {"Stable", "Mild Symptoms", "Worsened", "Pending"}
VALID_VISITED_DOCTOR = {"Yes", "No", "Not Yet"}
VALID_REPORT_TYPES = {"pdf", "image"}
ALLOWED_REPORT_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}


def validate_user_registration(data: Dict[str, Any]) -> None:
    """Validates user/doctor registration fields."""
    username = data.get("username", "").strip()
    if not username or len(username) < 3:
        raise ValueError("Username must be at least 3 characters long.")

    password = data.get("password", "")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    full_name = data.get("full_name", "").strip()
    if not full_name:
        raise ValueError("Full name is required.")

    role = data.get("role", "Doctor").strip()
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Allowed: {VALID_ROLES}")

    email = data.get("email", "").strip()
    if not re.match(r"^[^@]+@[^@]+\.[^@]+$", email):
        raise ValueError(f"Invalid email address: '{email}'")


def validate_patient_data(data: Dict[str, Any]) -> None:
    """Validates patient demographic fields against dataset specifications."""
    patient_nbr = str(data.get("patient_nbr", "")).strip()
    if not patient_nbr:
        raise ValueError("patient_nbr (MRN) is required.")

    name = data.get("name", "").strip()
    if not name:
        raise ValueError("Patient name is required.")

    gender = data.get("gender", "")
    if gender not in VALID_GENDERS:
        raise ValueError(f"Invalid gender '{gender}'. Allowed: {VALID_GENDERS}")

    age_bracket = data.get("age_bracket", "")
    if age_bracket not in VALID_AGE_BRACKETS:
        raise ValueError(f"Invalid age bracket '{age_bracket}'. Allowed: {sorted(VALID_AGE_BRACKETS)}")

    race = data.get("race", "Missing")
    if race not in VALID_RACES:
        data["race"] = "Missing"

    blood_group = data.get("blood_group", "Unknown")
    if blood_group not in VALID_BLOOD_GROUPS:
        data["blood_group"] = "Unknown"


def validate_medical_admission(data: Dict[str, Any]) -> None:
    """Validates admission details, ICD-9 diagnosis fields, and clinical vitals."""
    patient_id = data.get("patient_id")
    if not patient_id or not isinstance(patient_id, int):
        raise ValueError("Valid integer patient_id is required.")

    time_in_hospital = data.get("time_in_hospital")
    if time_in_hospital is None or int(time_in_hospital) <= 0:
        raise ValueError("time_in_hospital must be a positive integer.")

    for field in ["diag_1", "diag_2", "diag_3"]:
        val = str(data.get(field, "")).strip()
        if not val:
            raise ValueError(f"{field} diagnosis code is required.")

    number_diagnoses = data.get("number_diagnoses")
    if number_diagnoses is None or int(number_diagnoses) <= 0:
        raise ValueError("number_diagnoses must be greater than 0.")

    # Physiological vitals range validation (if provided)
    sys_bp = data.get("blood_pressure_systolic")
    if sys_bp is not None and not (50 <= int(sys_bp) <= 260):
        raise ValueError("Systolic Blood Pressure must be between 50 and 260 mmHg.")

    dia_bp = data.get("blood_pressure_diastolic")
    if dia_bp is not None and not (30 <= int(dia_bp) <= 160):
        raise ValueError("Diastolic Blood Pressure must be between 30 and 160 mmHg.")

    hr = data.get("heart_rate")
    if hr is not None and not (30 <= int(hr) <= 220):
        raise ValueError("Heart Rate must be between 30 and 220 bpm.")

    spo2 = data.get("oxygen_saturation")
    if spo2 is not None and not (50.0 <= float(spo2) <= 100.0):
        raise ValueError("Oxygen Saturation (SpO2) must be between 50.0% and 100.0%.")

    temp = data.get("temperature")
    if temp is not None and not (90.0 <= float(temp) <= 110.0):
        raise ValueError("Temperature must be between 90.0°F and 110.0°F.")

    sugar = data.get("blood_sugar")
    if sugar is not None and not (20.0 <= float(sugar) <= 800.0):
        raise ValueError("Blood Sugar must be between 20.0 and 800.0 mg/dL.")

    chol = data.get("cholesterol")
    if chol is not None and not (50.0 <= float(chol) <= 700.0):
        raise ValueError("Cholesterol must be between 50.0 and 700.0 mg/dL.")

    height = data.get("height")
    if height is not None and not (40.0 <= float(height) <= 250.0):
        raise ValueError("Height must be between 40.0 and 250.0 cm.")

    weight = data.get("weight")
    if weight is not None and not (5.0 <= float(weight) <= 350.0):
        raise ValueError("Weight must be between 5.0 and 350.0 kg.")


def validate_clinical_record(data: Dict[str, Any]) -> None:
    """Validates laboratory procedure counts, glucose results, and medication statuses."""
    for field in ["num_lab_procedures", "num_procedures", "num_medications"]:
        val = data.get(field)
        if val is None or int(val) < 0:
            raise ValueError(f"{field} must be a non-negative integer.")

    glu = data.get("max_glu_serum", "None")
    if glu not in VALID_GLUCOSE:
        raise ValueError(f"Invalid max_glu_serum '{glu}'. Allowed: {VALID_GLUCOSE}")

    a1c = data.get("a1c_result", "None")
    if a1c not in VALID_A1C:
        raise ValueError(f"Invalid a1c_result '{a1c}'. Allowed: {VALID_A1C}")

    # Validate individual medications if provided
    for med in MEDICATION_COLUMNS:
        status = data.get(med, "No")
        if status not in VALID_MED_STATUS:
            raise ValueError(f"Invalid status '{status}' for medication '{med}'. Allowed: {VALID_MED_STATUS}")


def validate_check_in(data: Dict[str, Any]) -> None:
    """Validates weekly post-discharge patient check-in submission."""
    patient_id = data.get("patient_id")
    if not patient_id or not isinstance(patient_id, int):
        raise ValueError("Valid integer patient_id is required.")

    week_number = data.get("week_number")
    if week_number is None or not (1 <= int(week_number) <= 12):
        raise ValueError("week_number must be an integer between 1 and 12.")

    symptom_status = data.get("symptom_status", "Stable")
    if symptom_status not in VALID_SYMPTOM_STATUSES:
        raise ValueError(f"Invalid symptom_status '{symptom_status}'. Allowed: {VALID_SYMPTOM_STATUSES}")

    visited_doctor = data.get("visited_doctor", "Not Yet")
    if visited_doctor not in VALID_VISITED_DOCTOR:
        raise ValueError(f"Invalid visited_doctor value '{visited_doctor}'. Allowed: {VALID_VISITED_DOCTOR}")

    sugar = data.get("home_blood_sugar")
    if sugar is not None and not (20.0 <= float(sugar) <= 800.0):
        raise ValueError("Home Blood Sugar must be between 20.0 and 800.0 mg/dL.")

    sys_bp = data.get("home_systolic_bp")
    if sys_bp is not None and not (50 <= int(sys_bp) <= 260):
        raise ValueError("Home Systolic BP must be between 50 and 260 mmHg.")

    dia_bp = data.get("home_diastolic_bp")
    if dia_bp is not None and not (30 <= int(dia_bp) <= 160):
        raise ValueError("Home Diastolic BP must be between 30 and 160 mmHg.")


def validate_report_file(filename: str, file_size: int, max_size_mb: int = 15) -> str:
    """
    Validates uploaded report file extension and size.
    Returns 'pdf' or 'image'.
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_REPORT_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'. Allowed formats: {ALLOWED_REPORT_EXTENSIONS}")

    if file_size > max_size_mb * 1024 * 1024:
        raise ValueError(f"File size exceeds maximum allowable limit of {max_size_mb} MB.")

    return "pdf" if ext == ".pdf" else "image"

