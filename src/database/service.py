"""
High-Level Hospital Backend Service Module.
Orchestrates authentication, patient registration, clinical encounter records,
prediction generation via the Phase 1 ML pipeline, and audit logging.
"""
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import pandas as pd
import joblib
from datetime import datetime, timedelta

from src.config import BEST_MODEL_PATH, MEDICATION_COLUMNS, UPLOADS_DIR, PATIENT_DEMO_PASSWORD
from src.database.connection import get_db_context, DEFAULT_DB_PATH
from src.database.security import hash_password, verify_password
from src.database.validators import (
    validate_user_registration,
    validate_patient_data,
    validate_medical_admission,
    validate_clinical_record,
    validate_check_in,
    validate_report_file
)
from src.database.repositories import (
    UserRepository,
    PatientRepository,
    MedicalRepository,
    PredictionRepository,
    CheckInRepository,
    ReportRepository,
    ReminderRepository
)
from src.notifications import send_patient_reminder


class HospitalBackendService:
    """
    Unified backend service providing business logic and database orchestration.
    Directly interfaces with the Phase 1 serialized ML pipeline for live inference.
    """

    def __init__(self, db_path: Optional[Path] = None, model_path: Optional[Path] = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self.model_path = model_path or BEST_MODEL_PATH
        self._pipeline = None

    @property
    def pipeline(self):
        """Lazy loader for the Phase 1 trained ML pipeline."""
        if self._pipeline is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained model pipeline not found at {self.model_path}. Run Phase 1 training first."
                )
            self._pipeline = joblib.load(self.model_path)
        return self._pipeline

    # -------------------------------------------------------------------------
    # Authentication & User Management
    # -------------------------------------------------------------------------
    def register_user(self, user_data: Dict[str, Any]) -> Dict[str, Any]:
        """Registers a new healthcare user with secure password hashing."""
        validate_user_registration(user_data)

        pwd_hash, salt = hash_password(user_data["password"])
        record = {
            "username": user_data["username"].strip(),
            "password_hash": pwd_hash,
            "salt": salt,
            "full_name": user_data["full_name"].strip(),
            "role": user_data.get("role", "Doctor"),
            "email": user_data["email"].strip().lower()
        }

        with get_db_context(self.db_path) as conn:
            user_id = UserRepository.create(conn, record)

        return {
            "id": user_id,
            "username": record["username"],
            "full_name": record["full_name"],
            "role": record["role"],
            "email": record["email"]
        }

    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Authenticates user credentials using constant-time hash comparison."""
        with get_db_context(self.db_path) as conn:
            user = UserRepository.get_by_username(conn, username.strip())

        if not user:
            return None

        if verify_password(password, user["password_hash"], user["salt"]):
            return {
                "id": user["id"],
                "username": user["username"],
                "full_name": user["full_name"],
                "role": user["role"],
                "email": user["email"]
            }
        return None

    # -------------------------------------------------------------------------
    # Patient Management & Portal Authentication
    # -------------------------------------------------------------------------
    def register_patient(
        self,
        patient_data: Dict[str, Any],
        registered_by: Optional[int] = None,
        portal_password: Optional[str] = None
    ) -> int:
        """Validates and registers a new patient with optional portal credentials."""
        patient_data = dict(patient_data)
        validate_patient_data(patient_data)
        patient_data["registered_by"] = registered_by

        # Provision patient portal credentials (defaults to demo password if not specified)
        pwd = portal_password or PATIENT_DEMO_PASSWORD
        pwd_hash, salt = hash_password(pwd)
        patient_data["password_hash"] = pwd_hash
        patient_data["salt"] = salt

        with get_db_context(self.db_path) as conn:
            existing = PatientRepository.get_by_patient_nbr(conn, patient_data["patient_nbr"])
            if existing:
                raise ValueError(f"Patient with MRN '{patient_data['patient_nbr']}' already exists.")
            patient_id = PatientRepository.create(conn, patient_data)
        return patient_id

    def authenticate_patient(self, patient_nbr: str, password: str) -> Optional[Dict[str, Any]]:
        """
        Authenticates a patient for the dedicated Patient Portal.
        Matches by patient_nbr (MRN) and securely verified password.
        """
        patient_nbr = str(patient_nbr).strip()
        with get_db_context(self.db_path) as conn:
            patient = PatientRepository.get_by_patient_nbr(conn, patient_nbr)

        if not patient:
            return None

        is_authenticated = False
        if patient.get("password_hash") and patient.get("salt"):
            is_authenticated = verify_password(password, patient["password_hash"], patient["salt"])
        else:
            is_authenticated = (password == PATIENT_DEMO_PASSWORD)

        if is_authenticated:
            return {
                "id": patient["id"],
                "patient_nbr": patient["patient_nbr"],
                "name": patient["name"],
                "gender": patient["gender"],
                "age_bracket": patient["age_bracket"],
                "race": patient.get("race", "Missing"),
                "blood_group": patient.get("blood_group", "Unknown"),
                "address": patient.get("address"),
                "contact_number": patient.get("contact_number"),
                "role": "Patient"
            }
        return None

    def get_patient(self, patient_id: int) -> Optional[Dict[str, Any]]:
        """Retrieves patient details by primary key ID."""
        with get_db_context(self.db_path) as conn:
            return PatientRepository.get_by_id(conn, patient_id)

    def get_patient_by_nbr(self, patient_nbr: str) -> Optional[Dict[str, Any]]:
        """Retrieves patient details by unique medical record number (MRN)."""
        with get_db_context(self.db_path) as conn:
            return PatientRepository.get_by_patient_nbr(conn, str(patient_nbr).strip())

    def search_patients(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Searches patients by name or patient_nbr."""
        with get_db_context(self.db_path) as conn:
            return PatientRepository.search(conn, query, limit=limit)

    def list_patients(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Lists patients with pagination."""
        with get_db_context(self.db_path) as conn:
            return PatientRepository.list_all(conn, limit=limit, offset=offset)

    # -------------------------------------------------------------------------
    # Medical Records & Prediction Pipeline Integration
    # -------------------------------------------------------------------------
    def _construct_pipeline_input(
        self,
        patient: Dict[str, Any],
        admission: Dict[str, Any],
        clinical: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Maps relational database fields into the exact DataFrame row
        expected by the Phase 1 ML Pipeline (best_model_pipeline.joblib).
        """
        row = {
            "race": patient.get("race", "Missing"),
            "gender": patient["gender"],
            "age": patient["age_bracket"],
            "admission_type_id": int(admission["admission_type_id"]),
            "discharge_disposition_id": int(admission["discharge_disposition_id"]),
            "admission_source_id": int(admission["admission_source_id"]),
            "time_in_hospital": int(admission["time_in_hospital"]),
            "medical_specialty": admission.get("medical_specialty", "Missing"),
            "num_lab_procedures": int(clinical.get("num_lab_procedures", 0)),
            "num_procedures": int(clinical.get("num_procedures", 0)),
            "num_medications": int(clinical.get("num_medications", 1)),
            "number_outpatient": int(clinical.get("number_outpatient", 0)),
            "number_emergency": int(clinical.get("number_emergency", 0)),
            "number_inpatient": int(clinical.get("number_inpatient", 0)),
            "diag_1": str(admission["diag_1"]),
            "diag_2": str(admission["diag_2"]),
            "diag_3": str(admission["diag_3"]),
            "number_diagnoses": int(admission["number_diagnoses"]),
            "max_glu_serum": clinical.get("max_glu_serum", "None"),
            "A1Cresult": clinical.get("a1c_result", "None"),
            "change": clinical.get("change", "No"),
            "diabetesMed": clinical.get("diabetes_med", "Yes")
        }

        # Map 21 medication columns from DB field names to Dataset column names
        db_to_data_med_map = {
            "glyburide_metformin": "glyburide-metformin",
            "glipizide_metformin": "glipizide-metformin",
            "glimepiride_pioglitazone": "glimepiride-pioglitazone",
            "metformin_rosiglitazone": "metformin-rosiglitazone",
            "metformin_pioglitazone": "metformin-pioglitazone"
        }

        for med in MEDICATION_COLUMNS:
            db_key = med.replace("-", "_")
            row[med] = clinical.get(db_key, clinical.get(med, "No"))

        return pd.DataFrame([row])

    def record_admission_and_predict(
        self,
        patient_id: int,
        admission_data: Dict[str, Any],
        clinical_data: Dict[str, Any],
        doctor_id: Optional[int] = None,
        follow_up_date: Optional[str] = None,
        follow_up_status: str = "Scheduled",
        follow_up_notes: Optional[str] = None,
        auto_schedule_check_ins: bool = True
    ) -> Dict[str, Any]:
        """
        Executes an end-to-end clinical workflow:
        1. Verifies patient exists.
        2. Validates admission and clinical data.
        3. Formats patient record into Phase 1 ML Pipeline input DataFrame.
        4. Generates readmission risk probability and predicted class.
        5. Saves admission, clinical record, and prediction atomically in SQLite.
        6. Automatically provisions weekly check-ins for high-risk patients.
        7. Dispatches follow-up reminder to patient.
        """
        admission_data = dict(admission_data)
        clinical_data = dict(clinical_data)
        admission_data["patient_id"] = patient_id

        # Calculate BMI if height (cm) and weight (kg) are present
        if admission_data.get("height") and admission_data.get("weight") and not admission_data.get("bmi"):
            try:
                h_m = float(admission_data["height"]) / 100.0
                w_kg = float(admission_data["weight"])
                if h_m > 0:
                    admission_data["bmi"] = round(w_kg / (h_m * h_m), 2)
            except (ValueError, TypeError):
                pass

        # Validate inputs
        validate_medical_admission(admission_data)
        validate_clinical_record(clinical_data)

        # Retrieve patient demographics
        patient = self.get_patient(patient_id)
        if not patient:
            raise ValueError(f"Patient ID {patient_id} does not exist.")

        # Construct ML DataFrame input (strictly isolating manual vitals)
        pipeline_df = self._construct_pipeline_input(patient, admission_data, clinical_data)

        # Phase 1 Model Inference
        prob = float(self.pipeline.predict_proba(pipeline_df)[0, 1])
        pred_class = int(self.pipeline.predict(pipeline_df)[0])

        # Clinical Risk Stratification
        if prob >= 0.60:
            risk_tier = "High Risk"
            guidance = "Urgent: High probability of 30-day readmission. Schedule post-discharge clinical follow-up within 48-72h and conduct medication reconciliation."
        elif prob >= 0.40:
            risk_tier = "Moderate Risk"
            guidance = "Moderate risk: Monitor patient via telehealth within 7 days. Review outpatient support and disease management education."
        else:
            risk_tier = "Low Risk"
            guidance = "Low risk: Routine discharge protocol and standard primary care follow-up within 3-4 weeks."

        feature_snapshot = pipeline_df.to_dict(orient="records")[0]

        # Atomic SQLite Transaction
        with get_db_context(self.db_path) as conn:
            admission_id = MedicalRepository.create_admission(conn, admission_data)
            clinical_data["medical_admission_id"] = admission_id
            MedicalRepository.create_clinical_record(conn, clinical_data)

            pred_record = {
                "patient_id": patient_id,
                "medical_admission_id": admission_id,
                "doctor_id": doctor_id,
                "readmission_probability": round(prob, 4),
                "readmission_risk_percent": f"{prob * 100:.1f}%",
                "predicted_class": pred_class,
                "risk_tier": risk_tier,
                "clinical_recommendation": guidance,
                "model_version": "v1.0.0-RandomForest",
                "feature_snapshot_json": json.dumps(feature_snapshot),
                "follow_up_date": follow_up_date,
                "follow_up_status": follow_up_status,
                "follow_up_notes": follow_up_notes
            }
            prediction_id = PredictionRepository.create(conn, pred_record)

        # Post-discharge weekly check-in scheduling for high-risk patients
        if auto_schedule_check_ins and (risk_tier == "High Risk" or follow_up_date):
            self.schedule_patient_check_ins(patient_id, prediction_id=prediction_id, start_date=follow_up_date)

        # Dispatch follow-up reminder if follow_up_date is set
        if follow_up_date:
            reminder_msg = f"Reminder: Your post-discharge follow-up appointment is scheduled for {follow_up_date}. Please bring any recent lab reports."
            send_patient_reminder(
                patient_id=patient_id,
                reminder_type="Follow-Up Appointment",
                due_date=follow_up_date,
                message_text=reminder_msg,
                contact_number=patient.get("contact_number"),
                db_path=self.db_path
            )

        return {
            "prediction_id": prediction_id,
            "patient_id": patient_id,
            "patient_name": patient["name"],
            "patient_nbr": patient["patient_nbr"],
            "medical_admission_id": admission_id,
            "readmission_probability": round(prob, 4),
            "readmission_risk_percent": f"{prob * 100:.1f}%",
            "predicted_class": pred_class,
            "risk_tier": risk_tier,
            "clinical_recommendation": guidance,
            "follow_up_date": follow_up_date,
            "follow_up_status": follow_up_status,
            "follow_up_notes": follow_up_notes
        }

    # -------------------------------------------------------------------------
    # History & Audit Trails
    # -------------------------------------------------------------------------
    def get_patient_admissions(self, patient_id: int) -> List[Dict[str, Any]]:
        """Retrieves all past medical admissions and clinical encounters for a patient."""
        with get_db_context(self.db_path) as conn:
            return MedicalRepository.get_admissions_by_patient(conn, patient_id)

    def get_patient_history(self, patient_id: int) -> List[Dict[str, Any]]:
        """Retrieves all past predictions and clinical outcomes for a patient."""
        with get_db_context(self.db_path) as conn:
            return PredictionRepository.get_by_patient(conn, patient_id)

    def update_prediction_follow_up(
        self,
        prediction_id: int,
        follow_up_date: Optional[str],
        follow_up_status: str,
        follow_up_notes: Optional[str] = None
    ) -> bool:
        """Updates follow-up appointment date, outcome status, and notes for a prediction."""
        with get_db_context(self.db_path) as conn:
            return PredictionRepository.update_follow_up(
                conn, prediction_id, follow_up_date, follow_up_status, follow_up_notes
            )

    def get_recent_predictions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieves recent predictions across the hospital."""
        with get_db_context(self.db_path) as conn:
            return PredictionRepository.get_recent(conn, limit=limit)

    def get_analytics_dataframe(self, limit: int = 2000) -> pd.DataFrame:
        """
        Retrieves a rich analytical DataFrame joining predictions, patients,
        and clinical records for Plotly population cohort analysis.
        """
        with get_db_context(self.db_path) as conn:
            records = PredictionRepository.get_full_analytics_records(conn, limit=limit)
        return pd.DataFrame(records)

    # -------------------------------------------------------------------------
    # Connected Patient Portal: Weekly Check-Ins
    # -------------------------------------------------------------------------
    def schedule_patient_check_ins(
        self,
        patient_id: int,
        prediction_id: Optional[int] = None,
        start_date: Optional[str] = None,
        num_weeks: int = 4
    ) -> List[int]:
        """Creates scheduled weekly post-discharge check-in slots (Weeks 1 to N)."""
        base_date = datetime.now()
        if start_date:
            try:
                base_date = datetime.strptime(start_date[:10], "%Y-%m-%d")
            except Exception:
                base_date = datetime.now()

        created_ids = []
        with get_db_context(self.db_path) as conn:
            for w in range(1, num_weeks + 1):
                sched_date = (base_date + timedelta(days=w * 7)).strftime("%Y-%m-%d")
                ci_id = CheckInRepository.create_schedule(conn, patient_id, prediction_id, w, sched_date)
                created_ids.append(ci_id)

        # Dispatch an in-app reminder about the scheduled check-ins
        patient = self.get_patient(patient_id)
        if patient:
            msg = f"Your care plan includes {num_weeks} weekly check-ins. Please log your vitals and recovery status each week."
            send_patient_reminder(
                patient_id=patient_id,
                reminder_type="Weekly Check-In",
                due_date=(base_date + timedelta(days=7)).strftime("%Y-%m-%d"),
                message_text=msg,
                contact_number=patient.get("contact_number"),
                db_path=self.db_path
            )

        return created_ids

    def submit_patient_check_in(
        self,
        check_in_id: int,
        patient_id: int,
        symptom_status: str,
        home_blood_sugar: Optional[float] = None,
        home_systolic_bp: Optional[int] = None,
        home_diastolic_bp: Optional[int] = None,
        home_temperature: Optional[float] = None,
        visited_doctor: str = "Not Yet",
        patient_notes: Optional[str] = None
    ) -> bool:
        """Validates and records patient check-in telemetry."""
        payload = {
            "patient_id": patient_id,
            "week_number": 1,  # baseline validation
            "symptom_status": symptom_status,
            "visited_doctor": visited_doctor,
            "home_blood_sugar": home_blood_sugar,
            "home_systolic_bp": home_systolic_bp,
            "home_diastolic_bp": home_diastolic_bp
        }
        validate_check_in(payload)

        with get_db_context(self.db_path) as conn:
            return CheckInRepository.submit(
                conn=conn,
                check_in_id=check_in_id,
                symptom_status=symptom_status,
                home_blood_sugar=home_blood_sugar,
                home_systolic_bp=home_systolic_bp,
                home_diastolic_bp=home_diastolic_bp,
                home_temperature=home_temperature,
                visited_doctor=visited_doctor,
                patient_notes=patient_notes
            )

    def review_patient_check_in(self, check_in_id: int, doctor_review_notes: str) -> bool:
        """Records physician clinical review notes for a submitted check-in."""
        with get_db_context(self.db_path) as conn:
            return CheckInRepository.review(conn, check_in_id, doctor_review_notes.strip())

    def get_patient_check_ins(self, patient_id: int) -> List[Dict[str, Any]]:
        """Retrieves all post-discharge check-ins for a patient."""
        with get_db_context(self.db_path) as conn:
            return CheckInRepository.get_by_patient(conn, patient_id)

    def get_all_pending_check_ins(self) -> List[Dict[str, Any]]:
        """Retrieves check-ins that are overdue or awaiting physician review."""
        with get_db_context(self.db_path) as conn:
            return CheckInRepository.get_all_pending_or_missed(conn)

    # -------------------------------------------------------------------------
    # Connected Patient Portal: Medical Reports & Documents
    # -------------------------------------------------------------------------
    def save_patient_report(
        self,
        patient_id: int,
        report_title: str,
        file_bytes: bytes,
        original_filename: str,
        uploaded_by: str = "Patient",
        patient_notes: Optional[str] = None
    ) -> int:
        """
        Validates, saves file to local disk under database/uploads/reports/<patient_id>/,
        and registers the report metadata in SQLite.
        """
        file_type = validate_report_file(original_filename, len(file_bytes))

        # Target directory isolation per patient
        patient_folder = UPLOADS_DIR / str(patient_id)
        patient_folder.mkdir(parents=True, exist_ok=True)

        # Sanitize filename with timestamp prefix to prevent collisions
        safe_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{Path(original_filename).name}"
        saved_file_path = patient_folder / safe_name

        with open(saved_file_path, "wb") as f:
            f.write(file_bytes)

        with get_db_context(self.db_path) as conn:
            report_id = ReportRepository.create(
                conn=conn,
                patient_id=patient_id,
                report_title=report_title.strip(),
                file_name=safe_name,
                file_path=str(saved_file_path),
                file_type=file_type,
                uploaded_by=uploaded_by,
                patient_notes=patient_notes
            )
        return report_id

    def review_patient_report(self, report_id: int, doctor_review_notes: str) -> bool:
        """Records physician clinical review notes for an uploaded patient report."""
        with get_db_context(self.db_path) as conn:
            return ReportRepository.review(conn, report_id, doctor_review_notes.strip())

    def get_patient_reports(self, patient_id: int) -> List[Dict[str, Any]]:
        """Retrieves all medical reports uploaded by or for a patient."""
        with get_db_context(self.db_path) as conn:
            return ReportRepository.get_by_patient(conn, patient_id)

    def get_pending_report_reviews(self) -> List[Dict[str, Any]]:
        """Retrieves all patient reports awaiting physician review."""
        with get_db_context(self.db_path) as conn:
            return ReportRepository.get_pending_reviews(conn)

    # -------------------------------------------------------------------------
    # Connected Patient Portal: Reminders & Alerts
    # -------------------------------------------------------------------------
    def get_patient_reminders(self, patient_id: int) -> List[Dict[str, Any]]:
        """Retrieves reminders and notifications for a patient."""
        with get_db_context(self.db_path) as conn:
            return ReminderRepository.get_by_patient(conn, patient_id)

    def dispatch_patient_reminder(
        self,
        patient_id: int,
        reminder_type: str,
        due_date: str,
        message_text: str
    ) -> Dict[str, Any]:
        """Dispatches a reminder via configured channel (SMS/WhatsApp or In-App)."""
        patient = self.get_patient(patient_id)
        contact = patient.get("contact_number") if patient else None
        return send_patient_reminder(
            patient_id=patient_id,
            reminder_type=reminder_type,
            due_date=due_date,
            message_text=message_text,
            contact_number=contact,
            db_path=self.db_path
        )
