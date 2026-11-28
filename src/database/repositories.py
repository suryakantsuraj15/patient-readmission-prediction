"""
Data Access Layer (Repository Pattern) for SQLite Database.
All database queries use strictly parameterized SQL to prevent SQL injection vulnerabilities.
"""
import sqlite3
from typing import Optional, List, Dict, Any


class UserRepository:
    """Repository handling users/doctors persistence and credential retrieval."""

    @staticmethod
    def create(conn: sqlite3.Connection, data: Dict[str, Any]) -> int:
        sql = """
            INSERT INTO users (username, password_hash, salt, full_name, role, email)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        cursor = conn.execute(sql, (
            data["username"],
            data["password_hash"],
            data["salt"],
            data["full_name"],
            data.get("role", "Doctor"),
            data["email"]
        ))
        return cursor.lastrowid

    @staticmethod
    def get_by_username(conn: sqlite3.Connection, username: str) -> Optional[Dict[str, Any]]:
        sql = "SELECT * FROM users WHERE username = ?"
        cursor = conn.execute(sql, (username,))
        row = cursor.fetchone()
        return dict(row) if row else None

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, user_id: int) -> Optional[Dict[str, Any]]:
        sql = "SELECT id, username, full_name, role, email, created_at FROM users WHERE id = ?"
        cursor = conn.execute(sql, (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


class PatientRepository:
    """Repository handling patient demographics, registration, and searches."""

    @staticmethod
    def create(conn: sqlite3.Connection, data: Dict[str, Any]) -> int:
        sql = """
            INSERT INTO patients (
                patient_nbr, name, gender, age_bracket, race, blood_group, address,
                contact_number, password_hash, salt, registered_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = conn.execute(sql, (
            data["patient_nbr"],
            data["name"],
            data["gender"],
            data["age_bracket"],
            data.get("race", "Missing"),
            data.get("blood_group", "Unknown"),
            data.get("address"),
            data.get("contact_number"),
            data.get("password_hash"),
            data.get("salt"),
            data.get("registered_by")
        ))
        return cursor.lastrowid

    @staticmethod
    def update_credentials(conn: sqlite3.Connection, patient_id: int, password_hash: str, salt: str) -> bool:
        """Sets or updates the patient portal authentication credentials."""
        sql = "UPDATE patients SET password_hash = ?, salt = ? WHERE id = ?"
        cursor = conn.execute(sql, (password_hash, salt, patient_id))
        return cursor.rowcount > 0

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, patient_id: int) -> Optional[Dict[str, Any]]:
        sql = "SELECT * FROM patients WHERE id = ?"
        cursor = conn.execute(sql, (patient_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    @staticmethod
    def get_by_patient_nbr(conn: sqlite3.Connection, patient_nbr: str) -> Optional[Dict[str, Any]]:
        sql = "SELECT * FROM patients WHERE patient_nbr = ?"
        cursor = conn.execute(sql, (patient_nbr,))
        row = cursor.fetchone()
        return dict(row) if row else None

    @staticmethod
    def search(conn: sqlite3.Connection, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Searches patients by patient_nbr or full name using safe parameterized wildcards."""
        sql = """
            SELECT p.*, u.full_name as registered_by_name
            FROM patients p
            LEFT JOIN users u ON p.registered_by = u.id
            WHERE p.patient_nbr LIKE ? OR p.name LIKE ?
            ORDER BY p.id DESC
            LIMIT ?
        """
        search_pattern = f"%{query}%"
        cursor = conn.execute(sql, (search_pattern, search_pattern, limit))
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def list_all(conn: sqlite3.Connection, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        sql = """
            SELECT p.*, u.full_name as registered_by_name
            FROM patients p
            LEFT JOIN users u ON p.registered_by = u.id
            ORDER BY p.id DESC
            LIMIT ? OFFSET ?
        """
        cursor = conn.execute(sql, (limit, offset))
        return [dict(row) for row in cursor.fetchall()]


class MedicalRepository:
    """Repository handling encounter admissions and clinical laboratory/medication records."""

    @staticmethod
    def create_admission(conn: sqlite3.Connection, data: Dict[str, Any]) -> int:
        sql = """
            INSERT INTO medical_admissions (
                patient_id, encounter_id, admission_type_id, discharge_disposition_id,
                admission_source_id, time_in_hospital, medical_specialty,
                diag_1, diag_2, diag_3, number_diagnoses,
                blood_pressure_systolic, blood_pressure_diastolic, heart_rate,
                oxygen_saturation, temperature, blood_sugar, cholesterol,
                height, weight, bmi, medical_history_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = conn.execute(sql, (
            data["patient_id"],
            data.get("encounter_id"),
            data["admission_type_id"],
            data["discharge_disposition_id"],
            data["admission_source_id"],
            data["time_in_hospital"],
            data.get("medical_specialty", "Missing"),
            data["diag_1"],
            data["diag_2"],
            data["diag_3"],
            data["number_diagnoses"],
            data.get("blood_pressure_systolic"),
            data.get("blood_pressure_diastolic"),
            data.get("heart_rate"),
            data.get("oxygen_saturation"),
            data.get("temperature"),
            data.get("blood_sugar"),
            data.get("cholesterol"),
            data.get("height"),
            data.get("weight"),
            data.get("bmi"),
            data.get("medical_history_notes")
        ))
        return cursor.lastrowid

    @staticmethod
    def create_clinical_record(conn: sqlite3.Connection, data: Dict[str, Any]) -> int:
        sql = """
            INSERT INTO clinical_records (
                medical_admission_id, num_lab_procedures, num_procedures, num_medications,
                number_outpatient, number_emergency, number_inpatient,
                max_glu_serum, a1c_result,
                metformin, repaglinide, nateglinide, chlorpropamide, glimepiride,
                acetohexamide, glipizide, glyburide, tolbutamide, pioglitazone,
                rosiglitazone, acarbose, miglitol, troglitazone, tolazamide,
                insulin, glyburide_metformin, glipizide_metformin,
                glimepiride_pioglitazone, metformin_rosiglitazone, metformin_pioglitazone,
                change, diabetes_med
            ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?
            )
        """
        cursor = conn.execute(sql, (
            data["medical_admission_id"],
            data.get("num_lab_procedures", 0),
            data.get("num_procedures", 0),
            data.get("num_medications", 1),
            data.get("number_outpatient", 0),
            data.get("number_emergency", 0),
            data.get("number_inpatient", 0),
            data.get("max_glu_serum", "None"),
            data.get("a1c_result", "None"),
            data.get("metformin", "No"),
            data.get("repaglinide", "No"),
            data.get("nateglinide", "No"),
            data.get("chlorpropamide", "No"),
            data.get("glimepiride", "No"),
            data.get("acetohexamide", "No"),
            data.get("glipizide", "No"),
            data.get("glyburide", "No"),
            data.get("tolbutamide", "No"),
            data.get("pioglitazone", "No"),
            data.get("rosiglitazone", "No"),
            data.get("acarbose", "No"),
            data.get("miglitol", "No"),
            data.get("troglitazone", "No"),
            data.get("tolazamide", "No"),
            data.get("insulin", "No"),
            data.get("glyburide_metformin", "No"),
            data.get("glipizide_metformin", "No"),
            data.get("glimepiride_pioglitazone", "No"),
            data.get("metformin_rosiglitazone", "No"),
            data.get("metformin_pioglitazone", "No"),
            data.get("change", "No"),
            data.get("diabetes_med", "Yes")
        ))
        return cursor.lastrowid

    @staticmethod
    def get_admissions_by_patient(conn: sqlite3.Connection, patient_id: int) -> List[Dict[str, Any]]:
        sql = """
            SELECT ma.*, cr.num_lab_procedures, cr.num_procedures, cr.num_medications,
                   cr.number_inpatient, cr.max_glu_serum, cr.a1c_result, cr.insulin
            FROM medical_admissions ma
            LEFT JOIN clinical_records cr ON cr.medical_admission_id = ma.id
            WHERE ma.patient_id = ?
            ORDER BY ma.id DESC
        """
        cursor = conn.execute(sql, (patient_id,))
        return [dict(row) for row in cursor.fetchall()]


class PredictionRepository:
    """Repository handling prediction inference persistence and historical audit trails."""

    @staticmethod
    def create(conn: sqlite3.Connection, data: Dict[str, Any]) -> int:
        sql = """
            INSERT INTO predictions (
                patient_id, medical_admission_id, doctor_id,
                readmission_probability, readmission_risk_percent,
                predicted_class, risk_tier, clinical_recommendation,
                model_version, feature_snapshot_json,
                follow_up_date, follow_up_status, follow_up_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = conn.execute(sql, (
            data["patient_id"],
            data.get("medical_admission_id"),
            data.get("doctor_id"),
            data["readmission_probability"],
            data["readmission_risk_percent"],
            data["predicted_class"],
            data["risk_tier"],
            data["clinical_recommendation"],
            data.get("model_version", "v1.0.0-RandomForest"),
            data["feature_snapshot_json"],
            data.get("follow_up_date"),
            data.get("follow_up_status", "Scheduled"),
            data.get("follow_up_notes")
        ))
        return cursor.lastrowid

    @staticmethod
    def update_follow_up(
        conn: sqlite3.Connection,
        prediction_id: int,
        follow_up_date: Optional[str],
        follow_up_status: str,
        follow_up_notes: Optional[str] = None
    ) -> bool:
        """Updates the follow-up appointment date, status, and clinical notes for a prediction."""
        sql = """
            UPDATE predictions
            SET follow_up_date = ?, follow_up_status = ?, follow_up_notes = ?
            WHERE id = ?
        """
        cursor = conn.execute(sql, (follow_up_date, follow_up_status, follow_up_notes, prediction_id))
        return cursor.rowcount > 0

    @staticmethod
    def get_by_patient(conn: sqlite3.Connection, patient_id: int) -> List[Dict[str, Any]]:
        sql = """
            SELECT pr.*, u.full_name as doctor_name, p.name as patient_name, p.patient_nbr
            FROM predictions pr
            JOIN patients p ON pr.patient_id = p.id
            LEFT JOIN users u ON pr.doctor_id = u.id
            WHERE pr.patient_id = ?
            ORDER BY pr.id DESC
        """
        cursor = conn.execute(sql, (patient_id,))
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def get_recent(conn: sqlite3.Connection, limit: int = 50) -> List[Dict[str, Any]]:
        sql = """
            SELECT pr.*, u.full_name as doctor_name, p.name as patient_name, p.patient_nbr
            FROM predictions pr
            JOIN patients p ON pr.patient_id = p.id
            LEFT JOIN users u ON pr.doctor_id = u.id
            ORDER BY pr.id DESC
            LIMIT ?
        """
        cursor = conn.execute(sql, (limit,))
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def get_full_analytics_records(conn: sqlite3.Connection, limit: int = 2000) -> List[Dict[str, Any]]:
        """
        Retrieves denormalized clinical records joining predictions, patients,
        medical admissions, and laboratory/medication data for cohort analytics.
        """
        sql = """
            SELECT 
                pr.id as prediction_id,
                pr.created_at as prediction_date,
                pr.readmission_probability,
                pr.readmission_risk_percent,
                pr.predicted_class,
                pr.risk_tier,
                pr.clinical_recommendation,
                pr.follow_up_date,
                pr.follow_up_status,
                pr.follow_up_notes,
                p.id as patient_id,
                p.patient_nbr,
                p.name as patient_name,
                p.gender,
                p.age_bracket,
                p.race,
                ma.id as admission_id,
                ma.time_in_hospital,
                ma.admission_type_id,
                ma.discharge_disposition_id,
                ma.admission_source_id,
                ma.medical_specialty,
                ma.diag_1,
                ma.diag_2,
                ma.diag_3,
                ma.number_diagnoses,
                cr.num_lab_procedures,
                cr.num_procedures,
                cr.num_medications,
                cr.number_outpatient,
                cr.number_emergency,
                cr.number_inpatient,
                cr.max_glu_serum,
                cr.a1c_result,
                cr.insulin,
                cr.metformin,
                cr.change,
                cr.diabetes_med,
                u.full_name as doctor_name
            FROM predictions pr
            JOIN patients p ON pr.patient_id = p.id
            LEFT JOIN medical_admissions ma ON pr.medical_admission_id = ma.id
            LEFT JOIN clinical_records cr ON cr.medical_admission_id = ma.id
            LEFT JOIN users u ON pr.doctor_id = u.id
            ORDER BY pr.id DESC
            LIMIT ?
        """
        cursor = conn.execute(sql, (limit,))
        return [dict(row) for row in cursor.fetchall()]


class CheckInRepository:
    """Repository handling patient weekly post-discharge check-ins and physician reviews."""

    @staticmethod
    def create_schedule(
        conn: sqlite3.Connection,
        patient_id: int,
        prediction_id: Optional[int],
        week_number: int,
        scheduled_date: str
    ) -> int:
        sql = """
            INSERT INTO patient_check_ins (patient_id, prediction_id, week_number, scheduled_date)
            VALUES (?, ?, ?, ?)
        """
        cursor = conn.execute(sql, (patient_id, prediction_id, week_number, scheduled_date))
        return cursor.lastrowid

    @staticmethod
    def submit(
        conn: sqlite3.Connection,
        check_in_id: int,
        symptom_status: str,
        home_blood_sugar: Optional[float] = None,
        home_systolic_bp: Optional[int] = None,
        home_diastolic_bp: Optional[int] = None,
        home_temperature: Optional[float] = None,
        visited_doctor: str = "Not Yet",
        patient_notes: Optional[str] = None
    ) -> bool:
        sql = """
            UPDATE patient_check_ins
            SET submission_date = CURRENT_TIMESTAMP,
                symptom_status = ?,
                home_blood_sugar = ?,
                home_systolic_bp = ?,
                home_diastolic_bp = ?,
                home_temperature = ?,
                visited_doctor = ?,
                patient_notes = ?,
                doctor_review_status = 'Pending Review'
            WHERE id = ?
        """
        cursor = conn.execute(sql, (
            symptom_status, home_blood_sugar, home_systolic_bp,
            home_diastolic_bp, home_temperature, visited_doctor,
            patient_notes, check_in_id
        ))
        return cursor.rowcount > 0

    @staticmethod
    def review(conn: sqlite3.Connection, check_in_id: int, doctor_review_notes: str) -> bool:
        sql = """
            UPDATE patient_check_ins
            SET doctor_review_status = 'Reviewed',
                doctor_review_notes = ?
            WHERE id = ?
        """
        cursor = conn.execute(sql, (doctor_review_notes, check_in_id))
        return cursor.rowcount > 0

    @staticmethod
    def get_by_patient(conn: sqlite3.Connection, patient_id: int) -> List[Dict[str, Any]]:
        sql = """
            SELECT ci.*, p.name as patient_name, p.patient_nbr
            FROM patient_check_ins ci
            JOIN patients p ON ci.patient_id = p.id
            WHERE ci.patient_id = ?
            ORDER BY ci.week_number ASC, ci.scheduled_date ASC
        """
        cursor = conn.execute(sql, (patient_id,))
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def get_all_pending_or_missed(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
        """Returns check-ins that are overdue (scheduled date passed without submission) or pending review."""
        sql = """
            SELECT ci.*, p.name as patient_name, p.patient_nbr, p.contact_number
            FROM patient_check_ins ci
            JOIN patients p ON ci.patient_id = p.id
            WHERE (ci.submission_date IS NULL AND date(ci.scheduled_date) < date('now'))
               OR (ci.doctor_review_status = 'Pending Review' AND ci.submission_date IS NOT NULL)
            ORDER BY ci.scheduled_date ASC
        """
        cursor = conn.execute(sql)
        return [dict(row) for row in cursor.fetchall()]


class ReportRepository:
    """Repository handling patient medical and laboratory report documents and physician reviews."""

    @staticmethod
    def create(
        conn: sqlite3.Connection,
        patient_id: int,
        report_title: str,
        file_name: str,
        file_path: str,
        file_type: str,
        uploaded_by: str = "Patient",
        patient_notes: Optional[str] = None
    ) -> int:
        sql = """
            INSERT INTO patient_reports (
                patient_id, report_title, file_name, file_path, file_type,
                uploaded_by, patient_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        cursor = conn.execute(sql, (
            patient_id, report_title, file_name, file_path, file_type,
            uploaded_by, patient_notes
        ))
        return cursor.lastrowid

    @staticmethod
    def review(conn: sqlite3.Connection, report_id: int, doctor_review_notes: str) -> bool:
        sql = """
            UPDATE patient_reports
            SET doctor_review_status = 'Reviewed',
                doctor_review_notes = ?
            WHERE id = ?
        """
        cursor = conn.execute(sql, (doctor_review_notes, report_id))
        return cursor.rowcount > 0

    @staticmethod
    def get_by_patient(conn: sqlite3.Connection, patient_id: int) -> List[Dict[str, Any]]:
        sql = """
            SELECT pr.*, p.name as patient_name, p.patient_nbr
            FROM patient_reports pr
            JOIN patients p ON pr.patient_id = p.id
            WHERE pr.patient_id = ?
            ORDER BY pr.uploaded_at DESC
        """
        cursor = conn.execute(sql, (patient_id,))
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def get_pending_reviews(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
        """Returns all reports awaiting physician review."""
        sql = """
            SELECT pr.*, p.name as patient_name, p.patient_nbr
            FROM patient_reports pr
            JOIN patients p ON pr.patient_id = p.id
            WHERE pr.doctor_review_status = 'Pending Review'
            ORDER BY pr.uploaded_at DESC
        """
        cursor = conn.execute(sql)
        return [dict(row) for row in cursor.fetchall()]


class ReminderRepository:
    """Repository handling scheduled and dispatched patient reminders."""

    @staticmethod
    def create(
        conn: sqlite3.Connection,
        patient_id: int,
        reminder_type: str,
        due_date: str,
        channel: str,
        delivery_status: str,
        message_text: str
    ) -> int:
        sql = """
            INSERT INTO reminders (
                patient_id, reminder_type, due_date, channel, delivery_status, message_text
            ) VALUES (?, ?, ?, ?, ?, ?)
        """
        cursor = conn.execute(sql, (
            patient_id, reminder_type, due_date, channel, delivery_status, message_text
        ))
        return cursor.lastrowid

    @staticmethod
    def get_by_patient(conn: sqlite3.Connection, patient_id: int) -> List[Dict[str, Any]]:
        sql = """
            SELECT * FROM reminders
            WHERE patient_id = ?
            ORDER BY due_date DESC, created_at DESC
        """
        cursor = conn.execute(sql, (patient_id,))
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def mark_delivered(conn: sqlite3.Connection, reminder_id: int) -> bool:
        sql = "UPDATE reminders SET delivery_status = 'Delivered' WHERE id = ?"
        cursor = conn.execute(sql, (reminder_id,))
        return cursor.rowcount > 0

