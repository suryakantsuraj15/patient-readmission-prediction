"""
Database Initialization and Real-Data Seeding Module.
Populates SQLite with standard clinical roles/users and registers sample
patients extracted directly from diabetic_data.csv (NO fake clinical data).
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.config import DATA_PATH, DEMO_PASSWORD, ADMIN_PASSWORD
from src.database.connection import init_db, DEFAULT_DB_PATH
from src.database.service import HospitalBackendService
from src.data_loader import load_raw_data, clean_and_prepare_data


def seed_database(db_path: Path = DEFAULT_DB_PATH, num_sample_patients: int = 5):
    """
    Initializes schema and seeds realistic provider accounts and
    real clinical patient encounters directly from diabetic_data.csv.
    """
    print(f"Initializing database schema at: {db_path}...")
    init_db(db_path)
    service = HospitalBackendService(db_path=db_path)

    print("\n--- Seeding Healthcare Provider Accounts ---")
    users_to_seed = [
        {
            "username": "dr_smith",
            "password": DEMO_PASSWORD,
            "full_name": "Dr. Sarah Smith, MD",
            "role": "Doctor",
            "email": "sarah.smith@hospital.org"
        },
        {
            "username": "dr_patel",
            "password": DEMO_PASSWORD,
            "full_name": "Dr. Rajesh Patel, MD",
            "role": "Doctor",
            "email": "rajesh.patel@hospital.org"
        },
        {
            "username": "nurse_johnson",
            "password": DEMO_PASSWORD,
            "full_name": "Emily Johnson, RN",
            "role": "Nurse",
            "email": "emily.johnson@hospital.org"
        },
        {
            "username": "admin",
            "password": ADMIN_PASSWORD,
            "full_name": "System Administrator",
            "role": "Admin",
            "email": "admin@hospital.org"
        }
    ]

    doctor_ids = []
    for u in users_to_seed:
        try:
            created = service.register_user(u)
            print(f"  Created user: {created['username']} ({created['role']}) - ID: {created['id']}")
            if created["role"] == "Doctor":
                doctor_ids.append(created["id"])
        except Exception as e:
            print(f"  User '{u['username']}' notice: {e}")
            # If already exists, fetch ID
            user_info = service.authenticate_user(u["username"], u["password"])
            if user_info and user_info["role"] == "Doctor":
                doctor_ids.append(user_info["id"])

    print("\n--- Seeding Real Patient Encounters from diabetic_data.csv ---")
    raw_df = load_raw_data(DATA_PATH)
    clean_X, clean_y = clean_and_prepare_data(raw_df)

    # Pick diverse real encounters: 2 positive cases (<30 readmission) and 3 negative cases
    pos_indices = clean_y[clean_y == 1].index[:2].tolist()
    neg_indices = clean_y[clean_y == 0].index[:num_sample_patients - 2].tolist()
    sample_indices = pos_indices + neg_indices

    # Fake names for HIPAA-like realism, but ALL clinical data is 100% real
    names = [
        "Eleanor Vance",
        "Arthur Pendelton",
        "Maria Rodriguez",
        "James O'Connor",
        "Grace Chen"
    ]

    for i, idx in enumerate(sample_indices):
        raw_row = clean_X.iloc[idx]
        actual_label = clean_y.iloc[idx]
        mrn = f"MRN-{100000 + i}"
        doc_id = doctor_ids[i % len(doctor_ids)] if doctor_ids else None

        # 1. Register Patient Demographics
        patient_data = {
            "patient_nbr": mrn,
            "name": names[i % len(names)],
            "gender": raw_row["gender"],
            "age_bracket": raw_row["age"],
            "race": raw_row["race"] if raw_row["race"] != "?" else "Missing",
            "contact_number": f"+1-555-010{i}"
        }

        try:
            patient_id = service.register_patient(patient_data, registered_by=doc_id)
            print(f"\nRegistered Patient: {patient_data['name']} (MRN: {mrn}, ID: {patient_id})")
        except ValueError as e:
            print(f"Patient notice: {e}")
            existing = service.search_patients(mrn)
            patient_id = existing[0]["id"]

        # 2. Extract Medical Admission Details
        admission_data = {
            "admission_type_id": int(raw_row["admission_type_id"]),
            "discharge_disposition_id": int(raw_row["discharge_disposition_id"]),
            "admission_source_id": int(raw_row["admission_source_id"]),
            "time_in_hospital": int(raw_row["time_in_hospital"]),
            "medical_specialty": raw_row["medical_specialty"] if raw_row["medical_specialty"] != "?" else "Missing",
            "diag_1": str(raw_row["diag_1"]),
            "diag_2": str(raw_row["diag_2"]),
            "diag_3": str(raw_row["diag_3"]),
            "number_diagnoses": int(raw_row["number_diagnoses"])
        }

        # 3. Extract Clinical & Laboratory Details
        clinical_data = {
            "num_lab_procedures": int(raw_row["num_lab_procedures"]),
            "num_procedures": int(raw_row["num_procedures"]),
            "num_medications": int(raw_row["num_medications"]),
            "number_outpatient": int(raw_row["number_outpatient"]),
            "number_emergency": int(raw_row["number_emergency"]),
            "number_inpatient": int(raw_row["number_inpatient"]),
            "max_glu_serum": raw_row["max_glu_serum"] if raw_row["max_glu_serum"] != "?" else "None",
            "a1c_result": raw_row["A1Cresult"] if raw_row["A1Cresult"] != "?" else "None",
            "change": raw_row["change"],
            "diabetes_med": raw_row["diabetesMed"]
        }

        # Add medication statuses
        for med in [
            "metformin", "repaglinide", "nateglinide", "chlorpropamide",
            "glimepiride", "acetohexamide", "glipizide", "glyburide",
            "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
            "miglitol", "troglitazone", "tolazamide", "insulin"
        ]:
            if med in raw_row:
                clinical_data[med] = raw_row[med]

        # 4. Generate & Record Prediction via Phase 1 ML Pipeline
        res = service.record_admission_and_predict(
            patient_id=patient_id,
            admission_data=admission_data,
            clinical_data=clinical_data,
            doctor_id=doc_id
        )

        outcome_str = "Readmitted <30d" if actual_label == 1 else "Not Readmitted <30d"
        print(f"  Prediction Recorded: Risk = {res['readmission_risk_percent']} | Tier: {res['risk_tier']}")
        print(f"  Actual Dataset Label: {outcome_str} (Class {actual_label})")

    print("\nDatabase initialization & seeding completed successfully!")


if __name__ == "__main__":
    seed_database()
