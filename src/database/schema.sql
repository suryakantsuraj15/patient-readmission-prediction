-- ============================================================================
-- Patient Readmission Prediction System - SQLite Database Schema
-- Strict relational integrity, foreign key cascades, and domain constraints.
-- ============================================================================

PRAGMA foreign_keys = ON;

-- 1. Users / Healthcare Providers Table
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('Doctor', 'Nurse', 'Admin', 'Researcher')),
    email TEXT UNIQUE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Patients Table (Demographics & Registration)
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_nbr TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    gender TEXT NOT NULL CHECK(gender IN ('Female', 'Male')),
    age_bracket TEXT NOT NULL CHECK(age_bracket IN (
        '[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
        '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'
    )),
    race TEXT DEFAULT 'Missing' CHECK(race IN (
        'Caucasian', 'AfricanAmerican', 'Hispanic', 'Asian', 'Other', 'Missing'
    )),
    blood_group TEXT DEFAULT 'Unknown' CHECK(blood_group IN ('A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-', 'Unknown')),
    address TEXT DEFAULT NULL,
    contact_number TEXT,
    password_hash TEXT DEFAULT NULL,
    salt TEXT DEFAULT NULL,
    registered_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. Medical Admissions Table (Encounter Specifics, Vitals & ICD-9 Diagnoses)
CREATE TABLE IF NOT EXISTS medical_admissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    encounter_id TEXT,
    admission_type_id INTEGER NOT NULL CHECK(admission_type_id BETWEEN 1 AND 8),
    discharge_disposition_id INTEGER NOT NULL CHECK(discharge_disposition_id BETWEEN 1 AND 30),
    admission_source_id INTEGER NOT NULL CHECK(admission_source_id BETWEEN 1 AND 25),
    time_in_hospital INTEGER NOT NULL CHECK(time_in_hospital > 0),
    medical_specialty TEXT DEFAULT 'Missing',
    diag_1 TEXT NOT NULL,
    diag_2 TEXT NOT NULL,
    diag_3 TEXT NOT NULL,
    number_diagnoses INTEGER NOT NULL CHECK(number_diagnoses > 0),
    blood_pressure_systolic INTEGER DEFAULT NULL,
    blood_pressure_diastolic INTEGER DEFAULT NULL,
    heart_rate INTEGER DEFAULT NULL,
    oxygen_saturation REAL DEFAULT NULL,
    temperature REAL DEFAULT NULL,
    blood_sugar REAL DEFAULT NULL,
    cholesterol REAL DEFAULT NULL,
    height REAL DEFAULT NULL,
    weight REAL DEFAULT NULL,
    bmi REAL DEFAULT NULL,
    medical_history_notes TEXT DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 4. Clinical Records Table (Laboratory Tests, Historical Utilization & 21 Medications)
CREATE TABLE IF NOT EXISTS clinical_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    medical_admission_id INTEGER UNIQUE NOT NULL REFERENCES medical_admissions(id) ON DELETE CASCADE,
    num_lab_procedures INTEGER NOT NULL CHECK(num_lab_procedures >= 0),
    num_procedures INTEGER NOT NULL CHECK(num_procedures >= 0),
    num_medications INTEGER NOT NULL CHECK(num_medications > 0),
    number_outpatient INTEGER NOT NULL DEFAULT 0 CHECK(number_outpatient >= 0),
    number_emergency INTEGER NOT NULL DEFAULT 0 CHECK(number_emergency >= 0),
    number_inpatient INTEGER NOT NULL DEFAULT 0 CHECK(number_inpatient >= 0),
    max_glu_serum TEXT DEFAULT 'None' CHECK(max_glu_serum IN ('None', 'Norm', '>200', '>300')),
    a1c_result TEXT DEFAULT 'None' CHECK(a1c_result IN ('None', 'Norm', '>7', '>8')),
    
    -- 21 Active Diabetic Medications from the Dataset
    metformin TEXT DEFAULT 'No' CHECK(metformin IN ('No', 'Steady', 'Up', 'Down')),
    repaglinide TEXT DEFAULT 'No' CHECK(repaglinide IN ('No', 'Steady', 'Up', 'Down')),
    nateglinide TEXT DEFAULT 'No' CHECK(nateglinide IN ('No', 'Steady', 'Up', 'Down')),
    chlorpropamide TEXT DEFAULT 'No' CHECK(chlorpropamide IN ('No', 'Steady', 'Up', 'Down')),
    glimepiride TEXT DEFAULT 'No' CHECK(glimepiride IN ('No', 'Steady', 'Up', 'Down')),
    acetohexamide TEXT DEFAULT 'No' CHECK(acetohexamide IN ('No', 'Steady', 'Up', 'Down')),
    glipizide TEXT DEFAULT 'No' CHECK(glipizide IN ('No', 'Steady', 'Up', 'Down')),
    glyburide TEXT DEFAULT 'No' CHECK(glyburide IN ('No', 'Steady', 'Up', 'Down')),
    tolbutamide TEXT DEFAULT 'No' CHECK(tolbutamide IN ('No', 'Steady', 'Up', 'Down')),
    pioglitazone TEXT DEFAULT 'No' CHECK(pioglitazone IN ('No', 'Steady', 'Up', 'Down')),
    rosiglitazone TEXT DEFAULT 'No' CHECK(rosiglitazone IN ('No', 'Steady', 'Up', 'Down')),
    acarbose TEXT DEFAULT 'No' CHECK(acarbose IN ('No', 'Steady', 'Up', 'Down')),
    miglitol TEXT DEFAULT 'No' CHECK(miglitol IN ('No', 'Steady', 'Up', 'Down')),
    troglitazone TEXT DEFAULT 'No' CHECK(troglitazone IN ('No', 'Steady', 'Up', 'Down')),
    tolazamide TEXT DEFAULT 'No' CHECK(tolazamide IN ('No', 'Steady', 'Up', 'Down')),
    insulin TEXT DEFAULT 'No' CHECK(insulin IN ('No', 'Steady', 'Up', 'Down')),
    glyburide_metformin TEXT DEFAULT 'No' CHECK(glyburide_metformin IN ('No', 'Steady', 'Up', 'Down')),
    glipizide_metformin TEXT DEFAULT 'No' CHECK(glipizide_metformin IN ('No', 'Steady', 'Up', 'Down')),
    glimepiride_pioglitazone TEXT DEFAULT 'No' CHECK(glimepiride_pioglitazone IN ('No', 'Steady', 'Up', 'Down')),
    metformin_rosiglitazone TEXT DEFAULT 'No' CHECK(metformin_rosiglitazone IN ('No', 'Steady', 'Up', 'Down')),
    metformin_pioglitazone TEXT DEFAULT 'No' CHECK(metformin_pioglitazone IN ('No', 'Steady', 'Up', 'Down')),
    
    change TEXT DEFAULT 'No' CHECK(change IN ('No', 'Ch')),
    diabetes_med TEXT DEFAULT 'Yes' CHECK(diabetes_med IN ('Yes', 'No')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 5. Predictions & Readmission History Table
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    medical_admission_id INTEGER REFERENCES medical_admissions(id) ON DELETE SET NULL,
    doctor_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    readmission_probability REAL NOT NULL CHECK(readmission_probability BETWEEN 0.0 AND 1.0),
    readmission_risk_percent TEXT NOT NULL,
    predicted_class INTEGER NOT NULL CHECK(predicted_class IN (0, 1)),
    risk_tier TEXT NOT NULL CHECK(risk_tier IN ('Low Risk', 'Moderate Risk', 'High Risk')),
    clinical_recommendation TEXT NOT NULL,
    model_version TEXT DEFAULT 'v1.0.0-RandomForest',
    feature_snapshot_json TEXT NOT NULL,
    follow_up_date TEXT DEFAULT NULL,
    follow_up_status TEXT DEFAULT 'Scheduled' CHECK(follow_up_status IN ('Scheduled', 'Completed', 'Readmitted', 'Not Readmitted', 'Cancelled', 'Pending')),
    follow_up_notes TEXT DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 6. Post-Discharge Patient Weekly Check-Ins Table
CREATE TABLE IF NOT EXISTS patient_check_ins (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    prediction_id INTEGER REFERENCES predictions(id) ON DELETE SET NULL,
    week_number INTEGER NOT NULL CHECK(week_number BETWEEN 1 AND 12),
    scheduled_date TEXT NOT NULL,
    submission_date TEXT DEFAULT NULL,
    symptom_status TEXT CHECK(symptom_status IN ('Stable', 'Mild Symptoms', 'Worsened', 'Pending')) DEFAULT 'Pending',
    home_blood_sugar REAL DEFAULT NULL,
    home_systolic_bp INTEGER DEFAULT NULL,
    home_diastolic_bp INTEGER DEFAULT NULL,
    home_temperature REAL DEFAULT NULL,
    visited_doctor TEXT CHECK(visited_doctor IN ('Yes', 'No', 'Not Yet')) DEFAULT 'Not Yet',
    patient_notes TEXT DEFAULT NULL,
    doctor_review_status TEXT CHECK(doctor_review_status IN ('Pending Review', 'Reviewed')) DEFAULT 'Pending Review',
    doctor_review_notes TEXT DEFAULT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 7. Patient Uploaded Medical & Laboratory Reports Table
CREATE TABLE IF NOT EXISTS patient_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    report_title TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_type TEXT NOT NULL CHECK(file_type IN ('pdf', 'image')),
    uploaded_by TEXT NOT NULL CHECK(uploaded_by IN ('Patient', 'Doctor')),
    patient_notes TEXT DEFAULT NULL,
    doctor_review_status TEXT CHECK(doctor_review_status IN ('Pending Review', 'Reviewed')) DEFAULT 'Pending Review',
    doctor_review_notes TEXT DEFAULT NULL,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 8. Patient Reminders & Notifications Table
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    reminder_type TEXT NOT NULL CHECK(reminder_type IN ('Follow-Up Appointment', 'Weekly Check-In', 'Medication Refill')),
    due_date TEXT NOT NULL,
    channel TEXT CHECK(channel IN ('In-App', 'SMS', 'WhatsApp')) DEFAULT 'In-App',
    delivery_status TEXT CHECK(delivery_status IN ('Delivered', 'Sent', 'Pending', 'Failed')) DEFAULT 'Delivered',
    message_text TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Performance Indexes
CREATE INDEX IF NOT EXISTS idx_patients_nbr ON patients(patient_nbr);
CREATE INDEX IF NOT EXISTS idx_patients_name ON patients(name);
CREATE INDEX IF NOT EXISTS idx_admissions_patient ON medical_admissions(patient_id);
CREATE INDEX IF NOT EXISTS idx_predictions_patient ON predictions(patient_id);
CREATE INDEX IF NOT EXISTS idx_predictions_doctor ON predictions(doctor_id);
CREATE INDEX IF NOT EXISTS idx_check_ins_patient ON patient_check_ins(patient_id);
CREATE INDEX IF NOT EXISTS idx_reports_patient ON patient_reports(patient_id);
CREATE INDEX IF NOT EXISTS idx_reminders_patient ON reminders(patient_id);

