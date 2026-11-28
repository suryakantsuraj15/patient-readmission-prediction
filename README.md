# Patient Readmission Prediction Using Hybrid Feature Engineering

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Scikit--Learn-1.4+-orange.svg)](https://scikit-learn.org/)
[![Database](https://img.shields.io/badge/Database-SQLite-lightgrey.svg)](https://www.sqlite.org/)
[![UI](https://img.shields.io/badge/Dashboard-Streamlit-red.svg)](https://streamlit.io/)
[![Visualizations](https://img.shields.io/badge/Analytics-Plotly-purple.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, clinically grounded machine learning platform and clinical decision-support system designed to predict **30-day hospital readmissions** for diabetic inpatients. Built as an MCA final-year capstone project following clean architecture, leakage-free data science standards, and healthcare information security best practices.

---

## 1. Project Overview

Hospital readmissions—particularly **unplanned readmissions within 30 days of discharge**—are one of the most critical quality metrics in modern healthcare. Under the **Hospital Readmissions Reduction Program (HRRP)** administered by the Centers for Medicare & Medicaid Services (CMS), hospitals face substantial financial penalties if their 30-day readmission rates exceed expected benchmarks.

Predicting which patients are at high risk of early readmission allows multidisciplinary hospital care teams to deploy targeted clinical interventions:
- Post-discharge phone follow-ups within 48–72 hours
- In-depth medication reconciliation to avoid adverse drug events
- Outpatient diabetes self-management education and telehealth monitoring
- Home health nursing evaluation for frail or elderly patients

This project delivers a complete 5-phase software architecture:
1. **Phase 1: ML Core Pipeline & Hybrid Feature Engineering** (ICD-9 mapping, clinical ratios, multi-model benchmark, and serialized pipeline)
2. **Phase 2: Relational SQLite Backend** (ACID-compliant storage, PBKDF2 password hashing, and parameterized query security)
3. **Phase 3: Streamlit Provider Application** (Role-based access, patient enrollment, interactive clinical intake, and real-time risk scoring)
4. **Phase 4: Advanced Analytics & Plotly Dashboard** (Cohort risk stratification, length-of-stay correlation, model performance scorecards, and CSV auditing)
5. **Phase 5: Security Review, Verification & GitHub Packaging** (Zero-secret leakage, `.gitignore` privacy compliance, and 100% automated test coverage)

---

## 2. Key Features

- **Leakage-Free Clinical Pipeline**: Deduplication by patient identifier (`patient_nbr`), removal of deceased/hospice cases, and strict fit/transform isolation between training and testing splits.
- **Hybrid Feature Engineering**: Combines **Clinical Domain Knowledge** (700+ ICD-9 codes grouped into 9 chapters, polypharmacy scoring across 21 diabetic medications, dosage titration tracking) and **Data-Driven Care Ratios** (inpatient burden ratio, procedures-per-day, treatment intensity).
- **Benchmarked Classifiers**: Compares Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting under balanced class weighting.
- **Multi-Role Healthcare Security**: Role-based authentication (Doctor, Nurse, Admin) using NIST-compliant PBKDF2-HMAC-SHA256 password hashing with unique 16-byte cryptographic salts.
- **Interactive Plotly Visualizations**: Real-time risk gauge indicator, cohort donut distributions, stay-duration scatter correlations, and interactive confusion matrix heatmaps.
- **One-Click Audit & CSV Export**: Export filtered prediction audit trails and population cohort analytics for clinical audits.
- **Privacy First**: Raw patient data (`diabetic_data.csv`) and production databases are strictly excluded from version control via `.gitignore`.

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Programming Language** | Python 3.12 |
| **Data Processing & ML** | Scikit-Learn, Pandas, NumPy, Joblib |
| **Backend & Database** | SQLite3 (ACID compliant, Foreign Key constraints, WAL mode) |
| **Security & Auth** | `hashlib` (PBKDF2-HMAC-SHA256), `secrets` (constant-time digest) |
| **User Interface** | Streamlit (responsive multi-page layout, session state management) |
| **Data Visualization** | Plotly Express & Plotly Graph Objects |
| **Testing** | Python `unittest` framework |

---

## 4. Repository Folder Structure

```
patient-readmission-prediction/
│
├── app.py                             # Main Streamlit application entry point & router
├── requirements.txt                   # Production dependency specifications
├── .env.example                       # Environment variables template
├── .gitignore                         # Strict exclusion for patient data, databases & secrets
├── LICENSE                            # MIT License
├── README.md                          # Comprehensive documentation & viva examination guide
├── run_pipeline.py                    # Master CLI script executing Phase 1 end-to-end
│
├── database/
│   └── readmission.db                 # SQLite database (auto-generated; excluded from Git)
│
├── models/
│   ├── best_model_pipeline.joblib     # Complete serialized pipeline (preprocessing + Random Forest)
│   ├── model_comparison_results.json  # Comprehensive metric scorecard across all 4 models
│   ├── feature_importance.csv         # Ranked feature importances
│   └── random_forest_feature_importance.csv
│
├── src/
│   ├── __init__.py                    # Source package initialization
│   ├── config.py                      # Central configuration, paths, medication lists, env overrides
│   ├── data_loader.py                 # Data loading, profiling, clinical filtering, and deduplication
│   ├── preprocessor.py                # Scikit-learn transformer: ICD-9 mapping & categorical binning
│   ├── feature_engineering.py         # Scikit-learn transformer: Hybrid clinical & statistical ratios
│   ├── pipeline.py                    # Scikit-learn Pipeline assembler (ColumnTransformer + Classifier)
│   ├── train.py                       # Stratified training orchestration & candidate benchmarking
│   ├── evaluate.py                    # Metric computation (Accuracy, Precision, Recall, F1, ROC-AUC, CM)
│   ├── predict.py                     # CLI inference utility demonstrating pipeline loading & scoring
│   │
│   ├── database/
│   │   ├── __init__.py                # Database package exports
│   │   ├── schema.sql                 # DDL relational schema with foreign keys and check constraints
│   │   ├── connection.py              # Connection factory & transaction context manager
│   │   ├── security.py                # PBKDF2-HMAC-SHA256 password hashing & constant-time verify
│   │   ├── validators.py              # Domain validation matching real dataset specifications
│   │   ├── repositories.py            # Parameterized DAO layer (Users, Patients, Records, Predictions)
│   │   ├── service.py                 # HospitalBackendService connecting DB with ML pipeline
│   │   └── seed.py                    # Real-data seeding script using authentic dataset encounters
│   │
│   └── ui/
│       ├── __init__.py                # UI package initialization
│       ├── styles.py                  # Professional healthcare CSS theme
│       ├── auth_view.py               # Secure Login, quick-demo selector & staff registration
│       ├── dashboard_view.py          # Dashboard with KPIs, donut charts, and recent activity
│       ├── register_view.py           # Patient enrollment form with demographic validation
│       ├── predict_view.py            # Clinical intake form + Plotly gauge + ML prediction + disclaimer
│       ├── records_view.py            # Searchable patient directory & historical encounters
│       ├── history_view.py            # Prediction audit log with CSV export & JSON feature snapshot
│       └── analytics_view.py          # Advanced analytics: cohort patterns, model scorecard & drivers
│
└── tests/
    ├── __init__.py                    # Test package initialization
    ├── test_backend.py                # Database, auth, validation, follow-up & isolation tests (8 tests)
    ├── test_ui_integration.py         # Streamlit UI integration & E2E clinical workflow tests (3 tests)
    └── test_analytics.py              # Analytics queries, model benchmark loading & export tests (4 tests)
```

---

## 5. Dataset Instructions & Preprocessing

The system is trained and benchmarked on the real **Diabetes 130-US Hospitals (1999–2008)** clinical dataset from the UCI Machine Learning Repository:
- **Raw Dimensions**: 101,766 hospital encounters, 50 columns.
- **Unique Patients**: 71,518 distinct patients.

### Data Privacy & Safe Handling
> [!IMPORTANT]
> To comply with healthcare data privacy and HIPAA standards, `diabetic_data.csv` is strictly excluded in `.gitignore` and must **never** be committed to version control.
> If running the training pipeline from scratch, place `diabetic_data.csv` into the project root directory.

### Clinical Preprocessing Strategy
1. **Deduplication**: Retained only the first encounter per patient (`patient_nbr`) to eliminate temporal autocorrelation and prevent data leakage across splits.
2. **Clinical Exclusion Criteria**: Removed patients with discharge disposition IDs `11, 13, 14, 19, 20, 21` (expired or transferred to hospice care, as they cannot clinically be readmitted).
3. **Invalid Data Filtering**: Removed records with `gender == 'Unknown/Invalid'`.
4. **Dropped Uninformative Columns**:
   - `encounter_id` and `patient_nbr` (non-generalizable identifiers)
   - `weight` (>96% missing `?`)
   - `payer_code` (~40% missing `?`, administrative billing)
   - `examide` and `citoglipton` (100% constant `'No'`, zero variance)
5. **Effective Modeling Cohort**: **69,970 unique patient records**.

---

## 6. Hybrid Feature Engineering Architecture

The platform's predictive core derives two distinct families of features:

### A. Clinical Domain-Driven Features (Healthcare Knowledge)
1. **ICD-9 Diagnosis Chapter Grouping**: Maps 700+ raw ICD-9 codes across `diag_1`, `diag_2`, and `diag_3` into 9 clinical categories: Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary, Neoplasms, and Other.
2. **Comorbidity Score**: Quantifies the co-occurrence of multiple high-risk chronic conditions.
3. **Polypharmacy Index (`num_active_meds`)**: Counts active diabetic medications prescribed (`Steady`, `Up`, `Down`) across 21 monitored pharmaceuticals.
4. **Regimen Volatility (`med_dosage_changed`)**: Counts medications with dosage titrations (`Up` or `Down`).
5. **Glycemic Testing & Control Indicators**:
   - `a1c_tested` & `a1c_abnormal` (HbA1c test conducted and whether HbA1c $> 7\%$ or $> 8\%$).
   - `glucose_tested` & `glucose_abnormal` (Serum glucose conducted and severe hyperglycemia $> 200$ or $> 300\text{ mg/dL}$).

### B. Statistical & Care Intensity Ratios (Data-Driven)
1. **Prior Utilization Burden**:
   - $\text{total\_prior\_visits} = \text{number\_outpatient} + \text{number\_emergency} + \text{number\_inpatient}$
   - $\text{inpatient\_burden\_ratio} = \frac{\text{number\_inpatient}}{\text{total\_prior\_visits} + 1.0}$
   - $\text{high\_utilizer} = \mathbf{1}_{(\text{number\_inpatient} > 0 \lor \text{number\_emergency} > 0)}$
2. **In-Hospital Care Intensity Ratios**:
   - $\text{med\_per\_day} = \frac{\text{num\_medications}}{\text{time\_in\_hospital}}$
   - $\text{labs\_per_day} = \frac{\text{num\_lab\_procedures}}{\text{time\_in\_hospital}}$
   - $\text{treatment\_intensity} = \frac{\text{num\_medications} + \text{num\_lab\_procedures} + \text{num\_procedures}}{\text{time\_in_hospital}}$
3. **Continuous Age Metric (`age_numeric`)**: Converts bracketed intervals (`[70-80)`) into interval midpoints (75).

---

## 7. Model Evaluation & Benchmark Results

All models were evaluated on the unseen 20% test partition (13,994 patients) using balanced class weighting to handle target class imbalance (~9% early 30-day readmissions):

| Candidate Model | Accuracy | ROC-AUC | Recall (Sensitivity) | Precision | F1-Score | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **65.69%** | **0.6400** | 53.71% | **13.77%** | **0.2192** | **66.87%** |
| **Gradient Boosting** | 64.58% | 0.6399 | 54.74% | 13.54% | 0.2171 | 65.55% |
| **Logistic Regression** | 63.45% | 0.6348 | 55.30% | 13.22% | 0.2134 | 64.25% |
| **Decision Tree** | 55.82% | 0.6166 | **62.95%** | 12.14% | 0.2036 | 55.12% |

### Why Random Forest Was Selected:
1. **Highest ROC-AUC (0.6400)**: Optimal discriminative separation across varying clinical decision thresholds.
2. **Superior Precision & F1-Score**: Minimizes false alarm fatigue while successfully capturing over 53.7% of all high-risk 30-day readmissions.
3. **Ensemble Generalization**: Bagging over 150 de-correlated decision trees prevents overfitting to clinical noise.

---

## 8. Relational Database Architecture

The SQLite schema (`database/readmission.db`) enforces strict relational integrity with foreign keys enabled (`PRAGMA foreign_keys = ON;`):

- **`users`**: Provider credentials hashed with PBKDF2-HMAC-SHA256 (100,000 iterations) and 16-byte random salts. Roles: `Doctor`, `Nurse`, `Admin`, `Researcher`.
- **`patients`**: Master demographic registry (`patient_nbr` UNIQUE MRN, name, sex, age bracket, race, contact).
- **`medical_admissions`**: Encounter specifics (`time_in_hospital`, specialty, primary/secondary/tertiary ICD-9 codes, diagnosis count).
- **`clinical_records`**: 1-to-1 extension storing lab counts, prior visits, glucose/HbA1c tests, and the 21 diabetic medications.
- **`predictions`**: Audit trail linking patient, encounter, and doctor. Stores probability, predicted class, risk tier, recommendations, and an immutable JSON feature snapshot.

---

## 9. Installation & Quickstart Guide

### Prerequisites
- Python 3.12+ (or 3.10+)
- Pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/<your-username>/patient-readmission-prediction.git
cd patient-readmission-prediction
```

### Step 2: Set Up Virtual Environment (Recommended)
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Environment Configuration (Optional)
Copy the template to create a local `.env` file:
```bash
# Windows
copy .env.example .env

# Linux / macOS
cp .env.example .env
```

### Step 5: Initialize and Seed Database
Populate SQLite with standard clinical accounts and authentic patient encounters:
```bash
python src/database/seed.py
```

### Step 6: Launch the Streamlit Application
```bash
streamlit run app.py
```
The web dashboard will launch automatically at: **`http://localhost:8501`**.

---

## 10. Working Demonstration Accounts & Login Credentials

The application includes two distinct authentication portals accessible via tabs on the login page:

### A. Staff / Healthcare Provider Portal (Tab 1)
Pre-configured staff accounts with role-based access control:

| Clinical Role | Username | Working Password | Full Name | Default Department |
| :--- | :--- | :--- | :--- | :--- |
| **Attending Physician** | `dr_smith` | `Password123!` | Dr. Sarah Smith, MD | Inpatient Diabetic Care |
| **Cardiologist** | `dr_patel` | `Password123!` | Dr. Rajesh Patel, MD | Cardiology & Heart Failure |
| **Clinical Nurse** | `nurse_johnson` | `Password123!` | Emily Johnson, RN | Post-Discharge Monitoring |
| **System Administrator** | `admin` | `AdminPassword123!` | System Administrator | Hospital IT & Records |

*Note: A **Quick Demonstration Login** dropdown is built into Tab 1 to auto-fill credentials with one click during live presentations.*

### B. Connected Patient Access Portal (Tab 2)
Enrolled patients can log into their private portal using their **Medical Record Number (MRN)**:

| Patient Name | MRN (Username) | Default Portal Password | Demographics | Care Plan Status |
| :--- | :--- | :--- | :--- | :--- |
| **Eleanor Vance** | `MRN-100000` | `Patient@123` | [60-70), Male, O+ | 4 Weekly Check-Ins Active |
| **Arthur Pendelton** | `MRN-100001` | `Patient@123` | [40-50), Female, A+ | 7-Day Follow-Up Scheduled |
| **Maria Rodriguez** | `MRN-100002` | `Patient@123` | [0-10), Female, B+ | Stable Recovery |
| **James O'Connor** | `MRN-100003` | `Patient@123` | [10-20), Female, AB+ | Follow-Up Completed |
| **Grace Chen** | `MRN-100004` | `Patient@123` | [20-30), Female, O- | Routine Monitoring |

*Note: Newly registered patients default to `Patient@123` unless a custom password is specified during registration.*

---

## 11. Step-by-Step Viva & Demonstration Walkthrough

Follow this 7-step sequence for a complete viva evaluation of the Doctor-to-Patient-to-ML workflow:

### Step 1: Doctor Sign-In & Department Overview
1. Open the application at `http://localhost:8501`.
2. Under **Tab 1 ("Staff / Doctor Login")**, select `Dr. Sarah Smith, MD` from the quick dropdown and click **"Sign In to Clinical Portal"**.
3. Review the **Clinical Overview Dashboard**:
   - Live KPI cards: Total Registered Patients, Evaluated Predictions, High Risk Identified, and Active Follow-Ups.
   - Clinical Care Plan Alerts: Displays badges for **Missed Patient Check-Ins** and **Reports Pending Review**.
   - Interactive Plotly Donut and Histogram distributions.

### Step 2: Patient Registration with Clinical Demographics
1. Click **"📋 Patient Registration"** in the sidebar.
2. Enter patient details: Full Name, Sex, Age Bracket, Blood Group, Phone Number, and Address.
3. Click **"Register Patient in Database"**.
4. Notice the green success alert and the immediate quick-action button: **"🩺 Open Medical Details & Prediction"**. Click it to transition seamlessly to clinical assessment.

### Step 3: Medical Intake & Vital Signs Input
1. In **"🔬 Clinical Prediction"**, verify the patient's demographics are displayed.
2. In **Section C ("Vital Signs & Physical Measurements")**, enter:
   - Systolic/Diastolic BP (e.g. `130 / 84 mmHg`), Heart Rate (`76 bpm`), SpO2 (`98%`), Temperature (`98.6°F`), Blood Sugar (`145 mg/dL`), Height (`172 cm`), Weight (`75 kg`).
   - Notice the real-time calculated **BMI (25.35 kg/m²)** and category.
3. Complete Encounter, ICD-9 diagnoses, and medication fields.
4. Set a 7-day post-discharge appointment under **Section F**.
5. Click **"⚡ Calculate 30-Day Readmission Risk & Save Encounter"**.
6. View the interactive Plotly Gauge Indicator showing the risk percentage, risk tier badge, and clinical recommendation.

### Step 4: Patient Portal Login & Recovery Monitoring
1. Click **"🚪 Sign Out"** in the sidebar.
2. Select **Tab 2 ("👤 Patient Portal Login")**.
3. Choose the patient from the dropdown (or enter MRN and `Patient@123`) and click **"Sign In to Patient Portal"**.
4. Observe the patient-isolated portal:
   - Profile banner with MRN, Blood Group, and registered contact.
   - Active **In-App Reminders** with scheduled follow-up dates.
   - Latest hospital discharge care plan and physician guidance.

### Step 5: Weekly Health Telemetry Submission
1. In the Patient Portal, select **"📝 Weekly Health Check-Ins"**.
2. Fill out the Week 1 form:
   - Symptoms (`Stable`), Doctor Visited (`Yes`), Home Blood Sugar (`122 mg/dL`), Home BP (`124/80 mmHg`), Temperature (`98.4°F`), and a recovery note.
3. Click **"Submit Weekly Health Update"**.
4. View the updated status in **"📜 Past Check-In & Document History"**.

### Step 6: Patient Diagnostic Document Upload
1. Under **"📤 Upload Medical & Lab Reports"**, provide a Title (e.g., *"Post-Discharge Blood Glucose Slip"*).
2. Attach a sample PDF or PNG/JPG image file.
3. Click **"Upload Document Securely"**.
4. Confirm the file is saved under `database/uploads/reports/<patient_id>/` and listed with status `"Pending Review"`.

### Step 7: Doctor Review & Clinical Approval
1. Sign out of the Patient Portal and sign back in as `dr_smith`.
2. Notice the Dashboard alert indicates submitted check-ins and pending reports.
3. Navigate to **"👥 Patient Records"** and expand the patient's profile:
   - View historical encounters with recorded vital signs (BP, HR, SpO2, BMI).
   - Under **Post-Discharge Weekly Check-Ins**, expand the review form, enter physician notes, and click **"Approve & Save Check-In Review"**.
   - Under **Uploaded Documents**, preview/download the file, enter clinical review notes, and click **"Approve & Save Document Review"**.
4. Navigate to **"📈 Advanced Analytics"** to inspect population cohort correlations and model performance metrics.

---

## 12. Documented Risk Thresholds & Protocol Guidance

Risk categorization is based on documented probability thresholds:

| Risk Category | Probability Range | Clinical Protocol Recommendation |
| :--- | :--- | :--- |
| **🟢 Low Risk** | `< 40.0%` | Routine discharge protocol; standard primary care follow-up within 3–4 weeks. |
| **🟡 Medium / Moderate Risk** | `40.0% - 59.9%` | Telehealth check-in within 7 days; diabetes disease self-management education; review outpatient support. |
| **🔴 High Risk** | `≥ 60.0%` | Urgent post-discharge clinical visit within 48–72h; comprehensive medication reconciliation; home health evaluation. |

### Clinical Decision-Support Disclaimer
> ⚕️ **Clinical Decision-Support Disclaimer**: CarePredict AI is designed exclusively as an assistive decision-support recommendation tool for qualified healthcare professionals and hospital care coordinators. Predictive risk scores do not constitute a definitive medical diagnosis and should never supersede individualized clinical evaluation, physician judgment, or established hospital care protocols.

---

## 13. Verification & Automated Testing

The project includes an automated test suite covering database persistence, role security, telemetry, report validation, and UI integration:

```bash
# Run all 20 automated unit and integration tests
python -m unittest discover tests -v
```

### Test Coverage Summary:
- **`tests/test_backend.py`** (13 tests):
  - Database schema initialization and index creation
  - PBKDF2 password hashing, salt uniqueness, and constant-time verification
  - Staff user registration and credential authentication
  - Patient demographic validation and unique MRN constraints
  - End-to-end ML pipeline prediction and atomic SQLite persistence
  - Atomic transaction rollback upon validation failure
  - Post-discharge follow-up scheduling, persistence, and status updating
  - Strict patient record and encounter isolation by `patient_id` (zero cross-patient mixing)
  - Patient portal registration, blood group validation, and credential authentication
  - Clinical vitals validation, BMI computation, and persistence
  - Post-discharge weekly check-in scheduling, patient submission, and physician review
  - PDF/image report upload validation, isolated filesystem storage, and doctor review
  - Automated reminder generation and zero-cost in-app delivery
- **`tests/test_ui_integration.py`** (3 tests):
  - Streamlit UI module imports and view syntax checks (including Patient Portal)
  - End-to-end simulated clinical intake and scoring workflow
  - Complete Doctor -> Patient -> History Review -> ML Prediction -> Follow-Up workflow
- **`tests/test_analytics.py`** (4 tests):
  - Denormalized cohort analytics SQL join queries
  - Verification of `models/model_comparison_results.json` integrity across all 4 models
  - Verification of `models/feature_importance.csv`
  - CSV dataset serialization and export

**Test Result**: `Ran 20 tests in ~24s — OK (100% Passed)`.

---

## 14. Limitations & Future Roadmap

1. **Retrospective EHR Data**: Trained on the historic 130-US Hospitals cohort; modern EHR integration via HL7/FHIR would enable real-time ingestion.
2. **Single-Site vs Multi-Site Validation**: Models reflect inpatient diabetes records; ongoing validation on other acute chronic conditions (e.g. COPD, Heart Failure) represents an active area of expansion.
3. **Automated Re-training**: Scheduled pipeline retraining hooks can be integrated in future cloud deployments (e.g., via Airflow or cron schedules).

---

## 15. MCA Viva / Interview FAQs

**Q1: Why is Random Forest preferred over Logistic Regression for this clinical task?**
> *Answer*: Logistic Regression assumes linear additivity on the log-odds scale, whereas clinical readmission involves complex non-linear feature interactions (such as the combined effect of high prior inpatient visits, extended length of stay, and insulin dosage titration). Random Forest captures high-order non-linear interactions without overfitting due to bootstrap aggregation and random feature subsampling.

**Q2: How did you prevent data leakage in the pipeline?**
> *Answer*:
> 1. *Patient Deduplication*: Retained only the first encounter per patient so that the same individual's clinical trajectory did not appear in both train and test splits.
> 2. *Clinical Filtering*: Excluded deceased patients who cannot be readmitted before splitting.
> 3. *Strict Fit/Transform Isolation*: All scalers, imputers, and one-hot encoders were fit exclusively on `X_train` and only transformed on `X_test`.

**Q3: Why not rely on Accuracy alone?**
> *Answer*: With ~9% positive readmissions, a naive dummy classifier predicting "No Readmission" for everyone achieves 91% accuracy, but has 0% Recall. In healthcare, missing an at-risk patient (False Negative) carries clinical risk. ROC-AUC and Recall are far more informative.

**Q4: How does the application ensure database query security?**
> *Answer*: 100% of SQL statements in `src/database/repositories.py` use parameterized queries with `?` parameter markers. No dynamic string concatenation is used, eliminating SQL injection vulnerabilities.

---

## 16. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
