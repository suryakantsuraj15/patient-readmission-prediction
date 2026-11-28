"""
Hybrid Feature Engineering Module.
Combines clinical domain-specific features (polypharmacy, glycemic control, comorbidity count)
with data-driven statistical features (utilization burden, hospital intensity ratios).
Implemented as a Scikit-Learn compatible Transformer.
"""
from typing import List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import MEDICATION_COLUMNS


class HybridFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transforms clean patient data by deriving hybrid clinical and statistical features:
    
    1. Clinical Domain Features:
       - num_active_meds: Count of active diabetes medications (polypharmacy index)
       - med_dosage_changed: Count of medications with dosage titrations (Up/Down)
       - has_diabetes_diag: Diabetes present in any diagnosis slot
       - has_circulatory_diag: Circulatory disorder present in any diagnosis slot
       - comorbidity_score: Count of chronic condition diagnoses present
       - a1c_tested: Binary flag indicating HbA1c test was ordered
       - a1c_abnormal: Binary flag for poorly controlled HbA1c (>7% or >8%)
       - glucose_tested: Binary flag indicating serum glucose test was ordered
       - glucose_abnormal: Binary flag for high serum glucose (>200 or >300 mg/dL)

    2. Statistical & Healthcare Utilization Features:
       - total_prior_visits: Sum of outpatient, emergency, and inpatient admissions
       - inpatient_burden_ratio: Ratio of inpatient visits to total prior visits
       - emergency_burden_ratio: Ratio of emergency visits to total prior visits
       - high_utilizer: Binary flag for patients with previous emergency or inpatient history
       - med_per_day: Medication prescribed per day of hospital stay
       - labs_per_day: Lab procedures per day of hospital stay
       - procedures_per_day: Non-lab procedures per day of hospital stay
       - diag_per_day: Diagnoses recorded per day of hospital stay
       - treatment_intensity: Combined clinical procedures per day of stay
    """

    def __init__(self, med_columns: List[str] = None):
        self.med_columns = med_columns or MEDICATION_COLUMNS

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X = X.copy()

        # -------------------------------------------------------------
        # 1. Clinical Domain Features: Polypharmacy & Medication Regimen
        # -------------------------------------------------------------
        present_meds = [m for m in self.med_columns if m in X.columns]
        
        if present_meds:
            # Polypharmacy count: number of medications currently active (Steady, Up, Down)
            X["num_active_meds"] = (X[present_meds].isin(["Steady", "Up", "Down"])).sum(axis=1)
            
            # Medication dosage instability: count of medications titrated Up or Down
            X["med_dosage_changed"] = (X[present_meds].isin(["Up", "Down"])).sum(axis=1)

        # Glycemic testing and control status
        if "A1Cresult" in X.columns:
            X["a1c_tested"] = (~X["A1Cresult"].isin(["None", ""])).astype(int)
            X["a1c_abnormal"] = (X["A1Cresult"].isin([">7", ">8"])).astype(int)

        if "max_glu_serum" in X.columns:
            X["glucose_tested"] = (~X["max_glu_serum"].isin(["None", ""])).astype(int)
            X["glucose_abnormal"] = (X["max_glu_serum"].isin([">200", ">300"])).astype(int)

        # Comorbidity & ICD-9 diagnosis indicators
        diag_cols = [c for c in ["diag_1_category", "diag_2_category", "diag_3_category"] if c in X.columns]
        if diag_cols:
            X["has_diabetes_diag"] = (X[diag_cols] == "Diabetes").any(axis=1).astype(int)
            X["has_circulatory_diag"] = (X[diag_cols] == "Circulatory").any(axis=1).astype(int)
            
            # Comorbidity score: number of chronic categories (excluding Missing and Other)
            chronic_cats = ["Diabetes", "Circulatory", "Respiratory", "Digestive", "Genitourinary", "Neoplasms"]
            X["comorbidity_score"] = (X[diag_cols].isin(chronic_cats)).sum(axis=1)

        # -------------------------------------------------------------
        # 2. Statistical & Healthcare Utilization Features
        # -------------------------------------------------------------
        util_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
        if all(c in X.columns for c in util_cols):
            X["total_prior_visits"] = X["number_outpatient"] + X["number_emergency"] + X["number_inpatient"]
            X["inpatient_burden_ratio"] = X["number_inpatient"] / (X["total_prior_visits"] + 1.0)
            X["emergency_burden_ratio"] = X["number_emergency"] / (X["total_prior_visits"] + 1.0)
            X["high_utilizer"] = ((X["number_inpatient"] > 0) | (X["number_emergency"] > 0)).astype(int)

        # In-hospital intensity ratios (normalized by length of stay)
        if "time_in_hospital" in X.columns:
            los = np.maximum(X["time_in_hospital"].values, 1.0)
            
            if "num_medications" in X.columns:
                X["med_per_day"] = X["num_medications"] / los
            
            if "num_lab_procedures" in X.columns:
                X["labs_per_day"] = X["num_lab_procedures"] / los
                
            if "num_procedures" in X.columns:
                X["procedures_per_day"] = X["num_procedures"] / los
                
            if "number_diagnoses" in X.columns:
                X["diag_per_day"] = X["number_diagnoses"] / los

            if all(c in X.columns for c in ["num_medications", "num_lab_procedures", "num_procedures"]):
                X["treatment_intensity"] = (X["num_medications"] + X["num_lab_procedures"] + X["num_procedures"]) / los

        return X
