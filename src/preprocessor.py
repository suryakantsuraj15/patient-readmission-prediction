"""
Clinical Data Preprocessing Module.
Custom Scikit-Learn Transformer for cleaning categorical features,
ICD-9 diagnosis grouping, and clinical ID collapsing.
"""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import AGE_MIDPOINT_MAP, TOP_MEDICAL_SPECIALTIES


def map_icd9_to_category(code: str) -> str:
    """
    Categorizes ICD-9 codes into standard clinical disease categories
    based on the clinical ontology established by Strack et al. (2014):
    - Circulatory: 390-459, 785
    - Respiratory: 460-519, 786
    - Digestive: 520-579, 787
    - Diabetes: 250.xx
    - Injury & Poisoning: 800-999
    - Musculoskeletal: 710-739
    - Genitourinary: 580-629, 788
    - Neoplasms: 140-239
    - Missing: '?'
    - Other: all other ICD-9 codes
    """
    if pd.isna(code) or code == "?" or str(code).strip() == "":
        return "Missing"
    
    code_str = str(code).strip()
    
    # Diabetes category check
    if code_str.startswith("250"):
        return "Diabetes"
    
    # Codes with alphabetic prefixes (e.g. V-codes, E-codes)
    if code_str.startswith(("V", "E")):
        return "Other"

    try:
        val = float(code_str)
        if (390 <= val <= 459) or val == 785:
            return "Circulatory"
        elif (460 <= val <= 519) or val == 786:
            return "Respiratory"
        elif (520 <= val <= 579) or val == 787:
            return "Digestive"
        elif (580 <= val <= 629) or val == 788:
            return "Genitourinary"
        elif 800 <= val <= 999:
            return "Injury"
        elif 710 <= val <= 739:
            return "Musculoskeletal"
        elif 140 <= val <= 239:
            return "Neoplasms"
        else:
            return "Other"
    except (ValueError, TypeError):
        return "Other"


class ClinicalDataCleaner(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that applies clinical cleaning rules:
    - Converts '?' to standard 'Missing' representations
    - Simplifies medical specialty into top specialties vs 'Other' / 'Missing'
    - Maps ICD-9 diagnosis codes into clinical disease chapters
    - Collapses administrative admission/discharge IDs into top clinical categories
    - Converts age brackets to continuous numeric midpoints
    """

    def __init__(self, top_specialties=None):
        self.top_specialties = top_specialties or TOP_MEDICAL_SPECIALTIES

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X = X.copy()

        # 1. Clean 'race'
        if "race" in X.columns:
            X["race"] = X["race"].replace({"?": "Missing", "": "Missing"}).fillna("Missing")

        # 2. Map 'age' bracket to continuous numeric representation
        if "age" in X.columns:
            X["age_numeric"] = X["age"].map(AGE_MIDPOINT_MAP).fillna(65)
            X = X.drop(columns=["age"])

        # 3. Clean and collapse 'medical_specialty'
        if "medical_specialty" in X.columns:
            def clean_specialty(spec):
                if pd.isna(spec) or spec in ["?", ""]:
                    return "Missing"
                if spec in self.top_specialties:
                    return spec
                return "Other"
            X["medical_specialty"] = X["medical_specialty"].apply(clean_specialty)

        # 4. Map ICD-9 diagnosis codes into 9 clinical categories
        for diag_col in ["diag_1", "diag_2", "diag_3"]:
            if diag_col in X.columns:
                X[f"{diag_col}_category"] = X[diag_col].apply(map_icd9_to_category)
                # Drop raw high-cardinality string diagnosis codes
                X = X.drop(columns=[diag_col])

        # 5. Group nominal admission / discharge IDs to prevent categorical explosion
        if "admission_type_id" in X.columns:
            # 1: Emergency, 2: Urgent, 3: Elective, Others: Other
            X["admission_type"] = X["admission_type_id"].apply(
                lambda x: "Emergency" if x == 1 else ("Urgent" if x == 2 else ("Elective" if x == 3 else "Other"))
            )
            X = X.drop(columns=["admission_type_id"])

        if "discharge_disposition_id" in X.columns:
            # 1: Discharged to Home, 3: SNF, 6: Home with Home Health, Others: Other
            X["discharge_disposition"] = X["discharge_disposition_id"].apply(
                lambda x: "Home" if x == 1 else ("SNF" if x == 3 else ("HomeHealth" if x == 6 else "Other"))
            )
            X = X.drop(columns=["discharge_disposition_id"])

        if "admission_source_id" in X.columns:
            # 7: Emergency Room, 1: Physician Referral, 2: Clinic Referral, Others: Other
            X["admission_source"] = X["admission_source_id"].apply(
                lambda x: "EmergencyRoom" if x == 7 else ("PhysicianReferral" if x == 1 else ("ClinicReferral" if x == 2 else "Other"))
            )
            X = X.drop(columns=["admission_source_id"])

        return X
