"""
Data Ingestion and Initial Cleaning Module.
Handles raw CSV loading, comprehensive dataset inspection, clinical filtering,
patient-level deduplication, and target variable encoding.
"""
from pathlib import Path
from typing import Tuple, Dict, Any
import pandas as pd
import numpy as np

from src.config import (
    DATA_PATH,
    TARGET_COLUMN,
    TARGET_MODE,
    EXCLUDED_DISCHARGE_IDS,
    COLUMNS_TO_DROP
)


def load_raw_data(filepath: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load raw CSV data from disk, preserving 'None' strings for clinical tests.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at expected path: {filepath}")
    
    # keep_default_na=False ensures string 'None' in max_glu_serum/A1Cresult is not coerced to NaN
    df = pd.read_csv(filepath, keep_default_na=False)
    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Performs an exhaustive inspection of the raw dataset:
    - Total rows and columns
    - Data types
    - Question mark ('?') and null frequencies
    - Exact duplicate rows and unique patient counts
    - Target column distribution
    """
    inspection_report = {
        "num_rows": int(df.shape[0]),
        "num_cols": int(df.shape[1]),
        "exact_duplicates": int(df.duplicated().sum()),
        "unique_patients": int(df["patient_nbr"].nunique()) if "patient_nbr" in df.columns else None,
        "unique_encounters": int(df["encounter_id"].nunique()) if "encounter_id" in df.columns else None,
    }

    # Analyze column missingness ('?' vs standard nulls)
    col_summary = {}
    for col in df.columns:
        q_count = int((df[col] == "?").sum()) if df[col].dtype == object else 0
        null_count = int(df[col].isna().sum())
        col_summary[col] = {
            "dtype": str(df[col].dtype),
            "missing_question_marks": q_count,
            "missing_nulls": null_count,
            "missing_pct": round(((q_count + null_count) / len(df)) * 100, 2),
            "num_unique": int(df[col].nunique())
        }
    inspection_report["column_summary"] = col_summary

    if TARGET_COLUMN in df.columns:
        target_counts = df[TARGET_COLUMN].value_counts(dropna=False).to_dict()
        target_pct = (df[TARGET_COLUMN].value_counts(normalize=True, dropna=False) * 100).round(2).to_dict()
        inspection_report["target_distribution"] = {
            "counts": target_counts,
            "percentages": target_pct
        }

    return inspection_report


def print_inspection_summary(report: Dict[str, Any]) -> None:
    """Prints a structured summary of the inspection report to stdout."""
    print("=" * 80)
    print("DATASET INSPECTION REPORT")
    print("=" * 80)
    print(f"Total Rows: {report['num_rows']:,}")
    print(f"Total Columns: {report['num_cols']}")
    print(f"Exact Duplicate Rows: {report['exact_duplicates']}")
    if report['unique_patients'] is not None:
        print(f"Unique Patients: {report['unique_patients']:,} (from {report['unique_encounters']:,} encounters)")
    
    print("\n--- Target Variable ('readmitted') Distribution ---")
    if "target_distribution" in report:
        for cls, count in report["target_distribution"]["counts"].items():
            pct = report["target_distribution"]["percentages"].get(cls, 0.0)
            print(f"  Class '{cls:4s}': {count:6,d} rows ({pct:5.2f}%)")

    print("\n--- High Missingness Columns ('> 5%') ---")
    for col, meta in report["column_summary"].items():
        if meta["missing_pct"] > 5.0:
            print(f"  {col:25s} | Missing: {meta['missing_pct']:5.2f}% (dtype: {meta['dtype']})")
    print("=" * 80)


def clean_and_prepare_data(
    df: pd.DataFrame, 
    target_mode: str = TARGET_MODE
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Cleans the raw dataset adhering strictly to clinical validity and leakage prevention:
    1. Retains only the first encounter per patient to prevent multi-encounter patient leakage.
    2. Excludes expired or hospice patients (disposition IDs: 11, 13, 14, 19, 20, 21).
    3. Removes invalid gender entries ('Unknown/Invalid').
    4. Drops uninformative/high-missingness columns ('encounter_id', 'patient_nbr', 'weight', 'payer_code', 'examide', 'citoglipton').
    5. Formulates the binary target variable according to target_mode.

    Returns:
        X (pd.DataFrame): Cleaned feature matrix.
        y (pd.Series): Binary target vector (1 = Readmitted, 0 = Not Readmitted).
    """
    df = df.copy()

    # Step 1: Patient-level deduplication (First encounter per patient)
    # Rationale: Multiple encounters per patient induce autocorrelation and cause leakage between train and test splits.
    if "patient_nbr" in df.columns:
        df = df.drop_duplicates(subset=["patient_nbr"], keep="first")

    # Step 2: Clinical exclusion criteria
    # Patients who passed away or entered hospice cannot be readmitted by definition.
    if "discharge_disposition_id" in df.columns:
        df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)]

    # Step 3: Remove invalid demographic records
    if "gender" in df.columns:
        df = df[df["gender"] != "Unknown/Invalid"]

    # Step 4: Formulate the target variable
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    if target_mode == "30_day":
        # Positive class: Readmitted within 30 days (<30)
        # Negative class: Readmitted after 30 days (>30) or No readmission (NO)
        y = (df[TARGET_COLUMN] == "<30").astype(int)
    elif target_mode == "all":
        # Positive class: Any readmission (<30 or >30)
        # Negative class: No readmission (NO)
        y = (df[TARGET_COLUMN] != "NO").astype(int)
    else:
        raise ValueError(f"Unknown target_mode '{target_mode}'. Choose '30_day' or 'all'.")

    y.name = "target"

    # Step 5: Drop non-predictive identifiers, zero-variance columns, and high-missingness columns
    cols_to_remove = [c for c in COLUMNS_TO_DROP if c in df.columns]
    cols_to_remove.append(TARGET_COLUMN)
    X = df.drop(columns=cols_to_remove).reset_index(drop=True)
    y = y.reset_index(drop=True)

    return X, y
