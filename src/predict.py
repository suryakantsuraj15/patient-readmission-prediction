"""
Inference and Prediction Module.
Demonstrates how the saved, serialized end-to-end pipeline is loaded
and used for patient readmission risk scoring and clinical decision support.
"""
from pathlib import Path
from typing import Dict, Any, Union
import joblib
import pandas as pd
import numpy as np

from src.config import BEST_MODEL_PATH, DATA_PATH
from src.data_loader import load_raw_data, clean_and_prepare_data


def load_prediction_pipeline(model_path: Path = BEST_MODEL_PATH):
    """Loads the serialized end-to-end pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model pipeline not found at: {model_path}. Please run training first."
        )
    return joblib.load(model_path)


def predict_patient_readmission(
    patient_data: Union[Dict[str, Any], pd.DataFrame],
    pipeline=None
) -> pd.DataFrame:
    """
    Predicts 30-day hospital readmission risk for one or multiple patient encounters.

    Parameters:
        patient_data: A single patient dictionary or DataFrame containing raw clinical features.
        pipeline: Pre-loaded pipeline instance (optional; loaded from disk if None).

    Returns:
        pd.DataFrame containing predicted probabilities, class labels, risk tiers, and clinical guidance.
    """
    if pipeline is None:
        pipeline = load_prediction_pipeline()

    if isinstance(patient_data, dict):
        df = pd.DataFrame([patient_data])
    elif isinstance(patient_data, pd.DataFrame):
        df = patient_data.copy()
    else:
        raise TypeError("patient_data must be a dictionary or a pandas DataFrame.")

    # Generate probabilities and predictions
    # Note: Pipeline automatically handles data cleaning, ICD-9 mapping, hybrid feature engineering,
    # imputation, scaling, and one-hot encoding internally!
    probabilities = pipeline.predict_proba(df)[:, 1]
    predictions = pipeline.predict(df)

    results = []
    for idx, (prob, pred) in enumerate(zip(probabilities, predictions)):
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

        results.append({
            "patient_index": idx,
            "readmission_probability": round(float(prob), 4),
            "readmission_risk_percent": f"{prob * 100:.1f}%",
            "predicted_class": int(pred),
            "risk_tier": risk_tier,
            "clinical_recommendation": guidance
        })

    return pd.DataFrame(results)


def run_sample_predictions():
    """Runs demonstration predictions using real patient records from the dataset."""
    print("=" * 80)
    print("DEMO: INFERENCE WITH SAVED BEST MODEL PIPELINE")
    print("=" * 80)

    print("\nLoading saved pipeline...")
    pipeline = load_prediction_pipeline()
    print("Pipeline successfully loaded!")

    print("\nLoading test samples from real dataset...")
    raw_df = load_raw_data(DATA_PATH)
    X, y = clean_and_prepare_data(raw_df)

    # Select 3 sample cases: one actual readmission and two non-readmissions
    pos_idx = y[y == 1].index[:2].tolist()
    neg_idx = y[y == 0].index[:2].tolist()
    sample_indices = pos_idx + neg_idx

    sample_X = X.iloc[sample_indices]
    actual_labels = y.iloc[sample_indices].tolist()

    print(f"Running inference on {len(sample_X)} real patient cases...")
    predictions_df = predict_patient_readmission(sample_X, pipeline)
    predictions_df["actual_label"] = actual_labels
    predictions_df["actual_status"] = [
        "Readmitted <30 Days" if a == 1 else "Not Readmitted <30 Days" for a in actual_labels
    ]

    for _, row in predictions_df.iterrows():
        print("-" * 80)
        print(f"Patient Case #{row['patient_index'] + 1}:")
        print(f"  Actual Outcome     : {row['actual_status']} (Label: {row['actual_label']})")
        print(f"  Predicted Risk     : {row['readmission_risk_percent']} (Probability: {row['readmission_probability']:.4f})")
        print(f"  Predicted Class    : {row['predicted_class']}")
        print(f"  Risk Tier          : {row['risk_tier']}")
        print(f"  Clinical Action    : {row['clinical_recommendation']}")
    print("=" * 80)


if __name__ == "__main__":
    run_sample_predictions()
