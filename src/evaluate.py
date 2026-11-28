"""
Model Evaluation and Metrics Module.
Calculates Accuracy, Precision, Recall, F1-Score, ROC-AUC, Specificity,
and Confusion Matrix for clinical readmission classification.
"""
from typing import Dict, Any, Union, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_classifier(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list],
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Computes a comprehensive suite of classification metrics.

    Parameters:
        y_true: Ground truth binary labels (0 or 1)
        y_pred: Predicted binary labels (0 or 1)
        y_prob: Predicted probability for positive class (Class 1)

    Returns:
        dict: Evaluation metrics dictionary
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    prec_pos = float(precision_score(y_true, y_pred, zero_division=0))
    rec_pos = float(recall_score(y_true, y_pred, zero_division=0))
    f1_pos = float(f1_score(y_true, y_pred, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc = None
    if y_prob is not None:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except Exception as e:
            print(f"Warning: ROC-AUC calculation failed: {e}")
            roc_auc = None

    report = {
        "accuracy": round(acc, 4),
        "precision": round(prec_pos, 4),
        "recall": round(rec_pos, 4),
        "f1_score": round(f1_pos, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "specificity": round(specificity, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": cm.tolist()
        }
    }
    return report


def print_evaluation_report(model_name: str, metrics: Dict[str, Any]) -> None:
    """Prints a clean, formatted evaluation scorecard for a model."""
    cm = metrics["confusion_matrix"]
    roc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"

    print(f"\n{'=' * 65}")
    print(f"EVALUATION SCORECARD: {model_name.upper()}")
    print(f"{'=' * 65}")
    print(f"  Accuracy       : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"  ROC-AUC Score  : {roc_str}")
    print(f"  Recall (Sens.) : {metrics['recall']:.4f} ({metrics['recall'] * 100:.2f}%)")
    print(f"  Precision      : {metrics['precision']:.4f} ({metrics['precision'] * 100:.2f}%)")
    print(f"  F1-Score (Pos) : {metrics['f1_score']:.4f}")
    print(f"  F1-Macro       : {metrics['f1_macro']:.4f}")
    print(f"  Specificity    : {metrics['specificity']:.4f}")
    print("\n  Confusion Matrix:")
    print(f"    TN: {cm['tn']:5d}  |  FP: {cm['fp']:5d}")
    print(f"    FN: {cm['fn']:5d}  |  TP: {cm['tp']:5d}")
    print(f"{'=' * 65}\n")
