"""
Model Training and Comparison Orchestration Module.
Implements leakage-free stratified training, multi-model benchmarking,
model selection, feature importance extraction, and pipeline persistence.
"""
from typing import Dict, Any, Tuple
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from src.config import (
    DATA_PATH,
    MODELS_DIR,
    BEST_MODEL_PATH,
    RESULTS_PATH,
    FEATURE_IMPORTANCE_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    TARGET_MODE
)
from src.data_loader import load_raw_data, inspect_dataset, print_inspection_summary, clean_and_prepare_data
from src.pipeline import build_full_pipeline, get_pipeline_feature_names
from src.evaluate import evaluate_classifier, print_evaluation_report


def get_candidate_models() -> Dict[str, Any]:
    """
    Returns the dictionary of candidate classifiers configured for imbalanced clinical data.
    All models utilize class weighting to handle target class imbalance appropriately.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            solver="lbfgs",
            random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=20,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }
    return models


def train_and_evaluate_all_models() -> Tuple[Any, Dict[str, Any], pd.DataFrame]:
    """
    Main training workflow:
    1. Loads and inspects raw dataset.
    2. Cleans data and splits into train/test sets with stratification.
    3. Trains and benchmarks each candidate model inside an end-to-end Pipeline.
    4. Ranks models based on clinical utility (ROC-AUC and F1-score).
    5. Saves the winning pipeline and model comparison artifacts to disk.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[Step 1/6] Loading raw clinical data...")
    raw_df = load_raw_data(DATA_PATH)
    inspection_report = inspect_dataset(raw_df)
    print_inspection_summary(inspection_report)

    print("\n[Step 2/6] Cleaning dataset and preventing data leakage...")
    X, y = clean_and_prepare_data(raw_df, target_mode=TARGET_MODE)
    print(f"Cleaned dataset shape: {X.shape[0]:,d} patient records, {X.shape[1]} input features.")
    print(f"Target distribution (Target Mode: '{TARGET_MODE}'):")
    print(f"  Class 0 (No/Late Readmission): {(y == 0).sum():,d} ({(y == 0).mean() * 100:.2f}%)")
    print(f"  Class 1 (Early 30-Day Readmission): {(y == 1).sum():,d} ({(y == 1).mean() * 100:.2f}%)")

    print("\n[Step 3/6] Performing stratified Train-Test split (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )
    print(f"Training set: {X_train.shape[0]:,d} samples | Test set: {X_test.shape[0]:,d} samples")

    candidate_models = get_candidate_models()
    benchmark_results = {}
    fitted_pipelines = {}

    print("\n[Step 4/6] Training and benchmarking candidate classifiers...")
    for name, clf in candidate_models.items():
        print(f"\n--- Training {name} ---")
        pipeline = build_full_pipeline(clf)

        # Fit exclusively on training data to prevent any data leakage
        pipeline.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = pipeline.predict(X_test)
        y_prob = None
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = evaluate_classifier(y_test, y_pred, y_prob)
        print_evaluation_report(name, metrics)

        benchmark_results[name] = metrics
        fitted_pipelines[name] = pipeline

    # Select best model: highest ROC-AUC on the test set
    print("\n[Step 5/6] Selecting the most suitable model...")
    best_model_name = max(
        benchmark_results.keys(),
        key=lambda k: (benchmark_results[k]["roc_auc"] or 0.0, benchmark_results[k]["f1_score"])
    )
    best_pipeline = fitted_pipelines[best_model_name]
    best_metrics = benchmark_results[best_model_name]

    print(f"--> SELECTED WINNER: {best_model_name}")
    print(f"    Reason: Highest ROC-AUC ({best_metrics['roc_auc']:.4f}) and balanced clinical recall ({best_metrics['recall'] * 100:.2f}%)")

    # Extract feature importance if available
    importance_df = pd.DataFrame()
    feature_names = get_pipeline_feature_names(best_pipeline)
    clf_step = best_pipeline.named_steps.get("classifier")

    if feature_names and hasattr(clf_step, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": clf_step.feature_importances_
        }).sort_values("importance", ascending=False)
        importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
        print(f"Saved feature importances to {FEATURE_IMPORTANCE_PATH}")
    elif feature_names and hasattr(clf_step, "coef_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "coefficient": clf_step.coef_[0],
            "abs_coef": np.abs(clf_step.coef_[0])
        }).sort_values("abs_coef", ascending=False)
        importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
        print(f"Saved feature coefficients to {FEATURE_IMPORTANCE_PATH}")

    # Also extract Random Forest feature importances as a reference if available
    if "Random Forest" in fitted_pipelines:
        rf_pipe = fitted_pipelines["Random Forest"]
        rf_names = get_pipeline_feature_names(rf_pipe)
        rf_clf = rf_pipe.named_steps["classifier"]
        if rf_names and hasattr(rf_clf, "feature_importances_"):
            rf_imp = pd.DataFrame({
                "feature": rf_names,
                "importance": rf_clf.feature_importances_
            }).sort_values("importance", ascending=False)
            rf_imp.to_csv(MODELS_DIR / "random_forest_feature_importance.csv", index=False)

    # Save artifacts
    print("\n[Step 6/6] Persisting pipeline and comparison artifacts...")
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    print(f"Saved complete end-to-end pipeline to: {BEST_MODEL_PATH}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(benchmark_results, f, indent=4)
    print(f"Saved model comparison results to: {RESULTS_PATH}")

    return best_pipeline, benchmark_results, importance_df


if __name__ == "__main__":
    train_and_evaluate_all_models()
