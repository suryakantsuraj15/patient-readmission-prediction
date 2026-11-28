"""
Master Pipeline Runner for Phase 1: Patient Readmission Prediction.
Executes the end-to-end workflow:
  1. Data Inspection & Profiling
  2. Clinical Cleaning & Deduplication (Preventing Data Leakage)
  3. Hybrid Feature Engineering (Clinical Domain + Statistical Interactions)
  4. Leakage-Free Stratified Train/Test Splitting
  5. Multi-Model Benchmark (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting)
  6. Comprehensive Metric Evaluation (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
  7. Model Selection & Full Pipeline Serialization (.joblib)
  8. Automated Verification & Sample Inference
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.train import train_and_evaluate_all_models
from src.predict import run_sample_predictions


def print_comparison_table(benchmark_results: dict):
    """Prints a clear ASCII comparison table of model evaluation results."""
    print("\n" + "=" * 95)
    print("PHASE 1 MODEL BENCHMARK COMPARISON TABLE")
    print("=" * 95)
    header = f"{'Model Name':<22} | {'Accuracy':<10} | {'ROC-AUC':<10} | {'Recall':<10} | {'Precision':<10} | {'F1-Score':<10}"
    print(header)
    print("-" * 95)

    for name, m in benchmark_results.items():
        roc_val = f"{m['roc_auc']:.4f}" if m['roc_auc'] is not None else "N/A"
        row = (
            f"{name:<22} | "
            f"{m['accuracy'] * 100:>6.2f}%    | "
            f"{roc_val:<10} | "
            f"{m['recall'] * 100:>6.2f}%    | "
            f"{m['precision'] * 100:>6.2f}%    | "
            f"{m['f1_score']:<10.4f}"
        )
        print(row)
    print("=" * 95)


def main():
    print("*" * 95)
    print("PATIENT READMISSION PREDICTION USING HYBRID FEATURE ENGINEERING")
    print("Phase 1: Exploratory Data Analysis, Hybrid Feature Engineering & Model Training")
    print("*" * 95)

    # 1. Train and evaluate models
    best_pipeline, benchmark_results, importance_df = train_and_evaluate_all_models()

    # 2. Display comparison table
    print_comparison_table(benchmark_results)

    # 3. Display Top 15 Engineered Features
    if not importance_df.empty:
        print("\n" + "=" * 95)
        print("TOP 15 MOST INFLUENTIAL PREDICTIVE FEATURES")
        print("=" * 95)
        top_features = importance_df.head(15)
        for rank, (_, row) in enumerate(top_features.iterrows(), start=1):
            feat_name = row['feature']
            val_col = 'importance' if 'importance' in row else 'coefficient'
            val = row[val_col]
            print(f"  {rank:2d}. {feat_name:<45} | Score: {val:.4f}")
        print("=" * 95)

    # 4. Verify inference pipeline
    print("\n[Verification] Testing loaded pipeline on real patient cases...")
    run_sample_predictions()

    print("\n" + "*" * 95)
    print("PHASE 1 EXECUTION SUCCESSFULLY COMPLETED!")
    print("All preprocessing, hybrid feature engineering, and model training artifacts have been saved.")
    print("Ready for review and Phase 2 application integration.")
    print("*" * 95)


if __name__ == "__main__":
    main()
