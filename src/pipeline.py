"""
Scikit-Learn Pipeline Assembly Module.
Encapsulates data cleaning, hybrid feature engineering, column transformation,
and classifier into a single, unified, serialized Pipeline.
"""
from typing import Optional, List
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator

from src.preprocessor import ClinicalDataCleaner
from src.feature_engineering import HybridFeatureEngineer


def build_column_transformer() -> ColumnTransformer:
    """
    Constructs the ColumnTransformer for encoding and scaling:
    - Numeric features: Median imputation + StandardScaler
    - Categorical features: Constant 'Missing' imputation + OneHotEncoder
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_exclude=np.number))
        ],
        remainder="drop"
    )

    return column_transformer


def build_preprocessing_pipeline() -> Pipeline:
    """
    Constructs the full preprocessing pipeline prior to the estimator.
    Includes ClinicalDataCleaner, HybridFeatureEngineer, and ColumnTransformer.
    """
    return Pipeline(steps=[
        ("cleaner", ClinicalDataCleaner()),
        ("hybrid_fe", HybridFeatureEngineer()),
        ("column_transformer", build_column_transformer())
    ])


def build_full_pipeline(classifier: BaseEstimator) -> Pipeline:
    """
    Constructs the complete end-to-end pipeline:
    Cleaner -> Hybrid Feature Engineering -> ColumnTransformer -> Classifier.
    """
    return Pipeline(steps=[
        ("cleaner", ClinicalDataCleaner()),
        ("hybrid_fe", HybridFeatureEngineer()),
        ("column_transformer", build_column_transformer()),
        ("classifier", classifier)
    ])


def get_pipeline_feature_names(fitted_pipeline: Pipeline) -> List[str]:
    """
    Extracts the output feature names from a fitted pipeline's ColumnTransformer.
    Useful for feature importance, coefficients, and model explainability.
    """
    try:
        ct = fitted_pipeline.named_steps["column_transformer"]
        return list(ct.get_feature_names_out())
    except Exception as e:
        print(f"Warning: Could not extract feature names: {e}")
        return []
