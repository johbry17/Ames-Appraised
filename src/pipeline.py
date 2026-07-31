"""
pipeline.py
-----------
Reusable preprocessing and model pipeline construction for regression tasks.

Design principles
~~~~~~~~~~~~~~~~~
- Column types are inferred from the DataFrame at call-time rather than
  hard-coded, so the same factory functions work on any tabular dataset.
- All transformations live inside a Pipeline / ColumnTransformer so that
  fit() information (imputer statistics, encoder categories, scaler
  parameters) is learned only on training data and safely applied to
  unseen data without leakage.
- Scaling is optional: tree-based models are invariant to feature scale,
  so StandardScaler is skipped by default for those estimators.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Feature identification
# ---------------------------------------------------------------------------

def get_numerical_features(X: pd.DataFrame) -> list[str]:
    """Return column names whose dtype is numeric.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (target column must already be excluded).

    Returns
    -------
    list[str]
        Sorted list of numerical column names.

    Notes
    -----
    Uses ``pandas.api.types.is_numeric_dtype`` via ``select_dtypes`` so
    that integer and float columns are both captured, while boolean columns
    (which are technically uint8 after encoding) are excluded unless
    explicitly cast to int.
    """
    return X.select_dtypes(include="number").columns.tolist()


def get_categorical_features(X: pd.DataFrame) -> list[str]:
    """Return column names whose dtype is object or Categorical.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (target column must already be excluded).

    Returns
    -------
    list[str]
        Sorted list of categorical column names.

    Notes
    -----
    Pandas ``object`` dtype covers both string columns and mixed-type
    columns. ``category`` dtype covers explicitly cast categoricals.
    Both are handled by ``OneHotEncoder``.
    """
    return X.select_dtypes(include=["object", "category"]).columns.tolist()


# ---------------------------------------------------------------------------
# Sub-pipelines
# ---------------------------------------------------------------------------

def build_numerical_pipeline(scale: bool = False) -> Pipeline:
    """Construct the preprocessing pipeline for numerical features.

    Steps
    -----
    1. **SimpleImputer(strategy="median")** — median is robust to the right-
       skewed distributions common in housing data (e.g. lot size, sale
       price).  Missing values here are typically random (sensor/recording
       gaps) rather than structural, so imputation is appropriate.
    2. **StandardScaler** *(optional)* — included when ``scale=True`` for
       models sensitive to feature magnitude (Linear Regression, Ridge,
       Lasso).  Omit for tree-based models (Random Forest, GBM) where scale
       has no effect on splits.

    Parameters
    ----------
    scale : bool, default False
        If ``True``, append a ``StandardScaler`` step after imputation.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    return Pipeline(steps=steps)


def build_categorical_pipeline() -> Pipeline:
    """Construct the preprocessing pipeline for categorical features.

    Steps
    -----
    1. **SimpleImputer(strategy="most_frequent")** — fills NaNs with the
       modal category.  For Ames Housing, many categorical NaNs are truly
       structural (e.g. ``PoolQC`` = "None" meaning no pool); those should
       ideally be replaced with a sentinel string *before* this pipeline
       runs, but most_frequent is a safe general fallback.
    2. **OneHotEncoder(handle_unknown="ignore", sparse_output=False)** —
       ``handle_unknown="ignore"`` silently zeros out any category seen only
       at inference time, preventing hard failures on unseen neighbourhood
       labels or new condition codes.  ``sparse_output=False`` returns a
       dense array for compatibility with downstream SHAP explainers.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# ColumnTransformer
# ---------------------------------------------------------------------------

def build_preprocessor(
    X: pd.DataFrame,
    scale_numerical: bool = False,
) -> ColumnTransformer:
    """Combine numerical and categorical sub-pipelines into a ColumnTransformer.

    The ColumnTransformer routes each column to the correct sub-pipeline
    based on its inferred dtype, then horizontally concatenates the
    transformed outputs into a single 2-D array.

    ``remainder="drop"`` discards any columns that are neither numeric nor
    object/category (e.g. datetime columns) rather than passing them through
    untransformed, which could silently corrupt downstream models.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix used to identify column types.  The DataFrame should
        reflect the same schema that will be seen during training and
        inference (i.e. target column excluded, same dtypes).
    scale_numerical : bool, default False
        Forwarded to ``build_numerical_pipeline``.

    Returns
    -------
    sklearn.compose.ColumnTransformer
    """
    numerical_cols = get_numerical_features(X)
    categorical_cols = get_categorical_features(X)

    transformers = []

    if numerical_cols:
        transformers.append(
            (
                "numerical",
                build_numerical_pipeline(scale=scale_numerical),
                numerical_cols,
            )
        )

    if categorical_cols:
        transformers.append(
            (
                "categorical",
                build_categorical_pipeline(),
                categorical_cols,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",          # discard datetime / unsupported dtypes
        verbose_feature_names_out=False,  # cleaner feature names for SHAP
    )


# ---------------------------------------------------------------------------
# Full pipeline factory
# ---------------------------------------------------------------------------

def create_pipeline(
    model: BaseEstimator,
    X: pd.DataFrame,
    scale_numerical: Optional[bool] = None,
) -> Pipeline:
    """Build a full preprocessing + estimator pipeline ready for fit/predict.

    Wraps a ColumnTransformer (built from ``X``'s schema) and the supplied
    estimator into a single ``sklearn.pipeline.Pipeline``.  Fitting the
    returned pipeline on training data guarantees that all transformation
    statistics are computed exclusively from training examples.

    Parameters
    ----------
    model : sklearn-compatible estimator
        Any object implementing ``fit`` and ``predict`` (regressors,
        classifiers, or meta-estimators such as ``GridSearchCV``).
    X : pd.DataFrame
        Feature matrix whose column names and dtypes define the
        preprocessing schema.  Only the schema is used here; data is not
        consumed until ``.fit()`` is called.
    scale_numerical : bool or None, default None
        Whether to apply ``StandardScaler`` to numerical features.
        - ``None`` (default): auto-detected — scaling is enabled when the
          estimator's class name contains "Regression", "Ridge", "Lasso",
          "SVR", or "Linear", and disabled otherwise.
        - ``True`` / ``False``: override auto-detection explicitly.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A two-step pipeline: ``"preprocessor"`` → ``"model"``.

    Examples
    --------
    >>> from sklearn.linear_model import Ridge
    >>> pipe = create_pipeline(Ridge(alpha=1.0), X_train)
    >>> pipe.fit(X_train, y_train)
    >>> predictions = pipe.predict(X_test)
    """
    if scale_numerical is None:
        # Linear models require scaling; tree models do not.
        linear_keywords = ("regression", "ridge", "lasso", "svr", "linear")
        model_name = type(model).__name__.lower()
        scale_numerical = any(kw in model_name for kw in linear_keywords)

    preprocessor = build_preprocessor(X, scale_numerical=scale_numerical)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
