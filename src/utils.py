"""
utils.py
--------
General-purpose helper utilities for data loading, model persistence,
evaluation, and reproducibility.

This module has no dependency on any specific model or dataset — it can be
reused across projects with minimal modification.  All file I/O uses
``pathlib.Path`` so that paths are OS-agnostic.
"""

from __future__ import annotations

import os
import random
import warnings
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_validate
from sklearn.utils.validation import check_is_fitted


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------

def load_data(path: Union[str, Path], **read_csv_kwargs) -> pd.DataFrame:
    """Load a CSV file into a DataFrame with basic validation.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.
    **read_csv_kwargs
        Additional keyword arguments forwarded to ``pd.read_csv``
        (e.g. ``sep``, ``encoding``, ``usecols``).

    Returns
    -------
    pd.DataFrame
        Loaded data.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    ValueError
        If the resulting DataFrame is empty.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path exists but is not a file: {path}")

    df = pd.read_csv(path, **read_csv_kwargs)

    if df.empty:
        raise ValueError(f"Loaded DataFrame is empty: {path}")

    return df


def save_dataframe(
    df: pd.DataFrame,
    path: Union[str, Path],
    index: bool = False,
    **to_csv_kwargs,
) -> Path:
    """Persist a DataFrame to CSV, creating parent directories as needed.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    path : str or Path
        Destination file path.  Parent directories are created if absent.
    index : bool, default False
        Whether to write the row index.  Defaults to ``False`` because
        the integer RangeIndex carries no information in most cases.
    **to_csv_kwargs
        Additional keyword arguments forwarded to ``DataFrame.to_csv``.

    Returns
    -------
    Path
        Resolved path to the saved file.

    Raises
    ------
    TypeError
        If ``df`` is not a ``pd.DataFrame``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(df).__name__}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, **to_csv_kwargs)
    return path.resolve()


def load_dataframe(path: Union[str, Path], **read_csv_kwargs) -> pd.DataFrame:
    """Load a previously saved DataFrame from CSV.

    Thin wrapper around ``load_data`` provided for semantic clarity when
    the caller is loading a processed artefact rather than raw data.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.
    **read_csv_kwargs
        Forwarded to ``pd.read_csv``.

    Returns
    -------
    pd.DataFrame
    """
    return load_data(path, **read_csv_kwargs)


# ---------------------------------------------------------------------------
# Feature / target splitting
# ---------------------------------------------------------------------------

def split_features_target(
    df: pd.DataFrame,
    target: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into a feature matrix and a target Series.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset including the target column.
    target : str
        Name of the column to use as the regression target.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with the target column dropped.
    y : pd.Series
        Target column.

    Raises
    ------
    KeyError
        If ``target`` is not a column in ``df``.
    ValueError
        If dropping the target column leaves the feature matrix empty.
    """
    if target not in df.columns:
        raise KeyError(
            f"Target column '{target}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    y = df[target].copy()
    X = df.drop(columns=[target])

    if X.empty or X.shape[1] == 0:
        raise ValueError("Feature matrix is empty after dropping the target column.")

    return X, y


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_model(
    model: BaseEstimator,
    path: Union[str, Path],
    overwrite: bool = False,
) -> Path:
    """Serialise a fitted sklearn-compatible model to disk using joblib.

    joblib is preferred over pickle for sklearn objects because it handles
    large NumPy arrays (e.g. Random Forest node arrays) more efficiently
    through memory-mapped files.

    Parameters
    ----------
    model : sklearn-compatible estimator
        The fitted model to persist.
    path : str or Path
        Destination file path.  A ``.joblib`` extension is recommended.
        Parent directories are created if absent.
    overwrite : bool, default False
        If ``False``, raises ``FileExistsError`` when the destination file
        already exists, protecting against accidental overwrites.

    Returns
    -------
    Path
        Resolved path to the saved model file.

    Raises
    ------
    FileExistsError
        If the file exists and ``overwrite=False``.
    """
    # Verify the model has been fitted before persisting.
    try:
        check_is_fitted(model)
    except Exception as exc:
        warnings.warn(
            f"Model does not appear to be fitted: {exc}. Saving anyway.",
            UserWarning,
            stacklevel=2,
        )

    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Model file already exists: {path}. "
            "Pass overwrite=True to replace it."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path.resolve()


def load_model(path: Union[str, Path]) -> BaseEstimator:
    """Deserialise a joblib-persisted sklearn-compatible model from disk.

    Parameters
    ----------
    path : str or Path
        Path to the serialised model file.

    Returns
    -------
    sklearn-compatible estimator
        The deserialised model object.

    Raises
    ------
    FileNotFoundError
        If no file exists at the given path.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    return joblib.load(path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_regression(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    label: Optional[str] = None,
) -> dict[str, float]:
    """Compute RMSE, MAE, and R² for a set of regression predictions.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.
    y_pred : array-like
        Model predictions.
    label : str or None, default None
        Optional descriptor for the evaluation set (e.g. ``"Test"``,
        ``"Validation"``).  Included in the returned dict as ``"label"``
        if provided, for easy DataFrame construction downstream.

    Returns
    -------
    dict[str, float]
        Keys: ``"rmse"``, ``"mae"``, ``"r2"`` (and ``"label"`` if provided).

    Raises
    ------
    ValueError
        If ``y_true`` and ``y_pred`` have different lengths.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )

    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae  = float(np.mean(np.abs(residuals)))

    # R² computed manually to avoid importing sklearn metrics at module level.
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    metrics: dict[str, float] = {"rmse": rmse, "mae": mae, "r2": r2}
    if label is not None:
        metrics["label"] = label  # type: ignore[assignment]

    return metrics


def cross_validation_summary(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    scoring: tuple[str, ...] = ("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"),
    return_train_score: bool = False,
) -> pd.DataFrame:
    """Run cross-validation and return a tidy summary DataFrame.

    Wraps ``sklearn.model_selection.cross_validate`` and converts the
    negated sklearn scorer conventions (``neg_*``) back to positive values
    for readability.

    Parameters
    ----------
    model : sklearn-compatible estimator
        An unfitted estimator (or Pipeline).  The object is cloned
        internally by ``cross_validate`` — the original is not mutated.
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    cv : int, default 5
        Number of cross-validation folds.
    scoring : tuple of str, default ``("neg_root_mean_squared_error", ...)``
        Scorer names from ``sklearn.metrics.SCORERS``.
    return_train_score : bool, default False
        Whether to compute and include training-fold scores.

    Returns
    -------
    pd.DataFrame
        One row per fold, one column per metric.  Negated scorer values are
        converted to positive.  A ``"fold"`` column is prepended.

    Raises
    ------
    ValueError
        If ``cv`` is less than 2.
    """
    if cv < 2:
        raise ValueError(f"cv must be >= 2, got {cv}")

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=list(scoring),
        return_train_score=return_train_score,
        n_jobs=-1,
    )

    records: dict[str, list] = {"fold": list(range(1, cv + 1))}

    for key, values in cv_results.items():
        if not isinstance(values, np.ndarray):
            continue  # skip non-array entries (e.g. fit_time arrays are fine)
        # Convert negated sklearn scorer convention to positive values.
        col = key.replace("test_neg_", "test_").replace("train_neg_", "train_")
        records[col] = (np.abs(values) if "neg_" in key else values).tolist()

    summary = pd.DataFrame(records)

    # Append a mean row for quick inspection.
    mean_row = summary.drop(columns="fold").mean().to_dict()
    mean_row["fold"] = "mean"
    summary = pd.concat([summary, pd.DataFrame([mean_row])], ignore_index=True)

    return summary


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_model_metrics(
    metrics: dict[str, float],
    model_name: str = "",
    decimals: int = 4,
) -> None:
    """Pretty-print a metrics dictionary to stdout.

    Parameters
    ----------
    metrics : dict[str, float]
        Mapping of metric name to value, as returned by
        ``evaluate_regression`` or a similar function.
    model_name : str, default ""
        Optional model label for the header line.
    decimals : int, default 4
        Number of decimal places to display for each metric value.

    Returns
    -------
    None
    """
    header = f"  {model_name}  " if model_name else "  Metrics  "
    border = "=" * max(len(header), 30)

    print(border)
    print(header.center(len(border)))
    print(border)

    for key, value in metrics.items():
        if key == "label":
            continue
        # Right-align metric names; left-align values.
        try:
            print(f"  {key.upper():<8}  {value:.{decimals}f}")
        except (ValueError, TypeError):
            print(f"  {key.upper():<8}  {value}")

    print(border)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_random_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and the OS environment variable.

    Covers the three most common sources of non-determinism in sklearn
    pipelines.  Note: setting ``PYTHONHASHSEED`` only takes effect if the
    interpreter is restarted — it is set here for documentation purposes
    and for scripts that read it on startup.

    Parameters
    ----------
    seed : int, default 42
        Integer seed value.  Must be in the range [0, 2³²-1].

    Raises
    ------
    ValueError
        If ``seed`` is outside the valid range.
    """
    if not (0 <= seed <= 2**32 - 1):
        raise ValueError(f"seed must be in [0, 2**32-1], got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
