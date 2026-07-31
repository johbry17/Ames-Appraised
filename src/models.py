"""
models.py
---------
Catalogue of initialised regression estimators for the Ames Housing project.

Each factory function returns a freshly constructed, unfitted estimator with
sensible default hyperparameters.  Defaults are chosen to be reasonable
out-of-the-box starting points; they are intentionally not tuned — that
responsibility belongs to the hyperparameter search in the modelling notebook.

Usage
-----
from src.models import get_all_models

models = get_all_models()
for name, estimator in models.items():
    ...
"""

from __future__ import annotations

import importlib
from typing import Optional

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge


# ---------------------------------------------------------------------------
# Linear models
# ---------------------------------------------------------------------------

def get_linear_regression() -> LinearRegression:
    """Return an ordinary least-squares LinearRegression estimator.

    Serves as the interpretable baseline.  No regularisation — best used
    after feature selection or when multicollinearity has been addressed.

    Returns
    -------
    sklearn.linear_model.LinearRegression
    """
    return LinearRegression()


def get_ridge(alpha: float = 1.0) -> Ridge:
    """Return a Ridge (L2-regularised) regression estimator.

    Ridge shrinks all coefficients toward zero without eliminating any,
    which makes it well-suited to the Ames dataset where many correlated
    area/quality features should all contribute rather than be zeroed out.

    Parameters
    ----------
    alpha : float, default 1.0
        Regularisation strength.  Larger values increase shrinkage.

    Returns
    -------
    sklearn.linear_model.Ridge
    """
    return Ridge(alpha=alpha)


def get_lasso(alpha: float = 0.001) -> Lasso:
    """Return a Lasso (L1-regularised) regression estimator.

    Lasso drives some coefficients exactly to zero, performing implicit
    feature selection — useful given the 80+ features in the Ames dataset.
    A small default alpha is used because OHE-expanded feature matrices
    typically have many near-zero-coefficient dummies.

    Parameters
    ----------
    alpha : float, default 0.001
        Regularisation strength.  Values that are too large will under-fit.

    Returns
    -------
    sklearn.linear_model.Lasso
    """
    return Lasso(alpha=alpha, max_iter=10_000)


def get_elastic_net(alpha: float = 0.001, l1_ratio: float = 0.5) -> ElasticNet:
    """Return an ElasticNet (L1 + L2) regression estimator.

    Combines Lasso's sparsity with Ridge's grouping effect.  Particularly
    useful when correlated feature groups should share their coefficients
    rather than arbitrarily selecting one (as pure Lasso can do).

    Parameters
    ----------
    alpha : float, default 0.001
        Overall regularisation strength.
    l1_ratio : float, default 0.5
        Mix ratio between L1 and L2 penalty.  0 = Ridge, 1 = Lasso.

    Returns
    -------
    sklearn.linear_model.ElasticNet
    """
    return ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10_000)


# ---------------------------------------------------------------------------
# Ensemble tree models
# ---------------------------------------------------------------------------

def get_random_forest(
    n_estimators: int = 300,
    max_features: float = 0.33,
    random_state: int = 42,
) -> RandomForestRegressor:
    """Return a RandomForestRegressor estimator.

    Bagging of deep decision trees.  Robust to outliers and captures
    non-linear interactions (e.g. the combined effect of size and quality).
    ``max_features=0.33`` follows the common regression heuristic of
    sampling one-third of features per split to decorrelate trees.

    Parameters
    ----------
    n_estimators : int, default 300
        Number of trees.  300 is sufficient for stable OOB error estimates
        on a dataset of ~2,900 rows.
    max_features : float, default 0.33
        Fraction of features to consider at each split.
    random_state : int, default 42
        Seed for reproducibility.

    Returns
    -------
    sklearn.ensemble.RandomForestRegressor
    """
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        n_jobs=-1,
        random_state=random_state,
    )


def get_extra_trees(
    n_estimators: int = 300,
    max_features: float = 0.33,
    random_state: int = 42,
) -> ExtraTreesRegressor:
    """Return an ExtraTreesRegressor estimator.

    Like Random Forest but splits are chosen randomly rather than
    optimally at each node, trading a small bias increase for a larger
    variance reduction and faster training.  Often competitive with
    Random Forest on tabular datasets.

    Parameters
    ----------
    n_estimators : int, default 300
        Number of trees.
    max_features : float, default 0.33
        Fraction of features to consider at each split.
    random_state : int, default 42
        Seed for reproducibility.

    Returns
    -------
    sklearn.ensemble.ExtraTreesRegressor
    """
    return ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        n_jobs=-1,
        random_state=random_state,
    )


def get_hist_gradient_boosting(
    max_iter: int = 500,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    random_state: int = 42,
) -> HistGradientBoostingRegressor:
    """Return a HistGradientBoostingRegressor estimator.

    Sklearn's native histogram-based gradient boosting implementation.
    Handles missing values natively (no imputation step required, though
    the shared preprocessor still applies it for consistency), supports
    early stopping, and trains efficiently on datasets of this size.

    Parameters
    ----------
    max_iter : int, default 500
        Maximum number of boosting iterations (trees).
    learning_rate : float, default 0.05
        Step size shrinkage to prevent over-fitting.  Lower values require
        more iterations but typically generalise better.
    max_leaf_nodes : int, default 31
        Maximum leaves per tree (controls tree depth/complexity).
    random_state : int, default 42
        Seed for reproducibility.

    Returns
    -------
    sklearn.ensemble.HistGradientBoostingRegressor
    """
    return HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        early_stopping=True,        # halt when validation loss stops improving
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=random_state,
    )


# ---------------------------------------------------------------------------
# Optional: XGBoost
# ---------------------------------------------------------------------------

def get_xgboost(
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42,
) -> BaseEstimator:
    """Return an XGBRegressor estimator if xgboost is installed.

    XGBoost is the industry-standard gradient boosting library and
    frequently achieves top performance on tabular regression tasks.
    ``max_depth=4`` and column/row subsampling are conservative defaults
    that reduce over-fitting on a ~2,900-row dataset.

    Parameters
    ----------
    n_estimators : int, default 500
        Number of boosting rounds.
    learning_rate : float, default 0.05
        Step size shrinkage.
    max_depth : int, default 4
        Maximum depth of each tree.
    subsample : float, default 0.8
        Fraction of training rows sampled per tree.
    colsample_bytree : float, default 0.8
        Fraction of features sampled per tree.
    random_state : int, default 42
        Seed for reproducibility.

    Returns
    -------
    xgboost.XGBRegressor

    Raises
    ------
    ImportError
        If the ``xgboost`` package is not installed.
    """
    xgb = importlib.import_module("xgboost")
    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        n_jobs=-1,
        random_state=random_state,
        verbosity=0,                # suppress XGBoost training logs
    )


# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

def get_all_models(include_xgboost: Optional[bool] = None) -> dict[str, BaseEstimator]:
    """Return a dictionary mapping model names to initialised estimators.

    Models are ordered from simplest to most complex, which reflects a
    sensible evaluation sequence: establish linear baselines first, then
    move to ensembles.

    Parameters
    ----------
    include_xgboost : bool or None, default None
        - ``None``: include XGBoost only if the package is importable.
        - ``True``: include XGBoost; raises ``ImportError`` if not installed.
        - ``False``: always exclude XGBoost.

    Returns
    -------
    dict[str, BaseEstimator]
        Keys are human-readable display names; values are unfitted
        estimator instances.

    Examples
    --------
    >>> models = get_all_models()
    >>> list(models.keys())
    ['Linear Regression', 'Ridge', 'Lasso', 'Elastic Net',
     'Random Forest', 'Extra Trees', 'HistGradientBoosting', 'XGBoost']
    """
    models: dict[str, BaseEstimator] = {
        "Linear Regression": get_linear_regression(),
        "Ridge":             get_ridge(),
        "Lasso":             get_lasso(),
        "Elastic Net":       get_elastic_net(),
        "Random Forest":     get_random_forest(),
        "Extra Trees":       get_extra_trees(),
        "HistGradientBoosting": get_hist_gradient_boosting(),
    }

    # Determine whether to attempt XGBoost inclusion.
    _xgboost_available = importlib.util.find_spec("xgboost") is not None

    if include_xgboost is True:
        models["XGBoost"] = get_xgboost()          # raises if not installed
    elif include_xgboost is None and _xgboost_available:
        models["XGBoost"] = get_xgboost()
    # include_xgboost=False → silently omit

    return models
