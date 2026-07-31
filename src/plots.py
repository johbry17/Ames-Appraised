"""
plots.py
--------
Publication-quality plotting utilities for regression model evaluation.

Design principles
~~~~~~~~~~~~~~~~~
- Every public function accepts an optional ``ax`` parameter.  When ``ax``
  is provided the figure it belongs to is re-used; when it is ``None`` a
  new ``Figure`` is created with the requested ``figsize``.
- Every public function returns ``(fig, ax)`` so callers can chain
  customisations (titles, tick labels, ``fig.savefig``, etc.).
- A small set of private helpers eliminates repeated boilerplate for axis
  creation, labelling, and styling.
- The module-level ``_STYLE`` context manager applies a consistent visual
  theme without permanently mutating global rcParams.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator
from sklearn.model_selection import learning_curve

# ---------------------------------------------------------------------------
# Colour palette  (accessible, print-safe)
# ---------------------------------------------------------------------------

_PALETTE = {
    "primary":   "#2563EB",   # blue
    "secondary": "#16A34A",   # green
    "accent":    "#DC2626",   # red
    "neutral":   "#6B7280",   # grey
    "highlight": "#F59E0B",   # amber
}

_CMAP_DIV  = "RdBu_r"   # diverging – correlations, residuals
_CMAP_SEQ  = "Blues"    # sequential – missing values, importances


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

@contextmanager
def _style():
    """Context manager that temporarily applies a clean plotting style."""
    with plt.style.context("seaborn-v0_8-whitegrid"):
        matplotlib.rcParams.update(
            {
                "font.family":       "sans-serif",
                "axes.spines.top":   False,
                "axes.spines.right": False,
                "axes.labelsize":    12,
                "axes.titlesize":    13,
                "axes.titleweight":  "bold",
                "xtick.labelsize":   10,
                "ytick.labelsize":   10,
                "legend.fontsize":   10,
                "figure.dpi":        120,
            }
        )
        yield


def _resolve_ax(
    ax: Optional[Axes],
    figsize: tuple[float, float],
) -> tuple[Figure, Axes]:
    """Return *(fig, ax)*, creating a new Figure if ``ax`` is ``None``.

    Parameters
    ----------
    ax : Axes or None
        Caller-supplied axes, or ``None`` to create a new one.
    figsize : (width, height)
        Size of the new figure when ``ax`` is ``None``.

    Returns
    -------
    (Figure, Axes)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    return fig, ax


def _label_ax(
    ax: Axes,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> None:
    """Apply title and axis labels in a single call."""
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _tight(fig: Figure) -> None:
    """Call ``tight_layout`` safely, suppressing common UserWarning."""
    try:
        fig.tight_layout()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------

def plot_missing_values(
    df: pd.DataFrame,
    threshold: float = 0.0,
    max_cols: int = 40,
    figsize: tuple[float, float] = (10, 7),
    ax: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Horizontal bar chart of missing-value rates for each column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset (before any imputation).
    threshold : float, default 0.0
        Only plot columns whose missing rate exceeds this value (0–1).
    max_cols : int, default 40
        Maximum number of columns to display (sorted descending).
    figsize : (width, height), default (10, 7)
        Figure size when no ``ax`` is supplied.
    ax : Axes or None, default None
        Pre-existing axes to draw into.

    Returns
    -------
    (Figure, Axes)
    """
    missing = (
        df.isnull()
        .mean()
        .rename("missing_rate")
        .pipe(lambda s: s[s > threshold])
        .sort_values(ascending=True)
        .tail(max_cols)
    )

    if missing.empty:
        raise ValueError("No missing values found above the given threshold.")

    with _style():
        fig, ax = _resolve_ax(ax, figsize)
        bars = ax.barh(
            missing.index,
            missing.values * 100,
            color=_PALETTE["primary"],
            alpha=0.85,
            edgecolor="none",
        )
        # Annotate bars with percentage labels.
        for bar, val in zip(bars, missing.values):
            ax.text(
                bar.get_width() + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{val*100:.1f}%",
                va="center",
                fontsize=9,
            )
        ax.set_xlim(0, min(missing.max() * 120, 105))
        _label_ax(ax, "Missing Value Rate by Feature", "Missing (%)", "Feature")
        _tight(fig)

    return fig, ax


def plot_target_distribution(
    y: Union[pd.Series, np.ndarray],
    log_transform: bool = True,
    bins: int = 50,
    figsize: tuple[float, float] = (12, 5),
) -> tuple[Figure, tuple[Axes, ...]]:
    """Histogram of the target variable, with an optional log-transformed panel.

    When ``log_transform=True`` (default) a side-by-side figure is produced
    showing the raw distribution alongside the log₁-transformed one.

    Parameters
    ----------
    y : array-like
        Target variable values.
    log_transform : bool, default True
        Whether to show a second panel with ``np.log1p(y)``.
    bins : int, default 50
        Number of histogram bins.
    figsize : (width, height), default (12, 5)
        Figure size.  Ignored when ``log_transform=False`` (single panel).

    Returns
    -------
    (Figure, tuple[Axes, ...])
        When ``log_transform=True`` the tuple contains two Axes objects.
    """
    y = np.asarray(y)
    ncols = 2 if log_transform else 1

    with _style():
        fig, axes = plt.subplots(1, ncols, figsize=figsize)
        if ncols == 1:
            axes = (axes,)

        def _hist(ax: Axes, data: np.ndarray, title: str, xlabel: str) -> None:
            ax.hist(data, bins=bins, color=_PALETTE["primary"], alpha=0.80, edgecolor="white")
            mean_val = np.mean(data)
            ax.axvline(mean_val, color=_PALETTE["accent"], linestyle="--", linewidth=1.4,
                       label=f"Mean = {mean_val:,.2f}")
            ax.legend()
            _label_ax(ax, title, xlabel, "Count")

        _hist(axes[0], y, "Target Distribution (raw)", "Sale Price ($)")
        if log_transform:
            _hist(axes[1], np.log1p(y), "Target Distribution (log₁₊ₓ)", "log(1 + Sale Price)")

        _tight(fig)

    return fig, tuple(axes)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    target: Optional[str] = None,
    top_n: int = 20,
    figsize: tuple[float, float] = (12, 10),
    ax: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Annotated heatmap of Pearson correlations among the top-N features.

    Parameters
    ----------
    df : pd.DataFrame
        Numeric feature matrix.  Non-numeric columns are silently dropped.
    target : str or None, default None
        When provided, the ``top_n`` features most correlated with this
        column are selected before computing the full correlation matrix.
    top_n : int, default 20
        Number of features to display.
    figsize : (width, height), default (12, 10)
    ax : Axes or None, default None

    Returns
    -------
    (Figure, Axes)
    """
    import warnings

    numeric = df.select_dtypes(include="number")

    if target and target in numeric.columns:
        top_features = (
            numeric.corr()[target]
            .abs()
            .sort_values(ascending=False)
            .head(top_n)
            .index.tolist()
        )
        numeric = numeric[top_features]
    else:
        numeric = numeric.iloc[:, :top_n]

    corr = numeric.corr()

    with _style():
        fig, ax = _resolve_ax(ax, figsize)

        try:
            import seaborn as sns
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(
                corr,
                mask=mask,
                annot=True,
                fmt=".2f",
                cmap=_CMAP_DIV,
                vmin=-1,
                vmax=1,
                linewidths=0.4,
                linecolor="white",
                annot_kws={"size": 7},
                ax=ax,
            )
        except ImportError:
            # Fallback: plain matplotlib imshow if seaborn is unavailable.
            im = ax.imshow(corr.values, cmap=_CMAP_DIV, vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(corr.columns)))
            ax.set_yticks(range(len(corr.columns)))
            ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(corr.columns, fontsize=8)
            fig.colorbar(im, ax=ax, shrink=0.8)

        _label_ax(ax, "Feature Correlation Matrix")
        _tight(fig)

    return fig, ax


def plot_feature_importance(
    importances: Union[pd.Series, np.ndarray],
    feature_names: Optional[list[str]] = None,
    top_n: int = 30,
    title: str = "Feature Importances",
    figsize: tuple[float, float] = (10, 8),
    ax: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Horizontal bar chart of feature importances or SHAP mean values.

    Parameters
    ----------
    importances : array-like or pd.Series
        Importance scores.  If a ``pd.Series`` the index is used as feature
        names when ``feature_names`` is not supplied.
    feature_names : list of str or None, default None
        Feature labels.  Required when ``importances`` is an ndarray.
    top_n : int, default 30
        Number of top features to display.
    title : str, default "Feature Importances"
    figsize : (width, height), default (10, 8)
    ax : Axes or None, default None

    Returns
    -------
    (Figure, Axes)
    """
    if isinstance(importances, pd.Series):
        series = importances
    else:
        if feature_names is None:
            raise ValueError("feature_names is required when importances is an ndarray.")
        series = pd.Series(importances, index=feature_names)

    series = series.abs().sort_values(ascending=True).tail(top_n)

    with _style():
        fig, ax = _resolve_ax(ax, figsize)
        colours = plt.cm.Blues(np.linspace(0.4, 0.9, len(series)))
        ax.barh(series.index, series.values, color=colours, edgecolor="none")
        _label_ax(ax, title, "Importance", "Feature")
        _tight(fig)

    return fig, ax


def plot_prediction_scatter(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    title: str = "Predicted vs Actual",
    figsize: tuple[float, float] = (7, 6),
    ax: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Scatter plot of predicted against actual values with an identity line.

    Points are coloured by absolute residual magnitude so large errors are
    immediately visible.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.
    y_pred : array-like
        Model predictions.
    title : str, default "Predicted vs Actual"
    figsize : (width, height), default (7, 6)
    ax : Axes or None, default None

    Returns
    -------
    (Figure, Axes)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    abs_err = np.abs(y_true - y_pred)

    with _style():
        fig, ax = _resolve_ax(ax, figsize)
        sc = ax.scatter(
            y_true, y_pred,
            c=abs_err,
            cmap="YlOrRd",
            alpha=0.55,
            s=20,
            edgecolors="none",
        )
        fig.colorbar(sc, ax=ax, label="Absolute Error")
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], color=_PALETTE["accent"], linewidth=1.5,
                linestyle="--", label="Perfect prediction")
        ax.legend()
        _label_ax(ax, title, "Actual", "Predicted")
        _tight(fig)

    return fig, ax


def plot_residuals(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    figsize: tuple[float, float] = (13, 5),
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Two-panel residual diagnostic: residuals vs fitted + residual histogram.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.
    y_pred : array-like
        Model predictions.
    figsize : (width, height), default (13, 5)

    Returns
    -------
    (Figure, (ax_scatter, ax_hist))
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residuals = y_true - y_pred

    with _style():
        fig, (ax_sc, ax_hi) = plt.subplots(1, 2, figsize=figsize)

        # — Residuals vs fitted —
        ax_sc.scatter(y_pred, residuals, alpha=0.40, s=18,
                      color=_PALETTE["primary"], edgecolors="none")
        ax_sc.axhline(0, color=_PALETTE["accent"], linewidth=1.4, linestyle="--")
        _label_ax(ax_sc, "Residuals vs Fitted", "Fitted Value", "Residual")

        # — Residual distribution —
        ax_hi.hist(residuals, bins=50, color=_PALETTE["primary"],
                   alpha=0.80, edgecolor="white")
        ax_hi.axvline(0, color=_PALETTE["accent"], linewidth=1.4, linestyle="--")
        mean_r = residuals.mean()
        ax_hi.axvline(mean_r, color=_PALETTE["highlight"], linewidth=1.2,
                      linestyle=":", label=f"Mean = {mean_r:.2f}")
        ax_hi.legend()
        _label_ax(ax_hi, "Residual Distribution", "Residual", "Count")

        _tight(fig)

    return fig, (ax_sc, ax_hi)


def plot_cv_results(
    cv_summary: pd.DataFrame,
    metric: str = "test_root_mean_squared_error",
    model_col: str = "model",
    figsize: tuple[float, float] = (11, 5),
    ax: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Box-and-strip plot comparing cross-validation scores across models.

    Expects a tidy DataFrame where each row is one CV fold for one model,
    as returned by concatenating ``utils.cross_validation_summary`` outputs
    with a ``model`` column added.

    Parameters
    ----------
    cv_summary : pd.DataFrame
        Tidy CV results.  Must contain ``model_col`` and ``metric`` columns.
        The ``"mean"`` rows produced by ``utils.cross_validation_summary``
        are filtered out automatically.
    metric : str, default "test_root_mean_squared_error"
        The column name of the metric to plot.
    model_col : str, default "model"
        Column identifying the model name for each row.
    figsize : (width, height), default (11, 5)
    ax : Axes or None, default None

    Returns
    -------
    (Figure, Axes)
    """
    df = cv_summary[cv_summary["fold"] != "mean"].copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")

    order = df.groupby(model_col)[metric].median().sort_values().index.tolist()

    with _style():
        fig, ax = _resolve_ax(ax, figsize)

        try:
            import seaborn as sns
            sns.boxplot(data=df, x=model_col, y=metric, order=order,
                        palette="Blues", width=0.5, fliersize=3, ax=ax)
            sns.stripplot(data=df, x=model_col, y=metric, order=order,
                          color=_PALETTE["neutral"], size=4, alpha=0.6, ax=ax)
        except ImportError:
            # Fallback: plain matplotlib box plots.
            groups = [df[df[model_col] == m][metric].dropna().values for m in order]
            ax.boxplot(groups, labels=order, patch_artist=True)

        ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
        _label_ax(ax, f"Cross-Validation: {metric}", "Model", metric)
        _tight(fig)

    return fig, ax


def plot_learning_curve(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    cv: int = 5,
    scoring: str = "neg_root_mean_squared_error",
    train_sizes: np.ndarray = np.linspace(0.10, 1.0, 8),
    figsize: tuple[float, float] = (9, 5),
    ax: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Training vs validation error over increasing training-set sizes.

    A widening gap between training and validation error indicates
    high variance (over-fitting); near-equal but high errors indicate
    high bias (under-fitting).

    Parameters
    ----------
    model : sklearn-compatible estimator
        Unfitted estimator or Pipeline.
    X : pd.DataFrame
        Full feature matrix.
    y : array-like
        Target variable.
    cv : int, default 5
        Number of cross-validation folds.
    scoring : str, default "neg_root_mean_squared_error"
        Scorer name.  Negated values are converted to positive automatically.
    train_sizes : ndarray, default np.linspace(0.10, 1.0, 8)
        Fractions of the training set to evaluate.
    figsize : (width, height), default (9, 5)
    ax : Axes or None, default None

    Returns
    -------
    (Figure, Axes)
    """
    train_sz, train_sc, val_sc = learning_curve(
        model, X, y,
        cv=cv,
        scoring=scoring,
        train_sizes=train_sizes,
        n_jobs=-1,
        shuffle=True,
    )

    # Flip negated scorer values.
    negate = scoring.startswith("neg_")
    sign   = -1 if negate else 1
    label  = scoring.replace("neg_", "")

    tr_mean = sign * train_sc.mean(axis=1)
    tr_std  = train_sc.std(axis=1)
    va_mean = sign * val_sc.mean(axis=1)
    va_std  = val_sc.std(axis=1)

    with _style():
        fig, ax = _resolve_ax(ax, figsize)

        ax.plot(train_sz, tr_mean, "o-", color=_PALETTE["primary"],  label="Training")
        ax.fill_between(train_sz, tr_mean - tr_std, tr_mean + tr_std,
                        alpha=0.15, color=_PALETTE["primary"])

        ax.plot(train_sz, va_mean, "s-", color=_PALETTE["secondary"], label="Validation")
        ax.fill_between(train_sz, va_mean - va_std, va_mean + va_std,
                        alpha=0.15, color=_PALETTE["secondary"])

        ax.legend()
        _label_ax(ax, "Learning Curve", "Training Examples", label)
        _tight(fig)

    return fig, ax


def plot_actual_vs_predicted(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    sort: bool = True,
    n_samples: int = 200,
    figsize: tuple[float, float] = (12, 4),
    ax: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Line chart comparing actual and predicted values side by side.

    Unlike the scatter in ``plot_prediction_scatter``, this view preserves
    rank order and makes systematic over/under-prediction immediately
    visible as a consistent gap between the two lines.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.
    y_pred : array-like
        Model predictions.
    sort : bool, default True
        Sort observations by actual value before plotting so the series
        form a smooth curve and trends are easy to read.
    n_samples : int, default 200
        Randomly sample this many observations to keep the chart readable.
        Pass ``None`` to plot all.
    figsize : (width, height), default (12, 4)
    ax : Axes or None, default None

    Returns
    -------
    (Figure, Axes)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if n_samples and len(y_true) > n_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_true), n_samples, replace=False)
        y_true, y_pred = y_true[idx], y_pred[idx]

    if sort:
        order  = np.argsort(y_true)
        y_true = y_true[order]
        y_pred = y_pred[order]

    x = np.arange(len(y_true))

    with _style():
        fig, ax = _resolve_ax(ax, figsize)
        ax.plot(x, y_true, color=_PALETTE["primary"],   linewidth=1.2, label="Actual",    alpha=0.9)
        ax.plot(x, y_pred, color=_PALETTE["secondary"], linewidth=1.2, label="Predicted", alpha=0.9, linestyle="--")
        ax.fill_between(x, y_true, y_pred, alpha=0.12, color=_PALETTE["accent"],
                        label="Error gap")
        ax.legend()
        _label_ax(ax, "Actual vs Predicted (sorted by actual)", "Observation (sorted)", "Value")
        _tight(fig)

    return fig, ax


def plot_shap_summary(
    shap_values,
    X: pd.DataFrame,
    max_display: int = 20,
    figsize: tuple[float, float] = (10, 7),
) -> tuple[Figure, Axes]:
    """SHAP beeswarm summary plot wrapped to return *(fig, ax)*.

    Requires the ``shap`` package.  The beeswarm layout shows each
    observation as a point; colour encodes feature value, x-position
    encodes SHAP contribution.

    Parameters
    ----------
    shap_values : np.ndarray or shap.Explanation
        SHAP values as returned by a ``shap.Explainer``.
    X : pd.DataFrame
        Feature matrix used to compute SHAP values (same shape as
        ``shap_values``).  Used for feature names and colour scale.
    max_display : int, default 20
        Number of top features to show.
    figsize : (width, height), default (10, 7)
        Size of the figure.  SHAP controls internal layout; this sets
        the outer figure dimensions via ``plt.gcf().set_size_inches``.

    Returns
    -------
    (Figure, Axes)

    Raises
    ------
    ImportError
        If the ``shap`` package is not installed.
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "The 'shap' package is required for plot_shap_summary. "
            "Install it with: pip install shap"
        ) from exc

    with _style():
        shap.summary_plot(
            shap_values,
            X,
            max_display=max_display,
            show=False,         # prevent auto-display; we return the figure
            plot_size=None,     # we control size below
        )
        fig = plt.gcf()
        fig.set_size_inches(figsize)
        axes = fig.get_axes()
        ax   = axes[0] if axes else plt.gca()
        _tight(fig)

    return fig, ax
