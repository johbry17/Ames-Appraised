# Ames Housing Price Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost--green)
![SHAP](https://img.shields.io/badge/SHAP-interpretability-purple)
![Status](https://img.shields.io/badge/status-in%20progress-yellow)

An end-to-end supervised regression project that predicts residential sale prices using the **Ames Housing dataset**. The project covers the complete machine learning workflow — from exploratory analysis and feature engineering through cross-validated model comparison, hyperparameter tuning, and SHAP-based interpretation — and is packaged as a reproducible, modular codebase.

---

## Business Problem

Accurate property valuation is fundamental to the real estate industry. Buyers, sellers, lenders, and appraisers all depend on reliable price estimates to make sound financial decisions. Manual appraisals are time-consuming, inconsistent, and expensive at scale.

A well-calibrated machine learning model can augment or automate this process by learning the non-linear relationships between a property's physical attributes — size, quality, location, age, and condition — and its market value. The practical outputs include faster preliminary valuations, objective feature-importance rankings for renovation decisions, and a transparent audit trail that satisfies lender or regulatory requirements.

---

## Objectives

| # | Objective |
|---|-----------|
| 1 | Build a regression model that accurately predicts `SalePrice` from property features |
| 2 | Identify which features drive the most predictive value |
| 3 | Compare regularised linear models against ensemble tree methods under consistent cross-validation |
| 4 | Tune the best-performing model and produce honest out-of-sample error estimates |
| 5 | Generate SHAP explanations to make individual predictions interpretable |

---

## Dataset

The **Ames Housing Dataset** was compiled by Dean De Cock and published in 2011 as a modern, richer alternative to the classic Boston Housing dataset.

| Property | Detail |
|----------|--------|
| **Observations** | 2,930 residential sales in Ames, Iowa (2006 – 2010) |
| **Target variable** | `SalePrice` — final sale price in USD |
| **Numerical features** | ~38 (e.g., `GrLivArea`, `LotArea`, `YearBuilt`, `TotalBsmtSF`, `GarageArea`) |
| **Categorical features** | ~43 (e.g., `Neighborhood`, `HouseStyle`, `ExterQual`, `KitchenQual`, `SaleCondition`) |
| **Missing values** | Present in ~20 columns; mostly structural (e.g., `PoolQC` = no pool) |
| **Source** | [Journal of Statistics Education, Vol. 19(3), 2011](http://jse.amstat.org/v19n3/decock.pdf) |

The raw data file is stored at `data/AmesHousing.csv`.

---

## Project Structure

```
Ames-Appraised/
│
├── data/                     # Raw and processed data files
│   └── AmesHousing.csv
│
├── models/                   # Serialised trained models (.pkl / .joblib)
│
├── notebooks/                # Sequential Jupyter analysis notebooks
│   ├── 01_eda.ipynb          #   Exploratory data analysis and visualisations
│   └── 02_modeling.ipynb     #   Feature engineering, model training, evaluation
│
├── src/                      # Reusable Python modules
│   ├── pipeline.py           #   Sklearn preprocessing and transformation pipelines
│   ├── models.py             #   Model definitions and hyperparameter search spaces
│   ├── plots.py              #   Plotting utilities (residuals, feature importance, SHAP)
│   └── utils.py              #   Helper functions (metrics, logging, serialisation)
│
├── results/                  # Output artefacts: metric tables, figures, reports
│
├── README.md
└── LICENSE
```

**Folder purposes:**

- **`data/`** — Stores the raw dataset. Processed/encoded variants are written here during the notebook pipeline so the notebooks stay clean.
- **`models/`** — Persists fitted model objects so they can be loaded for inference or further evaluation without re-training.
- **`notebooks/`** — The primary narrative layer. Numbered to enforce execution order; each notebook is self-contained and fully documented.
- **`src/`** — Production-quality helper code extracted from notebooks. Keeps business logic testable and importable.
- **`results/`** — All generated outputs (CSV metric tables, PNG figures, HTML reports) for reproducibility and easy sharing.

---

## Methodology

The project follows a disciplined, sequential ML workflow:

```
EDA
 │
 ▼
Preprocessing
 │   - Impute missing values (median / mode / "None" for structural NAs)
 │   - Encode ordinal and nominal categoricals
 │   - Scale numerical features (StandardScaler inside pipeline)
 ▼
Feature Engineering
 │   - Log-transform skewed distributions (including SalePrice)
 │   - Derive interaction features (e.g., TotalSF, HouseAge, QualArea)
 │   - Drop near-zero-variance and highly collinear columns
 ▼
Cross Validation
 │   - Stratified K-Fold (k=5) on price quartile bins
 │   - Scoring: RMSE, MAE, R²
 ▼
Model Comparison
 │   - Train six candidate regressors under identical CV folds
 │   - Rank by mean CV-RMSE
 ▼
Hyperparameter Tuning
 │   - RandomizedSearchCV / GridSearchCV on the top 2 models
 │   - Nested CV to avoid optimism bias in reported metrics
 ▼
Final Evaluation
 │   - Retrain best pipeline on full training set
 │   - Report metrics on held-out test set (20% split)
 ▼
Interpretation
     - SHAP summary, waterfall, and dependence plots
     - Residual analysis and error distribution
```

---

## Models Compared

| Model | Rationale |
|-------|-----------|
| **Linear Regression** | Establishes a straightforward baseline; interpretable coefficients reveal feature direction |
| **Ridge (L2)** | Handles multicollinearity among correlated housing features (e.g., area variables) by shrinking coefficients without zeroing them |
| **Lasso (L1)** | Performs implicit feature selection — useful given 80+ features, many of which may be redundant |
| **Random Forest** | Captures non-linear feature interactions and is robust to outliers; bagging reduces variance |
| **HistGradientBoosting** | Sklearn's fast, native gradient boosting implementation; handles missing values natively; strong benchmark before external libraries |
| **XGBoost** | Industry-standard gradient boosting library; often achieves state-of-the-art results on tabular regression tasks when tuned |

All models are wrapped in a common `sklearn.pipeline.Pipeline` with the same preprocessing steps to ensure fair comparison.

---

## Evaluation Metrics

Three complementary metrics are used to assess model performance:

**Root Mean Squared Error (RMSE)**
The square root of the average squared difference between predicted and actual prices. RMSE penalises large errors more heavily than small ones — a property priced at $300k predicted at $200k hurts the score far more than one predicted at $290k. Lower is better. When applied to log-transformed prices, RMSE approximates the average percentage error.

**Mean Absolute Error (MAE)**
The average of the absolute differences between predictions and actual values. MAE is more interpretable in dollar terms ("on average, the model is off by $X") and is less sensitive to extreme outliers than RMSE. Lower is better.

**R² (Coefficient of Determination)**
The proportion of variance in sale prices that the model explains. An R² of 0.90 means the model accounts for 90% of price variability. R² ranges from −∞ to 1.0, where 1.0 is a perfect fit and 0 represents a model no better than always predicting the mean. Higher is better.

Together, RMSE captures tail risk, MAE reflects typical accuracy, and R² communicates overall explanatory power.

---

## Visualisations

The following figures are generated by the project notebooks and saved to `results/`:

| Figure | Description |
|--------|-------------|
| **Sale price distribution** | Histogram and KDE of raw vs. log-transformed `SalePrice` showing skewness correction |
| **Correlation heatmap** | Pearson correlations among top numerical features vs. target |
| **Missing data matrix** | Heatmap of null values across all columns to inform imputation strategy |
| **Neighbourhood box plots** | `SalePrice` distribution by `Neighborhood` to identify location premium |
| **Scatter plots** | Key drivers (`GrLivArea`, `OverallQual`, `YearBuilt`) vs. `SalePrice` with regression overlay |
| **CV metric comparison** | Bar chart comparing mean CV-RMSE and R² across all candidate models |
| **Learning curves** | Training vs. validation error over increasing training set size (bias-variance diagnosis) |
| **Residual plots** | Predicted vs. actual and residual vs. predicted for the final model |
| **SHAP summary plot** | Global feature importance ranked by mean absolute SHAP value |
| **SHAP waterfall plot** | Local explanation for a single high-error or high-value prediction |
| **SHAP dependence plot** | Interaction between top feature and `SalePrice` SHAP contribution |

---

## Results

*Model training is in progress. This table will be updated with final evaluation metrics.*

| Model | CV RMSE (log) | CV MAE (log) | CV R² | Test RMSE ($) | Test MAE ($) | Test R² |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|
| Linear Regression | — | — | — | — | — | — |
| Ridge | — | — | — | — | — | — |
| Lasso | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — |
| HistGradientBoosting | — | — | — | — | — | — |
| XGBoost | — | — | — | — | — | — |
| **Best Tuned Model** | — | — | — | — | — | — |

> All metrics reported on log-transformed `SalePrice`. RMSE ($) is back-transformed to the original dollar scale for final interpretation.

---

## Key Takeaways

*To be completed after model evaluation.*

- **Feature importance:** —
- **Best model:** —
- **Primary error drivers:** —
- **Engineering impact:** —

---

## Future Improvements

1. **Geospatial features** — Incorporate latitude/longitude coordinates and proximity to amenities (schools, transit, parks) using OpenStreetMap or Google Maps APIs.
2. **Automated feature selection** — Apply Recursive Feature Elimination with Cross-Validation (RFECV) or Boruta to systematically prune low-signal features.
3. **Stacking / blending** — Build a meta-learner that combines predictions from multiple base models (e.g., Ridge + Random Forest + XGBoost) to reduce bias and variance simultaneously.
4. **Bayesian hyperparameter optimisation** — Replace RandomizedSearchCV with Optuna or Hyperopt for more efficient search over large hyperparameter spaces.
5. **Outlier handling** — Investigate and remove atypical sales (partial sales, auctions, non-arm's-length transactions) identified in the `SaleCondition` column.
6. **Time-aware validation** — Use a time-series split instead of random K-Fold to prevent data leakage across sale years and simulate real deployment conditions.
7. **Confidence intervals** — Produce prediction intervals using quantile regression or conformal prediction to communicate model uncertainty to end users.
8. **External economic data** — Augment the dataset with macroeconomic indicators (interest rates, unemployment) to capture market-level fluctuations.
9. **REST API deployment** — Package the final pipeline as a FastAPI microservice with a `/predict` endpoint and containerise with Docker for reproducible deployment.
10. **Interactive dashboard** — Build a Streamlit or Gradio front-end that accepts user-entered property attributes and returns a price estimate with a SHAP explanation.

---

## Technologies

| Category | Libraries |
|----------|-----------|
| **Language** | Python 3.10+ |
| **Data manipulation** | pandas, NumPy |
| **Visualisation** | Matplotlib, Seaborn |
| **Machine learning** | scikit-learn |
| **Gradient boosting** | XGBoost *(optional)* |
| **Interpretability** | SHAP |
| **Notebooks** | Jupyter Lab / Jupyter Notebook |
| **Environment** | Anaconda / conda |

---

## About This Project

This repository is part of a data analyst / junior data scientist portfolio demonstrating proficiency across the full supervised learning lifecycle: data wrangling, exploratory analysis, feature engineering, model selection, hyperparameter tuning, and model interpretation. The codebase is modular, reproducible, and documented to production standards.

The Ames Housing dataset was chosen deliberately — it is rich enough (80+ features, 2,930 observations) to exercise real preprocessing and engineering decisions, well-studied enough to contextualise results against published benchmarks, and grounded in a concrete business domain that resonates with non-technical stakeholders.

---

*Dataset source: De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. Journal of Statistics Education, 19(3).*

<!-- https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset/data -->