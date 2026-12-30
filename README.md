# Ames Appraised: What Does a House Cost — and Why?

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.0%2B-green)
![SHAP](https://img.shields.io/badge/SHAP-0.47%2B-purple)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

An end-to-end supervised regression project predicting residential sale prices from the **Ames Housing dataset**. The project covers the full machine learning workflow — exploratory analysis, feature engineering, cross-validated model comparison, hyperparameter tuning, and SHAP interpretation — and documents the reasoning behind every significant decision.

**[Published report →](https://johbry17.github.io/Ames-Appraised/)**

---

## Results

The tuned XGBoost model achieves the following on a held-out test set (586 observations, never used during training or tuning):

| Metric | Value |
|---|---|
| **R²** | **0.953** |
| **RMSE (dollar scale)** | **$19,514** |
| **MAE (dollar scale)** | **$12,306** |
| RMSE (log scale) | 0.097 |

For a typical house near the dataset median (~$163,000), the model is off by about $12,000 on average. The larger RMSE reflects occasional larger misses on atypical properties.

### Cross-Validation Comparison (5-Fold, Log Scale)

| Rank | Model | CV RMSE | CV R² |
|---|---|---|---|
| 1 | **XGBoost (tuned)** | **0.117** | **0.916** |
| 2 | Elastic Net | 0.118 | 0.915 |
| 3 | Lasso | 0.120 | 0.912 |
| 4 | Ridge | 0.120 | 0.911 |
| 5 | HistGradientBoosting | 0.126 | 0.903 |
| 6 | Extra Trees | 0.130 | 0.897 |
| 7 | Random Forest | 0.132 | 0.892 |
| 8 | Linear Regression | ∞ (overflow) | −∞ |

The near-tie between XGBoost and Elastic Net confirms substantial linear structure in the data. The Linear Regression failure (CV RMSE in the hundreds of millions) is intentional — it demonstrates why regularization exists, not a bug.

### Top Predictors

The engineered quality-area interaction (`QualArea = Overall Qual × Gr Liv Area`) ranks first, followed by `Overall Qual`, `TotalSF`, `Garage Cars`, and `Kitchen Qual`.

---

## Deliverables

| Deliverable | Link |
|---|---|
| **Published Quarto report** | [johbry17.github.io/Ames-Appraised](https://johbry17.github.io/Ames-Appraised/) |
| **EDA notebook** | [docs/notebooks/01_eda.html](docs/notebooks/01_eda.html) |
| **Modeling notebook** | [docs/notebooks/02_modeling.html](docs/notebooks/02_modeling.html) |

---

## Repository Structure

```
Ames-Appraised/
├── data/
│   └── AmesHousing.csv          # Raw dataset (De Cock, 2011)
│
├── docs/                         # Rendered Quarto site (GitHub Pages)
│   ├── index.html
│   ├── reports/
│   │   ├── overview.html
│   │   ├── analysis.html
│   │   ├── methods.html
│   │   └── data.html
│   └── notebooks/
│       ├── 01_eda.html
│       └── 02_modeling.html
│
├── models/
│   └── xgboost_tuned.joblib     # Serialised final pipeline
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   └── 02_modeling.ipynb        # Training, evaluation, interpretation
│
├── reports/                      # Quarto source files
│   ├── overview.qmd
│   ├── analysis.qmd
│   ├── methods.qmd
│   └── data.qmd
│
├── results/                      # Generated figures and metric tables
│   ├── cv_comparison.{csv,png}
│   ├── feature_importance.{csv,png}
│   ├── residuals.png
│   ├── prediction_scatter.png
│   ├── actual_vs_predicted.png
│   ├── shap_summary.png
│   ├── shap_waterfall.png
│   ├── shap_dependence.png
│   ├── learning_curve.png
│   ├── tuning_search.png
│   └── test_metrics.csv
│
├── scripts/
│   ├── convert_notebooks.py     # nbconvert with Observatory theme
│   └── site.js                  # Quarto site helper
│
├── src/                          # Reusable Python modules
│   ├── pipeline.py              # Preprocessing pipeline factory
│   ├── models.py                # Model catalogue
│   ├── plots.py                 # Publication-quality plotting utilities
│   └── utils.py                 # I/O, evaluation, reproducibility helpers
│
├── css/
│   ├── _base.scss               # Shared Quarto styles
│   ├── observatory-light.scss   # Observatory theme for Quarto
│   └── notebook-theme.css       # Observatory theme for notebook HTML
│
├── _quarto.yml                  # Quarto site configuration
├── index.qmd                    # Site landing page
├── README.md
└── LICENSE
```

---

## Methodology

The project follows a standard supervised regression workflow:

```
Raw data
  → Outlier removal (2 partial sales)
  → Structural NaN fill ("None"/0 for absent features)
  → Ordinal encoding (20 quality/condition columns)
  → Feature engineering (TotalSF, QualArea, HouseAge, TotalBath, etc.)
  → 80/20 train-test split
  → log1p(SalePrice) target transform
  → sklearn Pipeline: median impute → OHE → scale (linear only)
  → 5-fold CV across 8 candidate models
  → RandomizedSearchCV (40 trials) on best model
  → Single test-set evaluation
  → Residuals · Feature Importance · SHAP analysis
  → Pipeline saved to models/
```

**Key design decisions documented in the notebooks:**
- Structural vs. random missingness treatment
- Ordinal vs. one-hot encoding for quality ratings
- Why OLS fails here (and why Ridge works)
- Engineering QualArea as an interaction term
- Log-transforming the target for linear models
- Using RandomizedSearchCV vs. full nested CV

---

## Setup and Reproduction

### Dependencies

```bash
# Create environment (conda)
conda create -n ames python=3.11
conda activate ames
pip install -r requirements.txt
```

**Core dependencies:** pandas, numpy, scikit-learn ≥ 1.3, xgboost ≥ 3.0, shap ≥ 0.47, matplotlib, seaborn, scipy, statsmodels, joblib, jupyter

### Run notebooks

```bash
# From project root, with environment active
jupyter lab
# Then run 01_eda.ipynb, then 02_modeling.ipynb
```

### Render the Quarto site

```bash
quarto render
```

### Regenerate notebook HTML

```bash
python scripts/convert_notebooks.py
```

---

## Data Source

**Dataset:** Ames Housing Dataset  
**Compiled by:** Dean De Cock, Truman State University  
**Published:** De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3). <http://jse.amstat.org/v19n3/decock.pdf>

The dataset covers 2,930 residential sales in Ames, Iowa from January 2006 through July 2010.

---

## Technologies

| Category | Libraries |
|---|---|
| **Language** | Python 3.11 |
| **Data** | pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine learning** | scikit-learn 1.3 |
| **Gradient boosting** | XGBoost 3.0 |
| **Interpretability** | SHAP 0.47 |
| **Statistics** | SciPy, statsmodels |
| **Publishing** | Quarto, nbconvert |
| **Environment** | conda |

---

*Part of the Machine Learning Trilogy portfolio collection: Ames Appraised (regression), Titanic: A Matter of Class (classification), MNIST Postmarked (neural networks).*