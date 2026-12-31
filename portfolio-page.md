# Ames Appraised

**What determines a house's sale price — and how well can we predict it?**

The Ames Housing dataset documents 2,927 residential transactions in a single Iowa city with 80+ features per property — from basement finish quality to masonry veneer type to kitchen rating. This project works through the full supervised regression workflow and finds that quality and size don't just add together: they multiply.

---

## Links

| | |
|---|---|
| **Project Report** | [johbry17.github.io/Ames-Appraised](https://johbry17.github.io/Ames-Appraised/) |
| **EDA Notebook** | [01_eda.html](https://johbry17.github.io/Ames-Appraised/notebooks/01_eda.html) |
| **Modeling Notebook** | [02_modeling.html](https://johbry17.github.io/Ames-Appraised/notebooks/02_modeling.html) |
| **GitHub Repository** | [github.com/johbry17/Ames-Appraised](https://github.com/johbry17/Ames-Appraised) |

---

## Project Overview

The Ames Housing dataset is an unusually rich regression benchmark: 80+ features documenting everything from basement finish quality to lot shape to neighborhood, covering a five-year window that includes the peak of the housing bubble and its early decline. It rewards careful preprocessing and feature engineering, and penalizes lazy shortcuts.

The analysis begins with structured EDA that identifies two types of missing values (structural absence vs. recording gaps), documents the neighborhoods creating the sharpest price stratification, and uses variance inflation factors to map the correlated feature families that need consolidation before modeling. The exploratory work directly shapes every modeling decision that follows.

The modeling phase runs eight regression candidates under identical 5-fold cross-validation — from unregularized OLS (which fails catastrophically, CV RMSE ~626 million on the log scale, demonstrating concretely why Ridge exists) through XGBoost. The tuned XGBoost achieves a test R² of **0.953**, test RMSE of **\$19,514**, and test MAE of **\$12,306** on 586 held-out observations never used during training or tuning.

The most interesting finding: Elastic Net finishes essentially tied with XGBoost (CV RMSE 0.118 vs. 0.117), confirming that the problem has substantial linear structure. The gradient boosting adds value mainly through interaction terms — particularly the engineered `QualArea` feature (overall quality × living area), which ranks first by both feature importance and SHAP analysis. Quality and size compound in a housing market; a large high-quality house commands a larger premium than the components would suggest independently.

---

## Gallery

**Suggested figures for portfolio display:**

### 1. `results/cv_comparison.png`
*Cross-validation RMSE across eight models, ranked lowest to highest.*
Recommend including because it shows the full model comparison at a glance, including the instructive OLS failure and the near-tie between XGBoost and Elastic Net.

### 2. `results/shap_summary.png`
*SHAP beeswarm plot: global feature importance with direction and magnitude.*
Recommend including because it shows not just which features matter most, but which direction they push predictions — and the engineered `QualArea` interaction visibly dominates.

### 3. `results/prediction_scatter.png`
*Predicted vs. actual sale prices on the test set, colored by absolute error.*
Recommend including because it communicates model performance intuitively: points close to the diagonal = accurate predictions, with the color gradient showing where the larger errors concentrate.

### 4. `results/shap_dependence.png`
*SHAP dependence plot for QualArea, colored by Overall Qual.*
Recommend including to show the multiplicative interaction structure the model has learned — quality and size compound rather than add.

### 5. `results/residuals.png`
*Residual diagnostics: residuals vs. fitted values and residual distribution.*
Recommend including because clean residuals are the benchmark for a well-specified regression model, and these look good.

---

## References

**Primary dataset:**
De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3). <http://jse.amstat.org/v19n3/decock.pdf>

**Key libraries:**
- [scikit-learn](https://scikit-learn.org/) — Pipelines, cross-validation, preprocessing, model selection
- [XGBoost](https://xgboost.readthedocs.io/) — Gradient boosting regressor
- [SHAP](https://shap.readthedocs.io/) — Model interpretability (Shapley values)
- [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/) — Data manipulation and visualization
- [Quarto](https://quarto.org/) — Report and publication
