#!/usr/bin/env python3
"""
regen_shap_waterfall.py
-----------------------
Regenerate the SHAP waterfall figure using the saved pipeline.

Replicates the full preprocessing chain from the modeling notebook,
loads the serialised pipeline, and generates the waterfall for the
worst-predicted test observation without re-training any model.

Usage (from project root, with dev conda environment active):
    python scripts/regen_shap_waterfall.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import load_data, set_random_seed

set_random_seed(42)

RESULTS_DIR = ROOT / "results"
MODELS_DIR  = ROOT / "models"


# ── 1. Load and clean raw data ───────────────────────────────────────────────

raw = load_data(ROOT / "data" / "AmesHousing.csv")
raw = raw.drop(columns=["Order", "PID"], errors="ignore")
raw = raw[~((raw["Gr Liv Area"] > 4000) & (raw["SalePrice"] < 300_000))]
print(f"Rows after outlier removal: {len(raw):,}")


# ── 2. Structural NaN fill ───────────────────────────────────────────────────

def fill_structural_nans(df):
    df = df.copy()
    cat_none = [
        "Pool QC", "Misc Feature", "Alley", "Fence", "Fireplace Qu",
        "Garage Type", "Garage Finish", "Garage Qual", "Garage Cond",
        "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure",
        "BsmtFin Type 1", "BsmtFin Type 2", "Mas Vnr Type",
    ]
    for col in cat_none:
        if col in df.columns:
            df[col] = df[col].fillna("None")
    num_zero = [
        "Garage Yr Blt", "Garage Area", "Garage Cars",
        "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF",
        "Bsmt Full Bath", "Bsmt Half Bath", "Mas Vnr Area",
    ]
    for col in num_zero:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df

df = fill_structural_nans(raw)


# ── 3. Ordinal encoding ──────────────────────────────────────────────────────

def apply_ordinal_encoding(df):
    df = df.copy()
    QUALITY5 = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
    for col in ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond",
                "Heating QC", "Kitchen Qual", "Fireplace Qu",
                "Garage Qual", "Garage Cond", "Pool QC"]:
        if col in df.columns:
            df[col] = df[col].map(QUALITY5).fillna(0).astype(int)
    ordinal_maps = {
        "Bsmt Exposure":  {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0},
        "BsmtFin Type 1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
        "BsmtFin Type 2": {"GLQ": 6, "ALQ": 5, "BLK": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
        "Garage Finish":  {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0},
        "Paved Drive":    {"Y": 2, "P": 1, "N": 0},
        "Fence":          {"GdPrv": 4, "MnPrv": 3, "GdWo": 2, "MnWw": 1, "None": 0},
        "Lot Shape":      {"Reg": 4, "IR1": 3, "IR2": 2, "IR3": 1},
        "Land Slope":     {"Gtl": 3, "Mod": 2, "Sev": 1},
        "Functional":     {"Typ": 8, "Min1": 7, "Min2": 6, "Mod": 5,
                           "Maj1": 4, "Maj2": 3, "Sev": 2, "Sal": 1},
        "Central Air":    {"Y": 1, "N": 0},
    }
    for col, mapping in ordinal_maps.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(0).astype(int)
    if "MS SubClass" in df.columns:
        df["MS SubClass"] = df["MS SubClass"].astype(str)
    return df

df = apply_ordinal_encoding(df)


# ── 4. Feature engineering ───────────────────────────────────────────────────

def engineer_features(df, sold_year=2010):
    df = df.copy()
    df["TotalSF"]      = df.get("1st Flr SF", 0) + df.get("2nd Flr SF", 0) + df["Total Bsmt SF"].fillna(0)
    df["HouseAge"]     = sold_year - df["Year Built"]
    df["RemodelAge"]   = sold_year - df["Year Remod/Add"]
    df["WasRemodeled"] = (df["Year Remod/Add"] > df["Year Built"]).astype(int)
    df["TotalBath"]    = (
        df.get("Full Bath", 0).fillna(0) +
        0.5 * df.get("Half Bath", 0).fillna(0) +
        df.get("Bsmt Full Bath", 0).fillna(0) +
        0.5 * df.get("Bsmt Half Bath", 0).fillna(0)
    )
    df["QualArea"]      = df["Overall Qual"] * df["Gr Liv Area"]
    df["HasPool"]       = (df.get("Pool Area", 0) > 0).astype(int)
    df["HasGarage"]     = (df["Garage Area"].fillna(0) > 0).astype(int)
    df["HasFireplace"]  = (df.get("Fireplaces", 0) > 0).astype(int)
    df["Has2ndFloor"]   = (df.get("2nd Flr SF", 0) > 0).astype(int)
    return df

df = engineer_features(df)


# ── 5. Split ─────────────────────────────────────────────────────────────────

y_raw = df["SalePrice"]
X     = df.drop(columns=["SalePrice"])
y     = np.log1p(y_raw)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
print(f"Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")


# ── 6. Load saved pipeline ───────────────────────────────────────────────────

import joblib
final_pipeline = joblib.load(MODELS_DIR / "xgboost_tuned.joblib")
print("Pipeline loaded.")

preprocessor = final_pipeline.named_steps["preprocessor"]
final_model  = final_pipeline.named_steps["model"]

try:
    feature_names = preprocessor.get_feature_names_out().tolist()
except Exception:
    feature_names = [f"feature_{i}" for i in range(
        preprocessor.transform(X_train.iloc[:1]).shape[1]
    )]
print(f"Feature names: {len(feature_names)}")


# ── 7. Test predictions ───────────────────────────────────────────────────────

y_pred_log = final_pipeline.predict(X_test)
print(f"Test RMSE (log): {np.sqrt(np.mean((y_test.values - y_pred_log)**2)):.4f}")


# ── 8. SHAP explainer ─────────────────────────────────────────────────────────

import shap

X_train_prep    = preprocessor.transform(X_train)
X_train_prep_df = pd.DataFrame(X_train_prep, columns=feature_names)
N_SHAP          = min(500, len(X_train_prep_df))
X_shap          = X_train_prep_df.sample(N_SHAP, random_state=42)

print(f"Computing SHAP values for {N_SHAP} training observations ...")
explainer = shap.Explainer(final_model, X_shap)
print("Explainer ready.")


# ── 9. Waterfall for worst-predicted test observation ─────────────────────────

worst_test_idx = int(np.argmax(np.abs(y_test.values - y_pred_log)))
print(f"Worst-predicted test observation index: {worst_test_idx}")
print(f"  True log price : {y_test.values[worst_test_idx]:.4f}  "
      f"(${np.expm1(y_test.values[worst_test_idx]):,.0f})")
print(f"  Predicted log  : {y_pred_log[worst_test_idx]:.4f}  "
      f"(${np.expm1(y_pred_log[worst_test_idx]):,.0f})")

x_single    = preprocessor.transform(X_test.iloc[[worst_test_idx]])
x_single_df = pd.DataFrame(x_single, columns=feature_names)
shap_single = explainer(x_single_df)

fig_wf, ax_wf = plt.subplots(figsize=(10, 6))
shap.waterfall_plot(shap_single[0], max_display=15, show=False)
fig_wf = plt.gcf()
fig_wf.set_size_inches(10, 6)
plt.title("SHAP Waterfall — Worst-Predicted Test Observation")
plt.tight_layout()
out_path = RESULTS_DIR / "shap_waterfall.png"
plt.savefig(out_path, bbox_inches="tight", dpi=130)
plt.close()
print(f"Saved: {out_path}")
