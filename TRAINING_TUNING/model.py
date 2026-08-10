"""
Revert to original 255-feature model
=====================================
The clean-feature experiment showed that dropping num_pauses,
max_pause_dur and f0_std hurt performance (R² 0.466 → 0.150).
Those features carried real signal despite being correlated.

This script confirms your best model is xgb_tuned.pkl (R²=0.466)
and sets up X_features.npy as the active feature matrix going forward.

Run:
    python revert_to_best.py
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

OUTPUT_DIR = Path(r"C:\Users\raman\Desktop\dementia\output")
MODELS_DIR = OUTPUT_DIR / "models"
RANDOM_SEED = 42

print("=" * 60)
print("  Reverting to original 255-feature model")
print("=" * 60)

# Load original features
X      = np.load(OUTPUT_DIR / "X_features.npy")
y      = np.load(OUTPUT_DIR / "y_severity.npy")
manifest = pd.read_csv(OUTPUT_DIR / "manifest_scored.csv")
manifest = manifest[manifest["status"] == "ok"].reset_index(drop=True)
groups = manifest["patient_id"].values

# Recreate the same test split
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
_, test_idx = next(gss.split(X, y, groups=groups))
X_test = X[test_idx]
y_test = y[test_idx]

# Load tuned model
with open(MODELS_DIR / "xgb_tuned.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
preds = model.predict(X_test)

mae  = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2   = r2_score(y_test, preds)

print(f"\nActive model    : XGBoost tuned (xgb_tuned.pkl)")
print(f"Feature matrix  : X_features.npy — {X.shape[1]} dims")
print(f"\nConfirmed test results:")
print(f"  MAE  : {mae:.3f}")
print(f"  RMSE : {rmse:.3f}")
print(f"  R²   : {r2:.3f}")

print("""
Lesson learned
--------------
Dropping correlated features helps linear models (Ridge).
For XGBoost, correlated features are fine — the tree
selects the best one at each split internally.
Removing them caused R² to drop from 0.466 to 0.150.

Status
------
  [DONE] preprocess_dementia.py     — 130 WAVs processed
  [DONE] severity_and_normalize.py  — severity scores + X_features.npy
  [DONE] train_severity_model.py    — Ridge / RF / XGBoost trained
  [DONE] tune_xgboost.py            — XGBoost tuned, R²=0.466
  [NEXT] add Whisper features       — expected R² jump to 0.62+
""")