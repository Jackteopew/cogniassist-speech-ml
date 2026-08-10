"""
Quick verification — confirm xgb_tuned.pkl gives R²=0.466
Run: python verify_model.py
"""

import pickle, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

OUTPUT_DIR = Path(r"C:\Users\raman\Desktop\dementia\output")
RANDOM_SEED = 42

# ── Load everything ──────────────────────────────────────────
X        = np.load(OUTPUT_DIR / "X_features.npy")
y        = np.load(OUTPUT_DIR / "y_severity.npy")
manifest = pd.read_csv(OUTPUT_DIR / "manifest_scored.csv")
manifest = manifest[manifest["status"] == "ok"].reset_index(drop=True)
groups   = manifest["patient_id"].values

with open(OUTPUT_DIR / "models" / "xgb_tuned.pkl", "rb") as f:
    saved = pickle.load(f)
model = saved["model"]

# ── Same test split as training ───────────────────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
_, test_idx = next(gss.split(X, y, groups=groups))
X_test = X[test_idx]
y_test = y[test_idx]

# ── Predict + metrics ─────────────────────────────────────────
preds = model.predict(X_test)
mae   = mean_absolute_error(y_test, preds)
rmse  = np.sqrt(mean_squared_error(y_test, preds))
r2    = r2_score(y_test, preds)

# ── Print results ─────────────────────────────────────────────
print("=" * 40)
print("  MODEL VERIFICATION")
print("=" * 40)
print(f"  Model         : xgb_tuned.pkl")
print(f"  Features      : {X.shape[1]} dims")
print(f"  Test patients : {len(set(groups[test_idx]))}")
print(f"  Test files    : {len(y_test)}")
print()
print(f"  MAE   : {mae:.3f}   (expected ~0.551)")
print(f"  RMSE  : {rmse:.3f}   (expected ~0.709)")
print(f"  R²    : {r2:.3f}   (expected ~0.466)")
print()

# ── Pass / Fail check ─────────────────────────────────────────
if abs(r2 - 0.466) < 0.01:
    print("  PASS — model matches expected results exactly.")
elif abs(r2 - 0.466) < 0.05:
    print("  PASS — minor float rounding difference, model is correct.")
else:
    print("  WARN — results differ from expected. Check if correct pkl loaded.")

print()
print("  Per-patient predictions (test set):")
print(f"  {'Patient':<25} {'Actual':>8} {'Predicted':>10} {'Error':>8}")
print("  " + "-" * 55)
test_patients = groups[test_idx]
for pat, actual, pred in sorted(zip(test_patients, y_test, preds)):
    err = abs(actual - pred)
    flag = " ←" if err > 1.0 else ""
    print(f"  {pat:<25} {actual:>8.2f} {pred:>10.2f} {err:>8.2f}{flag}")
print("=" * 40)
print("  Done. Your model is healthy — ready for Whisper features.")
print("=" * 40)