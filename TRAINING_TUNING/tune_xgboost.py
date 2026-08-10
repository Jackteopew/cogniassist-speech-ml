"""
Stage 4: XGBoost Hyperparameter Tuning
=======================================
Uses patient-level GroupKFold cross-validation so no patient
leaks between folds. Searches over a focused grid of XGBoost
parameters most likely to improve performance on a small dataset.

Input:
    output/X_features.npy
    output/y_severity.npy
    output/manifest_scored.csv

Output:
    output/models/xgb_tuned.pkl          — best tuned model
    output/models/tuning_results.csv     — full grid search results
    output/models/tuning_report.txt      — summary report

Run:
    python tune_xgboost.py
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from xgboost import XGBRegressor

# ─── CONFIG ───────────────────────────────────────────────────────────────────
OUTPUT_DIR  = Path(r"C:\Users\raman\Desktop\dementia\output")
MODELS_DIR  = OUTPUT_DIR / "models"
RANDOM_SEED = 42

# ─── LOAD ─────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  XGBoost Hyperparameter Tuning")
print("=" * 60)

X        = np.load(OUTPUT_DIR / "X_features.npy")
y        = np.load(OUTPUT_DIR / "y_severity.npy")
manifest = pd.read_csv(OUTPUT_DIR / "manifest_scored.csv")
manifest = manifest[manifest['status'] == 'ok'].reset_index(drop=True)
groups   = manifest['patient_id'].values

# ─── HOLD OUT TEST SET (same split as training script) ────────────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
trainval_idx, test_idx = next(gss.split(X, y, groups=groups))

X_trainval     = X[trainval_idx]
y_trainval     = y[trainval_idx]
groups_trainval = groups[trainval_idx]
X_test         = X[test_idx]
y_test         = y[test_idx]

print(f"Trainval: {X_trainval.shape[0]} files | Test (held out): {X_test.shape[0]} files")

# ─── HYPERPARAMETER GRID ──────────────────────────────────────────────────────
# Focused grid — each axis targets a specific overfitting risk:
#
# max_depth        : shallower trees → less memorisation
# learning_rate    : smaller → slower but more stable
# n_estimators     : more trees compensate for lower LR
# subsample        : row sampling fraction → variance reduction
# colsample_bytree : feature sampling → decorrelated trees
# reg_alpha (L1)   : sparsity — zeroes out weak features
# min_child_weight : min sum of instance weight in a leaf → smoother splits

param_grid = {
    'max_depth':        [3, 4, 5],
    'learning_rate':    [0.01, 0.05, 0.1],
    'n_estimators':     [100, 200, 300],
    'subsample':        [0.7, 0.9],
    'colsample_bytree': [0.6, 0.8],
    'reg_alpha':        [0.0, 0.1, 0.5],
    'min_child_weight': [1, 3],
}

# Build all combinations
keys   = list(param_grid.keys())
combos = list(product(*param_grid.values()))
print(f"\nTotal parameter combinations: {len(combos)}")

# ─── PATIENT-LEVEL GROUP K-FOLD CV ────────────────────────────────────────────
# 5-fold: each fold keeps entire patients together
N_FOLDS = 5
gkf = GroupKFold(n_splits=N_FOLDS)

print(f"Running {N_FOLDS}-fold GroupKFold CV on {len(combos)} combos...")
print("This may take a few minutes.\n")

results = []
best_mae  = float('inf')
best_params = None
best_model  = None

for i, combo in enumerate(combos):
    params = dict(zip(keys, combo))

    fold_maes = []
    for fold_train_idx, fold_val_idx in gkf.split(X_trainval, y_trainval, groups=groups_trainval):
        Xf_tr, yf_tr = X_trainval[fold_train_idx], y_trainval[fold_train_idx]
        Xf_v,  yf_v  = X_trainval[fold_val_idx],   y_trainval[fold_val_idx]

        model = XGBRegressor(
            **params,
            random_state=RANDOM_SEED,
            verbosity=0,
            eval_metric='mae'
        )
        model.fit(Xf_tr, yf_tr, verbose=False)
        preds = model.predict(Xf_v)
        fold_maes.append(mean_absolute_error(yf_v, preds))

    mean_mae = np.mean(fold_maes)
    std_mae  = np.std(fold_maes)
    results.append({**params, 'cv_mae_mean': mean_mae, 'cv_mae_std': std_mae})

    if mean_mae < best_mae:
        best_mae    = mean_mae
        best_params = params
        best_model  = model   # last fold's model — will retrain below

    # Progress every 50 combos
    if (i + 1) % 50 == 0 or i == len(combos) - 1:
        print(f"  [{i+1}/{len(combos)}]  current best CV MAE: {best_mae:.4f}")

# ─── RETRAIN BEST MODEL ON FULL TRAINVAL SET ──────────────────────────────────
print(f"\nBest params found:")
for k, v in best_params.items():
    print(f"  {k:20s}: {v}")

print(f"\nRetraining best model on full trainval set...")
final_model = XGBRegressor(**best_params, random_state=RANDOM_SEED, verbosity=0)
final_model.fit(X_trainval, y_trainval, verbose=False)

# ─── EVALUATE ON HELD-OUT TEST SET ────────────────────────────────────────────
test_preds = final_model.predict(X_test)
test_mae   = mean_absolute_error(y_test, test_preds)
test_rmse  = np.sqrt(mean_squared_error(y_test, test_preds))
test_r2    = r2_score(y_test, test_preds)

print(f"\n=== TUNED MODEL — TEST SET RESULTS ===")
print(f"  MAE  : {test_mae:.3f}   (baseline: 0.559)")
print(f"  RMSE : {test_rmse:.3f}   (baseline: 0.714)")
print(f"  R²   : {test_r2:.3f}   (baseline: 0.459)")
delta_mae = 0.559 - test_mae
delta_r2  = test_r2 - 0.459
print(f"\n  Improvement: MAE  {'+' if delta_mae>0 else ''}{delta_mae:.3f}")
print(f"               R²   {'+' if delta_r2>0 else ''}{delta_r2:.3f}")

# ─── SAVE OUTPUTS ─────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results).sort_values('cv_mae_mean')
results_df.to_csv(MODELS_DIR / "tuning_results.csv", index=False)

with open(MODELS_DIR / "xgb_tuned.pkl", "wb") as f:
    pickle.dump({'name': 'XGBoost_tuned', 'model': final_model, 'params': best_params}, f)

# ─── PLOT: TOP 20 CONFIGS + PREDICTED VS ACTUAL ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Top 20 configs by CV MAE
top20 = results_df.head(20)
y_pos = np.arange(len(top20))
axes[0].barh(y_pos, top20['cv_mae_mean'].values[::-1], color='#534AB7',
             xerr=top20['cv_mae_std'].values[::-1], ecolor='#AFA9EC',
             edgecolor='white', linewidth=0.3, capsize=3)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels([f"config_{i}" for i in range(len(top20), 0, -1)], fontsize=8)
axes[0].set_xlabel('CV MAE (lower = better)')
axes[0].set_title('Top 20 hyperparameter configs')
axes[0].axvline(0.602, color='#D85A30', linestyle='--', linewidth=1, label='Baseline val MAE')
axes[0].legend(fontsize=9)

# Predicted vs actual
axes[1].scatter(y_test, test_preds, alpha=0.75, color='#1D9E75',
                edgecolors='white', linewidth=0.4, s=70)
lims = [min(y_test.min(), test_preds.min()) - 0.5,
        max(y_test.max(), test_preds.max()) + 0.5]
axes[1].plot(lims, lims, 'r--', linewidth=1, label='Perfect prediction')
axes[1].set_xlabel('Actual severity score')
axes[1].set_ylabel('Predicted severity score')
axes[1].set_title(f'Tuned XGBoost — test set  (R²={test_r2:.3f})')
axes[1].legend()

plt.tight_layout()
plt.savefig(MODELS_DIR / "tuning_results.png", dpi=120, bbox_inches='tight')
plt.close()
print(f"\nPlot saved: {MODELS_DIR / 'tuning_results.png'}")

# ─── WRITE REPORT ─────────────────────────────────────────────────────────────
report = f"""
============================================================
  XGBOOST TUNING REPORT
============================================================
Combinations tested : {len(combos)}
CV strategy         : {N_FOLDS}-fold GroupKFold (patient-level)
Best CV MAE         : {best_mae:.4f}

Best hyperparameters
--------------------
""" + "\n".join(f"  {k:20s}: {v}" for k, v in best_params.items()) + f"""

Test set results (after retraining on full trainval)
----------------------------------------------------
  MAE  : {test_mae:.3f}   (was 0.559)
  RMSE : {test_rmse:.3f}   (was 0.714)
  R²   : {test_r2:.3f}   (was 0.459)
  MAE improvement : {delta_mae:+.3f}
  R²  improvement : {delta_r2:+.3f}

Next step
---------
  R² = {test_r2:.3f}
"""
if test_r2 >= 0.6:
    report += "  R² >= 0.6 — excellent. Proceed to CDR classification task.\n"
elif test_r2 >= 0.45:
    report += "  R² in 0.45-0.6 — good for this dataset size.\n"
    report += "  Options: (a) add Whisper speech-to-text features, or\n"
    report += "           (b) proceed to CDR classification with current model.\n"
else:
    report += "  R² < 0.45 — add Whisper transcription features before proceeding.\n"

report += "=" * 60

with open(MODELS_DIR / "tuning_report.txt", "w") as f:
    f.write(report)

print(report)
print(f"\nAll outputs saved to: {MODELS_DIR}")
