"""
Stage 3: Train/Val/Test Split + Model Training
===============================================
Input:
    output/X_features.npy        — normalized feature matrix
    output/y_severity.npy        — continuous severity target (0–10)
    output/manifest_scored.csv   — needed for patient-level splitting
    output/feature_names.txt     — feature names

Output:
    output/models/ridge_model.pkl
    output/models/rf_model.pkl
    output/models/xgb_model.pkl
    output/models/best_model.pkl
    output/models/evaluation_report.txt
    output/models/feature_importance.png
    output/models/predictions_vs_actual.png

Run:
    pip install scikit-learn xgboost matplotlib seaborn pandas numpy
    python train_severity_model.py
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ─── CONFIG ───────────────────────────────────────────────────────────────────
OUTPUT_DIR  = Path(r"C:\Users\raman\Desktop\dementia\output")
MODELS_DIR  = OUTPUT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
RANDOM_SEED = 42

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Loading data...")
print("=" * 60)

X = np.load(OUTPUT_DIR / "X_features.npy")
y = np.load(OUTPUT_DIR / "y_severity.npy")

manifest = pd.read_csv(OUTPUT_DIR / "manifest_scored.csv")
manifest = manifest[manifest['status'] == 'ok'].reset_index(drop=True)

with open(OUTPUT_DIR / "feature_names.txt") as f:
    feature_names = f.read().splitlines()

# Patient group IDs — critical for patient-level splitting
# Each row in X corresponds to a row in manifest
groups = manifest['patient_id'].values

print(f"Feature matrix : {X.shape}")
print(f"Targets        : {y.shape}  range [{y.min():.2f}, {y.max():.2f}]")
print(f"Patients       : {len(np.unique(groups))}")

# ─── STAGE 1: PATIENT-LEVEL TRAIN / VAL / TEST SPLIT ─────────────────────────
#
# WHY patient-level splitting matters:
# Each patient may have 1–3 recordings. If we split randomly by file,
# a patient's recording could appear in BOTH train and test — the model
# would memorise that patient's voice, not learn generalizable features.
# GroupShuffleSplit ensures no patient appears in more than one split.

print("\n=== STAGE 1: Patient-level split ===")

# First split: 85% trainval, 15% test
gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
trainval_idx, test_idx = next(gss_test.split(X, y, groups=groups))

X_trainval = X[trainval_idx]
y_trainval = y[trainval_idx]
groups_trainval = groups[trainval_idx]

X_test = X[test_idx]
y_test = y[test_idx]

# Second split: from trainval → 82% train, 18% val (~70/15/15 overall)
gss_val = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=RANDOM_SEED)
train_idx, val_idx = next(gss_val.split(X_trainval, y_trainval, groups=groups_trainval))

X_train = X_trainval[train_idx]
y_train = y_trainval[train_idx]
X_val   = X_trainval[val_idx]
y_val   = y_trainval[val_idx]

# Report unique patients per split
groups_train = groups_trainval[train_idx]
groups_val   = groups_trainval[val_idx]
groups_test  = groups[test_idx]

print(f"Train  : {X_train.shape[0]} files, {len(np.unique(groups_train))} patients")
print(f"Val    : {X_val.shape[0]} files,  {len(np.unique(groups_val))} patients")
print(f"Test   : {X_test.shape[0]} files,  {len(np.unique(groups_test))} patients")
print(f"  Train patients  : {sorted(np.unique(groups_train))[:5]}...")
print(f"  Val patients    : {sorted(np.unique(groups_val))}")
print(f"  Test patients   : {sorted(np.unique(groups_test))}")

# Verify no leakage
assert len(set(groups_train) & set(groups_val))  == 0, "LEAK: train/val share patients!"
assert len(set(groups_train) & set(groups_test)) == 0, "LEAK: train/test share patients!"
assert len(set(groups_val)   & set(groups_test)) == 0, "LEAK: val/test share patients!"
print("\nNo patient leakage between splits.")


# ─── HELPER: EVALUATE A MODEL ─────────────────────────────────────────────────
def evaluate(name, model, X_tr, y_tr, X_v, y_v):
    preds_train = model.predict(X_tr)
    preds_val   = model.predict(X_v)

    metrics = {
        'train_mae':  mean_absolute_error(y_tr, preds_train),
        'train_rmse': np.sqrt(mean_squared_error(y_tr, preds_train)),
        'train_r2':   r2_score(y_tr, preds_train),
        'val_mae':    mean_absolute_error(y_v, preds_val),
        'val_rmse':   np.sqrt(mean_squared_error(y_v, preds_val)),
        'val_r2':     r2_score(y_v, preds_val),
    }

    print(f"\n  {name}")
    print(f"    Train  MAE={metrics['train_mae']:.3f}  RMSE={metrics['train_rmse']:.3f}  R²={metrics['train_r2']:.3f}")
    print(f"    Val    MAE={metrics['val_mae']:.3f}  RMSE={metrics['val_rmse']:.3f}  R²={metrics['val_r2']:.3f}")

    gap = metrics['train_r2'] - metrics['val_r2']
    if gap > 0.3:
        print(f"    [WARN] R² gap = {gap:.2f} — possible overfitting. Consider stronger regularisation.")

    return metrics, model.predict(X_v)


# ─── STAGE 2: MODEL 1 — RIDGE REGRESSION (baseline) ──────────────────────────
print("\n=== STAGE 2: Model training ===")

ridge = Ridge(alpha=1.0, random_state=RANDOM_SEED)
ridge.fit(X_train, y_train)
ridge_metrics, ridge_val_preds = evaluate("Ridge Regression", ridge, X_train, y_train, X_val, y_val)

with open(MODELS_DIR / "ridge_model.pkl", "wb") as f:
    pickle.dump(ridge, f)


# ─── STAGE 3: MODEL 2 — RANDOM FOREST ────────────────────────────────────────
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,           # limit depth to prevent overfitting on small data
    min_samples_leaf=3,    # require at least 3 samples per leaf
    max_features=0.5,      # use 50% of features per split (more diversity)
    random_state=RANDOM_SEED,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_metrics, rf_val_preds = evaluate("Random Forest", rf, X_train, y_train, X_val, y_val)

with open(MODELS_DIR / "rf_model.pkl", "wb") as f:
    pickle.dump(rf, f)


# ─── STAGE 4: MODEL 3 — XGBOOST ──────────────────────────────────────────────
xgb = XGBRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,         # row sampling — reduces overfitting
    colsample_bytree=0.7,  # feature sampling per tree
    reg_alpha=0.1,         # L1 regularisation
    reg_lambda=1.0,        # L2 regularisation
    random_state=RANDOM_SEED,
    verbosity=0
)
xgb.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)
xgb_metrics, xgb_val_preds = evaluate("XGBoost", xgb, X_train, y_train, X_val, y_val)

with open(MODELS_DIR / "xgb_model.pkl", "wb") as f:
    pickle.dump(xgb, f)


# ─── STAGE 5: SELECT BEST MODEL ───────────────────────────────────────────────
print("\n=== STAGE 5: Best model selection ===")

all_models  = [("Ridge",   ridge,  ridge_metrics),
               ("RF",      rf,     rf_metrics),
               ("XGBoost", xgb,    xgb_metrics)]

# Rank by val MAE (lower is better) with a small penalty for overfitting
def score_model(m):
    overfit_penalty = max(0, m['train_r2'] - m['val_r2']) * 0.5
    return m['val_mae'] + overfit_penalty

ranked = sorted(all_models, key=lambda x: score_model(x[2]))
best_name, best_model, best_metrics = ranked[0]

print(f"\nRanking (by val MAE + overfit penalty):")
for i, (name, _, m) in enumerate(ranked):
    print(f"  {i+1}. {name:12s}  val_MAE={m['val_mae']:.3f}  val_R²={m['val_r2']:.3f}  score={score_model(m):.3f}")

print(f"\nBest model: {best_name}")

with open(MODELS_DIR / "best_model.pkl", "wb") as f:
    pickle.dump({'name': best_name, 'model': best_model}, f)


# ─── STAGE 6: FINAL TEST SET EVALUATION ───────────────────────────────────────
print("\n=== STAGE 6: Final test evaluation ===")

test_preds = best_model.predict(X_test)
test_mae   = mean_absolute_error(y_test, test_preds)
test_rmse  = np.sqrt(mean_squared_error(y_test, test_preds))
test_r2    = r2_score(y_test, test_preds)

print(f"  Test MAE  : {test_mae:.3f}")
print(f"  Test RMSE : {test_rmse:.3f}")
print(f"  Test R²   : {test_r2:.3f}")

# Interpret MAE in context
print(f"\n  Interpretation: on a 0–10 scale, the model's predictions are")
print(f"  off by {test_mae:.2f} points on average (test set).")


# ─── STAGE 7: FEATURE IMPORTANCE ──────────────────────────────────────────────
print("\n=== STAGE 7: Feature importance ===")

if best_name in ("RF", "XGBoost"):
    importances = best_model.feature_importances_
    top_n = 20
    top_idx  = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] if i < len(feature_names) else f"feat_{i}" for i in top_idx]
    top_vals  = importances[top_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Feature importance bar chart
    axes[0].barh(top_names[::-1], top_vals[::-1], color='#534AB7', edgecolor='white', linewidth=0.4)
    axes[0].set_title(f'Top {top_n} features — {best_name}')
    axes[0].set_xlabel('Importance')

    # Predicted vs actual scatter
    axes[1].scatter(y_test, test_preds, alpha=0.7, color='#1D9E75', edgecolors='white', linewidth=0.4, s=60)
    lims = [min(y_test.min(), test_preds.min()) - 0.5, max(y_test.max(), test_preds.max()) + 0.5]
    axes[1].plot(lims, lims, 'r--', linewidth=1, label='Perfect prediction')
    axes[1].set_xlabel('Actual severity score')
    axes[1].set_ylabel('Predicted severity score')
    axes[1].set_title(f'Predicted vs actual — {best_name} (test set)')
    axes[1].legend()

    print(f"\n  Top 5 features:")
    for n, v in zip(top_names[:5], top_vals[:5]):
        print(f"    {n:40s}  {v:.4f}")

elif best_name == "Ridge":
    coefs = np.abs(ridge.coef_)
    top_idx   = np.argsort(coefs)[::-1][:20]
    top_names = [feature_names[i] if i < len(feature_names) else f"feat_{i}" for i in top_idx]
    top_vals  = coefs[top_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(top_names[::-1], top_vals[::-1], color='#534AB7', edgecolor='white', linewidth=0.4)
    axes[0].set_title('Top 20 features — Ridge (|coefficient|)')
    axes[0].set_xlabel('|Coefficient|')

    axes[1].scatter(y_test, test_preds, alpha=0.7, color='#1D9E75', edgecolors='white', linewidth=0.4, s=60)
    lims = [min(y_test.min(), test_preds.min()) - 0.5, max(y_test.max(), test_preds.max()) + 0.5]
    axes[1].plot(lims, lims, 'r--', linewidth=1, label='Perfect prediction')
    axes[1].set_xlabel('Actual severity score')
    axes[1].set_ylabel('Predicted severity score')
    axes[1].set_title('Predicted vs actual — Ridge (test set)')
    axes[1].legend()

plt.tight_layout()
plt.savefig(MODELS_DIR / "feature_importance.png", dpi=120, bbox_inches='tight')
plt.close()


# ─── STAGE 8: SAVE EVALUATION REPORT ─────────────────────────────────────────
report_lines = [
    "=" * 60,
    "  DEMENTIA SEVERITY MODEL — EVALUATION REPORT",
    "=" * 60,
    "",
    f"Dataset",
    f"  Total files       : {X.shape[0]}",
    f"  Features per file : {X.shape[1]}",
    f"  Total patients    : {len(np.unique(groups))}",
    f"  Train / Val / Test: {len(groups_train)} / {len(groups_val)} / {len(groups_test)} files",
    "",
    "Model comparison (validation set)",
    "-" * 40,
]
for name, _, m in ranked:
    report_lines.append(
        f"  {name:12s}  MAE={m['val_mae']:.3f}  RMSE={m['val_rmse']:.3f}  R²={m['val_r2']:.3f}"
    )

report_lines += [
    "",
    f"Best model: {best_name}",
    "",
    "Final test set results",
    "-" * 40,
    f"  MAE  : {test_mae:.3f}",
    f"  RMSE : {test_rmse:.3f}",
    f"  R²   : {test_r2:.3f}",
    "",
    "Interpretation",
    "-" * 40,
    f"  On a 0-10 severity scale, the {best_name} model predicts",
    f"  severity within ±{test_mae:.2f} points on unseen patients.",
    "",
    "Next steps",
    "-" * 40,
    "  1. If R² < 0.4: try adding Whisper transcription features",
    "  2. If R² 0.4-0.6: tune hyperparameters with GridSearchCV",
    "  3. If R² > 0.6: proceed to CDR classification task",
    "=" * 60,
]

report_text = "\n".join(report_lines)
print("\n" + report_text)

with open(MODELS_DIR / "evaluation_report.txt", "w") as f:
    f.write(report_text)

print(f"\n=== ALL OUTPUTS SAVED TO {MODELS_DIR} ===")
print("  best_model.pkl          — best performing model")
print("  ridge_model.pkl         — Ridge baseline")
print("  rf_model.pkl            — Random Forest")
print("  xgb_model.pkl           — XGBoost")
print("  evaluation_report.txt   — full metrics report")
print("  feature_importance.png  — feature importance + predictions plot")
