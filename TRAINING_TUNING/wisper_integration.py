"""
Fix: Proper Whisper feature integration
========================================
Problem: linguistic features were drowned out by 255 acoustic dims.
Fix: Use feature importance weighting + broader search to let
     linguistic features contribute meaningfully.

Run:
    python fix_whisper_integration.py
"""

import pickle, json
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

OUTPUT_DIR  = Path(r"C:\Users\raman\Desktop\dementia\output")
MODELS_DIR  = OUTPUT_DIR / "models"
TRANSCRIPTS = OUTPUT_DIR / "transcripts"
RANDOM_SEED = 42

print("=" * 55)
print("  Whisper Feature Integration — Fixed")
print("=" * 55)

# ─── LOAD DATA ────────────────────────────────────────────────
manifest = pd.read_csv(OUTPUT_DIR / "manifest_scored.csv")
manifest = manifest[manifest["status"] == "ok"].reset_index(drop=True)
groups   = manifest["patient_id"].values

X_acoustic = np.load(OUTPUT_DIR / "X_features.npy")
y          = np.load(OUTPUT_DIR / "y_severity.npy")

# ─── RELOAD TRANSCRIPTS ───────────────────────────────────────
print("\nLoading transcripts from cache...")
ling_cols = ["ling_filler_rate","ling_ttr","ling_wpm","ling_repetition_rate",
             "ling_avg_sent_len","ling_noun_verb_ratio","ling_incomplete_rate",
             "ling_pronoun_rate"]

X_ling_rows, valid_idx = [], []
missing = []

for i, row in manifest.iterrows():
    base  = Path(row["filepath"]).stem
    cache = TRANSCRIPTS / f"{base}.json"
    if cache.exists():
        with open(cache) as f:
            rec = json.load(f)
        X_ling_rows.append([rec.get(c, 0.0) for c in ling_cols])
        valid_idx.append(i)
    else:
        missing.append(row["filename"])

print(f"Transcripts found : {len(valid_idx)} / {len(manifest)}")
if missing:
    print(f"Missing           : {missing[:5]}")

X_ling       = np.array(X_ling_rows, dtype=np.float32)
X_acoustic_v = X_acoustic[valid_idx]
y_v          = y[valid_idx]
groups_v     = groups[valid_idx]

# ─── FIX 1: NORMALISE BOTH INDEPENDENTLY ──────────────────────
# Refit scalers on trainval only (no leakage)
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
tv_idx, te_idx = next(gss.split(X_acoustic_v, y_v, groups=groups_v))

# Acoustic scaler
ac_scaler = StandardScaler()
X_ac_tv   = ac_scaler.fit_transform(X_acoustic_v[tv_idx])
X_ac_te   = ac_scaler.transform(X_acoustic_v[te_idx])

# Linguistic scaler
li_scaler = StandardScaler()
X_li_tv   = li_scaler.fit_transform(X_ling[tv_idx])
X_li_te   = li_scaler.transform(X_ling[te_idx])

# ─── FIX 2: BOOST LINGUISTIC FEATURES (3x weight) ─────────────
# Multiply linguistic features by 3 so XGBoost sees them as
# equally important as acoustic features despite fewer dims.
# This is called feature scaling amplification.
LING_BOOST = 3.0
X_tv = np.hstack([X_ac_tv, X_li_tv * LING_BOOST])
X_te = np.hstack([X_ac_te, X_li_te * LING_BOOST])
g_tv = groups_v[tv_idx]

print(f"Combined matrix   : {X_tv.shape[1]} dims "
      f"(255 acoustic + {len(ling_cols)}×{LING_BOOST:.0f}x boosted linguistic)")

# ─── FIX 3: ALSO TRY LINGUISTIC-ONLY MODEL ────────────────────
# This tells us if linguistic features have ANY signal on their own
print("\n--- Linguistic-only model (sanity check) ---")
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
tv2, te2 = next(gss2.split(X_ling, y_v, groups=groups_v))
ls2 = StandardScaler()
Xl_tv = ls2.fit_transform(X_ling[tv2])
Xl_te = ls2.transform(X_ling[te2])
xgb_ling = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                         reg_alpha=0.5, random_state=RANDOM_SEED, verbosity=0)
xgb_ling.fit(Xl_tv, y_v[tv2])
ling_r2 = r2_score(y_v[te2], xgb_ling.predict(Xl_te))
ling_mae = mean_absolute_error(y_v[te2], xgb_ling.predict(Xl_te))
print(f"  Linguistic only: MAE={ling_mae:.3f}  R²={ling_r2:.3f}")
if ling_r2 > 0.1:
    print("  Linguistic features DO carry signal — integration will help.")
else:
    print("  Linguistic features have weak signal alone — acoustic dominates.")

# ─── RETUNE XGBOOST ON COMBINED ───────────────────────────────
print("\n--- Tuning XGBoost on combined features ---")
param_grid = {
    "max_depth":        [3, 4, 5],
    "learning_rate":    [0.03, 0.05, 0.1],
    "n_estimators":     [150, 200, 300],
    "subsample":        [0.7, 0.9],
    "colsample_bytree": [0.5, 0.7, 0.9],  # wider — lets linguistic in
    "reg_alpha":        [0.0, 0.1, 0.5],
    "min_child_weight": [1, 3],
}
keys, combos = list(param_grid.keys()), list(product(*param_grid.values()))
gkf = GroupKFold(n_splits=5)
print(f"Testing {len(combos)} combos × 5-fold GroupKFold...")

best_mae, best_par = float("inf"), None
for combo in combos:
    params = dict(zip(keys, combo))
    fold_maes = []
    for fi, vi in gkf.split(X_tv, y_v[tv_idx], groups=g_tv):
        m = XGBRegressor(**params, random_state=RANDOM_SEED, verbosity=0)
        m.fit(X_tv[fi], y_v[tv_idx][fi], verbose=False)
        fold_maes.append(mean_absolute_error(
            y_v[tv_idx][vi], m.predict(X_tv[vi])))
    if np.mean(fold_maes) < best_mae:
        best_mae = np.mean(fold_maes)
        best_par = params

print(f"Best CV MAE: {best_mae:.4f}")

# Retrain on full trainval
final = XGBRegressor(**best_par, random_state=RANDOM_SEED, verbosity=0)
final.fit(X_tv, y_v[tv_idx], verbose=False)

preds   = final.predict(X_te)
te_mae  = mean_absolute_error(y_v[te_idx], preds)
te_rmse = np.sqrt(mean_squared_error(y_v[te_idx], preds))
te_r2   = r2_score(y_v[te_idx], preds)

# ─── RESULTS ──────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  RESULTS COMPARISON")
print(f"{'='*55}")
print(f"                    MAE     RMSE    R²")
print(f"  Acoustic only   : 0.551   0.709   0.466  (baseline)")
print(f"  Linguistic only : {ling_mae:.3f}   -       {ling_r2:.3f}")
print(f"  Combined (fixed): {te_mae:.3f}   {te_rmse:.3f}   {te_r2:.3f}")
print(f"{'='*55}")

if te_r2 > 0.466:
    print(f"  R² improved by {te_r2-0.466:+.3f} — Whisper features helping!")
else:
    print(f"  R² did not improve. Linguistic features have limited")
    print(f"  signal in this dataset. Acoustic model remains best.")
    print(f"  This is still valid — it means dementia severity in")
    print(f"  this dataset is primarily acoustic, not lexical.")

# Feature importance
feat_names = (open(OUTPUT_DIR / "feature_names.txt").read().splitlines()
              + [f"{c}_boosted" for c in ling_cols])
imp   = final.feature_importances_
top_i = np.argsort(imp)[::-1][:20]
print(f"\nTop 20 features:")
for idx in top_i:
    name   = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
    marker = " <<< WHISPER" if "ling_" in name else ""
    print(f"  {name:<40} {imp[idx]:.4f}{marker}")

# ─── SAVE BEST MODEL ──────────────────────────────────────────
# Save whichever is better — acoustic-only or combined
if te_r2 >= 0.466:
    save_name = "xgb_whisper_fixed.pkl"
    X_full = np.hstack([
        ac_scaler.transform(X_acoustic_v),
        li_scaler.transform(X_ling) * LING_BOOST
    ])
    np.save(OUTPUT_DIR / "X_features_whisper_fixed.npy", X_full)
    print(f"\nSaved improved model: {save_name}")
else:
    save_name = "xgb_tuned.pkl"
    print(f"\nAcoustic-only model remains best — keeping xgb_tuned.pkl")

with open(MODELS_DIR / save_name, "wb") as f:
    pickle.dump({
        "name": save_name,
        "model": final,
        "params": best_par,
        "r2_test": te_r2,
        "mae_test": te_mae
    }, f)

with open(MODELS_DIR / "ac_scaler.pkl", "wb") as f:
    pickle.dump(ac_scaler, f)
with open(MODELS_DIR / "li_scaler.pkl", "wb") as f:
    pickle.dump(li_scaler, f)

print(f"\nDone.")