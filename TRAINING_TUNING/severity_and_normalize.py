"""
Stage 2: Severity Scoring + Feature Normalization
==================================================
Input : output/manifest.csv  (from preprocess_dementia.py)
Output:
    output/manifest_scored.csv     — manifest + severity_score + cdr_proxy per file
    output/patient_scores.csv      — one row per patient with scores + component breakdown
    output/X_features.npy          — normalized feature matrix  (n_files, 240)
    output/y_severity.npy          — continuous severity score  (n_files,)
    output/y_cdr.npy               — ordinal CDR-proxy label    (n_files,)
    output/scaler.pkl              — fitted StandardScaler (save for inference)
    output/feature_names.txt       — feature column names (for interpretability)

Run:
    pip install pandas numpy scikit-learn matplotlib seaborn
    python severity_and_normalize.py
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MANIFEST_PATH = Path(r"C:\Users\raman\Desktop\dementia\output\manifest.csv")
OUTPUT_DIR    = Path(r"C:\Users\raman\Desktop\dementia\output")

# ─── STEP 1: LOAD & FILTER ────────────────────────────────────────────────────
df = pd.read_csv(MANIFEST_PATH)
ok = df[df['status'] == 'ok'].copy().reset_index(drop=True)
print(f"Loaded {len(ok)} valid files across {ok['patient_id'].nunique()} patients.")

prosodic_cols = [c for c in ok.columns if c.startswith('prosodic_')]

# ─── STEP 2: PATIENT-LEVEL AGGREGATION ────────────────────────────────────────
# Average prosodic features across multiple recordings per patient
patient_df = ok.groupby('patient_id')[prosodic_cols].mean().reset_index()

# ─── STEP 3: COMPOSITE SEVERITY SCORING ───────────────────────────────────────
#
# Each feature is normalised to [0,1], then flipped so that
# 1.0 always means MORE cognitively impaired.
# Scientific basis for each direction:
#
# Feature                  Direction   Rationale
# ─────────────────────────────────────────────────────────────────────────────
# silence_ratio            +1          More silence → more word-finding difficulty
# num_pauses               +1          More pauses → disrupted speech planning
# mean_pause_dur           +1          Longer pauses → greater cognitive load
# max_pause_dur            +1          Very long pauses → severe hesitation
# speech_rate_approx       -1          Slower speech → more impaired
# rms_cv                   +1          High energy variability → less fluent
# voiced_ratio             -1          Less voicing → more silence / impairment
# f0_range                 -1          Reduced pitch range → monotone (severe)
# f0_std                   -1          Reduced pitch variation → monotone (severe)
# ─────────────────────────────────────────────────────────────────────────────

feature_directions = {
    'prosodic_silence_ratio':       +1,
    'prosodic_num_pauses':          +1,
    'prosodic_mean_pause_dur':      +1,
    'prosodic_max_pause_dur':       +1,
    'prosodic_speech_rate_approx':  -1,
    'prosodic_rms_cv':              +1,
    'prosodic_voiced_ratio':        -1,
    'prosodic_f0_range':            -1,
    'prosodic_f0_std':              -1,
}

scored = patient_df[['patient_id']].copy()
component_cols = []

for feat, direction in feature_directions.items():
    col = patient_df[feat]
    normed = (col - col.min()) / (col.max() - col.min() + 1e-9)
    if direction == -1:
        normed = 1 - normed
    col_name = f'component_{feat.replace("prosodic_", "")}'
    scored[col_name] = normed.values
    component_cols.append(col_name)

# Weighted composite — pause features weighted slightly higher (stronger dementia signal)
weights = {
    'component_silence_ratio':      1.5,
    'component_num_pauses':         1.5,
    'component_mean_pause_dur':     1.5,
    'component_max_pause_dur':      1.0,
    'component_speech_rate_approx': 1.2,
    'component_rms_cv':             0.8,
    'component_voiced_ratio':       1.2,
    'component_f0_range':           1.0,
    'component_f0_std':             0.8,
}

total_weight = sum(weights.values())
weighted_sum = sum(
    scored[col] * weights[col]
    for col in component_cols
)
scored['severity_raw']   = weighted_sum / total_weight
scored['severity_score'] = (scored['severity_raw'] * 10).round(2)  # scale 0–10

# ─── STEP 4: CDR-PROXY ORDINAL BUCKETS ────────────────────────────────────────
# Maps continuous 0–10 score onto CDR-like stages:
#   0.5 = very mild  (score < 2.5)
#   1.0 = mild       (2.5 – 4.5)
#   2.0 = moderate   (4.5 – 6.5)
#   3.0 = severe     (> 6.5)
def to_cdr(s):
    if s < 2.5:  return 0.5
    elif s < 4.5: return 1.0
    elif s < 6.5: return 2.0
    else:          return 3.0

scored['cdr_proxy'] = scored['severity_score'].apply(to_cdr)

print("\n=== PATIENT SEVERITY SCORES ===")
print(scored[['patient_id', 'severity_score', 'cdr_proxy']]
      .sort_values('severity_score', ascending=False)
      .to_string(index=False))

print("\nCDR proxy distribution:")
print(scored['cdr_proxy'].value_counts().sort_index())

# ─── STEP 5: MERGE SCORES BACK TO FILE LEVEL ──────────────────────────────────
manifest_scored = ok.merge(
    scored[['patient_id', 'severity_score', 'cdr_proxy'] + component_cols],
    on='patient_id', how='left'
)

# ─── STEP 6: BUILD FEATURE MATRIX FROM MFCC FEATURES ─────────────────────────
# The MFCC features (240-dim) are stored per-file. We load them from the .npy files
# and stack into a matrix. If .npy files are unavailable, fall back to prosodic only.

print("\n=== BUILDING FEATURE MATRIX ===")

X_rows = []
valid_indices = []

for idx, row in manifest_scored.iterrows():
    feat_path = row['feature_file']
    try:
        data = np.load(feat_path, allow_pickle=True).item()
        mfcc = data['mfcc']           # shape: (240,)

        # Also append normalised prosodic features as extra dims
        prosodic_vals = np.array([row[c] for c in prosodic_cols], dtype=np.float32)

        combined = np.concatenate([mfcc, prosodic_vals])
        X_rows.append(combined)
        valid_indices.append(idx)
    except Exception as e:
        print(f"  [SKIP] {row['filename']} — {e}")

X_raw = np.array(X_rows, dtype=np.float32)
manifest_valid = manifest_scored.iloc[valid_indices].reset_index(drop=True)

n_mfcc   = 240
n_pros   = len(prosodic_cols)
feat_names = (
    [f'mfcc_{i}' for i in range(n_mfcc)] +
    [c.replace('prosodic_', '') for c in prosodic_cols]
)

print(f"Feature matrix shape: {X_raw.shape}")
print(f"  {n_mfcc} MFCC dims + {n_pros} prosodic dims = {n_mfcc + n_pros} total features")

# ─── STEP 7: HANDLE NaN / INF ─────────────────────────────────────────────────
nan_count = np.isnan(X_raw).sum()
inf_count = np.isinf(X_raw).sum()
print(f"\nNaN values  : {nan_count}")
print(f"Inf values  : {inf_count}")

if nan_count > 0 or inf_count > 0:
    col_means = np.nanmean(X_raw, axis=0)
    col_means = np.where(np.isnan(col_means), 0, col_means)
    nan_mask  = np.isnan(X_raw) | np.isinf(X_raw)
    X_raw[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    print("  → Replaced with column means.")

# ─── STEP 8: STANDARD NORMALISATION (Z-score) ─────────────────────────────────
# Why StandardScaler (not MinMax)?
#   MFCCs can have heavy tails and outliers. Z-score is more robust for
#   downstream models like SVM, MLP, and gradient boosting.
scaler = StandardScaler()
X_norm = scaler.fit_transform(X_raw)

print(f"\nNormalized matrix stats:")
print(f"  Mean (should be ~0): {X_norm.mean():.6f}")
print(f"  Std  (should be ~1): {X_norm.std():.6f}")
print(f"  Min : {X_norm.min():.3f}  Max: {X_norm.max():.3f}")

# ─── STEP 9: TARGET ARRAYS ────────────────────────────────────────────────────
y_severity = manifest_valid['severity_score'].values.astype(np.float32)
y_cdr      = manifest_valid['cdr_proxy'].values.astype(np.float32)

print(f"\nTarget arrays:")
print(f"  y_severity — shape: {y_severity.shape}, range: {y_severity.min():.2f}–{y_severity.max():.2f}")
print(f"  y_cdr      — shape: {y_cdr.shape}, unique: {np.unique(y_cdr)}")

# ─── STEP 10: SAVE ALL OUTPUTS ────────────────────────────────────────────────
manifest_scored.to_csv(OUTPUT_DIR / "manifest_scored.csv", index=False)
scored.to_csv(OUTPUT_DIR / "patient_scores.csv", index=False)
np.save(OUTPUT_DIR / "X_features.npy", X_norm)
np.save(OUTPUT_DIR / "y_severity.npy", y_severity)
np.save(OUTPUT_DIR / "y_cdr.npy",      y_cdr)

with open(OUTPUT_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open(OUTPUT_DIR / "feature_names.txt", "w") as f:
    f.write("\n".join(feat_names))

print(f"\n=== OUTPUTS SAVED TO {OUTPUT_DIR} ===")
print("  manifest_scored.csv   — full manifest with severity labels")
print("  patient_scores.csv    — per-patient scores + component breakdown")
print("  X_features.npy        — normalized feature matrix")
print("  y_severity.npy        — continuous severity target (0–10)")
print("  y_cdr.npy             — ordinal CDR-proxy target (0.5/1/2/3)")
print("  scaler.pkl            — fitted StandardScaler")
print("  feature_names.txt     — feature names for interpretability")

# ─── STEP 11: DIAGNOSTIC PLOTS ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Plot 1: Severity score distribution
axes[0].hist(scored['severity_score'], bins=20, color='#534AB7', edgecolor='white', linewidth=0.5)
axes[0].set_title('Severity score distribution')
axes[0].set_xlabel('Severity score (0–10)')
axes[0].set_ylabel('Number of patients')

# Plot 2: CDR proxy counts
cdr_counts = scored['cdr_proxy'].value_counts().sort_index()
bars = axes[1].bar(
    [f'CDR {v}' for v in cdr_counts.index],
    cdr_counts.values,
    color=['#1D9E75','#534AB7','#EF9F27','#D85A30'],
    edgecolor='white', linewidth=0.5
)
axes[1].set_title('CDR proxy class distribution')
axes[1].set_ylabel('Number of patients')
for bar, val in zip(bars, cdr_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(val), ha='center', va='bottom', fontsize=10)

# Plot 3: Feature correlation heatmap (component scores)
corr = scored[component_cols].corr()
sns.heatmap(corr, ax=axes[2], cmap='coolwarm', center=0,
            xticklabels=[c.replace('component_','') for c in component_cols],
            yticklabels=[c.replace('component_','') for c in component_cols],
            linewidths=0.3, annot=False)
axes[2].set_title('Component score correlations')
axes[2].tick_params(axis='x', rotation=45, labelsize=7)
axes[2].tick_params(axis='y', labelsize=7)

plt.tight_layout()
plot_path = OUTPUT_DIR / "severity_analysis.png"
plt.savefig(plot_path, dpi=120, bbox_inches='tight')
plt.close()
print(f"\nDiagnostic plot saved: {plot_path}")
print("\nDONE. Ready for train/val/test split and model training.")
