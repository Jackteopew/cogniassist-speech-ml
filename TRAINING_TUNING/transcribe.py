"""
Fix 2: Handle spaces in folder names for Whisper
=================================================
The issue: paths like "C:\\...\\Abe Burrows\\AbeBurrows_5.wav"
have spaces that Whisper's ffmpeg backend can't handle.

Solution: Load audio with librosa first, pass numpy array to Whisper.
This bypasses the file path issue entirely.

Run:
    python fix_spaces_transcribe.py
"""

import re, json, time, pickle
import numpy as np
import pandas as pd
from pathlib import Path

OUTPUT_DIR  = Path(r"C:\Users\raman\Desktop\dementia\output")
DATASET_DIR = Path(r"C:\Users\raman\Desktop\dementia\dataset")
TRANSCRIPTS = OUTPUT_DIR / "transcripts"
TRANSCRIPTS.mkdir(exist_ok=True)

WHISPER_MODEL = "base"
RANDOM_SEED   = 42

FILLER_WORDS = {
    "uh","um","uhh","umm","hmm","erm","err","ah","oh","like",
    "you know","i mean","sort of","kind of","basically","literally",
    "actually","right","well","so"
}

# ─── LOAD MANIFEST ────────────────────────────────────────────────────────────
manifest = pd.read_csv(OUTPUT_DIR / "manifest_scored.csv")
manifest = manifest[manifest["status"] == "ok"].reset_index(drop=True)

# Re-repair paths in case they need updating
all_wavs    = list(DATASET_DIR.rglob("*.wav"))
wav_lookup  = {w.name: w for w in all_wavs}
for i, row in manifest.iterrows():
    if row["filename"] in wav_lookup:
        manifest.at[i, "filepath"] = str(wav_lookup[row["filename"]])
manifest.to_csv(OUTPUT_DIR / "manifest_scored.csv", index=False)

# ─── QUICK PATH TEST ──────────────────────────────────────────────────────────
print("Path test:")
test_path = Path(manifest["filepath"].iloc[0])
print(f"  Path   : {test_path}")
print(f"  Exists : {test_path.exists()}")
print(f"  Has space in path: {' ' in str(test_path)}")

# ─── LOAD WHISPER ─────────────────────────────────────────────────────────────
print(f"\nLoading Whisper '{WHISPER_MODEL}'...")
import whisper
wmodel = whisper.load_model(WHISPER_MODEL)
print("Ready.\n")

# ─── LINGUISTIC FEATURES ──────────────────────────────────────────────────────
def extract_linguistic_features(transcript: str, duration_sec: float) -> dict:
    text  = transcript.lower().strip()
    words = re.findall(r'\b\w+\b', text)
    sents = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
    n_words = len(words)
    n_sents = max(len(sents), 1)

    filler_count    = sum(1 for w in words if w in FILLER_WORDS)
    unique_words    = len(set(words))
    repeats         = sum(1 for i in range(1, len(words)) if words[i] == words[i-1])
    sent_lengths    = [len(re.findall(r'\b\w+\b', s)) for s in sents]
    noun_proxy      = sum(1 for w in words if w.endswith(('tion','ness','ment','er','or')))
    verb_proxy      = sum(1 for w in words if w.endswith(('ed','ing','ize','ify','ate')))
    pronouns        = {'i','me','my','mine','we','us','our','you','your',
                       'he','she','it','they','them','their','this','that'}
    pronoun_count   = sum(1 for w in words if w in pronouns)
    incomplete      = sum(1 for l in sent_lengths if l < 3)

    return {
        "ling_filler_rate":     round(filler_count   / max(n_words, 1), 4),
        "ling_ttr":             round(unique_words    / max(n_words, 1), 4),
        "ling_wpm":             round((n_words / max(duration_sec, 1)) * 60, 2),
        "ling_repetition_rate": round(repeats         / max(n_words, 1), 4),
        "ling_avg_sent_len":    round(np.mean(sent_lengths) if sent_lengths else 0, 2),
        "ling_noun_verb_ratio": round(noun_proxy      / max(verb_proxy, 1), 4),
        "ling_incomplete_rate": round(incomplete      / max(n_sents, 1), 4),
        "ling_pronoun_rate":    round(pronoun_count   / max(n_words, 1), 4),
    }

# ─── TRANSCRIBE USING AUDIO ARRAY (bypasses path spaces issue) ────────────────
print("Starting transcription (loading audio via librosa to bypass path issue)...\n")
import librosa

results, errors = [], []

for i, row in manifest.iterrows():
    wav_path  = row["filepath"]
    base_name = Path(wav_path).stem
    cache     = TRANSCRIPTS / f"{base_name}.json"

    # Resume: load from cache if exists
    if cache.exists():
        with open(cache) as f:
            results.append(json.load(f))
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(manifest)}] cached: {base_name}")
        continue

    if not Path(wav_path).exists():
        errors.append({"filename": row["filename"], "error": "file not found"})
        print(f"  [{i+1}/{len(manifest)}] MISSING: {wav_path}")
        continue

    try:
        t0 = time.time()

        # KEY FIX: load audio as numpy array, pass directly to Whisper
        # This avoids Whisper's internal ffmpeg path handling entirely
        audio, sr = librosa.load(wav_path, sr=16000, mono=True)

        # Whisper expects float32 numpy array at 16kHz
        audio = audio.astype(np.float32)

        result     = wmodel.transcribe(audio, language="en", fp16=False)
        elapsed    = time.time() - t0
        transcript = result["text"].strip()

        duration = row.get("duration_trimmed", row.get("duration_original", 60))
        ling     = extract_linguistic_features(transcript, duration)

        record = {
            "patient_id":   row["patient_id"],
            "filename":     row["filename"],
            "filepath":     wav_path,
            "transcript":   transcript,
            "whisper_time": round(elapsed, 1),
            **ling
        }

        with open(cache, "w") as f:
            json.dump(record, f, indent=2)

        results.append(record)
        print(f"  [{i+1}/{len(manifest)}] {base_name} ({elapsed:.0f}s) "
              f"| words:{len(transcript.split())} "
              f"| filler:{ling['ling_filler_rate']:.3f} "
              f"| TTR:{ling['ling_ttr']:.3f}")

    except Exception as e:
        errors.append({"filename": row["filename"], "error": str(e)})
        print(f"  [{i+1}/{len(manifest)}] ERROR: {base_name} — {e}")

print(f"\nTranscription done.  Success:{len(results)}  Errors:{len(errors)}")

if len(results) == 0:
    print("Still failing — paste the error above for further diagnosis.")
    exit(1)

# ─── BUILD COMBINED FEATURES ──────────────────────────────────────────────────
print("\n=== Building combined feature matrix ===")
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from itertools import product

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "transcripts_features.csv", index=False)

X_acoustic     = np.load(OUTPUT_DIR / "X_features.npy")
y              = np.load(OUTPUT_DIR / "y_severity.npy")
ling_cols      = [c for c in results_df.columns if c.startswith("ling_")]
results_lookup = {r["filename"]: r for r in results}

X_ling_rows, valid_idx = [], []
for i, row in manifest.iterrows():
    if row["filename"] in results_lookup:
        rec = results_lookup[row["filename"]]
        X_ling_rows.append([rec[c] for c in ling_cols])
        valid_idx.append(i)

print(f"Files with transcripts: {len(valid_idx)} / {len(manifest)}")

X_ling       = np.array(X_ling_rows, dtype=np.float32)
X_acoustic_v = X_acoustic[valid_idx]
y_v          = y[valid_idx]
groups_v     = manifest["patient_id"].values[valid_idx]

# Fix NaN/Inf
nan_mask = np.isnan(X_ling) | np.isinf(X_ling)
if nan_mask.sum() > 0:
    col_means = np.nanmean(X_ling, axis=0)
    col_means = np.where(np.isnan(col_means), 0, col_means)
    X_ling[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

ling_scaler = StandardScaler()
X_ling_norm = ling_scaler.fit_transform(X_ling)
X_combined  = np.hstack([X_acoustic_v, X_ling_norm])

print(f"Combined matrix: {X_combined.shape}  "
      f"({X_acoustic_v.shape[1]} acoustic + {X_ling_norm.shape[1]} linguistic)")

np.save(OUTPUT_DIR / "X_features_whisper.npy", X_combined)
np.save(OUTPUT_DIR / "y_severity_whisper.npy",  y_v)

feat_names_old = open(OUTPUT_DIR / "feature_names.txt").read().splitlines()
feat_names_new = feat_names_old + ling_cols
with open(OUTPUT_DIR / "feature_names_whisper.txt", "w") as f:
    f.write("\n".join(feat_names_new))
with open(OUTPUT_DIR / "models" / "ling_scaler.pkl", "wb") as f:
    pickle.dump(ling_scaler, f)

# ─── RETRAIN XGBOOST ──────────────────────────────────────────────────────────
print("\n=== Retraining XGBoost with Whisper features ===")

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
tv_idx, te_idx = next(gss.split(X_combined, y_v, groups=groups_v))
X_tv, y_tv = X_combined[tv_idx], y_v[tv_idx]
X_te, y_te = X_combined[te_idx], y_v[te_idx]
g_tv       = groups_v[tv_idx]

param_grid = {
    "max_depth":        [3, 4],
    "learning_rate":    [0.03, 0.05, 0.1],
    "n_estimators":     [150, 200, 300],
    "subsample":        [0.7, 0.9],
    "colsample_bytree": [0.6, 0.8],
    "reg_alpha":        [0.1, 0.5],
    "min_child_weight": [1, 3],
}
keys, combos = list(param_grid.keys()), list(product(*param_grid.values()))
gkf = GroupKFold(n_splits=5)

print(f"Tuning {len(combos)} combos × 5-fold CV...")
best_mae, best_par = float("inf"), None

for combo in combos:
    params    = dict(zip(keys, combo))
    fold_maes = []
    for fi, vi in gkf.split(X_tv, y_tv, groups=g_tv):
        m = XGBRegressor(**params, random_state=RANDOM_SEED, verbosity=0)
        m.fit(X_tv[fi], y_tv[fi], verbose=False)
        fold_maes.append(mean_absolute_error(y_tv[vi], m.predict(X_tv[vi])))
    if np.mean(fold_maes) < best_mae:
        best_mae = np.mean(fold_maes)
        best_par = params

final = XGBRegressor(**best_par, random_state=RANDOM_SEED, verbosity=0)
final.fit(X_tv, y_tv, verbose=False)

preds   = final.predict(X_te)
te_mae  = mean_absolute_error(y_te, preds)
te_rmse = np.sqrt(mean_squared_error(y_te, preds))
te_r2   = r2_score(y_te, preds)

print(f"\n{'='*45}")
print(f"  FINAL RESULTS — XGBoost + Whisper")
print(f"{'='*45}")
print(f"             Before    After")
print(f"  MAE        0.551  →  {te_mae:.3f}")
print(f"  RMSE       0.709  →  {te_rmse:.3f}")
print(f"  R²         0.466  →  {te_r2:.3f}")
print(f"  MAE  change: {0.551-te_mae:+.3f}")
print(f"  R²   change: {te_r2-0.466:+.3f}")
print(f"{'='*45}")

with open(OUTPUT_DIR / "models" / "xgb_whisper.pkl", "wb") as f:
    pickle.dump({"name": "XGBoost_whisper", "model": final, "params": best_par}, f)

imp    = final.feature_importances_
top_i  = np.argsort(imp)[::-1][:15]
print(f"\nTop 15 features:")
for idx in top_i:
    name   = feat_names_new[idx] if idx < len(feat_names_new) else f"feat_{idx}"
    marker = " <<< WHISPER" if name.startswith("ling_") else ""
    print(f"  {name:<35} {imp[idx]:.4f}{marker}")

print(f"\nDone! Outputs saved to {OUTPUT_DIR}")