# CogniAssist — Speech-Based Cognitive Assessment (ML Pipeline)

Machine-learning pipeline behind **CogniAssist**, a final-year project exploring whether
short speech recordings can be used to estimate cognitive-decline severity. The pipeline turns
raw audio into acoustic, prosodic, and linguistic features, derives a severity score, and trains
regression models to predict it — with careful attention to patient-level data leakage.

> This repository contains **code only**. No audio, transcripts, or patient scores are included:
> the project uses sensitive speech data, which is kept entirely off the repo (see `.gitignore`).

---

## What it does

```
🎙️ speech (.wav)
     │
     ├─▶ acoustic features   — 40 MFCCs (+Δ, +ΔΔ), mel-spectrograms
     ├─▶ prosodic features   — pauses, silence ratio, speech rate, pitch (F0), energy
     └─▶ linguistic features — transcribed locally with Whisper, then filler/hesitation cues
                     │
                     ▼
         composite severity score (0–10)  +  CDR-proxy stage (0.5 / 1 / 2 / 3)
                     │
                     ▼
     regression models (Ridge → Random Forest → XGBoost) predict severity
```

---

## Results

On a held-out **test set of 130 recordings across 83 speakers**, the tuned model reached:

| Metric | Value |
|---|---|
| MAE | **0.571** |
| RMSE | **0.709** |
| R² | **0.501** |

Pause- and hesitation-related prosodic features were among the strongest predictors — consistent
with the clinical literature on word-finding difficulty in cognitive decline.

---

## Why this pipeline is careful about leakage

Each speaker contributes 1–3 recordings. A naive random split could put the *same speaker* in both
train and test, letting a model memorise a voice instead of learning generalizable markers. The
training script uses **`GroupShuffleSplit` on `patient_id`** for a 70/15/15 split and asserts that
**no speaker appears in more than one split** — the run fails loudly if leakage is ever introduced.

```python
assert len(set(groups_train) & set(groups_test)) == 0, "LEAK: train/test share patients!"
```

---

## Honest note on the labels

There is no ground-truth clinical rating in this dataset, so severity is a **transparent composite
proxy**: nine prosodic features, each normalised and oriented so that higher = more impaired
(with documented clinical rationale), combined with weights that favour pause-related cues, then
scaled 0–10 and bucketed into CDR-like stages. This is a **heuristic, not a clinically validated
label**, and the score shares inputs with the model's features — so results should be read as a
methodology demonstration, not a diagnostic claim. Replacing the proxy with real clinical ratings
(e.g. MMSE/CDR) is the clear next step.

---

## Privacy by design

Transcription runs on a **local Whisper model** — audio never leaves the machine and is never sent
to a third-party API. This matters for medical speech data and is a deliberate design choice.

---

## Pipeline scripts (run in order)

| # | Script | Role |
|---|---|---|
| 1 | `preprocess_dementia.py` | Discover WAVs, normalise/resample audio, trim silence, extract MFCC + mel + prosodic features |
| 2 | `transcribe.py` | Local Whisper transcription + filler/hesitation linguistic features |
| 3 | `severity_and_normalize.py` | Composite severity scoring, CDR-proxy buckets, StandardScaler normalisation, build feature matrix |
| 4 | `train_severity_model.py` | Patient-level split (leakage-guarded), train Ridge / Random Forest / XGBoost, evaluate |
| 5 | `tune_xgboost.py` | Hyperparameter tuning for the XGBoost model |
| 6 | `wisper_integration.py` | Fuse linguistic (Whisper) features with acoustic features, re-weighted |
| — | `model.py`, `verify.py` | Final model definition and verification / sanity checks |

---

## Running it

```bash
pip install librosa soundfile numpy pandas scipy scikit-learn xgboost openai-whisper matplotlib seaborn tqdm

# point the DATA_DIR paths in the scripts at your local dataset, then:
python preprocess_dementia.py
python transcribe.py
python severity_and_normalize.py
python train_severity_model.py
python tune_xgboost.py
```

> Update the hardcoded `DATA_DIR` / `OUTPUT_DIR` paths at the top of each script to your own
> machine before running.

---

## Tech stack

Python · scikit-learn · XGBoost · librosa · Whisper (local) · pandas · NumPy · Matplotlib / Seaborn

---

## Possible next steps

- Replace the proxy severity score with real clinical labels (MMSE / CDR).
- Add healthy-control speech for a proper impaired-vs-control classification task.
- Speaker-independent cross-validation (GroupKFold) for tighter confidence intervals.
