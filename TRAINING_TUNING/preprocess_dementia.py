"""
Dementia Speech Preprocessing Pipeline
=======================================
Directory structure expected:
    C:/Users/raman/Desktop/dementia/
        AbeBurrows/
            AbeBurrows_1.wav
            AbeBurrows_2.wav
            ...
        AileenHernandez/
            AileenHernandez_1.wav
        ...

Outputs (in ./output/ folder):
    manifest.csv          — one row per WAV file with metadata
    features/             — per-file .npy arrays (MFCCs + mel + prosodic)
    spectrograms/         — mel-spectrogram PNGs (optional, for inspection)

Requirements:
    pip install librosa soundfile numpy pandas scipy matplotlib tqdm
"""

import os
import wave
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATA_DIR   = Path(r"C:\Users\raman\Desktop\dementia")
OUTPUT_DIR = Path(r"C:\Users\raman\Desktop\dementia\output")
TARGET_SR  = 16000     # 16 kHz is standard for speech models
N_MFCC     = 40        # number of MFCC coefficients
N_MELS     = 128       # mel filterbanks for spectrogram
HOP_LENGTH = 512       # hop size for STFT
N_FFT      = 1024      # FFT window
SAVE_SPECTROGRAMS = False  # set True to save PNG spectrograms

# ─── SETUP OUTPUT DIRS ────────────────────────────────────────────────────────
(OUTPUT_DIR / "features").mkdir(parents=True, exist_ok=True)
if SAVE_SPECTROGRAMS:
    (OUTPUT_DIR / "spectrograms").mkdir(parents=True, exist_ok=True)


# ─── STAGE 1: DISCOVER WAV FILES ─────────────────────────────────────────────
def discover_wavs(data_dir: Path) -> list[dict]:
    """Recursively find all WAV files and build a manifest."""
    records = []
    for patient_dir in sorted(data_dir.iterdir()):
        if not patient_dir.is_dir() or patient_dir.name == "output":
            continue
        patient_id = patient_dir.name
        wav_files = sorted(patient_dir.glob("*.wav"))
        if not wav_files:
            print(f"  [WARN] No WAVs found for {patient_id}")
            continue
        for wav_path in wav_files:
            records.append({
                "patient_id": patient_id,
                "filename": wav_path.name,
                "filepath": str(wav_path),
                "sample_index": int(wav_path.stem.split("_")[-1]) if "_" in wav_path.stem else 0
            })
    print(f"[Stage 1] Found {len(records)} WAV files across "
          f"{len(set(r['patient_id'] for r in records))} patients.")
    return records


# ─── STAGE 2: AUDIO NORMALISATION (no librosa needed) ────────────────────────
def load_and_normalise_wav(filepath: str) -> tuple[np.ndarray, int]:
    """
    Load WAV, convert stereo→mono, and normalise to float32 [-1, 1].
    Uses only stdlib wave + numpy (no librosa required for this step).
    Returns (audio_float32, sample_rate).
    
    NOTE: for resampling to 16kHz, librosa.resample() is recommended.
    If librosa is not installed, this function returns the original sample rate
    and a warning is printed — install librosa to enable resampling.
    """
    with wave.open(filepath, 'rb') as wf:
        sr          = wf.getframerate()
        channels    = wf.getnchannels()
        sampwidth   = wf.getsampwidth()
        n_frames    = wf.getnframes()
        raw         = wf.readframes(n_frames)

    # Parse raw bytes → int16 numpy array
    dtype = np.int16 if sampwidth == 2 else np.int32
    audio = np.frombuffer(raw, dtype=dtype)

    # Stereo → mono (average channels)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    # Normalise to float32 [-1, 1]
    audio = audio.astype(np.float32) / np.iinfo(dtype).max

    # Resample to TARGET_SR if needed
    if sr != TARGET_SR:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
            sr = TARGET_SR
        except ImportError:
            print(f"  [WARN] librosa not installed — keeping original sr={sr}. "
                  "Run: pip install librosa")

    return audio, sr


# ─── STAGE 3: VAD + SILENCE TRIM ─────────────────────────────────────────────
def trim_silence(audio: np.ndarray, sr: int,
                 top_db: float = 30.0) -> tuple[np.ndarray, float, float]:
    """
    Remove leading/trailing silence using energy thresholding.
    Returns (trimmed_audio, trimmed_duration_sec, original_duration_sec).
    Falls back to full audio if librosa is unavailable.
    """
    original_duration = len(audio) / sr
    try:
        import librosa
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    except ImportError:
        # Simple fallback: RMS energy-based trim
        frame_length = int(sr * 0.025)  # 25ms frames
        hop = int(sr * 0.010)           # 10ms hop
        rms = np.array([
            np.sqrt(np.mean(audio[i:i+frame_length]**2))
            for i in range(0, len(audio) - frame_length, hop)
        ])
        threshold = rms.max() * 10 ** (-top_db / 20)
        voiced_frames = np.where(rms > threshold)[0]
        if len(voiced_frames) == 0:
            trimmed = audio
        else:
            start = voiced_frames[0] * hop
            end   = min(voiced_frames[-1] * hop + frame_length, len(audio))
            trimmed = audio[start:end]

    trimmed_duration = len(trimmed) / sr
    return trimmed, trimmed_duration, original_duration


# ─── STAGE 4a: MFCCs ─────────────────────────────────────────────────────────
def extract_mfccs(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract MFCCs + delta + delta-delta.
    Shape: (N_MFCC * 3, time_frames)  →  then take mean over time → (N_MFCC*3,)
    """
    try:
        import librosa
        mfcc      = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC,
                                          n_fft=N_FFT, hop_length=HOP_LENGTH)
        delta     = librosa.feature.delta(mfcc)
        delta2    = librosa.feature.delta(mfcc, order=2)
        combined  = np.vstack([mfcc, delta, delta2])      # (N_MFCC*3, frames)
        # Summary statistics: mean + std per coefficient
        features = np.concatenate([combined.mean(axis=1), combined.std(axis=1)])
        return features   # shape: (N_MFCC * 3 * 2,) = (240,) by default
    except ImportError:
        # Minimal fallback using scipy
        from scipy.fft import dct
        # Very basic MFCC approximation (not production quality)
        frame_len = N_FFT
        hop = HOP_LENGTH
        frames = np.array([
            audio[i:i+frame_len] * np.hanning(frame_len)
            for i in range(0, len(audio) - frame_len, hop)
        ])
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        log_power = np.log(power + 1e-9)
        mfcc_basic = dct(log_power, axis=1)[:, 1:N_MFCC+1]
        return np.concatenate([mfcc_basic.mean(axis=0), mfcc_basic.std(axis=0)])


# ─── STAGE 4b: MEL SPECTROGRAM ────────────────────────────────────────────────
def extract_mel_spectrogram(audio: np.ndarray, sr: int,
                             save_path: str = None) -> np.ndarray:
    """
    Extract log mel spectrogram. Returns (N_MELS, time_frames) array.
    If save_path is given, also saves a PNG.
    """
    try:
        import librosa
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS,
                                              n_fft=N_FFT, hop_length=HOP_LENGTH)
        log_mel = librosa.power_to_db(mel, ref=np.max)

        if save_path and SAVE_SPECTROGRAMS:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 3))
            librosa.display.specshow(log_mel, sr=sr, hop_length=HOP_LENGTH,
                                     x_axis="time", y_axis="mel", ax=ax)
            ax.set_title(Path(save_path).stem)
            plt.tight_layout()
            plt.savefig(save_path, dpi=80)
            plt.close()
        return log_mel
    except ImportError:
        # Fallback: raw power spectrogram frames
        frame_len = N_FFT
        hop = HOP_LENGTH
        frames = np.array([
            audio[i:i+frame_len]
            for i in range(0, len(audio) - frame_len, hop)
        ])
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        return power.T  # (freq_bins, frames)


# ─── STAGE 4c: PROSODIC FEATURES ─────────────────────────────────────────────
def extract_prosodic_features(audio: np.ndarray, sr: int) -> dict:
    """
    Extract prosodic and disfluency-related features important for dementia detection.
    These capture:
      - Speech rate (syllables/sec approximation)
      - Pause duration and frequency
      - Pitch statistics
      - Energy variation
    """
    features = {}
    duration = len(audio) / sr

    # Energy-based pause detection
    frame_len = int(sr * 0.025)  # 25ms
    hop       = int(sr * 0.010)  # 10ms
    rms_frames = np.array([
        np.sqrt(np.mean(audio[i:i+frame_len]**2))
        for i in range(0, len(audio) - frame_len, hop)
    ])
    threshold = rms_frames.max() * 0.05  # 5% of max = silence

    # Detect silence vs speech frames
    is_silence = rms_frames < threshold
    transitions = np.diff(is_silence.astype(int))
    pause_starts = np.where(transitions == 1)[0]
    pause_ends   = np.where(transitions == -1)[0]
    min_len = len(min(pause_starts, pause_ends, key=len)) if len(pause_starts) and len(pause_ends) else 0
    pause_durations = ((pause_ends[:min_len] - pause_starts[:min_len]) * 0.010)
    pause_durations = pause_durations[pause_durations > 0.2]  # > 200ms = real pause

    features["duration_sec"]       = round(duration, 3)
    features["silence_ratio"]      = round(float(is_silence.mean()), 4)
    features["num_pauses"]         = int(len(pause_durations))
    features["mean_pause_dur"]     = round(float(pause_durations.mean()), 4) if len(pause_durations) else 0.0
    features["max_pause_dur"]      = round(float(pause_durations.max()), 4)  if len(pause_durations) else 0.0
    features["speech_rate_approx"] = round(float((1 - is_silence.mean()) / duration), 4)

    # Energy statistics
    features["rms_mean"] = round(float(rms_frames.mean()), 6)
    features["rms_std"]  = round(float(rms_frames.std()), 6)
    features["rms_cv"]   = round(float(rms_frames.std() / (rms_frames.mean() + 1e-9)), 4)

    # Zero-crossing rate (correlates with consonant density / articulation rate)
    zcr = np.array([
        np.sum(np.abs(np.diff(np.sign(audio[i:i+frame_len])))) / (2 * frame_len)
        for i in range(0, len(audio) - frame_len, hop)
    ])
    features["zcr_mean"] = round(float(zcr.mean()), 6)
    features["zcr_std"]  = round(float(zcr.std()), 6)

    # Pitch (F0) via autocorrelation — important for detecting monotone speech
    try:
        import librosa
        f0, _, _ = librosa.pyin(audio, fmin=70, fmax=400, sr=sr,
                                 hop_length=HOP_LENGTH)
        voiced_f0 = f0[~np.isnan(f0)]
        features["f0_mean"]        = round(float(voiced_f0.mean()), 2)  if len(voiced_f0) else 0.0
        features["f0_std"]         = round(float(voiced_f0.std()), 2)   if len(voiced_f0) else 0.0
        features["f0_range"]       = round(float(voiced_f0.ptp()), 2)   if len(voiced_f0) else 0.0
        features["voiced_ratio"]   = round(float(len(voiced_f0) / (len(f0) + 1e-9)), 4)
    except ImportError:
        features["f0_mean"] = features["f0_std"] = features["f0_range"] = features["voiced_ratio"] = None

    return features


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────
def run_pipeline():
    print("=" * 60)
    print("  Dementia Speech Preprocessing Pipeline")
    print("=" * 60)

    # Stage 1: Discover
    records = discover_wavs(DATA_DIR)
    if not records:
        print("[ERROR] No WAV files found. Check DATA_DIR path.")
        return

    manifest_rows = []
    errors = []

    for rec in tqdm(records, desc="Processing"):
        patient_id   = rec["patient_id"]
        filepath     = rec["filepath"]
        base_name    = Path(filepath).stem

        try:
            # Stage 2: Load + normalise
            audio, sr = load_and_normalise_wav(filepath)

            # Stage 3: VAD + silence trim
            audio_trimmed, dur_trimmed, dur_original = trim_silence(audio, sr)

            # Stage 4a: MFCCs
            mfcc_feats = extract_mfccs(audio_trimmed, sr)

            # Stage 4b: Mel spectrogram
            spec_path = str(OUTPUT_DIR / "spectrograms" / f"{base_name}.png") \
                        if SAVE_SPECTROGRAMS else None
            mel_spec  = extract_mel_spectrogram(audio_trimmed, sr, save_path=spec_path)

            # Stage 4c: Prosodic
            prosodic  = extract_prosodic_features(audio_trimmed, sr)

            # Save feature arrays
            feat_path = OUTPUT_DIR / "features" / f"{base_name}.npy"
            np.save(str(feat_path), {
                "mfcc":        mfcc_feats,
                "mel_spec":    mel_spec,
                "prosodic":    prosodic,
            })

            row = {
                "patient_id":       patient_id,
                "filename":         rec["filename"],
                "filepath":         filepath,
                "sample_rate":      sr,
                "duration_original": round(dur_original, 3),
                "duration_trimmed": round(dur_trimmed, 3),
                "mfcc_dim":         mfcc_feats.shape[0],
                "mel_shape":        str(mel_spec.shape),
                "feature_file":     str(feat_path),
                "status":           "ok",
                **{f"prosodic_{k}": v for k, v in prosodic.items()}
            }
            manifest_rows.append(row)

        except Exception as e:
            errors.append({"filepath": filepath, "error": str(e)})
            manifest_rows.append({
                "patient_id": patient_id,
                "filename": rec["filename"],
                "filepath": filepath,
                "status": f"error: {e}"
            })

    # Save manifest
    df = pd.DataFrame(manifest_rows)
    manifest_path = OUTPUT_DIR / "manifest.csv"
    df.to_csv(manifest_path, index=False)

    # Summary
    print("\n" + "=" * 60)
    print(f"  Done. Results saved to: {OUTPUT_DIR}")
    print(f"  Total files processed : {len(records)}")
    print(f"  Successful            : {len([r for r in manifest_rows if r.get('status') == 'ok'])}")
    print(f"  Errors                : {len(errors)}")
    print(f"  Manifest              : {manifest_path}")
    if errors:
        print("\n  Errors:")
        for e in errors:
            print(f"    {e['filepath']} — {e['error']}")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
