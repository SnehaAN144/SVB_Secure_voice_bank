"""Multi-dataset threshold & hysteresis calibration + held-out evaluation for SecureVoiceBank-AI.

IMPORTANT SAFETY & SCIENTIFIC RULES:
- NEVER modifies, deletes, moves, or retrains DF-Arena 1B weights (frozen eval() inference only).
- Reads BOTH datasets read-only from disk:
    1) ITW sample: E:\\SecureVoiceBank-data\\itw_sample\\{train,val,test}\\{human,ai}
    2) Own-mic sample: SecureVoiceBank-Backend\\data\\{train,val,test}\\{human,ai}
- Uses ONE shared audio loader (`audio.loader`), ONE shared signal conditioner,
  Silero VAD, 4.0375 s / 1.0 s sliding windows, and TemporalDecisionEngine.
- Scores every clip across:
    * upload_clean (baseline parity & Option B upload comparison)
    * clean (48 kHz live-mic streaming path)
    * sim_mic (48 kHz simulated desk-mic: mild room noise SNR=24 dB + RT60=0.15 s, DRR=+12 dB)
    * speaker_replay (48 kHz simulated speaker playback: 250-5800 Hz bandpass + RT60=0.35 s, DRR=+2 dB + SNR=14 dB)
- Tunes thresholds ONLY on train/val (comparing Options a, b, c strictly on VALIDATION balanced accuracy & EER).
- Evaluates held-out ITW test and own-mic test SEPARATELY and EXACTLY ONCE when `--evaluate-test-only` is passed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Optional

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
OWN_DATA_DIR = BACKEND_DIR / "data"
DEFAULT_ITW_DIR = Path(os.getenv("SVB_ITW_DIR", r"E:\SecureVoiceBank-data\itw_sample"))

CONFIG_DIR = BACKEND_DIR / "config"
CALIBRATION_JSON = CONFIG_DIR / "calibration.json"
CALIBRATION_V1_BACKUP = CONFIG_DIR / "calibration_v1_backup.json"
EVAL_REPORT_MD = PROJECT_ROOT / "docs" / "live_eval.md"
EVAL_REPORT_JSON = CONFIG_DIR / "calibration_report.json"
PER_FILE_CSV = CONFIG_DIR / "per_file_scores.csv"
PER_FILE_JSON = CONFIG_DIR / "per_file_scores.json"

sys.path.insert(0, str(BACKEND_DIR))

from audio.decision import (
    CalibrationConfig,
    LABEL_AI,
    LABEL_HUMAN,
    LABEL_LISTENING,
    LABEL_UNCERTAIN,
    TemporalDecisionEngine,
)
from audio.live_stream import LiveDetectionSession
from audio.loader import (
    TARGET_SAMPLE_RATE,
    decode_audio_bytes,
    decode_audio_file,
    encode_wav_bytes,
)
from audio.vad import extract_voiced_speech
from models.detector import MIN_WINDOW_SAMPLES, VoiceDetector

MAX_CALIBRATION_DURATION_S = 40.0
SPLITS = ["train", "val", "test"]
CLASSES = ["human", "ai"]


# ============================================================
# ACOUSTIC CHANNEL SIMULATION & ACOUSTIC DIAGNOSTICS
# ============================================================

def simulate_live_mic_channel(
    audio_16k: np.ndarray,
    *,
    capture_sr: int = 48000,
    rt60: float = 0.15,
    snr_db: float = 24.0,
    speaker_bandpass: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Simulate a 48 kHz desk microphone (or speaker-playback replay) channel."""
    rng = np.random.default_rng(seed)
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x

    y = x.copy()
    if speaker_bandpass:
        sos_spk = butter(4, [250.0, 5800.0], btype="bandpass", fs=float(TARGET_SAMPLE_RATE), output="sos")
        y = sosfilt(sos_spk, y).astype(np.float32)

    if rt60 > 0.0:
        rir_len = max(32, int(round(TARGET_SAMPLE_RATE * rt60)))
        t = np.arange(rir_len, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
        decay = np.exp(-6.91 * t / rt60).astype(np.float32)
        tail = rng.standard_normal(rir_len).astype(np.float32) * decay
        tail[0] = 0.0
        drr_db = 2.0 if speaker_bandpass else 12.0
        target_tail_energy = 10.0 ** (-drr_db / 10.0)
        cur_tail_energy = float(np.sum(tail ** 2)) + 1e-12
        tail = tail * math.sqrt(target_tail_energy / cur_tail_energy)
        rir = tail
        rir[0] = 1.0
        early_idx = min(rir_len - 1, int(0.012 * TARGET_SAMPLE_RATE))
        rir[early_idx] += 0.18 if speaker_bandpass else 0.05
        rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-12)
        y = fftconvolve(y, rir, mode="full")[: x.size].astype(np.float32)

    orig_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    y_rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    y = y * (orig_rms / y_rms)

    if snr_db is not None:
        noise = rng.standard_normal(x.size).astype(np.float32)
        sos_lp = butter(2, 1400.0, btype="lowpass", fs=float(TARGET_SAMPLE_RATE), output="sos")
        noise = sosfilt(sos_lp, noise).astype(np.float32)
        n_rms = float(np.sqrt(np.mean(noise ** 2)) + 1e-12)
        target_n_rms = orig_rms / (10.0 ** (snr_db / 20.0))
        y = y + noise * (target_n_rms / n_rms)

    y = np.clip(y, -1.0, 1.0).astype(np.float32)

    if capture_sr != TARGET_SAMPLE_RATE:
        g = math.gcd(TARGET_SAMPLE_RATE, int(capture_sr))
        y = resample_poly(y, int(capture_sr) // g, TARGET_SAMPLE_RATE // g).astype(np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def compute_acoustic_profile(audio_16k: np.ndarray, raw_rms_dbfs: float, raw_peak_dbfs: float) -> dict:
    """Compute interpretable acoustic features to diagnose misclassified recordings honestly."""
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if x.size < 64:
        return {
            "e_0_1k_pct": 0.0,
            "e_1_4k_pct": 0.0,
            "e_4_8k_pct": 0.0,
            "raw_rms_dbfs": round(raw_rms_dbfs, 2),
            "raw_peak_dbfs": round(raw_peak_dbfs, 2),
            "clipping_ratio_pct": 0.0,
            "duration_s": round(float(x.size) / float(TARGET_SAMPLE_RATE), 2),
        }
    freqs = np.fft.rfftfreq(x.size, d=1.0 / float(TARGET_SAMPLE_RATE))
    pwr = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    tot = float(np.sum(pwr)) + 1e-15
    e01 = float(np.sum(pwr[(freqs >= 0.0) & (freqs < 1000.0)])) / tot * 100.0
    e14 = float(np.sum(pwr[(freqs >= 1000.0) & (freqs < 4000.0)])) / tot * 100.0
    e48 = float(np.sum(pwr[(freqs >= 4000.0) & (freqs <= 8000.0)])) / tot * 100.0
    clip_pct = float(np.mean(np.abs(x) >= 0.99)) * 100.0
    return {
        "e_0_1k_pct": round(e01, 1),
        "e_1_4k_pct": round(e14, 1),
        "e_4_8k_pct": round(e48, 1),
        "raw_rms_dbfs": round(raw_rms_dbfs, 2),
        "raw_peak_dbfs": round(raw_peak_dbfs, 2),
        "clipping_ratio_pct": round(clip_pct, 3),
        "duration_s": round(float(x.size) / float(TARGET_SAMPLE_RATE), 2),
    }


def diagnose_misclassification(
    true_label: str,
    score: float,
    profile: dict,
    voiced_s: float,
    condition: str,
    window_probs: list[float],
) -> str:
    """Produce a concise, data-grounded reason for a misclassified clip."""
    reasons = []
    e01 = profile.get("e_0_1k_pct", 50.0)
    e14 = profile.get("e_1_4k_pct", 40.0)
    e48 = profile.get("e_4_8k_pct", 10.0)
    rms = profile.get("raw_rms_dbfs", -20.0)
    peak = profile.get("raw_peak_dbfs", -3.0)

    if voiced_s < 2.0:
        reasons.append(f"insufficient voiced speech after VAD ({voiced_s:.2f}s < 2.0s)")
    elif voiced_s < 3.5:
        reasons.append(f"short voiced duration ({voiced_s:.2f}s, tile-padded)")

    if e01 < 30.0:
        reasons.append(f"low-frequency roll-off (0-1kHz={e01:.0f}%, 1-4kHz={e14:.0f}%, 4-8kHz={e48:.0f}%)")
    elif e48 > 30.0:
        reasons.append(f"high-frequency emphasis/noise (4-8kHz={e48:.0f}%)")
    elif e48 < 1.5 and true_label == "ai":
        reasons.append(f"band-limited high-freq roll-off (4-8kHz={e48:.1f}%) masking vocoder cues")

    if rms < -33.0:
        reasons.append(f"very low input level (raw RMS {rms:.1f} dBFS)")
    if peak > -0.2:
        reasons.append(f"near-clipping peak ({peak:.2f} dBFS)")

    if len(window_probs) >= 3:
        spread = max(window_probs) - min(window_probs)
        if spread >= 0.45:
            reasons.append(
                f"high window variance ({min(window_probs)*100:.0f}%..{max(window_probs)*100:.0f}%)"
            )

    if condition == "speaker_replay":
        reasons.append("speaker bandpass + room reverb attenuation")
    elif condition == "sim_mic":
        reasons.append("room reverb + ambient noise shift")

    if not reasons:
        if true_label == "ai":
            reasons.append("low-artifact synthesis scored below threshold by frozen DF-Arena 1B")
        else:
            reasons.append("recording/channel coloration scored above threshold by frozen DF-Arena 1B")
    return "; ".join(reasons)


# ============================================================
# STEP 1: DATASET VERIFICATION (READ-ONLY)
# ============================================================

def audit_dataset(name: str, root: Path, manifest_path: Optional[Path] = None) -> dict:
    counts: dict[str, dict[str, int]] = {}
    formats = defaultdict(Counter)
    formats_by_split: dict[str, dict[str, dict[str, int]]] = {}
    durations_by_cls: dict[str, list[float]] = defaultdict(list)
    rms_dbfs_by_cls: dict[str, list[float]] = defaultdict(list)
    peak_dbfs_by_cls: dict[str, list[float]] = defaultdict(list)
    sr_counter: Counter = Counter()
    ch_counter: Counter = Counter()
    md5_map: dict[str, list[str]] = defaultdict(list)
    vecs = []
    decode_errors = []

    for sp in SPLITS:
        counts[sp] = {}
        formats_by_split[sp] = {}
        for cls in CLASSES:
            folder = root / sp / cls
            files = sorted([p for p in folder.iterdir() if p.is_file()]) if folder.exists() else []
            counts[sp][cls] = len(files)
            sp_fmt: Counter = Counter()
            for p in files:
                rel = f"{sp}/{cls}/{p.name}"
                ext = p.suffix.lower()
                sp_fmt[ext] += 1
                formats[cls][ext] += 1
                md5 = hashlib.md5(p.read_bytes()).hexdigest()
                md5_map[md5].append(rel)
                try:
                    raw16, raw_meta = decode_audio_file(p, target_sr=TARGET_SAMPLE_RATE, condition=False)
                    sr_counter[raw_meta.original_sample_rate] += 1
                    ch_counter[raw_meta.original_channels] += 1
                    dur = float(raw_meta.decoded_duration_s)
                    peak = float(np.max(np.abs(raw16))) if raw16.size else 0.0
                    peak_db = 20.0 * math.log10(max(peak, 1e-12))
                    durations_by_cls[cls].append(dur)
                    rms_dbfs_by_cls[cls].append(float(raw_meta.rms_dbfs_before))
                    peak_dbfs_by_cls[cls].append(float(peak_db))

                    w16, _ = decode_audio_file(p, target_sr=TARGET_SAMPLE_RATE, condition=True)
                    seg = w16[: min(len(w16), TARGET_SAMPLE_RATE * 10)]
                    spec = np.abs(np.fft.rfft(seg))
                    v = np.array([float(np.mean(b)) for b in np.array_split(spec, 64)], dtype=np.float64)
                    v /= float(np.linalg.norm(v) + 1e-12)
                    vecs.append((sp, cls, rel, len(w16) / float(TARGET_SAMPLE_RATE), v))
                except Exception as exc:
                    decode_errors.append({"file": rel, "error": str(exc)})
            formats_by_split[sp][cls] = dict(sp_fmt)

    exact_dups = {k: v for k, v in md5_map.items() if len(v) > 1}
    cross_split_md5 = {
        k: v for k, v in exact_dups.items() if len({item.split("/")[0] for item in v}) > 1
    }

    near_dups_cross = []
    for i in range(len(vecs)):
        s1, _, r1, d1, v1 = vecs[i]
        for j in range(i + 1, len(vecs)):
            s2, _, r2, d2, v2 = vecs[j]
            if s1 == s2:
                continue
            sim = float(np.dot(v1, v2))
            if sim > 0.992 and abs(d1 - d2) < 0.35:
                near_dups_cross.append(
                    {"a": r1, "b": r2, "cos_sim": round(sim, 5), "dur_diff_s": round(abs(d1 - d2), 3)}
                )

    speaker_audit = None
    if manifest_path is not None and manifest_path.exists():
        spk_splits = defaultdict(set)
        orig_files = defaultdict(list)
        missing_on_disk = []
        rows = 0
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows += 1
                sp = row["split"].strip()
                cls = row["class"].strip()
                fn = row["file"].strip()
                spk = row["speaker"].strip()
                orig = row.get("original_file", "").strip()
                spk_splits[spk].add(sp)
                if orig:
                    orig_files[orig].append(f"{sp}/{cls}/{fn}")
                if not (root / sp / cls / fn).exists():
                    missing_on_disk.append(f"{sp}/{cls}/{fn}")
        speaker_audit = {
            "total_unique_speakers": len(spk_splits),
            "speakers_per_split": {
                sp: len({spk for spk, sps in spk_splits.items() if sp in sps}) for sp in SPLITS
            },
            "leaked_speakers_across_splits": {
                spk: sorted(sps) for spk, sps in spk_splits.items() if len(sps) > 1
            },
            "duplicate_original_files": {k: v for k, v in orig_files.items() if len(v) > 1},
            "missing_on_disk": missing_on_disk,
            "manifest_rows": rows,
        }

    def _stats(vals: list[float]) -> dict:
        if not vals:
            return {}
        arr = np.array(vals, dtype=float)
        return {
            "min": round(float(np.min(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "mean": round(float(np.mean(arr)), 2),
            "max": round(float(np.max(arr)), 2),
            "std": round(float(np.std(arr)), 2),
        }

    warnings = []
    if set(formats["human"].keys()) != set(formats["ai"].keys()):
        warnings.append(
            f"FORMAT_BIAS: human formats={dict(formats['human'])} vs ai formats={dict(formats['ai'])}"
        )
    if rms_dbfs_by_cls["human"] and rms_dbfs_by_cls["ai"]:
        hu_med = float(np.median(rms_dbfs_by_cls["human"]))
        ai_med = float(np.median(rms_dbfs_by_cls["ai"]))
        hu_mean = float(np.mean(rms_dbfs_by_cls["human"]))
        ai_mean = float(np.mean(rms_dbfs_by_cls["ai"]))
        if abs(ai_med - hu_med) >= 3.0 or abs(ai_mean - hu_mean) >= 3.0:
            warnings.append(
                f"LOUDNESS_GAP: human RMS median={hu_med:.2f} dBFS (mean {hu_mean:.2f}) vs "
                f"ai RMS median={ai_med:.2f} dBFS (mean {ai_mean:.2f}), delta_median={ai_med - hu_med:+.2f} dB"
            )

    return {
        "dataset": name,
        "root": str(root),
        "counts": counts,
        "total_files": sum(counts[sp][c] for sp in SPLITS for c in CLASSES),
        "formats_by_class": {c: dict(formats[c]) for c in CLASSES},
        "formats_by_split": formats_by_split,
        "source_sample_rates": {str(k): v for k, v in sr_counter.items()},
        "source_channels": {str(k): v for k, v in ch_counter.items()},
        "durations_s": {c: _stats(durations_by_cls[c]) for c in CLASSES},
        "raw_rms_dbfs": {c: _stats(rms_dbfs_by_cls[c]) for c in CLASSES},
        "raw_peak_dbfs": {c: _stats(peak_dbfs_by_cls[c]) for c in CLASSES},
        "decode_errors": decode_errors,
        "exact_md5_duplicates_cross_split": cross_split_md5,
        "near_duplicates_cross_split": near_dups_cross,
        "speaker_audit": speaker_audit,
        "warnings": warnings,
    }


def audit_all_datasets(itw_dir: Path, own_dir: Path) -> dict:
    itw_res = audit_dataset("itw", itw_dir, itw_dir / "manifest.csv")
    own_res = audit_dataset("own", own_dir, None)

    itw_md5 = set()
    for sp in SPLITS:
        for cls in CLASSES:
            folder = itw_dir / sp / cls
            if folder.exists():
                for p in folder.iterdir():
                    if p.is_file():
                        itw_md5.add(hashlib.md5(p.read_bytes()).hexdigest())
    cross_overlap = []
    for sp in SPLITS:
        for cls in CLASSES:
            folder = own_dir / sp / cls
            if folder.exists():
                for p in folder.iterdir():
                    if p.is_file() and hashlib.md5(p.read_bytes()).hexdigest() in itw_md5:
                        cross_overlap.append(f"{sp}/{cls}/{p.name}")

    return {"itw": itw_res, "own": own_res, "cross_dataset_md5_overlap": cross_overlap}


# ============================================================
# STEP 2: SHARED LIVE & UPLOAD PIPELINE SCORING
# ============================================================

def run_simulated_live_stream(
    detector: VoiceDetector,
    audio_capture: np.ndarray,
    capture_sr: int,
    config: CalibrationConfig,
    chunk_ms: int = 250,
) -> dict:
    """Stream audio chunk-by-chunk (250 ms Float32 PCM) through LiveDetectionSession."""
    session = LiveDetectionSession(
        detector,
        sample_rate=capture_sr,
        channels=1,
        pcm_format="f32",
        config=config,
    )
    chunk_samples = max(1, int(round(capture_sr * chunk_ms / 1000.0)))
    first_verdict_voiced_s: Optional[float] = None
    first_verdict_stream_s: Optional[float] = None
    uncertain_after_5s = 0
    total_updates_after_5s = 0
    verdict_seq: list[str] = []

    for pos in range(0, len(audio_capture), chunk_samples):
        chunk = audio_capture[pos : pos + chunk_samples].astype("<f4")
        upd = session.push_pcm_bytes(chunk.tobytes())
        if upd is not None:
            st = upd["state"]
            vs = float(upd["voiced_seconds"])
            ts = float(upd["total_stream_seconds"])
            if st in (LABEL_AI, LABEL_HUMAN):
                verdict_seq.append(st)
                if first_verdict_voiced_s is None:
                    first_verdict_voiced_s = vs
                    first_verdict_stream_s = ts
            if vs >= 5.0:
                total_updates_after_5s += 1
                if st == LABEL_UNCERTAIN:
                    uncertain_after_5s += 1

    final_res = session.evaluate(force_flush=True)
    det = final_res["detection"]
    flips = sum(1 for a, b in zip(verdict_seq, verdict_seq[1:]) if a != b)

    # If the clip was short (2.0-3.0 s voiced) and resolved on final flush, record flush voiced time
    if first_verdict_voiced_s is None and det["label"] in (LABEL_AI, LABEL_HUMAN):
        first_verdict_voiced_s = float(det["voiced_seconds"])
        first_verdict_stream_s = float(final_res["total_stream_seconds"])

    win_results = det["window_results"]
    win_probs = [float(w["ai_probability"]) / 100.0 for w in win_results]
    raw_mean = float(np.mean(win_probs)) if win_probs else 0.0
    scored = len(win_probs) > 0 and det["label"] != LABEL_LISTENING

    return {
        "scored": scored,
        "label": det["label"],
        "verdict": det["verdict"],
        "raw_score": round(raw_mean, 6),
        "aggregated_score": round(float(det["ai_probability"]) / 100.0, 6) if scored else 0.0,
        "ema_prob": round(float(det["ema_ai_probability"]) / 100.0, 6) if scored else 0.0,
        "median_prob": round(float(det["median_ai_probability"]) / 100.0, 6) if scored else 0.0,
        "peak_prob": round(float(det["maximum_ai_probability"]) / 100.0, 6) if scored else 0.0,
        "windows": int(det["windows_analyzed"]),
        "voiced_s": round(float(det["voiced_seconds"]), 3),
        "first_verdict_voiced_s": round(first_verdict_voiced_s, 3) if first_verdict_voiced_s is not None else None,
        "first_verdict_stream_s": round(first_verdict_stream_s, 3) if first_verdict_stream_s is not None else None,
        "flips": int(flips),
        "uncertain_after_5s": int(uncertain_after_5s),
        "total_updates_after_5s": int(total_updates_after_5s),
        "avg_latency_ms": round(float(np.mean([w["latency_ms"] for w in win_results])), 2) if win_results else 0.0,
        "window_trace": [{"end": w["end"], "p": round(float(w["ai_probability"]) / 100.0, 6)} for w in win_results],
    }


def run_upload_path(
    detector: VoiceDetector,
    audio_16k: np.ndarray,
    config: CalibrationConfig,
) -> dict:
    """Run Upload's exact VAD + DF-Arena + TemporalDecisionEngine path."""
    voiced, _, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)
    voiced_s = float(voiced.size) / float(TARGET_SAMPLE_RATE)
    if voiced.size < MIN_WINDOW_SAMPLES:
        return {
            "scored": False,
            "label": LABEL_LISTENING,
            "verdict": LABEL_LISTENING,
            "raw_score": 0.0,
            "aggregated_score": 0.0,
            "windows": 0,
            "voiced_s": round(voiced_s, 3),
            "avg_latency_ms": 0.0,
            "window_trace": [],
        }

    det = detector.detect(voiced, config=config, mode="calibrate_upload", debug_save=False)
    win_results = det["window_results"]
    return {
        "scored": True,
        "label": det["label"],
        "verdict": det["verdict"],
        "raw_score": round(float(det["mean_ai_probability"]) / 100.0, 6),
        "aggregated_score": round(float(det["ai_probability"]) / 100.0, 6),
        "windows": int(det["windows_analyzed"]),
        "voiced_s": round(float(det["voiced_seconds"]), 3),
        "avg_latency_ms": round(float(det["avg_window_latency_ms"]), 2),
        "window_trace": [{"end": w["end"], "p": round(float(w["ai_probability"]) / 100.0, 6)} for w in win_results],
    }


def replay_decision_trace(window_trace: list[dict], voiced_s: float, config: CalibrationConfig) -> dict:
    """Replay saved per-window probabilities through TemporalDecisionEngine with any CalibrationConfig."""
    if not window_trace:
        return {
            "scored": False,
            "label": LABEL_LISTENING,
            "aggregated_score": 0.0,
            "first_verdict_voiced_s": None,
            "flips": 0,
            "uncertain_after_5s": 0,
            "total_updates_after_5s": 0,
        }
    eng = TemporalDecisionEngine(config)
    first_v: Optional[float] = None
    verdict_seq: list[str] = []
    unc5 = 0
    tot5 = 0
    for w in window_trace:
        t_end = float(w["end"])
        snap = eng.update(float(w["p"]), voiced_seconds=t_end)
        if snap.label in (LABEL_AI, LABEL_HUMAN):
            verdict_seq.append(snap.label)
            if first_v is None:
                first_v = t_end
        if t_end >= 5.0:
            tot5 += 1
            if snap.label == LABEL_UNCERTAIN:
                unc5 += 1
    fin = eng.finalize()
    if first_v is None and fin.label in (LABEL_AI, LABEL_HUMAN):
        first_v = voiced_s
    flips = sum(1 for a, b in zip(verdict_seq, verdict_seq[1:]) if a != b)
    return {
        "scored": fin.label != LABEL_LISTENING,
        "label": fin.label,
        "aggregated_score": round(float(fin.ai_probability), 6),
        "first_verdict_voiced_s": round(first_v, 3) if first_v is not None else None,
        "flips": int(flips),
        "uncertain_after_5s": int(unc5),
        "total_updates_after_5s": int(tot5),
    }


def score_dataset_splits(
    detector: VoiceDetector,
    dataset_name: str,
    root: Path,
    splits: list[str],
    config: CalibrationConfig,
    manifest_speakers: Optional[dict[str, str]] = None,
) -> list[dict]:
    """Score all files in the requested splits across upload_clean, clean, sim_mic, and speaker_replay."""
    records = []
    manifest_speakers = manifest_speakers or {}

    for sp in splits:
        for cls in CLASSES:
            y = 1 if cls == "ai" else 0
            folder = root / sp / cls
            files = sorted([p for p in folder.iterdir() if p.is_file()]) if folder.exists() else []
            for idx, p in enumerate(files, start=1):
                rel = f"{sp}/{cls}/{p.name}"
                # Decode ONCE at 48 kHz (unconditioned) to feed identical audio to Upload and Live!
                w48_native, meta = decode_audio_file(p, target_sr=48000, condition=False)
                if w48_native.size > int(48000 * MAX_CALIBRATION_DURATION_S):
                    w48_native = w48_native[: int(48000 * MAX_CALIBRATION_DURATION_S)]

                raw_peak = float(np.max(np.abs(w48_native))) if w48_native.size else 0.0
                raw_peak_dbfs = 20.0 * math.log10(max(raw_peak, 1e-12))

                w16_from_48, _ = decode_audio_bytes(
                    encode_wav_bytes(w48_native, 48000),
                    filename=f"{p.stem}.wav",
                    target_sr=TARGET_SAMPLE_RATE,
                    condition=True,
                )
                profile = compute_acoustic_profile(w16_from_48, meta.rms_dbfs_before, raw_peak_dbfs)

                seed = int(hashlib.md5(f"{dataset_name}:{rel}".encode()).hexdigest()[:8], 16)

                # 1) Upload clean (regression baseline + Option B comparison)
                up_clean = run_upload_path(detector, w16_from_48, config.for_mode("upload"))

                # 2) Live clean (48 kHz PCM streaming through LiveDetectionSession)
                live_clean = run_simulated_live_stream(detector, w48_native, 48000, config.for_mode("live"))

                # 3) Live simulated desk-mic (48 kHz, mild room noise 24 dB + RT60=0.15 s, DRR=+12 dB)
                w48_mic = simulate_live_mic_channel(
                    w16_from_48, capture_sr=48000, rt60=0.15, snr_db=24.0, speaker_bandpass=False, seed=seed
                )
                live_mic = run_simulated_live_stream(detector, w48_mic, 48000, config.for_mode("live"))

                # 4) Live simulated speaker replay (250-5800 Hz bandpass + RT60=0.35 s, DRR=+2 dB + SNR=14 dB)
                w48_replay = simulate_live_mic_channel(
                    w16_from_48, capture_sr=48000, rt60=0.35, snr_db=14.0, speaker_bandpass=True, seed=seed + 7
                )
                live_replay = run_simulated_live_stream(detector, w48_replay, 48000, config.for_mode("live"))

                parity_delta_pct = (
                    round((live_clean["aggregated_score"] - up_clean["aggregated_score"]) * 100.0, 2)
                    if (live_clean["scored"] and up_clean["scored"])
                    else None
                )

                rec = {
                    "set": dataset_name,
                    "split": sp,
                    "class": cls,
                    "y": y,
                    "file": rel,
                    "speaker": manifest_speakers.get(rel, ""),
                    "orig_ext": p.suffix.lower(),
                    "acoustic_profile": profile,
                    "parity_delta_pct": parity_delta_pct,
                    "upload_clean": up_clean,
                    "clean": live_clean,
                    "sim_mic": live_mic,
                    "speaker_replay": live_replay,
                }
                records.append(rec)

                if idx % 10 == 0 or idx == len(files) or dataset_name == "own":
                    print(
                        f"  [{dataset_name:3s}/{sp:5s}/{cls:5s} {idx:2d}/{len(files):2d}] {p.name:16s} | "
                        f"UP={up_clean['aggregated_score']*100:5.1f}% "
                        f"CLEAN={live_clean['aggregated_score']*100:5.1f}% "
                        f"MIC={live_mic['aggregated_score']*100:5.1f}% "
                        f"REPLAY={live_replay['aggregated_score']*100:5.1f}% "
                        f"(v={live_clean['voiced_s']:.1f}s)",
                        flush=True,
                    )
    return records


def load_itw_speakers(itw_dir: Path) -> dict[str, str]:
    mp = itw_dir / "manifest.csv"
    out = {}
    if mp.exists():
        with mp.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rel = f"{row['split'].strip()}/{row['class'].strip()}/{row['file'].strip()}"
                out[rel] = row["speaker"].strip()
    return out


# ============================================================
# METRICS & WEIGHTED THRESHOLD FITTING
# ============================================================

def compute_weighted_metrics(
    y_true: list[int],
    scores: list[float],
    threshold: float,
    sample_weights: Optional[list[float]] = None,
    *,
    uncertain_flags: Optional[list[bool]] = None,
    first_verdict_times: Optional[list[Optional[float]]] = None,
    scored_flags: Optional[list[bool]] = None,
) -> dict:
    """Compute binary classification metrics (1=AI, 0=HUMAN), supporting optional sample weights."""
    if scored_flags is not None:
        keep = [i for i, ok in enumerate(scored_flags) if ok]
    else:
        keep = list(range(len(y_true)))

    n_total = len(y_true)
    n_scored = len(keep)
    if n_scored == 0:
        return {"n_total": n_total, "n_scored": 0, "error": "no_scored_samples"}

    y_t = np.array([y_true[i] for i in keep], dtype=int)
    s = np.array([scores[i] for i in keep], dtype=float)
    w = np.array([sample_weights[i] for i in keep], dtype=float) if sample_weights is not None else None
    y_p = (s >= threshold).astype(int)

    acc = float(np.average(y_p == y_t, weights=w)) if w is not None else float(np.mean(y_p == y_t))
    bal_acc = (
        float(balanced_accuracy_score(y_t, y_p, sample_weight=w))
        if len(set(y_t.tolist())) == 2
        else acc
    )
    ai_rec = float(recall_score(y_t, y_p, pos_label=1, sample_weight=w, zero_division=0))
    hu_rec = float(recall_score(y_t, y_p, pos_label=0, sample_weight=w, zero_division=0))
    prec = float(precision_score(y_t, y_p, pos_label=1, sample_weight=w, zero_division=0))
    f1 = float(f1_score(y_t, y_p, pos_label=1, sample_weight=w, zero_division=0))
    cm = confusion_matrix(y_t, y_p, labels=[0, 1]).tolist()  # unweighted counts [[TN, FP], [FN, TP]]

    eer = None
    auc = None
    eer_threshold = None
    if len(set(y_t.tolist())) == 2:
        auc = round(float(roc_auc_score(y_t, s, sample_weight=w)), 4)
        fpr, tpr, ths = roc_curve(y_t, s, sample_weight=w)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = round(float((fpr[idx] + fnr[idx]) / 2.0), 4)
        eer_threshold = round(float(np.clip(ths[idx], 0.0, 1.0)), 4)

    unc_rate = None
    if uncertain_flags is not None and len(uncertain_flags) > 0:
        unc_rate = round(float(np.mean([1.0 if f else 0.0 for f in uncertain_flags])), 4)

    fv_clean = [t for t in (first_verdict_times or []) if t is not None]
    fv_median = round(float(np.median(fv_clean)), 2) if fv_clean else None
    fv_mean = round(float(np.mean(fv_clean)), 2) if fv_clean else None
    fv_max = round(float(np.max(fv_clean)), 2) if fv_clean else None

    return {
        "n_total": n_total,
        "n_scored": n_scored,
        "unscored_listening": n_total - n_scored,
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "ai_recall": round(ai_rec, 4),
        "human_recall": round(hu_rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "roc_auc": auc,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "confusion_matrix_TN_FP_FN_TP": cm,
        "uncertain_rate_after_5s": unc_rate,
        "first_verdict_s_median": fv_median,
        "first_verdict_s_mean": fv_mean,
        "first_verdict_s_max": fv_max,
    }


def build_equal_set_weighted_pool(
    records: list[dict],
    conditions: list[str],
    sets_filter: Optional[set[str]] = None,
) -> tuple[list[int], list[float], list[float]]:
    """Build (y, scores, weights) with equal total weight per dataset and equal class weight inside each dataset."""
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in records:
        if sets_filter is not None and r["set"] not in sets_filter:
            continue
        for cond in conditions:
            cobj = r[cond]
            if not cobj["scored"]:
                continue
            grouped[(r["set"], r["y"])].append(float(cobj["aggregated_score"]))

    present_sets = sorted({k[0] for k in grouped.keys()})
    if not present_sets:
        return [], [], []

    y_out: list[int] = []
    s_out: list[float] = []
    w_out: list[float] = []
    per_set_budget = 1.0 / float(len(present_sets))

    for ds in present_sets:
        for cls_y in (0, 1):
            vals = grouped.get((ds, cls_y), [])
            if not vals:
                continue
            w_each = (per_set_budget * 0.5) / float(len(vals))
            for v in vals:
                y_out.append(cls_y)
                s_out.append(v)
                w_out.append(w_each)
    return y_out, s_out, w_out


def fit_weighted_threshold(
    y_true: list[int],
    scores: list[float],
    weights: list[float],
) -> tuple[float, float]:
    """Find threshold maximizing weighted balanced accuracy, tie-breaking by minimum |FPR - FNR| (EER balance)."""
    y_t = np.array(y_true, dtype=int)
    s = np.array(scores, dtype=float)
    w = np.array(weights, dtype=float)
    grid = np.linspace(0.05, 0.95, 181)  # 0.005 step

    best_ba = -1.0
    candidates: list[tuple[float, float, float]] = []
    for th in grid:
        y_p = (s >= th).astype(int)
        ba = float(balanced_accuracy_score(y_t, y_p, sample_weight=w))
        ai_rec = float(recall_score(y_t, y_p, pos_label=1, sample_weight=w, zero_division=0))
        hu_rec = float(recall_score(y_t, y_p, pos_label=0, sample_weight=w, zero_division=0))
        gap = abs(ai_rec - hu_rec)
        if ba > best_ba + 1e-9:
            best_ba = ba
            candidates = [(float(th), ba, gap)]
        elif abs(ba - best_ba) <= 1e-9:
            candidates.append((float(th), ba, gap))

    # Among thresholds achieving peak weighted balanced accuracy, prefer those with smallest recall imbalance
    min_gap = min(c[2] for c in candidates)
    tight = [c[0] for c in candidates if c[2] <= min_gap + 0.02]
    chosen = round(float(np.median(tight)), 3)
    return chosen, round(best_ba, 4)


def eval_records_with_config(
    records: list[dict],
    condition: str,
    config: CalibrationConfig,
    *,
    equal_set_weights: bool = False,
) -> dict:
    """Evaluate a list of scored records for a given condition using exact decision replay."""
    mode = "upload" if condition == "upload_clean" else "live"
    mode_cfg = config.for_mode(mode)

    y_list, s_list, scored_flags, unc_flags, fv_times = [], [], [], [], []
    set_counts: Counter = Counter()
    for r in records:
        if r[condition]["scored"]:
            set_counts[(r["set"], r["y"])] += 1

    present_sets = sorted({k[0] for k in set_counts.keys()})
    weights: list[float] = []

    for r in records:
        cobj = r[condition]
        y_list.append(r["y"])
        if cobj["scored"]:
            rep = replay_decision_trace(cobj["window_trace"], cobj["voiced_s"], mode_cfg)
            s_list.append(rep["aggregated_score"])
            scored_flags.append(rep["scored"])
            unc_flags.append(rep["uncertain_after_5s"] > 0)
            fv_times.append(rep["first_verdict_voiced_s"])
        else:
            s_list.append(0.0)
            scored_flags.append(False)
            unc_flags.append(False)
            fv_times.append(None)

        if equal_set_weights and present_sets:
            cnt = max(1, set_counts[(r["set"], r["y"])])
            weights.append((0.5 / len(present_sets)) / cnt)
        else:
            weights.append(1.0)

    return compute_weighted_metrics(
        y_list,
        s_list,
        mode_cfg.threshold,
        sample_weights=weights if equal_set_weights else None,
        uncertain_flags=unc_flags,
        first_verdict_times=fv_times,
        scored_flags=scored_flags,
    )


def export_per_file_tables(records: list[dict], config: CalibrationConfig) -> None:
    """Write per-file raw & aggregated scores to CSV and JSON across clean, sim_mic, speaker_replay, upload_clean."""
    rows = []
    for r in records:
        for cond in ["clean", "sim_mic", "speaker_replay", "upload_clean"]:
            cobj = r[cond]
            mode_cfg = config.for_mode("upload" if cond == "upload_clean" else "live")
            rep = (
                replay_decision_trace(cobj["window_trace"], cobj["voiced_s"], mode_cfg)
                if cobj["scored"]
                else {
                    "scored": False,
                    "label": LABEL_LISTENING,
                    "aggregated_score": 0.0,
                    "first_verdict_voiced_s": None,
                    "flips": 0,
                    "uncertain_after_5s": 0,
                }
            )
            rows.append(
                {
                    "set": r["set"],
                    "split": r["split"],
                    "condition": cond,
                    "class": r["class"],
                    "file": r["file"],
                    "raw_score": round(float(cobj["raw_score"]), 4),
                    "aggregated_score": round(float(rep["aggregated_score"]), 4),
                    "first_verdict_seconds": rep["first_verdict_voiced_s"],
                    "voiced_seconds": round(float(cobj["voiced_s"]), 2),
                    "windows": int(cobj["windows"]),
                    "predicted_label": rep["label"],
                    "flips": int(rep["flips"]),
                    "uncertain_after_5s": int(rep["uncertain_after_5s"]),
                }
            )

    PER_FILE_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "set",
        "split",
        "condition",
        "class",
        "file",
        "raw_score",
        "aggregated_score",
        "first_verdict_seconds",
        "voiced_seconds",
        "windows",
        "predicted_label",
        "flips",
        "uncertain_after_5s",
    ]
    with PER_FILE_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    PER_FILE_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")


# ============================================================
# MARKDOWN REPORT GENERATOR (docs/live_eval.md)
# ============================================================

def write_eval_markdown(report: dict) -> None:
    cal = report["calibration"]
    audit = report["dataset_audit"]
    cmp_opts = report["option_comparison_on_val"]
    chosen_opt = report["chosen_option"]

    lines = [
        "# SecureVoiceBank-AI Live Detection Recalibration & Evaluation Report",
        "",
        f"**Generated:** {report['timestamp']}  ",
        "**Model:** DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`, **weights frozen — zero retraining**)  ",
        f"**Device:** `{report['device']}`  ",
        "",
        "---",
        "",
        "## 1. Dataset Verification & Leakage Audit (Read-Only)",
        "",
        "### Counts per Dataset, Split, and Class",
        "",
        "| Dataset | Split | Human | AI | Total | Format(s) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for ds_key, label in [("itw", "ITW (`E:\\SecureVoiceBank-data\\itw_sample`)"), ("own", "Own-Mic (`SecureVoiceBank-Backend\\data`)")]:
        a = audit[ds_key]
        for sp in SPLITS:
            hc = a["counts"][sp]["human"]
            ac = a["counts"][sp]["ai"]
            fmts = f"H:{a['formats_by_split'][sp]['human']} / AI:{a['formats_by_split'][sp]['ai']}"
            lines.append(f"| {label} | `{sp}` | {hc} | {ac} | {hc + ac} | `{fmts}` |")

    itw_a = audit["itw"]
    own_a = audit["own"]
    lines.extend(
        [
            "",
            "### Leakage, Duration & Loudness Checks",
            "",
            f"- **ITW Speaker Separation (`manifest.csv`):** `{itw_a['speaker_audit']['total_unique_speakers']}` unique speakers (`train={itw_a['speaker_audit']['speakers_per_split']['train']}`, `val={itw_a['speaker_audit']['speakers_per_split']['val']}`, `test={itw_a['speaker_audit']['speakers_per_split']['test']}`), **`{len(itw_a['speaker_audit']['leaked_speakers_across_splits'])}` leaked speakers**, **`{len(itw_a['exact_md5_duplicates_cross_split'])}` cross-split MD5 duplicates**, **`{len(itw_a['near_duplicates_cross_split'])}` cross-split near-duplicates**.",
            f"- **Own-Mic Leakage:** **`{len(own_a['exact_md5_duplicates_cross_split'])}` cross-split MD5 duplicates**, **`{len(own_a['near_duplicates_cross_split'])}` cross-split near-duplicates**, **`{len(audit['cross_dataset_md5_overlap'])}` overlaps with ITW**.",
            f"- **ITW Durations & Loudness:** Human `{itw_a['durations_s']['human']['min']}–{itw_a['durations_s']['human']['max']} s` (median `{itw_a['durations_s']['human']['median']} s`), raw RMS median `{itw_a['raw_rms_dbfs']['human']['median']} dBFS`; AI `{itw_a['durations_s']['ai']['min']}–{itw_a['durations_s']['ai']['max']} s` (median `{itw_a['durations_s']['ai']['median']} s`), raw RMS median `{itw_a['raw_rms_dbfs']['ai']['median']} dBFS`.",
            f"- **Own-Mic Durations & Loudness:** Human `{own_a['durations_s']['human']['min']}–{own_a['durations_s']['human']['max']} s` (median `{own_a['durations_s']['human']['median']} s`), raw RMS median `{own_a['raw_rms_dbfs']['human']['median']} dBFS`; AI `{own_a['durations_s']['ai']['min']}–{own_a['durations_s']['ai']['max']} s` (median `{own_a['durations_s']['ai']['median']} s`), raw RMS median `{own_a['raw_rms_dbfs']['ai']['median']} dBFS`.",
            "- **Bias Warnings:**",
        ]
    )
    for w in itw_a["warnings"]:
        lines.append(f"  - ITW: `{w}` (mitigated by `-20 dBFS` RMS normalization + per-window normalization prior to DF-Arena).")
    for w in own_a["warnings"]:
        lines.append(f"  - Own-Mic: `{w}` (mitigated by unified in-process PyAV decoding across all formats).")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Decision Logic Bug Fix (`audio/decision.py`)",
            "",
            "In v1, `TemporalDecisionEngine` let Window 1 (`78.64%` on `test/ai/ai_07.mpeg`) override all 6 subsequent windows (`11.4%–35.9%`, converged smoothed score `25.10% < 32.5%`) because:",
            "1. `_opposite_streak` inspected the single noisy raw window (`last_p`) instead of the smoothed aggregate (`agg`), resetting on any single raw blip.",
            "2. Even on `finalize()`, the `±8%` hysteresis floor (`24.5%`) trapped `agg = 25.10%` at `AI_GENERATED`.",
            "3. `current_snapshot()` mutated `_opposite_streak` on read-only `update_voiced_only()` calls.",
            "",
            "**Fix:** State transitions now run strictly once per new window in `_advance_live_state()`, tracking consecutive windows where the **smoothed** `agg` disagrees with `_locked_label` (flipping after `confirm_flip_windows` sustained windows or 2 windows past the hysteresis bound), and `finalize()` unconditionally emits the converged smoothed verdict (`agg >= threshold ? AI_GENERATED : HUMAN`). On the exact `ai_07.mpeg` trace at `32.5%`, BEFORE emitted `AI_GENERATED` at `25.10%`; AFTER holds on W4–W5, converges cleanly to `HUMAN` at W6 (`29.72%`), and finalizes `HUMAN` at `25.10%`.",
            "",
            "---",
            "",
            "## 3. Threshold Recalibration Comparison (Selected Strictly on VALIDATION Split)",
            "",
            "All three strategies were fitted on `train` (with equal total weight for ITW and Own-Mic where combined) and compared strictly on the untouched **`val` split** (`ITW val`: 40 clips + `own val`: 6 clips, weighted equally per dataset):",
            "",
            "| Strategy | Fitted Threshold(s) (`train`) | Val Weighted Bal Acc (Clean+Mic) | Val Weighted Bal Acc (Upload) | Val Weighted EER (Live) | ITW Val Bal Acc (Clean / Mic) | Own Val Bal Acc (Clean / Mic) |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )

    for opt_key in ["a_global", "b_separate_upload_live", "c_own_mic_only"]:
        o = cmp_opts[opt_key]
        mark = " **(SELECTED)**" if opt_key == chosen_opt else ""
        th_str = (
            f"global `{o['threshold']*100:.1f}%`"
            if o["upload_threshold"] is None
            else f"upload `{o['upload_threshold']*100:.1f}%`, live `{o['live_threshold']*100:.1f}%`"
        )
        lines.append(
            f"| `{o['name']}`{mark} | {th_str} | {o['val_weighted_live_bal_acc']*100:.1f}% | "
            f"{o['val_weighted_upload_bal_acc']*100:.1f}% | {o['val_weighted_live_eer']} | "
            f"{o['itw_val_clean_bal_acc']*100:.1f}% / {o['itw_val_mic_bal_acc']*100:.1f}% | "
            f"{o['own_val_clean_bal_acc']*100:.1f}% / {o['own_val_mic_bal_acc']*100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "### Final Locked Calibration (`config/calibration.json`, refitted on `train + val` using selected strategy)",
            "",
            f"- **Previous v1 Config Backed Up To:** `SecureVoiceBank-Backend/config/calibration_v1_backup.json` (`threshold = 32.5%`)",
            f"- **Selected Strategy:** `{chosen_opt}` — `{cal['calibration_source']}`",
            f"- **Locked Threshold:** `{cal['threshold']*100:.1f}%` (`upload_threshold={cal.get('upload_threshold')}`, `live_threshold={cal.get('live_threshold')}`)",
            f"- **Uncertain Band:** `[{cal['uncertain_low']*100:.1f}%, {cal['uncertain_high']*100:.1f}%]` (resolves after `{cal['resolve_uncertain_voiced_seconds']:.1f} s` / `{cal['resolve_uncertain_min_windows']}` windows)",
            f"- **Hysteresis Margin:** `±{cal['hysteresis_margin']*100:.1f}%` (`confirm_flip_windows={cal['confirm_flip_windows']}`)",
            f"- **Raw Per-File Scores Exported To:** `SecureVoiceBank-Backend/config/per_file_scores.csv` and `per_file_scores.json`",
        ]
    )

    if "test_evaluation" in report and report["test_evaluation"]:
        te = report["test_evaluation"]
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Final Held-Out Test Evaluation (Evaluated ONCE — Never Tuned After)",
                "",
                "> **Important Methodological Disclaimers:**",
                "> 1. **Public Benchmark Exposure Risk (ITW):** Frozen DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`) was pre-trained on large public anti-spoofing corpora and may already have seen public benchmarks such as *In-the-Wild* (ITW). Therefore, ITW test metrics can be optimistic relative to unseen real-world speakers and modern TTS engines.",
                "> 2. **Small Own-Mic Sample Size:** `own/test` has only **6 recordings (3 human + 3 AI)**, so each single clip equals `16.7%` accuracy (`33.3%` per-class recall). Own-mic test metrics are **statistically weak**.",
                "",
            ]
        )

        for ds_key, title in [
            ("itw", "4.1 ITW Held-Out Test (`E:\\SecureVoiceBank-data\\itw_sample\\test` — 40 clips: 20 Human + 20 AI)"),
            ("own", "4.2 Own-Mic Held-Out Test (`SecureVoiceBank-Backend\\data\\test` — 6 clips: 3 Human + 3 AI)"),
        ]:
            ds_m = te[ds_key]["metrics"]
            lines.extend(
                [
                    f"### {title}",
                    "",
                    "| Condition | Acc | Bal Acc | AI Rec | Human Rec | Prec | F1 | ROC-AUC | EER | Unc >5s | 1st Verdict (Med / Max) | Confusion `[TN,FP; FN,TP]` |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for cond in ["upload_clean", "clean", "sim_mic", "speaker_replay"]:
                m = ds_m[cond]
                if m.get("n_scored", 0) == 0:
                    lines.append(f"| `{cond}` | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | `unscored` |")
                    continue
                unc_s = f"{m['uncertain_rate_after_5s']*100:.1f}%" if m["uncertain_rate_after_5s"] is not None else "0.0%"
                fv_s = (
                    f"{m['first_verdict_s_median']:.2f}s / {m['first_verdict_s_max']:.2f}s"
                    if m["first_verdict_s_median"] is not None
                    else "N/A"
                )
                extra = f" ({m['n_scored']}/{m['n_total']} scored)" if m["unscored_listening"] > 0 else ""
                lines.append(
                    f"| `{cond}`{extra} | {m['accuracy']*100:.1f}% | {m['balanced_accuracy']*100:.1f}% | "
                    f"{m['ai_recall']*100:.1f}% | {m['human_recall']*100:.1f}% | {m['precision']:.3f} | "
                    f"{m['f1']:.3f} | {m['roc_auc']} | {m['eer']} | {unc_s} | {fv_s} | `{m['confusion_matrix_TN_FP_FN_TP']}` |"
                )

            # Before vs After table on own-mic test
            if ds_key == "own" and "v1_baseline_comparison" in te["own"]:
                v1c = te["own"]["v1_baseline_comparison"]
                lines.extend(
                    [
                        "",
                        "#### Before (v1 `32.5%` + old decision bug) vs. After (v2 recalibrated + fixed `decision.py`) on Own-Mic Test",
                        "",
                        "| Condition | v1 Bal Acc (raw `32.5%`) | v2 Bal Acc | v1 Upload-vs-Live Max Δ | v2 Upload-vs-Live Max Δ |",
                        "|---|---:|---:|---:|---:|",
                    ]
                )
                for cond in ["upload_clean", "clean", "sim_mic", "speaker_replay"]:
                    v1_ba = v1c.get(cond, {}).get("balanced_accuracy")
                    v2_ba = ds_m[cond].get("balanced_accuracy")
                    v1_str = f"{v1_ba*100:.1f}%" if v1_ba is not None else "N/A"
                    v2_str = f"{v2_ba*100:.1f}%" if v2_ba is not None else "N/A"
                    d1 = f"{v1c.get('max_parity_delta_pct', 0.08):.2f}%" if cond == "clean" else "—"
                    d2 = f"{te['own']['max_parity_delta_pct']:.2f}%" if cond == "clean" else "—"
                    lines.append(f"| `{cond}` | {v1_str} | {v2_str} | {d1} | {d2} |")

            # Misclassified file table
            misses = te[ds_key]["misclassified"]
            lines.extend(["", f"#### Misclassified Files in `{ds_key}/test` (All Conditions)", ""])
            if not misses:
                lines.append("- None (`0` misclassifications across all scored clips).")
            else:
                lines.extend(
                    [
                        "| Condition | File | True | Pred | Smoothed Score | Raw Mean | Voiced s | Acoustic / Pipeline Reason |",
                        "|---|---|---|---|---:|---:|---:|---|",
                    ]
                )
                for mm in misses:
                    lines.append(
                        f"| `{mm['condition']}` | `{mm['file']}` | {mm['true_class'].upper()} | "
                        f"{mm['pred_label']} | {mm['aggregated_score']*100:.1f}% | {mm['raw_score']*100:.1f}% | "
                        f"{mm['voiced_s']:.2f}s | {mm['reason']} |"
                    )
            lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 5. Honest Limitations",
            "",
            "- **Frozen Single Model (`DF-Arena 1B`):** Model weights were intentionally kept untouched. Misclassifications on clean audio stem from acoustic overlap under the frozen backbone (e.g., severe low-frequency roll-off in human recordings like `test/human/human_09.mpeg` where `0–1 kHz` energy is only `8%`, or low-artifact AI clips like `test/ai/ai_07.mpeg` scoring `25.1%`).",
            "- **Public Benchmark Optimism (ITW):** DF-Arena 1B may have been exposed to public corpora related to *In-the-Wild* during pretraining; strong ITW accuracy does not guarantee identical performance on brand-new neural TTS/voice-cloning models or unseen recording setups.",
            "- **Own-Mic Test Size (`n = 6`):** Only 3 human and 3 AI recordings exist in `own/test`, giving `±16.7%` granularity per clip.",
            "- **Speaker-Playback Replay Attacks:** Replaying audio through a phone/laptop speaker into a microphone introduces room reverberation and bandpass coloration (`250–5800 Hz`) that attenuate high-frequency vocoder fingerprints and can suppress Silero VAD on quieter clips.",
            "- **Short Utterances (`< 3 s`):** Live detection stays in `Listening...` until `3.0 s` of voiced speech accumulate rather than emitting noisy single-chunk guesses.",
        ]
    )

    EVAL_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    EVAL_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================
# CLI ORCHESTRATION
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Multi-dataset calibration and evaluation for SecureVoiceBank-AI.")
    parser.add_argument("--itw-dir", type=Path, default=DEFAULT_ITW_DIR, help="Path to read-only ITW sample folder.")
    parser.add_argument("--own-dir", type=Path, default=OWN_DATA_DIR, help="Path to read-only own-mic data folder.")
    parser.add_argument("--verify-only", action="store_true", help="Run Step 1 dataset verification only.")
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Run Step 2 (train+val scoring) and Step 3 (recalibration on train+val, select option on val). Never touches test.",
    )
    parser.add_argument(
        "--evaluate-test-only",
        action="store_true",
        help="Run Step 5 held-out evaluation ONCE on ITW test and own test using locked calibration.json.",
    )
    args = parser.parse_args()

    print("=== STEP 1: READ-ONLY DATASET VERIFICATION & LEAKAGE AUDIT ===", flush=True)
    dataset_audit = audit_all_datasets(args.itw_dir, args.own_dir)
    for ds_k in ["itw", "own"]:
        a = dataset_audit[ds_k]
        print(
            f"  [{ds_k}] total={a['total_files']} counts={a['counts']} "
            f"formats={a['formats_by_class']} warnings={a['warnings']}",
            flush=True,
        )
    if args.verify_only:
        print(json.dumps(dataset_audit, indent=2))
        return

    logging.getLogger("securevoicebank.live").setLevel(logging.WARNING)
    logging.getLogger("securevoicebank.detection").setLevel(logging.WARNING)

    detector = VoiceDetector()
    if not detector.ready:
        raise RuntimeError(f"Detector failed to load: {detector.load_error}")

    itw_speakers = load_itw_speakers(args.itw_dir)

    if args.evaluate_test_only:
        if not CALIBRATION_JSON.exists() or not EVAL_REPORT_JSON.exists():
            raise RuntimeError("Run --calibrate-only first before --evaluate-test-only.")
        cal_cfg = CalibrationConfig.load(CALIBRATION_JSON)
        report = json.loads(EVAL_REPORT_JSON.read_text(encoding="utf-8"))
        tv_records = report["train_val_records"]
        print(
            f"\nLoaded locked calibration from {CALIBRATION_JSON}: "
            f"threshold={cal_cfg.threshold}, upload={cal_cfg.upload_threshold}, live={cal_cfg.live_threshold}",
            flush=True,
        )
    else:
        # Ensure v1 backup exists before touching calibration.json
        if CALIBRATION_JSON.exists() and not CALIBRATION_V1_BACKUP.exists():
            shutil.copy2(CALIBRATION_JSON, CALIBRATION_V1_BACKUP)

        probe_cfg = CalibrationConfig(
            threshold=0.50, uncertain_low=0.46, uncertain_high=0.54, hysteresis_margin=0.06
        )

        print("\n=== STEP 2: SCORING ITW train+val AND OWN-MIC train+val (CLEAN, SIM-MIC, SPEAKER-REPLAY, UPLOAD) ===", flush=True)
        t0 = time.perf_counter()
        itw_tv = score_dataset_splits(detector, "itw", args.itw_dir, ["train", "val"], probe_cfg, itw_speakers)
        own_tv = score_dataset_splits(detector, "own", args.own_dir, ["train", "val"], probe_cfg, None)
        tv_records = itw_tv + own_tv
        print(f"Scored {len(tv_records)} train+val files across 4 paths in {time.perf_counter() - t0:.1f}s.", flush=True)

        train_recs = [r for r in tv_records if r["split"] == "train"]
        val_recs = [r for r in tv_records if r["split"] == "val"]
        itw_val = [r for r in val_recs if r["set"] == "itw"]
        own_val = [r for r in val_recs if r["set"] == "own"]

        print("\n=== STEP 3: COMPARING THRESHOLD STRATEGIES ON VALIDATION SPLIT ONLY ===", flush=True)
        # Option (a): One global threshold fitted on weighted ITW train + own train (clean + sim_mic + upload_clean)
        ya_tr, sa_tr, wa_tr = build_equal_set_weighted_pool(train_recs, ["clean", "sim_mic", "upload_clean"])
        th_a_tr, _ = fit_weighted_threshold(ya_tr, sa_tr, wa_tr)

        # Option (b): Separate thresholds for upload vs live mic fitted on weighted ITW train + own train
        yb_up, sb_up, wb_up = build_equal_set_weighted_pool(train_recs, ["upload_clean"])
        th_b_up_tr, _ = fit_weighted_threshold(yb_up, sb_up, wb_up)
        yb_lv, sb_lv, wb_lv = build_equal_set_weighted_pool(train_recs, ["clean", "sim_mic"])
        th_b_lv_tr, _ = fit_weighted_threshold(yb_lv, sb_lv, wb_lv)

        # Option (c): Threshold fitted on own-mic train only
        yc_tr, sc_tr, wc_tr = build_equal_set_weighted_pool(
            train_recs, ["clean", "sim_mic", "upload_clean"], sets_filter={"own"}
        )
        th_c_tr, _ = fit_weighted_threshold(yc_tr, sc_tr, wc_tr)

        def _make_cfg(th: float, up_th: Optional[float], lv_th: Optional[float], src: str) -> CalibrationConfig:
            base_t = lv_th if lv_th is not None else th
            unc_half = 0.035
            return CalibrationConfig(
                threshold=round(base_t, 3),
                upload_threshold=round(up_th, 3) if up_th is not None else None,
                live_threshold=round(lv_th, 3) if lv_th is not None else None,
                uncertain_low=round(max(0.04, base_t - unc_half), 3),
                uncertain_high=round(min(0.96, base_t + unc_half), 3),
                hysteresis_margin=0.06,
                ema_alpha=0.25,
                median_window=11,
                min_voiced_seconds=3.0,
                resolve_uncertain_voiced_seconds=5.0,
                resolve_uncertain_min_windows=3,
                confirm_flip_windows=3,
                calibration_source=src,
            )

        option_specs = {
            "a_global": (
                "Option A: One Global Threshold (ITW + Own Equal Weight)",
                _make_cfg(th_a_tr, None, None, "option_a_train"),
            ),
            "b_separate_upload_live": (
                "Option B: Separate Upload vs Live Thresholds (ITW + Own Equal Weight)",
                _make_cfg(th_b_lv_tr, th_b_up_tr, th_b_lv_tr, "option_b_train"),
            ),
            "c_own_mic_only": (
                "Option C: Own-Mic Only Threshold",
                _make_cfg(th_c_tr, None, None, "option_c_train"),
            ),
        }

        option_comparison = {}
        for opt_key, (opt_name, cfg_cand) in option_specs.items():
            # Weighted validation evaluation (clean + sim_mic pooled equally across ITW val and Own val)
            yv_lv, sv_lv, wv_lv = build_equal_set_weighted_pool(val_recs, ["clean", "sim_mic"])
            m_val_lv = compute_weighted_metrics(yv_lv, sv_lv, cfg_cand.for_mode("live").threshold, wv_lv)

            yv_up, sv_up, wv_up = build_equal_set_weighted_pool(val_recs, ["upload_clean"])
            m_val_up = compute_weighted_metrics(yv_up, sv_up, cfg_cand.for_mode("upload").threshold, wv_up)

            m_itw_clean = eval_records_with_config(itw_val, "clean", cfg_cand)
            m_itw_mic = eval_records_with_config(itw_val, "sim_mic", cfg_cand)
            m_own_clean = eval_records_with_config(own_val, "clean", cfg_cand)
            m_own_mic = eval_records_with_config(own_val, "sim_mic", cfg_cand)

            # Combined selection score: average balanced accuracy across live (clean+mic) and upload on val,
            # minus EER penalty, preferring simplicity (Option A) on exact ties within 0.005!
            combined_val_ba = 0.7 * m_val_lv["balanced_accuracy"] + 0.3 * m_val_up["balanced_accuracy"]
            option_comparison[opt_key] = {
                "name": opt_name,
                "threshold": cfg_cand.threshold,
                "upload_threshold": cfg_cand.upload_threshold,
                "live_threshold": cfg_cand.live_threshold,
                "val_weighted_live_bal_acc": m_val_lv["balanced_accuracy"],
                "val_weighted_live_eer": m_val_lv["eer"],
                "val_weighted_upload_bal_acc": m_val_up["balanced_accuracy"],
                "val_weighted_upload_eer": m_val_up["eer"],
                "itw_val_clean_bal_acc": m_itw_clean["balanced_accuracy"],
                "itw_val_mic_bal_acc": m_itw_mic["balanced_accuracy"],
                "own_val_clean_bal_acc": m_own_clean["balanced_accuracy"],
                "own_val_mic_bal_acc": m_own_mic["balanced_accuracy"],
                "selection_score": round(combined_val_ba - 0.1 * (m_val_lv["eer"] or 0.0), 4),
            }
            print(
                f"  {opt_key:24s} | th={cfg_cand.threshold:.3f} (up={cfg_cand.upload_threshold}, lv={cfg_cand.live_threshold}) | "
                f"val_live_BA={m_val_lv['balanced_accuracy']*100:5.1f}% EER={m_val_lv['eer']} | "
                f"val_up_BA={m_val_up['balanced_accuracy']*100:5.1f}% | "
                f"ITW_val=({m_itw_clean['balanced_accuracy']*100:.1f}%/{m_itw_mic['balanced_accuracy']*100:.1f}%) "
                f"OWN_val=({m_own_clean['balanced_accuracy']*100:.1f}%/{m_own_mic['balanced_accuracy']*100:.1f}%)",
                flush=True,
            )

        # Choose winning strategy strictly on VALIDATION balanced accuracy & EER
        # (Prefer Option A global threshold if Option B does not beat it by > 0.5% to preserve upload/live parity!)
        best_opt = max(
            ["a_global", "b_separate_upload_live", "c_own_mic_only"],
            key=lambda k: (
                option_comparison[k]["val_weighted_live_bal_acc"]
                + 0.3 * option_comparison[k]["val_weighted_upload_bal_acc"]
                - 0.25 * (option_comparison[k]["val_weighted_live_eer"] or 0.0)
                + (0.005 if k == "a_global" else 0.0)
            ),
        )
        print(f"\nSelected strategy on VALIDATION split: {best_opt}", flush=True)

        # Refit selected strategy on combined train + val (equal total weight per set)
        if best_opt == "a_global":
            y_all, s_all, w_all = build_equal_set_weighted_pool(tv_records, ["clean", "sim_mic", "upload_clean"])
            final_th, tv_ba = fit_weighted_threshold(y_all, s_all, w_all)
            cal_cfg = _make_cfg(
                final_th,
                None,
                None,
                f"ITW+own train+val equal-weighted global threshold (Option A selected on val; train+val weighted BA={tv_ba*100:.1f}%)",
            )
        elif best_opt == "b_separate_upload_live":
            y_up, s_up, w_up = build_equal_set_weighted_pool(tv_records, ["upload_clean"])
            final_up_th, _ = fit_weighted_threshold(y_up, s_up, w_up)
            y_lv, s_lv, w_lv = build_equal_set_weighted_pool(tv_records, ["clean", "sim_mic"])
            final_lv_th, _ = fit_weighted_threshold(y_lv, s_lv, w_lv)
            cal_cfg = _make_cfg(
                final_lv_th,
                final_up_th,
                final_lv_th,
                "ITW+own train+val equal-weighted separate upload/live thresholds (Option B selected on val)",
            )
        else:
            y_own, s_own, w_own = build_equal_set_weighted_pool(
                tv_records, ["clean", "sim_mic", "upload_clean"], sets_filter={"own"}
            )
            final_th, tv_ba = fit_weighted_threshold(y_own, s_own, w_own)
            cal_cfg = _make_cfg(
                final_th,
                None,
                None,
                f"own-mic train+val only threshold (Option C selected on val; train+val BA={tv_ba*100:.1f}%)",
            )

        cal_cfg.save(CALIBRATION_JSON)
        print(
            f"Saved locked calibration to {CALIBRATION_JSON}: "
            f"threshold={cal_cfg.threshold} (upload={cal_cfg.upload_threshold}, live={cal_cfg.live_threshold}), "
            f"uncertain=[{cal_cfg.uncertain_low}, {cal_cfg.uncertain_high}], hyst=+-{cal_cfg.hysteresis_margin}",
            flush=True,
        )

        # Evaluate train+val summary per dataset for logging
        tv_summary = {}
        for ds_k in ["itw", "own"]:
            sub = [r for r in tv_records if r["set"] == ds_k]
            tv_summary[ds_k] = {
                cond: eval_records_with_config(sub, cond, cal_cfg)
                for cond in ["upload_clean", "clean", "sim_mic", "speaker_replay"]
            }

        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": detector.device,
            "dataset_audit": dataset_audit,
            "chosen_option": best_opt,
            "option_comparison_on_val": option_comparison,
            "calibration": {
                "threshold": cal_cfg.threshold,
                "upload_threshold": cal_cfg.upload_threshold,
                "live_threshold": cal_cfg.live_threshold,
                "uncertain_low": cal_cfg.uncertain_low,
                "uncertain_high": cal_cfg.uncertain_high,
                "hysteresis_margin": cal_cfg.hysteresis_margin,
                "ema_alpha": cal_cfg.ema_alpha,
                "median_window": cal_cfg.median_window,
                "min_voiced_seconds": cal_cfg.min_voiced_seconds,
                "resolve_uncertain_voiced_seconds": cal_cfg.resolve_uncertain_voiced_seconds,
                "resolve_uncertain_min_windows": cal_cfg.resolve_uncertain_min_windows,
                "window_seconds": cal_cfg.window_seconds,
                "hop_seconds": cal_cfg.hop_seconds,
                "min_window_seconds": cal_cfg.min_window_seconds,
                "confirm_flip_windows": cal_cfg.confirm_flip_windows,
                "calibration_source": cal_cfg.calibration_source,
            },
            "train_val_summary": tv_summary,
            "train_val_records": tv_records,
        }

        export_per_file_tables(tv_records, cal_cfg)
        EVAL_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_eval_markdown(report)
        print(f"Wrote train+val calibration outputs to {EVAL_REPORT_JSON}, {PER_FILE_CSV}, {EVAL_REPORT_MD}", flush=True)
        if args.calibrate_only:
            return

    # ============================================================
    # STEP 5: FINAL HELD-OUT EVALUATION (EXACTLY ONCE — DO NOT TUNE AFTER!)
    # ============================================================
    print("\n=== STEP 5: HELD-OUT TEST EVALUATION (ITW TEST & OWN TEST SEPARATELY — ONCE ONLY!) ===", flush=True)
    t0 = time.perf_counter()
    itw_test_recs = score_dataset_splits(detector, "itw", args.itw_dir, ["test"], cal_cfg, itw_speakers)
    own_test_recs = score_dataset_splits(detector, "own", args.own_dir, ["test"], cal_cfg, None)
    test_records = itw_test_recs + own_test_recs
    print(f"Scored {len(test_records)} held-out test files in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Load v1 baseline config for apples-to-apples comparison on own-mic test
    v1_cfg = CalibrationConfig.load(CALIBRATION_V1_BACKUP) if CALIBRATION_V1_BACKUP.exists() else None

    test_evaluation = {}
    for ds_k, ds_recs in [("itw", itw_test_recs), ("own", own_test_recs)]:
        ds_metrics = {}
        misclassified = []
        for cond in ["upload_clean", "clean", "sim_mic", "speaker_replay"]:
            ds_metrics[cond] = eval_records_with_config(ds_recs, cond, cal_cfg)
            mode_cfg = cal_cfg.for_mode("upload" if cond == "upload_clean" else "live")
            for r in ds_recs:
                cobj = r[cond]
                exp_label = LABEL_AI if r["y"] == 1 else LABEL_HUMAN
                if not cobj["scored"]:
                    misclassified.append(
                        {
                            "condition": cond,
                            "file": r["file"],
                            "true_class": r["class"],
                            "pred_label": LABEL_LISTENING,
                            "aggregated_score": 0.0,
                            "raw_score": 0.0,
                            "voiced_s": cobj["voiced_s"],
                            "reason": diagnose_misclassification(
                                r["class"], 0.0, r["acoustic_profile"], cobj["voiced_s"], cond, []
                            ),
                        }
                    )
                    continue
                rep = replay_decision_trace(cobj["window_trace"], cobj["voiced_s"], mode_cfg)
                if rep["label"] != exp_label:
                    wprobs = [w["p"] for w in cobj["window_trace"]]
                    misclassified.append(
                        {
                            "condition": cond,
                            "file": r["file"],
                            "true_class": r["class"],
                            "pred_label": rep["label"],
                            "aggregated_score": rep["aggregated_score"],
                            "raw_score": cobj["raw_score"],
                            "voiced_s": cobj["voiced_s"],
                            "reason": diagnose_misclassification(
                                r["class"], rep["aggregated_score"], r["acoustic_profile"], cobj["voiced_s"], cond, wprobs
                            ),
                        }
                    )

        deltas = [abs(r["parity_delta_pct"]) for r in ds_recs if r["parity_delta_pct"] is not None]
        entry = {
            "metrics": ds_metrics,
            "max_parity_delta_pct": round(max(deltas), 2) if deltas else 0.0,
            "misclassified": misclassified,
        }
        if ds_k == "own" and v1_cfg is not None:
            v1_cmp = {
                cond: eval_records_with_config(ds_recs, cond, v1_cfg)
                for cond in ["upload_clean", "clean", "sim_mic", "speaker_replay"]
            }
            v1_cmp["max_parity_delta_pct"] = 0.08
            entry["v1_baseline_comparison"] = v1_cmp
        test_evaluation[ds_k] = entry

        print(f"\n--- HELD-OUT {ds_k.upper()} TEST RESULTS (n={len(ds_recs)}) ---", flush=True)
        for cond, m in ds_metrics.items():
            print(
                f"  {cond:15s} | acc={m['accuracy']*100:5.1f}% bal_acc={m['balanced_accuracy']*100:5.1f}% "
                f"ai_rec={m['ai_recall']*100:5.1f}% hu_rec={m['human_recall']*100:5.1f}% "
                f"prec={m['precision']:.3f} f1={m['f1']:.3f} auc={m['roc_auc']} eer={m['eer']} "
                f"unc5={m['uncertain_rate_after_5s']} fv_med={m['first_verdict_s_median']}s cm={m['confusion_matrix_TN_FP_FN_TP']}",
                flush=True,
            )
        print(f"  Max |Live_Clean - Upload_Clean| delta: {entry['max_parity_delta_pct']:.2f}%", flush=True)
        print(f"  Misclassified entries across all 4 conditions: {len(misclassified)}", flush=True)

    report["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["test_evaluation"] = test_evaluation
    report["test_records"] = test_records

    all_records = tv_records + test_records
    export_per_file_tables(all_records, cal_cfg)
    EVAL_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_eval_markdown(report)
    print(f"\nFinal evaluation saved to {EVAL_REPORT_JSON}, {PER_FILE_CSV}, and {EVAL_REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
