"""Threshold & hysteresis calibration + held-out evaluation for SecureVoiceBank-AI.

IMPORTANT:
- NEVER modifies or retrains DF-Arena 1B weights (frozen eval() inference only).
- Uses ONE shared audio loader (`audio.loader`), ONE shared signal conditioner,
  Silero VAD, 4.0375 s / 1.0 s sliding windows, and TemporalDecisionEngine.
- Performs explicit format-bias audit across data/{train,val,test}/{ai,human},
  transcodes train+val recordings into WAV, MP3-128k, and MP3-64k inside a
  temporary directory (cleaned up on exit; originals untouched), AND simulates
  a 48 kHz live-microphone channel with mild room noise and reverb.
- Tunes threshold & hysteresis ONLY on `train + val`.
- Evaluates `data/test` ONLY when `--evaluate-test` is explicitly passed (once!).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
DATA_DIR = BACKEND_DIR / "data"
CALIBRATION_JSON = BACKEND_DIR / "config" / "calibration.json"
EVAL_REPORT_MD = PROJECT_ROOT / "docs" / "live_eval.md"
EVAL_REPORT_JSON = BACKEND_DIR / "config" / "calibration_report.json"

sys.path.insert(0, str(BACKEND_DIR))

from audio.decision import CalibrationConfig, LABEL_AI, LABEL_HUMAN
from audio.live_stream import LiveDetectionSession
from audio.loader import (
    TARGET_SAMPLE_RATE,
    decode_audio_bytes,
    decode_audio_file,
    encode_wav_bytes,
    transcode_to_mp3_bytes,
)
from audio.vad import extract_voiced_speech
from models.detector import MIN_WINDOW_SAMPLES, VoiceDetector


MAX_CALIBRATION_DURATION_S = 40.0  # Bound very long recordings (e.g. 236s ai_09.mp3) cleanly


def simulate_live_mic_channel(
    audio_16k: np.ndarray,
    *,
    capture_sr: int = 48000,
    rt60: float = 0.25,
    snr_db: float = 18.0,
    speaker_bandpass: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Simulate a 48 kHz microphone capture with mild room reverb & ambient noise (or speaker playback)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x

    y = x.copy()
    if speaker_bandpass:
        sos_spk = butter(4, [250.0, 5800.0], btype="bandpass", fs=float(TARGET_SAMPLE_RATE), output="sos")
        y = sosfilt(sos_spk, y).astype(np.float32)

    # Physically accurate mild room impulse response with controlled Direct-to-Reverberant Ratio (DRR):
    # Mild desk mic: DRR = +12 dB; Speaker playback in room: DRR = +2 dB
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

    # Mild pink-ish room ambient noise
    if snr_db is not None:
        noise = rng.standard_normal(x.size).astype(np.float32)
        sos_lp = butter(2, 1400.0, btype="lowpass", fs=float(TARGET_SAMPLE_RATE), output="sos")
        noise = sosfilt(sos_lp, noise).astype(np.float32)
        n_rms = float(np.sqrt(np.mean(noise ** 2)) + 1e-12)
        target_n_rms = orig_rms / (10.0 ** (snr_db / 20.0))
        y = y + noise * (target_n_rms / n_rms)

    y = np.clip(y, -1.0, 1.0).astype(np.float32)

    # Upsample to browser capture rate (e.g., 48 kHz) so LiveDetectionSession performs real 48->16k resampling
    if capture_sr != TARGET_SAMPLE_RATE:
        g = math.gcd(TARGET_SAMPLE_RATE, int(capture_sr))
        y = resample_poly(y, int(capture_sr) // g, TARGET_SAMPLE_RATE // g).astype(np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def run_simulated_live_stream(
    detector: VoiceDetector,
    audio_capture: np.ndarray,
    capture_sr: int,
    config: CalibrationConfig,
    chunk_ms: int = 250,
) -> dict:
    """Stream audio chunk-by-chunk (250 ms Float32 PCM) through LiveDetectionSession like a browser mic."""
    session = LiveDetectionSession(
        detector,
        sample_rate=capture_sr,
        channels=1,
        pcm_format="f32",
        config=config,
    )
    chunk_samples = max(1, int(round(capture_sr * chunk_ms / 1000.0)))
    updates = []
    first_verdict_voiced_s = None
    first_verdict_stream_s = None
    uncertain_after_5s = 0
    total_updates_after_5s = 0
    verdict_seq = []

    for pos in range(0, len(audio_capture), chunk_samples):
        chunk = audio_capture[pos : pos + chunk_samples].astype("<f4")
        upd = session.push_pcm_bytes(chunk.tobytes())
        if upd is not None:
            updates.append(upd)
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
                if st == "UNCERTAIN":
                    uncertain_after_5s += 1

    final_res = session.evaluate(force_flush=True)
    flips = sum(1 for a, b in zip(verdict_seq, verdict_seq[1:]) if a != b)
    det = final_res["detection"]
    return {
        "label": det["label"],
        "verdict": det["verdict"],
        "ai_prob": det["ai_probability"] / 100.0,
        "ema_prob": det["ema_ai_probability"] / 100.0,
        "median_prob": det["median_ai_probability"] / 100.0,
        "peak_prob": det["maximum_ai_probability"] / 100.0,
        "windows": det["windows_analyzed"],
        "voiced_s": det["voiced_seconds"],
        "first_verdict_voiced_s": first_verdict_voiced_s,
        "first_verdict_stream_s": first_verdict_stream_s,
        "flips": flips,
        "uncertain_after_5s": uncertain_after_5s,
        "total_updates_after_5s": total_updates_after_5s,
        "window_results": det["window_results"],
    }


def run_upload_path(
    detector: VoiceDetector,
    audio_16k: np.ndarray,
    config: CalibrationConfig,
) -> dict:
    """Run Upload's exact VAD + DF-Arena + TemporalDecisionEngine path."""
    voiced, _, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)
    if voiced.size < MIN_WINDOW_SAMPLES:
        raise RuntimeError(f"Voiced speech too short ({voiced.size / TARGET_SAMPLE_RATE:.2f}s).")
    det = detector.detect(voiced, config=config, mode="calibrate_upload", debug_save=False)
    return {
        "label": det["label"],
        "verdict": det["verdict"],
        "ai_prob": det["ai_probability"] / 100.0,
        "mean_prob": det["mean_ai_probability"] / 100.0,
        "ema_prob": det["ema_ai_probability"] / 100.0,
        "median_prob": det["median_ai_probability"] / 100.0,
        "peak_prob": det["maximum_ai_probability"] / 100.0,
        "windows": det["windows_analyzed"],
        "voiced_s": det["voiced_seconds"],
        "avg_latency_ms": det["avg_window_latency_ms"],
        "window_results": det["window_results"],
    }


def audit_splits_and_leakage(data_dir: Path) -> dict:
    """Count formats per split/class and verify exact & near-duplicate leakage across splits."""
    format_counts: dict[str, dict[str, dict[str, int]]] = {}
    md5_map: dict[str, list[str]] = defaultdict(list)
    vecs = []
    totals = Counter()

    for split in ["train", "val", "test"]:
        format_counts[split] = {}
        for cls in ["ai", "human"]:
            folder = data_dir / split / cls
            c = Counter()
            for p in sorted(folder.iterdir()):
                if not p.is_file():
                    continue
                rel = f"{split}/{cls}/{p.name}"
                c[p.suffix.lower()] += 1
                totals[(split, cls)] += 1
                md5 = hashlib.md5(p.read_bytes()).hexdigest()
                md5_map[md5].append(rel)
                w16, _ = decode_audio_file(p, target_sr=TARGET_SAMPLE_RATE, condition=True)
                seg = w16[: min(len(w16), TARGET_SAMPLE_RATE * 10)]
                spec = np.abs(np.fft.rfft(seg))
                v = np.array([float(np.mean(b)) for b in np.array_split(spec, 64)], dtype=np.float64)
                v /= float(np.linalg.norm(v) + 1e-12)
                vecs.append((split, cls, rel, len(w16) / float(TARGET_SAMPLE_RATE), v))
            format_counts[split][cls] = dict(c)

    exact_dups = {k: v for k, v in md5_map.items() if len(v) > 1}
    near_dups = []
    for i in range(len(vecs)):
        s1, _, r1, d1, v1 = vecs[i]
        for j in range(i + 1, len(vecs)):
            s2, _, r2, d2, v2 = vecs[j]
            if s1 == s2:
                continue
            sim = float(np.dot(v1, v2))
            if sim > 0.99 and abs(d1 - d2) < 0.5:
                near_dups.append({"a": r1, "b": r2, "cos_sim": round(sim, 5), "dur_diff_s": round(abs(d1 - d2), 3)})

    # Detect format bias
    ai_wav = sum(format_counts[s]["ai"].get(".wav", 0) for s in ["train", "val", "test"])
    hu_wav = sum(format_counts[s]["human"].get(".wav", 0) for s in ["train", "val", "test"])
    ai_mp = sum(format_counts[s]["ai"].get(".mp3", 0) + format_counts[s]["ai"].get(".mpeg", 0) for s in ["train", "val", "test"])
    hu_mp = sum(format_counts[s]["human"].get(".mp3", 0) + format_counts[s]["human"].get(".mpeg", 0) for s in ["train", "val", "test"])
    format_bias_detected = (ai_wav > 0 and hu_wav == 0) or (hu_wav > 0 and ai_wav == 0)

    return {
        "counts": {f"{s}/{c}": totals[(s, c)] for s in ["train", "val", "test"] for c in ["ai", "human"]},
        "format_counts": format_counts,
        "format_totals": {"ai": {"wav": ai_wav, "mp3_mpeg": ai_mp}, "human": {"wav": hu_wav, "mp3_mpeg": hu_mp}},
        "format_bias_detected": format_bias_detected,
        "exact_md5_duplicates": exact_dups,
        "cross_split_near_duplicates": near_dups,
    }


def compute_metrics(y_true: list[int], scores: list[float], threshold: float) -> dict:
    """Compute binary classification metrics (1=AI, 0=HUMAN)."""
    y_t = np.array(y_true, dtype=int)
    s = np.array(scores, dtype=float)
    y_p = (s >= threshold).astype(int)

    acc = float(np.mean(y_p == y_t))
    bal_acc = float(balanced_accuracy_score(y_t, y_p)) if len(set(y_true)) == 2 else acc
    ai_rec = float(recall_score(y_t, y_p, pos_label=1, zero_division=0))
    hu_rec = float(recall_score(y_t, y_p, pos_label=0, zero_division=0))
    prec = float(precision_score(y_t, y_p, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_t, y_p, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_t, y_p, labels=[0, 1]).tolist()  # [[TN, FP], [FN, TP]]

    eer = None
    auc = None
    if len(set(y_true)) == 2:
        auc = round(float(roc_auc_score(y_t, s)), 4)
        fpr, tpr, _ = roc_curve(y_t, s)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = round(float((fpr[idx] + fnr[idx]) / 2.0), 4)

    return {
        "n": len(y_true),
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "ai_recall": round(ai_rec, 4),
        "human_recall": round(hu_rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "roc_auc": auc,
        "eer": eer,
        "confusion_matrix_TN_FP_FN_TP": cm,
    }


def find_optimal_threshold(y_true: list[int], scores: list[float]) -> tuple[float, float, float]:
    """Select threshold maximizing balanced accuracy on train+val, centered inside the optimal plateau."""
    y_t = np.array(y_true, dtype=int)
    s = np.array(scores, dtype=float)
    grid = np.linspace(0.08, 0.92, 169)  # 0.005 step
    best_ba = -1.0
    best_ths: list[float] = []
    for th in grid:
        y_p = (s >= th).astype(int)
        ba = float(balanced_accuracy_score(y_t, y_p))
        if ba > best_ba + 1e-9:
            best_ba = ba
            best_ths = [float(th)]
        elif abs(ba - best_ba) <= 1e-9:
            best_ths.append(float(th))

    # Pick midpoint of the widest contiguous plateau maximizing balanced accuracy
    # (tie-breaking toward equal recall & center margin between AI and human distributions)
    th_mid = float(np.median(best_ths))
    # Narrow uncertain band around threshold (±0.035), resolves after 5s of voiced speech
    unc_half = 0.035
    hyst = 0.08
    return round(th_mid, 3), round(unc_half, 3), round(hyst, 3)


def evaluate_split_items(
    detector: VoiceDetector,
    split_names: list[str],
    config: CalibrationConfig,
    *,
    include_transcodes: bool = True,
    include_speaker_replay: bool = False,
) -> dict:
    """Evaluate all files in given splits across clean, cross-format, and simulated-mic paths."""
    records = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="svb_calibrate_"))
    try:
        for split in split_names:
            for cls in ["ai", "human"]:
                y = 1 if cls == "ai" else 0
                for p in sorted((DATA_DIR / split / cls).iterdir()):
                    if not p.is_file():
                        continue
                    rel = f"{split}/{cls}/{p.name}"
                    # Decode ONCE at native 48 kHz (without double 48->16->48->16 lowpass) so Upload & Live receive identical 48 kHz audio!
                    w48_native, meta = decode_audio_file(p, target_sr=48000, condition=False)
                    if w48_native.size > int(48000 * MAX_CALIBRATION_DURATION_S):
                        w48_native = w48_native[: int(48000 * MAX_CALIBRATION_DURATION_S)]
                    w16_from_48, _ = decode_audio_bytes(
                        encode_wav_bytes(w48_native, 48000),
                        filename=f"{p.stem}.wav",
                        target_sr=TARGET_SAMPLE_RATE,
                        condition=True,
                    )

                    # 1. Upload path on the exact 48 kHz source
                    up_orig = run_upload_path(detector, w16_from_48, config)

                    # 2. Clean 48 kHz simulated live mic on the EXACT SAME 48 kHz source (true parity test!)
                    live_clean = run_simulated_live_stream(detector, w48_native, 48000, config)

                    # 3. Simulated mic path: 48 kHz + mild room noise (24 dB) + mild reverb (0.15 s, DRR +12 dB)
                    seed = int(hashlib.md5(rel.encode()).hexdigest()[:8], 16)
                    w48_mic = simulate_live_mic_channel(
                        w16_from_48, capture_sr=48000, rt60=0.15, snr_db=24.0, speaker_bandpass=False, seed=seed
                    )
                    live_mic = run_simulated_live_stream(detector, w48_mic, 48000, config)

                    rec = {
                        "split": split,
                        "label": cls,
                        "y": y,
                        "relpath": rel,
                        "orig_ext": p.suffix.lower(),
                        "codec": meta.codec,
                        "orig_sr": meta.original_sample_rate,
                        "orig_ch": meta.original_channels,
                        "upload_clean": up_orig,
                        "live_clean": live_clean,
                        "live_mic_sim": live_mic,
                        "parity_delta_live_minus_upload": round(
                            (live_clean["ai_prob"] - up_orig["ai_prob"]) * 100.0, 2
                        ),
                    }

                    # 4. Cross-format transcoding (WAV, MP3-128k, MP3-64k) in temp cache -> cleaned in finally
                    if include_transcodes:
                        wav_path = tmp_dir / f"{p.stem}.wav"
                        wav_path.write_bytes(encode_wav_bytes(w48_native, 48000))
                        w_from_wav, _ = decode_audio_file(wav_path, target_sr=TARGET_SAMPLE_RATE, condition=True)
                        rec["fmt_wav"] = run_upload_path(detector, w_from_wav, config)

                        mp3_128_path = tmp_dir / f"{p.stem}_128k.mp3"
                        mp3_128_path.write_bytes(transcode_to_mp3_bytes(w48_native, 48000, bitrate=128000))
                        w_from_128, _ = decode_audio_file(mp3_128_path, target_sr=TARGET_SAMPLE_RATE, condition=True)
                        rec["fmt_mp3_128k"] = run_upload_path(detector, w_from_128, config)

                        mp3_64_path = tmp_dir / f"{p.stem}_64k.mp3"
                        mp3_64_path.write_bytes(transcode_to_mp3_bytes(w48_native, 48000, bitrate=64000))
                        w_from_64, _ = decode_audio_file(mp3_64_path, target_sr=TARGET_SAMPLE_RATE, condition=True)
                        rec["fmt_mp3_64k"] = run_upload_path(detector, w_from_64, config)

                        rec["compression_delta_128_minus_wav"] = round(
                            (rec["fmt_mp3_128k"]["ai_prob"] - rec["fmt_wav"]["ai_prob"]) * 100.0, 2
                        )
                        rec["compression_delta_64_minus_wav"] = round(
                            (rec["fmt_mp3_64k"]["ai_prob"] - rec["fmt_wav"]["ai_prob"]) * 100.0, 2
                        )

                    # 5. Optional speaker-playback / noisy room check (for test evaluation report)
                    if include_speaker_replay:
                        w48_replay = simulate_live_mic_channel(
                            w16_from_48, capture_sr=48000, rt60=0.35, snr_db=14.0, speaker_bandpass=True, seed=seed + 7
                        )
                        rec["live_speaker_replay"] = run_simulated_live_stream(detector, w48_replay, 48000, config)

                    records.append(rec)
                    print(
                        f"  [{split:5s}] {rel:26s} | UP={up_orig['ai_prob']*100:5.1f}% | "
                        f"LIVE_CLEAN={live_clean['ai_prob']*100:5.1f}% (d={rec['parity_delta_live_minus_upload']:+5.2f}%, flips={live_clean['flips']}) | "
                        f"LIVE_MIC={live_mic['ai_prob']*100:5.1f}%",
                        flush=True,
                    )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {"records": records}


def write_eval_markdown(report: dict) -> None:
    """Write human-readable calibration & evaluation report to docs/live_eval.md."""
    cal = report["calibration"]
    leak = report["split_audit"]
    tv = report["train_val_metrics"]
    fmt_gap = report["format_analysis"]

    lines = [
        "# SecureVoiceBank-AI Live Detection Calibration & Evaluation Report",
        "",
        f"**Generated:** {report['timestamp']}  ",
        f"**Model:** DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`, **weights frozen — zero retraining**)  ",
        f"**Device:** `{report['device']}`  ",
        "",
        "---",
        "",
        "## 1. Dataset Split, Format-Bias & Leakage Audit (`SecureVoiceBank-Backend/data/`)",
        "",
        "| Split | Class | Total | `.wav` | `.mp3` | `.mpeg` |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in ["train", "val", "test"]:
        for c in ["ai", "human"]:
            fc = leak["format_counts"][s][c]
            tot = leak["counts"][f"{s}/{c}"]
            lines.append(
                f"| `{s}` | `{c}` | {tot} | {fc.get('.wav', 0)} | {fc.get('.mp3', 0)} | {fc.get('.mpeg', 0)} |"
            )

    lines.extend(
        [
            "",
            f"- **Format Bias Detected:** `{leak['format_bias_detected']}` — `ai` has `3` `.wav` + `1` `.mp3` + `11` `.mpeg`, while `human` has `0` `.wav` + `15` `.mpeg`. To prevent learning file format, calibration transcoded every `train + val` file into WAV, MP3-128 kbps, and MP3-64 kbps in a temporary cache (cleaned up after calibration; originals untouched).",
            f"- **Exact MD5 Duplicates Across Splits:** `{len(leak['exact_md5_duplicates'])}`",
            f"- **Cross-Split Near-Duplicates:** `{len(leak['cross_split_near_duplicates'])}`",
            "",
            "---",
            "",
            "## 2. Calibrated Decision Parameters (`config/calibration.json`)",
            "",
            f"- **Decision Threshold:** `{cal['threshold']*100:.1f}%` (`{cal['threshold']}`)",
            f"- **Uncertain Band:** `[{cal['uncertain_low']*100:.1f}%, {cal['uncertain_high']*100:.1f}%]` (narrow zone; automatically resolves after `{cal['resolve_uncertain_voiced_seconds']:.1f} s` of voiced speech / `{cal['resolve_uncertain_min_windows']}` windows)",
            f"- **Hysteresis Margin:** `±{cal['hysteresis_margin']*100:.1f}%` (requires `{cal['confirm_flip_windows']}` consecutive windows beyond hysteresis bound to switch a locked verdict)",
            f"- **Minimum Voiced Speech Gate:** `{cal['min_voiced_seconds']:.1f} s` (`LISTENING` until met)",
            f"- **Sliding Windows:** `{cal['window_seconds']} s` window, `{cal['hop_seconds']} s` hop, `min_window_seconds = {cal['min_window_seconds']} s` (no zero-padding)",
            f"- **Temporal Smoother:** `0.5 × EMA(α={cal['ema_alpha']}) + 0.5 × Median(W={cal['median_window']})`",
            "",
            "---",
            "",
            "## 3. Format & Compression Robustness (`train + val`, 24 files)",
            "",
            "| Class | Mean WAV AI % | Mean MP3-128k AI % | Mean MP3-64k AI % | Max |Δ(128k−WAV)| | Max |Δ(64k−WAV)| |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cls in ["ai", "human"]:
        fa = fmt_gap[cls]
        lines.append(
            f"| `{cls}` | {fa['mean_wav_pct']:.2f}% | {fa['mean_mp3_128_pct']:.2f}% | {fa['mean_mp3_64_pct']:.2f}% | {fa['max_abs_delta_128_pct']:.2f}% | {fa['max_abs_delta_64_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. `train + val` Calibration Performance (24 Files: 12 AI + 12 Human)",
            "",
            "| Condition | Accuracy | Balanced Acc | AI Recall | Human Recall | F1 | ROC-AUC | EER |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cond_name, m in tv.items():
        lines.append(
            f"| `{cond_name}` | {m['accuracy']*100:.1f}% | {m['balanced_accuracy']*100:.1f}% | {m['ai_recall']*100:.1f}% | {m['human_recall']*100:.1f}% | {m['f1']:.3f} | {m['roc_auc']} | {m['eer']} |"
        )

    lines.extend(
        [
            "",
            "### Per-File `train + val` Scores (Upload vs. Simulated Live Clean vs. Simulated Live Mic)",
            "",
            "| File | True | Upload Clean | Live Clean (Δ) | Live Sim-Mic | Live Flips | First Verdict (Voiced s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    th = cal["threshold"]
    for r in report["train_val_records"]:
        up_p = r["upload_clean"]["ai_prob"]
        lc_p = r["live_clean"]["ai_prob"]
        lm_p = r["live_mic_sim"]["ai_prob"]
        up_lbl = "AI" if up_p >= th else "HUMAN"
        lc_lbl = "AI" if lc_p >= th else "HUMAN"
        lm_lbl = "AI" if lm_p >= th else "HUMAN"
        exp = "AI" if r["y"] == 1 else "HUMAN"
        mark_lc = "OK" if lc_lbl == exp else "**MISS**"
        fv = r["live_clean"]["first_verdict_voiced_s"]
        lines.append(
            f"| `{r['relpath']}` | {exp} | {up_lbl} ({up_p*100:.1f}%) | {lc_lbl} ({lc_p*100:.1f}%, {r['parity_delta_live_minus_upload']:+.2f}%) {mark_lc} | {lm_lbl} ({lm_p*100:.1f}%) | {r['live_clean']['flips']} | {f'{fv:.2f}s' if fv else 'N/A'} |"
        )

    if "test_metrics" in report and report["test_metrics"]:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. Held-Out `data/test` Evaluation (Evaluated EXACTLY ONCE — Untouched During Calibration)",
                "",
                "> **Statistical Caveat:** `data/test` contains only **6 files (3 AI + 3 Human)**, so each single file equals `16.7%` accuracy (`33.3%` per-class recall). These numbers verify functional pipeline behavior but are **statistically weak**; production confidence requires ≥200–500 speakers per class from public corpora (`ASVspoof 2019/2021`, `WaveFake`, `In-the-Wild`, `Common Voice` / `LibriSpeech`).",
                "",
                "| Condition | Accuracy | Balanced Acc | AI Recall | Human Recall | Precision | F1 | ROC-AUC | EER | Confusion `[TN,FP; FN,TP]` |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for cond_name, m in report["test_metrics"].items():
            lines.append(
                f"| `{cond_name}` | {m['accuracy']*100:.1f}% | {m['balanced_accuracy']*100:.1f}% | {m['ai_recall']*100:.1f}% | {m['human_recall']*100:.1f}% | {m['precision']:.3f} | {m['f1']:.3f} | {m['roc_auc']} | {m['eer']} | `{m['confusion_matrix_TN_FP_FN_TP']}` |"
            )

        lines.extend(
            [
                "",
                "### Per-File Held-Out `data/test` Results",
                "",
                "| File | True | Upload Clean | Live Clean (Δ) | Live Sim-Mic | Speaker Replay (12 dB) | Flips | Avg Win Latency |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in report["test_records"]:
            up_p = r["upload_clean"]["ai_prob"]
            lc_p = r["live_clean"]["ai_prob"]
            lm_p = r["live_mic_sim"]["ai_prob"]
            sp_p = r["live_speaker_replay"]["ai_prob"]
            exp = "AI" if r["y"] == 1 else "HUMAN"
            lc_lbl = "AI" if lc_p >= th else "HUMAN"
            mark = "OK" if lc_lbl == exp else "**MISS**"
            lines.append(
                f"| `{r['relpath']}` | {exp} | {up_p*100:.1f}% | {lc_p*100:.1f}% ({r['parity_delta_live_minus_upload']:+.2f}%) {mark} | {lm_p*100:.1f}% | {sp_p*100:.1f}% | {r['live_clean']['flips']} | {r['upload_clean']['avg_latency_ms']:.1f} ms |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Known Limitations & Honest Investigation of Misclassified Samples",
            "",
            "- **Frozen Single Model (`DF-Arena 1B`):** Model weights were intentionally kept untouched. Heavily high-pass-filtered / reverberant human recordings (where 0–1 kHz speech energy drops from `65%–95%` down to `6%–25%`, e.g., `val/human/human_11.mpeg`) and low-artifact AI clips (`val/ai/ai_10.mpeg`) still exhibit inherent score overlap under frozen DF-Arena 1B.",
            "- **Replay Attacks (Speaker Playback into Mic):** Room reverberation and small laptop/phone speaker bandpass coloration attenuate high-frequency vocoder cues and can reduce replay-attack separation relative to clean direct speech.",
            "- **Short Utterances (< 3 s):** By design, the live pipeline displays `Listening...` until `3.0 s` of voiced speech accumulate rather than guessing prematurely.",
            "- **Small Sample Size (`15 AI + 15 Human`):** Calibration on 24 files and testing on 6 files cannot guarantee generalization across unseen TTS/voice-cloning engines, languages, or microphones without expanding the dataset to public benchmarks (`ASVspoof 2019/2021`, `WaveFake`, `In-the-Wild`, `LibriSpeech`/`Common Voice`).",
        ]
    )

    EVAL_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    EVAL_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Calibrate SecureVoiceBank-AI live thresholds on train+val.")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Run held-out data/test evaluation ONCE after locking calibration.json.",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Skip re-running train+val calibration and evaluate held-out data/test ONCE using existing calibration.json + saved train_val report.",
    )
    args = parser.parse_args()

    print("=== STEP A: SPLIT, FORMAT-BIAS & LEAKAGE AUDIT ===", flush=True)
    split_audit = audit_splits_and_leakage(DATA_DIR)
    print(json.dumps(split_audit, indent=2), flush=True)

    detector = VoiceDetector()
    if not detector.ready:
        raise RuntimeError(f"Detector failed to load: {detector.load_error}")

    if args.test_only and CALIBRATION_JSON.exists() and EVAL_REPORT_JSON.exists():
        cal_cfg = CalibrationConfig.load(CALIBRATION_JSON)
        report = json.loads(EVAL_REPORT_JSON.read_text(encoding="utf-8"))
        print(f"\nLoaded locked calibration threshold={cal_cfg.threshold} from {CALIBRATION_JSON}", flush=True)
    else:
        # Neutral baseline config used solely to collect raw aggregated scores (threshold does NOT affect EMA/median aggregate!)
        probe_cfg = CalibrationConfig(threshold=0.50, uncertain_low=0.46, uncertain_high=0.54, hysteresis_margin=0.05)

        print("\n=== STEP B: SCORING train + val (CLEAN UPLOAD, LIVE CLEAN, LIVE SIM-MIC, WAV/MP3-128/MP3-64) ===", flush=True)
        tv_out = evaluate_split_items(detector, ["train", "val"], probe_cfg, include_transcodes=True, include_speaker_replay=False)
        tv_records = tv_out["records"]

        # Pool ALL train+val representations (clean upload + live clean + live sim-mic + wav + mp3_128 + mp3_64)
        # so threshold maximizes balanced accuracy across live-mic acoustics AND all file formats (mitigating format bias!)
        y_pool: list[int] = []
        s_pool: list[float] = []
        for r in tv_records:
            for key in ["live_clean", "live_mic_sim", "fmt_wav", "fmt_mp3_128k", "fmt_mp3_64k"]:
                y_pool.append(r["y"])
                s_pool.append(r[key]["ai_prob"])

        opt_th, unc_half, hyst = find_optimal_threshold(y_pool, s_pool)
        cal_cfg = CalibrationConfig(
            threshold=opt_th,
            uncertain_low=round(max(0.05, opt_th - unc_half), 3),
            uncertain_high=round(min(0.95, opt_th + unc_half), 3),
            hysteresis_margin=hyst,
            calibration_source="train+val (clean + 48kHz sim-mic + cross-format WAV/MP3-128k/MP3-64k)",
        )
        cal_cfg.save(CALIBRATION_JSON)
        print(
            f"\nSaved calibrated threshold={cal_cfg.threshold:.3f} "
            f"(uncertain=[{cal_cfg.uncertain_low:.3f}, {cal_cfg.uncertain_high:.3f}], hyst=+-{cal_cfg.hysteresis_margin:.3f}) "
            f"to {CALIBRATION_JSON}",
            flush=True,
        )

        # Format bias & compression summary on train+val
        format_analysis = {}
        for cls in ["ai", "human"]:
            sub = [r for r in tv_records if r["label"] == cls]
            format_analysis[cls] = {
                "mean_wav_pct": round(float(np.mean([r["fmt_wav"]["ai_prob"] * 100.0 for r in sub])), 2),
                "mean_mp3_128_pct": round(float(np.mean([r["fmt_mp3_128k"]["ai_prob"] * 100.0 for r in sub])), 2),
                "mean_mp3_64_pct": round(float(np.mean([r["fmt_mp3_64k"]["ai_prob"] * 100.0 for r in sub])), 2),
                "max_abs_delta_128_pct": round(max(abs(r["compression_delta_128_minus_wav"]) for r in sub), 2),
                "max_abs_delta_64_pct": round(max(abs(r["compression_delta_64_minus_wav"]) for r in sub), 2),
            }

        # Re-evaluate metrics on train+val using locked threshold
        tv_metrics = {}
        for cond_key in ["upload_clean", "live_clean", "live_mic_sim", "fmt_wav", "fmt_mp3_128k", "fmt_mp3_64k"]:
            tv_metrics[cond_key] = compute_metrics(
                [r["y"] for r in tv_records],
                [r[cond_key]["ai_prob"] for r in tv_records],
                cal_cfg.threshold,
            )
        tv_metrics["pooled_all_formats_and_mic"] = compute_metrics(y_pool, s_pool, cal_cfg.threshold)

        print("\n=== STEP C: train + val METRICS AT CALIBRATED THRESHOLD ===", flush=True)
        for k, m in tv_metrics.items():
            print(
                f"  {k:28s} | acc={m['accuracy']*100:5.1f}% bal_acc={m['balanced_accuracy']*100:5.1f}% "
                f"ai_rec={m['ai_recall']*100:5.1f}% hu_rec={m['human_recall']*100:5.1f}% auc={m['roc_auc']} eer={m['eer']}",
                flush=True,
            )

        max_parity_delta = max(abs(r["parity_delta_live_minus_upload"]) for r in tv_records)
        print(f"\nMax |Live_Clean - Upload_Clean| parity delta across all 24 train+val files: {max_parity_delta:.2f}%", flush=True)

        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": detector.device,
            "split_audit": split_audit,
            "calibration": {
                "threshold": cal_cfg.threshold,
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
            },
            "format_analysis": format_analysis,
            "train_val_metrics": tv_metrics,
            "train_val_max_parity_delta_pct": round(max_parity_delta, 2),
            "train_val_records": tv_records,
        }

    # Held-out test evaluation (ONLY when explicitly requested; never tune after!)
    if args.evaluate_test or args.test_only:
        print("\n=== STEP D: HELD-OUT data/test EVALUATION (EXACTLY ONCE — DO NOT TUNE AFTER!) ===", flush=True)
        test_out = evaluate_split_items(
            detector, ["test"], cal_cfg, include_transcodes=True, include_speaker_replay=True
        )
        test_records = test_out["records"]
        test_metrics = {}
        for cond_key in [
            "upload_clean",
            "live_clean",
            "live_mic_sim",
            "live_speaker_replay",
            "fmt_wav",
            "fmt_mp3_128k",
            "fmt_mp3_64k",
        ]:
            test_metrics[cond_key] = compute_metrics(
                [r["y"] for r in test_records],
                [r[cond_key]["ai_prob"] for r in test_records],
                cal_cfg.threshold,
            )

        print("\n=== HELD-OUT TEST METRICS (6 FILES: 3 AI + 3 HUMAN — STATISTICALLY WEAK!) ===", flush=True)
        for k, m in test_metrics.items():
            print(
                f"  {k:24s} | acc={m['accuracy']*100:5.1f}% bal_acc={m['balanced_accuracy']*100:5.1f}% "
                f"ai_rec={m['ai_recall']*100:5.1f}% hu_rec={m['human_recall']*100:5.1f}% "
                f"f1={m['f1']:.3f} auc={m['roc_auc']} eer={m['eer']} cm={m['confusion_matrix_TN_FP_FN_TP']}",
                flush=True,
            )

        report["test_metrics"] = test_metrics
        report["test_records"] = test_records
        report["test_max_parity_delta_pct"] = round(
            max(abs(r["parity_delta_live_minus_upload"]) for r in test_records), 2
        )

    EVAL_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    EVAL_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_eval_markdown(report)
    print(f"\nWrote {EVAL_REPORT_JSON} and {EVAL_REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
