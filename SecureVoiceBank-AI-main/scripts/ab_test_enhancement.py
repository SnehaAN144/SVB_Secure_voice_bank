"""Step 4 & Step 5: Evidence-Based Enhancement A/B Benchmark & Noise-Robust Calibration.

STRICT ANTI-LEAKAGE RULES:
- DF-Arena 1B weights stay 100% FROZEN.
- Step 4 A/B enhancement comparison runs ONLY on validation data (`ITW val` + `own val`).
- Step 5 threshold & quality-weighting calibration uses ONLY validation data (never `test`).
- Step 6 held-out test evaluation runs ONCE after locking config (`--evaluate-test-only`).

Enhancement options tested:
  A) none (raw baseline)
  B) REAL Google Chrome WebRTC DSP: noiseSuppression, echoCancellation, autoGainControl
     individually (B_NS, B_EC, B_AGC) and together (B_ALL) via headless Chrome CDP
  C) highpass_dc (DC removal + 80 Hz 4th-order high-pass)
  D) stationary_spectral_gate (light spectral gate applied ONLY when measured SNR < 14 dB)
  E) mmse_lsa (Ephraim-Malah decision-directed MMSE-LSA enhancer on low-SNR windows)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional
import urllib.request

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
import soundfile as sf
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
OWN_DATA_DIR = BACKEND_DIR / "data"
ITW_DATA_DIR = Path(os.getenv("SVB_ITW_DIR", r"E:\SecureVoiceBank-data\itw_sample"))
CONFIG_DIR = BACKEND_DIR / "config"
CALIBRATION_JSON = CONFIG_DIR / "calibration.json"
AB_REPORT_JSON = CONFIG_DIR / "mic_ab_report.json"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

sys.path.insert(0, str(BACKEND_DIR))

from audio.decision import CalibrationConfig, LABEL_AI, LABEL_HUMAN, LABEL_LISTENING, LABEL_UNCERTAIN
from audio.enhancement import (
    ENHANCEMENT_HIGHPASS_DC,
    ENHANCEMENT_MMSE_LSA,
    ENHANCEMENT_NONE,
    ENHANCEMENT_SPECTRAL_GATE,
)
from audio.live_stream import LiveDetectionSession
from audio.loader import TARGET_SAMPLE_RATE, decode_audio_file
from models.detector import VoiceDetector

MAX_DUR_S = 20.0


# ============================================================
# REALISTIC MULTI-TYPE NOISE & SPEAKER-REPLAY SIMULATORS
# ============================================================

def generate_noise(length: int, noise_type: str, sr: int = 16000, seed: int = 1) -> np.ndarray:
    """Generate realistic room noise types: fan_hvac, traffic_pink, keyboard_babble."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32) / float(sr)
    white = rng.standard_normal(length).astype(np.float32)

    if noise_type == "fan_hvac":
        # Stationary low-pass fan broadband + 120 Hz motor hum + 240 Hz harmonic
        sos = butter(2, 1100.0, btype="lowpass", fs=float(sr), output="sos")
        n = sosfilt(sos, white).astype(np.float32)
        n = n + 0.18 * np.sin(2.0 * math.pi * 120.0 * t).astype(np.float32)
        n = n + 0.08 * np.sin(2.0 * math.pi * 240.0 * t).astype(np.float32)
    elif noise_type == "traffic_pink":
        # 1/f-like urban traffic / room rumble
        sos1 = butter(2, 450.0, btype="lowpass", fs=float(sr), output="sos")
        sos2 = butter(2, [450.0, 2800.0], btype="bandpass", fs=float(sr), output="sos")
        n = 0.75 * sosfilt(sos1, white).astype(np.float32) + 0.35 * sosfilt(sos2, white).astype(np.float32)
    else:
        # keyboard_babble: moderate room noise + impulsive keyboard typing clicks + voice-band babble
        sos_b = butter(3, [250.0, 3200.0], btype="bandpass", fs=float(sr), output="sos")
        mod = 0.6 + 0.4 * np.sin(2.0 * math.pi * 3.1 * t).astype(np.float32)
        n = sosfilt(sos_b, white).astype(np.float32) * mod
        step = max(2400, int(sr * 0.28))
        for pos in range(1200, length - 250, step):
            if rng.random() < 0.65:
                klen = 140
                n[pos : pos + klen] += (
                    rng.standard_normal(klen).astype(np.float32)
                    * np.exp(-np.arange(klen, dtype=np.float32) / 22.0)
                    * 1.4
                )
    return n.astype(np.float32)


def add_noise_at_snr(audio_16k: np.ndarray, snr_db: float, noise_type: str, seed: int) -> np.ndarray:
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    n = generate_noise(x.size, noise_type, sr=TARGET_SAMPLE_RATE, seed=seed)
    x_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    n_rms = float(np.sqrt(np.mean(n.astype(np.float64) ** 2)) + 1e-12)
    target_n_rms = x_rms / (10.0 ** (snr_db / 20.0))
    return np.clip(x + n * (target_n_rms / n_rms), -0.99, 0.99).astype(np.float32)


def simulate_speaker_replay_16k(audio_16k: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    sos = butter(4, [250.0, 5800.0], btype="bandpass", fs=float(TARGET_SAMPLE_RATE), output="sos")
    y = sosfilt(sos, x).astype(np.float32)

    rt60 = 0.35
    rir_len = int(TARGET_SAMPLE_RATE * rt60)
    t = np.arange(rir_len, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    tail = rng.standard_normal(rir_len).astype(np.float32) * np.exp(-6.91 * t / rt60)
    tail[0] = 0.0
    tail *= math.sqrt((10.0 ** (-2.0 / 10.0)) / (float(np.sum(tail ** 2)) + 1e-12))
    rir = tail
    rir[0] = 1.0
    rir[int(0.012 * TARGET_SAMPLE_RATE)] += 0.18
    rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-12)
    y = fftconvolve(y, rir, mode="full")[: x.size].astype(np.float32)

    x_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    y_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
    y = y * (x_rms / y_rms)
    y = add_noise_at_snr(y, snr_db=14.0, noise_type="fan_hvac", seed=seed + 101)
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def to_48k(audio_16k: np.ndarray) -> np.ndarray:
    return np.clip(resample_poly(audio_16k, 3, 1).astype(np.float32), -0.99, 0.99)


def run_live_eval_clip(
    detector: VoiceDetector,
    audio_48k: np.ndarray,
    config: CalibrationConfig,
    *,
    enable_quality_gate: bool = True,
) -> dict:
    session = LiveDetectionSession(
        detector,
        sample_rate=48000,
        channels=1,
        pcm_format="f32",
        config=config,
        enable_quality_gate=enable_quality_gate,
    )
    chunk_n = 12000  # 250 ms @ 48 kHz
    fv_s: Optional[float] = None
    unc_after_5 = 0
    tot_after_5 = 0
    for pos in range(0, audio_48k.size, chunk_n):
        chunk = audio_48k[pos : pos + chunk_n].astype("<f4")
        upd = session.push_pcm_bytes(chunk.tobytes())
        if upd is not None:
            st = upd["state"]
            vs = float(upd["voiced_seconds"])
            if st in (LABEL_AI, LABEL_HUMAN) and fv_s is None:
                fv_s = vs
            if vs >= 5.0:
                tot_after_5 += 1
                if st == LABEL_UNCERTAIN:
                    unc_after_5 += 1

    fin = session.evaluate(force_flush=True)
    det = fin["detection"]
    if fv_s is None and det["label"] in (LABEL_AI, LABEL_HUMAN):
        fv_s = float(det["voiced_seconds"])

    scored = det["label"] != LABEL_LISTENING and int(det["windows_analyzed"]) > 0
    q = fin.get("quality") or {}
    return {
        "scored": scored,
        "label": det["label"],
        "score": round(float(det["ai_probability"]) / 100.0, 5) if scored else 0.0,
        "confidence": round(float(det["confidence"]) / 100.0, 5) if scored else 0.0,
        "voiced_s": round(float(det["voiced_seconds"]), 2),
        "first_verdict_s": round(fv_s, 2) if fv_s is not None else None,
        "windows": int(det["windows_analyzed"]),
        "rejected_windows": int(det.get("rejected_windows", 0)),
        "uncertain_after_5s": int(unc_after_5),
        "quality_score": round(float(q.get("quality_score", 1.0)), 3),
        "snr_db": q.get("snr_db"),
        "reason_code": q.get("reason_code", "OK"),
        "window_results": det.get("window_results", []),
    }


def summarize_binary(rows: list[dict], threshold: float) -> dict:
    n_total = len(rows)
    scored_rows = [r for r in rows if r["res"]["scored"]]
    if not scored_rows:
        return {"n_total": n_total, "n_scored": 0, "bal_acc": 0.0, "ai_rec": 0.0, "hu_rec": 0.0, "unc_rate": 1.0}

    y_t = np.array([r["y"] for r in scored_rows], dtype=int)
    s = np.array([r["res"]["score"] for r in scored_rows], dtype=float)
    y_p = (s >= threshold).astype(int)

    acc = float(np.mean(y_p == y_t))
    bal_acc = float(balanced_accuracy_score(y_t, y_p)) if len(set(y_t.tolist())) == 2 else acc
    ai_rec = float(recall_score(y_t, y_p, pos_label=1, zero_division=0))
    hu_rec = float(recall_score(y_t, y_p, pos_label=0, zero_division=0))
    prec = float(precision_score(y_t, y_p, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_t, y_p, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_t, y_p, labels=[0, 1]).tolist()

    auc = None
    eer = None
    if len(set(y_t.tolist())) == 2:
        auc = round(float(roc_auc_score(y_t, s)), 4)
        fpr, tpr, _ = roc_curve(y_t, s)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = round(float((fpr[idx] + fnr[idx]) / 2.0), 4)

    # Treat unscored/still-listening clips as unresolved (included in unresolved/uncertain rate)
    unc_count = sum(1 for r in rows if (not r["res"]["scored"]) or r["res"]["uncertain_after_5s"] > 0)
    fvs = [r["res"]["first_verdict_s"] for r in scored_rows if r["res"]["first_verdict_s"] is not None]
    return {
        "n_total": n_total,
        "n_scored": len(scored_rows),
        "accuracy": round(acc, 4),
        "bal_acc": round(bal_acc, 4),
        "ai_rec": round(ai_rec, 4),
        "hu_rec": round(hu_rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "auc": auc,
        "eer": eer,
        "cm": cm,
        "unc_rate": round(unc_count / max(1, n_total), 4),
        "fv_med_s": round(float(np.median(fvs)), 2) if fvs else None,
        "avg_quality": round(float(np.mean([r["res"]["quality_score"] for r in scored_rows])), 3),
    }


# ============================================================
# OPTION B: REAL GOOGLE CHROME WEBRTC DSP BENCHMARK
# ============================================================

async def _capture_chrome_dsp_wav(
    input_wav: Path,
    dsp_flags: dict,
    duration_ms: int,
    cdp_port: int,
    ws_port: int,
) -> tuple[np.ndarray, int, dict]:
    """Stream `input_wav` through real Chrome getUserMedia(dsp_flags) -> AudioWorklet -> local PCM collector."""
    received_chunks: list[bytes] = []
    meta_box: dict = {}

    async def pcm_server(websocket):
        async for msg in websocket:
            if isinstance(msg, bytes):
                received_chunks.append(msg)
            else:
                try:
                    meta_box.update(json.loads(msg))
                except Exception:
                    pass

    server = await websockets.serve(pcm_server, "127.0.0.1", ws_port, max_size=4 * 1024 * 1024)
    user_data = Path(tempfile.mkdtemp(prefix=f"svb_ab_chrome_{cdp_port}_"))
    cmd = [
        str(CHROME_EXE),
        f"--remote-debugging-port={cdp_port}",
        f"--user-data-dir={user_data}",
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--autoplay-policy=no-user-gesture-required",
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={input_wav}",
        "--disable-gpu",
        "http://127.0.0.1:5175/",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ws_url = None
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json", timeout=1.0) as resp:
                    tabs = json.loads(resp.read().decode("utf-8"))
                    pages = [t for t in tabs if t.get("type") == "page" and "webSocketDebuggerUrl" in t]
                    if pages:
                        ws_url = pages[0]["webSocketDebuggerUrl"]
                        break
            except Exception:
                await asyncio.sleep(0.25)
        if not ws_url:
            raise RuntimeError(f"Chrome CDP failed on port {cdp_port}")

        js = f"""
        (async () => {{
            const stream = await navigator.mediaDevices.getUserMedia({{
                audio: {{
                    channelCount: 1,
                    echoCancellation: {json.dumps(dsp_flags['echoCancellation'])},
                    noiseSuppression: {json.dumps(dsp_flags['noiseSuppression'])},
                    autoGainControl: {json.dumps(dsp_flags['autoGainControl'])},
                }},
                video: false,
            }});
            const track = stream.getAudioTracks()[0];
            const settings = track.getSettings ? track.getSettings() : {{}};
            const ac = new AudioContext();
            if (ac.state === "suspended") await ac.resume();
            await ac.audioWorklet.addModule("/src/pcm-recorder-worklet.js");
            const src = ac.createMediaStreamSource(stream);
            const worklet = new AudioWorkletNode(ac, "pcm-recorder-processor", {{
                numberOfInputs: 1,
                numberOfOutputs: 1,
                channelCountMode: "explicit",
                channelCount: 1,
            }});
            const g = ac.createGain(); g.gain.value = 0;
            src.connect(worklet); worklet.connect(g); g.connect(ac.destination);

            const ws = new WebSocket("ws://127.0.0.1:{ws_port}");
            ws.binaryType = "arraybuffer";
            await new Promise((res, rej) => {{ ws.onopen = res; ws.onerror = rej; }});
            ws.send(JSON.stringify({{ sampleRate: ac.sampleRate, settings }}));

            worklet.port.onmessage = (ev) => {{
                if (ev.data?.type === "live_pcm" && ev.data.samples && ws.readyState === WebSocket.OPEN) {{
                    const f32 = ev.data.samples instanceof Float32Array ? ev.data.samples : new Float32Array(ev.data.samples);
                    ws.send(f32.buffer);
                }}
            }};
            await new Promise(r => setTimeout(r, {duration_ms}));
            worklet.port.postMessage("flush");
            await new Promise(r => setTimeout(r, 200));
            track.stop();
            await ac.close();
            ws.close();
            return {{ sampleRate: ac.sampleRate, settings }};
        }})()
        """

        async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as cdp:
            await asyncio.sleep(0.8)
            await cdp.send(
                json.dumps(
                    {
                        "id": 1,
                        "method": "Runtime.evaluate",
                        "params": {"expression": js, "awaitPromise": True, "returnByValue": True},
                    }
                )
            )
            deadline = time.monotonic() + (duration_ms / 1000.0) + 25.0
            while True:
                rem = max(1.0, deadline - time.monotonic())
                msg = json.loads(await asyncio.wait_for(cdp.recv(), timeout=rem))
                if msg.get("id") == 1:
                    if "exceptionDetails" in msg.get("result", {}):
                        raise RuntimeError(f"Chrome DSP capture JS error: {msg['result']['exceptionDetails']}")
                    break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        server.close()
        await server.wait_closed()
        shutil.rmtree(user_data, ignore_errors=True)

    pcm_raw = b"".join(received_chunks)
    arr = np.frombuffer(pcm_raw, dtype="<f4").astype(np.float32, copy=True) if pcm_raw else np.zeros(0, dtype=np.float32)
    sr = int(meta_box.get("sampleRate", 48000))
    return arr, sr, meta_box.get("settings", {})


def run_option_b_real_chrome(detector: VoiceDetector, val_items: list[dict], base_cfg: CalibrationConfig) -> dict:
    """Run REAL Google Chrome WebRTC DSP (A_CHROME_RAW, B_NS, B_EC, B_AGC, B_ALL) on a stratified val reel."""
    # Pick 8 stratified val items: 2 ITW human, 2 ITW ai, 2 own human, 2 own ai
    itw_h = [x for x in val_items if x["set"] == "itw" and x["class"] == "human"][:2]
    itw_a = [x for x in val_items if x["set"] == "itw" and x["class"] == "ai"][:2]
    own_h = [x for x in val_items if x["set"] == "own" and x["class"] == "human"][:2]
    own_a = [x for x in val_items if x["set"] == "own" and x["class"] == "ai"][:2]
    subset = itw_h + itw_a + own_h + own_a

    sr_out = 48000
    clip_s = 5.5
    gap_s = 1.0
    clip_n = int(clip_s * sr_out)
    gap_n = int(gap_s * sr_out)

    tmp_dir = Path(tempfile.mkdtemp(prefix="svb_chrome_dsp_ab_"))
    dsp_modes = {
        "B0_chrome_raw": {"echoCancellation": False, "noiseSuppression": False, "autoGainControl": False},
        "B1_chrome_NS": {"echoCancellation": False, "noiseSuppression": True, "autoGainControl": False},
        "B2_chrome_EC": {"echoCancellation": True, "noiseSuppression": False, "autoGainControl": False},
        "B3_chrome_AGC": {"echoCancellation": False, "noiseSuppression": False, "autoGainControl": True},
        "B4_chrome_ALL": {"echoCancellation": True, "noiseSuppression": True, "autoGainControl": True},
    }

    results = {}
    try:
        for reel_name in ["noisy_10db", "speaker_replay"]:
            parts = [np.zeros(int(0.5 * sr_out), dtype=np.float32)]  # 0.5 s lead-in
            spans = []
            cursor = parts[0].size
            for idx, item in enumerate(subset):
                sig16 = item["raw_16k"][: int(clip_s * 16000)]
                seed = int(hashlib.md5(f"b:{reel_name}:{item['file']}".encode()).hexdigest()[:8], 16)
                if reel_name == "noisy_10db":
                    ntype = ["fan_hvac", "traffic_pink", "keyboard_babble"][idx % 3]
                    deg16 = add_noise_at_snr(sig16, snr_db=10.0, noise_type=ntype, seed=seed)
                else:
                    deg16 = simulate_speaker_replay_16k(sig16, seed=seed)
                deg48 = to_48k(deg16)
                if deg48.size < clip_n:
                    deg48 = np.pad(deg48, (0, clip_n - deg48.size))
                else:
                    deg48 = deg48[:clip_n]
                parts.append(deg48)
                spans.append((cursor, cursor + clip_n, item))
                cursor += clip_n
                parts.append(np.zeros(gap_n, dtype=np.float32))
                cursor += gap_n

            reel_audio = np.concatenate(parts)
            reel_wav = tmp_dir / f"{reel_name}.wav"
            sf.write(str(reel_wav), np.clip(reel_audio, -0.99, 0.99), sr_out, subtype="PCM_16")
            dur_ms = int((reel_audio.size / sr_out) * 1000) + 1200

            print(
                f"\n  [Option B Real Chrome] Running 5 DSP modes in parallel on {reel_name} reel "
                f"({len(subset)} val clips, {dur_ms/1000:.1f}s)...",
                flush=True,
            )

            async def _run_all():
                tasks = []
                for m_idx, (m_name, flags) in enumerate(dsp_modes.items()):
                    tasks.append(
                        _capture_chrome_dsp_wav(
                            reel_wav, flags, dur_ms, cdp_port=9240 + m_idx, ws_port=9340 + m_idx
                        )
                    )
                return await asyncio.gather(*tasks)

            captured_list = asyncio.run(_run_all())

            results[reel_name] = {}
            for (m_name, flags), (cap_arr, cap_sr, granted) in zip(dsp_modes.items(), captured_list):
                # Align captured stream to the reel start using first non-silent onset
                nz = np.where(np.abs(cap_arr) > 0.005)[0]
                onset_offset = max(0, int(nz[0]) - int(0.5 * cap_sr)) if nz.size > 0 else 0
                eval_rows = []
                for s0, s1, item in spans:
                    cs0 = min(cap_arr.size, onset_offset + s0)
                    cs1 = min(cap_arr.size, onset_offset + s1)
                    seg = cap_arr[cs0:cs1]
                    if seg.size < cap_sr * 2:
                        continue
                    r = run_live_eval_clip(detector, seg, base_cfg, enable_quality_gate=True)
                    eval_rows.append({"set": item["set"], "y": item["y"], "file": item["file"], "res": r})
                summary = summarize_binary(eval_rows, base_cfg.threshold)
                results[reel_name][m_name] = {
                    "requested_dsp": flags,
                    "granted_dsp": {
                        k: granted.get(k) for k in ["echoCancellation", "noiseSuppression", "autoGainControl", "sampleRate", "channelCount"]
                    },
                    "metrics": summary,
                    "per_clip": [
                        {
                            "set": x["set"],
                            "file": x["file"],
                            "y": x["y"],
                            "score": x["res"]["score"],
                            "label": x["res"]["label"],
                            "quality": x["res"]["quality_score"],
                        }
                        for x in eval_rows
                    ],
                }
                print(
                    f"    {reel_name:14s} | {m_name:15s} | bal_acc={summary['bal_acc']*100:5.1f}% "
                    f"ai_rec={summary['ai_rec']*100:5.1f}% hu_rec={summary['hu_rec']*100:5.1f}% "
                    f"auc={summary['auc']} unc={summary['unc_rate']*100:4.1f}%",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


# ============================================================
# LOAD SPLIT CLIPS (READ-ONLY)
# ============================================================

def load_split_clips(split: str) -> list[dict]:
    items = []
    for ds_name, root in [("itw", ITW_DATA_DIR), ("own", OWN_DATA_DIR)]:
        for cls in ["human", "ai"]:
            y = 1 if cls == "ai" else 0
            folder = root / split / cls
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if not p.is_file():
                    continue
                raw_16k, meta = decode_audio_file(p, target_sr=TARGET_SAMPLE_RATE, condition=False)
                max_n = int(MAX_DUR_S * TARGET_SAMPLE_RATE)
                if raw_16k.size > max_n:
                    raw_16k = raw_16k[:max_n]
                items.append(
                    {
                        "set": ds_name,
                        "split": split,
                        "class": cls,
                        "y": y,
                        "file": f"{split}/{cls}/{p.name}",
                        "raw_16k": raw_16k,
                        "orig_rms_dbfs": meta.rms_dbfs_before,
                    }
                )
    return items


def main():
    parser = argparse.ArgumentParser(description="Step 4 A/B Enhancement & Step 5 Calibration")
    parser.add_argument("--skip-chrome", action="store_true", help="Skip Option B real Chrome WebRTC DSP test.")
    args = parser.parse_args()

    logging.getLogger("securevoicebank.live").setLevel(logging.WARNING)
    logging.getLogger("securevoicebank.detection").setLevel(logging.WARNING)

    base_cfg = CalibrationConfig.load(CALIBRATION_JSON)
    print(f"Loaded baseline calibration: threshold={base_cfg.threshold}, hyst={base_cfg.hysteresis_margin}", flush=True)

    detector = VoiceDetector()
    if not detector.ready:
        raise RuntimeError(f"Detector failed to load: {detector.load_error}")
    print(f"DF-Arena 1B ready on device={detector.device} (warmup={detector.warmup_ms}ms)", flush=True)

    val_items = load_split_clips("val")
    print(
        f"Loaded {len(val_items)} VALIDATION clips "
        f"(ITW={sum(1 for x in val_items if x['set']=='itw')}, own={sum(1 for x in val_items if x['set']=='own')}).",
        flush=True,
    )

    # 1. Option B: Real Google Chrome WebRTC DSP A/B test
    chrome_b_results = {}
    if not args.skip_chrome and CHROME_EXE.exists():
        chrome_b_results = run_option_b_real_chrome(detector, val_items, base_cfg)

    # 2. Server-side Options A, C, D, E across ALL 46 val clips × 5 conditions
    conditions = ["clean", "noise_20db", "noise_10db", "noise_5db", "speaker_replay"]
    noise_types = ["fan_hvac", "traffic_pink", "keyboard_babble"]

    # Pre-build deterministic 48 kHz degraded fixtures for all val clips
    val_audio_by_cond: dict[str, list[tuple[dict, np.ndarray, str]]] = {c: [] for c in conditions}
    for idx, item in enumerate(val_items):
        sig16 = item["raw_16k"]
        seed = int(hashlib.md5(f"val:{item['set']}:{item['file']}".encode()).hexdigest()[:8], 16)
        ntype = noise_types[idx % len(noise_types)]
        val_audio_by_cond["clean"].append((item, to_48k(sig16), "clean"))
        val_audio_by_cond["noise_20db"].append((item, to_48k(add_noise_at_snr(sig16, 20.0, ntype, seed + 1)), ntype))
        val_audio_by_cond["noise_10db"].append((item, to_48k(add_noise_at_snr(sig16, 10.0, ntype, seed + 2)), ntype))
        val_audio_by_cond["noise_5db"].append((item, to_48k(add_noise_at_snr(sig16, 5.0, ntype, seed + 3)), ntype))
        val_audio_by_cond["speaker_replay"].append((item, to_48k(simulate_speaker_replay_16k(sig16, seed + 4)), "speaker_replay"))

    options = [
        ("A_none_no_gate", ENHANCEMENT_NONE, False),
        ("A_none_with_quality_gate", ENHANCEMENT_NONE, True),
        ("C_highpass_dc", ENHANCEMENT_HIGHPASS_DC, True),
        ("D_spectral_gate_low_snr", ENHANCEMENT_SPECTRAL_GATE, True),
        ("E_mmse_lsa_low_snr", ENHANCEMENT_MMSE_LSA, True),
    ]

    ab_results: dict[str, dict] = {}
    ab_raw_rows: dict[str, dict[str, list[dict]]] = {}

    print("\n=== STEP 4: SERVER-SIDE ENHANCEMENT A/B MATRIX ON VALIDATION SPLIT (n=46) ===", flush=True)
    for opt_name, enh_mode, use_q_gate in options:
        cfg_opt = CalibrationConfig(
            threshold=base_cfg.threshold,
            uncertain_low=base_cfg.uncertain_low,
            uncertain_high=base_cfg.uncertain_high,
            hysteresis_margin=base_cfg.hysteresis_margin,
            ema_alpha=base_cfg.ema_alpha,
            median_window=base_cfg.median_window,
            min_voiced_seconds=base_cfg.min_voiced_seconds,
            resolve_uncertain_voiced_seconds=base_cfg.resolve_uncertain_voiced_seconds,
            resolve_uncertain_min_windows=base_cfg.resolve_uncertain_min_windows,
            confirm_flip_windows=base_cfg.confirm_flip_windows,
            enhancement_mode=enh_mode,
            enhancement_snr_threshold_db=14.0,
            quality_weighting_enabled=use_q_gate,
        )
        ab_results[opt_name] = {}
        ab_raw_rows[opt_name] = {}

        for cond in conditions:
            t0 = time.perf_counter()
            rows = []
            for item, wav48, ntype in val_audio_by_cond[cond]:
                res = run_live_eval_clip(detector, wav48, cfg_opt, enable_quality_gate=use_q_gate)
                rows.append(
                    {
                        "set": item["set"],
                        "class": item["class"],
                        "y": item["y"],
                        "file": item["file"],
                        "noise_type": ntype,
                        "res": res,
                    }
                )
            ab_raw_rows[opt_name][cond] = rows
            m_all = summarize_binary(rows, base_cfg.threshold)
            m_itw = summarize_binary([r for r in rows if r["set"] == "itw"], base_cfg.threshold)
            m_own = summarize_binary([r for r in rows if r["set"] == "own"], base_cfg.threshold)
            ab_results[opt_name][cond] = {"combined": m_all, "itw": m_itw, "own": m_own}
            print(
                f"  {opt_name:24s} | {cond:14s} ({time.perf_counter()-t0:4.1f}s) | "
                f"ALL BA={m_all['bal_acc']*100:5.1f}% AI={m_all['ai_rec']*100:5.1f}% HU={m_all['hu_rec']*100:5.1f}% "
                f"AUC={m_all['auc']} UNC={m_all['unc_rate']*100:4.1f}% | "
                f"ITW={m_itw['bal_acc']*100:5.1f}% OWN={m_own['bal_acc']*100:5.1f}%",
                flush=True,
            )

    # Compute overall average across the 5 conditions (equal set weight) to select the winning enhancement
    option_scores = {}
    for opt_name, _, _ in options:
        itw_bas = [ab_results[opt_name][c]["itw"]["bal_acc"] for c in conditions]
        own_bas = [ab_results[opt_name][c]["own"]["bal_acc"] for c in conditions]
        ai_recs = [ab_results[opt_name][c]["combined"]["ai_rec"] for c in conditions]
        uncs = [ab_results[opt_name][c]["combined"]["unc_rate"] for c in conditions]
        noisy_bas = [
            0.5 * (ab_results[opt_name][c]["itw"]["bal_acc"] + ab_results[opt_name][c]["own"]["bal_acc"])
            for c in ["noise_20db", "noise_10db", "noise_5db", "speaker_replay"]
        ]
        eq_avg_ba = 0.5 * (float(np.mean(itw_bas)) + float(np.mean(own_bas)))
        option_scores[opt_name] = {
            "mean_itw_bal_acc": round(float(np.mean(itw_bas)), 4),
            "mean_own_bal_acc": round(float(np.mean(own_bas)), 4),
            "equal_weighted_bal_acc": round(eq_avg_ba, 4),
            "noisy_equal_weighted_bal_acc": round(float(np.mean(noisy_bas)), 4),
            "mean_ai_recall": round(float(np.mean(ai_recs)), 4),
            "mean_unc_rate": round(float(np.mean(uncs)), 4),
        }

    print("\n=== STEP 4 SUMMARY (EQUAL-WEIGHTED ACROSS ITW VAL + OWN VAL) ===", flush=True)
    for k, v in option_scores.items():
        print(
            f"  {k:24s} | eq_BA={v['equal_weighted_bal_acc']*100:5.1f}% "
            f"(noisy={v['noisy_equal_weighted_bal_acc']*100:5.1f}%) | "
            f"ITW={v['mean_itw_bal_acc']*100:5.1f}% OWN={v['mean_own_bal_acc']*100:5.1f}% | "
            f"AI_rec={v['mean_ai_recall']*100:5.1f}% UNC={v['mean_unc_rate']*100:4.1f}%",
            flush=True,
        )

    # Step 5: Noise-robust threshold check strictly on VALIDATION data using the winning enhancement option!
    baseline_ai = option_scores["A_none_with_quality_gate"]["mean_ai_recall"]
    # Choose the option with highest equal_weighted_bal_acc that does NOT hurt AI recall by >1% vs baseline
    eligible = [
        k for k in ["A_none_with_quality_gate", "C_highpass_dc", "D_spectral_gate_low_snr", "E_mmse_lsa_low_snr"]
        if option_scores[k]["mean_ai_recall"] >= baseline_ai - 0.01
    ]
    winner = max(
        eligible,
        key=lambda k: (
            option_scores[k]["equal_weighted_bal_acc"]
            - 0.15 * option_scores[k]["mean_unc_rate"]
            + (0.003 if k == "A_none_with_quality_gate" else 0.0)
        ),
    )
    winner_mode = {
        "A_none_with_quality_gate": ENHANCEMENT_NONE,
        "C_highpass_dc": ENHANCEMENT_HIGHPASS_DC,
        "D_spectral_gate_low_snr": ENHANCEMENT_SPECTRAL_GATE,
        "E_mmse_lsa_low_snr": ENHANCEMENT_MMSE_LSA,
    }[winner]
    print(f"\nWinning server-side enhancement on VALIDATION split: {winner} (mode='{winner_mode}')", flush=True)

    # Check threshold sensitivity on VALIDATION split for the winning option (clean + noisy 20/10/5 dB equal-weighted)
    val_pool_y, val_pool_s, val_pool_w = [], [], []
    for cond in ["clean", "noise_20db", "noise_10db", "noise_5db"]:
        rows = ab_raw_rows[winner][cond]
        for ds in ["itw", "own"]:
            for cy in (0, 1):
                sub = [r for r in rows if r["set"] == ds and r["y"] == cy and r["res"]["scored"]]
                if not sub:
                    continue
                w_each = 0.25 / len(sub)
                for r in sub:
                    val_pool_y.append(cy)
                    val_pool_s.append(r["res"]["score"])
                    val_pool_w.append(w_each)

    y_arr = np.array(val_pool_y, dtype=int)
    s_arr = np.array(val_pool_s, dtype=float)
    w_arr = np.array(val_pool_w, dtype=float)
    th_sweep = []
    for th in np.linspace(0.20, 0.50, 61):
        yp = (s_arr >= th).astype(int)
        ba = float(balanced_accuracy_score(y_arr, yp, sample_weight=w_arr))
        ai_r = float(recall_score(y_arr, yp, pos_label=1, sample_weight=w_arr))
        hu_r = float(recall_score(y_arr, yp, pos_label=0, sample_weight=w_arr))
        th_sweep.append((round(float(th), 3), round(ba, 4), round(ai_r, 4), round(hu_r, 4)))

    best_ba_val = max(x[1] for x in th_sweep)
    top_ths = [x for x in th_sweep if x[1] >= best_ba_val - 1e-6]
    # Tie-break by smallest |AI_recall - Human_recall|
    min_gap = min(abs(x[2] - x[3]) for x in top_ths)
    best_cand = [x[0] for x in top_ths if abs(x[2] - x[3]) <= min_gap + 0.02]
    chosen_th = round(float(np.median(best_cand)), 3)

    # Check if baseline 0.325 is within 0.5% of best_ba_val; report both clearly!
    ba_at_325 = [x[1] for x in th_sweep if abs(x[0] - 0.325) < 1e-4][0]
    print(
        f"Validation noise-robust threshold sweep: best_th={chosen_th:.3f} (val BA={best_ba_val*100:.1f}%) "
        f"vs current 0.325 (val BA={ba_at_325*100:.1f}%)",
        flush=True,
    )

    out_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detector.device,
        "baseline_threshold": base_cfg.threshold,
        "chrome_option_b": chrome_b_results,
        "server_options": ab_results,
        "server_option_summary": option_scores,
        "winning_option": winner,
        "winning_enhancement_mode": winner_mode,
        "val_threshold_sweep": {
            "best_threshold": chosen_th,
            "best_val_ba": best_ba_val,
            "val_ba_at_0325": ba_at_325,
            "sweep_sample": th_sweep[::4],
        },
    }
    AB_REPORT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved full Step 4 A/B report to {AB_REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
