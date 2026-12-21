"""Local frozen-model replay benchmark. Only validation enables ablations."""

import argparse
import io
import json
import logging
import os
import struct
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import ab_test_enhancement as ab
import audio.live_stream as ls
import numpy as np
import soundfile as sf
from api.detection import _process_upload_bytes
from audio.decision import LABEL_AI, LABEL_HUMAN
from models.shared import detector
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = ab.ITW_DATA_DIR.parent / "replay_real"


def replay(x, seed):
    rng = np.random.default_rng(seed)
    y = sosfilt(
        butter(
            4,
            [rng.uniform(250, 350), rng.uniform(5400, 6400)],
            fs=16000,
            btype="bandpass",
            output="sos",
        ),
        x,
    )
    y = np.tanh(y * rng.uniform(0.7, 2.2))
    rt = rng.uniform(0.2, 0.8)
    t = np.arange(int(rt * 16000)) / 16000
    h = rng.normal(size=len(t)) * np.exp(-6.91 * t / rt)
    h *= rng.uniform(0.3, 0.85) / np.linalg.norm(h)
    h[0], h[213] = 1, 0.2
    y = fftconvolve(y, h)[: len(x)]
    y = ab.add_noise_at_snr(y, [5, 10, 20][seed % 3], "fan_hvac", seed)
    return np.clip(y + rng.normal(0, 0.0008, len(x)), -0.99, 0.99).astype("f")


def upload(x):
    buf = io.BytesIO()
    sf.write(buf, x, 16000, format="WAV", subtype="FLOAT")
    return _process_upload_bytes(buf.getvalue(), "capture.wav").get(
        "detection", {"label": "LISTENING"}
    )


class Probe:
    def __init__(self, mode):
        self.mode = mode
        self.device = detector.device
        self.latency = []

    def score_window(self, x):
        r = (
            detector.score_exact(x.astype("f"))
            if self.mode in ("A", "B")
            else detector.score_window(x)
        )
        self.latency.append(r["latency_ms"])
        return r

    def prepare_window(self, x):
        return detector.prepare_window(x)

    def score_exact(self, x):
        return detector.score_exact(x)


class Continuous(ls.LiveDetectionSession):
    def _extract_voiced_for_eval(self):
        _, _, base, duration, stats, raw, segments = super()._extract_voiced_for_eval()
        self.spans = segments
        return raw, raw, base, duration, stats, raw, segments

    def _maybe_score_and_record(self, win_audio, **kw):
        a, b = int(kw["start_s"] * 16000), int(kw["end_s"] * 16000)
        spans = [
            {"start": max(0, s["start"] - a), "end": min(b, s["end"]) - a}
            for s in self.spans
            if s["end"] > a and s["start"] < b
        ]
        if sum(s["end"] - s["start"] for s in spans) < 48000:
            return
        kw.update(
            vad_segments=spans,
            quality=ls.assess_window_quality(win_audio, vad_segments=spans),
        )
        return super()._maybe_score_and_record(win_audio, **kw)


def live(x, mode="D"):
    cfg = ab.CalibrationConfig.load()
    if getattr(detector, "benchmark_baseline", False):
        cfg = replace(cfg, live_threshold=None, replay_threshold=None)
    if mode in "ABCE":
        cfg = replace(cfg, enhancement_mode="none")
    if mode in "ABC":
        cfg = replace(cfg, quality_weighting_enabled=False)
    if mode == "G":
        cfg = replace(cfg, hop_seconds=2.0)
    probe = Probe(mode)
    session = (Continuous if mode == "F" else ls.LiveDetectionSession)(
        probe,
        sample_rate=48000,
        channels=1,
        pcm_format="f32",
        config=cfg,
        enable_quality_gate=mode not in "ABC",
    )
    signal = ab.to_48k(x)
    first = None
    lag = peak = 0.0
    start = time.perf_counter()
    for i in range(0, len(signal), 12000):
        data = signal[i : i + 12000].astype("<f4")
        frame = (
            struct.pack("<4sIIHH", b"SVB1", i // 12000, 48000, 1, 0) + data.tobytes()
        )
        tick = time.perf_counter()
        out = session.push_pcm_bytes(frame)
        lag = max(0, lag - len(data) / 48000)
        peak = max(peak, lag)
        lag += time.perf_counter() - tick
        if out and first is None and out["state"] in (LABEL_AI, LABEL_HUMAN):
            first = (i + len(data)) / 48000 + lag
    flush_start = time.perf_counter()
    out = session.evaluate(force_flush=True)
    d = out["detection"]
    if first is None and d["label"] in (LABEL_AI, LABEL_HUMAN):
        first = len(x) / 16000 + lag + time.perf_counter() - flush_start
    return dict(
        label=d["label"],
        reason=d.get("reason"),
        replay_likelihood=d.get("replay_likelihood"),
        score=d["ai_probability"] / 100 if d["windows_analyzed"] else None,
        first=first,
        backlog=peak,
        latency=probe.latency,
        q=out["quality"],
        windows=d["windows_analyzed"],
        elapsed=time.perf_counter() - start,
    ), session


def samples(split):
    for group, root in [
        ("own", ab.OWN_DATA_DIR),
        ("itw", ab.ITW_DATA_DIR),
        ("real", ROOT),
    ]:
        for cls in ("human", "ai"):
            for path in sorted((root / split / cls).glob("*")):
                if path.suffix.lower() in (".mp3", ".wav", ".mpeg", ".flac", ".m4a"):
                    yield (
                        group,
                        cls,
                        path,
                        ab.decode_audio_file(path, target_sr=16000, condition=False)[0],
                    )


def run(split):
    logging.disable(logging.INFO)
    assert detector.ready, detector.load_error
    print(detector.device, flush=True)
    os.environ.pop("SVB_DEBUG_TRACE", None)
    val = split == "val"
    detector.benchmark_baseline = val
    out = Path("test-results")
    out.mkdir(exist_ok=True)
    with (out / f"{split}.jsonl").open("x") as f:
        for seed, (group, cls, path, x) in enumerate(samples(split)):
            x = x[: int(ab.MAX_DUR_S * 16000)]
            cases = {"real replay" if group == "real" else "clean": x}
            if group != "real":
                cases["SIMULATED replay"] = replay(x, seed)
            if not val:
                for db in (20, 10, 5):
                    cases[f"SIMULATED {db}dB"] = ab.add_noise_at_snr(
                        x, db, "fan_hvac", seed + 50
                    )
            for condition, y in cases.items():
                u = upload(y) if val and condition == "clean" else {}
                for mode in "DEFGABC" if val else "D":
                    with (
                        patch.object(
                            ls,
                            "extract_voiced_speech",
                            (lambda x, **_: (x, [dict(start=0, end=len(x))], {}))
                            if mode == "A"
                            else ls.extract_voiced_speech,
                        ),
                        patch.object(
                            ls,
                            "condition_mono_audio",
                            raw_condition if mode in "ABC" else original_condition,
                        ),
                    ):
                        if val:
                            with patch.object(ls, "protect", lambda snap, *_: snap):
                                row, session = live(y, mode)
                        else:
                            row, session = live(y, mode)
                    row["history"] = session._window_history
                    del session
                    import gc

                    gc.collect()
                    row.update(
                        group=group,
                        file=path.name,
                        truth=cls,
                        condition=condition,
                        mode=mode,
                        upload=u.get("ai_probability")
                        if u.get("windows_analyzed")
                        else None,
                    )
                    print(json.dumps(row, default=float), file=f, flush=True)
            print(seed, path.name, flush=True)
    detector.benchmark_baseline = False
    (out / f"{split}.done").touch()


original_condition = ls.condition_mono_audio


def raw_condition(*args, **kw):
    from scipy.signal import resample_poly

    return resample_poly(args[0], 16000, args[1]).astype("f"), {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    run(parser.parse_args().split)
