"""Run only on consented audio. The full private trace stays on disk."""

import argparse
import json
import os
from pathlib import Path

import soundfile as sf
from replay_eval import (
    LABEL_AI,
    LABEL_HUMAN,
    ab,
    detector,
    live,
    replay,
    samples,
    upload,
)


def check_trace(session):
    labels = []
    for path in sorted(session.trace_dir.glob("*/06_prediction.json")):
        data = json.loads(path.read_text())
        x, sr = sf.read(path.with_name("05_exact_model_input.wav"), dtype="float32")
        if sr != 16000 or len(x) != 64600:
            raise AssertionError(path)
        score = detector.score_exact(x)["ai_probability"]
        if abs(score - data["ai_score"]) > 1e-4:
            raise AssertionError((path, score, data["ai_score"]))
        labels.append("AI" if score >= session.config.threshold else "H")
    return ",".join(labels) or "no window"


def diagnose(name, x, y):
    from api.detection import _process_upload_bytes

    def original(value):
        if isinstance(value, Path):
            return _process_upload_bytes(value.read_bytes(), value.name).get(
                "detection", {"label": "LISTENING"}
            )["label"]
        return upload(value)["label"]

    a = original(x)
    c = original(y)
    if isinstance(y, Path):
        y = ab.decode_audio_file(y, target_sr=16000, condition=False)[0]
    result, session = live(y)
    b = result["label"]
    d = check_trace(session)
    cause = "review scores"
    if a == LABEL_AI and b == LABEL_HUMAN:
        cause = {
            LABEL_AI: "live processing or decision",
            LABEL_HUMAN: "capture distortion or model limit",
        }.get(c, "weak capture")
    elif a == c == LABEL_AI and b not in (LABEL_AI, LABEL_HUMAN):
        cause = "duration, smoothing or threshold"
    print(name, a, b, c, d, cause, sep=" | ", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair", nargs=2, action="append", metavar=("ORIGINAL", "CAPTURE")
    )
    parser.add_argument(
        "--per-class",
        type=int,
        help="Maximum simulated validation pairs per class per source",
    )
    args = parser.parse_args()
    os.environ["SVB_DEBUG_TRACE"] = "1"
    print("source | upload | live | capture upload | direct windows | hypothesis")
    if args.pair:
        for src, cap in args.pair:
            diagnose(src, Path(src), Path(cap))
    else:
        counts = {}
        for i, (group, cls, path, x) in enumerate(samples("val")):
            if args.per_class and counts.get((group, cls), 0) >= args.per_class:
                continue
            counts[group, cls] = counts.get((group, cls), 0) + 1
            if group != "real":
                x = x[: int(ab.MAX_DUR_S * 16000)]
                diagnose(f"SIMULATED {group}/{cls}/{path.name}", x, replay(x, i))
