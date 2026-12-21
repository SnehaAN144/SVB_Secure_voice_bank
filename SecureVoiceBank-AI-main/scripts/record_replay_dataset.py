"""Record consented sources from a split/class tree with an explicit speaker manifest."""

import argparse
import csv
import uuid
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument(
        "--output", type=Path, default=Path(r"E:\SecureVoiceBank-data\replay_real")
    )
    p.add_argument("--distance", required=True)
    p.add_argument("--noise", required=True)
    p.add_argument("--volumes", type=float, nargs="+", default=[0.25, 0.5])
    args = p.parse_args()
    if any(not 0 < v <= 1 for v in args.volumes):
        p.error("Use digital gains in (0,1]")
    with (args.source / "manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    splits = {}
    for r in rows:
        speaker = r["speaker"].strip().casefold()
        split = r["split"]
        if not speaker or splits.setdefault(speaker, split) != split:
            p.error("Missing speaker or speaker in multiple splits")
        if (
            split not in ("train", "val", "test")
            or r["class"] not in ("ai", "human")
            or Path(r["file"]).name != r["file"]
        ):
            p.error("Invalid manifest path")
    try:
        rate = int(sd.query_devices(kind="input")["default_samplerate"])
        sd.check_input_settings(channels=1, samplerate=rate)
        sd.check_output_settings(channels=1, samplerate=rate)
    except (sd.PortAudioError, ValueError) as exc:
        print("No compatible default input/output pair:", exc)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "manifest.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            "split,label,speaker,source,file,gain,distance,noise,rate".split(",")
        )
        for r in rows:
            rel = Path(r["split"]) / r["class"]
            folder = args.output / rel
            folder.mkdir(parents=True, exist_ok=True)
            src = args.source / rel / r["file"]
            x, sr = sf.read(src, always_2d=True, dtype="float32")
            signal = resample_poly(x.mean(axis=1), rate, sr)
            for gain in args.volumes:
                y = np.pad(np.clip(signal * gain, -1, 1), (rate // 4, rate))
                rec = sd.playrec(y, samplerate=rate, channels=1, blocking=True)
                if sd.get_status():
                    raise RuntimeError(str(sd.get_status()))
                dest = folder / (uuid.uuid4().hex + ".wav")
                sf.write(dest, rec, rate, subtype="FLOAT")
                writer.writerow(
                    [
                        r["split"],
                        r["class"],
                        r["speaker"],
                        src,
                        dest.name,
                        gain,
                        args.distance,
                        args.noise,
                        rate,
                    ]
                )
                f.flush()


if __name__ == "__main__":
    main()
