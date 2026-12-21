import csv, io, os, random, shutil, wave, zipfile
from collections import defaultdict

ZIP_PATH = r"E:\SecureVoiceBank-data\itw\release_in_the_wild.zip"
OUT_DIR = r"E:\SecureVoiceBank-data\itw_sample"
PER_CLASS = {"train": 60, "val": 20, "test": 20}   # clips per class in each split
MAX_PER_SPEAKER_PER_CLASS = 6
MIN_SECONDS = 4.0
SEED = 42
LABEL_MAP = {"bona-fide": "human", "spoof": "ai"}
ROOT = "release_in_the_wild/"

random.seed(SEED)
z = zipfile.ZipFile(ZIP_PATH)

rows = list(csv.DictReader(io.TextIOWrapper(z.open(ROOT + "meta.csv"), encoding="utf-8-sig")))
print("Rows in meta.csv:", len(rows))

# 1) Split SPEAKERS (not clips) so no voice appears in more than one split
speakers = sorted({r["speaker"] for r in rows})
random.shuffle(speakers)
n = len(speakers)
n_train, n_val = round(n * 0.6), round(n * 0.2)
split_speakers = {
    "train": set(speakers[:n_train]),
    "val": set(speakers[n_train:n_train + n_val]),
    "test": set(speakers[n_train + n_val:]),
}
assert not (split_speakers["train"] & split_speakers["val"])
assert not (split_speakers["train"] & split_speakers["test"])
assert not (split_speakers["val"] & split_speakers["test"])
for s, sp in split_speakers.items():
    print(f"{s}: {len(sp)} speakers")

_warned = False
def duration_seconds(data):
    global _warned
    try:
        import soundfile as sf
        return sf.info(io.BytesIO(data)).duration
    except Exception as e:
        if not _warned:
            print("duration error (shown once):", repr(e))
            _warned = True
        return 0.0

# 2) Sample clips per split and class
manifest = []
summary = {}
for split, spk in split_speakers.items():
    for label, cls in LABEL_MAP.items():
        cands = [r for r in rows if r["speaker"] in spk and r["label"] == label]
        random.shuffle(cands)
        out_folder = os.path.join(OUT_DIR, split, cls)
        os.makedirs(out_folder, exist_ok=True)
        per_spk = defaultdict(int)
        saved = 0
        for r in cands:
            if saved >= PER_CLASS[split]:
                break
            if per_spk[r["speaker"]] >= MAX_PER_SPEAKER_PER_CLASS:
                continue
            try:
                data = z.read(ROOT + r["file"])
            except KeyError:
                continue
            if duration_seconds(data) < MIN_SECONDS:
                continue
            new_name = f"{cls}_{saved:04d}.wav"
            with open(os.path.join(out_folder, new_name), "wb") as f:
                f.write(data)
            manifest.append([split, cls, new_name, r["file"], r["speaker"]])
            per_spk[r["speaker"]] += 1
            saved += 1
        summary[(split, cls)] = saved
        if saved < PER_CLASS[split]:
            print(f"WARNING: only {saved} of {PER_CLASS[split]} found for {split}/{cls}")

# 3) Manifest + attribution
with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["split", "class", "file", "original_file", "speaker"])
    w.writerows(manifest)
try:
    with z.open(ROOT + "attribution.txt") as src, open(os.path.join(OUT_DIR, "attribution.txt"), "wb") as dst:
        shutil.copyfileobj(src, dst)
except KeyError:
    pass

print("\nDone. Clips saved:")
for (split, cls), c in summary.items():
    print(f"  {split}/{cls}: {c}")
print("Output folder:", OUT_DIR)

