import os
from datasets import load_dataset, Audio

SPLIT = "train"          # change if step 2 shows a different split name
LABEL_COL = "label"      # change if step 2 shows a different column name
PER_CLASS = 100          # clips to save per class
OUT = os.path.join("data_raw", "itw")

ds = load_dataset("mueller91/In-The-Wild", split=SPLIT, streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))   # keep raw bytes, no decoder needed
ds = ds.shuffle(seed=42, buffer_size=1000)          # mix speakers, not just the first one

names = ds.features[LABEL_COL].names if hasattr(ds.features[LABEL_COL], "names") else None
print("Label names:", names)

counts = {}
for ex in ds:
    lab = ex[LABEL_COL]
    lab_name = names[lab] if names else str(lab)
    if counts.get(lab_name, 0) >= PER_CLASS:
        if len(counts) >= 2 and all(v >= PER_CLASS for v in counts.values()):
            break
        continue
    folder = os.path.join(OUT, lab_name)
    os.makedirs(folder, exist_ok=True)
    ext = os.path.splitext(ex["audio"].get("path") or "")[1] or ".wav"
    i = counts.get(lab_name, 0)
    with open(os.path.join(folder, f"{lab_name}_{i:04d}{ext}"), "wb") as f:
        f.write(ex["audio"]["bytes"])
    counts[lab_name] = i + 1
    print(counts, end="\r")

print("\nDone:", counts)