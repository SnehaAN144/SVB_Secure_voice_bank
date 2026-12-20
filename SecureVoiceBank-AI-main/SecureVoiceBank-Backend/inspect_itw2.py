from huggingface_hub import list_repo_files
from datasets import load_dataset, Audio

REPO = "mueller91/In-The-Wild"

print("=== Files in the repo ===")
for f in list_repo_files(REPO, repo_type="dataset"):
    print(f)

print("\n=== First 5 examples (audio path only, no decoding) ===")
ds = load_dataset(REPO, split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))
for i, ex in enumerate(ds):
    a = ex["audio"]
    print(i, "keys:", list(ex.keys()), "| path:", a.get("path"), "| bytes:", len(a["bytes"]) if a.get("bytes") else None)
    if i >= 4:
        break