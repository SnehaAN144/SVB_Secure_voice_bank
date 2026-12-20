import os, shutil

BASE = r"E:\SecureVoiceBank-data"
os.makedirs(BASE, exist_ok=True)

# Must be set BEFORE importing huggingface_hub so nothing is written to C:
os.environ["HF_HOME"] = os.path.join(BASE, "hf")
os.environ["HF_HUB_CACHE"] = os.path.join(BASE, "hf", "hub")
os.environ["HF_XET_CACHE"] = os.path.join(BASE, "hf", "xet")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.pop("HF_HUB_OFFLINE", None)

free_gb = shutil.disk_usage("E:\\").free / 1e9
print(f"Free space on E: {free_gb:.1f} GB")
if free_gb < 10:
    raise SystemExit("Not enough space on E: (need about 10 GB free). Free some space and retry.")

from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="mueller91/In-The-Wild",
    filename="release_in_the_wild.zip",
    repo_type="dataset",
    local_dir=os.path.join(BASE, "itw"),
)
print("Saved to:", path)