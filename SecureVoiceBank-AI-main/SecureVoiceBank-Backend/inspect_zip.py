import zipfile

z = zipfile.ZipFile(r"E:\SecureVoiceBank-data\itw\release_in_the_wild.zip")
names = z.namelist()
print("Total entries:", len(names))
print("First 15:", names[:15])

meta = [n for n in names if n.lower().endswith((".csv", ".json", ".txt"))]
print("Metadata files:", meta)
if meta:
    print("\n--- First lines of", meta[0], "---")
    print(z.read(meta[0]).decode("utf-8", errors="replace")[:800])
