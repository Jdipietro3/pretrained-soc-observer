# Sets up data/ from the LG HG2 dataset (Kollmeyer, McMaster, Mendeley cp3473x7xv v3)
# and the EPA drive-cycle speed traces. Run from the repo root.
#
# HG2 comes as one zip (about 260 MB) from the dataset page's "Download All" link,
# which goes through Mendeley's public API. Single-file links go through a browser
# check, so don't switch to those. Every file is checked against the hashes Mendeley
# publishes, and only what we use is unpacked. Safe to rerun.
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

HG2_API = "https://data.mendeley.com/public-api/datasets/cp3473x7xv"
HG2_VERSION = 3
HG2_DIR = Path("data/hg2")
HG2_ZIP = Path("data/hg2_cp3473x7xv-3.zip")
EPA_DIR = Path("data/drive_cycles")

EPA_FILES = {
    "udds.txt": "https://www.epa.gov/sites/default/files/2015-10/uddscol.txt",
    "hwfet.txt": "https://www.epa.gov/sites/default/files/2015-10/hwycol.txt",
    # the light-duty "Unified" LA92 that HG2 used; 2021-01/la92col.txt is the heavy-duty one
    "la92.txt": "https://www.epa.gov/sites/default/files/2015-10/la92dds.txt",
    "us06.txt": "https://www.epa.gov/system/files/other-files/2025-03/us06col.txt",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "soc-observer-data-setup"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


# EPA speed traces (time in s, speed in mph, two header lines). No hashes published.
EPA_DIR.mkdir(parents=True, exist_ok=True)
for name, url in EPA_FILES.items():
    path = EPA_DIR / name
    if not path.exists():
        path.write_bytes(get(url))
    print(f"{path}: {len(path.read_text().splitlines())} lines")

# HG2: expected hashes for the "Original" dataset, from Mendeley's public API.
# Each test is there as .mat and .csv with the same data; the .mat files are a sixth
# of the size, so the .csv copies (and the "Prepared" folder) are skipped.
folders = json.loads(get(f"{HG2_API}/folders/{HG2_VERSION}"))
root = next(f for f in folders if f["name"].startswith("LG_HG2_Original"))
expected = {}  # (folder name, file name) -> sha256
for folder in [f for f in folders if f.get("parent_id") == root["id"]] + [root]:
    files = json.loads(get(f"{HG2_API}/files?folder_id={folder['id']}&version={HG2_VERSION}"))
    for f in files:
        if f["filename"].endswith((".mat", ".txt", ".pdf")):
            expected[(folder["name"], f["filename"])] = f["content_details"]["sha256_hash"]
print(f"HG2: {len(expected)} files expected")

if not HG2_ZIP.exists():
    HG2_ZIP.write_bytes(get(f"https://data.mendeley.com/public-api/zip/cp3473x7xv/download/{HG2_VERSION}"))
print(f"HG2 zip: {HG2_ZIP.stat().st_size / 1e6:.0f} MB")

found = {}
with zipfile.ZipFile(HG2_ZIP) as z:
    for info in z.infolist():
        parts = Path(info.filename).parts
        if len(parts) < 2 or (parts[-2], parts[-1]) not in expected:
            continue
        key = (parts[-2], parts[-1])
        data = z.read(info)
        if hashlib.sha256(data).hexdigest() != expected[key]:
            raise RuntimeError(f"hash mismatch for {info.filename}")
        out_dir = HG2_DIR if key[0] == root["name"] else HG2_DIR / key[0]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / key[1]).write_bytes(data)
        found[key] = True

missing = [k for k in expected if k not in found]
print(f"HG2: unpacked {len(found)} files into {HG2_DIR}, {len(missing)} missing")
for k in missing:
    print("   missing:", "/".join(k))

# Panasonic 18650PF (Kollmeyer, UW-Madison, Mendeley wykht8y7tg v1): the second cell, NCA
# chemistry, 2.9 Ah. Same route as HG2: one zip from the public API, every file checked
# against Mendeley's hashes, only .mat and .txt unpacked (EIS .csv files aren't used).
# The folders are kept as they are, e.g. data/panasonic/25degC/Drive cycles/.
PANA_API = "https://data.mendeley.com/public-api/datasets/wykht8y7tg"
PANA_VERSION = 1
PANA_DIR = Path("data/panasonic")
PANA_ZIP = Path("data/panasonic_wykht8y7tg-1.zip")

folders = json.loads(get(f"{PANA_API}/folders/{PANA_VERSION}"))
by_id = {f["id"]: f for f in folders}


def folder_path(f):
    """A folder's path below the dataset's top folder, from its parent links."""
    parts = []
    while f is not None and not f["name"].startswith("Panasonic 18650PF Data"):
        parts.insert(0, f["name"])
        f = by_id.get(f.get("parent_id"))
    return Path(*parts) if parts else Path()


expected = {}  # (folder path, file name) -> sha256
for folder in folders:
    for f in json.loads(get(f"{PANA_API}/files?folder_id={folder['id']}&version={PANA_VERSION}")):
        if f["filename"].endswith((".mat", ".txt")):
            expected[(folder_path(folder), f["filename"])] = f["content_details"]["sha256_hash"]
print(f"Panasonic: {len(expected)} files expected")

if not PANA_ZIP.exists():
    PANA_ZIP.write_bytes(get(f"https://data.mendeley.com/public-api/zip/wykht8y7tg/download/{PANA_VERSION}"))
print(f"Panasonic zip: {PANA_ZIP.stat().st_size / 1e6:.0f} MB")

by_hash = {h: k for k, h in expected.items()}
found = set()
with zipfile.ZipFile(PANA_ZIP) as z:
    for info in z.infolist():
        if not info.filename.endswith((".mat", ".txt")):
            continue
        data = z.read(info)
        key = by_hash.get(hashlib.sha256(data).hexdigest())
        if key is None or key[1] != Path(info.filename).name:
            continue  # not a file Mendeley lists, or a copy under another name
        out_dir = PANA_DIR / key[0]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / key[1]).write_bytes(data)
        found.add(key)

missing = [k for k in expected if k not in found]
print(f"Panasonic: unpacked {len(found)} files into {PANA_DIR}, {len(missing)} missing")
for k in missing:
    print("   missing:", "/".join(map(str, k)))
