"""Inspect and pin source metadata before selecting any acoustic examples."""
import json
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_20261213.download import RemoteFile

LAB = Path(__file__).resolve().parent
SOURCES = LAB / "sources"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def get(url):
    response = requests.get(url, timeout=(20, 90))
    response.raise_for_status()
    return response


def inspect():
    SOURCES.mkdir(exist_ok=True)
    record = get("https://zenodo.org/api/records/23613504").json()
    save(SOURCES / "flip-record.json", record)
    item = next(f for f in record["files"] if f["key"].endswith("compressed.zip"))
    archive = zipfile.ZipFile(RemoteFile(item["links"]["self"], item["size"]))
    save(SOURCES / "flip-archive-index.json", [dict(name=i.filename, size=i.file_size, crc32=i.CRC) for i in archive.infolist()])
    names = archive.namelist()
    docs = [n for n in names if (n.startswith("dataset/metadata/") and n.endswith(".csv"))
            or n in ("README.md", "LICENSE.txt", "dataset/README.md")]
    print("Documentation", docs, flush=True)
    for name in docs:
        if archive.getinfo(name).file_size < 500000:
            path = SOURCES / "flip" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
    for category in ("real_uav", "real_background", "replay_non_uav"):
        matching = [n for n in names if f"/data/{category}/" in n and n.endswith(".json")]
        print(category, len(matching), flush=True)
        if matching:
            value = json.loads(archive.read(matching[0]))
            save(SOURCES / f"flip-{category}-example.json", value)
            print(value, flush=True)
    for repo in ("AhmedAljaaf/Real-Time-Acoustic-Drone-Detection-Using-YAMNet-Transfer-Learning", "Rouxxel/drone_sound_profile_detection"):
        commit = get(f"https://api.github.com/repos/{repo}/commits/HEAD").json()["sha"]
        tree = get(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1").json()
        prefix = repo.split("/")[0]
        save(SOURCES / f"{prefix}-tree.json", dict(repository=repo, revision=commit, tree=tree))
        for entry in tree.get("tree", []):
            if entry["path"].lower() in ("readme.md", "license", "license.md", "license.txt"):
                response = get(f"https://raw.githubusercontent.com/{repo}/{commit}/{entry['path']}")
                (SOURCES / f"{prefix}-{Path(entry['path']).name}").write_bytes(response.content)
        print(repo, commit, flush=True)


if __name__ == "__main__":
    inspect()
