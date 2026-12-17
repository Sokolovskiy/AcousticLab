"""Build a source-selected, score-blind negative benchmark from licensed corpora."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
from pathlib import Path
import re
import struct
import subprocess
import sys
import tarfile
import zlib
from urllib.request import urlopen
import zipfile

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_review_intake_20261213.intake import read, save, sha

ESC_ROOT = ROOT / "models/validation/esc50"
ESC_REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC_URL = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_REVISION}"
SPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
SPEECH_MD5 = "42e2234ba48799c1f50f24a7926300a1"
CATEGORIES = {
    "wind": ("wind",),
    "transport": ("engine", "train", "car_horn", "airplane"),
    "domestic": ("washing_machine", "vacuum_cleaner", "door_wood_knock", "door_wood_creaks",
                 "can_opening", "clock_tick", "clock_alarm", "keyboard_typing", "mouse_click", "toilet_flush"),
}
OLD_SOURCE = re.compile(
    r"(?i)(?:esc50[:-]|fsd50k[:-]|freesound[:-])([0-9]+)"
    r"|freesound\.org/(?:s/|[^\s\x22]*/sounds/)([0-9]+)"
    r"|\b[1-5]-([0-9]+)-[A-Z]-[0-9]+\.wav"
)
SPEAKER = re.compile(r"(?i)librispeech[:/-](?:speaker:)?([0-9]+)(?:-|\b)")


def inventory():
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
    names = [name for name in paths if name.startswith(("research/", "models/validation/"))
             and (name.endswith(("manifest.json", "acquired.json", "negative-review-queue.csv"))
                  or ("/manifest-" in name and name.endswith(".json")))]
    old_ids, speakers, fingerprints = set(), set(), set()
    for name in names:
        with (ROOT / name).open(encoding="utf-8-sig") as file:
            content = file.read()
        old_ids.update(next(group for group in match.groups() if group is not None)
                       for match in OLD_SOURCE.finditer(content))
        speakers.update(SPEAKER.findall(content))
        fingerprints.update(re.findall(r"(?i)\b[a-f0-9]{64}\b", content))
    return old_ids, speakers, fingerprints, {
        name: sha(ROOT / name) for name in names
    }


def audio_row(path, **fields):
    pcm, rate = sf.read(path, dtype="float32", always_2d=True)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                pcm_sha256=hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest(),
                rate=rate, duration=len(pcm) / rate, **fields)


def environmental(output):
    old_ids, _, old_hashes, files = inventory()
    tree = read(ESC_ROOT / "source-tree.json")
    if tree["sha"] != ESC_REVISION:
        raise ValueError("Pinned ESC-50 revision changed")
    blobs = {row["path"]: row["sha"] for row in tree["tree"]}
    licenses = {}
    for line in (ESC_ROOT / "LICENSE").read_text(encoding="utf-8").splitlines():
        match = re.match(r"^- \[([^]]+)\.ogg\]: (.+) \[([^]]+)\]$", line)
        if match:
            key, credit, license_name = match.groups()
            licenses[key] = credit, license_name
    category_to_family = {category: family for family, categories in CATEGORIES.items() for category in categories}
    with (ESC_ROOT / "esc50.csv").open(encoding="utf-8", newline="") as file:
        sources = list(csv.DictReader(file))
    seen = set()
    chosen = []
    for row in sorted(sources, key=lambda item: item["filename"]):
        name = row["filename"]
        license_data = licenses.get(name.rsplit("-", 1)[0])
        if (row["category"] not in category_to_family or row["src_file"] in old_ids or row["src_file"] in seen
                or not license_data or license_data[1] not in {"CC0", "CC-BY", "CC-BY-NC"}
                or re.search(r"\b(drone|drones|uav|quadcopters?|multicopters?)\b", license_data[0], re.I)):
            continue
        seen.add(row["src_file"])
        chosen.append((row, license_data))
    audio = output / "esc50"
    audio.mkdir(parents=True, exist_ok=True)

    def obtain(item):
        row, (credit, license_name) = item
        name = row["filename"]
        path = audio / name
        source_path = f"audio/{name}"
        url = f"{ESC_URL}/{source_path}"
        if not path.exists():
            with urlopen(url, timeout=28) as response:
                payload = response.read()
        else:
            payload = path.read_bytes()
        header = f"blob {len(payload)}\0".encode()
        if hashlib.sha1(header + payload).hexdigest() != blobs[source_path]:
            raise ValueError(f"ESC-50 Git blob checksum mismatch: {name}")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(payload)
        record = audio_row(path, id=f"esc50:{row['src_file']}", group_id=f"freesound:{row['src_file']}",
                           family=category_to_family[row["category"]], category=row["category"],
                           corpus="ESC-50", source_url=url, original_source_id=row["src_file"],
                           attribution=credit, original_license=license_name,
                           collection_license="CC BY 3.0" if row["esc10"] == "True" else "CC BY-NC 3.0",
                           label_basis="Published environmental class and source attribution; Drone absence unreviewed")
        return record, record["sha256"] in old_hashes or record["pcm_sha256"] in old_hashes

    with ThreadPoolExecutor(max_workers=12) as pool:
        downloaded = list(pool.map(obtain, chosen))
    records = [row for row, excluded in downloaded if not excluded]
    save(output / "environmental.json", dict(records=records, excluded_exact=[row["id"] for row, excluded in downloaded if excluded],
                                             exclusion_inventory=files))
    print(Counter(row["family"] for row in records), flush=True)


def speech(output, archive):
    _, excluded_speakers, old_hashes, _ = inventory()
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != SPEECH_MD5:
            raise ValueError("LibriSpeech archive checksum mismatch")
    audio = output / "speech"
    audio.mkdir(parents=True, exist_ok=True)
    records = []
    with tarfile.open(archive, "r:gz") as bundle:
        members = {}
        for member in bundle.getmembers():
            parts = member.name.split("/")
            if len(parts) == 5 and parts[:2] == ["LibriSpeech", "dev-clean"] and member.isfile() and parts[-1].endswith(".flac"):
                members.setdefault(parts[2], []).append(member)
        allowed = sorted(set(members) - excluded_speakers, key=lambda key: hashlib.sha256(key.encode()).hexdigest())[:20]
        for speaker in allowed:
            total = 0.
            for member in sorted(members[speaker], key=lambda item: item.name):
                payload = bundle.extractfile(member).read()
                info = sf.info(io.BytesIO(payload))
                if not 2 <= info.duration <= 30:
                    continue
                path = audio / Path(member.name).name
                if not path.exists():
                    with path.open("xb") as stream:
                        stream.write(payload)
                if hashlib.sha256(payload).hexdigest() != sha(path):
                    raise ValueError("Existing LibriSpeech clip differs from the frozen source")
                row = audio_row(path, id=f"librispeech:{path.stem}", group_id=f"librispeech:speaker:{speaker}",
                                family="speech", category="read_speech", corpus="LibriSpeech dev-clean",
                                source_url=SPEECH_URL, archive_member=member.name, collection_license="CC BY 4.0",
                                attribution="V. Panayotov, G. Chen, D. Povey, S. Khudanpur and LibriVox readers",
                                label_basis="Source protocol: read audiobook speech")
                if row["sha256"] in old_hashes or row["pcm_sha256"] in old_hashes:
                    continue
                records.append(row)
                total += row["duration"]
                if total >= 60:
                    break
    save(output / "speech.json", dict(records=records, archive_sha256=sha(archive), archive_md5=SPEECH_MD5))
    print(f"Speech: {len(records)} records, {sum(row['duration'] for row in records):.1f} s", flush=True)


def fsd(output):
    from scripts.prepare_fsd50k_val import DATA, MIRROR

    old_ids, _, old_hashes, _ = inventory()
    used = {row["original_source_id"] for row in read(output / "environmental.json")["records"]}
    labels = DATA / "FSD50K.ground_truth/dev.csv"
    metadata = DATA / "FSD50K.metadata/dev_clips_info_FSD50K.json"
    descriptions = read(metadata)
    with labels.open(encoding="utf-8", newline="") as stream:
        training = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    provenance = read(ROOT / "reports/fsd50k-thresholds/validation-data.json")["official_directory"]
    central = DATA / "dev-central-directory.bin"
    if sha(central) != provenance["central_directory_sha256"]:
        raise ValueError("Official FSD50K central directory checksum changed")
    directory = {}
    data, offset = central.read_bytes(), 0
    while offset < len(data):
        fields = struct.unpack_from(zipfile.structCentralDir, data, offset)
        if fields[0] != b"PK\x01\x02":
            raise ValueError("Invalid official FSD50K central-directory entry")
        name_length, extra_length, comment_length = fields[12:15]
        name = data[offset + 46:offset + 46 + name_length].decode("utf-8")
        directory[name] = dict(crc32=fields[9], size=fields[11])
        offset += 46 + name_length + extra_length + comment_length
    audio = output / "fsd50k"
    audio.mkdir(parents=True, exist_ok=True)
    chosen, contributors = [], set()
    sizes = Counter()
    for item in sorted(training, key=lambda row: hashlib.sha256(row["fname"].encode()).hexdigest()):
        source_id = item["fname"]
        tags = set(item["labels"].split(","))
        description = descriptions[source_id]
        uploader = description["uploader"]
        title = description["title"]
        text = " ".join((title, description["description"], *description["tags"]))
        license_url = description["license"]
        if "Wind" in tags and not tags & {"Wind_chime", "Speech", "Human_voice", "Music", "Musical_instrument"}:
            family = "wind"
        elif tags & {"Train", "Car", "Motor_vehicle_(road)"} and not tags & {"Music", "Musical_instrument"}:
            family = "transport"
        else:
            continue
        if (sizes[family] >= 36 or source_id in old_ids or source_id in used or uploader in contributors
                or not uploader or re.search(r"\b(drone|drones|uav|quadcopters?|multicopters?)\b", text, re.I)
                or not any(part in license_url for part in ("/publicdomain/zero/", "/licenses/by/", "/licenses/by-nc/"))):
            continue
        contributors.add(uploader)
        sizes[family] += 1
        chosen.append((source_id, family, item["labels"], title, uploader, license_url))

    def obtain(item):
        source_id, family, labels, title, uploader, license_url = item
        name = f"{source_id}.wav"
        target = audio / name
        url = f"{MIRROR}/clips/dev/{name}"
        official = directory[f"FSD50K.dev_audio/{name}"]
        if target.exists():
            payload = target.read_bytes()
        else:
            with urlopen(url, timeout=60) as response:
                payload = response.read()
        if len(payload) != official["size"] or zlib.crc32(payload) != official["crc32"]:
            raise ValueError(f"FSD50K official WAV CRC/size mismatch: {name}")
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(payload)
        record = audio_row(target, id=f"fsd50k:{source_id}", group_id=f"freesound-uploader:{uploader}",
                           family=family, category=labels, corpus="FSD50K dev/train",
                           source_url=url, original_source_id=source_id,
                           original_source_url=f"https://freesound.org/s/{source_id}/",
                           attribution=f"{title} — {uploader}", collection_license=license_url,
                           archive_crc32=official["crc32"],
                           label_basis="Published environmental class and source metadata; Drone absence unreviewed")
        return record, record["sha256"] in old_hashes or record["pcm_sha256"] in old_hashes

    with ThreadPoolExecutor(max_workers=8) as pool:
        downloaded = list(pool.map(obtain, chosen))
    records = [row for row, exclude in downloaded if not exclude and row["duration"] >= 1.475]
    save(output / "fsd50k.json", dict(records=records, archive=provenance,
         labels_sha256=sha(labels), metadata_sha256=sha(metadata),
         excluded=[row["id"] for row, exclude in downloaded if exclude or row["duration"] < 1.475]))
    print(Counter(row["family"] for row in records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("environmental", "speech", "fsd"))
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.source == "speech":
        speech(args.output, args.archive)
    else:
        {"environmental": environmental, "fsd": fsd}[args.source](args.output)
