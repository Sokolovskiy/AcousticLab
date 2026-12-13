"""Acquire bounded real recordings and retain unresolved examples for human review."""
import copy
import csv
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_20261213.core import CONFIG, LAB, digest, save, split_records, validate
from research.drone_multicopter_20261213.download import RemoteFile, download
from research.drone_only_v3.prepare_public_data import recording

SOURCES = LAB / "sources"
DATA = LAB / "data"


def fetch_json(url):
    response = requests.get(url, timeout=(15, 45))
    response.raise_for_status()
    return response.json()


def old_records():
    rows = copy.deepcopy(json.loads((ROOT / "research/drone_only_v3/annotations.json").read_text(encoding="utf-8")))
    for row in rows:
        row.update(previously_reviewed=True, independent_session=False,
                   previous_use="drone_only_v3/public-20261212 train or validation",
                   target_type="electric_multicopter" if row["source"] == "DDL real" else "explicit_no_drone")
        row.pop("split", None)
    return rows


def flip_records():
    metadata = json.loads((SOURCES / "flip-record.json").read_text(encoding="utf-8"))
    item = next(f for f in metadata["files"] if f["key"].endswith("compressed.zip"))
    archive = zipfile.ZipFile(RemoteFile(item["links"]["self"], item["size"]))
    index = list(csv.DictReader((SOURCES / "flip/dataset/metadata/recordings.csv").open(encoding="utf-8-sig")))
    sessions = {r["session_id"]: r for r in csv.DictReader((SOURCES / "flip/dataset/metadata/sessions.csv").open(encoding="utf-8-sig"))}
    positive_batches, replay_families = defaultdict(list), defaultdict(list)
    selected = []
    for row in index:
        if row["has_uav"] == "true":
            positive_batches[row["acquisition_batch_id"]].append(row)
        elif row["data_origin"] == "controlled_replay":
            replay_families[row["scene_type"]].append(row)
        else:
            selected.append(row)
    # Select by published metadata only, before model scores exist.
    for rows in positive_batches.values():
        rows.sort(key=lambda r: (float(r["horizontal_distance_m"]), float(r["height_m"]), r["recording_id"]))
        selected.extend([rows[0], rows[-1]])
    for rows in replay_families.values():
        selected.append(sorted(rows, key=lambda r: r["recording_id"])[0])
    save(LAB / "acquisition-selection.json", dict(channel=0, crop_seconds=30,
        selection="All field negatives, nearest/farthest positive per acquisition batch, first controlled replay per category; no score-based selection",
        records=selected, archive_url=item["links"]["self"], archive_md5=item["checksum"]))
    names = archive.namelist()
    family_map = {"replayed_mechanical_fan": "fan", "replayed_engine_starting": "engine",
                  "replayed_engine_steady": "engine", "replayed_motorcycle": "transport",
                  "replayed_bus": "transport", "replayed_crowd": "speech",
                  "wind_in_trees": "wind", "urban_crossroad": "transport",
                  "campus_gate_traffic": "transport", "campus_roundabout": "transport"}
    def acquire(selected_row):
        archive = zipfile.ZipFile(RemoteFile(item["links"]["self"], item["size"]))
        identifier = selected_row["recording_id"]
        candidates = [n for n in names if n.endswith(f"/{identifier}/{identifier}.json")]
        if len(candidates) != 1:
            raise ValueError("Ambiguous recording metadata")
        metadata_path = SOURCES / "flip-recordings" / f"{identifier}.json"
        try:
            if not metadata_path.exists():
                metadata_path.parent.mkdir(exist_ok=True)
                metadata_path.write_bytes(archive.read(candidates[0]))
            detail = json.loads(metadata_path.read_text(encoding="utf-8"))
            file_info = next(f for f in detail["audio_files"] if f["channel_index"] == 0)
            member = "dataset/" + file_info["relative_path"]
            original = DATA / "original" / Path(member).name
            original.parent.mkdir(parents=True, exist_ok=True)
            if not original.exists():
                raw = archive.read(member)
                import hashlib
                if hashlib.sha256(raw).hexdigest() != file_info["sha256"]:
                    raise ValueError("Publisher WAV SHA256 mismatch")
                original.write_bytes(raw)
            if digest(original) != file_info["sha256"]:
                raise ValueError("Cached WAV checksum mismatch")
            pcm, rate = sf.read(original, dtype="float32", always_2d=True)
            path = DATA / "audio" / f"flip-{identifier}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                sf.write(path, pcm[:30*rate], rate, subtype="FLOAT")
            positive = selected_row["has_uav"] == "true"
            batch = selected_row["acquisition_batch_id"]
            if positive:
                group = f"flip-positive-{batch}"
            elif selected_row["data_origin"] == "controlled_replay":
                # One common replay acquisition day plus possible shared loudspeaker sources.
                group = "flip-all-controlled-replay"
            else:
                group = f"flip-background-{batch}"
            declared_date = sessions[selected_row["session_id"]]["acquisition_date"]
            independent = bool(declared_date) and batch != "batch-undated"
            row = recording(path, "Flip field" if selected_row["data_origin"] == "self_collected" else "Flip controlled replay",
                "drone" if positive else family_map.get(selected_row["scene_type"], selected_row["scene_type"]),
                int(positive), group, "https://zenodo.org/records/23613504", "CC-BY-4.0",
                "Publisher controlled acquisition: has_uav and DJI Flip model in recordings.csv; no independent listening performed. Channel 0, first 30 seconds.",
                session_id=group, source_recording_id=f"flip-{identifier}",
                independent_session=independent, previously_reviewed=False,
                target_type="electric_multicopter" if positive else "explicit_no_drone",
                source_member=member, source_sha256=file_info["sha256"], source_archive_md5=item["checksum"],
                metadata_path=metadata_path.relative_to(ROOT).as_posix(),
                family_evidence=selected_row["scene_type"], declared_session_date=declared_date,
                independence_note="Conservative batch grouping; undated historical sessions never enter test",
                physical_onset_known=False)
            print("Acquired", row["id"], row["family"], "independent", independent, flush=True)
            return row, None
        except (requests.RequestException, RuntimeError, ValueError, OSError, zipfile.BadZipFile) as exc:
            print("Acquisition failure", identifier, str(exc), flush=True)
            return None, dict(id=identifier, error=str(exc), type=type(exc).__name__)
    from concurrent.futures import ThreadPoolExecutor
    rows, failures = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, failure in pool.map(acquire, selected):
            if row is not None:
                rows.append(row)
            if failure is not None:
                failures.append(failure)
            save(LAB / "acquisition-progress.json", dict(records=rows, failures=failures))
    return rows


def fpv_review():
    """Acquire a small candidate archive; do not infer a redistribution license or labels."""
    repo = "AhmedAljaaf/Real-Time-Acoustic-Drone-Detection-Using-YAMNet-Transfer-Learning"
    # Git transport resolves a revision without relying on rate-limited GitHub API.
    import subprocess
    revision = subprocess.check_output(["git", "ls-remote", f"https://github.com/{repo}.git", "HEAD"], text=True).split()[0]
    url = f"https://raw.githubusercontent.com/{repo}/{revision}/" + quote("small multirotor aircraft.zip")
    path = download(url, DATA / "review" / "small-multirotor.zip", limit=20*1024*1024)
    archive = zipfile.ZipFile(path)
    names = archive.namelist()
    readme = requests.get(f"https://raw.githubusercontent.com/{repo}/{revision}/README.md", timeout=35)
    readme.raise_for_status()
    (SOURCES / "fpv-candidate-README.md").write_text(readme.text, encoding="utf-8")
    import re
    masters = defaultdict(list)
    for name in names:
        if name.endswith(".wav"):
            masters[re.sub(r"_chunk_\d+\.wav$", "", Path(name).name)].append(name)
    examples = []
    for master, members in sorted(masters.items()):
        members.sort(key=lambda n: int(re.search(r"_chunk_(\d+)\.wav$", n)[1]))
        for index in sorted({0, len(members)//2, len(members)-1}):
            member = members[index]
            output = DATA / "review" / "examples" / Path(member).name
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.exists():
                output.write_bytes(archive.read(member))
            examples.append(dict(path=output.relative_to(ROOT).as_posix(), sha256=digest(output),
                                 master_group=master, member=member, label=None, status="pending"))
    save(LAB / "fpv-review-queue.json", dict(repository=repo, revision=revision, source_url=url,
        archive_path=path.relative_to(ROOT).as_posix(), sha256=digest(path), members=names,
        source_groups=len(masters), examples=examples,
        status="quarantined_not_used_for_training_or_evaluation", label="unknown",
        reason="README uses unresolved placeholders; per-record source provenance, FPV subtype and audio licensing require review",
        human_review_required=True, license_review_required=True))


def main():
    if (LAB / "manifest.json").exists():
        raise FileExistsError("Final manifest exists; use a new experiment directory")
    rows = old_records() + flip_records()
    try:
        fpv_review()
    except Exception as exc:
        save(LAB / "fpv-review-queue.json", dict(status="acquisition_failed", reason=str(exc), human_review_required=True))
    rows = split_records(rows)
    validate(rows)
    save(LAB / "manifest.json", rows)
    families = sorted({r["family"] for r in rows if any(i["label"] == 0 and i["verified"] for i in r["intervals"])})
    audit = dict(recordings=len(rows), groups=len({r["group_id"] for r in rows}),
                 seconds=sum(r["duration"] for r in rows),
                 splits=dict(Counter(r["split"] for r in rows)),
                 split_groups={s: len({r["group_id"] for r in rows if r["split"] == s}) for s in ("train", "validation", "test")},
                 verified_negative_families=families, missing_negative_families=sorted(set(CONFIG["negative_families"])-set(families)),
                 fpv_verified=False, human_listening_performed=False,
                 duplicate_policy="Exact file and decoded PCM hashes plus conservative source/session/batch union; unknown approximate reuploads not excluded with certainty",
                 old_records_audited=135, existing_final_holdout_accessed=False,
                 annotation_limitation="Publisher protocol/labels, not independent human verification of audibility or precise onset")
    save(LAB / "data-audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
