"""Freeze verified hard negatives and append them to the existing training split."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.drone_fpv_development_import_20261217.import_fpv import compare, fingerprint
from research.drone_hard_negative_review_20261217.prepare import CANONICAL, DEFAULT, LOCK, PILOT
from research.drone_manual_review_20261213.review import validate_review, verify
from research.drone_multicopter_v2_20261214.core import validate
from research.drone_review_intake_20261213.intake import build_overlay, read, save, sha

ALLOWED_LICENSES = {"CC-BY", "CC0", "CC BY 4.0"}


def collect(queue, raw):
    verify(queue)
    manifest = queue / "development-manifest.json"
    lock = read(queue / "queue-lock.json")
    session = json.loads(raw)
    if session["manifest_sha256"] != sha(manifest) or session["class_map_sha256"] != sha(CANONICAL):
        raise ValueError("Review session does not match the queue and class map")
    records = read(manifest)["records"]
    annotations = session["annotations"]
    selection = read(LOCK)["selected"]
    if [row["record_id"] for row in records] != [row["record_id"] for row in selection]:
        raise ValueError("Review queue does not match the frozen score selection")
    overlay = build_overlay(records, annotations)
    candidates, decisions = [], []
    for source, reviewed in zip(records, overlay, strict=True):
        rid = source["record_id"]
        annotation = annotations[rid]
        state = annotation["clip_states"][521]
        validate_review(annotation, source)
        if (annotation["record_id"] != rid or annotation["audio_sha256"] != source["sha256"]
                or annotation["source_group"] != source["source_group"]
                or annotation["quarantined"] != source["quarantined"]
                or annotation["protocol_version"] != lock["protocol"] or not annotation["reviewer"].strip()
                or datetime.fromisoformat(annotation["reviewed_at"]).utcoffset() is None):
            raise ValueError(f"Review provenance mismatch: {rid}")
        if (source["source_split"] != "development" or source["kind"] != "negative"
                or source["quarantined"] or source["license"] not in ALLOWED_LICENSES):
            raise ValueError(f"Recording outside the approved development queue: {rid}")
        path = (ROOT / source["source_path"]).resolve()
        if not path.is_relative_to(ROOT / "research/non_music_expansion_20261213/audio") or sha(path) != source["sha256"]:
            raise ValueError(f"Original audio does not match the queue: {rid}")
        pcm, rate = sf.read(path, dtype="float32", always_2d=True)
        duration = len(pcm) / rate
        acoustics = source["acoustics"]
        if (duration, rate, pcm.shape[1]) != (acoustics["duration_seconds"], acoustics["sample_rate"], acoustics["channels"]):
            raise ValueError(f"Audio metadata does not match the queue: {rid}")
        intervals = reviewed["intervals"]
        decisions.append(dict(id=rid, state=state, duration=duration, audio_sha256=source["sha256"],
                              explicit_event_seconds=sum(e["end"] - e["start"] for e in annotation["events"]
                                                         if e["state"] == "Negative")))
        if state != "Negative":
            continue
        interval, = intervals
        if not (interval["verified"] and interval["label"] == 0 and interval["start"] == 0 and interval["end"] == duration):
            raise ValueError(f"Expected verified full-record absence: {rid}")
        candidates.append(dict(
            id=rid, path=source["source_path"], sha256=source["sha256"],
            pcm_sha256=hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest(),
            duration=duration, sample_rate=rate, channels=pcm.shape[1], group_id=source["source_group"],
            session_id=source["source_session"] or None, source_recording_id=source["source_parent"],
            source="Human development hard-negative review", source_url=source["source_url"],
            license=source["license"], license_status="documented_research_use", family=source["family"],
            intervals=intervals, split="train", quarantined=False, previously_reviewed=True,
            independent_session=False, verification="human_review", evidence=interval["evidence"],
            review_scope=[521], full_clip_listened=True, development_imported=True,
        ))
    if not candidates:
        raise ValueError("No completed negative reviews")
    return candidates, decisions


def audit(prior, candidates):
    low = {row["id"]: fingerprint(row) for row in prior + candidates}
    normalized = {key: hashlib.sha256(signal.astype("<f4").tobytes()).hexdigest() for key, signal in low.items()}
    high = {}
    cross, within = [], []
    blocked = set()
    for number, row in enumerate(candidates, 1):
        for old in prior:
            hit = compare(row, old, low, normalized, high)
            if hit:
                cross.append(hit)
                shared_train_group = old["split"] == "train" and old["group_id"] == row["group_id"]
                if not shared_train_group or hit["exact_or_identity"] != ["shared_origin"] or hit["waveform_checks"]:
                    blocked.add(row["group_id"])
        if number % 10 == 0 or number == len(candidates):
            print(f"Duplicate audit: {number}/{len(candidates)}", flush=True)
    for first, second in combinations(candidates, 2):
        hit = compare(first, second, low, normalized, high)
        if hit:
            within.append(hit)
            if (first["group_id"] != second["group_id"] or hit["exact_or_identity"] != ["shared_origin"]
                    or hit["waveform_checks"]):
                blocked.update((first["group_id"], second["group_id"]))
    return dict(target_pairs=len(prior) * len(candidates), incoming_pairs=math.comb(len(candidates), 2),
                target_findings=cross, within_batch_findings=within, blocked_groups=sorted(blocked),
                method="File and decoded PCM SHA-256, source relations, 1 kHz waveform templates with 8 kHz confirmation",
                limitations="Time stretching, edits and unmatched portions can evade waveform checks")


def run(output, snapshot):
    if output.exists():
        raise FileExistsError(output)
    live = DEFAULT / "local-review/default/development-reviews.json"
    raw = (snapshot if snapshot.exists() else live).read_bytes()
    candidates, decisions = collect(DEFAULT, raw)
    prior = read(PILOT)
    if {row["split"] for row in prior} != {"train", "validation"}:
        raise ValueError("Only the existing train and validation sets are allowed")
    validate(prior)
    validate(candidates)
    if len({row["id"] for row in prior + candidates}) != len(prior + candidates):
        raise ValueError("A reviewed recording ID already exists in the corpus")
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("xb") as stream:
            stream.write(raw)
    duplicates = audit(prior, candidates)
    admitted = [row for row in candidates if row["group_id"] not in duplicates["blocked_groups"]]
    if not admitted:
        raise ValueError("Duplicate audit excluded all candidate groups")
    merged = prior + admitted
    validate(merged)
    save(output / "development-manifest.json", merged)
    save(output / "training-delta.json", dict(parent_sha256=sha(PILOT), records=admitted))
    save(output / "duplicate-audit.json", duplicates)
    save(output / "review-audit.json", dict(
        status_counts=Counter(row["state"] for row in decisions), reviews=decisions,
        admitted_recordings=len(admitted), admitted_groups=len({row["group_id"] for row in admitted}),
        admitted_negative_seconds=sum(row["duration"] for row in admitted),
        split_counts=Counter(row["split"] for row in merged),
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in
               (PILOT, LOCK, CANONICAL, DEFAULT / "development-manifest.json", DEFAULT / "queue-lock.json")},
        private_snapshot=dict(path=snapshot.relative_to(ROOT).as_posix(), sha256=sha(snapshot), bytes=len(raw),
                              backup_status="independent backup not confirmed"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--snapshot", required=True, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    run(args.output, args.snapshot)
