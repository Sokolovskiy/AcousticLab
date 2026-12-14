"""Check exclusion identities only; never open reserved audio or inspect its labels."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import LAB, digest, save


def main():
    manifest = LAB / "manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    reserved_path = ROOT / "research/non_music_expansion_20261213/holdout-manifest.json"
    reserved = json.loads(reserved_path.read_text(encoding="utf-8"))["records"]
    reserved_hashes = {r["sha256"] for r in reserved}
    reserved_sources = set()
    for row in reserved:
        if row["dataset"].lower() == "fsd50k":
            for key in ("original_source_id", "parent_recording_id", "record_id"):
                if row.get(key):
                    reserved_sources.add(str(row[key]).lower().removeprefix("fsd50k:"))
    overlaps = []
    for row in rows:
        if row["sha256"] in reserved_hashes:
            overlaps.append(dict(id=row["id"], reason="Reserved exact file hash"))
        metadata_path = row.get("metadata_path")
        if metadata_path:
            provenance = json.loads((ROOT / metadata_path).read_text(encoding="utf-8"))["provenance"]
            if (provenance.get("source_dataset") == "FSD50K"
                    and str(provenance["source_recording_id"]) in reserved_sources):
                overlaps.append(dict(id=row["id"], reason="Reserved FSD50K replay source"))
    save(LAB / "reserved-exclusion-check.json", dict(
        manifest_sha256=digest(manifest), exclusion_metadata_sha256=digest(reserved_path),
        checked_records=len(rows), source_identity_overlaps=overlaps, passed=not overlaps,
        reserved_audio_opened=False, reserved_labels_used=False,
        limitation="Exact hashes and known FSD50K replay ancestry only; anonymous DADS origins and unknown approximate duplicates remain unresolved"))
    if overlaps:
        raise ValueError("Reserved source identities overlap this experiment")
    print("Reserved audio unopened; no known identity/hash overlap")


if __name__ == "__main__":
    main()
