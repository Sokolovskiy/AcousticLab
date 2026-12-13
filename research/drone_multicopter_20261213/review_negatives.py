"""Prepare a small, unlabelled review queue from already evaluated development audio."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_20261213.core import LAB, digest, save


def main():
    source = ROOT / "research/extended_independent_baseline_20261213/evaluated-annotation-manifest.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    names = {int(r["index"]): r["display_name"] for r in data["classes"]}
    requested = {"chainsaw": {"Chainsaw"}, "diesel": {"Diesel engine"},
                 "helicopter": {"Helicopter"}, "vacuum_cleaner": {"Vacuum cleaner"},
                 "whistle": {"Whistling", "Whistle"}}
    queue = []
    for family, labels in requested.items():
        groups = set()
        for row in sorted(data["records"], key=lambda r: r["record_id"]):
            if row["split"] not in ("development", "validation"):
                raise ValueError("Unexpected holdout in allowed source manifest")
            if not labels.intersection(names[i] for i in row["source_positive"]):
                continue
            if row["group"] in groups:
                continue
            path = ROOT / "research/non_music_expansion_20261213" / row["path"]
            if digest(path) != row["sha256"]:
                raise ValueError("Review source hash mismatch")
            queue.append(dict(record_id=row["record_id"], path=path.relative_to(ROOT).as_posix(),
                              sha256=row["sha256"], source_split=row["split"], source_group=row["group"],
                              requested_negative_family=family, label=None, verified=False, status="pending",
                              scope=[521], instruction="Listen to the full recording, annotate multicopter presence/absence/unknown and time intervals; other source labels do not prove absence"))
            groups.add(row["group"])
            if len(groups) == 3:
                break
    save(LAB / "negative-review-queue.json", dict(source_manifest=source.relative_to(ROOT).as_posix(),
         source_sha256=digest(source), selection="First three distinct source groups per requested class, sorted record ID; no model scores",
         existing_final_holdout_accessed=False, training_use=False, records=queue,
         unavailable_families=sorted(set(requested)-{r["requested_negative_family"] for r in queue})))
    print("Prepared", len(queue), "unlabelled review examples")


if __name__ == "__main__":
    main()
