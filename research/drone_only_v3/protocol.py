"""Annotation, source grouping, fixed-threshold selection, and preservation gates."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parent
CONFIG = json.loads((LAB / "config.json").read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def validate_annotations(records, check_files=True):
    ids = set()
    for row in records:
        if row["id"] in ids:
            raise ValueError("Duplicate recording ID")
        ids.add(row["id"])
        for key in ("group_id", "source_url", "license", "sha256", "path"):
            if not row.get(key):
                raise ValueError(f"Missing {key}: {row['id']}")
        if row.get("verification") not in ("explicit_binary_annotation", "controlled_recording", "human_review"):
            raise ValueError("An explicit Drone annotation or controlled recording protocol is required")
        if not row.get("evidence"):
            raise ValueError("Missing annotation evidence")
        if check_files and digest(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Audio checksum mismatch")
        previous_end = 0.0
        for interval in row["intervals"]:
            start, end = interval["start"], interval["end"]
            if not np.isfinite([start, end]).all() or not 0 <= start < end <= row["duration"] + 1e-8:
                raise ValueError("Invalid annotation interval")
            if start < previous_end:
                raise ValueError("Overlapping annotation intervals")
            if interval["label"] not in (0, 1, None):
                raise ValueError("Drone label must be 0, 1, or unknown")
            previous_end = end


def labeled_windows(row, seconds=.975, hop=.5):
    """Keep only full source windows wholly inside a verified interval."""
    count = max(0, int(np.floor((row["duration"] - seconds + 1e-9) / hop)) + 1)
    for index in range(count):
        start, end = index * hop, index * hop + seconds
        for interval in row["intervals"]:
            if (interval["label"] is not None and interval.get("verified", False)
                    and start >= interval["start"] - 1e-9 and end <= interval["end"] + 1e-9):
                yield dict(recording_id=row["id"], group_id=row["group_id"], start=start, end=end,
                           label=interval["label"], family=row["family"], split=row.get("split"))
                break


def group_records(records):
    """Union known sessions, source recordings, and exact decoded-audio duplicates."""
    parents = {r["id"]: r["id"] for r in records}

    def find(value):
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    seen = {}
    for row in records:
        keys = [("group", row["group_id"]), ("checksum", row["sha256"])]
        for name in ("pcm_sha256", "session_id", "source_recording_id"):
            if row.get(name):
                keys.append((name, row[name]))
        for key in keys:
            if key in seen:
                a, b = find(row["id"]), find(seen[key])
                parents[max(a, b)] = min(a, b)
            else:
                seen[key] = row["id"]
    groups = defaultdict(list)
    for row in records:
        groups[find(row["id"])].append(row)
    for group, rows in groups.items():
        for row in rows:
            row["group_id"] = group
    return groups


def assign_splits(records, seed=20261211):
    """Split source groups before feature extraction; uncertain sessions stay development-only."""
    groups = group_records(records)
    strata = defaultdict(list)
    for group, rows in sorted(groups.items()):
        labels = tuple(sorted({i["label"] for r in rows for i in r["intervals"] if i["label"] is not None}))
        eligible = all(r.get("independent_session", False) and not r.get("previously_reviewed", False) for r in rows)
        strata[(labels, eligible)].append(group)
    rng = np.random.default_rng(seed)
    assignments = {}
    for (_, eligible), names in sorted(strata.items()):
        names = list(rng.permutation(names))
        if eligible and len(names) >= 3:
            ntest = max(1, round(len(names) * .15))
            nval = max(1, round(len(names) * .15))
        else:
            ntest, nval = 0, max(1, round(len(names) * .3)) if len(names) >= 2 else 0
        for index, group in enumerate(names):
            assignments[group] = "test" if index < ntest else "validation" if index < ntest + nval else "train"
    for row in records:
        row["split"] = assignments[row["group_id"]]
    return dict(groups=len(groups), recording_counts=dict(Counter(r["split"] for r in records)),
                window_counts=dict(Counter(w["split"] for r in records for w in labeled_windows(r))))


def recording_weights(windows):
    counts = Counter(w["recording_id"] for w in windows)
    weights = np.array([1 / counts[w["recording_id"]] for w in windows], dtype=np.float64)
    return weights / weights.mean()


def metrics(truth, scores, threshold):
    y, s = np.asarray(truth, dtype=bool), np.asarray(scores, dtype=float)
    if y.shape != s.shape or not np.isfinite(s).all():
        raise ValueError("Invalid evaluation scores")
    positive, negative = int(y.sum()), int((~y).sum())
    pred = s >= threshold
    tp, fp = int(sum(pred & y)), int(sum(pred & ~y))
    return dict(windows=len(y), positives=positive, negatives=negative, tp=tp, fp=fp,
                fn=positive-tp, tn=negative-fp, threshold=threshold,
                recall=tp/positive if positive else None,
                negative_rate=fp/negative if negative else None,
                negative_rate_ge_05=float(np.mean(s[~y] >= .5)) if negative else None,
                ap=float(average_precision_score(y, s)) if positive and negative else None)


def select_candidate(candidates, baseline):
    """Select only on validation, with both precision paths and old-class gates enforced."""
    eligible = []
    for candidate in candidates:
        if not candidate["preservation_passed"]:
            continue
        stats = candidate.get("validation", {})
        if any(p not in stats or stats[p]["recall"] is None or stats[p]["negative_rate"] is None
               or stats[p]["fn"] > baseline[p]["fn"] for p in ("fp32", "int8")):
            continue
        eligible.append(candidate)
    return min(eligible, key=lambda c: (sum(c["validation"][p]["negative_rate"] for p in ("fp32", "int8")),
                  -sum(c["validation"][p]["recall"] for p in ("fp32", "int8")), c["C"])) if eligible else None


def acceptance(candidate, baseline, family_stats, baseline_family_stats):
    reasons = []
    for precision in ("fp32", "int8"):
        c, b = candidate[precision], baseline[precision]
        if c["negative_rate"] is None or b["negative_rate"] is None or c["negative_rate"] >= b["negative_rate"]:
            reasons.append(f"{precision}: negative exceedance rate did not strictly decrease")
        if c["recall"] is None or c["fn"] > b["fn"]:
            reasons.append(f"{precision}: Drone recall unavailable or degraded")
        for family, stats in family_stats.get(precision, {}).items():
            if stats["fp"] > baseline_family_stats[precision][family]["fp"]:
                reasons.append(f"{precision}: regression in {family}")
    return reasons
