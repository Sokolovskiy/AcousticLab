"""Group-isolated evaluation, event metrics and validation-only threshold selection."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parent
CONFIG = json.loads((LAB / "protocol.json").read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def windows(record):
    count = max(0, int(np.floor((record["duration"] - .975 + 1e-9) / .5)) + 1)
    for index in range(count):
        start, end = index * .5, index * .5 + .975
        for interval_id, interval in enumerate(record["intervals"]):
            if (interval.get("verified") and interval["label"] in (0, 1)
                    and start >= interval["start"] - 1e-9 and end <= interval["end"] + 1e-9):
                yield dict(recording_id=record["id"], group_id=record["group_id"],
                           interval_id=interval_id, interval_start=interval["start"],
                           start=start, end=end, label=interval["label"], family=record["family"],
                           split=record["split"])
                break


def validate(records, check_files=True):
    from research.drone_only_v3.protocol import validate_annotations
    validate_annotations(records, check_files=check_files)
    group_splits = defaultdict(set)
    identities = defaultdict(set)
    for row in records:
        if row.get('quarantined') or row.get('license_status') not in (
                'documented_research_use', 'inherited_research_restrictions'):
            raise ValueError('Unresolved rights or quarantined recording in corpus')
        if ':' not in str(row['group_id']):
            raise ValueError('Source-prefixed group identity required')
        if row["split"] not in ("train", "validation", "test", "review"):
            raise ValueError("Invalid split")
        group_splits[row["group_id"]].add(row["split"])
        for key in ("sha256", "pcm_sha256", "session_id", "source_recording_id"):
            if row.get(key):
                identities[(key, row[key])].add(row["split"])
        if row["split"] == "test" and (row.get("previously_reviewed") or not row.get("independent_session")):
            raise ValueError("Test requires new independent sessions")
        if row.get("holdout") or "holdout" in row.get("path", "").lower():
            raise ValueError("Existing Final Holdout cannot enter this experiment")
        if row["duration"] <= 0 or not np.isfinite(row["duration"]):
            raise ValueError("Invalid duration")
    if any(len(splits) > 1 for splits in [*group_splits.values(), *identities.values()]):
        raise ValueError("Source group or exact duplicate crosses splits")


def split_records(records):
    """Conservatively union origins, then stratify source groups before decoding windows."""
    from research.drone_only_v3.protocol import group_records
    groups = group_records(records)
    strata = defaultdict(list)
    for group, rows in sorted(groups.items()):
        labels = tuple(sorted({i["label"] for r in rows for i in r["intervals"] if i["label"] in (0, 1)}))
        eligible = all(r.get("independent_session") and not r.get("previously_reviewed") for r in rows)
        strata[(labels, bool(eligible))].append(group)
    rng = np.random.default_rng(CONFIG["seed"])
    for (_, eligible), names in sorted(strata.items()):
        names = list(rng.permutation(names))
        ntest = max(1, round(len(names) * .15)) if eligible and len(names) >= 3 else 0
        nval = max(1, round(len(names) * (.15 if ntest else .3))) if len(names) >= 2 else 0
        for index, name in enumerate(names):
            split = "test" if index < ntest else "validation" if index < ntest + nval else "train"
            for row in groups[name]:
                row["split"] = split
    validate(records, check_files=False)
    return records


def weights(rows):
    """Equalize total contribution of source groups, then recordings within each group."""
    counts = Counter(r["recording_id"] for r in rows)
    group_records = defaultdict(set)
    for row in rows:
        group_records[row["group_id"]].add(row["recording_id"])
    values = np.array([1 / (counts[r["recording_id"]] * len(group_records[r["group_id"]])) for r in rows])
    return values / values.mean()


def evaluate(rows, scores, threshold):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Invalid scores or threshold")
    if any(r["label"] not in (0, 1) for r in rows):
        raise ValueError("Unknown labels cannot enter metrics")
    truth = np.array([r["label"] for r in rows], dtype=bool)
    pred = scores >= threshold
    tp, fp = int(sum(pred & truth)), int(sum(pred & ~truth))
    positives, negatives = int(sum(truth)), int(sum(~truth))
    intervals = defaultdict(list)
    for row, decision in zip(rows, pred):
        intervals[(row["recording_id"], row["interval_id"])].append((row, bool(decision)))
    alarms, exposure, positive_events, detected, delays = 0, 0., 0, 0, []
    for items in intervals.values():
        items.sort(key=lambda x: x[0]["start"])
        if items[0][0]["label"] == 1:
            positive_events += 1
            hits = [r for r, decision in items if decision]
            if hits:
                detected += 1
                delays.append(hits[0]["end"] - hits[0]["interval_start"])
        else:
            last_end, last_start, active = None, None, False
            for row, decision in items:
                exposure += row["end"] - max(row["start"], last_end if last_end is not None else row["start"])
                adjacent = last_start is not None and abs(row["start"] - last_start - .5) < 1e-8
                if decision and not (active and adjacent):
                    alarms += 1
                active, last_end, last_start = decision, row["end"], row["start"]
    return dict(windows=len(rows), positives=positives, negatives=negatives, tp=tp, fp=fp,
                fn=positives-tp, tn=negatives-fp, threshold=float(threshold),
                recall=tp/positives if positives else None,
                precision=tp/(tp+fp) if tp+fp else None,
                negative_window_rate=fp/negatives if negatives else None,
                false_alarms=alarms, negative_seconds=exposure,
                false_alarms_per_hour=alarms*3600/exposure if exposure else None,
                positive_events=positive_events, detected_events=detected,
                event_recall=detected/positive_events if positive_events else None,
                event_precision=detected/(detected+alarms) if detected+alarms else None,
                censored_missed_events=positive_events-detected,
                detected_interval_latency_seconds=delays,
                latency_median_seconds=float(np.median(delays)) if delays else None,
                average_precision=float(average_precision_score(truth, scores)) if positives and negatives else None)


def choose_threshold(rows, scores, baseline):
    """Sweep all distinct scores: event counts are not monotonic in threshold."""
    if baseline["false_alarms_per_hour"] is None or baseline["recall"] is None:
        return None, []
    scores = np.asarray(scores, dtype=np.float64)
    choices, curve = [], []
    for threshold in np.r_[np.nextafter(float(scores.max()), np.inf), np.unique(scores)]:
        stats = evaluate(rows, scores, threshold)
        curve.append({k: stats[k] for k in ("threshold", "recall", "precision", "false_alarms_per_hour", "negative_window_rate")})
        if (stats["false_alarms_per_hour"] <= baseline["false_alarms_per_hour"] + 1e-12
                and stats["negative_window_rate"] <= baseline["negative_window_rate"] + 1e-12):
            choices.append(stats)
    best = min(choices, key=lambda s: (-s["recall"], s["false_alarms"], -s["threshold"])) if choices else None
    return best, curve


def breakdown(rows, scores, threshold, key):
    return {value: evaluate([rows[i] for i in indexes], np.asarray(scores)[indexes], threshold)
            for value in sorted({r[key] for r in rows})
            for indexes in [[i for i, row in enumerate(rows) if row[key] == value]]}


def paired_bootstrap(rows, old_scores, new_scores, old_threshold, new_threshold, repeats=2000):
    """Resample sufficient statistics by source group, preserving paired comparisons."""
    old = breakdown(rows, old_scores, old_threshold, "group_id")
    new = breakdown(rows, new_scores, new_threshold, "group_id")
    groups = sorted(old)
    rng = np.random.default_rng(CONFIG["seed"])
    values = defaultdict(list)
    for _ in range(repeats):
        sample = rng.choice(groups, len(groups))
        stats = []
        for collection in (old, new):
            total = {key: sum(collection[g][key] for g in sample) for key in
                     ('tp', 'fp', 'positives', 'negatives', 'false_alarms', 'negative_seconds', 'positive_events', 'detected_events')}
            delays = [v for g in sample for v in collection[g]['detected_interval_latency_seconds']]
            stats.append((total["tp"]/total["positives"] if total["positives"] else None,
                          total["false_alarms"]*3600/total["negative_seconds"] if total["negative_seconds"] else None,
                          total['tp']/(total['tp']+total['fp']) if total['tp']+total['fp'] else None,
                          total['detected_events']/total['positive_events'] if total['positive_events'] else None,
                          total['fp']/total['negatives'] if total['negatives'] else None,
                          float(np.median(delays)) if delays else None))
        names = ('recall_delta', 'false_alarms_per_hour_delta', 'precision_delta', 'event_recall_delta',
                 'negative_window_rate_delta', 'latency_median_seconds_delta')
        for index, name in enumerate(names):
            if all(s[index] is not None for s in stats):
                values[name].append(stats[1][index] - stats[0][index])
    return dict(groups=len(groups), repeats=repeats, intervals={name: dict(valid_replicates=len(values[name]),
                ci95=np.percentile(values[name], [2.5, 97.5]).tolist() if values[name] else None)
                for name in names},
                limitation="Few source groups and short negative exposure limit inference; bootstrap cannot establish independence")


def pr_curve(rows, scores):
    if {r["label"] for r in rows} != {0, 1}:
        return None
    precision, recall, thresholds = precision_recall_curve([r["label"] for r in rows], scores)
    return dict(precision=precision.tolist(), recall=recall.tolist(), thresholds=thresholds.tolist())
