"""Freeze scoped human decisions and register video candidates without media downloads."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_manual_review_20261213.review import validate_review, verify, sha

HERE = Path(__file__).resolve().parent
GUI = ROOT / "research/drone_manual_review_20261213"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def build_overlay(records, annotations):
    """Keep explicit scope; a clip-wide Negative is an explicit absence decision."""
    if set(annotations) != {r["record_id"] for r in records}:
        raise ValueError("Review identities do not exactly match the prepared queue")
    output = []
    for record in records:
        annotation = annotations[record["record_id"]]
        validate_review(annotation, record)
        if annotation["status"] != "reviewed" or not annotation.get("reviewed_at"):
            raise ValueError("Only completed timestamped human decisions can be frozen")
        state = annotation["clip_states"][521]
        intervals = [dict(start=e["start"], end=e["end"], label={"Positive": 1, "Negative": 0, "Unknown": None}[e["state"]],
                          verified=e["state"] != "Unknown", evidence="Explicit human event annotation") for e in annotation["events"]]
        if state == "Negative":
            intervals = [dict(start=0., end=record["acoustics"]["duration_seconds"], label=0, verified=True,
                              evidence="Explicit human clip-wide Negative plus declared full listening")]
        output.append(dict(record_id=record["record_id"], source_path=record["source_path"], audio_sha256=record["sha256"],
            source_group=record["source_group"], source_split=record["source_split"], source_kind=record["kind"],
            family_hint=record["family"], family_audibility=annotation["family_audibility"],
            clip_states=annotation["clip_states"], review_scope=[521], status="reviewed",
            intervals=intervals, protocol_version=annotation["protocol_version"], reviewed_at=annotation["reviewed_at"],
            reviewer_recorded=True, full_clip_listened=annotation["full_clip_listened"],
            license=record["license"], quarantined=record["quarantined"],
            license_review_resolved=False if record["quarantined"] else None,
            development_only=True, previously_reviewed=True,
            next_training_review_eligible=record["kind"] == "negative" and state in ("Negative", "Positive")))
    return output


def video_registry(metadata):
    registry = []
    for item in metadata:
        previous = item["id"] == "DUTQkbuzxtk"
        registry.append(dict(**item, status="candidate_not_admitted_to_training",
            prior_use="Existing frozen-model development evaluation" if previous else "No known repository use before this intake",
            previously_reviewed=previous, eligible_for_independent_test=False,
            license_resolved=False, acoustic_content_verified_this_task=False,
            loop_status="not_acoustically_checked", duplicate_relation_between_videos="unknown",
            conservative_group="youtube-drone-effects-unresolved-origins", independent_recording_count=None,
            media_downloaded_this_task=False, user_start_seconds=627 if not previous else 0))
    return registry


def main():
    if (HERE / "human-overlay.json").exists():
        raise FileExistsError("Completed intake must not be overwritten")
    verify(GUI)
    source_path = GUI / "local-review/default/development-reviews.json"
    raw = source_path.read_bytes()
    session = json.loads(raw)
    manifest_path = GUI / "development-manifest.json"
    if session["manifest_sha256"] != sha(manifest_path) or session["class_map_sha256"] != read(GUI/"class-mapping.json")["canonical_sha256"]:
        raise ValueError("Human review provenance mismatch")
    records = read(manifest_path)["records"]
    overlay = build_overlay(records, session["annotations"])
    private = HERE / "private/source-review.json"
    private.parent.mkdir(parents=True, exist_ok=True)
    with private.open("xb") as stream:
        stream.write(raw)
    save(HERE / "human-overlay.json", dict(source_review_sha256=sha(private), source_manifest_sha256=sha(manifest_path),
        class_map_sha256=session["class_map_sha256"], existing_final_holdout_accessed=False,
        annotation_scope=[521], reviewer_identity_location=private.relative_to(ROOT).as_posix(), records=overlay))
    save(HERE / "review-summary.json", dict(records=len(overlay),
        statuses=dict(Counter(r["status"] for r in overlay)),
        drone_states=dict(Counter(r["clip_states"][521] for r in overlay)),
        source_kinds={kind:dict(Counter(r["clip_states"][521] for r in overlay if r["source_kind"]==kind)) for kind in ("negative","fpv")},
        quarantined=sum(r["quarantined"] for r in overlay),
        next_training_review_eligible=sum(r["next_training_review_eligible"] for r in overlay),
        human_background_family_states=dict(Counter(r["family_audibility"] for r in overlay if r["source_kind"]=="negative")),
        positive_interval_seconds=sum(i["end"]-i["start"] for r in overlay for i in r["intervals"] if i["label"]==1),
        negative_interval_seconds=sum(i["end"]-i["start"] for r in overlay for i in r["intervals"] if i["label"]==0),
        model_training_performed=False, original_reviews_modified=False))
    import yt_dlp
    metadata = []
    with yt_dlp.YoutubeDL(dict(skip_download=True,quiet=True,no_warnings=True,socket_timeout=20,retries=1,extractor_retries=1)) as downloader:
        for identifier in ("gA7-gb7l3Fc", "DUTQkbuzxtk"):
            value = downloader.extract_info("https://www.youtube.com/watch?v="+identifier, download=False)
            metadata.append({k:value.get(k) for k in ("id","title","channel","channel_id","duration","upload_date","license","description","webpage_url")})
    save(HERE / "youtube-metadata.json", dict(yt_dlp_version=yt_dlp.version.__version__, videos=metadata,
         media_downloaded=False, signed_stream_urls_stored=False))
    save(HERE / "video-candidates.json", video_registry(metadata))
    historical = ROOT / "reports/yamnet_extended/youtube-DUTQkbuzxtk"
    save(HERE / "historical-source.json", dict(source_id="DUTQkbuzxtk", evidence={
        p.relative_to(ROOT).as_posix():sha(p) for p in (historical/"REPORT.md",historical/"results.json",historical/"source.m4a",historical/"decoded.wav")},
        purpose="Prove previous development use, not new evaluation or training", media_inspected_this_task=False))
    save(HERE / "license-check.json", dict(source_url="https://freesoundstock.com/products/flying-drone-sound-effect",
        direct_product_metadata_url="https://freesoundstock.com/products/flying-drone-sound-effect.json", observed_http_status=429,
        youtube_description_mentions_paid_pack=True, purchase_performed=False, messages_sent=False,
        license_resolution="Unresolved; description does not establish this project's acquired rights"))
    print(read(HERE/"review-summary.json"))


if __name__ == "__main__":
    main()
