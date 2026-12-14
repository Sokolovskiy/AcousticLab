"""Verify candidate waveform matches at 8kHz with sub-millisecond alignment."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from research.drone_review_intake_20261213.loop_check import correlation, sha


def verify_match(search, reference, approximate_seconds, radius=16):
    approximate=round(approximate_seconds*8000)
    start=max(0,approximate-radius)
    end=min(len(search),approximate+len(reference)+radius)
    values=correlation(search[start:end],reference)
    offset=int(np.argmax(values))
    return dict(start_seconds=(start+offset)/8000,ncc_8khz=float(values[offset]))


def main():
    output=HERE/"waveform-verification.json"
    if output.exists():
        raise FileExistsError("Existing waveform verification must be preserved")
    original=json.loads((HERE/"loop-analysis.json").read_text(encoding="utf-8"))
    long_audio,rate=sf.read(HERE/"private/long-8khz.wav",dtype="float32")
    short_audio,short_rate=sf.read(HERE/"private/short-8khz.wav",dtype="float32")
    assert rate==short_rate==8000
    same=[]
    for scan in original["same_video_scans"]:
        start=round(scan["template_start_seconds"]*8000)
        reference=long_audio[start:start+64000]
        matches=[verify_match(long_audio,reference,m["start_seconds"]) for m in scan["matches"]]
        verified=[m for m in matches if m["ncc_8khz"]>=.95]
        gaps=np.diff([m["start_seconds"] for m in verified])
        same.append(dict(template_start_seconds=scan["template_start_seconds"],template_seconds=8,
                         verified_matches=verified,most_common_successive_gaps_seconds=Counter(round(float(g),3) for g in gaps).most_common(5)))
    cross=[]
    for scan in original["cross_video_scans"]:
        start=round(scan["short_video_template_start"]*8000)
        reference=short_audio[start:start+64000]
        matches=[verify_match(long_audio,reference,m["start_seconds"]) for m in scan["matches"]]
        cross.append(dict(short_template_start_seconds=scan["short_video_template_start"],template_seconds=8,
                          verified_matches=[m for m in matches if m["ncc_8khz"]>=.95]))
    result=dict(parent_analysis_sha256=sha(HERE/"loop-analysis.json"),sample_rate=8000,
                method="Refine each 1kHz candidate within +/-16 samples at 8kHz; full 8-second waveform NCC >=0.95",
                same_video=same,cross_video=cross,
                limitation="Sampled waveform overlap only; not proof of physical UAV type, field provenance, unique-content duration or license")
    with output.open("x",encoding="utf-8") as stream:json.dump(result,stream,indent=2,allow_nan=False)
    candidates=json.loads((HERE/"video-candidates.json").read_text(encoding="utf-8"))
    related=any(s["verified_matches"] for s in cross)
    for row in candidates:
        row["previously_reviewed"]=True
        row["waveform_checked_this_task"]=True
        row["duplicate_relation_between_videos"]="shared_8_second_waveform_excerpt_detected" if related else "not_established_by_sampled_templates"
        row["media_downloaded_this_task"]=row["id"]=="gA7-gb7l3Fc"
        if row["id"]=="gA7-gb7l3Fc":
            row["loop_status"]="repeated_waveform_excerpts_confirmed" if any(s["verified_matches"] for s in same) else "not_detected_by_sampled_templates"
    with (HERE/"waveform-video-candidates.json").open("x",encoding="utf-8") as stream:json.dump(candidates,stream,indent=2,ensure_ascii=False)
    print(json.dumps({"self_verified":[len(s["verified_matches"]) for s in same],
                     "cross_verified":[len(s["verified_matches"]) for s in cross],
                     "gaps":[s["most_common_successive_gaps_seconds"] for s in same]}))


if __name__=="__main__":
    main()
