"""Check review scope and quarantine independently of remote source availability."""
import copy
import pytest
from research.drone_review_intake_20261213.intake import build_overlay, video_registry, GUI, read


def fixture(state="Negative", quarantined=False):
    record=copy.deepcopy(read(GUI/"development-manifest.json")["records"][0])
    record["quarantined"]=quarantined
    record["kind"]="fpv" if quarantined else "negative"
    annotation=dict(record_id=record["record_id"], clip_states=["Unknown"]*522, events=[], comments="", status="reviewed", reviewer="fixture",
                    review_scope=[521], full_clip_listened=True, family_audibility="Unknown", reviewed_at="2026-12-13T00:00:00Z", protocol_version="test")
    annotation["clip_states"][521]=state
    return record,annotation


def test_clip_negative_is_explicit_absence_without_fabricating_background_label():
    record,a=fixture()
    row=build_overlay([record],{record["record_id"]:a})[0]
    assert row["intervals"][0]["end"]==record["acoustics"]["duration_seconds"]
    assert row["intervals"][0]["label"]==0 and row["family_audibility"]=="Unknown"
    assert len(row["clip_states"])==522 and row["review_scope"]==[521]


def test_positive_review_does_not_clear_fpv_quarantine_or_fill_unknown_time():
    record,a=fixture("Positive",True)
    a["events"]=[dict(index=521,start=.2,end=.7,state="Positive")]
    row=build_overlay([record],{record["record_id"]:a})[0]
    assert row["quarantined"] and not row["license_review_resolved"]
    assert not row["next_training_review_eligible"]
    assert len(row["intervals"])==1 and row["intervals"][0]["start"]==.2


def test_pending_and_incomplete_queues_cannot_be_frozen():
    record,a=fixture();a["status"]="pending"
    with pytest.raises(ValueError,match="completed"):
        build_overlay([record],{record["record_id"]:a})
    with pytest.raises(ValueError,match="exactly"):
        build_overlay([record],{})


def test_long_video_and_existing_control_do_not_become_independent_test():
    rows=video_registry([dict(id="gA7-gb7l3Fc",duration=3601),dict(id="DUTQkbuzxtk",duration=80)])
    assert all(not r["eligible_for_independent_test"] and not r["license_resolved"] for r in rows)
    assert all(r["independent_recording_count"] is None for r in rows)
    assert rows[1]["previously_reviewed"] and rows[0]["loop_status"]=="not_acoustically_checked"


def test_waveform_ncc_recovers_gain_and_polarity_without_matching_noise():
    import numpy as np
    from research.drone_review_intake_20261213.loop_check import correlation
    rng=np.random.default_rng(13)
    reference=rng.normal(size=8000)
    search=rng.normal(size=30000)
    search[12000:20000]=-.7*reference+2.
    values=correlation(search,reference)
    assert np.argmax(values)==12000 and values[12000]> .999999
    assert np.max(correlation(rng.normal(size=30000),reference))<.1
