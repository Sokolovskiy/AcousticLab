"""Verify source isolation, verified labels, preservation gates and fixed-threshold selection."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest

from src.config import ROOT
from research.drone_only_v3.protocol import (CONFIG, validate_annotations, labeled_windows,
    assign_splits, recording_weights, metrics, select_candidate, acceptance)


def annotation(name, label=0, **changes):
    row = dict(id=name, path="unused.wav", sha256="a" * 64, source_url="https://example.org/data",
               license="CC0", group_id=name, duration=3.0, independent_session=True,
               previously_reviewed=False, family="speech", verification="controlled_recording",
               evidence="Controlled source-only recording protocol", intervals=[
                   dict(start=0, end=3, label=label, verified=True)])
    row.update(changes)
    return row


def test_window_annotations_exclude_unknown_boundaries_and_unverified_intervals():
    row = annotation("record", intervals=[dict(start=0, end=1, label=0, verified=True),
        dict(start=1, end=1.5, label=None, verified=False),
        dict(start=1.5, end=3, label=1, verified=True)])
    validate_annotations([row], check_files=False)
    windows = list(labeled_windows(row))
    assert [(w["start"], w["label"]) for w in windows] == [(0, 0), (1.5, 1), (2, 1)]
    row["intervals"][0]["verified"] = False
    assert all(w["label"] == 1 for w in labeled_windows(row))


@pytest.mark.parametrize("change", [dict(verification="inferred_from_missing_drone_label"),
    dict(evidence=""), dict(intervals=[dict(start=0, end=4, label=0)]),
    dict(intervals=[dict(start=0, end=float("nan"), label=0)])])
def test_bad_or_inferred_annotations_fail_closed(change):
    with pytest.raises(ValueError):
        validate_annotations([annotation("x", **change)], check_files=False)


def test_source_groups_and_decoded_duplicates_cannot_cross_splits():
    records = [annotation(f"n{i}", sha256=f"{i:064x}") for i in range(12)]
    records[0]["session_id"] = records[1]["session_id"] = "one-session"
    records[1]["source_recording_id"] = records[2]["source_recording_id"] = "one-master"
    records[2]["pcm_sha256"] = records[3]["pcm_sha256"] = "identical-pcm"
    assign_splits(records)
    assert len({r["group_id"] for r in records[:4]}) == 1
    assert len({r["split"] for r in records[:4]}) == 1
    again = copy.deepcopy(records)
    assign_splits(again)
    assert [(r["id"], r["split"]) for r in records] == [(r["id"], r["split"]) for r in again]


def test_previously_reviewed_and_unknown_sessions_never_enter_final_test():
    records = [annotation(f"fresh{i}", sha256=f"{i:064x}") for i in range(10)]
    records += [annotation(f"old{i}", sha256=f"{i+20:064x}", previously_reviewed=True) for i in range(5)]
    records += [annotation("unknown", sha256="f" * 64, independent_session=False)]
    assign_splits(records)
    assert any(r["split"] == "test" for r in records)
    assert all(r["split"] != "test" for r in records if r["previously_reviewed"] or not r["independent_session"])


def test_recording_weights_equalize_short_and_long_recordings():
    windows = [dict(recording_id="short")] + [dict(recording_id="long")] * 9
    w = recording_weights(windows)
    assert w[0] == pytest.approx(w[1:].sum())
    assert w.mean() == pytest.approx(1)


def candidate(c, fp=.1, integer=.1, fn=0, preserved=True):
    return dict(C=c, preservation_passed=preserved, validation={
        "fp32": dict(negative_rate=fp, recall=1-fn/10, fn=fn),
        "int8": dict(negative_rate=integer, recall=1-fn/10, fn=fn)})


def test_selection_rejects_old_class_changes_and_lost_drone_recall():
    base = {p: dict(fn=0) for p in ("fp32", "int8")}
    good = candidate(.1)
    assert select_candidate([candidate(.01, fp=0, integer=0, preserved=False),
        candidate(1, fp=0, integer=0, fn=1), good], base) is good
    assert select_candidate([candidate(.01, preserved=False)], base) is None


def test_selection_uses_both_precisions_and_breaks_ties_with_smaller_c():
    base = {p: dict(fn=1) for p in ("fp32", "int8")}
    candidates = [candidate(1, fp=.1, integer=.1), candidate(.01, fp=.1, integer=.1),
                  candidate(.1, fp=0, integer=.3)]
    assert select_candidate(candidates, base)["C"] == .01
    candidates[1]["validation"]["int8"]["negative_rate"] = None
    assert select_candidate(candidates, base)["C"] == 1


def test_acceptance_requires_strict_improvement_in_each_precision_and_no_family_regression():
    base = {p: metrics([0, 0, 1], [.9, .9, .9], .768) for p in ("fp32", "int8")}
    better = {p: metrics([0, 0, 1], [.1, .9, .9], .768) for p in base}
    families = {p: {"speech": dict(fp=1)} for p in base}
    baseline_families = {p: {"speech": dict(fp=0)} for p in base}
    reasons = acceptance(better, base, families, baseline_families)
    assert all("regression in speech" in reason for reason in reasons)
    assert len(reasons) == 2
    assert acceptance(better, base, families, families) == []
    assert len(acceptance(base, base, families, families)) == 2


def test_fixed_thresholds_and_architecture_contract_are_not_recalibrated():
    assert CONFIG["thresholds"] == dict(fp32=.781, int8=.768)
    assert CONFIG["regularization_candidates"] == [.01, .1, 1]
    assert CONFIG["window_seconds"] == .975 and CONFIG["hop_seconds"] == .5
    assert not CONFIG["automatic_promotion"]


def test_integer_graph_audit_accepts_identical_baseline():
    from research.drone_only_v3.preservation import integer_graph_audit
    path = ROOT / "research/yamnet_extended/models/yamnet_extended_int8.tflite"
    assert integer_graph_audit(path, path)["passed"]


@pytest.mark.parametrize("row,expected", [(521, True), (0, False)])
def test_integer_audit_allows_only_drone_weight_changes(tmp_path, row, expected):
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as schema
    from research.drone_only_v3.preservation import integer_graph_audit
    baseline = ROOT / "research/yamnet_extended/models/yamnet_extended_int8.tflite"
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(baseline.read_bytes(), 0))
    graph = model.subgraphs[0]
    fc = next(op for op in graph.operators
              if model.operatorCodes[op.opcodeIndex].builtinCode == schema.BuiltinOperator.FULLY_CONNECTED)
    tensor = graph.tensors[fc.inputs[1]]
    data = model.buffers[tensor.buffer].data.copy().reshape(tensor.shape)
    data[row, 0] ^= 1
    model.buffers[tensor.buffer].data = data.reshape(-1)
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    candidate = tmp_path / "candidate.tflite"
    candidate.write_bytes(bytes(builder.Output()))
    assert integer_graph_audit(baseline, candidate)["passed"] is expected


def test_real_exported_candidates_keep_map_and_integer_runtime_contract():
    from src.models.base import load_labels
    from src.models.yamnet_extended import ExtendedYamnetAdapter
    baseline_labels = load_labels(ROOT / "research/yamnet_extended/models/yamnet_extended_class_map.csv")
    paths = sorted((ROOT / "research/drone_only_v3/runs").glob("*/candidates/*/model_metadata.json"))
    if not paths:
        pytest.skip("No isolated candidate exported yet")
    for path in paths:
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["automatic_promotion"] is False
        for precision in meta["exports"]:
            with pytest.raises(ValueError, match="REJECTED"):
                ExtendedYamnetAdapter(path.parent, precision)
            # Inspect the preserved artifact without admitting it to the application.
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path=str(path.parent / meta['exports'][precision]['filename']))
            interpreter.allocate_tensors()
            assert load_labels(path.parent / 'yamnet_extended_class_map.csv') == baseline_labels
            output = interpreter.get_output_details()[0]
            assert list(output["shape"]) == [1, 522]
            if precision == "int8":
                assert output["quantization"] == (1 / 256, -128)
                assert all(d["dtype"] not in (np.float16, np.float32, np.float64)
                           for d in interpreter.get_tensor_details())


def test_frozen_backbone_and_all_original_columns_stay_bitwise_equal():
    from research.drone_only_v3.train import build_reference, new_head
    from types import SimpleNamespace
    original, _ = build_reference()
    before = [a.copy() for a in original.get_weights()]
    classifier = SimpleNamespace(coef_=np.ones((1, 1024)) * .01, intercept_=np.array([-.2]))
    result = new_head(original, classifier)
    for a, b in zip(before, original.get_weights()):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(before[:-2], result.get_weights()[:-2]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(before[-2], result.get_weights()[-2][:, :521])
    np.testing.assert_array_equal(before[-1], result.get_weights()[-1][:521])
    np.testing.assert_array_equal(result.get_weights()[-2][:, 521], np.float32(.01))


def test_public_sources_do_not_invent_sessions_or_promote_anonymous_negatives_to_test():
    path = ROOT / "research/drone_only_v3/annotations.json"
    if not path.exists():
        pytest.skip("Public data has not been prepared")
    rows = json.loads(path.read_text(encoding="utf-8"))
    validate_annotations(rows)
    assign_splits(rows)
    assert all(r["split"] != "test" for r in rows if not r["independent_session"])
    assert all(r["verification"] in ("explicit_binary_annotation", "controlled_recording") for r in rows)
