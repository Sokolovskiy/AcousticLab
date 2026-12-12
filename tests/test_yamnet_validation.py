import numpy as np
import pytest

from scripts.validate_yamnet_real_audio import git_blob_hash, row_metrics, summarize


def test_reference_agreement_metrics_on_identical_scores():
    scores = np.zeros(521, dtype=np.float32)
    scores[:5] = [0.9, 0.8, 0.7, 0.6, 0.5]
    metrics = row_metrics(scores, scores.copy())
    assert metrics["top1_agreement"]
    assert metrics["top5_overlap"] == 1
    assert metrics["max_abs_error"] == 0
    report = summarize([scores], [scores])
    assert report["close_to_fp32_under_declared_checks"]
    assert report["top1_matches"] == 1


def test_many_zero_scores_do_not_hide_large_active_class_errors():
    original = np.zeros(521, dtype=np.float32)
    quantized = original.copy()
    original[:5] = [0.9, 0.8, 0.7, 0.6, 0.5]
    quantized[5:10] = original[:5]
    report = summarize([original], [quantized])
    assert report["all_classes_mae"] < 0.02
    assert report["top5_union_mae"] == pytest.approx(0.7)
    assert report["top5_mean_overlap"] == 0
    assert not report["close_to_fp32_under_declared_checks"]
    assert report["score_pairs_error_gt_0_1"] == 10


def test_validation_rejects_misaligned_class_vectors():
    with pytest.raises(ValueError):
        row_metrics(np.zeros(521), np.zeros(527))


def test_source_blob_verification_uses_git_object_format():
    assert git_blob_hash(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
