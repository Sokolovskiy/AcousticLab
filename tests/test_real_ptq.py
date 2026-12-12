import json
from pathlib import Path
import pytest
from src.config import ROOT
from src.models.manager import sha256


def test_final_calibration_and_holdout_are_source_disjoint():
    path = ROOT / "reports/yamnet-real-ptq-final/plan.json"
    if not path.exists():
        pytest.skip("Real PTQ experiment not available")
    plan = json.loads(path.read_text())
    assert {r["fold"] for r in plan["calibration"]} == {"2"}
    assert {r["fold"] for r in plan["holdout"]} == {"4"}
    assert not ({r["src_file"] for r in plan["calibration"]} & {r["src_file"] for r in plan["holdout"]})
    assert not ({r["sha256"] for r in plan["calibration"]} & {r["sha256"] for r in plan["holdout"]})


def test_failed_candidate_has_not_replaced_production():
    path = ROOT / "reports/yamnet-real-ptq-final/results.json"
    if not path.exists():
        pytest.skip("Real PTQ experiment not available")
    report = json.loads(path.read_text())
    assert not report["improved_under_predeclared_rule"]
    assert sha256(ROOT / "models/yamnet-google-verified-int8.tflite") == report["baseline_sha256"]
    assert sha256(ROOT / "models/candidate-real-ptq-smooth/yamnet-google-verified-int8.tflite") == report["candidate_sha256"]
    from scripts.recalibrate_yamnet import promote_validated
    with pytest.raises(ValueError, match="did not pass"):
        promote_validated()
    assert sha256(ROOT / "models/yamnet-google-verified-int8.tflite") == report["baseline_sha256"]


def test_real_audio_candidate_remains_full_integer():
    path = ROOT / "models/candidate-real-ptq-smooth/yamnet-google-verified-int8.tflite"
    if not path.exists():
        pytest.skip("Candidate not available")
    import tensorflow as tf
    import numpy as np
    interpreter = tf.lite.Interpreter(model_path=str(path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    assert interpreter.get_input_details()[0]["dtype"] == np.int8
    assert list(interpreter.get_output_details()[0]["shape"]) == [1,521]
    assert interpreter.get_output_details()[0]["dtype"] == np.int8
    assert all(t["dtype"] not in (np.float16,np.float32,np.float64) for t in interpreter.get_tensor_details())
