"""Validate real exported bundles, preserved IDs and data isolation."""
import csv
import json
from pathlib import Path
import numpy as np
import pytest
from src.config import ROOT, Settings
from src.models.base import load_labels
from src.models.yamnet import patches
from src.models.yamnet_extended import ExtendedYamnetAdapter
from src.models.catalog import EXTENDED_DIRECTORY, MODEL_OPTIONS
from src.models.manager import sha256
from research.yamnet_extended.scripts.run_experiment import split_assignments, validate_manifest

REPORTS = ROOT / "reports/yamnet_extended"


@pytest.fixture(scope="module")
def bundle():
    if not (EXTENDED_DIRECTORY / "model_metadata.json").exists():
        pytest.skip("Run the isolated YAMNet extension experiment first")
    return json.loads((EXTENDED_DIRECTORY / "model_metadata.json").read_text(encoding="utf-8"))


def test_map_preserves_all_original_ids_and_appends_custom_drone(bundle):
    original = load_labels(ROOT / "models/yamnet_class_map.csv")
    extended = load_labels(EXTENDED_DIRECTORY / "yamnet_extended_class_map.csv")
    assert extended[:521] == original
    assert len(extended) == 522
    assert (extended[-1].index, extended[-1].mid, extended[-1].name) == (521, "custom:drone", "Drone")


def test_unknown_labels_are_not_scored_as_negatives():
    from src.research import multilabel_metrics
    from src.models.base import ClassLabel
    labels = [ClassLabel(0, "a", "Known"), ClassLabel(1, "b", "Unknown")]
    result = multilabel_metrics([[1, 0]], [[.9, .99]], labels, .5, [[True, False]])
    assert result["precision_micro"] == result["recall_micro"] == result["f1_micro"] == 1
    assert result["per_class"][1]["known_samples"] == 0
    assert result["per_class"][1]["ap"] is None


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_actual_model_loading_and_preprocessing_match_existing_pipeline(bundle, precision):
    if precision not in bundle["exports"]:
        pytest.skip("INT8 export did not succeed; failure retained in metadata")
    import soundfile as sf
    path = ROOT / "research/yamnet_extended/datasets/original/DRONE_001.wav"
    pcm, rate = sf.read(path, dtype="float32")
    adapter = ExtendedYamnetAdapter(EXTENDED_DIRECTORY, precision)
    mel, padding = adapter.preprocess(pcm, rate)
    expected, expected_padding = patches(pcm, rate)
    np.testing.assert_array_equal(mel, expected)
    assert padding == expected_padding
    scores = adapter.infer(mel)
    assert scores.shape == (522,)
    assert np.isfinite(scores).all() and np.min(scores) >= 0 and np.max(scores) <= 1
    np.testing.assert_array_equal(scores, adapter.infer(mel))
    assert list(adapter.output["shape"]) == [1, 522]
    if precision == "int8":
        assert all(t["dtype"] not in (np.float16, np.float32) for t in adapter.interpreter.get_tensor_details())


def test_loader_rejects_tampered_map(tmp_path, bundle):
    import shutil
    shutil.copy2(EXTENDED_DIRECTORY / "model_metadata.json", tmp_path)
    shutil.copy2(EXTENDED_DIRECTORY / bundle["exports"]["fp32"]["filename"], tmp_path)
    text = (EXTENDED_DIRECTORY / "yamnet_extended_class_map.csv").read_text()
    (tmp_path / "yamnet_extended_class_map.csv").write_text(text.replace("Drone", "Other"))
    with pytest.raises(ValueError, match="checksum"):
        ExtendedYamnetAdapter(tmp_path)


def test_manifest_has_no_recording_or_checksum_overlap_and_tracks_exclusions(bundle):
    path = ROOT / "research/yamnet_extended/datasets/datasets_manifest.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    validate_manifest(rows)
    for row in rows:
        assert row["checksum"] == sha256(path.parent / "original" / row["original_filename"])
    assert len(rows) < 90
    exclusions = json.loads((path.parent / "exclusions.json").read_text())
    assert any(e.get("duplicate_of") == "BACKGROUND_010.wav" for e in exclusions)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_manifest(rows + [dict(rows[0], split="test")])
    assert split_assignments() == split_assignments()
    assert all(r["split"] == split_assignments()[r["original_filename"]] for r in rows)


def test_old_category_equivalence_and_recorded_regressions(bundle):
    result_path = REPORTS / "original_results.json"
    if not result_path.exists():
        pytest.skip("Original category evaluation is still running")
    report = json.loads(result_path.read_text())
    assert report["annotated_classes"] == 103
    assert report["windows"] == 6768
    assert report["models"]["fp32"]["original_outputs_max_abs_error"] < 1e-4
    assert abs(report["models"]["fp32"]["micro"]["f1"]-report["models"]["original_fp32"]["micro"]["f1"]) < 1e-6
    assert (REPORTS / "regressions.json").is_file()


def test_repeated_training_and_independent_original_test_integrity(bundle):
    repeated = REPORTS / "reproduction/results.json"
    if not repeated.exists():
        pytest.skip("Run verify_reproduction.py first")
    report = json.loads(repeated.read_text())
    assert report["kernel_and_bias_bitwise_equal"] and report["configuration_equal"]
    control = json.loads((REPORTS / "control_integrity.json").read_text())
    assert control["unchanged"] and control["before"] == control["after"]
    with (ROOT / "research/yamnet_extended/datasets/datasets_manifest.csv").open(encoding="utf-8", newline="") as handle:
        train = {r["checksum"] for r in csv.DictReader(handle) if r["split"] == "train"}
    dataset = json.loads((ROOT / "reports/live-thresholds/dataset.json").read_text())
    assert not train & {r["sha256"] for r in dataset["test"]}
    frozen = json.loads((REPORTS / "frozen.json").read_text())
    assert frozen["metadata_sha256"] == sha256(EXTENDED_DIRECTORY / "model_metadata.json")


def test_offline_comparison_covers_all_models_without_inventing_drone_negatives(bundle):
    path = REPORTS / "offline_comparison/results.json"
    if not path.exists():
        pytest.skip("Run compare_offline.py first")
    report = json.loads(path.read_text())
    assert len(report["models"]) == 5 and report["files"] == 4
    for name in ("YAMNet Extended FP32", "YAMNet Extended INT8"):
        classes = report["models"][name]["native_classes"]["per_class"]
        assert len(classes) == 522 and classes[-1]["known_samples"] == 0


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_gui_extended_allows_file_analysis_and_preserves_threshold(app, monkeypatch, bundle, precision):
    import time
    from src.ui.main_window import MainWindow
    window = MainWindow(Settings(playback=False), auto_load=False)
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        assert window.model_choice.count() == len(MODEL_OPTIONS)
        window.model_choice.setCurrentIndex(window.model_choice.findData("extended_" + precision))
        window.load_models()
        deadline = time.monotonic() + 25
        while window.tasks and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert not errors and not window.tasks
        assert len(window.adapters[0].labels) == window.class_table.rowCount() == 522
        assert not window.adapters[0].metadata['offline_only']
        assert window.start_button.isEnabled()
        window.source_combo.setCurrentIndex(2)
        assert window.start_button.isEnabled()
        assert window.ready_for_research()
        from src.live_thresholds import LiveThresholdPolicy
        from src.audio import AudioWindow
        decision = LiveThresholdPolicy(Settings(yamnet_live_threshold=.085)).decide(window.adapters[0],
            AudioWindow(np.zeros(15600, dtype=np.float32), 16000, 0, .975))
        assert not decision.profile_active
        assert decision.thresholds[521] == np.float32(bundle["exports"][precision]["drone_threshold"])
        np.testing.assert_array_equal(decision.thresholds[:521], np.full(521, .3, dtype=np.float32))
        window.file_path = str(ROOT / "research/yamnet_extended/datasets/original/DRONE_028.wav")
        window.start()
        assert window.engine is not None
        deadline = time.monotonic() + 20
        while not window.traces[0] and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert not errors and window.traces[0]
        assert window.panels[0].prediction.scores.shape == (522,)
        window.pause()
        assert window.pause_button.text() == "Play"
        window.pause()
        assert window.pause_button.text() == "Pause"
        window.stop()
        while window.tasks and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert window.engine is None and window.start_button.isEnabled()
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("precision", ["fp32", "int8"])
@pytest.mark.parametrize("mode", [0, 1])
def test_extended_microphone_and_loopback_process_pcm(app, monkeypatch, bundle, precision, mode):
    import time
    import soundfile as sf
    from src.audio import CaptureSource
    from src.ui import main_window

    # Exercise the real capture callback and model worker without opening hardware.
    monkeypatch.setattr(main_window, "input_devices", lambda loopback=False: [(0, "Test device", 16000, 1, True)])
    monkeypatch.setattr(CaptureSource, "start", lambda self: None)
    window = main_window.MainWindow(Settings(sample_rate=16000), auto_load=False)
    errors = []
    monkeypatch.setattr(window, "show_error", errors.append)
    try:
        adapter = ExtendedYamnetAdapter(EXTENDED_DIRECTORY, precision)
        window.models_loaded([adapter])
        window.set_busy(False)
        window.source_combo.setCurrentIndex(mode)
        assert window.start_button.isEnabled()
        window.start_button.click()
        assert isinstance(window.source, CaptureSource)
        assert window.source.loopback == (mode == 1)
        pcm, rate = sf.read(ROOT / "research/yamnet_extended/datasets/processed/DRONE_028.wav", dtype="float32")
        assert rate == 16000
        window.source._deliver(pcm[:15600, None])
        deadline = time.monotonic() + 10
        while not window.traces[0] and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert not errors and window.traces[0]
        prediction = window.panels[0].prediction
        assert prediction is not None and prediction.scores.shape == (522,)
        assert np.isfinite(prediction.scores).all()
        window.stop()
        while window.tasks and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert window.engine is None
    finally:
        window.close()
        app.processEvents()
