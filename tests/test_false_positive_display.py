"""Keep uncalibrated scores visible and identify experimental thresholds honestly."""
from types import SimpleNamespace
import json
import numpy as np
import pytest

from src.audio import AudioWindow
from src.config import Settings
from src.models.base import Prediction, load_labels
from src.models.catalog import EXTENDED_DIRECTORY
from src.models.yamnet import dequantize


def test_int8_sigmoid_decoding_covers_entire_signed_range():
    detail = dict(quantization=(1 / 256, -128))
    encoded = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
    np.testing.assert_array_equal(dequantize(encoded, detail), np.arange(256) / 256)


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_extended_panel_preserves_scores_and_identifies_threshold_provenance(app, precision):
    from src.ui.widgets import ModelPanel
    metadata = json.loads((EXTENDED_DIRECTORY / "model_metadata.json").read_text())
    entry = metadata["exports"][precision]
    adapter = SimpleNamespace(name=f"YAMNet Extended {precision.upper()}",
        labels=load_labels(EXTENDED_DIRECTORY / "yamnet_extended_class_map.csv"),
        metadata=dict(entry, precision=precision, input="[1,96,64]", output="[1,522]"))
    panel = ModelPanel(adapter.name, "#439eff", Settings())
    try:
        panel.set_adapter(adapter)
        panel.k.setCurrentIndex(2)
        panel.show_below.setChecked(True)
        scores = np.zeros(522, dtype=np.float32)
        scores[0], scores[521] = .8, .6
        original = scores.copy()
        prediction = Prediction(adapter.name, AudioWindow(np.zeros(15600), 16000, 0, .975),
                                scores, 1, 1, 1, np.zeros((2, 2)))
        panel.set_prediction(prediction)
        assert panel.results.rowCount() == 522
        assert panel.results.item(1, 0).text() == "Drone"
        assert float(panel.results.item(1, 1).text()) == .6
        assert panel.results.item(1, 2).text() == "Below threshold"
        assert "Experimental clip validation" in panel.results.item(1, 2).toolTip()
        assert "Experimental default" in panel.results.item(0, 2).toolTip()
        assert "short-window/live quality unvalidated" in panel.threshold_note.text()
        assert "not a calibrated probability" in panel.results.horizontalHeaderItem(1).toolTip()
        np.testing.assert_array_equal(scores, original)
        scores[521] = .9
        prediction.completed = 2
        panel.set_prediction(prediction)
        assert panel.results.item(0, 0).text() == "Drone"
        assert panel.results.item(0, 2).text() == "Above threshold"
        assert "Manual" not in panel.results.item(0, 2).toolTip()
    finally:
        panel.close()
