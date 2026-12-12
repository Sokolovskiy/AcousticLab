"""Shared model selection for existing desktop research components."""
from src.config import ROOT

EXTENDED_DIRECTORY = ROOT / "research/yamnet_extended/models"
MODEL_OPTIONS = (
    ("extended_fp32", "YAMNet Extended V1/V2 FP32 [BASELINE]"),
    ("extended_int8", "YAMNet Extended V1/V2 INT8 [BASELINE]"),
    ("improved", "YAMNet INT8 Improved"),
    ("fp32", "YAMNet FP32 Original"),
    ("efficientat", "EfficientAT MN04 FP32"),
)


def load_model(key, settings):
    from pathlib import Path
    from src.models.registry import entries, verify_registered
    entry = next((r for r in entries() if r["model_id"] == key), None)
    if entry is None:
        raise ValueError(f"Unknown registered model: {key}")
    path = ROOT / entry["model_path"]
    if key in ("fp32", "efficientat", "improved"):
        path = Path(settings.cache_dir) / Path(entry["model_path"]).relative_to("models")
    identity = verify_registered(path, key)
    adapter = _load_model(key, settings)
    if len(adapter.labels) != identity["number_of_classes"]:
        raise ValueError(f"Registry class count mismatch: {key}")
    adapter.metadata.update(identity)
    return adapter


def _load_model(key, settings):
    if key == "improved":
        from src.models.yamnet_improved import ImprovedYamnetAdapter
        return ImprovedYamnetAdapter(settings.cache_dir, settings.tflite_threads)
    if key == "fp32":
        from src.models.yamnet_fp32 import YamnetFP32Adapter
        return YamnetFP32Adapter(settings.cache_dir)
    if key == "efficientat":
        from src.models.efficientat import EfficientATAdapter
        return EfficientATAdapter(settings.cache_dir, settings.torch_threads)
    if key in ("extended_fp32", "extended_int8"):
        from src.models.yamnet_extended import ExtendedYamnetAdapter
        return ExtendedYamnetAdapter(EXTENDED_DIRECTORY, key.split("_")[1], settings.tflite_threads)
    raise ValueError(f"Unknown model: {key}")
