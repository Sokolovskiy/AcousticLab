"""Shared model selection for existing desktop research components."""
from src.config import ROOT

EXTENDED_DIRECTORY = ROOT / "research/yamnet_extended/models"
MODEL_OPTIONS = (
    ("improved", "YAMNet INT8 Improved"),
    ("fp32", "YAMNet FP32 Original"),
    ("efficientat", "EfficientAT MN04 FP32"),
    ("extended_fp32", "YAMNet Extended FP32 (experimental)"),
    ("extended_int8", "YAMNet Extended INT8 (experimental)"),
)


def load_model(key, settings):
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
