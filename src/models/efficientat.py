from __future__ import annotations

import numpy as np
from src.config import ROOT
from src.dsp import resample
from src.models.base import Adapter, load_labels
from src.models.manager import verify_asset


class EfficientATAdapter(Adapter):
    name = "EfficientAT MN04"

    def __init__(self, cache, threads=2):
        import torch
        from vendor.efficientat.models.mn.model import get_model
        from vendor.efficientat.models.preprocess import AugmentMelSTFT

        self.torch = torch
        torch.set_num_threads(threads)
        path = verify_asset(cache, "mn04_as_mAP_432.pt")
        self.labels = load_labels(ROOT / "vendor/efficientat/metadata/class_labels_indices.csv", 527)
        self.model = get_model(width_mult=0.4, pretrained_name=None).cpu().eval()
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).cpu().eval()
        self.metadata = {
            "checkpoint": "mn04_as / mn04_as_mAP_432.pt (release v0.0.1)",
            "precision": "FP32 CPU", "bytes": path.stat().st_size,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "input": "[1, 1, 128, T] float32", "output": "[1, 527] logits → sigmoid",
            "sample_rate": 32000,
        }

    def preprocess(self, samples, rate):
        x = resample(samples, rate, 32000)
        padding = max(0, 1025 - len(x))
        if padding:
            x = np.pad(x, (0, padding))
        with self.torch.inference_mode():
            features = self.mel(self.torch.from_numpy(x[None])).unsqueeze(1)
        return features, padding / 32000

    def infer(self, features):
        with self.torch.inference_mode():
            logits, _ = self.model(features)
            return self.torch.sigmoid(logits.float())[0].cpu().numpy()

    def mel_image(self, features):
        return features[0, 0].cpu().numpy().copy()
