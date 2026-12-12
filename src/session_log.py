"""Append-only configuration events for reproducible desktop sessions."""
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
import json
import platform
import sys
from pathlib import Path
import uuid

from src.config import ROOT, Settings
from src.models.manager import sha256


class SessionJournal:
    def __init__(self, settings, directory=None):
        self.session_id = str(uuid.uuid4())
        directory = Path(directory or Settings.default_path().parent / "sessions")
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{self.session_id}.jsonl"
        self.path.touch(exist_ok=False)
        versions = {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata["Name"]}
        self.write("application_start", settings=asdict(settings), python=platform.python_version(),
                   platform=platform.platform(), dependencies=versions,
                   code_sha256={p: sha256(ROOT / p) for p in (
                       "src/dsp.py", "src/models/yamnet.py", "src/audio.py", "src/engine.py",
                       "src/live_thresholds.py", "src/models/registry.py", "models/registry.json")})

    def write(self, event, **data):
        row = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                   session_id=self.session_id, event=event, **data)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def models_loaded(self, adapters):
        self.write("models_loaded", models=[dict(a.metadata) for a in adapters],
                   runtime_versions={name: getattr(sys.modules.get(name), '__version__', None)
                                     for name in ('tensorflow', 'torch', 'numpy', 'scipy', 'PySide6', 'soundfile')})

    def configuration(self, settings, adapters, panels, source, capture_id):
        from types import SimpleNamespace
        decisions = []
        for adapter, panel in zip(adapters, panels):
            decision = panel.detection_policy.decide(adapter, SimpleNamespace(
                rate=source["sample_rate"], start=0, end=settings.window_seconds))
            decisions.append(dict(model_id=adapter.metadata.get("model_id"),
                                  mids=[c.mid for c in adapter.labels],
                                  thresholds=decision.thresholds.tolist(),
                                  sources=list(decision.sources), profile_active=decision.profile_active,
                                  note=decision.note))
        self.write("capture_configuration", capture_id=capture_id, settings=asdict(settings),
                   models=[dict(a.metadata) for a in adapters], source=source,
                   window_seconds=settings.window_seconds, hop_seconds=settings.hop_seconds,
                   window_samples=round(settings.window_seconds * source["sample_rate"]),
                   hop_samples=round(settings.hop_seconds * source["sample_rate"]),
                   thresholds=decisions, display=self.display(panels))

    @staticmethod
    def display(panels):
        return [dict(enabled=p.enable.isChecked(), ranking=p.k.currentText(),
                     show_below_threshold=p.show_below.isChecked()) for p in panels]
