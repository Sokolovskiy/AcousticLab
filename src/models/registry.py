"""Pinned model identities and fail-closed desktop loading policy."""
import json
from pathlib import Path

from src.config import ROOT
from src.models.manager import sha256

REGISTRY_PATH = ROOT / "models/registry.json"
LOADABLE = {"BASELINE", "ACCEPTED"}


def entries():
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    rows = data["models"]
    if len({r["model_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate model IDs in registry")
    return rows


def default_model_id():
    key = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["default_model_id"]
    row = next((r for r in entries() if r["model_id"] == key), None)
    if row is None or row["status"] not in LOADABLE:
        raise ValueError("Registry default must be BASELINE or ACCEPTED")
    return key


def verify_registered(path, model_id=None, *, manual_selection=False):
    """Verify before runtime initialization; cache copies retain the pinned identity."""
    path = Path(path).resolve()
    rows = entries()
    candidates = [r for r in rows if r["model_id"] == model_id] if model_id else [
        r for r in rows if (ROOT / r["model_path"]).resolve() == path]
    if len(candidates) != 1:
        raise ValueError(f"Model is not uniquely registered: {path}")
    entry = candidates[0]
    manual_experiment = (manual_selection and entry["status"] == "EXPERIMENTAL"
                         and entry.get("desktop_manual_selection") is True)
    if entry["status"] not in LOADABLE and not manual_experiment:
        raise ValueError(f"Model loading blocked: {entry['model_id']} [{entry['status']}]")
    actual = sha256(path)
    if actual != entry["sha256"]:
        raise ValueError(f"Registry SHA256 mismatch: {path}")
    # A rejected artifact must never be admitted under a second identity.
    if any(r["sha256"] == actual and r["status"] == "REJECTED" for r in rows):
        raise ValueError(f"Rejected model fingerprint: {path}")
    return dict(entry, model_path=str(path), sha256=actual)
