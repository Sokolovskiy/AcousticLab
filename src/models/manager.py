from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

HF_REV = "43178fa4e1adb03a3a108bf5453061e89f8de89c"
ASSETS = {
    "yamnet-reference.h5": "https://storage.googleapis.com/audioset/yamnet.h5",
    "yamnet.tflite": f"https://huggingface.co/chayuto/yamnet-mel-int8-tflm/resolve/{HF_REV}/yamnet.tflite",
    "yamnet_class_map.csv": f"https://huggingface.co/chayuto/yamnet-mel-int8-tflm/resolve/{HF_REV}/yamnet_class_map.csv",
    "mn04_as_mAP_432.pt": "https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn04_as_mAP_432.pt",
    "metro_station-paris.wav": "https://raw.githubusercontent.com/fschmid56/EfficientAT/a425fdce92572e602a1d5634799bd9f1f2efa806/resources/metro_station-paris.wav",
    "speech_whistling2.wav": "https://storage.googleapis.com/audioset/speech_whistling2.wav",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_models(cache, progress=lambda name, percent: None, include_legacy=False, include_reference=True):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    lock_path = Path(__file__).resolve().parents[2] / "assets.lock.json"
    expected = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    manifest = {}
    for name, url in ASSETS.items():
        if name == "yamnet.tflite" and not include_legacy:
            continue
        if name == "yamnet-reference.h5" and not include_reference:
            continue
        dest = cache / name
        if not dest.exists() or (name in expected and sha256(dest) != expected[name]["sha256"]):
            temp = dest.with_suffix(dest.suffix + ".part")
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "AcousticModelLab/1.0"})
                with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as f:
                    total = int(response.headers.get("Content-Length", 0))
                    size = 0
                    while block := response.read(256 * 1024):
                        f.write(block)
                        size += len(block)
                        progress(name, min(100, round(size / total * 100)) if total else -1)
                if name in expected and sha256(temp) != expected[name]["sha256"]:
                    raise ValueError(f"SHA256 mismatch: {name}")
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
        manifest[name] = {"url": url, "bytes": dest.stat().st_size, "sha256": sha256(dest)}
        progress(name, 100)
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_asset(cache, name):
    path = Path(cache) / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}. Open Model Manager → Download / verify.")
    lock = Path(__file__).resolve().parents[2] / "assets.lock.json"
    if lock.exists():
        expected = json.loads(lock.read_text())
        if name in expected and sha256(path) != expected[name]["sha256"]:
            raise ValueError(f"Corrupt model: {name}. Download / verify again.")
    return path
