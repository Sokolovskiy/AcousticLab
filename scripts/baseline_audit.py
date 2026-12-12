"""Inventory or verify preserved baseline files without changing their contents."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/baseline/file-sha256.csv"
SKIP = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
        "tmp", "output", "deps", "managed_components", "build", "CMakeFiles"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def purpose(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".tflite", ".h5", ".pt", ".pth", ".onnx"}:
        return "model/checkpoint; exact bytes required for historical reproduction"
    if suffix in {".bin", ".elf", ".map"}:
        return "firmware/device evidence; rebuild requires original toolchain and inputs"
    if suffix in {".npy", ".npz"}:
        return "generated tensors/scores/features; regeneration requires original inputs"
    if suffix in {".wav", ".mp3", ".flac", ".ogg", ".webm", ".m4a", ".mp4", ".parquet", ".zip", ".z01"}:
        return "source audio/dataset; availability and redistribution rights require review"
    return "source/documentation/metadata or historical research evidence"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inventory", "verify"])
    parser.add_argument("--initial-inventory", type=Path)
    args = parser.parse_args()
    if args.mode == "inventory":
        if not args.initial_inventory:
            parser.error("inventory requires the original pre-task file list")
        files = json.loads(args.initial_inventory.read_text(encoding="utf-8"))
        rows = []
        for name, size in sorted(files):
            path = Path(name)
            if any(p in SKIP or p.startswith("deps-") for p in path.parts):
                continue
            if name in {".gitignore", "README.md", "research/drone_only_v3/.gitignore"}:
                continue  # Intentionally updated by the infrastructure task.
            if path.suffix in {".pyc", ".log", ".tmp", ".temp"}:
                continue
            rows.append({"path": name, "bytes": size, "sha256": digest(ROOT / path)})
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"])
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({"files": len(rows), "bytes": sum(r["bytes"] for r in rows)}))
        return 0
    failures = []
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = ROOT / row["path"]
        if not path.is_file() or path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
            failures.append(row["path"])
    print(json.dumps({"checked": len(rows), "failures": failures}, ensure_ascii=False))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
