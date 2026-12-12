"""Download pinned source artifacts and prepare the user-approved verified INT8 variant."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.models.manager import download_models



if __name__ == "__main__":
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models"
    download_models(cache, lambda name, p: print(f"{name} {p}%", flush=True))
    print("Original Google FP32 weights ready; no INT8 conversion required.")
