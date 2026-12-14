"""Download the four ONNX models from the GitHub Release into models/.

Standard library only, so it works before anything else is installed:
    python scripts/download_models.py
"""
import sys
import urllib.request
from pathlib import Path

REPO = "aneeshreddy18/xai-drone-edge-repo"
TAG = "v1.0"
FILES = ["fp32.onnx", "fp32.explain.onnx", "int8.onnx", "int8.explain.onnx"]

dest = Path(__file__).resolve().parents[1] / "models"
dest.mkdir(exist_ok=True)

for name in FILES:
    target = dest / name
    if target.exists() and target.stat().st_size > 0:
        print(f"have  {target}")
        continue
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
    print(f"fetch {url}")
    try:
        urllib.request.urlretrieve(url, target)
    except Exception as exc:
        target.unlink(missing_ok=True)
        sys.exit(f"failed to download {name}: {exc}\nCheck that the release {TAG} exists and is public.")
    print(f"  -> {target} ({target.stat().st_size / 1e6:.1f} MB)")
print("done")
