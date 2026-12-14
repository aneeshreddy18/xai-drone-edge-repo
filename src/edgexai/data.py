"""VisDrone-DET download, YOLO conversion and subset building.

The VisDrone2019-DET zips are mirrored on the Ultralytics assets release, which is what
Ultralytics' own VisDrone.yaml uses. Annotation format per line:

    bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion

score == 0 marks an "ignored region" and category 0/11 ("ignored" / "others") are not
part of the 10 benchmark classes, so those rows are dropped.

Usage
-----
    python -m edgexai.data --root data --train-n 2000          # train subset + full val
    python -m edgexai.data --root data --smoke                 # tiny split built from the val zip only
"""

from __future__ import annotations

import argparse
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2

BASE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
ZIPS = {
    "train": "VisDrone2019-DET-train.zip",
    "val": "VisDrone2019-DET-val.zip",
    "test-dev": "VisDrone2019-DET-test-dev.zip",
}
NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]  # fmt: skip


def download(name: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / ZIPS[name]
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    url = BASE + ZIPS[name]
    print(f"downloading {url}")
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed https URL)
    tmp.rename(dest)
    return dest


def extract(zip_path: Path, cache: Path) -> Path:
    out = cache / zip_path.stem
    if out.exists() and (out / "images").exists():
        return out
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(cache)
    return out


def convert_annotation(txt: Path, img_w: int, img_h: int) -> list[str]:
    lines = []
    for row in txt.read_text().strip().splitlines():
        v = row.split(",")
        if len(v) < 6 or v[4] == "0":  # ignored region
            continue
        x, y, w, h, cat = float(v[0]), float(v[1]), float(v[2]), float(v[3]), int(v[5])
        if not 1 <= cat <= 10 or w <= 1 or h <= 1:
            continue
        cx, cy = (x + w / 2) / img_w, (y + h / 2) / img_h
        lines.append(f"{cat - 1} {cx:.6f} {cy:.6f} {w / img_w:.6f} {h / img_h:.6f}")
    return lines


def build_split(src_dir: Path, out_root: Path, split: str, names: list[str], max_side: int) -> int:
    img_out = out_root / "images" / split
    lbl_out = out_root / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    n = 0
    for stem in names:
        img = cv2.imread(str(src_dir / "images" / f"{stem}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        lines = convert_annotation(src_dir / "annotations" / f"{stem}.txt", w, h)
        if max_side and max(h, w) > max_side:  # labels are normalised, so resizing is label-safe
            s = max_side / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(img_out / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (lbl_out / f"{stem}.txt").write_text("\n".join(lines))
        n += 1
    return n


def write_yaml(root: Path) -> Path:
    y = root / "visdrone.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    y.write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    return y


def pick(src_dir: Path, n: int, seed: int, exclude: set[str] | None = None) -> list[str]:
    stems = sorted(p.stem for p in (src_dir / "images").glob("*.jpg"))
    stems = [s for s in stems if not exclude or s not in exclude]
    random.Random(seed).shuffle(stems)
    return stems if n <= 0 else stems[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/visdrone", help="output dataset root")
    ap.add_argument("--cache", default="data/_downloads", help="where zips/extracted raw data live")
    ap.add_argument("--train-n", type=int, default=2000, help="train images to sample (0 = all 6471)")
    ap.add_argument("--val-n", type=int, default=0, help="val images to sample (0 = all 548)")
    ap.add_argument("--max-side", type=int, default=960, help="pre-shrink long side to speed up loading (0 = keep)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="build both splits from the val zip only (tiny, for CI/smoke tests)")
    a = ap.parse_args()

    root, cache = Path(a.root), Path(a.cache)
    if root.exists():
        shutil.rmtree(root)

    if a.smoke:
        val_dir = extract(download("val", cache), cache)
        stems = pick(val_dir, a.train_n + max(a.val_n, 1), a.seed)
        tr, va = stems[: a.train_n], stems[a.train_n :]
        n_tr = build_split(val_dir, root, "train", tr, a.max_side)
        n_va = build_split(val_dir, root, "val", va, a.max_side)
    else:
        train_dir = extract(download("train", cache), cache)
        val_dir = extract(download("val", cache), cache)
        n_tr = build_split(train_dir, root, "train", pick(train_dir, a.train_n, a.seed), a.max_side)
        n_va = build_split(val_dir, root, "val", pick(val_dir, a.val_n, a.seed), a.max_side)

    y = write_yaml(root)
    print(f"train={n_tr} val={n_va} -> {y}")


if __name__ == "__main__":
    main()
