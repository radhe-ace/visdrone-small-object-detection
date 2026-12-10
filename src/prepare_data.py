"""Download VisDrone2019-DET and convert its annotations to YOLO format.

Why our own script instead of Ultralytics' built-in VisDrone.yaml downloader?
  1. It only skips rows with score == 0. In VisDrone all "ignored region" (cat 0)
     and "others" (cat 11) rows have score 0, so it works, but only by luck:
     a category-11 row with score 1 would become class 10, which does not exist.
     We skip categories 0 and 11 explicitly, so the rule is written down.
  2. It deletes the original annotation files, which we need later to evaluate
     with "ignored regions" (see src/evaluate.py).
  3. It always downloads all splits (~2 GB). Here we can pick, e.g. only "val"
     for quick tests on a laptop.

VisDrone annotation format (one object per line, comma separated):
  bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
  - score    : 1 = use this box in evaluation, 0 = ignore it
  - category : 0 = ignored region, 1..10 = real classes, 11 = others

YOLO label format (one object per line, space separated, all normalised 0..1):
  class_id x_center y_center width height

Usage:
  python src/prepare_data.py --splits val            # laptop smoke test
  python src/prepare_data.py --splits train val      # full training data
"""

import argparse
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{split}.zip"
SPLIT_NAMES = {"train": "train", "val": "val", "test": "test-dev"}  # our name -> VisDrone zip name

IGNORED_REGION = 0  # VisDrone category ids that are NOT real classes
OTHERS = 11


def convert_line(row, img_w, img_h):
    """Turn one VisDrone row into a YOLO label line, or None if we skip it."""
    x, y, w, h, score, cat = map(int, row[:6])
    if score == 0 or cat in (IGNORED_REGION, OTHERS):
        return None  # ignored region / "others": not a training target
    if w <= 0 or h <= 0:
        return None  # a few annotations are degenerate
    cls = cat - 1  # VisDrone 1..10  ->  YOLO 0..9
    xc, yc = (x + w / 2) / img_w, (y + h / 2) / img_h
    return f"{cls} {xc:.6f} {yc:.6f} {w / img_w:.6f} {h / img_h:.6f}"


def prepare_split(root: Path, split: str):
    zip_name = f"VisDrone2019-DET-{SPLIT_NAMES[split]}"
    zip_path = root / f"{zip_name}.zip"
    if not (root / zip_name).exists():
        if not zip_path.exists():
            print(f"Downloading {zip_name}.zip ...")
            urlretrieve(URL.format(split=SPLIT_NAMES[split]), zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(root)
        zip_path.unlink()  # free disk space

    src = root / zip_name
    img_dir, lbl_dir, ann_dir = (root / d / split for d in ("images", "labels", "annotations"))
    for d in (img_dir, lbl_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    kept = skipped = 0
    for ann in sorted((src / "annotations").glob("*.txt")):
        img = src / "images" / ann.with_suffix(".jpg").name
        img_w, img_h = Image.open(img).size
        lines = []
        for row in ann.read_text().strip().splitlines():
            row = row.strip().rstrip(",").split(",")  # some lines end with a trailing comma
            out = convert_line(row, img_w, img_h)
            if out is None:
                skipped += 1
            else:
                lines.append(out)
                kept += 1
        (lbl_dir / ann.name).write_text("\n".join(lines) + ("\n" if lines else ""))
        shutil.move(str(img), img_dir / img.name)
        shutil.move(str(ann), ann_dir / ann.name)  # keep originals for evaluation
    shutil.rmtree(src)
    print(f"[{split}] boxes kept: {kept}, skipped (ignored/others/degenerate): {skipped}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="datasets/VisDrone")
    p.add_argument("--splits", nargs="+", default=["train", "val"], choices=list(SPLIT_NAMES))
    args = p.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        if (root / "images" / split).exists() and any((root / "images" / split).iterdir()):
            print(f"[{split}] already prepared, skipping")
            continue
        prepare_split(root, split)


if __name__ == "__main__":
    main()
