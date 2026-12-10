"""Milestone 1: how many objects of each class, and how big are they?

We read the ORIGINAL VisDrone annotations (pixel units), keep the same boxes we
train on (no ignored regions, no "others"), and bucket them with the COCO size
definition used by AP_small / AP_medium / AP_large:
    small  : area <  32*32   px^2
    medium : 32*32 <= area < 96*96
    large  : area >= 96*96

Outputs:
    results/box_size_hist_<split>.png   histogram of sqrt(area)
    results/dataset_stats_<split>.json  class counts + size buckets
Usage:
    python src/dataset_stats.py --split val
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to file, no window needed (works on Kaggle too)
import matplotlib.pyplot as plt
import numpy as np

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor"]


def load_boxes(ann_dir: Path):
    """Return (class_ids, areas) for every evaluated box in the split."""
    classes, areas = [], []
    for f in ann_dir.glob("*.txt"):
        for row in f.read_text().strip().splitlines():
            x, y, w, h, score, cat = map(int, row.strip().rstrip(",").split(",")[:6])
            if score == 0 or cat in (0, 11) or w <= 0 or h <= 0:
                continue
            classes.append(cat - 1)
            areas.append(w * h)
    return np.array(classes), np.array(areas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="datasets/VisDrone")
    p.add_argument("--split", default="val")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    classes, areas = load_boxes(Path(args.root) / "annotations" / args.split)
    n = len(areas)
    small = int((areas < 32**2).sum())
    medium = int(((areas >= 32**2) & (areas < 96**2)).sum())
    large = int((areas >= 96**2).sum())
    side = np.sqrt(areas)  # "equivalent square side" in pixels

    counts = Counter(classes.tolist())
    stats = {
        "split": args.split,
        "num_images": len(list((Path(args.root) / "annotations" / args.split).glob("*.txt"))),
        "num_boxes": n,
        "class_counts": {NAMES[c]: counts.get(c, 0) for c in range(len(NAMES))},
        "size_buckets": {"small": small, "medium": medium, "large": large},
        "size_fraction": {"small": small / n, "medium": medium / n, "large": large / n},
        "median_box_side_px": float(np.median(side)),
    }
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / f"dataset_stats_{args.split}.json").write_text(json.dumps(stats, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(side, bins=np.arange(0, 200, 4), color="#4C72B0")
    for t, lbl in [(32, "small | medium (32 px)"), (96, "medium | large (96 px)")]:
        ax.axvline(t, color="crimson", ls="--", lw=1)
        ax.text(t + 2, ax.get_ylim()[1] * 0.9, lbl, color="crimson", fontsize=9)
    ax.set_xlabel("box size  sqrt(w*h)  [pixels, original image]")
    ax.set_ylabel("number of boxes")
    ax.set_title(f"VisDrone {args.split}: {n} boxes, {100 * small / n:.1f}% small (COCO def.)")
    fig.tight_layout()
    fig.savefig(out / f"box_size_hist_{args.split}.png", dpi=150)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
