"""Milestone 6: pictures for the README.

  # 1) side-by-side: full-image vs SAHI on the 4 most crowded val images.
  #    Yellow circles = small objects SAHI found but full-image inference missed.
  python src/visualize.py compare --full y8s_1024_full --sahi y8s_1024_sahi640

  # 2) training curves (val mAP50-95 per epoch) of several runs on one plot
  python src/visualize.py curves --runs y8s_640 y8s_1024

  # 3) demo GIF from a folder of video frames (e.g. one VisDrone-VID sequence) or a video file
  python src/visualize.py gif --model runs/y8s_1024/weights/best.pt --source path/to/sequence --slice 640

--full / --sahi are setup tags: predictions are read from runs/eval/<tag>/predictions.json.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor"]
# one BGR colour per class (OpenCV uses BGR)
COLORS = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (72, 249, 10), (146, 204, 23),
          (61, 219, 134), (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255)]


def iou(a, b):
    """IoU of two boxes in [x, y, w, h]."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def found(gt_box, preds):
    """Is this GT box detected (same class, IoU >= 0.5) by any prediction?"""
    return any(p["category_id"] == gt_box["category_id"] and iou(p["bbox"], gt_box["bbox"]) >= 0.5
               for p in preds)


def draw(img, preds, title):
    img = img.copy()
    for p in preds:
        x, y, w, h = map(int, p["bbox"])
        cv2.rectangle(img, (x, y), (x + w, y + h), COLORS[p["category_id"] - 1], 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(img, title, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    return img


def compare(args):
    gt = json.loads(Path(f"runs/eval/{args.full}/gt.json").read_text())
    full = json.loads(Path(f"runs/eval/{args.full}/predictions.json").read_text())
    sahi = json.loads(Path(f"runs/eval/{args.sahi}/predictions.json").read_text())
    gt_by, full_by, sahi_by = _group(gt["annotations"]), _group(full), _group(sahi)
    full_by = {k: [p for p in v if p["score"] >= args.score] for k, v in full_by.items()}
    sahi_by = {k: [p for p in v if p["score"] >= args.score] for k, v in sahi_by.items()}

    # most crowded images = most real (non-crowd) GT boxes
    count = {im["id"]: sum(1 for a in gt_by.get(im["id"], []) if not a["iscrowd"]) for im in gt["images"]}
    chosen = sorted(gt["images"], key=lambda im: -count[im["id"]])[: args.n]

    out = Path("results/compare")
    out.mkdir(parents=True, exist_ok=True)
    img_root = Path(args.root) / "images" / args.split
    for im in chosen:
        img = cv2.imread(str(img_root / im["file_name"]))
        f, s = full_by.get(im["id"], []), sahi_by.get(im["id"], [])
        left = draw(img, f, f"full image ({len(f)} boxes)")
        right = draw(img, s, f"SAHI ({len(s)} boxes)")
        missed = [a for a in gt_by.get(im["id"], [])
                  if not a["iscrowd"] and a["area"] < 32 ** 2 and found(a, s) and not found(a, f)]
        for a in missed:  # circle on the full-image panel what it missed
            x, y, w, h = a["bbox"]
            cv2.circle(left, (int(x + w / 2), int(y + h / 2)), int(max(w, h)) + 8, (0, 255, 255), 3)
        panel = np.hstack([left, right])
        scale = 1800 / panel.shape[1]
        panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        path = out / f"{Path(im['file_name']).stem}.jpg"
        cv2.imwrite(str(path), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{path}: {len(missed)} small objects found only by SAHI (circled)")


def _group(items):
    d = defaultdict(list)
    for x in items:
        d[x["image_id"]].append(x)
    return d


def curves(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for run in args.runs:
        df = pd.read_csv(f"results/{run}/results.csv")
        df.columns = [c.strip() for c in df.columns]
        ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], label=run)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mAP50-95 (Ultralytics)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/training_curves.png", dpi=150)
    print("saved results/training_curves.png")


def gif(args):
    from PIL import Image
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    src = Path(args.source)
    if src.is_dir():
        frames = [cv2.imread(str(p)) for p in sorted(src.glob("*.jpg"))]
        src_fps = args.src_fps
    else:
        cap = cv2.VideoCapture(str(src))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or args.src_fps
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    step = max(1, round(src_fps / args.fps))            # keep every k-th frame
    frames = frames[::step][: int(args.seconds * args.fps)]
    if not frames:
        raise SystemExit(f"no frames found in {src}")

    model = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=args.model,
                                               confidence_threshold=args.score, device=args.device,
                                               image_size=args.slice)
    out_frames = []
    for i, fr in enumerate(frames):
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        r = get_sliced_prediction(rgb, model, slice_height=args.slice, slice_width=args.slice,
                                  overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0,
                                  postprocess_type="NMS", postprocess_match_metric="IOU",
                                  force_postprocess_type=True)
        preds = [{"bbox": op.bbox.to_xywh(), "category_id": op.category.id + 1}
                 for op in r.object_prediction_list]
        vis = draw(fr, preds, f"YOLOv8 + SAHI: {len(preds)} objects")
        vis = cv2.resize(vis, (args.width, int(vis.shape[0] * args.width / vis.shape[1])),
                         interpolation=cv2.INTER_AREA)
        out_frames.append(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
        print(f"frame {i + 1}/{len(frames)}", end="\r")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # quantize to a 128-colour palette to keep the GIF small
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in out_frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / args.fps), loop=0,
                optimize=True)
    mb = out.stat().st_size / 1e6
    print(f"\nsaved {out}: {len(pal)} frames, {mb:.1f} MB" + ("  (over 10 MB: lower --width or --fps)" if mb > 10 else ""))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare")
    c.add_argument("--full", required=True)
    c.add_argument("--sahi", required=True)
    c.add_argument("--n", type=int, default=4)
    c.add_argument("--score", type=float, default=0.3, help="only draw boxes above this confidence")
    c.add_argument("--root", default="datasets/VisDrone")
    c.add_argument("--split", default="val")

    k = sub.add_parser("curves")
    k.add_argument("--runs", nargs="+", required=True)

    g = sub.add_parser("gif")
    g.add_argument("--model", required=True)
    g.add_argument("--source", required=True, help="folder of .jpg frames or a video file")
    g.add_argument("--slice", type=int, default=640)
    g.add_argument("--score", type=float, default=0.3)
    g.add_argument("--seconds", type=float, default=12)
    g.add_argument("--fps", type=float, default=8)
    g.add_argument("--src-fps", type=float, default=30, help="frame rate of a frame folder")
    g.add_argument("--width", type=int, default=720)
    g.add_argument("--device", default=None)
    g.add_argument("--out", default="assets/demo.gif")

    args = p.parse_args()
    {"compare": compare, "curves": curves, "gif": gif}[args.cmd](args)


if __name__ == "__main__":
    main()
