"""Milestone 4: COCO-style evaluation with AP_small / AP_medium / AP_large.

Two jobs:
  1. build_coco_gt():  turn original VisDrone annotations into a COCO ground-truth JSON.
  2. coco_eval():      score a COCO predictions JSON against it with pycocotools.

Running this file directly does full-image inference (no tiling) with a trained
model, times it, and evaluates it:
  python src/evaluate.py --model runs/y8s_640/weights/best.pt --imgsz 640 --tag y8s_640_full

How we handle VisDrone's special annotations (same rule for EVERY setup):
  * category 1..10            -> normal ground truth (COCO category_id = VisDrone id)
  * category 0 "ignored region" and category 11 "others"
                              -> added as COCO "crowd" boxes (iscrowd=1), one copy per class.
    pycocotools never counts a crowd box as a miss, and a detection that falls on
    it (intersection / detection area >= IoU threshold) is neither a TP nor a FP:
    it is simply ignored. That is exactly what "ignored region" means.
  * maxDets = 500 per image per class (COCO's 100 is too low: some VisDrone images have >100 pedestrians).
    All APs are computed from the precision array at 500, see the note in coco_eval().
"""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor"]
MAX_DETS = [1, 100, 500]


def image_ids(img_dir: Path):
    """Stable mapping: sorted file name -> integer id (shared by GT and predictions)."""
    return {p.stem: i for i, p in enumerate(sorted(img_dir.glob("*.jpg")))}


def build_coco_gt(root="datasets/VisDrone", split="val", out=None):
    root = Path(root)
    img_dir, ann_dir = root / "images" / split, root / "annotations" / split
    ids = image_ids(img_dir)
    images, anns = [], []
    for stem, img_id in ids.items():
        w, h = Image.open(img_dir / f"{stem}.jpg").size
        images.append({"id": img_id, "file_name": f"{stem}.jpg", "width": w, "height": h})
        for row in (ann_dir / f"{stem}.txt").read_text().strip().splitlines():
            x, y, bw, bh, score, cat = map(int, row.strip().rstrip(",").split(",")[:6])
            if bw <= 0 or bh <= 0:
                continue
            box = [x, y, bw, bh]
            if cat in (0, 11) or score == 0:
                # ignore region: one crowd box for every class
                for c in range(1, 11):
                    anns.append({"image_id": img_id, "category_id": c, "bbox": box,
                                 "area": bw * bh, "iscrowd": 1})
            else:
                anns.append({"image_id": img_id, "category_id": cat, "bbox": box,
                             "area": bw * bh, "iscrowd": 0})
    for i, a in enumerate(anns, 1):
        a["id"] = i
    gt = {"images": images, "annotations": anns,
          "categories": [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(gt))
    return gt


def coco_eval(gt_json, pred_json):
    """Return a dict of COCO metrics. pred_json: list of {image_id, category_id, bbox[xywh], score}."""
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints a lot
        gt = COCO(gt_json)
        preds = json.loads(Path(pred_json).read_text())
        if not preds:
            raise ValueError("no predictions to evaluate")
        dt = gt.loadRes(preds)
        E = COCOeval(gt, dt, iouType="bbox")
        E.params.maxDets = MAX_DETS
        E.evaluate()
        E.accumulate()
    # NOTE: we do NOT use E.stats. pycocotools' summarize() computes the headline
    # mAP@[.5:.95] at maxDets=100 even when params.maxDets is changed (it is a
    # default argument), so crowded VisDrone images would be cut off at 100 boxes.
    # Instead we average the precision array ourselves at maxDets=500.
    P = E.eval["precision"]  # shape [IoU thr (10), recall pts (101), class, area, maxDets]
    R = E.eval["recall"]     # shape [IoU thr, class, area, maxDets]
    area = {lbl: i for i, lbl in enumerate(E.params.areaRngLbl)}  # all, small, medium, large
    m = MAX_DETS.index(500)

    def ap(area_lbl="all", iou=None):
        x = P[:, :, :, area[area_lbl], m]
        if iou is not None:
            x = x[np.where(np.isclose(E.params.iouThrs, iou))[0]]
        x = x[x > -1]  # -1 = class has no ground truth in this area range
        return float(x.mean()) if x.size else float("nan")

    def ar(area_lbl="all"):
        x = R[:, :, area[area_lbl], m]
        x = x[x > -1]
        return float(x.mean()) if x.size else float("nan")

    res = {"mAP50_95": ap(), "mAP50": ap(iou=0.5), "mAP75": ap(iou=0.75),
           "AP_small": ap("small"), "AP_medium": ap("medium"), "AP_large": ap("large"),
           "AR_500": ar(), "AR_small": ar("small")}
    print("  ".join(f"{k}={v:.4f}" for k, v in res.items()))
    return res


def predict_full_image(model_path, img_dir, imgsz, conf, device=None):
    """Standard (non-tiled) inference: the whole image is resized to imgsz."""
    from ultralytics import RTDETR, YOLO

    model = (RTDETR if "rtdetr" in str(model_path) else YOLO)(model_path)
    ids = image_ids(img_dir)
    files = sorted(img_dir.glob("*.jpg"))
    model.predict(str(files[0]), imgsz=imgsz, conf=conf, device=device, verbose=False)  # warm-up
    preds, times = [], []
    for f in files:
        t0 = time.perf_counter()
        r = model.predict(str(f), imgsz=imgsz, conf=conf, max_det=1000, device=device, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        xyxy = r.boxes.xyxy.cpu().numpy()
        for (x1, y1, x2, y2), c, s in zip(xyxy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            preds.append({"image_id": ids[f.stem], "category_id": int(c) + 1,
                          "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                          "score": float(s)})
    return preds, 1000 * float(np.mean(times))


def device_name():
    import torch
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "Apple MPS"
    return "CPU"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--tag", required=True, help="name of this setup, e.g. y8s_640_full")
    p.add_argument("--root", default="datasets/VisDrone")
    p.add_argument("--split", default="val")
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None, help="only first N images (smoke test)")
    args = p.parse_args()

    root = Path(args.root)
    img_dir = root / "images" / args.split
    out = Path("results") / "eval" / args.tag   # small metrics.json -> committed
    big = Path("runs") / "eval" / args.tag      # large json files   -> git-ignored
    out.mkdir(parents=True, exist_ok=True)
    big.mkdir(parents=True, exist_ok=True)

    gt = build_coco_gt(root, args.split)
    if args.limit:  # restrict GT to the same images we predict on
        keep = {im["id"] for im in gt["images"][: args.limit]}
        gt["images"] = [im for im in gt["images"] if im["id"] in keep]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
        img_dir = _subset_dir(img_dir, [im["file_name"] for im in gt["images"]])
    (big / "gt.json").write_text(json.dumps(gt))

    preds, ms = predict_full_image(args.model, img_dir, args.imgsz, args.conf, args.device)
    (big / "predictions.json").write_text(json.dumps(preds))
    metrics = coco_eval(str(big / "gt.json"), str(big / "predictions.json"))
    save_metrics(out, metrics, setup=args.tag, model=args.model, imgsz=args.imgsz, sahi=False,
                 slice=None, ms_per_image=ms, num_images=len(gt["images"]), conf=args.conf)


def _subset_dir(img_dir: Path, names):
    """Symlink a few images into a temp folder so --limit works with any predictor."""
    sub = Path("runs") / "subset" / img_dir.name
    sub.mkdir(parents=True, exist_ok=True)
    for old in sub.glob("*.jpg"):
        old.unlink()
    for n in names:
        (sub / n).symlink_to((img_dir / n).resolve())
    return sub


def save_metrics(out: Path, metrics: dict, **info):
    record = {**info, **{k: round(float(v), 4) for k, v in metrics.items()},
              "device": device_name()}
    (out / "metrics.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    main()
