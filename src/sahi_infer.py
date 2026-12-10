"""Milestone 5: sliced (tiled) inference with SAHI, evaluated exactly like full-image inference.

Idea: instead of shrinking a 2000x1500 image down to 640 px (which turns a 15 px
person into ~5 px), cut it into overlapping tiles (e.g. 512x512, 20% overlap),
run the detector on every tile at full detail, shift each tile's boxes back to
full-image coordinates, and merge duplicates where tiles overlap.

  python src/sahi_infer.py --model runs/y8s_640/weights/best.pt --slice 640 --tag y8s_640_sahi640

Options that matter:
  --slice        tile side in pixels (512 or 640)
  --overlap      fraction two neighbouring tiles share (0.2 = 20 %), so an object
                 cut by one tile border is whole in the next tile
  --imgsz        size each tile is resized to before the network (default: = slice,
                 i.e. tiles are processed at their native resolution)
  --merge        how boxes from overlapping tiles are merged:
                   NMS        keep the highest-score box, delete others with IoU > 0.5
                   GREEDYNMM  instead of deleting, MERGE overlapping boxes into one bigger box
                 SAHI itself switches GREEDYNMM -> NMS when conf < 0.1, because merging
                 many low-confidence boxes produces bloated boxes. We evaluate at
                 conf 0.01, so we use NMS and force it (no silent switching).
  --no-full      SAHI by default ALSO runs one normal full-image pass and merges
                 it in (helps large objects that get cut by tiles). This flag turns it off.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from evaluate import _subset_dir, build_coco_gt, coco_eval, image_ids, save_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--slice", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--no-full", action="store_true")
    p.add_argument("--merge", default="NMS", choices=["NMS", "GREEDYNMM", "NMM"])
    p.add_argument("--conf", type=float, default=0.01)  # same as evaluate.py for a fair comparison
    p.add_argument("--device", default=None, help="e.g. cuda:0, mps, cpu")
    p.add_argument("--root", default="datasets/VisDrone")
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    imgsz = args.imgsz or args.slice

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",          # SAHI's wrapper for Ultralytics YOLO / RT-DETR weights
        model_path=args.model,
        confidence_threshold=args.conf,
        device=args.device,
        image_size=imgsz,
    )

    root = Path(args.root)
    img_dir = root / "images" / args.split
    out, big = Path("results") / "eval" / args.tag, Path("runs") / "eval" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    big.mkdir(parents=True, exist_ok=True)

    gt = build_coco_gt(root, args.split)
    if args.limit:
        keep = {im["id"] for im in gt["images"][: args.limit]}
        gt["images"] = [im for im in gt["images"] if im["id"] in keep]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
        img_dir = _subset_dir(img_dir, [im["file_name"] for im in gt["images"]])
    (big / "gt.json").write_text(json.dumps(gt))

    ids = image_ids(img_dir)
    files = sorted(img_dir.glob("*.jpg"))
    sliced = dict(slice_height=args.slice, slice_width=args.slice,
                  overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
                  perform_standard_pred=not args.no_full,
                  postprocess_type=args.merge,        # how duplicates from overlapping tiles are merged
                  postprocess_match_metric="IOU" if args.merge == "NMS" else "IOS",
                  postprocess_match_threshold=0.5,
                  force_postprocess_type=True,        # never switch method behind our back
                  verbose=0)
    get_sliced_prediction(str(files[0]), model, **sliced)  # warm-up (GPU kernels, memory)

    preds, times = [], []
    for f in files:
        t0 = time.perf_counter()
        r = get_sliced_prediction(str(f), model, **sliced)
        times.append(time.perf_counter() - t0)
        for op in r.object_prediction_list:
            x, y, w, h = op.bbox.to_xywh()
            preds.append({"image_id": ids[f.stem], "category_id": int(op.category.id) + 1,
                          "bbox": [float(x), float(y), float(w), float(h)],
                          "score": float(op.score.value)})

    (big / "predictions.json").write_text(json.dumps(preds))
    metrics = coco_eval(str(big / "gt.json"), str(big / "predictions.json"))
    save_metrics(out, metrics, setup=args.tag, model=args.model, imgsz=imgsz, sahi=True,
                 slice=args.slice, overlap=args.overlap, full_pass=not args.no_full, merge=args.merge,
                 ms_per_image=1000 * float(np.mean(times)), num_images=len(files), conf=args.conf)


if __name__ == "__main__":
    main()
