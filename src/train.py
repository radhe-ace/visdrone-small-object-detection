"""Milestones 2 and 3: fine-tune a COCO-pretrained detector on VisDrone.

Examples (run from the repo root):
  # baseline: YOLOv8s at 640 px
  python src/train.py --name y8s_640  --imgsz 640  --epochs 50 --batch 16
  # higher resolution: helps small objects, ~2.5x slower
  python src/train.py --name y8s_1024 --imgsz 1024 --epochs 50 --batch 8
  # optional transformer comparison
  python src/train.py --name rtdetr_640 --model rtdetr-l.pt --imgsz 640 --epochs 30 --batch 8
  # continue a run that was cut off (Kaggle session ended)
  python src/train.py --resume runs/y8s_640/weights/last.pt

After training, the Ultralytics results.csv (per-epoch losses and val mAP) and
final metrics are copied into results/<name>/ so they can be committed.
"""

import argparse
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import RTDETR, YOLO


# Absolute path: newer Ultralytics nests a relative project dir under runs/detect/.
RUNS = Path("runs").resolve()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolov8s.pt", help="COCO-pretrained starting weights")
    p.add_argument("--data", default="configs/visdrone.yaml")
    p.add_argument("--name", default="y8s_640", help="run name -> runs/<name>, results/<name>")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="0 for first GPU, 'mps' for Mac, 'cpu'")
    p.add_argument("--fraction", type=float, default=1.0, help="use only part of the train set (smoke tests)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", default=None, help="path to last.pt to continue an interrupted run")
    args = p.parse_args()

    if args.resume:
        model = RTDETR(args.resume) if "rtdetr" in args.resume else YOLO(args.resume)
        model.train(resume=True)
        name = Path(args.resume).parents[1].name
    else:
        # RT-DETR has its own class in Ultralytics; YOLO handles the YOLO family
        Model = RTDETR if "rtdetr" in args.model else YOLO
        model = Model(args.model)  # loads COCO-pretrained weights (downloads if missing)
        model.train(
            data=args.data,
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            fraction=args.fraction,
            workers=args.workers,
            project=str(RUNS),
            name=args.name,
            exist_ok=True,
            seed=0,            # same seed -> runs are comparable
            patience=20,       # stop early if val mAP has not improved for 20 epochs
            cos_lr=True,       # cosine learning-rate decay: smooth slow-down at the end
            close_mosaic=10,   # turn off mosaic augmentation for the last 10 epochs
            plots=True,
        )
        name = args.name

    # Copy the small, important outputs into results/ (runs/ is git-ignored)
    run_dir = RUNS / name
    out = Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ["results.csv", "results.png", "args.yaml", "confusion_matrix_normalized.png", "BoxPR_curve.png"]:
        if (run_dir / f).exists():
            shutil.copy(run_dir / f, out / f)

    # Final validation of the best checkpoint with Ultralytics' own metric.
    # Read imgsz/batch from the run's saved args so --resume uses the right values.
    run_args = yaml.safe_load((run_dir / "args.yaml").read_text())
    args.imgsz, args.batch = run_args["imgsz"], run_args["batch"]
    best = run_dir / "weights" / "best.pt"
    Model = RTDETR if "rtdetr" in str(run_args["model"]) else YOLO
    metrics = Model(best).val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                              device=args.device, project=str(RUNS), name=f"{name}_val", exist_ok=True)
    summary = {
        "run": name,
        "imgsz": args.imgsz,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "per_class_mAP50_95": {metrics.names[i]: float(v) for i, v in enumerate(metrics.box.maps)},
        "note": "Ultralytics val metric (max 300 det/img, no ignored-region handling). "
                "See src/evaluate.py for COCO AP_small.",
    }
    (out / "ultralytics_val.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
