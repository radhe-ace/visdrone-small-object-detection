"""Sanity checks for src/evaluate.py, using the real VisDrone val annotations.

  python tests/test_evaluate.py

1. Ground truth fed back as predictions must give AP = 1.0.
2. Adding extra detections ONLY inside ignored regions must leave AP at 1.0
   (proves ignored regions are really ignored, not counted as false positives).
3. Dropping half of the small boxes must lower AP_small but not AP_large.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import build_coco_gt, coco_eval  # noqa: E402

tmp = Path("runs/tests")
tmp.mkdir(parents=True, exist_ok=True)
gt = build_coco_gt("datasets/VisDrone", "val")
gt["images"] = gt["images"][:50]
keep = {im["id"] for im in gt["images"]}
gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
(tmp / "gt.json").write_text(json.dumps(gt))

real = [a for a in gt["annotations"] if not a["iscrowd"]]
crowd = [a for a in gt["annotations"] if a["iscrowd"]]
perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 1.0}
           for a in real]


def run(preds, name):
    (tmp / f"{name}.json").write_text(json.dumps(preds))
    return coco_eval(str(tmp / "gt.json"), str(tmp / f"{name}.json"))


m1 = run(perfect, "perfect")
assert abs(m1["mAP50_95"] - 1) < 1e-6, m1
print(f"[1] perfect predictions -> mAP50-95 = {m1['mAP50_95']:.3f}  OK")

on_ignored = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.99}
              for a in crowd]
m2 = run(perfect + on_ignored, "ignored")
assert abs(m2["mAP50_95"] - 1) < 1e-6, m2
print(f"[2] + {len(on_ignored)} detections on ignored regions -> mAP50-95 = {m2['mAP50_95']:.3f}  OK")

small_ids = [i for i, a in enumerate(real) if a["area"] < 32 ** 2]
drop = set(small_ids[::2])
m3 = run([p for i, p in enumerate(perfect) if i not in drop], "half_small")
assert m3["AP_small"] < 0.9 and abs(m3["AP_large"] - 1) < 1e-6, m3
print(f"[3] half the small boxes missing -> AP_small = {m3['AP_small']:.3f}, AP_large = {m3['AP_large']:.3f}  OK")
