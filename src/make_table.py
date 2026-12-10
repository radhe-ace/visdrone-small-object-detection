"""Collect every results/eval/<tag>/metrics.json into results/results_table.md.

  python src/make_table.py

Only reads files written by evaluate.py / sahi_infer.py, so every number in the
table can be traced back to a run. Tags starting with "smoke" are skipped.
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--include-smoke", action="store_true", help="only for testing this script")
ap.add_argument("--out", default="results/results_table.md")
args = ap.parse_args()

rows = []
for f in sorted(Path("results/eval").glob("*/metrics.json")):
    m = json.loads(f.read_text())
    if m["setup"].startswith("smoke") and not args.include_smoke:
        continue
    rows.append(m)

if not rows:
    raise SystemExit("no metrics found in results/eval/*/metrics.json")

lines = [
    "| setup | model | imgsz | SAHI | mAP@50 | mAP@50-95 | AP_small | AP_medium | AP_large | ms/image | GPU |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for m in sorted(rows, key=lambda m: (m["model"], m["sahi"], m.get("slice") or 0)):
    sahi = f"yes ({m['slice']}, {int(100 * m['overlap'])}% overlap)" if m["sahi"] else "no"
    lines.append(
        f"| {m['setup']} | {Path(m['model']).parents[1].name if '/' in m['model'] else m['model']} "
        f"| {m['imgsz']} | {sahi} | {m['mAP50']:.3f} | {m['mAP50_95']:.3f} | {m['AP_small']:.3f} "
        f"| {m['AP_medium']:.3f} | {m['AP_large']:.3f} | {m['ms_per_image']:.0f} | {m['device']} |"
    )

note = ("\nCOCO-style metrics from `src/evaluate.py` on VisDrone2019-DET val (548 images), "
        "max 500 detections per image per class, ignored regions and 'others' treated as crowd "
        "(ignored). ms/image includes pre/post-processing, measured with batch size 1.\n")
Path(args.out).write_text("\n".join(lines) + "\n" + note)
print("\n".join(lines))
