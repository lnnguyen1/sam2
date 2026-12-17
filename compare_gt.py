"""
Compare SAM2's tracked masks against your GT masks (IoU per object per keyframe).

Run from inside the sam2 folder:
    python compare_gt.py output/pile

Prints a table, flags IoU < 0.5, and writes output/<name>/iou.csv
"""
import csv
import glob
import os
import sys

import numpy as np

if len(sys.argv) < 2:
    sys.exit("Usage: python compare_gt.py output/<video name>")
run_dir = sys.argv[1]

# Object names from name_objects.py, if it has been run
names = {}
names_path = os.path.join(run_dir, "names.json")
if os.path.exists(names_path):
    import json
    with open(names_path) as f:
        names = json.load(f)

rows = []
for gt_path in sorted(glob.glob(os.path.join(run_dir, "gt", "*.npz"))):
    name = os.path.basename(gt_path)
    frame = int(name[:5])
    pred_path = os.path.join(run_dir, "masks", name)
    if not os.path.exists(pred_path):
        print(f"No tracked masks for frame {frame}, skipping")
        continue

    gt = np.load(gt_path)
    pred = np.load(pred_path)
    pred_by_id = {int(i): m for i, m in zip(pred["obj_ids"], pred["masks"])}

    for oid, g in zip(gt["obj_ids"], gt["masks"]):
        p = pred_by_id.get(int(oid), np.zeros_like(g))
        union = np.logical_or(g, p).sum()
        if union == 0:
            iou = float("nan")  # not visible AND not predicted: correct, but no IoU
        else:
            iou = np.logical_and(g, p).sum() / union
        rows.append((frame, int(oid), names.get(str(int(oid)), ""), iou, int(g.sum()), int(p.sum())))

if not rows:
    sys.exit("No GT found. Run make_gt.py first.")

print(f"{'frame':>6} {'obj':>4} {'name':<16} {'IoU':>6} {'GT px':>8} {'SAM2 px':>8}")
for frame, oid, name, iou, gpx, ppx in rows:
    flag = "  <-- below 0.5" if iou == iou and iou < 0.5 else ""
    shown = "  n/a" if iou != iou else f"{iou:.3f}"
    print(f"{frame:>6} {oid:>4} {name[:16]:<16} {shown:>6} {gpx:>8} {ppx:>8}{flag}")

ious = np.array([r[3] for r in rows], dtype=float)
print(f"\nMean IoU: {np.nanmean(ious):.3f}   (n/a rows = object correctly absent)")

out = os.path.join(run_dir, "iou.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "obj_id", "name", "iou", "gt_pixels", "sam2_pixels"])
    w.writerows(rows)
print(f"Saved {out}")