"""
Summarize all 5 videos (proposal step 9: average and standard deviation across videos).

Run from inside the sam2 folder, after compare_gt.py has been run on every video:
    python summarize.py

Reads output/<video>/iou.csv for each video in VIDEOS.
Prints two versions: all objects, and with background-sized objects excluded.
Saves summary.csv.
"""
import csv
import os

import numpy as np

VIDEOS = ["Video1", "Video2", "Video3", "Video4", "Video5"]

# Background-sized objects (table / mat / big surface). Edit if you decide differently.
EXCLUDE = {"Video1": [2], "Video2": [6], "Video3": [1]}


def load(video):
    rows = []
    with open(os.path.join("output", video, "iou.csv")) as f:
        for r in csv.DictReader(f):
            rows.append({
                "frame": int(r["frame"]),
                "obj": int(r["obj_id"]),
                "iou": float(r["iou"]),
                "gt": int(r["gt_pixels"]),
                "sam": int(r["sam2_pixels"]),
            })
    return rows


def stats(rows):
    scored = [r for r in rows if not np.isnan(r["iou"])]
    ious = np.array([r["iou"] for r in scored])
    first = min(r["frame"] for r in rows)
    f0 = [r["iou"] for r in scored if r["frame"] == first]
    later = [r["iou"] for r in scored if r["frame"] != first]
    return {
        "mean_iou": ious.mean() if len(ious) else float("nan"),
        "frame0_iou": np.mean(f0) if f0 else float("nan"),
        "later_iou": np.mean(later) if later else float("nan"),
        "below_0.5": int((ious < 0.5).sum()),                                  # group D
        "lost": sum(1 for r in rows if r["gt"] > 0 and r["sam"] == 0),         # visible, no mask
        "false_pos": sum(1 for r in rows if r["gt"] == 0 and r["sam"] > 0),    # mask on nothing
        "n_scored": len(ious),
    }


COLS = ["mean_iou", "frame0_iou", "later_iou", "below_0.5", "lost", "false_pos", "n_scored"]
out_rows = []

for label, use_exclude in (("ALL OBJECTS", False), ("BACKGROUND OBJECTS EXCLUDED", True)):
    print(f"\n=== {label} ===")
    print(f"{'video':<8}" + "".join(f"{c:>12}" for c in COLS))
    per_video = []
    for v in VIDEOS:
        rows = load(v)
        if use_exclude:
            rows = [r for r in rows if r["obj"] not in EXCLUDE.get(v, [])]
        s = stats(rows)
        per_video.append(s)
        out_rows.append({"version": label, "video": v, **s})
        print(f"{v:<8}" + "".join(
            f"{s[c]:>12.3f}" if isinstance(s[c], float) else f"{s[c]:>12}" for c in COLS))

    print(f"{'mean':<8}" + "".join(f"{np.nanmean([s[c] for s in per_video]):>12.3f}" for c in COLS))
    print(f"{'std':<8}" + "".join(f"{np.nanstd([s[c] for s in per_video], ddof=1):>12.3f}" for c in COLS))

with open("summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["version", "video"] + COLS)
    w.writeheader()
    w.writerows(out_rows)
print("\nSaved summary.csv")
print("frame0_iou = how good the first click was; later_iou = how well tracking held up")