"""
Make ground-truth (GT) masks for a few keyframes, with a human checking every mask.

Run from inside the sam2 folder, AFTER test_sam2_video.py has run on the video:
    python make_gt.py output/pile 0 10 20 30 49
                      ^run folder  ^keyframe numbers (match the file names in frames/)

For each keyframe, it walks through every object you tracked (same IDs as
prompts.json). The left panel shows frame 0 with a star on the object you're
labeling now; the right panel is the keyframe you annotate.

  left click   = part of the object (green star)
  right click  = NOT part of the object (red x)
  u            = undo last click
  Enter        = mask looks right, accept it
  n            = object not visible in this frame (saves an empty mask)
  close window = quit (keyframes already finished stay saved)

Saves output/<name>/gt/<frame>.npz in the same format as masks/,
plus gt_clicks.json so the GT is reproducible.
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

CHECKPOINT = "checkpoints/sam2.1_hiera_tiny.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

# free up keys that matplotlib would otherwise grab
for k in ("keymap.grid", "keymap.grid_minor", "keymap.save", "keymap.quit"):
    plt.rcParams[k] = []

if len(sys.argv) < 3:
    sys.exit("Usage: python make_gt.py output/<video name> <keyframe> [<keyframe> ...]")
run_dir = sys.argv[1]
keyframes = [int(k) for k in sys.argv[2:]]
frames_dir = os.path.join(run_dir, "frames")
gt_dir = os.path.join(run_dir, "gt")
os.makedirs(gt_dir, exist_ok=True)

with open(os.path.join(run_dir, "prompts.json")) as f:
    prompts = json.load(f)


def load(idx):
    return np.array(Image.open(os.path.join(frames_dir, f"{idx:05d}.jpg")).convert("RGB"))


first = load(0)
print("Loading model on CPU...")
predictor = SAM2ImagePredictor(build_sam2(CONFIG, CHECKPOINT, device="cpu"))


class Annotator:
    def __init__(self, image, ref_pt, title):
        self.image = image
        self.title = title
        self.pts, self.labels = [], []
        self.mask = np.zeros(image.shape[:2], dtype=bool)
        self.result = None

        self.fig, (ax_ref, self.ax) = plt.subplots(1, 2, figsize=(15, 6))
        ax_ref.imshow(first)
        ax_ref.scatter([ref_pt[0]], [ref_pt[1]], c="lime", marker="*", s=400, edgecolors="black")
        ax_ref.set_title("Frame 0: the object to label")
        ax_ref.axis("off")
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.redraw()

    def predict(self):
        if not self.pts:
            self.mask[:] = False
            return
        with torch.inference_mode():
            masks, scores, _ = predictor.predict(
                point_coords=np.array(self.pts, dtype=np.float32),
                point_labels=np.array(self.labels, dtype=np.int32),
                multimask_output=len(self.pts) == 1,
            )
        self.mask = masks[int(np.argmax(scores))].astype(bool)

    def redraw(self):
        ax = self.ax
        ax.clear()
        ax.imshow(self.image)
        if self.mask.any():
            ax.imshow(np.ma.masked_where(~self.mask, self.mask), alpha=0.5, cmap="autumn")
        for (x, y), lab in zip(self.pts, self.labels):
            if lab:
                ax.scatter(x, y, c="lime", marker="*", s=250, edgecolors="black")
            else:
                ax.scatter(x, y, c="red", marker="x", s=150)
        ax.set_title(self.title + "\nleft=include  right=exclude  u=undo  Enter=accept  n=not visible")
        ax.axis("off")
        self.fig.canvas.draw_idle()

    def on_click(self, e):
        if e.inaxes is not self.ax or e.xdata is None or e.button not in (1, 3):
            return
        self.pts.append((float(e.xdata), float(e.ydata)))
        self.labels.append(1 if e.button == 1 else 0)
        self.predict()
        self.redraw()

    def on_key(self, e):
        if e.key == "u" and self.pts:
            self.pts.pop()
            self.labels.pop()
            self.predict()
            self.redraw()
        elif e.key == "enter":
            self.result = self.mask.copy()
            plt.close(self.fig)
        elif e.key == "n":
            self.result = np.zeros_like(self.mask)
            self.pts, self.labels = [], []
            plt.close(self.fig)

    def run(self):
        plt.show()
        return self.result


clicks_path = os.path.join(run_dir, "gt_clicks.json")
all_clicks = {}
if os.path.exists(clicks_path):
    with open(clicks_path) as f:
        all_clicks = json.load(f)

for k in keyframes:
    print(f"Keyframe {k}: embedding image...")
    image = load(k)
    with torch.inference_mode():
        predictor.set_image(image)

    ids, masks, frame_clicks = [], [], []
    for p in prompts:
        ann = Annotator(image, (p["x"], p["y"]), f"Keyframe {k} - object {p['obj_id']}")
        res = ann.run()
        if res is None:
            sys.exit(f"Quit. Keyframe {k} was not saved; earlier keyframes are in {gt_dir}")
        ids.append(p["obj_id"])
        masks.append(res)
        frame_clicks.append({"obj_id": p["obj_id"], "points": ann.pts, "labels": ann.labels,
                             "visible": bool(res.any())})

    np.savez_compressed(os.path.join(gt_dir, f"{k:05d}.npz"),
                        obj_ids=np.array(ids), masks=np.stack(masks))
    all_clicks[str(k)] = frame_clicks
    with open(clicks_path, "w") as f:
        json.dump(all_clicks, f, indent=2)
    print(f"  saved GT for keyframe {k}")

print(f"Done. GT masks are in {gt_dir}")