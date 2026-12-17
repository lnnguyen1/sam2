"""
Give each object ID a name (e.g. 3 = stapler) for one video.

Run from inside the sam2 folder, after test_sam2_video.py has run on the video:
    python name_objects.py output/Video1

It shows the first frame with each object's ID number at the spot you clicked.
Type a name for each ID in the terminal (press Enter to leave one blank).

Saves:
  output/<video>/names.json      -> {"1": "red marker", "2": "table", ...}
  output/<video>/object_key.png  -> the first frame with ID numbers, to share
Run it again to change names; it shows the old name, Enter keeps it.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
from PIL import Image

if len(sys.argv) < 2:
    sys.exit("Usage: python name_objects.py output/<video name>")
run_dir = sys.argv[1]

with open(os.path.join(run_dir, "prompts.json")) as f:
    prompts = json.load(f)
image = Image.open(os.path.join(run_dir, "frames", "00000.jpg")).convert("RGB")

names_path = os.path.join(run_dir, "names.json")
names = {}
if os.path.exists(names_path):
    with open(names_path) as f:
        names = json.load(f)

# Draw the first frame with each ID number where it was clicked
fig = plt.figure(figsize=(12, 8))
plt.imshow(image)
for p in prompts:
    plt.scatter(p["x"], p["y"], c="lime", marker="*", s=200, edgecolors="black")
    plt.text(p["x"] + 8, p["y"] - 8, str(p["obj_id"]), color="white", fontsize=14,
             fontweight="bold", bbox=dict(facecolor="black", alpha=0.7, pad=2))
plt.title(f"{os.path.basename(run_dir)}: object IDs (type names in the terminal)")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(run_dir, "object_key.png"), dpi=150)
plt.show(block=False)
plt.pause(0.5)

print("Type a name for each object, then press Enter.")
for p in prompts:
    oid = str(p["obj_id"])
    old = names.get(oid, "")
    hint = f" [{old}]" if old else ""
    typed = input(f"  Object {oid}{hint}: ").strip()
    names[oid] = typed or old

with open(names_path, "w") as f:
    json.dump(names, f, indent=2)
plt.close(fig)
print(f"Saved {names_path} and object_key.png")
