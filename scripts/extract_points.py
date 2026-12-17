"""Chromatic representation of every single-fruit image in a folder.

    python scripts/extract_points.py --crop strawberry --folder <images> --split reference

File names carry the sample id and the capture time, as set by `file_pattern` in the config
(st12_h0034.jpg = strawberry st12 at 34 h, ag7_d05_2.jpg = avocado sample ag7 on day 5).
Writes data/<crop>/<split>_points.npy, _times.npy and _ids.npy.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harvest import ROOT, load_config, point_from_image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--crop", required=True, choices=["strawberry", "avocado"])
ap.add_argument("--folder", required=True)
ap.add_argument("--split", default="reference")
args = ap.parse_args()

cfg = load_config(args.crop)
seg = cfg["segmentation"]
pattern = re.compile(cfg["file_pattern"])
files = sorted(f for ext in ("*.jpg", "*.jpeg", "*.png") for f in Path(args.folder).glob(ext))

points, times, ids = [], [], []
for f in files:
    m = pattern.match(f.name)
    q = point_from_image(f, seg["theta_w"], seg["theta_s"], seg["min_pixels"]) if m else None
    if q is None:
        print(f"  skipped {f.name}")
        continue
    points.append(q)
    times.append(float(m.group(2)))
    ids.append(m.group(1))

out = ROOT / "data" / args.crop
out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{args.split}_points.npy", np.array(points))
np.save(out / f"{args.split}_times.npy", np.array(times))
np.save(out / f"{args.split}_ids.npy", np.array(ids))
print(f"{len(points)} images from {len(set(ids))} samples -> {out}")
