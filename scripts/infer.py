"""Remaining ripening time, harvest window and LLM recommendation for new images.

    # single-fruit images on a white background (avocado lightbox, or crops)
    python scripts/infer.py --crop avocado --images a.jpg b.jpg c.jpg
    # whole-plant greenhouse images, segmented with SAM3 first
    python scripts/infer.py --crop strawberry --images plant.jpg --sam3 checkpoints/sam3.pt
    # add --llm to write the recommendation with the local LLM (Ollama must be running)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harvest import (Sam3Segmenter, background_mask, build_trajectory,  # noqa: E402
                     chromatic_representation, harvest_window, load_config, load_points,
                     point_from_image)
from harvest.llm import recommend  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--crop", required=True, choices=["strawberry", "avocado"])
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--sam3", help="SAM3 checkpoint, for images with several fruits")
ap.add_argument("--llm", action="store_true")
args = ap.parse_args()

cfg = load_config(args.crop)
seg, u = cfg["segmentation"], cfg["unit"]
P, times, _ = load_points(args.crop, "reference")
traj = build_trajectory(P, times, cfg["density"]["h_star"], cfg["stages"]["eta"],
                        cfg["density"]["grid_nodes"], u)

points, names = [], []
if args.sam3:
    segmenter = Sam3Segmenter(args.sam3, seg["sam3_prompt"], seg["sam3_conf"], seg["sam3_iou"])
    for path in args.images:
        for k, crop in enumerate(segmenter(path), start=1):
            mask = background_mask(crop, seg["theta_w"], seg["theta_s"])
            if mask.sum() >= seg["min_pixels"]:
                points.append(chromatic_representation(crop, mask))
                names.append(f"{Path(path).name} #{k}")
else:
    for path in args.images:
        q = point_from_image(path, seg["theta_w"], seg["theta_s"], seg["min_pixels"])
        if q is not None:
            points.append(q)
            names.append(Path(path).name)
if not points:
    sys.exit("no fruit found")

est = [traj.remaining_time(q) for q in points]
taus, segments = np.array([e[0] for e in est]), np.array([e[1] for e in est])
T = ", ".join(f"{t:.1f}" for t in traj.T)
print(f"Ripening trajectory: K = {traj.K} stages, T = {T} {u}")
for name, q, (tau, k, s, _) in zip(names, points, est):
    print(f"  {name:<30} (a*, b*) = ({q[0]:6.2f}, {q[1]:6.2f})  segment {k + 1}  tau = {tau:6.1f} {u}")

hw = harvest_window(taus, cfg["window"]["W"], cfg["window"]["step"])
print(f"Recommended harvest time d* = {hw['d_star']:.0f} {u}: {hw['n_ripe']}/{len(taus)} fruits "
      f"ripe, window {hw['start']:.0f} to {hw['end']:.0f} {u}")

if args.llm:
    print("\n" + recommend(taus, segments, hw, traj.K, cfg["crop"], u, cfg["llm"]["model"],
                           cfg["llm"]["url"], cfg["llm"]["seed"]))
