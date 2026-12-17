"""Reproduces the results of one crop from the .npy files in data/.

    python scripts/reproduce_results.py --crop strawberry          # stages, validation, harvest window
    python scripts/reproduce_results.py --crop strawberry --cv     # also h* (Sec. 3.2, Fig. 3)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harvest import (build_trajectory, harvest_window, load_config, load_points,  # noqa: E402
                     select_bandwidth, validation_errors)

ap = argparse.ArgumentParser()
ap.add_argument("--crop", required=True, choices=["strawberry", "avocado"])
ap.add_argument("--cv", action="store_true", help="rerun the bandwidth cross-validation")
args = ap.parse_args()

cfg = load_config(args.crop)
u = cfg["unit"]
P, times, ids = load_points(args.crop, "reference")
print(f"Reference set: {len(P)} images from {len(set(ids))} samples")

# Sec. 3.2, bandwidth selection
h = cfg["density"]["h_star"]
if args.cv:
    d_nn = cKDTree(P).query(P, k=2)[0][:, 1]
    print(f"Median nearest-neighbor distance: {np.median(d_nn):.2f} CIELAB units")
    lo, hi, n = cfg["density"]["h_candidates"]
    h, _, _ = select_bandwidth(P, lo, hi, int(n), cfg["density"]["folds"])
    print(f"h* = {h:.6f} (config: {cfg['density']['h_star']})")

# Secs. 3.3 to 3.5, chromatic stages and transition durations
eta = cfg["stages"]["eta"]
traj = build_trajectory(P, times, h, eta, cfg["density"]["grid_nodes"], u)
info = traj.info
r = np.sort([reg["r"] for reg in info["regions"]])[::-1]
above, below = r[r >= eta].min(), r[r < eta].max()
print(f"{len(r)} concave regions, highest r = {np.round(r[:6], 3)}")
print(f"K = {traj.K} for {below:.4f} < eta <= {above:.4f} (eta = {eta})")
print(f"\nStage centroids and transition durations, h* = {h:.3f}, eta = {eta}, times in {u}")
print(f"{'Stage':<6}{'(a, b)':>18}{'r_j':>8}{'|I_j|':>7}{'m_j':>8}   IQR")
for k, s in enumerate(info["stages"], start=1):
    print(f"C{k:<5}({s['c'][0]:7.2f}, {s['c'][1]:6.2f}){s['r']:8.3f}{s['n']:7d}{s['median']:8.1f}"
          f"   [{s['iqr'][0]:.1f}, {s['iqr'][1]:.1f}]")
print("  " + ", ".join(f"T{k} = {t:.1f}" for k, t in enumerate(traj.T, start=1)))
print(f"  {np.mean(info['point_labels'] > 0) * 100:.1f}% of the representations inside the stages")

# Sec. 3.6, validation from the first image against the last one
Q, tq, qid = load_points(args.crop, "validation")
print(f"\nValidation, first image against last image, times in {u}")
print(f"{'Sample':<8}{'tM-t0':>8}{'tau(q0)':>9}{'tau(qM)':>9}{'e_s':>7}{'e_t':>8}")
rows, firsts = [], []
for sid in dict.fromkeys(qid):
    idx = np.flatnonzero(qid == sid)
    idx = idx[np.argsort(tq[idx])]
    if len(idx) < 2:
        print(f"{sid:<8} skipped, a single image")
        continue
    i0, iM = idx[0], idx[-1]
    e = validation_errors(traj, Q[i0], tq[i0], Q[iM], tq[iM])
    rows.append(e)
    firsts.append(Q[i0])
    print(f"{sid:<8}{e['observed']:8.0f}{e['tau0']:9.1f}{e['tauM']:+9.1f}{e['e_s']:7.2f}{e['e_t']:+8.1f}")
et = np.array([e["e_t"] for e in rows])
obs = np.array([e["observed"] for e in rows])
print(f"MAE {np.abs(et).mean():.1f} {u}, mean |e_t| / (tM - t0) = {np.mean(np.abs(et) / obs) * 100:.1f}%")

# Sec. 2.3.1, harvest window of the batch formed by the first images
est = [traj.remaining_time(q) for q in firsts]
hw = harvest_window([e[0] for e in est], cfg["window"]["W"], cfg["window"]["step"])
print(f"\nBatch of {len(firsts)} first images: d* = {hw['d_star']:.0f} {u}, "
      f"{hw['n_ripe']}/{len(firsts)} ripe, window {hw['start']:.0f} to {hw['end']:.0f} {u}")
