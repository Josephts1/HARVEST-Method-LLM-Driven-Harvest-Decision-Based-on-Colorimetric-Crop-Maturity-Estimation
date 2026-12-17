"""Chromatic stages (Secs. 2.2.3 to 2.2.5): curvature, concave regions, density threshold,
temporal ordering and transition durations."""
import numpy as np
from scipy import ndimage


def lambda_max(xs, ys, Z):
    """Largest Hessian eigenvalue at every node, Eqs. (6)-(7), by finite differences."""
    da, db = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    f_b, f_a = np.gradient(Z, db, da)
    f_ab, f_aa = np.gradient(f_a, db, da)
    f_bb, f_ba = np.gradient(f_b, db, da)
    f_ab = 0.5 * (f_ab + f_ba)
    return 0.5 * (f_aa + f_bb) + np.sqrt((0.5 * (f_aa - f_bb)) ** 2 + f_ab ** 2)


def concave_regions(xs, ys, Z, lmax):
    """Algorithm 1. Returns the region labels (0 = not concave) and one dict per region
    with its label, peak density p, relative peak height r of Eq. (8) and peak node c."""
    labels, J = ndimage.label(lmax < 0)
    regions = []
    for j in range(1, J + 1):
        Zj = np.where(labels == j, Z, -np.inf)
        v, u = np.unravel_index(np.argmax(Zj), Z.shape)
        regions.append(dict(label=j, p=float(Z[v, u]), c=np.array([xs[u], ys[v]])))
    p_max = max(r["p"] for r in regions)
    for r in regions:
        r["r"] = r["p"] / p_max
    regions.sort(key=lambda r: r["c"][0])
    return labels, regions


def select_stages(regions, eta):
    """Regions with r >= eta are the chromatic stages."""
    return [r for r in regions if r["r"] >= eta]


def assign_points(P, xs, ys, labels, stages):
    """Region of each point through its nearest grid node, 0 outside every selected region."""
    u = np.rint((P[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int)
    v = np.rint((P[:, 1] - ys[0]) / (ys[1] - ys[0])).astype(int)
    raw = labels[v, u]
    kept = [s["label"] for s in stages]
    return np.where(np.isin(raw, kept), raw, 0)


def order_stages(times, point_labels, stages):
    """Median capture time m_j and IQR of each stage, Eq. (9), ripening order by median,
    and transition durations T_k, Eq. (10)."""
    for s in stages:
        t = times[point_labels == s["label"]]
        s["n"], s["median"] = len(t), float(np.median(t))
        s["iqr"] = tuple(float(x) for x in np.percentile(t, [25, 75]))
    ordered = sorted(stages, key=lambda s: s["median"])
    T = np.diff([s["median"] for s in ordered])
    return ordered, T
