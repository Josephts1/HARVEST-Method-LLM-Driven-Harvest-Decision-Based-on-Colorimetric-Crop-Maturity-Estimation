"""Colorimetric ripening trajectory (Sec. 2.2) and remaining ripening time (Sec. 2.2.6)."""
from dataclasses import dataclass, field

import numpy as np

from .density import density_map
from .stages import assign_points, concave_regions, lambda_max, order_stages, select_stages


@dataclass
class Trajectory:
    C: np.ndarray            # (K, 2) stage centroids in ripening order
    T: np.ndarray            # (K-1,) transition durations
    unit: str = "h"
    info: dict = field(default_factory=dict, repr=False)

    @property
    def K(self):
        return len(self.C)

    def remaining_time(self, q):
        """tau(q) of Eqs. (11)-(12). Returns tau, active segment k (from 0), progress s and
        distance to the trajectory. Beyond C_K, s > 1 and tau < 0."""
        q = np.asarray(q, dtype=float)
        best = (None, 0.0, np.inf)
        for k in range(self.K - 1):
            d = self.C[k + 1] - self.C[k]
            top = np.inf if k == self.K - 2 else 1.0
            s = float(np.clip(np.dot(q - self.C[k], d) / np.dot(d, d), 0.0, top))
            dist = float(np.linalg.norm(q - (self.C[k] + s * d)))
            if dist < best[2]:
                best = (k, s, dist)
        k, s, dist = best
        return float((1.0 - s) * self.T[k] + self.T[k + 1:].sum()), k, s, dist

    def position(self, tau):
        """Inverse map gamma(tau): the point of the trajectory whose remaining time is tau."""
        tau = float(np.clip(tau, 0.0, self.T.sum()))
        for k in range(self.K - 1):
            tail = float(self.T[k + 1:].sum())
            if tau >= tail:
                s = 1.0 - (tau - tail) / self.T[k] if self.T[k] > 0 else 0.0
                return self.C[k] + s * (self.C[k + 1] - self.C[k])
        return self.C[-1].astype(float)


def build_trajectory(P, times, h, eta, n=150, unit="h"):
    """Full construction of Sec. 2.2 from the reference set: points P (N, 2) and capture
    times (N,) counted from the first image of each fruit."""
    xs, ys, Z = density_map(P, h, n)
    lmax = lambda_max(xs, ys, Z)
    labels, regions = concave_regions(xs, ys, Z, lmax)
    stages = select_stages(regions, eta)
    point_labels = assign_points(P, xs, ys, labels, stages)
    ordered, T = order_stages(times, point_labels, stages)
    C = np.array([s["c"] for s in ordered])
    info = dict(xs=xs, ys=ys, Z=Z, lmax=lmax, labels=labels, regions=regions,
                stages=ordered, point_labels=point_labels, h=h, eta=eta)
    return Trajectory(C, T, unit, info)
