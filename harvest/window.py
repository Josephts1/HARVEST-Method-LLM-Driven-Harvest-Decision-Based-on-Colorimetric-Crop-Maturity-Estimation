"""Harvest window optimization (Sec. 2.3.1) and validation errors (Sec. 3.1.2)."""
import numpy as np


def harvest_window(taus, W, step):
    """B(d) of Eq. (13) on candidates 0, step, ..., max(tau) + W. d* is the earliest maximum."""
    taus = np.asarray(taus, dtype=float)
    d = np.arange(0.0, taus.max() + W + step, step)
    B = np.array([int(np.sum(np.abs(taus - di) <= W / 2.0)) for di in d])
    i = int(np.argmax(B))
    return dict(d_star=float(d[i]), n_ripe=int(B[i]), ripe_fraction=B[i] / len(taus),
                candidates=d, B=B, W=W, start=max(0.0, d[i] - W / 2.0), end=d[i] + W / 2.0)


def composition(taus, segments, K, hw):
    """Percentage of the batch at each candidate: in transit per segment (K-1 rows),
    ripe and overripe."""
    taus, segments = np.asarray(taus), np.asarray(segments)
    out = np.zeros((K + 1, len(hw["candidates"])))
    for j, d in enumerate(hw["candidates"]):
        ripe = np.abs(taus - d) <= hw["W"] / 2.0
        over = taus < d - hw["W"] / 2.0
        for k in range(K - 1):
            out[k, j] = np.sum(~ripe & ~over & (segments == k))
        out[K - 1, j], out[K, j] = ripe.sum(), over.sum()
    return out / len(taus) * 100.0


def validation_errors(traj, q0, t0, qM, tM):
    """Forecast from the first image and errors at the last one, Eqs. (14)-(15)."""
    tau0 = traj.remaining_time(q0)[0]
    tauM = traj.remaining_time(qM)[0]
    tau_hat = tau0 - (tM - t0)
    e_s = float(np.linalg.norm(np.asarray(qM) - traj.position(tau_hat)))
    return dict(observed=tM - t0, tau0=tau0, tauM=tauM, e_s=e_s, e_t=tauM - tau_hat)
