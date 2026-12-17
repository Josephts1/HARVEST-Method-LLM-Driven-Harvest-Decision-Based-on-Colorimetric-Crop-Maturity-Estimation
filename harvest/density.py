"""Chromatic density map (Sec. 2.2.2): Gaussian KDE and likelihood cross-validation."""
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KernelDensity


def select_bandwidth(P, h_min, h_max, n_candidates=100, folds=5, n_jobs=-1):
    """h* of Eqs. (4)-(5). The folds are contiguous and unshuffled, so P must be ordered by fruit.
    Returns h*, the candidates and the held-out log-likelihood of each one."""
    candidates = np.linspace(h_min, h_max, n_candidates)
    search = GridSearchCV(KernelDensity(kernel="gaussian"), {"bandwidth": candidates},
                          cv=folds, n_jobs=n_jobs)
    search.fit(P)
    return float(search.best_params_["bandwidth"]), candidates, search.cv_results_["mean_test_score"]


def density_map(P, h, n=150):
    """KDE of Eq. (3) on an n x n grid covering P. Z[v, u] is the density at (xs[u], ys[v])."""
    kde = KernelDensity(kernel="gaussian", bandwidth=h).fit(P)
    xs = np.linspace(P[:, 0].min(), P[:, 0].max(), n)
    ys = np.linspace(P[:, 1].min(), P[:, 1].max(), n)
    A, B = np.meshgrid(xs, ys)
    Z = np.exp(kde.score_samples(np.column_stack([A.ravel(), B.ravel()])))
    return xs, ys, Z.reshape(A.shape)
