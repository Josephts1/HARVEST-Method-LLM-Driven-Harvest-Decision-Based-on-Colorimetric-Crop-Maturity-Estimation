"""Static figures of the README for both crops, from the .npy files in data/.

    python media/make_figures.py
"""
import numpy as np
from common import MEDIA, RED, plt, setup
from harvest import select_bandwidth

crops = ("strawberry", "avocado")
data = {c: setup(c) for c in crops}

# Density maps, top view and 3D
fig = plt.figure(figsize=(16, 4.3), dpi=110)
for k, crop in enumerate(crops):
    cfg, P, _, _, traj = data[crop]
    xs, ys, Z = (traj.info[n] for n in ("xs", "ys", "Z"))
    a0 = fig.add_axes([0.035 + 0.5 * k, 0.15, 0.18, 0.7])
    m = a0.pcolormesh(xs, ys, Z * 1e3, cmap="inferno", shading="auto")
    a0.scatter(P[:, 0], P[:, 1], s=1, color="#00e5ff", alpha=0.15, linewidths=0)
    a0.contour(xs, ys, Z, levels=10, colors="white", linewidths=0.5, alpha=0.5)
    for i, c in enumerate(traj.C, start=1):
        a0.plot(*c, "*", ms=15, color=RED, mec="white", mew=1)
        a0.annotate(f"$C_{i}$", c, xytext=(8, 5), textcoords="offset points", color="white", fontsize=14)
    a0.set(xlabel="$a^*$", ylabel="$b^*$", title=f"{crop.capitalize()}, top view")
    fig.colorbar(m, cax=fig.add_axes([0.222 + 0.5 * k, 0.15, 0.007, 0.7])).set_label(
        r"$\hat{f}\ (\times 10^{-3})$")
    a1 = fig.add_axes([0.27 + 0.5 * k, 0.02, 0.2, 0.94], projection="3d")
    A, B = np.meshgrid(xs, ys)
    a1.plot_surface(A, B, Z * 1e3, cmap="inferno", linewidth=0, rcount=90, ccount=90)
    a1.view_init(elev=28, azim=-55)
    a1.set(xlabel="$a^*$", ylabel="$b^*$")
    a1.set_title(f"{crop.capitalize()}, 3D", y=0.97)
fig.savefig(MEDIA / "density_map.png")

# Bandwidth cross-validation
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), dpi=110)
for ax, crop in zip(axes, crops):
    cfg, P = data[crop][:2]
    lo, hi, n = cfg["density"]["h_candidates"]
    h, cand, score = select_bandwidth(P, lo, hi, int(n), cfg["density"]["folds"])
    like = np.exp(score * cfg["density"]["folds"] / len(P))
    ax.plot(cand, like * 1e4, "o-", color="#1565c0", ms=4, lw=1)
    ax.axvline(h, color=RED, ls="--", lw=1)
    ax.text(h + 0.12, like.max() * 1e4 * 0.15, f"$h^\\star$ = {h:.3f}", color=RED, fontsize=16)
    ax.set(xlabel="Bandwidth candidate $h$ (CIELAB units)", title=crop.capitalize(),
           ylabel=r"Held-out likelihood ($\times 10^{-4}$)")
fig.tight_layout()
fig.savefig(MEDIA / "bandwidth.png")
