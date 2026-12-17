"""Animations of the README.

    python media/make_gifs.py density bandwidth eta order          # only need data/
    python media/make_gifs.py tracking --series <folder>            # photos of st58 and ag82
    python media/make_gifs.py segmentation window llm --plant <photo> --sam3 <checkpoint>

`llm` also needs Ollama running.
"""
import argparse
import re
import textwrap
from pathlib import Path

import cv2
import numpy as np
from common import (BROWN, DARK, GRAY, RED, STAGE, UNIT, grab, lab2rgb, plt, save_gif, setup)
from harvest import (Sam3Segmenter, background_mask, chromatic_representation, composition,
                     density_map, harvest_window, load_points, select_bandwidth)
from harvest.llm import recommend


def stars(ax, traj, offsets, size=17, color=DARK):
    for k, c in enumerate(traj.C, start=1):
        ax.plot(*c, "*", ms=size, color=color, mec="white", mew=1, zorder=6)
        ax.annotate(f"$C_{k}$", c, xytext=offsets[k - 1], textcoords="offset points",
                    fontsize=15, color=color, zorder=7)


OFFS = {"strawberry": [(9, 5), (9, 3), (6, -18)], "avocado": [(8, 5), (10, 2)]}
LIMS = {"strawberry": ((-24, 60), (6, 62)), "avocado": ((-19, 13), (-5, 43))}


# ---------------------------------------------------------------- tracking one fruit
def tracking(args):
    for crop, sample, name in (("strawberry", "st58", "hero"), ("avocado", "ag82", "avocado")):
        cfg, P, _, _, traj = setup(crop)
        u, seg = UNIT[cfg["unit"]], cfg["segmentation"]
        rx = re.compile(cfg["file_pattern"])
        files = sorted(Path(args.series).rglob(f"{sample}_*.jpg"), key=lambda f: f.name)
        files = list({f.name: f for f in files}.values())
        t, q, photos = [], [], []
        for f in files:
            img = cv2.imread(str(f))
            mask = background_mask(img, seg["theta_w"], seg["theta_s"])
            q.append(chromatic_representation(img, mask))
            t.append(float(rx.match(f.name).group(2)))
            img[~mask] = 255
            ys, xs = np.nonzero(mask)
            photos.append(cv2.cvtColor(img[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
                                       cv2.COLOR_BGR2RGB))
        t, q = np.array(t) - t[0], np.array(q)
        tau = np.array([traj.remaining_time(x)[0] for x in q])
        hw = harvest_window(tau[:1], cfg["window"]["W"], cfg["window"]["step"])
        side = max(max(p.shape[:2]) for p in photos) + 10

        fig = plt.figure(figsize=(12.6, 4.5), dpi=85)
        a0, a1, a2 = (fig.add_axes(r) for r in
                      ([0.005, 0.16, 0.22, 0.68], [0.29, 0.15, 0.31, 0.73], [0.68, 0.15, 0.31, 0.73]))
        frames, n_frames = [], 90 if crop == "strawberry" else 2 * len(t)
        for now in np.linspace(0, t[-1], n_frames):
            i = int(np.searchsorted(t, now + 1e-9, side="right") - 1)
            for ax in (a0, a1, a2):
                ax.cla()
            img = np.full((side, side, 3), 255, np.uint8)
            h, w = photos[i].shape[:2]
            img[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = photos[i]
            a0.imshow(img)
            a0.axis("off")
            a0.set_title(f"Photo at $t$ = {t[i]:.0f} {u}")
            a0.text(0.5, -0.06, f"$(a^*, b^*)$ = ({q[i, 0]:.1f}, {q[i, 1]:.1f})", ha="center",
                    transform=a0.transAxes)

            a1.scatter(P[:, 0], P[:, 1], s=3, c=lab2rgb(P), alpha=0.35 if len(P) < 5000 else 0.12,
                       linewidths=0, rasterized=True)
            a1.plot(traj.C[:, 0], traj.C[:, 1], "-", color=DARK, lw=1.6)
            stars(a1, traj, OFFS[crop])
            a1.plot(q[:i + 1, 0], q[:i + 1, 1], "-", color=RED, lw=0.9, alpha=0.55)
            a1.plot(*traj.position(tau[0] - now), "o", ms=12, color="white", mec=RED, mew=2,
                    zorder=8, label="forecast from the first photo")
            a1.plot(*q[i], "o", ms=9, color=RED, mec="white", mew=0.8, zorder=9, label="observed")
            a1.set(xlim=LIMS[crop][0], ylim=LIMS[crop][1], xlabel="$a^*$", ylabel="$b^*$")
            a1.legend(loc="lower left", fontsize=11, frameon=False, handletextpad=0.2)
            a1.set_title("CIELAB chromatic plane")

            a2.axvspan(hw["start"], hw["end"], color=RED, alpha=0.13, lw=0)
            a2.text((hw["start"] + hw["end"]) / 2, 1.18 * tau.max(), "harvest\nwindow", color=RED,
                    ha="center", va="top", fontsize=11)
            a2.axhline(0, color=GRAY, lw=0.8)
            a2.plot([0, t[-1]], [tau[0], tau[0] - t[-1]], "--", color=DARK, lw=1.2,
                    label=f"forecast, $\\tau$ = {tau[0]:.0f} {u} at $t$ = 0")
            a2.plot(t[:i + 1], tau[:i + 1], "o", ms=3.6, color=RED, label="observed $\\tau$")
            a2.axvline(now, color=GRAY, lw=0.8)
            a2.set(xlim=(0, t[-1] * 1.02), ylim=(min(tau[0] - t[-1], tau.min()) * 1.5, 1.22 * tau.max()),
                   xlabel=f"Time since the first photo ({u})")
            a2.legend(loc="lower left", fontsize=11, frameon=False)
            a2.set_title(f"Remaining ripening time $\\tau$ ({u})")
            frames.append(grab(fig))
        plt.close(fig)
        save_gif(name, frames, fps=12 if crop == "strawberry" else 8)
        cross = t[np.argmax(tau <= 0)] if (tau <= 0).any() else None
        print(f"  {sample}: tau0 {tau[0]:.1f}, window {hw['start']:.0f} to {hw['end']:.0f}, "
              f"d* {hw['d_star']:.0f}, first tau <= 0 at {cross}, last {t[-1]:.0f}")


# ---------------------------------------------------------------- chromatic density map
def density(args):
    cfg, P, _, _, traj = setup("strawberry")
    order = np.random.default_rng(0).permutation(len(P))
    full = traj.info["Z"].max()
    lo, hi = P.min(0), P.max(0)
    xs, ys = np.linspace(lo[0], hi[0], 60), np.linspace(lo[1], hi[1], 60)
    A, B = np.meshgrid(xs, ys)
    h2 = cfg["density"]["h_star"] ** 2

    def kde(Q):
        d2 = (A[..., None] - Q[:, 0]) ** 2 + (B[..., None] - Q[:, 1]) ** 2
        return np.exp(-d2 / (2 * h2)).sum(-1) / (2 * np.pi * h2 * len(P))

    fig = plt.figure(figsize=(11.5, 4.6), dpi=85)
    a0 = fig.add_axes([0.07, 0.14, 0.4, 0.74])
    a1 = fig.add_axes([0.5, 0.03, 0.48, 0.92], projection="3d")
    frames = []
    counts = np.unique(np.geomspace(5, len(P), 34).astype(int))
    for n, az in [(n, -60) for n in counts] + [(len(P), a) for a in np.linspace(-60, 300, 45)[1:]]:
        a0.cla()
        a1.cla()
        Q = P[order[:n]]
        a0.scatter(Q[:, 0], Q[:, 1], s=11, c=lab2rgb(Q), alpha=0.75, linewidths=0)
        a0.set(xlim=LIMS["strawberry"][0], ylim=LIMS["strawberry"][1], xlabel="$a^*$", ylabel="$b^*$")
        a0.set_title(f"One point per photo, $N$ = {n}")
        a1.plot_surface(A, B, kde(Q) * 1e3, cmap="inferno", vmin=0, vmax=full * 1e3, linewidth=0,
                        rcount=60, ccount=60)
        a1.set(zlim=(0, full * 1e3), xlabel="$a^*$", ylabel="$b^*$")
        a1.view_init(elev=32, azim=az)
        a1.set_title(r"Density map $\hat{f}$ ($\times 10^{-3}$)", y=0.95)
        frames.append(grab(fig))
    plt.close(fig)
    save_gif("density", frames, fps=10, hold=0.6)


# ---------------------------------------------------------------- bandwidth selection
def bandwidth(args):
    cfg, P, _, _, _ = setup("strawberry")
    d = cfg["density"]
    h_star, cand, score = select_bandwidth(P, *d["h_candidates"][:2], int(d["h_candidates"][2]),
                                           d["folds"])
    like = np.exp(score * d["folds"] / len(P)) * 1e4
    best = int(np.argmax(score))
    fig = plt.figure(figsize=(11, 4.4), dpi=85)
    a0, a1 = fig.add_axes([0.07, 0.15, 0.4, 0.73]), fig.add_axes([0.57, 0.15, 0.41, 0.73])
    frames = []
    path = list(range(1, len(cand))) + list(range(len(cand) - 2, best - 1, -2)) + [best]
    for step, i in enumerate(path):
        a0.cla()
        a1.cla()
        xs, ys, Z = density_map(P, cand[i], 110)
        a0.pcolormesh(xs, ys, Z, cmap="inferno", shading="auto")
        a0.set(xlabel="$a^*$", ylabel="$b^*$")
        final = step >= len(path) - 1
        a0.set_title(f"Density map with $h$ = {cand[i]:.2f}")
        a1.plot(cand, like, "-", color="#1565c0", lw=1, alpha=0.35)
        seen = cand if step >= len(cand) - 1 else cand[:i + 1]
        a1.plot(seen, like[:len(seen)], "o", ms=4.5, color="#1565c0")
        a1.plot(cand[i], like[i], "o", ms=11, color="none", mec=RED, mew=2)
        if final:
            a1.axvline(h_star, color=RED, ls="--", lw=1)
            a1.text(h_star + 0.12, like.max() * 0.42, f"$h^\\star$ = {h_star:.3f}", color=RED,
                    fontsize=16)
        a1.set(xlabel="Bandwidth candidate $h$ (CIELAB units)", ylim=(-0.3, like.max() * 1.08))
        a1.set_title("Likelihood of held-out photos ($\\times 10^{-4}$)")
        frames.append(grab(fig))
    plt.close(fig)
    save_gif("bandwidth", frames, fps=8, hold=3)


# ---------------------------------------------------------------- density threshold
def eta(args):
    for crop in ("strawberry", "avocado"):
        cfg, P, t, _, traj = setup(crop)
        info, u = traj.info, UNIT[cfg["unit"]]
        xs, ys, lmax, labels, regions = (info[k] for k in ("xs", "ys", "lmax", "labels", "regions"))
        r_all = np.array([r["r"] for r in regions])
        stop = cfg["stages"]["eta"]
        grid = np.round(np.arange(0.05, stop + 1e-9, 0.01), 3)
        cmap = plt.cm.tab20(np.linspace(0, 1, 20))
        rank = {r["label"]: k for k, r in enumerate(sorted(regions, key=lambda r: -r["r"]))}
        fig = plt.figure(figsize=(12.6, 4.4), dpi=85)
        a0, a1, a2 = (fig.add_axes(b) for b in
                      ([0.05, 0.15, 0.28, 0.72], [0.38, 0.15, 0.28, 0.72], [0.73, 0.15, 0.25, 0.72]))
        m = np.abs(lmax).max() * 0.6
        frames = []
        for e in grid:
            for ax in (a0, a1, a2):
                ax.cla()
            keep = [r for r in regions if r["r"] >= e]
            a0.pcolormesh(xs, ys, lmax, cmap="coolwarm", vmin=-m, vmax=m, shading="auto")
            a0.contour(xs, ys, lmax, levels=[0], colors="k", linewidths=0.6)
            a0.plot(*np.array([r["c"] for r in keep]).T, "*", ms=13, color="black", mec="white", mew=0.8)
            a0.set(xlabel="$a^*$", ylabel="$b^*$")
            a0.set_title(r"$\lambda_{\max}$ and peaks with $r_j \geq \eta$")
            a1.scatter(P[:, 0], P[:, 1], s=2, color="#d5d5d5", alpha=0.5, linewidths=0)
            final = e == grid[-1]
            for r in keep:
                col = (STAGE[crop][[s["label"] for s in info["stages"]].index(r["label"])]
                       if final else cmap[rank[r["label"]] % 20])
                a1.contourf(xs, ys, (labels == r["label"]).astype(float), levels=[0.5, 1.5],
                            colors=[col], alpha=0.75)
                if not final:
                    a1.plot(*r["c"], "*", ms=12, color=col, mec="black", mew=0.6)
            if final:
                stars(a1, traj, OFFS[crop], size=15)
            a1.set(xlim=a0.get_xlim(), ylim=a0.get_ylim(), xlabel="$a^*$")
            a1.set_title(f"Chromatic stages, $K$ = {len(keep)}", color=RED if final else "black")
            e_axis = np.linspace(0.05, stop, 400)
            a2.step(e_axis, [(r_all >= x).sum() for x in e_axis], color=GRAY, lw=1.3)
            a2.plot(e, len(keep), "o", ms=11, color=RED)
            a2.annotate(f"$\\eta$ = {e:.2f}\n$K$ = {len(keep)}", (0.95, 0.95), xycoords="axes fraction",
                        ha="right", va="top", fontsize=17, color=RED)
            a2.set(xlabel=r"Density threshold $\eta$", ylim=(0, (r_all >= 0.05).sum() + 1.5),
                   yticks=range(0, 16, 3))
            a2.set_title("Number of stages $K$")
            frames.append(grab(fig))
        plt.close(fig)
        save_gif(f"eta_{crop}", frames, fps=6, hold=3)


# ---------------------------------------------------------------- temporal ordering
def order(args):
    cfg, P, t, _, traj = setup("strawberry")
    info, rng = traj.info, np.random.default_rng(1)
    lab = info["point_labels"]
    cols, stages = STAGE["strawberry"], info["stages"]
    jit = rng.uniform(-0.3, 0.3, len(P))
    fig = plt.figure(figsize=(12, 4.4), dpi=85)
    a0, a1 = fig.add_axes([0.06, 0.15, 0.37, 0.73]), fig.add_axes([0.52, 0.15, 0.46, 0.73])
    end = t.max()
    frames = []
    for now in list(np.linspace(0, end, 60)) + [end + 1] * 1:
        a0.cla()
        a1.cla()
        final = now > end
        past = t <= now
        a0.scatter(P[past, 0], P[past, 1], s=5, color="#cfcfcf", linewidths=0)
        a0.set(xlim=LIMS["strawberry"][0], ylim=LIMS["strawberry"][1], xlabel="$a^*$", ylabel="$b^*$")
        for k, s in enumerate(stages):
            inside = lab == s["label"]
            a0.contour(info["xs"], info["ys"], (info["labels"] == s["label"]).astype(float),
                       levels=[0.5], colors=[cols[k]], linewidths=1.4)
            a0.scatter(P[inside & past, 0], P[inside & past, 1], s=9, color=cols[k], linewidths=0)
            a1.scatter(t[inside & past], 2 - k + jit[inside & past], s=13, color=cols[k], alpha=0.55,
                       linewidths=0)
            if final:
                a1.plot([s["median"]] * 2, [2 - k - 0.4, 2 - k + 0.4], color="black", lw=2.6)
                a1.text(s["median"] + 4, 2 - k, f"$m_{k + 1}$ = {s['median']:.0f} h", va="center",
                        fontsize=13, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        fresh = past & (t > now - 6)
        if not final:
            a0.scatter(P[fresh, 0], P[fresh, 1], s=26, c=lab2rgb(P[fresh]), edgecolors="black",
                       linewidths=0.4, zorder=5)
            a1.axvline(now, color=GRAY, lw=1)
        else:
            a0.plot(traj.C[:, 0], traj.C[:, 1], "-", color=DARK, lw=1.6)
            stars(a0, traj, OFFS["strawberry"])
            for k, T in enumerate(traj.T):
                x0, x1, y = stages[k]["median"], stages[k + 1]["median"], 1.5 - k
                a1.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="->", color=RED, lw=2))
                a1.text(x1 + 6, y, f"$T_{k + 1}$ = {T:.0f} h", color=RED, va="center", fontsize=15)
        a0.set_title(f"Photos taken up to $t$ = {min(now, end):.0f} h")
        a1.set(xlim=(-5, end + 5), ylim=(-0.6, 2.85), yticks=[2, 1, 0],
               yticklabels=["$C_1$", "$C_2$", "$C_3$"], xlabel="Capture time since the first photo (h)")
        a1.set_title("Capture times inside each stage")
        frames.append(grab(fig))
    plt.close(fig)
    save_gif("order", frames, fps=10, hold=4)


# ---------------------------------------------------------------- demo on a greenhouse photo
DEMO = {}


def detect(args):
    """Photo, masks, crops and chromaticities of the demo, segmented once per run."""
    if DEMO:
        return DEMO["out"]
    cfg = setup("strawberry")[0]["segmentation"]
    sam = Sam3Segmenter(args.sam3, cfg["sam3_prompt"], cfg["sam3_conf"], cfg["sam3_iou"])
    crops = sam(args.plant)
    res = sam.predictor(source=str(args.plant))[0]
    order_ = np.argsort(res.boxes.data.cpu().numpy()[:, 1])
    W, H = 900, 675
    masks = [cv2.resize(res.masks.data[i].cpu().numpy().astype(np.uint8), (W, H),
                        interpolation=cv2.INTER_AREA) > 0 for i in order_
             if res.masks.data[i].sum() >= cfg["min_pixels"]]
    img = cv2.resize(cv2.cvtColor(cv2.imread(str(args.plant)), cv2.COLOR_BGR2RGB), (W, H),
                     interpolation=cv2.INTER_AREA)
    q = [chromatic_representation(c, background_mask(c)) for c in crops]
    thumbs = np.empty(len(crops), dtype=object)
    for k, c in enumerate(crops):
        alpha = (background_mask(c) * 255).astype(np.uint8)
        rgba = np.dstack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB), alpha])
        s = 90 / max(c.shape[:2])
        thumbs[k] = cv2.resize(rgba, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    DEMO["out"] = img, np.array(masks), thumbs, np.array(q)
    return DEMO["out"]


def batch(args):
    cfg, _, _, _, traj = setup("strawberry")
    img, masks, crops, q = detect(args)
    est = [traj.remaining_time(x) for x in q]
    taus, seg = np.array([e[0] for e in est]), np.array([e[1] for e in est])
    return cfg, traj, crops, taus, seg, harvest_window(taus, cfg["window"]["W"], cfg["window"]["step"])


def segmentation(args):
    img, masks, crops, q = detect(args)
    prompt = setup("strawberry")[0]["segmentation"]["sam3_prompt"]
    n, cols = len(crops), 14
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(9, 6.75 * 0.86 + 0.62 * rows + 0.5), dpi=90)
    H = fig.get_figheight()
    top = img[: int(675 * 0.98)]
    a0 = fig.add_axes([0, (0.62 * rows) / H, 1, 1 - (0.62 * rows + 0.5) / H])
    a1 = fig.add_axes([0.01, 0, 0.98, (0.62 * rows) / H])
    title = fig.text(0.015, 1 - 0.27 / H, "", va="center", fontsize=15)
    frames = []

    def draw(k, text):
        a0.cla()
        a1.cla()
        out = img.astype(float) * (1.0 if k == 0 else 0.3) + (0 if k == 0 else 12)
        if k:
            on = masks[:k].any(0)
            out[on] = img[on]
        a0.imshow(out.astype(np.uint8), aspect="auto")
        if k:
            a0.contour(masks[k - 1].astype(float), levels=[0.5], colors="white", linewidths=2)
        for j in range(k):
            c, r = j % cols, j // cols
            th = crops[j]
            h, w = th.shape[0] / 100, th.shape[1] / 100
            a1.imshow(th, extent=(c + 0.5 - w / 2, c + 0.5 + w / 2, -r - 0.5 - h / 2, -r - 0.5 + h / 2))
        a1.set(xlim=(0, cols), ylim=(-rows, 0))
        a1.set_aspect("equal")
        a0.axis("off")
        a1.axis("off")
        title.set_text(text)
        frames.append(grab(fig))

    del top
    for i in range(0, len(prompt) + 1, 3):
        draw(0, f"Text prompt  “{prompt[:i]}”")
    draw(0, f"Text prompt  “{prompt}”")
    for k in range(1, n + 1):
        draw(k, f"Text prompt  “{prompt}”      {k} fruits")
    plt.close(fig)
    save_gif("segmentation", frames, fps=6, hold=3)


def window(args):
    cfg, traj, crops, taus, seg, hw = batch(args)
    W, cand = cfg["window"]["W"], hw["candidates"]
    pct = composition(taus, seg, traj.K, hw)
    names = ["segment 1", "segment 2", "ripe", "overripe"]
    cols = ["#9CCC65", "#2E7D32", RED, BROWN]
    fig = plt.figure(figsize=(11.5, 5.9), dpi=85)
    a0, a1 = fig.add_axes([0.07, 0.53, 0.91, 0.41]), fig.add_axes([0.07, 0.1, 0.91, 0.27])
    x_hi = cand[-1] + 6
    bins, level = {}, np.zeros(len(taus))
    for i in np.argsort(taus):
        b = int(taus[i] // 9)
        level[i] = bins.get(b, 0)
        bins[b] = level[i] + 1
    top = level.max() + 1
    frames, seen = [], 0
    i_star = int(np.argmax(hw["B"]))
    path = [(d, False) for d in np.arange(0, cand[-1] + 1, 4)] + [(hw["d_star"], True)]
    for d, final in path:
        a0.cla()
        a1.cla()
        inside = np.abs(taus - d) <= W / 2
        a0.axvspan(d - W / 2, d + W / 2, color=RED, alpha=0.14, lw=0)
        a0.axvline(d, color=RED, lw=1, ls="--")
        for i, th in enumerate(crops):
            hgt = 0.92
            wid = hgt / top * (x_hi + 18) * (fig.get_figheight() * 0.43) / (fig.get_figwidth() * 0.91)
            h, w = th.shape[0] / 90 * hgt, th.shape[1] / 90 * wid
            xc = 9 * (taus[i] // 9) + 4.5 if taus[i] >= 0 else taus[i]
            a0.imshow(th, extent=(xc - w / 2, xc + w / 2, level[i] + 0.5 - h / 2, level[i] + 0.5 + h / 2),
                      aspect="auto", alpha=1.0 if inside[i] else 0.45, zorder=4)
        a0.set(xlim=(-18, x_hi), ylim=(0, top * 1.02), yticks=[],
               xlabel=r"Remaining ripening time $\tau$ of each fruit (h)")
        a0.spines["left"].set_visible(False)
        a0.set_title((f"Recommended harvest time $d^\\star$ = {d:.0f} h, " if final else
                      f"Candidate harvest time $d$ = {d:.0f} h, ")
                     + f"{inside.sum()} of {len(taus)} fruits ripe", color=RED if final else "black")
        seen = len(cand) if final else max(seen, int(np.sum(cand <= d)))
        base = np.zeros(seen)
        for k, (nm, c) in enumerate(zip(names, cols)):
            a1.bar(cand[:seen], pct[k, :seen], bottom=base, width=10.4, color=c, label=nm)
            base += pct[k, :seen]
        if final:
            a1.bar([hw["d_star"]], [100], width=10.4, facecolor="none", edgecolor="black", lw=2.5)
            a1.text(hw["d_star"], 104, f"{pct[2, i_star]:.1f}% ripe", ha="center", fontsize=13)
        a1.set(xlim=(-18, x_hi), ylim=(0, 122), yticks=[0, 50, 100], ylabel="% of fruits",
               xlabel="Candidate harvest time (h)")
        a1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.17), ncol=4, fontsize=11, frameon=False,
                  columnspacing=1.2, handlelength=1)
        frames.append(grab(fig))
    plt.close(fig)
    save_gif("window", frames, fps=8, hold=4)
    print(f"  {len(taus)} fruits, d* = {hw['d_star']:.0f} h, {hw['n_ripe']} ripe, "
          f"window {hw['start']:.0f} to {hw['end']:.0f}")


def llm(args):
    cfg, traj, _, taus, seg, hw = batch(args)
    text = recommend(taus, seg, hw, traj.K, cfg["crop"], cfg["unit"], cfg["llm"]["model"],
                     cfg["llm"]["url"], cfg["llm"]["seed"])
    (Path(__file__).parent / "llm_example.txt").write_text(text + "\n")
    print(text)
    n, half = len(taus), cfg["window"]["W"] / 2
    now = int((taus <= half).sum())
    facts = [("Fruits in the batch", f"{n}"), ("Ready now", f"{now} ({now / n * 100:.1f}%)")]
    facts += [(f"In transit, stage {k + 1}", f"{c} ({c / n * 100:.1f}%)") for k, c in
              enumerate(int(((taus > half) & (seg == k)).sum()) for k in range(traj.K - 1))]
    facts += [("Recommended time $d^\\star$", f"{hw['d_star']:.0f} h"),
              ("Harvest window", f"{hw['start']:.0f} to {hw['end']:.0f} h"),
              ("Ripe at $d^\\star$", f"{hw['n_ripe']} ({hw['ripe_fraction'] * 100:.1f}%)")]
    lines = []
    for p in text.split("\n"):
        lines += textwrap.wrap(p, 92) if p.strip() else [""]
    words = [(li, w) for li, line in enumerate(lines) for w in line.split()]
    fig = plt.figure(figsize=(12.6, max(4.2, 0.262 * len(lines) + 1.15)), dpi=85)
    H = fig.get_figheight()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 12.6), ylim=(0, H))
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.15, 0.15), 3.95, H - 0.3, fc="#F1F8E9", ec="#7CB342", lw=1.5))
    ax.add_patch(plt.Rectangle((4.35, 0.15), 8.1, H - 0.3, fc="#FAFAFA", ec=GRAY, lw=1.5))
    ax.text(0.35, H - 0.5, "Computed by HARVEST", fontsize=15, weight="bold")
    ax.text(4.55, H - 0.5, f"Written by {cfg['llm']['model']}, offline", fontsize=15, weight="bold")
    for k, (a, b) in enumerate(facts):
        ax.text(0.35, H - 1.05 - 0.42 * k, a, fontsize=12.5)
        ax.text(3.95, H - 1.05 - 0.42 * k, b, fontsize=12.5, ha="right", color=RED, weight="bold")
    frames, x, last = [grab(fig)], 4.55, 0
    rend = fig.canvas.get_renderer()
    space = 0.062
    for j, (li, w) in enumerate(words):
        if li != last:
            x, last = 4.55, li
        num = bool(re.search(r"\d", w))
        tx = ax.text(x, H - 0.98 - 0.262 * li, w, fontsize=12.5, color=RED if num else "black",
                     weight="bold" if num else "normal")
        x += tx.get_window_extent(rend).width / fig.dpi + space
        if j % 3 == 2 or j == len(words) - 1:
            frames.append(grab(fig))
    plt.close(fig)
    save_gif("llm", frames, fps=11, hold=6)


ALL = dict(tracking=tracking, density=density, bandwidth=bandwidth, eta=eta, order=order,
           segmentation=segmentation, window=window, llm=llm)
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=list(ALL))
    ap.add_argument("--series", help="folder with the photos of the tracked fruits")
    ap.add_argument("--plant", help="greenhouse photo of the demo")
    ap.add_argument("--sam3", help="SAM3 checkpoint")
    args = ap.parse_args()
    for name in args.names:
        ALL[name](args)
