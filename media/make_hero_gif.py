"""Hero animation of the README: one strawberry ripening, its point in the CIELAB chromatic
plane, and the remaining ripening time forecast from its first photo.

    python media/make_hero_gif.py <folder with st51_hXXXX.jpg>
"""
import re
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harvest import Trajectory, harvest_window, load_points, point_from_image  # noqa: E402

for ttf in Path("/usr/share/fonts/truetype/cmu").glob("cmun*.ttf"):
    matplotlib.font_manager.fontManager.addfont(str(ttf))
plt.rcParams.update({"font.family": ["CMU Serif", "serif"], "mathtext.fontset": "cm", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})

FRUIT = "st51"
DT, HOLD, FPS = 2, 24, 14
RED, GREEN, GRAY, DARK = "#D32F2F", "#2E7D32", "#9e9e9e", "#424242"

# Draft: trajectory of Table 2
traj = Trajectory(np.array([[-11.16, 46.93], [-8.22, 39.11], [46.05, 25.77]]),
                  np.array([31.0, 142.5]), "h")
W, STEP = 33, 12


def lab2rgb(a, b, L=58.0):
    lab = np.dstack([np.full(len(a), L), a, b]).astype(np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[0], 0, 1)


files = sorted(Path(sys.argv[1]).glob(f"{FRUIT}_h*.jpg"))
t_cap = np.array([int(re.search(r"_h(\d+)", f.name).group(1)) for f in files])
q_cap = np.array([point_from_image(f) for f in files])
photos = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files]
tau_obs = np.array([traj.remaining_time(q)[0] for q in q_cap])
tau0 = tau_obs[0]
hw = harvest_window([tau0], W, STEP)
P = load_points("strawberry", "reference")[0]
P_rgb = lab2rgb(P[:, 0], P[:, 1])

side = max(max(p.shape[:2]) for p in photos) + 20
canvas = np.full((side, side, 3), 255, np.uint8)

fig = plt.figure(figsize=(12.6, 4.6), dpi=90)
ax_img = fig.add_axes([0.01, 0.17, 0.2, 0.66])
ax_lab = fig.add_axes([0.27, 0.15, 0.33, 0.72])
ax_tau = fig.add_axes([0.68, 0.15, 0.3, 0.72])

frames = []
times = list(np.arange(0, t_cap[-1] + DT, DT)) + [t_cap[-1]] * HOLD
for t in times:
    i = int(np.searchsorted(t_cap, t, side="right") - 1)
    for ax in (ax_img, ax_lab, ax_tau):
        ax.cla()

    # Input photo, at its true scale so the growth of the fruit shows
    img = canvas.copy()
    ph = photos[i]
    y0, x0 = (side - ph.shape[0]) // 2, (side - ph.shape[1]) // 2
    img[y0:y0 + ph.shape[0], x0:x0 + ph.shape[1]] = ph
    ax_img.imshow(img)
    ax_img.axis("off")
    ax_img.set_title(f"Photo at t = {t_cap[i]} h", fontsize=13)
    ax_img.text(0.5, -0.1, f"$(\\bar a, \\bar b)$ = ({q_cap[i, 0]:.1f}, {q_cap[i, 1]:.1f})",
                transform=ax_img.transAxes, ha="center", fontsize=12)
    ax_img.add_patch(plt.Circle((0.5, -0.24), 0.05, transform=ax_img.transAxes, clip_on=False,
                                color=lab2rgb(q_cap[i:i + 1, 0], q_cap[i:i + 1, 1])[0]))

    # CIELAB chromatic plane
    ax_lab.scatter(P[:, 0], P[:, 1], s=3, c=P_rgb, alpha=0.35, linewidths=0)
    ax_lab.plot(traj.C[:, 0], traj.C[:, 1], "-", color=DARK, lw=1.6)
    for k, c in enumerate(traj.C, start=1):
        ax_lab.plot(*c, "*", ms=17, color=DARK, mec="white", mew=1)
        ax_lab.annotate(f"$C_{k}$", c, xytext=(7, 7) if k < 3 else (-4, -18),
                        textcoords="offset points", fontsize=13, color=DARK)
    mid = traj.C[1:] / 2 + traj.C[:-1] / 2
    ax_lab.text(*mid[1] + [0, 2.5], f"$T_2$ = {traj.T[1]:.1f} h", ha="center", fontsize=11,
                color=DARK, rotation=-14)
    ax_lab.plot(q_cap[:i + 1, 0], q_cap[:i + 1, 1], "-", color=RED, lw=0.9, alpha=0.6)
    ax_lab.plot(*q_cap[i], "*", ms=16, color=RED, mec="black", mew=0.6, label="observed")
    ax_lab.plot(*traj.position(tau0 - t_cap[i]), "*", ms=16, color="white", mec=RED, mew=1.6,
                label="forecast from the first photo")
    ax_lab.set(xlim=(-25, 60), ylim=(8, 62), xlabel="$a^*$", ylabel="$b^*$")
    ax_lab.set_aspect("equal")
    ax_lab.legend(loc="lower left", fontsize=10, frameon=False)
    ax_lab.set_title("CIELAB chromatic plane", fontsize=13)

    # Remaining ripening time
    ax_tau.axvspan(hw["start"], hw["end"], color=RED, alpha=0.13, lw=0)
    ax_tau.axvline(hw["d_star"], color=RED, lw=1, ls="--")
    ax_tau.text(hw["end"] + 3, 150, f"$d^\\star$ = {hw['d_star']:.0f} h", color=RED, fontsize=11)
    ax_tau.text(hw["start"] - 3, -22, "harvest window", color=RED, ha="right", fontsize=10)
    ax_tau.axhline(0, color=GRAY, lw=0.8)
    ax_tau.plot([0, t_cap[-1]], [tau0, tau0 - t_cap[-1]], "--", color=DARK, lw=1.2,
                label=f"forecast, $\\tau(q_0)$ = {tau0:.1f} h")
    ax_tau.plot(t_cap[:i + 1], tau_obs[:i + 1], "o", ms=3, color=RED, label="observed $\\tau(q_t)$")
    ax_tau.axvline(t_cap[i], color=GRAY, lw=0.8)
    ax_tau.set(xlim=(0, 260), ylim=(-100, 190), xlabel="Time since the first photo (h)",
               ylabel="Remaining ripening time (h)")
    ax_tau.legend(loc="lower left", fontsize=10, frameon=False)
    ax_tau.set_title("Remaining ripening time $\\tau$", fontsize=13)

    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))

out = ROOT / "media" / "hero.gif"
picks = frames[::max(1, len(frames) // 8)]
montage = Image.new("RGB", (frames[0].width, frames[0].height * len(picks)))
for k, f in enumerate(picks):
    montage.paste(f, (0, k * f.height))
pal = montage.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 / FPS), loop=0, optimize=True)
print(f"{out} {out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames, tau0 = {tau0:.1f} h, "
      f"d* = {hw['d_star']:.0f} h")
