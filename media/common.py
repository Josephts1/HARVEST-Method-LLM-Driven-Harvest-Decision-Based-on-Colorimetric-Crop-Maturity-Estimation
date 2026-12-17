"""Shared style and helpers of the README figures and animations."""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "media"
sys.path.insert(0, str(ROOT))
from harvest import build_trajectory, load_config, load_points  # noqa: E402

for ttf in Path("/usr/share/fonts/truetype/cmu").glob("cmun*.ttf"):
    matplotlib.font_manager.fontManager.addfont(str(ttf))
plt.rcParams.update({"font.family": ["CMU Serif", "serif"], "mathtext.fontset": "cm",
                     "font.size": 13, "axes.titlesize": 15, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white"})

RED, GRAY, DARK, BROWN = "#D32F2F", "#9e9e9e", "#424242", "#795548"
STAGE = {"strawberry": ["#7CB342", "#2E7D32", "#D32F2F"], "avocado": ["#558B2F", "#4E342E"]}
UNIT = {"h": "h", "d": "days"}


def lab2rgb(P, L=58.0):
    """Display color of chromaticities, drawn at a fixed lightness."""
    P = np.atleast_2d(P)
    if not len(P):
        return np.zeros((0, 3))
    lab = np.dstack([np.full(len(P), L), P[:, 0], P[:, 1]]).astype(np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[0], 0, 1)


def setup(crop):
    """Config, reference set and ripening trajectory of a crop."""
    cfg = load_config(crop)
    P, t, ids = load_points(crop, "reference")
    traj = build_trajectory(P, t, cfg["density"]["h_star"], cfg["stages"]["eta"],
                            cfg["density"]["grid_nodes"], cfg["unit"])
    return cfg, P, t, ids, traj


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def save_gif(name, frames, fps=12, hold=2.5, colors=255):
    """One shared palette, so unchanged areas do not flicker and compress well."""
    picks = frames[::max(1, len(frames) // 8)] + [frames[-1]]
    montage = Image.new("RGB", (frames[0].width, frames[0].height * len(picks)))
    for k, f in enumerate(picks):
        montage.paste(f, (0, k * f.height))
    # rare colors (fruits, stage colors) get as much weight as the background
    px, n = np.unique(np.asarray(montage).reshape(-1, 3) & 0xFC, axis=0, return_counts=True)
    px = np.vstack([np.repeat(px, np.minimum(n, 10), axis=0), [[255, 255, 255]] * 20])
    px = px[:len(px) // 500 * 500].reshape(-1, 500, 3)
    pal = Image.fromarray(px.astype(np.uint8)).quantize(colors, Image.Quantize.MEDIANCUT, kmeans=2)
    table = pal.getpalette()
    k = int(np.argmin(np.abs(np.array(table).reshape(-1, 3) - 255).sum(1)))
    table[3 * k:3 * k + 3] = [255, 255, 255]
    pal.putpalette(table)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    ms = [int(1000 / fps)] * (len(q) - 1) + [int(hold * 1000)]
    out = MEDIA / f"{name}.gif"
    q[0].save(out, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True)
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB, {len(q)} frames, {q[0].size}")
