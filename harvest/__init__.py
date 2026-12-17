"""HARVEST: Harvest Assistant via Ripening Visual Estimation of Stage Timing."""
from pathlib import Path

import numpy as np
import yaml

from .density import density_map, select_bandwidth
from .segmentation import Sam3Segmenter, background_mask, chromatic_representation, point_from_image
from .trajectory import Trajectory, build_trajectory
from .window import composition, harvest_window, validation_errors

ROOT = Path(__file__).resolve().parent.parent


def load_config(crop):
    """Settings of Table 1 for 'strawberry' or 'avocado'."""
    with open(ROOT / "configs" / f"{crop}.yaml") as f:
        return yaml.safe_load(f)


def load_points(crop, split):
    """Chromatic representations, capture times and sample ids of a split
    ('reference' or 'validation') from data/<crop>/."""
    folder = ROOT / "data" / crop
    return (np.load(folder / f"{split}_points.npy"), np.load(folder / f"{split}_times.npy"),
            np.load(folder / f"{split}_ids.npy"))
