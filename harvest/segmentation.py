"""Fruit Segmentation (Sec. 2.1) and chromatic representation (Sec. 2.2.1)."""
import cv2
import numpy as np


def background_mask(img_bgr, theta_w=200, theta_s=30):
    """Fruit mask of an image with a white background: Eq. (1), then the largest blob."""
    mx = img_bgr.max(axis=2).astype(np.int16)
    mn = img_bgr.min(axis=2).astype(np.int16)
    mask = ~((mx > theta_w) & ((mx - mn) < theta_s))
    if mask.any():
        n, labels = cv2.connectedComponents(mask.astype(np.uint8))
        if n > 2:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == int(sizes.argmax())
    return mask


def chromatic_representation(img_bgr, mask):
    """Mean (a*, b*) over the fruit mask, Eq. (2). OpenCV 8-bit Lab, D65."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(float)
    return float(lab[..., 1][mask].mean() - 128.0), float(lab[..., 2][mask].mean() - 128.0)


def point_from_image(path, theta_w=200, theta_s=30, min_pixels=200):
    """(a*, b*) of a single-fruit image, or None if unreadable or the mask is too small."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    mask = background_mask(img, theta_w, theta_s)
    if mask.sum() < min_pixels:
        return None
    return chromatic_representation(img, mask)


class Sam3Segmenter:
    """Text-prompted SAM3 (Ultralytics). Each call returns one crop per fruit on a white
    background, sorted by the y1 coordinate of its box, ready for point_from_image."""

    def __init__(self, checkpoint, prompt, conf=0.15, iou=0.70, imgsz=1008, device=None,
                 min_pixels=200, pad=0.05):
        import torch
        from ultralytics.models.sam.predict import SAM3SemanticPredictor
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.predictor = SAM3SemanticPredictor(overrides=dict(
            model=str(checkpoint), conf=conf, iou=iou, imgsz=imgsz, device=device,
            save=False, verbose=False))
        self.predictor.set_prompts(dict(text=[prompt]))
        self.min_pixels, self.pad = min_pixels, pad

    def __call__(self, image_path):
        img = cv2.imread(str(image_path))
        result = self.predictor(source=str(image_path))[0]
        if img is None or result.masks is None:
            return []
        boxes = result.boxes.data.cpu().numpy()
        crops = []
        for i in np.argsort(boxes[:, 1]):
            x0, y0, x1, y1 = (int(v) for v in boxes[i, :4])
            p = int(self.pad * max(x1 - x0, y1 - y0))
            xa, ya = max(0, x0 - p), max(0, y0 - p)
            xb, yb = min(img.shape[1], x1 + p), min(img.shape[0], y1 + p)
            mask = result.masks.data[i][ya:yb, xa:xb].cpu().numpy().astype(bool)
            if mask.sum() < self.min_pixels:
                continue
            crop = img[ya:yb, xa:xb].copy()
            crop[~mask] = 255
            crops.append(crop)
        return crops
