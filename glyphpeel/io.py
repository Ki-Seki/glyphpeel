"""Files shared by every part of the package: manifests, masks and probability maps.

A manifest is a JSON-lines file with one image per line:
    {"id": ..., "image": path, "width": W, "height": H,
     "boxes": [[x0, y0, x1, y1], ...],            text boxes (teacher pipeline)
     "gt_mask": path, "gt_ignore": path,           ground truth and pixels that are not scored (evaluation)
     "gt_boxes": [[x0, y0, x1, y1], ...]}          word boxes of the ground truth (word miss rate)
Masks are 8-bit PNG files with 255 = text. Probability maps are 8-bit PNG files holding p x 255.
A file written for an image is named after its id, with "/" replaced by "__".
"""

import json
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # posters and scans are larger than PIL's default limit


def read_manifest(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def file_name(image_id):
    return image_id.replace("/", "__") + ".png"


def load_mask(path, shape=None):
    """Binary mask from an image file, or None if the file does not exist. shape = (H, W) resizes with nearest."""
    if not os.path.exists(path):
        return None
    a = np.asarray(Image.open(path))
    a = (a[..., 0] if a.ndim == 3 else a) > 127
    if shape is not None and a.shape != shape:
        a = np.asarray(Image.fromarray(a).resize(shape[::-1], Image.NEAREST))
    return a


def load_prob(path, shape=None):
    """Probability map as uint8 (p x 255). shape = (H, W) resizes with bilinear interpolation."""
    a = Image.open(path).convert("L")
    if shape is not None and a.size != shape[::-1]:
        a = a.resize(shape[::-1], Image.BILINEAR)
    return np.asarray(a)


def save_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)
