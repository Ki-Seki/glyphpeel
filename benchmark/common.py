"""Helpers shared by the builders: label images, boxes, archives, the validation draw, annotation exports and the
command line. Not a command itself."""

import argparse
import json
import math
import os
import random
from io import BytesIO

import numpy as np
from PIL import Image

from glyphpeel.data import SPLITS

VALIDATION_SEED = 1


def open_image(data):
    return Image.open(BytesIO(data))


def require(ok, image_id, problem):
    if not ok:
        raise ValueError(f"{image_id}: {problem}")


def to_gray(a):
    """A label image as one channel: the maximum of its colour channels."""
    if a.ndim == 3:
        return a[..., :3].max(axis=2) if a.shape[2] >= 3 else a[..., 0]
    return a


def poly_to_box(xs, ys, W, H):
    """Bounding rectangle [x0, y0, x1, y1] of a polygon, clipped to the image; None when nothing of it is left."""
    x0, y0 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    x1, y1 = min(W, math.ceil(max(xs))), min(H, math.ceil(max(ys)))
    if x1 <= x0 or y1 <= y0:
        return None
    return [int(x0), int(y0), int(x1), int(y1)]


def members(z, prefix="", suffix=""):
    """{file name without folder and extension: member} for the files of a zip archive under prefix ending in suffix."""
    return {
        os.path.splitext(os.path.basename(n))[0]: n
        for n in z.namelist()
        if n.startswith(prefix) and n.endswith(suffix) and not n.endswith("/")
    }


def draw_validation(candidates, exclude, n):
    """Ids of a validation split: n candidates drawn with a fixed seed, after leaving out the ids listed in the file
    exclude (one per line), which are the candidates that show the same content as a test image."""
    with open(exclude) as f:
        left_out = set(f.read().split())
    pool = sorted(k for k in candidates if k not in left_out)
    return sorted(random.Random(VALIDATION_SEED).sample(pool, n))


def read_annotation(folder, image_id, W, H):
    """Annotation of one image as (text mask, not-scored mask, word boxes).

    The annotation tool exports <id>.png with 0 = background, 255 = text and 128 = not scored, and <id>.json with
    the state of the image and its word boxes [x0, y0, x1, y1] in image pixels."""
    with open(os.path.join(folder, image_id + ".json")) as f:
        meta = json.load(f)
    require(meta["status"] == "done", image_id, f"annotation state is {meta['status']!r}")
    a = np.asarray(Image.open(os.path.join(folder, image_id + ".png")))
    if a.ndim == 3:  # some exports are colour files with three equal channels
        require((a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all(), image_id, "annotation is not grey")
        a = a[..., 0]
    require(a.shape == (H, W), image_id, f"annotation size {a.shape[::-1]} != image size {(W, H)}")
    require(set(np.unique(a).tolist()) <= {0, 128, 255}, image_id, "annotation has values other than 0, 128, 255")
    boxes = []
    for x0, y0, x1, y1 in meta.get("boxes") or []:
        x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
        y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
        if x1 > x0 and y1 > y0:
            boxes.append([x0, y0, x1, y1])
    return a == 255, a == 128, boxes


def arguments(doc, drawn=False, configs=()):
    """Command line of a builder: --raw, --split and --out; --exclude where the validation split is drawn; the
    set to build where a module builds several."""
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    if configs:
        ap.add_argument("config", choices=configs)
    ap.add_argument("--raw", required=True, help="folder with the official downloads named in the module docstring")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--out", required=True, help="root folder; the split goes to OUT/<config>/<split>")
    if drawn:
        ap.add_argument("--exclude", help="validation: file with the candidate ids that overlap with the test split")
    a = ap.parse_args()
    if drawn and a.split == "validation" and not a.exclude:
        ap.error("--exclude is required for the validation split")
    return a


def finish(writer, notes=()):
    """Write the manifest of a split and print what was left out."""
    path = writer.close()
    for note in notes:
        print("note:", note)
    print(f"{path}: {len(writer.rows)} images")
