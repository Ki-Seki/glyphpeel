"""HierText with the stroke masks of the Hi-SAM authors.

    python -m benchmark.hiertext --raw raw/hiertext --split test --out bench
    python -m benchmark.hiertext --raw raw/hiertext --split validation --exclude benchmark/overlap/hiertext.txt --out bench

--raw holds, with <part> = test or validation (the official splits of HierText):
    <part>.tgz         images          s3://open-images-dataset/ocr/, as the HierText repository describes
    <part>.jsonl.gz    annotations     github.com/google-research-datasets/hiertext, folder gt
    <part>_gt.zip      stroke masks    huggingface.co/datasets/myye/Hi-SAM_HierText_pixel
The test split is every official test image that has a stroke mask. The validation split is 150 images of the
official validation split, drawn after leaving out the images listed in --exclude.
A pixel is text where the stroke mask is above 127. The boxes are the bounding rectangles of all word polygons,
legible or not; gt_box_texts and gt_box_legible hold what HierText says about each word.
"""

import gzip
import json
import os
import tarfile
import zipfile

import numpy as np

from glyphpeel.data import SplitWriter

from .common import arguments, draw_validation, finish, members, open_image, poly_to_box, to_gray

VALIDATION_SIZE = 150


def tar_images(path, part):
    """(image id, file object) of every image of the archive, in the archive's order."""
    with tarfile.open(path) as t:
        for m in t:
            if m.isfile() and m.name.startswith(part + "/") and m.name.endswith(".jpg"):
                yield os.path.basename(m.name)[:-4], t.extractfile(m)


def words(annotation, W, H):
    boxes, texts, legible = [], [], []
    for paragraph in annotation["paragraphs"]:
        for line in paragraph["lines"]:
            for word in line["words"]:
                box = poly_to_box([v[0] for v in word["vertices"]], [v[1] for v in word["vertices"]], W, H)
                if box is not None:
                    boxes.append(box)
                    texts.append(word["text"])
                    legible.append(bool(word["legible"]))
    return boxes, texts, legible


def build(raw, split, out, exclude=None):
    with gzip.open(os.path.join(raw, split + ".jsonl.gz")) as f:
        annotations = {a["image_id"]: a for a in json.load(f)["annotations"]}
    masks = zipfile.ZipFile(os.path.join(raw, split + "_gt.zip"))
    mask_files = members(masks, split + "_gt/", ".png")
    tgz = os.path.join(raw, split + ".tgz")
    images = {k for k, _ in tar_images(tgz, split)}
    ids = sorted(k for k in mask_files if k in images and k in annotations)
    notes = [f"{k}: stroke mask without image or annotation; skipped" for k in sorted(set(mask_files) - set(ids))]
    if split == "validation":
        ids = draw_validation(ids, exclude, VALIDATION_SIZE)
    wanted, w = set(ids), SplitWriter(out, "hiertext", split)
    for k, f in tar_images(tgz, split):
        if k not in wanted:
            continue
        data = f.read()
        W, H = open_image(data).size
        g = to_gray(np.array(open_image(masks.read(mask_files[k]))))
        if g.shape != (H, W):
            notes.append(f"{k}: mask size {g.shape[::-1]} != image size {(W, H)}; skipped")
            continue
        boxes, texts, legible = words(annotations[k], W, H)
        w.add(k, k + ".jpg", data, g > 127, gt_boxes=boxes, gt_box_texts=texts, gt_box_legible=legible)
    w.rows.sort(key=lambda r: r["id"])
    finish(w, notes)


if __name__ == "__main__":
    a = arguments(__doc__, drawn=True)
    build(a.raw, a.split, a.out, a.exclude)
