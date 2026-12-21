"""WAS-R: artistic text on posters, cards, covers, logos, products and signs.

    python -m benchmark.was_r --raw raw/was/WAS-R --split test --out bench
    python -m benchmark.was_r --raw raw/was/WAS-R --split validation --exclude benchmark/overlap/was_r.txt --out bench

--raw holds images.zip, binary_mask_label.zip, mask_label.zip and ocr_label.zip from the folder WAS-R of
huggingface.co/datasets/yzlii/WAS (linked from github.com/xdxie/WAS_WordArt-Segmentation).
The test split is the folder "validation" of the archives, which is the test set of the paper (3,000 images). The
validation split is 300 images of the folder "training", drawn after leaving out the images listed in --exclude.
A pixel is text where binary_mask_label is above 127, so text effects (shadow, glow, 3D) are background. The boxes
are the bounding rectangles of the words of mask_label, which gives every word its own grey value; the word quads
of ocr_label miss words in about half of the images and are kept as gt_boxes_ocr_label with their texts.
The labels follow the picture as it is displayed. An image with an EXIF orientation is therefore stored as its
displayed pixels, as PNG and without the tag, and image_original names the file it comes from.
"""

import json
import os
import zipfile
from io import BytesIO

import numpy as np
from PIL import ImageOps

from glyphpeel.data import SplitWriter

from .common import arguments, draw_validation, finish, members, open_image, poly_to_box, to_gray

PART = {"test": "validation", "validation": "training"}
VALIDATION_SIZE = 300
MIN_WORD_PIXELS = 4


def exif_orientation(image):
    try:
        return int(image.getexif().get(0x0112, 1))
    except Exception:  # an EXIF block that cannot be read
        return None


def word_boxes(instances):
    boxes = []
    for value in np.unique(instances):
        if value == 0:
            continue
        ys, xs = np.nonzero(instances == value)
        if len(xs) >= MIN_WORD_PIXELS:
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
    return boxes


def build(raw, split, out, exclude=None):
    part = PART[split]
    zi, zb, zm, zo = (
        zipfile.ZipFile(os.path.join(raw, name + ".zip"))
        for name in ("images", "binary_mask_label", "mask_label", "ocr_label")
    )
    ids = sorted(members(zi, f"images/{part}/", ".jpg"))
    if split == "validation":
        ids = draw_validation(ids, exclude, VALIDATION_SIZE)
    ocr_files = set(zo.namelist())
    w, notes = SplitWriter(out, "was_r", split), []
    for k in ids:
        member = f"images/{part}/{k}.jpg"
        name, data, original = k + ".jpg", zi.read(member), {}
        image = open_image(data)
        if exif_orientation(image) not in (1, None):
            image, buffer = ImageOps.exif_transpose(image).convert("RGB"), BytesIO()
            image.save(buffer, "PNG")
            name, data, original = k + ".png", buffer.getvalue(), {"image_original": member}
        W, H = image.size
        binary = to_gray(np.array(open_image(zb.read(f"binary_mask_label/{part}/{k}.png"))))
        if binary.shape != (H, W):
            notes.append(f"{k}: mask size {binary.shape[::-1]} != image size {(W, H)}; skipped")
            continue
        ocr_boxes, ocr_texts = [], []
        ocr_file = f"ocr_label/{part}/{k}.json"
        ocr = json.loads(zo.read(ocr_file)) if ocr_file in ocr_files else {}
        for key in sorted(ocr):
            quad = ocr[key]["bbox"]
            box = poly_to_box(quad[0::2], quad[1::2], W, H)
            if box is not None:
                ocr_boxes.append(box)
                ocr_texts.append(ocr[key].get("text", ""))
        instances = to_gray(np.array(open_image(zm.read(f"mask_label/{part}/{k}_mask.png"))))
        if instances.shape == (H, W):
            boxes = word_boxes(instances)
        else:
            notes.append(f"{k}: word mask size {instances.shape[::-1]} != image size {(W, H)}; boxes from ocr_label")
            boxes = ocr_boxes
        w.add(
            k,
            name,
            data,
            binary > 127,
            gt_boxes=boxes,
            gt_boxes_ocr_label=ocr_boxes,
            gt_boxes_ocr_label_texts=ocr_texts,
            **original,
        )
    finish(w, notes)


if __name__ == "__main__":
    a = arguments(__doc__, drawn=True)
    build(a.raw, a.split, a.out, a.exclude)
