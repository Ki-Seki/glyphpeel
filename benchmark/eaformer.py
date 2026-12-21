"""COCO-TS and MLT-S with the masks re-annotated by the EAFormer authors.

    python -m benchmark.eaformer coco_ts --raw raw/eaformer --split test --out bench
    python -m benchmark.eaformer mlt_s --raw raw/eaformer --split validation --out bench

--raw holds
    COCO_TS/, MLT_S/     huggingface.co/datasets/HaiyangYu/TextSegmentation; used are COCO_TS/{images,label}_*
                         and MLT_S/{validation,training}_{images_new,labels_reann}
    cocotext.v2.zip      COCO-Text 2.0, github.com/bgshih/cocotext: the word boxes of COCO-TS
    coco_train2014/      COCO images the repository above lacks; fetched from images.cocodataset.org when missing
    ch8_validation_images.zip, ch8_validation_localization_transcription_gt_v2.zip,
    ch8_training_localization_transcription_gt_v2.zip
                         ICDAR 2017 MLT, rrc.cvc.uab.es/?ch=8 (registration needed): images and word quads of MLT-S
The authors published 100 re-annotated labels of their test split (the folders named val / validation) and 100 of
their training split. The test labels are the test split here, the training labels the validation split.
COCO-TS images that the repository lacks come from the COCO server. MLT-S test images all come from the official
archive (from_rrc_only marks the ones the repository lacks); MLT-S validation keeps the labels that have an image in
the repository (95).
A pixel is text where the label, a grey image with anti-aliased edges, is 128 or more. COCO-TS boxes are all word
boxes of COCO-Text, legible or not. MLT-S boxes are the bounding rectangles of the legible words (transcription
not "###"); the quads include their last pixel. "lang" is the language block of the MLT image number.
"""

import glob
import json
import math
import os
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from glyphpeel.data import SplitWriter

from .common import arguments, finish, members, open_image, poly_to_box, to_gray

COCO_FOLDERS = {"test": ("images_val", "label_val_reann"), "validation": ("images_train", "label_train_reann")}
# split -> (the ICDAR 2017 MLT split its images come from, images per language in that split)
MLT_PARTS = {"test": ("validation", 200), "validation": ("training", 800)}
MLT_LANGUAGES = ["Arabic", "English", "French", "Chinese", "German", "Korean", "Japanese", "Italian", "Bangla"]


def stems(*folder):
    return {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(*folder, "*"))}


def read(path):
    with open(path, "rb") as f:
        return f.read()


def label_mask(path, W, H):
    """Text mask of a re-annotated label, or None when the label does not have the size of the image."""
    g = to_gray(np.array(Image.open(path)))
    return g >= 128 if g.shape == (H, W) else None


def coco_image(raw, image_id):
    """File of a COCO train2014 image, downloaded from the official server the first time."""
    path = os.path.join(raw, "coco_train2014", image_id + ".jpg")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        request = urllib.request.Request(
            f"http://images.cocodataset.org/train2014/{image_id}.jpg", headers={"User-Agent": "glyphpeel-benchmark/1.0"}
        )
        with urllib.request.urlopen(request, timeout=120) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return path


def build_coco_ts(raw, split, out):
    image_folder, label_folder = COCO_FOLDERS[split]
    labels, images = stems(raw, "COCO_TS", label_folder), stems(raw, "COCO_TS", image_folder)
    with zipfile.ZipFile(os.path.join(raw, "cocotext.v2.zip")) as z:
        cocotext = json.loads(z.read("cocotext.v2.json"))
    w, notes = SplitWriter(out, "coco_ts", split), []
    for k in sorted(labels):
        data = read(images.get(k) or coco_image(raw, k))
        W, H = open_image(data).size
        mask = label_mask(labels[k], W, H)
        if mask is None:
            notes.append(f"{k}: label size != image size; skipped")
            continue
        boxes, texts, legible, classes = [], [], [], []
        for ann_id in cocotext["imgToAnns"].get(str(int(k.split("_")[-1])), []):  # COCO_train2014_000000340763
            ann = cocotext["anns"][str(ann_id)]
            x, y, bw, bh = ann["bbox"]
            box = poly_to_box([x, x + bw], [y, y + bh], W, H)
            if box is not None:
                boxes.append(box)
                texts.append(ann.get("utf8_string", ""))
                legible.append(ann["legibility"] == "legible")
                classes.append(ann["class"])
        w.add(
            k, k + ".jpg", data, mask, gt_boxes=boxes, gt_box_texts=texts, gt_box_legible=legible, gt_box_class=classes
        )
    finish(w, notes)


def image_number(image_id):
    return int(image_id.split("_")[1])  # img_123


def mlt_words(text, W, H):
    """Boxes and scripts of the legible words of an ICDAR 2017 MLT ground-truth file, and the number of other words."""
    boxes, scripts, unreadable = [], [], 0
    for line in text.splitlines():
        p = line.strip().split(",", 9)  # x1,y1,x2,y2,x3,y3,x4,y4,script,transcription
        if len(p) < 10:
            continue
        xs, ys = [float(v) for v in p[0:8:2]], [float(v) for v in p[1:8:2]]
        if p[9].strip() == "###":
            unreadable += 1
            continue
        box = [
            max(math.floor(min(xs)), 0),
            max(math.floor(min(ys)), 0),
            min(math.ceil(max(xs)) + 1, W),
            min(math.ceil(max(ys)) + 1, H),
        ]
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
            scripts.append(p[8].strip())
    return boxes, scripts, unreadable


def build_mlt_s(raw, split, out):
    part, per_language = MLT_PARTS[split]
    labels, published = stems(raw, "MLT_S", part + "_labels_reann"), stems(raw, "MLT_S", part + "_images_new")
    word_files = zipfile.ZipFile(os.path.join(raw, f"ch8_{part}_localization_transcription_gt_v2.zip"))
    if split == "test":  # every image from the official archive, which also has the ones the published copy lacks
        official = zipfile.ZipFile(os.path.join(raw, "ch8_validation_images.zip"))
        files, ids = members(official), sorted(labels)
    else:
        files, ids = published, sorted(labels, key=image_number)  # each split keeps the row order it was published in
    w, notes = SplitWriter(out, "mlt_s", split), []
    for k in ids:
        if k not in files:
            notes.append(f"{k}: label without an image; skipped")
            continue
        data = official.read(files[k]) if split == "test" else read(files[k])
        W, H = open_image(data).size
        mask = label_mask(labels[k], W, H)
        if mask is None:
            notes.append(f"{k}: label size != image size; skipped")
            continue
        boxes, scripts, unreadable = mlt_words(word_files.read(f"gt_{k}.txt").decode("utf-8-sig"), W, H)
        fields = {"from_rrc_only": k not in published} if split == "test" else {}
        w.add(
            k,
            k + os.path.splitext(files[k])[1].lower(),
            data,
            mask,
            gt_boxes=boxes,
            box_scripts=scripts,
            n_dontcare=unreadable,
            lang=MLT_LANGUAGES[(image_number(k) - 1) // per_language],
            **fields,
        )
    finish(w, notes)


if __name__ == "__main__":
    a = arguments(__doc__, configs=("coco_ts", "mlt_s"))
    {"coco_ts": build_coco_ts, "mlt_s": build_mlt_s}[a.config](a.raw, a.split, a.out)
