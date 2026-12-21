"""ICDAR 2013 Focused Scene Text (Robust Reading Competition, challenge 2).

    python -m benchmark.icdar13_fst --raw raw/icdar13_fst --split test --out bench
    python -m benchmark.icdar13_fst --raw raw/icdar13_fst --split validation --out bench

--raw holds the official archives of rrc.cvc.uab.es/?ch=2&com=downloads (registration needed), with <Part> = Test
or Training:
    Challenge2_<Part>_Task12_Images.zip    images
    Challenge2_<Part>_Task2_GT.zip         text segmentation: every character in its own colour on white
    Challenge2_<Part>_Task1_GT.zip         word boxes with their transcriptions
The test split is the official test set (233 images); the validation split is the whole official training set (229).
A pixel is text where the segmentation image is not white. The word boxes include their last pixel in the official
files and are stored with an exclusive end here.
"""

import os
import re
import zipfile

import numpy as np

from glyphpeel.data import SplitWriter

from .common import arguments, finish, members, open_image, require

# split -> (part of the archive names, name of an image's segmentation file, its extension)
PARTS = {"test": ("Test", "gt_{}", ".png"), "validation": ("Training", "{}_GT", ".bmp")}
WORD = re.compile(r"\s*(\d+)\s*,?\s*(\d+)\s*,?\s*(\d+)\s*,?\s*(\d+)\s*,?\s*\"(.*)\"\s*$")


def build(raw, split, out):
    part, seg_name, seg_ext = PARTS[split]
    zi, zs, zw = (
        zipfile.ZipFile(os.path.join(raw, f"Challenge2_{part}_{task}.zip"))
        for task in ("Task12_Images", "Task2_GT", "Task1_GT")
    )
    images, segs, word_files = members(zi, suffix=".jpg"), members(zs, suffix=seg_ext), members(zw, suffix=".txt")
    w, notes = SplitWriter(out, "icdar13_fst", split), []
    for i in sorted(images, key=lambda s: int(s.rsplit("_", 1)[-1])):  # img_12 in the test set, 112 in the training set
        data = zi.read(images[i])
        W, H = open_image(data).size
        g = np.asarray(open_image(zs.read(segs[seg_name.format(i)])).convert("RGBA"))
        require(g.shape[:2] == (H, W), i, f"segmentation size {g.shape[1::-1]} != image size {(W, H)}")
        boxes, texts = [], []
        for line in zw.read(word_files[f"gt_{i}"]).decode("utf-8-sig").splitlines():
            m = WORD.match(line)
            if m:
                x0, y0, x1, y1 = map(int, m.groups()[:4])
                boxes.append([max(x0, 0), max(y0, 0), min(x1 + 1, W), min(y1 + 1, H)])
                texts.append(m.group(5))
            elif line.strip():
                notes.append(f"{i}: line not understood and left out: {line[:60]!r}")
        w.add(i, i + ".jpg", data, (g[..., :3] != 255).any(-1) & (g[..., 3] > 0), gt_boxes=boxes, gt_box_texts=texts)
    finish(w, notes)


if __name__ == "__main__":
    a = arguments(__doc__)
    build(a.raw, a.split, a.out)
