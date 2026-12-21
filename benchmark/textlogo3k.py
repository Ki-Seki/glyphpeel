"""TextLogo3K: Chinese title logos on film and television posters. Only the title of a poster is annotated.

    python -m benchmark.textlogo3k --raw raw/textlogo3k --split test --out bench
    python -m benchmark.textlogo3k --raw raw/textlogo3k --split validation --exclude benchmark/overlap/textlogo3k.txt --out bench

--raw holds TextLogo3K_v1.zip, from the Google Drive folder linked in github.com/BeyondYourself/TextLogoLayout.
The test split is the folder "test" of the archive (300 posters). The validation split is 300 posters of the folder
"train", drawn after leaving out the posters listed in --exclude.
seg.png labels the glyphs of the title 50, 60, 70, ...: a pixel is text where the label is 50 or more (lower values
are stray pixels). The boxes are the bounding rectangles of the glyph quads of coords_det.npy. The other text of a
poster has no ground truth, so everything outside the glyph boxes enlarged by 10% is marked as not scored.
"""

import os
import zipfile
from io import BytesIO

import numpy as np

from glyphpeel.data import SplitWriter
from glyphpeel.metrics import box_region

from .common import arguments, draw_validation, finish, open_image, poly_to_box

PART = {"test": "test", "validation": "train"}
VALIDATION_SIZE = 300
FIRST_GLYPH_LABEL = 50


def build(raw, split, out, exclude=None):
    z = zipfile.ZipFile(os.path.join(raw, "TextLogo3K_v1.zip"))
    root = f"TextLogo3K/{PART[split]}/"
    ids = sorted({n.split("/")[2] for n in z.namelist() if n.startswith(root) and n.count("/") > 2} - {""})
    if split == "validation":
        ids = draw_validation(ids, exclude, VALIDATION_SIZE)
    titles = {}  # id -> (title in simplified characters, title as printed); the second field of a line is the split
    for line in z.read("TextLogo3K/logo_titles.txt").decode("utf-8").splitlines():
        parts = line.split(" ")
        if len(parts) >= 3:
            titles[parts[0]] = (parts[2], " ".join(parts[3:]))
    w, notes = SplitWriter(out, "textlogo3k", split), []
    for k in ids:
        data = z.read(f"{root}{k}/poster.jpg")
        W, H = open_image(data).size
        seg = np.array(open_image(z.read(f"{root}{k}/seg.png")))  # a palette image: its indices are the labels
        if seg.shape != (H, W):
            notes.append(f"{k}: label size {seg.shape[::-1]} != poster size {(W, H)}; skipped")
            continue
        n = int(np.load(BytesIO(z.read(f"{root}{k}/len.npy")), allow_pickle=False)[0])
        quads = np.load(BytesIO(z.read(f"{root}{k}/coords_det.npy")), allow_pickle=False)[:n]  # the rest is padding
        boxes = [box for q in quads if (box := poly_to_box(q[0::2], q[1::2], W, H)) is not None]
        simplified, title = titles.get(k, (None, None))
        w.add(
            k,
            k + ".jpg",
            data,
            seg >= FIRST_GLYPH_LABEL,
            ~box_region(boxes, H, W),
            gt_boxes=boxes,
            title=title,
            title_simplified=simplified,
        )
    finish(w, notes)


if __name__ == "__main__":
    a = arguments(__doc__, drawn=True)
    build(a.raw, a.split, a.out, a.exclude)
