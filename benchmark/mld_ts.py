"""MLD-TS: our multilingual design images (posters, ads, covers, flyers) with stroke-level annotation.

    python -m benchmark.mld_ts --images collected/test.jsonl --annotations work/annotated --split test --out bench

--images       JSON lines of the collected images, one per image: "id", "image" (a path, relative to the file) and
               what is known about the picture: "lang" (the language it was collected for), type, density, source,
               licence, creator, title, links, whether it may be redistributed. Every field is kept in the manifest.
--annotations  export of the annotation tool: <id>.png and <id>.json (see common.read_annotation)
Text pixels, not-scored pixels and word boxes are taken as the annotators marked them. The test split has 230
images, the validation split 50.
"""

import argparse
import os

from glyphpeel.data import SPLITS, SplitWriter
from glyphpeel.io import read_manifest

from .common import finish, open_image, read_annotation

REPLACED = ("id", "image", "width", "height", "gt_mask", "gt_ignore", "gt_boxes")


def build(images, annotations, split, out):
    w = SplitWriter(out, "mld_ts", split)
    for r in read_manifest(images):
        path = os.path.join(os.path.dirname(images), r["image"])
        with open(path, "rb") as f:
            image = f.read()
        text, ignore, boxes = read_annotation(annotations, r["id"], *open_image(image).size)
        w.add(
            r["id"],
            os.path.basename(path),
            image,
            text,
            ignore,
            gt_boxes=boxes,
            **{k: v for k, v in r.items() if k not in REPLACED},
        )
    finish(w)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", required=True, help="JSON lines of the collected images")
    ap.add_argument("--annotations", required=True, help="folder with the annotation tool's <id>.png and <id>.json")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--out", required=True, help="root folder; the split goes to OUT/mld_ts/<split>")
    a = ap.parse_args()
    build(a.images, a.annotations, a.split, a.out)
