"""Crello designs with pixel-level text ground truth: rendered from a design's layers, then corrected by annotation.

    python -m benchmark.crello render --raw raw/crello --split test --out work/rendered
    python -m benchmark.crello correct --rendered work/rendered --annotations work/annotated --split test --out bench

--raw holds data/test-*.parquet and data/validation-*.parquet of huggingface.co/datasets/cyberagent/crello. Each
split here is the first 300 usable designs of the same split of Crello, taken in a seeded random order.

render    A design lists its elements back to front, each as an RGBA picture with its box, angle and opacity. The
          design is redrawn at the size of its preview while tracking which pixels end up showing text:
              text <- text * (1 - a) + g    under a text element (g its alpha, a = g x its opacity)
              text <- text * [a <= 0.7]     under any other element: only a mostly opaque layer hides text
          A pixel is text where text > 0.5. Left out are designs without text, with a text element under 0.3 opacity,
          with under 20 text pixels, and designs whose redrawn colours differ from the preview by more than 10 on
          average (their geometry is not reproduced). The boxes are the boxes of the text elements. The result is
          a complete set in the usual layout, which the annotators start from.
correct   Takes the annotation as the ground truth: it adds text that is baked into images and shapes, moves the
          strokes onto the glyphs of the preview and marks pixels as not scored. --annotations is the export of
          the annotation tool, <id>.png and <id>.json (see common.read_annotation). The boxes become the word boxes
          of the annotators; the boxes of the text elements are kept as gt_boxes_elements.
"""

import argparse
import glob
import os
import random
from io import BytesIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from glyphpeel.data import SPLITS, SplitWriter, manifest_path
from glyphpeel.io import read_manifest

from .common import finish, open_image, read_annotation, require

SIZE, SEED = 300, 0
COLUMNS = [
    "id",
    "canvas_width",
    "length",
    "type",
    "left",
    "top",
    "width",
    "height",
    "angle",
    "opacity",
    "preview",
    "image",
]
TEXT_ELEMENT = 1  # value of "type" for text
MIN_TEXT_OPACITY = 0.3  # fainter text is ambiguous as ground truth
HIDES_TEXT = 0.7  # alpha above which an element hides the text below it
MIN_TEXT_PIXELS = 20
MAX_PREVIEW_ERROR = 10.0  # mean absolute difference between the redrawn design and its preview, on 0-255


def redraw(design):
    """Redraw a design at the size of its preview. Returns the preview, how much text shows at every pixel, the mean
    absolute difference between the redrawn colours and the preview, and the box of every text element."""
    preview = open_image(design["preview"]["bytes"]).convert("RGB")
    W, H = preview.size
    scale = W / design["canvas_width"]
    colour = np.full((H, W, 3), 255, np.float32)  # a design without a background element sits on white
    text = np.zeros((H, W), np.float32)
    boxes = []
    for i in range(design["length"]):
        element = open_image(design["image"][i]["bytes"]).convert("RGBA")
        w, h = max(1, round(design["width"][i] * scale)), max(1, round(design["height"][i] * scale))
        element = element.resize((w, h), Image.BILINEAR)
        angle = design["angle"][i] or 0.0
        if abs(angle) > 1e-3:  # PIL turns the other way round than Crello's angle
            element = element.rotate(-angle, resample=Image.BILINEAR, expand=True)
        cx = (design["left"][i] + design["width"][i] / 2) * scale
        cy = (design["top"][i] + design["height"][i] / 2) * scale
        x0, y0 = round(cx - element.width / 2), round(cy - element.height / 2)
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + element.width), min(H, y0 + element.height)
        if X1 <= X0 or Y1 <= Y0:
            continue
        rgba = (np.asarray(element, np.float32) / 255)[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0]
        glyph = rgba[..., 3]
        alpha = glyph * float(design["opacity"][i])
        area = (slice(Y0, Y1), slice(X0, X1))
        colour[area] = colour[area] * (1 - alpha[..., None]) + rgba[..., :3] * 255 * alpha[..., None]
        if design["type"][i] == TEXT_ELEMENT:
            text[area] = text[area] * (1 - alpha) + glyph
            boxes.append([X0, Y0, X1, Y1])
        else:
            text[area] = text[area] * (alpha <= HIDES_TEXT)
    error = float(np.abs(colour - np.asarray(preview, np.float32)).mean())
    return preview, text, error, boxes


def render(raw, split, out):
    files = sorted(glob.glob(os.path.join(raw, "data", f"{split}-*.parquet")))
    designs = pa.concat_tables([pq.read_table(f, columns=COLUMNS) for f in files])
    order = list(range(designs.num_rows))
    random.Random(SEED).shuffle(order)
    w = SplitWriter(out, "crello", split)
    left_out = {"no text": 0, "faint text": 0, "differs from the preview": 0, "hardly any text": 0}
    for i in order:
        if len(w.rows) >= SIZE:
            break
        design = designs.slice(i, 1).to_pylist()[0]
        texts = [j for j in range(design["length"]) if design["type"][j] == TEXT_ELEMENT]
        if not texts:
            left_out["no text"] += 1
            continue
        if min(design["opacity"][j] for j in texts) < MIN_TEXT_OPACITY:
            left_out["faint text"] += 1
            continue
        preview, text, error, boxes = redraw(design)
        if error > MAX_PREVIEW_ERROR:
            left_out["differs from the preview"] += 1
            continue
        gt = text > 0.5
        if gt.sum() < MIN_TEXT_PIXELS:
            left_out["hardly any text"] += 1
            continue
        png = BytesIO()
        preview.save(png, "PNG")
        w.add(
            design["id"],
            design["id"] + ".png",
            png.getvalue(),
            gt,
            gt_boxes=boxes,
            n_text=len(texts),
            mae=round(error, 2),
            text_frac=round(float(gt.mean()), 4),
        )
    finish(w, [f"designs left out before the last one taken: {left_out}"])


def correct(rendered, annotations, split, out):
    w = SplitWriter(out, "crello", split)
    for r in read_manifest(manifest_path(rendered, "crello", split)):
        text, ignore, boxes = read_annotation(annotations, r["id"], r["width"], r["height"])
        require(text.any() and boxes, r["id"], "annotation without text or without word boxes")
        with open(r["image"], "rb") as f:
            image = f.read()
        w.add(
            r["id"],
            os.path.basename(r["image"]),
            image,
            text,
            ignore,
            gt_boxes=boxes,
            gt_boxes_elements=r["gt_boxes"],
            n_text=r["n_text"],
            mae=r["mae"],
            text_frac=round(float(text.mean()), 4),
        )
    finish(w)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = ap.add_subparsers(dest="step", required=True)
    p = steps.add_parser("render")
    p.add_argument("--raw", required=True, help="folder with data/<split>-*.parquet of cyberagent/crello")
    q = steps.add_parser("correct")
    q.add_argument("--rendered", required=True, help="root folder the render step wrote to")
    q.add_argument("--annotations", required=True, help="folder with the annotation tool's <id>.png and <id>.json")
    for step in (p, q):
        step.add_argument("--split", required=True, choices=SPLITS)
        step.add_argument("--out", required=True, help="root folder; the split goes to OUT/crello/<split>")
    a = ap.parse_args()
    if a.step == "render":
        render(a.raw, a.split, a.out)
    else:
        correct(a.rendered, a.annotations, a.split, a.out)
