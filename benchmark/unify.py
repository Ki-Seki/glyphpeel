"""The one schema every benchmark set is published in (used by benchmark.export; not a command).

  id               string, unique within a split
  image            the image file as it is
  gt_mask          mode L, 255 = text
  gt_ignore        mode L, 255 = not scored (removed from ground truth and prediction); all 0 when nothing is
  width, height    int
  langs            languages of the text, most text first (ISO 639-1), from the two labelling passes below
  gt_boxes         [x0, y0, x1, y1] word boxes (glyph boxes in TextLogo3K), rounded to integers
  gt_box_texts     text of each box, or null when the set has none
  gt_box_legible   legibility of each box, or null when the set has none
  meta             JSON string with every other field of the manifest row; the set's own language label
                   ("lang": the MLT language block, the language an MLD-TS image was collected for) is "lang_original"

Language labels are made outside this folder, by a vision-language model asked once per image and, where it could
not tell, a second time for its best guess. Each pass leaves one JSON-lines file per split, <config>__<split>.jsonl,
with {"id", "languages"} per image; lines with an "error" field are failed requests. "und" (undetermined) entries
are dropped; if nothing is left the second pass is used, unless the set's own transcription has no word of two
or more letters, in which case langs stays empty.
"""

import json
import os

import numpy as np
from PIL import Image

from glyphpeel.io import load_mask

CORE = {"id", "image", "gt_mask", "gt_ignore", "gt_boxes", "width", "height", "lang", "gt_box_texts", "gt_box_legible"}
TRANSCRIBED = ("hiertext", "icdar13_fst", "coco_ts")  # sets whose gt_box_texts cover every legible word


def read_labels(folder, config, split):
    """{image id: languages} of one labelling pass; empty when the pass left no file for the split."""
    path = os.path.join(folder, f"{config}__{split}.jsonl")
    labels = {}
    if os.path.exists(path):
        with open(path) as f:
            for row in map(json.loads, f):
                if "error" not in row:
                    labels[row["id"]] = row["languages"] or []
    return labels


def languages(config, row, first, guess):
    """langs of one image from the labels of the two passes; None when the first pass has no label for it."""
    langs = first.get(str(row["id"]))
    if langs is None:
        return None
    langs = [x for x in langs if x != "und"]
    if langs:
        return langs
    langs = [x for x in guess.get(str(row["id"]), []) if x != "und"]
    if langs and config in TRANSCRIBED:
        texts = [t for t in row.get("gt_box_texts") or [] if t and t.strip()]
        if not any(sum(ch.isalpha() for ch in t) >= 2 for t in texts):
            return []
    return langs


def unify(row, langs):
    """One manifest row in the published schema. image stays a path; gt_mask and gt_ignore are uint8 arrays."""
    W, H = Image.open(row["image"]).size
    gt = load_mask(row["gt_mask"])
    if gt.shape != (H, W):
        raise ValueError(f"{row['id']}: mask size {gt.shape[::-1]} != image size {(W, H)}")
    ignore = load_mask(row["gt_ignore"]) if row.get("gt_ignore") else np.zeros((H, W), bool)
    texts, legible = row.get("gt_box_texts"), row.get("gt_box_legible")
    if any(x is not None and len(x) != len(row["gt_boxes"]) for x in (texts, legible)):
        raise ValueError(f"{row['id']}: gt_box_texts or gt_box_legible do not match gt_boxes")
    meta = {k: v for k, v in row.items() if k not in CORE}
    if row.get("lang") is not None:
        meta["lang_original"] = row["lang"]
    return {
        "id": str(row["id"]),
        "image": row["image"],
        "gt_mask": gt.astype(np.uint8) * 255,
        "gt_ignore": ignore.astype(np.uint8) * 255,
        "width": W,
        "height": H,
        "langs": langs,
        "gt_boxes": [[int(round(v)) for v in box] for box in row["gt_boxes"]],
        "gt_box_texts": texts,
        "gt_box_legible": legible,
        "meta": json.dumps(meta, ensure_ascii=False, sort_keys=True),
    }
