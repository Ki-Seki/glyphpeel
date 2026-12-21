"""Tri-state pseudo-labels: stage three, the labels the student is trained on.

A label map holds 1 = text, 0 = background, 255 = ignore (no loss). It is built from the teacher mask, the text boxes
and the reference probability maps:
  outside every box    background where no reference responds (max p < 0.3), otherwise ignore: a response outside
                       the boxes is either text the locator missed or a shape the reference mistook for text;
  inside a box         the teacher mask, unless the box is untrusted, in which case the whole box is ignore.
A box is untrusted when the teacher's text covers under 1% of it (empty) or over 60% (flooded), or when a reference
detects text in it (at least 1% of the box) and the teacher's mask has IoU under 0.3 with the better reference there.
A box in which no reference detects text is not a conflict: there the mask comes from colour alone, which is exactly
what the references cannot provide.

    python -m glyphpeel.teacher.labels --manifest M.jsonl --teacher DIR --prob DIR_L DIR_H --out DIR
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..io import file_name, load_mask, load_prob, read_manifest

IGNORE = 255


@dataclass(frozen=True)
class LabelConfig:
    p_background: float = 0.3  # tau_bg: outside the boxes, max p below this is reliable background
    min_text_share: float = 0.01  # a box whose teacher text covers less is empty
    max_text_share: float = 0.6  # a box whose teacher text covers more is flooded
    min_agreement: float = 0.3  # IoU with the better reference below this is a disagreement


def tri_state_label(teacher, probs, boxes, cfg=LabelConfig()):
    """Label map and per-box verdicts. teacher: bool H x W; probs: uint8 maps (p x 255); boxes: [x0, y0, x1, y1]."""
    H, W = teacher.shape
    label = np.where(np.maximum.reduce(probs) < cfg.p_background * 255, 0, IGNORE).astype(np.uint8)
    trusted, untrusted = [], []
    reasons = {"empty": 0, "flooded": 0, "disagree": 0}
    for x0, y0, x1, y1 in boxes:
        ys = slice(max(int(y0), 0), min(int(np.ceil(y1)), H))
        xs = slice(max(int(x0), 0), min(int(np.ceil(x1)), W))
        t = teacher[ys, xs]
        if t.size == 0:
            continue
        share = t.mean()
        reason = None
        if share < cfg.min_text_share:
            reason = "empty"
        elif share > cfg.max_text_share:
            reason = "flooded"
        else:
            detected, agreement = False, 0.0
            for p in probs:
                q = p[ys, xs] > 127
                if q.mean() >= cfg.min_text_share:
                    detected = True
                    union = (t | q).sum()
                    agreement = max(agreement, (t & q).sum() / union if union else 0.0)
            if detected and agreement < cfg.min_agreement:
                reason = "disagree"
        if reason:
            untrusted.append((ys, xs))
            reasons[reason] += 1
        else:
            trusted.append((ys, xs))
    for ys, xs in trusted:
        label[ys, xs] = teacher[ys, xs]
    for ys, xs in untrusted:  # written last, so ignore wins where boxes overlap
        label[ys, xs] = IGNORE
    return label, {"boxes": len(trusted) + len(untrusted), "untrusted": len(untrusted), **reasons}


def _run(args):
    row, teacher_dir, prob_dirs, out_dir = args
    name = file_name(row["id"])
    shape = (row["height"], row["width"])
    teacher = load_mask(os.path.join(teacher_dir, name))
    if teacher is None:
        return {"id": row["id"], "error": "no teacher mask"}
    probs = [load_prob(os.path.join(d, name), shape) for d in prob_dirs]
    label, info = tri_state_label(teacher, probs, row["boxes"])
    Image.fromarray(label).save(os.path.join(out_dir, name))
    n = label.size
    return {
        "id": row["id"],
        **info,
        "text": round(float((label == 1).sum() / n), 5),
        "ignore": round(float((label == IGNORE).sum() / n), 5),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="JSON lines with id, width, height and boxes")
    ap.add_argument("--teacher", required=True, help="folder of teacher masks (glyphpeel.teacher.extract)")
    ap.add_argument("--prob", nargs="+", required=True, help="folders of reference probability maps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = read_manifest(a.manifest)
    with ProcessPoolExecutor(a.workers) as ex:
        stats = list(ex.map(_run, [(r, a.teacher, a.prob, a.out) for r in rows], chunksize=4))
    with open(os.path.join(a.out, "label_stats.jsonl"), "w") as f:
        for s in stats:
            f.write(json.dumps(s) + "\n")
    ok = [s for s in stats if "error" not in s]
    boxes = sum(s["boxes"] for s in ok)
    print(
        f"{len(ok)} labelled, {len(stats) - len(ok)} without a teacher mask; "
        f"untrusted boxes {100 * sum(s['untrusted'] for s in ok) / max(boxes, 1):.1f}% of {boxes}"
    )


if __name__ == "__main__":
    main()
