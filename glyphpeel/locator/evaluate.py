"""Compare box locators on a test set by the region their boxes cover.

    python -m glyphpeel.locator.evaluate --manifest DIR/test.jsonl \
        --pred 2B=boxes/2b.jsonl --pred 0.8B=boxes/0.8b.jsonl [--out scores.json]

The manifest rows carry the ground truth as "gt_boxes" (glyphpeel.locator.data writes the 100-image test split of
Ki-Seki/text-box-200k that way). Each --pred is NAME=FILE: the output of glyphpeel.locator.infer, or any JSON-lines
file with "id", "boxes" in pixels and optionally "seconds" and "error" (the last row of an id counts). Per locator:

  mIoU, Prec, Rec, F1   box-region scores, which do not depend on whether a locator boxes words, lines or paragraphs:
                        the boxes of an image are drawn as one region on a raster of at most 1000 px on the long
                        side and compared with the region of the ground-truth boxes; every image weighs the same.
                        The 95% interval of mIoU is a bootstrap over the images.
  BoxCov                share of the ground-truth boxes that the predicted region covers by at least half (a box
                        thinner than one raster pixel never counts as covered).
  iF1@50                F1 of a one-to-one matching of predicted and ground-truth boxes (Hungarian, IoU >= 0.5),
                        counted over all images.
  p50(s), avg(s)        median of the seconds per image recorded with the boxes, and their mean without the first
                        image (warm-up). They are the latency of a single image only if the boxes were made one
                        request at a time: for the released models, glyphpeel.locator.infer --workers 1, after two
                        images sent to a scratch file (--limit 2) to warm the server up.

The JSON output adds the IoU of the regions summed over all images (micro_iou), the precision and recall of the
matching, the 90th percentile of the seconds, the boxes per image and the numbers of failed and of empty predictions.
"""

import argparse
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..io import read_manifest
from ..metrics import interval
from . import iou

RASTER = 1000  # box regions are compared on a raster of at most this many pixels on the long side
N_BOOT = 4000


def raster_box(box, scale, raster_w, raster_h):
    """A box of the image on the raster, clipped to it."""
    x0, y0, x1, y1 = (int(round(v * scale)) for v in box[:4])
    return max(0, min(raster_w, x0)), max(0, min(raster_h, y0)), max(0, min(raster_w, x1)), max(0, min(raster_h, y1))


def rasterize(boxes, width, height):
    """The region the boxes cover on the raster, and the scale from image pixels to the raster."""
    scale = min(1.0, RASTER / max(width, height))
    raster_w, raster_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    region = np.zeros((raster_h, raster_w), dtype=bool)
    for b in boxes:
        x0, y0, x1, y1 = raster_box(b, scale, raster_w, raster_h)
        if x1 > x0 and y1 > y0:
            region[y0:y1, x0:x1] = True
    return region, scale


def region_scores(gt, pred, width, height):
    """One image: intersection and union of the two box regions, precision and recall of the predicted region, and
    the number of ground-truth boxes it covers by at least half."""
    gt_region, scale = rasterize(gt, width, height)
    pred_region, _ = rasterize(pred, width, height)
    inter, union = int((gt_region & pred_region).sum()), int((gt_region | pred_region).sum())
    gt_area, pred_area = int(gt_region.sum()), int(pred_region.sum())
    precision = inter / pred_area if pred_area else float(gt_area == 0)  # no boxes: right only if there is no text
    recall = inter / gt_area if gt_area else 1.0
    covered = 0
    for b in gt:
        x0, y0, x1, y1 = raster_box(b, scale, *gt_region.shape[::-1])
        area = max(0, x1 - x0) * max(0, y1 - y0)
        if area > 0 and pred_region[y0:y1, x0:x1].sum() / area >= 0.5:
            covered += 1
    return inter, union, precision, recall, covered


def matched_boxes(gt, pred):
    """Pairs with IoU >= 0.5 in the one-to-one matching of ground-truth and predicted boxes of largest total IoU."""
    if not gt or not pred:
        return 0
    ious = np.array([[iou(g, p) for p in pred] for g in gt])
    i, j = linear_sum_assignment(-ious)
    return int((ious[i, j] >= 0.5).sum())


def bootstrap_interval(values, n_boot=N_BOOT, seed=0):
    """95% interval of the mean of per-image values, from n_boot resamples of the images."""
    values = np.asarray(values, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))
    return [round(x, 2) for x in interval(values[draws].mean(axis=1))]


def latency(seconds):
    """Median, mean without the first image and 90th percentile of the recorded seconds per image, in file order."""
    if not seconds:
        return {"lat_p50": None, "lat_mean": None, "lat_p90": None}
    s = np.asarray(seconds, dtype=np.float64)
    return {
        "lat_p50": round(float(np.median(s)), 3),
        "lat_mean": round(float(np.mean(s[1:] if len(s) > 1 else s)), 3),
        "lat_p90": round(float(np.percentile(s, 90)), 3),
    }


def score(rows, path):
    """Every metric of one locator (scores in percent), or only its progress if its file lacks manifest images."""
    preds, seconds = {}, []
    for q in read_manifest(path):
        preds[q["id"]] = q
        if q.get("seconds") is not None:
            seconds.append(float(q["seconds"]))
    done = sum(r["id"] in preds for r in rows)
    if done < len(rows):
        return {"done": done, "total": len(rows)}
    ious, precisions, recalls, f1s = [], [], [], []
    inter_sum = union_sum = covered_sum = matched = n_gt = n_pred = n_err = n_empty = 0
    for r in rows:
        q = preds[r["id"]]
        gt, pred = r["gt_boxes"], q.get("boxes") or []
        inter, union, precision, recall, covered = region_scores(gt, pred, r["width"], r["height"])
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ious.append((inter / union if union else 1.0) * 100.0)
        precisions.append(precision * 100.0)
        recalls.append(recall * 100.0)
        f1s.append(f1 * 100.0)
        inter_sum += inter
        union_sum += union
        covered_sum += covered
        matched += matched_boxes(gt, pred)
        n_gt += len(gt)
        n_pred += len(pred)
        n_err += bool(q.get("error"))
        n_empty += not pred
    inst_p = matched / n_pred * 100.0 if n_pred else 0.0
    inst_r = matched / n_gt * 100.0 if n_gt else 0.0
    inst_f1 = 2 * inst_p * inst_r / (inst_p + inst_r) if inst_p + inst_r else 0.0
    return {
        "macro_iou": round(float(np.mean(ious)), 2),
        "macro_iou_ci": bootstrap_interval(ious),
        "micro_iou": round(inter_sum / max(union_sum, 1) * 100.0, 2),
        "macro_prec": round(float(np.mean(precisions)), 2),
        "macro_rec": round(float(np.mean(recalls)), 2),
        "macro_f1": round(float(np.mean(f1s)), 2),
        "inst_f1_50": round(inst_f1, 2),
        "inst_p_50": round(inst_p, 2),
        "inst_r_50": round(inst_r, 2),
        "gt_box_cov50": round(covered_sum / max(n_gt, 1) * 100.0, 2),
        **latency(seconds),
        "avg_boxes": round(n_pred / len(rows), 1),
        "n_err": n_err,
        "n_empty": n_empty,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="JSON lines with id, width, height and gt_boxes")
    ap.add_argument("--pred", action="append", required=True, metavar="NAME=FILE", help="boxes of a locator (repeat)")
    ap.add_argument("--out", help="write the scores as JSON")
    a = ap.parse_args()
    rows = read_manifest(a.manifest)
    results = [dict(name=name, **score(rows, path)) for name, path in (x.split("=", 1) for x in a.pred)]
    scored = sorted((r for r in results if "macro_iou" in r), key=lambda r: -r["macro_iou"])
    print(
        f"{'Model':25s} | {'mIoU':>6s} {'(95% CI)':>14s} | {'Prec':>5s} {'Rec':>5s} {'F1':>5s} | "
        f"{'BoxCov':>6s} {'iF1@50':>6s} | {'p50(s)':>6s} {'avg(s)':>6s}"
    )
    for r in scored:
        ci = f"[{r['macro_iou_ci'][0]:.1f},{r['macro_iou_ci'][1]:.1f}]"
        p50, avg = (f"{r[k]:6.3f}" if r[k] is not None else f"{'-':>6s}" for k in ("lat_p50", "lat_mean"))
        print(
            f"{r['name']:25s} | {r['macro_iou']:6.2f} {ci:>14s} | {r['macro_prec']:5.1f} {r['macro_rec']:5.1f} "
            f"{r['macro_f1']:5.1f} | {r['gt_box_cov50']:6.1f} {r['inst_f1_50']:6.1f} | {p50} {avg}"
        )
    for r in results:
        if "macro_iou" not in r:
            print(f"  [INCOMPLETE] {r['name']}: {r['done']}/{r['total']} images")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(scored, f, indent=1)


if __name__ == "__main__":
    main()
