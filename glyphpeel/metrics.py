"""Scores of a text segmentation mask against the ground truth.

  fgIoU      IoU of text pixels; intersections and unions are summed over all images of a set, then divided
             (the field's main metric; large images weigh more).
  F, P, R    F-score, precision and recall of text pixels as TexRNet's official evaluator computes them: precision
             and recall per image (0 when the prediction or the ground truth is empty), averaged over the images,
             then combined. Every image weighs the same.
  miss       word miss rate: of the words with at least 20 ground-truth text pixels, the share of which the
             prediction recovers under 20%.
Pixels marked as not scored are removed from both sides first. For a set whose ground truth covers only part of the
text (TextLogo3K labels only the title), scoring can be restricted to the ground-truth boxes enlarged by 10%.
Intervals come from a paired bootstrap over images: the same resamples for every method.
"""

import numpy as np

MIN_WORD_PIXELS = 20  # words with fewer ground-truth text pixels are not counted
MISSED_BELOW = 0.2  # a word is missed when under this share of its text pixels is recovered


def box_region(boxes, H, W, pad=0.10):
    """Union of the boxes, each enlarged by pad x its size on every side."""
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes or []:
        dx, dy = pad * (x1 - x0), pad * (y1 - y0)
        m[
            max(int(y0 - dy), 0) : min(int(np.ceil(y1 + dy)), H), max(int(x0 - dx), 0) : min(int(np.ceil(x1 + dx)), W)
        ] = True
    return m


def image_counts(gt, pred, boxes=None, ignore=None, inside_boxes=False):
    """Counts of one image: (intersection, union, words, missed words, predicted pixels, ground-truth pixels)."""
    H, W = gt.shape
    if ignore is not None:
        gt, pred = gt & ~ignore, pred & ~ignore
    if inside_boxes:
        keep = box_region(boxes, H, W)
        gt, pred = gt & keep, pred & keep
    words = missed = 0
    for x0, y0, x1, y1 in boxes or []:
        ys = slice(max(int(y0), 0), min(int(np.ceil(y1)), H))
        xs = slice(max(int(x0), 0), min(int(np.ceil(x1)), W))
        g, p = gt[ys, xs], pred[ys, xs]
        if g.sum() < MIN_WORD_PIXELS:
            continue
        words += 1
        missed += (p & g).sum() / g.sum() < MISSED_BELOW
    return int((pred & gt).sum()), int((pred | gt).sum()), words, int(missed), int(pred.sum()), int(gt.sum())


def precision_recall_f(counts):
    """Image-wise precision, recall and F-score (fractions) from an N x 6 array of image_counts rows."""
    inter, pred_px, gt_px = counts[:, 0], counts[:, 4], counts[:, 5]
    p = np.where(pred_px > 0, inter / np.maximum(pred_px, 1), 0).mean()
    r = np.where(gt_px > 0, inter / np.maximum(gt_px, 1), 0).mean()
    return p, r, 2 * p * r / max(p + r, 1e-12)


def summarize(counts):
    """All metrics of one set, in percent, from an N x 6 array of image_counts rows."""
    p, r, f = precision_recall_f(counts)
    return {
        "fgiou": 100 * counts[:, 0].sum() / max(counts[:, 1].sum(), 1),
        "f": 100 * f,
        "p": 100 * p,
        "r": 100 * r,
        "miss": 100 * counts[:, 3].sum() / max(counts[:, 2].sum(), 1),
    }


def bootstrap_draws(sizes, n_boot=1000, seed=0):
    """Resampled image indices per set, drawn once so that every method is scored on the same resamples."""
    rng = np.random.default_rng(seed)
    return [[rng.integers(0, n, n) for _ in range(n_boot)] for n in sizes]


def bootstrap(per_set_counts, draws):
    """Mean over the sets of fgIoU, word miss rate and F-score on every resample: three arrays of length n_boot."""
    n_boot = len(draws[0])
    fg, miss, f = (np.zeros((n_boot, len(per_set_counts))) for _ in range(3))
    for j, counts in enumerate(per_set_counts):
        for i, d in enumerate(draws[j]):
            s = counts[d]
            fg[i, j] = 100 * s[:, 0].sum() / max(s[:, 1].sum(), 1)
            miss[i, j] = 100 * s[:, 3].sum() / max(s[:, 2].sum(), 1)
            f[i, j] = 100 * precision_recall_f(s)[2]
    return fg.mean(1), miss.mean(1), f.mean(1)


def interval(samples):
    """95% interval of bootstrap samples."""
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])]
