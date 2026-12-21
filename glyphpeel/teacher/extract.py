"""Stroke extraction inside text boxes: stage two of the teacher pipeline.

For every text box:
  1. color_cluster     cluster the colours of the box and keep the clusters that avoid its border ring (color mask M_c);
  2. pick_reference    of the reference probability maps (two Hi-SAM models), take the one whose text agrees best
                       with M_c; if none detects text in the box, M_c is the result;
  3. color_filter      learn the text colours from the confident reference pixels and drop the parts of M_c whose
                       colour is closer to the background (same-colour mask V);
  4. merge_components  per connected component of V: trim what the reference recognised to the reference's soft edge,
                       keep what it missed if it looks like a character, drop the rest; then add the reference's text.

    python -m glyphpeel.teacher.extract --manifest M.jsonl --prob DIR_L DIR_H --out DIR [--workers 30]

The manifest rows carry "boxes"; DIR_L and DIR_H hold the reference maps written by glyphpeel.teacher.hisam.
"""

import argparse
import os
from dataclasses import dataclass
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

from ..io import file_name, read_manifest


@dataclass(frozen=True)
class TeacherConfig:
    """Thresholds of the extraction, chosen once on the validation sets. Symbols are those of the paper."""

    n_clusters: int = 3  # K: colour clusters per box
    ring_ratio: float = 0.6  # rho: a cluster is text if its share on the border ring < rho x its share in the box
    min_component: float = 0.001  # components smaller than this x (short side of the box)^2 are noise
    band_width: float = 0.06  # band outside the box sampled as background, x short side (at least 2 px)
    fit_pixels: int = 20000  # K-means is fitted on at most this many pixels
    p_text: float = 0.5  # a reference's text: p > 0.5
    min_text_share: float = 0.005  # tau_d: a reference detects text in a box if its text covers this share of it
    p_seed: float = 0.7  # tau_s: text colours are read where p > tau_s
    p_background: float = 0.05  # background colours are read where p < 0.05, away from the reference's text
    color_margin: float = 0.8  # gamma: keep a pixel if d_text < gamma x d_background
    overlap: float = 0.1  # tau_o: a component is recognised if the reference covers this share of it
    p_edge: float = 0.3  # tau_e: recognised components are trimmed to p > tau_e
    max_missed_area: float = 2.0  # kappa: a missed component is kept up to kappa x the median recognised area


def _fit_centres(pixels, k, cfg):
    """K-means centres of an N x 3 array of colours; deterministic (fixed seeds, fixed subsample)."""
    fit = pixels
    if len(pixels) > cfg.fit_pixels:
        fit = pixels[np.random.default_rng(0).choice(len(pixels), cfg.fit_pixels, replace=False)]
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, _, centres = cv2.kmeans(fit.astype(np.float32), min(k, len(fit)), None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    return centres


def _nearest(pixels, centres):
    return np.argmin(((pixels[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)


def _min_distance(pixels, centres):
    return np.sqrt(((pixels[:, None] - centres[None]) ** 2).sum(-1)).min(1)


def _border_ring(h, w):
    """The outermost pixels of an h x w box: 2 px wide, thinner for very small boxes."""
    ring = np.ones((h, w), bool)
    b = min(2, h // 4, w // 4) or 1
    ring[b:-b, b:-b] = False
    return ring


def _denoise(mask, cfg):
    """Drop 8-connected components smaller than min_component x (short side)^2."""
    if not mask.any():
        return mask
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= cfg.min_component * min(mask.shape) ** 2
    keep[0] = False
    return keep[comp]


def color_cluster(lab, cfg=TeacherConfig()):
    """Color mask M_c of one box (Algorithm 2). lab: h x w x 3 CIELAB crop of the box."""
    h, w = lab.shape[:2]
    pixels = lab.reshape(-1, 3)
    if h < 3 or w < 3 or float(np.ptp(pixels, axis=0).max()) < 1.0:  # too small, or a single flat colour
        return np.zeros((h, w), bool)
    centres = _fit_centres(pixels, cfg.n_clusters, cfg)
    cluster = _nearest(pixels, centres).reshape(h, w)
    k = len(centres)
    ring = _border_ring(h, w)
    in_box = np.bincount(cluster.ravel(), minlength=k) / cluster.size
    on_ring = np.bincount(cluster[ring], minlength=k) / max(ring.sum(), 1)
    text = [c for c in range(k) if in_box[c] > 0 and on_ring[c] < cfg.ring_ratio * in_box[c]]
    if not text:  # no cluster avoids the border clearly: take the one that avoids it most
        text = [int(np.argmin(on_ring / np.maximum(in_box, 1e-6)))]
    return _denoise(np.isin(cluster, text), cfg)


def pick_reference(m_c, probs, cfg=TeacherConfig()):
    """Index of the reference map that agrees best with M_c inside the box, or None if none detects text there.

    probs: the box crops of the reference maps, values in [0, 1]. The color mask is the referee because it has no
    preference for a script, while each reference misses the text its training set did not cover.
    """
    best, best_iou = None, -1.0
    for i, p in enumerate(probs):
        q = p > cfg.p_text
        union = (q | m_c).sum()
        iou = (q & m_c).sum() / union if union else 0.0
        if q.mean() >= cfg.min_text_share and iou > best_iou:
            best, best_iou = i, iou
    return best


def color_filter(lab, m_c, p, q, outer_pixels, cfg=TeacherConfig()):
    """Same-colour mask V (Algorithm 3): the part of M_c whose colour is that of the text the reference found.

    lab: CIELAB crop; p, q: reference probabilities and text (p > 0.5) in the box; outer_pixels: colours of the band
    just outside the box, which count as background.
    """
    seeds = lab[p > cfg.p_seed]
    if len(seeds) < 10:  # too few confident strokes to tell the text colour
        return m_c
    text_centres = _fit_centres(seeds, 2, cfg)
    away = ~cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    background = lab[(p < cfg.p_background) & away]
    if len(outer_pixels):
        background = np.concatenate([outer_pixels, background])
    if len(background) >= 10:
        background_centres = _fit_centres(background, 3, cfg)
    else:
        background_centres = np.median(lab[_border_ring(*p.shape)], 0)[None]
    pixels = lab.reshape(-1, 3)
    d_text, d_background = _min_distance(pixels, text_centres), _min_distance(pixels, background_centres)
    same_colour = (d_text < cfg.color_margin * d_background).reshape(p.shape)
    return _denoise(same_colour & m_c, cfg)


def merge_components(v, p, q, cfg=TeacherConfig()):
    """Teacher mask of one box from V and the reference (Algorithm 4)."""
    h, w = v.shape
    n, comp, stats, _ = cv2.connectedComponentsWithStats(v.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    recognised = np.bincount(comp[q], minlength=n) >= cfg.overlap * area
    recognised[0] = False
    missed = ~recognised
    missed[0] = False
    x, y, bw, bh = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    missed &= ~((x == 0) | (y == 0) | (x + bw == w) | (y + bh == h))  # artifacts at the box border
    if recognised.any():  # blobs much larger than the characters
        missed &= area <= cfg.max_missed_area * np.median(area[recognised])
    return (recognised[comp] & (p > cfg.p_edge)) | missed[comp] | q


def teacher_mask(rgb, boxes, probs=(), cfg=TeacherConfig()):
    """Teacher mask of an image (Algorithm 1 applied to every box, results pasted back).

    rgb: H x W x 3 uint8; boxes: [x0, y0, x1, y1] in pixels; probs: reference maps of the whole image in [0, 1].
    """
    image_lab = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, ::-1]), cv2.COLOR_BGR2LAB).astype(np.float32)
    H, W = image_lab.shape[:2]
    out = np.zeros((H, W), bool)
    # When no single reference detects text in a box, the pixel-wise maximum of all of them gets one more chance.
    p_max = np.max(probs, 0) if len(probs) else None
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
        x1, y1 = min(int(np.ceil(x1)), W), min(int(np.ceil(y1)), H)
        h, w = y1 - y0, x1 - x0
        if h < 3 or w < 3:
            continue
        lab = image_lab[y0:y1, x0:x1]
        r = max(2, int(round(cfg.band_width * min(h, w))))
        X0, Y0, X1, Y1 = max(0, x0 - r), max(0, y0 - r), min(W, x1 + r), min(H, y1 + r)
        band = np.ones((Y1 - Y0, X1 - X0), bool)
        band[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = False
        outer_pixels = image_lab[Y0:Y1, X0:X1][band]

        mask = color_cluster(lab, cfg)
        if len(probs):
            best = pick_reference(mask, [q[y0:y1, x0:x1] for q in probs], cfg)
            p = (probs[best] if best is not None else p_max)[y0:y1, x0:x1]
            q = p > cfg.p_text
            if q.mean() >= cfg.min_text_share:
                v = color_filter(lab, mask, p, q, outer_pixels, cfg)
                mask = merge_components(v, p, q, cfg)
        out[y0:y1, x0:x1] |= mask
    return out


def _run(args):
    row, out_dir, prob_dirs = args
    name = file_name(row["id"])
    path = os.path.join(out_dir, name)
    if os.path.exists(path):
        return 0
    rgb = np.asarray(Image.open(row["image"]).convert("RGB"))
    probs = []
    for d in prob_dirs:
        q = os.path.join(d, name)
        if os.path.exists(q):
            a = np.asarray(Image.open(q)).astype(np.float32) / 255
            if a.shape != rgb.shape[:2]:
                a = cv2.resize(a, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            probs.append(a)
    cv2.imwrite(path, teacher_mask(rgb, row.get("boxes") or [], probs).astype(np.uint8) * 255)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="JSON lines with id, image and boxes")
    ap.add_argument("--prob", nargs="*", default=[], help="folders of reference probability maps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = read_manifest(a.manifest)
    with Pool(a.workers) as pool:
        n = sum(pool.imap_unordered(_run, [(r, a.out, a.prob) for r in rows], chunksize=2))
    print(f"{a.out}: wrote {n} masks")


if __name__ == "__main__":
    main()
