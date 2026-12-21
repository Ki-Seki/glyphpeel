"""Score prediction folders on benchmark sets and compare methods with a paired bootstrap.

    python -m glyphpeel.evaluate \
        --set hiertext=bench/hiertext/test.jsonl --set was_r=bench/was_r/test.jsonl ... \
        --pred glyphpeel=preds/{set}/glyphpeel --pred hisam=preds/{set}/hisam \
        [--ref glyphpeel] [--inside-boxes textlogo3k] [--out scores.json]

Each --pred is NAME=FOLDER with {set} standing for the set's name; a folder holds one mask per image (see
glyphpeel.io). A missing mask counts as an empty prediction. Every metric is reported per set; the mean over the
sets weighs each set equally. With --ref, every other method also gets its difference to that one: the difference
of the two means, with the 95% interval of a paired bootstrap.
--inside-boxes names sets whose ground truth labels only part of the text and whose manifest has no "gt_ignore":
scoring is then restricted to the ground-truth boxes enlarged by 10% (TextLogo3K: only the title is annotated).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .io import file_name, load_mask, read_manifest
from .metrics import bootstrap, bootstrap_draws, image_counts, interval, summarize


def _one(args):
    row, folders, inside_boxes = args
    gt = load_mask(row["gt_mask"])
    ignore = load_mask(row["gt_ignore"], gt.shape) if row.get("gt_ignore") else None
    out = []
    for folder in folders:
        pred = load_mask(os.path.join(folder, file_name(row["id"])), gt.shape)
        if pred is None:
            pred = np.zeros_like(gt)
        out.append(image_counts(gt, pred, row.get("gt_boxes"), ignore, inside_boxes))
    return out


def score_set(rows, folders, inside_boxes=False, workers=24):
    """Per-image counts of every prediction folder on one set: {folder: N x 6 array}."""
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, [(r, folders, inside_boxes) for r in rows], chunksize=2))
    return {f: np.array([x[i] for x in res], float) for i, f in enumerate(folders)}


def compare(sets, methods, ref=None, inside_boxes=(), n_boot=1000, workers=24):
    """sets: {name: manifest rows}; methods: {name: folder pattern with {set}}. Returns the scores as a dict."""
    counts = {m: [] for m in methods}
    for name, rows in sets.items():
        folders = {m: pattern.format(set=name) for m, pattern in methods.items()}
        per_folder = score_set(rows, list(folders.values()), name in inside_boxes, workers)
        for m in methods:
            counts[m].append(per_folder[folders[m]])
    draws = bootstrap_draws([len(rows) for rows in sets.values()], n_boot)
    boots = {m: bootstrap(counts[m], draws) for m in methods}  # per method: fgIoU, miss rate and F of every draw
    per_set = {m: {name: summarize(c) for name, c in zip(sets, counts[m])} for m in methods}
    mean = {
        m: {k: float(np.mean([d[k] for d in per_set[m].values()])) for k in ("fgiou", "f", "p", "r", "miss")}
        for m in methods
    }
    out = {"sets": list(sets), "ref": ref, "methods": {}}
    for m in methods:
        fg, miss, f = boots[m]
        res = {
            "per_set": {s: {k: round(v, 4) for k, v in d.items()} for s, d in per_set[m].items()},
            "mean": {k: round(v, 4) for k, v in mean[m].items()},
            "fgiou_ci": [round(x, 4) for x in interval(fg)],
            "f_ci": [round(x, 4) for x in interval(f)],
            "miss_ci": [round(x, 4) for x in interval(miss)],
        }
        if ref and m != ref:
            for i, key in enumerate(("fgiou", "miss", "f")):
                res[f"{key}_diff"] = round(mean[m][key] - mean[ref][key], 4)
                res[f"{key}_diff_ci"] = [round(x, 4) for x in interval(boots[m][i] - boots[ref][i])]
        out["methods"][m] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", action="append", required=True, metavar="NAME=MANIFEST", help="benchmark set (repeat)")
    ap.add_argument(
        "--pred", action="append", required=True, metavar="NAME=FOLDER", help="method (repeat); {set} in the path"
    )
    ap.add_argument("--ref", help="method the differences are taken against")
    ap.add_argument("--inside-boxes", default="", help="comma-separated sets scored only inside their boxes")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", help="write the scores as JSON")
    a = ap.parse_args()
    sets = {name: read_manifest(path) for name, path in (x.split("=", 1) for x in a.set)}
    methods = dict(x.split("=", 1) for x in a.pred)
    res = compare(sets, methods, a.ref, set(filter(None, a.inside_boxes.split(","))), a.n_boot, a.workers)
    print("cells: fgIoU / F-score / word miss rate")
    print(f"{'method':24s} " + " ".join(f"{s[:16]:>18s}" for s in sets) + "   mean fgIoU [95% CI]")
    for m, r in res["methods"].items():
        cells = " ".join(f"{d['fgiou']:6.1f}/{d['f']:4.1f}/{d['miss']:4.1f}%" for d in r["per_set"].values())
        diff = (
            f"   {r['fgiou_diff']:+.1f} [{r['fgiou_diff_ci'][0]:+.1f}, {r['fgiou_diff_ci'][1]:+.1f}] vs {a.ref}"
            if "fgiou_diff" in r
            else ""
        )
        print(f"{m:24s} {cells}   {r['mean']['fgiou']:5.1f} [{r['fgiou_ci'][0]:.1f}, {r['fgiou_ci'][1]:.1f}]{diff}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
