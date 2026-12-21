"""Write the benchmark as Parquet files in its published schema, or compare a published copy with the built sets.

    python -m benchmark.export --data bench --langs labels/first --langs-guess labels/guess --out export
    python -m benchmark.export --data bench --langs labels/first --langs-guess labels/guess --verify export
    python -m benchmark.export --data bench --langs ... --langs-guess ... --verify Ki-Seki/text-stroke-seg-bench

--data is the root folder the builders wrote to; --langs and --langs-guess are the folders of the two language
labelling passes (see benchmark.unify). --only hiertext/test,was_r/validation limits the run to some splits.
--out writes OUT/<config>/<split>-0000i-of-0000n.parquet, the layout of the Hugging Face dataset repository. The
image column keeps the bytes of the image file; the two masks are single-channel PNG. Nothing is uploaded.
--verify loads every split from a local export (the dataset card must be in the folder as README.md, since its
header names the configs) or from the Hub, the way a user does, and compares it with the sets under --data: the
columns, the number and order of the rows, and every column of the first, the last and eight random rows.
"""

import argparse
import glob
import os
import random
from io import BytesIO
from multiprocessing import Pool

import numpy as np
from datasets import Dataset, Features, List, Value, load_dataset
from datasets import Image as ImageFeature
from PIL import Image

from glyphpeel.data import CONFIGS, SPLITS, manifest_path
from glyphpeel.io import read_manifest

from .unify import languages, read_labels, unify

SHARD_BYTES = 400 * 2**20
FEATURES = Features(
    {
        "id": Value("string"),
        "image": ImageFeature(),
        "gt_mask": ImageFeature(),
        "gt_ignore": ImageFeature(),
        "width": Value("int32"),
        "height": Value("int32"),
        "langs": List(Value("string")),
        "gt_boxes": List(List(Value("int32"))),
        "gt_box_texts": List(Value("string")),
        "gt_box_legible": List(Value("bool")),
        "meta": Value("string"),
    }
)


def built_sets(data, langs, langs_guess, only):
    """(config, split, manifest rows, langs of every row) of each selected split."""
    for config in CONFIGS:
        for split in SPLITS:
            if only and f"{config}/{split}" not in only.split(","):
                continue
            rows = read_manifest(manifest_path(data, config, split))
            first, guess = read_labels(langs, config, split), read_labels(langs_guess, config, split)
            yield config, split, rows, [languages(config, r, first, guess) for r in rows]


def png(mask):
    b = BytesIO()
    Image.fromarray(mask).save(b, "PNG", optimize=True)
    return b.getvalue()


def encode(args):
    """A manifest row with its langs as a row of the Parquet file, and the bytes it takes."""
    row, langs = args
    if langs is None:
        raise ValueError(f"{row['id']}: no language label")
    u = unify(row, langs)
    with open(u["image"], "rb") as f:
        image = f.read()
    u["image"] = {"bytes": image, "path": os.path.basename(u["image"])}
    u["gt_mask"] = {"bytes": png(u["gt_mask"]), "path": u["id"] + "_mask.png"}
    u["gt_ignore"] = {"bytes": png(u["gt_ignore"]), "path": u["id"] + "_ignore.png"}
    return u, len(image) + len(u["gt_mask"]["bytes"]) + len(u["gt_ignore"]["bytes"])


def export(sets, out, workers):
    with Pool(workers) as pool:
        for config, split, rows, langs in sets:
            folder = os.path.join(out, config)
            os.makedirs(folder, exist_ok=True)
            for old in glob.glob(os.path.join(folder, split + "[-.]*.parquet")):
                os.remove(old)
            parts, batch, size = [], [], 0
            for n, (row, row_bytes) in enumerate(pool.imap(encode, zip(rows, langs), chunksize=4), 1):
                batch.append(row)
                size += row_bytes
                if size >= SHARD_BYTES or n == len(rows):
                    parts.append(os.path.join(folder, f"{split}.part{len(parts):05d}.parquet"))
                    Dataset.from_list(batch, features=FEATURES).to_parquet(parts[-1])
                    batch, size = [], 0
            for i, part in enumerate(parts):
                os.rename(part, os.path.join(folder, f"{split}-{i:05d}-of-{len(parts):05d}.parquet"))
            print(f"{config}/{split}: {len(rows)} rows in {len(parts)} files", flush=True)


def differences(ds, rows, langs, rng):
    """What differs between a loaded split and the built one."""
    if ds.features != FEATURES:
        return [f"columns differ: {ds.features}"]
    if list(ds["id"]) != [str(r["id"]) for r in rows]:
        return [f"ids differ or are in another order ({len(ds)} rows, {len(rows)} built)"]
    found = []
    for i in sorted({0, len(rows) - 1, *rng.sample(range(len(rows)), min(8, len(rows)))}):
        u, x = unify(rows[i], langs[i]), ds[i]
        same = {
            "size": x["image"].size == (u["width"], u["height"]) == (x["width"], x["height"]),
            "image": np.array_equal(
                np.asarray(x["image"].convert("RGB")), np.asarray(Image.open(u["image"]).convert("RGB"))
            ),
            **{k: x[k].mode == "L" and np.array_equal(np.asarray(x[k]), u[k]) for k in ("gt_mask", "gt_ignore")},
            **{k: x[k] == u[k] for k in ("langs", "gt_boxes", "gt_box_texts", "gt_box_legible", "meta")},
        }
        found += [f"row {i} ({rows[i]['id']}): {k}" for k, ok in same.items() if not ok]
    return found


def verify(sets, target):
    if os.path.isdir(target):
        target = os.path.abspath(target)
    rng, total = random.Random(0), 0
    for config, split, rows, langs in sets:
        ds = load_dataset(target, config, split=split)
        found = differences(ds, rows, langs, rng)
        total += len(found)
        print(
            f"{config}/{split}: {len(ds)} rows,",
            "same" if not found else "DIFFERENT: " + "; ".join(found[:6]),
            flush=True,
        )
    print("differences found:", total)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="root folder of the built sets")
    ap.add_argument("--langs", required=True, help="folder of the first language labelling pass")
    ap.add_argument("--langs-guess", required=True, help="folder of the second language labelling pass")
    ap.add_argument("--only", help="comma-separated config/split to limit the run to")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", help="folder to write the Parquet files to")
    target.add_argument("--verify", help="local export folder or Hub dataset to compare with the built sets")
    a = ap.parse_args()
    sets = built_sets(a.data, a.langs, a.langs_guess, a.only)
    if a.verify:
        verify(sets, a.verify)
    else:
        export(sets, a.out, a.workers)
