"""One split of the benchmark as files: images, ground-truth masks, not-scored masks and a manifest.

    python -m glyphpeel.data --config hiertext --split test --out bench

The eight benchmarks are published in one schema as the Hugging Face dataset Ki-Seki/text-stroke-seg-bench
(configs hiertext, was_r, textlogo3k, icdar13_fst, coco_ts, mlt_s, crello, mld_ts; splits test and validation).
The dataset is gated: accept its terms on its page and log in (hf auth login) before the first download.
A split is written as
    OUT/<config>/<split>.jsonl        the manifest (see glyphpeel.io), with gt_boxes, gt_box_texts and langs
    OUT/<config>/<split>/images/      the original image files
    OUT/<config>/<split>/masks/       ground truth, 255 = text
    OUT/<config>/<split>/ignore/      255 = not scored; only images that have such pixels get a file and "gt_ignore"
and is scored with: python -m glyphpeel.evaluate --set hiertext=bench/hiertext/test.jsonl ...
The builders in benchmark/ write the same layout from the official downloads.
"""

import argparse
import json
import os

import numpy as np

from .io import file_name, save_mask

REPO = "Ki-Seki/text-stroke-seg-bench"
CONFIGS = ("hiertext", "was_r", "textlogo3k", "icdar13_fst", "coco_ts", "mlt_s", "crello", "mld_ts")
SPLITS = ("test", "validation")


def manifest_path(out, config, split):
    return os.path.join(out, config, split + ".jsonl")


class SplitWriter:
    """Writes one split under a root folder, in the layout of the module docstring."""

    def __init__(self, out, config, split):
        self.manifest = os.path.abspath(manifest_path(out, config, split))
        self.folder = self.manifest[: -len(".jsonl")]
        self.rows = []

    def _path(self, kind, name):
        os.makedirs(os.path.join(self.folder, kind), exist_ok=True)
        return os.path.join(self.folder, kind, name)

    def add(self, image_id, image_name, image_bytes, gt, ignore=None, **fields):
        """Write the files of one image and add its manifest row. gt and ignore are boolean H x W arrays; the other
        fields (gt_boxes, ...) go into the row as they are."""
        row = {
            "id": image_id,
            "image": self._path("images", image_name),
            "width": gt.shape[1],
            "height": gt.shape[0],
            "gt_mask": self._path("masks", file_name(image_id)),
        }
        with open(row["image"], "wb") as f:
            f.write(image_bytes)
        save_mask(row["gt_mask"], gt)
        if ignore is not None and ignore.any():
            row["gt_ignore"] = self._path("ignore", file_name(image_id))
            save_mask(row["gt_ignore"], ignore)
        row.update(fields)
        self.rows.append(row)

    def close(self):
        """Write the manifest and return its path."""
        if len({r["id"] for r in self.rows}) != len(self.rows):
            raise ValueError(f"{self.manifest}: image ids are not unique")
        os.makedirs(os.path.dirname(self.manifest), exist_ok=True)
        with open(self.manifest, "w") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return self.manifest


def load_split(config, split, out, repo=REPO):
    """Download one split from the Hub, write it under out and return its manifest rows."""
    from datasets import Image, load_dataset  # needed only here; the benchmark builders use the rest of the module

    # decode=False gives the stored file as it is, so the image is not re-encoded
    ds = load_dataset(repo, config, split=split).cast_column("image", Image(decode=False))
    w = SplitWriter(out, config, split)
    for x in ds:
        fields = {"gt_boxes": x["gt_boxes"], "langs": x["langs"]}
        if x["gt_box_texts"] is not None:
            fields["gt_box_texts"] = x["gt_box_texts"]
        w.add(
            x["id"],
            os.path.basename(x["image"]["path"]),
            x["image"]["bytes"],
            np.asarray(x["gt_mask"]) > 127,
            np.asarray(x["gt_ignore"]) > 127,
            **fields,
        )
    w.close()
    return w.rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, choices=CONFIGS)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--out", required=True, help="root folder; the split goes to OUT/<config>/<split>")
    ap.add_argument("--repo", default=REPO, help="Hugging Face dataset to read")
    a = ap.parse_args()
    rows = load_split(a.config, a.split, a.out, a.repo)
    print(
        f"{manifest_path(a.out, a.config, a.split)}: {len(rows)} images, "
        f"{sum('gt_ignore' in r for r in rows)} with not-scored pixels"
    )


if __name__ == "__main__":
    main()
