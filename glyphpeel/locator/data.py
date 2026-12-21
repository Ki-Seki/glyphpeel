"""The public text-box dataset `Ki-Seki/text-box-200k`: rows for training, and a split written out as a manifest.

Splits: train (199,844 images), validation (2,000) and test (100). A row is {"image": RGB JPEG, "boxes": [[x0, y0,
x1, y1], ...]}: integer boxes on a 0-1000 grid, sorted top to bottom then left to right, [] for an image without
text. The training images were shrunk to at most 1,003,520 pixels when the dataset was built (the size
glyphpeel.locator.infer sends); the test images are stored at their own size.

    python -m glyphpeel.locator.data --split test --out DIR [--dataset Ki-Seki/text-box-200k]

writes the images to DIR/test/images/ and the manifest DIR/test.jsonl, whose rows {"id", "image", "width", "height",
"gt_boxes"} hold the boxes in pixels: the input of glyphpeel.locator.infer and the ground truth of
glyphpeel.locator.evaluate.
"""

import argparse
import io
import json
import os

import datasets
from PIL import Image

from . import to_pixels

Image.MAX_IMAGE_PIXELS = None
DATASET = "Ki-Seki/text-box-200k"


def load_rows(split, dataset=DATASET):
    """The rows of one split: {"image": PIL image, "boxes": boxes on the 0-1000 grid}."""
    return datasets.load_dataset(dataset, split=split)


def write_split(split, out, dataset=DATASET):
    """Write the images of a split to OUT/<split>/images and its manifest to OUT/<split>.jsonl; returns the manifest
    path and the number of images."""
    # decode=False gives the stored JPEG as it is, so the image is not re-encoded
    rows = load_rows(split, dataset).cast_column("image", datasets.Image(decode=False))
    folder = os.path.abspath(os.path.join(out, split, "images"))
    os.makedirs(folder, exist_ok=True)
    manifest = os.path.join(out, split + ".jsonl")
    with open(manifest, "w") as f:
        for i, row in enumerate(rows):
            image_id = f"{split}_{i:06d}"
            path = os.path.join(folder, image_id + ".jpg")
            with open(path, "wb") as g:
                g.write(row["image"]["bytes"])
            width, height = Image.open(io.BytesIO(row["image"]["bytes"])).size
            f.write(
                json.dumps(
                    {
                        "id": image_id,
                        "image": path,
                        "width": width,
                        "height": height,
                        "gt_boxes": to_pixels(row["boxes"], width, height),
                    }
                )
                + "\n"
            )
    return manifest, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--out", required=True, help="root folder: OUT/<split>.jsonl and OUT/<split>/images are written")
    ap.add_argument("--dataset", default=DATASET, help="Hugging Face dataset to read")
    a = ap.parse_args()
    manifest, n = write_split(a.split, a.out, a.dataset)
    print(f"{manifest}: {n} images")


if __name__ == "__main__":
    main()
