"""What the baseline runners share.

Every runner is started as

    python baselines/run_<name>.py --manifest M.jsonl --out DIR ...

and writes one mask per manifest row: DIR/<id>.png, 8-bit with 255 = text, the size of the image (see glyphpeel.io
for the manifest and the file names). Rows that already have a mask are skipped, so an interrupted run is continued
by starting it again. No box is given to any method: image in, mask out. DIR/timing.json has the seconds per image
of the last run, in the format of glyphpeel.infer.

The official code and the weights of a method are not part of this repository; a runner takes their paths.

The runners import glyphpeel.io from this checkout, so the package need not be installed in a method's environment.
UPOCR needs Python 3.9, so this module, run_upocr.py and glyphpeel/io.py stay importable there. weights.sha256 lists
the checksums of the weights the paper used: sha256sum --ignore-missing -c baselines/weights.sha256, run in the folder
of the downloads.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

# glyphpeel is imported from this checkout when the method's environment does not have it installed.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glyphpeel.io import file_name, read_manifest  # noqa: E402


def parser(doc):
    """The arguments every runner takes; `doc` is the runner's module docstring."""
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="JSON lines with id and image")
    ap.add_argument("--out", required=True, help="folder that receives the masks")
    ap.add_argument("--limit", type=int, default=0, help="only the first K rows of the manifest (trial run)")
    return ap


def use_repo(path):
    """Put the checkout of an upstream repository first on the import path."""
    sys.path.insert(0, os.path.abspath(path))


def pending(a):
    """(row, path of its mask) for the manifest rows that have no mask in a.out yet."""
    rows = read_manifest(a.manifest)
    if a.limit:
        rows = rows[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    paths = [os.path.join(a.out, file_name(r["id"])) for r in rows]
    return [(r, p) for r, p in zip(rows, paths) if not os.path.exists(p)]


def save_mask(path, mask):
    """Boolean H x W array -> 8-bit PNG with 255 = text. The file appears only once it is complete."""
    Image.fromarray(np.asarray(mask, bool).astype(np.uint8) * 255).save(path + ".part", format="PNG")
    os.replace(path + ".part", path)


def resize_mask(mask, size):
    """Boolean mask resized to size = (width, height), nearest neighbour."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127


def run(a, predict):
    """Write the mask of every pending row; predict(image) maps a PIL RGB image to a boolean H x W array.

    An image that fails is reported and left without a mask, and the exit status is then 1. The seconds per image
    are those of predict: reading the image and writing the mask are not counted.
    """
    todo = pending(a)
    seconds, failed = [], 0
    for row, path in todo:
        try:
            image = Image.open(row["image"]).convert("RGB")
            start = time.time()
            mask = np.asarray(predict(image))
            seconds.append(time.time() - start)
            if mask.shape != (image.height, image.width):
                raise ValueError(f"mask is {mask.shape}, image is {(image.height, image.width)}")
            save_mask(path, mask)
        except Exception as e:  # reported; the other images are still done
            failed += 1
            print(f"{row['id']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    print(f"{a.out}: {len(todo) - failed} masks written, {failed} failed", flush=True)
    if seconds:
        with open(os.path.join(a.out, "timing.json"), "w") as f:
            json.dump(
                {
                    "n": len(seconds),
                    "mean_s": round(float(np.mean(seconds)), 3),
                    "p50_s": round(float(np.median(seconds)), 3),
                },
                f,
                indent=1,
            )
    if failed:
        sys.exit(1)


# Image generation services, asked to repaint an image as a mask (run_gemini.py, run_gpt_image.py).

MASK_PROMPT = (
    "Turn this image into a black-and-white text segmentation mask. Paint every pixel that belongs to the "
    "strokes of written characters: letters, digits and Chinese or other scripts, in any font, size or style, "
    "including small and faint text, pure white. Paint everything else pure black: background, photos, people, "
    "shapes, icons, decorations, shadows and outlines that are not part of a character. Keep every character "
    "exactly where it is, with exactly the same size, shape and thickness; do not move, redraw, restyle, add or "
    "remove anything. Output only the mask."
)


def pad_to_aspect(image, aspect):
    """Paste the image top-left on a black canvas of the given width / height ratio, shrunk to at most 2048 px.

    The services only return fixed aspect ratios. Returns the canvas and (w, h, W, H): the size of the image and
    of the canvas before shrinking, which mask_from_generated needs to cut the image's part out of the answer.
    """
    w, h = image.size
    W, H = (w, round(w / aspect)) if w / h >= aspect else (round(h * aspect), h)
    scale = min(1.0, 2048.0 / max(W, H))
    canvas = Image.new("RGB", (max(1, round(W * scale)), max(1, round(H * scale))), (0, 0, 0))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    canvas.paste(image.resize(size, Image.LANCZOS) if scale < 1.0 else image, (0, 0))
    return canvas, (w, h, W, H)


def mask_from_generated(answer, geometry):
    """Mask of the original image from the generated image: its part of the canvas, resized, thresholded at 0.5."""
    w, h, W, H = geometry
    box = (0, 0, round(answer.width * w / W), round(answer.height * h / H))
    return np.asarray(answer.convert("L").crop(box).resize((w, h), Image.BILINEAR)) > 127


def api_key(variable):
    """The API key in an environment variable; the only place a runner takes a key from."""
    key = os.environ.get(variable)
    if not key:
        sys.exit(f"the environment variable {variable} is not set")
    return key


class PaidCalls:
    """The paid calls of one output folder: one JSON line per call in DIR/calls.jsonl, the returned images in DIR/raw.

    `spent` sums the calls' estimated cost ("cost_est", US dollars), over earlier runs into the folder too.
    `refused` holds the ids whose record satisfies `is_refusal`: images the service will not process. They get no
    mask, which the scorer counts as an empty one, and are not asked for again.
    """

    def __init__(self, a, is_refusal):
        self.a, self.is_refusal = a, is_refusal
        self.raw_dir = os.path.join(a.out, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.path = os.path.join(a.out, "calls.jsonl")
        self.spent, self.refused = 0.0, set()
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    self._count(json.loads(line))

    def _count(self, record):
        self.spent += record.get("cost_est", 0.0)
        if self.is_refusal(record):
            self.refused.add(record["id"])

    def unanswered(self):
        """(row, path of its mask) for the manifest rows with neither a mask nor a refusal on record."""
        return [(row, path) for row, path in pending(self.a) if row["id"] not in self.refused]

    def raw_path(self, row):
        return os.path.join(self.raw_dir, file_name(row["id"]))

    def add(self, row, path, mask, record):
        """Keep the outcome of one call: the mask, if the call gave one, and the call's line in the log."""
        if mask is not None:
            save_mask(path, mask)
        record = {"id": row["id"], **record}
        with open(self.path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._count(record)

    def finish(self):
        """Print the totals and exit: 0 when every image has a mask or a refusal on record, otherwise 3."""
        left = len(self.unanswered())
        print(
            f"{self.a.out}: ${self.spent:.2f} spent, {len(self.refused)} refused, {left} without a result", flush=True
        )
        sys.exit(3 if left else 0)
