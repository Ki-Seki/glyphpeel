"""Text boxes for the images of a manifest, from a box locator served by vLLM.

    vllm serve Ki-Seki/Qwen3.5-2B-Box --dtype bfloat16 --max-model-len 8192 --max-num-seqs 64 --seed 0 \
        --limit-mm-per-prompt '{"image": 1, "video": 0}'
    python -m glyphpeel.locator.infer --manifest M.jsonl --out boxes.jsonl --model Ki-Seki/Qwen3.5-2B-Box \
        [--url http://127.0.0.1:8000/v1/chat/completions] [--workers 32] [--limit N]

An image is read as stored (EXIF rotation is not applied) and, if it has more than MAX_PIXELS pixels, shrunk to that
size before it is sent, as the training images were; boxes are normalised, so they map back to the original image
unchanged. The reply is a JSON list of [x0, y0, x1, y1] on a 0-1000 grid: complete boxes are salvaged from a reply
cut at the token limit, and repetition loops are removed (drop_loops).

OUT is the manifest with "boxes" in pixels of the original image, plus "error" (None, or why the image has no boxes),
"finish_reason", "completion_tokens" and "seconds" per row; the raw replies go to OUT.raw/. Rows are appended as
they finish, so a run can be resumed: rows with an error are redone. When the run ends OUT holds one row per image
in manifest order, the input of glyphpeel.teacher. "seconds" is the latency of a single image only with --workers 1.
"""

import argparse
import base64
import io
import json
import math
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from ..io import read_manifest
from . import PROMPT, iou, to_pixels

Image.MAX_IMAGE_PIXELS = None
MAX_PIXELS = 1003520  # the size the training images were shrunk to
BOX = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")


def drop_loops(boxes, truncated, thr=0.5, min_run=3):
    """Exact repeats are always dropped. In a reply that ran to the token limit (about 1% of replies: the model got
    stuck repeating a box or sliding it a step at a time), a run of min_run or more consecutive boxes that each overlap
    the previous one by IoU > thr also keeps only its first box. Replies that ended on their own keep such runs: there
    they are usually real, e.g. one too-tall box per line of a handwritten page."""
    out, i = [], 0
    while i < len(boxes):
        j = i
        while truncated and j + 1 < len(boxes) and iou(boxes[j], boxes[j + 1]) > thr:
            j += 1
        out.extend(boxes[i : j + 1] if j - i + 1 < min_run else boxes[i : i + 1])
        i = j + 1
    seen, uniq = set(), []
    for b in out:
        if tuple(b) not in seen:
            seen.add(tuple(b))
            uniq.append(b)
    return uniq


def parse(content, width, height, truncated=False):
    """Boxes in original-image pixels from a reply (0-1000 grid), with repeats and (if truncated) loops removed."""
    boxes = []
    for m in BOX.finditer(content):
        x0, y0, x1, y1 = [min(max(float(v), 0.0), 1000.0) for v in m.groups()]
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            boxes.append([x0, y0, x1, y1])
    return to_pixels(drop_loops(boxes, truncated), width, height)


def jpeg_base64(image):
    """An RGB image as it is sent to the model: at most MAX_PIXELS pixels, JPEG, base64."""
    W, H = image.size
    if W * H > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (W * H))
        image = image.resize((max(int(W * s), 1), max(int(H * s), 1)), Image.BICUBIC)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def locate(row, url, model, max_tokens, raw_dir):
    """One request: the manifest row with the boxes of its image, or with the error that left it without boxes."""
    t0 = time.time()
    out = dict(row, boxes=[], error=None, finish_reason=None, completion_tokens=None)
    try:
        image = Image.open(row["image"]).convert("RGB")
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg_base64(image)}},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
        }
        request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        reply = json.load(urllib.request.urlopen(request, timeout=900))
        choice = reply["choices"][0]
        content = choice["message"]["content"] or ""
        with open(os.path.join(raw_dir, row["id"].replace("/", "__") + ".txt"), "w") as f:
            f.write(content)
        out["finish_reason"] = choice.get("finish_reason")
        out["boxes"] = parse(content, *image.size, truncated=out["finish_reason"] == "length")
        out["completion_tokens"] = reply.get("usage", {}).get("completion_tokens")
        if not out["boxes"] and content.strip() != "[]":
            out["error"] = "no boxes parsed"
    except Exception as e:  # keep going; the row records the error
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    out["seconds"] = round(time.time() - t0, 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="JSON lines with id and image")
    ap.add_argument("--out", required=True, help="the manifest with boxes (JSON lines)")
    ap.add_argument("--model", required=True, help="name the model is served under")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions", help="chat completions endpoint")
    ap.add_argument("--workers", type=int, default=32, help="concurrent requests; 1 to measure latency")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images")
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    rows = read_manifest(a.manifest)
    done = {q["id"] for q in read_manifest(a.out) if not q.get("error")} if os.path.exists(a.out) else set()
    todo = [r for r in rows[: a.limit or None] if r["id"] not in done]
    raw_dir = a.out + ".raw"
    os.makedirs(raw_dir, exist_ok=True)
    lock = threading.Lock()
    t0 = time.time()
    with open(a.out, "a") as f:

        def one(row):
            q = locate(row, a.url, a.model, a.max_tokens, raw_dir)
            with lock:
                f.write(json.dumps(q) + "\n")
                f.flush()

        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
    seconds = time.time() - t0
    # a row that failed and was redone is in the file twice: keep the last row of every image, in manifest order
    last = {q["id"]: q for q in read_manifest(a.out)}
    kept = [last[r["id"]] for r in rows if r["id"] in last]
    with open(a.out + ".tmp", "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in kept)
    os.replace(a.out + ".tmp", a.out)
    failed = sum(bool(q.get("error")) for q in kept)
    print(f"{a.out}: {len(todo)} images in {seconds:.0f} s; {len(kept)} rows, {failed} with an error", flush=True)


if __name__ == "__main__":
    main()
