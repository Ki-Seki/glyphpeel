"""Run GlyphPeel on images: one forward pass per 1024 x 1024 window at the image's own resolution.

Windows step by 768 px (smaller images are padded); logits are averaged where windows overlap, then passed
through a sigmoid. A pixel is text where the probability exceeds 0.5.

    python -m glyphpeel.infer --model BASE [--checkpoint CKPT] --manifest M.jsonl --out DIR [--prob]
    python -m glyphpeel.infer --model BASE [--checkpoint CKPT] --image a.png b.jpg --out DIR
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from .io import file_name, read_manifest
from .model import MEAN, STD, load_model

TILE, STRIDE = 1024, 768


def window_starts(n):
    if n <= TILE:
        return [0]
    return sorted(set(list(range(0, n - TILE, STRIDE)) + [n - TILE]))


@torch.no_grad()
def predict(model, image, batch=4):
    """Text probability of every pixel of a PIL image, as a float32 H x W array."""
    device = next(model.parameters()).device
    a = np.asarray(image.convert("RGB"), np.float32) / 255.0
    H, W = a.shape[:2]
    logit_sum = np.zeros((H, W), np.float32)
    count = np.zeros((H, W), np.float32)
    corners = [(y, x) for y in window_starts(H) for x in window_starts(W)]
    mean, std = MEAN.to(device), STD.to(device)
    for i in range(0, len(corners), batch):
        chunk = corners[i : i + batch]
        tiles = np.zeros((len(chunk), TILE, TILE, 3), np.float32)
        for j, (y, x) in enumerate(chunk):
            t = a[y : y + TILE, x : x + TILE]
            tiles[j, : t.shape[0], : t.shape[1]] = t
        z = model((torch.from_numpy(tiles).permute(0, 3, 1, 2).to(device) - mean) / std)[-1][:, 0].float().cpu().numpy()
        for j, (y, x) in enumerate(chunk):
            h, w = min(TILE, H - y), min(TILE, W - x)
            logit_sum[y : y + h, x : x + w] += z[j, :h, :w]
            count[y : y + h, x : x + w] += 1
    return 1.0 / (1.0 + np.exp(-np.clip(logit_sum / np.maximum(count, 1), -30, 30)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="Hub id or folder of the network (see glyphpeel.model)")
    ap.add_argument("--checkpoint", help="training checkpoint to load on top (.pt)")
    ap.add_argument("--manifest", help="JSON lines with id and image")
    ap.add_argument("--image", nargs="*", default=[], help="image files, instead of a manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prob", action="store_true", help="also write the probability maps to OUT/prob")
    ap.add_argument("--device", help="cuda or cpu; by default the GPU when there is one")
    a = ap.parse_args()
    rows = read_manifest(a.manifest) if a.manifest else []
    rows += [{"id": os.path.splitext(os.path.basename(p))[0], "image": p} for p in a.image]
    os.makedirs(os.path.join(a.out, "prob") if a.prob else a.out, exist_ok=True)
    model = load_model(a.model, a.checkpoint, a.device)
    on_gpu = next(model.parameters()).is_cuda
    seconds = []
    for r in rows:
        name = file_name(r["id"])
        image = Image.open(r["image"]).convert("RGB")
        if on_gpu:
            torch.cuda.synchronize()
        t = time.time()
        p = predict(model, image)
        if on_gpu:
            torch.cuda.synchronize()
        seconds.append(time.time() - t)
        Image.fromarray(((p > 0.5) * 255).astype(np.uint8)).save(os.path.join(a.out, name))
        if a.prob:
            Image.fromarray((p * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, "prob", name))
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
    print(f"{a.out}: {len(seconds)} images, mean {np.mean(seconds):.3f} s")


if __name__ == "__main__":
    main()
