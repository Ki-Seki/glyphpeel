"""Train the student on tri-state pseudo-labels: stage four.

Each sample is a random 1024 x 1024 crop of an image rescaled by a log-uniform factor in [0.5, 1.25] (padding is
labelled ignore), with light colour jitter and no flipping, since mirrored text is not text. The loss is BCE plus
soft IoU over the pixels that are not ignore, on the final output (weight 1) and the three intermediate decoder
scales (weight 0.5 each). Every --eval-every steps the model is scored on the validation sets and the checkpoint
with the best mean fgIoU becomes best.pt.

GlyphPeel was trained with the defaults below on 80,000 pseudo-labelled images:

    python -m glyphpeel.train --out runs/glyphpeel --base ZhengPeng7/BiRefNet-V2-DIS5K \
        --data pl:train.jsonl --val hiertext=val/hiertext.jsonl --val was_r=val/was_r.jsonl ...

A training manifest row is {"id", "image", "label"} (label: 0 / 1 / 255 PNG from glyphpeel.teacher.labels) or
{"id", "image", "gt_mask"} for fully labelled data. Several sources can be mixed: --data a:A.jsonl,b:B.jsonl
--weights a:1,b:3 draws each sample from a source with those odds.
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .infer import predict
from .io import load_mask, read_manifest
from .metrics import box_region
from .model import MEAN, STD, forward_multiscale, load_model

CROP = 1024
IGNORE = 255


def sample(row, rng):
    """One training crop: image tensor (3 x CROP x CROP, in [0, 1]) and label map (CROP x CROP)."""
    img = Image.open(row["image"]).convert("RGB")
    if "label" in row:
        lab = np.asarray(Image.open(row["label"]))
    else:
        lab = (np.asarray(Image.open(row["gt_mask"]).convert("L")) > 127).astype(np.uint8)
    if lab.shape != (img.height, img.width):
        lab = np.asarray(Image.fromarray(lab).resize(img.size, Image.NEAREST))
    s = math.exp(rng.uniform(math.log(0.5), math.log(1.25)))
    W, H = max(1, round(img.width * s)), max(1, round(img.height * s))
    img = img.resize((W, H), Image.BILINEAR)
    lab = np.asarray(Image.fromarray(lab).resize((W, H), Image.NEAREST))
    x = rng.randint(0, max(W - CROP, 0))
    y = rng.randint(0, max(H - CROP, 0))
    im = np.zeros((CROP, CROP, 3), np.uint8)
    lb = np.full((CROP, CROP), IGNORE, np.uint8)
    crop = np.asarray(img)[y : y + CROP, x : x + CROP]
    im[: crop.shape[0], : crop.shape[1]] = crop
    lb[: crop.shape[0], : crop.shape[1]] = lab[y : y + CROP, x : x + CROP]
    im = im.astype(np.float32) / 255.0
    if rng.random() < 0.8:  # saturation, then contrast and brightness
        grey = im.mean(2, keepdims=True)
        im = (im - grey) * rng.uniform(0.8, 1.2) + grey
        im = (im - im.mean()) * rng.uniform(0.8, 1.2) + im.mean() + rng.uniform(-0.08, 0.08)
    return torch.from_numpy(np.clip(im, 0, 1)).permute(2, 0, 1), torch.from_numpy(lb.astype(np.int64))


class Source(torch.utils.data.IterableDataset):
    """Endless stream of crops from one list of rows."""

    def __init__(self, rows, seed):
        self.rows, self.seed = rows, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 7919)
        while True:
            row = rng.choice(self.rows)
            try:
                yield sample(row, rng)
            except Exception as e:  # an unreadable image must not stop a long run
                print("skip", row.get("id"), type(e).__name__, str(e)[:120], flush=True)


def mixed_batches(sources, weights, batch_size, workers, seed):
    streams = {
        name: iter(
            torch.utils.data.DataLoader(
                Source(rows, seed + i * 101),
                batch_size=None,
                num_workers=max(1, workers // len(sources)),
                prefetch_factor=4,
            )
        )
        for i, (name, rows) in enumerate(sources.items())
    }
    rng = random.Random(seed)
    names = list(sources)
    odds = [weights.get(n, 1.0) for n in names]
    while True:
        xs, ys = zip(*(next(streams[rng.choices(names, odds)[0]]) for _ in range(batch_size)))
        yield torch.stack(xs), torch.stack(ys)


def segmentation_loss(logits, label):
    """BCE + soft IoU over the pixels that are not ignore. label: B x H x W with 0 / 1 / 255."""
    if logits.shape[-2:] != label.shape[-2:]:
        label = F.interpolate(label[:, None].float(), size=logits.shape[-2:], mode="nearest")[:, 0].long()
    valid = (label != IGNORE).float()
    target = (label == 1).float()
    z = logits[:, 0].float()
    bce = (F.binary_cross_entropy_with_logits(z, target, reduction="none") * valid).sum() / valid.sum().clamp(min=1.0)
    p = torch.sigmoid(z) * valid
    inter = (p * target).sum()
    union = (p + target * valid - p * target).sum()
    return bce + 1.0 - (inter + 1.0) / (union + 1.0)


def validate(model, val_sets, inside_boxes=()):
    """fgIoU of the model on every validation set and their mean. val_sets: {name: manifest rows}."""
    t0 = time.time()
    res = {}
    for name, rows in val_sets.items():
        inter = union = 0
        for r in rows:
            pred = predict(model, Image.open(r["image"]).convert("RGB")) > 0.5
            gt = load_mask(r["gt_mask"])
            if pred.shape != gt.shape:
                pred = np.asarray(Image.fromarray(pred).resize(gt.shape[::-1], Image.NEAREST))
            if r.get("gt_ignore"):
                ignore = load_mask(r["gt_ignore"], gt.shape)
                gt, pred = gt & ~ignore, pred & ~ignore
            if name in inside_boxes:
                keep = box_region(r.get("gt_boxes"), *gt.shape)
                gt, pred = gt & keep, pred & keep
            inter += int((gt & pred).sum())
            union += int((gt | pred).sum())
        res[name] = round(100.0 * inter / max(union, 1), 2)
    res["mean"] = round(float(np.mean([res[n] for n in val_sets])), 2)
    res["eval_sec"] = round(time.time() - t0, 1)
    return res


def save_and_select(model, opt, sched, step, log, out, keep_after):
    torch.save({"model": model.state_dict(), "step": step}, f"{out}/step_{step}.pt")
    torch.save(
        {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "log": log},
        f"{out}/last.pt",
    )
    evals = [e for e in log if "val" in e]
    if evals:
        best = max(evals, key=lambda e: e["val"]["mean"])
        for e in evals:  # keep the best, the latest and the late checkpoints; drop the other early ones
            path = f"{out}/step_{e['step']}.pt"
            if e["step"] not in (best["step"], step) and e["step"] < keep_after and os.path.exists(path):
                os.remove(path)
        if os.path.lexists(f"{out}/best.pt"):
            os.remove(f"{out}/best.pt")
        os.symlink(f"step_{best['step']}.pt", f"{out}/best.pt")
    with open(f"{out}/log.json", "w") as f:
        json.dump(log, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="run folder: checkpoints, best.pt, log.json")
    ap.add_argument("--base", default="ZhengPeng7/BiRefNet-V2-DIS5K", help="network to start from (Hub id or folder)")
    ap.add_argument("--data", required=True, help="NAME:MANIFEST[,NAME:MANIFEST...]")
    ap.add_argument("--weights", default="", help="NAME:WEIGHT[,...] sampling odds of the sources (default equal)")
    ap.add_argument("--val", action="append", default=[], metavar="NAME=MANIFEST", help="validation set (repeat)")
    ap.add_argument(
        "--inside-boxes", default="", help="validation sets scored only inside their boxes, e.g. textlogo3k"
    )
    ap.add_argument("--init", default="", help="checkpoint to continue from instead of the base weights")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4, help="peak learning rate of the decoder")
    ap.add_argument("--bb-lr-mult", type=float, default=0.1, help="backbone learning rate = lr x this")
    ap.add_argument("--unfreeze-last-n", type=int, default=6, help="backbone blocks left trainable")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--keep-after", type=int, default=16000, help="keep every evaluated checkpoint from this step on")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt if it exists")
    a = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    os.makedirs(a.out, exist_ok=True)
    sources = {name: read_manifest(path) for name, path in (item.split(":", 1) for item in a.data.split(","))}
    weights = {k: float(v) for k, v in (x.split(":") for x in a.weights.split(",") if x)}
    val_sets = {name: read_manifest(path) for name, path in (item.split("=", 1) for item in a.val)}
    inside_boxes = set(filter(None, a.inside_boxes.split(",")))
    print({k: len(v) for k, v in sources.items()}, "weights", weights or "equal", flush=True)

    torch.manual_seed(a.seed)
    model = load_model(a.base, train=True, unfreeze_last_n=a.unfreeze_last_n)
    resuming = a.resume and os.path.exists(f"{a.out}/last.pt")
    if a.init and not resuming:
        model.load_state_dict(torch.load(a.init, map_location="cuda", weights_only=False)["model"], strict=True)
        print("init from", a.init, flush=True)

    backbone = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bb.")]
    decoder = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bb.")]
    print(
        f"trainable: decoder {sum(p.numel() for p in decoder) / 1e6:.2f}M (lr {a.lr:.1e}), "
        f"backbone {sum(p.numel() for p in backbone) / 1e6:.2f}M (lr {a.lr * a.bb_lr_mult:.1e})",
        flush=True,
    )
    groups = [{"params": decoder, "lr": a.lr}]
    if backbone:
        groups.append({"params": backbone, "lr": a.lr * a.bb_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, then cosine decay to zero
        opt, lambda s: min(1.0, (s + 1) / max(a.warmup, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    )

    step, log = 0, []
    if resuming:
        ck = torch.load(f"{a.out}/last.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, log = ck["step"], ck["log"]
        print(f"resumed at step {step}", flush=True)

    batches = mixed_batches(sources, weights, a.bs, a.workers, a.seed + step)
    mean, std = MEAN.cuda(), STD.cuda()
    t0, running = time.time(), []
    model.train()
    while step < a.steps:
        x, y = next(batches)
        x, y = (x.cuda(non_blocking=True) - mean) / std, y.cuda(non_blocking=True)
        outs = forward_multiscale(model, x)
        loss = sum((1.0 if i == len(outs) - 1 else 0.5) * segmentation_loss(o, y) for i, o in enumerate(outs))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder + backbone, 1.0)
        opt.step()
        sched.step()
        step += 1
        running.append(loss.item())
        if step % 100 == 0:
            print(
                f"step {step} loss {np.mean(running):.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"{(time.time() - t0) / 100:.2f}s/step",
                flush=True,
            )
            log.append({"step": step, "loss": float(np.mean(running))})
            running, t0 = [], time.time()
        if step % a.eval_every == 0 or step == a.steps:
            if val_sets:
                model.eval()
                with torch.no_grad():
                    ev = validate(model, val_sets, inside_boxes)
                model.train()
                log.append({"step": step, "val": ev})
                print(f"validation step {step} {ev}", flush=True)
            save_and_select(model, opt, sched, step, log, a.out, a.keep_after)
            t0 = time.time()
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
