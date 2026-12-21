"""Reference probability maps of the teacher pipeline, computed with the official Hi-SAM code.

The later stages (glyphpeel.teacher.extract, glyphpeel.teacher.labels) consult two Hi-SAM text segmentation models:
  l_hiertext_patch   Hi-SAM-L trained on HierText, on sliding windows: 512 px windows every 384 px, each enlarged
                     to 1024 px by Hi-SAM's own preprocessing, the logits summed where windows overlap (the patch
                     mode of the official demo);
  h_textseg          Hi-SAM-H trained on TextSeg, on the whole image (longest side resized to 1024 px).
A map is the sigmoid of the model's high-resolution logits, stored as an 8-bit PNG (p x 255) of the image's size.

    python -m glyphpeel.teacher.hisam --manifest M.jsonl --out DIR --repo HI_SAM \
        --l-hiertext sam_tss_l_hiertext.pth --h-textseg sam_tss_h_textseg.pth

writes DIR/l_hiertext_patch and DIR/h_textseg, the two --prob folders of the later stages. HI_SAM is a checkout of
https://github.com/ymy-k/Hi-SAM and the checkpoints are the SAM-TS weights its README links; neither is part of
this package. Maps that exist are kept, so an interrupted run is continued by starting it again.
"""

import argparse
import contextlib
import os
import sys

import numpy as np
import torch
from PIL import Image

from ..io import file_name, read_manifest

WINDOW, STRIDE = 512, 384


@contextlib.contextmanager
def _working_directory(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def load_model(repo, checkpoint, model_type, device="cuda"):
    """Hi-SAM's text segmentation model (SAM-TS, without the hierarchical detection head), built by the code in `repo`.

    model_type is the backbone of the checkpoint: "vit_l" or "vit_h". Switches TF32 on for the whole process: the
    reference maps were computed with it, and it changes the last bits only.
    """
    repo, checkpoint = os.path.abspath(repo), os.path.abspath(checkpoint)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from hi_sam.modeling.build import model_registry

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    args = argparse.Namespace(
        checkpoint=checkpoint,
        model_type=model_type,
        hier_det=False,
        attn_layers=1,
        prompt_len=12,
        input_size=[1024, 1024],
        device=device,
    )
    with _working_directory(repo):  # as the official scripts, which are started from the root of the repository
        model = model_registry[model_type](args)
    return model.eval().to(device)


@torch.no_grad()
def window_logits(model, windows, batch=8):
    """High-resolution logits (float32, H x W) of each RGB uint8 array in `windows`.

    The image encoder runs on batches of equally sized windows; the mask decoder takes one image embedding at a time.
    """
    from hi_sam.data.transforms import ResizeLongestSide  # importable once load_model has run

    device = next(model.parameters()).device
    resize = ResizeLongestSide(model.image_encoder.img_size)
    logits = [None] * len(windows)
    same_size = {}
    for i, window in enumerate(windows):
        same_size.setdefault(window.shape[:2], []).append(i)
    for size, indices in same_size.items():
        for start in range(0, len(indices), batch):
            chunk = indices[start : start + batch]
            x = torch.stack(
                [torch.as_tensor(resize.apply_image(windows[i]), device=device).permute(2, 0, 1) for i in chunk]
            )
            resized = tuple(x.shape[-2:])
            features = model.image_encoder(model.preprocess(x.float()))
            for j, i in enumerate(chunk):
                embedding = features[j : j + 1]
                prompt = model.modal_aligner(embedding)
                _, high_res, _, _ = model.mask_decoder(
                    image_embeddings=embedding,
                    image_pe=model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=prompt,
                    multimask_output=False,
                )
                logits[i] = model.postprocess_masks(high_res, resized, size)[0, 0].float().cpu().numpy()
    return logits


def _to_uint8(logits):
    p = 1 / (1 + np.exp(-np.clip(np.asarray(logits, np.float32), -30, 30)))
    return (p * 255 + 0.5).astype(np.uint8)


def whole_image_map(model, image):
    """Probability map (uint8, p x 255) of an RGB uint8 array, from one pass over the whole image."""
    return _to_uint8(window_logits(model, [image], batch=1)[0])


def sliding_window_map(model, image, batch=8):
    """Probability map (uint8, p x 255) of an RGB uint8 array, from 512 px windows every 384 px."""
    from demo_hisam import patchify_sliding, unpatchify_sliding  # the window layout of the official demo

    windows, rows, columns = patchify_sliding(image, WINDOW, STRIDE)
    return _to_uint8(unpatchify_sliding(window_logits(model, windows, batch), rows, columns, image.shape[:2]))


def l_hiertext_patch(repo, checkpoint, device="cuda"):
    """The reference l_hiertext_patch: Hi-SAM-L trained on HierText, on sliding windows. Returns image -> map."""
    model = load_model(repo, checkpoint, "vit_l", device)
    return lambda image: sliding_window_map(model, image)


def h_textseg(repo, checkpoint, device="cuda"):
    """The reference h_textseg: Hi-SAM-H trained on TextSeg, on the whole image. Returns image -> map."""
    model = load_model(repo, checkpoint, "vit_h", device)
    return lambda image: whole_image_map(model, image)


def write_maps(to_map, rows, out_dir):
    """Write to_map(image) for every manifest row that has no map in out_dir. Returns the ids that failed."""
    os.makedirs(out_dir, exist_ok=True)
    failed = []
    for row in rows:
        path = os.path.join(out_dir, file_name(row["id"]))
        if os.path.exists(path):
            continue
        try:
            image = np.asarray(Image.open(row["image"]).convert("RGB"))
            Image.fromarray(to_map(image)).save(path + ".part", format="PNG")
            os.replace(path + ".part", path)  # a map appears only once it is complete
        except Exception as e:  # one bad image must not end a run over tens of thousands; it is reported instead
            failed.append(row["id"])
            print(f"{row['id']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="JSON lines with id and image")
    ap.add_argument("--out", required=True, help="folder that receives l_hiertext_patch/ and h_textseg/")
    ap.add_argument("--repo", required=True, help="checkout of the official Hi-SAM repository")
    ap.add_argument("--l-hiertext", required=True, help="Hi-SAM-L HierText checkpoint (sam_tss_l_hiertext.pth)")
    ap.add_argument("--h-textseg", required=True, help="Hi-SAM-H TextSeg checkpoint (sam_tss_h_textseg.pth)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rows = read_manifest(a.manifest)
    failures = 0
    for name, reference, checkpoint in (
        ("l_hiertext_patch", l_hiertext_patch, a.l_hiertext),
        ("h_textseg", h_textseg, a.h_textseg),
    ):
        out_dir = os.path.join(a.out, name)
        failed = write_maps(reference(a.repo, checkpoint, a.device), rows, out_dir)
        print(f"{out_dir}: {len(rows) - len(failed)} of {len(rows)} maps, {len(failed)} failed", flush=True)
        failures += len(failed)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
