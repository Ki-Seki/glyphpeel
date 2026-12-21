"""Turn a training checkpoint into a model folder that loads like the base model.

The folder gets the base model's config, remote code and licence files, and the checkpoint's weights as
`model.safetensors`; it can be passed to glyphpeel.infer as --model, or uploaded to the Hugging Face Hub.

    python -m glyphpeel.export --base ZhengPeng7/BiRefNet-V2-DIS5K --checkpoint runs/glyphpeel/best.pt --out GlyphPeel/
"""

import argparse
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

# everything of the base snapshot except its weights and its own model card
SKIP = {"model.safetensors", "README.md", ".gitattributes"}


def export(base, checkpoint, out):
    if not os.path.isdir(base):
        from huggingface_hub import snapshot_download

        base = snapshot_download(base)
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(base)):
        src = os.path.join(base, name)
        if name not in SKIP and os.path.isfile(src):
            shutil.copyfile(src, os.path.join(out, name))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    reference = load_file(os.path.join(base, "model.safetensors"))
    assert state.keys() == reference.keys(), "the checkpoint and the base model have different parameters"
    # Weights stay in float32 as trained (the base models ship in half precision): the exported model then gives
    # exactly the predictions of the checkpoint.
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(out, "model.safetensors"))
    return sorted(os.listdir(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="Hub id or folder of the model the training started from")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("\n".join(export(a.base, a.checkpoint, a.out)))


if __name__ == "__main__":
    main()
