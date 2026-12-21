"""SAM 3 with concept prompts as a baseline, with the official code of https://github.com/facebookresearch/sam3.

    python baselines/run_sam3.py --manifest M.jsonl --out DIR --checkpoint sam3.pt [--repo SAM3] \
        [--prompts word,letter] [--threshold 0.3]

For each prompt the official image processor returns instance masks with scores; the instances scoring at least
--threshold are united, and the mask is the union over the prompts. --repo is only needed when the sam3 package
of the official repository is not installed.

The paper's run used sam3.pt from huggingface.co/1038lab/sam3, a mirror with the size of the gated official file,
with Python 3.12, torch 2.7.1 and torchvision 0.22.1.
"""

import common


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--repo", help="checkout of the official SAM 3 repository, if its package is not installed")
    ap.add_argument("--checkpoint", required=True, help="sam3.pt")
    ap.add_argument("--prompts", default="word,letter", help="concept prompts, comma-separated")
    ap.add_argument("--threshold", type=float, default=0.3, help="lowest score of an instance that counts")
    a = ap.parse_args()
    prompts = a.prompts.split(",")

    import numpy as np
    import torch

    if a.repo:
        common.use_repo(a.repo)
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(checkpoint_path=a.checkpoint, load_from_HF=False)
    processor = Sam3Processor(model, confidence_threshold=a.threshold)

    def predict(image):
        text = np.zeros((image.height, image.width), bool)
        state = processor.set_image(image)
        for prompt in prompts:
            found = processor.set_text_prompt(prompt=prompt, state=state)
            if found.get("scores") is None or not len(found["scores"]):
                continue
            scores, masks = found["scores"].float().cpu().numpy(), found["masks"]
            masks = masks.float().cpu().numpy().reshape(len(scores), -1, *masks.shape[-2:]).max(1) > 0.5
            keep = scores >= a.threshold
            if keep.any():
                union = masks[keep].any(0)
                text |= union if union.shape == text.shape else common.resize_mask(union, image.size)
        return text

    with torch.autocast("cuda", dtype=torch.bfloat16):  # the official ViT casts its activations to bfloat16
        common.run(a, predict)


if __name__ == "__main__":
    main()
