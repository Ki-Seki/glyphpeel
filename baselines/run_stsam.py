"""ST-SAM-B as a baseline, with the official code of https://github.com/leez20/ST-SAM.

    python baselines/run_stsam.py --manifest M.jsonl --out DIR --repo ST_SAM \
        --checkpoint TextSeg-test_best.pth --segformer b1_best_epoch_weights_TextSeg.pth

The model is built from the arguments of the official inference.py: ViT-B with SegFormer-B1, everything else at the
authors' defaults. The mask is the model's high-resolution output for the whole image. The released weights come
in pairs: TextSeg-test_best.pth with b1_best_epoch_weights_TextSeg.pth (trained on TextSeg) and
ICDAR13_FST-test_best.pth with b1_best_epoch_weights_IC13.pth (trained on ICDAR 2013 FST).

Both pairs are in the Drive folder the repository's README links; the authors released ViT-B weights only. The second
pair is in-domain on ICDAR 2013 FST, so the paper runs it on that test set alone. The official code also loads SAM
ViT-B (sam_vit_b_01ec64.pth in the repository's pretrained_checkpoint/) and downloads CLIP ViT-B/32 to ~/.cache/clip
on first use. Ran in the environment of run_hisam.py.
"""

import os
import sys

import common


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--repo", required=True, help="checkout of the official ST-SAM repository")
    ap.add_argument("--checkpoint", required=True, help="ST-SAM weights, e.g. TextSeg-test_best.pth")
    ap.add_argument("--segformer", required=True, help="the SegFormer-B1 weights released with them")
    a = ap.parse_args()

    import numpy as np
    import torch
    from torchvision import transforms

    # The official parser reads sys.argv: whatever is not given here stays at the authors' default.
    sys.argv = [
        "inference.py",
        "--model-type",
        "vit_b",
        "--segformertype",
        "b1",
        "--segformerpath",
        os.path.abspath(a.segformer),
        "--checkpoint",
        os.path.abspath(a.checkpoint),
    ]
    common.use_repo(a.repo)
    started_in = os.getcwd()
    os.chdir(a.repo)  # inference.py is written to be started from the root of its repository
    import inference
    from st_sam.data.dataloader import eval_transforms
    from st_sam.modeling.build import model_registry

    args = inference.get_args_parser()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = model_registry[args.model_type](args=args)
    model.eval().cuda()
    transform = transforms.Compose(eval_transforms)
    os.chdir(started_in)

    @torch.no_grad()
    def predict(image):
        rgb = np.asarray(image)
        sample = transform({"image": rgb, "shape": torch.tensor(rgb.shape[:2])})
        sample["original_size"] = rgb.shape[:2]
        sample["image"] = sample["image"].to(model.device)
        mask = model([sample], multimask_output=False)[4].cpu().squeeze().numpy().astype(bool)
        return mask if mask.shape == rgb.shape[:2] else common.resize_mask(mask, image.size)

    common.run(a, predict)


if __name__ == "__main__":
    main()
