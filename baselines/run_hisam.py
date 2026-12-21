"""Hi-SAM text segmentation (SAM-TS) as a baseline, with the official code of https://github.com/ymy-k/Hi-SAM.

    python baselines/run_hisam.py --manifest M.jsonl --out DIR --repo HI_SAM \
        --checkpoint sam_tss_h_textseg.pth --model-type vit_h [--sliding]

One pass over the whole image by default; --sliding is the sliding window of the official demo (512 px windows
every 384 px). The mask is the probability map of glyphpeel.teacher.hisam thresholded at 0.5, so the teacher's two
reference models run here exactly as they do in the teacher pipeline.

The checkpoints are the SAM-TS weights the repository's README links; the official code also loads SAM's own ViT-H or
ViT-L weights from the folder that README names. TF32 is on, as it was for the teacher's maps.
Ran with Python 3.10, torch 2.7.1, torchvision 0.22.1, timm 1.0.30, numpy 1.26.4, opencv-python-headless 4.8.0.76,
einops 0.6.1, scipy 1.10.1, shapely 2.0.2, pyclipper 1.3.0 and scikit-image 0.21.0.
"""

import numpy as np

import common
from glyphpeel.teacher import hisam


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--repo", required=True, help="checkout of the official Hi-SAM repository")
    ap.add_argument("--checkpoint", required=True, help="SAM-TS weights, e.g. sam_tss_h_textseg.pth")
    ap.add_argument("--model-type", required=True, choices=["vit_l", "vit_h"], help="backbone of the checkpoint")
    ap.add_argument("--sliding", action="store_true", help="sliding windows instead of the whole image")
    a = ap.parse_args()
    model = hisam.load_model(a.repo, a.checkpoint, a.model_type)
    to_map = hisam.sliding_window_map if a.sliding else hisam.whole_image_map
    common.run(a, lambda image: to_map(model, np.asarray(image)) > 127)


if __name__ == "__main__":
    main()
