"""WeVisOne-VL-4B as a zero-shot text segmenter, with the official code of https://github.com/Tencent/WeVisOne-VL.

    python baselines/run_wevisone.py --manifest M.jsonl --out DIR --model WEVISONE_VL_4B [--repo WEVISONE_VL] \
        [--queries word,letter] [--threshold 0.7]

Each query is the repository's documented single-image call, predict(image, task="segmentation", query=...), with
its defaults: the model writes one box per instance and its pixel decoder returns one probability map per
instance. As in the official referring-segmentation evaluation the maps are resized to the image and merged by
pixel-wise maximum; the maximum is then taken over the queries as well, and text is where it reaches --threshold.
Probabilities are compared in 8 bits, round(255 p) >= ceil(255 t), the precision at which the threshold was chosen.

--model is a local copy of tencent/WeVisOne-VL-4B at revision 6b44a45. --repo is only needed when the wevisone_vl
package of the official repository is not installed.

Ran with Python 3.12, torch 2.11.0, torchvision 0.26.0, transformers 5.12.1, accelerate 1.14.0, qwen_vl_utils 0.0.14
and the other pins of the repository's pyproject.toml, the package installed with pip install --no-deps -e.
"""

import math

import common

MAX_NEW_TOKENS = 4096  # the engine's default


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--repo", help="checkout of the official repository, if its package is not installed")
    ap.add_argument("--model", required=True, help="folder with the WeVisOne-VL-4B weights")
    ap.add_argument("--queries", default="word,letter", help="query phrases, comma-separated")
    ap.add_argument("--threshold", type=float, default=0.7)
    a = ap.parse_args()
    queries = [q.strip() for q in a.queries.split(",") if q.strip()]
    cut = math.ceil(255 * a.threshold - 1e-9)

    import numpy as np
    import torch.nn.functional as F

    if a.repo:
        common.use_repo(a.repo)
    from wevisone_vl import WeVisOneVL

    engine = WeVisOneVL(a.model, backend="transformers")

    def merged(logits, height, width):
        # The engine's own resize of a batch of instance logits, but only their maximum leaves the GPU: the engine
        # would keep one full-size map per instance, hundreds for a dense page, of which only the maximum is used.
        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits[:, 0]
        if logits.ndim == 2:
            logits = logits[None]
        p = F.interpolate(logits.float().sigmoid()[None], size=(height, width), mode="bilinear", align_corners=False)
        return [p[0].amax(0).cpu().numpy().astype(np.float32)]

    engine._masks_from_logits = merged

    def predict(image):
        best = np.zeros((image.height, image.width), np.uint8)
        for query in queries:
            maps = engine.predict(image, task="segmentation", query=query, max_new_tokens=MAX_NEW_TOKENS).masks
            if maps:
                p = np.max(np.stack(maps), axis=0)
                if p.shape != best.shape:
                    raise ValueError(f"map is {p.shape}, image is {best.shape}")
                best = np.maximum(best, np.rint(np.clip(p, 0, 1) * 255).astype(np.uint8))
        return best >= cut

    common.run(a, predict)


if __name__ == "__main__":
    main()
