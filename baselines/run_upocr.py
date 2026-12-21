"""UPOCR as a baseline, with the official code of https://github.com/shannanyinxiang/UPOCR.

    python baselines/run_upocr.py --manifest M.jsonl --out DIR --repo UPOCR --checkpoint upocr.pth [--threshold 0.4]

The model's text segmentation task is run on 512 px windows of the image at its own resolution: one every 384 px
and a last one flush with the border, the image padded when it is smaller than a window. Outputs are averaged
where windows overlap. The text map is the channel mean of the model's last output clamped to [0, 1], and text is
where it exceeds --threshold (0.4 is the official value). The official code needs a Python below 3.10.

upocr.pth is behind the Baidu link of the repository's README. Ran with Python 3.9, torch 2.7.1, torchvision 0.22.1,
timm 0.6.11 and numpy below 2.
"""

import common

WINDOW, STRIDE = 512, 384


def window_starts(n):
    """Top or left edges of the windows along a side of n >= WINDOW pixels."""
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if starts[-1] != n - WINDOW:
        starts.append(n - WINDOW)
    return starts


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--repo", required=True, help="checkout of the official UPOCR repository")
    ap.add_argument("--checkpoint", required=True, help="upocr.pth")
    ap.add_argument("--threshold", type=float, default=0.4)
    a = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F

    common.use_repo(a.repo)
    from models import build_model
    from utils.parser import get_args_parser

    args = get_args_parser().parse_args([])
    args.eval, args.distributed, args.device = True, False, "cuda"
    args.tasks = ["text removal", "tampered text detection", "text segmentation"]  # the order of the official README
    model = build_model(args)
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    model.eval()

    @torch.no_grad()
    def predict(image):
        x = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float().div(255)[None].cuda()
        H, W = x.shape[-2:]
        padded_h, padded_w = max(H, WINDOW), max(W, WINDOW)
        x = F.pad(x, (0, padded_w - W, 0, padded_h - H))
        total = torch.zeros(padded_h, padded_w, device="cuda")
        count = torch.zeros(padded_h, padded_w, device="cuda")
        for top in window_starts(padded_h):
            for left in window_starts(padded_w):
                rows, columns = slice(top, top + WINDOW), slice(left, left + WINDOW)
                output = model(x[:, :, rows, columns], tasks=["text segmentation"])[-1]
                total[rows, columns] += torch.clamp(output, 0, 1).mean(1, keepdim=True)[0, 0]
                count[rows, columns] += 1
        return (total / count)[:H, :W].float().cpu().numpy() > a.threshold

    common.run(a, predict)


if __name__ == "__main__":
    main()
