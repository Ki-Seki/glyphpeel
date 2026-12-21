"""ConTextV in-context text segmentation as a baseline, with the official code of https://github.com/Ferenas/ConText.

    python baselines/run_contextv.py --manifest M.jsonl --out DIR --repo CONTEXT --checkpoint contextv.pt

This is the official one-shot inference (context_inference.py, not sliding). The query image and one demonstration
(an image, the same image with its text removed, and its text mask) are each resized to 2048 x 2048 and the
demonstration is stacked on top of the query; the mask image the model paints for the query is resized back to the
image and every pixel goes to the nearer of black and white. The official demo draws the demonstration at random
from the ten in the repository's demo_data; here it is always the same one (--prompt-id, a dense printed page), so
that a run can be repeated.

Two things differ from the official code, neither in the values computed:
  - attention is evaluated a few heads at a time and the decoder only for the output that is used (save_memory),
    which cuts the GPU memory a 2048 px input needs; the result was checked against the official forward pass
    at 1024 px;
  - detectron2, fvcore and fairscale, which models_context.py imports for parts this model never uses, are replaced
    by stubs that raise when called (stub_unused_imports), so they need not be installed.

The three functions inside save_memory are rewritten from Attention.forward, CrossAttention.forward and
SegGPT.forward_decoder_mask of the repository's models_context.py at commit a40d573, and the steps of main follow its
context_engine.py and PairDataset. That code is the work of the ConText authors: Zhang et al., "ConText: Driving
In-context Learning for Text Removal and Segmentation", ICML 2025.

contextv.pt is on huggingface.co/SII-Ferenas/ConText. Ran with Python 3.10, torch 2.7.1, torchvision 0.22.1,
timm 1.0.8 and numpy 1.26.4.
"""

import os
import sys

import common

DEMONSTRATION = "00bb9343208cd7f0"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
HEADS_AT_A_TIME = 4


def stub_unused_imports():
    import types

    def unused(*args, **kwargs):
        raise RuntimeError("a stubbed dependency of models_context.py was called")

    class UnusedBase:
        def __init__(self, *args, **kwargs):
            unused()

    modules = {
        name: types.ModuleType(name)
        for name in (
            "detectron2",
            "detectron2.layers",
            "fvcore",
            "fvcore.nn",
            "fvcore.nn.weight_init",
            "fairscale",
            "fairscale.nn",
            "fairscale.nn.checkpoint",
        )
    }
    modules["detectron2.layers"].CNNBlockBase = UnusedBase
    modules["detectron2.layers"].Conv2d = unused
    modules["detectron2.layers"].get_norm = unused
    modules["fvcore.nn.weight_init"].c2_msra_fill = unused
    modules["fairscale.nn.checkpoint"].checkpoint_wrapper = unused
    modules["detectron2"].layers = modules["detectron2.layers"]
    modules["fvcore"].nn = modules["fvcore.nn"]
    modules["fvcore.nn"].weight_init = modules["fvcore.nn.weight_init"]
    modules["fairscale"].nn = modules["fairscale.nn"]
    modules["fairscale.nn"].checkpoint = modules["fairscale.nn.checkpoint"]
    for name, module in modules.items():
        sys.modules.setdefault(name, module)


def save_memory(models_context, heads=HEADS_AT_A_TIME):
    """Replace three forward passes of the official model by equivalents that need far less GPU memory."""
    import torch
    from util.vitdet_utils import add_decomposed_rel_pos

    Attention, CrossAttention, SegGPT = models_context.Attention, models_context.CrossAttention, models_context.SegGPT
    official_attention, official_cross_attention = Attention.forward, CrossAttention.forward

    def attention(self, x, hw_shape=None):
        if len(x.shape) != 4:
            return official_attention(self, x, hw_shape)
        B, H, W, _ = x.shape
        N = H * W
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, N, -1).unbind(0)
        out = torch.empty_like(q)
        for s in range(0, q.shape[0], heads):
            qs = q[s : s + heads]
            attn = (qs * self.scale) @ k[s : s + heads].transpose(-2, -1)
            if self.use_rel_pos:
                attn = add_decomposed_rel_pos(attn, qs, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
            attn = attn.softmax(dim=-1)
            out[s : s + heads] = attn @ v[s : s + heads]
            del attn
        x = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)

    def cross_attention(self, query, kv, cat_num=3, switch=False, cot=False):
        # Only the call made by SegGPT.forward_encoder is rewritten: 4-D input, switch on, cot off, and a key/value
        # batch cat_num times the query batch.
        if not (len(query.shape) == 4 and switch and not cot and kv.shape[0] != query.shape[0]):
            return official_cross_attention(self, query, kv, cat_num, switch, cot)
        b, h, w, c = kv.shape
        kv = torch.cat((kv[:, -h // 2 :], kv[:, : h // 2]), dim=1)
        query, kv = (
            query.reshape(query.shape[0], -1, c),
            kv.reshape(query.shape[0], cat_num, -1, c).view(query.shape[0], -1, c),
        )
        shortcut = query
        query = self.norm_context(query)
        kv = self.norm(kv)
        B, N, C = query.shape
        _, Nk, _ = kv.shape
        assert Nk == cat_num * N and N % 2 == 0
        nh = self.num_heads
        q = self.wq(query).reshape(B, N, nh, C // nh).permute(0, 2, 1, 3)
        k = self.wk(kv).reshape(B, Nk, nh, C // nh).permute(0, 2, 1, 3)
        v = self.wv(kv).reshape(B, Nk, nh, C // nh).permute(0, 2, 1, 3)
        half = N // 2
        out = torch.empty_like(q)
        # The official "switch" mask lets the first half of the query see the first half of each of the cat_num
        # key segments and the second half the second halves; the two blocks are computed one after the other
        # instead of filling the rest of one large attention matrix with -inf.
        for qs, ks in (
            (slice(0, half), lambda j: slice(j * N, j * N + half)),
            (slice(half, N), lambda j: slice(j * N + half, (j + 1) * N)),
        ):
            kk = torch.cat([k[:, :, ks(j)] for j in range(cat_num)], dim=2)
            vv = torch.cat([v[:, :, ks(j)] for j in range(cat_num)], dim=2)
            for s in range(0, nh, heads):
                attn = (q[:, s : s + heads, qs] @ kk[:, s : s + heads].transpose(-2, -1)) * self.scale
                attn = attn.softmax(dim=-1)
                attn = self.attn_drop(attn)
                out[:, s : s + heads, qs] = attn @ vv[:, s : s + heads]
                del attn
        x = out.transpose(1, 2).reshape(B, N, C)
        x = shortcut.reshape(B, -1, C) + self.drop_path(self.proj_drop(self.proj(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x.reshape(B, h, w, c)

    def forward_decoder_mask(self, x, hr=False, ori=False):
        # Only the first sample, the mask image, is read by the caller, and the decoder treats samples separately.
        x = torch.cat(x, dim=-1)[:1]
        x = self.decoder_embed(x)
        p = self.patch_size
        h, w = x.shape[1], x.shape[2]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.decoder_embed_dim))
        x = torch.einsum("nhwpqc->nchpwq", x)
        x = x.reshape(shape=(x.shape[0], -1, h * p, w * p))
        return [self.decoder_pred(x), None]

    Attention.forward = attention
    CrossAttention.forward = cross_attention
    SegGPT.forward_decoder_mask = forward_decoder_mask


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--repo", required=True, help="checkout of the official ConText repository")
    ap.add_argument("--checkpoint", required=True, help="contextv.pt")
    ap.add_argument("--input-size", type=int, default=2048, help="side every image is resized to (multiple of 32)")
    ap.add_argument("--prompt-dir", help="folder with ori/, rem/ and seg/ (default: demo_data of the repository)")
    ap.add_argument("--prompt-id", default=DEMONSTRATION, help="file stem of the demonstration")
    a = ap.parse_args()
    if a.input_size % 32:
        ap.error("--input-size must be a multiple of 32")
    S = a.input_size
    prompt_dir = a.prompt_dir or os.path.join(a.repo, "demo_data")

    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    from PIL import Image
    from torchvision.transforms import InterpolationMode

    common.use_repo(a.repo)
    stub_unused_imports()
    import models_context

    save_memory(models_context)

    def demonstration(kind):
        folder = os.path.join(prompt_dir, kind)
        for name in sorted(os.listdir(folder)):
            if os.path.splitext(name)[0] == a.prompt_id:
                return Image.open(os.path.join(folder, name)).convert("RGB")
        raise FileNotFoundError(f"{a.prompt_id} not in {folder}")

    def normalised(tensor):
        return TF.normalize(tensor, MEAN, STD)

    model = models_context.seggpt_vit_large_patch32_input2048x1024()
    model.seg_type = "semantic"
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)["module"]
    loaded = model.load_state_dict(state, strict=False)  # as the official code loads it
    print(
        f"{a.checkpoint}: {len(loaded.missing_keys)} missing keys {loaded.missing_keys[:8]}, "
        f"{len(loaded.unexpected_keys)} unexpected keys {loaded.unexpected_keys[:8]}",
        flush=True,
    )
    model.eval().cuda()

    # The demonstration, prepared as the official PairDataset does for validation.
    original, text_mask = demonstration("ori"), demonstration("seg")
    removed = demonstration("rem").resize(original.size, Image.LANCZOS)
    demo_image = normalised(TF.to_tensor(TF.resize(original, [S, S], InterpolationMode.LANCZOS)))
    demo_mask = normalised((TF.to_tensor(TF.resize(text_mask, [S, S], InterpolationMode.NEAREST)) >= 0.5).float())
    demo_removed = normalised(TF.to_tensor(TF.resize(removed, [S, S], InterpolationMode.LANCZOS)))
    # The query's own mask and text-removed halves are masked out inside the model, so their content is irrelevant:
    # zeros stand for the mask and the query image for the text-removed image.
    blank = normalised(torch.zeros(3, S, S))
    mean, std = torch.tensor(MEAN, device="cuda"), torch.tensor(STD, device="cuda")

    @torch.no_grad()
    def predict(image):
        query = normalised(TF.to_tensor(TF.resize(image, [S, S], InterpolationMode.LANCZOS)))
        x = torch.cat([demo_image, query], dim=1)[None]
        target = torch.cat([demo_mask, blank], dim=1)[None]
        x_removed = torch.cat([demo_removed, query], dim=1)[None]
        # context_engine.run_one_image of the official code: the lower half (the query) is what the model predicts
        n_patches = x.shape[2] * x.shape[3] // (model.patch_size * model.patch_size)
        masked = torch.zeros(n_patches)
        masked[n_patches // 2 :] = 1
        masked = masked.unsqueeze(0).cuda()
        valid = torch.ones_like(target).cuda()
        seg_type = torch.zeros([1, 1]).cuda()
        y, _ = model(
            [x.float().cuda(), x_removed.float().cuda()],
            target.float().cuda(),
            masked,
            masked,
            valid,
            seg_type,
            -1,
            val=True,
        )
        y = torch.einsum("nchw->nhwc", y)
        painted = y[:1].max(dim=0)[0][y.shape[1] // 2 :, :, :]
        painted = torch.clip((painted * std + mean) * 255, 0, 255)
        # context_engine.infer_and_evaluate: back to the image's size, then black or white, whichever is nearer
        painted = F.interpolate(
            painted[None].permute(0, 3, 1, 2), size=[image.height, image.width], mode="bilinear"
        ).permute(0, 2, 3, 1)[0]
        to_black, to_white = torch.norm(painted, dim=2), torch.norm(painted - 255.0, dim=2)
        return (~(to_black <= to_white)).cpu().numpy()

    common.run(a, predict)


if __name__ == "__main__":
    main()
