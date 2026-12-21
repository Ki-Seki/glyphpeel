"""The student network: BiRefNet-V2 (DINOv3 backbone), built from its Hugging Face remote code.

GlyphPeel starts from `ZhengPeng7/BiRefNet-V2-DIS5K` (DINOv3-L) and GlyphPeel-Lite from
`ZhengPeng7/BiRefNet-V2_lite-DIS5K` (DINOv3-S+). `base` below is such a model: a Hub id or a local snapshot folder
holding the config, the remote code and `model.safetensors`.
"""

import os
import re
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageSegmentation

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _base_weights(base):
    if os.path.isdir(base):
        return os.path.join(base, "model.safetensors")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(base, "model.safetensors")


def freeze_backbone(model, unfreeze_last_n=6):
    """Freeze the DINOv3 backbone except its last N transformer blocks (6 of 24 for the L backbone)."""
    blocks = sorted(
        {
            int(m.group(1))
            for name, _ in model.named_parameters()
            for m in [re.search(r"bb\.model\.blocks\.(\d+)\.", name)]
            if m
        }
    )
    unfrozen = set(blocks[-unfreeze_last_n:]) if unfreeze_last_n > 0 else set()
    for name, p in model.named_parameters():
        if name.startswith("bb."):
            m = re.search(r"bb\.model\.blocks\.(\d+)\.", name)
            if not (m and int(m.group(1)) in unfrozen):
                p.requires_grad = False


def load_model(base, checkpoint=None, device=None, train=False, unfreeze_last_n=6):
    """Build the network from `base`, then load a training checkpoint ({"model": state_dict}) if one is given.

    Without `device` the model goes to the GPU when there is one, else to the CPU.
    """
    config = AutoConfig.from_pretrained(base, trust_remote_code=True)
    # from_config + load_state_dict rather than from_pretrained: transformers renames keys containing "gamma"
    # when it loads weights, which breaks the backbone's layer-scale parameters.
    model = AutoModelForImageSegmentation.from_config(config, trust_remote_code=True)
    model.load_state_dict(load_file(_base_weights(base)), strict=True)
    for module in model.modules():
        if hasattr(module, "init_non_persistent_buffers"):
            module.init_non_persistent_buffers()
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(state, strict=True)
    model = model.float().to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if train:
        freeze_backbone(model, unfreeze_last_n)
    model.train(train)
    return model


def forward_multiscale(model, x):
    """Training forward pass: logits of the three intermediate decoder scales and of the final output, in float32.

    The Hub code returns only the final output in its forward(); this follows the official decoder step by step so
    that the intermediate scales can be supervised as in BiRefNet's own training.
    """
    dec = model.decoder
    image2patches = sys.modules[dec.__class__.__module__].image2patches

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        x_bb = model._resize_to(x, model.config.size)
        x_ir = model._resize_to(x, model.config.ir_size)
        x1, x2, x3, x4 = model.bb(x_bb)
        if model.config.squeeze_block:
            x4 = model.squeeze_module(x4)

        features = [x4, x3, x2, x1]
        sizes = [(x_ir.shape[2] // (2**i), x_ir.shape[3] // (2**i)) for i in (5, 4, 3, 2)]
        for i in range(4):
            features[i] = F.interpolate(features[i], size=sizes[i], mode="bilinear", align_corners=True)
            features[i] = dec.pyramid_necks[i](features[i])

        def with_inward_ref(stage, feat, size):
            if dec.config.dec_ipt and str(stage) in dec.inward_refs:
                patches = x_ir
                if dec.split:
                    patches = image2patches(
                        x_ir, patch_ref=feat, transformation=dec.ipt_transformation, overlap=dec.overlap
                    )
                feat = torch.cat((feat, dec.inward_refs[str(stage)](patches, size, feat)), 1)
            return feat

        outs = []
        prev = None
        for stage in range(3):
            feat = features[stage]
            if prev is not None:
                feat = F.interpolate(prev, size=feat.shape[2:], mode="bilinear", align_corners=True) + feat
            out = dec.decoder_blocks[stage](with_inward_ref(stage, feat, feat.shape[2:]))
            if dec.config.ms_supervision:
                outs.append(dec.conv_ms_spvns[stage](out))
            if dec.or_module is not None:
                out = dec.or_module.forward_stage(stage, out)
            prev = out

        feat = features[3]
        feat = F.interpolate(prev, size=feat.shape[2:], mode="bilinear", align_corners=True) + feat
        out = dec.decoder_blocks[3](with_inward_ref(3, feat, feat.shape[2:]))
        out = F.interpolate(out, size=x_ir.shape[2:], mode="bilinear", align_corners=True)
        outs.append(dec.conv_out1(with_inward_ref(4, out, x_ir.shape[2:])))
    return [o.float() for o in outs]
