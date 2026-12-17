import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


from models.decoder.SRF import SRFModule

_orig_srf_forward = SRFModule.forward


def _forward_rgb(self, inputs, rgb=None):
    x1, x2, x3, x4 = inputs
    x1 = self.conv1(self.mlp1(x1))
    x2 = self.conv2(self.mlp2(x2))
    x3 = self.conv3(self.mlp3(x3))
    x4 = self.conv4(self.mlp4(x4))
    x2, x3, x4 = self.sr_module(x1, x2, x3, x4)
    self.outs = [x1, x2, x3, x4]
    x1 = nn.Upsample(size=self.size, mode="bilinear")(x1)
    x2 = nn.Upsample(size=self.size, mode="bilinear")(x2)
    x3 = nn.Upsample(size=self.size, mode="bilinear")(x3)
    x4 = nn.Upsample(size=self.size, mode="bilinear")(x4)
    x = self.block(torch.cat([x1, x2, x3, x4], dim=1))
    if rgb is not None:
        x = x + self.rgb_proj(rgb)
    x = self.linear_pred(x)
    return x


class RGBSkipModel(nn.Module):
    def __init__(self, base_model, mid_dim=8):
        super().__init__()
        self.base = base_model
    def forward(self, samples):
        outs = self.base.backbone(samples)
        return self.base.decoder(outs, rgb=samples)


_orig_build = base.build_model


def build(args):
    SRFModule.forward = _forward_rgb
    model, criterion = _orig_build(args)
    model.decoder.rgb_proj = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.GroupNorm(1, 8), nn.SiLU(), nn.Conv2d(8, 8, 3, padding=1)
    ).to(args.device)
    model = RGBSkipModel(model).to(args.device)
    x = torch.randn(1, 3, 512, 512, device=args.device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 512, 512)
    n_new = sum(p.numel() for p in model.base.decoder.rgb_proj.parameters())
    print('D1-RGBSKIP PASS: rgb skip injected; output', tuple(out.shape), '; rgb_proj params', n_new)
    return model, criterion


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
