import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


from models.decoder.SRF import SRModule


def _sr_none(self, x1, x2, x3, x4):
    _, _, H, W = x1.shape
    x2 = nn.Upsample(size=(H, W), mode="bilinear")(x2)
    x3 = nn.Upsample(size=(H, W), mode="bilinear")(x3)
    x4 = nn.Upsample(size=(H, W), mode="bilinear")(x4)
    return x2, x3, x4


SRModule.forward = _sr_none
_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    x = torch.randn(1, 3, 512, 512, device=args.device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 512, 512)
    print('I1-NOGATE PASS: SRF attention gating removed; output', tuple(out.shape))
    return model, criterion


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
