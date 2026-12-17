import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


from VMamba.models.utils import LocalModule


def _lm_nogate(self, x, h, w):
    b, _, c = x.shape
    x = x.view(b, h, w, c).permute(0, 3, 1, 2)
    x = self.in_norm(x)
    x = x + self.conv2(self.maxpool(x))
    x = x.permute(0, 2, 3, 1).view(b, -1, c)
    return x


LocalModule.forward = _lm_nogate
_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    x = torch.randn(1, 3, 512, 512, device=args.device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 512, 512)
    print('J1-NOGATE PASS: LocalModule gate removed (residual); output', tuple(out.shape))
    return model, criterion


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
