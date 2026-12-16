import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


from models.layers.hog_edge import HoGEdgeGateConv, image2patches, patches2image


def _fwd_zero(self, x):
    residual = x
    x = image2patches(x)
    x_hog = self.hog_feat(self.get_hog_feature(x))
    x_hog = torch.zeros_like(x_hog)
    x1 = self.sigmoid(self.weight(x + x_hog))
    x2 = self.conv(x)
    x = x1 * x2
    x = patches2image(x)
    x = x + residual
    x = self.fuse_block(x)
    return x


HoGEdgeGateConv.forward = _fwd_zero
_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    x = torch.randn(1, 3, 512, 512, device=args.device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 512, 512)
    print('K1-ZERODIR PASS: direction encoding zeroed; output', tuple(out.shape))
    return model, criterion


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
