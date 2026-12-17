import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    mid_dim = 8
    model.decoder.linear_pred = nn.Sequential(
        nn.Conv2d(mid_dim, mid_dim // 4, 1),
        nn.Conv2d(mid_dim // 4, mid_dim // 4, 3, padding=1, groups=mid_dim // 4),
        nn.Conv2d(mid_dim // 4, mid_dim // 4, 1),
        nn.Conv2d(mid_dim // 4, 1, 1),
    ).to(args.device)
    x = torch.randn(1, 3, 512, 512, device=args.device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 512, 512)
    n_new = sum(p.numel() for p in model.decoder.linear_pred.parameters())
    print('F1-DW3 PASS: head replaced; output', tuple(out.shape), '; head params', n_new)
    return model, criterion


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
