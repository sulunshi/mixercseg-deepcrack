import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


def edge_map(y):
    return F.max_pool2d(y, 3, 1, 1) + F.max_pool2d(-y, 3, 1, 1)


class EdgeAuxModel(nn.Module):
    def __init__(self, base_model, mid_dim=8):
        super().__init__()
        self.base = base_model
        self.edge_head = nn.Conv2d(mid_dim, 1, 1)
        self._mid = None
        def hook(m, inp, out):
            self._mid = out
        self.base.decoder.block.register_forward_hook(hook)

    def forward(self, x):
        seg = self.base(x)
        if self.training:
            return seg, self.edge_head(self._mid)
        return seg


class EdgeAuxLoss(nn.Module):
    def __init__(self, original, we=0.5):
        super().__init__()
        self.original = original
        self.we = we

    def forward(self, z, y):
        if isinstance(z, tuple):
            seg, edge = z
            return self.original(seg, y) + self.we * F.binary_cross_entropy_with_logits(edge, edge_map(y))
        return self.original(z, y)


_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    model = EdgeAuxModel(model).to(args.device)
    c = EdgeAuxLoss(criterion)
    x = torch.randn(1, 3, 512, 512, device=args.device)
    y = torch.zeros(1, 1, 512, 512, device=args.device)
    y[:, :, 100:400, 100:104] = 1
    model.train()
    out = model(x)
    assert isinstance(out, tuple) and out[0].shape == (1, 1, 512, 512) and out[1].shape == (1, 1, 512, 512)
    loss = c(out, y)
    g = torch.autograd.grad(loss, model.edge_head.weight, retain_graph=True)[0]
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        out_eval = model(x)
        assert not isinstance(out_eval, tuple) and out_eval.shape == (1, 1, 512, 512)
        assert torch.equal(c(out_eval, y), criterion(out_eval, y))
    print('G1-EDGEAUX PASS: train returns (seg,edge); eval returns seg; edge grad flows; eval loss unchanged')
    return model, c


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
