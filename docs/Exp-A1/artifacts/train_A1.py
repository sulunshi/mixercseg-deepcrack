import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


def distance_weight(mask, lam=2.0, sigma=2.0):
    g = np.ascontiguousarray(mask > 0.5)
    out = np.ones(g.shape, dtype=np.float32)
    if not g.any():
        return out
    d_out = distance_transform_edt(~g)
    d_in = distance_transform_edt(g)
    d = np.abs(d_out - d_in)
    return out + lam * np.exp(-(d ** 2) / (2.0 * sigma * sigma))


class DistWeightBCE(torch.nn.Module):
    def __init__(self, original, lam=2.0, sigma=2.0):
        super().__init__()
        self.original = original
        self.lam, self.sigma = lam, sigma

    def forward(self, z, y):
        if not torch.is_grad_enabled() or not self.training:
            return self.original(z, y)
        assert z.shape == y.shape and y.ndim == 4 and y.shape[1] == 1
        maps = np.stack([distance_weight(m, self.lam, self.sigma) for m in y.detach().cpu().numpy()[:, 0]])
        w = torch.from_numpy(maps).to(z.device)[:, None]
        w = w / w.mean()
        bce = (F.binary_cross_entropy_with_logits(z, y, reduction='none') * w).sum() / w.sum()
        return 0.87 * bce + 0.13 * self.original.dice_fn(z.sigmoid(), y)


_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    y = torch.zeros(1, 1, 64, 64, device=args.device)
    y[:, :, 5:58, 8:10] = 1
    y[:, :, 5:58, 32:48] = 1
    w = distance_weight(y[0, 0].cpu().numpy())
    assert w[32, 8] > w[0, 0] and w[32, 40] > w[0, 0]
    assert (distance_weight(np.zeros((8, 8))) == 1).all()
    z = torch.zeros_like(y, requires_grad=True)
    c = DistWeightBCE(criterion)
    loss = c(z, y)
    g = torch.autograd.grad(loss, z)[0]
    assert torch.isfinite(g).all() and g[0, 0, 32, 8].abs() > g[0, 0, 0, 0].abs()
    with torch.no_grad():
        assert torch.equal(c(z, y), criterion(z, y))
    print('A1-DWBCE PASS: boundary up-weighted; finite grads; eval unchanged')
    return model, c


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
