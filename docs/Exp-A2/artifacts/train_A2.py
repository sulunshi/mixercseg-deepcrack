import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


def signed_distance(mask):
    g = np.ascontiguousarray(mask > 0.5)
    d_out = distance_transform_edt(~g)
    d_in = distance_transform_edt(g)
    return (d_out - d_in).astype(np.float32)


class BoundaryDistLoss(torch.nn.Module):
    def __init__(self, original, wb=0.5, bn=20.0):
        super().__init__()
        self.original = original
        self.wb, self.bn = wb, bn

    def forward(self, z, y):
        ref = self.original(z, y)
        if not torch.is_grad_enabled() or not self.training:
            return ref
        maps = np.stack([signed_distance(m) for m in y.detach().cpu().numpy()[:, 0]])
        phi = torch.from_numpy(maps).to(z.device)[:, None]
        if self.bn > 0:
            phi = phi.clamp(-self.bn, self.bn) / self.bn
        return ref + self.wb * (phi * z.sigmoid()).mean()


_orig_build = base.build_model


def build(args):
    model, criterion = _orig_build(args)
    y = torch.zeros(1, 1, 64, 64, device=args.device)
    y[:, :, 20:44, 20:24] = 1
    phi = signed_distance(y[0, 0].cpu().numpy())
    assert phi[32, 22] < 0 and phi[32, 0] > 0
    assert abs(phi[32, 0]) > abs(phi[32, 16])
    z = torch.zeros_like(y, requires_grad=True)
    c = BoundaryDistLoss(criterion)
    loss = c(z, y)
    g = torch.autograd.grad(loss, z)[0]
    assert torch.isfinite(g).all()
    with torch.no_grad():
        assert torch.equal(c(z, y), criterion(z, y))
    print('A2-BDLOSS PASS: signed distance correct; finite grads; eval unchanged')
    return model, c


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
