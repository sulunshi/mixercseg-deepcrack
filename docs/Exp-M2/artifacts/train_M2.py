import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt
import main as base


from models.layers.hog_edge import HoGEdgeGateConv


def main_direction(hist, nbins):
    centers = torch.linspace(torch.pi / (2 * nbins), torch.pi - torch.pi / (2 * nbins), nbins, device=hist.device)
    cos2 = (hist * torch.cos(2 * centers)[None, :, None, None]).sum(1)
    sin2 = (hist * torch.sin(2 * centers)[None, :, None, None]).sum(1)
    return 0.5 * torch.atan2(sin2, cos2)


class RotatedDepthwiseConv(nn.Module):
    def __init__(self, ch, k=3):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.randn(ch, 1, k, k) * 0.1)
        self.angle_head = nn.Sequential(
            nn.Conv2d(ch, ch, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, ch * 2))
        nn.init.zeros_(self.angle_head[-1].weight)
        nn.init.zeros_(self.angle_head[-1].bias)

    def angle(self, x):
        out = self.angle_head(x)
        c, s = out[:, :x.shape[1]], out[:, x.shape[1]:]
        return 0.5 * torch.atan2(s, c)

    def rotate_kernel(self, theta):
        B, C = theta.shape; k = self.k
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, k, device=theta.device),
            torch.linspace(-1, 1, k, device=theta.device), indexing='ij')
        cs, sn = torch.cos(theta)[:, :, None, None], torch.sin(theta)[:, :, None, None]
        xr = cs * xs[None, None] + sn * ys[None, None]
        yr = -sn * xs[None, None] + cs * ys[None, None]
        grid = torch.stack([xr, yr], dim=-1)
        W = self.weight.unsqueeze(0).expand(B, C, 1, k, k).reshape(B * C, 1, k, k)
        K = F.grid_sample(W, grid.reshape(B * C, k, k, 2), mode='bilinear',
                          padding_mode='zeros', align_corners=True)
        return K.view(B, C, 1, k, k)

    def forward(self, x):
        theta = self.angle(x)
        K = self.rotate_kernel(theta)
        outs = [F.conv2d(x[b:b + 1], K[b], padding=self.k // 2, groups=x.shape[1]) for b in range(x.shape[0])]
        return torch.cat(outs, dim=0)


class RotatedEdgeConv(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, k=3):
        super().__init__()
        self.in_proj = nn.Conv2d(in_ch, mid_ch, 1)
        self.rot = RotatedDepthwiseConv(mid_ch, k)
        self.out_proj = nn.Conv2d(mid_ch, out_ch, 1)

    def forward(self, x):
        x = self.in_proj(x)
        x = self.rot(x)
        return self.out_proj(x)


_orig_build = base.build_model


def build(args):
    r = RotatedDepthwiseConv(4).to(args.device)
    theta0 = torch.zeros(2, 4, device=args.device)
    K0 = r.rotate_kernel(theta0)
    assert torch.allclose(K0[0], r.weight.expand(4, 1, 3, 3), atol=1e-5), "theta=0 must keep kernel"
    theta_pi = torch.full((2, 4), torch.pi, device=args.device)
    Kpi = r.rotate_kernel(theta_pi)
    assert torch.allclose(Kpi[0, 0, 0], torch.flip(r.weight[0, 0], [0, 1]), atol=1e-3), "theta=pi must flip kernel"
    nbins = 36
    hist = torch.zeros(1, nbins, 1, 1, device=args.device)
    centers = torch.linspace(torch.pi / (2 * nbins), torch.pi - torch.pi / (2 * nbins), nbins, device=args.device)
    k90 = int(torch.argmin(torch.abs(centers - torch.pi / 2)))
    hist[0, k90, 0, 0] = 10.0
    d = main_direction(hist, nbins)[0, 0, 0].item()
    assert abs(d - torch.pi / 2) < 0.2, f"main direction wrong: {d}"
    model, criterion = _orig_build(args)
    n_replaced = 0
    for m in model.modules():
        if isinstance(m, HoGEdgeGateConv):
            in_dim = m.weight[0].in_proj.in_channels
            m.weight[0] = RotatedEdgeConv(in_dim, in_dim // 2, in_dim).to(args.device)
            n_replaced += 1
    assert n_replaced > 0
    x = torch.randn(1, 3, 512, 512, device=args.device)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 512, 512)
    print('M2-ROTCONV PASS: rotated kernel correct; main-direction correct;', n_replaced, 'EdgeConv replaced; output', tuple(out.shape))
    return model, criterion


if __name__ == '__main__':
    args = argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model = build
    base.main(args)
