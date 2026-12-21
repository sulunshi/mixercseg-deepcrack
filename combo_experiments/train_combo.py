#!/usr/bin/env python
"""组合实验统一训练入口：5 个组件（J1/D1/B/G1/L3）用开关控制。

组件含义（与 docs 已有实验一一对应）：
  J1 = LocalModule 去门控（对应 train_J1.py）
  D1 = RGB 跳跃连接（对应 train_D1.py）
  B  = 边界监督损失（对应组内交付 train_boundary.py，纯损失、零参数）
  G1 = 边缘辅助监督头（对应 train_G1.py）
  L3 = 方向加权多角度条带核（= L2 的逐像素方向加权 + 必加的 J1；本脚本里 L3 只实现 L2 部分，
       J1 是独立开关）

用法（在 mixercseg_repro 环境，且已 apply_patches / windows_fixes / prepare_data 之后）：
  python train_combo.py --dataset_path <DeepCrack_val_view> --output_dir <out> \
      --components J1,D1,B --epochs 50 --seed 42
"""
import argparse
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import main as base

_ORIG_BUILD = base.build_model  # 保存原始 build_model，避免下面赋值后递归


# ============================================================
# J1: LocalModule 去门控
# ============================================================
def apply_j1(model, args):
    from VMamba.models.utils import LocalModule

    def _lm_nogate(self, x, h, w):
        b, _, c = x.shape
        x = x.view(b, h, w, c).permute(0, 3, 1, 2)
        x = self.in_norm(x)
        x = x + self.conv2(self.maxpool(x))
        x = x.permute(0, 2, 3, 1).view(b, -1, c)
        return x

    LocalModule.forward = _lm_nogate


# ============================================================
# D1: RGB 跳跃连接
# ============================================================
def apply_d1(model, args):
    from models.decoder.SRF import SRFModule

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

    SRFModule.forward = _forward_rgb
    model.decoder.rgb_proj = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.GroupNorm(1, 8), nn.SiLU(), nn.Conv2d(8, 8, 3, padding=1)
    ).to(args.device)


# ============================================================
# B: 边界监督损失（纯损失，零参数）
# ============================================================
def boundary_edge(x):
    return F.max_pool2d(x, 3, 1, 1) + F.max_pool2d(-x, 3, 1, 1)


def boundary_loss(prob, y):
    a, b = boundary_edge(prob), boundary_edge(y)
    dims = (-2, -1)
    score = (2 * (a * b).sum(dims) + 1) / (a.sum(dims) + b.sum(dims) + 1)
    return (1 - score).mean()


class BoundaryLoss(nn.Module):
    def __init__(self, original, wb=0.2):
        super().__init__()
        self.original = original
        self.wb = wb

    def forward(self, z, y):
        ref = self.original(z, y)
        if not torch.is_grad_enabled() or not self.training:
            return ref
        return ref + self.wb * boundary_loss(z.sigmoid(), y)


# ============================================================
# G1: 边缘辅助监督头
# ============================================================
def edge_map_gt(y):
    return F.max_pool2d(y, 3, 1, 1) + F.max_pool2d(-y, 3, 1, 1)


class EdgeAuxLoss(nn.Module):
    def __init__(self, original, we=0.5):
        super().__init__()
        self.original = original
        self.we = we

    def forward(self, z, y):
        if isinstance(z, tuple):
            seg, edge = z
            return self.original(seg, y) + self.we * F.binary_cross_entropy_with_logits(edge, edge_map_gt(y))
        return self.original(z, y)


def apply_g1(model, args):
    mid_dim = 8
    model.decoder.edge_head = nn.Conv2d(mid_dim, 1, 1).to(args.device)
    model.decoder._mid = None

    def hook(m, inp, out):
        model.decoder._mid = out

    model.decoder.block.register_forward_hook(hook)


# ============================================================
# L3: 方向加权多角度条带核（= L2 方向部分）
# ============================================================
def make_strip_kernel(k, angle_deg, device="cpu"):
    center = k // 2
    ys, xs = torch.meshgrid(torch.arange(k, device=device) - center,
                            torch.arange(k, device=device) - center, indexing="ij")
    t = math.radians(angle_deg)
    xr = xs * math.cos(t) + ys * math.sin(t)
    yr = -xs * math.sin(t) + ys * math.cos(t)
    K = ((yr.abs() < 0.5) & (xr.abs() <= center + 0.5)).float()
    return (K / K.sum()).view(1, 1, k, k)


def build_dir_assignment(nbins, angles_deg=(0, 45, 90, 135)):
    bin_centers = torch.linspace(math.pi / (2 * nbins), math.pi - math.pi / (2 * nbins), nbins)
    ang = torch.tensor([math.radians(a) for a in angles_deg])
    assign = []
    for bc in bin_centers:
        d = torch.minimum(torch.abs(bc - ang), math.pi - torch.abs(bc - ang))
        assign.append(int(torch.argmin(d)))
    return torch.tensor(assign, dtype=torch.long)  # (nbins,) -> group 0..3


class EdgeConvMultiAngle(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, k=3, angles_deg=(0, 45, 90, 135)):
        super().__init__()
        self.mid_ch = mid_ch
        self.angles_deg = angles_deg
        self.k = k
        self.in_proj = nn.Conv2d(in_ch, mid_ch, 1)
        self.out_proj = nn.Conv2d(mid_ch, out_ch, 1)
        kernels = torch.cat([make_strip_kernel(k, a).repeat(mid_ch, 1, 1, 1) for a in angles_deg], dim=0)
        self.kernels = nn.Parameter(kernels, requires_grad=False)  # 固定条带核

    def forward(self, x, w):
        # x: (B, mid_ch, H, W); w: (B, 4, H, W) 已插值到 H,W
        x = self.in_proj(x)
        y = 0
        for i in range(len(self.angles_deg)):
            K = self.kernels[i * self.mid_ch:(i + 1) * self.mid_ch]
            y = y + w[:, i:i + 1] * F.conv2d(x, K, padding=self.k // 2, groups=x.shape[1])
        return self.out_proj(y)


def apply_l3(model, args):
    from models.layers.hog_edge import HoGEdgeGateConv, image2patches, patches2image

    def _hog_hist(self, x):
        # x 已 patch 化 (B', C, h, w)；返回原始计数直方图 (B', nbins, Hc, Wc)
        x_mean = x.mean(dim=1, keepdim=True)
        B, _, H, W = x_mean.shape
        device = x_mean.device
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(device)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(device)
        dx = F.conv2d(x_mean.float(), sobel_x, padding=1)
        dy = F.conv2d(x_mean.float(), sobel_y, padding=1)
        gradient_dir = torch.abs(torch.atan2(dy, dx))
        cell_h, cell_w = self.cell_size
        H_cells, W_cells = int(H / cell_h), int(W / cell_w)
        dirs_crop = gradient_dir[:, :, :H_cells * cell_h, :W_cells * cell_w]
        dirs = dirs_crop.view(B, H_cells, W_cells, -1)
        bin_with = torch.pi / self.nbins
        bin_indices = torch.clamp((dirs / bin_with).floor().long(), 0, self.nbins - 1)
        bin_indices_flat = bin_indices.view(B * H_cells * W_cells, dirs.shape[-1])
        counts = torch.zeros((B * H_cells * W_cells, self.nbins), device=device, dtype=torch.int64)
        counts.scatter_add_(1, bin_indices_flat, torch.ones_like(bin_indices_flat, dtype=torch.int64))
        weight = counts.view(B, H_cells, W_cells, self.nbins).float() / (cell_h * cell_w)
        return weight.permute(0, 3, 1, 2)  # (B', nbins, Hc, Wc)

    def _fwd(self, x):
        residual = x
        x = image2patches(x)
        hist = _hog_hist(self, x)                       # (B', nbins, Hc, Wc)
        # 分组：hist (B',nbins,Hc,Wc) -> 每组求和 -> (B',4,Hc,Wc)
        hist4 = torch.stack([hist[:, self._assign == g].sum(1) for g in range(4)], dim=1)
        w = F.softmax(hist4 * self._temp, dim=1)        # (B',4,Hc,Wc)
        w = F.interpolate(w, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x1 = self.sigmoid(self.weight_multi(x, w))
        x2 = self.conv(x)
        x = x1 * x2
        x = patches2image(x)
        x = x + residual
        x = self.fuse_block(x)
        return x

    n_replaced = 0
    for m in model.modules():
        if isinstance(m, HoGEdgeGateConv):
            in_dim = m.weight[0].in_proj.in_channels
            m.weight_multi = EdgeConvMultiAngle(in_dim, in_dim // 2, in_dim, k=3).to(args.device)
            m._assign = build_dir_assignment(m.nbins).to(args.device)
            m._temp = 2.0
            m.forward = _fwd.__get__(m)
            n_replaced += 1
    assert n_replaced > 0, "L3: 未找到 HoGEdgeGateConv"


# ============================================================
# 组合构建
# ============================================================
COMPONENTS = {"J1": apply_j1, "D1": apply_d1, "B": None, "G1": apply_g1, "L3": apply_l3}


def build(args):
    comps = set(args.components.split(",")) if args.components else set()
    comps = {c.strip() for c in comps if c.strip()}
    unknown = comps - set(COMPONENTS)
    assert not unknown, f"未知组件: {unknown}"

    model, criterion = _ORIG_BUILD(args)

    # 结构补丁（叶子模块）
    for c in comps:
        if COMPONENTS[c] is not None:
            COMPONENTS[c](model, args)

    # 顶层前向（处理 D1 的 rgb 传入 + G1 的 (seg, edge) 返回）
    has_d1 = "D1" in comps
    has_g1 = "G1" in comps

    def fwd(samples):
        outs = model.backbone(samples)
        seg = model.decoder(outs, rgb=samples) if has_d1 else model.decoder(outs)
        if has_g1 and model.training:
            return seg, model.decoder.edge_head(model.decoder._mid)
        return seg

    model.forward = fwd

    # 损失包装
    if "B" in comps:
        criterion = BoundaryLoss(criterion)
    if "G1" in comps:
        criterion = EdgeAuxLoss(criterion)

    # 冒烟自检
    x = torch.randn(1, 3, 512, 512, device=args.device)
    y = torch.zeros(1, 1, 512, 512, device=args.device)
    y[:, :, 100:400, 100:104] = 1
    model.train()
    out = model(x)
    if has_g1:
        assert isinstance(out, tuple) and out[0].shape == (1, 1, 512, 512) and out[1].shape == (1, 1, 512, 512), out
    else:
        assert out.shape == (1, 1, 512, 512), out.shape
    loss = criterion(out, y)
    loss.backward()
    model.eval()
    with torch.no_grad():
        out_eval = model(x)
    if has_g1:
        assert not isinstance(out_eval, tuple) and out_eval.shape == (1, 1, 512, 512)
    else:
        assert out_eval.shape == (1, 1, 512, 512)
    print(f"[COMBO] components={sorted(comps)} | fwd/bwd/评估通过 | loss={float(loss):.4f}")
    return model, criterion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[base.get_args_parser()])
    parser.add_argument("--components", default="", type=str,
                        help="逗号分隔的组件，如 J1,D1,B,G1,L3")
    args = parser.parse_args()
    base.build_model = build
    base.main(args)
