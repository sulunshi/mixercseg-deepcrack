# MixerCSeg 优先推荐实验（详细实现）

> 本文档从 [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) 中**原样提取** 10 个优先推荐实验的完整实现规格，并附上它们共同依赖的基础设施代码，便于直接按此实现。10 个优先项：**A1、A2、B1、G1、F1、D1、I1、J1、K1、M2**（M2 依赖 M1 的旋转卷积实现，一并给出）。

---

## 〇、基础设施（优先实验的共同依赖）

### 通用约定

- 输入图像 `(B,3,512,512)`，标签 `(B,1,512,512)`，取值 0/1；模型输出 logits `(B,1,512,512)`（未经 sigmoid）。
- 所有距离图、边缘图在 **CPU 上用 numpy + opencv 计算**，再转成与预测同设备、同 dtype 的 tensor；batch 为 1 时逐图计算。
- 每个实验只改一处，其余开关保持默认；默认配置即基线 E0。

### 通用工具函数（新增 `models/seg_utils.py`）

```python
import numpy as np, cv2, torch

def signed_distance(mask_uint8):
    """mask_uint8: (H,W) 0/255 或 0/1 二值图。
    返回 (H,W) float32 有符号距离图：
      裂缝内部为负，外部为正，|值| = 到真实边界像素的距离。"""
    mask = (mask_uint8 > 0).astype(np.uint8)
    dist_out = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)   # 背景到前景距离
    dist_in  = cv2.distanceTransform(mask,     cv2.DIST_L2, 5)   # 前景到背景距离
    phi = dist_out - dist_in                                      # 内负外正
    return phi.astype(np.float32)

def width_map(mask_uint8):
    """返回 (H,W) float32：前景像素处的近似裂缝宽度 = 2 * dist_in。"""
    mask = (mask_uint8 > 0).astype(np.uint8)
    dist_in = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return (2.0 * dist_in).astype(np.float32)

def edge_map(mask_uint8, method='morph'):
    """从标签生成边缘图 (H,W) float32 0/1。"""
    mask = (mask_uint8 > 0).astype(np.uint8)
    if method == 'morph':
        k = np.ones((3, 3), np.uint8)
        edge = cv2.dilate(mask, k) - cv2.erode(mask, k)
    else:  # sobel
        f = mask.astype(np.float32)
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        edge = (np.abs(gx) + np.abs(gy) > 0).astype(np.uint8)
    return edge.astype(np.float32)

def to_tensor(a, device, dtype=torch.float32):
    return torch.from_numpy(a).to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
```

### 模型工厂

`models/segmentor/MixerCSeg.py` 的 `build_MixerCSeg` 改为读配置分发：

```python
def build_MixerCSeg(cfg):
    encoder = VSSEncoder(
        in_dim=3, embed_dim=[16,32,64,128], depths=[1,1,1,1],
        mlp_ratio=2., state_dim=[8,8,16,16], nbins=cfg.nbins,
        dir_mode=cfg.arch.dir, kernel_mode=cfg.arch.kernel,
        local_mode=cfg.arch.local, local_mode_stage1=cfg.arch.local_stage1,
        mixer_mode=cfg.arch.mixer, g_ratio=cfg.arch.g_ratio,
        skip_mode=cfg.arch.skip,
    )
    decoder = SRFModule(
        embed_dims=[16,32,64,128], mid_dim=8,
        size=(cfg.load_width, cfg.load_height),
        skip_mode=cfg.arch.skip, upsample_mode=cfg.arch.upsample,
        head_mode=cfg.arch.head, srf_mode=cfg.arch.srf,
    )
    model = MixerCSeg(encoder, decoder, cfg)
    criterion = build_criterion(cfg)
    return model, criterion
```

`MixerCSeg.forward` 需要支持把 RGB 和编码器中间特征传给解码器：

```python
class MixerCSeg(nn.Module):
    def forward(self, samples, return_edge=False):
        if self.cfg.arch.skip in ('stem', 'both'):
            outs, aux = self.backbone(samples, return_aux=True)
        else:
            outs, aux = self.backbone(samples), None
        return self.decoder(outs, rgb=samples, aux=aux, return_edge=return_edge)
```

### 损失工厂

`models/losses.py`：

```python
def build_criterion(cfg):
    if   cfg.loss_mode == 'bce_dice':           return BCEDice(cfg)
    elif cfg.loss_mode == 'bce_dice_dist':      return BCEDiceDist(cfg)
    elif cfg.loss_mode == 'bce_dice_boundary':  return BCEDiceBoundary(cfg)
    elif cfg.loss_mode == 'bce_dice_dist_boundary': return BCEDiceDistBoundary(cfg)
    elif cfg.loss_mode == 'bce_tversky':        return BCETversky(cfg)
    elif cfg.loss_mode == 'bce_dice_edge':      return BCEDiceEdge(cfg)
    else: raise ValueError(cfg.loss_mode)
```

其中 `BCEDice` 是原实现（`BCEWithLogitsLoss + DiceLoss(sigmoid)`，权重 0.87/0.13）。

### 数据层扩展

`datasets/crack_dataset.py` 的 `__getitem__` 在返回 dict 时，按配置附加字段：

```python
out = {'image': img, 'label': lab, 'A_paths': img_path, 'B_paths': lab_path}
if cfg.need_distance:   out['distance'] = to_tensor(signed_distance(lab_uint8), ...)
if cfg.need_edge:       out['edge']     = to_tensor(edge_map(lab_uint8), ...)
if cfg.need_thin_flag:  out['is_thin']  = torch.tensor([thin_flag], dtype=torch.float)
return out
```

注意：`label` 已二值化到 0/1；距离/边缘图要从**同一份二值化标签**计算，而不是 resize 前的原图。

### 训练脚本接口变化

`engine.py::train_one_epoch` 和 `main.py` 的训练分支需支持：

1. 当损失需要 aux（distance/edge/is_thin）时，从 batch 里取出并传给 criterion；
2. 当模型需要返回边缘输出时（G1），用 `model(samples, return_edge=True)`，并把 `(seg, edge)` 一起交给 criterion。

```python
# engine.py 训练步伪代码
def train_one_epoch(model, criterion, loader, optimizer, cfg, logger):
    model.train()
    for data in loader:
        x = data['image'].to(cfg.device); y = data['label'].to(cfg.device)
        need_edge = cfg.loss_mode == 'bce_dice_edge'
        out = model(x, return_edge=need_edge)
        aux = {k: data[k].to(cfg.device) for k in ('distance','edge','is_thin') if k in data}
        loss = criterion(out, y.float(), aux=aux) if aux else criterion(out, y.float())
        loss.backward(); optimizer.step(); optimizer.zero_grad()
```

测试/推理分支（`test.py` 和 `main.py` 的验证循环）始终 `model(x)`（不返回边缘），避免接口混乱。

---

## 一、实验 A1：距离加权 BCE

**改动文件**：`models/losses.py` 新增 `BCEDiceDist`；`datasets/crack_dataset.py` 返回 `distance`。

**实现**：

```python
class BCEDiceDist(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.dice = DiceLoss()          # 复用原 DiceLoss，smooth=1
        self.r_bce, self.r_dice = cfg.BCELoss_ratio, cfg.DiceLoss_ratio
        self.lam = cfg.dist_weight       # λ，默认 2.0
        self.sigma = cfg.dist_sigma      # σ，默认 2.0
        self.band_px = cfg.dist_band_px  # 硬带半径，默认 2
        self.mode = cfg.dist_mode        # 'gauss' | 'band'，默认 'gauss'

    def forward(self, logits, target, aux):
        # logits:(B,1,H,W)  target:(B,1,H,W)  aux['distance']:(B,1,H,W) 已是有符号距离
        phi = aux['distance']
        d = phi.abs()
        if self.mode == 'gauss':
            w = 1.0 + self.lam * torch.exp(-(d ** 2) / (2 * self.sigma ** 2))
        else:
            w = 1.0 + self.lam * (d <= self.band_px).float()
        w = w / w.mean()                                     # 归一化，保持 loss 尺度
        bce_map = self.bce(logits, target)                   # (B,1,H,W)
        loss_bce = (bce_map * w).sum() / w.sum()
        loss_dice = self.dice(logits.sigmoid(), target)
        return self.r_bce * loss_bce + self.r_dice * loss_dice
```

**超参数**：λ=2.0，σ=2.0（gauss）；或 λ=2.0，band=2（band）。先跑 gauss，再跑 band 作为对照。

**注意事项**：
- `distance` 在数据层算好后已转成 tensor；`phi.abs()` 即到边界距离，内部负号在这里无关，A2 才用到符号。
- 若某张图无前景（全背景标签），`distanceTransform` 返回全 0，`w` 退化为全 1，等价于普通 BCE，不会除零。
- 归一化必须做，否则 λ 增大时 loss 整体放大，等于变相改变学习率。

**验证**：λ=0 时输出必须与 `BCEDice` 逐位一致（等价性检查）；用一张有细裂缝的图检查权重图在裂缝像素处确实更大。

---

## 二、实验 A2：Boundary Loss

**改动文件**：`models/losses.py` 新增 `BCEDiceBoundary`；数据层同上返回 `distance`。

**实现**：

```python
class BCEDiceBoundary(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.r_bce, self.r_dice = cfg.BCELoss_ratio, cfg.DiceLoss_ratio
        self.wb = cfg.boundary_weight      # 默认 0.5
        self.bn = cfg.boundary_norm        # 默认 0 表示不归一化；>0 表示截断半径

    def forward(self, logits, target, aux):
        phi = aux['distance']              # 有符号距离图
        if self.bn > 0:
            phi = phi.clamp(-self.bn, self.bn) / self.bn
        loss_b = (phi * logits.sigmoid()).mean()
        return (self.r_bce * self.bce(logits, target)
                + self.r_dice * self.dice(logits.sigmoid(), target)
                + self.wb * loss_b)
```

**超参数**：wb=0.5；bn 先试 0（像素单位，loss_b 量级可能到几十，需要把 wb 调小到 0.01~0.05），再试 bn=20 归一化（loss_b 在 [-1,1]，wb 用 0.5）。**两种归一化方式都要试**，选不产生 NaN、收敛更快者。

**注意事项**：
- `loss_b` 可正可负（预测落在裂缝内部时 phi<0 会奖励），这是正常的；关键是它随偏移距离连续变化。
- 像素单位下 phi 可达数百（远离裂缝的背景），会主导 loss，**强烈建议 bn 归一化**并从小 wb 起步。
- 训练早期若 loss 出现 NaN 或震荡，先降 wb 一个数量级。

**验证**：wb=0 时与 `BCEDice` 等价；检查 `loss_b` 随预测远离真实边界而单调增大（用合成的"偏移预测"做单元测试）。

---

## 三、实验 B1：细裂缝过采样

**改动文件**：`datasets/crack_dataset.py` 预计算权重；`datasets/__init__.py` 训练用加权采样。

**实现（数据侧）**：

```python
# CrackDataset.__init__，仅 phase=='train' 时：
self.thin_weights = None
if cfg.thin_sample_weight > 1 and phase == 'train':
    cache = os.path.join(cfg.dataset_path, '.thin_cache.npy')
    if os.path.exists(cache):
        self.thin_weights = np.load(cache)
    else:
        flags = []
        for p in self.img_paths:
            lab = cv2.imread(lab_path_of(p), cv2.IMREAD_GRAYSCALE)
            wm = width_map(lab)                 # 2*dist_in
            fg = (lab > 0)
            thin_ratio = (wm[fg] <= cfg.thin_width_px).mean() if fg.any() else 0.0
            flags.append(1.0 if (fg.any() and thin_ratio >= 0.10) else 0.0)
        w = np.array(flags) * (cfg.thin_sample_weight - 1) + 1.0
        self.thin_weights = w / w.mean()
        np.save(cache, self.thin_weights)
```

**实现（加载侧）**，`datasets/__init__.py::CustomDatasetDataLoader.__init__`：

```python
if cfg.phase == 'train' and dataset.thin_weights is not None:
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.tensor(dataset.thin_weights, dtype=torch.double),
        num_samples=len(dataset), replacement=True)
    self.dataloader = DataLoader(dataset, batch_size=cfg.batch_size,
                                 sampler=sampler, num_workers=cfg.num_threads)
else:
    self.dataloader = DataLoader(dataset, batch_size=cfg.batch_size,
                                 shuffle=not cfg.serial_batches, num_workers=cfg.num_threads)
```

**超参数**：`thin_sample_weight=3`，`thin_width_px=2`，thin 占比阈值 0.10。

**注意事项**：缓存键要含 thin_width_px 和阈值，避免改参数后用旧缓存；测试阶段**绝不**改采样。

**验证**：打印每个 epoch 采样到的 thin 图占比，确认从自然占比提升到目标占比；同时打印 thin 图被采样次数分布，确认有放回采样生效。

---

## 四、实验 G1：边缘辅助监督

**改动文件**：`models/decoder/SRF.py` 加边缘头；`models/losses.py` 新增 `BCEDiceEdge`；数据层返回 `edge`；`engine.py`/`main.py` 训练分支用 `return_edge=True`。

**实现（模型侧，SRFModule）**：

```python
# __init__
self.edge_head = nn.Conv2d(mid_dim, 1, kernel_size=1)

# forward(self, inputs, rgb=None, aux=None, return_edge=False)
#   ... 原计算得到 x (B, mid_dim, 512, 512)，进入 linear_pred 前：
seg = self.linear_pred(x)
if return_edge:
    edge = self.edge_head(x)
    return seg, edge
return seg
```

`MixerCSeg.forward` 透传 `return_edge`；`SRFModule` 的 `forward` 增加同名参数。

**实现（损失侧）**：

```python
class BCEDiceEdge(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.base = BCEDice(cfg)
        self.edge_bce = nn.BCEWithLogitsLoss()
        self.we = cfg.edge_weight   # 默认 0.5

    def forward(self, out, target, aux):
        seg, edge = out             # 训练时模型返回 (seg, edge)
        edge_gt = aux['edge']
        return self.base(seg, target) + self.we * self.edge_bce(edge, edge_gt)
```

**训练接口**：`engine.py` 中 `need_edge = (cfg.loss_mode == 'bce_dice_edge')`，`out = model(x, return_edge=need_edge)`，`criterion(out, y, aux={'edge': data['edge']})`。推理/验证分支始终 `model(x)` 返回单张量。

**超参数**：we=0.5，可扫描 0.3/0.5/1.0。

**注意事项**：边缘图用形态学梯度（3×3 膨胀减腐蚀），比 Sobel 稳定；边缘头输入是 mid_dim 通道的融合特征（进入分割头之前），不是 seg 输出之后。

**验证**：we=0 时退化为 `BCEDice`；检查边缘 logits 形状 (B,1,512,512)；反向传播能到 edge_head。

---

## 五、实验 F1：分割头加入 3×3 深度卷积

**改动文件**：`models/decoder/SRF.py` 的 `linear_pred`。

**实现**：

```python
if head_mode == '1x1':
    self.linear_pred = nn.Sequential(           # 原实现
        nn.Conv2d(mid_dim, mid_dim//4, 1),
        nn.Conv2d(mid_dim//4, mid_dim//4, 1, groups=mid_dim//4),
        nn.Conv2d(mid_dim//4, 1, 1),
        nn.Conv2d(1, 1, 1),
    )
elif head_mode == 'dw3':
    self.linear_pred = nn.Sequential(
        nn.Conv2d(mid_dim, mid_dim//4, 1),                       # 8 -> 2
        nn.Conv2d(mid_dim//4, mid_dim//4, 3, padding=1, groups=mid_dim//4),  # depthwise 3×3
        nn.Conv2d(mid_dim//4, mid_dim//4, 1),                    # 2 -> 2
        nn.Conv2d(mid_dim//4, 1, 1),                             # 2 -> 1
    )
```

**注意事项**：mid_dim//4=2，groups=2 的深度卷积可行；输出保持 (B,1,512,512)。

**验证**：对比 F1 与 E0 的输出形状、参数量（增量极小）；确认梯度可回传。

---

## 六、实验 D1：原始 RGB 跳跃连接

**改动文件**：`models/decoder/SRF.py`。

**实现**：

```python
# __init__，仅 skip_mode in ('rgb','both') 时：
self.rgb_proj = nn.Sequential(
    nn.Conv2d(3, mid_dim, 3, padding=1),
    nn.GroupNorm(1, mid_dim),      # mid_dim=8，组数=1
    nn.ReLU(inplace=True),
    nn.Conv2d(mid_dim, mid_dim, 3, padding=1),
)

# forward，在 self.block(...) 之后、linear_pred 之前：
if self.skip_mode in ('rgb','both') and rgb is not None:
    x = x + self.rgb_proj(rgb)      # rgb:(B,3,512,512) -> (B,mid_dim,512,512)
```

**注意事项**：融合位置必须在 `self.block` 输出的 `(B,mid_dim,512,512)` 上，形状才对齐；`rgb_proj` 保持分辨率不变（都是 512）。

**验证**：前向输出形状 (B,1,512,512)；参数增量约 0.0008M，几乎可忽略；`skip_mode=none` 时完全等价原模型。

---

## 七、实验 I1：SRF 去掉空间注意力门控

**改动文件**：`models/decoder/SRF.py`。

**实现**：`srf_mode='none'` 时跳过 SRModule 的相乘，只做对齐：

```python
if self.srf_mode == 'none':
    _,_,H,W = x1.shape
    x2 = F.interpolate(x2, size=(H,W), mode='bilinear', align_corners=False)
    x3 = F.interpolate(x3, size=(H,W), mode='bilinear', align_corners=False)
    x4 = F.interpolate(x4, size=(H,W), mode='bilinear', align_corners=False)
else:
    x2, x3, x4 = self.sr_module(x1, x2, x3, x4)   # 原实现
```

其余（后续上采样、拼接、block、head）不变。

**验证**：输出形状不变；与原模型 key 一致（未删模块，只是不调用相乘分支）。

---

## 八、实验 J1：LocalModule 无门控残差

**改动文件**：`VMamba/models/utils.py::LocalModule`。

**实现**：`__init__(dim, local_mode='gate')`；`forward` 在 GroupNorm 后分支：

```python
# forward(self, x, h, w)，x:(B,L,C)，先转 (B,C,H,W) 后 in_norm
if self.local_mode == 'gate':                 # 原实现
    g = torch.sigmoid(self.conv1(self.maxpool(x)))
    x = g * x
    x = self.conv2(x)
elif self.local_mode == 'nogate_res':
    x = x + self.conv2(self.maxpool(x))       # 去掉乘法门控，保留 maxpool 空间信息
elif self.local_mode == 'nogate':
    x = self.conv2(x)
elif self.local_mode == 'resgate':
    g = torch.sigmoid(self.conv1(self.maxpool(x)))
    x = x + g * self.conv2(x)
elif self.local_mode == 'leaky':
    g = 0.5 + 0.5*torch.sigmoid(self.conv1(self.maxpool(x)))
    x = g * self.conv2(x)
# 最后 permute 回 (B,L,C)
```

**透传**：`local_mode` 从 `SS2Dv2.__initv2__` 传入 `LocalModule`，`TransMixer`/`SS2D`/`VSS` 逐层透传。

**验证**：`local_mode='gate'` 与原实现逐位一致；各模式输出形状 (B,L,C) 不变。

---

## 九、实验 K1：方向编码置零

**改动文件**：`models/layers/hog_edge.py::HoGEdgeGateConv`。

**实现**：`dir_mode='zero'` 时保留 `hog_feat` 模块，forward 里算完方向特征后置零：

```python
x = image2patches(x)
if self.dir_mode == 'zero':
    x_hog = self.hog_feat(self.get_hog_feature(x))   # 形状 (B', in_dim, 1, 1)
    x_hog = torch.zeros_like(x_hog)
elif self.dir_mode == 'none':
    x_hog = None                                     # 不计算
else:
    x_hog = self.hog_feat(self.get_hog_feature(x))
x1 = torch.sigmoid(self.weight(x if x_hog is None else (x + x_hog)))
...
```

**注意事项**：`zero` 保留模块所以参数量/checkpoint key 与 baseline 完全一致，能直接严格加载；`none` 删模块则 key 变少，加载要 `strict=False` 或重训。

**过程观察**：额外统计 `x_hog` 的梯度范数与通道激活，看方向编码是否被模型利用。

**验证**：`dir_mode='hog'` 与原实现一致；`zero` 下前向输出应接近（但非完全等于）删除方向模块的结果。

---

## 十、实验 M2：方向主方向驱动旋转卷积（含 M1 旋转卷积依赖实现）

M2 的角度来源是方向直方图主方向，但旋转卷积本体复用 M1 的实现，因此这里先给出 M1 的旋转深度卷积，再给 M2 的角度计算。

**改动文件**：`models/layers/hog_edge.py` 新增 `RotatedDepthwiseConv` 与 `EdgeConvRot`。

**实现（M1 的可旋转深度卷积）**：

```python
class RotatedDepthwiseConv(nn.Module):
    def __init__(self, ch, k=3):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.randn(ch, 1, k, k) * 0.1)
        self.angle_head = nn.Sequential(
            nn.Conv2d(ch, ch, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, ch*2),
        )
        # 初始化角度头最后一层权重/偏置为 0，使初始角度=0
        nn.init.zeros_(self.angle_head[-1].weight)
        nn.init.zeros_(self.angle_head[-1].bias)

    def angle(self, x):
        out = self.angle_head(x)                     # (B, 2*ch)
        c, s = out[:, :ch], out[:, ch:]
        return 0.5 * torch.atan2(s, c)               # (B, ch)

    def rotate_kernel(self, theta):
        B, C = theta.shape; k = self.k
        ys, xs = torch.meshgrid(torch.linspace(-1,1,k), torch.linspace(-1,1,k), indexing='ij')
        cs, sn = torch.cos(theta)[:,:,None,None], torch.sin(theta)[:,:,None,None]
        xr = cs*xs[None,None] + sn*ys[None,None]
        yr = -sn*xs[None,None] + cs*ys[None,None]
        grid = torch.stack([xr, yr], dim=-1)         # (B,C,k,k,2)
        W = self.weight.unsqueeze(0).expand(B,C,1,k,k).reshape(B*C,1,k,k)
        K = F.grid_sample(W, grid.reshape(B*C,k,k,2), mode='bilinear',
                          padding_mode='zeros', align_corners=True)
        return K.view(B, C, 1, k, k)

    def forward(self, x):
        theta = self.angle(x)
        K = self.rotate_kernel(theta)
        outs = [F.conv2d(x[b:b+1], K[b], padding=k//2, groups=x.shape[1]) for b in range(x.shape[0])]
        return torch.cat(outs, dim=0)
```

`EdgeConvRot`：`in_proj(1×1) -> RotatedDepthwiseConv -> out_proj(1×1)`。

**注意事项**：
- 逐样本循环卷积因为 batch=1 可接受；batch>1 需 unfold/einsum 优化。
- `atan2` 范围 (-π/2, π/2]，裂缝方向无向（周期 π），所以除以 2 用 2θ 参数化避免跳变。
- 旋转后核采样到外部零区域，角度大时核变弱，属预期；需监控 loss 稳定。

**验证**：θ=0 时 K==weight；θ=π/2 时 K≈weight 转置；梯度能到 weight 和 angle_head。

**实现（M2 的角度来源：方向直方图主方向）**：

```python
# hist (B', nbins, Hc, Wc)；bin_centers
cos2 = (hist * cos(2*bin_centers)).sum(dim=1)   # (B',Hc,Wc)
sin2 = (hist * sin(2*bin_centers)).sum(dim=1)
theta = 0.5 * torch.atan2(sin2, cos2)           # 主方向，可全局池化成 (B',1,1)
```

其余旋转卷积逻辑同 M1。**判定**：与 L2、M1 对比，判断方向编码能否指导卷积核。

---

## 附：执行顺序建议

1. **第一批（损失，成本最低）**：A1、A2、B1 —— 直接验证"损失不敏感 + 样本占比"假设。
2. **第二批（结构，针对空间分辨率与边界）**：D1、F1、G1 —— 与损失改动互补。
3. **第三批（门控消融）**：I1、J1 —— 验证"乘法门控压制弱信号"。
4. **第四批（方向编码存疑）**：K1、M2 —— 方法论结论；K1 成本低可先做，M2 需先实现 M1 旋转卷积。

每批内部各实验相互独立，可并行；跨批机制互补项（如 A1 + D1）待单项验证有效后再进入组合实验。
