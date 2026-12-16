# MixerCSeg 消融实验设计文档（详细实现版）

> 本文档是每个消融实验的**可执行实现规格**。每个实验独立、可复现、可对比，默认关闭所有改动时回到基线。新组件统一放 `models/` 下，通过工厂函数按配置切换，是组件级替换而非重写模型。

---

## 一、基础设施

### 1.1 通用约定

- 输入图像 `(B,3,512,512)`，标签 `(B,1,512,512)`，取值 0/1；模型输出 logits `(B,1,512,512)`（未经 sigmoid）。
- 所有距离图、边缘图在 **CPU 上用 numpy + opencv 计算**，再转成与预测同设备、同 dtype 的 tensor；batch 为 1 时逐图计算，避免 GPU 上做距离变换。
- 每个实验只改一处，其余开关保持默认；默认配置即基线 E0。

### 1.2 通用工具函数（新增 `models/seg_utils.py`）

这几个工具被多个实验复用，先定义好，避免重复实现。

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

### 1.3 模型工厂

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

### 1.4 损失工厂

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

其中 `BCEDice` 是原实现（`BCEWithLogitsLoss + DiceLoss(sigmoid)`，权重 0.87/0.13），其余按下面各实验实现。

### 1.5 数据层扩展

`datasets/crack_dataset.py` 的 `__getitem__` 在返回 dict 时，按配置附加字段：

```python
out = {'image': img, 'label': lab, 'A_paths': img_path, 'B_paths': lab_path}
if cfg.need_distance:   out['distance'] = to_tensor(signed_distance(lab_uint8), ...)
if cfg.need_edge:       out['edge']     = to_tensor(edge_map(lab_uint8), ...)
if cfg.need_thin_flag:  out['is_thin']  = torch.tensor([thin_flag], dtype=torch.float)
return out
```

注意：`label` 已二值化到 0/1；距离/边缘图要从**同一份二值化标签**计算，而不是 resize 前的原图。

### 1.6 训练脚本的接口变化

`engine.py::train_one_epoch` 和 `main.py` 的训练分支需支持：

1. 当损失需要 aux（distance/edge/is_thin）时，从 batch 里取出并传给 criterion；
2. 当模型需要返回边缘输出时（G 组），用 `model(samples, return_edge=True)`，并把 `(seg, edge)` 一起交给 criterion。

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

## 二、基线 E0

- **配置**：全部开关默认，`loss_mode=bce_dice`，seed=42，DeepCrack，nbins=180，val 选模。
- **预期**：mIoU≈0.9054。作为所有实验的对照，也是每次改动前先跑通一遍的 sanity check。

---

## 三、实验详细实现

> 每个实验给出：改动文件与函数、完整实现（伪代码到可写代码粒度）、超参数、数值/形状注意事项、验证方法。

---

### 实验 A1：距离加权 BCE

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

### 实验 A2：Boundary Loss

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

### 实验 A3：距离加权 BCE + Boundary Loss 组合

**改动文件**：新增 `BCEDiceDistBoundary`，把 A1 的加权 BCE 与 A2 的 boundary 项叠加：

```python
loss = r_bce * weighted_bce + r_dice * dice + wb * loss_b
```

其余与 A1、A2 相同。**验证**：λ=0 且 wb=0 时退化为 `BCEDice`。

---

### 实验 B1：细裂缝过采样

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

### 实验 B2：细裂缝损失侧加权

**改动文件**：`models/losses.py` 或新 criterion 包装；数据层返回 `is_thin`。

**实现**：

```python
class ThinWeighted(nn.Module):
    def __init__(self, base_criterion, thin_loss_weight):
        super().__init__()
        self.base = base_criterion
        self.alpha = thin_loss_weight   # 默认 1.0

    def forward(self, logits, target, aux):
        # batch=1，逐图加权
        w = 1.0 + self.alpha * aux['is_thin'].squeeze()   # (B,)
        loss = self.base(logits, target, aux)             # 逐样本 loss，若 base 返回标量则需逐样本算
        return (loss * w).mean()
```

**实现要点**：原 `bce_dice` 返回标量，需要改成返回逐样本 loss（对每个样本分别算 BCE+Dice 再按 w 加权）。因此要么在 `ThinWeighted` 里重写逐样本计算，要么让 base criterion 支持 `reduction='none'`。**建议直接写一个 `BCEDiceThin`**，在内部对 batch 循环或按样本求和后加权：

```python
class BCEDiceThin(nn.Module):
    def forward(self, logits, target, aux):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none').mean(dim=(1,2,3))
        dice = per_sample_dice(logits.sigmoid(), target)     # (B,)
        w = 1.0 + self.alpha * aux['is_thin'].view(-1)
        return (self.r_bce * bce + self.r_dice * dice).mul(w).mean()
```

**超参数**：`thin_loss_weight=1.0`（即 thin 图 loss 翻倍）。

**注意事项**：与 B1 的差别在于 B1 改采样频率、B2 改损失幅度，两者要分开跑分开比。

**验证**：α=0 时与 `BCEDice` 等价。

---

### 实验 C1：Tversky 损失

**改动文件**：`models/losses.py` 新增 `BCETversky`。

**实现**：

```python
class BCETversky(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.alpha, self.beta = cfg.tversky_alpha, cfg.tversky_beta  # 0.3, 0.7
        self.r_bce, self.r_dice = cfg.BCELoss_ratio, cfg.DiceLoss_ratio
        self.smooth = 1.0

    def forward(self, logits, target, aux=None):
        p = logits.sigmoid()
        tp = (p * target).sum()
        fp = (p * (1 - target)).sum()
        fn = ((1 - p) * target).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha*fp + self.beta*fn + self.smooth)
        return self.r_bce * self.bce(logits, target) + self.r_dice * (1 - tversky)
```

**注意事项**：β>α 时对漏检惩罚更重；sum 建议对 (1,2,3) 维求，得到 (B,) 再 mean，与 DiceLoss 一致；平滑常数 1.0 保持。

**验证**：α=β=0.5 且用 (1-tversky) 应近似 Dice 但数值不同（分母不同），不必强求等价；只需确认梯度可回传、loss 非负。

---

### 实验 G1：边缘辅助监督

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

### 实验 G2：边缘辅助 + 多尺度深监督

**改动文件**：同上，另在各尺度特征加预测头。

**实现（模型侧）**：SRFModule 保存四个尺度在各自分辨率下的特征（x1:128、x2:64、x3:32、x4:16 已对齐到 x1 分辨率前各自存在，注意实际四个尺度特征是 x1/x2/x3/x4，分辨率 128/64/32/16），为每个尺度加：

```python
self.deep_heads = nn.ModuleList([nn.Conv2d(mid_dim, 1, 1) for _ in range(4)])
```

各尺度 head 作用在**各自分辨率**的特征上（即 x1 在 128、x2 在 64……，不先上采样到 512），输出对应分辨率的 seg logits。

**实现（损失侧）**：

```python
class BCEDiceEdgeDeep(nn.Module):
    def forward(self, outs, target, aux):
        # outs: (seg_512, edge_512, [seg_128, seg_64, seg_32, seg_16])
        seg_512, edge_512, deep = outs
        scales = [1.0, 0.5, 0.25, 0.1]
        loss = base_loss(seg_512, target) + we * bce(edge_512, aux['edge'])
        for s_logit, s in zip(deep, scales):
            gt_s = F.interpolate(target, size=s_logit.shape[-2:], mode='nearest')
            loss += s * (r_bce*bce(s_logit, gt_s) + r_dice*dice(s_logit.sigmoid(), gt_s))
        return loss
```

**注意事项**：多尺度 GT 用 `mode='nearest'` 下采样，避免再次引入边界模糊；四个尺度特征要按分辨率对应（128/64/32/16）。接口复杂，建议先跑通 G1 再实现 G2。

**验证**：深监督权重全 0 时退化为 G1。

---

### 实验 D1：原始 RGB 跳跃连接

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

### 实验 D2：Stem 1/2 分辨率特征跳跃连接

**改动文件**：`models/utils.py`（Stem）、`models/encoder/vss_block.py`（VSSEncoder）、`models/decoder/SRF.py`、`models/segmentor/MixerCSeg.py`。

**实现（Stem）**：

```python
# 原 Stem.forward 拆成：
def forward(self, x, return_mid=False):
    x1 = self.conv[0](x)        # (B, dim//8, 256, 256)  对 stage1 dim=16 -> 2 通道
    x = self.conv[1](x1)        # (B, dim//4, 128, 128)
    x = self.conv[2](x)
    x = self.conv[3](x)         # (B, dim, 128, 128)
    if return_mid:
        return x, x1
    return x
```

**实现（VSSEncoder）**：

```python
# __init__ 保存 self.skip_mode
# forward
def forward(self, x, return_aux=False):
    if self.skip_mode in ('stem','both') and self.is_patch_embed:
        x, stem_mid = self.patch_embed(x, return_mid=True)
    elif self.is_patch_embed:
        x = self.patch_embed(x); stem_mid = None
    outs = []
    for i in range(self.num_layers):
        x = self.vss_layers[i](x)
        outs.append(x)
        if i < self.num_layers - 1:
            x = self.downsamples[i](x)
    if return_aux:
        return outs, {'stem_half': stem_mid}
    return outs
```

**实现（SRFModule）**：

```python
# __init__，仅 skip_mode in ('stem','both') 时：
self.stem_proj = nn.Sequential(
    nn.Conv2d(embed_dims[0] // 8, mid_dim, 3, padding=1),  # 2 -> 8
    nn.GroupNorm(1, mid_dim), nn.ReLU(inplace=True),
)
# forward，在 block 之后：
if self.skip_mode in ('stem','both') and aux is not None:
    s = self.stem_proj(aux['stem_half'])           # (B,mid_dim,256,256)
    s = F.interpolate(s, size=self.size, mode='bilinear', align_corners=False)
    x = x + s
```

**注意事项**：`stem_proj` 输入通道数 = `embed_dim[0]//8`（stage1 的 Stem 第一层输出通道），这是硬编码假设，改 embed_dim 时要同步改；`MixerCSeg.forward` 里 `return_aux=True` 时 backbone 返回 `(outs, aux)`，需正确解包。

**验证**：`skip_mode=none` 时 `VSSEncoder.forward` 返回类型与原一致（纯 list）；打开后 stem_mid 形状 (B,2,256,256)；严格加载原 checkpoint 不报错。

---

### 实验 D3：RGB + Stem 双跳跃连接

两分支都启用，投影结果在 `self.block` 后叠加：`x = x + rgb_proj(rgb) + stem_up`。其余同 D1、D2。

---

### 实验 E1：像素重排上采样

**改动文件**：`models/decoder/SRF.py`。

**实现**：

```python
# __init__，仅 upsample_mode != 'bilinear' 时创建：
self.block_low = nn.Sequential(
    nn.Conv2d(mid_dim*4, mid_dim*4, 1), nn.GroupNorm(4, mid_dim*4),
    nn.Conv2d(mid_dim*4, mid_dim, 1),   nn.GroupNorm(1, mid_dim),
    nn.ReLU(inplace=True),
)
if upsample_mode == 'pixelshuffle':
    self.up_head = nn.Sequential(
        nn.Conv2d(mid_dim, mid_dim*16, 1),   # 8 -> 128
        nn.PixelShuffle(4),                  # (B,8,512,512)
        nn.Conv2d(mid_dim, mid_dim, 3, padding=1, groups=mid_dim),
        nn.GroupNorm(1, mid_dim), nn.ReLU(inplace=True),
    )
```

**forward 分支**：

```python
if self.upsample_mode == 'bilinear':
    # 原逻辑：各自上采样到 512 -> cat(32) -> self.block -> linear_pred
    ...
else:
    # x1..x4 已通过 SRModule 对齐到 x1 分辨率(128×128)
    feat = torch.cat([x1, x2, x3, x4], dim=1)     # (B,32,128,128)
    feat = self.block_low(feat)                    # (B,8,128,128)
    if skip 分支启用: 在此把 skip 上采样到 128 或先上采样后融合（见注意）
    feat = self.up_head(feat)                      # (B,8,512,512)
    x = self.linear_pred(feat)
```

**注意事项**：
- `mid_dim=8`，PixelShuffle(4) 需要 `8*16=128` 通道，恰好整除；4 倍放大对应 16 通道倍率。
- 若同时启用 skip，融合位置放 `up_head` 之后（都是 512 分辨率），避免 128 分辨率下 skip 通道与 feat 通道对齐问题。
- 参数量/FLOPs 有变化，训练时记录并与 E0 对比。

**验证**：输出形状 (B,1,512,512)；数值无 NaN；记录推理一张图的耗时与显存。

---

### 实验 E2：转置卷积上采样

同 E1，仅 `up_head` 换成：

```python
self.up_head = nn.Sequential(
    nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=4, stride=4),  # 8->8, 128->512
    nn.Conv2d(mid_dim, mid_dim, 3, padding=1, groups=mid_dim),
    nn.GroupNorm(1, mid_dim), nn.ReLU(inplace=True),
)
```

**注意事项**：转置卷积核 4、步长 4 精确 4 倍放大；容易出现棋盘伪影，后接 3×3 深度卷积缓解；其余与 E1 相同。

---

### 实验 F1：分割头加入 3×3 深度卷积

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

### 实验 F2：分割头加入多方向条带卷积

**改动文件**：`models/layers/hog_edge.py` 提供条带核构造；`models/decoder/SRF.py` 的 head 用 strip 模块。

**实现（条带核构造，放 hog_edge.py）**：

```python
def make_strip_kernel(k, angle_deg):
    """返回 (1,1,k,k) 归一化条带核。angle_deg ∈ {0,45,90,135}。"""
    center = k // 2
    ys, xs = torch.meshgrid(torch.arange(k)-center, torch.arange(k)-center, indexing='ij')
    t = math.radians(angle_deg)
    xr = xs*math.cos(t) + ys*math.sin(t)
    yr = -xs*math.sin(t) + ys*math.cos(t)
    K = ((yr.abs() < 0.5) & (xr.abs() <= center+0.5)).float()
    return (K / K.sum()).view(1,1,k,k)
```

**实现（strip 模块，供 head 用）**：

```python
class StripHead(nn.Module):
    def __init__(self, dim, k=3):
        super().__init__()
        self.angles = [0, 45, 90, 135]
        self.kernels = nn.ParameterList([
            nn.Parameter(make_strip_kernel(k, a).repeat(dim,1,1,1)) for a in self.angles])
        self.dir_score = nn.Conv2d(dim, 4, 1)      # 学习方向权重
        self.out = nn.Conv2d(dim, dim, 1)
    def forward(self, x):
        w = torch.softmax(self.dir_score(x), dim=1)   # (B,4,H,W)
        y = 0
        for i, K in enumerate(self.kernels):
            y = y + w[:,i:i+1] * F.conv2d(x, K, padding=1, groups=x.shape[1])
        return self.out(y)
```

`head_mode='strip'` 时 `linear_pred = Sequential(Conv2d(mid_dim, mid_dim//4,1), StripHead(mid_dim//4), Conv2d(mid_dim//4,1,1))`。

**验证**：条带核在 0° 是中间行、90° 是中间列、45/135 是对角线；k=3 时权重和=1。

---

### 实验 I1：SRF 去掉空间注意力门控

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

### 实验 I2：SRF 残差门控

`res` 模式：把低层特征乘以 `(1 + att_map)`：

```python
elif self.srf_mode == 'res':
    _,_,H,W = x1.shape
    att_map = torch.sigmoid(self.sr_module.att(x1))     # (B,1,H,W)
    for f in (x2, x3, x4):
        f_up = F.interpolate(f, size=(H,W), mode='bilinear', align_corners=False)
        ... f_up * (1.0 + att_map) ...
```

**验证**：att_map=0 时退化为 I1。

---

### 实验 J1：LocalModule 无门控残差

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

### 实验 J2/J3/J4

- **J2 `resgate`**：见 J1 的 resgate 分支。
- **J3 `leaky`**：见 J1 的 leaky 分支。
- **J4 仅 stage1**：在 `VSSEncoder.__init__` 构造各 stage 的 VSS 时，第 0 层传 `local_mode=local_mode_stage1 or local_mode`，其余层传 `local_mode`；`local_mode_stage1='nogate_res'`、`local_mode='gate'`。

---

### 实验 K1：方向编码置零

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

### 实验 K2：方向编码删除

同 K1，但 `dir_mode='none'` 且 `__init__` 不创建 `hog_feat`；forward 直接 `x1 = sigmoid(self.weight(x))`。

**验证**：记录删除后参数量下降与单图耗时下降（省去 `get_hog_feature` 的 Python 循环）。

---

### 实验 L1：多角度条带核（学习式权重）

**改动文件**：`models/layers/hog_edge.py` 新增 `EdgeConvMultiAngle`；`HoGEdgeGateConv` 按 `kernel_mode` 用它替换 `weight` 与 `fuse_block` 里的 EdgeConv。

**实现（EdgeConvMultiAngle）**：

```python
class EdgeConvMultiAngle(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, k=3):
        super().__init__()
        self.in_proj = nn.Conv2d(in_ch, mid_ch, 1)
        self.angles = [0, 45, 90, 135]
        self.kernels = nn.ParameterList([
            nn.Parameter(make_strip_kernel(k, a).repeat(mid_ch,1,1,1)) for a in self.angles])
        self.dir_score = nn.Conv2d(mid_ch, 4, 1)
        self.out_proj = nn.Conv2d(mid_ch, out_ch, 1)

    def forward(self, x):
        x = self.in_proj(x)
        w = torch.softmax(self.dir_score(x), dim=1)     # (B,4,H,W)
        y = 0
        for i, K in enumerate(self.kernels):
            y = y + w[:,i:i+1] * F.conv2d(x, K, padding=k//2, groups=x.shape[1])
        return self.out_proj(y)
```

**透传**：`kernel_mode='multi_angle'` 时 `HoGEdgeGateConv` 用 `EdgeConvMultiAngle` 构造 `self.weight` 和 `self.fuse_block`（`conv` 主分支保持 1×1 不变）。

**验证**：与 F2 的 strip 模块共享核构造；检查四方向卷积结果形状 (B,mid_ch,H,W)。

---

### 实验 L2：多角度条带核（方向编码加权）

方向权重来源改为方向直方图：

```python
# 修改 get_hog_feature，额外返回原始计数直方图 hist (B', nbins, Hc, Wc)
# 按 bin 中心角度分组到 {0,45,90,135}：
bin_centers = linspace(pi/(2*nbins), pi-pi/(2*nbins), nbins)
# 对每个方向 a，找距离 |θ-a| 或 π-|θ-a| 最小的 bin，组内求和 -> hist4 (B',4,Hc,Wc)
w = softmax(hist4 * temp, dim=1)   # 可选温度 temp
# w 插值到 patch 分辨率后乘到四方向卷积结果上
```

**判定**：与 L1 对比，看"方向编码加权"是否优于"学习式权重"。

---

### 实验 M1：旋转卷积（可学习角度）

**改动文件**：`models/layers/hog_edge.py` 新增 `RotatedDepthwiseConv` 与 `EdgeConvRot`。

**实现（可旋转深度卷积）**：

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

---

### 实验 M2：旋转卷积（方向编码主方向）

角度来源改为从方向直方图计算主方向：

```python
# hist (B', nbins, Hc, Wc)；bin_centers
cos2 = (hist * cos(2*bin_centers)).sum(dim=1)   # (B',Hc,Wc)
sin2 = (hist * sin(2*bin_centers)).sum(dim=1)
theta = 0.5 * torch.atan2(sin2, cos2)           # 主方向，可全局池化成 (B',1,1)
```

其余旋转卷积逻辑同 M1。**判定**：与 M1、L2 对比，判断方向编码能否指导卷积核。

---

### 实验 N1：自适应软路由（逐通道）

**改动文件**：`VMamba/models/vmamba.py::SS2Dv2.__initv2__` 与 `forward_corev2`。

**实现（构造，soft 分支）**：

```python
if mixer_mode == 'hard':    # 原实现
    global_dim = int(mix_dim * g_ratio); local_dim = mix_dim - global_dim
    self.global_module = Attention(global_dim, num_heads=8)
    self.local_module = LocalModule(local_dim, local_mode=...)
elif mixer_mode == 'soft':
    self.global_module = Attention(mix_dim, num_heads=16)
    self.local_module = LocalModule(mix_dim, local_mode=...)
    self.router_scale = nn.Parameter(torch.ones(mix_dim))
    self.router_bias = nn.Parameter(torch.zeros(mix_dim))
    self.router_temp = cfg.router_temp   # 默认 1.0
```

**实现（forward_corev2，soft 分支，在 ys 得到 (B,mix_dim,L) 后）**：

```python
if self.mixer_mode == 'soft':
    dt_soft = F.softplus(dts + delta_bias.view(-1)[None,:,None])   # (B,mix_dim,L)
    ch_stat = dt_soft.mean(dim=-1)                                 # (B,mix_dim)
    mu = ch_stat.mean(1, keepdim=True)
    sd = ch_stat.std(1, keepdim=True).clamp_min(1e-5)
    z = (ch_stat - mu) / sd
    r = torch.sigmoid((self.router_scale*z + self.router_bias)/self.router_temp)  # (B,mix_dim)
    x_tok = ys.permute(0,2,1)                                      # (B,L,mix_dim)
    y_g = self.global_module(x_tok).permute(0,2,1)                 # (B,mix_dim,L)
    y_l = self.local_module(x_tok, H, W).permute(0,2,1)
    r3 = r[..., None]
    ys = r3 * y_g + (1 - r3) * y_l
```

**注意事项**：
- `mix_dim = 4 * d_inner = 4 * 2 * d_model`，stage 维度为 128/256/512/1024，均能被 16 整除；`Attention` 内 GroupNorm 组数 `dim//8` 也整除。
- 全宽 Attention 显著增加显存/计算，尤其 stage4（mix_dim=1024），训练前先测单层峰值显存，6GB 卡可能 OOM，必要时先只在浅层启用或降低 num_heads。

**过程观察**：可视化每通道 r 的分布直方图与随训练的演化，看是否学到偏离 0.5 的有意义分配。

**验证**：`mixer_mode='hard'` 与原实现逐位一致。

---

### 实验 N2：自适应软路由（样本级标量）

将 N1 的逐通道路由改为每样本一个标量：对通道统计量再做一次跨通道平均得到 (B,)，`r = sigmoid(scale*z_sample + bias)`，两分支输出按 `r` 标量混合。其余同 N1。

---

### 组 Z：组合实验

在单项验证有效后，选取**机制互补且不冲突**的改动组合（如 A1+D1、A1+F1、D1+E1+F1）。组合实验的每个成员必须先单独通过验证，组合后再与成员逐一对比，确认"组合增益 > 单项增益"。成员清单在阶段一结果出来后确定。

---

## 四、实验矩阵总表

| exp_id | 组 | 假设 | 关键配置 | 主要观察指标 |
|---|---|---|---|---|
| E0 | base | 基线 | 全默认 | 全部 |
| **A1** | loss | 距离加权改善细裂缝/边界 | loss=dist | thin recall, band_fn |
| **A2** | loss | 边界损失提供方向梯度 | loss=boundary | ±1px, ±2px |
| A3 | loss | 两者互补 | loss=dist_boundary | thin, boundary |
| **B1** | sample | 过采样改善细裂缝 | thin_sample_weight=3 | thin recall |
| B2 | loss | 损失侧加权改善细裂缝 | thin_loss_weight=1 | thin recall |
| C1 | loss | 偏召回减少漏检 | loss=tversky | thin recall, precision |
| **G1** | loss | 边缘监督改善边界 | loss=edge | band_err, ±1px |
| G2 | loss | 多尺度边缘监督 | loss=edge+deep | band_err |
| **D1** | structure | RGB skip 恢复高分辨率 | skip=rgb | thin recall, band_fn |
| D2 | structure | Stem skip 恢复高分辨率 | skip=stem | thin recall, band_fn |
| D3 | structure | 双 skip 互补 | skip=both | thin recall, band_fn |
| E1 | structure | 可学习上采样改善边界 | upsample=pixelshuffle | band_err, FLOPs |
| E2 | structure | 转置卷积上采样 | upsample=deconv | band_err |
| **F1** | structure | 3×3 head 对齐边界 | head=dw3 | ±1px, band |
| F2 | structure | 多方向 head 处理斜边界 | head=strip | ±1px |
| **I1** | gate | SRF 去门控防压制 | srf=none | thin recall, band_fn |
| I2 | gate | SRF 残差门控 | srf=res | thin recall |
| **J1** | gate | Local 无门控残差 | local=nogate_res | thin recall |
| J2 | gate | Local 残差门控 | local=resgate | thin recall |
| J3 | gate | Local 下限门控 | local=leaky | thin recall |
| J4 | gate | 仅 stage1 去门控 | local_stage1=nogate_res | thin recall |
| **K1** | ablation | 方向编码无效 | dir=zero | 全部（对比 E0） |
| K2 | ablation | 方向分支删除 | dir=none | 全部（对比 E0） |
| L1 | ablation | 多角度核改善斜裂缝 | kernel=multi_angle | 斜裂缝边界 |
| L2 | ablation | 方向编码加权核 | kernel=multi_angle+dir | 斜裂缝边界 |
| M1 | ablation | 旋转卷积改善斜裂缝 | kernel=rotconv | 斜裂缝边界 |
| **M2** | ablation | 方向主方向驱动旋转 | kernel=rotconv+dir | 斜裂缝边界 |
| N1 | ablation | 逐通道软路由 | mixer=soft | 指标+权重分布 |
| N2 | ablation | 样本级软路由 | mixer=soft_scalar | 指标 |
| Z1~Z3 | combo | 单项组合（待定） | 多开关 | 全部 |

> **加粗为优先推荐**（先做，覆盖两大核心问题 + 门控 + 方向编码存疑，成本低、可独立归因）：
> - **A1 / A2**：直接针对"细裂缝漏检"与"边界距离无梯度"，是损失侧最可能见效的两处。
> - **B1**：细裂缝过采样，成本最低，直接验证"样本占比"假设。
> - **G1 / F1**：分别用边缘监督和 3×3 head 直接打"2px 边界错误"。
> - **D1**：RGB 高分辨率 skip，参数量几乎为零，直接打"细裂缝信息丢失"。
> - **I1 / J1**：门控消融，验证"乘法门控压制弱信号"这个贯穿性问题。
> - **K1**：方向编码置零，回答你最关心的"方向编码到底有没有用"，是论文方法论的关键结论。
> - **M2**：用方向编码主方向驱动旋转卷积，验证"方向编码能否显式指导卷积核方向"，是 K1 的进阶补充（注意它依赖 M1 的旋转卷积实现，需先跑通 M1 再做）。

---

## 五、评估脚本与批量运行

### 5.1 单实验评估 `experiments/evaluate.py`

输入实验 ID，输出 `runs/<exp_id>/metrics.json`。流程：

```text
1. 加载 best checkpoint（val 选模）
2. 在测试集上推理，生成 *_pre.png / *_lab.png 到 runs/<exp_id>/eval/
3. 用 eval/evaluate.py 算 main 指标（mIoU/ODS/OIS/F1/P/R）
4. 用诊断脚本算 thin/medium/wide recall、boundary band、容差指标
5. 汇总写 metrics.json
```

诊断脚本 `experiments/analyze_errors.py` 的核心（复用 1.2 的距离工具）：

```python
def analyze(pred_dir):
    for gt_path, pred_path in pairs:
        gt = (imread(gt_path) > 127)
        pred = (imread(pred_path)/255.0 > 0.5)
        wm = width_map(gt); phi = signed_distance(gt)
        # 宽度分层：thin/medium/wide 按 2*dist_in 阈值分
        # 边界带：|phi|<=2
        # 各类 TP/FP/FN -> recall/precision/f1/iou
        # 容差：dilate(gt, r) 后算 relaxed recall/precision
```

### 5.2 批量并行运行 `experiments/run_all.py`

```text
读 matrix.json（实验清单）
for exp in matrix:
    if runs/<exp>/metrics.json 存在: 跳过
    else: 启动 train.py --cfg configs/<exp>.json --gpu <分配>
分配策略：--gpus 0,1 多卡并行；单卡 --gpu 0 顺序排队
每个实验进程独立写 runs/<exp>/，互不冲突
```

### 5.3 汇总 `experiments/summarize.py`

遍历 `runs/*/metrics.json`，输出 `summary.csv`，列：exp_id、group、main 各指标、thin/medium/wide recall、band_err/fn/fp、±1px/±2px。

---

## 六、从过程到结论的判断链

每个实验用因果链判断，而非只看总 mIoU：

1. **训练中**：每 epoch 输出 val 的 thin/medium/wide recall 与 band_err/fn/fp，形成逐轮曲线。声称"改善细裂缝"的实验，其 thin recall 曲线应整体高于 E0，而非偶发超过。
2. **训练后**：测试集诊断得到 main/thin/medium/wide/boundary/tolerance 六组指标。
3. **归因**：
   - `thin recall↑` 且 `band_fn↓` → 改善了漏检细裂缝；
   - `±1px/±2px↑` 且 `band_fp↓` → 改善了边界定位；
   - 总 mIoU↑ 但分项不变 → 通用提升，与本研究具体问题无关；
   - 分项变但总 mIoU 不变 → 仅局部影响，需权衡是否引入。
4. **消融验证**（K/L/M/N/I/J）：判定标准是"改动关闭/改变后，针对性指标是否按猜想方向变化"。

最终所有实验汇总进 `summary.csv`，按"组"和"解决的是哪个问题"两个维度排序，回答：哪些改动真正解决了细裂缝漏检、哪些解决了边界定位、哪些结构是冗余的。
