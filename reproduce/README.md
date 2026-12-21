# 本地复现 MixerCSeg baseline（与 Colab notebook 逐字节一致）

目标：在不依赖 Colab 的本地 GPU（RTX 3060 Laptop，sm_86，6GB）上复现
`baseline/MixerCSeg_L4_CUDA13.ipynb` 的 baseline，代码与 notebook 完全一致，
验证结果与 `baseline/diagnostics/masks/history.json`（峰值第 33 轮 mIoU≈80.76%）对齐。

## 环境

见 [setup_env.md](setup_env.md)。**实测结论**：本机只有 VS2026（MSVC 14.51），系统 nvcc 12.1/12.4
都不支持，所以必须用 **conda 的 CUDA 13 工具链 + torch cu130**（正好配 VS2026 与驱动 13.4）。
完整一键配方在 setup_env.md。

## 已验证状态（2026-12-18）

- ✅ patched 源码与 notebook 逐字节一致（apply_patches.py 原样执行 Cell 4/6）。
- ✅ 官方 DeepCrack 权重 strict 加载 + 前向 logits 正常。
- ✅ **官方权重跑测试集 → 论文 Table 1 逐项对齐到 4 位小数**（mIoU 0.9151 / ODS 0.9095 / OIS 0.9197 / F1 0.9205），
  证明前向与 notebook 逐位等价。
- ⏳ 50 轮 baseline 训练（本地 RTX 3060 约 5 小时，峰值应约第 33 轮 mIoU≈80.76%）。

## 流程

```bash
# 0) 激活环境（见 setup_env.md）

# 1) 应用 notebook 的源码补丁 + 编译 selective_scan + 跑 3 项自检
python reproduce/apply_patches.py --repo-dir D:/MixerCSeg/MixerCSeg

# 2) 摆放 DeepCrack 数据 + 构造验证视图（val 53 张伪装成 test）
python reproduce/prepare_data.py --repo-dir D:/MixerCSeg/MixerCSeg

# 3) 架构级等价验证：官方权重跑 test.py 对标论文 Table 1
python reproduce/verify.py --repo-dir D:/MixerCSeg/MixerCSeg \
    --ckpt D:/MixerCSeg/MixerCSeg/downloads/checkpoints/checkpoint_DeepCrack.pth \
    --mode eval-official

# 4) 从头训练 baseline（50 轮，参数与 notebook Cell 12 一致）
python reproduce/run_baseline.py --repo-dir D:/MixerCSeg/MixerCSeg

# 5) 训练后：dump 验证集第 1 张图的 logits，供逐位比对
python reproduce/verify.py --repo-dir D:/MixerCSeg/MixerCSeg \
    --ckpt D:/MixerCSeg/MixerCSeg/runs/DeepCrack_baseline_val_seed42/checkpoint_best.pth \
    --mode dump-logits
```

训练完成后，对比 `runs/DeepCrack_baseline_val_seed42/history.json` 与
`baseline/diagnostics/masks/history.json` 的峰值 mIoU。

## 「中间状态 / 最终 logits 一致」的含义与边界

- **代码一致**：`apply_patches.py` 直接从 notebook 里取出 Cell 4/6 原文执行（只替换路径），
  补丁结果与 notebook 逐字节一致，不存在手抄漂移。
- **超参/随机种子一致**：seed=42、lr=5e-4、BCE:Dice=0.87:0.13、nbins=180、50 轮。
- **最终 logits 一致**：同一份权重、同一张图、同一环境，前向 logits 逐位一致
  （`verify.py --mode dump-logits` 的 sha256 可复现）。
- **跨 GPU 的边界**：Colab 用 T4/L4（sm_75/sm_89），本地是 RTX 3060（sm_86）。
  CUDA/cuDNN 卷积与 `selective_scan` 在不同架构上的浮点归约顺序可能不同，
  **无法保证与 Colab 的权重/激活逐位一致**；但同一环境的指标（mIoU 等）应当对齐。
  这是浮点算子的物理限制，不是代码差异。

## 产物

- `runs/DeepCrack_baseline_val_seed42/`：history.json、checkpoint_best/latest.pth、logs、best_predictions。
- `runs/official_DeepCrack_metrics.json`：官方权重的 Table 1 对标。
- `runs/reference_logits.npy`：验证集第 1 张图的 logits 参考。
