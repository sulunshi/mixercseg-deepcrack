# 组合实验批量训练

对 **J1 + D1 恒在** 的组合，再对 **B / G1 / L3** 做全因子消融（8 组），找出最佳组合。

- `train_combo.py`：统一训练入口，5 个组件用 `--components` 开关控制。
- `run_all.py`：自动化驱动，一条指令顺序跑完 8 组。
- `postprocess.py`：训练后生成与 `docs/Exp-*/` 一致的产物（validation.csv / SHA256SUMS / curve.svg / README.md / 对比图）。

## 组件

| 开关 | 含义 | 对应 |
|---|---|---|
| J1 | LocalModule 去门控（残差相加） | docs/Exp-J1 |
| D1 | RGB 跳跃连接 | docs/Exp-D1 |
| B  | 边界监督损失（纯损失，零参数） | 组内交付 train_boundary.py |
| G1 | 边缘辅助监督头 | docs/Exp-G1 |
| L3 | 方向加权多角度条带核（= L2 方向部分 + 必加 J1） | 设计文档 L2 |

## 8 组实验（J1、D1 恒在）

| 名 | 组件 |
|---|---|
| J1D1_B_G1_L3 | J1,D1,B,G1,L3（全加） |
| J1D1_B_L3 | J1,D1,B,L3（去 G1） |
| J1D1_B_G1 | J1,D1,B,G1（去 L3） |
| J1D1_G1_L3 | J1,D1,G1,L3（去 B） |
| J1D1_B | J1,D1,B |
| J1D1_L3 | J1,D1,L3 |
| J1D1_G1 | J1,D1,G1 |
| J1D1 | J1,D1（基准） |

## 用法

前置：已完成 [../reproduce/setup_env.md](../reproduce/setup_env.md) 的环境、`apply_patches.py`、`windows_fixes.py`、`prepare_data.py`。

```bash
# 冒烟测试（每组 1 轮，验证不崩）
python run_all.py --smoke

# 完整 50 轮训练
python run_all.py --epochs 50

# 只跑某几组 / 断点续跑
python run_all.py --only J1D1,J1D1_B --epochs 50
python run_all.py --epochs 50 --skip-existing
```

产物在 `<repo>/combo_runs/<name>/`，结构与 `docs/Exp-*/` 一致（README / validation.csv / curve.svg / SHA256SUMS / artifacts/）。
训练完成后 `combo_runs/all_curves.svg` 是 8 组 mIoU 对比图。

## 判定

训练完后，先看 `all_curves.svg` 对比验证 mIoU，再对每组 best_predictions 跑
[../baseline/diagnostics/diagnose.py](../baseline/diagnostics/diagnose.py) 同口径看 **细段覆盖 / BF@1 / farFP/farFN**，
用 [../docs/目标导向评估.md](../docs/目标导向评估.md) 的判断口径决定"哪个组合最好"。
