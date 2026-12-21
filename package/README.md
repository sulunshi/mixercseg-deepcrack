# MixerCSeg 组合实验 · 一键训练包

对 **J1（LocalModule 去门控）+ D1（RGB 跳跃连接）** 恒在的组合，再对 **B（边界监督）/ G1（边缘辅助）/ L3（方向加权条带核）** 做全因子消融，共 8 组实验，找出最佳组合。

## 前置条件（机器上装一次即可）

1. **Anaconda / Miniconda**（`conda` 在 PATH 里）
2. **NVIDIA 显卡 + 驱动**（CUDA 13.x 驱动；本包会用 conda 装 CUDA 13 工具链 + torch cu130，无需管理员）
3. **Visual Studio**（勾选「使用 C++ 的桌面开发」；用于编译 `selective_scan` 算子）
4. **git**、网络

> 显卡要求：任意支持 sm_75 以上的 NVIDIA 卡（T4/L4/A100/RTX30xx 等）。模型只有 2.54M 参数，训练显存 ~1.2GB，6GB 卡足够。

## 一条命令启动

解压后，在本目录打开命令行（cmd），运行：

```bat
:: 全流程：clone → 建环境 → 打补丁 → 编译 → 下数据 → 训练 8 组（各 50 轮）
python setup_and_run.py --epochs 50

:: 或跑消融 + 多种子 6 组（J1 / D1 / J1+B / D1+B / J1D1+B seed43/44）
python setup_and_run.py --epochs 50 --ablation

:: 或先冒烟测试（每组 1 轮，约 45 分钟，验证环境+脚本都通）
python setup_and_run.py --smoke
```

脚本每一步都幂等，中断后重跑会自动续（已完成的步骤跳过）。

> 若你的 Visual Studio 装在别处（默认是 VS 2026 的 `C:\Program Files\Microsoft Visual Studio\18\Community`），改 `setup_and_run.py` 里 `step_compile` 的 `vcvars64.bat` 路径即可。

## 环境已就绪时：直接跑训练（不重新 clone）

如果已经装好了 `mixercseg_repro` 环境、clone 并打好补丁的 MixerCSeg 仓库（如 `D:/MixerCSeg/MixerCSeg_repro`）、数据也已准备好，就不用再走 `setup_and_run.py` 那套重新 clone，直接用训练驱动脚本更快：

```bat
conda activate mixercseg_repro

:: 跑 8 组组合实验（结果写到 <repo>/combo_runs/）
python combo_experiments/run_all.py --repo-dir D:/MixerCSeg/MixerCSeg_repro --epochs 50

:: 跑 6 组消融 + 多种子（结果写到 <repo>/combo_runs_ablation/）
python combo_experiments/run_ablation.py --repo-dir D:/MixerCSeg/MixerCSeg_repro --epochs 50

:: 断点续跑 / 只跑指定组
python combo_experiments/run_ablation.py --repo-dir D:/MixerCSeg/MixerCSeg_repro --epochs 50 --skip-existing --only J1,D1
```

区别：`setup_and_run.py` 会重新 clone 一份 MixerCSeg 到 `package/MixerCSeg` 再从头搭环境；`run_all.py` / `run_ablation.py` 直接用你 `--repo-dir` 指定的已有仓库，只跑训练。

## 它会做什么

| 步骤 | 内容 | 对应脚本 |
|---|---|---|
| clone | 拉取 MixerCSeg 官方仓库 @ `7ad3fd6` | — |
| env | 建 `mixercseg_repro` conda 环境（torch 2.9.1+cu130 + CUDA 13.4 工具链） | [reproduce/setup_env.md](reproduce/setup_env.md) |
| patch | 原样应用 notebook 源码补丁 + Windows 补丁 | [reproduce/apply_patches.py](reproduce/apply_patches.py)、[windows_fixes.py](reproduce/windows_fixes.py) |
| compile | 编译 `selective_scan_cuda_oflex`（Mamba 加速算子） | — |
| data | 下载 DeepCrack（67MB）+ 构造 53 张验证视图 | [reproduce/prepare_data.py](reproduce/prepare_data.py) |
| verify | 校验 5 个组件修改正确性 | [combo_experiments/verify_components.py](combo_experiments/verify_components.py) |
| train | 顺序训练 8 组组合实验 | [combo_experiments/run_all.py](combo_experiments/run_all.py) |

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

## 产物

训练结果在 `MixerCSeg/combo_runs/<实验名>/`，结构对齐 `docs/Exp-*/`：

```
<实验名>/
├─ README.md / validation.csv / curve.svg / SHA256SUMS
└─ artifacts/
   ├─ checkpoint_best.pth / checkpoint_latest.pth / history.json
   ├─ logs/{train.log, eval.log}
   ├─ best_predictions/（53 对预测+标签）
   ├─ train_combo.py / components.txt
```

`combo_runs/all_curves.svg` 是 8 组验证 mIoU 对比图。

## 判定最佳组合

训练完后：看 `all_curves.svg` 对比验证 mIoU；再对每组 `best_predictions` 跑诊断（BF@1、细段覆盖率、farFP/farFN），按项目目标（细裂缝 + 2px 边界）判断哪组最好。诊断脚本口径见包内 `reproduce/` 或上游 `baseline/diagnostics/diagnose.py`。

## 常见问题

- **编译报 `找不到 cl.exe`**：没装 VS 的 C++ 组件，或 `vcvars64.bat` 路径不对。
- **`import selective_scan` 报 DLL load failed**：运行时要把 conda 环境的 `Library/bin` 加进 PATH（`conda run` 已自动处理）。
- **训练打印中文乱码/崩**：脚本已用 `PYTHONIOENCODING=utf-8` 处理。
- **断点续训**：`run_all.py --epochs 50 --skip-existing` 会跳过已有 `checkpoint_latest.pth` 的实验。
