# 本地环境准备（Windows + RTX 3060 Laptop，已实测跑通）

实测结论：本机只有 **VS2026（MSVC 14.51）**，系统 nvcc 是 12.1/12.4（都不支持 VS2026），
所以**不能用系统 CUDA**，要改用 conda 装的 **CUDA 13 工具链 + torch cu130**（正好配 VS2026 与驱动 13.4）。

| 项 | 值 |
|---|---|
| GPU | RTX 3060 Laptop（sm_86，6GB） |
| 驱动 / CUDA | 617.14 / 13.4 |
| MSVC | VS 2026 Community（MSVC 14.51，`_MSC_VER=1951`，CUDA 13 支持） |
| 结论 | 用 conda 的 cuda-toolkit 13.4 + torch 2.9.1+cu130（无需管理员） |

## 一键建环境（已验证）

```bash
conda create -n mixercseg_repro python=3.10 -y
conda activate mixercseg_repro

# 1) torch cu130（CUDA 13.0）
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130

# 2) 依赖（numpy<2 避免旧二进制崩溃）
pip install "numpy<2" ninja gdown timm einops fvcore opencv-python scipy scikit-image matplotlib tqdm

# 3) CUDA 13 工具链（conda 装进 env，不需要管理员）
conda install -n mixercseg_repro -c conda-forge cuda-toolkit=13.4.3 -y
```

验证：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# torch 2.9.1+cu130 cuda 13.0 True
```

## 复现流程（在 mixercseg_repro 环境里）

```bash
# 1) 应用 notebook 源码补丁 + 编译 selective_scan + 自检
#    （apply_patches.py 会跑 notebook Cell4 编译，但需要 MSVC 环境 + CUDA_HOME 指向 conda 的 CUDA13）
python reproduce/apply_patches.py --repo-dir D:/MixerCSeg/MixerCSeg_repro

# 2) 应用 Windows 专属补丁（triton 占位 / crack_dataset 路径 / setup.py CUDA13 flag）
python reproduce/windows_fixes.py --repo-dir D:/MixerCSeg/MixerCSeg_repro

# 3) 编译 selective_scan（若上一步 apply_patches 已跳过或失败）
#    关键环境变量（见下）
# 4) 数据 + 验证视图
python reproduce/prepare_data.py --repo-dir D:/MixerCSeg/MixerCSeg_repro --data-src D:/MixerCSeg/MixerCSeg/downloads/datasets/DeepCrack
# 5) 验证（官方权重 → Table 1）与训练
python reproduce/verify.py --repo-dir D:/MixerCSeg/MixerCSeg_repro --ckpt .../checkpoint_DeepCrack.pth --mode eval-official
python reproduce/run_baseline.py --repo-dir D:/MixerCSeg/MixerCSeg_repro
```

## 编译 selective_scan 的环境（重要）

编译 CUDA 扩展需要 MSVC 的 `cl.exe` + `INCLUDE/LIB`，且 nvcc 要指向 conda 的 CUDA 13：

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
set CUDA_HOME=D:\anaconda\envs\mixercseg_repro\Library
set PATH=D:\anaconda\envs\mixercseg_repro\Library\bin;%PATH%
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=8.6
python -m pip install --no-build-isolation --no-deps -v <repo>\VMamba\models\kernels\selective_scan
```

**运行时**（import 前）也需要把 `D:\anaconda\envs\mixercseg_repro\Library\bin` 加进 PATH，
否则 `import selective_scan_cuda_oflex` 报 `DLL load failed`（找不到 cudart64_13.dll）。
最省事：`conda activate mixercseg_repro` 会自动带上。

## Windows 专属补丁说明（都不改变数值结果）

见 [windows_fixes.py](windows_fixes.py)。三处都只是为了在 Windows+CUDA13 上能跑/能编译，
计算路径与 notebook 逐位一致：

- `csm_triton.py`：triton 占位（Windows torch 不带 triton）→ cross_scan 走 native 回退。
- `crack_dataset.py`：`split('/')` → `os.path.normpath`（Windows 路径）。
- `selective_scan/setup.py`：CUDA 13 编译 flag（`/Zc:preprocessor`、`_USE_MATH_DEFINES`、`targets/x64` include）。
