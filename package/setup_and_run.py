#!/usr/bin/env python
"""MixerCSeg 组合实验 · 一键环境搭建 + 训练。

前置条件（只需装一次的系统软件）：
  - Anaconda / Miniconda（conda 在 PATH）
  - NVIDIA 显卡 + 驱动（CUDA 13.x 驱动）
  - Visual Studio（含「使用 C++ 的桌面开发」），用于编译 selective_scan
  - git、网络

用法（解压后，在本目录打开命令行）：
  python setup_and_run.py --epochs 50          # 全流程：clone→环境→补丁→编译→数据→训练
  python setup_and_run.py --smoke              # 只做环境+每组 1 轮冒烟
  python setup_and_run.py --steps train        # 只跑训练（环境已就绪时）

每一步幂等，中断后重跑会自动续（已完成的步骤跳过）。
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# reproduce/ 与 combo_experiments/ 在 zip 里和 setup_and_run.py 同级；在仓库里是上一级
REPRO = HERE / "reproduce" if (HERE / "reproduce").is_dir() else HERE.parent / "reproduce"
COMBO = HERE / "combo_experiments" if (HERE / "combo_experiments").is_dir() else HERE.parent / "combo_experiments"
REPO_URL = "https://github.com/spiderforest/MixerCSeg.git"
REPO_COMMIT = "7ad3fd6fd0e9bc60d1eb9c3b50292d876485dd1d"
MIXERSEG_DIR = HERE / "MixerCSeg"
ENV_NAME = "mixercseg_repro"
DS_GDRIVE_ID = "17FpAsFoS10rIoEpaw2RuuRRDQEvEVplX"  # DeepCrack.zip


def run(cmd, **kw):
    print("  $", " ".join(str(c) for c in cmd) if isinstance(cmd, list) else cmd)
    return subprocess.run(cmd, check=True, **kw)


def conda_py():
    # 通过 conda run 调用目标环境的 python
    return ["conda", "run", "-n", ENV_NAME, "python"]


def step_clone():
    if (MIXERSEG_DIR / "main.py").is_file():
        print("[1/7] MixerCSeg 已存在，跳过 clone")
        return
    print("[1/7] 克隆 MixerCSeg @", REPO_COMMIT)
    run(["git", "clone", REPO_URL, str(MIXERSEG_DIR)])
    run(["git", "-C", str(MIXERSEG_DIR), "checkout", REPO_COMMIT])


def step_env():
    if shutil.which("conda") is None:
        sys.exit("未找到 conda，请先安装 Anaconda/Miniconda 并加入 PATH")
    # 幂等：环境已存在则跳过（配合断点续跑）
    r = subprocess.run(["conda", "env", "list"], capture_output=True, text=True)
    env_exists = any(ln.split()[0] == ENV_NAME for ln in r.stdout.splitlines() if ln.strip() and not ln.startswith("#"))
    if env_exists:
        print(f"[2/7] conda 环境 {ENV_NAME} 已存在，跳过创建")
        return
    print("[2/7] 建 conda 环境 + 装依赖（torch cu130 + CUDA13 工具链，约 5GB，需几分钟）")
    run(["conda", "create", "-n", ENV_NAME, "python=3.10", "-y"])
    run(["conda", "install", "-n", ENV_NAME, "-c", "conda-forge", "cuda-toolkit=13.4.3", "-y"])
    pip = ["conda", "run", "-n", ENV_NAME, "python", "-m", "pip", "install"]
    run(pip + ["torch==2.9.1", "torchvision==0.24.1", "--index-url", "https://download.pytorch.org/whl/cu130"])
    run(pip + ["numpy<2", "ninja", "gdown", "timm", "einops", "fvcore", "opencv-python",
               "scipy", "scikit-image", "matplotlib", "tqdm"])


def step_patch():
    print("[3/7] 应用 notebook 源码补丁 + Windows 补丁")
    run(conda_py() + [str(REPRO / "apply_patches.py"),
                      "--repo-dir", str(MIXERSEG_DIR), "--no-compile", "--no-self-check"])
    run(conda_py() + [str(REPRO / "windows_fixes.py"),
                      "--repo-dir", str(MIXERSEG_DIR)])


def step_compile():
    print("[4/7] 编译 selective_scan（CUDA13，约 1~2 分钟）")
    # 定位 conda 环境里的 python.exe 与 Library（CUDA13 工具链所在）
    r = subprocess.run(["conda", "run", "-n", ENV_NAME, "python", "-c",
                        "import sys,pathlib; print('PYEXE='+sys.executable); print('LIB='+str(pathlib.Path(sys.prefix)/'Library'))"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("无法定位 conda 环境的 python/Library：\n" + r.stderr)
    py_exe = env_lib = None
    for ln in r.stdout.splitlines():
        if ln.startswith("PYEXE="):
            py_exe = ln[6:].strip().strip('"')
        elif ln.startswith("LIB="):
            env_lib = ln[4:].strip().strip('"')
    if not py_exe or not env_lib:
        sys.exit("解析 conda 环境路径失败，输出：\n" + r.stdout)
    # 在 cmd 里加载 MSVC 环境后编译（vsdevcmd 路径若不同请改这一处）
    bat = MIXERSEG_DIR / "_compile_scan.bat"
    bat.write_text('@echo off\r\n'
                   f'call "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"\r\n'
                   f'set CUDA_HOME={env_lib}\r\n'
                   f'set PATH={env_lib}\\bin;%PATH%\r\n'
                   f'set DISTUTILS_USE_SDK=1\r\n'
                   f'set TORCH_CUDA_ARCH_LIST=8.6\r\n'
                   f'set MAX_JOBS=4\r\n'
                   f'"{py_exe}" -m pip install --no-build-isolation --no-deps -v "{MIXERSEG_DIR}\\VMamba\\models\\kernels\\selective_scan"\r\n',
                   encoding="utf-8")
    run(["cmd", "/c", str(bat)])


def step_data():
    print("[5/7] 下载/摆放 DeepCrack 数据集 + 构造验证视图")
    ds_dir = MIXERSEG_DIR / "downloads" / "datasets" / "DeepCrack"
    if not (ds_dir / "train_img").is_dir():
        zip_path = MIXERSEG_DIR / "downloads" / "DeepCrack.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        bundled = HERE / "DeepCrack.zip"
        if bundled.is_file():
            print("  使用包内自带的 DeepCrack.zip（离线，不联网）...")
            shutil.copy(bundled, zip_path)
        else:
            print("  下载 DeepCrack.zip（约 67MB）...")
            run(conda_py() + ["-m", "gdown", DS_GDRIVE_ID, "-O", str(zip_path)])
        ds_dir.mkdir(parents=True, exist_ok=True)
        import zipfile
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(ds_dir)
        # 若压缩包内有同名嵌套子目录则自动展平（对齐 notebook Cell 8）
        nested = ds_dir / "DeepCrack"
        if nested.is_dir() and (nested / "train_img").is_dir():
            for item in nested.iterdir():
                item.rename(ds_dir / item.name)
            nested.rmdir()
    run(conda_py() + [str(REPRO / "prepare_data.py"),
                      "--repo-dir", str(MIXERSEG_DIR), "--data-src", str(ds_dir)])


def step_train(epochs, smoke, only, ablation):
    script = "run_ablation.py" if ablation else "run_all.py"
    results = MIXERSEG_DIR / ("combo_runs_ablation" if ablation else "combo_runs")
    print(f"[6/7] 训练 {('冒烟' if smoke else str(epochs)+' 轮')}（{'消融/多种子' if ablation else '8组组合'}）")
    cmd = conda_py() + [str(COMBO / script),
                        "--repo-dir", str(MIXERSEG_DIR),
                        "--results", str(results),
                        "--epochs", str(epochs)]
    if smoke:
        cmd += ["--smoke"]
    if only:
        cmd += ["--only", only]
    run(cmd)


def step_verify():
    print("[7/7] 校验 5 个组件修改正确性")
    run(conda_py() + [str(COMBO / "verify_components.py")])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--ablation", action="store_true", help="跑消融+多种子 6 组（run_ablation.py），否则跑 8 组组合（run_all.py）")
    ap.add_argument("--steps", default="all", help="all / 或逗号分隔: clone,env,patch,compile,data,train,verify")
    args = ap.parse_args()

    steps = set(args.steps.split(",")) if args.steps != "all" else \
        {"clone", "env", "patch", "compile", "data", "verify", "train"}

    os.environ["PYTHONIOENCODING"] = "utf-8"
    # verify/train 里的 train_combo.py、verify_components.py 要 `import main`，
    # 需要把 MixerCSeg 仓库目录加进 PYTHONPATH（子进程继承）
    os.environ["PYTHONPATH"] = str(MIXERSEG_DIR)
    if "clone" in steps: step_clone()
    if "env" in steps: step_env()
    if "patch" in steps: step_patch()
    if "compile" in steps: step_compile()
    if "data" in steps: step_data()
    if "verify" in steps: step_verify()
    if "train" in steps: step_train(args.epochs, args.smoke, args.only, args.ablation)
    results_dir = MIXERSEG_DIR / ("combo_runs_ablation" if args.ablation else "combo_runs")
    print("\n✅ 全部完成。结果在", results_dir)


if __name__ == "__main__":
    main()
