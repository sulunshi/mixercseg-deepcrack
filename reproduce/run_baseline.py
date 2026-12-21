#!/usr/bin/env python
"""启动 baseline 50 轮从头训练，参数与 notebook Cell 12 完全一致。

等价于 notebook 里这条命令（把 /content 路径换成本地）：
    python -u main.py --dataset_path <DeepCrack_val_view> \
        --output_dir <runs>/DeepCrack_baseline_val_seed42 \
        --epochs 50 --lr 5e-4 --BCELoss_ratio 0.87 --DiceLoss_ratio 0.13 --seed 42

训练完成后对比 runs/DeepCrack_baseline_val_seed42/history.json 与
baseline/diagnostics/masks/history.json：峰值 mIoU 应在第 33 轮 ≈ 0.8076。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_REPO = Path(r"D:/MixerCSeg/MixerCSeg")
RUN_TAG = "baseline_val_seed42"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=str(DEFAULT_REPO))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bce", type=float, default=0.87)
    ap.add_argument("--dice", type=float, default=0.13)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="若存在 checkpoint_latest.pth 则续训")
    args = ap.parse_args()

    repo = Path(args.repo_dir).resolve()
    view = repo / "datasets" / "DeepCrack_val_view"
    run_dir = repo / "runs" / f"DeepCrack_{RUN_TAG}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if not (view / "test_img").is_dir():
        sys.exit(f"验证视图不存在: {view}。请先运行 prepare_data.py")

    cmd = [
        sys.executable, "-u", str(repo / "main.py"),
        "--dataset_path", str(view),
        "--output_dir", str(run_dir),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--BCELoss_ratio", str(args.bce),
        "--DiceLoss_ratio", str(args.dice),
        "--seed", str(args.seed),
    ]
    latest = run_dir / "checkpoint_latest.pth"
    if args.resume and latest.is_file():
        cmd.extend(["--resume", str(latest)])

    print("运行命令:", " ".join(cmd))
    os.chdir(repo)
    # Windows 控制台默认 GBK，main.py 里的 emoji/中文 print 会抛 UnicodeEncodeError；
    # 用环境变量让子进程 stdout 用 UTF-8，不改动 notebook 代码。
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    subprocess.run(cmd, check=True, env=env)
    print(f"✅ 训练完成，产物在 {run_dir}")


if __name__ == "__main__":
    main()
