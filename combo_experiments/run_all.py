#!/usr/bin/env python
"""批量训练 8 组组合实验（J1+D1 恒在，对 B/G1/L3 做全因子消融）。

一条指令跑完所有实验：
    python run_all.py --epochs 50
    python run_all.py --smoke            # 每个实验只跑 1 轮做冒烟测试
    python run_all.py --only J1D1,J1D1_B --epochs 50   # 只跑指定实验

产物目录结构与 docs/Exp-*/ 一致：
    <results>/<name>/{README.md, validation.csv, curve.svg, SHA256SUMS, artifacts/{...}}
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

# name -> components（J1、D1 恒在，其余 B/G1/L3 做消融）
EXPERIMENTS = [
    ("J1D1_B_G1_L3", "J1,D1,B,G1,L3"),  # 全加
    ("J1D1_B_L3",    "J1,D1,B,L3"),     # 去 G1
    ("J1D1_B_G1",    "J1,D1,B,G1"),     # 去 L3
    ("J1D1_G1_L3",   "J1,D1,G1,L3"),    # 去 B
    ("J1D1_B",       "J1,D1,B"),        # 只加 B
    ("J1D1_L3",      "J1,D1,L3"),       # 只加 L3
    ("J1D1_G1",      "J1,D1,G1"),       # 只加 G1
    ("J1D1",         "J1,D1"),          # 基准（都不加）
]

DEFAULT_REPO = r"D:/MixerCSeg/MixerCSeg_repro"
DEFAULT_RESULTS = r"D:/MixerCSeg/MixerCSeg_repro/combo_runs"
DEFAULT_ENV = r"D:/anaconda/envs/mixercseg_repro"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=DEFAULT_REPO)
    ap.add_argument("--results", default=DEFAULT_RESULTS)
    ap.add_argument("--env-python", default=str(Path(DEFAULT_ENV) / "python.exe"))
    ap.add_argument("--env-bin", default=str(Path(DEFAULT_ENV) / "Library" / "bin"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="每个实验只跑 1 轮冒烟")
    ap.add_argument("--skip-existing", action="store_true", help="跳过已有 checkpoint_latest.pth 的实验（续跑）")
    ap.add_argument("--only", default="", help="逗号分隔，只跑指定实验名")
    ap.add_argument("--no-postprocess", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo_dir).resolve()
    view = repo / "datasets" / "DeepCrack_val_view"
    results = Path(args.results).resolve()
    script = Path(__file__).resolve().parent / "train_combo.py"

    if not (view / "test_img").is_dir():
        sys.exit(f"验证视图不存在: {view}，请先运行 reproduce/prepare_data.py")
    if not script.is_file():
        sys.exit(f"找不到训练脚本: {script}")

    epochs = 1 if args.smoke else args.epochs
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    env = {**os.environ,
           "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": str(repo),
           "PATH": str(args.env_bin) + os.pathsep + os.environ.get("PATH", "")}

    failed = []
    for name, comps in EXPERIMENTS:
        if only is not None and name not in only:
            continue
        out_dir = results / name / "artifacts"
        if args.skip_existing and (out_dir / "checkpoint_latest.pth").is_file():
            print(f"[skip] {name} 已有 checkpoint_latest.pth")
            continue

        cmd = [args.env_python, "-u", str(script),
               "--dataset_path", str(view),
               "--output_dir", str(out_dir),
               "--components", comps,
               "--epochs", str(epochs),
               "--seed", str(args.seed),
               "--nbins", "180"]
        print("\n" + "=" * 72)
        print(f"▶ {name}  components={comps}  epochs={epochs}")
        print("=" * 72)
        r = subprocess.run(cmd, cwd=str(repo), env=env)
        if r.returncode != 0:
            print(f"[FAIL] {name} 退出码 {r.returncode}")
            failed.append(name)

    print("\n" + "=" * 72)
    print(f"训练阶段完成。失败: {failed if failed else '无'}")
    print("=" * 72)

    if not args.no_postprocess and not args.smoke and not failed:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from postprocess import postprocess_all
        postprocess_all(results, EXPERIMENTS, only)


if __name__ == "__main__":
    main()
