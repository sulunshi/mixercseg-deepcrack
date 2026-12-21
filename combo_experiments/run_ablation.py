#!/usr/bin/env python
"""消融 + 多种子补充实验（独立于 run_all.py 的 8 组，不覆盖旧结果）。

跑 6 组，和已有结果拼成完整消融链：
  基线(纯) → J1 → D1 → J1+D1 → J1+D1+B → (J1+D1+B seed43/44)
  另加 J1+B、D1+B 用来画"去掉 J1/D1 会怎样"的 leave-one-out 图。

用法：
  python run_ablation.py --repo-dir D:/MixerCSeg/MixerCSeg_repro --epochs 50
  python run_ablation.py --smoke            # 冒烟
  python run_ablation.py --only J1,D1       # 只跑部分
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

# (名称, components, seed)
ABLATION = [
    ("J1",             "J1",           42),  # 去门控单独
    ("D1",             "D1",           42),  # RGB skip 单独
    ("J1_B",           "J1,B",         42),  # 去门控 + 边界
    ("D1_B",           "D1,B",         42),  # RGB + 边界
    ("J1D1_B_s43",     "J1,D1,B",      43),  # 多种子
    ("J1D1_B_s44",     "J1,D1,B",      44),  # 多种子
]

DEFAULT_REPO = r"D:/MixerCSeg/MixerCSeg_repro"
DEFAULT_RESULTS = r"D:/MixerCSeg/MixerCSeg_repro/combo_runs_ablation"
DEFAULT_ENV = r"D:/anaconda/envs/mixercseg_repro"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=DEFAULT_REPO)
    ap.add_argument("--results", default=DEFAULT_RESULTS)
    ap.add_argument("--env-python", default=str(Path(DEFAULT_ENV) / "python.exe"))
    ap.add_argument("--env-bin", default=str(Path(DEFAULT_ENV) / "Library" / "bin"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--smoke", action="store_true", help="每组只跑 1 轮冒烟")
    ap.add_argument("--skip-existing", action="store_true", help="跳过已有 checkpoint_latest.pth 的组（续跑）")
    ap.add_argument("--only", default="", help="逗号分隔，只跑指定名称")
    ap.add_argument("--no-postprocess", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo_dir).resolve()
    view = repo / "datasets" / "DeepCrack_val_view"
    results = Path(args.results).resolve()
    script = Path(__file__).resolve().parent / "train_combo.py"

    if not (view / "test_img").is_dir():
        sys.exit(f"验证视图不存在: {view}，请先运行 reproduce/prepare_data.py")

    epochs = 1 if args.smoke else args.epochs
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    env = {**os.environ,
           "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": str(repo),
           "PATH": str(args.env_bin) + os.pathsep + os.environ.get("PATH", "")}

    failed = []
    for name, comps, seed in ABLATION:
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
               "--seed", str(seed),
               "--nbins", "180"]
        print("\n" + "=" * 72)
        print(f"▶ {name}  components={comps}  seed={seed}  epochs={epochs}")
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
        postprocess_all(results, [(n, c) for n, c, _ in ABLATION], only)


if __name__ == "__main__":
    main()
