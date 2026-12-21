#!/usr/bin/env python
"""把 DeepCrack 数据集摆到 MixerCSeg 期望的位置，并构造「验证视图」。

Notebook 里用 Google Drive 直链下载数据集到 <repo>/datasets/DeepCrack，然后为验证阶段
构造一个 view 目录，把 val_img/val_lab 伪装成 test_img/test_lab（因为 main.py 的验证循环
读取 phase='test' 的目录）。Colab 用 POSIX symlink，Windows 上 symlink 需要管理员/开发者模式，
这里退化为「目录联接(mklink /J) -> 失败再复制」，内容等价、顺序一致。

预期本地数据源（已存在）：
    <repo>/downloads/datasets/DeepCrack/{train_img,train_lab,val_img,val_lab,test_img,test_lab}
运行后：
    <repo>/datasets/DeepCrack/              # 训练用，含 train/test/val
    <repo>/datasets/DeepCrack_val_view/     # 验证视图：test_* -> val_*（53 张）
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_REPO = Path(r"D:/MixerCSeg/MixerCSeg")
SPLITS = ["train_img", "train_lab", "val_img", "val_lab", "test_img", "test_lab"]


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    # 1) 先试 symlink（POSIX / Windows 开发者模式）
    try:
        os.symlink(src, dst, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    # 2) 再试 Windows 目录联接 mklink /J（不需要管理员）
    try:
        r = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dst), str(src)],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and dst.exists():
            return
    except Exception:
        pass
    # 3) 兜底：直接复制
    shutil.copytree(src, dst)


def find_data_root(repo: Path) -> Path:
    for cand in [
        repo / "downloads" / "datasets" / "DeepCrack",
        repo / "datasets" / "DeepCrack",
    ]:
        if (cand / "train_img").is_dir() and (cand / "val_img").is_dir():
            return cand
    sys.exit(
        "未找到 DeepCrack 数据集。请先运行下载步骤，或确认 "
        f"{repo / 'downloads' / 'datasets' / 'DeepCrack'} 存在。"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=str(DEFAULT_REPO))
    ap.add_argument("--data-src", default="",
                    help="DeepCrack 数据源目录（含 train_img/val_img 等），默认自动探测")
    args = ap.parse_args()
    repo = Path(args.repo_dir).resolve()

    if args.data_src:
        src_root = Path(args.data_src).resolve()
        assert (src_root / "train_img").is_dir() and (src_root / "val_img").is_dir(), src_root
    else:
        src_root = find_data_root(repo)
    ds_dir = repo / "datasets" / "DeepCrack"
    view_dir = repo / "datasets" / "DeepCrack_val_view"

    print(f"数据源: {src_root}")
    print(f"数据集目录: {ds_dir}")

    ds_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        link_or_copy(src_root / split, ds_dir / split)

    # 验证视图：train 用真实 train，test 用 val（53 张）
    view_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "train_img": ds_dir / "train_img",
        "train_lab": ds_dir / "train_lab",
        "test_img": ds_dir / "val_img",
        "test_lab": ds_dir / "val_lab",
    }
    for name, target in mapping.items():
        link_or_copy(target, view_dir / name)

    # 校验数量
    counts = {
        split: len(list((view_dir / split).iterdir()))
        for split in ["train_img", "train_lab", "test_img", "test_lab"]
    }
    print("验证视图内容:", counts)
    assert counts["train_img"] == 368 and counts["test_img"] == 53, counts
    print("✅ 数据准备完成。训练/验证用 --dataset_path", view_dir)


if __name__ == "__main__":
    main()
