#!/usr/bin/env python
"""验证本地复现与 notebook 的一致性（两条独立证据）。

证据 1（架构级等价）：用官方预训练权重跑 test.py，对标论文 Table 1。
    若 patched 代码与 notebook 有任何出入（nbins、损失、前向），官方权重要么加载报错、
    要么指标对不上 Table 1。DeepCrack 目标 mIoU≈0.9151 / ODS≈0.9094 / OIS≈0.9197 / F1≈0.9205。

证据 2（前向 logits 可复现）：把验证集第 1 张图（排序固定）的模型 logits dump 成 .npy，
    同时打印统计量与 sha256。同环境重跑应逐位一致；跨 GPU 架构允许极小浮点差异。

用法：
    python reproduce/verify.py --repo-dir D:/MixerCSeg/MixerCSeg --ckpt <官方或自训 .pth> --mode eval-official
    python reproduce/verify.py --repo-dir D:/MixerCSeg/MixerCSeg --ckpt <自训 checkpoint_best.pth> --mode dump-logits
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_REPO = Path(r"D:/MixerCSeg/MixerCSeg")
PAPER_TABLE1 = {"mIoU": 0.9151, "ODS": 0.9094, "OIS": 0.9197, "F1": 0.9205}


def run_test_eval(repo: Path, ckpt: Path, dataset_path: Path, out_json: Path):
    subprocess.run(
        [
            sys.executable, str(repo / "test.py"),
            "--dataset_path", str(dataset_path),
            "--ckpt", str(ckpt),
            "--save_dir", str(Path(out_json).parent / "test_pngs"),
            "--metrics_json", str(out_json),
        ],
        check=True, cwd=str(repo),
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def dump_first_logits(repo: Path, ckpt: Path, out_npy: Path, view_dir: Path):
    import torch
    from datasets import create_dataset
    from models import build_MixerCSeg as build_model
    from main import get_args_parser

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = get_args_parser()
    args = parser.parse_args(["--dataset_path", str(view_dir), "--nbins", "180"])
    model, _ = build_model(args)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    args.phase = "test"
    args.batch_size = 1
    args.serial_batches = True
    dl = create_dataset(args)
    first = next(iter(dl))
    x = first["image"].to(device)
    img_path = first["A_paths"][0]

    with torch.no_grad():
        logits = model(x)[0, 0].cpu().numpy().astype(np.float32)

    np.save(out_npy, logits)
    b = logits.tobytes()
    print(f"参考图像: {img_path}")
    print(f"logits 形状: {logits.shape}  dtype: float32")
    print(f"logits 统计: min={logits.min():.6f} max={logits.max():.6f} "
          f"mean={logits.mean():.6f} std={logits.std():.6f}")
    print(f"logits sha256: {hashlib.sha256(b).hexdigest()}")
    print(f"已保存: {out_npy}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=str(DEFAULT_REPO))
    ap.add_argument("--ckpt", required=True, help="官方或自训 .pth 权重")
    ap.add_argument("--mode", choices=["eval-official", "dump-logits"], required=True)
    args = ap.parse_args()

    repo = Path(args.repo_dir).resolve()
    ckpt = Path(args.ckpt).resolve()
    sys.path.insert(0, str(repo))

    if args.mode == "eval-official":
        out_json = repo / "runs" / "official_DeepCrack_metrics.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        res = run_test_eval(repo, ckpt, repo / "datasets" / "DeepCrack", out_json)
        print("\n官方权重 vs 论文 Table 1:")
        for k in ["mIoU", "ODS", "OIS", "F1"]:
            diff = res[k] - PAPER_TABLE1[k]
            print(f"  {k:<6} 复现={res[k]:.4f}  论文={PAPER_TABLE1[k]:.4f}  diff={diff:+.4f}")
        print("（diff 应在 ±0.005 内，说明前向与 notebook 等价）")
    else:
        out_npy = repo / "runs" / "reference_logits.npy"
        out_npy.parent.mkdir(parents=True, exist_ok=True)
        dump_first_logits(repo, ckpt, out_npy, repo / "datasets" / "DeepCrack_val_view")


if __name__ == "__main__":
    main()
