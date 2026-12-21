#!/usr/bin/env python
"""把组合实验的 checkpoint_best 在 106 张测试集上评测（与交付 doc 同口径）。

对每个实验：按 components.txt 重建模型 → 加载 checkpoint_best.pth → 测试集推理 →
输出 mIoU/ODS/OIS/F1/Precision/Recall（fast_evaluate）+ BF@1/细段覆盖/farFP/farFN（同口径诊断）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import scipy.ndimage as nd
from skimage.morphology import skeletonize

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import main as base
from train_combo import build as combo_build
from datasets import create_dataset
from eval.fast_evaluate import fast_eval_arrays
from main import get_args_parser, quantize_uint8


def f(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def edge(x):
    return x ^ nd.binary_erosion(x, np.ones((3, 3)))


def dist(x):
    return nd.distance_transform_edt(~x) if x.any() else np.full(x.shape, 999)


def diagnose(pred_list, gt_list):
    bf1, bf2 = [], []
    N0 = m0 = 0
    farfp = farfn = 0
    for p_u8, g_u8 in zip(pred_list, gt_list):
        g = g_u8 > 127
        p = p_u8 > 0
        a, b = edge(g), edge(p)
        da, db = dist(a), dist(b)
        s = skeletonize(g)
        for d in [1, 2]:
            x = (da[b] <= d).mean() if b.any() else 0
            y = (db[a] <= d).mean() if a.any() else 0
            (bf1 if d == 1 else bf2).append(f(x, y))
        w = 2 * nd.distance_transform_edt(g)
        thin = w <= 4
        q = s & thin
        N0 += q.sum()
        m0 += (q & ~p).sum()
        farfp += (p & ~g & (da > 2)).sum()
        farfn += (g & ~p & (da > 2)).sum()
    return dict(bf1=np.mean(bf1) * 100, bf2=np.mean(bf2) * 100,
                thin=(N0 - m0) / N0 * 100 if N0 else 0.0,
                farfp=int(farfp), farfn=int(farfn))


def eval_one(args, ckpt_path, components):
    args.components = components
    device = torch.device(args.device)
    model, _ = combo_build(args)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd, strict=True)
    model.eval()

    args.phase = "test"
    args.batch_size = 1
    args.serial_batches = True
    test_dl = create_dataset(args)

    pred_list, gt_list = [], []
    with torch.no_grad():
        for data in test_dl:
            x = data["image"].to(device)
            target = data["label"].to(device=device, dtype=torch.int64)
            out = model(x)
            t_np = target[0, 0].cpu().numpy().astype(np.float32)
            o_np = out[0, 0].cpu().numpy().astype(np.float32)
            t_max = float(np.max(t_np))
            o_max = float(np.max(o_np))
            t_scaled = 255.0 * (t_np / t_max) if t_max > 0 else np.zeros_like(t_np)
            o_scaled = 255.0 * (o_np / o_max) if o_max > 0 else np.zeros_like(o_np)
            gt_u8 = np.where(quantize_uint8(t_scaled) > 127, 255, 0).astype(np.uint8)
            pred_u8 = quantize_uint8(o_scaled)
            gt_list.append(gt_u8)
            pred_list.append(pred_u8)

    m = fast_eval_arrays(pred_list, gt_list)
    d = diagnose(pred_list, gt_list)
    m.update(d)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default=r"D:/MixerCSeg/MixerCSeg_repro")
    ap.add_argument("--results", default=r"D:/MixerCSeg/MixerCSeg_repro/combo_runs")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    repo = Path(args.repo_dir).resolve()
    results = Path(args.results).resolve()
    sys.path.insert(0, str(repo))

    parser = argparse.ArgumentParser(parents=[get_args_parser()])
    parser.add_argument("--components", default="")
    base_args = parser.parse_args(["--dataset_path", str(repo / "datasets" / "DeepCrack"), "--nbins", "180"])

    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    print(f'{"实验":<16} {"mIoU":>7} {"ODS":>7} {"OIS":>7} {"F1":>7} {"Prec":>7} {"Rec":>7} {"BF@1":>7} {"细段覆盖":>8} {"farFP":>7} {"farFN":>7}')
    print("-" * 100)
    rows = []
    for exp_dir in sorted(results.iterdir()):
        if not exp_dir.is_dir():
            continue
        name = exp_dir.name
        if only is not None and name not in only:
            continue
        ckpt = exp_dir / "artifacts" / "checkpoint_best.pth"
        comp_file = exp_dir / "artifacts" / "components.txt"
        if not ckpt.is_file():
            print(f"{name:<16} 缺 checkpoint_best.pth")
            continue
        comps = comp_file.read_text(encoding="utf-8").strip() if comp_file.is_file() else name
        r = eval_one(base_args, ckpt, comps)
        rows.append((name, comps, r))
        print(f'{name:<16} {r["mIoU"]*100:>7.2f} {r["ODS"]*100:>7.2f} {r["OIS"]*100:>7.2f} {r["F1"]*100:>7.2f} '
              f'{r["Precision"]*100:>7.2f} {r["Recall"]*100:>7.2f} {r["bf1"]:>7.2f} {r["thin"]:>8.2f} {r["farfp"]:>7d} {r["farfn"]:>7d}')

    out = results / "test_metrics.json"
    out.write_text(json.dumps({n: {"components": c, **r} for n, c, r in rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()
