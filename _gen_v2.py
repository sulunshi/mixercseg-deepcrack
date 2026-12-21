# -*- coding: utf-8 -*-
"""生成高质量配图：四联对比、训练曲线、诊断图、方法图。"""
import sys, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path("D:/MixerCSeg/MixerCSeg_repro")
ROOT = Path("d:/MixerCSeg/MixerCSeg/mixercseg-deepcrack/mixercseg-deepcrack")
OUT = ROOT / "_figs_tmp"
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "combo_experiments"))

import torch
import cv2
import scipy.ndimage as nd
from skimage.morphology import skeletonize
import main as base
from train_combo import build

DS = REPO / "datasets" / "DeepCrack"

def load_model(components, ckpt):
    import argparse
    parser = argparse.ArgumentParser(parents=[base.get_args_parser()])
    parser.add_argument("--components", default="")
    args = parser.parse_args(["--dataset_path", str(REPO/"datasets"/"DeepCrack_val_view"), "--nbins", "180"])
    args.components = components
    model, _ = build(args)
    ck = torch.load(ckpt, map_location="cuda", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd, strict=True)
    model.eval().cuda()
    return model

def infer(model, img):
    from torchvision import transforms
    import PIL.Image as Image
    x = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])(
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    with torch.no_grad():
        out = model(x.unsqueeze(0).cuda())[0,0].cpu().numpy()
    return out  # logits (512,512)

def fine_crack_metrics(g, p):
    s = skeletonize(g)
    w = 2*nd.distance_transform_edt(g)
    thin = w <= 4
    q = s & thin
    return q.sum(), (q & ~p).sum()  # total thin skeleton, missed thin skeleton

def main():
    # 加载模型
    j1d1b = load_model("J1,D1,B", ROOT/"docs/combo_runs/J1D1_B/artifacts/checkpoint_best.pth")
    base_model = load_model("", REPO/"runs/DeepCrack_baseline_val_seed42/checkpoint_best.pth")

    # 在测试集上推理，找细裂缝改善最多的图
    imgs = sorted((DS/"test_img").glob("*.jpg"))
    rows = []
    for ip in imgs:
        name = ip.stem
        g = cv2.imread(str(DS/"test_lab"/f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (512,512), interpolation=cv2.INTER_CUBIC)
        gb = (g > 127)
        rgb = cv2.imread(str(ip))
        rgb = cv2.resize(rgb, (512,512), interpolation=cv2.INTER_CUBIC)
        ob = infer(j1d1b, rgb); ob_b = (ob > 0)
        obase = infer(base_model, rgb); ob_b_base = (obase > 0)
        total, miss = fine_crack_metrics(gb, ob_b)
        total, miss_base = fine_crack_metrics(gb, ob_b_base)
        rows.append((name, rgb, gb, ob, obase, total, miss_base-miss))  # 改善的细段像素数
    # 按"细裂缝骨架点数"选最多的 6 张（这些是细裂缝代表图）
    rows.sort(key=lambda r: -r[5])
    sel = rows[:6]

    # 四联对比图（每张一行：输入/GT/J1D1_B预测/叠加）
    n = len(sel)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4*n), dpi=150)
    if n == 1: axes = axes[None,:]
    for i, (name, rgb, gb, ob, obase, total, imp) in enumerate(sel):
        p = ob > 0
        overlay = (rgb * 0.45).astype(np.uint8)
        overlay[gb & p] = [0, 230, 118]      # TP 绿
        overlay[(~gb) & p] = [255, 82, 82]   # FP 红
        overlay[gb & (~p)] = [68, 138, 255]  # FN 蓝
        axes[i,0].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)); axes[i,0].set_title(f"输入 {name}")
        axes[i,1].imshow(gb, cmap="gray"); axes[i,1].set_title("标注")
        axes[i,2].imshow(p, cmap="gray"); axes[i,2].set_title("J1D1_B 预测")
        axes[i,3].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)); axes[i,3].set_title("叠加（绿TP/红FP/蓝FN）")
        for j in range(4): axes[i,j].axis("off")
    fig.suptitle("J1D1_B 细裂缝分割四联对比（测试集，细裂缝骨架点最多的 6 张）", fontsize=15, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(OUT/"四联对比_细裂缝.png", bbox_inches="tight")
    plt.close(fig)
    print("四联对比已生成")

    # 训练曲线
    hist = {
        "基线": json.load(open(REPO/"runs/DeepCrack_baseline_val_seed42/history.json", encoding="utf-8")),
        "J1": json.load(open(ROOT/"docs/combo_runs_ablation/J1/artifacts/history.json", encoding="utf-8")),
        "D1": json.load(open(ROOT/"docs/combo_runs_ablation/D1/artifacts/history.json", encoding="utf-8")),
        "J1D1": json.load(open(ROOT/"docs/combo_runs/J1D1/artifacts/history.json", encoding="utf-8")),
        "J1D1_B": json.load(open(ROOT/"docs/combo_runs/J1D1_B/artifacts/history.json", encoding="utf-8")),
    }
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for k, h in hist.items():
        xs = [r["epoch"]+1 for r in h]; ys = [r["mIoU"]*100 for r in h]
        ax.plot(xs, ys, lw=2, label=k)
    ax.set_xlabel("Epoch"); ax.set_ylabel("验证 mIoU (%)")
    ax.set_title("结构改进消融链：验证 mIoU 曲线", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"训练曲线.png"); plt.close(fig)
    print("训练曲线已生成")

    # 细段覆盖诊断图（宽度分组）
    def width_coverage(rows2):
        s_all = {"thin":[0,0], "med":[0,0], "wide":[0,0]}
        for g, p in rows2:
            s = skeletonize(g); w = 2*nd.distance_transform_edt(g)
            for key, reg in [("thin", w<=4), ("med", (w>4)&(w<=8)), ("wide", w>8)]:
                q = s & reg
                s_all[key][0] += q.sum(); s_all[key][1] += (q & ~p).sum()
        return {k: (v[0]-v[1])/v[0]*100 for k,v in s_all.items()}
    base_rows, j1d1b_rows = [], []
    for name, rgb, gb, ob, obase, total, imp in rows:
        base_rows.append((gb, obase>0)); j1d1b_rows.append((gb, ob>0))
    base_cov = width_coverage(base_rows); j1d1b_cov = width_coverage(j1d1b_rows)
    labels = ["细段 ≤4px", "中段 4-8px", "宽段 >8px"]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    x = np.arange(3)
    ax.bar(x-0.2, [base_cov[k] for k in ("thin","med","wide")], 0.4, label="基线", color="#90A4AE")
    ax.bar(x+0.2, [j1d1b_cov[k] for k in ("thin","med","wide")], 0.4, label="J1D1_B", color="#E53935")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("骨架覆盖率 (%)"); ax.set_title("宽度分组骨架覆盖率（测试集）", fontsize=13, fontweight="bold")
    for i,k in enumerate(("thin","med","wide")):
        ax.text(i-0.2, base_cov[k]+0.5, f"{base_cov[k]:.1f}", ha="center", fontsize=9)
        ax.text(i+0.2, j1d1b_cov[k]+0.5, f"{j1d1b_cov[k]:.1f}", ha="center", fontsize=9)
    ax.set_ylim(0, 105); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"宽度分组.png"); plt.close(fig)
    print("宽度分组已生成")

    # 方法图（J1 去门控、D1 RGB skip）
    for title, lines, path in [
        ("J1：LocalModule 去门控", ["原: x → maxpool → conv1 → sigmoid → (g×x) → conv2", "改: x → in_norm → (x + conv2(maxpool(x)))", "去掉 sigmoid 乘法门控，残差相加保弱信号"], "方法_去门控.png"),
        ("D1：RGB 跳跃连接", ["解码器: cat(x1..x4) → block → [+ rgb_proj(rgb)] → 分割头", "rgb_proj: Conv2d(3,8,3)→GroupNorm→SiLU→Conv2d(8,8,3)", "把原图 RGB 细节补回解码器（+~0.0006M 参数）"], "方法_RGB跳跃连接.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150); ax.axis("off")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        for i, ln in enumerate(lines):
            color = "#E53935" if "改" in ln or "去掉" in ln or "把原图" in ln else "#333"
            ax.text(0.5, 0.75-0.28*i, ln, ha="center", fontsize=11, color=color,
                    bbox=dict(boxstyle="round,pad=0.4", fc="#F5F5F5" if i else "#FFEBEE", ec="#DDD"))
        fig.tight_layout(); fig.savefig(OUT/path); plt.close(fig)
    print("方法图已生成")

    print("\n全部配图输出到", OUT)

if __name__ == "__main__":
    main()
