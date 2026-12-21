#!/usr/bin/env python
"""训练后处理：把每个实验的 artifacts/ 生成和 docs/Exp-*/ 一致的产物。

生成：validation.csv、SHA256SUMS、curve.svg、README.md、以及全部实验的对比图 all_curves.svg。
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CSV_COLUMNS = ["epoch", "mIoU", "ODS", "OIS", "F1", "Precision", "Recall", "val_loss", "lr", "epoch_sec"]


def write_validation_csv(artifacts: Path):
    hist = json.loads((artifacts / "history.json").read_text(encoding="utf-8"))
    csv_path = artifacts.parent / "validation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for row in hist:
            w.writerow([row["epoch"] + 1] + [row[c] for c in CSV_COLUMNS[1:]])
    return hist


def write_train_script_record(exp_dir: Path, components):
    """把训练脚本副本 + 组件清单放进 artifacts/，与 docs/Exp-*/artifacts/train_*.py 对齐。"""
    artifacts = exp_dir / "artifacts"
    src = Path(__file__).resolve().parent / "train_combo.py"
    (artifacts / "train_combo.py").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    (artifacts / "components.txt").write_text(components, encoding="utf-8")


def write_sha256sums(exp_dir: Path):
    artifacts = exp_dir / "artifacts"
    lines = []
    for p in sorted(artifacts.rglob("*")):
        if p.is_file():
            rel = p.relative_to(exp_dir).as_posix()
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {rel}")
    (exp_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_curve_svg(exp_dir: Path, hist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["epoch"] + 1 for r in hist]
    miou = [r["mIoU"] * 100 for r in hist]
    peak = max(range(len(hist)), key=lambda i: hist[i]["mIoU"])

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=140)
    ax.plot(xs, miou, color="#1E88E5", lw=2, label="mIoU")
    ax.scatter([xs[peak]], [miou[peak]], color="#E53935", zorder=5,
               label=f"peak ep{xs[peak]} ({miou[peak]:.2f}%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mIoU (%)")
    ax.set_title(exp_dir.name)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(exp_dir / "curve.svg")
    plt.close(fig)


def write_readme(exp_dir: Path, hist, components):
    peak = max(hist, key=lambda r: r["mIoU"])
    last10 = sum(r["mIoU"] for r in hist[-10:]) / len(hist[-10:])
    rows = [
        f"# {exp_dir.name}｜组合实验",
        "",
        f"组件：{components}。DeepCrack 训练 368、验证 53、seed 42、{len(hist)} 轮、lr 5e-4、BCE:Dice=0.87:0.13、nbins=180。",
        "",
        "## 验证结果",
        "",
        "|指标|值|",
        "|---|---:|",
        f"|最佳轮次|{peak['epoch'] + 1}|",
        f"|mIoU|{peak['mIoU'] * 100:.2f}|",
        f"|ODS|{peak['ODS'] * 100:.2f}|",
        f"|OIS|{peak['OIS'] * 100:.2f}|",
        f"|F1|{peak['F1'] * 100:.2f}|",
        f"|精确率|{peak['Precision'] * 100:.2f}|",
        f"|召回率|{peak['Recall'] * 100:.2f}|",
        f"|末十轮均值 mIoU|{last10 * 100:.2f}|",
        "",
        "![验证 mIoU 曲线](curve.svg)",
        "",
        "## 训练产物",
        "",
        f"[第 {peak['epoch'] + 1} 轮最佳权重](artifacts/checkpoint_best.pth) · [最新断点](artifacts/checkpoint_latest.pth) · "
        "[逐轮记录](artifacts/history.json) · [53 对预测](artifacts/best_predictions/)",
        "",
        "JSON 轮次从 0 开始，CSV 从 1 开始。运行 `shasum -a 256 -c SHA256SUMS` 核对产物。",
        "",
    ]
    (exp_dir / "README.md").write_text("\n".join(rows), encoding="utf-8")


def write_all_curves(results: Path, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    for name in names:
        hist = json.loads((results / name / "artifacts" / "history.json").read_text(encoding="utf-8"))
        xs = [r["epoch"] + 1 for r in hist]
        miou = [r["mIoU"] * 100 for r in hist]
        ax.plot(xs, miou, lw=2, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mIoU (%)")
    ax.set_title("Combo Experiments mIoU Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(results / "all_curves.svg")
    plt.close(fig)


def postprocess_all(results: Path, experiments, only=None):
    for name, comps in experiments:
        if only is not None and name not in only:
            continue
        exp_dir = results / name
        artifacts = exp_dir / "artifacts"
        if not (artifacts / "history.json").is_file():
            print(f"[postprocess] 跳过 {name}：无 history.json")
            continue
        hist = write_validation_csv(artifacts)
        write_train_script_record(exp_dir, comps)
        write_sha256sums(exp_dir)
        write_curve_svg(exp_dir, hist)
        write_readme(exp_dir, hist, comps)
        print(f"[postprocess] {name} 完成")

    done = [n for n, _ in experiments if (results / n / "artifacts" / "history.json").is_file()
            and (only is None or n in only)]
    if len(done) >= 2:
        write_all_curves(results, done)
        print(f"[postprocess] 对比图 all_curves.svg 完成 ({len(done)} 组)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=r"D:/MixerCSeg/MixerCSeg_repro/combo_runs")
    args = ap.parse_args()
    from run_all import EXPERIMENTS
    postprocess_all(Path(args.results), EXPERIMENTS)


if __name__ == "__main__":
    main()
