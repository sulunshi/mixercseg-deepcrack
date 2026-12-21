#!/usr/bin/env python
"""把 baseline/MixerCSeg_L4_CUDA13.ipynb 里的源码补丁原样应用到本地 MixerCSeg 仓库。

为什么这样写：notebook 的 Cell 4（编译 selective_scan）和 Cell 6（写 patched 源码 + 自检）
本身就是完整、自洽的 Python 代码，只是把仓库路径硬编码成 ``/content/MixerCSeg``。
本脚本直接把这两段代码从 notebook 里取出来、把路径替换成本地仓库目录，然后原样执行，
从而保证补丁结果与 Colab notebook 逐字节一致（不会因为手抄而漂移）。

用法（在已装好依赖的 MixerCSeg conda 环境里）：
    python reproduce/apply_patches.py --repo-dir D:/MixerCSeg/MixerCSeg

    # 只打补丁、跳过 CUDA 扩展编译与自检：
    python reproduce/apply_patches.py --repo-dir D:/MixerCSeg/MixerCSeg --no-compile --no-self-check
"""
import argparse
import json
import os
import sys
from pathlib import Path

# Windows 控制台默认 GBK，notebook 里大量 emoji/中文 print 会抛 UnicodeEncodeError。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NOTEBOOK = REPO_ROOT / "baseline" / "MixerCSeg_L4_CUDA13.ipynb"
DEFAULT_REPO = Path(r"D:/MixerCSeg/MixerCSeg")

# Cell 标题里用于定位的字符串（与 notebook 里 #@title 一致）
CELL_COMPILE = "2. 克隆 MixerCSeg 并编译 selective_scan_cuda_oflex"
CELL_PATCH = "3. 应用源码补丁并运行零误差一致性校验"
# Cell 6 里「补丁写入完成，开始自检」的分界打印
SELFCHECK_MARKER = 'print("✅ 全部源码补丁写入完成！开始执行 3 项自动化零误差校验...\\n")'


def get_code_cells(nb):
    out = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        for key in (CELL_COMPILE, CELL_PATCH):
            if key in src:
                out[key] = src
    return out


def load_notebook(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def substitute_paths(src: str, repo_dir: str) -> str:
    # 把 notebook 里所有硬编码的 Colab 路径替换成本地仓库目录。
    # 目标写法：Path("/content/MixerCSeg") / "/content/MixerCSeg" / '/content/MixerCSeg'
    return src.replace("/content/MixerCSeg", repo_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=str(DEFAULT_REPO),
                    help="本地 MixerCSeg 仓库目录（默认 %(default)s）")
    ap.add_argument("--notebook", default=str(DEFAULT_NOTEBOOK),
                    help="基线 notebook 路径（默认 %(default)s）")
    ap.add_argument("--no-compile", action="store_true", help="跳过 Cell 4 的 selective_scan 编译")
    ap.add_argument("--no-self-check", action="store_true", help="跳过 Cell 6 末尾的 3 项自检")
    args = ap.parse_args()

    repo_dir = str(Path(args.repo_dir).resolve())
    nb = load_notebook(args.notebook)
    cells = get_code_cells(nb)
    if CELL_PATCH not in cells:
        sys.exit(f"未在 {args.notebook} 中找到补丁单元格「{CELL_PATCH}」")

    # ---- Cell 4：setup.py / reverse_scan.cuh 补丁（总是执行）+ 编译（可选）----
    if CELL_COMPILE in cells:
        src = substitute_paths(cells[CELL_COMPILE], repo_dir)
        # 拆出「补丁」与「编译」两部分：补丁（clone/pip/nvcc/setup.py/reverse_scan.cuh）总是执行
        split_marker = "try:\n    import selective_scan_cuda_oflex"
        if split_marker in src:
            patch_src = src.split(split_marker, 1)[0]
            compile_src = split_marker + src.split(split_marker, 1)[1]
        else:
            patch_src, compile_src = src, ""
        print("=" * 70)
        print("[1/2] 执行 Cell 4 的 setup.py / reverse_scan.cuh 补丁")
        print("=" * 70)
        exec(compile(patch_src, "<notebook-cell4-patch>", "exec"), {"__name__": "__main__"})
        if not args.no_compile and compile_src:
            print("=" * 70)
            print("[1/2b] 编译 selective_scan_cuda_oflex")
            print("=" * 70)
            exec(compile(compile_src, "<notebook-cell4-compile>", "exec"), {"__name__": "__main__"})
        elif args.no_compile:
            print("[1/2b] 已跳过编译（--no-compile）")

    # ---- Cell 6：应用源码补丁 +（可选）自检 ----
    patch_src = substitute_paths(cells[CELL_PATCH], repo_dir)
    marker = SELFCHECK_MARKER
    if marker in patch_src:
        patch_part, selfcheck_part = patch_src.split(marker, 1)
    else:
        patch_part, selfcheck_part = patch_src, None

    print("=" * 70)
    print("[2/2] 执行 Cell 6：写入 patched 源码（vss_block/MixerCSeg/hog_edge/main/test/...）")
    print("=" * 70)
    exec(compile(patch_part, "<notebook-cell-patch>", "exec"), {"__name__": "__main__"})
    print("✅ 源码补丁已应用，与 notebook Cell 6 逐字节一致。")

    if selfcheck_part is not None and not args.no_self_check:
        print("\n" + "=" * 70)
        print("[3/3] 执行 Cell 6 末尾的 3 项零误差自检")
        print("=" * 70)
        exec(compile(selfcheck_part, "<notebook-cell-selfcheck>", "exec"), {"__name__": "__main__"})
    else:
        print("\n已跳过自检（--no-self-check）")

    print("\n🎉 apply_patches 完成。目标仓库:", repo_dir)


if __name__ == "__main__":
    main()
