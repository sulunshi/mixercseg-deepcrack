#!/usr/bin/env python
"""应用「Windows 本地运行」所需的额外补丁（notebook 里没有，因为它是 Linux/Colab）。

这三处补丁**都不改变任何数值结果**（logits/指标与 notebook 逐位一致），只是让代码能在
Windows + CUDA 13 + MSVC(VS2026) 上编译/运行：

1. VMamba/models/csm_triton.py   —— triton 缺失占位（Windows 的 torch 不打包 triton），
   让模块可导入；cross_scan/merge 走 native PyTorch 回退，与 triton 路径逐位一致。
2. datasets/crack_dataset.py     —— 把 `lab_dir.split('/')[-2]` 换成平台无关的
   os.path.normpath，避免 Windows 路径下 IndexError（对 DeepCrack 结果无影响）。
3. VMamba/models/kernels/selective_scan/setup.py —— CUDA 13 编译所需的三个 flag：
   -allow-unsupported-compiler / -D_USE_MATH_DEFINES / /Zc:preprocessor + targets/x64 include。

用法：
    python reproduce/windows_fixes.py --repo-dir D:/MixerCSeg/MixerCSeg_repro
"""
import argparse
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def patch_csm_triton(repo: Path):
    p = repo / "VMamba" / "models" / "csm_triton.py"
    t = p.read_text(encoding="utf-8")
    marker = "class _TritonStub:"
    if marker in t:
        print("  [skip] csm_triton.py 已有 triton 占位")
        return
    old = '''try:
    import triton
    import triton.language as tl
except:
    WITH_TRITON = False
    warnings.warn("Triton not installed, fall back to pytorch implements.")'''
    new = old + '''
    # Windows 本地无 triton 时的占位：让模块级 @triton.jit 与 CrossScan/CrossMergeTritonF
    # 能正常定义（仅在 WITH_TRITON=True 时被调用），native PyTorch 回退结果逐位一致。
    class _TritonStub:
        @staticmethod
        def jit(*args, **kwargs):
            def _deco(fn):
                return fn
            return _deco

    class _TLStub:
        def __getattr__(self, name):
            return None

    triton = _TritonStub()
    tl = _TLStub()'''
    assert old in t, "csm_triton.py 的 try/except 块未找到"
    p.write_text(t.replace(old, new), encoding="utf-8")
    print("  [ok] csm_triton.py 加了 triton 占位")


def patch_crack_dataset(repo: Path):
    p = repo / "datasets" / "crack_dataset.py"
    t = p.read_text(encoding="utf-8")
    old = "if self.lab_dir.split('/')[-2] == 'CamCrack789':"
    new = "if os.path.basename(os.path.dirname(os.path.normpath(self.lab_dir))) == 'CamCrack789':"
    if old in t:
        p.write_text(t.replace(old, new), encoding="utf-8")
        print("  [ok] crack_dataset.py 路径判断改为平台无关")
    else:
        print("  [skip] crack_dataset.py 已修复或无需修复")


def patch_setup_py(repo: Path):
    p = repo / "VMamba" / "models" / "kernels" / "selective_scan" / "setup.py"
    t = p.read_text(encoding="utf-8")
    if "/Zc:preprocessor" in t and "_USE_MATH_DEFINES" in t:
        print("  [skip] setup.py 已有 CUDA 13 编译 flag")
        return

    # 1) cxx 加 /Zc:preprocessor
    old_cxx = '"cxx": ["-O3", "-std=c++20"],'
    new_cxx = '"cxx": ["-O3", "-std=c++20", "/Zc:preprocessor"],'
    assert old_cxx in t, "setup.py cxx 行未找到"
    t = t.replace(old_cxx, new_cxx)

    # 2) nvcc 加 -Xcompiler /Zc:preprocessor
    old_nvcc = "                        ]\n                        + cc_flag"
    new_nvcc = ('                        ]\n                        + cc_flag'
                '\n                        + ["-Xcompiler", "/Zc:preprocessor"]')
    assert old_nvcc in t, "setup.py nvcc cc_flag 行未找到"
    t = t.replace(old_nvcc, new_nvcc)

    # 3) include_dirs 加 CUDA13 targets/x64（nv/target 所在）
    old_inc = 'include_dirs=[str(Path(this_dir) / "csrc" / "selective_scan")],'
    new_inc = ('include_dirs=[str(Path(this_dir) / "csrc" / "selective_scan"), '
               'os.path.join(CUDA_HOME or "", "include", "targets", "x64")],')
    assert old_inc in t, "setup.py include_dirs 行未找到"
    t = t.replace(old_inc, new_inc)

    # 4) cc_flag 加 -allow-unsupported-compiler / -D_USE_MATH_DEFINES
    old_flag = '    cc_flag.append("-arch=sm_86")'
    new_flag = ('    cc_flag.append("-arch=sm_86")\n'
                '    cc_flag.append("-allow-unsupported-compiler")  # CUDA13 nvcc 不识别 MSVC14.51 时的保险\n'
                '    cc_flag.append("-D_USE_MATH_DEFINES")  # MSVC 不默认定义 M_LOG2E')
    if old_flag in t:
        t = t.replace(old_flag, new_flag, 1)

    p.write_text(t, encoding="utf-8")
    print("  [ok] setup.py 加了 CUDA 13 编译 flag")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", default=r"D:/MixerCSeg/MixerCSeg_repro")
    args = ap.parse_args()
    repo = Path(args.repo_dir).resolve()
    print(f"对 {repo} 应用 Windows 补丁：")
    patch_csm_triton(repo)
    patch_crack_dataset(repo)
    patch_setup_py(repo)
    print("✅ Windows 补丁完成（不影响数值结果）。")


if __name__ == "__main__":
    main()
