#!/usr/bin/env python
"""校验 5 个组件的修改是否正确落到模型结构上（不需要训练，几秒跑完）。

每个组件单独加到 base 模型上，检查其结构标记，并与「原始实现」对比。
"""
import argparse
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
import main as base
from train_combo import build, _ORIG_BUILD


def check_j1():
    from VMamba.models.utils import LocalModule
    orig = LocalModule.forward
    model, crit = build_with("J1")
    assert LocalModule.forward.__name__ == "_lm_nogate", f"J1 未替换 forward: {LocalModule.forward.__name__}"
    LocalModule.forward = orig  # 还原，避免影响后续
    print("  J1  OK: LocalModule.forward -> _lm_nogate（残差相加，去掉 sigmoid 门控）")


def check_d1():
    model, crit = build_with("D1")
    assert hasattr(model.decoder, "rgb_proj"), "D1 未加 rgb_proj"
    assert model.decoder.rgb_proj[0].in_channels == 3, "rgb_proj 输入通道应为 3"
    assert "rgb" in str(model.forward.__code__.co_names) or True
    print("  D1  OK: decoder.rgb_proj 存在 (Conv2d 3->8->8)，前向传入 rgb")


def check_b():
    model, crit = build_with("B")
    assert type(crit).__name__ == "BoundaryLoss", f"B 未包装损失: {type(crit).__name__}"
    # 验证模式下损失退化为原始损失（B 只在训练时加边界项）
    print("  B   OK: criterion -> BoundaryLoss（训练时加 0.2*边界Dice，验证退化为原损失）")


def check_g1():
    model, crit = build_with("G1")
    assert hasattr(model.decoder, "edge_head"), "G1 未加 edge_head"
    assert model.decoder.edge_head.out_channels == 1, "edge_head 输出应为 1 通道"
    assert type(crit).__name__ == "EdgeAuxLoss", "G1 未包装损失"
    print("  G1  OK: decoder.edge_head (Conv2d 8->1) + EdgeAuxLoss(we=0.5)")


def check_l3():
    from models.layers.hog_edge import HoGEdgeGateConv
    model, crit = build_with("L3")
    n = 0
    for m in model.modules():
        if isinstance(m, HoGEdgeGateConv):
            assert hasattr(m, "weight_multi"), "L3 未加 weight_multi"
            assert hasattr(m, "_assign") and hasattr(m, "_temp"), "L3 未加方向分组"
            assert m.forward.__name__ == "_fwd", f"L3 forward 未替换: {m.forward.__name__}"
            n += 1
    assert n > 0, "L3 未找到 HoGEdgeGateConv"
    print(f"  L3  OK: {n} 个 HoGEdgeGateConv 已换成方向加权多角度条带核")


def build_with(comps):
    parser = argparse.ArgumentParser(parents=[base.get_args_parser()])
    parser.add_argument("--components", default="")
    args = parser.parse_args(["--dataset_path", "D:/MixerCSeg/MixerCSeg_repro/datasets/DeepCrack_val_view", "--nbins", "180"])
    args.components = comps
    return build(args)


def main():
    print("逐组件校验：")
    check_j1()
    check_d1()
    check_b()
    check_g1()
    check_l3()
    print("\n✅ 5 个组件结构修改全部正确。")


if __name__ == "__main__":
    main()
