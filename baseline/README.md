# DeepCrack 基线（seed 42）

[复现 Notebook](MixerCSeg_L4_CUDA13.ipynb) · [排坑指南](复现与排坑指南.md) · [50 轮训练历史](diagnostics/masks/history.json) · [测试集对比](测试集对比.csv) · [诊断结论](diagnostics/诊断结论.md)

组员跑改进版不需要先跑基线，也不用把历史记录放入 Drive。比较时按验证集 mIoU 选模；history.json 的 epoch 从 0 开始。

**diagnostics/masks 中的 106 对 PNG 是测试集终评结果，不是 53 张验证集的 best_predictions。** 不要复制到验证目录或用于调参。当前未包含验证集预测、模型权重或完整训练数据。诊断脚本从 diagnostics 目录运行，examples 是绘图用的 6 张样例。
