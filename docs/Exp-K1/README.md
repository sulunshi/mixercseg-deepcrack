# K1｜HoG 方向编码置零

**验证集 mIoU 峰值提高 0.34 个百分点，主要变化是精确率提高、召回率下降。** 细段覆盖率没有提高。仅完成验证，不是 106 张测试集的终评。

[训练 Notebook](../../experiments/Exp-K1_方向编码置零.ipynb) · [50 轮验证指标 CSV](validation.csv) · [自训基线](../../baseline/README.md)

## 完整训练产物

**[下载原始输出目录 ZIP](https://github.com/sulunshi/mixercseg-deepcrack/releases/download/k1-seed42-v1/DeepCrack_K1_v1_seed42.zip)** · [Release 页面](https://github.com/sulunshi/mixercseg-deepcrack/releases/tag/k1-seed42-v1) · [SHA-256 清单](SHA256SUMS)

- [最佳权重，第 31 轮](https://github.com/sulunshi/mixercseg-deepcrack/releases/download/k1-seed42-v1/checkpoint_best.pth) · [最新断点，第 50 轮](https://github.com/sulunshi/mixercseg-deepcrack/releases/download/k1-seed42-v1/checkpoint_latest.pth)
- [完整逐轮指标 history.json](artifacts/history.json)（epoch 从 0 开始，30 对应第 31 轮）
- [训练日志](artifacts/logs/train.log) · [验证日志](artifacts/logs/eval.log) · [实际训练脚本](artifacts/train_K1.py)
- [最佳验证预测及标签](artifacts/best_predictions)：53 组同名配对，_pre.png 为预测，_lab.png 为标注。

登录有权限的 GitHub 账号下载。先按上方 Notebook 准备同版本环境，再应用 train_K1.py 中的 HoGEdgeGateConv.forward 替换，最后加载 checkpoint 的 model 字段。只加载权重不会自动恢复置零逻辑。续训请复制至独立目录，调整总轮数与学习率计划，避免覆盖原始归档。

## 同一验证集、各取最佳轮次

DeepCrack 训练 368 张、验证 53 张；L4，seed 42，50 轮，初始 LR 0.0005，BCE:Dice = 0.87:0.13，nbins = 180。K1 耗时 1:52:38。按验证 mIoU 选模，表中指标为百分数。

|实验|最佳轮次|mIoU|ODS|OIS|F1|Precision|Recall|
|---|---:|---:|---:|---:|---:|---:|---:|
|基线|33|80.76|75.14|76.29|80.14|78.30|82.07|
|K1|31|81.10|75.75|76.76|80.49|79.62|81.39|

![第 21–50 轮验证 mIoU，圆点为峰值](curve.svg)

第 41–50 轮平均 mIoU：基线 80.02%，K1 80.09%。后期差距小于峰值差距。单次训练不足以证明稳定提升，建议用多个配对种子复验。

## 漏检与定位

|实验|细段覆盖|中段覆盖|宽段覆盖|容差 1 px F1|容差 2 px F1|
|---|---:|---:|---:|---:|---:|
|基线|69.41|90.34|90.50|89.27|91.98|
|K1|69.24|89.54|89.90|89.15|91.63|

容差指标匹配前景像素，并非只匹配轮廓的 Boundary F1。三档骨架覆盖率均略降，不能把整体 F1 的提高解释为细裂缝识别改善。

## 消融范围与数据来源

K1 计算 HoG 特征后以 torch.zeros_like 置零，保留横纵条带卷积和门控。它检验显式方向信息的贡献，未删除计算分支，不能据此声称加速或减少参数。下一步可单独对比可学习注入权重与固定置零。

CSV 取自 Colab 训练输出，epoch 从 1 开始，指标为 0–1 小数，保留日志显示的四位小数。基线曲线来自自训 history.json，宽度与容差指标来自同一 Notebook 的 best_predictions 诊断。不要与基线测试集成绩混排。
