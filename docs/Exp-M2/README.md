# Exp-M2｜方向主方向旋转卷积

将 HoGEdgeGateConv 权重分支中的 EdgeConv 换为旋转卷积。实际前向由可学习的角度头逐通道预测旋转角；直方图 main_direction 仅用于自检。加载权重前需按脚本重建该结构。

[训练 Notebook](../../experiments/Exp-M2_方向主方向旋转卷积.ipynb) · [实际脚本](artifacts/train_M2.py) · [逐轮 CSV](validation.csv) · [全部产物](artifacts/)

## 验证结果

DeepCrack 训练 368 张，验证 53 张，seed 42，50 轮，初始学习率 0.0005，主损失 BCE:Dice = 0.87:0.13。各自按验证 mIoU 选模；最后一列为第 41–50 轮平均 mIoU。单位 %，不是 106 张测试集终评。

|模型|最佳轮次|mIoU|ODS|OIS|F1|精确率|召回率|末十轮均值|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Baseline|33|80.76|75.14|76.29|80.14|78.30|82.07|80.02|
|M2|39|81.31|75.89|76.69|81.35|81.28|81.41|80.82|

![验证 mIoU 对照](curve.svg)

相对基线，峰值 mIoU 变化 +0.55 个百分点。单次训练不代表跨种子稳定性。[基线记录](../../baseline/diagnostics/完整50轮验证记录.csv)

## 训练产物

[第 39 轮最佳权重](artifacts/checkpoint_best.pth) · [第 50 轮断点](artifacts/checkpoint_latest.pth) · [完整记录](artifacts/history.json) · [日志](artifacts/logs/) · [53 对预测和标签](artifacts/best_predictions/)

JSON 轮次从 0 开始，CSV 从 1 开始。在本目录运行 `shasum -a 256 -c SHA256SUMS` 核对全部原始文件。
