# Exp-A2｜边界距离损失

训练时在原损失上加 0.5 倍有符号距离与预测概率乘积的均值。距离在前景内为负、背景中为正，截断到 ±20 px 后除以 20。验证仍使用原始损失。

[训练 Notebook](../../experiments/Exp-A2_边界距离损失.ipynb) · [实际脚本](artifacts/train_A2.py) · [逐轮 CSV](validation.csv) · [全部产物](artifacts/)

## 验证结果

DeepCrack 训练 368 张，验证 53 张，seed 42，50 轮，初始学习率 0.0005，主损失 BCE:Dice = 0.87:0.13。各自按验证 mIoU 选模；最后一列为第 41–50 轮平均 mIoU。单位 %，不是 106 张测试集终评。

|模型|最佳轮次|mIoU|ODS|OIS|F1|精确率|召回率|末十轮均值|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Baseline|33|80.76|75.14|76.29|80.14|78.30|82.07|80.02|
|A2|37|80.71|75.01|76.26|79.95|78.93|80.99|80.01|

![验证 mIoU 对照](curve.svg)

相对基线，峰值 mIoU 变化 -0.04 个百分点。单次训练不代表跨种子稳定性。[基线记录](../../baseline/diagnostics/完整50轮验证记录.csv)

## 训练产物

[第 37 轮最佳权重](artifacts/checkpoint_best.pth) · [第 50 轮断点](artifacts/checkpoint_latest.pth) · [完整记录](artifacts/history.json) · [日志](artifacts/logs/) · [53 对预测和标签](artifacts/best_predictions/)

JSON 轮次从 0 开始，CSV 从 1 开始。在本目录运行 `shasum -a 256 -c SHA256SUMS` 核对全部原始文件。
