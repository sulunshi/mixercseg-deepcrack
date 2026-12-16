# MixerCSeg × DeepCrack｜深度学习课程项目

基于 [MixerCSeg](https://github.com/spiderforest/MixerCSeg) 的裂缝分割改进实验。进入 [experiments](experiments)，下载对应的 ipynb，在 Google Colab 中上传打开。每个实验用独立 GPU 运行时，挂载自己的 Google Drive。

| 编号 | 改进 | 运行建议 |
|---|---|---|
| Exp-A | [宽度加权](docs/Exp-A.md) | 按顺序执行 |
| Exp-B | 边界监督 | L4，按顺序执行 |
| Exp-C | 宽度加权 + 边界监督 | T4，按顺序执行 |
| Exp-D | [原图细节修正](docs/Exp-D.md) | L4，先执行 1–6，测试步骤默认关闭 |

A/B/C 在个人 Drive 没有基线文件时会跳过基线对照，仍可进入训练。要比较宽度覆盖率，请将同一基线的 history.json 和 best_predictions/（53 张验证样本对应的预测和标签）放在 MyDrive/MixerCSeg_Colab_Runs/DeepCrack_baseline_val_seed42/ 下。不要让两个会话写入同一实验目录。

Notebook 内嵌训练代码，旁边的 Python 文件不是独立入口。修改脚本时同步更新 notebook。不提交完整数据集；训练产物见各实验目录和 GitHub Releases。

## 实验结果

- [K1 方向编码置零：验证集对照、曲线和 50 轮 CSV](docs/Exp-K1/README.md)
  - [完整训练产物 ZIP](https://github.com/sulunshi/mixercseg-deepcrack/releases/download/k1-seed42-v1/DeepCrack_K1_v1_seed42.zip) · [权重单独下载](https://github.com/sulunshi/mixercseg-deepcrack/releases/tag/k1-seed42-v1) · [在线查看日志、预测和标签](docs/Exp-K1/artifacts)

## 组内协作

组内可直接提交到 main，无需先认领 Issue 或提 PR。提交前先拉取最新版本，避免覆盖其他组员的改动。实验结果放在 docs 对应目录，注明数据划分、训练设置和最佳轮次，区分验证与测试。可以提交脱敏后的指标表和曲线；权重和完整压缩包放在私有仓库的 GitHub Releases，不提交到 Git 历史。用验证集选模，106 张测试图仅用于定稿终评。

[候选方案](docs/EXPERIMENT_PLAN.md) · [详细设计](docs/EXPERIMENT_DESIGN.md) · [优先实验](docs/PRIORITY_EXPERIMENTS.md)。方案中的 A1 等编号与现有 Exp-A 至 D 分开使用。

## 基线对照

[复现 Notebook、50 轮记录、测试指标与误差诊断](baseline/README.md)。测试集预测不可替代验证集预测。
