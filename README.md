# MixerCSeg × DeepCrack｜深度学习课程项目

基于 [MixerCSeg](https://github.com/spiderforest/MixerCSeg) 的裂缝分割改进实验。进入 [experiments](experiments)，下载对应的 ipynb，在 Google Colab 中上传打开。每个实验用独立 GPU 运行时，挂载自己的 Google Drive。

| 编号 | 改进 | 运行建议 |
|---|---|---|
| Exp-A | [宽度加权](docs/Exp-A.md) | 按顺序执行 |
| Exp-B | 边界监督 | L4，按顺序执行 |
| Exp-C | 宽度加权 + 边界监督 | T4，按顺序执行 |
| Exp-D | [原图细节修正](docs/Exp-D.md) | L4，先执行 1–6，测试步骤默认关闭 |

A/B/C 在个人 Drive 没有基线文件时会跳过基线对照，仍可进入训练。要比较宽度覆盖率，请将同一基线的 history.json 和 best_predictions/（53 张验证样本对应的预测和标签）放在 MyDrive/MixerCSeg_Colab_Runs/DeepCrack_baseline_val_seed42/ 下。不要让两个会话写入同一实验目录。

Notebook 内嵌训练代码，旁边的 Python 文件不是独立入口。修改脚本时同步更新 notebook。不提交完整数据集；训练产物统一保存在 `docs/Exp-编号/artifacts/`，随仓库一起下载。

## 实验结果

- [I1 SRF去门控：验证对照和曲线](docs/Exp-I1/README.md) · [完整产物与权重](docs/Exp-I1/artifacts/)

- [J1 LocalModule无门控：验证对照和曲线](docs/Exp-J1/README.md) · [完整产物与权重](docs/Exp-J1/artifacts/)

- [M2 方向主方向旋转卷积：验证对照和曲线](docs/Exp-M2/README.md) · [完整产物与权重](docs/Exp-M2/artifacts/)

- [B1 细裂缝过采样：验证对照和曲线](docs/Exp-B1/README.md) · [完整产物与权重](docs/Exp-B1/artifacts/)

- [A2 边界距离损失：验证对照和曲线](docs/Exp-A2/README.md) · [完整产物与权重](docs/Exp-A2/artifacts/)

- [A1 距离加权 BCE：验证对照和曲线](docs/Exp-A1/README.md) · [完整产物与权重](docs/Exp-A1/artifacts/)

- [D1 RGB跳跃连接：验证对照和曲线](docs/Exp-D1/README.md) · [完整产物与权重](docs/Exp-D1/artifacts/)

- [G1 边缘辅助监督：验证对照和曲线](docs/Exp-G1/README.md) · [完整产物与权重](docs/Exp-G1/artifacts/)

- [F1 分割头 3×3 深度卷积：验证分析与曲线](docs/Exp-F1/README.md) · [完整产物与权重](docs/Exp-F1/artifacts/)

- [K1 方向编码置零：验证集对照、曲线和 50 轮 CSV](docs/Exp-K1/README.md)
  - [全部训练产物](docs/Exp-K1/artifacts) · [最佳权重](docs/Exp-K1/artifacts/checkpoint_best.pth) · [最新断点](docs/Exp-K1/artifacts/checkpoint_latest.pth)

## 组内协作

组内可直接提交到 main，无需先认领 Issue 或提 PR。提交前先拉取最新版本，避免覆盖其他组员的改动。用验证集选模，106 张测试图仅用于定稿终评。

### 后续实验归档规范

以 [Exp-K1](docs/Exp-K1/) 为例，每个实验统一放在 `docs/Exp-编号/`：

- `README.md`：记录数据划分、训练设置、最佳轮次和结果，区分验证与测试。
- `artifacts/`：按原目录结构提交完整训练输出，包括最佳权重、最新断点、训练脚本、逐轮记录、日志、预测与对应标签。先检查并移除凭据和个人信息。
- 指标表、曲线和 `SHA256SUMS` 放在实验目录下。校验清单使用相对路径，在该目录运行 `shasum -a 256 -c SHA256SUMS`。
- 直接提交解压后的文件，不重复提交 ZIP，不另发 Release。复跑时使用独立子目录，不覆盖已有记录。提交前核对权重和日志是否被 Git 忽略。

[候选方案](docs/EXPERIMENT_PLAN.md) · [详细设计](docs/EXPERIMENT_DESIGN.md) · [优先实验](docs/PRIORITY_EXPERIMENTS.md)。方案中的 A1 等编号与现有 Exp-A 至 D 分开使用。

## 基线对照

[复现 Notebook、50 轮记录、测试指标与误差诊断](baseline/README.md)。测试集预测不可替代验证集预测。
