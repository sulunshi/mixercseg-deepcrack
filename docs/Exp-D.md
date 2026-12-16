# Exp-D｜不确定性引导的原图细节残差修正

## 为什么不直接做 DMFE
核对 [论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_MixerCSeg_An_Efficient_Mixer_Architecture_for_Crack_Segmentation_via_Decoupled_CVPR_2026_paper.pdf) 图 2、§3.4–3.5 与 [上游代码](https://github.com/spiderforest/MixerCSeg/tree/7ad3fd6fd0e9bc60d1eb9c3b50292d876485dd1d/models)：
- encoder/vss_block.py 的 VSS 在 TransMixer 后接 HoGEdgeGateConv。layers/hog_edge.py 的 EdgeConv 已经有降维、横纵条带卷积、拼接和投影，默认 k=3；另有方向直方图和门控。换成 k=7、加空洞分支和改变插入位置不完全相同，但不宜再以“首次引入方向感知”为卖点。
- decoder/SRF.py 用第一层特征生成空间注意力，对另外三层加权，四层上采样融合。models/inception.py 存在并不等于实际调用。以训练 notebook 第 3 步改写后的模型为准，DeepCrack 使用 180 bins 而非原始 VSS 的 36。
- utils.py 的 Stem 连续两次步幅 2，512 输入的首层输出为 128。SRF 虽恢复到 512，融合后的 block 和 linear_pred 只用 1×1 卷积做通道混合，没有原图直连。这是新分支的切入点，不是细缝漏检成因的证明。

## 方法
归一化输入的通道均值 I，hₖ = I − AvgPoolₖ(I)，k=3,7。原始 logits z，p = sigmoid(stopgrad(z))。
将 h₃、h₇、2p−1 拼接，经过 3×3 卷积、SiLU、1×1 卷积得到 r。最终 logits 为 z + 4p(1−p)tanh(r)。最后一层零初始化，初始等同原预测；不确定性是启发式量，非校准置信度。仅修正项使用停止梯度，原主干照常训练。新增 233 参数，512² 下卷积约 58.72 M MAC，不含池化、激活和逐元素操作。不是零开销。
修正有界，对原分类置信度很高的漏检作用有限；纹理噪声也可能增加误检。定位为局部边界修正，而非保证接通断裂。创新仅相对本基线而言。

## 实验
独立 L4 环境执行 1–6，Drive 目录 DeepCrack_Detail_v1_seed42；只需上传 ipynb。重连重跑 1–6。第 5 步为 GPU 检查；第 6 步沿用基线 BCE/Dice、50 轮、seed 42、368/53 划分。先看验证最佳 mIoU（基线 0.807568）、Precision、Recall 和细段覆盖率（基线 12174/17540），建议额外复核 BF@2。若有收益，可将两个高频输入置零重训作等参数消融，检验是否只是概率再映射；另用新目录和配对种子复验。
锁定后第 7 步 FINAL_TEST=True，用最佳权重在 106 张测试图终评。已经做过测试集错误分析，不是全新盲测。不要用原模型 test.py 单独加载封装后的权重。
