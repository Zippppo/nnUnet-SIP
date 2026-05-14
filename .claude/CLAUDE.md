# 项目概述
项目是很经典的nnUNet， 我们现在想要复现它到自己的数据集上

# 数据集描述
我们的数据集位于 @Dataset/
详情可以查看 @Dataset/dataset_README.md

# 环境选择
conda activate nnunet

# 维度命名规则
    (B, C, D, H, W ) 
    B = Batch size (批次大小)
    C = Channels (通道数：num_classes, embed_dim 等)
    D = Depth (空间深度，Z轴方向)
    H = Height (高度)
    W = Width (宽度)
