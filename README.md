# MAID · 基于多头注意力的对抗样本检测

MAID 利用图像全局特征为待测分类器的不同隐藏层分配权重，再根据融合后的特征判断输入是否为对抗样本。本仓库提供 PyTorch 检测器、训练流程和分组评估程序。

## 安装

在仓库根目录使用 Python 3.11 或 3.12。GPU 环境请先安装相互兼容的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
python -m maid --help
```

## 模型与权重

将已在 CIFAR-10 上训练的十分类 ResNet-18 权重放入 `weights/resnet18.pt`。支持直接保存的 `state_dict` 或以 `state_dict` 为键的字典。网络采用 torchvision ResNet-18，首层改为 3×3 卷积、步长 1、填充 1，移除初始最大池化。加载时严格匹配参数名称和形状。待测模型的输入归一化参数见 `config.json`，应与其训练设置一致。

| 模块 | 默认实现 |
| --- | --- |
| 隐藏层 | 初始激活 relu 和 layer1、layer2、layer3，通道数依次为 64、64、128、256 |
| 局部分支 | 每层独立使用 4 层卷积、2 次最大池化和 1×1、2×2、4×4 空间金字塔池化，输出 672 维向量 |
| 全局特征 | 拼接 Inception-v3、AlexNet、VGG-16、ResNet-101 分类层前的向量，共 12 288 维 |
| 注意力融合 | 4 个头，每头 50 维。全局特征生成查询，局部特征共享键和值的投影，沿隐藏层维度归一化 |
| 分类 | 线性层输出单个 logit，概率大于或等于 0.5 时判为对抗样本 |

待测模型和全局网络均冻结。前三个全局网络使用 torchvision 的 IMAGENET1K_V1 权重，ResNet-101 使用 IMAGENET1K_V2。各网络使用对应的预处理流程。首次运行需要下载权重或预先准备好本地缓存。

## 数据准备

训练和验证各使用一个目录。测试集按攻击方法或实验条件分组，每组单独计算准确率。目录结构如下。

```text
data/
  train/{0_normal,1_adversarial}/
  val/{0_normal,1_adversarial}/
  test/
    FGSM/{0_normal,1_adversarial}/
    BIM/{0_normal,1_adversarial}/
    PGD/{0_normal,1_adversarial}/
    DeepFool/{0_normal,1_adversarial}/
    CW/{0_normal,1_adversarial}/
```

每个训练、验证或测试组目录可独立选择一种格式。

- **图像目录**。分别建立 `0_normal` 和 `1_adversarial` 两个子目录，存放 32×32 图像。读取时转为 RGB，不缩放。建议对已有整数像素使用 PNG。
- **浮点张量**。在该目录中仅放置 `samples.pt`，例如 `data/train/samples.pt`。使用 `torch.save({"images": images, "labels": labels}, path)` 保存。images 为取值在 [0,1] 的 float32 张量 [N,3,32,32]，labels 为 int64 张量 [N]，0 表示正常，1 表示对抗。两类均需存在。浮点扰动建议直接使用此格式，避免量化改变样本。每个张量文件会整体载入内存。

### 论文实验协议

1. 对 CIFAR-10 原训练集按类别分层划分，训练和验证分别使用 45 000 和 5 000 张原图，测试使用原测试集的 10 000 张图像。先划分原图，保证同一原图的各版本留在同一集合。
2. 正常样本仅保留待测模型分类正确的图像，对抗样本仅保留攻击成功的图像。各集合按 1∶1 配置两类样本。
3. 单攻击实验对每种攻击和扰动参数组合分别训练。混合实验将五种攻击的对抗样本等比例混合，FGSM、BIM、PGD 的扰动参数为 0.01，DeepFool、C&W 为 0.1。使用同一检测器分别评估五组测试数据。

上述划分、筛选和配比在数据准备阶段完成。读取器使用目录内的全部样本。仓库仅覆盖 MAID 检测流程，未附原始划分索引、实验数据、训练权重、攻击生成程序及固定单层对照实验。默认配置记录本实现的参数，尚未使用原始实验资产验证论文数值。

## 训练与评估

```bash
python -m maid train --config config.json --data data --weights runs/mixed/best.pt
python -m maid evaluate --data data --weights runs/mixed/best.pt --output runs/mixed/results.json
```

默认优先使用 CUDA，可追加 `--device cpu`。路径相对当前工作目录。每次实验请使用独立输出目录，训练会更新同名权重和日志，评估文件须使用新文件名。

- 训练采用 Adam 和二元交叉熵，学习率 0.001，批次大小 128，共 50 轮。默认随机种子为 42。每个批次按 `micro_batch` 分块累积梯度，按实际批次样本数归一化后更新一次。显存不足时可减小该值。
- `best.pt` 保存验证准确率最高的检测器参数、轮次、配置和环境信息。并列时保留最早轮次。`best.history.json` 记录每轮损失、验证准确率、数据规模及权重信息。
- 评估从检测器检查点读取配置，须保留待测模型文件和全局网络权重。新检查点会核验待测模型 SHA-256 和全局权重版本。旧检查点缺少这些信息时无法核验。
- `accuracy` 为各组正确预测数除以组内总数，`macro_accuracy` 为各组准确率的算术平均，均以 0 至 1 的小数表示。省略 `--output` 时仅向终端输出结果。

## 代码与测试

`maid/features.py` 提取冻结特征，`maid/model.py` 实现局部分支、注意力融合和分类，`maid/data.py` 读取样本，`maid/engine.py` 负责训练和评估。调用 `model.predict(*features(images))` 可取得预测概率和形状为 [批次, 头数, 隐藏层数] 的注意力权重。最后一维顺序与配置中的 nodes 一致。

```bash
python -m unittest discover -s tests -v
python -m tests.check_backbones
```

第一条命令检查数据校验、梯度更新、检查点和评估输出。第二条命令检查四个全局网络的联合前向传播，内存占用较高。测试独立使用随机初始化参数和本地生成的输入，无需下载权重。测试仅验证实现行为，不用于报告检测性能。
