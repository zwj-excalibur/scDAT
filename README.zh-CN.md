# scDAT

**用于单细胞 RNA 测序数据注释与批次校正的解耦域对抗 Transformer**

[English](README.md) · [PANC8 示例](main.ipynb) · [模型架构](#模型架构) · [快速开始](#快速开始) · [实验结果](#实验结果) · [项目结构](#项目结构)

scDAT 从已标注的参考数据中学习细胞类型特征，并将这些知识迁移到其他测序平台的细胞上。模型为每个目标域细胞预测类型，同时生成可用于跨批次比较的共享嵌入。

本仓库提供论文中的 **PANC8 示例**。[主程序](main.ipynb) 从预处理后的表达矩阵出发，依次完成训练、细胞注释、性能评估和 UMAP 可视化。目标域的真实细胞类型标签仅用于最终评估。

## 模型架构

[![scDAT 总体架构，包括共享与私有编码器、重建、全局域对齐和局部语义对齐](docs/architecture.png)](docs/architecture.png)

上方分支处理目标域细胞，下方分支处理源域细胞。两个分支共用一个共享编码器、一个分类器和一个解码器，各自另有一个私有编码器。

### 主要创新点

1. **学习基因表达的组合关系。** 多种细胞可能表达同一个标志基因，区分它们往往需要结合其他基因的表达水平。scDAT 将整个表达谱投影为一组可学习的向量，每个向量都可以表示多个基因的表达组合。自注意力机制进一步学习这些组合在同一细胞中的相互关系。
2. **分开处理细胞分类和表达重建所需的信息。** 分类器只使用共享特征。解码器将共享特征和对应域的私有特征相加，用于重建基因表达谱。私有编码器由此可以保留与测序平台有关、对重建有用的信息。
3. **同时对齐整体分布和同类细胞。** 全局对齐通过梯度反转和域判别器减小两个域之间的分布差异。局部对齐利用源域真实标签和目标域预测的伪标签，使相同类型的细胞在共享空间中的中心相互靠近，帮助保留不同类型之间的差异。

### Transformer 编码器

![从基因表达组合向量到两层 Transformer 和细胞嵌入](docs/transformer.png)

在 PANC8 示例中，每个编码器将 **4,000 个基因**的表达值投影为 **500 个 token**，每个 token 有 100 个维度。加入一个可学习的 `[CLS]` token 后，序列长度为 501。序列经过两层 Transformer，每层包含四个注意力头。模型取最后一层的 `[CLS]` 向量作为 100 维细胞嵌入。

差异损失用于减少共享特征与私有特征的重叠。虚拟对抗训练（VAT）用于提高预测稳定性，批次核范数最大化（BNM）鼓励目标域预测保持多样性。实现见 [model.py](scdat/model.py)、[losses.py](scdat/losses.py) 和 [training.py](scdat/training.py)。

## 快速开始

在项目根目录执行以下命令。示例使用 Python 3.10 和 NVIDIA RTX A4000（16 GB）运行。完整训练建议使用支持 CUDA 的 PyTorch。

```bash
git clone https://github.com/zwj-excalibur/scDAT.git
cd scDAT
conda create -n scdat python=3.10 -y
conda activate scdat
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
python -m jupyterlab main.ipynb
```

首次运行时，使用上述环境打开 [main.ipynb](main.ipynb)，从初始化单元开始依次执行。程序使用相对于项目根目录的路径。

| 步骤 | 主要工作 |
| --- | --- |
| 1. 数据加载 | 读取压缩的 PANC8 表达矩阵，按测序平台划分源域和目标域。 |
| 2. 模型训练 | 迭代 6,000 次，每次分别取 50 个源域细胞和 50 个目标域细胞。 |
| 3. 结果导出 | 加载选定的权重，恢复细胞原始顺序，保存预测标签和共享嵌入。 |
| 4. 指标评估 | 计算目标域分类指标和两个域的联合嵌入指标。 |
| 5. 可视化 | 在同一套 UMAP 坐标上，分别按测序平台和真实细胞类型着色。 |

### 数据与模型选择

[PANC8 数据](data/panc8/) 包含 14,890 个细胞、13 种细胞类型和 5 个测序平台。仓库提供的压缩 AnnData 文件由 [SeuratData](https://github.com/satijalab/seurat-data) 中的 PANC8 数据预处理得到。

| 数据域 | 测序平台 | 细胞数 | 用途 |
| --- | --- | ---: | --- |
| 源域 | CEL-Seq、CEL-Seq2 | 3,289 | 有标签训练和模型选择 |
| 目标域 | Smart-seq2、Fluidigm C1、inDrop | 11,601 | 无标签域适应和最终评估 |

## 实验结果

以下数据来自一次本地运行。在 11,601 个目标域细胞中，scDAT 正确识别了 **11,388 个**。

| 目标域准确率 | 加权 F1 | 加权精确率 | 平衡准确率 |
| ---: | ---: | ---: | ---: |
| 98.16% | 98.16% | 98.17% | 93.75% |

| 细胞类型轮廓系数（Silhouette label） | 批次混合度（iLISI） | 等权平均值 |
| ---: | ---: | ---: |
| 0.8452 | 0.3905 | 0.6178 |

轮廓系数衡量不同细胞类型的分离程度，iLISI 衡量局部邻域中的批次混合程度。两个指标均使用全部 14,890 个细胞的共享嵌入计算。

[![PANC8 同一套 UMAP 坐标，左图按平台着色，右图按真实细胞类型着色](docs/panc8-umap.png)](docs/panc8-umap.png)

## 项目结构

```text
scDAT/
├── main.ipynb                  # PANC8 主程序
├── requirements.txt            # Python 依赖
├── progress.pyw                # 可选的 Windows 训练进度窗口
├── scdat/
│   ├── __init__.py
│   ├── model.py                # 编码器、解码器、分类器和域判别器
│   ├── losses.py               # 重建、特征对齐和正则化损失
│   ├── training.py             # PANC8 参数与训练循环
│   └── lr_schedule.py          # 学习率调度
├── data/panc8/
│   ├── panc8.h5ad              # 压缩表达矩阵和细胞元数据
│   ├── cell_labels.csv         # 细胞类型映射
│   └── batch_labels.csv        # 测序平台映射
├── docs/                       # 模型架构图和示例结果图
├── README.md                   # 英文首页
├── README.zh-CN.md             # 中文说明
└── results/                    # 运行时生成
```

### 输出文件

默认输出目录为 `results/panc8_source_train_6000/`。使用相同设置再次运行会写入同一目录。如需保留多次实验结果，可在初始化单元中修改 `out`。

| 文件 | 内容 |
| --- | --- |
| `best.pt`、`last.pt` | 选定检查点和最后一次迭代的共享编码器与分类器权重 |
| `loss.csv`、`checkpoints.csv` | 各项损失和每次选模时的源域训练准确率 |
| `predictions.csv` | 目标域细胞编号、测序平台、真实标签和预测标签 |
| `embedding.h5ad` | 全部细胞的共享嵌入及元数据 |
| `metrics.csv` | 分类指标和嵌入指标 |
| `umap.csv`、`umap.png` | 二维坐标及对应的双面板 UMAP 图 |

