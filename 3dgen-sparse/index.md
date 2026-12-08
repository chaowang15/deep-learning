---
date: 2026-12-02 11:30:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [3D Generation, 3D]
keywords: >-
  3D generation, sparse voxel, structured latent, SLAT, TRELLIS, TRELLIS.2, O-Voxel, Flexible Dual Grid, SC-VAE, sparse compression VAE, sparse residual autoencoding, space-to-channel, DC-AE, early pruning, submanifold sparse convolution, sparse convolution, 3D shifted window attention, serialization, sparse structure, rectified flow, flow matching, DiT, AdaLN-single, RoPE, DINOv2, DINOv3, multiview feature aggregation, 3D Gaussian, radiance field, FlexiCubes, PBR material, base color, metallic, roughness, opacity, cascade, 1536 resolution, Direct3D-S2, spatial sparse attention, SparseFlex, TripoSF, Sparc3D, Sparcubes, SAM 3D Objects, Direct3D-V3, Pixal3D, pixel-aligned conditioning, RePaint, 3D editing.
summary: >-
  三维生成系列的第 4 篇，讲原生 3D latent 的第二支：稀疏体素。先讲稀疏体素的基础（稀疏张量、子流形稀疏卷积、序列化和三维窗口注意力、由粗到细的剪枝、space-to-channel 打包），再用统一的“模型卡”详细拆开 TRELLIS（SLAT、多视角 DINOv2 特征、一个 latent 三种解码器、两阶段 rectified flow）和 TRELLIS.2（O-Voxel、全稀疏卷积的 SC-VAE、稀疏残差自编码、几何和 PBR 材质三阶段生成、级联到 1536³），再简要介绍 Direct3D-S2、SparseFlex、Sparc3D、SAM 3D Objects、Direct3D-V3、Pixal3D，并和 vecset 路线对比。附一个 NumPy 实验：活跃体素随分辨率怎样增长、由粗到细能省多少、token 数是怎样算出来的。
layout: note
title: "稀疏体素路线：TRELLIS 与 TRELLIS.2"
description: "Post 4 of the 3D generation series: the sparse-voxel branch of native 3D latent generation. Sparse tensors, submanifold sparse convolution, serialized window attention, coarse-to-fine pruning and space-to-channel packing; model cards for TRELLIS (SLAT, multiview DINOv2 features, one latent with Gaussian / radiance-field / mesh decoders, two-stage rectified flow) and TRELLIS.2 (O-Voxel, sparse-convolutional SC-VAE with residual autoencoding, three-stage geometry and PBR generation, cascade to 1536^3); short notes on Direct3D-S2, SparseFlex, Sparc3D, SAM 3D Objects, Direct3D-V3 and Pixal3D; a comparison with vecsets; and a NumPy experiment on active-voxel counts, pruning and token counts."
---

<style>
.g3-fig{margin:1.4em 0}
.g3-fig svg{width:100%;height:auto;display:block;max-width:820px;margin:0 auto}
.g3-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.g3-fig svg .sm{font-size:11px;fill:#667085}
.g3-fig svg .lab{font-size:12.5px;font-weight:600}
.g3-fig svg .acc{font-size:11px;fill:#2f5d8a;font-weight:600}
.g3-fig svg .red{font-size:11px;fill:#b42318}
.g3-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.g3-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 稀疏体素路线：TRELLIS 与 TRELLIS.2

上一篇讲的 vecset（见[Vecset 篇第 3.3 节](/deep-learning/3dgen-vecset/#33-去掉坐标交叉注意力)）把一个形状压成几千个不带坐标的向量，紧凑、简单，但细节受 token 数限制，也没法做局部编辑。另一条路正好相反：**让每个 token 都对应空间中的一个位置。** 具体做法是把物体放进一个三维网格，只保留表面经过的那些体素（通常只占全部体素的百分之一以下），在每个保留下来的体素上挂一个 latent 向量。这样 token 天然带有坐标，可以用卷积、窗口注意力这些依赖“邻居”的操作；分辨率可以做到 $$1024^3$$ 甚至 $$1536^3$$；想改椅子的一条腿，只要改那条腿附近的 token。

这一支的代表是微软的 TRELLIS（CVPR 2025）和 TRELLIS.2（CVPR 2026，获最佳学生论文）。TRELLIS 第一次把“稀疏体素上的结构化 latent”做成了一个通用的三维生成框架，同一个 latent 可以解码成 3D 高斯、辐射场（见[NeRF 篇第 3.1 节](/deep-learning/nerf/#31-输入和输出)）或 mesh；TRELLIS.2 换掉了几何表示，用不依赖任何场的 O-Voxel（见[从场到 mesh 篇第 7.5 节](/deep-learning/3dgen-mesh/#75-o-voxelflexible-dual-grid)）直接编码 mesh，网络改成全稀疏卷积，几何和 PBR（见[PBR 篇第 1.2 节](/deep-learning/3dgen-pbr/#12-pbr-是什么为什么是标准)）材质都在稀疏体素里生成，是目前这条线上最完整的开源实现。

这是“三维生成”系列的第 4 篇。第 3 节先讲稀疏体素的基础：稀疏张量怎样存、稀疏卷积和窗口注意力怎样算、由粗到细怎样剪枝；第 4、5 节用模型卡格式详细拆开 TRELLIS 和 TRELLIS.2；第 6 节简要介绍同一条线上的其他工作；第 7 节和 vecset 路线做对比。上一篇[《Vecset 路线：用一组向量表示三维形状》](/deep-learning/3dgen-vecset/)和第 2 篇[《从 mesh 到训练数据，再从场回到 mesh》](/deep-learning/3dgen-mesh/)是本文的直接前置。

## 参考资料

本文主要参考 TRELLIS [[1]](#ref-1) 和 TRELLIS.2 [[2]](#ref-2) 两篇论文的方法、实现和实验部分，数字对照论文正文核对过；TRELLIS 附录里的网络配置（层数、窗口大小、每个体素的高斯个数等）只读到了摘要式的转述，文中标注“附录”。TRELLIS.2 的正文读到第 4.1 节，后面的生成指标、用户研究、级联和局限来自本系列调研时的笔记。第 6 节的其他工作参考了论文摘要、官方仓库和调研笔记，没有逐节读正文。正文中用 [n] 标注具体出处，只在一处提到的论文直接在正文里给出链接。

- <a id="ref-1"></a>**[1] TRELLIS**：Jianfeng Xiang, Zelong Lv, Sicheng Xu et al. *Structured 3D Latents for Scalable and Versatile 3D Generation*. CVPR 2025. [arXiv:2412.01506](https://arxiv.org/abs/2412.01506)，[代码](https://github.com/microsoft/TRELLIS)。SLAT：稀疏体素上的局部 latent，一个 latent 三种解码器，两阶段 rectified flow。
- <a id="ref-2"></a>**[2] TRELLIS.2**：Jianfeng Xiang, Xiaoxue Chen, Sicheng Xu et al. *Native and Compact Structured Latents for 3D Generation*. CVPR 2026. [arXiv:2512.14692](https://arxiv.org/abs/2512.14692)，[代码](https://github.com/microsoft/TRELLIS.2)。O-Voxel、SC-VAE、几何和 PBR 材质的三阶段生成。
- <a id="ref-3"></a>**[3] DC-AE**：Junyu Chen, Han Cai, Junsong Chen et al. *Deep Compression Autoencoder for Efficient High-Resolution Diffusion Models*. ICLR 2025. [arXiv:2410.10733](https://arxiv.org/abs/2410.10733)。图像自编码器里的“残差自编码”：用无参数的 space-to-channel 捷径支撑很高的压缩倍数，TRELLIS.2 把它搬到了稀疏体素上。
- <a id="ref-4"></a>**[4] Direct3D-S2**：Shuang Wu, Youtian Lin, Feihu Zhang et al. *Direct3D-S2: Gigascale 3D Generation Made Easy with Spatial Sparse Attention*. 2025. [arXiv:2505.17412](https://arxiv.org/abs/2505.17412)。稀疏 SDF 的 VAE 和空间稀疏注意力（SSA）。
- <a id="ref-5"></a>**[5] SparseFlex / TripoSF**：Xianglong He, Zi-Xin Zou, Chia-Hao Chen et al. *SparseFlex: High-Resolution and Arbitrary-Topology 3D Shape Modeling*. 2025. [arXiv:2503.21732](https://arxiv.org/abs/2503.21732)。稀疏化的 FlexiCubes，只用渲染损失，能表示开放曲面。
- <a id="ref-6"></a>**[6] Sparc3D**：Zhihao Li, Yufei Wang, Heliang Zheng et al. *Sparc3D: Sparse Representation and Construction for High-Resolution 3D Shapes Modeling*. 2025. [arXiv:2505.14521](https://arxiv.org/abs/2505.14521)。Sparcubes 和全稀疏卷积的 VAE。
- <a id="ref-7"></a>**[7] SAM 3D Objects**：SAM 3D Team（Meta）. *SAM 3D: 3Dfy Anything in Images*. 2025. [arXiv:2511.16624](https://arxiv.org/abs/2511.16624)，[代码](https://github.com/facebookresearch/sam-3d-objects)。在 TRELLIS 两阶段框架上同时预测物体的姿态和场景布局。
- <a id="ref-8"></a>**[8] Direct3D-V3**：Shuang Wu, Jiachen Qian, Youtian Lin et al. *Direct3D-V3: Latent-Free Diffusion Transformers in the Native Voxel Domain*. SIGGRAPH Asia 2026. [arXiv:2611.26511](https://arxiv.org/abs/2611.26511)，[代码](https://github.com/DreamTechAI/Direct3D-V3)。不用 VAE，直接在 TSDF 体素上做 flow matching。
- <a id="ref-9"></a>**[9] Pixal3D**：Dong-Yang Li, Wang Zhao, Yuxin Chen et al. *Pixal3D: Pixel-Aligned 3D Generation from Images*. SIGGRAPH 2026. [arXiv:2605.10922](https://arxiv.org/abs/2605.10922)，[代码](https://github.com/tencentarc/pixal3d)。把图像特征沿像素射线反投影到三维，代替交叉注意力。
- <a id="ref-10"></a>**[10] 子流形稀疏卷积**：Benjamin Graham, Martin Engelcke, Laurens van der Maaten. *3D Semantic Segmentation with Submanifold Sparse Convolutional Networks*. CVPR 2018. [arXiv:1711.10275](https://arxiv.org/abs/1711.10275)。只在已有的活跃位置上输出的稀疏卷积，稀疏体素网络的基本算子。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 为什么让 token 带位置；稀疏体素有多稀疏；先生成结构、再生成 latent |
| [2](#2-符号约定) | 符号约定 | 分辨率、活跃体素、latent、下采样倍数的记号 |
| [3](#3-稀疏体素的基础) | 稀疏体素的基础 | 稀疏张量；子流形稀疏卷积；序列化和三维窗口注意力；由粗到细的剪枝；space-to-channel |
| [4](#4-trellis) | TRELLIS | SLAT；多视角 DINOv2 特征；稀疏 Transformer VAE；高斯、辐射场、mesh 三种解码器；两阶段生成；数据、结果和编辑；模型卡 |
| [5](#5-trellis2) | TRELLIS.2 | 三个改动；O-Voxel 和材质；SC-VAE 的残差自编码和提前剪枝；三阶段生成；级联到 1536³；模型卡 |
| [6](#6-同一条线上的其他工作) | 其他工作 | Direct3D-S2、SparseFlex、Sparc3D、SAM 3D Objects、Direct3D-V3、Pixal3D |
| [7](#7-和-vecset-对比) | 和 vecset 对比 | token、阶段、编辑、开放曲面、速度 |
| [8](#8-实验稀疏体素有多稀疏) | 实验 | 活跃体素随分辨率的增长；剪枝省多少；token 数怎么算 |
| [9–11](#9-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **体素、八叉树和三线性插值**：见[Triplane 篇第 3.1 节](/deep-learning/triplane/#31-三线性插值)和[第 10.2 节](/deep-learning/triplane/#102-稀疏体素和八叉树)。
- **3D 高斯和辐射场**：TRELLIS 的两种解码器输出 3D 高斯（见 [3DGS 篇](/deep-learning/3dgs/)）和辐射场（见 [NeRF 篇](/deep-learning/nerf/)），辐射场用的 CP 分解见[Triplane 篇](/deep-learning/triplane/)。
- **FlexiCubes 和 O-Voxel**：TRELLIS 的 mesh 解码器输出 FlexiCubes 参数（见[从场到 mesh 篇第 5.7 节](/deep-learning/3dgen-mesh/#57-flexicubes)），TRELLIS.2 的几何是 O-Voxel（见[从场到 mesh 篇第 7.5 节](/deep-learning/3dgen-mesh/#75-o-voxelflexible-dual-grid)）。
- **vecset 和 latent 生成**：VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）、KL 瓶颈、DiT、rectified flow、DINOv2（见[ViT 与 CLIP 篇第 6.4 节](/deep-learning/vit-clip/#64-dinov2通用的冻结特征)）条件在[Vecset 篇](/deep-learning/3dgen-vecset/)第 4、5 节讲过，本文不再重复。
- **DiT 的 adaLN 和 RoPE**：见[DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)和 [Llama 篇](/deep-learning/gpt2-to-llama/)。

## 1. 背景

本节介绍后文用到的基础知识和基本概念：为什么要让 latent 带上位置，稀疏体素到底有多稀疏，以及“先生成结构、再生成 latent”的两阶段思路。这一章不做推导。

### 1.1 为什么让 token 带位置

[Vecset 篇第 7.2 节](/deep-learning/3dgen-vecset/#72-没有位置的代价)列出了 vecset 的几个局限：不能局部编辑、图像条件不能像素对齐、用不上位置编码（见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）、不好由粗到细。它们都来自同一个原因：token 和空间没有固定的对应关系。

最直接的办法是回到网格：把物体放进一个 $$n^3$$ 的网格，每个格子一个 token。图像 latent 就是这样做的，二维的 $$64 \times 64$$ 有 4096 个 token。但三维的 $$64^3$$ 有 26 万个 token，DiT 处理不了，而且绝大多数格子是空的：物体只占表面那一层。

稀疏体素的办法是**只保留表面经过的格子**。这些格子叫作**活跃体素**（active voxel），每个活跃体素存一个坐标和一个特征向量。没有表面的格子不存、不算。这样 token 仍然有确定的位置，数量却只和表面积成正比。

### 1.2 稀疏体素有多稀疏

表面是二维的，所以活跃体素的个数大约和 $$n^2$$ 成正比，而稠密网格是 $$n^3$$：分辨率越高，稀疏的优势越大。本文第 8 节的实验数了几个简单形状的活跃体素：半径 0.8 的球（物体归一化到 $$[-1, 1]^3$$）在 $$64^3$$ 下有约 1.4 万个活跃体素，占全部体素的 5.4%；在 $$1024^3$$ 下约 365 万个，只占 0.34%。TRELLIS 论文报告，在 $$64^3$$ 的网格里平均约有 2 万个活跃体素 [[1]](#ref-1)，和这个量级一致。

365 万个 token 仍然太多。所以稀疏体素模型都要在稀疏的基础上再压缩：TRELLIS 只用 $$64^3$$ 的粗网格，靠解码器在每个体素内部恢复细节；TRELLIS.2 在 $$1024^3$$ 的体素上用稀疏卷积下采样 16 倍，得到 $$64^3$$ 网格上约 9600 个 token [[2]](#ref-2)。第 8 节会算一遍这些数字是怎样来的。

### 1.3 先生成结构，再生成 latent

vecset 生成的是一个固定大小的张量（$$M \times C_0$$），用一个扩散模型就够了。稀疏体素不一样：**哪些体素活跃**本身就是形状的一部分，而且每个形状的活跃体素个数都不同。扩散模型不擅长生成“个数和位置都不固定的集合”，所以稀疏体素的生成都分成两步：

1. **生成稀疏结构**：先生成一个低分辨率的稠密占据网格（比如 $$64^3$$ 的 0/1，见[Triplane 篇第 4.6 节](/deep-learning/triplane/#46-实用细节)），决定哪些体素活跃。这一步的输出大小固定，可以用普通的扩散或 flow 模型。
2. **生成局部 latent**：结构固定后，在每个活跃体素上生成 latent 向量。这一步的输入、输出 token 数都由第 1 步决定。

TRELLIS.2 把第 2 步再拆成几何和材质两步，一共三个模型。这种分阶段的做法带来一个额外的好处：每一步都可以单独替换或复用。比如固定结构只重跑第 2 步，就能得到同一个形状的不同细节；只跑材质那一步，就是一个给现有 mesh 贴图的模型。

### 1.4 本文怎么读

第 3 节的基础算子（稀疏卷积、窗口注意力、剪枝、打包）在第 4、5 节会反复出现，先读第 3 节会轻松很多。TRELLIS 和 TRELLIS.2 各自有一张模型卡（格式同[Vecset 篇第 1.4 节](/deep-learning/3dgen-vecset/#14-模型卡怎么读)），放在各自小节的末尾。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$n$$ | 体素网格每个方向的格子数（分辨率） | `n` | |
| $$h = 2/n$$ | 体素边长（物体在 $$[-1, 1]^3$$ 里） | `h` | |
| $$p_i \in \{0, \dots, n-1\}^3$$ | 第 $$i$$ 个活跃体素的整数坐标 | `idx` | `(L, 3)` |
| $$L$$ | 活跃体素的个数（token 数） | `L` | |
| $$\mathbf z_i \in \mathbb R^{C}$$ | 第 $$i$$ 个体素上的 latent | `feat` | `(L, C)` |
| $$\{(\mathbf z_i, p_i)\}_{i=1}^{L}$$ | 一个形状的结构化 latent（SLAT） | | |
| $$f$$ | 空间下采样倍数（TRELLIS.2 是 16） | | |
| $$O \in \{0, 1\}^{n^3}$$ | 稀疏结构（占据网格） | | `(n, n, n)` |
| $$v_i$$；$$\delta_i$$；$$\gamma_i$$ | O-Voxel 的对偶顶点、边相交标志、切分权重 | | `(3,)`、`(3,)`、`()` |
| $$\rho \in \{0, 1\}^8$$ | 上采样时 8 个子体素是否活跃的掩码 | | `(L, 8)` |

几点说明：

- **分辨率的两种说法。** 论文里说“$$1024^3$$ 的资产”时，指的是几何（O-Voxel）的分辨率；说“$$64^3$$ 的 latent”时，指的是下采样后 token 所在网格的分辨率。两者差一个下采样倍数 $$f$$。
- **活跃体素和 token。** 本文里一个活跃体素上的一个 latent 向量就是一个 token。TRELLIS 的生成模型内部还会把 $$2^3$$ 个相邻 token 打包成一个（第 4.6 节），这时会特别说明。
- **SDF（见[从场到 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)）的符号**同前两篇：里面为负、外面为正。

## 3. 稀疏体素的基础

### 3.1 稀疏张量：坐标加特征

稠密的三维特征是一个 `(n, n, n, C)` 的数组。稀疏的版本只存活跃的位置，用两个数组：

- `coords`：`(L, 3)` 的整数，每行是一个活跃体素的坐标；
- `feats`：`(L, C)` 的浮点数，每行是对应体素的特征。

再加一个从坐标到行号的哈希表，就能快速查询“某个位置是否活跃、特征在哪一行”。批处理时，`coords` 再多一列 batch 编号。主流的稀疏卷积库（MinkowskiEngine、spconv、torchsparse，以及 TRELLIS.2 自己用 Triton 写的实现 [[2]](#ref-2)）都是这种格式。

要注意，稀疏张量里每个体素的特征是 $$C$$ 维，**没有特征的位置不等于特征为 0 的位置**：前者根本不存在，卷积不会在那里产生输出；后者是一个活跃体素，只是特征恰好为零。

### 3.2 子流形稀疏卷积

普通的三维卷积在每个位置把 $$3^3 = 27$$ 个邻居的特征加权求和。直接用到稀疏张量上有一个问题：一个活跃体素的 27 个邻居里，只要有一个活跃，这个位置就会有非零输出，于是每做一层卷积，活跃区域就向外“膨胀”一圈，几层之后就不稀疏了。

**子流形稀疏卷积**（submanifold sparse convolution）[[10]](#ref-10) 的规则是：**只在输入已经活跃的位置计算输出**，邻居里不活跃的直接跳过。

<span id="eq-1"></span>

$$
\mathbf y_i = \sum_{\Delta \in \{-1, 0, 1\}^3,\ p_i + \Delta \text{ 活跃}} W_\Delta\, \mathbf x_{j(p_i + \Delta)} \tag{1}
$$

其中 $$j(\cdot)$$ 是查哈希表得到的行号，$$W_\Delta$$ 是对应偏移的权重矩阵。输出的活跃位置和输入完全相同，稀疏模式在整个网络里保持不变（“子流形”指的就是表面这个二维流形）。计算量和活跃体素的个数成正比，和 $$n^3$$ 无关。

改变分辨率要用另外两种稀疏卷积：

- **下采样**：步长为 2 的稀疏卷积。一个父体素只要有一个子体素活跃，它就活跃；它的特征由活跃的子体素卷积得到。
- **上采样**：转置稀疏卷积，或者“先复制、再卷积”。关键问题是：父体素的 8 个子体素里，哪些应该活跃？第 3.4 节讲。

### 3.3 稀疏 Transformer：序列化和窗口注意力

另一种处理稀疏体素的办法是把它当成 token 序列，用 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）。$$L$$ 个活跃体素按某种顺序排成一列（序列化），每个 token 的输入是特征加上由坐标算出的正弦位置编码。

全局注意力的计算量是 $$O(L^2)$$，$$L$$ 在两万左右时已经很重。TRELLIS 的稀疏 VAE 用的是**三维移位窗口注意力**（3D shifted window attention，和图像里的 Swin Transformer 相同的思路）：把空间分成固定大小的窗口，只在窗口内做注意力；相邻两层的窗口错开半个窗口，让信息能跨窗口传递。TRELLIS 的附录里，$$64^3$$ 的空间分成 $$8^3$$ 的窗口，移位层错开 $$(4, 4, 4)$$ [[1]](#ref-1)。稀疏时，每个窗口里的 token 数不同，实现上要按窗口分组、变长计算。

| | 子流形稀疏卷积 | 稀疏窗口注意力 |
|---|---|---|
| 感受野 | 每层 $$3^3$$，靠堆叠扩大 | 每层一个窗口（如 $$8^3$$） |
| 计算量 | $$O(L \cdot 27 \cdot C^2)$$ | $$O(L \cdot w \cdot C)$$，$$w$$ 是窗口内 token 数 |
| 位置信息 | 卷积本身就有（$$W_\Delta$$ 依赖偏移） | 要加位置编码 |
| 用在哪里 | TRELLIS 的 mesh 解码器上采样、TRELLIS.2 的整个 VAE、Sparc3D | TRELLIS 的 VAE |

### 3.4 由粗到细：剪枝式上采样

解码器要从 $$64^3$$ 的 latent 恢复到 $$256^3$$ 或 $$1024^3$$ 的几何。每上采样一次（分辨率乘 2），一个父体素分裂成 8 个子体素。如果 8 个全部保留，几级之后体素数会爆炸；而真正被表面穿过的通常只有一半左右（第 8 节的实验：球、圆环、薄片在各级都是 48%–52%）。

所以上采样时要**剪枝**：网络为每个父体素预测一个 8 维的掩码 $$\rho \in \{0, 1\}^8$$，只保留被预测为活跃的子体素，再继续往下算。训练时，掩码用真实的子体素占据情况监督（二元交叉熵）。TRELLIS.2 把这一步叫作提前剪枝（early pruning）：先剪枝、再上采样，被剪掉的子体素根本不参与计算 [[2]](#ref-2)。上一篇讲过的稀疏表面提取（见[从场到 mesh 篇第 7.2 节](/deep-learning/3dgen-mesh/#72-由粗到细的查询)）也是同一个思路。

### 3.5 space-to-channel：把空间换成通道

最后一个基本操作和剪枝相反，是把分辨率降下来。**space-to-channel**（空间到通道）不做任何计算，只是重排：把每个父体素的 8 个子体素的特征（每个 $$C$$ 维）按固定顺序拼成一个 $$8C$$ 维的向量，缺失的子体素填 0。分辨率减半，通道变成 8 倍，信息一点没丢。逆操作 channel-to-space 把 $$8C$$ 维拆回 8 个子体素。

它有两个用途：

1. **缩短序列**：TRELLIS 的第二阶段生成模型先把 $$2^3$$ 的邻域打包成一个 token，序列长度大约变成四分之一，再进 Transformer（第 4.6 节）。
2. **做无参数的捷径**：TRELLIS.2 的 VAE 在每次下采样时，除了卷积分支，还有一条“space-to-channel 再分组平均”的捷径（第 5.3 节），这是从图像自编码器（见[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)） DC-AE [[3]](#ref-3) 借来的。

第 8 节的实验验证了 space-to-channel 是无损的：圆环在 $$64^3$$ 下的 7664 个活跃体素打包成 1896 个 token，再拆回去，坐标和特征完全一致。


## 4. TRELLIS

TRELLIS [[1]](#ref-1) 的目标是一个“通用”的三维 latent：同时编码几何和外观，可以解码成不同的三维表示，用同一套生成模型做图生三维和文生三维。

### 4.1 SLAT：稀疏体素上的结构化 latent

TRELLIS 把一个三维资产表示成**结构化 latent**（structured latent，SLAT）：

<span id="eq-2"></span>

$$
\mathbf z = \{(\mathbf z_i, p_i)\}_{i=1}^{L}, \qquad \mathbf z_i \in \mathbb R^{C},\ \ p_i \in \{0, \dots, N-1\}^3 \tag{2}
$$

$$p_i$$ 是和物体表面相交的体素的坐标，$$\mathbf z_i$$ 是挂在这个体素上的局部 latent。默认 $$N = 64$$，平均每个物体约 2 万个活跃体素 [[1]](#ref-1)。论文的消融里，$$64^3$$ 加 8 通道的重建 PSNR 是 32.74，而 $$32^3$$ 即使用 64 通道也只有 31.85（16 通道 31.64，32 通道 31.80）[[1]](#ref-1)，所以默认取 $$64^3 \times 8$$。

和 vecset 的结论（[Vecset 篇第 4.4 节](/deep-learning/3dgen-vecset/#44-kl-瓶颈)）一样：**容量主要靠 token 数，通道数不必大。** 不同的是，这里的 token 数由空间分辨率决定。

和 vecset 相比，SLAT 有两点本质不同：

- **每个 latent 只管自己那一小块。** 一个体素边长是包围盒的 1/64，latent 描述的是这个小立方体里的几何和外观。局部的信息局部存储。
- **结构本身是 latent 的一部分。** “哪些体素活跃”已经大致勾勒出形状（$$64^3$$ 下误差不超过一个体素），latent 只需要补充体素内部的细节。

### 4.2 编码：多视角 DINOv2 特征

SLAT 的编码器输入不是点云，而是**图像特征**。做法分三步 [[1]](#ref-1)：

1. 从球面上随机采样的相机位置渲染这个资产的多张图像（数据准备阶段每个资产渲染 150 张）；
2. 用预训练的 DINOv2（见[Vecset 篇第 5.5 节](/deep-learning/3dgen-vecset/#55-图像条件dinov2-和-clip)）提取每张图的特征图；
3. 把每个活跃体素的中心投影到各张特征图上，取出对应位置的特征，在所有视角上求平均，得到这个体素的输入特征 $$\mathbf f_i$$。

<figure class="g3-fig">
<svg viewBox="0 0 820 230" role="img" aria-label="TRELLIS 的编码和解码">
  <rect x="10" y="20" width="120" height="60" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="70" y="45" text-anchor="middle" class="lab">多视角渲染</text>
  <text x="70" y="63" text-anchor="middle" class="sm">每个资产 150 张</text>
  <rect x="155" y="20" width="120" height="60" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="215" y="45" text-anchor="middle" class="lab">DINOv2</text>
  <text x="215" y="63" text-anchor="middle" class="sm">每张图的特征图</text>
  <rect x="300" y="20" width="150" height="60" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="375" y="45" text-anchor="middle" class="lab">投影并平均</text>
  <text x="375" y="63" text-anchor="middle" class="sm">64³ 活跃体素的特征 f_i</text>
  <rect x="475" y="20" width="150" height="60" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="550" y="45" text-anchor="middle" class="lab">稀疏 Transformer</text>
  <text x="550" y="63" text-anchor="middle" class="sm">窗口注意力 + KL</text>
  <rect x="650" y="20" width="160" height="60" rx="8" fill="#f3eefb" stroke="#6b46c1"/>
  <text x="730" y="45" text-anchor="middle" class="lab">SLAT</text>
  <text x="730" y="63" text-anchor="middle" class="sm">约 2 万个 (z_i, p_i)，C = 8</text>
  <line x1="130" y1="50" x2="153" y2="50" stroke="#667085" marker-end="url(#ar2)"/>
  <line x1="275" y1="50" x2="298" y2="50" stroke="#667085" marker-end="url(#ar2)"/>
  <line x1="450" y1="50" x2="473" y2="50" stroke="#667085" marker-end="url(#ar2)"/>
  <line x1="625" y1="50" x2="648" y2="50" stroke="#667085" marker-end="url(#ar2)"/>
  <rect x="80" y="140" width="200" height="66" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="180" y="164" text-anchor="middle" class="lab">3D 高斯解码器</text>
  <text x="180" y="182" text-anchor="middle" class="sm">每个体素若干个高斯</text>
  <text x="180" y="198" text-anchor="middle" class="sm">和编码器一起训练</text>
  <rect x="310" y="140" width="200" height="66" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="410" y="164" text-anchor="middle" class="lab">辐射场解码器</text>
  <text x="410" y="182" text-anchor="middle" class="sm">每个体素一个 CP 分解的</text>
  <text x="410" y="198" text-anchor="middle" class="sm">局部体积（冻结编码器）</text>
  <rect x="540" y="140" width="200" height="66" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="640" y="164" text-anchor="middle" class="lab">mesh 解码器</text>
  <text x="640" y="182" text-anchor="middle" class="sm">上采样到 256³，FlexiCubes</text>
  <text x="640" y="198" text-anchor="middle" class="sm">（冻结编码器）</text>
  <path d="M730 80 C730 115 180 110 180 138" fill="none" stroke="#667085" marker-end="url(#ar2)"/>
  <path d="M730 80 C730 115 410 110 410 138" fill="none" stroke="#667085" marker-end="url(#ar2)"/>
  <path d="M730 80 C730 115 640 110 640 138" fill="none" stroke="#667085" marker-end="url(#ar2)"/>
  <defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#667085"/></marker></defs>
</svg>
<figcaption>图 1：TRELLIS 的编码和解码。多视角 DINOv2 特征投影到 64³ 的活跃体素上求平均，稀疏 Transformer 编码成 SLAT；同一个 SLAT 可以由三种解码器解成 3D 高斯、辐射场或 mesh。</figcaption>
</figure>

为什么不像 vecset 那样直接读点云？因为 TRELLIS 要同时编码外观（颜色、材质的视觉效果），而外观最直接的来源就是渲染图。DINOv2 的特征既包含局部的几何结构，也包含颜色和纹理，平均到体素上，就得到一个兼顾几何和外观的输入。代价是编码依赖渲染：没有贴图的模型、内部结构（从外面看不见的部分）都编码不进去。TRELLIS.2 改掉的第一件事就是这个（第 5.1 节）。

### 4.3 稀疏 VAE

编码器和解码器都是稀疏 Transformer，结构相同：活跃体素序列化，加上由坐标算出的正弦位置编码，经过若干个三维移位窗口注意力 block（第 3.3 节）[[1]](#ref-1)。根据附录，编码器和解码器各 12 层，宽 768，12 个头，Q 和 K 做 RMSNorm（见[Llama 篇第 4 节](/deep-learning/gpt2-to-llama/#4-rmsnorm)）；编码器约 86M 参数 [[1]](#ref-1)。编码器输出每个体素的均值和方差，经过 KL 正则（和 LDM 一样，见[LDM 篇第 5.2 节](/deep-learning/latent-diffusion/#52-两种正则kl-reg-和-vq-reg)）得到 8 维的 $$\mathbf z_i$$。

和 vecset VAE 最大的区别在于，这个 VAE **没有“压缩 token 数”这一步**：编码前有 $$L$$ 个活跃体素，编码后还是 $$L$$ 个 latent，位置一一对应。压缩只发生在通道上（DINOv2 的上千维特征压到 8 维），以及“只保留 $$64^3$$ 的粗分辨率”这一点上。

### 4.4 一个 latent，三种解码器

TRELLIS 的一个特点是同一个 SLAT 可以解码成三种表示，三个解码器共用 Transformer 主干，只是输出层不同 [[1]](#ref-1)：

**3D 高斯**（见 [3DGS 篇](/deep-learning/3dgs/)）。每个体素的 latent 解码出 $$K$$ 个高斯（附录写 $$K = 32$$），每个高斯有位置偏移 $$o$$、颜色、尺度、不透明度、旋转。位置写成

<span id="eq-3"></span>

$$
x = p_i + \tanh(o) \tag{3}
$$

$$\tanh$$ 把偏移限制在 $$(-1, 1)$$ 个体素以内，每个高斯只能待在自己的体素附近，保证了 latent 的局部性。损失是渲染图和真实图之间的 L1、D-SSIM 和 LPIPS。

**辐射场**（见 [NeRF 篇](/deep-learning/nerf/)）。每个体素输出一个 $$8^3$$ 的局部辐射场，用 CP 分解（见[Triplane 篇](/deep-learning/triplane/)）表示：三个方向各 16 个 8 维向量（秩 16）加上颜色因子。渲染时在体素内三线性插值，损失和高斯解码器类似。

**mesh**。两层稀疏卷积上采样，把 $$64^3$$ 提高到 $$256^3$$（每个 latent 负责 $$4^3 = 64$$ 个小格子）；每个小格子输出 FlexiCubes 的参数：8 个角点的 SDF 值和 45 维的权重（插值、顶点、切分权重和形变，见[从场到 mesh 篇第 5.7 节](/deep-learning/3dgen-mesh/#57-flexicubes)），再用 FlexiCubes 取零等值面。监督只有渲染：渲染出的深度图和法线图与真实的 L1 损失（附录里还有颜色和 TSDF 的正则项）。

训练方式上，编码器和高斯解码器一起端到端训练；训好之后**冻结编码器**，辐射场和 mesh 解码器从头单独训练 [[1]](#ref-1)。冻结编码器之后，另外两种解码器仍然能重建得很好，说明 SLAT 里确实包含了足够的几何和外观信息，而不只是“适合高斯的信息”。

**重建对比**（Toys4K，论文表 1）[[1]](#ref-1)：

| 方法 | 外观 PSNR ↑ | 外观 LPIPS ↓ | CD ↓ | F-score ↑ | 法线 PSNR ↑ | 法线 LPIPS ↓ |
|---|---|---|---|---|---|---|
| LN3Diff | 26.44 | 0.076 | 0.0299 | 0.9649 | 27.10 | 0.094 |
| 3DTopia-XL | 25.34 | 0.074 | 0.0128 | 0.9939 | 31.87 | 0.080 |
| CLAY | — | — | 0.0124 | 0.9976 | 35.35 | 0.035 |
| TRELLIS | 32.74（高斯）/ 32.19（辐射场） | 0.025 / 0.029 | 0.0083 | 0.9999 | 36.11 | 0.024 |

TRELLIS 在几何上也超过了专门做几何的 CLAY（vecset），外观上超过 LN3Diff、3DTopia-XL 6 dB 以上。

**导出 mesh 资产。** 实际交付的 GLB 文件要“几何来自 mesh 解码器、外观来自高斯解码器”：开源代码里，先用 mesh 解码器得到几何，再把高斯渲染出的多视角图像烘焙（见[多视角贴图篇第 3.3 节](/deep-learning/3dgen-texture-mv/#33-反投影从图像写回贴图)）到 mesh 的 UV（见[多视角贴图篇第 3.1 节](/deep-learning/3dgen-texture-mv/#31-uv-展开和接缝)）贴图上。论文正文没有描述这一步。这种烘焙是 TRELLIS 外观质量损失的一个来源，也是 TRELLIS.2 要直接生成 PBR 材质的原因之一。

### 4.5 第一阶段：生成稀疏结构

生成分两步（第 1.3 节）。第一步生成“哪些体素活跃”，即一个 $$64^3$$ 的二值网格 $$O$$。

直接对 26 万个 0/1 做扩散不划算，TRELLIS 先用一个三维卷积 VAE 把它压缩（附录：压到 $$16^3 \times 8$$，解码当作二分类，用 Dice 损失），论文称这个压缩“几乎无损”[[1]](#ref-1)。生成模型 $$G_S$$ 是一个普通的（稠密）Transformer：$$16^3 = 4096$$ 个 token 加位置编码，时间步通过 adaLN 和门控注入（见[DiT 篇第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)），条件通过交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）注入。

这一步的输出解码成 $$64^3$$ 的占据网格，其中的 1 就是第二步要填 latent 的位置。

### 4.6 第二阶段：生成局部 latent

第二步的生成模型 $$G_L$$ 在固定的稀疏结构上生成每个体素的 $$\mathbf z_i$$ [[1]](#ref-1)。约 2 万个 token 对 Transformer 来说仍然太长，所以 $$G_L$$ 的结构是：

1. **稀疏卷积下采样**：把 $$2^3$$ 邻域里的 latent 打包成一个 token，序列长度变成约四分之一（第 3.5 节、第 8 节）；
2. 若干个 Transformer block，时间步用 adaLN 加门控调制，条件用交叉注意力；
3. **稀疏卷积上采样**回原来的分辨率，和下采样之间有跳连。

整体像一个“稀疏的 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)），中间是 Transformer”。条件编码器：图像用 DINOv2，文本用 CLIP（见[ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）。

两个阶段都用 rectified flow 训练（论文写作 $$x(t) = (1-t)x_0 + t\epsilon$$，和[Vecset 篇](/deep-learning/3dgen-vecset/#54-训练目标)的约定方向相反），时间步用 logit-normal 采样（附录）。推理用 50 步、CFG（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）强度 3，训练时以 0.1 的概率丢掉条件 [[1]](#ref-1)。论文的消融里，两个阶段把扩散换成 rectified flow 都有提升（第一阶段 FD$$_{\text{dinov2}}$$ 132.71 → 113.42，第二阶段 100.88 → 95.97，训练集上测）[[1]](#ref-1)。

### 4.7 数据、规模和结果

**数据**：约 50 万个资产，来自 Objaverse（见[三维生成全景篇第 7.1 节](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗)）-XL（Sketchfab 和 GitHub 两部分）、ABO、3D-FUTURE 和 HSSD，按美学评分筛选；文本描述由 GPT-4o 生成，并总结成不同长度；图像条件用不同的视场角渲染，作为增强 [[1]](#ref-1)。这个数据集后来以 TRELLIS-500K 的名字公开，TRELLIS.2 也在用。

**规模**：三个规模 342M、1.1B、2B（两个生成模型合计）。最大的版本在 64 张 A100（40G）上，batch 256，训练 40 万步 [[1]](#ref-1)。生成一个资产约 10 秒。开源的图生三维模型是 1.2B 的 large 版本。

**生成结果**（Toys4K，图生三维）[[1]](#ref-1)：TRELLIS-L 的 FD$$_{\text{dinov2}}$$ 是 67.21，最好的基线 InstantMesh 是 264.36；点云特征的 FD 是 2.03 对 9.63。用户研究（104 人）里，图生三维有 94.5% 的比较选了 TRELLIS，文生三维是 67.1%。

**规模的作用**（文生三维，Toys4K 上的 FD$$_{\text{dinov2}}$$）：B 265.26，L 238.60，XL 237.48 [[1]](#ref-1)。从 B 到 L 提升明显，从 L 到 XL 在测试集上几乎不变（训练集上仍在下降）。

### 4.8 编辑

结构化 latent 的一个直接好处是可以做局部编辑，而且不需要额外训练 [[1]](#ref-1)：

- **细节变体**：固定第一阶段的稀疏结构，换一个文本条件重跑第二阶段。形状的大轮廓不变，表面细节和外观按新的描述变化。
- **区域编辑**：指定一个包围盒，把 RePaint（一种用扩散模型做补全的方法：每一步把已知区域替换成加噪的原内容，只让未知区域自由生成）的思路用到两个阶段上，只重新生成包围盒内的结构和 latent，外面保持不变。可以做增加、删除、替换部件。

这两种编辑在 vecset 里很难做：vecset 的 token 和空间没有对应关系，没法“只重新生成某个区域的 token”。

### 4.9 模型卡：TRELLIS

| 项 | 内容 |
|---|---|
| **输入** | VAE：多视角渲染图的 DINOv2 特征，投影平均到 $$64^3$$ 的活跃体素上。生成：图像（DINOv2）或文本（CLIP），交叉注意力 |
| **3D 表示** | SLAT：$$64^3$$ 网格上平均约 2 万个活跃体素，每个 8 维 latent；几何和外观在同一个 latent 里 |
| **网络结构** | VAE：稀疏 Transformer，三维移位窗口注意力（附录：12 层，宽 768）。解码器：3D 高斯、辐射场、mesh（FlexiCubes，$$256^3$$）三种。生成：$$G_S$$ 是稠密 Transformer（$$16^3$$ token），$$G_L$$ 是“稀疏卷积下采样 + Transformer + 上采样 + 跳连” |
| **训练数据** | 约 50 万个资产（Objaverse-XL、ABO、3D-FUTURE、HSSD），按美学分筛选，GPT-4o 标注，不做封闭化 |
| **训练** | rectified flow，logit-normal 时间采样；最大版本 64 张 A100、batch 256、40 万步 |
| **推理步骤** | 图像 → DINOv2 → $$G_S$$ 生成 $$16^3$$ latent → 解码出 $$64^3$$ 结构 → $$G_L$$ 生成 SLAT（各 50 步，CFG 3）→ 解码成高斯和 mesh → 高斯外观烘焙到 mesh 贴图 |
| **输出** | 3D 高斯、辐射场，或带贴图（RGB，非 PBR）的 mesh；约 10 秒 |
| **开源** | 代码和权重开源，MIT 协议（修改过的 FlexiCubes 子模块用 NVIDIA 的协议） |

- 稀疏体素路线的第一个通用框架：同一个 latent 解码成多种表示，同一套模型做图生和文生，还能免训练编辑。
- 几何最终仍然经过 FlexiCubes 的 SDF 等值面，结果封闭，开放曲面会被加厚；外观是 RGB，光照烘焙在颜色里。
- 编码依赖多视角渲染，内部结构编码不进去。

## 5. TRELLIS.2

### 5.1 相对 TRELLIS 的三个改动

TRELLIS.2 [[2]](#ref-2) 保留了“稀疏体素 + 结构化 latent + 分阶段生成”的框架，改了三件事：

1. **latent 从原生三维数据编码。** 不再渲染图像、提取 DINOv2 特征，而是直接把 mesh 转成 O-Voxel，用 VAE 编码 O-Voxel。不依赖渲染，内部结构也能编码。
2. **几何不再经过场。** 用 O-Voxel 代替 FlexiCubes 的 SDF：对偶顶点和边相交标志直接从 mesh 算出来，能表示开放曲面、非流形结构和封闭的内部结构。
3. **外观从 RGB 换成 PBR，并且直接在三维里生成。** 每个体素存 base color（见[PBR 篇第 3.6 节](/deep-learning/3dgen-pbr/#36-金属度-粗糙度工作流)）、metallic、roughness、opacity，生成后不需要任何和视角相关的烘焙。

另外，网络从稀疏 Transformer 换成了全稀疏卷积的 VAE，生成模型换成了更“朴素”的 DiT，分辨率从 $$64^3$$（几何经解码器到 $$256^3$$）提高到 $$1024^3$$，再级联到 $$1536^3$$。

### 5.2 O-Voxel：几何加材质

O-Voxel 的几何部分（Flexible Dual Grid）在[从场到 mesh 篇第 7.5 节](/deep-learning/3dgen-mesh/#75-o-voxelflexible-dual-grid)详细讲过，这里只回顾要点 [[2]](#ref-2)。O-Voxel 是活跃体素上的一组元组 $$\{(\mathbf f^{\text{shape}}_i, \mathbf f^{\text{mat}}_i, p_i)\}$$：

- **几何** $$\mathbf f^{\text{shape}}_i$$：体素内的一个对偶顶点 $$v_i \in [0, 1]^3$$（相对体素的坐标）；3 个边相交标志 $$\delta_i \in \{0, 1\}^3$$，表示从体素最小角点出发的 X、Y、Z 三条边是否和表面相交（其余 9 条边存在相邻体素里）；一个切分权重 $$\gamma_i > 0$$，决定四边形切成两个三角形的方式。
- **材质** $$\mathbf f^{\text{mat}}_i$$：6 个通道，base color（3）、metallic、roughness、opacity，都在 $$[0, 1]$$ 里。

**mesh 到 O-Voxel**：找出和 mesh 相交的体素边，把边周围的体素标为活跃；用三角形解析地求出交点和法线；每个活跃体素解一个 QEF（见[从场到 mesh 篇第 5.4 节](/deep-learning/3dgen-mesh/#54-dual-contouring-和-qef)）得到对偶顶点。QEF 在 Dual Contouring（见[从场到 mesh 篇第 5.4 节](/deep-learning/3dgen-mesh/#54-dual-contouring-和-qef)）的平面距离项之外，加了“到 mesh 边界边的距离”一项（让开放曲面的边缘落在正确的位置）和“到交点均值的距离”的正则项。整个过程不需要 SDF、泛洪填充或优化，单个 CPU 上几秒完成 [[2]](#ref-2)。

**O-Voxel 到 mesh**：每条相交的边周围的 4 个对偶顶点连成一个四边形，按 $$\gamma$$ 切成两个三角形，耗时几十毫秒 [[2]](#ref-2)。

**材质的转换**：把每个活跃体素的中心投影到相交的三角形上，按 UV 和 mipmap（见[UV 和贴图篇第 5.2 节](/deep-learning/uv-texture/#52-paddinggutter和-mipmap)） 层级在原始贴图里采样，按距离加权平均；反过来，从 O-Voxel 得到贴图或顶点颜色时，用三线性插值 [[2]](#ref-2)。材质的 PBR 含义（base color、metallic、roughness 各是什么）在[PBR 篇第 3 节](/deep-learning/3dgen-pbr/#3-pbr-基础)讲。

O-Voxel 和 mesh 之间的转换又快又几乎无损，所以它既可以当训练数据的格式，也可以当网络的输出格式。

### 5.3 SC-VAE：全稀疏卷积的压缩

TRELLIS.2 的 VAE 叫 **SC-VAE**（sparse compression VAE），是一个全稀疏卷积的 U 形网络，没有 Transformer [[2]](#ref-2)。它要把 $$1024^3$$ 的 O-Voxel 压到 $$64^3$$ 的 latent，空间下采样 16 倍（4 次 2 倍下采样）。这么高的压缩倍数，靠普通的卷积编码器很难训好，SC-VAE 有三个设计。

**稀疏残差（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）自编码。** 这是从图像的 DC-AE [[3]](#ref-3) 借来的。下采样时，除了卷积分支，还有一条无参数的捷径：

<span id="eq-4"></span>

$$
\text{下采样捷径：}\ \ \mathbb R^{8 \times C} \xrightarrow{\text{space-to-channel}} \mathbb R^{8C} \xrightarrow{\text{分组平均}} \mathbb R^{C'} \tag{4}
$$

8 个子体素的 $$C$$ 维特征拼成 $$8C$$ 维（缺失的子体素填 0），再把通道分成 $$C'$$ 组、每组取平均，得到 $$C'$$ 维（一般 $$C' = 2C$$，即每 4 个通道平均成 1 个）。上采样时反过来：

<span id="eq-5"></span>

$$
\text{上采样捷径：}\ \ \mathbb R^{C'} \xrightarrow{\text{channel-to-space}} \mathbb R^{8 \times C'/8} \xrightarrow{\text{分组复制}} \mathbb R^{8 \times C} \tag{5}
$$

$$C'$$ 维拆成 8 份、每份 $$C'/8$$ 维，再复制到 $$C$$ 维。卷积分支只需要学习“在这个捷径之上的残差”。DC-AE 发现，高压缩倍数的自编码器难训，主要是因为网络要同时学会“搬运信息”和“压缩信息”；有了 space-to-channel 这条信息不丢的捷径，搬运是现成的，网络只需要学压缩 [[3]](#ref-3)。

**提前剪枝的上采样。** 解码器每次上采样前，先预测 8 个子体素中哪些活跃（$$\hat\rho \in \{0, 1\}^8$$），只为活跃的子体素计算（第 3.4 节）。$$1024^3$$ 下约有上百万个活跃体素，不剪枝根本算不动。

**改过的残差块。** 每个残差块只有一层稀疏卷积，后面接一个宽的逐点 MLP（类似 ConvNeXt 和 Transformer 的 FFN），归一化和激活也更少。论文称这样不增加计算量，重建更好 [[2]](#ref-2)。

压缩结果：一个带完整 PBR 材质的 $$1024^3$$ 资产编码成约 9600 个 token [[2]](#ref-2)。latent 通道数论文正文没有直接写，从论文表 1 的总维数和训练配置名（`f16c32`）推断是 32。作为对比，论文表 1 里 TRELLIS 也是 9600 个 token 左右、总维数 77K（每个 8 维），但只表示 $$64^3$$ 的粗结构，下采样 4 倍；Dora 用 2000 到 4100 个 token、总维数 131K 到 262K。

### 5.4 两个 VAE，两段训练

几何和材质用**两个 SC-VAE** 分别编码 [[2]](#ref-2)。材质 VAE 在上采样时以几何 VAE 的细分结构为条件：哪些子体素活跃由几何决定，材质只需要在这些位置上填值。这样两者的稀疏结构完全对齐。

训练分两段 [[2]](#ref-2)：

1. **低分辨率，直接回归 O-Voxel**：

<span id="eq-6"></span>

$$
\mathcal L_1 = \lambda_v\lVert\hat v - v\rVert^2 + \lambda_\delta\,\mathrm{BCE}(\hat\delta, \delta) + \lambda_\rho\,\mathrm{BCE}(\hat\rho, \rho) + \lambda_{\text{mat}}\lVert\hat{\mathbf f}^{\text{mat}} - \mathbf f^{\text{mat}}\rVert_1 + \lambda_{\text{KL}}\mathcal L_{\text{KL}} \tag{6}
$$

对偶顶点用 MSE，边相交标志和剪枝掩码用二元交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)），材质用 L1。

2. **高分辨率，加渲染损失**：在 $$\mathcal L_1$$ 之外，渲染掩码、深度、法线图，和真实的做 L1，法线再加 SSIM 和 LPIPS；材质也加感知损失。渲染时相机的近裁剪面设得很浅，可以“切开”表面，让网络也学到内部结构。

第一段让网络学会 O-Voxel 的格式，第二段用渲染结果直接约束最终的 mesh 外观（对偶顶点的位置、切分权重都可以被渲染损失微调）。

### 5.5 三阶段生成

生成分三步，三个模型 [[2]](#ref-2)：

1. **稀疏结构**：生成低分辨率的占据网格，决定哪些位置活跃（和 TRELLIS 第一阶段相同的思路）。
2. **几何 latent**：在活跃位置上生成几何 SC-VAE 的 latent。
3. **材质 latent**：以输入图像和第 2 步的几何 latent 为条件，生成材质 SC-VAE 的 latent。

每个生成模型约 1.3B 参数：宽 1536，30 个 block，12 个头，MLP 宽 8192，三个合计约 4B [[2]](#ref-2)。和 TRELLIS 比，结构上做了“减法”：

- 去掉了 TRELLIS 第二阶段的卷积打包和跳连，用一个朴素的 DiT（token 数已经由 VAE 压到约 1 万个，不需要再打包）；
- 时间步用 AdaLN-single（所有 block 共用一组由时间步算出的调制参数，每个 block 只学一个小的偏移，参数更省）；
- 位置用 RoPE（三维的旋转位置编码），这是 vecset 用不上、稀疏体素天然能用的；
- 图像条件换成 DINOv3-L（DINOv2 的后续版本），训练中输入分辨率从 512 提高到 1024；CFG 训练时丢弃概率 0.1。

第 3 步也可以单独使用：给一个现有的 mesh，先转成 O-Voxel、编码出几何 latent，再以图像为条件生成材质 latent，就是一个“给现有 mesh 贴 PBR 材质”的模型。这部分在 [PBR 篇第 6.1 节](/deep-learning/3dgen-pbr/#61-trellis2-的材质阶段)再讲。

### 5.6 分辨率和级联

几何和材质模型先在 $$512^3$$ 的输出（$$32^3$$ 的 latent）上训练，再提高到 $$1024^3$$（$$64^3$$ 的 latent）[[2]](#ref-2)。$$1536^3$$ 不是直接训练出来的，而是**级联**：把生成的 $$1024^3$$ O-Voxel 降采样成 $$96^3$$ 的稀疏结构，以它为第一阶段的结果，再跑一遍第二阶段（latent 网格从 $$64^3$$ 变成 $$96^3$$，token 数相应增加）。

在 H100 上，生成一个带完整材质的资产，$$512^3$$ 约 3 秒，$$1024^3$$ 约 17 秒，$$1536^3$$ 约 60 秒 [[2]](#ref-2)。

### 5.7 数据和训练

- **VAE**：TRELLIS-500K 中带 PBR 材质的子集（Objaverse-XL、ABO、HSSD），16 张 H100，batch 128 [[2]](#ref-2)。
- **生成模型**：约 80 万个资产，加入了 TexVerse（一个带高质量 PBR 材质的数据集）；每个资产在 Blender 里用随机的视场角和光照渲染 16 个视角作为条件图像；32 张 H100，batch 256，AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），学习率 1e-4 [[2]](#ref-2)。
- 稀疏卷积用 Triton 自己实现，针对子流形卷积做了优化。

### 5.8 结果和局限

以下来自本系列调研时的笔记，这次读到的正文没有覆盖这部分。

- **重建**（Toys4K，$$1024^3$$）：用约 9600 个 token，法线图 PSNR 43.11，TRELLIS 是 30.29。
- **生成**：CLIP 分数 0.894，ULIP-2 0.477，Uni3D 0.436；约 40 人的用户研究里偏好率 66.5%，Hunyuan3D 2.1 是 13.3%。
- **局限**（论文自述）：比体素还小的细节会走样，比如两个离得很近的平行面落在同一个体素里，只能用一个对偶顶点表示；偶尔有小洞；没有部件语义。

第一条是所有“每个体素一个顶点”的表示共有的问题（见[从场到 mesh 篇第 7.5 节](/deep-learning/3dgen-mesh/#75-o-voxelflexible-dual-grid)）：分辨率决定了能分开的最小间隔。

### 5.9 模型卡：TRELLIS.2

| 项 | 内容 |
|---|---|
| **输入** | VAE：mesh 直接转成的 O-Voxel（几何 + 6 通道材质），不需要渲染、不需要封闭化。生成：图像，DINOv3-L，512 → 1024 |
| **3D 表示** | O-Voxel：每个活跃体素一个对偶顶点、3 个边标志、1 个切分权重、6 个材质通道。latent：下采样 16 倍，$$1024^3$$ 对应 $$64^3$$ 网格上约 9600 个 token，推断每个 32 维；几何和材质各一套 |
| **网络结构** | SC-VAE：全稀疏卷积 U-Net，稀疏残差自编码捷径，提前剪枝，一层卷积加宽 MLP 的残差块。生成：三个约 1.3B 的 DiT（宽 1536，30 层，12 头），AdaLN-single，RoPE，flow matching |
| **训练数据** | VAE：TRELLIS-500K 中带 PBR 的子集；生成：约 80 万个资产（加 TexVerse），每个 16 个视角 |
| **训练** | VAE 16 张 H100，先回归 O-Voxel、再加渲染损失；DiT 32 张 H100，batch 256，$$512^3$$ → $$1024^3$$ |
| **推理步骤** | 图像 → DINOv3 → 稀疏结构 → 几何 latent → 材质 latent → SC-VAE 解码出 O-Voxel → 直接连成 mesh，材质插值成贴图；$$1536^3$$ 再级联一次 |
| **输出** | 带 PBR 材质（base color、metallic、roughness、opacity）的 mesh，可含开放曲面和内部结构；H100 上 3 / 17 / 60 秒 |
| **开源** | 推理代码、4B 权重、贴图代码、训练代码，MIT 协议；需要 24GB 以上显存 |

- 目前最完整的开源原生三维生成：几何和材质都在三维里生成，不需要多视角烘焙。
- 几何不经过任何场，开放曲面、内部结构都能表示；转换几乎无损，数据准备不需要封闭化（见[从场到 mesh 篇第 1.2 节](/deep-learning/3dgen-mesh/#12-什么样的-mesh-算好)）。
- 代价是三个模型、三个阶段，系统复杂；小于体素的细节仍然会走样。


## 6. 同一条线上的其他工作

TRELLIS 之后，稀疏体素成了高分辨率三维生成的主流做法。下面几个工作各有侧重，只列出关键信息；来源是论文摘要、官方仓库和调研笔记，正文没有逐节读。

**Direct3D-S2**（DreamTech 和南京大学）[[4]](#ref-4)。几何用稀疏的 SDF 体素表示，VAE 的输入和输出是同一种格式（稀疏 SDF），下采样 8 倍、16 个通道。主要贡献是**空间稀疏注意力**（spatial sparse attention，SSA）：在 $$1024^3$$ 的稀疏体素上，把 token 分块，每个查询先用压缩过的块特征选出最相关的几个块，再只和这些块里的 token 做精细的注意力，加上局部窗口注意力。论文报告前向比 FlashAttention（见[高效推理第 4 节](/deep-learning/efficient-inference/#4-flashattention)）-2 快 3.9 倍、反向快 9.6 倍，用 45.2 万个资产、8 张 A100 就训出了 $$1024^3$$ 的模型。

**SparseFlex / TripoSF**（VAST）[[5]](#ref-5)。把 FlexiCubes 稀疏化（见[从场到 mesh 篇第 7.4 节](/deep-learning/3dgen-mesh/#74-sparseflex稀疏的-flexicubes)），只在表面附近的体素上存参数，分辨率到 $$1024^3$$。训练只用渲染损失；为了省显存，每次只渲染视锥内的部分，只为这部分体素计算（按视锥分段训练）。因为只用渲染监督、不需要内外，可以表示开放曲面。放出了 VAE。

**Sparc3D**（南洋理工等）[[6]](#ref-6)。主要贡献在数据端：Sparcubes 用泛洪填充定符号、再优化形变和渲染损失，在 30 秒内把任意 mesh 转成 $$1024^3$$ 的封闭表示（见[从场到 mesh 篇第 7.3 节](/deep-learning/3dgen-mesh/#73-sparcubes稀疏的封闭化)）；VAE 全部用稀疏卷积，输入和输出都是 Sparcubes 格式，避免了 vecset 那种“点云进、SDF 出”的格式不对称。

**SAM 3D Objects**（Meta）[[7]](#ref-7)。在 TRELLIS 的两阶段框架上，从一张真实照片里重建物体，并同时预测物体的姿态和在场景中的布局。几何模型 1.2B（MoT 结构，在 $$64^3$$ 上生成），纹理和细化模型 600M。它的特点在数据：用“人加模型在环”的方式，对大量真实照片标注三维形状和姿态，弥补了合成数据和真实照片之间的差距。

**Direct3D-V3**（SIGGRAPH Asia 2026）[[8]](#ref-8)。走得更远：**不用 VAE**，直接在 TSDF（见[从场到 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)）体素上做 flow matching（预测干净数据 $$x_0$$）。先用粗 mesh 确定表面附近的 patch，只在这些 patch 上生成。去掉 VAE 意味着没有重建误差的上限，代价是生成模型要直接处理高维的体素数据。MIT 协议。

**Pixal3D**（腾讯 ARC，SIGGRAPH 2026）[[9]](#ref-9)。改的是条件注入：不用交叉注意力，而是把多尺度的图像特征沿每个像素的射线反投影到三维体积里，让每个体素直接拿到“看向它的那些像素”的特征（像素对齐）。这正是 token 有位置之后才能做的事（[Vecset 篇第 7.2 节](/deep-learning/3dgen-vecset/#72-没有位置的代价)）。有基于 TRELLIS.2 骨干的版本。

| 工作 | 几何表示 | 网络 | 分辨率 | 主要贡献 |
|---|---|---|---|---|
| TRELLIS | SLAT → FlexiCubes / 高斯 / 辐射场 | 稀疏 Transformer + 窗口注意力 | $$64^3$$（mesh $$256^3$$） | 通用的结构化 latent，免训练编辑 |
| TRELLIS.2 | O-Voxel（不用场） | 全稀疏卷积 VAE + DiT | $$1024^3$$，级联 $$1536^3$$ | 原生 PBR，开放曲面，高压缩 |
| Direct3D-S2 | 稀疏 SDF | 稀疏注意力 SSA | $$1024^3$$ | 训练效率 |
| SparseFlex | 稀疏 FlexiCubes | — | $$1024^3$$ | 只用渲染监督，开放曲面 |
| Sparc3D | Sparcubes（稀疏 SDF + 形变） | 全稀疏卷积 | $$1024^3$$ | 快速封闭化，输入输出对称 |
| SAM 3D Objects | TRELLIS 式 | MoT | $$64^3$$ | 真实照片、姿态和布局 |
| Direct3D-V3 | TSDF 体素 | 无 VAE 的 flow DiT | — | 去掉 VAE |
| Pixal3D | 体积 | 像素对齐的反投影 | — | 图像条件的注入方式 |

## 7. 和 vecset 对比

| | vecset（CLAY、Hunyuan3D、TripoSG） | 稀疏体素（TRELLIS、TRELLIS.2） |
|---|---|---|
| token 和空间 | 无对应，编码器自己分配 | 每个 token 是一个体素 |
| token 数 | 512–4096，可在训练时随机改变 | 由形状决定（几千到几万），每个形状不同 |
| 生成 | 一个模型，一阶段 | 先结构、后 latent（TRELLIS.2 三阶段） |
| 位置编码 | 不能用 | 可以用（TRELLIS.2 用 RoPE） |
| 网络 | 标准 Transformer | 稀疏卷积、稀疏窗口注意力，需要专门的算子库 |
| VAE 输入 | 表面点云 | 多视角特征（TRELLIS）或 O-Voxel（TRELLIS.2） |
| 几何输出 | SDF / TSDF / occupancy → Marching Cubes | FlexiCubes（TRELLIS）或 O-Voxel 直接连接（TRELLIS.2） |
| 开放曲面 | 不能（需要封闭的训练数据） | TRELLIS.2 可以 |
| 局部编辑 | 难 | 自然（固定结构重跑、区域重生成） |
| 外观 | 分开的贴图模型（多视角 + 烘焙） | TRELLIS 联合（RGB），TRELLIS.2 原生 PBR |
| 分辨率上限 | 受 token 数限制 | $$1024^3$$–$$1536^3$$ |
| 工程复杂度 | 低 | 高 |

两条路线并不是谁取代谁：vecset 结构简单、单阶段、容易扩展到很大的模型（TripoSG 的 4B MoE），对大多数“生成一个干净白模”的场景已经够用；稀疏体素在高分辨率、开放曲面、局部编辑和原生材质上有明显优势，代价是多阶段和专门的稀疏算子。LATTICE 的 VoxSet（见[Vecset 篇第 7.3 节](/deep-learning/3dgen-vecset/#73-lattice-的-voxset)）则是两者之间的折中。

## 8. 实验：稀疏体素有多稀疏

大模型没法在 CPU 上跑，但稀疏体素路线里有几个关键的数字可以直接算出来：活跃体素随分辨率怎样增长，由粗到细的剪枝能省多少计算，以及论文里“约 2 万个体素”“约 9600 个 token”这些数是怎样来的。这一节用 NumPy 做这个统计，全部在 CPU 上 20 秒内跑完。

### 8.1 设置

四个形状，都放在 $$[-1, 1]^3$$ 里：

- **球**：半径 0.8，面积 8.04；
- **圆环**：大半径 0.55，小半径 0.2，面积 4.34；
- **开放的方形薄片**：$$z = 0$$ 平面上边长 1.2 的正方形，面积 1.44，代表叶子、布料这类开放曲面；
- **150 个小球**：半径 0.03，随机分布，总面积约 1.70，代表螺丝、珠子这类很多小部件的物体。

一个边长为 $$h$$ 的体素是活跃的，当且仅当表面经过它的外接球，也就是体素中心到表面的（无符号）距离不超过 $$\tfrac{\sqrt 3}{2}h$$。这个判据只需要无符号距离（见[从场到 mesh 篇第 3.5 节](/deep-learning/3dgen-mesh/#35-udf)），对封闭和开放的表面都适用。它比“和表面真正相交”略宽松，但有一个好性质：子体素活跃，父体素一定活跃（距离函数是 1-Lipschitz 的，子体素的外接球在父体素的外接球里面）。

由粗到细的过程：从稠密的 $$16^3$$ 开始，每一级只检查上一级活跃体素的 8 个子体素，一直到 $$1024^3$$。代码检查验证了在 $$64^3$$ 上，由粗到细的结果和直接在稠密网格上判定的结果完全相同（四个形状都是）。

```python
CHILD = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])   # 8 个子体素的偏移

def coarse_to_fine(dist, n0=16, n_max=1024):
    g = np.arange(n0)
    idx = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)    # 稠密的 16^3
    n, levels = n0, {}
    while True:
        h = 2.0 / n
        act = idx[dist(-1 + (idx + 0.5) * h) <= np.sqrt(3) / 2 * h]          # 外接球判据
        levels[n] = {"active": act, "tested": len(idx)}
        if n == n_max:
            return levels
        idx = (act[:, None, :] * 2 + CHILD[None]).reshape(-1, 3)             # 只细分活跃体素
        n *= 2
```

完整代码在 `code/3dgen/sparse_voxels.py`（`python sparse_voxels.py check` 做一致性检查，`run` 生成结果，`sparse_voxels_figs.py` 画图）。

### 8.2 活跃体素随分辨率的增长

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-sparse/active_counts.png" alt="四个形状的活跃体素个数随分辨率的变化，以及稠密网格的体素数">
<figcaption>图 2：活跃体素个数随分辨率的变化（双对数坐标）。四个形状的斜率都约为 2，稠密网格是 3。</figcaption>
</figure>

| 形状 | $$64^3$$ | 占稠密的比例 | $$256^3$$ | $$1024^3$$ | 占稠密的比例 | 斜率（256→1024） |
|---|---|---|---|---|---|---|
| 球 | 14,120 | 5.4% | 228,296 | 3,647,000 | 0.34% | 2.00 |
| 圆环 | 7,664 | 2.9% | 119,704 | 1,971,224 | 0.18% | 2.02 |
| 方形薄片 | 3,200 | 1.2% | 48,664 | 758,912 | 0.07% | 1.98 |
| 150 个小球 | 3,816 | 1.5% | 48,883 | 771,041 | 0.07% | 1.99 |

三个观察：

1. **活跃体素按 $$n^2$$ 增长。** 分辨率每翻一倍，活跃体素变成 4 倍，稠密网格变成 8 倍。到 $$1024^3$$，活跃体素只占 0.07%–0.34%。
2. **个数约等于 $$\sqrt 3 \cdot A / h^2$$。** 用面积 $$A$$ 除以体素面积 $$h^2$$，再乘一个系数：球、圆环、小球在高分辨率下都是 1.73，正好是 $$\sqrt 3$$。原因是外接球判据相当于取了一层厚度为 $$\sqrt 3 h$$ 的“壳”，壳的体积除以体素的体积就是 $$\sqrt 3 A / h^2$$。薄片的系数是 2.0，因为它恰好落在体素的分界面 $$z = 0$$ 上，两侧的体素都被算作活跃。
3. **小部件在低分辨率下很“贵”。** 150 个小球在 $$16^3$$ 下的系数是 6.5：每个小球比体素还小，却至少要占一个体素。分辨率提高到小部件比体素大之后，系数才回到 $$\sqrt 3$$。这说明低分辨率的稀疏结构对细小部件不友好：它们在结构里只是一两个体素，几何细节全靠 latent。

### 8.3 由粗到细能省多少

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-sparse/pruning.png" alt="圆环在 16、32、64 分辨率下的一个切片，蓝色是活跃体素，浅红色是被检查但不活跃的子体素">
<figcaption>图 3：圆环在 z = 0 附近的一个切片。左：从稠密的 16³ 开始；中、右：只检查上一级活跃体素的子体素（浅红是被检查、但不活跃的子体素，蓝色是活跃的）。红线是圆环和切片的交线。</figcaption>
</figure>

每一级被检查的子体素里，活跃的比例：

| 形状 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| 球 | 47.5% | 48.0% | 50.9% | 49.6% | 49.8% | 50.1% |
| 圆环 | 57.6% | 48.1% | 50.5% | 48.3% | 52.0% | 49.5% |
| 方形薄片 | 35.7% | 50.0% | 47.5% | 50.0% | 48.7% | 50.0% |
| 150 个小球 | 25.5% | 33.3% | 41.8% | 47.9% | 49.4% | 49.9% |

表面经过一个父体素时，8 个子体素里大约一半被表面经过。这就是第 3.4 节说“提前剪枝”能省一半计算的来源：不剪枝的话，每一级都要为全部 8 个子体素计算，而且被保留下来的错误体素会在下一级再分裂。

到 $$1024^3$$ 一共检查了多少个体素？以球为例，7 个级别加起来约 970 万个，而稠密的 $$1024^3$$ 有 10.7 亿个，少了约 110 倍。分辨率越高，倍数越大。

### 8.4 token 数是怎样算出来的

用这些数字核对论文里的 token 数：

- **TRELLIS**：SLAT 是 $$64^3$$ 网格上的活跃体素。我们的球是 14,120 个，圆环 7,664 个；论文说平均约 2 万个 [[1]](#ref-1)，真实资产的表面积通常比一个球大（有很多部件和细节），量级吻合。第二阶段的生成模型再把 $$2^3$$ 打包成一个 token（第 4.6 节），圆环从 7,664 个变成 1,896 个，约四分之一。
- **TRELLIS.2**：$$1024^3$$ 的 O-Voxel 下采样 16 倍，token 就是 $$64^3$$ 网格上的活跃体素，和 TRELLIS 的 SLAT 在同一个分辨率上。论文说约 9600 个 [[2]](#ref-2)，我们的四个形状在 3200 到 14,000 之间。$$512^3$$ 的输出对应 $$32^3$$ 的 latent，球只有 3,680 个 token。
- **级联到 $$1536^3$$**：latent 网格变成 $$96^3$$，按 $$n^2$$ 增长，token 数约是 $$64^3$$ 时的 $$(96/64)^2 = 2.25$$ 倍，注意力的计算量约 5 倍。

可以看出，TRELLIS 和 TRELLIS.2 的生成模型处理的 token 数差不多（都在 $$64^3$$ 网格上），但 TRELLIS.2 每个 token 背后是 $$16^3 = 4096$$ 个 $$1024^3$$ 的体素，而 TRELLIS 每个 token 只对应 $$4^3$$ 个 $$256^3$$ 的 mesh 小格子。高压缩倍数的 SC-VAE（第 5.3 节）是 TRELLIS.2 能在同样的 token 数下把分辨率提高 4 倍的关键。

### 8.5 代码检查

`python sparse_voxels.py check` 做两项检查，不到 3 秒：

1. 四个形状在 $$64^3$$ 上，由粗到细得到的活跃体素集合和稠密判定的结果完全相同。
2. space-to-channel 打包再拆回，坐标和特征完全一致：圆环 $$64^3$$ 的 7,664 个体素（每个 4 维特征）打包成 1,896 个 32 维的 token，拆回后逐个比较无误。

```text
all checks passed (torus 64^3: 7664 voxels -> 1896 tokens after 2x2x2 packing)
```

### 8.6 局限

- 外接球判据比“和三角形真正相交”宽松，体素数约多 15%（真正相交的期望系数是 $$1.5$$ 左右，取决于表面朝向），量级和趋势不受影响。
- 形状是解析的，真实资产的面积分布、薄结构、内部结构都更复杂；这里只说明数量级和增长规律。
- 没有涉及网络本身：稀疏卷积、窗口注意力的实际速度取决于实现和硬件。

## 9. 总结

| 环节 | TRELLIS | TRELLIS.2 |
|---|---|---|
| 几何表示 | SLAT → FlexiCubes（SDF 等值面，封闭） | O-Voxel（对偶顶点 + 边标志，不用场） |
| 外观 | 同一个 latent，RGB，导出时烘焙 | 单独的材质 latent，PBR，直接插值 |
| VAE 输入 | 多视角 DINOv2 特征 | O-Voxel |
| VAE 网络 | 稀疏 Transformer，窗口注意力 | 全稀疏卷积，残差自编码，提前剪枝 |
| latent | $$64^3$$，约 2 万 × 8 | $$64^3$$（对应 $$1024^3$$），约 9600 × 32 |
| 生成 | 两阶段：结构、latent | 三阶段：结构、几何、材质 |
| 生成网络 | $$G_L$$：卷积打包 + Transformer + 跳连 | 朴素 DiT，AdaLN-single，RoPE |
| 规模 | 最大 2B，50 万数据 | 约 4B，80 万数据 |
| 速度 | 约 10 秒 | 3 / 17 / 60 秒（512³ / 1024³ / 1536³） |

几条主线：

- **稀疏体素让 token 带上位置，数量只和表面积成正比。** 第 8 节的实验：活跃体素按 $$n^2$$ 增长，约为 $$\sqrt 3 A / h^2$$；$$1024^3$$ 下只占 0.1%–0.3%。
- **由粗到细是稀疏体素的基本模式。** 生成先出结构再出 latent，解码逐级上采样并剪枝，每级约一半的子体素被剪掉。
- **TRELLIS 解决了“通用”，TRELLIS.2 解决了“原生”。** TRELLIS 的一个 latent 能解码成多种表示，但编码依赖渲染、几何依赖 SDF、外观是 RGB；TRELLIS.2 从 mesh 直接编码 O-Voxel，几何不用场，材质是 PBR，都在三维里生成。
- **高压缩倍数的稀疏 VAE 是提高分辨率的关键。** 同样在 $$64^3$$ 的 token 网格上，TRELLIS.2 借助残差自编码把每个 token 的覆盖范围从 $$4^3$$ 提高到 $$16^3$$。

## 10. 自检

1. vecset 的哪些局限促使人们转向稀疏体素？稀疏体素怎样解决它们？
2. 为什么活跃体素的个数大约和 $$n^2$$ 成正比？外接球判据下的系数为什么是 $$\sqrt 3$$？
3. 子流形稀疏卷积和普通卷积有什么区别？为什么普通卷积不适合稀疏体素？
4. 为什么稀疏体素的生成要分成“先结构、后 latent”？TRELLIS 的第一阶段生成的是什么？
5. TRELLIS 的 SLAT 是怎样编码的？为什么用多视角 DINOv2 特征，而不是点云？这样做有什么代价？
6. TRELLIS 的三种解码器各输出什么？3D 高斯的位置为什么写成 $$p_i + \tanh(o)$$？
7. TRELLIS 怎样做“细节变体”和“区域编辑”？为什么 vecset 很难做这两件事？
8. TRELLIS.2 相对 TRELLIS 做了哪三个改动？
9. O-Voxel 的每个体素存什么？mesh 和 O-Voxel 之间怎样互相转换？
10. 写出 SC-VAE 下采样和上采样的捷径。残差自编码为什么能让高压缩倍数的 VAE 更好训练？
11. 提前剪枝的上采样怎样工作？第 8 节的实验说明它大约能省多少？
12. TRELLIS.2 的生成模型和 TRELLIS 的 $$G_L$$ 有什么不同？为什么可以去掉卷积打包？
13. $$1536^3$$ 是怎样得到的？token 数大约变成多少倍？
14. 用一张表对比 vecset 和稀疏体素在 token、阶段、开放曲面、编辑、外观上的区别。

<details markdown="1">
<summary>参考答案</summary>

1. 不能局部编辑、图像条件不能像素对齐、用不上位置编码、细节受 token 数限制、不好由粗到细。稀疏体素的每个 token 对应一个体素：局部编辑只改那一块的 token；可以按相机投影把图像特征对到体素上；可以用 RoPE；分辨率由网格决定，可以逐级上采样。
2. 活跃体素是表面经过的体素，个数约等于表面积除以体素的面积 $$h^2$$，而 $$h = 2/n$$，所以和 $$n^2$$ 成正比。外接球判据相当于取到表面距离不超过 $$\tfrac{\sqrt 3}{2}h$$ 的一层壳，厚度 $$\sqrt 3 h$$，体积约 $$\sqrt 3 h A$$，除以体素体积 $$h^3$$ 得 $$\sqrt 3 A / h^2$$。
3. 子流形稀疏卷积只在输入已经活跃的位置输出，邻居不活跃就跳过，稀疏模式保持不变；普通卷积在任何一个邻居活跃的位置都有输出，每层活跃区域向外膨胀一圈，几层之后就不稀疏了。
4. 哪些体素活跃是形状的一部分，个数和位置因形状而异，扩散模型不擅长直接生成这种集合；先生成一个大小固定的占据网格（结构），再在结构上生成 latent。TRELLIS 的第一阶段生成的是 $$64^3$$ 占据网格经过卷积 VAE 压缩后的 $$16^3$$ latent。
5. 多视角渲染，用 DINOv2 提取特征图，把每个活跃体素投影到各视角取特征再平均，经过稀疏 Transformer VAE 得到 8 维 latent。因为要同时编码外观，渲染图是外观最直接的来源。代价：依赖渲染，内部结构和看不见的部分编码不进去；几何最后仍要经过 SDF 等值面。
6. 3D 高斯（每个体素若干个高斯）、辐射场（每个体素一个 CP 分解的 $$8^3$$ 局部体积）、mesh（上采样到 $$256^3$$ 的 FlexiCubes 参数）。$$\tanh$$ 把偏移限制在一个体素以内，保证每个 latent 只描述自己附近的内容。
7. 细节变体：固定第一阶段的结构，换条件重跑第二阶段。区域编辑：在两个阶段都用 RePaint，只重新生成包围盒内的结构和 latent。vecset 的 token 和空间没有对应，不知道该重新生成哪些 token，也无法“固定结构”。
8. latent 从原生三维数据（O-Voxel）编码，不再用多视角特征；几何用不依赖场的 O-Voxel 代替 FlexiCubes 的 SDF；外观从 RGB 换成 PBR，直接在三维里生成。
9. 对偶顶点 $$v_i$$、3 个边相交标志 $$\delta_i$$、切分权重 $$\gamma_i$$，以及 6 个材质通道（base color、metallic、roughness、opacity）。mesh 到 O-Voxel：求相交的体素边，标记活跃体素，解析求交点和法线，解带边界项和正则项的 QEF；O-Voxel 到 mesh：相交边周围 4 个对偶顶点连成四边形，按 $$\gamma$$ 切成三角形。材质通过投影采样和三线性插值互相转换。
10. 下采样：8 个子体素的 $$C$$ 维特征拼成 $$8C$$ 维，分组平均到 $$C'$$ 维；上采样：$$C'$$ 维拆成 8 份，每份复制到 $$C$$ 维。这条捷径不丢信息（或者只做平均），网络只需要学残差，不必同时学会“搬运信息”和“压缩信息”。
11. 每次上采样前，为每个父体素预测 8 个子体素是否活跃，只为活跃的子体素计算。实验中每一级约一半的子体素被剪掉；到 $$1024^3$$，球一共只检查约 970 万个体素，比稠密网格少约 110 倍。
12. TRELLIS 的 $$G_L$$ 要处理约 2 万个 token，用稀疏卷积把 $$2^3$$ 打包缩短序列，再上采样、加跳连；TRELLIS.2 的 VAE 已经把 token 数压到约 1 万个，生成模型直接用朴素的 DiT，时间步用 AdaLN-single，位置用 RoPE。
13. 把生成的 $$1024^3$$ O-Voxel 降采样成 $$96^3$$ 的稀疏结构，作为第一阶段的结果再跑一遍第二阶段。token 数按 $$n^2$$ 增长，约 $$(96/64)^2 = 2.25$$ 倍。
14. 见第 7 节的表：vecset 的 token 无位置、数量可调、单阶段、需要封闭数据、难编辑、外观靠单独的贴图模型；稀疏体素的 token 是体素、数量由形状决定、多阶段、TRELLIS.2 能表示开放曲面、编辑自然、外观可以联合或原生 PBR。

</details>

## 11. 要点回顾

- 稀疏体素只保留表面经过的体素，每个 token 带坐标；个数约为 $$\sqrt 3 A / h^2$$，按 $$n^2$$ 增长，$$1024^3$$ 下只占 0.1%–0.3%。
- 基本算子：稀疏张量（坐标 + 特征）、子流形稀疏卷积（稀疏模式不变）、序列化加三维移位窗口注意力、提前剪枝的上采样（每级约剪掉一半）、space-to-channel 打包（无损）。
- 生成分阶段：先生成稀疏结构（大小固定的占据网格），再在结构上生成 latent；TRELLIS.2 把 latent 再拆成几何和材质。
- TRELLIS：SLAT 是 $$64^3$$ 上约 2 万个 8 维 latent，由多视角 DINOv2 特征编码；同一个 latent 解码成 3D 高斯、辐射场或 $$256^3$$ 的 FlexiCubes mesh；两阶段 rectified flow，50 万数据，最大 2B；可以免训练做细节变体和区域编辑。
- TRELLIS.2：O-Voxel 从 mesh 直接计算（对偶顶点、边标志、切分权重、6 通道 PBR），不用场；SC-VAE 全稀疏卷积，残差自编码捷径，下采样 16 倍，$$1024^3$$ 约 9600 个 token；三个约 1.3B 的 DiT（结构、几何、材质），AdaLN-single、RoPE；$$1536^3$$ 靠级联；H100 上 3 / 17 / 60 秒。
- 其他：Direct3D-S2 的稀疏注意力、SparseFlex 的稀疏 FlexiCubes、Sparc3D 的快速封闭化、SAM 3D 的真实照片、Direct3D-V3 去掉 VAE、Pixal3D 的像素对齐条件。
- 和 vecset 比：分辨率、开放曲面、编辑、原生材质占优，代价是多阶段和专门的稀疏算子。
- **易错点**：“$$1024^3$$ 的资产”和“$$64^3$$ 的 latent”是两个分辨率，差一个下采样倍数；没有特征的位置不等于特征为 0 的位置；普通卷积会让稀疏区域膨胀，要用子流形卷积；TRELLIS 的 mesh 外观是从高斯烘焙来的，不是 PBR；TRELLIS 论文的 rectified flow 时间方向和本系列约定相反；小部件在低分辨率的结构里只占一两个体素，细节全靠 latent。

