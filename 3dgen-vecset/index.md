---
date: 2026-12-02 11:15:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [3D Generation, 3D]
keywords: >-
  3D generation, vecset, vector set, 3DShape2VecSet, 3DILG, radial basis function, kernel regression, cross-attention, Perceiver, farthest point sampling, FPS, point query, learnable query, KL bottleneck, VAE, occupancy, SDF, TSDF, eikonal loss, Michelangelo, CLAY, Dora, sharp edge sampling, dual cross-attention, Hunyuan3D 2.0, Hunyuan3D 2.1, ShapeVAE, importance sampling, TripoSG, Step1X-3D, Seed3D, LATTICE, VoxSet, DiT, MMDiT, double-stream, single-stream, U-ViT long skip, mixture of experts, MoE, rectified flow, flow matching, EDM, v-prediction, logit-normal, resolution shift, DINOv2, CLIP, classifier-free guidance, Marching Cubes, hierarchical decoding, token count.
summary: >-
  三维生成系列的第 3 篇，讲原生 3D latent 的第一支：vecset。先从 RBF 插值推到 3DShape2VecSet 的交叉注意力，说明为什么一组不带坐标的向量就能表示形状；再拆开 vecset VAE 的每个部件（FPS 点查询、KL 瓶颈、解码器、occupancy / SDF / TSDF 输出、可变 token 数）和 latent 上的生成模型（DiT、U-ViT 长跳连、MMDiT 的双流和单流、rectified flow、DINOv2 条件）；然后用统一的“模型卡”逐个介绍 3DShape2VecSet、CLAY、Dora、Hunyuan3D 2.0 / 2.1、TripoSG、Step1X-3D 和 Seed3D，最后讲 vecset 的局限和 LATTICE 的 VoxSet。附一个在 CPU 上几分钟训完的二维 vecset 自编码器实验。
layout: note
title: "Vecset 路线：用一组向量表示三维形状"
description: "Post 3 of the 3D generation series: the vecset branch of native 3D latent generation. From RBF interpolation to 3DShape2VecSet's cross-attention; every part of a vecset VAE (FPS point queries, KL bottleneck, decoder, occupancy / SDF / TSDF outputs, variable token counts); the generator on the latent set (DiT, U-ViT skips, MMDiT double / single stream, rectified flow, DINOv2 conditioning); model cards for 3DShape2VecSet, CLAY, Dora, Hunyuan3D 2.0 / 2.1, TripoSG, Step1X-3D and Seed3D; the limits of vecsets and LATTICE's VoxSet; and a small 2D vecset autoencoder trained on CPU."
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

# Vecset 路线：用一组向量表示三维形状

2024 年以后开源的图生三维模型里，几何部分最常见的做法是这样的：先训练一个 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)），把一个三维形状压缩成一组向量，比如 2048 个、每个 64 维；再在这组向量上训练一个以图像为条件的 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)），用扩散或 rectified flow 从噪声生成这组向量；最后用 VAE 的解码器把向量变回一个 SDF（见[从场到 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)）场，再用 Marching Cubes（见[从场到 mesh 篇第 5.2 节](/deep-learning/3dgen-mesh/#52-marching-cubes)）取出 mesh。CLAY、Hunyuan3D 2.0 / 2.1、TripoSG、Step1X-3D、Seed3D 都是这样做的。这组向量叫 **vecset**（vector set），它最特别的地方是：向量本身不带任何空间坐标，只是一个无序的集合，网络也不给它们加位置编码（见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）。

这是“三维生成”系列的第 3 篇，专门讲这条路线。第一部分讲原理：一组没有坐标的向量为什么能表示形状，答案藏在从 RBF 插值到交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）的一步推导里。第二部分把 vecset VAE 和 latent 上的生成模型拆开，逐个部件讲清楚输入是什么、每一层在做什么、输出是什么。第三部分用统一的“模型卡”格式介绍七个代表模型，方便横向对比；最后讲 vecset 的局限，以及 LATTICE 怎样把 vecset 和体素结合起来，引出下一篇的稀疏体素路线。上一篇[《从 mesh 到训练数据，再从场回到 mesh》](/deep-learning/3dgen-mesh/)讲了训练数据怎样准备、SDF 怎样变回 mesh，本文直接建立在它上面。

## 参考资料

本文主要参考 3DShape2VecSet [[1]](#ref-1)、TripoSG [[6]](#ref-6) 和 Hunyuan3D 2.0 [[4]](#ref-4) 三篇论文的方法、数据和实现部分，以及 Dora [[3]](#ref-3) 的采样和网络部分；这几篇的数字都对照论文正文核对过。CLAY [[2]](#ref-2)、Hunyuan3D 2.1 [[5]](#ref-5)、Step1X-3D [[7]](#ref-7)、Seed3D [[8]](#ref-8) 和 LATTICE [[9]](#ref-9) 参考了论文摘要、官方仓库和本系列调研时的笔记，没有逐节读正文，引用的数字在文中注明来源。正文中用 [n] 标注具体出处，只在一处提到的论文直接在正文里给出链接。

- <a id="ref-1"></a>**[1] 3DShape2VecSet**：Biao Zhang, Jiapeng Tang, Matthias Nießner, Peter Wonka. *3DShape2VecSet: A 3D Shape Representation for Neural Fields and Generative Diffusion Models*. ACM TOG (SIGGRAPH) 2023. [arXiv:2301.11445](https://arxiv.org/abs/2301.11445)，[代码](https://github.com/1zb/3DShape2VecSet)。vecset 的原始论文：从 RBF 插值推出交叉注意力解码器，FPS 点查询编码器，KL 瓶颈，EDM 扩散。
- <a id="ref-2"></a>**[2] CLAY**：Longwen Zhang, Ziyu Wang, Qixuan Zhang et al. *CLAY: A Controllable Large-scale Generative Model for Creating High-quality 3D Assets*. ACM TOG (SIGGRAPH) 2024. [arXiv:2406.13897](https://arxiv.org/abs/2406.13897)。第一个把 vecset 加 DiT 扩到 15 亿参数的工作，几何和 PBR 材质分开生成。
- <a id="ref-3"></a>**[3] Dora**：Rui Chen, Jianfeng Zhang, Yixun Liang et al. *Dora: Sampling and Benchmarking for 3D Shape Variational Auto-Encoders*. CVPR 2025. [arXiv:2412.17808](https://arxiv.org/abs/2412.17808)。棱边采样（SES）、双路交叉注意力和按棱边数分级的测试集。
- <a id="ref-4"></a>**[4] Hunyuan3D 2.0**：Tencent Hunyuan3D Team. *Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation*. 2025. [arXiv:2501.12202](https://arxiv.org/abs/2501.12202)，[代码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)。重要性采样的 ShapeVAE、SDF 输出、FLUX 式的双流和单流 DiT。
- <a id="ref-5"></a>**[5] Hunyuan3D 2.1**：Tencent Hunyuan3D Team. *Hunyuan3D 2.1: From Images to High-Fidelity 3D Assets with Production-Ready PBR Material*. 2025. [arXiv:2506.15442](https://arxiv.org/abs/2506.15442)，[代码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)。第一次连 VAE 编码器和训练代码一起开源；形状 DiT 换成带长跳连和 MoE 的结构。
- <a id="ref-6"></a>**[6] TripoSG**：Yangguang Li, Zi-Xin Zou, Zexiang Liu et al. *TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models*. 2025. [arXiv:2502.06608](https://arxiv.org/abs/2502.06608)，[代码](https://github.com/VAST-AI-Research/TripoSG)。TSDF 输出加法线和 eikonal 损失的 VAE、带长跳连的 1.5B rectified flow 模型、MoE 扩展到约 4B，以及详细的数据处理流程和消融。
- <a id="ref-7"></a>**[7] Step1X-3D**：Weiyu Li, Xuanyang Zhang, Zheng Sun et al. *Step1X-3D: Towards High-Fidelity and Controllable Generation of Textured 3D Assets*. 2025. [arXiv:2505.07747](https://arxiv.org/abs/2505.07747)，[代码](https://github.com/stepfun-ai/Step1X-3D)。从 500 多万资产筛出 200 万，vecset 加 SES 输出 TSDF，模型、训练代码和适配模块全部开源。
- <a id="ref-8"></a>**[8] Seed3D 1.0**：Jiashi Feng, Xiu Li, Jing Lin et al.（ByteDance Seed）. *Seed3D 1.0: From Images to High-Fidelity Simulation-Ready 3D Assets*. 2025. [arXiv:2510.19944](https://arxiv.org/abs/2510.19944)。vecset VAE 加 FLUX 式 DiT，面向仿真的资产生成。
- <a id="ref-9"></a>**[9] LATTICE**：Zeqiang Lai, Yunfei Zhao, Zibo Zhao et al. *LATTICE: Democratize High-Fidelity 3D Generation at Scale*. 2025. [arXiv:2512.03052](https://arxiv.org/abs/2512.03052)。VoxSet：把 vecset 的 latent 锚定在粗体素上，先生成稀疏体素，再生成锚定在上面的 latent。
- <a id="ref-10"></a>**[10] 3DILG**：Biao Zhang, Matthias Nießner, Peter Wonka. *3DILG: Irregular Latent Grids for 3D Generative Modeling*. NeurIPS 2022. [arXiv:2205.13914](https://arxiv.org/abs/2205.13914)。vecset 的前身：latent 挂在不规则分布的点上，用核回归插值。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 为什么先压缩再生成；三维 latent 可以长成什么样；vecset 这一支的演化；模型卡怎么读 |
| [2](#2-符号约定) | 符号约定 | 点云、查询点、latent 集合、token 数和通道数的记号 |
| [3](#3-从插值到交叉注意力) | 从插值到交叉注意力 | RBF 插值、3DILG 的核回归、去掉坐标后的交叉注意力；高斯核回归恰好是一种交叉注意力；置换不变 |
| [4](#4-vecset-vae) | Vecset VAE | 输入点和位置编码；可学习查询和 FPS 点查询；KL 瓶颈；解码器；occupancy / SDF / TSDF 和损失；可变 token 数；解码到 mesh 的计算量；Dora 的双路交叉注意力 |
| [5](#5-在-latent-上生成) | 在 latent 上生成 | 生成一个集合；三种去噪网络（DiT、U-ViT 长跳连、MMDiT）；训练目标；图像条件；推理一次的完整流程 |
| [6](#6-模型卡) | 模型卡 | 3DShape2VecSet、Michelangelo、CLAY、Dora、Hunyuan3D 2.0 / 2.1、TripoSG、Step1X-3D、Seed3D；横向对比 |
| [7](#7-vecset-的局限和-voxset) | 局限和 VoxSet | token 数和细节；没有位置的代价；LATTICE 的 VoxSet；和稀疏体素的关系 |
| [8](#8-实验二维-vecset-自编码器) | 实验 | 二维的 vecset 自编码器：token 数、通道数、两种查询；注意力权重的局部性 |
| [9–11](#9-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **VAE 和 KL 正则**：编码器输出均值和方差、重参数化采样、KL 项把 latent 拉向标准正态，见 [VAE 篇](/deep-learning/generative-models-1-vae/)；LDM 里“KL-reg 的自编码器（见[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)）”见[LDM 篇第 5.2 节](/deep-learning/latent-diffusion/#52-两种正则kl-reg-和-vq-reg)。vecset VAE 用的是同一套。
- **注意力**：自注意力、交叉注意力和多头注意力见 [Transformer 篇](/deep-learning/transformer-study/)；本文第 3 节会从插值的角度重新推一遍交叉注意力。
- **DiT 和 Flow Matching**：latent 上的生成模型是 DiT（见 [DiT 篇](/deep-learning/dit/)），训练目标多数是 rectified flow（见[Flow Matching 篇第 5 节](/deep-learning/flow-matching/#5-rectified-flow直线路径与-reflow)），logit-normal 时间采样和分辨率偏移见[Flow Matching 篇第 9 节](/deep-learning/flow-matching/#9-sd3-和-flux-里的-flow-matching)。
- **从场到 mesh**：SDF、TSDF、occupancy 的区别，封闭化，表面点和查询点的采样，Marching Cubes，见[从场到 mesh 篇](/deep-learning/3dgen-mesh/)第 3、4、5 节。
- **三维生成全景**：vecset 在整个领域里的位置见[三维生成全景第 6 节](/deep-learning/3dgen-overview/#6-为什么转向原生-3d-latent)。

## 1. 背景

本节介绍后文用到的基础知识和基本概念：三维生成为什么也走“先压缩、再生成”的两阶段，三维的 latent 可以有哪几种形状，vecset 这一支是怎样一步步演化过来的，以及第 6 节的模型卡怎样读。这一章不做推导。

### 1.1 先压缩，再生成

直接在原始数据上训练生成模型，代价往往太高。图像领域的解决办法是 LDM：先训练一个自编码器，把 $$512 \times 512 \times 3$$ 的图像压成 $$64 \times 64 \times 4$$ 的 latent，再在 latent 上训练扩散模型（见 [LDM 篇](/deep-learning/latent-diffusion/)）。自编码器负责“感知压缩”，把人眼不在意的高频细节交给解码器；扩散模型只需要学 latent 的分布，计算量小得多。

三维的情况更极端。一个形状如果用 $$512^3$$ 的 SDF 网格表示，有 1.3 亿个数，大部分还是离表面很远、没有信息的空白；如果用 mesh 表示，顶点和面的数量因物体而异，连接关系是离散的，没法直接放进一个固定大小的网络（见[从场到 mesh 篇第 1.1 节](/deep-learning/3dgen-mesh/#11-为什么不直接生成-mesh)）。所以三维生成几乎必然是两阶段的：

1. **第一阶段：形状 VAE。** 编码器读入从 mesh 采样的点云，输出一个大小固定的 latent；解码器从 latent 还原出一个场（SDF 或 occupancy），在任意点都可以查询。训练时只用三维数据，不需要任何条件。
2. **第二阶段：latent 上的生成模型。** 把训练集里的每个形状都编码成 latent，再训练一个以图像（或文本）为条件的扩散或 rectified flow 模型，学习从噪声生成 latent。
3. **推理**：从噪声出发，按条件生成一个 latent，用 VAE 的解码器解出场，再用 Marching Cubes 取出 mesh。

两阶段的好处和图像里一样：VAE 可以单独训练、单独评测（重建得好不好），生成模型只关心 latent 的分布。不同的地方在于，三维的 latent “应该长成什么样”远没有图像那么显然。

### 1.2 三维 latent 可以长成什么样

图像的 latent 很自然地是一张小图：空间结构保留，只是分辨率降低、通道变多。三维也可以照搬，把形状压成一个小的三维网格，比如 $$16^3 \times C$$。但三维物体只占包围盒里很薄的一层表面，稠密网格的大部分格子都是空的；要想看清细节，网格又要很大，$$64^3$$ 已经是 26 万个 token，DiT 处理不了。于是出现了几种不同的形状：

| latent 的形状 | 例子 | token 有没有位置 | 特点 |
|---|---|---|---|
| 稠密三维网格 | 早期的体素 VAE | 有（规则网格） | 直观；大部分 token 浪费在空白处，分辨率上不去 |
| Triplane | Direct3D | 有（三个平面） | 把三维压到三张二维特征图上，能复用二维网络；平面之间有混叠 |
| 稀疏体素 | TRELLIS、TRELLIS.2 | 有（每个 token 是一个体素） | 只在表面附近存 token，分辨率高；生成要分两步（先结构，后 latent） |
| **vecset** | 3DShape2VecSet、CLAY、Hunyuan3D、TripoSG | **没有** | 一组定长的向量，没有任何空间结构；编码器自己决定每个向量管哪里 |

vecset 的思路是：既然大部分空间是空的，就不要预先规定 token 和空间位置的对应关系，让网络自己学“把容量花在哪里”。一个茶壶的 512 个向量，可能大部分在描述壶嘴和把手；一个立方体的 512 个向量，可能有很多在描述 8 个角。这样，同样数量的 token 比稠密网格紧凑得多。代价是 token 失去了位置：生成模型看到的是一个无序集合，不能像图像那样说“左上角这个 token 管左上角”。第 3 节会说明，这个“没有坐标”是怎样从一个插值公式里自然推出来的；第 7 节再讲它带来的局限。

### 1.3 vecset 这一支的演化

| 时间 | 工作 | 贡献 |
|---|---|---|
| 2022 | 3DILG [[10]](#ref-10) | latent 挂在形状表面附近的一组不规则点上，查询时用核回归插值；点的坐标是 latent 的一部分 |
| 2023 | 3DShape2VecSet [[1]](#ref-1) | 去掉坐标，用交叉注意力代替核回归；FPS 点查询；KL 瓶颈；在 ShapeNet 上用 EDM 扩散生成 |
| 2023 | Michelangelo | 把形状 latent 和 CLIP 的图像、文本特征对齐，用于条件生成 |
| 2024 | CLAY [[2]](#ref-2) | 扩到 15 亿参数、52.7 万个物体；多分辨率 VAE、逐步加长 latent；几何和 PBR 材质分开生成 |
| 2024 | Dora [[3]](#ref-3) | 在尖锐边上加采样点，两路交叉注意力；按棱边数分级评测 |
| 2025 | Hunyuan3D 2.0 [[4]](#ref-4) | 重要性采样、SDF 输出、FLUX 式 DiT；开源权重，带动了整个开源生态 |
| 2025 | TripoSG [[6]](#ref-6) | TSDF 加法线和 eikonal 损失；rectified flow；200 万数据；MoE 扩到约 4B |
| 2025 | Hunyuan3D 2.1、Step1X-3D、Seed3D | 开源训练代码（2.1、Step1X）；工程化的数据管线；和 PBR 贴图模型配套 |
| 2025 | LATTICE [[9]](#ref-9) | VoxSet：latent 锚定在粗体素上，token 有了位置，可以加 RoPE、测试时加 token |

可以看到，从 2024 年开始，变化主要在“规模”和“工程”上：数据从 ShapeNet 的 5 万个变成两百万个，模型从几千万参数变成十几亿，token 从 512 个变成几千个，输出从 occupancy 换成 SDF / TSDF，训练目标从 EDM 换成 rectified flow。VAE 和 DiT 的基本结构，和 3DShape2VecSet 相比变化不大。所以本文先把 3DShape2VecSet 的结构彻底讲清楚（第 3、4、5 节），再看后来的工作各改了哪里（第 6 节）。

### 1.4 模型卡怎么读

大模型的代码没法在 CPU 上跑，也没必要逐行读。第 6 节对每个模型用同一张表描述，固定六行：

| 项 | 回答的问题 |
|---|---|
| **输入** | VAE 编码器读入什么（多少个点、带不带法线）；生成模型的条件是什么（图像、文本，用什么编码器） |
| **3D 表示** | latent 是什么形状（token 数 × 通道数）；解码器输出什么场（occupancy、SDF、TSDF） |
| **网络结构** | VAE 编码器、解码器各几层；生成模型是哪种 Transformer、多少参数 |
| **训练数据** | 用了哪些数据集、清洗后剩多少个物体、怎样封闭化 |
| **推理步骤** | 从一张图到一个 mesh 经过哪几步、用什么采样器、在多大的网格上取 mesh |
| **输出** | 最后交付的是什么（白模 mesh，还是带贴图、带 PBR 的 mesh） |

表后面再写两三条“这个模型和前面的有什么不同”。论文没有写明的数字，表里标“未公开”，不去猜。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$\mathcal P = \{p_j\}_{j=1}^{N}$$ | 输入的表面点云（$$p_j \in \mathbb R^3$$，有时带法线） | `X` | `(B, N, 3)` |
| $$N$$ | 输入点数 | `N` | |
| $$x$$ | 一个查询点（解码时要求场值的位置） | `Q` | `(B, K, 3)` |
| $$\gamma(x)$$ | 坐标的位置编码（傅里叶特征） | `embed(x)` | `(..., d)` |
| $$M$$ | latent 的个数，也叫 token 数、latent 长度 | `m` | |
| $$\mathbf f_i$$；$$\{\mathbf f_i\}_{i=1}^{M}$$ | 第 $$i$$ 个 latent 向量；latent 集合 | `x` | `(B, M, d)` |
| $$d$$ | 网络的宽度（注意力里的通道数） | `d` | |
| $$C_0$$ | KL 瓶颈后每个 latent 的通道数 | `c0` | |
| $$\mathbf z$$ | 瓶颈后的 latent，生成模型的对象 | `z` | `(B, M, C_0)` |
| $$q(\cdot), k(\cdot), v(\cdot)$$ | 注意力里的查询、键、值的线性映射 | | |
| $$o(x)$$；$$s(x)$$ | 解码出的 occupancy；SDF 或 TSDF | `pred` | `(B, K)` |
| $$\delta_{\text T}$$ | TSDF 的截断距离 | `TRUNC` | |
| $$\mathbf c$$ | 生成模型的条件（图像特征） | | `(B, L_c, d_c)` |
| $$t$$ | 扩散或 flow 的时间 | `t` | |

几点说明：

- **token 数和通道数。** 论文里说“latent 长度 2048”或“2048 个 token”，指的都是 $$M = 2048$$；说“latent 维度 64”指 $$C_0 = 64$$。latent 的总数值个数是 $$M \times C_0$$，比如 TripoSG 的 $$2048 \times 64 = 131{,}072$$ 个数，和一张 $$64 \times 64 \times 32$$ 的图像 latent 差不多大。
- **宽度和瓶颈。** 网络内部的宽度 $$d$$（比如 512、768）远大于瓶颈的 $$C_0$$。编码器在宽度 $$d$$ 下工作，最后用一个线性层压到 $$C_0$$；解码器先用一个线性层升回 $$d$$。生成模型看到的是 $$C_0$$ 维的 $$\mathbf z$$。
- **SDF 的符号。** 和上一篇一样，SDF 在物体里面为负、外面为正（见[从场到 mesh 篇第 2 节](/deep-learning/3dgen-mesh/#2-符号约定)）。occupancy 里面为 1、外面为 0。
- **时间的方向。** rectified flow 的论文对 $$t = 0$$ 是噪声还是数据有两种约定，本文统一用 $$t = 0$$ 为噪声、$$t = 1$$ 为数据，引用论文公式时会换算过来。


## 3. 从插值到交叉注意力

这一节回答本文最核心的问题：一组不带坐标的向量，凭什么能表示一个三维形状？3DShape2VecSet 的论文 [[1]](#ref-1) 是从插值讲起的，它的推导很短，但把 vecset 的本质说得很清楚。

### 3.1 RBF 插值

先看一个老办法。给定空间中的一组锚点 $$x_1, \dots, x_M$$ 和每个锚点上的一个权重 $$\lambda_i$$，**径向基函数**（radial basis function，RBF）插值把一个场写成：

<span id="eq-1"></span>

$$
o(x) = \sum_{i=1}^{M} \lambda_i\, \varphi(x, x_i), \qquad \varphi(x, x_i) = \exp\!\Big(-\frac{\lVert x - x_i \rVert^2}{2\sigma^2}\Big) \tag{1}
$$

$$\varphi$$ 是一个以锚点为中心的“小山包”（这里用高斯核，$$\sigma$$ 控制山包的宽度）。每个锚点在自己附近贡献 $$\lambda_i$$ 那么大的值，离得越远贡献越小。只要锚点足够多、权重选得合适，这个和可以逼近任意光滑的场，比如一个形状的 occupancy 或 SDF。

这时，“一个形状”就由集合 $$\{(x_i, \lambda_i)\}_{i=1}^{M}$$ 表示：每个元素是一个坐标加一个标量。这个表示有两个问题：每个锚点只带一个标量，表达能力很弱，要上千个锚点才能描述一个复杂的形状；核函数的形状是写死的，所有锚点都是同样宽度的圆山包，棱角这种“一侧高、一侧低”的结构很难用圆山包拼出来。

### 3.2 3DILG：给每个锚点一个特征向量

3DILG [[10]](#ref-10) 做了两处改动：把标量 $$\lambda_i$$ 换成一个 $$C$$ 维的特征向量 $$\mathbf f_i$$，把直接求和换成归一化的**核回归**（Nadaraya–Watson 形式），最后用一个小 MLP 把插值出来的特征变成 occupancy：

<span id="eq-2"></span>

$$
\mathbf f(x) = \frac{\sum_{i} \varphi(x, x_i)\, \mathbf f_i}{\sum_{j} \varphi(x, x_j)}, \qquad o(x) = \mathrm{MLP}\big(\mathbf f(x)\big) \tag{2}
$$

归一化让 $$\mathbf f(x)$$ 成为锚点特征的加权平均，权重加起来为 1；MLP 负责把特征翻译成场值。锚点 $$x_i$$ 从表面点云里用最远点采样（farthest point sampling，FPS：每次选离已选点集最远的点，选出的点在表面上分布均匀）挑出来，特征 $$\mathbf f_i$$ 由编码器从附近的点算出。所以 3DILG 的 latent 是“不规则网格”：一组坐标，每个坐标挂一个向量。

这个表示比 RBF 强得多，但做生成时有一个麻烦：latent 里既有连续的特征，又有坐标。生成模型要同时生成“锚点放在哪里”和“锚点上的特征是什么”，两者的性质和尺度都不一样，处理起来很别扭。

### 3.3 去掉坐标：交叉注意力

3DShape2VecSet 的一步是：**把坐标从 latent 里拿掉，让核函数自己从特征里学出来。** 具体做法是把式 (2) 的核 $$\varphi(x, x_i)$$ 换成查询点和特征之间的点积相似度：

<span id="eq-3"></span>

$$
\mathbf f(x) = \sum_{i=1}^{M} \frac{\exp\!\big(q(\gamma(x))^\top k(\mathbf f_i) / \sqrt d\big)}{\sum_{j} \exp\!\big(q(\gamma(x))^\top k(\mathbf f_j) / \sqrt d\big)}\; v(\mathbf f_i), \qquad o(x) = \mathrm{MLP}\big(\mathbf f(x)\big) \tag{3}
$$

其中 $$\gamma(x)$$ 是查询点坐标的位置编码，$$q, k, v$$ 是三个线性映射。对照式 (2)：

| | 3DILG 式 (2) | 3DShape2VecSet 式 (3) |
|---|---|---|
| latent | $$\{(x_i, \mathbf f_i)\}$$：坐标加特征 | $$\{\mathbf f_i\}$$：只有特征 |
| 核（未归一化） | $$\varphi(x, x_i)$$，形状固定 | $$\exp(q(\gamma(x))^\top k(\mathbf f_i)/\sqrt d)$$，由 $$k$$ 学出 |
| 归一化 | 除以核的和 | softmax |
| 被平均的值 | $$\mathbf f_i$$ | $$v(\mathbf f_i)$$ |

式 (3) 正是一次**交叉注意力**（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）：查询来自空间中的点 $$x$$，键和值来自 latent 集合。原来写在 $$x_i$$ 里的“这个锚点在哪里”，现在要编码进 $$\mathbf f_i$$，再由 $$k(\mathbf f_i)$$ 取出来。latent 只剩下一组向量，这就是 vecset 名字的由来。

### 3.4 高斯核回归恰好是一种交叉注意力

“位置可以编码进特征”听起来有点玄，其实可以精确地验证：式 (2) 里的高斯核回归，就是式 (3) 的一个特例。把高斯核的指数展开：

<span id="eq-4"></span>

$$
-\frac{\lVert x - x_i\rVert^2}{2\sigma^2} = \underbrace{\frac{x^\top x_i}{\sigma^2} - \frac{\lVert x_i\rVert^2}{2\sigma^2}}_{\text{和 } i \text{ 有关}} \;-\; \underbrace{\frac{\lVert x\rVert^2}{2\sigma^2}}_{\text{和 } i \text{ 无关}} \tag{4}
$$

式 (2) 是归一化的加权平均，分子分母同乘一个和 $$i$$ 无关的因子不改变结果，所以最后一项可以直接丢掉。于是高斯核回归的权重是：

<span id="eq-5"></span>

$$
\frac{\varphi(x, x_i)}{\sum_j \varphi(x, x_j)} = \mathrm{softmax}_i\Big(\frac{x^\top x_i}{\sigma^2} - \frac{\lVert x_i\rVert^2}{2\sigma^2}\Big) = \mathrm{softmax}_i\big(\tilde q(x)^\top \tilde k_i\big) \tag{5}
$$

其中 $$\tilde q(x) = (x,\ 1)$$，$$\tilde k_i = \big(x_i / \sigma^2,\ -\lVert x_i\rVert^2 / (2\sigma^2)\big)$$。也就是说，只要查询是坐标加一个常数 1，键是锚点坐标的一个简单函数，softmax（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）注意力就**完全等于**高斯核回归。在式 (3) 里，$$k(\mathbf f_i)$$ 是特征的线性映射，只要编码器把 $$x_i / \sigma^2$$ 和 $$-\lVert x_i\rVert^2/(2\sigma^2)$$ 存在 $$\mathbf f_i$$ 的某几个通道里，交叉注意力就能还原 3DILG。

反过来，交叉注意力能表示的东西比高斯核多得多：

- **宽度可以不同。** 键的尺度决定核的宽窄：$$\tilde k_i$$ 整体放大，等价于 $$\sigma$$ 变小、山包变窄。每个 latent 可以有自己的宽度，平坦的大面用宽核，细节用窄核。
- **形状可以不是圆的。** 如果键里只有线性项、没有那个 $$-\lVert x_i\rVert^2$$ 的偏置，softmax 选出的不是“离 $$x_i$$ 最近的区域”，而是“沿某个方向最远的区域”，即一个半空间。棱角两侧的两个面可以由两个这样的“半空间核”描述。
- **位置编码让核更复杂。** 实际的 $$q(\gamma(x))$$ 不是坐标本身，而是坐标的傅里叶特征（第 4.2 节，见[NeRF 篇第 5.2 节](/deep-learning/nerf/#52-编码公式)）的线性映射，点积就成了坐标的三角多项式，核可以是各种形状。
- **多头就是多组核。** 多头注意力（见[Transformer 篇第 3.3 节](/deep-learning/transformer-study/#33-encoder-的结构)）里每个头有自己的 $$q, k, v$$，相当于同一组 latent 用几种不同的核同时插值，再把结果拼起来。

[第 8.4 节](#84-注意力是局部的吗)的二维实验里，训练好的解码器的注意力权重大多数时候确实集中在查询点附近的几个 latent 上（$$M = 16$$ 时，78% 的查询点把最大的权重给了离自己最近的 latent），像一组宽窄不一的 RBF；但每个头平均要看 3–7 个 latent，token 越多越不局部。

### 3.5 集合和置换不变

式 (3) 对 $$i$$ 求和，所以把 latent 的顺序任意打乱，$$\mathbf f(x)$$ 不变。解码器在交叉注意力之前还有几层自注意力（第 4.5 节），自注意力不加位置编码时是**置换等变**的：输入顺序打乱，输出按同样的方式打乱，不改变每个元素本身。两者合起来，整个解码器对 latent 集合是置换不变的。这有三个直接的后果：

1. **latent 是一个集合，不是一个序列。** 同一个形状的 latent，任意排列都是同一个东西。生成模型面对的是“集合上的分布”。
2. **生成模型不加位置编码。** 去噪网络如果加了位置编码，就会把“第 1 个 token”和“第 2 个 token”区别对待，可训练数据里的顺序本来就是随意的（由 FPS 的起点决定）。所以 vecset 的 DiT 不加位置编码，它对输入是置换等变的，输出的速度或噪声跟着输入一起排列，正好匹配。Hunyuan3D 2.0 的论文明确写了这一点 [[4]](#ref-4)。
3. **token 数可以变。** 解码器里没有任何东西依赖 $$M$$ 的具体值，$$M = 512$$ 训练的解码器也能接收 $$M = 2048$$ 的 latent（效果好不好另说，第 4.7 节）。这是 vecset 能做多分辨率训练、测试时加 token 的基础。

### 3.6 手算一遍：两个 latent 的解码

用一维的例子把式 (5) 算一遍。两个锚点 $$x_1 = -0.5$$、$$x_2 = 0.5$$，$$\sigma^2 = 0.1$$，值 $$v_1 = -1$$（里面）、$$v_2 = +1$$（外面）。在查询点 $$x = 0.2$$ 处：

- 键：$$\tilde k_1 = (-0.5/0.1,\ -0.25/0.2) = (-5,\ -1.25)$$，$$\tilde k_2 = (5,\ -1.25)$$；查询 $$\tilde q = (0.2,\ 1)$$。
- 点积：$$\tilde q^\top \tilde k_1 = -1 - 1.25 = -2.25$$，$$\tilde q^\top \tilde k_2 = 1 - 1.25 = -0.25$$。
- softmax：$$w_2 = 1/(1 + e^{-2}) = 0.881$$，$$w_1 = 0.119$$。
- 输出：$$0.881 \times 1 + 0.119 \times (-1) = 0.762$$。

直接用高斯核核对：$$\varphi_1 = \exp(-0.7^2/0.2) = e^{-2.45}$$，$$\varphi_2 = \exp(-0.3^2/0.2) = e^{-0.45}$$，比值 $$\varphi_1/\varphi_2 = e^{-2}$$，归一化后同样是 $$0.119$$ 和 $$0.881$$。查询点越过两个锚点的中点 $$x = 0$$ 时，两个点积相等，输出过零，这里就是“表面”。如果把 $$\tilde k_2$$ 整体乘 2，相当于第二个锚点的核变窄、而且偏置更大，零点会移到别的地方：表面的位置由键决定，而键是 latent 的函数。

## 4. Vecset VAE

这一节把 vecset VAE 的每个部件拆开。结构以 3DShape2VecSet [[1]](#ref-1) 为主线，后来的工作在哪一步做了什么改动，就在哪一步说明。

### 4.1 整体结构

<figure class="g3-fig">
<svg viewBox="0 0 820 300" role="img" aria-label="vecset VAE 的结构">
  <rect x="10" y="30" width="110" height="64" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="65" y="56" text-anchor="middle" class="lab">表面点云</text>
  <text x="65" y="75" text-anchor="middle" class="sm">N 个点（带法线）</text>
  <rect x="150" y="30" width="110" height="64" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="205" y="56" text-anchor="middle" class="lab">FPS</text>
  <text x="205" y="75" text-anchor="middle" class="sm">选 M 个点当查询</text>
  <rect x="290" y="30" width="130" height="64" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="355" y="56" text-anchor="middle" class="lab">交叉注意力</text>
  <text x="355" y="75" text-anchor="middle" class="sm">M 个查询 ← N 个点</text>
  <rect x="450" y="30" width="120" height="64" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="510" y="56" text-anchor="middle" class="lab">自注意力 ×L₁</text>
  <text x="510" y="75" text-anchor="middle" class="sm">M 个 token 之间</text>
  <rect x="600" y="30" width="200" height="64" rx="8" fill="#f3eefb" stroke="#6b46c1"/>
  <text x="700" y="56" text-anchor="middle" class="lab">KL 瓶颈：d → C₀</text>
  <text x="700" y="75" text-anchor="middle" class="sm">z = μ + σε，形状 M × C₀</text>
  <line x1="120" y1="62" x2="148" y2="62" stroke="#667085" marker-end="url(#ar)"/>
  <line x1="260" y1="62" x2="288" y2="62" stroke="#667085" marker-end="url(#ar)"/>
  <line x1="420" y1="62" x2="448" y2="62" stroke="#667085" marker-end="url(#ar)"/>
  <line x1="570" y1="62" x2="598" y2="62" stroke="#667085" marker-end="url(#ar)"/>
  <path d="M65 94 C65 120 330 112 340 92" fill="none" stroke="#667085" stroke-dasharray="4 3" marker-end="url(#ar)"/>
  <text x="150" y="122" class="sm">全部 N 个点作为键和值</text>
  <rect x="600" y="170" width="200" height="64" rx="8" fill="#f3eefb" stroke="#6b46c1"/>
  <text x="700" y="196" text-anchor="middle" class="lab">线性层：C₀ → d</text>
  <text x="700" y="215" text-anchor="middle" class="sm">生成模型生成的就是 z</text>
  <rect x="450" y="170" width="120" height="64" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="510" y="196" text-anchor="middle" class="lab">自注意力 ×L₂</text>
  <text x="510" y="215" text-anchor="middle" class="sm">每个形状算一次</text>
  <rect x="290" y="170" width="130" height="64" rx="8" fill="#fff7e6" stroke="#b7791f"/>
  <text x="355" y="196" text-anchor="middle" class="lab">交叉注意力</text>
  <text x="355" y="215" text-anchor="middle" class="sm">查询点 x ← M 个 token</text>
  <rect x="150" y="170" width="110" height="64" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="205" y="196" text-anchor="middle" class="lab">MLP</text>
  <text x="205" y="215" text-anchor="middle" class="sm">输出场值</text>
  <rect x="10" y="170" width="110" height="64" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="65" y="196" text-anchor="middle" class="lab">o(x) 或 s(x)</text>
  <text x="65" y="215" text-anchor="middle" class="sm">occupancy / SDF</text>
  <line x1="700" y1="94" x2="700" y2="168" stroke="#667085" marker-end="url(#ar)"/>
  <line x1="600" y1="202" x2="572" y2="202" stroke="#667085" marker-end="url(#ar)"/>
  <line x1="450" y1="202" x2="422" y2="202" stroke="#667085" marker-end="url(#ar)"/>
  <line x1="290" y1="202" x2="262" y2="202" stroke="#667085" marker-end="url(#ar)"/>
  <line x1="150" y1="202" x2="122" y2="202" stroke="#667085" marker-end="url(#ar)"/>
  <rect x="290" y="258" width="130" height="30" rx="6" fill="#ffffff" stroke="#667085" stroke-dasharray="4 3"/>
  <text x="355" y="278" text-anchor="middle" class="sm">查询点 x 的位置编码</text>
  <line x1="355" y1="258" x2="355" y2="236" stroke="#667085" marker-end="url(#ar)"/>
  <text x="20" y="18" class="acc">编码器（训练 VAE 时用；生成时只在准备训练数据时用）</text>
  <text x="20" y="160" class="acc">解码器（推理时把生成的 z 变成场）</text>
  <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#667085"/></marker></defs>
</svg>
<figcaption>图 1：vecset VAE。上排是编码器：FPS 选出的 M 个点当查询，对全部 N 个点做交叉注意力，再经过几层自注意力和 KL 瓶颈得到 M × C₀ 的 z。下排是解码器：z 升维后经过自注意力，空间中每个查询点对 M 个 token 做一次交叉注意力，MLP 输出场值。</figcaption>
</figure>

图 1 是 vecset VAE 的完整结构。用一个具体的配置把张量的形状走一遍（数字取自 TripoSG [[6]](#ref-6) 的设置，网络宽度 $$d$$ 论文没有写，这里假设 $$d = 768$$ 只为说明形状）：

1. 输入 $$N = 20{,}480$$ 个带法线的表面点，形状 `(20480, 6)`；位置编码后线性映射到宽度 $$d$$，得到 `(20480, 768)`。
2. FPS 从中选 $$M = 2048$$ 个点，取出它们的嵌入作为查询，`(2048, 768)`。
3. 一层交叉注意力：2048 个查询对 20,480 个点做注意力，输出 `(2048, 768)`。
4. 若干层自注意力（TripoSG 编码器共 8 层），形状不变。
5. 线性层输出均值和对数方差，各 `(2048, 64)`；采样得到 $$\mathbf z$$，`(2048, 64)`。这就是生成模型要生成的东西。
6. 解码器：线性层升回 `(2048, 768)`，若干层自注意力（TripoSG 解码器共 16 层）。
7. 对任意 $$K$$ 个查询点，位置编码后做一次交叉注意力，`(K, 768)`，再用 MLP 输出 `(K,)` 个 SDF 值。

编码器的计算量主要在第 3 步（$$M \times N$$ 的注意力矩阵），解码器的计算量主要在第 6 步（每个形状算一次，$$M^2$$）和第 7 步（每个查询点都要算，取 mesh 时查询点极多，见第 4.8 节）。

### 4.2 输入点和位置编码

**输入点。** 编码器的输入是从（封闭化之后的）mesh 表面按面积均匀采样的点，采样方法见[从场到 mesh 篇第 4.4 节](/deep-learning/3dgen-mesh/#44-表面采样vae-的输入)。点数各家不同：3DShape2VecSet 用 2048 个，CLAY 每次随机用 2048、4096 或 8192 个，TripoSG 用 20,480 个。后来的工作基本都带上法线：法线告诉编码器表面朝哪边，对区分薄片两侧、恢复棱角都有帮助。Hunyuan3D 2.0 和 Dora 还会在棱角附近多采样一些点（第 4.9 节）。

**位置编码。** 坐标是三个实数，直接线性映射到高维，网络很难表示高频的细节（频谱偏置，见[NeRF 篇第 5.1 节](/deep-learning/nerf/#51-mlp-学不到高频)）。vecset 用傅里叶特征（见[NeRF 篇第 5.2 节](/deep-learning/nerf/#52-编码公式)）：

<span id="eq-6"></span>

$$
\gamma(p) = \big(p,\ \sin(2^0\pi p),\ \cos(2^0\pi p),\ \dots,\ \sin(2^{F-1}\pi p),\ \cos(2^{F-1}\pi p)\big) \tag{6}
$$

每个坐标分量各自展开 $$F$$ 个频率，三维坐标得到 $$3 + 6F$$ 维，再线性映射到宽度 $$d$$。同一个 $$\gamma$$ 既用在编码器的输入点上，也用在解码器的查询点上：第 3.4 节说过，交叉注意力的“核”是 $$q(\gamma(x))$$ 和 $$k(\mathbf f_i)$$ 的点积，所以 $$\gamma$$ 的频率决定了核最细能有多细。

注意这里的位置编码是**输入点和查询点的坐标编码**，和第 3.5 节说的“latent token 不加位置编码”是两回事：前者把“这个点在哪里”告诉网络，后者是说 latent 之间没有顺序。

### 4.3 编码器：谁当查询

编码器要把 $$N$$ 个点压缩成 $$M$$ 个向量。用交叉注意力做这件事，就要先有 $$M$$ 个查询向量，让它们去“读”点云。3DShape2VecSet 比较了两种查询：

**可学习查询**（learnable queries）。$$M$$ 个查询是网络参数，对所有形状都一样：

<span id="eq-7"></span>

$$
\{\mathbf f_i\} = \mathrm{CrossAttn}\big(L,\ \gamma(\mathcal P)\big), \qquad L \in \mathbb R^{M \times d} \text{ 是可学习参数} \tag{7}
$$

这和 Perceiver、Flamingo 的 Perceiver Resampler（见[LLaVA 篇第 9.1 节](/deep-learning/llava/#91-flamingo交叉注意力插在-llm-内部)）是同一个思路：用固定数量的“槽”去汇总长度可变的输入。

**点查询**（point queries）。用 FPS 从输入点云中选出 $$M$$ 个点 $$\mathcal P_0$$，把它们的位置编码当作查询：

<span id="eq-8"></span>

$$
\mathcal P_0 = \mathrm{FPS}(\mathcal P, M), \qquad \{\mathbf f_i\} = \mathrm{CrossAttn}\big(\gamma(\mathcal P_0),\ \gamma(\mathcal P)\big) \tag{8}
$$

论文的结果是点查询在所有类别上都更好 [[1]](#ref-1)，后来的工作几乎全部用点查询。原因可以从第 3 节的角度理解：

- **初始化就是一组分布均匀的锚点。** FPS 选出的点均匀铺在表面上，每个查询从一开始就“站在”某个位置，自然会主要去读附近的点。这相当于 3DILG 的不规则网格，只是坐标之后被吸收进了特征。可学习查询对所有形状都一样，要靠注意力自己学会分工。
- **随形状自适应。** 点查询的位置跟着形状走：茶壶的查询铺在茶壶表面上，椅子的查询铺在椅子表面上。可学习查询是固定的，不论形状如何都在同样的“位置”提问。
- **$$M$$ 可以随时改。** 可学习查询的个数是网络结构的一部分，训练时定了就不能改；点查询只要 FPS 多选或少选几个点即可。第 4.7 节的可变 token 训练依赖这一点。

TripoSG 的写法几乎和式 (8) 一样：把输入点云的一个子集当作初始的 latent 查询（论文式 (21)）[[6]](#ref-6)。Hunyuan3D 2.0 分别对均匀采样点和曲率/棱边重要性采样点做 FPS，再把两组查询拼起来 [[4]](#ref-4)。

FPS 本身是一个简单的贪心算法：从任意一个点开始，每次选离“已选点集”最远的点，直到选够 $$M$$ 个。它的结果依赖起点，所以同一个形状的 latent 顺序（甚至内容）会随起点略有不同，这也是第 3.5 节说“顺序本来就是随意的”的原因。

交叉注意力之后，3DShape2VecSet 直接接 KL 瓶颈；后来的工作在中间加了若干层自注意力，让 token 之间交换信息（TripoSG 和 Dora 的编码器都是 8 层）[[6]](#ref-6) [[3]](#ref-3)。

### 4.4 KL 瓶颈

编码器的输出是 $$M$$ 个宽度为 $$d$$ 的向量。如果直接让生成模型生成它，维度太高、分布也没有约束。vecset 用和 LDM 一样的 KL 正则（见[LDM 篇第 5.2 节](/deep-learning/latent-diffusion/#52-两种正则kl-reg-和-vq-reg)）：两个线性层把每个向量映射到 $$C_0$$ 维的均值和对数方差，重参数化采样（见 [VAE 篇](/deep-learning/generative-models-1-vae/)）：

<span id="eq-9"></span>

$$
\boldsymbol\mu_i = W_\mu \mathbf f_i,\quad \log\boldsymbol\sigma_i^2 = W_\sigma \mathbf f_i,\quad \mathbf z_i = \boldsymbol\mu_i + \boldsymbol\sigma_i \odot \boldsymbol\epsilon,\ \ \boldsymbol\epsilon \sim \mathcal N(0, I) \tag{9}
$$

KL 项对所有 $$M$$ 个 token、$$C_0$$ 个通道取平均：

<span id="eq-10"></span>

$$
\mathcal L_{\text{KL}} = \frac{1}{M C_0}\sum_{i=1}^{M}\sum_{c=1}^{C_0} \frac12\big(\mu_{ic}^2 + \sigma_{ic}^2 - \log\sigma_{ic}^2 - 1\big) \tag{10}
$$

权重很小，3DShape2VecSet 和 TripoSG 都用 0.001 [[1]](#ref-1) [[6]](#ref-6)，Dora 也是 0.001 [[3]](#ref-3)。KL 在这里的作用和 LDM 一样：不是为了让 latent 真的服从标准正态，而是给 latent 的尺度一个约束，防止编码器把信息塞进数值极大或极小的方向，让第二阶段的生成模型好学。

**$$C_0$$ 和 $$M$$ 哪个更重要？** 3DShape2VecSet 在 ShapeNet 上做了两组消融 [[1]](#ref-1)。三个重建指标：IoU 是重建形状和真实形状的体积交并比；Chamfer 距离是两个表面采样点集之间“每个点到另一组最近点的平均距离”，越低越好；F-score 是在一个距离阈值下，两组点互相“找得到近邻”的比例（精确率和召回率的调和平均），越高越好。

| 变量 | 取值 | IoU | Chamfer | F-score |
|---|---|---|---|---|
| $$M$$（$$C_0$$ 固定） | 512 | 0.965 | 0.038 | 0.970 |
| | 256 | 0.956 | 0.039 | 0.965 |
| | 128 | 0.940 | 0.043 | 0.953 |
| | 64 | 0.916 | 0.049 | 0.929 |
| $$C_0$$（$$M = 512$$） | 1 | 0.727 | 0.133 | 0.703 |
| | 2 | 0.816 | 0.087 | 0.815 |
| | 4 | 0.957 | 0.038 | 0.967 |
| | 8 / 16 / 32 / 64 | 0.960 / 0.962 / 0.963 / 0.964 | 0.038 | — |

两点值得注意。第一，重建质量在 $$C_0 \ge 4$$ 之后几乎不再提高，而减少 token 数的损失是持续的：**信息主要靠 token 的个数，而不是每个 token 的通道数。** 第二，重建好不代表生成好。论文的无条件生成实验里（Surface-FPD 和 Rendering-FID，越低越好），$$C_0 = 8$$ 是 2.71 / 28.25，$$C_0 = 16$$ 是 1.87 / 27.26，$$C_0 = 32$$ 最好，0.76 / 17.08，$$C_0 = 64$$ 反而变差，0.97 / 24.24。通道太少，latent 里每个数都承载太多信息，分布很“尖”，生成模型难学；通道太多，冗余的维度里全是 KL 压出来的噪声，生成模型要花力气去拟合这些没有意义的方向。这个“重建和生成之间的折中”和图像 LDM 里选压缩倍数是同一个问题（见[LDM 篇第 6 节](/deep-learning/latent-diffusion/#6-压缩倍数-f-怎么选)）。后来的大模型普遍用 $$C_0 = 64$$（CLAY、TripoSG），配合大得多的 $$M$$。

### 4.5 解码器

解码器把 $$\mathbf z$$ 变回一个能在任意点查询的场，分两段：

1. **对 token 做自注意力**（每个形状算一次）。线性层把 $$\mathbf z$$ 升回宽度 $$d$$，经过 $$L_2$$ 层不加位置编码的自注意力。这一步让 token 之间交换信息：一个描述壶嘴的 token 可以“知道”壶身在哪里。它的计算量是 $$O(L_2 M^2 d)$$，和查询点的个数无关。CLAY 的解码器有 24 层，TripoSG 和 Dora 是 16 层 [[2]](#ref-2) [[6]](#ref-6) [[3]](#ref-3)。
2. **查询点对 token 做交叉注意力**（每个查询点算一次）。查询点 $$x$$ 位置编码后，对 $$M$$ 个 token 做一次交叉注意力（式 (3)），再用一个小 MLP 输出场值。每个查询点的计算量是 $$O(M d)$$，查询点之间互相独立，可以任意并行。

编码器和解码器的层数不对称（TripoSG 是 8 层对 16 层），因为两者的任务不一样：编码器只需要把信息“搬”进 token，解码器要从 token 里把整个场重建出来。生成时只用到解码器，它的质量直接决定最后的 mesh。

Hunyuan3D 2.0 把第 2 段叫作 point perceiver：查询来自一个 $$H \times W \times D$$ 的三维网格上的点，对 token 做交叉注意力，再用线性层输出 SDF [[4]](#ref-4)。名字不同，做的事情一样。

### 4.6 输出和损失：occupancy、SDF 还是 TSDF

解码器输出什么场，决定了用什么损失、用什么阈值取 mesh。三种场的定义见[从场到 mesh 篇第 3 节](/deep-learning/3dgen-mesh/#3-三维形状的几种表示)，这里只看它们在 vecset VAE 里的用法。

**Occupancy**（3DShape2VecSet、CLAY）。输出一个 logit，用二元交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）监督：

<span id="eq-11"></span>

$$
\mathcal L_{\text{occ}} = \mathbb E_{x}\big[\mathrm{BCE}\big(\hat o(x),\ o(x)\big)\big] \tag{11}
$$

3DShape2VecSet 每次迭代在 $$[-1, 1]^3$$ 里均匀采 1024 个查询点，在表面附近再采 1024 个 [[1]](#ref-1)（两类查询点的作用见[从场到 mesh 篇第 4.5 节](/deep-learning/3dgen-mesh/#45-查询点和标签vae-的监督)）。取 mesh 时在网格上查询，取 0.5（logit 为 0）的等值面。occupancy 的问题是：标签在表面处是一个跳变，表面的位置只能精确到“相邻两个采样点之间”，网络在这里的输出是一个从 0 到 1 的陡坡，坡的位置和形状都不稳定。

**SDF**（Hunyuan3D 2.0）。输出到表面的有向距离，用 MSE 监督 [[4]](#ref-4)：

<span id="eq-12"></span>

$$
\mathcal L_{\text{sdf}} = \mathbb E_{x}\big[(\hat s(x) - s(x))^2\big] + \gamma\, \mathcal L_{\text{KL}} \tag{12}
$$

SDF 在表面附近是连续变化的，零点的位置由两侧的数值共同决定，Marching Cubes 的线性插值也更准（见[从场到 mesh 篇第 5.2 节](/deep-learning/3dgen-mesh/#52-marching-cubes)）。

**TSDF**（TripoSG、Step1X-3D、Seed3D）。把 SDF 截断到 $$[-\delta_{\text T}, \delta_{\text T}]$$。离表面很远的点，精确距离对取 mesh 没有用，却要占用网络的容量（远处的 SDF 数值大，在 MSE 里权重也大）；截断后，网络只需要在表面附近精确，远处只要符号对。TripoSG 的完整损失是 [[6]](#ref-6)：

<span id="eq-13"></span>

$$
\mathcal L = \mathcal L_{\text{sdf}} + \lambda_{\text{sn}}\mathcal L_{\text{sn}} + \lambda_{\text{eik}}\mathcal L_{\text{eik}} + \lambda_{\text{kl}}\mathcal L_{\text{KL}} \tag{13}
$$

<span id="eq-14"></span>

$$
\mathcal L_{\text{sdf}} = \lvert s - \hat s\rvert + (s - \hat s)^2, \qquad \mathcal L_{\text{sn}} = 1 - \cos\big(\nabla \hat s,\ \hat{\mathbf n}\big), \qquad \mathcal L_{\text{eik}} = \big(\lVert\nabla\hat s\rVert - 1\big)^2 \tag{14}
$$

权重是 $$\lambda_{\text{sn}} = 10$$、$$\lambda_{\text{eik}} = 0.1$$、$$\lambda_{\text{kl}} = 0.001$$。各项的作用：

- $$\mathcal L_{\text{sdf}}$$：L1 加 L2。L1 对小误差的梯度不衰减，让表面附近的值精确；L2 对大误差惩罚更重。
- $$\mathcal L_{\text{sn}}$$：表面法线损失。在表面点上，SDF 的梯度方向应该等于 mesh 的法线 $$\hat{\mathbf n}$$。$$\nabla\hat s$$ 是网络输出对输入坐标的梯度，用自动微分算出。这一项直接约束表面的朝向，对恢复平面、棱角很有效。
- $$\mathcal L_{\text{eik}}$$：eikonal 损失，要求梯度的模长为 1，这是 SDF 的定义性质（见[从场到 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)）。它防止网络输出一个“符号对、但数值不是距离”的场。

监督点有三类，每个样本各 8192 个：近表面点、空间均匀点、表面点 [[6]](#ref-6)。TripoSG 的消融（Chamfer 越低越好，法线一致性 N.C. 越高越好）[[6]](#ref-6)：

| VAE 的输出和损失 | Chamfer ↓ | N.C. ↑ |
|---|---|---|
| occupancy | 4.59 | 0.952 |
| SDF | 4.60 | 0.955 |
| SDF + 法线 | 4.56 | 0.956 |
| SDF + 法线 + eikonal | 4.57 | 0.957 |
| 同上，换成 TripoSG 的完整数据 | 4.51 | 0.958 |

从数字看，换成 SDF 对 Chamfer 几乎没有影响，法线一致性有小幅提升；论文的主要论据是定性的：occupancy 解码的表面有阶梯状的走样和漂浮的碎片，SDF 加法线损失的表面更平滑 [[6]](#ref-6)。最后一行说明，数据的影响比损失的选择更大。

### 4.7 可变的 token 数

第 3.5 节说过，vecset 的解码器不依赖 $$M$$ 的具体值；第 4.3 节说过，点查询的 $$M$$ 只要改 FPS 的采样数。于是一个 VAE 可以同时支持多种 token 数，做法是**训练时随机取 $$M$$**：

| 模型 | 训练时的 token 数 | 说明 |
|---|---|---|
| CLAY | $$M = N/4$$，$$N \in \{2048, 4096, 8192\}$$，即 512、1024、2048 | 输入点数也一起变 [[2]](#ref-2) |
| Dora | 256 到 1280 之间随机 | 沿用 CLAY 的多分辨率策略 [[3]](#ref-3) |
| Hunyuan3D 2.0 | 从一个预设的集合里随机取 | 发布版最长 3072 [[4]](#ref-4) |
| TripoSG | $$\{512, 2048\}$$ | 推理时直接用 4096 个，不重新训练 VAE [[6]](#ref-6) |

为什么要这样做？主要是为了第二阶段：生成模型的计算量和 token 数的平方成正比，先用少的 token 训练、再逐步加长（CLAY 512 → 1024 → 2048，TripoSG 512 → 2048 → 4096），能省很多算力，而这要求 VAE 对每种长度都能编码、解码。第 4.4 节的消融也说明，token 越多重建越好，逐步加长相当于从粗到细地学习。

TripoSG 能直接外推到 4096 个 token，是因为 token 之间没有位置编码，解码器只看到“更多、更密的锚点”；但外推的效果要看生成模型能不能生成好这么长的集合，所以它的生成模型在 4096 个 token 上又做了一个阶段的训练（第 6.7 节）。

### 4.8 从 latent 到 mesh：要查询多少个点

推理的最后一步，要在一个三维网格上查询解码器，得到场值，再用 Marching Cubes 取 mesh。网格的分辨率决定了 mesh 的细节上限：CLAY 在 $$512^3$$ 的网格上查询 [[2]](#ref-2)，开源模型常用 256 到 512。

这一步的计算量很容易被低估。$$512^3$$ 是 1.34 亿个查询点，每个点都要对 $$M$$ 个 token 做一次交叉注意力。一次交叉注意力大约要 $$2Md$$ 次乘加（算 $$M$$ 个点积，再对 $$M$$ 个值加权求和），取 $$M = 2048$$、$$d = 768$$，每个点约 300 万次乘加，全部查询点合计约 $$4 \times 10^{14}$$ 次，还没算 MLP 和多头的开销。这比生成模型本身几十步的计算量还大。

所以实际的实现都不会在稠密网格上逐点查询，而是由粗到细：先在低分辨率网格上查询，找出表面经过的格子，只在这些格子附近加密（见[从场到 mesh 篇第 7.2 节](/deep-learning/3dgen-mesh/#72-由粗到细的查询)）。表面只占空间的很小一部分，查询点可以减少一到两个数量级。Hunyuan3D 2.0 的开源仓库里提供了 FlashVDM 加速，在层次化解码之外，还利用注意力的局部性，让每个区域的查询只和一部分 token 计算（第 3.4 节说过，注意力权重大多集中在附近的几个 token 上）。这几步之后，解码可以在几秒内完成。

### 4.9 棱边采样和双路交叉注意力：Dora

均匀采样的点云有一个问题：尖锐的棱只占表面积的很小一部分，落在上面的点很少，FPS 选出的查询更少。编码器几乎“看不到”棱，解码出来的棱自然是圆的。Dora [[3]](#ref-3) 的改进分两步。

**棱边采样**（sharp edge sampling，SES）。对 mesh 的每条边 $$e$$，算它两侧两个面法线的夹角（二面角）：

<span id="eq-15"></span>

$$
\theta_e = \arccos\frac{\mathbf n_{f_1}^\top \mathbf n_{f_2}}{\lVert\mathbf n_{f_1}\rVert\,\lVert\mathbf n_{f_2}\rVert} \tag{15}
$$

二面角大于阈值 $$\tau$$ 的边是“显著边”（论文取 $$\tau = 30$$，应是 30°），它们的端点是显著点。从显著点里选出 $$N_{\text{desired}} = 16{,}384$$ 个点：显著点够多时用 FPS 选；不够时在每条显著边上插值补点；没有显著边（比如球）就不加。这些点和 $$N_d = 32{,}768$$ 个均匀采样点合在一起作为输入 [[3]](#ref-3)。上一篇的[第 4.6 节](/deep-learning/3dgen-mesh/#46-棱边采样dora)从数据准备的角度介绍过这一步。

**双路交叉注意力**。如果把两种点混在一起做一次 FPS，棱边点仍然会被稀释。Dora 分别对均匀点 $$\mathcal P_u$$ 和棱边点 $$\mathcal P_a$$ 做 FPS，拼成查询，再让查询分别对两组点做交叉注意力，把结果相加：

<span id="eq-16"></span>

$$
\mathcal P_s = \mathrm{FPS}(\mathcal P_u, M_1) \cup \mathrm{FPS}(\mathcal P_a, M_2), \qquad \mathbf C = \mathrm{CrossAttn}(\mathcal P_s, \mathcal P_u) + \mathrm{CrossAttn}(\mathcal P_s, \mathcal P_a) \tag{16}
$$

两组键值的 softmax 各自归一化，所以棱边点的信息不会被数量多得多的均匀点“淹没”。之后的结构和第 4.1 节一样：编码器 8 层自注意力、解码器 16 层，输出 occupancy，用 MSE 训练 [[3]](#ref-3)。

**按棱边数分级的测试集。** Dora 还指出，常用的 Chamfer 距离对棱角不敏感：棱附近的面积很小，磨圆了也不会让平均距离变大多少。它构造了 Dora-bench，按显著边的数量把物体分成四级（L1 不超过 5000 条，L2 不超过 1 万，L3 不超过 5 万，L4 超过 5 万，每级约 800 个物体），并提出一个只看棱附近的指标 SNE：从 22 个视角渲染法线图，只在 Canny 边缘（膨胀后）的掩码内比较法线图的差别 [[3]](#ref-3)。

论文的结论是：Dora-VAE 用 1280 个 code 达到了和 XCube-VAE（英伟达的层次化稀疏体素 VAE）相当的重建质量，而后者的 latent 有 1 万个以上，latent 至少小 8 倍 [[3]](#ref-3)。Hunyuan3D 2.0 的重要性采样和 Step1X-3D 的 SES 都是同一个想法：**把编码器的输入点花在几何复杂的地方**。


## 5. 在 latent 上生成

VAE 训好之后，把训练集里每个形状都编码成 $$\mathbf z \in \mathbb R^{M \times C_0}$$（一般取均值 $$\boldsymbol\mu$$，不采样），就得到了第二阶段的训练数据。第二阶段要学的是“给定一张图，$$\mathbf z$$ 的条件分布”。这一节讲生成模型的结构、训练目标和推理流程。

### 5.1 生成的对象是一个集合

和图像 LDM 比，vecset 的生成模型有三点不同：

1. **输入就是 token 序列，不需要 patchify。** 图像 latent 要先切成 patch、展平成序列（见[DiT 篇第 4.1 节](/deep-learning/dit/#41-patchify)），vecset 的 $$M$$ 个向量本身就是 $$M$$ 个 token，一个线性层把 $$C_0$$ 映射到网络宽度即可。
2. **不加位置编码。** 第 3.5 节说过，latent 是集合，生成模型要对输入置换等变，所以不加任何位置编码。不加位置编码的 Transformer 恰好满足这个要求：自注意力、MLP、归一化都是对每个 token 一样地操作。
3. **latent 的尺度要归一化。** KL 权重很小，latent 的方差不一定接近 1。和 LDM 一样（见[LDM 篇第 7.2 节](/deep-learning/latent-diffusion/#72-latent-缩放因子)），训练前要统计 latent 的标准差，把它缩放到单位方差附近，否则噪声调度（见[DDPM 篇第 4 节](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)）和数据的尺度不匹配。

条件是输入图像的特征，一般是 DINOv2（见[ViT 与 CLIP 篇第 6.4 节](/deep-learning/vit-clip/#64-dinov2通用的冻结特征)）或 CLIP（见[ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）的 patch token 序列（第 5.4 节）。生成模型要做的，是把一个 $$M \times C_0$$ 的噪声集合，按条件一步步变成一个形状的 latent。

### 5.2 三种去噪网络

各家的去噪网络都是 Transformer，区别在于条件怎样注入、层之间怎样连接。归纳起来有三种。

**(a) 自注意力加交叉注意力。** 每个 block 先对 latent token 做自注意力，再对图像特征做交叉注意力，最后是 MLP；时间步通过 adaLN 调制（见[DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）。这是最直接的做法，和 Stable Diffusion（见[SD 篇第 1.2 节](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流)）的文本条件注入方式一样。3DShape2VecSet 的去噪网络就是这样，每层一个自注意力、一个交叉注意力 [[1]](#ref-1)；CLAY 的 DiT 也是“纯 Transformer 加交叉注意力”，文本条件来自 CLIP-ViT-L/14 [[2]](#ref-2)。

**(b) 加上 U-ViT 式的长跳连。** U-ViT 是一个用 Transformer 做扩散的早期结构，特点是在 Transformer 的浅层和深层之间加长跳连。TripoSG 在 (a) 的基础上加了长跳连 [[6]](#ref-6)：一共 $$2N + 1$$ 个 block（$$N = 10$$，共 21 个），前 $$N$$ 个是“编码器”，中间 1 个，后 $$N$$ 个是“解码器”；编码器第 $$i$$ 个 block 的输出直接连到解码器的对应 block，和 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)）的跳连一样，只是没有上下采样。跳连的作用是让浅层的细节信息直接到达输出端，梯度也更容易回传。TripoSG 的时间步嵌入不走 adaLN，而是作为一个额外的 token 拼到 latent 序列前面，序列长度变成 $$M + 1$$。每个 block 有两个交叉注意力，分别看 DINOv2 的局部特征和 CLIP 的全局特征。Hunyuan3D 2.1 的形状模型也改成了这种结构：21 层，跳连用通道拼接实现，图像走交叉注意力 [[5]](#ref-5)。

**(c) MMDiT 的双流和单流。** Hunyuan3D 2.0、Step1X-3D 和 Seed3D 都仿照图像模型 FLUX，用 MMDiT 的结构 [[4]](#ref-4) [[7]](#ref-7) [[8]](#ref-8)。它不用交叉注意力，而是把形状 token 和图像 token 放进同一个注意力里。这一结构本系列之前没有讲过，下一节单独展开。

### 5.3 MMDiT：双流和单流

MMDiT（multimodal diffusion transformer）最早出自 Stable Diffusion 3，FLUX 把它扩展成“先双流、后单流”的结构。设形状 token 为 $$X \in \mathbb R^{M \times d}$$，图像 token 为 $$C \in \mathbb R^{L_c \times d}$$。

**双流 block**（double-stream）。两种 token 各有一套自己的权重：自己的归一化和 adaLN 调制、自己的 $$W_Q, W_K, W_V$$、自己的输出投影和 MLP。只有注意力这一步是共同的：

<span id="eq-17"></span>

$$
\begin{aligned}
Q &= [\,X W_Q^{x};\ C W_Q^{c}\,],\quad K = [\,X W_K^{x};\ C W_K^{c}\,],\quad V = [\,X W_V^{x};\ C W_V^{c}\,] \\
[\,A_x;\ A_c\,] &= \mathrm{softmax}\big(Q K^\top / \sqrt d\big)\, V
\end{aligned} \tag{17}
$$

$$[\,\cdot\,;\,\cdot\,]$$ 表示沿 token 方向拼接，总长度 $$M + L_c$$。拼接后的注意力里，形状 token 既能看到其他形状 token（相当于自注意力），也能看到图像 token（相当于交叉注意力）；反过来，图像 token 也能看到形状 token，随着层数加深一起被更新。注意力输出再按原来的长度拆回 $$A_x$$ 和 $$A_c$$，各自走自己的输出投影和 MLP。

为什么要两套权重？两种 token 来自完全不同的空间：图像 token 是 DINOv2 的特征，形状 token 是 VAE 的 latent，数值的分布和含义都不一样。各用一套权重，相当于先把两者分别映射到一个共同的“注意力空间”里再交流。

**单流 block**（single-stream）。经过若干个双流 block 之后，两种 token 已经在同一个空间里了，就把它们拼成一个序列，用一套共享的权重处理。FLUX 的单流 block 还把注意力和 MLP 并行计算：同一个输入经过一个线性层，同时得到注意力的 $$Q, K, V$$ 和 MLP 的隐藏层，两路的输出拼起来，再经过一个线性层。Hunyuan3D 2.0 的论文把它描述为空间注意力和通道注意力（MLP）并行 [[4]](#ref-4)。共享权重让参数更省，并行计算让单个 block 更快。

**时间步只走调制。** Hunyuan3D 2.0 的时间步嵌入只用于 adaLN 的调制参数，不作为 token [[4]](#ref-4)。

**和交叉注意力相比。** 交叉注意力里图像特征是固定的，只是被读取；MMDiT 里图像 token 也被逐层更新，可以根据当前的形状 token 调整自己的表示。代价是图像 token 也要走一遍网络，计算量随 $$L_c$$ 增加。DINOv2 在 518×518 的输入下有一千多个 patch token，和形状 token 的数量相当。

| 结构 | 条件注入 | 时间步 | 跳连 | 用在哪里 |
|---|---|---|---|---|
| 自注意力 + 交叉注意力 | 交叉注意力，图像特征不更新 | adaLN | 无 | 3DShape2VecSet、CLAY |
| U-ViT 式长跳连 | 交叉注意力（TripoSG 两路：DINOv2 + CLIP） | TripoSG 作为一个 token | 有 | TripoSG、Hunyuan3D 2.1 |
| MMDiT 双流 + 单流 | 联合注意力，图像 token 逐层更新 | adaLN | 无 | Hunyuan3D 2.0、Step1X-3D、Seed3D |

TripoSG 的消融比较了几个设计（Normal-FID，越低越好；975M 的模型、18 万数据、30 万步）[[6]](#ref-6)：只用 DINOv2 为 10.69，加上 CLIP 为 10.61，再加跳连、用 DDPM（见[扩散模型原理第 1.1 节](/deep-learning/diffusion-study/#11-扩散模型在做什么)）训练为 9.63，换成 EDM 为 9.50，换成 rectified flow 为 9.47。几项改动都有收益，跳连的收益最大。

**MoE 扩展。** TripoSG 的大版本在最后 6 个解码器 block 里把 MLP 换成 MoE（见 [MoE 篇](/deep-learning/moe/)）：8 个专家选 top-2，再加 1 个共享专家，用辅助损失做负载均衡，专家从稠密模型的 MLP 复制初始化 [[6]](#ref-6)。参数量从 1.5B 增加到约 4B，每个 token 的计算量增加不多。Hunyuan3D 2.1 也加了 MoE 层 [[5]](#ref-5)。

### 5.4 训练目标

vecset 生成模型的训练目标经历了和图像模型一样的演变：

| 模型 | 目标 | 细节 |
|---|---|---|
| 3DShape2VecSet | EDM | EDM 的默认设置；采样 18 步 [[1]](#ref-1) |
| CLAY | DDPM，v-prediction | 1000 步、cosine 调度、zero terminal SNR；推理 100 步 [[2]](#ref-2) |
| Hunyuan3D 2.0 | flow matching | $$t$$ 在 $$[0, 1]$$ 上均匀采样；推理用一阶 Euler [[4]](#ref-4) |
| TripoSG | rectified flow | $$t$$ 用 logit-normal 采样；token 数增加时做时间偏移 [[6]](#ref-6) |

EDM 是 Karras 等在 2022 年总结的一套扩散模型设计（噪声水平的参数化、网络输入输出的缩放、二阶采样器），zero terminal SNR 是让最后一个时间步的信噪比严格为 0、训练和推理的起点一致（噪声调度见[DDPM 篇第 4 节](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)）。用本文的约定（$$t = 0$$ 为噪声，$$t = 1$$ 为数据），rectified flow 的训练是：

<span id="eq-18"></span>

$$
\mathbf z_t = (1 - t)\,\boldsymbol\epsilon + t\,\mathbf z_1, \qquad \mathcal L = \mathbb E_{t,\,\mathbf z_1,\,\boldsymbol\epsilon}\big\lVert u_\theta(\mathbf z_t, t, \mathbf c) - (\mathbf z_1 - \boldsymbol\epsilon)\big\rVert^2 \tag{18}
$$

$$\mathbf z_1$$ 是数据的 latent，$$\boldsymbol\epsilon$$ 是同样形状的标准正态噪声，网络预测从噪声指向数据的速度（推导见[Flow Matching 篇第 5.1 节](/deep-learning/flow-matching/#51-直线路径)）。Hunyuan3D 2.0 论文的公式就是这个形式；TripoSG 论文把 $$t$$ 的方向反过来写，内容相同。

两个细节和图像模型完全一样：

- **logit-normal 时间采样。** 均匀采样 $$t$$ 时，中间的时间步（最难学的部分）和两端一样多；logit-normal 让中间的 $$t$$ 被采到得更多（见[Flow Matching 篇第 9.1 节](/deep-learning/flow-matching/#91-logit-normal-时间采样)）。
- **token 数变化时的时间偏移。** token 越多，同样的噪声水平破坏的信息越少（每个形状的信息分散在更多 token 上，噪声更容易被“平均掉”），所以加长 token 后要把时间步整体向噪声更多的一侧偏移。TripoSG 用的公式和 SD3 的分辨率偏移相同（见[Flow Matching 篇第 9.2 节](/deep-learning/flow-matching/#92-分辨率相关的时间偏移)），只是把“像素数”换成了 token 数 [[6]](#ref-6)。

TripoSG 在提高到高分辨率（更多 token）的阶段，还给注意力的 Q 和 K 加了 RMSNorm（见 [Llama 篇](/deep-learning/gpt2-to-llama/)），防止注意力 logit 变得过大、训练不稳定 [[6]](#ref-6)。

### 5.5 图像条件：DINOv2 和 CLIP

三维生成模型几乎都以图像为条件：文本描述不了精确的几何，用户想要文生三维时，一般先用文生图模型生成一张图，再走图生三维。图像编码器的选择很一致：

- **DINOv2**：一个用自监督方法训练的 ViT（见[ViT 和 CLIP 篇第 3 节](/deep-learning/vit-clip/#3-vit)），训练时不看文本，只学图像本身的结构。它的 patch 特征保留了很好的局部几何信息（哪里是边缘、哪里是同一个部件），很适合做几何的条件。Hunyuan3D 2.0 用 DINOv2-Giant，输入 518×518，取最后一层的全部 patch token（包括开头的全局 token）[[4]](#ref-4)；TripoSG 用 DINOv2-Large 提供局部特征 [[6]](#ref-6)。
- **CLIP**：图文对比学习训练的编码器（见[ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)），特征偏语义（“这是一把椅子”）。TripoSG 用 CLIP-ViT-L/14 提供全局特征，和 DINOv2 各走一路交叉注意力 [[6]](#ref-6)。

输入图像要先做预处理：去掉背景，把物体居中、缩放到固定大小，背景填白色 [[4]](#ref-4)。训练时也用同样的方式渲染条件图：TripoSG 对每个物体从 8 个随机视角渲染（仰角 -15° 到 30°，方位角 0° 到 180°）[[6]](#ref-6)，这样模型见过各种角度的输入。

条件生成都配合 CFG（见[扩散模型原理篇](/deep-learning/diffusion-study/)和[DiT 篇第 7.3 节](/deep-learning/dit/#73-cfg-的一个实现细节)，见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）：训练时以一定概率把条件换成空，推理时把有条件和无条件的预测外推。

### 5.6 推理一次的完整流程

把前面的部件串起来，一张图变成一个 mesh 的完整流程是：

1. **预处理**：去背景、居中、缩放到 518×518（Hunyuan3D）或模型要求的大小。
2. **编码条件**：DINOv2（和 CLIP）得到图像 token。
3. **采样噪声**：$$\boldsymbol\epsilon \in \mathbb R^{M \times C_0}$$，比如 $$2048 \times 64$$。$$M$$ 可以在 VAE 支持的范围内选，越大细节越多、越慢。
4. **解 ODE**：从 $$t = 0$$ 到 $$t = 1$$，每一步调用去噪网络，用 Euler 或更高阶的方法更新 $$\mathbf z_t$$，配合 CFG；一般几十步。
5. **反缩放**：除以第 5.1 节的缩放因子，得到 VAE 尺度的 $$\mathbf z$$。
6. **VAE 解码**：自注意力处理 token，再在网格上由粗到细地查询 SDF（第 4.8 节）。
7. **取 mesh**：Marching Cubes，SDF 取 0 的等值面，occupancy 取 0.5。
8. **后处理**：去掉小的漂浮碎片、减面、修复法线（见[从场到 mesh 篇第 8.5 节](/deep-learning/3dgen-mesh/#85-后处理)），得到白模。
9. **贴图**（可选）：交给单独的贴图模型，以白模和输入图为条件生成多视角图像，再烘焙（见[多视角贴图篇第 3.3 节](/deep-learning/3dgen-texture-mv/#33-反投影从图像写回贴图)）到 UV（见[多视角贴图篇第 3.1 节](/deep-learning/3dgen-texture-mv/#31-uv-展开和接缝)）上（[多视角贴图篇](/deep-learning/3dgen-texture-mv/)）。

步骤 1–7 只生成几何。vecset 这一支的模型都是“先几何、后贴图”，几何模型和贴图模型分开训练。

## 6. 模型卡

这一节按第 1.4 节的格式逐个介绍代表模型。表里的数字都标了来源；论文没有写明的，标“未公开”。

### 6.1 3DShape2VecSet

| 项 | 内容 |
|---|---|
| **输入** | VAE：表面点云，自编码器的输入为 2048 个点 [[1]](#ref-1)。生成：类别（55 类的可学习 embedding）、单张图像（ResNet-18 的全局特征）、文本（BERT 的全局特征）或部分点云（用同一个形状编码器编码） |
| **3D 表示** | $$M = 512$$ 个 latent，网络宽度 512，瓶颈 $$C_0 = 32$$；解码 occupancy |
| **网络结构** | 编码器：FPS 点查询 + 交叉注意力；解码器：自注意力若干层 + 查询点交叉注意力 + 线性层。去噪网络：每层一个自注意力和一个交叉注意力（无条件生成时交叉注意力换成自注意力），层数未公开 |
| **训练数据** | ShapeNet-v2，55 类；每个形状预先采 50 万个表面点，以及 50 万个均匀点和 50 万个近表面点的 occupancy；每次迭代用 1024 个均匀点和 1024 个近表面点 |
| **训练** | 自编码器：8 张 A100，batch 512，1600 个 epoch，学习率预热到 5e-5 再余弦衰减到 1e-6。扩散：4 张 A100，batch 256，8000 个 epoch，学习率预热到 1e-4 |
| **推理步骤** | EDM 采样 18 步 → 解码器在 $$128^3$$ 网格上查询 occupancy → Marching Cubes |
| **输出** | 无贴图的 mesh |
| **开源** | 代码开源 |

- vecset 的奠基工作，第 3、4 节讲的就是它。论文最重要的两个结论：交叉注意力解码比核回归更好，点查询比可学习查询更好。
- 规模很小：ShapeNet 只有约 5 万个形状、55 个类别，模型不能泛化到任意物体。后来的工作基本保留了结构，换掉了数据和规模。
- 评测用了 Rendering-FID（10 个视角）和 Surface-FPD（4096 个带法线的点，经过在 ShapeNet-55 上预训练的 PointNet++），即“渲染图像的 FID（见[评测指标篇第 5 节](/deep-learning/metrics/#5-fid)）”和“点云特征的 FID”。三维生成没有统一的指标，这两个思路在后来的工作里一直沿用。

### 6.2 Michelangelo（简要）

[Michelangelo](https://arxiv.org/abs/2306.17115)（Zhao 等，2023）在 3DShape2VecSet 式的 VAE 上，加了一个和 CLIP 对齐的目标：让形状 latent 和同一物体的图像、文本的 CLIP 特征在对比学习的意义下靠近，然后在这个对齐过的 latent 上做条件扩散。它的意义是把“形状 latent”和“图文语义”接了起来，是 vecset 走向条件生成的过渡工作。本文没有细读它，这里只简要提及。

### 6.3 CLAY

| 项 | 内容 |
|---|---|
| **输入** | VAE：每次随机取 2048、4096 或 8192 个表面点。生成：文本（CLIP-ViT-L/14），以及通过 adapter 接入的图像（DINOv2-Giant，adapter 352M）、体素、多视角图、点云、包围盒等 |
| **3D 表示** | $$M = N/4$$，即 512、1024、2048 个 token，$$C_0 = 64$$；解码 occupancy |
| **网络结构** | VAE 解码器 24 层自注意力加交叉注意力，宽 512，8 头，共 82M。DiT：24 层纯 Transformer，文本走交叉注意力；训练了 227M 到 1.5B 共五个规模，训练过程中逐步加宽、加头 |
| **训练数据** | 从 ShapeNet 和 Objaverse 筛出 52.7 万个物体，用 GPT-4V 标注文本；封闭化先算 UDF，再用“从所有方向都被遮挡”的可见性规则判定内部 |
| **训练** | DDPM 1000 步、cosine 调度、zero terminal SNR、v-prediction；latent 长度 512 → 1024 → 2048 逐步加长。训练开销据 TripoSG 论文转述：1.5B 文本模型 256 张 A800 训练 15 天 |
| **推理步骤** | DDPM 采样 100 步 → $$512^3$$ 网格上查询 occupancy → Marching Cubes → 用现成工具转四边形面 → 材质模型生成 PBR 贴图 |
| **输出** | 带 PBR 材质（diffuse、roughness、metallic）的 mesh |
| **开源** | 未找到公开权重，以 Rodin 商用产品的形式提供 |

以上内容来自本系列调研时对 CLAY 论文的笔记 [[2]](#ref-2)，这次没有重新核对正文。

- **第一个大规模的 vecset 模型。** 结构和 3DShape2VecSet 几乎一样，但数据大 10 倍、模型大 100 倍，并且第一次系统地用了“多分辨率 VAE + 逐步加长 latent + 逐步加宽模型”的训练策略。它证明了 vecset 加 DiT 可以随规模扩展。
- **可控生成。** 在主模型冻结的情况下，用 adapter 接入各种条件（图像、体素、包围盒等），和图像领域的 ControlNet（见[ControlNet 篇第 4 节](/deep-learning/controlnet/#4-结构和公式)）、IP-Adapter（见 [IP-Adapter 篇](/deep-learning/ip-adapter/)）思路一致。
- **几何和材质分开。** 材质模型是一个改造过的多视角扩散（见[三维生成全景篇第 4 节](/deep-learning/3dgen-overview/#4-路线二多视角扩散)）模型，同时输出 diffuse、roughness（见[PBR 篇第 3.6 节](/deep-learning/3dgen-pbr/#36-金属度-粗糙度工作流)）、metallic 三种图，4 个视角，用法线图做条件；在 Objaverse（见[三维生成全景篇第 7.1 节](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗)）中 4 万多个带 PBR（见[PBR 篇第 1.2 节](/deep-learning/3dgen-pbr/#12-pbr-是什么为什么是标准)）的物体上训练。这部分在 [PBR 篇第 5.2 节](/deep-learning/3dgen-pbr/#52-clay-的材质模型简要)讲。

### 6.4 Dora

| 项 | 内容 |
|---|---|
| **输入** | VAE：32,768 个均匀采样点加 16,384 个棱边点（SES，第 4.9 节）。生成：图像（DINOv2） |
| **3D 表示** | 训练时 $$M$$ 在 256 到 1280 之间随机，主结果用 1280 个 token；解码 occupancy，MSE 损失 |
| **网络结构** | 双路交叉注意力（均匀点、棱边点各一路，结果相加）；编码器 8 层自注意力，解码器 16 层；KL 权重 0.001。生成模型是 0.39B 的 DiT |
| **训练数据** | 约 40 万个 Objaverse 物体，按 CLAY 的方式封闭化 |
| **训练** | VAE：32 张 A100，batch 2048，学习率 5e-5，两天；DiT：32 张 A100，三天 |
| **推理步骤** | DiT 生成 latent → 解码 occupancy → Marching Cubes |
| **输出** | 无贴图的 mesh |
| **开源** | 代码开源 |

- **贡献在 VAE。** Dora 的生成模型很小，论文的重点是“编码器的输入点应该怎样采”和“怎样评测棱角”。它的两个结论被广泛采用：Step1X-3D 直接用了 SES 和双路交叉注意力 [[7]](#ref-7)，Hunyuan3D 2.0 的重要性采样是同一个思路 [[4]](#ref-4)。
- **评测上的贡献。** Dora-bench 按棱边数分级，SNE 只看棱附近的法线误差，弥补了 Chamfer 对棱角不敏感的问题（第 4.9 节）。
- 论文正文给出：1280 个 token 时 Chamfer 为 2.097，比微调过的 XCube 好 47.77%；L4（棱边最多的一级）上 SNE 为 1.579，XCube 为 1.639 [[3]](#ref-3)。

### 6.5 Hunyuan3D 2.0

| 项 | 内容 |
|---|---|
| **输入** | VAE：均匀采样的表面点加棱角处重要性采样的点，都带法线，点数未公开。生成：图像（DINOv2-Giant，518×518，去背景、居中、白底） |
| **3D 表示** | token 数在训练时从预设集合中随机取，发布版最长 3072；瓶颈通道数未能从论文中确认；解码 SDF |
| **网络结构** | VAE：两组点分别 FPS 后拼成查询，一层交叉注意力加若干层自注意力；解码器自注意力 + 网格查询的 point perceiver + 线性层。DiT：MMDiT 式的双流 + 单流 block，latent 不加位置编码；仓库中 DiT 约 1.1B |
| **训练数据** | 论文提到 Objaverse、Objaverse-XL，没有给出数量 |
| **训练** | flow matching，$$t$$ 均匀采样；VAE 损失为 SDF 的 MSE 加 KL |
| **推理步骤** | 去背景 → DINOv2 → Euler 解 ODE → 层次化解码 SDF → Marching Cubes → 白模；贴图交给 Hunyuan3D-Paint |
| **输出** | 白模，或配合 Hunyuan3D-Paint 得到带贴图的 mesh |
| **开源** | 权重和推理代码开源，另有 mini（0.6B）、多视角版、Turbo / Fast 蒸馏版和 FlashVDM 加速 |

- **把 vecset 带进开源生态。** 在它之前，大规模的 vecset 模型（CLAY、Rodin、Tripo 的商用版）都没有放出权重；Hunyuan3D 2.0 的开源让很多后续工作有了可用的基座。
- **VAE 的重建对比**（论文表 1，体积 IoU / 表面 IoU）[[4]](#ref-4)：3DShape2VecSet 87.88% / 80.66%，Michelangelo 84.93% / 76.27%，Direct3D 88.43% / 81.55%，Hunyuan3D-ShapeVAE 93.6% / 89.16%。表里各方法的 token 数不完全一样，比较不完全公平；重要性采样没有单独的消融数字。
- **结构上的特点**是 MMDiT 加 SDF 输出。它的贴图模型 Hunyuan3D-Paint 是[多视角贴图篇](/deep-learning/3dgen-texture-mv/#73-hunyuan3d-paint)的主角之一。

### 6.6 Hunyuan3D 2.1

| 项 | 内容 |
|---|---|
| **输入** | 同 2.0：表面点云；图像条件 |
| **3D 表示** | vecset，解码 SDF |
| **网络结构** | 形状 DiT 改为 21 层、长跳连（通道拼接）、图像走交叉注意力、加 MoE 层 |
| **训练数据** | 论文写形状数据 10 万以上，来自 ShapeNet、ModelNet40、Thingi10K、Objaverse；贴图数据 7 万以上 |
| **推理步骤** | 同 2.0 |
| **输出** | 带 PBR 材质（albedo、metallic-roughness）的 mesh |
| **开源** | 第一次连 VAE 编码器和训练代码一起开源。协议为 Tencent Hunyuan 3D 2.1 Community License，不适用于欧盟、英国和韩国，月活超过 100 万的产品需另行申请 |

以上来自调研笔记和官方仓库 [[5]](#ref-5)。参数量各处说法不一：2.1 仓库写形状模型 3.3B，2.0 仓库中列的 2.1 形状模型是 3.0B；“10 万以上”的数据量也明显小于其他工作，可能只是教程性的描述。

- 几何部分从 MMDiT 换成了 TripoSG 那样的长跳连加交叉注意力，说明两种结构在这个任务上没有明显的优劣。
- 真正的变化在贴图：Paint 模型改为输出 PBR 材质，见[PBR 篇第 5.3 节](/deep-learning/3dgen-pbr/#53-hunyuan3d-21)。
- 能拿到训练代码和 VAE 编码器，意味着可以在自己的数据上微调或重新编码形状，这是之前的开源版本做不到的。

### 6.7 TripoSG

| 项 | 内容 |
|---|---|
| **输入** | VAE：20,480 个带法线的表面点。生成：图像，DINOv2-Large（局部）和 CLIP-ViT-L/14（全局）两路 |
| **3D 表示** | $$M \in \{512, 2048\}$$ 训练，推理可用 4096；$$C_0 = 64$$；解码 TSDF |
| **网络结构** | VAE：编码器 8 层，解码器 16 层；损失为 SDF（L1 + L2）+ 法线（10）+ eikonal（0.1）+ KL（0.001）。生成：21 个 block 的长跳连 Transformer，宽 2048，16 头，约 1.5B；MoE 版在最后 6 个 block 用 8 选 2 加 1 个共享专家，约 4B |
| **训练数据** | 从 Objaverse(-XL) 和 ShapeNet 约 1000 万个物体中处理出 200 万个，最后阶段用其中 100 万个高质量样本 |
| **训练** | VAE：学习率 5e-5，每卡 batch 6，250 万步，32 张 A100 约 12 天。生成：三个阶段（见下）；主模型 160 张 A100 约 3 周 |
| **推理步骤** | 去背景 → DINOv2 + CLIP → rectified flow 采样 → 解码 TSDF → Marching Cubes |
| **输出** | 无贴图的 mesh（TripoSG 只做几何） |
| **开源** | 放出 1.5B、2048 token 的版本和一个 512 token 的草图条件版；4B 版本没有发布 |

TripoSG 的论文是这条路线上写得最详细的一篇，数据处理流程和消融都很完整 [[6]](#ref-6)。

**数据管线。**

1. **打分**：约 1 万个模型渲染成 4 个视角的法线图，由 10 位建模师打 1–5 分；用 CLIP 和 DINOv2 特征训练一个线性回归器，给全部模型自动打分。
2. **过滤**：去掉带大平面底座的、动画出错的、一个文件里有多个物体的模型。
3. **朝向**：每个模型在 24 种朝向下各渲染 6 个视角，拼接 DINOv2 特征，训练一个分类器把模型转正。
4. **补纹理**：没有贴图的模型，用 ControlNet++ 根据法线图生成 RGB 图，用作条件图像。
5. **封闭化**：在 $$512^3$$ 网格上算 UDF，在 $$\tau = 3/512$$ 处做 Marching Cubes（见[从场到 mesh 篇第 4.3 节](/deep-learning/3dgen-mesh/#43-封闭化udf-减偏移)），再按面积和环境光遮蔽比例去掉内部的小分量。
6. **采样**：带法线的表面点作为输入；空间均匀点、近表面点、表面点作为监督。

**三个训练阶段。**

| 阶段 | token 数 | 模型 | 步数 | 学习率 | 数据 |
|---|---|---|---|---|---|
| 1 | 512 | 1.5B | 70 万 | 1e-4 | 200 万 |
| 2 | 2048 | 1.5B | +30 万 | 5e-5 | 200 万 |
| 3 | 4096 | 4B（MoE） | +10 万 | 1e-5 | 100 万高质量子集 |

**消融**（Normal-FID，越低越好）。token 数和模型规模：512 个 token 为 9.47，2048 为 8.38，4096 为 8.12，4096 加 MoE 为 7.94。数据：80 万未清洗数据为 11.61，18 万清洗后的数据为 9.47，200 万清洗后的数据为 5.81。

- **数据质量比数量重要，但两者都要。** 18 万清洗过的数据比 80 万没清洗的好得多（9.47 对 11.61）；在清洗的前提下，再扩到 200 万又有大幅提升（5.81）。数据的影响比 token 数、MoE 都大。
- **TSDF 加法线损失**，以及长跳连加 rectified flow 的生成模型，是 TripoSG 相对 CLAY 的主要改动。

### 6.8 Step1X-3D 和 Seed3D

这两个模型的几何部分和前面的模型大同小异，这里只列出关键信息。来源是论文摘要、官方仓库和调研笔记，正文没有逐节读。

**Step1X-3D**（阶跃星辰）[[7]](#ref-7)

| 项 | 内容 |
|---|---|
| **输入** | VAE：表面点，用 Dora 的 SES 和双路交叉注意力。生成：图像 |
| **3D 表示** | vecset，解码 TSDF |
| **网络结构** | perceiver 式的 VAE；生成模型把 FLUX 的 MMDiT 改成处理一维的 latent 序列；用 LoRA 接入标签控制 |
| **训练数据** | 处理了 500 多万个资产，得到 200 万个几何和纹理标准化的高质量数据；公开了其中 80 万个资产的 uid |
| **输出** | 几何模型输出白模；贴图模型基于 MV-Adapter（SDXL，768 分辨率）加纹理空间同步 |
| **开源** | 模型、训练代码和适配模块全部开源，Apache-2.0；几何模型 1.3B，贴图模型 3.5B |

**Seed3D 1.0**（字节 Seed）[[8]](#ref-8)

| 项 | 内容 |
|---|---|
| **3D 表示** | vecset VAE，解码 TSDF，token 数 256 到 4096 |
| **网络结构** | 1.5B 的 FLUX 式 DiT |
| **输出** | 带贴图的 mesh；贴图依次经过多视角生成、PBR 分解、UV 空间补洞；面向仿真，可以导入 Isaac Sim |
| **开源** | 只提供火山引擎的服务 |

- 两者都说明：到 2025 年，vecset 加 TSDF 加 MMDiT 已经是一个“标准配方”，各家的差别主要在数据管线、贴图模型和产品化上。
- Step1X-3D 是这一支里开放程度最高的：Apache-2.0 协议，训练代码和数据清单都公开。

### 6.9 横向对比

| 模型 | 年份 | VAE 输入 | token × 通道 | 解码 | 生成模型 | 训练目标 | 数据量 | 开源 |
|---|---|---|---|---|---|---|---|---|
| 3DShape2VecSet | 2023 | 2048 点 | 512 × 32 | occupancy | 自注意力 + 交叉注意力 | EDM | ShapeNet 约 5 万 | 代码 |
| CLAY | 2024 | 2048–8192 点 | 最多 2048 × 64 | occupancy | 24 层 DiT，1.5B | DDPM v-pred | 52.7 万 | 否 |
| Dora | 2024 | 均匀 + 棱边点 | 最多 1280 | occupancy | DiT，0.39B | — | 约 40 万 | 代码 |
| Hunyuan3D 2.0 | 2025 | 均匀 + 重要性点，带法线 | 最多 3072 | SDF | MMDiT，约 1.1B | flow matching | 未公开 | 权重 |
| Hunyuan3D 2.1 | 2025 | 同上 | — | SDF | 长跳连 + MoE | flow matching | 10 万以上（论文） | 权重 + 训练代码 |
| TripoSG | 2025 | 20,480 点，带法线 | 512–4096 × 64 | TSDF | 长跳连 DiT，1.5B（MoE 4B） | rectified flow | 200 万 | 1.5B 权重 |
| Step1X-3D | 2025 | SES | — | TSDF | MMDiT，1.3B | — | 200 万 | 全部，Apache-2.0 |
| Seed3D 1.0 | 2025 | — | 256–4096 | TSDF | FLUX 式 DiT，1.5B | — | — | 否 |

表中“—”表示本文的来源里没有找到。

几条趋势：

- **token 数**从 512 增加到 4096，通道数稳定在 64 左右，符合第 4.4 节“信息主要靠 token 数”的结论。
- **输出**从 occupancy 换成 SDF / TSDF，并加上法线和 eikonal 损失。
- **输入采样**从均匀采样变成在棱角处加密。
- **生成模型**从 EDM / DDPM 换成 rectified flow，结构在 MMDiT 和长跳连之间各有选择，规模在 1–4B。
- **数据**从几万增加到两百万，清洗管线成了各家最重要的工程投入。

## 7. Vecset 的局限和 VoxSet

### 7.1 token 数和细节

vecset 的全部信息都在 $$M$$ 个 token 里，细节的上限由 $$M$$ 决定。第 4.4 节的消融和 TripoSG 的结果都说明，增加 token 数能持续提高质量，但代价增长很快：

- **生成模型**的注意力是 $$O(M^2)$$，从 2048 到 4096，每层注意力的计算量变成 4 倍。
- **VAE 解码**时，每个查询点都要对全部 $$M$$ 个 token 做注意力（第 4.8 节），token 数翻倍，解码时间也大约翻倍。

和稀疏体素比较一下规模：TRELLIS.2 在 $$1024^3$$ 下的稀疏体素 latent 约有 9600 个 token（见[三维生成全景第 6.2 节](/deep-learning/3dgen-overview/#62-vecset-和稀疏体素)），而 vecset 模型一般在 2048–4096 个 token。vecset 每个 token 的“性价比”其实很高（Dora 用 1280 个 token 达到了 XCube 用 1 万多个 token 的重建质量），但当细节要求再往上提（比如 $$1024^3$$ 以上的分辨率、很细的结构、文字和花纹），vecset 很难继续靠加 token 扩展。

### 7.2 没有位置的代价

第 3.5 节说过，token 没有位置是 vecset 的核心设计。它带来了紧凑和简洁，也带来了几个问题：

1. **不能局部编辑。** 想修改椅子的一条腿，不知道该改哪几个 token：每个 token 管哪里是编码器自己学出来的，而且一个 token 可能同时影响好几个区域。稀疏体素的 token 和空间位置一一对应，局部编辑就自然得多。
2. **图像条件只能“全局”地注入。** 图像特征通过注意力进入生成模型，网络要自己学“图像上的哪个 patch 对应形状的哪个部分”。如果 token 有三维位置，就可以把图像特征按相机投影直接对应到三维位置上（像素对齐），这正是 Pixal3D 等稀疏体素工作的做法（见[稀疏体素篇](/deep-learning/3dgen-sparse/)）。
3. **位置编码类的技术用不上。** RoPE（见 [Llama 篇](/deep-learning/gpt2-to-llama/)）这类相对位置编码能让注意力知道“两个 token 离得多远”，对长序列的外推有帮助；vecset 没有位置，也就用不上。
4. **由粗到细比较别扭。** 图像和稀疏体素都可以先生成低分辨率、再在局部加密；vecset 的“分辨率”只是 token 的个数，加 token 不对应某个具体区域的细化。

### 7.3 LATTICE 的 VoxSet

LATTICE [[9]](#ref-9) 的 VoxSet 是一个折中：**仍然是一组 latent 向量，但每个向量锚定在一个粗体素上。** 根据论文摘要和调研笔记：

- **表示**：先把形状体素化成一个粗的稀疏网格，vecset 编码器的查询不再是 FPS 选出的点，而是这些体素的中心（训练时加一点随机抖动）。每个 latent 于是有了一个确定的三维位置，可以加 RoPE。
- **两阶段生成**：先生成稀疏的体素结构作为“几何锚点”（也可以用现成模型生成的粗 mesh 体素化得到，比如 Hunyuan3D-2 或 TRELLIS 的结果），再用一个 rectified flow Transformer 生成锚定在这些体素上的 latent。
- **测试时加 token**：位置由体素给出，可以在测试时用更细的体素、更多的 token。调研笔记里记录的数字是：训练时 6144 个 token，测试时可以加到 30720 个；模型从 0.6B 到 4.5B。
- **和 Hunyuan3D 的关系**：项目页称它是 Hunyuan3D 2.5 和 3.0 背后的基础模型；Hunyuan3D 2.5 的技术报告提到形状模型最大 10B，和 LATTICE 论文的 0.6B–4.5B 对不上，具体关系没有公开。没有找到公开的权重。

VoxSet 保留了 vecset 的好处（每个 token 是一个自由的向量，编码器能把容量花在需要的地方；不需要稀疏卷积这类专门的算子），又借来了稀疏体素的好处（token 有位置，可以由粗到细、可以加 token）。

### 7.4 从 vecset 到稀疏体素

把三种表示放在一起看，它们的区别在于“token 和空间的绑定有多紧”：

| 表示 | token 和空间的关系 | token 数 | 生成 | 代表 |
|---|---|---|---|---|
| vecset | 没有绑定，编码器自己分配 | 几百到几千 | 一阶段 | CLAY、Hunyuan3D 2.x、TripoSG |
| VoxSet | 锚定在粗体素上，位置大致固定 | 几千到几万 | 两阶段（先体素，后 latent） | LATTICE |
| 稀疏体素 | 每个 token 就是一个体素，只管自己那一小块 | 一万到几万以上 | 两阶段（先结构，后 latent） | TRELLIS、TRELLIS.2 |

从上到下，表示越来越“结构化”：token 越来越多、各管一小块，分辨率可以越来越高，局部编辑和像素对齐越来越自然；代价是生成要分阶段、网络要用稀疏卷积（见[稀疏体素篇第 3.2 节](/deep-learning/3dgen-sparse/#32-子流形稀疏卷积)）或稀疏注意力。下一篇讲这张表的最后一行：TRELLIS 和 TRELLIS.2 的结构化稀疏 latent。


## 8. 实验：二维 vecset 自编码器

大模型没法在 CPU 上训练，但 vecset VAE 的结构很简单，把三维换成二维之后，一个约 100 万参数的模型在 4 个 CPU 线程上 5–8 分钟就能训完。这一节用它回答三个问题：

1. token 数 $$M$$ 和通道数 $$C_0$$ 哪个更重要（第 4.4 节的结论在小模型上是否成立）；
2. FPS 点查询和可学习查询差多少（第 4.3 节）；
3. 训好的解码器的注意力是不是像第 3 节说的那样“局部”。

### 8.1 设置

**数据。** 每个形状是 1–3 个随机的圆或旋转矩形的并集，放在 $$[-1, 1]^2$$ 里，有精确的 SDF（并集取最小值）。训练集 4000 个形状，测试集 100 个（不同的随机种子）。

- 编码器的输入：边界上均匀采样的 256 个点（二维里的“表面点云”）；
- 监督：每个形状 1024 个查询点，一半在 $$[-1, 1]^2$$ 里均匀采样，一半在边界点附近加标准差 0.03 的高斯扰动（对应第 4.6 节的“近表面采样”）；目标是截断到 $$\pm 0.2$$ 的 TSDF。

**模型。** 和第 4 节的 vecset VAE 一一对应，只是更小：

| 部件 | 本实验 | 对应的小节 |
|---|---|---|
| 位置编码 | 8 个频率的傅里叶特征，再接一个线性层到宽度 $$d = 128$$ | 第 4.2 节，式 (6) |
| 编码器 | $$M$$ 个查询对 256 个输入点做一次交叉注意力（4 个头） | 第 4.3 节 |
| 查询 | FPS 选出的 $$M$$ 个输入点（默认），或 $$M$$ 个可学习向量 | 第 4.3 节，式 (7)、(8) |
| 瓶颈 | 线性层输出均值和对数方差，$$C_0 = 8$$（默认）；KL 权重 $$10^{-4}$$ | 第 4.4 节 |
| 解码器 | 3 层自注意力，然后查询点对 latent 做一次交叉注意力，MLP 输出 TSDF | 第 4.5 节 |
| 损失 | TSDF 的 L1 + KL | 第 4.6 节 |

训练 2000 步，批大小 32，每步从每个形状的 1024 个查询点里随机取 512 个；AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），学习率 $$5 \times 10^{-4}$$，one-cycle 调度。所有设置的参数量都约为 102 万（可学习查询多 2048 个参数，$$C_0 = 32$$ 多约 9000 个），所以差别只来自 latent 的形状。

**评价。** 在测试形状上用 $$96 \times 96$$ 的网格解码（编码时取均值，不采样）：

- **IoU**：预测的 TSDF 小于 0 的区域和真值内部的交并比；
- **近表面误差**：真值 $$\lvert \text{SDF} \rvert < 0.05$$ 的格点上，预测和真值的平均绝对误差。

核心代码（省略了数据生成和评价）：

```python
class VecSetVAE(nn.Module):
    def __init__(self, m=16, d=128, c0=8, n_self=3, query="point"):
        super().__init__()
        self.m, self.query = m, query
        self.embed = Fourier(d)                                   # 傅里叶特征 + 线性层
        if query == "learned":
            self.latent_q = nn.Parameter(torch.randn(m, d) * 0.02)
        self.enc = CrossAttn(d)
        self.to_mu, self.to_logvar = nn.Linear(d, c0), nn.Linear(d, c0)   # KL 瓶颈 d -> C0
        self.from_z = nn.Linear(c0, d)
        self.blocks = nn.ModuleList([SelfAttn(d) for _ in range(n_self)])
        self.dec = CrossAttn(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def encode(self, X, sample=True):
        e = self.embed(X)                                         # (B, N, d)：全部输入点
        if self.query == "point":                                 # FPS 点查询
            idx = fps(X, self.m)
            q = torch.gather(e, 1, idx[..., None].expand(-1, -1, e.shape[-1]))
        else:                                                     # 可学习查询
            q = self.latent_q.expand(X.shape[0], -1, -1)
        h, _ = self.enc(q, e)                                     # (B, M, d)
        mu, logvar = self.to_mu(h), self.to_logvar(h).clamp(-10, 5)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if sample else mu
        return z, mu, logvar                                      # z: (B, M, C0)，一个集合

    def decode(self, z, Q):
        x = self.from_z(z)
        for b in self.blocks:                                     # 自注意力，不加位置编码
            x = b(x)
        o, w = self.dec(self.embed(Q), x)                         # 查询点对 latent 做交叉注意力
        return self.head(o)[..., 0], w                            # 每个查询点一个 TSDF 值
```

| 公式里的量 | 代码 |
|---|---|
| 输入点 $$P$$，$$N = 256$$ | `X`，形状 `(B, 256, 2)` |
| 位置编码 $$\gamma(\cdot)$$（式 (6)） | `self.embed` |
| FPS 点查询（式 (8)） | `fps(X, self.m)` 然后 `gather` |
| latent 集合 $$Z \in \mathbb R^{M \times C_0}$$ | `z`，形状 `(B, M, C0)` |
| KL 项（式 (10)） | `0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(-1).mean()`（在 `forward` 里） |
| 解码的交叉注意力（式 (3)） | `self.dec(self.embed(Q), x)` |

完整代码在 `code/3dgen/vecset2d.py`：`python vecset2d.py check` 检查形状、FPS 和置换不变性（打乱 latent 的顺序，解码结果不变，误差小于 $$10^{-5}$$），`run` 训练全部 5 个设置（约 30 分钟），`vecset2d_figs.py` 画图。第 3.4 节“高斯核回归等于注意力”的数值验证也可以用几行代码做：按式 (5) 构造 $$\tilde q$$ 和 $$\tilde k_i$$，算出的 softmax 权重和直接算高斯核再归一化的结果最大相差 $$5.6 \times 10^{-15}$$，第 3.6 节手算例子的权重 0.119 / 0.881 和输出 0.762 也由此得到。

### 8.2 token 数和通道数

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-vecset/recon.png" alt="四个测试形状的真值和 M 等于 4、16、64 时的重建">
<figcaption>图 2：四个测试形状的重建。第一列是真值（红点是编码器看到的 256 个边界点），后三列是 M = 4、16、64 时解码出的形状（蓝色），虚线是真值的轮廓。</figcaption>
</figure>

| 设置 | $$M$$ | $$C_0$$ | latent 里的数字个数 $$M C_0$$ | 测试 IoU | 近表面误差 | 训练时间 |
|---|---|---|---|---|---|---|
| M = 4 | 4 | 8 | 32 | 0.822 | 0.0218 | 290 秒 |
| M = 16 | 16 | 8 | 128 | 0.915 | 0.0124 | 317 秒 |
| M = 64 | 64 | 8 | 512 | **0.930** | **0.0099** | 487 秒 |
| M = 16，$$C_0$$ = 32 | 16 | 32 | 512 | 0.901 | 0.0140 | 311 秒 |

三个观察：

1. **$$M = 4$$ 只能表示“一团”。** 图 2 第二列里，两个部件之间的凹口被填平了，矩形的角变圆了。4 个 token 大致只够记住几个部件的位置和大小。
2. **从 4 到 16 提升很大，从 16 到 64 提升变小。** 对这个数据集（最多 3 个简单部件），16 个 token 已经够描述大部分形状，再加 token 主要改善角点和部件交界处（图 2 第三、四行）。三维的大模型从 512 涨到 4096 还在提升（第 7.1 节），是因为真实物体的细节多得多。
3. **同样是 512 个数，加 token 比加通道好。** $$M = 64, C_0 = 8$$ 和 $$M = 16, C_0 = 32$$ 的 latent 大小完全相同，前者 IoU 0.930，后者 0.901，甚至比 $$M = 16, C_0 = 8$$ 还略低。这和第 4.4 节 3DShape2VecSet 的消融一致：**容量主要来自 token 的个数。** 原因也和第 3 节的解释一致：每个 token 只负责一块区域，多一个 token 就多一块可以独立描述的区域；而加通道只是让同一块区域的描述更精细，在这个尺度上已经不是瓶颈。

要说明的是：每个设置只用一个随机种子训练了一次，2000 步也远没有训到收敛（图 3 右的曲线还在下降）。0.915 和 0.901 这样的小差别不一定稳定，但 $$M = 4$$ 到 $$M = 16$$ 的差别、以及 512 个数的两种分法的差别，方向是清楚的。

### 8.3 FPS 点查询还是可学习查询

| 设置 | 测试 IoU | 近表面误差 |
|---|---|---|
| M = 16，FPS 点查询 | **0.915** | **0.0124** |
| M = 16，可学习查询 | 0.894 | 0.0143 |

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-vecset/curves.png" alt="五个设置的测试 IoU 柱状图和训练损失曲线">
<figcaption>图 3：左，五个设置的测试 IoU；右，训练时的 TSDF L1 损失（对数坐标，每 250 步记录一次，单个批次的值，有波动）。</figcaption>
</figure>

FPS 点查询更好，和 3DShape2VecSet 论文的结论一致（第 4.3 节）。差别不大，但来源很清楚：FPS 查询本身就是形状上的点，编码器一开始就知道“第 $$i$$ 个 token 负责哪里”；可学习查询对所有形状都一样，要靠交叉注意力自己学会分工。训练曲线（图 3 右）里，可学习查询在前 1000 步和 FPS 查询差不多，后面下降得更慢。

### 8.4 注意力是局部的吗

第 3.4 节说，高斯核回归是交叉注意力的特例，所以训好的解码器可能会学出“查询点只看附近的 latent”这样的行为。但网络并没有被要求这样做：latent 不带坐标，解码器在交叉注意力之前还有 3 层自注意力，信息可以在 token 之间任意混合。这一节直接看解码器最后那次交叉注意力的权重。

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-vecset/attention.png" alt="M 等于 16 的模型在一个圆形上的注意力：每个位置权重最大的 latent，以及两个查询点对 16 个 latent 的权重">
<figcaption>图 4：M = 16 的模型，输入是一个圆。左：平面上每个位置权重最大的 latent（4 个头平均后），用颜色区分；圆点是每个 latent 的 FPS 起点，颜色和区域对应。中：边界附近的查询点（红星），权重集中在离它最近的 3–4 个 latent 上。右：远离形状的查询点，权重分散在朝向它的半个圆上。</figcaption>
</figure>

两个统计量（在 30 个测试形状上，每个形状取 $$64 \times 64$$ 个查询点）：

- **最大权重的 latent 是不是离查询点最近的那个 FPS 起点**：把 4 个头的权重平均，找出权重最大的 latent，看它的 FPS 起点是不是所有起点里离查询点最近的。
- **每个头的有效 latent 数**：$$1 / \sum_i w_i^2$$，权重全部集中在一个 latent 上时是 1，平均分给 $$M$$ 个时是 $$M$$。

| 模型 | 最大权重 = 最近起点 | 随机猜的概率 | 4 个头的有效 latent 数（全部查询点） | 近表面的查询点 |
|---|---|---|---|---|
| M = 4 | 81% | 25% | 2.0 / 2.5 / 2.3 / 2.1 | 1.8 / 2.4 / 2.1 / 1.9 |
| M = 16 | 78% | 6.3% | 3.4 / 6.9 / 6.8 / 5.8 | 2.7 / 6.3 / 6.5 / 4.5 |
| M = 64 | 43% | 1.6% | 10.7 / 27.5 / 23.1 / 19.9 | 10.2 / 25.4 / 20.7 / 14.6 |

可以得出三点：

1. **注意力明显是局部的。** $$M = 16$$ 时，78% 的查询点把最大的权重给了离自己最近的那个 latent，随机猜只有 6%。图 4 中间的例子就是一个典型的“RBF”：权重从最近的 latent 向两边衰减。这说明第 3 节的类比不只是数学上的巧合，训练确实把网络推向了“每个 token 管一块”的解法。
2. **但不是纯粹的最近邻。** 每个头平均看 3–7 个 latent，而且不同的头宽窄不同（$$M = 16$$ 时第一个头最窄，约 3.4 个，另外三个约 6–7 个）。这正是第 3.4 节说的：交叉注意力允许每个 latent、每个头有自己的“核宽度”。近表面的查询点看的 latent 更少，远处的点更多，因为远处的 TSDF 是截断值，只需要知道“离形状远”，不需要精确的局部信息。
3. **token 越多，越不局部。** $$M = 64$$ 时只有 43% 命中最近的起点，有效 latent 数达到 10–27。一个原因是相邻的 FPS 起点挨得很近，最近的和第二近的差别很小；另一个原因是自注意力在解码之前把相邻 token 的信息混合了，一个 token 已经不只代表自己起点附近的那一小块。图 4 左边远离形状的区域颜色很乱，也是这个原因：那里离所有起点都远，哪个 latent 最大并不重要。

### 8.5 代码检查

`python vecset2d.py check` 检查：

- 采样的输入点都在边界上（SDF 的绝对值小于 $$10^{-6}$$）；
- FPS 选出的 16 个点互不相同；
- latent 的形状是 $$(1, 16, 8)$$，即 $$M \times C_0$$；
- **置换不变**：打乱 16 个 latent 的顺序，解码出的 1024 个 TSDF 值不变（误差小于 $$10^{-5}$$）。这是第 3.5 节的结论在代码上的验证：解码器里没有任何位置编码，自注意力对置换等变，交叉注意力对键值集合置换不变，所以整个解码器只看集合、不看顺序。

### 8.6 局限

- **二维、简单形状、小模型。** 形状最多 3 个部件，每个设置只训练 2000 步、一个随机种子。结论只能说明方向，不能说明三维大模型里的具体数字。
- **没有训练生成模型。** 这里只做了 VAE 的重建。第 4.4 节提到，重建最好的 latent 不一定最好生成（$$C_0$$ 的折中），这个实验测不到。
- **注意力的统计只看了解码器的最后一次交叉注意力。** 前面的自注意力已经混合了 token 之间的信息，所以“latent $$i$$ 对应 FPS 起点 $$i$$ 附近”只是近似成立。


## 9. 总结

| 部件 | 做法 | 解决什么 | 留下什么问题 |
|---|---|---|---|
| 表示 | $$M$$ 个不带坐标的向量 | 紧凑，容量自动分配到复杂的地方 | 没有位置，不能局部编辑 |
| 解码器 | 查询点对 latent 做交叉注意力 | 任意点可查询；高斯核回归是它的特例 | 每个查询点都要看全部 token，解码慢 |
| 编码器 | FPS 点查询 + 交叉注意力 | 查询随形状自适应，$$M$$ 可变 | 均匀采样看不到棱 |
| 采样 | Dora 的 SES、Hunyuan3D 的重要性采样 | 棱角处有足够的输入点 | 只改善输入，提取仍是 Marching Cubes |
| 瓶颈 | KL，$$C_0 = 32$$–64 | 约束 latent 尺度，便于生成 | 重建和生成之间要折中 |
| 输出 | occupancy → SDF → TSDF + 法线 + eikonal | 表面更平滑，少走样和碎片 | 需要封闭的训练数据 |
| 生成 | 不加位置编码的 DiT：交叉注意力、长跳连或 MMDiT | 对集合置换等变 | 注意力 $$O(M^2)$$ |
| 训练 | rectified flow，logit-normal，token 数偏移 | 和图像模型共享一套经验 | — |
| 规模 | 逐步加长 token；数据清洗到两百万 | 质量随规模稳定提升 | 数据管线是主要的工程成本 |
| VoxSet | latent 锚定在粗体素上 | token 有位置，可加 RoPE、测试时加 token | 要两阶段生成 |

几条主线：

- **vecset 的本质是“去掉坐标的核回归”。** 高斯核回归可以精确地写成一次交叉注意力（式 (5)），反过来，交叉注意力允许每个 latent 有自己的“核”：宽窄、形状、方向都由键决定。第 8 节的实验里，学到的注意力大多数时候确实是局部的。
- **容量主要靠 token 数。** 通道数在几十维就饱和，token 数越多重建越好；生成模型反过来偏好不太大的通道数。所以各家都在增加 token 数，通道数停在 64 左右。
- **2024 年以后的进步主要来自规模和数据。** 结构变化不大，TripoSG 的消融里，数据清洗和扩充的影响比 token 数、MoE 都大。
- **vecset 的上限在 token 数和“没有位置”上。** 这推动了 VoxSet 和稀疏体素两个方向：让 token 带上位置，用更多的 token 表示更高的分辨率。

## 10. 自检

1. 写出 RBF 插值、3DILG 的核回归和 3DShape2VecSet 的交叉注意力解码公式，指出每一步改了什么。
2. 证明高斯核回归是 softmax 注意力的特例：查询和键分别是什么？为什么可以丢掉 $$\lVert x\rVert^2$$ 那一项？
3. 为什么 vecset 的生成模型不加位置编码？如果加了会有什么问题？
4. 可学习查询和 FPS 点查询有什么区别？为什么后来的工作都用点查询？
5. 3DShape2VecSet 的消融里，减少 $$C_0$$ 和减少 $$M$$，哪个对重建的影响大？为什么生成最好的是 $$C_0 = 32$$，而不是 64？
6. TripoSG 的 VAE 损失有哪几项？法线损失和 eikonal 损失分别约束什么？$$\nabla\hat s$$ 怎么算？
7. 为什么 vecset VAE 可以在训练时随机改变 token 数？CLAY 和 TripoSG 为什么要逐步加长 token？
8. 在 $$512^3$$ 的网格上解码一个 2048 个 token 的 vecset，计算量大约是多少？实际实现怎样减少它？
9. Dora 怎样选出棱边点？为什么要用两路交叉注意力，而不是把两种点混在一起做一次 FPS？
10. MMDiT 的双流 block 和单流 block 有什么区别？和“自注意力加交叉注意力”相比，图像 token 的角色有什么不同？
11. 写出 rectified flow 的训练目标。token 数增加时，为什么要把时间步向噪声一侧偏移？
12. DINOv2 和 CLIP 的特征各有什么特点？TripoSG 怎样同时使用它们？
13. 用模型卡的六项，对比 CLAY 和 TripoSG。
14. vecset 的“没有位置”带来了哪些局限？LATTICE 的 VoxSet 怎样缓解它们？

<details markdown="1">
<summary>参考答案</summary>

1. RBF：$$o(x) = \sum_i \lambda_i \varphi(x, x_i)$$，latent 是坐标加标量。3DILG：把标量换成特征向量 $$\mathbf f_i$$，改成归一化的核回归，再用 MLP 输出（式 (2)），latent 是坐标加向量。3DShape2VecSet：去掉坐标，核换成 $$\exp(q(\gamma(x))^\top k(\mathbf f_i)/\sqrt d)$$，值换成 $$v(\mathbf f_i)$$，归一化就是 softmax（式 (3)），latent 只剩向量。
2. 展开 $$-\lVert x - x_i\rVert^2/(2\sigma^2)$$ 得到 $$x^\top x_i/\sigma^2 - \lVert x_i\rVert^2/(2\sigma^2) - \lVert x\rVert^2/(2\sigma^2)$$。最后一项和 $$i$$ 无关，在归一化（softmax）里分子分母同时约掉。剩下的部分是 $$\tilde q(x)^\top\tilde k_i$$，$$\tilde q = (x, 1)$$，$$\tilde k_i = (x_i/\sigma^2, -\lVert x_i\rVert^2/(2\sigma^2))$$。
3. latent 是集合，顺序由 FPS 的起点等因素决定，没有意义；解码器对 latent 置换不变。不加位置编码的 Transformer 对输入置换等变，正好匹配。加了位置编码，网络会把同一个形状的不同排列当成不同的输入，相当于要学 $$M!$$ 种等价的写法，训练效率低，生成的分布也会出问题。
4. 可学习查询是一组网络参数，对所有形状一样；点查询是 FPS 从输入点云里选出的点的位置编码，随形状变化。点查询一开始就均匀分布在表面上，每个查询自然读附近的点（相当于 3DILG 的锚点），并且 $$M$$ 可以随时改，支持可变 token 训练。论文里点查询在所有类别上都更好。
5. 减少 $$M$$ 的影响大：$$M$$ 从 512 降到 64，IoU 从 0.965 降到 0.916；$$C_0$$ 从 64 降到 4，IoU 只从 0.964 降到 0.957。生成最好的是 $$C_0 = 32$$：通道太少，每个数承载的信息太多，分布难学；通道太多，多出来的维度里是 KL 压出来的噪声，生成模型要白白去拟合。
6. SDF 损失（L1 + L2）、表面法线损失（$$1 - \cos(\nabla\hat s, \hat{\mathbf n})$$，权重 10）、eikonal 损失（$$(\lVert\nabla\hat s\rVert - 1)^2$$，权重 0.1）、KL（0.001）。法线损失约束表面的朝向；eikonal 约束梯度模长为 1，保证输出确实是距离。$$\nabla\hat s$$ 是网络输出对输入坐标的梯度，用自动微分得到。
7. 解码器对 token 数没有依赖（交叉注意力对任意个数的键值都成立，自注意力不加位置编码），点查询只要 FPS 选不同个数的点。逐步加长是因为生成模型的计算量和 token 数的平方成正比，先在短序列上学好整体结构、再在长序列上学细节，可以省很多算力。
8. 每个查询点约 $$2Md$$ 次乘加，$$512^3 \approx 1.34 \times 10^8$$ 个点，$$M = 2048$$、$$d = 768$$ 时约 $$4 \times 10^{14}$$ 次。实际实现由粗到细：先在粗网格上查询，只在表面附近加密；FlashVDM 还利用注意力的局部性，每个区域只和一部分 token 计算。
9. 对 mesh 的每条边算两侧面法线的夹角，大于 30° 的是显著边，从它们的端点中用 FPS 选点，不够时沿边插值补点。混在一起做 FPS，棱边点会被数量多得多的均匀点稀释；两路交叉注意力各自 softmax 归一化，棱边点的信息不会被淹没。
10. 双流 block 里两种 token 各有一套权重（归一化、QKV、输出投影、MLP），只在注意力里拼接；单流 block 把两种 token 拼成一个序列，共用一套权重，注意力和 MLP 并行。交叉注意力里图像特征只被读取、不更新；MMDiT 里图像 token 也参与注意力、逐层更新，可以根据形状 token 调整自己。
11. $$\mathbf z_t = (1-t)\boldsymbol\epsilon + t\mathbf z_1$$，回归速度 $$\mathbf z_1 - \boldsymbol\epsilon$$（式 (18)）。token 越多，形状的信息分散在越多的数值上，同样的噪声水平更容易被“平均掉”，等效的信噪比更高；要达到同样的破坏程度，就要更多的噪声，所以时间步整体向噪声一侧偏移。
12. DINOv2 是自监督训练的 ViT，patch 特征保留局部的几何和结构；CLIP 是图文对比训练的，特征偏语义。TripoSG 在每个 block 里用两个交叉注意力，分别看 DINOv2-Large 的局部特征和 CLIP-ViT-L/14 的全局特征。
13. 输入：CLAY 2048–8192 个点、文本条件（图像经 adapter）；TripoSG 20,480 个带法线的点、DINOv2 + CLIP 图像条件。表示：CLAY 最多 2048 × 64、occupancy；TripoSG 512–4096 × 64、TSDF。结构：CLAY 24 层 DiT 1.5B，DDPM；TripoSG 长跳连 1.5B（MoE 4B），rectified flow。数据：CLAY 52.7 万；TripoSG 200 万。推理：CLAY 100 步 DDPM、$$512^3$$ MC、转四边形；TripoSG rectified flow、MC。输出：CLAY 带 PBR 材质；TripoSG 只有几何。
14. 不能局部编辑；图像条件只能通过注意力全局注入，不能像素对齐；用不上 RoPE 等位置编码；不好由粗到细。VoxSet 把查询换成粗体素的中心，token 有了位置，可以加 RoPE、测试时用更多更细的体素、由粗到细；代价是要先生成体素结构。

</details>

## 11. 要点回顾

- vecset 用 $$M$$ 个不带坐标的向量表示一个形状；解码时查询点对它们做交叉注意力，输出 occupancy 或 SDF，再用 Marching Cubes 取 mesh。
- 推导：RBF 插值 → 3DILG 核回归（坐标 + 特征）→ 交叉注意力（只有特征）。高斯核回归恰好等于 $$\tilde q = (x, 1)$$、$$\tilde k_i = (x_i/\sigma^2, -\lVert x_i\rVert^2/(2\sigma^2))$$ 的 softmax 注意力。
- latent 是集合：解码器置换不变，生成模型不加位置编码，token 数可以变。
- 编码器：FPS 从输入点里选 $$M$$ 个点当查询，交叉注意力读全部点，再加若干层自注意力；KL 瓶颈压到 $$C_0$$（32–64），KL 权重 0.001。
- 容量主要靠 token 数：$$C_0 \ge 4$$ 后重建几乎不变，$$M$$ 越大越好；生成偏好 $$C_0 = 32$$ 左右。
- 输出从 occupancy 演变到 SDF / TSDF，TripoSG 加了法线（权重 10）和 eikonal（0.1）损失。
- 棱角：Dora 按二面角找棱边、额外采样、两路交叉注意力；Hunyuan3D 2.0 重要性采样。
- 生成模型：不加位置编码的 DiT。三种结构：自注意力加交叉注意力（3DShape2VecSet、CLAY）、U-ViT 式长跳连（TripoSG、Hunyuan3D 2.1）、MMDiT 双流加单流（Hunyuan3D 2.0、Step1X-3D、Seed3D）。训练目标从 EDM / DDPM 演变到 rectified flow。
- 条件：DINOv2（局部、几何）为主，TripoSG 再加 CLIP（全局、语义）；输入图去背景、居中、白底。
- 规模：CLAY 52.7 万数据、1.5B；TripoSG 200 万数据、1.5B / 4B，160 张 A100 三周；数据清洗的影响最大。
- 局限：细节受 token 数限制，解码要对每个查询点看全部 token；没有位置，不能局部编辑、不能像素对齐。LATTICE 的 VoxSet 把 latent 锚定在粗体素上，是通向稀疏体素的中间形态。
- **易错点**：“latent 不加位置编码”指 token 之间没有顺序，输入点和查询点的坐标仍然要做傅里叶编码；latent 要先归一化尺度再训练生成模型；token 数改变时要做时间偏移；SDF 和 occupancy 取 mesh 的阈值不同（0 和 0.5）；FPS 依赖起点，同一形状的 latent 不唯一；论文里的“latent 维度”可能指 $$C_0$$，也可能指网络宽度，读的时候要分清。

