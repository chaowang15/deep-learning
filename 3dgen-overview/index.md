---
date: 2026-12-01 16:31:00 -0800
tags: [Diffusion, 3D Generation, 3D]
keywords: >-
  3D generation, text-to-3D, image-to-3D, 3D asset generation, textured mesh, score distillation sampling, SDS, DreamFusion, probability density distillation, U-Net Jacobian, classifier-free guidance, mode seeking, over-saturation, Janus problem, view-dependent prompt, Magic3D, coarse-to-fine, DMTet, variational score distillation, VSD, ProlificDreamer, particle-based variational inference, Wasserstein gradient flow, LoRA, Score Jacobian Chaining, DMD, Zero-1-to-3, Zero123, Zero123++, MVDream, SyncDreamer, Wonder3D, multi-view diffusion, cross-view attention, Plücker ray, feed-forward reconstruction, LRM, Instant3D, InstantMesh, FlexiCubes, LGM, CRM, canonical coordinate map, native 3D latent, vecset, 3DShape2VecSet, CLAY, Hunyuan3D, TripoSG, sparse voxel, TRELLIS, TRELLIS.2, autoregressive mesh, MeshGPT, PBR texture, Objaverse, Objaverse-XL, Chamfer distance, F-score, ULIP, Uni3D.
summary: >-
  三维生成系列的第 1 篇：从文本或一张图生成带贴图的三维资产，为什么比图像生成难，领域的五条技术路线怎样演进。本文完整推导 SDS（从扩散损失求导、去掉 U-Net Jacobian、它其实是一个反向 KL 的梯度），讲清为什么它需要很大的 CFG、为什么会过饱和和出现多面的 Janus 问题，以及 VSD 怎样把三维参数看成一个分布、SDS 是它的单点特例；再讲多视角扩散（Zero123 到 Wonder3D）和前馈重建（InstantMesh、LGM、CRM）组成的两阶段管线、它的误差从哪里来，以及为什么领域转向了原生 3D latent。附二维玩具上的 SDS / VSD 实验和一个图生 3D 的 GPU 实验设计。
layout: note
title: "三维生成全景：从 SDS 到多视角重建"
description: "An overview of 3D asset generation, the first post of a series: why text/image-to-3D is harder than images, a taxonomy of five lines of work, a full derivation of score distillation sampling (SDS) as a reverse-KL gradient, CFG, mode seeking, over-saturation and the Janus problem, Magic3D, variational score distillation (VSD) with SDS as its Dirac special case, multi-view diffusion (Zero123, Zero123++, MVDream, SyncDreamer, Wonder3D), feed-forward reconstruction (LRM, InstantMesh, LGM, CRM) and where two-stage pipelines fail, why the field moved to native 3D latents (vecset, sparse voxels), data and metrics, a 2D toy SDS/VSD experiment and a GPU experiment design."
---

<style>
.g3-fig{margin:1.4em 0}
.g3-fig svg{width:100%;height:auto;display:block;max-width:820px;margin:0 auto}
.g3-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.g3-fig svg .sm{font-size:11px;fill:#667085}
.g3-fig svg .lab{font-size:12.5px;font-weight:600}
.g3-fig svg .acc{font-size:11px;fill:#2f5d8a;font-weight:600}
.g3-fig svg .red{font-size:11px;fill:#b42318}
.g3-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.g3-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.g3-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 三维生成全景：从 SDS 到多视角重建

图像生成已经能做到“输入一句话，几秒钟得到一张以假乱真的图”。三维生成想做的是同一件事，只是输出换成一个**三维资产**：一个带贴图的 mesh，可以放进游戏引擎、AR 应用或者动画管线里，从任意角度看都对，能重新打光，最好还能绑骨骼做动画。这件事难得多，过去四年里它的主流做法换了好几次：先是不用任何三维数据、拿二维扩散模型逐个物体“蒸馏”出三维（2022–2023），然后是先生成多视角图像再重建成三维的两阶段管线（2023–2024），到 2024–2026 年，主流变成了在大规模三维数据上直接训练的“原生 3D latent”生成模型。

这是“三维生成”系列的第 1 篇。本文先画出整个领域的地图，再详细讲前两代方法：**分数蒸馏采样**（SDS：拿一个现成的文生图扩散模型当“裁判”，从随机角度给三维物体的渲染图提修改意见，再把意见传回三维物体）和它的改进 VSD，**多视角扩散**，以及**前馈重建**。它们本身已经不是最新的做法，但后面几乎所有工作都在回答它们暴露出的问题：为什么蒸馏出来的物体颜色过饱和、会长出两张脸，为什么两阶段管线的几何总是差一点。最后简要说明领域为什么转向原生 3D latent，以及系列后面各篇讲什么。

## 参考资料

本文主要参考 DreamFusion [[1]](#ref-1)、ProlificDreamer [[3]](#ref-3)、Zero-1-to-3 [[5]](#ref-5) 和 InstantMesh [[12]](#ref-12)；其余各条路线的概况参考了本系列的调研笔记，数字都对照论文正文或官方仓库核对过。正文中用 [n] 标注具体出处，只在一处提到的论文直接在正文里给出链接。

- <a id="ref-1"></a>**[1] 主论文（SDS）**：Ben Poole, Ajay Jain, Jonathan T. Barron, Ben Mildenhall. *DreamFusion: Text-to-3D using 2D Diffusion*. ICLR 2023. [arXiv:2209.14988](https://arxiv.org/abs/2209.14988)。第 3 节（SDS 的推导和它与概率密度蒸馏的关系）、第 4 节（NeRF、着色、视角相关的提示词）、附录里的 CFG 消融。
- <a id="ref-2"></a>**[2] Magic3D**：Chen-Hsuan Lin, Jun Gao, Luming Tang et al. *Magic3D: High-Resolution Text-to-3D Content Creation*. CVPR 2023. [arXiv:2211.10440](https://arxiv.org/abs/2211.10440)。先粗后精的两阶段优化。
- <a id="ref-3"></a>**[3] 主论文（VSD）**：Zhengyi Wang, Cheng Lu, Yikai Wang, Fan Bao, Chongxuan Li, Hang Su, Jun Zhu. *ProlificDreamer: High-Fidelity and Diverse Text-to-3D Generation with Variational Score Distillation*. NeurIPS 2023. [arXiv:2305.16213](https://arxiv.org/abs/2305.16213)。第 3 节（把三维参数看成分布、Wasserstein 梯度流、SDS 是单点特例）和二维实验。
- <a id="ref-4"></a>**[4] SJC**：Haochen Wang, Xiaodan Du, Jiahao Li, Raymond A. Yeh, Greg Shakhnarovich. *Score Jacobian Chaining: Lifting Pretrained 2D Diffusion Models for 3D Generation*. CVPR 2023. [arXiv:2212.00774](https://arxiv.org/abs/2212.00774)。和 SDS 同期、从 score 链式法则出发得到几乎相同的更新。
- <a id="ref-5"></a>**[5] Zero-1-to-3**：Ruoshi Liu, Rundi Wu, Basile Van Hoorick, Pavel Tokmakov, Sergey Zakharov, Carl Vondrick. *Zero-1-to-3: Zero-shot One Image to 3D Object*. ICCV 2023. [arXiv:2303.11328](https://arxiv.org/abs/2303.11328)。以相对相机位姿为条件的新视角扩散模型。
- <a id="ref-6"></a>**[6] Zero123++**：Ruoxi Shi et al. *Zero123++: a Single Image to Consistent Multi-view Diffusion Base Model*. 2023. [arXiv:2310.15110](https://arxiv.org/abs/2310.15110)，[代码](https://github.com/SUDO-AI-3D/zero123plus)。六个视角拼成一张图同时生成。
- <a id="ref-7"></a>**[7] MVDream**：Yichun Shi, Peng Wang, Jianglong Ye, Mai Long, Kejie Li, Xiao Yang. *MVDream: Multi-view Diffusion for 3D Generation*. ICLR 2024. [arXiv:2308.16512](https://arxiv.org/abs/2308.16512)。跨视角的 3D 自注意力和多视角 SDS。
- <a id="ref-8"></a>**[8] SyncDreamer**：Yuan Liu, Cheng Lin, Zijiao Zeng et al. *SyncDreamer: Generating Multiview-consistent Images from a Single-view Image*. ICLR 2024. [arXiv:2309.03453](https://arxiv.org/abs/2309.03453)。
- <a id="ref-9"></a>**[9] Wonder3D**：Xiaoxiao Long, Yuan-Chen Guo, Cheng Lin et al. *Wonder3D: Single Image to 3D using Cross-Domain Diffusion*. CVPR 2024. [arXiv:2310.15008](https://arxiv.org/abs/2310.15008)。
- <a id="ref-10"></a>**[10] LRM**：Yicong Hong, Kai Zhang, Jiuxiang Gu et al. *LRM: Large Reconstruction Model for Single Image to 3D*. ICLR 2024. [arXiv:2311.04400](https://arxiv.org/abs/2311.04400)。
- <a id="ref-11"></a>**[11] Instant3D**：Jiahao Li, Hao Tan, Kai Zhang et al. *Instant3D: Fast Text-to-3D with Sparse-View Generation and Large Reconstruction Model*. ICLR 2024. [arXiv:2311.06214](https://arxiv.org/abs/2311.06214)。
- <a id="ref-12"></a>**[12] 主论文（两阶段管线）**：Jiale Xu, Weihao Cheng, Yiming Gao, Xintao Wang, Shenghua Gao, Ying Shan. *InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models*. 2024. [arXiv:2404.07191](https://arxiv.org/abs/2404.07191)，[代码](https://github.com/TencentARC/InstantMesh)。第 9 节 GPU 实验用的就是它的开源实现。
- <a id="ref-13"></a>**[13] LGM**：Jiaxiang Tang, Zhaoxi Chen, Xiaokang Chen, Tengfei Wang, Gang Zeng, Ziwei Liu. *LGM: Large Multi-View Gaussian Model for High-Resolution 3D Content Creation*. ECCV 2024. [arXiv:2402.05054](https://arxiv.org/abs/2402.05054)。
- <a id="ref-14"></a>**[14] CRM**：Zhengyi Wang, Yikai Wang, Yifei Chen et al. *CRM: Single Image to 3D Textured Mesh with Convolutional Reconstruction Model*. ECCV 2024. [arXiv:2403.05034](https://arxiv.org/abs/2403.05034)。
- <a id="ref-15"></a>**[15] FlexiCubes**：Tianchang Shen, Jacob Munkberg, Jon Hasselgren et al. *Flexible Isosurface Extraction for Gradient-Based Mesh Optimization*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2308.05371](https://arxiv.org/abs/2308.05371)。
- <a id="ref-16"></a>**[16] Objaverse**：Matt Deitke et al. *Objaverse: A Universe of Annotated 3D Objects*. CVPR 2023. [arXiv:2212.08051](https://arxiv.org/abs/2212.08051)。
- <a id="ref-17"></a>**[17] Objaverse-XL**：Matt Deitke et al. *Objaverse-XL: A Universe of 10M+ 3D Objects*. NeurIPS 2023 Datasets and Benchmarks. [arXiv:2307.05663](https://arxiv.org/abs/2307.05663)。
- <a id="ref-18"></a>**[18] 3DShape2VecSet**：Biao Zhang, Jiapeng Tang, Matthias Nießner, Peter Wonka. *3DShape2VecSet: A 3D Shape Representation for Neural Fields and Generative Diffusion Models*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2301.11445](https://arxiv.org/abs/2301.11445)。
- <a id="ref-19"></a>**[19] TRELLIS**：Jianfeng Xiang et al. *Structured 3D Latents for Scalable and Versatile 3D Generation*. CVPR 2025. [arXiv:2412.01506](https://arxiv.org/abs/2412.01506)。
- <a id="ref-20"></a>**[20] TRELLIS.2**：Jianfeng Xiang et al. *Native and Compact Structured Latents for 3D Generation*. CVPR 2026. [arXiv:2512.14692](https://arxiv.org/abs/2512.14692)。
- <a id="ref-21"></a>**[21] threestudio**：Yuan-Chen Guo et al. *threestudio: A unified framework for 3D content generation*. 2023. [github.com/threestudio-project/threestudio](https://github.com/threestudio-project/threestudio)。DreamFusion、Magic3D、ProlificDreamer 等优化法的开源复现。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 三维资产要满足什么、为什么比图像难；最朴素的办法为什么不行；借二维模型当裁判（SDS 的直观）；它的问题怎样引出后来的路线；领域全景和系列安排 |
| [2](#2-符号约定) | 符号约定 | 渲染器 $$g(\theta, c)$$、扩散记号、CFG 的两种写法 |
| [3](#3-路线一用-2d-扩散模型蒸馏出-3d) | 路线一：蒸馏优化 | SDS 的推导；它是反向 KL 的梯度；一维手算；大 CFG、mode seeking、过饱和；Janus 问题；Magic3D；VSD 和 SDS 的关系 |
| [4](#4-路线二多视角扩散) | 路线二：多视角扩散 | Zero123 的相机条件；拼图和跨视角注意力；SyncDreamer 的三维特征体；Wonder3D 的法线；一致性从哪里来 |
| [5](#5-路线三前馈重建) | 路线三：前馈重建 | LRM 回顾；InstantMesh、LGM、CRM；两阶段管线的误差来源 |
| [6](#6-为什么转向原生-3d-latent) | 为什么转向原生 3D latent | 两阶段的天花板；vecset 和稀疏体素；纹理、自回归 mesh；五条路线的对比表 |
| [7](#7-数据与评测) | 数据与评测 | Objaverse 和清洗；常用指标和它们的局限 |
| [8](#8-实现二维玩具上的-sds-和-vsd) | 实现 | 一维的最小版本；解析的扩散先验、SDS、粒子版 VSD，代码检查 |
| [9](#9-实验) | 实验 | 二维玩具上的 CFG 和多样性；图生 3D 的 GPU 实验设计（结果待补） |
| [10–12](#10-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **扩散模型和预测噪声**：前向加噪 $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$、去噪网络预测噪声 $$\hat\epsilon$$ 的训练目标，见 [DDPM 篇第 7 节](/deep-learning/ddpm-from-scratch/#7-训练)。本文用连续时间的写法（[Score SDE 篇第 5 节](/deep-learning/score-sde/#5-连续时间sde)）。
- **score 和 Tweedie 公式**：预测噪声等价于估计 score，$$\hat\epsilon = -\sigma_t\nabla_{x_t}\log p_t(x_t)$$，见[数学基础第 10.4 节](/deep-learning/math-foundation/#104-tweedie-公式预测噪声等价于估计-score)和 [Score SDE 篇的“什么是 score”](/deep-learning/score-sde/#12-什么是-score)。SDS 的推导全靠这个关系。
- **CFG**：$$\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u)$$，$$w = 1$$ 是普通的条件生成，见 [DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)。论文写成 $$(1+\omega)\hat\epsilon_c - \omega\hat\epsilon_u$$ 时要换算成 $$w = 1 + \omega$$。
- **前向 KL 和反向 KL**：反向 KL 会“锁定”一个峰（mode seeking），见[数学基础第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)。
- **三维表示和可微渲染**：NeRF 和体渲染（[NeRF 篇](/deep-learning/nerf/)）、3D Gaussian Splatting（[3DGS 篇](/deep-learning/3dgs/)）、Triplane 和 LRM（[Triplane 篇第 6.6 节](/deep-learning/triplane/#66-前馈重建和生成里的-triplane)）。本文把它们都当作“一个可微的渲染器 $$g(\theta, c)$$”来用，不再重讲。
- **相机**：内参、外参和球面上的相机位姿，见[三维基础篇第 6 节](/deep-learning/3d-basics/#6-相机模型)。
- **LoRA**：VSD 用一个 LoRA 去拟合当前三维物体的渲染分布，见 [LoRA 篇](/deep-learning/lora/)。

## 1. 背景

这一章从“想要什么”讲起：三维资产要满足哪些要求，为什么不能照搬图像生成，最朴素的两种办法卡在哪里；然后讲 DreamFusion 的核心想法，也就是标题里的 SDS：不让二维模型直接画三维，而是让它当裁判；最后看这个想法遇到的问题怎样一步步引出了后来的几条技术路线，用一张全景图把它们放在一起。这一章不做推导，公式留到第 3 节。

### 1.1 想要什么样的三维资产

输入是一段文本（text-to-3D）或者一张物体的照片（image-to-3D），输出是一个**能直接用的三维资产**。在游戏、影视和数字人的管线里，“能用”通常指：

- **几何**：一个三角形 mesh，表面封闭、没有漂浮的碎片和自相交，从背面、底面看也合理；
- **外观**：UV 展开（见[UV 和贴图篇第 3.1 节](/deep-learning/uv-texture/#31-每个角一个-uv接缝和顶点拆分)）和贴图，最好是 PBR（见[PBR 篇第 1.2 节](/deep-learning/3dgen-pbr/#12-pbr-是什么为什么是标准)） 材质（base color、金属度、粗糙度），贴图里不带烘焙（见[UV 和贴图篇第 6.1 节](/deep-learning/uv-texture/#61-通用流程)）进去的光照，换一个环境光也能正确显示；
- **拓扑**：面数适中、布线规整，方便后续编辑、减面、绑定骨骼（见[三维动画篇](/deep-learning/3d-animation/)）。

一个 NeRF 或一团 3D 高斯从某些角度渲染得很好看，离这个标准还很远：它的几何是隐式的或者是一堆离散的点，导出成 mesh 要额外的一步（本系列第 2 篇[《从 mesh 到训练数据，再从场回到 mesh》](/deep-learning/3dgen-mesh/)专门讲），外观里混着光照，也没有 UV。三维生成的工作，一部分在提高“看起来对不对”，另一部分在缩短从“看起来对”到“能用”的距离。

### 1.2 为什么比图像生成难

**数据少，而且杂。** 训练 Stable Diffusion（见[SD 篇](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流)）用的 LAION-5B 有约 58.5 亿个图文对；最大的公开三维数据集 Objaverse 有约 81.8 万个物体 [[16]](#ref-16)，扩展版 Objaverse-XL 约 1020 万个 [[17]](#ref-17)，差了两到三个数量级。而且三维数据的质量参差不齐：大量扫描件、整个场景、没有贴图的白模、低面数的玩具、重复的物体，清洗之后能用来训练生成模型的通常只有几十万到两百万个（第 7.1 节）。

**表示不统一。** 图像就是一个像素网格，三维却有很多种表示：mesh（顶点数和面数都不固定，是一个不规则的图）、点云、体素、SDF（见[从场到 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)）、NeRF、3D 高斯、Triplane……没有一种是“又规则、又紧凑、又能直接用”的。神经网络擅长处理规则的张量，mesh 却是最不规则的那种。所以每一条技术路线首先要回答“在什么表示上生成”。

**输出要能用，评判标准更严。** 一张图只需要从一个角度看起来对；一个三维物体要从所有角度都对，背面和内部也不能出问题，还要满足上一小节的那些工程要求。图像生成有 FID 这样大家公认的指标（见[评测指标篇](/deep-learning/metrics/)），三维生成到现在也没有（第 7.2 节）。

### 1.3 最朴素的想法和它的问题

面对“三维数据少、二维图像多”的局面，最先想到的有两种办法，它们各自卡在一个地方。

**照搬图像生成：直接在三维数据上训练一个生成模型。** 这是最直接的思路，2024 年之后的原生 3D latent（第 6 节）走的正是这条路。但在 2022 年，它卡在上一小节的前两个问题上。一是数据：Objaverse 到 2022 年 12 月才发布 [[16]](#ref-16)，之前常用的 ShapeNet 只有约 5.1 万个物体，而且按类别整理（第 7.1 节），在这样的数据上训练的模型只能生成椅子、汽车这类见过的类别，理解不了“一只戴着礼帽的柯基”这样的任意描述。二是表示：没有一种三维表示能像像素网格那样又规则、又能直接交给网络。

**先用文生图模型画几张不同角度的图，再重建成三维。** 文生图模型见过几十亿张图，几乎什么都能画；从多张照片重建三维又是成熟的技术（NeRF 就是这样做的，见前置知识）。把两者接起来：让模型分别画“柯基的正面”“柯基的侧面”“柯基的背面”，再交给 NeRF 重建。问题在于，重建要求这些照片拍的是**同一个**物体：物体上的每一点在不同照片里的位置和颜色都要对得上。而文生图模型每张图都是独立生成的，它不知道相机在哪里，也不记得上一张画了什么：正面画的是一只黄白色的柯基，背面可能画成花色、姿势都不同的另一只，甚至还是一张正脸，因为网上动物的照片大多是正面拍的，模型对“背面”的理解本身就很弱。几张互相矛盾的照片交给 NeRF，得到的只能是一团模糊、到处漂浮着碎片的东西。

第一种办法缺的是三维数据，第二种办法缺的是视角之间的一致性。DreamFusion 换了一个角度：不让二维模型直接“画”，而是让它“评判”。

### 1.4 核心想法：借二维模型当裁判

**评判的标准。** 2022 年已经有在几十亿张图上训练好的文生图扩散模型，却没有规模相当的“文本–三维”数据。DreamFusion [[1]](#ref-1) 的出发点是一个简单的标准：如果一个三维物体是“一只柯基”，那么从任何角度给它拍一张照片，文生图模型都应该认为这张照片像“一只柯基”。这里视角之间的一致性由三维物体自己保证（所有照片都是同一个物体拍的），二维模型只需要判断每一张像不像，正好避开了上一小节第二种办法的问题。问题于是变成：能不能把文生图模型当成一个**裁判**，只看渲染出来的二维图，就告诉我们三维物体该怎样修改？

**打个比方。** 一位雕塑家要按一句描述捏一个泥塑，旁边有一位评委，他看过无数照片，却看不到泥塑本身，只能看雕塑家从随机角度拍的照片。每拍一张，评委就在照片上圈出“这里应该改成这样”；雕塑家把照片上的修改对应回泥塑上，捏一下，再换个角度拍下一张。评委自己从头到尾不学习、不改变看法；重复成千上万次以后，泥塑从哪个角度拍都能让评委满意。对应到 DreamFusion：

1. 泥塑是一个三维表示，例如一个随机初始化的 NeRF，它的参数记作 $$\theta$$；
2. 拍照是可微渲染：随机选一个相机，渲染出一张图 $$x$$；
3. 评委是一个冻结的文生图扩散模型，它给出“这张图该怎样改才更像提示词”的方向；
4. 把照片上的修改对应回泥塑，就是把这个方向经过可微渲染器反向传播（见[神经网络基础第 5 节](/deep-learning/nn-basics/#5-反向传播与-autograd)）到 $$\theta$$ 上，更新三维物体；
5. 换一个相机，重复上万步。

这套做法的名字就是 **SDS**，**Score Distillation Sampling**（分数蒸馏采样）的缩写，由 Google 的 DreamFusion 在 2022 年 9 月提出。它不是一个模型，也不是一种三维表示，而是**一种损失（准确地说是一个梯度）**：它让一个只会生成二维图像的扩散模型，能够给任意一个可微的三维表示提供“往哪里改”的信号。DreamFusion 用它第一次做到了不用任何三维训练数据的 text-to-3D。

**裁判怎样给出修改方向。** 扩散模型并不会直接输出“这张图有多像柯基”的分数，它只会做一件事：给一张加了噪声的图，预测里面的噪声。SDS 利用的正是这一点。把渲染图 $$x$$ 加上一份已知的噪声 $$\epsilon$$ 得到 $$x_t = \alpha_t x + \sigma_t\epsilon$$，交给冻结的扩散模型，得到预测的噪声 $$\hat\epsilon$$。这里 $$\alpha_t$$、$$\sigma_t$$ 是由噪声水平 $$t$$ 决定的两个系数，$$t$$ 越大，$$\sigma_t$$ 越大、图里的噪声越多（见前置知识）。预测噪声等价于模型对“去噪之后的干净图”的猜测：从 $$x_t$$ 里减掉预测的噪声再除以 $$\alpha_t$$，得到 $$\hat x_0 = (x_t - \sigma_t\hat\epsilon)/\alpha_t$$。把 $$x_t$$ 的定义代进去，可以得到

$$
\hat\epsilon - \epsilon = \frac{\alpha_t}{\sigma_t}\,\big(x - \hat x_0\big)
$$

也就是说，$$\hat\epsilon - \epsilon$$ 正比于“当前的渲染图”和“模型心目中这张图应该是什么样”之差。如果渲染图已经很像柯基，模型的猜测就和它差不多，两者之差接近 0；如果不像，差值就指出了该改的地方。这就是评委在照片上画的圈。SDS 把这个差值当成渲染图该改变的方向，只经过可微渲染器传回三维参数 $$\theta$$，扩散模型本身既不求导也不更新。每一步换一个相机、一个噪声水平和一份新噪声，重复上万步，三维物体就从各个角度都“通过了裁判”。把这件事写成梯度公式、说明为什么可以不对扩散模型求导，是第 3.1–3.3 节的内容（流程图在第 3.1 节）。

**名字里的三个词。**

- **分数（score）**：指 score 函数（见[数学基础第 10.1 节](/deep-learning/math-foundation/#101-定义)）$$\nabla_x\log p(x)$$，即“往哪个方向改，图像的概率密度增加得最快”。预测噪声和 score 只差一个系数（$$\hat\epsilon = -\sigma_t\nabla_{x_t}\log p_t$$，见前置知识），所以 SDS 用的修改方向本质上就是扩散模型给出的 score。
- **蒸馏（distillation）**：把一个模型学到的知识转移到另一个东西上。通常的知识蒸馏是让一个小网络模仿大网络的输出；SDS 里的“学生”不是网络，而是一个三维物体（例如 NeRF 的权重）：二维模型关于“柯基长什么样”的知识，被一步步灌进这个物体里。DreamFusion 把这个过程叫概率密度蒸馏（第 3.3 节）。
- **采样（sampling）**：DreamFusion 希望优化出来的三维物体，就像从扩散模型的分布里抽出的一个样本。这个词其实不准确：第 3.3–3.5 节会看到，SDS 做的是找分布的峰（mode seeking），不是真正的采样。这正是它颜色过饱和、多样性差的根源，也是 VSD 要修正的地方。

**和普通的扩散采样有什么不同。**

| | 普通的扩散采样（DDPM、DDIM 等） | SDS |
|---|---|---|
| 被更新的东西 | 图像（或 latent）本身 | 三维表示的参数 $$\theta$$；图像始终是它的渲染结果 |
| 每一步做什么 | 从 $$x_t$$ 去噪到更小的噪声水平，从纯噪声开始依次走完 | 随机取一个噪声水平和一份新噪声，没有“从纯噪声开始”的过程 |
| 扩散模型 | 冻结，只做前向 | 冻结，只做前向，也不对它反向传播 |
| 结果 | 一张图 | 一个从各个角度渲染都像提示词的三维物体 |
| 耗时 | 几秒到几十秒 | 每个物体几十分钟到几个小时 |

**为什么放进标题。**

1. **它是这个领域的起点。** 它第一次证明了“只靠二维图像的先验也能生成三维”，后来蒸馏优化这条路线上的工作（Magic3D、VSD 等，第 3 节）都是在改进它。
2. **它是一个通用的工具。** 任何可以可微渲染的表示（NeRF、mesh、3D 高斯）、任何二维扩散模型都能接上。它后来被用在 3D 高斯生成、贴图精修和三维编辑里，同样的思想还被推广到把多步扩散模型蒸馏成一步生成器（第 3.8 节末尾的 DMD）。

### 1.5 这个想法遇到的问题，和后来的路线

DreamFusion 证明了“借二维模型当裁判”行得通，但得到的物体离“能用的资产”还很远。它暴露的问题按下面的顺序看，每一个都催生了一条新的路线（下一小节全景图里的虚线箭头）。

**裁判只会把物体推向“最典型”的样子。** 裁判每次给出的方向，指向的是“最像提示词”的那种图，而不是“各种各样的柯基里随便一只”。于是 SDS 得到的物体颜色过于鲜艳、表面过于光滑（过饱和），换随机种子也得到几乎相同的结果。第 3.3–3.5 节会看到，这是因为 SDS 在找分布的峰而不是采样；同一条路线里的 VSD（第 3.8 节）把三维物体看成一个分布来修正它。

**裁判不知道照片是从哪个角度拍的。** 它对每张照片单独打分，问的只是“像不像柯基”，而训练数据里正面照最多，于是每个角度都被推向“正面照”，背面也长出一张脸，这叫 Janus 问题（第 3.6 节）。解决办法是换一个懂相机的裁判：在三维数据的渲染图上微调二维扩散模型，让它学会“给定相机位姿，画出从那里看到的样子”，再进一步一次画出同一个物体的多个视角，并让它们彼此一致。这就是**多视角扩散**（第 4 节）。有了一致的多视角图，第 1.3 节“先画几张图再重建”的朴素办法重新变得可行。

**每个物体都要从头优化。** 裁判每一步只给一点修改意见，要重复上万步：DreamFusion 一个物体约 1.5 小时 [[1]](#ref-1)，后来的改进也要几十分钟到几个小时。于是有了**前馈重建**（第 5 节）：训练一个大网络，输入几张视角图，一次前向直接输出三维，几秒钟完成。多视角扩散和前馈重建接起来，就是 2023–2024 年最流行的两阶段管线。

**几张二维图终究不是三维。** 两阶段管线的几何质量，取决于中间那几张多视角图是否一致；而这种一致性只是二维模型在训练数据上学到的“软”约束，背面和细节仍然会各猜各的（第 5.5 节）。到 2024 年前后，三维数据已经能清洗出几十万到两百万个可用的资产，领域回到了第 1.3 节的第一种朴素办法：直接在三维数据上训练生成模型，也就是**原生 3D latent**（第 6 节）。

### 1.6 领域全景

把 2022 到 2026 年的工作按“怎样利用先验、在什么表示上生成”来分，大致是五条路线（下图）。前三条是本文的内容，后两条是本系列后面几篇的内容。

<figure class="g3-fig">
<svg viewBox="0 0 820 500" role="img" aria-label="三维生成的五条技术路线和它们的演进关系，以及几何和纹理分开或联合生成的两种方式">
  <defs><marker id="g3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="165" y="22" class="sm">从左到右大致按时间：2020 → 2026</text>
  <path d="M370 18 L640 18" stroke="#98a2b3" marker-end="url(#g3a)"/>
  <rect x="8" y="44" width="804" height="44" rx="6" fill="#fff4ed" stroke="#f9c9a8"/>
  <text x="18" y="63" class="lab">① 蒸馏优化</text><text x="18" y="79" class="sm">2022–2023</text>
  <rect x="165" y="52" width="138" height="28" rx="5" fill="#ffffff" stroke="#c2410c"/><text x="234" y="70" text-anchor="middle">DreamFusion（SDS）</text>
  <rect x="323" y="52" width="80" height="28" rx="5" fill="#ffffff" stroke="#c2410c"/><text x="363" y="70" text-anchor="middle">Magic3D</text>
  <rect x="423" y="52" width="170" height="28" rx="5" fill="#ffffff" stroke="#c2410c"/><text x="508" y="70" text-anchor="middle">ProlificDreamer（VSD）</text>
  <path d="M303 66 L321 66" stroke="#475467" marker-end="url(#g3a)"/><path d="M403 66 L421 66" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="63" class="sm">不用 3D 数据；慢</text><text x="655" y="79" class="acc">本文第 3 节</text>
  <rect x="8" y="110" width="804" height="44" rx="6" fill="#eef4ff" stroke="#b2ccff"/>
  <text x="18" y="129" class="lab">② 多视角扩散</text><text x="18" y="145" class="sm">2023–2024</text>
  <rect x="165" y="118" width="80" height="28" rx="5" fill="#ffffff" stroke="#2f5d8a"/><text x="205" y="136" text-anchor="middle">Zero123</text>
  <rect x="265" y="118" width="160" height="28" rx="5" fill="#ffffff" stroke="#2f5d8a"/><text x="345" y="136" text-anchor="middle">Zero123++ · MVDream</text>
  <rect x="445" y="118" width="180" height="28" rx="5" fill="#ffffff" stroke="#2f5d8a"/><text x="535" y="136" text-anchor="middle">SyncDreamer · Wonder3D</text>
  <path d="M245 132 L263 132" stroke="#475467" marker-end="url(#g3a)"/><path d="M425 132 L443 132" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="129" class="sm">微调 2D 扩散出多视角</text><text x="655" y="145" class="acc">本文第 4 节</text>
  <rect x="8" y="176" width="804" height="44" rx="6" fill="#ecfdf3" stroke="#a6e9c5"/>
  <text x="18" y="195" class="lab">③ 前馈重建</text><text x="18" y="211" class="sm">2023–2024</text>
  <rect x="265" y="184" width="140" height="28" rx="5" fill="#ffffff" stroke="#15803d"/><text x="335" y="202" text-anchor="middle">LRM · Instant3D</text>
  <rect x="425" y="184" width="200" height="28" rx="5" fill="#ffffff" stroke="#15803d"/><text x="525" y="202" text-anchor="middle">InstantMesh · LGM · CRM</text>
  <path d="M405 198 L423 198" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="195" class="sm">几秒出 mesh / 3DGS</text><text x="655" y="211" class="acc">本文第 5 节</text>
  <rect x="8" y="242" width="804" height="76" rx="6" fill="#f4f3ff" stroke="#d9d6fe"/>
  <text x="18" y="261" class="lab">④ 原生 3D latent</text><text x="18" y="277" class="sm">2023–2026</text>
  <rect x="165" y="248" width="120" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="225" y="266" text-anchor="middle">3DShape2VecSet</text>
  <rect x="305" y="248" width="60" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="335" y="266" text-anchor="middle">CLAY</text>
  <rect x="385" y="248" width="175" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="472" y="266" text-anchor="middle">Hunyuan3D 2 · TripoSG</text>
  <path d="M285 262 L303 262" stroke="#475467" marker-end="url(#g3a)"/><path d="M365 262 L383 262" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="568" y="266" class="sm">vecset</text>
  <rect x="385" y="284" width="75" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="422" y="302" text-anchor="middle">TRELLIS</text>
  <rect x="480" y="284" width="85" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="522" y="302" text-anchor="middle">TRELLIS.2</text>
  <path d="M460 298 L478 298" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="573" y="302" class="sm">稀疏体素</text>
  <text x="655" y="261" class="sm">VAE + DiT，当前主流</text><text x="655" y="277" class="acc">本系列第 3、4 篇</text>
  <rect x="8" y="340" width="804" height="44" rx="6" fill="#fdf2fa" stroke="#fcceee"/>
  <text x="18" y="359" class="lab">⑤ 自回归 mesh</text><text x="18" y="375" class="sm">2020–2025</text>
  <rect x="165" y="348" width="72" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="201" y="366" text-anchor="middle">PolyGen</text>
  <rect x="255" y="348" width="78" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="294" y="366" text-anchor="middle">MeshGPT</text>
  <rect x="351" y="348" width="108" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="405" y="366" text-anchor="middle">MeshAnything</text>
  <rect x="477" y="348" width="128" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="541" y="366" text-anchor="middle">BPT · DeepMesh</text>
  <path d="M237 362 L253 362" stroke="#475467" marker-end="url(#g3a)"/><path d="M333 362 L349 362" stroke="#475467" marker-end="url(#g3a)"/><path d="M459 362 L475 362" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="359" class="sm">布线接近手工建模</text><text x="655" y="375" class="acc">本系列第 6 篇</text>
  <path d="M205 80 L205 116" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="212" y="102" class="sm">先验加上相机条件</text>
  <path d="M345 146 L345 182" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="352" y="168" class="sm">生成的视角作为重建的输入</text>
  <path d="M525 212 L525 246" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="532" y="234" class="sm">一致性有天花板 → 直接学 3D</text>
  <path d="M420 312 L420 346" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="427" y="333" class="sm">稠密 mesh 采样的点云作条件，重拓扑</text>
  <rect x="8" y="406" width="804" height="64" rx="6" fill="#f9fafb" stroke="#d0d5dd"/>
  <text x="18" y="425" class="lab">纹理 / PBR</text><text x="18" y="441" class="sm">另一个维度</text>
  <rect x="165" y="414" width="235" height="28" rx="5" fill="#ffffff" stroke="#667085"/><text x="282" y="432" text-anchor="middle">分开：先出白模，再多视角贴图</text>
  <text x="170" y="460" class="sm">CLAY、Hunyuan3D 2.x、Step1X-3D</text>
  <rect x="420" y="414" width="235" height="28" rx="5" fill="#ffffff" stroke="#667085"/><text x="537" y="432" text-anchor="middle">联合：几何和外观在同一 3D 空间</text>
  <text x="425" y="460" class="sm">TRELLIS（同一 latent）、TRELLIS.2（分阶段）</text>
  <text x="725" y="432" class="acc">本系列第 5 篇</text>
  <text x="165" y="492" class="sm">各条路线最后都要从场或体素里取出 mesh（SDF、Marching Cubes、FlexiCubes 等），这一步是本系列第 2 篇的内容。</text>
</svg>
<figcaption>三维生成的五条路线。①–③ 只用（或主要用）二维图像的先验；④ 在大规模三维数据上直接训练生成模型，是 2024 年之后的主流；⑤ 逐个 token 生成三角面，现在主要用来给 ④ 的结果重新布线。虚线箭头是一条路线的问题怎样催生下一条。最下面一行是另一个维度：几何和纹理分开生成，还是在同一个三维表示里联合生成。</figcaption>
</figure>

五条路线各自的想法：

1. **蒸馏优化**（第 3 节）：就是第 1.4 节“借二维模型当裁判”的做法。对一个物体随机初始化一个 NeRF，从随机角度渲染，让扩散模型告诉我们“这张渲染图往哪里改才更像这句话描述的东西”，把这个方向反向传播到 NeRF 的参数上。代表工作是 DreamFusion 的 SDS [[1]](#ref-1)、先粗后精的 Magic3D [[2]](#ref-2) 和把三维参数看成分布的 VSD [[3]](#ref-3)。每个物体都要从头优化几十分钟到几个小时。
2. **多视角扩散**（第 4 节）：在 Objaverse 的渲染图上微调二维扩散模型，让它学会“给定一张图和一个相机位姿，画出从那里看到的样子”（Zero123 [[5]](#ref-5)），再进一步一次生成同一个物体的多个视角，并让这些视角彼此一致（Zero123++、MVDream、SyncDreamer、Wonder3D）。
3. **前馈重建**（第 5 节）：训练一个大网络，输入一张或几张图，一次前向直接输出三维表示（LRM [[10]](#ref-10)）。和 ② 接起来就是 2023–2024 年最流行的两阶段管线：先用多视角扩散生成几张视角图，再用重建网络在几秒内得到 mesh 或 3D 高斯（Instant3D、InstantMesh、LGM、CRM）。
4. **原生 3D latent**（第 6 节简介，本系列第 3、4 篇详细讲）：数据清洗到几十万、上百万个可用资产之后，直接在三维数据上训练：先用 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）把形状压到一个 latent，再在 latent 上训练 DiT（扩散或 flow matching，见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)）。按 latent 的形状又分成 vecset（一组不带坐标的向量）和稀疏体素两支。
5. **自回归 mesh**（[本系列第 6 篇](/deep-learning/3dgen-assets/)）：把 mesh 的顶点和面写成 token 序列，用 GPT 式的模型逐个生成，得到面数少、布线规整、接近艺术家手工建模的结果；目前主要被当作“重拓扑器”，以 ④ 生成的稠密 mesh 为条件重新布线。

纹理和几何的关系是另一个维度：可以先生成白模再贴图（贴图本身又是一个生成问题，常用以几何为条件的多视角扩散），也可以让几何和外观在同一个三维表示里一起生成。

### 1.7 本系列和本文的安排

| 篇 | 主题 | 主要内容 |
|---|---|---|
| 第 1 篇（本文） | 全景：从 SDS 到多视角重建 | 领域分类；SDS、VSD；多视角扩散；前馈重建；数据和评测 |
| 第 2 篇 | [从场到 mesh](/deep-learning/3dgen-mesh/) | SDF 和 watertight 化，Marching Cubes、Dual Contouring、FlexiCubes，以及稀疏体素上的表面提取 |
| 第 3 篇 | [Vecset 路线](/deep-learning/3dgen-vecset/) | 3DShape2VecSet、CLAY、Hunyuan3D、TripoSG 等 |
| 第 4 篇 | [稀疏体素路线](/deep-learning/3dgen-sparse/) | TRELLIS、TRELLIS.2 与相关工作 |
| 第 5 篇 | 纹理与 PBR 材质：[多视角贴图](/deep-learning/3dgen-texture-mv/)、[PBR 材质](/deep-learning/3dgen-pbr/) | 投影补画、多视角同步、UV 空间生成、以几何为条件的多视角贴图、原生 3D 材质 |
| [第 6 篇](/deep-learning/3dgen-assets/) | 艺术家风格的 mesh 和可用资产 | 自回归 mesh、部件、UV、绑定 |


**读完这一章，应该知道：** 三维生成要输出什么样的资产、为什么比图像生成难；SDS 是用一个冻结的二维扩散模型给三维物体当裁判，裁判给出的修改方向就是 $$\hat\epsilon - \epsilon$$，它只经过渲染器传回三维参数；SDS 的三个问题（过饱和、Janus、慢）分别引出了 VSD、多视角扩散和前馈重建，两阶段管线的一致性天花板又引出了原生 3D latent。后面各章按这个顺序展开：第 2 节约定符号；第 3 节推导 SDS、在一维里手算一遍，再讲它的问题、Magic3D 和 VSD；第 4、5 节讲多视角扩散、前馈重建和两阶段管线的误差；第 6 节讲为什么转向原生 3D latent；第 7 节是数据和评测；第 8、9 节是二维玩具上的实现和实验。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$\theta$$ | 三维表示的参数（NeRF 的权重、mesh 的顶点和贴图、3D 高斯的属性；二维玩具里就是一个点） | `theta` | `(N, 2)`（玩具） |
| $$c$$ | 相机位姿（渲染时随机取） | — | |
| $$x = g(\theta, c)$$ | 可微渲染器给出的图像 | `theta`（玩具里 $$g$$ 是恒等映射） | `(N, 2)` |
| $$y$$ | 条件：文本提示词或输入图像 | — | |
| $$t \in [0, 1]$$；$$\alpha_t, \sigma_t$$ | 扩散时间（$$t = 0$$ 是数据）；信号和噪声的系数，$$\alpha_t^2 + \sigma_t^2 = 1$$ | `t`；`a`、`s` | `(N,)` |
| $$x_t = \alpha_t x + \sigma_t\epsilon$$ | 加噪后的渲染图 | `x_t` | `(N, 2)` |
| $$\hat\epsilon_\phi(x_t; y, t)$$ | 冻结的预训练扩散模型预测的噪声（已含 CFG） | `eps_hat`、`e_pre` | `(N, 2)` |
| $$w$$ | CFG 尺度，全站写法 $$\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u)$$ | `w_cfg` | |
| $$\omega(t)$$ | 各时间步的权重 | — | |
| $$\mu(\theta \mid y)$$ | VSD 里三维参数的分布，用 $$n$$ 个粒子 $$\theta^{(i)}$$ 表示 | `theta` | `(n, 2)` |
| $$q_t(x_t \mid c, y)$$ | $$\theta \sim \mu$$ 时加噪渲染图的分布 | — | |
| $$\hat\epsilon_\psi(x_t; y, t, c)$$ | 拟合 $$q_t$$ 的噪声预测（VSD 里是一个 LoRA；玩具里由粒子精确算出） | `eps_particles`、`e_ref` | `(N, 2)` |

几点说明：

- **和论文记号的对应。** DreamFusion 把预训练模型记作 $$\hat\epsilon_\phi$$、时间权重记作 $$w(t)$$；ProlificDreamer 把预训练模型记作 $$\epsilon_{\text{pretrain}}$$、LoRA 记作 $$\epsilon_\phi$$。本文统一用 $$\hat\epsilon_\phi$$ 表示预训练模型、$$\hat\epsilon_\psi$$ 表示 LoRA，时间权重写成 $$\omega(t)$$，把 $$w$$ 留给 CFG。
- **CFG 的换算。** DreamFusion 写成 $$(1+\omega)\hat\epsilon_c - \omega\hat\epsilon_u$$ 并取 $$\omega = 100$$，换成全站写法是 $$w = 101$$；ProlificDreamer 的 7.5 用的是 Stable Diffusion 的写法，就是全站的 $$w = 7.5$$。本文提到具体数值时都换算成全站写法，差 1 的地方不影响结论。
- **时间。** 论文里的时间步是离散的；本文按全站的连续写法 $$t \in [0, 1]$$，玩具实验用余弦形式的噪声调度（见[从零实现 DDPM 第 4 节](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)）$$\alpha_t = \cos(\pi t/2)$$，$$\sigma_t = \sin(\pi t/2)$$。

## 3. 路线一：用 2D 扩散模型蒸馏出 3D

### 3.1 问题设定

DreamFusion [[1]](#ref-1) 要解决的是 text-to-3D，但手里没有任何三维数据，只有一个在几十亿张图上训练好的文生图扩散模型（Imagen 的 $$64 \times 64$$ 基础模型）。第 1.4 节已经用“雕塑家和评委”的比方讲过它的想法，这里把它写成一个具体的优化问题：

- 三维物体用一个 NeRF 表示（参数 $$\theta$$），配上一个可微的渲染器 $$x = g(\theta, c)$$，给定相机 $$c$$ 渲染出一张图；
- 每一步随机取一个相机（物体周围的球面上），渲染一张图，交给**冻结的**扩散模型去“评判”，得到一个“这张图往哪里改”的方向，再反向传播到 $$\theta$$；
- 迭代上万步，直到从各个角度渲染出来的图都让扩散模型满意。

整个过程里扩散模型的参数不变，变的只有三维物体。这和训练一个生成模型完全不同：**每生成一个物体都要单独优化一次**，DreamFusion 在 4 块 TPUv4 芯片上优化 15000 步，约 1.5 小时 [[1]](#ref-1)。问题只剩一个：“评判”的方向怎么算。

<figure class="g3-fig">
<svg viewBox="0 0 820 230" role="img" aria-label="SDS 的流程：渲染、加噪、冻结的扩散模型预测噪声，梯度只经过渲染器回到三维参数">
  <defs><marker id="g3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="g3r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b42318"/></marker></defs>
  <rect x="10" y="70" width="150" height="56" rx="6" fill="#f4f3ff" stroke="#6941c6"/>
  <text x="85" y="94" text-anchor="middle">三维参数 θ</text><text x="85" y="112" text-anchor="middle" class="sm">NeRF / mesh / 3D 高斯</text>
  <rect x="190" y="70" width="140" height="56" rx="6" fill="#f2f4f7" stroke="#344054"/>
  <text x="260" y="94" text-anchor="middle">可微渲染</text><text x="260" y="112" text-anchor="middle" class="mono">x = g(θ, c)</text>
  <text x="260" y="30" text-anchor="middle" class="sm">随机相机 c</text><path d="M260 36 L260 66" stroke="#475467" marker-end="url(#g3b)"/>
  <rect x="360" y="70" width="150" height="56" rx="6" fill="#f2f4f7" stroke="#344054"/>
  <text x="435" y="94" text-anchor="middle">加噪</text><text x="435" y="112" text-anchor="middle" class="mono">x_t = α_t x + σ_t ε</text>
  <text x="435" y="30" text-anchor="middle" class="sm">随机 t、ε</text><path d="M435 36 L435 66" stroke="#475467" marker-end="url(#g3b)"/>
  <rect x="540" y="70" width="170" height="56" rx="6" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="625" y="94" text-anchor="middle">冻结的扩散模型</text><text x="625" y="112" text-anchor="middle" class="mono">ε̂_φ(x_t; y, t)，含 CFG</text>
  <text x="625" y="30" text-anchor="middle" class="sm">提示词 y</text><path d="M625 36 L625 66" stroke="#475467" marker-end="url(#g3b)"/>
  <rect x="735" y="70" width="75" height="56" rx="6" fill="#fffbeb" stroke="#f79009"/>
  <text x="772" y="102" text-anchor="middle" class="mono">ε̂ − ε</text>
  <path d="M160 98 L186 98" stroke="#475467" marker-end="url(#g3b)"/><path d="M330 98 L356 98" stroke="#475467" marker-end="url(#g3b)"/>
  <path d="M510 98 L536 98" stroke="#475467" marker-end="url(#g3b)"/><path d="M710 98 L731 98" stroke="#475467" marker-end="url(#g3b)"/>
  <path d="M772 126 L772 180 L85 180 L85 130" stroke="#b42318" fill="none" stroke-dasharray="5 3" marker-end="url(#g3r)"/>
  <text x="430" y="198" text-anchor="middle" class="red">梯度 ω(t)(ε̂ − ε) ∂x/∂θ：只穿过渲染器，不对扩散模型求导</text>
  <text x="625" y="150" text-anchor="middle" class="sm">去掉 ∂ε̂/∂x_t（U-Net Jacobian）</text>
  <path d="M560 158 L690 142" stroke="#b42318"/>
</svg>
<figcaption>SDS 的一次迭代。渲染一张图并加噪，冻结的扩散模型预测噪声；预测的噪声减去真正加进去的噪声，就是这张图应该改变的方向（红色虚线），它只经过渲染器的 Jacobian 回到三维参数，不需要对扩散模型的 U-Net 反向传播。</figcaption>
</figure>

### 3.2 SDS 的推导

最直接的想法是：扩散模型训练时最小化“预测噪声的误差”，那就把渲染图当作训练数据，对三维参数最小化同一个损失：

<span id="eq-1"></span>

$$
\mathcal L_{\text{diff}}(\theta) = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\big\Vert \hat\epsilon_\phi(\alpha_t\,g(\theta, c) + \sigma_t\epsilon;\ y, t) - \epsilon \big\Vert^2\Big]
\tag{1}
$$

用链式法则对 $$\theta$$ 求导（常数 2 并入 $$\omega(t)$$），$$x_t$$ 对 $$x$$ 的导数是 $$\alpha_t$$：

<span id="eq-2"></span>

$$
\nabla_\theta\mathcal L_{\text{diff}} = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\underbrace{\big(\hat\epsilon_\phi(x_t; y, t) - \epsilon\big)}_{\text{噪声残差}}\,\underbrace{\frac{\partial\hat\epsilon_\phi(x_t; y, t)}{\partial x_t}}_{\text{U-Net Jacobian}}\,\alpha_t\,\underbrace{\frac{\partial x}{\partial\theta}}_{\text{渲染器 Jacobian}}\Big]
\tag{2}
$$

中间那一项是扩散模型的输出对输入的 Jacobian（见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)）。DreamFusion 发现它有两个问题 [[1]](#ref-1)：要对整个 U-Net（见[神经网络基础第 12.2 节](/deep-learning/nn-basics/#122-u-net)）反向传播，很贵；而且在噪声很小的时间步上条件数很差（它近似的是缩放过的边缘密度的 Hessian），去掉它反而得到了有效的梯度。把它去掉，再把 $$\alpha_t$$ 并入 $$\omega(t)$$，就得到**分数蒸馏采样**（Score Distillation Sampling，SDS）的梯度：

<span id="eq-3"></span>

$$
\nabla_\theta\mathcal L_{\text{SDS}} = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\big(\hat\epsilon_\phi(x_t; y, t) - \epsilon\big)\,\frac{\partial x}{\partial\theta}\Big],\qquad x_t = \alpha_t\,g(\theta, c) + \sigma_t\epsilon
\tag{3}
$$

实现时，$$\hat\epsilon_\phi - \epsilon$$ 在 `no_grad` 下算出来，当成一个常数“图像空间的梯度”，乘到渲染图上反向传播：`loss = (stopgrad(eps_hat - eps) * x).sum()`。扩散模型只做前向，像一个冻结的评审，直接告诉我们这张图每个像素该往哪里改。DreamFusion 用 $$\omega(t) = \sigma_t^2$$，并且发现均匀的权重效果差不多；时间在 $$t \sim \mathcal U(0.02, 0.98)$$ 里取，避开数值不稳定的两端 [[1]](#ref-1)。

$$\hat\epsilon_\phi$$ 前面减掉的 $$\epsilon$$ 是什么？$$\epsilon$$ 和 $$\theta$$ 无关、均值为 0，所以 $$\mathbb E[\epsilon\,\partial x/\partial\theta] = 0$$，减不减都不改变期望的方向；但 $$\hat\epsilon_\phi$$ 和 $$\epsilon$$ 高度相关（模型就是在预测它），减掉以后方差小得多。DreamFusion 把它解释为一个控制变量（control variate）[[1]](#ref-1)：$$\hat\epsilon_\phi$$ 本身是“含有结构、但方差很大”的信号，减掉注入的噪声，剩下的才是“模型想加进去的结构”。

### 3.3 SDS 在优化什么：一个反向 KL

去掉 U-Net Jacobian 听起来像一个粗暴的近似，其实不是：式 (3) 恰好是一个 KL 散度（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）的**精确**梯度。设 $$q(x_t \mid x) = \mathcal N(\alpha_t x, \sigma_t^2 I)$$ 是把渲染图 $$x$$ 加噪后的分布，$$p_\phi(x_t; y, t)$$ 是扩散模型在时间 $$t$$ 表示的分布。DreamFusion 证明了 [[1]](#ref-1)：

<span id="eq-4"></span>

$$
\nabla_\theta\mathcal L_{\text{SDS}} = \nabla_\theta\,\mathbb E_{t, c}\Big[\omega(t)\,\frac{\sigma_t}{\alpha_t}\,\mathrm{KL}\big(q(x_t \mid x = g(\theta, c))\,\Vert\,p_\phi(x_t; y, t)\big)\Big]
\tag{4}
$$

推导只有三步。把 KL 写成 $$\mathbb E_{x_t \sim q}[\log q(x_t \mid x) - \log p_\phi(x_t)]$$，再用重参数化 $$x_t = \alpha_t x + \sigma_t\epsilon$$（见[数学基础第 5.3 节](/deep-learning/math-foundation/#53-重参数化)）：

1. **第一项和 $$\theta$$ 无关。** $$\log q(\alpha_t x + \sigma_t\epsilon \mid x) = -\Vert\epsilon\Vert^2/2 + \text{常数}$$：一个高斯平移之后熵不变，$$x$$ 在哪里都一样。
2. **第二项只需要 score 本身。** $$\nabla_\theta[-\log p_\phi(x_t)] = -\nabla_{x_t}\log p_\phi(x_t)\cdot\alpha_t\,\partial x/\partial\theta$$。由 Tweedie 公式 $$\nabla_{x_t}\log p_\phi = -\hat\epsilon_\phi/\sigma_t$$，它等于 $$(\alpha_t/\sigma_t)\,\hat\epsilon_\phi\,\partial x/\partial\theta$$。这里只用到 $$\log p$$ 的一阶导数，也就是网络的输出，**不需要网络输出对输入的导数**。
3. **减去 $$\epsilon$$ 不改变期望**（上一小节），乘上 $$\omega(t)\sigma_t/\alpha_t$$ 就是式 (3)。

所以“去掉 U-Net Jacobian”的真正理由是：式 (1) 本来就不是我们想优化的东西。它衡量的是“网络预测这张图上的噪声预测得准不准”，对 $$\theta$$ 最小化它，会去找让网络好预测的图，而不是概率高的图；式 (4) 才是“让渲染图在扩散模型下概率高”。DreamFusion 把这个过程叫**概率密度蒸馏**（probability density distillation）：把扩散模型表示的密度“蒸馏”进一个参数化的图像生成器 $$g(\theta, \cdot)$$。同期的 SJC [[4]](#ref-4) 从另一个方向得到了几乎相同的更新：把 score 看成 $$\nabla_x\log p$$，用链式法则乘上渲染器的 Jacobian，就是三维参数的“score”（score Jacobian chaining）。

式 (4) 还揭示了 SDS 的行为。KL 的期望在 $$q$$ 下取，这是**反向 KL**（见[数学基础第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)）；而且 $$q$$ 是一个以 $$\alpha_t x$$ 为中心、宽度**固定**为 $$\sigma_t$$ 的高斯，能动的只有中心。最小化它等于最大化 $$\mathbb E_{q}[\log p_\phi(x_t)]$$：把渲染图推到“平滑过的 log 密度”的一个局部最大值上。对比 [Langevin 动力学](/deep-learning/math-foundation/#102-langevin-采样只用-score-就能采样)：它的每一步也沿 score 走，但还加了一项随机噪声，所以最后得到的是**样本**；SDS 没有这一项，得到的是**峰值**。下一小节在一维里手算验证这一点（$$\theta$$ 一定收敛到 2），它也是后面几个问题的根源。

### 3.4 手算一遍：一维 SDS

用一个一维的例子，把式 (3) 的一次更新和它的期望手算一遍。设“数据分布”是一个高斯 $$p_0 = \mathcal N(2, 0.5^2)$$，扩散模型是精确的；要优化的“三维参数”就是一个数 $$\theta$$，“渲染器”是恒等映射 $$x = g(\theta) = \theta$$。当前 $$\theta = 0$$。

1. **随机取时间和噪声**：取一个 $$t$$ 使 $$\alpha_t = 0.8,\ \sigma_t = 0.6$$（满足 $$\alpha_t^2 + \sigma_t^2 = 1$$），噪声 $$\epsilon = 0.5$$。
2. **加噪**：$$x_t = \alpha_t\theta + \sigma_t\epsilon = 0 + 0.3 = 0.3$$。
3. **扩散模型的预测**：加噪后的分布是 $$p_t = \mathcal N(\alpha_t \cdot 2,\ \alpha_t^2 \cdot 0.25 + \sigma_t^2) = \mathcal N(1.6, 0.52)$$，score 是 $$-(0.3 - 1.6)/0.52 = 2.5$$，所以模型预测的噪声 $$\hat\epsilon = -\sigma_t \times 2.5 = -1.5$$。
4. **SDS 梯度**：$$\alpha_t(\hat\epsilon - \epsilon) = 0.8 \times (-1.5 - 0.5) = -1.6$$。梯度下降让 $$\theta$$ 增大，学习率 0.1 时一步走到 $$0.16$$，朝着数据的均值 2 走。
5. **对噪声取期望**：$$\hat\epsilon$$ 对 $$x_t$$ 是线性的，$$\mathbb E_\epsilon[\hat\epsilon] = \sigma_t\alpha_t(\theta - 2)/0.52 = -1.846$$，而 $$\mathbb E[\epsilon] = 0$$，所以期望的梯度是 $$0.8 \times (-1.846) = -1.477$$，正比于 $$\theta - 2$$。对任何 $$t$$ 都是这样，所以 SDS 的不动点就是 $$\theta = 2$$。

最后一步是关键：**SDS 把 $$\theta$$ 推到分布的峰值，而不是从分布里抽一个样本**。数据的标准差是 0.5，但不论从哪里出发、跑多少步，SDS 给出的都是同一个点 2。换成多峰的分布，它会落到某一个峰上，这就是第 3.5 节的 mode seeking。

### 3.5 为什么需要很大的 CFG：mode seeking 和过饱和

DreamFusion 用的 CFG 是 $$w = 101$$（论文写法 $$\omega = 100$$），比图像采样常用的 5–10 大了一个数量级；附录的消融显示，CFG 小时结果过于平滑、模糊 [[1]](#ref-1)。为什么？

**小 CFG：被拉向“平均图像”。** 一句提示词对应的图像分布 $$p(x \mid y)$$ 非常宽：“一只狗”可以是任何品种、任何姿势、任何背景。SDS 对每个时间步 $$t$$ 都在找平滑过的密度的峰，$$t$$ 越大，平滑得越厉害：噪声很大时，$$p_t$$ 几乎只剩一个峰，位置在所有图像的平均附近。对所有 $$t$$ 平均之后，大 $$t$$ 的梯度不断把渲染图往“平均图像”拉，而平均图像是模糊的。三维物体还要同时满足所有视角，不同视角、不同噪声给出的“往哪个样本走”的方向互相矛盾，平均起来更模糊。第 8.1 节一维的最小例子里两个点都被往中间拉了一点，就是这个效应；第 9.2 节的二维实验把它量化了。

**大 CFG：被推出数据的范围。** 把 CFG 拆开（$$\hat\epsilon = -\sigma_t\nabla\log p_t$$，贝叶斯公式 $$\log p_t(x \mid y) - \log p_t(x) = \log p_t(y \mid x) + \text{常数}$$）：

<span id="eq-5"></span>

$$
\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u) = -\sigma_t\Big[\nabla_{x_t}\log p_t(x_t \mid y) + (w - 1)\,\nabla_{x_t}\log p_t(y \mid x_t)\Big]
\tag{5}
$$

第二项是一个隐式分类器的梯度：“怎样改这张图，让它更确定地属于 $$y$$”。$$w$$ 大时它主导了更新，等价于在一个尖锐得多的分布 $$p(x \mid y)\,p(y \mid x)^{w-1}$$ 上找峰。好处是这个分布几乎只有一个峰，不同视角、不同噪声的梯度终于一致了，物体变得清晰；代价是这个峰往往在真实图像的范围之外：分类器最确定的图像是颜色最鲜艳、对比度最强、最“卡通”的那种，这就是 SDS 结果普遍**过饱和**、表面过于光滑的原因，多样性也随之丢失（不同随机种子给出几乎相同的物体）[[1]](#ref-1)[[3]](#ref-3)。

所以 SDS 在两端都不好：小 CFG 模糊，大 CFG 过饱和 [[3]](#ref-3)。根本原因是它在找峰而不是采样。第 3.8 节的 VSD 正是从这里入手的。

### 3.6 Janus 问题

SDS 生成的动物和人物经常从背面看还是一张脸，甚至有三四张脸，这叫 **Janus 问题**（多面问题），名字来自古罗马前后各有一张脸的门神 Janus。MVDream 把它和“内容漂移”（不同视角看到的内容逐渐变成不同的东西）一起列为二维先验做三维时的两个典型问题 [[7]](#ref-7)。

<figure class="g3-fig">
<svg viewBox="0 0 780 230" role="img" aria-label="Janus 问题：二维先验对每个视角单独打分，每个视角都被推向正面照，背面也长出一张脸">
  <circle cx="150" cy="118" r="46" fill="#fde7e7" stroke="#d1495b"/>
  <text x="150" y="122" text-anchor="middle" class="sm">物体（俯视）</text>
  <g fill="#eef4ff" stroke="#2f5d8a">
    <path d="M150 20 L140 38 L160 38 Z"/><path d="M150 216 L140 198 L160 198 Z"/>
    <path d="M48 118 L66 108 L66 128 Z"/><path d="M252 118 L234 108 L234 128 Z"/>
  </g>
  <text x="150" y="14" text-anchor="middle" class="sm">正面</text><text x="150" y="228" text-anchor="middle" class="sm">背面</text>
  <text x="20" y="150" class="sm">侧面</text><text x="248" y="150" class="sm">侧面</text>
  <rect x="300" y="38" width="210" height="148" rx="8" fill="#f9fafb" stroke="#d0d5dd"/>
  <text x="405" y="64" text-anchor="middle">二维先验对每个视角单独打分：</text>
  <text x="405" y="88" text-anchor="middle" class="mono">“这张图像一只狗吗？”</text>
  <text x="405" y="116" text-anchor="middle" class="sm">训练数据里正面照最多，</text>
  <text x="405" y="134" text-anchor="middle" class="sm">最“像狗”的图就是有脸的那张；</text>
  <text x="405" y="152" text-anchor="middle" class="sm">先验不知道这些视角属于同一个物体</text>
  <path d="M256 118 L296 118" stroke="#475467"/><path d="M510 118 L556 118" stroke="#475467"/>
  <ellipse cx="660" cy="118" rx="92" ry="52" fill="#fde7e7" stroke="#d1495b"/>
  <circle cx="586" cy="104" r="5" fill="#344054"/><circle cx="586" cy="132" r="5" fill="#344054"/><circle cx="572" cy="118" r="4" fill="#b42318"/>
  <circle cx="734" cy="104" r="5" fill="#344054"/><circle cx="734" cy="132" r="5" fill="#344054"/><circle cx="748" cy="118" r="4" fill="#b42318"/>
  <text x="660" y="122" text-anchor="middle" class="sm">俯视：前后各一张脸</text>
  <text x="660" y="196" text-anchor="middle" class="red">每个视角都被推向“正面照”</text>
</svg>
<figcaption>Janus 问题的成因。SDS 每一步只渲染一个视角，交给一个只见过二维图像的先验打分；先验并不知道“背面”应该长什么样，正面照在训练数据里又占多数，于是背面也被优化成一张脸。</figcaption>
</figure>

成因有三层：

- **先验是二维的、和视角无关。** 每一步 SDS 只看一张渲染图，问的是“这张图像不像 $$y$$”，而不是“这张图像不像 $$y$$ 的背面”。
- **数据有偏。** 网上的动物和人物照片绝大多数是正面或侧前方，“最像一只狗”的图就是有脸的那张。SDS 又是 mode seeking 的（第 3.3 节），每个视角都被推向这个最典型的峰。
- **三维表示可以“作弊”。** NeRF 足够灵活，可以在每个方向上各画一张脸，而不受“一个头只有一张脸”这种三维常识的约束。

DreamFusion 的缓解办法是**视角相关的提示词**：按随机相机的仰角和方位角，在提示词后面加上“overhead view”（仰角大于 60°）或者“front view”“side view”“back view”的加权组合；它的消融显示，不加这一项会得到一只多张脸、几何扁平的狗 [[1]](#ref-1)。这只能部分缓解，因为二维模型对“back view”的理解本身就很弱。真正的解决办法是换一个**懂三维的先验**：以相机位姿为条件、在多视角数据上训练的扩散模型（第 4 节），比如 MVDream 用它的多视角模型做 SDS，就基本消除了多面问题 [[7]](#ref-7)。

### 3.7 Magic3D：先粗后精

DreamFusion 的质量受两点限制：Imagen 的基础模型只有 $$64 \times 64$$，NeRF 的体渲染在高分辨率下又很贵（每个像素要沿射线查询几十到几百次 MLP，见 [NeRF 篇第 10.3 节](/deep-learning/nerf/#103-nerf-的弱点和-3d-gaussian-splatting)）。Magic3D [[2]](#ref-2) 把优化分成两个阶段：

1. **粗阶段**：用低分辨率的扩散先验（eDiff-I 的 $$64 \times 64$$ 基础模型）优化一个基于哈希网格的神经场（见 [Triplane 篇第 4 节](/deep-learning/triplane/#4-多分辨率哈希编码instant-ngp)），配合稀疏的占据结构加速，得到大致的形状和颜色。
2. **精阶段**：把粗结果转成一个带贴图的 mesh（用可微的四面体网格表示 DMTet，从粗阶段的密度场初始化），改用光栅化渲染。光栅化比体渲染便宜得多，于是可以渲染到 $$512 \times 512$$，用高分辨率的 latent 扩散模型（Stable Diffusion）做 SDS。

Magic3D 每个物体约 40 分钟，比 DreamFusion 报告的 1.5 小时快一倍；在 DreamFusion 公开的 397 个提示词上做用户研究，61.7% 的评分者更喜欢 Magic3D 的结果 [[2]](#ref-2)。“先用场表示得到大致形状，再转成 mesh 精修”这个套路后来被反复使用；从场到 mesh 的这一步（DMTet、FlexiCubes 等）见[从场到 mesh 篇第 5.6 节](/deep-learning/3dgen-mesh/#56-可微的表面提取dmtet)。

### 3.8 VSD：把三维参数看成一个分布

ProlificDreamer [[3]](#ref-3) 从“SDS 在找峰而不是采样”这一点出发，换了一个问题：不再求“一个”最好的 $$\theta$$，而是求一个**分布** $$\mu(\theta \mid y)$$，要求从它里面抽一个三维物体、从任意相机渲染、再加噪，得到的图像分布 $$q_t^\mu(x_t \mid c, y)$$ 和扩散模型的分布一致：

<span id="eq-6"></span>

$$
\min_\mu\ \mathbb E_{t, c}\Big[\omega(t)\,\frac{\sigma_t}{\alpha_t}\,\mathrm{KL}\big(q_t^\mu(x_t \mid c, y)\,\Vert\,p_t(x_t \mid y)\big)\Big]
\tag{6}
$$

这叫**变分分数蒸馏**（Variational Score Distillation，VSD）。和式 (4) 比，唯一的区别是 KL 左边从“一个固定宽度的高斯”变成了“所有可能物体的渲染图的分布”。

**怎样优化一个分布。** 用 $$n$$ 个粒子 $$\{\theta^{(i)}\}_{i=1}^n$$ 表示 $$\mu$$（每个粒子就是一个三维物体），沿 Wasserstein 梯度流更新它们，收敛时这些粒子就是目标分布的样本 [[3]](#ref-3)。每个粒子的更新是：

<span id="eq-7"></span>

$$
\nabla_\theta\mathcal L_{\text{VSD}} = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\big(\hat\epsilon_\phi(x_t; y, t) - \hat\epsilon_\psi(x_t; y, t, c)\big)\,\frac{\partial g(\theta, c)}{\partial\theta}\Big]
\tag{7}
$$

和 SDS 的式 (3) 比，只是把注入的噪声 $$\epsilon$$ 换成了 $$\hat\epsilon_\psi$$：另一个噪声预测器，它估计的是**当前这些粒子**渲染出来的图像分布 $$q_t$$ 的噪声（即 $$q_t$$ 的 score）。没有现成的模型能给出它，ProlificDreamer 的做法是在预训练模型上挂一个 LoRA（见 [LoRA 篇](/deep-learning/lora/)），额外以相机 $$c$$ 为条件，用粒子的渲染图在线训练，和粒子交替更新：

<span id="eq-8"></span>

$$
\min_\psi\ \sum_{i=1}^n \mathbb E_{t, \epsilon, c}\Big\Vert \hat\epsilon_\psi\big(\alpha_t\,g(\theta^{(i)}, c) + \sigma_t\epsilon;\ y, t, c\big) - \epsilon \Big\Vert^2
\tag{8}
$$

直观地说，$$\hat\epsilon_\phi - \hat\epsilon_\psi$$ 是“扩散模型认为的图像分布”和“我们现在生成的图像分布”在这一点上的差：前者把渲染图拉向真实图像的高密度区域，后者把它推离当前粒子扎堆的地方。后一项起到了 Langevin 动力学里随机噪声的作用，让粒子散开、覆盖整个分布，而不是全挤到峰顶。

**SDS 是 VSD 的单点特例。** 如果 $$\mu$$ 是一个 Dirac 分布 $$\delta(\theta - \theta^{(1)})$$（只有一个粒子），那么 $$q_t(x_t \mid c) = \mathcal N(\alpha_t\,g(\theta^{(1)}, c), \sigma_t^2 I)$$，它的噪声预测恰好就是 $$\hat\epsilon_\psi = (x_t - \alpha_t\,g(\theta^{(1)}, c))/\sigma_t = \epsilon$$，式 (7) 退化成式 (3) [[3]](#ref-3)。换句话说，SDS 用“注入的噪声”这个最粗糙的估计代替了当前分布的 score：它假设当前分布只有一个点、没有任何宽度，所以没有任何东西阻止它塌缩到峰上。第 8.4 节的代码检查在二维玩具上逐位验证了这一点。

**实际效果。** 因为 VSD 是在采样而不是找峰，它可以用正常的 CFG（$$w = 7.5$$），不需要 100 这样的值，过饱和和过平滑都明显改善；即使只用一个粒子（$$n = 1$$），LoRA 估计的 score 也比“注入的噪声”泛化得好，结果比 SDS 好 [[3]](#ref-3)。论文附录在 100 个提示词上比较了渲染图和扩散模型直接采样的图之间的 FID：SDS（CFG 100）是 118.92，VSD（一个粒子，CFG 7.5）是 107.02；用户研究里约 94% 的比较更喜欢 ProlificDreamer 的结果 [[3]](#ref-3)。ProlificDreamer 还整理了一套设计选择：渲染分辨率提高到 512，时间先在 $$\mathcal U(0.02, 0.98)$$ 里取，5000 步后退火到 $$\mathcal U(0.02, 0.5)$$，以及 NeRF、几何、贴图三阶段的优化。代价是更慢：单张 A100 上每个粒子要几个小时 [[3]](#ref-3)。

**和 DMD 的关系。** “用真实分布的 score 减去当前分布的 score 作为样本的梯度”这个结构，后来被用在把多步扩散模型蒸馏成一步生成器上：DMD 训练一个生成器，用一个在线训练的“fake score”网络代替 VSD 的 LoRA，两者的梯度形式相同（见[实时视频扩散篇第 4.2 节](/deep-learning/fast-video-diffusion/#42-公式)和[第 5.2 节](/deep-learning/fast-video-diffusion/#52-同一家族的方法)）。VSD 优化的是 $$n$$ 个三维物体，DMD 优化的是一个生成器的参数。

### 3.9 优化法的代价

蒸馏优化法证明了“不用三维数据也能做 text-to-3D”，但有几个绕不开的问题：

- **慢**：每个物体都要从头优化几十分钟到几个小时，不能像图像生成那样几秒出图；
- **几何差**：先验只在二维图像上监督，几何只是“让所有渲染图看起来对”的副产品，表面常有噪声、凹凸不平，Janus 和内容漂移很难根除；
- **不稳定**：结果对随机种子、提示词、超参数都很敏感，同一句话跑几次质量差别很大。

它留下的遗产也很多：SDS 作为一个“用二维模型给任意可微表示提供梯度”的损失，被用在 3D 高斯（DreamGaussian，见 [3DGS 篇第 9.6 节](/deep-learning/3dgs/#96-生成)）、贴图精修和各种编辑任务里；“先粗后精”“场转 mesh”成了标准套路；VSD 的分布匹配思想在 DMD 里继续发展。而解决 Janus 问题的需求，直接催生了下一条路线：让二维扩散模型懂相机、懂多视角。

## 4. 路线二：多视角扩散

路线一的二维先验不知道相机在哪里。路线二的想法很直接：用三维数据渲染出大量“同一个物体、不同视角”的图像，微调一个二维扩散模型，让它学会视角之间的关系。三维数据只用来渲染训练图像，模型本身仍然是一个二维的图像扩散模型，能继承在几十亿张图上学到的外观先验。

### 4.1 Zero123：以相机位姿为条件的新视角生成

Zero-1-to-3（常写作 Zero123）[[5]](#ref-5) 解决的是单张图的新视角合成（见[NeRF 篇](/deep-learning/nerf/)）：给一张物体的图像 $$x$$ 和一个相对的相机变换 $$(R, T)$$，生成从新位置看到的图像 $$x_{R,T}$$。

- **数据**：Objaverse 的 80 多万个物体，每个随机取 12 个看向物体中心的相机渲染，训练时从同一个物体里取两张，组成（输入图、目标图、相对位姿）三元组 [[5]](#ref-5)。
- **相机怎样输入**：以物体中心为原点，用球坐标（极角、方位角、半径）描述相机，相对位姿写成一个 4 维向量（极角差、方位角差的 sin 和 cos、半径差），和输入图的 CLIP（见[ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）图像 embedding（768 维）拼接，经过一个 $$772 \to 768$$ 的线性层，作为交叉注意力的条件 [[5]](#ref-5)。
- **输入图怎样输入**：除了 CLIP embedding 提供的语义，输入图的 latent 还和正在去噪的 latent 在通道上拼接，提供像素级的细节（和 [LDM 篇第 8.2 节](/deep-learning/latent-diffusion/#82-拼接空间对齐的条件) 的拼接条件相同）。
- **初始化**：从一个以图像为条件的 Stable Diffusion（Image Variations）微调，训练时分辨率降到 $$256 \times 256$$。

有了它，单图转三维可以用 SDS 来做：把 DreamFusion 里的文生图模型换成 Zero123，“这张渲染图像不像 $$y$$”就变成了“这张渲染图像不像从这个相机看输入物体的样子”。Zero123 原文就是这样做的（基于 SJC [[4]](#ref-4)）。因为先验知道相机，Janus 问题大大缓解。

但 Zero123 每次只生成**一个**新视角，不同视角是独立采样的。扩散模型是随机的，看不到的部分（比如背面）每次都可能“猜”成不同的样子，所以独立生成的几张新视角图之间并不一致。直接拿它们做三维重建会互相矛盾，只能通过 SDS 慢慢“平均”。

### 4.2 一次生成多个视角：Zero123++ 和 MVDream

要让几个视角彼此一致，最直接的办法是**一次生成全部视角**，让它们在去噪过程中互相看到。两个代表工作用了两种不同的做法。

**Zero123++：把六个视角拼成一张图** [[6]](#ref-6)。把一个物体周围六个视角的图像排成 $$3 \times 2$$ 的网格，当成一张大图来生成。在一张图里，U-Net 的自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）天然覆盖所有位置，于是六个视角在每一层都能互相参考，模型直接学的是六张图的**联合分布**。其他几个关键设计：

- **固定的相机**：六个视角用固定的绝对仰角和相对方位角（论文的版本是仰角向下 30° 和向上 20° 交替、方位角从 30° 开始每次加 60°；InstantMesh 用的 v1.2 改成了 20° 和 −10° [[12]](#ref-12)）。这样不需要知道输入图的仰角，也避免了绝对位姿下“物体朝向”的歧义。
- **噪声调度**（见[DDPM 篇第 4 节](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)）：作者发现 Stable Diffusion 默认的 scaled-linear 调度在高噪声区的步数太少，而全局结构正是在那里决定的；换成 linear 调度、以 SD2 的 v-prediction（见[DDPM 篇第 11.1 节](/deep-learning/ddpm-from-scratch/#111-三种预测目标)）模型为底座，多视角的全局一致性明显变好 [[6]](#ref-6)。
- **输入图的条件**：用缩放过的 reference attention 提供局部细节（把输入图也过一遍 U-Net，把它的自注意力 K、V 拼到生成图的自注意力里），再把 CLIP 图像 embedding 乘上可学习的权重加到文本 token 上提供全局语义。

**MVDream：把二维自注意力“膨胀”成三维** [[7]](#ref-7)。MVDream 做的是文本到多视角：同时生成同一仰角、方位角相隔 90° 的 4 个视角（256 分辨率，从 Stable Diffusion 2.1 微调）。

- **跨视角注意力**：U-Net 里原有的二维自注意力，改成在所有视角的所有 token 上一起做（把 $$V$$ 个视角的 token 拼成一个序列），权重直接沿用原来的二维层。作者比较过视频模型常用的一维时间注意力和新加一个三维注意力层，都不如直接“膨胀”原有的层。
- **相机 embedding**：每个视角的相机参数经过一个两层 MLP，加到时间步 embedding 上。
- **联合训练**：以 30% 的概率关掉跨视角注意力和相机 embedding，在 LAION 的子集上当普通文生图模型训练，保持它的泛化能力 [[7]](#ref-7)。

MVDream 本身只出 4 张图，它的主要用途是当作**多视角 SDS** 的先验：每一步渲染 4 个视角、一起交给它评判，先验看得到四个视角的关系，Janus 问题基本消失 [[7]](#ref-7)。

拼图和跨视角注意力本质上是同一件事：让不同视角的 token 在注意力里相遇。区别在于拼图连带着把视角的相对位置也“画”在了图里（网格的哪一格是哪个视角是固定的），跨视角注意力则需要显式的相机 embedding 告诉模型每个 token 属于哪个视角。

### 4.3 SyncDreamer：在三维特征体里同步

注意力只是让视角之间“互相参考”，并没有任何东西强制它们在几何上对齐。SyncDreamer [[8]](#ref-8) 把一个显式的三维结构放进了去噪过程：

- 生成仰角 30°、方位角均匀分布的 16 个视角，U-Net 从 Zero123 初始化；
- **每一步去噪时**，用全部 16 个带噪的视角构造一个空间特征体（把各视角的特征反投影到三维网格里）；
- 生成某一个视角时，在它的视锥里从这个特征体插值出一个对齐的视锥特征体，U-Net 的中间特征图通过新加的**深度方向注意力**沿深度维度从里面取信息 [[8]](#ref-8)。

这样所有视角在每一步都通过同一个三维体积交换信息，作者称之为“同步”的多视角扩散。生成的 16 张图足够一致，可以直接用普通的 NeRF 或 NeuS 重建出 mesh，不需要 SDS [[8]](#ref-8)。代价是三维特征体的分辨率有限，计算也更重。

### 4.4 Wonder3D：同时生成法线

颜色图对几何的约束其实很弱：一块平坦的区域，颜色几乎提供不了它朝向哪里的信息。Wonder3D [[9]](#ref-9) 让扩散模型同时生成六个视角（正面、背面、左、右、右前、左前）的**彩色图和法线图**：

- **域切换器**（domain switcher）：同一个模型通过一个条件开关，生成法线图或者彩色图；
- **跨域注意力**：同一视角的法线图和彩色图之间加注意力，让两者对齐；视角之间则用多视角注意力；
- **几何感知的法线融合**：用生成的六张法线图（加上彩色图和 mask）优化出一个隐式曲面，再提取 mesh，并对不准确的法线做鲁棒处理 [[9]](#ref-9)。

训练分辨率 256，在 8 张 A800 上训练约 3 天 [[9]](#ref-9)。法线图直接约束了表面朝向，几何细节比只用颜色图重建好得多。这个“多生成一种几何信号”的思路后来也被很多工作沿用（CRM 生成坐标图，第 5.4 节；贴图阶段生成法线和 PBR 通道，见 [PBR 篇](/deep-learning/3dgen-pbr/)）。

### 4.5 跨视角一致性从哪里来

| 方法 | 视角 | 相机 | 一致性的机制 | 输出 |
|---|---|---|---|---|
| Zero123 [[5]](#ref-5) | 每次 1 个 | 任意相对位姿，作为条件 | 无（各视角独立采样） | 新视角图；配合 SDS 得到三维 |
| Zero123++ [[6]](#ref-6) | 6 个 | 固定的仰角和方位角 | 拼成一张图，自注意力覆盖所有视角 | 6 张图 |
| MVDream [[7]](#ref-7) | 4 个 | 同一仰角、正交方位角 | 跨视角的 3D 自注意力，相机 embedding | 4 张图；多视角 SDS |
| SyncDreamer [[8]](#ref-8) | 16 个 | 仰角 30°，方位角均匀 | 每步构造三维特征体，深度方向注意力 | 16 张图；NeuS 重建 |
| Wonder3D [[9]](#ref-9) | 6 个 | 固定的正交视角 | 多视角注意力 + 颜色和法线的跨域注意力 | 6 张彩色图和法线图；法线融合 |

无论哪种机制，一致性都是**学出来的、软的**：网络在训练数据上学会了“同一个物体的不同视角大致长这样”，但没有任何硬约束保证生成的几张图来自同一个三维物体。SyncDreamer 的三维特征体最接近硬约束，但它的分辨率很低，也只是作为注意力的输入。实际中常见的不一致有三种：

- **看不见的部分各猜各的**：输入图只覆盖物体的一面，背面和被遮挡的部分是模型“想象”的，不同视角想象的细节不一样；
- **细节对不齐**：小的纹理、文字、细长的结构，在相邻视角里位置和形状略有偏差；
- **相机不完全对**：模型被要求画出固定位姿的视角，但输入图本身的仰角、焦距和训练时的假设不同，生成的图和名义上的相机之间有偏差。

而且这些模型的分辨率普遍只有 256–320，细节有限。这些问题会原封不动地传给下一步的重建（第 5.5 节）。

## 5. 路线三：前馈重建

多视角扩散给出了几张一致性还不错的图像，还需要把它们变成三维。可以像 SyncDreamer 那样逐个物体优化一个 NeRF / NeuS，但那要几分钟到几十分钟。前馈重建的思路是训练一个大网络，**一次前向**直接从图像回归出三维表示，几秒钟完成。

### 5.1 LRM 回顾

LRM [[10]](#ref-10) 已经在 [Triplane 篇第 6.6 节](/deep-learning/triplane/#66-前馈重建和生成里的-triplane)详细介绍过：DINO ViT（见[ViT 和 CLIP 篇第 3 节](/deep-learning/vit-clip/#3-vit)）把输入图编码成 token，一个 16 层的 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）以可学习的 Triplane token 为查询、通过交叉注意力从图像 token 里取信息，输出一个 Triplane NeRF，用渲染图和真实图之间的 MSE 加 LPIPS 损失训练；约 5 亿参数，在约 100 万个物体上训练，推理约 5 秒。这里只补充本文需要的两点：

- **它是回归模型。** 单张图的背面有很多种合理的可能，回归模型在训练里学到的是这些可能的“平均”（MSE 的最优解是条件期望），所以 LRM 从单张图重建的背面往往是模糊的。这正是生成模型（扩散）能补上的部分。
- **它是两阶段管线的第二阶段。** Instant3D [[11]](#ref-11) 把 LRM 改成稀疏视角输入：先让一个微调过的文生图模型一次生成 $$2 \times 2$$ 网格里的 4 个视角，再用重建网络从这 4 张图输出 Triplane，相机信息改为注入图像编码器，全过程约 20 秒（见 [Triplane 篇第 6.6 节](/deep-learning/triplane/#66-前馈重建和生成里的-triplane)）。从单图的“回归一切”变成多视角的“重建看得见的东西”，重建网络要猜的东西少了很多。

下面三个工作都是这个“多视角扩散 + 前馈重建”的两阶段管线，区别在于用什么多视角模型、什么网络结构、输出什么三维表示。

### 5.2 InstantMesh：Zero123++ 加 FlexiCubes

InstantMesh [[12]](#ref-12) 是这条管线里使用最广的开源实现之一，第 9 节的 GPU 实验用的就是它。

- **第一阶段**：Zero123++ 生成六个视角。作者把它微调成生成**白色背景**的图：原始模型生成的灰色背景在各视角间不一致，会在重建里变成漂浮物，而另用分割模型去背景又不能保证各视角一致 [[12]](#ref-12)。六张图各 $$320 \times 320$$。
- **第二阶段**：一个基于 LRM 的稀疏视角重建模型。ViT 图像编码器里加了 AdaLN（见[DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）的相机调制，让每个视角的 token 知道自己的位姿（沿用 Instant3D）；Transformer 输出 Triplane。
- **输出 mesh 而不是 NeRF**：从 Triplane 解码出 SDF，用 **FlexiCubes** [[15]](#ref-15) 提取 mesh。FlexiCubes 是一种可微的等值面提取方法，提取出的 mesh 可以直接光栅化渲染、对顶点位置求梯度（细节见[从场到 mesh 篇第 5.7 节](/deep-learning/3dgen-mesh/#57-flexicubes)）。光栅化比体渲染省显存，所以训练时可以用全分辨率的图像，再加上深度图和法线图的监督 [[12]](#ref-12)。
- **两阶段训练**：先在 NeRF 表示上训练（从开源的 OpenLRM 初始化），再切换到 mesh 表示加几何监督。训练数据是 Objaverse 筛选后的子集，每个物体渲染 32 个视角的图像、深度和法线 [[12]](#ref-12)。
- **对不一致的容忍**：考虑到 Zero123++ 生成的图未必和预设的相机完全吻合，训练时给相机参数加了随机噪声。

整个图生 3D 约 10 秒 [[12]](#ref-12)。它也支持只用 4 个视角重建，在某些情况下能缓解多视角不一致（少用一两个最不一致的视角）。

### 5.3 LGM：多视角到 3D 高斯

LGM [[13]](#ref-13) 把输出换成 3D 高斯（见 [3DGS 篇](/deep-learning/3dgs/)），网络换成卷积 U-Net：

- **输入**：4 个正交视角，文本输入时用 MVDream 生成，图像输入时用 ImageDream 生成。每个视角的每个像素除了 RGB，还拼上 Plücker 射线坐标（射线方向 $$d$$ 和 $$o \times d$$，共 6 维），组成 9 通道的输入，把相机信息稠密地编码到每个像素 [[13]](#ref-13)。
- **网络**：一个非对称的 U-Net，各视角之间用注意力交换信息；输出特征图的每个像素对应一个 3D 高斯的全部参数（位置、缩放、旋转、不透明度、颜色），4 个视角的高斯合在一起就是整个物体，最多 65,536 个高斯。
- **训练**：用 3DGS 的可微光栅化器渲染、和真实图像比较；训练分辨率 512，在 32 张 A100 上训练约 4 天 [[13]](#ref-13)。

LGM 明确针对“训练时输入是真实渲染、推理时输入是扩散模型生成的图”这个差别设计了两种数据增强：**网格扭曲**（对除第一个视角外的输入做随机的网格形变，模拟多视角不一致）和**相机抖动**（随机绕物体中心旋转相机，模拟位姿不准）[[13]](#ref-13)。这说明两阶段管线的作者很清楚不一致是主要的误差来源，只能让重建网络学会“容忍”它。全流程约 5 秒，推理显存约 10 GB；高斯转 mesh 另有一个后处理算法。

### 5.4 CRM：正交视图和卷积 U-Net

CRM [[14]](#ref-14) 的出发点是一个观察：Triplane 的三个平面本来就和物体的正交视图在空间上对齐（XY 平面对应从正面看，等等）。既然如此，就不需要 Transformer 去学“图像 token 和 Triplane token 的对应关系”，直接用卷积网络做像素到像素的映射：

- **输入**：六个正交视图（前后左右上下）的彩色图，加上对应的 **CCM**（canonical coordinate map，每个像素存它在物体坐标系里的三维坐标，见[多视角贴图篇第 3.6 节](/deep-learning/3dgen-texture-mv/#36-几何条件图)）。单图输入时，先用一个从 ImageDream 扩展到 6 个视角的多视角扩散模型生成六个视图，再用另一个扩散模型以它们为条件生成 CCM [[14]](#ref-14)。
- **网络**：一个卷积 U-Net，把这些图像映射成一张“摊开”的 Triplane（三个平面拼在一起）。卷积在像素对齐的映射上效率高、容量大，重建网络约 3 亿参数。
- **输出**：和 InstantMesh 一样用 FlexiCubes 得到带贴图的 mesh，端到端训练。全流程约 10 秒 [[14]](#ref-14)。

CRM 的 CCM 和 Wonder3D 的法线图是同一类想法：在二维图像里多生成一种几何信号，让重建网络有更直接的几何依据。

### 5.5 两阶段管线的误差从哪里来

<figure class="g3-fig">
<svg viewBox="0 0 820 270" role="img" aria-label="两阶段管线：输入图、多视角扩散、六个视角、前馈重建、mesh，以及每一步引入的误差">
  <defs><marker id="g3c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="10" y="50" width="90" height="70" rx="6" fill="#f2f4f7" stroke="#344054"/><text x="55" y="90" text-anchor="middle">输入图</text>
  <rect x="130" y="50" width="150" height="70" rx="6" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="205" y="80" text-anchor="middle">多视角扩散</text><text x="205" y="98" text-anchor="middle" class="sm">Zero123++ 等</text>
  <g stroke="#2f5d8a" fill="#ffffff">
    <rect x="310" y="44" width="36" height="36"/><rect x="350" y="44" width="36" height="36"/><rect x="390" y="44" width="36" height="36"/>
    <rect x="310" y="86" width="36" height="36"/><rect x="390" y="86" width="36" height="36"/>
  </g>
  <rect x="350" y="86" width="36" height="36" fill="#fde7e7" stroke="#b42318" stroke-width="2"/>
  <text x="368" y="140" text-anchor="middle" class="sm">6 个视角</text>
  <rect x="456" y="50" width="150" height="70" rx="6" fill="#ecfdf3" stroke="#15803d"/>
  <text x="531" y="80" text-anchor="middle">前馈重建</text><text x="531" y="98" text-anchor="middle" class="sm">LRM 类 / U-Net</text>
  <rect x="636" y="50" width="170" height="70" rx="6" fill="#f4f3ff" stroke="#6941c6"/>
  <text x="721" y="80" text-anchor="middle">mesh / 3D 高斯</text><text x="721" y="98" text-anchor="middle" class="sm">FlexiCubes / splatting</text>
  <path d="M100 85 L126 85" stroke="#475467" marker-end="url(#g3c)"/><path d="M280 85 L306 85" stroke="#475467" marker-end="url(#g3c)"/>
  <path d="M428 85 L452 85" stroke="#475467" marker-end="url(#g3c)"/><path d="M606 85 L632 85" stroke="#475467" marker-end="url(#g3c)"/>
  <text x="55" y="172" text-anchor="middle" class="red">① 相机假设</text>
  <text x="55" y="188" text-anchor="middle" class="sm">仰角、焦距</text><text x="55" y="203" text-anchor="middle" class="sm">和训练假设不符</text>
  <text x="205" y="172" text-anchor="middle" class="red">② 视角之间不一致</text>
  <text x="205" y="188" text-anchor="middle" class="sm">背面、遮挡处各猜各的</text><text x="205" y="203" text-anchor="middle" class="sm">细节对不齐</text>
  <text x="368" y="172" text-anchor="middle" class="red">③ 分辨率</text>
  <text x="368" y="188" text-anchor="middle" class="sm">每个视角 256–320²</text><text x="368" y="203" text-anchor="middle" class="sm">细长结构丢失</text>
  <text x="531" y="172" text-anchor="middle" class="red">④ 回归把矛盾平均掉</text>
  <text x="531" y="188" text-anchor="middle" class="sm">模糊、双层表面、漂浮物</text><text x="531" y="203" text-anchor="middle" class="sm">Triplane 64²、网格 128³</text>
  <text x="721" y="172" text-anchor="middle" class="red">⑤ 光照烘焙进颜色</text>
  <text x="721" y="188" text-anchor="middle" class="sm">贴图里带着阴影和高光</text><text x="721" y="203" text-anchor="middle" class="sm">不能重新打光</text>
  <text x="410" y="250" text-anchor="middle" class="sm">红框：和其他视角矛盾的一张（例如背面猜成了不同的样子），重建时它和其他视角的证据互相冲突</text>
</svg>
<figcaption>两阶段管线（多视角扩散 + 前馈重建）的误差来源。①–③ 来自第一阶段，④ 来自重建网络，⑤ 是外观的问题。重建网络只能把多视角图里已有的信息合起来，第一阶段的不一致它最多“容忍”，无法消除。</figcaption>
</figure>

把上面几节合起来，两阶段管线的误差大致来自五处：

1. **相机假设**：多视角模型假设输入图来自某个仰角和视场角，重建网络假设生成的视角严格位于预设的相机上。真实照片往往不满足，物体会被拉伸或者倾斜。
2. **视角之间不一致**（最主要的一项）：第 4.5 节说的三种不一致，在重建网络看来就是互相矛盾的证据。
3. **分辨率**：每个视角只有 256–320 像素，细长的结构（天线、手指、头发）和小纹理在这一步就已经丢了。
4. **重建是回归**：重建网络被训练成“给出最能解释所有输入视角的三维”，矛盾的证据会被平均成模糊的表面、双层的表面（两个视角各自认为表面在不同深度）或者漂浮的碎片；InstantMesh 的 Triplane 只有 $$64 \times 64$$、FlexiCubes 的网格 $$128^3$$，进一步限制了细节 [[12]](#ref-12)。LGM 和 InstantMesh 的数据增强让网络对不一致更鲁棒，但它们只能在矛盾的证据之间做取舍，不能凭空变出一致的几何。
5. **外观**：多视角模型生成的是带光照的彩色图，阴影和高光被直接烘焙进贴图，换一个环境光就不对了。

这里最根本的是第 2 和第 4 项的组合：**几何的质量上限由多视角图像的一致性决定**，而一致性只是二维模型在训练数据上学到的软约束。第 9.4 节的 GPU 实验就是为了把这一点量化：同一张输入图换不同的随机种子，各视角的差异有多大、主要集中在哪些视角；把其中一个视角换成另一个种子生成的版本，重建出的几何会变多少。

## 6. 为什么转向原生 3D latent

### 6.1 两阶段管线的天花板

路线 ① 到 ③ 有一个共同点：几何从来没有被直接监督过。蒸馏优化只看渲染图，多视角扩散只生成图像，前馈重建虽然用三维数据渲染训练图，学的也是“从图像到三维”的映射，最终的几何质量受限于中间那几张二维图像。第 5.5 节的误差里，最主要的“多视角不一致”是这种设计固有的：只要中间表示是几张独立的二维图，就没有东西保证它们来自同一个三维物体。

2024 年前后有两件事改变了局面。一是数据：Objaverse-XL 有上千万个物体，各家清洗出几十万到两百万个可用的资产，足够在三维数据上直接训练大模型。二是方法：latent 扩散（见 [LDM 篇](/deep-learning/latent-diffusion/)）、DiT（见 [DiT 篇](/deep-learning/dit/)）和 flow matching（见 [Flow Matching 篇](/deep-learning/flow-matching/)）在图像和视频上已经验证了“先压到 latent、再在 latent 上训练 Transformer”这条路可以随数据和参数一起扩展。把它搬到三维，就是**原生 3D latent 生成**：

1. 用一个三维 VAE 把形状（以及外观）压成一个 latent，解码器能从 latent 还原出 SDF、occupancy 或者稀疏体素，再取出 mesh；
2. 在 latent 上训练一个以图像或文本为条件的 DiT，用扩散或 rectified flow 的目标；
3. 推理时从噪声生成 latent，解码出三维，必要时再贴图。

几何直接在三维空间里生成，一致性由表示本身保证，不再依赖几张二维图之间是否吻合。到 2025–2026 年，开源和商用的主力模型基本都是这一类。

### 6.2 Vecset 和稀疏体素

原生 3D latent 按 latent 的形状分成两支，分别是本系列第 3、4 篇的内容。

**Vecset：一组不带坐标的向量。** 3DShape2VecSet [[18]](#ref-18) 从输入点云里用最远点采样取出 $$M$$ 个点作为查询，通过交叉注意力把整个形状编码成 $$M$$ 个 latent 向量（论文推荐 $$M = 512$$、每个向量 32 维）；解码时，空间中任意一点作为查询对这组 latent 做交叉注意力，输出这一点的 occupancy，再用 Marching Cubes（见[从场到 mesh 篇第 5.2 节](/deep-learning/3dgen-mesh/#52-marching-cubes)）取出 mesh。latent 只是一个集合，向量本身不带空间坐标，所以这种表示紧凑、结构简单，生成模型就是一个不加位置编码（见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）的 Transformer。之后 [CLAY](https://arxiv.org/abs/2406.13897) 把 vecset 加 DiT 扩到 15 亿参数、在 52.7 万个物体上训练，[Hunyuan3D 2.0](https://arxiv.org/abs/2501.12202)、[TripoSG](https://arxiv.org/abs/2502.06608) 等开源模型沿用了这条路，token 数增加到几千个。它的局限是细节受 token 数限制，而且 latent 没有位置，难以做局部编辑。

**稀疏体素：latent 挂在表面经过的体素上。** TRELLIS [[19]](#ref-19) 在 $$64^3$$ 的网格里只保留表面经过的体素（平均约 2 万个），每个体素挂一个 8 维的局部 latent，同一个 latent 可以解码成 3D 高斯、辐射场（见[NeRF 篇第 3.1 节](/deep-learning/nerf/#31-输入和输出)）或 mesh；生成分两步，先用一个 rectified flow 模型生成“哪些体素是活跃的”，再生成这些体素上的 latent。TRELLIS.2 [[20]](#ref-20) 换成了不依赖等值面场的 O-Voxel（见[从场到 mesh 篇第 7.5 节](/deep-learning/3dgen-mesh/#75-o-voxelflexible-dual-grid)）表示，能处理开放曲面和非流形结构，几何和 PBR 材质都在稀疏体素里生成，$$1024^3$$ 的资产压缩成约 9600 个 token，三个阶段共约 40 亿参数，在 H100 上生成 $$512^3$$、$$1024^3$$、$$1536^3$$ 分别约 3 秒、17 秒、60 秒；它被 CVPR 2026 接收，并获得最佳学生论文。latent 带空间位置，分辨率高、可以局部编辑，代价是要多阶段生成。

### 6.3 纹理、自回归 mesh 和可用资产

几何之外还有三个主题，分别对应本系列后面的几篇：

- **纹理和 PBR**（[多视角贴图篇](/deep-learning/3dgen-texture-mv/)、[PBR 篇](/deep-learning/3dgen-pbr/)）：一种做法是**分开**，先生成白模，再用以几何为条件的多视角扩散模型生成各视角的贴图、烘焙到 UV 上（CLAY、Hunyuan3D 2.x、Step1X-3D）。它能复用二维先验，也能给现有 mesh 贴图，但要处理去光照、补洞和接缝，第 5.5 节的多视角不一致在这里会表现为接缝和重影。另一种做法是**联合**：TRELLIS 的 latent 同时编码几何和外观；TRELLIS.2 的几何 latent 和材质 latent 分阶段生成，但都在同一个稀疏体素空间里、彼此对齐，直接得到 PBR 材质，不需要任何视角相关的后处理。
- **自回归 mesh**（[第 6 篇](/deep-learning/3dgen-assets/)）：Marching Cubes 取出的 mesh 动辄几十万个大小均匀的三角形，布线和物体结构无关，不方便 UV 展开、绑定和编辑。[MeshGPT](https://arxiv.org/abs/2311.15475) 等工作把 mesh 的面写成 token 序列，用 GPT 式的模型逐个生成，得到面数少、布线规整的 mesh；现在主要以稠密 mesh 采样出的点云为条件，当作“重拓扑器”使用。
- **可用资产**（[第 6 篇](/deep-learning/3dgen-assets/)）：部件拆分、UV 展开、自动绑定骨骼和蒙皮（见[三维动画篇](/deep-learning/3d-animation/)），这是从“生成”到“能做动画”之间仍然有明显缺口的部分。

### 6.4 五条路线的对比

| 路线 | 典型速度（每个物体） | 几何质量 | 纹理 | 需要 3D 数据吗 | 开源代表 |
|---|---|---|---|---|---|
| ① 蒸馏优化 | 几十分钟到几小时（DreamFusion 约 1.5 小时，Magic3D 约 40 分钟，ProlificDreamer 每个粒子几小时） | 差：噪声多，Janus、内容漂移 | 来自二维先验；SDS 过饱和，VSD 改善 | 不需要 | threestudio [[21]](#ref-21) |
| ② 多视角扩散（+ 逐物体优化重建） | 生成几秒到几十秒，再加几分钟的重建 | 受多视角一致性限制 | 好，直接来自二维先验 | 需要（微调用的渲染图） | Zero123++、MVDream、SyncDreamer、Wonder3D |
| ③ 前馈重建（两阶段） | 约 5–10 秒（LGM 约 5 秒，InstantMesh、CRM 约 10 秒） | 中：背面和细节弱，有时双层面、漂浮物 | 好，但带着烘焙的光照 | 需要 | InstantMesh、LGM、CRM |
| ④ 原生 3D latent | 几秒到一分钟（TRELLIS.2 在 H100 上 3–60 秒） | 好：直接在三维里生成，分辨率可达 $$1024^3$$ 以上 | 分开（多视角贴图）或原生 3D 的 PBR | 需要大量（清洗后几十万到两百万个资产） | TRELLIS / TRELLIS.2、Hunyuan3D 2.1、TripoSG、Step1X-3D |
| ⑤ 自回归 mesh | 随面数增长，逐个 token 生成 | 布线规整，但面数受序列长度限制、偶尔整个失败 | 通常不包含 | 需要（艺术家建模的 mesh） | MeshAnything / V2 |

表里的速度都来自各自论文或官方说明，硬件不同，只能看量级。“几何质量”是定性的概括，不同论文的评测协议差别很大（第 7.2 节）。

## 7. 数据与评测

### 7.1 数据：Objaverse 和清洗

| 数据集 | 规模 | 说明 |
|---|---|---|
| ShapeNet | 约 5.1 万 | 早期的标准数据集，按类别整理，贴图质量一般 |
| Objaverse [[16]](#ref-16) | 约 81.8 万 | 来自 Sketchfab 的用户上传，CVPR 2023；Zero123、LRM、InstantMesh 的主要训练数据 |
| Objaverse-XL [[17]](#ref-17) | 约 1020 万 | 加入了 GitHub、Thingiverse 等来源，NeurIPS 2023 数据集赛道 |
| ABO、3D-FUTURE、HSSD 等 | 每个几千到约两万 | 商品、家具、室内场景的资产，数量少但质量更高 |

Objaverse 系列的数量大，但很杂：有大量扫描件、整个场景、点云、没有贴图的白模、极低面数的模型和重复的物体。所以每个大模型的论文都会花篇幅讲数据清洗，常见的手段有：

- **按渲染图打分**：美学评分、用 VLM 对渲染图分类，去掉场景、碎片和低质量的资产；
- **检查贴图和几何**：用颜色直方图找出没有贴图或贴图异常的物体，检测单层面、非流形结构；
- **watertight 化**：很多方法要求封闭的表面才能定义 SDF，需要先把 mesh 转成 watertight 的（见[从场到 mesh 篇第 4.3 节](/deep-learning/3dgen-mesh/#43-封闭化udf-减偏移)）。

清洗后的规模通常是几十万到两百万。一些团队公开了清洗结果，例如 TRELLIS 的约 50 万个资产（TRELLIS-500K），Step1X-3D 公开了约 80 万个资产的 uid 列表。训练时每个物体要渲染很多视角：Zero123 每个物体 12 个，InstantMesh 32 个，TRELLIS 为了提取特征渲染 150 个。评测时常用不在训练集里的真实扫描数据，例如 Google Scanned Objects（GSO，Wonder3D、SyncDreamer 等用它）和 Toys4K（TRELLIS 系列用它）。

### 7.2 指标和它们的局限

**有真实三维物体时**（重建类评测，例如在 GSO 上从一张图重建）：

- **Chamfer 距离**：在生成的表面和真实表面上各采样一组点，算每个点到另一组点的最近距离，再平均。越小越好。
- **F-score**：给定一个距离阈值，“生成的点有多少落在真实表面附近”（精确率）和“真实的点有多少被覆盖”（召回率）的调和平均，和[评测指标篇第 7 节](/deep-learning/metrics/#7-精确率与召回率)的精确率、召回率是同一个思路，只是用在点集上。
- **Volume IoU**：两个形状体积的交并比，要求形状封闭。
- **新视角的 PSNR、SSIM、LPIPS**：在没见过的视角上渲染，和真实渲染图比较。

**没有真实三维物体时**（文生 3D、开放域的图生 3D）：

- **CLIP score**：渲染图和提示词（或输入图）的 CLIP 相似度（见[评测指标篇第 8 节](/deep-learning/metrics/#8-条件生成clip-score)）；
- **渲染图上的 FID / KID**：比如 ProlificDreamer 把渲染图和扩散模型直接采样的图比较；
- **三维的 CLIP 类指标**：ULIP-2、Uni3D 把三维物体采样成带颜色的点云，和文本或图像算相似度；
- **用户研究**：几十个人对两两比较的结果投票，例如 Magic3D 对 DreamFusion 的 61.7%（第 3.7 节）。

这些指标的局限都很明显：

- **从一张图重建本来就有歧义。** 背面有很多种合理的答案，Chamfer 距离只认真实的那一种，生成了另一种合理的背面也会被扣分，反而是模糊的“平均”背面分数可能更好。
- **基于渲染图的指标看不到渲染不到的东西**：内部结构、拓扑、UV 是否合理、贴图里是否烘焙了光照，这些决定资产能不能用的性质都不在指标里。
- **CLIP、ULIP 这类指标太粗。** 它们衡量的是“大致是不是这个东西”，对几何细节不敏感；多篇论文（例如 Hunyuan3D 2.5 的报告）都承认 ULIP / Uni3D 反映不出模型之间真实的差距。
- **样本少。** 三维评测集通常只有几十到几百个物体，FID 在这样的样本数下偏差很大（见[评测指标篇第 5.3 节](/deep-learning/metrics/#53-样本数带来的偏差)）。

所以目前比较可靠的做法，是重建指标、CLIP 类指标和用户研究一起看，并且一定要看渲染出的实际结果。

## 8. 实现：二维玩具上的 SDS 和 VSD

真实的 SDS 需要一个文生图扩散模型和一个 NeRF，本机跑不动。但第 3 节的所有结论都只依赖“扩散模型给出的 score”和“更新规则”，和三维表示无关。ProlificDreamer 论文里就有一个二维实验：把渲染器设成恒等映射 $$g(\theta) = \theta$$，单独研究优化算法 [[3]](#ref-3)。本文照这个思路，再把扩散模型也换成**精确**的：数据是二维的高斯混合，加噪之后的每个 $$p_t$$ 仍然是高斯混合，score 有闭式解。这样实验里只剩下 SDS 和 VSD 本身的行为。下面先用二十几行代码写一个一维的最小版本（第 8.1 节），再给出二维的完整实现（第 8.2–8.4 节）。完整代码在 [`code/3dgen/toy2d.py`](https://github.com/chaowang15/deep-learning/blob/main/code/3dgen/toy2d.py)，只用 NumPy。

### 8.1 最小版本：一维 SDS

把第 3.4 节的手算写成 NumPy，换成一个两峰的分布 $$p(x \mid y) = 0.7\,\mathcal N(-1, 0.3^2) + 0.3\,\mathcal N(2, 0.3^2)$$，对 11 个不同的初始值各自做 SDS：

```python
import numpy as np

mu, pi, s = np.array([-1.0, 2.0]), np.array([0.7, 0.3]), 0.3   # p(x | y)：两个峰


def eps_hat(x, a, sig):
    # 精确的“扩散模型”：ε̂ = −σ ∇log p_t(x)，p_t 的每个峰是 N(a μ_k, a² s² + σ²)
    var = a[:, None] ** 2 * s ** 2 + sig[:, None] ** 2
    d = x[:, None] - a[:, None] * mu
    logc = np.log(pi) - d ** 2 / (2 * var) - 0.5 * np.log(var)
    r = np.exp(logc - logc.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)                             # 每个峰的后验概率
    return sig * (r * d / var).sum(1)


rng = np.random.default_rng(0)
theta = np.linspace(-2.0, 3.0, 11)          # 11 个独立的“三维物体”，各自做 SDS
for k in range(3000):
    t = rng.uniform(0.02, 0.98, theta.shape)
    a, sig = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2)
    eps = rng.standard_normal(theta.shape)
    x_t = a * theta + sig * eps                              # 渲染、加噪
    grad = a * (eps_hat(x_t, a, sig) - eps)                  # SDS 梯度，不经过去噪网络
    theta -= 0.02 * (0.05 ** (k / 3000)) * grad
print(theta.round(2))
# [-0.89 -0.86 -0.91 -0.91 -0.92 -0.93  1.74  1.77  1.72  1.71  1.74]
```

11 个初始值全部塌缩到两个点附近：左边 6 个、右边 5 个，而真实分布左右的权重是 0.7 和 0.3，每个峰的宽度是 0.3。落到哪个峰只取决于初始值在哪个“盆地”里，和峰的权重无关；而且两个点都被往中间拉了一点（$$-0.9$$ 而不是 $$-1$$，$$1.74$$ 而不是 $$2$$），第 3.5 节解释过，这是噪声很大的时间步把两个峰“抹平”的结果。下面三小节把它扩展到二维、加上 CFG 和 VSD，实验结果在[第 9 节](#9-实验)，代码在 [`code/3dgen/`](https://github.com/chaowang15/deep-learning/blob/main/code/3dgen/)。

### 8.2 解析的扩散先验

“提示词 $$y$$”对应的条件分布 $$p(x \mid y)$$ 是半径 1.6 的圆环上的三个高斯，方向 90°、210°、330°，权重 0.5、0.3、0.2，标准差 0.3；“其他所有提示词”是原点处一个标准差 0.5 的高斯。无条件分布是两者各占一半，CFG 需要它。每个分量 $$\mathcal N(m_k, s_k^2 I)$$ 加噪到时间 $$t$$ 后变成 $$\mathcal N(\alpha_t m_k, (\alpha_t^2 s_k^2 + \sigma_t^2) I)$$，混合分布的 score 是各分量 score 按后验概率加权：

```python
def log_prob_t(x, mix, a, s):
    """log p_t(x) 和它的梯度；数据分布是高斯混合，x: (N, 2)，a、s: α_t、σ_t。
    每个分量变成 N(a m_k, (a² s_k² + s²) I)。"""
    a = np.broadcast_to(np.asarray(a, float), (len(x),))[:, None]
    s = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    var = a ** 2 * mix["s"][None, :] ** 2 + s ** 2                        # (N, K)
    d = x[:, None, :] - a[:, :, None] * mix["mu"][None]                   # (N, K, 2)
    logc = np.log(mix["pi"])[None] - (d ** 2).sum(-1) / (2 * var) - np.log(2 * np.pi * var)
    m = logc.max(1, keepdims=True)
    w = np.exp(logc - m)
    lp = m[:, 0] + np.log(w.sum(1))
    r = w / w.sum(1, keepdims=True)                                       # 后验概率
    grad = -(r[:, :, None] * d / var[:, :, None]).sum(1)
    return lp, grad


def eps_hat(x, a, s, w_cfg):
    """精确模型的噪声预测 ε = −σ · score，带 CFG：ε_u + w (ε_c − ε_u)。
    w = 1 是普通的条件生成。"""
    s_col = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    _, gc = log_prob_t(x, PRIOR_C, a, s)
    _, gu = log_prob_t(x, PRIOR_U, a, s)
    eu, ec = -s_col * gu, -s_col * gc
    return eu + w_cfg * (ec - eu)
```

### 8.3 SDS 和粒子版 VSD

VSD 的 $$\hat\epsilon_\psi$$ 在论文里是一个在线训练的 LoRA。玩具里可以直接算出它的“理想值”：当前粒子的分布用以每个粒子为中心、宽度 $$h$$ 的高斯核表示，加噪后仍是高斯混合，它的 score 和上面用同一个函数算。这相当于一个训练到完美的 LoRA。只有一个粒子、$$h = 0$$ 时，它恰好等于注入的噪声 $$\epsilon$$，也就是 SDS（第 3.8 节）：

```python
def eps_particles(x, theta, a, s, h):
    """粒子分布 q_t 的噪声预测：以粒子 theta_j 为中心、宽度 h 的高斯核，加噪到时间 t。
    相当于训练到完美的 VSD LoRA；一个粒子、h = 0 时就是注入的噪声（SDS）。"""
    n = len(theta)
    mix = mixture(theta, np.full(n, 1.0 / n), np.full(n, h))
    s_col = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    return -s_col * log_prob_t(x, mix, a, s)[1]


def optimize(method, w_cfg, n=128, steps=1500, lr=(0.05, 0.002), h=0.1, n_eps=2,
             t_range=(0.02, 0.98), seed=0, init=None):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-2.5, 2.5, (n, 2)) if init is None else np.array(init, float)
    n = len(theta)
    for k in range(steps):
        eta = lr[0] * (lr[1] / lr[0]) ** (k / max(steps - 1, 1))   # 学习率几何衰减
        g = np.zeros_like(theta)
        frozen = theta.copy()                      # ε_ψ 看到的粒子，不对它求导
        for _ in range(n_eps):
            t = rng.uniform(*t_range, n)
            a, s = alpha_sigma(t)
            eps = rng.standard_normal((n, 2))
            x_t = a[:, None] * theta + s[:, None] * eps            # 渲染（恒等）并加噪
            e_pre = eps_hat(x_t, a, s, w_cfg)                       # 冻结的“扩散模型”
            e_ref = eps if method == "sds" else eps_particles(x_t, frozen, a, s, h)
            g += a[:, None] * (e_pre - e_ref)                       # 式 (3) / 式 (7)
        theta = theta - eta * g / n_eps
    return theta
```

两种方法只差 `e_ref` 这一行。SDS 的 128 个粒子彼此无关，相当于用 128 个随机种子各优化一个物体；VSD 的 128 个粒子通过 `eps_particles` 互相影响，共同表示一个分布。

### 8.4 代码检查

`python toy2d.py check` 运行下面的检查，不到 1 秒：

```text
# 1. log_prob_t 的解析梯度 == 有限差分（条件、无条件两个先验，5 个不同的 t），误差 < 1e-6
# 2. w = 1 时 eps_hat 等于条件预测，w = 0 时等于无条件预测
# 3. Tweedie：单个高斯时，eps_hat(x_t) 等于“x_t 附近的样本里注入噪声的平均值”
#    （100 万个样本）
# 4. 一个粒子、h = 0：eps_particles 恰好等于注入的噪声；同一随机种子下 VSD 和 SDS 跑 200 步，
#    结果的差 < 1e-12（第 3.8 节“SDS 是 VSD 的单点特例”）
# 5. 孤立高斯的峰值是 SDS 期望梯度的不动点（对 t 的 2001 个取值都是 0）
# 6. 第 3.4 节的手算例子：x_t = 0.3 时 ε̂ = −1.5
all checks passed
```

## 9. 实验

本节有两部分：二维玩具上的 SDS / VSD 实验在本机 CPU 上实际运行过，下面的数字和图都来自它；图生 3D 的实验需要 GPU，代码已经写完，结果待补。

### 9.1 二维玩具：设置

| 项 | 设置 |
|---|---|
| 先验 | 第 8.2 节的解析高斯混合；余弦调度；时间 $$t \sim \mathcal U(0.02, 0.98)$$ |
| 粒子 | 128 个，初始化为原点附近标准差 0.05 的一小团（类比 NeRF 从中心的一团密度开始），所有设置用同一组初始值 |
| 优化 | 1500 步，每步 2 次噪声采样取平均，学习率从 0.05 几何衰减到 0.002 |
| VSD | 核宽度 $$h = 0.1$$ |
| 指标 | 每个粒子归到最近的峰，三个峰的占比（真实 0.5 / 0.3 / 0.2）；峰内标准差（真实 0.3）；平均径向偏移（到原点的距离减 1.6，正数表示被推到圆环外）；离最近的峰超过 $$3 \times 0.3$$ 的比例；和 2000 个真实样本的能量距离 |
| 耗时 | SDS 每个设置约 0.24 秒，VSD 约 1.6 秒；全部 8 个设置加 CFG 扫描共 10.5 秒（2 线程 CPU） |

运行：`python toy2d.py run`（写 `assets/3dgen-overview/toy2d.json`），然后 `python figs.py` 画图。

### 9.2 SDS：CFG、mode seeking 和过饱和

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-overview/toy2d_particles.png" alt="二维玩具上 SDS 和 VSD 在不同 CFG 下的最终粒子">
<figcaption>二维玩具上 128 个粒子的最终位置。蓝色等高线是条件分布 p(x | y)（圆环上三个峰，点线是半径 1.6 的圆），灰色虚线是“其他提示词”的分布。左上是真实分布的 128 个样本；橙色是 SDS（每个粒子独立优化），绿色是 VSD（粒子共同表示一个分布）。左下角的框里是三个峰的占比、峰内标准差和径向偏移。</figcaption>
</figure>

| 设置 | 三个峰的占比 | 峰内标准差 | 平均径向偏移 | 支撑集外的比例 | 能量距离 |
|---|---|---|---|---|---|
| 真实样本（128 个） | 0.48 / 0.32 / 0.20 | 0.279 | −0.01 | 0.01 | 0.009 |
| SDS，$$w = 1$$ | 0.72 / 0.20 / 0.09 | 0.020 | −0.20 | 0 | 0.303 |
| SDS，$$w = 7.5$$ | 0.55 / 0.27 / 0.18 | 0.023 | +0.59 | 0 | 0.351 |
| SDS，$$w = 30$$ | 0.51 / 0.30 / 0.19 | 0.047 | +1.63 | 1.00 | 1.149 |
| SDS，$$w = 100$$ | 0.49 / 0.30 / 0.21 | 0.048 | +2.38 | 1.00 | 1.764 |
| SDS，$$w = 1$$，$$t \le 0.5$$ | 0.64 / 0.24 / 0.12 | 0.015 | −0.07 | 0 | 0.171 |
| VSD，$$w = 1$$ | 0.52 / 0.28 / 0.20 | 0.275 | +0.02 | 0 | 0.002 |
| VSD，$$w = 7.5$$ | 0.54 / 0.28 / 0.18 | 0.212 | +0.70 | 0.13 | 0.313 |
| VSD，$$w = 1$$，均匀初始化 | 0.37 / 0.29 / 0.34 | 0.280 | +0.02 | 0 | 0.080 |

真实样本那一行的能量距离 0.009 是“128 个独立样本对 2000 个独立样本”的抽样误差，可以当作基准。

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-overview/toy2d_cfg.png" alt="SDS 和 VSD 的径向偏移、峰内标准差随 CFG 尺度的变化">
<figcaption>CFG 尺度的扫描（横轴对数刻度，全站写法）。左：平均径向偏移，0 表示粒子平均落在圆环上，正数表示被推到数据范围之外。右：峰内标准差，虚线是真实值 0.3。SDS 测了 8 个尺度，VSD 测了 4 个。</figcaption>
</figure>

**SDS 塌缩到点（mode seeking）。** 所有 SDS 设置的峰内标准差都只有 0.015–0.048，而真实值是 0.3：每个粒子都收敛到一个点，128 个“物体”只有三种结果。这就是第 3.4 节手算的结论在多峰分布上的样子。峰的占比也不对：$$w = 1$$ 时是 0.72 / 0.20 / 0.09，取决于粒子在优化初期被随机梯度推进了哪个“盆地”，和真实的权重 0.5 / 0.3 / 0.2 无关。

**小 CFG 被拉向中间，大 CFG 被推出范围。** $$w = 1$$ 时平均径向偏移是 −0.20：粒子落在峰的内侧，被往三个峰的“平均”方向拉，这就是第 3.5 节说的大 $$t$$ 把分布抹平造成的偏差，对应图像里的模糊、过平滑。把时间限制在 $$t \le 0.5$$（相当于 ProlificDreamer 的时间退火，第 3.8 节），偏移缩小到 −0.07，印证了这个解释。$$w$$ 增大，粒子一路被推到圆环外：$$w = 7.5$$ 时 +0.59，$$w = 30$$ 时 +1.63，$$w = 100$$ 时 +2.38，从 $$w = 15$$ 开始全部粒子都离开了数据的支撑集（右上图里的粒子到了半径约 4 的地方）。这里“其他提示词”在原点，CFG 的隐式分类器项（式 (5)）把粒子推离原点；在图像里，对应的是把颜色和对比度推向极端，也就是过饱和。在这个玩具里两种偏差在 $$w = 2$$ 附近正好抵消（径向偏移 +0.01），但塌缩到点的问题和 CFG 无关，任何 $$w$$ 下都存在。

要注意，这个玩具没有复现“为什么 3D 里必须用大 CFG”的另一半原因：真实的提示词分布极宽、不同视角给出的梯度互相矛盾，小 CFG 下的平均方向会让物体整体模糊。玩具里只有三个峰、没有视角，小 CFG 的代价只表现为向内的偏移。

### 9.3 VSD：粒子之间的“排斥”带来多样性

**VSD 恢复了分布。** 从同一团初始值出发，$$w = 1$$ 的 VSD 峰内标准差 0.275（真实 0.3；核宽度 $$h = 0.1$$ 让粒子分布略窄，预期约 $$\sqrt{0.3^2 - 0.1^2} = 0.283$$），三个峰的占比 0.52 / 0.28 / 0.20，径向偏移 +0.02，能量距离 0.002，比 128 个独立真实样本的 0.009 还小（粒子是“优化出来的”样本，分布比独立抽样更均匀）。粒子从原点附近出发，被 $$\hat\epsilon_\psi$$ 推散、被先验拉向三个峰，最后按正确的比例铺满了每个峰。

**CFG 改变的是目标分布本身。** $$w = 7.5$$ 的 VSD 同样不塌缩（峰内标准差 0.212），但整体被推到圆环外 +0.70，13% 的粒子离开了支撑集：VSD 忠实地采样的是 CFG 之后的分布 $$p(x \mid y)\,p(y \mid x)^{w-1}$$，它本来就比 $$p(x \mid y)$$ 更窄、更远离“其他提示词”。ProlificDreamer 用 $$w = 7.5$$，得到的也是这种“带 guidance 的”分布，只是它比 SDS 的 $$w = 100$$ 温和得多。

**VSD 也有它的局限：粒子很难跨越峰之间的低谷。** 换成在 $$[-2.5, 2.5]^2$$ 上均匀初始化，VSD 的峰内标准差依然正确（0.280），但三个峰的占比变成 0.37 / 0.29 / 0.34：每个峰里的粒子数基本由初始化时它所在的盆地大小决定，权重 0.2 的峰分到了 34% 的粒子。原因是 VSD 每个时间步优化的仍然是反向 KL，在峰之间密度很低的地方梯度很小，粒子分配好之后就很难再迁移。在三维里，这意味着 VSD 的多样性也受初始化影响，粒子数又很少（论文里通常是 1–4 个），所以它主要改善的是每个物体的质量，而不是保证覆盖所有的模式。

### 9.4 GPU 实验：多视角不一致造成的几何缺陷

这个实验要量化第 5.5 节的结论：两阶段管线里，几何的质量受多视角图像一致性的限制。它用开源的 Zero123++ v1.2（InstantMesh 微调过的白色背景版本）加 InstantMesh large [[12]](#ref-12)，对几张输入图做图生 3D。代码 [`code/3dgen/mv_inconsistency.py`](https://github.com/chaowang15/deep-learning/blob/main/code/3dgen/mv_inconsistency.py) 已经写完，但没有运行过（本机没有 GPU）。

> **实验结果待补。** 需要在 GPU 机器上运行下面的命令（单卡，估计 24 GB 显存足够，8 张输入图、每张 4 个种子共约 15–30 分钟；都是估算，未实测）。运行步骤和跑完后要更新的地方见 `PLAN.md` 的“GPU 待跑实验”一节。本节目前只有实验设计和预期，没有任何结果数字。
>
> ```bash
> git clone https://github.com/TencentARC/InstantMesh && cd InstantMesh   # 按它的 README 装依赖
> python <本仓库>/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 2 3
> python <本仓库>/code/3dgen/mv_inconsistency.py recon     # -> mv_exp/results.json
> python <本仓库>/code/3dgen/mv_inconsistency.py summary   # -> assets/3dgen-overview/mv_*
> ```

**设计。** 对每张输入图，用 4 个随机种子各生成一组 6 个视角（方位角 30°、90°、…、330°，仰角 20° 和 −10° 交替），然后：

| 测量 | 做法 | 回答的问题 |
|---|---|---|
| 各视角的不确定性 | 同一视角在 4 个种子之间的像素标准差（只算前景） | 扩散模型在哪些视角上“猜”得最多 |
| 重投影误差 | 把重建出的 mesh 在 6 个输入相机下渲染，和生成的视角比较前景 PSNR 和 mask IoU | 重建网络有多少内容没法同时解释所有视角 |
| 换掉一个视角 | 种子 0 的 6 个视角里，把第 $$j$$ 个换成种子 1 的同一视角，重建，算到种子 0 的 mesh 的 Chamfer 距离 | 一个视角的不一致会让几何变多少；和两个种子的完整重建之间的距离对比 |
| 4 个视角对 6 个视角 | InstantMesh 的 4 视角模式（用第 0、2、4、5 个视角） | 少用一两个视角是否反而更一致 |

**预期**（不是结果）：

- 背面附近的两个视角（方位角 150° 和 210°）在种子之间的标准差最大，因为输入图看不到背面；
- 重投影的 mask IoU 在这两个视角上最低，重建出的轮廓和生成的轮廓对不上；
- 换掉一个背面视角带来的 Chamfer 距离明显大于换掉一个正面附近的视角，可能达到两个种子完整重建之间距离的一大部分：几何被这一张图“拽”向另一个答案，或者出现双层表面；
- 4 视角和 6 视角的差别取决于物体，对背面复杂的物体可能更明显。

### 9.5 局限

- 二维玩具没有视角、没有渲染器，也没有神经网络近似 score 的误差，只能检验优化算法本身的行为；“过饱和”在这里只是一个类比（粒子被推离“其他提示词”所在的原点）。
- VSD 的 $$\hat\epsilon_\psi$$ 用核密度精确算出，相当于一个完美的 LoRA；真实的 LoRA 要在线训练、会滞后，这正是 VSD 慢而且难调的原因之一。
- 每个设置只跑了一个随机种子。峰的占比这类量受初始阶段的随机梯度影响很大，差别在 0.05 以内的不要下结论。
- GPU 实验没有真实的三维物体作参照，只能衡量“一致性”和“对扰动的敏感度”，不能衡量和真实物体的误差；要衡量后者，需要在 GSO 这样的数据集上用真实渲染图替代生成的视角做对照。

## 10. 总结

| 路线 / 方法 | 用什么先验 | 核心公式或机制 | 主要问题 | 后来怎样解决 |
|---|---|---|---|---|
| SDS（DreamFusion） | 冻结的文生图扩散模型 | $$\omega(t)(\hat\epsilon_\phi - \epsilon)\,\partial x/\partial\theta$$，等于反向 KL 的梯度 | 找峰而不是采样：要很大的 CFG，过饱和、过平滑、多样性低；Janus；慢 | VSD；多视角先验；前馈和原生 3D |
| Magic3D | 低分辨率 + 高分辨率两个扩散模型 | 先用哈希网格场，再转 mesh、光栅化、512 分辨率的 SDS | 仍是逐物体优化 | 前馈重建 |
| VSD（ProlificDreamer） | 预训练模型 + 在线训练的 LoRA | $$\hat\epsilon_\phi - \hat\epsilon_\psi$$，粒子沿 Wasserstein 梯度流；SDS 是单点特例 | 更慢；粒子难以跨峰 | 同样的结构用在 DMD 上 |
| Zero123 | 在 Objaverse 渲染图上微调的扩散模型 | 相对相机位姿作条件 | 各视角独立采样，不一致 | 一次生成多个视角 |
| Zero123++ / MVDream / SyncDreamer / Wonder3D | 同上 | 拼图、跨视角注意力、三维特征体、法线 | 一致性是软约束；分辨率 256–320 | 原生 3D latent |
| LRM / InstantMesh / LGM / CRM | 三维数据上训练的重建网络 | 图像 token → Triplane / 3D 高斯；FlexiCubes 取 mesh | 误差来自多视角不一致、背面、分辨率，回归把矛盾平均掉 | 原生 3D latent |
| 原生 3D latent | 三维数据上训练的 VAE + DiT | vecset 或稀疏体素上的 latent 扩散 / flow matching | 需要大量清洗过的三维数据 | 本系列第 3、4 篇 |

几句话的结论：二维扩散模型里有关于外观的大量知识，三维生成的前两代方法都在想办法把这些知识“搬”到三维里。SDS 用梯度搬，代价是找峰而不是采样；多视角扩散加前馈重建用图像搬，代价是几何质量被二维图像的一致性卡住。三维数据规模上来之后，领域转向在三维里直接生成，二维先验主要退回到条件编码和贴图生成里去。

## 11. 自检

1. 三维资产生成的输出“能用”指什么？为什么一个渲染得很好看的 NeRF 还不够？
2. 三维生成比图像生成难在哪几个方面？
3. 从扩散模型的训练损失出发推导 SDS 的梯度。去掉的是哪一项？DreamFusion 给出的理由是什么？
4. 证明 SDS 的梯度等于一个 KL 散度的梯度。为什么这个推导里不需要 U-Net 的 Jacobian？减去注入的噪声 $$\epsilon$$ 有什么作用？
5. 在第 3.4 节的一维例子里，SDS 为什么一定收敛到 2？它和 Langevin 动力学的区别在哪里？
6. 为什么 SDS 需要很大的 CFG？大 CFG 又带来了什么问题？用式 (5) 解释。
7. 什么是 Janus 问题？它的成因有哪几层？视角相关的提示词和多视角先验分别怎样缓解它？
8. VSD 优化的对象是什么？写出粒子的更新公式，说明 $$\hat\epsilon_\psi$$ 是什么、怎样得到。为什么说 SDS 是 VSD 的单点特例？
9. Zero123 怎样把相机位姿和输入图交给扩散模型？为什么它生成的多个视角之间不一致？
10. Zero123++ 的拼图和 MVDream 的跨视角注意力在本质上有什么相同之处？SyncDreamer 和它们有什么不同？
11. 两阶段管线（多视角扩散 + 前馈重建）的误差来自哪几处？为什么说几何质量的上限由多视角一致性决定？
12. 在二维玩具实验里，SDS 和 VSD 的结果有哪些主要区别？均匀初始化的 VSD 暴露了什么局限？

<details markdown="1">
<summary>参考答案</summary>

1. 一个封闭、没有漂浮碎片、从各个角度都合理的三角形 mesh，有 UV 和不带烘焙光照的贴图（最好是 PBR 材质），面数和布线适合编辑、绑定。NeRF 的几何是隐式的，要额外提取 mesh；外观里混着光照，也没有 UV；从训练视角渲染好看不代表背面、内部和拓扑都对。
2. 数据少而且杂（Objaverse 约 82 万、XL 约 1000 万，对比几十亿张图，清洗后只剩几十万到两百万）；表示不统一，mesh 不规则，没有一个又规则又紧凑又能直接用的表示；输出要从所有角度都对，还要满足工程要求，评测也没有公认的指标。
3. 对 $$\mathbb E[\omega(t)\Vert\hat\epsilon_\phi(\alpha_t g(\theta) + \sigma_t\epsilon) - \epsilon\Vert^2]$$ 求导，得到噪声残差 × U-Net Jacobian × $$\alpha_t$$ × 渲染器 Jacobian（式 (2)）。去掉 U-Net Jacobian 就是 SDS（式 (3)）。理由：它要对整个 U-Net 反向传播，很贵；在小噪声时条件数很差；去掉之后反而得到有效的梯度。
4. $$\mathrm{KL}(q(x_t \mid x)\Vert p_\phi) = \mathbb E[\log q - \log p_\phi]$$。重参数化后第一项是 $$-\Vert\epsilon\Vert^2/2$$ 加常数，和 $$\theta$$ 无关；第二项的梯度是 $$-\nabla\log p_\phi \cdot \alpha_t\,\partial x/\partial\theta = (\alpha_t/\sigma_t)\hat\epsilon_\phi\,\partial x/\partial\theta$$，乘上 $$\omega(t)\sigma_t/\alpha_t$$ 就是 SDS。这里只用到 $$\log p$$ 的一阶导数（score，即网络的输出），不需要网络输出对输入的导数。$$\epsilon$$ 和 $$\theta$$ 无关、均值为 0，减掉它不改变期望，但它和 $$\hat\epsilon_\phi$$ 高度相关，作为控制变量大大降低方差。
5. 单个高斯时 $$\mathbb E_\epsilon[\hat\epsilon] = \sigma_t\alpha_t(\theta - 2)/(\alpha_t^2 s^2 + \sigma_t^2)$$，期望梯度正比于 $$\theta - 2$$，对所有 $$t$$ 都在 $$\theta = 2$$ 处为 0，所以 SDS 的不动点就是峰值，没有任何宽度。Langevin 每步也沿 score 走，但还加 $$\sqrt{2\eta}\,z$$ 的随机噪声，所以得到的是样本；SDS 没有这一项（也没有 $$q$$ 的熵可以优化），得到的是峰。
6. 提示词对应的图像分布很宽，SDS 在每个 $$t$$ 上找平滑后密度的峰，大 $$t$$ 把各个模式抹平，加上不同视角、不同噪声的梯度互相矛盾，平均方向指向模糊的“平均图像”。式 (5) 把 CFG 写成条件 score 加 $$(w - 1)$$ 倍隐式分类器的梯度；$$w$$ 大时后者主导，等价于在尖锐得多的 $$p(x \mid y)p(y \mid x)^{w-1}$$ 上找峰，方向一致了，但峰在真实图像的范围之外：颜色过饱和、表面过光滑、不同种子结果几乎相同。
7. 生成的物体从背面看也是一张脸（多面）。成因：二维先验对每个视角单独打分、不知道视角之间的关系；数据里正面照最多，mode seeking 把每个视角都推向最典型的正面；NeRF 足够灵活，可以在每个方向各画一张脸。视角相关的提示词按相机位置在提示词后加“front / side / back view”，告诉先验这是哪个视角，但二维模型对背面的理解本身很弱，只能部分缓解；多视角先验（MVDream 的多视角 SDS、以相机为条件的 Zero123）在一次评判里看到多个视角的关系，基本消除了这个问题。
8. 优化三维参数的分布 $$\mu(\theta \mid y)$$，目标是让加噪渲染图的分布 $$q_t^\mu$$ 和扩散模型的 $$p_t$$ 的 KL 最小（式 (6)）。粒子更新 $$\omega(t)(\hat\epsilon_\phi - \hat\epsilon_\psi)\,\partial g/\partial\theta$$（式 (7)），$$\hat\epsilon_\psi$$ 是当前粒子渲染图分布的噪声预测，用一个以相机为额外条件的 LoRA 在粒子的渲染图上在线训练（式 (8)）。$$\mu$$ 是单点 Dirac 时，$$q_t = \mathcal N(\alpha_t g(\theta), \sigma_t^2 I)$$，它的噪声预测恰好是注入的 $$\epsilon$$，式 (7) 退化为 SDS。
9. 相对位姿写成 4 维向量（极角差、方位角差的 sin 和 cos、半径差），和输入图的 CLIP embedding 拼接、线性映射后作为交叉注意力的条件；输入图的 latent 还和去噪中的 latent 在通道上拼接。每次只生成一个视角，各视角独立采样，看不到的部分每次都可能猜成不同的样子。
10. 都让不同视角的 token 在注意力里相遇：拼成一张图时 U-Net 的自注意力天然覆盖所有视角，MVDream 则把二维自注意力显式扩展到所有视角的 token 上，并用相机 embedding 区分视角。SyncDreamer 在每一步去噪时用所有视角构造一个三维特征体，各视角通过深度方向注意力从同一个三维体积里取信息，是更接近“三维约束”的同步方式。
11. 相机假设和真实输入不符；视角之间不一致（背面、遮挡处各猜各的，细节对不齐）；每个视角分辨率低；重建是回归，把矛盾的证据平均成模糊、双层表面或漂浮物，表示本身的分辨率也有限；光照被烘焙进颜色。重建网络只能把多视角图里已有的信息合起来，矛盾它只能容忍、不能消除，而一致性又只是二维模型学到的软约束，所以几何质量的上限由它决定。
12. SDS 的粒子全部塌缩到点（峰内标准差 0.015–0.048，真实 0.3），峰的占比由盆地决定；$$w = 1$$ 时被往中间拉（−0.20），$$w$$ 增大后被推到圆环外（$$w = 100$$ 时 +2.38，$$w \ge 15$$ 时全部离开支撑集）。VSD（$$w = 1$$）恢复了峰内宽度（0.275）、正确的占比（0.52 / 0.28 / 0.20）和位置，能量距离 0.002。均匀初始化时 VSD 的峰内宽度仍然对，但占比变成 0.37 / 0.29 / 0.34：粒子很难跨越峰之间的低谷，模式的权重受初始化影响。

</details>

## 12. 要点回顾

- 三维生成要输出能直接用的资产：封闭的 mesh、不带光照的贴图、合理的拓扑。它比图像生成难在数据少而杂、表示不统一、要求从所有角度都对。
- 领域大致有五条路线：蒸馏优化、多视角扩散、前馈重建、原生 3D latent、自回归 mesh；几何和纹理可以分开生成，也可以在同一个三维表示里联合生成。2024 年之后原生 3D latent 是主流。
- SDS：渲染、加噪，用冻结的扩散模型预测噪声，以 $$\omega(t)(\hat\epsilon_\phi - \epsilon)$$ 作为渲染图的梯度，只经过渲染器反向传播。它是“加噪渲染图和扩散模型分布之间反向 KL”的精确梯度，去掉 U-Net Jacobian 不是近似。
- SDS 找峰而不是采样：小 CFG 被大 $$t$$ 的平滑拉向模糊的平均，大 CFG（DreamFusion 用 $$w = 101$$）方向一致了但过饱和、多样性低。二维先验不懂视角，加上数据偏向正面，导致 Janus 问题。
- Magic3D 先用场、再转 mesh 用高分辨率的 latent 扩散精修；VSD 把三维参数看成分布，用 LoRA 估计当前分布的 score，$$\hat\epsilon_\phi - \hat\epsilon_\psi$$ 让粒子散开，正常的 CFG 就够；SDS 是它的单点特例，DMD 用的是同样的结构。
- 多视角扩散在三维数据的渲染图上微调二维模型：Zero123 以相机为条件，Zero123++ 拼图、MVDream 跨视角注意力、SyncDreamer 三维特征体、Wonder3D 加法线，让多个视角一起生成。一致性是学出来的软约束。
- 前馈重建（LRM、InstantMesh、LGM、CRM）几秒内从多视角图得到 mesh 或 3D 高斯，但几何受限于多视角的一致性、背面的猜测和分辨率；数据增强只能让网络容忍不一致。
- 评测：有真值时用 Chamfer、F-score、新视角 PSNR / LPIPS；没有时用 CLIP 类指标、渲染图 FID 和用户研究。单图重建有歧义，渲染指标看不到拓扑和 UV，CLIP / ULIP 太粗。
- **易错点**：CFG 的两种写法差 1（DreamFusion 的 $$\omega = 100$$ 是全站的 $$w = 101$$）；SDS 里 $$\hat\epsilon - \epsilon$$ 要在 no_grad 下算，不能对扩散模型反向传播；SDS 的结果是峰不是样本，换随机种子也得不到多样性；VSD 的 LoRA 要以相机为条件、和粒子交替训练；VSD 的 CFG 改变的是目标分布本身；多视角模型的相机布局是固定的（Zero123++ v1.1 和 v1.2 的仰角不同），重建时要用对应的相机；重建指标在单图任务上会惩罚合理但不同的背面。
