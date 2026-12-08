---
date: 2026-12-02 12:30:00 -0800
tags: [3D Generation, 3D]
keywords: >-
  3D generation, artist mesh, autoregressive mesh generation, mesh tokenization, quantization, face ordering, PolyGen, MeshGPT, residual vector quantization, MeshAnything, MeshAnything V2, Adjacent Mesh Tokenization, EdgeRunner, BPT, blocked and patchified tokenization, Meshtron, hourglass transformer, sliding window, truncated training, DeepMesh, DPO, preference optimization, Masked DPO, retopology, part segmentation, part decomposition, P3-SAM, X-Part, PartField, HoloPart, OmniPart, PartCrafter, SeamGPT, PartUV, auto rigging, skeleton generation, ARMO, OmniRig, RigNet, Pinocchio, MagicArticulate, UniRig, RigAnything, skinning weights, geodesic voxel binding, Hunyuan3D Studio, Chamfer distance, Hausdorff distance.
summary: >-
  三维生成系列的第 6 篇，讲从“生成出一个形状”到“交给美术、引擎能直接用的资产”之间的几步：自回归 mesh（把 mesh 写成 token 序列逐个生成，得到面数少、布线规整的 mesh）、部件拆分、UV 展开和自动绑定骨骼。先讲 mesh 怎样写成序列、序列怎样压缩、长序列怎样训练、怎样用 DPO 对齐偏好，再用统一的“模型卡”拆开 MeshAnything、DeepMesh、Hunyuan3D Studio 的部件模块、ARMO 和 Hunyuan3D Studio 的整条流水线。附一个 CPU 实验：同一个 mesh 的五种序列写法各要多少 token，量化位数和面数的关系。
layout: note
title: "可用资产：自回归 mesh、部件拆分和自动绑定"
description: "Post 6 of the 3D generation series: from a generated shape to a usable asset. Autoregressive mesh generation (quantization, ordering, tokenization and its compression, long-sequence training, DPO), part decomposition, UV unwrapping (pointer to the UV post) and auto-rigging, with model cards for MeshAnything, DeepMesh, the part modules of Hunyuan3D Studio, ARMO and the full Hunyuan3D Studio pipeline, plus a CPU experiment on how many tokens five serialisations of the same mesh need."
---

<style>
.g3-fig{margin:1.4em 0}
.g3-fig svg{width:100%;height:auto;display:block;max-width:820px;margin:0 auto}
.g3-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124;stroke:none}
.g3-fig svg .sm{font-size:11px;fill:#667085}
.g3-fig svg .lab{font-size:12.5px;font-weight:600}
.g3-fig svg .acc{font-size:11px;fill:#2f5d8a;font-weight:600}
.g3-fig svg .red{font-size:11px;fill:#b42318}
.g3-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.g3-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 可用资产：自回归 mesh、部件拆分和自动绑定

前五篇讲的都是“生成一个看起来对的物体”：形状（vecset、稀疏体素）、表面提取（Marching Cubes 等）、贴图和材质。可是把这样生成的模型交给一个游戏美术，他通常还要花几个小时才能用上：

- **面太多，布线和结构无关。** Marching Cubes（见[从场到 mesh 篇第 5.2 节](/deep-learning/3dgen-mesh/#52-marching-cubes)）取出来的 mesh 有几十万个大小均匀的三角形。桌腿和桌面连在一起，平面上也铺满了小三角形。美术手工建的同一张桌子可能只有几百个面，边沿着桌腿和桌面的轮廓走。
- **是一整块。** 门、轮子、手臂都和身体焊在一起，没法单独替换、单独动。
- **UV（见[UV 和贴图篇第 3.1 节](/deep-learning/uv-texture/#31-每个角一个-uv接缝和顶点拆分)）是自动切的。** 几百个碎图块（见[UV 和贴图篇第 4.4 节](/deep-learning/uv-texture/#44-接缝和图块在哪里切)），贴图很难手工改。
- **没有骨骼。** 角色要动起来，还得有人摆关节、刷蒙皮（见[三维动画篇第 4 节](/deep-learning/3d-animation/#4-线性混合蒙皮)）权重（见[三维动画篇第 4.3 节](/deep-learning/3d-animation/#43-权重的约束)）。

本文讲把这几步也交给模型做的工作。篇幅最大的是**自回归 mesh**：像 LLM 写文章一样，把 mesh 的顶点和面写成 token 序列逐个生成，得到面数少、布线像手工建模的 mesh。之后是**部件拆分**和**自动绑定**。UV 展开在[UV 和贴图篇](/deep-learning/uv-texture/)里已经从头讲过，这里只补充针对生成模型的部分。最后用腾讯的 Hunyuan3D Studio 看一条把这些步骤串起来的完整流水线。

这是“三维生成”系列的第 6 篇，也是最后一篇。

## 参考资料

本文主要参考 MeshAnything [[1]](#ref-1)、DeepMesh [[2]](#ref-2)、Hunyuan3D Studio [[3]](#ref-3) 和 ARMO [[4]](#ref-4) 四篇论文。MeshAnything 和 DeepMesh 读了前半部分的正文（方法、数据、主要结果），后半部分（部分消融、局限）来自摘要式阅读，文中标出了没有逐项核对的数字。Hunyuan3D Studio 读了总览和前几个模块，部件拆分、多边形生成和 UV 三节来自摘要式阅读，没有逐节核对；它的贴图和绑定两节没有读。ARMO 读了全文，但读到的版本没有作者名单。其余工作只参考了摘要或此前整理的综述笔记，只写它们的核心想法。

- <a id="ref-1"></a>**[1] MeshAnything**：Yiwen Chen, Tong He, Di Huang et al. *MeshAnything: Artist-Created Mesh Generation with Autoregressive Transformers*. 2024. [arXiv:2406.10163](https://arxiv.org/abs/2406.10163)。以点云为条件的自回归 mesh 生成，把它当“重拓扑器”用。
- <a id="ref-2"></a>**[2] DeepMesh**：Ruowen Zhao, Junliang Ye, Zhengyi Wang et al. *DeepMesh: Auto-Regressive Artist-mesh Creation with Reinforcement Learning*. ICCV 2025. [arXiv:2503.15265](https://arxiv.org/abs/2503.15265)。改进的分块 tokenization，1B 级模型，用 DPO 对齐人类偏好，最多 3 万面。
- <a id="ref-3"></a>**[3] Hunyuan3D Studio**：Tencent Hunyuan3D Team. *Hunyuan3D Studio: End-to-End AI Pipeline for Game-Ready 3D Asset Generation*. 2025. [arXiv:2509.12815](https://arxiv.org/abs/2509.12815)。从概念图到可绑定资产的七个模块。
- <a id="ref-4"></a>**[4] ARMO**：*ARMO: Autoregressive Rigging for Multi-Category Objects*. 2025. [arXiv:2503.20663](https://arxiv.org/abs/2503.20663)。把骨架写成 token 序列，自回归生成；OmniRig 数据集。
- <a id="ref-5"></a>**[5] PolyGen**：Charlie Nash, Yaroslav Ganin, S. M. Ali Eslami, Peter W. Battaglia. *PolyGen: An Autoregressive Generative Model of 3D Meshes*. ICML 2020. [论文](https://proceedings.mlr.press/v119/nash20a/nash20a.pdf)。先生成顶点、再用指针网络生成面。
- <a id="ref-6"></a>**[6] MeshGPT**：Yawar Siddiqui et al. *MeshGPT: Generating Triangle Meshes with Decoder-Only Transformers*. CVPR 2024. [arXiv:2311.15475](https://arxiv.org/abs/2311.15475)。面的残差向量量化加 GPT。
- <a id="ref-7"></a>**[7] MeshAnything V2**：Yiwen Chen et al. *MeshAnything V2: Artist-Created Mesh Generation With Adjacent Mesh Tokenization*. 2024. [代码](https://github.com/buaacyw/meshanythingv2/)。相邻面共享顶点，序列约减半。
- <a id="ref-8"></a>**[8] BPT**：Haohan Weng et al. *Scaling Mesh Generation via Compressive Tokenization*. CVPR 2025. [arXiv:2411.07025](https://arxiv.org/abs/2411.07025)。分块（patch）加块坐标（block, offset），序列缩短约 75%。
- <a id="ref-9"></a>**[9] Meshtron**：Zekun Hao et al. *Meshtron: High-Fidelity, Artist-Like 3D Mesh Generation at Scale*. 2024. [arXiv:2412.09548](https://arxiv.org/abs/2412.09548)。hourglass transformer、截断序列训练、滑动窗口推理，最多 6.4 万面。
- <a id="ref-10"></a>**[10] EdgeRunner**：Jiaxiang Tang et al. *EdgeRunner: Auto-regressive Auto-encoder for Artistic Mesh Generation*. ICLR 2025。沿半边遍历的 tokenization。
- <a id="ref-11"></a>**[11] RigNet**：Zhan Xu et al. *RigNet: Neural Rigging for Articulated Characters*. ACM TOG (SIGGRAPH) 2020. [arXiv:2005.00559](https://arxiv.org/abs/2005.00559)。图神经网络预测关节、骨骼连接和蒙皮权重。
- <a id="ref-12"></a>**[12] MagicArticulate**：Chaoyue Song et al. *MagicArticulate: Make Your 3D Models Articulation-Ready*. CVPR 2025. [arXiv:2502.12135](https://arxiv.org/abs/2502.12135)。自回归生成骨架，扩散模型预测蒙皮权重；Articulation-XL 数据集。
- <a id="ref-13"></a>**[13] UniRig**：*One Model to Rig Them All: Diverse Skeleton Rigging with UniRig*. SIGGRAPH 2025. [arXiv:2504.12451](https://arxiv.org/abs/2504.12451)。骨架树 tokenization；Rig-XL 数据集。
- <a id="ref-14"></a>**[14] 部件生成的几项工作**：HoloPart [arXiv:2504.07943](https://arxiv.org/abs/2504.07943)（分割后补全被遮挡的部件）；OmniPart [arXiv:2507.06165](https://arxiv.org/abs/2507.06165)（先规划部件的 bbox，再在体素 latent 里生成）；PartCrafter [arXiv:2506.05573](https://arxiv.org/abs/2506.05573)（每个部件一组 latent）；X-Part [arXiv:2509.08643](https://arxiv.org/abs/2509.08643)（Hunyuan3D Studio 的部件生成模块）。
- <a id="ref-15"></a>**[15] SeamGPT**：*Auto-Regressive Surface Cutting*. 2025. [arXiv:2506.18017](https://arxiv.org/abs/2506.18017)。把接缝写成有序的三维线段序列，自回归生成。
- <a id="ref-16"></a>**[16] Pinocchio**：Ilya Baran, Jovan Popović. *Automatic Rigging and Animation of 3D Characters*. ACM TOG (SIGGRAPH) 2007。把模板骨架嵌入 mesh，用热扩散算蒙皮权重。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 生成的 mesh 差在哪；一个能用的资产要什么；两种做法；模型卡 |
| [2](#2-符号约定) | 符号约定 | mesh、量化、序列长度、压缩率、Chamfer 和 Hausdorff 距离、骨架 |
| [3](#3-自回归-mesh) | 自回归 mesh | 量化和排序；朴素的 9 token；训练和条件；共享顶点和分块压缩；长序列；DPO；MeshAnything、DeepMesh 模型卡 |
| [4](#4-部件拆分) | 部件拆分 | 分割和生成两类任务；P3-SAM、X-Part 模型卡；其他工作 |
| [5](#5-uv-展开生成模型的特殊之处) | UV 展开 | 生成的 mesh 为什么难展开；SeamGPT、PartUV |
| [6](#6-自动绑定) | 自动绑定 | 骨架和蒙皮权重；从模板到自回归；ARMO 模型卡；蒙皮权重的几种做法 |
| [7](#7-一条完整的流水线hunyuan3d-studio) | 完整流水线 | Hunyuan3D Studio 的七个模块 |
| [8](#8-实验一个-mesh-要多少-token) | 实验 | 五种序列写法的 token 数；序列长度和上下文；量化位数 |
| [9–12](#9-系列回顾) | 系列回顾、总结、自检、要点回顾 | |

### 前置知识

- **mesh、Marching Cubes**：见[从场到 mesh 篇](/deep-learning/3dgen-mesh/)第 3.1 节和第 5 节。本文的自回归 mesh 正是为了替代 Marching Cubes 取出的稠密 mesh。
- **自回归生成、采样温度**：见 [LLM 基础篇](/deep-learning/llm-basics/)第 6 节。mesh 的 token 序列和文本的 token 序列在模型看来没有区别。
- **VQ-VAE**：见 [VAE 篇第 7 节](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent)，只在第 3.3 节用到。
- **DPO**：见 [SFT 和 DPO 篇第 7 节](/deep-learning/sft-dpo/#7-dpo-的推导)，第 3.6 节用到。
- **点云编码器、交叉注意力**（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）：见 [Vecset 篇](/deep-learning/3dgen-vecset/)第 4 节。
- **骨骼、蒙皮**：见[三维动画篇](/deep-learning/3d-animation/)第 3、4 节，第 6 节用到。
- **UV 展开**：见 [UV 和贴图篇](/deep-learning/uv-texture/)，第 5 节用到。

## 1. 背景

### 1.1 生成的 mesh 差在哪

[从场到 mesh 篇第 1.2 节](/deep-learning/3dgen-mesh/#12-什么样的-mesh-算好)列过一个好 mesh 的标准，那里只关心几何准不准。对一个要放进游戏或动画里的资产，还有几条几何之外的要求，生成模型现在的输出几乎都不满足：

| 要求 | 手工建模的资产 | 生成模型的输出（Marching Cubes 等） |
|---|---|---|
| 面数 | 和细节相称：平面几个面，曲面多一些；一个道具几百到几千面 | 处处一样密，几万到几十万面 |
| 布线 | 边沿着结构走（轮廓、折痕、关节处的环形边），以四边形为主 | 三角形的朝向和物体结构无关 |
| 部件 | 门、轮子、手臂是独立的部件，可以分开替换、分开动 | 一整块，部件之间焊死；被遮挡的内部没有几何 |
| UV | 少量有意义的图块，接缝藏在不显眼的地方 | 自动切成大量碎图块（见 [UV 和贴图篇第 8.2 节](/deep-learning/uv-texture/#82-展开投影lscm-和-xatlas)） |
| 骨骼 | 角色有骨架和蒙皮权重 | 没有 |

布线不是审美问题。四边形为主、沿着结构走的布线决定了：细分曲面能不能平滑地加细、关节弯曲时 mesh 会不会塌、UV 能不能切得干净、美术能不能用环形选择（loop select）一次选中一圈边去修改。

### 1.2 两种做法

**用传统工具补。** 减面（quadric decimation）、自动重拓扑（四边形重网格化）、xatlas 类的自动 UV、模板骨架嵌入。这些工具几十年来一直在用，速度快、结果稳定，但它们只看几何，不知道“这是一张桌子，桌腿是一个部件”，结果离手工建模有明显差距。

**用学习的模型做。** 从大量手工建模的资产里学“美术会怎样布线、怎样拆部件、怎样摆骨骼”。这些资产的数量比形状数据少得多（干净的、带骨骼的资产只有几万个），所以这一部分的模型普遍比形状生成模型小、能处理的复杂度也有限。本文讲的都是这一类。

一个共同的趋势是：几种任务都被写成了**序列生成**。mesh 的面是一个序列，接缝（见[UV 和贴图篇第 3.1 节](/deep-learning/uv-texture/#31-每个角一个-uv接缝和顶点拆分)）是一组线段的序列，骨架是一组关节的序列。写成序列以后，就能直接用 LLM 那套成熟的自回归 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）、采样和偏好优化方法。

### 1.3 模型卡

和前几篇一样，每个方法用一张“模型卡”总结：输入、三维表示、网络结构、训练数据、推理步骤、输出。没有逐项核对的数字会在卡后说明。

这一章不做推导，下面从符号约定开始。

## 2. 符号约定

| 符号 | 含义 |
|---|---|
| $$V \in \mathbb R^{n_v \times 3}$$，$$F$$ | mesh 的顶点坐标和三角形面（每个面是 3 个顶点的下标），$$n_v$$ 个顶点，$$n_f$$ 个面 |
| $$b$$，$$r = 2^b$$ | 量化位数和每个坐标轴的格子数（如 $$b = 9$$，$$r = 512$$） |
| $$\mathbf s = (s_1, \dots, s_L)$$ | mesh 写成的 token 序列，长度 $$L$$ |
| $$\rho = L / (9 n_f)$$ | 压缩率：序列长度和朴素写法（每个面 9 个 token）之比，越小越短 |
| $$\mathbf c$$ | 条件（点云、图像）编码出的特征 |
| $$P$$，$$Q$$ | 两个点集（从两个 mesh 表面上采样的点） |
| $$J \in \mathbb R^{k \times 3}$$，$$p(j)$$ | 骨架的 $$k$$ 个关节位置，关节 $$j$$ 的父关节 |
| $$w_{ij}$$ | 顶点 $$i$$ 对关节 $$j$$ 的蒙皮权重 |

本文比较 mesh 几何时用两个距离。**Chamfer 距离**是两个点集互相找最近点、取平均：

<span id="eq-1"></span>

$$
d_{\text{CD}}(P, Q) = \frac{1}{\lvert P \rvert} \sum_{\mathbf p \in P} \min_{\mathbf q \in Q} \lVert \mathbf p - \mathbf q \rVert + \frac{1}{\lvert Q \rvert} \sum_{\mathbf q \in Q} \min_{\mathbf p \in P} \lVert \mathbf p - \mathbf q \rVert \tag{1}
$$

（有的论文用距离的平方，数值不能跨论文比较。）**Hausdorff 距离**把平均换成最大值，衡量“最差的地方差多少”：

<span id="eq-2"></span>

$$
d_{\text{H}}(P, Q) = \max \Big\{ \max_{\mathbf p \in P} \min_{\mathbf q \in Q} \lVert \mathbf p - \mathbf q \rVert,\ \max_{\mathbf q \in Q} \min_{\mathbf p \in P} \lVert \mathbf p - \mathbf q \rVert \Big\} \tag{2}
$$

Chamfer 距离小说明整体贴合；Hausdorff 距离小说明没有漏掉的部件或多出来的碎片。自回归 mesh 常见的失败是漏掉一块，这种错误在 Chamfer 距离上只是平均里的一小部分，在 Hausdorff 距离上会很明显，所以两个指标都要看。

## 3. 自回归 mesh

自回归 mesh 的核心思路是把三维网格压缩成离散 token 序列，用 decoder-only Transformer（以点云为条件）自回归生成，再反量化解码回低面数、布线规整的美术风格网格：

<figure class="g3-fig">
<svg viewBox="0 0 820 270" role="img" aria-label="自回归 mesh 生成全流程：原始网格到量化、排序、压缩 token、Transformer 生成与解码">
  <defs>
    <marker id="ar-mesh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L10 5L0 10z" fill="#667085"/>
    </marker>
  </defs>

  <!-- Row 1 (Left -> Right): 1 -> 2 -> 3 -->
  <rect x="16" y="18" width="236" height="96" rx="8" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.4"/>
  <text x="134" y="42" text-anchor="middle" class="lab" stroke="none">1. 原始三角网格</text>
  <text x="134" y="62" text-anchor="middle" class="sm" stroke="none">顶点 V ∈ R^(n_v×3)，三角面 F</text>
  <text x="134" y="80" text-anchor="middle" class="sm" stroke="none">归一化到 [−0.5, 0.5]³ 立方体</text>
  <text x="134" y="98" text-anchor="middle" class="sm" stroke="none">（重拓扑时另采样条件点云 c）</text>

  <line x1="252" y1="66" x2="288" y2="66" stroke="#667085" stroke-width="1.5" marker-end="url(#ar-mesh)"/>

  <rect x="292" y="18" width="236" height="96" rx="8" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.4"/>
  <text x="410" y="42" text-anchor="middle" class="lab" stroke="none">2. 顶点坐标量化</text>
  <text x="410" y="62" text-anchor="middle" class="acc" stroke="none">b = 7–10 bit（r = 2^b 格）</text>
  <text x="410" y="80" text-anchor="middle" class="sm" stroke="none">q = ⌊(x + 0.5) · r⌋ ∈ [0, r − 1]</text>
  <text x="410" y="98" text-anchor="middle" class="sm" stroke="none">连续坐标 → 离散整数格点</text>

  <line x1="528" y1="66" x2="564" y2="66" stroke="#667085" stroke-width="1.5" marker-end="url(#ar-mesh)"/>

  <rect x="568" y="18" width="236" height="96" rx="8" fill="#f8ece0" stroke="#b5651d" stroke-width="1.4"/>
  <text x="686" y="42" text-anchor="middle" class="lab" stroke="none">3. 空间规范排序</text>
  <text x="686" y="62" text-anchor="middle" class="sm" stroke="none">顶点按 (z, y, x) 字典序排列</text>
  <text x="686" y="80" text-anchor="middle" class="sm" stroke="none">面内旋转使最小下标居首</text>
  <text x="686" y="98" text-anchor="middle" class="sm" stroke="none">保持法线朝向，自底向上生长</text>

  <!-- Connector 3 -> 4 -->
  <line x1="686" y1="114" x2="686" y2="152" stroke="#667085" stroke-width="1.5" marker-end="url(#ar-mesh)"/>

  <!-- Row 2 (Right -> Left): 4 -> 5 -> 6 -->
  <rect x="568" y="156" width="236" height="98" rx="8" fill="#f8ece0" stroke="#b5651d" stroke-width="1.4"/>
  <text x="686" y="180" text-anchor="middle" class="lab" stroke="none">4. 压缩 Token 序列</text>
  <text x="686" y="200" text-anchor="middle" style="font-size:11px;fill:#b5651d;font-weight:600" stroke="none">朴素 9 tok/面 → 压缩 2.3–4.5</text>
  <text x="686" y="220" text-anchor="middle" class="sm" stroke="none">MeshGPT(RVQ) / EdgeRunner(半边)</text>
  <text x="686" y="238" text-anchor="middle" class="sm" stroke="none">BPT / DeepMesh(分块 + 块坐标)</text>

  <line x1="568" y1="205" x2="532" y2="205" stroke="#667085" stroke-width="1.5" marker-end="url(#ar-mesh)"/>

  <rect x="292" y="156" width="236" height="98" rx="8" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.4"/>
  <text x="410" y="180" text-anchor="middle" class="lab" stroke="none">5. 自回归 Transformer 生成</text>
  <text x="410" y="200" text-anchor="middle" style="font-size:11px;fill:#6a4c93;font-weight:600" stroke="none">p_θ(s_t | s_&lt;t, c) 逐 token 采样</text>
  <text x="410" y="220" text-anchor="middle" class="sm" stroke="none">点云条件（前缀 / 交叉注意力）</text>
  <text x="410" y="238" text-anchor="middle" class="sm" stroke="none">Hourglass + 滑动窗口 + DPO</text>

  <line x1="292" y1="205" x2="256" y2="205" stroke="#667085" stroke-width="1.5" marker-end="url(#ar-mesh)"/>

  <rect x="16" y="156" width="236" height="98" rx="8" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.4"/>
  <text x="134" y="180" text-anchor="middle" class="lab" stroke="none">6. 解码回 Artist-Style Mesh</text>
  <text x="134" y="200" text-anchor="middle" style="font-size:11px;fill:#3f7a4f;font-weight:600" stroke="none">拓扑干净、低面数可用网格</text>
  <text x="134" y="220" text-anchor="middle" class="sm" stroke="none">解析块 / 边 token → 重建三角面</text>
  <text x="134" y="238" text-anchor="middle" class="sm" stroke="none">反量化 (q + 0.5)/r − 0.5 还原坐标</text>
</svg>
<figcaption>自回归 mesh 生成管线：上排完成从三角网格到量化与 (z, y, x) 规范排序的预处理；下排（自右向左）经序列压缩、条件 Transformer 自回归采样，最终解码并反量化为布线规整的 Artist-Style Mesh。</figcaption>
</figure>

### 3.1 把 mesh 写成序列

LLM 生成文本时，每一步从一个有限的词表里选一个 token。要用同样的方法生成 mesh，得先把 mesh 变成一个有限词表上的序列。这需要三步。

**第一步：量化。** 坐标是连续的实数，先把 mesh 缩放到 $$[-0.5, 0.5]^3$$ 的立方体里，再把每个坐标轴分成 $$r = 2^b$$ 个格子，坐标变成格子编号：

<span id="eq-3"></span>

$$
q = \Big\lfloor (x + 0.5)\, r \Big\rfloor \in \{0, 1, \dots, r - 1\} \tag{3}
$$

这样每个坐标是一个 $$r$$ 类的离散 token。量化带来两个问题：一是误差，最大是半个格子对角线 $$\sqrt 3 / (2r)$$；二是两个靠得很近的顶点会落进同一个格子，粘成一个点，它们之间的三角形就退化了。$$b$$ 越大越精确，但词表越大、每个 token 越难预测。PolyGen 用 8 bit，DeepMesh 用 9 bit（512），Meshtron 用 10 bit（1024）。第 8.4 节的实验给出了面数和需要的位数的关系。

**第二步：排序。** 一个 mesh 的顶点和面没有天然的顺序，同一个 mesh 可以写成无数个序列。如果训练数据里的顺序是随意的，模型就要学会所有顺序，这很浪费。所以要定一个固定的规则。MeshGPT 和 MeshAnything 的规则是 [[1]](#ref-1)：

1. 顶点按坐标 $$(z, y, x)$$ 从小到大排序（先比 $$z$$，相同再比 $$y$$，再比 $$x$$），也就是从下往上。
2. 每个面内部，把下标最小的顶点转到第一个（保持三个顶点的环绕方向，环绕方向决定了面的朝向）。
3. 面按三个下标从小到大排序。

结果是 mesh 从底部开始、一层一层往上“长”出来。这个顺序还有一个好处：生成到一半时，下半部分已经完整，模型看到的上下文是一个连贯的局部。

**第三步：写成 token。** 最直接的写法是每个面依次写出 3 个顶点、每个顶点写 3 个坐标，每个面 9 个 token，面与面之间不需要分隔符（固定每 9 个一组）。开头加一个 `<bos>`，结尾加 `<eos>`，模型生成到 `<eos>` 就停，所以面数是模型自己决定的。

这种写法的问题是长：一个顶点通常被 6 个面共用，在序列里会被重复写 6 次。800 个面就是 7200 个 token，8000 个面就是 7.2 万个 token。第 3.4 节讲怎样压缩。

归一、量化与规范排序的实现只有十几行（`code/3dgen/mesh_tokens.py`）：

```python
def normalise(V):
    V = V - 0.5 * (V.min(0) + V.max(0))
    return V / np.abs(V).max() * 0.5                     # 缩放到 [-0.5, 0.5]^3

def quantise(V, bits):                                   # 式 (3)：连续坐标 -> 离散格点
    r = 2 ** bits
    return np.clip(np.floor((V + 0.5) * r), 0, r - 1).astype(np.int64)

def sort_mesh(V, F):
    """顶点按 (z, y, x) 排序；每个面循环移位使最小下标居首（保持朝向）；面按三元组排序。"""
    order = np.lexsort((V[:, 0], V[:, 1], V[:, 2]))
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    F2 = rank[F]
    k = np.argmin(F2, axis=1)                            # 只做循环移位，不破坏环绕方向
    F2 = np.stack([F2[np.arange(len(F2)), (k + j) % 3] for j in range(3)], 1)
    F2 = F2[np.lexsort((F2[:, 2], F2[:, 1], F2[:, 0]))]
    return V[order], F2
```

| 步骤 / 公式 | 代码 |
|---|---|
| 缩放到 $$[-0.5, 0.5]^3$$ | `normalise(V)` |
| 式 (3)：$$q = \lfloor (x + 0.5) r \rfloor$$ | `quantise(V, bits)` |
| 顶点 $$(z, y, x)$$ 字典序 | `np.lexsort((V[:, 0], V[:, 1], V[:, 2]))` |
| 面内最小下标居首且保持朝向 | `k = np.argmin(F2, axis=1)`，按 `(k + j) % 3` 循环移位 |

### 3.2 训练和条件

模型是一个标准的 decoder-only（见[LLM 基础第 5.1 节](/deep-learning/llm-basics/#51-从编码器-解码器到只有解码器)） Transformer（和 GPT 相同的结构），训练目标就是下一个 token 的交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）：

<span id="eq-4"></span>

$$
\mathcal L = -\sum_{t=1}^{L} \log p_\theta\big(s_t \mid s_{<t},\, \mathbf c\big) \tag{4}
$$

条件 $$\mathbf c$$ 决定了这个模型用来做什么。早期的 PolyGen、MeshGPT 是无条件或者按类别生成，只能在 ShapeNet 的几个类别上生成小物体，实用价值有限。MeshAnything 的关键改变是**以点云为条件**：从一个已有的形状（扫描、Marching Cubes 的结果、前几篇讲的生成模型的输出）表面采样点云，模型的任务变成“给这个形状重新布线”，也就是一个学出来的**重拓扑器**。形状由前面的生成模型负责，布线由自回归模型负责，各做各擅长的事。这是现在的标准用法。

把点云特征送进 Transformer 有两种方式：

- **前缀**：把点云编码成固定数量的 token，放在 mesh 序列前面，和 mesh token 一起做自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）。MeshAnything 用这种方式。简单，但前缀占用上下文长度。
- **交叉注意力**：每一层 Transformer 加一个交叉注意力，Q 来自 mesh token，K、V 来自点云特征。DeepMesh、Meshtron、Hunyuan3D Studio 用这种方式。不占上下文，适合长序列。

推理时和 LLM 一样逐个采样 token，用 KV Cache（见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)）加速，用温度控制随机性（DeepMesh 用 0.5）。

### 3.3 早期的两种写法：PolyGen 和 MeshGPT

**PolyGen** [[5]](#ref-5) 把生成分成两个模型：先用一个 Transformer 生成全部顶点（按 $$(z, y, x)$$ 排好序，8 bit 量化），再用另一个 Transformer 生成面，面的每个位置用**指针网络**从已生成的顶点里选一个下标。这样每个顶点只写一次。缺点是面模型看到的是顶点下标而不是几何，而且两个模型分开训练，错误会累积。它能处理的规模是几百个顶点。

**MeshGPT** [[6]](#ref-6) 换了一个思路：先学一个面的“词表”。一个图神经网络编码每个面和它的邻居，得到每个面的特征；再用**残差向量量化**（residual VQ）把特征变成离散码：先用码本里最近的码向量近似特征，再对剩下的残差用第二个码本近似，如此重复几次，每次一个 token。这本质上是 [VQ-VAE](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent) 的多级版本。MeshGPT 每个面 6 个 token，比 9 个少，而且每个 token 带着邻域信息。之后一个 GPT 生成这些 token，解码器把它们还原成三角形。

MeshAnything [[1]](#ref-1) 沿用了 MeshGPT 的这套 VQ-VAE 写法（残差 VQ 深度 3，码本大小 8192），只是把条件换成点云，并加了一个**抗噪声的解码器**：在解码器的输入 token 上加 Gumbel 噪声微调，让它在 Transformer 生成的 token 不完美时也能解出合理的三角形。

学出来的码本后来被放弃了。原因是 VQ-VAE 自己有重建误差（坐标会偏），而且第二阶段的 Transformer 要预测的 token 含义是学出来的、不直观。之后的工作都回到了直接写坐标，转而在“怎样少写重复的顶点”上做文章。

### 3.4 压缩序列：共享顶点和分块

朴素写法里每个顶点被重复写约 6 次。压缩的思路有两类，第 8 节的实验分别测了它们的效果。

**思路一：相邻的面接力，只写新顶点。** 如果下一个面和上一个面共用一条边，它的 3 个顶点里有 2 个已经写过，只需要写 1 个新顶点（3 个坐标），再加一个 token 说明共用的是哪条边。走不下去时（周围的面都写过了），写一个“重新开始”的 token，再完整写一个面。MeshAnything V2 的 Adjacent Mesh Tokenization（AMT）[[7]](#ref-7) 和 EdgeRunner [[10]](#ref-10) 的半边遍历都属于这一类，序列长度约为朴素写法的一半（DeepMesh 报告的压缩率分别是 0.46 和 0.47 [[2]](#ref-2)）。

**思路二：按顶点分块，再缩短坐标。** BPT [[8]](#ref-8) 做了两件事：

- **分块（patchify）。** 选一个被最多“还没写过的面”共用的顶点当中心，写一次中心，再绕着中心把它周围的一圈邻居依次写出来。中心和相邻的两个邻居就构成一个面，所以一圈 $$k$$ 个面只需要写 $$1 + k$$（闭合时）或 $$2 + k$$（不闭合时）个顶点。这些面从此算写过了，再选下一个中心。图 1(a) 是这个过程在一个平面 mesh 上的结果。
- **块坐标（blocked）。** 把 $$r^3$$ 的格子再分成大块，每个顶点写成“在哪个大块、块内的偏移”两个 token，而不是 $$x, y, z$$ 三个 token。相邻顶点通常在同一个大块里，大块编号和上一个顶点相同时就省掉。这样一个顶点平均只要一个多 token，代价是词表变大（块编号和偏移各有几千到几万种）。

两件事加起来，BPT 的压缩率约 0.26，每个面约 2.3 个 token [[8]](#ref-8)。DeepMesh 在 BPT 的基础上把块坐标改成三级（更适合 512 的分辨率），压缩率 0.28 [[2]](#ref-2)，换来更高的坐标精度。

**手算一个例子。** 一个正六边形，中心一个顶点，周围 6 个顶点，6 个三角形。朴素写法 $$6 \times 9 = 54$$ 个 token。分块写法：一个分隔符，中心 1 个顶点，周围一圈闭合，写 7 个顶点（第一个在结尾再写一次表示闭合），共 8 个顶点 $$\times$$ 3 = 24 个坐标 token，加分隔符 25 个，压缩率 0.46。如果 7 个顶点都在同一个大块里，块坐标写法是 1 个分隔符 + 1 个块编号 + 8 个偏移 = 10 个 token，压缩率 0.19。

表面上越平坦、越规则，块坐标省得越多；稠密 mesh 的相邻顶点挨得近，几乎总在同一个大块里，省得最多（第 8.2 节）。

下面这段核心代码展示了 BPT 风格的分块遍历、块坐标压缩，以及对应的解码与反量化还原循环（编码部分见 `code/3dgen/mesh_tokens.py`）：

```python
def patches(F, n_v):
    """贪心选未覆盖度数最高的顶点作中心，沿其周围一圈未覆盖面串成 (centre, ring) 链。"""
    vf = [[] for _ in range(n_v)]
    for i, f in enumerate(F):
        for v in f:
            vf[v].append(i)
    alive = np.ones(len(F), bool); deg = np.array([len(x) for x in vf])
    out = []
    while alive.any():
        c = int(np.argmax(deg))
        fs = [i for i in vf[c] if alive[i]]
        opp = {}
        for i in fs:
            f = list(F[i]); k = f.index(c)
            opp[f[(k + 1) % 3]] = (f[(k + 2) % 3], i)    # 中心 c 的对边 (a, b)
        starts = set(opp) - {b for b, _ in opp.values()}
        used = set()
        def walk(a):
            chain = [a]
            while a in opp and opp[a][1] not in used:
                b, i = opp[a]; used.add(i); chain.append(b); a = b
            return chain
        for s in sorted(starts):                         # 开放扇形
            out.append((c, walk(s)))
        for a in sorted(opp):                            # 闭合扇形（无起点）
            if opp[a][1] not in used:
                out.append((c, walk(a)))
        for i in fs:
            alive[i] = False
            for v in F[i]:
                deg[v] -= 1
    return out

def block_tokens(seq, Vq, block):
    """每个顶点写成 (大块编号, 块内偏移)；与上一顶点同块时省去大块编号 token。"""
    toks, last = 0, None
    for v in seq:
        if v is None:                                    # 块分隔符或重开 token
            toks += 1; last = None; continue
        b = tuple(Vq[v] // block)
        if b != last:
            toks += 1; last = b
        toks += 1                                        # 块内偏移 token
    return toks

def decode_patches(patch_list, Vq, bits):
    """将 (centre, ring) 序列还原为三角面，并将离散格点反量化回 [-0.5, 0.5]^3。"""
    faces = []
    for c, ring in patch_list:
        for i in range(len(ring) - 1):
            faces.append((c, ring[i], ring[i + 1]))      # 中心与相邻两个环顶点构成一面
    V_hat = (Vq + 0.5) / (2 ** bits) - 0.5               # 取格点中心，误差 ≤ √3 / (2·2^b)
    return V_hat, np.asarray(faces, dtype=np.int64)
```

编码时，每个分块只写一次中心顶点和一圈环顶点，再用 `block_tokens` 把连续落入同一大块的顶点合并块编号；解码时，只需把 `ring` 中相邻顶点与中心 `c` 配对恢复三角面，再按 `(q + 0.5) / 2**bits - 0.5` 反量化回三维坐标（对应 `code/3dgen/mesh_tokens.py` 中 `quant_stats` 与 `check` 的校验逻辑）。

### 3.5 长序列：hourglass 和截断训练

即使压缩到每面 2.5 个 token，一个 3 万面的 mesh 仍然是 7.5 万个 token，远超一般的上下文长度。Meshtron [[9]](#ref-9) 提出了两个办法，DeepMesh 和 Hunyuan3D Studio 都沿用了：

**Hourglass Transformer。** 序列是有结构的：每 3 个坐标 token 是一个顶点，每 3 个顶点是一个面（朴素写法下）。hourglass 结构在中间几层把相邻的若干个 token 合并成一个（比如 3 个合成一个），在更短的序列上做注意力，最后再展开回原长度。大部分计算发生在短序列上，速度和显存都省。

**截断训练和滑动窗口推理。** 训练时不喂整个 mesh，而是随机截取一段固定长度的窗口（比如 9k token，DeepMesh 的设置）。推理时用同样长度的滑动窗口：生成超过窗口长度后，丢掉最早的部分，只看最近的一段继续生成。条件点云通过交叉注意力每一步都看得到，所以模型虽然忘了前面写过的面，仍然知道整体形状。这是长篇写作“只记得最近几页、但手里有大纲”的做法。代价是远处的一致性没有保证，偶尔会在已经写过的地方重复生成。

### 3.6 偏好优化：DPO

一个只用交叉熵训练的自回归 mesh 模型，常见的失败有：面不封闭留了洞、漏掉一个部件、面片交叉、生成到一半就开始重复。这些失败在逐 token 的损失上很难体现：一个“漏掉桌腿”的序列，每个 token 单独看都很合理。

这和 LLM 的情况一样，所以解决办法也一样：用[偏好优化](/deep-learning/sft-dpo/#7-dpo-的推导)。对同一个输入生成多个候选，标出哪个好、哪个差，组成偏好对，再用 DPO 提高好的、降低差的相对于参考模型的对数概率。

**DeepMesh 的偏好对** [[2]](#ref-2)：对每个点云生成两个 mesh。如果两个和输入的 Chamfer 距离都超过阈值，说明都不对，丢掉这一对；如果一个几何上失败了，另一个获胜；如果两个几何都合格，再请志愿者按美观（布线是否规整）挑一个。一共 5000 对。DPO 学习率 1e-5，训练 10 个 epoch。效果在表 1 里：加了 DPO 以后 Chamfer 距离从 0.1001 降到 0.0884，Hausdorff 距离从 0.1861 降到 0.1708。

**Hunyuan3D Studio 的 Masked DPO** [[3]](#ref-3)：每个点云生成 8 个候选，用三个自动指标打分（边界边比例 BER，衡量洞的多少；拓扑分数 TS；Hausdorff 距离 HD），不需要人工标注。从名字看，“Masked”应该是让 DPO 的损失只作用在序列的一部分 token 上（一个 mesh 往往大部分是好的，只有一小段出了问题），但这一节来自摘要式阅读，具体怎样选 mask 没有核对。

### 3.7 MeshAnything

MeshAnything [[1]](#ref-1) 是第一个把自回归 mesh 当作“重拓扑器”的工作，结构和数据都比较简单，适合作为理解后续工作的起点。

**数据。** Objaverse（见[三维生成全景篇第 7.1 节](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗)）和 ShapeNet 里面数不超过 800 的 mesh，再人工去掉质量差的，剩下 5.1 万个 Objaverse 和 5 千个 ShapeNet 的 mesh，10% 留作测试。训练时在线做缩放、平移、旋转。一个容易忽略的细节：如果条件点云直接从这些干净的 mesh 上采样，推理时输入的却是生成模型输出的粗糙形状，两者分布不同。所以训练时先把 mesh 转成 SDF（见[从场到 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)）、再用 Marching Cubes 取出表面、再采样点云，故意让训练时的输入也是粗糙的。

**点云编码。** 从形状表面采样 4096 个带法线的点，用一个预训练的点云编码器编成 257 个 token（256 个形状 token 加 1 个头 token），线性映射到 Transformer 的维度，作为前缀。

**结果。** 在 41 位用户、1230 次比较的用户研究里，MeshAnything 在形状和拓扑两项上分别有 63.2% 和 60.7% 的选择率（MeshGPT 24.1% 和 28.2%，PolyGen 12.7% 和 11.1%）。和 Marching Cubes 比，形状上 44.6% 对 38.1%，拓扑上 83.6% 对 10.2%：几何精度差不多，布线明显更好。面数从 Marching Cubes 的十几万降到几百 [[1]](#ref-1)。

| 模型卡 | MeshAnything |
|---|---|
| **输入** | 一个已有形状（任何来源）表面采样的 4096 个带法线的点 |
| **三维表示** | 三角形 mesh，按 $$(z, y, x)$$ 排序；每个面用 VQ-VAE 编成 3 级残差 VQ 的 token（码本 8192） |
| **网络结构** | VQ-VAE 的编码器和解码器是 BERT 式的 Transformer；生成器是 OPT-350M（decoder-only）；点云编码器输出 257 个 token 作前缀 |
| **训练数据** | 5.1 万个 Objaverse + 5 千个 ShapeNet 的 mesh，面数不超过 800；输入点云从“SDF 再 Marching Cubes”后的粗糙表面采样 |
| **训练** | 交叉熵；VQ-VAE 8 张 A100 训练 12 小时，Transformer 8 张 A100 训练 4 天；解码器用 Gumbel 噪声微调以抗噪声 |
| **推理步骤** | 采样点云 → 编码成前缀 → 自回归生成面 token 到 `<eos>` → VQ 解码器还原三角形 → 合并重复顶点 |
| **输出** | 不超过 800 个面的三角形 mesh |

MeshAnything 的局限很明确：800 个面只够简单的道具；生成不稳定，同一个输入多采几次，有的会漏掉部件。论文也承认它“不如重建式的提取方法稳定” [[1]](#ref-1)。

### 3.8 DeepMesh

DeepMesh [[2]](#ref-2) 把规模推到了 3 万面，代表了 2025 年这条路线的水平。它在三个方面放大：tokenization 更紧凑、模型和数据更大、加上 DPO。

**Tokenization。** 沿用 BPT 的分块，顶点量化到 512，坐标分成三级块来写，相邻顶点相同的块编号合并。压缩率 0.28（BPT 是 0.26，但 BPT 的分辨率更低）。

**数据。** ShapeNetV2、ABO、HSSD、Objaverse、Objaverse-XL 加一部分授权数据，从约 80 万个 mesh 筛到约 50 万个，平均 8000 个面。筛选按几何和外观质量打分（这部分的具体规则来自摘要式阅读）。增强只用 0°、90°、180°、270° 的旋转，因为美术建模通常和坐标轴对齐，任意角度的旋转会破坏这种规律。

**结果。** 在 TRELLIS 生成的 100 个测试 mesh 上（每个采 1024 个点算距离）[[2]](#ref-2)：

| 方法 | Chamfer 距离 ↓ | Hausdorff 距离 ↓ | 用户偏好 |
|---|---|---|---|
| MeshAnything V2 | 0.1249 | 0.2991 | 10% |
| BPT | 0.1425 | 0.2796 | 19% |
| DeepMesh（无 DPO） | 0.1001 | 0.1861 | 34% |
| DeepMesh（有 DPO） | **0.0884** | **0.1708** | **37%** |

表 1：DeepMesh 论文的主要对比。测试 mesh 都是生成模型的输出，所以这个表衡量的正是“重拓扑器”的用法。

| 模型卡 | DeepMesh |
|---|---|
| **输入** | 一个已有形状表面采样的点云（约 2 万个点中取 16384 个） |
| **三维表示** | 三角形 mesh；BPT 式分块，512 量化，三级块坐标；压缩率约 0.28 |
| **网络结构** | 自回归 Transformer，每层有自注意力和对点云特征的交叉注意力；hourglass 结构；点云编码器是一个和主模型一起训练的 Perceiver（基于 Michelangelo）；两个规模：约 5 亿和 11 亿参数 |
| **训练数据** | 约 50 万个 mesh，平均 8000 面，来自 ShapeNetV2、ABO、HSSD、Objaverse、Objaverse-XL 和授权数据；只做 90° 倍数的旋转增强 |
| **训练** | 预训练在 128 张 A800 上 4 天，学习率从 1e-4 余弦降到 1e-5；截断窗口训练（9k token）和按长度均衡的批次；再用 5000 个偏好对做 DPO |
| **推理步骤** | 采样点云 → 编码 → 滑动窗口自回归生成，温度 0.5 → 解码块坐标 → 拼出三角形 |
| **输出** | 最多约 3 万个面的三角形 mesh |

几处要注意：两个模型的层数、宽度和 hourglass 的缩短倍数来自摘要式阅读，卡里没有写；生成一个 3 万面以上的 mesh 要 10 分钟以上（同样来自摘要式阅读，没有核对）。自回归 mesh 的速度问题一直存在：每个 token 一次前向，几万个 token 就是几万次。

### 3.9 小结：这条路线现在在哪

| 方法 | 写法 | 每面 token | 面数上限 | 条件 |
|---|---|---|---|---|
| PolyGen | 顶点 + 指针面 | — | 几百个顶点 | 无条件、类别、图像 |
| MeshGPT | 残差 VQ | 6 | 约 800 | 无条件、类别 |
| MeshAnything | 残差 VQ（3 级） | 约 3 | 800 | 点云 |
| MeshAnything V2 | 相邻面接力（AMT） | 约 4.1 | 1600 | 点云 |
| BPT | 分块 + 块坐标 | 约 2.3 | 8000 以上 | 点云、图像 |
| Meshtron | 朴素 9 token，hourglass + 滑动窗口 | 9 | 6.4 万 | 点云 |
| DeepMesh | 分块 + 三级块坐标，DPO | 约 2.5 | 3 万 | 点云 |

表 2：自回归 mesh 的几个代表工作。每面 token 数由论文报告的压缩率乘以 9 换算，MeshAnything 的“约 3”由残差 VQ 深度推算。

几点观察：

- **现在的用法都是重拓扑。** 形状交给前几篇的生成模型，自回归模型只负责重新布线。纯靠自回归模型从图像生成形状，几何精度比不过 vecset（见[Vecset 篇第 3.3 节](/deep-learning/3dgen-vecset/#33-去掉坐标交叉注意力)）和稀疏体素。
- **面数上限一直在涨**，靠的是 tokenization 的压缩和长序列训练，而不是更长的上下文。
- **可靠性仍然是最大问题。** 一个 token 出错，后面的面都可能歪掉。DPO 有帮助，但 37% 的用户偏好也说明结果远没有到“总是能用”。
- **还是三角形。** 美术建模以四边形为主。腾讯的产品版 Hunyuan3D-PolyGen 1.5 号称能直接生成四边形面，但没有发表论文。

## 4. 部件拆分

### 4.1 两类任务

“把模型拆成部件”实际上是两个不同难度的任务：

- **部件分割**：给 mesh 的每个面（或每个点）一个部件标签。只是把已有的表面分组，不产生新的几何。
- **部件生成（或补全）**：把每个部件变成一个独立的、完整的形状。难点在于被遮挡的部分：椅子的坐垫和靠背在交界处是焊死的，坐垫被靠背挡住的那一截在原来的 mesh 里根本不存在。拆开以后，坐垫要有完整的边缘，这块几何必须“想象”出来。

分割可以用较小的模型从标注数据或二维分割模型里学；生成要在第 3、4 篇的形状生成模型上做，每个部件一组 latent。实际的流水线通常两步都要：先分割，告诉生成模型有哪些部件、各在哪里，再逐个生成完整的部件。

部件之所以难，还有一个原因是**“部件”没有统一的定义**。一辆车可以拆成车身和四个轮子，也可以拆到车门、车窗、后视镜。不同的数据集标注粒度不同，所以模型通常设计成**可提示**的：用户点一个点，或者画一个框，模型返回包含它的那个部件。这借鉴了二维的 SAM（Segment Anything）：一个点可以对应多个粒度（门把手、车门、整辆车），模型同时输出几个候选和各自的置信度。

### 4.2 P3-SAM：点提示的三维分割

Hunyuan3D Studio 的分割模块 P3-SAM [[3]](#ref-3) 就是三维版的 SAM。

- **骨干**：PointTransformerV3，一种在点云上做局部注意力的网络，输出每个点的特征。
- **提示**：一个三维点。网络把提示点的特征和所有点的特征结合，用三个掩码头输出三个粒度的分割，再用一个 IoU 头预测每个掩码的质量，取分数最高的。
- **自动全物体分割**：不需要用户点。用最远点采样（见[Vecset 篇第 4.3 节](/deep-learning/3dgen-vecset/#43-编码器谁当查询)）在表面上撒一批提示点，每个点得到一个掩码，再用非极大值抑制（NMS）去掉高度重叠的掩码，剩下的就是部件，最后把点上的标签投回 mesh 的面。
- **数据**：论文称用了约 370 万个带自动生成部件掩码的 mesh。

### 4.3 X-Part：按框生成完整部件

X-Part [[14]](#ref-14) 接在分割后面，负责生成每个部件的完整几何。它用每个部件的包围盒（bbox）作为提示，告诉生成模型这个部件在哪里、有多大，再结合点级的语义特征，在 Hunyuan3D 的形状 latent 空间里为每个部件生成一个形状。被遮挡的内部会被补全，所以拆开后的部件各自是完整的。

在 Hunyuan3D Studio 的报告里，部件生成的对比是 [[3]](#ref-3)：

| 方法 | Chamfer 距离 ↓ | F-score@0.1 ↑ | F-score@0.5 ↑ |
|---|---|---|---|
| HoloPart | 0.26 | 0.59 | 0.43 |
| OmniPart | 0.23 | 0.63 | 0.46 |
| PartField | 0.17 | 0.68 | 0.57 |
| X-Part | **0.11** | **0.80** | **0.71** |

表 3：部件生成的对比（来自摘要式阅读，没有核对原表，也没有核对两个 F-score 的阈值含义）。F-score 是在一个距离阈值下，预测点和真值点互相“找得到”的比例的调和平均，越大越好。

| 模型卡 | Hunyuan3D Studio 的部件模块（P3-SAM + X-Part） |
|---|---|
| **输入** | 一个完整的 mesh（通常是 Hunyuan3D 生成的） |
| **三维表示** | 分割：点云上的每点标签，再投到 mesh 的面；生成：每个部件一个 Hunyuan3D 形状 latent |
| **网络结构** | P3-SAM：PointTransformerV3 骨干、三个掩码头、一个 IoU 头；X-Part：以 bbox 和点级语义特征为条件的形状生成模型 |
| **训练数据** | P3-SAM 约 370 万个自动标注部件掩码的 mesh；X-Part 的数据未读到 |
| **推理步骤** | 最远点采样撒提示点 → 每点一个掩码 → NMS 合并 → 每个部件取 bbox → X-Part 逐个生成完整部件 |
| **输出** | 若干个独立的、补全了被遮挡部分的部件 mesh |

### 4.4 其他工作（简要）

- **PartField**：学一个三维的特征场，同一部件里的点特征相近，再用聚类在不同粒度上切分。不需要部件类别的定义。
- **HoloPart**：先用现有方法分割，再对每个分割出来的不完整部件做“补全”（amodal completion，补出看不到的部分）。
- **OmniPart**：先用一个自回归模型规划各部件的 bbox，再在 TRELLIS 的结构化 latent（见[稀疏体素篇](/deep-learning/3dgen-sparse/)）里生成各部件。
- **PartCrafter**：从图像直接生成多部件的形状，每个部件一组 vecset latent，注意力分部件内和部件间两层。

这几项工作只读了摘要或综述笔记 [[14]](#ref-14)。

## 5. UV 展开：生成模型的特殊之处

UV 展开的基础（Jacobian、LSCM、接缝、图块、打包、烘焙）见 [UV 和贴图篇](/deep-learning/uv-texture/)。这里只补充针对生成模型输出的两点。

**生成的 mesh 为什么难展开。** [UV 和贴图篇第 8.2 节](/deep-learning/uv-texture/#82-展开投影lscm-和-xatlas)的实验显示，同一个形状加上一点法向噪声，xatlas 的图块数就从 6 个变成 226 个：传统的展开算法按局部曲率决定在哪里切，生成模型的表面有大量小起伏，到处都是“值得切”的地方。另外，生成的 mesh 是一整块，算法不知道哪里是部件的边界（那才是美术会放接缝的地方）。

**两种学习的做法。**

- **先拆部件，再在每个部件里展开**：PartUV 用 PartField 的部件分解指导切分，每个部件内部再用传统方法展开，图块数明显减少（见 [UV 和贴图篇第 4.5 节](/deep-learning/uv-texture/#45-生成的-mesh-为什么难展开)）。
- **直接预测接缝**：SeamGPT [[15]](#ref-15) 把接缝写成一串有序的三维线段，用一个以点云为条件的自回归 Transformer 逐段生成，和自回归 mesh 是同一套思路。Hunyuan3D Studio 的 UV 模块就是它 [[3]](#ref-3)。一个值得注意的细节：SeamGPT 训练时刻意去掉了 AI 生成的 mesh，只用美术手工切的接缝作为监督。

## 6. 自动绑定

### 6.1 绑定要输出什么

给一个角色“绑定”（rigging），要输出两样东西（详细定义见[三维动画篇](/deep-learning/3d-animation/)第 3、4 节）：

1. **骨架**：$$k$$ 个关节的位置 $$J$$ 和它们的父子关系 $$p(j)$$，组成一棵树。
2. **蒙皮权重**：每个顶点 $$i$$ 对每个关节 $$j$$ 的权重 $$w_{ij} \ge 0$$，$$\sum_j w_{ij} = 1$$。动画时用[线性混合蒙皮](/deep-learning/3d-animation/#42-公式和推导)把关节的运动传给顶点。

骨架难在**结构**：不同物体的关节数和拓扑完全不同（人有四肢，蛇只有一条链，章鱼有八条），而且同一个物体的骨架也没有唯一的答案。蒙皮权重难在**平滑和分区**：权重要在关节附近平滑过渡，又不能让手指的权重“漏”到相邻的手指上。

### 6.2 从模板到学习

- **模板嵌入**：Pinocchio [[16]](#ref-16) 准备一个人形骨架模板，把它“塞”进 mesh 里（优化关节位置让它们落在 mesh 的中轴附近），权重用热扩散算。只能处理和模板拓扑相同的角色。
- **图神经网络预测**：RigNet [[11]](#ref-11) 在 mesh 上用图神经网络预测关节位置（每个顶点投票、聚类）、骨骼连接（在候选关节之间求最小生成树）和蒙皮权重。不需要模板，但数据只有几千个角色，泛化有限。
- **把骨架写成序列**：和自回归 mesh 一样，把骨架的关节按一定顺序写成 token，用自回归 Transformer 生成。骨架的关节数是可变的，序列刚好能表示；不同物体的拓扑也都能写成序列。MagicArticulate [[12]](#ref-12)、UniRig [[13]](#ref-13)、RigAnything 和下面的 ARMO 都是这一类，区别主要在排序方式（深度优先、广度优先、按坐标）和数据集。

### 6.3 ARMO

ARMO [[4]](#ref-4) 的特点是用一个“自回归自编码器（见[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)）”把骨架压成固定大小的 latent，再用扩散模型从点云生成这个 latent。

**骨架的写法。** 关节坐标归一化到 $$[-1, 1]$$。每个关节写成 6 个 token：自己的 $$x, y, z$$ 和父关节的 $$x, y, z$$（根关节只有 3 个）。$$k$$ 个关节约 $$6k$$ 个 token。这种写法的好处是每条骨头（关节和父关节的连线）在序列里是一个完整的单元，解码时不需要再推断父子关系：把每 6 个 token 拆成两个点，用最近邻把父关节的坐标匹配到已有的关节上，就得到一棵树。

**结构。**

1. **骨架编码器**：可学习的查询向量通过交叉注意力读取关节坐标（加了频率编码），得到一个固定大小的 latent $$L$$。
2. **自回归解码器**：以 $$L$$ 为条件，从 `<bos>` 开始逐个生成骨架 token，交叉熵训练。
3. **条件生成**：从 mesh 表面采 1024 个点，用一个预训练的点云编码器编码，再用一个 DDPM（见[扩散模型原理第 1.1 节](/deep-learning/diffusion-study/#11-扩散模型在做什么)）扩散模型从点云特征生成 latent $$L$$（MSE 损失），最后交给自回归解码器生成骨架。

为什么不直接让自回归模型以点云为条件？ARMO 的消融显示：只用扩散（直接生成关节）IoU 56.68%，只用自回归 62.37%，两者结合 70.68%。扩散模型擅长生成连续的 latent，自回归擅长输出长度可变的结构，各取所长。

**蒙皮。** ARMO 不学蒙皮权重，用的是传统的 Geodesic Voxel Binding（GVB）：把 mesh 体素化，沿体素内部的测地距离（而不是直线距离，避免权重穿过空气“漏”到另一条腿上）计算每个顶点到每根骨头的距离，再转成权重。

**数据：OmniRig。** 7.9 万个带骨架的 mesh，来自 ModelResource（2354 个）、从 Objaverse-XL 的 800 多万个物体里筛出的约 30 万个候选（过滤后保留约 7.6 万个）、1100 个网上免费的资产。分 8 个类别，骨架有 2 到 100 个关节。训练时在线做随机的关节形变（用真值蒙皮权重把 mesh 摆成新的姿态），让模型不只见过 T-pose。

**结果** [[4]](#ref-4)：

| 方法 | IoU ↑ | 关节到关节 CD ↓ | 关节到骨头 CD ↓ | 骨头到骨头 CD ↓ |
|---|---|---|---|---|
| Pinocchio | 36.47% | 8.45% | 7.55% | 6.78% |
| RigNet | 61.35% | 6.44% | 5.85% | 5.06% |
| ARMO | **70.68%** | **3.88%** | **3.15%** | **2.95%** |

表 4：ARMO 在 OmniRig 测试集上的结果。IoU 衡量预测的关节和真值关节在一定距离内能匹配上的比例；CD 是关节或骨头之间的 Chamfer 距离（相对于物体大小的百分比）。论文只和 Pinocchio、RigNet 比，没有和同期的 MagicArticulate、UniRig 比。

| 模型卡 | ARMO |
|---|---|
| **输入** | 一个 mesh（静止姿态），表面采样 1024 个点 |
| **三维表示** | 骨架：每个关节和父关节的坐标，6 个 token；中间用一个固定大小的骨架 latent |
| **网络结构** | 骨架编码器（可学习查询的交叉注意力，频率编码）；自回归解码器；DDPM 扩散模型把点云特征映射到骨架 latent |
| **训练数据** | OmniRig：79,499 个带骨架的 mesh，8 个类别，2–100 个关节；在线随机关节形变增强；8 张 A100 约 1 天 |
| **推理步骤** | 采样点云 → 编码 → 扩散生成骨架 latent → 自回归解码骨架 token → 最近邻匹配出树 → GVB 算蒙皮权重 |
| **输出** | 骨架（关节和父子关系）；蒙皮权重由传统方法得到 |

论文自己列出的局限：关节的密度是固定的（细节多的地方不会自动多放关节）；长序列的整体一致性不强。

### 6.4 蒙皮权重的几种做法

| 做法 | 代表 | 优点 | 缺点 |
|---|---|---|---|
| 几何方法 | 热扩散（Pinocchio）、测地体素（GVB）、有界双调和权重 | 不需要数据，稳定 | 只看几何，不知道“这是肘部，应该怎样弯” |
| 回归 | RigNet、UniRig | 学到美术的习惯 | 输出要满足非负、和为 1、稀疏，需要专门的处理 |
| 生成 | MagicArticulate（扩散模型生成权重） | 能表示“多种合理的权重” | 慢，结果有随机性 |

几何方法的细节见[三维动画篇第 5 节](/deep-learning/3d-animation/#5-蒙皮权重从哪里来)。现在的学习方法在干净的、美术建的 mesh 上效果不错，在生成模型输出的粗糙 mesh 上明显变差（MagicArticulate 自己承认这一点），这正是第 3 节的重拓扑要先做的原因：**重拓扑、拆部件、展 UV、绑定是有先后顺序的**，前一步的质量决定后一步能不能做。

## 7. 一条完整的流水线：Hunyuan3D Studio

Hunyuan3D Studio [[3]](#ref-3) 是腾讯把前几篇和本文讲的模块串起来的一条流水线，目标是“游戏可用的资产”。它的价值不在某个单独的模型，而在于展示了每一步交给下一步什么。

| 模块 | 输入 → 输出 | 做法 | 本系列对应的位置 |
|---|---|---|---|
| ① 可控的概念图 | 文字或参考图 → 一张干净的正面图 | Qwen-Image-Edit 加 LoRA 做风格化（“改成某种风格的 3D 模型，白底”）；FLUX.1-dev 做姿态标准化（把角色摆成 A-pose） | [三维生成全景篇](/deep-learning/3dgen-overview/)的图生 3D 输入 |
| ② 几何生成 | 图 → 稠密 mesh | Hunyuan3D 2.1/2.5：vecset VAE 加 21 层、带 MoE 的 DiT，流匹配训练；DINOv2 编码图像；可加 bbox 和多视角图条件 | [Vecset 篇](/deep-learning/3dgen-vecset/) |
| ③ 部件拆分 | 稠密 mesh → 完整的部件 | P3-SAM 分割 + X-Part 生成 | 第 4 节 |
| ④ 多边形生成 | 部件 → 低面数、布线规整的 mesh | 点云 Perceiver 编码 + hourglass 自回归 Transformer，分块和块坐标 tokenization；预训练用 4k 面的片段；Masked DPO 后训练 | 第 3 节 |
| ⑤ 语义 UV | 低面数 mesh → UV | SeamGPT 预测接缝，按材质和 texel 密度分组 | 第 5 节，[UV 和贴图篇](/deep-learning/uv-texture/) |
| ⑥ 贴图 | mesh + UV → PBR 贴图 | 多视角材质扩散，支持用自然语言编辑 | [多视角贴图篇](/deep-learning/3dgen-texture-mv/)、[PBR 材质篇](/deep-learning/3dgen-pbr/) |
| ⑦ 绑定和动画 | 带贴图的 mesh → 骨架、权重、动画 | 预测关节和骨骼层级，计算蒙皮权重 | 第 6 节 |

表 5：Hunyuan3D Studio 的七个模块。①② 读了正文；③④⑤ 来自摘要式阅读；⑥⑦ 只读了总览里的一句话，具体模型没有读。

几个值得注意的设计：

- **先拆部件再重拓扑。** ④ 在每个部件上分别运行。部件比整个物体简单，面数少，正好落在自回归模型能处理的范围内；部件之间的接缝也自然成为 UV 接缝和动画的分界。
- **概念图先标准化。** ① 把角色摆成 A-pose，是为了让 ⑦ 的绑定更容易：绑定模型的训练数据大多是 T-pose 或 A-pose。
- **报告里没有整条流水线的定量评价。** 每个模块各有自己的指标（有些模块，比如多边形生成，只给了定性的图），“最后得到的资产有多少能直接用”没有数字。

| 模型卡 | Hunyuan3D Studio |
|---|---|
| **输入** | 文字描述或一张参考图 |
| **三维表示** | 各阶段不同：图像 → vecset latent → 稠密 mesh → 部件 latent → 低面数三角形 mesh（token 序列）→ UV 和 PBR 贴图 → 骨架 |
| **网络结构** | 七个独立的模型（见表 5），没有端到端训练 |
| **训练数据** | 各模块分别训练；论文给出的只有 P3-SAM 的约 370 万个 mesh，其他未读到 |
| **推理步骤** | ① → ② → ③ → ④ → ⑤ → ⑥ → ⑦，每步的输出可以由用户检查和修改 |
| **输出** | 分部件、低面数、带 UV 和 PBR 贴图、带骨架的资产 |

## 8. 实验：一个 mesh 要多少 token

### 8.1 设置

代码在 `code/3dgen/mesh_tokens.py`，只依赖 NumPy、trimesh 和 fast-simplification，运行约 4 秒。

**mesh。** 一个由 8 个长方体拼成的椅子（96 个面，代表手工建模的低面数道具），以及一个光滑的、不规则的“团块”形状：先细分成 8.2 万面（代表 Marching Cubes 取出的稠密 mesh），再用二次误差减面减到 500、2000、8000、3 万面。所有 mesh 先缩放到 $$[-0.5, 0.5]^3$$，按第 3.1 节的规则排序。

**五种写法**（第 3.4 节）：

| 写法 | 规则 |
|---|---|
| 朴素 | 每个面 3 个顶点 × 3 个坐标 = 9 个 token |
| 相邻面接力 | 贪心地走到和上一个面共边的面：1 个 token 说明共用哪条边，3 个 token 写新顶点；走不下去时 1 个“重新开始” token 加 9 个 token |
| 分块 | 每次选被最多未写面共用的顶点当中心，写中心和绕它的一圈邻居，每个顶点 3 个 token，每块 1 个分隔符 |
| 接力 + 块坐标 | 同“接力”，但每个顶点写成（块编号，块内偏移）；块编号和上一个顶点相同时省掉 |
| 分块 + 块坐标 | 同“分块”，顶点用块坐标 |

坐标 9 bit（512 格），块边长 32 格（每个轴 16 块）。这些是论文写法的简化版本：规则只有上表这些，每种写法都能无歧义地解码（`check` 验证了分块恰好覆盖每个面一次）。所以数字反映的是机制，不是论文的精确值。

### 8.2 每个面要多少 token

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-assets/tokens.png" alt="分块遍历示意、五种写法每个面的 token 数、序列长度和面数的关系">
<figcaption>图 1：(a) 在一个平面 mesh 上按“中心顶点加一圈邻居”分块，每种颜色是一块，黑点是中心；(b) 同一个 mesh 的五种写法每个面需要的 token 数；(c) 序列长度随面数的增长，虚线是 DeepMesh 的 9k 训练窗口。</figcaption>
</figure>

| mesh | 面数 | 朴素 | 接力 | 分块 | 接力 + 块坐标 | 分块 + 块坐标 |
|---|---|---|---|---|---|---|
| 椅子（8 个长方体） | 96 | 9 | 5.00 | 4.75 | 3.27 | **2.75** |
| 团块 500 面 | 500 | 9 | 4.47 | 4.72 | 3.25 | **3.17** |
| 团块 2k 面 | 2,000 | 9 | 4.51 | 4.51 | 3.08 | **2.74** |
| 团块 8k 面 | 8,000 | 9 | 4.51 | 4.55 | 2.76 | **2.45** |
| 团块 3 万面 | 30,000 | 9 | 4.47 | 4.59 | 2.53 | **2.23** |
| 稠密团块 | 81,920 | 9 | 4.04 | 4.22 | 2.18 | **1.89** |

表 6：每个面需要的 token 数（压缩率 $$\rho$$ = 表中数字 / 9）。

三点结论：

1. **共享顶点把序列砍掉一半。** 只靠“少写重复的顶点”（接力或分块），每面从 9 个降到 4.5 个左右，压缩率约 0.5，和 MeshAnything V2、EdgeRunner 报告的 0.46、0.47 一致。接力和分块在这一步上差不多：分块每个顶点只写一次中心，但每块要一个分隔符，一圈不闭合时还要多写一个顶点。
2. **真正把序列压到 0.3 以下的是块坐标。** 分块加块坐标在 2k 到 3 万面上是每面 2.2–2.7 个 token，压缩率 0.25–0.30，和 BPT 的 0.26、DeepMesh 的 0.28 一致。分块比接力更适合块坐标：一块里的顶点都围着同一个中心，几乎总在同一个大块里，块编号能省掉的更多。
3. **面越密，块坐标省得越多。** 面数从 500 增加到 8.2 万，分块加块坐标从 3.17 降到 1.89：相邻顶点越近，越可能在同一个大块里。这意味着块坐标对“美术风格的低面数 mesh”帮助反而最小，椅子的 96 个面是 2.75。

### 8.3 序列长度和上下文

图 1(c) 是对数坐标下的序列长度。几个对照：

- MeshAnything 的 800 面上限，用朴素写法是 7200 个 token；用分块加块坐标约 2500 个。
- 3 万面用分块加块坐标约 6.7 万个 token，是 DeepMesh 9k 训练窗口的 7 倍多。所以生成一个 3 万面的 mesh，模型在任何时刻都只“记得”最近七分之一左右的面，这就是滑动窗口（第 3.5 节）必不可少、而远处的一致性没有保证的原因。
- 9k 的窗口在分块加块坐标下大约能装下 3300 个面。DeepMesh 训练数据平均 8000 面，Hunyuan3D Studio 的预训练用 4k 面的片段，都和这个量级相符。

### 8.4 量化需要多少位

把 mesh 量化到 $$b$$ 位，统计最大误差、合并到同一格的顶点比例和因此退化的面的比例：

| mesh | 位数 $$b$$ | 最大误差 | 被合并的顶点 | 退化的面 |
|---|---|---|---|---|
| 500 面 | 6 | 0.0123 | 0% | 0% |
| 500 面 | 7 | 0.0061 | 0% | 0% |
| 2k 面 | 6 | 0.0130 | 1.7% | 1.7% |
| 2k 面 | 7 | 0.0062 | 0% | 0% |
| 8k 面 | 6 | 0.0130 | 12.2% | 11.8% |
| 8k 面 | 7 | 0.0066 | 1.2% | 1.2% |
| 8k 面 | 8 | 0.0033 | 0.2% | 0.2% |
| 8k 面 | 9 | 0.0016 | 0% | 0% |

表 7：量化位数和面数（物体缩放到边长 1 的立方体）。最大误差约等于理论上限 $$\sqrt 3 / (2 \cdot 2^b)$$。

面越多，三角形越小，相邻顶点越近，需要的位数越多：500 面 6 位就够，8000 面要 9 位才没有退化的面。这解释了为什么面数上限提高时，量化也从 PolyGen 的 8 位提高到 DeepMesh 的 9 位、Meshtron 的 10 位；也解释了块坐标为什么重要：位数增加时，朴素写法的词表只是变大，块坐标则让每个顶点的 token 数基本不变。

### 8.5 代码检查

`python mesh_tokens.py check` 验证四件事：一个正六边形扇形被分成恰好一块、中心是中心顶点、一圈写 7 个顶点；在一个 320 面的封闭 mesh 上，所有块覆盖的面数之和等于面数（每个面恰好写一次）；接力写法的 token 数等于 $$4 \times$$（共边的面）$$+ 10 \times$$（重新开始次数）；量化误差不超过半个格子的对角线。

### 8.6 局限

- 只统计了序列长度，没有训练模型。序列短不等于好学：块坐标的词表大得多，每个 token 更难预测。
- 测试的形状是光滑的团块和长方体拼成的椅子，不是真实的美术资产。真实资产有更多细长的面和不规则的布线，压缩率会有差别。
- 五种写法是简化版：没有实现 EdgeRunner 的半边遍历规则、BPT 处理多块交界的细节和 DeepMesh 的三级块坐标。

## 9. 系列回顾

六篇文章合起来，是一个“从一张图到一个能放进游戏里的资产”的完整过程：

| 篇 | 回答的问题 | 核心表示或方法 |
|---|---|---|
| [第 1 篇：全景](/deep-learning/3dgen-overview/) | 三维生成有哪几条路线，各自为什么出现 | SDS、多视角扩散、前馈重建、原生 3D latent |
| [第 2 篇：mesh 和场](/deep-learning/3dgen-mesh/) | 训练数据怎样准备，生成的场怎样变回 mesh | SDF、UDF、Marching Cubes、Dual Contouring、FlexiCubes |
| [第 3 篇：Vecset](/deep-learning/3dgen-vecset/) | 怎样把形状压成 latent 再生成 | 点云交叉注意力编码，DiT 生成 |
| [第 4 篇：稀疏体素](/deep-learning/3dgen-sparse/) | 怎样在高分辨率下保留结构 | 稀疏卷积，由粗到细两阶段 |
| [UV 和贴图](/deep-learning/uv-texture/) | 贴图怎样贴在表面上，怎样编辑 | UV 展开、打包、烘焙 |
| [第 5 篇上：多视角贴图](/deep-learning/3dgen-texture-mv/) | 怎样给形状生成贴图 | 几何条件的多视角扩散，反投影 |
| [第 5 篇下：PBR 材质](/deep-learning/3dgen-pbr/) | 贴图里怎样不带光照 | 金属度-粗糙度材质，多视角材质扩散 |
| 第 6 篇：可用资产（本文） | 怎样让资产能编辑、能动 | 自回归 mesh、部件、自动绑定 |

形状和贴图这两步已经相当成熟，开源模型的结果在很多场景下可以直接用。本文这一步还明显落后：面数上限、生成的可靠性、绑定在粗糙 mesh 上的效果，都还有很大的提升空间。这也是这一方向近两年工作最多的地方。

## 10. 总结

| 步骤 | 做法 | 解决什么 | 留下什么问题 |
|---|---|---|---|
| mesh 的序列化 | 量化、按 $$(z, y, x)$$ 排序、每面 9 个 token | 能用 GPT 式模型生成 mesh | 序列长，每个顶点重复约 6 次 |
| 序列压缩 | 共享顶点（接力或分块）+ 块坐标 | 每面 2–3 个 token，面数上限到几万 | 词表变大；对低面数 mesh 省得少 |
| 长序列 | hourglass、截断训练、滑动窗口 | 3 万到 6 万面 | 远处的一致性；生成慢 |
| 条件 | 点云（前缀或交叉注意力） | 当重拓扑器用，形状交给前面的模型 | 依赖输入形状的质量 |
| 偏好优化 | DPO（Chamfer 阈值 + 人工；或自动指标） | 减少洞、漏部件 | 用户偏好仍不到四成 |
| 部件 | 点提示分割（P3-SAM）+ 按框生成完整部件（X-Part） | 可编辑、可单独动的部件；被遮挡处补全 | 部件的粒度没有统一定义 |
| UV | 按部件展开（PartUV）或预测接缝（SeamGPT） | 图块少、接缝在合理位置 | 生成的 mesh 表面噪声 |
| 绑定 | 骨架写成序列自回归生成（ARMO 等）+ 几何或学习的蒙皮权重 | 不依赖模板、多类别 | 粗糙 mesh 上效果差；数据少 |

## 11. 自检

1. 列出生成模型输出的 mesh 在“能用”上的四个主要问题。为什么布线不只是审美问题？
2. 把 mesh 写成 token 序列需要哪三步？为什么要固定排序规则？MeshGPT 和 MeshAnything 用的是什么规则？
3. 量化位数 $$b$$ 太小会有什么问题？面数增加时为什么需要更多位？
4. 自回归 mesh 模型以点云为条件时，它实际上在做什么任务？为什么这是现在的标准用法？
5. 点云特征送进 Transformer 有哪两种方式？各有什么优缺点？
6. MeshGPT 和 MeshAnything 用残差 VQ 写每个面，后来的工作为什么放弃了它？
7. “相邻面接力”和“分块”各怎样减少 token？为什么两者都只能把压缩率降到 0.5 左右？
8. 块坐标为什么能进一步缩短序列？它在什么样的 mesh 上省得最多？
9. 一个 3 万面的 mesh 用 9k 的窗口生成，会有什么问题？Meshtron 用什么办法训练和推理？
10. 为什么交叉熵训练不能防止“漏掉一条桌腿”？DeepMesh 的偏好对是怎样构造的？
11. Chamfer 距离和 Hausdorff 距离分别对什么样的错误敏感？
12. 部件分割和部件生成有什么区别？为什么部件模型通常设计成可提示的？
13. 为什么生成的 mesh 用传统方法展开 UV 会碎成很多图块？有哪两种学习的做法？
14. ARMO 怎样把骨架写成序列？为什么它把扩散和自回归结合起来？它的蒙皮权重从哪里来？
15. Hunyuan3D Studio 为什么先拆部件再做多边形生成？

<details markdown="1">
<summary>参考答案</summary>

1. 面太多且处处一样密、布线和结构无关；一整块没有部件；UV 碎；没有骨骼。布线决定细分曲面是否平滑、关节弯曲时是否塌陷、UV 能否切干净、美术能否用环形选择修改（第 1.1 节）。
2. 量化、排序、写成 token。一个 mesh 可以写成无数个序列，顺序随意时模型要学会所有顺序。规则：顶点按 $$(z, y, x)$$ 排序；每个面把最小下标转到第一个（保持环绕方向）；面按下标排序（第 3.1 节）。
3. 误差大（最大是半个格子的对角线）；靠得近的顶点落进同一个格子，面退化。面越多三角形越小，相邻顶点越近，需要更细的格子：8000 面 6 位时约 12% 的面退化，9 位才没有（第 3.1、8.4 节）。
4. 重拓扑：给一个已有的形状重新布线。形状交给几何精度更高的 vecset、稀疏体素模型，自回归模型只负责它擅长的布线（第 3.2 节）。
5. 前缀（点云 token 放在 mesh 序列前面，简单但占上下文，MeshAnything）；交叉注意力（每层加交叉注意力，不占上下文，适合长序列，DeepMesh 等）（第 3.2 节）。
6. VQ-VAE 有重建误差，坐标会偏；token 的含义是学出来的，不直观；要分两阶段训练。之后的工作回到直接写坐标，在少写重复顶点上压缩（第 3.3 节）。
7. 接力：和上一个面共边时只写新顶点加一个边的 token。分块：写一个中心和绕它的一圈邻居，每个新面约一个新顶点。两者都把“每面 3 个顶点”降到“每面约 1 个顶点”，但每个顶点仍要 3 个坐标 token，加上边 token 或分隔符，每面约 4.5 个 token（第 3.4、8.2 节）。
8. 每个顶点写成（块编号，块内偏移）两个 token，相邻顶点通常在同一个块里，块编号可以省掉，一个顶点平均一个多 token。mesh 越密、相邻顶点越近，省得越多；低面数 mesh 省得最少（第 3.4、8.2 节）。
9. 6.7 万个 token 是窗口的 7 倍多，模型只看得到最近的一段，远处的一致性没有保证，可能重复生成。Meshtron：训练时随机截取固定长度的窗口；推理用滑动窗口；条件点云每一步通过交叉注意力都看得到；加 hourglass 结构降低计算（第 3.5、8.3 节）。
10. 漏掉桌腿的序列里每个 token 单独看都合理，逐 token 的损失不惩罚整体的缺失。DeepMesh：每个点云生成两个 mesh，都超过 Chamfer 阈值就丢掉；一个几何失败则另一个胜；都合格时人工按美观选；共 5000 对（第 3.6 节）。
11. Chamfer 是平均的最近点距离，对整体的偏差敏感；Hausdorff 是最大的最近点距离，对漏掉的部件、多出的碎片敏感（第 2 节）。
12. 分割只给已有表面分组；生成要把每个部件变成完整的形状，补出被遮挡的部分。“部件”的粒度没有统一定义，一个点可以属于把手、车门或整辆车，所以让用户用点或框指定，模型给出几个粒度的候选（第 4.1 节）。
13. 传统算法按局部曲率决定在哪切，生成的表面到处是小起伏；也不知道部件边界。做法：先拆部件再在每个部件里展开（PartUV）；直接自回归地预测接缝（SeamGPT）（第 5 节）。
14. 每个关节写成自己和父关节的坐标，共 6 个 token，解码时用最近邻匹配出树。扩散擅长生成连续的 latent，自回归擅长长度可变的结构；消融里两者结合的 IoU 70.68%，单用扩散 56.68%，单用自回归 62.37%。蒙皮权重用传统的 Geodesic Voxel Binding（第 6.3 节）。
15. 部件比整个物体简单、面数少，落在自回归模型能处理的范围内；部件边界也自然成为 UV 接缝和动画的分界（第 7 节）。

</details>

## 12. 要点回顾

- **生成的 mesh 离“能用”还差几步**：重拓扑（面数和布线）、部件拆分、UV、绑定，而且有先后顺序，前一步的质量决定后一步。
- **自回归 mesh = 量化 + 固定排序 + token 序列 + GPT**。现在的标准用法是以点云为条件的重拓扑器。
- **序列压缩分两步**：共享顶点（接力或分块）把每面 9 个 token 降到约 4.5 个；块坐标再降到 2–3 个。BPT 0.26、DeepMesh 0.28 的压缩率主要来自块坐标。
- **长序列靠训练技巧，不靠更长的上下文**：hourglass、截断窗口训练、滑动窗口推理（Meshtron）。
- **DPO 对 mesh 和对文本一样有效**：DeepMesh 用 Chamfer 阈值加人工偏好构造 5000 对，Chamfer 和 Hausdorff 距离都下降。
- **部件**：点提示的三维 SAM（P3-SAM）分割，按框生成完整部件（X-Part）。
- **绑定**：骨架写成序列自回归生成（ARMO、MagicArticulate、UniRig），蒙皮权重用几何方法或学习的模型；在粗糙 mesh 上效果仍差。

**易错点**

- 排序时不能把每个面的三个下标直接从小到大排：那会改变环绕方向，面的朝向就反了。应该把最小的下标**转**到第一个。
- 不同论文的 Chamfer 距离定义不同（距离或距离平方、采样点数、归一化方式），数值不能跨论文比较。
- “压缩率 0.28”指序列长度是朴素写法（每面 9 个 token）的 0.28 倍，即每面约 2.5 个 token，不是“压缩掉 28%”。
- 自回归 mesh 模型的面数上限是“能生成的最多面数”，不是“生成的 mesh 会有这么多面”；面数由模型自己决定，生成到 `<eos>` 为止。
- 块坐标对稠密 mesh 省得最多，对低面数的美术 mesh 省得最少（第 8.2 节）。
- ARMO 输出的只有骨架，蒙皮权重是传统方法算的；看绑定论文时要分清哪部分是学出来的。
