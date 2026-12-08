---
date: 2026-12-02 11:00:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [3D Generation, 3D]
keywords: >-
  3D generation, mesh extraction, isosurface extraction, training data, watertight mesh, manifold, signed distance function, SDF, truncated SDF, TSDF, unsigned distance function, UDF, occupancy, point cloud, sparse voxel, generalized winding number, flood fill, ray parity, double-layer surface, surface sampling, near-surface sampling, sharp edge sampling, Dora, voxelization, separating axis theorem, Marching Squares, Marching Cubes, Lewiner, Marching Cubes 33, Dual Contouring, Hermite data, quadratic error function, QEF, Surface Nets, Dual Marching Cubes, Marching Tetrahedra, DMTet, FlexiCubes, differentiable isosurface, MeshUDF, open surface, Sparc3D, Sparcubes, SparseFlex, TRELLIS, TRELLIS.2, O-Voxel, Flexible Dual Grid, Faithful Contouring, FaithC, Hunyuan3D, TripoSG, CLAY, 3DShape2VecSet, Direct3D-S2, hierarchical volume decoding.
summary: >-
  三维生成系列的第 2 篇，讲几何这一侧的“进”和“出”：原始 mesh 怎样变成生成模型能训练的数据（封闭化、表面点和查询点的采样、棱边采样、体素化），模型输出的场或稀疏体素又怎样变回 mesh（Marching Cubes、Dual Contouring 和 QEF、DMTet、FlexiCubes），开放曲面和 UDF 为什么麻烦，1024³ 以上的分辨率怎样用稀疏结构做（Sparcubes、O-Voxel、Faithful Contouring），以及 Hunyuan3D、TripoSG、TRELLIS、TRELLIS.2 实际怎样取出 mesh。附一个只用 NumPy 的 Marching Cubes 与 Dual Contouring 对比实验。
layout: note
title: "从 mesh 到训练数据，再从场回到 mesh"
description: "Post 2 of the 3D generation series: how raw meshes become training data for 3D generative models (watertighting, surface / near-surface / uniform sampling, sharp-edge sampling, voxelization) and how fields or sparse voxels become meshes again (Marching Cubes, Dual Contouring with QEF, DMTet, FlexiCubes), open surfaces and UDFs, high-resolution sparse extraction (Sparcubes, O-Voxel, Faithful Contouring), how Hunyuan3D, TripoSG, TRELLIS and TRELLIS.2 get their meshes, and a NumPy Marching Cubes vs Dual Contouring experiment."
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

# 从 mesh 到训练数据，再从场回到 mesh

一个三维生成模型的几何部分，两头都连着 mesh：训练时，输入是艺术家做的、从网上收集来的 mesh；推理时，用户最后拿到的也要是 mesh。但中间的模型几乎从不直接处理 mesh。它看到的是从 mesh 上采样出来的点，学习的是一个“场”（空间中每个点离表面多远、在不在物体里面），或者一组挂在稀疏体素上的特征；生成结束后，再从场或体素里把表面“取”出来，变回三角形。

这是“三维生成”系列的第 2 篇，专门讲这一进一出。进的一侧是**训练数据准备**：网上的 mesh 大多不封闭、有自相交、正反面混乱，怎样把它们变成有明确内外的形状，再采样出表面点、查询点和体素。出的一侧是**表面提取**：Marching Cubes 怎样从网格上的数值得到三角形，Dual Contouring 为什么能保留棱角，可微的 DMTet 和 FlexiCubes 怎样让 mesh 参与训练，开放曲面为什么麻烦，分辨率到 1024³ 以上时怎样只在表面附近计算。最后对照几个主流模型（Hunyuan3D、TripoSG、TRELLIS、TRELLIS.2），看它们实际是怎样做这两步的。后面讲 Vecset 路线和稀疏体素路线的两篇都直接建立在本文上。

## 参考资料

本文主要参考 Marching Cubes [[1]](#ref-1)、Dual Contouring [[2]](#ref-2)、FlexiCubes [[4]](#ref-4) 和 Sparc3D [[7]](#ref-7) 的方法部分，以及 TRELLIS.2 [[9]](#ref-9) 里 O-Voxel 的定义；各模型的数据处理流程参考它们论文的数据和实现部分，数字都对照论文正文核对过。正文中用 [n] 标注具体出处，只在一处提到的论文直接在正文里给出链接。

- <a id="ref-1"></a>**[1] Marching Cubes**：William E. Lorensen, Harvey E. Cline. *Marching Cubes: A High Resolution 3D Surface Construction Algorithm*. SIGGRAPH 1987. [DOI:10.1145/37402.37422](https://doi.org/10.1145/37402.37422)。经典算法，查表得到每个格子里的三角形。
- <a id="ref-2"></a>**[2] Dual Contouring**：Tao Ju, Frank Losasso, Scott Schaefer, Joe Warren. *Dual Contouring of Hermite Data*. SIGGRAPH 2002. [DOI:10.1145/566654.566586](https://doi.org/10.1145/566654.566586)。用交点和法线（Hermite 数据）解一个二次误差函数放顶点，能保留棱角。
- <a id="ref-3"></a>**[3] DMTet**：Tianchang Shen, Jun Gao, Kangxue Yin, Ming-Yu Liu, Sanja Fidler. *Deep Marching Tetrahedra: a Hybrid Representation for High-Resolution 3D Shape Synthesis*. NeurIPS 2021. [arXiv:2111.04276](https://arxiv.org/abs/2111.04276)。可形变的四面体网格加 Marching Tetrahedra，可微地得到 mesh。
- <a id="ref-4"></a>**[4] FlexiCubes**：Tianchang Shen, Jacob Munkberg, Jon Hasselgren et al. *Flexible Isosurface Extraction for Gradient-Based Mesh Optimization*. ACM TOG (SIGGRAPH) 2023. [arXiv:2308.05371](https://arxiv.org/abs/2308.05371)。在 Dual Marching Cubes 上加可学习的权重，InstantMesh 和 TRELLIS 的 mesh 解码器都用它。
- <a id="ref-5"></a>**[5] Dora**：Rui Chen, Jianfeng Zhang, Yixun Liang et al. *Dora: Sampling and Benchmarking for 3D Shape Variational Auto-Encoders*. CVPR 2025. [arXiv:2412.17808](https://arxiv.org/abs/2412.17808)。棱边采样（SES）和双路交叉注意力。
- <a id="ref-6"></a>**[6] TripoSG**：Yangguang Li, Zi-Xin Zou, Zexiang Liu et al. *TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models*. 2025. [arXiv:2502.06608](https://arxiv.org/abs/2502.06608)。数据处理流程（UDF 封闭化）和 TSDF 输出的 vecset VAE。
- <a id="ref-7"></a>**[7] Sparc3D**：Zhihao Li, Yufei Wang, Heliang Zheng et al. *Sparc3D: Sparse Representation and Construction for High-Resolution 3D Shapes Modeling*. NeurIPS 2025. [arXiv:2505.14521](https://arxiv.org/abs/2505.14521)。对“UDF 减偏移再做 MC”的批评，以及 1024³ 的稀疏封闭化 Sparcubes。
- <a id="ref-8"></a>**[8] TRELLIS**：Jianfeng Xiang et al. *Structured 3D Latents for Scalable and Versatile 3D Generation*. CVPR 2025. [arXiv:2412.01506](https://arxiv.org/abs/2412.01506)。稀疏体素上的结构化 latent，mesh 解码器输出 FlexiCubes 参数。
- <a id="ref-9"></a>**[9] TRELLIS.2**：Jianfeng Xiang et al. *Native and Compact Structured Latents for 3D Generation*. CVPR 2026. [arXiv:2512.14692](https://arxiv.org/abs/2512.14692)。O-Voxel 和 Flexible Dual Grid：不经过任何场、直接从 mesh 得到的稀疏体素表示。
- <a id="ref-10"></a>**[10] Faithful Contouring**：Yihao Luo et al. *Faithful Contouring: Near-Lossless 3D Voxel Representation Free from Iso-surface*. 2025. [arXiv:2511.04029](https://arxiv.org/abs/2511.04029)。同样不经过等值面，分辨率到 2048³。
- <a id="ref-11"></a>**[11] Hunyuan3D 2.0**：Tencent Hunyuan3D Team. *Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation*. 2025. [arXiv:2501.12202](https://arxiv.org/abs/2501.12202)，[代码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)。重要性采样的 vecset VAE、SDF 解码和 Marching Cubes。
- <a id="ref-12"></a>**[12] 3DShape2VecSet**：Biao Zhang, Jiapeng Tang, Matthias Nießner, Peter Wonka. *3DShape2VecSet: A 3D Shape Representation for Neural Fields and Generative Diffusion Models*. ACM TOG (SIGGRAPH) 2023. [arXiv:2301.11445](https://arxiv.org/abs/2301.11445)。vecset 的原始论文，训练数据的组织方式（表面点云输入、空间查询点监督）由它确立。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 生成模型为什么不直接输出 mesh；什么样的 mesh 算好；从数据到 mesh 的完整管线；本文的两个难点 |
| [2](#2-符号约定) | 符号约定 | 网格、场、交点、法线、QEF 的记号；SDF 内负外正 |
| [3](#3-三维形状的几种表示) | 形状的几种表示 | mesh、点云、occupancy、SDF / TSDF、UDF、稀疏体素；对比表；手算一个立方体的 SDF |
| [4](#4-训练数据准备) | 训练数据准备 | 原始数据的问题；内外判定和封闭化；UDF 减偏移的双层问题；表面采样、查询点、棱边采样；体素化 |
| [5](#5-从场到-meshmarching-cubes-和-dual-contouring) | 从场到 mesh | Marching Squares / Cubes 和歧义；为什么磨圆棱角；Dual Contouring 和 QEF；可微提取：DMTet、FlexiCubes |
| [6](#6-开放曲面和-udf) | 开放曲面和 UDF | 为什么 SDF 表示不了开放曲面；UDF 的零点没有符号变化；直接从 UDF 取面 |
| [7](#7-高分辨率的稀疏提取) | 高分辨率的稀疏提取 | 稠密网格的代价；由粗到细的查询；Sparcubes、SparseFlex、O-Voxel、Faithful Contouring |
| [8](#8-主流模型怎样得到-mesh) | 主流模型怎样得到 mesh | Hunyuan3D、TripoSG、TRELLIS、TRELLIS.2 的数据和提取；后处理；对比表 |
| [9](#9-实验marching-cubes-和-dual-contouring) | 实验 | 只用 NumPy 的二维、三维 Dual Contouring；立方体和球上和 Marching Cubes 对比；UDF 双层和薄片；代码检查 |
| [10–12](#10-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **三维表示和相机**：点云、mesh、体素、隐式表示的概况见[三维基础篇第 7 节](/deep-learning/3d-basics/#7-三维场景的几种表示)。本文第 3 节把其中和几何有关的几种展开。
- **体素和三线性插值**：网格上存数值、查询时在 8 个角点之间插值，见[Triplane 篇第 3.1 节](/deep-learning/triplane/#31-三线性插值)；稀疏体素和八叉树见[Triplane 篇第 10.2 节](/deep-learning/triplane/#102-稀疏体素和八叉树)。
- **哈希网格和 Triplane**：用特征网格加小 MLP 表示一个场，见[Triplane 篇](/deep-learning/triplane/)。本文里的“场”可以由这些结构表示，也可以由 vecset 的交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）解码器给出。
- **NeRF 和体渲染**：NeRF 学的是密度场，不是 SDF；两者的区别见第 3.4 节。体渲染见 [NeRF 篇第 4 节](/deep-learning/nerf/#4-体渲染)。
- **三维生成全景**：原生 3D latent、vecset、稀疏体素、FlexiCubes 在全景里的位置，见[三维生成全景第 6 节](/deep-learning/3dgen-overview/#6-为什么转向原生-3d-latent)。
- **最小二乘**：Dual Contouring 的顶点由一个小的线性最小二乘问题给出，用到正规方程 $$A^\top A v = A^\top b$$ 和岭回归式的正则化（见[神经网络基础第 3.3.2 节](/deep-learning/nn-basics/#332-正则化l2-与-l1)里 L2 正则的思路）。

## 1. 背景

本节介绍后文用到的基础知识和基本概念：生成模型为什么不直接输出 mesh，一个“好”的 mesh 要满足什么，从网上的原始模型到最后交付的 mesh 中间经过哪些步骤，以及这些步骤的难点在哪里。这一章不做推导。

### 1.1 为什么不直接生成 mesh

三角形 mesh 是图形学的标准格式：一组顶点坐标，加一张“哪三个顶点组成一个面”的表。它渲染快、存储小、所有三维软件都认识。但对神经网络来说，它是一种很不方便的输出：

- **大小不定。** 一个杯子可能几百个面，一辆车可能几十万个面。网络的输出通常是固定形状的张量。
- **离散的连接关系。** “哪三个点连成一个面”是一个组合结构，没有自然的连续参数化，很难用梯度去学。把面写成 token 序列让模型逐个生成（[本系列第 6 篇](/deep-learning/3dgen-assets/)的自回归 mesh）是一种办法，但序列很长，目前主要用来生成面数少的 mesh。
- **同一个形状有无数种 mesh。** 一个立方体可以用 12 个三角形表示，也可以用 1 万个；顶点和面的顺序可以任意打乱。用 mesh 当监督信号，两个几何上一样的 mesh 之间的“距离”很难定义。

所以主流的做法是绕开 mesh：网络学习一个**场**（field），即一个定义在整个空间上的函数 $$f(x)$$，比如“点 $$x$$ 到表面的有向距离”；表面就是这个函数等于某个值的地方（等值面，isosurface）。场是连续的、大小固定的（无论物体多复杂，它都是同一个函数），两个形状的差别可以直接用场的差别衡量。最后需要 mesh 时，再在一个网格上计算场的值，用一个**表面提取**算法把等值面变成三角形。

这就带来了两个本文要回答的问题：训练数据从 mesh 来，怎样从 mesh 得到场的“正确答案”？推理时得到场以后，怎样又快又准地变回 mesh？

### 1.2 什么样的 mesh 算好

先说清楚目标。下面这些性质，有的是“能用”的硬性要求，有的是“好用”的加分项。

- **封闭（watertight）。** 表面没有洞，把空间分成明确的“里面”和“外面”。只有封闭的形状才有定义良好的体积和内外，SDF 才有意义，3D 打印、物理仿真、布尔运算也都要求它。
- **流形（manifold）。** 局部看每一处都像一小块平面：每条边恰好被两个面共享（封闭时），每个顶点周围的面连成一圈。三个面共用一条边、两个物体只在一个点上接触，都是**非流形**（non-manifold），很多几何算法（减面、UV 展开、细分）在这种地方会出错。
- **朝向一致。** 每个面的法线都指向外面。网上的模型里正反面混乱很常见，渲染时开了背面剔除就会出现“透明”的面。
- **没有自相交。** 面和面之间不互相穿插。
- **保留尖锐特征。** 机械零件、家具、建筑的棱角是直的；被磨圆的棱角一眼就能看出来。
- **三角形质量和面数。** 没有细长的“针状”三角形，面数和细节相称。这一项通常交给后处理（重拓扑、减面，见[本系列第 6 篇](/deep-learning/3dgen-assets/)），本文只关心几何本身。

要注意的是，**封闭不是所有资产都满足的**。衣服、树叶、纸张、旗帜在建模时就是一层没有厚度的面（开放曲面，open surface）；很多游戏资产的内部还有看不见的结构。如果训练时一律把它们“封闭化”，衣服会变成有厚度的“夹层”，内部结构会丢失。怎样表示开放曲面是第 6 节和第 7 节的一个主题。

### 1.3 从原始模型到交付的 mesh

下图是一个原生 3D latent 生成模型（见[全景篇第 6 节](/deep-learning/3dgen-overview/#6-为什么转向原生-3d-latent)）在几何这一侧的完整管线。上面一行是训练数据的准备，下面一行是推理时从生成结果得到 mesh。

<figure class="g3-fig">
<svg viewBox="0 0 820 300" role="img" aria-label="训练数据准备和推理时表面提取的管线：原始 mesh 经过清洗和封闭化，采样出表面点、查询点和体素，训练 VAE 和生成模型；推理时生成 latent，解码成场或稀疏体素，提取出 mesh 再做后处理">
  <defs><marker id="m1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="10" y="20" class="lab">训练数据准备（第 4 节）</text>
  <rect x="10" y="32" width="120" height="62" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="70" y="56" text-anchor="middle">原始 mesh</text><text x="70" y="74" text-anchor="middle" class="sm">有洞、正反面乱</text>
  <rect x="160" y="32" width="130" height="62" rx="6" fill="#fff4ed" stroke="#f9c9a8"/>
  <text x="225" y="56" text-anchor="middle">清洗、归一化</text><text x="225" y="74" text-anchor="middle" class="sm">封闭化或保留开放面</text>
  <rect x="320" y="32" width="150" height="62" rx="6" fill="#fff4ed" stroke="#f9c9a8"/>
  <text x="395" y="52" text-anchor="middle">采样</text><text x="395" y="68" text-anchor="middle" class="sm">表面点 + 法线、棱边点</text><text x="395" y="83" text-anchor="middle" class="sm">查询点 + SDF 标签、体素</text>
  <rect x="500" y="32" width="140" height="62" rx="6" fill="#eef4fb" stroke="#9bbbe0"/>
  <text x="570" y="56" text-anchor="middle">VAE</text><text x="570" y="74" text-anchor="middle" class="sm">点云 → latent → 场</text>
  <rect x="670" y="32" width="140" height="62" rx="6" fill="#eef4fb" stroke="#9bbbe0"/>
  <text x="740" y="56" text-anchor="middle">生成模型</text><text x="740" y="74" text-anchor="middle" class="sm">在 latent 上做 flow</text>
  <path d="M130 63 L158 63" stroke="#475467" marker-end="url(#m1)"/>
  <path d="M290 63 L318 63" stroke="#475467" marker-end="url(#m1)"/>
  <path d="M470 63 L498 63" stroke="#475467" marker-end="url(#m1)"/>
  <path d="M640 63 L668 63" stroke="#475467" marker-end="url(#m1)"/>
  <text x="10" y="150" class="lab">推理时得到 mesh（第 5–8 节）</text>
  <rect x="10" y="162" width="140" height="62" rx="6" fill="#eef4fb" stroke="#9bbbe0"/>
  <text x="80" y="186" text-anchor="middle">生成 latent</text><text x="80" y="204" text-anchor="middle" class="sm">图像或文本为条件</text>
  <rect x="180" y="162" width="160" height="62" rx="6" fill="#eef4fb" stroke="#9bbbe0"/>
  <text x="260" y="182" text-anchor="middle">VAE 解码</text><text x="260" y="198" text-anchor="middle" class="sm">网格点上的 SDF / occupancy</text><text x="260" y="213" text-anchor="middle" class="sm">或稀疏体素上的参数</text>
  <rect x="370" y="162" width="160" height="62" rx="6" fill="#ecfdf3" stroke="#a6f4c5"/>
  <text x="450" y="182" text-anchor="middle">表面提取</text><text x="450" y="198" text-anchor="middle" class="sm">MC、Dual Contouring</text><text x="450" y="213" text-anchor="middle" class="sm">FlexiCubes、O-Voxel</text>
  <rect x="560" y="162" width="120" height="62" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="620" y="186" text-anchor="middle">后处理</text><text x="620" y="204" text-anchor="middle" class="sm">去碎片、补洞、减面</text>
  <rect x="710" y="162" width="100" height="62" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="760" y="186" text-anchor="middle">mesh</text><text x="760" y="204" text-anchor="middle" class="sm">再去贴图</text>
  <path d="M150 193 L178 193" stroke="#475467" marker-end="url(#m1)"/>
  <path d="M340 193 L368 193" stroke="#475467" marker-end="url(#m1)"/>
  <path d="M530 193 L558 193" stroke="#475467" marker-end="url(#m1)"/>
  <path d="M680 193 L708 193" stroke="#475467" marker-end="url(#m1)"/>
  <text x="10" y="262" class="sm">训练时 VAE 的监督信号（查询点上的 SDF、体素的参数）来自上面一行的采样；推理时同一个 VAE 解码器给出下面一行的场。</text>
  <text x="10" y="280" class="sm">数据端怎样定义“正确的场”，决定了提取端最好能得到什么：数据里被磨圆或加厚的地方，模型学到的也是磨圆或加厚的。</text>
</svg>
<figcaption>图 1：几何这一侧的管线。上面一行是训练数据准备，下面一行是推理时从生成结果得到 mesh。绿色的表面提取是第 5–7 节的内容，橙色的数据准备是第 4 节的内容。</figcaption>
</figure>

两行通过 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）连在一起：训练时 VAE 学会把点云编码成 latent、再解码成场，监督它的“正确的场”来自数据准备；推理时生成模型给出 latent，同一个解码器把它变成场，再由表面提取变成 mesh。所以两端是耦合的：数据准备里把一个开放的面加厚了，模型学到的就是加厚的面；数据的分辨率只有 512³，模型输出的细节也不会超过它。

### 1.4 两个难点

**数据端：怎样定义“正确的场”。** SDF 要求知道每个点在物体里面还是外面，这对封闭的 mesh 很简单（从这个点发一条射线，数穿过表面几次），对网上大量不封闭、自相交的 mesh 就没有明确答案。最常用的办法是先算**无符号距离**（只算距离、不管内外），把距离为 $$\varepsilon$$ 的等值面当成新的表面，这样得到的一定封闭；代价是开放的面变成了厚度为 $$2\varepsilon$$ 的夹层，封闭的面变成了内外两层，有效分辨率减半（第 4.3 节）。近两年的工作（Sparc3D、TRELLIS.2 的 O-Voxel）都在想办法绕开这一步。

**提取端：怎样从网格上的数值得到准确的三角形。** 最经典的 Marching Cubes 只看每个格子 8 个角点的数值，把顶点放在格子的边上，所以不在网格方向上的棱角会被磨成锯齿或圆角（第 5.3 节）。Dual Contouring 额外利用表面的法线，把顶点放在格子内部、各个切平面的交点上，就能恢复尖锐的棱角（第 5.4 节）。如果还要让 mesh 参与训练（对 mesh 渲染出的图像求损失、把梯度传回场），提取过程还要可微，这引出了 DMTet 和 FlexiCubes（第 5.6、5.7 节）。分辨率高到 1024³ 以上时，稠密网格放不下，又要只在表面附近的稀疏体素上做这一切（第 7 节）。

**读完这一章，应该知道：** 生成模型学的是场或者稀疏体素，不直接输出 mesh；好的 mesh 要封闭、流形、朝向一致、保留棱角，但开放曲面也是合法的资产；数据端的“封闭化”和提取端的“表面提取”是两个耦合的环节。后面各章的顺序：第 2 节约定符号；第 3 节逐个介绍形状的表示；第 4 节讲训练数据怎样准备；第 5 节讲 Marching Cubes、Dual Contouring 和两种可微提取；第 6 节讲开放曲面；第 7 节讲高分辨率的稀疏提取；第 8 节把这些放回几个主流模型里；第 9 节用 NumPy 实现 Dual Contouring，和 Marching Cubes 做对比。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$f(x)$$ | 定义在空间中的场：SDF、occupancy 或 UDF | `f` | 输入 `(..., 3)`，输出 `(...)` |
| $$\Omega$$；$$\partial\Omega$$ | 物体占据的区域；它的表面 | — | |
| $$n$$；$$h$$ | 网格每个方向的格子数（共 $$n^3$$ 个格子、$$(n+1)^3$$ 个格点）；格子边长 $$h = 2/n$$（物体归一化到 $$[-1, 1]^3$$） | `n`；`h` | |
| $$x_i$$，$$s_i = f(x_i)$$ | 格点坐标和格点上的场值 | `P`，`F` | `(n+1, n+1, n+1)` |
| $$u_e$$ | 网格边 $$e$$ 和等值面的交点 | `p` | `(m, 3)` |
| $$\mathbf{n}_k$$ | 交点处表面的单位法线（$$\nabla f / \lVert\nabla f\rVert$$） | `nrm` | `(m, 3)` |
| $$v$$ | 一个格子里的对偶顶点（Dual Contouring 放的顶点） | `v` | `(3,)` |
| $$E(v)$$ | 二次误差函数（QEF） | `ATA`、`ATb` | `(3, 3)`、`(3,)` |
| $$\lambda$$ | QEF 的正则化系数 | `reg` | |
| $$\varepsilon$$ | UDF 封闭化时取的偏移量（等值面的值） | `eps` | |
| $$\tau$$ | 提取等值面时的阈值（SDF 一般是 0，occupancy 一般是 0.5） | `level` | |

几点说明：

- **符号的方向。** 本文的 SDF 在物体**里面为负、外面为正**，所以 $$\nabla f$$ 指向外面，就是外法线。这是 DeepSDF 以来大多数论文的约定；少数代码库（例如有的 TSDF 实现）正好相反，读代码时要先确认。occupancy 里面为 1、外面为 0。
- **网格坐标。** 归一化后的物体放在 $$[-1, 1]^3$$ 里，第 $$(i, j, k)$$ 个格点的坐标是 $$(-1 + ih, -1 + jh, -1 + kh)$$。论文里常说的“分辨率 512”指 $$n = 512$$，也就是每个方向 512 个格子。
- **格子和体素。** 本文里“格子”（cell）和“体素”（voxel）指同一个东西：网格上边长为 $$h$$ 的小立方体。Marching Cubes 的文献习惯叫 cube 或 cell，稀疏体素的文献叫 voxel。
- **原始 mesh 和提取的 mesh。** 数据里的 mesh 记为 $$\mathcal M$$，表面提取得到的 mesh 记为 $$\hat{\mathcal M}$$。

## 3. 三维形状的几种表示

本节逐个介绍生成模型会碰到的几何表示：它们各自存什么，怎样从 mesh 得到，又怎样变回 mesh。[三维基础篇第 7 节](/deep-learning/3d-basics/#7-三维场景的几种表示)给过一张概览表，这里只看和几何有关的几种，并讲清楚每一种在生成模型里扮演的角色。

### 3.1 Mesh

一个三角形 mesh 由两部分组成：顶点 $$V \in \mathbb R^{N_v \times 3}$$ 和面 $$F \in \{0, \dots, N_v - 1\}^{N_f \times 3}$$，每一行是一个三角形的三个顶点编号。面的三个顶点按逆时针排列（从外面看），两条边向量 $$v_1 - v_0$$ 和 $$v_2 - v_0$$ 的叉积垂直于三角形所在平面，方向由右手定则指向外面（模长等于三角形面积的两倍），归一化后就是单位面法线：

$$\mathbf n_F = \frac{(v_1 - v_0) \times (v_2 - v_0)}{\lVert (v_1 - v_0) \times (v_2 - v_0) \rVert}$$

第 1.2 节的“封闭”和“流形”可以用很简单的计数检查：把所有面的三条边取出来（无向边），**封闭的流形 mesh 每条边恰好出现两次**；出现一次的是边界（洞或开放曲面的边缘），三次以上的是非流形边。第 9 节的代码检查就用了这条。朝向一致的要求是：每条共享边在两个相邻面里出现的方向相反（一个是 $$a \to b$$，另一个是 $$b \to a$$）。

mesh 在生成模型里主要出现在两头：数据的原始格式，和最终交付的格式。少数方法直接生成 mesh（[第 6 篇](/deep-learning/3dgen-assets/)的自回归方法），或者把 mesh 顶点当作可优化的参数（第 5.6 节的可微提取）。

### 3.2 点云

点云是一组三维点 $$\{p_j\}_{j=1}^{N}$$，可以带法线、颜色。它在三维生成里最重要的用途是**当 VAE 的输入**：vecset 类的 VAE（3DShape2VecSet、CLAY、Hunyuan3D、TripoSG）都是把从 mesh 表面采样的几千到几万个点（带法线）编码成 latent [[12]](#ref-12)。点云和 mesh 的面数、顶点顺序无关，采样的点数固定，正好适合当网络输入。

点云本身没有连接关系，也不区分内外，所以一般不当作生成的最终输出。从点云重建 mesh 要用泊松重建（Poisson surface reconstruction）之类的方法，本文不展开。

### 3.3 Occupancy

**occupancy（占据）**场回答“这个点在不在物体里面”：

$$o(x) = \begin{cases} 1, & x \in \Omega \\ 0, & x \notin \Omega \end{cases}$$

网络输出的是一个 $$[0, 1]$$ 之间的概率，用二分类交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）训练，表面取在 $$o = 0.5$$ 的地方。[Occupancy Networks](https://arxiv.org/abs/1812.03828) 和 3DShape2VecSet [[12]](#ref-12)、CLAY 都用它。它的好处是标签简单，只要能判断内外就行，不需要算距离；坏处是标签在表面处从 0 跳到 1，离表面远的点完全不提供“表面在哪”的信息，网络在表面附近的输出往往是一个很陡的 sigmoid，表面位置只能精确到“哪两个采样点之间”。TripoSG 的作者发现用 occupancy 训练的 VAE 提取出的表面有阶梯状的走样，因此改用 SDF [[6]](#ref-6)。

### 3.4 SDF 和 TSDF

**有符号距离函数**（signed distance function，SDF）给出每个点到表面的距离，里面取负号：

<span id="eq-1"></span>

$$f(x) = \begin{cases} -\,d(x, \partial\Omega), & x \in \Omega \\ +\,d(x, \partial\Omega), & x \notin \Omega \end{cases}, \qquad d(x, \partial\Omega) = \min_{y \in \partial\Omega} \lVert x - y \rVert \tag{1}$$

表面就是零等值面 $$\{x : f(x) = 0\}$$。SDF 有几个很有用的性质：

1. **梯度的模长处处为 1**（在有定义的地方）：$$\lVert \nabla f(x) \rVert = 1$$，这叫 eikonal 方程。直观地说，沿着离表面最近的方向走一步 $$\delta$$，距离正好变化 $$\delta$$。很多学 SDF 的网络会加一项 $$(\lVert\nabla f\rVert - 1)^2$$ 的 eikonal 正则（TripoSG 的 VAE 就加了，权重 0.1 [[6]](#ref-6)）。
2. **梯度就是法线**：在表面上，$$\nabla f$$ 是单位外法线 $$\mathbf n$$。Dual Contouring 需要的法线可以直接从场的梯度得到。
3. **离表面远的点也有信息**：一个点的 SDF 值告诉你“表面至少在这么远以外”，所以只要在表面附近有足够的精度，就能比 occupancy 更准地定位表面（第 5.2 节的线性插值正是利用了这一点）。

SDF 在**离表面很远**的地方意义不大，数值又大，会主导回归损失。实际常用**截断 SDF**（truncated SDF，TSDF）：

<span id="eq-2"></span>

$$f_{\text{T}}(x) = \operatorname{clamp}\big(f(x), -\delta_{\text{T}}, \delta_{\text{T}}\big) \tag{2}$$

截断距离 $$\delta_{\text{T}}$$ 一般取几个格子的宽度。TripoSG、Step1X-3D、Direct3D-S2 都输出 TSDF。截断以后，表面附近仍然是精确的距离，远处只剩下“里面 / 外面”的信息，相当于 SDF 和 occupancy 的折中。

> **SDF 和 NeRF 的密度不是一回事。** NeRF 学的是体密度 $$\sigma(x)$$（见 [NeRF 篇第 4.1 节](/deep-learning/nerf/#41-密度和透射率)），它只要求渲染出来的图像对，不要求密度在表面处陡峭，所以从 NeRF 的密度里取等值面，阈值不好选、表面也不准。NeuS、VolSDF 等工作把 SDF 转换成体渲染用的密度，才能从多视角图像里学出准确的 SDF，本文不展开。

### 3.5 UDF

**无符号距离函数**（unsigned distance function，UDF）只给距离，不管内外：

<span id="eq-3"></span>

$$f_{\text{U}}(x) = d(x, \mathcal M) = \min_{y \in \mathcal M} \lVert x - y \rVert \tag{3}$$

它的好处是**对任何 mesh 都有定义**：不需要封闭，开放的面、非流形、自相交都没有关系，只要会算“点到三角形的距离”。这使它成为处理网上脏数据的第一步：几乎所有封闭化流程（第 4.3 节）都从 UDF 开始。

它的坏处是表面处没有符号变化：$$f_{\text{U}} \ge 0$$，在表面上等于 0，两边都是正的。所以第 5 节的所有提取方法都不能直接用（它们都靠“相邻两个格点符号不同”来判断表面经过哪里），表面处的梯度也没有定义（从两侧逼近，梯度方向相反）。这是第 6 节的主题。

### 3.6 稀疏体素

把空间切成 $$n^3$$ 个格子，只保留表面经过的那些格子（活跃体素，active voxel），每个活跃体素（见[稀疏体素篇第 3.1 节](/deep-learning/3dgen-sparse/#31-稀疏张量坐标加特征)）存一些数值或特征。表面是二维的，所以活跃体素的数量大约是 $$O(n^2)$$ 而不是 $$O(n^3)$$：分辨率 64 时 TRELLIS 的物体平均约 2 万个活跃体素 [[8]](#ref-8)，而稠密网格有 26 万个格子。

稀疏体素既可以只当作“表面在哪里”的粗略结构（TRELLIS 第一阶段生成的就是 64³ 的占据结构），也可以在每个体素上存精细的几何参数：

- 存每个格点的 SDF 值（Direct3D-S2、Sparc3D），提取时在稀疏格子上做 Marching Cubes；
- 存 FlexiCubes 的参数（TRELLIS 的 mesh 解码器、SparseFlex），提取时做 FlexiCubes；
- 存对偶顶点的位置和边的相交标志（TRELLIS.2 的 O-Voxel），提取时直接连成四边形，不需要任何场。

后两种在第 5.7 节和第 7 节讲。稀疏体素是[稀疏体素篇](/deep-learning/3dgen-sparse/)的主角，本文只关心“怎样从 mesh 得到这些参数、怎样从这些参数得到 mesh”。

### 3.7 对比

| 表示 | 存什么 | 能表示开放曲面 | 怎样从 mesh 得到 | 怎样得到 mesh | 典型用法 |
|---|---|---|---|---|---|
| mesh | 顶点和面 | 能 | — | — | 原始数据和交付格式 |
| 点云 | 表面上的点（带法线） | 能（但不知道是开放的） | 在面上按面积采样（第 4.4 节） | 泊松重建等 | VAE 的输入 |
| occupancy | 内外的 0/1 | 不能 | 内外判定（第 4.2 节） | Marching Cubes，阈值 0.5 | 3DShape2VecSet、CLAY |
| SDF / TSDF | 有符号距离 | 不能 | 距离 + 内外判定 | Marching Cubes / Dual Contouring，阈值 0 | Hunyuan3D、TripoSG、Direct3D-S2 |
| UDF | 无符号距离 | 能 | 只要距离 | 专门的方法（第 6 节），或者减偏移变成封闭的 | 封闭化的中间结果 |
| 稀疏体素 + FlexiCubes 参数 | 格点 SDF、权重、形变 | 有限（靠删除体素） | 拟合或渲染监督 | FlexiCubes | TRELLIS、SparseFlex |
| 稀疏体素 + 对偶顶点（O-Voxel） | 对偶顶点、边相交标志 | 能 | 直接从 mesh 算（第 7.5 节） | 直接连接 | TRELLIS.2 |

一个规律：表示越“场化”（occupancy、SDF），越适合网络学习，但越需要封闭的数据，提取时越容易丢失尖锐特征和开放曲面；表示越“mesh 化”（对偶顶点、自回归 mesh），越能忠实地还原原始 mesh，但对网络的结构要求越高。近两年高分辨率的工作都在往后者靠。

### 3.8 手算一遍：立方体的 SDF

取一个中心在原点、半边长 $$a = 0.5$$ 的立方体（不旋转）。它的 SDF 有闭式：先取 $$q = \lvert x\rvert  - a$$（逐分量），

<span id="eq-4"></span>

$$f(x) = \big\lVert \max(q, 0) \big\rVert + \min\big(\max(q_1, q_2, q_3), 0\big) \tag{4}$$

第一项是外面的点到立方体的距离（只在超出立方体的那几个方向上计数），第二项是里面的点到最近一个面的距离（取负）。验证几个点：

- $$x = (0, 0, 0)$$：$$q = (-0.5, -0.5, -0.5)$$，第一项 0，第二项 $$-0.5$$。中心到最近的面距离 0.5，在里面，正确。
- $$x = (0.8, 0, 0)$$：$$q = (0.3, -0.5, -0.5)$$，第一项 $$\lVert(0.3, 0, 0)\rVert = 0.3$$，第二项 $$\min(0.3, 0) = 0$$，$$f = 0.3$$。在正对一个面的方向上，距离就是 0.3。
- $$x = (0.8, 0.8, 0)$$：$$q = (0.3, 0.3, -0.5)$$，第一项 $$\sqrt{0.3^2 + 0.3^2} \approx 0.424$$，$$f = 0.424$$。最近的点是棱上的 $$(0.5, 0.5, 0)$$，距离确实是 $$0.3\sqrt2$$。
- 梯度：在 $$(0.8, 0.8, 0)$$ 处，$$\nabla f = (0.3, 0.3, 0)/0.424 = (0.707, 0.707, 0)$$，模长为 1，方向指向棱的外侧。这说明**在棱和角附近，SDF 的梯度是连续变化的**：从一个面的法线 $$(1, 0, 0)$$ 绕过棱转到另一个面的法线 $$(0, 1, 0)$$。第 5.3 节会看到，Marching Cubes 只用格点上的值，看不出“这里有一条棱”；Dual Contouring 用交点处的法线，就能看出来。

第 9 节实验里的立方体在此基础上再旋转一下（$$f(x) = f_0(R^\top x)$$），让棱不和网格对齐，这才是对提取算法真正的考验。

## 4. 训练数据准备

本节讲一个原始 mesh 怎样变成 VAE 能用的一条训练样本。不同模型的细节不同，但大体都是下面几步：清洗和归一化，判定内外（或者封闭化），在表面上采样输入点，在空间中采样带标签的查询点，以及（稀疏体素类模型）体素化。多视角渲染（给图生 3D 当条件图）也在这一步做，只简单提一句。

### 4.1 原始数据的问题

训练数据主要来自 Objaverse、Objaverse-XL、ShapeNet、ABO、3D-FUTURE 等（数量和清洗见[全景篇第 7.1 节](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗)）。这些模型是各种人用各种软件做的，几何上的问题很多：

- **不封闭**：有洞，或者本来就是开放曲面（单层的衣服、树叶、平面广告牌）。
- **自相交和穿插**：一个角色的头发、衣服、身体是几个独立的 mesh 互相穿插在一起，并没有合并成一个封闭的表面。
- **正反面混乱**：部分面的顶点顺序反了；有的“双面”平面用两层朝向相反、完全重合的面表示。
- **内部结构**：车的内饰、房子的家具藏在外壳里面，从外面看不见。
- **尺度和朝向不统一**：有的单位是米，有的是毫米；“上”有的是 $$+y$$，有的是 $$+z$$。
- **退化的面**：面积为 0 的三角形、重复的顶点、孤立的顶点。

前两类是最大的麻烦：它们让“里面”和“外面”变得没有定义，而 occupancy 和 SDF 都需要知道内外。

### 4.2 归一化和内外判定

**归一化**很简单：把物体包围盒的中心移到原点，再按最长边缩放到 $$[-1, 1]^3$$ 里（通常留一点余量，比如缩到 $$[-0.95, 0.95]$$），使网格边界外面一圈都是“外面”。朝向一般沿用数据集的约定，再按需要统一成 $$+y$$ 向上。

**内外判定**是核心。对一个封闭、无自相交的 mesh，有三种经典做法：

1. **射线奇偶**（ray parity）：从点 $$x$$ 沿任意方向发一条射线，数它穿过表面多少次，奇数次在里面，偶数次在外面。对有洞的 mesh，射线可能恰好从洞里穿过去而数错；实践中会发多条射线投票。
2. **广义环绕数**（generalized winding number，[Jacobson et al. 2013](https://users.cs.utah.edu/~ladislav/jacobson13robust/jacobson13robust.pdf)）：把每个三角形对点 $$x$$ 张开的立体角 $$\Omega_t(x)$$ 加起来，
   <span id="eq-5"></span>

   $$w(x) = \frac{1}{4\pi}\sum_{t \in \mathcal M} \Omega_t(x) \tag{5}$$

   封闭表面里面的点 $$w = 1$$，外面 $$w = 0$$。表面有洞时，$$w$$ 在洞附近平滑地从 0 过渡到 1，取 $$w > 0.5$$ 当作里面，对小洞和少量自相交很鲁棒。代价是每个点要对所有三角形求和（可以用层次结构加速）。
3. **泛洪填充**（flood fill）：在一个体素网格上，先标出表面经过的体素，然后从网格边界（一定在外面）开始做广度优先搜索，所有不穿过表面体素就能到达的格子都是外面，剩下的就是里面。它只要一次线性时间的遍历，但任何比体素大的洞都会让“外面”漏进去，把整个物体判成外面；体素太粗时又会把细缝填死。

CLAY 用的是一种基于**可见性**的规则：如果一个点从所有方向看出去都会被表面挡住，就算在里面（相当于射线奇偶的鲁棒版本）。

这三种方法都假设 mesh “基本封闭”。对开放曲面（一片树叶），里面和外面本来就不存在，任何判定都是在强加一个答案。所以实践中更常见的做法是**先把 mesh 变成封闭的**，再在封闭的 mesh 上算 SDF。

### 4.3 封闭化：UDF 减偏移

目前用得最多的封闭化流程（Sparc3D 把它归纳为 Dora、Craftsman、Hunyuan3D 2.0 等工作的共同做法 [[7]](#ref-7)；TripoSG 也是同一个思路 [[6]](#ref-6)）分三步：

1. 在一个稠密网格（常见 $$n = 512$$）上计算原始 mesh 的 **UDF**（式 (3)）。UDF 不需要内外，对任何 mesh 都有定义。
2. 取一个很小的正数 $$\varepsilon$$（一到两个格子宽，TripoSG 用的是 $$3/512$$ [[6]](#ref-6)），对 $$f_{\text{U}}(x) - \varepsilon$$ 做 Marching Cubes，得到“离原始表面距离为 $$\varepsilon$$ 的点”组成的等值面。等值面一定是封闭的（它是一个连续函数的水平集）。
3. 这个等值面通常有好几个连通分量，**只保留最大的一个**，作为封闭化以后的 mesh，再在它上面算 SDF 和采样。

为什么会有多个分量？看下面两种情况（第 9.5 节有数值结果）：

- **原本封闭的物体**（一个球）：距离为 $$\varepsilon$$ 的点有两层，一层在外面（半径 $$r + \varepsilon$$），一层在里面（半径 $$r - \varepsilon$$）。保留最大的分量就是外面那层，物体被整体“吹胖”了 $$\varepsilon$$。
- **开放曲面**（一个圆盘）：距离为 $$\varepsilon$$ 的点围成一个厚度为 $$2\varepsilon$$ 的“薄饼”，只有一个分量。原来的一层面变成了上下两层，面积约为两倍。

<figure>
<img src="/deep-learning/assets/3dgen-mesh/udf_double_layer.png" alt="开放圆盘和封闭球的 UDF 截面，以及 UDF 等于一个格子宽度时的等值面">
<figcaption>图 2：UDF 的截面（颜色越深距离越小）。虚线是真实的表面，橙色是 UDF 等于一个格子宽 h 的等值面（n = 64）。左：开放的圆盘被包成一个厚度为 2h 的“薄饼”；右：封闭的球得到内外两层，保留最大的分量（外层）后，球被吹胖了 h。由第 9 节的代码生成。</figcaption>
</figure>

这个流程简单、稳健，所以被广泛采用。但 Sparc3D 指出了它的几个代价 [[7]](#ref-7)：

- **有效分辨率减半。** 要得到正确的封闭表面，$$\varepsilon$$ 至少要有一两个格子宽，比 $$\varepsilon$$ 薄的结构（两片靠得很近的面、细杆）会被合并成一团；Sparc3D 的说法是，减去两个体素的偏移“实际上让空间分辨率减半”。
- **只保留最大分量会丢东西。** 和主体分离的小部件（悬浮的装饰、分开建模的眼睛）是独立的小分量，被直接丢掉。生成模型以图像为条件训练时，图像里有、几何里没有的部件会让条件和目标对不上。
- **形状被加厚或吹胖。** 开放的衣服、叶子变成有厚度的夹层，封闭物体整体偏移 $$\varepsilon$$。

Sparc3D 的改进（Sparcubes）是只在表面附近的稀疏体素上算 UDF，用泛洪填充定符号，然后**优化网格顶点的位置**让零等值面贴回原始表面，而不是取一个偏移的等值面。它能在 1024³ 的分辨率下 30 秒内完成，第 7.3 节详细讲。更进一步，TRELLIS.2 的 O-Voxel 和 Faithful Contouring 干脆不定义任何场，直接从原始 mesh 得到稀疏体素表示，也就不需要封闭化（第 7.5、7.6 节）。

> **其他封闭化工具。** 也有不经过 UDF 的方法，比如 [ManifoldPlus](https://arxiv.org/abs/2005.11621) 从体素化的外壳出发，把它投影回原始表面并保证输出是流形。它们通常慢一些，适合小规模数据。大规模训练数据几乎都用 UDF 加 Marching Cubes 或它的变体，因为可以在 GPU 上批量跑。

### 4.4 表面采样：VAE 的输入

VAE 的编码器要看到形状，最常见的输入是表面上的点云（带法线）。在三角形 mesh 上**均匀**采样 $$N$$ 个点分两步：

1. 按面积选三角形：第 $$t$$ 个三角形被选中的概率是 $$A_t / \sum_{t'} A_{t'}$$，这样大的面得到的点多，点在表面上的密度均匀。
2. 在选中的三角形 $$(v_0, v_1, v_2)$$ 内均匀取一点：取 $$r_1, r_2 \sim U(0, 1)$$，
   <span id="eq-6"></span>

   $$p = (1 - \sqrt{r_1})\, v_0 + \sqrt{r_1}(1 - r_2)\, v_1 + \sqrt{r_1}\, r_2\, v_2 \tag{6}$$

   开根号是为了让点在三角形里均匀：如果直接用 $$r_1$$，点会集中在 $$v_0$$ 附近。这个点的法线就是面法线（或者用顶点法线插值）。

<details class="callout" markdown="1">
<summary>推导：为什么三角形内均匀采样要对 r₁ 开根号？</summary>

把 $$p$$ 写成 $$v_0 + s\big((1-r_2)(v_1-v_0) + r_2(v_2-v_0)\big)$$，其中 $$s \in [0, 1]$$ 表示从顶点 $$v_0$$ 走向对边 $$v_1 v_2$$ 的比例。比例不超过 $$u$$ 的区域是一个与原三角形相似的小三角形，边长为原来的 $$u$$ 倍，面积为原来的 $$u^2$$ 倍。若点按面积均匀分布，则累积分布函数必为 $$P(s \le u) = u^2$$。由逆变换采样，令 $$u^2 = r_1 \sim U(0, 1)$$，得 $$s = \sqrt{r_1}$$；而给定 $$s$$ 后，平行于对边的那条线段上点密度处处相同，所以 $$r_2 \sim U(0, 1)$$ 即可。

</details>

点数因模型而异：3DShape2VecSet 用 2048 个点 [[12]](#ref-12)；CLAY 随机用 2048、4096 或 8192 个点，相当于多分辨率训练；TripoSG 每个样本 20,480 个带法线的点 [[6]](#ref-6)。编码器再用**最远点采样**（farthest point sampling，FPS：每次选离已选点集最远的点，选出的点在表面上分布均匀）从中挑出 $$M$$ 个点当作 latent 的查询，通过交叉注意力把整个点云的信息汇总到这 $$M$$ 个 latent 上。vecset 的编码器是 [Vecset 篇第 4 节](/deep-learning/3dgen-vecset/#4-vecset-vae)的内容，这里只关心输入点从哪里来。

一个要注意的细节：**输入点应该从哪个 mesh 上采？** 一般从封闭化以后的 mesh 上采，这样输入和监督（第 4.5 节的 SDF 标签）是同一个形状；从原始 mesh 上采，内部结构、穿插的部分也会进入输入，而监督里没有它们。

### 4.5 查询点和标签：VAE 的监督

VAE 的解码器输出一个场，监督信号是一组**查询点**和它们的**标签**（SDF、TSDF 或 occupancy），标签在封闭化以后的 mesh 上精确计算。查询点怎样分布，直接决定模型把精度花在哪里：

- **均匀点**：在整个包围盒 $$[-1, 1]^3$$ 里均匀采样。它们让模型学会“离表面远的地方是空的 / 实的”，避免在远处长出漂浮的碎片。
- **近表面点**：在表面采样点上加小的高斯扰动 $$p + \sigma\,\xi$$，$$\xi \sim \mathcal N(0, I)$$，常用两三个不同的 $$\sigma$$（一个很小，贴着表面；一个稍大，覆盖表面附近的一层）。表面附近是提取时真正关心的区域，大部分查询点都放在这里。
- **表面点**：直接在表面上取，标签 SDF = 0。有的模型（TripoSG）在这些点上还监督法线：网络输出的 SDF 梯度要和真实法线一致，损失是 $$1 - \cos(\nabla\hat f, \mathbf n)$$，权重 10 [[6]](#ref-6)。

标签的计算：对每个查询点，SDF 的绝对值是到封闭 mesh 的最近距离（用 BVH 之类的加速结构，GPU 上批量算），符号由第 4.2 节的方法给出；TSDF 再按式 (2) 截断；occupancy 只要符号。

训练 VAE 时的损失一般是这几项的加权和：查询点上的回归损失（SDF 用 L1 或 L2，occupancy 用交叉熵），表面点上的法线损失，eikonal 正则（第 3.4 节），以及 VAE 的 KL 项。TripoSG 的组合是 SDF 损失 + 法线余弦损失（权重 10）+ eikonal（0.1）+ KL（0.001）[[6]](#ref-6)。

### 4.6 棱边采样：Dora

均匀采样有一个问题：**棱角处的点太少**。一个立方体的棱占表面积的比例几乎为 0，按面积均匀采样，几乎没有点正好落在棱上；VAE 看不到棱，解码出来的棱就是圆的。下游模型越来越大，这个问题却不随规模消失，因为它是输入信息本身缺失。

Dora [[5]](#ref-5) 提出**棱边采样**（sharp edge sampling，SES）：

1. **检测尖锐边**：对 mesh 的每条边，计算它两侧两个面的二面角（两个面法线的夹角）。夹角大于一个阈值的边就是尖锐边（平面上相邻两面的法线夹角是 0，立方体的棱是 90°）。
2. **在尖锐边上采样**：沿这些边（以及它们的端点）额外采一批点，和均匀采样的点放在一起。
3. **分开做 FPS**：均匀点和棱边点分别用 FPS 选出查询，各走一路交叉注意力，再合并。这样棱边点不会因为数量少而在 FPS 中被淹没。

Dora 报告，加了这些改动的 VAE 用 1,280 个 latent 就达到了 XCube 用一万多个 latent 的重建精度 [[5]](#ref-5)；它还按尖锐边的多少把测试物体分档，建了一个专门评测棱边重建的基准 Dora-bench。Hunyuan3D 2.0 的 ShapeVAE 用了类似的思路：均匀采样的点加上在棱角处做重要性采样的点，两组点分别做 FPS 后拼接 [[11]](#ref-11)；Step1X-3D 直接沿用了 Dora 的 SES。

要强调的是，棱边采样**改善的是输入**（编码器能看到棱）和监督的分布（棱附近的查询点更多），并不改变表面提取。如果最后用 Marching Cubes 取 mesh，场里的棱再尖，取出来的 mesh 在不对齐网格的棱上仍然会被磨掉一部分（第 5.3 节）。数据端和提取端都要照顾到棱角，结果才是尖的。

### 4.7 体素化：稀疏体素模型的输入

稀疏体素类模型（TRELLIS、TRELLIS.2、Direct3D-S2、Sparc3D）需要知道**哪些体素和表面相交**。判断一个三角形和一个轴对齐的立方体是否相交，标准做法是**分离轴定理**（separating axis theorem，SAT）：两个凸体不相交，当且仅当存在一个方向，使它们在这个方向上的投影不重叠。对三角形和立方体，只要检查 13 个候选方向（立方体的 3 个面法线、三角形的 1 个法线、3 × 3 个“立方体的边 × 三角形的边”的叉积），任何一个方向上投影不重叠就不相交（Faithful Contouring 的编码器也用这个测试 [[10]](#ref-10)）。实践中先用三角形的包围盒找出候选体素，再逐个做 SAT 测试，GPU 上很快。

体素化以后，每个活跃体素上要存的东西取决于模型：

- **TRELLIS**：64³ 的活跃体素，每个体素的特征由多视角渲染图的 DINOv2（见[ViT 与 CLIP 篇第 6.4 节](/deep-learning/vit-clip/#64-dinov2通用的冻结特征)）特征投影平均得到（每个资产渲染 150 张图）[[8]](#ref-8)。几何的监督来自渲染出的深度和法线，不需要 SDF。
- **Direct3D-S2、Sparc3D**：活跃体素的格点上存 SDF 值（Sparc3D 还存每个格点的形变量），在稀疏网格上算。
- **TRELLIS.2**：每个活跃体素存一个对偶顶点、3 个边相交标志和材质，直接从 mesh 算（第 7.5 节）。

### 4.8 一条训练样本长什么样

把上面几步放在一起，以一个 vecset 类模型和一个稀疏体素类模型为例：

| | vecset 类（TripoSG / Hunyuan3D 的做法） | 稀疏体素类（TRELLIS.2 的做法） |
|---|---|---|
| 预处理 | 归一化；UDF 减偏移封闭化，保留最大分量 | 归一化；不需要封闭化 |
| 编码器输入 | 表面点云（几千到两万个，带法线），可加棱边点 | 活跃体素的坐标和每个体素的参数 |
| 解码器输出 | 任意查询点的 SDF / TSDF | 每个活跃体素的参数（对偶顶点、相交标志、材质），以及下一级哪些子体素活跃 |
| 监督 | 均匀、近表面、表面查询点上的 SDF 和法线 | 直接回归体素参数，加渲染的深度 / 法线损失 |
| 条件图像 | 去背景、居中的渲染图 | 渲染图（TRELLIS.2 每个资产 16 个视角） |
| 推理时取 mesh | 在网格上查询 SDF，Marching Cubes | 直接把对偶顶点连成面 |

## 5. 从场到 mesh：Marching Cubes 和 Dual Contouring

本节讲表面提取：给定网格上每个格点的场值 $$s_i$$（必要时还有梯度），输出一个三角形 mesh。先从二维的 Marching Squares 讲起，再到三维的 Marching Cubes 和它的问题；然后是用法线恢复棱角的 Dual Contouring；最后是可以放进训练里求梯度的 DMTet 和 FlexiCubes。

### 5.1 二维的情况：Marching Squares

二维的“表面”是一条曲线。把平面切成边长为 $$h$$ 的正方形格子，每个格点上有场值 $$s_i$$。Marching Squares 对每个格子独立处理：

1. **找交点**：格子有 4 条边。一条边的两个端点 $$x_a, x_b$$ 如果符号不同（一个在里面、一个在外面），曲线一定从这条边上穿过。交点的位置用线性插值估计：
   <span id="eq-7"></span>

   $$u_e = x_a + t\,(x_b - x_a), \qquad t = \frac{\tau - s_a}{s_b - s_a} \tag{7}$$

   （$$\tau$$ 是等值面的值，SDF 取 0。）如果场在这条边上是线性的，这个位置就是精确的。
2. **连线段**：4 个角点的符号有 $$2^4 = 16$$ 种组合。除了全在里面或全在外面，其余情况下有 2 个或 4 个交点；2 个交点时把它们连起来，就是曲线在这个格子里的一段。
3. **歧义**：对角两个角点在里面、另两个在外面时有 4 个交点，可以连成两种样子（两条分开的线段，或者从另一个方向连）。常用的办法是看格子中心的值（4 个角点的平均）：中心和哪一对角点同号，就让这一对角点相连。

相邻两个格子共享一条边，它们在这条边上算出的交点是同一个点（只依赖这条边两端的值），所以各个格子的线段自然首尾相接，得到连续的闭合曲线。第 9.2 节有完整的代码。

### 5.2 Marching Cubes

三维的情况是 Marching Squares 的直接推广 [[1]](#ref-1)。每个立方体格子有 8 个角点、12 条边：

1. **8 个角点的符号组成一个 8 位的编号**，共 $$2^8 = 256$$ 种情况。
2. **查表**：预先算好一张表，对每种情况列出“哪几条边上有交点”以及“这些交点怎样连成三角形”（最多 5 个三角形）。原始论文利用旋转对称和“里外互换”把 256 种情况归纳为 15 种基本情况，再展开成完整的表。
3. **交点位置**：在有交点的边上用式 (7) 的线性插值。
4. **法线**：交点处的法线可以用格点上的梯度（差分得到）插值，用于平滑着色。

相邻格子共享边，所以共享边上的交点只算一次，三角形之间自然连成一个整体。一个分辨率为 $$n$$ 的网格，大约有 $$O(n^2)$$ 个格子和表面相交，每个格子输出 1 到 4 个三角形，所以 mesh 的面数大约和 $$n^2$$ 成正比：第 9 节的立方体在 $$n = 64$$ 时约 1.8 万个面，$$n = 512$$ 时就是百万量级。

**歧义和洞。** 三维有和二维一样的歧义：一个面上对角两个角点同号时，有两种连法；格子内部还有更复杂的歧义。原始的 15 种情况在某些相邻格子之间会选出不一致的连法，在共享的面上留下小洞。后来的改进，比如在面上用渐近判定（asymptotic decider）选连法，以及把基本情况扩展到 33 种的 Marching Cubes 33，保证了结果的拓扑正确、没有洞。scikit-image 和很多库里的实现用的是 Lewiner 等人 2003 年给出的 Marching Cubes 33 的完整实现。

**Marching Cubes 的输出性质。** 在拓扑正确的实现下，对一个处处有定义的场，Marching Cubes 输出的 mesh 是封闭的、流形的（网格边界上的情况除外），朝向由符号决定。这些好性质是它被广泛使用的原因：Hunyuan3D、TripoSG、CLAY、Direct3D-S2 最后都用它取 mesh。

### 5.3 为什么 Marching Cubes 会磨圆棱角

Marching Cubes 的顶点**只能在网格的边上**。在平坦的区域这不是问题：如果场在一个格子里是线性的（平面的 SDF 就是线性的），式 (7) 给出的交点正好在平面上，三角形也正好在平面上，没有误差。问题出在棱角：

- 一条不和网格对齐的棱，从格子内部穿过，而不是从格子的边上穿过。
- 这个格子里的交点分别在棱两侧的两个面上，Marching Cubes 只能把它们直接连起来，三角形就把棱“削掉”了一块。
- 被削掉的深度和格子大小成正比：误差是 $$O(h)$$，而平坦区域的误差是 $$O(h^2)$$（来自场的弯曲）。

**手算一遍。** 看二维里的一个直角：表面由两条线组成，$$x = 0.5$$（法线 $$(1, 0)$$）和 $$y = 0.5$$（法线 $$(0, 1)$$），角点在 $$(0.5, 0.5)$$，里面是 $$x < 0.5, y < 0.5$$ 的区域。设一个格子是 $$[0.4, 0.8] \times [0.4, 0.8]$$，只有左下角 $$(0.4, 0.4)$$ 在里面。Marching Squares 在下边和左边各找到一个交点：下边 $$y = 0.4$$ 上的交点是 $$(0.5, 0.4)$$，左边 $$x = 0.4$$ 上的交点是 $$(0.4, 0.5)$$（这里场沿边是线性的，交点是精确的）。把它们连起来的线段是 $$x + y = 0.9$$，离真正的角点 $$(0.5, 0.5)$$ 的距离是

$$\frac{\lvert 0.5 + 0.5 - 0.9\rvert }{\sqrt 2} = \frac{0.1}{\sqrt2} \approx 0.071$$

格子边长 $$h = 0.4$$，误差约 $$0.18h$$。不管分辨率多高，只要棱不和网格对齐，角点处总有一个和 $$h$$ 成正比的误差。第 9 节的三维实验里，旋转后的立方体棱边上的点到 Marching Cubes 结果的平均距离一直是 $$0.35h$$ 到 $$0.38h$$，分辨率翻倍，误差只减半。

这就是为什么分辨率 256 的 Marching Cubes 结果看起来“软”：机械零件的棱、家具的边角都被磨圆了，放大看是一圈锯齿。提高分辨率能让误差变小，但代价是面数平方增长、计算量立方增长。更好的办法是让顶点不受“只能在边上”的限制。

### 5.4 Dual Contouring 和 QEF

Dual Contouring [[2]](#ref-2) 的思路是：**每个和表面相交的格子放一个顶点，位置自由，放在最能解释这个格子里表面的地方**；然后把相邻格子的顶点连起来。它需要比 Marching Cubes 多一样信息：交点处的法线。交点和法线合起来叫 **Hermite 数据**。

**第一步：Hermite 数据。** 对每条符号不同的网格边，用式 (7) 求交点 $$u_k$$，再求那里的单位法线 $$\mathbf n_k$$。法线可以来自场的梯度（网络输出的 SDF 可以自动求导，解析的 SDF 可以差分），也可以在数据准备时直接从原始 mesh 拿（TRELLIS.2 就是这样，第 7.5 节）。每一对 $$(u_k, \mathbf n_k)$$ 确定了表面在这一点的切平面。

**第二步：在每个格子里解一个 QEF。** 一个格子的 12 条边里，假设有 $$K$$ 条和表面相交。我们希望格子的顶点 $$v$$ 同时靠近这 $$K$$ 个切平面。点到切平面的距离是 $$\mathbf n_k^\top(v - u_k)$$，于是定义**二次误差函数**（quadratic error function，QEF）：

<span id="eq-8"></span>

$$E(v) = \sum_{k=1}^{K} \big(\mathbf n_k^\top (v - u_k)\big)^2 \tag{8}$$

把 $$\mathbf n_k^\top$$ 排成矩阵 $$A \in \mathbb R^{K \times 3}$$，$$b_k = \mathbf n_k^\top u_k$$ 排成向量 $$b$$，就是一个线性最小二乘问题 $$\min_v \lVert Av - b \rVert^2$$，正规方程是

<span id="eq-9"></span>

$$A^\top A\, v = A^\top b, \qquad A^\top A = \sum_k \mathbf n_k \mathbf n_k^\top, \quad A^\top b = \sum_k \mathbf n_k (\mathbf n_k^\top u_k) \tag{9}$$

$$A^\top A$$ 只是一个 $$3 \times 3$$ 的矩阵，求和就能累加，所以每个格子只需要存一个 $$3 \times 3$$ 矩阵和一个 3 维向量（代码里的 `ATA`、`ATb`），不需要存所有交点。

**QEF 的几何意义取决于 $$A^\top A$$ 的秩**，这正是它能保留棱角的原因：

- **平坦区域**：格子里所有法线差不多相同，$$A^\top A$$ 的秩是 1。解是整个切平面，有无穷多个，需要一个额外的规则选一个点。
- **棱**：法线分成两组（棱两侧的两个面），秩是 2。解是两个平面的交线，也就是那条棱，同样要选线上的一个点。
- **角**：三组法线，秩是 3。解唯一，就是三个平面的交点，也就是角点本身。

对于前两种情况，常用的规则是“在所有解里，选离交点平均值（mass point）$$\bar u = \frac1K\sum_k u_k$$ 最近的那个”。原始论文用截断 SVD（把很小的奇异值当成 0，见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)）来实现；更简单的写法是加一个岭回归式的正则项 $$E_\lambda(v) = \lVert Av - b \rVert^2 + \lambda \lVert v - \bar u \rVert^2$$，对 $$v$$ 求梯度并置零：

$$
\begin{aligned}
\nabla_v E_\lambda(v) &= 2A^\top(Av - b) + 2\lambda(v - \bar u) = 0 \\
\Longleftrightarrow\quad (A^\top A + \lambda I)\, v &= A^\top b + \lambda\,\bar u.
\end{aligned}
$$

<span id="eq-10"></span>

$$\min_v\; \sum_k \big(\mathbf n_k^\top(v - u_k)\big)^2 + \lambda\, \lVert v - \bar u \rVert^2 \;\;\Longrightarrow\;\; (A^\top A + \lambda I)\, v = A^\top b + \lambda\, \bar u \tag{10}$$

$$\lambda$$ 取一个小的正数（第 9 节用 0.02，法线是单位向量，$$A^\top A$$ 的特征值大约是交点个数的量级）。它在秩亏的方向上把 $$v$$ 拉向 $$\bar u$$，在满秩的方向上几乎不影响解。TRELLIS.2 的 O-Voxel 用的也是这一项（第 7.5 节）。

**第三步：连接。** 每条和表面相交的网格边，被它周围的 4 个格子共享（三维里一条边周围有 4 个格子）。这 4 个格子都有顶点，把它们按顺序连成一个四边形，再切成两个三角形。朝向由这条边哪一端在里面决定：面的法线要指向外面。这一步只看“哪些边相交”，所以 mesh 的连接关系和 Marching Cubes 一样由符号决定，只是顶点的位置换了。

这种构造叫**对偶**（dual）：Marching Cubes 的顶点在网格的边上、面在格子里；Dual Contouring 的顶点在格子里、面横跨网格的边。

**手算一遍。** 还是第 5.3 节的直角。格子里有两个交点：$$u_1 = (0.5, 0.4)$$，它在 $$x = 0.5$$ 这条线上，法线 $$\mathbf n_1 = (1, 0)$$；$$u_2 = (0.4, 0.5)$$，在 $$y = 0.5$$ 上，法线 $$\mathbf n_2 = (0, 1)$$。则

$$A = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}, \quad b = \begin{pmatrix} \mathbf n_1^\top u_1 \\ \mathbf n_2^\top u_2 \end{pmatrix} = \begin{pmatrix} 0.5 \\ 0.5 \end{pmatrix}, \quad A^\top A = I$$

$$\lambda = 0$$ 时 $$v = (A^\top A)^{-1}A^\top b = (0.5, 0.5)$$，正好是角点，误差为 0。Marching Squares 的误差是 0.071，Dual Contouring 是 0。如果两个法线几乎平行（平坦区域），$$A^\top A$$ 接近奇异，$$\lambda$$ 项就会在切线方向上把顶点拉向两个交点的中点 $$(0.45, 0.45)$$。

**Dual Contouring 的问题。** 它不是免费的：

- **顶点可能跑出格子。** 法线有噪声、几个平面接近平行时，QEF 的解可能落在格子外面很远，产生尖刺和自相交。常见的处理是把解限制在格子里（第 9 节的代码直接截断到格子范围，立方体在 $$n = 64$$ 时约 2% 的顶点被截断，都在棱角附近），或者用带约束的求解。
- **非流形。** 一个格子只放一个顶点，如果有两片互不相连的表面从同一个格子穿过（两片很近的薄片），它们会被强行连在同一个顶点上，产生非流形的结构。Manifold Dual Contouring 等改进在一个格子里按 Marching Cubes 的情况放多个顶点来解决。
- **需要准确的法线。** 网络输出的 SDF 的梯度不一定准，尤其在棱角附近被网络平滑过的地方。法线错了，QEF 会把顶点放到错误的位置。

**一个有用的性质：QEF 可以相加。** 两个格子的 QEF 加起来（$$A^\top A$$ 相加、$$A^\top b$$ 相加）就是合并后的大格子的 QEF。原始论文利用这一点在八叉树上做简化：如果合并 8 个子格子后的 QEF 误差很小（说明它们在同一个平面上），就用一个顶点代替 8 个，平坦区域的面数因此大大减少。这和 mesh 减面里经典的 QEM（quadric error metrics）是同一个二次型。

### 5.5 Surface Nets 和 Dual Marching Cubes

Dual Contouring 有两个常被提到的“近亲”：

- **Surface Nets**（Gibson 1998）：同样每个格子放一个顶点、用同样的方式连接，但顶点直接取交点的平均值 $$\bar u$$，不用法线。它等价于 $$\lambda \to \infty$$ 的 Dual Contouring。结果比 Marching Cubes 平滑，三角形更规则，但同样保不住棱角。
- **Dual Marching Cubes**（Nielson 2004）：先按 Marching Cubes 的查表确定每个格子里有几片表面，每片放一个顶点，再按对偶的方式连接。它解决了 Dual Contouring 一个格子只能有一个顶点造成的非流形问题。FlexiCubes 就建立在它上面（第 5.7 节）。

### 5.6 可微的表面提取：DMTet

到这里，表面提取都是推理时的后处理。如果想**在训练时就用 mesh**，比如把 mesh 光栅化成图像、深度图、法线图，和真值比较，再把梯度传回场的参数，提取过程就需要可微。为什么要这样做？光栅化渲染比体渲染便宜得多，可以用全分辨率的图像监督；而且用渲染图监督不需要 SDF 的真值，也就不需要封闭化的数据（InstantMesh、TRELLIS 都这样训练）。

**哪些部分是可微的？** 沿边 $$(x_a, x_b)$$ 做线性插值 $$s(t) = (1-t)s_a + t s_b$$，令 $$s(t) = 0$$ 解得 $$t = \frac{s_a}{s_a - s_b}$$（即式 (7) 取 $$\tau = 0$$）。对端点场值 $$s_a, s_b$$ 用商法则求偏导：

<span id="eq-11"></span>

$$
\begin{aligned}
t &= \frac{s_a}{s_a - s_b}, \\
\frac{\partial t}{\partial s_a} &= \frac{1\cdot(s_a - s_b) - s_a \cdot 1}{(s_a - s_b)^2} = \frac{-s_b}{(s_a - s_b)^2}, \\
\frac{\partial t}{\partial s_b} &= \frac{0 - s_a \cdot (-1)}{(s_a - s_b)^2} = \frac{s_a}{(s_a - s_b)^2}.
\end{aligned}
\tag{11}
$$

只要两端符号不变，顶点的位置对 SDF 值是可微的，梯度可以从 mesh 的顶点传回格点上的 SDF，再传回网络。不可微的是**拓扑**：哪些边有交点、连成什么样的面，是符号的离散函数；一个格点的值从负变正时，mesh 的结构会突然改变，这一步没有梯度。实践中这不是致命问题：梯度会把格点值推向“让顶点移到正确位置”的方向，当某个值越过 0 时拓扑随之改变，优化继续进行。另外注意分母：两端的值都接近 0 时，梯度会很大，需要小心数值稳定。

**DMTet** [[3]](#ref-3) 用的是四面体网格上的版本（Marching Tetrahedra）。四面体只有 4 个顶点，符号组合只有 $$2^4 = 16$$ 种，去掉对称后只有 3 种：没有表面、一个三角形、一个四边形（切成两个三角形），**没有任何歧义**，实现简单，在 GPU 上很容易并行。DMTet 再加了两点：

- **可形变的网格**：每个四面体顶点除了 SDF 值，还学一个小的位移 $$\Delta v$$，让网格顶点可以向表面靠拢，有效地提高了表面附近的分辨率。
- **按需细分**：在表面附近把四面体细分，进一步提高分辨率。

Magic3D 的精细阶段和 GET3D 都用 DMTet 从 SDF 得到 mesh（见[全景篇第 3.7 节](/deep-learning/3dgen-overview/#37-magic3d先粗后精)）。它的缺点是四面体网格本身是各向异性的，提取出的三角形里有很多细长的“针状”三角形，形状也会带上四面体网格的方向性。

### 5.7 FlexiCubes

FlexiCubes [[4]](#ref-4) 的目标是：既可微、又能表达尖锐特征、三角形质量又好。它的基础是第 5.5 节的 Dual Marching Cubes（顶点在格子里，拓扑由查表决定，输出是流形），在上面加了几组**每个格子独立的可学习参数**：

- **8 个插值权重 $$\alpha \in \mathbb R^8_{>0}$$**（每个角点一个）：改变边上交点的位置。原来的线性插值式 (7) 变成
  <span id="eq-12"></span>

  $$u_e = \frac{s_i\,\alpha_i\, x_j - s_j\,\alpha_j\, x_i}{s_i\,\alpha_i - s_j\,\alpha_j} \tag{12}$$

  $$\alpha \equiv 1$$ 时就是普通的线性插值。它让交点可以沿边滑动，不再被“场是线性的”这个假设束缚。
- **12 个权重 $$\beta \in \mathbb R^{12}_{>0}$$**（每条边一个）：改变格子里对偶顶点的位置。Dual Marching Cubes 原来取交点的平均，FlexiCubes 改成加权平均
  <span id="eq-13"></span>

  $$v = \frac{\sum_{e} \beta_e\, u_e}{\sum_e \beta_e} \tag{13}$$

  它和 Dual Contouring 的 QEF 起的作用相同（把顶点移到更合适的位置，包括棱角上），但它是一个凸组合，顶点一定在交点围成的凸包里，不会像 QEF 的解那样跑出格子，梯度也稳定。
- **1 个权重 $$\gamma > 0$$**：决定四边形沿哪条对角线切成两个三角形。训练时把四边形切成 4 个三角形（中点由 $$\gamma$$ 加权得到），提取最终 mesh 时选 $$\gamma$$ 乘积较大的那条对角线。
- **每个格点一个形变 $$\delta \in \mathbb R^3$$**：和 DMTet 一样让网格顶点移动，幅度限制在半个格子以内，避免格子翻转。

$$\alpha$$ 和 $$\beta$$ 经过 $$\tanh(\cdot) + 1$$ 映射到 $$(0, 2)$$ 之间。加起来每个格子 21 个标量，再加上每个格点的 SDF 值和形变。所有顶点位置都是这些参数的可微函数，拓扑仍由 SDF 的符号决定。FlexiCubes 还能输出四面体 mesh（把格点、对偶顶点和格子中心连成四面体），用于需要体积网格的仿真。

论文在 32³ 到 128³ 的网格上做了重建实验，FlexiCubes 的法线误差和 Chamfer 距离（见[可用资产篇第 2 节](/deep-learning/3dgen-assets/#2-符号约定)）都比 Marching Cubes 和 DMTet 小，消融显示 $$\beta$$（顶点位置）、形变和 $$\gamma$$（切分方式）都有贡献；分辨率越高，各种方法之间的差距越小 [[4]](#ref-4)。在三维生成里，它是“可微 mesh 解码器”的标准选择：InstantMesh、CRM 从 Triplane 解码出 FlexiCubes 的参数（见[全景篇第 5.2 节](/deep-learning/3dgen-overview/#52-instantmeshzero123-加-flexicubes)），TRELLIS 的 mesh 解码器在稀疏体素上输出它的参数（第 8.3 节），SparseFlex 把它做成了稀疏的高分辨率版本（第 7.4 节）。

> **FlexiCubes 的参数从哪里来？** 它不是一个“提取算法”那么简单：$$\alpha, \beta, \gamma, \delta$$ 要么在逐个物体的优化里学（论文的重建实验），要么由网络预测（TRELLIS 的解码器为每个小格子输出全部参数）。所以它只适合用渲染损失或者其他基于 mesh 的损失训练的系统；用 SDF 回归训练的 vecset 模型没有这些参数，最后还是用 Marching Cubes。

### 5.8 对比

| 方法 | 顶点在哪里 | 需要什么 | 尖锐特征 | 流形 | 可微 | 主要用在 |
|---|---|---|---|---|---|---|
| Marching Cubes | 网格边上，线性插值 | 格点值 | 磨圆，误差 $$O(h)$$ | 是（拓扑正确的实现） | 顶点对格点值可微 | vecset 系模型的推理 |
| Dual Contouring | 格子里，QEF | 格点值 + 交点法线 | 保留 | 不保证 | 一般不用于训练 | 数据处理、O-Voxel |
| Surface Nets | 格子里，交点平均 | 格点值 | 磨圆 | 不保证 | 可微 | 平滑的重建 |
| DMTet | 四面体边上 + 网格形变 | 格点值 + 形变 | 能逼近，三角形质量差 | 是 | 是 | Magic3D、GET3D |
| FlexiCubes | 格子里，可学习的加权平均 | 格点值 + 21 个权重 + 形变 | 能逼近 | 是 | 是 | InstantMesh、TRELLIS、SparseFlex |

## 6. 开放曲面和 UDF

本节讲第 1.2 节留下的问题：衣服、树叶、纸片这类本来就没有厚度的面，怎样表示、怎样提取。

### 6.1 为什么 SDF 表示不了开放曲面

SDF 和 occupancy 都建立在“里面 / 外面”的划分上：零等值面是里外的分界，所以一定是封闭的。一个开放的圆盘不把空间分成两部分，从圆盘的一侧绕过边缘就能走到另一侧，不穿过任何表面。于是：

- 没有一个连续的、在圆盘两侧符号相反的函数（绕过边缘时符号必须变回来，中间一定还有别的零点）；
- 任何基于符号变化的提取（第 5 节的所有方法）都只能得到封闭的表面。

所以 SDF 类模型处理开放曲面只有一个办法：在数据里把它们加厚（第 4.3 节的 UDF 减偏移），生成出来的就是有厚度的“夹层”。对于大多数物体这可以接受；但对衣服、头发片、植物叶片这类资产，夹层会让面数翻倍、法线和贴图出问题，在动画管线里尤其麻烦（衣服的仿真要的是单层面）。

### 6.2 直接用 UDF 为什么难

UDF 对开放曲面有定义，看起来是自然的选择：让网络学 UDF，表面就是 UDF 的零点。但提取时会遇到三个问题：

1. **零点上没有符号变化。** UDF 在表面两侧都是正的，网格边两端的值都大于 0，第 5 节的方法找不到交点。
2. **零点几乎不会出现在格点上。** 表面在两个格点之间穿过时，两个格点的 UDF 都是正的，而真正的零点在它们之间，只能靠别的信息推断。
3. **表面上不可微。** UDF 在表面处是一个“V”字形的尖点，梯度方向在两侧相反。神经网络很难准确拟合这个尖点：它会把 V 字底部拟合成一个圆底，最小值大于 0。网络学出的 UDF 在表面附近往往偏大，阈值取 0 找不到表面，取一个小正数又会得到双层。

### 6.3 从 UDF 直接取面的方法

有几种方法专门处理 UDF 的提取，这里只介绍思路：

- **用梯度推断符号**（[MeshUDF](https://arxiv.org/abs/2111.14549)，ECCV 2022）：表面两侧的 UDF 梯度方向相反（都背离表面）。对一个格子的 8 个角点，比较它们的梯度方向：如果两个角点的梯度大致相反，就认为它们在表面的两侧，给它们赋上相反的“伪符号”，然后照常做 Marching Cubes。它依赖准确的梯度，在表面附近梯度噪声大时会留下洞。
- **学习交点**（[Neural Dual Contouring](https://arxiv.org/abs/2202.01999)，SIGGRAPH 2022）：不靠符号，直接训练一个网络，对每条网格边预测“表面是否从这里穿过”，对每个格子预测顶点位置，再按 Dual Contouring 的方式连接。它不依赖内外的定义，可以输出开放曲面。
- **先双层、再压缩**（DCUDF，SIGGRAPH Asia 2023）：先取 UDF 的一个小偏移等值面（得到第 4.3 节那样的双层“薄饼”），再优化这个双层 mesh，让它向 UDF 的零点收缩，最后把两层合并成一层。

这些方法在开放曲面的重建上效果不错，但都是“先有一个 UDF，再想办法从里面取面”，UDF 本身的问题（零点附近不准）仍然存在。三维生成的主流模型没有走这条路，而是走了另一条：**不用场**。

### 6.4 不用场：直接存表面的几何

第 3.7 节的表格里，最后一行的 O-Voxel 能表示开放曲面，原因是它根本不需要符号：

- **交点和法线直接从 mesh 得到。** Dual Contouring 需要的 Hermite 数据（哪些网格边和表面相交、交点和法线）本来就可以直接从原始 mesh 计算，不需要先算一个场再找符号变化。
- **相交关系直接存下来。** “这条网格边和表面相交”用一个 0/1 标志存储，不靠两端的符号推断。开放曲面的边缘之外，网格边不和表面相交，标志就是 0，那里就不会生成面，表面自然在边缘处结束。

这样表示的形状可以是开放的、非流形的、带内部结构的，原始 mesh 是什么样，表示就是什么样。代价是网络不再输出一个连续的场，而是输出离散的标志和顶点位置；提取也不再是“在场里找等值面”，而是“把预测出的顶点按预测出的连接关系连起来”。这正是 TRELLIS.2 的 O-Voxel 和 Faithful Contouring 的做法，第 7.5、7.6 节详细讲。

## 7. 高分辨率的稀疏提取

本节讲分辨率到 1024³ 以上时怎样做表面提取和数据准备。先算一下稠密网格的代价，再讲由粗到细的查询，然后是四个具体的方法：Sparcubes、SparseFlex、O-Voxel 和 Faithful Contouring。

### 7.1 稠密网格的代价

稠密网格的格点数是 $$(n+1)^3$$：

| $$n$$ | 格点数 | 一个 float32 场的大小 | 和表面相交的格子（估计） |
|---|---|---|---|
| 256 | $$1.7 \times 10^7$$ | 67 MB | 约 $$4 \times 10^5$$ |
| 512 | $$1.3 \times 10^8$$ | 540 MB | 约 $$1.6 \times 10^6$$ |
| 1024 | $$1.1 \times 10^9$$ | 4.3 GB | 约 $$6 \times 10^6$$ |
| 2048 | $$8.6 \times 10^9$$ | 34 GB | 约 $$2.5 \times 10^7$$ |

最后一列按“表面积约为包围盒一个面的 6 倍”粗略估计（$$\approx 6n^2$$），和表面相交的格子只占全部格子的千分之几到万分之几。对 vecset 类模型，问题更严重：每个格点的场值都要通过解码器的交叉注意力计算一次，$$n = 512$$ 就是 1.3 亿次查询。所以高分辨率的提取都要**只在表面附近计算**。

### 7.2 由粗到细的查询

对于能在任意点查询的场（vecset 的解码器），常用的办法是层次化地查询：

1. 在一个粗网格（比如 $$n = 64$$）上查询所有格点。
2. 找出可能和表面相交的格子：两端符号不同，或者 $$\lvert f\rvert $$ 小于一个和格子大小相关的阈值（只看符号变化会漏掉比格子还薄的结构，所以一般用阈值带）。
3. 只把这些格子细分成 8 个子格子，在子格子的格点上查询，重复第 2 步，直到目标分辨率。
4. 在最终的稀疏格子上做 Marching Cubes。

每一级需要查询的格点数和表面积成正比，总查询量从 $$O(n^3)$$ 降到约 $$O(n^2)$$。Hunyuan3D 2.0 后来的加速版本 [FlashVDM](https://arxiv.org/abs/2503.16302) 就用了这种层次化的体积解码，配合其他改动大幅缩短了形状解码的时间。风险是粗网格上漏掉的结构（比如一根比粗格子还细、在粗格点上的值都是正的细杆）在后面的级别里也找不回来。

对于稀疏体素类模型，这个过程是网络本身的结构：解码器每次上采样时预测 8 个子体素中哪些是活跃的，只对活跃的继续计算（TRELLIS.2 的 SC-VAE、Sparc3D 的 Sparconv-VAE 都是这样）。

### 7.3 Sparcubes：稀疏的封闭化

Sparc3D 的 Sparcubes [[7]](#ref-7) 是第 4.3 节 UDF 减偏移的替代方案，分四步：

1. **找活跃体素、算 UDF。** 只保留角点离原始 mesh 足够近（距离小于一个阈值）的体素，在这些体素的格点上计算 UDF，得到一个稀疏的距离场。
2. **泛洪填充定符号。** 从已知在外面的位置（比如包围盒的角）开始做泛洪填充，标出外面的区域 $$T(x) = 0$$、里面 $$T(x) = 1$$，再把 UDF 变成 SDF：$$f(x) = (1 - 2T(x))\, f_{\text{U}}(x)$$。泛洪只用来决定符号，距离仍然是到原始表面的精确距离，不需要偏移 $$\varepsilon$$。
3. **形变。** 网格离散化以后，零等值面不一定正好在原始表面上。Sparcubes 给每个格点一个位移 $$\Delta v$$，把格点沿 UDF 的梯度方向移动（$$x' = x - \eta\,\nabla f_{\text{U}}(x)$$），让提取出的表面贴回原始表面。最终的表示是“稀疏格点 + 每个格点的 SDF + 每个格点的位移”。
4. **可选的渲染精修。** 如果有渲染的深度图和法线图，再用可微渲染优化：$$\mathcal L = \lVert R^{D}(\hat{\mathcal M}) - I^{D} \rVert^2 + \lVert R^{N}(\hat{\mathcal M}) - I^{N} \rVert^2$$，只在可见的体素上计算。

整个过程用 CUDA 实现，在 1024³ 的分辨率下 30 秒内完成，论文称比之前的封闭化流程快约 3 倍。和 Dora 的 UDF 封闭化流程比，在 Objaverse 上重建的 Chamfer 距离（×10⁴）从 4.25 降到 3.09（都是 512 分辨率）[[7]](#ref-7)。它的 VAE（Sparconv-VAE）直接编码和解码这个稀疏的 SDF 加位移，输入和输出是同一种格式，所以论文称它“模态一致”，不需要在点云和场之间转换；推理时提取出 mesh 后，再用一个按最小角逐个三角化的方法补上边界上的小洞。

要注意，Sparcubes 的结果**仍然是封闭的**：开放曲面在泛洪时被当作一层薄壳，论文的图里也说开放曲面会“自动封闭”。它解决的是“偏移 $$\varepsilon$$ 让分辨率减半、丢掉小部件”，不是开放曲面本身。

### 7.4 SparseFlex：稀疏的 FlexiCubes

[SparseFlex](https://arxiv.org/abs/2503.21732)（TripoSF，VAST）把 FlexiCubes 放到稀疏体素上，分辨率到 1024³。两个要点：

- **只用渲染损失训练**：FlexiCubes 可微，监督来自渲染的深度、法线和轮廓，不需要 SDF 的真值，也就不需要封闭化。为了在 1024³ 下放得进显存，训练时只取当前相机视锥里的体素（论文称为按视锥分段训练）。
- **开放曲面**：SDF 的零等值面本来是封闭的，但稀疏结构里没有的体素就不会生成面。把开放曲面边缘以外的体素删掉，等值面就在那里断开，于是可以表示开放的面。

### 7.5 O-Voxel：Flexible Dual Grid

TRELLIS.2 [[9]](#ref-9) 的 O-Voxel 是本文第 5.4 节 Dual Contouring 的一个“去掉场”的版本，加上材质。每个活跃体素 $$i$$ 存：

- **一个对偶顶点 $$v_i$$**：这个体素里表面的代表点。
- **3 个边相交标志 $$\delta_i \in \{0, 1\}^3$$**：以体素最小角点为起点、沿 $$x, y, z$$ 三个方向的 3 条网格边，各自是否和 mesh 相交。每条网格边恰好属于一个体素的这 3 条之一，所以全部的相交关系没有重复地分给了各个体素。
- **四边形的切分权重**：每个四边形沿哪条对角线切成两个三角形（和 FlexiCubes 的 $$\gamma$$ 同样的作用）。
- **材质**：base color（3 个通道）、metallic、roughness、opacity，共 6 个通道（材质见 [PBR 篇第 3.6 节](/deep-learning/3dgen-pbr/#36-金属度-粗糙度工作流)）。

**从 mesh 到 O-Voxel。** 先做体素化得到活跃体素（第 4.7 节）。对每条网格边，直接用几何求交判断它是否和 mesh 的某个三角形相交，得到标志 $$\delta$$、交点 $$q_k$$ 和那个三角形的法线 $$\mathbf n_k$$，这就是 Hermite 数据，完全不需要场。然后每个体素解一个 QEF 得到对偶顶点：

<span id="eq-14"></span>

$$\min_{v}\; \sum_k \big(\mathbf n_k^\top (v - q_k)\big)^2 + \lambda_{\text{bound}} \sum_j d_{L_j}(v)^2 + \lambda_{\text{reg}}\, \lVert v - \bar q \rVert^2 \tag{14}$$

第一项是式 (8) 的切平面距离；第三项是式 (10) 的正则，拉向交点的平均 $$\bar q$$，让 QEF 在秩亏时稳定。第二项是新加的：$$d_{L_j}(v)$$ 是 $$v$$ 到体素里第 $$j$$ 条 **mesh 边界边**（只属于一个三角形的边，即开放曲面的边缘）的距离，$$d_{L_j}(v)^2 = \lVert (v - o_j) - ((v - o_j)^\top d_j)\, d_j \rVert^2$$，其中 $$o_j, d_j$$ 是这条边上的一点和单位方向。这一项把顶点拉到开放曲面的边缘上，让边缘处的形状准确 [[9]](#ref-9)。

**从 O-Voxel 到 mesh。** 对每个 $$\delta = 1$$ 的网格边，它周围 4 个体素的对偶顶点连成一个四边形，按切分权重切成两个三角形。这一步和 Dual Contouring 的第三步完全一样，只是“哪些边相交”不再来自符号，而是直接读标志。材质通过三线性插值相邻体素得到。

论文称 mesh 到 O-Voxel 的转换在单个 CPU 上只要几秒，O-Voxel 到带材质的 mesh 只要几十毫秒，两个方向都不需要优化和渲染 [[9]](#ref-9)。在生成模型里，SC-VAE（见[稀疏体素篇第 5.3 节](/deep-learning/3dgen-sparse/#53-sc-vae全稀疏卷积的压缩)） 把 1024³ 的 O-Voxel 压缩成约 9.6K 个 latent token（空间下采样 16 倍），解码器直接输出每个体素的 $$v, \delta$$、切分权重和材质，再按上面的规则连成 mesh。

**局限。** 一个体素只有一个对偶顶点，比体素还小的细节会走样，比如两个很近的平行面落在同一个体素里，会被合并到同一个顶点上（这和第 5.4 节 Dual Contouring 的非流形问题是同一回事）；论文也提到结果偶尔有小洞。

### 7.6 Faithful Contouring

[Faithful Contouring](https://arxiv.org/abs/2511.04029) [[10]](#ref-10)（FaithC）和 O-Voxel 思路相同，也是“不转换成场、不提取等值面”，分辨率到 2048³ 以上：

- **活跃体素**用分离轴定理的 13 个方向测试找出（第 4.7 节）。
- **锚点**：对每个体素和每个与它相交的三角形，把三角形裁剪到体素里，取裁剪出的多边形的面积加权重心，配上三角形的法线；再用带正则的最小二乘（形式和式 (10) 相同：$$(M^\top M + \lambda I)\, x^* = M^\top d + \lambda \bar c$$，$$\bar c$$ 是重心的平均）求出每个体素的锚点。
- **连接关系**：通过体素之间的半轴线段和原始 mesh 的求交来记录，解码时按这些记录把锚点连成有朝向的面。

论文摘要报告，直接表示时距离误差在 $$10^{-5}$$ 量级，用作 VAE 的重建时，Chamfer 距离比最强的基线降低 93%、F-score 提高 35% [[10]](#ref-10)。它也配了一个稀疏卷积（见[稀疏体素篇第 3.2 节](/deep-learning/3dgen-sparse/#32-子流形稀疏卷积)）加轻量注意力的 VAE。和 O-Voxel 的差别主要在锚点的计算（三角形裁剪的重心 vs 网格边的交点）和连接关系的编码方式。

### 7.7 对比

| 方法 | 存什么 | 需要封闭化 | 开放曲面 | 分辨率 | 提取方式 |
|---|---|---|---|---|---|
| 稠密网格 + MC | 格点 SDF / occupancy | 要 | 不能 | 一般 ≤ 512 | Marching Cubes |
| 层次化查询（FlashVDM 等） | 场（按需查询） | 要 | 不能 | 512 以上 | 稀疏格子上的 MC |
| Sparcubes [[7]](#ref-7) | 稀疏格点 SDF + 位移 | 内部做（泛洪） | 不能（自动封闭） | 1024 | 稀疏 MC，补洞 |
| SparseFlex | 稀疏 FlexiCubes 参数 | 不要（渲染监督） | 能（删体素） | 1024 | FlexiCubes |
| O-Voxel [[9]](#ref-9) | 对偶顶点 + 边相交标志 + 材质 | 不要 | 能 | 1024–1536 | 直接连接 |
| Faithful Contouring [[10]](#ref-10) | 锚点 + 连接记录 | 不要 | 能 | 2048+ | 直接连接 |

> **最新进展（2026 年 11 月）。** 稀疏结构之上还在出现新的工作。例如 [SPAC](https://arxiv.org/abs/2611.28913)（2026-11-24）在稀疏 SDF 体素的 VQ-VAE（见[VAE 篇第 7 节](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent)）之上，用一种三维的 BPE（见[LLM 基础第 4.2 节](/deep-learning/llm-basics/#42-bpe-的训练)）合并反复出现的相邻图案，再按 Morton 顺序把体素排成序列交给 LLM，序列长度平均缩短 45.4%；它解决的是“怎样把稀疏体素变成短序列”，提取仍然依赖 SDF。[Direct3D-V3](https://arxiv.org/abs/2611.26511)（SIGGRAPH Asia 2026）则不用 VAE，直接在 TSDF 体素上做 flow matching，只在粗 mesh 给出的表面 patch 上计算，最后用 Marching Cubes 取面。两者都只读了摘要。

## 8. 主流模型怎样得到 mesh

本节把前面几节放回具体的模型里：每个模型的训练数据怎样准备、解码器输出什么、最后怎样取出 mesh。这些模型本身（VAE 和生成模型的结构）是本系列第 3、4 篇的内容，这里只看几何的“进”和“出”。

### 8.1 Hunyuan3D 2.0 / 2.1

- **数据**：按 Sparc3D 的归纳，用的是 UDF 减偏移的封闭化流程 [[7]](#ref-7)。
- **VAE 输入**：均匀采样的表面点，加上在棱角处重要性采样的点，都带法线。两组点分别做 FPS 得到查询，拼接后经过交叉注意力和自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）编码成 vecset latent（发布版最长 3072 个 token）[[11]](#ref-11)。
- **解码器输出**：先做自注意力，再让三维网格上的点作为查询做交叉注意力，输出 SDF。
- **取 mesh**：在网格上查询 SDF，Marching Cubes。默认分辨率在几百的量级，FlashVDM 用层次化解码加速（第 7.2 节）。之后去掉小的漂浮碎片、减面，再交给贴图模型。
- 2.1 版的形状部分结构相同，开源了训练代码和 VAE 编码器。

### 8.2 TripoSG

- **数据**：从 Objaverse(XL) 和 ShapeNet 中处理出约 200 万个样本。封闭化在 512³ 上算 UDF，用 $$3/512$$ 的阈值做 Marching Cubes，就是第 4.3 节的流程 [[6]](#ref-6)。
- **VAE 输入**：每个样本 20,480 个带法线的表面点，FPS 选出 512 或 2048 个查询（多分辨率训练，推理时可以外推到 4096 个）。
- **解码器输出**：TSDF，而不是 occupancy，理由是 occupancy 会产生阶梯状的走样（第 3.3 节）。损失是 SDF + 表面法线余弦（权重 10）+ eikonal（0.1）+ KL（0.001）。
- **取 mesh**：在网格上查询 TSDF，Marching Cubes。

CLAY 的流程类似，区别是用 occupancy、用基于可见性的规则封闭化，在 512³ 上做 Marching Cubes 后再用现成的工具转成四边形面。

### 8.3 TRELLIS

- **数据**：不需要封闭化。每个资产渲染 150 张图，体素化到 64³，活跃体素的特征是多视角 DINOv2 特征的平均 [[8]](#ref-8)。
- **mesh 解码器**：结构化 latent（见[稀疏体素篇第 4.1 节](/deep-learning/3dgen-sparse/#41-slat稀疏体素上的结构化-latent)） 先经过两层稀疏卷积上采样到 256³（每个 64³ 的体素对应 4³ 个小格子），每个小格子输出 FlexiCubes 的全部参数（格点的 SDF、形变和权重）。
- **监督**：对 FlexiCubes 提取出的 mesh 做可微渲染，用深度图和法线图监督。所以训练数据不需要 SDF 真值，但输出仍然是 SDF 的等值面，开放曲面会被封闭。
- **取 mesh**：推理时直接跑 FlexiCubes。TRELLIS 导出 GLB 时用这个 mesh 当几何，再把 3D 高斯解码器的外观烘焙（见[UV 和贴图篇第 6.1 节](/deep-learning/uv-texture/#61-通用流程)）成贴图，中间还有去碎片、补洞、减面等后处理。

### 8.4 TRELLIS.2

- **数据**：不需要封闭化。mesh 直接转成 O-Voxel（第 7.5 节），几何和材质一起。生成模型的训练数据约 80 万个资产，每个资产渲染 16 个视角当条件图。
- **VAE**：全稀疏卷积的 SC-VAE，1024³ 的 O-Voxel 压缩成约 9.6K 个 token。训练先在低分辨率直接回归 O-Voxel 的参数（顶点用 MSE，相交标志和剪枝 mask 用二分类交叉熵，材质用 L1），再在高分辨率加渲染的 mask、深度、法线损失。
- **取 mesh**：解码出每个活跃体素的对偶顶点、相交标志、切分权重和材质，直接连成带材质的 mesh。1536³ 的结果是级联得到的：把 1024³ 的结果降采样成稀疏结构，再跑一遍几何生成。
- **能表示**：开放曲面、非流形、内部结构。局限见第 7.5 节。

### 8.5 后处理

无论用哪种提取方法，交付之前通常还有几步：

- **去碎片**：去掉面积很小的孤立连通分量（生成模型常在远处留下漂浮的小块）。注意不要像数据封闭化那样“只保留最大分量”，否则会丢掉合法的小部件。
- **补洞**：沿边界找出洞的边环，逐个三角化（Sparc3D 每次选夹角最小的顶点切掉一个三角形）。
- **减面**：Marching Cubes 的结果面数大、三角形大小均匀，一般用基于 QEM 的减面（和 QEF 是同一个二次型，第 5.4 节）降到几万个面，平坦区域的面会被大量合并。
- **重拓扑**：需要规整的四边形布线、方便 UV（见[UV 和贴图篇第 3.1 节](/deep-learning/uv-texture/#31-每个角一个-uv接缝和顶点拆分)）和绑定时，用自动重拓扑工具或者自回归 mesh 模型（[本系列第 6 篇](/deep-learning/3dgen-assets/)）。

### 8.6 对比

| 模型 | 封闭化 | VAE 输入 | 解码器输出 | 监督 | 取 mesh | 开放曲面 |
|---|---|---|---|---|---|---|
| CLAY | 可见性判定 | 2048–8192 个表面点 | occupancy | 查询点的 occupancy | 512³ MC，再转四边形 | 不能 |
| Hunyuan3D 2.0 / 2.1 [[11]](#ref-11) | UDF 减偏移 | 均匀点 + 棱角重要性采样点 | SDF | 查询点的 SDF | MC（层次化解码加速） | 不能 |
| TripoSG [[6]](#ref-6) | UDF 减偏移（512³，阈值 3/512） | 20,480 个表面点 | TSDF | SDF + 法线 + eikonal | MC | 不能 |
| Direct3D-S2 / Sparc3D | 稀疏 SDF（Sparc3D 用 Sparcubes） | 稀疏 SDF 体素 | 稀疏 SDF（+ 位移） | 体素上的 SDF 回归 | 稀疏 MC | 不能 |
| TRELLIS [[8]](#ref-8) | 不需要 | 64³ 体素 + DINOv2 特征 | 256³ 的 FlexiCubes 参数 | 渲染的深度、法线 | FlexiCubes | 不能（等值面封闭） |
| TRELLIS.2 [[9]](#ref-9) | 不需要 | O-Voxel | O-Voxel | 直接回归 + 渲染 | 直接连接 | 能 |

一个趋势很明显：早期的 vecset 模型把所有麻烦都推到数据端（必须封闭化），提取端用最简单的 Marching Cubes；稀疏体素模型先是用可微的 FlexiCubes 去掉了对 SDF 真值的依赖，再用 O-Voxel 去掉了对任何场的依赖，数据端和提取端都变成了“直接对 mesh 做几何计算”。

## 9. 实验：Marching Cubes 和 Dual Contouring

本节用 NumPy 从头实现 Dual Contouring（二维和三维），在解析的 SDF 上和 Marching Cubes 对比，再演示第 4.3 节的 UDF 双层问题。场是解析的，没有任何网络，所以结果只反映提取算法本身的误差：真实模型里，场本身的误差（网络拟合不准、棱角被平滑）会叠加在上面。Marching Cubes 用 scikit-image 的实现（Lewiner 的 Marching Cubes 33）。全部实验在 4 个 CPU 线程上约 9 秒跑完。

### 9.1 设置

- **形状**：
  - 立方体：半边长 0.5，绕 $$z$$ 轴转 30°、再绕 $$x$$ 轴转 20°，让 12 条棱都不和网格对齐。用式 (4) 的精确 SDF（先把点转到立方体自己的坐标系）。
  - 球：半径 0.6，精确 SDF $$\lVert x\rVert - 0.6$$，作为没有尖锐特征的对照。
  - 开放的圆盘：半径 0.6，过原点、法线是立方体的一个面法线，只有 UDF。
- **网格**：$$[-1, 1]^3$$，$$n = 16, 32, 64$$，格子边长 $$h = 2/n$$。两种方法用同一组格点值。
- **Dual Contouring**：交点用式 (7)，法线用 SDF 的中心差分梯度，QEF 用式 (10)，$$\lambda = 0.02$$，解截断到格子里，四边形固定沿一条对角线切开。
- **指标**（在提取出的 mesh 上按面积采 30 万个点）：
  - **表面误差**：采样点的 $$\lvert f\rvert $$ 的平均（精确 SDF 就是到真实表面的距离）；
  - **棱边误差**：在立方体的 12 条棱上取 2 万个点，每个点到 mesh 采样点的最近距离的平均；
  - **法线误差**：每个面的法线和面中心处真实法线的夹角的平均；
  - **Chamfer 距离**：表面误差和“真实表面上 20 万个点到 mesh 的距离”的平均。

棱边误差和 Chamfer 距离用的是 mesh 上的离散采样点，自身有约 0.003 的采样误差（30 万个点在面积约 6 的表面上的平均间距），所以它们在最高分辨率时会接近这个下限；表面误差没有这个问题。

### 9.2 最小版本：二维的 Dual Contouring

先在二维里把三步走一遍。下面的代码对一个旋转 25° 的正方形（精确 SDF）做 Dual Contouring：对每条符号不同的网格边求交点和法线，把 $$\mathbf n\mathbf n^\top$$ 和 $$\mathbf n(\mathbf n^\top u)$$ 累加到边两侧的两个格子里，解正则化的 QEF（式 (10)），再把每条相交边两侧格子的顶点连成线段。

```python
import numpy as np

LO, HI = -1.0, 1.0

def sdf_square(p, a=0.5, deg=25.0):            # 式 (4) 的二维版，先转到正方形自己的坐标系
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    q = np.abs(p @ np.array([[c, -s], [s, c]])) - a
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)

def grad(f, p, eps=1e-5):                       # 中心差分；对 SDF 就是单位外法线
    g = np.zeros_like(p)
    for k in range(p.shape[-1]):
        d = np.zeros(p.shape[-1]); d[k] = eps
        g[..., k] = (f(p + d) - f(p - d)) / (2 * eps)
    return g

def dual_contour_2d(f, n, lam=0.02):
    xs = np.linspace(LO, HI, n + 1); h = xs[1] - xs[0]
    F = f(np.stack(np.meshgrid(xs, xs, indexing="ij"), -1))       # 格点值 s_i, (n+1, n+1)
    ATA = np.zeros((n, n, 2, 2)); ATb = np.zeros((n, n, 2))       # 每个格子的 QEF，式 (9)
    cnt = np.zeros((n, n)); msum = np.zeros((n, n, 2))
    edges = []
    for axis in range(2):                        # 沿 x、沿 y 的两组网格边
        s0 = [slice(None)] * 2; s1 = [slice(None)] * 2
        s0[axis] = slice(0, n); s1[axis] = slice(1, n + 1)
        a, b = F[tuple(s0)], F[tuple(s1)]        # 每条边两端的值
        cross = (a < 0) != (b < 0)               # 符号不同：表面从这条边穿过
        idx = np.argwhere(cross)
        t = a[cross] / (a[cross] - b[cross])     # 式 (7)，tau = 0
        u = LO + h * idx.astype(float); u[:, axis] += t * h        # 交点 u_k
        nrm = grad(f, u); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        o = 1 - axis
        for uk, nk, i0 in zip(u, nrm, idx):
            cells = []
            for d in (-1, 0):                    # 二维里一条边两侧各有一个格子
                c = i0.copy(); c[o] += d
                if 0 <= c[o] < n:
                    c = tuple(c); cells.append(c)            # 元组下标，不是数组（数组会变成花式索引）
                    ATA[c] += np.outer(nk, nk); ATb[c] += nk * (nk @ uk)
                    cnt[c] += 1; msum[c] += uk
            if len(cells) == 2:
                edges.append(cells)
    act = cnt > 0
    ubar = msum[act] / cnt[act][:, None]         # 交点的平均（mass point）
    V = np.zeros((n, n, 2))
    V[act] = np.linalg.solve(ATA[act] + lam * np.eye(2),           # 式 (10)
                             (ATb[act] + lam * ubar)[..., None])[..., 0]
    return np.array([[V[a], V[b]] for a, b in edges])              # 每条相交边 -> 一条线段

segs = dual_contour_2d(sdf_square, 10)
err = np.abs(sdf_square(np.unique(segs.reshape(-1, 2), axis=0)))  # 顶点到真实边界的距离
print(len(segs), "segments; |sdf| median %.1e, max %.4f, > 1e-6: %d" % (
      np.median(err), err.max(), (err > 1e-6).sum()))
```

输出 28 条线段。顶点到真实边界距离的中位数约 $$2 \times 10^{-13}$$：绝大多数顶点精确地落在正方形的边上，包括 4 个角点；有 12 个顶点偏离了，最多 0.009（格子宽 0.2）。它们所在的格子离某个角很近，但格子里被穿过的边上的交点都来自同一条边线，$$A^\top A$$ 的秩只有 1，QEF 只知道“在这条线上”，于是顶点落在这条线越过角点的延长线上。这是 Dual Contouring 的一个真实局限：只有当一个格子里的交点“看到”了棱两侧的面，它才能把顶点放到棱上。下图左边是同一组格点值上的 Marching Squares（第 5.1 节），右边是上面的代码；灰色虚线是真实的正方形，实心点是里面的格点。

<figure>
<img src="/deep-learning/assets/3dgen-mesh/ms_vs_dc_2d.png" alt="旋转正方形上 Marching Squares 和 Dual Contouring 的对比">
<figcaption>图 3：10 × 10 网格上的旋转正方形。左：Marching Squares 的顶点都在网格边上，4 个角都被削掉；右：Dual Contouring 的顶点在格子内部，由交点和法线解 QEF 得到，角点处的顶点正好落在角上。</figcaption>
</figure>

### 9.3 三维的 Dual Contouring

三维的版本结构相同，有两处变化：一条网格边周围有 4 个格子（而不是 2 个），连接时得到四边形；累加用 `np.add.at` 批量完成。连接时按固定的顺序取边周围的 4 个格子，再用面法线和交点法线的点积决定是否翻转顶点顺序，保证所有面朝外。

```python
def dual_contour(f, n, lam=0.02, clamp=True):
    F, h = sample_grid(f, n)                                    # 格点值，(n+1, n+1, n+1)
    ATA = np.zeros((n, n, n, 3, 3)); ATb = np.zeros((n, n, n, 3))
    cnt = np.zeros((n, n, n)); msum = np.zeros((n, n, n, 3))
    quads, qnorm = [], []
    for axis in range(3):
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3
        s0[axis] = slice(0, n); s1[axis] = slice(1, n + 1)
        a, b = F[tuple(s0)], F[tuple(s1)]
        cross = (a < 0) != (b < 0)
        idx = np.argwhere(cross)                                # 每条相交边的起点
        t = a[cross] / (a[cross] - b[cross])
        u = LO + h * idx.astype(float); u[:, axis] += t * h     # 交点，式 (7)
        nrm = grad(f, u); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        o1, o2 = [k for k in range(3) if k != axis]
        ring = [(-1, -1), (0, -1), (0, 0), (-1, 0)]             # 边周围 4 个格子，按环的顺序
        cells = np.zeros((len(idx), 4, 3), int)
        for r, (d1, d2) in enumerate(ring):
            c = idx.copy(); c[:, o1] += d1; c[:, o2] += d2
            cells[:, r] = c
        ok = np.all((cells >= 0) & (cells < n), axis=(1, 2))    # 去掉网格边界上的边
        for r in range(4):                                      # 累加到 4 个格子的 QEF
            ci = tuple(cells[:, r][ok].T)
            np.add.at(ATA, ci, nrm[ok][:, :, None] * nrm[ok][:, None, :])
            np.add.at(ATb, ci, nrm[ok] * np.sum(nrm[ok] * u[ok], -1, keepdims=True))
            np.add.at(cnt, ci, 1); np.add.at(msum, ci, u[ok])
        quads.append(cells[ok]); qnorm.append(nrm[ok])
    act = cnt > 0
    ubar = msum[act] / cnt[act][:, None]
    v = np.linalg.solve(ATA[act] + lam * np.eye(3), (ATb[act] + lam * ubar)[..., None])[..., 0]
    if clamp:                                                   # 顶点不许离开自己的格子
        lo = LO + h * np.argwhere(act)
        v = np.clip(v, lo, lo + h)
    vid = -np.ones((n, n, n), int); vid[act] = np.arange(act.sum())
    quads = np.concatenate(quads); qnorm = np.concatenate(qnorm)
    Q = vid[quads[..., 0], quads[..., 1], quads[..., 2]]        # (m, 4) 顶点编号
    qn = np.cross(v[Q[:, 1]] - v[Q[:, 0]], v[Q[:, 2]] - v[Q[:, 0]])
    flip = np.sum(qn * qnorm, -1) < 0                           # 面法线要和梯度同向
    Q[flip] = Q[flip][:, ::-1]
    return v, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])  # 四边形切成两个三角形
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 6–14 行（沿三轴找符号翻转边）**：`s0`/`s1` 沿 `axis` 错开一位切片，得到所有平行于该轴的网格边两端场值 `a, b`；`(a < 0) != (b < 0)` 挑出穿过零等值面的边，按式 (7) 线性插值出交点 `u` 并用中心差分求单位法线 `nrm`。
- **第 15–27 行（邻接四格累加 QEF）**：每条三维网格边被周围 `ring` 指定的 4 个格子按环顺序共享；用 `np.add.at`（而非 `+=`，避免重复索引覆盖）把每条边的 $$\mathbf n\mathbf n^\top$$、$$\mathbf n(\mathbf n^\top u)$$ 与交点坐标累加到对应格子的 `ATA`、`ATb`、`msum` 中。
- **第 28–33 行（批量求解与截断）**：只对有交点的活跃格子 `act` 批量解 $$3 \times 3$$ 线性方程组式 (10)；`clamp=True` 时将跑出格子边界的顶点截断回所在体素 `[lo, lo + h]` 内。
- **第 34–40 行（朝向校正与三角化）**：给活跃格子分配顶点编号 `vid`，查出每条相交边对应四边形的 4 个顶点 `Q`，用前三条边叉积得到的面法线 `qn` 与交点梯度 `qnorm` 做点积——若反向则倒序翻转 `Q[flip]`，最后沿对角线把每个四边形拆成两个三角形。

</details>

`sample_grid` 在 $$(n+1)^3$$ 个格点上求场值。对比用的 Marching Cubes 是一行：`skimage.measure.marching_cubes(F, level=0, spacing=(h, h, h))`，返回的顶点再平移 $$-1$$。

> **易错点**
> - **格子编号和边编号差一位。** 沿 $$x$$ 的边 $$(i, j, k)$$ 连接格点 $$(i, j, k)$$ 和 $$(i+1, j, k)$$，它周围的 4 个格子是 $$(i, j-1, k-1)$$、$$(i, j, k-1)$$、$$(i, j, k)$$、$$(i, j-1, k)$$，即另外两个方向上各取 $$-1$$ 和 $$0$$；4 个格子要按环的顺序排，否则四边形会自相交。
> - **网格边界。** 贴着网格边界的边周围不满 4 个格子，直接丢掉。物体要离边界至少一个格子（归一化时留余量），否则表面会在边界处开口。
> - **`np.add.at` 而不是 `+=`。** 同一个格子在一批里会被多条边累加，`ATA[ci] += ...` 对重复的下标只加一次。
> - **QEF 的 $$\lambda$$ 和法线的尺度有关。** 法线必须先归一化；$$\lambda$$ 太大，顶点被拉向交点平均，棱角又会变圆（$$\lambda \to \infty$$ 就是 Surface Nets）；太小，平坦区域的解在数值上不稳定。
> - **截断会改变棱角。** QEF 的解在角点附近常常落在格子外面，截断以后顶点不再精确在角上。本实验里 $$n = 16, 32, 64$$ 时分别有 58、100、186 个顶点被截断（约 11%、5%、2%），都在棱和角附近。
> - **朝向。** 用“哪一端在里面”或者“面法线和梯度同向”决定顶点顺序；朝向错了，有符号体积会变成负数，渲染时开背面剔除会看不见。

### 9.4 结果：立方体和球

下图是 $$n = 16$$ 时两种方法在旋转立方体上的结果。Marching Cubes 的棱是一圈锯齿和斜切面，角被削掉；Dual Contouring 的棱和角基本是直的，只在少数几个顶点被截断的地方有小的凹凸。

<figure>
<img src="/deep-learning/assets/3dgen-mesh/mc_vs_dc_cube.png" alt="旋转立方体上 Marching Cubes 和 Dual Contouring 的结果">
<figcaption>图 4：同一组 16³ 格点值上的 Marching Cubes（左）和 Dual Contouring（右），立方体的棱不和网格对齐。两者的面数几乎相同（1080 和 1084）。</figcaption>
</figure>

数值结果（立方体；距离的单位和坐标相同，立方体边长为 1）：

| $$n$$ | 方法 | 面数 | 表面误差 | 棱边误差 | 棱边误差 / $$h$$ | 法线误差 | 面积（真值 6） |
|---|---|---|---|---|---|---|---|
| 16 | Marching Cubes | 1,080 | 0.00478 | 0.0436 | 0.35 | 9.2° | 5.565 |
| 16 | Dual Contouring | 1,084 | 0.00164 | 0.0107 | 0.09 | 4.1° | 5.868 |
| 32 | Marching Cubes | 4,408 | 0.00131 | 0.0235 | 0.38 | 5.3° | 5.773 |
| 32 | Dual Contouring | 4,412 | 0.00056 | 0.0065 | 0.10 | 2.7° | 5.944 |
| 64 | Marching Cubes | 17,832 | 0.00031 | 0.0116 | 0.37 | 2.4° | 5.885 |
| 64 | Dual Contouring | 17,836 | 0.00012 | 0.0042 | 0.13 | 1.0° | 5.965 |

<figure>
<img src="/deep-learning/assets/3dgen-mesh/mc_vs_dc_curves.png" alt="棱边误差、法线误差和 Chamfer 距离随分辨率的变化">
<figcaption>图 5：三个指标随分辨率的变化（对数坐标）。实线是立方体，虚线是球。立方体上 Dual Contouring 在三个指标上都更好，棱边误差差 2.8–4 倍；球上两种方法的法线误差几乎重合。</figcaption>
</figure>

几点观察：

1. **Marching Cubes 的棱边误差和 $$h$$ 成正比。** 棱边误差除以 $$h$$ 在三个分辨率下都是 0.35–0.38，正是第 5.3 节说的 $$O(h)$$：分辨率翻倍，棱上的误差只减半。Dual Contouring 的棱边误差小 2.8–4 倍；它的“误差 / $$h$$”随分辨率略有上升，是因为 $$n = 64$$ 时已经接近采样误差的下限（约 0.003，第 9.1 节），不是方法本身变差了。
2. **面数一样，差别在顶点位置。** 两种方法的连接关系都由符号决定，面数几乎相同（相差的 2–4 个面来自网格边界处的处理）。Dual Contouring 的改进完全来自“顶点放在哪里”。
3. **Marching Cubes 的面积偏小。** 被削掉的棱和角让总面积少了 1.9%（$$n = 64$$），Dual Contouring 只少 0.6%（剩下的差距主要来自被截断的角）。
4. **平坦区域和光滑曲面上差别不大。** 球上两种方法的法线误差几乎相同（$$n = 64$$ 时都是 0.8°），表面误差都按 $$O(h^2)$$ 下降（分辨率翻倍，误差约降为四分之一）。Dual Contouring 的表面误差也更小一些（$$n = 64$$ 时 0.00009 对 0.00032），因为它的顶点在曲面上，而 Marching Cubes 的顶点在网格边上的弦上。尖锐特征才是两者的主要区别。

### 9.5 结果：UDF 双层和薄片

**开放圆盘的 UDF 减偏移。** 对圆盘的 UDF 在 $$n = 64$$ 上取 $$f_{\text{U}} = \varepsilon$$ 的等值面（第 4.3 节）：

| $$\varepsilon$$ | 面数 | 连通分量 | 面积 / 圆盘面积 | 在圆盘上方的采样点比例 |
|---|---|---|---|---|
| $$0.5h$$ | 6,980 | 1 | 2.16 | 50.1% |
| $$h$$ | 7,632 | 1 | 2.32 | 50.0% |
| $$2h$$ | 8,896 | 1 | 2.69 | 50.0% |

圆盘变成了一个只有一个分量的“薄饼”：一半的面在圆盘上方，一半在下方，面积是原来的两倍多（多出的部分是边缘处的圆弧），$$\varepsilon$$ 越大越厚。只保留最大分量对这种情况没有帮助，这一层“夹心”会原样进入训练数据。

**封闭球的 UDF 减偏移。** 球（半径 0.6）的 UDF 在 $$\varepsilon = h$$ 处得到 2 个连通分量，平均半径 0.631 和 0.569，正好是 $$0.6 \pm h$$（$$h = 0.031$$）。保留最大分量后，球被吹胖了一个格子。

**比格子还薄的片。** 把圆盘加厚成半厚度为 $$t$$ 的薄片（SDF 为 $$f_{\text{U}} - t$$），在 $$n = 32$$ 上做 Marching Cubes：$$t = 0.5h$$ 时得到 1 个分量；$$t = 0.25h$$ 时碎成了 3 个分量，薄片上出现了洞。原因是薄片比格子还薄时，很多格点同时落在薄片的两侧外面，符号变化被漏掉。这就是第 4.3 节说的“比 $$\varepsilon$$ 薄的结构会出问题”，也是第 7.2 节层次化查询要用阈值带而不只看符号变化的原因。

### 9.6 代码检查

下面这组检查在 `check` 里运行，不到 1 秒：

```python
# 1. 精确 SDF：立方体中心的值是 -0.5；角点外侧的点，距离等于到角点的距离
assert abs(sdf_box(np.zeros(3)) + 0.5) < 1e-12
c = box_corners()[0]
assert abs(sdf_box(1.5 * c) - 0.5 * np.linalg.norm(c)) < 1e-9

# 2. 自己写的 Marching Squares 和 scikit-image 的 find_contours 给出同样长度的曲线
F, h = sample_grid(lambda p: np.linalg.norm(p, axis=-1) - 0.6, 20, dim=2)
segs = marching_squares(F, h)
L_ours = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=-1).sum()
L_sk = sum(np.linalg.norm(np.diff(c, axis=0), axis=-1).sum() * h for c in find_contours(F, 0.0))
assert abs(L_ours - L_sk) < 1e-9

# 3. Dual Contouring 的顶点在立方体的面上（到机器精度）
v, fa = dual_contour(sdf_box, 16)[:2]
assert np.median(np.abs(sdf_box(v))) < 1e-9

# 4. 输出是封闭的流形：每条边恰好被两个面使用
e = np.sort(np.concatenate([fa[:, [0, 1]], fa[:, [1, 2]], fa[:, [2, 0]]]), axis=1)
_, counts = np.unique(e, axis=0, return_counts=True)
assert np.all(counts == 2)

# 5. 朝向正确：有符号体积接近立方体的体积 1
tri = v[fa]
vol = np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6
assert abs(vol - 1.0) < 0.02          # 实测 0.985，差的部分是被截断的角
```

第 4 条检查对旋转的立方体成立，是因为它的表面在每个格子里只有一片；第 5.4 节说的非流形情况（两片表面穿过同一个格子）在这个形状上不会出现。

### 9.7 局限

- **场是解析的。** 实验里的 SDF 和法线都是精确的。网络输出的场在棱角处本身就是圆的、梯度也有噪声，这时 Dual Contouring 的优势会变小，甚至因为错误的法线把顶点放歪。所以本实验说明的是“提取这一步本身会损失多少”，不是“换成 Dual Contouring 生成模型的结果就会变好”。要让棱角真正变尖，数据端（第 4.6 节的棱边采样）、模型和提取三处都要照顾到。
- **只有一种尖锐形状。** 立方体的棱是 90°，更锐利或更钝的角、细小的结构没有测试。
- **没有比较 FlexiCubes 和 O-Voxel。** FlexiCubes 需要优化或网络预测它的权重，O-Voxel 需要从 mesh 求交，都不是“给定一个场就能比”的方法。
- **Marching Cubes 用的是库实现。** 没有逐个实现 256 种情况的表，第 9.6 节只验证了二维的 Marching Squares。

## 10. 总结

| 环节 | 做法 | 解决什么 | 留下什么问题 |
|---|---|---|---|
| 表示 | occupancy / SDF / TSDF | 网络容易学，大小固定 | 需要内外，表示不了开放曲面 |
| 表示 | UDF | 对任何 mesh 都有定义 | 零点无符号变化，难提取 |
| 表示 | 稀疏体素 + 几何参数 | 只在表面附近存储，分辨率到 1024³ 以上 | 网络结构更复杂 |
| 数据 | 内外判定（射线、环绕数、泛洪、可见性） | 给 SDF 定符号 | 对有洞、自相交的 mesh 不可靠 |
| 数据 | UDF 减偏移 + MC + 保留最大分量 | 任何 mesh 都能变封闭，简单、可批量 | 分辨率减半、丢小部件、开放面变夹层 |
| 数据 | Sparcubes | 1024³ 下不加偏移地封闭化，30 秒内 | 结果仍然封闭 |
| 数据 | 表面采样 + FPS；均匀 / 近表面 / 表面查询点 | VAE 的输入和监督 | 棱角处的点太少 |
| 数据 | Dora 棱边采样 | 让编码器看到棱 | 只改善输入，不改变提取 |
| 提取 | Marching Cubes | 简单、封闭、流形 | 棱角误差 $$O(h)$$ |
| 提取 | Dual Contouring + QEF | 顶点在格子内，保留棱角 | 顶点可能出格、非流形、依赖法线 |
| 提取 | DMTet、FlexiCubes | 可微，可用渲染损失训练 | 只能得到等值面（封闭） |
| 提取 | O-Voxel、Faithful Contouring | 不用场，开放曲面、内部结构都能表示 | 比体素小的细节会走样 |

几条主线：

- **数据端和提取端是耦合的。** 数据被加厚，模型就学会加厚；数据只有 512³，提取再精细也没有用。
- **棱角的误差来自“顶点只能在网格边上”。** Marching Cubes 在棱上的误差是 $$O(h)$$，Dual Contouring 用法线解 QEF 把顶点放到切平面的交点上，第 9 节的实验里棱边误差小 3–4 倍。
- **符号是很多麻烦的根源。** SDF 需要符号，所以需要封闭化，所以开放曲面要被加厚；UDF 没有符号，所以难提取。O-Voxel 把“哪些边和表面相交”直接存成标志，绕开了符号。
- **领域的走向**：从“稠密场 + Marching Cubes”（vecset 系）到“稀疏体素 + 可微的 FlexiCubes”（TRELLIS），再到“稀疏体素 + 不用场的对偶网格”（TRELLIS.2、Faithful Contouring）。

## 11. 自检

1. 生成模型为什么一般不直接输出 mesh，而是学习一个场？
2. 一个“好”的 mesh 要满足哪些性质？怎样用“每条边被几个面使用”检查封闭和流形？
3. occupancy、SDF、TSDF、UDF 各自存什么？TripoSG 为什么从 occupancy 换成了 TSDF？
4. 写出 SDF 的 eikonal 性质。在立方体的棱外侧，SDF 的梯度是什么样的？
5. 射线奇偶、广义环绕数、泛洪填充分别怎样判定内外？各自在什么情况下会出错？
6. 描述“UDF 减偏移再做 Marching Cubes、保留最大分量”的封闭化流程。它对封闭的球和开放的圆盘分别得到什么？Sparc3D 指出了它的哪些代价？
7. 在三角形上均匀采样一个点时，为什么要对 $$r_1$$ 开根号？
8. VAE 的查询点通常分哪几类？各自起什么作用？
9. Dora 的棱边采样做了什么？它为什么不能单独解决“棱角被磨圆”的问题？
10. Marching Cubes 为什么会磨圆不和网格对齐的棱？误差和格子大小是什么关系？
11. 写出 Dual Contouring 的 QEF 和正规方程。$$A^\top A$$ 的秩分别为 1、2、3 时，解的几何意义是什么？为什么要加 $$\lambda\lVert v - \bar u\rVert^2$$？
12. Marching Cubes 的顶点对格点值可微吗？哪一部分不可微？
13. FlexiCubes 在 Dual Marching Cubes 上加了哪几组参数，分别控制什么？它和 Dual Contouring 的 QEF 相比有什么好处？
14. 为什么 SDF 表示不了开放曲面？UDF 为什么难以提取？
15. O-Voxel 存什么？它的 QEF 比 Dual Contouring 多了哪一项，为什么？它从 mesh 得到 Hermite 数据时为什么不需要场？
16. 比较 Hunyuan3D、TripoSG、TRELLIS、TRELLIS.2 的训练数据准备和取 mesh 的方式。

<details markdown="1">
<summary>参考答案</summary>

1. mesh 的大小不定、连接关系是离散的组合结构、同一个形状有无数种 mesh，都不适合网络的固定形状输出和梯度学习。场是定义在整个空间上的连续函数，大小固定，两个形状的差别可以直接用场的差别衡量；需要 mesh 时再用表面提取算法得到。
2. 封闭、流形、朝向一致、没有自相交、保留尖锐特征、三角形质量好（第 1.2 节）。把所有面的三条边取出来：封闭的流形 mesh 每条无向边恰好出现两次；出现一次的是边界（洞或开放曲面的边缘），三次以上是非流形边。
3. occupancy 存内外的 0/1；SDF 存到表面的有向距离（里面为负）；TSDF 是截断到 $$[-\delta_{\text T}, \delta_{\text T}]$$ 的 SDF；UDF 存无符号距离。occupancy 的标签在表面处是一个跳变，网络输出的表面只能精确到采样点之间，TripoSG 观察到阶梯状的走样；SDF 在表面附近是连续的距离，表面定位更准。
4. $$\lVert\nabla f\rVert = 1$$。在棱外侧，最近点在棱上，梯度从棱指向这个点，方向在两个面的法线之间连续变化（第 3.8 节的例子里是 $$(0.707, 0.707, 0)$$）。
5. 射线奇偶数射线穿过表面的次数，射线从洞里穿过时会数错；广义环绕数把三角形的立体角加起来，里面约为 1、外面约为 0，对小洞鲁棒但计算量大；泛洪填充从网格边界出发找所有不穿过表面体素就能到达的格子，比体素大的洞会让外面漏进去，体素太粗会把细缝填死。
6. 在稠密网格上算 UDF，对 $$f_{\text U} - \varepsilon$$ 做 Marching Cubes，保留最大的连通分量。球得到内外两层，保留外层后被吹胖 $$\varepsilon$$；圆盘得到一个厚度为 $$2\varepsilon$$ 的“薄饼”（一个分量，面积约为两倍）。代价：有效分辨率减半，比 $$\varepsilon$$ 薄的结构被合并；和主体分离的小部件被丢掉，和条件图对不上；形状被加厚或吹胖。
7. 三角形里离 $$v_0$$ 距离为 $$r$$ 的“横截线”长度和 $$r$$ 成正比，均匀分布要求 $$r$$ 的密度和 $$r$$ 成正比，对应的累积分布是 $$r^2$$，所以用 $$\sqrt{r_1}$$。不开根号，点会集中在 $$v_0$$ 附近。
8. 均匀点（包围盒内均匀分布，让模型知道远处是空的或实的，避免漂浮碎片）、近表面点（表面点加小扰动，把精度花在提取真正关心的区域）、表面点（SDF = 0，可以加法线监督）。
9. 按二面角找出尖锐边，在边上额外采样，和均匀点分别做 FPS、各走一路交叉注意力。它让编码器能看到棱、让监督在棱附近更密，但如果最后用 Marching Cubes 取 mesh，不对齐网格的棱仍然会被提取算法削掉 $$O(h)$$ 的误差。
10. Marching Cubes 的顶点只能在网格边上，不对齐的棱从格子内部穿过，格子里的三角形只能把棱两侧的交点直接连起来，削掉一块。误差和 $$h$$ 成正比（第 9 节实测约 $$0.37h$$），而平坦区域的误差是 $$O(h^2)$$。
11. $$E(v) = \sum_k (\mathbf n_k^\top(v - u_k))^2$$，正规方程 $$A^\top A v = A^\top b$$，$$A^\top A = \sum \mathbf n_k\mathbf n_k^\top$$，$$A^\top b = \sum \mathbf n_k(\mathbf n_k^\top u_k)$$。秩 1：解是一个平面（平坦区域）；秩 2：解是一条线（棱）；秩 3：解是一个点（角）。秩亏时解不唯一、数值不稳定，加正则项在不确定的方向上把顶点拉向交点的平均，在确定的方向上几乎不影响。
12. 在拓扑不变时可微：交点位置 $$t = s_a/(s_a - s_b)$$ 对 $$s_a, s_b$$ 可微（式 (11)）。不可微的是拓扑：哪些边有交点、连成什么面由符号决定，符号翻转时 mesh 结构突变。
13. 每个角点一个插值权重 $$\alpha$$（交点在边上的位置），每条边一个权重 $$\beta$$（对偶顶点是交点的加权平均），每个格子一个 $$\gamma$$（四边形的切分方式），每个格点一个形变 $$\delta$$（网格顶点的位移，限制在半个格子内）。加权平均是凸组合，顶点一定在交点的凸包里，不会像 QEF 的解那样跑出格子，梯度也稳定；而且这些权重可以由网络预测、用渲染损失端到端训练。
14. SDF 的零等值面是里外的分界，一定封闭；开放曲面不分隔空间，不存在两侧符号相反的连续函数。UDF 在表面两侧都是正的，网格边上找不到符号变化；零点几乎不在格点上；表面处是不可微的尖点，网络拟合不准，最小值往往大于 0。
15. 每个活跃体素存一个对偶顶点、3 条网格边的相交标志、四边形的切分权重和 6 个通道的材质。QEF 多了“到 mesh 边界边的距离”一项，把顶点拉到开放曲面的边缘上。交点和法线可以直接对网格边和 mesh 的三角形求交得到，“哪些边相交”直接存成标志，不需要通过场的符号变化推断。
16. Hunyuan3D 和 TripoSG：UDF 减偏移封闭化，表面点云（Hunyuan3D 加棱角处的重要性采样点）输入 vecset VAE，解码 SDF / TSDF，Marching Cubes 取 mesh。TRELLIS：不封闭化，64³ 体素加多视角 DINOv2 特征，解码出 256³ 的 FlexiCubes 参数，用渲染的深度和法线监督，FlexiCubes 取 mesh（结果封闭）。TRELLIS.2：不封闭化，mesh 直接转成 O-Voxel，VAE 直接回归 O-Voxel 的参数，取 mesh 时直接连接，能表示开放曲面。

</details>

## 12. 要点回顾

- 生成模型学的是场（occupancy、SDF、TSDF）或稀疏体素上的参数，不直接输出 mesh；训练数据从 mesh 来，推理结果再提取回 mesh。数据端和提取端是耦合的。
- 好的 mesh：封闭、流形（每条边恰好两个面）、朝向一致、无自相交、保留棱角；但开放曲面（衣服、叶子）也是合法的资产，SDF 类表示只能把它加厚。
- SDF 里负外正，$$\lVert\nabla f\rVert = 1$$，梯度就是法线；TSDF 截断远处的值；UDF 对任何 mesh 都有定义，但零点没有符号变化。
- 封闭化最常用“UDF 减偏移 $$\varepsilon$$、Marching Cubes、保留最大分量”：简单、可批量，但分辨率减半、丢掉小部件、开放面变成厚度 $$2\varepsilon$$ 的夹层。Sparcubes 用泛洪定符号、优化格点位移，在 1024³ 下 30 秒内完成。
- VAE 的输入是按面积均匀采样的表面点（带法线，FPS 选查询），监督是均匀、近表面、表面三类查询点上的 SDF；Dora 的棱边采样让编码器看到棱。
- Marching Cubes：8 个角点的符号查表，顶点在网格边上线性插值；封闭、流形，但不对齐网格的棱角误差是 $$O(h)$$。
- Dual Contouring：用交点和法线解 QEF $$(A^\top A + \lambda I)v = A^\top b + \lambda\bar u$$，秩 1 / 2 / 3 对应面、棱、角；每条相交边周围 4 个格子的顶点连成四边形。本文实验里棱边误差比 Marching Cubes 小 3–4 倍。
- 可微提取：顶点位置对格点值可微，拓扑不可微。DMTet 用没有歧义的四面体；FlexiCubes 在 Dual Marching Cubes 上加 $$\alpha$$（交点）、$$\beta$$（顶点）、$$\gamma$$（切分）和形变，InstantMesh、TRELLIS 都用它。
- 高分辨率只在表面附近计算：层次化查询、稀疏体素逐级剪枝。O-Voxel 把对偶顶点和边相交标志直接从 mesh 算出来，不用场，能表示开放曲面和内部结构；Faithful Contouring 思路相同，到 2048³。
- **易错点**：SDF 的符号约定各代码库不同，先确认里面是负还是正；Marching Cubes 的阈值 SDF 用 0、occupancy 用 0.5、UDF 不能用 0；只看符号变化会漏掉比格子还薄的结构；“保留最大分量”在数据封闭化里会丢掉小部件，在后处理里应改成按面积阈值去碎片；Dual Contouring 的法线要归一化、$$\lambda$$ 不能太大、顶点要限制在格子里，累加用 `np.add.at`；物体要离网格边界至少一个格子。
