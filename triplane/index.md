---
date: 2026-12-01 01:25:00 -0800
tags: [Triplane, NeRF, 3D]
keywords: >-
  explicit representation, hybrid representation, feature grid, voxel grid, dense voxels, sparse voxels, trilinear interpolation, grid_sample, align_corners, Plenoxels, spherical harmonics, total variation regularization, coarse-to-fine, pruning, DVGO, post-activation, Instant-NGP, multiresolution hash encoding, spatial hashing, hash collisions, tiny-cuda-nn, fully fused MLP, occupancy grid, empty space skipping, TensoRF, tensor decomposition, CP decomposition, vector-matrix decomposition, low rank, triplane, tri-plane, EG3D, 3D-aware GAN, StyleGAN2, K-Planes, hexplane, Hadamard product, dynamic scenes, LRM, large reconstruction model, Instant3D, PanoHead, tri-grid, feed-forward 3D reconstruction, Zip-NeRF, NSVF, PlenOctrees, 3D Gaussian Splatting, PyTorch.
summary: >-
  NeRF 把整个场景压进一个大 MLP 的权重里，每查询一个点都要算一遍整个网络；另一个极端是把颜色和密度直接存在稠密体素里，查询只要插值，显存却随分辨率立方增长。中间是一大类“把特征存在网格或平面里、用一个很小的网络解码”的表示。本文从三线性插值讲起，依次讲 Plenoxels 和 DVGO 的体素、Instant-NGP 的多分辨率哈希编码、TensoRF 的张量分解，重点讲 EG3D 的 Triplane：怎样投影取样、为什么适合生成模型、能表示什么不能表示什么，以及 K-Planes 和 LRM 等前馈重建中的用法；最后用纯 PyTorch 实现体素、哈希网格和 Triplane，接到 NeRF 篇的体渲染上，设计了同参数预算下的对比实验。
layout: note
title: "显式与混合表示：体素、哈希网格与 Triplane"
description: "Explicit and hybrid scene representations after NeRF: trilinear interpolation and grid_sample conventions, dense and sparse voxels (Plenoxels, DVGO), Instant-NGP's multiresolution hash encoding (hash function, collisions, occupancy grids), TensoRF's CP and VM factorizations, EG3D triplanes and their limits, K-Planes, triplanes in feed-forward reconstruction (LRM, Instant3D), a comparison with NeRF and 3D Gaussian Splatting, and a plain-PyTorch implementation plugged into the NeRF volume renderer."
---

<style>
.tp-fig{margin:1.4em 0}
.tp-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.tp-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.tp-fig svg .sm{font-size:11px;fill:#667085}
.tp-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.tp-fig svg .ttl{font-weight:600}
.tp-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.tp-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 显式与混合表示：体素、哈希网格与 Triplane

[NeRF 篇](/deep-learning/nerf/)用一个 8 层、256 宽的 MLP 表示整个场景。这种表示很省存储（几 MB），但每查询空间中的一个点，都要把这个网络完整地算一遍，渲染一张 800×800 的图要查询上亿次；场景的全部细节都要压进同一组权重里，网络的容量和查询速度绑在一起：想表示更多细节就要更大的网络，每次查询也就更慢。

另一个极端是**稠密体素**：把空间切成 $$N^3$$ 个小格子，每个格子直接存密度和颜色。查询一个点只要读出周围 8 个格点的值做插值，又快又简单，代价是存储随分辨率立方增长：$$512^3$$ 个格子每个存 28 个数，就是 37.6 亿个参数。

2021 到 2022 年间的一批工作找到了中间地带：**把可学习的特征存在某种网格结构里，查询时插值出一个特征向量，再用一个很小的 MLP 解码成密度和颜色**。网格负责“记住”场景的细节，小网络只负责解码。不同的方法区别在于“网格”长什么样：Plenoxels 和 DVGO 用（稀疏的）体素，Instant-NGP 用多分辨率的哈希表，TensoRF 把体素分解成向量和矩阵，EG3D 用三个正交的平面，也就是 **Triplane**。渲染和训练方式都和 NeRF 一样，用体渲染（见[NeRF 篇第 4 节](/deep-learning/nerf/#4-体渲染)），只用照片监督。

Triplane 是本文的重点之一：它把三维场景存成三张多通道的“图片”，可以直接用二维卷积网络或 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）生成，因此成了三维生成、单图重建和数字人头部建模中最常用的表示之一。

## 参考资料

本文主要参考 Instant-NGP [[1]](#ref-1)、Plenoxels [[2]](#ref-2)、TensoRF [[4]](#ref-4) 和 EG3D [[5]](#ref-5) 的原论文，K-Planes [[6]](#ref-6) 和 LRM [[7]](#ref-7) 用于 Triplane 的扩展和前馈重建；渲染部分沿用 NeRF 篇和 NeRF 原论文 [[9]](#ref-9)。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 多分辨率哈希编码**：Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. ACM Transactions on Graphics (SIGGRAPH) 2022. [arXiv:2201.05989](https://arxiv.org/abs/2201.05989)。第 3 节（编码、哈希函数、碰撞的分析）、表 1（超参数）、第 5.4 节（NeRF 的网络结构）、图 2（不同编码在相近参数量下的对比）、附录 E（占据网格）。
- <a id="ref-2"></a>**[2] 稀疏体素 + 球谐**：Sara Fridovich-Keil, Alex Yu（共同一作）, Matthew Tancik, Qinhong Chen, Benjamin Recht, Angjoo Kanazawa. *Plenoxels: Radiance Fields without Neural Networks*. CVPR 2022. [arXiv:2112.05131](https://arxiv.org/abs/2112.05131)。第 3 节（数据结构、三线性插值、TV 正则、粗到细）和表 1（插值方式的消融）。
- <a id="ref-3"></a>**[3] 直接优化体素**：Cheng Sun, Min Sun, Hwann-Tzong Chen. *Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction*. CVPR 2022. [arXiv:2111.11215](https://arxiv.org/abs/2111.11215)。密度体素加特征体素和浅层 MLP，以及“插值之后再激活”（post-activation）。
- <a id="ref-4"></a>**[4] 张量分解**：Anpei Chen, Zexiang Xu, Andreas Geiger, Jingyi Yu, Hao Su. *TensoRF: Tensorial Radiance Fields*. ECCV 2022. [arXiv:2203.09517](https://arxiv.org/abs/2203.09517)。第 3–4 节（CP 和 VM 分解、分量的插值）、表 2 和附录（分量数、模型大小）。
- <a id="ref-5"></a>**[5] Triplane**：Eric R. Chan, Connor Z. Lin, Matthew A. Chan, Koki Nagano, Boxiao Pan, Shalini De Mello, Orazio Gallo, Leonidas Guibas, Jonathan Tremblay, Sameh Khamis, Tero Karras, Gordon Wetzstein. *Efficient Geometry-aware 3D Generative Adversarial Networks*. CVPR 2022. [arXiv:2112.07945](https://arxiv.org/abs/2112.07945)。第 3 节（三平面表示）和第 4 节（StyleGAN2 生成平面、解码器、超分辨率、双判别）。
- <a id="ref-6"></a>**[6] K-Planes**：Sara Fridovich-Keil, Giacomo Meanti（共同一作）, Frederik Rahbæk Warburg, Benjamin Recht, Angjoo Kanazawa. *K-Planes: Explicit Radiance Fields in Space, Time, and Appearance*. CVPR 2023. [arXiv:2301.10241](https://arxiv.org/abs/2301.10241)。第 3 节（六个平面、乘积融合、多尺度、正则）和图 3（相加和相乘的区别）。
- <a id="ref-7"></a>**[7] 单图重建**：Yicong Hong, Kai Zhang, Jiuxiang Gu, Sai Bi, Yang Zhou, Difan Liu, Feng Liu, Kalyan Sunkavalli, Trung Bui, Hao Tan. *LRM: Large Reconstruction Model for Single Image to 3D*. ICLR 2024. [arXiv:2311.04400](https://arxiv.org/abs/2311.04400)。用 Transformer 从一张图输出 Triplane。
- <a id="ref-8"></a>**[8] 文本到三维**：Jiahao Li, Hao Tan, Kai Zhang, Zexiang Xu, Fujun Luan, Yinghao Xu, Yicong Hong, Kalyan Sunkavalli, Greg Shakhnarovich, Sai Bi. *Instant3D: Fast Text-to-3D with Sparse-View Generation and Large Reconstruction Model*. ICLR 2024. [arXiv:2311.06214](https://arxiv.org/abs/2311.06214)。
- <a id="ref-9"></a>**[9] NeRF**：Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. ECCV 2020. [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)。
- <a id="ref-10"></a>**[10] 平面特征的前身**：Songyou Peng, Michael Niemeyer, Lars Mescheder, Marc Pollefeys, Andreas Geiger. *Convolutional Occupancy Networks*. ECCV 2020. [arXiv:2003.04618](https://arxiv.org/abs/2003.04618)。把点云特征投影到三个正交平面（或一个体素网格）上，再用小网络解码占据值，比 EG3D 更早用到三平面特征。
- <a id="ref-11"></a>**[11] 360° 头部**：Sizhe An, Hongyi Xu, Yichun Shi, Guoxian Song, Umit Y. Ogras, Linjie Luo. *PanoHead: Geometry-Aware 3D Full-Head Synthesis in 360°*. CVPR 2023. [arXiv:2303.13071](https://arxiv.org/abs/2303.13071)。指出 Triplane 在 360° 视角下前脸和后脑共享特征的问题，提出 tri-grid。
- <a id="ref-12"></a>**[12] 单图人像**：Alex Trevithick, Matthew Chan, Michael Stengel, Eric R. Chan, Chao Liu, Zhiding Yu, Sameh Khamis, Manmohan Chandraker, Ravi Ramamoorthi, Koki Nagano. *Real-Time Radiance Fields for Single-Image Portrait View Synthesis*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2305.02310](https://arxiv.org/abs/2305.02310)。
- <a id="ref-13"></a>**[13] 抗锯齿的网格**：Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, Peter Hedman. *Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields*. ICCV 2023. [arXiv:2304.06706](https://arxiv.org/abs/2304.06706)。
- <a id="ref-14"></a>**[14] 稀疏体素场**：Lingjie Liu, Jiatao Gu, Kyaw Zaw Lin, Tat-Seng Chua, Christian Theobalt. *Neural Sparse Voxel Fields*. NeurIPS 2020. [arXiv:2007.11571](https://arxiv.org/abs/2007.11571)。
- <a id="ref-15"></a>**[15] 八叉树**：Alex Yu, Ruilong Li, Matthew Tancik, Hao Li, Ren Ng, Angjoo Kanazawa. *PlenOctrees for Real-time Rendering of Neural Radiance Fields*. ICCV 2021. [arXiv:2103.14024](https://arxiv.org/abs/2103.14024)。
- <a id="ref-16"></a>**[16] 3D Gaussian Splatting**：Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis. *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2308.04079](https://arxiv.org/abs/2308.04079)。
- <a id="ref-17"></a>**[17] 实现**：Thomas Müller. *tiny-cuda-nn*. 2021. [github.com/NVlabs/tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn)。Instant-NGP 的哈希编码和全融合（fully fused）MLP 的 CUDA 实现，带 PyTorch 接口。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 为什么不全存在 MLP 里、也不全存在网格里；特征网格加小 MLP 的混合表示 |
| [2](#2-符号约定) | 符号约定 | 公式符号和代码变量对照；和 NeRF 篇记号的冲突 |
| [3](#3-稠密体素与稀疏体素) | 稠密体素与稀疏体素 | 三线性插值；Plenoxels 不用网络，只用稀疏体素、球谐和 TV 正则；DVGO 的插值后激活 |
| [4](#4-多分辨率哈希编码instant-ngp) | 多分辨率哈希编码 | $$L$$ 层几何增长的网格，细层共享大小为 $$T$$ 的哈希表；碰撞为什么可以容忍；和位置编码的关系；占据网格 |
| [5](#5-张量分解tensorf) | 张量分解：TensoRF | CP 分解 $$O(N)$$、VM 分解 $$O(N^2)$$；Triplane 是向量因子恒为 1 的 VM 分解 |
| [6](#6-triplane) | Triplane | 投影到三个平面取样；求和、拼接、相乘；用 2D 生成器输出平面；对轴对齐结构友好、有“鬼影”；K-Planes；LRM 等前馈重建 |
| [7](#7-对比) | 对比 | NeRF、体素、哈希网格、TensoRF、Triplane、3DGS 的存储、查询、训练、生成、编辑 |
| [8](#8-实现) | 实现 | 纯 PyTorch 的体素、哈希编码、Triplane，接到 NeRF 篇的体渲染上；代码检查 |
| [9](#9-实验) | 实验 | 同参数预算下四种表示的 PSNR–训练时间曲线、深度对照与二维图像拟合 |
| [10](#10-后续发展) | 后续发展 | Zip-NeRF；稀疏体素和八叉树；和 3DGS 的关系；三维生成 |
| [11–13](#11-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **体渲染**：沿射线取点、查询密度和颜色、按 $$w_i = T_i\alpha_i$$ 加权求和，见[NeRF 篇第 4 节](/deep-learning/nerf/#4-体渲染)。本文所有方法都用同一个渲染公式，只换“查询一个点”的方式，代码直接调用 NeRF 篇的 `volume_render`。
- **位置编码和频谱偏置**：MLP 直接输入坐标学不到高频细节，NeRF 用正弦函数编码坐标，见[NeRF 篇第 5 节](/deep-learning/nerf/#5-位置编码)。[第 4.5 节](#45-和位置编码的关系)会把哈希编码和它对比。
- **三维表示的总览**：点云、网格、体素、隐式表示、辐射场、Triplane、三维高斯的对比表见[三维基础篇第 7 节](/deep-learning/3d-basics/#7-三维场景的几种表示)。本文展开其中体素、Triplane 和介于两者之间的几种。
- **低秩分解**：一个矩阵可以写成若干个秩一矩阵（列向量乘行向量）之和，截断 SVD 给出最好的低秩近似，见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)。TensoRF 和 Triplane 都可以看成三维张量的低秩分解（[第 5 节](#5-张量分解tensorf)）。
- **GAN 和 StyleGAN**：EG3D 是一个三维感知的 GAN，生成器是 StyleGAN2，见 [GAN 篇第 5.5 节](/deep-learning/generative-models-2-gan/#55-stylegan)。LRM 用 Transformer 的交叉注意力从图像特征生成 Triplane，见 [LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)。

## 1. 背景

神经网络之后的三维表示，绕不开两个朴素的问题：场景到底存在哪里，以及每问空间中的一个点要花多少代价。本章先把这两个问题讲清楚，再看本文这一类方法怎样在两个极端之间取得平衡。

### 1.1 两个极端：存在 MLP 里，还是存在网格里

一个辐射场就是函数 $$(\mathbf x, d) \mapsto (\sigma, c)$$（[NeRF 篇第 3 节](/deep-learning/nerf/#3-场景表示辐射场)）。表示这个函数有两种极端的做法（下图左右两栏）：

- **全部存在 MLP 的权重里**（NeRF）。参数少，函数是连续的；但网络里的每一个权重都参与每一个点的计算，查询一个点要做约 60 万次乘加。训练时每个样本的梯度也会更新全部权重，网络要用同一组权重同时拟合场景的所有地方，收敛慢。
- **全部存在网格里**（稠密体素、Plenoxels）。每个格点直接存密度和颜色参数，查询就是读 8 个格点、做三线性插值。一个样本只影响它周围的 8 个格点，更新是局部的，收敛很快；但参数量是 $$O(N^3)$$。

<figure class="tp-fig">
<svg viewBox="0 0 780 250" role="img" aria-label="三种表示：NeRF 把场景存在 MLP 里，混合表示把特征存在网格里再用小 MLP 解码，显式表示把密度和颜色直接存在网格里">
  <defs><marker id="tpa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="8" y="10" width="246" height="170" rx="8" fill="#f9fafb" stroke="#d0d5dd"/>
  <rect x="267" y="10" width="246" height="170" rx="8" fill="#fffbeb" stroke="#f79009"/>
  <rect x="526" y="10" width="246" height="170" rx="8" fill="#f9fafb" stroke="#d0d5dd"/>
  <text x="131" y="32" text-anchor="middle" class="ttl">NeRF：全部在 MLP 里</text>
  <text x="390" y="32" text-anchor="middle" class="ttl">混合：特征网格 + 小 MLP</text>
  <text x="649" y="32" text-anchor="middle" class="ttl">显式：值直接存在网格里</text>
  <circle cx="30" cy="100" r="12" fill="#e7f5ec" stroke="#3b8c5a"/><text x="30" y="104" text-anchor="middle">x</text>
  <path d="M42 100 L56 100" stroke="#475467" marker-end="url(#tpa)"/>
  <rect x="58" y="84" width="34" height="32" rx="4" fill="#e7f5ec" stroke="#3b8c5a"/><text x="75" y="104" text-anchor="middle">γ(x)</text>
  <path d="M92 100 L104 100" stroke="#475467" marker-end="url(#tpa)"/>
  <rect x="106" y="52" width="80" height="96" rx="6" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="146" y="96" text-anchor="middle">大 MLP</text><text x="146" y="114" text-anchor="middle" class="sm">8 层 × 256</text>
  <path d="M186 100 L200 100" stroke="#475467" marker-end="url(#tpa)"/>
  <rect x="202" y="84" width="44" height="32" rx="4" fill="#fde7e7" stroke="#d1495b"/><text x="224" y="104" text-anchor="middle">σ, c</text>
  <text x="131" y="168" text-anchor="middle" class="sm">约 60 万参数；每次查询约 60 万次乘加</text>
  <circle cx="288" cy="100" r="12" fill="#e7f5ec" stroke="#3b8c5a"/><text x="288" y="104" text-anchor="middle">x</text>
  <path d="M300 100 L312 100" stroke="#475467" marker-end="url(#tpa)"/>
  <g stroke="#2f5d8a" fill="none"><rect x="314" y="70" width="60" height="60" fill="#eef4ff"/><path d="M334 70 V130 M354 70 V130 M314 90 H374 M314 110 H374"/></g>
  <rect x="334" y="90" width="20" height="20" fill="#f4b6be" stroke="#b42318"/>
  <circle cx="347" cy="101" r="3" fill="#b42318"/>
  <path d="M374 100 L388 100" stroke="#475467" marker-end="url(#tpa)"/>
  <rect x="390" y="86" width="34" height="28" rx="4" fill="#ffffff" stroke="#344054"/><text x="407" y="104" text-anchor="middle">f</text>
  <path d="M424 100 L436 100" stroke="#475467" marker-end="url(#tpa)"/>
  <rect x="438" y="84" width="22" height="32" rx="4" fill="#eef4ff" stroke="#2f5d8a"/><text x="449" y="129" text-anchor="middle" class="sm">小 MLP</text>
  <path d="M460 100 L470 100" stroke="#475467" marker-end="url(#tpa)"/>
  <rect x="472" y="84" width="36" height="32" rx="4" fill="#fde7e7" stroke="#d1495b"/><text x="490" y="104" text-anchor="middle">σ, c</text>
  <text x="390" y="152" text-anchor="middle" class="sm">网格存 C 维特征，插值后解码</text>
  <text x="390" y="168" text-anchor="middle" class="sm">体素、哈希网格、TensoRF、Triplane</text>
  <circle cx="548" cy="100" r="12" fill="#e7f5ec" stroke="#3b8c5a"/><text x="548" y="104" text-anchor="middle">x</text>
  <path d="M560 100 L572 100" stroke="#475467" marker-end="url(#tpa)"/>
  <g stroke="#2f5d8a" fill="none"><rect x="574" y="70" width="60" height="60" fill="#eef4ff"/><path d="M594 70 V130 M614 70 V130 M574 90 H634 M574 110 H634"/></g>
  <rect x="594" y="90" width="20" height="20" fill="#f4b6be" stroke="#b42318"/>
  <circle cx="607" cy="101" r="3" fill="#b42318"/>
  <path d="M634 100 L648 100" stroke="#475467" marker-end="url(#tpa)"/>
  <text x="690" y="88" text-anchor="middle" class="sm">插值出 σ 和</text><text x="690" y="102" text-anchor="middle" class="sm">球谐系数</text>
  <path d="M690 108 L690 122" stroke="#475467" marker-end="url(#tpa)"/>
  <rect x="672" y="124" width="36" height="26" rx="4" fill="#fde7e7" stroke="#d1495b"/><text x="690" y="141" text-anchor="middle">σ, c</text>
  <text x="649" y="168" text-anchor="middle" class="sm">没有神经网络（Plenoxels）</text>
  <path d="M40 212 L740 212" stroke="#475467" marker-end="url(#tpa)" marker-start="url(#tpa)"/>
  <text x="40" y="236" class="sm">参数少，查询贵，所有点共用全部权重</text>
  <text x="740" y="236" class="sm" text-anchor="end">查询便宜（读 8 个格点），更新是局部的，参数 O(N³)</text>
</svg>
<figcaption>表示一个辐射场的三种方式。左：NeRF 把场景全部存在一个大 MLP 里。中：混合表示把可学习的特征存在网格（或平面、哈希表）里，插值出特征再用小 MLP 解码。右：显式表示在网格里直接存密度和颜色参数，不用神经网络。</figcaption>
</figure>

### 1.2 中间路线：特征网格加小 MLP

上图中间一栏是本文的主角：网格里存的不是最终的密度和颜色，而是一个 $$C$$ 维的**特征向量**，插值出来之后再经过一个很小的 MLP（通常一两层、64 宽）解码。网格提供局部的、高分辨率的容量，小网络提供非线性：它可以把几个特征组合成锐利的边界、处理随方向变化的颜色、消解哈希碰撞（[第 4.4 节](#44-碰撞为什么可以容忍)）。这类表示通常称为**混合表示**（hybrid，显式的网格加隐式的小网络），把纯网格的方法称为**显式表示**。

读完这一章应该知道：辐射场可以存在 MLP 的权重里，也可以存在网格里，前者查询贵、后者占内存；本文的各种方法都是“网格存特征、小网络解码”这一思路的变体，区别只在网格长什么样。后面各章依次展开：[第 2 节](#2-符号约定)约定符号；[第 3 节](#3-稠密体素与稀疏体素)从最直接的体素讲起；[第 4 节](#4-多分辨率哈希编码instant-ngp)是哈希网格，[第 5 节](#5-张量分解tensorf)是张量分解，[第 6 节](#6-triplane)是本文的重点 Triplane；[第 7 节](#7-对比)把它们放在一起对比；[第 8 节](#8-实现)用纯 PyTorch 实现，[第 9 节](#9-实验)是同参数预算的实验；[第 10 节](#10-后续发展)介绍后续发展。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$\mathbf x = (x, y, z)$$ | 空间中的点，归一化到 $$[-1, 1]^3$$ | `x` | `(P, 3)` |
| $$N$$ | 网格每个轴上的分辨率（格点数或格子数，见各节） | `res` | |
| $$C$$ | 每个格点上的特征维数 | `C` | |
| $$\mathbf V$$ | 体素网格（特征体） | `grid` | `(C, N, N, N)` |
| $$\mathbf f(\mathbf x)$$ | 编码器在 $$\mathbf x$$ 处插值出的特征 | `enc(x)` | `(P, C)` |
| $$D_\phi$$ | 小解码器，把特征（和方向）变成 $$(\sigma, c)$$ | `GridField` | |
| $$L,\ T,\ F$$ | 哈希编码的层数、每层表的大小、每个表项的维数 | `L`、`T`、`F` | 表：`(min(T, (N_l+1)^3), F)` |
| $$N_{\min},\ N_{\max},\ b,\ N_l$$ | 最粗和最细的分辨率、增长因子、第 $$l$$ 层的分辨率 | `n_min`、`n_max`、`b`、`res[l]` | |
| $$\pi_1, \pi_2, \pi_3$$ | 空间哈希的三个乘数 | `PRIMES` | |
| $$\mathbf P_{xy},\ \mathbf P_{xz},\ \mathbf P_{yz}$$ | Triplane 的三个特征平面 | `planes` | `(3, C, N, N)` |
| $$\mathbf f_{xy}(x, y)$$ 等 | 在某个平面上双线性插值出的特征 | `tp.sample(x)` | `(3, P, C)` |
| $$R$$（$$R_\sigma, R_c$$） | 张量分解的分量数（密度、外观） | `R` | |
| $$\mathbf v,\ \mathbf M$$ | 向量因子、矩阵因子 | `vecs`、`mats` | `(3, R, N, 1)`、`(3, R, N, N)` |
| $$\sigma,\ c,\ d$$ | 密度、颜色、观察方向，同 NeRF 篇 | `sigma`、`rgb`、`d` | |
| $$N_s$$ | 每条射线上的采样点数 | `N_SAMPLES` | |

几点说明：

- **和 NeRF 篇记号的冲突。** [NeRF 篇](/deep-learning/nerf/)里 $$T$$ 是透射率、$$L$$ 是位置编码的频率个数、$$N$$ 是每条射线的采样点数。本文沿用 Instant-NGP 论文的写法：$$T$$ 是哈希表的大小，$$L$$ 是层数，$$N$$ 是网格分辨率；透射率只在引用渲染公式时出现，写成带下标的 $$T_i$$；位置编码的频率个数写成 $$L_{\text{pe}}$$，采样点数写成 $$N_s$$。shape 一列里的 `P` 是一次查询的点数。
- **点是粗体 $$\mathbf x$$。** 它的三个坐标是 $$x, y, z$$；NeRF 篇用不加粗的 $$x$$ 表示点，这里需要单独写坐标，所以加粗。
- **坐标范围。** 场景先缩放到 $$[-1, 1]^3$$（NeRF 篇的合成场景本来就在这个盒子里）；哈希编码内部再换到 $$[0, 1]^3$$，和论文一致。

## 3. 稠密体素与稀疏体素

### 3.1 三线性插值

把 $$[-1, 1]^3$$ 每个轴等分，得到 $$N \times N \times N$$ 个格点，格点 $$(i, j, k)$$ 上存一个向量 $$\mathbf V_{ijk} \in \mathbb R^C$$。对任意一点 $$\mathbf x$$，先换成连续的格点坐标 $$\mathbf u = (\mathbf x + 1)/2 \cdot (N - 1)$$，取整得到所在格子的下角 $$\mathbf u_0 = \lfloor \mathbf u \rfloor$$ 和格子内的相对位置 $$\mathbf w = \mathbf u - \mathbf u_0 \in [0, 1]^3$$，再对 8 个顶点加权：

<span id="eq-1"></span>

$$
\mathbf f(\mathbf x) = \sum_{\mathbf c \in \{0, 1\}^3} \Big(\prod_{a \in \{x, y, z\}} w_a^{c_a}\,(1 - w_a)^{1 - c_a}\Big)\,\mathbf V_{\mathbf u_0 + \mathbf c}
\tag{1}
$$

括号里是顶点 $$\mathbf c$$ 的权重：在每个方向上，$$c_a = 1$$ 的顶点权重是 $$w_a$$，$$c_a = 0$$ 的是 $$1 - w_a$$。几个后面要用到的性质：

- **在格点上等于格点值，在格子之间连续。** 点正好落在格点上时 $$\mathbf w$$ 的分量是 0 或 1，只有一个顶点的权重是 1。跨过格子边界时，相邻两个格子在公共面上用的是同一组顶点，所以函数连续。
- **对仿射函数是精确的。** 如果格点值本身来自一个线性函数 $$\mathbf V_{ijk} = a\,x_i + b\,y_j + c\,z_k + e$$，插值结果就是这个线性函数，一点误差也没有。
- **梯度是稀疏的。** [式 (1)](#eq-1) 对 $$\mathbf V$$ 是线性的，一个点只给 8 个顶点梯度，系数就是它们的权重。这是网格表示训练快的根本原因：一步训练的几十万个样本各自只更新很小的一片参数，不同区域互不干扰。
- **只有 $$C^0$$ 连续。** 函数本身连续，导数在格子边界上跳变。用网格表示 SDF（见[从场到 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)）时，法向（SDF 的梯度）会带有格子状的不连续；Instant-NGP 的附录 A 讨论过用更平滑的插值解决 [[1]](#ref-1)。

和最近邻（直接取所在格子的值）相比，插值的好处不只是平滑：Plenoxels 的消融里，$$128^3$$ 的三线性插值（平均 PSNR 28.46）好于 $$256^3$$ 的最近邻（27.17）[[2]](#ref-2)。插值让格子内部也能表示亚格子级的变化，而且让优化目标连续，梯度下降更容易。

#### 手算一遍：三线性插值

网格只在格点上存值，格子内部的点用周围 8 个格点的值插值。设一个格子的 8 个顶点上存的值是（下标 $$(i, j, k)$$ 表示 $$x, y, z$$ 方向取 0 还是 1）

| 顶点 | (0,0,0) | (1,0,0) | (0,1,0) | (1,1,0) | (0,0,1) | (1,0,1) | (0,1,1) | (1,1,1) |
|---|---|---|---|---|---|---|---|---|
| 值 | 1 | 3 | 2 | 6 | 0 | 4 | 5 | 8 |

查询点在格子里的相对位置是 $$w = (w_x, w_y, w_z) = (0.25, 0.5, 0.75)$$。三线性插值就是沿三个轴依次做线性插值：

1. **沿 $$x$$**（权重 0.25），四条棱上：$$1 + 0.25 \times (3 - 1) = 1.5$$，$$2 + 0.25 \times (6 - 2) = 3$$，$$0 + 0.25 \times (4 - 0) = 1$$，$$5 + 0.25 \times (8 - 5) = 5.75$$。
2. **沿 $$y$$**（权重 0.5），两个面上：$$z = 0$$ 面 $$(1.5 + 3)/2 = 2.25$$，$$z = 1$$ 面 $$(1 + 5.75)/2 = 3.375$$。
3. **沿 $$z$$**（权重 0.75）：$$2.25 + 0.75 \times (3.375 - 2.25) = 3.09375$$。

展开来看，结果是 8 个顶点值的加权和，顶点 $$(i, j, k)$$ 的权重是三个方向上“离它多近”的乘积，例如顶点 $$(0,0,0)$$ 的权重是 $$(1 - 0.25)(1 - 0.5)(1 - 0.75) = 0.09375$$，顶点 $$(1,1,1)$$ 的权重是 $$0.25 \times 0.5 \times 0.75 = 0.09375$$。8 个权重之和是 1。这个例子里有两件事后面会反复用到：插值结果只依赖 8 个顶点，所以对这个点求梯度时也只有这 8 个顶点得到梯度；三个方向的权重是相乘的，这正是 TensoRF 能把插值拆到向量和矩阵上的原因（[第 5.3 节](#53-外观插值和训练)）。

### 3.2 用体渲染直接优化一个网格

有了 [式 (1)](#eq-1)，体素网格就是一个可以在任意位置查询的连续场，可以直接放进 NeRF 的流水线：射线上取点，每个点插值出密度和颜色（或特征），用[NeRF 篇第 4 节](/deep-learning/nerf/#4-体渲染)的公式合成像素，和照片比较，梯度经过体渲染和插值，落到格点上。不需要任何三维监督，训练方式和 NeRF 完全相同，只是参数从 MLP 权重变成了格点上的值。

区别在于优化的难度。MLP 的参数被所有点共享，天然带有“平滑”的偏好；格点之间却没有任何联系，一个格点只在有射线经过、而且没被前面挡住时才得到梯度。这带来两个问题：一是过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)），表现为漂浮物：训练视角之间看不到的格子可以取任意值，只要从训练视角看不出来；二是**几何收敛到坏的局部最优**，比如在相机前面放一层半透明的“雾”来解释每张照片。后面的方法都要用某种先验来约束：TV 正则（Plenoxels、K-Planes）、低秩分解（TensoRF、Triplane）、多分辨率和小 MLP（Instant-NGP）。

### 3.3 Plenoxels：没有神经网络的辐射场

Plenoxels（plenoptic voxels）[[2]](#ref-2) 想回答的问题是：NeRF 的效果到底来自神经网络，还是来自可微体渲染？它的答案是后者。它完全不用神经网络：

- **每个格点存什么。** 一个密度 $$\sigma$$ 和每个颜色通道的 9 个**球谐系数**（spherical harmonics，到 2 阶），共 $$1 + 3 \times 9 = 28$$ 个数。球谐函数是定义在球面上的一组正交基（见[3D Gaussian Splatting 篇第 3.4 节](/deep-learning/3dgs/#34-球谐函数表示颜色)），低阶的变化平缓（接近漫反射），高阶的变化剧烈（高光）。从方向 $$d$$ 看过去的颜色是 $$c_{\text{ch}}(d) = \sum_{\ell=0}^{2}\sum_{m=-\ell}^{\ell} k^{\text{ch}}_{\ell m}\,Y_{\ell m}(d)$$，每个通道 9 项。查询时先对 28 个数做三线性插值，再在方向 $$d$$ 上求值。
- **稀疏存储。** 用一个稠密的指针数组指向一张只存“被占据”格点的数据表，空的格点不占数据空间。
- **粗到细。** 合成场景从 $$256^3$$ 开始优化，剪掉不需要的格子（按格子在所有训练射线上的最大权重 $$T_i\alpha_i$$ 设阈值），把剩下的每个格子在每个方向一分为二，用三线性插值初始化，再优化到 $$512^3$$ [[2]](#ref-2)。
- **TV 正则。** 格点之间没有共享参数，需要显式地鼓励相邻格点取相近的值。损失是渲染误差加上全变差（total variation）：

<span id="eq-2"></span>

$$
\mathcal L = \frac{1}{|\mathcal R|}\sum_{\mathbf r \in \mathcal R} \big\lVert C(\mathbf r) - \hat C(\mathbf r)\big\rVert_2^2
+ \lambda_{\text{TV}}\,\frac{1}{|\mathcal V|}\sum_{\mathbf v \in \mathcal V,\ k} \sqrt{\Delta_x^2(\mathbf v, k) + \Delta_y^2(\mathbf v, k) + \Delta_z^2(\mathbf v, k)}
\tag{2}
$$

  其中 $$\Delta_x(\mathbf v, k)$$ 是格点 $$\mathbf v = (i, j, k)$$ 和 $$(i+1, j, k)$$ 的第 $$k$$ 个值之差（按分辨率归一化），密度和球谐系数用不同的 $$\lambda_{\text{TV}}$$。根号让它更像 L1：鼓励大部分地方平坦，但允许少数地方（物体边界）有突变。
- **优化器。** 用 RMSProp 而不是 Adam，学习率对密度和球谐系数分开设，每步只在随机抽取的一部分格点上计算 TV。

结果是单张 Titan RTX 上一个有界场景约 11 分钟（NeRF 约 1 天），质量和 NeRF 相当 [[2]](#ref-2)。它的局限也很清楚：质量依赖 TV 权重的调节，内存仍然大（每个格子 28 个数，加上优化器状态），而且是逐场景的，没法推广到生成。

### 3.4 DVGO：密度体素加特征体素

DVGO [[3]](#ref-3) 同期提出了一个混合的版本：密度用一个单通道的体素网格直接表示，颜色用一个多通道的**特征**体素网格加一个浅层 MLP（输入插值出的特征和方向编码）。它的贡献主要在两点：

- **插值之后再激活**（post-activation）。网格存的是激活前的原始值 $$\ddot\sigma$$，先插值，再过 softplus 变成密度、再变成 $$\alpha$$；而不是先激活、再插值。看起来只是交换了顺序，但效果差别很大：线性插值出来的原始值在一个格子内是（近似）线性变化的，过一个陡峭的非线性之后，一个格子里就能出现锐利的表面；先激活再插值，格子内部只能是平滑的过渡。论文证明了单个格子在 post-activation 下就能表示一个锐利的平面边界，因此用约 $$160^3$$ 的分辨率就达到了 NeRF 的质量 [[3]](#ref-3)。
- **两阶段和几个先验**：先用低分辨率网格找出场景的包围盒和粗略几何，再在包围盒里用高分辨率网格优化细节；初始密度设得很低，防止一开始就在相机前面长出“雾”。

在一张 RTX 2080 Ti 上约 15 分钟收敛 [[3]](#ref-3)。本文的实现（[第 8 节](#8-实现)）里解码器先插值特征、再经过 MLP 和 softplus 得到密度，也属于“插值之后再激活”。

### 3.5 体素的代价

体素的问题是 $$O(N^3)$$：表面是二维的，大部分格子是空的或者在物体内部，却都要占存储。Plenoxels 用剪枝和稀疏结构缓解，但稀疏结构要在训练中动态维护（剪枝、细分），实现复杂；DVGO 的分辨率停在 $$160^3$$ 附近。接下来的三节是三种不同的压缩办法：哈希表（不管空间结构，把所有格点挤进一张固定大小的表）、张量分解（假设场景是低秩的）、Triplane（只存三个投影平面）。

## 4. 多分辨率哈希编码（Instant-NGP）

Instant-NGP [[1]](#ref-1) 是这一族里影响最大的工作：它把 NeRF 的训练从一两天缩短到几秒到几分钟。它的核心是一种**输入编码**：把位置 $$\mathbf x$$ 变成一个特征向量，代替 NeRF 的位置编码送进一个小 MLP。

### 4.1 多分辨率的网格

编码由 $$L$$ 层网格组成，每层的分辨率在最粗的 $$N_{\min}$$ 和最细的 $$N_{\max}$$ 之间按几何级数增长 [[1]](#ref-1)：

<span id="eq-3"></span>

$$
N_l = \big\lfloor N_{\min}\, b^{\,l} \big\rfloor,\qquad
b = \exp\Big(\frac{\ln N_{\max} - \ln N_{\min}}{L - 1}\Big),\qquad l = 0, 1, \dots, L-1
\tag{3}
$$

第 $$l$$ 层把单位立方体 $$[0, 1]^3$$ 每个轴分成 $$N_l$$ 个格子，有 $$(N_l + 1)^3$$ 个格点，每个格点对应一个 $$F$$ 维的可训练特征。查询一点时，每一层独立地做：把 $$\mathbf x$$ 乘以 $$N_l$$，取整得到所在格子的 8 个顶点，查出它们的特征，按 [式 (1)](#eq-1) 三线性插值，得到这一层的 $$F$$ 维特征。

论文的默认值是 $$L = 16$$、$$F = 2$$、$$N_{\min} = 16$$，$$N_{\max}$$ 按任务取 512 到 524288（NeRF 取场景尺寸的 2048 倍），增长因子 $$b$$ 在 1.26 到 2 之间 [[1]](#ref-1)。例如 $$N_{\max} = 2048$$ 时 $$b = 128^{1/15} \approx 1.38$$，16 层的分辨率是 16、22、30、42、58、80、111、153、212、294、406、561、776、1072、1482、2048。层数多、增长慢，相邻两层之间只差 38%，每个尺度都有一层负责。

### 4.2 空间哈希

如果每层都稠密存储，最细一层就有 $$2049^3 \approx 86$$ 亿个格点。Instant-NGP 给每一层分配一张**固定大小**的表，最多 $$T$$ 个表项（论文取 $$2^{14}$$ 到 $$2^{24}$$）：

- 粗层的格点数 $$(N_l + 1)^3 \le T$$ 时，一个格点对应一个表项，按 $$i + (N_l+1)\,j + (N_l+1)^2 k$$ 直接索引，没有碰撞。
- 细层的格点比表项多，就用一个**空间哈希函数**把格点的整数坐标 $$(i_1, i_2, i_3)$$ 映射到表的下标 [[1]](#ref-1)：

<span id="eq-4"></span>

$$
h(i_1, i_2, i_3) = \big(i_1 \pi_1 \oplus i_2 \pi_2 \oplus i_3 \pi_3\big) \bmod T,
\qquad \pi_1 = 1,\ \pi_2 = 2\,654\,435\,761,\ \pi_3 = 805\,459\,861
\tag{4}
$$

$$\oplus$$ 是按位异或。每个坐标乘一个大质数相当于一个伪随机的置换，异或把三个方向的影响打散。注意 $$\pi_1$$ 是 1 而不是质数：论文指出，要让三个方向（伪）独立，只需要置换其中 $$d - 1$$ 个，$$\pi_1 = 1$$ 让沿 $$x$$ 方向相邻的格点落在相邻的表项上，对缓存更友好 [[1]](#ref-1)。

**手算一个例子。** 取 $$T = 2^{19}$$，$$N_{\max} = 2048$$ 的第 5 层（$$N_5 = 80$$，$$81^3 = 531{,}441 > 2^{19}$$，是第一个需要哈希的层）里的格点 $$(24, 48, 72)$$。因为 $$T$$ 是 2 的幂，取模就是保留最低 19 位，而异或是按位的，所以可以先把每个乘积对 $$2^{19}$$ 取模：

- $$48 \times 2\,654\,435\,761 = 127\,412\,916\,528 \equiv 446\,768$$；
- $$72 \times 805\,459\,861 = 57\,993\,109\,992 \equiv 41\,448$$；
- $$h = 24 \oplus 446\,768 \oplus 41\,448 = 422\,080$$。

它沿 $$x$$ 方向的邻居 $$(25, 48, 72)$$ 只改变了第一项：$$24 \oplus 25 = 1$$，所以 $$h = 422\,081$$，正好是相邻的表项。GPU 上的实现用 32 位无符号整数做乘法，溢出就自然地对 $$2^{32}$$ 取模；因为 $$T \le 2^{32}$$ 是 2 的幂，结果和精确的整数运算完全相同（[第 8.6 节](#86-代码检查)的检查验证了这一点）。

**一层有多拥挤。** 最细一层有约 86 亿个格点共享 52 万个表项，平均每个表项被约 1.6 万个格点共用。好在场景里真正重要的格点（物体表面附近）只占很小一部分。哈希函数把格点近似均匀地撒到表里：随机取 $$T$$ 个格点，用到的不同表项数应该接近 $$T(1 - 1/e) \approx 0.632\,T$$，[第 8.6 节](#86-代码检查)的检查里是 331,109（期望 331,413）。

<figure class="tp-fig">
<svg viewBox="0 0 780 280" role="img" aria-label="多分辨率哈希编码：两层网格，各自找到包含查询点的格子顶点，映射到各自的表里，插值后拼接，送入小 MLP">
  <defs><marker id="tpb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="20" y="40" width="180" height="180" fill="#ffffff" stroke="#344054"/>
  <g stroke="#9bb7d4" stroke-width="1.4"><path d="M65 40 V220 M110 40 V220 M155 40 V220 M20 85 H200 M20 130 H200 M20 175 H200"/></g>
  <g stroke="#f4b6be" stroke-dasharray="3 2"><path d="M42.5 40 V220 M87.5 40 V220 M132.5 40 V220 M177.5 40 V220 M20 62.5 H200 M20 107.5 H200 M20 152.5 H200 M20 197.5 H200"/></g>
  <g fill="#2f5d8a"><circle cx="110" cy="85" r="4"/><circle cx="155" cy="85" r="4"/><circle cx="110" cy="130" r="4"/><circle cx="155" cy="130" r="4"/></g>
  <g fill="#d1495b"><circle cx="110" cy="85" r="2.6"/><circle cx="132.5" cy="85" r="3"/><circle cx="110" cy="107.5" r="3"/><circle cx="132.5" cy="107.5" r="3"/></g>
  <circle cx="124" cy="98" r="4.5" fill="#ffffff" stroke="#202124" stroke-width="1.6"/>
  <text x="128" y="94" class="sm">x</text>
  <text x="20" y="30" class="sm" fill="#2f5d8a">第 0 层（粗，蓝）</text>
  <text x="120" y="30" class="sm" fill="#b42318">第 1 层（细，红）</text>
  <text x="110" y="240" text-anchor="middle" class="sm">每层找到包含 x 的格子的 2ᵈ 个顶点</text>
  <rect x="262" y="52" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="64" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="76" width="26" height="12" fill="#9bb7d4" stroke="#98a2b3"/>
  <rect x="262" y="88" width="26" height="12" fill="#9bb7d4" stroke="#98a2b3"/>
  <rect x="262" y="100" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="112" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="124" width="26" height="12" fill="#9bb7d4" stroke="#98a2b3"/>
  <rect x="262" y="136" width="26" height="12" fill="#9bb7d4" stroke="#98a2b3"/>
  <rect x="262" y="148" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="160" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="172" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="184" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="196" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="262" y="208" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="52" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="64" width="26" height="12" fill="#f4b6be" stroke="#98a2b3"/>
  <rect x="352" y="76" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="88" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="100" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="112" width="26" height="12" fill="#f4b6be" stroke="#98a2b3"/>
  <rect x="352" y="124" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="136" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="148" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="160" width="26" height="12" fill="#f4b6be" stroke="#98a2b3"/>
  <rect x="352" y="172" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="184" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="352" y="196" width="26" height="12" fill="#f4b6be" stroke="#98a2b3"/>
  <rect x="352" y="208" width="26" height="12" fill="#ffffff" stroke="#98a2b3"/>
  <text x="275" y="236" text-anchor="middle" class="sm" fill="#2f5d8a">第 0 层的表</text>
  <text x="275" y="250" text-anchor="middle" class="sm">1:1</text>
  <text x="368" y="236" text-anchor="middle" class="sm" fill="#b42318">第 1 层的表</text>
  <text x="368" y="250" text-anchor="middle" class="sm">哈希到 T 项</text>
  <path d="M160 92 Q215 70 258 82" stroke="#2f5d8a" fill="none" marker-end="url(#tpb)"/>
  <path d="M138 104 Q250 150 348 118" stroke="#b42318" fill="none" marker-end="url(#tpb)"/>
  <text x="300" y="272" text-anchor="middle" class="mono">h(i) = (i₁π₁ ⊕ i₂π₂ ⊕ i₃π₃) mod T</text>
  <path d="M290 70 C 330 22, 392 34, 420 92" stroke="#2f5d8a" fill="none" marker-end="url(#tpb)"/>
  <path d="M380 140 L420 150" stroke="#b42318" fill="none" marker-end="url(#tpb)"/>
  <rect x="422" y="86" width="56" height="28" rx="4" fill="#eef4ff" stroke="#2f5d8a"/><text x="450" y="104" text-anchor="middle">插值 f₀</text>
  <rect x="422" y="136" width="56" height="28" rx="4" fill="#fde7e7" stroke="#d1495b"/><text x="450" y="154" text-anchor="middle">插值 f₁</text>
  <text x="450" y="186" text-anchor="middle" class="sm">… 共 L 层</text>
  <path d="M478 100 L506 116" stroke="#475467" marker-end="url(#tpb)"/><path d="M478 150 L506 134" stroke="#475467" marker-end="url(#tpb)"/>
  <rect x="508" y="80" width="26" height="90" rx="3" fill="#ffffff" stroke="#344054"/>
  <text x="521" y="194" text-anchor="middle" class="sm">拼接</text>
  <text x="521" y="208" text-anchor="middle" class="sm">L·F 维</text>
  <path d="M534 125 L560 125" stroke="#475467" marker-end="url(#tpb)"/>
  <rect x="562" y="105" width="64" height="40" rx="5" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="594" y="123" text-anchor="middle">小 MLP</text><text x="594" y="138" text-anchor="middle" class="sm">64 宽</text>
  <text x="594" y="72" text-anchor="middle" class="sm">方向编码 ξ</text>
  <path d="M594 78 L594 102" stroke="#3b8c5a" marker-end="url(#tpb)"/>
  <path d="M626 125 L652 125" stroke="#475467" marker-end="url(#tpb)"/>
  <rect x="654" y="109" width="50" height="32" rx="4" fill="#fde7e7" stroke="#d1495b"/><text x="679" y="129" text-anchor="middle">σ, c</text>
</svg>
<figcaption>多分辨率哈希编码（按 Instant-NGP 论文图 3 的思路重画，二维示意）。每一层独立地找到包含查询点的格子的顶点（蓝：粗层，红：细层），粗层的顶点一一对应表项，细层的顶点经哈希函数映射到大小为 T 的表里（表中着色的格子）。每层插值出 F 维特征，L 层拼接起来（再加上方向编码）送进小 MLP。</figcaption>
</figure>

### 4.3 拼接特征和小 MLP

$$L$$ 层各自插值出 $$F$$ 维特征，拼接成 $$LF$$ 维（默认 32 维）的向量，再拼上其他输入（如方向的编码 $$\xi$$），送进小 MLP [[1]](#ref-1)。用于 NeRF 时，网络分成两段，结构上沿用了 NeRF“密度只看位置”的设计（[NeRF 篇第 3 节](/deep-learning/nerf/#3-场景表示辐射场)）：

- **密度 MLP**：一个 64 宽的隐藏层，输入哈希编码，输出 16 个数，第一个当作对数密度（取指数得到 $$\sigma$$）；
- **颜色 MLP**：两个 64 宽的隐藏层，输入是密度 MLP 的 16 个输出和方向在前 16 个球谐基函数上的投影（$$\ell = 0, \dots, 3$$，即 3D Gaussian Splatting 篇说的 3 阶；论文按阶的个数称为 degree 4），输出 RGB。

两段加起来只有约 1 万个参数，和 NeRF 的 60 万个相比小了两个数量级。论文的图 2 在同一个 NeRF 实现里、都训练 11,000 步，比较了不同的编码 [[1]](#ref-1)（这是短训练下的数字，不是收敛值）：不用编码的 MLP（41.1 万参数）用了 11 分 28 秒，PSNR 18.56；频率编码配 8 层 256 宽的 MLP（43.8 万）12 分 45 秒、22.90；$$128^3$$ 的稠密特征网格配小 MLP（3360 万）1 分 9 秒、22.35；$$T = 2^{14}$$ 的哈希编码（49.4 万，和频率编码相近）1 分 48 秒、22.61；$$T = 2^{19}$$（1260 万）1 分 47 秒、24.58。参数量相近时，哈希编码的质量和频率编码相当，训练时间约为后者的 1/7；把表增大到 $$2^{19}$$，质量明显提高，训练时间几乎不变。

为什么还需要 MLP？论文的图 11 把 MLP 换成一个线性层：高光细节没了，背景里出现哈希碰撞造成的噪声 [[1]](#ref-1)。小 MLP 一是要表示随方向变化的颜色，二是要把各层的特征组合起来，消解碰撞（下一节）。它只多花约 15% 的时间。

### 4.4 碰撞为什么可以容忍

哈希表没有任何碰撞处理（不探测、不分桶、不链接），两个格点落到同一个表项上，就共用同一个特征。为什么这不会毁掉结果？论文给了三个理由 [[1]](#ref-1)：

1. **重要的点主导梯度。** 碰撞的格点的梯度会加在同一个表项上，相当于取平均。但不同的点对损失的贡献相差极大：可见表面上的点权重 $$w_i = T_i\alpha_i$$ 大、密度大，梯度大；空气里或者被挡住的点几乎没有梯度。所以表项会被优化成“表面上那个点需要的值”，空气里共用这个表项的点拿到一个错误的特征也无所谓，只要它解码出的密度仍然很小。用 NeRF 篇[第 4.6 节](/deep-learning/nerf/#46-梯度)的话说，被挡住和在空气里的点，梯度本来就接近 0。
2. **粗层没有碰撞，碰撞在各层之间是独立的。** 最粗的几层是一一映射，整个编码因此是单射的：两个不同的点至少在粗层上的特征不同。细层的碰撞是伪随机的，两个点同时在所有细层上都碰撞的概率很小。小 MLP 看到的是全部 $$L$$ 层的拼接，可以利用没有碰撞的那些层把它们区分开。
3. **自适应。** 训练样本集中在哪里（比如占据网格让采样点只落在物体附近，[第 4.6 节](#46-实用细节)），表的容量就被哪里的格点占用，相当于不需要显式维护的稀疏结构。

代价是一些细小的“颗粒状”伪影：MLP 不能完全补偿碰撞时，结果上会出现高频的噪声，论文在 SDF 上观察得最明显 [[1]](#ref-1)。

### 4.5 和位置编码的关系

哈希编码和 NeRF 的位置编码做的是同一件事：把 3 维坐标变成一个高维的、包含多个尺度的特征，让后面的网络容易表示高频细节（[NeRF 篇第 5 节](/deep-learning/nerf/#5-位置编码)）。区别在于：

| | 位置编码 | 哈希编码 |
|---|---|---|
| 特征是什么 | 固定的正弦函数 $$\sin(2^k\pi p)$$、$$\cos(2^k\pi p)$$ | 可训练的表项，在格点上插值 |
| 尺度 | $$L_{\text{pe}}$$ 个频率，按 2 的幂增长 | $$L$$ 层分辨率，按 $$b$$ 增长（1.26–2） |
| 最高细节由谁决定 | 最高频率 $$2^{L_{\text{pe}}-1}\pi$$ | 最细分辨率 $$N_{\max}$$ |
| 是否局部 | 否：每个特征在整个空间都有值 | 是：一个点只用到每层 8 个表项 |
| 谁来记住场景 | 后面的大 MLP | 表本身，MLP 很小 |
| 一个样本更新多少参数 | 整个 MLP | 每层 8 个表项加一个小 MLP |

位置编码只是把坐标“摊开”，记住场景的仍然是 60 万个被所有点共享的权重，所以每一步都要更新整个网络，不同区域之间互相干扰。哈希编码把记忆搬到了表里：特征本身就是可学习的、局部的，小 MLP 只负责解码。两者在选择最高尺度时的考虑也是一样的：$$N_{\max}$$ 要和数据里实际存在的最细细节匹配，太大了，最细的几层的格点在训练样本之间得不到约束（[第 9.4 节](#94-二维实验哈希编码和位置编码)的二维实验专门设计了这个对照），这和 NeRF 篇[第 5.3 节](/deep-learning/nerf/#53-l-怎样选)里 $$L_{\text{pe}}$$ 不是越大越好的道理相同。

### 4.6 实用细节

Instant-NGP 能快到“几秒”，编码之外还有一系列工程上的设计 [[1]](#ref-1)：

- **占据网格：跳过空的区域。** 维护一个 $$128^3$$ 的位图（合成场景一个，大场景用最多 5 个逐级放大的网格），每个格子 1 位，表示“这里可能有东西”。沿射线采样时，落在空格子里的点直接跳过，不查询网络。网格每 16 步更新一次：每个格子缓存的密度乘以 0.95 衰减，再在随机抽取的格子里随机取一点查询当前的密度，取两者的最大值，最后按阈值重新设置位。阈值 $$0.01 \cdot 1024/\sqrt 3$$ 对应“一个最小步长上的不透明度约 0.01”。前 256 步更新所有格子，之后每次只更新一半（一部分均匀抽，一部分只在当前被占据的格子里抽）。
- **提前终止**：透射率降到 $$10^{-4}$$ 以下就停止沿射线前进（[NeRF 篇第 4.4 节](/deep-learning/nerf/#44-权重和-alpha-合成)）。
- **步长**：合成场景用固定步长 $$\sqrt 3/1024$$；大场景的步长和到相机的距离成正比，计算量只随场景尺寸对数增长。
- **优化器**：Adam，$$\beta_1 = 0.9$$、$$\beta_2 = 0.99$$、$$\epsilon = 10^{-15}$$，学习率 $$10^{-2}$$。很小的 $$\epsilon$$ 对哈希表很重要：大部分表项的梯度稀疏而且很弱，$$\epsilon$$ 大了会把它们的更新压没。表项用 $$\mathcal U(-10^{-4}, 10^{-4})$$ 初始化；只对 MLP 的权重加很弱的 L2 正则（$$10^{-6}$$），不对表项加。梯度恰好为 0 的表项跳过 Adam 更新。
- **大 batch**：每步约 $$2^{18}$$ 个采样点，射线数随占据情况变化，尽量多放射线（视角多样，收敛快）。
- **实现**：编码和 MLP 都是手写的 CUDA（tiny-cuda-nn [[17]](#ref-17)）。整个 MLP 融合在一个 kernel 里，中间结果留在片上存储，不写回显存；表项用半精度存储，逐层处理以利用 L2 缓存（$$T \le 2^{19}$$ 时速度基本不变，更大时 RTX 3090 的 6 MB L2 缓存放不下一层的表，速度明显下降）。论文说这比朴素的 Python 实现快一个数量级左右 [[1]](#ref-1)。

在 8 个合成场景上，它训练 15 秒的 PSNR 已经和 NeRF、NSVF 相当，训练 1 到 5 分钟和 mip-NeRF 相当，每步约 6 ms（RTX 3090）[[1]](#ref-1)。本文的纯 PyTorch 实现（[第 8.2 节](#82-多分辨率哈希编码)）和它数学上相同，但没有这些 CUDA 优化，复现不了论文里“几秒”的速度。PyTorch 生态里，NerfAcc 和 nerfstudio 提供了占据网格和射线采样的现成实现。

## 5. 张量分解：TensoRF

TensoRF [[4]](#ref-4) 换了一个角度：把整个特征体素看成一个张量，假设它是**低秩**的，只存它的低秩因子。

### 5.1 CP 分解

先看最简单的情况：一个 $$N \times N \times N$$ 的密度体素 $$\mathcal G_\sigma$$。CP（CANDECOMP/PARAFAC）分解把它写成 $$R$$ 个秩一张量之和，每个秩一张量是三个向量的外积：

<span id="eq-5"></span>

$$
\mathcal G_\sigma = \sum_{r=1}^{R} \mathbf v_r^X \circ \mathbf v_r^Y \circ \mathbf v_r^Z,
\qquad
\mathcal G_{\sigma,ijk} = \sum_{r=1}^{R} v_{r,i}^X\, v_{r,j}^Y\, v_{r,k}^Z
\tag{5}
$$

存储从 $$N^3$$ 降到 $$3NR$$。这是矩阵“秩一分解”（[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)）在三维上的推广。一个秩一分量是“三个一维函数的乘积”$$g(x)h(y)k(z)$$，只能表示轴对齐的、可分离的结构，比如一个轴对齐的长方体（它的指示函数正好是三个一维区间指示函数的乘积）；斜着的结构需要很多个分量才能拼出来（[第 6.4 节](#64-表达能力和局限)）。

### 5.2 VM 分解

CP 分解太“紧”了，需要大量分量。TensoRF 提出 VM（vector-matrix）分解：每个分量是一个向量和一个矩阵的外积，三个方向轮流 [[4]](#ref-4)：

<span id="eq-6"></span>

$$
\mathcal G_\sigma = \sum_{r=1}^{R_\sigma}
\mathbf v_{r}^{X} \circ \mathbf M_{r}^{YZ} + \mathbf v_{r}^{Y} \circ \mathbf M_{r}^{XZ} + \mathbf v_{r}^{Z} \circ \mathbf M_{r}^{XY}
\tag{6}
$$

$$\mathbf M_r^{YZ}$$ 是 $$YZ$$ 平面上的一个 $$N \times N$$ 矩阵，它本身可以是任意秩的；只在剩下的那个方向（$$X$$）上是秩一。存储是 $$3R(N^2 + N)$$，即 $$O(N^2)$$。每个分量的表达能力强得多，需要的分量数就少得多。

### 5.3 外观、插值和训练

**外观。** 颜色特征 $$\mathcal G_c$$ 是一个四维张量（三个空间维加 $$P$$ 个特征通道）。TensoRF 对空间三维用同样的 VM 分解（$$R_c$$ 组），特征通道这一维只用向量 $$\mathbf b$$，把所有 $$\mathbf b$$ 排成一个 $$P \times 3R_c$$ 的矩阵 $$\mathbf B$$。查询时把 $$3R_c$$ 个分量的值拼成一个向量，乘以 $$\mathbf B$$ 得到 $$P$$ 维的外观特征，再交给解码函数 $$S$$（球谐函数，或者一个两层、128 宽的小 MLP）和方向一起得到颜色；论文取 $$P = 27$$。密度直接是所有密度分量值之和 [[4]](#ref-4)。

**插值拆到因子上。** 对分量 $$\mathbf v^X_r \circ \mathbf M^{YZ}_r$$ 做三线性插值，等于对向量做线性插值、对矩阵做双线性插值，再相乘：$$\mathcal A_r^X(\mathbf x) = v_r^X(x)\,M_r^{YZ}(y, z)$$。原因是 [式 (1)](#eq-1) 的权重是三个方向权重的乘积，而外积的元素也是乘积，可以分组。这样查询一个点不用先恢复 8 个体素值，只要在每个因子上插值一次。

**规模。** 论文对 $$300^3$$ 的网格、$$P = 27$$ 加 1 个密度通道算过：稠密存储要 7.56 亿个参数，CP（$$R = 192$$）只要 36 万，VM 约 1700 万 [[4]](#ref-4)。在合成数据集上（V100，3 万步），除最大的一个模型外都在 30 分钟内训练完，最快的 VM 模型不到 10 分钟；最小的 VM 模型（48 个分量、$$200^3$$）只有 8.6 MB，PSNR 31.81 已经超过 NeRF，$$300^3$$ 的 VM 模型 PSNR 接近或超过 33、小于 72 MB；最大的 CP 模型（384 个分量、$$500^3$$）不到 4 MB，PSNR 31.56 [[4]](#ref-4)。全部用标准的 PyTorch 实现，没有自定义 CUDA kernel。训练时还用了 L1 稀疏正则和 TV 正则，以及从 $$128^3$$ 逐步放大到目标分辨率的粗到细策略：只要对向量和矩阵因子做线性和双线性上采样。

### 5.4 和 Triplane 的关系

把 [式 (6)](#eq-6) 里的向量因子全部换成常数 1，剩下的就是三个平面上的矩阵之和：$$\mathcal G(x, y, z) = \sum_r M_r^{XY}(x, y) + M_r^{XZ}(x, z) + M_r^{YZ}(y, z)$$。这正是下一节 Triplane 用求和融合时的形式。TensoRF 的论文里明确说过：EG3D 的三平面表示和 VM 分解相似，可以看成向量为常数的特例 [[4]](#ref-4)。[第 8.6 节](#86-代码检查)的检查用代码验证了这个等价关系。

反过来说，Triplane 比 VM 少了“沿第三个方向变化”的能力：在平面 $$XY$$ 上同一位置、$$z$$ 不同的两个点，从这个平面拿到的特征完全相同，只能靠另外两个平面来区分。这是 Triplane 的主要局限的来源（[第 6.4 节](#64-表达能力和局限)）。它换来的是结构上的简单：三个平面就是三张多通道图片。

## 6. Triplane

### 6.1 三个平面和投影取样

Triplane [[5]](#ref-5) 用三个轴对齐、互相正交的特征平面 $$\mathbf P_{xy}$$、$$\mathbf P_{xz}$$、$$\mathbf P_{yz}$$ 表示一个三维场景，每个平面是一张 $$N \times N$$、$$C$$ 个通道的特征图。查询一点 $$\mathbf x = (x, y, z)$$ 时（下图）：

1. **投影**：把 $$\mathbf x$$ 正交投影到三个平面上，也就是分别丢掉一个坐标，得到 $$(x, y)$$、$$(x, z)$$、$$(y, z)$$；
2. **双线性插值**：在每个平面上，用投影点周围的 4 个像素插值出一个 $$C$$ 维特征 $$\mathbf f_{xy}(x, y)$$、$$\mathbf f_{xz}(x, z)$$、$$\mathbf f_{yz}(y, z)$$；
3. **融合**：把三个特征合成一个（EG3D 用求和）；
4. **解码**：一个小 MLP 把融合后的特征变成密度和颜色（或者一个特征向量），交给体渲染。

<span id="eq-7"></span>

$$
\mathbf f(\mathbf x) = \mathbf f_{xy}(x, y) + \mathbf f_{xz}(x, z) + \mathbf f_{yz}(y, z),\qquad
(\sigma, c) = D_\phi\big(\mathbf f(\mathbf x)\big)
\tag{7}
$$

<figure class="tp-fig">
<svg viewBox="0 0 780 300" role="img" aria-label="Triplane 的投影取样：空间中一点投影到 XY、XZ、YZ 三个平面上，在每个平面上双线性插值出特征，融合后送入小 MLP 得到密度和颜色">
  <defs><marker id="tpc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <polygon points="60,250 220,250 300,200 140,200" fill="#dbe7f5" stroke="#2f5d8a" opacity="0.9"/>
  <polygon points="140,200 300,200 300,40 140,40" fill="#dff3e6" stroke="#3b8c5a" opacity="0.9"/>
  <polygon points="60,250 140,200 140,40 60,90" fill="#fdebd3" stroke="#f79009" opacity="0.9"/>
  <g stroke="#2f5d8a" stroke-width="0.6" opacity="0.6"><path d="M100 250 L180 200 M140 250 L220 200 M180 250 L260 200 M80 237.5 L240 237.5 M100 225 L260 225 M120 212.5 L280 212.5"/></g>
  <g stroke="#3b8c5a" stroke-width="0.6" opacity="0.6"><path d="M180 200 V40 M220 200 V40 M260 200 V40 M140 160 H300 M140 120 H300 M140 80 H300"/></g>
  <g stroke="#f79009" stroke-width="0.6" opacity="0.6"><path d="M80 237.5 V77.5 M100 225 V65 M120 212.5 V52.5 M60 210 L140 160 M60 170 L140 120 M60 130 L140 80"/></g>
  <g stroke="#98a2b3" stroke-dasharray="4 3" fill="none"><path d="M220 250 V90 M60 90 H220 M220 90 L300 40"/></g>
  <circle cx="188" cy="142" r="5" fill="#b42318"/>
  <text x="196" y="138" style="font-weight:600" fill="#b42318">x</text>
  <g stroke="#b42318" stroke-dasharray="3 3" fill="none"><path d="M188 142 L188 230"/><path d="M188 142 L236 112"/><path d="M188 142 L92 142"/></g>
  <circle cx="188" cy="230" r="4.5" fill="#2f5d8a"/>
  <circle cx="236" cy="112" r="4.5" fill="#3b8c5a"/>
  <circle cx="92" cy="142" r="4.5" fill="#f79009"/>
  <text x="200" y="244" class="sm" fill="#2f5d8a">(x, y)</text>
  <text x="244" y="108" class="sm" fill="#3b8c5a">(x, z)</text>
  <text x="66" y="158" class="sm" fill="#b54708">(y, z)</text>
  <text x="250" y="268" fill="#2f5d8a">XY 平面</text>
  <text x="228" y="34" fill="#3b8c5a">XZ 平面</text>
  <text x="16" y="74" fill="#b54708">YZ 平面</text>
  <g stroke="#475467" marker-end="url(#tpc)"><path d="M60 280 L110 280"/><path d="M60 280 L84 265"/><path d="M40 270 L40 230"/></g>
  <text x="114" y="284" class="sm">x</text><text x="88" y="262" class="sm">y</text><text x="34" y="226" class="sm">z</text>
  <rect x="380" y="58" width="110" height="34" rx="5" fill="#dff3e6" stroke="#3b8c5a"/>
  <text x="435" y="80" text-anchor="middle">f<tspan baseline-shift="sub" font-size="9">xz</tspan>(x, z)</text>
  <rect x="380" y="128" width="110" height="34" rx="5" fill="#fdebd3" stroke="#f79009"/>
  <text x="435" y="150" text-anchor="middle">f<tspan baseline-shift="sub" font-size="9">yz</tspan>(y, z)</text>
  <rect x="380" y="198" width="110" height="34" rx="5" fill="#dbe7f5" stroke="#2f5d8a"/>
  <text x="435" y="220" text-anchor="middle">f<tspan baseline-shift="sub" font-size="9">xy</tspan>(x, y)</text>
  <text x="435" y="252" text-anchor="middle" class="sm">各自双线性插值，C 维</text>
  <circle cx="545" cy="145" r="15" fill="#ffffff" stroke="#344054"/><text x="545" y="150" text-anchor="middle">+</text>
  <g stroke="#475467" fill="none" marker-end="url(#tpc)"><path d="M490 75 L532 134"/><path d="M490 145 L528 145"/><path d="M490 215 L532 156"/></g>
  <text x="540" y="184" class="sm">求和（EG3D）</text>
  <text x="540" y="198" class="sm">相乘（K-Planes）</text>
  <text x="540" y="212" class="sm">或拼接</text>
  <path d="M560 145 L592 145" stroke="#475467" marker-end="url(#tpc)"/>
  <rect x="594" y="125" width="70" height="40" rx="5" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="629" y="143" text-anchor="middle">小 MLP</text><text x="629" y="158" text-anchor="middle" class="sm">D<tspan baseline-shift="sub" font-size="8">φ</tspan></text>
  <path d="M664 145 L690 145" stroke="#475467" marker-end="url(#tpc)"/>
  <rect x="692" y="129" width="60" height="32" rx="4" fill="#fde7e7" stroke="#d1495b"/><text x="722" y="149" text-anchor="middle">σ, c</text>
  <text x="722" y="182" text-anchor="middle" class="sm">→ 体渲染</text>
</svg>
<figcaption>Triplane 的投影取样。空间中一点 x（红）沿三个坐标轴正交投影到 XY（蓝）、XZ（绿）、YZ（橙）三个特征平面上，每个投影点在所在平面上做双线性插值得到 C 维特征，三个特征融合（EG3D 用求和）后由小 MLP 解码成密度和颜色。三个平面画在包围盒的三个面上只是为了示意，投影只是丢掉一个坐标。</figcaption>
</figure>

代码就是对三个平面各调用一次二维的 `F.grid_sample`（[第 8.3 节](#83-triplane-取样)）。查询一个点只要读 $$3 \times 4 = 12$$ 个像素，存储是 $$3N^2C$$：$$N = 256$$、$$C = 32$$ 时约 630 万个参数（背景里的表）。同样的参数量，稠密体素只能做到 $$C = 32$$ 下约 $$58^3$$ 的分辨率。EG3D 的单场景实验（Tanks & Temples 的一个场景）里，等参数量的 Triplane 好于稠密特征体素，也好于 mip-NeRF，速度快 3 到 8 倍 [[5]](#ref-5)。

把特征投影到平面上的想法不是 EG3D 第一个提出的：Convolutional Occupancy Networks [[10]](#ref-10) 已经把点云的特征投影到三个正交平面上、用二维 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)）处理，再插值、解码出占据值。EG3D 的贡献是把它和体渲染、生成模型结合起来，并让它成为通用的表示。

### 6.2 怎样融合三个特征

三个 $$C$$ 维特征有三种常见的合法方式：

- **求和**（EG3D）：$$\mathbf f = \mathbf f_{xy} + \mathbf f_{xz} + \mathbf f_{yz}$$，输出仍是 $$C$$ 维，对平面的顺序是对称的。
- **拼接**：输出 $$3C$$ 维，解码器的第一层相当于给三个平面各一个线性变换再求和，比求和略强。
- **逐元素相乘**（K-Planes [[6]](#ref-6)）：$$\mathbf f = \mathbf f_{xy} \odot \mathbf f_{xz} \odot \mathbf f_{yz}$$。

求和和相乘的区别很直观（下图，用二维的“两条线”类比三个平面）：每个因子只在一个位置“点亮”，相加会点亮两条相交的线，交点处最亮；相乘只点亮交点。K-Planes 的图 3 用三平面画了同样的例子：相加得到三条相交的线，相乘只得到一个点 [[6]](#ref-6)。也就是说，相乘让一个平面可以“否决”另外两个平面的特征，天然能表示局部的结构；相加时，这种选择要交给后面的非线性解码器来做。K-Planes 的消融里，用线性解码器时相乘比相加好得多，用 MLP 解码器时只好一点 [[6]](#ref-6)。

<figure class="tp-fig">
<svg viewBox="0 0 640 210" role="img" aria-label="相加与相乘的区别：两个一维因子各点亮一格，相加点亮一个十字，相乘只点亮交点">
  <rect x="70" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="88" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="106" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="124" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="142" y="50" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="160" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="178" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="70" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="88" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="106" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="124" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="142" y="68" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="160" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="178" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="70" y="86" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="88" y="86" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="106" y="86" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="124" y="86" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="142" y="86" width="18" height="18" fill="#b42318" stroke="#d0d5dd"/>
  <rect x="160" y="86" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="178" y="86" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="70" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="88" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="106" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="124" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="142" y="104" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="160" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="178" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="70" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="88" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="106" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="124" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="142" y="122" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="160" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="178" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="70" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="88" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="106" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="124" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="142" y="140" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="160" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="178" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="70" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="88" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="106" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="124" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="142" y="158" width="18" height="18" fill="#f4b6be" stroke="#d0d5dd"/>
  <rect x="160" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="178" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="70" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="88" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="106" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="124" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="142" y="24" width="18" height="18" fill="#2f5d8a" stroke="#98a2b3"/>
  <rect x="160" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="178" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="44" y="50" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="44" y="68" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="44" y="86" width="18" height="18" fill="#3b8c5a" stroke="#98a2b3"/>
  <rect x="44" y="104" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="44" y="122" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="44" y="140" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="44" y="158" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="380" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="398" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="416" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="434" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="452" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="470" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="488" y="50" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="380" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="398" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="416" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="434" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="452" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="470" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="488" y="68" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="380" y="86" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="398" y="86" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="416" y="86" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="434" y="86" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="452" y="86" width="18" height="18" fill="#b42318" stroke="#d0d5dd"/>
  <rect x="470" y="86" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="488" y="86" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="380" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="398" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="416" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="434" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="452" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="470" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="488" y="104" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="380" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="398" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="416" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="434" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="452" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="470" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="488" y="122" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="380" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="398" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="416" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="434" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="452" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="470" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="488" y="140" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="380" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="398" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="416" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="434" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="452" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="470" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="488" y="158" width="18" height="18" fill="#ffffff" stroke="#d0d5dd"/>
  <rect x="380" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="398" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="416" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="434" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="452" y="24" width="18" height="18" fill="#2f5d8a" stroke="#98a2b3"/>
  <rect x="470" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="488" y="24" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="354" y="50" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="354" y="68" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="354" y="86" width="18" height="18" fill="#3b8c5a" stroke="#98a2b3"/>
  <rect x="354" y="104" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="354" y="122" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="354" y="140" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <rect x="354" y="158" width="18" height="18" fill="#ffffff" stroke="#98a2b3"/>
  <text x="133" y="198" text-anchor="middle">相加 g(x) + h(y)：一个十字，交点为 2</text>
  <text x="443" y="198" text-anchor="middle">相乘 g(x) · h(y)：只有交点</text>
  <text x="133" y="16" text-anchor="middle" class="sm" fill="#2f5d8a">g(x)</text>
  <text x="443" y="16" text-anchor="middle" class="sm" fill="#2f5d8a">g(x)</text>
  <text x="30" y="40" class="sm" fill="#3b8c5a">h(y)</text>
  <text x="340" y="40" class="sm" fill="#3b8c5a">h(y)</text>
</svg>
<figcaption>相加和相乘的区别（二维类比，仿 K-Planes 论文图 3）。上方的一维因子 g(x) 和左侧的 h(y) 各在一个位置取 1、其余为 0。相加（左）在整行和整列上都非零，交点处为 2；相乘（右）只在交点处非零。三平面的情形相同：相加得到三条相交的线，相乘只得到一个点。</figcaption>
</figure>

相乘也有代价：如果某个平面的特征接近 0，乘积和它的梯度都接近 0，所以 K-Planes 把空间平面初始化在 $$[0.1, 0.5]$$ 上，而不是接近 0 [[6]](#ref-6)。本文的实现也这样做。

### 6.3 为什么适合生成模型：EG3D

EG3D [[5]](#ref-5) 要解决的问题是**三维感知的图像生成**：只用大量单张照片（比如 FFHQ 人脸数据集，每张照片的相机位姿用现成的姿态估计器得到），训练一个生成器，它生成的不是一张图，而是一个三维表示，从任意角度渲染都是同一个人，而且几何合理。

**难点在于计算量。** GAN 训练要渲染上千万张图。之前的三维 GAN 要么用纯 MLP 的隐式表示（每个点都过一遍大网络，太慢，只能低分辨率），要么用三维体素加三维卷积（显存随分辨率立方增长），要么在低分辨率的三维表示之后接大量二维卷积上采样（快，但不同视角下不一致）。

**Triplane 的关键优势：它就是三张图片。** 生成三张多通道图片，正是二维卷积网络最擅长的事。EG3D 直接用 StyleGAN2（见 [GAN 篇第 5.5 节](/deep-learning/generative-models-2-gan/#55-stylegan)）的生成器，把输出从 3 通道的 RGB 改成一张 $$256 \times 256 \times 96$$ 的特征图，按通道切成三份，就是三个 32 通道的平面 [[5]](#ref-5)。整个三维表示继承了 StyleGAN2 的效率、成熟的训练技巧和好的隐空间（可以插值、风格混合）。

框架的其余部分 [[5]](#ref-5)：

- **解码器**：一个 64 宽单隐藏层、softplus 激活的 MLP，不用位置编码、坐标和方向输入，输出密度和 32 维特征。
- **神经渲染加超分辨率**：体渲染出 $$128^2$$ 的 32 通道**特征图**（每条射线共 96 个采样点，像 NeRF 一样分粗、细两遍采样），前 3 个通道当作低分辨率的 RGB；再用两个 StyleGAN2 调制卷积块把特征图上采样到 $$256^2$$ 或 $$512^2$$。
- **双判别**（dual discrimination）：判别器同时看超分辨率的结果和（上采样后的）低分辨率 RGB，拼成 6 个通道，迫使两者一致，抑制超分辨率模块引入的视角不一致。
- **位姿条件**：生成器和判别器都以相机参数为条件，让生成器能建模“相机角度和表情相关”这类数据集偏差；推理时固定条件位姿，渲染时换相机。训练时以 50% 的概率把条件位姿换成随机位姿，防止退化成一张对着相机的“广告牌”。

在 RTX 3090 上可以实时渲染 $$512^2$$ 的结果。从这里开始，“生成一个 Triplane，再体渲染”成了三维生成的一个标准做法：生成器可以是 GAN、扩散模型（在 Triplane 上做扩散），也可以是 Transformer（[第 6.6 节](#66-前馈重建和生成里的-triplane)）。

### 6.4 表达能力和局限

**一个通道能表示什么。** 用求和融合、先不考虑解码器时，每个通道表示的是 $$g_1(x, y) + g_2(x, z) + g_3(y, z)$$ 这种形式的函数：三个“只依赖两个坐标”的函数之和。这是一个很强的限制。好在后面有一个非线性的 MLP，而且有 $$C$$ 个通道，所以实际能表示的函数类大得多，但限制的痕迹还在：

**投影歧义和“鬼影”。** 平面 $$XY$$ 上的一个位置对应空间中一整条平行于 $$z$$ 轴的线，线上所有的点从这个平面拿到同样的特征。所以“哪里有东西”的信息被分散存储在三个投影里，再由解码器“求交”还原。东西少的时候这没问题，东西多了就会出现**鬼影**（ghost）：三个真实的点 $$(a, b, c')$$、$$(a, b', c)$$、$$(a', b, c)$$ 在三个平面上分别点亮了 $$(a, b)$$、$$(a, c)$$、$$(b, c)$$ 这三个位置（以及其他位置），于是空间中并不存在的第四个点 $$(a, b, c)$$ 在三个平面上的投影全都被点亮了，无论用求和还是相乘，它都和真实的点无法区分。[第 8.6 节](#86-代码检查)的检查在 $$5^3$$ 的格点上验证了这一点：放三个点，相乘融合后值为 1 的格点正好有 4 个，多出来的就是 $$(a, b, c)$$。实际场景里，MLP 和多个通道能缓解，但不能消除这类歧义。

数字人领域有一个真实的例子：PanoHead [[11]](#ref-11) 在把 EG3D 推广到 360° 全头部生成时发现，Triplane 会在后脑勺上生成一张“镜像的脸”。前脸和后脑在 $$XY$$（正面方向）平面上投影到同一个位置，共享特征；正脸的照片远多于后脑的照片，前脸的特征就“漏”到了后脑。PanoHead 的解决办法是 **tri-grid**：每个平面沿第三个轴多加几层（例如 $$D = 3$$ 层），变成三个很薄的三维网格，用三线性插值，前后的点就能拿到不同的特征。这和 TensoRF 用向量因子补上第三个方向的变化是同一个思路。

**对轴对齐的结构友好，对斜向的细节不友好。** 低秩分解不是旋转不变的。最极端的例子：一个轴对齐的正方形（的指示函数）是秩 1 的，因为它就是 $$\mathbb 1(\lvert x\rvert \lt a)\,\mathbb 1(\lvert y\rvert \lt a)$$；把它转 45°，在 $$64 \times 64$$ 的网格上秩变成 22（[第 8.6 节](#86-代码检查)用 SVD 数过）。三维里也一样：一个和坐标轴对齐的盒子、墙面、地板，在 Triplane（或 TensoRF）里很容易表示；一根斜着的细杆、一个斜面上的细密纹理，需要多得多的通道，或者干脆用平面的分辨率去“硬拼”，在平面的分辨率不够时就表现为锯齿和模糊，也就是斜向细节的混叠。这也是为什么 Triplane 的方法通常先把物体对齐到一个规范坐标系（比如人脸朝 $$+z$$、物体放正），它在这样的数据上效果最好。

**平面分辨率决定最细的细节。** 三个平面都是 $$N \times N$$，三维里任何方向上的细节都不会比 $$2/N$$ 更细；空间里大部分是空的，平面上的像素却在所有位置均匀分配，物体只占场景一小部分时浪费严重。EG3D 和 LRM 都是以物体为中心、包围盒紧贴物体的设置，正好避开了这个问题；对大场景，Triplane 远不如哈希网格灵活。

### 6.5 K-Planes：加上时间

K-Planes [[6]](#ref-6) 把平面分解推广到任意维度：$$d$$ 维的空间用 $$\binom{d}{2}$$ 个平面，每个平面对应一对坐标。三维时就是三个平面（Triplane）；四维的动态场景（$$x, y, z, t$$）用 6 个平面，称为 hexplane：

- 三个**空间平面** $$\mathbf P_{xy}, \mathbf P_{xz}, \mathbf P_{yz}$$，表示静态的部分；
- 三个**时空平面** $$\mathbf P_{xt}, \mathbf P_{yt}, \mathbf P_{zt}$$，表示随时间的变化。

一点 $$(x, y, z, t)$$ 投影到 6 个平面上取特征，**逐元素相乘**（[第 6.2 节](#62-怎样融合三个特征)），得到最终特征 [[6]](#ref-6)：

<span id="eq-8"></span>

$$
\mathbf f(x, y, z, t) = \prod_{c \in \{xy,\,xz,\,yz,\,xt,\,yt,\,zt\}} \mathbf f_c\big(\pi_c(x, y, z, t)\big)
\tag{8}
$$

$$\pi_c$$ 是投影到第 $$c$$ 个平面。相乘的一个好处是可解释：时空平面初始化为 1（乘法的单位元），一个从不运动的区域，它的时空平面特征就一直是 1，最终特征只由空间平面决定；运动的物体在时空平面上清晰可见。其他设计 [[6]](#ref-6)：

- **多尺度**：同一组平面存几份不同分辨率（例如 64、128、256、512），各自相乘，再把各尺度的特征拼接起来，思路来自 Instant-NGP 的多分辨率。
- **按维度设计的正则**：空间平面上的 TV 正则、时间方向上的平滑正则（一维 Laplacian），以及鼓励时空平面接近 1 的稀疏正则（大部分区域是静止的）。
- **线性解码器**：用学出来的颜色基代替 MLP，模型完全“白盒”，质量和 MLP 解码器相近；也提供混合版本。

用约 200 MB 表示一个直接存储需要 300 GB 以上的四维体积，压缩比约 1000 倍，而且是纯 PyTorch 实现 [[6]](#ref-6)。对数字人来说，这种“空间平面 + 时空平面”的分解是表示动态人体、表情变化的一个直接的起点。

### 6.6 前馈重建和生成里的 Triplane

前面的方法都是**逐场景优化**：给一个场景的几十张照片，从头优化出一个表示。另一条路线是训练一个大网络，输入一张或几张图片，**一次前向**直接输出三维表示。Triplane 在这里特别方便：它是固定大小、规则排列的，可以看成 $$3 \times N \times N$$ 个 token。

**LRM** [[7]](#ref-7)（Large Reconstruction Model）从一张图片输出一个 Triplane NeRF：

- **图像编码**：预训练的 DINO ViT-B/16（见 [ViT 和 CLIP 篇](/deep-learning/vit-clip/)），输入 $$512 \times 512$$ 的图片，输出 1025 个 768 维的 token。
- **图像到 Triplane 的解码器**：一组可学习的位置 embedding，形状 $$3 \times 32 \times 32$$ 个 token，作为查询；16 层 Transformer，每层先用**交叉注意力**从图像 token 中取信息，再做自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）和 MLP；相机参数（展平的外参加焦距和主点，20 维）通过调制 LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）注入每一层。输出的 token 用一个反卷积层上采样、整理成三个 $$64 \times 64$$、80 通道的平面。
- **渲染**：一个 10 层、64 宽的 MLP 从三平面特征解码出颜色和密度，体渲染出若干个其他视角的图像，用 MSE 和 LPIPS 损失监督。
- **规模**：约 5 亿参数，在 Objaverse（见[三维生成全景篇第 7.1 节](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗)）的合成渲染和 MVImgNet 的真实视频（共约 100 万个物体）上训练，128 张 A100 训练约 3 天；推理一张图约 5 秒 [[7]](#ref-7)。

**Instant3D** [[8]](#ref-8) 把它用于文本到三维：先微调一个文生图扩散模型，让它一次生成一张 $$2 \times 2$$ 的图，四格是同一个物体的四个固定视角；再用一个 LRM 式的稀疏视角重建 Transformer（相机信息改为注入图像编码器）从这四张图输出 Triplane。整个过程约 20 秒，比基于分数蒸馏、逐个优化的方法快两个数量级 [[8]](#ref-8)。

**数字人**：EG3D 本身就是在人脸（FFHQ）上做的；PanoHead [[11]](#ref-11) 把它推广到 360° 的全头部（[第 6.4 节](#64-表达能力和局限)的 tri-grid）；Trevithick 等人 [[12]](#ref-12) 用一个 ViT 编码器从一张人像照片直接预测 EG3D 的规范 Triplane，在消费级显卡上 24 fps，训练数据全部由预训练的三维 GAN 合成。生成、重建和驱动头部化身的很多工作都以“Triplane + 体渲染”作为表示。

## 7. 对比

下表把 NeRF 的 MLP、本文的几种网格表示和 3D Gaussian Splatting（见本系列的 [3D Gaussian Splatting 篇](/deep-learning/3dgs/)）放在一起。存储和速度的数字来自各自的论文，硬件不同，只能看量级。

| 表示 | 存储（典型规模） | 查询一个点 | 训练（单卡，合成场景） | 容易生成吗 | 容易编辑吗 |
|---|---|---|---|---|---|
| NeRF MLP | 约 60 万参数 × 2 个网络，约 5 MB | 一次 8 层 256 宽的 MLP，约 60 万次乘加 | 1–2 天（V100） | 难：要生成一组网络权重 | 难：几何藏在权重里 |
| 稠密体素 | $$N^3C$$；$$256^3 \times 16$$ 约 2.7 亿 | 读 8 个格点插值（+ 小 MLP） | 十几分钟（DVGO，约 $$160^3$$） | 可以用三维卷积，但分辨率受显存限制 | 容易：格子就是空间位置 |
| 稀疏体素（Plenoxels） | 只存被占据的格子，每格 28 个数 | 读 8 个格点插值，再求球谐，没有网络 | 约 11 分钟（Titan RTX） | 难：结构随场景变化 | 较容易：局部修改格子 |
| 哈希网格（Instant-NGP） | $$\le LTF$$，固定；$$2^{19}$$ 时约 1200 万 | 16 层 × 8 次查表 + 1 万参数的 MLP | 几秒到几分钟（RTX 3090，CUDA） | 难：表没有空间结构，碰撞位置伪随机 | 难：一个表项被很多位置共享 |
| TensoRF（VM） | $$O(N^2R)$$；$$300^3$$ 约 1700 万 | 每个分量一次双线性 + 一次线性插值 | 10–30 分钟（V100，纯 PyTorch） | 中：矩阵因子可以用二维网络生成，还有向量因子 | 中：分量是全局的 |
| Triplane | $$3N^2C$$；$$256^2 \times 32 \times 3$$ 约 630 万 | 3 次双线性插值 + 小 MLP | 逐场景优化快；前馈网络一次输出（LRM 约 5 秒） | 容易：三张多通道图片，2D CNN、Transformer 直接输出 | 中：改一个像素影响一整条线上的点 |
| 3D Gaussian Splatting | 几百万个高斯，每个 59 个数 | 不按点查询：投影、排序、alpha 合成 | 几分钟到几十分钟 | 难：数量不定、无序 | 容易：可以直接移动、删除高斯 |

几点说明：

- **查询代价和训练速度不完全对应。** 网格表示训练快，一半是因为查询便宜，另一半是因为更新是局部的、可以用大学习率：一个样本只动几十个参数，不像 MLP 那样每一步都在全局地“拉扯”同一组权重。
- **“容易生成”指的是能不能让一个神经网络直接输出这种表示。** 输出需要是固定大小、规则排列的张量。Triplane 是最典型的例子；稠密体素也规则，但 $$O(N^3)$$ 的输出太大；哈希表的大小固定，但表项和空间位置的对应是伪随机的，卷积和注意力利用不了相邻关系；3DGS 的高斯数量随场景变化，也没有固定顺序，不过后来也出现了逐像素预测高斯的前馈方法。
- **“容易编辑”指的是能否局部地、可预期地修改场景。** 越显式越好编辑：3DGS 和体素可以直接操作空间中的元素；MLP 和哈希网格的参数和空间位置的对应关系不直接。
- **3DGS 的位置。** 它和本文的方法都用 [NeRF 篇第 4.4 节](/deep-learning/nerf/#44-权重和-alpha-合成)的 alpha 合成，但换掉了“沿射线采样、查询一个场”的整个流程：显式的基元只放在有东西的地方，渲染时光栅化。本文的网格表示仍然要沿射线逐点查询，只是把查询变便宜了。

#### 数值示例：同一分辨率下的参数量

设每个轴上的分辨率是 $$N$$，每个格点存 $$C$$ 个数：

| 表示 | 参数量 | 例子 | 参数个数 | float32 |
|---|---|---|---|---|
| 稠密特征体素 | $$N^3 C$$ | $$N = 256$$，$$C = 16$$ | 268,435,456 | 1.07 GB |
| Plenoxels 的格子（如果稠密存储） | $$N^3 \times 28$$ | $$N = 512$$ | 3,758,096,384 | 15.0 GB |
| Triplane | $$3N^2 C$$ | $$N = 256$$，$$C = 32$$（EG3D 的平面） | 6,291,456 | 25 MB |
| 哈希网格 | $$\le L\,T\,F$$ | $$L = 16$$，$$T = 2^{19}$$，$$F = 2$$ | 12,197,850（上界 16,777,216） | 49 MB |
| NeRF 的 MLP（一个） | 和分辨率无关 | 8 层 × 256 | 595,844 | 2.4 MB |

几点观察：

- 分辨率翻倍，体素的参数变成 8 倍，Triplane 变成 4 倍，哈希网格不变（表的大小 $$T$$ 是固定的，分辨率再高也只是碰撞更多）。
- Plenoxels 每个格子存 1 个密度和 27 个球谐系数（[第 3.3 节](#33-plenoxels没有神经网络的辐射场)），$$512^3$$ 稠密存储要 15 GB，放不进一张普通显卡，所以它必须是**稀疏**的：只存物体表面附近的格子。
- 哈希网格的实际参数比上界少，是因为最粗的几层格点数不到 $$T$$，直接一一存储（[第 4.2 节](#42-空间哈希)）。这一列的 12,197,850 是本文代码按 Instant-NGP 的公式数出来的（$$N_{\min} = 16$$，$$N_{\max} = 2048$$），和原论文图 2 里 $$T = 2^{19}$$ 的约 1260 万是同一量级。

## 8. 实现

代码在 `code/grids/`：`grids.py` 是三种编码器、TensoRF 的 VM 分解、小解码器和占据网格；`train.py` 把它们接到 NeRF 篇的体渲染上，在同一个场景上训练（[第 9 节](#9-实验)）；`fit2d.py` 是二维图像拟合实验；`grids_checks.py` 是本节最后的检查；`figs.py` 画图。全部是纯 PyTorch，没有自定义 CUDA。

### 8.1 三线性插值的体素网格

#### 最小版本

[第 3.1 节](#31-三线性插值)手算的那个点，一次手写、一次用 PyTorch 的 `F.grid_sample`（本文所有网格的查询都用它）：

```python
import torch
import torch.nn.functional as F

V = torch.zeros(1, 2, 2, 2)                     # 1 个通道，下标顺序 [c, z, y, x]
corner = {(0, 0, 0): 1, (1, 0, 0): 3, (0, 1, 0): 2, (1, 1, 0): 6,
          (0, 0, 1): 0, (1, 0, 1): 4, (0, 1, 1): 5, (1, 1, 1): 8}   # (i, j, k) -> 值
for (i, j, k), v in corner.items():
    V[0, k, j, i] = v

w = torch.tensor([0.25, 0.5, 0.75])             # 点在格子里的相对位置 (wx, wy, wz)
by_hand = sum(v * torch.where(torch.tensor(c).bool(), w, 1 - w).prod()
              for c, v in corner.items())       # 8 个顶点按权重加起来
x = -1 + 2 * w                                  # 换到 grid_sample 的 [-1, 1] 坐标
g = F.grid_sample(V[None], x.view(1, 1, 1, 1, 3), align_corners=True)
print(by_hand.item(), g.item())                 # 3.09375 3.09375
```

注意两个约定：`grid_sample` 的坐标按 $$(x, y, z)$$ 给出，却对应张量的最后一维、倒数第二维、倒数第三维（W、H、D），所以体素张量的下标顺序是 `[c, z, y, x]`；`align_corners=True` 表示坐标 $$-1$$ 和 $$1$$ 正好落在两端的格点上（[第 8.1 节](#81-三线性插值的体素网格)）。完整实现在 `code/grids/`。

网格的约定（所有编码器共用）：坐标在 $$[-1, 1]^3$$，格点在 $$-1 + 2i/(N-1)$$。查询直接用 `F.grid_sample`，在 5 维输入上，`mode="bilinear"` 做的就是三线性插值：

```python
def sample_volume(grid, x):
    """grid (C, D, H, W)，x (P, 3) -> (P, C)；坐标 (x, y, z) 依次对应 W、H、D"""
    g = x.view(1, -1, 1, 1, 3)
    f = F.grid_sample(grid[None], g, mode="bilinear", align_corners=True)   # (1, C, P, 1, 1)
    return f.view(grid.shape[0], -1).T

class DenseGrid(nn.Module):
    def __init__(self, res=128, C=8):
        super().__init__()
        self.out_dim = C
        self.grid = nn.Parameter(torch.empty(C, res, res, res).uniform_(-1e-4, 1e-4))

    def forward(self, x):
        return sample_volume(self.grid, x)
```

`grid_sample` 有两个容易出错的约定：

- **坐标顺序。** `grid` 的最后一维是 $$(x, y, z)$$，但 $$x$$ 索引的是张量的最后一维 W，$$z$$ 索引的是 D。所以体素张量按 `[c, z, y, x]` 存，平面按 `[c, v, u]` 存（$$u$$ 是第一个坐标）。顺序弄反不会报错，只是场景被转置了。
- **`align_corners`。** `True` 时坐标 $$-1$$ 和 $$1$$ 落在两端格点的中心，格点 $$i$$ 在 $$-1 + 2i/(N-1)$$；`False` 时 $$-1$$ 和 $$1$$ 落在两端像素的外边缘，像素 $$i$$ 的中心在 $$-1 + (2i+1)/N$$。两种都能用，但写入和读取必须用同一种。本文都用 `True`，这样“格点上的值等于存储的值”，最容易检查；EG3D 的官方代码用的是 `False`。

`grids.py` 里还有一个手写的 `trilinear`，按 [式 (1)](#eq-1) 逐个顶点加权，只用来和 `grid_sample` 对照。

### 8.2 多分辨率哈希编码

[式 (3)](#eq-3) 和 [式 (4)](#eq-4)，每层一张表，粗层直接索引，细层哈希：

```python
PRIMES = (1, 2654435761, 805459861)

class HashGrid(nn.Module):
    def __init__(self, L=16, F=2, log2_T=19, n_min=16, n_max=2048, dim=3):
        super().__init__()
        self.dim, self.T, self.out_dim = dim, 2 ** log2_T, L * F
        self.b = math.exp((math.log(n_max) - math.log(n_min)) / (L - 1))
        self.res = [math.floor(n_min * self.b ** l + 1e-6) for l in range(L)]
        self.dense = [(n + 1) ** dim <= self.T for n in self.res]    # 这一层能否一一存储
        sizes = [(n + 1) ** dim if dn else self.T for n, dn in zip(self.res, self.dense)]
        self.tables = nn.ParameterList(
            [nn.Parameter(torch.empty(s, F).uniform_(-1e-4, 1e-4)) for s in sizes])
        corners = list(itertools.product((0, 1), repeat=dim))          # 2^d 个顶点的偏移
        self.register_buffer("corners", torch.tensor(corners))
        self.register_buffer("primes", torch.tensor(PRIMES[:dim]))

    def index(self, ijk, l):
        if self.dense[l]:                                   # 粗层：i + (N+1) j + (N+1)^2 k
            n1 = self.res[l] + 1
            return sum(ijk[..., k] * n1 ** k for k in range(self.dim))
        h = ijk[..., 0] * self.primes[0]
        for k in range(1, self.dim):
            h = h ^ (ijk[..., k] * self.primes[k])          # 按位异或
        return h & (self.T - 1)                             # T 是 2 的幂，等于 mod T

    def forward(self, x):
        u = ((x + 1) / 2).clamp(0, 1)                       # [-1, 1] -> [0, 1]
        feats = []
        for l, n in enumerate(self.res):
            p = u * n
            p0 = p.floor().long().clamp(max=n - 1)          # 所在格子；u = 1 归到最后一格
            w = p - p0
            idx = self.index(p0[:, None] + self.corners, l)                   # (P, 2^d)
            wt = torch.where(self.corners.bool(), w[:, None], 1 - w[:, None]).prod(-1)
            feats.append((wt[..., None] * self.tables[l][idx]).sum(1))        # (P, F)
        return torch.cat(feats, -1)                                           # (P, L F)
```

几个细节：

- **分辨率取整加 `1e-6`。** 按 [式 (3)](#eq-3)，$$N_{\min} b^{L-1}$$ 在数学上正好等于 $$N_{\max}$$，但浮点运算会得到 255.99999，向下取整成 255。加一个很小的数让最细一层正好是 $$N_{\max}$$。
- **整数运算。** 坐标最大约 $$2^{11}$$，乘以约 $$2^{31.3}$$ 的质数，不超过 $$2^{43}$$，int64 不会溢出；结果的低位和 CUDA 里 uint32 溢出后的结果一样（[第 4.2 节](#42-空间哈希)）。
- **每层的表大小是 $$\min(T, (N_l+1)^3)$$**，所以参数量可以按层手算（`hash_params`），检查里和实际的参数量对照。
- **它很吃显存。** 每一层都要为每个点保存 8 个下标、8 个权重和 8 个 $$F$$ 维特征用于反向传播（见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)），$$P$$ 个点、16 层就是 $$P \times 16 \times 8$$ 量级的中间结果。tiny-cuda-nn 在一个 kernel 里算完，不保存这些中间结果。

### 8.3 Triplane 取样

三个平面放在一个 `(3, C, N, N)` 的参数里，三个投影一起交给 `grid_sample`（batch 维就是三个平面）：

```python
class Triplane(nn.Module):
    PLANES = ((0, 1), (0, 2), (1, 2))       # XY、XZ、YZ：（宽度方向的坐标，高度方向的坐标）

    def __init__(self, res=128, C=16, fuse="sum"):
        super().__init__()
        self.fuse = fuse
        self.out_dim = 3 * C if fuse == "concat" else C
        lo, hi = (0.1, 0.5) if fuse == "prod" else (-1e-4, 1e-4)   # 相乘时不能从 0 附近开始
        self.planes = nn.Parameter(torch.empty(3, C, res, res).uniform_(lo, hi))

    def sample(self, x):
        """x (P, 3) -> (3, P, C)：三个平面上各自双线性插值的特征"""
        g = torch.stack([x[:, [a, b]] for a, b in self.PLANES])[:, :, None]     # (3, P, 1, 2)
        f = F.grid_sample(self.planes, g, mode="bilinear", align_corners=True)  # (3, C, P, 1)
        return f[..., 0].permute(0, 2, 1)

    def forward(self, x):
        f = self.sample(x)
        if self.fuse == "sum":
            return f.sum(0)
        if self.fuse == "prod":
            return f.prod(0)
        return torch.cat(tuple(f), -1)
```

`x[:, [a, b]]` 就是“投影”：丢掉第三个坐标。`grid_sample` 在 4 维输入上做双线性插值，`g[..., 0]` 对应平面的宽度方向。`grids.py` 里的 `VMGrid` 是 TensoRF 的 VM 分解：在同样三个平面的矩阵因子之外，再给每个分量一个沿第三个轴的向量因子（用一个宽度为 1 的二维 `grid_sample` 做线性插值），两者相乘。

### 8.4 解码器和渲染器

所有网格编码器后面接同一个小解码器，结构仿照 Instant-NGP（[第 4.3 节](#43-拼接特征和小-mlp)）：

```python
class GridField(nn.Module):
    def __init__(self, enc, hidden=64, geo=16, L_d=4):
        super().__init__()
        self.enc, self.L_d = enc, L_d
        self.density = nn.Sequential(nn.Linear(enc.out_dim, hidden), nn.ReLU(),
                                     nn.Linear(hidden, geo))
        self.color = nn.Sequential(nn.Linear(geo + 3 + 6 * L_d, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, x, d):
        h = self.density(self.enc(x))                       # 16 维，第一个是原始密度
        sigma = F.softplus(h[..., 0] - 1)                   # 插值之后再激活
        rgb = torch.sigmoid(self.color(torch.cat([h, posenc(d, self.L_d)], -1)))
        return sigma, rgb
```

和 Instant-NGP 的区别：方向用 NeRF 篇的 `posenc(d, 4)`（27 维）而不是球谐编码；密度用平移过的 softplus（DVGO 的做法）而不是指数，纯 PyTorch 下数值更稳。`GridField` 和 NeRF 篇的 `NeRF` 接口相同，都是 `(x, d) -> (sigma, rgb)`，所以可以直接互换。

渲染器用 NeRF 篇的 `stratified` 和 `volume_render`（[NeRF 篇第 8.3 节](/deep-learning/nerf/#83-分层采样和体渲染)），只加了一步：包围盒外面（以及占据网格判为空）的点不查询，密度记为 0：

```python
class Renderer(torch.nn.Module):
    def __init__(self, field, n=256, occ=None):
        super().__init__()
        self.field, self.n, self.occ = field, n, occ

    def forward(self, o, d, perturb=True):
        t = stratified(len(o), self.n, perturb, o.device)
        x = o[:, None] + t[..., None] * d[:, None]                 # (R, N_s, 3)
        m = (x.abs() <= 1).all(-1)                                 # 在场景的包围盒里
        if self.occ is not None:
            m = m & self.occ(x)                                    # 并且在被占据的格子里
        sigma, rgb = x.new_zeros(x.shape[:2]), x.new_zeros(x.shape)
        if m.any():
            s, c = self.field(x[m], d[:, None].expand_as(x)[m])    # 只查询需要的点
            sigma[m], rgb[m] = s, c
        return {"fine": volume_render(sigma, rgb, t), "n_queried": m.sum().item()}
```

返回 `{"fine": ...}` 是为了直接复用 NeRF 篇的 `render_image` 和 `evaluate`。`OccupancyGrid`（`grids.py`）是 [第 4.6 节](#46-实用细节)的简化版：$$64^3$$ 个格子，每 16 步更新一次，缓存的密度乘 0.95 再和新查询的密度取最大值，阈值取 $$\min(\text{平均密度},\ 0.01/\delta)$$（$$\delta$$ 是采样步长，对应每一步不透明度约 0.01）；前 256 步更新所有格子，之后随机更新一半。和原版不同的是，它不能真正“跳过”采样，只是把空格子里的点从查询中去掉，所以省下的是网络的计算，采样数不变。

### 8.5 训练

训练循环和 NeRF 篇相同（跨照片随机取射线、MSE 损失），只有优化器不同：网格模型按 Instant-NGP 用 Adam（学习率 $$10^{-2}$$、$$\beta_2 = 0.99$$、$$\epsilon = 10^{-15}$$），NeRF 的 MLP 用 NeRF 篇的设置（$$5 \times 10^{-4}$$）；两者都指数衰减到初始值的 1/10。可选的 TV 正则（`--tv`）对体素和 Triplane 的相邻格点差的平方取平均，默认关闭：合成场景有 100 张训练图，Plenoxels 在合成场景上也只在第一阶段使用 TV [[2]](#ref-2)。

```python
if cfg["kind"] == "mlp":
    opt = torch.optim.Adam(field.parameters(), lr=5e-4)
else:
    opt = torch.optim.Adam(field.parameters(), lr=1e-2, betas=(0.9, 0.99), eps=1e-15)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))
for step in range(1, steps + 1):
    if occ is not None:
        occ.update(field, step)                             # 每 16 步更新一次
    idx = torch.randint(len(O), (batch,), device=device)
    out = model(O[idx], D[idx])
    loss = ((out["fine"][0] - C[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
```

计时只统计训练（每步前后 `torch.cuda.synchronize()`），不含中间的评测。

> **易错点**
>
> 1. **`grid_sample` 的坐标顺序。** $$(x, y, z)$$ 对应 (W, H, D)。体素按 `[c, z, y, x]` 存；把平面 $$XZ$$ 写成 `x[:, [2, 0]]` 也能训练，只是和别的代码（比如从生成器输出的平面）对不上。
> 2. **`align_corners` 前后一致。** 写入（初始化、上采样、从别处导入）和读取用同一种约定，否则所有特征都偏移半个像素。
> 3. **坐标要先归一化到 $$[-1, 1]$$。** 超出范围时 `grid_sample` 默认返回 0（`padding_mode="zeros"`），哈希编码这里会被 `clamp` 到边界，两种都会让包围盒外的点拿到没有意义的特征，所以渲染器显式地把盒子外的密度设为 0。
> 4. **相乘融合不能用接近 0 的初始化。** 三个接近 0 的数相乘，梯度也接近 0，训练不动。
> 5. **网格的学习率比 MLP 大得多。** 用 NeRF 的 $$5 \times 10^{-4}$$ 训练哈希表会慢很多；反过来用 $$10^{-2}$$ 训练 8 层的 MLP 会发散。

### 8.6 代码检查

`grids_checks.py` 不做训练，只检查公式和代码是否一致，2 个 CPU 线程上约 1 秒：

```python
# 1. 三线性插值一节里的手算例子：trilinear 和 grid_sample 都是 3.09375
# 2. trilinear == grid_sample(align_corners=True)；格点上等于格点值；
#    align_corners=False 时格点要换成 -1 + (2i + 1) / N 才对得上
assert (trilinear(G, x) - sample_volume(G, x)).abs().max() < 1e-5
assert (sample_volume(G, xv) - G[:, k, j, i].T).abs().max() < 1e-5
# 3. 格点值来自仿射函数时，插值处处精确
# 4. 哈希：下标都在 [0, T)；粗层是一一映射；int64 结果 == uint32 溢出的结果；
#    一个点在每层只有 8 个表项得到梯度
assert torch.equal(h32 & (h.T - 1), h.index(ijk, l))
# 5. 参数量：对比一节里的表、实验的四个预算，和手算的公式一致
assert n_params(HashGrid(16, 2, 19, 16, 2048)) == hash_params(16, 2, 19, 16, 2048)
# 6. Triplane 的三个平面拿到的是正确的那对坐标
# 7. 向量因子全为 1 的 VM 分解 == 求和的 Triplane
# 8. 鬼影：放三个点，相乘的 Triplane 在第四个点上也是 1
# 9. 秩：轴对齐的正方形是秩 1，转 45° 后不是
# 10. 占据网格只标记有密度的那个格子
# 11. 实验的每个设置都能构建并渲染 4 条射线（只做一次前向）
```

输出（节选）：

```text
example {'trilinear': 3.09375, 'grid_sample': 3.09375}
grid_sample {'trilinear_vs_grid_sample': 2.4e-07, 'on_vertex_err': 6.0e-07,
             'align_false_same_coords_err': 3.22, 'align_false_shifted_coords_err': 6.0e-07}
affine_err 4.8e-07
hash_levels {'b': 1.3819, 'levels': [[16, True, 4913], [22, True, 12167], ...,
             [58, True, 205379], [80, False, 524288], ..., [2048, False, 524288]]}
hash_fill {'vertices': 524288, 'distinct_entries': 331109, 'expected': 331413.2}
hash_grad_rows_per_level [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]
params {'dense_256_C16': 268435456, 'dense_512_plenoxels_28': 3758096384,
        'triplane_256_C32': 6291456, 'hash_L16_T19_bound': 16777216,
        'hash_L16_T19_actual': 12197850, 'nerf_mlp': 595844, 'vm_300_R16': 4334400}
budgets {'mlp': 595844, 'voxel': 562432 + 8531, 'hash': 479458 + 10323,
         'triplane': 589824 + 9043}   # 编码 + 解码器，原输出是嵌套的字典
triplane_projection_err 1.2e-07
vm_ones_vs_triplane 0.0
ghost {'prod': {'max': 1.0, 'n_at_max': 4, 'ghost_at_max': True},
       'sum': {'max': 3.0, 'n_at_max': 4, 'ghost_at_max': True}}
rank {'aligned': {'rank_exact': 1}, 'rotated_45': {'rank_exact': 22}}
occupancy {'occupied_cells': 1, 'in': True, 'neighbour': False}
all checks passed
```

几点说明：

- **第 2 项**：`align_corners=False` 时，用 `True` 的格点坐标去读，误差达到 3.2（读到的是相邻格点的混合）；换成 $$-1 + (2i+1)/N$$ 就对上了。两种约定都对，混用就错。
- **第 4 项**：$$N_{\max} = 2048$$、$$T = 2^{19}$$ 时，前 5 层（16 到 58）是一一映射，从 $$N_5 = 80$$ 开始哈希，和 [第 4.2 节](#42-空间哈希)的手算一致。随机取 $$T$$ 个最细层的格点，用到 331,109 个不同的表项，和“均匀随机撒点”的期望 $$T(1 - 1/e) = 331{,}413$$ 几乎相同。一个点在每层恰好让 8 个表项得到梯度，这就是“更新是局部的”。
- **第 5 项**：实验的四个预算，编码部分都是按公式手算的值：体素 $$52^3 \times 4 = 562{,}432$$，Triplane $$3 \times 128^2 \times 12 = 589{,}824$$，哈希网格按层累加 $$\min(T, (N_l+1)^3) \times 2 = 479{,}458$$；NeRF 的 MLP 是 595,844，和 NeRF 篇数的一样。
- **第 8 项**：[第 6.4 节](#64-表达能力和局限)的鬼影。相乘时值为 1 的格点有 4 个，3 个是放进去的点，1 个是鬼影；相加时最大值 3 也出现在这 4 个点上，同样分不开。
- **第 9 项**：轴对齐的正方形精确秩 1；转 45° 后在 $$64 \times 64$$ 的网格上秩为 22（大于最大奇异值 1% 的奇异值也是 22 个）。

## 9. 实验

本节设计两个实验：在 NeRF 篇的同一个合成场景上，参数量相近（约 50 万到 60 万）时比较 NeRF 的 MLP、稠密体素、哈希网格和 Triplane 的 PSNR 随训练时间的变化；再用一个二维图像拟合的小实验比较哈希编码和位置编码。所有实验均在单张 NVIDIA A100-SXM4-80GB GPU 上运行完成（6 个 3D 设置各 20,000 步共约 35 分钟，二维实验约 1 分钟，单卡独占未共享）。

### 9.1 场景和设置

**场景**：和 NeRF 篇[第 9.1 节](/deep-learning/nerf/#91-场景和设置)完全相同（棋盘格底板、红球、蓝方块、黄柱子，球上有随视角移动的高光；100×100，训练 100 张、测试 8 张，白背景）。

**共同的设置**：每个模型都只用一个网络，每条射线 256 个分层采样点（见[NeRF 篇第 6.1 节](/deep-learning/nerf/#61-分层采样)；和 NeRF 篇的 `no_hier` 设置相同，查询次数和完整 NeRF 一样），包围盒 $$[-1, 1]^3$$ 外的点密度为 0；每步 2048 条射线，2 万步，学习率指数衰减到 1/10；每 500 步在 2 个测试视角上评测一次，记录（不含评测的）训练时间；最后在全部 8 个测试视角上算 PSNR 和深度误差。单个种子。

**六个设置**（`train.py` 的 `CONFIGS`，参数量由 [第 8.6 节](#86-代码检查)的检查确认）：

| 设置 | 场的表示 | 编码参数 | 解码器参数 | 合计 |
|---|---|---|---|---|
| `mlp` | NeRF 的 MLP（8 层 × 256，位置编码 $$L_{\text{pe}} = 10 / 4$$） | — | 595,844 | 595,844 |
| `voxel` | 稠密体素 $$52^3$$，$$C = 4$$ | 562,432 | 8,531 | 570,963 |
| `hash` | 哈希网格 $$L = 16$$，$$F = 2$$，$$T = 2^{14}$$，$$N_{\min} = 16$$，$$N_{\max} = 256$$ | 479,458 | 10,323 | 489,781 |
| `triplane` | Triplane $$128^2$$，$$C = 12$$，求和 | 589,824 | 9,043 | 598,867 |
| `triplane_prod` | 同上，相乘（K-Planes 的融合方式） | 589,824 | 9,043 | 598,867 |
| `hash_occ` | 同 `hash`，加 $$64^3$$ 的占据网格 | 479,458 | 10,323 | 489,781 |

参数预算按 NeRF 的一个 MLP（约 60 万）来定，所以网格的分辨率都不高：体素每个轴 52 个格点（格点间距约 0.039），Triplane 128（约 0.016），哈希网格最细一层 256 但有碰撞。作为参照，图像上一个像素在场景中心处大约覆盖 0.02。

### 9.2 预期

下面是根据前面的分析和论文结果做的预期，不是实验结果：

- **按步数看，网格模型收敛快得多。** 一个样本只更新局部的参数、学习率大 20 倍；前几百步网格模型的测试 PSNR 应该明显高于 MLP。这是 Instant-NGP 图 2 的主要结论（同样 11,000 步、参数量相近时，哈希编码的训练时间约为频率编码的 1/7）[[1]](#ref-1)。
- **按时间看，差距会比论文小。** 纯 PyTorch 的哈希编码每层都要做 gather、保存中间结果，是访存密集的，每步的时间不一定比 8 层 MLP 少多少；论文的数量级优势有很大一部分来自 CUDA 实现（[第 4.6 节](#46-实用细节)）。`hash_occ` 跳过空格子，每条射线实际查询的点数（json 里的 `queried_per_ray`）应该明显少于不加占据网格时，每步更快，质量相近。
- **最终质量：哈希网格应该最好，稠密体素最差。** 体素的分辨率受预算限制（格点间距约是像素尺寸的两倍），细柱子、棋盘格的边缘会模糊。Triplane 在这个场景上应该不错：除了球，所有物体都是轴对齐的长方体，正好是低秩结构最擅长的（[第 6.4 节](#64-表达能力和局限)）。这是一个对 Triplane 有利的场景，结论不能直接推广到斜向结构多的场景。
- **相乘和相加差别不大。** 有 MLP 解码器时，K-Planes 报告的差别也只是“略好”[[6]](#ref-6)。
- **MLP 的最终 PSNR 不一定最低。** 2 万步对 NeRF 来说不算多，但它的函数最平滑，在 100 张训练图的简单场景上泛化可能不差。它应该和 NeRF 篇的 `no_hier` 结果接近（设置相同，只是这里多了包围盒）。

### 9.3 结果

| 设置 | 参数量 | 测试 PSNR（8 视角） | 平均深度误差 | 训练时间（2 万步） | 每步耗时 | 每条光线实际查询 |
|---|---:|---:|---:|---:|---:|---:|
| `mlp`（NeRF MLP） | 595,844 | **28.26 dB** | **0.020** | 647 s | 32.3 ms | 141 / 256 |
| `voxel`（稠密体素） | 570,963 | 25.74 dB | 0.216 | **153 s** | **7.6 ms** | 141 / 256 |
| `hash`（哈希网格） | 489,781 | 25.67 dB | 0.033 | 639 s | 31.9 ms | 141 / 256 |
| `hash_occ`（哈希 + 占据网格） | 489,781 | 25.80 dB | 0.035 | 281 s | 14.1 ms | **26 / 256** |
| `triplane`（Triplane 求和） | 598,867 | 27.21 dB | 0.024 | 170 s | 8.5 ms | 141 / 256 |
| `triplane_prod`（Triplane 相乘） | 598,867 | 26.40 dB | 0.230 | 176 s | 8.8 ms | 141 / 256 |

![六种场表示的测试 PSNR 随训练时间与步数曲线](/deep-learning/assets/triplane/curves.png)

*图 9.1：左图为测试 PSNR 随训练时间（对数横轴，不含评测）的变化，右图为随训练步数的变化。*

![六种场表示的渲染颜色与深度对比](/deep-learning/assets/triplane/renders.png)

*图 9.2：同一测试视角下，真实图像（Ground truth）与六种表示的颜色渲染（RGB）及深度图（Depth）。*

实测结果有四点很直观的对照：

1. **Triplane（求和）在本场景下性价比最高**：训练只要 **170 s**（比 MLP 快 3.8×），测试 PSNR 达到 27.21 dB、深度误差 0.024，仅次于 8 层 MLP（28.26 dB），且早期收敛速度明显领先 MLP。
2. **纯 PyTorch 哈希网格没有体现出 CUDA 版的速度优势，但占据网格加速立竿见影**：`hash`（639 s）几乎和 `mlp`（647 s）一样慢，印证了第 9.2 节的判断——16 层纯 PyTorch 索引 gather 是访存与调度瓶颈，Instant-NGP 的数量级加速高度依赖 `tiny-cuda-nn` 融合 kernel；加上 $$64^3$$ 占据网格后（`hash_occ`），每条光线实际查询样本从 141 骤降到 **26**，训练时间直接砍半到 **281 s**，画质还略微上升（25.80 dB）。
3. **同参数预算下 MLP 最终 PSNR 最高**：在仅 ~60 万参数的小预算与简单场景下，MLP 的全局平滑归纳偏置泛化最好（28.26 dB，和 NeRF 篇的 `no_hier` 28.18 dB 基本一致）。
4. **`voxel` 和 `triplane_prod` 出现深度“漏纹理”现象**：两者的深度误差跳到了 0.216 和 0.230，从图 9.2 的深度行可以清楚看到棋盘格黑白纹理渗进了地面深度、背景也带噪点——说明在低分辨率体素或乘性耦合下，网络更容易用密度起伏去拟合高频外观纹理（颜色与几何混淆）。

### 9.4 二维实验：哈希编码和位置编码

`fit2d.py` 做一个更简单、更容易看清的任务：用一个网络拟合一张图像，输入是像素坐标 $$(u, v) \in [-1, 1]^2$$，输出 RGB。图像是同一个场景在 256×256 下的一张渲染图。和 NeRF 篇[第 9.5 节](/deep-learning/nerf/#95-位置编码的二维实验)一样，**只用隔行隔列的像素（128×128）训练，在其余像素上测试**，测试像素上的误差衡量的是在训练点之间插值得好不好。全 batch 训练 2000 步，每 50 步记录训练像素和留出像素的 PSNR 以及训练时间。

| 设置 | 编码 | 网络 | 参数量 | 学习率 | 训练 PSNR | 留出 PSNR | 耗时（2000 步） |
|---|---|---|---:|---:|---:|---:|---:|
| `pe6` | 位置编码 $$L_{\text{pe}} = 6$$ | MLP 3 层 × 128 | 36,867 | $$10^{-3}$$ | 36.3 dB | **22.4 dB** | 3.3 s |
| `pe10` | 位置编码 $$L_{\text{pe}} = 10$$ | MLP 3 层 × 128 | 38,915 | $$10^{-3}$$ | 37.0 dB | 8.5 dB | 3.1 s |
| `hash` | 哈希 $$L = 16, T = 2^{14}, N_{\max} = 128$$ | MLP 2 层 × 64 | 113,659 | $$10^{-2}$$ | 58.9 dB | **22.4 dB** | 17.8 s |
| `hash_T10` | 同上，$$T = 2^{10}$$ | MLP 2 层 × 64 | 28,403 | $$10^{-2}$$ | 58.4 dB | **22.4 dB** | 16.9 s |
| `hash_fine` | 同 `hash`，$$N_{\max} = 512$$ | MLP 2 层 × 64 | 248,151 | $$10^{-2}$$ | **61.4 dB** | 20.3 dB | 16.6 s |

二维时每层有 $$(N_l + 1)^2$$ 个格点：`hash` 的 16 层里只有最细一层（$$129^2 = 16{,}641$$）略超过 $$T$$，几乎没有碰撞；`hash_T10` 从第 9 层（$$N = 35$$）开始哈希，细层碰撞严重；`hash_fine` 最细一层的格点间距是训练像素间距的 1/4。

![二维图像拟合中位置编码与多分辨率哈希编码的对比](/deep-learning/assets/triplane/fit2d.png)

*图 9.3：左侧为目标图像中心区域（Target）与五种编码拟合结果的局部放大，右侧为五种设置在 2000 步内留出像素 PSNR（Held-out PSNR）的变化曲线。*

实测曲线清晰验证了三个机制：

1. **哈希编码收敛快一个数量级**：`hash` 和 `hash_T10` 在前 ~100 步留出 PSNR 就冲到 22.4+ dB，而 `pe6` 需要约 500 步才慢慢追平；训练像素上哈希更是轻松冲到 58–61 dB。
2. **中度碰撞被小 MLP 很好地消化**：`hash_T10` 的表大小只有 `hash` 的 1/16（总参数仅 28,403，甚至比 `pe6` 还少），留出 PSNR 却仍保持在 22.4 dB，仅在局部放大图里略微多了一点细颗粒感。
3. **过细分辨率导致未训练格点噪声**：`hash_fine`（$$N_{\max}=512$$）训练 PSNR 最高（61.4 dB），但留出 PSNR 掉到 20.3 dB、红球和蓝块表面满布颗粒噪点；同样，`pe10` 频率过高直接崩到 8.5 dB。这正是 NeRF 篇[第 5.3 节](/deep-learning/nerf/#53-l-怎样选)采样定理结论在网格上的镜像：最细网格尺度必须匹配数据采样率。

### 9.5 局限

- **参数预算很小。** 约 60 万参数是按 NeRF 的 MLP 定的，网格表示的优势通常在更大的参数量下才充分体现（Instant-NGP 图 2 里 $$T = 2^{19}$$ 的 1260 万参数几乎不增加训练时间）。改 `CONFIGS` 里的分辨率和 $$T$$ 就可以扩大预算。
- **场景对 Triplane 有利**（物体大多是轴对齐的），而且很简单；结论可能不适用于复杂的真实场景。
- **实现不是各方法的最优实现。** 纯 PyTorch、相同的采样器、没有 Plenoxels 的剪枝和粗到细、没有 DVGO 的两阶段、没有 TensoRF 的 L1 正则；超参数（学习率、初始化、TV）都没有逐个调过。比较的是“同一套流水线下换掉场的表示”，不是各篇论文的结果。
- **单个种子**，差距小于约 0.3 dB 的比较不应下结论；时间的比较还依赖 GPU 型号。

## 10. 后续发展

### 10.1 抗锯齿的网格：Zip-NeRF

网格表示有一个 NeRF 篇里 mip-NeRF 解决过的问题：每个像素只发一条无限细的射线，网格在每个点上只返回一个值，不知道这个像素在这里实际覆盖了多大的区域。远处的像素覆盖很大的区域，却只采样到网格上的一个点，结果是锯齿和闪烁。mip-NeRF 的积分位置编码依赖位置编码的解析形式，不能直接用到哈希网格上。Zip-NeRF [[13]](#ref-13) 把 mip-NeRF 360 和 Instant-NGP 结合起来：在每段圆锥台内取多个点做“多重采样”，并按圆锥台的大小降低细层特征的权重，相当于对网格特征做低通滤波。错误率比两者都低 8% 到 77%，训练比 mip-NeRF 360 快 24 倍 [[13]](#ref-13)。

### 10.2 稀疏体素和八叉树

另一条路线是让数据结构本身适应场景：NSVF [[14]](#ref-14) 把特征存在稀疏的体素里，训练中逐步剪枝和细分，只在有东西的格子里采样；PlenOctrees [[15]](#ref-15) 把训练好的 NeRF 转成一棵八叉树，每个叶子存密度和球谐系数，渲染时不再查询网络，达到实时；Plenoxels 就是在它的基础上去掉了预训练的 NeRF。这类方法的共同难点是数据结构要在训练中动态变化（剪枝、细分），实现复杂，也不容易并行；Instant-NGP 的哈希表用“固定大小、让梯度决定谁占用”绕开了这个问题。

### 10.3 和 3D Gaussian Splatting 的关系

到 2023 年，网格表示已经把训练缩短到分钟级，但渲染仍然要沿射线逐点采样、查询，大部分采样点落在空气里，高分辨率下很难实时。3D Gaussian Splatting [[16]](#ref-16)（见 [3D Gaussian Splatting 篇](/deep-learning/3dgs/)）走到了“显式”这一端的尽头：不再有一个连续的场可以在任意点查询，场景就是一堆带颜色和不透明度的三维高斯，只放在有东西的地方，渲染时投影到图像上排序合成。它继承了本文这一族的两个经验：显式、局部的参数训练快；颜色随方向的变化用球谐函数（和 Plenoxels 一样）。两条路线也在合流，比如前馈网络先输出 Triplane，再从中解码出三维高斯的属性。

### 10.4 三维生成的入口

Triplane 让“生成一个三维物体”变成“生成三张图片”，所以二维生成模型的进展可以直接搬过来：EG3D 用 GAN（[第 6.3 节](#63-为什么适合生成模型eg3d)），之后有在 Triplane 上做扩散的工作，LRM 和 Instant3D 用 Transformer 从图像回归（[第 6.6 节](#66-前馈重建和生成里的-triplane)），再往后的大规模三维生成模型又转向了更紧凑的 latent（隐变量）表示和三维高斯。这些属于三维生成的话题，见[三维生成全景篇](/deep-learning/3dgen-overview/)和三维生成系列的后续各篇。

## 11. 总结

| 方法 | 存什么 | 怎样查询一个点 | 关键想法 | 主要代价 |
|---|---|---|---|---|
| NeRF | MLP 权重 | 过一遍 8 层 MLP | 连续、紧凑 | 每次查询贵；全局更新，收敛慢 |
| 稠密体素 | $$N^3$$ 个格点上的值或特征 | 三线性插值 8 个格点 | 查询便宜、更新局部 | $$O(N^3)$$ 存储 |
| Plenoxels | 稀疏格点上的密度和 2 阶球谐 | 插值后求球谐，无网络 | 效果来自可微体渲染，不是网络；TV 正则、剪枝、粗到细 | 稀疏结构要动态维护；内存仍大 |
| DVGO | 密度体素 + 特征体素 | 插值后再激活，颜色用浅层 MLP | post-activation 让一个格子里就能有锐利表面 | 分辨率受限 |
| Instant-NGP | $$L$$ 层哈希表，每层 $$\le T$$ 个 $$F$$ 维表项 | 每层 8 次查表插值，拼接后过小 MLP | 多分辨率 + 不处理碰撞，让梯度决定表项给谁 | 颗粒状伪影；依赖 CUDA 实现才快；没有空间结构，难以生成 |
| TensoRF | CP：向量因子；VM：向量和矩阵因子 | 在每个因子上插值后相乘、求和 | 场景是低秩的 | 对斜向结构需要更多分量 |
| Triplane | 三个 $$N^2$$ 的 $$C$$ 通道平面 | 投影到三个平面，双线性插值，求和后过小 MLP | 三维表示变成三张图片，2D 网络可以直接生成 | 投影歧义（鬼影、镜像脸）；对斜向细节不友好 |
| K-Planes | $$\binom{d}{2}$$ 个平面（4D 时 6 个） | 投影、插值、逐元素相乘 | 相乘能表示局部结构；时空分离、可解释 | 平面数随维度平方增长 |

## 12. 自检

1. NeRF 把场景存在 MLP 里，稠密体素把场景存在格点上。各自的优点和代价是什么？“特征网格 + 小解码器”取了两者的什么？
2. 写出三线性插值的公式。为什么它在格点上等于格点值？为什么对一个点求梯度时只有 8 个格点有梯度？
3. Plenoxels 每个格点存哪些数？为什么必须是稀疏的？TV 正则起什么作用？
4. DVGO 的 post-activation 和先激活再插值有什么区别？为什么前者能在一个格子里表示锐利的表面？
5. 写出 Instant-NGP 第 $$l$$ 层的分辨率和增长因子 $$b$$。什么时候一层不需要哈希？
6. 写出空间哈希函数。为什么 $$\pi_1 = 1$$？为什么用 int64 精确计算和 CUDA 里 uint32 溢出的结果相同？
7. 哈希表不处理碰撞，为什么结果仍然好？碰撞的代价是什么？
8. 比较哈希编码和位置编码：它们解决的是同一个问题吗？哪里不同？$$N_{\max}$$ 和 $$L_{\text{pe}}$$ 有什么类似之处？
9. 写出 TensoRF 的 CP 和 VM 分解，以及它们的存储量。为什么说 Triplane 是 VM 分解的特例？
10. Triplane 怎样查询一个点？为什么它特别适合生成模型？EG3D 怎样用 StyleGAN2 生成三平面？
11. 用一个具体的例子说明 Triplane 的投影歧义。PanoHead 遇到了什么问题，怎样解决？
12. 融合三个平面的特征时，求和和相乘有什么区别？为什么 K-Planes 的时空平面初始化为 1？

<details markdown="1">
<summary>参考答案</summary>

1. MLP：参数少（约 60 万）、连续，但每次查询都要算整个网络，所有点共享全部权重，每步训练都全局地更新所有参数，收敛慢。稠密体素：查询只要读 8 个格点插值，梯度局部，收敛快，但存储 $$O(N^3)$$。混合表示用网格存局部的、高分辨率的特征（取体素的查询快、更新局部），用很小的 MLP 提供非线性和解码（取 MLP 的表达能力），网格还可以用哈希、分解、投影压缩。
2. $$\mathbf f(\mathbf x) = \sum_{\mathbf c \in \{0,1\}^3} \prod_a w_a^{c_a}(1 - w_a)^{1 - c_a}\,\mathbf V_{\mathbf u_0 + \mathbf c}$$。在格点上 $$w_a$$ 都是 0 或 1，只有一个顶点的权重是 1，其余是 0。$$\mathbf f$$ 对 $$\mathbf V$$ 是线性的，只有所在格子的 8 个顶点出现在求和里，梯度就是它们的权重。
3. 1 个密度和每个颜色通道 9 个 2 阶球谐系数，共 28 个数。$$512^3 \times 28$$ 约 37.6 亿个数，稠密存储要 15 GB；大部分格子是空的，所以只存物体附近的格子，靠剪枝和粗到细维护。格点之间没有共享参数，TV 正则鼓励相邻格点取相近的值，抑制训练视角之间的噪声和漂浮物，同时（因为有根号，像 L1）允许边界处的突变。
4. post-activation 先插值原始值再过 softplus 和 $$\alpha$$；先激活再插值则是对已经激活的密度（或不透明度）插值。插值出的原始值在格子内近似线性变化，经过陡峭的非线性后，一个格子内就能从几乎透明跳到几乎不透明，形成锐利的边界；先激活再插值得到的只能是格子内的平滑过渡，需要更多的格子才能表示同样锐利的表面。
5. $$N_l = \lfloor N_{\min} b^l \rfloor$$，$$b = \exp\big((\ln N_{\max} - \ln N_{\min})/(L - 1)\big)$$。当这一层的格点数 $$(N_l + 1)^3 \le T$$ 时，一个格点对应一个表项，直接索引，不哈希。
6. $$h = (i_1\pi_1 \oplus i_2\pi_2 \oplus i_3\pi_3) \bmod T$$，$$\pi_1 = 1$$，$$\pi_2 = 2\,654\,435\,761$$，$$\pi_3 = 805\,459\,861$$。要让三个方向伪独立，只需置换其中两个；$$\pi_1 = 1$$ 让 $$x$$ 方向相邻的格点落在相邻的表项上，缓存友好。$$T$$ 是 2 的幂，$$\bmod T$$ 只保留低位；乘法和异或的低位只依赖操作数的低位，uint32 溢出只丢掉高位，所以低 $$\log_2 T$$ 位相同。
7. 碰撞的表项上梯度相加，而表面上的点权重大、梯度大，空气里或被挡住的点几乎没有梯度，表项被优化成重要的点需要的值；粗层没有碰撞，细层的碰撞在各层之间是伪随机、独立的，小 MLP 可以利用所有层的拼接把它们区分开；样本集中的地方自动占用更多容量。代价是 MLP 不能完全补偿时出现的颗粒状噪声，以及必须保留一个 MLP（换成线性层会出现背景噪声）。
8. 是同一个问题：把低维坐标变成多尺度的高维特征，让网络能表示高频细节。位置编码的特征是固定的全局正弦函数，记忆在大 MLP 里，每一步都全局更新；哈希编码的特征是可训练的、局部的表项，一个点只用每层 8 个表项，MLP 很小。两者的最高尺度都要和数据中实际存在的最细细节匹配：$$L_{\text{pe}}$$ 太大或 $$N_{\max}$$ 太大，训练点之间就会出现得不到约束的高频成分。
9. CP：$$\mathcal G = \sum_r \mathbf v_r^X \circ \mathbf v_r^Y \circ \mathbf v_r^Z$$，存储 $$3NR$$；VM：$$\mathcal G = \sum_r \mathbf v_r^X \circ \mathbf M_r^{YZ} + \mathbf v_r^Y \circ \mathbf M_r^{XZ} + \mathbf v_r^Z \circ \mathbf M_r^{XY}$$，存储 $$3R(N^2 + N)$$。把 VM 的向量因子全部换成 1，就得到 $$\sum_r M_r^{XY}(x, y) + M_r^{XZ}(x, z) + M_r^{YZ}(y, z)$$，即求和融合的 Triplane（每个通道对应一组矩阵）。
10. 把点正交投影到三个平面（丢掉一个坐标），在每个平面上双线性插值出 $$C$$ 维特征，融合（求和）后由小 MLP 解码。三个平面就是三张多通道图片，固定大小、规则排列，二维卷积网络和 Transformer 可以直接输出，存储 $$O(N^2)$$。EG3D 把 StyleGAN2 生成器的输出改成 $$256 \times 256 \times 96$$ 的特征图，按通道切成三个 32 通道的平面。
11. 三个点 $$(a, b, c')$$、$$(a, b', c)$$、$$(a', b, c)$$ 在三个平面上分别点亮了 $$(a, b)$$、$$(a, c)$$、$$(b, c)$$，于是不存在的点 $$(a, b, c)$$ 的三个投影都被点亮，和真实的点无法区分（本文的检查里，相乘时有 4 个点为 1）。PanoHead 做 360° 头部生成时发现后脑上会出现镜像的脸：前脸和后脑投影到正面平面的同一位置，共享特征。它把每个平面沿第三个轴扩展成几层（tri-grid），用三线性插值让前后的点拿到不同的特征。
12. 求和时一个平面点亮的位置会沿垂直于平面的方向延伸成一整条线，三条线在交点处最大，局部的选择要交给非线性解码器；相乘时任一平面为 0 就能“否决”，只在三个投影都非零的地方非零，能直接表示局部结构，因此线性解码器也能工作。时空平面初始化为 1 是乘法的单位元：静止的区域时空特征保持 1，最终特征只由空间平面决定，动态部分在时空平面上清晰可见；如果初始化在 0 附近，乘积和梯度都接近 0。

</details>

## 13. 要点回顾

- NeRF 和稠密体素是两个极端：前者紧凑但每次查询都要过大网络、全局更新；后者查询便宜、更新局部，但存储 $$O(N^3)$$。混合表示把可学习特征存在网格结构里，再用很小的 MLP 解码；渲染和训练仍然是 NeRF 的体渲染和照片监督。
- 三线性插值是这一族的公共基础：格点上精确、处处连续、对仿射函数精确、一个点只给 8 个格点梯度。`grid_sample` 的坐标顺序是 $$(x, y, z) \to$$ (W, H, D)，`align_corners` 决定格点的位置，写入和读取要一致。
- Plenoxels 证明了可微体渲染本身就够：稀疏体素、2 阶球谐、TV 正则、剪枝和粗到细，不用神经网络，约 11 分钟。DVGO 用插值之后再激活，在约 $$160^3$$ 下得到锐利的表面。
- Instant-NGP：$$L = 16$$ 层几何增长的分辨率，每层一张最多 $$T$$ 项、每项 $$F = 2$$ 维的表；粗层一一映射，细层用 $$h = (i_1 \oplus 2654435761\,i_2 \oplus 805459861\,i_3) \bmod T$$ 哈希，不处理碰撞，靠梯度大小和多层组合消解。它和位置编码做的是同一件事，但特征是可训练、局部的。速度还依赖占据网格、提前终止和全融合的 CUDA 实现。
- TensoRF 假设场景低秩：CP 存储 $$O(N)$$，VM 存储 $$O(N^2)$$；插值可以拆到因子上做。向量因子全为 1 的 VM 就是 Triplane。
- Triplane 把三维场景存成三张特征图片：投影、双线性插值、融合、小 MLP 解码。它最大的优点是 2D 生成器和 Transformer 可以直接输出它（EG3D、LRM、Instant3D、各种头部模型）。
- Triplane 的局限来自投影：同一条投影线上的点共享一个平面的特征，会出现鬼影和 360° 头部的镜像脸（PanoHead 用 tri-grid 解决）；低秩结构偏爱轴对齐的形状，斜向细节需要更多通道或更高分辨率；平面像素在空间中均匀分配，不适合大而空的场景。
- K-Planes 用 $$\binom{d}{2}$$ 个平面推广到动态场景，逐元素相乘融合，时空平面初始化为 1，静态和动态部分自然分开。
- **易错点**：`grid_sample` 的坐标顺序和 `align_corners` 约定；坐标没有归一化到 $$[-1, 1]$$ 时盒子外读到无意义的特征；相乘融合不能从接近 0 的值初始化；网格的学习率要比 MLP 大得多（$$10^{-2}$$ 对 $$5 \times 10^{-4}$$），Adam 的 $$\epsilon$$ 要很小；哈希的乘数是 $$\pi_1 = 1$$ 加两个大质数，不是三个质数；$$N_{\max}$$ 不是越大越好；纯 PyTorch 的哈希编码复现不了论文的“几秒”。
