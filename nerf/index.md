---
date: 2026-12-01 00:51:00 -0800
updated: 2026-12-07 16:30:00 -0800
tags: [NeRF, 3D]
keywords: >-
  NeRF, neural radiance field, novel view synthesis, volume rendering, volume density, transmittance, Beer-Lambert, emission-absorption model, alpha compositing, over operator, quadrature, piecewise constant, expected depth, accumulated opacity, white background, positional encoding, Fourier features, spectral bias, neural tangent kernel, coordinate-based MLP, skip connection, view-dependent color, stratified sampling, hierarchical sampling, coarse-to-fine, importance sampling, inverse transform sampling, inverse CDF, near and far bounds, NDC, mip-NeRF, mip-NeRF 360, Instant-NGP, multiresolution hash encoding, Plenoxels, 3D Gaussian Splatting, nerf-pytorch, nerfstudio, PyTorch.
summary: >-
  NeRF 用一个 MLP 表示整个三维场景：输入空间中一点的位置和观察方向，输出这一点的密度和颜色；从相机穿过每个像素发出一条射线，沿射线采样、查询网络，再用体渲染把这些点的颜色合成为像素颜色，和照片比较来训练。本文从透射率满足的微分方程出发完整推导体渲染和它的离散形式（也是后面 3D Gaussian Splatting 的 alpha 合成），讲清位置编码为什么能让 MLP 学到高频细节、分层采样和粗到细的逆 CDF 采样，并从零实现一个小 NeRF，设计了在合成场景上的四组对照实验。
layout: note
title: "NeRF：神经辐射场与体渲染"
description: "NeRF from scratch: radiance fields F(x, d) -> (density, color), a full derivation of volume rendering (transmittance ODE, piecewise-constant quadrature, alpha compositing, depth and opacity, gradients), positional encoding and spectral bias, stratified and hierarchical inverse-CDF sampling, training details, a PyTorch implementation with numerical checks, an ablation design on a synthetic scene, and what came next (mip-NeRF, Instant-NGP, Plenoxels, 3D Gaussian Splatting)."
---

<style>
.nf-fig{margin:1.4em 0}
.nf-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.nf-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.nf-fig svg .sm{font-size:11px;fill:#667085}
.nf-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.nf-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.nf-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# NeRF：神经辐射场与体渲染

给一个物体拍几十张照片，记下每张照片拍摄时相机的位置和朝向，能不能渲染出**从没拍过的角度**看到的样子？这就是**新视角合成**（novel view synthesis）。2020 年的 NeRF（Neural Radiance Fields）[[1]](#ref-1) 给出了一个出奇简单的答案：用一个普通的 MLP 表示整个场景。网络的输入是空间中一个点的坐标和观察方向，输出是这个点的“密度”和颜色；渲染一个像素时，从相机穿过这个像素发出一条射线，沿射线取一串点查询网络，再按**体渲染**的公式把这些点的颜色合成为一个颜色。整个过程可微，所以只要让渲染出的像素和照片上的像素一致，就能用梯度下降把场景“学”进网络的权重里。

NeRF 之后三维视觉的很多工作，包括本系列后面要讲的 [3D Gaussian Splatting](/deep-learning/3dgs/) 和[各种网格、平面表示](/deep-learning/triplane/)，都沿用了它的渲染公式和训练方式，只是换掉了“场景用什么表示”这一环。所以本文把体渲染讲得最完整：从透射率满足的微分方程出发，推导连续形式和离散形式，说明它和图形学里 alpha 合成的关系。然后讲 NeRF 的另外两个关键设计：让 MLP 能学到高频细节的**位置编码**，和把采样点集中到物体表面附近的**粗到细采样**。最后从零实现一个小 NeRF，并在一个合成场景上设计四组对照实验。

## 参考资料

本文主要参考 NeRF 原论文 [[1]](#ref-1)，体渲染的推导参考 Max 的综述 [[2]](#ref-2)，位置编码的解释参考 Tancik 等人 [[4]](#ref-4)；实现上对照了 nerf-pytorch [[9]](#ref-9)。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. ECCV 2020. [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)。第 3–5 节（场景表示、体渲染、位置编码和粗到细采样）、附录 A（网络结构）和表 2（消融实验）。
- <a id="ref-2"></a>**[2] 体渲染**：Nelson Max. *Optical Models for Direct Volume Rendering*. IEEE Transactions on Visualization and Computer Graphics, 1995。吸收-发射模型和它的数值积分，NeRF 的离散公式就来自这里。
- <a id="ref-3"></a>**[3] 频谱偏置**：Nasim Rahaman et al. *On the Spectral Bias of Neural Networks*. ICML 2019. [arXiv:1806.08734](https://arxiv.org/abs/1806.08734)。说明神经网络先学低频、难学高频。
- <a id="ref-4"></a>**[4] 位置编码的解释**：Matthew Tancik, Pratul P. Srinivasan, Ben Mildenhall et al. *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*. NeurIPS 2020. [arXiv:2006.10739](https://arxiv.org/abs/2006.10739)。用神经正切核（NTK）分析为什么输入经过正弦映射后 MLP 能拟合高频函数。
- <a id="ref-5"></a>**[5] 抗锯齿**：Jonathan T. Barron et al. *Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields*. ICCV 2021. [arXiv:2103.13415](https://arxiv.org/abs/2103.13415)。
- <a id="ref-6"></a>**[6] 无界场景**：Jonathan T. Barron et al. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*. CVPR 2022. [arXiv:2111.12077](https://arxiv.org/abs/2111.12077)。
- <a id="ref-7"></a>**[7] 哈希网格**：Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. ACM Transactions on Graphics (SIGGRAPH) 2022. [arXiv:2201.05989](https://arxiv.org/abs/2201.05989)。
- <a id="ref-8"></a>**[8] 不用神经网络的辐射场**：Sara Fridovich-Keil, Alex Yu（共同一作）, Matthew Tancik, Qinhong Chen, Benjamin Recht, Angjoo Kanazawa. *Plenoxels: Radiance Fields without Neural Networks*. CVPR 2022. [arXiv:2112.05131](https://arxiv.org/abs/2112.05131)。
- <a id="ref-9"></a>**[9] PyTorch 复现**：Lin Yen-Chen. *NeRF-pytorch*. 2020. [github.com/yenchenlin/nerf-pytorch](https://github.com/yenchenlin/nerf-pytorch)。和官方 TensorFlow 代码结果一致的 PyTorch 版本，本文的采样和渲染代码按它核对过。
- <a id="ref-10"></a>**[10] 模块化框架**：Matthew Tancik, Ethan Weber, Evonne Ng et al. *Nerfstudio: A Modular Framework for Neural Radiance Field Development*. SIGGRAPH 2023 Conference Proceedings. [arXiv:2302.04264](https://arxiv.org/abs/2302.04264)。把 NeRF 的各个环节（射线、采样、场、渲染）拆成可替换的模块，适合在真实数据上做实验。
- <a id="ref-11"></a>**[11] 3D Gaussian Splatting**：Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis. *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2308.04079](https://arxiv.org/abs/2308.04079)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 新视角合成要解决什么；为什么用一个 MLP 表示场景；渲染一个像素的流程 |
| [2](#2-符号约定) | 符号约定 | 公式符号和代码变量对照；和全站记号的冲突 |
| [3](#3-场景表示辐射场) | 场景表示 | $$F_\Theta(x, d) = (\sigma, c)$$；密度只看位置，颜色还看方向；8 层 256 宽的 MLP |
| [4](#4-体渲染) | 体渲染 | 透射率的微分方程；分段常数离散化得到 $$\alpha_i$$ 和 $$w_i$$；和 alpha 合成等价；深度、不透明度、梯度 |
| [5](#5-位置编码) | 位置编码 | MLP 偏向低频；正弦映射把高频变成网络容易表示的形式；$$L = 10$$ 和 $$L = 4$$ |
| [6](#6-采样) | 采样 | 分层随机采样；粗网络的权重当分布，逆 CDF 采样把点集中到表面 |
| [7](#7-训练) | 训练 | 随机射线 batch、损失、near / far、背景、NDC 等实际问题 |
| [8](#8-实现) | 实现 | 逐模块代码和代码检查 |
| [9](#9-实验) | 实验 | 合成场景上的四组对照、射线权重分布和二维位置编码实验 |
| [10](#10-后续发展) | 后续发展 | mip-NeRF、Instant-NGP、Plenoxels，以及 NeRF 的弱点和 3D Gaussian Splatting |
| [11–13](#11-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **相机、射线与三维表示**：内参、外参（相机到世界的变换 $$T_{\text{c2w}}$$）、OpenCV 相机约定，以及怎样从像素 $$(u, v)$$ 生成一条世界坐标系下的射线 $$o + t\,d$$，见[三维基础篇第 6.4 节](/deep-learning/3d-basics/#64-从像素到射线)；隐式场与体素、点云、网格等表示的横向对比见[三维基础篇第 7 节](/deep-learning/3d-basics/#7-三维场景的几种表示)。本文直接使用那里的 `pixel_rays`，不再重讲。
- **MLP 和训练循环**：见[神经网络基础第 3 节](/deep-learning/nn-basics/#3-mlp-与激活函数)和[第 14 节](/deep-learning/nn-basics/#14-一个完整的训练循环)。NeRF 的网络就是一个带跳连的 MLP，训练就是普通的 Adam 加 MSE 损失。
- **正弦位置编码**：Transformer 用不同频率的 sin、cos 给每个 token 的位置编码，见 [Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)。NeRF 用同样的函数编码连续坐标，但目的不同（[第 5 节](#5-位置编码)）。
- **概率密度、期望与一阶 ODE**：见[数学基础第 3.1 节](/deep-learning/math-foundation/#31-概率质量概率密度和累积分布)、[第 4.1 节](/deep-learning/math-foundation/#41-期望)和[第 11.1 节](/deep-learning/math-foundation/#111-ode)。体渲染要解透射率的一阶线性微分方程并求颜色期望（[第 4 节](#4-体渲染)），粗到细采样要从一个分段常数的密度里做逆 CDF 抽样（[第 6.2 节](#62-粗到细逆-cdf-采样)）。

## 1. 背景

### 1.1 新视角合成要解决什么

输入是同一个静态场景的一组照片 $$\{I_k\}$$，每张照片的相机内参 $$K$$ 和外参 $$T_{\text{c2w}}^{(k)}$$ 都已知（合成数据直接给出，真实照片用 COLMAP 估计）。目标是对任意新的相机位姿渲染出一张图像，看起来就像在那里真的拍了一张。

难点在于照片只是三维场景的二维投影。要得到新视角，必须以某种形式知道“空间中哪里有东西、是什么颜色”，还要处理遮挡（从新角度看，原来被挡住的部分露出来，原来能看到的部分被挡住）和随视角变化的外观（金属和光滑表面的高光会随观察方向移动）。NeRF 之前的方法大多把场景存成离散的体素网格或多层图像，分辨率受内存限制。

### 1.2 为什么用一个 MLP

NeRF 的想法是把场景看成一个**连续的函数**：

- 输入：空间中一点的位置 $$x \in \mathbb R^3$$ 和观察它的方向 $$d$$（单位向量）；
- 输出：这一点的**体密度** $$\sigma \ge 0$$（这里有多少“东西”，可以理解为单位长度上光线被挡住的概率）和**颜色** $$c \in [0, 1]^3$$（从方向 $$d$$ 看过去，这一点发出的颜色）。

这个函数称为**辐射场**（radiance field），NeRF 用一个 MLP 来表示它，所以叫**神经辐射场**。MLP 是连续函数，可以在任意位置查询，没有固定的分辨率；整个场景只占几 MB 的权重（原论文两个网络共约 119 万个参数，约 5 MB [[1]](#ref-1)）。

有了这个函数，渲染一个像素就是一个确定的计算：从相机穿过这个像素发出射线，在射线上取 $$N$$ 个点，每个点查询一次网络得到 $$(\sigma_i, c_i)$$，再用体渲染把它们合成一个颜色（下图）。这个计算对网络输出可微，所以训练只需要“渲染出的像素”和“照片上的像素”之间的 MSE 损失。网络从来没有直接看到过三维的监督信号，场景的形状是为了让所有照片同时被解释清楚而“被迫”学出来的。

<figure class="nf-fig">
<svg viewBox="0 0 780 300" role="img" aria-label="NeRF 的渲染流程：射线采样、查询 MLP、体渲染合成像素颜色、和照片比较">
  <defs><marker id="nfa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="nfr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b42318"/></marker></defs>
  <path d="M30 130 L62 112 L62 148 Z" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="24" y="172" class="sm">相机 o</text>
  <rect x="90" y="70" width="14" height="120" fill="#f2f4f7" stroke="#98a2b3"/>
  <rect x="90" y="118" width="14" height="14" fill="#b42318" opacity="0.75"/>
  <text x="70" y="62" class="sm">图像平面</text>
  <ellipse cx="370" cy="132" rx="58" ry="48" fill="#fde7e7" stroke="#d1495b"/>
  <text x="370" y="200" class="sm" text-anchor="middle">物体（密度大）</text>
  <path d="M62 130 L510 132" stroke="#b42318" stroke-width="1.5" marker-end="url(#nfr)"/>
  <text x="470" y="152" class="sm" fill="#b42318">射线 o + t d</text>
  <g fill="#ffffff" stroke="#344054">
    <circle cx="150" cy="130.2" r="4.5"/><circle cx="200" cy="130.4" r="4.5"/><circle cx="250" cy="130.6" r="4.5"/>
    <circle cx="300" cy="130.8" r="4.5"/><circle cx="325" cy="131" r="4.5"/><circle cx="340" cy="131" r="4.5"/>
    <circle cx="355" cy="131" r="4.5"/><circle cx="400" cy="131.2" r="4.5"/><circle cx="450" cy="131.4" r="4.5"/>
  </g>
  <text x="150" y="112" class="sm" text-anchor="middle">x₁</text><text x="450" y="112" class="sm" text-anchor="middle">x_N</text>
  <g fill="#2f5d8a">
    <rect x="146" y="248" width="8" height="1"/><rect x="196" y="248" width="8" height="1"/><rect x="246" y="248" width="8" height="1"/>
    <rect x="296" y="244" width="8" height="5"/><rect x="321" y="214" width="8" height="35"/><rect x="336" y="222" width="8" height="27"/>
    <rect x="351" y="240" width="8" height="9"/><rect x="396" y="247" width="8" height="2"/><rect x="446" y="248" width="8" height="1"/>
  </g>
  <line x1="130" y1="249" x2="470" y2="249" stroke="#98a2b3"/>
  <text x="130" y="270" class="sm">每个点的权重 wᵢ：集中在射线第一次碰到物体的地方，后面的点被挡住</text>
  <rect x="560" y="40" width="190" height="52" rx="6" fill="#f2f4f7" stroke="#344054"/>
  <text x="655" y="62" text-anchor="middle">MLP  F_Θ(γ(xᵢ), γ(d))</text>
  <text x="655" y="80" text-anchor="middle" class="sm">→ 密度 σᵢ、颜色 cᵢ</text>
  <path d="M455 126 Q520 70 556 66" stroke="#475467" fill="none" stroke-dasharray="4 3" marker-end="url(#nfa)"/>
  <text x="492" y="106" class="sm">每个点查一次</text>
  <rect x="560" y="122" width="190" height="52" rx="6" fill="#fffbeb" stroke="#f79009"/>
  <text x="655" y="144" text-anchor="middle">体渲染</text>
  <text x="655" y="162" text-anchor="middle" class="sm">Ĉ = Σ wᵢ cᵢ，wᵢ = Tᵢ αᵢ</text>
  <path d="M655 92 L655 118" stroke="#475467" marker-end="url(#nfa)"/>
  <rect x="560" y="204" width="190" height="52" rx="6" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="655" y="226" text-anchor="middle">和照片上的像素比较</text>
  <text x="655" y="244" text-anchor="middle" class="sm">损失 ‖Ĉ − C‖²，反向传播到 Θ</text>
  <path d="M655 174 L655 200" stroke="#475467" marker-end="url(#nfa)"/>
</svg>
<figcaption>NeRF 渲染一个像素的流程。射线上的每个采样点都查询一次 MLP，得到密度和颜色；体渲染按透射率和不透明度给每个点一个权重，加权平均得到像素颜色。整个过程可微，损失只用到照片上的像素。</figcaption>
</figure>

读完本文应该清楚三件事：射线上的采样点怎样合成一个像素的颜色（[第 4 节](#4-体渲染)的体渲染，也是 3D Gaussian Splatting 的 alpha 合成）；为什么直接把坐标输入 MLP 会得到模糊的结果，位置编码怎样解决（[第 5 节](#5-位置编码)）；采样点怎样集中到物体表面附近（[第 6 节](#6-采样)）。后面先在[第 2 节](#2-符号约定)约定符号、[第 3 节](#3-场景表示辐射场)讲网络结构，接着依次是上面三件事、[训练](#7-训练)、[实现](#8-实现)和[实验](#9-实验)，最后是[后续发展](#10-后续发展)。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$o,\ d$$ | 射线的起点（相机中心）和**单位**方向，世界坐标 | `o`、`d` | `(R, 3)` |
| $$t$$；$$t_n, t_f$$ | 沿射线的距离；近端和远端边界 | `t`；`NEAR`、`FAR` | `(R, N)` |
| $$x = o + t\,d$$ | 射线上的点 | `x` | `(R, N, 3)` |
| $$\sigma$$ | 体密度，$$\ge 0$$，单位是“每单位长度” | `sigma` | `(R, N)` |
| $$c$$ | 颜色，RGB，取值 $$[0, 1]$$ | `rgb` | `(R, N, 3)` |
| $$F_\Theta$$ | 表示场景的 MLP，参数 $$\Theta$$ | `NeRF` | |
| $$T(t)$$、$$T_i$$ | 透射率（连续、离散） | `T` | `(R, N)` |
| $$\delta_i = t_{i+1} - t_i$$ | 第 $$i$$ 段的长度，最后一段到 $$t_f$$ 为止 | `delta` | `(R, N)` |
| $$\alpha_i$$ | 第 $$i$$ 段的不透明度 | `alpha` | `(R, N)` |
| $$w_i = T_i \alpha_i$$ | 第 $$i$$ 个点的权重 | `w` | `(R, N)` |
| $$\hat C,\ C$$ | 渲染出的像素颜色、照片上的像素颜色 | `color`、`C` | `(R, 3)` |
| $$\gamma(\cdot)$$、$$L$$ | 位置编码和它的频率个数 | `posenc`、`L_x`、`L_d` | |
| $$N$$；$$N_c,\ N_f$$ | 一条射线上的采样点数；粗采样数、额外的细采样数 | `n_c`、`n_f` | |
| $$B$$ | 每步训练用的射线数 | `batch` / `B` | |

几点说明：

- **和全站记号的冲突。** 全站记号里 $$T$$ 是序列长度或扩散步数，$$L$$ 是层数，$$N$$ 是参数量。本文沿用 NeRF 论文的写法：$$T$$ 是透射率，$$L$$ 是位置编码的频率个数，$$N$$ 是一条射线上的采样点数。
- **$$t$$ 是距离，不是深度。** [三维基础篇](/deep-learning/3d-basics/#64-从像素到射线)把射线写成 $$o_w + s\,d_w$$，并说明 $$d_w$$ 是否归一化决定了参数的含义。本文的 $$d$$ 是单位向量，所以 $$t$$ 是到相机中心的欧氏距离，本文的“深度图”指的也是这个距离。原论文的代码对 Blender 数据不归一化方向，那里的 $$t$$ 是沿光轴的深度，两者只差每条射线一个常数倍。
- 代码里 `R` 是一次调用处理的射线条数，$$N$$ 是每条射线的点数。

## 3. 场景表示：辐射场

### 3.1 输入和输出

NeRF 把场景表示为一个 5D 函数（3 维位置加 2 维方向；方向用单位向量的 3 个分量输入）：

<span id="eq-1"></span>

$$
F_\Theta:\ (x, d) \mapsto (\sigma, c), \qquad x \in \mathbb R^3,\ \lVert d\rVert = 1,\ \sigma \ge 0,\ c \in [0, 1]^3
\tag{1}
$$

**密度只依赖位置。** 一个点有没有东西，是场景本身的性质，和从哪个方向看无关。如果让 $$\sigma$$ 也依赖 $$d$$，网络就可以给每张训练照片“定制”一份几何：从这个方向看这里是实心的，从那个方向看是空的。训练照片能被完美解释，新视角下的结果却很差。限制 $$\sigma = \sigma(x)$$ 强迫所有视角共用一份几何，这是 NeRF 能做到多视角一致的关键 [[1]](#ref-1)。

**颜色还依赖方向。** 真实物体的外观会随观察方向变化：光滑表面上的高光、金属的反射，从不同角度看位置和亮度都不同（非朗伯表面）。只有完全漫反射的表面，颜色才和方向无关。所以 $$c = c(x, d)$$。

这两条约束直接写进了网络结构：位置先经过一个很深的 MLP 得到密度和一个特征向量，方向只在最后一两层才接进来。

### 3.2 网络结构

原论文的网络 [[1]](#ref-1)（附录 A 图 7）：

1. 位置编码 $$\gamma(x)$$（63 维，见[第 5 节](#5-位置编码)）经过 8 个全连接层，每层 256 个通道、ReLU 激活。
2. **跳连**：第 5 层的输出和 $$\gamma(x)$$ 拼接后送入第 6 层，和 DeepSDF 的结构一样。这让深层仍能直接看到输入坐标，缓解 8 层 MLP 的优化困难。
3. 第 8 层之后分出两个头：一个线性层输出 $$\sigma$$，经过 ReLU 保证非负；另一个线性层输出 256 维特征。
4. 特征和方向编码 $$\gamma(d)$$（27 维）拼接，经过一个 128 通道的 ReLU 层，再用一个线性层加 sigmoid 输出 RGB。

<figure class="nf-fig">
<svg viewBox="0 0 780 200" role="img" aria-label="NeRF 的网络结构：8 层 256 宽的 MLP，第 5 层后拼接输入，最后输出密度，方向在倒数第二层接入">
  <defs><marker id="nfb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="10" y="80" width="54" height="34" rx="4" fill="#e7f5ec" stroke="#3b8c5a"/>
  <text x="37" y="96" text-anchor="middle">γ(x)</text><text x="37" y="109" text-anchor="middle" class="sm">63</text>
  <g fill="#eef4ff" stroke="#2f5d8a">
    <rect x="84" y="80" width="40" height="34" rx="4"/><rect x="138" y="80" width="40" height="34" rx="4"/>
    <rect x="192" y="80" width="40" height="34" rx="4"/><rect x="246" y="80" width="40" height="34" rx="4"/>
    <rect x="300" y="80" width="40" height="34" rx="4"/><rect x="374" y="80" width="40" height="34" rx="4"/>
    <rect x="428" y="80" width="40" height="34" rx="4"/><rect x="482" y="80" width="40" height="34" rx="4"/>
  </g>
  <g class="sm" text-anchor="middle">
    <text x="104" y="101">256</text><text x="158" y="101">256</text><text x="212" y="101">256</text>
    <text x="266" y="101">256</text><text x="320" y="101">256</text><text x="394" y="101">256</text>
    <text x="448" y="101">256</text><text x="502" y="101">256</text>
  </g>
  <g stroke="#475467" marker-end="url(#nfb)">
    <path d="M64 97 L82 97"/><path d="M124 97 L136 97"/><path d="M178 97 L190 97"/><path d="M232 97 L244 97"/>
    <path d="M286 97 L298 97"/><path d="M340 97 L350 97"/><path d="M414 97 L426 97"/><path d="M468 97 L480 97"/>
  </g>
  <circle cx="357" cy="97" r="7" fill="#fff" stroke="#344054"/><text x="357" y="101" text-anchor="middle">+</text>
  <path d="M364 97 L372 97" stroke="#475467" marker-end="url(#nfb)"/>
  <path d="M37 80 L37 40 L357 40 L357 88" stroke="#3b8c5a" fill="none" stroke-dasharray="4 3" marker-end="url(#nfb)"/>
  <text x="200" y="34" class="sm">跳连：γ(x) 和第 5 层的输出拼接</text>
  <text x="300" y="140" class="sm" text-anchor="middle">8 层，每层 256，ReLU</text>
  <rect x="548" y="30" width="44" height="30" rx="4" fill="#fde7e7" stroke="#d1495b"/>
  <text x="570" y="50" text-anchor="middle">σ</text>
  <path d="M522 90 L546 48" stroke="#475467" marker-end="url(#nfb)"/>
  <text x="600" y="50" class="sm">ReLU，只看位置</text>
  <rect x="548" y="80" width="40" height="34" rx="4" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="568" y="101" text-anchor="middle" class="sm">256</text>
  <path d="M522 97 L546 97" stroke="#475467" marker-end="url(#nfb)"/>
  <text x="568" y="128" class="sm" text-anchor="middle">特征</text>
  <circle cx="610" cy="97" r="7" fill="#fff" stroke="#344054"/><text x="610" y="101" text-anchor="middle">+</text>
  <path d="M588 97 L602 97" stroke="#475467" marker-end="url(#nfb)"/>
  <rect x="586" y="150" width="50" height="32" rx="4" fill="#e7f5ec" stroke="#3b8c5a"/>
  <text x="611" y="166" text-anchor="middle">γ(d)</text><text x="611" y="178" text-anchor="middle" class="sm">27</text>
  <path d="M611 150 L611 106" stroke="#3b8c5a" marker-end="url(#nfb)"/>
  <rect x="630" y="80" width="40" height="34" rx="4" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="650" y="101" text-anchor="middle" class="sm">128</text>
  <path d="M617 97 L628 97" stroke="#475467" marker-end="url(#nfb)"/>
  <rect x="696" y="80" width="64" height="34" rx="4" fill="#fde7e7" stroke="#d1495b"/>
  <text x="728" y="101" text-anchor="middle">RGB</text>
  <path d="M670 97 L694 97" stroke="#475467" marker-end="url(#nfb)"/>
  <text x="728" y="130" class="sm" text-anchor="middle">sigmoid</text>
</svg>
<figcaption>NeRF 的网络结构（按原论文附录 A 图 7 重画）。绿色是输入，蓝色是隐藏层（数字是宽度），红色是输出。方向只在最后的 128 维层接入，所以它只能调整颜色，不能改变密度。</figcaption>
</figure>

一个网络约 59.6 万个参数（[第 8.6 节](#86-代码检查)的检查里数过：595,844），NeRF 同时训练粗、细两个结构相同的网络（[第 6.2 节](#62-粗到细逆-cdf-采样)），共约 119 万个，按 float32 存约 4.8 MB，和论文说的“5 MB”一致。

为什么方向接得这么晚，而且只接一层？方向通过的层越少，网络用方向“作弊”的能力越弱：颜色随方向的变化被限制成一个相对平滑的函数，适合表示高光，而不会让网络用方向去拟合每张照片的噪声。

## 4. 体渲染

本节推导 NeRF 的渲染公式。它来自图形学里渲染烟雾、云这类“参与介质”（participating media）的**吸收-发射模型**[[2]](#ref-2)。推导分三步：先定义透射率并解出它，再写出连续的渲染积分，最后假设每段内密度和颜色不变，把积分精确地算出来，得到可以在代码里用的离散公式。下一篇 [3D Gaussian Splatting 篇第 5.1 节](/deep-learning/3dgs/#51-排序和-alpha-合成)用的 alpha 合成也是这个公式。

### 4.1 密度和透射率

把场景想象成空间中分布着大量吸光的微小粒子。**体密度** $$\sigma(x)$$ 的含义是：光线在点 $$x$$ 附近走过一小段长度 $$\mathrm dt$$，被粒子挡住的概率是 $$\sigma(x)\,\mathrm dt$$。密度越大，挡光越多；密度为 0 是真空。

沿射线 $$r(t) = o + t\,d$$，定义**透射率** $$T(t)$$：光从 $$t_n$$ 走到 $$t$$ 一直没有被挡住的概率。再往前走 $$\mathrm dt$$，“到 $$t + \mathrm dt$$ 还没被挡”等于“到 $$t$$ 还没被挡”并且“这一小段也没被挡”：

$$
T(t + \mathrm dt) = T(t)\,\big(1 - \sigma(r(t))\,\mathrm dt\big)
$$

移项、令 $$\mathrm dt \to 0$$，得到一个一阶线性微分方程（参见[数学基础第 11.1 节](/deep-learning/math-foundation/#111-ode)）：

<span id="eq-2"></span>

$$
\frac{\mathrm dT}{\mathrm dt} = -\sigma(r(t))\,T(t), \qquad T(t_n) = 1
\tag{2}
$$

两边除以 $$T$$，左边是 $$\frac{\mathrm d}{\mathrm dt}\ln T$$，积分得到

<span id="eq-3"></span>

$$
T(t) = \exp\Big(-\int_{t_n}^{t} \sigma(r(s))\,\mathrm ds\Big)
\tag{3}
$$

指数里的积分 $$\int \sigma\,\mathrm ds$$ 称为**光学厚度**（optical depth）。这就是物理里的 Beer-Lambert 定律：光在均匀介质里按指数衰减，密度为 $$\sigma$$、厚度为 $$\ell$$ 的一层介质透过 $$e^{-\sigma\ell}$$ 的光。$$T(t)$$ 从 1 开始单调不增，射线穿过的东西越多，它越小。

### 4.2 连续的渲染积分

射线在 $$[t, t + \mathrm dt]$$ 这一小段**第一次**被挡住的概率，是“之前没被挡”乘以“在这一小段被挡”：$$T(t)\,\sigma(r(t))\,\mathrm dt$$。被挡住的地方发出的颜色是 $$c(r(t), d)$$，这就是相机在这个像素上看到的颜色。对所有位置求期望，得到 NeRF 的渲染公式 [[1]](#ref-1)：

<span id="eq-4"></span>

$$
C(r) = \int_{t_n}^{t_f} T(t)\,\sigma(r(t))\,c(r(t), d)\,\mathrm dt \;+\; T(t_f)\,c_{\text{bg}}
\tag{4}
$$

最后一项是光穿过整个 $$[t_n, t_f]$$ 都没被挡住、看到背景的情况。原论文的式 (1) 没有写这一项，相当于背景是黑色；合成数据集的背景是白色，代码里会加上它（[第 4.5 节](#45-深度不透明度和背景)）。

$$p(t) = T(t)\,\sigma(r(t))$$ 是“射线在 $$t$$ 处第一次碰到东西”的概率密度。由 [式 (2)](#eq-2)，$$p(t) = -\mathrm dT/\mathrm dt$$，所以

$$
\int_{t_n}^{t_f} p(t)\,\mathrm dt = T(t_n) - T(t_f) = 1 - T(t_f) \le 1
$$

剩下的 $$T(t_f)$$ 正好是看到背景的概率，两部分加起来是 1。[式 (4)](#eq-4) 就是颜色在这个分布下的期望。对于实心不透明的物体，网络会在表面处学出很大的密度，$$p(t)$$ 在表面变成一个尖峰，期望就退化成“表面上那一点的颜色”，和普通的光线追踪一致。

### 4.3 分段常数离散化

[式 (4)](#eq-4) 的积分没法直接算，因为 $$\sigma$$ 和 $$c$$ 是网络，只能逐点查询。做法是沿射线取 $$N$$ 个点 $$t_1 < t_2 < \dots < t_N$$（怎样取见[第 6 节](#6-采样)），把 $$[t_n, t_f]$$ 分成 $$N$$ 段：第 $$i$$ 段是 $$[t_i, t_{i+1}]$$，长度 $$\delta_i = t_{i+1} - t_i$$（最后一段到 $$t_f$$ 为止）。然后**假设每段内的密度和颜色都是常数** $$\sigma_i, c_i$$（就是在 $$t_i$$ 处查询网络得到的值）。在这个假设下，积分可以精确地算出来，不需要再做别的近似。

**第 $$i$$ 段起点的透射率。** 由 [式 (3)](#eq-3)，前 $$i - 1$$ 段的密度都是常数，积分变成求和：

$$
T_i = T(t_i) = \exp\Big(-\sum_{j=1}^{i-1} \sigma_j \delta_j\Big)
$$

**第 $$i$$ 段内部。** 对 $$t \in [t_i, t_{i+1}]$$，$$T(t) = T_i\,e^{-\sigma_i (t - t_i)}$$。这一段对 [式 (4)](#eq-4) 的贡献是

$$
\begin{aligned}
\int_{t_i}^{t_{i+1}} T_i\,e^{-\sigma_i (t - t_i)}\,\sigma_i\,c_i\,\mathrm dt
&= T_i\,c_i\,\Big[-e^{-\sigma_i (t - t_i)}\Big]_{t_i}^{t_{i+1}} \\
&= T_i\,\big(1 - e^{-\sigma_i \delta_i}\big)\,c_i
\end{aligned}
$$

把各段加起来，就得到 NeRF 的离散渲染公式 [[1]](#ref-1)：

<span id="eq-5"></span>

$$
\begin{aligned}
\hat C(r) &= \sum_{i=1}^{N} T_i\,\alpha_i\,c_i \;+\; T_{N+1}\,c_{\text{bg}}, \\
\alpha_i &= 1 - e^{-\sigma_i \delta_i}, \qquad
T_i = \exp\Big(-\sum_{j<i} \sigma_j \delta_j\Big) = \prod_{j<i} (1 - \alpha_j)
\end{aligned}
\tag{5}
$$

<details class="callout" markdown="1">
<summary markdown="span">推导深挖：为什么分段常数求积得到 $$\alpha_i = 1 - e^{-\sigma_i\delta_i}$$，而不是朴素矩形法 $$\sigma_i\delta_i$$？</summary>

如果对连续积分 [式 (4)](#eq-4) 直接套用朴素矩形求积（把每个区间内的 $$T(t)$$ 也当成常数 $$T_i$$），第 $$i$$ 段贡献会写成 $$T_i\,\sigma_i\delta_i\,c_i$$。但这会立刻出问题：当 $$\sigma_i\delta_i > 1$$（例如碰到高密度表面或段长 $$\delta_i$$ 较大）时，单段“不透明度”就会大于 1，导致权重之和 $$\sum_i w_i > 1$$，甚至出现负透射率，彻底破坏概率解释。

NeRF 采用的是**分段常数介质上的解析积分**：仅假设每段内 $$\sigma(r(t)) \equiv \sigma_i$$、$$c(r(t), d) \equiv c_i$$ 为常数，而让段内的透射率 $$T(t)$$ 继续按指数衰减，从而精确积分出每一段的贡献：

$$
\begin{aligned}
C(r)
&= \sum_{i=1}^{N} \int_{t_i}^{t_{i+1}} T(t)\,\sigma_i\,c_i\,\mathrm dt + T(t_{N+1})\,c_{\text{bg}} \\
&= \sum_{i=1}^{N} T_i\,c_i \int_{0}^{\delta_i} \sigma_i\,e^{-\sigma_i u}\,\mathrm du + T_{N+1}\,c_{\text{bg}} \\
&= \sum_{i=1}^{N} T_i\,\big(1 - e^{-\sigma_i\delta_i}\big)\,c_i + T_{N+1}\,c_{\text{bg}},
\end{aligned}
$$

其中每段起点的透射率同样由分段常数精确给出：

$$
\begin{aligned}
T_i
= \exp\Big(-\sum_{j=1}^{i-1}\int_{t_j}^{t_{j+1}}\sigma_j\,\mathrm ds\Big)
= \exp\Big(-\sum_{j=1}^{i-1}\sigma_j\delta_j\Big)
= \prod_{j=1}^{i-1} e^{-\sigma_j\delta_j}
= \prod_{j=1}^{i-1}(1 - \alpha_j).
\end{aligned}
$$

可以看到：当 $$\sigma_i\delta_i \ll 1$$ 时，泰勒展开 $$1 - e^{-\sigma_i\delta_i} \approx \sigma_i\delta_i$$，两种写法趋于一致；而当 $$\sigma_i\delta_i$$ 很大时，$$1 - e^{-\sigma_i\delta_i}$$ 自动饱和到 1，保证 $$\alpha_i \in [0, 1)$$、$$T_{i+1} = T_i(1 - \alpha_i) \ge 0$$ 且 $$\sum_{i=1}^N T_i\alpha_i + T_{N+1} = 1$$ 严格守恒。

</details>

$$\alpha_i$$ 是第 $$i$$ 段的**不透明度**：光进入这一段后被挡住的比例。$$T_i$$ 的第二种写法来自 $$e^{-\sum a_j} = \prod e^{-a_j}$$ 和 $$e^{-\sigma_j\delta_j} = 1 - \alpha_j$$。两种写法数学上相同，代码里用哪种都可以：本文的实现用累加再取指数，nerf-pytorch 用累乘 `cumprod`。

几点说明：

- **$$\alpha_i$$ 自动落在 $$[0, 1)$$。** 网络输出的 $$\sigma$$ 可以是任意非负数，经过 $$1 - e^{-\sigma\delta}$$ 后总是一个合法的不透明度。
- **$$\alpha_i$$ 依赖段长。** 同样的密度，段越长挡的光越多。所以采样点不均匀时（[第 6.2 节](#62-粗到细逆-cdf-采样)的细采样），公式仍然正确：密度是“每单位长度”的量，段长自动参与换算。如果直接让网络输出 $$\alpha$$，就失去了这个性质。
- **近似在哪里。** 唯一的近似是“每段内为常数”。段越短，这个近似越好；采样点越集中在密度变化剧烈的表面附近，误差越小。这也是[第 6 节](#6-采样)要把点放到表面附近的原因之一。
- **最后一段。** 原论文的代码把最后一段的长度设为 $$10^{10}$$，相当于假设 $$t_f$$ 之后是一堵不透明的墙，墙的颜色是最后一个采样点的颜色。本文的代码让最后一段到 $$t_f$$ 为止，再显式地加上背景，和 [式 (4)](#eq-4) 的推导一致，也让下面的不透明度 $$\sum w_i$$ 有明确的含义。

### 4.4 权重和 alpha 合成

把 [式 (5)](#eq-5) 写成加权和：

<span id="eq-6"></span>

$$
\hat C(r) = \sum_{i=1}^{N} w_i\,c_i + T_{N+1}\,c_{\text{bg}},\qquad
w_i = T_i\,\alpha_i,\qquad
\sum_{i=1}^{N} w_i = 1 - T_{N+1} \le 1
\tag{6}
$$

最后一个等式可以用归纳法验证：$$T_{i+1} = T_i(1 - \alpha_i) = T_i - w_i$$，所以 $$w_i = T_i - T_{i+1}$$，求和后中间项全部抵消。$$w_i$$ 是 [第 4.2 节](#42-连续的渲染积分) 的密度 $$p(t)$$ 在第 $$i$$ 段上的积分，即“射线在第 $$i$$ 段第一次被挡住”的概率，所以它们非负、和不超过 1。

**这就是 alpha 合成。** 图形学里把一层层半透明的图层叠起来，用的是 Porter 和 Duff 的 “over” 运算：前面一层的颜色是 $$c_1$$、不透明度 $$\alpha_1$$，盖在后面的结果 $$C_{\text{后}}$$ 上，合成结果是 $$\alpha_1 c_1 + (1 - \alpha_1) C_{\text{后}}$$。把 $$N$$ 层从前往后依次展开：

$$
\begin{aligned}
&\alpha_1 c_1 + (1-\alpha_1)\Big(\alpha_2 c_2 + (1-\alpha_2)\big(\alpha_3 c_3 + \cdots\big)\Big) \\
&= \sum_{i=1}^{N} \Big(\prod_{j<i}(1 - \alpha_j)\Big)\alpha_i\,c_i
\end{aligned}
$$

正是 [式 (5)](#eq-5)。所以 NeRF 的体渲染就是“沿射线把每一段当成一张半透明的图层，从前往后做 alpha 合成”，每层的不透明度由密度和段长决定。实现时也可以从前往后逐层累加，维护一个当前的透射率 $$T$$：$$C \mathrel{+}= T\alpha_i c_i$$，$$T \mathrel{*}= 1 - \alpha_i$$。$$T$$ 小到可以忽略时就提前停止，这叫**提前终止**（early ray termination），后面的点反正看不见。

[3D Gaussian Splatting 篇第 5.1 节](/deep-learning/3dgs/#51-排序和-alpha-合成)用的就是这个公式：每个像素上，按深度排好序的高斯各提供一个颜色和一个 $$\alpha$$，再按 [式 (6)](#eq-6) 从前往后合成。区别只在 $$\alpha$$ 的来源：NeRF 由射线上采样点的密度和段长算出，3D Gaussian Splatting 由投影到图像上的二维高斯在该像素处的取值乘以一个学出来的不透明度得到。

### 4.5 深度、不透明度和背景

同样的权重还能给出其他几个有用的量：

<span id="eq-7"></span>

$$
\text{不透明度 } A(r) = \sum_i w_i,\qquad
\text{期望深度 } \hat D(r) = \sum_i w_i\,t_i + (1 - A)\,t_f
\tag{7}
$$

- **不透明度** $$A$$（代码里的 `acc`，accumulated opacity）：这条射线被场景挡住的比例。打在物体上的射线接近 1，打在背景上的接近 0。把它画成图就是物体的软轮廓（alpha matte）。
- **期望深度** $$\hat D$$：第一次碰到东西的位置的期望，背景按 $$t_f$$ 算。把它画成图就是深度图，可以直接检查学到的几何对不对。需要注意，它是一个期望，射线同时穿过前景的边缘和背景时会得到一个介于两者之间、实际并不存在的深度。有的实现改用中位数深度（累计权重第一次超过 0.5 的位置）来避免这一点。
- **背景**：NeRF 的合成数据集是在透明背景上渲染、再合成到白色上的，训练时就按 [式 (6)](#eq-6) 加上 $$(1 - A) \times (1, 1, 1)$$。如果不加，网络为了表示白色背景，只能在物体周围的空气里放满白色的“雾”。真实照片没有干净的背景，场景一直延伸到很远，就要用 NDC 或 mip-NeRF 360 的空间压缩（[第 7.3 节](#73-实际问题)）。

#### 手算一遍：一条射线上的 4 个采样点

设一条射线上取了 4 个点，到相机的距离 $$t = (1.0, 1.5, 2.0, 2.5)$$，远端边界 $$t_f = 3.0$$，所以每一段长 $$\delta_i = 0.5$$。网络在这 4 个点给出的密度和颜色是：

| 点 $$i$$ | $$\sigma_i$$ | $$c_i$$ | 含义 |
|---|---|---|---|
| 1 | 0 | 白 $$(1, 1, 1)$$ | 空气：密度为 0，颜色无关紧要 |
| 2 | 1.0 | 蓝 $$(0.2, 0.4, 1.0)$$ | 一层半透明的蓝色薄雾 |
| 3 | 4.0 | 红 $$(0.9, 0.1, 0.1)$$ | 红色物体的表面，很不透明 |
| 4 | 2.0 | 绿 $$(0.1, 0.8, 0.2)$$ | 红色物体后面的绿色物体 |

背景是白色。按[第 4 节](#4-体渲染)的公式逐步计算：

1. **每段的不透明度** $$\alpha_i = 1 - e^{-\sigma_i \delta_i}$$：$$\sigma\delta = (0, 0.5, 2.0, 1.0)$$，所以 $$\alpha = (0,\ 0.393,\ 0.865,\ 0.632)$$。
2. **透射率** $$T_i$$：光从相机走到第 $$i$$ 段起点还没被挡住的比例，等于前面各段 $$(1-\alpha_j)$$ 的乘积：$$T = (1,\ 1,\ 0.607,\ 0.082)$$。到第 4 个点时只剩 8.2% 的光。
3. **权重** $$w_i = T_i\alpha_i$$：$$w = (0,\ 0.393,\ 0.524,\ 0.052)$$。红色表面虽然最不透明，但它前面的蓝雾已经挡掉了 39% 的光，所以它的权重是 0.524；绿色物体几乎完全被挡住。
4. **背景**：四个权重之和 0.970，剩下 $$1 - 0.970 = 0.030$$ 的光穿过所有点，看到白色背景。
5. **像素颜色**：$$\hat C = 0.393\,c_2 + 0.524\,c_3 + 0.052\,c_4 + 0.030 \times (1, 1, 1) = (0.586,\ 0.282,\ 0.486)$$，一个偏紫的红色：红色物体透过蓝雾看过去的样子。
6. **深度**：用同样的权重对距离加权（背景按 $$t_f$$ 算），$$0.393 \times 1.5 + 0.524 \times 2.0 + 0.052 \times 2.5 + 0.030 \times 3.0 = 1.86$$。

这个例子包含了体渲染的全部要素：密度决定挡光多少，前面的东西挡住后面的东西，没被挡住的光看到背景。

### 4.6 梯度

训练时损失对每个采样点的颜色和密度求导。对颜色，由 [式 (6)](#eq-6) 直接有 $$\partial \hat C / \partial c_i = w_i$$：权重大的点得到大的梯度，被挡住的点几乎没有梯度。

对密度，记 $$\tau_i = \sigma_i \delta_i$$。$$\tau_i$$ 出现在 $$\alpha_i$$ 和所有 $$k > i$$ 的 $$T_k$$ 里，$$\partial \alpha_i / \partial \tau_i = 1 - \alpha_i$$，$$\partial T_k / \partial \tau_i = -T_k$$，所以

<span id="eq-8"></span>

$$
\frac{\partial \hat C}{\partial \sigma_i}
= \delta_i\Big(T_{i+1}\,c_i \;-\; \underbrace{\Big(\sum_{k>i} w_k\,c_k + T_{N+1}\,c_{\text{bg}}\Big)}_{\text{第 } i \text{ 段后面的贡献 } C_{>i}}\Big)
\tag{8}
$$

<details class="callout" markdown="1">
<summary markdown="span">推导展开：如何从 [式 (5)](#eq-5) 对 $$\sigma_i$$ 求导得到 [式 (8)](#eq-8)？</summary>

记 $$\tau_i = \sigma_i\delta_i$$，则 $$\partial \tau_i/\partial \sigma_i = \delta_i$$。检查 [式 (5)](#eq-5) 中所有含 $$\tau_i$$ 的项：

- **第 $$i$$ 段自身**：$$w_i = T_i(1 - e^{-\tau_i})$$，且 $$T_i$$ 只依赖 $$j < i$$，因此
  $$
  \frac{\partial w_i}{\partial \tau_i} = T_i\,e^{-\tau_i} = T_i(1 - \alpha_i) = T_{i+1}.
  $$
- **所有后续段 $$k > i$$ 及背景项**：$$T_k = \exp(-\sum_{j<k}\tau_j)$$ 里都含有一项 $$-\tau_i$$，故 $$\partial T_k/\partial \tau_i = -T_k$$，从而 $$\partial w_k/\partial \tau_i = -w_k$$ 且 $$\partial T_{N+1}/\partial \tau_i = -T_{N+1}$$。

把两部分合起来并乘以 $$\partial \tau_i/\partial \sigma_i = \delta_i$$：

$$
\begin{aligned}
\frac{\partial \hat C}{\partial \sigma_i}
&= \delta_i\Big(\frac{\partial w_i}{\partial \tau_i}\,c_i + \sum_{k>i}\frac{\partial w_k}{\partial \tau_i}\,c_k + \frac{\partial T_{N+1}}{\partial \tau_i}\,c_{\text{bg}}\Big) \\
&= \delta_i\Big(T_{i+1}\,c_i - \sum_{k>i} w_k\,c_k - T_{N+1}\,c_{\text{bg}}\Big)
= \delta_i\big(T_{i+1}\,c_i - C_{>i}\big).
\end{aligned}
$$

若把 $$C_{>i}$$ 写成 $$T_{i+1}\,\hat C_{\text{后}}$$（其中 $$\hat C_{\text{后}}$$ 是把第 $$i$$ 段之后单独当成一整条射线渲染出的颜色），上式还可进一步化为 $$\delta_i\,T_{i+1}(c_i - \hat C_{\text{后}})$$：梯度方向完全由“这里自己的颜色 $$c_i$$”与“它挡住的后面颜色 $$\hat C_{\text{后}}$$”之差决定，且自动被 $$T_{i+1}$$ 加权（已经被前面完全遮挡的点梯度自然趋零）。

</details>

含义很直观：在第 $$i$$ 段多放一点密度，会让一部分光停在这里显示 $$c_i$$，同时挡住后面的所有东西。如果 $$c_i$$ 比“后面看到的颜色”更接近照片，梯度就会增加这里的密度，否则减少。表面就是这样一点点“长”出来的。

## 5. 位置编码

### 5.1 MLP 学不到高频

如果把坐标 $$x$$ 直接输入 MLP，渲染结果会非常模糊：纹理糊成一片，细的几何结构消失 [[1]](#ref-1)。这不是网络容量不够（MLP 是通用函数逼近器），而是**训练的偏好**：Rahaman 等人 [[3]](#ref-3) 发现，用梯度下降训练的网络总是先拟合目标函数的低频成分，高频成分要很久才学得出来，甚至学不出来。这种现象称为**频谱偏置**（spectral bias）。

Tancik 等人 [[4]](#ref-4) 用神经正切核（NTK）给出了一个解释：足够宽的网络用梯度下降训练时，行为近似于用一个固定的核做核回归，而坐标直接输入的 ReLU MLP 对应的核随频率下降得很快，高频成分的收敛速度慢了几个数量级。

对图像和场景来说，高频恰恰是最重要的部分：物体的边缘、纹理、细小的结构，都是坐标稍微一变、颜色或密度就剧烈变化的地方。

### 5.2 编码公式

NeRF 的办法是先把每个坐标分量 $$p$$ 映射到一组不同频率的正弦函数上，再输入网络 [[1]](#ref-1)：

<span id="eq-9"></span>

$$
\gamma(p) = \big(\sin(2^0 \pi p),\ \cos(2^0 \pi p),\ \sin(2^1 \pi p),\ \cos(2^1 \pi p),\ \dots,\ \sin(2^{L-1} \pi p),\ \cos(2^{L-1} \pi p)\big)
\tag{9}
$$

对 $$x$$ 的三个分量和 $$d$$ 的三个分量分别做。频率按 2 的幂增长，最高频率是 $$2^{L-1}\pi$$。论文的公式里只有正弦和余弦；官方代码和本文的实现还把原坐标 $$p$$ 本身也拼在前面，所以维数是 $$3 + 3 \times 2L$$：$$L = 10$$ 时 63 维，$$L = 4$$ 时 27 维，就是[第 3.2 节](#32-网络结构)图里的数字。

为什么有用：坐标稍微一变，$$\sin(2^9 \pi p)$$ 就变化很大。对网络来说，原本在 $$p$$ 上的高频函数，在编码后的特征上变成了一个“简单”的函数，比如把几个高频分量线性组合起来就能表示一条锐利的边。网络仍然偏好特征空间里的平滑函数，但特征空间里的平滑函数，换回坐标空间就可以很尖锐。Tancik 等人 [[4]](#ref-4) 把这种映射推广为**傅里叶特征**（Fourier features），并证明它把 NTK 变成了一个带宽可调的平稳核：频率越高，能表示的细节越细。

<details class="callout" markdown="1">
<summary>直觉与 NTK 视角：位置编码为何能克服 MLP 的频谱偏置？</summary>

把坐标直接喂给宽 ReLU MLP 时，梯度下降在函数空间中的演化可由**神经正切核**（Neural Tangent Kernel, NTK）$$K_{\text{MLP}}(x, x')$$ 刻画 [[4]](#ref-4)。将训练误差分解到核的特征函数 $$\{v_m\}$$ 上，第 $$m$$ 个频率分量的残差随训练步数 $$t$$ 按指数衰减：

$$
\begin{aligned}
\text{残差}_m(t) \approx e^{-\eta \lambda_m t}\,\text{残差}_m(0),
\end{aligned}
$$

其中 $$\lambda_m$$ 是对应的核特征值。对于普通坐标输入的 ReLU MLP，$$K_{\text{MLP}}(x, x')$$ 在低维输入空间里极其平滑，特征值 $$\lambda_m$$ 随频率按高次幂迅速衰减——低频分量（$$\lambda_m$$ 大）几步就收敛，高频纹理和锐利边缘（$$\lambda_m$$ 极小）几乎原地不动，这就是**频谱偏置**。

加上位置编码 [式 (9)](#eq-9) 后，两个输入点编码向量的内积（以一维标量 $$p, p'$$ 为例）利用三角恒等式 $$\sin a\sin b + \cos a\cos b = \cos(a - b)$$ 恰好化简为：

$$
\begin{aligned}
\gamma(p)^\top \gamma(p')
&= \sum_{k=0}^{L-1}\Big(\sin(2^k\pi p)\sin(2^k\pi p') + \cos(2^k\pi p)\cos(2^k\pi p')\Big) \\
&= \sum_{k=0}^{L-1}\cos\big(2^k\pi (p - p')\big).
\end{aligned}
$$

这个式子揭示了两件关键的事：

1. **复合核变成平移不变（平稳）核**：内积只依赖差值 $$p - p'$$，不再依赖绝对位置；MLP 的 NTK 与 $$\gamma$$ 复合后变成 $$K_{\text{NTK}}(\gamma(p), \gamma(p')) = h_{\text{NTK}}\big(\gamma(p)^\top \gamma(p')\big)$$，在空间各处具有一致的分辨率。
2. **带宽由 $$L$$ 直接抬高**：内积的频谱直接在 $$2^0\pi, \dots, 2^{L-1}\pi$$ 处注入了显著能量，把高频模式对应的 $$\lambda_m$$ 抬升了几个数量级，梯度下降因此能在几千步内快速拟合棋盘格边缘、细柱子等高频细节。

反过来，如果 $$L$$ 选得远高于采样数据本身能约束的奈奎斯特频率，高频特征值过大又会让核在训练点之间变得过于“尖锐”（插值带宽过窄），从而在留出像素或新视角上产生高频振铃——这正是 [第 9.5 节](#95-位置编码的二维实验) 二维实验里 $$L \ge 6$$ 时留出 PSNR 暴跌的根本原因。

</details>

和 Transformer 的正弦位置编码（见 [Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）对比：

| | Transformer | NeRF |
|---|---|---|
| 编码对象 | token 的序号 $$0, 1, 2, \dots$$（离散） | 连续坐标，每个分量归一化到 $$[-1, 1]$$ 附近 |
| 目的 | 让没有顺序概念的注意力知道词序 | 让 MLP 能表示高频函数 |
| 频率 | 从 1 到 $$1/10000$$ 按几何级数递减 | $$\pi, 2\pi, 4\pi, \dots, 2^{L-1}\pi$$ 递增 |
| 用法 | 和词向量相加 | 作为 MLP 的输入（替代原坐标） |

### 5.3 L 怎样选

$$L$$ 决定了网络能表示的最高频率。太小，细节学不出来；太大，网络能表示远高于数据所含信息的频率，在训练视角之间“插值”时会出现高频的噪声和伪影（[第 9.5 节](#95-位置编码的二维实验)的二维实验专门观察这一点）。

原论文对 $$x$$ 用 $$L = 10$$，对 $$d$$ 用 $$L = 4$$。消融实验（表 2）里，$$L$$ 从 10 降到 5，PSNR 从 31.01 降到 30.59；升到 15 是 30.81，没有提升。论文的解释是：一旦 $$2^L$$ 超过训练图像里实际存在的最高频率（他们的数据里大约是 1024），继续增加 $$L$$ 就没有收益了 [[1]](#ref-1)。可以用采样定理粗略地估计：800 像素宽的图像，看清 $$[-1, 1]$$ 的场景大约需要 400 个周期的分辨率，对应 $$2^{L-1} \approx 400$$，$$L \approx 10$$。

方向用小得多的 $$L = 4$$：颜色随视角的变化（高光的移动）远比随位置的变化平滑，太高的方向频率反而容易让网络用方向去拟合个别照片。

## 6. 采样

[第 4 节](#4-体渲染)的公式对任意一组采样点都成立，但点取在哪里决定了结果的质量和计算量。NeRF 用两个技巧：分层随机采样，和粗到细的重要性采样。

### 6.1 分层采样

最简单的做法是在 $$[t_n, t_f]$$ 上等间距取 $$N$$ 个点。问题是网络永远只在这 $$N$$ 个固定的距离上被查询，场景实际上被离散成了一组固定的切片，切片之间发生什么网络既不知道也不在乎，分辨率被锁死。

NeRF 改用**分层采样**（stratified sampling）[[1]](#ref-1)：把 $$[t_n, t_f]$$ 等分成 $$N$$ 个区间，每个区间里均匀随机地取一个点：

<span id="eq-10"></span>

$$
t_i \sim \mathcal U\Big[t_n + \frac{i - 1}{N}(t_f - t_n),\ t_n + \frac{i}{N}(t_f - t_n)\Big], \qquad i = 1, \dots, N
\tag{10}
$$

每一步训练都换一组随机位置，整个训练过程中网络在射线上的所有连续位置都被查询过，学到的是一个连续的场。和完全随机地取 $$N$$ 个点相比，分层采样保证每个区间都有一个点，不会出现大段空白，方差更小。测试时去掉随机性，取每个区间的中点。

### 6.2 粗到细：逆 CDF 采样

即使用了分层采样，大部分点仍然浪费掉了：射线上大部分是空气（$$\sigma \approx 0$$，权重为 0），物体表面后面的点被挡住（$$T \approx 0$$，权重也是 0）。真正决定颜色的只是表面附近很短的一段。均匀地多取点能提高精度，但计算量成正比增长。

NeRF 的**粗到细采样**（原论文称为分层体采样，hierarchical volume sampling）[[1]](#ref-1) 同时训练两个结构相同的网络：

1. **粗网络**：用 [式 (10)](#eq-10) 取 $$N_c$$ 个点，查询粗网络，按 [式 (6)](#eq-6) 算出权重 $$w_1, \dots, w_{N_c}$$。
2. **把权重当成分布**：归一化 $$\hat w_i = w_i / \sum_j w_j$$，在射线上得到一个分段常数的概率密度。权重大的区间，就是表面可能在的地方。
3. **按这个分布再取 $$N_f$$ 个点**（逆 CDF 采样，见下文）。
4. **细网络**：在全部 $$N_c + N_f$$ 个点（排好序）上查询细网络，按 [式 (5)](#eq-5) 渲染出最终颜色。

两个网络都要训练，损失是两次渲染的误差之和（[第 7.2 节](#72-随机射线-batch-和损失)）。粗网络的渲染结果本身不用，但它必须学得足够好，权重才能准确地指出表面在哪里。原论文 $$N_c = 64$$、$$N_f = 128$$，细网络在 192 个点上查询，每条射线共查询网络 256 次。

**逆 CDF 采样**（逆变换采样，inverse transform sampling）是从任意一维分布抽样的标准方法：若 $$u \sim \mathcal U[0, 1]$$，$$F$$ 是目标分布的累积分布函数，则 $$F^{-1}(u)$$ 服从目标分布。直观理解：CDF 在密度大的地方上升得快，$$[0, 1]$$ 上均匀分布的 $$u$$ 落到这一段的比例就大。对分段常数的密度，CDF 是分段线性的，逆函数可以精确地求出来：

<span id="eq-11"></span>

$$
F_k = \sum_{i \le k} \hat w_i,\qquad
u \in [F_{k-1}, F_k) \;\Rightarrow\;
t = b_{k-1} + \frac{u - F_{k-1}}{F_k - F_{k-1}}\,(b_k - b_{k-1})
\tag{11}
$$

其中 $$b_{k-1}, b_k$$ 是第 $$k$$ 个区间的端点。代码里先用二分查找（`torch.searchsorted`）找到 $$u$$ 落在哪个区间，再在区间内线性插值。

<figure class="nf-fig">
<svg viewBox="0 0 760 210" role="img" aria-label="逆 CDF 采样：分段常数的权重、对应的分段线性 CDF，以及均匀的 u 映射成集中在权重大处的采样点">
  <defs><marker id="nfc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b42318"/></marker></defs>
  <text x="20" y="20" style="font-weight:600">粗网络的权重（归一化）</text>
  <line x1="20" y1="170" x2="330" y2="170" stroke="#98a2b3"/>
  <g fill="#9bb7d4" stroke="#2f5d8a">
    <rect x="30" y="166" width="35" height="4"/><rect x="65" y="164" width="35" height="6"/><rect x="100" y="150" width="35" height="20"/>
    <rect x="135" y="60" width="35" height="110"/><rect x="170" y="130" width="35" height="40"/><rect x="205" y="166" width="35" height="4"/>
    <rect x="240" y="167" width="35" height="3"/><rect x="275" y="168" width="35" height="2"/>
  </g>
  <text x="175" y="192" class="sm" text-anchor="middle">沿射线的距离 t</text>
  <text x="420" y="20" style="font-weight:600">CDF：权重大的地方上升快</text>
  <line x1="420" y1="170" x2="730" y2="170" stroke="#98a2b3"/><line x1="420" y1="170" x2="420" y2="40" stroke="#98a2b3"/>
  <polyline points="430,170 465,167 500,163 535,149 570,72 605,46 640,43 675,41 710,40" fill="none" stroke="#2f5d8a" stroke-width="1.8"/>
  <text x="410" y="44" class="sm" text-anchor="end">1</text><text x="410" y="172" class="sm" text-anchor="end">0</text>
  <g stroke="#b42318" stroke-dasharray="3 3" fill="none">
    <path d="M420 150 L534 150 L534 166" marker-end="url(#nfc)"/><path d="M420 120 L548 120 L548 166" marker-end="url(#nfc)"/>
    <path d="M420 90 L562 90 L562 166" marker-end="url(#nfc)"/><path d="M420 60 L586 60 L586 166" marker-end="url(#nfc)"/>
  </g>
  <text x="425" y="85" class="sm" fill="#b42318">均匀的 u</text>
  <text x="575" y="192" class="sm" text-anchor="middle">u 映射到的位置挤在 CDF 陡的那一段</text>
</svg>
<figcaption>逆 CDF 采样。左：粗网络在各区间上的权重。右：对应的分段线性 CDF；纵轴上等间距的 u 经 F⁻¹ 映射到横轴，落点集中在 CDF 最陡（权重最大）的区间。</figcaption>
</figure>

实现中的两个细节（和官方代码一致）：

- **区间的端点取相邻粗采样点的中点**，每个中间的粗采样点代表它周围的一个区间。首尾两个点的权重不参与（它们的区间不完整），所有权重加上一个很小的数（$$10^{-5}$$），避免全零时除以零，也让没有权重的地方保留一点被采到的机会。
- **细采样点不传梯度。** 采样位置 $$t_f$$ 依赖粗网络的权重，但代码里先 `detach` 再采样：粗网络只通过它自己的渲染损失训练，不会为了“让细采样点落在哪里”而调整。

### 6.3 和重要性采样的关系

这一步的思路和蒙特卡洛积分（见[数学基础第 4.4 节](/deep-learning/math-foundation/#44-蒙特卡洛估计)）里的**重要性采样**一样：在被积函数大的地方多采样。但 NeRF 并没有按重要性采样的方式给每个样本除以它的概率密度、再平均成一个积分估计；它只是把粗、细两组点合在一起，当成一组**不均匀的分段**，再用 [式 (5)](#eq-5) 计算 [[1]](#ref-1)。[式 (5)](#eq-5) 本来就允许段长不等，所以这样做是一致的：表面附近的段被切得很细，“每段内为常数”的近似在那里最准，空旷的地方段很长但反正没贡献。

## 7. 训练

### 7.1 数据

每个场景单独训练一个网络。需要的输入：

- 一组照片和每张照片的相机内参、外参（合成数据直接给出；真实照片用 COLMAP 估计）；
- 场景的范围 $$[t_n, t_f]$$。合成数据把物体缩放到以原点为中心、边长为 2 的立方体内 [[1]](#ref-1)，射线只在这个范围附近采样。

预处理就是对每张照片的每个像素生成一条射线（[三维基础篇第 6.4 节](/deep-learning/3d-basics/#64-从像素到射线)的 `pixel_rays`，注意像素中心要加 0.5，相机约定要转换成 OpenCV），连同它的像素颜色存起来。一个 100 张 800×800 照片的场景就是 6400 万条带颜色的射线。

### 7.2 随机射线 batch 和损失

每一步从**所有照片的所有像素**中随机取 $$B$$ 条射线（不是一张一张图训练），渲染出粗、细两个颜色，损失是两者和真实颜色的平方误差之和 [[1]](#ref-1)：

<span id="eq-12"></span>

$$
\mathcal L = \sum_{r \in \mathcal R} \Big(\big\lVert \hat C_c(r) - C(r)\big\rVert_2^2 + \big\lVert \hat C_f(r) - C(r)\big\rVert_2^2\Big)
\tag{12}
$$

$$\mathcal R$$ 是这一步的 $$B$$ 条射线。跨照片随机取射线让每个 batch 覆盖很多视角，梯度更稳定，也避免网络在一段时间里只拟合一张照片。

原论文的设置 [[1]](#ref-1)：$$B = 4096$$，Adam，学习率从 $$5\times10^{-4}$$ 指数衰减到 $$5\times10^{-5}$$；一个场景训练 10 万到 30 万步，在一张 V100 上要 1–2 天。渲染一张 800×800 的图要查询网络约 1.6 亿次（64 万个像素，每个 256 次），约 30 秒。“训练和渲染都很慢”是 NeRF 最大的问题，[第 10 节](#10-后续发展)的后续工作大多从这里入手。

评测用测试视角上的 PSNR（另见 SSIM、LPIPS，见[评测指标篇](/deep-learning/metrics/)）。原论文在 8 个合成场景（每个 100 张训练图、200 张测试图，800×800）上平均 PSNR 31.01 dB。

### 7.3 实际问题

- **near 和 far。** $$[t_n, t_f]$$ 要包住整个场景，但不能太宽：采样点数固定时，范围越宽，每个点覆盖的距离越长，表面附近的点越少。合成场景可以由包围盒直接算出；真实场景通常取 COLMAP 稀疏点云深度的分位数。
- **背景。** 合成数据用白背景（[第 4.5 节](#45-深度不透明度和背景)）。真实场景向远处无限延伸，有两种常见处理：
  - **NDC**（normalized device coordinates）：原论文对面向前方拍摄的场景（forward-facing，所有相机大致朝同一个方向）把射线变换到 NDC 空间，深度从 $$[t_n, \infty)$$ 映射到 $$[-1, 1]$$，在 NDC 里均匀采样等于在原空间按视差（深度的倒数）均匀采样，近处密、远处疏 [[1]](#ref-1)。它只适用于面向前方的场景。
  - **空间压缩**：mip-NeRF 360 [[6]](#ref-6) 把单位球外的空间按距离的倒数压缩到一个有限的球壳里，适用于相机环绕一圈拍摄的无界场景。
- **密度的初始化和“雾”。** 训练初期网络输出的密度接近 0，渲染结果就是背景色。如果密度的 ReLU 一开始全部落在负区间，梯度为 0，训练会卡住；网络也可能在空气里留下一些半透明的“漂浮物”（floaters），在训练视角上看不出来，换个角度就很明显。原论文对真实数据在密度经过 ReLU 之前加单位方差的高斯噪声作为正则 [[1]](#ref-1)，后来的工作还会加稀疏性或失真（distortion）正则。
- **相机约定。** NeRF 合成数据集的 `transforms.json` 用的是 OpenGL 约定，要转换成 OpenCV（见[三维基础篇第 6.5 节](/deep-learning/3d-basics/#65-坐标约定opencv-和-opengl)）；转错了渲染结果通常全是背景色。
- **位姿误差。** NeRF 假设相机位姿是准确的。COLMAP 的误差会让场景变模糊，BARF 等工作把位姿也作为参数一起优化（用[三维基础篇第 4.2 节](/deep-learning/3d-basics/#42-轴角与旋转向量)的指数映射更新旋转）。

## 8. 实现

代码在 `code/nerf/`：`scene.py` 生成合成场景的照片，`nerf.py` 是模型、渲染和训练，`nerf_checks.py` 是本节最后的检查，`pe_fit.py` 和 `figs.py` 是第 9 节的二维实验和画图。下面按模块列出 `nerf.py` 的主要部分。


#### 最小版本：一个可以运行的最小例子

上面的计算写成 PyTorch，和 [第 8.3 节](#83-分层采样和体渲染) 的 `volume_render` 是同一组公式：

```python
import torch

t = torch.tensor([1.0, 1.5, 2.0, 2.5])                   # 采样点到相机的距离
sigma = torch.tensor([0.0, 1.0, 4.0, 2.0])               # 网络给出的密度
rgb = torch.tensor([[1.0, 1.0, 1.0], [0.2, 0.4, 1.0],    # 网络给出的颜色
                    [0.9, 0.1, 0.1], [0.1, 0.8, 0.2]])
far = 3.0

delta = torch.diff(t, append=torch.tensor([far]))        # 每段的长度 δ_i
alpha = 1 - torch.exp(-sigma * delta)                    # 每段的不透明度 α_i
T = torch.cumprod(torch.cat([torch.ones(1), 1 - alpha[:-1]]), 0)   # 透射率 T_i
w = T * alpha                                            # 权重 w_i
color = (w[:, None] * rgb).sum(0) + (1 - w.sum())       # 加上白色背景
print(w)                                     # [0.0000, 0.3935, 0.5244, 0.0519]
print(color)                                 # [0.5861, 0.2815, 0.4865]
print((w * t).sum() + (1 - w.sum()) * far)   # 期望深度 1.8594
```

完整实现在 `code/nerf/`。
### 8.1 位置编码

[式 (9)](#eq-9)，再把原坐标拼在前面：

```python
def posenc(x, L):
    """x (..., 3) -> (..., 3 + 6L)：(x, sin(2^k π x), cos(2^k π x))，k = 0..L-1"""
    if L == 0:
        return x
    freqs = (2.0 ** torch.arange(L, dtype=x.dtype, device=x.device)) * math.pi   # (L,)
    xf = x[..., None, :] * freqs[:, None]                            # (..., L, 3)
    enc = torch.cat([torch.sin(xf), torch.cos(xf)], -1).flatten(-2)  # (..., 6L)
    return torch.cat([x, enc], -1)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–4 行**：当 `L == 0` 时直接返回原坐标 `x`，对应消融实验里“无位置编码（`no_pe`）”的对照组，无需额外分支修改网络代码。
- **第 5 行**：生成长度为 `L` 的频率向量 $$2^k\pi$$（$$k = 0, \dots, L-1$$），显式对齐 `x.dtype` 与 `x.device`，避免 CPU/GPU 或半精度不匹配。
- **第 6 行**：利用广播将 `x` 扩为 `(..., 1, 3)`、`freqs` 扩为 `(L, 1)`，相乘得到所有频率与 3 个坐标分量的乘积 `xf`，形状 `(..., L, 3)`，一次向量化完成而不用 Python 循环。
- **第 7 行**：对 `xf` 分别取 `sin`、`cos` 并在最后一维拼接得到 `(..., L, 6)`，再 `flatten(-2)` 展平最后两维成 `(..., 6L)`。
- **第 8 行**：把原始坐标 `x` 拼在编码特征最前面，总输出维数为 $$3 + 6L$$（例如 $$L=10$$ 时 63 维，$$L=4$$ 时 27 维）。

</details>

`L = 0` 时直接返回原坐标，就是“无位置编码”的对照。

### 8.2 网络

[第 3.2 节](#32-网络结构)的结构，深度、宽度和跳连位置都是参数，默认值是原论文的设置：

```python
class NeRF(nn.Module):
    def __init__(self, L_x=10, L_d=4, depth=8, width=256, skip=5, use_viewdir=True):
        super().__init__()
        self.L_x, self.L_d, self.skip, self.use_viewdir = L_x, L_d, skip, use_viewdir
        dx, dd = 3 + 6 * L_x, 3 + 6 * L_d
        self.layers = nn.ModuleList([nn.Linear(dx, width)] + [
            nn.Linear(width + (dx if i == skip else 0), width) for i in range(1, depth)])
        self.sigma = nn.Linear(width, 1)
        self.feat = nn.Linear(width, width)
        self.rgb = nn.Sequential(nn.Linear(width + (dd if use_viewdir else 0), width // 2),
                                 nn.ReLU(), nn.Linear(width // 2, 3))

    def forward(self, x, d):
        gx = posenc(x, self.L_x)
        h = gx
        for i, layer in enumerate(self.layers):
            if i == self.skip:                          # 跳连：第 skip 层的输入拼上 γ(x)
                h = torch.cat([h, gx], -1)
            h = torch.relu(layer(h))
        sigma = torch.relu(self.sigma(h)[..., 0])       # 密度 ≥ 0，只依赖位置
        f = self.feat(h)
        if self.use_viewdir:                            # 方向只在这里接入
            f = torch.cat([f, posenc(d, self.L_d)], -1)
        return sigma, torch.sigmoid(self.rgb(f))        # 颜色在 (0, 1)
```

`skip=5` 表示下标为 5 的层（第 6 层）的输入拼上 $$\gamma(x)$$，即“第 5 层的输出和输入拼接”，和官方代码的 `skips=[4]` 是同一个位置（官方代码在下标为 4 的层算完之后拼接，结果送进下标为 5 的层）。`use_viewdir=False` 是“无视角输入”的对照。

### 8.3 分层采样和体渲染

[式 (10)](#eq-10) 和 [式 (5)](#eq-5)–[式 (7)](#eq-7)：

```python
NEAR, FAR = 1.0, 4.4

def stratified(n_rays, n, perturb=True, device="cpu"):
    """每条射线 n 个点：[NEAR, FAR] 等分成 n 段，每段里均匀随机取一个（测试时取中点）"""
    edges = torch.linspace(NEAR, FAR, n + 1, device=device)
    lo, hi = edges[:-1], edges[1:]
    u = (torch.rand(n_rays, n, device=device) if perturb
         else torch.full((n_rays, n), 0.5, device=device))
    return lo + (hi - lo) * u

def volume_render(sigma, rgb, t, white_bkgd=True):
    """sigma (R, N)、rgb (R, N, 3)、t (R, N) 已排序；第 i 段 [t_i, t_{i+1}]，最后一段到 FAR"""
    delta = torch.diff(t, dim=-1, append=torch.full_like(t[:, :1], FAR))
    tau = sigma * delta                                     # 每段的光学厚度 σ_i δ_i
    alpha = 1 - torch.exp(-tau)                             # 不透明度 α_i
    T = torch.exp(-(torch.cumsum(tau, -1) - tau))           # 透射率 T_i = exp(-Σ_{j<i} τ_j)
    w = T * alpha                                           # 权重 w_i，和 ≤ 1
    acc = w.sum(-1)                                         # 不透明度 A
    color = (w[..., None] * rgb).sum(-2)
    if white_bkgd:                                          # 没被挡住的光看到白色背景
        color = color + (1 - acc)[:, None]
    depth = (w * t).sum(-1) + (1 - acc) * FAR               # 期望深度，背景按 FAR 算
    return color, depth, acc, w
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 5–9 行（`stratified`）**：`edges` 把 `[NEAR, FAR]` 均匀切出 `n + 1` 个端点，`lo, hi` 分别是每个子区间的左右端点；训练时（`perturb=True`）在每段内独立抽 $$u \sim \mathcal U[0, 1]$$ 实现 [式 (10)](#eq-10) 的分层采样，评测时取 `0.5` 即各段中点以保证结果确定。
- **第 13 行（`delta`）**：沿射线维用 `torch.diff` 计算相邻采样点间距 $$\delta_i = t_{i+1} - t_i$$，通过 `append=FAR` 把最后一段封口到远平面 `FAR`（与 [式 (4)](#eq-4) 的 $$[t_n, t_f]$$ 一致）。
- **第 14–15 行（`tau`, `alpha`）**：算出每段的光学厚度 $$\tau_i = \sigma_i\delta_i$$ 与不透明度 $$\alpha_i = 1 - e^{-\tau_i}$$，保证任意非负 $$\sigma_i$$ 和不等段长 $$\delta_i$$ 下均有 $$\alpha_i \in [0, 1)$$。
- **第 16 行（`T`）**：`torch.cumsum(tau, -1) - tau` 一步得到**不含当前段**的前缀和 $$\sum_{j<i}\tau_j$$，再取 `exp(-...)` 即透射率 $$T_i$$，既省去右移拼接，又避免 `cumprod(1 - alpha)` 在接近 0 时的数值下溢。
- **第 17–19 行（`w`, `acc`, `color`）**：按 [式 (6)](#eq-6) 计算每点权重 $$w_i = T_i\alpha_i$$、累计不透明度 $$A = \sum_i w_i$$，并对各点颜色加权求和得到前景颜色。
- **第 20–22 行（背景与深度）**：剩余透射率 $$T_{N+1} = 1 - A$$ 是穿透整个场景看到背景的概率；`white_bkgd=True` 时加上 $$(1 - A) \cdot (1, 1, 1)$$，期望深度 `depth` 按 [式 (7)](#eq-7) 把背景记在远平面 `FAR` 处。

</details>

`torch.cumsum(tau, -1) - tau` 是“不含自己的前缀和” $$\sum_{j<i} \tau_j$$，比先 `cumsum` 再右移一位少一次拼接。用累加再取指数和背景代码里的 `cumprod` 写法数学上相同；`cumprod` 写法在 $$1 - \alpha$$ 很接近 0 时可能下溢，nerf-pytorch 给每项加了 $$10^{-10}$$。

### 8.4 逆 CDF 采样

[式 (11)](#eq-11)：

```python
def sample_pdf(t, w, n, perturb=True):
    """按粗采样的权重 w (R, N) 在中点构成的区间上抽 n 个新位置"""
    mids = 0.5 * (t[:, 1:] + t[:, :-1])                                 # (R, N-1) 区间端点
    w = w[:, 1:-1] + 1e-5                                               # (R, N-2) 每个区间一个
    pdf = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[:, :1]), torch.cumsum(pdf, -1)], -1)   # (R, N-1)
    u = (torch.rand(len(t), n, device=t.device) if perturb
         else torch.linspace(0, 1, n, device=t.device).expand(len(t), n))
    u = u.contiguous()
    idx = torch.searchsorted(cdf, u, right=True).clamp(1, cdf.shape[-1] - 1)   # u 落在哪个区间
    c0, c1 = cdf.gather(-1, idx - 1), cdf.gather(-1, idx)
    b0, b1 = mids.gather(-1, idx - 1), mids.gather(-1, idx)
    frac = (u - c0) / (c1 - c0).clamp(min=1e-8)                         # 区间内线性插值
    return b0 + frac * (b1 - b0)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–4 行**：用相邻粗采样点的中点 `mids`（共 $$N - 1$$ 个点）围出 $$N - 2$$ 个完整区间，去掉首尾两个半区间的权重 `w[:, 1:-1]`，并加 `1e-5` 防止全零权重除零，同时给低权重区域保留极小采样概率。
- **第 5–6 行**：将权重归一化为离散概率 `pdf`，再用 `cumsum` 并在最左侧拼 0 得到分段线性 CDF（共 $$N - 1$$ 个节点，与 `mids` 一一对应，满足 $$F_0 = 0, F_{N-2} = 1$$）。
- **第 7–9 行**：训练时抽均匀随机数 $$u \sim \mathcal U[0, 1]$$，评测时在 $$[0, 1]$$ 上等间距取点；`u.contiguous()` 确保内存连续，避免 `torch.searchsorted` 在 `expand` 视图上触发性能警告或报错。
- **第 10 行**：`searchsorted(cdf, u, right=True)` 用二分查找定位第一个严格大于 $$u$$ 的下标 $$k$$（即 $$F_{k-1} \le u < F_k$$），`clamp(1, N-2)` 兜底处理 $$u = 0$$ 或 $$u = 1$$ 的边界情况。
- **第 11–14 行**：用 `gather` 取出对应区间的 CDF 端点 $$(F_{k-1}, F_k)$$ 与位置端点 $$(b_{k-1}, b_k)$$，按 [式 (11)](#eq-11) 做区间内线性插值；分母 `clamp(min=1e-8)` 防止零宽概率台阶导致 `NaN`。

</details>

`searchsorted(..., right=True)` 返回第一个大于 $$u$$ 的 CDF 下标 $$k$$，于是 $$F_{k-1} \le u < F_k$$。`clamp` 处理 $$u$$ 恰好等于 0 或 1 的边界。

### 8.5 渲染器和训练循环

粗、细两个网络和[第 6.2 节](#62-粗到细逆-cdf-采样)的四个步骤。`hier=False` 时只用一个网络、做 $$2N_c + N_f$$ 个点的分层采样，每条射线查询网络的次数和完整模型相同，这是原论文表 2 “No Hierarchical”（无粗到细采样）一行的做法（它用 256 个点）：

```python
class Renderer(nn.Module):
    def __init__(self, pe=True, viewdir=True, hier=True, net=None,
                 L=(10, 4), n_c=64, n_f=128):
        super().__init__()
        net = net or {}
        L = L if pe else (0, 0)
        self.hier, self.n_c, self.n_f = hier, n_c, n_f
        self.coarse = NeRF(*L, use_viewdir=viewdir, **net)
        self.fine = NeRF(*L, use_viewdir=viewdir, **net) if hier else None

    def query(self, net, o, d, t):
        x = o[:, None] + t[..., None] * d[:, None]            # (R, N, 3) 射线上的点
        return net(x, d[:, None].expand_as(x))

    def forward(self, o, d, perturb=True):
        R = len(o)
        if not self.hier:   # 一个网络，查询次数和粗 + 细相同：2 N_c + N_f
            t = stratified(R, 2 * self.n_c + self.n_f, perturb, o.device)
            return {"fine": volume_render(*self.query(self.coarse, o, d, t), t)}
        t_c = stratified(R, self.n_c, perturb, o.device)
        out_c = volume_render(*self.query(self.coarse, o, d, t_c), t_c)
        t_f = sample_pdf(t_c, out_c[3].detach(), self.n_f, perturb)   # 不向采样位置传梯度
        t, _ = torch.sort(torch.cat([t_c, t_f], -1), -1)
        out_f = volume_render(*self.query(self.fine, o, d, t), t)
        return {"coarse": out_c, "fine": out_f}
```

训练循环（[式 (12)](#eq-12)，用均值代替求和，只差一个常数倍）：

```python
rays = [pixel_rays(K, c, W, H) for c in tr["poses"]]          # 三维基础篇第 6.4 节
O = torch.stack([r[0] for r in rays]).reshape(-1, 3).float().to(device)   # 所有训练射线
D = torch.stack([r[1] for r in rays]).reshape(-1, 3).float().to(device)
C = tr["images"].reshape(-1, 3).to(device)                    # 它们的像素颜色
model = build(config, preset).to(device)
opt = torch.optim.Adam(model.parameters(), lr=lr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))  # 衰减到 lr/10
for step in range(1, steps + 1):
    idx = torch.randint(len(O), (B,), device=device)          # 从所有照片的所有像素里随机取
    out = model(O[idx], D[idx])
    loss = ((out["fine"][0] - C[idx]) ** 2).mean()
    if "coarse" in out:
        loss = loss + ((out["coarse"][0] - C[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
```

测试时逐块渲染整张图（`render_image`），`perturb=False` 让分层采样取区间中点、逆 CDF 采样用等间距的 $$u$$，结果是确定的。

> **易错点**
>
> 1. **方向要归一化，而且要和 $$t$$ 的含义一致。** `pixel_rays` 返回单位方向，$$t$$ 是欧氏距离，`NEAR`、`FAR` 也要按距离给。
> 2. **最后一段的长度。** 用 $$10^{10}$$ 还是到 `FAR` 为止，会改变背景和不透明度的含义，和 `white_bkgd` 要配套。
> 3. **细采样要排序。** 粗、细两组点合并后必须排序，否则 `diff` 出来的段长有负数。
> 4. **粗网络的损失不能省。** 去掉它，粗网络得不到训练，权重没有意义，细采样就退化成乱采。

### 8.6 代码检查

`nerf_checks.py` 不做训练，只检查公式和代码是否一致，2 个 CPU 线程上不到 1 秒：

```python
# 1. 背景里的手算例子
nerf.FAR = 3.0
t = torch.tensor([[1.0, 1.5, 2.0, 2.5]])
sigma = torch.tensor([[0.0, 1.0, 4.0, 2.0]])
color, depth, acc, w = volume_render(sigma, rgb, t)
assert torch.allclose(w[0], torch.tensor([0.0, 0.3935, 0.5245, 0.0519]), atol=1e-4)

# 2. 均匀密度：T(t) = exp(-σ (t - t_n))、A = 1 - exp(-σ (t_f - t_n))，对任意采样位置都成立
nerf.FAR = 4.4
s0, L = 0.7, nerf.FAR - nerf.NEAR
for n in (4, 64):
    t = stratified(1000, n)                         # 随机、不等间距
    t[:, 0] = nerf.NEAR
    _, dep, acc, w = volume_render(torch.full_like(t, s0), torch.zeros(*t.shape, 3), t)
    T = 1 - (torch.cumsum(w, -1) - w)               # T_i = 1 - Σ_{j<i} w_j
    assert (T - torch.exp(-s0 * (t - nerf.NEAR))).abs().max() < 1e-5
    assert (acc - (1 - math.exp(-s0 * L))).abs().max() < 1e-5

# 3. 权重非负、和 ≤ 1，并且和逐层做 “over” 合成的结果相同
# 4. 逆 CDF 采样：已知的分段常数密度，抽 20 万个点，直方图和密度比较
# 5. 分层采样的点都在自己的区间里；位置编码的维数是 3 + 6L
# 6. 两种规模、四种设置都能构建并渲染 4 条射线，输出形状正确（只做一次前向）
```

输出：

```text
example {'w': [0.0, 0.3935, 0.5244, 0.0519], 'acc': 0.969803, 'depth': 1.859406, ...}
const_density_n4 {'T_err': 0.0, 'acc_err': 0.0, 'depth_err': 0.455081}
const_density_n64 {'T_err': 0.0, 'acc_err': 0.0, 'depth_err': 0.028427}
weights {'min': 0.0, 'max_sum': 0.994903, 'sum_vs_1_minus_T': 0.0, 'over_vs_render': 0.0}
inverse_cdf {'hist': [0.0, 0.0994, 0.1011, 0.599, 0.101, 0.0, 0.0, 0.0995, 0.0],
             'pdf': [0.0, 0.1, 0.1, 0.6, 0.1, 0.0, 0.0, 0.1, 0.0], 'max_diff': 0.001135}
params {'paper_one_network': 595844, 'gpu/full': 1191688, 'gpu/no_hier': 595844, ...}
all checks passed
```

几点说明：

- **第 1 项**和背景的手算结果一致。
- **第 2 项**说明，在密度分段为常数时，[式 (5)](#eq-5) 的透射率和不透明度是**精确**的，和采样点数、位置无关（只有 4 个点时误差也是 0）。期望深度则不精确：代码用每段的起点 $$t_i$$ 代表整段，均匀密度时的解析值是 $$t_n + (1 - e^{-\sigma(t_f - t_n)})/\sigma$$，4 个点时偏差 0.46，64 个点时 0.028，大致和段长成正比。表面附近的点越密，深度越准，这又是细采样的一个好处。
- **第 3 项**验证了 [第 4.4 节](#44-权重和-alpha-合成) 的两个结论：$$\sum w_i = 1 - T_{N+1}$$，以及一次算完所有点的 `volume_render` 和逐层的 over 合成完全相同。
- **第 4 项**：目标密度是 $$(0, 0.1, 0.1, 0.6, 0.1, 0, 0, 0.1, 0)$$，20 万个样本的直方图和它最大相差 0.0011，在抽样误差范围内（$$\sqrt{0.6 \times 0.4 / 200000} \approx 0.0011$$）。
- **第 6 项**数出了原论文规模的参数量：一个网络 595,844 个，完整模型（粗 + 细）1,191,688 个；“无粗到细采样”只有一个网络，参数少一半。

## 9. 实验

本节在一个合成场景上复现原论文表 2 的主要消融：去掉位置编码、去掉粗到细采样、去掉视角输入，各自有什么影响；再用一个二维图像拟合的小实验直接观察位置编码的作用。所有实验均在单张 NVIDIA A100-SXM4-80GB GPU 上运行完成（四个 3D 设置各 20,000 步共约 70 分钟，二维实验约 13 秒，单卡独占未共享）。

### 9.1 场景和设置

**场景**（`scene.py`）：在 $$[-1, 1]^3$$ 内放一块 8×8 的黑白棋盘格底板、一个红色球、一个蓝色方块和一根细长的黄色柱子，白色背景。图像用精确的光线求交渲染，漫反射加一个 Blinn-Phong 高光，高光只在球上，位置随视角移动，用来检验视角输入的作用。每张图同时记下真实的深度（射线到第一个交点的距离），用来评价学到的几何。

| 项 | 设置 |
|---|---|
| 相机 | 在半径 2.7 的球面上随机取方位角和 15°–65° 的仰角，看向场景中心，水平视场角 40° |
| 图像 | 100×100；训练 100 张，测试 8 张（另一组随机视角） |
| 射线范围 | $$t_n = 1.0$$，$$t_f = 4.4$$（包住整个场景） |
| 网络 | 原论文结构：8 层 × 256，第 5 层后跳连，$$L = 10 / 4$$ |
| 采样 | $$N_c = 64$$，$$N_f = 128$$；“无粗到细采样”用一个网络、256 个分层采样点 |
| 训练 | 每步 2048 条射线，Adam，学习率 $$5\times10^{-4}$$ 指数衰减到 $$5\times10^{-5}$$，2 万步，单个种子 |
| 指标 | 8 个测试视角的平均 PSNR；打在物体上的像素的平均深度误差 $$\lvert \hat D - D\rvert$$ |

和原论文相比，图像小了 8 倍、训练步数少了约 10 倍、batch 小了一半，场景也简单得多。

**四个设置**（`nerf.py` 的 `CONFIGS`）：

| 设置 | 位置编码 | 视角输入 | 粗到细采样 | 对应原论文表 2 |
|---|---|---|---|---|
| `full` | $$L = 10 / 4$$ | 有 | 粗 64 + 细 128 | 第 9 行（完整模型） |
| `no_pe` | 无（直接输入 $$x, d$$） | 有 | 粗 64 + 细 128 | 第 2 行 |
| `no_hier` | $$L = 10 / 4$$ | 有 | 无，256 个分层采样点 | 第 4 行 |
| `no_viewdir` | $$L = 10$$ | 无 | 粗 64 + 细 128 | 第 3 行 |

### 9.2 预期

下面是根据前面的分析和原论文的结果做的预期，不是实验结果：

- **`no_pe` 应该明显最差。** 频谱偏置（[第 5.1 节](#51-mlp-学不到高频)）会让棋盘格的格子边界和细柱子变模糊，深度图上的物体边缘也会变圆。原论文里去掉位置编码让 PSNR 从 31.01 降到 28.77。
- **`no_viewdir` 主要影响球上的高光。** 没有方向输入，同一点在所有视角下颜色相同，网络只能把高光“平均”成一块固定的亮斑，或者用密度伪造（在表面前面放半透明的亮色）。原论文里这一项影响很大（降到 27.66），因为它的场景有大量反光材质；本文的场景只有球上一小块高光，PSNR 的差别预计会小得多，要看渲染图上的高光区域。
- **`no_hier` 的差别取决于场景。** 同样的查询次数下，均匀采样在表面附近的点少，薄的结构（底板只有 0.04 厚，粗采样的段长约 0.05）容易被跳过或变模糊。原论文里这一项的影响最小（降到 30.06）。另一方面 `no_hier` 只有一个网络、参数少一半，这两个因素混在一起，不能只归因于采样。
- **深度误差**应该和 PSNR 的排序大致一致，`no_pe` 的深度误差集中在物体边缘。

### 9.3 渲染结果

| 设置 | 测试 PSNR（8 视角） | 平均深度误差 | 参数量 | 训练时间（2 万步） | 每步耗时 |
|---|---:|---:|---:|---:|---:|
| `full`（完整模型） | **31.24 dB** | 0.019 | 1,191,688 | 1086 s | 54.3 ms |
| `no_pe`（无位置编码） | 23.81 dB | 0.039 | 1,124,104 | 1072 s | 53.6 ms |
| `no_hier`（无粗到细采样） | 28.18 dB | 0.020 | 595,844 | 1021 s | 51.0 ms |
| `no_viewdir`（无视角输入） | 30.66 dB | 0.016 | 1,184,776 | 1009 s | 50.5 ms |

![NeRF 四个设置的渲染图与深度图对比](/deep-learning/assets/nerf/renders.png)

*图 9.1：两个测试视角下的真实图像（Ground truth）与四个消融设置（Full model、No pos. enc.、No hier. samp.、No view dir.）的颜色渲染（RGB）及深度图（Depth）。*

![NeRF 四个设置的测试 PSNR 训练曲线](/deep-learning/assets/nerf/curves.png)

*图 9.2：四个设置在 20,000 步训练过程中测试 PSNR（2 个验证视角）的变化曲线。*

实测结果和第 9.2 节的预期高度一致：

- **`no_pe` 掉幅最大（−7.43 dB），深度误差翻倍（0.039 vs 0.019）**：渲染图里棋盘格边缘、蓝方块棱边和细黄柱明显发糊，深度图边界也变得圆钝，直接印证了频谱偏置。
- **`no_hier` 次之（−3.06 dB）**：虽然总采样次数都是 256 次（均匀采样 vs 粗 64 + 细 128），但均匀采样把大量查询浪费在空气里，棋盘格和物体边界锐度不如完整模型（同时也叠加了单网络参数少一半的因素）。
- **`no_viewdir` 仅差 0.58 dB**：在这个以漫反射为主的简单场景里，去掉视角输入主要影响红球上的高光位置与亮度，深度误差甚至略低（0.016），说明单凭几何与漫反射已能撑起大部分像素。

另附本机 CPU 冒烟记录：用 `--preset cpu`（48×48、4 层 × 128、3000 步）在 4 个 CPU 线程上跑完约 191 秒、测试 PSNR 24.50 dB，规模与上表不同，仅作代码收敛验证。

### 9.4 一条射线上的权重

![一条打在球面上的测试射线的粗细网络权重分布](/deep-learning/assets/nerf/ray_weights.png)

*图 9.3：一条击中球面的测试射线（真实表面 `True surface t = 2.42`）上，上方为粗网络 64 个均匀样本的权重（Coarse network weights）及逆 CDF 采到的 128 个细采样位置（128 fine sample locations，红竖线），下方为细网络在全部 192 个样本上的权重分布（Fine network weights）。*

可以看到，粗网络在真实表面 $$t = 2.42$$ 附近给出了一个较宽的蓝柱峰，逆 CDF 把几乎全部 128 个细采样点自动聚拢到了 $$t \in [2.42, 2.55]$$ 这一窄区间内；细网络据此在表面处收敛出一个极尖锐的权重峰，几乎把全部积分质量压在真实表面上。

### 9.5 位置编码的二维实验

为了单独观察位置编码，做一个更简单的任务：用 MLP 拟合一张 96×96 的场景渲染图，输入像素坐标 $$(u, v) \in [-1, 1]^2$$，输出 RGB。**只用隔行隔列的像素（48×48）训练，在其余像素上测试**，测试像素上的误差衡量网络在训练点之间插值得好不好。网络是 3 个隐藏层、宽 128 的 MLP，全 batch 训练 1500 步，$$L$$ 取 0、2、4、6、8、10（A100 上全部 6 组共耗时约 13 秒）。

| 频率个数 $$L$$ | 训练像素 PSNR | 留出像素 PSNR | 现象 |
|---:|---:|---:|---|
| 0（无编码） | 17.7 dB | 16.9 dB | 频谱偏置：整体模糊 |
| 2 | 29.4 dB | **19.0 dB** | 留出泛化最佳区间 |
| 4 | 40.4 dB | 18.2 dB | 接近奈奎斯特上限（$$2^4 = 16 \lesssim 24$$） |
| 6 | 43.9 dB | 13.5 dB | 训练继续涨，留出出现高频网格伪影 |
| 8 | 46.5 dB | 11.9 dB | 严重过拟合训练点 |
| 10 | **48.7 dB** | 11.8 dB | 训练几乎无损，留出崩到高频条纹 |

![二维图像拟合中不同位置编码频率 L 的对比](/deep-learning/assets/nerf/pe_fit.png)

*图 9.4：目标图像（Target image）与 $$L = 0, 4, 6, 10$$ 拟合结果对比，以及右图训练像素（Train pixels）与留出像素（Held-out pixels）的 PSNR 随频率个数 $$L$$ 的变化。*

实测曲线清晰印证了[第 5.3 节](#53-l-怎样选)的采样定理直觉：训练像素间距为 $$2/48$$，能唯一约束的最高频率约在 $$k \lesssim 4$$；超过这个阈值后，训练 PSNR 一路冲到 48.7 dB，留出 PSNR 却从 19.0 dB 跌到 11.8 dB，画面在未见像素间出现明显的棋盘状高频振铃。

### 9.6 局限

- 场景很简单：只有几何形状和一块高光，没有复杂的材质、透明物体和细小的结构，各组件之间的差距会比真实场景小，而且可能改变排序（尤其是视角输入）。
- 每个设置只跑一个种子，没有估计种子带来的波动；结果出来后，差距小于约 0.3 dB 的比较不应下结论。
- 分辨率和训练步数都远小于原论文，绝对的 PSNR 数值不能和论文比较，只能看组内的相对差别。

## 10. 后续发展

NeRF 证明了“可微体渲染 + 一个连续场 + 只用照片监督”这条路可行，之后几年的工作大多保留体渲染，改进场的表示和采样方式。

### 10.1 抗锯齿：mip-NeRF

NeRF 每个像素只发一条无限细的射线，但一个像素在场景里覆盖的是一个圆锥。训练和测试的分辨率不同、或者相机远近变化大时，同一个点在不同照片里覆盖的区域大小不同，NeRF 无法区分，结果是近处模糊、远处锯齿。mip-NeRF [[5]](#ref-5) 把射线换成圆锥，把每一段圆锥台近似成一个三维高斯，并推导出位置编码在这个高斯上的期望（**积分位置编码**）：高频分量在大的区域上被平均掉，自动起到低通滤波的作用。它在 NeRF 的数据集上把平均误差降低了 17%，在多尺度版本上降低了 60%，而且只用一个网络（粗、细两次查询共用参数）[[5]](#ref-5)。mip-NeRF 360 [[6]](#ref-6) 进一步处理了相机环绕一圈拍摄的无界场景（[第 7.3 节](#73-实际问题)的空间压缩）。

### 10.2 加速：显式网格和哈希编码

NeRF 慢的根本原因是每次查询都要过一个 8 层 256 宽的 MLP，每个像素要查几百次。后续工作把大部分“记忆”从 MLP 挪到显式的数据结构里，查表、插值比矩阵乘法便宜得多：

- **Plenoxels** [[8]](#ref-8) 干脆不用神经网络（见[Triplane 篇第 3.3 节](/deep-learning/triplane/#33-plenoxels没有神经网络的辐射场)）：场景存成稀疏的三维体素网格，每个体素存一个密度和一组球谐系数（表示随方向变化的颜色），渲染时对射线上的点做三线性插值，再用同样的体渲染公式。在单张 GPU 上一个有界场景约 11 分钟就能优化完，比 NeRF 快两个数量级以上，质量相当。
- **Instant-NGP** [[7]](#ref-7) 用**多分辨率哈希编码**（见[Triplane 篇第 4 节](/deep-learning/triplane/#4-多分辨率哈希编码instant-ngp)）代替位置编码：在多个分辨率的网格上，每个网格顶点的可训练特征向量存在一张固定大小的哈希表里，查询时在每个分辨率上插值出一个特征，拼起来输入一个很小的 MLP。配合 CUDA 实现，NeRF 的训练从一两天缩短到几秒到几分钟，渲染 1920×1080 只要几十毫秒。

这些方法都是本文的体渲染加上一个不同的场表示。[Triplane 篇](/deep-learning/triplane/)专门讲体素、哈希网格和 Triplane 这类显式与混合表示。

### 10.3 NeRF 的弱点和 3D Gaussian Splatting

即使加速到分钟级，体渲染这一类方法仍然有一个结构上的代价：渲染每个像素都要沿射线逐点采样，大部分采样点落在空气里，计算量和“射线数 × 每条射线的点数”成正比，难以在高分辨率下做到实时。几何也是隐式的，藏在密度场里，要编辑、要导出网格都不方便。

3D Gaussian Splatting [[11]](#ref-11) 换了一个思路：场景直接用几百万个三维高斯表示，每个高斯有位置、形状（旋转和缩放）、不透明度和颜色。渲染时不再沿射线采样，而是把每个高斯投影（splat）到图像上，按深度排序后用 [式 (6)](#eq-6) 做 alpha 合成。只有真正有东西的地方才有高斯，空气不花任何计算，投影和排序又非常适合 GPU 的光栅化流水线，在 1080p 下可以做到每秒 30 帧以上的实时渲染，质量和 mip-NeRF 360 相当 [[11]](#ref-11)。它保留了 NeRF 的两样东西：可微渲染加照片监督的训练方式，以及本文[第 4 节](#4-体渲染)的合成公式。下一篇 [3D Gaussian Splatting 篇](/deep-learning/3dgs/)会详细讲它。

## 11. 总结

| 环节 | 做法 | 要点 |
|---|---|---|
| 场景表示 | MLP $$F_\Theta(x, d) = (\sigma, c)$$ | 密度只看位置，保证多视角一致；颜色看方向，表示高光 |
| 网络 | 8 层 × 256，第 5 层后拼接输入；方向在最后 128 维层接入 | 一个网络约 60 万参数，粗 + 细共约 5 MB |
| 透射率 | $$\mathrm dT/\mathrm dt = -\sigma T$$，$$T = e^{-\int\sigma}$$ | 光没被挡住的概率，按指数衰减 |
| 体渲染 | $$\hat C = \sum T_i \alpha_i c_i + T_{N+1} c_{\text{bg}}$$，$$\alpha_i = 1 - e^{-\sigma_i\delta_i}$$ | 分段常数时精确；就是从前往后的 alpha 合成 |
| 权重 | $$w_i = T_i\alpha_i$$，$$\sum w_i = 1 - T_{N+1}$$ | 同一组权重给出颜色、深度、不透明度，也是细采样的分布 |
| 位置编码 | $$\gamma(p) = (\sin 2^k\pi p, \cos 2^k\pi p)_{k<L}$$ | 克服频谱偏置；$$L$$ 和数据的最高频率匹配（10 / 4） |
| 采样 | 分层随机采样 $$N_c$$ 个，再按粗网络权重逆 CDF 采样 $$N_f$$ 个 | 学到连续的场；点集中在表面，段长不等也成立 |
| 训练 | 跨照片随机取射线，粗、细两次渲染的 MSE 之和 | 一个场景训练 1–2 天（V100），渲染一张图约 30 秒 |
| 后续 | mip-NeRF 抗锯齿；Plenoxels、Instant-NGP 用显式网格加速；3DGS 改用高斯和光栅化 | 都保留了体渲染 / alpha 合成公式 |

## 12. 自检

1. NeRF 的网络输入和输出各是什么？为什么密度只依赖位置、颜色还依赖方向？
2. 写出透射率满足的微分方程并求解。$$T(t)$$ 的物理含义是什么？
3. 从连续的渲染积分出发，假设每段内密度和颜色不变，推导 $$\alpha_i = 1 - e^{-\sigma_i\delta_i}$$ 和离散公式。唯一的近似在哪里？
4. 证明 $$\sum_i w_i = 1 - T_{N+1}$$。为什么权重之和不超过 1？剩下的部分去了哪里？
5. 说明 NeRF 的离散体渲染和图形学的 “over” alpha 合成是同一个公式。3D Gaussian Splatting 的合成公式和它有什么相同、什么不同？
6. 背景的数值例子里，红色表面的密度最大，为什么它的权重只有 0.524？如果把蓝雾的密度改成 0，像素颜色会怎样变？
7. 为什么要在密度上用 $$1 - e^{-\sigma\delta}$$，而不是让网络直接输出每段的 $$\alpha$$？
8. 什么是频谱偏置？位置编码为什么能缓解它？$$L$$ 是不是越大越好？
9. NeRF 的位置编码和 Transformer 的正弦位置编码有什么异同？
10. 分层采样比等间距采样好在哪里？
11. 粗到细采样的四个步骤是什么？为什么粗网络的损失不能去掉？为什么细采样点要 `detach`？
12. 训练时为什么从所有照片的所有像素里随机取射线？真实场景的背景怎样处理？

<details markdown="1">
<summary>参考答案</summary>

1. 输入是位置 $$x$$（3 维）和观察方向 $$d$$（单位向量），都先经过位置编码；输出是密度 $$\sigma \ge 0$$ 和颜色 $$c \in [0, 1]^3$$。密度是场景本身的性质，如果它依赖方向，网络可以为每个视角编一份不同的几何，训练视角拟合得好、新视角很差；颜色依赖方向是为了表示高光等非朗伯效果。
2. $$\mathrm dT/\mathrm dt = -\sigma(r(t))\,T(t)$$，$$T(t_n) = 1$$，解为 $$T(t) = \exp(-\int_{t_n}^t \sigma\,\mathrm ds)$$。它是光从 $$t_n$$ 走到 $$t$$ 一直没被挡住的概率。
3. 第 $$i$$ 段内 $$T(t) = T_i e^{-\sigma_i(t - t_i)}$$，贡献 $$\int_{t_i}^{t_{i+1}} T_i e^{-\sigma_i(t-t_i)}\sigma_i c_i\,\mathrm dt = T_i(1 - e^{-\sigma_i\delta_i})c_i$$，求和得到 $$\hat C = \sum T_i\alpha_i c_i$$，其中 $$T_i = \exp(-\sum_{j<i}\sigma_j\delta_j)$$。唯一的近似是“每段内为常数”，在这个假设下积分是精确的。
4. $$T_{i+1} = T_i(1 - \alpha_i) = T_i - w_i$$，所以 $$w_i = T_i - T_{i+1}$$，求和得 $$T_1 - T_{N+1} = 1 - T_{N+1}$$。每个 $$w_i$$ 是射线在第 $$i$$ 段第一次被挡住的概率，这些事件互斥，总和不超过 1；剩下的 $$T_{N+1}$$ 是穿过所有段、看到背景的概率。
5. over 运算 $$\alpha_1 c_1 + (1 - \alpha_1)C_{\text{后}}$$ 从前往后展开，得到 $$\sum_i \prod_{j<i}(1-\alpha_j)\,\alpha_i c_i$$，正是 [式 (5)](#eq-5)。3DGS 用同一个合成公式，区别是 $$\alpha$$ 的来源：NeRF 由采样点的密度和段长算出，3DGS 由投影到图像上的二维高斯在像素处的取值乘以学到的不透明度得到，而且合成的是按深度排序的高斯而不是射线上的采样点。
6. 它前面的蓝雾 $$\alpha_2 = 0.393$$，透射率只剩 $$T_3 = 0.607$$，所以 $$w_3 = 0.607 \times 0.865 = 0.524$$。蓝雾密度为 0 时 $$T_3 = 1$$，$$w_3 = 0.865$$，$$w_4 = 0.135 \times 0.632 = 0.085$$，背景 $$e^{-3} = 0.050$$，颜色约 $$(0.837, 0.205, 0.154)$$，变成更纯的红色。
7. 密度是“每单位长度”的量，$$1 - e^{-\sigma\delta}$$ 自动按段长换算：段长不等（细采样）时公式仍然正确，同一点在不同采样方式下给出一致的结果。直接输出 $$\alpha$$ 就和具体的采样间隔绑在一起了，而且没有连续积分的含义。
8. 用梯度下降训练的网络先学低频、难学高频，直接输入坐标时细节学不出来。位置编码把坐标映射到一组高频的正弦函数上，坐标空间里的高频函数在编码后的特征空间里变得容易表示（Tancik 等人用 NTK 证明它把核变成带宽可调的平稳核）。$$L$$ 不是越大越好：超过数据里实际存在的最高频率后不再有收益，还可能在训练视角之间产生高频伪影；原论文 $$L = 15$$ 并不比 $$L = 10$$ 好。
9. 都用一组按几何级数变化的频率的 sin 和 cos。Transformer 编码离散的 token 序号，目的是让注意力知道顺序，加到词向量上；NeRF 编码连续坐标，目的是让 MLP 能表示高频函数，作为网络的输入。
10. 等间距采样时网络永远只在固定的几个距离上被查询，场景被离散成固定的切片，分辨率受限；分层采样每步在每个区间里随机取点，整个训练中网络在所有连续位置上都被查询过，学到的是连续的场，同时每个区间都有点，比完全随机采样方差小。
11. 分层采样 $$N_c$$ 个点、查询粗网络得到权重；归一化成分段常数的分布；逆 CDF 采样 $$N_f$$ 个新点；在全部 $$N_c + N_f$$ 个点上查询细网络并渲染。粗网络的权重决定细采样的位置，只有用它自己的渲染损失训练，权重才能指出表面在哪里。`detach` 让粗网络不通过“采样位置”接收梯度，只为渲染好自己的颜色而训练，也避免对一个不可导的离散查找求导。
12. 跨照片随机取射线让每个 batch 覆盖很多视角，梯度更稳定，避免一段时间里只拟合一张照片。真实场景没有干净的背景：面向前方拍摄的场景用 NDC，把深度映射到有限范围、按视差采样；环绕拍摄的无界场景用 mip-NeRF 360 的空间压缩。

</details>

## 13. 要点回顾

- NeRF 用一个 MLP 表示场景：$$F_\Theta(x, d) = (\sigma, c)$$。密度只依赖位置（多视角一致），颜色还依赖方向（高光）。
- 透射率满足 $$\mathrm dT/\mathrm dt = -\sigma T$$，解为 $$T = e^{-\int\sigma}$$；像素颜色是“第一次被挡住的位置”的颜色的期望，加上看到背景的部分。
- 假设每段内密度和颜色不变，积分可以精确算出：$$\alpha_i = 1 - e^{-\sigma_i\delta_i}$$，$$T_i = \prod_{j<i}(1-\alpha_j)$$，$$w_i = T_i\alpha_i$$，$$\hat C = \sum w_i c_i + T_{N+1}c_{\text{bg}}$$。
- 这个公式就是从前往后的 alpha 合成；同一组权重给出深度和不透明度，也是细采样的分布。3D Gaussian Splatting 用同一个合成公式。
- MLP 有频谱偏置，直接输入坐标学不到细节；位置编码 $$\gamma(p) = (\sin 2^k\pi p, \cos 2^k\pi p)$$ 解决这个问题，$$L$$ 要和数据的最高频率匹配（原论文 10 和 4）。
- 分层随机采样让网络学到连续的场；粗网络的权重当分布，逆 CDF 采样把细采样点集中到表面附近，查询次数相同时效果更好。
- 训练：每个场景一个网络，跨照片随机取射线，损失是粗、细两次渲染的 MSE 之和。慢（训练 1–2 天，渲染每张约 30 秒）是 NeRF 最大的问题，后续工作用显式网格、哈希编码、三维高斯来解决。
- **易错点**：射线方向是否归一化决定了 $$t$$ 是距离还是深度，`NEAR`、`FAR` 要按同一种含义给；最后一段的长度和背景处理要配套；粗、细采样点合并后要排序；粗网络的损失不能省；位置编码的 $$L$$ 不是越大越好；期望深度在物体边缘会给出介于前景和背景之间、实际不存在的值。
