---
date: 2026-12-01 06:22:00 -0800
updated: 2026-12-08 14:30:00 -0800
tags: [3DGS, 3D]
keywords: >-
  3D Gaussian Splatting, 3DGS, Gaussian splatting, point-based rendering, splatting, EWA splatting, EWA volume splatting, surface splatting, anisotropic Gaussian, covariance matrix, positive semi-definite, rotation and scaling, quaternion, log scale, opacity, sigmoid, spherical harmonics, view-dependent color, projection, Jacobian, local affine approximation, 2D covariance, low-pass filter, conic, alpha blending, front-to-back compositing, early termination, tile-based rasterization, radix sort, CUDA, backward pass, transmittance, structure from motion, COLMAP, SfM initialization, random initialization, L1 loss, D-SSIM, SSIM, adaptive density control, densification, clone, split, pruning, opacity reset, view-space positional gradient, learning rate schedule, diff-gaussian-rasterization, gsplat, Mip-Splatting, 2D Gaussian Splatting, Compact 3DGS, LightGaussian, vector quantization, dynamic 3D Gaussians, 4D Gaussian Splatting, Gaussian avatars, GaussianAvatars, FLAME, SMPL, linear blend skinning, HUGS, DreamGaussian, LGM, NeRF, PyTorch.
summary: >-
  3D Gaussian Splatting 用几十万到几百万个三维高斯表示一个场景：每个高斯有位置、形状（旋转和缩放）、不透明度和用球谐函数表示的颜色。渲染时把每个高斯投影成图像上的一个二维高斯，按深度排序后做和 NeRF 相同的 alpha 合成；整个过程可微，又能交给 GPU 按 16×16 的图块并行光栅化，在 1080p 下实时渲染。本文完整推导协方差的参数化、投影的局部线性化（EWA splatting）、排序混合和反向传播、自适应密度控制，用纯 PyTorch 写一个可微的小光栅化器并做数值检查，在 NeRF 篇的合成场景上设计了四组对照实验，最后介绍抗锯齿、2DGS、压缩、动态场景、高斯数字人和生成等后续工作。
layout: note
title: "3D Gaussian Splatting：用三维高斯实时渲染辐射场"
description: "3D Gaussian Splatting from scratch: anisotropic 3D Gaussians with Sigma = R S S^T R^T (quaternion and log-scale), sigmoid opacity and spherical-harmonics colour; projection to 2D Gaussians by the local affine approximation of perspective (EWA splatting, J W Sigma W^T J^T, the 0.3 low-pass); depth-sorted front-to-back alpha blending and its relation to NeRF volume rendering; tile-based rasterization with radix sort and the back-to-front backward pass; SfM initialization, L1 + D-SSIM, adaptive density control (clone, split, prune, opacity reset); a differentiable PyTorch rasterizer with numerical checks, an ablation design on the NeRF post's synthetic scene, and follow-ups (Mip-Splatting, 2DGS, compression, dynamic and 4D Gaussians, Gaussian avatars, DreamGaussian, LGM)."
---

<style>
.gs-fig{margin:1.4em 0}
.gs-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.gs-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.gs-fig svg .sm{font-size:11px;fill:#667085}
.gs-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#344054}
.gs-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.gs-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 3D Gaussian Splatting：用三维高斯实时渲染辐射场

[NeRF 篇](/deep-learning/nerf/)讲了怎样用一个 MLP 表示场景、用体渲染把它画成图像。NeRF 的质量很高，但训练要一两天，渲染一张图要几十秒：每个像素都要沿射线采样几百个点，每个点都要过一遍网络。2023 年的 3D Gaussian Splatting（下文常简称 3DGS）[[1]](#ref-1) 换了一种表示：场景就是一大堆**三维高斯**，每个高斯是空间中一个半透明的、可以拉长压扁的“椭球斑点”，带一个颜色。渲染时不再沿射线采样，而是把每个高斯直接“拍”到图像上（splat，泼溅），在每个像素上按深度从前往后做 alpha 合成。它用的混合公式和 NeRF 的离散体渲染完全相同，所以同样可以只用照片监督、用梯度下降训练；但它不查询任何网络，计算只花在真正有东西的地方，又可以交给 GPU 按图块并行光栅化。结果是在质量和当时最好的 Mip-NeRF 360 相当的同时，训练从两天缩短到四十分钟左右，在 1080p 分辨率下实时渲染（每秒 30 帧以上）[[1]](#ref-1)。

本文按“表示 → 投影 → 光栅化 → 优化”的顺序把 3DGS 的每一步推导清楚：协方差为什么写成 $$R S S^\top R^\top$$，三维高斯怎样经过透视投影变成二维高斯（EWA splatting 的局部线性化），排序后的 alpha 合成和 NeRF 有什么异同，按图块光栅化为什么快，求梯度时怎样只多存一个数就能从后往前算，以及让高斯数量自动增减的自适应密度控制。然后用纯 PyTorch 写一个可微的小光栅化器，做一组可以几秒跑完的数值检查，在 NeRF 篇的同一个合成场景上设计对照实验，最后介绍抗锯齿、2DGS、压缩、动态场景、高斯数字人和生成这几个方向的后续工作。

## 参考资料

本文主要参考 3DGS 原论文 [[1]](#ref-1) 和它的官方代码 [[4]](#ref-4)（训练参数和光栅化器的细节都按代码核对过），投影的推导参考 EWA splatting [[2]](#ref-2)，梯度的推导参考 gsplat 的数学补充 [[6]](#ref-6)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis. *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2308.04079](https://arxiv.org/abs/2308.04079)。第 4 节（可微的三维高斯）、第 5 节（优化和自适应密度控制）、第 6 节（分块光栅化）、第 7 节（实验和消融），附录 A–C（梯度、算法伪代码、排序和数值稳定性）。
- <a id="ref-2"></a>**[2] EWA splatting**：Matthias Zwicker, Hanspeter Pfister, Jeroen van Baar, Markus Gross. *EWA Volume Splatting*. IEEE Visualization 2001。三维高斯核经过透视投影的局部仿射近似变成二维高斯，以及屏幕空间的低通滤波，3DGS 的式 (5) 就来自这里。
- <a id="ref-3"></a>**[3] 表面 splatting**：Matthias Zwicker, Hanspeter Pfister, Jeroen van Baar, Markus Gross. *Surface Splatting*. SIGGRAPH 2001。用屏幕空间的二维高斯（“椭圆加权平均”，EWA）给点云做抗锯齿渲染，官方光栅化器计算像素上的高斯值时引用了它。
- <a id="ref-4"></a>**[4] 官方代码**：GRAPHDECO (Inria). [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)（训练）和 [graphdeco-inria/diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization)（CUDA 光栅化器）。本文的超参数取自 `arguments/__init__.py`、`train.py`、`scene/gaussian_model.py`，光栅化细节取自 `cuda_rasterizer/forward.cu`、`backward.cu`。
- <a id="ref-5"></a>**[5] gsplat**：Vickie Ye, Ruilong Li, Justin Kerr, Matias Turkulainen, Brent Yi, Zhuoyang Pan, Otto Seiskari, Jianbo Ye, Jeffrey Hu, Matthew Tancik, Angjoo Kanazawa. *gsplat: An Open-Source Library for Gaussian Splatting*. 2024. [arXiv:2409.06765](https://arxiv.org/abs/2409.06765)，[代码](https://github.com/nerfstudio-project/gsplat)。nerfstudio 团队的 CUDA 实现，本文实验的 GPU 后端。
- <a id="ref-6"></a>**[6] gsplat 的数学补充**：Vickie Ye, Angjoo Kanazawa. *Mathematical Supplement for the gsplat Library*. 2023. [arXiv:2312.02121](https://arxiv.org/abs/2312.02121)。投影、光栅化每一步的前向和反向公式。
- <a id="ref-7"></a>**[7] NeRF**：Ben Mildenhall et al. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. ECCV 2020. [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)。
- <a id="ref-8"></a>**[8] COLMAP**：Johannes L. Schönberger, Jan-Michael Frahm. *Structure-from-Motion Revisited*. CVPR 2016。3DGS 用它标定相机，并用它顺带得到的稀疏点云初始化高斯。
- <a id="ref-9"></a>**[9] Plenoxels**：Sara Fridovich-Keil, Alex Yu et al. *Plenoxels: Radiance Fields without Neural Networks*. CVPR 2022. [arXiv:2112.05131](https://arxiv.org/abs/2112.05131)。用球谐系数表示随视角变化的颜色，3DGS 沿用了这个做法和它的学习率调度。
- <a id="ref-10"></a>**[10] SSIM**：Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, Eero P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity*. IEEE Transactions on Image Processing, 2004。
- <a id="ref-11"></a>**[11] Mip-NeRF 360**：Jonathan T. Barron et al. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*. CVPR 2022. [arXiv:2111.12077](https://arxiv.org/abs/2111.12077)。3DGS 发表时质量最好的 NeRF，论文表 1 的主要比较对象。
- <a id="ref-12"></a>**[12] Mip-Splatting**：Zehao Yu, Anpei Chen, Binbin Huang, Torsten Sattler, Andreas Geiger. *Mip-Splatting: Alias-free 3D Gaussian Splatting*. CVPR 2024. [arXiv:2311.16493](https://arxiv.org/abs/2311.16493)。
- <a id="ref-13"></a>**[13] 2DGS**：Binbin Huang, Zehao Yu, Anpei Chen, Andreas Geiger, Shenghua Gao. *2D Gaussian Splatting for Geometrically Accurate Radiance Fields*. SIGGRAPH 2024. [arXiv:2403.17888](https://arxiv.org/abs/2403.17888)。
- <a id="ref-14"></a>**[14] Compact 3DGS**：Joo Chan Lee, Daniel Rho, Xiangyu Sun, Jong Hwan Ko, Eunbyung Park. *Compact 3D Gaussian Representation for Radiance Field*. CVPR 2024. [arXiv:2311.13681](https://arxiv.org/abs/2311.13681)。
- <a id="ref-15"></a>**[15] LightGaussian**：Zhiwen Fan, Kevin Wang, Kairun Wen, Zehao Zhu, Dejia Xu, Zhangyang Wang. *LightGaussian: Unbounded 3D Gaussian Compression with 15x Reduction and 200+ FPS*. NeurIPS 2024. [arXiv:2311.17245](https://arxiv.org/abs/2311.17245)。
- <a id="ref-16"></a>**[16] Dynamic 3D Gaussians**：Jonathon Luiten, Georgios Kopanas, Bastian Leibe, Deva Ramanan. *Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis*. 3DV 2024. [arXiv:2308.09713](https://arxiv.org/abs/2308.09713)。
- <a id="ref-17"></a>**[17] 4DGS**：Guanjun Wu, Taoran Yi, Jiemin Fang, Lingxi Xie, Xiaopeng Zhang, Wei Wei, Wenyu Liu, Qi Tian, Xinggang Wang. *4D Gaussian Splatting for Real-Time Dynamic Scene Rendering*. CVPR 2024. [arXiv:2310.08528](https://arxiv.org/abs/2310.08528)。
- <a id="ref-18"></a>**[18] GaussianAvatars**：Shenhan Qian, Tobias Kirschstein, Liam Schoneveld, Davide Davoli, Simon Giebenhain, Matthias Nießner. *GaussianAvatars: Photorealistic Head Avatars with Rigged 3D Gaussians*. CVPR 2024. [arXiv:2312.02069](https://arxiv.org/abs/2312.02069)。
- <a id="ref-19"></a>**[19] HUGS**：Muhammed Kocabas, Jen-Hao Rick Chang, James Gabriel, Oncel Tuzel, Anurag Ranjan. *HUGS: Human Gaussian Splats*. CVPR 2024. [arXiv:2311.17910](https://arxiv.org/abs/2311.17910)。
- <a id="ref-20"></a>**[20] DreamGaussian**：Jiaxiang Tang, Jiawei Ren, Hang Zhou, Ziwei Liu, Gang Zeng. *DreamGaussian: Generative Gaussian Splatting for Efficient 3D Content Creation*. ICLR 2024. [arXiv:2309.16653](https://arxiv.org/abs/2309.16653)。
- <a id="ref-21"></a>**[21] LGM**：Jiaxiang Tang, Zhaoxi Chen, Xiaokang Chen, Tengfei Wang, Gang Zeng, Ziwei Liu. *LGM: Large Multi-View Gaussian Model for High-Resolution 3D Content Creation*. ECCV 2024. [arXiv:2402.05054](https://arxiv.org/abs/2402.05054)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | NeRF 慢在哪里；点云和 splatting；显式、可微、能光栅化的表示，以及整个流程 |
| [2](#2-符号约定) | 符号约定 | 公式符号和代码变量对照；和全站记号、论文记号的对应 |
| [3](#3-三维高斯的参数化) | 三维高斯的参数化 | $$\Sigma = RSS^\top R^\top$$ 保证半正定；四元数加对数尺度；sigmoid 不透明度；球谐颜色，每个高斯 59 个数 |
| [4](#4-投影从三维高斯到二维高斯) | 投影 | 世界到相机；透视投影在高斯中心处线性化；$$\Sigma' = JW\Sigma W^\top J^\top$$；加 $$0.3I$$ 的低通滤波；像素上的值和 3σ 半径 |
| [5](#5-光栅化) | 光栅化 | 按深度排序、从前往后 alpha 合成、提前终止；16×16 分块和基数排序；从后往前恢复透射率的反向传播 |
| [6](#6-优化) | 优化 | SfM 点云初始化；L1 + D-SSIM；按视图空间梯度克隆或分裂、剪枝、不透明度重置；分组学习率 |
| [7](#7-实现) | 实现 | 纯 PyTorch 的可微光栅化器、密度控制和训练循环；官方 CUDA 光栅化器和 gsplat；代码检查 |
| [8](#8-实验) | 实验 | NeRF 篇的合成场景上：有无密度控制、球谐 0 阶和 3 阶、随机和点云初始化，以及和 NeRF 比较 |
| [9](#9-后续发展) | 后续发展 | Mip-Splatting、2DGS、压缩、动态和 4D 高斯、高斯数字人、生成 |
| [10–12](#10-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **体渲染和 alpha 合成**：沿射线把一串半透明的“层”从前往后叠加，像素颜色 $$\sum_i T_i\alpha_i c_i$$，透射率 $$T_i = \prod_{j<i}(1-\alpha_j)$$。推导见 [NeRF 篇第 4 节](/deep-learning/nerf/#4-体渲染)，特别是[第 4.4 节](/deep-learning/nerf/#44-权重和-alpha-合成)的权重和 alpha 合成、[第 4.6 节](/deep-learning/nerf/#46-梯度)的梯度。本文直接使用这些结论，不再重讲。
- **旋转、四元数和相机**：旋转矩阵、单位四元数 $$q = (w, x, y, z)$$ 和它到旋转矩阵的公式见[三维基础篇第 4.3 节](/deep-learning/3d-basics/#43-四元数)；相机内参 $$K$$、世界到相机的外参 $$T_{\text{w2c}}$$ 和投影公式见[第 6.1–6.3 节](/deep-learning/3d-basics/#63-完整的投影)。本文沿用那里的 [OpenCV 相机约定](/deep-learning/3d-basics/#65-坐标约定opencv-和-opengl)（x 向右、y 向下、z 向前）和像素中心在 $$i + 0.5$$ 的约定。
- **多元高斯分布和协方差**：均值、协方差矩阵的含义见[数学基础第 4.2 节](/deep-learning/math-foundation/#42-方差和协方差)和[第 5.1 节](/deep-learning/math-foundation/#51-定义)。本文用到一条性质：随机向量 $$X$$ 的协方差是 $$\Sigma$$ 时，$$AX + b$$ 的协方差是 $$A\Sigma A^\top$$。
- **Jacobian**：多元函数的一阶偏导矩阵，见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)。透视投影是非线性的，3DGS 用它在每个高斯中心处的 Jacobian 做局部线性近似（[第 4.2 节](#42-透视投影的局部线性化)）。

## 1. 背景

### 1.1 NeRF 慢在哪里

NeRF 渲染一个像素要沿射线取点、每个点查询一次 MLP。原论文每条射线在粗、细两个网络上共查询 256 次，每次都要过一个 8 层、256 宽的 MLP；一张 800×800 的图要查询网络约 1.6 亿次，渲染约 30 秒（[NeRF 篇第 7.2 节](/deep-learning/nerf/#72-随机射线-batch-和损失)）。这里有两个结构上的浪费：

1. **大部分采样点落在空气里。** 一条射线上真正决定颜色的只是表面附近很短的一段，但空的地方也要采样、也要过网络。粗到细的逆 CDF 采样（见[NeRF 篇第 6.2 节](/deep-learning/nerf/#62-粗到细逆-cdf-采样)）能把点集中到表面附近，却要先用一个粗网络找到表面，本身又是一轮查询。
2. **场景存在网络的权重里。** 每次查询都要做几层矩阵乘法，“这里有什么”不能直接读出来。Plenoxels、Instant-NGP 把大部分信息挪到显式的体素或哈希网格里（见[Triplane 篇第 3、4 节](/deep-learning/triplane/#3-稠密体素与稀疏体素)），查表比 MLP 便宜得多，但仍然是沿射线逐点采样，速度在高分辨率下离实时还有距离：3DGS 论文的测量里，Instant-NGP 在 Mip-NeRF 360 数据集上约 9–12 FPS，Plenoxels 约 7 FPS [[1]](#ref-1)。

### 1.2 点云和 splatting

图形学里还有另一条路：**基于点的渲染**。场景存成一组带颜色的点，渲染时把每个点投影到图像上。点本身没有大小，直接投影会留下空洞，所以每个点画成一个小圆盘或椭圆，叫 **splat**（“泼溅”到图像上的一小块）；相邻的 splat 互相重叠、按权重混合，就得到连续的图像。这个方向的经典工作是 Zwicker 等人的 EWA splatting [[2]](#ref-2)[[3]](#ref-3)：每个点是一个高斯核，投影到屏幕上仍是一个高斯（椭圆），重叠部分按高斯权重平均，能避免锯齿。

这种渲染方式和 GPU 的光栅化非常契合：每个 splat 只影响它覆盖的那几个像素，所有 splat 可以并行处理；空的地方没有 splat，不花任何计算。问题是传统的点渲染需要一个已知的、比较完整的点云（比如多视图立体重建得到的稠密点云），点的形状和颜色也不是从照片“学”出来的。

### 1.3 显式、可微、能光栅化

3DGS 把两条路结合起来：用**可以光栅化的显式基元**（三维高斯）表示场景，同时让整个渲染过程**可微**，像 NeRF 一样只用照片和梯度下降去优化每个基元的参数 [[1]](#ref-1)。

- **显式**：场景就是一张参数表，每一行是一个高斯：位置、形状、不透明度、颜色。哪里有东西一目了然，可以直接增删、移动、编辑。
- **可微**：高斯是光滑的函数，投影、取值、混合每一步都可以求导，渲染出的像素对每个高斯的每个参数都有梯度。
- **能光栅化**：三维高斯经过（近似的）透视投影仍是二维高斯，只覆盖图像上一个椭圆区域；排好序后在每个像素上做 alpha 合成，正好是光栅化流水线擅长的事。

下图是整个流程。和 NeRF 对比：NeRF 从像素出发、沿射线去场景里“找”东西；3DGS 从场景里的高斯出发、把它们“画”到像素上。

<figure class="gs-fig">
<svg viewBox="0 0 780 300" role="img" aria-label="3DGS 的渲染流程：三维高斯投影成二维高斯，在每个像素上按深度排序后做 alpha 合成">
  <defs><marker id="gsa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="20" y="22" style="font-weight:600">① 场景：一组三维高斯</text>
  <path d="M28 150 L60 132 L60 168 Z" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="22" y="190" class="sm">相机</text>
  <path d="M60 150 L230 70 M60 150 L230 230" stroke="#98a2b3" stroke-dasharray="4 3"/>
  <ellipse cx="128" cy="135" rx="26" ry="11" transform="rotate(-20 128 135)" fill="#9bb7f0" fill-opacity="0.75" stroke="#2f5d8a"/>
  <ellipse cx="168" cy="160" rx="34" ry="14" transform="rotate(25 168 160)" fill="#f2a0a0" fill-opacity="0.75" stroke="#b42318"/>
  <ellipse cx="205" cy="148" rx="20" ry="30" fill="#9fd8a8" fill-opacity="0.75" stroke="#3b8c5a"/>
  <text x="120" y="118" class="sm">B</text><text x="160" y="190" class="sm">A</text><text x="214" y="112" class="sm">C</text>
  <text x="80" y="262" class="sm">每个高斯：位置 μ、旋转 q、缩放 s、</text>
  <text x="80" y="278" class="sm">不透明度 o、球谐颜色（共 59 个数）</text>
  <path d="M250 150 L290 150" stroke="#475467" stroke-width="1.5" marker-end="url(#gsa)"/>
  <text x="252" y="140" class="sm">投影</text>
  <text x="300" y="22" style="font-weight:600">② 图像上：二维高斯（椭圆）</text>
  <rect x="300" y="50" width="200" height="200" fill="#f9fafb" stroke="#98a2b3"/>
  <g stroke="#e4e7ec"><path d="M350 50 V250 M400 50 V250 M450 50 V250 M300 100 H500 M300 150 H500 M300 200 H500"/></g>
  <ellipse cx="385" cy="150" rx="60" ry="26" transform="rotate(25 385 150)" fill="#f2a0a0" fill-opacity="0.6" stroke="#b42318"/>
  <ellipse cx="365" cy="128" rx="40" ry="18" transform="rotate(-20 365 128)" fill="#9bb7f0" fill-opacity="0.6" stroke="#2f5d8a"/>
  <ellipse cx="420" cy="138" rx="34" ry="52" fill="#9fd8a8" fill-opacity="0.55" stroke="#3b8c5a"/>
  <rect x="398" y="136" width="8" height="8" fill="none" stroke="#101828" stroke-width="1.6"/>
  <text x="408" y="270" class="sm" text-anchor="middle">像素 p 被三个椭圆覆盖</text>
  <path d="M510 150 L550 150" stroke="#475467" stroke-width="1.5" marker-end="url(#gsa)"/>
  <text x="560" y="22" style="font-weight:600">③ 像素 p：按深度从前往后混合</text>
  <g>
    <rect x="560" y="56" width="200" height="40" rx="5" fill="#eef4ff" stroke="#2f5d8a"/>
    <text x="570" y="74">B：z = 1.5，α = 0.18</text><text x="570" y="89" class="sm">T = 1 → 权重 0.18</text>
    <rect x="560" y="104" width="200" height="40" rx="5" fill="#fde7e7" stroke="#b42318"/>
    <text x="570" y="122">A：z = 2.0，α = 0.62</text><text x="570" y="137" class="sm">T = 0.82 → 权重 0.51</text>
    <rect x="560" y="152" width="200" height="40" rx="5" fill="#e7f5ec" stroke="#3b8c5a"/>
    <text x="570" y="170">C：z = 3.0，α = 0.90</text><text x="570" y="185" class="sm">T = 0.31 → 权重 0.28</text>
  </g>
  <text x="560" y="218">Ĉ = Σ Tᵢ αᵢ cᵢ + T_N+1 c_bg</text>
  <text x="560" y="236" class="sm">αᵢ = oᵢ Gᵢ′(p)：不透明度 × 二维高斯值</text>
  <text x="560" y="254" class="sm">和 NeRF 的离散体渲染是同一个公式</text>
</svg>
<figcaption>3DGS 渲染一张图的三步。① 场景是一组各向异性的三维高斯（椭球）；② 每个高斯经过透视投影的局部线性化变成图像上的一个二维高斯；③ 每个像素上，覆盖它的高斯按深度排序，从前往后做 alpha 合成。③ 中的数字就是[第 5.1 节](#51-排序和-alpha-合成)手算的结果。</figcaption>
</figure>

读完这篇文章应该知道：3DGS 的场景是什么（一张高斯参数表）、怎样把它画成一张图（投影、排序、alpha 合成）、怎样用照片把它训练出来（可微渲染加自适应增删高斯），以及它和 NeRF 的区别在哪里。后面按这个流程展开：[第 3 节](#3-三维高斯的参数化)讲一个三维高斯有哪些参数、为什么这样参数化；[第 4 节](#4-投影从三维高斯到二维高斯)讲它怎样投影成图像上的二维高斯；[第 5 节](#5-光栅化)讲排序、alpha 合成和按图块的光栅化，并手算一个像素；[第 6 节](#6-优化)讲初始化、损失和密度控制；[第 7 节](#7-实现)用 PyTorch 写出整个流程，[第 8 节](#8-实验)设计对照实验，[第 9 节](#9-后续发展)介绍后续工作。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$N$$；$$P$$ | 高斯的个数；像素的个数 | `N`；`P` | |
| $$\mu$$ | 高斯的均值（中心），世界坐标 | `means` | `(N, 3)` |
| $$q$$ | 旋转，四元数 $$(w, x, y, z)$$，存储时不要求单位长度 | `quats` | `(N, 4)` |
| $$\hat s$$；$$s = e^{\hat s}$$ | 对数尺度；三个主轴方向的标准差 | `log_scales` | `(N, 3)` |
| $$R$$、$$S$$ | 由 $$q$$ 得到的旋转矩阵；$$\mathrm{diag}(s)$$ | | `(N, 3, 3)` |
| $$\Sigma$$ | 三维协方差，世界坐标 | `covs` | `(N, 3, 3)` |
| $$\hat o$$；$$o = \mathrm{sigmoid}(\hat o)$$ | 不透明度的 logit；不透明度 | `opacity_logit` | `(N,)` |
| $$k_{\ell m}$$ | 球谐系数，每个颜色通道 $$(L+1)^2$$ 个，$$L \le 3$$ | `sh`（`sh_dc` + `sh_rest`） | `(N, 16, 3)` |
| $$W$$、$$t_{\text{w2c}}$$ | 世界到相机变换 $$T_{\text{w2c}}$$ 的旋转和平移 | `w2c[:3, :3]`、`w2c[:3, 3]` | `(3, 3)`、`(3,)` |
| $$t_{\text{c2w}}$$ | 相机中心（世界坐标） | `c2w[:3, 3]` | `(3,)` |
| $$K$$；$$f_x, f_y, c_x, c_y$$ | 相机内参 | `K` | `(3, 3)` |
| $$(x, y, z)$$ | 高斯中心的相机坐标，$$z$$ 是深度 | `p` | `(N, 3)` |
| $$\mu'$$ | 投影到图像上的二维均值（像素） | `uv` / `means2d` | `(N, 2)` |
| $$J$$ | 透视投影在 $$(x, y, z)$$ 处的 Jacobian | `J` | `(N, 2, 3)` |
| $$\Sigma'$$ | 二维协方差（已加 $$0.3I$$） | `cov2d` | `(N, 2, 2)` |
| $$G'_i(p)$$ | 第 $$i$$ 个二维高斯在像素 $$p$$ 处的值 | `torch.exp(power)` | `(P, N)` |
| $$\alpha_i = o_i G'_i(p)$$ | 第 $$i$$ 个高斯在像素 $$p$$ 上的不透明度 | `alpha` | `(P, N)` |
| $$T_i$$；$$w_i = T_i\alpha_i$$ | 透射率；混合权重 | `T`；`w` | `(P, N)` |
| $$w \times h$$ | 图像的宽和高（像素） | `W`、`H` | |

几点说明：

- **和论文记号的对应。** 论文把学到的不透明度和像素上的有效不透明度都写成 $$\alpha$$；本文把前者记作 $$o$$，只有乘上 $$G'(p)$$ 之后才叫 $$\alpha$$。论文用 $$W$$ 表示观察变换（这里是 $$T_{\text{w2c}}$$ 的旋转部分，即[三维基础篇](/deep-learning/3d-basics/#62-外参)的 $$R_{\text{w2c}}$$），所以图像的宽高改用小写的 $$w \times h$$（论文附录的算法也这样写），代码里仍是 `W`、`H`。
- **和全站记号的冲突。** 全站记号里 $$\mathcal N(\mu, \sigma^2)$$ 的第二个参数是方差；本文的高斯是多元的，$$\Sigma$$ 是协方差矩阵，$$s$$ 是标准差（不是方差）。$$N$$ 在全站记号里是参数量，本文是高斯的个数；$$T$$ 和 NeRF 篇一样是透射率；$$L$$ 是球谐的阶数（NeRF 篇里是位置编码的频率个数，Triplane 篇里是哈希编码的层数）。
- **$$\sigma$$ 和 $$w$$。** 本文不用 NeRF 篇的密度 $$\sigma$$；“3σ 半径”“3σ 椭圆”沿用统计里的说法，指 3 倍标准差，SSIM 公式里的 $$\sigma_x^2$$、$$\sigma_{xy}$$ 是图像窗口里的方差和协方差。$$w$$ 出现在三处：四元数的实部、混合权重 $$w_i$$、图像宽度 $$w$$，靠上下文和下标区分。
- **深度。** $$z$$ 是相机坐标的第三个分量（沿光轴的深度），不是到相机中心的距离；排序用的就是它。
- **像素坐标。** 本文和[三维基础篇第 6.4 节](/deep-learning/3d-basics/#64-从像素到射线)一样，像素 $$(i, j)$$ 的中心在 $$(i + 0.5, j + 0.5)$$，$$c_x = w/2$$。官方 CUDA 代码把像素中心放在整数坐标上（`ndc2Pix` 的写法），两种约定只差半个像素的平移，各自内部一致即可。

## 3. 三维高斯的参数化

### 3.1 高斯函数

每个基元是一个三维高斯函数，中心在 $$\mu$$，形状由协方差矩阵 $$\Sigma$$ 决定 [[1]](#ref-1)：

<span id="eq-1"></span>

$$
G(x) = \exp\Big(-\frac12 (x - \mu)^\top \Sigma^{-1} (x - \mu)\Big)
\tag{1}
$$

和概率密度不同，这里**没有归一化系数**：中心处的值是 1，离中心越远越小。等值面 $$G(x) = \text{常数}$$ 是一个椭球，三根主轴的方向和长度由 $$\Sigma$$ 的特征向量和特征值决定。直观上，每个高斯是空间中一个中间浓、边缘逐渐变淡的椭球“雾团”。它可以是接近球形的，也可以被压成一张薄饼（表示一块平面）或拉成一根针（表示细线）；论文的图 3 把训练好的高斯缩小 60% 后画出来，可以看到大量这样各向异性的形状 [[1]](#ref-1)。

$$G(x)$$ 要乘上不透明度 $$o$$ 才是这个高斯在 $$x$$ 处挡光的程度（[第 3.3 节](#33-不透明度)）；渲染时用的是它投影到图像上的二维版本（[第 4 节](#4-投影从三维高斯到二维高斯)）。

### 3.2 协方差：旋转和缩放

最直接的做法是把 $$\Sigma$$ 的 6 个独立元素（对称矩阵）当作参数优化。问题是协方差矩阵必须**半正定**：对任意向量 $$v$$，$$v^\top\Sigma v \ge 0$$（沿任何方向的方差都不能是负的）。梯度下降一步可能就把 $$\Sigma$$ 推出半正定的范围，这时 $$G(x)$$ 在某些方向上随距离增大而增大，不再是一个“团”，投影和求逆也会出错 [[1]](#ref-1)。

3DGS 换了一个参数化：把椭球写成“先按三个轴缩放，再旋转”：

<span id="eq-2"></span>

$$
\Sigma = R\,S\,S^\top R^\top,\qquad S = \mathrm{diag}(s_1, s_2, s_3),\qquad R = R(q)
\tag{2}
$$

**为什么一定半正定。** 记 $$M = RS$$，则 $$\Sigma = MM^\top$$，对任意 $$v$$：

$$
v^\top \Sigma v = v^\top M M^\top v = \lVert M^\top v\rVert^2 \ge 0
$$

而且 $$\Sigma R = RS^2$$，即 $$R$$ 的三列是 $$\Sigma$$ 的特征向量，特征值是 $$s_1^2, s_2^2, s_3^2$$。所以 $$s_i$$ 正是椭球沿第 $$i$$ 根主轴的标准差，$$R$$ 的第 $$i$$ 列是这根主轴的方向（[三维基础篇第 3.2 节](/deep-learning/3d-basics/#32-旋转矩阵)：“看列就知道坐标轴转到了哪里”）。只要 $$s_i > 0$$，$$\Sigma$$ 就是正定的。反过来，任何正定矩阵都可以做特征分解写成这个形式，所以表达能力没有损失。

<details class="callout" markdown="1">
<summary markdown="span">推导：为什么直接优化 $$\Sigma$$ 的 6 个上三角元素会破坏半正定性，而 $$\Sigma = R S S^\top R^\top$$ 允许无约束梯度下降？</summary>

所有 $$3\times 3$$ 对称正定矩阵构成一个开凸锥 $$\mathbb{S}^3_{++}$$，它的边界是最小特征值 $$\lambda_{\min}(\Sigma) = 0$$（即 $$\det \Sigma = 0$$）的奇异矩阵集合。如果直接把上三角的 6 个元素当作自由参数做梯度下降 $$\Sigma^{(t+1)} = \Sigma^{(t)} - \eta \nabla_\Sigma \mathcal L$$，没有任何机制阻止一步更新跨过边界：只要某个方向的特征值变成负数 $$\lambda_k < 0$$，沿对应特征向量 $$u_k$$ 就会有 $$u_k^\top \Sigma^{-1} u_k = \lambda_k^{-1} < 0$$，导致二次型

$$
-\frac{1}{2}(x - \mu)^\top \Sigma^{-1}(x - \mu) > 0,
$$

高斯函数 $$G(x)$$ 反而随着离中心越远而指数爆炸，不再是局部化的椭球；投影后的二维协方差也可能失去正定性，求逆得到双曲线或 `NaN`。若要在每步梯度下降后把 $$\Sigma$$ 投影回 $$\mathbb{S}^3_{++}$$，则需对几百万个高斯逐一做特征分解并截断负特征值，既昂贵又破坏优化器动量。

换成 [式 (2)](#eq-2) 后，记 $$R = [r_1, r_2, r_3] \in SO(3)$$ 为由归一化四元数 $$q / \lVert q \rVert$$ 构造的正交矩阵，$$s_k = e^{\hat s_k} > 0$$，对任意非零向量 $$v \in \mathbb{R}^3$$：

$$
\begin{aligned}
v^\top \Sigma v
&= v^\top R S S^\top R^\top v \\
&= \lVert S^\top R^\top v \rVert^2 \\
&= \sum_{k=1}^{3} e^{2\hat s_k} (r_k^\top v)^2 > 0.
\end{aligned}
$$

因为 $$R$$ 正交，$$v \ne 0$$ 意味着三个内积 $$r_k^\top v$$ 不全为零，而 $$e^{2\hat s_k}$$ 严格为正，所以无论梯度下降把 $$(q, \hat s) \in (\mathbb{R}^4 \setminus \{0\}) \times \mathbb{R}^3$$ 更新到哪里，$$\Sigma$$ 都**自动严格正定**。反之，任意对称正定矩阵都可做特征分解 $$\Sigma = Q \Lambda Q^\top$$（若 $$\det Q = -1$$，将一列取反即得 $$R \in SO(3)$$，$$\hat s_k = \tfrac{1}{2}\ln \lambda_k$$），因此该映射是到 $$\mathbb{S}^3_{++}$$ 的满射，没有损失任何表达能力。相比同样无约束的 Cholesky 分解 $$\Sigma = L L^\top$$，$$R S S^\top R^\top$$ 把朝向和三轴尺度完全解耦，各向同性初始化、按最大轴长判定分裂/剪枝都更加直接。

</details>

**四元数表示旋转。** $$R$$ 用一个四元数 $$q = (w, x, y, z)$$ 表示，按[三维基础篇的式 (10)](/deep-learning/3d-basics/#43-四元数) 转成矩阵。存储的 $$q$$ 是 4 个没有约束的数，每次用之前先除以长度：$$R(q/\lVert q\rVert)$$。这样梯度下降可以随便更新这 4 个数，结果总是合法的旋转。[三维基础篇第 8 节](/deep-learning/3d-basics/#8-实验神经网络应该输出哪种旋转表示)说过，四元数不适合当神经网络的**输出**；这里四元数是被直接优化的**参数**，每个高斯只在自己当前的值附近小步移动，没有“用一个连续函数拟合所有旋转”的问题。官方代码和本文都用实部在前的 $$(w, x, y, z)$$。

**对数尺度。** 尺度必须为正，所以存的是 $$\hat s = \ln s$$，用的时候取 $$s = e^{\hat s}$$ [[1]](#ref-1)。另一个好处是尺度的变化范围很大（远处的大背景高斯和近处的细节高斯差几个数量级），在对数空间里同样大小的一步对应同样比例的缩放，学习率好设。

代码（`covariance`，[第 7.1 节](#71-协方差和球谐)）就是三行：$$R(q)$$、$$M = R\,\mathrm{diag}(e^{\hat s})$$、$$\Sigma = MM^\top$$。

### 3.3 不透明度

每个高斯有一个不透明度 $$o \in (0, 1)$$，表示中心处挡住多少光。存储的是 logit $$\hat o$$，用的时候取 $$o = \mathrm{sigmoid}(\hat o)$$ [[1]](#ref-1)。sigmoid 把任意实数压到 $$(0, 1)$$，梯度也平滑。初始化时 $$o = 0.1$$（[第 6.1 节](#61-初始化)）。

### 3.4 球谐函数表示颜色

NeRF 让颜色依赖观察方向 $$d$$，用来表示高光等随视角变化的外观（[NeRF 篇第 3.1 节](/deep-learning/nerf/#31-输入和输出)）。3DGS 没有网络，每个高斯要自己存一个“颜色随方向变化的函数” $$c(d)$$，而且要便宜、可微。它的选择和 Plenoxels [[9]](#ref-9) 一样：用**球谐函数**（spherical harmonics）展开。

**球谐函数是什么。** 一维周期函数可以展开成傅里叶级数 $$\sum a_k \cos kt + b_k \sin kt$$，频率越高的项描述越细的变化。球面上的函数（输入是一个方向 $$d$$）也有类似的正交基，就是球谐函数 $$Y_{\ell m}(d)$$：$$\ell = 0, 1, 2, \dots$$ 是“阶”（band，类似频率），每一阶有 $$2\ell + 1$$ 个函数，$$m = -\ell, \dots, \ell$$。它们在单位球面上两两正交、模长为 1：$$\int_{S^2} Y_{\ell m} Y_{\ell' m'}\,\mathrm d\omega = \delta_{\ell\ell'}\delta_{mm'}$$。截断到 $$L$$ 阶，共 $$(L+1)^2$$ 个基函数。

对单位方向 $$d = (x, y, z)$$，实数球谐函数是 $$x, y, z$$ 的多项式。官方代码用的前两阶（含符号约定）是：

<span id="eq-3"></span>

$$
Y_{00} = C_0 = \frac{1}{2\sqrt\pi} \approx 0.2821,\qquad
(Y_{1,-1},\ Y_{10},\ Y_{11}) = C_1\,(-y,\ z,\ -x),\quad C_1 = \sqrt{\frac{3}{4\pi}} \approx 0.4886
\tag{3}
$$

第 2 阶是 $$xy, yz, 2z^2 - x^2 - y^2, xz, x^2 - y^2$$ 乘相应的常数，第 3 阶是 7 个三次多项式（见[第 7.1 节](#71-协方差和球谐)的 `sh_basis`）。

**颜色。** 每个颜色通道有一组系数 $$k_{\ell m}$$，颜色是

<span id="eq-4"></span>

$$
c(d) = \max\Big(0,\ \sum_{\ell=0}^{L}\sum_{m=-\ell}^{\ell} k_{\ell m}\,Y_{\ell m}(d) + 0.5\Big),\qquad d = \frac{\mu - t_{\text{c2w}}}{\lVert \mu - t_{\text{c2w}}\rVert}
\tag{4}
$$

其中 $$t_{\text{c2w}}$$ 是相机中心（[三维基础篇第 6.2 节](/deep-learning/3d-basics/#62-外参)：相机到世界变换的平移）。几点说明（都按官方代码 [[4]](#ref-4)）：

- **第 0 阶就是漫反射颜色。** $$Y_{00}$$ 是常数，和方向无关。只有第 0 阶时 $$c = C_0 k_{00} + 0.5$$，所以从一个颜色 $$c$$ 初始化系数要用 $$k_{00} = (c - 0.5)/C_0$$（代码里的 `RGB2SH`）。高阶项负责“从这边看亮一点、从那边看暗一点”。
- **加 0.5、截掉负值。** 系数全为 0 时颜色是灰色 0.5；颜色只截掉负值，不截上限（训练时颜色会被损失拉回 $$[0, 1]$$ 附近）。
- **方向按高斯算，不按像素算。** 每个高斯用“相机中心到高斯中心”这一个方向算颜色，同一个高斯覆盖的所有像素颜色相同。高斯很小，这个近似的误差可以忽略。
- **阶数和参数量。** $$L = 3$$ 时每个通道 16 个系数，三个通道共 **48 个**；$$L = 0, 1, 2$$ 时是 3、12、27 个。球谐系数占了每个高斯参数的大部分。
- **从低阶开始训练。** 视角覆盖不全时（比如只拍了场景的一个角落），一开始就优化高阶系数容易把漫反射颜色学错。官方的做法是先只优化第 0 阶，之后每 1000 步加一阶，直到 3 阶 [[1]](#ref-1)。

为什么用球谐而不是一个小 MLP：球谐的求值只是几十次乘加，可以和光栅化一起放在 CUDA 里算；它是带限的（最高只到 3 阶），天然是一个平滑的函数，不容易过拟合个别照片（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)），这一点和 NeRF 方向编码只用 $$L = 4$$ 个频率是同一个考虑（[NeRF 篇第 5.3 节](/deep-learning/nerf/#53-l-怎样选)）。

<details class="callout" markdown="1">
<summary markdown="span">直觉：为什么只用低阶球谐（$$\ell \le 3$$，每通道 16 个系数）就能表达光滑的视角相关高光？</summary>

球谐函数 $$Y_{\ell m}(d)$$ 是单位球面 $$S^2$$ 上拉普拉斯算子的特征函数（$$\Delta_{S^2} Y_{\ell m} = -\ell(\ell+1)\,Y_{\ell m}$$），这与圆周上的傅里叶基 $$e^{i k \theta}$$ 完全类比：阶数 $$\ell$$ 直接衡量球面上的**角频率**。截断到最高阶 $$L$$ 时，每通道需要的基函数个数为

$$
\begin{aligned}
K(L)
&= \sum_{\ell=0}^{L} (2\ell + 1) \\
&= 1 + 3 + 5 + \cdots + (2L + 1) \\
&= (L + 1)^2.
\end{aligned}
$$

取 $$L = 3$$ 时每通道恰好有 $$4^2 = 16$$ 个系数（RGB 三通道共 48 个）。在物理着色里，这 4 个频带已经覆盖了自然场景中绝大多数光滑的外观变化：

- **$$\ell = 0$$（1 项）**：常数项，给出与视角无关的漫反射基色；
- **$$\ell = 1$$（3 项）**：一次线性项，表示从某一侧照亮、另一侧变暗的方向性明暗梯度；
- **$$\ell = 2$$（5 项）**：二次项，可近似宽阔的镜面瓣和环境光遮蔽（经典图形学结论指出，前 3 阶 $$\ell \le 2$$ 已能捕获约 99% 的朗伯漫反射辐照度能量）；
- **$$\ell = 3$$（7 项）**：三次多项式，能表达角宽度在 $$45^\circ\text{–}60^\circ$$ 左右的光滑高光（如塑料、陶瓷、皮肤、粗糙金属的 Blinn-Phong 高光）。

如果把阶数继续提高到 $$L = 5, 6$$ 去拟合锐利的镜面反射，参数量按 $$(L+1)^2$$ 平方增长（每高斯要上百个系数），不仅显存和带宽飙升，在训练视角稀疏的地方还极易过拟合单张照片、在新视角下出现彩色伪影。因此 3DGS 选定 $$L = 3$$ 作为表达力、存储和泛化之间的甜点，并配合每 1000 步升一阶的日程，确保低频漫反射先稳定收敛，再逐步解锁高光细节。

</details>

### 3.5 一个高斯的全部参数

| 参数 | 个数 | 激活 / 处理 | 作用 |
|---|---|---|---|
| 均值 $$\mu$$ | 3 | 无 | 位置 |
| 四元数 $$q$$ | 4 | 除以长度 | 旋转 |
| 对数尺度 $$\hat s$$ | 3 | $$\exp$$ | 三个主轴的标准差 |
| 不透明度 logit $$\hat o$$ | 1 | sigmoid | 中心处的不透明度 |
| 球谐系数 $$k_{\ell m}$$ | 48 | [式 (4)](#eq-4)，加 0.5 截负 | 随视角变化的颜色 |
| **合计** | **59** | | |

一个场景通常有几十万到几百万个高斯：论文里合成场景训练完是 20 万到 50 万个，真实场景的模型在 Mip-NeRF 360 数据集上平均占 734 MB [[1]](#ref-1)，按每个高斯 59 个 float32（236 字节）粗略折算约三百万个。这是 3DGS 的一个代价：比 NeRF（几 MB 的网络权重）大两个数量级，[第 9.3 节](#93-压缩)的压缩方法就是针对这一点。

## 4. 投影：从三维高斯到二维高斯

渲染时要知道每个高斯在图像上覆盖哪些像素、在每个像素上的值是多少。本节推导这一步：先把高斯变到相机坐标系，再用透视投影的局部线性近似把它变成图像上的二维高斯 [[1]](#ref-1)[[2]](#ref-2)。

### 4.1 世界到相机

按[三维基础篇第 6.2 节](/deep-learning/3d-basics/#62-外参)，世界坐标的点 $$x_w$$ 在相机坐标系里是 $$Wx_w + t_{\text{w2c}}$$，$$W$$（即 $$R_{\text{w2c}}$$）是旋转，$$t_{\text{w2c}}$$ 是平移。这是一个仿射变换，高斯经过仿射变换仍是高斯：

$$
\text{中心}:\ \ (x, y, z)^\top = W\mu + t_{\text{w2c}},\qquad \text{协方差}:\ \ \Sigma_{\text{cam}} = W\Sigma W^\top
$$

（若 $$X$$ 的协方差是 $$\Sigma$$，则 $$WX + t_{\text{w2c}}$$ 的协方差是 $$W\Sigma W^\top$$，平移不影响协方差。）$$z$$ 是高斯中心的深度。$$z$$ 太小（离相机太近或在相机后面）的高斯直接丢掉，官方代码的阈值是 $$z \le 0.2$$ [[4]](#ref-4)。

### 4.2 透视投影的局部线性化

接下来是透视投影（[三维基础篇式 (13)](/deep-learning/3d-basics/#61-针孔相机和内参)）：

<span id="eq-5"></span>

$$
\phi(x, y, z) = \Big(f_x\frac{x}{z} + c_x,\ \ f_y\frac{y}{z} + c_y\Big)
\tag{5}
$$

它有一个除以 $$z$$，不是线性变换：一个三维高斯经过 $$\phi$$ 之后**不再是高斯**（近的一侧被放大得多，远的一侧放大得少，形状会变成不对称的）。EWA splatting [[2]](#ref-2) 的做法是在高斯中心处把 $$\phi$$ 展开到一阶：

$$
\phi(t + \Delta) \approx \phi(t) + J\,\Delta,\qquad t = (x, y, z)^\top
$$

$$J$$ 是 $$\phi$$ 在 $$t$$ 处的 Jacobian，直接对 [式 (5)](#eq-5) 求偏导：

<span id="eq-6"></span>

$$
J = \frac{\partial \phi}{\partial (x, y, z)} =
\begin{pmatrix}
f_x/z & 0 & -f_x x/z^2\\
0 & f_y/z & -f_y y/z^2
\end{pmatrix}
\tag{6}
$$

第一列说明：在中心附近沿相机 x 轴移动一个单位，图像上移动 $$f_x/z$$ 个像素，越远移动得越少（近大远小）。第三列说明：沿视线方向前后移动时，不在光轴上的点（$$x \ne 0$$）在图像上会朝中心或远离中心滑动。

<details class="callout" markdown="1">
<summary markdown="span">推导：EWA Splatting 局部仿射雅可比 $$J$$ 的一阶泰勒展开，以及透视投影为何只在近轴局部保持高斯形状</summary>

设高斯中心在相机坐标系下为 $$t = (x, y, z)^\top$$，高斯内部一点的偏移为 $$\Delta = (\Delta_x, \Delta_y, \Delta_z)^\top$$。对透视投影 [式 (5)](#eq-5) 的第一个分量 $$u(t + \Delta) = f_x \frac{x + \Delta_x}{z + \Delta_z} + c_x$$，当 $$\lvert \Delta_z \rvert < z$$ 时将 $$\frac{1}{1 + \Delta_z/z}$$ 按几何级数展开：

$$
\begin{aligned}
u(t + \Delta)
&= c_x + f_x \frac{x + \Delta_x}{z}\,\frac{1}{1 + \Delta_z / z} \\
&= c_x + f_x \frac{x + \Delta_x}{z}\Big(1 - \frac{\Delta_z}{z} + \frac{\Delta_z^2}{z^2} - \cdots\Big) \\
&= \underbrace{f_x\frac{x}{z} + c_x}_{u(t)}
  + \underbrace{\frac{f_x}{z}\,\Delta_x - \frac{f_x x}{z^2}\,\Delta_z}_{\text{一阶线性项}}
  + \underbrace{f_x\Big(-\frac{\Delta_x\Delta_z}{z^2} + \frac{x\,\Delta_z^2}{z^3}\Big) + O\Big(\Big(\frac{\Delta_z}{z}\Big)^3\Big)}_{\text{二阶及高阶非线性余项 } R_2}.
\end{aligned}
$$

同理展开 $$v(t + \Delta)$$，把一阶线性项写成矩阵乘法就是 [式 (6)](#eq-6) 中的雅可比 $$J$$。若忽略余项 $$R_2$$，则相机坐标系下的随机向量 $$X_{\text{cam}} \sim \mathcal{N}(t, \Sigma_{\text{cam}})$$ 经过仿射变换 $$\phi(t) + J(X_{\text{cam}} - t)$$ 后，按多元高斯的仿射不变性（见[数学基础第 4.2 节](/deep-learning/math-foundation/#42-方差和协方差)与[第 5.1 节](/deep-learning/math-foundation/#51-定义)）**严格仍是二维高斯**，均值为 $$\phi(t)$$、协方差为 $$J\Sigma_{\text{cam}} J^\top = JW\Sigma W^\top J^\top$$。

而透视投影为什么**只在近轴且局部**才近似保持高斯形状，直接看余项 $$R_2$$ 的结构就能明白：把一阶项作为基准，二阶项的相对大小由两个无量纲量控制：

1. **相对深度跨度 $$\lvert \Delta_z \rvert / z$$**：高斯越大、或离相机越近，前后两侧的放大倍率差异越剧烈，投影轮廓出现明显的梯形/偏斜畸变，均值也会向近端偏移；
2. **离轴角正切 $$\lvert x / z \rvert$$ 与 $$\lvert y / z \rvert$$**：在广角镜头边缘，$$x/z$$ 很大，$$R_2$$ 中的 $$\frac{x\,\Delta_z^2}{z^3}$$ 项被放大，即使高斯不大也会在图像边缘被过度拉伸。

只有当 $$\lvert \Delta_z \rvert \ll z$$（局部小高斯）且 $$\lvert x/z \rvert, \lvert y/z \rvert$$ 较小（近轴区域）时，$$R_2$$ 才可忽略，投影足迹才能被二维高斯椭圆准确刻画。这也解释了为什么官方代码要在视野外把 $$x/z, y/z$$ 截断在 $$1.3\tan(\text{fov}/2)$$ 以内，以及下文蒙特卡洛实验里大而近的高斯会出现 7.6% 的协方差误差和 1.85 像素的均值偏移。

</details>

这个近似只在高斯中心附近准确。高斯越小、离相机越远、越靠近光轴，二阶项越小，近似越好。[第 7.7 节](#77-代码检查)的检查用蒙特卡洛（见[数学基础第 4.4 节](/deep-learning/math-foundation/#44-蒙特卡洛估计)）定量地看了这一点：从三维高斯里抽 20 万个点，逐点精确投影，再算这些像素坐标的经验协方差，和线性化的结果比较。最长轴 0.02（投影后约 1 个像素）时相对误差 0.17%，0.3（约 19 个像素）时 7.6%，而且样本的均值也偏离了 $$\phi(\mu)$$ 约 1.9 个像素。实际场景里绝大多数高斯在图像上只有几个像素大，近似足够好；离相机很近的大高斯会有可见的误差，这是 3DGS 的已知局限之一。

<figure class="gs-fig">
<img src="/deep-learning/assets/3dgs/splat_ewa.png" alt="左：五个高斯用本文的光栅化器渲染；中、右：三维高斯的蒙特卡洛样本投影后的分布和 EWA 线性化的椭圆">
<figcaption>左：五个各向异性的三维高斯用本文的 PyTorch 光栅化器渲染（64×64），虚线是每个高斯投影后的 3σ 椭圆。中、右：从一个三维高斯抽 2 万个点逐点精确投影（灰点），红色实线是线性化给出的 1σ、2σ、3σ 椭圆，蓝色虚线是样本经验协方差的椭圆。高斯小时两者重合；高斯又大又近时，真实的投影分布更大、中心也偏移了，线性化低估了它。由 <code>code/gs/figs.py schematic</code> 生成。</figcaption>
</figure>

实现中还有一个细节：官方代码在算 $$J$$ 时，把 $$x/z$$ 和 $$y/z$$ 限制在视场角一半的 1.3 倍以内（`limx = 1.3 * tan_fovx`）[[4]](#ref-4)。远在视野之外的高斯，$$x/z$$ 很大，$$J$$ 的第三列会把协方差拉得极长，数值不稳定；限制之后它们的形状被“冻结”在视野边缘附近。投影中心 $$\mu'$$ 本身不受这个限制。

### 4.3 二维协方差

把两步合起来：从世界坐标到图像坐标的局部线性映射是 $$JW$$，所以投影后的二维高斯的协方差是 [[1]](#ref-1)

<span id="eq-7"></span>

$$
\Sigma' = J\,W\,\Sigma\,W^\top J^\top,\qquad \mu' = \phi(W\mu + t_{\text{w2c}})
\tag{7}
$$

$$J$$ 是 $$2\times3$$ 的，$$\Sigma'$$ 是 $$2\times2$$ 的。论文和 EWA 原文把 $$J$$ 写成 $$3\times3$$（第三行对应深度），算出 $$3\times3$$ 的矩阵后**去掉第三行第三列**，结果和这里的写法完全相同。

去掉第三行第三列为什么是对的：多元高斯的**边缘分布**（见[数学基础第 3.2 节](/deep-learning/math-foundation/#32-联合边缘和条件分布)）就是去掉对应的行和列。去掉深度那一维，等于把三维高斯沿视线方向积分掉，剩下的是它在图像平面上的“投影足迹”。EWA volume splatting [[2]](#ref-2) 正是这样定义一个体积核在屏幕上的贡献：沿射线积分。在局部线性近似下，所有射线都平行于中心那条，积分就是精确的边缘化。这也是为什么 3DGS 的高斯可以看成“体积”的：它在图像上的样子就是它沿视线方向的总量。

### 4.4 低通滤波

官方代码在 [式 (7)](#eq-7) 之后给对角线加了 0.3 [[4]](#ref-4)：

<span id="eq-8"></span>

$$
\Sigma' \leftarrow \Sigma' + 0.3\,I
\tag{8}
$$

代码注释的说法是“每个高斯至少一个像素宽”。它来自 EWA splatting 的**重采样滤波器** [[2]](#ref-2)[[3]](#ref-3)：图像是在离散的像素上采样的，频率高于像素间距的信号会造成锯齿；正确的做法是在采样前先和一个低通滤波器（这里是方差 0.3、标准差约 0.55 像素的二维高斯）卷积。两个高斯卷积的结果仍是高斯，协方差相加（见[数学基础第 5.4 节](/deep-learning/math-foundation/#54-独立高斯相加)），所以就是 [式 (8)](#eq-8)。效果是：投影后不到一个像素的极小高斯被“撑大”到一个像素左右，不会在两个像素之间闪烁或完全漏掉。

需要注意，这一步只改了形状，没有相应地降低不透明度，所以小高斯被撑大后挡住的光变多了。训练和测试的分辨率、相机距离一致时，优化会自动补偿这一点；拉远相机或降低分辨率渲染时，高斯在图像上变小，0.3 的影响变大，画面会变粗、变亮。[第 9.1 节](#91-抗锯齿mip-splatting)的 Mip-Splatting 就是从这里改进的。

### 4.5 像素上的取值和半径

二维高斯在像素 $$p$$ 处的值和 [式 (1)](#eq-1) 一样，只是换成二维：

<span id="eq-9"></span>

$$
G'(p) = \exp\Big(-\frac12 (p - \mu')^\top \Sigma'^{-1} (p - \mu')\Big),\qquad \alpha = \min(0.99,\ o\,G'(p))
\tag{9}
$$

$$\Sigma'^{-1}$$ 是 $$2\times2$$ 矩阵的逆，对称，只需要 3 个数（代码里叫 conic，“二次曲线”）：$$\Sigma' = \begin{pmatrix}a & b\\ b & c\end{pmatrix}$$ 时，$$\Sigma'^{-1} = \frac{1}{ac - b^2}\begin{pmatrix}c & -b\\ -b & a\end{pmatrix}$$。把 $$\alpha$$ 限制在 0.99 以内是为了反向传播（见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)）时能除以 $$1 - \alpha$$（[第 5.3 节](#53-反向传播)）。

**半径。** 光栅化需要知道一个高斯大致覆盖哪些像素。$$\Sigma'$$ 的较大特征值是 $$\lambda_{\max} = m + \sqrt{m^2 - \det\Sigma'}$$，$$m = (a + c)/2$$，最长轴方向的标准差是 $$\sqrt{\lambda_{\max}}$$。官方代码取半径 $$r = \lceil 3\sqrt{\lambda_{\max}}\rceil$$ 像素 [[4]](#ref-4)。二维高斯落在 3σ 椭圆内的概率是 $$1 - e^{-9/2} \approx 98.9\%$$，对应论文说的“99% 置信区间” [[1]](#ref-1)。超出这个范围的像素上 $$G' < e^{-4.5} \approx 0.011$$，乘上不透明度后通常已经低于 $$1/255$$，可以忽略。（代码里根号内写的是 $$\max(0.1, m^2 - \det)$$，圆形高斯的 $$m^2 - \det = 0$$，所以半径会比 3σ 稍大一点；[第 7.7 节](#77-代码检查)的检查按这个写法核对过。）

举个例子：一个各向同性、标准差 $$s = 0.05$$ 的高斯放在光轴上、深度 $$z = 2.5$$ 处，相机是 100×100、水平视场角 40°（$$f = 137.4$$ 像素）。$$J W\Sigma W^\top J^\top = (f s / z)^2 I = 7.55\,I$$，加上 0.3 后是 $$7.85\,I$$，标准差 2.8 个像素，半径 9 个像素。

## 5. 光栅化

### 5.1 排序和 alpha 合成

有了每个高斯的 $$\mu'$$、$$\Sigma'$$、深度 $$z$$ 和颜色 $$c$$，一个像素的颜色是 [[1]](#ref-1)

<span id="eq-10"></span>

$$
\hat C(p) = \sum_{i=1}^{N} c_i\,\alpha_i \prod_{j<i}(1 - \alpha_j) \;+\; T_{N+1}\,c_{\text{bg}},\qquad
\alpha_i = o_i\,G'_i(p),\qquad T_{N+1} = \prod_{j \le N}(1 - \alpha_j)
\tag{10}
$$

求和按深度 $$z$$ 从小到大（从前往后）。这就是 [NeRF 篇的式 (5)](/deep-learning/nerf/#43-分段常数离散化) 和[第 4.4 节](/deep-learning/nerf/#44-权重和-alpha-合成)的 alpha 合成，论文也明确指出两者的成像模型相同 [[1]](#ref-1)。不同之处：

| | NeRF | 3DGS |
|---|---|---|
| 混合的对象 | 射线上的采样点 | 覆盖这个像素的高斯 |
| $$\alpha$$ 的来源 | $$1 - e^{-\sigma_i\delta_i}$$：密度乘段长 | $$o_i G'_i(p)$$：不透明度乘二维高斯在像素上的值 |
| 顺序 | 沿射线的距离 $$t$$，每条射线精确 | 高斯中心的深度 $$z$$，每张图排序一次，近似 |
| 每个像素的计算 | 每个采样点查询一次 MLP | 只看附近的几十个高斯，没有网络 |
| 空的地方 | 也要采样 | 没有高斯，不花计算 |
| 背景 | $$T_{N+1}\,c_{\text{bg}}$$ | 同左（合成数据用白色） |

**排序是近似的。** NeRF 的采样点在一条射线上，顺序是精确的。3DGS 对整张图只按高斯**中心**的深度排一次序，所有像素共用这个顺序。两个互相穿插的高斯，在某些像素上真实的前后关系可能和中心深度相反，混合结果就有误差。论文认为当高斯接近像素大小时这种误差可以忽略，在收敛的场景里看不出来 [[1]](#ref-1)；它的代价是相机转动时两个高斯的中心深度交换顺序，画面会突然跳变（popping），论文在局限一节提到了这一点。

**三个数值上的细节**（都在官方代码里 [[4]](#ref-4)，论文附录 C 有说明 [[1]](#ref-1)）：

1. $$\alpha < 1/255$$ 的跳过（8 位图像上看不出来）。
2. $$\alpha$$ 截到 0.99（[第 4.5 节](#45-像素上的取值和半径)）。
3. **提前终止**：从前往后累乘时，如果加上当前这个高斯会让透射率低于 $$10^{-4}$$，就不再混合它和它后面的所有高斯，后面的东西反正看不见。这和 NeRF 篇[第 4.4 节](/deep-learning/nerf/#44-权重和-alpha-合成)提到的 early ray termination 是同一回事。

#### 手算一遍：一个像素上的三个高斯

设某个像素 $$p$$ 被三个高斯覆盖。每个高斯投影到图像上之后，有一个二维均值 $$\mu'$$、二维协方差 $$\Sigma'$$、深度 $$z$$（高斯中心到相机平面的距离）、学到的不透明度 $$o$$ 和颜色 $$c$$。为了好算，取对角的 $$\Sigma'$$，并直接给出像素到均值的偏移 $$\Delta = p - \mu'$$（单位：像素）：

| 高斯 | 深度 $$z$$ | $$\Delta$$ | $$\Sigma'$$ | 不透明度 $$o$$ | 颜色 $$c$$ |
|---|---|---|---|---|---|
| A | 2.0 | $$(1, 0.5)$$ | $$\mathrm{diag}(4, 1)$$ | 0.8 | 红 $$(0.9, 0.1, 0.1)$$ |
| B | 1.5 | $$(2, 0)$$ | $$\mathrm{diag}(2, 2)$$ | 0.5 | 蓝 $$(0.2, 0.4, 1.0)$$ |
| C | 3.0 | $$(0, 0)$$ | $$\mathrm{diag}(9, 9)$$ | 0.9 | 绿 $$(0.1, 0.8, 0.2)$$ |

背景是白色。按[第 4.5 节](#45-像素上的取值和半径)和[第 5.1 节](#51-排序和-alpha-合成)的公式逐步计算：

1. **二维高斯在像素上的值** $$G' = \exp(-\tfrac12 \Delta^\top \Sigma'^{-1} \Delta)$$。马氏距离的平方 $$\Delta^\top\Sigma'^{-1}\Delta$$：A 是 $$1/4 + 0.25/1 = 0.5$$，B 是 $$4/2 = 2$$，C 是 0。所以 $$G' = (0.779,\ 0.368,\ 1)$$。注意 $$G'$$ 没有归一化系数，峰值是 1。
2. **不透明度** $$\alpha = o \cdot G'$$：A 是 $$0.8 \times 0.779 = 0.623$$，B 是 $$0.5 \times 0.368 = 0.184$$，C 是 0.9。
3. **按深度排序**：B（1.5）在最前，然后 A（2.0）、C（3.0）。
4. **透射率和权重**，和 NeRF 一样：$$T = (1,\ 1 - 0.184,\ 0.816 \times (1 - 0.623)) = (1,\ 0.816,\ 0.308)$$，权重 $$w = T\alpha = (0.184,\ 0.508,\ 0.277)$$（B、A、C 的顺序）。
5. **背景**：$$1 - \sum w = 0.031$$ 的光穿过了三个高斯。
6. **像素颜色**：$$0.184\,c_B + 0.508\,c_A + 0.277\,c_C + 0.031 \times (1, 1, 1) = (0.553,\ 0.377,\ 0.321)$$。

C 的不透明度最高、而且正对着像素，但它在最后面，前面的 B 和 A 已经挡掉了 69% 的光，所以它的权重只有 0.277。如果忘了排序、按 A、B、C 的输入顺序混合，结果会变成 $$(0.633, 0.342, 0.218)$$，明显偏红：**顺序决定遮挡**，排序是 3DGS 光栅化里必不可少的一步。

和 NeRF 对照：令 $$\sigma_i\delta_i = -\ln(1-\alpha_i)$$，NeRF 的 $$1 - e^{-\sigma_i\delta_i}$$ 就等于这里的 $$\alpha_i$$，[NeRF 篇的 `volume_render`](/deep-learning/nerf/#83-分层采样和体渲染) 给出完全相同的颜色（[第 7.7 节](#77-代码检查)的检查第 1 项）。两者的差别只在 $$\alpha$$ 从哪里来、谁来排序，上文已经比较过。

### 5.2 分块光栅化

[式 (10)](#eq-10) 本身很简单，难的是怎样在 GPU 上对几百万个高斯、几百万个像素快速算出来。最朴素的做法（本文 [第 7.3 节](#73-光栅化器) 的实现）是每个像素看所有高斯，计算量是 $$P \times N$$：1080p 的图有 200 万个像素，场景有 300 万个高斯，乘起来是 $$6\times10^{12}$$，完全不可行。另一种做法是每个像素单独排序覆盖它的高斯，排序的次数和像素一样多，也很慢，这是之前的点渲染方法的瓶颈 [[1]](#ref-1)。

3DGS 的**分块光栅化**（tile-based rasterization）[[1]](#ref-1)：

1. **分块和剔除。** 把图像切成 16×16 像素的图块（tile）。每个高斯用 3σ 半径算出它覆盖的图块范围；在视锥之外或离相机太近的高斯丢掉。
2. **复制并生成键。** 一个高斯覆盖几个图块就复制几份，每份配一个 64 位的键：**高 32 位是图块编号，低 32 位是深度**（float32 的二进制位直接当整数用，正数的浮点数按位比较和按值比较顺序相同）。
3. **一次全局排序。** 对所有键做一次 GPU 基数排序（radix sort）。排完之后，同一个图块的高斯排在一起，图块内部按深度从前往后。整张图只排这一次。
4. **找每个图块的范围。** 扫一遍排好的数组，相邻两个键的图块编号不同的地方就是一个图块的起止位置。
5. **每个图块一个线程块。** 一个 CUDA 线程块有 256 个线程，正好对应图块里的 256 个像素。线程们一批一批地把这个图块的高斯（中心、conic、不透明度、颜色）一起读进共享内存，然后每个线程对自己的像素从前往后做 [式 (10)](#eq-10)。某个像素的透射率足够小时它就停下；整个图块的像素都停下后，线程块提前结束。

<figure class="gs-fig">
<svg viewBox="0 0 780 290" role="img" aria-label="分块光栅化：图像切成 16×16 的图块，高斯按覆盖的图块复制，按图块编号加深度的键排序">
  <text x="20" y="22" style="font-weight:600">图像切成 16×16 的图块（这里 4×3 块）</text>
  <g stroke="#98a2b3" fill="#f9fafb">
    <rect x="20" y="40" width="240" height="180"/>
  </g>
  <g stroke="#d0d5dd"><path d="M80 40 V220 M140 40 V220 M200 40 V220 M20 100 H260 M20 160 H260"/></g>
  <g class="sm"><text x="26" y="54">0</text><text x="86" y="54">1</text><text x="146" y="54">2</text><text x="206" y="54">3</text>
  <text x="26" y="114">4</text><text x="86" y="114">5</text><text x="146" y="114">6</text><text x="206" y="114">7</text>
  <text x="26" y="174">8</text><text x="86" y="174">9</text><text x="146" y="174">10</text><text x="206" y="174">11</text></g>
  <ellipse cx="140" cy="100" rx="42" ry="22" transform="rotate(-25 140 100)" fill="#f2a0a0" fill-opacity="0.7" stroke="#b42318"/>
  <rect x="96" y="68" width="88" height="64" fill="none" stroke="#b42318" stroke-dasharray="4 3"/>
  <text x="140" y="104" text-anchor="middle">A</text>
  <ellipse cx="228" cy="190" rx="14" ry="10" fill="#9bb7f0" fill-opacity="0.8" stroke="#2f5d8a"/>
  <text x="228" y="194" text-anchor="middle" class="sm">B</text>
  <ellipse cx="116" cy="80" rx="15" ry="11" fill="#9fd8a8" fill-opacity="0.8" stroke="#3b8c5a"/>
  <text x="116" y="84" text-anchor="middle" class="sm">C</text>
  <text x="20" y="244" class="sm">虚线：A 的 3σ 包围盒，覆盖图块 1、2、5、6，</text>
  <text x="20" y="260" class="sm">所以 A 复制 4 份；C 只在图块 1，B 只在图块 11</text>
  <text x="300" y="22" style="font-weight:600">键 = 图块编号（高 32 位）| 深度（低 32 位）</text>
  <text x="300" y="46" class="sm">复制后（未排序）</text>
  <g class="mono">
    <text x="300" y="66">A: 1 | 2.0</text><text x="300" y="82">A: 2 | 2.0</text><text x="300" y="98">A: 5 | 2.0</text>
    <text x="300" y="114">A: 6 | 2.0</text><text x="300" y="130">B: 11 | 3.1</text><text x="300" y="146">C: 1 | 1.2</text>
  </g>
  <path d="M400 105 L440 105" stroke="#475467" stroke-width="1.5" marker-end="url(#gsa)"/>
  <text x="402" y="96" class="sm">基数排序</text>
  <text x="455" y="46" class="sm">排序后</text>
  <g class="mono">
    <rect x="450" y="54" width="110" height="34" fill="#fffbeb" stroke="#f79009"/>
    <text x="455" y="66">C: 1 | 1.2</text><text x="455" y="82">A: 1 | 2.0</text>
    <text x="455" y="104">A: 2 | 2.0</text><text x="455" y="120">A: 5 | 2.0</text>
    <text x="455" y="136">A: 6 | 2.0</text><text x="455" y="152">B: 11 | 3.1</text>
  </g>
  <text x="570" y="66" class="sm">← 图块 1 的范围：</text>
  <text x="570" y="82" class="sm">  先 C 后 A（按深度）</text>
  <rect x="590" y="170" width="170" height="74" rx="6" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="675" y="190" text-anchor="middle">图块 1 → 一个线程块</text>
  <text x="675" y="208" text-anchor="middle" class="sm">256 个线程 = 256 个像素</text>
  <text x="675" y="224" text-anchor="middle" class="sm">共享内存里一批批读入 C、A，</text>
  <text x="675" y="238" text-anchor="middle" class="sm">每个线程混合自己的像素</text>
  <path d="M600 88 Q640 130 660 166" stroke="#475467" fill="none" stroke-dasharray="4 3" marker-end="url(#gsa)"/>
</svg>
<figcaption>分块光栅化的排序。每个高斯按 3σ 包围盒覆盖的图块复制成几份，键的高位是图块编号、低位是深度；一次基数排序之后，每个图块的高斯连续存放并且按深度排好，每个图块交给一个 CUDA 线程块。</figcaption>
</figure>

为什么快：

- **每个像素只看附近的高斯。** 一个图块里通常只有几十到几百个高斯，而不是全部的几百万个。
- **排序只做一次。** 复制让需要排序的元素变多了一些（大高斯会覆盖很多图块），但基数排序对 64 位整数键是线性时间，在 GPU 上极快，换来的是每个像素不用再排序 [[1]](#ref-1)。
- **内存访问连续。** 同一个图块的像素共用同一串高斯，一起读进共享内存，每个高斯只从显存读一次。
- **没有网络。** 每个高斯在每个像素上只要算一次 [式 (9)](#eq-9) 和几次乘加。

论文在 Mip-NeRF 360 数据集上测到训练 3 万步的模型平均 134 FPS，Mip-NeRF 360 本身是 0.06 FPS [[1]](#ref-1)（A6000 显卡，按各数据集原始的测试分辨率渲染）。

### 5.3 反向传播

训练时要从像素颜色的梯度 $$\partial \mathcal L/\partial \hat C$$ 算出每个高斯参数的梯度。链条是：$$\hat C \to (\alpha_i, c_i) \to (o_i, G'_i) \to (\mu'_i, \Sigma'_i) \to (\mu_i, q_i, \hat s_i)$$，颜色还要经过 [式 (4)](#eq-4) 到球谐系数。后半段是普通的矩阵求导（论文附录 A 给出了 $$\partial\Sigma/\partial q$$ 等公式 [[1]](#ref-1)，gsplat 的补充材料 [[6]](#ref-6) 写得更完整），自动求导也能做。值得单独讲的是第一步：混合的梯度。

由 [式 (10)](#eq-10)，对颜色 $$\partial\hat C/\partial c_i = T_i\alpha_i$$。对不透明度，把 $$\hat C$$ 拆成“$$i$$ 前面的部分”、“$$i$$ 自己”和“$$i$$ 后面的部分”：

$$
\hat C = (\text{前面}) + T_i\alpha_i c_i + T_i(1 - \alpha_i)\,S_i,\qquad
S_i = \frac{1}{T_{i+1}}\Big(\sum_{k>i} T_k\alpha_k c_k + T_{N+1}c_{\text{bg}}\Big)
$$

$$S_i$$ 是“从 $$i$$ 后面看到的颜色”（归一化到 $$i$$ 之后的透射率），它不依赖 $$\alpha_i$$。于是

<span id="eq-11"></span>

$$
\frac{\partial \hat C}{\partial \alpha_i} = T_i\,(c_i - S_i),\qquad
S_i = \alpha_{i+1}c_{i+1} + (1 - \alpha_{i+1})\,S_{i+1},\qquad S_N = c_{\text{bg}}
\tag{11}
$$

含义和 [NeRF 篇的式 (8)](/deep-learning/nerf/#46-梯度) 一样：让 $$\alpha_i$$ 变大，这个像素就多显示一点 $$c_i$$、少显示一点后面的颜色；$$c_i$$ 比后面的颜色更接近目标，梯度就增大不透明度。（链式法则乘上 $$\partial\alpha_i/\partial(\sigma_i\delta_i) = 1 - \alpha_i$$，就得到 NeRF 篇的形式。）

[式 (11)](#eq-11) 需要每个高斯处的 $$T_i$$ 和 $$S_i$$。$$S_i$$ 是从后往前的递推；$$T_i$$ 是从前往后的累乘，按理说要把每个像素上每个高斯的 $$T_i$$ 都存下来，而一个像素上混合了多少个高斯事先不知道，存下来要动态分配内存。官方实现的办法 [[1]](#ref-1)：前向只存每个像素**最终的透射率** $$T_{N+1}$$ 和最后一个参与混合的高斯的序号；反向时把同一个图块的高斯列表**从后往前**再走一遍，每走一步用

$$
T_i = \frac{T_{i+1}}{1 - \alpha_i}
$$

恢复出 $$T_i$$，同时按 [式 (11)](#eq-11) 递推 $$S_i$$。每个像素只多存两个数，和混合了多少个高斯无关。这就是 $$\alpha$$ 要截到 0.99 的原因：$$1 - \alpha_i$$ 不能太接近 0。$$\alpha < 1/255$$ 跳过的规则在前向、反向都要一致，否则恢复出的 $$T_i$$ 会错 [[1]](#ref-1)。[第 7.7 节](#77-代码检查)的检查第 8 项照这个过程写了一遍，和自动求导的结果一致到 $$10^{-16}$$。

论文还强调：**每个参与混合的高斯都得到梯度**，不限制数量。之前的 Pulsar 只给每个像素最前面的几个点传梯度；3DGS 的消融实验把它限制成前 10 个，Truck 场景的 PSNR 掉了 11 dB [[1]](#ref-1)。

## 6. 优化

### 6.1 初始化

3DGS 的输入和 NeRF 一样：一组照片和它们的相机参数。真实照片的相机参数用 COLMAP [[8]](#ref-8) 的运动恢复结构（structure from motion，SfM）估计，而 SfM 在估计相机的同时会顺带三角化出一个**稀疏点云**：在多张照片里都能匹配上的特征点的三维位置，每个点带有颜色。3DGS 直接用这些点初始化高斯 [[1]](#ref-1)，每个点一个：

- 均值：点的位置；
- 尺度：各向同性，$$s$$ 取到最近 3 个邻居的平均距离（代码里是 3 个近邻距离平方的均值再开方 [[4]](#ref-4)），点密的地方高斯小、点疏的地方高斯大，刚好铺满；
- 旋转：单位四元数 $$(1, 0, 0, 0)$$；
- 不透明度：0.1；
- 球谐：第 0 阶由点的颜色算出（$$k_{00} = (c - 0.5)/C_0$$），其余为 0。

SfM 点云很稀疏（几万到几十万个点），后面的密度控制会把它“长”成几百万个高斯。

**随机初始化。** NeRF 的合成数据集没有 SfM 点云。论文在那里从包住场景的一个立方体里均匀随机取 10 万个高斯开始，优化很快把它们剪到 6000 到 1 万个有意义的高斯，最后长到 20 万到 50 万个，平均 PSNR 33.32 dB，略高于 Mip-NeRF（33.09）和 Instant-NGP（33.18）[[1]](#ref-1)，而 NeRF 原论文是 31.01 dB [[7]](#ref-7)。合成场景没有背景、相机从四面八方覆盖物体，约束很强，所以随机初始化也能成功。真实场景就不一样：消融实验里随机初始化（在相机包围盒三倍大的立方体里均匀取点）在 Truck、Garden、Bicycle 三个场景上平均 PSNR 从 26.05 掉到 20.42，主要是背景退化、多出很多去不掉的漂浮物 [[1]](#ref-1)。

### 6.2 损失函数

每一步随机取一张训练照片，渲染**整张图**（不是像 NeRF 那样跨照片随机取射线：光栅化一次就是一整张图，而且 SSIM 需要像素的邻域），和照片比较 [[1]](#ref-1)：

<span id="eq-12"></span>

$$
\mathcal L = (1 - \lambda)\,\mathcal L_1 + \lambda\,\mathcal L_{\text{D-SSIM}},\qquad \lambda = 0.2
\tag{12}
$$

- $$\mathcal L_1$$ 是逐像素的平均绝对误差。和 NeRF 的平方误差相比，它对少数误差大的像素（比如照片里的反光、动态物体）不那么敏感。
- $$\mathcal L_{\text{D-SSIM}}$$ 中的 SSIM（structural similarity）[[10]](#ref-10) 在每个像素周围的窗口里比较两张图的局部均值 $$\mu$$、方差 $$\sigma^2$$ 和协方差 $$\sigma_{xy}$$：

$$
\mathrm{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}
$$

  取值最大为 1（两张图相同），对整张图的 SSIM 图取平均。它对亮度、对比度和结构（纹理、边缘）的差异敏感，弥补了逐像素误差只看“平均颜色对不对”的不足。官方代码用 11×11、标准差 1.5 的高斯窗口，$$C_1 = 0.01^2$$、$$C_2 = 0.03^2$$，D-SSIM 取 $$1 - \mathrm{SSIM}$$ [[4]](#ref-4)。

### 6.3 自适应密度控制

初始的点云又稀又不均匀：有的地方没点，有的地方一个大高斯盖住了很多细节。3DGS 在优化过程中周期性地增加和删除高斯，叫**自适应密度控制**（adaptive density control）[[1]](#ref-1)。

**什么时候增加：看视图空间的位置梯度。** 论文观察到两种需要增加高斯的情况都有一个共同的信号：高斯在图像上的二维中心 $$\mu'$$ 的梯度很大 [[1]](#ref-1)。

- **欠重建**（under-reconstruction）：某处有细节但没有高斯覆盖，附近的小高斯被损失拉着往那里移动；
- **过重建**（over-reconstruction）：一个大高斯盖住了一大片有变化的区域，不同的像素把它往不同方向拉。

做法是在每个高斯可见的每一步，记下 $$\lVert\partial\mathcal L/\partial\mu'\rVert$$，对可见的步数取平均；平均值超过阈值 $$\tau_{\text{pos}} = 0.0002$$ 的高斯需要增密。在官方代码里这个梯度是对 NDC 坐标（$$[-1, 1]$$ 的归一化图像坐标）求的，等于对像素坐标的梯度乘以 $$(w/2, h/2)$$，所以阈值和图像分辨率大致无关 [[4]](#ref-4)。

**怎样增加：小的克隆，大的分裂。** 用高斯最长轴的尺度 $$\max_i s_i$$ 和 $$0.01 \times$$（场景半径）比较 [[4]](#ref-4)：

- **克隆**（clone）：小高斯复制一份，参数完全相同。论文说新的一份沿位置梯度的方向移动 [[1]](#ref-1)；官方代码直接复制，之后的优化会把两份推开：原来那份带着累积的 Adam 动量，新的一份从零开始；两份深度相同，混合时一前一后，梯度也不同。高斯的总体积增加了。
- **分裂**（split）：大高斯换成两个小的：新的中心从原来的高斯里随机采样（把它当成一个概率分布），尺度除以 $$\varphi = 1.6$$，旋转、不透明度和颜色照抄 [[1]](#ref-1)。总体积大致不变，个数增加。

<figure class="gs-fig">
<svg viewBox="0 0 780 250" role="img" aria-label="自适应密度控制：欠重建时克隆小高斯，过重建时把大高斯分裂成两个">
  <text x="20" y="22" style="font-weight:600">欠重建：小高斯 → 克隆</text>
  <path d="M40 120 Q90 40 160 70 Q220 95 200 150 Q170 200 90 180 Q30 165 40 120 Z" fill="none" stroke="#101828" stroke-width="1.5"/>
  <ellipse cx="80" cy="130" rx="16" ry="10" fill="#9bb7f0" fill-opacity="0.8" stroke="#2f5d8a"/>
  <text x="120" y="230" class="sm" text-anchor="middle">黑线：真实的几何；只有一个小高斯</text>
  <path d="M225 120 L265 120" stroke="#475467" stroke-width="1.5" marker-end="url(#gsa)"/>
  <path d="M290 120 Q340 40 410 70 Q470 95 450 150 Q420 200 340 180 Q280 165 290 120 Z" fill="none" stroke="#101828" stroke-width="1.5"/>
  <ellipse cx="330" cy="130" rx="16" ry="10" fill="#9bb7f0" fill-opacity="0.8" stroke="#2f5d8a"/>
  <ellipse cx="365" cy="115" rx="16" ry="10" fill="#9bb7f0" fill-opacity="0.5" stroke="#2f5d8a" stroke-dasharray="3 2"/>
  <path d="M342 126 L355 119" stroke="#b42318" marker-end="url(#gsa)"/>
  <text x="370" y="230" class="sm" text-anchor="middle">复制一份，沿梯度方向移开；体积增加</text>
  <text x="500" y="22" style="font-weight:600">过重建：大高斯 → 分裂</text>
  <path d="M520 150 Q560 60 640 90 Q700 110 740 70" fill="none" stroke="#101828" stroke-width="1.5"/>
  <ellipse cx="630" cy="105" rx="95" ry="38" transform="rotate(-8 630 105)" fill="#f2a0a0" fill-opacity="0.45" stroke="#b42318"/>
  <path d="M630 150 L630 170" stroke="#475467" stroke-width="1.5" marker-end="url(#gsa)"/>
  <ellipse cx="585" cy="205" rx="45" ry="17" transform="rotate(-25 585 205)" fill="#f2a0a0" fill-opacity="0.7" stroke="#b42318"/>
  <ellipse cx="690" cy="195" rx="45" ry="17" transform="rotate(-10 690 195)" fill="#f2a0a0" fill-opacity="0.7" stroke="#b42318"/>
  <text x="640" y="240" class="sm" text-anchor="middle">两个新高斯：中心从原高斯中采样，尺度 ÷ 1.6</text>
</svg>
<figcaption>自适应密度控制的两种增密方式（按论文图 4 的思路重画）。左：几何没有被覆盖，小高斯被梯度拉向空白处，复制一份。右：一个大高斯盖住了有起伏的几何，分裂成两个更小的，各自去贴合一部分。</figcaption>
</figure>

**怎样删除：剪枝。** 每次增密的同时 [[1]](#ref-1)[[4]](#ref-4)：

- 不透明度低于 $$\epsilon_\alpha = 0.005$$ 的删掉，它们几乎透明，不影响画面；
- 第一次不透明度重置（3000 步）之后，还删掉在图像上半径超过 20 像素的，以及世界空间里最长轴超过场景半径 10% 的。

**不透明度重置。** 优化容易在相机附近留下“漂浮物”：一些半透明的高斯恰好能解释训练照片的某些像素，却不对应真实的几何，而且会不断被增密，数量越来越多。论文的对策是每 3000 步把所有高斯的不透明度压到很小（官方代码是 $$o \leftarrow \min(o, 0.01)$$）[[1]](#ref-1)[[4]](#ref-4)。真正需要的高斯会在接下来的几百步里重新变得不透明，多余的那些就留在低不透明度，被剪枝删掉。官方代码对白色背景的数据还在第 500 步额外重置一次。

**时间表。** 前 500 步只优化、不增密（warm-up），之后每 100 步做一次增密和剪枝，到第 15000 步为止；后半段的高斯个数固定，只做优化 [[4]](#ref-4)。每次增密之后，所有高斯的梯度统计清零重新累计。

这个机制是 3DGS 能从几万个稀疏点长成几百万个高斯、并且把它们放在正确位置上的关键。消融实验里去掉分裂，三个场景的平均 PSNR 从 26.05 降到 23.90；去掉克隆降到 25.91，影响主要在细小结构和收敛速度上 [[1]](#ref-1)。

### 6.4 学习率和训练日程

所有参数用一个 Adam 优化器，但每类参数有自己的学习率（官方代码当前的默认值 [[4]](#ref-4)）：

| 参数 | 学习率 | 说明 |
|---|---|---|
| 均值 $$\mu$$ | $$1.6\times10^{-4}$$ 指数衰减到 $$1.6\times10^{-6}$$，都乘场景半径 | 只有位置用衰减（和 Plenoxels 类似 [[1]](#ref-1)）；乘场景半径让它和场景的尺度无关 |
| 球谐第 0 阶 | $$2.5\times10^{-3}$$ | |
| 球谐第 1–3 阶 | $$2.5\times10^{-3}/20 = 1.25\times10^{-4}$$ | 高阶项变化慢，避免它们抢走漫反射颜色 |
| 不透明度 logit | $$0.025$$ | 2023 年发布的代码是 0.05，2024 年 8 月的更新改成 0.025 |
| 对数尺度 | $$5\times10^{-3}$$ | |
| 四元数 | $$10^{-3}$$ | |

其他设置：Adam 的 $$\epsilon = 10^{-15}$$（不是默认的 $$10^{-8}$$，因为有些梯度非常小）；训练 3 万步；每 1000 步球谐加一阶；论文还在一开始用 1/4 分辨率训练，第 250 步和 500 步各上采样一次，用于稳定 [[1]](#ref-1)。场景半径（代码里的 `cameras_extent`）是所有相机中心到它们平均位置的最大距离再乘 1.1。

论文表 1 里，3 万步在 Mip-NeRF 360 数据集上平均训练 41 分钟、PSNR 27.21 dB，Mip-NeRF 360 要 48 小时、27.69 dB；只训练 7000 步（6 分钟）就有 25.60 dB，和训练 7.5 分钟的 Instant-NGP（25.59）相当 [[1]](#ref-1)。

## 7. 实现

代码在 `code/gs/`：`gs.py` 是参数化、投影和光栅化，`train_gs.py` 是初始化、密度控制、损失和训练循环，`gs_checks.py` 是本节最后的检查，`figs.py` 画图。旋转和相机函数直接用[三维基础篇](/deep-learning/3d-basics/)的 `code/geom3d/`。

本文的光栅化器**不分图块**：每个像素看所有高斯，按全局深度排序后做 [式 (10)](#eq-10)。这样代码短，每一步都和公式一一对应，而且整个过程对所有参数可微，PyTorch 自动求导就够了。代价是内存和计算都是 $$P\times N$$，只适合几千到两万个高斯、100×100 左右的分辨率。

#### 最小版本：一个像素上的三个高斯

[第 5.1 节](#51-排序和-alpha-合成)手算的例子写成 PyTorch，可以直接核对每一步的数字：

```python
import torch

z = torch.tensor([2.0, 1.5, 3.0])                         # A, B, C 的深度
o = torch.tensor([0.8, 0.5, 0.9])                         # 学到的不透明度
delta = torch.tensor([[1.0, 0.5], [2.0, 0.0], [0.0, 0.0]])   # 像素 - 二维均值
var = torch.tensor([[4.0, 1.0], [2.0, 2.0], [9.0, 9.0]])     # 对角的二维协方差
rgb = torch.tensor([[0.9, 0.1, 0.1], [0.2, 0.4, 1.0], [0.1, 0.8, 0.2]])

G = torch.exp(-0.5 * (delta ** 2 / var).sum(-1))          # 二维高斯在像素上的值
alpha = o * G                                             # [0.623, 0.184, 0.900]
order = torch.argsort(z)                                  # 按深度从前往后：B, A, C
a, c = alpha[order], rgb[order]
T = torch.cumprod(torch.cat([torch.ones(1), 1 - a[:-1]]), 0)   # 透射率 [1, 0.816, 0.308]
w = T * a                                                 # 权重 [0.184, 0.508, 0.277]
print((w[:, None] * c).sum(0) + (1 - w.sum()))            # [0.5528, 0.3767, 0.3209]
```

### 7.1 协方差和球谐

[式 (2)](#eq-2) 和 [式 (3)](#eq-3)–[式 (4)](#eq-4)：

```python
def covariance(log_scales, quats):
    """(N, 3), (N, 4) -> (N, 3, 3). M = R S, Sigma = M M^T: symmetric PSD by construction."""
    R = quat_to_matrix(quats)
    M = R * torch.exp(log_scales)[..., None, :]   # R @ diag(s): scales the columns of R
    return M @ M.transpose(-1, -2)


def sh_basis(dirs, degree):
    """Real SH basis Y_lm(d) for unit directions (N, 3) -> (N, (degree + 1)^2)."""
    x, y, z = dirs.unbind(-1)
    out = [torch.full_like(x, SH_C0)]
    if degree > 0:
        out += [-SH_C1 * y, SH_C1 * z, -SH_C1 * x]
    if degree > 1:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        out += [SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (2 * zz - xx - yy),
                SH_C2[3] * xz, SH_C2[4] * (xx - yy)]
    if degree > 2:
        ...                                              # 7 个三次多项式，见 gs.py
    return torch.stack(out, -1)


def sh_to_rgb(sh, dirs, degree):
    """sh (N, K, 3) with K >= (degree + 1)^2, dirs (N, 3) unit -> rgb (N, 3), >= 0."""
    basis = sh_basis(dirs, degree)                                  # (N, (degree + 1)^2)
    rgb = (basis[..., None] * sh[:, :basis.shape[-1]]).sum(1) + 0.5
    return rgb.clamp(min=0.0)
```

`quat_to_matrix` 来自 `code/geom3d/rotations.py`，里面先做了归一化，所以 `quats` 可以是任意 4 维向量。`R * s[..., None, :]` 是把 $$R$$ 的第 $$i$$ 列乘以 $$s_i$$，等于 $$R\,\mathrm{diag}(s)$$，比构造对角矩阵再相乘省一次矩阵乘法。`sh` 的第二维总是存满 16 个系数，训练初期只用前 $$(L+1)^2$$ 个（[第 3.4 节](#34-球谐函数表示颜色)的逐阶增加）。

### 7.2 投影

[式 (5)](#eq-5)–[式 (8)](#eq-8)：

```python
def project(means, covs, K, w2c, W, H, near=0.2, eps2d=0.3):
    Rw, tw = w2c[:3, :3], w2c[:3, 3]
    p = means @ Rw.T + tw                                           # camera coordinates
    x, y, z = p.unbind(-1)
    zc = z.clamp(min=near)                                          # culled below anyway
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uv = torch.stack([fx * x / zc + cx, fy * y / zc + cy], -1)
    # Jacobian of (x, y, z) -> (u, v) at the mean; like the official code, evaluated with x/z
    # and y/z clamped to 1.3 x the half field of view, so Gaussians far outside stay stable
    limx, limy = 1.3 * 0.5 * W / fx, 1.3 * 0.5 * H / fy
    tx, ty = (x / zc).clamp(-limx, limx) * zc, (y / zc).clamp(-limy, limy) * zc
    o = torch.zeros_like(zc)
    J = torch.stack([fx / zc, o, -fx * tx / zc ** 2,
                     o, fy / zc, -fy * ty / zc ** 2], -1).reshape(-1, 2, 3)
    JW = J @ Rw                                                     # (N, 2, 3)
    cov2d = JW @ covs @ JW.transpose(-1, -2)
    cov2d = cov2d + eps2d * torch.eye(2, dtype=covs.dtype, device=covs.device)   # low-pass
    return uv, cov2d, z, z > near
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–4 行（世界到相机）**：从外参矩阵 `w2c` 拆出旋转 `Rw`（即正文里的 $$W$$）和平移 `tw`，通过 `means @ Rw.T + tw` 批量把 $$(N, 3)$$ 的世界坐标中心变换到相机坐标系，再拆出 `(x, y, z)`。
- **第 5–7 行（透视投影）**：先把深度 `z` 钳制到 `near`（默认 `0.2`）以上避免除零或反向投影产生 `NaN`（真正处于近平面后的高斯由返回值第 4 项 `z > near` 剔除），随后按 [式 (5)](#eq-5) 算出像素坐标 `uv`。
- **第 10–11 行（视场边界截断）**：`0.5 * W / fx` 与 `0.5 * H / fy` 分别是半视场角正切 $$\tan(\text{fov}_x/2)$$ 和 $$\tan(\text{fov}_y/2)$$；把 $$x/z$$、$$y/z$$ 钳制在 $$1.3$$ 倍以内再乘回 `zc` 得到 `tx, ty`，防止视野远外的高斯在计算雅可比第三列时把协方差拉爆。
- **第 12–14 行（局部仿射雅可比 $$J$$）**：按 [式 (6)](#eq-6) 把 6 个偏导项拼成 `(N, 6)` 后 `reshape` 为 `(N, 2, 3)` 的批量雅可比矩阵 `J`。
- **第 15–17 行（二维协方差与低通滤波）**：合并世界到相机的旋转得到 `JW = J @ Rw`，按 [式 (7)](#eq-7) 计算 `JW @ covs @ JW.transpose(-1, -2)`，再按 [式 (8)](#eq-8) 给对角线加上 `eps2d * I`（默认 `0.3`），保证极小高斯至少约 1 像素宽且矩阵严格正定。
- **第 18 行（返回值）**：返回二维中心 `uv`、二维协方差 `cov2d`、用于深度排序的 `z` 以及近平面剔除掩码 `z > near`。

</details>

`0.5 * W / fx` 是 $$\tan(\text{fov}_x/2)$$（主点在图像中心时）。返回的最后一项是“在近平面之前”的掩码，后面的光栅化只用这些高斯。

### 7.3 光栅化器

[式 (9)](#eq-9)、[式 (10)](#eq-10) 和[第 5.1 节](#51-排序和-alpha-合成)的三个数值细节。`_blend` 处理一批像素，`rasterize` 负责排序和分批：

```python
def _blend(pix, uv, conic, opacity, feats, bg, eps_alpha, max_alpha, t_min):
    """Alpha blending of N depth-sorted 2D Gaussians at P pixels. feats (N, C), bg (C,)."""
    d = pix[:, None, :] - uv[None]                                  # (P, N, 2)
    a, b, c = conic[:, 0, 0], conic[:, 0, 1], conic[:, 1, 1]
    power = -0.5 * (a * d[..., 0] ** 2 + c * d[..., 1] ** 2) - b * d[..., 0] * d[..., 1]
    alpha = opacity * torch.exp(power)                              # (P, N): alpha = o G(p)
    if max_alpha is not None:
        alpha = alpha.clamp(max=max_alpha)                          # keeps 1 - alpha > 0
    if eps_alpha:
        alpha = torch.where(alpha < eps_alpha, torch.zeros_like(alpha), alpha)
    if t_min:   # early termination: drop the one that would push T below t_min, and all later
        with torch.no_grad():
            keep = torch.cumprod(1 - alpha, 1) >= t_min
        alpha = alpha * keep
    T_incl = torch.cumprod(1 - alpha, 1)                            # T_{i+1}
    T = torch.cat([torch.ones_like(T_incl[:, :1]), T_incl[:, :-1]], 1)   # T_i = prod_{j<i}
    w = T * alpha                                                   # (P, N) blending weights
    out = w @ feats + T_incl[:, -1:] * bg                           # (P, C)
    return out, 1 - T_incl[:, -1]
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–6 行（二维高斯求值与 $$\alpha$$）**：广播计算 `P` 个像素到 `N` 个高斯中心的偏移 `d`，利用对称逆协方差 `conic` 的三个独立分量 `(a, b, c)` 展开二次型 `power`，按 [式 (9)](#eq-9) 乘上 `opacity` 得到 `(P, N)` 的不透明度矩阵 `alpha`。
- **第 7–10 行（数值截断与稀疏跳过）**：`alpha.clamp(max=max_alpha)` 把上限锁在 `0.99`，保证反向传播中 $$1 - \alpha$$ 远离 0；小于 `eps_alpha`（$$1/255$$）的极小贡献直接清零，与官方 CUDA 光栅化器保持一致。
- **第 11–14 行（提前终止）**：在 `torch.no_grad()` 下先算一遍透射率累乘，得到每个像素上首次跌破 `t_min`（$$10^{-4}$$）之前的前缀掩码 `keep`，将后续高斯的 `alpha` 置零，等价于 CUDA 循环里的 early termination。
- **第 15–17 行（透射率与混合权重）**：对过滤后的 `alpha` 重新沿深度维做 `cumprod(1 - alpha, 1)` 得到 $$T_{i+1}$$，右移一位并在首列补 1 得到 $$T_i = \prod_{j<i}(1 - \alpha_j)$$，两者相乘即混合权重 `w = T * alpha`。
- **第 18–19 行（颜色合成与累计不透明度）**：矩阵乘法 `w @ feats` 一次性完成所有像素的前景加权求和，加上穿透全部高斯的剩余透射率乘背景 `T_incl[:, -1:] * bg` 即 [式 (10)](#eq-10)；第二返回值 `1 - T_incl[:, -1]` 是像素总不透明度。

</details>

几点说明：

- `power` 就是 $$-\tfrac12 \Delta^\top\Sigma'^{-1}\Delta$$ 展开成 conic 的三个分量，和 CUDA 代码的写法相同。
- **提前终止的写法。** CUDA 代码是一个循环：一旦加上当前高斯后透射率会低于 $$10^{-4}$$ 就停止。写成张量运算时先算一遍累乘，`keep` 标出还没停止的那些；因为透射率单调不增，`keep` 一定是每行的一个前缀，把后面的 $$\alpha$$ 置零之后再算一次累乘，结果和循环完全一样。`keep` 不需要梯度。
- `w @ feats` 一次算出所有像素的颜色；`feats` 也可以是深度（得到深度图）或别的特征。

`rasterize` 先按深度排序（不可见的排到最后并去掉），把协方差求逆成 conic，再生成像素中心 `(i + 0.5, j + 0.5)`。像素多时分成若干批，求梯度时每批用 `torch.utils.checkpoint` 包起来，反向时重算这一批的中间结果，峰值内存只和一批的大小有关：

```python
    order = torch.argsort(torch.where(valid, depth, torch.full_like(depth, math.inf)))
    order = order[valid[order]]                                     # front to back, culled
    uv, cov2d, feats, opacity = uv[order], cov2d[order], feats[order], opacity[order]
    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = a * c - b * b
    conic = torch.stack([c, -b, -b, a], -1).reshape(-1, 2, 2) / det[:, None, None]  # inverse
```

`render` 把三步串起来：算协方差、投影、按 [式 (4)](#eq-4) 算每个高斯的颜色（方向是相机中心指向高斯中心）、用 3σ 半径剔除完全在图像外的高斯，再光栅化。它还返回投影后的中心 `means2d`（调用了 `retain_grad()`，反向之后 `.grad` 就是 $$\partial\mathcal L/\partial\mu'$$）和每个高斯的半径，供密度控制使用。

### 7.4 密度控制

[第 6.3 节](#63-自适应密度控制)。增删高斯时，Adam 的一阶、二阶矩也要跟着增删，否则参数和优化器状态的行数对不上。`GaussianAdam` 给每类参数一个参数组，`keep(mask)` 和 `append(new)` 同时修改参数和 Adam 状态（新高斯的状态从零开始），和官方代码的 `_prune_optimizer`、`cat_tensors_to_optimizer` 做的事相同。增密和剪枝：

```python
avg = self.grad / self.count.clamp(min=1)            # 平均的 |dL/dμ'|（NDC 单位）
high = avg >= p["grad_thresh"]                       # 0.0002
big = torch.exp(g["log_scales"]).max(-1).values > p["percent_dense"] * self.extent
clone, split = high & ~big, high & big
new = {k: g[k][clone] for k in NAMES}                # 克隆：原样复制
s = torch.exp(g["log_scales"][split]).repeat(2, 1)   # 分裂：每个变两个
R = quat_to_matrix(g["quats"][split]).repeat(2, 1, 1)
offs = (R @ (torch.randn_like(s) * s)[..., None])[..., 0]   # 从原高斯中采样的偏移
sp = {k: g[k][split].repeat(2, *[1] * (g[k].dim() - 1)) for k in NAMES}
sp["means"] = sp["means"] + offs
sp["log_scales"] = torch.log(s / 1.6)
opt.append({k: torch.cat([new[k], sp[k]]) for k in NAMES})
drop = ...   # 被分裂的原高斯、不透明度 < 0.005 的、（3000 步后）屏幕半径 > 20 或世界尺度过大的
opt.keep(~drop)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–4 行（判定克隆与分裂）**：将累计的视图空间 NDC 位置梯度范数除以可见步数得到 `avg`，筛出超过阈值 `0.0002` 的高梯度高斯 `high`；再按最长轴尺度是否超过 `percent_dense * extent`（默认场景半径的 1%）拆分为欠重建的小高斯 `clone` 与过重建的大高斯 `split`。
- **第 5 行（克隆）**：把 `clone` 掩码选出的所有参数字典字段原样复制成 `new`；后续训练中原始高斯带有历史 Adam 动量、新高斯动量为零，且深度排序一前一后，两者会自动分开。
- **第 6–8 行（分裂采样偏移）**：把待分裂高斯的尺度 `s` 与旋转矩阵 `R` 各重复 2 份（一分为二），用标准正态噪声乘以尺度再左乘旋转矩阵 `R @ (ε * s)`，即按[重参数化](/deep-learning/math-foundation/#53-重参数化)从原高斯分布 $$\mathcal N(0, \Sigma)$$ 中采样两个新中心的偏移 `offs`。
- **第 9–11 行（构造分裂新高斯）**：复制原高斯的全部属性，把中心加上随机偏移 `offs`，并把对数尺度更新为 `log(s / 1.6)`（尺度缩小为原来的 $$1/1.6$$），保持整体覆盖体积大致不变而局部更精细。
- **第 12–14 行（同步优化器与剪枝）**：先调用 `opt.append` 把克隆和分裂出的新高斯拼进参数张量，同时给 `GaussianAdam` 补零对齐一、二阶矩状态；再构造 `drop` 掩码（含已分裂的原高斯、几乎透明以及过大的高斯），调用 `opt.keep(~drop)` 同步删去参数与对应优化器状态行。

</details>

采样偏移 `R @ (ε * s)` 就是从 $$\mathcal N(0, \Sigma)$$ 采样（见[数学基础第 5.3 节](/deep-learning/math-foundation/#53-重参数化)）：$$\Sigma = (RS)(RS)^\top$$，所以 $$RS\epsilon$$（$$\epsilon$$ 是标准正态）的协方差正是 $$\Sigma$$。梯度统计在 `accumulate` 里累计：取 `means2d.grad`，乘以 $$(w/2, h/2)$$ 换算成 NDC 单位后取范数，只加到这一步可见的高斯上。

纯 PyTorch 后端还多了一条：高斯个数有上限（默认 2 万），超过上限时只增密梯度最大的那些。CUDA 后端没有这个限制。

### 7.5 训练循环

```python
for step in range(1, steps + 1):
    lr_pos = expon_lr(step, p["lr_pos"] * extent, p["lr_pos_final"] * extent, steps)
    opt.set_lr("means", lr_pos)
    if step % p["sh_every"] == 0:                     # 每 1000 步球谐加一阶
        deg = min(deg + 1, cfg["sh_degree"])
    if not perm:                                      # 每个 epoch 把训练视角打乱一次
        perm = torch.randperm(len(poses)).tolist()
    i = perm.pop()
    out = render_view(g, K, poses[i], W, H, deg, bg, backend)     # 整张图
    loss = loss_fn(out["image"], imgs[i], p["lambda_dssim"])      # 0.8 L1 + 0.2 (1 - SSIM)
    loss.backward()
    with torch.no_grad():
        if cfg["densify"] and step < p["densify_until"]:            # 15000
            dc.accumulate(out, W, H)
            if step > p["densify_from"] and step % p["densify_every"] == 0:   # 500, 100
                dc.densify_and_prune(opt, prune_big=step > p["reset_every"])
            if step % p["reset_every"] == 0 or step == p["densify_from"]:     # 3000；白背景
                dc.reset_opacity(opt)
    opt.step()
```

顺序和官方 `train.py` 一致：先反向，再用这一步的梯度做密度控制，最后才更新参数。增删高斯会换掉参数张量，新张量没有 `.grad`，所以做了增密的那一步 Adam 不更新任何高斯（官方代码也是这样）。从下一步起，克隆出的两份高斯 Adam 状态不同（新的一份从零开始），混合时又一前一后、梯度不同，两者就分开了。

`render_view` 根据 `--backend` 调用本文的 `render` 或 gsplat 的 `rasterization`，两者的相机约定相同（OpenCV、世界到相机的 `viewmats`、内参 `Ks`），gsplat 的球谐颜色同样是加 0.5 再截负值，低通滤波同样是 `eps2d=0.3`。

### 7.6 CUDA 实现：官方光栅化器和 gsplat

实际使用时都用 CUDA 实现：

- **官方的 [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization)** [[4]](#ref-4)：`forward.cu` 的 `preprocessCUDA` 每个线程处理一个高斯（协方差、投影、球谐颜色、半径和覆盖的图块数），`rasterizer_impl.cu` 生成键并调用 CUB 的基数排序、找每个图块的范围，`renderCUDA` 每个线程块处理一个图块；`backward.cu` 按[第 5.3 节](#53-反向传播)从后往前走一遍，并且手写了从 $$\Sigma'$$ 到 $$q$$、$$\hat s$$、$$\mu$$ 的所有梯度（论文附录 A），不经过自动求导。论文说训练时约 80% 的时间花在 Python 代码里，只有光栅化是 CUDA [[1]](#ref-1)。
- **[gsplat](https://github.com/nerfstudio-project/gsplat)** [[5]](#ref-5)：nerfstudio 团队重写的实现，数学上和官方一致（补充材料 [[6]](#ref-6) 给出了每一步的公式），接口是一个 Python 函数 `rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, ...)`；它更省显存、更快，并且集成了后续的很多改进（抗锯齿模式、绝对值梯度的增密、多卡训练等）。本文实验的 GPU 后端用它。

三者计算的是同一组公式：本文的 PyTorch 版对每个像素算所有高斯，CUDA 版对每个像素只算它所在图块的高斯，在 3σ 之外的高斯贡献本来就小于 $$1/255$$ 被跳过，所以结果只差这部分被截掉的尾巴。

### 7.7 代码检查

`gs_checks.py` 不做训练，只检查公式和代码是否一致，2 个 CPU 线程上约 1 秒：

```python
# 1. 背景里的手算例子；并和 NeRF 篇的 volume_render 比较（σδ = -ln(1 - α)）
img, acc = rasterize(torch.tensor([0.5, 0.5]) - delta, cov2, depth, rgb, opac, ...)
assert torch.allclose(img[0, 0], torch.tensor([0.5528, 0.3767, 0.3209]), atol=1e-4)
# 2. Σ = R S Sᵀ Rᵀ 对称、特征值等于 s²（1000 个随机的 ŝ 和未归一化的 q）；q 乘 5 不变
# 3. 光轴上的各向同性高斯：Σ' = ((f s / z)² + 0.3) I，中心投影到 (50, 50)，半径和解析值一致
# 4. 线性化和蒙特卡洛：20 万个样本逐点精确投影，经验协方差和 J W Σ Wᵀ Jᵀ 比较
# 5. 球谐基在球面上正交归一（40 万个随机方向）；第 0 阶的颜色和方向无关
# 6. 打乱高斯的输入顺序，渲染结果不变
# 7. torch.autograd.gradcheck：整个 render 对 μ、ŝ、q、ô、球谐系数（float64，4 个高斯）
# 8. 从后往前恢复 T_i = T_{i+1} / (1 - α_i) 的手写反向传播和自动求导比较
# 9. 键 (图块 << 32) | 深度的二进制位：一次排序等于先按图块、再按深度排序
# 10. 密度控制：3 个小高斯中 2 个梯度大 → 克隆 2 个；
#     3 个大高斯中 1 个 → 分裂成 2 个，尺度 ÷ 1.6
```

输出（`assets/3dgs/checks.json`，数字截断到 3–4 位）：

```text
example {'alpha_sorted': [0.1839, 0.6230, 0.9000], 'weights': [0.1839, 0.5084, 0.2769],
         'color': [0.5528, 0.3767, 0.3209], 'acc': 0.9692, 'vs_nerf': 1.2e-07}
covariance {'asym': 0.0, 'min_eig': 0.00084, 'eig_vs_s2': 4.5e-13, 'scale_q': 1.6e-13}
isotropic [{'z': 2.5, 's': 0.05, 'var': 7.849, 'cov_err': 3.6e-15, 'radius': 9,
            'radius_true': 9},
           {'z': 2.5, 's': 0.005, 'var': 0.375, 'radius': 3, 'radius_true': 3,
            'radius_3sigma': 2},
           {'z': 1.0, 's': 0.1, 'var': 189.0, 'radius': 42, 'radius_true': 42}]
ewa_vs_mc [{'scale': 0.02, 'sigma_px': [1.24, 0.65], 'rel_err': 0.0017,
            'mean_shift_px': 0.010},
           {'scale': 0.1, 'sigma_px': [6.19, 3.24], 'rel_err': 0.0038, 'mean_shift_px': 0.18},
           {'scale': 0.3, 'sigma_px': [18.6, 9.71], 'rel_err': 0.076, 'mean_shift_px': 1.85}]
sh {'n_basis': 16, 'gram_max_err': 0.0043, 'dc_roundtrip': 0.0}
order {'max_diff': 0.0}
gradcheck {'passed': True, ...}
back_to_front {'d_alpha_err': 1.1e-16, 'd_color_err': 1.1e-16}
tile_keys {'same_order': True}
densify {'clone': 2, 'split': 1, 'dropped': 1, 'n_after': 9,
         'split_scale_ratio': [1.6, 1.6, 1.6], 'adam_state_rows': 9}
all checks passed
```

几点说明：

- **第 1 项**和背景的手算结果一致；用 $$\sigma_i\delta_i = -\ln(1 - \alpha_i)$$ 代入 NeRF 篇的 `volume_render`（3 个点、段长 1），颜色相差 $$1.2\times10^{-7}$$（float32 的舍入），说明两者是同一个合成公式。
- **第 2 项**：最小特征值 0.00084 大于 0，所有特征值和 $$e^{2\hat s}$$ 一致到 $$10^{-13}$$，验证了[第 3.2 节](#32-协方差旋转和缩放)的“$$s_i$$ 是主轴标准差”。四元数乘 5 之后协方差不变，说明归一化生效。
- **第 3 项**：二维协方差和解析值一致到 $$10^{-15}$$。半径按官方的写法计算（圆形时根号内取 0.1），第二个高斯标准差只有 0.61 像素，纯 3σ 是 2 像素，官方写法给出 3 像素，代码和官方写法一致。
- **第 4 项**定量地给出了[第 4.2 节](#42-透视投影的局部线性化)的线性化误差：投影后约 1 像素大的高斯，协方差的相对误差 0.17%；约 19 像素时 7.6%，样本的均值也偏离投影中心 1.85 像素。
- **第 5 项**：16 个基函数两两内积的蒙特卡洛估计和单位矩阵最大相差 0.0043，在抽样误差范围内，说明 `sh_basis` 的常数和官方代码一致、确实是正交归一的。
- **第 7、8 项**：自动求导通过有限差分检查（为了可导，检查时关掉了 0.99 和 $$1/255$$ 两处截断以及提前终止）；按[第 5.3 节](#53-反向传播)从后往前恢复透射率的手写反向和自动求导一致到 $$10^{-16}$$。
- **第 10 项**：克隆保留原高斯，分裂删掉原高斯、加两个；增密后 Adam 状态的行数和参数一致。

另外，`train_gs.py` 的四个设置都用一个 4 张 24×24 图的小场景各跑了 6 步，只确认初始化、两次增密、不透明度重置和评测的代码路径能走通、形状正确，没有训练意义。

## 8. 实验

本节在 [NeRF 篇第 9 节](/deep-learning/nerf/#9-实验)的同一个合成场景上训练 3DGS，做三组对照：有无自适应密度控制、球谐 0 阶和 3 阶、随机初始化和点云初始化，并和 NeRF 比较质量和速度；[第 8.6 节](#86-为什么-psnr-比-nerf-低-6-db真值图的锯齿)再用一组对照实验解释 3DGS 在这里 PSNR 低于 NeRF 的原因。所有实验均在单张 NVIDIA A100-SXM4-80GB GPU 上运行完成（gsplat 后端 4 个设置各 30,000 步共约 15 分钟，纯 PyTorch 光栅化对照约 68 分钟，单卡独占未共享）。

### 8.1 场景和设置

**场景**：NeRF 篇的 `code/nerf/scene.py`：$$[-1, 1]^3$$ 内一块 8×8 的黑白棋盘格底板、一个红色球、一个蓝色方块和一根细长的黄色柱子，白色背景，球上有随视角移动的 Blinn-Phong 高光。训练和测试视角、分辨率都和 NeRF 篇完全相同，结果可以直接比较。

| 项 | 设置 |
|---|---|
| 图像 | 100×100；训练 100 张，测试 8 张（另一组随机视角），和 NeRF 篇相同 |
| 点云初始化 | 从训练视角的真实深度反投影出 5000 个表面点，加标准差 0.01 的噪声，颜色取自照片。这是 SfM 点云的替代：位置比真实的 SfM 点准、分布也更均匀 |
| 随机初始化 | 在 $$[-1.2, 1.2]^3$$ 内均匀取 10 万个高斯（PyTorch 后端 2 万个），颜色接近灰色。官方代码对 Blender 合成数据是在 $$[-1.3, 1.3]^3$$ 内取 10 万个、颜色接近灰色，这里按本场景 $$[-1, 1]^3$$ 的范围把立方体取小一点 |
| 训练 | 3 万步，每步一张随机训练图；学习率、增密阈值、时间表全部用官方默认值（[第 6.3–6.4 节](#63-自适应密度控制)）；白色背景 |
| 后端 | gsplat（主要结果）；本文的 PyTorch 光栅化器只跑完整设置作为对照（高斯数上限 2 万） |
| 指标 | 8 个测试视角的平均 PSNR、SSIM；最终的高斯个数；训练时间；渲染一张测试图的时间 |

和论文相比，图像小了约 8 倍，场景也简单得多。100×100 的图像上一个高斯往往只占几个像素，官方的一些阈值（屏幕半径 20 像素的剪枝、0.0002 的梯度阈值）是按约 1000 像素宽的图像调的；梯度阈值换算到 NDC 后大致和分辨率无关，但不保证在这个分辨率下仍是最合适的值，这里不做调参，全部用默认值。

### 8.2 四个设置

| 设置 | 初始化 | 自适应密度控制 | 球谐阶数 | 每个高斯的参数 | 对应论文的消融 |
|---|---|---|---|---|---|
| `full` | 点云 | 有 | 3 | 59 | 完整模型 |
| `no_densify` | 点云 | 无（不克隆、不分裂、不剪枝、不重置） | 3 | 59 | 去掉 clone 和 split（论文分别去掉） |
| `sh0` | 点云 | 有 | 0 | 14 | No-SH |
| `random_init` | 随机 | 有 | 3 | 59 | Random Init |

另外，`train_gs.py compare` 在同一组测试视角上测 NeRF 篇训练好的完整模型的渲染时间；NeRF 的测试 PSNR 和训练时间直接读 NeRF 篇实验的 `assets/nerf/full.json`。

### 8.3 预期

下面是根据前面的分析和论文的结果做的预期，不是实验结果：

- **`no_densify` 应该明显最差。** 高斯个数固定在初始的 5000 个，只能靠移动、变形去覆盖整个场景。棋盘格的格子边界、细柱子和球的轮廓需要很多小高斯，预计会变模糊。论文里分别去掉分裂、克隆，平均 PSNR 从 26.05 降到 23.90 和 25.91；这里两者都去掉，场景也简单得多，差距的大小不好预估。
- **`sh0` 主要影响球上的高光。** 场景里只有球的高光随视角变化，其余都是漫反射，所以 PSNR 的差别预计很小，要看渲染图上的高光区域：0 阶时高光要么被平均成一块固定的亮斑，要么被几个半透明的高斯“伪造”出来。它的参数量只有完整模型的 $$14/59 \approx 24\%$$。论文里在真实场景上去掉球谐，平均 PSNR 从 26.05 降到 25.35。这和 NeRF 篇里“无视角输入”的对照是同一个问题，可以放在一起看。
- **`random_init` 在这个场景上应该和 `full` 接近。** 论文说合成数据上随机初始化也能达到最好的结果（[第 6.1 节](#61-初始化)），因为相机从四面八方覆盖物体、背景是干净的白色。可能的差别是收敛慢一些，以及在训练视角覆盖不到的地方（比如底板下面）留下一些漂浮物。
- **和 NeRF 比**：质量预计在同一水平，训练时间预计短一到两个数量级，渲染时间的差距更大：NeRF 渲染一张 100×100 的图要查询网络 $$10^4 \times 256 \approx 2.6\times10^6$$ 次，3DGS 只是一次光栅化。具体的数字要等实验。

### 8.4 结果

| 设置 | 测试 PSNR（8 视角） | SSIM | 最终高斯个数 | 训练时间（3 万步） | 渲染一张图 |
|---|---:|---:|---:|---:|---:|
| `full`（完整，gsplat） | **24.88 dB** | **0.9639** | 72,939 | 248 s | 2.6 ms |
| `no_densify`（无密度控制） | 24.36 dB | 0.9575 | 5,000 | 148 s | 1.1 ms |
| `sh0`（球谐 0 阶） | 24.73 dB | 0.9621 | 73,908 | 239 s | 2.8 ms |
| `random_init`（随机初始化） | 24.26 dB | 0.9601 | 91,259 | 281 s | 2.9 ms |
| `full_torch`（纯 PyTorch 光栅化） | 24.54 dB | 0.9601 | 19,990 | 4063 s | 32.8 ms |

![3DGS 四个消融设置的渲染对比](/deep-learning/assets/3dgs/renders.png)

*图 8.1：两个测试视角下的真实图像（Ground truth）与四个消融设置（Full、No densify、SH deg 0、Random init）的渲染结果。*

![3DGS 测试 PSNR 与高斯数量随训练步数的变化](/deep-learning/assets/3dgs/curves.png)

*图 8.2：左图为 30,000 步内测试 PSNR 的变化（虚线为 NeRF 完整模型 31.24 dB；3k、6k、9k、12k 步的四个尖谷来自周期性不透明度重置 `opacity reset`），右图为对数坐标下的高斯个数变化。*

几个值得注意的实测现象：

1. **曲线在 3k、6k、9k、12k 步的骤降不是发散，而是 `opacity reset`**：每隔 3000 步重置不透明度时，画面瞬间变淡导致该步评测掉到 ~8–10 dB，随后几百步内立刻拉回 24+ dB，15,000 步停止增密后曲线趋于平直。
2. **四个设置的 PSNR 挤在 24.3–24.9 dB 之间，差距比预期小得多**：`no_densify` 只靠初始 5000 个表面点就能拿到 24.36 dB（比 `full` 仅低 0.52 dB），`random_init` 用了更多高斯（91,259 vs 72,939）也只到 24.26 dB，`sh0` 只降了 0.15 dB（场景高光区域占比很小）。[第 8.6 节](#86-为什么-psnr-比-nerf-低-6-db真值图的锯齿)会说明，这四个数字都被同一个上限压住了：误差几乎全部来自真值图边缘的锯齿，增加高斯救不了；换成抗锯齿的真值图后，增密的作用从 0.5 dB 变成 1.7 dB。
3. **纯 PyTorch 光栅化器 vs gsplat**：两者 PSNR 仅差 0.34 dB，验证了本文手写光栅化器的数值正确性；但由于没有 CUDA 分块并行，训练慢了约 16×（4063 s vs 248 s），渲染慢了约 12.6×（32.8 ms vs 2.6 ms），且受限于 2 万高斯上限与梯度统计差异，最终停在 19,990 个高斯。

### 8.5 和 NeRF 的比较

同一张 A100-80GB 显卡、同一组 100×100 训练与测试视角下：

| 方法 | 测试 PSNR | 训练时间 | 渲染一张图 | 模型规模（fp32 近似） |
|---|---:|---:|---:|---:|
| NeRF 完整模型（2 万步，PyTorch MLP） | **31.24 dB** | 1086 s | 251.0 ms | ~4.5 MB（1.19M 参数） |
| 3DGS 完整模型（3 万步，gsplat） | 24.88 dB | **248 s（快 4.4×）** | **2.6 ms（快 ~97×）** | ~16.4 MB（72,939 × 59 float） |

**3DGS 的 PSNR（24.88 dB）比 NeRF（31.24 dB）低 6.4 dB**，和第 8.3 节“质量在同一水平”的预期不符。原因不在 3DGS 的优化，而在真值图本身：它每个像素只从中心发一条射线，边缘全是硬锯齿，NeRF 也是每像素一条射线，能把锯齿照抄下来，3DGS 画出的边缘是平滑的。下一节给出诊断和对照实验：把真值图换成抗锯齿的版本后，3DGS 是 36.86 dB，NeRF 是 36.24 dB，两者回到同一水平。

速度对比仍要注意两点：NeRF 的训练是 2 万步 × 2048 条射线（约 4000 万像素），3DGS 是 3 万步 × 整张图（3 亿像素）；NeRF 的渲染用的是未做 CUDA 加速的纯 PyTorch MLP。所以 **~97× 的渲染加速**主要反映“逐射线 MLP 查询”与“CUDA 分块光栅化”之间的量级差距。

### 8.6 为什么 PSNR 比 NeRF 低 6 dB：真值图的锯齿

`scene.py` 生成真值图时，每个像素只从像素中心发一条射线，取交点处的颜色。于是棋盘格的格线、方块和柱子的轮廓、物体和白色背景的交界，在图上都是一个像素一级的硬台阶（锯齿），台阶的位置随视角变化。真实相机的一个像素记录的是它覆盖的那一小块区域的平均颜色，落在边缘上的像素是两边颜色的混合。

两种方法面对这样的真值图，处境不一样：

- NeRF 渲染时同样是每个像素一条中心射线，只要学到的几何和颜色是对的，就会在同样的位置画出同样的台阶。
- 3DGS 的每个高斯投影后都要和方差 0.3 像素² 的低通滤波器卷积（[第 4.4 节](#44-低通滤波)），屏幕上最窄也有约 0.55 像素的标准差，边缘总是平滑过渡，画不出一个像素宽、而且随视角跳动的硬台阶。

**诊断**（`code/gs/aliasing.py diag`，直接用第 8.4 节训练好的两个完整模型）。把测试图中颜色跳变超过 0.1、深度跳变超过 0.05，以及物体和背景交界处的像素记为“边缘像素”，约占全部像素的 20%。另外，用每个像素 4×4 = 16 条均匀分布的射线取平均，生成一份**超采样真值**，它近似像素面积上的积分，也就是抗锯齿后的图像。

| 指标（8 个测试视角） | 3DGS | NeRF |
|---|---:|---:|
| 训练视角的 PSNR（前 8 张） | 27.00 dB | 36.25 dB |
| 测试视角的 PSNR | 24.88 dB | 31.24 dB |
| 边缘像素占总平方误差的比例 | 99.3% | 96.0% |
| 边缘像素上的 PSNR | 17.97 dB | 24.48 dB |
| 其余 80% 像素上的 PSNR | **45.20 dB** | 44.14 dB |
| 和超采样真值比的 PSNR | **28.65 dB** | 25.03 dB |

![锯齿真值图上 3DGS 和 NeRF 的误差分布](/deep-learning/assets/3dgs/aliasing_diag.png)

*图 8.3：第 0 个测试视角。从左到右：每像素一条射线的真值图、3DGS 和 NeRF 的渲染、两者的逐像素误差（RMS，0–0.5）、边缘像素。3DGS 的误差几乎全部沿着格线和轮廓分布，NeRF 只有零星的几个点。*

从表里可以读出三点：

1. 3DGS 连训练视角都只有 27 dB，所以问题不是过拟合，也不是新视角泛化差，而是它**画不出**这种图。
2. 3DGS 99% 的误差都在边缘像素上。在其余 80% 的像素上，3DGS 反而比 NeRF 略好（45.2 vs 44.1 dB）。
3. 超采样真值和原真值之间只有 24.59 dB，锯齿本身就相当于这么大的误差。3DGS 的渲染和超采样真值更接近（28.65 dB，高于对原真值的 24.88 dB），NeRF 正好相反（25.03 dB，低于 31.24 dB）。也就是说，3DGS 学到的更像抗锯齿后的图，NeRF 学到的是带锯齿的图。

**对照实验**（`aliasing.py make` 和 `aliasing.py train`）。相机位姿、点云初始化用的深度、全部超参数都不变，只把训练图和测试图都换成超采样的版本，重新训练 3DGS 的 `full`、`no_densify` 和 NeRF 的完整模型。跑之前的预期是：3DGS 明显上升；NeRF 会下降，因为每个像素一条射线拟合不了区域平均的颜色，这正是 mip-NeRF 要解决的问题（[NeRF 篇第 10.1 节](/deep-learning/nerf/#101-抗锯齿mip-nerf)）。

| 设置 | 原真值（每像素 1 条射线） | 超采样真值（每像素 16 条射线） |
|---|---:|---:|
| 3DGS `full` | 24.88 dB（SSIM 0.9639） | **36.86 dB**（SSIM 0.9964） |
| 3DGS `no_densify` | 24.36 dB | 35.18 dB |
| NeRF 完整模型 | 31.24 dB | 36.24 dB |

- **3DGS 提高了 12 dB**，比 NeRF 高约 0.6 dB。第 8.3 节“质量在同一水平”的预期，在抗锯齿的真值图上成立。
- **增密的作用从 0.52 dB 变成 1.68 dB。** 原真值图上增密几乎没用，是因为误差都在边缘、来自低通滤波，加再多高斯也去不掉。
- **NeRF 没有像预期那样下降，反而升了 5 dB。** 一个可能的解释（没有单独验证）：这里所有图像分辨率相同、相机到场景中心的距离都是 2.7，每个像素覆盖的区域大小差不多，一个平滑的场在像素中心的取值就能很好地近似像素平均；mip-NeRF 要解决的是分辨率和远近变化很大时的情况，这里没有出现。反过来，NeRF 在原真值上的 31.24 dB 说明它也没能完全复现锯齿，只是损失比 3DGS 小得多。

结论：在这个场景上，3DGS 和 NeRF 的 PSNR 差距是评测方式造成的。每个像素一条射线生成的真值图，偏向同样在像素中心采样的方法。真实相机的照片是像素面积上的积分，更接近超采样的版本；论文里两者质量相当的结论，也是在真实照片上得到的。

### 8.7 局限

- 真值图是每个像素一条射线生成的（[第 8.6 节](#86-为什么-psnr-比-nerf-低-6-db真值图的锯齿)），第 8.4、8.5 节的 PSNR 因此偏向 NeRF；超采样的对照实验只跑了 `full`、`no_densify` 和 NeRF 完整模型。
- 场景很简单：几何形状规整，只有一块高光，没有复杂的材质、半透明物体和大范围的背景，3DGS 在真实场景上的优势（尤其是无界的背景、细小的植被）和问题（漂浮物、视角外推时的伪影）在这里都体现不出来。
- 点云初始化用了真实深度，比真实的 SfM 点云好得多，所以“随机 vs 点云”的差距会比真实场景大，也可能反过来比真实场景小（真实 SfM 点云有噪声和空洞）。
- 每个设置只跑一个种子。结果出来后，差距小于约 0.3 dB 的比较不应下结论。

## 9. 后续发展

3DGS 发表之后，三维视觉的大量工作转向了高斯表示。下面每个方向只举一两个代表作。

### 9.1 抗锯齿：Mip-Splatting

3DGS 在训练时的分辨率和相机距离下效果很好，换一个尺度就会出问题：拉远相机（高斯在图像上变小），[第 4.4 节](#44-低通滤波)的 0.3 低通滤波把它们撑大、不透明度却没变，画面变粗变亮；拉近相机（高斯变大），训练时被“撑大”掩盖的细小高斯露了出来，出现高频的伪影。Mip-Splatting [[12]](#ref-12) 做了两处改动：在三维空间给每个高斯加一个**三维平滑滤波器**，按训练视角的采样频率限制它能表示的最高频率；把 0.3 的膨胀换成一个近似像素盒形滤波的**二维 Mip 滤波器**，并按协方差的变化相应地调整不透明度。gsplat 的 `rasterize_mode="antialiased"` 就是后一种做法。

### 9.2 更准的几何：2DGS

三维高斯是“体积”的，表面附近有一层厚度，从高斯里提取网格和法向并不准确；而且[第 5.1 节](#51-排序和-alpha-合成)的排序和[第 4.2 节](#42-透视投影的局部线性化)的线性化都是近似，不同视角下同一个高斯的深度不完全一致。2DGS [[13]](#ref-13) 把每个基元压成一个有朝向的**二维高斯圆盘**（面元，surfel），用射线和圆盘平面的精确交点代替线性化的投影，再加上深度失真和法向一致性两个正则项，几何（深度、法向、提取出的网格）明显比 3DGS 准确。

### 9.3 压缩

一个场景几百 MB（[第 3.5 节](#35-一个高斯的全部参数)）是 3DGS 落地的主要障碍之一，而大部分存储在球谐系数上。Compact 3DGS [[14]](#ref-14) 学一个掩码去掉对画面贡献小的高斯，用一个哈希网格表示随视角变化的颜色代替逐高斯的球谐系数，并用多级码本的向量量化（R-VQ，每一级量化上一级剩下的误差）表示几何属性，再加上量化（见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)）和熵编码，存储比 3DGS 小 25 倍以上。LightGaussian [[15]](#ref-15) 按每个高斯对所有训练视角的总贡献剪枝，把高阶球谐蒸馏成低阶，再做向量量化，标题里给出的是约 15 倍的压缩，渲染速度也更快。

### 9.4 动态场景

静态场景的高斯固定不动；视频或动作捕捉的场景需要让高斯随时间变化。Dynamic 3D Gaussians [[16]](#ref-16) 在多相机拍摄的视频上逐帧优化每个高斯的位置和旋转，颜色、尺度、不透明度在所有帧共享，并用局部刚性等物理先验约束相邻高斯一起运动，副产品是每个高斯在三维空间里的稠密轨迹。4DGS [[17]](#ref-17) 则保留一组“标准空间”里的三维高斯，用一个基于多分辨率平面分解（HexPlane）的形变场预测任意时刻每个高斯的位置、旋转和尺度的偏移，在单目或多目视频上都能实时渲染。

### 9.5 数字人：高斯 avatar

数字人需要的是**可驱动**的高斯：给一个新的表情或姿态，高斯要跟着动。最常见的思路是把高斯绑定到一个参数化的人体或人脸模型上，借用模型的骨骼和蒙皮（见[三维动画篇第 4 节](/deep-learning/3d-animation/#4-线性混合蒙皮)的线性混合蒙皮）。GaussianAvatars [[18]](#ref-18) 把每个高斯“挂”在 FLAME（见[数字人基础篇第 5.1 节](/deep-learning/talking-head-basics/#51-公式与组成)）人脸网格的一个三角形上：高斯的位置、旋转、尺度都定义在这个三角形的局部坐标系里，FLAME 的表情和姿态参数驱动网格变形，三角形带着它上面的高斯一起移动和旋转；增密时新高斯继承父高斯所在的三角形。高斯在三角形局部坐标里的位置、旋转和尺度都是可学习的，所以能表示网格本身表示不了的细节。全身的方法如 HUGS [[19]](#ref-19) 把高斯放在 SMPL（见[三维动画篇第 8.3 节](/deep-learning/3d-animation/#83-smpl把它们串成一个可微的人体模型)）的标准姿态空间里，每个高斯学一组蒙皮权重，用线性混合蒙皮变换到目标姿态，再用 3DGS 的光栅化渲染。这类方法继承了 3DGS 的实时渲染，从一段视频就能训练出一个可以实时驱动的数字人。

### 9.6 生成

高斯也被用作三维生成的输出表示。DreamGaussian [[20]](#ref-20) 用二维扩散模型的分数蒸馏采样（SDS，见[三维生成全景篇第 3.2 节](/deep-learning/3dgen-overview/#32-sds-的推导)）直接优化一组三维高斯，配合逐步增密，几分钟内从一张图或一段文字得到一个三维物体，再提取网格并精修纹理。LGM [[21]](#ref-21)（另见[三维生成全景篇第 5.3 节](/deep-learning/3dgen-overview/#53-lgm多视角到-3d-高斯)）走前馈路线：先用多视角扩散模型（见[三维生成全景篇第 4 节](/deep-learning/3dgen-overview/#4-路线二多视角扩散)）生成物体的几张多视角图像，再用一个 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)）从这些图像**直接预测**每个像素对应一个高斯的参数，一次前向传播（几秒）就得到整个物体的高斯表示，不需要逐个物体优化。

### 9.7 下一篇

3DGS 用一组离散的、没有结构的基元表示场景，换来了速度，也带来了存储大、难以和神经网络结合（一个场景几百万个高斯，不是一个规整的张量）的问题。另一条路是保留 NeRF 的“场”，但把它存进规整的、可以插值的显式结构里：体素网格、多分辨率哈希网格，以及用三张二维特征平面表示三维空间的 Triplane。后者是很多三维生成和数字人模型的主干。下一篇 [Triplane 篇](/deep-learning/triplane/)（显式与混合表示：体素、哈希网格与 Triplane）会讲这些表示。

## 10. 总结

| 环节 | 做法 | 要点 |
|---|---|---|
| 表示 | 一组三维高斯，每个 59 个参数 | 显式、可增删；场景几十万到几百万个高斯，模型几百 MB |
| 协方差 | $$\Sigma = RSS^\top R^\top$$，$$R$$ 来自归一化的四元数，$$S = \mathrm{diag}(e^{\hat s})$$ | 任意参数值都给出合法（正定）的协方差；$$s_i$$ 是主轴标准差 |
| 颜色 | 3 阶球谐，每个通道 16 个系数，$$c = \sum k Y(d) + 0.5$$ | 第 0 阶是漫反射；每 1000 步加一阶 |
| 投影 | $$\Sigma' = JW\Sigma W^\top J^\top + 0.3I$$ | 透视投影在高斯中心处线性化（EWA）；去掉深度维就是沿视线积分 |
| 混合 | $$\hat C = \sum c_i\alpha_i\prod_{j<i}(1-\alpha_j) + T_{N+1}c_{\text{bg}}$$，$$\alpha = o\,G'(p)$$ | 和 NeRF 的离散体渲染同一个公式；按中心深度排序是近似 |
| 光栅化 | 16×16 图块，键 = 图块编号 \| 深度，一次基数排序，每个图块一个线程块 | 每个像素只看附近的高斯；提前终止 |
| 反向 | 从后往前，$$T_i = T_{i+1}/(1-\alpha_i)$$，$$\partial\hat C/\partial\alpha_i = T_i(c_i - S_i)$$ | 每个像素只存最终透射率；所有参与混合的高斯都有梯度 |
| 初始化 | SfM 稀疏点云；合成数据可以随机 | 真实场景上随机初始化明显变差 |
| 损失 | $$0.8\,\mathcal L_1 + 0.2\,(1 - \mathrm{SSIM})$$，每步一整张图 | |
| 密度控制 | 平均 $$\lVert\partial\mathcal L/\partial\mu'\rVert > 0.0002$$：小的克隆、大的分裂（尺度 ÷ 1.6）；剪掉 $$o < 0.005$$；每 3000 步重置不透明度 | 第 500–15000 步每 100 步一次 |
| 结果（论文） | Mip-NeRF 360 数据集：27.21 dB、41 分钟、134 FPS；Mip-NeRF 360：27.69 dB、48 小时、0.06 FPS | 质量相当，训练快约 70 倍，实时渲染 |

## 11. 自检

1. 3DGS 的一个高斯有哪些参数，各用什么激活函数或处理？合计多少个数？
2. 为什么不直接优化协方差矩阵的 6 个元素？证明 $$RSS^\top R^\top$$ 一定半正定，并说明 $$s_i$$ 和 $$R$$ 的几何含义。
3. 四元数不适合做神经网络的输出（三维基础篇第 8 节），为什么 3DGS 用四元数表示旋转没有问题？
4. 球谐函数第 0 阶代表什么？给定一个点的颜色 $$c$$，第 0 阶系数应该初始化成多少？3 阶球谐每个高斯要多少个系数？
5. 推导透视投影 $$(f_x x/z + c_x, f_y y/z + c_y)$$ 的 Jacobian，写出二维协方差的公式。这个近似在什么情况下误差大？
6. EWA 原文算出 $$3\times3$$ 的矩阵后去掉第三行第三列，为什么这样做是对的？
7. 二维协方差加 $$0.3I$$ 起什么作用？它带来了什么问题，后来的哪个工作改进了它？
8. 用背景的数值例子说明为什么必须按深度排序。3DGS 的排序为什么只是近似的？
9. 比较 3DGS 的 alpha 合成和 NeRF 的离散体渲染：哪些相同，哪些不同？
10. 分块光栅化的键是怎样构成的？为什么一次基数排序就能让每个图块内部按深度排好？它比“每个像素看所有高斯”快在哪里？
11. 反向传播时，官方实现每个像素只存最终透射率，怎样恢复每个高斯处的 $$T_i$$？为什么 $$\alpha$$ 要截到 0.99？
12. 自适应密度控制用什么信号判断哪里需要增加高斯？克隆和分裂分别针对什么情况、怎样做？不透明度重置解决什么问题？

<details markdown="1">
<summary>参考答案</summary>

1. 均值 3 个（无激活）、四元数 4 个（使用前归一化）、对数尺度 3 个（取指数）、不透明度 logit 1 个（sigmoid）、球谐系数 48 个（按式 (4) 加 0.5、截掉负值），共 59 个。
2. 梯度下降无法保证更新后的矩阵仍然半正定，非法的协方差没有几何意义，投影和求逆也会出错。记 $$M = RS$$，$$v^\top\Sigma v = \lVert M^\top v\rVert^2 \ge 0$$。又 $$\Sigma R = RS^2$$，所以 $$R$$ 的三列是三根主轴的方向（特征向量），$$s_i^2$$ 是对应的特征值，$$s_i$$ 是沿主轴的标准差。
3. 网络输出旋转时，网络是一个连续函数，要拟合所有旋转，而 4 维及以下的旋转表示都不连续，在不连续点附近必然出错。3DGS 里四元数是被直接优化的参数，每个高斯只在自己当前的值附近小步移动，不需要一个函数覆盖所有旋转；用之前先归一化，所以任意 4 个数都对应一个合法旋转。
4. 第 0 阶是常数基函数 $$C_0 = 1/(2\sqrt\pi)$$，表示和方向无关的漫反射颜色。由 $$c = C_0 k_{00} + 0.5$$，$$k_{00} = (c - 0.5)/C_0$$。3 阶每个通道 16 个，三个通道 48 个。
5. $$J = \begin{pmatrix}f_x/z & 0 & -f_x x/z^2\\ 0 & f_y/z & -f_y y/z^2\end{pmatrix}$$，$$\Sigma' = JW\Sigma W^\top J^\top$$（再加 $$0.3I$$），$$W$$ 是世界到相机的旋转。它是在高斯中心处的一阶展开，高斯越大、离相机越近、离光轴越远，二阶项越大，误差越大（本文的检查：投影后约 19 像素的高斯协方差误差约 7.6%）。
6. 多元高斯的边缘分布就是去掉对应的行和列。去掉深度维等于把三维高斯沿视线积分掉，得到它在图像平面上的足迹，这正是体积 splatting 对一个核在屏幕上的贡献的定义；在局部线性近似下射线平行，这个积分是精确的。
7. 它相当于和一个方差 0.3 像素² 的二维高斯低通滤波器卷积（EWA 的重采样滤波器），让极小的高斯至少有约一个像素大，减少锯齿和闪烁。问题是只改了形状没有调整不透明度，换分辨率或相机距离渲染时画面变粗变亮或出现伪影；Mip-Splatting 用三维平滑滤波器和二维 Mip 滤波器改进了它。
8. 例子里按深度 B、A、C 混合得到 $$(0.553, 0.377, 0.321)$$，按输入顺序 A、B、C 混合得到 $$(0.633, 0.342, 0.218)$$：前面的东西挡住后面的东西，顺序不同遮挡关系就不同。3DGS 对整张图按高斯中心的深度只排一次序，所有像素共用；两个互相穿插的高斯在某些像素上的真实前后关系可能和中心深度相反，视角变化时顺序还会突然交换（popping）。
9. 相同：都是 $$\sum_i c_i\alpha_i\prod_{j<i}(1-\alpha_j)$$ 加背景项，从前往后合成，可以提前终止，梯度形式也相同。不同：NeRF 的 $$\alpha$$ 由射线上采样点的密度和段长算出，顺序沿射线精确，每个点要查一次 MLP，空的地方也要采样；3DGS 的 $$\alpha$$ 是不透明度乘二维高斯在像素上的值，顺序按高斯中心深度近似，没有网络，只处理覆盖该像素的高斯。
10. 64 位键的高 32 位是图块编号、低 32 位是深度的 float32 二进制位。按整数比较时先比高位（图块），图块相同再比低位（深度），而正的浮点数的二进制位顺序和数值顺序一致，所以一次排序后每个图块的高斯连续存放、按深度从前往后。每个像素只看自己图块里的几十到几百个高斯，而不是全部几百万个；整张图只排一次序；同一图块的高斯一起读进共享内存。
11. 从最终透射率 $$T_{N+1}$$ 开始，从后往前遍历这个图块的高斯列表，每一步 $$T_i = T_{i+1}/(1 - \alpha_i)$$，同时递推“后面看到的颜色” $$S_i$$，用 $$\partial\hat C/\partial\alpha_i = T_i(c_i - S_i)$$ 算梯度。$$\alpha$$ 截到 0.99 是为了 $$1 - \alpha_i$$ 不接近 0，除法数值稳定；$$\alpha < 1/255$$ 跳过的规则在前向和反向必须一致。
12. 信号是高斯在图像上的二维中心的梯度大小（对它可见的各步取平均，NDC 单位，阈值 0.0002）。最长轴小于场景半径 1% 的是欠重建，克隆：原样复制一份，之后被优化推开，增加总体积；大的是过重建，分裂：换成两个从原高斯中采样中心、尺度除以 1.6 的新高斯，体积大致不变、个数增加。不透明度重置每 3000 步把不透明度压到 0.01 以下，让不需要的高斯（尤其是相机附近的漂浮物）停留在低不透明度、被剪枝删掉，控制高斯的数量。

</details>

## 12. 要点回顾

- 3DGS 用一组三维高斯表示场景，每个高斯 59 个参数：位置、四元数、对数尺度、不透明度 logit、48 个球谐系数。表示是显式的，渲染过程处处可微，又能光栅化。
- 协方差写成 $$\Sigma = RSS^\top R^\top$$，对任意参数值都是正定的；$$R$$ 的列是主轴方向，$$s_i$$ 是主轴标准差。颜色用 3 阶球谐表示，第 0 阶是漫反射，训练时每 1000 步加一阶。
- 投影：先变到相机坐标，再在高斯中心处把透视投影线性化，$$\Sigma' = JW\Sigma W^\top J^\top$$，去掉深度维等于沿视线积分；再加 $$0.3I$$ 的低通滤波。像素上的不透明度是 $$\alpha = \min(0.99, o\,G'(p))$$。
- 光栅化：按深度排序，从前往后做和 NeRF 相同的 alpha 合成；16×16 分块、键为“图块编号 | 深度”的一次基数排序、每个图块一个线程块，让每个像素只处理附近的高斯，实现实时渲染。
- 反向传播从后往前走，用 $$T_i = T_{i+1}/(1-\alpha_i)$$ 恢复透射率，每个像素只多存两个数；所有参与混合的高斯都得到梯度。
- 优化：SfM 点云初始化，$$0.8\,\mathcal L_1 + 0.2\,\text{D-SSIM}$$，按视图空间位置梯度克隆小高斯、分裂大高斯，剪掉几乎透明的，每 3000 步重置不透明度；每类参数一个学习率，只有位置衰减。
- 3DGS 之后的主要方向：抗锯齿（Mip-Splatting）、更准的几何（2DGS）、压缩、动态和 4D 场景、绑定到 FLAME / SMPL 上的可驱动数字人、以及作为三维生成的输出表示。
- **易错点**：四元数要归一化、实部在前；尺度存的是对数，不透明度存的是 logit；排序用沿光轴的深度 $$z$$；球谐颜色的方向是相机中心指向高斯中心，结果要加 0.5；$$J$$ 的公式依赖相机约定（OpenCV 的 y 向下），换约定要改符号；$$\alpha$$ 要截到 0.99、小于 $$1/255$$ 的跳过，前向和反向一致；增删高斯时 Adam 的状态要同步增删；增密阈值是对 NDC 坐标的梯度，用像素坐标的梯度要乘 $$(w/2, h/2)$$。
