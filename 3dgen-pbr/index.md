---
date: 2026-12-02 12:00:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [3D Generation, 3D]
keywords: >-
  3D generation, PBR, physically based rendering, material, BRDF, rendering equation, microfacet, Cook-Torrance, GGX, Trowbridge-Reitz, Fresnel, Schlick, Smith G, Schlick-GGX, metallic-roughness workflow, base color, albedo, metallic, roughness, F0, glTF, metallicRoughnessTexture, normal map, occlusion, ORM, image-based lighting, baked lighting, delighting, intrinsic decomposition, CLAY, Hunyuan3D 2.1, Hunyuan3D-Paint PBR, dual-branch UNet, spatial-aligned multi-attention, 3D-aware RoPE, illumination-invariant training, MaterialMVP, material embedding, multi-channel aligned attention, consistency-regularized training, DreamMat, light-aware diffusion, TRELLIS.2, O-Voxel, native 3D material, TEXTRIX, Seed3D.
summary: >-
  三维生成系列的第 5 篇（下），讲 PBR 材质的生成。先从零讲 PBR：渲染方程、微表面 BRDF 的三项（GGX 法线分布、Fresnel、Smith 遮挡）、金属度-粗糙度工作流和 glTF 里的贴图约定，配一个手算例子；再讲为什么从照片里分解出材质很难（去光照是病态问题）；然后用统一的“模型卡”拆开多视角材质扩散（CLAY、Hunyuan3D 2.1、MaterialMVP）和原生三维材质（TRELLIS.2 的材质阶段），简要介绍 DreamMat 的光照感知蒸馏，最后横向对比。附一个 NumPy 实验：材质球、“烤进光照”的贴图在新光照下错多少、朴素去光照在什么材质上失效。
layout: note
title: "PBR 材质：从多视角分解到原生三维材质"
description: "Post 5b of the 3D generation series: generating PBR materials. PBR from scratch (rendering equation, microfacet BRDF with GGX, Fresnel and Smith terms, the metallic-roughness workflow and glTF texture conventions, a worked example); why decomposing photos into materials is ill-posed; model cards for multi-view material diffusion (CLAY, Hunyuan3D 2.1, MaterialMVP) and native 3D materials (the material stage of TRELLIS.2); a short note on DreamMat; a comparison; and a NumPy experiment on a material chart, baked lighting under new lights, and naive delighting."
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

# PBR 材质：从多视角分解到原生三维材质

[上一篇](/deep-learning/3dgen-texture-mv/)讲的贴图只有 RGB 颜色。它有一个绕不过去的问题：扩散模型画的是“照片”，照片里的颜色是物体本身的颜色和光照混在一起的结果。把照片的颜色存进贴图，光照就被“烤”进去了：高光永远在同一个位置，阴影永远在同一侧，把资产放进另一个场景、换一个光源，它看起来就不对。

游戏、影视和电商用的资产不这样存。它们用 **PBR 材质**：贴图里存的不是“看起来是什么颜色”，而是“这个表面是什么材料”，包括它本身的颜色（base color）、是不是金属（metallic）、有多粗糙（roughness）。渲染器拿到这些参数和场景里的光照，每一帧重新算出看起来的颜色。这样同一个资产放在任何光照下都是对的。

所以三维生成要交付“能用”的资产，贴图这一步就要输出 PBR 材质，而不是 RGB 颜色。难点在于：训练用的二维扩散模型只见过照片，而“从照片里拆出材质”本身就是一个没有唯一解的问题。本文讲两条解决的路线：**让多视角扩散（见[三维生成全景篇第 4 节](/deep-learning/3dgen-overview/#4-路线二多视角扩散)）模型直接输出材质通道，再烘焙（见[多视角贴图篇第 3.3 节](/deep-learning/3dgen-texture-mv/#33-反投影从图像写回贴图)）到 UV**（CLAY、Hunyuan3D 2.1、MaterialMVP，见[多视角贴图篇第 3.1 节](/deep-learning/3dgen-texture-mv/#31-uv-展开和接缝)），以及**在三维空间里直接生成材质**（TRELLIS.2）。

这是“三维生成”系列第 5 篇的下半部分。PBR 的基础（第 3 节）从零讲起，不需要图形学背景；多视角生成和烘焙的部分是上半篇的延续，不再重复。

## 参考资料

本文主要参考 Hunyuan3D 2.1 [[1]](#ref-1)、MaterialMVP [[2]](#ref-2) 和 TRELLIS.2 [[3]](#ref-3) 三篇论文。MaterialMVP 读了方法和实验部分；Hunyuan3D 2.1 的数据部分读了正文，PBR 贴图模型的结构细节来自论文的摘要式阅读，没有逐节核对；TRELLIS.2 的材质部分读了方法。CLAY [[4]](#ref-4) 只参考了它的材质模型概述，DreamMat [[5]](#ref-5) 和 TEXTRIX [[11]](#ref-11) 只参考了摘要。PBR 的公式按 glTF 2.0 规范 [[6]](#ref-6) 的约定写，背景参考 [[7]](#ref-7)–[[9]](#ref-9)。

- <a id="ref-1"></a>**[1] Hunyuan3D 2.1**：Tencent Hunyuan3D Team. *Hunyuan3D 2.1: From Images to High-Fidelity 3D Assets with Production-Ready PBR Material*. 2025. [arXiv:2506.15442](https://arxiv.org/abs/2506.15442)，[代码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)。贴图模型改为同时输出 albedo 和金属度-粗糙度的双分支多视角扩散。
- <a id="ref-2"></a>**[2] MaterialMVP**：Zebin He et al. *MaterialMVP: Illumination-Invariant Material Generation via Multi-view PBR Diffusion*. ICCV 2025. [arXiv:2503.10289](https://arxiv.org/abs/2503.10289)。材质 embedding、多通道对齐注意力、光照不变的一致性正则。
- <a id="ref-3"></a>**[3] TRELLIS.2**：Jianfeng Xiang, Xiaoxue Chen, Sicheng Xu et al. *Native and Compact Structured Latents for 3D Generation*. CVPR 2026. [arXiv:2512.14692](https://arxiv.org/abs/2512.14692)，[代码](https://github.com/microsoft/TRELLIS.2)。O-Voxel 里每个体素带 6 个材质通道，第三阶段生成材质 latent。
- <a id="ref-4"></a>**[4] CLAY**：Longwen Zhang, Ziyu Wang, Qixuan Zhang et al. *CLAY: A Controllable Large-scale Generative Model for Creating High-quality 3D Assets*. ACM TOG (SIGGRAPH) 2024. [arXiv:2406.13897](https://arxiv.org/abs/2406.13897)。几何之外有一个多视角材质扩散模型，输出 diffuse、roughness、metallic。
- <a id="ref-5"></a>**[5] DreamMat**：Yuqing Zhang et al. *DreamMat: High-quality PBR Material Generation with Geometry- and Light-aware Diffusion Models*. ACM TOG (SIGGRAPH) 2024. [arXiv:2405.17176](https://arxiv.org/abs/2405.17176)。用“知道光照”的扩散模型做分数蒸馏，优化出不带光照的材质。
- <a id="ref-6"></a>**[6] glTF 2.0**：The Khronos Group. *glTF 2.0 Specification*，附录 B “BRDF Implementation”。[规范](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)。金属度-粗糙度材质的标准定义和贴图通道约定。
- <a id="ref-7"></a>**[7] Disney BRDF**：Brent Burley. *Physically-Based Shading at Disney*. SIGGRAPH 2012 Course: Practical Physically Based Shading in Film and Game Production。“少量直观参数”的材质模型，金属度-粗糙度工作流的来源。
- <a id="ref-8"></a>**[8] GGX**：Bruce Walter, Stephen R. Marschner, Hongsong Li, Kenneth E. Torrance. *Microfacet Models for Refraction through Rough Surfaces*. EGSR 2007。GGX 法线分布。
- <a id="ref-9"></a>**[9] UE4 shading**：Brian Karis. *Real Shading in Unreal Engine 4*. SIGGRAPH 2013 Course。实时渲染里常用的 GGX + Schlick Fresnel + Schlick-GGX 组合。
- <a id="ref-10"></a>**[10] Hunyuan3D 2.0**：Tencent Hunyuan3D Team. *Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation*. 2025. [arXiv:2501.12202](https://arxiv.org/abs/2501.12202)。去光照模型（见上半篇）。
- <a id="ref-11"></a>**[11] TEXTRIX**：*TEXTRIX: Latent Attribute Grid for Native Texture Generation and Beyond*. 2025. [arXiv:2512.02993](https://arxiv.org/abs/2512.02993)。在三维的属性网格上直接生成贴图。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 贴图里该存什么；PBR 为什么是标准；生成 PBR 的三条路线；模型卡 |
| [2](#2-符号约定) | 符号约定 | 方向向量、材质参数、BRDF 各项的记号 |
| [3](#3-pbr-基础) | PBR 基础 | 渲染方程；微表面 BRDF；GGX、Fresnel、Smith 三项；金属度-粗糙度工作流；glTF 的贴图约定；手算例子；环境光 |
| [4](#4-从照片到材质为什么难) | 从照片到材质为什么难 | 分解是病态的；朴素除法在哪里失效；三种绕开的办法 |
| [5](#5-多视角材质扩散) | 多视角材质扩散 | 共同结构；CLAY；Hunyuan3D 2.1；MaterialMVP；烘焙材质通道 |
| [6](#6-原生三维材质) | 原生三维材质 | TRELLIS.2 的材质阶段；TEXTRIX；和多视角路线的对比 |
| [7](#7-光照感知的分数蒸馏dreammat) | DreamMat | 用知道光照的扩散模型做分数蒸馏 |
| [8](#8-横向对比) | 横向对比 | 几种方法的输入、输出和代价 |
| [9](#9-实验材质球烤进去的光照和朴素去光照) | 实验 | 材质球；烤进光照的贴图换光后错多少；朴素去光照的误差 |
| [10–12](#10-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **多视角贴图和烘焙**：以几何为条件的多视角扩散、反投影、按入射角加权、补洞，见[多视角贴图篇](/deep-learning/3dgen-texture-mv/)第 3、7、8 节。本文的多视角材质模型都是在那套结构上加材质通道。
- **参考注意力、多视角注意力**：见[多视角贴图篇第 7.3 节](/deep-learning/3dgen-texture-mv/#73-hunyuan3d-paint)。
- **稀疏体素和 O-Voxel**（见[从场到 mesh 篇第 7.5 节](/deep-learning/3dgen-mesh/#75-o-voxelflexible-dual-grid)）：见[稀疏体素篇第 5 节](/deep-learning/3dgen-sparse/#5-trellis2)。
- **分数蒸馏（SDS）**：见[三维生成全景篇第 3.2 节](/deep-learning/3dgen-overview/#32-sds-的推导)，只在第 7 节用到。
- **向量的点积、积分**：第 3 节用到半球上的积分，只需要知道“对所有方向求和”的意思。

## 1. 背景

### 1.1 贴图里该存什么

看一张红色塑料球的照片。球的左上方有一个白色的亮点，右下方是暗的，中间是红色。这三种颜色里，只有“红色”是球本身的属性；亮点是光源在光滑表面上的反射，暗部是背光。如果把这张照片当贴图贴回球上，再从另一个方向打光，亮点和暗部还会留在原来的位置，新的亮点和暗部又叠加上去，看起来就像球上画了一块白斑和一块黑斑。

所以贴图里应该存的是与光照无关的东西：

- **物体本身的颜色**（albedo，或者叫 base color）：一张白纸是白的，一块红布是红的，不管灯怎样照。
- **表面怎样反射光**：光滑的表面把光集中反射到一个方向，形成清晰的高光；粗糙的表面把光散开，高光变得模糊、变暗；金属的反射带着自己的颜色（金是黄的、铜是红的），非金属的反射几乎是白色的。

后者需要几个额外的数，这就是“材质”。看起来的颜色由**材质、几何和光照**三者共同决定，渲染器负责把它们组合起来。

### 1.2 PBR 是什么，为什么是标准

PBR（physically based rendering，基于物理的渲染）是一套用物理规律来计算“光照到表面后反射多少、往哪里反射”的方法。它的核心是一个函数 BRDF（双向反射分布函数，第 3.2 节），描述从某个方向来的光有多少被反射到另一个方向。

工业界在 2012–2014 年前后统一到了一种很简单的参数化：**金属度-粗糙度工作流**（metallic-roughness workflow）。它来自迪士尼的 BRDF [[7]](#ref-7)，被虚幻引擎 [[9]](#ref-9) 和 Unity 采用，后来写进了 glTF 2.0 标准 [[6]](#ref-6)。每个表面点只需要：

- base color（3 个数）；
- metallic（1 个数，0 是非金属，1 是金属）；
- roughness（1 个数，0 是镜面，1 是完全粗糙）；

再加上可选的法线贴图（见[UV 和贴图篇第 6.3 节](/deep-learning/uv-texture/#63-从高模到低模法线贴图)）和环境光遮蔽（第 3.7 节）。参数少、含义直观，美术可以直接调，而且不同引擎渲染出来的结果基本一致。

对三维生成来说，这意味着：**输出要是 base color + metallic + roughness 三张贴图（或者打包成两张），才能直接导入引擎使用。** Hunyuan3D 2.1 的论文标题就叫“production-ready PBR material”[[1]](#ref-1)，说的就是这件事。

### 1.3 生成 PBR 的三条路线

上半篇讲的 RGB 贴图管线是“多视角生成 → 烘焙到 UV”。生成 PBR 材质时，大致有三条路线：

| 路线 | 做法 | 代表 | 本文 |
|---|---|---|---|
| 多视角材质扩散 | 多视角扩散模型对每个视角同时输出 albedo、metallic、roughness，再烘焙到 UV | CLAY、Hunyuan3D 2.1、MaterialMVP | 第 5 节 |
| 原生三维材质 | 材质存在三维表示里（每个体素一组材质参数），直接在三维里生成 | TRELLIS.2、TEXTRIX | 第 6 节 |
| 分数蒸馏优化 | 渲染材质、让扩散模型打分、反向优化材质参数 | DreamMat | 第 7 节 |

还有一种更朴素的做法是“先生成 RGB 贴图，再用一个分解模型拆成材质”，比如 Seed3D 的贴图管线里有一步 PBR 分解（见 [Vecset 篇第 6 节](/deep-learning/3dgen-vecset/#6-模型卡)的 Seed3D 模型卡）。它和第一条路线的区别是：分解发生在生成之后，而不是生成的同时。

### 1.4 模型卡

和前几篇一样，每个代表模型用一张“模型卡”概括：输入、三维表示、网络结构、训练数据、推理步骤、输出。格式说明见 [Vecset 篇第 1.4 节](/deep-learning/3dgen-vecset/#14-模型卡怎么读)。

这一章不做推导，下面先把 PBR 的公式讲清楚。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$\mathbf n$$ | 表面法线（单位向量） | `n` | `(..., 3)` |
| $$\mathbf v$$ | 从表面点指向相机的方向 | `v` | `(..., 3)` |
| $$\mathbf l$$ | 从表面点指向光源的方向 | `l` | `(..., 3)` |
| $$\mathbf h$$ | 半程向量，$$\mathbf v$$ 和 $$\mathbf l$$ 的角平分线方向 | `h` | `(..., 3)` |
| $$\mathbf c$$ | base color（albedo） | `base` | `(..., 3)` |
| $$m$$ | metallic，$$[0, 1]$$ | `metallic` | `(...)` |
| $$r$$ | roughness，$$[0, 1]$$ | `rough` | `(...)` |
| $$\alpha$$ | GGX 的粗糙度参数，$$\alpha = r^2$$ | `a` | `(...)` |
| $$F_0$$ | 垂直入射时的反射率 | `f0` | `(..., 3)` |
| $$D, F, G$$ | 法线分布、Fresnel、几何遮挡三项 | `ggx_d`，`fresnel`，`smith_g` | |
| $$f$$ | BRDF | | |
| $$L_o, L_i$$ | 出射、入射的辐亮度（可以理解为“亮度”） | | |
| $$E$$ | 方向光的强度 | `light` | |

点积都截断到非负：$$\mathbf n \cdot \mathbf l$$ 写作 $$(\mathbf n \cdot \mathbf l)$$ 时默认是 $$\max(\mathbf n \cdot \mathbf l, 0)$$。

## 3. PBR 基础

### 3.1 渲染方程

一个表面点在方向 $$\mathbf v$$ 上看起来有多亮，等于从四面八方照过来的光，各自按 BRDF 反射到 $$\mathbf v$$ 方向的部分加起来：

<span id="eq-1"></span>

$$
L_o(\mathbf v) = \int_{\Omega} f(\mathbf l, \mathbf v)\, L_i(\mathbf l)\, (\mathbf n \cdot \mathbf l)\, \mathrm d\mathbf l \tag{1}
$$

- $$\Omega$$ 是法线一侧的半球，积分是“对所有入射方向求和”；
- $$L_i(\mathbf l)$$ 是从方向 $$\mathbf l$$ 照来的光；
- $$(\mathbf n \cdot \mathbf l)$$ 是斜射衰减：光斜着照到表面上，同样的光束铺开在更大的面积上，单位面积接收的能量按入射角的余弦变小；
- $$f(\mathbf l, \mathbf v)$$ 就是 BRDF：从 $$\mathbf l$$ 来的光，有多大比例被反射到 $$\mathbf v$$。它只和材质有关。

这个式子叫渲染方程（这里省略了自发光项，也没有考虑光在物体之间的多次反射）。材质生成要预测的，就是每个表面点的 $$f$$。

如果只有一个方向光（比如太阳），强度为 $$E$$、方向为 $$\mathbf l$$，积分只剩一项：

<span id="eq-2"></span>

$$
L_o(\mathbf v) = f(\mathbf l, \mathbf v)\, E\, (\mathbf n \cdot \mathbf l) \tag{2}
$$

本文的实验用的就是式 (2)，外加一个很弱的常数环境光。

### 3.2 BRDF：漫反射加镜面反射

光照到一个表面上，会发生两件事：

- **镜面反射**（specular）：一部分光在表面直接反射回去，不进入材料内部。光滑的表面上，它集中在镜面反射方向附近，形成高光。
- **漫反射**（diffuse）：另一部分光进入材料内部，在里面被散射、部分吸收，再从表面各个方向均匀地出来。这部分带着材料的颜色。

金属是例外：金属里有大量自由电子，进入内部的光很快被吸收，几乎没有漫反射；它的颜色体现在镜面反射上（金对红黄光的反射比蓝光强）。非金属（塑料、木头、布）的镜面反射很弱、几乎是白色的，颜色主要来自漫反射。

所以 BRDF 写成两项之和：

<span id="eq-3"></span>

$$
f = f_{\text{diff}} + f_{\text{spec}}, \qquad f_{\text{diff}} = \frac{\mathbf c}{\pi}, \qquad f_{\text{spec}} = \frac{D\, F\, G}{4\, (\mathbf n \cdot \mathbf l)(\mathbf n \cdot \mathbf v)} \tag{3}
$$

漫反射项 $$\mathbf c / \pi$$ 叫 **Lambert 模型**：反射和观察方向无关，从哪里看都一样亮。除以 $$\pi$$ 是为了能量守恒：把 $$\mathbf c / \pi \cdot (\mathbf n \cdot \mathbf l)$$ 对半球积分，结果恰好是 $$\mathbf c$$，即反射的总能量不超过入射。

镜面反射项来自**微表面理论**（Cook-Torrance 模型）：把一个看起来平整的表面想成由无数个微小的镜面组成，每个小镜面朝向不同。从 $$\mathbf l$$ 来的光要被反射到 $$\mathbf v$$，只有法线恰好等于半程向量 $$\mathbf h$$ 的那些小镜面能做到：

<span id="eq-4"></span>

$$
\mathbf h = \frac{\mathbf l + \mathbf v}{\lVert \mathbf l + \mathbf v \rVert} \tag{4}
$$

式 (3) 里的三项各自回答一个问题：

- $$D$$：有多少比例的小镜面朝向 $$\mathbf h$$？（法线分布，第 3.3 节）
- $$F$$：每个小镜面反射多少光？（Fresnel，第 3.4 节）
- $$G$$：有多少小镜面被别的小镜面挡住了？（几何遮挡，第 3.5 节）

分母 $$4 (\mathbf n \cdot \mathbf l)(\mathbf n \cdot \mathbf v)$$ 是从“小镜面的坐标”换到“宏观表面的坐标”产生的雅可比因子，这里不推导。

### 3.3 法线分布 D：GGX

粗糙度决定小镜面的朝向有多分散。光滑的表面，小镜面几乎都朝着宏观法线 $$\mathbf n$$；粗糙的表面，朝向四处散开。GGX 分布（也叫 Trowbridge-Reitz）[[8]](#ref-8) 是现在最常用的：

<span id="eq-5"></span>

$$
D(\mathbf h) = \frac{\alpha^2}{\pi \left[ (\mathbf n \cdot \mathbf h)^2 (\alpha^2 - 1) + 1 \right]^2}, \qquad \alpha = r^2 \tag{5}
$$

几点直觉：

- 当 $$\mathbf h = \mathbf n$$（正好在镜面反射方向上），分母里方括号等于 $$\alpha^2$$，$$D = 1 / (\pi \alpha^2)$$。$$\alpha$$ 越小，这个峰越高：$$r = 0.5$$ 时 $$D = 5.1$$，$$r = 0.1$$ 时 $$D = 3183$$。光滑表面的高光又小又亮，就是这个峰。
- $$D$$ 是一个概率密度：把 $$D(\mathbf h) (\mathbf n \cdot \mathbf h)$$ 对半球积分，结果是 1（第 9.5 节的代码检查验证了这一点）。所以峰越高，峰就越窄，总量不变。
- GGX 的特点是“长尾”：离峰远的地方衰减得比高斯慢，高光周围有一圈柔和的光晕，和真实材料的测量结果比较符合。
- **为什么用 $$\alpha = r^2$$？** 如果直接用 $$r$$ 作为 $$\alpha$$，粗糙度从 0 到 0.5 的变化在视觉上集中在很小的一段里，调起来不均匀。平方之后，roughness 的变化在视觉上大致是线性的 [[7]](#ref-7)。glTF 也是这个约定 [[6]](#ref-6)。

### 3.4 Fresnel F：斜着看更亮

站在湖边往下看，能看见水底；往远处看，水面像镜子。这就是 Fresnel 效应：光越斜着入射，被反射的比例越大，掠射时接近 100%。实时渲染里用 Schlick 近似 [[9]](#ref-9)：

<span id="eq-6"></span>

$$
F = F_0 + (1 - F_0)\,(1 - \mathbf v \cdot \mathbf h)^5 \tag{6}
$$

$$F_0$$ 是垂直入射时的反射率，是材料的属性：

- **非金属**：$$F_0$$ 很小，而且几乎不随颜色变化。大部分塑料、木头、石头、皮肤都在 0.02–0.05 之间，glTF 统一取 **0.04**，并且是灰色的（三个通道相同）。
- **金属**：$$F_0$$ 很大，而且带颜色。金大约是 $$(1.0, 0.78, 0.34)$$，铜大约是 $$(0.95, 0.64, 0.54)$$，铝接近 0.91 的灰色。金属的“颜色”就是它的 $$F_0$$。

### 3.5 几何遮挡 G：Smith

粗糙的表面上，小镜面之间会互相遮挡：入射光可能被前面的凸起挡住（阴影），反射光可能被挡住到不了相机（遮蔽）。Smith 模型把这两部分分开算再相乘，实时渲染里常用 Schlick-GGX 近似 [[9]](#ref-9)：

<span id="eq-7"></span>

$$
G = G_1(\mathbf n \cdot \mathbf v)\, G_1(\mathbf n \cdot \mathbf l), \qquad G_1(x) = \frac{x}{x (1 - k) + k}, \qquad k = \frac{\alpha}{2} \tag{7}
$$

$$G$$ 在 0 到 1 之间。正对着看、正对着照时 $$G = 1$$，没有遮挡；掠射时 $$G$$ 变小，粗糙表面的边缘因此不会过亮。和 $$D$$、$$F$$ 比，$$G$$ 对外观的影响最小。

### 3.6 金属度-粗糙度工作流

把上面几项放在一起，金属度 $$m$$ 只做两件事：

<span id="eq-8"></span>

$$
F_0 = 0.04\,(1 - m) + \mathbf c\, m, \qquad f = (1 - F)(1 - m)\,\frac{\mathbf c}{\pi} + \frac{D\, F\, G}{4 (\mathbf n \cdot \mathbf l)(\mathbf n \cdot \mathbf v)} \tag{8}
$$

1. **决定 $$F_0$$**：非金属的 $$F_0$$ 是 0.04；金属的 $$F_0$$ 就是 base color。同一个 base color 通道，对非金属表示漫反射的颜色，对金属表示镜面反射的颜色。
2. **关掉漫反射**：金属没有漫反射，乘上 $$(1 - m)$$。漫反射前面的 $$(1 - F)$$ 表示被镜面反射掉的光不再进入材料。

这就是“只用 base color、metallic、roughness 三个量描述一个材料”的全部内容。$$m$$ 理论上只取 0 或 1，中间值只用来表示过渡区域（比如生锈的金属边缘、金属表面的灰尘）。

实现只有十几行（`code/3dgen/pbr_shading.py`）：

```python
def ggx_d(nh, a):                                   # 式 (5)
    a2 = a * a
    return a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)

def smith_g(nv, nl, a):                             # 式 (7)，k = alpha / 2
    k = a / 2
    return (nv / (nv * (1 - k) + k)) * (nl / (nl * (1 - k) + k))

def fresnel(vh, f0):                                # 式 (6)
    return f0 + (1 - f0) * (1 - vh)[..., None] ** 5

def shade(n, v, l, base, metallic, rough, light=3.0, ambient=0.08):
    h = v + l; h /= np.linalg.norm(h, axis=-1, keepdims=True)              # 式 (4)
    nl = np.clip((n * l).sum(-1), 0, 1); nv = np.clip((n * v).sum(-1), 1e-4, 1)
    nh = np.clip((n * h).sum(-1), 0, 1); vh = np.clip((v * h).sum(-1), 0, 1)
    a = np.maximum(rough, 0.03) ** 2                                       # alpha = r^2
    f0 = 0.04 * (1 - metallic[..., None]) + base * metallic[..., None]    # 式 (8) 左
    F = fresnel(vh, f0)
    spec = (ggx_d(nh, a) * smith_g(nv, nl, a) / (4 * nv * np.maximum(nl, 1e-4)))[..., None] * F
    diff = (1 - F) * (1 - metallic[..., None]) * base / np.pi              # 式 (8) 右
    return (diff + spec) * (light * nl)[..., None] + ambient * base        # 式 (2) + 常数环境光
```

| 公式 | 代码 |
|---|---|
| $$\alpha = r^2$$ | `a = np.maximum(rough, 0.03) ** 2`（下限防止 $$\alpha = 0$$ 时 $$D$$ 发散） |
| $$F_0 = 0.04 (1 - m) + \mathbf c\, m$$ | `f0 = 0.04 * (1 - metallic) + base * metallic` |
| $$(1 - F)(1 - m)\, \mathbf c / \pi$$ | `diff` |
| $$D F G / (4 (\mathbf n \cdot \mathbf l)(\mathbf n \cdot \mathbf v))$$ | `spec` |
| $$f\, E\, (\mathbf n \cdot \mathbf l)$$ | `(diff + spec) * (light * nl)` |

### 3.7 glTF 里的材质贴图

生成模型最终要输出的是 glTF（或 GLB）文件里的这几张贴图 [[6]](#ref-6)：

| 贴图 | 通道 | 颜色空间 | 说明 |
|---|---|---|---|
| `baseColorTexture` | RGB（A 可选，作透明度） | sRGB | base color $$\mathbf c$$ |
| `metallicRoughnessTexture` | **G 通道是 roughness，B 通道是 metallic**，R 不用 | 线性 | 两个标量打包进一张图 |
| `normalTexture` | RGB 存切线空间的法线扰动 | 线性 | 可选，表示比 mesh 更细的凹凸 |
| `occlusionTexture` | R 通道 | 线性 | 可选，环境光遮蔽（缝隙里更暗） |

几个容易出错的地方：

- **通道顺序**：metallic 在 B、roughness 在 G，很多工具把 occlusion 也放进同一张图的 R 通道，叫 ORM 贴图（Occlusion、Roughness、Metallic）。Hunyuan3D 2.1 和 MaterialMVP 说的“MR 图”就是这张图的 G、B 两个通道。
- **颜色空间**：base color 存的是 sRGB（经过伽马编码），使用前要转回线性；metallic 和 roughness 本来就是线性的数，不能做伽马转换。弄错了，roughness 会整体偏大或偏小。
- **本文的生成模型都不生成法线贴图和遮蔽贴图**：几何细节由 mesh 本身表示（法线贴图可以从高模烘焙），遮蔽可以由渲染器实时算。

### 3.8 手算一个例子

一个表面点，相机、光源都在法线正上方：$$\mathbf n = \mathbf v = \mathbf l$$，所以 $$\mathbf h = \mathbf n$$，所有点积都是 1。光强 $$E = 1$$，base color $$\mathbf c = (0.8, 0.55, 0.3)$$（一种橙色），roughness $$r = 0.5$$。

**非金属**（$$m = 0$$）：

- $$\alpha = 0.25$$，$$D = 1 / (\pi \alpha^2) = 1 / (\pi \times 0.0625) = 5.09$$；
- $$k = 0.125$$，$$G_1(1) = 1 / (1 - 0.125 + 0.125) = 1$$，$$G = 1$$；
- $$\mathbf v \cdot \mathbf h = 1$$，$$F = F_0 = 0.04$$；
- 镜面反射：$$5.09 \times 0.04 \times 1 / 4 = 0.051$$，三个通道相同；
- 漫反射（R 通道）：$$(1 - 0.04) \times 0.8 / \pi = 0.244$$；
- 合计（R 通道）：$$0.295$$。G、B 通道分别是 0.219、0.143。

镜面反射只占 17%，颜色主要来自漫反射。

**金属**（$$m = 1$$）：$$F_0 = \mathbf c$$，漫反射为 0；镜面反射 $$= 5.09 \times \mathbf c / 4 = (1.019, 0.700, 0.382)$$。正对着看时，金属比非金属亮得多，而且亮的部分带着 base color 的颜色。

**光滑的非金属**（$$r = 0.1$$）：$$\alpha = 0.01$$，$$D = 3183$$，镜面反射 $$= 3183 \times 0.04 / 4 = 31.8$$，是漫反射的 130 倍。这就是光滑塑料上那个刺眼的小高光。这些数和 `shade` 的输出一致（`shade(..., light=1.0, ambient=0)` 给出 $$(0.2954, 0.2190, 0.1426)$$、$$(1.0186, 0.7003, 0.3820)$$ 和 R 通道 32.08）。

第 4 节会看到，这个 130 倍正是去光照困难的原因之一：高光处的亮度几乎全部来自镜面反射，和 base color 几乎无关。

### 3.9 环境光

真实场景里的光不只来自一个方向，而是来自整个环境（天空、墙壁、地面）。渲染器用一张全景的环境贴图（HDRI）表示它，把式 (1) 的积分预先算好存起来，叫基于图像的光照（IBL）。

这件事对材质的观感影响很大，在图 1 的材质球上很明显：本文的实验只有一个方向光加一个很弱的常数环境光，所以金属球除了高光附近，几乎是黑的。这不是错误：金属没有漫反射，只反射环境；环境是黑的，金属就是黑的。在 IBL 下，金属球会映出整个环境的样子。所以**判断一个材质生成得对不对，要在多种环境光下渲染来看**，这也是 MaterialMVP 等方法在训练中随机换 HDRI 的原因（第 5.4 节）。

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-pbr/chart.png" alt="材质球：上排非金属，下排金属，从左到右粗糙度从 0.1 到 0.9">
<figcaption>图 1：同一个 base color，上排是非金属，下排是金属，从左到右 roughness 从 0.1 到 0.9。一个方向光（左上方）加很弱的环境光。非金属的高光是白色的，颜色来自漫反射；金属没有漫反射，颜色全在高光里，粗糙度越大高光越大越暗。</figcaption>
</figure>

## 4. 从照片到材质为什么难

第 3 节讲的是**正向物理渲染**：给定 PBR 材质通道与环境光，Cook-Torrance BRDF 确定性地算出每个像素的出射亮度。而材质生成面对的是它的**逆问题**：从带光照的照片反推去光照后的 Albedo 与 Metallic / Roughness。

<figure class="g3-fig">
<svg viewBox="0 0 820 302" role="img" aria-label="PBR 正向物理渲染与逆向去光照及多视角 PBR 预测的双向关系">
  <defs>
    <marker id="pbr-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L10 5L0 10z" fill="#667085"/>
    </marker>
    <marker id="pbr-arr-p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L10 5L0 10z" fill="#6a4c93"/>
    </marker>
    <marker id="pbr-arr-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L10 5L0 10z" fill="#2f5d8a"/>
    </marker>
  </defs>

  <!-- Forward header -->
  <text x="16" y="18" class="acc" stroke="none">正向：物理渲染（确定性、良态）</text>

  <!-- Top-left: IBL / Lighting -->
  <rect x="16" y="28" width="214" height="50" rx="8" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.4"/>
  <text x="123" y="49" text-anchor="middle" class="lab" stroke="none">环境光（IBL / HDRI）与光源</text>
  <text x="123" y="67" text-anchor="middle" class="sm" stroke="none">入射辐亮度 L_i(l) + 表面法线 n</text>

  <!-- Mid-left: PBR Material Channels -->
  <rect x="16" y="90" width="214" height="74" rx="8" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.4"/>
  <text x="123" y="113" text-anchor="middle" class="lab" stroke="none">PBR 材质通道</text>
  <text x="123" y="133" text-anchor="middle" class="sm" stroke="none">Albedo（Base Color, sRGB）</text>
  <text x="123" y="151" text-anchor="middle" class="sm" stroke="none">Metallic / Roughness / Normal</text>

  <!-- Center-top: Cook-Torrance BRDF -->
  <rect x="284" y="34" width="266" height="124" rx="10" fill="#f8ece0" stroke="#b5651d" stroke-width="1.4"/>
  <text x="417" y="58" text-anchor="middle" class="lab" stroke="none">Cook-Torrance 微表面 BRDF</text>
  <text x="417" y="78" text-anchor="middle" style="font-size:11.5px;fill:#b5651d;font-weight:600" stroke="none">f = f_diff + f_spec</text>
  <text x="417" y="100" text-anchor="middle" class="sm" stroke="none">漫反射：(1 − F)(1 − m) · c / π</text>
  <text x="417" y="120" text-anchor="middle" class="sm" stroke="none">镜面项：D(GGX) · F(Schlick) · G(Smith)</text>
  <text x="417" y="140" text-anchor="middle" class="sm" stroke="none">除以 4 (n·l)(n·v)，对半球入射光积分</text>

  <!-- Right: Rendered Image -->
  <rect x="602" y="52" width="202" height="88" rx="8" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.4"/>
  <text x="703" y="78" text-anchor="middle" class="lab" stroke="none">渲染图像 / 照片</text>
  <text x="703" y="99" text-anchor="middle" class="sm" stroke="none">出射亮度 L_o(v)</text>
  <text x="703" y="119" text-anchor="middle" class="sm" stroke="none">材质 + 高光 + 阴影耦合</text>

  <!-- Forward arrows -->
  <line x1="230" y1="53" x2="280" y2="74" stroke="#667085" stroke-width="1.5" marker-end="url(#pbr-arr)"/>
  <line x1="230" y1="127" x2="280" y2="114" stroke="#667085" stroke-width="1.5" marker-end="url(#pbr-arr)"/>
  <line x1="550" y1="96" x2="598" y2="96" stroke="#667085" stroke-width="1.5" marker-end="url(#pbr-arr)"/>

  <!-- Bottom-center: Inverse Delighting & Multi-view PBR Prediction -->
  <rect x="284" y="190" width="266" height="96" rx="10" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.4"/>
  <text x="417" y="214" text-anchor="middle" class="lab" stroke="none">逆向：去光照与多视角 PBR 预测</text>
  <text x="417" y="234" text-anchor="middle" class="red" stroke="none">病态逆问题（未知数多于观测方程）</text>
  <text x="417" y="254" text-anchor="middle" class="sm" stroke="none">去光照（Delighting）：剔除高光与阴影</text>
  <text x="417" y="272" text-anchor="middle" class="sm" stroke="none">多视角扩散：MCAA 对齐 + 光照不变正则</text>

  <!-- Reverse arrows -->
  <path d="M703 140 L703 238 L554 238" fill="none" stroke="#6a4c93" stroke-width="1.6" marker-end="url(#pbr-arr-p)"/>
  <text x="628" y="228" text-anchor="middle" class="sm" stroke="none">输入照片 / 参考图</text>

  <path d="M284 238 L123 238 L123 168" fill="none" stroke="#2f5d8a" stroke-width="1.6" marker-end="url(#pbr-arr-b)"/>
  <text x="204" y="228" text-anchor="middle" class="sm" stroke="none">预测并烘焙 PBR 贴图</text>
</svg>
<figcaption>PBR 渲染与逆向材质生成的双向关系：上半部分为给定 PBR 通道与 IBL 经 Cook-Torrance 微表面 BRDF 渲染出图像的正向过程；下半部分为从照片去光照并经多视角扩散反推 PBR 通道的病态逆问题。</figcaption>
</figure>

### 4.1 分解是病态的

生成材质最直接的数据来源是图像：二维扩散模型见过海量的照片。但照片的每个像素只给出一个 RGB 值 $$L_o$$，而它是材质、法线和光照共同决定的（式 (1)）。要从 $$L_o$$ 反推出 $$\mathbf c, m, r$$，未知数比方程多，有无穷多组解。最简单的例子：

- 一个 albedo 为 0.8 的表面在强度 0.5 的光下，和一个 albedo 为 0.4 的表面在强度 1.0 的光下，看起来完全一样。
- 一块亮斑可以是光滑表面上的高光，也可以是 albedo 本身就有一块白色。
- 一块暗区可以是阴影，也可以是 albedo 本身就是深色。

这类问题在计算机视觉里叫“本征图像分解”（intrinsic image decomposition），已经研究了几十年，没有通用的解析解。能做的只有两件事：**加先验**（真实世界的材料长什么样、光照通常是什么样）和**加观测**（同一个点从多个角度、在多种光照下看）。第 5、6、7 节的方法都是在这两件事上下功夫。

### 4.2 朴素的除法

如果光照已知，而且假设表面是纯漫反射的（Lambert），可以直接解出 albedo：由式 (2) 和式 (3)，$$L_o = \mathbf c / \pi \cdot E\, (\mathbf n \cdot \mathbf l)$$，所以

<span id="eq-9"></span>

$$
\hat{\mathbf c} = \frac{\pi\, L_o}{E\, (\mathbf n \cdot \mathbf l)} \tag{9}
$$

这就是最朴素的“去光照”。它在三种情况下失效：

1. **有镜面反射的地方**：$$L_o$$ 里多了一项 $$f_{\text{spec}}$$，除完之后高光留在 albedo 里，表现为一块白斑。光滑的表面上，这块白斑亮度可以是真实 albedo 的几十倍（第 3.8 节的 130 倍）。
2. **背光的地方**：$$\mathbf n \cdot \mathbf l \to 0$$，除以一个接近 0 的数，噪声被无限放大；完全背光的地方没有任何信息。
3. **金属**：没有漫反射，式 (9) 的前提完全不成立。

第 9.3 节的实验定量地看这三种失效：非金属、roughness 0.5 以上时，式 (9) 的误差只有 0.01–0.03；roughness 0.1 时误差变成 0.81；金属在所有粗糙度下都错得离谱。而真实的生成场景比这更难：光照未知，几何也只是估计的。

### 4.3 三种绕开的办法

| 办法 | 怎样加先验或观测 | 代表 |
|---|---|---|
| 去光照模型 | 训练一个图像到图像的模型，把带光照的图变成“均匀白光下”的图；数据是同一资产在随机 HDRI 和白光下的成对渲染 | Hunyuan3D 2.0 [[10]](#ref-10)（[多视角贴图篇第 7.3 节](/deep-learning/3dgen-texture-mv/#73-hunyuan3d-paint)） |
| 学一个直接输出材质的生成模型 | 用带 PBR 材质的三维资产渲染出成对的“照片-材质”数据，训练生成模型直接输出 albedo、MR；先验来自数据 | CLAY、Hunyuan3D 2.1、MaterialMVP、TRELLIS.2 |
| 在已知光照下优化 | 让扩散模型在“已知光照”的条件下评价渲染结果，光照的效果由渲染器负责，扩散模型只负责“好不好看” | DreamMat |

去光照模型只解决了一半：它输出的是“白光下的颜色”，近似 albedo，但没有 metallic 和 roughness。后两种办法才真正输出 PBR 材质。

三种办法都依赖同一种数据：**带 PBR 材质的三维资产**。它们比只带 RGB 贴图的资产少得多：各篇论文用到的都是 Objaverse（见[三维生成全景篇第 7.1 节](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗)） / Objaverse-XL 里筛出来的几万到几十万个（第 5、6 节的模型卡）。这是 PBR 材质生成的数据瓶颈。


## 5. 多视角材质扩散

### 5.1 共同结构

这一支的方法都建立在[多视角贴图篇第 7 节](/deep-learning/3dgen-texture-mv/#7-第四代以几何为条件的多视角扩散)的“以几何为条件的多视角扩散”上：输入一个白模和一张参考图，渲染出若干视角的法线图、位置图（或 CCM，见[多视角贴图篇第 3.6 节](/deep-learning/3dgen-texture-mv/#36-几何条件图)）作为几何条件，扩散模型一次生成这些视角的图像，再烘焙到 UV。区别只在于：**每个视角要输出的不再是一张 RGB 图，而是 albedo 和 MR 两张（或 diffuse、roughness、metallic 三张）。**

这带来两个新问题：

1. **通道之间要对齐。** 同一个视角的 albedo 图和 MR 图描述的是同一个表面：albedo 上是金属的扣子，MR 图上扣子的 metallic 也要是 1，而且边界要严丝合缝。如果两张图各自生成，很容易错位。
2. **对参考图的光照不敏感。** 参考图是带光照的照片。同一个物体在不同光照下拍的两张照片，应该生成同样的材质。否则，参考图上的一块高光可能被当成 albedo 里的白斑，或者被当成金属。

在 SD 系列的 UNet 里输出多种图，常见做法有三种：

| 做法 | 怎样做 | 优缺点 |
|---|---|---|
| 拼通道 | latent 的通道数翻倍，一次去噪同时出 albedo 和 MR | 最简单；但 SD 的 VAE 只编码 3 通道图像，MR 要单独编码再拼起来，预训练权重的第一层和最后一层要改 |
| 当作额外的视角 | 把 albedo 和 MR 当作同一批里的不同“图”，用一个类别 embedding 区分 | 不改网络形状；通道之间靠注意力对齐 |
| 双分支 | 两个 UNet 分支分别出 albedo 和 MR，分支之间用注意力交换信息 | 每个分支都保留完整的预训练权重；参数翻倍 |

MR 图只有两个有用的通道（G 是 roughness、B 是 metallic），可以把它当作一张 RGB 图交给 SD 的 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）编码（R 通道填 0 或者复制），这样就能复用图像 VAE。

### 5.2 CLAY 的材质模型（简要）

CLAY [[4]](#ref-4) 是 vecset 路线里最早把 PBR 材质做进管线的大模型（几何部分见 [Vecset 篇第 6 节](/deep-learning/3dgen-vecset/#6-模型卡)的 CLAY 模型卡）。它的材质模型是一个改造过的多视角扩散模型：以白模的法线图为条件，一次生成 4 个视角的 diffuse、roughness、metallic 三种图，再反投影到 UV；训练数据是 Objaverse 里 4 万多个带 PBR 材质的物体。本文没有细读这部分，这里只说明它的位置：它确立了“几何和材质分开生成、材质用多视角扩散加烘焙”的结构，后来的 Hunyuan3D 2.1 和 MaterialMVP 都是这个结构。

### 5.3 Hunyuan3D 2.1

Hunyuan3D 2.0 的贴图模型（[多视角贴图篇第 7.3 节](/deep-learning/3dgen-texture-mv/#73-hunyuan3d-paint)）输出的是“白光下的 RGB”。2.1 把它改成了 PBR，结构上有三处变化 [[1]](#ref-1)：

**双分支。** 从 ZSNR 版本的 SD2.1 初始化两个分支，一个生成 albedo，一个生成 MR。为了让两个分支对齐，albedo 分支里参考注意力的输出被直接传给 MR 分支使用（论文叫“空间对齐的多注意力”，spatial-aligned multi-attention）。直觉是：参考图上“哪里是什么材料”的信息，albedo 分支已经从参考图里取出来了，MR 分支复用同一份结果，两张图的分区就自然一致。

**三维感知的 RoPE（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）。** 和 RomanTex（[多视角贴图篇第 7.4 节](/deep-learning/3dgen-texture-mv/#74-romantex简要)）一样，多视角注意力里的位置编码（见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）按像素对应的三维坐标算：把一个三维坐标体积下采样到 UNet 的每一级分辨率，加到多视角注意力的隐藏状态上。不同视角里看到的同一个表面点，在注意力里“位置”相同，跨视角更容易对齐。

**光照不变的训练。** 每个训练样本用两张在不同光照下渲染的参考图，分别生成，再加一个一致性损失，要求两次生成的材质相同。这让模型学会忽略参考图上的光照。这个想法和 MaterialMVP 相同（第 5.4 节）。

几何条件仍然是法线图和 CCM（规范坐标图，每个像素存它对应的三维点在物体坐标系下的坐标），和噪声 latent 拼接输入。训练图像是每个物体 4 个俯仰角、每个俯仰角 24 个方位角，512 分辨率。

数据部分 [[1]](#ref-1)：形状模型用了 10 万多个三维数据（ShapeNet、ModelNet40、Thingi10K、Objaverse）；贴图模型用了 Objaverse-XL 里 7 万多个经过人工标注筛选的带贴图资产。

| 模型卡 | Hunyuan3D 2.1 的 PBR 贴图模型 |
|---|---|
| **输入** | 白模 mesh（任何来源，通常是 Hunyuan3D 2.1 的形状模型生成的）；一张参考图 |
| **三维表示** | mesh + UV 贴图（albedo、metallic-roughness），生成过程中用多视角图像作中间表示 |
| **网络结构** | 两个 UNet 分支，都从 ZSNR SD2.1 初始化；albedo 分支的参考注意力输出传给 MR 分支；多视角注意力用三维感知的 RoPE；法线图和 CCM 与噪声拼接 |
| **训练数据** | 7 万多个人工筛选的 Objaverse-XL 带贴图资产；每个物体 4 × 24 个视角、512 分辨率；每个样本两张不同光照的参考图 |
| **推理步骤** | 渲染法线图和 CCM → 双分支多视角生成 albedo 和 MR → 反投影到 UV、补洞（沿用 2.0 的烘焙管线，本文没有逐项核对 2.1 是否有改动） |
| **输出** | albedo 贴图和 metallic-roughness 贴图，可直接导出 glTF |

### 5.4 MaterialMVP

MaterialMVP [[2]](#ref-2)（ICCV 2025，和 Hunyuan3D 同一团队）和 Hunyuan3D 2.1 的贴图模型几乎同时出现，思路相近，但论文对方法和实验写得更完整。它的输入、输出和 Hunyuan3D 2.1 一样：mesh 加一张参考图，输出多视角的 albedo 和 MR，再烘焙。三个核心设计：

**材质 embedding。** 两组可学习的 embedding，各 $$16 \times 1024$$，一组代表 albedo、一组代表 MR，通过交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）注入 UNet（受 IC-Light 启发）[[2]](#ref-2)。它们的作用类似于告诉网络“现在要画的是哪一种图”。

**多通道对齐注意力（MCAA）。** albedo 通道保留对参考图的参考注意力；MR 通道不单独做参考注意力，而是直接加上 albedo 通道的注意力输出：

<span id="eq-10"></span>

$$
z_{\text{MR}} \leftarrow z_{\text{MR}} + \mathrm{Attn}_{\text{albedo}} \tag{10}
$$

不增加参数 [[2]](#ref-2)。和 Hunyuan3D 2.1 的“把参考注意力的输出传给 MR 分支”是同一个想法：让 MR 和 albedo 用同一份“参考图里哪里是什么”的信息，保证两张图空间对齐。

**一致性正则的训练。** 每个训练样本取两张参考图 $$I_1, I_2$$，它们在相机位置（方位角相差 15° 以内）和光照（HDRI 加点光源）上不同。两张参考图各自去噪，要求预测的噪声一致：

<span id="eq-11"></span>

$$
\mathcal L = (1 - \lambda)\, \mathcal L_{\text{pbr}} + \lambda\, \mathcal L_{\text{cons}}, \qquad \mathcal L_{\text{cons}} = \lVert \epsilon_1 - \epsilon_2 \rVert_2^2, \qquad \lambda = 0.1 \tag{11}
$$

$$\mathcal L_{\text{pbr}}$$ 是普通的扩散损失，$$\epsilon_1, \epsilon_2$$ 是两次的噪声预测 [[2]](#ref-2)。它直接针对第 5.1 节的第二个问题：参考图的光照和小的视角差异不应改变生成的材质。

训练细节 [[2]](#ref-2)：从 ZSNR SD2.1 初始化；7 万个 Objaverse / Objaverse-XL 物体；每个物体 4 个俯仰角（−20°、0°、20°、随机）× 24 个方位角，512 分辨率；每步取 6 个视角的 PBR 图和 2 张参考图；AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），学习率 $$5 \times 10^{-5}$$，2000 步预热（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）；共约 180 GPU·天。

结果（176 个测试物体，越低越好的是 CLIP-FID、FID、CMMD、LPIPS，越高越好的是 CLIP-I）[[2]](#ref-2)：

| 方法 | CLIP-FID ↓ | FID ↓ | CMMD ↓ | CLIP-I ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| Text2Tex | 31.83 | 187.7 | 2.738 | – | 0.1448 |
| SyncMVD | 29.93 | 189.2 | 2.584 | – | 0.1411 |
| Paint-it | 33.54 | 179.1 | 2.629 | – | 0.1538 |
| Paint3D（文本） | 30.17 | 185.7 | 2.755 | – | 0.1388 |
| Paint3D（图像） | 26.86 | 176.9 | 2.400 | 0.8871 | 0.1261 |
| TEXGen | 28.23 | 178.6 | 2.447 | 0.8818 | 0.1331 |
| **MaterialMVP** | **24.78** | **168.5** | **2.191** | **0.9207** | **0.1211** |

这些指标比的是渲染出来的图像，不是材质本身：它们说明“看起来更好”，不直接说明 metallic、roughness 预测得准。论文的消融实验只有定性比较。这也是材质生成普遍的问题：材质的真值很难大规模获得，定量评价大多停留在渲染图上。

| 模型卡 | MaterialMVP |
|---|---|
| **输入** | 白模 mesh；一张参考图（任意光照） |
| **三维表示** | mesh + UV 贴图（albedo、MR），多视角图像作中间表示 |
| **网络结构** | ZSNR SD2.1 初始化的多视角 UNet；albedo 和 MR 两组可学习材质 embedding（各 16 × 1024，交叉注意力注入）；多通道对齐注意力（MR 复用 albedo 的参考注意力输出，式 (10)） |
| **训练数据** | 7 万个 Objaverse / Objaverse-XL 物体；4 × 24 个视角、512 分辨率；成对参考图（不同光照和小的视角差），一致性损失 λ = 0.1；约 180 GPU·天 |
| **推理步骤** | 渲染几何条件 → 多视角生成 albedo 和 MR → 烘焙到 UV |
| **输出** | albedo 贴图和 metallic-roughness 贴图 |

### 5.5 烘焙材质通道

多视角生成了材质图之后，烘焙到 UV 的过程和[多视角贴图篇第 8 节](/deep-learning/3dgen-texture-mv/#8-完整的烘焙管线)的 RGB 贴图完全相同：对每个 texel（见[多视角贴图篇第 3.1 节](/deep-learning/3dgen-texture-mv/#31-uv-展开和接缝)）找到能看到它的视角，按入射角加权平均，没看到的地方补洞。区别在于几个细节：

- **albedo 和 MR 要用同一套权重和同一套可见性**，否则两张贴图的边界会错开。
- **MR 是标量**，可以和 albedo 一样按权重平均，但 metallic 理想情况下只取 0 或 1，平均之后边界处会出现中间值。实践中可以在烘焙后对 metallic 做一次阈值或轻微的锐化，不过本文读到的论文都没有说明是否这样做。
- **颜色空间**：albedo 在 sRGB 和线性空间之间转换时要小心（第 3.7 节）；生成模型通常在 sRGB 空间里训练和输出 albedo，在线性空间里输出 MR。

和 RGB 贴图比，材质贴图对视角之间的不一致更宽容：材质本身不随视角变化，各视角之间的差异只来自生成的误差，不再有“光照不同”这一来源（[多视角贴图篇第 9.3 节](/deep-learning/3dgen-texture-mv/#93-加权方式)的实验里，光照是最大的误差来源）。这正是“先去光照再烘焙”的意义。

## 6. 原生三维材质

### 6.1 TRELLIS.2 的材质阶段

多视角路线要经过“生成图像 → 烘焙到 UV”这个接口，看不到的地方要补，视角之间可能不一致。另一条路是把材质直接存在三维表示里。TRELLIS.2 [[3]](#ref-3) 就是这样做的（整体结构见[稀疏体素篇第 5 节](/deep-learning/3dgen-sparse/#5-trellis2)）：

- **表示**：O-Voxel 里每个活跃体素除了几何参数，还带 6 个材质通道：base color（3）、metallic、roughness、opacity，都在 $$[0, 1]$$ 里（[稀疏体素篇第 5.2 节](/deep-learning/3dgen-sparse/#52-o-voxel几何加材质)）。它直接对应 glTF 的金属度-粗糙度材质，多了一个透明度。
- **数据**：从带 PBR 贴图的 mesh 转成 O-Voxel 时，把每个活跃体素的中心投影到最近的三角形上，按 UV 在原始贴图里采样材质；反过来导出时，用三线性插值（见[Triplane 篇第 3.1 节](/deep-learning/triplane/#31-三线性插值)）从体素材质得到贴图或顶点颜色。训练材质 VAE 的数据是 TRELLIS-500K 里带 PBR 材质的子集（来自 Objaverse-XL、ABO、HSSD）。
- **VAE**：几何和材质各有一个 SC-VAE；材质 VAE 以几何的稀疏结构为条件（材质只存在于表面所在的体素上）。损失里材质部分用 L1，第二段训练再加上材质的感知损失。
- **生成**：第三阶段的 DiT（约 1.3B 参数，见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)）以输入图像（DINOv3（见[ViT 与 CLIP 篇第 6.4.5 节](/deep-learning/vit-clip/#645-dinov3)）特征）和第二阶段生成的几何 latent 为条件，生成材质 latent。

第三阶段可以单独用：给一个现有的 mesh，转成 O-Voxel、编码出几何 latent，再以图像为条件生成材质 latent。这就是一个“给现有 mesh 贴 PBR 材质”的模型，和第 5 节的多视角方法做的是同一件事，但完全不经过多视角图像。

| 模型卡 | TRELLIS.2 的材质阶段 |
|---|---|
| **输入** | 一张图像；几何 latent（由第二阶段生成，或由现有 mesh 编码得到） |
| **三维表示** | O-Voxel 上每个活跃体素 6 个材质通道（base color、metallic、roughness、opacity），压缩成材质 SC-VAE 的稀疏 latent |
| **网络结构** | 约 1.3B 参数的 DiT（宽 1536，30 个 block），AdaLN-single，三维 RoPE；DINOv3 图像条件；以几何 latent 为条件 |
| **训练数据** | 材质 VAE：TRELLIS-500K 中带 PBR 的子集；生成模型：约 80 万个资产（含 TexVerse），每个资产 16 个随机视角和光照的渲染图作为条件图像 |
| **推理步骤** | 稀疏结构 → 几何 latent → 材质 latent（rectified flow 采样）→ 材质 SC-VAE 解码到体素 → 导出 mesh 时插值到贴图或顶点 |
| **输出** | 带 PBR 材质（含透明度）的 mesh |

### 6.2 其他原生方法（简要）

TEXTRIX [[11]](#ref-11) 从标题看，是在三维的“属性网格”latent 上直接生成贴图，属于同一方向。本文只读了标题和摘要级别的信息，不展开。

原生三维材质的方向在 2025 年底开始变多，原因很直接：稀疏体素的 latent 已经能表示高分辨率的表面（[稀疏体素篇](/deep-learning/3dgen-sparse/)），在每个表面体素上多存几个材质通道，代价很小。

### 6.3 两条路线的对比

| | 多视角材质扩散（第 5 节） | 原生三维材质（第 6.1 节） |
|---|---|---|
| 先验来源 | 预训练的二维图像扩散模型（SD2.1）+ 几万个 PBR 资产微调 | 只有三维数据（几十万个 PBR 资产） |
| 多视角一致 | 靠多视角注意力，仍可能不一致 | 天然一致（只有一份三维材质） |
| 看不到的地方 | 要补洞（UV 空间或表面上） | 没有这个问题，每个表面体素都有材质 |
| 贴图分辨率 | 由生成图像的分辨率和视角数决定，可以超分到 2K 以上 | 由体素分辨率决定（$$1024^3$$ 级别），导出时插值；细小的图案（文字、花纹）受限 |
| 和几何的耦合 | 几何可以来自任何来源 | 几何要能转成 O-Voxel |
| 光照问题 | 参考图的光照要靠训练去掉（第 5.3、5.4 节） | 同样要靠训练：条件图像带光照，材质 latent 不带 |

一句话：**多视角路线借助二维模型的先验，细节更丰富；原生路线一致性更好，但受限于体素分辨率和三维数据量。** 这和几何生成里“多视角重建”与“原生三维 latent”之间的权衡是同一回事（[三维生成全景篇](/deep-learning/3dgen-overview/)）。

## 7. 光照感知的分数蒸馏：DreamMat

在大规模的多视角材质模型出现之前，另一种思路是优化：初始化一套材质参数（可以是一个小网络，输入表面点坐标，输出 albedo、metallic、roughness），用可微渲染器在某种环境光下渲染，把渲染图交给二维扩散模型做分数蒸馏（SDS，见[三维生成全景篇第 3.2 节](/deep-learning/3dgen-overview/#32-sds-的推导)），反向更新材质参数。

直接用普通的文生图模型做 SDS（见[三维生成全景篇第 3.2 节](/deep-learning/3dgen-overview/#32-sds-的推导)）有一个问题：模型心目中的“好看的图”带着某种光照（比如左上方有高光），优化会把这种光照“画”进 albedo 里，和 RGB 贴图的问题一样。DreamMat [[5]](#ref-5) 的办法是：微调一个**知道光照**的扩散模型。它额外接收两种条件：几何（深度、法线）和“这次渲染用的是哪种环境光”（用该环境光渲染几个预设材质的小球之类的方式表示）。这样扩散模型评价的是“在这个光照下，这张图对不对”，光照的效果完全由渲染器负责，优化就不会把光照烤进材质里。

这条路线每个物体都要优化几十分钟，比第 5、6 节的前馈模型（几十秒）慢得多，目前主要作为研究思路，大模型管线里不常用。本文只参考了它的摘要，这里只讲思路。

## 8. 横向对比

| | CLAY | Hunyuan3D 2.1 | MaterialMVP | TRELLIS.2 | DreamMat |
|---|---|---|---|---|---|
| 路线 | 多视角材质扩散 | 多视角材质扩散 | 多视角材质扩散 | 原生三维 | 分数蒸馏优化 |
| 条件 | 文本 / 图像 + 法线图 | 参考图 + 法线图 + CCM | 参考图 + 几何条件 | 图像 + 几何 latent | 文本 + 几何 |
| 输出 | diffuse、roughness、metallic | albedo、MR | albedo、MR | base color、metallic、roughness、opacity | albedo、metallic、roughness |
| 中间表示 | 4 个视角 | 多视角 | 6 个视角 | 稀疏体素 latent | 可微渲染 |
| 对齐办法 | 同一网络输出三种图 | 参考注意力输出共享给 MR 分支 | MCAA + 材质 embedding | 只有一份三维材质 | 渲染器保证 |
| 光照不变 | 训练数据 | 双参考图 + 一致性损失 | 双参考图 + 一致性损失 | 训练数据 | 光照感知的扩散模型 |
| 速度 | 前馈 | 前馈 | 前馈 | 前馈 | 每个物体优化 |
| 本文读的深度 | 概述 | 数据读正文，结构为摘要 | 方法和实验 | 方法 | 摘要 |

## 9. 实验：材质球、烤进去的光照和朴素去光照

大模型没法在 CPU 上跑，但本文的两个核心论点可以用几十行 NumPy 直接验证：**RGB 贴图换光照之后错多少**，以及**朴素的去光照在什么材质上失效**。全部计算在 CPU 上 3 秒左右。

### 9.1 设置

- **几何**：一个单位球，正交相机从 $$+z$$ 方向看，$$200 \times 200$$ 像素，每个像素的法线解析地算出。
- **渲染**：第 3.6 节的 `shade`，即式 (2) 加一个常数环境光：方向光强度 $$E = 3$$，环境光 $$0.08\, \mathbf c$$。
- **光源**：A 在左上前方，$$\mathbf l_A \propto (-0.5, 0.6, 0.65)$$；B 在右侧，$$\mathbf l_B \propto (0.8, 0.1, 0.6)$$；C 在下方，$$\mathbf l_C \propto (0.2, -0.8, 0.55)$$。
- **材质**：第 9.3 节用一个棋盘格的 albedo（橙色和蓝色交替），非金属，roughness 0.35。
- **误差**：所有图在线性空间里截断到 $$[0, 1]$$，在球面像素上算 RMSE。图片显示时做了 $$1/2.2$$ 的伽马。

完整代码在 `code/3dgen/pbr_shading.py`：`python pbr_shading.py check` 做 BRDF 的检查（第 9.5 节），`run` 生成结果和图。

### 9.2 材质球

图 1（第 3.9 节）是 10 个材质球：base color 相同，上排非金属、下排金属，roughness 从 0.1 到 0.9。它就是式 (5)–(8) 的直观版本：

- 非金属的高光是白色的（$$F_0 = 0.04$$，灰色），颜色来自漫反射；roughness 越大，高光越大、越暗，到 0.7 以上几乎看不出来。
- 金属的高光带着 base color，峰值比非金属高得多（第 3.8 节手算的 1.02 对 0.051）；没有漫反射，所以只有一个方向光时，高光以外几乎是黑的（第 3.9 节）。
- 粗糙的金属（0.9）看起来像一个偏暗的非金属。只看一张图，很难区分“粗糙的金属”和“深色的非金属”：这就是第 4.1 节说的分解的歧义。

### 9.3 烤进光照的贴图换光照后错多少

用光源 A 渲染一张“照片”，把它当作 RGB 贴图（这是只输出 RGB 的贴图管线实际交付的东西），然后在新光源下显示。有两种显示方式：

- **当作 albedo 再打一次光**：贴图被当成 base color，在新光源下按同样的材质渲染。这相当于把 RGB 贴图导入一个 PBR 引擎。
- **不打光**（当作自发光）：贴图原样显示。很多只有 RGB 贴图的资产就是这样用的。

真值是用真正的 albedo 和材质在新光源下渲染的结果。PBR 资产在任何光源下都等于真值（误差为 0）。

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-pbr/baked.png" alt="上排：真正的 albedo 和材质在三种光源下的渲染；下排：光源 A 下的照片和把它当贴图在三种光源下重新打光的结果">
<figcaption>图 2：上排，真值：albedo（左）和用 albedo + 材质在光源 A、B、C 下的渲染。下排：光源 A 下的照片（左），以及把这张照片当成 albedo、在 A、B、C 下再渲染一次的结果。旧的高光和暗部被保留下来，新的高光和暗部又叠加上去。</figcaption>
</figure>

| 新光源 | RGB 贴图当 albedo 再打光 | RGB 贴图不打光 | PBR |
|---|---|---|---|
| A（和拍照时相同） | 0.083 | 0 | 0 |
| B（侧面） | 0.185 | 0.269 | 0 |
| C（下方） | 0.200 | 0.298 | 0 |

三个观察：

1. **光源不变时，不打光的 RGB 贴图是完美的**，因为它本来就是那张照片。这就是为什么只看一张渲染图很难发现贴图里烤进了光照：在原来的光照下它总是对的。
2. **当作 albedo 再打光，即使光源不变也有误差（0.083）**：光照被算了两次，暗部更暗（图 2 下排第二张），高光处颜色被截断。
3. **光源一变，两种用法的误差都翻倍以上。** 光源从下方来时（C），照片里球的上半部分是亮的、下半部分是暗的，正好和真值相反；不打光的贴图误差达到 0.30，相当于每个通道平均错了 30% 的亮度范围。

### 9.4 朴素去光照在什么材质上失效

光源 A 已知、不加环境光，用式 (9) 从渲染图里除出 albedo，在 $$\mathbf n \cdot \mathbf l > 0.2$$ 的像素上和真值比较（背光的像素没有信息，不算）：

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-pbr/delight.png" alt="真值 albedo、非金属 roughness 0.1 的渲染图，以及用式 (9) 除出来的 albedo">
<figcaption>图 3：左，真值 albedo；中，非金属、roughness 0.1 时的渲染图；右，用式 (9) 除以漫反射项得到的“albedo”。漫反射部分被完美地还原了，但高光原样留在 albedo 里；灰色是背光、无法恢复的区域。</figcaption>
</figure>

| roughness | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|
| 非金属 | 0.810 | 0.087 | 0.029 | 0.013 | 0.009 |
| 金属 | 7.87 | 1.02 | 0.42 | 0.27 | 0.28 |

1. **粗糙的非金属，朴素除法几乎是对的。** roughness 0.7 以上，误差在 0.01 左右，剩下的误差来自那一点点镜面反射（$$F_0 = 0.04$$）和 $$(1 - F)$$ 因子。
2. **光滑的非金属，误差集中在高光处。** roughness 0.1 时误差 0.81，但图 3 右边可以看到，除了高光那一小块，其余地方都是对的。RMSE 被那一小块拉高了：高光处的“albedo”可以到几十（第 3.8 节的 130 倍）。实践中去光照模型最主要的工作就是去掉这些高光。
3. **金属完全不成立。** 金属没有漫反射，除出来的东西和 albedo 无关；roughness 0.1 时误差 7.9，粗糙的金属也有 0.27 左右。金属的 base color 只能从高光的颜色里推断，而高光只覆盖很小一块区域，这也是多视角、多光照观测对材质分解重要的原因。

这个实验是“光照已知、几何已知”的最理想情况，真实场景只会更难。它说明了为什么 Hunyuan3D 2.0 的去光照模型只能输出近似的 albedo（第 4.3 节），以及为什么要用大量 PBR 资产训练、直接输出材质的模型。

### 9.5 代码检查

`python pbr_shading.py check` 检查三件事：

- **漫反射的能量**：白色、粗糙度 1 的非金属平面，光和视线都垂直时，输出不小于 $$(1 - 0.04)/\pi$$（漫反射项）。
- **GGX 是概率密度**：对 $$\alpha = 0.1, 0.5, 0.9$$，把 $$D(\theta_h) \cos\theta_h \sin\theta_h \cdot 2\pi$$ 对 $$\theta_h \in [0, \pi/2]$$ 积分（20001 个点的梯形法），结果和 1 的差都小于 $$10^{-3}$$（第 3.3 节）。
- **金属的 Fresnel**：垂直入射时 $$F = F_0 =$$ base color。

### 9.6 局限

- 只有一个方向光加常数环境光，没有 IBL、没有阴影和相互反射。
- 只用了一个球和一种棋盘格 albedo；真实的材质分解要面对未知的几何和光照。
- 第 9.3 节的“当作 albedo 再打光”假设了材质已知（roughness 0.35），实际的 RGB 资产连这个都没有。

## 10. 总结

| 部件 | 做法 | 解决什么 | 留下什么问题 |
|---|---|---|---|
| 材质参数化 | 金属度-粗糙度：base color、metallic、roughness | 参数少、含义直观、各引擎通用 | 不能表示透明、次表面散射、各向异性等 |
| BRDF | Lambert 漫反射 + 微表面镜面反射（GGX、Schlick Fresnel、Smith G） | 实时、近似能量守恒 | 单次散射，粗糙表面能量略有损失 |
| 贴图约定 | glTF：base color（sRGB）+ MR 图（G 是 roughness、B 是 metallic，线性） | 直接导入引擎 | 通道和颜色空间容易弄错 |
| 去光照 | 图像到图像的去光照模型 | 得到近似的 albedo | 没有 metallic 和 roughness |
| 多视角材质扩散 | 多视角 UNet 同时输出 albedo 和 MR，共享参考注意力对齐；双参考图一致性训练 | 借助二维先验，细节丰富；能输出可用的 PBR 贴图 | 视角之间仍可能不一致；看不到的地方要补；评价只看渲染图 |
| 原生三维材质 | 每个体素存材质，在三维 latent 上生成 | 天然一致，没有补洞问题 | 分辨率受体素限制；只有三维数据 |
| 优化 | 光照感知的分数蒸馏 | 光照不会被烤进材质 | 每个物体都要优化，很慢 |

形状、贴图和材质都有了以后，离“能直接放进游戏里”还差重拓扑、部件拆分、UV 和绑定，这是系列最后一篇[可用资产篇](/deep-learning/3dgen-assets/)的内容。

## 11. 自检

1. 为什么 RGB 贴图换一个光照环境就不对？在原来的光照下它是对的吗？
2. 写出渲染方程，说明每一项的含义。只有一个方向光时它变成什么？
3. Lambert 漫反射为什么要除以 $$\pi$$？
4. 微表面 BRDF 的 $$D$$、$$F$$、$$G$$ 各回答什么问题？半程向量 $$\mathbf h$$ 为什么是关键？
5. GGX 在镜面反射方向上的值是多少？roughness 从 0.5 降到 0.1，这个值变成多少倍？为什么用 $$\alpha = r^2$$？
6. 非金属和金属的 $$F_0$$ 分别是多少？金属的“颜色”体现在哪一项？
7. 在金属度-粗糙度工作流里，metallic 具体改变了 BRDF 的哪两处？
8. glTF 的 metallicRoughnessTexture 里，metallic 和 roughness 分别在哪个通道？哪些贴图是 sRGB、哪些是线性的？
9. 为什么只有一个方向光时，金属球除了高光几乎是黑的？
10. 从一张照片里分解出 albedo、metallic、roughness 为什么是病态问题？举两个歧义的例子。
11. 朴素的“除以漫反射项”在哪三种情况下失效？
12. Hunyuan3D 2.1 和 MaterialMVP 怎样保证 albedo 图和 MR 图空间对齐？怎样让生成的材质不受参考图光照的影响？
13. TRELLIS.2 的材质存在哪里？它和多视角路线比各有什么优缺点？
14. DreamMat 为什么要用“知道光照”的扩散模型做分数蒸馏？

<details markdown="1">
<summary>参考答案</summary>

1. RGB 贴图存的是某个光照下看起来的颜色，高光和阴影被“烤”进去，换光照后旧的高光阴影不动、新的又叠加上去。在原来的光照下，如果不再打光，它是对的（第 9.3 节的误差为 0），所以只看一张渲染图很难发现问题（第 1.1、9.3 节）。
2. 式 (1)：出射亮度等于对半球上所有入射方向，BRDF 乘入射光乘 $$\mathbf n \cdot \mathbf l$$ 的积分；BRDF 只和材质有关，$$\mathbf n \cdot \mathbf l$$ 是斜射衰减。一个方向光时积分只剩一项，式 (2)：$$f\, E\, (\mathbf n \cdot \mathbf l)$$（第 3.1 节）。
3. 能量守恒：$$\mathbf c / \pi \cdot (\mathbf n \cdot \mathbf l)$$ 对半球积分等于 $$\mathbf c$$，反射的总能量不超过入射（第 3.2 节）。
4. $$D$$：多少小镜面朝向 $$\mathbf h$$；$$F$$：每个小镜面反射多少；$$G$$：多少小镜面被遮挡。只有法线等于 $$\mathbf h$$ 的小镜面能把 $$\mathbf l$$ 方向的光反射到 $$\mathbf v$$（第 3.2 节）。
5. $$1 / (\pi \alpha^2)$$；$$r = 0.5$$ 时 5.09，$$r = 0.1$$ 时 3183，约 625 倍（$$\alpha$$ 缩小 25 倍，平方后 625 倍）。$$\alpha = r^2$$ 让 roughness 的视觉变化大致线性（第 3.3 节）。
6. 非金属约 0.04（灰色）；金属的 $$F_0$$ 等于 base color。金属的颜色体现在镜面反射（Fresnel）里，没有漫反射（第 3.4、3.6 节）。
7. 决定 $$F_0$$（0.04 和 base color 之间插值）；用 $$(1 - m)$$ 关掉漫反射（式 (8)）。
8. G 通道是 roughness，B 通道是 metallic；base color 是 sRGB，MR、法线、遮蔽都是线性的（第 3.7 节）。
9. 金属没有漫反射，只反射环境；环境光几乎为 0 时，除了镜面反射方向附近，没有光可以反射（第 3.9 节）。
10. 一个像素只有一个 RGB 值，却由材质、法线、光照共同决定，未知数多于方程。例子：albedo 0.8 在光强 0.5 下和 albedo 0.4 在光强 1.0 下一样；亮斑可以是高光也可以是白色的 albedo；粗糙金属和深色非金属看起来相似（第 4.1、9.2 节）。
11. 有镜面反射的地方（高光留在 albedo 里）、背光处（除以接近 0 的数）、金属（没有漫反射）（第 4.2、9.4 节）。
12. 对齐：MR 分支或 MR 通道直接复用 albedo 的参考注意力输出（Hunyuan3D 2.1 的空间对齐多注意力，MaterialMVP 的 MCAA，式 (10)）。光照不变：每个样本用两张不同光照的参考图，加一致性损失（式 (11)，λ = 0.1）（第 5.3、5.4 节）。
13. 存在 O-Voxel 的每个活跃体素上，6 个通道（base color、metallic、roughness、opacity），压缩成材质 SC-VAE 的 latent。优点：天然多视角一致、没有补洞；缺点：分辨率受体素限制、只能用三维数据训练，拿不到二维扩散模型的先验（第 6.1、6.3 节）。
14. 普通扩散模型心目中的“好图”带着光照，SDS 会把这种光照画进 albedo；给扩散模型加上环境光条件后，光照效果由渲染器负责，扩散模型只评价“这个光照下对不对”（第 7 节）。

</details>

## 12. 要点回顾

- **贴图里要存材质，不是颜色。** RGB 贴图把拍照时的光照烤了进去，换光照后误差翻倍以上（第 9.3 节）；PBR 贴图存 base color、metallic、roughness，渲染器每帧重新计算。
- **PBR 的核心是 BRDF。** 漫反射 $$\mathbf c / \pi$$ 加微表面镜面反射 $$D F G / (4 (\mathbf n \cdot \mathbf l)(\mathbf n \cdot \mathbf v))$$；$$D$$ 是 GGX，$$\alpha = r^2$$；$$F$$ 是 Schlick 近似；$$G$$ 是 Smith 遮挡。
- **metallic 只做两件事**：把 $$F_0$$ 从 0.04 换成 base color，关掉漫反射。
- **glTF 的约定**：base color 是 sRGB；MR 图是线性的，G 是 roughness、B 是 metallic。
- **从照片分解材质是病态的**，只能靠数据先验和多视角、多光照观测。朴素除法在粗糙非金属上可用，在光滑表面的高光处和金属上完全失效（第 9.4 节）。
- **多视角材质扩散**（Hunyuan3D 2.1、MaterialMVP）是目前的主流：几何条件的多视角 UNet 同时输出 albedo 和 MR，MR 复用 albedo 的参考注意力来对齐，双参考图一致性训练去掉参考图的光照，再烘焙到 UV。
- **原生三维材质**（TRELLIS.2）把材质存在每个体素上，天然一致，但分辨率和数据受限。

**易错点**

- metallicRoughnessTexture 的通道是 **B = metallic、G = roughness**，不是 R、G。
- MR 图不能做 sRGB 伽马转换；base color 要。
- GGX 的 $$\alpha$$ 是 roughness 的**平方**，代码里直接把 roughness 当 $$\alpha$$ 会让材质整体显得更粗糙。
- 非金属的高光是**白色**的，金属的高光才带颜色；去光照后 albedo 上残留的白斑是高光，不是材质。
- 只有方向光时金属看起来是黑的，这不是材质错了，是缺少环境光；评价材质要在多种 HDRI 下看。
- MaterialMVP 等论文的定量指标比的是渲染图，不直接衡量 metallic、roughness 是否正确。
