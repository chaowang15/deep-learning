---
date: 2026-12-02 11:45:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [3D Generation, 3D]
keywords: >-
  3D generation, texture generation, texturing, UV mapping, UV unwrapping, texture atlas, texel, seam, xatlas, back-projection, baking, visibility, z-buffer, view weighting, cosine weighting, UV inpainting, LaMa, vertex propagation, TEXTure, Text2Tex, trimap, next best view, SyncMVD, synchronized multi-view diffusion, latent texture, self-attention reuse, Paint3D, TEXGen, UV-space diffusion, MV-Adapter, decoupled attention, raymap, position map, normal map, canonical coordinate map, CCM, Hunyuan3D-Paint, reference attention, multi-task attention, view dropout, view selection, super-resolution, delighting, RomanTex, multi-view consistency, ControlNet, depth-to-image.
summary: >-
  三维生成系列的第 5 篇（上），讲怎样给一个已有的 mesh 生成贴图。先讲贴图的基础：UV 展开和接缝、光栅化、从图像反投影到 UV、按入射角加权融合、没看到的地方怎样补；然后按四代方法讲：逐视角投影补画（TEXTure、Text2Tex）、多视角同步去噪（SyncMVD）、直接在 UV 空间生成（Paint3D、TEXGen）、以几何为条件的多视角扩散再烘焙（MV-Adapter、Hunyuan3D-Paint、RomanTex），每个代表模型用统一的“模型卡”说明输入、结构、数据、推理和输出；最后把完整的烘焙管线串起来。附一个 NumPy 实验：在圆环上把多视角图像烘焙到 UV，比较视角数、加权方式和两种补洞方法。
layout: note
title: "多视角贴图：从投影补画到以几何为条件的多视角扩散"
description: "Post 5a of the 3D generation series: generating textures for an existing mesh. Texture basics (UV unwrapping and seams, rasterization, back-projection, view-angle weighting, filling unseen texels); four generations of methods: per-view projection and inpainting (TEXTure, Text2Tex), synchronized multi-view denoising (SyncMVD), UV-space generation (Paint3D, TEXGen), and geometry-conditioned multi-view diffusion with baking (MV-Adapter, Hunyuan3D-Paint, RomanTex), each with a model card; the full baking pipeline; and a NumPy experiment baking multi-view images onto a torus."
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

# 多视角贴图：从投影补画到以几何为条件的多视角扩散

前两篇讲的 vecset（见[Vecset 篇第 3.3 节](/deep-learning/3dgen-vecset/#33-去掉坐标交叉注意力)）模型（CLAY、Hunyuan3D、TripoSG、Step1X-3D）只生成几何，输出是一个没有颜色的“白模”。要变成能用的资产，还要给它贴图：为表面的每一点决定颜色，存进一张二维的贴图里，通过 UV 坐标贴回到 mesh 上。

二维的图像扩散模型已经能画出非常好的图，问题是怎样让它为一个三维物体“画一张贴图”。它只会画单张图，而贴图要求从任何角度看都一致；它画的是“看起来像照片”的图，带着光照和阴影，而贴图要的是物体本身的颜色；它画不到被遮挡的地方，而贴图要覆盖整个表面。过去几年的方法，大致是一步步解决这几个问题的过程：先逐个视角画、投影到贴图上（TEXTure、Text2Tex），再让多个视角在去噪过程中同步（SyncMVD），也有直接在 UV 空间里生成的（Paint3D、TEXGen），最后收敛到现在的主流：**一个以几何为条件、一次生成多个一致视角的扩散模型，再把这些视角烘焙到 UV 上**（MV-Adapter、Hunyuan3D-Paint）。

这是“三维生成”系列的第 5 篇的上半部分，只讲 RGB 颜色的贴图。下半部分[《PBR 材质：从多视角分解到原生三维材质》](/deep-learning/3dgen-pbr/)讲金属度、粗糙度这些物理材质，以及直接在三维空间里生成材质的方法。

## 参考资料

本文主要参考 SyncMVD [[3]](#ref-3)、MV-Adapter [[6]](#ref-6) 和 Hunyuan3D 2.0 的贴图部分 [[7]](#ref-7) 三篇论文的方法、实现和实验部分，数字对照论文正文核对过。TEXTure、Text2Tex、Paint3D、TEXGen、RomanTex 参考了论文摘要和本系列调研时的笔记，没有逐节读正文。正文中用 [n] 标注具体出处，只在一处提到的论文直接在正文里给出链接。

- <a id="ref-1"></a>**[1] TEXTure**：Elad Richardson, Gal Metzer, Yuval Alaluf, Raja Giryes, Daniel Cohen-Or. *TEXTure: Text-Guided Texturing of 3D Shapes*. SIGGRAPH 2023. [arXiv:2302.01721](https://arxiv.org/abs/2302.01721)。逐视角用深度条件的扩散模型画，按 trimap 控制哪里保留、哪里重画。
- <a id="ref-2"></a>**[2] Text2Tex**：Dave Zhenyu Chen, Yawar Siddiqui, Hsin-Ying Lee, Sergey Tulyakov, Matthias Nießner. *Text2Tex: Text-driven Texture Synthesis via Diffusion Models*. ICCV 2023. [arXiv:2303.11396](https://arxiv.org/abs/2303.11396)。深度条件的补画模型，自动选择下一个视角。
- <a id="ref-3"></a>**[3] SyncMVD**：Yuxin Liu, Minshan Xie, Hanyuan Liu, Tien-Tsin Wong. *Text-Guided Texturing by Synchronized Multi-View Diffusion*. SIGGRAPH Asia 2024. [arXiv:2311.12891](https://arxiv.org/abs/2311.12891)。每一步去噪都把各视角投到 UV 上融合再投回去。
- <a id="ref-4"></a>**[4] Paint3D**：Xianfang Zeng et al. *Paint3D: Paint Anything 3D with Lighting-Less Texture Diffusion Models*. CVPR 2024. [arXiv:2312.13913](https://arxiv.org/abs/2312.13913)。先得到粗贴图，再在 UV 空间补全和超分，输出不带光照的贴图。
- <a id="ref-5"></a>**[5] TEXGen**：Xin Yu et al. *TEXGen: a Generative Diffusion Model for Mesh Textures*. ACM TOG (SIGGRAPH Asia) 2024. [项目页](https://cvmi-lab.github.io/TEXGen/)。直接在 UV 空间训练的扩散模型。
- <a id="ref-6"></a>**[6] MV-Adapter**：Zehuan Huang et al. *MV-Adapter: Multi-view Consistent Image Generation Made Easy*. ICCV 2025. [arXiv:2412.03632](https://arxiv.org/abs/2412.03632)。给 SD2.1 / SDXL 加一个可插拔的多视角 adapter，以位置图和法线图为条件生成贴图用的多视角图像。
- <a id="ref-7"></a>**[7] Hunyuan3D 2.0**：Tencent Hunyuan3D Team. *Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation*. 2025. [arXiv:2501.12202](https://arxiv.org/abs/2501.12202)，[代码](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)。第 4 节 Hunyuan3D-Paint：去光照、参考注意力加多视角注意力、几何条件、视角选择和烘焙。
- <a id="ref-8"></a>**[8] RomanTex**：Yifei Feng et al. *RomanTex: Decoupling 3D-aware Rotary Positional Embedded Multi-Attention Network for Texture Synthesis*. ICCV 2025. [CVF 页面](https://openaccess.thecvf.com/content/ICCV2025/html/Feng_RomanTex_Decoupling_3D-aware_Rotary_Positional_Embedded_Multi-Attention_Network_for_Texture_ICCV_2025_paper.html)。多视角注意力里加三维感知的 RoPE。
- <a id="ref-9"></a>**[9] LaMa**：Roman Suvorov et al. *Resolution-robust Large Mask Inpainting with Fourier Convolutions*. WACV 2022. [arXiv:2109.07161](https://arxiv.org/abs/2109.07161)。图像补全模型，MV-Adapter 用它补贴图里没看到的区域。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 贴图是什么；为什么几何和贴图分开做；四代方法；三个共同难题 |
| [2](#2-符号约定) | 符号约定 | 贴图、texel、视角、可见性、权重的记号 |
| [3](#3-从图像到贴图的基础) | 从图像到贴图的基础 | UV 展开和接缝；光栅化；反投影和可见性；按入射角加权；补洞；几何条件图 |
| [4](#4-第一代逐视角投影补画) | 逐视角投影补画 | TEXTure 的 trimap；Text2Tex 的自动选视角；误差累积和接缝 |
| [5](#5-第二代多视角同步去噪syncmvd) | 多视角同步去噪 | SyncMVD：每一步在 UV 上融合；自注意力复用；模型卡 |
| [6](#6-第三代在-uv-空间生成) | 在 UV 空间生成 | Paint3D、TEXGen；UV 空间的难处 |
| [7](#7-第四代以几何为条件的多视角扩散) | 以几何为条件的多视角扩散 | 共同结构；MV-Adapter；Hunyuan3D-Paint；RomanTex；对比 |
| [8](#8-完整的烘焙管线) | 完整的烘焙管线 | 从多视角图到一张贴图的每一步 |
| [9](#9-实验把多视角图像烘焙到-uv) | 实验 | 视角数和覆盖率；加权方式；两种补洞 |
| [10–12](#10-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **相机和投影**：世界坐标到像素坐标的变换见[三维基础篇](/deep-learning/3d-basics/)的相机内参、外参部分。
- **ControlNet、IP-Adapter 和参考注意力**：以深度、法线为条件的生成见 [ControlNet 篇](/deep-learning/controlnet/)；用图像做条件见 [IP-Adapter 篇](/deep-learning/ip-adapter/)。本文的“参考注意力”是同一类思路。
- **LDM 和 SD**：本文的模型都建立在 Stable Diffusion 上，见 [LDM 篇](/deep-learning/latent-diffusion/)和 [SD 篇](/deep-learning/stable-diffusion/)。
- **多视角扩散**：MVDream、Zero123++ 这类一次生成多个视角的模型见[三维生成全景第 4 节](/deep-learning/3dgen-overview/#4-路线二多视角扩散)。
- **几何的来源**：贴图的对象是 vecset 或稀疏体素模型生成的白模（见 [Vecset 篇](/deep-learning/3dgen-vecset/)、[稀疏体素篇](/deep-learning/3dgen-sparse/)），或者任何现有的 mesh。

## 1. 背景

本节介绍后文用到的基础知识和基本概念：贴图是什么，为什么生成三维资产时几何和贴图常常分开做，贴图方法经历了哪几代，以及它们共同面对的难题。这一章不做推导。

### 1.1 贴图是什么

mesh 只描述形状。颜色通常不存在顶点上（顶点太稀疏，存不下细节），而是存在一张二维图像里，叫**贴图**（texture）。连接两者的是 **UV 坐标**：mesh 的每个顶点除了三维坐标，还有一个二维坐标 $$(u, v) \in [0, 1]^2$$，表示它对应贴图上的哪个位置。渲染时，三角形内部的每个点用顶点 UV 插值得到自己的 UV，再去贴图上取颜色。

给 mesh 分配 UV 的过程叫 **UV 展开**（UV unwrapping）：把三维表面“剪开、摊平”到平面上，像把一个纸盒拆成平面图。一个封闭的曲面不可能不经剪开就摊平，所以展开后的贴图由若干块**图块**（chart，见[UV 和贴图篇第 4.4 节](/deep-learning/uv-texture/#44-接缝和图块在哪里切)）组成，图块之间的分界在三维表面上是连在一起的，这些分界线叫**接缝**（seam）。贴图上的一个像素叫 **texel**（texture element）。

### 1.2 为什么几何和贴图分开做

vecset 这一支的模型都是“先几何、后贴图”（[Vecset 篇第 5.6 节](/deep-learning/3dgen-vecset/#56-推理一次的完整流程)），原因有三个：

1. **复用二维先验。** 好的图像扩散模型是在几十亿张图上训练的，对颜色、材质、纹理细节的理解远超任何三维数据集（带高质量贴图的三维资产只有几万到几十万个）。把贴图问题转成“生成几张图”，就能借用这些先验。
2. **可以给任何 mesh 贴图。** 贴图模型的输入是一个 mesh 加一个条件（图像或文本），不关心 mesh 是怎么来的：生成的、扫描的、艺术家做的都行。
3. **分工明确。** 几何模型专心做几何，贴图模型专心做颜色，各自可以单独改进、单独训练。

代价是两者之间的接口：多视角图像要“烘焙”回 UV，过程中会遇到一致性、覆盖和光照的问题（第 1.4 节）。TRELLIS 这类联合生成几何和外观的模型绕开了这个接口，但又失去了上面的前两个好处（[稀疏体素篇第 1.3 节](/deep-learning/3dgen-sparse/#13-先生成结构再生成-latent)）。

### 1.3 四代方法

| 代 | 做法 | 代表 | 主要问题 |
|---|---|---|---|
| 1 | 逐视角用深度条件的扩散模型画，投影到贴图上，下一个视角只补没画过的地方 | TEXTure、Text2Tex | 前面画的会影响后面，误差累积；视角之间有接缝；慢 |
| 2 | 多个视角同时去噪，每一步都在 UV 上融合，保持一致 | SyncMVD | 仍是推理时的技巧，模型本身不知道多视角；光照烘焙在颜色里 |
| 3 | 直接在 UV 空间生成或补全贴图 | Paint3D、TEXGen | UV 图块是割裂的，相邻 texel 在三维里不一定相邻；三维训练数据少 |
| 4 | 训练一个以几何为条件、一次生成多个一致视角的模型，再烘焙到 UV | MV-Adapter、Hunyuan3D-Paint、RomanTex | 视角之外的地方要补；去光照；接缝 |

第 4 代是目前的主流，CLAY、Hunyuan3D 2.x、Step1X-3D、Seed3D 的贴图模块都属于这一类。

### 1.4 三个共同难题

不论哪一代，从图像到贴图都要面对三个问题：

- **一致性**：同一块表面在不同视角里要画成同样的颜色。如果每个视角各画各的，投到贴图上就会互相冲突，表现为接缝、重影和颜色跳变。
- **覆盖**：有限个视角总有看不到的地方（凹处、底部、被遮挡的部分），这些 texel 没有任何图像提供颜色，要用别的办法补。
- **光照**：扩散模型画的是“照片”，带着高光、阴影和环境光。直接投到贴图上，光照就被“烤”进了颜色里，换一个光照环境就不对了。这个问题在 PBR 篇里专门讲。

本文第 3 节讲解决这些问题的基础工具，第 4–7 节讲各代方法怎样用这些工具，第 9 节用一个小实验把覆盖、加权和补洞的效果定量衡量出来。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$T$$ | 贴图，$$H_T \times W_T \times 3$$ | `tex` | `(TEX, TEX, 3)` |
| $$t$$ | 一个 texel；$$(u_t, v_t)$$ 是它的 UV | | |
| $$p_t$$，$$\mathbf n_t$$ | texel 对应的表面点和法线 | `P`，`N` | `(TEX, TEX, 3)` |
| $$k = 1, \dots, K$$ | 视角编号 | | |
| $$I_k$$ | 第 $$k$$ 个视角的图像 | `img` | `(IMG, IMG, 3)` |
| $$\pi_k(p)$$ | 把三维点投影到第 $$k$$ 个视角的像素坐标 | `project` | |
| $$\mathbf d_k$$ | 从物体指向第 $$k$$ 个相机的单位向量 | `d` | `(3,)` |
| $$\mathrm{vis}_k(t)$$ | texel $$t$$ 在视角 $$k$$ 里是否可见（0 或 1） | `vis` | |
| $$w_k(t)$$ | 融合时视角 $$k$$ 对 texel $$t$$ 的权重 | `w` | |
| $$\alpha$$ | 入射角权重的指数 | `alpha` | |

## 3. 从图像到贴图的基础

### 3.1 UV 展开和接缝

UV 本身的原理（失真怎样衡量、为什么必须切开、LSCM、打包、烘焙和贴图编辑）在 [UV 和贴图篇](/deep-learning/uv-texture/)里单独详细讲，这里只说贴图生成用到的部分。UV 展开一般交给现成的工具：Blender 的 Smart UV Project，或者开源库 xatlas（SyncMVD 用它自动展开 [[3]](#ref-3)）。工具要在两个目标之间折中：

- **扭曲小**：三维表面上的面积和角度，摊平后尽量保持比例，否则贴图在有的地方分辨率高、有的地方低，图案会被拉伸。
- **接缝少**：接缝越少，图块越大，跨接缝的问题越少。

两者是矛盾的：一个球面不剪开就摊不平，剪得越多扭曲越小。艺术家手工展开时，会把接缝放在不显眼的地方（模型的背面、底部、凹处）。自动展开的结果通常有几十到上百个图块，接缝分布在各处，这对后面的“补洞”和“接缝处理”都不友好（第 3.5 节、第 9.4 节）。

另一个细节是**填充**（padding / dilation）：贴图在做 mipmap（多级缩小的贴图，见[UV 和贴图篇第 5.2 节](/deep-learning/uv-texture/#52-paddinggutter和-mipmap)）或双线性采样时，会取到图块边缘外面的 texel，如果那里是空白，接缝处就会出现一条黑边。所以烘焙完成后要把每个图块向外“扩”几个 texel。

### 3.2 光栅化：每个像素对应哪个 texel

给定 mesh、UV 和相机，**光栅化**（rasterization）把三角形投影到屏幕像素网格上，对每个像素找出离相机最近的那个三角形，以及像素落在该三角形里的**重心坐标**（barycentric coordinates）：即三个非负权重 $$(\lambda_0, \lambda_1, \lambda_2)$$，满足 $$\lambda_0 + \lambda_1 + \lambda_2 = 1$$ 且像素对应的表面点为 $$p = \lambda_0 v_0 + \lambda_1 v_1 + \lambda_2 v_2$$。用同一组权重对顶点的属性做线性插值，就得到这个像素对应的三维位置、法线和 UV。这一步通常用可微的光栅化库完成（nvdiffrast、PyTorch3D），一次可以输出很多张“属性图”：

- **深度图**：每个像素到相机的距离，第 1 代方法用它做 ControlNet 的条件；
- **法线图**：每个像素的表面法线；
- **位置图**：每个像素对应的三维坐标（归一化到 $$[0, 1]^3$$ 当作 RGB），也叫规范坐标图（canonical coordinate map，CCM）；
- **UV 图**：每个像素对应的 $$(u, v)$$，用来把图像的颜色写回贴图。

光栅化同时也做了**可见性**判断：渲染时维护一张与屏幕同尺寸的**深度缓冲（z-buffer）**，记录每个像素当前看到的最小深度，只有更近的三角形才会覆盖已有像素，因此被挡住的背面或内部表面不会出现在图像里。

### 3.3 反投影：从图像写回贴图

把一张图像的颜色写到贴图上叫**反投影**（back-projection）或**烘焙**（baking）。有两种方向：

- **从像素出发**：对图像的每个像素，用 UV 图找到它对应的 texel，把颜色写进去。实现简单，但贴图的分辨率通常比图像高，一个像素对应好几个 texel，会留下空隙。
- **从 texel 出发**：对贴图的每个 texel，取它对应的表面点 $$p_t$$，投影到图像上 $$\pi_k(p_t)$$，如果可见就在图像里采样颜色。这样每个 texel 都有值，不会有空隙。本文第 9 节的实验用这种方式。

可见性的判断用视角 $$k$$ 的深度图：$$p_t$$ 的深度和深度图在 $$\pi_k(p_t)$$ 处的值相等（在一个小容差内），说明这个点没有被挡住；另外要求 $$\mathbf n_t^\top \mathbf d_k > 0$$，即这一面朝向相机。

### 3.4 多视角融合：按入射角加权

一个 texel 往往同时被好几个视角看到，各视角给出的颜色不完全一样。最常见的融合方式是加权平均：

<span id="eq-1"></span>

$$
T(t) = \frac{\sum_{k} w_k(t)\, I_k(\pi_k(p_t))}{\sum_k w_k(t)}, \qquad w_k(t) = \mathrm{vis}_k(t)\,\big(\mathbf n_t^\top \mathbf d_k\big)^{\alpha} \tag{1}
$$

$$\mathbf n_t^\top \mathbf d_k$$ 是表面法线和视线方向夹角的余弦。为什么按它加权？表面正对相机时，一个像素覆盖的表面面积最小，图像对这块表面的“采样”最密、最清晰；表面越倾斜，一个像素覆盖的面积越大（和余弦成反比），在掠射角下，一个像素可能横跨好几个 texel，颜色被平均得很模糊。所以越正对的视角越可信。

<details class="callout" markdown="1">
<summary>直觉：为什么采样清晰度和余弦成正比？</summary>

设表面上一小块面积为 $$dA_{\text{surf}}$$，其法线 $$\mathbf n_t$$ 与视线 $$\mathbf d_k$$ 的夹角为 $$\theta$$（$$\cos\theta = \mathbf n_t^\top \mathbf d_k$$）。在正交投影下，这块表面在像平面上的投影面积是 $$dA_{\text{img}} = dA_{\text{surf}} \cos\theta$$。反过来看，像平面上 **1 个像素** 对应的真实表面面积为 $$dA_{\text{surf}} / dA_{\text{img}} = 1 / \cos\theta$$：当 $$\theta = 60^\circ$$（$$\cos\theta = 0.5$$）时，1 个像素已经摊到 2 倍大的表面；当 $$\theta = 84^\circ$$（$$\cos\theta \approx 0.1$$）时，1 个像素横跨 10 倍的表面面积，高频纹理会被像素盒式滤波彻底抹平。因此按 $$(\cos\theta)^\alpha$$ 加权，本质上是按该视角在此处的有效空间采样密度加权。

</details>

指数 $$\alpha$$ 控制“偏向正对视角”的程度：

- $$\alpha = 0$$：所有可见视角等权平均。模糊的掠射视角也平等参与，结果偏糊；如果视角之间不一致，会出现重影。
- $$\alpha$$ 很大：几乎只用最正对的那个视角。最清晰，但每个 texel 用的视角会在某些地方突然切换，视角之间颜色不一致时，切换处就是一条接缝。
- 中间的值是折中。SyncMVD 在最终烘焙时用 $$\alpha = 6$$，去噪过程中则让 $$\alpha$$ 从小到大逐步增加（早期各视角平等地贡献，后期保留细节）[[3]](#ref-3)；MV-Adapter 也用按入射角加权的融合 [[6]](#ref-6)。

第 9.3 节的实验比较了 $$\alpha = 0, 1, 4$$ 和“只用最正对的视角”。

### 3.5 没看到的地方：补洞

融合之后，没有任何视角看到的 texel 是空的。补的方法有三类：

- **在 UV 图上补**：把贴图当作一张普通图像，用图像补全模型（MV-Adapter 用 LaMa [[9]](#ref-9) [[6]](#ref-6)）或简单的扩散填充。问题是 UV 图上相邻的 texel，在三维表面上不一定相邻（接缝两侧在 UV 图里可能相距很远），反过来，三维中相邻的点可能分在两个图块里。只在 UV 图里补，接缝处会出现颜色断层（第 9.4 节的实验）。
- **在表面上补**：在三维表面上传播颜色。Hunyuan3D-Paint 先把贴图的颜色转到 mesh 的顶点上，再让每个没有颜色的 texel 取和它相连的、有颜色的顶点的加权平均，权重是几何距离的倒数 [[7]](#ref-7)。这种传播天然跨过接缝。
- **用生成模型补**：Paint3D、Seed3D 在 UV 空间训练一个补全的扩散模型（第 6 节），能补出有意义的纹理，而不只是把周围颜色抹过去。

更根本的办法是减少空洞：选更多、更好的视角（第 7.3 节 Hunyuan3D-Paint 的贪心选视角）。

### 3.6 几何条件图

贴图模型知道物体的形状，靠的是光栅化出来的几何属性图（第 3.2 节）。不同的方法用不同的图：

| 条件 | 内容 | 是否依赖视角 | 用在哪里 |
|---|---|---|---|
| 深度图 | 到相机的距离 | 是 | TEXTure、Text2Tex、SyncMVD（ControlNet） |
| 法线图（相机坐标） | 相机坐标系下的法线 | 是 | SyncMVD（ControlNet） |
| 法线图（世界坐标） | 世界坐标系下的法线，同一点在各视角里颜色相同 | 否 | MV-Adapter、Hunyuan3D-Paint |
| 位置图 / CCM | 每个像素的三维坐标 | 否 | MV-Adapter、Hunyuan3D-Paint |

“不依赖视角”的条件有一个重要的好处：同一个表面点在所有视角里的条件值相同，模型可以借此知道“这个视角的这个像素和那个视角的那个像素是同一个点”，对多视角一致性很有帮助。Hunyuan3D-Paint 把它们叫作规范（canonical）法线图和规范坐标图 [[7]](#ref-7)。


## 4. 第一代：逐视角投影补画

第一代方法的思路最直接：拿一个以深度图为条件的图像扩散模型（depth-to-image，或 SD 加深度 ControlNet），绕着物体一个视角一个视角地画，每画一个视角就投影到贴图上。

**TEXTure** [[1]](#ref-1)。每到一个新视角，先把当前的贴图渲染到这个视角，然后把图像分成三类区域（trimap）：

- **keep**：已经从更好的角度画过的区域，保持不变；
- **refine**：画过、但当时是从倾斜的角度看的区域，允许在原有颜色的基础上修改；
- **generate**：还没有画过的区域，从头生成。

扩散模型按这个划分去噪（generate 区域自由生成，keep 区域每一步都用已有内容替换），画完后投影回贴图。这样后面的视角不会破坏前面画好的内容，又能改进前面画得不好的地方。

**Text2Tex** [[2]](#ref-2)。思路相同，用一个带深度条件的补画（inpainting）模型，区域也分成几类；另外加了一个**自动选视角**的步骤：每次选择能看到最多“未画区域”或“画得不好的区域”的视角作为下一个。

**这一代的问题。**

- **误差累积**：第一个视角画的东西决定了后面所有视角的“已知条件”，早期的错误（比如在侧面画了一张脸）会一直保留下来。
- **接缝**：每个视角只补自己负责的区域，相邻区域由不同的视角、在不同的“上下文”下画出，颜色和风格很难完全衔接。SyncMVD 的论文指出，TEXTure 和 Text2Tex 的结果有明显的碎片化和接缝，尤其在背面 [[3]](#ref-3)。
- **慢**：视角串行处理，每个视角都要完整去噪一次。MV-Adapter 的测试里，TEXTure 每个物体 90 秒，Text2Tex 421 秒 [[6]](#ref-6)。
- **光照**：扩散模型按“照片”的方式画，阴影和高光都会被投到贴图上。

## 5. 第二代：多视角同步去噪（SyncMVD）

### 5.1 思路：在去噪的每一步都对齐

第一代的问题在于“先画完一个视角，再画下一个”。SyncMVD [[3]](#ref-3) 改成**所有视角同时去噪**，并且在**每一步**都让它们在贴图上达成一致：

1. 初始化一张“latent 贴图”（UV 空间里的 latent，512×512），填标准正态噪声，渲染到 10 个视角，得到每个视角的初始噪声 latent（96×96）。
2. 每一步去噪：每个视角各自用 SD 加 ControlNet 预测干净的 latent $$\hat Z_{0\mid t}^{(k)}$$。
3. **同步**：把每个视角的预测投影到 UV 空间，得到各自的“部分贴图”，按式 (1) 的余弦权重融合成一张 latent 贴图；再从融合后的贴图采样出下一步的 latent，渲染回各个视角。
4. 重复到去噪结束。

因为每一步都经过同一张贴图，各视角的内容从一开始就被“拉”到一起：早期的大结构（哪里是什么颜色）在各视角之间是共享的，后期的细节才各自展开。融合权重的指数 $$\alpha$$ 随去噪逐步增大：早期各视角平等地贡献，后期偏向正对的视角以保留细节 [[3]](#ref-3)。

在 latent 空间里投影有一个麻烦：每个视角只覆盖贴图的一部分，投到 UV 上的“部分贴图”很稀疏。SyncMVD 用基于 Voronoi 的填充（每个空 texel 取最近的有值 texel）补满每个视角的部分贴图，再做融合 [[3]](#ref-3)。

### 5.2 自注意力复用

只在 latent 上同步还不够：各视角的去噪网络互不知道对方，生成的风格可能不同。SyncMVD 还修改了 SD 的自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）：把多个视角的 token 拼在一起做注意力，每个视角除了看自己，还看它的相邻视角、关于正面对称的“镜像”视角，以及一个参考视角（默认是正面）[[3]](#ref-3)。参考视角只在去噪的前一段使用，之后去掉。论文发现，让所有视角两两互相注意反而会损失细节。

这和第 4 代方法里的“多视角注意力”是同一个想法，区别在于 SyncMVD 不训练任何参数，只在推理时修改注意力的连接方式。

### 5.3 最后几步和烘焙

latent 贴图解码出的图像质量不好（SD 的 VAE 是为正常图像训练的，UV 空间里的 latent 拼接会破坏它的统计），所以最后若干步切换回各视角的屏幕空间去噪，只保留自注意力复用。去噪完成后，每个视角用 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）解码成 RGB 图像，按余弦权重（$$\alpha = 6$$）投影融合成最终的贴图 [[3]](#ref-3)。

### 5.4 模型卡：SyncMVD

| 项 | 内容 |
|---|---|
| **输入** | 一个带 UV 的 mesh（没有 UV 时用 xatlas 自动展开）和一段文本；每个视角的提示词加上“front view”之类的方向词 |
| **3D 表示** | 512×512 的 latent 贴图；10 个正交相机（赤道上每隔 45° 一个，再加两个从上方看的） |
| **网络结构** | 不训练：Stable Diffusion 1.5 加 ControlNet 1.1（深度或法线条件）；自注意力改为跨视角 |
| **训练数据** | 无 |
| **推理步骤** | 初始化噪声贴图 → 每一步各视角预测干净 latent → 投到 UV、余弦加权融合、Voronoi 填充 → 渲染回各视角 → 最后几步在屏幕空间去噪 → VAE 解码 → 余弦加权（$$\alpha = 6$$）烘焙 |
| **输出** | RGB 贴图（光照烘焙在里面）；去噪 60–150 秒 |
| **开源** | 代码开源 |

**结果**（论文表 1，FID 越低越好，CLIP 越高越好）[[3]](#ref-3)：SyncMVD 的 FID（见[评测指标篇第 5 节](/deep-learning/metrics/#5-fid)）为 50.26，TEXTure 74.36，Text2Tex 71.20，Paint3D 72.01；CLIP（见[ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）分数 27.06，高于其他方法。用户研究在颜色自然、瑕疵少、三维一致性和文本对齐上都排第一。

**局限**（论文自述）：光照被烘焙进贴图；模型偏向正面视角，底部视角会画出不该有的内容（比如在车底画出进气格栅）。后者是“每个视角加一个方向提示词”的副作用：SD 很少见过“物体底部”的图，不知道该画什么。

## 6. 第三代：在 UV 空间生成

既然最终要的是一张贴图，能不能直接在 UV 空间里生成？

**Paint3D** [[4]](#ref-4)（CVPR 2024）走的是“粗到细”：先用深度条件的扩散模型从几个视角生成并投影，得到一张有空洞、带光照的粗贴图；再用两个在 UV 空间训练的扩散模型，一个补全空洞，一个做超分辨率，输出 2K 的贴图。UV 空间的模型以“位置图”（每个 texel 对应的三维坐标，按 UV 排布）为条件，借此知道每个 texel 在表面上的位置。论文强调输出的是“不带光照”的贴图（lighting-less），可以在渲染时重新打光。

**TEXGen** [[5]](#ref-5)（SIGGRAPH Asia 2024）更进一步：一个 7 亿参数、完全在 UV 空间训练的扩散模型，网络交替使用两种操作：在 UV 图上做二维卷积（处理图块内部的局部纹理），以及在三维点云上做注意力（处理跨图块、跨接缝的关系）。这是在正面回应 UV 空间的根本问题：UV 图上的邻居不等于表面上的邻居。

**UV 空间生成的难处。**

- UV 展开因模型而异，同一个物体可以有无数种展开方式，图块的排布对网络来说几乎是随机的。网络必须借助位置图或三维注意力才能理解“哪些 texel 在表面上相邻”。
- 训练数据只能来自带贴图的三维资产，数量远少于二维图像，二维先验用不上或只能间接用上。

所以这一代没有成为主流，但它的“UV 空间补全”被保留了下来，作为第 4 代管线里补洞的一步（Seed3D 用 UV 空间的 DiT 补洞）。

## 7. 第四代：以几何为条件的多视角扩散

### 7.1 共同结构

第 4 代的核心是一个**训练过的多视角生成模型**：输入 mesh 的几何条件图和一张参考图（或文本），一次生成 6 个左右彼此一致的视角，再烘焙到贴图上。它和第 2 代的区别是：一致性由训练得到，而不是靠推理时的技巧；和三维生成全景里的多视角扩散（MVDream、Zero123++，见[三维生成全景第 4 节](/deep-learning/3dgen-overview/#4-路线二多视角扩散)）的区别是：它以一个确定的几何为条件，生成的图像要和几何严格对齐。

各家的结构可以归纳成在 SD 的 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)）上加四样东西：

<figure class="g3-fig">
<svg viewBox="0 0 820 250" role="img" aria-label="几何条件多视角扩散的结构">
  <rect x="300" y="70" width="220" height="110" rx="10" fill="#fff7e6" stroke="#b7791f"/>
  <text x="410" y="96" text-anchor="middle" class="lab">SD U-Net（冻结或微调）</text>
  <text x="410" y="118" text-anchor="middle" class="sm">每个 block 的自注意力旁边加：</text>
  <text x="410" y="138" text-anchor="middle" class="acc">① 多视角注意力</text>
  <text x="410" y="158" text-anchor="middle" class="acc">② 参考图注意力</text>
  <rect x="20" y="20" width="220" height="56" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="130" y="44" text-anchor="middle" class="lab">③ 几何条件图</text>
  <text x="130" y="62" text-anchor="middle" class="sm">世界坐标法线图 + 位置图（CCM）</text>
  <rect x="20" y="96" width="220" height="56" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="130" y="120" text-anchor="middle" class="lab">参考图 / 文本</text>
  <text x="130" y="138" text-anchor="middle" class="sm">参考图经冻结的 U-Net 在 t = 0 编码</text>
  <rect x="20" y="172" width="220" height="56" rx="8" fill="#eef4fb" stroke="#2f5d8a"/>
  <text x="130" y="196" text-anchor="middle" class="lab">④ 相机信息</text>
  <text x="130" y="214" text-anchor="middle" class="sm">视角 embedding 或 raymap</text>
  <line x1="240" y1="48" x2="298" y2="95" stroke="#667085" marker-end="url(#ar3)"/>
  <line x1="240" y1="124" x2="298" y2="124" stroke="#667085" marker-end="url(#ar3)"/>
  <line x1="240" y1="200" x2="298" y2="160" stroke="#667085" marker-end="url(#ar3)"/>
  <rect x="580" y="70" width="220" height="110" rx="10" fill="#f3eefb" stroke="#6b46c1"/>
  <text x="690" y="100" text-anchor="middle" class="lab">6–12 个一致的视角</text>
  <text x="690" y="122" text-anchor="middle" class="sm">（超分）→ 反投影、加权融合</text>
  <text x="690" y="142" text-anchor="middle" class="sm">→ 补洞 → 贴图</text>
  <line x1="520" y1="125" x2="578" y2="125" stroke="#667085" marker-end="url(#ar3)"/>
  <defs><marker id="ar3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#667085"/></marker></defs>
</svg>
<figcaption>图 1：第 4 代贴图模型的共同结构。在 SD 的 U-Net 上加多视角注意力、参考图注意力、几何条件和相机信息，一次生成多个对齐几何的视角，再烘焙成贴图。</figcaption>
</figure>

1. **多视角注意力**：让各视角的 token 互相注意，保证一致。它和第 2 代 SyncMVD 的自注意力复用是同一个思路，但这里的参数是训练出来的。
2. **参考图注意力**：把参考图的特征注入到每个视角，让生成的颜色和参考图一致（图生贴图）。做法类似 IP-Adapter 和“reference-net”：参考图过一遍 U-Net（时间步设为 0，即不加噪），在每个自注意力之前把特征存下来，生成分支的注意力额外看这些特征。
3. **几何条件**：不依赖视角的法线图和位置图（第 3.6 节），经过一个编码器后加到 U-Net 里，或者过 VAE 后和噪声 latent 在通道上拼接。
4. **相机信息**：告诉模型每张图是从哪个方向看的，用可学习的视角 embedding，或者每个像素一条射线的 **raymap**（为每个像素记录相机光心 $$\mathbf o$$ 与单位射线方向 $$\mathbf d$$，常见写法是 6 通道的 Plücker 坐标 $$(\mathbf d,\ \mathbf o \times \mathbf d)$$，直接把相机内、外参编码成和图像同尺寸的特征图）。

### 7.2 MV-Adapter

MV-Adapter [[6]](#ref-6) 的出发点是**不动基础模型**：SD2.1 或 SDXL 的权重全部冻结，只训练一个可插拔的 adapter。

**解耦注意力。** 每个空间自注意力层被“复制”成两个新层：一个多视角注意力层，一个图像交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）层，权重从原来的自注意力复制而来，输出投影零初始化（训练开始时 adapter 不改变原模型的输出，见 [ControlNet 篇](/deep-learning/controlnet/)的零卷积）。三者并联，输入相同，输出相加：

<span id="eq-2"></span>

$$
\mathbf f_{\text{out}} = \mathrm{SelfAttn}(\mathbf f) + \mathrm{MVAttn}(\mathbf f) + \mathrm{ImgCrossAttn}(\mathbf f, \mathbf f_{\text{ref}}) + \mathbf f \tag{2}
$$

论文比较了串联和并联：并联在图生多视角上 PSNR 22.131，串联 20.687 [[6]](#ref-6)。并联让新层直接继承原自注意力的输入分布，复制来的权重从一开始就“有用”。

**贴图用的视角和注意力。** 6 个视角：水平方向 4 个（仰角 0°），加上正上方和正下方。多视角注意力分“行”和“列”两种：同一行（水平的 4 个视角）之间互相注意，同一列（前、上、后、下）之间互相注意 [[6]](#ref-6)。

**几何条件。** 每个视角的世界坐标位置图和法线图拼成 6 个通道，经过一个轻量的卷积“条件引导器”，多尺度的特征加到 U-Net 编码器对应的层上（和 T2I-Adapter 的做法类似，见 [T2I-Adapter 篇](/deep-learning/t2i-adapter/)）。参考图用冻结的 U-Net 在 $$t = 0$$ 编码。

**从视角到贴图。** 生成的多视角图按入射角加权反投影到 UV；没有被覆盖的区域，从当前贴图渲染出来，用 LaMa [[9]](#ref-9) 补全 [[6]](#ref-6)。

| 项 | 内容 |
|---|---|
| **输入** | mesh 的 6 个视角的位置图和法线图；参考图或文本 |
| **3D 表示** | 6 个视角（4 个水平 + 上 + 下），SD2.1 版 512、SDXL 版 768 |
| **网络结构** | 冻结的 SD2.1 / SDXL；adapter 含多视角注意力、图像交叉注意力（并联、零初始化）和卷积条件引导器；可训练参数 127M（SD2.1）/ 490M（SDXL） |
| **训练数据** | Objaverse 的子集（约 7 万个，用 Cap3D 的描述；此数字来自论文附录的转述） |
| **推理步骤** | 光栅化位置图和法线图 → 生成 6 个视角 → 按入射角加权反投影 → LaMa 补未覆盖区域 |
| **输出** | RGB 贴图；SDXL 图像条件版每个物体 33 秒（RTX 4090） |
| **开源** | 代码和权重开源 |

**贴图结果**（论文表 3，多视角渲染的 FID 和 KID，越低越好；时间在 RTX 4090 上）[[6]](#ref-6)：

| 方法 | FID ↓ | KID ↓（×10⁻⁴） | 时间 |
|---|---|---|---|
| TEXTure | 56.44 | 61.16 | 90 s |
| Text2Tex | 58.43 | 60.81 | 421 s |
| Paint3D | 44.38 | 47.06 | 60 s |
| SyncMVD | 36.13 | 42.28 | 50 s |
| MV-Adapter（SD2.1，文本） | 38.19 | 42.83 | 18 s |
| MV-Adapter（SDXL，文本） | 32.75 | 35.18 | 32 s |
| MV-Adapter（SDXL，图像） | 27.28 | 29.47 | 33 s |

同样以文本为条件，SD2.1 版和 SyncMVD 差不多，换成 SDXL 后明显更好：论文自己也说，质量很大程度上取决于基础模型。adapter 的好处是可以随基础模型一起升级。

### 7.3 Hunyuan3D-Paint

Hunyuan3D 2.0 的贴图模块 [[7]](#ref-7) 是一个完整的工程管线，分三段：预处理、多视角生成、烘焙。

**预处理：去光照（见[PBR 篇第 4.1 节](/deep-learning/3dgen-pbr/#41-分解是病态的)）。** 用户给的参考图带着光照（阴影、高光）。Hunyuan3D-Paint 先用一个图像到图像的“去光照”模型把它转成均匀白光下的样子。这个模型的训练数据是成对渲染的：同一个三维资产，一次在随机的 **HDRI 环境光**（高动态范围全景环境贴图，用来模拟真实世界来自四面八方的复杂光照）下渲染，一次在均匀白光下渲染。多视角生成模型也只用白光下的渲染图训练 [[7]](#ref-7)。这样整个管线生成的贴图接近物体本身的颜色。

**多视角生成：多任务注意力。** 基础模型是 SD2.1（从 zero terminal SNR 的 $$v$$-prediction 版本初始化，两者原理分别见 [SD 篇第 5.2 节](/deep-learning/stable-diffusion/#52-推理scheduler-决定怎么走下一步)和 [DDPM 篇第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)）。参考图走一个单独的分支：用**冻结的原始 SD2.1 权重**，时间步为 0，在每个自注意力之前缓存特征。生成分支的注意力是三项之和：

<span id="eq-3"></span>

$$
Z = Z_{\text{SA}} + \lambda_{\text{ref}}\,\mathrm{softmax}\!\Big(\frac{Q_{\text{ref}}K_{\text{ref}}^\top}{\sqrt d}\Big)V_{\text{ref}} + \lambda_{\text{mv}}\,\mathrm{softmax}\!\Big(\frac{Q_{\text{mv}}K_{\text{mv}}^\top}{\sqrt d}\Big)V_{\text{mv}} \tag{3}
$$

$$Z_{\text{SA}}$$ 是原来的自注意力，第二项看参考图的特征，第三项看其他视角，三者并联 [[7]](#ref-7)。论文特别指出参考分支不和生成分支共享权重，这和一些早期的 reference-net 做法不同：冻结的原始权重对参考图的编码更稳定。

**几何条件和视角。** 规范法线图和规范坐标图（CCM，第 3.6 节）先过 VAE，再和噪声 latent 在通道上拼接（U-Net 的输入卷积相应地加宽）；每个预设视角有一个可学习的 embedding [[7]](#ref-7)。

**训练技巧：视角 dropout（见[神经网络基础第 3.3.3 节](/deep-learning/nn-basics/#333-dropout)）。** 预设 44 个视角，每个 batch 随机选 6 个训练。这样模型见过各种视角组合，推理时可以生成任意多个视角；参考图从随机的方位角、仰角在 -20° 到 20° 之间渲染，避免模型学到“参考图就是正面”的捷径 [[7]](#ref-7)。

**推理：贪心选视角。** 从 4 个正交视角开始，每次从候选视角里选一个能新覆盖最多 UV 面积的加进来，最多 12 个；实际用 8 到 12 个视角。每张生成的图用一个单图超分模型放大，再烘焙到 UV 上 [[7]](#ref-7)。

**补洞：顶点传播。** 没有被任何视角覆盖的 texel，用第 3.5 节的顶点传播填补：先把贴图颜色转到顶点上，空 texel 取与它相连的有色顶点的加权平均，权重是几何距离的倒数 [[7]](#ref-7)。

| 项 | 内容 |
|---|---|
| **输入** | 白模 mesh；一张参考图（去光照后使用） |
| **3D 表示** | 训练时 44 个预设视角中随机 6 个，512×512；推理 8–12 个视角 |
| **网络结构** | SD2.1（ZSNR v-prediction）；参考分支用冻结的原始权重；多任务注意力（自注意力 + 参考注意力 + 多视角注意力并联）；法线图和 CCM 过 VAE 后与噪声拼接；可学习的视角 embedding。另有一个去光照模型和一个超分模型 |
| **训练数据** | 自建的大规模三维数据集，在均匀白光下渲染（数量未公开） |
| **训练** | 512×512，8 万步，batch 48，学习率 5e-5，1000 步预热 |
| **推理步骤** | 去光照 → 贪心选 8–12 个视角 → 生成多视角 → 逐张超分 → 反投影到 UV → 顶点传播补洞 |
| **输出** | RGB 贴图（接近白光下的颜色）；2.1 版改为 PBR（见[PBR 篇第 5.3 节](/deep-learning/3dgen-pbr/#53-hunyuan3d-21)） |
| **开源** | 权重和代码开源；Paint 模型约 1.3B（调研笔记） |

**结果**（论文表 3，文本生贴图）[[7]](#ref-7)：

| 方法 | CMMD ↓ | FID$$_{\text{CLIP}}$$ ↓ | CLIP 分数 ↑ | LPIPS ↓ |
|---|---|---|---|---|
| TEXTure | 3.047 | 35.75 | 0.8499 | 0.0076 |
| Text2Tex | 2.811 | 31.72 | 0.8680 | 0.0071 |
| SyncMVD | 2.584 | 29.93 | 0.8751 | 0.0063 |
| Paint3D | 2.810 | 30.29 | 0.8724 | 0.0063 |
| TexPainter | 2.483 | 28.83 | 0.8789 | 0.0062 |
| Hunyuan3D-Paint | 2.318 | 26.44 | 0.8893 | 0.0059 |

CMMD 是用 CLIP 特征算的分布距离（和 [评测指标篇第 6 节](/deep-learning/metrics/#6-kid)的 KID 同属 MMD 距离，对样本数比 FID 更稳健）。各项指标都是 Hunyuan3D-Paint 最好，但差距不大；不同论文的评测设置不同（数据、视角、是否带光照），表间的数字不能直接比较。

### 7.4 RomanTex（简要）

RomanTex [[8]](#ref-8)（ICCV 2025，和 Hunyuan3D 同一团队）在多视角注意力里加了**三维感知的 RoPE**（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）：位置编码（见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）不再按图像上的二维坐标算，而是按每个像素对应的三维坐标算。这样，不同视角里对应同一个表面点的 token，在注意力里有相同的“位置”，模型更容易找到跨视角的对应关系。它还把参考注意力和多视角注意力解耦训练，并提出和几何相关的 CFG（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）。本文没有细读它，这里只简要提及。Hunyuan3D 2.1 的 PBR 贴图模型也用了三维感知的 RoPE（见 PBR 篇）。

### 7.5 小结：四代方法对比

| | 逐视角补画 | SyncMVD | UV 空间生成 | 几何条件多视角扩散 |
|---|---|---|---|---|
| 一致性来源 | 已画区域作为条件 | 每一步在 UV 上融合 | 一张贴图本来就一致 | 训练出的多视角注意力 |
| 需要训练 | 否 | 否 | 是（三维数据） | 是（adapter 或微调） |
| 用到的二维先验 | 完整 | 完整 | 少 | 大部分（基础模型冻结或微调） |
| 速度 | 慢（几分钟） | 约 1–2 分钟 | 快 | 半分钟左右 |
| 没看到的地方 | 继续加视角 | 加视角 | 模型直接补 | 选视角 + LaMa / 顶点传播 / UV 模型 |
| 光照 | 烘焙在里面 | 烘焙在里面 | Paint3D 号称无光照 | 去光照 + 白光训练（Hunyuan） |

## 8. 完整的烘焙管线

把第 3 节和第 7 节合起来，一个第 4 代贴图管线从白模到贴图的完整步骤是：

1. **UV 展开**：如果 mesh 没有 UV，用 xatlas 等工具展开，并加填充边。
2. **参考图预处理**：去背景、居中；去光照（Hunyuan3D-Paint）。
3. **选视角**：固定的 6 个视角（MV-Adapter），或者从 4 个正交视角出发贪心地加到 8–12 个（Hunyuan3D-Paint）。
4. **光栅化几何条件**：每个视角的世界坐标法线图和位置图。
5. **生成多视角**：一次生成全部视角。
6. **超分**：把每个视角从 512 或 768 放大，贴图的分辨率一般是 1K 到 2K，视角图的分辨率决定了贴图细节的上限。
7. **反投影融合**：对每个 texel，找出它在哪些视角可见，按 $$(\mathbf n^\top \mathbf d)^\alpha$$ 加权平均（式 (1)）。
8. **补洞**：顶点传播、LaMa，或者 UV 空间的生成模型。
9. **接缝处理**：图块边缘向外扩展若干 texel，避免采样到空白。
10. **导出**：贴图和 mesh 一起写成 GLB 或 OBJ + PNG。

步骤 5 是唯一需要生成模型的一步，其余都是几何处理和图像处理。这也解释了为什么不同论文的贴图质量差异，有相当一部分来自步骤 3、6、7、8 这些“工程细节”。


## 9. 实验：把多视角图像烘焙到 UV

第 7 节的生成模型没法在 CPU 上跑，但第 8 节管线里的几何部分（步骤 3、7、8）可以完整地实现。这一节用 NumPy 在一个圆环上做这件事：渲染多视角图像，反投影到 UV，比较视角数、加权方式和补洞方法。全部在 CPU 上约 20 秒。

### 9.1 设置

- **mesh 和 UV**：大半径 0.6、小半径 0.25 的圆环，用解析的参数化当作 UV：$$u$$ 绕环一周，$$v$$ 绕管子一周。**接缝放在圆环内侧**（$$v = 0$$ 和 $$v = 1$$ 是内侧的赤道），这正是艺术家通常放接缝的地方：不显眼、被遮挡。贴图 256×256。
- **真值颜色**：沿环分成 8 个颜色扇区，加上细的深色条纹。
- **“生成”的视角**：用正交相机把真值颜色渲染成 160×160 的图像。每个像素取落在里面的所有表面采样点颜色的平均（盒式滤波），所以掠射角下的像素会把好几个 texel 的颜色混在一起，和真实的渲染一样。
- **两种视角**：“一致”的视角是真值颜色的准确渲染；“不一致”的视角模拟一个不完美的生成模型：每个视角乘上一个光照项（光源方向在相机方向附近随机扰动）和一个随机的色调偏移（约 6%）。
- **相机**：4 个（仰角 20° 的一圈）、6 个（仰角 15° 的一圈加正上方、正下方）、8 个和 12 个（仰角 +30° 和 -30° 各一圈）。

烘焙的核心是式 (1)，从 texel 出发：

```python
def bake(views, P, N, alpha):
    acc, wsum = np.zeros(P.shape[:2] + (3,)), np.zeros(P.shape[:2])
    for d, img, mask, zbuf in views:                # d: 指向相机的单位向量
        px, py, z = project(P, d)                   # texel 的表面点投影到这个视角
        ix, iy = px.astype(int), py.astype(int)
        cos = N @ d
        vis = (cos > 0.05) & (z >= zbuf[ix, iy] - 0.03) & mask[ix, iy]   # 朝向相机且没被挡住
        w = np.where(vis, np.clip(cos, 0, 1) ** alpha, 0)                # 式 (1) 的权重
        acc += w[..., None] * img[ix, iy]
        wsum += w
    return acc / np.maximum(wsum, 1e-12)[..., None], wsum > 0           # 贴图，覆盖掩码
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 4–6 行（反投影与余弦）**：把每个 texel 对应的三维表面点 `P` 投影到当前视角的像素坐标 `(px, py)` 与深度 `z`，并计算表面法线 `N` 与视线方向 `d` 的点积 `cos`。
- **第 7 行（三重可见性判定）**：`cos > 0.05` 剔除背面和极度掠射的表面；`z >= zbuf[ix, iy] - 0.03` 检查该点没有被更靠前的表面挡住（留 `0.03` 深度容差，避免离散采样误差导致表面把自己误判为被遮挡）；`mask[ix, iy]` 确保落在物体前景内。
- **第 8–10 行（加权累积）**：可见 texel 按式 (1) 计算权重 `cos ** alpha`，把该视角对应像素颜色加权累加到 `acc`，同时累加权重和 `wsum`。
- **第 11 行（归一化与掩码）**：用 `np.maximum(wsum, 1e-12)` 防止全不可见 texel 除以 0，并返回布尔覆盖掩码 `wsum > 0` 供后续补洞步骤使用。

</details>

完整代码在 `code/3dgen/texture_bake.py`（`check` 做一致性检查，`run` 生成结果，`texture_bake_figs.py` 画图）。

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-texture/views.png" alt="四个不一致的视角渲染：圆环在不同方向的光照和色调下">
<figcaption>图 2：“不一致”的视角。每个视角的光照方向和色调略有不同，模拟多视角生成模型的输出。</figcaption>
</figure>

### 9.2 视角数和覆盖率

| 视角数 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|
| 被至少一个视角看到的 texel | 69.6% | 95.7% | 100% | 100% |

4 个水平视角只能看到 70% 的表面：圆环的内侧和底部看不到。加上正上方和正下方后到 95.7%，剩下的 4.3% 是内侧赤道附近的一圈，从上、下、侧面都只能以很斜的角度看到。8 个视角分布在上下两圈，就能全部覆盖。这说明**视角的分布比个数更重要**，也是 Hunyuan3D-Paint 按“新覆盖的 UV 面积”贪心选视角的原因。真实物体有更深的凹处和自遮挡，覆盖率会更低。

### 9.3 加权方式

8 个视角下，烘焙结果和真值颜色的 RMSE（在被覆盖的 texel 上，颜色范围 0 到 1）：

| 加权方式 | 一致的视角 | 不一致的视角 |
|---|---|---|
| 等权平均（$$\alpha = 0$$） | 0.0845 | 0.1395 |
| $$\alpha = 1$$ | 0.0821 | 0.1300 |
| $$\alpha = 4$$ | 0.0827 | 0.1286 |
| 只取最正对的视角 | 0.0898 | 0.1432 |

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-texture/atlas.png" alt="四张贴图：真值，一致视角等权平均，一致视角四次方加权，不一致视角四次方加权">
<figcaption>图 3：烘焙出的贴图（横轴 u 绕环一周，纵轴 v 绕管一周）。不一致的视角下，各视角的光照被烤进贴图，出现明暗不均的斑块。</figcaption>
</figure>

几个观察：

- **一致的视角下，差别很小。** 误差主要来自图像分辨率（160×160 的图像对应 256×256 的贴图，条纹被模糊），加权方式只影响边缘。等权平均让掠射视角的模糊颜色参与进来，略差；只取最正对的视角丢掉了其他视角的信息，也略差。
- **不一致的视角下，加权很重要。** $$\alpha = 4$$ 比等权平均好 8%，比“只取最正对”好 10%。等权平均把各视角不同的光照混在一起；只取最正对的视角，则在视角切换的地方留下明显的跳变（接缝）。中间的 $$\alpha$$ 让过渡平滑，同时偏向清晰的视角。
- **光照是最大的误差来源。** 即使最好的加权，不一致视角的误差也比一致视角高 55%，而且图 3 右边的贴图上能看到明暗的斑块。加权只能“平均掉”一部分光照差异，去不掉光照本身。这就是为什么第 4 代方法要去光照、只用白光渲染训练，也是 PBR 篇要解决的问题。

### 9.4 补洞：UV 图里补，还是表面上补

用 6 个视角（4.3% 的 texel 没被看到，集中在内侧的接缝两边），比较两种补洞方法，都是迭代平均邻居 400 次：

- **在 UV 图里补**：每个空 texel 取 UV 图上 4 个相邻 texel 的平均，不跨过 UV 图的边界（也就是接缝）；
- **在表面上补**：每个空 texel 取三维空间中最近的 8 个 texel 的平均，自然跨过接缝（类似 Hunyuan3D-Paint 的顶点传播）。

| 方法 | 空洞区域的 RMSE |
|---|---|
| 填灰色（参考） | 0.269 |
| 在 UV 图里补 | 0.180 |
| 在表面上补 | 0.159 |

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-texture/fill.png" alt="以接缝为中心的贴图局部：真值，烘焙结果和空洞，UV 图里填补，表面上填补">
<figcaption>图 4：以接缝为中心的局部（贴图沿 v 方向平移了半圈）。UV 图里填补时，接缝两侧各自从自己这一边延伸颜色，在接缝处留下一条断层；在表面上填补时，两侧是连在一起的。</figcaption>
</figure>

表面上补的误差低 12%，而且图 4 里看得很清楚：UV 图里补的结果在接缝处有一条水平的断层，因为接缝两侧在 UV 图上分别位于上下两个边界，互相“看不到”；表面上补的结果是连续的。真实的 UV 展开有几十个图块，接缝更多、更碎，这个问题只会更严重。所以纯 UV 空间的补洞（包括用 LaMa 这样的图像补全模型）要么配合填充边和接缝处理，要么改成在表面上做。

### 9.5 代码检查

`python texture_bake.py check` 验证了几何部分（不到 5 秒）：所有 texel 的法线是单位向量；所有表面点到环心圆的距离等于小半径；$$v = 0$$ 确实是内侧赤道（法线指向圆环的轴）；单个正上方视角能看到 44.1% 的 texel，在合理范围内（略少于一半，因为管子的侧面在掠射角下被 $$\cos > 0.05$$ 排除）。

### 9.6 局限

- 只有一个简单的、凸性较好的形状，自遮挡很少；真实资产的覆盖问题严重得多。
- “不一致”的视角是人为加的光照和色调，不是真实的生成模型的输出；真实的不一致还包括内容上的不一致（不同视角画了不同的东西）。
- 补洞只用了邻居平均，没有用生成模型；对于大面积的空洞，平均只能抹出颜色，补不出纹理。
- 没有实现接缝的填充边和 mipmap。

## 10. 总结

| 环节 | 做法 | 解决什么 | 留下什么问题 |
|---|---|---|---|
| 表示 | UV 展开成图块，颜色存在贴图里 | 用二维图像存表面颜色 | 接缝；图块排布对网络近乎随机 |
| 反投影 | 从 texel 出发投影、z-buffer 判可见 | 每个 texel 都能取到颜色 | 只能取到被看到的 texel |
| 融合 | $$(\mathbf n^\top\mathbf d)^\alpha$$ 加权 | 偏向清晰的正对视角，平滑过渡 | 去不掉光照差异 |
| 补洞 | UV 补全、顶点传播、UV 生成模型 | 没看到的地方有颜色 | UV 补全跨不过接缝 |
| 第 1 代 | 逐视角补画（TEXTure、Text2Tex） | 能用二维模型给 mesh 上色 | 误差累积、接缝、慢 |
| 第 2 代 | 每一步在 UV 上同步（SyncMVD） | 不训练也能一致 | 光照、底部视角的内容错误 |
| 第 3 代 | UV 空间生成（Paint3D、TEXGen） | 直接得到完整贴图 | 三维数据少，UV 割裂 |
| 第 4 代 | 几何条件的多视角扩散 + 烘焙（MV-Adapter、Hunyuan3D-Paint） | 一致、快、质量高 | 依赖视角选择和补洞；光照要另外处理 |

几条主线：

- **一致性从“推理时的技巧”变成了“训练出的能力”。** TEXTure 靠已画区域约束，SyncMVD 靠每一步的融合，第 4 代直接训练多视角注意力。
- **不依赖视角的几何条件是对齐的关键。** 世界坐标的法线图和位置图让模型知道不同视角的像素是否对应同一点。
- **生成之外的工程决定了很大一部分质量。** 选视角、超分、加权、补洞、接缝处理，每一步都会留下痕迹。第 9 节的实验里，视角分布决定覆盖率，加权方式影响 10% 的误差，补洞方法决定接缝处是否有断层。
- **光照是 RGB 贴图绕不过去的问题。** 去光照模型和白光训练只是近似；要让资产在任何光照下都正确，需要把颜色和材质分开，这是下一篇的内容。

## 11. 自检

1. 什么是 UV 展开、图块、接缝和 texel？为什么一个封闭曲面展开后一定有接缝？
2. 光栅化能输出哪些属性图？哪些依赖视角、哪些不依赖？
3. 写出多视角融合的加权公式。为什么按 $$\mathbf n^\top \mathbf d$$ 加权？$$\alpha$$ 取 0 和取很大各有什么问题？
4. 补洞有哪三类方法？为什么只在 UV 图里补会在接缝处出问题？
5. TEXTure 的 trimap 分哪三类区域？逐视角补画有哪些问题？
6. SyncMVD 在每一步去噪时做了什么？为什么最后几步要切回屏幕空间？
7. SyncMVD 为什么会在车底画出进气格栅？
8. Paint3D 和 TEXGen 怎样处理“UV 图上的邻居不等于表面上的邻居”？
9. 第 4 代贴图模型在 SD 上加了哪四样东西？各自的作用是什么？
10. MV-Adapter 的“解耦注意力”是什么？为什么并联比串联好？为什么它要冻结基础模型？
11. Hunyuan3D-Paint 的去光照模型是怎样训练的？参考分支为什么用冻结的原始权重？
12. Hunyuan3D-Paint 训练时为什么从 44 个视角里随机选 6 个？推理时怎样选视角？
13. 第 9 节的实验里，4、6、8 个视角的覆盖率分别是多少？说明了什么？
14. 第 9 节的实验里，不一致视角下哪种加权最好？为什么即使最好的加权，误差也比一致视角高很多？

<details markdown="1">
<summary>参考答案</summary>

1. UV 展开把三维表面剪开、摊平到平面上，给每个顶点一个 $$(u, v)$$；摊平后的每一块是一个图块，图块之间在三维中相连的分界线是接缝；贴图上的一个像素是 texel。封闭曲面（比如球）的高斯曲率不为零或拓扑不是圆盘，不剪开就无法无扭曲地摊平，必须剪开，就有接缝。
2. 深度图、法线图、位置图（CCM）、UV 图等。深度图和相机坐标系的法线图依赖视角；世界坐标的法线图和位置图不依赖视角，同一个表面点在各视角里的值相同。
3. $$T(t) = \sum_k w_k I_k(\pi_k(p_t)) / \sum_k w_k$$，$$w_k = \mathrm{vis}_k (\mathbf n_t^\top \mathbf d_k)^\alpha$$。正对相机时一个像素覆盖的表面面积最小、最清晰，倾斜时一个像素覆盖的面积和余弦成反比，颜色被平均得模糊。$$\alpha = 0$$ 让模糊的掠射视角平等参与，视角不一致时出现重影；$$\alpha$$ 很大时几乎只用一个视角，视角切换处出现接缝。
4. 在 UV 图上补（图像补全、扩散填充）、在表面上补（顶点传播、三维邻居）、用 UV 空间的生成模型补。UV 图上接缝两侧的 texel 可能相距很远、分在不同图块，只看 UV 图上的邻居，接缝两侧会各自延伸颜色，在接缝处断开。
5. keep（已经从更好的角度画过，保持）、refine（画过但角度不好，允许修改）、generate（没画过，从头生成）。问题：误差累积、视角之间的接缝、串行处理慢、光照烘焙在颜色里。
6. 每个视角预测干净的 latent，投影到 UV 空间，按余弦权重融合成一张 latent 贴图，再采样回各视角。latent 贴图直接解码质量不好（UV 空间拼接破坏了 VAE latent 的统计），所以最后几步回到各视角的屏幕空间去噪，再解码、烘焙。
7. 每个视角的提示词加了方向词，SD 对“物体底部”几乎没有先验，会按“车”的常见外观去画；同步融合只能让视角之间一致，不能保证内容合理。
8. Paint3D 在 UV 空间的模型以位置图为条件，让网络知道每个 texel 在三维中的位置；TEXGen 交替使用 UV 上的二维卷积和三维点云上的注意力，后者处理跨图块的关系。
9. 多视角注意力（视角之间一致）、参考图注意力（颜色和参考图一致）、几何条件（不依赖视角的法线图和位置图，生成的图对齐几何）、相机信息（视角 embedding 或 raymap，告诉模型从哪里看）。
10. 把每个自注意力复制出一个多视角注意力和一个图像交叉注意力，权重从原自注意力复制、输出投影零初始化，三者并联、输出相加。并联让新层直接继承原自注意力的输入分布，复制来的权重一开始就有用（PSNR 22.13 对 20.69）。冻结基础模型只训练 adapter，参数少（127M / 490M）、显存小，可以随基础模型升级，也保留了基础模型的二维先验。
11. 同一个资产分别在随机 HDRI 和均匀白光下渲染，得到成对数据，训练图像到图像的模型。冻结的原始 SD2.1 权重对参考图的编码更稳定，不会在训练中被生成任务带偏。
12. 让模型见过各种视角组合，推理时可以生成任意多、任意组合的视角。推理从 4 个正交视角开始，每次贪心地加入能新覆盖最多 UV 面积的视角，最多 12 个。
13. 69.6%、95.7%、100%。视角的分布比个数更重要：水平的 4 个视角看不到内侧和底部，加上上下两个视角后才接近完全覆盖。
14. $$\alpha = 4$$（RMSE 0.1286），等权平均 0.1395，只取最正对 0.1432。不一致的主要来源是各视角烘焙进去的不同光照，加权只能在视角之间平滑过渡、偏向清晰的视角，不能去掉光照本身。

</details>

## 12. 要点回顾

- 贴图通过 UV 坐标贴到 mesh 上；UV 展开把表面剪成图块，图块之间是接缝；接缝两侧在三维中相邻、在 UV 图上可能很远。
- 从图像到贴图：光栅化得到属性图和可见性；从 texel 出发投影、取色；多视角按 $$(\mathbf n^\top \mathbf d)^\alpha$$ 加权融合；没看到的 texel 要补；图块边缘要加填充边。
- 几何条件：深度图和相机坐标法线图依赖视角；世界坐标法线图和位置图（CCM）不依赖视角，对跨视角对齐很重要。
- 第 1 代（TEXTure、Text2Tex）逐视角补画，误差累积、接缝多、慢；第 2 代 SyncMVD 每一步在 UV 上同步，不训练也能一致；第 3 代 Paint3D、TEXGen 在 UV 空间生成，受限于三维数据和 UV 的割裂；第 4 代训练几何条件的多视角模型再烘焙，是现在的主流。
- 第 4 代的四个部件：多视角注意力、参考图注意力、几何条件、相机信息。
- MV-Adapter：冻结 SD2.1 / SDXL，并联的多视角注意力和图像交叉注意力（零初始化），位置图和法线图经卷积引导器注入，6 个视角，LaMa 补洞；SDXL 图像条件版 FID 27.28，33 秒。
- Hunyuan3D-Paint：去光照模型（HDRI 和白光的成对渲染训练）；冻结的参考分支加多任务注意力；法线图和 CCM 与噪声拼接；44 选 6 的视角 dropout；贪心选 8–12 个视角、超分、烘焙、顶点传播补洞。
- 实验：视角分布决定覆盖率（4 / 6 / 8 个视角：70% / 96% / 100%）；视角不一致时，中等的 $$\alpha$$ 比等权平均和只取最正对都好；在表面上补洞比在 UV 图里补误差低 12%，且没有接缝断层。
- **易错点**：贴图分辨率和视角图分辨率不同，视角图要足够清晰（超分）；可见性要同时检查朝向和深度；只取最正对的视角会在切换处产生接缝；UV 空间的补洞不能跨接缝；忘记加填充边，mipmap 时接缝会出现黑边；扩散模型画的颜色带着光照，直接烘焙会把光照烤进贴图。

