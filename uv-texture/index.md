---
date: 2026-12-02 12:15:00 -0800
tags: [3D, 3D Generation]
keywords: >-
  UV mapping, UV unwrapping, texture coordinates, seam, chart, UV island, texture atlas, atlas packing, bin packing, shelf packing, xatlas, texel density, Jacobian, singular values, conformal, area distortion, isometric, Gaussian curvature, Theorema Egregium, planar projection, cylindrical projection, triplanar, LSCM, least squares conformal maps, Cauchy-Riemann, ABF, ABF++, ARAP, SLIM, OptCuts, PartUV, ArtUV, SeamGPT, texture baking, vertex colors, point cloud colors, high-to-low baking, normal map, tangent space, MikkTSpace, cage, ray casting, ambient occlusion, padding, dilation, gutter, mipmap, texture bleeding, block compression, UDIM, texture transfer, re-UV, repacking, texture editing, projection painting, decal, seam-aware filtering, glTF.
summary: >-
  一张贴图怎样“贴”到三维表面上，又怎样被生成、搬家和修改。本文从零讲 mesh 的 UV：为什么三维表面必须切开才能展平（高斯曲率）、怎样用 Jacobian 的奇异值衡量失真、投影和 LSCM 两种展开方法、怎样选接缝；图集打包、texel 密度、padding 和 mipmap；烘焙（把三维颜色场、顶点色、点云颜色、高模细节写进贴图，法线贴图和切线空间）；贴图编辑（重新排序图块、换一套 UV 后迁移贴图、在三维里画、修接缝）；以及 PartUV、ArtUV 这类针对生成 mesh 的新方法。附一个 CPU 实验：用 xatlas 和自己写的 LSCM、光栅化、打包、烘焙代码，把每一步的效果量化出来。
layout: note
title: "UV 和贴图：展开、打包、烘焙和编辑"
description: "Mesh UV and texture processing from scratch: why surfaces must be cut (Gaussian curvature), measuring distortion with the Jacobian's singular values, projection and LSCM unwrapping, seam selection, atlas packing, texel density, padding and mipmaps, baking (3D colour fields, vertex colours, coloured point clouds, high-to-low normal maps, tangent space), texture editing (repacking islands, transferring textures between UV layouts, painting in 3D, seams), and learned unwrapping for generated meshes (PartUV, ArtUV). CPU experiments with xatlas and hand-written LSCM, rasterization, packing and baking."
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

# UV 和贴图：展开、打包、烘焙和编辑

一个三维资产的外观几乎都存在二维图片里：颜色、金属度（见[PBR 篇第 3.6 节](/deep-learning/3dgen-pbr/#36-金属度-粗糙度工作流)）、粗糙度、法线，各是一张贴图。连接三维表面和二维图片的，是 mesh 上每个顶点的一对坐标 $$(u, v)$$，叫 UV。

UV 看起来只是两个数，背后却有一整套问题：三维表面怎样摊平到平面上（展开）？摊平时必然产生的拉伸怎样衡量、怎样减小？表面要在哪里剪开（接缝）？剪开后的一块块碎片（图块）怎样摆进一张正方形图片里（打包）？已经有了一张贴图，换一套 UV、把图块重新排一遍，贴图怎样跟着搬过去？手里只有每个点的颜色，或者一个高精度模型，怎样把它们写进贴图（烘焙）？

这些问题在三维生成里处处都会遇到：多视角贴图要把图像烘焙到 UV 上（见[多视角贴图篇](/deep-learning/3dgen-texture-mv/)），原生三维材质要从体素导出成贴图（见 [PBR 篇](/deep-learning/3dgen-pbr/)），生成的 mesh 要先自动展开 UV 才能贴图。但它们本身是图形学的基础，和生成模型无关。本文把它们单独讲清楚，不依赖三维生成系列的任何一篇，只需要知道 mesh 是什么。

## 参考资料

本文的展开部分以 LSCM 原论文 [[1]](#ref-1) 和参数化综述 [[9]](#ref-9) 为主，打包和图集生成参考 xatlas 的实现 [[3]](#ref-3)，法线贴图的切线空间参考 MikkTSpace [[7]](#ref-7) 和 glTF 规范 [[10]](#ref-10)。针对生成 mesh 的 PartUV [[5]](#ref-5) 和 ArtUV [[6]](#ref-6) 读了方法和实验部分，其中 PartUV 的部分表格数字来自摘要式阅读，正文里会注明。其余方法（ABF++、OptCuts 等）只讲思路。

- <a id="ref-1"></a>**[1] LSCM**：Bruno Lévy, Sylvain Petitjean, Nicolas Ray, Jérome Maillot. *Least Squares Conformal Maps for Automatic Texture Atlas Generation*. SIGGRAPH 2002。把共形展开写成一个线性最小二乘问题；同时给出了自动切图块和打包的流程。
- <a id="ref-2"></a>**[2] ABF++**：Alla Sheffer, Bruno Lévy, Maxim Mogilnitsky, Alexander Bogomyakov. *ABF++: Fast and Robust Angle Based Flattening*. ACM TOG 2005。直接优化平面上的三角形内角，失真比 LSCM 小。
- <a id="ref-3"></a>**[3] xatlas**：Jonathan Young. *xatlas: Mesh parameterization / UV unwrapping library*. [GitHub](https://github.com/jpcy/xatlas)。开源的自动展开和打包库，很多三维生成项目用它给生成的 mesh 展开 UV。
- <a id="ref-4"></a>**[4] OptCuts**：Minchen Li, Danny M. Kaufman, Vladimir G. Kim, Justin Solomon, Alla Sheffer. *OptCuts: Joint Optimization of Surface Cuts and Parameterization*. SIGGRAPH Asia 2018。接缝和展开一起优化。
- <a id="ref-5"></a>**[5] PartUV**：Zhaoning Wang, Xinyue Wei, Ruoxi Shi et al. *PartUV: Part-Based UV Unwrapping of 3D Meshes*. SIGGRAPH Asia 2025. [arXiv:2511.16659](https://arxiv.org/abs/2511.16659)。用学到的部件特征决定怎样分图块，针对 AI 生成的 mesh。
- <a id="ref-6"></a>**[6] ArtUV**：Yuguang Chen, Xinhai Liu, Yang Li et al. *ArtUV: Artist-style UV Unwrapping*. 2025. [arXiv:2509.20710](https://arxiv.org/abs/2509.20710)。自回归模型预测接缝，再用一个网络把每个图块的 UV 调成美术风格。
- <a id="ref-7"></a>**[7] MikkTSpace**：Morten S. Mikkelsen. *Simulation of Wrinkled Surfaces Revisited*. 硕士论文，哥本哈根大学，2008。切线空间的标准算法，烘焙器和渲染器用它保证法线贴图一致。
- <a id="ref-8"></a>**[8] Texture stretch**：Pedro V. Sander, John Snyder, Steven J. Gortler, Hugues Hoppe. *Texture Mapping Progressive Meshes*. SIGGRAPH 2001。用 Jacobian 的奇异值定义贴图拉伸。
- <a id="ref-9"></a>**[9] 参数化综述**：Michael S. Floater, Kai Hormann. *Surface Parameterization: a Tutorial and Survey*. In Advances in Multiresolution for Geometric Modelling, Springer, 2005。
- <a id="ref-10"></a>**[10] glTF 2.0**：The Khronos Group. *glTF 2.0 Specification*. [规范](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)。UV、切线、贴图采样的存储约定。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 外观为什么存在贴图里；一张贴图从哪里来；本文的顺序 |
| [2](#2-符号约定) | 符号约定 | mesh、UV、texel、Jacobian 的记号 |
| [3](#3-uv-是什么) | UV 是什么 | 每个角一个 UV、接缝和顶点拆分；Jacobian 和失真；为什么必须切开；texel 密度 |
| [4](#4-展开把曲面摊平) | 展开 | 投影；LSCM；ABF 等其他方法；接缝和图块的选择；生成的 mesh 为什么难、PartUV 和 ArtUV |
| [5](#5-打包把图块摆进一张图) | 打包 | 二维装箱；padding 和 mipmap；texel 密度和优先级；重新排序图块；UDIM |
| [6](#6-烘焙把信息写进贴图) | 烘焙 | 通用流程；各种来源（三维场、顶点色、点云、体素、图像）；高模到低模、法线贴图和切线空间；抗锯齿和扩边 |
| [7](#7-编辑贴图) | 编辑贴图 | 在 UV 上画的问题；在三维里画；换 UV 后迁移贴图；修接缝；改分辨率 |
| [8](#8-实验在一个小模型上走一遍) | 实验 | 展开失真、带噪声的 mesh 碎成多少块、重排打包和迁移、各种来源的烘焙、padding 和 mipmap、法线烘焙 |
| [9](#9-和三维生成的关系) | 和三维生成的关系 | 这些步骤在生成管线里出现在哪里 |
| [10–12](#10-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **mesh**：顶点数组 $$V$$（每行一个三维坐标）和三角形数组 $$F$$（每行三个顶点编号）。法线、重心坐标这些概念会在用到时解释。
- **坐标变换和相机**：只在第 6 节的切线空间里用到一点，见[三维基础篇](/deep-learning/3d-basics/)。
- **线性代数**：2×2 矩阵的奇异值分解（SVD），见[数学基础](/deep-learning/math-foundation/)。只需要知道“任何线性变换都可以写成旋转、沿两个正交方向缩放、再旋转”，两个缩放倍数就是奇异值。

## 1. 背景

### 1.1 外观为什么存在贴图里

一个表面点的颜色，可以存在三种地方：

| 存法 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| 顶点色 | 每个顶点存一个颜色，三角形内部按重心坐标插值 | 简单，不需要 UV | 颜色的精细程度受限于顶点数；想要细节就要加顶点 |
| 三维纹理 | 在三维空间里存一个颜色场（体素网格、神经场、带颜色的点云） | 不需要 UV，没有接缝 | 存储按体积增长；渲染器和引擎不直接支持 |
| **贴图** | 每个顶点存一对 UV，颜色存在一张二维图片里，三角形内部按 UV 在图片上取色 | 颜色细节和几何细节分开：几千个面的模型可以有 4K 的贴图；GPU 原生支持，带硬件插值和 mipmap | 需要 UV，有接缝和失真 |

实时渲染和几乎所有资产格式（glTF、FBX、USD）都用第三种。原因很直接：几何和外观的精细程度差了好几个数量级。一个游戏角色可能只有两万个三角形，但脸上的毛孔、衣服的纹路需要几百万个像素来表示。

### 1.2 一张贴图从哪里来

| 来源 | 例子 | 本文 |
|---|---|---|
| 手绘 | 美术在 Substance Painter 之类的软件里直接在三维模型上画 | 第 7.2 节 |
| 从另一个表示烘焙 | 高精度雕刻模型的细节烘焙成法线贴图；扫描得到的带颜色点云烘焙成颜色贴图；神经场或体素里的颜色导出成贴图 | 第 6 节 |
| 从照片投影 | 摄影测量（多张照片重建）的贴图；生成模型画的多视角图像 | 第 6.2 节，[多视角贴图篇](/deep-learning/3dgen-texture-mv/) |
| 从另一套 UV 迁移 | 模型重新展开、图块重新排序后，旧贴图搬到新 UV 上 | 第 5.5、7.3 节 |

不管从哪里来，前提都是先有一套 UV。

### 1.3 本文的顺序

先讲 UV 本身（第 3 节）：它在数据结构里长什么样、怎样衡量好坏、为什么不可能完美。然后按资产制作的流程走：展开（第 4 节）→ 打包（第 5 节）→ 烘焙（第 6 节）→ 编辑（第 7 节）。第 8 节的实验把每一步的效果在一个小模型上定量地测出来。

<figure class="g3-fig">
<svg viewBox="0 0 820 260" role="img" aria-label="3D Mesh 切缝、2D 展开、图集排布与高模到低模贴图烘焙全流程">
  <defs>
    <marker id="uv-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L10 5L0 10z" fill="#667085"/>
    </marker>
  </defs>
  <!-- Stage 1: Seam Cutting -->
  <rect x="12" y="18" width="176" height="114" rx="8" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.4"/>
  <text x="100" y="42" text-anchor="middle" class="lab" stroke="none">1. 3D Mesh 切缝</text>
  <text x="100" y="60" text-anchor="middle" class="acc" stroke="none">Seam Cutting</text>
  <text x="100" y="82" text-anchor="middle" class="sm" stroke="none">沿折边 / 部件边界剪开</text>
  <text x="100" y="100" text-anchor="middle" class="sm" stroke="none">将闭合曲面切成圆盘图块</text>
  <text x="100" y="118" text-anchor="middle" class="sm" stroke="none">xatlas / PartUV / ArtUV</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="188" y1="75" x2="213" y2="75" stroke="#667085" stroke-width="1.5" marker-end="url(#uv-arr)"/>

  <!-- Stage 2: Parameterization -->
  <rect x="216" y="18" width="176" height="114" rx="8" fill="#f8ece0" stroke="#b5651d" stroke-width="1.4"/>
  <text x="304" y="42" text-anchor="middle" class="lab" stroke="none">2. 2D 展开（参数化）</text>
  <text x="304" y="60" text-anchor="middle" style="font-size:11px;fill:#b5651d;font-weight:600" stroke="none">Parameterization</text>
  <text x="304" y="82" text-anchor="middle" class="sm" stroke="none">将各图块摊平到 (u, v)</text>
  <text x="304" y="100" text-anchor="middle" class="sm" stroke="none">最小化角度 / 面积失真</text>
  <text x="304" y="118" text-anchor="middle" class="sm" stroke="none">LSCM / ABF++ / ARAP</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="392" y1="75" x2="417" y2="75" stroke="#667085" stroke-width="1.5" marker-end="url(#uv-arr)"/>

  <!-- Stage 3: Atlas Packing + Gutter -->
  <rect x="420" y="18" width="180" height="114" rx="8" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.4"/>
  <text x="510" y="42" text-anchor="middle" class="lab" stroke="none">3. 图集排布与留白</text>
  <text x="510" y="60" text-anchor="middle" style="font-size:11px;fill:#3f7a4f;font-weight:600" stroke="none">Atlas Packing + Gutter</text>
  <text x="510" y="82" text-anchor="middle" class="sm" stroke="none">统一 texel 密度、二维装箱</text>
  <text x="510" y="100" text-anchor="middle" class="sm" stroke="none">图块间预留 gutter 空隙</text>
  <text x="510" y="118" text-anchor="middle" class="sm" stroke="none">防止插值 / mipmap 渗色</text>

  <!-- Arrow 3 -> 4 -->
  <line x1="600" y1="75" x2="625" y2="75" stroke="#667085" stroke-width="1.5" marker-end="url(#uv-arr)"/>

  <!-- Stage 4: Baking -->
  <rect x="628" y="18" width="180" height="114" rx="8" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.4"/>
  <text x="718" y="42" text-anchor="middle" class="lab" stroke="none">4. 高模→低模贴图烘焙</text>
  <text x="718" y="60" text-anchor="middle" style="font-size:11px;fill:#6a4c93;font-weight:600" stroke="none">Texture Baking + Dilation</text>
  <text x="718" y="82" text-anchor="middle" class="sm" stroke="none">UV 光栅化 → 笼子射线投射</text>
  <text x="718" y="100" text-anchor="middle" class="sm" stroke="none">写入 Normal / AO / Albedo</text>
  <text x="718" y="118" text-anchor="middle" class="sm" stroke="none">边缘扩边填满 gutter</text>

  <!-- Connectors to bottom summary boxes -->
  <line x1="100" y1="132" x2="100" y2="164" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="4 3"/>
  <line x1="304" y1="132" x2="304" y2="164" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="4 3"/>
  <line x1="510" y1="132" x2="510" y2="164" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="4 3"/>
  <line x1="718" y1="132" x2="718" y2="164" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="4 3"/>

  <!-- Bottom Left Note -->
  <rect x="12" y="166" width="380" height="76" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="202" y="188" text-anchor="middle" class="lab" stroke="none">核心几何权衡（第 3–4 节）</text>
  <text x="202" y="208" text-anchor="middle" class="sm" stroke="none">切得越细：失真 σ1/σ2 与面积比越接近 1，但接缝越长、顶点数越多</text>
  <text x="202" y="226" text-anchor="middle" class="sm" stroke="none">生成 mesh 表面含噪声 → 纯几何区域生长易切碎，需部件 / 语义先验</text>

  <!-- Bottom Right Note -->
  <rect x="420" y="166" width="388" height="76" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="614" y="188" text-anchor="middle" class="lab" stroke="none">渲染输出与工程细节（第 5–7 节）</text>
  <text x="614" y="208" text-anchor="middle" class="sm" stroke="none">输出切线空间 Normal（MikkTSpace）/ AO / Albedo 等资产贴图</text>
  <text x="614" y="226" text-anchor="middle" class="sm" stroke="none">扩边宽度 ≥ 2^L texel 保护前 L 级 mipmap；跨接缝编辑宜在 3D 进行</text>
</svg>
<figcaption>UV 与贴图全流程：从 3D Mesh 切缝、2D 参数化展开、带 gutter 的图集装箱，到高模向低模烘焙 Normal / AO / Albedo 贴图并扩边。</figcaption>
</figure>

这一章不做推导，下面从 UV 的定义开始。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$V$$，$$F$$ | 顶点坐标、三角形的顶点编号 | `V`，`F` | `(N, 3)`，`(T, 3)` |
| $$\mathbf u_i = (u_i, v_i)$$ | UV 坐标（每个 UV 顶点一对） | `UV` | `(N', 2)` |
| $$W \times H$$ | 贴图的分辨率（texel 个数） | `W`，`H` | |
| texel | 贴图上的一个像素，中心在 $$(i + 0.5, j + 0.5)$$ | | |
| $$(\lambda_0, \lambda_1, \lambda_2)$$ | 重心坐标，三个数非负、和为 1 | `bary` | `(H, W, 3)` |
| $$J$$ | 一个三角形上“三维 → UV”的 Jacobian（2×2） | `J` | `(T, 2, 2)` |
| $$\sigma_1 \ge \sigma_2$$ | $$J$$ 的两个奇异值 | `s` | `(T, 2)` |
| 图块（chart，也叫 UV island） | UV 里连在一起的一块三角形 | `chart` | `(T,)` |

UV 有两种单位：归一化的 $$[0, 1]$$，和乘上分辨率之后的 texel 单位。代码里带 `pix` 的变量是 texel 单位。

## 3. UV 是什么

### 3.1 每个角一个 UV：接缝和顶点拆分

最直接的想法是每个顶点存一对 UV。但只要表面被剪开，就不够了：剪口两侧在三维里是同一个顶点，在 UV 里却在两个不同的位置（剪开的两条边被摊到了平面上的不同地方）。

所以 UV 实际上是**每个三角形的每个角**一对（也叫 wedge UV 或 corner UV）。存储上有两种做法：

- **OBJ 格式**：位置和 UV 分开编号。每个三角形的角写成 `位置编号/UV编号`，同一个位置可以配不同的 UV。
- **glTF 和 GPU**：一个顶点就是“位置 + 法线 + UV + ……”的一整组，任何一项不同就是不同的顶点。所以接缝上的顶点要**拆分**成两个（或更多）：位置相同，UV 不同。第 8 节的模型有 2562 个顶点，用 xatlas 展开（切成 6 块）后变成 2813 个顶点，多出来的就是接缝上被拆开的。

**接缝**（seam）就是这些被剪开的边。接缝在三维里是连续的，在贴图里却断开、分到了两个图块的边上。这带来几个后果：

1. 接缝两侧的颜色是分别存的，只要两边稍有不一致，渲染时就会看到一条线。
2. 贴图上的任何“邻域”操作（模糊、补洞、mipmap、压缩）都不知道两条边在三维里是相邻的，会在接缝处出错（第 5.3、7.4 节）。
3. 接缝越长，以上问题越多；顶点也会因为拆分而增多。

所以展开时有一个基本的权衡：**切得越多，每块越容易摊平（失真小），但接缝越长。**

### 3.2 Jacobian：怎样衡量失真

每个三角形把三维里的一小块面积映射到 UV 里的一块面积。因为三角形是平的，这个映射在三角形内部是线性的（仿射的），可以用一个 2×2 矩阵描述：把三角形放进它自己所在平面的二维坐标系 $$(x, y)$$ 里，

<span id="eq-1"></span>

$$
J = \begin{bmatrix} \partial u / \partial x & \partial u / \partial y \\ \partial v / \partial x & \partial v / \partial y \end{bmatrix} = \big[\, \mathbf u_1 - \mathbf u_0,\ \mathbf u_2 - \mathbf u_0 \,\big]\, \big[\, \mathbf x_1 - \mathbf x_0,\ \mathbf x_2 - \mathbf x_0 \,\big]^{-1} \tag{1}
$$

其中 $$\mathbf x_k$$ 是三个顶点在三角形平面里的二维坐标，$$\mathbf u_k$$ 是它们的 UV。对 $$J$$ 做奇异值分解，得到两个奇异值 $$\sigma_1 \ge \sigma_2$$：三角形里沿某个方向的长度被放大 $$\sigma_1$$ 倍，沿与之垂直的方向被放大 $$\sigma_2$$ 倍。由它们定义三种“好”的展开 [[8]](#ref-8) [[9]](#ref-9)：

| 性质 | 条件 | 含义 | 本文用的度量 |
|---|---|---|---|
| 共形（保角） | $$\sigma_1 = \sigma_2$$ | 小圆还是小圆，角度不变，只有整体缩放 | 角度失真 $$\sigma_1 / \sigma_2$$，越接近 1 越好 |
| 保面积 | $$\sigma_1 \sigma_2 = 1$$ | 各处的 texel 密度相同 | 面积比 $$\sigma_1 \sigma_2$$ 的分布，越集中在 1 越好 |
| 等距 | $$\sigma_1 = \sigma_2 = 1$$ | 长度不变，既保角又保面积 | 两者都要好 |

（面积比要先归一化：把整个模型的 UV 总面积缩放到和三维总面积一样，否则整体的缩放也会被算成“失真”。）

还有一种失真必须完全避免：**翻转**。如果 $$\det J < 0$$，这个三角形在 UV 里被翻了个面，和相邻三角形重叠，贴图会错乱。

直观地看：在 UV 上铺一张棋盘格，贴回模型上。角度失真表现为方格变成菱形或长方形，面积失真表现为有的地方格子大、有的地方格子小（图 1）。

### 3.3 为什么必须切开

能不能找到一个完全不失真的展开？一般不能。高斯在 1827 年证明了“绝妙定理”：曲面的**高斯曲率**只取决于曲面上的距离，所以等距映射必须保持高斯曲率。平面的高斯曲率处处为 0，所以**只有高斯曲率处处为 0 的曲面（圆柱、圆锥这类可展曲面）才能等距地摊平**。球面、人脸、苹果都不行，这就是世界地图总有某种变形的原因。

退一步：

- **保角**总是能做到（对圆盘拓扑的曲面，黎曼映射定理保证存在共形映射），代价是面积失真可能很大：曲率越集中，面积失真越大。
- **保面积**也能做到，代价是角度失真。
- 两者都要，就只能**切开**：切成足够多的小块，每块都接近平的，再分别摊平。

此外还有拓扑上的限制：一个封闭的曲面（比如球）无论怎样都不能不剪开就摊到平面上，至少要切成圆盘的形状（拓扑上等价于圆盘）。一个有“把手”的物体（比如马克杯的柄，拓扑上是亏格 1）还要额外切断把手。

所以展开永远是在三件事之间权衡：**失真、接缝长度、图块数量。**第 8.2 节的实验会定量地看这个权衡。

### 3.4 texel 密度

texel 密度是“单位面积的表面分到多少个 texel”，常用“每米多少像素”表示。它由两件事决定：UV 里的面积比（第 3.2 节的 $$\sigma_1 \sigma_2$$）和整个图集的分辨率。

- **一个模型内部**，texel 密度应该均匀，否则有的地方清晰、有的地方模糊。例外是有意的：脸、手、正面的 logo 这些重要的地方给更多 texel，鞋底、物体内部给更少。
- **一个场景里的多个模型**之间，texel 密度也应该接近，否则一个模糊的杯子放在清晰的桌子上很突兀。

面积失真直接变成 texel 密度的不均匀：面积比为 0.4 的地方，texel 只有平均的 40%，分辨率降到约 63%（$$\sqrt{0.4}$$）。

## 4. 展开：把曲面摊平

### 4.1 投影

最简单的展开是投影：

- **平面投影**：直接取 $$(x, y)$$ 作为 UV。只对接近平的、正对投影方向的表面有效；越斜，压缩越严重；正对和背对投影方向的两面会重叠。
- **柱面、球面投影**：$$u$$ 取绕某个轴的角度，$$v$$ 取高度或纬度。适合瓶子、手臂这类近似柱形的部件；在两极和接缝处失真很大。
- **立方体投影（box projection）**：按法线朝向把每个三角形分到 6 个方向之一，各自平面投影。相当于粗暴地切成 6 块。
- **triplanar 映射**：不需要 UV，渲染时按法线把三个方向的平面投影混合起来，常用于地形和岩石。它不是展开，但说明了一个思路：如果颜色只依赖三维位置，可以完全绕开 UV。

投影的问题是失真集中在倾斜的地方。第 8.1 节实验里，一块接近半球的表面直接取 $$(x, y)$$，边缘处的面积被压到不到 40%，角度失真超过 3 倍（图 1 上排）。

### 4.2 LSCM：最小二乘共形映射

LSCM [[1]](#ref-1) 是最经典的自动展开方法，Blender 的“Unwrap”默认就是它的一个变种。它的思路是：既然完全不失真做不到，那就**尽量保角**，并且把问题写成一个线性方程组，一步求解。

一个映射保角，等价于它的 Jacobian（见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)）是“旋转乘缩放”，即

<span id="eq-2"></span>

$$
\frac{\partial u}{\partial x} = \frac{\partial v}{\partial y}, \qquad \frac{\partial u}{\partial y} = -\frac{\partial v}{\partial x} \tag{2}
$$

这正是复变函数里的 Cauchy-Riemann 方程。把 $$(u, v)$$ 看成一个复数 $$U = u + iv$$，共形就是 $$U$$ 对 $$x + iy$$ 可导。离散到三角形上，每个三角形的 $$J$$ 是常数，违反式 (2) 的程度用一个平方误差衡量，按三角形面积 $$A_T$$ 加权求和：

<span id="eq-3"></span>

$$
E_{\text{LSCM}} = \sum_T A_T \left[ \left( \frac{\partial u}{\partial x} - \frac{\partial v}{\partial y} \right)^2 + \left( \frac{\partial u}{\partial y} + \frac{\partial v}{\partial x} \right)^2 \right] \tag{3}
$$

每个三角形里的偏导数是三个顶点 UV 的线性组合（式 (1)），所以 $$E$$ 是所有 UV 的**二次函数**，最小化它就是解一个稀疏的线性最小二乘问题。

有一个细节：$$E = 0$$ 有平凡解（所有 UV 都相同），而且任何解平移、旋转、缩放之后还是解。所以要**固定两个顶点**的 UV（比如相距最远的两个顶点，一个放在 $$(0, 0)$$，一个放在 $$(1, 0)$$），剩下的就有唯一解了。

实现只有二十几行（`code/3dgen/uv_atlas.py`）。用复数形式写更紧凑：三角形里顶点 $$j$$ 的系数是 $$W_j = (x_l - x_k) + i(y_l - y_k)$$（$$k, l$$ 是另两个顶点），共形误差是 $$\sum_j W_j U_j / \sqrt{2 A_T}$$，拆成实部和虚部就是两行实系数方程：

```python
def lscm(V, F, pin=None):
    P = local_frame(V, F)                          # 每个三角形在自己平面里的二维坐标 (T, 3, 2)
    area2 = P[:, 1, 0] * P[:, 2, 1] - P[:, 1, 1] * P[:, 2, 0]    # 2 A_T
    rows, cols, vals = [], [], []
    for j in range(3):
        k, l = (j + 1) % 3, (j + 2) % 3
        wr = (P[:, l, 0] - P[:, k, 0]) / np.sqrt(area2)          # W_j 的实部
        wi = (P[:, l, 1] - P[:, k, 1]) / np.sqrt(area2)          # W_j 的虚部
        t = np.arange(len(F))
        # (wr + i wi)(u + i v) = (wr u - wi v) + i (wi u + wr v)
        rows += [2 * t, 2 * t, 2 * t + 1, 2 * t + 1]
        cols += [F[:, j], F[:, j] + len(V), F[:, j], F[:, j] + len(V)]
        vals += [wr, -wi, wi, wr]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(2 * len(F), 2 * len(V)))
    if pin is None:                                # 固定两个相距最远的顶点
        i0, i1 = int(np.argmin(V[:, 0])), int(np.argmax(V[:, 0]))
        pin = {i0: (0.0, 0.0), i1: (1.0, 0.0)}
    fixed = np.zeros(2 * len(V), bool); x0 = np.zeros(2 * len(V))
    for i, (u, v) in pin.items():
        fixed[i] = fixed[i + len(V)] = True; x0[i], x0[i + len(V)] = u, v
    sol = lsqr(A[:, ~fixed], -A[:, fixed] @ x0[fixed], atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    x = x0.copy(); x[~fixed] = sol
    return np.stack([x[:len(V)], x[len(V):]], 1)   # 每个顶点的 (u, v)
```

| 公式 | 代码 |
|---|---|
| 三角形平面里的坐标 $$\mathbf x_k$$ | `local_frame(V, F)` |
| $$2 A_T$$ | `area2` |
| $$W_j / \sqrt{2 A_T}$$ | `wr + i * wi` |
| 式 (3) 的最小二乘 | `lsqr(A[:, ~fixed], ...)` |
| 固定两个顶点 | `pin`、`fixed` |

`check` 验证了一个性质：把一块平的网格任意旋转、平移、缩放后放进三维，LSCM 恢复出来的 UV 在每个三角形上角度失真和面积比都等于 1（误差小于 $$10^{-6}$$）。平的表面本来就能不失真地展开，LSCM 能找到它。

LSCM 的局限：

- 它只管角度，面积失真可能很大。第 8.1 节实验里，同一块接近半球的表面，LSCM 把角度失真压到 1.01，但面积比仍在 0.77–1.29 之间（5% 和 95% 分位数）：中间的面积被缩小了，边缘被放大了。
- 自由边界的形状由方程决定，可能不规则，不好打包。
- 极端情况下（图块形状很怪）可能产生翻转。

### 4.3 其他展开方法

| 方法 | 优化什么 | 特点 |
|---|---|---|
| ABF / ABF++ [[2]](#ref-2) | 直接优化平面上每个三角形的内角，让它接近三维里的内角，再由角度重建坐标 | 角度失真比 LSCM 更小；非线性，ABF++ 把它做得足够快；PartUV 用它 |
| ARAP（as-rigid-as-possible） | 让每个三角形的 $$J$$ 尽量接近一个旋转（$$\sigma_1 = \sigma_2 = 1$$） | 同时兼顾角度和面积；局部-全局交替迭代，常用 LSCM 的结果作初值 |
| SLIM 等对称 Dirichlet 能量 | 惩罚 $$\sigma_1 + 1/\sigma_1 + \sigma_2 + 1/\sigma_2$$ 之类的能量，翻转时能量趋于无穷 | 保证无翻转、失真小，计算量更大 |
| Blender 的 Minimum Stretch、Maya 的 Unfold 等 | 工具里的实现，大多是以上方法的变种 | |

实践中的常见组合：先用 LSCM 或投影得到初值，再用 ARAP / SLIM 类的方法迭代减小失真。xatlas [[3]](#ref-3) 对每个图块先试最简单的平面投影，失真不够小再用 LSCM，必要时再迭代。

### 4.4 接缝和图块：在哪里切

展开方法只负责把一块圆盘形状的表面摊平；把整个模型切成哪些块，是另一个问题，而且对结果影响更大。常见的考虑：

- **几何**：沿尖锐的折边切（折边两侧本来就不连续，接缝藏在那里看不出来）；把接近平的、法线方向一致的区域归成一块（容易摊平）。
- **可见性**：接缝放在看不见或不显眼的地方：物体底部、背面、衣服的缝线处、手臂内侧。
- **语义**：一个部件一块或几块（头、手臂、衣服的每片布），方便美术识别和编辑。美术的 UV 几乎都是这样切的。
- **形状**：每块尽量“圆”、边界尽量直，打包时浪费少。

自动方法大多是**自底向上的区域生长**：xatlas 的做法是从一些种子三角形开始，逐个把相邻的三角形加进来，代价是若干项的加权和：法线偏离（加进来会不会让这块不够平）、圆度、边界的直度、是否跨过已有的 UV 接缝或法线接缝等；代价超过阈值（`max_cost`）就不再加，开始新的一块 [[3]](#ref-3)。阈值越小，块越多、每块越平。

另一类方法把接缝和展开放在一起优化：OptCuts [[4]](#ref-4) 在“失真不超过某个上限”的约束下最小化接缝总长，接缝可以在优化中增长或合并。结果好，但每个模型要优化很久。

### 4.5 生成的 mesh 为什么难展开

生成模型输出的 mesh（经过 Marching Cubes 或类似算法从场里提取，见[从场到 mesh 篇](/deep-learning/3dgen-mesh/)）和美术做的模型很不一样：

- 三角形多且均匀，没有尖锐的折边可以藏接缝；
- 表面有细小的起伏和噪声，法线方向在小范围内剧烈变化；
- 没有部件结构：一个角色的头和身体是连在一起的一张网。

自底向上的区域生长主要看法线，噪声会让它很快“觉得不够平”而停下，于是切出大量小碎块。第 8.2 节的实验：同一个模型，顶点沿法线加上标准差 0.03 的噪声（模型尺寸约 2），xatlas 的图块数从 6 块变成 226 块，接缝总长从 16 变成 109（图 2 右）。碎块多意味着接缝多，贴图编辑和多视角烘焙的接缝问题都会变严重，美术也几乎没法手改。

PartUV [[5]](#ref-5) 和 ArtUV [[6]](#ref-6) 是 2025 年针对这个问题的两个方法：

**PartUV**：思路是“先按部件切，部件内部再按需要细分”。

1. 用一个预训练的部件特征网络 PartField（在 Objaverse 上训练）给每个三角形算特征，按特征做层次聚类，得到一棵“部件树”；
2. 从树根往下递归：对当前部件，先试着把它展开成少数几块（候选方案来自按法线聚类，再合并相邻的块），每块用 ABF++ 展开；如果所有块的失真都在阈值 $$\tau = 1.25$$ 以内就停下，否则进入它的子部件；
3. 最后用商业工具 UVPackmaster 打包。

论文报告，在 114 个 TRELLIS 生成的 mesh 上，平均图块数 Blender 约 3353、xatlas 约 1542、PartUV 约 539，接缝长度也明显更短；代价是面积失真略高、每个模型约 42 秒（xatlas 约 13 秒）。（这组数字来自对论文表格的摘要式阅读，没有逐项核对。）

| 模型卡 | PartUV |
|---|---|
| **输入** | 一个三角形 mesh（主要针对 AI 生成的 mesh） |
| **三维表示** | mesh；中间用一棵按部件特征聚类得到的部件树 |
| **网络结构** | 只有部件特征网络 PartField 是学出来的；其余是递归搜索、法线聚类、合并启发式和 ABF++ |
| **训练数据** | PartField 在 Objaverse 上训练；PartUV 本身不需要训练 |
| **推理步骤** | 部件特征 → 层次聚类 → 自顶向下递归（候选切分 → ABF++ 展开 → 检查失真阈值 1.25）→ 打包 |
| **输出** | 图块少、接缝短、和部件对齐的 UV |

**ArtUV**：目标是“像美术做的 UV”。分两步：

1. **预测接缝**：用一个自回归模型 SeamGPT（把接缝写成顶点序列，像生成文本一样逐个生成）预测接缝，把 mesh 切成图块；
2. **调整 UV**：每块先用 Blender 的 Minimum Stretch 展开得到初值，再由一个网络预测每个顶点的 UV 偏移，让形状更像美术的习惯（比如边界更规整）。训练损失包括和美术 UV 的 L1 误差（先对齐旋转）、UV 轮廓的渲染误差、失真项和翻转惩罚。

训练数据是从约 35 万个带贴图的 Objaverse（见[三维生成全景篇第 7.1 节](/deep-learning/3dgen-overview/#71-数据objaverse-和清洗)）、Objaverse-XL、3D-FUTURE 资产里筛出的约 1.5 万个物体、20 万个美术做的 UV 图块。论文的对比里（数字来自正文表格）[[6]](#ref-6)：在作者的测试集上，UV 利用率 72.6%，高于 Blender（62.7%）和美术手工（70.1%）；30 位美术的打分 4.22 / 5，高于美术手工的 4.12；在另一个基准上，xatlas 平均切成 1292 块，ArtUV 只有 14 块，耗时 36 秒。论文也说明了局限：结果对接缝预测的质量很敏感。

| 模型卡 | ArtUV |
|---|---|
| **输入** | 一个三角形 mesh |
| **三维表示** | mesh；接缝表示成顶点序列 |
| **网络结构** | 自回归的接缝预测模型（SeamGPT）；预测每个顶点 UV 偏移的图神经网络自编码器 |
| **训练数据** | ArtUV-200K：约 1.5 万个物体、20 万个美术 UV 图块，筛自 Objaverse、Objaverse-XL、3D-FUTURE |
| **推理步骤** | 预测接缝 → 切开 → Minimum Stretch 初值 → 网络预测偏移 → 打包（UVPackmaster） |
| **输出** | 图块少、形状规整、接近美术习惯的 UV |

两者的共同点是：**用学到的“部件”或“接缝”知识代替纯几何的局部判断**，这正是生成的 mesh 缺少的东西。


## 5. 打包：把图块摆进一张图

### 5.1 二维装箱

展开之后，每个图块在自己的 UV 坐标系里。打包（packing）要把所有图块平移、旋转（通常只允许 90° 的倍数，有的工具允许任意角度）、统一缩放，摆进一张 $$W \times H$$ 的图里，互不重叠，并且尽量占满。衡量标准是**利用率**：被图块覆盖的 texel 占总 texel 的比例。

这是二维装箱问题，即使图块都是矩形也是 NP 难的，图块是任意多边形就更难。实际用的都是启发式：

| 方法 | 做法 | 特点 |
|---|---|---|
| 货架（shelf） | 按高度从高到低排序，从左到右一行一行地放，一行放满就开新的一行 | 最简单；图块形状不规则时浪费很大 |
| 天际线（skyline） | 记录已放区域的上轮廓，每个新图块放在轮廓最低、最合适的位置 | 比货架好，仍然只看包围盒 |
| 位图搜索 | 把每个图块光栅化成一张小位图（含 padding），在整张图上搜索第一个（或最好的）不重叠的位置，可以试多个旋转 | 能把小图块塞进大图块的凹处；xatlas 用这种方法，可以选暴力搜索 [[3]](#ref-3) |
| 专门的商业工具 | UVPackmaster 等，支持任意角度、GPU 搜索 | PartUV、ArtUV 都用它 |

第 8.3 节的实验里，同样的 6 个图块，xatlas 的位图打包利用率 59%（texel 覆盖率），自己写的货架打包只有 35%：图块是不规则的长条和月牙形，包围盒里大部分是空的。

### 5.2 padding（gutter）和 mipmap

图块之间必须留空隙，叫 padding 或 gutter。原因有三个：

1. **双线性插值**：GPU 取色时会读取采样点周围的 4 个 texel。图块边缘的采样点会读到图块外面的 texel，如果那里是背景色（通常是黑色），边缘就会出现一圈暗边。
2. **mipmap**：远处的物体用低分辨率的贴图（mipmap 的第 $$L$$ 级，每边缩小 $$2^L$$ 倍），第 $$L$$ 级的一个 texel 是原图 $$2^L \times 2^L$$ 个 texel 的平均。图块边缘的这些块里混着背景，背景色就渗进了图块。级别越高，渗得越深。
3. **块压缩**：GPU 的贴图压缩格式（BC1、BC7、ASTC 等）按 $$4 \times 4$$ 的块压缩，一个块里同时有两个图块的颜色，压缩误差会把一边的颜色带到另一边。xatlas 有一个选项让图块对齐到 4 的倍数。

所以有两件事要做：**打包时留空隙**，**烘焙后把每个图块的颜色向外扩**（dilation，也叫 edge padding），把空隙填上和图块边缘相近的颜色。只留空隙、不扩边，空隙里还是背景色，问题依旧。第 8.5 节的实验：不扩边时，第 1 级 mipmap 的图块内误差就有 0.05，第 4 级到 0.19；扩 8 个 texel 后，前 3 级的误差都降到 0.007 以下。经验规则是：**想让前 $$L$$ 级 mipmap 干净，扩边至少要 $$2^L$$ 个 texel**，打包时的空隙也要留到这个宽度的两倍。

### 5.3 texel 密度和优先级

打包前通常先**统一 texel 密度**：把每个图块按它的三维面积缩放，使所有图块的“三维面积 / UV 面积”相同，然后再整体缩放到填满图集。xatlas 的 `texels_per_unit` 选项就是直接指定这个密度。

在此基础上可以有意地调整：重要部位放大（脸、正面），不重要的缩小（底部、内部）；完全相同的部件（左右对称的两只手、一排相同的螺丝）可以**重叠**在同一块 UV 上，共用贴图，节省空间。重叠的代价是这些部件的颜色必须完全一样，而且不能烘焙各自不同的光照或法线细节。

### 5.4 打包结果的格式

打包改变的只是每个 UV 顶点的坐标。对每个图块来说，从“展开后的 UV”到“打包后的 UV”是一个相似变换：

<span id="eq-4"></span>

$$
\mathbf u' = s\, R\, \mathbf u + \mathbf t \tag{4}
$$

$$s$$ 是缩放，$$R$$ 是旋转（可能还有镜像），$$\mathbf t$$ 是平移。三维几何完全不变。这一点在下一节很重要：**重新打包只是对每个图块做一次相似变换**，贴图可以跟着搬过去。

### 5.5 重新排序图块

已经有一张贴图，为什么要重新打包？常见的原因：

- 几个模型合并成一个，贴图要合并到一张图集里（减少渲染时切换贴图的次数）；
- 降低分辨率前先提高利用率（把空白挤掉）；
- 调整 texel 密度（某个部位要更清晰）；
- 另一个工具（比如游戏引擎的光照烘焙）要求特定的布局。

贴图跟着图块搬家，有两种做法：

**按图块复制。** 对每个图块，用式 (4) 的变换把旧贴图上它覆盖的区域复制到新位置。如果变换只是**整数个 texel 的平移**（以及 90° 旋转），每个新 texel 正好对应一个旧 texel，复制是无损的。第 8.3 节的实验验证了这一点：误差 $$2 \times 10^{-15}$$，即浮点误差。

**通过三维重新采样（通用做法）。** 对新布局里的每个 texel：找到它落在哪个三角形里、重心坐标是多少；用同样的重心坐标在旧 UV 里算出对应的位置；在旧贴图上双线性插值取色。这个过程不关心变换是什么，任何两套 UV 之间都适用（包括第 7.3 节的“换一套 UV”）。代码（`transfer`）只有几行：

```python
def transfer(tex_src, UVsrc_pix, UVdst_pix, F, W, H):
    fid, bary = raster(UVdst_pix, F, W, H)                # 新布局：每个 texel 落在哪个三角形、重心坐标
    m = fid >= 0
    src_uv = (UVsrc_pix[F[fid[m]]] * bary[m][..., None]).sum(1)   # 同一个表面点在旧布局里的位置
    out = np.zeros((H, W, tex_src.shape[-1])); out[m] = bilinear(tex_src, src_uv)
    return out, m, fid, bary
```

问题在于：**只要新旧 texel 不是一一对齐的，每次搬家都要插值一次，插值就是一次模糊。** 第 8.3 节：平移 0.37 个 texel（任何不按整数对齐的打包器都会产生这种小数偏移），误差 0.029；缩小到 0.7 倍，误差 0.035；旋转 30°，误差 0.034。更麻烦的是误差会累积：来回搬 8 次之后，黑色的小圆点明显变糊（图 4）。

所以实践上的建议：

1. 能整数对齐就整数对齐（很多打包器有“按像素对齐”的选项）；
2. 如果原始数据还在（三维颜色场、高模、多视角图像），**重新烘焙**而不是从旧贴图搬；
3. 搬家时用更高的分辨率作中间结果，或者用更好的插值（双三次、按覆盖面积加权）。

### 5.6 多张图集和 UDIM

一张图放不下时（电影级资产常常需要几十张 4K 贴图），有两种做法：

- **多个材质、多张图集**：模型按材质分成几部分，各自一套贴图。
- **UDIM**：UV 不再限制在 $$[0, 1]^2$$，而是铺满一个网格，$$[0, 1]$$ 是第 1001 号格子，$$[1, 2] \times [0, 1]$$ 是 1002 号，依此类推，每个格子一张贴图。影视制作常用；glTF 和大部分游戏引擎不直接支持。

## 6. 烘焙：把信息写进贴图

### 6.1 通用流程

“烘焙”（baking）泛指把某种来源的信息写进贴图。不管来源是什么，流程都一样：

1. **光栅化 UV**：把每个三角形按 UV 画到贴图上，对每个 texel 中心记下它落在哪个三角形、重心坐标是多少；
2. **找到三维点**：用重心坐标插值三个顶点的位置（和法线），得到这个 texel 对应的表面点 $$\mathbf p$$；
3. **查询来源**：在 $$\mathbf p$$ 处取来源的值（颜色、法线、遮蔽……），写进 texel；
4. **扩边**：把图块的颜色向外扩几个 texel（第 5.2 节）。

第 1 步的光栅化就是“判断 texel 中心在不在三角形里”，用重心坐标判断：三个重心坐标都非负就在里面。

```python
def raster(UVpix, F, W, H):
    fid = np.full((H, W), -1, np.int64); bary = np.zeros((H, W, 3))
    T = UVpix[F]                                            # 每个三角形的三个 UV（texel 单位）
    lo = np.floor(T.min(1) - 0.5).astype(int); hi = np.ceil(T.max(1) - 0.5).astype(int)
    for t in range(len(F)):                                 # 逐个三角形，只看它的包围盒
        x0, y0 = max(lo[t, 0], 0), max(lo[t, 1], 0); x1, y1 = min(hi[t, 0], W - 1), min(hi[t, 1], H - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)   # texel 中心
        a, b, c = T[t]
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        l1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        iy, ix = np.nonzero(inside)
        fid[iy + y0, ix + x0] = t
        bary[iy + y0, ix + x0] = np.stack([l0, l1, l2], -1)[iy, ix]
    return fid, bary
```

| 步骤 | 代码 |
|---|---|
| 1. 光栅化 UV | `raster(UVpix, F, W, H)` → `fid`（三角形编号，-1 是空）、`bary` |
| 2. 找到三维点 | `texel_points(V3, F, fid, bary)`：`(V3[F[fid]] * bary).sum(1)` |
| 3. 查询来源 | `field(P[m])`，或者第 6.2 节的各种来源 |
| 4. 扩边 | `dilate(tex, mask, n)` |

GPU 上做烘焙时，第 1 步交给硬件光栅化：顶点着色器把 UV 当作屏幕坐标输出，片元着色器拿到插值后的三维位置和法线。

### 6.2 各种来源

这正是“我有每个点的颜色，怎样变成贴图”的答案：不管颜色存在哪里，都是在第 3 步换一种查询方式。

| 来源 | 第 3 步怎样查询 | 误差来自哪里 |
|---|---|---|
| 三维颜色场（解析函数、神经场） | 直接在 $$\mathbf p$$ 处求值 | 只有贴图分辨率本身 |
| 顶点色 | 用 texel 的重心坐标插值三角形三个顶点的颜色 | 顶点太稀，三角形内部的细节丢失 |
| 带颜色的点云（扫描、高斯、生成模型的输出） | 找 $$\mathbf p$$ 最近的 $$k$$ 个点，按距离加权平均 | 点太稀时细节丢失；点离表面有偏差时颜色错位 |
| 带颜色的体素（如 TRELLIS.2 的 O-Voxel，见 [PBR 篇第 6.1 节](/deep-learning/3dgen-pbr/#61-trellis2-的材质阶段)） | 在体素网格里三线性插值 | 体素分辨率 |
| 另一个模型的贴图（高模、旧版本） | 从 $$\mathbf p$$ 沿法线投射射线，找到另一个模型的表面，取那里的 UV 再采样（第 6.3 节） | 两个表面的偏差、射线方向 |
| 照片或多视角生成图像 | 把 $$\mathbf p$$ 投影到每张图里，按可见性和入射角加权（见[多视角贴图篇第 3.3 节](/deep-learning/3dgen-texture-mv/#33-反投影从图像写回贴图)） | 视角之间的不一致、光照、遮挡 |

第 8.4 节的实验比较了顶点色和点云这两种最常见的“每个点一个颜色”的来源。结论是：**贴图能表示的细节受来源的采样密度限制。** 2562 个顶点的顶点色烘焙成贴图，小黑点变成了模糊的斑（顶点间距比黑点还大）；10 万个点好得多；100 万个点（大约每个 texel 5 个点）才接近直接在三维里采样。反过来，如果来源本身就稀疏，用再高的分辨率烘焙也不会多出细节。

### 6.3 从高模到低模：法线贴图

游戏和实时渲染的标准做法是：美术先雕一个几百万面的**高模**（每个毛孔都是真实的几何），再做一个几千面的**低模**，把高模的细节烘焙进低模的贴图：

- **法线贴图**：高模表面的法线。渲染低模时用它代替插值的顶点法线，光照就会表现出高模的凹凸，尽管几何还是平的；
- **环境光遮蔽（AO）贴图**：每个点被周围几何遮住多少（缝隙里暗）；
- **位移贴图**：高模相对低模沿法线的偏移距离，可以用于曲面细分时真正移动顶点。

烘焙时的第 3 步是**射线投射**：从低模的点 $$\mathbf p$$ 沿插值法线 $$\mathbf n$$ 的正反两个方向发射射线，在一定距离内找高模的表面，取交点处的法线。这个距离由一个**笼子**（cage）控制：笼子是把低模沿法线往外推一段距离得到的外壳，射线只在笼子和低模之间（以及内侧对称的范围）搜索。

- 笼子太小：高模有些地方凸出或凹进超过这个距离，射线找不到交点，这些 texel 只能退回低模的法线。第 8.6 节的实验里，高模起伏约 2.5%，笼子距离 0.005 时 71% 的 texel 找不到交点，0.02 时 11%，0.08 时全部找到。
- 笼子太大：射线可能先碰到高模的另一部分（比如手指之间、腋下），烘焙出错误的法线。

实践中美术会手动调整笼子的形状，在两者之间取舍。

### 6.4 切线空间

法线贴图有两种存法：

- **物体空间**：直接存法线在模型坐标系里的方向（第 8.6 节实验用的就是这种）。简单，但模型变形（角色动画）后就不对了，而且同一张贴图不能复用到对称或重复的部件上。
- **切线空间**：存法线相对于“这个点的局部坐标系”的方向。局部坐标系由三个方向组成：法线 $$\mathbf n$$、切线 $$\mathbf t$$（沿 $$u$$ 增大的方向）、副切线 $$\mathbf b$$（沿 $$v$$ 增大的方向），合称 TBN。平坦的地方存的是 $$(0, 0, 1)$$，所以切线空间法线贴图看起来整体偏蓝紫色。

切线 $$\mathbf t$$ 和 $$\mathbf b$$ 由 UV 决定：它们是“UV 坐标对三维位置的导数”的方向，也就是式 (1) 的 Jacobian 的逆。这带来两个和 UV 直接相关的问题：

1. **接缝处的切线不连续**：两个图块的 UV 方向不同，切线也不同，烘焙器和渲染器必须用**完全相同**的方法计算切线（包括怎样在顶点处平均、接缝处怎样拆分），否则接缝处会出现明暗的折痕。业界的标准是 MikkTSpace [[7]](#ref-7)：Blender、Unity、虚幻引擎和 glTF 都用它；glTF 规定没有给切线时用 MikkTSpace 计算 [[10]](#ref-10)。
2. **镜像的图块**：如果一个图块在 UV 里被镜像了（$$\det J < 0$$，比如左右对称的部件共用一块 UV），副切线方向反了。glTF 的切线是 4 维的，第 4 个分量 $$w = \pm 1$$ 就是用来记录这个符号的。

### 6.5 抗锯齿

每个 texel 只在中心取一个样本，来源里比 texel 更细的细节会产生锯齿和闪烁。常见做法是**超采样**：每个 texel 取 4 或 16 个样本平均，相当于对来源先做一次低通滤波。第 8 节的实验为了简单只取中心一个样本。

## 7. 编辑贴图

### 7.1 直接在 UV 上画的问题

最直接的编辑方式是把贴图当成一张普通图片，用 Photoshop 之类的工具修改。这对“一个图块内部、远离接缝”的修改没问题，但有三个困难：

1. **图块的形状和三维不对应**：图块在 UV 里可能被旋转、镜像、拉伸，很难判断画在哪里对应三维的哪里。
2. **跨接缝的笔画会断开**：一笔从图块的边缘画出去，在三维里应该继续画到相邻的部分，但在 UV 上相邻的部分在另一个图块里、可能在图的另一端。
3. **失真**：在面积比为 0.5 的地方画一个圆，贴回三维会变成一个被拉伸的椭圆。

图像空间的滤波（模糊、锐化、降噪、补洞、超分）有同样的问题：它们只知道 UV 上的邻居，不知道三维里的邻居，会在接缝处把背景或其他图块的颜色混进来。多视角贴图篇第 9.4 节的实验比较过“在 UV 上补洞”和“在三维表面上补洞”，后者在接缝附近的误差明显更小（见[多视角贴图篇第 9.4 节](/deep-learning/3dgen-texture-mv/#94-补洞uv-图里补还是表面上补)）。

### 7.2 在三维里画

Substance Painter、Blender 的纹理绘制、Mari 这些工具都让美术直接在三维模型上画。原理就是第 6.1 节的烘焙流程反过来：

1. 笔刷在屏幕上的位置投射到模型表面，得到一个三维的笔刷区域（比如以某个表面点为中心、半径为 $$r$$ 的球）；
2. 对每个 texel，用它的三维点 $$\mathbf p$$ 判断在不在笔刷区域里，在的话就修改它的颜色。

因为判断用的是三维点，跨接缝的笔画会同时写进两个图块里，自然是连续的；失真也不影响笔刷的形状。**贴纸（decal）**、**投影绘制**（把一张图片从某个视角投到模型上，只写可见的 texel）都是同一个原理。

这里有一个前提：每个 texel 的三维点要预先算好（第 6.1 节的第 1、2 步），这张“位置贴图”在编辑时反复用到。

### 7.3 换一套 UV 后迁移贴图

模型的 UV 有时需要整个重做：自动展开的 UV 太碎，美术要手动重新切；模型被减面、重拓扑后，旧的 UV 不能用了；两个模型要合并成一套 UV。旧贴图要迁移到新 UV 上。

- **几何不变、只换 UV**：就是第 5.5 节的 `transfer`：新 texel → 三角形和重心坐标 → 旧 UV 里的位置 → 在旧贴图上采样。
- **几何也变了**（减面、重拓扑）：新旧模型的三角形不再一一对应，要用第 6.3 节的射线投射：从新模型的 texel 点沿法线找到旧模型的表面，取那里的旧 UV 再采样。这就是“从旧模型烘焙到新模型”。

两种情况都会有一次重新采样，第 5.5 节说的模糊问题同样存在。如果有更原始的来源（多视角图像、高模、三维颜色场），从原始来源重新烘焙更好。

### 7.4 修接缝

接缝处的明显断线通常有三个原因，对应三种修法：

| 原因 | 现象 | 修法 |
|---|---|---|
| 没有扩边或扩得不够 | 接缝处有一条暗线，远看更明显（mipmap） | 扩边（第 5.2 节） |
| 两侧的颜色本来就不一致（比如来自不同的视角） | 接缝两侧颜色有跳变 | 在三维里沿接缝做平滑：对接缝两侧的 texel，找到它们在三维里对应的点，把两边的颜色往中间混合 |
| 切线空间不一致 | 法线贴图的接缝处有折痕，只在特定光照下出现 | 烘焙器和渲染器用同一种切线计算方法（MikkTSpace） |

第二种修法的思路是：**沿接缝的那些 texel，在 UV 上不相邻，在三维里相邻。**先建立“接缝一侧的 texel ↔ 另一侧的 texel”的对应关系（通过三维位置的最近邻），再在这些对之间做平滑或补洞。很多“接缝感知”的图像处理方法都是这样做的。

### 7.5 改分辨率和压缩

- **降分辨率**：就是生成一级 mipmap，同样需要先扩边，否则背景会渗进来（第 5.2 节）。
- **升分辨率**：可以用图像超分模型逐张处理，但超分模型不知道接缝，接缝两侧的“脑补”可能不一致。Hunyuan3D-Paint 是在烘焙**之前**对每张多视角图像做超分（见[多视角贴图篇第 7.3 节](/deep-learning/3dgen-texture-mv/#73-hunyuan3d-paint)），绕开了这个问题。
- **压缩**：块压缩格式按 $$4 \times 4$$ 的块工作，扩边和图块对齐同样重要。

### 7.6 小结：贴图处理的几条原则

| 原则 | 原因 |
|---|---|
| 能在三维里做的操作，就在三维里做 | UV 上的邻域在接缝处是错的 |
| 保留原始来源，需要时重新烘焙，少从贴图搬贴图 | 每次重新采样都是一次模糊，误差会累积 |
| 烘焙后一定要扩边 | 双线性插值、mipmap、压缩都会读到图块外面 |
| 搬图块尽量整数对齐 | 整数平移是无损的 |
| 法线贴图的切线计算要和渲染器一致 | 否则接缝处有折痕 |

## 8. 实验：在一个小模型上走一遍

前面每一节的结论，都可以在一个小模型上用几百行 NumPy 验证。全部在 CPU 上运行，`python uv_atlas.py run` 约 45 秒，`uv_atlas_figs.py` 画图约 10 秒。用到 xatlas 的 Python 绑定和 trimesh（`pip install xatlas trimesh`）。

### 8.1 设置

**模型**：一个“鹅卵石”形状。从细分 4 次的二十面体球（2562 个顶点、5120 个三角形）出发，每个顶点沿径向乘上一个光滑的起伏函数，再在三个方向上缩放 $$(1, 0.75, 0.6)$$。大小约 $$2 \times 1.5 \times 1.2$$。

**颜色**：一个三维颜色场：沿某个方向的橙蓝相间的条纹，加上一些黑色小圆点（由三个正弦的乘积超过阈值得到）。它代表任何“三维里有颜色、需要写进贴图”的来源，比如原生三维材质模型的输出。条纹是低频的，圆点是高频的，正好用来看细节保留得怎样。

**度量**：失真按第 3.2 节的定义，面积按三维面积加权；贴图误差是 RGB 的 RMSE（颜色在 $$[0, 1]$$ 里）。

### 8.2 展开：投影、LSCM 和 xatlas

**一个图块。** 取模型正面 $$z > 0.02$$ 的部分（2402 个三角形，接近一个半球，圆盘拓扑），分别用平面投影和 LSCM 展开：

<figure class="g3-fig">
<img src="/deep-learning/assets/uv-texture/unwrap.png" alt="同一块接近半球的表面，平面投影和 LSCM 的 UV 布局、角度失真和棋盘格">
<figcaption>图 1：上排平面投影，下排 LSCM。左：UV 布局，颜色是面积比的 log2（红色放大、蓝色缩小）；中：角度失真 σ1/σ2（越黄越好）；右：把棋盘格按 UV 贴回曲面。平面投影在边缘处把格子压扁；LSCM 的格子处处是正方形，但中间的格子比边缘大。</figcaption>
</figure>

| 方法 | 平均角度失真 | 95% 分位 | 面积比（5%–95% 分位） | log 面积比的标准差 | 图块数 |
|---|---|---|---|---|---|
| 平面投影 | 1.52 | 3.44 | 0.39–1.31 | 0.34 | 1 |
| LSCM | **1.01** | **1.03** | 0.77–1.29 | 0.15 | 1 |
| xatlas（允许它自己切） | 1.01 | 1.02 | **0.92–1.07** | **0.04** | 5 |

LSCM 把角度失真几乎降到 1，但面积失真只降了一半：一块接近半球的曲面，不切开就不可能同时保角和保面积（第 3.3 节）。xatlas 的做法是把它切成 5 块，每块都接近平的，两种失真都很小，代价是多了接缝。

**整个模型。** 用 xatlas 的不同 `max_cost`（第 4.4 节），以及在顶点上加不同程度的法向噪声（模拟生成模型输出的 mesh），看图块数、接缝和失真怎样变化：

<figure class="g3-fig">
<img src="/deep-learning/assets/uv-texture/atlas.png" alt="xatlas 在干净的模型和加噪声的模型上的图块划分和打包结果">
<figcaption>图 2：上排是模型按图块着色，下排是打包后的图集。左：干净的模型，默认参数，6 块；中：max_cost 0.02，22 块；右：顶点加了标准差 0.03 的法向噪声，226 块。</figcaption>
</figure>

| 设置 | 图块数 | 接缝总长 | 平均角度失真 | log 面积比的标准差 | 利用率 |
|---|---|---|---|---|---|
| 干净，max_cost 2（默认） | 6 | 16.0 | 1.008 | 0.076 | 68% |
| 干净，max_cost 0.1 | 12 | 24.5 | 1.008 | 0.046 | 67% |
| 干净，max_cost 0.02 | 22 | 34.5 | 1.018 | 0.045 | 64% |
| 噪声 0.003 | 6 | 17.3 | 1.009 | 0.059 | 66% |
| 噪声 0.01 | 12 | 26.1 | 1.041 | 0.208 | 59% |
| 噪声 0.03 | **226** | **109.1** | 1.184 | 0.861 | 77% |

（模型所有边的总长约 468，作为接缝长度的参照。利用率是 xatlas 报告的值。）

1. **切得越多，失真越小，接缝越长。** 从 6 块到 22 块，面积失真从 0.076 降到 0.045，接缝翻了一倍多。
2. **噪声让图块数暴涨。** 噪声 0.03（大约是模型尺寸的 1.5%）时，图块数从 6 变成 226，接缝变成 7 倍。而且失真反而变大了：噪声让局部面积变化剧烈，每个小块里都有失真。这就是第 4.5 节说的“生成的 mesh 很碎”的原因，也是 PartUV、ArtUV 要解决的问题。
3. 图块多了，利用率不一定低：小碎块能塞进大块之间的缝隙。但这样的 UV 几乎没法人工编辑。

### 8.3 重新排序图块，贴图跟着搬

以默认参数的 6 块图集 A（590×586）为起点，先把三维颜色场烘焙进去，再用一个简单的货架打包器把图块重新排一遍得到图集 B，然后用第 5.5 节的 `transfer` 把 A 的贴图搬到 B 上，和“直接在 B 上从三维重新烘焙”比较：

<figure class="g3-fig">
<img src="/deep-learning/assets/uv-texture/repack.png" alt="原图集 A 和重新排序后的图集 B，图块的位置变了，上面的图案跟着搬了过去">
<figcaption>图 3：左，xatlas 打包的图集 A，上面是烘焙好的颜色；右，用货架打包重新排序后的图集 B，每个图块只做了整数 texel 的平移，贴图无损地搬了过来。</figcaption>
</figure>

| 新布局 | 图集大小 | 利用率 | 和直接烘焙的 RMSE |
|---|---|---|---|
| 原图集 A（xatlas） | 590×586 | 59% | — |
| 整数平移 | 590×975 | 35% | $$2 \times 10^{-15}$$（无损） |
| 平移带 0.37 个 texel 的小数部分 | 590×975 | 35% | 0.029 |
| 缩小到 0.7 倍 | 590×542 | 31% | 0.035 |
| 旋转 30° | 590×1105 | 31% | 0.034 |

（利用率在这里按 texel 覆盖率算，和 xatlas 自己报告的 68% 定义略有不同。）

两点结论：

1. **整数平移是无损的，其他变换都要插值。** 只要偏移有小数部分，误差就到了 0.03 左右，主要集中在小黑点的边缘。
2. **打包器的好坏差别很大。** 货架打包只看包围盒，同样的图块用了更大的面积，利用率从 59% 掉到 35%。

**来回搬家。** 把贴图从 A 搬到 B（带 0.37 texel 的偏移），再搬回 A，重复多次，和原贴图比较：

| 来回次数 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| RMSE | 0.016 | 0.023 | 0.030 | 0.038 |

<figure class="g3-fig">
<img src="/deep-learning/assets/uv-texture/roundtrip.png" alt="原贴图的局部和来回迁移 8 次之后的同一局部，小黑点变得模糊">
<figcaption>图 4：局部放大。左，原贴图；右，在 A 和 B 之间来回迁移 8 次之后：每次双线性插值都是一次轻微的模糊，累积起来小黑点明显变糊。</figcaption>
</figure>

误差随次数单调增长。这就是第 7.6 节“少从贴图搬贴图”的原因：一个资产在管线里经过几次重新展开、合并、换分辨率，细节就这样一点点丢掉了。

### 8.4 从顶点色和点云烘焙

同一个模型、同一套 UV（约 20 万个有效 texel），比较几种“每个点一个颜色”的来源烘焙出来的贴图，和直接在三维里采样颜色场（真值）的误差：

| 来源 | 点数 | RMSE |
|---|---|---|
| 顶点色（各自的网格和图集） | 642 | 0.115 |
| | 2,562 | 0.081 |
| | 10,242 | 0.055 |
| 点云，最近邻 | 1 万 | 0.080 |
| | 10 万 | 0.046 |
| | 100 万 | 0.026 |
| 点云，4 个最近邻按距离加权 | 1 万 | 0.068 |
| | 10 万 | 0.039 |
| | 100 万 | 0.021 |

<figure class="g3-fig">
<img src="/deep-learning/assets/uv-texture/bake.png" alt="同一块区域：直接在三维里采样、从 10 万个点烘焙、从 2562 个顶点色烘焙">
<figcaption>图 5：贴图的局部放大。左：直接在三维里采样（真值）；中：从 10 万个带颜色的点烘焙（4 近邻加权），圆点的边缘有些毛糙；右：从 2562 个顶点的顶点色烘焙（这张图用的是它自己网格的图集，显示的是另一块区域），小圆点只剩下模糊的斑。</figcaption>
</figure>

1. **来源的密度决定细节，贴图分辨率救不回来。** 2562 个顶点的顶点色，即使烘焙到 590×586 的贴图里，误差也有 0.081。顶点间距约 0.05–0.07，和小圆点的直径差不多，颜色在顶点上就已经采样不到这些圆点了。
2. **点云要比 texel 更密才够。** 100 万个点（每个 texel 约 5 个点）时误差降到 0.02 左右。
3. **加权平均比最近邻略好**，边缘更平滑，但也会把细节稍微抹平。

### 8.5 padding 和 mipmap

对图集 A 的贴图，比较“不扩边”和“扩边 $$p$$ 个 texel”之后各级 mipmap 的图块内误差（参照值是只对图块内 texel 求平均的 mipmap）：

| 扩边 | 第 1 级 | 第 2 级 | 第 3 级 | 第 4 级 |
|---|---|---|---|---|
| 0 | 0.050 | 0.091 | 0.137 | 0.189 |
| 1 | 0.002 | 0.049 | 0.108 | 0.170 |
| 2 | 0.002 | 0.017 | 0.081 | 0.151 |
| 4 | 0.002 | 0.004 | 0.034 | 0.111 |
| 8 | 0.002 | 0.004 | 0.007 | 0.046 |
| 16 | 0.002 | 0.004 | 0.007 | 0.016 |

<figure class="g3-fig">
<img src="/deep-learning/assets/uv-texture/padding.png" alt="第 3 级 mipmap 不加 padding 和扩边 8 个 texel 的对比，以及误差随级别变化的曲线">
<figcaption>图 6：左，第 3 级 mipmap（每边缩小 8 倍），不扩边，每个图块周围有一圈黑边；中，先扩边 8 个 texel 再生成 mipmap，黑边消失；右，图块内的误差随 mipmap 级别的变化。</figcaption>
</figure>

规律正好是第 5.2 节说的：扩边 $$p$$ 个 texel，大约能保护前 $$\log_2 p$$ 级 mipmap。第 $$L$$ 级的一个 texel 覆盖原图 $$2^L$$ 个 texel 的宽度，扩边至少要这么宽。

### 8.6 高模到低模：法线烘焙

**低模**：同样的形状，只细分 2 次，320 个三角形，没有细小的起伏。**高模**：同样的形状再乘上一个幅度 2.5%、频率较高的起伏（用解析的隐函数表示，相当于无限精细的高模）。用 xatlas 给低模展开（约 640×550），对每个 texel 从低模表面沿插值法线投射射线，在 $$\pm$$ 笼子距离内找高模表面（先等距搜索符号变化，再二分），用交点处隐函数的梯度作为法线：

<figure class="g3-fig">
<img src="/deep-learning/assets/uv-texture/normalmap.png" alt="烘焙出的法线贴图，以及低模用顶点法线、64 分辨率法线贴图、512 分辨率法线贴图的光照效果">
<figcaption>图 7：左，烘焙出的物体空间法线贴图（法线的 xyz 映射到 RGB）；其余三张都是同一个 320 个面的低模，只是光照用的法线不同：顶点法线（光滑，没有细节）；64² 的法线贴图（细节模糊，图块边界处能看到接缝）；512² 的法线贴图（起伏清晰可见）。</figcaption>
</figure>

**笼子距离**：

| 笼子距离 | 0.005 | 0.02 | 0.08 |
|---|---|---|---|
| 找不到交点的 texel | 71% | 11% | 0% |

低模的平面三角形和光滑形状之间本身就有偏差，再加上 2.5% 的起伏，距离要足够覆盖两者。

**贴图分辨率**：在低模上随机取 2 万个点，比较不同来源的法线和“真值”（同一点射线打到的高模法线）的夹角，以及 Lambert 光照的误差：

| 法线来源 | 平均夹角 | 光照 RMSE |
|---|---|---|
| 低模的顶点法线 | 10.1° | 0.082 |
| 法线贴图 64² | 7.9° | 0.065 |
| 法线贴图 128² | 5.0° | 0.048 |
| 法线贴图 256² | 0.94° | 0.008 |
| 法线贴图 512² | 0.24° | 0.002 |

低分辨率的法线贴图把起伏平均掉了（64² 时一个 texel 比起伏的一个周期还大），到 256² 才能表示出来。用 320 个面加一张 512² 的法线贴图，光照几乎和无限精细的高模一样，这就是法线贴图的价值。

### 8.7 代码检查

`python uv_atlas.py check` 检查：

- **LSCM 在平面上无失真**：一块平的网格任意旋转、平移、缩放后，LSCM 的结果在每个三角形上角度失真和面积比都是 1（误差小于 $$10^{-6}$$），没有翻转；
- **光栅化不重不漏**：一个铺满正方形的 UV 布局，每个 texel 中心恰好被一个三角形覆盖，重心坐标之和为 1；
- **整数平移的迁移无损**：随机贴图平移 (3, 5) 个 texel 后逐 texel 相等；
- **扩边**：扩边 2 次后恰好多出 2 列，原有的值不变。

### 8.8 局限

- 模型是一个光滑的、亏格 0 的形状，没有尖锐的折边和细长的部件，真实资产的展开要难得多。
- 打包只实现了最简单的货架算法，没有实现位图搜索；迁移只用了双线性插值。
- 法线贴图用的是物体空间，没有实现切线空间和 MikkTSpace。
- 每个 texel 只取一个样本，没有超采样。

## 9. 和三维生成的关系

本文的每一步，在三维生成的管线里都有对应：

| 步骤 | 在生成管线里 | 相关文章 |
|---|---|---|
| 从场提取 mesh | 生成的 mesh 三角形均匀、带噪声、没有部件结构 | [从场到 mesh 篇](/deep-learning/3dgen-mesh/) |
| 展开 | 用 xatlas 自动展开（SyncMVD、TRELLIS 的导出等），容易切得很碎；PartUV、ArtUV 用学到的部件和接缝知识改进 | 本文第 4.5 节 |
| 打包、texel 密度 | 通常交给 xatlas 默认处理 | 本文第 5 节 |
| 从图像烘焙 | 多视角生成的图像反投影到 UV、按入射角加权、补洞 | [多视角贴图篇](/deep-learning/3dgen-texture-mv/) |
| 从三维表示烘焙 | 高斯或体素里的颜色和材质导出成贴图（TRELLIS、TRELLIS.2） | [稀疏体素篇](/deep-learning/3dgen-sparse/)、[PBR 篇](/deep-learning/3dgen-pbr/) |
| 材质通道 | base color、金属度-粗糙度贴图的烘焙 | [PBR 篇](/deep-learning/3dgen-pbr/) |
| 扩边、接缝 | 烘焙后都要做，接缝处的不一致是多视角方法最常见的瑕疵 | 本文第 5.2、7.4 节 |

一个趋势是：**生成模型越来越多地在三维里直接表示外观**（体素材质、带颜色的高斯），UV 只在最后导出时才出现。这让“怎样从三维表示烘焙到一套好的 UV”这件事变得更重要，而不是更不重要：最终交付的资产格式仍然是 mesh 加贴图。

## 10. 总结

| 步骤 | 做什么 | 核心难点 | 关键做法 |
|---|---|---|---|
| UV 表示 | 每个三角形的每个角一对 UV；接缝处拆分顶点 | 接缝把三维里相邻的点在贴图里分开 | 接缝放在看不见的地方 |
| 衡量失真 | Jacobian 的奇异值 $$\sigma_1, \sigma_2$$ | 保角、保面积不能兼得（高斯曲率） | 角度失真 $$\sigma_1/\sigma_2$$，面积比 $$\sigma_1\sigma_2$$，翻转 $$\det J < 0$$ |
| 展开 | 投影、LSCM、ABF++、ARAP、SLIM | 失真、接缝、图块数之间的权衡 | LSCM：Cauchy-Riemann 的最小二乘，固定两点，解稀疏线性方程 |
| 切图块 | 区域生长（xatlas）、联合优化（OptCuts）、部件或学到的接缝（PartUV、ArtUV） | 生成的 mesh 带噪声，容易切碎 | 用部件和语义代替局部法线 |
| 打包 | 二维装箱：货架、天际线、位图搜索 | NP 难；不规则形状 | 位图搜索、旋转、统一 texel 密度 |
| padding | 图块之间留空隙，烘焙后扩边 | 双线性、mipmap、块压缩会读到图块外面 | 扩边 $$2^L$$ 个 texel 保护前 $$L$$ 级 mipmap |
| 烘焙 | texel → 三角形和重心坐标 → 三维点 → 查询来源 | 来源的采样密度、射线投射的距离 | 顶点色、点云、体素、图像、高模都是同一个流程 |
| 法线贴图 | 高模法线写进低模贴图 | 笼子距离；切线空间要和渲染器一致 | 射线投射；MikkTSpace |
| 编辑 | 在三维里画；换 UV 时迁移贴图；修接缝 | 接缝处 UV 邻域是错的；重新采样会累积模糊 | 三维里操作；整数对齐；保留原始来源重新烘焙 |

## 11. 自检

1. 为什么 UV 是“每个三角形的每个角”一对，而不是每个顶点一对？在 glTF 里这意味着什么？
2. 给出一个三角形“三维 → UV”的 Jacobian 的计算方法。它的两个奇异值分别说明了什么？
3. 共形、保面积、等距三种展开各自的条件是什么？哪一种通常做不到，为什么？
4. 为什么一个球面不剪开就不能摊到平面上？一个马克杯呢？
5. LSCM 最小化的是什么？为什么它是一个线性问题？为什么要固定两个顶点？
6. LSCM 在一块接近半球的表面上，角度失真和面积失真分别怎样？xatlas 怎样做得更好，代价是什么？
7. xatlas 怎样决定把哪些三角形归到同一个图块？为什么生成的 mesh 容易被切得很碎？PartUV 和 ArtUV 各用什么办法？
8. 打包时为什么要留 padding、烘焙后为什么要扩边？扩边宽度和 mipmap 级别有什么关系？
9. 已有一张贴图，把图块重新排列后，贴图怎样跟着搬？什么情况下是无损的？为什么要避免反复搬？
10. 写出烘焙的通用四步。顶点色、点云、体素、多视角图像这些来源分别在哪一步不同？
11. 为什么 2562 个顶点的顶点色烘焙到高分辨率贴图里，小圆点还是模糊的？
12. 法线贴图的笼子距离太小、太大各会出什么问题？
13. 切线空间的切线由什么决定？为什么烘焙器和渲染器的切线计算方法必须一致？镜像的图块有什么特殊之处？
14. 为什么说“能在三维里做的贴图操作就在三维里做”？举两个例子。

<details markdown="1">
<summary>参考答案</summary>

1. 接缝处同一个三维顶点在 UV 里有两个（或更多）位置，所以 UV 只能按角存。glTF 里一个顶点是位置、法线、UV 的整体，接缝上的顶点要拆成多个（第 3.1 节；实验里 2562 个顶点变成 2813 个）。
2. 把三角形放进自己的平面坐标系，$$J = [\mathbf u_1 - \mathbf u_0, \mathbf u_2 - \mathbf u_0][\mathbf x_1 - \mathbf x_0, \mathbf x_2 - \mathbf x_0]^{-1}$$（式 (1)）。两个奇异值是沿两个正交方向的放大倍数（第 3.2 节）。
3. 共形 $$\sigma_1 = \sigma_2$$；保面积 $$\sigma_1 \sigma_2 = 1$$；等距 $$\sigma_1 = \sigma_2 = 1$$。等距通常做不到：只有高斯曲率处处为 0 的曲面才能等距展开（绝妙定理）（第 3.3 节）。
4. 拓扑上，封闭曲面必须切成圆盘形状才能放到平面上；马克杯有一个把手（亏格 1），还要再切断把手（第 3.3 节）。
5. 最小化每个三角形违反 Cauchy-Riemann 方程的平方误差按面积加权的和（式 (3)）。每个三角形的偏导数是顶点 UV 的线性组合，所以能量是二次的，最小化是线性最小二乘。不固定的话有平凡解（全部相同），而且平移、旋转、缩放后还是解（第 4.2 节）。
6. 角度失真降到约 1.01，面积比仍在 0.77–1.29 之间；xatlas 切成 5 块，面积比 0.92–1.07，代价是更多接缝（第 8.2 节）。
7. 从种子三角形区域生长，代价包括法线偏离、圆度、边界直度等，超过 `max_cost` 就开新块。噪声让局部法线剧烈变化，区域很快就“不够平”而停止（实验：6 块 → 226 块）。PartUV 先按学到的部件特征划分、再递归细分；ArtUV 用自回归模型预测接缝，再用网络调整 UV 形状（第 4.4、4.5、8.2 节）。
8. 双线性插值、mipmap、块压缩都会读到图块外面的 texel；只留空隙不扩边，空隙里仍是背景色。扩边至少 $$2^L$$ 个 texel 才能保护第 $$L$$ 级 mipmap（第 5.2、8.5 节）。
9. 对新布局的每个 texel，找到三角形和重心坐标，在旧 UV 里算出同一点的位置，在旧贴图上插值。整数 texel 平移（和 90° 旋转）时无损。其他情况每次都要插值，误差会累积（来回 8 次误差从 0.016 到 0.038）（第 5.5、8.3 节）。
10. 光栅化 UV → 重心坐标插值出三维点 → 查询来源 → 扩边。不同来源只在第 3 步不同：顶点色按重心坐标插值，点云用近邻加权，体素用三线性插值（见[Triplane 篇第 3.1 节](/deep-learning/triplane/#31-三线性插值)），多视角图像投影到各视角加权（第 6.1、6.2 节）。
11. 顶点间距约 0.05–0.07，和小圆点的直径差不多，颜色信息在顶点上就已经丢了；贴图只能在顶点之间插值（第 8.4 节）。
12. 太小：高模凸出或凹进超过笼子的地方找不到交点（实验：0.005 时 71% 找不到）；太大：射线可能碰到高模的其他部分，烘焙出错误的法线（第 6.3、8.6 节）。
13. 由 UV 对三维位置的导数决定（Jacobian 的逆）。不同的切线计算会让同一张法线贴图在接缝处解释不同，出现折痕；标准是 MikkTSpace。镜像图块的副切线方向反了，glTF 用切线的第 4 个分量 $$w = \pm 1$$ 记录（第 6.4 节）。
14. UV 上的邻域在接缝处是错的，而三维里没有接缝。例子：在三维里画笔刷（跨接缝自然连续）；在三维表面上补洞（比 UV 上补洞在接缝附近误差小）；接缝两侧按三维对应关系平滑（第 7 节）。

</details>

## 12. 要点回顾

- **UV 是贴图和三维表面之间的对应**：每个三角形的每个角一对 UV；接缝处同一个三维顶点有多个 UV，glTF 里要拆分顶点。
- **失真用 Jacobian 的奇异值衡量**：$$\sigma_1/\sigma_2$$ 是角度失真，$$\sigma_1\sigma_2$$ 是面积比（texel 密度），$$\det J < 0$$ 是翻转。
- **弯曲的表面不能等距地展平**（高斯曲率）。展开永远是失真、接缝长度、图块数之间的权衡。
- **LSCM**：Cauchy-Riemann 方程的面积加权最小二乘，固定两点后解一个稀疏线性方程组。保角好，面积失真仍可能大。
- **生成的 mesh 带噪声、没有部件结构**，纯几何的区域生长会切得很碎（实验：6 块变 226 块）；PartUV、ArtUV 用学到的部件或接缝来切。
- **打包是二维装箱**；位图搜索比按包围盒的货架打包好得多。打包后每个图块只是做了一次相似变换。
- **烘焙的通用流程**：光栅化 UV → 三维点 → 查询来源 → 扩边。顶点色、点云、体素、图像、高模都适用，细节受来源密度限制。
- **法线贴图**让几百个面的低模表现出高模的起伏；笼子距离、切线空间（MikkTSpace）要处理好。
- **编辑贴图**：在三维里做，少重新采样，整数对齐，保留原始来源。

**易错点**

- 只留 padding 不扩边没有用，空隙里仍是背景色；扩边宽度要覆盖要用到的 mipmap 级别。
- 搬图块时偏移有小数部分就会插值、变模糊，而且反复搬会累积。
- xatlas 输出的 UV 是按宽和高分别归一化的，图集不是正方形时，算失真前要先乘回 $$W, H$$。
- 失真的面积比要先做全局归一化，否则整体缩放也会被当成失真。
- 一个图块可能整体被镜像，翻转要按图块内的多数方向来判断，而不是看 $$\det J$$ 的绝对符号。
- 法线贴图的切线计算方法要和渲染器一致（MikkTSpace），镜像的图块要记录副切线的符号。
