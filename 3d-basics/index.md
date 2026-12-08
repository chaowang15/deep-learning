---
date: 2026-11-30 01:27:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [3D, Math]
keywords: >-
  3D geometry, coordinate frame, right-handed, rigid transform, SE(3), SO(3), homogeneous coordinates, rotation matrix, orthogonal matrix, Euler angles, yaw pitch roll, intrinsic, extrinsic, gimbal lock, axis-angle, rotation vector, Rodrigues formula, exponential map, logarithm map, Lie algebra so(3), skew-symmetric matrix, quaternion, Hamilton product, unit quaternion, double cover, slerp, 6D rotation representation, Gram-Schmidt, SVD orthogonalization, continuity of rotation representations, pinhole camera, intrinsics, extrinsics, focal length, field of view, principal point, projection, camera-to-world, world-to-camera, OpenCV, OpenGL, Blender, COLMAP, camera rays, NeRF, 3D Gaussian Splatting, PyTorch.
summary: >-
  NeRF、3D Gaussian Splatting 这些三维方法的每一步都在做坐标变换：把世界坐标变到相机坐标，再投影到像素；或者反过来，从像素发出一条射线。本文讲清楚这些基础：坐标系、刚体变换和齐次坐标；旋转的五种表示（旋转矩阵、欧拉角、轴角、四元数、6D）各自的定义、特点、互相转换和插值，以及万向节锁和表示的连续性问题；针孔相机的内参、外参、投影和像素射线，以及 OpenCV 和 OpenGL 两种相机坐标约定。全部配 PyTorch 代码和数值检查，并用一个小实验复现“神经网络应该输出哪种旋转表示”。
layout: note
title: "三维基础：旋转、坐标变换与相机"
description: "3D geometry basics for NeRF and 3D Gaussian Splatting: coordinate frames, rigid transforms and homogeneous coordinates; rotation matrices, Euler angles and gimbal lock, axis-angle and the Rodrigues formula, quaternions, the 6D representation and continuity; slerp; the pinhole camera with intrinsics, extrinsics, projection and per-pixel rays, and OpenCV vs OpenGL conventions. PyTorch code with numerical checks and a CPU experiment comparing rotation representations as network outputs."
---

<style>
.g3-fig{margin:1.4em 0}
.g3-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.g3-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.g3-fig svg .sm{font-size:11px;fill:#667085}
.g3-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.g3-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.g3-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 三维基础：旋转、坐标变换与相机

三维视觉的方法，无论是用神经网络表示场景的 [NeRF](/deep-learning/nerf/)，还是用大量三维高斯表示场景的 [3D Gaussian Splatting](/deep-learning/3dgs/)，每一步都离不开几何：场景里的点在**世界坐标系**里，相机有自己的位置和朝向，一张照片上的每个像素对应空间里的一条射线；训练时要把三维的东西投影到二维图像上，和真实照片比较。这些操作反复用到同一组基础知识：**旋转怎样表示**、**坐标系之间怎样变换**、**相机怎样把三维点变成像素**。

这些知识本身不难，但细节很多，而且各个库的约定不同：四元数的实部放在前面还是后面，相机的 y 轴朝上还是朝下，矩阵表示“相机到世界”还是“世界到相机”。约定弄错了，代码不会报错，结果却是错的。本文把这些基础一次讲清楚：

- 坐标系、旋转矩阵和刚体变换，以及齐次坐标为什么能把旋转和平移写成一次矩阵乘法；
- 旋转的五种表示（旋转矩阵、欧拉角、轴角、四元数、6D）：每种怎样定义、有什么优缺点、怎样互相转换，什么时候用哪一种；
- 旋转的插值；
- 针孔相机模型：内参、外参、投影公式、从像素生成射线，以及 OpenCV 和 OpenGL 两种相机约定。

每个公式都配了 PyTorch 代码和数值检查。最后用一个约 4 分钟的 CPU 小实验，复现一个对深度学习很实用的结论：让神经网络预测旋转时，输出欧拉角或四元数会有很大的最坏情况误差，输出 6D 表示则没有这个问题。

## 参考资料

本文的几何部分主要参考 Szeliski 的教材 [[1]](#ref-1) 第 2 章，四元数的约定参考 Solà [[2]](#ref-2)，旋转表示的连续性和实验参考 Zhou 等人 [[3]](#ref-3)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 教材（坐标变换和相机）**：Richard Szeliski. *Computer Vision: Algorithms and Applications*, 2nd ed. 2022. 第 2.1 节（几何基元和变换）、第 2.1.4 节（三维旋转）、第 2.1.5 节（相机模型）。[作者主页可免费下载](https://szeliski.org/Book/)。
- <a id="ref-2"></a>**[2] 四元数**：Joan Solà. *Quaternion kinematics for the error-state Kalman filter*. 2017. [arXiv:1711.02508](https://arxiv.org/abs/1711.02508)。第 1–2 节系统整理了四元数的定义、Hamilton 和 JPL 两种约定以及和旋转矩阵、轴角的转换。
- <a id="ref-3"></a>**[3] 主论文（旋转表示的连续性）**：Yi Zhou, Connelly Barnes, Jingwan Lu, Jimei Yang, Hao Li. *On the Continuity of Rotation Representations in Neural Networks*. CVPR 2019. [arXiv:1812.07035](https://arxiv.org/abs/1812.07035)。提出 6D 表示，证明 4 维及以下的旋转表示都不连续。
- <a id="ref-4"></a>**[4] 9D + SVD**：Jake Levinson et al. *An Analysis of SVD for Deep Rotation Estimation*. NeurIPS 2020. [arXiv:2006.14616](https://arxiv.org/abs/2006.14616)。
- <a id="ref-5"></a>**[5] 四元数插值**：Ken Shoemake. *Animating Rotation with Quaternion Curves*. SIGGRAPH 1985. 提出 slerp。
- <a id="ref-6"></a>**[6] 李群入门**：Joan Solà, Jeremie Deray, Dinesh Atchuthan. *A micro Lie theory for state estimation in robotics*. 2018. [arXiv:1812.01537](https://arxiv.org/abs/1812.01537)。把旋转和刚体变换看成李群，讲指数映射和对数映射，篇幅短、例子多。
- <a id="ref-7"></a>**[7] 多视图几何经典教材**：Richard Hartley, Andrew Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. 2004. 第 6 章（相机模型）。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 三维里的几何问题；直接用欧拉角、混用约定会出什么错；本文的顺序 |
| [2](#2-符号约定) | 符号约定 | 列向量、右手系、四元数实部在前 |
| [3](#3-坐标系与刚体变换) | 坐标系与刚体变换 | 旋转矩阵的列是新坐标轴；齐次坐标把旋转加平移写成一次矩阵乘法；变换要写清“谁到谁” |
| [4](#4-旋转的五种表示) | 旋转的五种表示 | 欧拉角、轴角、四元数、旋转矩阵、6D 表示的定义、性质、转换和对比 |
| [5](#5-旋转的插值) | 旋转的插值 | 用四元数 slerp，转角随参数匀速变化 |
| [6](#6-相机模型) | 相机模型 | 内参、外参、投影、像素射线；OpenCV 和 OpenGL 约定 |
| [7](#7-三维场景的几种表示) | 三维场景的几种表示 | 本系列后面 NeRF、3D Gaussian Splatting 等文章的索引 |
| [8](#8-实验神经网络应该输出哪种旋转表示) | 实验 | 神经网络应该输出哪种旋转表示 |
| [9–11](#9-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **向量的点积和叉积**：点积 $$a \cdot b = \lVert a\rVert \lVert b\rVert \cos\theta$$，衡量两个向量的夹角（见[数学基础第 12.1 节](/deep-learning/math-foundation/#121-形状点积与余弦相似度)）；叉积 $$a \times b$$ 是一个同时垂直于 $$a$$ 和 $$b$$ 的向量，长度 $$\lVert a\rVert \lVert b\rVert \sin\theta$$，方向按右手定则（右手四指从 $$a$$ 弯向 $$b$$，拇指的方向）。
- **矩阵乘法、转置、行列式、逆、迹与 SVD**：线性代数课程的基本内容，矩阵的迹和奇异值分解见[数学基础第 12.2 节](/deep-learning/math-foundation/#122-迹)和[第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)。本文会反复用到一条：矩阵 $$A$$ 乘向量 $$x$$，结果是 $$A$$ 的各列以 $$x$$ 的分量为系数的线性组合，$$Ax = x_1 a_1 + x_2 a_2 + x_3 a_3$$。
- **PyTorch 的张量和批量运算**：代码里的函数都接受任意前导批量维度，例如 `(N, 3, 3)` 表示 N 个旋转矩阵。MLP 和训练循环见[神经网络基础第 3 节](/deep-learning/nn-basics/#3-mlp-与激活函数)和[第 14 节](/deep-learning/nn-basics/#14-一个完整的训练循环)。

## 1. 背景

本章先看三维视觉和生成里几何出现在哪里，再看最朴素的做法会出什么问题，最后说明本文的讲述顺序。

### 1.1 三维视觉里的几何问题

用一组照片重建一个三维场景，再从新的视角渲染出图像（新视角合成，novel view synthesis），是 NeRF 和 3D Gaussian Splatting 要解决的问题。整个流程里，几何出现在这些地方：

1. **相机的位置和朝向**：每张照片拍摄时，相机在哪里、朝哪个方向。这组数（相机的**外参**）通常由 COLMAP 这类软件从照片中估计出来，用一个旋转和一个平移表示。
2. **相机怎样成像**：焦距多长、图像中心在哪里（相机的**内参**）。有了内参和外参，就能把任意三维点投影到照片上，也能从照片上的任意像素反推出一条射线。
3. **场景本身的表示**：NeRF 沿每条射线采样三维点，查询网络；3D Gaussian Splatting 的每个高斯都有一个位置、一个**旋转**和三个方向上的大小，渲染时要投影到图像平面。
4. **优化**：相机参数、高斯的旋转都可能是要训练的参数。旋转该用什么数来表示，才能让梯度下降顺利工作，是一个实际问题（[第 8 节](#8-实验神经网络应该输出哪种旋转表示)）。

### 1.2 最朴素的做法会出什么问题

上面这些环节，反复要回答三个问题：**这个点在哪个坐标系里**，**物体怎么转**，**相机怎么把三维点投到图像上**。最朴素的做法是凭直觉写：旋转用最直观的三个角（欧拉角），点的坐标不特别标明属于哪个坐标系，相机的约定沿用手头某个库的习惯。这样写出来的代码常常能跑，但会在这些地方出错：

- **欧拉角**：三个角在 pitch $$= 90°$$ 时会丢掉一个自由度（万向节锁）；yaw 为 $$179.9°$$ 和 $$-179.9°$$ 的两个旋转只差 $$0.2°$$，参数却差了 $$359.8°$$。对优化和神经网络都很不友好。
- **混用约定**：四元数的实部放前面还是后面，相机的 y 轴朝上还是朝下，矩阵表示“相机到世界”还是“世界到相机”，各个库不同。约定弄错了，代码不会报错，结果却是错的。
- **旋转的插值和神经网络输出**：对两个旋转矩阵的元素直接做线性插值，结果一般不再是旋转矩阵；让网络直接输出欧拉角或四元数，则会在不连续点附近出现很大的最坏情况误差（[第 8 节](#8-实验神经网络应该输出哪种旋转表示)用实验量化）。

所以需要先把坐标系和变换的写法固定下来，再认真比较各种旋转表示，最后才是相机。

### 1.3 本文的顺序

本文按“坐标 → 旋转 → 相机”的顺序展开：

1. [第 2 节](#2-符号约定)固定符号和约定；[第 3 节](#3-坐标系与刚体变换)讲坐标系、旋转矩阵、刚体变换和齐次坐标，以及变换“谁到谁”的命名。
2. [第 4 节](#4-旋转的五种表示)讲旋转的五种表示（旋转矩阵、欧拉角、轴角、四元数、6D），每种的定义、优缺点和互相转换；[第 5 节](#5-旋转的插值)讲旋转的插值。
3. [第 6 节](#6-相机模型)讲针孔相机：内参、外参、投影、从像素生成射线，以及 OpenCV 和 OpenGL 的相机约定；[第 7 节](#7-三维场景的几种表示)简要列出几种三维场景表示。
4. [第 8 节](#8-实验神经网络应该输出哪种旋转表示)用一个小 CPU 实验验证：让神经网络预测旋转时，输出哪种表示更好。

读完应该能：写清楚任何一个变换的方向，在各种旋转表示之间正确转换，知道各自什么时候用，并从相机参数把三维点投影到像素、把像素变成射线。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$x \in \mathbb{R}^3$$ | 点或向量，**列向量** | `x`、`v` | `(..., 3)` |
| $$R \in \mathbb{R}^{3\times3}$$ | 旋转矩阵，作用方式是 $$x' = Rx$$ | `R` | `(..., 3, 3)` |
| $$t \in \mathbb{R}^3$$ | 平移 | `t` | `(..., 3)` |
| $$T = \begin{pmatrix} R & t \\ 0 & 1\end{pmatrix}$$ | $$4\times4$$ 刚体变换矩阵 | `T` | `(..., 4, 4)` |
| $$[v]_\times$$ | 向量 $$v$$ 的反对称矩阵，$$[v]_\times u = v \times u$$；$$N = [n]_\times$$ | `skew(v)` | `(..., 3, 3)` |
| $$n,\ \theta$$；$$r = \theta n$$ | 旋转轴（单位向量）和旋转角（弧度）；旋转向量 | `r` | `(..., 3)` |
| $$q = (w, x, y, z)$$ | 四元数，**实部在前**，Hamilton 乘法 | `q` | `(..., 4)` |
| $$(\psi, \vartheta, \phi)$$ | 欧拉角 yaw、pitch、roll，顺序 Z-Y-X | `e` | `(..., 3)` |
| $$K$$ | 相机内参矩阵 | `K` | `(3, 3)` |
| $$T_{\text{c2w}}$$、$$T_{\text{w2c}}$$ | 相机到世界、世界到相机的变换 | `c2w` | `(4, 4)` |

坐标系都是**右手系**。相机坐标系默认用 OpenCV 约定（x 向右、y 向下、z 向前），[第 6.5 节](#65-坐标约定opencv-和-opengl)讲它和 OpenGL 约定的转换。

## 3. 坐标系与刚体变换

刚体变换就是“转一下、再挪一下”：物体的形状和大小不变，只改变位置和朝向。本节讲怎样用矩阵表示它。

### 3.1 坐标系

三维空间里的一个**坐标系**由一个原点和三根互相垂直的单位长度坐标轴组成。**右手系**指：右手拇指指向 x 轴、食指指向 y 轴时，中指指向 z 轴；等价地，$$x \times y = z$$。三维视觉和机器人领域的库（OpenCV、COLMAP、PyTorch3D、ROS 等）和 OpenGL 都用右手系；游戏引擎和部分图形 API 则常用左手系，例如 Unity、Unreal Engine 和传统的 DirectX。本文只用右手系。

同一个点在不同坐标系里有不同的坐标。三维视觉里最常见的三个坐标系是：

- **世界坐标系**：整个场景共用的坐标系，原点和方向可以任意选定；
- **相机坐标系**：原点在相机的光心，z 轴沿相机的视线方向；
- **物体坐标系**（局部坐标系）：附着在一个物体上，物体移动时跟着一起动（角色骨骼动画里每个关节也有自己的局部坐标系，见[三维动画篇第 3.2 节](/deep-learning/3d-animation/#32-局部变换和全局变换)；表面贴图还会用到随顶点法线定义的切线空间，见[UV 和贴图篇第 6.4 节](/deep-learning/uv-texture/#64-切线空间)）。

“坐标变换”就是同一个点在两个坐标系之间换算坐标。

### 3.2 旋转矩阵

**旋转矩阵**是一个 $$3\times3$$ 的矩阵 $$R$$，满足

<span id="eq-1"></span>

$$
R^\top R = I,\qquad \det R = 1
\tag{1}
$$

第一个条件说明 $$R$$ 是**正交矩阵**：它的三列都是单位向量且两两垂直，所以 $$R$$ 不改变向量的长度和夹角。第二个条件排除了镜像（镜像也是正交矩阵，但行列式是 $$-1$$，会把右手系变成左手系）。满足这两个条件的全体矩阵记作 $$SO(3)$$（special orthogonal group，三维特殊正交群）。

**列的含义。** $$R$$ 乘 x 轴方向 $$e_1 = (1,0,0)^\top$$，得到的就是 $$R$$ 的第一列。所以 $$R$$ 的三列就是原来的 x、y、z 轴旋转之后的方向。这是理解旋转矩阵最有用的一句话：**看列就知道坐标轴转到了哪里**。[背景中的数值示例](#数值示例同一个旋转的五种写法)就是这样写出矩阵的。

**复合和逆。** 先做旋转 $$R_1$$ 再做 $$R_2$$，等价于一次旋转 $$R_2 R_1$$（列向量约定下，先做的写在右边）。逆旋转就是转置：$$R^{-1} = R^\top$$，由 [式 (1)](#eq-1) 直接得到，比一般的矩阵求逆便宜也更精确。注意旋转一般不能交换顺序：$$R_1 R_2 \ne R_2 R_1$$。拿一本书试试：先绕竖直轴转 90° 再绕水平轴转 90°，和反过来的顺序，书最后的朝向不同。

**自由度。** 9 个数要满足 [式 (1)](#eq-1) 的 6 个独立约束（三列各是单位长度，三对列互相垂直），剩下 $$9 - 6 = 3$$ 个自由度。所以三维旋转本质上由 3 个数决定，后面的欧拉角、轴角都是 3 个数；但 3 个数的表示都有各自的问题（[第 4 节](#4-旋转的五种表示)）。

### 3.3 刚体变换和齐次坐标

刚体变换先旋转再平移：

<span id="eq-2"></span>

$$
x' = R\,x + t
\tag{2}
$$

两个变换复合时，$$x'' = R_2(R_1 x + t_1) + t_2 = (R_2 R_1)x + (R_2 t_1 + t_2)$$，写起来很繁琐。**齐次坐标**（homogeneous coordinates）把三维点 $$x$$ 写成四维向量 $$\tilde x = (x, 1)^\top$$，于是旋转和平移可以合成一个 $$4\times4$$ 矩阵：

<span id="eq-3"></span>

$$
\begin{pmatrix} x' \\ 1 \end{pmatrix} =
\underbrace{\begin{pmatrix} R & t \\ 0^\top & 1 \end{pmatrix}}_{T}
\begin{pmatrix} x \\ 1 \end{pmatrix},
\qquad
T^{-1} = \begin{pmatrix} R^\top & -R^\top t \\ 0^\top & 1 \end{pmatrix}
\tag{3}
$$

好处是复合变换就是矩阵相乘 $$T_2 T_1$$，和旋转一样。逆变换按 [式 (3)](#eq-3) 右边直接写出：由 $$x' = Rx + t$$ 解出 $$x = R^\top x' - R^\top t$$。全体刚体变换记作 $$SE(3)$$（special Euclidean group）。

**点和方向的区别。** 齐次坐标的第四个分量为 1 表示**点**，为 0 表示**方向**（向量）。方向 $$(d, 0)^\top$$ 乘以 $$T$$ 得到 $$(Rd, 0)^\top$$：方向只受旋转影响，不受平移影响。这符合直觉：把一支箭平移一下，它指的方向不变。[第 6.4 节](#64-从像素到射线)生成射线时，射线的起点要做完整的变换，射线的方向只做旋转，正是这个原因。

<details class="callout" markdown="1">
<summary>推导与直觉：为什么齐次坐标能把“旋转 + 平移”和“透视除法”统一写成矩阵乘法？</summary>

在三维欧氏空间 $$\mathbb{R}^3$$ 里，**平移 $$x \mapsto x + t$$ 不是线性变换**（它不把原点映射到原点），因此不存在 $$3\times 3$$ 矩阵 $$A$$ 使得 $$Ax = x + t$$。齐次坐标做了两件事：

1. **升维把平移变成错切（shear）**：把 $$\mathbb{R}^3$$ 嵌进 $$\mathbb{R}^4$$ 中最后一个分量为 1 的超平面 $$\tilde x = (x, 1)^\top$$。在四维空间里，把前三维加上 $$t$$ 乘以第四维是一种**线性**错切，于是旋转加平移就能合成单个 $$4\times 4$$ 矩阵乘法，两次刚体变换的复合也自动变成矩阵连乘：

$$
\begin{aligned}
T_2 T_1 \begin{pmatrix} x \\ 1 \end{pmatrix}
&= \begin{pmatrix} R_2 & t_2 \\ 0^\top & 1 \end{pmatrix}
   \begin{pmatrix} R_1 & t_1 \\ 0^\top & 1 \end{pmatrix}
   \begin{pmatrix} x \\ 1 \end{pmatrix} \\
&= \begin{pmatrix} R_2 R_1 & R_2 t_1 + t_2 \\ 0^\top & 1 \end{pmatrix}
   \begin{pmatrix} x \\ 1 \end{pmatrix}
 = \begin{pmatrix} R_2(R_1 x + t_1) + t_2 \\ 1 \end{pmatrix}
\end{aligned}
$$

2. **用等价类推迟透视除法**：在射影空间里，齐次向量相差一个非零常数标量 $$\lambda$$ 表示同一个点，即 $$(\lambda x, \lambda y, \lambda z, \lambda)^\top \sim (x, y, z, 1)^\top$$，还原回欧氏坐标时只需除以最后一个分量。因此[第 6.3 节](#63-完整的投影)的针孔相机投影也可以先一路做线性矩阵乘法：

$$
\begin{aligned}
\begin{pmatrix} \tilde u \\ \tilde v \\ \tilde w \end{pmatrix}
&= K\,[\,R_{\text{w2c}} \mid t_{\text{w2c}}\,] \begin{pmatrix} x_w \\ 1 \end{pmatrix}
 = \begin{pmatrix} f_x x_c + c_x z_c \\ f_y y_c + c_y z_c \\ z_c \end{pmatrix}, \\
(u, v) &= \Big(\frac{\tilde u}{\tilde w},\ \frac{\tilde v}{\tilde w}\Big)
        = \Big(f_x\frac{x_c}{z_c} + c_x,\ f_y\frac{y_c}{z_c} + c_y\Big)
\end{aligned}
$$

所有旋转、平移、缩放、内参都留在同一个线性矩阵乘法链里，唯一非线性的“除以深度 $$z_c$$”被统一推迟到最后一步的去齐次化（perspective divide）。

</details>

```python
def make_transform(R, t):
    """4x4 齐次变换 [[R, t], [0, 1]]"""
    T = torch.zeros(*R.shape[:-2], 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, t, 1.0
    return T

def invert_transform(T):
    """式 (3)：[[R, t], [0, 1]]^-1 = [[R^T, -R^T t], [0, 1]]"""
    R, t = T[..., :3, :3], T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    return make_transform(Rt, -(Rt @ t[..., None])[..., 0])

def apply_transform(T, x):
    """x: (..., N, 3) 的一批点，逐点做 R x + t"""
    return x @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]
```

### 3.4 “谁到谁”：变换的命名

一个变换矩阵 $$T$$ 本身只是一组数，它表示什么，取决于你怎样解释它。最不容易出错的做法是给每个变换写清楚“从哪个坐标系到哪个坐标系”：$$T_{\text{w2c}}$$（world to camera）把一个点的**世界坐标**换算成它的**相机坐标**：$$x_c = T_{\text{w2c}}\,x_w$$。

这样命名之后，复合变换的下标可以像分数约分一样检查：$$T_{\text{a2c}} = T_{\text{b2c}}\,T_{\text{a2b}}$$，中间的 b 抵消。逆变换就是交换两端：$$T_{\text{c2w}} = T_{\text{w2c}}^{-1}$$。

$$T_{\text{c2w}}$$ 有一个很直观的解释。把相机原点 $$(0,0,0)$$ 和三根坐标轴代入，可以看出：$$T_{\text{c2w}}$$ 的平移 $$t$$ 就是**相机中心在世界坐标系里的位置**；旋转 $$R$$ 的三列就是**相机的三根坐标轴在世界坐标系里的方向**（[第 3.2 节](#32-旋转矩阵)“看列”）。所以 NeRF 等数据集通常直接给出 $$T_{\text{c2w}}$$，称为相机位姿（pose）。COLMAP 输出的则是 $$T_{\text{w2c}}$$，读数据时必须先弄清楚是哪一个。

<details class="callout" markdown="1">
<summary>推导：外参 w2c 与相机位姿 c2w 的互逆关系（为什么相机中心是 −Rᵀt？）</summary>

三维视觉里最容易写反的地方，就是把世界到相机（w2c）的外参 $$x_c = R\,x_w + t$$（即 $$R = R_{\text{w2c}},\ t = t_{\text{w2c}}$$）和相机到世界（c2w）的位姿混为一谈。把外参方程反解出 $$x_w$$：

$$
\begin{aligned}
x_c &= R\,x_w + t \\
R\,x_w &= x_c - t \\
x_w &= R^\top x_c - R^\top t
\end{aligned}
$$

这里利用了旋转矩阵的正交性 $$R^{-1} = R^\top$$（[式 (1)](#eq-1)）。写成 $$4\times 4$$ 齐次矩阵，立刻得到相机位姿 $$T_{\text{c2w}}$$ 与外参 $$T_{\text{w2c}}$$ 的互逆关系：

$$
\begin{aligned}
T_{\text{w2c}} &= \begin{pmatrix} R & t \\ 0^\top & 1 \end{pmatrix}, &
T_{\text{c2w}} &= T_{\text{w2c}}^{-1} = \begin{pmatrix} R^\top & -R^\top t \\ 0^\top & 1 \end{pmatrix}
\end{aligned}
$$

验证分块乘法：

$$
\begin{aligned}
T_{\text{c2w}}\,T_{\text{w2c}}
&= \begin{pmatrix} R^\top & -R^\top t \\ 0^\top & 1 \end{pmatrix}
   \begin{pmatrix} R & t \\ 0^\top & 1 \end{pmatrix}
 = \begin{pmatrix} R^\top R & R^\top t - R^\top t \\ 0^\top & 1 \end{pmatrix}
 = \begin{pmatrix} I & 0 \\ 0^\top & 1 \end{pmatrix}
\end{aligned}
$$

**为什么相机中心是 $$C = -R^\top t$$？** 相机光心在相机坐标系里的坐标是 $$x_c = 0$$。把它代入 $$x_w = R^\top x_c - R^\top t$$，立得光心的世界坐标 $$C = -R^\top t$$——它正是 $$T_{\text{c2w}}$$ 的平移列 $$t_{\text{c2w}}$$。反过来，若已知相机在世界中的朝向 $$R_{\text{c2w}}$$ 和位置 $$C$$，则外参为 $$R_{\text{w2c}} = R_{\text{c2w}}^\top$$、$$t_{\text{w2c}} = -R_{\text{w2c}}\,C$$（注意：$$t_{\text{w2c}}$$ 不是 $$-C$$，而是**世界原点在相机坐标系里的坐标**）。

</details>

> **易错点**
>
> 1. **行向量和列向量。** 本文用列向量，$$x' = Rx$$；有的代码（以及 [`apply_transform`](#33-刚体变换和齐次坐标) 里的批量写法）把点存成行，写成 $$x'^\top = x^\top R^\top$$。两者等价，但矩阵要转置，复合顺序也要反过来。
> 2. **$$T_{\text{c2w}}$$ 和 $$T_{\text{w2c}}$$ 混用。** 两者互为逆变换，形状完全一样，用错不会报错。检查办法：$$T_{\text{c2w}}$$ 的平移应该是相机中心，和场景的尺度、位置大致吻合。
> 3. **对方向做了平移。** 方向向量只能乘旋转部分。

## 4. 旋转的五种表示

旋转矩阵用 9 个数表示 3 个自由度，有冗余，也不方便直接看出“绕什么轴转了多少度”。本节介绍另外四种常用表示，每种都先讲它的定义和直观含义，再讲优缺点和用途。

### 4.1 欧拉角

**定义。** 欧拉角把一个旋转拆成依次绕三根坐标轴的旋转。绕单个坐标轴的旋转矩阵很简单，例如绕 z 轴转 $$\psi$$ 角：

$$
R_z(\psi) = \begin{pmatrix}\cos\psi & -\sin\psi & 0\\ \sin\psi & \cos\psi & 0\\ 0 & 0 & 1\end{pmatrix},\quad
R_y(\vartheta) = \begin{pmatrix}\cos\vartheta & 0 & \sin\vartheta\\ 0 & 1 & 0\\ -\sin\vartheta & 0 & \cos\vartheta\end{pmatrix},\quad
R_x(\phi) = \begin{pmatrix}1 & 0 & 0\\ 0 & \cos\phi & -\sin\phi\\ 0 & \sin\phi & \cos\phi\end{pmatrix}
$$

航空和机器人里最常用的是 **yaw-pitch-roll**（偏航、俯仰、横滚）：

<span id="eq-4"></span>

$$
R = R_z(\psi)\,R_y(\vartheta)\,R_x(\phi)
\tag{4}
$$

想象一架飞机：yaw 是机头在水平面内左右转，pitch 是机头上下抬，roll 是绕机身轴线侧倾。三个角都有直观的物理含义，这是欧拉角最大的优点，适合给人看、给人调。

**约定有很多种。** 三个轴的顺序可以是 ZYX、XYZ、ZXZ 等，一共 12 种；每种又分**内旋**（intrinsic，每次绕物体自己已经转过的轴转）和**外旋**（extrinsic，每次绕固定的世界轴转）。[式 (4)](#eq-4) 可以读成两种等价的方式：按内旋理解，是先绕 z 轴转 yaw、再绕新的 y 轴转 pitch、最后绕最新的 x 轴转 roll；按外旋理解，是先绕世界 x 轴转 roll、再绕世界 y 轴转 pitch、最后绕世界 z 轴转 yaw。同一组三个数，换一种约定就是另一个旋转。拿到一组欧拉角，第一件事是查清它的约定，例如 SciPy 的 `Rotation.from_euler` 用大写字母 `"ZYX"` 表示内旋、小写 `"zyx"` 表示外旋。

**从矩阵反解。** 把 [式 (4)](#eq-4) 乘开，第三行第一列是 $$-\sin\vartheta$$，于是

<span id="eq-5"></span>

$$
\vartheta = \arcsin(-R_{31}),\qquad \psi = \operatorname{atan2}(R_{21}, R_{11}),\qquad \phi = \operatorname{atan2}(R_{32}, R_{33})
\tag{5}
$$

（下标从 1 开始。）$$\operatorname{atan2}(y, x)$$ 是按 $$(x, y)$$ 所在象限给出 $$(-\pi, \pi]$$ 内角度的反正切。

**万向节锁。** 当 pitch $$\vartheta = 90°$$ 时，[式 (5)](#eq-5) 里的 $$R_{11}$$、$$R_{21}$$、$$R_{32}$$、$$R_{33}$$ 全是 0，yaw 和 roll 解不出来。原因可以直接算出来：$$R_y(90°)$$ 把 x 轴转到了 $$-z$$ 方向，所以“先绕 x 轴转 $$\phi$$、再做 $$R_y(90°)$$”等于“先做 $$R_y(90°)$$、再绕 $$-z$$ 轴转 $$\phi$$”：

$$
\begin{aligned}
R_y(90°)\,R_x(\phi) &= R_z(-\phi)\,R_y(90°), \\
R = R_z(\psi)\,R_y(90°)\,R_x(\phi)
  &= R_z(\psi)\,R_z(-\phi)\,R_y(90°)
   = R_z(\psi - \phi)\,R_y(90°)
\end{aligned}
$$

旋转只依赖 $$\psi - \phi$$：yaw 和 roll 变成了绕同一根轴的旋转，三个自由度少了一个。这就是**万向节锁**（gimbal lock）。名字来自机械陀螺仪的万向节：三个环中的两个转到同一平面后，就失去了一个方向的转动能力。`geom3d_checks.py` 的检查：$$(30°, 90°, 10°)$$ 和 $$(40°, 90°, 20°)$$ 得到的矩阵差 $$5.6\times10^{-17}$$，完全相同。

万向节锁不只发生在恰好 90°：在 90° 附近，旋转的一个微小变化可能对应 yaw 和 roll 的很大变化，数值上很不稳定。另一个问题是角度的周期性：yaw 为 $$179.9°$$ 和 $$-179.9°$$ 的两个旋转只差 $$0.2°$$，参数却差了 $$359.8°$$。这两个问题都会给优化和神经网络带来麻烦（[第 4.4 节](#44-6d-表示和表示的连续性)、[第 8 节](#8-实验神经网络应该输出哪种旋转表示)）。

```python
def euler_to_matrix(e):
    """e = (yaw, pitch, roll)，式 (4)：R = Rz(yaw) Ry(pitch) Rx(roll)"""
    yaw, pitch, roll = e.unbind(-1)
    return _rz(yaw) @ _ry(pitch) @ _rx(roll)

def matrix_to_euler(R):
    """式 (5)；pitch = ±90° 时 yaw 和 roll 不唯一，约定 roll = 0"""
    pitch = torch.asin((-R[..., 2, 0]).clamp(-1.0, 1.0))
    lock = R[..., 2, 0].abs() > 1 - 1e-9
    yaw = torch.where(lock, torch.atan2(-R[..., 0, 1], R[..., 1, 1]),
                      torch.atan2(R[..., 1, 0], R[..., 0, 0]))
    roll = torch.where(lock, torch.zeros_like(pitch), torch.atan2(R[..., 2, 1], R[..., 2, 2]))
    return torch.stack([yaw, pitch, roll], -1)
```

下面的交互图用三个嵌套的环演示 [式 (4)](#eq-4) 的内旋读法：外环绕世界 z 轴转 yaw，中环挂在外环上、绕外环的 y 轴转 pitch，内环挂在中环上、绕中环的 x 轴转 roll，飞机固定在内环上，所以飞机的姿态正好是 $$R_z(\psi)R_y(\vartheta)R_x(\phi)$$。把 pitch 拖到 ±90°，可以看到中环和外环转到同一个平面，内环和外环的转轴重合。

<figure class="viz-figure">
<div class="viz" data-viz="rotation" data-mode="gimbal"><p class="viz-fallback">这里是一个演示欧拉角和万向节锁的三维交互图，需要启用 JavaScript 和 WebGL 才能显示。</p></div>
<figcaption>万向节和欧拉角：三个滑块分别控制 yaw ψ（蓝色外环）、pitch θ（绿色中环）、roll φ（红色内环），虚线是各个环的转轴；拖动画面可以旋转视角。“演示万向节锁”把 θ 转到 90°，再分别转 ψ 和 φ：两者让飞机绕同一根轴转动。下方实时显示对应的旋转矩阵和四元数。</figcaption>
</figure>

### 4.2 轴角与旋转向量

**定义。** 任何一个三维旋转都可以看成“绕某一根固定轴 $$n$$ 转了某个角度 $$\theta$$”（欧拉旋转定理）。所以旋转可以用一根单位轴 $$n$$ 和一个角 $$\theta$$ 表示，称为**轴角**（axis-angle）。把两者乘在一起得到一个三维向量 $$r = \theta n$$，称为**旋转向量**：方向是旋转轴，长度是旋转角。旋转向量正好 3 个数，没有约束，零向量表示不转。

**Rodrigues 公式：怎样用轴角旋转一个向量。** 把向量 $$v$$ 分成平行于轴的部分和垂直于轴的部分：

$$
v = \underbrace{(n \cdot v)\,n}_{v_\parallel} + \underbrace{v - (n \cdot v)\,n}_{v_\perp}
$$

绕 $$n$$ 旋转时，$$v_\parallel$$ 不动；$$v_\perp$$ 在垂直于 $$n$$ 的平面内转 $$\theta$$ 角。这个平面里有两根互相垂直、长度相同的向量：$$v_\perp$$ 和 $$n \times v$$（它是 $$v_\perp$$ 绕 $$n$$ 转 90° 的结果）。所以转 $$\theta$$ 之后是 $$\cos\theta\, v_\perp + \sin\theta\,(n\times v)$$。合起来：

<span id="eq-6"></span>

$$
v' = v\cos\theta + (n \times v)\sin\theta + n\,(n\cdot v)(1-\cos\theta)
\tag{6}
$$

这就是 **Rodrigues 公式**。写成矩阵：引入反对称矩阵 $$N = [n]_\times$$，满足 $$Nv = n \times v$$：

$$
[n]_\times = \begin{pmatrix} 0 & -n_z & n_y \\ n_z & 0 & -n_x \\ -n_y & n_x & 0 \end{pmatrix}
$$

可以验证 $$N^2 v = n \times (n \times v) = n(n\cdot v) - v$$，代入 [式 (6)](#eq-6) 得到

<span id="eq-7"></span>

$$
R = I + \sin\theta\, N + (1 - \cos\theta)\, N^2
\tag{7}
$$

**指数映射。** [式 (7)](#eq-7) 还有一个更深的含义：它就是矩阵指数 $$\exp(\theta N) = I + \theta N + \frac{(\theta N)^2}{2!} + \cdots$$。因为 $$N^3 = -N$$，级数里的奇数次项合成 $$\sin\theta\,N$$，偶数次项合成 $$(1-\cos\theta)N^2$$。所以

<span id="eq-8"></span>

$$
R = \exp\big([r]_\times\big),\qquad r = \theta n
\tag{8}
$$

<details class="callout" markdown="1">
<summary>推导：为什么 Rodrigues 公式恰好是矩阵指数 exp(θN)？</summary>

对任意向量 $$v$$，利用单位轴 $$n$$ 的性质 $$n\cdot n = 1$$ 与 $$n \times n = 0$$，先算 $$N^2$$ 和 $$N^3$$：

$$
\begin{aligned}
N^2 v &= n \times (n \times v) = (n\cdot v)\,n - (n\cdot n)\,v = (n\cdot v)\,n - v, \\
N^3 v &= n \times \big((n\cdot v)\,n - v\big) = -n \times v = -Nv
\end{aligned}
$$

因此 $$N^3 = -N$$，继而有 $$N^4 = -N^2$$、$$N^5 = N$$、$$N^6 = N^2$$，高次幂按周期 4 循环。代入矩阵指数的泰勒级数并按奇偶次分组：

$$
\begin{aligned}
\exp(\theta N)
&= I + \sum_{k=0}^{\infty} \frac{\theta^{2k+1}}{(2k+1)!} N^{2k+1} + \sum_{k=1}^{\infty} \frac{\theta^{2k}}{(2k)!} N^{2k} \\
&= I + \Big(\theta - \frac{\theta^3}{3!} + \frac{\theta^5}{5!} - \cdots\Big) N
     + \Big(\frac{\theta^2}{2!} - \frac{\theta^4}{4!} + \frac{\theta^6}{6!} - \cdots\Big) N^2 \\
&= I + \sin\theta\, N + (1 - \cos\theta)\, N^2
\end{aligned}
$$

这正是 Rodrigues 公式 [式 (7)](#eq-7)。几何上，$$\exp(\theta N)$$ 把绕 $$n$$ 轴做无穷小旋转 $$\frac{\theta}{m} N$$ 连续复合 $$m \to \infty$$ 次的结果直接闭式求和了。

</details>

这个关系把旋转向量（一个普通的三维向量，可以随便加减）和旋转矩阵（必须满足 [式 (1)](#eq-1) 的约束）联系起来。从矩阵回到旋转向量叫**对数映射** $$r = \log(R)$$。在优化里这非常有用：想微调一个旋转 $$R$$ 时，不直接改 $$R$$ 的 9 个数（改完就不再是旋转矩阵），而是优化一个小的旋转向量 $$\delta$$，令 $$R \leftarrow \exp([\delta]_\times)\,R$$，结果永远是合法的旋转。很多需要同时优化相机位姿的 NeRF 变体就是这样做的。这一套背后是李群和李代数的理论，Solà 等人的入门文章 [[6]](#ref-6) 讲得很清楚。$$\delta$$ 很小时 $$\exp([\delta]_\times) \approx I + [\delta]_\times$$，这是“小旋转近似”。

**优缺点。** 轴角的含义直观（“绕这根轴转这么多”），旋转向量没有约束，适合做优化变量。缺点在 $$\theta = 180°$$ 附近：绕 $$n$$ 转 180° 和绕 $$-n$$ 转 180° 是同一个旋转，旋转向量 $$\pi n$$ 和 $$-\pi n$$ 却相距 $$2\pi$$。和欧拉角的周期性一样，这是一个不连续点。另外 $$\theta = 0$$ 时轴的方向没有定义，代码里要单独处理 $$\sin\theta/\theta$$ 这类表达式。

```python
def skew(v):
    """[v]_x，满足 skew(v) @ u == cross(v, u)"""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape[:-1], 3, 3)

def axis_angle_to_matrix(r):
    """式 (7)–(8)，r = θ n。θ 很小时用泰勒展开，避免 sin(θ)/θ 的 0/0"""
    theta = r.norm(dim=-1, keepdim=True)[..., None]
    S = skew(r)                                        # = θ N，所以下面的系数都除以 θ 的幂
    small = theta < 1e-6
    t = torch.where(small, torch.ones_like(theta), theta)
    a = torch.where(small, 1 - theta ** 2 / 6, torch.sin(t) / t)
    b = torch.where(small, 0.5 - theta ** 2 / 24, (1 - torch.cos(t)) / t ** 2)
    I = torch.eye(3, dtype=r.dtype, device=r.device).expand(S.shape)
    return I + a * S + b * (S @ S)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–5 行（`skew` 构造反对称矩阵）**：沿最后一维拆出 `x, y, z`，按 $$[v]_\times$$ 的 9 个元素顺序堆叠后 `reshape` 成 `(..., 3, 3)`，支持任意前导批量维度。
- **第 8–9 行（模长与未归一化反对称矩阵）**：`theta` 形状为 `(..., 1, 1)`，便于和 `(..., 3, 3)` 矩阵广播；`S = skew(r) = θ N`，这样就不用先算 $$n = r/\theta$$，避免 $$\theta = 0$$ 时在除法处就产生 `NaN`。
- **第 10–13 行（小角度泰勒展开与安全分母）**：由于 `S = θ N`，[式 (7)](#eq-7) 改写为 $$I + \frac{\sin\theta}{\theta} S + \frac{1-\cos\theta}{\theta^2} S^2$$。先用 `t = torch.where(small, 1, theta)` 替换掉分母里的 0，保证 `torch.where` 的**另一条分支也不会在反向传播时算出 `0/0` 的 `NaN` 梯度**；$$\theta < 10^{-6}$$ 时分别用 $$\sin\theta/\theta \approx 1 - \theta^2/6$$ 与 $$(1-\cos\theta)/\theta^2 \approx \frac{1}{2} - \theta^2/24$$ 替代。
- **第 14–15 行（合成旋转矩阵）**：广播单位阵 `I`，按 Rodrigues 公式返回 $$I + a S + b S^2$$。

</details>

检查：对 1000 个随机旋转向量，[式 (7)](#eq-7) 和 `torch.linalg.matrix_exp(skew(r))` 的最大差 $$2.8\times10^{-15}$$。对数映射在 180° 附近最容易出错，代码里先转成四元数再取角度（[第 4.3 节](#43-四元数)），在 $$\theta = \pi - 10^{-7}$$ 时往返误差仍是 $$8.9\times10^{-16}$$。

### 4.3 四元数

**是什么。** 四元数是复数的推广：一个实部加三个虚部，$$q = w + xi + yj + zk$$，三个虚数单位满足 $$i^2 = j^2 = k^2 = ijk = -1$$。通常写成 $$q = (w, v)$$，$$w$$ 是实部（标量），$$v = (x, y, z)$$ 是虚部（向量）。两个四元数的乘法（Hamilton 乘积）是

<span id="eq-9"></span>

$$
p\,q = \big(p_w q_w - p_v \cdot q_v,\;\; p_w q_v + q_w p_v + p_v \times q_v\big)
\tag{9}
$$

注意叉积项：四元数乘法不能交换顺序，和旋转一样。四元数 $$q$$ 的共轭是 $$q^* = (w, -v)$$，长度 $$\lVert q\rVert = \sqrt{w^2+x^2+y^2+z^2}$$。

**怎样表示旋转。** 绕单位轴 $$n$$ 转 $$\theta$$ 的旋转对应**单位四元数**

<span id="eq-10"></span>

$$
q = \Big(\cos\frac{\theta}{2},\ \sin\frac{\theta}{2}\, n\Big),\qquad
(0, v') = q\,(0, v)\,q^*
\tag{10}
$$

把向量 $$v$$ 看成实部为 0 的四元数，左乘 $$q$$、右乘 $$q^*$$，结果的虚部就是旋转后的向量。用 [式 (9)](#eq-9) 把右边展开，得到的正是 Rodrigues 公式 [式 (6)](#eq-6)。为什么是**半角** $$\theta/2$$：$$q$$ 在式子里出现了两次（左边一次，右边一次），每次贡献一半的旋转。

**双重覆盖。** [式 (10)](#eq-10) 里 $$q$$ 出现两次，所以 $$q$$ 和 $$-q$$ 给出同一个旋转：$$(-q)(0,v)(-q)^* = q(0,v)q^*$$。也可以从轴角看：$$-q = (\cos\frac{\theta + 2\pi}{2}, \sin\frac{\theta+2\pi}{2} n)$$，即多转了 360°。单位四元数构成四维空间里的单位球面 $$S^3$$，球面上每一对对径点对应一个旋转，这叫**双重覆盖**（double cover）。实际代码常约定 $$w \ge 0$$ 来选其中一个，但这个选择本身在 $$w = 0$$（旋转 180°）处不连续：`geom3d_checks.py` 里两个只差 $$0.11°$$ 的旋转，取 $$w \ge 0$$ 后的四元数分别是 $$(0.0005, 0, 0, 1)$$ 和 $$(0.0005, 0, 0, -1)$$。

**和旋转矩阵互相转换。** 展开 [式 (10)](#eq-10) 得到

<span id="eq-11"></span>

$$
R(q) = \begin{pmatrix}
1-2(y^2+z^2) & 2(xy - wz) & 2(xz + wy)\\
2(xy + wz) & 1-2(x^2+z^2) & 2(yz - wx)\\
2(xz - wy) & 2(yz + wx) & 1-2(x^2+y^2)
\end{pmatrix}
\tag{11}
$$

反过来从 $$R$$ 求 $$q$$：由 [式 (11)](#eq-11) 的迹 $$R_{11}+R_{22}+R_{33} = 4w^2 - 1$$ 可以求出 $$w$$，再用非对角元素之差求 $$x, y, z$$，例如 $$R_{32} - R_{23} = 4wx$$。但 $$w$$ 接近 0（转角接近 180°）时这样做会除以一个很小的数。稳定的做法（Shepperd 方法）是先算出 $$4w^2, 4x^2, 4y^2, 4z^2$$ 四个值，选最大的那个分量作分母。

```python
def quat_to_matrix(q):
    """式 (11)。先归一化，所以网络直接输出的任意 4 维向量也能用"""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(*q.shape[:-1], 3, 3)
```

`matrix_to_quat`（Shepperd 方法）和 `quat_mul`、`quat_rotate` 见 `rotations.py`。检查结果：$$q(0,v)q^*$$ 和 $$Rv$$ 相差 $$1.8\times10^{-15}$$；$$R(q_1 q_2)$$ 和 $$R(q_1)R(q_2)$$ 相差 $$1.0\times10^{-15}$$，说明四元数乘法对应旋转的复合；$$R(q)$$ 和 $$R(-q)$$ 完全相同。

**优缺点。** 四元数只用 4 个数、一个约束（单位长度），没有万向节锁，复合旋转只要一次 [式 (9)](#eq-9) 的乘法，归一化也只是除以长度（旋转矩阵要做正交化），插值很方便（[第 5 节](#5-旋转的插值)）。所以图形学、机器人和游戏引擎内部普遍用四元数存储旋转（骨骼蒙皮里还会把四元数推广到同时表示旋转和平移的对偶四元数，见[三维动画篇第 6.3 节](/deep-learning/3d-animation/#63-对偶四元数)）。3D Gaussian Splatting 也是用四元数存每个高斯的旋转（见[3DGS 篇第 3.2 节](/deep-learning/3dgs/#32-协方差旋转和缩放)）：优化时直接对 4 个数做梯度下降，用之前除以长度。缺点是不直观，以及双重覆盖带来的符号问题。

> **易错点**
>
> 1. **分量顺序。** 本文、PyTorch3D 和 3D Gaussian Splatting 的代码用 $$(w, x, y, z)$$；SciPy 的 `Rotation.as_quat()`、ROS 和 Eigen 的内部存储用 $$(x, y, z, w)$$。顺序错了，结果是另一个完全不同的旋转。
> 2. **Hamilton 和 JPL 约定。** 航天领域常用的 JPL 约定规定 $$ijk = +1$$，乘法顺序相反 [[2]](#ref-2)。读论文和代码时要确认。
> 3. **比较两个四元数是否相同**，要考虑 $$q$$ 和 $$-q$$：用 $$\lvert q_1 \cdot q_2\rvert \approx 1$$，而不是 $$q_1 \approx q_2$$。

#### 最小例子：用三种方式旋转同一个向量

用三种方式旋转同一个向量：旋转矩阵、轴角公式（[第 4.2 节](#42-轴角与旋转向量)）、四元数（[第 4.3 节](#43-四元数)），结果相同：

```python
import math, torch

v = torch.tensor([1.0, 2.0, 3.0])
n, theta = torch.tensor([0.0, 0.0, 1.0]), math.pi / 2           # 绕 z 轴转 90°

R = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
print(R @ v)                                                     # [-2, 1, 3]

# Rodrigues 公式：v' = v cosθ + (n × v) sinθ + n (n·v)(1 − cosθ)
c, s = math.cos(theta), math.sin(theta)
print(v * c + torch.cross(n, v, dim=0) * s + n * (n @ v) * (1 - c))   # [-2, 1, 3]

# 四元数：q = (cos θ/2, sin θ/2 · n)，v' = q (0, v) q*
def qmul(p, q):
    pw, pv, qw, qv = p[0], p[1:], q[0], q[1:]
    w = (pw * qw - pv @ qv).view(1)
    v = pw * qv + qw * pv + torch.cross(pv, qv, dim=0)
    return torch.cat([w, v])
q = torch.cat([torch.tensor([math.cos(theta / 2)]), math.sin(theta / 2) * n])
q_conj = q * torch.tensor([1., -1., -1., -1.])
print(qmul(qmul(q, torch.cat([torch.zeros(1), v])), q_conj)[1:])  # [-2, 1, 3]
```

完整的批量实现（含各种表示之间的转换）在 `code/geom3d/rotations.py`。

### 4.4 6D 表示和表示的连续性

前面三种紧凑表示（欧拉角、轴角、四元数）都有某个“不连续点”：欧拉角在 yaw $$= \pm180°$$ 和万向节锁处，旋转向量在 $$\theta = 180°$$ 处，四元数在选择符号时的 $$w = 0$$ 处。这对人工计算问题不大，对神经网络却是个大问题。

**问题是什么。** 假设要训练一个网络，从一张图片（或一个点云）预测物体的旋转。网络是一个连续函数：输入稍微变一点，输出也只稍微变一点。物体的姿态连续变化时，旋转本身也连续变化；但如果训练目标是欧拉角，目标值会在 $$\pm180°$$ 处突然跳变 $$360°$$。网络要拟合一个有跳变的函数，在跳变附近必然出现很大的误差。下图把一个绕固定轴连续转一整圈的旋转，换成各种表示画出来：欧拉角和四元数都在 180° 处跳变，6D 表示是连续的。

<figure class="g3-fig">
<img src="/deep-learning/assets/3d-basics/continuity.png" alt="同一个连续旋转在欧拉角、四元数和 6D 表示下的数值">
<figcaption>绕轴 (0.3, 0.2, 1) 从 0° 连续转到 360°。左：欧拉角的 yaw 在 180° 处从 +180° 跳到 −180°；中：取 w ≥ 0 的四元数在 180° 处 x、y、z 同时变号；右：6D 表示（旋转矩阵的前两列）的 6 个分量都连续。</figcaption>
</figure>

**Zhou 等人的结论 [[3]](#ref-3)。** 他们把“表示”定义为从旋转到一组实数的映射，并证明：**三维旋转在 4 维及以下的欧氏空间里不存在连续的表示**。所以欧拉角（3 维）、轴角（3 维）、四元数（4 维）的不连续都不是选法不好，而是维数不够造成的，无法通过换一种约定避免。（直观理解：$$SO(3)$$ 是一个“首尾相接”的空间，绕一根轴转一整圈又回到起点，要把它连续地铺进 $$\mathbb{R}^3$$ 或 $$\mathbb{R}^4$$ 而不撕开是做不到的。）

**6D 表示。** 维数够高就有连续表示。最简单的是直接用旋转矩阵 $$R$$ 本身（9 维），它当然是连续的。Zhou 等人进一步指出只需要前两列：第三列可以由 $$r_3 = r_1 \times r_2$$ 算出。所以**6D 表示**就是 $$R$$ 的前两列 $$(r_1, r_2)$$。

反过来，网络输出任意两个三维向量 $$a_1, a_2$$（不一定正交、不一定单位长度），用 **Gram-Schmidt 正交化**变回旋转矩阵：

<span id="eq-12"></span>

$$
\begin{aligned}
b_1 &= \frac{a_1}{\lVert a_1\rVert}, &
b_2 &= \frac{a_2 - (b_1\cdot a_2)\,b_1}{\lVert a_2 - (b_1\cdot a_2)\,b_1\rVert}, \\
b_3 &= b_1 \times b_2, &
R   &= [\,b_1\ b_2\ b_3\,]
\end{aligned}
\tag{12}
$$

第一步把 $$a_1$$ 归一化，第二步从 $$a_2$$ 中去掉沿 $$b_1$$ 的分量再归一化，第三步用叉积得到第三根轴（保证右手系，行列式为 1）。从旋转得到 6D 是取两列，显然连续；从 6D 回到旋转的 [式 (12)](#eq-12) 也是连续的（只要 $$a_1$$、$$a_2$$ 不平行）。

**9D + SVD。** 另一种连续表示是让网络输出一个任意的 $$3\times3$$ 矩阵 $$M$$，再找离它最近的旋转矩阵：对 $$M$$ 做奇异值分解（见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)） $$M = U\Sigma V^\top$$，取 $$R = U\,\mathrm{diag}(1, 1, \det(UV^\top))\,V^\top$$。Levinson 等人 [[4]](#ref-4) 分析认为它比 Gram-Schmidt 对各个分量更“公平”（Gram-Schmidt 里第一列的地位特殊），效果略好。

```python
def rot6d_to_matrix(x):
    """式 (12)：两个三维向量做 Gram-Schmidt，得到旋转矩阵的三列"""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], -1)          # 按列堆叠

def matrix_to_rot6d(R):
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)
```

6D 表示的缺点是不紧凑、不直观，也不适合插值。它的用途很明确：**当旋转是神经网络的输出时**，用 6D（或 9D + SVD）。人体姿态估计（SMPL 关节旋转，SMPL 的结构见[三维动画篇第 8.3 节](/deep-learning/3d-animation/#83-smpl把它们串成一个可微的人体模型)）、物体位姿估计等任务现在普遍这样做。[第 8 节](#8-实验神经网络应该输出哪种旋转表示)的实验会定量地看到差别。

### 4.5 对比和选择

| 表示 | 数的个数 | 约束 | 连续 | 复合 | 插值 | 主要用途 |
|---|---|---|---|---|---|---|
| 旋转矩阵 | 9 | 正交、行列式 1 | 是 | 矩阵乘法 | 不方便 | 计算：变换点、投影、复合 |
| 欧拉角 | 3 | 无 | 否（万向节锁、角度周期） | 不方便 | 不方便 | 给人看和调：相机云台、飞行器姿态 |
| 轴角 / 旋转向量 | 3 | 无 | 否（180° 处） | 不方便 | 小角度时可以 | 优化变量（配合指数映射） |
| 四元数 | 4 | 单位长度 | 否（双重覆盖） | 四元数乘法 | slerp | 存储和插值：图形学、动画、3DGS |
| 6D / 9D | 6 / 9 | 无 | 是 | 先转成矩阵 | 不方便 | 神经网络的输出 |

实际系统里通常是混合使用：内部用四元数或旋转矩阵存储和计算，优化时用旋转向量做增量，网络输出用 6D，给人看时转成欧拉角。这就需要各种表示之间的转换都准确。对 10000 个均匀随机的旋转做“矩阵 → 某种表示 → 矩阵”的往返，`geom3d_checks.py` 的最大误差：

| 表示 | 往返最大误差 |
|---|---|
| 四元数 | $$1.1\times10^{-15}$$ |
| 轴角 | $$1.3\times10^{-15}$$ |
| 欧拉角 | $$1.9\times10^{-14}$$ |
| 6D | $$1.0\times10^{-15}$$ |
| 9D + SVD | $$1.7\times10^{-15}$$ |

欧拉角的误差大一个数量级，来自万向节锁附近的数值不稳定。

**均匀随机旋转怎样生成。** 上面的检查和[第 8 节](#8-实验神经网络应该输出哪种旋转表示)的实验都需要“在所有旋转中均匀地随机取一个”。随机取三个欧拉角并不均匀（会在万向节锁附近过于集中）。简单正确的做法是：从四维标准高斯采样一个向量并归一化，得到 $$S^3$$ 上均匀分布的单位四元数，再转成矩阵。

```python
def random_rotation(n, generator=None, dtype=torch.float64):
    q = torch.randn(n, 4, generator=generator, dtype=dtype)
    return quat_to_matrix(F.normalize(q, dim=-1))
```

#### 数值示例：同一个旋转的五种写法

把物体绕 z 轴逆时针转 90°（从 z 轴正方向往下看是逆时针）。这个旋转把 x 轴方向 $$(1, 0, 0)$$ 转到 y 轴方向 $$(0, 1, 0)$$，把 y 轴方向转到 $$(-1, 0, 0)$$，z 轴不动。下面是它在五种表示下的样子，上面各小节逐一解释过：

| 表示 | 数值 | 几个数 |
|---|---|---|
| 旋转矩阵 $$R$$ | 三列分别是 x、y、z 轴转到的位置：$$\begin{pmatrix}0 & -1 & 0\\ 1 & 0 & 0\\ 0 & 0 & 1\end{pmatrix}$$ | 9 |
| 欧拉角（yaw, pitch, roll） | $$(90°, 0°, 0°)$$ | 3 |
| 轴角 / 旋转向量 | 轴 $$(0, 0, 1)$$，角 $$\pi/2$$；旋转向量 $$(0, 0, 1.571)$$ | 3 |
| 四元数 $$(w, x, y, z)$$ | $$(\cos 45°, 0, 0, \sin 45°) = (0.707, 0, 0, 0.707)$$ | 4 |
| 6D | $$R$$ 的前两列：$$(0, 1, 0,\ -1, 0, 0)$$ | 6 |

验证一下：$$R$$ 乘 $$(1, 0, 0)^\top$$ 得到 $$R$$ 的第一列 $$(0, 1, 0)^\top$$，正是 y 轴方向。

## 5. 旋转的插值

动画里要在两个关键帧的朝向之间平滑过渡，相机路径要在两个位姿之间插值。最直接的想法是对旋转矩阵做线性插值 $$(1-t)R_a + tR_b$$，但结果不是旋转矩阵：$$R_a = I$$、$$R_b$$ 为绕 z 轴转 160° 时，两者的平均值行列式只有 0.03，几乎把物体压扁了（线性混合蒙皮里的“糖纸扭曲”和弯曲塌陷正是这个原因，见[三维动画篇第 6.2 节](/deep-learning/3d-animation/#62-原因旋转矩阵的线性组合不是旋转)）。对欧拉角做线性插值也不对，会受约定和周期性影响，走的路径也不是最短的。

**slerp。** 单位四元数在四维单位球面上，两个旋转之间最自然的插值是沿球面上的大圆弧匀速走过去，这就是**球面线性插值**（spherical linear interpolation，slerp）[[5]](#ref-5)：

<span id="eq-13"></span>

$$
\operatorname{slerp}(q_0, q_1, t) = \frac{\sin\big((1-t)\Omega\big)}{\sin\Omega}\,q_0 + \frac{\sin(t\Omega)}{\sin\Omega}\,q_1,\qquad
\cos\Omega = q_0 \cdot q_1
\tag{13}
$$

$$\Omega$$ 是两个四元数在四维空间里的夹角，等于两个旋转之间相对转角的一半。slerp 的结果始终是单位四元数，而且旋转角随 $$t$$ **匀速**变化。检查：从不转插值到转 160°，$$t = 0, 0.25, 0.5, 0.75, 1$$ 时的转角正好是 $$0°, 40°, 80°, 120°, 160°$$。

实现时有两个细节。第一，由于双重覆盖，若 $$q_0 \cdot q_1 < 0$$，要先把 $$q_1$$ 换成 $$-q_1$$，否则会绕远路转过大于 180° 的角度。第二，两个四元数非常接近时 $$\sin\Omega \approx 0$$，改用线性插值再归一化（nlerp）。

```python
def slerp(q0, q1, t):
    t = torch.as_tensor(t, dtype=q0.dtype)[..., None]
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)                  # 走短的那条弧
    dot = dot.abs().clamp(max=1.0)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    lin = so < 1e-6                                     # 两者几乎相同：退化为线性插值
    a = torch.where(lin, 1 - t, torch.sin((1 - t) * omega) / so.clamp_min(1e-12))
    b = torch.where(lin, t, torch.sin(t * omega) / so.clamp_min(1e-12))
    return F.normalize(a * q0 + b * q1, dim=-1)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–3 行（批量对齐与点积）**：把插值参数 `t` 扩成 `(..., 1)` 以便与 `(..., 4)` 四元数广播；`dot` 计算 $$q_0 \cdot q_1 = \cos\Omega$$。
- **第 4–5 行（双重覆盖取短弧与数值截断）**：若 `dot < 0`，说明两四元数夹角大于 90°（对应转角大于 180°），把 `q1` 取反改走对径点的短弧；随后取绝对值并用 `clamp(max=1.0)` 防止浮点误差出现 `1.0000001` 导致 `acos` 返回 `NaN`。
- **第 6–10 行（退化分支与安全除法）**：当 $$\sin\Omega < 10^{-6}$$（两个旋转几乎重合）时，直接切到线性权重 `1 - t` 与 `t`；分母写成 `so.clamp_min(1e-12)` 确保 `torch.where` 未被选中的分支也不会除以 0。
- **第 11 行（重新归一化）**：对插值结果做 `F.normalize`，消除小角度 nlerp 和浮点舍入带来的单位长度漂移。

</details>

**刚体变换的插值**一般把旋转和平移分开：旋转用 slerp，平移用线性插值。NeRF 渲染环绕视频时生成的相机路径就是这样做的；角色骨骼动画也在每个关节的局部空间里对关键帧旋转做 slerp（见[三维动画篇第 9.3 节](/deep-learning/3d-animation/#93-旋转的插值在局部空间里用-slerp)）。

下面的交互图对比两种插值：左边对三个欧拉角分别做线性插值，右边用 slerp。彩色曲线是机头（x 轴）和机顶（z 轴）的端点在单位球面上走过的轨迹。可以试试“跨过 ±180°”：两个姿态只差 40°，欧拉角插值却绕了一大圈。

<figure class="viz-figure">
<div class="viz" data-viz="rotation" data-mode="slerp"><p class="viz-fallback">这里是一个对比欧拉角插值和 slerp 的三维交互图，需要启用 JavaScript 和 WebGL 才能显示。</p></div>
<figcaption>欧拉角线性插值和四元数 slerp：选一组起点 A 和终点 B（半透明的飞机），点“播放”或拖动 t。下方的曲线是相对 A 转过的角度：slerp 是一条直线（匀速、走最短的路），欧拉角插值一般不是。拖动画面可以旋转视角。</figcaption>
</figure>

## 6. 相机模型

相机把三维世界拍成二维图像。本节用最常用的**针孔相机模型**描述这个过程，它也是 NeRF 和 3D Gaussian Splatting 默认的相机模型。

### 6.1 针孔相机和内参

**针孔成像。** 想象一个不透光的盒子，前面扎一个小孔，光线穿过小孔在后壁上成一个倒立的像。数学上把成像平面挪到小孔前方距离 $$f$$ 处（像就不再倒立），小孔称为**光心**，$$f$$ 称为**焦距**。在相机坐标系里（原点在光心，z 轴指向前方），点 $$(x_c, y_c, z_c)$$ 和光心的连线与成像平面相交于

$$
\Big(f\,\frac{x_c}{z_c},\ f\,\frac{y_c}{z_c}\Big)
$$

这是相似三角形：点离相机越远（$$z_c$$ 越大），在图像上越靠近中心，这就是“近大远小”。

**像素坐标和内参矩阵。** 图像用像素计量，原点在左上角，$$u$$ 向右、$$v$$ 向下。把成像平面上的坐标换算成像素：焦距以像素为单位记作 $$f_x, f_y$$（像素是正方形时两者相等），图像中心（**主点**）在 $$(c_x, c_y)$$，于是

<span id="eq-14"></span>

$$
u = f_x\,\frac{x_c}{z_c} + c_x,\qquad v = f_y\,\frac{y_c}{z_c} + c_y,
\qquad\text{即}\quad
z_c\begin{pmatrix}u\\ v\\ 1\end{pmatrix} = \underbrace{\begin{pmatrix} f_x & 0 & c_x\\ 0 & f_y & c_y\\ 0 & 0 & 1\end{pmatrix}}_{K}\begin{pmatrix}x_c\\ y_c\\ z_c\end{pmatrix}
\tag{14}
$$

$$K$$ 称为**内参矩阵**（intrinsics），它只和相机本身有关（焦距、传感器、分辨率），和相机放在哪里无关。

**焦距和视场角。** 视场角（field of view，FOV）是相机能看到的角度范围。图像宽 $$W$$ 个像素、水平视场角为 $$\alpha$$ 时，从光心到图像左右边缘的连线夹角是 $$\alpha$$，所以

<span id="eq-15"></span>

$$
f_x = \frac{W/2}{\tan(\alpha/2)}
\tag{15}
$$

焦距越长，视场角越小，看到的范围越窄（长焦镜头）。NeRF 的 Blender 合成数据集给的就是 `camera_angle_x`（水平视场角），要用 [式 (15)](#eq-15) 换算成焦距。

```python
def intrinsics(W, H, fov_x_deg):
    f = 0.5 * W / math.tan(math.radians(fov_x_deg) / 2)
    return torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float64)
```

### 6.2 外参

[式 (14)](#eq-14) 需要点的**相机坐标**。场景里的点通常是世界坐标，先用世界到相机的变换换算过来：$$x_c = R_{\text{w2c}}\,x_w + t_{\text{w2c}}$$。这个变换称为**外参**（extrinsics），描述相机在世界里的位置和朝向。按[第 3.4 节](#34-谁到谁变换的命名)，它的逆 $$T_{\text{c2w}}$$ 的平移就是相机中心 $$C$$，所以 $$t_{\text{w2c}} = -R_{\text{w2c}}\,C$$。

**look-at：用“站在哪、看哪里”构造外参。** 实际中常常知道相机的位置 $$C$$、要看的目标点 $$P$$ 和世界的“上”方向 $$u$$，需要算出相机的朝向。按 OpenCV 约定（z 向前、x 向右、y 向下）：

<span id="eq-16"></span>

$$
z = \frac{P - C}{\lVert P - C\rVert},\qquad x = \frac{z \times u}{\lVert z \times u\rVert},\qquad y = z \times x
\tag{16}
$$

三根轴作为三列，就是 $$R_{\text{c2w}}$$（[第 3.4 节](#34-谁到谁变换的命名)：$$R_{\text{c2w}}$$ 的列是相机轴在世界中的方向）。

```python
def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target, up = (torch.as_tensor(v, dtype=torch.float64) for v in (eye, target, up))
    z = F.normalize(target - eye, dim=-1)                 # 向前
    x = F.normalize(torch.cross(z, up, dim=-1), dim=-1)   # 向右
    y = torch.cross(z, x, dim=-1)                         # 向下
    return make_transform(torch.stack([x, y, z], -1), eye)  # c2w
```

### 6.3 完整的投影

把外参和内参连起来，世界坐标的点 $$x_w$$ 投影到像素：

<span id="eq-17"></span>

$$
z_c\begin{pmatrix}u\\ v\\ 1\end{pmatrix} = K\,\big(R_{\text{w2c}}\,x_w + t_{\text{w2c}}\big) = \underbrace{K\,[\,R_{\text{w2c}}\mid t_{\text{w2c}}\,]}_{P,\ 3\times4}\begin{pmatrix}x_w\\ 1\end{pmatrix}
\tag{17}
$$

$$3\times4$$ 的矩阵 $$P$$ 称为**投影矩阵**。等式左边的 $$z_c$$ 是点在相机坐标系里的深度：投影时先算出右边的三维向量，再除以它的第三个分量，得到像素坐标。这一步除法让投影成为非线性变换，“近大远小”就来自这里；因此 3D Gaussian Splatting 把三维高斯投影到二维图像时，必须先做世界到相机变换再对透视投影做局部一阶线性化（见[3DGS 篇第 4.1 节](/deep-learning/3dgs/#41-世界到相机)和[第 4.2 节](/deep-learning/3dgs/#42-透视投影的局部线性化)），而贴图制作里的平面/柱面 UV 投影同样基于把三维点投影到二维平面（见[UV 和贴图篇第 4.1 节](/deep-learning/uv-texture/#41-投影)）。$$z_c \le 0$$ 的点在相机后面，要排除。

<figure class="g3-fig">
<svg viewBox="0 0 780 330" role="img" aria-label="针孔相机：世界坐标系、相机坐标系、成像平面和像素射线">
  <defs><marker id="g3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="g3r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b42318"/></marker>
  <marker id="g3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2f5d8a"/></marker></defs>
  <path d="M60 290 L130 290" stroke="#475467" stroke-width="1.5" marker-end="url(#g3a)"/>
  <path d="M60 290 L60 220" stroke="#475467" stroke-width="1.5" marker-end="url(#g3a)"/>
  <path d="M60 290 L22 316" stroke="#475467" stroke-width="1.5" marker-end="url(#g3a)"/>
  <text x="134" y="294" class="sm">x</text><text x="54" y="214" class="sm">z</text><text x="12" y="322" class="sm">y</text>
  <text x="70" y="236" class="sm">世界坐标系</text>
  <circle cx="230" cy="160" r="5" fill="#2f5d8a"/>
  <text x="222" y="146" class="sm" text-anchor="end">光心（相机中心 C）</text>
  <path d="M230 160 L290 160" stroke="#2f5d8a" stroke-width="1.5" marker-end="url(#g3b)"/>
  <path d="M230 160 L230 210" stroke="#2f5d8a" stroke-width="1.5" marker-end="url(#g3b)"/>
  <text x="300" y="178" class="sm" fill="#2f5d8a">z（向前）</text><text x="236" y="222" class="sm">y（向下）</text>
  <path d="M230 160 Q180 230 90 280" stroke="#98a2b3" stroke-dasharray="4 3" fill="none" marker-end="url(#g3a)"/>
  <text x="150" y="262" class="sm">外参 c2w</text>
  <path d="M400 60 L460 90 L460 270 L400 240 Z" fill="#eef4ff" stroke="#84adff"/>
  <text x="430" y="52" class="sm" text-anchor="middle">成像平面（距光心 f）</text>
  <path d="M294 160 L430 160" stroke="#98a2b3" stroke-dasharray="3 3"/>
  <circle cx="430" cy="160" r="3" fill="#475467"/>
  <text x="438" y="182" class="sm">主点 (cx, cy)</text>
  <path d="M230 160 L700 118" stroke="#b42318" stroke-width="1.6" marker-end="url(#g3r)"/>
  <circle cx="436" cy="141.6" r="4" fill="#b42318"/>
  <text x="470" y="122" class="sm" fill="#b42318">像素 (u, v)</text>
  <circle cx="640" cy="123.4" r="7" fill="#f8ece0" stroke="#b5651d"/>
  <text x="640" y="104" text-anchor="middle">三维点 X</text>
  <text x="600" y="168" class="sm" text-anchor="middle">射线 o + s·d：</text>
  <text x="600" y="184" class="sm" text-anchor="middle">投影时从 X 走向光心</text>
  <text x="600" y="200" class="sm" text-anchor="middle">渲染时从光心穿过像素</text>
  <text x="390" y="312" text-anchor="middle">投影：世界坐标 → 相机坐标（外参）→ 除以深度 → 像素（内参）</text>
</svg>
<figcaption>针孔相机。投影把三维点 X 沿射线压到成像平面上；NeRF 反过来，从光心穿过每个像素发出一条射线，在射线上采样三维点。</figcaption>
</figure>

### 6.4 从像素到射线

[式 (17)](#eq-17) 把一个点投影成一个像素；反过来，一个像素对应的不是一个点，而是一整条射线：光心和这个像素连线上的所有点都投影到同一个像素。NeRF 渲染每个像素时，就是沿这条射线采样三维点做体渲染（见[NeRF 篇第 4 节](/deep-learning/nerf/#4-体渲染)）。由 [式 (14)](#eq-14) 反解：像素 $$(u, v)$$ 对应的相机坐标方向是

<span id="eq-18"></span>

$$
d_c = K^{-1}\begin{pmatrix}u\\ v\\ 1\end{pmatrix} = \Big(\frac{u - c_x}{f_x},\ \frac{v - c_y}{f_y},\ 1\Big)^\top,\qquad
o_w = t_{\text{c2w}},\qquad d_w = R_{\text{c2w}}\,d_c
\tag{18}
$$

射线是 $$o_w + s\,d_w$$（$$s > 0$$；$$t$$ 已经用来表示平移，所以参数记作 $$s$$，[NeRF 篇](/deep-learning/nerf/#2-符号约定)沿用论文写成 $$o + t\,d$$）。起点是相机中心（点，做完整变换），方向只做旋转（[第 3.3 节](#33-刚体变换和齐次坐标)）。$$d_c$$ 的第三个分量是 1，意思是“沿视线方向每走 1 个单位深度”；很多实现会把 $$d_w$$ 归一化成单位长度，这时 $$s$$ 就是到光心的欧氏距离而不是深度，两种约定在 NeRF 的代码里都出现过，要分清。

**像素中心。** 像素 $$(i, j)$$ 覆盖的是 $$[i, i+1) \times [j, j+1)$$ 的方块，它的中心在 $$(i + 0.5, j + 0.5)$$。射线应该穿过像素中心。原版 NeRF 的代码用的是 $$(i, j)$$，相当于整体偏了半个像素；在低分辨率下这个偏差会让渲染结果模糊或错位。

```python
def pixel_rays(K, c2w, W, H):
    """每个像素中心一条射线：起点 (H, W, 3)、单位方向 (H, W, 3)，世界坐标"""
    rows = torch.arange(H, dtype=K.dtype) + 0.5               # 像素中心
    cols = torch.arange(W, dtype=K.dtype) + 0.5
    v, u = torch.meshgrid(rows, cols, indexing="ij")
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    d_cam = torch.stack([x, y, torch.ones_like(u)], -1)
    d_world = F.normalize(d_cam @ c2w[:3, :3].T, dim=-1)    # 方向只旋转
    o_world = c2w[:3, 3].expand_as(d_world)                  # 起点 = 相机中心
    return o_world, d_world
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–5 行（像素中心网格与行列顺序）**：`+ 0.5` 把射线对齐到每个像素格子的几何中心；图像第 0 维是行（竖直方向 $$v$$）、第 1 维是列（水平方向 $$u$$），因此 `indexing="ij"` 返回 `(v, u)`，形状均为 `(H, W)`。
- **第 6–8 行（反投影到相机坐标系）**：按 [式 (18)](#eq-18) 减去主点 `(K[0, 2], K[1, 2])` 并除以焦距 `(K[0, 0], K[1, 1])`，再拼上 `z = 1`（OpenCV 约定相机看向 $$+z$$），得到每个像素在相机坐标系下的射线方向 `d_cam`。
- **第 9 行（方向只旋转）**：`d_cam` 最后一维是行向量，所以列向量乘法 $$R_{\text{c2w}}\,d_c$$ 写成 `d_cam @ c2w[:3, :3].T`；不加平移列 `c2w[:3, 3]`，并归一化为单位方向向量。
- **第 10 行（广播射线起点）**：所有像素射线都从同一个相机光心 `c2w[:3, 3]` 出发，用 `expand_as` 零拷贝广播到 `(H, W, 3)`。

</details>

检查：随机取 200 个三维点，用 [式 (17)](#eq-17) 投影到像素，再用 [式 (18)](#eq-18) 从这些像素发出射线，射线经过原来的点，最大误差 $$1.9\times10^{-15}$$。

### 6.5 坐标约定：OpenCV 和 OpenGL

相机坐标系的三根轴怎样摆，有两种主流约定：

| 约定 | x | y | z | 谁在用 |
|---|---|---|---|---|
| OpenCV | 向右 | 向下 | 向前（相机看向 $$+z$$） | OpenCV、COLMAP、3D Gaussian Splatting 的代码 |
| OpenGL | 向右 | 向上 | 向后（相机看向 $$-z$$） | OpenGL、Blender、NeRF 的合成数据集（`transforms.json`，见[NeRF 篇第 7.1 节](/deep-learning/nerf/#71-数据)）、nerfstudio |

两种约定都是右手系，区别是绕 x 轴转了 180°：y 和 z 同时反向。所以在 $$T_{\text{c2w}}$$ 的右边乘上 $$\mathrm{diag}(1, -1, -1, 1)$$ 就能互相转换（作用在相机坐标上，即把相机自己的 y、z 轴翻过来）：

```python
def opengl_to_opencv(c2w_gl):
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=c2w_gl.dtype))
    return c2w_gl @ flip
```

同一个矩阵乘两次就变回原样，所以反方向的转换是同一个函数。PyTorch3D 又是另一种约定（x 向左、y 向上、z 向前）。拿到一个新数据集时，最可靠的检查方法是：取几个已知的三维点（例如 COLMAP 的稀疏点云），用 [式 (17)](#eq-17) 投影到对应照片上，看是否落在正确的位置。

**COLMAP 的格式。** COLMAP 的 `images.txt` 给出的是 $$T_{\text{w2c}}$$，旋转用四元数 $$(q_w, q_x, q_y, q_z)$$、平移用 $$t$$ 表示；相机中心要用 $$C = -R^\top t$$ 算出来。

### 6.6 镜头畸变

真实镜头不是理想的针孔，直线在照片边缘会弯曲（广角镜头尤其明显），称为**畸变**。最常用的模型对归一化坐标 $$(x, y) = (x_c/z_c, y_c/z_c)$$ 做径向修正 $$x' = x(1 + k_1 r^2 + k_2 r^4)$$（$$r^2 = x^2 + y^2$$），再乘内参。NeRF 和 3D Gaussian Splatting 的常见做法是在预处理阶段用 COLMAP 把照片“去畸变”（undistort），之后就可以当作理想的针孔相机处理。本文和本系列后面的文章都假设没有畸变。

> **易错点**
>
> 1. **内参和图像分辨率要一起缩放。** 把图片缩小一半训练，$$f_x, f_y, c_x, c_y$$ 都要乘 0.5。
> 2. **相机约定不一致是最常见的 bug。** 症状通常是渲染结果全黑（相机看向了反方向）或者场景上下颠倒。
> 3. **深度和距离。** $$z_c$$ 是沿光轴的深度，$$\lVert x_c\rVert$$ 是到光心的距离，图像边缘处两者相差可达百分之几十。

## 7. 三维场景的几种表示

有了相机模型，剩下的问题是“场景本身怎样表示”。下表大致按出现的先后列出常见的选择。本系列后面的 [NeRF 篇](/deep-learning/nerf/)、[3D Gaussian Splatting 篇](/deep-learning/3dgs/)、[Triplane 篇](/deep-learning/triplane/)和[三维生成 mesh 篇第 3 节](/deep-learning/3dgen-mesh/#3-三维形状的几种表示)展开其中最重要的几种。

| 表示 | 存什么 | 优点 | 缺点 |
|---|---|---|---|
| 点云 | 一组三维点（可带颜色、法向） | 简单，激光雷达和 COLMAP 直接给出 | 点之间是空的，不能直接渲染出连续的图像 |
| 网格（mesh，见[三维生成 mesh 篇第 3.1 节](/deep-learning/3dgen-mesh/#31-mesh)） | 顶点和三角形面片 | 图形学的标准格式，渲染快，易编辑 | 拓扑固定，难以从照片直接优化 |
| 体素（voxel） | 三维网格上每个格子的值（见[Triplane 篇](/deep-learning/triplane/#3-稠密体素与稀疏体素)） | 规则，容易用卷积处理 | 内存随分辨率立方增长 |
| 隐式表示（SDF、占据场，见[三维生成 mesh 篇第 3.4 节](/deep-learning/3dgen-mesh/#34-sdf-和-tsdf)） | 一个函数：给定点，输出到表面的有向距离或是否在物体内 | 连续、分辨率无关，适合表示表面 | 渲染要沿射线搜索表面 |
| 辐射场（[NeRF](/deep-learning/nerf/)） | 一个网络：给定点和方向，输出密度和颜色 | 新视角合成质量高，可微渲染 | 每个像素要查询网络上百次，慢 |
| Triplane | 三个正交的二维特征平面（见[Triplane 篇](/deep-learning/triplane/#6-triplane)） | 比体素省内存，便于用二维网络生成 | 需要一个小解码网络 |
| 三维高斯（[3D Gaussian Splatting](/deep-learning/3dgs/)） | 几百万个带颜色、透明度、旋转和大小的三维高斯 | 质量高且能实时渲染 | 存储大，几何不够规整 |

NeRF 用的是[第 6.4 节](#64-从像素到射线)的射线；3D Gaussian Splatting 每个高斯的形状由一个旋转（四元数，[第 4.3 节](#43-四元数)）和三个缩放系数决定（见[3DGS 篇第 3.2 节](/deep-learning/3dgs/#32-协方差旋转和缩放)），渲染时用[第 6.3 节](#63-完整的投影)的投影把它们画到图像上（见[3DGS 篇第 4 节](/deep-learning/3dgs/#4-投影从三维高斯到二维高斯)）。

## 8. 实验：神经网络应该输出哪种旋转表示

[第 4.4 节](#44-6d-表示和表示的连续性)从理论上说明了 4 维及以下的旋转表示都不连续。本节用一个小实验看看这在实际训练中意味着什么，设置按 Zhou 等人 [[3]](#ref-3) 第 5.1 节的点云实验缩小到 CPU 规模。

### 8.1 设置

- **任务**：一个固定的随机点云 $$P$$（32 个点）。每个训练样本随机取一个均匀分布的旋转 $$R$$，输入是旋转后的点云 $$RP$$ 展平成 96 个数，网络要输出 $$R$$。
- **网络**：MLP，96 → 256 → 256 → 256 → $$d$$，ReLU，最后一层的维数 $$d$$ 由表示决定（欧拉角和轴角 3、四元数 4、6D 6、9D 9）。
- **损失**：网络的输出先转换成旋转矩阵 $$\hat R$$（四元数先归一化，6D 用 [式 (12)](#eq-12)，9D 用 SVD），再算 $$\lVert \hat R - R\rVert_F^2$$。所有表示用同一个损失，比较的只是“网络输出什么”。
- **训练**：Adam，学习率 $$10^{-3}$$ 余弦衰减，batch 256，10000 步；每种表示在 4 个 CPU 线程上 35–50 秒。
- **测试**：20000 个新的随机旋转，误差是 $$\hat R$$ 和 $$R$$ 之间的转角 $$\arccos\big((\operatorname{tr}(\hat R^\top R) - 1)/2\big)$$（矩阵的迹见[数学基础第 12.2 节](/deep-learning/math-foundation/#122-迹)；由 [式 (7)](#eq-7) 可知转 $$\theta$$ 角的旋转矩阵的迹是 $$1 + 2\cos\theta$$）。

代码在 `code/geom3d/rot_regress.py`：

```python
REPS = {                     # 名字: (输出维数, 输出 -> 旋转矩阵)
    "euler": (3, euler_to_matrix),
    "axis_angle": (3, axis_angle_to_matrix),
    "quaternion": (4, lambda x: quat_to_matrix(F.normalize(x, dim=-1))),
    "rot6d": (6, rot6d_to_matrix),
    "svd9d": (9, svd_to_matrix),
}

for step in range(steps):
    R = random_rotation(B, dtype=torch.float32)
    x = (P @ R.transpose(-1, -2)).reshape(B, -1)              # 每一行是旋转后的点 R p
    loss = ((to_mat(net(x)) - R) ** 2).sum((-1, -2)).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
```

### 8.2 结果

| 表示 | 输出维数 | 平均 | 中位数 | 99% 分位 | 最大 |
|---|---|---|---|---|---|
| 欧拉角 (3) | 3 | 2.12 | 1.38 | 11.9 | 174.9 |
| 轴角 (3) | 3 | 1.81 | 1.30 | 7.06 | 173.7 |
| 四元数 (4) | 4 | 2.23 | 1.68 | 10.1 | 150.9 |
| 6D | 6 | 0.20 | 0.19 | 0.42 | 0.62 |
| 9D + SVD | 9 | 0.17 | 0.17 | 0.37 | 0.53 |

测试误差，单位：度；20000 个随机旋转。每种表示在 4 个 CPU 线程上训练约 40 秒。

<figure class="g3-fig">
<img src="/deep-learning/assets/3d-basics/rot_regress.png" alt="五种旋转表示的测试误差和训练损失">
<figcaption>左：测试误差的中位数、99% 分位数和最大值（对数坐标）。右：训练损失。3、4 维的表示损失停在 0.01 附近；6D 和 9D 比它们低两个数量级以上，而且还在下降。</figcaption>
</figure>

三点观察：

1. **差别在最坏情况。** 欧拉角、轴角和四元数的中位数误差都在 1.3°–1.7°，看起来还可以；但 99% 分位数是 7°–12°，最大误差接近 180°，即在某些输入上预测的旋转完全是反的。6D 和 9D 的最大误差都不到 1°。
2. **大误差只出现在大转角的旋转上。** 按真实旋转的转角分组（下表），3、4 维表示在转角 60° 以下的各组里最大误差都不到 5°；超过 100° 的错误只出现在转角 60°（四元数）或 90°（欧拉角、轴角）以上的组里。这和[第 4.4 节](#44-6d-表示和表示的连续性)的分析一致：它们的不连续点（欧拉角的 $$\pm180°$$ 跳变、轴角和四元数在 180° 处的跳变）都落在大转角的旋转上，网络在不连续点两侧要输出相距很远的值，只能在附近一片区域里出错。6D 和 9D 在各组之间几乎没有差别。
3. **更多训练也补不回来。** 右图中 3、4 维表示的损失在第一千步之后下降很慢，并且抖动很大（每个 batch 里抽到几个靠近不连续点的旋转，损失就跳起来）。网络本身是连续函数，要在不连续点两侧输出相距很远的值，中间总有一片区域误差很大，多训练只能让这片区域变窄。6D 和 9D 的损失比它们低两个数量级以上。

| 真实转角 | 欧拉角 (3) | 轴角 (3) | 四元数 (4) | 6D | 9D + SVD |
|---|---|---|---|---|---|
| 0°–30° | 1.23 / 2.69 | 1.23 / 3.55 | 1.62 / 3.65 | 0.20 / 0.46 | 0.18 / 0.49 |
| 30°–60° | 1.30 / 3.75 | 1.40 / 4.24 | 1.53 / 4.66 | 0.18 / 0.48 | 0.18 / 0.51 |
| 60°–90° | 1.27 / 4.62 | 1.36 / 4.54 | 1.61 / 121.1 | 0.20 / 0.53 | 0.17 / 0.48 |
| 90°–120° | 1.93 / 173.9 | 2.15 / 158.6 | 1.95 / 120.6 | 0.20 / 0.62 | 0.17 / 0.52 |
| 120°–150° | 2.79 / 170.9 | 1.95 / 169.2 | 2.09 / 127.4 | 0.20 / 0.59 | 0.17 / 0.53 |
| 150°–180° | 2.14 / 174.9 | 1.71 / 173.7 | 2.90 / 150.9 | 0.20 / 0.56 | 0.17 / 0.53 |

按真实旋转的转角分组，每格是该组的平均误差 / 最大误差（度）。

**结论**：让网络**输出**旋转时，用 6D 或 9D + SVD；欧拉角、四元数适合存储和给人看，不适合当网络的回归目标。注意这个结论针对的是“网络的输出”：3D Gaussian Splatting 用四元数表示高斯的旋转，那里四元数是被直接优化的**参数**，每个参数只需在自己当前值附近小步移动，不需要一个函数去拟合所有旋转，不连续的问题不会出现。

## 9. 总结

| 主题 | 要点 | 公式 / 代码 |
|---|---|---|
| 旋转矩阵 | 正交、行列式 1；列是转后的坐标轴；逆是转置 | [式 (1)](#eq-1) |
| 刚体变换 | 齐次坐标把旋转和平移合成 $$4\times4$$ 矩阵；方向只旋转 | [式 (3)](#eq-3)，`make_transform` |
| 欧拉角 | 直观；12 种约定；万向节锁 | [式 (4)](#eq-4)、[式 (5)](#eq-5) |
| 轴角 | Rodrigues 公式；指数映射；适合做优化增量 | [式 (6)](#eq-6)–[式 (8)](#eq-8) |
| 四元数 | 半角；双重覆盖；乘法即复合；slerp | [式 (9)](#eq-9)–[式 (11)](#eq-11)、[式 (13)](#eq-13) |
| 6D / 9D | 连续；网络输出旋转时用 | [式 (12)](#eq-12) |
| 相机 | 内参 $$K$$、外参 $$T_{\text{w2c}}$$、视场角与 look-at；投影要除以深度 | [式 (14)](#eq-14)–[式 (17)](#eq-17) |
| 射线 | 起点是相机中心，方向 $$R_{\text{c2w}}K^{-1}(u, v, 1)^\top$$；像素中心加 0.5 | [式 (18)](#eq-18)，`pixel_rays` |
| 约定 | OpenCV（y 下 z 前）和 OpenGL（y 上 z 后）差一个 $$\mathrm{diag}(1,-1,-1)$$ | `opengl_to_opencv` |

## 10. 自检

1. 旋转矩阵为什么只有 3 个自由度？它的三列有什么几何含义？
2. 写出 $$4\times4$$ 刚体变换的逆。为什么方向向量的齐次坐标第四个分量是 0？
3. $$T_{\text{c2w}}$$ 的平移部分是什么？已知 COLMAP 给出的 $$R, t$$（世界到相机），怎样求相机中心？
4. 用 yaw-pitch-roll 表示的旋转在 pitch $$= 90°$$ 时会发生什么？为什么？
5. 推导 Rodrigues 公式。为什么说它是矩阵指数？
6. 优化一个旋转时，为什么常用 $$R \leftarrow \exp([\delta]_\times) R$$，而不是直接对 $$R$$ 的 9 个元素做梯度下降？
7. 四元数表示旋转时为什么用半角？$$q$$ 和 $$-q$$ 有什么关系？比较两个四元数是否表示同一旋转时要注意什么？
8. 为什么欧拉角、轴角、四元数都不适合作为神经网络的回归目标？6D 表示怎样变回旋转矩阵？
9. 为什么不能对两个旋转矩阵直接做线性插值？slerp 实现时要注意哪两个细节？
10. 写出针孔相机的投影公式。焦距和视场角是什么关系？把图片缩小一半，内参怎样变？
11. 怎样从像素 $$(u, v)$$ 生成一条世界坐标系下的射线？为什么要加 0.5？
12. OpenCV 和 OpenGL 的相机约定有什么区别？怎样互相转换？

<details markdown="1">
<summary>参考答案</summary>

1. 9 个数要满足 $$R^\top R = I$$ 的 6 个独立约束（三列单位长度、两两垂直），剩下 3 个自由度。三列分别是原来的 x、y、z 轴旋转之后的方向。
2. $$\begin{pmatrix}R^\top & -R^\top t\\ 0 & 1\end{pmatrix}$$。第四个分量为 0 时，$$T$$ 的平移列乘的是 0，方向只受旋转影响，符合“平移不改变方向”。
3. 相机中心在世界坐标系里的位置。COLMAP 给出世界到相机的 $$R, t$$，相机中心 $$C = -R^\top t$$。
4. 万向节锁：$$R_y(90°)$$ 把 x 轴转到 $$-z$$，roll 变成了绕 z 轴的旋转，和 yaw 绕同一根轴，旋转只依赖 yaw $$-$$ roll，丢失一个自由度；附近的数值也很不稳定。
5. 把 $$v$$ 分成平行于轴的分量（不变）和垂直分量（在垂直平面内转 $$\theta$$，用 $$v_\perp$$ 和 $$n\times v$$ 两个正交方向表示），合起来得到 [式 (6)](#eq-6)。用 $$N = [n]_\times$$ 且 $$N^3 = -N$$，矩阵指数级数的奇数次项合成 $$\sin\theta N$$、偶数次项合成 $$(1-\cos\theta)N^2$$。
6. 直接改 9 个元素会破坏正交性，结果不再是旋转矩阵。旋转向量 $$\delta$$ 没有约束，可以自由地做梯度下降，指数映射保证结果总是合法的旋转。
7. $$q$$ 在 $$q(0,v)q^*$$ 中出现两次，每次贡献一半的旋转。$$q$$ 和 $$-q$$ 表示同一个旋转（双重覆盖）。比较时要用 $$\lvert q_1\cdot q_2\rvert \approx 1$$。
8. 它们是 3 或 4 维的表示，不可能连续：旋转连续变化时目标值会跳变，连续的网络在跳变附近必然误差很大。6D 的两个三维向量做 Gram-Schmidt 正交化得到前两列，第三列取叉积。
9. 两个旋转矩阵的线性组合一般不是旋转矩阵（行列式小于 1，物体被压扁）。slerp 要注意：点积为负时把 $$q_1$$ 取反以走短弧；两个四元数很接近时退化为线性插值再归一化。
10. $$u = f_x x_c/z_c + c_x$$，$$v = f_y y_c/z_c + c_y$$。$$f_x = (W/2)/\tan(\alpha/2)$$，焦距越长视场角越小。缩小一半时 $$f_x, f_y, c_x, c_y$$ 都乘 0.5。
11. $$d_c = ((u-c_x)/f_x, (v-c_y)/f_y, 1)$$，方向 $$d_w = R_{\text{c2w}}d_c$$（可归一化），起点是相机中心 $$t_{\text{c2w}}$$。像素 $$(i,j)$$ 覆盖 $$[i, i+1)$$，中心在 $$i + 0.5$$；不加会让所有射线偏半个像素。
12. OpenCV 的 y 向下、z 向前；OpenGL 的 y 向上、z 向后（相机看向 $$-z$$）。两者差一个绕 x 轴 180° 的旋转，$$T_{\text{c2w}}$$ 右乘 $$\mathrm{diag}(1,-1,-1,1)$$ 即可互相转换。

</details>

## 11. 要点回顾

- 旋转矩阵满足 $$R^\top R = I$$、$$\det R = 1$$，三列是转后的坐标轴，逆是转置；三维旋转有 3 个自由度。
- 齐次坐标把刚体变换写成 $$4\times4$$ 矩阵，复合就是相乘；点的第四个分量是 1，方向是 0。给每个变换写清楚“从哪里到哪里”（$$T_{\text{w2c}}$$、$$T_{\text{c2w}}$$）。
- 欧拉角直观但约定多，有万向节锁；轴角（旋转向量）通过 Rodrigues 公式 / 指数映射变成矩阵，适合做优化增量；四元数紧凑、复合和插值方便，有双重覆盖。
- 4 维及以下的旋转表示都不连续；神经网络输出旋转时用 6D（Gram-Schmidt）或 9D（SVD）。本文实验中 3、4 维表示的最大误差接近 180°，6D 和 9D 不到 1°。
- 旋转插值用 slerp，注意符号和退化情形。
- 针孔相机：$$z_c(u, v, 1)^\top = K(R_{\text{w2c}}x_w + t_{\text{w2c}})$$；像素射线的起点是相机中心，方向是 $$R_{\text{c2w}}K^{-1}(u, v, 1)^\top$$，像素中心要加 0.5。
- OpenCV（y 下 z 前）和 OpenGL / Blender / NeRF 数据集（y 上 z 后）差一个 $$\mathrm{diag}(1, -1, -1)$$；COLMAP 给的是世界到相机的变换。
- **易错点**：四元数的分量顺序（本文和 PyTorch3D 是 $$(w, x, y, z)$$，SciPy、ROS、Eigen 的存储和 glTF 是 $$(x, y, z, w)$$）；$$T_{\text{c2w}}$$ 和 $$T_{\text{w2c}}$$ 混用；对方向向量做了平移；比较四元数时忘了 $$q$$ 和 $$-q$$ 相同；像素中心不加 0.5；缩放图像时内参没有一起缩放；相机约定（OpenCV / OpenGL）没有转换。
