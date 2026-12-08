---
date: 2026-12-01 01:05:00 -0800
updated: 2026-12-08 14:30:00 -0800
tags: [Skinning, Animation, 3D]
keywords: >-
  3D character animation, skeletal animation, skeleton, rig, joint, bone, joint hierarchy, local transform, global transform, forward kinematics, rest pose, bind pose, T-pose, A-pose, inverse bind matrix, skinning, linear blend skinning, LBS, skin weights, partition of unity, four influences per vertex, weight painting, heat diffusion, Pinocchio, bounded biharmonic weights, skinning decomposition, SSDR, candy-wrapper artifact, volume loss, dual quaternion skinning, DQS, dual quaternion, bulging, center of rotation skinning, normal transformation, inverse transpose, blend shapes, morph targets, pose space deformation, corrective shapes, SMPL, pose blend shapes, shape blend shapes, joint regressor, keyframe animation, animation curves, Hermite, Bezier, ease in ease out, slerp, animation blending, additive animation, root motion, inverse kinematics, two-bone IK, pole vector, law of cosines, CCD, FABRIK, Jacobian transpose, pseudoinverse, damped least squares, joint limits, motion retargeting, bone mapping, foot sliding, foot IK, BVH, motion capture, glTF skin, inverseBindMatrices, JOINTS_0, WEIGHTS_0, FBX, GPU skinning, vertex shader, secondary motion, neural avatar, NumPy.
summary: >-
  一个三维角色怎样动起来：网格、骨骼、蒙皮权重和动画曲线四样东西，每一帧由正向运动学算出关节的全局变换，乘上逆绑定矩阵，再用线性混合蒙皮（LBS）带动顶点。本文先讲清为什么用骨骼而不是逐帧存顶点位置，再用一个手算的两骨头手臂讲清骨骼层级、绑定姿态和逆绑定矩阵为什么存在，LBS 的推导、蒙皮权重的约束和来源，LBS 的糖纸扭曲和弯曲塌陷的数学原因与对偶四元数蒙皮（DQS）；再讲 blend shape、姿态修正形变和 SMPL，关键帧插值与动画混合，IK（两骨骼解析解、CCD、FABRIK、雅可比方法），retargeting，以及 BVH 和 glTF 的数据格式。全部配 NumPy 代码，并在圆柱上定量比较 LBS 和 DQS。
layout: note
title: "三维动画基础：骨骼、蒙皮、IK 与 retargeting"
description: "3D character animation basics: skeletons, joint hierarchies and forward kinematics, bind pose and inverse bind matrices, linear blend skinning and skin weights (constraints, painting, heat diffusion, bounded biharmonic weights, fitting from examples), candy-wrapper and volume loss, dual quaternion skinning and bulging, blend shapes, pose-space deformation and SMPL, keyframe interpolation and blending, inverse kinematics (two-bone, CCD, FABRIK, Jacobian transpose, pseudoinverse, damped least squares), motion retargeting, BVH and glTF skins. NumPy code and experiments on a cylinder, an IK chain and a walking skeleton."
---

<style>
.an-fig{margin:1.4em 0}
.an-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.an-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.an-fig svg .sm{font-size:11px;fill:#667085}
.an-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.an-fig svg .ttl{font-weight:600}
.an-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.an-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 三维动画基础：骨骼、蒙皮、IK 与 retargeting

游戏里的角色跑跳，电影里的数字替身做表情，视频会议里的虚拟形象跟着人点头，背后几乎都是同一套机制：角色的外形是一张**网格**（几万个顶点），里面装着一副**骨骼**；动画只描述每根骨头怎样转动，再由**蒙皮**（skinning）把骨头的运动传给网格上的每个顶点。动画师不需要逐个移动几万个顶点，只需要摆几十个关节；动作捕捉得到的也是关节的旋转，可以套到任何有骨骼的角色上。

这套机制在三十多年里几乎没有变过，但细节很多，处处有容易弄错的约定：一个顶点为什么要先乘“逆绑定矩阵”；为什么手腕一拧手臂就会像糖纸一样拧成一根细线；为什么同一段动作数据套到另一个角色上，手臂会插进身体里、脚会在地上滑。本文从原理讲起，把这些都讲清楚：

- 骨骼层级、局部变换和全局变换、正向运动学，以及绑定姿态和逆绑定矩阵；
- 线性混合蒙皮（LBS）：公式怎样推出来，蒙皮权重是什么、有什么约束、从哪里来；
- LBS 的缺陷和它的数学原因，对偶四元数蒙皮（DQS）怎样解决、又带来什么新问题；
- 形变的其他来源：blend shape、姿态修正形变，以及把它们和 LBS 串成可微人体模型的 SMPL；
- 动画本身：关键帧、插值曲线、旋转插值、动画混合、根运动；
- 逆向运动学（IK）：解析解、CCD、FABRIK、雅可比方法；
- retargeting：把一段动作搬到另一副骨骼上；
- 数据格式：BVH、glTF 和 FBX 里的骨骼与蒙皮。

每个算法都配了 NumPy 代码，几个小实验都在笔记本 CPU 上几秒内跑完：在一个圆柱“手臂”上定量比较 LBS 和 DQS，在同一条链上比较五种 IK 方法，把一段行走动作 retarget 到骨长和绑定姿态都不同的骨架上。本文是[三维基础篇](/deep-learning/3d-basics/)的续篇，旋转、四元数和刚体变换的记号都沿用那里的约定。

## 参考资料

本文的蒙皮部分主要参考 SIGGRAPH 2014 的蒙皮课程 [[15]](#ref-15) 和 Kavan 等人的对偶四元数论文 [[4]](#ref-4)，IK 部分参考 Buss 的综述 [[9]](#ref-9) 和 FABRIK [[10]](#ref-10)，人体模型参考 SMPL [[8]](#ref-8)，数据格式参考 glTF 2.0 规范 [[13]](#ref-13)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 最早的骨骼蒙皮之一**：Nadia Magnenat-Thalmann, Richard Laperrière, Daniel Thalmann. *Joint-dependent local deformations for hand animation and object grasping*. Graphics Interface 1988, pp. 26–33. [doi:10.20380/GI1988.04](https://doi.org/10.20380/GI1988.04)。用依赖关节角度的局部形变算子让手部网格跟随骨骼，通常被引作骨骼驱动形变的起点之一。
- <a id="ref-2"></a>**[2] 姿态空间形变**：J. P. Lewis, Matt Cordner, Nickson Fong. *Pose Space Deformation: A Unified Approach to Shape Interpolation and Skeleton-Driven Deformation*. SIGGRAPH 2000, pp. 165–172。在“姿态空间”里插值艺术家雕刻的修正形状，第 7.2 节。
- <a id="ref-3"></a>**[3] 对偶四元数蒙皮（会议版）**：Ladislav Kavan, Steven Collins, Jiří Žára, Carol O'Sullivan. *Skinning with Dual Quaternions*. ACM I3D 2007。
- <a id="ref-4"></a>**[4] 主论文（对偶四元数蒙皮）**：Ladislav Kavan, Steven Collins, Jiří Žára, Carol O'Sullivan. *Geometric Skinning with Approximate Dual Quaternion Blending*. ACM Transactions on Graphics 27(4), 2008. [作者主页 PDF](https://users.cs.utah.edu/~ladislav/kavan08geometric/kavan08geometric.pdf)。分析 LBS 的塌陷，给出对偶四元数的线性混合（DLB）和它的性质，第 5 节。
- <a id="ref-5"></a>**[5] 自动绑骨和热扩散权重**：Ilya Baran, Jovan Popović. *Automatic Rigging and Animation of 3D Characters*. ACM Transactions on Graphics 26(3) (SIGGRAPH 2007)。即 Pinocchio，第 4.3 节。
- <a id="ref-6"></a>**[6] 有界双调和权重**：Alec Jacobson, Ilya Baran, Jovan Popović, Olga Sorkine. *Bounded Biharmonic Weights for Real-Time Deformation*. ACM Transactions on Graphics 30(4) (SIGGRAPH 2011)。第 4.4 节。
- <a id="ref-7"></a>**[7] 从示例动画分解出骨骼和权重**：Binh Huy Le, Zhigang Deng. *Smooth Skinning Decomposition with Rigid Bones*. ACM Transactions on Graphics 31(6) (SIGGRAPH Asia 2012)。开源实现 Dem Bones。第 4.5 节。
- <a id="ref-8"></a>**[8] 主论文（人体模型）**：Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll, Michael J. Black. *SMPL: A Skinned Multi-Person Linear Model*. ACM Transactions on Graphics 34(6) (SIGGRAPH Asia 2015). [PDF](https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf)。第 3 节的模型定义，第 7.3 节。
- <a id="ref-9"></a>**[9] 主参考（雅可比 IK）**：Samuel R. Buss. *Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares methods*. 未发表的综述，2004（2009 年修订）. [PDF](https://mathweb.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf)。第 9.5 节。
- <a id="ref-10"></a>**[10] 主论文（FABRIK）**：Andreas Aristidou, Joan Lasenby. *FABRIK: A fast, iterative solver for the Inverse Kinematics problem*. Graphical Models 73(5), 2011, pp. 243–260. [doi:10.1016/j.gmod.2011.05.003](https://doi.org/10.1016/j.gmod.2011.05.003)。第 9.4 节。
- <a id="ref-11"></a>**[11] CCD**：L.-C. T. Wang, C. C. Chen. *A combined optimization method for solving the inverse kinematics problems of mechanical manipulators*. IEEE Transactions on Robotics and Automation 7(4), 1991, pp. 489–499。CCD（循环坐标下降）最常被引用的出处，第 9.3 节。
- <a id="ref-12"></a>**[12] retargeting**：Michael Gleicher. *Retargetting Motion to New Characters*. SIGGRAPH 1998, pp. 33–42。把 retargeting 写成带约束（如脚的接触）的时空优化，第 10 节。
- <a id="ref-13"></a>**[13] glTF 2.0 规范**：Khronos Group. *glTF™ 2.0 Specification*. [registry.khronos.org/glTF/specs/2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)。第 3.7.3 节（Skins）、第 3.11 节（Animations）、附录 C（插值），本文第 11.3 节。
- <a id="ref-14"></a>**[14] 旋转中心蒙皮**：Binh Huy Le, Jessica K. Hodgins. *Real-time Skeletal Skinning with Optimized Centers of Rotation*. ACM Transactions on Graphics 35(4) (SIGGRAPH 2016)。第 5.5 节。
- <a id="ref-15"></a>**[15] 主参考（蒙皮综述）**：Alec Jacobson, Zhigang Deng, Ladislav Kavan, J. P. Lewis. *Skinning: Real-time Shape Deformation*. SIGGRAPH 2014 Course. [skinning.org](https://www.skinning.org/)。四部分讲义：直接蒙皮方法、自动权重、基于示例的方法、蒙皮分解。
- <a id="ref-16"></a>**[16] 神经网络自动绑骨**：Zhan Xu, Yang Zhou, Evangelos Kalogerakis, Chris Landreth, Karan Singh. *RigNet: Neural Rigging for Articulated Characters*. ACM Transactions on Graphics 39(4) (SIGGRAPH 2020). [arXiv:2005.00559](https://arxiv.org/abs/2005.00559)。第 12.3 节。
- <a id="ref-17"></a>**[17] 扩散模型生成动作**：Guy Tevet, Sigal Raab, Brian Gordon, Yonatan Shafir, Daniel Cohen-Or, Amit H. Bermano. *Human Motion Diffusion Model*. ICLR 2023. [arXiv:2209.14916](https://arxiv.org/abs/2209.14916)。第 12.3 节。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 为什么不逐帧存顶点；骨骼、蒙皮、blend shape 各解决什么；每一帧的 pipeline |
| [2](#2-符号约定) | 符号约定 | 列向量、四元数实部在前；$$L_j$$、$$G_j$$、$$B_j$$、$$M_j$$ |
| [3](#3-骨骼与层级) | 骨骼与层级 | 局部变换、正向运动学 $$G_j = G_{p(j)} L_j$$、绑定姿态和逆绑定矩阵 |
| [4](#4-线性混合蒙皮) | 线性混合蒙皮 | $$v' = \sum_j w_j G_j B_j^{-1} v$$ 的推导；权重非负、和为 1、每个顶点最多 4 根骨头；法向量；两骨头手臂的手算 |
| [5](#5-蒙皮权重从哪里来) | 蒙皮权重从哪里来 | 手绘、距离衰减、热扩散、有界双调和权重、从示例拟合 |
| [6](#6-lbs-的缺陷和对偶四元数蒙皮) | LBS 的缺陷和对偶四元数蒙皮 | 旋转矩阵的平均不是旋转；糖纸扭曲、弯曲塌陷；DQS 和它的鼓包 |
| [7](#7-实验圆柱上的-lbs-和-dqs) | 实验：圆柱上的 LBS 和 DQS | 弯曲和扭转，截面、体积、到骨骼的距离 |
| [8](#8-形变的其他来源) | 形变的其他来源 | blend shape、姿态修正形变、SMPL |
| [9](#9-动画关键帧和插值) | 动画：关键帧和插值 | 时间曲线、局部空间 slerp、混合、叠加动画、根运动 |
| [10](#10-逆向运动学) | 逆向运动学 | 两骨骼解析解、CCD、FABRIK、雅可比方法、关节限制、对比实验 |
| [11](#11-retargeting) | retargeting | 为什么不能直接拷贝；相对参考姿态的转换；根运动缩放和脚部 IK |
| [12](#12-数据和格式) | 数据和格式 | BVH、动作捕捉、glTF / FBX 里的蒙皮 |
| [13](#13-运行时和延伸) | 运行时和延伸 | GPU 蒙皮、次级动画、和神经网络的连接 |
| [14–16](#14-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **旋转矩阵、刚体变换和齐次坐标**：$$x' = Rx + t$$ 写成 $$4\times4$$ 矩阵 $$T = \begin{pmatrix}R & t\\ 0 & 1\end{pmatrix}$$，复合就是矩阵相乘，见[三维基础篇第 3.2 节](/deep-learning/3d-basics/#32-旋转矩阵)和[第 3.3 节](/deep-learning/3d-basics/#33-刚体变换和齐次坐标)。本文的骨骼、蒙皮全部建立在这上面。
- **“谁到谁”的命名**：$$T_{\text{a2b}}$$ 把一个点在坐标系 a 里的坐标换算成在 b 里的坐标，复合时下标像分数一样约分，见[三维基础篇第 3.4 节](/deep-learning/3d-basics/#34-谁到谁变换的命名)。
- **四元数和 slerp**：四元数 $$q = (w, x, y, z)$$（实部在前），$$q$$ 和 $$-q$$ 是同一个旋转；旋转插值用 slerp。见[三维基础篇第 4.3 节](/deep-learning/3d-basics/#43-四元数)和[第 5 节](/deep-learning/3d-basics/#5-旋转的插值)。第 6 节的对偶四元数和第 9 节的关键帧插值用到它们。
- **雅可比矩阵和最小二乘**：多元函数的一阶偏导组成的矩阵，见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)；第 10.5 节的 IK 用到伪逆，它和 [SVD](/deep-learning/math-foundation/#124-svd-与低秩近似) 的关系在那里讲过。

## 1. 背景

本章先说角色动画要解决什么问题、为什么要用骨骼，再回顾一个角色由哪几样东西组成、每一帧怎样算出顶点的位置，最后说明读完应该知道什么、后面各章怎样展开。

### 1.1 为什么不能逐帧存每个顶点的位置

最朴素的办法，是把角色每一帧里每个顶点的位置都存下来，播放时一帧一帧读出来。网格有几万个顶点，每一帧就是几万个位置，这样做有几个问题：

- **动作是写死的**：想让手臂多抬高一点，要改的是几万个数，而不是一个角度。动画师没法在这些数上直接工作。
- **不能换角色**：这些位置只属于这一个网格的这几万个顶点。换一个骨长不同、身材不同的角色，数据就没法用；动作捕捉得到的是关节的旋转，也接不上去。
- **不能临时组合**：两段动作要混合、手要去够一个移动的目标（IK）、玩家的操作决定下一步动作，这些都需要在运行时改动作，逐帧的顶点位置做不到。
- **浪费**：顶点的运动高度相关。手臂上的几千个顶点是跟着骨头一起转的，真正独立的自由度只有几十个关节的旋转。SMPL 的网格有 6890 个顶点，却只由 24 个关节的旋转加上少量形状参数决定（[第 8.3 节](#83-smpl把它们串成一个可微的人体模型)）。

所以换一种存法：不存“结果”（顶点在哪里），存“原因”（每个关节转了多少），再由一套固定的规则把原因算成结果。这就像人的身体：皮肤和肌肉本身没有主动的运动，手臂弯起来，是因为里面的骨头转了，皮肤跟着骨头走，只是在关节附近要跟得平滑一些。骨骼动画的几个部件，就是把这句话拆成几个可以计算的问题。

### 1.2 一个角色动起来需要什么

一个可以做骨骼动画的角色由四样东西组成，前三样在建模阶段做好、之后不变，第四样是动画本身：

1. **网格**（mesh）：顶点和三角形，描述角色的外形。顶点坐标是角色摆在某个固定姿态（通常是 T-pose：双臂水平张开）时的位置，这个姿态叫**绑定姿态**（bind pose）。
2. **骨骼**（skeleton，也叫 rig 的一部分）：一组关节和它们的父子关系。每个关节有自己的局部坐标系；骨骼也有一个绑定姿态，和网格对齐。
3. **蒙皮权重**（skin weights）：每个顶点对每个关节的权重，说明这个顶点“跟着哪几根骨头动、各跟多少”。
4. **动画曲线**：每个关节的旋转（根关节还有平移）随时间的变化，通常存成一串关键帧。

播放时，每一帧做同样的几步：从动画曲线里取出当前时刻每个关节的局部旋转；沿骨骼层级从根往下累乘，得到每个关节的全局变换（**正向运动学**，第 3 节）；乘上绑定姿态的逆，得到每个关节的“蒙皮矩阵”；每个顶点按自己的权重把几个蒙皮矩阵混合起来，变换到新的位置（**蒙皮**，第 4 节）。

<figure class="an-fig">
<svg viewBox="0 0 780 300" role="img" aria-label="骨骼动画的总览：四种资产，以及每一帧从动画曲线到变形网格的计算流程">
  <defs><marker id="ana" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="20" y="24" class="ttl">建模阶段做好（不随时间变）</text>
  <rect x="20" y="36" width="200" height="50" rx="7" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="34" y="57">① 网格</text><text x="34" y="75" class="sm">绑定姿态下的顶点 v、三角形</text>
  <rect x="20" y="96" width="200" height="50" rx="7" fill="#fff4e5" stroke="#b5651d"/>
  <text x="34" y="117">② 骨骼</text><text x="34" y="135" class="sm">关节层级、绑定姿态 B_j</text>
  <rect x="20" y="156" width="200" height="50" rx="7" fill="#fdecef" stroke="#d1495b"/>
  <text x="34" y="177">③ 蒙皮权重</text><text x="34" y="195" class="sm">每个顶点对每个关节 w_ij</text>
  <text x="20" y="236" class="ttl">动画（随时间变）</text>
  <rect x="20" y="246" width="200" height="44" rx="7" fill="#e8f5f3" stroke="#00798c"/>
  <text x="34" y="266">④ 动画曲线</text><text x="34" y="283" class="sm">每个关节的旋转关键帧</text>
  <line x1="250" y1="20" x2="250" y2="290" stroke="#e4e7ec"/>
  <text x="270" y="24" class="ttl">每一帧（时刻 t）</text>
  <rect x="270" y="246" width="150" height="44" rx="7" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="345" y="265" text-anchor="middle">采样 + 插值</text><text x="345" y="282" text-anchor="middle" class="sm">局部旋转 R_j(t)</text>
  <line x1="220" y1="268" x2="268" y2="268" stroke="#667085" marker-end="url(#ana)"/>
  <rect x="270" y="156" width="150" height="50" rx="7" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="345" y="177" text-anchor="middle">正向运动学</text><text x="345" y="195" text-anchor="middle" class="sm">G_j = G_p(j) · L_j</text>
  <line x1="345" y1="246" x2="345" y2="208" stroke="#667085" marker-end="url(#ana)"/>
  <line x1="220" y1="121" x2="300" y2="154" stroke="#667085" marker-end="url(#ana)"/>
  <rect x="270" y="66" width="150" height="50" rx="7" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="345" y="87" text-anchor="middle">蒙皮矩阵</text><text x="345" y="105" text-anchor="middle" class="sm">M_j = G_j · B_j⁻¹</text>
  <line x1="345" y1="156" x2="345" y2="118" stroke="#667085" marker-end="url(#ana)"/>
  <rect x="460" y="66" width="150" height="50" rx="7" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="535" y="87" text-anchor="middle">蒙皮</text><text x="535" y="105" text-anchor="middle" class="sm">v′ = Σ_j w_ij M_j v</text>
  <line x1="420" y1="91" x2="458" y2="91" stroke="#667085" marker-end="url(#ana)"/>
  <path d="M220 60 C 380 30, 470 30, 520 64" fill="none" stroke="#667085" marker-end="url(#ana)"/>
  <path d="M220 176 L240 176 L240 136 L520 136 L520 120" fill="none" stroke="#667085" marker-end="url(#ana)"/>
  <rect x="640" y="66" width="120" height="50" rx="7" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="700" y="87" text-anchor="middle">变形后的网格</text><text x="700" y="105" text-anchor="middle" class="sm">送去渲染</text>
  <line x1="610" y1="91" x2="638" y2="91" stroke="#667085" marker-end="url(#ana)"/>
  <g transform="translate(470,170)">
    <text x="0" y="0" class="sm">例：手臂，肘关节转 90°</text>
    <rect x="0" y="40" width="90" height="26" rx="12" fill="#cfe0fb" stroke="#2a6fdb"/>
    <rect x="80" y="40" width="90" height="26" rx="12" fill="#f6c6cf" stroke="#d1495b"/>
    <circle cx="85" cy="53" r="3.5" fill="#202124"/>
    <text x="10" y="90" class="sm">绑定姿态</text>
    <rect x="200" y="62" width="90" height="26" rx="12" fill="#cfe0fb" stroke="#2a6fdb"/>
    <rect x="272" y="0" width="26" height="80" rx="12" fill="#f6c6cf" stroke="#d1495b"/>
    <circle cx="285" cy="75" r="3.5" fill="#202124"/>
    <text x="200" y="110" class="sm">动画姿态</text>
    <line x1="175" y1="53" x2="198" y2="60" stroke="#667085" marker-end="url(#ana)"/>
  </g>
</svg>
<figcaption>骨骼动画的组成。左边是角色的四种资产，右边是每一帧的计算（采样插值见第 9 节，正向运动学见第 3 节，蒙皮矩阵见第 3.4 节，蒙皮见第 4 节）：前三样在建模阶段做好，每帧只有动画曲线给出的关节旋转在变。蓝色、红色分别表示主要跟随上臂、前臂的部分。</figcaption>
</figure>

### 1.3 骨骼、蒙皮和 blend shape 各解决什么

上面每一步都是在回答一个具体的问题，也对应本文的几章：

- **骨骼**回答“怎样把几万个顶点的运动压成几十个自由度”。关节排成一棵树，每个关节只存相对父关节的局部变换，转一下肩膀，肘、腕、手指都跟着动；沿着树从根往下累乘，就得到每个关节在模型空间里的位置和朝向（正向运动学，[第 3 章](#3-骨骼与层级)）。
- **蒙皮**回答“骨头动了，顶点怎么跟”。刚性地让每个顶点只跟一根骨头，肘部的三角形会被撕开；让关节附近的顶点按权重跟随几根骨头，再加权平均，就是线性混合蒙皮（LBS，[第 4 章](#4-线性混合蒙皮)）。权重可以手绘，也可以自动算（[第 5 章](#5-蒙皮权重从哪里来)）。
- **蒙皮的代价**：加权平均在关节弯曲时会让皮肤向骨头塌下去，手臂弯 90° 时肘部内侧的厚度只剩 0.707 倍（[第 4.6 节](#46-数值示例两根骨头的手臂)的手算）。对偶四元数蒙皮（DQS）用平均“变换”代替平均“矩阵”来修这个问题，但会带来别的毛病（[第 6 章](#6-lbs-的缺陷和对偶四元数蒙皮)、[第 7 章](#7-实验圆柱上的-lbs-和-dqs)）。
- **blend shape**回答“骨头表达不了的形变怎么办”。表情、肌肉的鼓起、关节处的褶皱没有自然的骨头可以驱动，就直接存几组顶点位移，按系数线性叠加；按姿态自动驱动的修正形状和 SMPL 也建立在它之上（[第 8 章](#8-形变的其他来源)）。它在绑定姿态下叠加，之后再做蒙皮。
- **动画曲线**回答“关节怎样随时间变化”：关键帧和插值、动画混合（[第 9 章](#9-动画关键帧和插值)）。反过来，IK 在已知手要到的位置时求关节角（[第 10 章](#10-逆向运动学)）；retargeting 把一段动作搬到另一副骨骼上（[第 11 章](#11-retargeting)）；数据怎样存进 BVH 和 glTF 在[第 12 章](#12-数据和格式)。

把它们串起来，每一帧是同一条流水线：动画曲线采样出当前每个关节的局部旋转；正向运动学得到全局变换；乘逆绑定矩阵得到蒙皮矩阵；顶点（如果有 blend shape，先叠加位移）按权重混合蒙皮矩阵，得到新的位置，送去渲染。上图右半部分就是这条流水线。

### 1.4 读完应该知道什么

读完本文，应该能回答：

- 为什么要存逆绑定矩阵，$$M_j = G_j B_j^{-1}$$ 在绑定姿态下为什么是单位矩阵；
- LBS 的公式、权重的约束，以及为什么它在关节处塌陷、DQS 为什么能修；
- blend shape 和蒙皮各管什么形变，SMPL 怎样把它们串起来；
- 动画怎样插值和混合，IK 的几种算法各自的取舍，retargeting 为什么不能直接拷贝关节旋转。

后面各章的顺序见上面的路线表，从符号约定（[第 2 章](#2-符号约定)）开始。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$v,\ v'$$ | 顶点在绑定姿态 / 动画姿态下的位置（模型空间），**列向量**；乘 $$4\times4$$ 矩阵时补成齐次坐标 $$(v, 1)$$ | `V` | `(N, 3)` |
| $$N,\ K$$ | 顶点数、关节数 | `len(V)`、`len(skel)` | |
| $$j,\ p(j)$$ | 关节编号和它的父关节；根关节 $$p = -1$$，父关节的编号总比子关节小 | `parents` | `(K,)` |
| $$L_j = \begin{pmatrix}R_j & t_j\\ 0 & 1\end{pmatrix}$$ | 关节 $$j$$ 的**局部变换**：关节 $$j$$ 的坐标系 → 父关节的坐标系 | `L` | `(K, 4, 4)` |
| $$G_j$$ | 关节 $$j$$ 的**全局变换**：关节 $$j$$ 的坐标系 → 模型空间 | `G` | `(K, 4, 4)` |
| $$B_j$$、$$B_j^{-1}$$ | 绑定姿态下的 $$G_j$$；它的逆叫**逆绑定矩阵** | `skel.bind()`、`B_inv` | `(K, 4, 4)` |
| $$M_j = G_j B_j^{-1}$$ | 蒙皮矩阵：把绑定姿态下的点搬到动画姿态 | `M` | `(K, 4, 4)` |
| $$w_{ij}$$，$$W$$ | 顶点 $$i$$ 对关节 $$j$$ 的蒙皮权重 | `W` | `(N, K)` |
| $$q = (w, x, y, z)$$；$$\hat q = q_r + \varepsilon q_d$$ | 四元数（实部在前，Hamilton 乘法）；对偶四元数 | `qr`、`qd` | `(K, 4)` |
| $$\theta,\ \beta$$ | 姿态参数（关节角）、形状参数（第 8.3 节 SMPL） | `theta`、`beta` | |
| $$J$$、$$e$$ | IK 的雅可比矩阵、末端误差（第 10.5 节） | `J`、`e` | `(2, n)`、`(2,)` |

和[三维基础篇的符号约定](/deep-learning/3d-basics/#2-符号约定)一样：列向量，旋转作用为 $$x' = Rx$$，复合时先做的写在右边；坐标系是右手系；四元数实部在前。注意 glTF 文件里的四元数是 $$(x, y, z, w)$$ 的顺序，读取时要换过来（第 12.3 节）。“模型空间”指角色自己的坐标系（原点通常在两脚之间的地面上），角色在世界里的位置再由一个整体变换给出，本文不区分模型空间和世界空间。另外，全站记号里 $$N$$ 是参数量、$$L$$ 是层数；本文的 $$N$$ 是顶点数，$$L_j$$ 是关节的局部变换。

## 3. 骨骼与层级

### 3.1 关节、骨头和层级

骨骼由**关节**（joint）组成。每个关节是一个局部坐标系：一个原点（关节的位置）和三根坐标轴（关节的朝向）。“骨头”（bone）指一个关节到它的子关节之间的那一段，只是一个直观的说法：在数据结构里存的是关节，骨头的长度和方向由子关节在父关节坐标系里的位置隐含地给出。很多软件（Blender、Maya）界面上画的是骨头，文件里存的仍然是关节的变换，所以下文“关节”和“骨头”混用，指的都是那个坐标系。

关节组成一棵**树**：除了根关节，每个关节有且只有一个父关节。父关节转动时，它下面的整棵子树跟着转：肩膀一转，肘、手腕、手指都跟着走。人形角色的根关节通常是骨盆（pelvis 或 hips），往上是脊椎、胸、颈、头，往两侧是肩、肘、腕，往下是髋、膝、踝。

<figure class="an-fig">
<svg viewBox="0 0 780 380" role="img" aria-label="人形骨架：左边是 T-pose 的关节位置，右边是同一副骨架的父子层级">
  <g stroke="#475467" stroke-width="2.2" fill="none">
    <path d="M170 210 L170 172 L170 136 L170 104 L170 74"/>
    <path d="M170 136 L215 116 L262 116 L308 116"/>
    <path d="M170 136 L125 116 L78 116 L32 116"/>
    <path d="M170 210 L192 220 L194 280 L196 336"/>
    <path d="M170 210 L148 220 L146 280 L144 336"/>
  </g>
  <g fill="#fff" stroke="#344054" stroke-width="1.4">
    <circle cx="170" cy="172" r="5"/><circle cx="170" cy="136" r="5"/><circle cx="170" cy="104" r="5"/><circle cx="170" cy="74" r="5"/>
    <circle cx="215" cy="116" r="5"/><circle cx="262" cy="116" r="5"/><circle cx="308" cy="116" r="5"/>
    <circle cx="125" cy="116" r="5"/><circle cx="78" cy="116" r="5"/><circle cx="32" cy="116" r="5"/>
    <circle cx="192" cy="220" r="5"/><circle cx="194" cy="280" r="5"/><circle cx="196" cy="336" r="5"/>
    <circle cx="148" cy="220" r="5"/><circle cx="146" cy="280" r="5"/><circle cx="144" cy="336" r="5"/>
  </g>
  <circle cx="170" cy="210" r="7" fill="#d1495b" stroke="#7a1f2c"/>
  <text x="182" y="206" class="sm" fill="#d1495b">0 骨盆（根）</text>
  <text x="162" y="176" class="sm" text-anchor="end">1 脊椎</text><text x="162" y="150" class="sm" text-anchor="end">2 胸</text>
  <text x="178" y="92" class="sm">3 颈</text><text x="178" y="70" class="sm">4 头</text>
  <text x="215" y="104" class="sm" text-anchor="middle">5 左肩</text><text x="262" y="104" class="sm" text-anchor="middle">6 左肘</text><text x="308" y="104" class="sm" text-anchor="middle">7 左腕</text>
  <text x="125" y="104" class="sm" text-anchor="middle">8 右肩</text><text x="78" y="104" class="sm" text-anchor="middle">9 右肘</text><text x="32" y="104" class="sm" text-anchor="middle">10 右腕</text>
  <text x="200" y="232" class="sm">11 左髋</text><text x="202" y="284" class="sm">12 左膝</text><text x="204" y="340" class="sm">13 左踝</text>
  <text x="140" y="232" class="sm" text-anchor="end">14 右髋</text><text x="138" y="284" class="sm" text-anchor="end">15 右膝</text><text x="136" y="340" class="sm" text-anchor="end">16 右踝</text>
  <text x="170" y="30" text-anchor="middle" class="ttl">T-pose（面朝读者）</text>
  <text x="170" y="48" text-anchor="middle" class="sm">角色的左侧在图的右边</text>
  <line x1="350" y1="20" x2="350" y2="370" stroke="#e4e7ec"/>
  <text x="370" y="30" class="ttl">层级（树）</text>
  <g stroke="#98a2b3" fill="none">
    <path d="M376 64 L376 186 M376 80 L388 80 M376 164 L388 164 M376 186 L388 186"/>
    <path d="M456 86 L456 142 M456 98 L466 98 M456 120 L466 120 M456 142 L466 142"/>
  </g>
  <text x="370" y="58" style="fill:#d1495b">0 骨盆</text>
  <text x="392" y="84">1 脊椎 → 2 胸</text>
  <text x="470" y="102">3 颈 → 4 头</text>
  <text x="470" y="124">5 左肩 → 6 左肘 → 7 左腕</text>
  <text x="470" y="146">8 右肩 → 9 右肘 → 10 右腕</text>
  <text x="392" y="168">11 左髋 → 12 左膝 → 13 左踝</text>
  <text x="392" y="190">14 右髋 → 15 右膝 → 16 右踝</text>
  <text x="370" y="226" class="sm">存储：每个关节记它的父关节，父关节排在前面</text>
  <text x="370" y="246" class="mono">parents = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9,</text>
  <text x="447" y="264" class="mono">0, 11, 12, 0, 14, 15]</text>
  <text x="370" y="296" class="sm">每个关节存一个局部变换 L_j（相对父关节）：</text>
  <text x="370" y="316" class="sm">平移 = 绑定姿态下关节在父坐标系里的位置（骨长和方向），</text>
  <text x="370" y="336" class="sm">旋转 = 动画要改的部分。按 parents 的顺序从根往下累乘，</text>
  <text x="370" y="356" class="sm">就得到每个关节的全局变换 G_j（第 3.3 节）。</text>
</svg>
<figcaption>一副 17 个关节的人形骨架。左：T-pose 下各关节的位置，红色是根关节；右：同一副骨架的父子层级和它在数组里的存法。真实的骨架还有手指、脚趾、面部关节，SMPL 有 24 个（第 8.3 节），游戏角色常有 50–200 个。</figcaption>
</figure>

### 3.2 局部变换和全局变换

每个关节 $$j$$ 存一个**局部变换** $$L_j$$：关节 $$j$$ 的坐标系相对于它父关节坐标系的位置和朝向。用[三维基础篇第 3.4 节](/deep-learning/3d-basics/#34-谁到谁变换的命名)的命名，$$L_j = T_{j \to p(j)}$$：给定一个点在关节 $$j$$ 坐标系里的坐标，左乘 $$L_j$$ 得到它在父关节坐标系里的坐标。

<span id="eq-1"></span>

$$
L_j = \begin{pmatrix} R_j & t_j \\ 0^\top & 1\end{pmatrix}
\tag{1}
$$

平移 $$t_j$$ 是关节 $$j$$ 的原点在父坐标系里的位置，也就是“父骨头”的长度和方向，绝大多数骨骼动画里它是常数（骨头不会变长）；旋转 $$R_j$$ 是这个关节相对父关节的转动，动画改的就是它。根关节的父坐标系就是模型空间，它的平移随时间变化，表示整个角色在移动。

**全局变换** $$G_j$$ 是关节 $$j$$ 的坐标系相对于模型空间的变换，$$G_j = T_{j \to \text{model}}$$。它的平移部分就是关节在模型空间里的位置，旋转部分的三列是关节三根坐标轴在模型空间里的方向（[三维基础篇第 3.4 节](/deep-learning/3d-basics/#34-谁到谁变换的命名)对 $$T_{\text{c2w}}$$ 的解释在这里完全适用）。

### 3.3 正向运动学

由局部变换求全局变换，只要按下标约分的规则一路乘上去：$$T_{j \to \text{model}} = T_{p(j) \to \text{model}}\, T_{j \to p(j)}$$，即

<span id="eq-2"></span>

$$
G_j = G_{p(j)}\, L_j, \qquad G_{\text{root}} = L_{\text{root}}
\tag{2}
$$

这就是**正向运动学**（forward kinematics，FK）：给定所有关节的角度，求每个关节（以及手、脚这类末端）在哪里。展开来看，左手腕的全局变换是 $$G_7 = L_0 L_1 L_2 L_5 L_6 L_7$$，从根一路乘到自己。只要按父关节在前的顺序遍历数组，每个 $$G_{p(j)}$$ 在用到时已经算好，一次循环就够了：

```python
    def fk(self, rot=None, root_t=None):
        """Forward kinematics, eq. (2) of the post: G[j] = G[parent(j)] @ L[j]."""
        if rot is None:
            rot = np.tile(np.eye(3), (len(self), 1, 1))
        L = self.local_transforms(rot, root_t)
        G = np.empty_like(L)
        for j, p in enumerate(self.parents):
            G[..., j, :, :] = L[..., j, :, :] if p < 0 else G[..., p, :, :] @ L[..., j, :, :]
        return G
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–4 行**：当不传入动画旋转 `rot` 时，用 `np.tile(np.eye(3), (len(self), 1, 1))` 为全部 $$K$$ 个关节生成单位旋转矩阵，此时 `fk()` 算出的就是绑定姿态的全局变换 $$B_j$$。
- **第 5 行**：调用 `self.local_transforms(rot, root_t)` 按 [式 (1)](#eq-1) 组装所有关节的 $$4\times 4$$ 局部变换矩阵 `L`（形状 `(..., K, 4, 4)`），内部会把绑定局部旋转 `rest_rot` 与动画旋转 `rot` 相乘并填上固定的骨头偏移 `offsets`（以及根平移 `root_t`）。
- **第 6 行**：预分配与 `L` 同形状的全局变换数组 `G`，支持前置任意批量维（例如多帧动画 `(T, K, 4, 4)` 一次并行算完）。
- **第 7–8 行**：按 `self.parents` 从 0 到 $$K-1$$ 遍历。因为骨架数组已按“父关节编号小于子关节”的拓扑顺序排列，计算关节 `j` 时父关节 `G[..., p, :, :]` 必然已就绪：根关节（`p < 0`）直接取 `L[..., j, :, :]`，其余关节执行矩阵乘法 `G[..., p, :, :] @ L[..., j, :, :]`，与 [式 (2)](#eq-2) 的 $$G_j = G_{p(j)} L_j$$ 严格对应。

</details>

`local_transforms` 按 [式 (1)](#eq-1) 拼出 $$L_j$$：旋转是“绑定姿态下的局部旋转”乘上“动画给的旋转”`rot[j]`（第 3.5 节解释为什么要分开这两部分），平移是固定的 `offsets[j]`，根关节再加上 `root_t`。完整的 `Skeleton` 类见 `rig.py`。

**FK 为什么要按层级累乘，而不是每个关节直接存全局变换？** 因为动画描述的是“相对父关节转了多少”：肘关节弯 30° 是相对上臂说的，不管上臂此刻指向哪里。如果直接存全局旋转，抬一下肩膀就得改肩膀以下所有关节的数据，插值、混合、retargeting 也都会出问题（第 9.3 节）。

### 3.4 绑定姿态和逆绑定矩阵

网格的顶点坐标 $$v$$ 是在模型空间里、角色处于**绑定姿态**时测量的。骨骼在绑定姿态下的全局变换记作 $$B_j$$（就是所有动画旋转都为单位矩阵时 [式 (2)](#eq-2) 的结果）。现在的问题是：骨骼摆成新的姿态 $$G_j$$ 之后，一个“完全跟着关节 $$j$$ 走”的顶点应该到哪里？

答案分两步。第一步，算出这个顶点在关节 $$j$$ 坐标系里的坐标。绑定姿态下 $$B_j = T_{j \to \text{model}}$$，所以反过来用它的逆：

<span id="eq-3"></span>

$$
v^{(j)} = B_j^{-1}\, v
\tag{3}
$$

$$v^{(j)}$$ 是“顶点相对关节 $$j$$ 的位置”。顶点刚性地跟着关节动，意思就是这个相对位置不变。第二步，用新的全局变换把它放回模型空间：

<span id="eq-4"></span>

$$
v' = G_j\, v^{(j)} = \underbrace{G_j\, B_j^{-1}}_{M_j}\, v
\tag{4}
$$

$$B_j^{-1}$$ 就是**逆绑定矩阵**（inverse bind matrix），$$M_j = G_j B_j^{-1}$$ 叫这个关节的**蒙皮矩阵**。按下标读：$$B_j^{-1} = T_{\text{model(bind)} \to j}$$，$$G_j = T_{j \to \text{model(pose)}}$$，乘起来是“从绑定姿态的模型空间到当前姿态的模型空间”，中间的 $$j$$ 约掉了。

几个性质：

- **绑定姿态下 $$M_j = I$$**：$$G_j = B_j$$，顶点不动。这是检查蒙皮代码最简单的办法。
- **为什么要存逆绑定矩阵**：顶点不是存在各关节的局部坐标系里的，而是存在模型空间里（一个顶点可能同时属于几个关节，只能存一份坐标）。没有 $$B_j^{-1}$$，$$G_j v$$ 会把模型空间的坐标当成关节局部坐标来用：在[第 4.6 节](#46-数值示例两根骨头的手臂)的例子里，$$G_1 v$$ 把 $$(2, 0.5)$$ 当成“前臂坐标系里的点”，结果会多平移一个上臂的长度。
- **为什么不每帧现算**：$$B_j$$ 只取决于绑定姿态，是常数，所以建模时算一次求逆存起来。glTF 的 `inverseBindMatrices` 存的就是它（第 12.3 节）。另一个原因是精度和灵活性：美术有时会在绑定后调整骨骼的“当前”默认姿态，而蒙皮关系应该固定在绑定那一刻。
- **$$M_j$$ 也是刚体变换**：它把绑定姿态的关节 $$j$$ 坐标系整体搬到当前姿态的位置。[第 4.6 节](#46-数值示例两根骨头的手臂)的例子里，$$M_1$$ 是“绕肘关节 $$(2, 0)$$ 转 90°”，即 $$T(2,0)\,R(90°)\,T(-2,0)$$。

<figure class="an-fig">
<svg viewBox="0 0 780 260" role="img" aria-label="绑定姿态和动画姿态：关节的局部坐标系、逆绑定矩阵把顶点变到关节局部坐标，再用全局变换放回去">
  <defs>
    <marker id="anx" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#d1495b"/></marker>
    <marker id="any" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2e8b57"/></marker>
  </defs>
  <text x="20" y="24" class="ttl">绑定姿态（G_j = B_j）</text>
  <line x1="60" y1="190" x2="200" y2="190" stroke="#98a2b3" stroke-width="10" stroke-linecap="round"/>
  <line x1="200" y1="190" x2="330" y2="190" stroke="#f0b3bd" stroke-width="10" stroke-linecap="round"/>
  <g stroke-width="1.8">
    <line x1="60" y1="190" x2="90" y2="190" stroke="#d1495b" marker-end="url(#anx)"/><line x1="60" y1="190" x2="60" y2="160" stroke="#2e8b57" marker-end="url(#any)"/>
    <line x1="200" y1="190" x2="230" y2="190" stroke="#d1495b" marker-end="url(#anx)"/><line x1="200" y1="190" x2="200" y2="160" stroke="#2e8b57" marker-end="url(#any)"/>
    <line x1="330" y1="190" x2="360" y2="190" stroke="#d1495b" marker-end="url(#anx)"/><line x1="330" y1="190" x2="330" y2="160" stroke="#2e8b57" marker-end="url(#any)"/>
  </g>
  <circle cx="60" cy="190" r="4.5" fill="#344054"/><circle cx="200" cy="190" r="4.5" fill="#344054"/><circle cx="330" cy="190" r="4.5" fill="#344054"/>
  <text x="60" y="214" class="sm" text-anchor="middle">肩 j=0</text><text x="200" y="214" class="sm" text-anchor="middle">肘 j=1</text><text x="330" y="214" class="sm" text-anchor="middle">腕 j=2</text>
  <circle cx="225" cy="168" r="5" fill="#b5651d"/>
  <text x="236" y="160" class="sm" fill="#b5651d">顶点 v（模型空间坐标）</text>
  <text x="20" y="236" class="sm">B₁⁻¹ v：顶点在肘关节坐标系里的坐标，</text><text x="20" y="252" class="sm">绑定后就固定不变</text>
  <line x1="395" y1="20" x2="395" y2="250" stroke="#e4e7ec"/>
  <text x="410" y="24" class="ttl">动画姿态（肩抬 15°，肘再弯 65°）</text>
  <line x1="450" y1="210" x2="585.2" y2="173.8" stroke="#98a2b3" stroke-width="10" stroke-linecap="round"/>
  <line x1="585.2" y1="173.8" x2="606" y2="55.6" stroke="#f0b3bd" stroke-width="10" stroke-linecap="round"/>
  <g stroke-width="1.8">
    <line x1="450" y1="210" x2="479" y2="202.2" stroke="#d1495b" marker-end="url(#anx)"/><line x1="450" y1="210" x2="442.2" y2="181" stroke="#2e8b57" marker-end="url(#any)"/>
    <line x1="585.2" y1="173.8" x2="590.4" y2="144.3" stroke="#d1495b" marker-end="url(#anx)"/><line x1="585.2" y1="173.8" x2="555.7" y2="168.6" stroke="#2e8b57" marker-end="url(#any)"/>
    <line x1="606" y1="55.6" x2="611.2" y2="26.1" stroke="#d1495b" marker-end="url(#anx)"/><line x1="606" y1="55.6" x2="576.5" y2="50.4" stroke="#2e8b57" marker-end="url(#any)"/>
  </g>
  <circle cx="450" cy="210" r="4.5" fill="#344054"/><circle cx="585.2" cy="173.8" r="4.5" fill="#344054"/><circle cx="606" cy="55.6" r="4.5" fill="#344054"/>
  <circle cx="565.3" cy="160.1" r="5" fill="#b5651d"/>
  <text x="604" y="188" class="sm">G₁ = G₀ L₁</text>
  <text x="472" y="232" class="sm">G₀ = L₀（根）</text>
  <text x="620" y="70" class="sm">G₂ = G₁ L₂</text>
  <text x="640" y="140" class="sm" fill="#b5651d">v′ = G₁ (B₁⁻¹ v)</text>
  <text x="640" y="158" class="sm" fill="#b5651d">   = M₁ v</text>
  <text x="410" y="252" class="sm">红 = 关节的 x 轴（沿骨头），绿 = y 轴</text>
</svg>
<figcaption>左：绑定姿态下每个关节的局部坐标系和一个只跟随肘关节的顶点；右：动画姿态。顶点在肘关节坐标系里的坐标不变，所以动画后它的位置是 G₁ B₁⁻¹ v。肩关节转动时，肘和腕的坐标系跟着它整体转动，这就是层级的作用。</figcaption>
</figure>

### 3.5 关节的局部坐标系和绑定姿态的局部旋转

上面假设了绑定姿态下所有关节的局部旋转都是单位矩阵，即每个关节的坐标轴都和模型空间对齐。实际的骨骼往往不是这样：Blender 约定每根骨头的局部 y 轴沿骨头方向，Maya 常用 x 轴沿骨头；A-pose 的角色手臂斜向下，肩关节在绑定姿态下就带着一个旋转。所以一个关节的局部旋转通常拆成两部分：

$$
R_j = R_j^{\text{rest}}\, R_j^{\text{anim}}
$$

$$R_j^{\text{rest}}$$ 是绑定姿态下这个关节相对父关节的旋转（建模时确定），$$R_j^{\text{anim}}$$ 是动画在它基础上加的旋转。代码里的 `rest_rot @ rot` 就是这个乘积。不同的软件、不同的文件格式对这件事的处理不同：有的把 $$R^{\text{rest}}$$ 合进每一帧的局部旋转里一起存（glTF 的节点存的是完整的局部 TRS），有的单独存（FBX 有 pre-rotation），BVH 则要求绑定姿态的局部旋转为零、轴和世界对齐（第 12.1 节）。

这件事看起来只是记账方式不同，却是 retargeting 最大的麻烦来源：同样“肘关节绕局部 z 轴转 30°”，在两副局部轴朝向不同的骨骼上是完全不同的动作（第 11 节）。

> **易错点**
>
> 1. **局部变换的方向。** $$L_j$$ 是“子到父”，$$G_j = G_{p(j)} L_j$$；写成 $$L_j G_{p(j)}$$ 在列向量约定下是错的。用行向量的引擎（如 DirectX 风格的代码）把一切转置，乘法顺序也反过来。
> 2. **忘了逆绑定矩阵**，或者用当前帧的 $$G_j$$ 代替 $$B_j$$ 求逆。症状是绑定姿态下网格就已经错位（应该恰好不动）。
> 3. **数组顺序。** FK 的一次循环要求父关节排在子关节前面；从文件读进来的关节顺序不一定满足，要先做一次拓扑排序。

## 4. 线性混合蒙皮

### 4.1 从一根骨头到多根骨头

如果每个顶点只跟一根骨头走，按 [式 (4)](#eq-4) 就够了，这叫**刚性蒙皮**。它适合机器人这种由刚性零件组成的角色，用在人身上则会在关节处裂开：上臂的顶点和前臂的顶点各转各的，肘部的三角形被撕开或互相穿插。

关节附近的皮肤应该介于两根骨头之间：越靠近上臂，越像上臂那样动。最简单的做法就是[第 4.6 节](#46-数值示例两根骨头的手臂)手算的那样，把顶点跟随每根骨头得到的位置**加权平均**。

### 4.2 公式和推导

给顶点 $$i$$ 一组权重 $$w_{i1}, \dots, w_{iK}$$。它跟随关节 $$j$$ 时的位置是 $$M_j v_i$$（[式 (4)](#eq-4)），加权平均得到**线性混合蒙皮**（linear blend skinning，LBS）：

<span id="eq-5"></span>

$$
v_i' = \sum_{j=1}^{K} w_{ij}\, M_j\, v_i = \Big(\sum_{j=1}^{K} w_{ij}\, G_j B_j^{-1}\Big)\, v_i
\tag{5}
$$

右边那一步用了矩阵乘法的线性：先把几个 $$4\times4$$ 蒙皮矩阵按权重加起来，得到这个顶点专属的一个矩阵 $$A_i = \sum_j w_{ij} M_j$$，再乘一次 $$v_i$$。这是 LBS 快的原因：每个顶点只是几次矩阵加法和一次矩阵乘向量，各顶点互相独立，在 GPU 的顶点着色器里并行算（第 13.1 节）。

LBS 在不同的书和软件里有很多名字：skeletal subspace deformation（SSD）、enveloping、smooth skinning，指的是同一个公式。它通常被追溯到 Magnenat-Thalmann 等人 1988 年的工作 [[1]](#ref-1)，之后在游戏和电影里沿用至今；SMPL 这样的现代人体模型的骨架部分仍然是它（第 8.3 节）。

### 4.3 权重的约束

$$w_{ij}$$ 就是**蒙皮权重**。直观地说，它是“关节 $$j$$ 对顶点 $$i$$ 的影响力”：上臂中段的顶点对上臂的权重是 1、对其他骨头是 0；肘部的顶点在上臂和前臂之间平滑过渡。下图是第 7 节实验用的圆柱“手臂”上，权重沿长度方向的变化：

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/skin_weights.png" alt="圆柱上两根骨头的蒙皮权重沿长度方向的变化">
<figcaption>两根骨头的圆柱（长 4，关节在 x = 2）上的蒙皮权重。灰色区间是过渡区（宽 1）：w₀ 从 1 平滑地降到 0，w₁ 从 0 升到 1，两者之和处处为 1。曲线用 smoothstep 3s² − 2s³，两端斜率为 0，过渡更柔和。</figcaption>
</figure>

权重要满足三条约束：

<span id="eq-6"></span>

$$
w_{ij} \ge 0,\qquad \sum_{j} w_{ij} = 1,\qquad \#\{j : w_{ij} > 0\} \le 4
\tag{6}
$$

**和为 1（partition of unity）。** 设想整个角色一起平移或转动，所有关节的蒙皮矩阵都等于同一个刚体变换 $$T$$。这时每个顶点也应该做同样的变换：$$v' = \sum_j w_{ij} T v = (\sum_j w_{ij})\, T v$$，只有权重和为 1 才等于 $$Tv$$。和不为 1 时，平移会被放大或缩小：权重和是 0.9 的顶点在角色走出 10 米后会落后 1 米。在齐次坐标下也可以这样看：$$A_i$$ 的最后一行是 $$(0, 0, 0, \sum_j w_{ij})$$，和不为 1 时它就不是仿射变换了。

**非负。** 负权重意味着骨头往左转、顶点往右走，这在物理上没有意义，而且会放大其他骨头的运动（因为和为 1，有负的就有大于 1 的），让形变难以预测。凸组合（非负且和为 1）保证了 $$v'$$ 落在各个 $$M_j v$$ 围成的凸包里，不会“飞出去”。

**稀疏：每个顶点最多 4 根骨头。** 这条不是数学要求，而是工程约定，原因有三：

1. **GPU 的数据布局**。每个顶点的骨骼编号和权重作为两个 4 维的顶点属性传给着色器，正好是一个 `ivec4` 和一个 `vec4`。glTF 规定每组 `JOINTS_n` / `WEIGHTS_n` 是 4 个分量 [[13]](#ref-13)，要更多就再加一组 `JOINTS_1`；很多游戏引擎默认也只用 4 个（可以调高）。
2. **计算和带宽**。每个顶点要混合的矩阵数正比于影响它的骨头数；几万个顶点、每帧都算，4 和 20 的差别很明显。
3. **局部性**。一个顶点本来就只该受附近几根骨头影响；脚踝的运动不应该让肩膀的皮肤动。限制个数相当于强制局部性，也让权重更好调。

实际工具里的做法是：先算出（或画出）每个顶点对所有骨头的权重，只保留最大的 4 个，再重新归一化让和为 1。SMPL 也是这样，它的 6890 个顶点、24 个关节，每个顶点最多受 4 个关节影响 [[8]](#ref-8)。

### 4.4 实现

#### 最小版本

把[第 4.6 节](#46-数值示例两根骨头的手臂)的手算写成代码。用 $$3\times3$$ 的二维齐次矩阵表示每个关节的变换；“逆绑定矩阵”这一步在这个例子里看起来多余（上臂在原点，前臂的绑定变换只是平移），第 3.4 节解释它为什么必不可少：

```python
import numpy as np

def rot(deg):                                    # 二维旋转矩阵
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

def T(R=np.eye(2), t=(0, 0)):                    # 3x3 齐次变换 [[R, t], [0, 1]]
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = R, t
    return M

# 上臂是关节 0（在原点），前臂是关节 1（在上臂坐标系里的 (2, 0) 处）
L_bind = [T(), T(t=(2, 0))]                      # 绑定姿态的局部变换
L_pose = [T(), T(rot(90), (2, 0))]               # 动画姿态：肘关节转 90°

def fk(L):                                       # 正向运动学：G_1 = G_0 L_1
    return [L[0], L[0] @ L[1]]

B, G = fk(L_bind), fk(L_pose)
M = [G[j] @ np.linalg.inv(B[j]) for j in range(2)]  # 蒙皮矩阵 M_j = G_j B_j^-1

v = np.array([2.0, 0.5, 1.0])                    # 肘部上方的一个顶点（齐次坐标）
w = [0.5, 0.5]                                   # 它对两根骨头的权重
for j in range(2):
    print(f"只跟骨头 {j}:", (M[j] @ v)[:2].round(3))
v_lbs = sum(w[j] * (M[j] @ v) for j in range(2))   # 线性混合蒙皮
print("LBS:", v_lbs[:2].round(3), "到肘部的距离", np.linalg.norm(v_lbs[:2] - [2, 0]).round(3))
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–9 行**：构造二维旋转矩阵 `rot(deg)` 与 $$3\times 3$$ 齐次刚体变换矩阵 `T(R, t)`（对应三维 $$4\times 4$$ 齐次矩阵的二维版本，见[三维基础篇第 3.3 节](/deep-learning/3d-basics/#33-刚体变换和齐次坐标)）。
- **第 12–13 行**：定义两根骨头的局部变换：`L_bind` 中上臂在原点、前臂相对上臂平移 `(2, 0)`；`L_pose` 只在肘关节（关节 1）加上 90° 逆时针旋转。
- **第 15–16 行**：两骨头版本的正向运动学 `fk`，按 [式 (2)](#eq-2) 得到上臂全局变换 `L[0]` 与前臂全局变换 `L[0] @ L[1]`。
- **第 18–19 行**：分别算出绑定姿态 `B` 与当前姿态 `G`，再按 [式 (4)](#eq-4) 组装蒙皮矩阵 $$M_j = G_j B_j^{-1}$$。这一步把“模型空间绑定坐标 → 关节局部坐标 → 当前模型空间坐标”合并成一个 $$3\times 3$$ 矩阵。
- **第 21–26 行**：取肘部正上方的齐次顶点 `v = [2.0, 0.5, 1.0]`，分别打印它刚性跟随两根骨头后的位置 `[2.0, 0.5]` 与 `[1.5, 0.0]`，再按权重 `[0.5, 0.5]` 做线性加权（[式 (5)](#eq-5)），得到 `[1.75, 0.25]`——到肘部 `(2, 0)` 的距离从 `0.5` 缩为 `0.354`，直观复现了弯曲塌陷。

</details>

```text
只跟骨头 0: [2.  0.5]
只跟骨头 1: [1.5 0. ]
LBS: [1.75 0.25] 到肘部的距离 0.354
```

三维的完整实现（任意骨骼层级、批量顶点、对偶四元数蒙皮）在 `code/anim/`。

#### 完整版本

[式 (5)](#eq-5) 写成代码，先按权重混合矩阵，再乘顶点：

```python
def lbs(V, W, M):
    """Eq. (5): v' = sum_j w_j M_j v  (blend the matrices, then apply once)."""
    A = np.einsum("nj,jab->nab", W, M)                 # (N, 4, 4) per-vertex blended matrix
    return np.einsum("nab,nb->na", A[:, :3, :3], V) + A[:, :3, 3]
```

`W` 是 `(N, K)` 的稠密矩阵，大部分元素是 0；真实的实现只存每个顶点的 4 个编号和 4 个权重，循环 4 次。上面的写法对小网格更清楚。调用方式：

```python
skel = Skeleton(["upper", "lower"], [-1, 0], [[0, 0, 0], [L / 2, 0, 0]])
B_inv = inv_T(skel.bind())                       # 逆绑定矩阵，算一次

def pose(rot1):
    rot = np.stack([np.eye(3), rot1])
    return skel.fk(rot) @ B_inv                  # skinning matrices M_j = G_j B_j^-1

P = lbs(V, W, pose(rot_z(np.radians(90))))       # 肘关节绕 z 轴弯 90°
```

### 4.5 法向量怎样变换

渲染还需要每个顶点的法向量。刚体变换下法向量只需乘旋转部分，但 LBS 混合出的 $$A_i$$ 的 $$3\times3$$ 部分一般不是旋转矩阵（第 6.2 节），会带有缩放和剪切。这时法向量要乘它的**逆转置**：

<span id="eq-7"></span>

$$
n' \propto A_i^{-\top}\, n
\tag{7}
$$

推导：切向量 $$u$$（表面上两点之差）按 $$A u$$ 变换；变换后的法向量 $$n'$$ 要和所有变换后的切向量垂直，$$n'^\top A u = 0$$。取 $$n' = A^{-\top} n$$，则 $$n'^\top A u = n^\top A^{-1} A u = n^\top u = 0$$。乘完要重新归一化。第 6 节的代码检查里有一个例子：沿 x 轴拉长 3 倍时，按点的方式变换法向量，结果不再垂直于表面；按 [式 (7)](#eq-7) 变换则仍然垂直。实际的游戏引擎常常直接用 $$A_i$$ 变换法向量再归一化，权重平滑、混合矩阵接近旋转时误差很小，换来少一次求逆；如果网格还贴了切线空间法线贴图，切向量按 $$A_i$$ 变换、法向量按 $$A_i^{-\top}$$ 变换后再重构局部标架（见[UV 与贴图篇第 6.4 节](/deep-learning/uv-texture/#64-切线空间)）。

### 4.6 数值示例：两根骨头的手臂

先在二维里手算一遍，把前面的公式用在一个具体的例子上，后面各节的结论也都从它出发。一条手臂有两根骨头：上臂从肩关节（原点）到肘关节 $$(2, 0)$$，前臂从肘关节到手腕 $$(4, 0)$$。绑定姿态下手臂水平伸直。

取肘部正上方的一个顶点 $$v = (2, 0.5)$$。它正好在两根骨头的交界处，所以让它对两根骨头的权重各为 0.5。现在肘关节逆时针弯 90°（前臂朝上），上臂不动：

1. **只跟上臂**：上臂没动，顶点留在 $$(2, 0.5)$$。
2. **只跟前臂**：前臂绕肘关节 $$(2, 0)$$ 转 90°。顶点相对肘关节的位置是 $$(0, 0.5)$$，转 90° 后变成 $$(-0.5, 0)$$，加回肘关节得到 $$(1.5, 0)$$。
3. **各跟一半**（线性混合蒙皮）：$$0.5 \times (2, 0.5) + 0.5 \times (1.5, 0) = (1.75, 0.25)$$。

结果的位置有一个问题：它到肘关节的距离是 $$\sqrt{0.25^2 + 0.25^2} = 0.354$$，而原来是 0.5。手臂的皮肤在肘部内侧“瘪”了下去，厚度只剩 $$0.354 / 0.5 = 0.707 = \cos 45°$$。原因是两个位置都在以肘关节为圆心、半径 0.5 的圆上，它们的平均值却在这条圆弧的弦上，离圆心更近。这就是 LBS 在关节处体积塌陷的根源，第 6 节会推导出一般的结论（厚度按 $$\cos(\varphi/2)$$ 缩小），第 7 节在圆柱上定量验证。如果改为沿圆弧取中点（转 45°），得到 $$(1.646, 0.354)$$，到肘关节的距离仍是 0.5，这正是第 6.4 节对偶四元数蒙皮的做法。

## 5. 蒙皮权重从哪里来

权重决定了蒙皮的质量。同一副骨骼、同一个动画，权重画得好，肘部弯曲自然；画得不好，皮肤会被扯歪。权重的来源大致有五类，从手工到全自动。

### 5.1 手工绘制

传统做法是绑定师（rigger）在 Maya、Blender 里用“权重画笔”直接在网格上涂：选中一根骨头，网格按它的权重显示成冷暖色，画笔增加或减少权重，软件自动保持每个顶点的权重和为 1。这是质量最高、也最费人力的方法，一个复杂角色要画几天。下面几种自动方法通常给出初始权重，再由绑定师修。

### 5.2 按距离衰减

最朴素的自动方法：顶点离哪根骨头近，就跟哪根骨头走。对顶点 $$i$$ 算它到每根骨头（线段）的距离 $$d_{ij}$$，取

$$
w_{ij} \propto \frac{1}{d_{ij}^{\,p}}
$$

保留最大的 4 个并归一化。$$p$$ 越大，过渡越陡。`skinning.py` 里的 `distance_weights` 是这种方法。它的问题是只看欧氏距离，不看形状：手臂垂在身体旁边时，大腿外侧的顶点离手腕的骨头比离大腿骨还近，会被手腕带着走；两根手指之间也会互相“串门”。

### 5.3 热扩散（Pinocchio）

Baran 和 Popović [[5]](#ref-5) 的想法是把权重看成**在网格表面上扩散的热量**：把骨头 $$j$$ 当成热源，求热量在网格上的稳态分布，作为骨头 $$j$$ 的权重。热量只能沿着表面传播，不会从手腕跳到大腿，所以解决了距离衰减的“串门”问题。

具体地，对每根骨头 $$j$$ 解一个线性方程组

$$
(-\Delta + H)\, w_j = H\, p_j
$$

$$\Delta$$ 是网格上的离散拉普拉斯算子（衡量一个顶点的值和邻居平均值的差，让权重在表面上平滑）；$$H$$ 是对角矩阵，$$H_{ii} = 1/d(i)^2$$，$$d(i)$$ 是顶点 $$i$$ 到**最近的、且从顶点能直接看到的**骨头的距离；$$p_j$$ 的第 $$i$$ 个分量在骨头 $$j$$ 就是那根最近骨头时为 1，否则为 0。可以读成：每个顶点被最近的骨头以 $$1/d^2$$ 的强度“加热”，同时热量沿表面扩散。离骨头近的顶点几乎完全由它决定，远的顶点由扩散的结果决定，自然地在关节处平滑过渡。解出来的权重自动满足和为 1。Blender 的“自动权重”（Automatic Weights）就是这种方法。

### 5.4 有界双调和权重

Jacobson 等人 [[6]](#ref-6) 把“好的权重”写成一个优化问题：在网格（或它包住的体积）上求一组最光滑的函数，让它在每根骨头上取 1、在其他骨头上取 0，并且处处在 $$[0, 1]$$ 之间：

$$
\min_{w_j}\ \sum_j \frac{1}{2} \int_\Omega (\Delta w_j)^2 \, dV
\quad \text{s.t.}\quad w_j\big|_{H_k} = \delta_{jk},\quad 0 \le w_j \le 1
$$

$$\int (\Delta w)^2$$ 是双调和能量，惩罚“曲率的变化”，比只惩罚梯度的拉普拉斯能量更光滑。没有不等式约束时它有闭式解，但会出现负值和大于 1 的值（远处的顶点会被反向拉动）；加上界约束后是一个二次规划，作者用现成的 QP 求解器解，并发现每根骨头分开解、最后再归一化，结果和同时施加“和为 1”约束几乎一样。BBW 的另一个优点是“控制点”不一定是骨头，也可以是点或笼子（cage），所以它统一了骨骼蒙皮和其他交互形变。

### 5.5 从示例动画拟合

如果已经有角色在很多姿态下的网格（例如布料或肌肉模拟的结果、高质量的离线形变、4D 扫描），可以反过来**拟合**出权重，让 LBS 尽量重现这些示例。在骨骼和每个示例的骨头变换都已知时，这是一个很小的问题：[式 (5)](#eq-5) 对一个顶点的权重是**线性**的，

$$
\min_{w_i}\ \sum_{\text{示例 } s} \Big\lVert \sum_j w_{ij}\, M_j^{(s)} v_i - v_i^{(s)} \Big\rVert^2
\quad \text{s.t.}\quad w_i \ge 0,\ \ \mathbf 1^\top w_i = 1
$$

每个顶点独立地解一个只有 $$K$$ 个变量的带约束最小二乘（二次规划）。骨头只有几根时，可以枚举“哪些权重非零”的所有组合，在每个组合上用拉格朗日乘子解等式约束问题，留下可行且误差最小的解：

```python
def fit_weights(V, Ms, targets):
    """min_w sum_p |sum_j w_j M_pj v - y_p|^2  s.t. w >= 0, sum w = 1, for every vertex.
    Try every support set S (active-set enumeration; fine for a few bones), solve the
    equality-constrained problem on S in closed form, keep the best feasible solution."""
    Vh = np.c_[V, np.ones(len(V))]
    X = np.einsum("pjab,nb->pnja", np.stack(Ms), Vh)[..., :3]  # (P, N, J, 3): M_pj v
    Y = np.stack(targets)                                       # (P, N, 3)
    G = np.einsum("pnia,pnja->nij", X, X)                       # (N, J, J) Gram matrix
    h = np.einsum("pnja,pna->nj", X, Y)                         # (N, J)
    J = G.shape[1]
    best_w, best_f = np.zeros((len(V), J)), np.full(len(V), np.inf)
    for k in range(1, J + 1):
        for S in combinations(range(J), k):
            S = list(S)
            Gs, hs = G[:, S][:, :, S], h[:, S]
            # KKT system of: min w^T G w - 2 h^T w  s.t.  1^T w = 1
            K = np.zeros((len(V), k + 1, k + 1))
            K[:, :k, :k], K[:, :k, k], K[:, k, :k] = Gs + 1e-12 * np.eye(k), 1, 1
            rhs = np.concatenate([hs, np.ones((len(V), 1))], 1)
            w = np.linalg.solve(K, rhs[..., None])[:, :k, 0]
            f = np.einsum("ni,nij,nj->n", w, Gs, w) - 2 * (hs * w).sum(1)
            ok = (w >= -1e-12).all(1) & (f < best_f)
            best_f[ok] = f[ok]
            full = np.zeros((ok.sum(), J))
            full[:, S] = w[ok]
            best_w[ok] = np.clip(full, 0, None)
    return best_w
```

`fit_weights.py` 在一个三根骨头的圆柱（长 6，关节在 x = 2 和 4，2914 个顶点）上做了两个对照，12 个随机姿态（每个关节随机弯曲 ±90°、扭转 ±60°）用来拟合，另 12 个用来测试，全部在一秒内算完：

| 情形 | 示例从哪里来 | 结果 |
|---|---|---|
| A | LBS + 真实权重，再加标准差 0.002 的噪声（圆柱半径 0.5） | 权重的平均误差 0.0004、最大 0.005；测试姿态上和真实 LBS 的距离 0.0006 |
| B | DQS + 真实权重（LBS 做不出的形变） | 测试姿态上和 DQS 结果的距离：真实权重 0.02687，拟合的权重 0.02665，只好 0.8% |

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/fit_weights.png" alt="拟合的蒙皮权重和真实权重的对比，以及情形 B 的误差沿圆柱的分布">
<figcaption>左：情形 A 拟合出的权重（虚线）和真实权重（粗线）几乎重合。右：情形 B 中，LBS 和 DQS 的差距集中在两个关节附近（虚线 x = 2、4），换成拟合的权重几乎不变。</figcaption>
</figure>

情形 B 说明了一件重要的事：**LBS 的误差不是权重的问题**。在关节处，无论权重怎样取，LBS 都做不出“绕关节转过一个中间角度”的形变（第 6 节），拟合只能在误差的分配上做一点权衡。要修正它，需要换蒙皮方法（第 6.4 节）或者加修正形状（第 8.2 节）。

更一般的情形是骨头的变换也未知，只有一串网格动画，要同时求骨骼、每帧的骨头变换和权重。Le 和 Deng 的 SSDR [[7]](#ref-7) 交替地固定一组、优化另一组（固定变换时就是上面的问题），已经用在把布料和面部模拟“烘焙”成游戏引擎能播放的骨骼动画上。

## 6. LBS 的缺陷和对偶四元数蒙皮

### 6.1 糖纸扭曲和弯曲塌陷

LBS 有两个著名的缺陷，第 7 节的实验会定量地看到：

- **糖纸扭曲**（candy-wrapper）：前臂绕自己的长轴扭转（转动手腕时），关节附近的截面越拧越细，扭 180° 时缩成一个点，像糖纸的两头。
- **弯曲塌陷**（collapsing elbow）：关节弯曲时，内侧的皮肤向骨头塌下去，关节处的截面变薄，体积减少。[第 4.6 节](#46-数值示例两根骨头的手臂)的数值例子里，弯 90° 时肘部内侧的厚度只剩 0.707。

### 6.2 原因：旋转矩阵的线性组合不是旋转

两个缺陷有同一个数学原因。考虑关节处一个权重各为一半的顶点，两根骨头的蒙皮矩阵分别是 $$I$$（上臂不动）和绕关节、绕某根轴 $$n$$ 转 $$\varphi$$ 角的旋转 $$R(\varphi)$$（为了简单，把原点放在关节上）。LBS 给这个顶点的矩阵是

$$
A = \tfrac12 \big(I + R(\varphi)\big)
$$

在垂直于 $$n$$ 的平面里，旋转 $$R(\varphi)$$ 就是乘以复数 $$e^{i\varphi}$$，于是 $$A$$ 在这个平面里是乘以

$$
\tfrac12\big(1 + e^{i\varphi}\big) = e^{i\varphi/2} \cdot \tfrac12\big(e^{-i\varphi/2} + e^{i\varphi/2}\big) = \cos\frac{\varphi}{2}\ e^{i\varphi/2}
$$

即：先转 $$\varphi/2$$，再**缩放 $$\cos(\varphi/2)$$ 倍**；沿 $$n$$ 的方向不变。写成矩阵：

<span id="eq-8"></span>

$$
\tfrac12 \big(I + R(\varphi)\big) = R\big(\tfrac{\varphi}{2}\big)\,\Big(\cos\tfrac{\varphi}{2}\, (I - nn^\top) + nn^\top\Big),
\qquad \det A = \cos^2\frac{\varphi}{2}
\tag{8}
$$

两个旋转矩阵的平均，转角是中间值（这是对的），但多了一个缩放（这是错的）。几何上就是[第 4.6 节](#46-数值示例两根骨头的手臂)看到的“弦和弧”：两个点都在以关节为圆心的圆上，它们的平均落在弦的中点，离圆心近了 $$\cos(\varphi/2)$$ 倍。

<figure class="an-fig">
<svg viewBox="0 0 780 290" role="img" aria-label="LBS 取弦的中点，离关节变近；DQS 取弧的中点，距离不变。扭转 180 度时 LBS 的中点就是圆心">
  <text x="20" y="24" class="ttl">弯曲 φ = 120°：截面在弯曲平面内被压扁</text>
  <g transform="translate(40,0)">
  <circle cx="170" cy="180" r="110" fill="none" stroke="#d0d5dd" stroke-dasharray="4 3"/>
  <path d="M170 70 A110 110 0 0 0 74.74 235" fill="none" stroke="#00798c" stroke-width="2"/>
  <line x1="170" y1="70" x2="74.74" y2="235" stroke="#d1495b" stroke-width="1.6"/>
  <line x1="170" y1="180" x2="170" y2="70" stroke="#98a2b3"/>
  <line x1="170" y1="180" x2="74.74" y2="235" stroke="#98a2b3"/>
  <line x1="170" y1="180" x2="122.37" y2="152.5" stroke="#d1495b" stroke-dasharray="3 2"/>
  <circle cx="170" cy="180" r="4" fill="#344054"/><text x="180" y="196" class="sm">关节</text>
  <circle cx="170" cy="70" r="5" fill="#2a6fdb"/><text x="180" y="66" class="sm">M₀ v（跟上臂）</text>
  <circle cx="74.74" cy="235" r="5" fill="#2a6fdb"/><text x="60" y="258" class="sm">M₁ v（跟前臂）</text>
  <circle cx="122.37" cy="152.5" r="5.5" fill="#d1495b"/>
  <text x="210" y="140" class="sm" fill="#d1495b">LBS：弦的中点</text>
  <text x="210" y="156" class="sm" fill="#d1495b">到关节 r·cos(φ/2) = 0.5 r</text>
  <circle cx="74.74" cy="125" r="5.5" fill="#00798c"/>
  <text x="-30" y="118" class="sm" fill="#00798c">DQS：弧的中点</text>
  <text x="-30" y="132" class="sm" fill="#00798c">到关节仍是 r</text>
  </g>
  <line x1="400" y1="20" x2="400" y2="280" stroke="#e4e7ec"/>
  <text x="420" y="24" class="ttl">扭转 φ = 180°：沿骨头看过去的截面</text>
  <circle cx="560" cy="170" r="90" fill="none" stroke="#d0d5dd" stroke-dasharray="4 3"/>
  <line x1="560" y1="80" x2="560" y2="260" stroke="#d1495b" stroke-width="1.6"/>
  <path d="M560 80 A90 90 0 0 0 470 170" fill="none" stroke="#00798c" stroke-width="2"/>
  <circle cx="560" cy="80" r="5" fill="#2a6fdb"/><text x="572" y="78" class="sm">M₀ v</text>
  <circle cx="560" cy="260" r="5" fill="#2a6fdb"/><text x="572" y="266" class="sm">M₁ v（转了 180°）</text>
  <circle cx="560" cy="170" r="6" fill="#d1495b"/>
  <text x="572" y="166" class="sm" fill="#d1495b">LBS：两点平均 =</text>
  <text x="572" y="182" class="sm" fill="#d1495b">骨头轴线上的一点，</text>
  <text x="572" y="198" class="sm" fill="#d1495b">整圈缩成一点（糖纸）</text>
  <circle cx="470" cy="170" r="5.5" fill="#00798c"/>
  <text x="440" y="214" class="sm" fill="#00798c">DQS：转 90°，半径不变</text>
</svg>
<figcaption>LBS 的塌陷来自“平均两个旋转后的点”。左：弯曲时，权重各半的顶点落在弦的中点，离关节的距离按 cos(φ/2) 缩小。右：沿骨头轴线扭转 180° 时，截面上每个点和它的对径点平均，整圈缩到轴线上。DQS 混合的是变换本身，结果是绕关节转一半的角度，距离不变。</figcaption>
</figure>

把 $$n$$ 取成骨头的长轴，[式 (8)](#eq-8) 就是糖纸扭曲：截面整体缩小 $$\cos(\varphi/2)$$ 倍，$$\varphi = 180°$$ 时缩成一点。把 $$n$$ 取成垂直于骨头的轴（弯曲），截面在弯曲平面内的那个方向被压扁，就是弯曲塌陷。权重不是一半时，缩放因子是 $$\lvert (1-w) + w e^{i\varphi}\rvert$$，在 $$w = 1/2$$ 时最小。

这也解释了为什么第 5.5 节里调权重无济于事：只要两根骨头的转角不同，权重介于 0 和 1 之间的顶点就一定被缩放，缩放的大小只取决于转角和权重，权重只能决定“缩在哪里”。这个结论和[三维基础篇第 5 节](/deep-learning/3d-basics/#5-旋转的插值)的旋转插值是同一件事：旋转矩阵的线性插值不是旋转，要沿球面插值。

### 6.3 对偶四元数

修复的思路就是：不平均矩阵，而是平均“变换”本身，并保证平均的结果仍然是一个刚体变换。旋转部分可以用四元数做到（[三维基础篇第 4.3 节](/deep-learning/3d-basics/#43-四元数)）：几个单位四元数的加权和再归一化，仍是一个旋转，近似于 slerp。但刚体变换还有平移，而且平移和旋转是耦合的（绕关节转，关节不在原点）。**对偶四元数**（dual quaternion）把旋转和平移装进同一个代数对象里，让“加权平均再归一化”对整个刚体变换成立。

**对偶数**是 $$a + \varepsilon b$$，其中 $$\varepsilon$$ 是一个满足 $$\varepsilon^2 = 0$$ 的符号（就像复数的 $$i^2 = -1$$）。乘法 $$(a + \varepsilon b)(c + \varepsilon d) = ac + \varepsilon(ad + bc)$$，$$\varepsilon^2$$ 项消失。把 $$a, b$$ 换成四元数，就得到对偶四元数 $$\hat q = q_r + \varepsilon q_d$$，一共 8 个数。

旋转 $$q_r$$（单位四元数）加平移 $$t$$ 的刚体变换 $$x \mapsto R(q_r)\,x + t$$ 对应

<span id="eq-9"></span>

$$
\hat q = q_r + \varepsilon\, \tfrac12\, (0, t)\, q_r,
\qquad
t = 2\, q_d\, q_r^{*}
\tag{9}
$$

（$$(0, t)$$ 是实部为 0 的四元数，$$q_r^*$$ 是共轭。）单位对偶四元数满足 $$\lVert q_r \rVert = 1$$ 且 $$q_r \cdot q_d = 0$$。和四元数一样，两个刚体变换的复合就是对偶四元数的乘法，$$\hat q$$ 和 $$-\hat q$$ 表示同一个变换。由 [式 (9)](#eq-9) 读回旋转和平移：

```python
def dq_from_T(T):
    """Unit dual quaternion (qr, qd) of a rigid transform.

    qr = rotation, qd = (0, t) qr / 2.
    """
    qr = matrix_to_quat(T[..., :3, :3])
    t = np.concatenate([np.zeros(T.shape[:-2] + (1,)), T[..., :3, 3]], -1)
    qd = 0.5 * quat_mul(t, qr)
    return qr, qd


def dq_to_T(qr, qd):
    """Normalize, then R from qr and t = 2 qd qr*  (eq. (9))."""
    n = np.linalg.norm(qr, axis=-1, keepdims=True)
    qr, qd = qr / n, qd / n
    t = 2 * quat_mul(qd, quat_conj(qr))[..., 1:]
    return make_T(quat_to_matrix(qr), t)
```

### 6.4 对偶四元数蒙皮

**对偶四元数蒙皮**（dual quaternion skinning，DQS）[[3]](#ref-3)[[4]](#ref-4) 把 [式 (5)](#eq-5) 里的矩阵换成对偶四元数，加权求和后**归一化**：

<span id="eq-10"></span>

$$
\hat b_i = \sum_j w_{ij}\, \hat q_j, \qquad
\hat q_i = \frac{\hat b_i}{\lVert \hat b_i \rVert}, \qquad
v_i' = \hat q_i \text{ 表示的刚体变换作用于 } v_i
\tag{10}
$$

$$\hat q_j$$ 是蒙皮矩阵 $$M_j$$ 对应的对偶四元数。对偶四元数的范数是一个对偶数 $$\lVert \hat b\rVert = \lVert b_r\rVert + \varepsilon\, \frac{b_r \cdot b_d}{\lVert b_r \rVert}$$；除以它之后，结果严格满足单位对偶四元数的两个条件，所以**每个顶点得到的一定是一个刚体变换**：没有缩放，没有剪切，截面不会塌。代码里只除以 $$\lVert b_r \rVert$$：多出来的那一项只改变 $$q_d q_r^*$$ 的实部，而 [式 (9)](#eq-9) 取平移时只用虚部，两者给出的平移完全相同。

Kavan 等人证明了这种混合（他们叫 dual quaternion linear blending，DLB）的几个性质 [[4]](#ref-4)：结果总是刚体变换；混合两个绕同一点的旋转时，结果是绕这一点、转过中间角度的旋转（对应上图的“弧的中点”）；它和坐标系的选取无关；计算量和 LBS 相当（每根骨头 8 个数而不是 12 个，着色器里多一次归一化）。它是“沿 $$SE(3)$$ 的测地线插值”的一个闭式近似，严格的测地线插值需要迭代，太慢。

实现时有一个和 slerp 一样的细节：$$\hat q$$ 和 $$-\hat q$$ 是同一个变换，但相加时会互相抵消。所以混合之前要把各骨头的符号统一到同一个半球，通常以权重最大的那根骨头为基准：

```python
def dqs(V, W, M):
    """Dual quaternion skinning (Kavan et al. 2008): blend dual quaternions, normalize."""
    qr, qd = dq_from_T(M)                              # (J, 4) each
    # antipodality: q and -q are the same rotation; flip each bone's sign to agree with the
    # bone that has the largest weight on this vertex, otherwise the blend can go the long way
    piv = qr[W.argmax(1)]                              # (N, 4)
    sign = np.sign(np.einsum("nc,jc->nj", piv, qr))
    sign[sign == 0] = 1
    ws = W * sign
    br, bd = ws @ qr, ws @ qd                          # (N, 4) blended, not yet unit
    T = dq_to_T(br, bd)                                # per-vertex rigid transform
    return np.einsum("nab,nb->na", T[:, :3, :3], V) + T[:, :3, 3]
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3 行**：调用 `dq_from_T(M)`，按 [式 (9)](#eq-9) 把 $$K$$ 个 $$4\times 4$$ 蒙皮矩阵批量转为单位对偶四元数的实部 `qr` 与对偶部 `qd`，形状均为 `(K, 4)`。
- **第 6–8 行**：处理四元数的对径等价性（$$\hat q$$ 与 $$-\hat q$$ 表示同一个刚体变换）。第 6 行用 `W.argmax(1)` 为每个顶点选出权重最大的基准骨头 `piv`；第 7 行通过内积 `np.einsum("nc,jc->nj", piv, qr)` 判断其余骨头与基准骨头是否在同一半球；第 8 行把恰好正交（内积为 0）的符号置为 `+1`，防止权重被乘零丢弃。
- **第 9–10 行**：把带符号的权重 `ws = W * sign` 分别乘到 `qr` 和 `qd` 上，得到每个顶点的未归一化混合对偶四元数 `br, bd`（对应 [式 (10)](#eq-10) 的 $$\hat b_i = \sum_j w_{ij}\hat q_j$$）。
- **第 11 行**：`dq_to_T(br, bd)` 对 `(br, bd)` 除以实部范数 $$\lVert b_r \rVert$$ 并按 $$t = 2 q_d q_r^*$$ 恢复出每个顶点专属的严格刚体变换矩阵 `T`（形状 `(N, 4, 4)`）。
- **第 12 行**：把每个顶点的旋转 `T[:, :3, :3]` 与平移 `T[:, :3, 3]` 作用到绑定姿态坐标 `V` 上，得到变形后的顶点位置。

</details>

<details class="callout" markdown="1">
<summary markdown="span">推导：LBS 糖果纸塌陷效应 vs DQS 对偶四元数保刚体</summary>

把第 6.2 节的等权重情形推广到任意权重 $$w \in [0, 1]$$：设两根骨头共享位于原点的关节，相对变换分别为 $$I$$ 与绕单位轴 $$n$$ 旋转 $$\varphi$$ 的 $$R(\varphi)$$。

**1. LBS 为何必然塌陷。** 混合矩阵 $$A(w) = (1-w)I + w R(\varphi)$$ 在垂直于 $$n$$ 的平面内等价于乘以复数 $$(1-w) + w e^{i\varphi}$$，其模长为

$$
\begin{aligned}
\lvert (1-w) + w e^{i\varphi} \rvert
&= \sqrt{(1-w)^2 + w^2 + 2w(1-w)\cos\varphi} \\
&= \sqrt{1 - 4w(1-w)\sin^2\frac{\varphi}{2}} \le 1.
\end{aligned}
$$

只要 $$0 < w < 1$$ 且 $$\varphi \ne 0$$，该因子严格小于 $$1$$；当 $$w = \tfrac{1}{2}$$ 时达到极小值 $$\cos(\varphi/2)$$，$$\varphi = \pi$$ 时缩为零——沿轴扭转时整圈截面坍缩为轴上一点（糖纸扭曲），垂直于轴弯曲时关节内侧被压扁（弯曲塌陷）。

**2. DQS 为何严格保刚体。** 设两根骨头的单位对偶四元数经符号对齐后满足 $$q_{r,0}\cdot q_{r,1} \ge 0$$，线性混合 $$\hat b = (1-w)\hat q_0 + w\hat q_1 = b_r + \varepsilon b_d$$ 后除以对偶范数 $$\lVert \hat b \rVert = \lVert b_r \rVert + \varepsilon \frac{b_r \cdot b_d}{\lVert b_r \rVert}$$（利用 $$\varepsilon^2 = 0$$ 的对偶数求逆公式 $$(a+\varepsilon b)^{-1} = a^{-1} - \varepsilon b a^{-2}$$）：

$$
\hat q = \frac{\hat b}{\lVert \hat b \rVert} = \underbrace{\frac{b_r}{\lVert b_r \rVert}}_{q_r} + \varepsilon \underbrace{\left(\frac{b_d}{\lVert b_r \rVert} - \frac{b_r \cdot b_d}{\lVert b_r \rVert^3}\, b_r\right)}_{q_d}.
$$

直接验证可得 $$\lVert q_r \rVert = 1$$ 且 $$q_r \cdot q_d = \frac{b_r\cdot b_d}{\lVert b_r\rVert^2} - \frac{(b_r\cdot b_d)\lVert b_r\rVert^2}{\lVert b_r\rVert^4} = 0$$，因此 $$\hat q$$ 严格落在单位对偶四元数流形（即 $$SE(3)$$）上，对应的矩阵满足 $$R^\top R = I,\ \det R = 1$$，**没有任何缩放或剪切**。回到上面绕原点旋转的例子：$$\hat q_0 = (1, 0)$$，$$\hat q_1 = (\cos\tfrac{\varphi}{2}, \sin\tfrac{\varphi}{2}\,n)$$，归一化后恰好是绕同一轴 $$n$$ 旋转角度

$$
\theta(w) = 2\operatorname{atan2}\!\left(w\sin\frac{\varphi}{2},\ (1-w) + w\cos\frac{\varphi}{2}\right)
$$

的纯旋转，顶点严格停留在半径不变的圆弧上（$$w=\tfrac{1}{2}$$ 时 $$\theta = \varphi/2$$，与[第 4.6 节](#46-数值示例两根骨头的手臂)的弧中点完全一致）。

</details>

[第 4.6 节](#46-数值示例两根骨头的手臂)的数值例子用 DQS 算：两根骨头的变换分别是“不动”和“绕肘关节转 90°”，各一半的混合是“绕肘关节转 45°”，顶点到 $$(1.646, 0.354)$$，到肘关节的距离仍是 0.5。

### 6.5 DQS 的问题和其他修法

DQS 也有代价：

- **鼓包**（bulging）。DQS 让关节附近的每个顶点绕关节转过一个中间角度、保持到关节的距离。弯曲时，过渡区里本来离关节有一段轴向距离的顶点被“甩”到外侧，关节外侧鼓起来一块。第 7 节的实验里，弯 90° 时 DQS 表面到骨骼的最大距离是半径的 1.09 倍，LBS 只有 1.01 倍。真实的肘部弯曲时外侧确实会突出一点，但膝盖、手指上往往不想要。
- **不能表示缩放**。单位对偶四元数只表示刚体变换，骨头带缩放（卡通角色的挤压拉伸）时要另外处理。
- **混合的路径依赖基准骨头**。符号统一时选不同的基准，在大角度时会得到不同的结果，权重变化时可能出现跳变。

所以实践中常见的是组合使用：Maya 允许按顶点混合 LBS 和 DQS 的结果；Kavan 和 Sorkine 的 swing-twist 形变器把关节旋转拆成扭转（twist，绕骨头轴，用球面插值，避免糖纸）和摆动（swing，用线性混合，避免鼓包）两部分 [[15]](#ref-15)；Le 和 Hodgins [[14]](#ref-14) 给每个顶点预先算一个“最优旋转中心”，运行时绕它插值旋转，同时避免塌陷和鼓包，计算量和 LBS 接近。游戏里还有一个更朴素的办法：**扭转骨**（twist bones），在前臂上多放一两根只负责分担扭转的骨头，每根只扭一部分角度，糖纸效应就被分散开了。

### 6.6 代码检查

`anim_checks.py` 把前面各节的结论写成 `assert`，不到一秒跑完：

```text
1. LBS [1.75 0.25 0.  ]  DQS [1.6464 0.3536 0.    ]  distance to the elbow 0.3536 vs 0.5
2. quaternion -> matrix matches geom3d/rotations.py: max diff 8.9e-16
3. bind pose -> identity; one-hot weights -> rigid (LBS and DQS)
4. rigid transform -> dual quaternion -> rigid transform: max diff 6.7e-16
5. 180 deg twist, joint ring radius: LBS 3.1e-17, DQS 0.500 (rest 0.5)
6. inverse-transpose normal stays perpendicular; transforming it like a point does not
7. Jacobian vs finite differences: max diff 3.6e-10
8. two-bone IK: end on target, lengths kept, knee in the root-target-pole plane
9. FABRIK: link lengths and root preserved
10. BVH sample frame 1: knee [2.    4.536 0.   ] foot [-0.     1.072  0.   ]
11. Bezier == Hermite with tangents 3 (p1 - p0), 3 (p3 - p2)
all checks passed
```

第 1 项是[第 4.6 节](#46-数值示例两根骨头的手臂)的手算例子；第 2 项确认本文 NumPy 版的四元数约定（实部在前）和[三维基础篇](/deep-learning/3d-basics/)的 PyTorch 实现一致；第 3 项是第 3.4 节“绑定姿态下 $$M_j = I$$”和“权重只有一个 1 时就是刚性蒙皮”；第 5 项是 [式 (8)](#eq-8) 在 $$\varphi = 180°$$ 的极端情形；第 6 项是 [式 (7)](#eq-7)；后面几项是第 9–12 节的内容。

## 7. 实验：圆柱上的 LBS 和 DQS

### 7.1 设置

- **网格**：长 4、半径 0.5 的圆柱，沿 x 轴放置，两端封口；沿长度 81 圈、每圈 48 个顶点，共 3890 个顶点。
- **骨骼**：两根骨头，“上臂”从原点到 x = 2，“前臂”从 x = 2 到 4；关节在 x = 2。
- **权重**：第 4.3 节图中的 smoothstep 过渡，过渡区宽 1（x 从 1.5 到 2.5）；关节处那一圈的权重正好是 0.5 / 0.5。
- **动作**：只转前臂。**弯曲**：绕 z 轴（垂直于骨头）转 $$\varphi$$；**扭转**：绕 x 轴（骨头自己的长轴）转 $$\varphi$$。$$\varphi$$ 从 0° 到 180°，每 15° 一个。
- **指标**：
  - 关节那一圈在弯曲平面内的**厚度**（最上和最下两个顶点的距离 / 2r）；
  - 扭转时每一圈到轴线的平均距离，取最细的一圈，记作**最细处半径**；
  - 表面顶点到骨骼（两根骨头组成的折线）的最近距离的最小值和最大值，除以 r：小于 1 表示塌陷，大于 1 表示鼓包；
  - 封闭网格的**体积**（用散度定理把每个三角形和原点组成的四面体的有向体积加起来），除以绑定姿态的体积。

代码在 `skin_exp.py`，全部算完加画图约 1.5 秒。

### 7.2 弯曲

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/skin_bend.png" alt="LBS 和 DQS 在弯曲 60、90、135 度时的侧视图">
<figcaption>弯曲时的侧视图（每隔一圈画一个截面，颜色是对前臂的权重 w₁：蓝 = 0，红 = 1；黑线是圆柱最上和最下的两条母线；灰色折线是骨骼）。上：LBS，关节内侧越弯越塌；下：DQS，关节处截面保持原来的厚度，外侧更圆、略鼓。135° 时两者在内侧都有自交：刚性的两段本身就在那里重叠。</figcaption>
</figure>

| 弯曲角度 | LBS 厚度 | DQS 厚度 | LBS 到骨骼的距离（最小 / 最大） | DQS 到骨骼的距离（最小 / 最大） |
|---|---|---|---|---|
| 45° | 0.924 | 1.000 | 0.845 / 1.017 | 0.908 / 1.053 |
| 90° | 0.707 | 1.000 | 0.482 / 1.010 | 0.687 / 1.088 |
| 135° | 0.383 | 1.000 | 0.000 / 1.003 | 0.000 / 1.106 |
| 180° | 0.000 | 1.000 | 0.000 / 1.000 | 0.000 / 1.113 |

- **LBS 的关节厚度精确地等于 $$\cos(\varphi/2)$$**：0.924、0.707、0.383、0 分别是 $$\cos 22.5°$$、$$\cos 45°$$、$$\cos 67.5°$$、$$\cos 90°$$，和 [式 (8)](#eq-8) 一致。**DQS 的关节厚度恒为 1**：权重各半的那一圈正好绕关节转了 $$\varphi/2$$，是一个刚体运动。
- **DQS 的代价是鼓包**：表面到骨骼的最大距离随角度增大到 1.11 倍半径，LBS 几乎不超过 1.02。这和 Kavan 在课程讲义里描述的“DQS 弯曲时鼓包、LBS 不鼓包”一致 [[15]](#ref-15)。
- **最小距离**两者都在下降、135° 以后到 0，这主要是内侧的几何自交（两段刚性圆柱本身就会互相穿过），DQS 在 90° 时 0.687 也说明内侧有挤压，只是比 LBS 的 0.482 轻得多。这一点任何只看骨骼的蒙皮方法都避免不了，要靠修正形状或物理模拟（第 8.2 节、第 13.2 节）。
- **体积**在弯曲时不是好指标：自交部分被算了两次，体积的变化被掩盖了（LBS 90° 时 0.967，DQS 1.000），所以上表用厚度和到骨骼的距离。

### 7.3 扭转

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/skin_twist.png" alt="LBS 和 DQS 在扭转 90、135、180 度时的三维视图">
<figcaption>扭转时的三维视图。颜色同上图，深浅相间的 12 条纵向条纹显示每一圈转了多少。上：LBS，关节处收缩，180° 时缩成一点（糖纸）；下：DQS，条纹在过渡区里平滑地拧过去，半径不变。</figcaption>
</figure>

| 扭转角度 | LBS 最细处半径 | DQS 最细处半径 | LBS 体积 | DQS 体积 |
|---|---|---|---|---|
| 45° | 0.924 | 1.000 | 0.981 | 1.000 |
| 90° | 0.707 | 1.000 | 0.935 | 0.999 |
| 135° | 0.383 | 1.000 | 0.890 | 0.999 |
| 180° | 0.000 | 1.000 | 0.871 | 0.998 |

扭转时 LBS 的最细处半径同样精确地是 $$\cos(\varphi/2)$$；体积在 180° 时少了 13%（塌陷只发生在过渡区，所以总体积减少得比截面少）。DQS 的半径保持 1.000，体积的变化不到 0.3%（来自网格的离散化：圈与圈之间的三角形被拧斜了）。手腕的正常转动范围就有 ±90° 左右，LBS 在这里的 29% 截面收缩是肉眼明显的，这就是游戏角色要加扭转骨的原因。

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/skin_metrics.png" alt="厚度、体积、最细处半径随关节转角的变化">
<figcaption>三个指标随关节转角 φ 的变化。左、右：LBS（红）和理论值 cos(φ/2)（点线）重合，DQS（青）恒为 1。中：体积，实线是弯曲，虚线是扭转。</figcaption>
</figure>

### 7.4 结论

1. LBS 在关节处的塌陷是公式本身决定的，缩放因子正好是 $$\lvert (1-w) + w\,e^{i\varphi}\rvert$$，最坏 $$\cos(\varphi/2)$$；调权重只能改变塌陷的位置和范围，不能消除。
2. DQS 在两种动作下都保持了截面，代价是弯曲时外侧鼓起约 10%。
3. 两者的计算量相当，所以实际中的选择取决于角色和关节：扭转多的地方（前臂、脖子）用 DQS 或扭转骨，弯曲为主又在意轮廓的地方（膝、指）用 LBS 加修正形状。

## 8. 形变的其他来源

骨骼蒙皮只能做“跟着骨头转”的形变。脸上的表情、肌肉的鼓起、关节处皮肤的褶皱，都需要别的机制。

### 8.1 blend shape

**blend shape**（也叫 morph target、shape key）直接存几组顶点位移：艺术家把中性的脸复制一份，雕刻成“张嘴”“闭左眼”“微笑”等形状，存下每个顶点相对中性脸的位移 $$\Delta_k$$。动画时按系数线性叠加：

<span id="eq-11"></span>

$$
v = \bar v + \sum_{k} \alpha_k\, \Delta_k
\tag{11}
$$

$$\alpha_k$$ 通常在 $$[0, 1]$$ 之间，就是动画曲线要控制的量。面部动画几乎都用 blend shape，因为表情没有自然的“骨头”可以驱动；苹果 ARKit 的面部追踪输出 52 个 blend shape 系数，很多数字人系统直接用它驱动面部（结合语音驱动嘴型与协同发音的问题，见[音频驱动与口型同步篇第 1.1 节](/deep-learning/audio-driven-lipsync/#11-让嘴跟着声音动为什么不简单)与[第 8.1 节](/deep-learning/audio-driven-lipsync/#81-嘴先于声音动)）。glTF 里叫 morph targets，动画通道可以直接驱动它们的权重 [[13]](#ref-13)。

blend shape 和蒙皮是互补的：前者是任意的、但固定的形状变化，后者是随姿态变化的、但只能是骨头的刚体运动。一个角色通常两者都有：先在绑定姿态下叠加 blend shape，再做蒙皮。

<details class="callout" markdown="1">
<summary markdown="span">推导：Blendshape / FLAME 表情解耦的直觉</summary>

为什么人脸参数化模型（如 FLAME，见[数字人基础篇第 5.1 节](/deep-learning/talking-head-basics/#51-公式与组成)）要把“长相”“表情”“下巴/脖子转动”拆成三套独立参数，而不是把所有面部变化都塞进一张大 PCA 表里？

1. **直线弦 vs 圆弧旋转**：如果用纯 blend shape $$\alpha\,\Delta_{\text{jaw}}$$ 表示张嘴，下巴上的顶点只会沿闭嘴到张嘴的**直线弦**移动；在 $$\alpha = 0.5$$ 的半张状态，下巴会明显向内缩（与第 6.2 节 LBS 塌陷是同一个几何根源）。因此 FLAME 把颈部、下巴、左右眼球等大角度刚体转动交给 5 关节的骨骼 LBS（姿态参数 $$\theta$$），只让**非刚性的肌肉形变**（挑眉、眯眼、嘴角拉伸）留在表情基 $$B_E(\psi) = \sum_k \psi_k E_k$$ 里。
2. **在规范空间叠加，实现跨身份迁移**：FLAME 的前向过程写成

$$
M_{\text{FLAME}}(\beta, \psi, \theta) = \mathrm{LBS}\big(\bar T + B_S(\beta) + B_E(\psi) + B_P(\theta),\ J(\beta),\ \theta,\ \mathcal W\big).
$$

因为身份形状 $$B_S(\beta)$$ 与表情位移 $$B_E(\psi)$$ 都在中性的规范空间（rest pose）里线性相加，之后再由同一套关节变换 $$\theta$$ 做 LBS 带动，同一组表情系数 $$\psi$$（或 ARKit 的 52 维权重）可以直接迁移到不同脸型 $$\beta$$ 和不同头部朝向 $$\theta$$ 上，而不会把“张三的脸型”混进“微笑”里，也不会让微笑把转头带偏。

</details>

### 8.2 姿态相关的修正形变

LBS 的塌陷、关节处缺少的肌肉鼓起，都和姿态有关：肘弯 90° 时需要一种修正，弯 30° 时需要另一种。**姿态空间形变**（pose space deformation，PSD）[[2]](#ref-2) 的做法是：艺术家在几个关键姿态下（例如肘弯 45°、90°、135°）把 LBS 的结果手工修好，记下修正量（在绑定姿态的空间里表达，这样蒙皮之后才能正确地跟着骨头走）；其他姿态下，用径向基函数在“姿态空间”（关节角组成的空间）里插值这些修正量。这类修正形状在制作中叫 corrective shapes，最常见的是由某个关节角度自动驱动的 blend shape（例如“肘关节弯曲超过 60° 时，二头肌 blend shape 的系数从 0 渐增到 1”）。

### 8.3 SMPL：把它们串成一个可微的人体模型

SMPL [[8]](#ref-8) 把上面三种机制组合成一个从参数到网格的函数，并且所有部分都从三维扫描数据里学出来。它的定义（论文第 3 节）：

1. **模板**：一个 T-pose 下的平均人体网格 $$\bar T$$，6890 个顶点；骨架有 23 个关节加一个根关节，共 24 个。
2. **形状 blend shape**：$$B_S(\beta) = \sum_n \beta_n S_n$$，$$S_n$$ 是对几千个人体扫描（统一摆到 T-pose 后）做 PCA 得到的主成分，就是 [式 (11)](#eq-11) 的 blend shape。公开发布的模型最常用的是前 10 个，$$\beta \in \mathbb R^{10}$$，控制高矮胖瘦；后来的版本提供到 300 个。
3. **关节位置随形状变化**：$$J(\beta) = \mathcal J\,(\bar T + B_S(\beta))$$，$$\mathcal J$$ 是一个学出来的稀疏矩阵，用表面顶点的加权平均预测每个关节的位置。高的人骨头更长，关节位置跟着变。
4. **姿态 blend shape**：$$B_P(\theta) = \sum_{n=1}^{207} \big(R_n(\theta) - R_n(\theta^*)\big)\, P_n$$。姿态 $$\theta$$ 是 24 个关节的轴角（见[三维基础篇第 4.2 节](/deep-learning/3d-basics/#42-轴角与旋转向量)），共 $$24 \times 3 = 72$$ 个数（含根关节的整体朝向）；把 23 个非根关节的旋转矩阵展平，减去 T-pose 时的值（单位矩阵），得到 $$23 \times 9 = 207$$ 个特征，每个对应一组顶点修正 $$P_n$$。这就是第 8.2 节的姿态修正形变，只是从数据里学：形变是旋转矩阵元素的线性函数，T-pose 时为零。
5. **LBS**：把修正后的模板 $$T_P = \bar T + B_S(\beta) + B_P(\theta)$$ 用 LBS 摆到姿态 $$\theta$$，权重 $$\mathcal W$$（$$6890 \times 24$$，每个顶点最多 4 个非零）也是学出来的：

<span id="eq-12"></span>

$$
M(\beta, \theta) = \mathrm{LBS}\big(\bar T + B_S(\beta) + B_P(\theta),\ J(\beta),\ \theta,\ \mathcal W\big)
\tag{12}
$$

论文的式 (2)–(4) 就是本文的 [式 (5)](#eq-5) 和 [式 (2)](#eq-2)：$$G_k'(\theta, J) = G_k(\theta, J)\, G_k(\theta^*, J)^{-1}$$，正是 $$M_j = G_j B_j^{-1}$$。

<details class="callout" markdown="1">
<summary markdown="span">推导：SMPL 姿态校正项 $$B_P(\theta)$$ 为何用旋转矩阵差值而非轴角线性叠加？</summary>

SMPL 的姿态输入 $$\theta \in \mathbb R^{72}$$ 本身是 24 个关节的轴角，但姿态 blend shape $$B_P(\theta) = \sum_{n=1}^{207} \big(R_n(\theta) - R_n(\theta^*)\big) P_n$$ 却先把 23 个非根关节转成 $$3\times 3$$ 旋转矩阵再减去单位矩阵，用 207 维特征做线性组合，而不是直接写 $$\sum_k \theta_k P_k$$。背后有三个关键原因：

1. **避免轴角的周期性与对径跳变**：轴角 $$\omega \in \mathbb R^3$$ 在转角 $$\lVert \omega \rVert = \pi$$ 处有对径不连续（$$\pi n$$ 与 $$-\pi n$$ 表示同一个旋转），绕同一轴多转 $$2\pi$$ 数值变了但姿态未变；若对 $$\omega$$ 直接线性叠加，大角度弯曲时会出现网格跳变。而旋转矩阵 $$R(\theta_k) \in SO(3)$$ 与三维旋转一一对应且处处光滑（见[三维基础篇第 4.4 节](/deep-learning/3d-basics/#44-6d-表示和表示的连续性)关于旋转表示连续性的讨论）。
2. **与 LBS 塌陷的解析形式对齐**：由 [式 (8)](#eq-8) 可知，LBS 在关节处的体积塌陷幅度正比于 $$1 - \cos(\varphi/2)$$ 或 $$1 - \cos\varphi$$（关于转角 $$\varphi$$ 的**偶函数**），而皮肤单侧褶皱与肌肉鼓起同时包含 $$\sin\varphi$$（**奇函数**）。由 Rodrigues 公式 $$R(\varphi, n) = I + \sin\varphi\,[n]_\times + (1 - \cos\varphi)\,[n]_\times^2$$ 可见，$$R(\theta_k) - I$$ 的 9 个元素天然是 $$\sin\varphi$$ 与 $$1 - \cos\varphi$$ 的线性组合——只需一个线性层就能同时补偿偶对称的体积塌陷与奇对称的软组织隆起；若只用轴角 $$\varphi$$ 的线性项，甚至无法在 $$+\varphi$$ 与 $$-\varphi$$ 两个方向上同时向外“鼓回”塌陷的体积。
3. **在 T-pose 处严格归零、解耦体型与姿态**：减去休息姿态 $$R(\theta^*) = I$$ 保证了 $$\theta = \theta^*$$ 时 $$B_P(\theta^*) = 0$$，因此 T-pose 下的静态体型完全由 $$B_S(\beta)$$ 承担，动态形变完全由 $$B_P(\theta)$$ 承担，从扫描数据拟合两套基时互不抢占自由度。

</details>

<figure class="an-fig">
<svg viewBox="0 0 780 170" role="img" aria-label="SMPL 的流程：模板加形状和姿态修正，关节位置由形状决定，最后用 LBS 摆姿态">
  <defs><marker id="ans" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="10" y="40" width="110" height="56" rx="7" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="65" y="63" text-anchor="middle">模板 T̄</text><text x="65" y="82" text-anchor="middle" class="sm">6890 顶点，T-pose</text>
  <text x="140" y="73" text-anchor="middle" style="font-size:18px">+</text>
  <rect x="160" y="40" width="130" height="56" rx="7" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="225" y="63" text-anchor="middle">形状 B_S(β)</text><text x="225" y="82" text-anchor="middle" class="sm">β：10 维，PCA</text>
  <text x="310" y="73" text-anchor="middle" style="font-size:18px">+</text>
  <rect x="330" y="40" width="150" height="56" rx="7" fill="#fdecef" stroke="#d1495b"/>
  <text x="405" y="63" text-anchor="middle">姿态修正 B_P(θ)</text><text x="405" y="82" text-anchor="middle" class="sm">207 = 23 × 9 个特征</text>
  <line x1="480" y1="68" x2="556" y2="68" stroke="#667085" marker-end="url(#ans)"/>
  <text x="518" y="60" text-anchor="middle" class="sm">T_P</text>
  <rect x="558" y="40" width="212" height="56" rx="7" fill="#e8f5f3" stroke="#00798c"/>
  <text x="664" y="63" text-anchor="middle">LBS（权重 𝒲：6890 × 24）</text><text x="664" y="82" text-anchor="middle" class="sm">θ：24 × 3 轴角 → M(β, θ)</text>
  <rect x="160" y="118" width="210" height="40" rx="7" fill="#fff4e5" stroke="#b5651d"/>
  <text x="265" y="143" text-anchor="middle">关节 J(β) = 𝒥 (T̄ + B_S(β))，24 个</text>
  <path d="M225 96 L225 116" stroke="#667085" marker-end="url(#ans)"/>
  <path d="M370 138 C 560 138, 640 130, 660 98" fill="none" stroke="#667085" marker-end="url(#ans)"/>
  <text x="10" y="22" class="sm">每一步都是加法、矩阵乘法和 Rodrigues 公式，对 β 和 θ 处处可导</text>
</svg>
<figcaption>SMPL 的组成 [8]。形状和姿态修正都是在 T-pose 的空间里叠加到模板上的位移，最后一步才是标准的 LBS。</figcaption>
</figure>

SMPL 为什么重要：它是一个**可微**的函数。给定一张照片里检测到的二维关键点，可以对 $$\beta, \theta$$ 做梯度下降，让投影后的关节对上关键点（SMPLify）；神经网络可以直接回归 $$\beta, \theta$$（这时旋转用[三维基础篇第 4.4 节](/deep-learning/3d-basics/#44-6d-表示和表示的连续性)的 6D 表示更好）。很多神经网络 avatar 方法也以它为骨架：在 SMPL 的 T-pose 空间里表示衣服、头发等细节（例如用一个网络或一组三维高斯），再用 SMPL 的 LBS 把它们摆到目标姿态，用到的正是本文第 2–3 节的公式。对人脸、手和全身，SMPL 的后续有 FLAME、MANO、SMPL-X 等模型，结构相同。

## 9. 动画：关键帧和插值

### 9.1 关键帧和动画曲线

动画数据的基本单位是**通道**（channel）：一个关节的旋转、根关节的平移、某个 blend shape 的系数，各是一个随时间变化的量。手工制作的动画只在少数时刻（**关键帧**）给出值，中间由插值补齐；动作捕捉数据则每帧都有值（30–120 fps），可以看成每帧都是关键帧。一个通道的“时间 → 值”的曲线叫**动画曲线**（animation curve，Maya 的 graph editor、Blender 的 F-curve 编辑的就是它）。

### 9.2 插值曲线

两个关键帧之间怎样过渡，决定了动作的“质感”：

- **阶梯**（step）：保持前一个关键帧的值直到下一个，适合开关类的通道，也是定格动画的效果。
- **线性**：匀速过渡。在关键帧处速度突变，动作显得生硬、机械。
- **三次曲线**：最常用。每个关键帧除了值还有一个**切线**（斜率），两个关键帧之间用三次多项式连接，在关键帧处值和斜率都连续。

三次 **Hermite** 曲线由两端的值 $$p_0, p_1$$ 和斜率 $$m_0, m_1$$ 决定（$$s \in [0, 1]$$ 是段内的归一化时间）：

<span id="eq-13"></span>

$$
h(s) = (2s^3 - 3s^2 + 1)\, p_0 + (s^3 - 2s^2 + s)\, m_0 + (-2s^3 + 3s^2)\, p_1 + (s^3 - s^2)\, m_1
\tag{13}
$$

四个系数多项式在 $$s = 0$$ 和 $$s = 1$$ 处的值和导数正好分别“挑出”$$p_0, m_0, p_1, m_1$$。**Bezier** 曲线是同一个东西的另一种参数化：用两个控制点 $$c_1, c_2$$ 代替斜率，$$m_0 = 3(c_1 - p_0)$$，$$m_1 = 3(p_1 - c_2)$$。动画软件里关键帧两侧的“手柄”就是 Bezier 控制点。切线的来源有几种：**Catmull-Rom** 取相邻两个关键帧连线的斜率 $$m_k = (p_{k+1} - p_{k-1}) / (t_{k+1} - t_{k-1})$$，曲线自动穿过所有关键帧且光滑；动画师也可以手动调切线。

**缓入缓出**（ease in / ease out）：关键帧处斜率取 0，动作从静止慢慢加速、再慢慢减速停下，这是真实物体的运动方式（有质量就有惯性），也是动画十二法则之一。时间曲线也可以超出 $$[0, 1]$$，得到“过冲再回弹”的效果。

```python
def hermite(p0, p1, m0, m1, s):
    """Cubic Hermite on s in [0, 1]: values p0, p1 and slopes m0, m1 (per unit s)."""
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1)
```

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/curves.png" alt="关键帧之间的几种时间曲线，以及一条有多个关键帧的动画曲线">
<figcaption>左：两个关键帧之间的几种时间曲线，横轴是段内时间，纵轴是从前一个值到后一个值的插值参数。右：一条有 5 个关键帧的通道，分别用阶梯、线性和 Catmull-Rom 切线的三次 Hermite 插值；三次曲线光滑，但在 3.5 秒附近冲过了关键帧的值，实际软件常把切线“钳住”（clamped tangents）避免这种过冲。</figcaption>
</figure>

### 9.3 旋转的插值：在局部空间里用 slerp

平移和标量通道可以按上面逐分量插值。旋转不行：对旋转矩阵逐元素插值得到的不是旋转（[三维基础篇第 5 节](/deep-learning/3d-basics/#5-旋转的插值)），对欧拉角逐分量插值会走弯路、受万向节锁影响。标准做法是存四元数，两个关键帧之间用 slerp，glTF 规定 `LINEAR` 插值作用在旋转上时就应该用 slerp [[13]](#ref-13)。需要更光滑时有四元数版的三次曲线（squad），或者在相邻关键帧的相对旋转的对数空间里做三次插值。

**插值要在局部空间里做。** 每个关节插值的是它相对父关节的旋转 $$R_j$$，而不是全局旋转 $$G_j$$。原因是层级：插值全局旋转之后再反算局部旋转，父子关节的插值会互相干扰（肩膀和手同时在转时，手的全局旋转插值会把肩膀的转动也算进去，结果手臂中间“扭”一下）；而且骨长固定这个约束是在局部空间里自动满足的。

### 9.4 动画混合和叠加动画

游戏角色的动作往往由几段动画混合而成：从走到跑的过渡、边跑边挥手、根据速度在走和跑之间连续调节。

- **交叉淡化**（cross-fade）：两段动画在同一时刻的姿态，每个关节的局部旋转之间做 slerp（$$\alpha$$ 从 0 渐变到 1），根平移线性插值。两段的节奏要对齐（左脚落地对左脚落地），否则会出现脚步错乱，所以行走类动画会先按步态相位归一化时间。
- **混合树**（blend tree）：把混合组织成一棵树，叶子是动画片段，内部节点按参数（速度、方向）计算混合权重。例如速度从 1 到 3 m/s，在“走”和“跑”之间按 $$(v - 1)/2$$ 混合。多于两段时，四元数的加权平均可以用归一化的加权和（权重平滑、四元数都在同一半球时很好用）。
- **叠加动画**（additive animation）：存的不是姿态，而是相对某个参考姿态的**差**。例如“呼吸”这段动画存的是每个关节相对站立姿态的旋转差 $$\Delta R_j = R_j^{\text{breath}} (R_j^{\text{ref}})^{-1}$$，播放时叠加到任何基础动画上：$$R_j = \Delta R_j^{\,\alpha}\, R_j^{\text{base}}$$（$$\Delta R^\alpha$$ 是把差值旋转的转角乘以 $$\alpha$$）。这样一段呼吸动画可以叠在站、走、跑上，不需要为每种组合做一份。
- **遮罩**（mask）：只在部分关节上混合，例如上半身播放挥手，下半身继续跑。

### 9.5 根运动

根关节的平移决定角色在世界里怎样移动。动作捕捉的行走数据里，根关节一边上下起伏一边向前走；游戏需要把“向前走了多少”交给游戏逻辑（碰撞、寻路）来控制，于是把根关节的水平位移和朝向的变化从动画里**提取出来**，叫**根运动**（root motion）：动画本身原地踏步，引擎每帧把提取出的位移加到角色的世界位置上。不提取而直接由代码匀速移动角色，角色的位移和脚步不同步，就会出现第 11.4 节说的**滑步**。

## 10. 逆向运动学

### 10.1 问题定义

正向运动学是“给定关节角，求手在哪里”；**逆向运动学**（inverse kinematics，IK）反过来：“给定手要到的位置（和朝向），求关节角”。它在动画里到处都是：角色伸手去拿桌上的杯子、脚踩在不平的地面上、头和眼睛看向一个目标、retargeting 后修正脚的位置（第 11.4 节）。

写成数学问题：链上有 $$n$$ 个关节角 $$\theta \in \mathbb R^n$$，末端（end effector）位置是 FK 的函数 $$x(\theta)$$，要求

$$
x(\theta) = x^{\text{target}}
$$

它通常没有唯一解：目标够不着时无解；手臂有 7 个自由度（肩 3、肘 1、腕 3），只约束手的 6 自由度位姿时还剩 1 个自由度（肘可以绕“肩–腕”连线转一圈），有无穷多解。所以 IK 方法除了“到达目标”，还要考虑解的自然程度、连续性（相邻帧的解不能跳）和速度。下面介绍四类方法，第 10.7 节在同一条链上比较它们。

### 10.2 两骨骼的解析解

腿（髋–膝–踝）和手臂（肩–肘–腕）都是两根骨头的链，这时 IK 有闭式解，游戏里用得最多。设两根骨头长 $$a, b$$，根关节在 $$A$$，目标在 $$T$$，距离 $$d = \lVert T - A \rVert$$（够不着时把 $$d$$ 截到 $$a + b$$，伸直指向目标）。三角形 $$A$$–膝–$$T$$ 的三边都知道了，由**余弦定理**：

<span id="eq-14"></span>

$$
\cos\alpha = \frac{a^2 + d^2 - b^2}{2ad},\qquad
\cos\gamma = \frac{a^2 + b^2 - d^2}{2ab}
\tag{14}
$$

$$\alpha$$ 是根关节处“目标方向”和“大腿方向”的夹角，$$\gamma$$ 是膝关节的内角（伸直时 180°）。在二维里膝的位置只有两种（往上弯或往下弯）；在三维里，膝可以在以 $$AT$$ 为轴的一个圆上任意位置，所以还需要指定**弯曲平面**。常用的做法是给一个**极向量**（pole vector）或极点：膝盖朝着极点的方向弯。把极点方向去掉沿 $$AT$$ 的分量，得到弯曲平面里垂直于 $$AT$$ 的方向 $$v$$，膝的位置就是 $$A + a(\cos\alpha\, u + \sin\alpha\, v)$$，$$u$$ 是 $$AT$$ 的单位方向。

<figure class="an-fig">
<svg viewBox="0 0 780 290" role="img" aria-label="两骨骼 IK：余弦定理求膝的角度，极点决定膝往哪边弯">
  <circle cx="100" cy="220" r="5" fill="#344054"/><text x="88" y="242" class="sm">A（髋 / 肩）</text>
  <circle cx="330" cy="120" r="7" fill="none" stroke="#b42318" stroke-width="2"/><text x="342" y="124" class="sm" fill="#b42318">目标 T</text>
  <line x1="100" y1="220" x2="330" y2="120" stroke="#98a2b3" stroke-dasharray="5 3"/>
  <text x="228" y="182" class="sm">d</text>
  <line x1="100" y1="220" x2="181.7" y2="59.6" stroke="#2a6fdb" stroke-width="3"/>
  <line x1="181.7" y1="59.6" x2="330" y2="120" stroke="#d1495b" stroke-width="3"/>
  <circle cx="181.7" cy="59.6" r="5" fill="#344054"/><text x="150" y="50" class="sm">膝 / 肘</text>
  <text x="125" y="136" class="sm" fill="#2a6fdb">a</text><text x="262" y="80" class="sm" fill="#d1495b">b</text>
  <line x1="100" y1="220" x2="273" y2="269.6" stroke="#c0c4cc" stroke-width="2" stroke-dasharray="4 3"/>
  <line x1="273" y1="269.6" x2="330" y2="120" stroke="#c0c4cc" stroke-width="2" stroke-dasharray="4 3"/>
  <circle cx="273" cy="269.6" r="4" fill="#c0c4cc"/><text x="282" y="282" class="sm">另一个解（膝往下弯）</text>
  <path d="M130 207 A32 32 0 0 0 115 192" fill="none" stroke="#344054"/>
  <text x="138" y="196" class="sm">α</text>
  <path d="M195 82 A26 26 0 0 0 205 70" fill="none" stroke="#344054"/>
  <text x="205" y="92" class="sm">γ</text>
  <circle cx="215" cy="18" r="5" fill="#00798c"/><text x="226" y="22" class="sm" fill="#00798c">极点：膝朝这边弯</text>
  <line x1="181.7" y1="59.6" x2="212" y2="22" stroke="#00798c" stroke-dasharray="3 2"/>
  <line x1="420" y1="20" x2="420" y2="280" stroke="#e4e7ec"/>
  <text x="440" y="40" class="ttl">步骤</text>
  <text x="440" y="66">1. d = |T − A|，截到 [|a − b|, a + b] 之间</text>
  <text x="440" y="92">2. 余弦定理：cos α = (a² + d² − b²) / (2ad)</text>
  <text x="440" y="118">3. u = (T − A) / |T − A|</text>
  <text x="440" y="144">4. 极点方向去掉沿 u 的分量，归一化得 v</text>
  <text x="440" y="170">5. 膝 = A + a (cos α · u + sin α · v)</text>
  <text x="440" y="196">6. 由新的骨头方向求出髋、膝的旋转</text>
  <text x="440" y="232" class="sm">没有迭代，结果唯一（给定极点），相邻帧连续；</text>
  <text x="440" y="250" class="sm">游戏里的脚部 IK、手部 IK 基本都是它。</text>
</svg>
<figcaption>两骨骼 IK。三边长 a、b、d 已知，余弦定理给出两个角；三维里膝可以绕 AT 轴转一圈，极点选定其中一个弯曲平面。</figcaption>
</figure>

```python
def two_bone_ik(root, target, la, lb, pole):
    """Hip/shoulder at root, bone lengths la, lb. Returns the middle joint (knee / elbow)
    and the end position. Law of cosines gives the angle at the root; the pole point
    picks the bending plane (the knee points toward the pole)."""
    d = target - root
    dist = np.clip(np.linalg.norm(d), abs(la - lb) + 1e-9, la + lb - 1e-9)   # reachable range
    u = d / np.linalg.norm(d)
    cos_a = (la ** 2 + dist ** 2 - lb ** 2) / (2 * la * dist)                  # angle at root
    v = pole - root
    v = v - (v @ u) * u                                  # component of the pole normal to u
    v = v / np.linalg.norm(v)
    mid = root + la * (cos_a * u + np.sqrt(max(1 - cos_a ** 2, 0)) * v)
    return mid, root + dist * u
```

得到膝的新位置后，还要换算成关节旋转：髋关节的全局旋转左乘“把旧的大腿方向转到新的大腿方向”的最小旋转，膝关节同理，再用 $$R_j^{\text{local}} = G_{p(j)}^{\top} G_j$$（只取旋转部分）换回局部旋转。第 11 节的脚部 IK 就是这样做的。

### 10.3 CCD

**循环坐标下降**（cyclic coordinate descent，CCD）[[11]](#ref-11) 是最简单的通用迭代法：从最靠近末端的关节开始，依次对每个关节，把它转一个角度，使“关节 → 末端”的方向对准“关节 → 目标”的方向；一直扫到根关节算一轮，重复若干轮。每一步只转一个关节，而且这个关节的最优转角有闭式解（二维里是两个方向的夹角，三维里转轴是两个方向的叉积），所以实现很短：

```python
def ccd_step(theta, l, target, limits=None):
    """One CCD sweep, from the last joint to the root: turn joint i so that the direction
    joint -> end effector points at the target."""
    theta = theta.copy()
    for i in reversed(range(len(theta))):
        p = fk2d(theta, l)
        a, b = p[-1] - p[i], target - p[i]
        theta[i] += wrap(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))
        if limits is not None:
            theta[i] = np.clip(wrap(theta[i]), -limits, limits)
    return theta
```

CCD 每一步都不会让误差变大，关节限制也容易加（每一步之后把角度截断）。缺点是它从末端开始转，靠近末端的关节转得最多，姿态常常不自然（像手腕先弯成钩子）；离目标近时收敛变慢。

### 10.4 FABRIK

**FABRIK**（forward and backward reaching IK）[[10]](#ref-10) 不用角度，直接操作关节的位置，每次迭代两遍：

1. **向后**（backward）：把末端直接放到目标上；对它前面的关节，沿“该关节 → 刚放好的下一个关节”的连线，放在离下一个关节正好一个骨长的位置；一直推到根关节。这时骨长都对，但根关节被拉离了原位。
2. **向前**（forward）：把根关节放回原位，反方向再做一遍，每个关节放在离上一个关节一个骨长的连线上。

```python
def fabrik_step(p, l, target):
    """One FABRIK iteration on joint positions p (n + 1, 2): backward pass from the target,
    forward pass from the fixed root. Each joint is put on the line to its neighbor."""
    p, root = p.copy(), p[0].copy()
    p[-1] = target
    for i in reversed(range(len(l))):                    # backward: end -> root
        d = p[i] - p[i + 1]
        p[i] = p[i + 1] + l[i] * d / np.linalg.norm(d)
    p[0] = root
    for i in range(len(l)):                              # forward: root -> end
        d = p[i + 1] - p[i]
        p[i + 1] = p[i] + l[i] * d / np.linalg.norm(d)
    return p
```

<figure class="an-fig">
<svg viewBox="0 0 780 240" role="img" aria-label="FABRIK 的一次迭代：初始姿态、向后推、向前推">
  <g font-size="11">
    <text x="20" y="22" class="ttl">① 初始</text>
    <polyline points="40,215 105.8,191.1 159.4,146.1 194.4,85.4" fill="none" stroke="#98a2b3" stroke-width="2.5"/>
    <g fill="#344054"><circle cx="40" cy="215" r="4"/><circle cx="105.8" cy="191.1" r="4"/><circle cx="159.4" cy="146.1" r="4"/><circle cx="194.4" cy="85.4" r="4"/></g>
    <circle cx="124" cy="61" r="7" fill="none" stroke="#b42318" stroke-width="2"/><text x="96" y="46" class="sm" fill="#b42318">目标</text>
    <text x="30" y="234" class="sm">根</text>
  </g>
  <g transform="translate(250,0)">
    <text x="20" y="22" class="ttl">② 向后：末端放到目标</text>
    <polyline points="40,215 105.8,191.1 159.4,146.1 194.4,85.4" fill="none" stroke="#e4e7ec" stroke-width="2.5"/>
    <polyline points="47.2,211.8 111.2,183.3 150.9,125.6 124,61" fill="none" stroke="#d1495b" stroke-width="2.5"/>
    <g fill="#d1495b"><circle cx="47.2" cy="211.8" r="4"/><circle cx="111.2" cy="183.3" r="4"/><circle cx="150.9" cy="125.6" r="4"/><circle cx="124" cy="61" r="4"/></g>
    <circle cx="124" cy="61" r="7" fill="none" stroke="#b42318" stroke-width="2"/>
    <circle cx="40" cy="215" r="4" fill="none" stroke="#344054"/>
    <text x="56" y="232" class="sm">根被拉离原位</text>
  </g>
  <g transform="translate(520,0)">
    <text x="20" y="22" class="ttl">③ 向前：根放回原位</text>
    <polyline points="47.2,211.8 111.2,183.3 150.9,125.6 124,61" fill="none" stroke="#f6c6cf" stroke-width="2"/>
    <polyline points="40,215 103.9,186.5 146.7,131.1 125.1,64.5" fill="none" stroke="#00798c" stroke-width="2.5"/>
    <g fill="#00798c"><circle cx="40" cy="215" r="4"/><circle cx="103.9" cy="186.5" r="4"/><circle cx="146.7" cy="131.1" r="4"/><circle cx="125.1" cy="64.5" r="4"/></g>
    <circle cx="124" cy="61" r="7" fill="none" stroke="#b42318" stroke-width="2"/>
    <text x="60" y="234" class="sm">一次迭代后误差 0.05</text>
  </g>
</svg>
<figcaption>FABRIK 在一条三节链上的一次迭代（图中坐标由 fabrik_step 实际算出）。向后一遍把末端放到目标、逐个关节沿连线拉过去（根被拉离原位）；向前一遍把根放回原位、再反方向推一遍。每一步只是“在一条线上取一个点”，没有三角函数和矩阵；两遍之后骨长不变，根回到原位，末端离目标从 1.06 降到 0.05。</figcaption>
</figure>

FABRIK 每一步只是在线段上取点，计算量很小，收敛很快（第 10.7 节），姿态也比 CCD 自然（误差分摊到整条链上）。它最后得到的是关节位置，要像两骨骼解析解那样换算回旋转。关节限制要在每一步“取点”之后投影到允许的锥形范围里，论文给了做法，但比 CCD 的截断麻烦。

### 10.5 雅可比方法

把 IK 看成解非线性方程组 $$x(\theta) = x^{\text{target}}$$，用牛顿法的思路：在当前 $$\theta$$ 附近线性化，$$x(\theta + \Delta\theta) \approx x(\theta) + J \Delta\theta$$，其中 $$J = \partial x / \partial \theta$$ 是末端位置对关节角的**雅可比矩阵**（$$3 \times n$$；二维里是 $$2\times n$$）。对旋转关节，第 $$i$$ 列有简单的几何意义：绕关节 $$i$$ 的轴 $$a_i$$ 转一点点，末端沿圆周的切向移动，

$$
J_{:,i} = a_i \times (x - p_i)
$$

$$p_i$$ 是关节 $$i$$ 的位置。设当前误差 $$e = x^{\text{target}} - x(\theta)$$，要找 $$\Delta\theta$$ 使 $$J \Delta\theta \approx e$$。$$J$$ 一般不是方阵（关节比约束多），有三种常用的解法 [[9]](#ref-9)：

<span id="eq-15"></span>

$$
\Delta\theta_{\text{转置}} = \alpha\, J^\top e,\qquad
\Delta\theta_{\text{伪逆}} = J^{+} e,\qquad
\Delta\theta_{\text{DLS}} = J^\top \big(J J^\top + \lambda^2 I\big)^{-1} e
\tag{15}
$$

- **雅可比转置**：$$J^\top e$$ 是误差 $$\tfrac12\lVert e \rVert^2$$ 对 $$\theta$$ 的负梯度方向，所以这就是梯度下降。Buss 建议的步长 $$\alpha = \frac{e \cdot JJ^\top e}{\lVert JJ^\top e\rVert^2}$$ 是沿这个方向、按线性化模型的最优步长。每步便宜，但和所有梯度下降一样，病态时收敛慢。
- **伪逆**：$$J^+$$ 给出满足 $$J\Delta\theta = e$$ 的最小范数解（[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)的 SVD 可以算它），相当于高斯–牛顿法，收敛快。问题在**奇异位形**附近：链伸直时，沿链方向的末端速度为 0，$$J$$ 的一个奇异值趋于 0，$$J^+$$ 里出现 $$1/\sigma$$，关节角一步跳出很远，表现为抖动。
- **阻尼最小二乘**（damped least squares，DLS，也叫 Levenberg–Marquardt）：求 $$\min \lVert J\Delta\theta - e\rVert^2 + \lambda^2 \lVert \Delta\theta \rVert^2$$，解就是 [式 (15)](#eq-15) 的第三个。用 SVD 看，伪逆把奇异值 $$\sigma$$ 变成 $$1/\sigma$$，DLS 变成 $$\sigma / (\sigma^2 + \lambda^2)$$：$$\sigma$$ 大时几乎一样，$$\sigma \to 0$$ 时趋于 0 而不是无穷。代价是在目标可达时收敛略慢、目标不可达时停在离最优解稍远的地方。$$\lambda$$ 要调。

雅可比方法的优点是通用：多个末端（双手、双脚同时约束）、末端朝向约束、各关节加权，都只是在 $$J$$ 里多加几行或几列；这也是机器人学的标准做法。代码里每步把 $$e$$ 的长度截到不超过 1，避免离目标很远时线性化失效（Buss 综述里的建议）：

```python
def jacobian_step(theta, l, target, method, lam=0.5, max_err=1.0):
    e = target - fk2d(theta, l)[-1]
    n = np.linalg.norm(e)
    if n > max_err:                     # clamp the step target (Buss, sec. 6)
        e = e * max_err / n
    J = jacobian2d(theta, l)
    if method == "transpose":                            # dtheta = alpha J^T e
        JJte = J @ (J.T @ e)
        alpha = (e @ JJte) / max(JJte @ JJte, 1e-12)     # best alpha along this direction
        d = alpha * (J.T @ e)
    elif method == "pinv":                               # dtheta = J^+ e
        d = np.linalg.pinv(J) @ e
    elif method == "dls":                                # dtheta = J^T (J J^T + lam^2 I)^-1 e
        d = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(2), e)
    else:
        raise ValueError(method)
    return theta + d
```

IK 也可以直接写成一个可微的优化问题，用 autograd（见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)）对损失 $$\lVert x(\theta) - x^{\text{target}}\rVert^2$$ 加上姿态先验做梯度下降。SMPLify（见[数字人基础篇第 7.2 节](/deep-learning/talking-head-basics/#72-smplify把-smpl-拟合到二维关键点)）这类从图像拟合人体姿态的方法就是这样做的，雅可比转置法是它的一阶特例。

### 10.6 关节限制

真实的关节有活动范围：膝盖只能往一个方向弯，肘不能反折。不加限制的 IK 会给出这类不可能的姿态。常见的处理：

- **截断**：每步之后把关节角截到允许的区间（CCD 里最自然）；
- **投影**：FABRIK 里把关节位置投影到相对父骨头的允许锥形里；
- **雅可比法**里把已经顶到限制的关节从 $$J$$ 里去掉（对应的列置零），或者在优化目标里加惩罚项；
- **三维旋转的限制**常拆成 swing（骨头指向，限制在一个锥里）和 twist（绕骨头自身的扭转，限制在一个区间里）分别处理。

限制也会减小可达的范围，第 10.7 节加了 ±60° 限制的 CCD 成功率明显下降，就是这个原因。

### 10.7 实验：同一条链上的对比

`ik_exp.py` 在一条平面的 4 节链（每节长 1，总长 4）上比较上面的方法。初始姿态每个关节弯 15°；40 个可达目标随机取在半径 0.5–3.8 的圆环内，20 个不可达目标取在半径 4.5–5.5 的圆环内；每个方法最多迭代 50 次，误差小于 $$10^{-3}$$ 算成功。整个实验不到一秒。“一次迭代”对 CCD 是扫一遍所有关节，对 FABRIK 是一次向后加一次向前，对雅可比方法是一次 [式 (15)](#eq-15) 的更新。

| 方法 | 成功率 | 迭代次数（中位数 / 90% 分位） | 不可达时离最优还差 | 不可达时的抖动 |
|---|---|---|---|---|
| CCD | 90% | 8.5 / 39.5 | 0.0002 | $$1.3\times10^{-4}$$ |
| FABRIK | 100% | 3.5 / 11.2 | 0 | $$4\times10^{-16}$$ |
| 雅可比转置 | 60% | 23 / 32.7 | 0.0082 | $$9.4\times10^{-4}$$ |
| 伪逆 | 100% | 6 / 9 | 0.82 | 3.7 |
| 阻尼最小二乘 $$\lambda = 0.5$$ | 100% | 9 / 15 | 0.071 | 0.13 |
| CCD + 关节限制 ±60° | 38% | 26 / 39.6 | 0.32 | $$6\times10^{-8}$$ |

迭代次数只统计成功的目标。“离最优还差”是最终末端误差减去最小可能的误差（目标距离减 4），取中位数；“抖动”是最后 10 次迭代里末端误差变化量的最大值，取中位数。每次迭代的耗时在这个 Python 实现里都是 25–40 微秒，差别不大，只有相对意义。

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/ik_convergence.png" alt="六种 IK 方法在可达目标上的收敛曲线">
<figcaption>40 个可达目标上，末端误差随迭代次数的中位数（对数坐标），点线是 10⁻³ 的成功阈值。FABRIK 最快，伪逆在几次之后很快到达机器精度附近，雅可比转置最慢；带 ±60° 限制的 CCD 有一半以上目标够不着，中位数停在 0.3 左右。</figcaption>
</figure>

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/ik_poses.png" alt="各方法对一个可达和一个不可达目标给出的姿态">
<figcaption>同一个目标，不同方法给出不同的姿态（括号里是迭代次数）。左：可达目标，CCD 的末端关节弯得最多，伪逆和 DLS 的姿态更均匀。右：不可达目标，FABRIK、CCD、雅可比转置都把链伸直指向目标；伪逆在奇异位形（伸直）附近来回跳，50 次后停在一个弯折的姿态；DLS 没有伸到最直，但很稳定。</figcaption>
</figure>

几点观察：

1. **FABRIK 在这里全面最好**：所有可达目标都在十几次内收敛，不可达时精确地伸直，没有抖动。这是它在游戏引擎里流行的原因。
2. **伪逆收敛快，但在不可达（伸直）时完全失控**，抖动是末端误差本身的量级。这正是 [式 (15)](#eq-15) 中 $$1/\sigma$$ 的问题。**DLS** 用 $$\lambda$$ 换来了稳定，抖动小一个数量级以上，代价是不可达时停在离伸直还差 0.07 的位置、可达时多用几次迭代。
3. **雅可比转置**是纯梯度下降，在 50 次内只有 60% 成功；它每步最便宜，适合每帧只迭代一两次、目标连续移动的跟踪场景。
4. **CCD** 简单可靠，但少数目标收敛很慢（90% 分位 39.5 次），姿态偏向末端弯曲。
5. 关节限制大大缩小了可达范围：±60° 的限制下，一半以上的目标（尤其是在链“背后”的目标）根本够不着，这不是算法的问题。

## 11. Retargeting

### 11.1 为什么不能直接拷贝关节旋转

动作数据（动作捕捉、动画师做的、网上下载的）都是为某一副骨骼做的。**retargeting**（动作重定向）要把它搬到另一个角色上：从演员到游戏角色，从一个角色到另一个体型完全不同的角色。最直接的想法是：两副骨骼的关节一一对应，把每个关节每一帧的局部旋转数值拷过去。这几乎总是错的，原因有三：

1. **绑定姿态不同**。源骨架的绑定姿态是 T-pose（手臂水平），目标是 A-pose（手臂斜向下 45°）。动画存的旋转是“相对绑定姿态”的（第 3.5 节）：源数据里“肩关节转 80°”表示从水平放下到几乎垂直；拷到 A-pose 的骨架上，就是从斜向下 45° 再转 80°，手臂插进身体。
2. **局部坐标轴朝向不同**。源骨架的关节轴和世界对齐，目标骨架每个关节的 y 轴沿骨头（Blender 的约定）。同样“绕局部 z 轴转 25°”，在源上是腿前后摆，在目标上是绕另一根轴转，完全是另一个动作。
3. **骨长和比例不同**。即使旋转全都对了，腿长的角色每步迈得更远；根关节的平移照搬源数据，步幅和身体移动对不上，脚在地上滑（滑步，foot sliding）；髋的高度不同，脚会悬空或插进地面。

<figure class="an-fig">
<svg viewBox="0 0 780 250" role="img" aria-label="两副骨架的绑定姿态和局部坐标轴不同：源是 T-pose、轴和世界对齐，目标是 A-pose、y 轴沿骨头">
  <defs>
    <marker id="anr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#d1495b"/></marker>
    <marker id="ang" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2e8b57"/></marker>
  </defs>
  <text x="20" y="24" class="ttl">源：T-pose，关节轴和世界对齐</text>
  <g stroke="#475467" stroke-width="2.2" fill="none"><path d="M150 180 L150 90"/><path d="M150 100 L230 100 L300 100"/><path d="M150 100 L70 100 L20 100"/><path d="M150 180 L135 215 M150 180 L165 215"/></g>
  <circle cx="230" cy="100" r="5" fill="#fff" stroke="#344054"/>
  <line x1="230" y1="100" x2="260" y2="100" stroke="#d1495b" stroke-width="1.8" marker-end="url(#anr)"/>
  <line x1="230" y1="100" x2="230" y2="70" stroke="#2e8b57" stroke-width="1.8" marker-end="url(#ang)"/>
  <text x="240" y="64" class="sm">肘关节：x 右、y 上</text>
  <text x="20" y="232" class="sm">“肩转 80°” = 手臂从水平放到下垂</text>
  <line x1="390" y1="20" x2="390" y2="245" stroke="#e4e7ec"/>
  <text x="410" y="24" class="ttl">目标：A-pose，y 轴沿骨头</text>
  <g stroke="#d1495b" stroke-width="2.2" fill="none"><path d="M560 190 L560 90"/><path d="M560 100 L612 152 L658 198"/><path d="M560 100 L508 152 L462 198"/><path d="M560 190 L545 225 M560 190 L575 225"/></g>
  <circle cx="612" cy="152" r="5" fill="#fff" stroke="#344054"/>
  <line x1="612" y1="152" x2="633.2" y2="173.2" stroke="#2e8b57" stroke-width="1.8" marker-end="url(#ang)"/>
  <line x1="612" y1="152" x2="633.2" y2="130.8" stroke="#d1495b" stroke-width="1.8" marker-end="url(#anr)"/>
  <text x="640" y="128" class="sm">肘关节：y 沿前臂</text>
  <text x="410" y="70" class="sm">直接拷贝“肩转 80°”：</text>
  <text x="410" y="88" class="sm">从 45° 再往下转 80°，手臂插进身体</text>
  <text x="410" y="232" class="sm">同样的旋转数值，绕的是不同的轴、从不同的起点转</text>
</svg>
<figcaption>retargeting 的两个主要障碍：绑定姿态不同（T-pose 和 A-pose），以及关节局部坐标轴的约定不同。局部旋转的数值只有在同一副骨骼上才有意义。</figcaption>
</figure>

### 11.2 骨骼映射

第一步是建立两副骨骼之间的**关节对应**：源的 `LeftUpLeg` 对目标的 `thigh_l`，源的三节脊椎对目标的两节等。名字没有统一标准（Mixamo、Unreal、Unity Humanoid、SMPL 各有一套），所以引擎通常定义一个“人形”中间模板（Unity 的 Humanoid Avatar、Unreal 的 IK Rig），每个角色先映射到模板上。关节数不同时，多出来的关节保持绑定姿态，或者把旋转按比例分摊到几节上（例如脊椎）。下面假设对应已经建立。

### 11.3 相对参考姿态转换旋转

核心思想是：**不传递局部旋转的数值，而是传递“相对一个共同参考姿态，每根骨头在模型空间里转了多少”**。

1. **对齐参考姿态**。选一个两副骨骼都能摆出的参考姿态，通常是 T-pose。源骨架的绑定姿态就是 T-pose；目标骨架是 A-pose，就先把它摆成 T-pose：从根往下，对每个关节，把它的骨头方向转到和源骨架绑定姿态里对应骨头相同的方向。记两者在参考姿态下的全局旋转为 $$\bar R_j^{\text{src}}$$、$$\bar R_j^{\text{tgt}}$$。
2. **传递模型空间里的旋转变化**。每一帧，源骨头 $$j$$ 的全局旋转相对参考姿态的变化是 $$R_j^{\text{src}}(t)\,(\bar R_j^{\text{src}})^\top$$（模型空间里的一个旋转）；让目标骨头做同样的变化：

<span id="eq-16"></span>

$$
R_j^{\text{tgt}}(t) = R_j^{\text{src}}(t)\,\big(\bar R_j^{\text{src}}\big)^\top\, \bar R_j^{\text{tgt}}
\tag{16}
$$

3. **换回局部旋转**。目标骨架要的是相对父关节的旋转（还要去掉目标自己的绑定旋转，第 3.5 节）：

<span id="eq-17"></span>

$$
R_j^{\text{local}} = \big(R_{p(j)}^{\text{tgt}}\big)^\top R_j^{\text{tgt}},\qquad
R_j^{\text{anim}} = \big(R_j^{\text{rest}}\big)^\top R_j^{\text{local}}
\tag{17}
$$

[式 (16)](#eq-16) 里 $$(\bar R^{\text{src}})^\top \bar R^{\text{tgt}}$$ 是一个只和两副骨骼有关的常数旋转，可以预先算好。它同时消除了绑定姿态的差别和局部轴约定的差别：两者都已经包含在 $$\bar R^{\text{tgt}}$$ 里了。

```python
def retarget(rot_s, root_s, scale_root=True):
    """Eq. (16): R_t(t) = R_s(t) R_s(ref)^T R_t(ref) in model space, then back to local."""
    Gs_ref = src.bind()[:, :3, :3]                       # source bind = reference (T-pose)
    Gt_ref = reference_pose(tgt, src)
    out = np.empty_like(rot_s)
    for f in range(len(rot_s)):
        Gs = global_rotations(src, rot_s[f])
        Gt = Gs @ np.swapaxes(Gs_ref, -1, -2) @ Gt_ref
        out[f] = to_local(tgt, Gt)
    root = root_s * (H_TGT / H_SRC if scale_root else 1.0)
    return out, root
```

`reference_pose` 做第 1 步（把目标的每根骨头转到和源的 T-pose 同向），`to_local` 做 [式 (17)](#eq-17)，完整代码在 `retarget.py`。

### 11.4 根运动缩放和脚接触

旋转对了，骨头的**方向**就和源一样，但骨长不同，位置还不对：

- **根运动缩放**：腿长的角色走同样的步子，身体前进得更多。最简单的办法是把根关节的平移乘以两者髋高之比 $$h^{\text{tgt}} / h^{\text{src}}$$。腿的各段比例不同时（例如目标的大腿相对更长），按髋高缩放只是近似，仍会有少量滑步。
- **脚接触修正**：在源数据里检测脚的着地帧（脚踝足够低、几乎不动），retarget 之后，在这些帧里用两骨骼 IK（第 10.2 节）把目标的脚**钉**在着地开始时的位置，膝盖的弯曲方向用骨盆的前方作极点。这就是“滑步用 IK 修正”。着地和离地的切换帧要把 IK 的权重渐入渐出，否则脚会跳一下。

Gleicher [[12]](#ref-12) 把这件事写成一个整体的时空优化：以“和源动作尽量接近”为目标，以脚的接触位置等为约束，对整段动画的所有帧一起解，避免逐帧 IK 带来的不连续。现代引擎的 retargeting 工具（如 Unreal 的 IK Retargeter）基本上是第 11.3 节的旋转转换加上一系列 IK 修正。

### 11.5 实验

源骨架有 18 个关节（骨盆、三节脊椎和头、双臂各三节、双腿各四节），T-pose 绑定，关节轴和世界对齐（x 向前、y 向上、z 向角色左侧），髋高 1.0。源动作是程序生成的两个步态周期的行走（60 帧，30 fps）：髋前后摆 ±25°、膝在摆动期弯曲、手臂从 T-pose 放下 80° 再和腿反相摆动；根关节的平移按“着地的那只脚不动”反算，所以源动作的脚完全不滑。目标骨架大腿长 25%、小腿长 10%、手臂短 10%、脊椎长 10%，髋高 1.1575；A-pose 绑定，每个关节的局部 y 轴沿骨头。

| 方法 | 上臂方向误差 | 大腿 / 小腿方向误差 | 着地时脚踝每帧滑动 | 着地时脚踝高度误差 |
|---|---|---|---|---|
| 直接拷贝局部旋转和根平移 | 48.0° | 31.7° / 53.2° | 0.119 | 0.0062 |
| 按 [式 (16)](#eq-16) 转换旋转，根平移不缩放 | 0° | 0° / 0° | 0.0091 | 0.0062 |
| 转换旋转 + 根平移乘 1.1575 | 0° | 0° / 0° | 0.0019 | 0.0017 |
| 再加脚部两骨骼 IK | 0° | 1.2° / 1.3° | 0 | 0 |

方向误差是目标骨头和源骨头在模型空间里的夹角，对 60 帧取平均；滑动和高度误差只统计源动作里着地的帧（长度单位以源骨架的髋高为 1）。

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/retarget_poses.png" alt="源动作、直接拷贝、转换旋转、加脚部 IK 四种结果的侧视图，以及两副骨架的绑定姿态">
<figcaption>侧视图（x 向右为前方，深色是左半身），每个面板叠画第 0、12、24 帧。直接拷贝时，因为局部轴不同，腿的旋转绕错了轴，膝盖反折、脚抬到空中；手臂在侧视图里看不出，但从上表看偏了 48°。转换后的骨架做出了和源相同的动作。最右：两副骨架的绑定姿态正面图。</figcaption>
</figure>

<figure class="an-fig">
<img src="/deep-learning/assets/3d-animation/retarget_foot.png" alt="左脚踝前后位置随时间的变化">
<figcaption>左脚踝的前后位置，灰色背景是左脚着地的帧，理想情况下这时曲线应该是水平的。根平移不缩放时（虚线），着地期间脚明显向后滑；按髋高缩放后几乎水平，还有一点残余（腿的两段比例和髋高比例不同）；加了 IK 后完全水平。</figcaption>
</figure>

- **旋转的转换是必须的**：直接拷贝时骨头的方向平均偏了 30°–50°，这已经不是“不太准”，而是另一个动作。转换后所有骨头的方向和源完全一致（误差 0°）。
- **根运动要按比例缩放**：不缩放时，着地期间脚踝每帧滑 0.009，30 fps 下约每秒 0.27 个髋高，非常明显；按髋高缩放后降到五分之一。
- **IK 修掉剩下的滑步和高度误差**，代价是腿的方向和源有 1° 左右的偏差。从图里还能看到 IK 的一个副作用：着地结束、IK 松开的那一帧，脚踝的位置有一个小跳变，实际系统要在接触切换前后几帧里渐变 IK 的权重。

## 12. 数据和格式

### 12.1 BVH

**BVH**（Biovision Hierarchy）是最常见的动作捕捉数据格式，一个纯文本文件分两部分：`HIERARCHY` 描述骨架，`MOTION` 是每帧的数据。

```text
HIERARCHY
ROOT Hips
{
  OFFSET 0.0 0.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Thigh
  {
    OFFSET 0.0 -1.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Shin
    {
      OFFSET 0.0 -4.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0.0 -4.0 0.0
      }
    }
  }
}
MOTION
Frames: 3
Frame Time: 0.033333
0.0 9.0 0.0   0.0 0.0 0.0   0.0 0.0 0.0    0.0 0.0 0.0
0.0 9.0 0.0   0.0 0.0 0.0  30.0 0.0 0.0  -60.0 0.0 0.0
1.0 9.0 0.0  90.0 0.0 0.0   0.0 0.0 0.0    0.0 0.0 0.0
```

- **层级**：花括号嵌套表示父子关系；`OFFSET` 是关节在父坐标系里的位置（即 [式 (1)](#eq-1) 的 $$t_j$$，绑定姿态的骨头向量）；`End Site` 是末端，只有偏移，用来确定最后一根骨头的长度。
- **通道**：每个关节声明自己在每帧有哪些数，按什么顺序。根关节通常 6 个（三个平移、三个旋转），其他关节 3 个旋转。
- **旋转**：单位是度，是欧拉角；**局部旋转等于按通道声明的顺序把各轴的旋转依次相乘**，例如 `Zrotation Xrotation Yrotation` 表示 $$R = R_z R_x R_y$$。不同文件的顺序可以不同，必须按声明的来，这是读 BVH 最常见的错误。
- **绑定姿态**：BVH 没有单独的绑定旋转，所有通道为 0 时的姿态（只由 `OFFSET` 决定）就是参考姿态，关节轴默认和世界对齐。CMU 等动作捕捉数据库的参考姿态不一定是 T-pose，retargeting 前要看清楚。
- **单位和朝向**：长度单位（厘米、英寸）、哪个轴朝上，BVH 都不规定。

一个极简的解析器和 FK（`bvh.py`），核心是按声明顺序读通道：

```python
        for j in range(J):
            R, t = np.eye(3), b["offsets"][j].copy()
            for ch in b["channels"][j]:                  # in the declared order
                v = row[col]
                col += 1
                if ch.endswith("position"):
                    t[AXIS[ch[0]].index(1)] += v         # root: offset + position channel
                else:
                    R = R @ axis_angle(AXIS[ch[0]], np.radians(v))
            p = b["parents"][j]
            if p < 0:
                G[j] = (R, t)
            else:
                Rp, tp = G[p]
                G[j] = (Rp @ R, tp + Rp @ t)             # G_j = G_p @ L_j
            pos[f, j] = G[j][1]
```

对上面的示例，第 1 帧大腿绕 z 转 30°、膝再转 −60°：膝在 $$(2, 8 - 4\cos 30°) = (2, 4.536)$$，脚在 $$(0, 8 - 8\cos 30°) = (0, 1.072)$$，和手算一致（第 6.6 节第 10 项）。

### 12.2 动作捕捉

动作数据的主要来源：

- **光学动作捕捉**：演员穿贴满反光标记点的衣服，几十台红外相机三角化出每个标记点的三维位置，再用（带约束的）IK 解出骨架每帧的关节旋转。精度最高，电影和游戏的主力。
- **惯性动作捕捉**：身上绑十几个惯性传感器（IMU），直接测每段肢体的朝向。不怕遮挡、可以在户外，但位置会漂移。
- **单目 / 多目视频**：用神经网络从视频里估计 SMPL 的 $$\theta$$（或关键点再 IK），门槛最低，精度和稳定性最差，常有抖动和脚的滑动，需要后处理。

不管来源，输出都是“一副骨架 + 每帧的关节旋转”，然后经过清理（去噪、补洞、修脚接触）和 retargeting 才能用到角色上。

### 12.3 glTF 和 FBX 里的蒙皮

**glTF 2.0** [[13]](#ref-13) 是 Khronos 的开放格式，结构清楚，适合理解：

- **节点**（node）组成一棵树；每个节点有局部变换，用 `translation`、`rotation`、`scale`（TRS）或一个 `matrix` 给出。`rotation` 是单位四元数，**顺序是 $$(x, y, z, w)$$**，和本文的 $$(w, x, y, z)$$ 相反。
- **skin** 对象：`joints` 列出用作关节的节点下标；`inverseBindMatrices` 指向一组 $$4\times4$$ 矩阵（和 `joints` 一一对应），就是第 3.4 节的 $$B_j^{-1}$$。
- **网格的顶点属性**：`JOINTS_0` 是每个顶点的 4 个关节编号（指向 `skin.joints` 数组的下标，不是节点下标），`WEIGHTS_0` 是对应的 4 个权重；更多影响用 `JOINTS_1` / `WEIGHTS_1`。规范要求权重之和尽可能接近 1，用 8 位或 16 位整数存储时要在取整后重新归一化。
- **关节矩阵**：每个关节的 joint matrix = 关节节点的当前全局变换 × 它的逆绑定矩阵，即 $$M_j = G_j B_j^{-1}$$；顶点着色器里按 `WEIGHTS_0` 把 4 个关节矩阵加权相加，就是 [式 (5)](#eq-5)。带蒙皮的网格节点自身的变换要忽略。
- **动画**：每个 channel 指向一个节点的 `translation`、`rotation`、`scale` 或 morph target 的 `weights`；sampler 给出时间和值，插值方式是 `STEP`、`LINEAR`（旋转用 slerp）或 `CUBICSPLINE`（每个关键帧存入切线、值、出切线，就是 [式 (13)](#eq-13) 的 Hermite）。

**FBX** 是 Autodesk 的专有格式，DCC 软件和游戏引擎之间最常用。概念相同（骨骼节点、cluster 里的顶点权重、绑定姿态矩阵），但细节多：关节有 pre-rotation / post-rotation、旋转顺序可以逐节点设置、单位和坐标轴朝向随导出设置变化。从 FBX 转到 glTF 时，最常见的问题就是这些额外的旋转和坐标轴转换没处理对。

## 13. 运行时和延伸

### 13.1 GPU 上的蒙皮

LBS 天然适合 GPU：每帧 CPU 只算 $$K$$ 个关节的 $$M_j$$（几十到几百个 $$4\times4$$ 矩阵），作为 uniform 数组或纹理传给 GPU；每个顶点在顶点着色器里独立计算（下面是 GLSL 的写法示意，没有在本文的环境里编译运行）：

```glsl
mat4 skin = a_weight.x * u_joint[a_joint.x] + a_weight.y * u_joint[a_joint.y]
          + a_weight.z * u_joint[a_joint.z] + a_weight.w * u_joint[a_joint.w];
gl_Position = u_viewProj * skin * vec4(a_position, 1.0);
v_normal = normalize(mat3(skin) * a_normal);      // 近似：不求逆转置
```

这几行就是 glTF 教程里的写法 [[13]](#ref-13)，也是 `JOINTS_0` / `WEIGHTS_0` 是 4 维的原因。DQS 只是把 `u_joint` 换成每个关节两个 `vec4`，混合后多一次归一化。顶点很多、或者一帧要用同一个蒙皮结果渲染多次（阴影、多个视角）时，也常用 compute shader 先把蒙皮结果写回一个顶点缓冲。

### 13.2 次级动画和物理

骨骼动画给出的是“主动”的运动。头发、衣服、尾巴、胖子肚子上的肉，这些跟着身体被动晃动的部分叫**次级动画**（secondary motion）。常见做法从便宜到贵：

- **弹簧骨骼**（spring bones / jiggle bones）：在头发、尾巴里放几根额外的骨头，每根用一个阻尼弹簧追随它在动画里的目标位置，滞后和回弹就出来了。游戏里最常用。
- **布料和软体模拟**：用质点–弹簧或位置约束动力学（PBD）模拟衣服、肌肉，把骨骼蒙皮的结果作为驱动和碰撞体。
- **烘焙**：离线做高质量的模拟，再用第 5.5 节的蒙皮分解把结果压缩成骨骼动画。

### 13.3 和神经网络的连接

这套经典管线正在和神经网络结合，本文的内容是这些方法共同的“坐标系”：

- **学习绑骨和权重**：RigNet [[16]](#ref-16) 用图神经网络从网格直接预测骨架和蒙皮权重，替代第 5 节的手工或几何方法。
- **神经网络 avatar**：以 SMPL（第 8.3 节）为骨架，在 T-pose 空间里用网络或三维高斯表示外观和衣服，用 LBS（权重常从 SMPL 的最近顶点继承，或者一起学）摆到任意姿态，再渲染；姿态相关的褶皱由一个以 $$\theta$$ 为条件的网络预测，相当于学出来的修正形变（第 8.2 节）。面向说话数字人时，面部与嘴型驱动常接在 blend shape / FLAME 或音频条件分支上（见[音频驱动与口型同步篇第 1.2 节](/deep-learning/audio-driven-lipsync/#12-两条路线)），而扩展到半身与手部时，手部高自由度骨骼姿态的控制与稳定性成为核心难点（见[半身与手部数字人篇第 3.1 节](/deep-learning/upper-body-hand-avatar/#31-自由度)）。
- **动作生成**：用扩散模型或 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）生成关节旋转序列，例如 MDM [[17]](#ref-17) 从文本生成动作，或从语音先生成半身与手势骨架序列再驱动渲染（见[半身与手部数字人篇第 6.2 节](/deep-learning/upper-body-hand-avatar/#62-第一阶段音频到手势)）。生成的仍是本文的局部旋转（常用 6D 表示）和根轨迹，之后同样要做 FK、蒙皮、脚接触修正和 retargeting。

本系列接下来讲三维场景的表示：[NeRF](/deep-learning/nerf/)、[3D Gaussian Splatting](/deep-learning/3dgs/) 和 [Triplane](/deep-learning/triplane/)。把它们放进 SMPL 的 T-pose 空间、再用本文的 LBS 驱动，就是高斯 avatar 这类可驱动数字人的基本做法（见[3D Gaussian Splatting 篇第 9.5 节](/deep-learning/3dgs/#95-数字人高斯-avatar)）。

## 14. 总结

| 主题 | 要点 | 公式 / 代码 |
|---|---|---|
| 骨骼 | 关节树；每个关节存相对父关节的局部变换，平移是骨头向量，旋转由动画给出 | [式 (1)](#eq-1)，`Skeleton` |
| 正向运动学 | 按父在前的顺序累乘：$$G_j = G_{p(j)} L_j$$ | [式 (2)](#eq-2)，`Skeleton.fk` |
| 逆绑定矩阵 | 顶点存在模型空间；$$B_j^{-1}$$ 把它变到关节局部坐标，$$M_j = G_j B_j^{-1}$$；绑定姿态下 $$M_j = I$$ | [式 (3)](#eq-3)、[式 (4)](#eq-4) |
| LBS | $$v' = \sum_j w_j M_j v$$，先混合矩阵再乘一次 | [式 (5)](#eq-5)，`lbs` |
| 权重 | 非负、和为 1、每顶点 ≤ 4；手绘、距离、热扩散、BBW、从示例拟合 | [式 (6)](#eq-6)，`fit_weights` |
| LBS 的缺陷 | 旋转的平均带缩放 $$\cos(\varphi/2)$$：糖纸扭曲、弯曲塌陷；调权重修不好 | [式 (8)](#eq-8)；实验：厚度精确等于 $$\cos(\varphi/2)$$ |
| DQS | 混合对偶四元数再归一化，每个顶点得到刚体变换；弯曲时外侧鼓起约 10% | [式 (9)](#eq-9)、[式 (10)](#eq-10)，`dqs` |
| 其他形变 | blend shape（面部）、姿态修正形变、SMPL = 形状 + 姿态修正 + LBS | [式 (11)](#eq-11)、[式 (12)](#eq-12) |
| 插值 | 三次 Hermite / Bezier；旋转在局部空间用 slerp；混合、叠加、根运动 | [式 (13)](#eq-13) |
| IK | 两骨骼用余弦定理 + 极点；通用链用 FABRIK、CCD、DLS；伪逆在奇异位形附近抖动 | [式 (14)](#eq-14)、[式 (15)](#eq-15) |
| retargeting | 在模型空间里传递相对参考姿态的旋转；根运动按髋高缩放；脚接触用 IK 钉住 | [式 (16)](#eq-16)、[式 (17)](#eq-17) |
| 格式 | BVH：层级 + 按声明顺序的欧拉角；glTF：`inverseBindMatrices`、`JOINTS_0` / `WEIGHTS_0`、四元数 xyzw | `bvh.py` |

## 15. 自检

1. 一个可以做骨骼动画的角色由哪四样东西组成？哪些在每一帧会变？
2. 写出正向运动学的递推式。为什么动画存的是局部旋转而不是全局旋转？
3. 逆绑定矩阵是什么？为什么需要它？绑定姿态下蒙皮矩阵 $$M_j$$ 等于什么？
4. 推导 LBS 的公式。为什么可以先把矩阵加权求和、再乘顶点？
5. 蒙皮权重为什么要非负、和为 1？“每个顶点最多 4 根骨头”是数学要求还是工程约定，为什么？
6. [第 4.6 节](#46-数值示例两根骨头的手臂)的例子里，权重 0.5 / 0.5 的顶点在肘弯 90° 后到肘关节的距离为什么从 0.5 变成 0.354？一般地，转角 $$\varphi$$ 时缩小多少？
7. 糖纸扭曲和弯曲塌陷的共同数学原因是什么？为什么调整权重不能消除它们？
8. 对偶四元数怎样表示一个刚体变换？DQS 为什么不会塌陷？实现时要注意什么？它自己有什么问题？
9. 法向量为什么要乘混合矩阵的逆转置？
10. SMPL 由哪几部分组成？形状和姿态各有几个参数？姿态 blend shape 的 207 是怎么来的？
11. 为什么旋转的关键帧插值要用 slerp，并且要在局部空间里做？
12. 两骨骼 IK 怎样求解？三维里为什么需要极点？
13. 比较 CCD、FABRIK、雅可比伪逆和阻尼最小二乘：目标不可达时各自的表现如何？为什么伪逆会抖动？
14. 为什么不能把一个角色的关节局部旋转直接拷到另一个角色上？正确的转换怎样做？retargeting 之后为什么还会滑步，怎样修？

<details markdown="1">
<summary>参考答案</summary>

1. 网格（绑定姿态下的顶点）、骨骼（关节层级和绑定姿态）、蒙皮权重、动画曲线。前三样建模时确定，每帧只有动画曲线给出的关节旋转（和根平移）在变，由它算出新的关节变换和顶点位置。
2. $$G_j = G_{p(j)} L_j$$，根关节 $$G = L$$；按父关节在前的顺序一次循环。动画描述的是相对父关节的转动（肘弯 30° 与上臂朝向无关）；存全局旋转的话，动一个关节就要改它整棵子树的数据，插值和混合也会让父子关节互相干扰。
3. 绑定姿态下关节全局变换 $$B_j$$ 的逆。顶点存在模型空间里，$$B_j^{-1} v$$ 把它变成关节 $$j$$ 局部坐标系里的坐标（绑定后固定不变），再乘当前的 $$G_j$$ 放回模型空间。没有它，模型空间坐标会被当成局部坐标，多出一段平移。绑定姿态下 $$G_j = B_j$$，$$M_j = I$$，网格不动。
4. 跟随关节 $$j$$ 刚性运动的位置是 $$M_j v$$（[式 (4)](#eq-4)），按权重平均得到 $$\sum_j w_j M_j v$$。矩阵乘法是线性的，$$\sum_j w_j (M_j v) = (\sum_j w_j M_j) v$$，所以每个顶点先混合出一个矩阵再乘一次。
5. 和为 1 保证整体刚体运动（所有 $$M_j$$ 相同）时顶点也做同样的运动，否则平移会被缩放；非负保证结果是各骨头位置的凸组合，不会出现反向拉动和放大。最多 4 根是工程约定：GPU 顶点属性正好是 `vec4`（glTF 的 `JOINTS_0` / `WEIGHTS_0`），计算和带宽更少，也强制了局部性。
6. 两个候选位置 $$(2, 0.5)$$ 和 $$(1.5, 0)$$ 都在以肘关节为圆心、半径 0.5 的圆上，平均值在弦的中点，离圆心 $$0.5 \cos 45° = 0.354$$。一般地 $$\tfrac12(I + R(\varphi))$$ 在垂直于转轴的平面里是“转 $$\varphi/2$$ 再缩放 $$\cos(\varphi/2)$$”。
7. 旋转矩阵的线性组合不是旋转矩阵，带有一个缩放（[式 (8)](#eq-8)）。扭转时缩放发生在截面内（糖纸），弯曲时发生在弯曲平面内（塌陷）。缩放的大小只取决于两根骨头的相对转角和权重，只要权重介于 0 和 1 之间就存在；改权重只改变它出现的位置，第 5.5 节的拟合实验也说明了这一点。
8. $$\hat q = q_r + \varepsilon \tfrac12 (0, t) q_r$$，平移由 $$t = 2 q_d q_r^*$$ 读回。DQS 把对偶四元数加权求和再除以对偶范数，结果一定是单位对偶四元数，即刚体变换，没有缩放，所以不塌陷；两个绕同一点的旋转混合成绕该点转中间角度。实现时要先按基准骨头统一符号（$$\hat q$$ 和 $$-\hat q$$ 相加会抵消）。问题：弯曲时外侧鼓包（实验中约 1.1 倍半径），不能表示缩放，大角度时结果依赖基准骨头的选择。
9. 切向量按 $$Au$$ 变换，法向量要和所有变换后的切向量垂直：$$(A^{-\top}n)^\top (Au) = n^\top u = 0$$。$$A$$ 是旋转时 $$A^{-\top} = A$$，但 LBS 混合出的 $$A$$ 带缩放和剪切，直接乘 $$A$$ 会让法向量不再垂直于表面。
10. 模板 $$\bar T$$（6890 个顶点）+ 形状 blend shape $$B_S(\beta)$$ + 姿态 blend shape $$B_P(\theta)$$，关节位置 $$J(\beta)$$ 由回归矩阵从顶点预测，最后用 24 个关节的 LBS 摆姿态（每个顶点最多 4 个关节）。形状 $$\beta$$ 常用 10 维；姿态 $$\theta$$ 是 24 个关节的轴角，72 个数。207 = 23 个非根关节 × 旋转矩阵的 9 个元素（减去 T-pose 时的值）。
11. 旋转矩阵或欧拉角逐分量插值得不到正确的旋转（矩阵不再正交、欧拉角走弯路且有万向节锁），四元数 slerp 沿球面匀速插值。在局部空间插值是因为动画定义在局部空间；插值全局旋转会把父关节的运动混进子关节，造成扭曲。
12. 根到目标的距离 $$d$$ 截到 $$[\lvert a-b\rvert, a+b]$$，余弦定理给出根关节处的角 $$\alpha$$ 和膝的内角；膝在 $$A + a(\cos\alpha\, u + \sin\alpha\, v)$$。三维里膝可以绕根–目标连线转一圈，都满足长度约束，极点用来选定弯曲平面（$$v$$ 是极点方向去掉沿 $$u$$ 的分量）。
13. 不可达时，FABRIK 精确伸直且不抖动，CCD 也基本伸直；雅可比转置慢慢伸直；伪逆在链接近伸直时 $$J$$ 有一个奇异值趋于 0，$$J^+$$ 里的 $$1/\sigma$$ 让关节角一步跳很远，来回抖动（实验中抖动 3.7）；DLS 把 $$1/\sigma$$ 换成 $$\sigma/(\sigma^2+\lambda^2)$$，稳定（抖动 0.13），但停在离伸直稍远的地方（差 0.07）。
14. 局部旋转是相对各自的绑定姿态和局部轴定义的，两副骨骼的绑定姿态（T-pose / A-pose）和轴约定不同，同样的数值是不同的动作；骨长不同也会让位置对不上。正确做法是把两副骨骼对齐到同一个参考姿态，传递模型空间里相对参考姿态的旋转变化 $$R^{\text{src}}(t) (\bar R^{\text{src}})^\top \bar R^{\text{tgt}}$$，再换回目标的局部旋转。之后还会滑步，是因为根平移和腿长不匹配：根平移按髋高之比缩放，剩下的用脚部 IK 在着地帧把脚钉住（并在切换处渐变 IK 权重）。

</details>

## 16. 要点回顾

- 骨骼动画 = 网格 + 骨骼 + 蒙皮权重 + 动画曲线；每帧：采样局部旋转 → 正向运动学 $$G_j = G_{p(j)} L_j$$ → 蒙皮矩阵 $$M_j = G_j B_j^{-1}$$ → 蒙皮。
- 逆绑定矩阵把模型空间的顶点变到关节的局部坐标；绑定姿态下所有 $$M_j = I$$，这是最好用的检查。
- LBS：$$v' = \sum_j w_j M_j v$$；权重非负、和为 1、每顶点最多 4 根骨头（GPU 的 `vec4`）。
- 权重来自手绘、距离衰减、热扩散（Pinocchio）、有界双调和权重，或从示例动画拟合；拟合对一个顶点是带约束的小最小二乘。
- 旋转矩阵的平均不是旋转：权重各半时缩放 $$\cos(\varphi/2)$$，造成糖纸扭曲和弯曲塌陷，调权重修不好；实验中厚度和最细处半径精确等于 $$\cos(\varphi/2)$$。
- DQS 混合对偶四元数并归一化，每个顶点得到刚体变换，截面不塌；代价是弯曲时外侧鼓包（约 10%）。实际中还有扭转骨、LBS/DQS 混合、旋转中心蒙皮和修正形状。
- SMPL = 模板 + 形状 blend shape（$$\beta$$ 常用 10 维）+ 姿态 blend shape（207 维特征）+ 24 关节的 LBS，处处可微，是很多神经网络 avatar 的骨架。
- 关键帧插值用三次 Hermite / Bezier，旋转在局部空间里用 slerp；混合、叠加动画和根运动都是在局部旋转上做文章。
- IK：两骨骼用余弦定理加极点；FABRIK 快且稳；伪逆在奇异位形附近抖动，用阻尼最小二乘。
- retargeting：传递模型空间里相对共同参考姿态的旋转变化，根运动按髋高缩放，脚接触用 IK 修。
- **易错点**：$$G_j = G_{p(j)} L_j$$ 的乘法顺序；忘了逆绑定矩阵（绑定姿态下网格就错位）；权重截断到 4 个后忘了重新归一化；DQS 混合前不统一四元数符号；法向量直接乘混合矩阵（有缩放时要逆转置）；旋转插值在全局空间做或用欧拉角；BVH 的旋转不按通道声明顺序相乘；glTF 的四元数是 $$(x, y, z, w)$$；retargeting 直接拷贝局部旋转；脚部 IK 在接触切换时不渐变权重。
