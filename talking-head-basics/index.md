---
layout: note
title: "数字人基础：说话人视频的发展脉络与人脸、人体表示"
description: "Foundations for talking-head and avatar generation: face detection, landmarks and least-squares similarity alignment, the 3D morphable model with its PCA basis and MAP landmark fitting, FLAME and ARKit blendshapes, SMPL fitting to 2D keypoints and whole-body skeletons, and the path from Wav2Lip and SadTalker to NeRF, 3DGS and diffusion avatars."
date: 2026-12-08 13:40:00 -0800
tags: [Animation, 3D, "Video & Avatar"]
keywords: >-
  talking head, digital human, avatar, face detection, RetinaFace, MediaPipe Face Mesh, 68 landmarks, 300-W, face alignment, similarity transform, Umeyama, Procrustes, 3DMM, 3D morphable model, Basel Face Model, FaceWarehouse, PCA, Gaussian prior, MAP estimation, ridge regression, landmark fitting, weak perspective, Deep3DFaceRecon, DECA, EMOCA, FLAME, jaw rotation, pose corrective blendshapes, expression transfer, ARKit 52 blendshapes, SMPL, SMPLify, Geman-McClure, SMPL-X, MANO, OpenPose, COCO-WholeBody, DWPose, Wav2Lip, SyncNet, MakeItTalk, SadTalker, face-vid2vid, LivePortrait, AD-NeRF, GaussianTalker, TalkingGaussian, EMO, Hallo, Loopy, OmniHuman, LSE-D, LSE-C, CSIM, ArcFace, FID, FVD, LMD, NumPy.
summary: >-
  数字人一类文章的入口：先说清说话人视频要同时做到的五件事（身份、口型、头动与表情、真实感、实时）和二维、三维两条路线；再逐一推导人脸预处理（检测、68 / 478 点关键点、Umeyama 相似变换对齐的闭式解与手算）、3DMM（PCA 基与系数的高斯先验、弱透视投影、关键点拟合从 MAP 推到岭回归闭式解）、FLAME（5023 个顶点，颈、下颌、双眼关节，用 15° 下颌的弦与弧手算说明张嘴为什么是旋转而不是 blendshape）、ARKit 52 个语义 blendshape、SMPL 的 SMPLify 拟合与 DWPose 133 点骨架；最后梳理从 Wav2Lip、SadTalker、LivePortrait、NeRF / 3DGS 头像到 EMO、OmniHuman 等扩散方法的脉络和常用评测指标。附一个 NumPy 合成 3DMM 实验，CPU 几秒跑完。
---

<style>
.th-fig{margin:1.4em 0}
.th-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.th-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124;stroke:none}
.th-fig svg .sm{font-size:11px;fill:#667085}
.th-fig svg .it{font-size:11.5px;fill:#202124}
.th-fig svg .b{font-weight:600}
.th-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 数字人基础：说话人视频的发展脉络与人脸、人体表示

“视频与数字人”一类里后面的文章，从 Meta Muse 到开源流式架构、口型同步、个人定制和半身动作，都直接站在视频扩散模型上讨论实时系统。它们反复用到一些更早、更基础的东西：人脸怎样检测和对齐，三维人脸怎样用几十到几百个系数表示，张嘴为什么是一个关节旋转，人体姿态怎样从二维关键点拟合出来，以及这个领域是怎样从 GAN（generative adversarial network，生成对抗网络，见 [GAN 篇](/deep-learning/generative-models-2-gan/)）时代的口型修复一路走到端到端扩散的。本文把这些基础集中讲一遍。

重点放在两类“表示”上：一类是**人脸和人体的参数化模型**：3DMM（3D morphable model，三维可形变模型）、FLAME（Faces Learned with an Articulated Model and Expressions）、苹果 ARKit 定义的 blendshape（见[三维动画篇第 8.1 节](/deep-learning/3d-animation/#81-blend-shape)）、人体的 SMPL（Skinned Multi-Person Linear model），它们给出可解释、可拟合、可迁移的低维系数；另一类是**二维的几何信号**（检测框、关键点、骨架），它们便宜、稳定，是几乎所有数据管线和条件生成的第一步。前者给出完整的推导和手算，后者给出能直接用的代码。所有代码在 `code/avatar/face_models.py`，只依赖 NumPy，CPU 上几秒跑完；3DMM 的实验用的是程序生成的合成人脸，不依赖任何需要授权的人脸模型数据。

## 参考资料

本文的人脸参数化模型部分主要参考 3DMM 原论文 [[1]](#ref-1)、Basel Face Model [[2]](#ref-2)、FLAME [[7]](#ref-7)，拟合方法参考 Deep3DFaceRecon [[4]](#ref-4)、DECA [[5]](#ref-5) 和 SMPLify [[14]](#ref-14)；对齐的闭式解来自 Umeyama [[9]](#ref-9)；技术脉络部分只做常规介绍，细节以各论文为准；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 3DMM**：Volker Blanz, Thomas Vetter. *A Morphable Model for the Synthesis of 3D Faces*. SIGGRAPH 1999. [DOI:10.1145/311535.311556](https://doi.org/10.1145/311535.311556)。三维人脸形状和纹理的 PCA 线性模型与“分析-合成”式拟合。
- <a id="ref-2"></a>**[2] Basel Face Model（BFM）**：Pascal Paysan et al. *A 3D Face Model for Pose and Illumination Invariant Face Recognition*. AVSS 2009. [项目页](https://faces.dmi.unibas.ch/bfm/)。公开的 3DMM，200 个人的扫描，形状和纹理各 199 个主成分。
- <a id="ref-3"></a>**[3] FaceWarehouse**：Chen Cao et al. *FaceWarehouse: A 3D Facial Expression Database for Visual Computing*. IEEE TVCG 2014. [DOI:10.1109/TVCG.2013.249](https://doi.org/10.1109/TVCG.2013.249)。150 人多种表情的三维数据，常用来构建表情基。
- <a id="ref-4"></a>**[4] Deep3DFaceRecon**：Yu Deng et al. *Accurate 3D Face Reconstruction with Weakly-Supervised Learning: From Single Image to Image Set*. CVPR Workshops 2019. [arXiv:1903.08527](https://arxiv.org/abs/1903.08527)。用 CNN 回归 BFM 身份、表情、纹理、光照和姿态系数（共 257 维）。
- <a id="ref-5"></a>**[5] DECA**：Yao Feng et al. *Learning an Animatable Detailed 3D Face Model from In-The-Wild Images*. SIGGRAPH 2021. [arXiv:2012.04012](https://arxiv.org/abs/2012.04012)。从单张图回归 FLAME 参数和细节位移。
- <a id="ref-6"></a>**[6] EMOCA**：Radek Daněček et al. *EMOCA: Emotion Driven Monocular Face Capture and Animation*. CVPR 2022. [arXiv:2204.11312](https://arxiv.org/abs/2204.11312)。在 DECA 上加情绪一致性损失，让表情系数更准。
- <a id="ref-7"></a>**[7] FLAME**：Tianye Li, Timo Bolkart, Michael J. Black, Hao Li, Javier Romero. *Learning a Model of Facial Shape and Expression from 4D Scans*. SIGGRAPH Asia 2017. [DOI:10.1145/3130800.3130813](https://doi.org/10.1145/3130800.3130813)，[项目页](https://flame.is.tue.mpg.de/)。本文第 5 节的公式和维度都对照这篇和官方发布的模型。
- <a id="ref-8"></a>**[8] ARKit blendshape**：Apple. *ARFaceAnchor.BlendShapeLocation*. [开发者文档](https://developer.apple.com/documentation/arkit/arfaceanchor/blendshapelocation)。52 个语义 blendshape 系数的定义。
- <a id="ref-9"></a>**[9] Umeyama**：Shinji Umeyama. *Least-Squares Estimation of Transformation Parameters Between Two Point Patterns*. IEEE TPAMI 1991. [DOI:10.1109/34.88573](https://doi.org/10.1109/34.88573)。相似变换最小二乘的 SVD 闭式解。
- <a id="ref-10"></a>**[10] RetinaFace**：Jiankang Deng et al. *RetinaFace: Single-stage Dense Face Localisation in the Wild*. CVPR 2020. [arXiv:1905.00641](https://arxiv.org/abs/1905.00641)。输出人脸框和 5 个关键点的检测器。
- <a id="ref-11"></a>**[11] MediaPipe Face Mesh**：Yury Kartynnik et al. *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*. CVPR Workshops 2019. [arXiv:1907.06724](https://arxiv.org/abs/1907.06724)，[MediaPipe](https://github.com/google-ai-edge/mediapipe)。468 个三维人脸网格点；加上虹膜细化后共 478 个。
- <a id="ref-12"></a>**[12] 300-W**：Christos Sagonas et al. *300 Faces in-the-Wild Challenge: The First Facial Landmark Localization Challenge*. ICCV Workshops 2013. [数据集页](https://ibug.doc.ic.ac.uk/resources/300-W/)。68 点标注方案。
- <a id="ref-13"></a>**[13] SMPL**：Matthew Loper et al. *SMPL: A Skinned Multi-Person Linear Model*. SIGGRAPH Asia 2015. [DOI:10.1145/2816795.2818013](https://doi.org/10.1145/2816795.2818013)。
- <a id="ref-14"></a>**[14] SMPLify**：Federica Bogo et al. *Keep it SMPL: Automatic Estimation of 3D Human Pose and Shape from a Single Image*. ECCV 2016. [arXiv:1607.08128](https://arxiv.org/abs/1607.08128)。把 SMPL 拟合到二维关节的目标函数。
- <a id="ref-15"></a>**[15] SMPL-X**：Georgios Pavlakos et al. *Expressive Body Capture: 3D Hands, Face, and Body from a Single Image*. CVPR 2019. [arXiv:1904.05866](https://arxiv.org/abs/1904.05866)。身体、FLAME 头部和 MANO 手的统一模型。
- <a id="ref-16"></a>**[16] MANO**：Javier Romero, Dimitrios Tzionas, Michael J. Black. *Embodied Hands: Modeling and Capturing Hands and Bodies Together*. SIGGRAPH Asia 2017. [arXiv:2201.02610](https://arxiv.org/abs/2201.02610)。
- <a id="ref-17"></a>**[17] OpenPose**：Zhe Cao et al. *OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields*. TPAMI 2019. [arXiv:1812.08008](https://arxiv.org/abs/1812.08008)。
- <a id="ref-18"></a>**[18] COCO-WholeBody**：Sheng Jin et al. *Whole-Body Human Pose Estimation in the Wild*. ECCV 2020. [arXiv:2007.11858](https://arxiv.org/abs/2007.11858)。133 点全身标注。
- <a id="ref-19"></a>**[19] DWPose**：Zhendong Yang et al. *Effective Whole-body Pose Estimation with Two-stages Distillation*. ICCV Workshops 2023. [arXiv:2307.15880](https://arxiv.org/abs/2307.15880)。
- <a id="ref-20"></a>**[20] SyncNet**：Joon Son Chung, Andrew Zisserman. *Out of Time: Automated Lip Sync in the Wild*. ACCV Workshops 2016. [项目页](https://www.robots.ox.ac.uk/~vgg/software/lipsync/)。
- <a id="ref-21"></a>**[21] Wav2Lip**：K R Prajwal et al. *A Lip Sync Expert Is All You Need for Speech to Lip Generation In the Wild*. ACM MM 2020. [arXiv:2008.10010](https://arxiv.org/abs/2008.10010)。
- <a id="ref-22"></a>**[22] MakeItTalk**：Yang Zhou et al. *MakeItTalk: Speaker-Aware Talking-Head Animation*. SIGGRAPH Asia 2020. [arXiv:2004.12992](https://arxiv.org/abs/2004.12992)。
- <a id="ref-23"></a>**[23] SadTalker**：Wenxuan Zhang et al. *SadTalker: Learning Realistic 3D Motion Coefficients for Stylized Audio-Driven Single Image Talking Face Animation*. CVPR 2023. [arXiv:2211.12194](https://arxiv.org/abs/2211.12194)。
- <a id="ref-24"></a>**[24] face-vid2vid**：Ting-Chun Wang, Arun Mallya, Ming-Yu Liu. *One-Shot Free-View Neural Talking-Head Synthesis for Video Conferencing*. CVPR 2021. [arXiv:2011.15126](https://arxiv.org/abs/2011.15126)。
- <a id="ref-25"></a>**[25] LivePortrait**：Jianzhu Guo et al. *LivePortrait: Efficient Portrait Animation with Stitching and Retargeting Control*. 2024. [arXiv:2407.03168](https://arxiv.org/abs/2407.03168)。
- <a id="ref-26"></a>**[26] AD-NeRF**：Yudong Guo et al. *AD-NeRF: Audio Driven Neural Radiance Fields for Talking Head Synthesis*. ICCV 2021. [arXiv:2103.11078](https://arxiv.org/abs/2103.11078)。
- <a id="ref-27"></a>**[27] GaussianTalker**：Kyusun Cho et al. *GaussianTalker: Real-Time High-Fidelity Talking Head Synthesis with Audio-Driven 3D Gaussian Splatting*. ACM MM 2024. [arXiv:2404.16012](https://arxiv.org/abs/2404.16012)。
- <a id="ref-28"></a>**[28] TalkingGaussian**：Jiahe Li et al. *TalkingGaussian: Structure-Persistent 3D Talking Head Synthesis via Gaussian Splatting*. ECCV 2024. [arXiv:2404.15264](https://arxiv.org/abs/2404.15264)。
- <a id="ref-29"></a>**[29] EMO**：Linrui Tian et al. *EMO: Emote Portrait Alive — Generating Expressive Portrait Videos with Audio2Video Diffusion Model under Weak Conditions*. ECCV 2024. [arXiv:2402.17485](https://arxiv.org/abs/2402.17485)。
- <a id="ref-30"></a>**[30] Hallo**：Mingwang Xu et al. *Hallo: Hierarchical Audio-Driven Visual Synthesis for Portrait Image Animation*. 2024. [arXiv:2406.08801](https://arxiv.org/abs/2406.08801)。
- <a id="ref-31"></a>**[31] Loopy**：Jianwen Jiang et al. *Loopy: Taming Audio-Driven Portrait Avatar with Long-Term Motion Dependency*. ICLR 2025. [arXiv:2409.02634](https://arxiv.org/abs/2409.02634)。
- <a id="ref-32"></a>**[32] OmniHuman-1**：Gaojie Lin et al. *OmniHuman-1: Rethinking the Scaling-Up of One-Stage Conditioned Human Animation Models*. 2025. [arXiv:2502.01061](https://arxiv.org/abs/2502.01061)。
- <a id="ref-33"></a>**[33] ArcFace**：Jiankang Deng et al. *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*. CVPR 2019. [arXiv:1801.07698](https://arxiv.org/abs/1801.07698)。CSIM 用它的人脸嵌入。
- <a id="ref-34"></a>**[34] FOMM**：Aliaksandr Siarohin et al. *First Order Motion Model for Image Animation*. NeurIPS 2019. [arXiv:2003.00196](https://arxiv.org/abs/2003.00196)。
- <a id="ref-35"></a>**[35] VOCA**：Daniel Cudeiro et al. *Capture, Learning, and Synthesis of 3D Speaking Styles*. CVPR 2019. [arXiv:1905.03079](https://arxiv.org/abs/1905.03079)。语音驱动 FLAME 网格。
- <a id="ref-36"></a>**[36] FaceFormer**：Yingruo Fan et al. *FaceFormer: Speech-Driven 3D Facial Animation with Transformers*. CVPR 2022. [arXiv:2112.05329](https://arxiv.org/abs/2112.05329)。
- <a id="ref-37"></a>**[37] LMD**：Lele Chen et al. *Lip Movements Generation at a Glance*. ECCV 2018. [arXiv:1803.10404](https://arxiv.org/abs/1803.10404)。关键点距离指标的常用出处。
- <a id="ref-38"></a>**[38] HMR**：Angjoo Kanazawa et al. *End-to-end Recovery of Human Shape and Pose*. CVPR 2018. [arXiv:1712.06584](https://arxiv.org/abs/1712.06584)。直接回归 SMPL 参数的网络。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 数字人要同时做到的五件事；二维路线与三维路线；总览图 |
| 2 | 符号约定 | 对齐、3DMM、FLAME、SMPL 各自的记号 |
| 3 | 人脸预处理 | 检测框与 5 点、68 / 478 点关键点；相似变换对齐的闭式推导与手算；视频裁剪的时间平滑 |
| 4 | 3DMM | 网格作为 $$3n$$ 维向量；PCA 基与系数的高斯先验；弱透视投影；关键点拟合从最大后验推到岭回归；交替优化；合成实验 |
| 5 | FLAME | $$M(\beta,\theta,\psi)$$ 的完整结构；4 个关节和 36 维姿态修正；下颌的弦与弧；表情的跨身份迁移 |
| 6 | 语义 blendshape | ARKit 52 个系数与 PCA 表情基的区别；音频怎样预测这些系数 |
| 7 | 人体表示 | SMPL 回顾；SMPLify 的目标函数与鲁棒核；SMPL-X、MANO；OpenPose / DWPose 骨架 |
| 8 | 技术脉络 | 口型修复 → 两阶段中间表示 → 三维神经头像 → 端到端扩散 → 实时流式；对比表 |
| 9 | 评测概览 | 口型同步、身份相似度、画质、关键点距离 |
| 10 | 本类文章地图 | 后续每篇文章解决哪一块 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

- **PCA（principal component analysis，主成分分析）、高斯分布、贝叶斯公式**：见[数学基础第 12.5 节](/deep-learning/math-foundation/#125-主成分分析pca)、[第 5.1 节](/deep-learning/math-foundation/#51-定义)和[第 3.3 节](/deep-learning/math-foundation/#33-贝叶斯公式)。
- **L2 正则**：见[神经网络基础第 3.3.2 节](/deep-learning/nn-basics/#332-正则化l2-与-l1)。
- **旋转与相机**：轴角见[三维基础篇第 4.2 节](/deep-learning/3d-basics/#42-轴角与旋转向量)，投影见[第 6.3 节](/deep-learning/3d-basics/#63-完整的投影)。
- **骨骼蒙皮与 blend shape**：LBS（linear blend skinning，线性混合蒙皮）见[三维动画篇第 4 节](/deep-learning/3d-animation/#4-线性混合蒙皮)，blend shape 和 SMPL 见[第 8.1 节](/deep-learning/3d-animation/#81-blend-shape)和[第 8.3 节](/deep-learning/3d-animation/#83-smpl把它们串成一个可微的人体模型)。
- **生成模型**：GAN 见 [GAN 篇](/deep-learning/generative-models-2-gan/)，视频扩散见[视频扩散基础篇](/deep-learning/video-diffusion-basics/)和[视频基础模型底座篇](/deep-learning/video-dit-vae/)。

## 1. 背景

### 1.1 一个说话人视频系统要同时做到什么

给定一张人像（或者一段这个人的视频）和一段语音，生成这个人说这段话的视频。听上去是一个任务，实际上是五个互相牵制的要求：

1. **身份保持**：生成的每一帧都必须“还是这个人”，五官比例、肤色、发型、牙齿都不能漂移。
2. **口型同步**：嘴型要跟发音一致，并且时间上对齐到几十毫秒以内；观众对嘴型错位非常敏感。
3. **头部动作与表情**：真人说话时会点头、转头、眨眼、挑眉，情绪变化时表情也跟着变。没有这些，即使口型正确，画面也像一张会动嘴的照片。
4. **真实感**：皮肤纹理、牙齿和口腔内部、头发边缘、光照都要像真实拍摄，不能有闪烁和伪影。
5. **实时**：用于对话的系统要在几百毫秒内开始出画面，并以 25 fps 左右持续输出。

这五条之间是有冲突的。身份保持希望模型尽量“照抄”参考图，动作和表情却要求它大幅改变画面；真实感希望模型足够大、采样步数足够多，实时却要求每帧只有几十毫秒的预算。整个领域二十多年的发展，基本就是在不同的时期、用不同的工具，在这五条之间找平衡。

### 1.2 两条路线：二维生成与三维建模

最朴素的想法是“直接改嘴”：只把参考视频里的嘴部区域按语音重画一遍，其余不动。这样身份和画质都有保证，但头和表情完全不动，而且嘴部和脸的其他部分常常衔接不好。要让整个头动起来，大致有两种思路：

<figure class="th-fig">
<svg viewBox="0 0 780 300" role="img" aria-label="说话人视频的两条路线：输入经可选的中间表示，走二维生成或三维建模渲染，输出视频">
  <defs><marker id="th-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="20" y="80" width="150" height="54" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="95" y="103" text-anchor="middle">参考人像</text>
  <text x="95" y="122" text-anchor="middle" class="sm">一张照片或一段视频</text>
  <rect x="20" y="170" width="150" height="54" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="95" y="193" text-anchor="middle">驱动信号</text>
  <text x="95" y="212" text-anchor="middle" class="sm">音频、文本、动作</text>
  <rect x="215" y="110" width="180" height="84" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="305" y="135" text-anchor="middle" class="b">中间表示（可选）</text>
  <text x="305" y="156" text-anchor="middle" class="sm">人脸关键点、二维骨架</text>
  <text x="305" y="174" text-anchor="middle" class="sm">3DMM / FLAME 系数</text>
  <rect x="445" y="50" width="180" height="72" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="535" y="74" text-anchor="middle" class="b">二维路线</text>
  <text x="535" y="94" text-anchor="middle" class="sm">GAN、warping、视频扩散</text>
  <text x="535" y="110" text-anchor="middle" class="sm">直接生成像素</text>
  <rect x="445" y="184" width="180" height="72" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="535" y="208" text-anchor="middle" class="b">三维路线</text>
  <text x="535" y="228" text-anchor="middle" class="sm">参数化网格、NeRF、3DGS</text>
  <text x="535" y="244" text-anchor="middle" class="sm">建模三维后渲染</text>
  <rect x="665" y="118" width="100" height="68" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="715" y="148" text-anchor="middle">说话人视频</text>
  <text x="715" y="168" text-anchor="middle" class="sm">逐帧输出</text>
  <path d="M170 107 C192 107 192 140 213 140" fill="none" stroke="#667085" marker-end="url(#th-a)"/>
  <path d="M170 197 C192 197 192 165 213 165" fill="none" stroke="#667085" marker-end="url(#th-a)"/>
  <path d="M395 140 C420 140 420 86 443 86" fill="none" stroke="#667085" marker-end="url(#th-a)"/>
  <path d="M395 165 C420 165 420 220 443 220" fill="none" stroke="#667085" marker-end="url(#th-a)"/>
  <path d="M625 86 C645 86 645 140 663 140" fill="none" stroke="#667085" marker-end="url(#th-a)"/>
  <path d="M625 220 C645 220 645 165 663 165" fill="none" stroke="#667085" marker-end="url(#th-a)"/>
  <path d="M95 80 C95 30 300 30 443 70" fill="none" stroke="#b5651d" stroke-dasharray="5 4" marker-end="url(#th-a)"/>
  <text x="230" y="24" text-anchor="middle" class="sm">端到端：不经过显式的中间表示</text>
  <text x="390" y="288" text-anchor="middle">要同时满足：身份保持 · 口型同步 · 头部动作与表情 · 真实感 · 实时</text>
</svg>
<figcaption>说话人视频的两条路线。中间表示（关键点、骨架、参数化模型系数）是可选的：两阶段方法先把语音变成中间表示，再生成画面；端到端的扩散方法直接从参考图和音频生成像素。</figcaption>
</figure>

- **二维路线**：把问题当成图像或视频生成。早期用 GAN 做嘴部修复或基于关键点的图像变形（warping），现在主流是视频扩散模型直接生成整段视频。优点是真实感上限高，只要数据够多，什么细节都能学；缺点是控制不精确，长时间生成容易身份漂移，计算量大。
- **三维路线**：先用一个三维模型描述这个人的头（参数化网格，或者 NeRF（neural radiance field，神经辐射场）、3DGS（3D Gaussian Splatting，三维高斯泼溅）这类神经三维表示），语音只驱动三维模型的少量参数，再渲染成图像。优点是几何一致、可控、渲染快；缺点是真实感受限于三维模型本身，头发、口腔内部、眼镜这类结构很难建好，而且通常要为每个人单独训练。

两条路线之间有一座桥：**中间表示**。二维关键点、二维骨架、三维参数化模型的系数，都是“几何的低维摘要”。很多方法先从语音预测这些摘要（这一步数据少、模型小、可解释），再交给生成网络把摘要变成像素。即使在今天的端到端扩散系统里，这些表示也仍然出现在数据管线（检测、对齐、裁剪、过滤）、条件信号（姿态驱动的半身视频）和评测（关键点距离、表情方差）里。

这里先用一个例子说明“参数化模型”为什么有用。一个三维人脸网格有几万个顶点，每个顶点三个坐标；但人脸之间的差异远没有那么多自由度：脸宽一点、鼻子高一点、下巴长一点，这些变化都是成片顶点一起动。**三维可形变模型**把几百个三维人脸扫描对齐后做主成分分析，得到几十到一两百个“形状方向”，任何一张脸都近似是平均脸加这些方向的线性组合。于是“从一张照片恢复三维人脸”就从估计几万个坐标变成了估计几十个系数，并且系数天然带一个“这张脸有多常见”的概率解释，可以用来防止拟合出畸形的脸。第 4 节会把这个想法完整推导一遍。

### 1.3 读完应该知道什么

读完本文，应该能：说出一个人脸检测器和关键点检测器各输出什么，用最小二乘推导出两组点之间的相似变换并手算一个例子；说清 3DMM 的基为什么来自 PCA、系数为什么服从按特征值缩放的高斯分布、从二维关键点拟合系数时正则项从哪里来以及权重该取多大；写出 FLAME 的完整公式，解释张嘴为什么用关节旋转而不用 blendshape；区分 ARKit 的语义 blendshape 和 PCA 表情基；写出 SMPLify 的目标函数并算一个关节的重投影梯度；说出从 Wav2Lip 到端到端扩散的几代方法各自用了什么表示、解决了什么问题，以及常用评测指标各量什么。

后面的顺序是：第 3 节讲二维人脸预处理，第 4–6 节讲人脸的参数化模型，第 7 节讲人体，第 8 节梳理技术脉络，第 9 节是评测，第 10 节把本类后续文章对应到这些问题上。

## 2. 符号约定

3DMM 部分沿用 Deep3DFaceRecon [[4]](#ref-4) 的写法，用 $$\alpha$$ 表示身份系数、$$\beta$$ 表示表情系数；FLAME 和 SMPL 部分沿用它们原论文的写法，$$\beta$$ 表示**形状**、$$\psi$$ 表示表情、$$\theta$$ 表示姿态。两处的 $$\beta$$ 含义不同，按所在章节理解。

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$x_i, y_i$$ | 对齐时的源点、目标点（二维） | `src`, `dst` | `(N, 2)` |
| $$s, R, t$$ | 相似变换的尺度、旋转、平移；投影时是弱透视相机的参数 | `s`, `R`, `t` | 标量、`(2,2)` 或 `(3,3)`、`(2,)` |
| $$n$$ | 网格顶点数 | `len(pts)` | |
| $$S, \bar S$$ | 形状向量（顶点坐标展平）和平均形状 | `S`, `mean` | `(3n,)` |
| $$U_{\text{id}}, U_{\text{exp}}$$ | 身份基、表情基（列正交） | `U` | `(3n, k)` |
| $$\alpha, \beta$$（3DMM） | 身份系数、表情系数 | `c` | `(k,)` |
| $$\sigma_i^2,\ \Lambda$$ | 第 $$i$$ 个主成分的方差（特征值）和对角阵 $$\mathrm{diag}(\sigma_i^2)$$ | `lam` | `(k,)` |
| $$\Pi$$ | 正交投影 $$\begin{pmatrix}1&0&0\\0&1&0\end{pmatrix}$$ | `R[:2]` | `(2, 3)` |
| $$L,\ q$$ | 关键点个数、观测到的关键点（展平） | `len(lm)`, `q` | `(L, 2)` |
| $$A,\ b_0,\ r$$ | 关键点对系数的线性映射、平均脸的投影、残差 $$q-b_0$$ | `A`, `b0`, `r` | `(2L, k)`, `(2L,)`, `(2L,)` |
| $$\sigma_n,\ \lambda$$ | 关键点噪声标准差（像素）、正则权重 | `noise_px`, `reg` | 标量 |
| $$\bar T$$ | FLAME / SMPL 的模板网格 | | `(3N,)` |
| $$\beta,\ \psi,\ \theta$$（FLAME / SMPL） | 形状、表情、姿态（轴角） | | FLAME：`(300,)`, `(100,)`, `(15,)`；SMPL：`(10,)`, `(72,)` |
| $$J(\beta),\ \mathcal W$$ | 关节位置、LBS 权重 | | `(K+1, 3)`, `(N, K+1)` |
| $$\varphi$$ | 下颌张开的角度 | `phi_deg` | 标量 |
| $$w_i,\ \rho_\sigma$$ | 二维关节的置信度权重、鲁棒核 | | 标量 |

## 3. 人脸预处理：检测、关键点与对齐

几乎所有数字人管线的第一步都一样：在每一帧里找到人脸，标出关键点，按关键点把脸转正、缩放到固定大小，再裁成固定画幅。这一节逐个说明这些步骤的输入输出，并推导对齐用的相似变换。

<figure class="th-fig">
<svg viewBox="0 0 780 170" role="img" aria-label="人脸预处理流程：原始帧、人脸检测、关键点、相似变换对齐、裁剪与平滑、下游任务">
  <defs><marker id="th-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="9" y="30" width="112" height="72" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="65" y="62" text-anchor="middle">原始视频帧</text>
  <text x="65" y="82" text-anchor="middle" class="sm">任意分辨率</text>
  <rect x="139" y="30" width="112" height="72" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="195" y="54" text-anchor="middle">人脸检测</text>
  <text x="195" y="74" text-anchor="middle" class="sm">框 + 置信度</text>
  <text x="195" y="90" text-anchor="middle" class="sm">+ 5 个关键点</text>
  <rect x="269" y="30" width="112" height="72" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="325" y="54" text-anchor="middle">人脸关键点</text>
  <text x="325" y="74" text-anchor="middle" class="sm">68 点 / 478 点</text>
  <text x="325" y="90" text-anchor="middle" class="sm">逐帧二维坐标</text>
  <rect x="399" y="30" width="112" height="72" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="455" y="54" text-anchor="middle">相似变换对齐</text>
  <text x="455" y="74" text-anchor="middle" class="sm">s、R、t</text>
  <text x="455" y="90" text-anchor="middle" class="sm">共 4 个自由度</text>
  <rect x="529" y="30" width="112" height="72" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="585" y="54" text-anchor="middle">裁剪与平滑</text>
  <text x="585" y="74" text-anchor="middle" class="sm">固定画幅</text>
  <text x="585" y="90" text-anchor="middle" class="sm">时间上去抖</text>
  <rect x="659" y="30" width="112" height="72" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="715" y="54" text-anchor="middle">下游任务</text>
  <text x="715" y="74" text-anchor="middle" class="sm">身份嵌入、生成</text>
  <text x="715" y="90" text-anchor="middle" class="sm">3DMM 拟合</text>
  <path d="M121 66 H137" stroke="#667085" marker-end="url(#th-b)"/>
  <path d="M251 66 H267" stroke="#667085" marker-end="url(#th-b)"/>
  <path d="M381 66 H397" stroke="#667085" marker-end="url(#th-b)"/>
  <path d="M511 66 H527" stroke="#667085" marker-end="url(#th-b)"/>
  <path d="M641 66 H657" stroke="#667085" marker-end="url(#th-b)"/>
  <text x="260" y="132" text-anchor="middle" class="sm">RetinaFace、MediaPipe 等检测器</text>
  <text x="455" y="132" text-anchor="middle" class="sm">式 (2) 的闭式解</text>
  <text x="585" y="132" text-anchor="middle" class="sm">EMA 等滤波</text>
  <text x="715" y="132" text-anchor="middle" class="sm">第 4–7 节</text>
  <text x="390" y="158" text-anchor="middle" class="sm">检测和关键点是每帧独立的，对齐和裁剪的参数要在时间上平滑</text>
</svg>
<figcaption>人脸预处理的流程。前两步给出逐帧的几何量，第三步把它们变成一个相似变换，第四步保证裁出来的画面在时间上不抖。</figcaption>
</figure>

### 3.1 人脸检测：一个框和 5 个点

人脸检测器对一张图输出若干个候选，每个候选包含：一个**边界框** $$(x_1, y_1, x_2, y_2)$$、一个**置信度**，以及（多数现代检测器会顺带给出的）**5 个关键点**：左眼中心、右眼中心、鼻尖、左嘴角、右嘴角。RetinaFace [[10]](#ref-10) 是这一类的代表，InsightFace 工具包里的检测器也是这种输出；MediaPipe 的 BlazeFace 检测器输出框和 6 个点（双眼、鼻尖、嘴中心和两侧耳屏）。

5 个点已经足够做一件最重要的事：把人脸对齐到一个标准模板上。人脸识别网络（例如 ArcFace [[33]](#ref-33)）的输入就是用这 5 个点对齐到 $$112\times112$$ 模板后的图像；第 9.2 节的身份相似度 CSIM（cosine similarity，余弦相似度）也依赖这一步。检测框本身则用来决定裁剪范围，但它的位置在相邻帧之间有几个像素的随机抖动，直接拿来裁剪会让画面跟着抖（第 3.4 节）。

### 3.2 人脸关键点：68 点和 478 点

关键点检测器在检测框里进一步定位更密的点。常见的两种方案：

1. **68 点方案**（iBUG / 300-W [[12]](#ref-12)）：0–16 是脸颊和下巴的轮廓（17 个），17–26 是两侧眉毛（各 5 个），27–35 是鼻梁和鼻底（9 个），36–47 是两只眼睛（各 6 个），48–67 是嘴（外唇 12 个、内唇 8 个）。这是学术界最常用的二维关键点格式，dlib、face-alignment 等工具都输出它。
2. **MediaPipe Face Mesh**（[[11]](#ref-11)）：输出 468 个带深度的点，构成一个固定拓扑的稠密人脸网格；打开虹膜细化后再加 10 个虹膜点，共 478 个。它在手机上也能实时运行，点更密，适合做嘴部区域的精细掩码和粗略的三维朝向估计。

关键点在数字人里的用途有四类：**对齐和裁剪**（本节）；**拟合三维模型**（第 4.5 节把它们当观测量）；**作为中间表示驱动生成**（MakeItTalk 先从语音预测 68 点，第 8.2 节）；**评测**（嘴部关键点距离 LMD（landmark distance），第 9.3 节）。需要注意，68 点里的轮廓点（0–16）是**轮廓线上的点**，不是固定的解剖点：头转动时，图像里的脸颊轮廓对应到三维脸上的位置会滑动。用它们拟合三维模型时要特别处理（第 4.6 节）。

### 3.3 二维相似变换对齐

对齐要回答的问题是：给定检测到的 $$N$$ 个点 $$x_1,\dots,x_N$$（例如 5 个点）和模板上对应的 $$N$$ 个点 $$y_1,\dots,y_N$$，求一个**相似变换**（尺度 $$s>0$$、旋转 $$R$$、平移 $$t$$）把前者尽量贴到后者上。相似变换只有 4 个自由度（1 个尺度、1 个角度、2 个平移），会保持形状，只改变大小、朝向和位置；比它更自由的仿射变换会引入剪切，把脸拉歪，所以人脸对齐一般用相似变换。$$N \ge 2$$ 时就有 $$2N \ge 4$$ 个方程，5 个点时方程多于未知数，用最小二乘：

<span id="eq-1"></span>

$$
\min_{s,\,R,\,t}\ E(s,R,t) = \sum_{i=1}^{N}\big\lVert y_i - (s R x_i + t)\big\rVert^2,\qquad R^\top R = I,\ \det R = 1
\tag{1}
$$

**第 1 步：先解平移。** $$E$$ 对 $$t$$ 是二次的，令偏导为零：

$$
\begin{aligned}
\frac{\partial E}{\partial t} &= -2\sum_{i=1}^N \big(y_i - sRx_i - t\big) = 0\\
\Rightarrow\quad t^* &= \frac1N\sum_i y_i - sR\,\frac1N\sum_i x_i = \bar y - sR\,\bar x .
\end{aligned}
$$

也就是说，最优平移让两组点的重心对上。代回 $$E$$，记中心化后的点 $$\tilde x_i = x_i - \bar x$$、$$\tilde y_i = y_i - \bar y$$，问题只剩尺度和旋转：

$$
E(s,R) = \sum_i \big\lVert \tilde y_i - sR\tilde x_i\big\rVert^2 .
$$

**第 2 步：把二维点看成复数。** 二维旋转加缩放恰好是复数乘法：把点 $$(a, b)$$ 写成复数 $$a + \mathrm{i}\,b$$，绕原点转 $$\theta$$ 再放大 $$s$$ 倍就是乘以 $$c = s\,e^{\mathrm{i}\theta}$$。记 $$z_i = \tilde x_i$$、$$w_i = \tilde y_i$$（都当作复数），问题变成一个复数系数的一元线性最小二乘：

$$
E(c) = \sum_i \lvert w_i - c\,z_i\rvert^2 .
$$

**第 3 步：求最优的 $$c$$。** 展开 $$\lvert w - cz\rvert^2 = (w - cz)\overline{(w - cz)}$$，对 $$\bar c$$ 求导（把 $$c$$ 和 $$\bar c$$ 当成独立变量，这是复数最小二乘的标准做法）并令其为零：

$$
\begin{aligned}
E(c) &= \sum_i \big(\lvert w_i\rvert^2 - c\,z_i\bar w_i - \bar c\,\bar z_i w_i + c\bar c\,\lvert z_i\rvert^2\big)\\
\frac{\partial E}{\partial \bar c} &= \sum_i\big(-\bar z_i w_i + c\,\lvert z_i\rvert^2\big) = 0
\quad\Rightarrow\quad c^* = \frac{\sum_i \bar z_i\, w_i}{\sum_i \lvert z_i\rvert^2}.
\end{aligned}
$$

**第 4 步：拆回实数。** 设 $$z = x_1 + \mathrm{i}x_2$$、$$w = y_1 + \mathrm{i}y_2$$，则 $$\bar z\,w = (x_1y_1 + x_2y_2) + \mathrm{i}\,(x_1y_2 - x_2y_1)$$：实部是点积，虚部是二维叉积。记

$$
a = \sum_i \tilde x_i\cdot\tilde y_i,\qquad b = \sum_i \tilde x_i\times\tilde y_i,\qquad \sigma_x^2 = \sum_i\lVert\tilde x_i\rVert^2,
$$

就得到二维相似变换的闭式解：

<span id="eq-2"></span>

$$
\theta^* = \operatorname{atan2}(b,\ a),\qquad s^* = \frac{\sqrt{a^2+b^2}}{\sigma_x^2},\qquad t^* = \bar y - s^* R(\theta^*)\,\bar x
\tag{2}
$$

直觉上，$$a$$ 和 $$b$$ 是把每一对点“源指向目标”的角度按长度加权平均；尺度是目标点集相对于源点集的“投影后的大小比”。注意尺度不是简单的 $$\lVert\tilde y\rVert/\lVert\tilde x\rVert$$：如果目标点有噪声，噪声会让 $$\lVert\tilde y\rVert$$ 偏大，而 $$\sqrt{a^2+b^2}$$ 只计入和源点“方向一致”的部分。

<details class="callout" markdown="1">
<summary markdown="span">推导：一般维度下的 Umeyama 解，以及它为什么要防镜像</summary>

三维（或更高维）没有复数可用，Umeyama [[9]](#ref-9) 给出了 SVD（singular value decomposition，奇异值分解，见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)）形式的解。仍然先中心化，记 $$\sigma_x^2 = \frac1N\sum_i\lVert\tilde x_i\rVert^2$$，互协方差 $$\Sigma_{yx} = \frac1N\sum_i \tilde y_i\tilde x_i^\top$$，做 SVD $$\Sigma_{yx} = UDV^\top$$。展开目标函数：

$$
\begin{aligned}
\frac1N E(s,R) &= \frac1N\sum_i\big(\lVert\tilde y_i\rVert^2 - 2s\,\tilde y_i^\top R\tilde x_i + s^2\lVert\tilde x_i\rVert^2\big)\\
&= \sigma_y^2 - 2s\,\mathrm{tr}\big(R^\top\Sigma_{yx}\big) + s^2\sigma_x^2 .
\end{aligned}
$$

第二行用了 $$\tilde y^\top R\tilde x = \mathrm{tr}(R^\top\tilde y\tilde x^\top)$$（迹的循环性质，见[数学基础第 12.2 节](/deep-learning/math-foundation/#122-迹)）。对固定的 $$s$$，最小化等价于最大化 $$\mathrm{tr}(R^\top UDV^\top) = \mathrm{tr}(D\,V^\top R^\top U)$$。$$M = V^\top R^\top U$$ 是正交矩阵，对角元都不超过 1，所以迹在 $$M = I$$ 时最大，即 $$R = UV^\top$$。但如果 $$\det(UV^\top) = -1$$，这个 $$R$$ 是一个**反射**（镜像），不是旋转；在 $$\det R = 1$$ 的约束下，最优解是把最小奇异值对应的那一维翻过来：

$$
R^* = U S V^\top,\qquad S = \mathrm{diag}\big(1,\dots,1,\ \det(UV^\top)\big),\qquad s^* = \frac{\mathrm{tr}(DS)}{\sigma_x^2}.
$$

二维时这和式 (2) 完全一致（代码里有断言验证）。防镜像在人脸上并不只是理论问题：左右眼标反了、或者点集几乎共线时，不加这一步会得到一张镜像翻转的脸。

</details>

#### 手算一遍

取 3 个源点 $$x_1 = (-1, 0)$$、$$x_2 = (1, 0)$$、$$x_3 = (0, 2)$$，目标点由 $$s = 2$$、$$\theta = 90°$$、$$t = (3, 1)$$ 生成：$$R(90°)$$ 把 $$(u, v)$$ 变成 $$(-v, u)$$，所以 $$y_1 = 2\cdot(0,-1) + (3,1) = (3,-1)$$，$$y_2 = (3, 3)$$，$$y_3 = 2\cdot(-2, 0) + (3, 1) = (-1, 1)$$。现在假装不知道变换，用式 (2) 把它解回来。

1. **重心**：$$\bar x = (0, \tfrac23)$$，$$\bar y = (\tfrac53, 1)$$。
2. **中心化**：$$\tilde x = (-1, -\tfrac23),\ (1, -\tfrac23),\ (0, \tfrac43)$$；$$\tilde y = (\tfrac43, -2),\ (\tfrac43, 2),\ (-\tfrac83, 0)$$。
3. **点积和叉积**：

   $$
   \begin{aligned}
   a &= \big(-\tfrac43 + \tfrac43\big) + \big(\tfrac43 - \tfrac43\big) + 0 = 0,\\
   b &= \big[(-1)(-2) - (-\tfrac23)(\tfrac43)\big] + \big[(1)(2) - (-\tfrac23)(\tfrac43)\big] + \big[0 - (\tfrac43)(-\tfrac83)\big]\\
   &= \tfrac{26}{9} + \tfrac{26}{9} + \tfrac{32}{9} = \tfrac{28}{3},\\
   \sigma_x^2 &= \big(1 + \tfrac49\big) + \big(1 + \tfrac49\big) + \tfrac{16}{9} = \tfrac{14}{3}.
   \end{aligned}
   $$

4. **代入式 (2)**：$$\theta^* = \operatorname{atan2}(\tfrac{28}{3}, 0) = 90°$$；$$s^* = \tfrac{28/3}{14/3} = 2$$；$$t^* = (\tfrac53, 1) - 2\,R(90°)(0, \tfrac23) = (\tfrac53, 1) - 2\cdot(-\tfrac23, 0) = (3, 1)$$。

三个参数都精确恢复。$$a = 0$$ 说明中心化后的点对之间“没有同向的分量”，全部是垂直的，这正是 90° 旋转。

### 3.4 视频里的裁剪与时间平滑

对单张图，对齐到这里就结束了；对视频，还要处理**时间上的抖动**。关键点检测器对每帧独立运行，即使人完全不动，输出也有约一个像素量级的随机误差。由式 (2) 得到的 $$s, \theta, t$$ 会跟着抖；按它裁剪、缩放后，整个画面一起晃，而且裁剪框放大倍数越大（例如从人脸框扩到头肩画幅），晃动在输出画面里越明显。训练数据里的这种晃动会被生成模型学成“头在抖”。

常用的处理是：先对整段视频算出逐帧的裁剪参数（中心、边长，必要时加角度），对这些参数做时间滤波（例如指数滑动平均（exponential moving average，EMA），见[神经网络基础第 3.2.3 节](/deep-learning/nn-basics/#323-ema参数的滑动平均)），再用平滑后的参数裁剪。滤波作用在**变换参数**上，而不是逐点作用在关键点上，这样裁剪框的形状不会被破坏；角度要先展开（避免在 $$\pm180°$$ 处跳变）再平滑。平滑会带来滞后：大幅转头时，平滑后的框跟不上真实位置。完整的检测、EMA 裁剪代码和参数选择见[定制管线篇第 4.2 节](/deep-learning/avatar-data-and-finetune-pipeline/#42-step-12人脸--头肩稳定裁剪与防抖)，本文不再重复。

还有一个容易忽略的细节：只重画嘴部或人脸区域的方法（例如第 8.1 节的 Wav2Lip），生成结果要用**逆变换**贴回原始帧，并在边缘做羽化融合。所以对齐时要同时保存每帧的 $$(s, R, t)$$，而不能只保存裁好的图。

### 3.5 最小版本：Umeyama 对齐

下面是式 (2) 和 SVD 形式的两种实现。`umeyama_2d` 对任意维度都成立（这里只用二维），`similarity_complex` 直接按复数闭式解写：

```python
import numpy as np

def umeyama_2d(src, dst):
    """最小二乘相似变换：dst ≈ s R src + t。src, dst: (N, 2)，返回 s, R(2x2), t(2,)。"""
    mu_x, mu_y = src.mean(0), dst.mean(0)
    xc, yc = src - mu_x, dst - mu_y                  # 第 1 步：中心化，平移和 (s, R) 解耦
    var_x = (xc ** 2).sum() / len(src)               # 源点的平均平方半径
    cov = yc.T @ xc / len(src)                       # 2x2 互协方差 Σ_yx
    U, D, Vt = np.linalg.svd(cov)
    S = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])  # det=-1 时翻转最后一维，排除镜像
    R = U @ S @ Vt                                   # 第 2 步：旋转
    s = np.trace(np.diag(D) @ S) / var_x             # 第 3 步：尺度
    t = mu_y - s * R @ mu_x                          # 第 4 步：平移
    return s, R, t


def similarity_complex(src, dst):
    """同一个问题的二维闭式解：把点看成复数，dst ≈ c·src + t，c = s·e^{iθ}。"""
    z = (src - src.mean(0)) @ np.array([1, 1j])     # 中心化后的复数坐标
    w = (dst - dst.mean(0)) @ np.array([1, 1j])
    c = (np.conj(z) * w).sum() / (np.abs(z) ** 2).sum()   # 复数最小二乘
    a, b = c.real, c.imag                            # a = Σ x·y / Σ|x|²，b = Σ x×y / Σ|x|²
    s, theta = np.hypot(a, b), np.arctan2(b, a)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t = dst.mean(0) - s * R @ src.mean(0)
    return s, R, t


# InsightFace / ArcFace 常用的 112x112 五点模板：左眼、右眼、鼻尖、左嘴角、右嘴角（像素）
ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]])
```

实际使用时，把检测到的 5 个点作为 `src`、模板作为 `dst`，得到的 $$(s, R, t)$$ 拼成 $$2\times3$$ 矩阵 `[[s*R, t]]` 交给 `cv2.warpAffine`，就得到对齐后的 $$112\times112$$ 人脸。

### 3.6 代码检查

```python
def check_alignment():
    # (1) 手算例子：s=2，θ=90°，t=(3,1)
    src = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    dst = np.array([[3.0, -1.0], [3.0, 3.0], [-1.0, 1.0]])
    s, R, t = umeyama_2d(src, dst)
    assert np.isclose(s, 2.0) and np.allclose(R, rot2(90)) and np.allclose(t, [3, 1])
    # (2) 随机已知变换 + 噪声：SVD 解与复数闭式解一致，且接近真值
    s0, R0, t0 = 0.37, rot2(-23.0), np.array([12.0, -4.0])
    pts = rng.uniform(100, 300, (5, 2))                      # 原图里的 5 个点（像素）
    obs = (s0 * (R0 @ pts.T)).T + t0 + rng.normal(0, 0.3, (5, 2))
    s1, R1, t1 = umeyama_2d(pts, obs)
    s2, R2, t2 = similarity_complex(pts, obs)
    assert np.isclose(s1, s2) and np.allclose(R1, R2) and np.allclose(t1, t2)
    assert abs(s1 - s0) < 0.01 and np.allclose(R1, R0, atol=0.02)
    # (3) 镜像的点集：结果仍是 det=+1 的旋转
    s3, R3, _ = umeyama_2d(pts, pts * np.array([-1.0, 1.0]))
    assert np.isclose(np.linalg.det(R3), 1.0)
    # (4) 把一张“大图”里的五点对齐到 ArcFace 模板，残差只来自检测噪声
    face5 = (rot2(15) @ (ARCFACE_112 * 2.5).T).T + np.array([400.0, 220.0])
    face5 += rng.normal(0, 1.0, face5.shape)
    s4, R4, t4 = umeyama_2d(face5, ARCFACE_112)
    res = np.linalg.norm((s4 * (R4 @ face5.T)).T + t4 - ARCFACE_112, axis=1)
    assert abs(s4 - 0.4) < 0.01 and res.max() < 1.5
```

四组断言分别验证：手算例子的三个参数精确恢复；带噪声时 SVD 解和复数闭式解逐元素一致、并且接近真值；对一个镜像的点集，结果仍然是行列式为 $$+1$$ 的旋转；一张放大 2.5 倍、转了 15° 的“大图”上的五点对齐到 ArcFace 模板后，尺度恢复为 $$1/2.5 = 0.4$$，残差（实测最大约 0.45 px）只来自加进去的 1 px 检测噪声。

## 4. 参数化人脸模型（一）：3DMM

**3DMM** [[1]](#ref-1) 是本文最核心的概念。它把“一张三维人脸”写成一个低维线性模型，后来的 FLAME 和人体的 SMPL 都沿用了它的思路：**模板 + 线性形状空间 + 概率先验**。

### 4.1 网格作为向量，以及稠密对应

一个三维人脸网格有 $$n$$ 个顶点，把所有顶点坐标按顺序排成一个长向量：

$$
S = (x_1, y_1, z_1,\ x_2, y_2, z_2,\ \dots,\ x_n, y_n, z_n)^\top \in \mathbb R^{3n}.
$$

只有当所有人脸用**同一个拓扑**、并且第 $$j$$ 个顶点在每张脸上都落在**同一个解剖位置**（例如第 $$j$$ 个顶点总是左嘴角）时，这种向量才能做加减和平均。这个前提叫**稠密对应**（dense correspondence）。原始的三维扫描点数和顺序各不相同，要先用非刚性配准把一个模板网格变形贴到每个扫描上，得到同拓扑的网格。没有对应关系时，“两张脸的平均”没有意义：一张脸的第 100 个顶点在鼻尖，另一张的第 100 个顶点在耳朵，平均出来的是一团乱点。

BFM（Basel Face Model）[[2]](#ref-2) 的网格有 53490 个顶点，即 $$3n \approx 1.6\times10^5$$ 维。人脸之间真正独立的变化远少于这个数，下一节就是找出这些变化方向。

### 4.2 形状、表情与纹理的线性模型

3DMM 把一张脸的形状写成平均形状加两组基的线性组合：

<span id="eq-3"></span>

$$
S(\alpha, \beta) = \bar S + U_{\text{id}}\,\alpha + U_{\text{exp}}\,\beta,\qquad U_{\text{id}} \in \mathbb R^{3n\times k_{\text{id}}},\ U_{\text{exp}} \in \mathbb R^{3n\times k_{\text{exp}}}
\tag{3}
$$

$$U_{\text{id}}$$ 的每一列是一个**身份**方向（脸宽、鼻高、下巴长等成片变化），$$\alpha$$ 是身份系数；$$U_{\text{exp}}$$ 的每一列是一个**表情**方向（张嘴、微笑等），$$\beta$$ 是表情系数。原始的 3DMM 只有身份部分，用中性表情的扫描建模；表情基通常来自另一个数据集，例如 FaceWarehouse [[3]](#ref-3)：对同一个人的各种表情网格减去他的中性网格，得到“表情位移”，再对这些位移做 PCA。把两部分写成相加，隐含一个假设：**表情位移与身份无关**，同一个“张嘴”位移可以加到任何人的脸上。第 5.4 节会回到这个假设。

颜色（每个顶点的 RGB 反照率）用同样的方式建模：

<span id="eq-4"></span>

$$
T(\delta) = \bar T_{\text{tex}} + U_{\text{tex}}\,\delta,\qquad T \in \mathbb R^{3n}
\tag{4}
$$

举一个具体配置：Deep3DFaceRecon [[4]](#ref-4) 用裁剪后的 BFM 身份基和纹理基各 80 维、来自 FaceWarehouse 的表情基 64 维，再加 3 个旋转角、3 个平移量和 27 个球谐光照系数（每个颜色通道 9 个），一张图共回归 $$80 + 64 + 80 + 3 + 27 + 3 = 257$$ 个数。后面 SadTalker 一类方法说的“3DMM 系数”，指的就是这套参数里的表情和姿态部分。

### 4.3 为什么是 PCA：基底与系数的分布

现在说明 $$U_{\text{id}}$$ 是怎样得到的。设有 $$m$$ 个已经稠密对应的中性人脸 $$S_1,\dots,S_m$$，均值 $$\bar S = \frac1m\sum_j S_j$$，中心化后排成矩阵 $$X \in \mathbb R^{m\times 3n}$$（第 $$j$$ 行是 $$(S_j - \bar S)^\top$$），样本协方差是 $$C = \frac1m X^\top X$$。

**基底：协方差的特征向量。** 我们想要一组 $$k$$ 个正交方向，使得把人脸投影到这些方向上后保留的方差最大（等价地，重建误差最小）。这正是 PCA 的定义，解是 $$C$$ 最大的 $$k$$ 个特征值对应的特征向量，推导见[数学基础第 12.5 节](/deep-learning/math-foundation/#125-主成分分析pca)。记 $$C = U_{\text{full}}\Lambda_{\text{full}}U_{\text{full}}^\top$$，取前 $$k$$ 列 $$U = U_{\text{id}}$$，特征值 $$\sigma_1^2 \ge \sigma_2^2 \ge \dots$$ 就是人脸沿每个方向的方差。

两个实际细节。第一，$$3n$$ 远大于 $$m$$ 时不要真的去分解 $$3n\times 3n$$ 的协方差，而是对 $$X$$ 做薄 SVD（$$X = W D V^\top$$，$$C$$ 的特征向量是 $$V$$ 的列，特征值是 $$D^2/m$$，见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)），代价只和 $$m$$ 有关。第二，$$m$$ 个中心化样本的秩最多是 $$m-1$$，所以最多只有 $$m-1$$ 个非零特征值：BFM 用了 200 个人的扫描，正好得到 199 个主成分。

**系数：均值为零、互不相关、方差等于特征值。** 任意一张训练脸的系数是它在基上的投影 $$\alpha = U^\top(S - \bar S)$$。把 $$S$$ 当作从人脸分布中随机抽出的样本，逐步计算 $$\alpha$$ 的均值和协方差：

$$
\begin{aligned}
\mathbb E[\alpha] &= U^\top\big(\mathbb E[S] - \bar S\big) = 0,\\
\mathrm{Cov}(\alpha) &= \mathbb E\big[\alpha\alpha^\top\big] = U^\top\,\mathbb E\big[(S-\bar S)(S-\bar S)^\top\big]\,U = U^\top C\,U\\
&= U^\top U_{\text{full}}\Lambda_{\text{full}}U_{\text{full}}^\top U = \mathrm{diag}(\sigma_1^2, \dots, \sigma_k^2) = \Lambda .
\end{aligned}
$$

最后一步用了 $$U$$ 是 $$U_{\text{full}}$$ 的前 $$k$$ 列，所以 $$U^\top U_{\text{full}} = [\,I_k\ \ 0\,]$$。结论是：PCA 系数**两两不相关**，第 $$i$$ 个系数的方差就是第 $$i$$ 个特征值。

**先验：按特征值缩放的高斯。** PCA 本身只给出均值和协方差。3DMM 再假设人脸分布是高斯的，于是不相关等价于独立，每个系数 $$\alpha_i \sim \mathcal N(0, \sigma_i^2)$$，联合密度是：

<span id="eq-5"></span>

$$
p(\alpha) = \prod_{i=1}^{k}\frac{1}{\sqrt{2\pi}\,\sigma_i}\exp\Big(-\frac{\alpha_i^2}{2\sigma_i^2}\Big)\ \propto\ \exp\Big(-\frac12\,\alpha^\top\Lambda^{-1}\alpha\Big)
\tag{5}
$$

这就是“系数要按特征值缩放”的来源。$$-\log p(\alpha) = \frac12\sum_i \alpha_i^2/\sigma_i^2 + \text{常数}$$ 是一个马氏距离：沿着方差大的方向（例如脸的整体大小）走一步代价小，沿着方差小的方向（训练集里很少出现的变化）走同样一步代价大。等概率面是一个椭球，椭球外面的脸越来越“不像人脸”。实现上常见两种等价写法：一种是像式 (5) 这样保留原始系数和 $$\Lambda$$；另一种是把基的每一列乘上 $$\sigma_i$$，系数变成标准化的 $$\hat\alpha_i = \alpha_i/\sigma_i \sim \mathcal N(0, 1)$$，先验变成 $$\frac12\lVert\hat\alpha\rVert^2$$。读别人的代码时要先确认基是否已经乘过 $$\sigma_i$$。同样的道理，随机生成一张新脸时，采样 $$z_i \sim \mathcal N(0, 1)$$ 再令 $$\alpha_i = \sigma_i z_i$$。

### 4.4 投影模型：弱透视相机

拟合时要把三维顶点投到图像上和关键点比较。完整的透视投影（见[三维基础篇第 6.3 节](/deep-learning/3d-basics/#63-完整的投影)）对每个点都要除以各自的深度。人脸的深度起伏大约是 10 cm，而相机通常在半米到一米之外，各点深度差不多，所以常用**弱透视**近似：所有点共用一个平均深度 $$\bar z$$，透视除法变成一个统一的尺度 $$s = f/\bar z$$：

<span id="eq-6"></span>

$$
p_j = s\,\Pi R\,v_j + t,\qquad \Pi = \begin{pmatrix}1 & 0 & 0\\ 0 & 1 & 0\end{pmatrix}
\tag{6}
$$

$$v_j \in \mathbb R^3$$ 是第 $$j$$ 个顶点，$$R$$ 是头部的三维旋转，$$\Pi$$ 丢掉深度，$$t \in \mathbb R^2$$ 是图像平移。姿态一共 6 个参数（1 个尺度、3 个旋转、2 个平移）。弱透视的好处是投影对顶点是**线性**的，下一节的闭式解依赖这一点；离相机很近的自拍画面里透视畸变明显，这时要换成完整的透视模型并用迭代优化。

### 4.5 关键点拟合：从 MAP 到岭回归

**问题。** 给定一张图上检测到的 $$L$$ 个二维关键点 $$q_1,\dots,q_L$$，以及它们在网格上对应的顶点编号 $$\ell_1, \dots, \ell_L$$，求身份系数 $$\alpha$$。为了把推导写干净，先假设姿态 $$(s, R, t)$$ 和表情 $$\beta$$ 已知（第 4.6 节再去掉这个假设）。

**第 1 步：投影对系数是线性的。** 记 $$U_{\ell}\in\mathbb R^{3\times k}$$ 是基 $$U$$ 中对应顶点 $$\ell$$ 的三行，$$\bar S_\ell$$ 是均值脸上这个顶点的坐标。由式 (3) 和式 (6)：

$$
p_j = s\Pi R\big(\bar S_{\ell_j} + U_{\ell_j}\alpha\big) + t = \underbrace{\big(s\Pi R\,U_{\ell_j}\big)}_{2\times k}\,\alpha + \underbrace{\big(s\Pi R\,\bar S_{\ell_j} + t\big)}_{2\times 1}.
$$

把 $$L$$ 个关键点的两个坐标依次叠起来，得到 $$p = A\alpha + b_0$$，其中 $$A \in \mathbb R^{2L\times k}$$，$$b_0 \in \mathbb R^{2L}$$ 是平均脸的投影。

**第 2 步：观测模型。** 检测到的关键点等于真实投影加噪声，假设噪声各向同性、方差 $$\sigma_n^2$$：

<span id="eq-7"></span>

$$
q = A\alpha + b_0 + \varepsilon,\qquad \varepsilon \sim \mathcal N(0,\ \sigma_n^2 I)
\tag{7}
$$

**第 3 步：MAP 估计。** MAP（maximum a posteriori，最大后验）估计取后验概率最大的 $$\alpha$$。由贝叶斯公式（见[数学基础第 3.3 节](/deep-learning/math-foundation/#33-贝叶斯公式)），$$p(\alpha\mid q) \propto p(q\mid\alpha)\,p(\alpha)$$，取负对数，记残差 $$r = q - b_0$$：

$$
\begin{aligned}
\alpha_{\text{MAP}} &= \arg\max_\alpha\ \log p(q\mid\alpha) + \log p(\alpha)\\
&= \arg\min_\alpha\ \frac{1}{2\sigma_n^2}\lVert r - A\alpha\rVert^2 + \frac12\,\alpha^\top\Lambda^{-1}\alpha\\
&= \arg\min_\alpha\ \lVert r - A\alpha\rVert^2 + \lambda\,\alpha^\top\Lambda^{-1}\alpha,\qquad \lambda = \sigma_n^2 .
\end{aligned}
$$

第二行把式 (7) 的高斯似然和式 (5) 的高斯先验代入并去掉常数，第三行两边乘以 $$2\sigma_n^2$$（不改变最优解）。第一项要求投影贴近关键点，第二项要求系数落在“常见人脸”的椭球里，两者的相对权重 $$\lambda$$ 由噪声方差决定：关键点越不准，越该相信先验。去掉先验（$$\lambda = 0$$）就退化成最大似然估计（见[数学基础第 8 节](/deep-learning/math-foundation/#8-最大似然估计)），也就是普通最小二乘。

**第 4 步：闭式解。** 目标函数是 $$\alpha$$ 的二次函数，对 $$\alpha$$ 求梯度并令其为零：

$$
\begin{aligned}
\nabla_\alpha &= -2A^\top(r - A\alpha) + 2\lambda\Lambda^{-1}\alpha = 0\\
\Rightarrow\quad &\big(A^\top A + \lambda\Lambda^{-1}\big)\,\alpha = A^\top r,
\end{aligned}
$$

<span id="eq-8"></span>

$$
\alpha^* = \big(A^\top A + \lambda\Lambda^{-1}\big)^{-1}A^\top\big(q - b_0\big)
\tag{8}
$$

这就是带对角权重的**岭回归**（ridge regression，即 L2 正则的最小二乘，见[神经网络基础第 3.3.2 节](/deep-learning/nn-basics/#332-正则化l2-与-l1)），只是每个系数的惩罚强度和它的先验方差成反比。$$\lambda\Lambda^{-1}$$ 是正定的，所以括号里的矩阵**总是可逆**，即使关键点数少于系数个数（例如 68 个点只有 136 个方程，而 BFM 有 199 个身份系数），式 (8) 也有唯一解。两个极端：$$\lambda\to0$$ 时退化为最小二乘，关键点贴得最紧，但会把检测噪声也“拟合”进形状里，并且在关键点约束不到的方向上（例如正脸照片里的鼻子高度、脸的纵深）解可以任意大；$$\lambda\to\infty$$ 时 $$\alpha^*\to0$$，结果是平均脸，完全不看图像。

<details class="callout" markdown="1">
<summary markdown="span">推导与直觉：正则在每个方向上把系数收缩多少</summary>

把系数标准化 $$\alpha = \Lambda^{1/2}z$$，记 $$\tilde A = A\Lambda^{1/2}$$，目标变成 $$\lVert r - \tilde A z\rVert^2 + \lambda\lVert z\rVert^2$$，解是 $$z^* = (\tilde A^\top\tilde A + \lambda I)^{-1}\tilde A^\top r$$。对 $$\tilde A$$ 做 SVD $$\tilde A = P\,\mathrm{diag}(d_j)\,Q^\top$$，代入：

$$
\begin{aligned}
z^* &= \big(Q\,\mathrm{diag}(d_j^2)\,Q^\top + \lambda I\big)^{-1}Q\,\mathrm{diag}(d_j)\,P^\top r\\
&= Q\,\mathrm{diag}\Big(\frac{d_j}{d_j^2+\lambda}\Big)P^\top r
= Q\,\mathrm{diag}\Big(\frac{d_j^2}{d_j^2+\lambda}\Big)\,\underbrace{\mathrm{diag}\big(d_j^{-1}\big)P^\top r}_{\text{最小二乘解在 } Q \text{ 基下的坐标}} .
\end{aligned}
$$

所以岭回归在每个奇异方向上把最小二乘解乘以收缩因子 $$d_j^2/(d_j^2+\lambda)$$。$$d_j$$ 大的方向是“关键点能看清楚、且先验允许变化大”的方向，几乎不收缩；$$d_j$$ 小的方向（例如正脸照片几乎看不出的纵深变化）被强烈拉回先验均值。这说明正则项不是简单地“让系数变小”，而是只在数据说不清楚的地方让先验接管。

</details>

#### 手算一遍

用一个只有 2 个系数、2 个关键点的玩具问题，把式 (8) 算一遍。残差向量按 $$(x_1, y_1, x_2, y_2)$$ 排列：

- 方向 1：两个关键点沿 $$x$$ 向两侧张开（脸变宽），$$a_1 = (1, 0, -1, 0)^\top$$，先验方差 $$\sigma_1^2 = 4$$（常见的大变化）；
- 方向 2：两个关键点一起向上移（例如下巴变短），$$a_2 = (0, 1, 0, 1)^\top$$，先验方差 $$\sigma_2^2 = 0.25$$（少见的变化）；
- 观测残差 $$r = (0.9,\ 0.3,\ -1.1,\ 0.5)^\top$$，正则权重 $$\lambda = 0.5$$。

1. **法方程的两边**：$$A = [a_1\ a_2]$$，两列正交，$$A^\top A = \mathrm{diag}(2, 2)$$；$$A^\top r = (0.9 + 1.1,\ 0.3 + 0.5) = (2.0,\ 0.8)$$。
2. **最小二乘**（$$\lambda = 0$$）：$$\alpha_{\text{LS}} = (2.0/2,\ 0.8/2) = (1.0,\ 0.4)$$。换成标准差单位，分别是 $$1.0/2 = 0.5\sigma_1$$ 和 $$0.4/0.5 = 0.8\sigma_2$$：第二个方向用掉了不少“先验预算”。
3. **MAP**：$$\lambda\Lambda^{-1} = \mathrm{diag}(0.5/4,\ 0.5/0.25) = \mathrm{diag}(0.125,\ 2)$$，于是 $$A^\top A + \lambda\Lambda^{-1} = \mathrm{diag}(2.125,\ 4)$$，

   $$
   \alpha^* = \Big(\frac{2.0}{2.125},\ \frac{0.8}{4}\Big) = (0.941,\ 0.200).
   $$

   方向 1 只收缩了 6%（因子 $$2/2.125$$），方向 2 收缩了一半（因子 $$2/4$$）：先验方差小的方向被拉回得多。
4. **两项的代价**：最小二乘的残差平方和是 $$\lVert(-0.1, -0.1, -0.1, 0.1)\rVert^2 = 0.04$$，但先验项 $$\lambda\,\alpha^\top\Lambda^{-1}\alpha = 0.5\times(0.25 + 0.64) = 0.445$$，总目标 0.485；MAP 解的残差平方和升到 0.127，先验项降到 $$0.5\times(0.221 + 0.16) = 0.191$$，总目标 0.318，更小。MAP 用一点拟合误差换来了一张“更常见”的脸。

### 4.6 交替优化姿态与形状

真实场景里姿态也是未知的，而式 (6) 中 $$s R$$ 和 $$\alpha$$ 是相乘的，联合起来不是二次问题。常用的办法是**交替优化**：

1. **固定形状，解姿态**：当前形状下关键点的三维位置 $$X_j$$ 已知，求 $$q_j \approx s\Pi R X_j + t$$。先把两边中心化，用最小二乘解一个 $$2\times3$$ 的仿射矩阵 $$M$$，再把 $$M$$ 投影到“尺度 × 两行正交”的形式（对 $$M$$ 做 SVD，奇异值取平均作为 $$s$$，$$UV^\top$$ 作为 $$R$$ 的前两行，第三行用叉积补全）。这和第 3.3 节的 Umeyama 是同一类问题，只是从三维到二维。
2. **固定姿态，解形状**：用式 (8) 一步得到 $$\alpha$$。表情也未知时，把 $$U_{\text{id}}$$ 和 $$U_{\text{exp}}$$ 拼成一个大基、$$\Lambda$$ 拼成分块对角，同时解 $$[\alpha;\beta]$$。

每一步都在降低（或不增加）各自的子问题目标，几轮之后基本收敛。有两个从关键点本身解不开的歧义：**尺度与脸的大小**（大一点的脸配小一点的 $$s$$，投影完全一样），以及**偏航角与脸的纵深**（脸更扁再多转一点，正面的关键点也差不多）。先验能部分地消除它们，但只靠稀疏关键点，绝对尺度和纵深总是不太准。另外，68 点里的轮廓点要在每轮根据当前姿态**重新指定**它对应的网格顶点（取当前视角下脸颊轮廓上最近的顶点），否则转头时会把错误的顶点拉到轮廓上。

### 4.7 从优化到回归：光度拟合与 Deep3DFace、DECA、EMOCA

只用关键点得到的形状是粗糙的。原始的 3DMM 论文 [[1]](#ref-1) 用的是**分析-合成**（analysis by synthesis）：把形状、纹理、光照、姿态一起渲染成图像，最小化渲染图与照片的像素差，加上式 (5) 那样的先验。这类**光度拟合**能恢复更多细节，但是一张图要迭代优化很久，而且对初值敏感。

深度学习之后，主流变成训练一个网络直接从图像回归系数，再用可微渲染做弱监督：

- **Deep3DFaceRecon** [[4]](#ref-4)：ResNet 回归 BFM 的 257 维系数，损失由光度损失、关键点损失、人脸识别特征的感知损失和系数先验组成，不需要三维真值。它被大量说话人方法当作现成的“3DMM 系数提取器”。
- **DECA** [[5]](#ref-5)：回归 FLAME（第 5 节）的形状、表情、姿态和相机，并额外预测一张随表情变化的细节位移图，能恢复皱纹。
- **EMOCA** [[6]](#ref-6)：在 DECA 的基础上加一个情绪识别网络的一致性损失，让重建出的表情和原图的情绪一致，改善了只靠光度损失时表情偏弱的问题。

对数字人来说，这些网络的作用通常不是重建本身，而是**从大量视频里批量提取表情和姿态系数**，作为音频到系数模型的训练目标（第 6.3 节），或者作为评测里的表情统计量。

### 4.8 最小版本：合成 3DMM 与正则化拟合

真实的 BFM 和 FLAME 都需要单独申请授权，所以这里用程序生成一个“像脸”的点集（1245 个顶点：椭圆形的正面、鼻子隆起、眼窝和嘴唇），再用 10 个平滑形变场（脸宽、脸长、纵深、鼻高、下颌宽、眼距、下巴长度、脸颊、额头、梨形）的随机组合加一点逐点噪声，生成 200 个已经稠密对应的“扫描”。下面是建 PCA 基和闭式拟合的核心代码：

```python
def build_pca(S, k):
    """S: (m, 3n) 个已对应的形状。返回均值 (3n,)、基 U (3n, k)、特征值 lam (k,)、全部特征值。"""
    mean = S.mean(0)
    X = S - mean                                     # 中心化，(m, 3n)
    # 3n >> m 时对 X 做薄 SVD：X = W D Vt，协方差 X^T X / m 的特征向量是 Vt 的行，特征值是 D^2 / m
    _, D, Vt = np.linalg.svd(X, full_matrices=False)
    lam_all = D ** 2 / len(S)
    return mean, Vt[:k].T, lam_all[:k], lam_all


def weak_perspective(X, s, R, t):
    """X: (L, 3) 三维点 → (L, 2) 像素：p = s Π R X + t。"""
    return s * (X @ R.T)[:, :2] + t


def fit_shape_ridge(q, mean, U, lam, lm, s, R, t, reg):
    """固定姿态，闭式岭回归：c* = (A^T A + reg Λ^{-1})^{-1} A^T (q - b0)。q: (L, 2) 观测关键点。"""
    L, k = len(lm), U.shape[1]
    rows = (3 * lm[:, None] + np.arange(3)).ravel()    # 关键点顶点在 3n 维向量里的行号
    U_l = U[rows].reshape(L, 3, k)                     # (L, 3, k)
    P = s * R[:2]                                      # (2, 3) = s Π R
    A = np.einsum("ij,ljk->lik", P, U_l).reshape(2 * L, k)           # (2L, k)
    b0 = weak_perspective(mean[rows].reshape(L, 3), s, R, t).ravel()  # 均值脸的投影 + 平移
    r = q.ravel() - b0
    return np.linalg.solve(A.T @ A + reg * np.diag(1.0 / lam), A.T @ r)
```

`fit_shape_ridge` 就是式 (8)：`P @ U_l` 是 $$s\Pi R\,U_{\ell_j}$$，按关键点叠起来得到 $$A$$；`np.diag(1.0 / lam)` 是 $$\Lambda^{-1}$$。实验设置：取 30 个主成分、15 个关键点（眉、眼角、鼻尖、鼻底、嘴角、上下唇、下巴、两侧脸颊），用 40 张没参与建模的测试脸，按偏航 20°、俯仰 −5°、$$s = 10$$ px/cm 投影，加 $$\sigma_n = 1.5$$ px 的关键点噪声，扫描 $$\lambda$$ 从 $$10^{-3}$$ 到 $$10^4$$。

<figure>
<img src="/deep-learning/assets/talking-head-basics/toy_3dmm_pca.png" alt="Synthetic mean face with 15 landmarks, PCA explained-variance spectrum with a gap after 10 components, and the displacement magnitude of the first mode" style="max-width:100%">
<figcaption>合成 3DMM（由 <code>code/avatar/face_models.py</code> 绘制）。左：平均脸的正视图，颜色是深度，叉号是 15 个关键点。中：各主成分的方差解释率（对数坐标，柱）和累计曲线；前 10 个主成分解释了 99.67% 的方差，第 11 个开始掉到 $$3\times10^{-5}$$ 左右的噪声平台，正好对应生成数据时用的 10 个形变因子。右：第一主成分 $$\pm3\sigma$$ 的位移大小，主要集中在下巴和额头，对应方差最大的两个因子（下巴长度、额头倾斜）的组合。</figcaption>
</figure>

<figure>
<img src="/deep-learning/assets/talking-head-basics/landmark_fit_lambda.png" alt="Landmark RMSE increases monotonically with lambda while dense 3D error is U-shaped with its minimum near lambda equal to the noise variance; coefficient size in prior units" style="max-width:100%">
<figcaption>正则权重 $$\lambda$$ 的权衡（由 <code>code/avatar/face_models.py</code> 绘制）。左：二维关键点残差（蓝）随 $$\lambda$$ 单调上升；稠密三维误差（橙，所有顶点到真值的均方根距离）呈 U 形，最小值出现在 $$\lambda \approx 2.15$$，与 MAP 推导给出的 $$\lambda = \sigma_n^2 = 2.25$$（虚线）几乎重合。右：拟合出的系数以先验标准差为单位的均方根；$$\lambda$$ 很小时系数达到十几个标准差，是“不可能的脸”。</figcaption>
</figure>

几个数要对照着读：

1. $$\lambda = 10^{-3}$$ 时关键点残差只有 0.74 px，而噪声本身每个点的二维均方根是 $$\sqrt2\,\sigma_n \approx 2.1$$ px。**残差比噪声还小，说明在拟合噪声**：30 个系数对 30 个方程，几乎能把任何噪声都“解释”成形状变化，于是稠密三维误差高达 6.64 mm。
2. 最优 $$\lambda \approx 2.15$$ 时关键点残差 1.91 px（接近噪声水平），稠密误差降到 1.94 mm。
3. $$\lambda = 10^4$$ 时系数几乎全被压成 0，结果接近平均脸，稠密误差回升到 6.01 mm。

最优点落在 $$\sigma_n^2$$ 附近不是巧合：合成数据正好满足式 (7) 和式 (5) 的假设，MAP 就是这时的最优估计。真实数据里噪声不是各向同性的高斯，关键点和网格顶点的对应也有误差，$$\lambda$$ 要在验证集上调，但“残差降到噪声水平以下就是过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）”这个判断仍然有用。

同一份代码里的 `fit_alternating` 实现了第 4.6 节的交替优化。在一张测试脸上，10 轮后关键点残差从 1.86 px 降到 1.69 px；估计出的 $$s$$ 是 11.66（真值 10），旋转误差 7.6°，但“$$s$$ 乘以拟合出的脸的大小”与真值只差 2.2%。这正是第 4.6 节说的尺度歧义：关键点只约束了图像里的脸有多大，没有约束脸本身有多大。

### 4.9 代码检查

```python
pts, u, v = base_face()
lm = landmark_ids(u, v)
fields, sigma = identity_factors(pts, u, v)
S_train = sample_identities(200, pts, fields, sigma)
K = 30
mean, U, lam, lam_all = build_pca(S_train, K)
ratio = lam_all / lam_all.sum()
assert np.allclose(U.T @ U, np.eye(K), atol=1e-8)                 # 基正交
assert np.sum(lam_all > 1e-12) <= 199                             # m 个样本最多 m-1 个主成分
assert np.cumsum(ratio)[9] > 0.95 and ratio[10] < 0.01            # 10 个因子之后是噪声平台
C_train = (S_train - mean) @ U                                    # 训练样本在基上的系数
assert np.allclose(C_train.var(0), lam, rtol=1e-6)                # 系数方差 = 特征值
corr = np.corrcoef(C_train[:, :5].T)
assert np.abs(corr - np.eye(5)).max() < 1e-6                      # 系数两两不相关

# λ 扫描：关键点残差单调不减；稠密误差是 U 形，最优 λ 在 σ_n² 附近
assert np.all(np.diff(lm_err) > -1e-9)
assert dense_err[0] > 1.5 * dense_err[i_best] and dense_err[-1] > 1.5 * dense_err[i_best]
assert 0.1 * noise_px ** 2 < regs[i_best] < 10 * noise_px ** 2
```

前五条断言对应第 4.3 节的推导：基正交；200 个样本最多 199 个非零特征值；10 个真实因子之后是噪声平台；训练样本系数的方差等于特征值，并且两两不相关（相关系数矩阵是单位阵）。后三条对应第 4.8 节的 $$\lambda$$ 曲线。第 4.5 节的手算例子由脚本里的 `check_toy_example` 单独验证，得到 $$\alpha_{\text{LS}} = (1, 0.4)$$、$$\alpha^* = (0.941, 0.2)$$，残差平方和从 0.040 升到 0.127。

## 5. 参数化人脸模型（二）：FLAME

3DMM 只管形状，头部姿态放在模型外面，作为一个整体的刚体变换；下颌、脖子、眼球的转动都只能靠表情基近似。**FLAME** [[7]](#ref-7) 把人体模型 SMPL 的结构搬到头部：线性形状空间之外，再加一个带关节的骨架和姿态修正，用 LBS 把网格摆到目标姿态。它是现在三维说话人、头像重建（DECA、EMOCA）和高斯头像最常用的人脸模型。

### 5.1 公式与组成

FLAME 的模板 $$\bar T$$ 是一个包含整个头部和脖子的网格，$$N = 5023$$ 个顶点。给定形状 $$\beta$$、姿态 $$\theta$$、表情 $$\psi$$，输出网格是：

<span id="eq-9"></span>

$$
M(\beta, \theta, \psi) = W\big(T_P(\beta,\theta,\psi),\ J(\beta),\ \theta,\ \mathcal W\big)
\tag{9}
$$

<span id="eq-10"></span>

$$
T_P(\beta,\theta,\psi) = \bar T + B_S(\beta;\mathcal S) + B_P(\theta;\mathcal P) + B_E(\psi;\mathcal E)
\tag{10}
$$

逐项说明：

1. **形状 blendshape** $$B_S(\beta;\mathcal S) = \sum_{n=1}^{\lvert\beta\rvert}\beta_n S_n$$：身份的 PCA 基，和 3DMM 的 $$U_{\text{id}}\alpha$$ 是同一个东西。官方发布的模型提供 300 个形状分量；论文中的形状空间是用几千个头部扫描学出来的。
2. **表情 blendshape** $$B_E(\psi;\mathcal E) = \sum_{n=1}^{\lvert\psi\rvert}\psi_n E_n$$：表情位移的 PCA 基，发布的模型提供 100 个分量。它只负责**非刚性**的变化：眯眼、挑眉、嘴角拉伸、撅嘴等。
3. **关节位置** $$J(\beta) = \mathcal J\big(\bar T + B_S(\beta)\big)$$：用一个稀疏回归矩阵 $$\mathcal J$$ 从顶点位置算出关节位置，脸型变了，关节跟着变。
4. **姿态** $$\theta$$：骨架有 $$K = 4$$ 个关节（颈、下颌、左眼球、右眼球），加上一个全局旋转，每个都用 3 维轴角表示（见[三维基础篇第 4.2 节](/deep-learning/3d-basics/#42-轴角与旋转向量)），所以 $$\theta \in \mathbb R^{3K+3} = \mathbb R^{15}$$。层级是：根 → 颈 → {下颌、左眼、右眼}。
5. **姿态修正 blendshape** $$B_P(\theta;\mathcal P) = \sum_{n=1}^{9K}\big(R_n(\theta) - R_n(\theta^*)\big)P_n$$：把 4 个非根关节的旋转矩阵展平、减去静止姿态的值，得到 $$4\times9 = 36$$ 个特征，每个对应一组顶点修正，用来补偿 LBS 在脖子和下颌处的塌陷。结构和 SMPL 的 207 维姿态修正完全一样（为什么用旋转矩阵元素而不是轴角，见[三维动画篇第 8.3 节](/deep-learning/3d-animation/#83-smpl把它们串成一个可微的人体模型)的折叠推导）。
6. **LBS** $$W(\cdot)$$：每个顶点按权重 $$\mathcal W$$ 跟随各关节做刚体运动（公式和推导见[三维动画篇第 4.2 节](/deep-learning/3d-animation/#42-公式和推导)）。官方代码里的权重矩阵是 $$5023\times5$$（4 个关节加根）。

<figure class="th-fig">
<svg viewBox="0 0 780 270" role="img" aria-label="3DMM 与 FLAME 的组成对比：3DMM 是平均脸加身份和表情基再做弱透视投影；FLAME 是模板加形状、表情和姿态修正再做 LBS">
  <defs><marker id="th-c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="10" y="22" class="b">3DMM：线性形状 + 模型外的刚体姿态</text>
  <rect x="10" y="34" width="110" height="58" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="65" y="58" text-anchor="middle">平均脸 S̄</text>
  <text x="65" y="78" text-anchor="middle" class="sm">3n 维向量</text>
  <text x="131" y="68" text-anchor="middle" style="font-size:18px">+</text>
  <rect x="142" y="34" width="130" height="58" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="207" y="58" text-anchor="middle">身份 U_id α</text>
  <text x="207" y="78" text-anchor="middle" class="sm">PCA 身份系数</text>
  <text x="283" y="68" text-anchor="middle" style="font-size:18px">+</text>
  <rect x="294" y="34" width="130" height="58" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="359" y="58" text-anchor="middle">表情 U_exp β</text>
  <text x="359" y="78" text-anchor="middle" class="sm">PCA 表情系数</text>
  <path d="M424 63 H448" stroke="#667085" marker-end="url(#th-c)"/>
  <rect x="450" y="34" width="170" height="58" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="535" y="58" text-anchor="middle">弱透视投影</text>
  <text x="535" y="78" text-anchor="middle" class="sm">s Π R(·) + t，6 个参数</text>
  <path d="M620 63 H648" stroke="#667085" marker-end="url(#th-c)"/>
  <rect x="650" y="34" width="120" height="58" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="710" y="58" text-anchor="middle">二维关键点 / 图像</text>
  <text x="710" y="78" text-anchor="middle" class="sm">与观测比较</text>
  <text x="10" y="138" class="b">FLAME：线性形变 + 关节 LBS（与 SMPL 同构）</text>
  <rect x="10" y="150" width="100" height="62" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="60" y="175" text-anchor="middle">模板 T̄</text>
  <text x="60" y="195" text-anchor="middle" class="sm">5023 个顶点</text>
  <text x="120" y="186" text-anchor="middle" style="font-size:18px">+</text>
  <rect x="130" y="150" width="100" height="62" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="180" y="175" text-anchor="middle">形状 B_S(β)</text>
  <text x="180" y="195" text-anchor="middle" class="sm">300 维</text>
  <text x="240" y="186" text-anchor="middle" style="font-size:18px">+</text>
  <rect x="250" y="150" width="100" height="62" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="300" y="175" text-anchor="middle">表情 B_E(ψ)</text>
  <text x="300" y="195" text-anchor="middle" class="sm">100 维</text>
  <text x="360" y="186" text-anchor="middle" style="font-size:18px">+</text>
  <rect x="370" y="150" width="110" height="62" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="425" y="175" text-anchor="middle">姿态修正 B_P(θ)</text>
  <text x="425" y="195" text-anchor="middle" class="sm">36 = 4 × 9 个特征</text>
  <path d="M480 181 H503" stroke="#667085" marker-end="url(#th-c)"/>
  <rect x="505" y="150" width="150" height="62" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="580" y="175" text-anchor="middle">LBS：颈、下颌、双眼</text>
  <text x="580" y="195" text-anchor="middle" class="sm">θ ∈ R¹⁵（含全局旋转）</text>
  <path d="M655 181 H678" stroke="#667085" marker-end="url(#th-c)"/>
  <rect x="680" y="150" width="90" height="62" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="725" y="175" text-anchor="middle">M(β, θ, ψ)</text>
  <text x="725" y="195" text-anchor="middle" class="sm">摆好姿态的头</text>
  <rect x="130" y="228" width="230" height="32" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="245" y="249" text-anchor="middle">关节 J(β) = 𝒥 (T̄ + B_S(β))</text>
  <path d="M180 212 V226" stroke="#667085" marker-end="url(#th-c)"/>
  <path d="M360 244 C 520 244, 575 240, 580 214" fill="none" stroke="#667085" marker-end="url(#th-c)"/>
</svg>
<figcaption>3DMM 与 FLAME 的组成。两者的形状部分都是“模板加 PCA 位移”；区别在于 FLAME 把下颌、脖子和眼球的转动做成关节，用 LBS 驱动，并加上随姿态变化的修正位移。图中维度是 FLAME 官方发布模型的配置。</figcaption>
</figure>

### 5.2 为什么张嘴是关节旋转：弦与弧

3DMM 里张嘴就是一个表情方向：在“闭嘴”和“张嘴”两个网格之间线性插值。FLAME 却把它做成下颌关节的旋转。原因是几何上的：**下颌是绕一个轴转动的刚体**，下巴上的点走的是圆弧，而线性插值走的是弦。

设下颌关节在 $$J$$，下巴上一个顶点在 $$v$$，它相对关节的位置是 $$r = v - J$$，$$\lVert r\rVert = \rho$$。张嘴角度 $$\varphi$$ 时：

- **关节旋转**（这个顶点对下颌的 LBS 权重为 1）：$$v'(\varphi) = J + R(\varphi)\,r$$，点始终在半径 $$\rho$$ 的圆上。张开一部分 $$a\varphi$$（$$0\le a\le1$$）就是转 $$a\varphi$$。
- **blendshape**：只存一个位移 $$\Delta = R(\varphi)r - r$$，张开一部分就是 $$v + a\Delta$$，点沿着直线（弦）从闭嘴位置走到张嘴位置。

两种做法在 $$a = 0$$ 和 $$a = 1$$ 时重合，中间不同。算弦的中点 $$m = \tfrac12\big(r + R(\varphi)r\big)$$ 到关节的距离：

$$
\begin{aligned}
\lVert m\rVert^2 &= \tfrac14\big(\lVert r\rVert^2 + \lVert R(\varphi)r\rVert^2 + 2\,r^\top R(\varphi)r\big)\\
&= \tfrac14\big(\rho^2 + \rho^2 + 2\rho^2\cos\varphi\big) = \rho^2\,\frac{1+\cos\varphi}{2} = \rho^2\cos^2\frac{\varphi}{2},
\end{aligned}
$$

第二行用了旋转保持长度，以及 $$r$$ 和 $$R(\varphi)r$$ 的夹角是 $$\varphi$$。所以半张嘴时，blendshape 让下巴**向关节内缩** $$\rho\,(1 - \cos\frac\varphi2)$$，下巴看起来短了一截。这和 LBS 在关节处的塌陷是同一个几何根源（见[三维动画篇第 6.2 节](/deep-learning/3d-animation/#62-原因旋转矩阵的线性组合不是旋转)）：两个旋转结果的线性平均不在圆上。事实上，一个对头和下颌各有 0.5 权重的顶点（例如嘴角附近的脸颊），在 LBS 下就恰好落在弦的中点；这正是需要姿态修正 $$B_P$$ 的地方。

把张嘴做成关节还有三个好处：

1. **可以外推和组合**：同一个关节角度可以和任意表情、任意头部姿态叠加，转动始终是刚体的，牙齿和下颌骨不会变形；而 blendshape 外推（$$a > 1$$）时下巴沿着弦的延长线跑出圆外（下面的手算会看到）。
2. **参数有物理含义**：下颌的转角是一个可测量、有范围的量，语音驱动模型可以直接预测它。
3. **表情基更干净**：大幅度的刚体运动交给关节以后，表情基只需要表示剩下的非刚性形变，同样的维度能表达更多细节。

真实的下颌在大张口时还会向前滑动，不是纯粹的绕定轴转动；这部分残差由姿态修正和表情基吸收。

#### 手算一遍

在头部的矢状面里取坐标：$$z$$ 向前、$$y$$ 向上，单位 cm。下巴顶点相对下颌关节的位置是 $$r = (8, -6)$$，$$\rho = 10$$ cm。张嘴是绕关节顺时针（下巴向下、向后）转 $$\varphi = 15°$$，$$\cos15° = 0.965926$$，$$\sin15° = 0.258819$$。顺时针旋转把 $$(z, y)$$ 变成 $$(z\cos\varphi + y\sin\varphi,\ -z\sin\varphi + y\cos\varphi)$$。

1. **张嘴后的位置（关节旋转，LBS 权重 1）**：

   $$
   \begin{aligned}
   z' &= 8\times0.965926 + (-6)\times0.258819 = 7.72741 - 1.55291 = 6.17450,\\
   y' &= -8\times0.258819 + (-6)\times0.965926 = -2.07055 - 5.79556 = -7.86611 .
   \end{aligned}
   $$

   下巴向后移 1.83 cm、向下移 1.87 cm，到关节的距离仍是 10 cm。

2. **对应的 blendshape 位移**：$$\Delta = (6.17450 - 8,\ -7.86611 + 6) = (-1.82550,\ -1.86611)$$，长度 2.6105 cm，正好等于弦长 $$2\rho\sin\frac\varphi2 = 20\times0.130526$$。
3. **半张嘴**：blendshape 给出 $$r + 0.5\Delta = (7.08725,\ -6.93305)$$，到关节的距离 $$\sqrt{50.2291 + 48.0672} = 9.91445$$ cm；关节旋转 7.5° 给出 $$(7.14839,\ -6.99288)$$，距离仍是 10 cm。两者相差 0.86 mm，就是 $$\rho(1 - \cos7.5°) = 10\times0.008555$$。如果张嘴角度是 30°，半张时的内缩变成 $$10\times(1-\cos15°) = 3.41$$ mm。
4. **外推**：想要 30° 却把 15° 的 blendshape 用到 $$a = 2$$，得到 $$r + 2\Delta = (4.349,\ -9.732)$$，到关节 10.66 cm，比圆外多出 6.6 mm；真正转 30° 应该在 $$(3.928,\ -9.196)$$，两者差 6.8 mm。

0.86 mm 看上去不大，但嘴部是观众最盯着看的区域，几毫米的误差在近景特写里很明显；更重要的是外推和组合时误差不受控制。

### 5.3 表情系数为什么能跨身份迁移

式 (10) 中，形状位移 $$B_S(\beta)$$ 和表情位移 $$B_E(\psi)$$ 都在**静止姿态的模板空间**里相加，之后才由同一套关节做 LBS。这带来一个很有用的性质：从 A 的视频里估计出的表情系数 $$\psi$$ 和下颌姿态，直接和 B 的形状系数 $$\beta_B$$ 组合，就得到“B 做 A 的表情”。原因是：

1. 表情基 $$\mathcal E$$ 与身份无关，$$\psi$$ 描述的是“相对中性脸的位移”，加到谁的脸上都是同一个位移场；
2. 关节位置 $$J(\beta)$$ 随脸型自动调整，所以下颌转动的轴心是 B 自己的下颌，不会出现转轴错位；
3. 头部的整体朝向由全局旋转单独控制，表情和转头互不干扰。

这也是它的局限：同一个位移场加到大脸和小脸上，绝对幅度相同，而真实的人做同一个表情，位移和脸型是有关的（脸大的人嘴角拉得更开，有人笑起来有酒窝而别人没有）。更精细的模型把身份和表情做成双线性（FaceWarehouse 就提供这样的张量模型 [[3]](#ref-3)）或者让表情基依赖身份。对说话人生成来说，这个误差通常可以接受，因为最后的像素是由神经网络渲染的，网络会补上个人特有的细节。

### 5.4 最小版本：下颌旋转与线性插值

```python
def jaw_compare(r=np.array([8.0, -6.0]), phi_deg=15.0, n=11):
    """下巴顶点相对下颌关节的位置 r=(z 向前, y 向上)，单位 cm。张嘴 = 绕关节顺时针转 φ。"""
    alphas = np.linspace(0, 1, n)
    rot = lambda a: np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # 顺时针
    phi = np.deg2rad(phi_deg)
    arc = np.array([rot(a * phi) @ r for a in alphas])         # 关节旋转（LBS 权重 1）
    delta = rot(phi) @ r - r                                   # blendshape：存一个位移
    chord = r[None] + alphas[:, None] * delta                  # 线性插值
    return alphas, arc, chord, delta
```

<figure>
<img src="/deep-learning/assets/talking-head-basics/jaw_arc_vs_chord.png" alt="Chin trajectory under jaw rotation (arc) versus linear blendshape (chord) for 15 and 30 degrees, and the change of distance to the jaw joint along the opening" style="max-width:100%">
<figcaption>下颌旋转与线性 blendshape 的对比（由 <code>code/avatar/face_models.py</code> 绘制）。左：下巴顶点在张嘴过程中的轨迹（放大显示，下颌关节在左上方 10 cm 处），实线是关节旋转的圆弧，虚线是 blendshape 的弦，短粗线标出半张嘴时两者的差距。右：到下颌关节的距离变化；关节旋转始终为 0，blendshape 在半张嘴时内缩最多，15° 时 0.86 mm，30° 时 3.41 mm。</figcaption>
</figure>

### 5.5 代码检查

```python
def check_jaw():
    alphas, arc, chord, delta = jaw_compare()
    d_arc, d_chord = np.linalg.norm(arc, axis=1), np.linalg.norm(chord, axis=1)
    assert np.allclose(d_arc, 10.0)                            # 旋转保持到关节的距离
    assert np.allclose(arc[-1], chord[-1]) and np.allclose(arc[0], chord[0])   # 两端相同
    mid = len(alphas) // 2
    shrink = 10.0 - d_chord[mid]
    assert np.isclose(shrink, 10.0 * (1 - np.cos(np.deg2rad(7.5))))   # 弦中点内缩 r(1 - cos(φ/2))
    assert np.allclose(arc[-1], [6.1745, -7.8661], atol=1e-4)
    # 想要 30° 却把 15° 的 blendshape 外推到 α=2：下巴离关节 10.66 cm，向外跑了 6.6 mm
    assert np.isclose(np.linalg.norm(np.array([8.0, -6.0]) + 2 * delta), 10.6597, atol=1e-3)
    # 一个顶点的 LBS 权重为 0.5（一半跟头、一半跟下颌）时，结果就是弦的中点
    R15 = np.array([[np.cos(np.deg2rad(15)), np.sin(np.deg2rad(15))],
                    [-np.sin(np.deg2rad(15)), np.cos(np.deg2rad(15))]])
    lbs_half = 0.5 * np.eye(2) @ np.array([8.0, -6.0]) + 0.5 * R15 @ np.array([8.0, -6.0])
    assert np.allclose(lbs_half, chord[mid])
```

断言依次验证：旋转轨迹到关节的距离恒为 10 cm；两种做法的起点和终点重合；弦中点的内缩等于 $$\rho(1 - \cos\frac\varphi2)$$；张嘴后的坐标与手算一致；外推到 $$a = 2$$ 时离关节 10.66 cm；LBS 权重各 0.5 的顶点恰好落在弦的中点。

## 6. 语义 blendshape：ARKit 52 与音频驱动

### 6.1 ARKit 的 52 个系数

另一套在工业界极常用的面部表示是苹果 ARKit 定义的 52 个 **blendshape** 系数 [[8]](#ref-8)（blend shape 的一般定义见[三维动画篇第 8.1 节](/deep-learning/3d-animation/#81-blend-shape)）。它们按区域命名：眼睛 14 个（左右各 7 个：眨眼、上下内外看、眯眼、睁大），下颌 4 个（`jawOpen`、`jawForward`、`jawLeft`、`jawRight`），嘴 23 个（`mouthClose`、`mouthFunnel`、`mouthPucker`、左右 `mouthSmile`、`mouthFrown`、`mouthStretch` 等），眉毛 5 个，脸颊 3 个，鼻子 2 个，舌头 1 个（`tongueOut`）。每个系数在 $$[0, 1]$$ 之间，网格是中性脸加各个形状的位移按系数叠加：

$$
v = \bar v + \sum_{k=1}^{52} w_k\,\Delta_k,\qquad 0 \le w_k \le 1 .
$$

iPhone 的深度摄像头面部追踪直接输出这 52 个数，MediaPipe 的 Face Landmarker 也能从普通摄像头估计同名的系数；游戏引擎、VTuber 软件和很多三维数字人都用它们驱动角色。

### 6.2 语义 blendshape 与 PCA 表情基

ARKit 系数和 FLAME / 3DMM 的表情系数都是“线性位移的权重”，但性质很不一样：

| | ARKit 语义 blendshape | PCA 表情基（3DMM、FLAME） |
|---|---|---|
| 来源 | 按面部动作单元的含义人工定义，每个角色由美术师雕刻 | 对表情扫描数据做 PCA |
| 正交性 | 不正交，例如 `jawOpen` 和 `mouthClose` 会同时动嘴唇 | 两两正交 |
| 取值 | $$[0,1]$$，有明确的“完全做出这个动作”的上限 | 无界，用高斯先验约束 |
| 含义 | 每个系数有名字，可以直接编辑 | 单个系数通常没有明确含义 |
| 跨角色迁移 | 每个角色各自雕刻同名的 52 个形状，系数直接通用 | 同一拓扑下通用，换拓扑要重新拟合 |

两套表示可以互相转换。若在同一个网格拓扑上同时有 FLAME 表情基 $$\mathcal E$$ 和一套 ARKit 形状 $$D = [\Delta_1, \dots, \Delta_{52}]$$，给定 FLAME 表情 $$\psi$$，求最接近的 ARKit 权重就是一个带边界约束的最小二乘：$$\min_{0\le w\le1}\lVert\mathcal E\psi - Dw\rVert^2$$。由于 ARKit 基不正交、又有边界约束，这个问题一般用迭代的约束优化求解，而且一些 PCA 能表达的细微表情在 52 个形状里没有对应，会丢失。还要注意 ARKit 把张嘴（`jawOpen`）和眼球转动（`eyeLook*`）也做成了 blendshape，而 FLAME 把它们做成关节；转换时这部分要从 FLAME 的姿态 $$\theta$$ 里换算。

### 6.3 音频怎样预测这些系数

“音频驱动三维人脸”的标准做法是：用语音编码器把音频变成逐帧特征（见[音频驱动与口型同步篇第 4 节](/deep-learning/audio-driven-lipsync/#4-连续语音编码器路线)），再用一个时序网络把特征序列映射成每帧的系数序列。按输出分三类：

1. **3DMM 表情系数**：例如 SadTalker [[23]](#ref-23) 的 ExpNet 从音频预测 Deep3DFaceRecon 的 64 维表情系数，训练目标就是用 Deep3DFaceRecon 从真实视频里提取的系数。
2. **FLAME 网格位移**：VOCA [[35]](#ref-35)、FaceFormer [[36]](#ref-36) 在 FLAME 拓扑的数据集上直接预测每帧的顶点位移。
3. **ARKit 权重**：面向游戏引擎和三维虚拟形象的系统常直接输出 52 个权重。

损失一般是系数或顶点的回归误差，再加上嘴部区域的加权项。这里有一个根本困难：嘴型主要由发音决定（见[音频驱动与口型同步篇第 3.4 节](/deep-learning/audio-driven-lipsync/#34-音素视素与协同发音)），但眉毛、眨眼和头部动作与语音只是弱相关，同一句话可以配很多种动作。用均方误差回归会得到所有可能动作的平均，结果动作幅度偏小、显得呆板（原因的推导见[半身与手部动作篇第 4 节](/deep-learning/upper-body-hand-avatar/#4-一音多动为什么回归会得到平均手势)）。所以 SadTalker 把嘴型和头部姿态分开：嘴型用确定性的 ExpNet，头部姿态用一个条件 VAE（variational autoencoder，变分自编码器，见 [VAE 篇](/deep-learning/generative-models-1-vae/)）PoseVAE 采样。后来的端到端扩散方法则干脆让生成模型自己处理这种一对多。

## 7. 人体表示：SMPL、SMPLify 与二维骨架

说话人视频从头像扩展到半身和全身时，表示问题从人脸扩展到人体。三维一侧是 SMPL 及其扩展，二维一侧是骨架关键点。

### 7.1 SMPL 回顾

**SMPL** [[13]](#ref-13) 的公式和 FLAME 同构：

$$
M(\beta, \theta) = W\big(\bar T + B_S(\beta) + B_P(\theta),\ J(\beta),\ \theta,\ \mathcal W\big),
$$

模板 6890 个顶点，23 个关节加一个根共 24 个；常用的形状系数 $$\beta \in \mathbb R^{10}$$；姿态 $$\theta \in \mathbb R^{72}$$（24 个关节的轴角）；姿态修正用 23 个非根关节的旋转矩阵元素，共 $$23\times9 = 207$$ 个特征。每一项的推导和 SMPL 流程图见[三维动画篇第 8.3 节](/deep-learning/3d-animation/#83-smpl把它们串成一个可微的人体模型)。和 FLAME 相比，SMPL 没有表情项，人体的大部分形变都来自关节转动。

SMPL 是一个**可微**函数：给定 $$\beta, \theta$$ 可以算出顶点和关节，并对两者求梯度。这让“从一张照片恢复三维人体”可以写成一个优化问题，这就是下一节的 SMPLify。

### 7.2 SMPLify：把 SMPL 拟合到二维关键点

SMPLify [[14]](#ref-14) 的输入是二维关节检测（例如 OpenPose 给出的关节位置 $$\hat x_i$$ 和置信度 $$w_i$$），输出 SMPL 的 $$\beta, \theta$$ 和相机平移。目标函数是：

<span id="eq-11"></span>

$$
E(\beta, \theta) = E_J(\beta, \theta) + \lambda_\theta E_\theta(\theta) + \lambda_a E_a(\theta) + \lambda_{sp}E_{sp}(\theta;\beta) + \lambda_\beta E_\beta(\beta)
\tag{11}
$$

逐项解释：

1. **关节重投影项** $$E_J = \sum_i w_i\,\rho_\sigma\big(\Pi_K(R_\theta(J(\beta))_i) - \hat x_i\big)$$：$$J(\beta)$$ 是形状决定的关节位置，$$R_\theta(\cdot)_i$$ 是按姿态做正向运动学（见[三维动画篇第 3.3 节](/deep-learning/3d-animation/#33-正向运动学)）后第 $$i$$ 个关节的三维位置，$$\Pi_K$$ 是透视相机投影（焦距固定，平移待估计），与检测到的二维关节比较。权重 $$w_i$$ 是检测置信度，被遮挡、检测不准的关节贡献小。
2. **姿态先验** $$E_\theta$$：用动作捕捉数据拟合的高斯混合模型的负对数似然，惩罚不常见的姿态。
3. **关节角度项** $$E_a$$：对肘和膝的反向弯曲加指数惩罚，因为这两个关节只能朝一个方向弯。
4. **穿插项** $$E_{sp}$$：用一组球体（或胶囊）近似身体各部分，惩罚它们互相穿插，例如手臂穿进躯干。
5. **形状先验** $$E_\beta = \beta^\top\Sigma_\beta^{-1}\beta$$：$$\Sigma_\beta$$ 是 PCA 方差组成的对角阵。它和 3DMM 的式 (5) 是同一个东西：形状系数服从按特征值缩放的高斯。

与第 4.5 节不同，这里没有闭式解：正向运动学和透视投影对 $$\theta$$ 都是非线性的，只能迭代优化。SMPLify 先用躯干关节估计相机平移，再分阶段优化，开始时先验权重大、逐步减小，避免一开始就陷入奇怪的局部最优。

**鲁棒核。** 二维检测常有个别关节错得离谱（左右手标反、被遮挡时随便猜一个位置）。如果用平方误差，一个错了 100 px 的关节会产生巨大的梯度，把整个人拉歪。SMPLify 用 Geman–McClure 鲁棒核：

<span id="eq-12"></span>

$$
\rho_\sigma(e) = \frac{\sigma^2\,\lVert e\rVert^2}{\sigma^2 + \lVert e\rVert^2}
\tag{12}
$$

残差小时 $$\rho_\sigma \approx \lVert e\rVert^2$$，和平方误差一样；残差大时 $$\rho_\sigma \to \sigma^2$$，有上界，不会被离群点主导。对 $$u = \lVert e\rVert^2$$ 求导：

$$
\frac{\mathrm d\rho_\sigma}{\mathrm du} = \frac{\sigma^2(\sigma^2 + u) - \sigma^2u}{(\sigma^2+u)^2} = \frac{\sigma^4}{(\sigma^2+u)^2},
$$

它相当于给平方误差的梯度乘了一个随残差增大而迅速下降的权重。

后来的方法把这个优化换成网络回归，例如 HMR（Human Mesh Recovery）[[38]](#ref-38) 直接从图像回归 SMPL 参数，并用式 (11) 中的重投影项作为弱监督；回归给初值、再用 SMPLify 式的优化细化，是现在的常见组合。

#### 手算一遍

用弱透视相机简化：关节在相机坐标系下（已经乘过旋转）的位置是 $$X = (0.3,\ -0.5,\ 0.1)$$ m，投影 $$p = s\,\Pi X + t$$，$$s = 200$$ px/m，$$t = (256, 256)$$ px。检测到的二维关节 $$\hat x = (320, 150)$$，置信度 $$w = 0.9$$。

1. **投影**：$$p = 200\times(0.3, -0.5) + (256, 256) = (316, 156)$$。
2. **残差和能量**（先用加权平方误差）：$$e = p - \hat x = (-4, 6)$$，$$\lVert e\rVert^2 = 52$$，$$E = w\lVert e\rVert^2 = 46.8$$。
3. **对平移的梯度**：$$\partial E/\partial t = 2w\,e = (-7.2,\ 10.8)$$。沿负梯度走，$$t$$ 的 $$x$$ 分量增大、$$y$$ 分量减小，投影点向检测点靠近。对这一个关节，Gauss–Newton 一步就是 $$\Delta t = -e = (4, -6)$$，残差直接归零。
4. **对尺度的梯度**：$$\partial E/\partial s = 2w\,e^\top(\Pi X) = 1.8\times\big((-4)(0.3) + 6\times(-0.5)\big) = 1.8\times(-4.2) = -7.56$$。梯度为负，所以增大 $$s$$ 会减小能量。几何上，增大 $$s$$ 会把投影点沿 $$\Pi X = (0.3, -0.5)$$ 的方向推离 $$t$$，也就是 $$x$$ 增大、$$y$$ 减小，这正是从 $$(316, 156)$$ 走向 $$(320, 150)$$ 的方向。
5. **换成鲁棒核**（$$\sigma = 10$$ px）：梯度乘以 $$\sigma^4/(\sigma^2 + u)^2 = 10^4/152^2 = 0.433$$。如果这个关节是一个错了 100 px 的离群点（$$u = 10^4$$），因子变成 $$10^4/10100^2 \approx 9.8\times10^{-5}$$，几乎不产生梯度，不会把整个人拉过去。

### 7.3 SMPL-X 与 MANO

SMPL 的手是一整块，没有手指；脸也没有表情。两个扩展补上了这两块：

- **MANO** [[16]](#ref-16)：手部模型，778 个顶点，手腕加 15 个手指关节共 16 个关节，结构同样是“模板 + 形状 + 姿态修正 + LBS”。手指姿态常用 PCA 压缩到少数几维。HaMeR 等方法从图像回归 MANO 参数，半身数字人用它渲染手部条件（见[半身与手部动作篇第 6.3 节](/deep-learning/upper-body-hand-avatar/#63-第二阶段姿态到视频)）。
- **SMPL-X** [[15]](#ref-15)：把 SMPL 的身体、FLAME 的头部和 MANO 的手合成一个模型，10475 个顶点，54 个关节（含颈、下颌、眼球和手指），带表情系数。配套的拟合方法 SMPLify-X 把式 (11) 扩展到身体、手和脸的全身关键点，并换用一个学出来的姿态先验。

三个模型的关系可以概括为：SMPL 管身体，FLAME 管头和表情，MANO 管手，SMPL-X 是三者的合体；它们共享同一套数学结构，所以第 4–5 节和本节的拟合方法可以直接迁移。

### 7.4 二维骨架：OpenPose、COCO-WholeBody 与 DWPose

二维一侧的人体表示是关键点骨架：

1. **COCO 17 点 / OpenPose 18 点**：COCO（Common Objects in Context）数据集定义了 17 个身体关键点（鼻子、双眼、双耳、双肩、双肘、双腕、双髋、双膝、双踝）；OpenPose [[17]](#ref-17) 的 COCO 格式再加一个“脖子”点，共 18 个；它的 BODY_25 格式又加了骨盆中点和每只脚 3 个点，共 25 个。OpenPose 还能输出每只手 21 个点和脸部 70 个点。
2. **COCO-WholeBody 133 点** [[18]](#ref-18)：17 个身体点 + 6 个脚部点 + 68 个人脸点 + 42 个手部点（每只手 21 个），把身体、脸和手统一在一张图的一次标注里。
3. **DWPose** [[19]](#ref-19)：在 COCO-WholeBody 格式上用两阶段蒸馏训练的全身姿态估计器，输出 133 点，比 OpenPose 的手和脸更准，是现在姿态驱动视频生成最常用的骨架提取器。

### 7.5 为什么姿态驱动的视频模型用二维骨架图

姿态驱动的人体视频生成（参考图 + 姿态序列 → 视频）几乎都把骨架渲染成彩色线条图，每帧一张，而不是直接用 SMPL 参数。原因有四个：

1. **像素对齐**：骨架图和目标帧在同一个图像坐标系里，第 $$k$$ 个像素附近的线条就告诉网络“这里应该有一只手”。这种条件可以用通道拼接或 ControlNet 式的旁路（见 [ControlNet 篇第 4 节](/deep-learning/controlnet/#4-结构和公式)）直接注入，网络不需要学三维到二维的投影。
2. **训练数据几乎免费**：对任何一段人物视频跑一遍 DWPose，就得到逐帧的骨架，“骨架 → 原帧”就是一对训练样本，不需要三维标注。
3. **检测稳健**：二维关键点检测在野外视频上比三维拟合稳定得多，SMPL 拟合失败（深度错、四肢穿插）时的错误会直接变成生成的错误。
4. **身份信息少**：骨架几乎只包含姿态，参考图负责外观，两种信息的分工清楚。不过骨长仍然泄露体型，驱动另一个人时要先按参考人的骨长重定向（见[三维动画篇第 11 节](/deep-learning/3d-animation/#11-retargeting)）。

二维骨架的缺点是丢失了深度：手心朝前还是朝后、哪根手指在前，线条图都表达不了。所以对手部要求高的半身数字人会改用 MANO 或 SMPL-X 渲染的法线图、深度图作为条件，两者的取舍见[半身与手部动作篇第 6.3 节](/deep-learning/upper-body-hand-avatar/#63-第二阶段姿态到视频)。

## 8. 技术脉络：从口型修复到端到端扩散

这一节按时间顺序梳理说话人视频的几代方法。这些都是成熟的工作，这里只说明每一类用了什么表示、解决了什么问题，模块细节以论文为准。

<figure class="th-fig">
<svg viewBox="0 0 780 262" role="img" aria-label="说话人视频技术脉络：表示与工具、GAN 与两阶段、三维神经头像、端到端扩散、实时流式五列">
  <defs><marker id="th-d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="10" y="20" width="140" height="46" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="80" y="40" text-anchor="middle" class="b">表示与工具</text>
  <text x="80" y="57" text-anchor="middle" class="sm">1999–2017</text>
  <rect x="165" y="20" width="140" height="46" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="235" y="40" text-anchor="middle" class="b">GAN 与两阶段</text>
  <text x="235" y="57" text-anchor="middle" class="sm">2019–2024</text>
  <rect x="320" y="20" width="140" height="46" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="390" y="40" text-anchor="middle" class="b">三维神经头像</text>
  <text x="390" y="57" text-anchor="middle" class="sm">2021–2024</text>
  <rect x="475" y="20" width="140" height="46" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="545" y="40" text-anchor="middle" class="b">端到端扩散</text>
  <text x="545" y="57" text-anchor="middle" class="sm">2024–</text>
  <rect x="630" y="20" width="140" height="46" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="700" y="40" text-anchor="middle" class="b">实时流式</text>
  <text x="700" y="57" text-anchor="middle" class="sm">2025–</text>
  <path d="M150 43 H163" stroke="#667085" marker-end="url(#th-d)"/>
  <path d="M305 43 H318" stroke="#667085" marker-end="url(#th-d)"/>
  <path d="M460 43 H473" stroke="#667085" marker-end="url(#th-d)"/>
  <path d="M615 43 H628" stroke="#667085" marker-end="url(#th-d)"/>
  <rect x="10" y="76" width="140" height="150" rx="8" fill="#ffffff" stroke="#2f5d8a"/>
  <text x="22" y="100" class="it">3DMM 1999</text>
  <text x="22" y="120" class="it">BFM 2009</text>
  <text x="22" y="140" class="it">300-W 68 点 2013</text>
  <text x="22" y="160" class="it">SMPL 2015</text>
  <text x="22" y="180" class="it">FLAME 2017</text>
  <text x="22" y="200" class="it">OpenPose 2017</text>
  <rect x="165" y="76" width="140" height="150" rx="8" fill="#ffffff" stroke="#b5651d"/>
  <text x="177" y="100" class="it">FOMM 2019</text>
  <text x="177" y="120" class="it">Wav2Lip 2020</text>
  <text x="177" y="140" class="it">MakeItTalk 2020</text>
  <text x="177" y="160" class="it">face-vid2vid 2021</text>
  <text x="177" y="180" class="it">SadTalker 2023</text>
  <text x="177" y="200" class="it">LivePortrait 2024</text>
  <rect x="320" y="76" width="140" height="150" rx="8" fill="#ffffff" stroke="#3f7a4f"/>
  <text x="332" y="100" class="it">AD-NeRF 2021</text>
  <text x="332" y="120" class="it">GaussianTalker 2024</text>
  <text x="332" y="140" class="it">TalkingGaussian 2024</text>
  <text x="332" y="166" class="sm">每个人单独训练</text>
  <text x="332" y="184" class="sm">渲染快、几何一致</text>
  <rect x="475" y="76" width="140" height="150" rx="8" fill="#ffffff" stroke="#6a4c93"/>
  <text x="487" y="100" class="it">EMO 2024</text>
  <text x="487" y="120" class="it">Hallo 2024</text>
  <text x="487" y="140" class="it">Loopy 2024</text>
  <text x="487" y="160" class="it">OmniHuman-1 2025</text>
  <text x="487" y="184" class="sm">参考图 + 音频直出</text>
  <text x="487" y="202" class="sm">像素，不需中间表示</text>
  <rect x="630" y="76" width="140" height="150" rx="8" fill="#ffffff" stroke="#667085"/>
  <text x="642" y="100" class="it">因果视频 DiT</text>
  <text x="642" y="120" class="it">少步蒸馏</text>
  <text x="642" y="140" class="it">滚动 KV Cache</text>
  <text x="642" y="166" class="sm">见 Muse 篇与</text>
  <text x="642" y="184" class="sm">后续各篇</text>
  <text x="390" y="252" text-anchor="middle" class="sm">各列在时间上有重叠：后一列不是取代前一列，而是不同的技术取向</text>
</svg>
<figcaption>说话人视频的技术脉络。第一列是本文第 3–7 节讲的表示和工具，后面四列是生成方法的几代路线；年份是论文发表的年份。</figcaption>
</figure>

### 8.1 GAN 时代的口型修复：Wav2Lip

Wav2Lip [[21]](#ref-21) 解决的是最窄、也最实用的问题：给一段已有的说话人视频换一段语音，只重画嘴。它的输入是当前帧的人脸（**下半部分被遮住**）、同一个人另一时刻的参考帧，以及对应的一小段 mel 谱（见[音频驱动与口型同步篇第 3.3 节](/deep-learning/audio-driven-lipsync/#33-mel-谱与-log-mel)）；生成器输出补全的人脸。遮住下半脸迫使网络从音频推断嘴型，参考帧提供牙齿、嘴唇的外观。

它的关键是一个**口型同步专家**：一个预先在大规模说话视频上训练好的 SyncNet [[20]](#ref-20) 式判别器，判断一段嘴部画面和一段音频是否同步。训练生成器时这个专家**保持冻结**，它给出的同步损失直接约束嘴型；另有一个普通的 GAN 判别器负责画质。冻结的原因是：如果和生成器一起训练，判别器会被生成图像的伪影带偏，失去判断同步的能力。Wav2Lip 的同步效果好、对任何人都能用，但只改嘴，头和表情完全来自原视频，嘴部分辨率也有限。它的评测脚本定义了后来通用的口型同步指标 LSE-D / LSE-C（LSE 是 lip sync error，D、C 分别指 distance 和 confidence，第 9.1 节）。

### 8.2 中间表示的两阶段方法

要让整个头动起来，一类方法先从语音预测几何的中间表示，再由一个“渲染器”网络把参考图变形成目标帧：

- **MakeItTalk** [[22]](#ref-22)：从语音预测 68 点人脸关键点的位移序列，把语音内容（决定嘴型）和说话人风格（决定头动和表情幅度）分开建模，再用图像变换网络按关键点生成画面。
- **SadTalker** [[23]](#ref-23)：中间表示换成 3DMM 系数。ExpNet 从语音预测表情系数，PoseVAE 采样头部姿态，然后把 3DMM 系数映射到 face-vid2vid 的隐式关键点空间，由它的渲染器生成图像（第 6.3 节）。
- **face-vid2vid** [[24]](#ref-24) 与 **LivePortrait** [[25]](#ref-25)：这一支的中间表示是网络自己学出来的**隐式三维关键点**：从参考图提取规范关键点，用头部旋转、平移和表情形变得到驱动关键点，再按关键点的运动估计一个形变场，把参考图的特征变形（warp）后解码成图像。它们延续了 FOMM（First Order Motion Model）[[34]](#ref-34) 的“关键点 + 局部仿射 + warping”思路。LivePortrait 在此基础上扩大训练数据，加了眼睛、嘴唇的单独重定向模块和贴回原图的拼接模块，速度很快，常被当作实时驱动的渲染器。

这一类方法的共同优点是**可控**：中间表示可以编辑、可以从别人的视频迁移、可以单独换掉语音模块。共同的缺点是 warping 只能“搬运”参考图里已有的像素：大角度转头时被遮挡的一侧、张嘴时的牙齿和口腔内部，参考图里没有，只能靠解码器猜，容易糊。

### 8.3 三维神经头像：NeRF 与 3DGS

另一类方法为每个人单独建一个三维神经表示。AD-NeRF [[26]](#ref-26) 把音频特征作为 NeRF（见 [NeRF 篇](/deep-learning/nerf/)）的条件输入，让辐射场随语音变化，头和躯干分别建模。之后的工作改用更快的网格编码，再后来换成 3DGS（见 [3DGS 篇](/deep-learning/3dgs/)）：GaussianTalker [[27]](#ref-27)、TalkingGaussian [[28]](#ref-28) 用语音驱动一组三维高斯的形变，渲染速度达到实时。很多高斯头像把高斯绑在 FLAME 网格上，用 FLAME 的表情和姿态驱动（见[3DGS 篇第 9.5 节](/deep-learning/3dgs/#95-数字人高斯-avatar)）。

这一路线的优点是几何一致、视角可控、推理快；缺点是每个人需要几分钟的单独视频和单独训练，泛化到新人要重新训练，头发、口腔内部和大幅度动作仍是难点。

### 8.4 端到端扩散

扩散模型成熟之后，出现了直接从“参考图 + 音频”生成视频、不经过显式中间表示的方法。EMO [[29]](#ref-29) 基于图像扩散的 UNet，用一个参考网络注入身份外观，用交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）注入音频特征，再加时间模块生成连续的帧；Hallo [[30]](#ref-30) 把音频对嘴唇、表情、头部姿态的影响分层建模；Loopy [[31]](#ref-31) 加强了长时间的运动依赖，不再需要显式的空间运动模板；OmniHuman-1 [[32]](#ref-32) 用 DiT（diffusion transformer，见 [DiT 篇](/deep-learning/dit/)）主干，在训练时混合文本、音频、姿态等多种条件，并把范围扩展到半身和全身。视频扩散本身的原理见[视频扩散基础篇](/deep-learning/video-diffusion-basics/)，主干网络见[视频基础模型底座篇](/deep-learning/video-dit-vae/)。

端到端的好处是真实感和动作的自然程度明显超过前几代：头动、表情、眨眼都由模型从数据里学到，一对多的问题由生成模型的采样自然处理，牙齿和口腔内部也是“生成”出来而不是“搬运”出来的。代价是计算量大（多步去噪、几十亿参数），长视频的身份漂移和误差累积需要专门处理，控制也不如显式的中间表示精确。前面讲的表示并没有消失：数据管线仍然用检测、对齐、关键点做裁剪和过滤，评测仍然用 SyncNet、ArcFace 和关键点，半身方法仍然用骨架做条件。

### 8.5 实时流式

把端到端扩散做成实时对话系统，需要把双向、多步的视频扩散模型变成因果、少步、可以无限流式生成的模型：块因果注意力、滚动 KV Cache（key-value cache，键值缓存）、少步蒸馏、量化和流水线（KV Cache 和量化的通用做法见[高效推理篇](/deep-learning/efficient-inference/)）。这是本类后续文章的主题，从 [Muse 实时数字人篇](/deep-learning/muse-realtime-avatar/)开始逐篇展开（第 10 节有完整的对应表）。

### 8.6 几条路线的对比

下表是定性的对比，每一格只代表这一类方法的典型情况，具体方法之间差异很大：

| 路线 | 代表方法 | 可控性 | 身份保持 | 真实感 | 速度 | 数据需求 |
|---|---|---|---|---|---|---|
| 口型修复 | Wav2Lip | 只改嘴 | 高（其余像素来自原视频） | 嘴部分辨率有限 | 快 | 通用模型，不需要目标人数据 |
| 关键点 / 3DMM 两阶段 | MakeItTalk、SadTalker | 高，中间表示可编辑 | 中，大动作时变形失真 | 中 | 较快 | 通用模型，单张图即可 |
| 隐式关键点 warping | face-vid2vid、LivePortrait | 中到高 | 中到高 | 中到高，遮挡区域偏弱 | 快，可实时 | 通用模型，单张图即可 |
| 三维神经头像 | AD-NeRF、GaussianTalker | 高，视角可控 | 高（只建模这一个人） | 中到高 | 渲染快 | 每人几分钟视频，单独训练 |
| 端到端扩散 | EMO、Hallo、OmniHuman | 中，条件较粗 | 中到高，长视频会漂移 | 高 | 慢，多步去噪 | 训练需要大规模视频 |
| 实时流式扩散 | 见第 10 节 | 中 | 中到高 | 高 | 实时 | 大规模视频 + 蒸馏 |

## 9. 评测概览

说话人视频的评测至少要分别量口型、身份、画质和运动，任何单一指标都可以被钻空子。这里只给定义，各指标的局限和组合方式见[音频驱动与口型同步篇第 9.3 节](/deep-learning/audio-driven-lipsync/#93-身份保持与画质)。

### 9.1 口型同步：LSE-D 与 LSE-C

LSE 用一个预训练的 SyncNet 分别把嘴部画面和音频编码成向量，在多个时间偏移下算两者的距离。**LSE-D** 是最佳偏移处的平均距离，越小越好；**LSE-C** 是距离的中位数减去最小值，越大越好，表示“最佳对齐明显好于其他偏移”。完整定义、公式和局限见[音频驱动与口型同步篇第 9.1 节](/deep-learning/audio-driven-lipsync/#91-syncnetlse-d-与-lse-c)。

### 9.2 身份：CSIM

**CSIM** 衡量生成的人脸和参考人脸是否是同一个人。做法是：用第 3.1 节的 5 点对齐把两张脸都对齐到 $$112\times112$$ 模板，送进人脸识别网络 ArcFace [[33]](#ref-33) 得到 512 维嵌入 $$e_{\text{ref}}$$、$$e_{\text{gen}}$$，算余弦相似度（见[数学基础第 12.1 节](/deep-learning/math-foundation/#121-形状点积与余弦相似度)）：

<span id="eq-13"></span>

$$
\mathrm{CSIM} = \frac{e_{\text{ref}}^\top e_{\text{gen}}}{\lVert e_{\text{ref}}\rVert\,\lVert e_{\text{gen}}\rVert}
\tag{13}
$$

对一段视频通常逐帧计算再取平均，越大越像。人脸识别网络就是为了“对表情和姿态不敏感、对身份敏感”而训练的，所以 CSIM 比像素指标更适合衡量身份；但它对大角度侧脸会偏低，对齐不准时也会偏低，所以对齐这一步要和评测脚本保持一致。

### 9.3 画质与关键点距离：FID、FVD、LMD

- **FID**（Fréchet Inception distance）：比较生成帧和真实帧在 Inception 特征空间里的分布距离，见[评测指标篇第 5 节](/deep-learning/metrics/#5-fid)。
- **FVD**（Fréchet video distance）：公式与 FID 相同，特征换成视频分类网络的时空特征，能反映时间上的一致性，见[评测指标篇第 10 节](/deep-learning/metrics/#10-实际报告指标时)和[视频生成基础篇第 7.1 节](/deep-learning/video-diffusion-basics/#71-fvd)。这两个指标都需要较多样本才稳定，而且不管音画是否同步。
- **LMD** [[37]](#ref-37)：对生成帧和对应的真实帧检测关键点（通常只取嘴部的点，记作 M-LMD；也有用全脸的 F-LMD），对齐后算逐点欧氏距离的平均。它需要和真实视频一一对应的帧，所以只能用在“重建同一段视频”的评测设置里。

除此之外，运动类的统计量（3DMM 表情系数在时间上的方差、头部姿态的角速度等）用来发现“画面好看但几乎不动”的模型，这里第 4.7 节的系数提取器又派上了用场。

## 10. 本类文章地图

本文之后，“视频与数字人”一类的文章按下面的分工展开。前两篇是视频生成的底座，本文是数字人一线的入口：

| 文章 | 解决哪一块 |
|---|---|
| [视频基础模型底座](/deep-learning/video-dit-vae/) | 因果 3D VAE、视频 DiT、3D RoPE：端到端扩散方法的主干 |
| [实时视频扩散的关键技术](/deep-learning/fast-video-diffusion/) | CFG（classifier-free guidance）蒸馏、DMD（distribution matching distillation）、因果视频扩散、Self-Forcing、推理加速：让扩散变快、变成流式 |
| [Meta Muse 实时数字人](/deep-learning/muse-realtime-avatar/) | 一个完整的端到端实时系统案例：语音 token 驱动的块因果 DiT 和 25 fps 工程 |
| [开源实时数字人架构](/deep-learning/realtime-avatar-open-arch/) | 开源系统的对照：参考锚点与身份注入、滚动 KV Cache、单卡部署选型 |
| [从零实现流式音频驱动数字人](/deep-learning/streaming-avatar-from-scratch/) | 把流式数字人的关键模块写成可运行的代码 |
| [视频少步蒸馏实战](/deep-learning/video-distillation-from-scratch/) | 从双向教师到 2 步因果学生的蒸馏与量化 |
| [音频驱动与口型同步](/deep-learning/audio-driven-lipsync/) | 声音的表示、与视频帧的对齐、注入 DiT 的方式、协同发音和口型评测 |
| [特定说话人实时数字人定制](/deep-learning/personal-avatar-finetuning/) | 为特定的人定制：视频微调、三维高斯头像、动作风格模型三条路线 |
| [特定说话人 2D 视频数字人定制管线](/deep-learning/avatar-data-and-finetune-pipeline/) | 数据清洗（检测、裁剪、防抖、切分）、分层微调、专属蒸馏和留出集评测 |
| [从头像到半身与手部动作](/deep-learning/upper-body-hand-avatar/) | 半身和手：一音多动、二维骨架与 MANO 条件、手部稳定性 |
| [端到端实时交互数字人工程](/deep-learning/realtime-avatar-system/) | 整个对话系统：流式语音、打断、状态机、部署与延迟账 |

本文各节和它们的关系：第 3 节的检测和对齐是定制管线篇数据清洗的前提；第 4–6 节的参数化模型和系数，是两阶段方法、高斯头像（个人定制篇）和表情统计量的基础；第 7 节的骨架是半身篇姿态条件的来源；第 9 节的指标在口型篇和定制管线篇里反复使用。

## 11. 总结

本文讲的几种表示可以放在一起比较：

| 表示 | 维度 | 和几何的关系 | 主要用途 |
|---|---|---|---|
| 检测框 + 5 点 | 4 + 10 | 二维，稀疏 | 对齐、裁剪、身份嵌入（CSIM） |
| 68 点 / 478 点关键点 | 136 / 约 1400 | 二维（478 点带深度） | 拟合三维模型、嘴部掩码、中间表示、LMD |
| 3DMM 系数 | 身份 80–199，表情约 64 | 线性，姿态在模型外 | 三维重建、表情提取、SadTalker 类两阶段方法 |
| FLAME 参数 | 形状 300、表情 100、姿态 15 | 线性形变 + 关节 LBS | 三维说话人、DECA / EMOCA、高斯头像 |
| ARKit blendshape | 52，取值 $$[0,1]$$ | 线性，语义化，不正交 | 游戏引擎、三维虚拟形象、面部追踪 |
| SMPL / SMPL-X 参数 | 形状 10、姿态 72（SMPL） | 线性形变 + 关节 LBS | 三维人体重建、全身动作 |
| 二维骨架 | 18 / 25 / 133 点 | 二维，像素对齐 | 姿态驱动视频生成的条件 |

几个贯穿全文的结论：

1. **低维线性模型 + 高斯先验**是所有参数化模型的共同骨架。基来自 PCA，先验的方差就是特征值；从稀疏观测拟合系数时，MAP 自然给出按特征值加权的岭回归，正则权重的合理值是观测噪声方差。
2. **刚体运动交给关节，非刚性形变交给 blendshape**。下颌、脖子、眼球、四肢都是绕轴转的刚体，线性插值会走弦而不是弧；FLAME 和 SMPL 用 LBS 加姿态修正处理它们。
3. **二维几何信号便宜而稳健**。检测、关键点和骨架是数据管线和条件生成的通用接口；三维模型更可控，但拟合本身就是一个容易出错的环节。
4. **技术脉络是“表示越来越隐式”的过程**：从显式的关键点和 3DMM 系数，到网络学出的隐式关键点，再到完全由扩散模型内部处理；但显式表示在数据、条件和评测里一直在用。

## 12. 自检

1. 人脸对齐为什么用相似变换而不是仿射变换？5 个点的对齐问题有几个未知数、几个方程？
2. 在式 (2) 中，如果中心化后的点积和 $$a$$ 为 0、叉积和 $$b > 0$$，旋转角是多少？为什么 Umeyama 的 SVD 解需要一个 $$\mathrm{diag}(1, \det(UV^\top))$$？
3. 用 200 个人脸扫描做 PCA，最多能得到多少个非零主成分？为什么？
4. 证明 PCA 系数 $$\alpha = U^\top(S - \bar S)$$ 的协方差是 $$\mathrm{diag}(\sigma_i^2)$$。这和 3DMM 的高斯先验有什么关系？
5. 写出关键点拟合的 MAP 目标，并说明正则权重 $$\lambda$$ 为什么等于关键点噪声方差 $$\sigma_n^2$$。$$\lambda\to0$$ 和 $$\lambda\to\infty$$ 分别会怎样？
6. 拟合出的关键点残差明显小于检测噪声的水平，说明了什么？
7. FLAME 的姿态向量为什么是 15 维？姿态修正为什么是 36 维？
8. 下巴顶点离下颌关节 10 cm，张嘴 30°。用 blendshape 线性插值时，半张嘴的下巴比关节旋转内缩多少？
9. ARKit blendshape 和 FLAME 的表情系数有哪些区别？把 FLAME 表情转换成 ARKit 权重时要注意什么？
10. SMPLify 为什么要用 Geman–McClure 鲁棒核？残差为 0、10 px、100 px 时（$$\sigma = 10$$ px），梯度权重各是多少？
11. 姿态驱动的视频生成为什么常用二维骨架图而不是 SMPL 参数？二维骨架的主要缺点是什么？
12. Wav2Lip 的同步判别器为什么在训练生成器时保持冻结？
13. CSIM 是怎样计算的？为什么它比像素级的误差更适合衡量身份？

<details markdown="1">
<summary>参考答案</summary>

1. 相似变换只有缩放、旋转、平移，保持形状；仿射变换多出剪切和非均匀缩放，会把脸拉歪，而且会把检测噪声吸收成形变。相似变换有 4 个未知数（$$s$$、$$\theta$$、$$t_x$$、$$t_y$$），5 个点给出 10 个方程，用最小二乘求解。
2. $$\theta = \operatorname{atan2}(b, 0) = 90°$$。不加修正时 $$R = UV^\top$$ 可能是行列式为 $$-1$$ 的反射；在 $$\det R = 1$$ 的约束下，最优解是把最小奇异值对应的维度翻过来，否则左右颠倒或点集退化时会得到镜像的结果。
3. 最多 199 个。中心化后的 200 行数据满足“各行之和为零”，秩最多是 199，所以协方差最多有 199 个非零特征值。
4. $$\mathrm{Cov}(\alpha) = U^\top\,\mathbb E[(S-\bar S)(S-\bar S)^\top]\,U = U^\top C U$$，而 $$C = U_{\text{full}}\Lambda_{\text{full}}U_{\text{full}}^\top$$，$$U^\top U_{\text{full}} = [I_k\ 0]$$，所以等于 $$\mathrm{diag}(\sigma_1^2,\dots,\sigma_k^2)$$。PCA 只保证不相关；3DMM 再假设人脸分布是高斯，于是各系数独立且 $$\alpha_i\sim\mathcal N(0,\sigma_i^2)$$，这就是式 (5) 的先验。
5. $$\min_\alpha \lVert q - b_0 - A\alpha\rVert^2 + \lambda\,\alpha^\top\Lambda^{-1}\alpha$$。它来自 $$-\log$$ 后验：似然项带系数 $$1/(2\sigma_n^2)$$，先验项带系数 $$1/2$$，两边乘以 $$2\sigma_n^2$$ 就得到 $$\lambda = \sigma_n^2$$。$$\lambda\to0$$ 退化为最小二乘，会拟合噪声并在看不清的方向上发散；$$\lambda\to\infty$$ 时系数趋于 0，结果是平均脸。
6. 说明在拟合噪声（过拟合）：模型用形状变化“解释”了检测误差。合成实验里 $$\lambda = 10^{-3}$$ 时残差 0.74 px，远小于噪声水平约 2.1 px，三维误差是最优时的三倍多。
7. 4 个关节（颈、下颌、两只眼球）加一个全局旋转，每个 3 维轴角，共 $$3\times4 + 3 = 15$$。姿态修正用 4 个非根关节的旋转矩阵元素（减去静止姿态的值），每个 9 个，共 $$4\times9 = 36$$。
8. 半张嘴时弦的中点到关节的距离是 $$\rho\cos\frac\varphi2 = 10\cos15°$$，内缩 $$10\times(1-\cos15°) \approx 0.341$$ cm，即 3.41 mm。
9. ARKit 系数有名字、在 $$[0,1]$$ 之间、彼此不正交，是按动作含义人工定义的；FLAME 表情系数来自 PCA，正交、无界、单个系数没有明确含义，用高斯先验约束。转换是带边界约束的最小二乘，会丢失 52 个形状表达不了的细节；另外 ARKit 的张嘴和眼球转动是 blendshape，FLAME 里是关节旋转，要从姿态参数换算。
10. 二维检测常有离谱的离群点，平方误差会让它们主导梯度、把整个人拉歪；鲁棒核的值有上界 $$\sigma^2$$。权重 $$\sigma^4/(\sigma^2+u)^2$$：残差 0 时为 1；10 px 时 $$10^4/200^2 = 0.25$$；100 px 时 $$10^4/10100^2 \approx 9.8\times10^{-5}$$。
11. 骨架图和目标帧像素对齐，容易注入网络；对任何视频跑姿态估计就能得到训练对；二维检测比三维拟合稳健；骨架几乎不带外观信息。缺点是丢失深度，手心手背、手指前后遮挡无法表达，所以对手部要求高时改用 MANO / SMPL-X 渲染的法线或深度图。
12. 如果和生成器一起训练，判别器会从生成图像的伪影里找捷径，不再真正判断音画是否同步；冻结一个在真实数据上预训练好的“专家”，同步损失就始终有意义。
13. 用 5 点把参考脸和生成脸都对齐到 $$112\times112$$，用 ArcFace 提取嵌入，算余弦相似度，对视频逐帧平均。人脸识别网络被训练成对表情、姿态、光照不敏感而对身份敏感，像素误差则会因为表情和姿态的正常变化而变大。

</details>

## 13. 要点回顾

- 说话人视频要同时满足身份保持、口型同步、头动与表情、真实感和实时五个相互牵制的要求；二维路线真实感上限高，三维路线可控、几何一致。
- 人脸检测输出框、置信度和 5 个点；68 点方案是学术界通用的二维关键点格式，MediaPipe 输出 478 个带深度的点。
- 二维相似变换的最小二乘解：先让重心对齐，再用点积和 $$a$$ 与叉积和 $$b$$ 得到 $$\theta = \operatorname{atan2}(b, a)$$、$$s = \sqrt{a^2+b^2}/\sum\lVert\tilde x\rVert^2$$；一般维度用 Umeyama 的 SVD 解并防镜像。
- 视频裁剪要对变换参数做时间平滑，否则检测抖动会变成画面抖动，并被模型学成头动。
- 3DMM：稠密对应的网格展平成向量，形状 = 平均 + 身份基 × $$\alpha$$ + 表情基 × $$\beta$$；基来自 PCA，系数的方差等于特征值，先验是 $$\alpha_i\sim\mathcal N(0,\sigma_i^2)$$。
- 关键点拟合的 MAP 解是 $$\alpha^* = (A^\top A + \lambda\Lambda^{-1})^{-1}A^\top(q-b_0)$$，$$\lambda = \sigma_n^2$$；正则只在数据看不清的方向上让先验接管。
- FLAME：5023 个顶点，形状 300、表情 100 维，颈、下颌、双眼 4 个关节加全局旋转（$$\theta\in\mathbb R^{15}$$），36 维姿态修正，用 LBS 摆姿态；表情在模板空间相加，所以能跨身份迁移。
- 张嘴是关节旋转：下巴走圆弧，blendshape 走弦，半张嘴时内缩 $$\rho(1-\cos\frac\varphi2)$$，外推时跑出圆外。
- ARKit 的 52 个 blendshape 是语义化、不正交、取值 $$[0,1]$$ 的；PCA 表情基正交、无界、没有语义。
- SMPLify 用重投影项加姿态、关节角、穿插和形状先验拟合 SMPL，Geman–McClure 核压制离群关节；SMPL-X 合并了 SMPL、FLAME 和 MANO。
- 姿态驱动的视频模型用像素对齐的二维骨架图（OpenPose 18 / 25 点、DWPose 133 点），因为它便宜、稳健、容易注入。
- 技术脉络：Wav2Lip 的冻结同步专家 → 关键点 / 3DMM / 隐式关键点的两阶段方法 → NeRF / 3DGS 个人头像 → 端到端扩散 → 实时流式。
- 评测至少要同时看 LSE-D / LSE-C（口型）、CSIM（身份）、FID / FVD（画质）和运动统计量。
- 易错点：两处的 $$\beta$$ 含义不同（3DMM 是表情，FLAME / SMPL 是形状）；PCA 基是否已乘过 $$\sigma_i$$ 要先确认；关键点残差低于噪声水平是过拟合而不是拟合得好；68 点的轮廓点不是固定的解剖点；弱透视下尺度和脸的大小、偏航和纵深各有歧义；CSIM 的对齐方式要和评测脚本一致。
