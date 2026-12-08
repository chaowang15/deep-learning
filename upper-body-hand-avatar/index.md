---
date: 2026-12-02 15:40:00 -0800
updated: 2026-12-08 14:30:00 -0800
tags: [Diffusion, Flow Matching, VAE, Control, Fine-tuning, "Video & Avatar"]
keywords: >-
  half-body avatar, co-speech gesture generation, audio-driven hand gesture, one-to-many mapping, mean gesture collapse, EchoMimicV2, EchoMimicV3, EchoMimicV3-Flash, OmniHuman-1, CyberHost, FantasyTalking, HunyuanVideo-Avatar, Wan2.2-S2V, Wan-S2V, EMO2, GestureLSM, latent shortcut, MeanFlow, EMAGE, BEAT2, HoloGest, DIDiffGes, Democratizing Co-Speech Gesture, CSG-405, DWPose, HaMeR, MANO, SMPL-X, pose-conditioned video generation, hand region weighted loss, 8x VAE compression, hand self-occlusion, personal gesture style, speaker-specific fine-tuning, consumer 16GB GPU
summary: >-
  实时数字人系列第 4 篇：从头像扩展到半身与手部动作，并且让手势贴近本人习惯。先讲为什么难度是跃迁而不是线性增加：手的自由度、自遮挡、8× VAE 压缩下手掌只剩几个 latent 格子；再讲“一音多动”的本质——同一句话嘴型基本唯一，手势却可以完全不同，直接 MSE 回归必然得到“平均手势”（条件均值，手算幅值只有真实手势的 62%）。然后拆解两条路线：端到端音频驱动半身视频扩散（EchoMimicV2/V3、CyberHost、OmniHuman-1、FantasyTalking、HunyuanVideo-Avatar、Wan2.2-S2V）和两阶段解耦（GestureLSM、EMAGE、HoloGest、DIDiffGes、EMO2、Democratizing-CSG 的音频到手势骨架 + DWPose / HaMeR 条件视频生成），对比延迟、手部稳定性和个人手势习惯迁移。再给出手部区域加权损失、置信度过滤、速度平滑与防瞬移，以及特定说话人半身视频的取景、DWPose 标注、渐进微调和消费级 16GB GPU / 服务器训练卡分工。附一个 CPU 几秒跑完的玩具实验：MSE 坍缩、流匹配多模态采样、个人微调后的模式分布迁移，以及 8× 压缩下手指分辨率的量化。
layout: note
title: "从头像到半身与手部动作：Co-Speech Gesture、手部稳定性与个人肢体习惯"
description: "From talking heads to half-body avatars with hands: why hands are a jump in difficulty (DoF, self-occlusion, 8x VAE compression), the one-to-many nature of co-speech gestures and mean-gesture collapse, end-to-end audio-driven half-body video diffusion (EchoMimicV2/V3, CyberHost, OmniHuman-1, Wan-S2V) vs two-stage audio-to-gesture + pose-conditioned video (GestureLSM, EMAGE, EMO2, CSG-405, DWPose, HaMeR), hand stability engineering, personal gesture habit fine-tuning, plus a CPU toy experiment."
---

<style>
.uba{margin:1.6em 0}
.uba svg{width:100%;height:auto;display:block}
.uba img{width:100%;height:auto;display:block}
.uba figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.uba svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
.uba svg .sm{font-size:11.5px;fill:#667085}
.uba svg .xs{font-size:10.5px;fill:#667085}
.uba svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#667085}
.uba svg .lbl{font-size:13px;font-weight:600}
.uba svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.uba svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.uba svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.uba svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.uba svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.uba svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.uba svg .red{fill:#f9e4e1;stroke:#b3402f;stroke-width:1.5}
.uba svg .dash{stroke-dasharray:5 4}
.uba svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.uba svg .arr.a{stroke:#2f5d8a} .uba svg .arr.w{stroke:#b5651d} .uba svg .arr.g{stroke:#3f7a4f} .uba svg .arr.v{stroke:#6a4c93} .uba svg .arr.r{stroke:#b3402f}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="uh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="uh-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="uh-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="uh-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="uh-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="uh-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b3402f" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 从头像到半身与手部动作：Co-Speech Gesture、手部稳定性与个人肢体习惯

[音频驱动口型篇](/deep-learning/audio-driven-lipsync/)解决了“嘴怎么跟着声音动”，[开源实时数字人架构篇](/deep-learning/realtime-avatar-open-arch/)解决了“怎样在 16GB 显卡上无限长、低延迟地生成一张脸”。但一个只有头和肩膀的数字人，说话时双手永远藏在画面外，很快就显得呆板。自然的下一步是把画面拉到腰部以上，让数字人**会用手**，而且最好是**像本人那样用手**：有人爱摊手，有人爱指点，有人说到重点时会抬起右手食指。

这一步看起来只是“把取景框拉大一点”，实际上是一次跃迁。手有二十几个自由度、经常遮挡自己和脸、在画面里只占一两百分之一的面积，而 8× 压缩的 VAE（见 [LDM 篇第 6 节](/deep-learning/latent-diffusion/#6-压缩倍数-f-怎么选)，见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）会把它压成几个 latent 格子。更根本的是，嘴型由声音基本唯一决定，手势却不是：同一句话可以配完全不同的手势，直接回归会得到“双手垂在胸前微微晃动”的平均手势。

本文是实时数字人系列的第 4 篇：先讲清这两类困难，再拆解两条主流路线——端到端的音频驱动半身视频扩散，和“音频 → 手势骨架 → 姿态条件视频”的两阶段解耦——对比它们的延迟、手部稳定性和**个人手势习惯的可迁移性**，最后落到特定说话人半身视频的采集、标注和微调。

## 参考资料

本文主要参考 EchoMimicV2 [[1]](#ref-1)、EchoMimicV3 [[2]](#ref-2)、OmniHuman-1 [[3]](#ref-3)、CyberHost [[4]](#ref-4) 和 Wan-S2V [[5]](#ref-5) 这几个端到端半身视频模型，GestureLSM [[6]](#ref-6)、EMAGE [[7]](#ref-7)、EMO2 [[8]](#ref-8) 和 Democratizing-CSG [[9]](#ref-9) 这几个两阶段路线的工作，以及 DWPose [[10]](#ref-10) 和 HaMeR [[11]](#ref-11) 两个姿态先验；正文中用 [n] 标注具体出处。凡是来自论文或官方仓库页面的数字和结论都标了出处；凡是我自己手算或估算的会写“手算”或“估算”；没有核实到的（例如某个模型是否开放权重、没有公开数字的延迟）明确写“未核实”，不当作结论。

- <a id="ref-1"></a>**[1] EchoMimicV2**：Rang Meng, Xingyu Zhang, Yuming Li, Chenguang Ma. *EchoMimicV2: Towards Striking, Simplified, and Semi-Body Human Animation*. 2024. [arXiv:2411.10061](https://arxiv.org/abs/2411.10061)，[代码](https://github.com/antgroup/echomimic_v2)。Audio-Pose Dynamic Harmonization、Phase-specific Denoising Loss、Head Partial Attention；明确承认需要预先给定的手部姿态序列。
- <a id="ref-2"></a>**[2] EchoMimicV3**：Rang Meng 等. *EchoMimicV3: 1.3B Parameters are All You Need for Unified Multi-Modal and Multi-Task Human Animation*. AAAI 2026. [arXiv:2507.03905](https://arxiv.org/abs/2507.03905)，[代码](https://github.com/antgroup/echomimic_v3)。基于 Wan2.1-Fun 1.3B，Soup-of-Tasks / Soup-of-Modals；仓库的 Flash 版本 8 步、12GB 显存、最高 768×768。
- <a id="ref-3"></a>**[3] OmniHuman-1**：Gaojie Lin, Jianwen Jiang, Jiaqi Yang, Zerong Zheng, Chao Liang. *OmniHuman-1: Rethinking the Scaling-Up of One-Stage Conditioned Human Animation Models*. 2025. [arXiv:2502.01061](https://arxiv.org/abs/2502.01061)。omni-conditions 混合训练：文本、音频、姿态三种条件，条件越强训练占比越低。
- <a id="ref-4"></a>**[4] CyberHost**：Gaojie Lin 等. *CyberHost: A One-stage Diffusion Framework for Audio-driven Talking Body Generation*. ICLR 2025. [arXiv:2409.01876](https://arxiv.org/abs/2409.01876)。Region Attention Module、hand clarity score，专门处理半身生成里手的完整性。
- <a id="ref-5"></a>**[5] Wan-S2V**：HumanAIGC Team (Tongyi Lab). *Wan-S2V: Audio-Driven Cinematic Video Generation*. 2025. [arXiv:2508.18621](https://arxiv.org/abs/2508.18621)，[权重](https://huggingface.co/Wan-AI/Wan2.2-S2V-14B)。14B；论文的手部指标 HKC / HKV 和对 EMO2 的讨论在本文第 7 节用到。
- <a id="ref-6"></a>**[6] GestureLSM**：Pinxin Liu, Luchuan Song, Junhua Huang, Haiyang Liu, Chenliang Xu. *GestureLSM: Latent Shortcut based Co-Speech Gesture Generation with Spatial-Temporal Modeling*. ICCV 2025. [arXiv:2501.18898](https://arxiv.org/abs/2501.18898)，[代码](https://github.com/andypinxinliu/GestureLSM)。RVQ-VAE 分身体区域离散化、流匹配 + latent shortcut；仓库提供 20 步扩散、2–4 步 shortcut-reflow、1 步 MeanFlow 三种配置。
- <a id="ref-7"></a>**[7] EMAGE**：Haiyang Liu 等. *EMAGE: Towards Unified Holistic Co-Speech Gesture Generation via Expressive Masked Audio Gesture Modeling*. CVPR 2024. [arXiv:2401.00374](https://arxiv.org/abs/2401.00374)。BEAT2 数据集（SMPL-X + FLAME），四个 VQ-VAE。
- <a id="ref-8"></a>**[8] EMO2**：Linrui Tian 等. *EMO2: End-Effector Guided Audio-Driven Avatar Video Generation*. 2025. [arXiv:2501.10687](https://arxiv.org/abs/2501.10687)。两阶段：音频到 MANO 手部姿态，再由手部姿态驱动视频生成。
- <a id="ref-9"></a>**[9] Democratizing-CSG**：Xu Yang, Shaoli Huang, Shenbo Xie, Xuelin Chen, Yifei Liu, Changxing Ding. *Democratizing High-Fidelity Co-Speech Gesture Video Generation*. 2025. [arXiv:2507.06812](https://arxiv.org/abs/2507.06812)，[项目页](https://mpi-lab.github.io/Democratizing-CSG/)。音频到 2D 骨架的扩散模型 + 现成人体视频模型；公开数据集 CSG-405。
- <a id="ref-10"></a>**[10] DWPose**：Zhendong Yang, Ailing Zeng, Chun Yuan, Yu Li. *Effective Whole-body Pose Estimation with Two-stages Distillation*. ICCVW 2023. [arXiv:2307.15880](https://arxiv.org/abs/2307.15880)。133 点全身 2D 关键点，含手部。
- <a id="ref-11"></a>**[11] HaMeR**：Georgios Pavlakos 等. *Reconstructing Hands in 3D with Transformers*. CVPR 2024. [arXiv:2312.05251](https://arxiv.org/abs/2312.05251)。从单张图回归 MANO 手部参数（pose 48 维、shape 10 维、778 个顶点、21 个关节点）。
- <a id="ref-12"></a>**[12] HoloGest 和 DIDiffGes**：Yongkang Cheng 等. *HoloGest: Decoupled Diffusion and Motion Priors for Generating Holisticly Expressive Co-speech Gestures*. 2025. [arXiv:2503.13229](https://arxiv.org/abs/2503.13229)；*DIDiffGes: Decoupled Semi-Implicit Diffusion Models for Real-time Gesture Generation from Speech*. 2025. [arXiv:2503.17059](https://arxiv.org/abs/2503.17059)。前者用运动先验稳定全局运动和手指，后者用 GAN 支持大步长采样，10 步生成。
- <a id="ref-13"></a>**[13] FantasyTalking 和 HunyuanVideo-Avatar**：Mengchao Wang 等. *FantasyTalking*. 2025. [arXiv:2504.04842](https://arxiv.org/abs/2504.04842)；Tencent Hunyuan. *HunyuanVideo-Avatar*. 2025. [arXiv:2505.20156](https://arxiv.org/abs/2505.20156)。前者用 clip 级对齐 + 运动强度调制，后者用字符图像注入、情绪模块和人脸感知音频适配器。
- <a id="ref-14"></a>**[14] Wan**：Team Wan. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)。VAE 空间 8× 压缩，DiT 再做 2×2 patchify（这两个数字也是本系列[开源实时数字人架构篇](/deep-learning/realtime-avatar-open-arch/#2-符号约定)的约定）。
- <a id="ref-15"></a>**[15] Trimodal Context**：Youngwoo Yoon 等. *Speech Gesture Generation from the Trimodal Context of Text, Audio, and Speaker Identity*. ACM TOG 2020. 在 GestureLSM 的参考文献里出现；标题说明手势模型早就把“说话人身份”作为条件，这是个人风格的最早入口之一。
- <a id="ref-16"></a>**[16] 流匹配与 Shortcut**：Yaron Lipman 等. *Flow Matching for Generative Modeling*. ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)；Kevin Frans 等. *One Step Diffusion via Shortcut Models*. 2024. [arXiv:2410.12557](https://arxiv.org/abs/2410.12557)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景 | 头像到半身为什么是跃迁；一音多动；两条路线的 pipeline |
| [2](#2-符号约定) | 符号约定 | 手势序列、模式、条件均值、8× 压缩 |
| [3](#3-难度跃迁自由度遮挡与-8-压缩) | 难度跃迁：自由度、遮挡与 8× 压缩 | 133 点、自遮挡、手只占 1–2% 面积；手算手指分辨率 |
| [4](#4-一音多动为什么回归会得到平均手势) | 一音多动：为什么回归会得到平均手势 | MSE 的最优解是条件均值；流匹配采样；一步 Euler 等于均值 |
| [5](#5-路线-1端到端音频驱动半身视频扩散) | 路线 1：端到端音频驱动半身视频扩散 | EchoMimicV2/V3、CyberHost、OmniHuman-1、FantasyTalking、HunyuanVideo-Avatar、Wan2.2-S2V |
| [6](#6-路线-2两阶段解耦) | 路线 2：两阶段解耦 | GestureLSM、EMAGE、HoloGest、DIDiffGes、EMO2、CSG-405；DWPose / HaMeR 条件注入 |
| [7](#7-两条路线的对比) | 两条路线的对比 | 延迟、手部稳定性、个人习惯迁移 |
| [8](#8-手部稳定性的工程组件) | 手部稳定性的工程组件 | 手部加权损失、置信度过滤、速度平滑与防瞬移 |
| [9](#9-特定说话人半身视频采集标注与微调) | 特定说话人半身视频：采集、标注与微调 | 取景、DWPose 管线、渐进微调、消费级 16GB GPU 与服务器卡分工 |
| [10](#10-实验一音多动个人习惯与-8-压缩) | 实验：一音多动、个人习惯与 8× 压缩 | CPU 玩具实验，三种方法加个人微调 |
| [11–13](#11-总结) | 总结、自检、要点回顾 | |

### 前置知识

- **扩散与 Flow Matching**：从噪声出发沿速度场积分到数据，训练目标是回归速度。见 [Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)；第 4 节用它解决一音多动。
- **VAE 与压缩倍数**：视频 DiT（见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)）工作在 VAE 的 latent 里，空间压缩 $$f=8$$ 倍意味着 $$8\times 8$$ 个像素合成一个格子。见 [LDM 篇第 6 节](/deep-learning/latent-diffusion/#6-压缩倍数-f-怎么选)和[开源实时数字人架构篇第 8 节](/deep-learning/realtime-avatar-open-arch/#8-因果分块流式因果-3d-vae-与异步流水线)。
- **音频驱动的口型与对齐**：音频特征怎样对齐到 latent 帧、怎样注入 DiT。见[音频驱动口型篇](/deep-learning/audio-driven-lipsync/)；本文把“嘴”换成“手”，注入方式相同，难点不同。
- **骨骼、蒙皮与 SMPL**：关节层级、正向运动学和 SMPL 这类参数化人体。见[三维动画篇第 3 节](/deep-learning/3d-animation/#3-骨骼与层级)和[第 8 节](/deep-learning/3d-animation/#8-形变的其他来源)。第 6 节的 MANO、SMPL-X 是它们的手部和全身版本。
- **ControlNet 与条件注入**：把骨架图这类空间条件注入扩散模型。见 [ControlNet 篇第 4 节](/deep-learning/controlnet/#4-结构和公式)；第 6.3 节会用到。
- **LoRA**：低秩微调。见 [LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)；第 9 节的个人微调用到它。
- **流式数字人的整体架构**：块因果、滚动 KV Cache（见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)）、消费级 16GB GPU 与服务器卡的分工。见[开源实时数字人架构篇](/deep-learning/realtime-avatar-open-arch/)，尤其是第 4 节和第 9 节；本文不重复这些内容。

## 1. 背景

本章先说头像到半身的难度为什么是跃迁，再讲一音多动这个本质困难，然后给出两条路线的整体 pipeline，最后说明读完应该知道什么、后面各章怎样展开。

### 1.1 头像到半身：不是“画面大一点”

一个头像数字人要动的东西很少：嘴（受音频强约束）、眼睛、头的小幅转动。身体几乎是背景，错一点观众也难以察觉。

拉到半身以后，新增的东西至少有三类：

1. **运动链**：肩、肘、腕、手指是一条串联的链条，手腕的位置是前面所有关节累积的结果（正向运动学，见[三维动画篇第 3.3 节](/deep-learning/3d-animation/#33-正向运动学)）。肘部转几度，手在画面里就可能移动几十个像素。
2. **自遮挡与遮挡脸**：手会遮住脸、双手会交叉、手指会互相遮挡。头像里“脸永远是干净的”这个前提不再成立。
3. **小而精细的结构**：手在半身画面里只占 1–2% 的面积（第 3.3 节手算），却是观众一眼就能挑出毛病的地方——六根手指、手指融成一团、手一帧一个样。

所以难度不是“头像的 1.5 倍”。头像里模型靠“把参考图复制过去再动一动嘴”就能得到好结果；半身里模型必须真的**创造**参考图里不存在的东西——手可能在参考图里根本没出现，或者在新的姿态下需要完全不同的手指形状。

### 1.2 一音多动：同一句话，手势可以完全不同

嘴型与声音的关系几乎是确定的：发 /b/ 嘴唇必须闭合，发 /a/ 嘴必须张开（见[音频驱动口型篇第 1 节](/deep-learning/audio-driven-lipsync/#1-背景)）。给定音频，嘴型的“正确答案”基本只有一个，所以回归一个确定的输出是合理的。

手势不一样。说“这一点非常重要”时，有人抬起右手食指，有人双手向前摊开，有人只是点点头。三种都对。声音只决定了**什么时候出现重音、动作有多大**，没有决定**做哪一种动作**。这叫一音多动（one-to-many）：同一个条件对应一个分布，而不是一个点。

用最朴素的办法——训练一个网络，输入音频，输出手势，用 MSE 损失——会发生什么？损失最小的输出是所有合理手势的**平均**：左手抬一半、右手摊一半，幅度只有真实手势的一小半。在视频里表现为双手垂在胸前微微晃动，像一个没睡醒的人。第 4 节会证明这一点，第 10 节会用玩具实验把它画出来。

### 1.3 两条路线：把手势藏在视频模型里，还是单独生成

<figure class="uba">
<svg viewBox="0 0 780 330" role="img" aria-label="两条路线总览">
 <text x="20" y="22" class="lbl">路线 1：端到端音频驱动半身视频扩散</text>
 <rect x="20" y="36" width="90" height="44" class="io"/><text x="65" y="63" text-anchor="middle">音频</text>
 <rect x="20" y="92" width="90" height="44" class="io"/><text x="65" y="119" text-anchor="middle">参考图</text>
 <rect x="170" y="52" width="250" height="68" class="blue"/><text x="295" y="82" text-anchor="middle" class="lbl">视频 DiT（音频同时耦合到脸和身体）</text><text x="295" y="102" text-anchor="middle" class="sm">手势、嘴型、身体一起从噪声生成</text>
 <rect x="480" y="52" width="110" height="68" class="box"/><text x="535" y="82" text-anchor="middle">VAE 解码</text><text x="535" y="102" text-anchor="middle" class="sm">8× 压缩的代价</text>
 <rect x="650" y="52" width="110" height="68" class="io"/><text x="705" y="92" text-anchor="middle">半身视频</text>
 <path d="M110 58 L170 76" class="arr" marker-end="url(#uh)"/><path d="M110 114 L170 100" class="arr" marker-end="url(#uh)"/>
 <path d="M420 86 L480 86" class="arr" marker-end="url(#uh)"/><path d="M590 86 L650 86" class="arr" marker-end="url(#uh)"/>
 <rect x="170" y="130" width="250" height="26" class="red dash"/><text x="295" y="148" text-anchor="middle" class="sm">一音多动被“隐式”吸收：靠扩散采样 + 数据规模</text>

 <text x="20" y="196" class="lbl">路线 2：两阶段解耦（音频 → 手势骨架 → 姿态条件视频）</text>
 <rect x="20" y="212" width="90" height="44" class="io"/><text x="65" y="239" text-anchor="middle">音频</text>
 <rect x="150" y="206" width="170" height="56" class="green"/><text x="235" y="230" text-anchor="middle" class="lbl">手势生成模型</text><text x="235" y="249" text-anchor="middle" class="sm">流匹配 / 扩散 / VQ，少步</text>
 <rect x="360" y="206" width="110" height="56" class="warm"/><text x="415" y="230" text-anchor="middle" class="lbl">姿态序列</text><text x="415" y="249" text-anchor="middle" class="sm">DWPose 2D / MANO</text>
 <rect x="510" y="206" width="140" height="56" class="blue"/><text x="580" y="230" text-anchor="middle" class="lbl">姿态条件视频模型</text><text x="580" y="249" text-anchor="middle" class="sm">+ 参考图 + 音频(嘴)</text>
 <rect x="680" y="206" width="80" height="56" class="io"/><text x="720" y="238" text-anchor="middle">视频</text>
 <path d="M110 234 L150 234" class="arr" marker-end="url(#uh)"/><path d="M320 234 L360 234" class="arr g" marker-end="url(#uh-g)"/><path d="M470 234 L510 234" class="arr w" marker-end="url(#uh-w)"/><path d="M650 234 L680 234" class="arr" marker-end="url(#uh)"/>
 <rect x="150" y="276" width="170" height="26" class="green dash"/><text x="235" y="294" text-anchor="middle" class="sm">一音多动在这里解决（概率模型）</text>
 <rect x="360" y="276" width="290" height="26" class="warm dash"/><text x="505" y="294" text-anchor="middle" class="sm">手的结构由骨架 / 网格先验给定，视频模型只“着色”</text>
 <path d="M235 302 L235 316 L720 316 L720 262" class="arr v dash" fill="none"/><text x="470" y="326" text-anchor="middle" class="xs">个人习惯只需微调左边这个小模型</text>
</svg>
<figcaption>图 1　两条路线的整体 pipeline。路线 1 把一音多动和手部结构都交给一个大视频模型；路线 2 把它们拆开：概率手势模型解决“做哪一种动作”，姿态先验解决“手长什么样”，视频模型只负责把姿态画成像素。</figcaption>
</figure>

**路线 1（端到端）**：音频直接进视频 DiT，让它同时生成脸、手和身体。训练流程简单，推理一步到位，但一音多动、手部结构、8× 压缩下的细节都要由同一个大模型“隐式”解决，出错时很难定位。EchoMimicV2、OmniHuman-1、Wan-S2V 属于这一类。

**路线 2（两阶段）**：先用一个小而快的概率模型把音频变成手势骨架序列，再把骨架当条件喂给视频模型。一音多动在第一阶段显式解决，手的结构由骨架或 3D 手部网格先验约束，视频模型的任务简化成“把姿态画成像素”。EMO2 和 Democratizing-CSG 属于这一类。个人手势习惯只需要微调第一阶段那个小模型，这是本文最想强调的结论。

### 1.4 读完应该知道什么

读完本文应该能回答：

- 为什么手比脸难，难在哪三处；8× 压缩下多大的手会糊掉（第 3 节手算）。
- 为什么 MSE 回归一定得到平均手势，为什么单步 Euler 的流模型也是平均手势（第 4 节）。
- EchoMimicV2/V3、OmniHuman-1、CyberHost、Wan-S2V 各自用什么办法处理半身和手（第 5 节），GestureLSM、EMO2、CSG-405 怎样把手势拆成独立的一阶段（第 6 节）。
- 两条路线在延迟、手部稳定性和个人习惯迁移上的差别（第 7 节）。
- 手部加权损失、置信度过滤、防瞬移怎么写（第 8 节），录制半身视频该怎么取景、标注、微调（第 9 节）。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$a$$ | 音频特征（重音时刻、响度、语义特征等） | | `(T_a, d_a)` |
| $$c$$ | 生成条件：音频（可加文本、说话人） | `c` | `(2,)`（玩具实验：重音时刻、强度） |
| $$x$$ | 手势序列：每帧每个关节的位置 | `x` | `(T, J, 2)` 或 `(T, J, 3)`；玩具实验 `(T, 2, 2)` 展平成 96 |
| $$T$$ | 手势序列帧数 | `T` | 标量（玩具实验 24） |
| $$J$$ | 关节点数；DWPose / COCO-WholeBody 为 133，单手 21 | | 标量 |
| $$m_k,\ \pi_k$$ | 第 $$k$$ 种手势模式的形状与出现概率（给定 $$c$$ 时） | `POP_OFFSET`、`POP_P` | $$m_k$$ 同 $$x$$ |
| $$\mu(c)$$ | 条件均值 $$\mathbb E[x\mid c]=\sum_k\pi_k m_k$$ | | 同 $$x$$ |
| $$x_0,\ x_1,\ t$$ | 流匹配的噪声端、数据端、插值时间；本文玩具实验取 $$x_t=(1-t)x_0+t x_1$$，$$t=0$$ 是噪声（与 Wan 的约定相反） | `t` | 标量 |
| $$v_\theta$$ | 流匹配的速度网络 | `flow` | 同 $$x$$ |
| $$z$$ | 手势 latent（RVQ-VAE 的 token、或玩具实验的 PCA 8 维） | `ZD=8` | `(ZD,)` |
| $$f$$ | VAE 空间压缩倍数，本文取 8 | `comp` | 标量 |
| $$s$$ | 手在输入画面里的宽度（像素） | `s_px` | 标量 |
| $$M_h$$ | 手部区域掩码（1 在手部，0 其他） | | `(H, W)` 或 latent 分辨率 |
| $$\lambda_h$$ | 手部区域损失的额外权重 | | 标量 |
| $$p_t^{(j)}$$ | 第 $$t$$ 帧第 $$j$$ 个关节的 2D 位置 | | `(2,)` |
| $$\kappa_t^{(j)}$$ | DWPose 给出的关键点置信度 | | $$[0,1]$$ |
| FGD | Fréchet Gesture Distance，手势分布距离，越低越好 | | |
| HKC / HKV | 手部关键点置信度 / 方差，Wan-S2V 表 1 用来衡量手是否清晰、动作是否丰富 | | |

## 3. 难度跃迁：自由度、遮挡与 8× 压缩

本章把第 1.1 节说的三个困难算出数字：自由度到底多了多少，遮挡发生在什么地方，8× 压缩把手变成了什么。

### 3.1 自由度

- **头像**：嘴的运动可以用几十个混合形状（blend shape，见[三维动画篇第 8 节](/deep-learning/3d-animation/#8-形变的其他来源)）描述，头部再加 3 个旋转。
- **一只手**：HaMeR 采用的 MANO 模型 [[11]](#ref-11) 用 $$\theta\in\mathbb R^{48}$$（15 个关节各 3 个旋转，加整体旋转 3）加 $$\beta\in\mathbb R^{10}$$ 的形状参数，输出 778 个顶点和 21 个关节点。
- **一条手臂加手**：从肩到腕再加手指，要在 21 个手指关节点之外再加肩、肘、腕的运动链。人体上肢一般按 7 自由度建模（肩 3、肘 1–2、腕 2–3，不同建模不同；这是通用常识，不是某篇论文的数字）。
- **DWPose 的 133 点** [[10]](#ref-10) 里，身体 17、脚 6、脸 68，两只手各 21 共 42，合计 $$17+6+68+42=133$$。仅手就占 42 个点，是整个全身骨架里点最密集、变化最快的部分。

自由度多本身不是问题，关键是**手势和音频的相关性弱**。EchoMimicV2 的论文在讨论手部时说得很直接：手部合成对最强的文生图模型也困难，而在音频驱动里问题被放大，因为音频和动作之间相关性弱 [[1]](#ref-1)。

### 3.2 自遮挡

头像里脸总在画面中央、没有东西挡它。半身里：

- 手经常经过脸前（托腮、挥手），遮挡的是模型最需要保持身份的区域；
- 双手交叉或十指相扣时，一只手的像素和另一只手混在一起，没有清晰的“这是哪根手指”；
- 手背朝向相机和手心朝向相机，外观完全不同，参考图里只有一面。

这对视频模型意味着：参考图给的是“手背”，生成时需要“手心”，模型必须凭先验想象。这是第 6 节引入 3D 手部网格（HaMeR / MANO）作为先验的动机之一。

### 3.3 8× 压缩下手变成几个格子：手算

视频 VAE 把每个 $$8\times 8$$ 像素压成一个 latent 格子，DiT 再做 $$2\times 2$$ patchify（见[ViT 和 CLIP 篇第 3.2 节](/deep-learning/vit-clip/#32-patch-embedding)），所以一个 token 对应 $$16\times 16$$ 像素（Wan 的约定 [[14]](#ref-14)，也是本系列[架构篇](/deep-learning/realtime-avatar-open-arch/#2-符号约定)的约定）。

**手在画面里有多大？** 估算：半身取景覆盖大约 1 米高的内容，输入 $$512\times 512$$，则约 5 像素/厘米；成年人手宽约 9 cm、长约 18 cm，对应约 $$45\times 90$$ 像素。面积占比为

<span id="eq-1"></span>

$$
\frac{45\times 90}{512\times 512}\approx 1.5\%\quad\text{（单手）} \tag{1}
$$

这是量级估算（取景、体型不同会差一倍）。换成 latent：手宽约 $$45/8\approx 5.6$$ 格，长约 11 格，总共 60 个格子左右；经过 $$2\times 2$$ patchify，只有约 15 个 token。作为对比，一个占画面一半以上的头像脸在同样分辨率下有上千个格子。

**手指能不能分辨？** 把五根手指的宽度和指缝都取成手宽的 $$1/9$$（5 根手指加 4 条缝，共 9 份），则“手指到手指”的空间周期是 $$P = 2s/9$$（$$s$$ 为手宽像素）。由**奈奎斯特–香农采样定理**（要无混叠地分辨周期为 $$P$$ 的空间条纹，离散网格的步长 $$f$$ 必须满足 $$f \le P/2$$，即一个周期至少占 2 个格子）：

<span id="eq-2"></span>

$$
\frac{2s}{9}\ \ge\ 2f=16\quad\Longrightarrow\quad s\ \ge\ 72\ \text{px} \tag{2}
$$

代入式 (1) 里估算的 45 像素：周期 $$2\times45/9=10$$ 像素，只有 1.25 个格子，**低于奈奎斯特极限**，手指在 latent 里已经混成一团。要让五根手指稳定可分，手宽至少 72 像素，实际上考虑格子与手的相位关系，第 10 节的实验里要到约 96 像素才稳定（见图 3(f)）。

这解释了几个常见现象：六指或四指（模型不再能“数”手指）、手指融成一团、手每帧形状都变（latent 里的手指信息很弱，每一帧采样的噪声会改变它）。注意这是一个**面积平均的玩具代理**：真实 VAE 有 16 个通道，可以在一个格子里编码亚格子信息，所以实际情况比式 (2) 的极限略好，但趋势一致，EchoMimicV2 自己的 Figure 6 也展示了参考图里手畸形或没有手时的修复能力 [[1]](#ref-1)。

提高分辨率可以缓解：EchoMimicV3-Flash 支持到 768×768 [[2]](#ref-2)，手宽同比放大到约 68 像素，接近但仍在极限之下。更高分辨率直接让算力按 token 数平方增长（见[架构篇第 4.2 节](/deep-learning/realtime-avatar-open-arch/#42-一块的算力与显存手算)），所以第 8 节的工程组件是更经济的办法。

## 4. 一音多动：为什么回归会得到平均手势

本章把第 1.2 节的直觉变成两个明确的结论：MSE 的最优解是条件均值；带噪声起点的流匹配模型在少步（一步）极限下会退化成同样的均值。

### 4.1 MSE 的最优解是条件均值

设给定条件 $$c$$ 时，手势 $$x$$ 的真实分布是 $$K$$ 种模式的混合：以概率 $$\pi_k$$ 取形状 $$m_k$$。训练一个确定性网络 $$f(c)$$，最小化 $$\mathbb E\|x-f(c)\|^2$$。对每个固定的 $$c$$，令 $$\mu = \mathbb E[x \mid c] = \sum_k \pi_k m_k$$，在范数里加减 $$\mu$$ 展开：

<span id="eq-3"></span>

$$
\begin{aligned}
\mathbb E\|x-f\|^2
&= \mathbb E\big\|(x-\mu) + (\mu-f)\big\|^2 \\
&= \mathbb E\|x-\mu\|^2 + 2\,\underbrace{\mathbb E[x-\mu]^\top}_{0}(\mu-f) + \|\mu-f\|^2 \\
&= \mathbb E\|x-\mu\|^2 + \|\mu-f\|^2.
\end{aligned}
\tag{3}
$$

交叉项为零是因为 $$\mathbb E[x-\mu]=0$$。第一项与 $$f$$ 无关，所以最优解是

<span id="eq-4"></span>

$$
f^*(c)=\mu(c)=\sum_k\pi_k m_k \tag{4}
$$

而不可约的剩余误差是模式之间的方差 $$\sum_k\pi_k\|m_k-\mu\|^2$$。这个剩余误差越大，说明“正确答案”越分散，平均手势越离谱。

**手算：玩具实验里的数字。** 第 10 节的实验里，重音峰值处的左右手腕位移向量（左手 $$xy$$、右手 $$xy$$）三种模式分别是：

- A（左手抬起）：$$m_A=(-0.15,\ 1.10,\ 0,\ 0)$$，范数 $$1.110$$，概率 $$0.4$$；
- B（右手摊开）：$$m_B=(0,\ 0,\ 0.70,\ 0.50)$$，范数 $$0.860$$，概率 $$0.4$$；
- C（双手靠向胸前）：$$m_C=(0.50,\ 0.30,\ -0.50,\ 0.30)$$，范数 $$0.825$$，概率 $$0.2$$。

条件均值：

$$
\mu=0.4m_A+0.4m_B+0.2m_C=(0.04,\ 0.50,\ 0.18,\ 0.26),\qquad \|\mu\|=\sqrt{0.3516}=0.593
$$

真实手势的平均幅值是 $$0.4\times1.110+0.4\times0.860+0.2\times0.825=0.953$$，所以平均手势的幅值只有真实手势的 $$0.593/0.953=62\%$$：左手抬到一半，右手向外摊一点，不是任何一种真实手势。不可约的剩余误差为 $$\sum\pi_k\|m_k\|^2-\|\mu\|^2=0.925-0.352=0.573$$，也就是说 MSE 训练到完美收敛，损失也降不到 0.573 以下，而网络输出的就是这个“半吊子”手势。第 10 节的运行结果是平均幅值 0.59 对 0.96，与手算一致。

### 4.2 用概率生成模型采样

解决办法是让模型表示整个分布 $$p(x\mid c)$$，然后**采样**一个样本，而不是输出一个均值。手势领域的主流选择：

- **扩散 / 流匹配**：从噪声 $$x_0\sim\mathcal N(0,I)$$ 出发，沿学到的速度场积分到手势。条件流匹配的训练目标（见 [Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）是：

<span id="eq-5"></span>

$$
\mathcal L=\mathbb E_{x_0,x_1,t}\big\|v_\theta\big((1-t)x_0+t x_1,\ t,\ c\big)-(x_1-x_0)\big\|^2 \tag{5}
$$

  GestureLSM [[6]](#ref-6) 就是流匹配加 latent shortcut，EMO2 的第一阶段也是 DiT 扩散 [[8]](#ref-8)，Democratizing-CSG 是音频到 2D 骨架的扩散模型 [[9]](#ref-9)。
- **VQ / 离散 token**：把手势离散化成 token，用自回归或掩码模型采样。EMAGE 用四个 VQ-VAE（见[VAE 篇第 7 节](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent)） [[7]](#ref-7)，GestureLSM 先用 RVQ-VAE 把手、上身、下身分别离散化，再在 latent 里做流匹配 [[6]](#ref-6)。
- **GAN 辅助的大步长扩散**：DIDiffGes 用 GAN（见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）对边缘分布建模，让扩散只需 10 步 [[12]](#ref-12)。

这些方法的共同点是**输出随噪声起点变化**。给定同一个 $$c$$，多次采样会落在不同的模式里（左手抬起、右手摊开……），每个样本都是清晰的、物理上合理的手势，而不是平均。

### 4.3 单步 Euler 的流模型就是均值

一个常见的误区是“流匹配加上少步就能实时”。看式 (5) 最优速度场在 $$t=0$$ 的值。此时插值点 $$x_0$$ 是独立采样的纯噪声，与数据 $$x_1$$ 完全独立，因此 $$\mathbb E[x_1 \mid x_0, c] = \mathbb E[x_1 \mid c] = \mu(c)$$，代入得

<span id="eq-6"></span>

$$
\begin{aligned}
v^*(x_0,0,c) &= \mathbb E[x_1-x_0\mid x_0,c] = \mathbb E[x_1\mid c]-x_0 = \mu(c)-x_0, \\
\hat x_1^{\text{1-step}} &= x_0 + 1 \cdot v^*(x_0, 0, c) = \mu(c).
\end{aligned}
\tag{6}
$$

单步 Euler 的输出恰好等于 MSE 回归的结果，丢掉了所有噪声起点带来的随机性。所以普通流匹配不能直接塌缩到 1 步；要 1 步还保留多模态，需要像 **Shortcut / MeanFlow** 那样把步长 $$\Delta t$$ 也作为条件输入网络，显式学习整段区间 $$[t, t+\Delta t]$$ 上的**平均速度**（而非 $$t$$ 处的瞬时速度）[[16]](#ref-16)。GestureLSM 的仓库因此同时提供了 20 步扩散、2–4 步 shortcut-reflow 和 1 步 MeanFlow 三种配置，并报告 1 步 MeanFlow 的 FGD 与 20 步扩散相当（仓库表格：0.4031 对 0.4100，单位以仓库为准）[[6]](#ref-6)。第 10 节的实验会直接给出“1 步 Euler = 均值”的数字。

## 5. 路线 1：端到端音频驱动半身视频扩散

本章看路线 1 的几个代表工作。主线问题是三个：音频怎样同时耦合到脸和身体，手部模糊怎么处理，怎样和因果流式蒸馏结合。

### 5.1 EchoMimicV2：音频控制全身，姿态只保留给手

EchoMimicV2 [[1]](#ref-1) 的出发点是“半身动画，但条件越简单越好”。它的核心是 **Audio-Pose Dynamic Harmonization（APDH）**，包含两个互补动作：

- **Audio Diffusion**：音频条件的控制范围从嘴扩展到整个身体。训练时音频先控制嘴，逐步扩展。
- **Pose Sampling**：姿态条件从全身关键点逐步收缩到只剩手部。

论文称之为华尔兹：姿态退一步，音频进一步。最终推理只需要音频加手部姿态序列。另两个设计：

- **Head Partial Attention**：用补边后的人像头部数据扩充半身数据不足，推理时可以丢掉；
- **Phase-specific Denoising Loss（PhD Loss）**：把去噪过程分成姿态主导（早）、细节主导（中）、低层质量主导（晚）三个阶段，每个阶段用不同的损失，而不是同时挂三个额外网络。

**手部结构怎么处理？** 论文认为手势和语言互补，所以保留手部姿态作为条件，并展示了“即使参考图里没有手或手畸形，也能生成高保真的手”；同时承认两个限制：需要预先给定的手部姿态序列，限制了实际应用；去掉全部姿态条件后的纯音频版本可以生成与音频节奏相关的一般手势，**但生成不了握拳、敬礼这类特定手势** [[1]](#ref-1)。这正是第 6 节两阶段路线要解决的问题：谁来产生那个手部姿态序列。

### 5.2 EchoMimicV3：1.3B、统一任务、Flash 版

EchoMimicV3 [[2]](#ref-2) 基于 Wan2.1-Fun-1.3B-InP，把口型、图生视频、首尾帧生成等任务统一进一个模型。论文的设计有两条主线：

- **Soup-of-Tasks**：不同任务只是 0–1 掩码序列的不同（和视频 latent 在通道上拼接），用“先难后易”的反直觉课程加任务间 EMA（见[神经网络基础第 3.2.3 节](/deep-learning/nn-basics/#323-ema参数的滑动平均)）混合，避免灾难性遗忘；
- **Soup-of-Modals**：Coupled-Decoupled 多模态交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)），加上按去噪阶段动态分配文本、图像、音频权重的机制。

官方仓库给出了对特定说话人定制 / 中小规模部署最重要的数字：2026 年 1 月更新的 EchoMimicV3-Flash 支持 **8 步生成、12GB 显存、最高 768×768**，并去掉了人脸位置掩码；README 的 Tips 建议“说话头 5 步，说话身体 15–25 步”（这是 preview 版本的建议，Flash 的 `run_flash.sh` 默认是 8 步）[[2]](#ref-2)。仓库同时说明在 16G 显存的 ComfyUI 下也能跑 preview 版本。这些是**离线生成**的数字；它没有因果分块，也没有流式 KV Cache，所以不是实时数字人的直接答案，见第 5.6 节。

### 5.3 OmniHuman-1：混合条件训练是最重要的一招

OmniHuman-1 [[3]](#ref-3) 是 DiT 架构，关键是 **omni-conditions 训练**：同时用文本、音频、姿态三种与运动相关的条件训练，遵循两个原则：

1. 条件强的任务可以借用条件弱的任务的数据来扩大规模；
2. 条件越强，训练占比越低。

第一个原则的动机是：音频条件的模型要做严格的口型同步和姿态可见性过滤，**过滤后只剩不到 10% 的数据**（论文引用的是已有方法的做法）；而文本条件的任务不需要这些过滤，可以用更多数据学运动先验。OmniHuman-1 用 18.7K 小时的内部数据训练，其中 13% 经口型同步和姿态可见性筛选，用于音频和姿态任务；消融里音频占比 50%、姿态占比 25% 优于反过来 [[3]](#ref-3)。论文还给出了手部运动轨迹的可视化对比，说明混合姿态条件训练的模型手部运动更丰富（图 7）。

这对特定说话人定制有启发：**不要把音频数据过滤到只剩几分钟**，让弱条件的数据也进入训练，是端到端路线里手势能“活”起来的主要办法之一。OmniHuman-1 的权重是否开放我没有核实到，本文只引用论文的方法。

### 5.4 CyberHost：专门为手部设计的区域注意力

CyberHost [[4]](#ref-4)（ICLR 2025）是一阶段半身生成，专门针对手的完整性：

- **Region Attention Module（RAM）**：一组可学习的、与身份无关的时空 latent bank，加上从裁剪出的手部（或脸部）图像中提取的身份描述符，插入到去噪 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)）的多个阶段，增强关键局部的合成。
- **Hand clarity score**：论文指出视频里由于曝光和快速手部运动，数据常含模糊的手，会让模型学出模糊的手；于是把每帧的“手部清晰度分数”作为条件加到时间嵌入里，训练时让模型知道这帧手是糊的，推理时可以控制手的清晰度。
- **Human-prior-guided conditions**：身体运动图稳定根运动、参考骨架图编码成与姿态对齐的参考特征。

这是第 8.1 节“手部区域加权”和“模糊帧过滤”的论文依据：**不要把糊手当成监督**。

### 5.5 FantasyTalking、HunyuanVideo-Avatar、Wan2.2-S2V

- **FantasyTalking** [[13]](#ref-13)：双阶段音视频对齐。第一阶段 clip 级训练，对齐整个场景（人物、物体、背景）的全局运动；第二阶段用 lip-tracing 掩码做帧级的口型精修。身份靠面部聚焦的交叉注意力而不是 ReferenceNet，并且有**运动强度调制模块**，可以显式控制表情和身体运动的幅度。对半身来说，运动强度这个旋钮直接缓解“手势幅度太小”（见第 5.7 节的 Dynamic Collapse 联系）。
- **HunyuanVideo-Avatar** [[13]](#ref-13)：MM-DiT。核心是字符图像注入模块（替换传统的相加式角色条件，减少训练与推理的条件不匹配）、音频情绪模块（AEM）、人脸感知音频适配器（FAA，用 latent 级人脸掩码为多角色独立注入音频）。论文强调动态和多角色，不是专为手部设计；我没有核实它对手部的专门处理。
- **Wan-S2V（Wan2.2-S2V-14B）** [[5]](#ref-5)：基于 Wan 14B。论文的分工是**文本负责整体动态**（镜头、人物轨迹、交互），**音频负责细节**（表情、局部动作，包括精确的手势和头部朝向）。它在表 1 里用 HKC、HKV 评测手：HKC 越高手形越清晰，HKV 越高手部动作越生动多样，结论是 Wan-S2V 的手更清晰、更多样；但表里 **EMO2 的 HKC 和 HKV 最高**，作者把它归因于 EMO2 以预先生成的运动序列为条件，且使用 MANO [[5]](#ref-5)。这是两阶段路线对手部稳定性有结构优势的一个第三方证据，第 7 节会用到。

### 5.6 怎样与因果流式蒸馏结合（推断）

本节是推断，没有哪篇公开论文把上述半身模型做成了流式。结合[架构篇](/deep-learning/realtime-avatar-open-arch/)的内容，路线 1 要做成实时数字人需要三件事：

1. **块因果化 + 少步蒸馏**：把 EchoMimicV3 这类 1.3B 的双向模型按 Self-Forcing（见[快速视频扩散篇第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)）/ DMD（见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)）因果蒸馏成 3–4 步的学生。架构篇里 AURA、FlashHead 在头像上做过，半身只多了“更大的空间分辨率”。
2. **滚动 KV Cache 的容量**：半身 token 更多。架构篇第 4.2 节的公式里 KV 大小与每帧 token 数 $$P$$ 成正比，半身若分辨率与头像相同、只是取景更大，$$P$$ 不变，显存相同；若为了手的细节提高到 768×768，$$P$$ 约增加到 $$(768/512)^2=2.25$$ 倍，窗口里放的帧数要相应减少。
3. **音频的“未来”问题**：手势笔画通常比对应的重音略早（语言学里的常见观察，这里没有核实具体数值），因此流式系统要给手势留一点 look-ahead，这和[口型篇第 8 节](/deep-learning/audio-driven-lipsync/#8-协同发音look-ahead-与延迟-口型权衡)讲的 look-ahead 权衡同类，但手势需要的窗口更长（估计在几百毫秒量级，需要实测）。

### 5.7 路线 1 的共同弱点

- **一音多动被“隐式”处理**：模型靠数据规模和扩散采样来产生多样性；多数论文没有显式建模“手势模式”，并且常见的失败是运动幅度偏小（Wan-S2V 的论文指出 OmniHuman 的动作幅度很小，常接近参考图的静态姿态 [[5]](#ref-5)）。蒸馏之后这个问题更重，见[口型篇第 9.4 节](/deep-learning/audio-driven-lipsync/#94-dynamic-collapse为什么蒸馏后嘴型和动作变小)。
- **个人习惯需要重训大模型**：要让生成的手势像本人，必须在视频模型上用本人的数据微调（LoRA 或全量），而视频模型同时背着脸、身体、背景、相机，学到的“手势习惯”和外观耦合在一起。
- **8× VAE 的瓶颈无法绕开**：所有路线 1 的模型最终都在 latent 里画手。

## 6. 路线 2：两阶段解耦

本章拆解两阶段路线。第一阶段回答“做哪一种手势”，第二阶段回答“这个手势画出来是什么样”。

### 6.1 为什么拆成两阶段是合理的

EMO2 [[8]](#ref-8) 的论点很直接：音频与**全身**手势的对应弱，但与**手**的运动对应强（节奏、重音），所以只让第一阶段生成手的运动，身体其余部分（肘、肩）靠逆运动学（IK）推，而视频生成骨干网络在大规模人体数据上预训练过，已经带有人体结构先验，足以让其他部位合理地跟随。Democratizing-CSG [[9]](#ref-9) 则从另一个角度说：2D 骨架比视频紧凑得多，**生成骨架的计算成本远低于生成视频**，所以它是缓解一音多动的廉价辅助条件。

这两个论点合起来就是图 1 下半部分：把难的、需要采样的部分放在一个小模型里，把像素合成的部分放在一个有强条件约束的大模型里。

### 6.2 第一阶段：音频到手势

| 工作 | 表示 | 生成方式 | 步数 / 速度 | 备注 |
|---|---|---|---|---|
| EMAGE [[7]](#ref-7)（CVPR 2024） | SMPL-X + FLAME，四个 VQ-VAE（脸、上身、手、下身） | 掩码手势建模 + Masked Audio Gesture Transformer | 非迭代去噪 | 提出 BEAT2 数据集：60 小时，25 位说话人 |
| GestureLSM [[6]](#ref-6)（ICCV 2025） | RVQ-VAE 分身体区域离散化（手、上身、下身） | 流匹配 + latent shortcut + 空间-时间注意力 | 仓库：20 步扩散 / 2–4 步 shortcut-reflow / 1 步 MeanFlow | 论文称 BEAT2 上 SOTA、推理时间显著低于已有方法 |
| HoloGest [[12]](#ref-12) | 解耦扩散 + 运动先验 | 扩散 | 表 1 标注 50 步（对比 DiffGesture 等的 1000 步） | 运动先验稳定全局运动和手指 |
| DIDiffGes [[12]](#ref-12) | 身体和手分开建模 | GAN 辅助的半隐式扩散 | **10 步**，称比已有方法少 100 倍步数 | 面向实时 |
| EMO2 [[8]](#ref-8) | MANO 手部系数 | DiT 扩散，音频走交叉注意力 | 未核实 | 只生成手，身体由视频模型推 |
| Democratizing-CSG [[9]](#ref-9) | 133 点 2D 骨架（DWPose 标注） | 音频到骨架的扩散 | 未核实 | 公开 CSG-405；用 4 张 V100 32GB 训练 |

几个值得记住的事实：

- **GestureLSM 的设计**：把身体分成手、上身、下身三个区域，用 RVQ-VAE 离散化后，在 latent 里做空间注意力（同一帧不同区域之间）和时间注意力（同一区域跨帧；见[视频生成基础篇第 4.4 节](/deep-learning/video-diffusion-basics/#44-时空分解注意力与全-3d-注意力)），用来保持手和身体的协调；为了少步采样加入 latent shortcut，并用 beta 分布采样时间步，因为论文观察到流匹配的损失在 $$t\to1$$ 附近增大 [[6]](#ref-6)。
- **BEAT2** 是带 SMPL-X 的 3D 动捕风格数据，**25 位说话人、60 小时、1762 段** [[6]](#ref-6)[[7]](#ref-7)；说话人数量少，所以它学到的是“25 个人的平均风格”，不是本人的习惯。
- **CSG-405** 是目前少有的公开大规模手势**视频**数据集：147,550 个片段、405 小时、71 种演讲类型、512×512、25 帧/秒，每帧有 133 点 DWPose 骨架及置信度 [[9]](#ref-9)。

### 6.3 第二阶段：姿态到视频

第二阶段的输入是第一阶段的姿态序列、参考图和（嘴部用的）音频，输出视频。姿态可以是两种形式：

**2D 骨架（DWPose）**：把 133 个关键点按固定颜色渲染成线条图，每帧一张，像 OpenPose 的可视化。优点是便宜、与现成的姿态驱动视频模型（StableAnimator、MimicMotion、Animate-Anyone 系列）兼容；缺点是 2D 丢失了深度，手心手背、手指前后遮挡都无法表达。Democratizing-CSG 用的就是这个：生成的骨架和参考图一起送入现成的人体视频生成模型（它们用 CSG-405 微调了 StableAnimator）[[9]](#ref-9)。

**3D 手部网格（HaMeR / MANO）**：HaMeR [[11]](#ref-11) 从单张图回归 MANO 的 $$\theta,\beta$$ 和相机参数，输出 778 个顶点的手网格。把网格渲染成法线图或分割图（带手背和指向信息），视频模型就能知道手背朝哪、哪根手指在前面。EMO2 用的是 MANO 手部姿态 [[8]](#ref-8)，Wan-S2V 的论文也把 EMO2 在手部指标上的优势部分归因于 MANO [[5]](#ref-5)。HaMeR 在极端手指姿态、不寻常的手形和严重遮挡时会失败 [[11]](#ref-11)，所以 3D 先验也不是万能的。

**怎样注入视频模型**，有三种写法，与[口型篇第 7 节](/deep-learning/audio-driven-lipsync/#7-注入-dit三种写法与多条件-cfg)的音频注入同构：

1. **ControlNet 式的旁路**：再训练一个姿态编码器，输出加到主干的特征上（见 [ControlNet 篇第 4 节](/deep-learning/controlnet/#4-结构和公式)）。主干冻结，保真但多出一份前向计算。
2. **通道拼接**：骨架图经 VAE 编成 latent，与噪声 latent 在通道上拼接，只改第一层 patch embedding。EchoMimicV3 把掩码序列这样拼接 [[2]](#ref-2)，最省算力。
3. **加到 token 上**：姿态 latent 逐 token 相加，适合分辨率对齐的条件（见[架构篇第 5 节](/deep-learning/realtime-avatar-open-arch/#5-参考锚点与身份注入)讨论过的类似权衡）。

选择上：本文设想的中小规模部署以 Wan 2.1 1.3B 系为基底，通道拼接最便宜，但需要在 Wan-Fun 这类已经带 inpainting（见[SD 篇第 10.3 节](/deep-learning/stable-diffusion/#103-局部重绘inpainting)）通道的模型上做，EchoMimicV3 已经证明了这条路。

### 6.4 两阶段的延迟构成

两阶段的端到端延迟是

<span id="eq-7"></span>

$$
L_{\text{total}}=L_{\text{audio}}+L_{\text{gesture}}+L_{\text{render}} \tag{7}
$$

其中 $$L_{\text{gesture}}$$ 是第一阶段（GestureLSM 这类小模型，1–4 步），$$L_{\text{render}}$$ 是第二阶段的视频生成，与路线 1 同级。关键是：**$$L_{\text{gesture}}$$ 与视频生成可以流水线重叠**。手势模型可以对下一段音频先出骨架（它不依赖视频），视频模型再消费，所以总延迟约为 $$\max$$ 而不是求和（稳态吞吐上），首帧延迟则要多一个手势 look-ahead 窗口。我没有核实到两阶段系统的公开端到端延迟数字，上面是结构性的分析。

## 7. 两条路线的对比

| 维度 | 路线 1：端到端 | 路线 2：两阶段 |
|---|---|---|
| 一音多动 | 隐式，靠数据规模和采样；常见幅度偏小 | 显式：第一阶段是概率模型，可以控制模式和幅度 |
| 手部结构稳定性 | 全靠视频模型；CyberHost 加 RAM 和清晰度分数 [[4]](#ref-4)，EchoMimicV2 保留手部姿态条件 [[1]](#ref-1) | 骨架 / MANO 先验直接约束；Wan-S2V 的表里 EMO2 的 HKC / HKV 最高 [[5]](#ref-5) |
| 延迟 | 一个大模型；EchoMimicV3-Flash 8 步 12GB [[2]](#ref-2)（离线） | 手势模型很小，几步；总延迟取决于第二阶段的视频模型，可流水线重叠（估计） |
| 误差来源 | 单点，难定位 | 两处：手势不合理、或姿态没被视频模型忠实地画出来 |
| 对姿态估计的依赖 | 低（只在训练时用） | 高：DWPose 漏检、HaMeR 失败会直接污染训练和推理 |
| **个人手势习惯迁移** | 微调视频大模型，手势习惯与外观耦合，数据需求大 | **只微调第一阶段**，数据少、训练快、可单独评测和替换 |
| 嘴型 / 脸 | 同一个模型一起生成 | 嘴型靠第二阶段的音频注入，手势模型不管 |
| 数据 | 需要大规模视频 | 手势模型可用 BEAT2 / CSG-405 这类公开数据预训练 |

**个人习惯迁移是两阶段路线的最大优势。** 原因有三：

1. **分布匹配的位置对了**：个人习惯就是 $$p(x\mid c)$$ 里的模式权重和形状（第 10 节的实验：从 0.4/0.4/0.2 变成 0.85/0.10/0.05，并且改变 A 模式的形状）。第一阶段直接建模的就是这个分布，微调一个小模型比微调视频 DiT 的成本低几个数量级（相对量级的判断，没有公开的量化对比）。
2. **不与外观耦合**：骨架里只有关节位置，没有衣服、背景；一份几分钟的个人视频足以提取出足够多的手势片段，而不会让手势模型过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）到画面外观。
3. **可以用说话人条件**：手势模型早就把说话人身份作为条件（Yoon 等 [[15]](#ref-15)，GestureLSM 在 BEAT2 的 25 位说话人上训练），把“本人”作为一个新的说话人嵌入或做轻量微调，是自然的做法。

两阶段路线也有代价：姿态估计误差会传播；两个模型的接口（骨架格式、坐标系、帧率 25 帧/秒 对齐）要仔细对齐；纯 2D 骨架在手心手背上有二义性。**我的判断**：中小规模部署中，路线 2 的“手势小模型 + 姿态条件的 Wan 1.3B 系视频模型”是更可控的路线；路线 1 的 EchoMimicV3-Flash 适合先作为离线基线，验证手部质量能到什么程度。

## 8. 手部稳定性的工程组件

本章把前面零散提到的手部稳定性手段集中起来：损失加权、先验和过滤、时序约束。其中损失公式是我给出的通用写法，**不是某一篇论文的原式**，已经标注。

### 8.1 为什么标准 VAE 会把手压糊，怎么补救

第 3.3 节已经算过：手只有几个 latent 格子，并且重建损失在整张图上取平均，手的 1.5% 面积只贡献 1.5% 的梯度——模型“不在乎”手，把容量用在背景和脸上。补救有三层：

**（1）手部区域加权损失（hand-region weighted loss）**。对去噪（或速度预测）损失逐位置加权：

<span id="eq-8"></span>

$$
\mathcal L_{\text{hand}}=\frac{\sum_{u}W(u)\,\|\hat\epsilon(u)-\epsilon(u)\|^2}{\sum_u W(u)},\qquad W(u)=1+\lambda_h M_h(u) \tag{8}
$$

$$u$$ 是 latent 位置，$$\lambda_h$$ 常取 3–5 之间（经验值，没有来源，需要在目标数据上调）。有两个实现细节：

- **掩码要在 latent 分辨率上做 max-pool 而不是平均池化**。第 3.3 节里手宽只有 5–6 格，如果用平均池化把 $$M_h$$ 从像素降到 latent，边缘格子会变成 0.3 之类的小数，实际被加权的格子更少；用 max-pool 保证手碰到的格子都被加权。
- **掩码要膨胀**：手在运动，用 DWPose 的手部关键点包围盒外扩 20–30%，让手腕和指尖也在内。

CyberHost 对这个问题的做法更激进：用 Region Attention Module 在网络里单独给手一条通路 [[4]](#ref-4)；EchoMimicV2 则是用 PhD Loss 让不同去噪阶段负责不同的内容 [[1]](#ref-1)。式 (8) 是三者里改动最小的。

**（2）高频细节保护：在像素空间对手部裁剪做感知损失**。把 latent 解码回像素的代价高，但只需要解码手部的裁剪块：取 DWPose 的手框，解码后与真值裁剪块算 LPIPS 或梯度损失。这样既避开了全图解码，又让手的高频信息直接参与梯度。成本是每步多做一次小图的 VAE 解码，只在训练时需要。

**（3）提高手所在区域的有效分辨率**：训练时随机放大手部裁剪（等价于把 $$s$$ 提到 96 像素以上，见式 (2)），或者对手部区域做二次精修（先生成整图，再把手裁出来用同一个模型放大重绘，类似 ADetailer）。推理时重绘一次的代价是额外的前向；实时场景里更现实的是训练时的放大增强。

### 8.2 先验与过滤：别拿糊手当监督

- **2D 先验：DWPose** [[10]](#ref-10)：133 点（含手）。优点是快；缺点是低分辨率手的置信度低。
- **3D 先验：HaMeR** [[11]](#ref-11)：MANO 参数。在手指自遮挡时比 2D 点更稳，但会在极端手指姿态、严重遮挡时失败。
- **置信度过滤**：对每个关键点有 $$\kappa_t^{(j)}$$。训练时把低置信度的帧丢掉，或在损失里按 $$\kappa$$ 加权；Democratizing-CSG 的数据集保留了每个关键点的置信度 [[9]](#ref-9)。一个常用的经验阈值是 0.3–0.5（没有来源）。
- **手部清晰度分数**：CyberHost 的做法是为每帧估计手是否模糊，并作为条件 [[4]](#ref-4)。特定说话人定制里可以更简单：对手部裁剪块算**拉普拉斯方差（Laplacian variance）**——用二阶微分核 $$\nabla^2 I$$ 提取灰度图的高频边缘响应再求方差，清晰的手指边缘响应强、方差高，运动模糊时边缘被抹平、方差骤降，低于阈值的帧不用于手部损失。

### 8.3 速度平滑与防瞬移

第一阶段的手势序列逐帧生成，若噪声让某一帧的手腕“跳”了几十个像素，视频里就是闪烁和瞬移。有三层约束：

**训练时的平滑损失**：对位置的二阶差分（加速度）加惩罚，EMAGE 的 VQ-VAE 里已经用了速度和加速度重建项 [[7]](#ref-7)：

<span id="eq-9"></span>

$$
\mathcal L_{\text{smooth}}=\frac1{T-2}\sum_{t=2}^{T-1}\big\|p_{t+1}-2p_t+p_{t-1}\big\|^2 \tag{9}
$$

**推理时的防瞬移检测**：设帧率 25 帧/秒、5 像素/厘米（第 3.3 节的取景），快速手势的手腕速度约 2–3 m/s（估算），换算为每帧 $$\frac{2\text{–}3\ \text{m/s}}{25}\times 500\ \text{px/m}=40\text{–}60\ \text{px/帧}$$。把阈值设成 80 像素/帧，超过的帧被标为瞬移：

<span id="eq-10"></span>

$$
\big\|p_{t+1}-p_t\big\|>v_{\max}\ \Rightarrow\ \text{flag} \tag{10}
$$

被标记的帧用相邻帧插值，或对该窗口重新采样（换一个噪声种子）。第一阶段的采样很便宜，重新采样几次的成本远低于视频模型重画。

**喂给视频模型之前的滤波**：对姿态序列做低通（**One-Euro 滤波**或 Savitzky–Golay），保留重音处的快速峰值，同时抑制抖动。其中 One-Euro 滤波是一种速度自适应一阶低通滤波器：手部慢动或静止时自动降低截止频率以滤除高频抖动，快速挥手时自动提高截止频率以减少相位滞后，避免把有意义的快速手势抹平。

### 8.4 手算：一个防瞬移的例子

设 25 帧/秒、5 像素/厘米，手腕在第 $$t$$ 帧在 $$(300,\ 400)$$，第 $$t+1$$ 帧在 $$(380,\ 330)$$。位移 $$(80,-70)$$，范数 $$\sqrt{6400+4900}=106$$ 像素 $$>80$$，等价于 $$106/5=21$$ cm/帧 $$=5.3$$ m/s，超出人手的合理范围，被标记；用第 $$t-1$$ 帧和第 $$t+2$$ 帧的线性插值替换第 $$t+1$$ 帧即可。

## 9. 特定说话人半身视频：采集、标注与微调

本章对应“为特定说话人录制半身视频做定制”的场景。内容里有来自论文的做法，也有我的工程建议，都标出了来源或“建议”。

### 9.1 取景：给手留足空间

- **框到腰部以上，左右各多留约 0.5 个肩宽**。手势幅度大的时候，手腕会伸到肩外侧；手频繁出画，等于数据里“手消失又出现”，视频模型学到的就是闪烁和凭空生成。
- **相机固定，不要变焦**：运动的相机会把相机运动和手势运动混在一起，而第一阶段只想要手势。
- **光线均匀、背景简单**：手要有清晰的轮廓；尽量避免和肤色接近的背景。
- **录制分辨率给足**：目标是训练时手宽 $$\ge 96$$ 像素（式 (2) 的实验结论）。若训练分辨率是 512，手在画面里要有约 19%（96/512）的宽度，这比半身自然取景大——所以要么取景再紧一点，要么训练分辨率提到 768 以上，要么如 8.1 节(3)用手部裁剪放大做增强。
- **帧率 25 帧/秒**，和 CSG-405 一致 [[9]](#ref-9)，减少重采样。
- **录制内容**：既要有自然说话（不对着稿子念），也要有不同话题；让个人习惯覆盖多种场景（讲解、提问、强调、讲故事）。另外单独录一些**手势的“词典”**——比如摊手、指点、数数、抬手——便于后面验证个人风格。

### 9.2 标注管线

<figure class="uba">
<svg viewBox="0 0 780 190" role="img" aria-label="特定说话人半身视频标注管线">
 <rect x="10" y="60" width="100" height="56" class="io"/><text x="60" y="84" text-anchor="middle" class="lbl">原始视频</text><text x="60" y="102" text-anchor="middle" class="sm">25 帧/秒，固定机位</text>
 <rect x="140" y="30" width="130" height="56" class="violet"/><text x="205" y="54" text-anchor="middle" class="lbl">DWPose</text><text x="205" y="72" text-anchor="middle" class="sm">133 点 + 置信度 κ</text>
 <rect x="140" y="104" width="130" height="56" class="violet"/><text x="205" y="128" text-anchor="middle" class="lbl">音频特征</text><text x="205" y="146" text-anchor="middle" class="sm">重音、响度、语义</text>
 <rect x="300" y="30" width="150" height="56" class="warm"/><text x="375" y="54" text-anchor="middle" class="lbl">过滤</text><text x="375" y="72" text-anchor="middle" class="sm">低 κ、出画、模糊帧</text>
 <rect x="480" y="30" width="130" height="56" class="warm"/><text x="545" y="54" text-anchor="middle" class="lbl">平滑 + 对齐</text><text x="545" y="72" text-anchor="middle" class="sm">滤波、与音频同帧率</text>
 <rect x="640" y="30" width="130" height="56" class="green"/><text x="705" y="54" text-anchor="middle" class="lbl">（音频，骨架）对</text><text x="705" y="72" text-anchor="middle" class="sm">微调手势模型</text>
 <rect x="480" y="104" width="130" height="56" class="blue"/><text x="545" y="128" text-anchor="middle" class="lbl">手部裁剪</text><text x="545" y="146" text-anchor="middle" class="sm">+ 清晰度 / 掩码</text>
 <rect x="640" y="104" width="130" height="56" class="blue"/><text x="705" y="128" text-anchor="middle" class="lbl">（图像，骨架）对</text><text x="705" y="146" text-anchor="middle" class="sm">微调视频模型 LoRA</text>
 <path d="M110 80 L140 62" class="arr" marker-end="url(#uh)"/><path d="M110 98 L140 128" class="arr" marker-end="url(#uh)"/>
 <path d="M270 58 L300 58" class="arr" marker-end="url(#uh)"/><path d="M450 58 L480 58" class="arr" marker-end="url(#uh)"/><path d="M610 58 L640 58" class="arr g" marker-end="url(#uh-g)"/>
 <path d="M375 86 L375 132 L480 132" class="arr a" marker-end="url(#uh-a)" fill="none"/><path d="M610 132 L640 132" class="arr a" marker-end="url(#uh-a)"/>
 </svg>
<figcaption>图 2　特定说话人半身视频的标注管线。同一份视频产出两种训练对：（音频，骨架）用来微调第一阶段的手势模型，（图像，骨架 + 手部掩码）用来微调第二阶段的视频模型。置信度过滤发生在两条分支之前，这样糊手既不会污染手势模型，也不会成为视频模型的监督。</figcaption>
</figure>

要点：

1. **DWPose 提取 133 点和置信度** [[10]](#ref-10)；Democratizing-CSG 的标注流程就是用 DWPose 得到 133 点和置信度分数 [[9]](#ref-9)。
2. **丢弃或遮罩低置信度帧**：手出画、被遮挡、运动模糊的帧不进手势模型的训练；视频模型的损失里把这些帧手部区域的权重设为 0。
3. **镜头切换检测**：个人视频如果有剪辑，在切点分段，避免跨切点的“瞬移”被当成真实手势。
4. **需要 3D 时再加 HaMeR**：只有在手心手背二义性造成视频错误时，才对手部裁剪块跑 HaMeR 得到 MANO 参数 [[11]](#ref-11)；大多数情况下 2D 骨架就够了。

### 9.3 渐进微调：从头像平滑过渡到半身

假设已经有一个头像模型（前三篇的成果）。从头像直接跳到半身会同时改变太多东西，建议分阶段：

1. **阶段 0：头像基线**。保持前文的流式头像模型不动。
2. **阶段 1：扩大取景，不加手势**。用同一份视频，逐步把裁剪框从头肩扩到腰部，只训练外观适应（LoRA，见 [LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）。EchoMimicV2 的 Head Partial Attention 提供了类似的思路：把头像数据补边后混入训练，而音频只作用在头部区域，推理时可以去掉这一路 [[1]](#ref-1)。这样可以保留头像的口型质量。
3. **阶段 2：加姿态条件**。在视频模型上加入手部姿态条件（通道拼接或 ControlNet 式旁路），训练时用真值骨架（DWPose 标注），让视频模型先学会“骨架 → 手”。此阶段手部区域加权损失（式 (8)）起作用。
4. **阶段 3：训练或微调手势模型**。在公开数据（BEAT2、CSG-405）上预训练或直接用 GestureLSM、Democratizing-CSG 的权重，再用个人（音频，骨架）对做小学习率微调（见第 10 节实验：500 步、学习率 $$5\times10^{-4}$$、60 个片段就能把模式分布推向个人习惯；这是玩具规模，真实模型需要实测）。
5. **阶段 4：串联与误差对齐**。推理时第二阶段吃第一阶段生成的骨架，而训练时吃的是真值骨架，存在暴露偏差（见[快速视频扩散篇第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)的同类问题）。缓解办法：训练视频模型时对骨架加噪、丢点或平滑（让它习惯不完美的骨架），最后用少量“生成骨架 + 真值视频”对做收尾微调（建议，未核实）。

个人数据量：论文里没有“多少分钟的个人视频足够”的公开结论（我没有核实到）。**建议（经验估计，不是结论）**：先录 15–30 分钟的自然说话，过滤后保留几百个 5–15 秒的好片段；少于这个量时，只做模式权重的轻量微调（只调手势模型最后几层或说话人嵌入），防止过拟合。

### 9.4 算力分工：消费级 16GB GPU 与服务器卡

沿用[架构篇第 4.3 节](/deep-learning/realtime-avatar-open-arch/)和[第 9.4 节](/deep-learning/realtime-avatar-open-arch/#94-一个可行的分工)的分工思路，加上手势模型：

| 任务 | 放在哪 | 理由 |
|---|---|---|
| DWPose 标注、过滤、手部裁剪 | 单张 16GB 消费级 GPU | 推理型任务，一次性，不占服务器 |
| 手势模型（GestureLSM 级别）预训练 / 微调 | 单张 16GB 消费级 GPU 或单张服务器卡 | 模型小，Democratizing-CSG 的 audio-to-skeleton 从头训练用了 4 张 V100 32GB [[9]](#ref-9)，个人微调的量级远小于此（估计） |
| 视频模型 LoRA / 姿态条件训练（1.3B 系） | 48–80GB 级服务器训练卡 | 视频 DiT 的激活显存大，需要大显存和大 batch |
| 流式推理 | 单张 16GB 消费级 GPU（量化后） | 1.3B 级模型；EchoMimicV3-Flash 的 12GB 数字说明 16GB 是可行的 [[2]](#ref-2)；但这个数字是非流式离线生成的 |
| 手势模型推理 | CPU 或 GPU 空闲时间片 | 1–4 步，计算量远小于视频 DiT（估算） |

## 10. 实验：一音多动、个人习惯与 8× 压缩

本章用一个 CPU 上几秒跑完的玩具实验，把前面的三个结论画出来：MSE 回归坍缩成平均手势；流匹配采样能产生清晰的多模态手势；在个人手势上微调后，手势分布收敛到本人习惯。同时算出 8× 压缩下手指分辨率的损失。这是**机制玩具**，不是任何论文的复现，也不能当作真实模型的性能预测。完整代码在 `code/avatar/gesture_multimodal_sim.py`。

### 10.1 最小版本

任务设定：条件 $$c=(t_s,\ s)$$ 是重音时刻和强度。它决定手势**何时**出现、**多大**，但不决定**是哪一种**。三种模式 A、B、C 的概率人群是 $$(0.4,0.4,0.2)$$，个人是 $$(0.85,0.10,0.05)$$ 且 A 的形状不同（“抬手加指点”）。输出是 24 帧的双手腕 $$xy$$ 轨迹，共 96 维。

```python
# 条件 -> 轨迹：音频只定时刻和幅度，模式 m 与 c 独立
bump = np.exp(-0.5 * ((tt - ts[:, None]) / 3.5) ** 2)          # (n, T)
X[i] = REST[None] + s[i] * bump[i][:, None, None] * off[None]  # off 由模式决定

# (1) MSE 回归
loss = ((reg(ct_pop[idx]) - xt_pop[idx]) ** 2).mean()

# (2) 条件流匹配：在 8 维“运动 latent”（PCA，相当于冻结的 VAE）里训练
x0 = torch.randn_like(x1); t = torch.rand(len(x1), 1)
xt = (1 - t) * x0 + t * x1
loss = ((model(torch.cat([xt, t, cb], 1)) - (x1 - x0)) ** 2).mean()

# 采样：Euler，steps=8（steps=1 就是式 (6) 说的均值）
x = x + model(torch.cat([x, t, c], 1)) / steps

# (3) 个人微调：同一个流模型，60 个个人片段，500 步，lr 5e-4
```

一个必须说明的设计：直接在 96 维原始坐标上做流匹配，用同样的步数训练效果很差（大部分样本落在“混合”类里），因为数据只占低维流形，噪声维度太高。所以第二个版本把流匹配放到 8 维的 PCA latent 里，**这与 GestureLSM 先用 RVQ-VAE 压缩手势再做流匹配的设计一致** [[6]](#ref-6)：生成模型应该在紧凑的运动 latent 里工作，不是在原始关节坐标里。

### 10.2 结果

<figure class="uba">
<img src="/deep-learning/assets/upper-body-hand-avatar/gesture_one_to_many.png" alt="One-to-many gesture toy experiment: MSE collapse, flow matching modes, personal fine-tuning, and 8x hand resolution loss"/>
<figcaption>图 3　玩具实验。(a) 训练数据：同一类音频条件下的三种手势模式（实线左手腕、虚线右手腕）；(b) MSE 回归：所有输出塌缩到一个幅值很小的混合手势；(c) 流匹配 8 步 Euler：清晰的三种模式；(d) 在 60 个个人片段上微调后：以个人的“抬手加指点”为主；(e) 各方法的模式分布；(f) 8× 面积平均下手指的可分辨数量。</figcaption>
</figure>

模式分布（A=左手抬起，B=右手摊开，C=双手靠向胸前，blended=不属于任何模式；图中英文标签）：

| 方法 | A | B | C | blended | 平均峰值幅值 |
|---|---|---|---|---|---|
| 人群数据 | 0.43 | 0.35 | 0.22 | 0.00 | 0.96 |
| ① MSE 回归 | 0.00 | 0.00 | 0.00 | **1.00** | **0.59** |
| ② 流匹配，8 步 Euler | 0.35 | 0.41 | 0.19 | 0.05 | 0.90 |
| ② 流匹配，**1 步** Euler | 0.02 | 0.01 | 0.00 | **0.97** | 0.58 |
| 个人数据 | 0.85 | 0.10 | 0.05 | 0.00 | |
| ③ 基础流模型在个人音频上 | 0.37 | 0.39 | 0.18 | 0.06 | |
| ③ 微调 500 步后 | **0.79** | 0.08 | 0.10 | 0.03 | 0.86 |

（人群数据一行是 600 个条件样本的经验频率，与设定的 0.4/0.4/0.2 略有抽样偏差。）

**分析：**

1. **MSE 的平均手势坍缩**：100% 的输出落在“混合”类，平均幅值 0.59，而真实手势是 0.96——与第 4.1 节手算的 0.593 对 0.953 吻合到小数点后两位。在图 3(b) 里，左右手腕都只是离开休息位置一小段，没有任何一种真实手势的形状。
2. **流匹配采样恢复了三种清晰模式**：8 步 Euler 的模式比例 0.35/0.41/0.19，覆盖了所有模式，混合只有 5%，幅值 0.90 接近真实。
3. **一步 Euler 等于均值**：1 步时 97% 是混合、幅值 0.58，与 MSE 的 0.59 几乎相同，正是式 (6) 的预言。这说明少步实时化不能只是“减少步数”，要 shortcut / MeanFlow 这类显式训练大步长速度的方法 [[6]](#ref-6)[[16]](#ref-16)。
4. **个人微调**：基础模型在个人音频上依然产生人群分布（0.37/0.39/0.18），微调后 A 占比升到 0.79（个人数据是 0.85），B、C 被压到 0.08、0.10。**形状**也在向个人靠拢：模式 A 的端点与个人 A 的距离从 0.344 降到 0.207（与人群 A 的距离从 0.062 升到 0.308；两种 A 之间的距离是 0.354，也就是约 40% 的差距被补上，不是全部）。幅值略降到 0.86，说明 60 个片段的小规模微调有一定的损失，建议再加正则或更多数据。
5. **8× 压缩**：图 3(f) 里，手宽 24、40 像素时五根手指基本无法分辨（0.2、0.0 根），56 像素时约 2.2 根，72 像素（奈奎斯特极限）时 3.1 根，96 像素起稳定在 5 根；与第 3.3 节手算的 72 像素极限和“相位相关，实际要约 96 像素”相符。注意手宽 45 像素（式 (1) 的估算）恰好落在“几乎看不见手指”的区间。

**这个玩具实验没有说明什么**：它没有真实的音频、没有视频、没有手指；模式只有三个，彼此在数据空间里分得很开，真实手势的模式是连续的；“个人习惯”被简化成模式权重和一个形状偏移；8× 压缩用面积平均代替了真实的 VAE，真实 VAE 有 16 个通道，比这个代理保留更多亚格子信息。它只证明了机制：回归会平均、采样不会、一步会退化为平均、微调能把分布拉向个人。

### 10.3 代码检查

脚本末尾的 `assert` 对上面的结论做了检查（任意一条失败，脚本会报错）：

```python
assert h_reg[3] > 0.95 and mean_amp < 0.7 * real_amp            # 回归：全是混合、幅值小
assert h_f8[:3].sum() > 0.9 and h_f8[3] < 0.1                   # 流匹配：干净的模式
assert h_f8[2] > 0.1 and h_f8[0] > 0.3 and h_f8[1] > 0.3        # 三种模式都被覆盖
assert h_f1[3] > 0.8                                            # 1 步 Euler ≈ 均值
assert h_ft[0] > 0.75 and h_ft[0] > h_base[0] + 0.2             # 微调：向个人习惯移动
assert err_me < err_pop and err_me < err_me_b                   # 形状也向个人靠拢
assert res[0][0] < 1 and res[-1][0] > 4.5 and res[3][0] > 2    # 小手丢指头，大手保留
```

脚本在 CPU 上约 4–5 秒跑完（本机实测，含画图）。

## 11. 总结

| 问题 | 结论 |
|---|---|
| 为什么半身不是头像的线性扩展 | 自由度（单手 MANO 48 + 10 参数、DWPose 133 点里 42 个是手）、自遮挡、手只占约 1.5% 面积，8× 压缩后手宽约 5–6 个格子，低于式 (2) 的 72 像素极限 |
| 一音多动的后果 | MSE 的最优是条件均值（式 (4)）；玩具实验里平均幅值只有真实手势的 62%；一步 Euler 的普通流模型同样是均值（式 (6)） |
| 路线 1：端到端 | EchoMimicV2 的 APDH + 手部姿态、EchoMimicV3-Flash 的 8 步 / 12GB、OmniHuman-1 的混合条件训练、CyberHost 的区域注意力与清晰度分数、Wan-S2V 的文本 + 音频分工；一音多动是隐式的，手势幅度偏小是常见问题，个人习惯要重训大模型 |
| 路线 2：两阶段 | GestureLSM（RVQ-VAE + 流匹配 + shortcut）、EMAGE、HoloGest、DIDiffGes、EMO2、Democratizing-CSG 先出手势骨架；DWPose 2D 或 HaMeR / MANO 3D 条件注入视频模型；手部先验更稳，个人习惯只需微调小模型 |
| 手部稳定性 | 手部加权损失（式 (8)，latent 掩码要 max-pool 并膨胀）、DWPose 置信度过滤、清晰度分数、平滑损失（式 (9)）与防瞬移（式 (10)） |
| 特定说话人定制 | 取景留足手势空间、手宽训练时 $$\ge$$ 96 px、DWPose 标注并过滤、渐进微调（头像 → 扩大取景 → 姿态条件 → 手势模型）；训练在服务器、推理在单张 16GB 消费级 GPU |

## 12. 自检

1. 为什么说从头像到半身的难度是“跃迁”？至少说出三个原因。
2. 在 $$512\times512$$ 输入、手宽 45 像素、VAE 压缩 8× 的条件下，手在 latent 里大约有多少格宽？五根手指能分辨吗？
3. 证明：给定 $$c$$，MSE 回归的最优输出是 $$\mathbb E[x\mid c]$$，并说明为什么在一音多动下它不是一个合理的手势。
4. 为什么一步 Euler 的普通流匹配模型输出的是条件均值？要在 1 步下保留多模态，需要什么？
5. EchoMimicV2 为什么只把手部姿态保留为条件？它自己承认的限制是什么？
6. OmniHuman-1 的两条训练原则是什么？对特定说话人定制有什么启发？
7. 对比两条路线在一音多动、手部稳定性和个人手势习惯迁移上的差别。
8. 为什么手部加权损失里要把掩码做 max-pool 降采样并膨胀？
9. 在 25 帧/秒、5 像素/厘米的取景下，手腕一帧移动 106 像素对应多少米/秒？这说明什么？
10. 为什么特定说话人半身视频的取景要在腰部以上留足左右空间？为什么推荐训练分辨率下手宽至少约 96 像素？
11. 第 10 节的实验里为什么要在 PCA latent 里做流匹配，而不是直接在 96 维坐标上做？这与哪个公开方法的设计一致？

<details markdown="1">
<summary>参考答案</summary>

1. （i）自由度大：单手 MANO 48 维姿态加肩肘腕运动链，DWPose 133 点中 42 个是手；（ii）高频自遮挡、手遮脸，头像里“脸总是干净的”不再成立；（iii）手只占约 1.5% 面积，在 8× VAE 里只剩几个格子，细节丢失；（iv）一音多动：手势与音频相关性弱，回归会平均。
2. 手宽 $$45/8\approx5.6$$ 格。手指周期 $$2\times45/9=10$$ 像素，只有 1.25 个格子，低于要求的 2 个格子（16 像素），手指分辨不了；至少需要 $$s\ge72$$ 像素，实际稳定需要约 96。
3. 把 $$\mathbb E\|x-f\|^2$$ 分解为 $$\mathbb E\|x-\mu\|^2+\|\mu-f\|^2$$（式 (3)），交叉项因 $$\mathbb E[x-\mu]=0$$ 消失，所以 $$f^*=\mu$$。当 $$x$$ 是多种模式的混合时，$$\mu=\sum\pi_km_k$$ 是各模式的加权平均，不属于任何一种真实手势，幅值也更小（玩具实验里为真实幅值的 62%）。
4. 在 $$t=0$$ 时 $$x_t=x_0$$ 与数据独立，最优速度是 $$\mathbb E[x_1\mid c]-x_0$$，一步 Euler 输出 $$x_0+v=\mathbb E[x_1\mid c]$$，与起点无关，就是均值（式 (6)）。要保留多模态，需要显式训练“大步长平均速度”，如 shortcut / MeanFlow，使一步也依赖噪声起点。
5. 因为手势与语言互补，音频对手的节奏有相关性但无法决定特定手势；保留手部姿态既简化条件又给出手的结构。限制：需要预先给定的手部姿态序列，限制了实际应用；去掉姿态的纯音频版本不能生成握拳、敬礼等特定手势。
6. 原则一：条件强的任务可以借用条件弱的任务的数据来扩大规模；原则二：条件越强，训练占比越低（音频 50% 优于姿态 75% 的反例）。启发：不要把数据过滤到只剩几分钟，弱条件（文本）的数据也能提供运动先验；强条件（姿态）不应占训练的主导，否则音频起不到作用。
7. 一音多动：路线 1 隐式处理、动作幅度常偏小；路线 2 显式由概率手势模型处理。手部稳定性：路线 1 靠视频模型加 RAM 等设计，路线 2 靠骨架 / MANO 先验，Wan-S2V 的表里 EMO2 的 HKC / HKV 最高。个人习惯：路线 1 要微调视频大模型，习惯与外观耦合；路线 2 只需微调第一阶段的小模型。
8. 从像素到 latent，手只有约 5–6 格宽，平均池化会把边缘格子的掩码值稀释成小数，实际被加权的格子变少；max-pool 保证手碰到的格子都有权重。手在运动，掩码膨胀 20–30% 才能覆盖手腕和指尖。
9. $$106/5=21$$ cm/帧，$$\times25=5.3$$ m/s，超出人手的合理范围（快速手势约 2–3 m/s），应被标为瞬移并用插值或重采样修复。
10. 手势幅度大时手腕会伸到肩外，手频繁出画使数据里手消失又出现，模型学到闪烁和凭空生成；式 (2) 给出手宽至少 72 像素才能分辨手指周期，加上相位的影响，实验里约 96 像素才稳定，因此训练分辨率下手要足够大。
11. 96 维坐标里数据只占低维流形，高维噪声使流匹配采样的样本多数落在“混合”类（实测大部分样本混合）；在 8 维 PCA latent 里训练和采样就稳定。这与 GestureLSM 先用 RVQ-VAE 把手势压成紧凑 latent 再做流匹配的设计一致。

</details>

## 13. 要点回顾

- 头像到半身是跃迁：手的自由度（MANO 48+10、DWPose 133 点里 42 个是手）、自遮挡、约 1.5% 的面积、8× 压缩后只剩几个 latent 格子。
- 手指可分辨要手宽 $$\ge 2f\cdot 9/2=72$$ 像素（式 (2)），实际约 96；半身自然取景里的手约 45 像素，低于极限，所以糊手、六指是系统性问题。
- 一音多动是本质：音频决定重音时刻和幅度，不决定手势模式；MSE 回归的最优输出是条件均值，玩具实验里幅值只有真实的 62%。
- 普通流匹配 1 步 Euler 同样得到条件均值；少步实时化要 shortcut / MeanFlow 这类显式训练的方法，GestureLSM 同时提供 20 步、2–4 步、1 步三种配置。
- 路线 1（端到端）：EchoMimicV2（APDH、PhD Loss、手部姿态条件）、EchoMimicV3（Wan2.1 1.3B，Flash 8 步 12GB）、OmniHuman-1（混合条件训练）、CyberHost（RAM 与清晰度分数）、Wan-S2V（文本管整体、音频管细节）。
- 路线 2（两阶段）：GestureLSM、EMAGE、HoloGest、DIDiffGes、EMO2、Democratizing-CSG 先出骨架，再由 DWPose 2D 或 HaMeR / MANO 3D 条件驱动视频模型；手部更稳（Wan-S2V 表里 EMO2 的 HKC / HKV 最高），个人习惯只微调小模型。
- 手部稳定性：手部加权损失、latent 掩码用 max-pool 并膨胀、置信度过滤和清晰度分数、平滑损失、防瞬移和插值。
- 特定说话人定制：取景留足手势空间、固定机位、训练时手宽 $$\ge 96$$ px、DWPose 标注并过滤、渐进微调（头像 → 扩大取景 → 姿态条件 → 手势模型）；训练在服务器，推理在单张 16GB 消费级 GPU。

> **易错点**
>
> 1. **“音频驱动的半身模型会自己学会手势习惯”是误解。** 音频只决定节奏；手势模式是分布，要么由概率模型显式采样，要么由数据规模隐式覆盖，不会自动贴近某个人。
> 2. **“少步采样 = 实时手势”是误解。** 普通流匹配 1 步等于均值，会退化为平均手势；需要 shortcut / MeanFlow 或蒸馏。
> 3. **“分辨率不变，手一样清晰”是误解。** 8× 压缩把手变成几个格子，手宽低于约 72 像素时手指周期低于奈奎斯特极限。
> 4. **“两阶段路线更好”不是无条件的。** 它对手部和个人习惯有结构优势，但依赖姿态估计的质量，并且有暴露偏差（训练吃真值骨架，推理吃生成骨架）。
> 5. **本文的玩具实验只演示机制**：它没有真实音频、视频或手指，8× 压缩用面积平均代替真实 VAE，数字不能当作任何模型的性能预测；第 9 节关于数据量、阈值和延迟的数字大多是估计或建议，需要在目标数据上实测。
