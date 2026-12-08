---
date: 2026-12-02 19:40:00 -0800
updated: 2026-12-07 14:00:00 -0800
tags: [Diffusion, DMD, Self-Forcing, Distillation, Quantization, "Video & Avatar"]
keywords: >-
  video distillation, few-step distillation, bidirectional teacher, block-causal student, DMD, DMD2, TTUR, two time-scale update rule, fake score, real score, multi-condition CFG, three-way CFG, proxy loss, GAN discriminator head, CausVid, ODE trajectory regression, ODE initialization, Self-Forcing, random exit step, truncated backprop, KV cache detach, gradient replay, FSDP, gradient checkpointing, Dynamic Collapse, DynaForcing, Hybrid Forcing, History Corrupt, LiveAvatar, LiveTalk, AURA, 4-bit QAT, fake quantization, straight-through estimator, STE, W4A4, PTQ, NVFP4, PyTorch, CPU toy experiment.
summary: >-
  把“40 步三路 CFG 的双向教师 → 2 步无 CFG 的块因果学生 → 4-bit QAT”这条视频少步蒸馏链逐个拆成可以照着写的代码：DMD / DMD2 的三网络交替训练循环（TTUR、显存放置、代理损失、判别器头）、CausVid 的 ODE 轨迹回归初始化、Self-Forcing 逐块 rollout 的随机退出步与梯度截断、音频驱动数字人的三个特有坑（Dynamic Collapse、History Corrupt、多条件 CFG 权重）、以及 Fake Quantization + STE 的 4-bit QAT。所有开源仓库的路径都逐一核对过，附一张代码地图。配一个 CPU 上十来秒跑完的二维玩具实验：多峰分布上，纯 MSE 轨迹回归的 2 步学生出现模式平均，三网络 DMD 学生明显更贴近真实分布，4-bit PTQ 崩坏而轻量 QAT 恢复。
layout: note
title: "视频少步蒸馏实战：从双向教师到 2 步因果学生（DMD、CausVid、Self-Forcing 与 QAT）"
description: "A code-level guide to few-step video distillation: the three-network DMD/DMD2 training loop (TTUR, memory placement, proxy loss, GAN head), CausVid ODE initialisation, Self-Forcing rollout with random exit step and gradient truncation, avatar-specific pitfalls (dynamic collapse, History Corrupt, multi-condition CFG), 4-bit QAT with fake quantization + STE, an open-source code map, and a CPU toy experiment."
---

<style>
.vds{margin:1.6em 0}
.vds svg{width:100%;height:auto;display:block}
.vds figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.vds svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124;stroke:none}
.vds svg .sm{font-size:11.5px;fill:#667085}
.vds svg .xs{font-size:10.5px;fill:#667085}
.vds svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#667085}
.vds svg .lbl{font-size:13px;font-weight:600}
.vds svg .red{fill:#b3261e}
.vds svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.vds svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.vds svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.vds svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.vds svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.vds svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.vds svg .dash{stroke-dasharray:5 4}
.vds svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.vds svg .arr.a{stroke:#2f5d8a} .vds svg .arr.w{stroke:#b5651d} .vds svg .arr.g{stroke:#3f7a4f} .vds svg .arr.v{stroke:#6a4c93} .vds svg .arr.r{stroke:#b3261e}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="vh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="vh-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="vh-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="vh-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="vh-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="vh-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b3261e" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 视频少步蒸馏实战：从双向教师到 2 步因果学生（DMD、CausVid、Self-Forcing 与 QAT）

[快速视频扩散篇](/deep-learning/fast-video-diffusion/)讲清了每一项技术“是什么、为什么”；[流式数字人实现篇](/deep-learning/streaming-avatar-from-scratch/)用迷你模型写了一个最小的 Self-Forcing + DMD 训练步（[第 8 节](/deep-learning/streaming-avatar-from-scratch/#8-模块-5self-forcing--dmd-最小训练步)）。本文夹在它们中间，专门回答动手复现时最容易卡住的那一层：**训练循环到底怎么写、三个网络的显存怎么放、梯度在哪里截断、开源仓库里每一步对应哪个文件**。我们顺着 Meta Muse 实时数字人的蒸馏链（40 步三路 CFG 双向教师 → 2 步无 CFG 块因果学生 → 4-bit QAT，见 [Muse 解析](/deep-learning/muse-realtime-avatar/)）逐个拆开黑盒，再用一个 CPU 上十来秒就能跑完的二维玩具实验，把“为什么 MSE 回归不行、DMD 行、4-bit 为什么要 QAT”变成看得见的图。

## 参考资料

本文的主线是 DMD / DMD2 [[1]](#ref-1)[[2]](#ref-2)、CausVid [[3]](#ref-3) 和 Self-Forcing [[4]](#ref-4) 的官方代码，数字人相关的部分参考 LiveAvatar [[5]](#ref-5)、DynaForcing [[6]](#ref-6) 和 LiveTalk [[7]](#ref-7)；正文中用 [n] 标注具体出处。**文中所有文件路径都对照各仓库 `main` 分支核对过**（2026 年 12 月）；贴不下的长代码只给 GitHub 链接和骨架，骨架是我对源码逻辑的精简改写，不是逐字拷贝。

- <a id="ref-1"></a>**[1] DMD**：Tianwei Yin 等. *One-step Diffusion with Distribution Matching Distillation*. CVPR 2024. [arXiv:2311.18828](https://arxiv.org/abs/2311.18828)。DMD 梯度、归一化项和回归正则。
- <a id="ref-2"></a>**[2] DMD2**：Tianwei Yin 等. *Improved Distribution Matching Distillation for Fast Image Synthesis*. NeurIPS 2024. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867)，[代码 tianweiy/DMD2](https://github.com/tianweiy/DMD2)。TTUR、GAN 判别器头、backward simulation。
- <a id="ref-3"></a>**[3] CausVid**：Tianwei Yin 等. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models*. CVPR 2025. [arXiv:2412.07772](https://arxiv.org/abs/2412.07772)，[代码 tianweiy/CausVid](https://github.com/tianweiy/CausVid)。ODE 轨迹初始化、非对称蒸馏。
- <a id="ref-4"></a>**[4] Self-Forcing**：Xun Huang 等. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009)，[代码 guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing)。逐块 rollout、随机退出步、缓存重算。
- <a id="ref-5"></a>**[5] LiveAvatar**：*Live Avatar: Streaming Real-time Audio-Driven Avatar Generation with Infinite Length*. [arXiv:2512.04677](https://arxiv.org/abs/2512.04677)，[代码 Alibaba-Quark/LiveAvatar](https://github.com/Alibaba-Quark/LiveAvatar)。History Corrupt、两阶段蒸馏。仓库目前只放了推理代码，训练代码在其路线图里还没有发布。
- <a id="ref-6"></a>**[6] DynaForcing**：*DynaForcing: Overcoming Dynamic Collapse in Self-Forcing Distillation for Streaming Avatar Generation*. [arXiv:2608.17707](https://arxiv.org/abs/2608.17707)。Hybrid Forcing、动态奖励加权、梯度重放。
- <a id="ref-7"></a>**[7] LiveTalk**：*LiveTalk: Real-Time Multimodal Interactive Video Diffusion via Improved On-Policy Distillation*. [arXiv:2512.23576](https://arxiv.org/abs/2512.23576)，[代码 GAIR-NLP/LiveTalk](https://github.com/GAIR-NLP/LiveTalk)。音频 + 文本分开的多条件 CFG 版 DMD。
- <a id="ref-8"></a>**[8] AURA**：Nathaniel Cohen 等. *AURA: AUdio-dRiven streaming Avatar*（BMVC 2026）. [代码 kyutai-labs/aura](https://github.com/kyutai-labs/aura)，论文链接见其 README（[arXiv:2611.26540](https://arxiv.org/abs/2611.26540)）。4 步因果学生的推理参考实现。
- <a id="ref-9"></a>**[9] STE**：Yoshua Bengio, Nicholas Léonard, Aaron Courville. *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*. 2013. [arXiv:1308.3432](https://arxiv.org/abs/1308.3432)。直通估计器。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 一条蒸馏链、三道坎；为什么要分三个阶段 |
| 2 | 符号约定 | 公式符号、代码变量、shape |
| 3 | 全局视图 | 三阶段的输入、损失、产物；每块网络调用次数的账 |
| 4 | DMD / DMD2 工程解剖 | 三个网络、显存放置、TTUR、代理损失、判别器头 |
| 5 | Stage 1：ODE 轨迹回归 | 为什么不能直接 Self-Forcing；轨迹对怎么造、怎么回归 |
| 6 | Stage 2：Self-Forcing 的显存与梯度 | 计算图、随机退出步、缓存截断、整段送 Teacher |
| 7 | 数字人的三个特有坑 | Dynamic Collapse、History Corrupt、多条件 CFG 权重 |
| 8 | Stage 3：4-bit QAT | 为什么 2 步学生不能直接 PTQ；Fake Quant + STE；QAT 蒸馏 |
| 9 | CPU 玩具实验 | MSE 回归 vs DMD vs PTQ vs QAT，附代码检查 |
| 10 | 开源代码地图 | 六个仓库，每个环节对应哪个文件 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

- **DMD、Self-Forcing 的原理**：真假 score 之差、fake score 在线跟踪学生、逐块 rollout。见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)、[第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)。本文不重复推导，只看实现。
- **多条件 CFG**（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）：$$\hat v = v_{\varnothing\varnothing} + s_r[\cdots] + s_a[\cdots]$$，每步三次调用。见[快速视频扩散篇第 3 节](/deep-learning/fast-video-diffusion/#3-cfg-与-cfg-蒸馏)。
- **块因果 DiT（见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)）与滚动 KV Cache**：见[流式数字人实现篇](/deep-learning/streaming-avatar-from-scratch/)，它第 8 节有迷你版的单步训练，本文把它扩展到工程级别。
- **显存账本、激活重计算、FSDP**：见[大规模训练第 3.1 节](/deep-learning/large-scale-training/#31-显存账本)、[第 3.4 节](/deep-learning/large-scale-training/#34-激活重计算)、[第 6 节](/deep-learning/large-scale-training/#6-zero-和-fsdp把模型状态切开)。
- **量化的基本概念**：见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)。

## 1. 背景

### 1.1 一条蒸馏链，三道坎

先看一个类比。教师模型像一位**画得极好但极慢的画家**：每张画要反复修改 40 轮；每一轮还要请三位评审（空条件、只看参考图、参考图加音频）各给一次意见，所以一张画要 $$40\times3=120$$ 次“动笔”。而实时数字人需要的是**一位速写画家**：看一眼音频，两笔画完，不再请评审，并且是一块一块往下画、不能回头改。

把画家的本事教给速写画家，有三道坎，每一道都有一个对应的训练阶段：

1. **“看过去”的坎**：慢画家是双向的，画每一块都能偷看后面的内容；速写画家只能看已经画完的。直接把慢画家的权重拿来改成只看过去，注意力的分布会突然改变，输出崩掉。所以先让学生在**少量教师的“标准答案”**（噪声到干净视频的 ODE 轨迹对）上做一次轻量回归，平稳地学会因果。这是 Stage 1。
2. **“两笔画完”的坎**：回归只能让学生在教师走过的那条路上模仿，两步之后画面是糊的（多个合理答案被平均成一个不合理的答案）。要让学生两步就生成清晰、多样的画面，需要比较“学生画出来的分布”和“教师的分布”，而不是逐点比较。这就是 DMD；因为比较的对象是整段视频，学生还得**像推理时那样自己一块一块画**，这就是 Self-Forcing。这是 Stage 2，也是本文的重头戏。
3. **“放进小盒子”的坎**：两步学生跑在实时系统里，还要把权重和激活压到 4 位。多步教师即使有量化误差，后面几十步还能纠正；两步学生没有下一步了，误差直接显示在画面上。所以要用量化感知训练（QAT）让学生提前适应量化误差。这是 Stage 3。

<figure class="vds">
<svg viewBox="0 0 1040 318" role="img" aria-label="视频少步蒸馏的三阶段流水线">
 <rect class="blue" x="20" y="34" width="210" height="96" rx="10"/>
 <text class="lbl" x="125" y="62" text-anchor="middle">双向教师 Teacher</text>
 <text class="sm" x="125" y="84" text-anchor="middle">40 步 · 三路 CFG · 双向注意力</text>
 <text class="sm" x="125" y="104" text-anchor="middle">每块约 120 次网络调用</text>
 <path class="arr" d="M232 82 H288" marker-end="url(#vh)"/>
 <rect class="violet" x="290" y="34" width="210" height="96" rx="10"/>
 <text class="lbl" x="395" y="62" text-anchor="middle">块因果学生（初始化）</text>
 <text class="sm" x="395" y="84" text-anchor="middle">块因果掩码 · 带 KV Cache</text>
 <text class="sm" x="395" y="104" text-anchor="middle">会因果，但还没见过自己的误差</text>
 <path class="arr" d="M502 82 H558" marker-end="url(#vh)"/>
 <rect class="green" x="560" y="34" width="210" height="96" rx="10" style="stroke-width:2.2"/>
 <text class="lbl" x="665" y="62" text-anchor="middle">2 步因果学生 G_θ</text>
 <text class="sm" x="665" y="84" text-anchor="middle">无 CFG · 块因果 · KV Cache</text>
 <text class="sm" x="665" y="104" text-anchor="middle">每块 2 次网络调用</text>
 <path class="arr" d="M772 82 H828" marker-end="url(#vh)"/>
 <rect class="warm" x="830" y="34" width="190" height="96" rx="10"/>
 <text class="lbl" x="925" y="62" text-anchor="middle">4-bit 学生</text>
 <text class="sm" x="925" y="84" text-anchor="middle">权重 / 激活 4-bit</text>
 <text class="sm" x="925" y="104" text-anchor="middle">→ CUDA Graph · 融合 kernel</text>
 <path class="arr dash" d="M260 132 V176" /><path class="arr dash" d="M530 132 V176" /><path class="arr dash" d="M800 132 V176" />
 <rect class="box" x="140" y="178" width="240" height="116" rx="10"/>
 <text class="lbl" x="260" y="204" text-anchor="middle">Stage 1 · ODE 轨迹回归</text>
 <text class="sm" x="260" y="226" text-anchor="middle">教师生成「噪声 → 干净」轨迹对</text>
 <text class="sm" x="260" y="244" text-anchor="middle">块因果掩码下做 MSE 回归</text>
 <text class="mono" x="260" y="266" text-anchor="middle">用时 小 · 见第 5 节</text>
 <rect class="box" x="410" y="178" width="240" height="116" rx="10" style="stroke-width:2.2"/>
 <text class="lbl" x="530" y="204" text-anchor="middle">Stage 2 · Self-Forcing + DMD</text>
 <text class="sm" x="530" y="226" text-anchor="middle">Teacher / Student / Fake 三网络交替</text>
 <text class="sm" x="530" y="244" text-anchor="middle">逐块 rollout · 随机退出步 · 梯度截断</text>
 <text class="mono" x="530" y="266" text-anchor="middle">最贵的一步 · 见第 4、6、7 节</text>
 <rect class="box" x="680" y="178" width="240" height="116" rx="10"/>
 <text class="lbl" x="800" y="204" text-anchor="middle">Stage 3 · 4-bit QAT</text>
 <text class="sm" x="800" y="226" text-anchor="middle">Fake Quant + STE</text>
 <text class="sm" x="800" y="244" text-anchor="middle">对齐 FP 学生输出的轻量蒸馏</text>
 <text class="mono" x="800" y="266" text-anchor="middle">用时 小 · 见第 8 节</text>
</svg>
<figcaption><b>图 1　蒸馏链。</b> 上排是每个阶段的产物，下排是该阶段做什么。三个阶段的代价差别很大：Stage 2 需要同时维护三个网络并逐块 rollout，占绝大部分训练成本。</figcaption>
</figure>

### 1.2 为什么要自己写一遍

“用 DMD 蒸馏”这句话背后藏着一堆不会报错、但会让训练悄悄跑偏的细节：

- fake score 和学生该以什么比例更新？优化器状态放哪？
- 为什么 `s_real - s_fake` 不能直接当损失去求导？代理损失为什么要用 `(x - grad).detach()`？
- 整段 rollout 的计算图怎么不爆显存？KV Cache 写回时梯度该不该断？
- 音频驱动数字人为什么蒸馏完嘴型变小，该改哪里？
- QAT 里的“假量化”到底在前向和反向各做了什么？

本文的做法是：**每个细节给出一段精简的 PyTorch 骨架，并指到官方仓库的具体文件**；凡是必须动手才能体会的现象（模式平均、PTQ 崩坏），用第 9 节的玩具实验直接跑出来。

### 1.3 读完应该知道什么

读完本文，应该能：画出三网络训练循环并说清每个网络的初始化、梯度、优化器和精度；写出 DMD 代理损失并解释为什么只能这样写；写出 Self-Forcing rollout 里“随机退出步 + 缓存不带梯度 + 整段送教师”三件套；指出蒸馏数字人时 History Corrupt 要改哪两处；写出 Fake Quantization + STE 的最小实现，并说明 QAT 为什么要用 FP 学生做教师；最后拿着第 10 节的地图去读六个开源仓库。第 3 节先给出全局视图，第 4–8 节各讲一个环节。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$z$$ | 学生的输入噪声（一整段视频的 latent 噪声） | `noise` | `(B, F, C, H, W)` |
| $$b$$；$$B_b$$ | 块序号；一块包含的帧数（Self-Forcing 默认 3 帧，Muse 为 8 帧） | `block_index`、`num_frame_per_block` | |
| $$K$$；$$t_k$$ | 学生的去噪步数；第 $$k$$ 步的噪声水平 | `denoising_step_list` | 如 `[1000, 500]` |
| $$k^\star$$ | 随机退出步：只有这一步带梯度 | `exit_flag`、`exit_flags` | 整数 |
| $$G_\theta$$ | 少步因果学生，输出 $$\hat x_0$$ | `generator` | `(B, F, C, H, W)` |
| $$x_t=(1-t)x+t\epsilon$$ | 把样本加噪到 $$t$$ | `noisy_latent` | 同上 |
| $$\mu_{\text{real}}$$ | 冻结教师经过 CFG 之后的 $$\hat x_0$$ | `pred_real_image` | 同上 |
| $$\mu_{\text{fake}}$$ | fake score 网络预测的 $$\hat x_0$$（无 CFG） | `pred_fake_image` | 同上 |
| $$g$$ | DMD 梯度 $$(\mu_{\text{fake}}-\mu_{\text{real}})/\text{norm}$$ | `grad` | 同上 |
| $$\theta$$；$$\psi$$ | 学生参数；fake score 参数 | `generator`；`fake_score` | |
| $$s_r$$、$$s_a$$ | 多条件 CFG 里参考图（视觉）与音频的强度 | `real_guidance_scale`、`real_audio_guidance_scale` | 标量 |
| $$c$$ | 条件字典：参考图、音频、文本 | `conditional_dict` | |
| $$r_{\text{TTUR}}$$ | fake 更新次数与学生更新次数之比 | `dfake_gen_update_ratio` | 5 |
| $$Q_b(\cdot)$$ | $$b$$ 位对称量化后再还原 | `fake_quant(x, bits)` | 同输入 |
| $$s_w$$ | 量化缩放因子：$$\max\lvert w\rvert/(2^{b-1}-1)$$ | `scale` | 每通道一个 |

视频 latent 的张量布局：Self-Forcing 和 CausVid 的代码里是 `(B, F, C, H, W)`（帧在第 1 维），与第 9 节的二维玩具 `(B, 2)` 一样都是“把一个样本整体当作一个点”。

## 3. 全局视图：三阶段与每块网络调用次数

### 3.1 每个阶段的输入、损失和产物

| 阶段 | 训练谁 | 数据 / 来源 | 损失 | 产物 |
|---|---|---|---|---|
| Stage 1 ODE 回归 | 学生（块因果，从双向教师初始化） | 教师离线生成的 ODE 轨迹对 | 块因果掩码下对干净 latent 的 MSE | `ode_init.pt`：会因果的多步学生 |
| Stage 2 Self-Forcing + DMD | 学生 $$G_\theta$$ 与 fake score $$s_{\text{fake}}$$ | 只需要提示词、参考图、音频，不需要真视频（学生自己 rollout 出训练样本） | 学生：DMD 代理损失；fake score：对学生样本的 flow matching 损失 | 2–4 步无 CFG 学生 |
| Stage 3 QAT | 量化后的学生 | 随机噪声 + 同一份条件 | 对齐 FP 学生输出的 MSE（可选加小权重 DMD） | 4-bit 学生 |

注意 Stage 2 的数据：DMD2 论文把这叫 **backward simulation** [[2]](#ref-2)：学生自己从噪声出发生成样本，所以蒸馏阶段不再需要海量真实数据，只需要条件。Self-Forcing 的 rollout 天然满足这个要求。

### 3.2 每块要多少次网络调用

以 LiveAvatar 论文的口径为例 [[5]](#ref-5)：多步 + CFG 的基线每块 80 次调用，DMD 去掉 CFG 并压缩步数后降到 5 次（4 步去噪 + 1 次 Self-Forcing 为了更新缓存而额外做的干净缓存前向）；去掉那 1 次缓存前向（History Corrupt，第 7.2 节）再降到 4 次。Muse 的 2 步无 CFG 学生是同一条路线的更激进版本：每块 2 次调用。

**训练时的账是反过来的**：学生每次 rollout 要走完整段（比如 21 帧 / 3 帧每块 = 7 块），教师和 fake score 还要再对整段视频各前向一次（教师因为 CFG 要 2–3 次）。训练成本远高于推理成本，这是第 6 节要处理的显存问题。

## 4. DMD / DMD2 工程解剖：三网络交替训练

### 4.1 三个网络：谁冻结、谁更新、怎么初始化

Self-Forcing 的 `SelfForcingModel._initialize_models`（`model/base.py`）把三个网络建得非常直白：

| 网络 | 在代码里 | 是否因果 | `requires_grad` | 初始化 | 优化器 |
|---|---|---|---|---|---|
| Teacher（real score） | `self.real_score = WanDiffusionWrapper(model_name=real_name, is_causal=False)` | 双向 | `False`，永不更新 | 预训练教师 | 无 |
| Student $$G_\theta$$ | `self.generator = WanDiffusionWrapper(..., is_causal=True)` | 块因果 | `True` | Stage 1 产出的 `ode_init.pt`（`generator_ckpt`） | AdamW，`lr`、`beta1=0.0` |
| Fake Score $$s_{\text{fake}}$$ | `self.fake_score = WanDiffusionWrapper(model_name=fake_name, is_causal=False)` | 双向 | `True` | 与教师同一份预训练权重（`fake_name`） | 独立 AdamW，`lr_critic`，`beta1_critic=0.0` |

三点值得停一下：

1. **Student 与 Fake 的“共享初始化”其实是各自从某个检查点读一遍。** 它们的权重之后各走各的路，没有任何参数共享。Fake Score 之所以要从教师初始化，是因为训练刚开始时学生的输出分布和教师分布差得很远，从教师出发能保证 fake score 一开始就是一个合格的去噪器，后面只需要“适应学生”。
2. **Self-Forcing 官方配置里教师和学生的规格并不一样。** `configs/self_forcing_dmd.yaml` 写的是 `real_name: Wan2.1-T2V-14B`，学生和 fake score 默认是 `Wan2.1-T2V-1.3B`（`fake_name` 默认值）：用 14B 教师蒸馏 1.3B 学生。这和“三个 1.3B”的设想不同，后面算显存账时要分开算。
3. **Teacher 的 CFG 只在这里发生，Fake Score 一般不做 CFG。** 配置里 `real_guidance_scale`（缺省取 `guidance_scale: 3.0`）作用于教师，`fake_guidance_scale` 缺省为 0。

<figure class="vds">
<svg viewBox="0 0 1040 478" role="img" aria-label="DMD 三网络交替训练循环">
 <text class="lbl" x="20" y="20">① Student 更新（每 5 次迭代 1 次）</text>
 <rect class="io" x="20" y="62" width="96" height="46" rx="8"/><text class="sm" x="68" y="82" text-anchor="middle">噪声 z</text><text class="xs" x="68" y="98" text-anchor="middle">(B,F,C,H,W)</text>
 <path class="arr" d="M118 85 H148" marker-end="url(#vh)"/>
 <rect class="green" x="150" y="40" width="200" height="90" rx="10" style="stroke-width:2.2"/>
 <text class="lbl" x="250" y="66" text-anchor="middle">Student G_θ</text>
 <text class="sm" x="250" y="86" text-anchor="middle">块因果 · 少步 · 可训练</text>
 <text class="sm" x="250" y="104" text-anchor="middle">Self-Forcing 逐块 rollout</text>
 <path class="arr g" d="M352 85 H392" marker-end="url(#vh-g)"/>
 <rect class="io" x="394" y="62" width="86" height="46" rx="8"/><text class="sm" x="437" y="82" text-anchor="middle">整段 x̂</text><text class="xs" x="437" y="98" text-anchor="middle">带计算图</text>
 <path class="arr" d="M482 85 H520" marker-end="url(#vh)"/>
 <rect class="box" x="522" y="58" width="130" height="54" rx="8"/><text class="sm" x="587" y="80" text-anchor="middle">加噪 x_t</text><text class="xs" x="587" y="98" text-anchor="middle">(1−t)x̂ + tε</text>
 <path class="arr a" d="M654 76 L692 58" marker-end="url(#vh-a)"/>
 <path class="arr v" d="M654 94 L692 134" marker-end="url(#vh-v)"/>
 <rect class="blue" x="694" y="24" width="206" height="68" rx="10"/>
 <text class="lbl" x="797" y="47" text-anchor="middle">Teacher（冻结）</text><text class="sm" x="797" y="65" text-anchor="middle">bf16 · 无梯度 · 无优化器状态</text><text class="sm" x="797" y="81" text-anchor="middle">多条件 CFG → μ_real</text>
 <rect class="violet" x="694" y="110" width="206" height="68" rx="10"/>
 <text class="lbl" x="797" y="133" text-anchor="middle">Fake Score（本步无梯度）</text><text class="sm" x="797" y="151" text-anchor="middle">预测学生当前分布 → μ_fake</text><text class="sm" x="797" y="167" text-anchor="middle">无 CFG</text>
 <path class="arr a" d="M902 58 H946 V212" marker-end="url(#vh-a)"/><text class="xs" x="952" y="104">μ_real</text>
 <path class="arr v" d="M902 144 H976 V212" marker-end="url(#vh-v)"/><text class="xs" x="982" y="190">μ_fake</text>
 <rect class="box" x="796" y="214" width="224" height="52" rx="8"/><text class="sm" x="908" y="236" text-anchor="middle">g = (μ_fake − μ_real) / 归一化</text><text class="xs" x="908" y="254" text-anchor="middle">全部在 no_grad 下算完</text>
 <path class="arr" d="M794 240 H664" marker-end="url(#vh)"/>
 <rect class="box" x="436" y="214" width="226" height="52" rx="8"/><text class="sm" x="549" y="236" text-anchor="middle">L = ½‖x̂ − sg(x̂ − g)‖²</text><text class="xs" x="549" y="254" text-anchor="middle">代理损失：∂L/∂x̂ ≡ g</text>
 <path class="arr r dash" d="M434 240 H250 V132" marker-end="url(#vh-r)"/>
 <text class="xs red" x="256" y="206">只经 x̂ 回传到 G_θ，不穿过 Teacher / Fake</text>
 <path class="arr" d="M20 290 H1020" style="stroke:#c9ced6;stroke-width:1"/>
 <text class="lbl" x="20" y="314">② Fake Score 更新（每次迭代）</text>
 <rect class="io" x="20" y="340" width="168" height="56" rx="8"/><text class="sm" x="104" y="362" text-anchor="middle">x̂.detach()</text><text class="xs" x="104" y="380" text-anchor="middle">Student 的样本，常数</text>
 <path class="arr" d="M190 368 H228" marker-end="url(#vh)"/>
 <rect class="box" x="230" y="340" width="150" height="56" rx="8"/><text class="sm" x="305" y="362" text-anchor="middle">随机 t、ε，加噪</text><text class="xs" x="305" y="380" text-anchor="middle">x_t = (1−t)x̂ + tε</text>
 <path class="arr v" d="M382 368 H420" marker-end="url(#vh-v)"/>
 <rect class="violet" x="422" y="336" width="214" height="64" rx="10" style="stroke-width:2.2"/><text class="lbl" x="529" y="360" text-anchor="middle">Fake Score（同一个网络）</text><text class="sm" x="529" y="380" text-anchor="middle">这一步有梯度、有优化器</text>
 <path class="arr v" d="M638 368 H676" marker-end="url(#vh-v)"/>
 <rect class="box" x="678" y="340" width="190" height="56" rx="8"/><text class="sm" x="773" y="362" text-anchor="middle">flow matching 损失</text><text class="xs" x="773" y="380" text-anchor="middle">‖v_ψ − (ε − x̂)‖²</text>
 <path class="arr" d="M870 368 H900" marker-end="url(#vh)"/>
 <rect class="box" x="902" y="340" width="118" height="56" rx="8"/><text class="sm" x="961" y="362" text-anchor="middle">opt_fake.step()</text><text class="xs" x="961" y="380" text-anchor="middle">lr_critic</text>
 <path class="arr v dash" d="M529 402 V424" marker-end="url(#vh-v)"/>
 <rect class="violet dash" x="422" y="426" width="214" height="40" rx="8"/><text class="sm" x="529" y="445" text-anchor="middle">DMD2：中间特征 → 判别头</text><text class="xs" x="529" y="459" text-anchor="middle">+ GAN 损失（第 4.5 节）</text>
 <text class="xs" x="20" y="440">TTUR：每次迭代都更新 Fake，</text><text class="xs" x="20" y="456">Student 只在 step % 5 == 0 时更新</text>
</svg>
<figcaption><b>图 2　DMD 的三网络训练循环。</b> 上半是 Student 的更新：梯度只沿着 x̂ 回到学生，教师和 fake score 在这里只当“常数预言机”。下半是 Fake Score 的更新：用学生样本（切断梯度）做普通的去噪训练，每次迭代都做。DMD2 的 GAN 判别头接在 Fake Score 的中间特征上。</figcaption>
</figure>

### 4.2 显存放置：三个网络怎么装下

先算静态显存。混合精度训练的常用经验是：可训练参数每个约 16 字节（fp32 主权重 4 + fp32 梯度 4 + Adam 的 $$m,v$$ 共 8；FSDP 的 bf16 分片拷贝另算），冻结参数只要 2 字节（bf16）。这是粗估，不同实现会有 ±20% 的差别（逐项推导见[大规模训练第 3.1 节](/deep-learning/large-scale-training/#31-显存账本)）。

| 网络 | 参数量 | 状态 | 静态显存（粗估） |
|---|---|---|---|
| Teacher（冻结，bf16） | 1.3B | 只存权重，无梯度、无优化器状态 | $$1.3\times2\approx2.6$$ GB |
| Student（可训练） | 1.3B | fp32 主权重 + 梯度 + Adam | $$1.3\times16\approx20.8$$ GB |
| Fake Score（可训练） | 1.3B | 同上 | $$\approx20.8$$ GB |
| 合计 | | | $$\approx44$$ GB，还没算激活 |

若教师换成 Self-Forcing 配置里的 14B，教师 bf16 权重就要 28 GB，需要在多卡间分片。几个把它装下的手段，按效果从大到小：

1. **冻结的教师不存任何训练状态**：不存梯度、不存优化器状态，只存 bf16 权重，并且 `requires_grad_(False)`，让 autograd（见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)）不为它保留激活。这一条把教师的代价压到训练网络的约 1/8。
2. **FSDP 分片**（见[大规模训练第 6 节](/deep-learning/large-scale-training/#6-zero-和-fsdp把模型状态切开)）：Self-Forcing 的 `trainer/distillation.py` 对 `generator`、`real_score`、`fake_score`、`text_encoder` 分别调用 `fsdp_wrap`，用 `sharding_strategy: hybrid_full`。把三个网络的参数、梯度、优化器状态都切到多卡上，每卡静态显存按卡数摊薄。
3. **激活重计算**：`gradient_checkpointing: true`。代码里对 `generator` 和 `fake_score` 都调用了 `enable_gradient_checkpointing()`（见 `model/dmd.py`）。第 6 节会算，不开重计算时一次 rollout 的激活是百 GB 量级。
4. **LoRA（见[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）只训练少量参数**：LiveAvatar 的实现细节是学生用 LoRA（rank 128，alpha 64）[[5]](#ref-5)，这样可训练参数、梯度和 Adam 状态都只占很小一部分。顺着这个思路还可以让教师、学生、fake 共用同一份冻结的 bf16 底座，各自只带一个 LoRA 适配器，静态显存几乎只剩一份底座。**这是我的工程推断，不是某个仓库的实现**：它要求 Stage 1 之后的学生也能表示为“底座 + 适配器”。
5. **按阶段换出优化器状态**：每 5 次迭代只有 1 次更新学生，学生的 Adam 状态其余时间闲置，可以放到 CPU；反过来更新 fake 的那 4 次里学生优化器不用。FSDP 支持 CPU offload 就是这个思路（Self-Forcing 里只给文本编码器留了这个开关），代价是 PCIe 传输时间；这一条同样是我的建议，不是官方配置。

单卡能不能装下？在 48–80GB 的训练卡上，1.3B 教师 + 两个可训练的 1.3B 网络，静态约 44 GB，加上 gradient checkpointing 后 batch 为 1 可以勉强训练；16GB 的消费级 GPU 装不下三个全参数训练的网络，只能靠 LoRA 加共享底座或者用于第 9 节这类小模型实验。

### 4.3 TTUR：fake 每次更新、学生每 5 次更新一次

TTUR（Two-Time-Scale Update Rule）要解决的问题在[快速视频扩散篇第 5.1 节](/deep-learning/fast-video-diffusion/#51-dmd-的问题与-dmd2-的四个改进)已经讲过：fake score 必须跟得上学生，否则 `μ_fake` 是过时分布的预测，DMD 梯度方向错误。这里只看实现。Self-Forcing 的 `trainer/distillation.py::Trainer.train` 骨架如下：

```python
while True:
    TRAIN_GENERATOR = (step % cfg.dfake_gen_update_ratio == 0)      # 5

    if TRAIN_GENERATOR:                                             # 学生：每 5 次迭代 1 次
        opt_G.zero_grad(set_to_none=True)
        loss_G, _ = model.generator_loss(...)                       # rollout + DMD 代理损失
        loss_G.backward()
        model.generator.clip_grad_norm_(max_norm_G)
        opt_G.step()
        ema.update(model.generator)                                 # 学生的 EMA（decay 0.99，200 步后开启）

    opt_F.zero_grad(set_to_none=True)                               # fake：每次迭代都更新
    loss_F, _ = model.critic_loss(...)                              # 对学生样本（no_grad 生成）的去噪损失
    loss_F.backward()
    model.fake_score.clip_grad_norm_(max_norm_F)
    opt_F.step()
    step += 1
```

逐行看几个容易写错的地方：

- **`step % 5 == 0` 的方向。** 比例写成“fake 5 次、学生 1 次”，所以 fake 每次迭代都更新，学生才是被降频的那个。DMD2 的 `main/train_sd.py` 里同名参数 `--dfake_gen_update_ratio` 默认是 1，SDXL 的训练脚本里设成 5 [[2]](#ref-2)。
- **两个优化器的学习率不一样。** `configs/self_forcing_dmd.yaml` 里学生 `lr: 2.0e-06`，fake 的 `lr_critic: 4.0e-07`，都用 `beta1 = 0.0`、`beta2 = 0.999`。LiveAvatar 论文给的是学生 1e-5、fake 2e-6 [[5]](#ref-5)。fake 的学习率更低但更新更频繁：它是在跟踪一个缓慢移动的目标，学习率太大会让 fake 被每个 batch 的噪声带着抖。
- **fake 的训练样本来自 `no_grad` 下的 rollout。** `critic_loss` 里用 `with torch.no_grad(): generated_image, ... = self._run_generator(...)` 先生成，再对它加噪、训练 fake。这一步不需要学生的计算图，rollout 的激活可以立刻释放。
- **梯度裁剪是 FSDP 的方法**（`clip_grad_norm_`），不是 `torch.nn.utils.clip_grad_norm_`，因为梯度是分片的，范数需要跨卡归约。

### 4.4 DMD 代理损失：为什么只能这样写

DMD 对学生参数的梯度（标记法见[快速视频扩散篇第 4.2 节](/deep-learning/fast-video-diffusion/#42-公式)）是

$$
\nabla_\theta\mathcal L=\mathbb E\Big[\big(s_{\text{fake}}(x_t)-s_{\text{real}}(x_t)\big)^{\top}\frac{\partial x_t}{\partial\theta}\Big],\qquad x=G_\theta(z).
$$

写成 PyTorch，就是 `Self-Forcing/model/dmd.py` 里的两个函数：

```python
def compute_kl_grad(x_t, x_hat, t, cond, uncond):
    mu_fake = fake_score(x_t, cond, t)                                   # 无 CFG（fake_guidance_scale = 0）
    mu_c = real_score(x_t, cond, t)                                      # 教师的有条件预测
    mu_u = real_score(x_t, uncond, t)                                    # 教师的无条件预测
    mu_real = mu_c + (mu_c - mu_u) * real_guidance_scale                 # CFG 只用在这一侧
    grad = mu_fake - mu_real                                             # 方向：学生该「减去」它
    norm = (x_hat - mu_real).abs().mean(dim=[1, 2, 3, 4], keepdim=True)  # 逐样本的归一化
    return torch.nan_to_num(grad / norm)

def dmd_loss(x_hat, ...):                                                # x_hat = 学生 rollout 的整段输出
    with torch.no_grad():                                                # 教师 / fake / 加噪全在 no_grad 里
        t = sample_timestep(); x_t = add_noise(x_hat, randn_like(x_hat), t)
        grad = compute_kl_grad(x_t, x_hat, t, cond, uncond)
    return 0.5 * F.mse_loss(x_hat.double(), (x_hat.double() - grad.double()).detach())
```

三个关键点：

**① 代理损失为什么对。** `F.mse_loss(x, (x - grad).detach())` 把 `x - grad` 当常数目标，$$\tfrac12\|x-\text{sg}(x-g)\|^2$$ 对 $$x$$ 的梯度恰好是 $$x-(x-g)=g$$（代码里的 `mse_loss` 默认还会除以元素个数，只是一个常数缩放，Adam 对它不敏感）。反向传播把这个 $$g$$ 经过 $$\partial x/\partial\theta$$ 传给学生，就实现了上面的梯度。`.double()` 是 Self-Forcing 作者为了在 bf16 下保证这个小目标差值不被舍入掉，是个值得抄的细节。

**② 为什么不能直接对 `s_real - s_fake` 求导穿过教师。** 有三个独立的原因：

1. **公式里没有对教师求导。** DMD 梯度里的 score 是“预言机”：分布 $$p_\theta$$ 的 score $$\nabla_x\log p_\theta$$ 由 fake score 去近似，并不是某个标量函数的梯度。如果把 `mu_real - mu_fake` 当作损失的一部分让梯度穿过两个网络，反传会得到包含 $$\partial s/\partial x_t$$ 雅可比的另一些项，它们不在推导出的 KL 梯度里，优化的就不再是反向 KL。
2. **学生会去改“评委的判断”。** 梯度如果穿过 fake 网络，学生有一条捷径：不去改自己的样本，而是改变它在 fake 网络输入处的位置让 `mu_fake` 变小，这类对抗样本式的捷径很容易找到。
3. **显存。** 让梯度穿过教师意味着教师的激活全部要保留，而且还要穿过 CFG 的 2–3 次前向和整段视频。教师是最大的网络，`no_grad` 让它只占推理显存。

**③ 归一化的作用。** `norm` 让梯度的量级不依赖于噪声水平和样本，来自 DMD 论文的式 (8) [[1]](#ref-1)。代码里有个 `# TODO: Change the normalizer for causal teacher` 的注释，说明这块在换因果教师时作者自己也没完全定下来。

**多条件 CFG 的位置。** 上面骨架里 `mu_real` 的计算对应单条件 CFG；数字人的三路版本放在第 7.3 节讲，LiveTalk 的 `model/dmd.py` 里就是这样把音频和文本的强度拆开的 [[7]](#ref-7)。

### 4.5 DMD2 的 GAN 损失：接在 Fake Score 的中间特征上

DMD2 [[2]](#ref-2) 的一个设计是：判别器不另起一个大网络，而是**直接复用 fake score 网络的编码器特征**。这一方面省显存（不用再多放一个与 U-Net 同规模的判别器），另一方面这些特征本来就在“区分真假分布的噪声样本”，用来做真假分类很自然。官方代码在 `main/sd_guidance.py::SDGuidance`：

```python
# 在 fake_unet 的 bottleneck 特征后接一个小分类头（SDXL：几层 stride-2 卷积 + GroupNorm + SiLU，输出 1 个 logit）
self.cls_pred_branch = nn.Sequential(Conv2d(1280, 1280, 4, 2, 1), GroupNorm(32, 1280), SiLU(), ..., Conv2d(1280, 1, 1))

def compute_cls_logits(self, image, text_emb, cond):
    if self.diffusion_gan:                                    # 给输入随机加噪（Diffusion-GAN 的做法）
        t = randint(0, self.diffusion_gan_max_timestep, [B])
        image = scheduler.add_noise(image, randn_like(image), t)
    rep = self.fake_unet.forward(image, t, text_emb, ..., classify_mode=True)   # 取中间特征
    return self.cls_pred_branch(rep[-1].float()).squeeze()                      # 只用 bottleneck

# 学生的 GAN 损失（non-saturating）
gen_cls_loss = F.softplus(-logit_on_fake).mean()
# 判别器（fake_unet 的特征 + 分类头）的损失
guidance_cls_loss = F.softplus(logit_on_fake).mean() + F.softplus(-logit_on_real).mean()
```

训练里的挂法（`main/train_sd.py`）：学生的总损失是 `dmd_loss + gen_cls_loss_weight * gen_cls_loss`，fake score 一侧的总损失是 `去噪损失 + guidance_cls_loss_weight * guidance_cls_loss`。SDXL 脚本里 `--gen_cls_loss_weight 5e-3`、`--guidance_cls_loss_weight 1e-2`，同时打开 `--cls_on_clean_image`、`--diffusion_gan`（`diffusion_gan_max_timestep 1000`）。GAN（见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）损失权重很小，它不是主要的训练信号，作用是**把模式寻找的反向 KL 拉回锐度和真实细节**：判别器直接和真实数据比较，纠正 DMD 只能向教师看齐、无法比教师更好的上限。

两点说明：

- 这是 DMD2 在**图像**上的实现。Self-Forcing 仓库的 `configs/self_forcing_dmd.yaml` 里 `distribution_loss: dmd`，没有启用 GAN，但仓库里有 `model/gan.py`、`trainer/gan.py`。我只核对了这些文件存在，没有展开读它们的细节。
- 视频版本里判别器特征的位置要自己选（DiT 没有 U-Net 的 bottleneck）：常见做法是取若干层 transformer block 的输出，对 token 做池化再接分类头。这是需要你自己决定的工程点，仓库没有统一答案。

## 5. Stage 1：双向教师 → 块因果初始化（CausVid 的 ODE 轨迹回归）

### 5.1 为什么不能直接跑 Self-Forcing

直接把双向教师的权重改成块因果、立刻做 Self-Forcing + DMD，通常会失败。原因可以拆成三层（前两层是工程上的直觉，最后一层是 CausVid 论文的经验结论）：

1. **注意力分布突变。** 双向模型的每一层都学会了“看未来”：同一块的 token 对后面所有块的 token 都有大量注意力。改成块因果掩码（见[LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)）后，这部分注意力权重被截掉，剩下的权重重新归一化，每层的输出分布都发生系统性偏移，误差逐层放大。
2. **KV Cache 路径从未被训练过。** 因果推理走的是“只看缓存里的历史”，而教师从来没这样用过。
3. **Self-Forcing 的 rollout 把任何偏差放大。** 学生一开始输出的就是垃圾，之后每一块都以前一块的垃圾为条件；此时教师和 fake score 在垃圾样本上给出的 DMD 梯度没有意义。CausVid 论文的结论是：直接从双向教师开始做 DMD 不稳定，需要一个基于教师 ODE 轨迹的初始化 [[3]](#ref-3)。

所以 Stage 1 的目标很朴素：**用最便宜、最稳定的监督信号，让模型平稳地学会“带着因果掩码、从缓存读历史，也能做对去噪”**。DMD 的分布匹配留给 Stage 2。

LiveAvatar 的 Stage 1 略有不同：它做的是 Diffusion Forcing（见[快速视频扩散篇第 6.2 节](/deep-learning/fast-video-diffusion/#62-diffusion-forcing)）预训练（每块独立噪声 + 块因果掩码 + 标准 flow matching 损失），并额外用“带噪声的运动帧”作为脚手架，使 Stage 2 的收敛快 5 倍 [[5]](#ref-5)。思路相同：先在监督信号下学会因果。

### 5.2 怎么造 ODE 轨迹对

让**冻结的双向教师**（带 CFG）从随机噪声出发，按学生将要使用的几个噪声水平记录中间状态，最后一个是干净 latent。学生的步数表由配置决定：Self-Forcing 的 DMD 配置是 `[1000, 750, 500, 250]`，LiveTalk 的 `configs/ode.yaml` 是 `[1000, 936, 832, 624, 0]`（末尾的 0 是干净终点）。Self-Forcing 的生成脚本 `scripts/generate_ode_pairs.py` 里教师用 48 步采样、CFG 强度默认 6.0（CausVid 的对应脚本：`causvid/models/wan/generate_ode_pairs.py`），再用 `scripts/create_lmdb_iterative.py` 打包成 LMDB。骨架：

```python
@torch.no_grad()
def make_ode_pair(teacher, noise, cond, uncond, student_steps, cfg_scale):
    x = noise                                           # t = 1000 的纯噪声
    traj = [x]                                          # 记录学生要用到的几个噪声水平
    for t, t_next in zip(teacher_timesteps[:-1], teacher_timesteps[1:]):     # 教师自己的 40~50 步
        v_c, v_u = teacher(x, t, cond), teacher(x, t, uncond)
        v = v_u + cfg_scale * (v_c - v_u)               # CFG 在教师侧
        x = x + (t_next - t) * v                        # 一步 ODE
        if t_next in student_steps:                     # 例如 750、500、250、0
            traj.append(x)
    return torch.stack(traj, dim=1)                     # (B, 1+K, F, C, H, W)，从最噪到最干净
```

为什么是**轨迹对**而不是“噪声-干净”两端：学生的每一步输入是某个噪声水平的状态，所以要把整条轨迹上的几个点都存下来，让学生学“从任意一步的状态到最终干净 latent”这个映射。数据量不需要很大：这不是目标分布的拟合，只是一次热启动。

### 5.3 块因果 mask 下的轻量回归

训练循环就是 `model/ode_regression.py`（CausVid：`causvid/ode_regression.py`）的 `generator_loss`：

```python
def ode_regression_loss(G, ode_latent, cond):               # ode_latent: (B, 1+K, F, C, H, W)
    target = ode_latent[:, -1]                              # 终点：干净 latent
    # 每一块随机取一个轨迹位置（同一块内同步，块之间独立）——就是 Diffusion Forcing 的块级独立噪声
    idx = randint(0, K, (B, F // blk)).repeat_interleave(blk, dim=1)
    noisy = torch.gather(ode_latent, 1, idx_expanded).squeeze(1)    # 每块按自己的噪声水平取状态
    t = steps[idx]                                           # (B, F) 每帧对应的时间步
    pred = G(noisy, t, cond)                                 # G 内部用块因果注意力掩码
    mask = (t != 0)                                          # 终点本身没有预测价值，不算损失
    return F.mse_loss(pred[mask], target[mask])
```

两个实现要点：

- **块因果掩码**：同块内双向、块间因果。对每个 token 记它所在块的编号 $$g$$，掩码是 $$M_{ij}=\mathbb 1[g_j\le g_i]$$：

```python
def block_causal_mask(F, blk, S, device):             # S = 每帧 token 数
    g = torch.arange(F * S, device=device) // S // blk  # 每个 token 所在块号
    return g[:, None] >= g[None, :]                     # 查询块 >= 键块
```

  Self-Forcing 里对应 `CausalWanModel._prepare_blockwise_causal_attn_mask`（`wan/modules/causal_model.py`，flex attention 的 block mask）。这个掩码和[流式数字人实现篇第 5 节](/deep-learning/streaming-avatar-from-scratch/#5-模块-2rollingrope3d-与块因果自注意力)的掩码是同一个。
- **每块独立噪声水平**：这使得训练覆盖了“历史块是干净的/中等噪声的，当前块是另一种噪声”的各种组合，就是 Diffusion Forcing 的做法。回归损失只用 MSE，不用分布匹配，所以它**稳定、便宜**：监督信号是确定的，不涉及三个网络互相追逐。

回归完成后保存为 `ode_init.pt`，Stage 2 的 `generator_ckpt` 指向它。**注意 Stage 1 学到的是“教师轨迹上的条件均值”**：这正是第 9 节玩具实验里 MSE 回归学生为什么模糊的原因，也是为什么不能停在这里。

## 6. Stage 2：Self-Forcing 逐块 Rollout 与显存-梯度工程

### 6.1 核心痛点：激活显存随“块数 × 步数”增长

学生要像推理一样逐块生成整段视频，再对整段算 DMD 损失，反向传播要穿过整段 rollout。以 Self-Forcing 的默认配置（21 帧、每块 3 帧、4 步去噪）为例：一次 rollout 有 $$21/3=7$$ 块，每块 4 步，一共 28 次带 KV Cache 的网络前向。如果每一次前向的激活都保留到反向，**激活显存是单次前向的 28 倍**。

粗略量级（Wan 1.3B：hidden 1536，30 层；每块 3 帧 × 1560 个 token = 4680 个查询 token）：一层要为反向存的激活约为 token 数 × hidden × 十几个张量 × 2 B，即约 $$4680\times1536\times2\,\text{B}\times16\approx0.23$$ GB；30 层约 7 GB 一次前向。28 次前向约 190 GB，**单靠加卡很难救**。这是数量级估算，不同实现差几倍，但结论不变：必须在“保留哪些前向的计算图”上动手。

### 6.2 计算图与梯度截断

<figure class="vds">
<svg viewBox="0 0 1040 520" role="img" aria-label="Self-Forcing 逐块 rollout 的计算图与梯度截断">
 <text class="lbl" x="20" y="22">逐块 rollout（以 K = 2 步为例；绿色 = 带梯度的计算图，灰色 = no_grad）</text>
 <g>
  <text class="lbl" x="150" y="48" text-anchor="middle">块 1</text>
  <rect class="io" x="80" y="58" width="140" height="30" rx="6"/><text class="xs" x="150" y="77" text-anchor="middle">噪声 ε₁</text>
  <path class="arr" d="M150 90 V104" marker-end="url(#vh)"/>
  <rect class="io dash" x="50" y="106" width="200" height="50" rx="8"/><text class="sm" x="150" y="128" text-anchor="middle">k=1 · torch.no_grad()</text><text class="xs" x="150" y="144" text-anchor="middle">x̂₁ 不留计算图</text>
  <path class="arr" d="M150 158 V186" marker-end="url(#vh)"/><text class="xs" x="158" y="176">x̂₁.detach() + 新噪声</text>
  <rect class="green" x="50" y="188" width="200" height="56" rx="8" style="stroke-width:2.2"/><text class="sm" x="150" y="210" text-anchor="middle">k=2（退出步）· 带梯度</text><text class="xs" x="150" y="228" text-anchor="middle">只有这一步进 autograd</text>
  <path class="arr g" d="M110 246 V276" marker-end="url(#vh-g)"/>
  <rect class="green" x="50" y="278" width="120" height="34" rx="6"/><text class="sm" x="110" y="299" text-anchor="middle">x̂₁（有图）</text>
  <path class="arr dash" d="M170 295 H196" marker-end="url(#vh)"/><text class="xs" x="172" y="288">detach</text>
  <rect class="warm" x="198" y="270" width="104" height="50" rx="8"/><text class="sm" x="250" y="291" text-anchor="middle">写缓存 K,V</text><text class="xs" x="250" y="307" text-anchor="middle">无梯度（no_grad）</text>
 </g>
 <g>
  <text class="lbl" x="440" y="48" text-anchor="middle">块 2</text>
  <rect class="io" x="370" y="58" width="140" height="30" rx="6"/><text class="xs" x="440" y="77" text-anchor="middle">噪声 ε₂</text>
  <path class="arr" d="M440 90 V104" marker-end="url(#vh)"/>
  <rect class="io dash" x="340" y="106" width="200" height="50" rx="8"/><text class="sm" x="440" y="128" text-anchor="middle">k=1 · torch.no_grad()</text><text class="xs" x="440" y="144" text-anchor="middle">读块 1 的缓存</text>
  <path class="arr" d="M440 158 V186" marker-end="url(#vh)"/><text class="xs" x="448" y="176">x̂₁.detach() + 新噪声</text>
  <rect class="green" x="340" y="188" width="200" height="56" rx="8" style="stroke-width:2.2"/><text class="sm" x="440" y="210" text-anchor="middle">k=2（退出步）· 带梯度</text><text class="xs" x="440" y="228" text-anchor="middle">读块 1 缓存（常数）</text>
  <path class="arr g" d="M400 246 V276" marker-end="url(#vh-g)"/>
  <rect class="green" x="340" y="278" width="120" height="34" rx="6"/><text class="sm" x="400" y="299" text-anchor="middle">x̂₂（有图）</text>
  <path class="arr dash" d="M460 295 H486" marker-end="url(#vh)"/><text class="xs" x="462" y="288">detach</text>
  <rect class="warm" x="488" y="270" width="104" height="50" rx="8"/><text class="sm" x="540" y="291" text-anchor="middle">写缓存 K,V</text><text class="xs" x="540" y="307" text-anchor="middle">无梯度（no_grad）</text>
 </g>
 <g>
  <text class="lbl" x="730" y="48" text-anchor="middle">块 3</text>
  <rect class="io" x="660" y="58" width="140" height="30" rx="6"/><text class="xs" x="730" y="77" text-anchor="middle">噪声 ε₃</text>
  <path class="arr" d="M730 90 V104" marker-end="url(#vh)"/>
  <rect class="io dash" x="630" y="106" width="200" height="50" rx="8"/><text class="sm" x="730" y="128" text-anchor="middle">k=1 · torch.no_grad()</text><text class="xs" x="730" y="144" text-anchor="middle">读块 1–2 的缓存</text>
  <path class="arr" d="M730 158 V186" marker-end="url(#vh)"/><text class="xs" x="738" y="176">x̂₁.detach() + 新噪声</text>
  <rect class="green" x="630" y="188" width="200" height="56" rx="8" style="stroke-width:2.2"/><text class="sm" x="730" y="210" text-anchor="middle">k=2（退出步）· 带梯度</text><text class="xs" x="730" y="228" text-anchor="middle">读块 1–2 缓存（常数）</text>
  <path class="arr g" d="M690 246 V276" marker-end="url(#vh-g)"/>
  <rect class="green" x="630" y="278" width="120" height="34" rx="6"/><text class="sm" x="690" y="299" text-anchor="middle">x̂₃（有图）</text>
 </g>
 <path class="arr w" d="M302 295 H320 V216 H338" marker-end="url(#vh-w)"/><path class="arr w" d="M320 216 V131 H338" marker-end="url(#vh-w)"/>
 <text class="xs" x="326" y="256" style="fill:#b5651d">✂</text><text class="xs" x="326" y="269" style="fill:#b5651d">无梯度</text>
 <path class="arr w" d="M592 295 H610 V216 H628" marker-end="url(#vh-w)"/><path class="arr w" d="M610 216 V131 H628" marker-end="url(#vh-w)"/>
 <text class="xs" x="616" y="256" style="fill:#b5651d">✂</text><text class="xs" x="616" y="269" style="fill:#b5651d">无梯度</text>
 <rect class="violet" x="20" y="396" width="780" height="54" rx="10"/>
 <text class="lbl" x="410" y="420" text-anchor="middle">整段 rollout：x̂ = concat(x̂₁, x̂₂, …, x̂₇)　(B, F, C, H, W)</text><text class="sm" x="410" y="438" text-anchor="middle">统一加噪 → 送入 Teacher 与 Fake Score（均 no_grad）→ 得到 g → 代理损失 L</text>
 <path class="arr" d="M80 314 V394" marker-end="url(#vh)"/><path class="arr" d="M370 314 V394" marker-end="url(#vh)"/><path class="arr" d="M660 314 V394" marker-end="url(#vh)"/>
 <path class="arr r dash" d="M140 394 V316" marker-end="url(#vh-r)"/><path class="arr r dash" d="M430 394 V316" marker-end="url(#vh-r)"/><path class="arr r dash" d="M720 394 V316" marker-end="url(#vh-r)"/>
 <text class="xs red" x="146" y="368">∂L/∂x̂ᵦ</text><text class="xs red" x="436" y="368">∂L/∂x̂ᵦ</text><text class="xs red" x="726" y="368">∂L/∂x̂ᵦ</text>
 <rect class="blue" x="850" y="330" width="170" height="104" rx="10"/><text class="lbl" x="935" y="356" text-anchor="middle">Teacher + Fake</text><text class="sm" x="935" y="376" text-anchor="middle">对整段 x̂ 各前向一次</text><text class="sm" x="935" y="394" text-anchor="middle">教师含 CFG 2–3 次调用</text><text class="sm" x="935" y="412" text-anchor="middle">全部 no_grad</text>
 <path class="arr" d="M802 424 H848" marker-end="url(#vh)"/>
 <rect class="green" x="850" y="190" width="170" height="64" rx="10"/><text class="sm" x="935" y="214" text-anchor="middle">g = (μ_fake − μ_real)/norm</text><text class="sm" x="935" y="234" text-anchor="middle">L = ½‖x̂ − sg(x̂ − g)‖²</text>
 <path class="arr" d="M935 330 V256" marker-end="url(#vh)"/>
 <path class="arr r dash" d="M850 226 H826 V438 H802" marker-end="url(#vh-r)"/>
 <text class="xs" x="20" y="476">反向传播时，红色梯度只到达每一块的退出步（绿色）；橙色 KV 通路不带梯度，所以梯度不会沿缓存流回更早的块。</text>
 <text class="xs" x="20" y="494">计算图的深度因此只是「一块一步」，7 块的图是并列的、互不相连的 7 棵小图，而不是一条 28 层的长链。</text>
</svg>
<figcaption><b>图 3　Self-Forcing 的计算图与梯度截断。</b> 每块去噪时，前面的步在 <code>no_grad</code> 下做，只有退出步进入 autograd；写缓存是不带梯度的，后一块读到的历史是常数。最后把所有块的输出拼成整段，一次性送给教师和 fake score，梯度沿 x̂ 回到各块的退出步。</figcaption>
</figure>

### 6.3 逐行代码：三件套

下面是 `pipeline/self_forcing_training.py::SelfForcingTrainingPipeline.inference_with_trajectory` 的骨架（对源码做了精简，保留所有影响显存和梯度的行；`G` 是学生，`kv` 是每层 `{"k","v","local_end_index","global_end_index"}` 的预分配缓存）：

```python
def rollout(G, noise, cond, steps, blk, ctx_noise=0, grad_last_frames=21):
    B, F, C, H, W = noise.shape
    kv = init_kv_cache(B)                                   # 预分配，不是 torch.cat 增长
    out = torch.zeros_like(noise)
    n_blocks = F // blk
    exit_k = sample_exit_flags(n_blocks, len(steps))        # ① 随机退出步，先在 rank 0 采样再 broadcast
    start_grad = F - grad_last_frames                       # 只有最后 21 帧所属的块才保留梯度

    for b in range(n_blocks):
        s = b * blk
        x = noise[:, s:s + blk]
        for k, t in enumerate(steps):
            is_exit = (k == exit_k[b])
            if not is_exit:                                  # ① 前 k-1 步：no_grad，只为得到退出步的输入
                with torch.no_grad():
                    x0 = G(x, t, kv_cache=kv, start=s, **cond)
                    x = add_noise(x0, randn_like(x0), steps[k + 1])
            else:                                            # ① 退出步：只有这一步开梯度
                if s < start_grad:
                    with torch.no_grad(): x0 = G(x, t, kv_cache=kv, start=s, **cond)
                else:
                    x0 = G(x, t, kv_cache=kv, start=s, **cond)
                break
        out[:, s:s + blk] = x0                               # ③ 整段拼起来，计算图保留着

        # ② 写缓存：用「自己生成的块」重算一次，并且不带梯度
        x_ctx = add_noise(x0, randn_like(x0), ctx_noise)     # ctx_noise = 0 → 干净历史
        with torch.no_grad():
            G(x_ctx, ctx_noise, kv_cache=kv, start=s, **cond)   # 覆盖本块在缓存里的槽位
    return out                                               # ③ 返回给 DMD 损失
```

下面逐个拆开三件套。

**① 随机退出步（前 $$k^\star-1$$ 步 `no_grad`，只有第 $$k^\star$$ 步带梯度）。** 前面的步要运行才能得到退出步的输入，但不需要为它们存计算图，所以放在 `torch.no_grad()` 里。它们的输出 `x0` 做加噪时没有梯度，所以退出步的输入 `x` 是一个叶子张量，梯度也不会传回前面的步。每次迭代的 $$k^\star$$ 是随机的，因此长期来看**所有步都有机会被训练到**，但每一次迭代里计算图只有一步深：图 3 里每一块只有绿色的那一步。两个实现细节：

- `generate_and_sync_list` 先在 rank 0 采样 `torch.randint(0, num_steps, (num_blocks,))`，再 `dist.broadcast` 到所有卡。**所有卡必须用同一个退出步**：因为 FSDP 在每个前向里要对参数做 all-gather，不同卡走不同路径会导致集合通信死锁。
- 代码同时支持两种采样：`same_step_across_blocks=False` 时每块各自采样 $$k^\star$$；官方默认 `same_step_across_blocks=True`，即**整段 rollout 的所有块共用同一个退出步 `exit_flags[0]`**。这样做的好处是后面算 DMD 的时间步范围时，整段视频处于同一个噪声水平，可以直接用 `denoised_timestep_from/to` 约束 DMD 的采样噪声（`ts_schedule` 开启时）。

**② 写回 KV Cache 时不带梯度。** 这是第二件“省显存 + 截断梯度”的事。官方实现不是写 `.detach()`，而是**另起一次 `no_grad` 前向覆盖缓存槽位**（源码注释：“rerun with timestep zero to update the cache”）。原因藏在 `CausalWanSelfAttention.forward`（`wan/modules/causal_model.py`）里：带 `kv_cache` 的前向会把当前块的 `roped_key`、`v` **原地写进缓存**；退出步那次前向是带梯度的，写进去的张量是挂着 autograd 的。紧接着的 `no_grad` 重算用相同的 `current_start` 把同一个槽位**覆盖成无梯度的值**，下一块读到的就是常数。结果等价于对写缓存的值做 `.detach()`，但还多了两个好处：

1. **“看到自己生成的误差”这件事被完整保留**：缓存里是学生自己生成的块（再加 `context_noise`）重新编码的 K/V，不是教师或真值。这正是 Self-Forcing 要对齐的推理分布，截断的只是梯度，不是输入。
2. **缓存里是干净（或指定噪声水平）的 K/V**，与推理时完全一致。

如果你自己写一个没有第二次前向的版本（例如第 7.2 节的 History Corrupt），就**必须显式 `k.detach()`、`v.detach()`**，否则下一块的注意力会沿缓存把梯度传回更早的块，计算图重新连成长链，显存又回到 28 倍。

**③ 整段拼起来统一送入 Teacher 与 Fake Score。** `out[:, s:s+blk] = x0` 保留了每块退出步的计算图。`generator_loss`（`model/dmd.py`）拿到 `pred_image` 之后调用 `compute_distribution_matching_loss`：对整段 `x̂` 一次性加噪，一次性前向教师（CFG 2 次）和 fake score（1 次），`no_grad`，得到 `grad`，再用代理损失把它传回 `x̂`，最后经 `out` 分发到每一块的退出步。教师看到的是**完整 21 帧**的视频，所以评价的是整段的长程一致性，而不是逐块评价。

**还有一个容易漏掉的显存开关**：`start_gradient_frame_index = num_output_frames - 21`，只有最后 21 帧所属的块才用 `torch.set_grad_enabled` 保留梯度，更早的块（当 rollout 比 21 帧长时）即使是退出步也在 `no_grad` 下运行。这让 rollout 长度可以超过梯度窗口，用来训练更长的视频。

### 6.4 这三件套省了多少

| 方案 | 保留的前向计算图数 | 备注 |
|---|---|---|
| 全链保留（朴素） | $$7\times4=28$$ | 每块每步都进 autograd，跨块还通过缓存相连 |
| 只在块内截断，保留每步 | $$7\times4$$ 棵小图 | 缓存无梯度，但每块 4 步都留图 |
| **随机退出步 + 缓存无梯度** | $$7$$ 棵小图 | 每块只留 1 步，Self-Forcing 的做法 |
| 再加块级梯度重放（DynaForcing） | 峰值 1 棵 | 见下 |

DynaForcing [[6]](#ref-6) 在此基础上又做了一步**图剪枝 + 块级梯度重放**：既然跨块没有梯度，就可以先在 `no_grad` 下把整段 rollout 跑完，把每块的中间结果和缓存存起来；然后**逐块重放**——对每块重新打开梯度、用保存的中间结果前向一次、累积该块的 DMD 梯度，再释放。峰值激活显存降为约 $$1/K$$（$$K$$ 是块数），代价是多做 $$K$$ 次前向，论文报告单步耗时增加约 1.5 倍，而训练所需的 GPU 从 128 张降到 8 张。这对资源受限的复现特别有用。

## 7. 音频驱动数字人蒸馏的三个特有坑

数字人有三个与通用视频蒸馏不同的坑。理论层面的讨论见[音频驱动口型篇第 9.4 节](/deep-learning/audio-driven-lipsync/#94-dynamic-collapse为什么蒸馏后嘴型和动作变小)，这里只给**代码改哪里**。

### 7.1 Dynamic Collapse：动作与口型变僵

**现象**：蒸馏后画面更清晰，但嘴型和表情幅度变小。**原因**有两个 [[6]](#ref-6)：DMD 最小化反向 KL，偏向“找模式”，静止的人脸是一个高密度、易拟合的模式；Self-Forcing 的缓存全由学生自己生成，一旦某块动得少，后面所有块都以静止的历史为条件，形成正反馈。一维的最小例子见音频口型篇：目标有“小动作窄峰”和“大动作宽峰”时，反向 KL 的最优解会锁在窄峰上。第 9 节的玩具里四个峰一样宽、一样高，所以 DMD 学生没有丢峰，这个现象在那里观察不到。

**解法一：Hybrid Forcing（DynaForcing 的数据级锚定）。** 在 rollout 的**起点**上，以概率 $$p_{\text{data}}$$ 把纯噪声换成“加了噪的真值 latent”，其余照常 [[6]](#ref-6)：

```python
def make_rollout_start(gt_latent, steps, p_data=0.3):          # gt_latent: 真实音画对的 latent
    z = torch.randn_like(gt_latent)                              # 默认：纯噪声起点
    if random.random() < p_data:                                 # 每个样本整体决定（所有块同一模式）
        k0 = random.randrange(len(steps))                        # 从学生的 K 个噪声水平里随机一个
        z = add_noise(gt_latent, torch.randn_like(gt_latent), steps[k0])
    return z                                                     # 喂给 rollout(...)；缓存仍然只用学生自己的输出
```

要点：KV Cache 仍然是学生自己生成的（保持训练-推理对齐），真值只出现在**起点**，给 DMD 梯度一个“有动作的方向”；`p_data=0.3` 在论文的扫描里综合最好，调小画质略升但口型和动态下降，调大动态继续升但开始牺牲画质 [[6]](#ref-6)。

**解法二：动态奖励加权。** 在 DMD 梯度上乘一个不回传的奖励因子，高动态样本的梯度被放大、近静止样本的被压低 [[6]](#ref-6)：

```python
r = sync_conf_normed * 1.0 + exp_var_normed * 0.5      # 论文：SyncNet 同步置信度（权重 1.0）+ 表情方差（权重 0.5）
w = torch.exp(alpha * r.detach())                       # α = 0.1 最平衡；> 0.2 会让画质下降
loss = 0.5 * F.mse_loss(x_hat, (x_hat - w * grad).detach())    # 其他部分和第 4.4 节完全一样
```

**解法三：真值回归项。** 一个更朴素的做法是给学生的总损失加一项“在真实音画对上的回归”：

```python
# 简化写法（本文的建议，不是某个仓库的实现）
t = steps[randrange(len(steps))]
x_t = add_noise(gt_latent, randn_like(gt_latent), t)            # 真实视频加噪
loss_total = loss_dmd + lam_reg * F.mse_loss(G(x_t, t, cond_gt), gt_latent)   # 在真实动作上监督一把
```

DMD 论文本身就有一个回归正则项（学生输出对教师配对样本的回归 [[1]](#ref-1)），用意相同：防止学生远离真实动作。代价是 $$\lambda_{\text{reg}}$$ 太大会让 2 步学生又滑回“条件均值”（第 9 节图 4(b)）。

**解法四：DMD2 的 GAN 损失。** 第 4.5 节的判别头直接用真实视频作为正样本，能把反向 KL 丢掉的细节拉回来；它对动态幅度的作用来自“真实视频里有动作，静止的假样本会被判别器识别”。

### 7.2 长时漂移与 History Corrupt：只改两处

LiveAvatar 的发现是：蒸馏时缓存里存**带噪**的历史，反而让模型能在训练只有几秒的情况下稳定生成上万秒 [[5]](#ref-5)。直觉是高斯噪声像一个低通滤波器，把累积的高频伪影滤掉，只保留低频的运动信息；身份和外观由常驻的 sink 帧负责。改动就是对第 6.3 节的 rollout 循环做**两处**修改：

```python
for b in range(n_blocks):
    ...
    for k, t in enumerate(steps):
        ...
        x0 = G(x, t, kv_cache=kv[k], start=s, **cond)            # 改动 2：每个去噪步各用一份缓存 kv[k]，
        ...                                                        #          缓存里的历史与当前块「同噪声级」
    out[:, s:s+blk] = x0

    # ---- 改动 1：删除下面整段「干净缓存刷新」----
    # x_ctx = add_noise(x0, randn_like(x0), ctx_noise)
    # with torch.no_grad(): G(x_ctx, ctx_noise, kv_cache=kv, start=s, **cond)
    # ------------------------------------------------------------
    # 退出步那次前向已经把「带噪的」K/V 写进了缓存，但它是带梯度的，必须断开：
    for layer in kv[k_exit]: layer["k"].detach_(); layer["v"].detach_()   # 或写缓存时直接 k.detach()
```

**改动 1：去掉 $$t=0$$ 的干净缓存刷新**，每块少一次前向（5 次变 4 次，LiveAvatar 论文里 NFE 从 5 降到 4）；**改动 2：缓存里存的是当前去噪步（带噪）的特征，并且要在写入时断开梯度**。LiveAvatar 的论文表述是“去噪每个块时，模型读的是前面块在**同一个时间步**的 KV”，所以每个去噪步各有一份缓存；它的推理代码 `liveavatar/models/wan/causal_s2v_pipeline.py` 里，去噪循环对第 `i` 步使用 `self.kv_cache1[str(i+1)]`，也就是每个去噪步各有一份缓存，`causal_s2v_pipeline_tpp.py` / `causal_s2v_pipeline_tpp_blockwise.py` 在此基础上做流水线并行（Timestep-forcing Pipeline Parallelism，见[大规模训练第 8 节](/deep-learning/large-scale-training/#8-流水线并行)）。**LiveAvatar 目前只放了推理代码，训练代码尚未发布**，所以这里的两处改动是根据论文和推理实现整理出来的，不是官方训练脚本的拷贝。

两点提醒：

- **改动 2 里的 `detach` 是真正有作用的**。第 6.3 节的官方 rollout 靠 `no_grad` 重算覆盖了缓存槽，天然无梯度；去掉那次重算之后，退出步写入的带梯度 K/V 会留在缓存里，必须手动断开，否则梯度沿缓存传回更早的块。
- **静态场景先验**：History Corrupt、Adaptive Attention Sink 和 Rolling RoPE（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）都依赖数字人场景“主体和背景基本不变”，场景剧烈变化时可能不适用，这是论文自己承认的局限 [[5]](#ref-5)。

### 7.3 多条件 CFG 的蒸馏权重怎么选

教师侧的多条件 CFG（参考图 $$r$$ 与音频 $$a$$，式见[快速视频扩散篇第 3.2 节](/deep-learning/fast-video-diffusion/#32-多条件-cfg)）要对 `mu_real` 做：

$$
\mu_{\text{real}}=\mu(\varnothing,\varnothing)+s_r\big[\mu(r,\varnothing)-\mu(\varnothing,\varnothing)\big]+s_a\big[\mu(r,a)-\mu(r,\varnothing)\big].
$$

LiveTalk 的 `model/dmd.py` 正是这么写的（那里把参考图/文本一路叫 text，音频一路叫 audio）[[7]](#ref-7)：

```python
# LiveTalk model/dmd.py::_compute_kl_grad 的骨架
mu_c  = real_score(x_t, cond_full, t)            # (参考/文本, 音频) 全条件
mu_r  = real_score(x_t, cond_no_audio, t)        # 只有参考/文本，音频置空
mu_u  = real_score(x_t, uncond, t)               # 全空
mu_real = mu_u + real_guidance_scale * (mu_r - mu_u) + real_audio_guidance_scale * (mu_c - mu_r)
# fake_score 侧的两个系数默认取 0：fake_guidance_scale = fake_audio_guidance_scale = 0
```

对应配置 `configs/dmd.yaml`：`real_guidance_scale: 5`、`real_audio_guidance_scale: 5`、`fake_guidance_scale: 0`、`fake_audio_guidance_scale: 0`。LiveAvatar 的 `liveavatar/configs/s2v_causal_sft.yaml`（Stage 1 的训练配置）里验证采样用的 `valid_scale_guidance` 也是 5。三次调用可以拼成一个 3B 的 batch 做一次前向，省掉三次 kernel 启动。

**$$s_r$$ 和 $$s_a$$ 对学生的直接影响**，下面这些规律来自 CFG 的一般性质和实践经验，不是某篇论文给出的定量结论，需要在你自己的数据上验证：

| 调整 | 对学生的口型 | 对学生的身份 | 副作用 |
|---|---|---|---|
| $$s_a$$ 调大 | 口型更大更同步，对音频更敏感 | 几乎不变 | 过大会夸张、抖动、纹理过饱和；教师的 $$\mu_{\text{real}}$$ 偏离数据流形，反向 KL 的学生会比教师锁得更死 |
| $$s_a$$ 调小 | 口型变弱，与音频的对应变松 | 不变 | 接近静止，与 Dynamic Collapse 叠加 |
| $$s_r$$ 调大 | 动作被“参考图的姿势”拉住，幅度变小 | 更像参考图 | 过大是复制粘贴参考图，动态下降 |
| $$s_r$$ 调小 | 动作更自由 | 身份漂移，长时更容易崩 | 与参考锚点常驻 + sink 的作用互相抵消 |

选法的三条建议：

1. **先在教师上扫**：用离线教师（40 步、真 CFG）在验证集上扫 $$(s_r,s_a)$$，用同步指标（如 SyncNet 的置信度）、身份相似度和动态幅度三个指标选出帕累托最优的一组，再把它固定为蒸馏时的 `real_*_guidance_scale`。蒸馏之后无法再调。
2. **只有一个方向要提防：$$s_a$$ 不要比教师最优值大。** 学生用反向 KL，本身就比教师更“极端”，在已经偏强的 guidance 上再被放大，更容易过饱和。
3. **fake 一侧保持 0**：fake score 描述的是“学生当前输出的分布”，它没有 guidance；让 `fake_*_guidance_scale` 非零等于人为改变学生的分布，会让真假 score 的差混入与学生无关的方向。

## 8. Stage 3：4-bit 量化感知训练（QAT）与部署收尾

### 8.1 为什么 2 步学生直接做 PTQ 容易出格子纹和色彩漂移

训练后量化（PTQ）把训练好的 FP 权重直接压到 4 位。对多步扩散模型，4-bit PTQ 已经有明显损失；对 2 步学生更严重，原因有三：

1. **没有后续步来纠错。** 40 步教师每一步的量化误差都会被后面几十步“当作噪声”再去噪一次；2 步学生的第 2 步输出就是最终画面，误差直接显示出来。
2. **误差会进入 KV Cache 并在块间累积。** 量化误差改变了每块写进缓存的 K/V，下一块读到的是带误差的历史（History Corrupt 的带噪缓存能缓解，但不能消除）。
3. **激活里有离群值。** 4-bit 的取值只有 16 档，一个离群值就能把整行激活的缩放因子拉大，让其余值全落在 0 附近；这类误差常常在空间上呈周期结构，看起来像格子纹、色块和整体偏色。这是常见的现象描述，具体成因取决于模型，没有一个统一的论文结论。

第 9 节的玩具实验把这个现象缩到最小：同一个 2 步 DMD 学生，朴素 W4A4 PTQ 后输出落到 85% 的空白区，轻量 QAT 之后恢复到接近 FP 学生的水平。

### 8.2 Fake Quantization + STE：最小 PyTorch 实现

假量化的思路：**前向按 4 位舍入（让网络“看到”量化误差），反向假装舍入不存在（让梯度能流过去）**。舍入函数几乎处处导数为 0，直接反传梯度是 0；STE [[9]](#ref-9) 的做法是反向时把舍入当恒等映射，即 $$\partial Q_b(x)/\partial x\approx1$$。

```python
def fake_quant(x, bits, per_channel=False):
    qmax = 2 ** (bits - 1) - 1                                       # 4 bit → 7，取值 [-8, 7]
    amax = x.detach().abs().amax(dim=1, keepdim=True) if per_channel else x.detach().abs().max()
    scale = amax.clamp_min(1e-8) / qmax                              # s_w = max|x| / qmax（不回传梯度）
    q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale # 量化再还原：仍是浮点，但只有 2^b 个取值
    return x + (q - x).detach()                                      # STE：前向 = q，反向 = 恒等

class QLinear(nn.Linear):
    bits = 0                                                          # 0 = 全精度
    def forward(self, x):
        if self.bits == 0: return super().forward(x)
        xq = fake_quant(x, self.bits, per_channel=True)               # 激活：逐 token 动态缩放（dim=1 取 max）
        wq = fake_quant(self.weight, self.bits, per_channel=True)     # 权重：逐输出通道缩放
        return F.linear(xq, wq, self.bias)                            # 仍用浮点矩阵乘模拟，部署时换成低位 kernel
```

最后一行 `x + (q - x).detach()` 是 STE 的标准写法：前向值恒等于 `q`（因为 `x + q - x = q`），反向时 `(q - x).detach()` 是常数，梯度就是对 `x` 的恒等映射。几点实现细节：

- **缩放因子不回传梯度**：用 `x.detach()` 计算。需要学习缩放（LSQ 一类做法）或做百分位裁剪时，要为被裁剪的元素把梯度置 0（`torch.where(x.abs() <= clip, g, 0)`）。上面用 min-max 缩放，没有元素被裁剪，所以不需要掩码。
- **权重逐通道、激活逐 token**：粒度越细离群值的伤害越小。第 9 节的 PTQ 对比实验里，把激活从“逐张量一个缩放”改成“逐 token 一个缩放”，W4A4 PTQ 的误差才从完全崩坏降到可以被 QAT 救回来的水平。
- **敏感层保留高精度**：第一层和最后一层的输入输出、`adaLN` 调制、LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）、softmax（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）通常保留 8 位或 FP16；玩具里也保留了第一层的 8 位输入。
- **真实部署的格式**：NVFP4 是每 16 个数共享一个 FP8 缩放因子（再加张量级缩放）的 4 位浮点，比整数 INT4 更能容忍离群值，SVDQuant 则用一个低秩分支吸收离群值，见[快速视频扩散篇第 8.1 节](/deep-learning/fast-video-diffusion/#81-4-bit-量化感知训练qat)。QAT 里的假量化应该模仿你最终部署的格式，否则训练和部署的误差不一致。

<figure class="vds">
<svg viewBox="0 0 1040 360" role="img" aria-label="QAT：以 FP 学生为教师的轻量蒸馏与 STE">
 <rect class="io" x="20" y="130" width="150" height="56" rx="8"/><text class="sm" x="95" y="152" text-anchor="middle">同一个 z、同一个</text><text class="sm" x="95" y="168" text-anchor="middle">再加噪声 ε₂</text>
 <path class="arr a" d="M172 148 L222 82" marker-end="url(#vh-a)"/>
 <path class="arr w" d="M172 170 L222 244" marker-end="url(#vh-w)"/>
 <rect class="blue" x="224" y="40" width="220" height="86" rx="10"/><text class="lbl" x="334" y="66" text-anchor="middle">FP 学生（冻结）</text><text class="sm" x="334" y="86" text-anchor="middle">第 8 节之前训好的 2 步学生</text><text class="sm" x="334" y="104" text-anchor="middle">no_grad，只当「教师」</text>
 <rect class="warm" x="224" y="200" width="220" height="86" rx="10" style="stroke-width:2.2"/><text class="lbl" x="334" y="226" text-anchor="middle">假量化学生（可训练）</text><text class="sm" x="334" y="246" text-anchor="middle">从 FP 学生拷贝；每个线性层</text><text class="sm" x="334" y="264" text-anchor="middle">W4 / A4 + STE</text>
 <path class="arr a" d="M446 83 H506" marker-end="url(#vh-a)"/>
 <path class="arr w" d="M446 243 H506" marker-end="url(#vh-w)"/>
 <rect class="io" x="508" y="64" width="120" height="40" rx="8"/><text class="sm" x="568" y="89" text-anchor="middle">x_fp（2 步输出）</text>
 <rect class="io" x="508" y="224" width="120" height="40" rx="8"/><text class="sm" x="568" y="249" text-anchor="middle">x_q（2 步输出）</text>
 <path class="arr" d="M630 84 L690 140" marker-end="url(#vh)"/><path class="arr" d="M630 244 L690 188" marker-end="url(#vh)"/>
 <rect class="green" x="692" y="124" width="190" height="80" rx="10"/><text class="lbl" x="787" y="150" text-anchor="middle">L = ‖x_q − x_fp‖²</text><text class="sm" x="787" y="170" text-anchor="middle">轻量蒸馏损失</text><text class="sm" x="787" y="188" text-anchor="middle">可加小权重 DMD</text>
 <path class="arr r dash" d="M692 190 H660 V320 H334 V288" marker-end="url(#vh-r)"/>
 <text class="xs red" x="350" y="336">梯度穿过 round（STE：∂Q/∂x ≈ 1）更新量化学生的 FP 主权重</text>
 <rect class="box" x="906" y="64" width="120" height="204" rx="10"/>
 <text class="lbl" x="966" y="90" text-anchor="middle">QLinear</text>
 <text class="mono" x="966" y="114" text-anchor="middle">s = max|w|/7</text>
 <text class="mono" x="966" y="134" text-anchor="middle">q = round(w/s)</text>
 <text class="mono" x="966" y="154" text-anchor="middle">clamp(−8, 7)</text>
 <text class="mono" x="966" y="174" text-anchor="middle">w_q = q · s</text>
 <text class="mono" x="966" y="204" text-anchor="middle">forward: w_q</text>
 <text class="mono" x="966" y="224" text-anchor="middle">STE: ∂w_q/∂w = 1</text>
 <text class="xs" x="966" y="250" text-anchor="middle">x + (q − x).detach()</text>
</svg>
<figcaption><b>图 4　QAT 的轻量蒸馏。</b> 同一个噪声、同一个再加噪，FP 学生的输出当作目标，假量化学生去对齐。因为目标是“FP 学生自己”，不需要真实视频，也不需要教师和 fake score，每步只多一份冻结的 FP 学生。</figcaption>
</figure>

### 8.3 QAT 微调：用轻量蒸馏损失恢复画质

QAT 的训练目标不是“重新训练一个学生”，而是**让量化后的学生输出尽量等于 FP 学生的输出**：

```python
def qat_step(G_fp, G_q, noise, cond, opt):
    n2 = torch.randn_like(noise)                         # 两个学生必须共享所有随机数（含 2 步之间的再加噪）
    with torch.no_grad():
        x_fp = two_step_rollout(G_fp, noise, n2, cond)   # FP 学生的输出作为目标（逐块 rollout 时 KV 也各用各的）
    x_q = two_step_rollout(G_q, noise, n2, cond)         # 假量化学生
    loss = F.mse_loss(x_q, x_fp)                         # 可再加 0.1 × DMD 损失，防止偏离分布
    opt.zero_grad(); loss.backward(); opt.step()
```

几个关键点：

- **目标是 FP 学生，不是教师。** FP 学生已经是蒸馏的最终结果，QAT 的任务只是“别比它差”，所以不需要再动用教师和 fake score，训练便宜得多：只比推理多一份梯度和优化器状态。
- **必须共享随机数。** 2 步学生中间有一次再加噪，如果两个学生各抽各的噪声，MSE 里混入的是噪声差而不是量化误差。逐块 rollout 时要连带共享各块的噪声。
- **逐块 rollout 要让量化学生用自己的 KV Cache。** 这样它学到的是对“自己带量化误差的历史”做出正确的补偿，和 Self-Forcing 的思路一致。
- **步数很少就够**：量化学生是从 FP 学生拷贝来的，只需要在几百到几千步里适应量化噪声。学习率远小于 Stage 2。第 9 节里 600 步 QAT 就把 PTQ 的输出误差降低到约 1/13。

### 8.4 部署收尾

量化之后的收尾工作与蒸馏算法本身关系不大，列出来方便对照：

- **CUDA Graph 与固定形状**：每块固定帧数、固定长度的 KV Cache，正好满足 CUDA Graph 对形状的要求；录制前要把输入拷进固定的缓冲区（[快速视频扩散篇第 8.2 节](/deep-learning/fast-video-diffusion/#82-cuda-graph-与融合-kernel)）。
- **融合 kernel**：把 adaLN（见[DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）调制、量化/反量化、激活函数合并，减少显存读写。
- **LoRA 合并**：LiveAvatar 的推理优化里包含 LoRA 权重合并和 FP8 量化 [[5]](#ref-5)。**合并 LoRA 之后要重新量化**，并且换说话人要重建整个缓存，包括 sink。
- **量化只收益于瓶颈**：小 batch 时受显存带宽限制，降低权重位宽收益最大；大 batch 时受算力限制，激活也要量化并用低精度 tensor core 才有收益。

## 9. CPU 玩具实验：MSE 回归、DMD、PTQ 与 QAT

前面的结论都可以在一个二维玩具上直接看见。代码是 `code/avatar/distill_dmd_toy.py`，纯 PyTorch，CPU 上约 11 秒。

### 9.1 实验设置

- **目标分布**：二维平面上半径为 2 的圆环上均匀放 4 个高斯峰（$$\sigma=0.12$$），模拟“同一段音频对应几种都合理的动作”。
- **教师**：3 层、128 宽的 MLP，flow matching 训练 2500 步，采样用 20 步 Euler。
- **学生 A：纯 MSE 轨迹回归的 2 步学生**。用教师造一小批（40 对）ODE 轨迹对，在 $$t=1.0$$ 和 $$t=0.75$$ 两个噪声水平上回归干净样本（CausVid Stage 1 的缩小版）。数据少是刻意的：真实的 ODE 对也只是视频空间里极稀疏的采样。
- **学生 B：DMD 的 2 步学生**。从学生 A 初始化，用三网络交替训练：冻结教师、可训练学生、在线 fake score（从教师拷贝），TTUR 5:1（fake 每次迭代更新、学生每 5 次一次），学生用第 6 节的**随机退出步**（2 步里随机选 1 步带梯度），代理损失是 `0.5 * F.mse_loss(x, (x - grad).detach())`，梯度带归一化，每个学生样本平均 4 个噪声水平以降低方差。
- **量化**：对学生 B 做 W4A4 假量化（权重逐通道、激活逐 token，STE，第一层输入保留 8 位）。PTQ 直接打开假量化；QAT 微调 600 步，损失是对齐 FP 学生的 2 步输出（第 8.3 节）。

核心代码（DMD 一步，对应第 4 节）：

```python
exit_k = int(torch.randint(0, 2, ()))                    # 随机退出步：只有这一步带梯度
x = student_rollout(G, torch.randn(bs, 2), exit_k=exit_k)
with torch.no_grad():
    t = torch.rand(bs, 1) * 0.96 + 0.02
    xt = (1 - t) * x + t * torch.randn_like(x)
    mu_real = xt - t * teacher(xt, t)                    # x0 = x_t - t·v（flow matching）
    mu_fake = xt - t * fake(xt, t)
    grad = (mu_fake - mu_real) / (x - mu_real).abs().mean(1, keepdim=True)
loss_g = 0.5 * F.mse_loss(x, (x - grad).detach())        # 代理损失
```

### 9.2 结果

运行 `python code/avatar/distill_dmd_toy.py` 的输出（种子固定，可复现）：

```text
model                         blank%  SW1->data  mode occupancy
Teacher (20-step)                3.8      0.043  [0.25, 0.24, 0.23, 0.24]
MSE regression (2-step)         35.8      0.183  [0.18, 0.21, 0.1, 0.15]
DMD (2-step)                    15.4      0.074  [0.21, 0.21, 0.22, 0.21]
DMD W4A4 PTQ                    84.6      0.538  [0.03, 0.02, 0.05, 0.05]
DMD W4A4 QAT                    21.6      0.116  [0.2, 0.19, 0.2, 0.19]
output MSE vs FP DMD student (same z, same noise): PTQ=0.8779  QAT=0.0655
```

其中 `blank%` 是离所有真实峰都超过 $$4\sigma$$ 的样本比例（“落到空白区”），`SW1` 是到真实分布的切片 Wasserstein-1 距离，`mode occupancy` 是四个峰各自占的样本比例（理想值约 0.25）。

<figure class="vds">
<img src="/deep-learning/assets/video-distillation-from-scratch/dmd_vs_regression_2step.png" alt="四联对比：教师、MSE 回归 2 步学生、DMD 2 步学生、4-bit 量化的输出误差"/>
<figcaption><b>图 5　(a) 教师；(b) MSE 回归 2 步学生；(c) DMD 2 步学生；(d) 同一个 DMD 学生上 PTQ 与 QAT 的输出误差。</b> 灰点是真实数据，叉是 4 个真实峰。</figcaption>
</figure>

<figure class="vds">
<img src="/deep-learning/assets/video-distillation-from-scratch/ptq_vs_qat_scatter.png" alt="同一个 DMD 学生的 FP、W4A4 PTQ 与 W4A4 QAT 输出"/>
<figcaption><b>图 6　量化前后的 2 步输出。</b> PTQ 把样本打散到峰之间和峰外，QAT 之后回到四个峰。</figcaption>
</figure>

### 9.3 分析

**(b) 回归：模式平均。** 35.8% 的样本落在空白区，四个峰分得不均（0.10 到 0.21），能看到连接相邻峰的一圈“桥”：噪声空间里“该去左边的峰还是右边的峰”是一个陡峭的分界线，用有限的几对数据加 MSE 回归，网络只能在分界线附近平滑过渡，分界线附近的样本落在两个峰之间。这就是视频里的“发糊”：多个合理的动作被平均成一个不合理的动作。这里的模式平均有两个来源：回归学的是条件均值，数据少时更是如此；2 步给的修正机会太少。

**(c) DMD：落点更准。** 空白区样本从 35.8% 降到 15.4%，到真实分布的距离从 0.183 降到 0.074（约 0.4 倍），四个峰的占比均衡（0.21–0.22），学生没有丢任何峰。DMD 的梯度来自“fake 与教师的差”，直接作用在**学生的样本**上：落在峰之间的样本，教师的 $$\mu_{\text{real}}$$ 把它拉向最近的峰，而 fake 在学生分布上已经见过这些样本，所以 $$\mu_{\text{fake}}$$ 不会这样做，两者的差就是把它们推回峰的力。

**诚实的说明**：DMD 学生还没有回到教师的水平（15.4% 对 3.8%），图 5(c) 里仍然看得到沿峰之间的边的稀疏样本。原因是这个学生很小，它要在噪声空间中表示一个陡峭的分段映射；而 DMD 的学习信号每次只能把一批样本稍微推动一点。用更多步数、更大的学生或加上第 4.5 节的 GAN 损失能进一步改善，但本实验没有做。

**(d) 量化：PTQ 崩坏、QAT 恢复。** 同一个学生，W4A4 PTQ 后 84.6% 的样本落在空白区，输出 MSE 为 0.878；600 步 QAT 之后空白区 21.6%，输出 MSE 降到 0.0655（约 1/13），样本回到四个峰，与 FP 学生非常接近。这印证了第 8.1 节的判断：2 步学生没有后续步来纠错，4 位激活误差会直接显示在输出上。另外还有一个对 PTQ 的发现：最初我用“整张量一个缩放因子”做激活量化，PTQ 几乎完全崩溃（空白区 98%），改成逐 token 缩放后才变成上面的可恢复水平，说明**量化粒度比位宽本身更决定 PTQ 的成败**。

### 9.4 代码检查

脚本末尾有一组 `assert`，把上述结论变成可以自动检查的断言（任何一条失败脚本就报错）：

```python
assert blank_ratio(x_teacher) < 0.08                              # 教师拟合了 4 个峰
assert regress_blank > 1.8 * dmd_blank                            # 回归的空白区样本明显更多
assert dmd_sw1 < 0.6 * regress_sw1                                # DMD 到真实分布的距离明显更小
assert min(mode_hist(x_dmd)) > 0.15                               # DMD 学生没有丢峰
assert min(mode_hist(x_reg)) < 0.15                               # 回归学生至少有一个峰被饿死
assert e_qat < 0.2 * e_ptq                                        # QAT 恢复了 PTQ 误差的绝大部分
assert qat_blank < 0.5 * ptq_blank                                # QAT 之后样本回到峰附近
```

这个玩具只能说明机制，不能说明量级：二维、4 个峰、几十对 ODE 数据与真实视频相差很远。它的价值是把“回归会平均、DMD 会匹配、4-bit 要 QAT”这三件事各自隔离成一个可以几秒钟复现的现象。

## 10. 开源代码地图

下表列出的路径都对照各仓库 `main` 分支核对过（2026 年 12 月；仓库在演进，路径可能变，函数名和类名更稳定）。

| 环节 | 仓库与入口 | 核心模块 |
|---|---|---|
| **DMD / DMD2 三网络、TTUR、GAN 头（图像）** | [tianweiy/DMD2](https://github.com/tianweiy/DMD2) | `main/train_sd.py`（训练循环，`--dfake_gen_update_ratio`、`--gen_cls_loss_weight`）、`main/sd_guidance.py`（`SDGuidance`：`compute_distribution_matching_loss`、`compute_loss_fake`、`cls_pred_branch`、`compute_cls_logits`）、`main/sd_unified_model.py`、`experiments/sdxl/*.sh`（超参）、`main/sdxl/generate_noise_image_pairs_laion_sdxl.py`（ODE 对） |
| **CausVid：ODE 初始化 + 视频 DMD** | [tianweiy/CausVid](https://github.com/tianweiy/CausVid) | `causvid/models/wan/generate_ode_pairs.py`（生成轨迹对）、`causvid/ode_data/create_lmdb_iterative.py`（打包）、`causvid/ode_regression.py`（Stage 1 回归）、`causvid/dmd.py`（DMD 损失）、`causvid/models/wan/causal_model.py`（块因果 Wan）、`causvid/models/wan/causal_inference.py` |
| **Self-Forcing：Stage 1 + Stage 2（本文主线）** | [guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing) | `model/ode_regression.py`、`scripts/generate_ode_pairs.py`、`trainer/ode.py`（Stage 1）；`model/dmd.py`（`DMD._compute_kl_grad`、`compute_distribution_matching_loss`、`generator_loss`、`critic_loss`）、`model/base.py`（三网络初始化、`_run_generator`）、`pipeline/self_forcing_training.py`（`inference_with_trajectory`：随机退出步与缓存重算）、`trainer/distillation.py`（TTUR、FSDP、EMA）、`configs/self_forcing_dmd.yaml`、`wan/modules/causal_model.py`（`CausalWanSelfAttention` 的缓存读写） |
| **音频驱动：多条件 CFG 的 DMD** | [GAIR-NLP/LiveTalk](https://github.com/GAIR-NLP/LiveTalk) | `model/dmd.py`（音频与文本分开的 `real_audio_guidance_scale`）、`model/ode_regression.py`、`configs/ode.yaml`、`configs/dmd.yaml`、`model/causal_wan_video_dit_omniavatar.py`、`pipeline/self_forcing_training.py`；底座依赖 [OmniAvatar](https://github.com/Omni-Avatar/OmniAvatar) 的补丁 |
| **History Corrupt、TPP、Rolling RoPE（推理）** | [Alibaba-Quark/LiveAvatar](https://github.com/Alibaba-Quark/LiveAvatar) | `liveavatar/models/wan/causal_s2v_pipeline.py`（按去噪步分缓存）、`causal_s2v_pipeline_tpp.py`、`causal_s2v_pipeline_tpp_blockwise.py`、`causal_model_s2v.py`、`causal_audio_encoder.py`、`liveavatar/configs/s2v_causal_sft.yaml`；**训练代码尚未发布** |
| **4 步因果学生的参考推理实现** | [kyutai-labs/aura](https://github.com/kyutai-labs/aura) | `aura/kv_cache.py`（首块锚点 + 最近块）、`aura/model.py`、`aura/pipeline.py`、`aura/audio.py`、`generate.py`；仓库提供推理和权重，仓库内没有看到训练脚本 |
| **Dynamic Collapse 的修复** | DynaForcing 论文 [arXiv:2608.17707](https://arxiv.org/abs/2608.17707) | 本文核对时没有找到对应的公开代码仓库，第 7.1 节的骨架来自论文的公式和算法描述 |

读代码的建议顺序：先读 `Self-Forcing/model/dmd.py`（约 330 行，对应第 4 节），再读 `pipeline/self_forcing_training.py::inference_with_trajectory`（对应第 6 节）和 `trainer/distillation.py::train`（TTUR）；然后读 `model/ode_regression.py`（第 5 节）；数字人的多条件 CFG 对照 `LiveTalk/model/dmd.py`；最后看 `DMD2/main/sd_guidance.py` 里的 GAN 头。

## 11. 总结

| 环节 | 做什么 | 关键实现 | 常见坑 | 在 Muse 链里的作用 |
|---|---|---|---|---|
| 三网络训练（第 4 节） | Teacher 冻结，Student 与 Fake 交替 | TTUR 5:1；教师 bf16 无状态；代理损失 | 梯度穿过教师；fake 跟不上；各网络学习率相同 | 40 步三路 CFG → 2 步无 CFG |
| Stage 1（第 5 节） | ODE 轨迹对上的块因果回归 | 块因果掩码、每块独立噪声 | 直接从双向权重开始 DMD；停在回归（会糊） | 双向 → 块因果 |
| Stage 2（第 6 节） | 逐块 rollout，整段算 DMD | 随机退出步 + no_grad 缓存 + 整段送教师 | 缓存带梯度；各卡退出步不同导致死锁 | 训练-推理一致 |
| 数字人坑（第 7 节） | 动态、漂移、CFG 权重 | Hybrid Forcing；History Corrupt；教师侧三路 CFG | 口型变小；去掉刷新却忘了 `detach` | 口型、身份、长时稳定 |
| Stage 3（第 8 节） | 4-bit QAT | 假量化 + STE；对齐 FP 学生 | PTQ 出格子纹；两个学生没共享随机数 | 吞吐再提升数倍 |

## 12. 自检

1. 画出 DMD 训练循环里三个网络各自的 `requires_grad`、优化器和精度。
2. TTUR 里 `dfake_gen_update_ratio = 5` 是谁更新得更频繁？为什么 fake 的学习率反而更低？
3. 为什么不能让梯度穿过教师和 fake score 直接对 `mu_real - mu_fake` 求导？
4. `0.5 * F.mse_loss(x, (x - grad).detach())` 对 `x` 的梯度是什么？
5. Self-Forcing 的 rollout 里，哪几步 `no_grad`，哪一步带梯度？为什么所有卡必须用同一个退出步？
6. 官方实现里写 KV Cache 为什么不是 `.detach()`，而是一次额外的 `no_grad` 前向？如果去掉这次前向（History Corrupt），要补什么？
7. 为什么 Stage 1 不能省，停在 Stage 1 又不行？
8. Dynamic Collapse 的两个原因是什么？Hybrid Forcing 改的是 rollout 的哪个位置？
9. 多条件 CFG 蒸馏时，为什么 `fake_guidance_scale` 保持 0？$$s_r$$ 调大会怎样？
10. 2 步学生为什么比 40 步教师更怕 4-bit PTQ？Fake Quant + STE 的前向和反向各是什么？
11. QAT 的目标为什么选 FP 学生的输出而不是教师的输出？为什么两个学生要共享随机数？

<details markdown="1">
<summary>参考答案</summary>

1. Teacher：`requires_grad=False`，无优化器，bf16，只存权重；Student：`True`，AdamW（`lr`、`beta1=0`，见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），fp32 主权重和 Adam 状态；Fake Score：`True`，独立 AdamW（`lr_critic`、`beta1=0`），状态同 Student。
2. fake 每次迭代都更新，学生每 5 次迭代更新 1 次（`step % 5 == 0`）。fake 在跟踪学生这个缓慢变化的目标，学习率太大会随 batch 噪声抖动，所以学习率低但更新频繁。
3. 公式里的 score 是预言机，不是标量函数的梯度；穿过去会引入 $$\partial s/\partial x_t$$ 雅可比项，优化的不再是反向 KL；学生可以通过改变 fake 网络的输入位置“骗”评委；还要保留教师（含 CFG 的多次前向）的全部激活。
4. 等于 `grad`（再除以一个元素个数的常数）。所以反传把算好的 `grad` 注入 `x`，再经 $$\partial x/\partial\theta$$ 传给学生。
5. 退出步之前的步在 `no_grad` 下运行，退出步带梯度；写缓存的重算也是 `no_grad`。`dist.broadcast` 保证各卡同一个退出步，否则 FSDP 在每个前向里的 all-gather 路径不一致，会死锁。
6. 退出步那次前向会把带梯度的 K/V 原地写进缓存；紧随其后的 `no_grad` 前向用同一个 `current_start` 把槽位覆盖成无梯度的值，等价于 `.detach()`，并且缓存里的是学生自己生成的块（保留“看到自己误差”的输入分布）。去掉这次重算后，必须手动对写入的 K/V `detach`，否则梯度沿缓存回传到更早的块。
7. 直接从双向教师开始，因果掩码造成注意力分布突变且缓存路径没训练过，rollout 是垃圾，DMD 梯度没有意义，所以要先用 ODE 轨迹对回归做平稳初始化；停在回归则只学到轨迹上的条件均值，少步后输出模式平均、发糊，需要 DMD 去匹配分布。
8. 反向 KL 是找模式的，静止是高密度易拟合的模式；Self-Forcing 的缓存全由学生自己生成，没有真值锚定，静止历史自我强化。Hybrid Forcing 改的是 rollout 的**起点**：以概率 $$p_{\text{data}}$$ 把纯噪声换成加噪的真值 latent，缓存仍然由学生自己写。
9. fake score 描述的是学生当前分布，没有 guidance；给它加 guidance 等于改变学生分布，真假 score 的差会混入与学生无关的方向。$$s_r$$ 调大会让身份更像参考图，但动作被参考图的姿势拉住、幅度变小（加重 Dynamic Collapse）。
10. 多步教师的每一步误差还会被后面的步纠正，2 步学生的最后一步输出就是画面，没有纠错机会；块间误差还会写进 KV Cache 累积。前向：对权重和激活做 $$b$$ 位舍入再还原；反向：把舍入当恒等映射（STE），梯度直接穿过。
11. FP 学生已经是蒸馏的最终结果，QAT 只需要别比它差，不用再跑教师和 fake score，训练便宜；两个学生之间有 2 步之间的再加噪（以及逐块的噪声），不共享的话 MSE 里混入的是噪声差而不是量化误差。

</details>

## 13. 要点回顾

- 蒸馏链是三个阶段：**ODE 轨迹回归**（学会因果）→ **Self-Forcing + DMD**（匹配分布、自己 rollout）→ **4-bit QAT**（适应量化）。Stage 2 占绝大部分成本。
- **三网络**：Teacher 冻结 bf16、无梯度无优化器状态；Student 与 Fake Score 独立初始化、独立优化器；TTUR 里 fake 每次迭代更新、学生每 5 次更新 1 次，fake 的学习率更低。
- **DMD 代理损失**：`0.5 * F.mse_loss(x, (x - grad).detach())`，梯度只沿 $$x$$ 回学生；教师和 fake 一律 `no_grad`，不对 `s_real - s_fake` 求导穿过网络；梯度除以 $$\overline{\lvert x-\mu_{\text{real}}\rvert}$$。
- **DMD2 的 GAN 头**接在 Fake Score 的中间特征（bottleneck）上，复用网络省显存；权重很小（SDXL 脚本里 5e-3 和 1e-2），作用是把模式寻找的反向 KL 拉回锐度。
- **Self-Forcing 省显存三件套**：随机退出步（前面步 `no_grad`，只有一步带梯度）、缓存写入不带梯度（官方靠 `no_grad` 重算覆盖槽位，自己实现要 `detach`）、整段拼起来统一送 Teacher 与 Fake。计算图从 28 棵（7 块 × 4 步）降到 7 棵，DynaForcing 的梯度重放还能再降到峰值 1 棵。
- **各卡必须同一个退出步**；默认 `same_step_across_blocks=True`；只有最后 21 帧所属的块保留梯度。
- **数字人三个坑**：Dynamic Collapse（Hybrid Forcing、动态奖励加权、GAN 项）；History Corrupt（删除干净缓存刷新 + 缓存里存同噪声级特征并 `detach`，LiveAvatar 训练代码未公开）；多条件 CFG（教师侧三路，fake 一侧为 0，先在教师上扫 $$(s_r,s_a)$$）。
- **QAT**：Fake Quant 是“前向舍入、反向恒等”的 `x + (q - x).detach()`；权重逐通道、激活逐 token；以 FP 学生的输出为目标做轻量蒸馏，两个学生共享所有随机数。
- **玩具实验**：MSE 回归的 2 步学生 35.8% 样本落在空白区，DMD 学生 15.4%，到真实分布的距离从 0.183 降到 0.074；W4A4 PTQ 的输出 MSE 0.878，QAT 降到 0.0655（约 1/13）。量化粒度（逐张量还是逐 token）比位宽更决定 PTQ 成败。

> **易错点**
>
> 1. **缓存带梯度。** 去掉干净缓存刷新（History Corrupt）后忘了对写入的 K/V `detach`，梯度沿缓存回传，计算图重新连成长链，显存回到全链保留的水平。
> 2. **TTUR 方向写反。** 是 fake 更新得更频繁（每次迭代），学生更新得更少（每 5 次）；`dfake_gen_update_ratio=5` 的含义是“每 5 次迭代更新 1 次学生”。
> 3. **只在回归阶段停下。** MSE 回归只能学到轨迹上的条件均值，2 步之后输出发糊、模式被平均；它是 DMD 的初始化，不是终点。
> 4. **QAT 两个学生不共享随机数。** 2 步之间的再加噪和逐块噪声必须共享，否则损失里是噪声差。
> 5. **把 DynaForcing 和 LiveAvatar 的训练代码当成可直接运行的开源实现。** 前者没有核对到公开仓库，后者只发布了推理代码；本文这两处是根据论文整理的骨架。
