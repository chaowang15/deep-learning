---
date: 2026-11-26 13:47:00 -0800
updated: 2026-12-07 15:00:00 -0800
tags: [Diffusion, DMD, Self-Forcing, Distillation, Sampling, "Video & Avatar"]
keywords: >-
  real-time video diffusion, multi-condition CFG, guidance distillation, Distribution Matching Distillation, DMD, DMD2, TTUR, SDS, VSD, Diff-Instruct, SiD, Diffusion Forcing, CausVid, Self-Forcing, Self-Forcing++, exposure bias, KV cache, 4-bit QAT, NVFP4, SVDQuant, CUDA Graph, fused kernels.
summary: >-
  实时视频扩散（以 Meta Muse 实时数字人为例）用到的关键技术：多条件 CFG 和 CFG 蒸馏，DMD 怎样用两个 score 网络之差训练少步生成器，DMD2 的四个改进，Diffusion Forcing 和 CausVid 怎样把双向视频模型变成可以流式生成的因果模型，Self-Forcing 怎样消除自回归生成的训练推理不一致，以及 4-bit 量化感知训练、CUDA Graph 和融合 kernel。附一维的分布匹配小例子。
layout: note
title: "实时视频扩散的关键技术：DMD、Self-Forcing 与推理加速"
description: "Key techniques behind real-time video diffusion (e.g. Meta Muse realtime avatar): multi-condition CFG and guidance distillation, DMD / DMD2 distribution matching distillation, Diffusion Forcing, CausVid, Self-Forcing, 4-bit QAT, CUDA Graph and fused kernels."
---

<style>
.fvd{margin:1.6em 0}
.fvd svg{width:100%;height:auto;display:block}
.fvd figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.fvd svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
.fvd svg .sm{font-size:11.5px;fill:#667085}
.fvd svg .xs{font-size:10.5px;fill:#667085}
.fvd svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#667085}
.fvd svg .lbl{font-size:13px;font-weight:600}
.fvd svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.fvd svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.fvd svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.fvd svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.fvd svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.fvd svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.fvd svg .dash{stroke-dasharray:5 4}
.fvd svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.fvd svg .arr.a{stroke:#2f5d8a} .fvd svg .arr.w{stroke:#b5651d} .fvd svg .arr.g{stroke:#3f7a4f} .fvd svg .arr.v{stroke:#6a4c93}
.fvd svg .ah{fill:#202124} .fvd svg .ah.a{fill:#2f5d8a} .fvd svg .ah.w{fill:#b5651d} .fvd svg .ah.g{fill:#3f7a4f} .fvd svg .ah.v{fill:#6a4c93}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 实时视频扩散的关键技术：DMD、Self-Forcing 与推理加速

视频扩散模型的画质已经很好，但通常要几十步去噪，每一步还要为 CFG（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）多跑一两次网络，并且一次生成整段视频，必须等全部生成完才能播放。实时视频（例如对话式数字人）要求**边生成边播放**，每一帧只能负担几次网络调用。

Meta 的 Muse 实时数字人（见 [Muse Realtime Avatar 技术解析](/deep-learning/muse-realtime-avatar/)）是一个典型例子：它把一个 40 步、三路 CFG 的双向视频模型（教师，teacher），蒸馏成 2 步、不用 CFG 的块因果模型（学生，student），再加上 4-bit 量化（见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)）和 CUDA Graph，在一张 GB200 上跑到 25 fps。它的博客点名了 self-forcing、distribution matching distillation（DMD）、CFG、Diffusion Transformer（DiT，见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)）、4-bit 量化感知训练和 CUDA Graph，但没有引用论文。本文把这些技术逐个讲清楚：每一项解决什么问题、核心公式是什么、代价是什么。

## 参考资料

本文主要参考 DMD [[1]](#ref-1) 和 DMD2 [[2]](#ref-2) 两篇分布匹配蒸馏的论文，以及自回归视频扩散的三篇工作 [[3]](#ref-3)[[4]](#ref-4)[[5]](#ref-5)；正文中用 [n] 标注具体出处，其他论文在用到的地方直接给出链接。

- <a id="ref-1"></a>**[1] 主论文（DMD）**：Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park. *One-step Diffusion with Distribution Matching Distillation*. CVPR 2024. [arXiv:2311.18828](https://arxiv.org/abs/2311.18828)，[项目页](https://tianweiy.github.io/dmd/)
- <a id="ref-2"></a>**[2] DMD 的改进版（DMD2）**：Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman. *Improved Distribution Matching Distillation for Fast Image Synthesis*. NeurIPS 2024. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867)，[代码](https://github.com/tianweiy/DMD2)
- <a id="ref-3"></a>**[3] 因果视频扩散的基础**：Boyuan Chen, Diego Martí Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann. *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*. NeurIPS 2024. [arXiv:2407.01392](https://arxiv.org/abs/2407.01392)
- <a id="ref-4"></a>**[4] 双向教师蒸馏成因果学生（CausVid）**：Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models*. CVPR 2025. [arXiv:2412.07772](https://arxiv.org/abs/2412.07772)，[代码](https://github.com/tianweiy/CausVid)
- <a id="ref-5"></a>**[5] 训练时就按推理方式生成（Self-Forcing）**：Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009)，[代码](https://github.com/guandeh17/Self-Forcing)（基于 Wan 1.3B，单卡可以跑推理，适合动手实验）
- <a id="ref-6"></a>**[6] CFG 蒸馏**：Chenlin Meng, Robin Rombach, Ruiqi Gao, Diederik Kingma, Stefano Ermon, Jonathan Ho, Tim Salimans. *On Distillation of Guided Diffusion Models*. CVPR 2023. [arXiv:2210.03142](https://arxiv.org/abs/2210.03142)

## 0. 全文路线

<figure class="fvd">
<svg viewBox="0 0 1040 300" role="img" aria-label="少步蒸馏到流式视频的技术谱系">
 <g class="sm" font-weight="700"><text x="105" y="22" text-anchor="middle">2022</text><text x="315" y="22" text-anchor="middle">2023</text><text x="525" y="22" text-anchor="middle">2024</text><text x="735" y="22" text-anchor="middle">2025</text><text x="945" y="22" text-anchor="middle">2026</text></g>
 <rect class="box" x="20" y="40" width="170" height="40" rx="8"/><text class="lbl" x="105" y="58" text-anchor="middle">Classifier-Free Guidance</text><text class="mono" x="105" y="73" text-anchor="middle">2207.12598</text>
 <rect class="box" x="20" y="110" width="170" height="40" rx="8"/><text class="lbl" x="105" y="128" text-anchor="middle">Guidance Distillation</text><text class="mono" x="105" y="143" text-anchor="middle">2210.03142</text>
 <rect class="box" x="20" y="180" width="170" height="40" rx="8"/><text class="lbl" x="105" y="198" text-anchor="middle">SDS（DreamFusion）</text><text class="mono" x="105" y="213" text-anchor="middle">2209.14988</text>
 <rect class="box" x="230" y="40" width="170" height="40" rx="8"/><text class="lbl" x="315" y="58" text-anchor="middle">Diff-Instruct</text><text class="mono" x="315" y="73" text-anchor="middle">2305.18455</text>
 <rect class="green" x="230" y="110" width="170" height="40" rx="8" style="stroke-width:2.2"/><text class="lbl" x="315" y="128" text-anchor="middle">DMD</text><text class="mono" x="315" y="143" text-anchor="middle">2311.18828</text>
 <rect class="box" x="230" y="180" width="170" height="40" rx="8"/><text class="lbl" x="315" y="198" text-anchor="middle">VSD（ProlificDreamer）</text><text class="mono" x="315" y="213" text-anchor="middle">2305.16213</text>
 <rect class="green" x="440" y="110" width="170" height="40" rx="8"/><text class="lbl" x="525" y="128" text-anchor="middle">DMD2</text><text class="mono" x="525" y="143" text-anchor="middle">2405.14867</text>
 <rect class="violet" x="440" y="180" width="170" height="40" rx="8"/><text class="lbl" x="525" y="198" text-anchor="middle">CausVid</text><text class="mono" x="525" y="213" text-anchor="middle">2412.07772</text>
 <rect class="box" x="440" y="250" width="170" height="40" rx="8"/><text class="lbl" x="525" y="268" text-anchor="middle">Diffusion Forcing</text><text class="mono" x="525" y="283" text-anchor="middle">2407.01392</text>
 <rect class="violet" x="650" y="180" width="170" height="40" rx="8" style="stroke-width:2.2"/><text class="lbl" x="735" y="198" text-anchor="middle">Self-Forcing</text><text class="mono" x="735" y="213" text-anchor="middle">2506.08009</text>
 <rect class="violet" x="650" y="250" width="170" height="40" rx="8"/><text class="lbl" x="735" y="268" text-anchor="middle">Self-Forcing++</text><text class="mono" x="735" y="283" text-anchor="middle">2510.02283</text>
 <rect class="blue" x="860" y="180" width="170" height="40" rx="8" style="stroke-width:2.2"/><text class="lbl" x="945" y="198" text-anchor="middle">Muse Realtime Avatar</text><text class="xs" x="945" y="213" text-anchor="middle">Meta，无论文</text>
 <path class="arr" d="M105 80 V108" marker-end="url(#ah)"/>
 <path class="arr" d="M190 130 H228" marker-end="url(#ah)"/>
 <path class="arr" d="M190 200 H228" marker-end="url(#ah)"/>
 <path class="arr" d="M315 180 V152" marker-end="url(#ah)"/>
 <path class="arr" d="M315 80 V108" marker-end="url(#ah)"/>
 <path class="arr g" d="M400 130 H438" marker-end="url(#ah-g)"/>
 <path class="arr g" d="M525 150 V178" marker-end="url(#ah-g)"/>
 <path class="arr" d="M525 250 V222" marker-end="url(#ah)"/>
 <path class="arr v" d="M610 200 H648" marker-end="url(#ah-v)"/>
 <path class="arr v" d="M735 220 V248" marker-end="url(#ah-v)"/>
 <path class="arr a" d="M820 200 H858" marker-end="url(#ah-a)"/>
 <text class="xs" x="20" y="260">绿色：少步蒸馏（图像）</text><text class="xs" x="20" y="276">紫色：流式 / 自回归视频</text>
</svg>
<figcaption><b>图 1　从 CFG 和 score distillation 到流式视频生成的技术谱系。</b> 方框下是 arXiv 编号。Muse 博客点名的是 DMD 和 Self-Forcing 两个节点，其余是理解它们需要的上下游。</figcaption>
</figure>

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 实时视频的算力账；各条加速路线省在哪一项 |
| 2 | 符号约定 | $$x_t = \alpha_t x + \sigma_t\epsilon$$；real / fake 两个 score |
| 3 | CFG 与 CFG 蒸馏 | 多条件 CFG 每步 3 次调用；蒸馏后推理不需要 CFG |
| 4 | DMD | 反向 KL 的梯度 = 两个 score 之差；fake score 在线追踪学生 |
| 5 | DMD2 与同类方法 | 去掉回归损失、TTUR、GAN 损失、多步学生 |
| 6 | 因果视频：Diffusion Forcing 与 CausVid | 每帧独立噪声；双向教师 → 因果学生的非对称蒸馏 |
| 7 | Self-Forcing | 训练时真的逐块 rollout，在整段视频上算分布匹配损失 |
| 8 | 推理加速 | 4-bit QAT、NVFP4、CUDA Graph、融合 kernel |
| 9–11 | 总结、自检、要点回顾 | |

### 前置知识

- **CFG**：$$\hat v = v_u + w(v_c - v_u)$$，每步要做有条件、无条件两次网络调用。见 [Flow Matching 第 7.3 节](/deep-learning/flow-matching/#73-采样eulerheun-和-cfg)、[Stable Diffusion 第 9 节](/deep-learning/stable-diffusion/#9-推理全流程与-cfg)。
- **Score 和 Tweedie 公式**：去噪网络预测的干净样本 $$\hat x_0$$ 可以换算成 score $$\nabla_x\log p_t(x)$$。DMD 的梯度就是两个 score 之差。见 [数学基础第 10.4 节](/deep-learning/math-foundation/#104-tweedie-公式预测噪声等价于估计-score)、[Score SDE 第 3.2 节](/deep-learning/score-sde/#32-去噪-score-matching)。
- **反向 KL**：$$\mathrm{KL}(q\,\Vert\,p)$$ 偏向“锁定”部分模式，生成清晰但多样性偏低。见 [数学基础第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)。
- **沿轨迹的少步方法**：渐进式蒸馏、Reflow、一致性模型，见 [一致性模型](/deep-learning/consistency-models/)。DMD 走的是另一条路：不要求逐点对应，只匹配分布。
- **主干网络**：视频模型普遍是“时空 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）+ DiT + Flow Matching”，例如 Meta Movie Gen（[arXiv:2410.13720](https://arxiv.org/abs/2410.13720)）和 Wan（[arXiv:2503.20314](https://arxiv.org/abs/2503.20314)）。见 [DiT](/deep-learning/dit/)、[Flow Matching](/deep-learning/flow-matching/)。
- **KV Cache 和 FlashAttention**：见 [高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)、[第 4 节](/deep-learning/efficient-inference/#4-flashattention)。因果视频模型把 KV Cache 带回了扩散模型。

## 1. 背景

### 1.1 为什么实时视频难：一笔算力账

以 Muse 为例（数字来自它的博客）：输出 25 fps，每块 8 帧，所以每块的生成时间不能超过 $$8 / 25 = 0.32$$ 秒。

| | 教师 | 学生 |
|---|---|---|
| 去噪步数 | 40 | 2 |
| 每步网络调用 | 3（三路 CFG，[第 3.2 节](#32-多条件-cfg)） | 1（CFG 已蒸馏进模型） |
| 每块网络调用 | 120 | 2 |
| 生成方式 | 双向：整段一起生成，播放前要等全部完成 | 块因果：生成一块、播放一块，历史用 KV Cache |

网络调用次数减少 60 倍，这是蒸馏的贡献；剩下的“每次调用要多快”，靠 4-bit 量化、CUDA Graph 和融合 kernel（[第 8 节](#8-推理加速4-bit-量化cuda-graph-与融合-kernel)），Muse 报告的吞吐比 2 步 BF16（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）基线又高 8 倍。生成方式从双向变成因果，则是首帧延迟能降到一秒以内的前提（[第 6 节](#6-因果视频扩散diffusion-forcing-与-causvid)）。

所以实时视频要解决三个问题，本文按这个顺序展开：

1. **步数和 CFG**：怎样用 1–4 步、不带 CFG 生成，质量还不比教师差？答案是分布匹配蒸馏（DMD）。
2. **流式**：怎样把只能整段生成的双向模型变成逐块生成的因果模型？答案是 Diffusion Forcing、CausVid。
3. **长时间稳定**：逐块生成时误差会累积，怎样让模型在训练时就见过自己的误差？答案是 Self-Forcing。

### 1.2 几条加速路线分别省在哪一项

上面的算力账里有四项可以省：每步的网络调用数、去噪步数、生成方式（整段还是逐块）、每次调用的耗时。本文的各节正好对应这几项，下面按正文的顺序各用一两句话说清。

- **CFG 与 CFG 蒸馏**（[第 3 节](#3-cfg-与-cfg-蒸馏)）：省“每步网络调用”。多条件 CFG 每步要 3 次调用，把 guidance 蒸馏进模型后，学生每步只调用 1 次。
- **DMD**（[第 4 节](#4-dmd分布匹配蒸馏)）：省“去噪步数”。不要求学生逐点模仿教师，只要求输出分布和教师一致，梯度由两个 score 之差给出，于是 40 步可以压到 2 步。
- **DMD2 与同类方法**（[第 5 节](#5-dmd2-与同类方法)）：同样落在“去噪步数”上，是 DMD 的改进。去掉要离线生成大量配对的回归损失，让少步学生训练得更稳、可以有 2–4 步。
- **Diffusion Forcing 与 CausVid**（[第 6 节](#6-因果视频扩散diffusion-forcing-与-causvid)）：省“生成方式”带来的等待。把双向模型变成块因果模型，生成一块就能播放一块，历史用 KV Cache，首帧延迟从 219 秒降到约 1.3 秒。
- **Self-Forcing**（[第 7 节](#7-self-forcing训练时就像推理一样)）：不直接省算力，而是保住省下来的结果。逐块生成时误差会累积，训练时就按推理的方式 rollout，少步因果模型才能长时间稳定。
- **推理加速**（[第 8 节](#8-推理加速4-bit-量化cuda-graph-与融合-kernel)）：省“每次调用的耗时”。4-bit 量化、CUDA Graph 和融合 kernel 让每次调用更快，Muse 报告吞吐比 2 步 BF16 基线又高 8 倍。

### 1.3 读完应该知道什么

读完本文，应该能说清：多条件 CFG 为什么每步要 3 次调用、蒸馏后怎样变成 1 次；DMD 的梯度为什么等于两个 score 之差，fake score 网络为什么要在线追踪学生；DMD2 改了哪几处；因果模型怎样做到流式生成，Self-Forcing 解决的 exposure bias 是什么；以及量化、CUDA Graph 和融合 kernel 各自省在哪里。后面各章按上面的顺序展开，[第 2 节](#2-符号约定)先约定符号，[第 4.6 节](#46-一个可以运行的最小例子一维的分布匹配)有一个一维的分布匹配小例子可以直接运行。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$z$$ | 学生的输入噪声 | `z` | `(B, C, H, W)` |
| $$G_\theta$$ | 学生生成器（1–4 步），$$x = G_\theta(z)$$ | `G`、`x` | `x`：`(B, C, H, W)` |
| $$x_t = \alpha_t x + \sigma_t\epsilon$$ | 把样本加噪到时刻 $$t$$。直线路径下 $$\alpha_t = 1 - t$$、$$\sigma_t = t$$（和 [Score SDE](/deep-learning/score-sde/) 篇的记号相同） | `x_t`、`alpha[t]`、`sigma[t]` | `(B, C, H, W)` |
| $$p_{\text{real},t}$$、$$p_{\text{fake},t}$$ | 教师分布、学生分布加噪到 $$t$$ 之后的分布 | | |
| $$s_{\text{real}}$$、$$s_{\text{fake}}$$ | 这两个分布的 score $$\nabla_x\log p_t(x)$$ | | |
| $$\mu_{\text{real}}$$、$$\mu_{\text{fake}}$$ | 冻结的教师网络、在线训练的 fake 网络预测的干净样本 $$\hat x_0$$ | `mu_real`、`mu_fake` | `(B, C, H, W)` |
| $$\psi$$ | fake score 网络的参数 | `fake` 的参数 | |
| $$\lambda_t$$ | DMD 梯度里各噪声水平（各样本）的权重 | `weight` | `(B, 1, 1, 1)` |
| $$c$$；$$r$$、$$a$$ | 条件；数字人里的参考图和音频 | `cond` | |
| $$w$$；$$s_r$$、$$s_a$$ | CFG 强度；多条件 CFG 里参考图和音频各自的强度 | | 标量 |
| $$\varnothing$$ | 空条件 | | |
| 块（chunk） | 自回归视频一次生成的若干帧（Muse 是 8 帧） | | |

代码里的形状按图像写成 `(B, C, H, W)`；视频多一个时间维，变成 `(B, C, T, H, W)`。

## 3. CFG 与 CFG 蒸馏

CFG（classifier-free guidance）是条件扩散模型提升条件贴合度的标准做法，代价是每步多一到两次网络调用。本节介绍多个条件时的 CFG，以及怎样把它蒸馏掉。

### 3.1 回顾

训练时以一定概率（例如 10%）把条件 $$c$$ 换成空条件 $$\varnothing$$，一个网络同时学会有条件和无条件预测；采样时外推：

<span id="eq-1"></span>

$$
\hat v = v(x_t, \varnothing) + w\,\big[v(x_t, c) - v(x_t, \varnothing)\big]
\tag{1}
$$

$$w > 1$$ 时样本更贴合条件、更清晰，代价是多样性下降、颜色偏饱和，每步计算翻倍。论文是 Ho & Salimans 的 [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)；推导和实现见 [Flow Matching 第 7.3 节](/deep-learning/flow-matching/#73-采样eulerheun-和-cfg)，从 score 相加的角度理解见 [Score SDE 第 10 节](/deep-learning/score-sde/#10-条件生成score-可以相加)。

### 3.2 多条件 CFG

有多个条件时可以分别控制强度。以音频驱动数字人为例，条件是参考图 $$r$$ 和音频 $$a$$：

<span id="eq-2"></span>

$$
\hat v = v(\varnothing, \varnothing) + s_r\big[v(r, \varnothing) - v(\varnothing, \varnothing)\big] + s_a\big[v(r, a) - v(r, \varnothing)\big]
\tag{2}
$$

三项各要一次网络调用，这就是 Muse 博客说的“three-way CFG”。$$s_r$$ 控制身份像不像参考图，$$s_a$$ 控制口型和表情跟不跟音频。InstructPix2Pix、OmniHuman、Hallo3 都用过类似形式。

> **易错点**
>
> 1. **条件的嵌套顺序有讲究。** [式 (2)](#eq-2) 的第二个差是 $$v(r, a) - v(r, \varnothing)$$，即“在已有参考图的前提下，音频带来的变化”，而不是 $$v(\varnothing, a) - v(\varnothing, \varnothing)$$。训练时要分别以一定概率丢掉 $$a$$、同时丢掉 $$r$$ 和 $$a$$，这三种组合都要出现。
> 2. **$$s_r = s_a = 1$$ 时退化为普通的条件预测** $$v(r, a)$$，不需要额外调用。

### 3.3 把 CFG 蒸馏掉

两种做法：

- **Guidance Distillation** [[6]](#ref-6)：先训练一个学生，一次调用直接输出 CFG 之后的结果（$$w$$ 可以作为输入），再做步数蒸馏。LCM 也是这样把 $$w$$ 作为输入的，见 [一致性模型第 6 节](/deep-learning/consistency-models/#6-lcm把一致性蒸馏用到-stable-diffusion)。
- **DMD 的做法**：CFG 只用在教师（real score）一侧，学生匹配的是“带 guidance 的分布”，训练完推理时天然不需要 CFG。这就是 Muse 说的“two unguided evaluations”：2 步，每步 1 次调用。代价是 guidance 强度在训练时就固定了，推理时不能再调。

下面给出多条件 CFG 合并与 Guidance Distillation 的可运行核心实现（单步把三路教师前向压成学生单路前向）：

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def multi_cond_cfg(teacher, x_t, t, ref_img, audio, s_ref=2.0, s_aud=3.0):
    """三路多条件 CFG，对应式 (2)，单步 3 次网络调用。"""
    null_r = torch.zeros_like(ref_img)
    null_a = torch.zeros_like(audio)
    # 批维拼在一起一次前向，或分三次调用；显存等价于 3x NFE
    v_00 = teacher(x_t, t, null_r, null_a)        # v(∅, ∅)
    v_r0 = teacher(x_t, t, ref_img, null_a)       # v(r, ∅)
    v_ra = teacher(x_t, t, ref_img, audio)        # v(r, a)
    return v_00 + s_ref * (v_r0 - v_00) + s_aud * (v_ra - v_r0)

def guidance_distill_loss(student, teacher, x_t, t, ref_img, audio, s_ref=2.0, s_aud=3.0):
    """CFG 蒸馏损失：学生单次调用直接拟合教师的三路 CFG 输出。"""
    v_target = multi_cond_cfg(teacher, x_t, t, ref_img, audio, s_ref, s_aud)
    v_student = student(x_t, t, ref_img, audio)   # 推理时只需这 1 次调用
    return F.mse_loss(v_student, v_target)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 8–13 行（`multi_cond_cfg`）**：在 `torch.no_grad()` 下把参考图和音频分别置零构造空条件，按式 (2) 的嵌套顺序做 3 次教师前向：先算无条件 `v_00`，再加参考图带来的增量 `s_ref * (v_r0 - v_00)`，最后加“在已有参考图前提下”音频带来的增量 `s_aud * (v_ra - v_r0)`。
- **第 15–19 行（`guidance_distill_loss`）**：把三路 CFG 合成后的速度场 `v_target` 当作监督信号，让学生仅凭 `(ref_img, audio)` 做 **1 次**前向直接拟合它，推理阶段由此省去 2/3 的网络调用。

</details>

## 4. DMD：分布匹配蒸馏

DMD（Distribution Matching Distillation）[[1]](#ref-1) 训练一个一步或少步的学生生成器，要求它的**输出分布**和教师一致，而不要求每个样本和教师逐点对应。Muse 的学生就是用它（加上[第 7 节](#7-self-forcing训练时就像推理一样)的 Self-Forcing）训练的。本节讲它的核心推导和训练流程。

### 4.1 核心思想

传统的蒸馏让学生逐点模仿教师：同一个噪声输入，学生的输出要和教师解完 ODE 的结果一样（渐进式蒸馏、一致性模型都是这类）。这要求学生一步学会一条弯曲轨迹的终点，很难，步数很少时画面容易糊。

DMD 换了一个目标：**不要求每个样本和教师一样，只要求学生生成的所有样本，整体分布和教师的分布一样**。两个分布的差距用 KL 散度（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）衡量，而 KL 散度对学生参数的梯度，恰好可以用两个扩散模型（score 函数）之差来算。

### 4.2 公式

直接比较学生分布 $$p_{\text{fake}}$$ 和教师分布 $$p_{\text{real}}$$ 不可行：两个分布都集中在高维空间里很薄的一层上，几乎不重叠，KL 散度和它的梯度都没有意义。DMD 在**加噪之后**的分布上比较。加噪让两个分布铺开、互相重叠，并对所有噪声水平取平均：

<span id="eq-3"></span>

$$
x_t = \alpha_t\,G_\theta(z) + \sigma_t\,\epsilon,\qquad
\mathcal{L}(\theta) = \mathbb{E}_t\big[\,\mathrm{KL}\big(p_{\text{fake},t}\,\Vert\,p_{\text{real},t}\big)\big]
\tag{3}
$$

注意这是**反向 KL**：期望在学生分布下取（[数学基础第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)）。对 $$\theta$$ 求导，KL 散度的梯度只依赖两个分布的 score 之差：

<span id="eq-4"></span>

$$
\nabla_\theta\mathcal{L} = \mathbb{E}_{z,t,\epsilon}\Big[\lambda_t\,\big(s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)\big)^{\top}\,\frac{\partial x_t}{\partial\theta}\Big]
\tag{4}
$$

**推导要点。** $$\mathrm{KL}(p_\theta\Vert p) = \mathbb{E}_{x\sim p_\theta}[\log p_\theta(x) - \log p(x)]$$。把 $$x_t$$ 写成噪声的函数 $$x_t = \alpha_t G_\theta(z) + \sigma_t\epsilon$$（重参数化），再对 $$\theta$$ 求导即可得到式 (4)。DMD 论文写成对 $$\partial G_\theta/\partial\theta$$ 求导，因为 $$\partial x_t/\partial\theta = \alpha_t\,\partial G_\theta/\partial\theta$$，两种写法只差一个并入 $$\lambda_t$$ 的系数 $$\alpha_t$$。

<details class="callout" markdown="1">
<summary>完整推导：为什么反向 KL 的梯度只剩两个 score 之差？</summary>

对固定噪声水平 $$t$$，令 $$p_\theta = p_{\text{fake},t}$$、$$p = p_{\text{real},t}$$，用重参数化把对 $$p_\theta$$ 的期望写成对独立噪声 $$(z, \epsilon)$$ 的期望再求导：

$$
\begin{aligned}
\nabla_\theta\,\mathrm{KL}(p_\theta\Vert p)
&= \nabla_\theta\,\mathbb{E}_{z,\epsilon}\big[\log p_\theta(x_t) - \log p(x_t)\big] \\
&= \mathbb{E}_{z,\epsilon}\Big[\big(\nabla_{x_t}\log p_\theta(x_t) - \nabla_{x_t}\log p(x_t)\big)^\top \frac{\partial x_t}{\partial\theta}\Big]
 + \underbrace{\mathbb{E}_{x_t\sim p_\theta}\big[\nabla_\theta\log p_\theta(x_t)\big]}_{0} \\
&= \mathbb{E}_{z,\epsilon}\Big[\big(s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)\big)^\top \frac{\partial x_t}{\partial\theta}\Big].
\end{aligned}
$$

其中第二项恒为 0，因为 $$\mathbb{E}_{x\sim p_\theta}[\nabla_\theta\log p_\theta(x)] = \int p_\theta(x)\frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}\,\mathrm{d}x = \nabla_\theta\int p_\theta(x)\,\mathrm{d}x = \nabla_\theta 1 = 0$$。

</details>

扩散模型本身就是 score 估计器。若去噪网络 $$\mu(x_t, t)$$ 预测干净样本，由 Tweedie 公式 $$s(x_t) = -\big(x_t - \alpha_t\,\mu(x_t, t)\big)/\sigma_t^2$$，两式相减时 $$x_t$$ 恰好消掉：

<span id="eq-5"></span>

$$
\begin{aligned}
s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)
&= -\frac{x_t - \alpha_t\,\mu_{\text{fake}}(x_t, t)}{\sigma_t^2} + \frac{x_t - \alpha_t\,\mu_{\text{real}}(x_t, t)}{\sigma_t^2} \\
&= \frac{\alpha_t}{\sigma_t^2}\,\big(\mu_{\text{fake}}(x_t, t) - \mu_{\text{real}}(x_t, t)\big).
\end{aligned}
\tag{5}
$$

**直观理解。** 把学生的样本加噪，分别让教师和“fake 网络”去噪。教师认为它应该长成 $$\mu_{\text{real}}$$，fake 网络认为学生平时生成的样子是 $$\mu_{\text{fake}}$$。两者之差就是“学生的样本应该往哪边改”：梯度下降沿 $$-(\mu_{\text{fake}} - \mu_{\text{real}})$$ 移动样本，即从“学生的样子”推向“教师的样子”。[第 4.6 节](#46-一个可以运行的最小例子一维的分布匹配)的一维例子就是 [式 (4)](#eq-4) 在两个 score 都有闭式时的情形。

### 4.3 两个 score 网络

- **Real score**：冻结的预训练教师。调用时可以加 CFG（[式 (1)](#eq-1)、[式 (2)](#eq-2)），这样学生学到的就是带 guidance 的分布。
- **Fake score**：从教师初始化，**在线训练**，用普通的去噪损失拟合学生**当前**生成的样本：

<span id="eq-6"></span>

$$
\min_\psi\ \mathbb{E}_{z,t,\epsilon}\,\big\Vert\mu_{\text{fake},\psi}(x_t, t) - \mathrm{sg}(x)\big\Vert^2,\qquad x = G_\theta(z)
\tag{6}
$$

$$\mathrm{sg}$$ 是停止梯度。学生在变，fake score 要一直跟着更新。所以训练时同时有三个网络：学生、real、fake，显存开销是 DMD 的主要代价之一。

<figure class="fvd">
<svg viewBox="0 0 1040 340" role="img" aria-label="DMD 训练示意">
 <rect class="io" x="20" y="120" width="90" height="50" rx="8"/><text class="lbl" x="65" y="150" text-anchor="middle">噪声 z</text>
 <rect class="green" x="140" y="110" width="150" height="70" rx="8" style="stroke-width:2.2"/><text class="lbl" x="215" y="138" text-anchor="middle">学生 G_θ</text><text class="xs" x="215" y="158" text-anchor="middle">1–4 步生成</text>
 <rect class="blue" x="320" y="120" width="110" height="50" rx="8"/><text class="lbl" x="375" y="150" text-anchor="middle">样本 x</text>
 <rect class="box" x="460" y="115" width="130" height="60" rx="8"/><text class="lbl" x="525" y="140" text-anchor="middle">随机加噪到 t</text><text class="xs" x="525" y="160" text-anchor="middle">x_t = α_t x + σ_t ε</text>
 <rect class="blue" x="630" y="40" width="200" height="60" rx="8"/><text class="lbl" x="730" y="65" text-anchor="middle">Real score μ_real</text><text class="xs" x="730" y="85" text-anchor="middle">冻结的教师（含 CFG）</text>
 <rect class="warm" x="630" y="190" width="200" height="60" rx="8"/><text class="lbl" x="730" y="215" text-anchor="middle">Fake score μ_fake</text><text class="xs" x="730" y="235" text-anchor="middle">在线训练，追踪学生分布</text>
 <rect class="violet" x="860" y="110" width="165" height="70" rx="8"/><text class="lbl" x="942" y="138" text-anchor="middle">μ_fake − μ_real</text><text class="xs" x="942" y="158" text-anchor="middle">= 梯度方向</text>
 <path class="arr" d="M110 145 H138" marker-end="url(#ah)"/>
 <path class="arr" d="M290 145 H318" marker-end="url(#ah)"/>
 <path class="arr" d="M430 145 H458" marker-end="url(#ah)"/>
 <path class="arr a" d="M590 135 H610 V70 H628" marker-end="url(#ah-a)"/>
 <path class="arr w" d="M590 155 H610 V220 H628" marker-end="url(#ah-w)"/>
 <path class="arr a" d="M830 70 H900 V108" marker-end="url(#ah-a)"/>
 <path class="arr w" d="M830 220 H900 V182" marker-end="url(#ah-w)"/>
 <path class="arr g dash" d="M942 180 V300 H215 V182" marker-end="url(#ah-g)"/>
 <text class="sm" x="580" y="318" text-anchor="middle" style="fill:#3f7a4f">只更新学生（梯度经 x_t 回传到 G_θ）</text>
 <path class="arr w dash" d="M375 170 V270 H730 V252" marker-end="url(#ah-w)"/>
 <text class="xs" x="520" y="264" text-anchor="middle">用学生样本做去噪训练</text>
</svg>
<figcaption><b>图 2　DMD 训练示意。</b> 学生生成样本并加噪，冻结的教师和在线训练的 fake 模型分别去噪，两者之差作为学生的梯度。fake 模型另外用学生的样本做普通去噪训练，始终跟踪学生当前的分布。</figcaption>
</figure>

### 4.4 训练流程

```python
for step in range(num_steps):
    z = torch.randn(B, C, H, W)
    x = G(z)                                    # 学生生成（1 步或几步）
    t = sample_t(B); eps = torch.randn_like(x)
    x_t = alpha[t] * x + sigma[t] * eps         # 式 (3)

    with torch.no_grad():
        mu_real = teacher_cfg(x_t, t, cond)     # 冻结的教师，带 CFG
        mu_fake = fake(x_t, t, cond)            # 当前的 fake score
        # 归一化权重 λ_t
        weight = 1.0 / (x - mu_real).abs().mean(dim=(1, 2, 3), keepdim=True)
        grad = weight * (mu_fake - mu_real)     # 式 (5)，常数系数并入 weight

    # 伪目标：0.5·||x − sg(x − grad)||² 对 x 的梯度正好是 grad
    loss_G = 0.5 * ((x - (x - grad).detach()) ** 2).sum()
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    # 更新 fake score：普通的去噪损失，样本来自学生，式 (6)
    for _ in range(k):                          # DMD2 里 k = 5（第 5.1 节）
        x_t = alpha[t] * x.detach() + sigma[t] * eps
        loss_F = ((fake(x_t, t, cond) - x.detach()) ** 2).mean()
        opt_F.zero_grad(); loss_F.backward(); opt_F.step()
```

将上述流程封装为可直接接入 PyTorch 训练循环的核心模块（含直线流路径 `x_t = (1 - t) * x + t * eps` 的 Tweedie 换算与伪目标梯度注入）：

```python
import torch
import torch.nn.functional as F

def dmd_generator_loss(x_student, teacher_cfg_fn, fake_net, cond, t_min=0.02, t_max=0.98):
    """DMD 分布匹配梯度核心实现（式 3–5）：返回对 x_student 可微的伪目标损失。"""
    B = x_student.shape[0]
    t = torch.rand(B, 1, device=x_student.device) * (t_max - t_min) + t_min
    t_view = t.view(B, *([1] * (x_student.ndim - 1)))
    eps = torch.randn_like(x_student)
    x_t = (1.0 - t_view) * x_student + t_view * eps           # 直线路径加噪

    with torch.no_grad():
        mu_real = teacher_cfg_fn(x_t, t, cond)                # 冻结教师（含 CFG）
        mu_fake = fake_net(x_t, t, cond)                      # 在线 fake score
        # 逐样本 L1 归一化权重，平衡不同噪声水平下的梯度量级
        reduce_dims = tuple(range(1, x_student.ndim))
        denom = (x_student - mu_real).abs().mean(dim=reduce_dims, keepdim=True).clamp(min=1e-4)
        grad = (mu_fake - mu_real) / denom                    # 方向：推向 μ_real、远离 μ_fake

    # 伪目标技巧：d/dx [0.5 * ||x - sg(x - grad)||^2] = grad
    target = (x_student - grad).detach()
    return 0.5 * F.mse_loss(x_student, target, reduction="mean")

def fake_score_loss(x_student, fake_net, cond, t_min=0.02, t_max=0.98):
    """在线更新 fake score 网络，追踪学生当前输出分布（式 6）。"""
    x_det = x_student.detach()
    B = x_det.shape[0]
    t = torch.rand(B, 1, device=x_det.device) * (t_max - t_min) + t_min
    t_view = t.view(B, *([1] * (x_det.ndim - 1)))
    x_t = (1.0 - t_view) * x_det + t_view * torch.randn_like(x_det)
    return F.mse_loss(fake_net(x_t, t, cond), x_det)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 6–10 行（随机加噪）**：在 `[t_min, t_max]` 内为每个样本采独立噪声水平 `t`，按直线路径 `(1 - t) * x + t * eps` 加噪；避开 0 和 1 防止极端信噪比下数值不稳定。
- **第 12–18 行（计算分布匹配梯度）**：`mu_real` 和 `mu_fake` 都在 `no_grad()` 下计算，防止梯度穿过两个 score 网络；用 `|x_student - mu_real|` 的逐样本均值作分母，让不同噪声水平下的梯度量级保持均衡。
- **第 20–22 行（伪目标注入梯度）**：令 `target = (x_student - grad).detach()`，则 `0.5 * ||x_student - target||²` 对 `x_student` 的导数严格等于 `grad`，反向传播时自动通过 `x_student = G(z)` 传回学生参数 $$\theta$$。
- **第 24–31 行（`fake_score_loss`）**：先 `x_student.detach()` 切断通向学生的计算图，再用标准去噪 MSE 更新 `fake_net`，使其持续追踪学生当前的输出分布。

</details>

> **易错点**
>
> 1. **梯度只经过 $$x_t$$ 回传到学生，不经过两个 score 网络。** `mu_real`、`mu_fake` 都在 `no_grad` 下计算。如果让梯度穿过 fake 网络，学生会去“改变 fake 网络的判断”，而不是改自己的样本。
> 2. **伪目标的写法。** `(x - grad).detach()` 是一个常数目标，`0.5·||x − 目标||²` 对 $$x$$ 的梯度就是 `grad`。这是把一个算好的梯度注入计算图的常用技巧。
> 3. **归一化权重。** DMD 用 $$1/\operatorname{mean}\lvert x - \mu_{\text{real}}\rvert$$ 让不同噪声水平、不同样本的梯度量级一致；这里做了简化，按样本取平均。
> 4. **fake score 跟不上时训练会发散。** fake score 描述的是“学生现在的分布”，它落后太多，梯度方向就是错的。DMD2 的 TTUR（[第 5.1 节](#51-dmd-的问题与-dmd2-的四个改进)）就是为了解决这个问题。

### 4.5 为什么学生能比教师好

Muse 博客报告 2 步学生对 40 步教师的人类偏好是 55% : 45%，DMD2 论文在图像上也观察到学生超过教师。原因大致有三个：

- 教师靠高 CFG 才清晰，但高 CFG 会过饱和、动作僵硬；DMD 匹配的是分布，不会把多步采样的误差逐点复制过来。
- 反向 KL 偏向“锁定”高密度的模式，牺牲一些多样性换来每个样本更干净。对数字人来说，多样性不重要，稳定好看更重要。
- 加了 GAN（见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）损失后（[第 5.1 节](#51-dmd-的问题与-dmd2-的四个改进)），学生可以从真实数据学到教师没学好的细节。

这些是论文和博客的观察与解释，不是保证：学生的上限仍然受教师 score 的质量限制。

### 4.6 一个可以运行的最小例子：一维的分布匹配

DMD 的核心是：**把学生的样本加噪，用“学生分布的 score 减去教师分布的 score”作为梯度，推着学生样本走**。在一维高斯上，两个 score 都有闭式，可以直接验证这个梯度会把学生的分布推到教师的分布上：

```python
import torch

mu_d, sd_d = 2.0, 0.5                          # 教师分布 N(2, 0.5²)
a = torch.tensor(0.0, requires_grad=True)      # 学生生成器 G(z) = a + b·z
b = torch.tensor(1.5, requires_grad=True)
opt = torch.optim.SGD([a, b], lr=0.05)

def score(x, m, s, t):                         # N(m, s²) 加噪到 t 之后的 score
    mean, var = (1 - t) * m, (1 - t) ** 2 * s ** 2 + t ** 2
    return -(x - mean) / var

for step in range(2000):
    z = torch.randn(512)
    x = a + b * z                              # 学生的样本
    t = torch.rand(512) * 0.98 + 0.01
    x_t = (1 - t) * x + t * torch.randn(512)   # 加噪（直线路径）
    with torch.no_grad():                      # 两个 score 都不求导
        g = score(x_t, a, b.abs(), t) - score(x_t, mu_d, sd_d, t)   # s_fake − s_real
    loss = (g * x_t).mean()                    # 对 θ 的梯度 = E[(s_fake − s_real) · ∂x_t/∂θ]
    opt.zero_grad(); loss.backward(); opt.step()

print(a.item(), b.item())                      # 约 2.0、0.5：学生分布和教师一致
```

这里学生分布的 score（`s_fake`）是按当前的 $$a, b$$ 精确算出来的。真实问题里两个 score 都没有闭式：教师的 score 由预训练的扩散模型给出，学生的 score 要再训练一个扩散模型去拟合学生的样本，这就是 DMD 的“fake score 网络”（[第 4.3 节](#43-两个-score-网络)）。

## 5. DMD2 与同类方法

### 5.1 DMD 的问题与 DMD2 的四个改进

只用分布匹配损失时，DMD 的学生容易**模式坍缩** [[1]](#ref-1)。DMD 的办法是额外加一个**回归损失**：先用教师跑 ODE 生成大量“噪声 → 图像”配对，要求学生在这些配对上输出接近（LPIPS 距离）。这需要离线生成大量数据，成本很高，也把学生的上限锁在教师上。

DMD2 [[2]](#ref-2) 做了四个改进：

1. **去掉回归损失**，不再需要离线配对数据。
2. **双时间尺度更新（TTUR）**：fake score 更新 5 次，学生更新 1 次，让 fake score 始终跟上学生。这是去掉回归损失之后还能稳定训练的关键。
3. **加 GAN 损失**：在 fake score 网络的中间特征上接一个判别头，用**真实图片**和学生样本训练。学生因此能直接从真实数据学习，有机会超过教师。
4. **多步学生 + backward simulation**：学生可以是 2–4 步。训练时先用学生自己跑出中间步的输入，而不是用加噪的真实图片，消除训练和推理的不一致。这个思路和[第 7 节](#7-self-forcing训练时就像推理一样)的 Self-Forcing 一脉相承。

### 5.2 同一家族的方法

“用两个 score 之差作为样本的梯度”这个技巧最早出现在文本到 3D 的工作里：

| 方法 | 论文 | 和 DMD 的关系 |
|---|---|---|
| SDS | DreamFusion，[arXiv:2209.14988](https://arxiv.org/abs/2209.14988) | 用 2D 扩散模型的 score 优化 3D 表示。只有 real score，相当于把 fake score 换成所加的噪声，结果偏糊、偏饱和 |
| VSD | ProlificDreamer，[arXiv:2305.16213](https://arxiv.org/abs/2305.16213) | 引入一个在线训练的 LoRA 作为 fake score，和 DMD 的两个 score 结构相同 |
| Diff-Instruct | [arXiv:2305.18455](https://arxiv.org/abs/2305.18455) | 同期提出用积分 KL 蒸馏一步生成器，和 DMD 的目标几乎等价 |
| SiD | Score identity Distillation，[arXiv:2404.04057](https://arxiv.org/abs/2404.04057) | 换用 Fisher 散度做分布匹配，不需要真实数据；Self-Forcing 论文也测试过 SiD 目标 |
| ADD | SDXL-Turbo，[arXiv:2311.17042](https://arxiv.org/abs/2311.17042) | 对抗蒸馏：用判别器而不是 score 之差逼近分布，DMD2 的 GAN 损失和它相近 |

## 6. 因果视频扩散：Diffusion Forcing 与 CausVid

前两节解决了“步数和 CFG”。本节解决“流式”：怎样让视频模型逐块生成。

### 6.1 问题：双向模型无法流式

主流视频扩散模型（Movie Gen、Wan 等）是**双向**的：一次生成整段视频，每一帧都能通过注意力看到所有其他帧，包括未来的帧。这样质量好，但必须等整段生成完才能播放，首帧延迟是几十秒到几分钟。

流式生成需要**因果**模型：每一块只看过去，一块一块往下生成。已经生成的块的 K、V 可以缓存下来复用，和 LLM 逐 token 生成一样（[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)）。Muse 的块因果注意力和滚动 KV Cache 见 [Muse 解析第 6 节](/deep-learning/muse-realtime-avatar/#6-因果分块kv-cache-与-memory-aware-位置编码)。

### 6.2 Diffusion Forcing

Diffusion Forcing [[3]](#ref-3) 给序列里的**每一帧独立的噪声水平**，训练一个因果模型去噪。普通视频扩散里整段视频共用一个噪声水平；而在 Diffusion Forcing 里，“历史帧干净、当前帧带噪”只是众多噪声组合中的一种，模型训练时都见过。这让自回归的扩散生成成为可能，是因果视频扩散的基础。

### 6.3 CausVid：双向教师 → 因果学生

CausVid [[4]](#ref-4) 由 DMD 的作者提出，把 DMD 用到视频上：

- **非对称蒸馏**：教师是双向的多步模型（质量好），学生是块因果的少步模型（速度快），用 DMD 把前者的分布蒸馏到后者。教师能看到未来，学生不能；但学生学的是**整体分布**，不要求逐帧对应，所以能间接继承教师对整段视频的把握。
- **ODE 初始化**：先用教师生成一批 ODE 轨迹，让因果学生回归这些轨迹作为热启动，再进入 DMD 训练。直接从双向教师的权重开始做 DMD 不稳定。
- 推理时用 KV Cache，首帧延迟从双向教师的 219 秒降到约 1.3 秒，在单卡上以约 9.4 FPS 流式生成视频 [[4]](#ref-4)。

Muse 的“双向教师 → 因果学生”和 CausVid 的框架一致。

下面给出块因果注意力掩码（chunk 内双向、chunk 间严格因果）以及带 Attention Sink 锚点的滚动 KV Cache 索引核心实现：

```python
import torch

def build_block_causal_mask(num_chunks: int, tokens_per_chunk: int, device="cpu"):
    """构造块因果注意力掩码：True 表示允许关注（块内全双向、块间只能看过去）。"""
    total = num_chunks * tokens_per_chunk
    chunk_ids = torch.arange(total, device=device) // tokens_per_chunk
    # query 所在块 >= key 所在块 才允许关注
    return chunk_ids[:, None] >= chunk_ids[None, :]           # shape: (total, total)

class RollingKVCache:
    """固定长度滚动 KV Cache：保留前 sink_chunks 个锚点块 + 最近 window_chunks 个历史块。"""

    def __init__(self, sink_chunks: int = 1, window_chunks: int = 4):
        self.sink_chunks = sink_chunks
        self.window_chunks = window_chunks
        self.sink_kv = []       # 永不驱逐（如参考图 / 首帧锚点）
        self.window_kv = []     # FIFO 滚动窗口

    def append_chunk(self, k_chunk: torch.Tensor, v_chunk: torch.Tensor):
        """写入当前刚生成完的干净 chunk（shape: [B, H, S_chunk, D]）。"""
        if len(self.sink_kv) < self.sink_chunks:
            self.sink_kv.append((k_chunk, v_chunk))
        else:
            self.window_kv.append((k_chunk, v_chunk))
            if len(self.window_kv) > self.window_chunks:
                self.window_kv.pop(0)                         # 驱逐窗口外最早的 chunk

    def get_context(self):
        """拼出当前步可见的 (K_ctx, V_ctx)，总长度恒 ≤ (sink + window) * S_chunk。"""
        items = self.sink_kv + self.window_kv
        if not items:
            return None, None
        k_ctx = torch.cat([kv[0] for kv in items], dim=2)
        v_ctx = torch.cat([kv[1] for kv in items], dim=2)
        return k_ctx, v_ctx
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–8 行（`build_block_causal_mask`）**：把每个 token 映射到所属块编号 `chunk_ids`，用广播比较 `chunk_ids[:, None] >= chunk_ids[None, :]` 一次性生成块因果掩码：同一块内任意两个 token 互相可见（双向），不同块之间只能看历史块（因果）。
- **第 10–25 行（`RollingKVCache.append_chunk`）**：前 `sink_chunks` 个块（通常包含参考图与首帧锚点）写入 `sink_kv` 永不驱逐；之后的块写入 `window_kv`，超过窗口上限时弹出最早的旧块，把推理显存与注意力耗时锁死为常数。
- **第 27–33 行（`get_context`）**：在序列维（`dim=2`）把永驻锚点与滚动窗口拼成当前步可见的 `(K_ctx, V_ctx)` 供注意力复用。

</details>

## 7. Self-Forcing：训练时就像推理一样

CausVid 的学生训练时，上下文来自真实视频（或教师生成的视频）；推理时上下文却是它自己生成的帧。Self-Forcing [[5]](#ref-5) 消除了这个不一致，是 Muse 博客点名的第二项核心技术。

### 7.1 问题：exposure bias

自回归模型训练时，上下文是真实视频（teacher forcing），或加了噪声的真实视频（diffusion forcing）；推理时上下文却是自己之前生成的、带着误差的帧。训练从没见过自己的误差，推理时误差一块块累积，视频越往后越崩：颜色漂移、身份变化、画面变糊。这个问题在 NLP 里很早就有，经典的缓解办法是 Scheduled Sampling（[arXiv:1506.03099](https://arxiv.org/abs/1506.03099)）。

<figure class="fvd">
<svg viewBox="0 0 1040 290" role="img" aria-label="Teacher Forcing、Diffusion Forcing 与 Self Forcing 对比">
 <g>
  <text class="lbl" x="10" y="60">Teacher Forcing</text><text class="xs" x="10" y="78">上下文 = 真实帧</text>
  <rect class="io" x="200" y="40" width="60" height="44" rx="6"/><text class="xs" x="230" y="66" text-anchor="middle">真实 1</text>
  <rect class="io" x="270" y="40" width="60" height="44" rx="6"/><text class="xs" x="300" y="66" text-anchor="middle">真实 2</text>
  <rect class="io" x="340" y="40" width="60" height="44" rx="6"/><text class="xs" x="370" y="66" text-anchor="middle">真实 3</text>
  <rect class="blue" x="420" y="40" width="60" height="44" rx="6" style="stroke-width:2.2"/><text class="xs" x="450" y="66" text-anchor="middle">生成 4</text>
  <text class="sm" x="510" y="58">训练时看真实历史，推理时看自己的历史</text><text class="sm" x="510" y="76">→ 训练和推理分布不一致，误差累积</text>
 </g>
 <g>
  <text class="lbl" x="10" y="150">Diffusion Forcing</text><text class="xs" x="10" y="168">上下文 = 加噪真实帧</text>
  <rect class="io dash" x="200" y="130" width="60" height="44" rx="6"/><text class="xs" x="230" y="156" text-anchor="middle">真实+噪</text>
  <rect class="io dash" x="270" y="130" width="60" height="44" rx="6"/><text class="xs" x="300" y="156" text-anchor="middle">真实+噪</text>
  <rect class="io dash" x="340" y="130" width="60" height="44" rx="6"/><text class="xs" x="370" y="156" text-anchor="middle">真实+噪</text>
  <rect class="blue" x="420" y="130" width="60" height="44" rx="6" style="stroke-width:2.2"/><text class="xs" x="450" y="156" text-anchor="middle">生成 4</text>
  <text class="sm" x="510" y="148">噪声模拟「不完美的历史」，有所缓解</text><text class="sm" x="510" y="166">→ 但噪声 ≠ 模型自己的误差</text>
 </g>
 <g>
  <text class="lbl" x="10" y="240">Self Forcing</text><text class="xs" x="10" y="258">上下文 = 自己生成的帧</text>
  <rect class="violet" x="200" y="220" width="60" height="44" rx="6"/><text class="xs" x="230" y="246" text-anchor="middle">自生成 1</text>
  <rect class="violet" x="270" y="220" width="60" height="44" rx="6"/><text class="xs" x="300" y="246" text-anchor="middle">自生成 2</text>
  <rect class="violet" x="340" y="220" width="60" height="44" rx="6"/><text class="xs" x="370" y="246" text-anchor="middle">自生成 3</text>
  <rect class="blue" x="420" y="220" width="60" height="44" rx="6" style="stroke-width:2.2"/><text class="xs" x="450" y="246" text-anchor="middle">生成 4</text>
  <path class="arr v" d="M402 242 H418" marker-end="url(#ah-v)"/>
  <text class="sm" x="510" y="238">训练时真的按推理方式逐块 rollout（带 KV Cache）</text><text class="sm" x="510" y="256">→ 在整段生成视频上算 DMD / GAN 损失，训练 = 推理</text>
 </g>
</svg>
<figcaption><b>图 3　三种自回归训练方式。</b> 都是在给定前 3 块的条件下生成第 4 块，区别在于训练时前 3 块从哪里来。Self Forcing 让模型在训练中就面对自己的误差，并学会纠正。</figcaption>
</figure>

### 7.2 做法

- 训练时学生**真的逐块生成**整段视频：第 1 块从噪声生成，然后放进 KV Cache 作为第 2 块的上下文，依次类推，和推理完全一样。
- 生成完整段之后，在**整段视频**上算分布匹配损失（DMD、SiD 或 GAN 都可以），而不是逐帧和真实视频比。这样的损失天然是视频级的，能惩罚长程的不一致。
- **省显存**：每一块的少步去噪里随机选一步作为最后一步，只在这一步保留梯度，其余步在 `no_grad` 下运行；历史块的梯度也截断。这样整段 rollout 的训练成本可以承受。
- **滚动 KV Cache**：只保留最近若干块的 K、V，可以生成比训练时更长的视频。

Muse 博客说学生是“通过 self-forcing 和 distribution matching distillation”训练出来的，就是本节加上[第 4 节](#4-dmd分布匹配蒸馏)：用 Self-Forcing 的方式 rollout，用 DMD 的梯度更新。

> **易错点**
>
> 1. **Self-Forcing 不是一个新的损失，而是一种产生训练样本的方式。** 损失仍然是 DMD（或 SiD、GAN）；变化在于输入学生的上下文来自学生自己。
> 2. **训练成本随 rollout 长度增长。** 训练时 rollout 几秒，生成长视频时仍然会逐渐退化，见[第 7.3 节](#73-后续更长的视频)。

### 7.3 后续：更长的视频

Self-Forcing 训练时只 rollout 几秒，生成更长的视频还是会退化。[Self-Forcing++](https://arxiv.org/abs/2510.02283) 让学生先自己生成远超教师长度的视频，再从中截取片段让教师纠正，把稳定生成的长度推到分钟级。数字人对话可能持续几十分钟，Muse 的“参考图锚点 + 滚动窗口 + memory-aware 位置编码”也是在解决同一个问题。还有很多针对数字人的变体，比如 [AvatarForcing](https://arxiv.org/abs/2603.14331)、[LiveTalk](https://arxiv.org/abs/2512.23576)，对比见 [Muse 解析第 9.6 节](/deep-learning/muse-realtime-avatar/#96-和公开的实时数字人系统对比)。

### 7.4 轻实验：Exposure Bias 累积漂移与 Rolling KV Cache 扩展性

为了直观验证 exposure bias 和滚动 KV Cache 的开销差异，脚本 `code/avatar/fast_video_exp.py` 在 CPU 上运行了两组轻实验（原始数值保存在 `assets/fast-video-diffusion/fast_video_exp.json`）：

1. **长序列块因果去噪漂移**：构造 6 维“高自相关身份 + 音频驱动运动”潜空间序列，训练期仅看 8 个 chunk，测试期自回归 rollout 24 个 chunk（3 倍外推），并在写回缓存时加入轻微的 2 步去噪/潜空间衰减偏差，对比 Teacher Forcing、Diffusion Forcing 与 Self-Forcing 的平均 L2 漂移。
2. **KV Cache 显存与单块注意力算力**：按典型流式视频 DiT 配置（30 层、12 头、head_dim=128、BF16、每块 2400 tokens、每块 2 步去噪），计算全因果注意力与“4 块滚动窗口 + 1 块 Attention Sink”在 1–60 块（约 19.2 秒 @ 25 fps）下的显存和单块算力曲线。

<figure class="fvd">
<img src="/deep-learning/assets/fast-video-diffusion/exposure_bias_and_kv.png" alt="Autoregressive rollout drift under Teacher Forcing vs Diffusion Forcing vs Self-Forcing, and KV cache memory and per-chunk compute scaling" style="width:100%;height:auto;display:block">
<figcaption><b>图 4　Exposure Bias 累积漂移与滚动 KV Cache 扩展性实测。</b> (a) 训练长度 8 chunk、测试自回归 rollout 24 chunk 的平均 L2 漂移：Teacher Forcing 误差持续累积，Diffusion Forcing 有所缓解但仍存在系统性偏移，Self-Forcing 因训练期即面对自身生成误差，在 3 倍外推长度上保持低漂移。(b)(c) 全因果注意力的 KV 显存与单块注意力 FLOPs 随 chunk 数线性增长；采用“4 块滑窗 + 1 块 Sink 锚点”后，从第 5 块起显存锁定在 2.06 GB、单块算力锁定在 10.62 TFLOPs。</figcaption>
</figure>

| 实验维度 | 对比项 | Chunk 1 / 5 | Chunk 8（训练上限） / 20 | Chunk 24 / 60 |
|---|---|---:|---:|---:|
| **Rollout 漂移（Mean L2）** | Teacher Forcing | 0.0147（Chunk 1） | 0.4956（Chunk 8） | 0.8054（Chunk 24） |
| **Rollout 漂移（Mean L2）** | Diffusion Forcing | 0.0909（Chunk 1） | 0.3682（Chunk 8） | 0.4450（Chunk 24） |
| **Rollout 漂移（Mean L2）** | Self-Forcing（on-policy） | 0.0713（Chunk 1） | **0.0619**（Chunk 8） | **0.1983**（Chunk 24） |
| **KV Cache 显存（GB）** | Full Causal vs Rolling(4)+Sink(1) | 2.06 vs 2.06（Chunk 5） | 8.24 vs **2.06**（Chunk 20） | 24.72 vs **2.06**（Chunk 60） |
| **单块注意力算力（TFLOPs）** | Full Causal vs Rolling(4)+Sink(1) | 10.62 vs 10.62（Chunk 5） | 42.47 vs **10.62**（Chunk 20） | 127.40 vs **10.62**（Chunk 60） |

**现象观察**：Teacher Forcing 在 Chunk 1 误差最低（0.0147），因为训练时总能看到精确的真实历史，模型倾向于直接复制上一块；一旦进入自回归推理，轻微偏差被逐块放大，到 Chunk 24 漂移升至 0.8054。Diffusion Forcing 通过给历史加高斯噪声迫使模型减少对上一块的盲目依赖，Chunk 24 漂移降到 0.4450，但各向同性噪声仍不等于模型自身的结构化偏差。Self-Forcing 在训练期就按推理方式 rollout，Chunk 24 漂移降至 0.1983（较 Teacher Forcing 降低约 75%），同时配合“滚动滑窗 + Sink 锚点”把 60 块时的 KV 显存和单块算力同时压缩了 12 倍，这也是长时流式推理可落地且适配固定形状 CUDA Graph 的前提。

## 8. 推理加速：4-bit 量化、CUDA Graph 与融合 kernel

蒸馏减少了网络调用的次数，本节讨论怎样让每次调用更快。量化、FlashAttention 等通用的推理优化见 [高效推理](/deep-learning/efficient-inference/)，这里只讲扩散模型和 Muse 相关的部分。

### 8.1 4-bit 量化感知训练（QAT）

- **PTQ 和 QAT**：训练后量化（PTQ）直接把权重压到低精度，量化的基本做法见 [高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)。扩散模型压到 4-bit 时，PTQ 通常明显损失画质。量化感知训练（QAT）在训练时就插入“假量化”：前向按 4-bit 舍入，反向用直通估计（STE）让梯度绕过舍入操作，模型因此学会适应量化误差。
- **NVFP4**：Blackwell（B200 / GB200）原生支持的 4-bit 浮点格式。每 16 个数共享一个 FP8 缩放因子，再加一个张量级的缩放，比整数 INT4 更能容忍离群值。NVIDIA 的介绍：[NVFP4 训练](https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit)、[FLUX.2 的 NVFP4 推理](https://developer.nvidia.com/blog/scaling-nvfp4-inference-for-flux-2-on-nvidia-blackwell-data-center-gpus/)。
- **扩散模型量化的论文**：Q-Diffusion（[arXiv:2302.04304](https://arxiv.org/abs/2302.04304)，PTQ 的经典工作）、SVDQuant（[arXiv:2411.05007](https://arxiv.org/abs/2411.05007)，用一个低秩分支吸收离群值，实现 4-bit 扩散模型）、Attn-QAT（[arXiv:2603.00040](https://arxiv.org/abs/2603.00040)，4-bit attention 的 QAT）。
- Muse 博客说相对“2 步 BF16 基线”吞吐提升 8 倍。4-bit 应是其中最大的一块：权重和激活的显存带宽、tensor core 算力都约为 BF16 的 4 倍。这是推断，博客没有给出分解。

### 8.2 CUDA Graph 与融合 kernel

- **问题**：少步、小 batch 的推理里，一次前向由几千个小 kernel 组成，CPU 逐个下发 kernel 的开销（每个几微秒）会占到总时间的大头，GPU 反而在等待。
- **CUDA Graph**：把整段前向录制成一张图，之后一次性提交，消除逐个 launch 的开销。它要求输入形状固定，正好和“每块固定 8 帧、固定长度 KV Cache”的设计吻合。入门见 NVIDIA 的 [Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)；PyTorch 的 `torch.compile(mode="reduce-overhead")` 会自动使用 CUDA Graph。
- **融合 kernel**：把 LayerNorm（见[神经网络基础第 11.1 节](/deep-learning/nn-basics/#111-四种归一化)）、adaLN（见[DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）调制、激活函数、量化/反量化等逐元素操作合并成一个 kernel，减少显存读写。注意力部分用 FlashAttention 这类融合实现（[高效推理第 4 节](/deep-learning/efficient-inference/#4-flashattention)）。

> **易错点**
>
> 1. **CUDA Graph 录制的是固定的内存地址。** 每次调用前要把新输入拷贝进录制时用的那块缓冲区，而不是传一个新张量；形状变了就要重新录制。
> 2. **量化收益取决于瓶颈。** 小 batch 时推理通常受显存带宽限制，降低权重位宽收益最大；大 batch 时受算力限制，激活也要量化并用低精度 tensor core 才有收益。

### 8.3 轻实验：多条件 CFG 蒸馏延迟与 4-bit PTQ/QAT 少步对比

同样在 `code/avatar/fast_video_exp.py` 中（完整数据见 `assets/fast-video-diffusion/fast_video_exp.json`），我们实测了两条核心加速手段的效果：

1. **多条件 CFG 步数–延迟曲线**：用轻量 Mini-DiT 模块在 CPU 上实测 3 路多条件 CFG（3 NFE/步）、2 路标准 CFG（2 NFE/步）与 1 路 CFG 蒸馏模型（1 NFE/步）在 1–40 步下的单块延迟。
2. **少步采样下的 4-bit PTQ vs QAT**：在二维 6 模态环形分布的流匹配任务上，从 20 步教师蒸馏出 2/3/4 步学生，再对比 FP16 基线、W4A4 对称 PTQ（每通道权重 + 每 token 激活，无微调）与 W4A4 QAT（带 STE 直通估计、对 FP 学生输出做蒸馏微调）的重构 MSE 和 Sliced Wasserstein-1 距离。

<figure class="fvd">
<img src="/deep-learning/assets/fast-video-diffusion/cfg_dmd_and_quant.png" alt="Denoising steps vs measured latency for 3-way CFG vs 1-way distilled model, and few-step flow-matching error for FP16 vs 4-bit PTQ vs 4-bit QAT" style="width:100%;height:auto;display:block">
<figcaption><b>图 5　多条件 CFG 蒸馏的步数–延迟曲线与少步流匹配 4-bit PTQ/QAT 对比。</b> (a) 单步网络调用从 3 路压到 1 路直接带来约 3 倍加速；叠加步数从 40 步压到 2 步后，总 NFE 从 120 降至 2，实测单块延迟从 31.49 ms 降至 0.52 ms（约 60.6 倍）。(b) 2–4 步少步采样下，直接做 4-bit PTQ 会使重构 MSE 暴涨数十倍（尤以 2 步最严重），经 STE 量化感知微调（QAT）后误差回落 73%–81%。</figcaption>
</figure>

| 实验（a）CFG 延迟对比 | 2 步延迟（NFE） | 16 步延迟（NFE） | 40 步延迟（NFE） | 单步均耗（ms） |
|---|---:|---:|---:|---:|
| 3-Way Multi-Cond CFG | 1.57 ms（6） | 12.60 ms（48） | 31.49 ms（120） | 0.787 |
| 2-Way Standard CFG | 1.05 ms（4） | 8.40 ms（32） | 21.00 ms（80） | 0.525 |
| CFG-Distilled / DMD（1-Way） | **0.52 ms（2）** | **4.14 ms（16）** | **10.36 ms（40）** | **0.259** |

| 实验（b）少步量化对比 | 2 步 MSE / Sliced $$W_1$$ | 3 步 MSE / Sliced $$W_1$$ | 4 步 MSE / Sliced $$W_1$$ |
|---|---:|---:|---:|
| FP16 基线 | 0.00131 / 0.0918 | 0.00079 / 0.0912 | 0.00089 / 0.0943 |
| 4-bit PTQ（W4A4，无微调） | 0.15872 / 0.2416 | 0.09589 / 0.1974 | 0.06631 / 0.1761 |
| 4-bit QAT（W4A4 + STE） | **0.02995 / 0.1102** | **0.02406 / 0.1156** | **0.01762 / 0.1040** |

**现象观察**：在少步流匹配模型中，每一步的步长 $$\Delta t = 1/S$$ 很大，量化引入的速度场误差直接按 $$\Delta t$$ 放大，且缺少后续步去“修补”，因此 2 步下 4-bit PTQ 的 MSE 飙升到 0.15872（4 步时为 0.06631）；引入 QAT 后，网络在训练期适应了 4-bit 舍入噪声，2 步 MSE 降回 0.02995（下降 81.1%），分布距离 Sliced $$W_1$$ 也从 0.2416 回到 0.1102，已接近 FP16 基线（0.0918）。这也印证了实时视频蒸馏模型在压到 2 步、4-bit 时通常必须配合 QAT 而非简单 PTQ。

## 9. 总结

| 问题 | 技术 | 做法 | 代价 | Muse 中的作用 |
|---|---|---|---|---|
| 每步要多次调用 | CFG 蒸馏（[第 3 节](#3-cfg-与-cfg-蒸馏)） | 教师一侧用 CFG，学生直接学带 guidance 的分布 | guidance 强度在训练时固定 | 三路 CFG → 无 CFG |
| 步数太多 | DMD / DMD2（[第 4 节](#4-dmd分布匹配蒸馏)、[第 5 节](#5-dmd2-与同类方法)） | 反向 KL 的梯度 = fake score − real score | 训练时三个网络；fake score 要跟上学生 | 40 步 → 2 步 |
| 必须整段生成 | Diffusion Forcing、CausVid（[第 6 节](#6-因果视频扩散diffusion-forcing-与-causvid)） | 每帧独立噪声；双向教师 → 因果学生 | 因果模型看不到未来 | 双向 → 块因果 + KV Cache |
| 误差逐块累积 | Self-Forcing（[第 7 节](#7-self-forcing训练时就像推理一样)） | 训练时逐块 rollout，在整段视频上算损失 | 训练成本随 rollout 长度增长 | 长时间稳定 |
| 每次调用太慢 | 4-bit QAT、CUDA Graph、融合 kernel（[第 8 节](#8-推理加速4-bit-量化cuda-graph-与融合-kernel)） | 低位宽计算；消除 launch 开销；减少显存读写 | 需要硬件支持；输入形状固定 | 吞吐再高 8 倍 |

## 10. 自检

1. 实时视频生成比离线视频生成多了哪三个难点？分别靠什么技术解决？
2. [式 (2)](#eq-2) 的多条件 CFG 每步要几次网络调用？训练时要怎样丢弃条件？
3. DMD 为什么要在加噪之后的分布上比较，而不是直接比较 $$p_{\text{fake}}$$ 和 $$p_{\text{real}}$$？
4. 写出 DMD 的梯度，并说明它为什么只需要两个 score 之差。
5. fake score 网络学的是什么？为什么要在线训练？
6. 训练学生时，梯度为什么不能穿过两个 score 网络？
7. DMD 用回归损失防止模式坍缩，DMD2 去掉它之后靠什么保持稳定？
8. 为什么 DMD 的学生有可能比教师好？
9. 双向视频模型为什么不能流式生成？Diffusion Forcing 改变了训练的哪一点？
10. 什么是 exposure bias？Self-Forcing 怎样消除它？为什么它的训练成本还能承受？
11. CUDA Graph 为什么特别适合少步、固定块大小的推理？

<details markdown="1">
<summary>参考答案</summary>

1. 步数和 CFG（DMD 蒸馏，CFG 只在教师一侧）；流式（Diffusion Forcing、CausVid，块因果 + KV Cache）；长时间稳定（Self-Forcing）。另外每次调用要足够快（量化、CUDA Graph）。
2. 3 次：$$v(\varnothing, \varnothing)$$、$$v(r, \varnothing)$$、$$v(r, a)$$。训练时要以一定概率只丢掉音频、同时丢掉音频和参考图，让这三种条件组合都被训练到。
3. 两个分布都集中在高维空间里很薄的一层上，几乎不重叠，KL 散度无意义、梯度不可用；加噪让两个分布铺开、互相重叠，并且加噪后的 score 正是扩散模型能估计的量。
4. [式 (4)](#eq-4)：$$\nabla_\theta\mathcal{L} = \mathbb{E}[\lambda_t(s_{\text{fake}} - s_{\text{real}})^\top\partial x_t/\partial\theta]$$。对反向 KL 用重参数化（见[数学基础第 5.3 节](/deep-learning/math-foundation/#53-重参数化)）求导，$$\log p_\theta$$ 对参数的直接导数的期望是 $$\nabla_\theta\int p_\theta = 0$$，只剩 $$\nabla_x(\log p_{\text{fake}} - \log p_{\text{real}})$$ 这一项。
5. 学生当前输出分布（加噪后）的 score。学生每一步都在变，fake score 必须跟着更新，否则给出的是过时分布的 score，梯度方向错误。
6. 学生要改的是自己的样本，让它更像教师分布；梯度穿过 fake 网络，就变成学生在影响“对学生分布的估计”，优化目标被破坏。两个 score 在这一步都视为常数。
7. TTUR（fake score 每步更新 5 次，始终准确跟上学生），以及 GAN 损失（用真实图片提供额外的监督）。
8. 不逐点复制教师多步采样（尤其高 CFG）的误差；反向 KL 偏向高密度模式，牺牲多样性换取单个样本的质量；GAN 损失让学生直接从真实数据学习。
9. 每一帧的注意力都要看到所有帧，包括未来的帧，所以必须整段一起去噪。Diffusion Forcing 给每帧独立的噪声水平，训练一个因果模型，使“历史干净、当前带噪”的自回归生成成为训练中见过的情形。
10. 训练时上下文是真实（或加噪的真实）帧，推理时是模型自己生成的、带误差的帧，误差因此在推理时逐块累积。Self-Forcing 训练时就按推理方式逐块生成，并在整段视频上算分布匹配损失。每块只在随机选的一步保留梯度，历史块截断梯度，所以显存可以承受。
11. 少步、小 batch 时 CPU 逐个下发 kernel 的开销占大头；CUDA Graph 一次提交整段前向。它要求输入形状固定，而固定块大小、固定长度的 KV Cache 正好满足。

</details>

## 11. 要点回顾

- 实时视频要同时解决**步数和 CFG**、**流式生成**和**长时间稳定**三个问题，再加上每次网络调用的速度。Muse 的组合是：DMD + Self-Forcing 蒸馏出 2 步、无 CFG 的块因果学生，再用 4-bit QAT、CUDA Graph 和融合 kernel 提速。
- **多条件 CFG** 每步要 3 次调用；DMD 把 CFG 只放在教师一侧，学生直接学带 guidance 的分布，推理时不再需要 CFG。
- **DMD**：在加噪后的分布上最小化反向 KL，梯度是 $$s_{\text{fake}} - s_{\text{real}}$$，等价于 fake 网络和教师的去噪结果之差；fake score 网络在线拟合学生当前的样本。
- **DMD2**：去掉回归损失，用 TTUR 保持 fake score 准确，用 GAN 损失引入真实数据，并支持多步学生。
- **Diffusion Forcing** 让每帧有独立的噪声水平，**CausVid** 用 DMD 把双向教师蒸馏成因果学生。
- **Self-Forcing** 在训练时就逐块 rollout，用学生自己生成的上下文训练，消除 exposure bias。
