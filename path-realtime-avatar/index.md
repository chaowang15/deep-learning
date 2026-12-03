---
date: 2026-12-02 17:00:00 -0800
tags: [Diffusion, Flow Matching, DiT, LoRA, Distillation, "Video & Avatar"]
keywords: >-
  learning path, roadmap, real-time video avatar, talking head, streaming avatar, causal 3D VAE, video DiT, 3D RoPE, Flow Matching, latent diffusion, DiT, adaLN-Zero, LoRA, DMD, Self-Forcing, rolling KV cache, audio-driven lip sync, speaker-specific fine-tuning, 3D Gaussian Splatting head avatar, half-body avatar, co-speech gesture, VAD ASR LLM TTS, barge-in, WebRTC, quantization.
summary: >-
  专题指南第 1 篇：把站内分散在基础、扩散模型、[Transformer](/deep-learning/transformer-study/)、Latent 扩散、微调与控制、视频与数字人、工程专题和三维视觉里的文章，串成一条从零到定制化实时视频数字人的 8 步主线。附一张带可并行分支的路线图；区分三类读者（完整走完、从扩散或 Transformer 基础切入、只想先跑通说话人头像的最短路径）；每一步讲清为什么学、读哪几节、哪些可以先跳过、怎样衔接下一步和通关标准。最后给出常见弯路清单、综合自检题和后续专题预告。
layout: note
title: "专题指南：从零到定制化实时视频数字人"
description: "A learning path from zero to a customized real-time video avatar: eight steps across math, Transformers, Flow Matching, latent diffusion, DiT, LoRA, causal 3D VAE and video DiT, few-step distillation and Self-Forcing, audio-driven lip sync, speaker-specific fine-tuning, half-body gestures, and end-to-end real-time systems, with a roadmap diagram, reading strategies, pitfalls and a final self-test."
---

<style>
.pth{margin:1.6em 0}
.pth svg{width:100%;height:auto;display:block}
.pth figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.pth svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
.pth svg .sm{font-size:11.5px;fill:#667085}
.pth svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#444b55}
.pth svg .lbl{font-size:13.5px;font-weight:600}
.pth svg .ttl{font-size:15px;font-weight:700}
.pth svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.6}
.pth svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.6}
.pth svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.6}
.pth svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.6}
.pth svg .red{fill:#f9e4e1;stroke:#b3402f;stroke-width:1.6}
.pth svg .dash{stroke-dasharray:6 4}
.pth svg .arrow{fill:none;stroke:#202124;stroke-width:1.6}
.pth svg .branch{fill:none;stroke:#667085;stroke-width:1.4;stroke-dasharray:5 4}
.pth svg .fast{fill:#3f7a4f;stroke:none}
.pth svg .fasttxt{font-size:10.5px;font-weight:700;fill:#fff;text-anchor:middle}
@media (max-width:560px){.pth svg .mono,.pth svg .sm{font-size:13px}.pth svg .lbl{font-size:15px}}
</style>

这是“专题指南”分类的第一篇。站内的文章按类别排列：基础、经典生成模型、扩散模型、[Transformer](/deep-learning/transformer-study/)、Latent 扩散、微调与控制、视频与数字人、工程专题、三维视觉。每一篇都讲得比较细，但**想做出一个能实时对话、而且像某个特定的人的视频数字人，需要的知识横跨其中八个类别**，按分类顺序读下来要绕很多弯路，也很难判断哪些细节现在用不上。

这篇不重复任何一篇的内容，只做三件事：

1. 把所有相关文章按**依赖关系**重新排成 8 步，每一步说清楚为什么要学、读哪几节、哪些现在可以跳过；
2. 每一步给一个**通关标准**，你可以用它判断能不能进入下一步；
3. 把容易走错的路和综合检验题放在最后。

下面是整条路线的全景图。实线是主线，虚线是可以并行或按需选读的分支；绿色小圆点标出的是“只想先跑通说话人头像原型”的最短路径。

<figure class="pth">
<svg viewBox="0 0 940 560" role="img" aria-label="从零到定制化实时视频数字人的八步学习路线图">
  <defs>
    <marker id="pth-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#202124"/></marker>
    <marker id="pth-ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#667085"/></marker>
  </defs>

  <text x="20" y="26" class="ttl">第一段：通用地基（图像生成）</text>
  <text x="500" y="26" class="ttl">第二段：跨入视频</text>

  <!-- Row 1 -->
  <rect x="20" y="40" width="200" height="112" rx="10" class="blue"/>
  <text x="34" y="64" class="lbl">Step 1 · 数学与 NN 地基</text>
  <text x="34" y="86" class="mono">math-foundation</text>
  <text x="34" y="104" class="mono">nn-basics</text>
  <text x="34" y="122" class="mono">transformer-study</text>
  <text x="34" y="141" class="sm">KL · AdamW · 注意力</text>

  <rect x="250" y="40" width="200" height="112" rx="10" class="blue"/>
  <text x="264" y="64" class="lbl">Step 2 · Latent 与 Flow</text>
  <text x="264" y="86" class="mono">generative-models-1-vae</text>
  <text x="264" y="104" class="mono">diffusion-study · ddpm-…</text>
  <text x="264" y="122" class="mono">flow-matching</text>
  <text x="264" y="141" class="mono">latent-diffusion</text>

  <rect x="480" y="40" width="200" height="112" rx="10" class="blue"/>
  <text x="494" y="64" class="lbl">Step 3 · DiT 与微调接口</text>
  <text x="494" y="86" class="mono">dit</text>
  <text x="494" y="104" class="mono">lora</text>
  <text x="494" y="122" class="mono">controlnet · ip-adapter</text>
  <text x="494" y="141" class="sm">adaLN-Zero · 条件注入</text>

  <rect x="710" y="40" width="210" height="112" rx="10" class="warm"/>
  <text x="724" y="64" class="lbl">Step 4 · 因果 3D VAE 与视频 DiT</text>
  <text x="724" y="86" class="mono">video-dit-vae</text>
  <text x="724" y="108" class="sm">时间压缩 · 时空 token</text>
  <text x="724" y="126" class="sm">3D RoPE</text>

  <path d="M220 96H246" class="arrow" marker-end="url(#pth-ar)"/>
  <path d="M450 96H476" class="arrow" marker-end="url(#pth-ar)"/>
  <path d="M680 96H706" class="arrow" marker-end="url(#pth-ar)"/>

  <!-- elbow from step 4 to step 5 -->
  <path d="M815 152V196H120V232" class="arrow" marker-end="url(#pth-ar)"/>
  <text x="130" y="190" class="sm">视频底座就绪，进入实时化</text>

  <text x="20" y="224" class="ttl">第三段：实时流式与定制化</text>

  <!-- Row 2 -->
  <rect x="20" y="240" width="200" height="124" rx="10" class="warm"/>
  <text x="34" y="264" class="lbl">Step 5 · 少步蒸馏与流式</text>
  <text x="34" y="286" class="mono">fast-video-diffusion</text>
  <text x="34" y="304" class="mono">muse-realtime-avatar</text>
  <text x="34" y="322" class="mono">realtime-avatar-open-arch</text>
  <text x="34" y="340" class="mono">streaming-avatar-from-scratch</text>
  <text x="34" y="357" class="sm">DMD · Self-Forcing · 滚动 KV</text>

  <rect x="250" y="240" width="200" height="124" rx="10" class="green"/>
  <text x="264" y="264" class="lbl">Step 6 · 声音驱动与说话人</text>
  <text x="264" y="288" class="mono">audio-driven-lipsync</text>
  <text x="264" y="306" class="mono">personal-avatar-finetuning</text>
  <text x="264" y="330" class="sm">动态身份：口型、纹理、头动</text>
  <text x="264" y="348" class="sm">静态像 ≠ 动态像</text>

  <rect x="480" y="240" width="200" height="124" rx="10" class="green"/>
  <text x="494" y="264" class="lbl">Step 7 · 半身与手部动作</text>
  <text x="494" y="288" class="mono">upper-body-hand-avatar</text>
  <text x="494" y="312" class="sm">端到端 vs 两阶段骨架引导</text>
  <text x="494" y="330" class="sm">先稳住头像，再扩到半身</text>

  <rect x="710" y="240" width="210" height="124" rx="10" class="red"/>
  <text x="724" y="264" class="lbl">Step 8 · 实时系统与部署</text>
  <text x="724" y="288" class="mono">realtime-avatar-system</text>
  <text x="724" y="306" class="mono">efficient-inference</text>
  <text x="724" y="324" class="mono">large-scale-training</text>
  <text x="724" y="347" class="sm">三态 · 打断 · WebRTC · 延迟账</text>

  <path d="M220 302H246" class="arrow" marker-end="url(#pth-ar)"/>
  <path d="M450 302H476" class="arrow" marker-end="url(#pth-ar)"/>
  <path d="M680 302H706" class="arrow" marker-end="url(#pth-ar)"/>
  <!-- step 6 -> step 8 skipping step 7 (head-only path) -->
  <path d="M350 364V392H815V368" class="arrow dash" marker-end="url(#pth-ar)"/>
  <text x="560" y="410" class="sm" text-anchor="middle">只做头像：Step 6 直接接 Step 8</text>

  <!-- Parallel branches -->
  <text x="20" y="444" class="ttl">可并行或按需选读的分支</text>
  <rect x="250" y="456" width="200" height="76" rx="10" fill="#fff" stroke="#667085" stroke-width="1.5" class="dash"/>
  <text x="264" y="480" class="lbl">分支 A · 3DGS 头部路线</text>
  <text x="264" y="500" class="mono">3dgs</text>
  <text x="264" y="518" class="sm">与 Step 6 对照；前置 3d-basics</text>
  <path d="M350 456V424" class="branch" marker-end="url(#pth-ar2)"/>

  <rect x="480" y="456" width="200" height="76" rx="10" fill="#fff" stroke="#667085" stroke-width="1.5" class="dash"/>
  <text x="494" y="480" class="lbl">分支 B · 半身手势路线</text>
  <text x="494" y="500" class="mono">3d-animation</text>
  <text x="494" y="518" class="sm">骨架、蒙皮；Step 7 按需回看</text>
  <path d="M580 456V368" class="branch" marker-end="url(#pth-ar2)"/>

  <rect x="20" y="456" width="200" height="76" rx="10" fill="#fff" stroke="#667085" stroke-width="1.5" class="dash"/>
  <text x="34" y="480" class="lbl">分支 C · 可选加深</text>
  <text x="34" y="500" class="mono">ddim · score-sde · metrics</text>
  <text x="34" y="518" class="sm">不在主线上，卡住时再查</text>

  <!-- fast path badges -->
  <circle cx="436" cy="56" r="9" class="fast"/><text x="436" y="60" class="fasttxt">★</text>
  <circle cx="906" cy="56" r="9" class="fast"/><text x="906" y="60" class="fasttxt">★</text>
  <circle cx="206" cy="256" r="9" class="fast"/><text x="206" y="260" class="fasttxt">★</text>
  <circle cx="436" cy="256" r="9" class="fast"/><text x="436" y="260" class="fasttxt">★</text>
  <circle cx="906" cy="256" r="9" class="fast"/><text x="906" y="260" class="fasttxt">★</text>

  <circle cx="730" cy="470" r="9" class="fast"/><text x="730" y="474" class="fasttxt">★</text>
  <text x="748" y="475" class="sm">最短路径经过的步骤（Step 2、4、5、6、8）</text>
  <path d="M722 505H752" class="arrow" marker-end="url(#pth-ar)"/>
  <text x="760" y="509" class="sm">主线依赖</text>
  <path d="M722 527H752" class="branch" marker-end="url(#pth-ar2)"/>
  <text x="760" y="531" class="sm">并行 / 按需分支</text>
</svg>
<figcaption>整条路线分三段：Step 1–3 是图像生成的通用地基，Step 4 把它推广到视频，Step 5–8 是实时流式、说话人定制、半身扩展和系统部署。暖色是视频与实时化的核心难点，绿色是定制化，红色是系统工程。虚线是不在主线上、可以并行或按需选读的内容。</figcaption>
</figure>

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-怎样使用这份指南) | 怎样使用这份指南 | 三类读者各走哪条路；每一步的统一结构 |
| [2](#2-step-1数学神经网络与-transformer-地基) | Step 1：数学、神经网络与 Transformer 地基 | 必读与可跳过；通关标准 |
| [3](#3-step-2latent-空间扩散模型与-flow-matching) | Step 2：Latent 空间、扩散模型与 Flow Matching | 为什么现代视频模型选直线路径 |
| [4](#4-step-3dit-主干与低成本微调接口) | Step 3：DiT 主干与低成本微调接口 | adaLN-Zero、条件注入、LoRA |
| [5](#5-step-4跨入视频因果-3d-vae视频-dit-与-3d-rope) | Step 4：跨入视频 | 因果 3D VAE、视频 DiT、3D RoPE |
| [6](#6-step-5从离线慢生成到实时流式) | Step 5：从离线慢生成到实时流式 | DMD、Self-Forcing、滚动 KV Cache、手写最小系统 |
| [7](#7-step-6声音驱动与特定说话人定制) | Step 6：声音驱动与特定说话人定制 | 动态身份；视频扩散微调、3DGS 头部、风格适配器 |
| [8](#8-step-7从头像到半身与手部动作) | Step 7：从头像到半身与手部动作 | 端到端 vs 两阶段；何时上半身 |
| [9](#9-step-8端到端实时交互系统与部署工程) | Step 8：端到端实时交互系统与部署工程 | 管线、三态与打断、量化、WebRTC 延迟账 |
| [10](#10-常见弯路与避坑清单) | 常见弯路与避坑清单 | 六个典型错误 |
| [11–12](#11-通关总自检) | 通关总自检、后续专题预告 | 综合题与折叠答案 |

### 前置说明

- **编程基础**：能读懂 PyTorch 代码，知道 `nn.Module`、张量形状和一次训练循环是什么。其余数学和神经网络知识从 Step 1 开始补。
- **本文的角度**：这里不介绍任何新论文，也不展开原文的推导和实验；凡是要细节，都点到具体章节。每篇原文的参考资料和出处在原文里。
- **链接约定**：形如“第 7.3 节”的链接指向原文的具体小节，读到该节再展开，不需要把整篇读完。
- **关于两篇新文章**：[视频基础模型底座：因果 3D VAE、视频 DiT 与 3D RoPE 从零拆解](/deep-learning/video-dit-vae/)和[从零实现流式音频驱动数字人：块因果 DiT、滚动 KV Cache 与 Self-Forcing](/deep-learning/streaming-avatar-from-scratch/)分别是 Step 4 和 Step 5 的主角。

## 1. 怎样使用这份指南

### 1.1 三类读者

| 读者 | 起点 | 路线 | 说明 |
|---|---|---|---|
| **纯初学者**：没有系统学过扩散模型和 Transformer | Step 1 | 完整走完 Step 1 → 8 | 第一遍可以按每步的“可先跳过”清单大幅压缩，把时间花在通关标准上 |
| **有基础的读者**：已经会写 DDPM 和 Transformer，了解 latent 扩散 | Step 4 或 Step 5 | 先做 Step 2、3 的通关自检；全部答得出就从 Step 4 开始；只缺 DiT 和 LoRA 就从 Step 3 开始 | Step 4 以后的内容在公开课程里几乎没有系统讲解，是本指南的重点 |
| **只想先跑通说话人头像原型的读者** | Step 2 | Step 2（只读 Flow Matching 和 Latent 扩散）→ Step 4 → Step 5 → Step 6 → Step 8 | 即图中带 ★ 的步骤；跳过 Step 7 和 Step 3 的大部分细节。需要容忍：对 DiT 内部细节只能“会用、不会改” |

最短路径不是偷懒的路径：它省掉的是**手写和改造的能力**，没有省掉概念。每一步的通关标准在最短路径上同样要过一遍，只是自检可以只做与路径相关的题。

### 1.2 每一步的统一结构

下面每一步都按同样的五段写：

- **为什么学**：这一步在整条路线里解决什么问题，缺了它后面会在哪里卡住；
- **学哪几节**：必读的章节，以及可以先跳过的部分；
- **怎么衔接下一步**：这一步的哪个结论会在下一步被直接用上；
- **通关标准**：用几句可检验的话描述“真正学会”的样子；
- **用时参考**：仅作粗略估计，跟个人基础有关。

## 2. Step 1：数学、神经网络与 Transformer 地基

### 为什么学

后面所有文章的推导都默认你熟悉概率、KL 散度（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）和注意力的基本形状。这一步不需要把教科书读完，要的是**几个会反复遇到的概念**：高斯的重参数化（见[数学基础第 5.3 节](/deep-learning/math-foundation/#53-重参数化)）、KL 和反向 KL 的区别、期望与方差的运算，以及注意力和归一化的结构。缺了它们，Step 2 的 ELBO（见[数学基础第 9.2 节](/deep-learning/math-foundation/#92-证据下界-elbo)）推导和 Step 5 的 DMD（见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)）都会读成“符号堆”。

### 学哪几节

| 必读 | 内容 | 为什么要 |
|---|---|---|
| [数学基础第 5.3 节](/deep-learning/math-foundation/#53-重参数化) | 高斯的重参数化 | VAE 和扩散模型的采样都用它 |
| [数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)、[第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl) | KL 散度；前向 KL 与反向 KL | Step 5 的 DMD 优化的正是反向 KL，两个方向的行为完全不同 |
| [数学基础第 9.2 节](/deep-learning/math-foundation/#92-证据下界-elbo) | 证据下界 ELBO | VAE 和 DDPM 的训练目标都是它 |
| [神经网络基础第 7.1 节](/deep-learning/nn-basics/#71-从-sgd-到-adamw)、[第 7.3 节](/deep-learning/nn-basics/#73-ema参数的滑动平均) | 从 SGD 到 AdamW；参数的滑动平均 EMA | 后面所有训练都用 AdamW 加 EMA |
| [神经网络基础第 6.2 节](/deep-learning/nn-basics/#62-零初始化让新模块从什么都不做开始)、[第 11.2 节](/deep-learning/nn-basics/#112-条件归一化) | 零初始化；条件归一化 | Step 3 的 adaLN-Zero 和 LoRA 的初始化都建立在这里 |
| [Transformer 第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)、[第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)、[第 3.8 节](/deep-learning/transformer-study/#38-decoder-全流程) | 缩放点积注意力、多头注意力；Decoder 里的交叉注意力 | 音频和图像条件都是通过交叉注意力注入的 |
| [LLM 现代结构篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码) | RoPE 旋转位置编码 | Step 4 的 3D RoPE 和 Step 5 的 Rolling RoPE 都是它的推广，只要先理解“旋转 Q 和 K，注意力只看相对位置”这个思路 |
| [大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度) | 混合精度 | 视频模型的训练和推理几乎都用 bf16 |

**可以先跳过**：[数学基础](/deep-learning/math-foundation/)里的 Jacobian、马尔可夫链细节、SVD；[神经网络基础](/deep-learning/nn-basics/)里的 RNN 和转置卷积；[Transformer](/deep-learning/transformer-study/)里的 seq2seq 历史和 label smoothing。它们在后面某一步用到时再回头查。

### 怎么衔接下一步

KL 的方向性和 ELBO 在 Step 2 变成 VAE 和 DDPM（见[扩散模型原理第 1.1 节](/deep-learning/diffusion-study/#11-扩散模型在做什么)）的损失；注意力和零初始化（见[神经网络基础第 6.2 节](/deep-learning/nn-basics/#62-零初始化让新模块从什么都不做开始)）在 Step 3 变成 DiT 的 adaLN（见[DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）-Zero（见[DiT 篇第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)）；RoPE 在 Step 4 被推广到时间和空间三个维度。

### 通关标准

- 能说出前向 KL 和反向 KL 哪个“覆盖所有模式”、哪个“只抓住一个模式”，并解释为什么 DMD 选了后者；
- 能写出缩放点积注意力的 shape 变化，并说清楚交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）里 Q、K、V 各自来自哪里；
- 能用一句话解释 RoPE 为什么让注意力只依赖相对位置；
- 知道混合精度（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）下哪些量必须保持 fp32。

用时参考：有基础的读者半天，纯初学者 3–5 天。

## 3. Step 2：Latent 空间、扩散模型与 Flow Matching

### 为什么学

现代视频生成模型几乎都是“**VAE 压缩到 latent，在 latent 里用 Flow Matching（见[Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）训练一个 Transformer**”。这一步要把这个句子的每个词都弄懂：为什么要压缩、扩散怎么来的、为什么现在选 Flow Matching。

### 学哪几节

| 顺序 | 文章 | 读什么 |
|---|---|---|
| 1 | [VAE 与 VQ-VAE](/deep-learning/generative-models-1-vae/) | [第 1 节](/deep-learning/generative-models-1-vae/#1-背景latent-空间的空白)的背景和 [第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)的 ELBO；VQ-VAE 可只看[第 7.1 节](/deep-learning/generative-models-1-vae/#71-为什么要离散的-latent) |
| 2 | [扩散模型：从公式推导到理解](/deep-learning/diffusion-study/) | [第 3 节](/deep-learning/diffusion-study/#3-前向过程逐步加噪)的前向加噪，[第 4.4 节](/deep-learning/diffusion-study/#44-从-kl-到预测噪声)“从 KL 到预测噪声”，其余推导可以快速扫一遍 |
| 3 | [DDPM 从零实现](/deep-learning/ddpm-from-scratch/) | 跟着跑通[第 7 节](/deep-learning/ddpm-from-scratch/#7-训练)的训练和[第 8 节](/deep-learning/ddpm-from-scratch/#8-采样反向过程)的采样；[第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)的 CFG；[第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)的 ε、x₀、v 三种预测目标 |
| 4 | [Flow Matching 与 Rectified Flow](/deep-learning/flow-matching/) | 这一步最重要：[第 4 节](/deep-learning/flow-matching/#4-flow-matching)、[第 5 节](/deep-learning/flow-matching/#5-rectified-flow直线路径与-reflow)、[第 6 节](/deep-learning/flow-matching/#6-和-ddpmddim-的关系)、[第 7 节](/deep-learning/flow-matching/#7-实现) |
| 5 | [Latent Diffusion](/deep-learning/latent-diffusion/) | [第 3 节](/deep-learning/latent-diffusion/#3-为什么不在像素空间做)为什么不在像素空间做；[第 6 节](/deep-learning/latent-diffusion/#6-压缩倍数-f-怎么选)压缩倍数；[第 8 节](/deep-learning/latent-diffusion/#8-条件机制cross-attention-和拼接)条件机制 |

### 为什么现代视频模型选 Flow Matching 的直线路径

三个原因，都在 [Flow Matching 篇第 6 节](/deep-learning/flow-matching/#6-和-ddpmddim-的关系)和[第 9 节](/deep-learning/flow-matching/#9-sd3-和-flux-里的-flow-matching)里展开：

1. **目标最简单**：直线路径下训练目标就是 $$\epsilon - x_0$$，回归一个速度，没有 DDPM 里一堆随噪声表变化的系数；
2. **和 DDPM、DDIM（见[DDIM 篇第 3 节](/deep-learning/ddim/#3-构造能跳步的反向过程)）是同一个家族**：预测目标可以互相换算，直线路径上 Euler 一步就是 DDIM 一步，所以学过 DDPM 的知识不会作废；
3. **天然适合少步生成**：路径越直，同样步数下的积分误差越小，这正是 Step 5 做少步蒸馏的前提。

### 可先跳过

[Score SDE](/deep-learning/score-sde/)、[一致性模型](/deep-learning/consistency-models/)和 [DDIM](/deep-learning/ddim/) 单独成篇的部分（DDIM 的核心结论已在 DDPM 篇第 9 节和 Flow Matching 篇第 6.4 节出现）；DDPM 里 ELBO 的完整推导（[扩散篇第 4.2–4.3 节](/deep-learning/diffusion-study/#42-证据下界-elbo)）第一遍只要接受“最后等价于预测噪声”；[FID 等评测指标](/deep-learning/metrics/)等到需要比较模型时再读。

### 怎么衔接下一步

有了“latent + Flow Matching”这套框架，下一步要问的是：**用什么网络去预测速度？怎样把文字、图像、音频这些条件喂进去？**

### 通关标准

- 能手写 Flow Matching 的训练一步和 Euler 采样，并说明时间方向约定；
- 能解释“条件路径是直线，生成轨迹却是弯的”；
- 能说出 latent 空间相对像素空间省在哪里、代价是什么（自编码器是质量的上限，见 [Latent 扩散篇第 11.1 节](/deep-learning/latent-diffusion/#111-代价自编码器是质量的上限)）；
- 知道 CFG（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）为什么需要“有条件”和“无条件”两次前向。

用时参考：有基础的读者 1 天（主要看 Flow Matching），纯初学者 1–2 周。

## 4. Step 3：DiT 主干与低成本微调接口

### 为什么学

Step 2 的 U-Net（见[神经网络基础第 12.2 节](/deep-learning/nn-basics/#122-u-net)）只是演示用的网络；视频模型的主干是 Transformer。同时，后面做**特定说话人定制**时不会重训整个模型，而是用低秩适配器；做**音频和身份条件**时需要知道条件怎样接进网络。这一步就是把“主干”和“接口”备齐。

### 学哪几节

| 文章 | 读什么 | 为什么 |
|---|---|---|
| [DiT](/deep-learning/dit/) | [第 4 节](/deep-learning/dit/#4-patchify-与位置编码) Patchify；[第 5.2 节](/deep-learning/dit/#52-四种注入方式)至[第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)条件注入和 adaLN-Zero；[第 7.2 节](/deep-learning/dit/#72-换成-flow-matching)换成 Flow Matching | adaLN-Zero 让每个 block 从恒等映射开始，训练稳定；时间步和全局条件就是通过它调制每一层 |
| [LoRA](/deep-learning/lora/) | [第 4 节](/deep-learning/lora/#4-lora-的公式)公式和初始化；[第 9 节](/deep-learning/lora/#9-经典应用二视频生成里的-lora)视频生成里的 LoRA；[第 10 节](/deep-learning/lora/#10-组合强度和常见问题)组合与常见问题 | Step 6 的说话人微调以它为基础 |
| [ControlNet](/deep-learning/controlnet/) | [第 4 节](/deep-learning/controlnet/#4-结构和公式)结构和零初始化 | 理解“冻结主干 + 从零开始的旁路”这一类做法 |
| [IP-Adapter](/deep-learning/ip-adapter/) | [第 4.3 节](/deep-learning/ip-adapter/#43-解耦-cross-attention)解耦交叉注意力 | 参考图（身份）怎样注入而不破坏文本条件 |

### 这一步要抓住的三个想法

1. **adaLN-Zero**（[DiT 篇第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)）：把条件变成每层归一化的缩放、平移和门控，门控初始化为 0，所以新加入的条件通路从“什么都不做”开始，不会一上来就破坏已有能力。
2. **跨模态条件注入有两种基本形式**：全局的、低维的条件（时间、类别）走 adaLN；序列形式的、要逐位置对齐的条件（文本、音频、参考图）走交叉注意力或拼接。后面的数字人网络里这两类都有。
3. **LoRA（见[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）学的是低秩增量**：冻结原权重，只学 $$\Delta W = BA$$，B 初始化为 0；推理时可以合并，零额外开销。这决定了 Step 6 微调时“改什么、改多少”的预算。

### 可先跳过

[Stable Diffusion](/deep-learning/stable-diffusion/) 的模块拆解、[T2I-Adapter](/deep-learning/t2i-adapter/)、[ViT 与 CLIP](/deep-learning/vit-clip/) 的细节；ControlNet 和 IP-Adapter 在 SD 1.5 上的精确实现和 Diffusers 用法（[ControlNet 第 7 节](/deep-learning/controlnet/#7-sd-15-上的精确-controlnet)、[IP-Adapter 第 5 节](/deep-learning/ip-adapter/#5-sd-15-上的精确实现)）。

### 怎么衔接下一步

DiT 处理的是一张图的 token 序列。视频是一串帧，token 数会暴涨，位置也多了时间这一维——下一步就是回答怎样把 DiT 推广到视频。

### 通关标准

- 能写出一个 DiT block 的前向，包括 adaLN-Zero 的 6 个调制量；
- 能说清楚为什么零初始化让“加新条件”不会破坏已有模型；
- 能解释 LoRA 里 B 为什么初始化为 0、α/r 的作用，以及合并后的推理开销；
- 知道文本、参考图这类序列条件和时间步这类全局条件，各自走哪条通路。

用时参考：有基础的读者半天到 1 天，纯初学者 3–5 天。

## 5. Step 4：跨入视频：因果 3D VAE、视频 DiT 与 3D RoPE

### 为什么学

这一步是整条路线的分水岭。图像模型的知识在这里要做**三个跨越**，缺任何一个，后面的流式缓存、帧级音频对齐都无从谈起。

### 学哪一篇

[视频基础模型底座：因果 3D VAE、视频 DiT 与 3D RoPE 从零拆解](/deep-learning/video-dit-vae/)。这是 Step 4 唯一的主角，建议完整读。

### 三个核心跨越

| 跨越 | 从（图像） | 到（视频） | 后面哪里会用到 |
|---|---|---|---|
| **因果 3D VAE** | 2D 卷积，每张图独立编码 | 3D 卷积，在时间上也压缩；因果卷积只往过去看，所以可以逐块编码、逐块解码 | Step 5 的流式生成按块输出，靠它保证“已经解出的帧不会因为后面的帧改变” |
| **视频 DiT** | 一张图切成 patch，得到一串 token | 时间 × 空间的 token，序列长度随帧数线性增长，注意力代价按平方增长 | Step 5 的块因果注意力和 KV Cache，就是为了控制这个代价 |
| **3D RoPE** | 二维位置编码（行、列） | 时间、行、列三个维度各自旋转 | Step 5 滚动 KV Cache 时必须重映射时间位置，否则位置会越界 |

### 可先跳过

视频 VAE 的损失细节与具体的训练配方；不同开源模型 VAE 的结构差异。理解“压缩比和因果性”两个概念即可。

### 怎么衔接下一步

有了视频底座，你就有一个**离线、双向、几十步**的视频生成模型：质量好但慢，而且必须拿到整段才能生成。下一步要把它变成**实时、流式、几步**。

### 通关标准

- 能算出给定视频长度在因果 3D VAE 下得到多少个 latent 帧，并说清楚第一帧为什么要单独处理；
- 能估算一段视频的 token 数，并解释为什么全序列双向注意力不适合实时；
- 能解释 3D RoPE 把通道分给三个维度的做法，以及为什么它是“相对位置”；
- 能说出因果 VAE 与普通 3D VAE 的差别，以及为什么流式必须因果。

用时参考：有基础的读者 1–2 天，纯初学者 3–5 天（在 Step 1–3 之后）。

## 6. Step 5：从离线慢生成到实时流式

### 为什么学

这一步是整条路线里**工程和算法交叉最密集**的部分：把一个几十步、双向的视频扩散模型，变成 2–4 步、块因果、可以无限续写的流式学生。它分两层：先读透原理和公开架构，再亲手把最小系统走通。

### 学哪几篇

**第一层：原理与架构（读，不写代码）**

| 顺序 | 文章 | 读什么 |
|---|---|---|
| 1 | [视频扩散的实时加速](/deep-learning/fast-video-diffusion/) | [第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏) DMD 的分布匹配；[第 6 节](/deep-learning/fast-video-diffusion/#6-因果视频扩散diffusion-forcing-与-causvid)因果视频扩散；[第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样) Self-Forcing 解决 exposure bias |
| 2 | [Meta Muse 实时数字人技术解析](/deep-learning/muse-realtime-avatar/) | 一个完整产品级系统的架构拆解，帮你建立“整张图”；注意区分博客原文与推断 |
| 3 | [开源实时数字人架构对比](/deep-learning/realtime-avatar-open-arch/) | [第 3 节](/deep-learning/realtime-avatar-open-arch/#3-五个开源系统速览)五个开源系统对比；[第 6 节](/deep-learning/realtime-avatar-open-arch/#6-滚动-kv-cache-与-rope-时间位置重映射)滚动 KV Cache 与 RoPE 重映射；[第 7 节](/deep-learning/realtime-avatar-open-arch/#7-干净-kv-cache-与-history-corrupt)干净 KV Cache 与 History Corrupt；[第 8 节](/deep-learning/realtime-avatar-open-arch/#8-因果分块流式因果-3d-vae-与异步流水线)因果分块和异步流水线 |

**第二层：手写最小系统（动手）**

[从零实现流式音频驱动数字人](/deep-learning/streaming-avatar-from-scratch/)：对着它把**滚动 KV Cache、Rolling RoPE 和 Self-Forcing** 三段代码跑通。读完第一层再做这一层，效果最好，因为你会知道每一行代码背后在解决什么问题。

### 这一步要抓住的三件事

1. **DMD 学的是分布，不是轨迹**：它让学生一步（或几步）生成的分布，在反向 KL 的意义下贴近教师；这就是 Step 1 里强调反向 KL 的原因。
2. **Self-Forcing 解决训练和推理不一致**：流式推理时，模型看到的历史是它自己生成的，不是真实视频；训练时就必须这样展开，否则误差会逐块累积。
3. **滚动 KV Cache 的难点在位置，不在缓存**：窗口滚动时，旧块被丢弃，剩下块的时间位置必须重新映射，否则 3D RoPE 的时间维会越界（[开源架构篇第 6.2 节](/deep-learning/realtime-avatar-open-arch/#62-为什么不重映射就会崩手算-rope)有手算）。

### 可先跳过

[开源架构篇第 4 节](/deep-learning/realtime-avatar-open-arch/#4-13b-与-14b真实的架构差异与硬件门槛)的 1.3B 和 14B 算力手算、[第 9 节](/deep-learning/realtime-avatar-open-arch/#9-面向中小规模与单卡部署的选型)的选型细节（做部署决策时再读）；[快速视频扩散篇第 8 节](/deep-learning/fast-video-diffusion/#8-推理加速4-bit-量化cuda-graph-与融合-kernel)的量化（见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)）和 CUDA Graph（Step 8 会再遇到）。

### 怎么衔接下一步

到这里，你已经有一个**能实时续写、但还不认识你的目标说话人的**流式数字人。下一步解决的就是：怎样让声音精确驱动嘴，以及怎样让它像一个具体的人。

### 通关标准

- 能说清 DMD 的两个 score 网络各自的作用，以及学生为什么可能比教师还好；
- 能解释 exposure bias（见[快速视频扩散篇第 7.1 节](/deep-learning/fast-video-diffusion/#71-问题exposure-bias)），并说明 Self-Forcing 在训练流程上具体改了什么；
- 能画出滚动 KV Cache 的内存布局，指出哪些块被丢弃、哪些被保留，以及位置如何重映射；
- 在 `streaming-avatar-from-scratch` 里，能自己改动块大小，并预测首帧延迟与块大小的关系。

用时参考：第一层 2–3 天，第二层 2–4 天。

## 7. Step 6：声音驱动与特定说话人定制

### 为什么学

Step 5 的模型能动，但它不是**某个具体的人**。这一步的核心难题是：**静态像、动态不像**。一张参考图能给出长相，但给不出这个人说话时嘴怎么动、头怎么点、表情怎么变化，这些是动态身份。

### 学哪几篇

| 文章 | 读什么 | 为什么 |
|---|---|---|
| [音频驱动口型同步](/deep-learning/audio-driven-lipsync/) | [第 3 节](/deep-learning/audio-driven-lipsync/#3-连续语音编码器路线)连续语音编码器、[第 4 节](/deep-learning/audio-driven-lipsync/#4-离散语音-vq-token-路线)离散语音 token；[第 5 节](/deep-learning/audio-driven-lipsync/#5-时间轴对齐从波形到-latent-帧)时间轴对齐；[第 6 节](/deep-learning/audio-driven-lipsync/#6-注入-dit三种写法与多条件-cfg)注入 DiT 的三种写法；[第 7 节](/deep-learning/audio-driven-lipsync/#7-协同发音look-ahead-与延迟-口型权衡)协同发音与 look-ahead | 声音怎样变成与 latent 帧对齐的条件 |
| [个人说话人定制微调](/deep-learning/personal-avatar-finetuning/) | [第 3 节](/deep-learning/personal-avatar-finetuning/#3-为什么单图学不到动态身份)为什么单图学不到动态身份；[第 4 节](/deep-learning/personal-avatar-finetuning/#4-路线-a视频扩散底座--目标说话人视频微调)视频扩散微调；[第 7 节](/deep-learning/personal-avatar-finetuning/#7-三条路线选型对比)三条路线对比；[第 8 节](/deep-learning/personal-avatar-finetuning/#8-目标说话人视频的采集与清洗)采集与清洗 | 本步的主体 |
| [3D Gaussian Splatting](/deep-learning/3dgs/)（可选） | [第 9.5 节](/deep-learning/3dgs/#95-数字人高斯-avatar)数字人：高斯 avatar | 作为 3DGS 头部路线的对照 |

### 三条定制路线对比

[个人说话人定制篇第 7 节](/deep-learning/personal-avatar-finetuning/#7-三条路线选型对比)有完整对比，这里只给选型的直觉：

| 路线 | 做法 | 优势 | 短板 |
|---|---|---|---|
| **A. 视频扩散微调** | 用目标说话人的视频，微调视频扩散底座（常用 LoRA） | 画面自然，嘴形、纹理、头动可以一起学；与整套流式管线直接兼容 | 数据要有时长梯度和内容配比；蒸馏过的少步学生不能直接做普通微调 |
| **B. 3DGS 头部** | 从目标说话人视频重建 3D 高斯头部，再由表情参数驱动 | 天然贴近本人，几何一致，渲染极快 | 只覆盖头部，头发、牙齿、口腔内部、大幅度转头难；需要前置的三维视觉知识 |
| **C. 风格适配器** | 动作风格模型与通用渲染器解耦，只学说话人的动作风格 | 数据量小，可以复用渲染器 | 纹理上的个人特征要依赖渲染器本身；两部分的接口要设计 |

### 可先跳过

[口型同步篇第 8 节](/deep-learning/audio-driven-lipsync/#8-评测与常见失败模式)的评测指标细节（做评估时再读）；[个人定制篇第 10 节](/deep-learning/personal-avatar-finetuning/#10-cpu-玩具实验低秩说话人风格的拟合-泛化权衡)的 CPU 玩具实验（读懂结论即可）；3DGS 的完整推导（只想对照时，读它的第 1 节背景和第 9.5 节就够了；要真做 3DGS 头部，再回头学 [3D 基础](/deep-learning/3d-basics/)和 [3DGS](/deep-learning/3dgs/) 全篇）。

### 怎么衔接下一步

头像稳定、像本人，才有资格往半身扩展：手部和上半身会放大头像阶段还没解决的任何不稳定。

### 通关标准

- 能说清楚单张参考图为什么只给出静态身份，以及“一音多动”和回归均值的关系；
- 能解释普通 Flow Matching LoRA 为什么会破坏已经做过 DMD 蒸馏的学生，以及“教师微调后再蒸馏”和“学生上直接做蒸馏兼容微调”两种策略各适用什么条件；
- 知道采集目标说话人视频要控制哪几件事：时长梯度、拍摄规范、内容分布配比、清洗；
- 能说出三条路线各自的短板，并给自己的场景选一条。

用时参考：2–5 天（主要在读和规划数据，真正跑实验取决于算力）。

## 8. Step 7：从头像到半身与手部动作

### 为什么学

用户很快会问：“能不能带上手？”答案是**能，但难度是跃迁式的，不是线性增加**。这一步让你知道为什么、有哪两条路线，以及什么时候该做。

### 学哪一篇

[从头像到半身与手部动作](/deep-learning/upper-body-hand-avatar/)：[第 3 节](/deep-learning/upper-body-hand-avatar/#3-难度跃迁自由度遮挡与-8-压缩)难度跃迁；[第 4 节](/deep-learning/upper-body-hand-avatar/#4-一音多动为什么回归会得到平均手势)一音多动；[第 5 节](/deep-learning/upper-body-hand-avatar/#5-路线-1端到端音频驱动半身视频扩散)端到端路线；[第 6 节](/deep-learning/upper-body-hand-avatar/#6-路线-2两阶段解耦)两阶段路线；[第 7 节](/deep-learning/upper-body-hand-avatar/#7-两条路线的对比)对比；[第 9 节](/deep-learning/upper-body-hand-avatar/#9-特定说话人半身视频采集标注与微调)特定说话人半身视频。

前置按需回看：[3D 角色动画](/deep-learning/3d-animation/)里的骨骼与蒙皮（[第 3 节](/deep-learning/3d-animation/#3-骨骼与层级)、[第 4 节](/deep-learning/3d-animation/#4-线性混合蒙皮)），当你想理解“骨架引导”里的骨架和关节是什么时再读。

### 两条路线

| 路线 | 做法 | 适合 |
|---|---|---|
| **端到端** | 直接用音频驱动半身视频扩散，手势隐含在视频模型里 | 流程简单，手势和说话节奏自然耦合；代价是手部稳定性和个人习惯难以单独控制 |
| **两阶段骨架引导** | 第一阶段音频生成手势骨架，第二阶段由骨架条件的视频模型渲染 | 可以单独调手势、替换手势风格、单独评估；代价是两段延迟叠加，接口要对齐 |

### 何时上半身，为什么先稳住头像

三个理由，细节见[上半身篇第 3 节](/deep-learning/upper-body-hand-avatar/#3-难度跃迁自由度遮挡与-8-压缩)：

1. 手的自由度高，而且经常自遮挡；
2. 在 8× 的空间压缩下，一只手在 latent 里只占几个格子，细节在编码时就丢了；
3. “一音多动”：同一句话手势可以完全不同，直接回归会得到压扁的“平均手势”。

所以实际顺序应该是：**头像稳定（口型、身份、流式不崩）→ 头像上做个人定制 → 再扩到半身**。反过来先做半身，会把头像阶段的问题和手部的问题混在一起，无法定位。

### 可先跳过

如果你的产品只需要头像，**整个 Step 7 可以跳过**，直接去 Step 8（图中虚线）。读一遍[上半身篇第 1 节](/deep-learning/upper-body-hand-avatar/#1-背景)了解难度边界即可。

### 怎么衔接下一步

无论是头像还是半身，模型只是系统里的一个组件；下一步把它放进一个能对话的实时系统。

### 通关标准

- 能解释为什么 MSE 回归会得到平均手势，以及生成式模型怎么避免；
- 能比较两条路线在延迟、手部稳定性和个人手势习惯迁移上的差别；
- 能手算 8× 压缩下手指大致占几个 latent 格子；
- 知道个人半身数据为什么要“从头像平滑过渡到半身”地渐进微调。

用时参考：1–3 天。

## 9. Step 8：端到端实时交互系统与部署工程

### 为什么学

前七步产出的是“一个能说话的视频模型”。真正的产品还要回答三个问题：**说什么**（对话大脑）、**什么时候说、什么时候听**（状态与打断）、**怎么用最小延迟送到用户眼前**（传输与推理工程）。

### 学哪几篇

| 文章 | 读什么 | 为什么 |
|---|---|---|
| [实时数字人端到端系统](/deep-learning/realtime-avatar-system/) | [第 3 节](/deep-learning/realtime-avatar-system/#3-两条语音侧路线与整体管线)级联与端到端语音路线；[第 4 节](/deep-learning/realtime-avatar-system/#4-状态机待机倾听说话)待机、倾听、说话三态；[第 5 节](/deep-learning/realtime-avatar-system/#5-barge-in150250-ms-内停嘴并切回倾听)打断（barge-in）；[第 6 节](/deep-learning/realtime-avatar-system/#6-为什么必须是-webrtc) WebRTC；[第 7 节](/deep-learning/realtime-avatar-system/#7-部署拓扑与延迟账本地-16gb-消费级-gpu-vs-数据中心--4880gb-级服务器-gpu)部署拓扑与延迟账 | 本步的主体 |
| [大模型推理加速](/deep-learning/efficient-inference/) | [第 3 节](/deep-learning/efficient-inference/#3-kv-cache) KV Cache；[第 6 节](/deep-learning/efficient-inference/#6-量化)量化；[第 9 节](/deep-learning/efficient-inference/#9-对照扩散模型的推理加速)对照扩散模型的推理加速 | 量化、KV Cache 的通用知识 |
| [大规模训练](/deep-learning/large-scale-training/) | [第 3 节](/deep-learning/large-scale-training/#3-单卡先把一张卡用好)单卡：显存账本、混合精度、重计算；其余可选 | 单卡微调和训练的显存预算 |

### 这一步要抓住的三件事

1. **两条语音侧路线**：VAD / ASR / LLM / TTS 的级联流式（组件可替换、可调试），或端到端的语音大模型（延迟低、可控性差）；选型表在[系统篇第 3.3 节](/deep-learning/realtime-avatar-system/#33-对比与选型)。
2. **三态与打断**：视频流不能停，所以待机、倾听、说话三态之间切换时要靠静音条件保持 KV Cache 连续；打断要在 150–250 ms 内让嘴停下来，关键是 turn id、客户端先停、服务器回滚（[第 5.2 节](/deep-learning/realtime-avatar-system/#52-解法turn-id--客户端先停--服务器回滚)）。
3. **延迟是一笔逐项相加的账**：采集、编码、传输、推理、解码、渲染每一项都要估算（[第 7.2 节](/deep-learning/realtime-avatar-system/#72-远程推流额外增加了多少延迟逐项手算)），再决定哪里用量化、哪里用更小的块。单卡部署要先算显存账（[第 7.3 节](/deep-learning/realtime-avatar-system/#73-16gb-显存账16gb-消费级-gpu-怎样装下一个数字人)）。

### 可先跳过

[大规模训练](/deep-learning/large-scale-training/)中的张量并行、流水线并行和 3D 并行（只要做个人级单卡微调就用不上，除非要自己预训练底座）；[推理加速篇](/deep-learning/efficient-inference/)里偏 LLM 的批处理、PagedAttention、投机解码。

### 通关标准

- 能画出级联管线的组件和各自的流式延迟，估算首字到首帧的总延迟；
- 能描述三态切换时视频流和 KV Cache 怎样保持连续；
- 能解释打断为什么不能只靠服务器判断，以及两级打断为什么要区分“嗯”和真正的插话；
- 能算出目标显卡上的显存账（权重、KV Cache、VAE、编码器），判断是否需要量化。

用时参考：3–7 天，取决于你要做到原型还是上线。

## 10. 常见弯路与避坑清单

下面六个错误都有对应的原文章节，出现症状时直接回去看。

| 弯路 | 症状 | 为什么会错 | 回看 |
|---|---|---|---|
| **没搞清 3D 因果缓存就硬改开源推理代码** | 改了窗口或块大小后画面突然崩、闪烁或前后帧不连续 | 因果 3D VAE 的缓存、DiT 的 KV Cache 和 3D RoPE 的时间位置是互相咬合的三套状态，只改一处就对不上 | Step 4、[开源架构篇第 6 节](/deep-learning/realtime-avatar-open-arch/#6-滚动-kv-cache-与-rope-时间位置重映射)、[第 8.1 节](/deep-learning/realtime-avatar-open-arch/#81-时间-4-压缩与-14k-对齐) |
| **直接拿普通 LoRA 微调已蒸馏的 2–4 步学生** | 微调后画面变糊、动作变小，或者步数一多就崩 | 普通 Flow Matching 损失会把学生拉回“多步教师”的分布；少步学生的权重是 DMD 优化出来的，不兼容 | [个人定制篇第 4.2–4.5 节](/deep-learning/personal-avatar-finetuning/#42-为什么普通-flow-matching-lora-会破坏-dmd-学生) |
| **没做内容配比和静音配比就急着训个人视频** | 说话时嘴正常，但待机和倾听时嘴乱动，或者一直在“说话” | 训练数据里静音片段太少，模型没有学到“不说话时就该安静”；三态切换时会失控 | [个人定制篇第 8.3 节](/deep-learning/personal-avatar-finetuning/#83-内容分布配比)、[口型同步篇第 7.5 节](/deep-learning/audio-driven-lipsync/#75-静音与倾听状态)、[系统篇第 4.3 节](/deep-learning/realtime-avatar-system/#43-三态无缝切换静音条件下的-kv-cache-怎样保持连续) |
| **一开始就想同时做半身、全身和多路实时** | 每个问题都有一点，哪个都调不好，定位不了 | 难度是乘法叠加：手的稳定性、位置重映射、多路显存和延迟互相影响 | [上半身篇第 3 节](/deep-learning/upper-body-hand-avatar/#3-难度跃迁自由度遮挡与-8-压缩)、Step 7 |
| **只看口型指标，不看动态是否塌缩** | 同步分数很高，但嘴型和头动变得很小、很僵 | 少步蒸馏容易出现 Dynamic Collapse：模型倾向于收缩动作幅度 | [口型同步篇第 8.4 节](/deep-learning/audio-driven-lipsync/#84-dynamic-collapse为什么蒸馏后嘴型和动作变小) |
| **用级联延迟的单项数字估计整体体验** | 每一项都“够快”，合起来却卡 | 延迟是逐项相加，打断还要把几个队列同时清空；只测单项会漏掉排队 | [系统篇第 5.1 节](/deep-learning/realtime-avatar-system/#51-为什么难五个队列在不同机器上各自排着队)、[第 7.2 节](/deep-learning/realtime-avatar-system/#72-远程推流额外增加了多少延迟逐项手算) |

一个通用的原则：**每一步的通关标准没过，就不要进入下一步**。多数后期的“玄学问题”，追到最后是前面某一步的概念没有真正弄懂。

## 11. 通关总自检

下面的题横跨多个步骤，没有现成答案，需要把前面的知识连起来。

1. 为什么“VAE 压缩 + Flow Matching + DiT”这套组合，比像素空间的 DDPM + U-Net 更适合视频？请分别从算力、训练目标、条件注入三个方面回答。
2. 反向 KL 为什么让 DMD 的学生只抓住教师分布里的少数模式？这对数字人的动作多样性意味着什么？
3. 因果 3D VAE、块因果 DiT 和滚动 KV Cache 三者为什么都必须是“因果”的？只让其中一个因果会发生什么？
4. 滚动 KV Cache 窗口滚动之后，为什么旧的 3D RoPE 时间位置会出问题？有哪几种处理办法？
5. Self-Forcing 与教师强制（teacher forcing）在训练流程上的本质区别是什么？它如何缓解误差累积？
6. 为什么只用一张参考图，得到的数字人“静态像、动态不像”？请用“一音多动”和条件分布来解释。
7. 一个已经做过 DMD 蒸馏的 4 步学生，现在要加入一个特定说话人的风格。给出两种可行的做法，并说明各自的代价。
8. 半身加手部为什么比头像难得多？请至少从自由度、遮挡、压缩三个角度回答。
9. 从用户停止说话到数字人开始回答，延迟由哪几段组成？打断时为什么需要 turn id？
10. 如果你要在单张 16GB 显存的显卡上跑通整套推理，显存主要花在哪几块？可以从哪几个方向压缩？

<details markdown="1">
<summary>参考答案</summary>

1. **算力**：latent 把空间和时间都压缩了，token 数大幅下降，注意力的平方代价才可承受（[Latent 扩散篇第 3 节](/deep-learning/latent-diffusion/#3-为什么不在像素空间做)）。**训练目标**：Flow Matching 的直线路径目标就是速度 $$\epsilon - x_0$$，更简单，也更适合少步（[Flow Matching 篇第 6 节](/deep-learning/flow-matching/#6-和-ddpmddim-的关系)）。**条件注入**：DiT 的 adaLN-Zero 加交叉注意力能统一接入时间、文本、音频、参考图；U-Net 对序列形式的多路条件和长上下文不友好（[DiT 篇第 5 节](/deep-learning/dit/#5-条件注入)）。
2. 反向 KL（$$\mathrm{KL}(p_\theta \Vert p_{\text{data}})$$）在学生概率大而教师概率小的地方惩罚很重，所以学生倾向于只落在教师的某几个高密度模式里，宁可漏掉别的模式（[数学基础第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)、[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)）。对数字人来说，这和少步蒸馏后动作容易变小、变单一（Dynamic Collapse，见[口型同步篇第 8.4 节](/deep-learning/audio-driven-lipsync/#84-dynamic-collapse为什么蒸馏后嘴型和动作变小)）是相通的现象，需要在训练和评测里专门盯住。
3. 流式要求“已经输出的帧不再被后面的帧改变”：VAE 若不因果，解码后面的块会改前面的帧；DiT 若不因果，缓存的 K、V 在新块到来后就失效；缓存若不因果地滚动，位置编码就对不上。只让一个因果，其余两个的假设被破坏，表现为块间闪烁、画面漂移或者缓存必须每次重算（Step 4、Step 5）。
4. RoPE 的时间位置是绝对编号的旋转角度。窗口滚动时，旧块被丢掉，如果继续使用原来的编号，时间位置会不断增大并超出训练时见过的范围；所以要把保留下来的块重新映射到固定范围。开源系统里有三类方案：每生成一块就把锚点（sink）缓存的 K 按新位置重新旋转（Rolling RoPE）、周期性地重索引参考帧位置、直接把生成帧的位置截断在训练见过的范围内；对比见[开源架构篇第 6.3 节](/deep-learning/realtime-avatar-open-arch/#63-三种重映射方案)。
5. 教师强制训练时看到的历史是真实数据，推理时看到的是自己生成的，二者分布不同（exposure bias）。Self-Forcing 在训练时就让模型像推理那样自己展开生成历史，再对整段计算损失（常配合 DMD 的分布匹配），所以训练见到的就是推理时会出现的误差，学会纠正而不是放大它（[快速视频扩散篇第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)）。
6. 一张图只给出 $$p(x\mid s)$$，也就是“这个人长什么样”，但没有给出 $$p(m\mid a, d)$$，也就是“这个人在这段声音下怎么动”。同一段声音对应很多种合理动作，模型要么回归到均值（动作小而平），要么采样出“某个陌生人”的动作；个人间的差异是零样本的下限（[个人定制篇第 3 节](/deep-learning/personal-avatar-finetuning/#3-为什么单图学不到动态身份)）。
7. 做法一：先在多步教师上做 Flow Matching 微调，再做轻量蒸馏——质量稳，但要再蒸馏一次；做法二：直接在学生上做蒸馏兼容的微调——流程短，但配方更敏感，容易破坏少步性质。不能直接用普通 Flow Matching LoRA 去微调学生（[个人定制篇第 4 节](/deep-learning/personal-avatar-finetuning/#4-路线-a视频扩散底座--目标说话人视频微调)）。
8. **自由度**：手有大量关节，姿态空间远大于头部；**遮挡**：手经常自遮挡或被身体遮挡，监督信号不完整；**压缩**：8× 空间压缩下，手在 latent 里只占几个格子，细节在编码时就损失了；另外还有一音多动和训练数据里手部区域占比很小等问题（[上半身篇第 3 节](/deep-learning/upper-body-hand-avatar/#3-难度跃迁自由度遮挡与-8-压缩)）。
9. 大致是：VAD 判断停顿、ASR 终稿、LLM 首个 token、TTS 首包、语音到画面的生成、编码与传输、浏览器解码与渲染，逐项相加。打断时音频、文本、视频等多个队列分布在不同机器上各自排着队，turn id 标识“这是第几轮的数据”，让客户端立刻停止播放、服务器丢弃和回滚旧轮次的数据，防止旧数据混进新轮次（[系统篇第 5 节](/deep-learning/realtime-avatar-system/#5-barge-in150250-ms-内停嘴并切回倾听)）。
10. 主要是视频 DiT 权重、因果 3D VAE、语音编码器与 TTS / LLM（如果同机）、KV Cache 和激活。压缩方向：权重量化（4-bit / 8-bit）、减小块大小和 KV Cache 窗口、把 LLM 和 TTS 放到别的机器、VAE 与 DiT 异步流水线避免同时占用峰值（[系统篇第 7.3 节](/deep-learning/realtime-avatar-system/#73-16gb-显存账16gb-消费级-gpu-怎样装下一个数字人)、[效率推理篇第 6 节](/deep-learning/efficient-inference/#6-量化)）。

</details>

## 12. 总结与后续专题预告

整条路线可以压缩成三句话：

- **Step 1–3**：学会“在 latent 里用 Flow Matching 训练一个 DiT，并用低秩适配器和条件接口改造它”；
- **Step 4–6**：把它推广到视频，再变成实时流式，最后用目标说话人的数据定制成“这个人”；
- **Step 7–8**：按需扩到半身，并把模型放进能对话、能打断、延迟可控的系统里。

每一步的通关标准是进入下一步的门票。最短路径上的读者，先让一个**头像**在 Step 8 的系统里稳定跑起来，再回头补 Step 3 的细节和 Step 7，比一开始就追求完整更有效。

专题指南系列后续会有：

- **三维资产生成专题指南**：从三维几何基础、NeRF 和 3DGS，到多视角扩散（见[三维生成全景篇第 4 节](/deep-learning/3dgen-overview/#4-路线二多视角扩散)）和原生 3D latent（见[三维生成全景篇第 6.1 节](/deep-learning/3dgen-overview/#61-两阶段管线的天花板)）生成（对应站内的“三维视觉”和“三维生成”两个类别）；
- **现代 LLM 专题指南**：从 Transformer 到 GPT-2、Llama 的现代结构、后训练与推理模型、MoE（见[MoE 篇第 3 节](/deep-learning/moe/#3-moe-层)）与多模态（对应站内的“LLM”类别）。
