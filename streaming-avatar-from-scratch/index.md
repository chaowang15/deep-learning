---
date: 2026-12-02 17:20:00 -0800
tags: [Diffusion, DiT, KV Cache, Self-Forcing, Distillation, "Video & Avatar"]
keywords: >-
  streaming avatar from scratch, block-causal DiT, rolling KV cache, attention sink, reference anchor, Pre-RoPE cache, Post-RoPE cache, Rolling RoPE, 3D RoPE, RoPE remapping, temporal-local audio cross-attention, audio look-ahead, flow matching sampler, few-step sampling, History Corrupt, clean KV cache, Self-Forcing, DMD, fake score, real score, CFG, exit step, truncated backprop, PyTorch, CPU unit test, Wan2.1 1.3B, AURA, LiveTalk, LiveAvatar, CausVid, DMD2.
summary: >-
  把流式音频驱动数字人的核心机制压缩成一个约 310 行、CPU 一秒多跑完的 PyTorch 迷你系统，逐模块手写：滚动 KV Cache（参考锚点常驻 + 环形缓冲）、Pre-RoPE 缓存与窗口相对的时间坐标重映射、块因果掩码、时间局部音频交叉注意力、2–4 步 Flow Matching 流式采样（含 History Corrupt 开关）、Self-Forcing + DMD 的最小训练步。单测验证窗口未满时逐块流式前向与整段块因果前向在 1e-5 内一致、窗口满后上下文长度与缓存显存恒定、音频不串帧、两个训练 step 的 student 与 fake score 权重都正常更新。最后给出迷你版到 Wan 2.1、Self-Forcing、AURA、LiveTalk、LiveAvatar 开源代码的逐模块对照表。
layout: note
title: "从零实现流式音频驱动数字人：块因果 DiT、滚动 KV Cache 与 Self-Forcing"
description: "Build a streaming audio-driven avatar DiT from scratch in ~310 lines of PyTorch: block-causal attention, rolling KV cache with a reference sink, Pre-RoPE caching with window-relative time remapping, temporal-local audio cross-attention, few-step flow-matching streaming sampler with History Corrupt switch, and a minimal Self-Forcing + DMD training step, with CPU unit tests and a mapping to Wan 2.1 / AURA / LiveTalk / LiveAvatar code."
---

<style>
.sfs{margin:1.6em 0}
.sfs svg{width:100%;height:auto;display:block}
.sfs img{width:100%;height:auto;display:block}
.sfs figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.sfs svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124;font-size:12px}
.sfs svg .sm{font-size:11px;fill:#667085}
.sfs svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:10.5px;fill:#475467}
.sfs svg .lbl{font-size:13px;font-weight:600}
.sfs svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.sfs svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.sfs svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.sfs svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.sfs svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.sfs svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.sfs svg .red{fill:#f9e4e1;stroke:#b3402f;stroke-width:1.5}
.sfs svg .dash{stroke-dasharray:5 4}
.sfs svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.sfs svg .arr.a{stroke:#2f5d8a} .sfs svg .arr.w{stroke:#b5651d} .sfs svg .arr.g{stroke:#3f7a4f} .sfs svg .arr.v{stroke:#6a4c93} .sfs svg .arr.r{stroke:#b3402f}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="sh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="sh-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 从零实现流式音频驱动数字人：块因果 DiT、滚动 KV Cache 与 Self-Forcing

[开源实时数字人架构深挖](/deep-learning/realtime-avatar-open-arch/)把 AURA、LiveTalk、LiveAvatar 这些系统的共同骨架讲清楚了：块因果 DiT（见[DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)）、参考锚点常驻的滚动 KV Cache（见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)）、RoPE（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）时间位置重映射、History Corrupt、Self-Forcing（见[快速视频扩散篇第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)）蒸馏。[音频驱动口型篇](/deep-learning/audio-driven-lipsync/)讲了音频特征怎样对齐到 latent 帧。但那两篇停在概念和架构层：读完之后，如果打开 AURA 或 Self-Forcing 的仓库，仍然会被一连串具体问题挡住——缓存里存的 K 到底有没有转过 RoPE？窗口满了以后时间坐标怎么给？块因果掩码（见[LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)）在“带 cache 的流式前向”里长什么样？“干净历史”和“带噪历史”在代码上到底差几行？Self-Forcing 为什么不会显存爆炸？

本文用一个**完全自包含、约 310 行的 PyTorch 迷你系统**回答这些问题，思路和 [GPT-2 从零实现](/deep-learning/gpt2-from-scratch/)一样：每个模块给出公式、代码和 tensor shape，再用单测把“写对了”变成可检验的数字。整个系统在 CPU 上一秒多跑完，包括：

- 逐块流式前向与整段块因果前向的**逐元素等价检验**（`atol=1e-5`，实测约 4e-7）；
- 窗口满以后上下文长度与缓存显存**严格恒定**；
- 音频不串帧的检验；
- 2–4 步采样循环与 `history_corrupt` 开关；
- 两个真实的 Self-Forcing + DMD（见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)）训练 step。

最后给出一张迷你版到真实 1.3B 开源项目的逐模块对照表。代码在 [`code/avatar/mini_streaming_avatar.py`](https://github.com/chaowang15/deep-learning/blob/main/code/avatar/mini_streaming_avatar.py)。

## 参考资料

本文主要参考 Self-Forcing [[1]](#ref-1)、CausVid [[2]](#ref-2)、DMD2 [[3]](#ref-3) 三篇讲少步因果视频生成训练配方的论文，以及 AURA [[4]](#ref-4)、LiveTalk [[5]](#ref-5)、LiveAvatar [[6]](#ref-6) 三个音频驱动数字人开源项目，底座是 Wan [[7]](#ref-7)；正文中用 [n] 标注具体出处。关于开源代码的描述（缓存存什么、RoPE 在哪里施加）都是对照仓库源码核对过的；迷你版的数字（参数量、误差、前向次数）都是本文脚本的实测输出，不是任何论文的结果。

- <a id="ref-1"></a>**[1] Self-Forcing**：Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009)，[代码](https://github.com/guandeh17/Self-Forcing)。训练时按推理方式逐块自回归 rollout、随机选一个去噪步回传、KV Cache 用干净输出重算；本文第 8 节的训练步和它的 `SelfForcingTrainingPipeline`、`DMD` 对应。
- <a id="ref-2"></a>**[2] CausVid**：Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models*. CVPR 2025. [arXiv:2412.07772](https://arxiv.org/abs/2412.07772)。把双向教师蒸馏成块因果学生，学生用 KV Cache 逐块生成。
- <a id="ref-3"></a>**[3] DMD2**：Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman. *Improved Distribution Matching Distillation for Fast Image Synthesis*. NeurIPS 2024. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867)。真假两个 score 之差作为生成器梯度，fake score 在线更新；第 8 节的 `grad` 与归一化沿用它。
- <a id="ref-4"></a>**[4] AURA**：Nathaniel Cohen 等. *AURA: AUdio-dRiven streaming Avatar*. arXiv 2026. [arXiv:2611.26540](https://arxiv.org/abs/2611.26540)，[代码](https://github.com/kyutai-labs/aura)。`aura/kv_cache.py` 只有 81 行，缓存存 Pre-RoPE 的 K、RoPE 在使用时才施加，是本文第 4、5 节最直接的对照。
- <a id="ref-5"></a>**[5] LiveTalk**：Ethan Chern 等. *LiveTalk: Real-Time Multimodal Interactive Video Diffusion via Improved On-Policy Distillation*. 2025. [arXiv:2512.23576](https://arxiv.org/abs/2512.23576)，[代码](https://github.com/GAIR-NLP/LiveTalk)。`model/causal_wan_video_dit_omniavatar.py` 里有 `CausalSelfAttention`、`sink_size` 和 Self-Forcing 式训练。
- <a id="ref-6"></a>**[6] LiveAvatar**：Live Avatar 团队（Alibaba Quark）. *Live Avatar: Streaming Real-time Audio-Driven Avatar Generation with Infinite Length*. ECCV 2026. [arXiv:2512.04677](https://arxiv.org/abs/2512.04677)，[代码](https://github.com/Alibaba-Quark/LiveAvatar)。History Corrupt、Rolling RoPE、Adaptive Attention Sink；`liveavatar/models/wan/causal_model_s2v.py`。
- <a id="ref-7"></a>**[7] Wan**：Team Wan. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)，[代码](https://github.com/Wan-Video/Wan2.1)。1.3B 配置：`dim=1536, ffn_dim=8960, num_heads=12, num_layers=30`。
- <a id="ref-8"></a>**[8] RoPE**：Jianlin Su 等. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)。
- <a id="ref-9"></a>**[9] Attention Sink**：Guangxuan Xiao 等. *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 流式生成像“写一篇不能回头改的长文”；为什么每个模块都不能省 |
| 2 | 符号约定 | 公式符号、代码变量、shape 对照；迷你配置 |
| 3 | 张量契约 | 输入、输出、缓存各是什么 shape；端到端数据流图 |
| 4 | `RollingKVCache` | sink + 环形缓冲的精确数据结构；Pre-RoPE 还是 Post-RoPE |
| 5 | `RollingRoPE3D` 与块因果自注意力 | 掩码、3D RoPE、窗口相对的时间重映射；等价性与恒定显存单测 |
| 6 | 时间局部音频交叉注意力 | 50 Hz 特征切片、look-ahead、严格的局部掩码 |
| 7 | `MiniStreamingAvatarDiT` 与流式采样 | 拼装；2–4 步 Flow Matching；`history_corrupt` 开关 |
| 8 | Self-Forcing + DMD 训练步 | 逐块 rollout、随机退出步、DMD 代理梯度、fake score |
| 9 | 映射到真实项目 | 迷你版 ↔ Wan 2.1、Self-Forcing、AURA、LiveTalk、LiveAvatar |
| 10 | 运行结果与结构图 | 全部单测输出；掩码、时间坐标、环形槽位的热力图 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

- **多头注意力与 RoPE**：Q、K、V 投影、分头、缩放点积；旋转位置编码为什么只依赖相对位置。见 [Transformer 篇第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)、[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)。
- **KV Cache**：自回归生成时缓存已算过的 K、V。见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)。
- **Flow Matching 与 DiT**：$$x_t=(1-t)x_0+t\epsilon$$、速度场预测。见 [Flow Matching 篇](/deep-learning/flow-matching/)、[DiT 篇](/deep-learning/dit/)。
- **DMD、Self-Forcing 与因果视频扩散**：见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)、[第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)。
- **流式数字人的整体架构**：参考锚点、滚动 KV Cache、History Corrupt。见[开源实时数字人架构深挖](/deep-learning/realtime-avatar-open-arch/)第 5–7 节；音频特征的时间轴对齐见[音频驱动口型篇第 5 节](/deep-learning/audio-driven-lipsync/#5-时间轴对齐从波形到-latent-帧)。

## 1. 背景

### 1.1 流式生成像“一直写一篇不能回头改的长文”

想象让一个人一边听录音一边续写一篇没有终点的文章：每写完一段就交稿，不能回头改，下一段必须和前面的衔接。要做好这件事，他需要三样东西：

1. **一直看得见的“人设”**：文章主角长什么样，不能写着写着换了一个人。这对应数字人里的**参考图**（参考锚点）。它必须永远留在上下文里，不能因为“太老”被丢掉。
2. **只看最近的若干段**：把整篇文章每次都重读一遍，成本会无限增长。只读最近几段就够了。这对应**滚动窗口 KV Cache**。
3. **每段只对着当前这几句录音**：第 $$f$$ 帧的嘴型应该由第 $$f$$ 帧附近的音频决定，不能受很远处的音频干扰。这对应**时间局部的音频交叉注意力**（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）。

再加上两个“怎么训练、怎么存”的问题：训练时模型看到的历史必须像推理时那样是**自己生成**的（否则训练和推理分布不一致），以及历史是存干净的还是存带噪的（[开源架构篇第 7 节](/deep-learning/realtime-avatar-open-arch/#7-干净-kv-cache-与-history-corrupt)讲了为什么）。

### 1.2 为什么要手写一遍

这些机制每一个单独看都不难，但组合起来有几处**只有写出来才会遇到的坑**，而且错了不会报错，只会在几分钟之后让画面慢慢崩掉：

| 坑 | 不对会怎样 | 本文在哪一节解决 |
|---|---|---|
| 缓存的 K 已经转过 RoPE（Post-RoPE） | 窗口一滑，sink 与当前块的相对位置不断变大，进入训练没见过的区间 | 第 4.3、5.3 节 |
| 窗口满后时间坐标继续增长 | 同上；位置越界后注意力分布整体偏移 | 第 5.3 节 |
| 缓存 append 的实现用 `torch.cat` 不断增长 | 显存随时间线性增长，“无限流式”名存实亡 | 第 4.2 节 |
| 音频窗口切片偏一帧 | 嘴型整体早或晚几十毫秒，肉眼可见 | 第 6 节 |
| “干净历史”忘了额外前向一次 | 缓存里存的是带噪 K/V，却按干净历史训练，分布错位 | 第 7.3 节 |
| 训练 rollout 整段反传 | 显存与块数、步数的乘积成正比，立刻爆炸 | 第 8 节 |

所以我们不满足于“读懂”，而是用同一份代码把它们逐一写对，并用单测验证。

### 1.3 大致的 pipeline

整个系统可以用一句话概括：**一个会话开始时，把参考图过一遍网络，把每层的 K、V 存进永不驱逐的 sink；之后每来一块音频，就从纯噪声出发，用 2–4 步 Flow Matching 去噪出一块干净的 latent，同时把这一块的 K、V 写进滚动缓存，供下一块使用。** 训练时，学生按完全相同的流程逐块 rollout，再用 DMD 的真假 score 之差作为梯度。

### 1.4 读完应该知道什么

读完本文，应该能：写出带参考锚点的滚动 KV Cache 并说清楚每个张量的 shape；解释 Pre-RoPE 缓存与窗口相对时间坐标为什么是长时稳定的前提；写出严格时间局部的音频交叉注意力；写出 2–4 步流式采样循环，并指出 `history_corrupt` 开关改的是哪两行；写出 Self-Forcing + DMD 的最小训练步；并能拿着第 9 节的对照表去读 AURA、Self-Forcing 的仓库。

## 2. 符号约定

| 符号 | 含义 | 代码变量 | shape / 取值 |
|---|---|---|---|
| $$B_t$$ | batch 大小 | `Bt` | 测试里 1 或 2 |
| $$C,h,w$$ | latent 通道数、空间 token 网格 | `c.C, c.h, c.w` | 4, 2, 2 |
| $$S=hw$$ | 每个 latent 帧的 token 数 | `c.S` | 4 |
| $$B$$ | 每块的 latent 帧数 | `c.B` | 2 |
| $$T=BS$$ | 每块的 token 数 | `c.T` | 8 |
| $$W$$ | 滚动窗口，以块计 | `c.W` | 3 |
| $$d,H,d_h$$ | 模型宽度、头数、头维度 | `c.d, c.H, c.hd` | 64, 4, 16 |
| $$L$$ | 层数 | `c.L` | 2 |
| $$D_a$$ | 音频特征维度 | `c.Da` | 32 |
| $$r_a$$ | 每个 latent 帧对应的 50 Hz 音频特征数 | `c.AF` | 8 |
| $$\ell_b,\ell_a$$ | 音频向前、向后看多少个 latent 帧 | `c.lb, c.la` | 1, 1 |
| $$x_t$$ | 加噪到时间 $$t$$ 的一块 latent | `x` | `[Bt,B,h,w,C]` |
| $$v_\theta$$ | 速度预测 | `v` | `[Bt,B,h,w,C]` |
| $$\hat x_0$$ | 预测的干净 latent | `x0` | `[Bt,B,h,w,C]` |
| $$K,V$$ | 某层的缓存键值（**Pre-RoPE**） | `k, v` | `[Bt,H,N,d_h]` |
| $$p=(p_t,p_h,p_w)$$ | token 的 3D 位置坐标 | `pos` | `[N,3]`，long |
| $$N_c$$ | 上下文 token 数 $$=S+\min(n,W)\,T$$ | `cache.length()` | 4 到 28 |

时间 $$t\in[0,1]$$，$$t=1$$ 是纯噪声，$$t=0$$ 是干净数据，和 [Flow Matching 篇](/deep-learning/flow-matching/)一致。

选这组小配置是为了让每个 shape 都能在脑子里数出来：一个 latent 帧只有 $$2\times2=4$$ 个 token，一块 2 帧共 8 个 token，窗口 3 块，所以满窗口时上下文是 $$S+WT=4+24=28$$ 个 token。真实系统（如 Wan 2.1 1.3B 上的数字人）只是把这些数字放大，结构不变，见第 9 节。

## 3. 整套系统的张量契约

先把“进什么、出什么、缓存是什么”一次说清楚，后面每个模块只是在填这张表里的一格。

<figure class="sfs">
<svg viewBox="0 0 960 470" role="img" aria-label="端到端数据流">
 <!-- inputs -->
 <rect class="io" x="20" y="20" width="190" height="52" rx="6"/><text class="lbl" x="115" y="42" text-anchor="middle">参考图 latent</text><text class="mono" x="115" y="60" text-anchor="middle">ref [Bt,1,h,w,C]</text>
 <rect class="io" x="20" y="120" width="190" height="52" rx="6"/><text class="lbl" x="115" y="142" text-anchor="middle">流式音频特征 50 Hz</text><text class="mono" x="115" y="160" text-anchor="middle">audio [Bt,Ta,Da]</text>
 <rect class="io" x="20" y="228" width="190" height="52" rx="6"/><text class="lbl" x="115" y="250" text-anchor="middle">噪声块 latent</text><text class="mono" x="115" y="268" text-anchor="middle">x_t [Bt,B,h,w,C]</text>
 <!-- middle col -->
 <rect class="green" x="250" y="20" width="190" height="52" rx="6"/><text class="lbl" x="345" y="42" text-anchor="middle">prefill_sink（t=0，一次）</text><text class="mono" x="345" y="60" text-anchor="middle">k,v [L][Bt,H,S,d_h]</text>
 <rect class="green" x="250" y="120" width="190" height="52" rx="6"/><text class="lbl" x="345" y="142" text-anchor="middle">audio_slice(f0, B)</text><text class="mono" x="345" y="160" text-anchor="middle">feat [Bt,Nk,Da] mask [T,Nk]</text>
 <rect class="io" x="250" y="300" width="190" height="44" rx="6"/><text class="lbl" x="345" y="320" text-anchor="middle">时间步 t ∈ {1, .75, .5, .25}</text><text class="mono" x="345" y="336" text-anchor="middle">t [Bt]</text>
 <!-- cache -->
 <rect class="warm" x="500" y="14" width="270" height="68" rx="6"/><text class="lbl" x="635" y="34" text-anchor="middle">RollingKVCache（Pre-RoPE）</text>
 <text class="mono" x="635" y="52" text-anchor="middle">sink [L,Bt,H,S,d_h]  永不驱逐</text><text class="mono" x="635" y="68" text-anchor="middle">ring [L,Bt,H,W,T,d_h]  slot=块号%W</text>
 <!-- DiT -->
 <rect class="blue" x="500" y="120" width="270" height="226" rx="8"/>
 <text class="lbl" x="635" y="142" text-anchor="middle">MiniStreamingAvatarDiT.step_block</text>
 <rect class="box" x="520" y="154" width="230" height="44" rx="5"/><text class="sm" x="635" y="172" text-anchor="middle">块因果自注意力（上下文 = sink + 窗口）</text><text class="mono" x="635" y="188" text-anchor="middle">Q [Bt,H,T,d_h]  K [Bt,H,Nc+T,d_h]</text>
 <rect class="box" x="520" y="206" width="230" height="44" rx="5"/><text class="sm" x="635" y="224" text-anchor="middle">时间局部音频交叉注意力</text><text class="mono" x="635" y="240" text-anchor="middle">mask [T,Nk]  每帧只看自己的窗口</text>
 <rect class="box" x="520" y="258" width="230" height="30" rx="5"/><text class="sm" x="635" y="277" text-anchor="middle">MLP（adaLN 由 t 调制）  × L 层</text>
 <text class="mono" x="635" y="312" text-anchor="middle">位置：sink=0，当前块首帧=min(n,W)·B+1</text>
 <text class="mono" x="635" y="330" text-anchor="middle">RoPE 在使用时施加（Q 与 K 的当前坐标）</text>
 <!-- outputs -->
 <rect class="io" x="810" y="150" width="140" height="44" rx="6"/><text class="lbl" x="880" y="170" text-anchor="middle">速度 v</text><text class="mono" x="880" y="186" text-anchor="middle">[Bt,B,h,w,C]</text>
 <rect class="violet" x="810" y="236" width="140" height="58" rx="6"/><text class="lbl" x="880" y="256" text-anchor="middle">x̂0 = x_t − t·v</text><text class="mono" x="880" y="272" text-anchor="middle">末步 → 干净块</text><text class="mono" x="880" y="286" text-anchor="middle">[Bt,B,h,w,C]</text>
 <!-- arrows -->
 <path class="arr" marker-end="url(#sh)" d="M210,46 H250"/>
 <path class="arr g" marker-end="url(#sh-g)" d="M440,46 H500"/>
 <path class="arr" marker-end="url(#sh)" d="M210,146 H250"/>
 <path class="arr g" marker-end="url(#sh-g)" d="M440,146 L520,226"/>
 <path class="arr a" marker-end="url(#sh-a)" d="M210,254 H520"/>
 <path class="arr" marker-end="url(#sh)" d="M440,322 L520,300"/>
 <path class="arr w" marker-end="url(#sh-w)" d="M580,82 V154"/><text class="sm" x="520" y="106" text-anchor="end">读 get_kv</text>
 <path class="arr w" marker-end="url(#sh-w)" d="M690,154 V82"/><text class="sm" x="700" y="106">写 append_block</text>
 <path class="arr" marker-end="url(#sh)" d="M770,172 H810"/>
 <path class="arr" marker-end="url(#sh)" d="M880,194 V236"/>
 <path class="arr v dash" marker-end="url(#sh-v)" d="M880,294 V430 H115 V282"/>
 <text class="sm" x="500" y="424" text-anchor="middle">非末步：x_t ← (1−t′)·x̂0 + t′·新噪声，回到 DiT（共 2–4 步）</text>
 <text class="sm" x="500" y="450" text-anchor="middle">history_corrupt=False 时：末步之后把 x̂0 用 t=0 再前向一次并写缓存；True 时：末步这次前向就写缓存</text>
</svg>
<figcaption>图 1　端到端数据流。绿色是“每个会话/每块只做一次”的预处理；橙色是缓存的读写；紫色虚线是 2–4 步采样循环。所有 shape 都与第 2 节的符号一致。</figcaption>
</figure>

整理成表：

| 阶段 | 输入 | 输出 | 函数 |
|---|---|---|---|
| 会话开始 | `ref [Bt,1,h,w,C]` | 每层 sink：`k_sink, v_sink [L,Bt,H,S,d_h]` | `model.prefill_sink` |
| 每块准备 | `audio [Bt,Ta,Da]`，块首帧号 `f0=n·B` | `feat [Bt,Nk,Da]`，`mask [T,Nk]`，其中 $$N_k=(B+\ell_a+\ell_b)\,r_a$$ | `audio_slice` |
| 每个去噪步 | `x [Bt,B,h,w,C]`，`t [Bt]`，音频，缓存 | 速度 `v [Bt,B,h,w,C]`；（可选）写入新 K/V `[Bt,H,T,d_h]` | `model.step_block` |
| 每块结束 | 末步 $$\hat x_0$$ | 干净块 latent；缓存推进一格 | `generate_stream` |
| 输出 | | `[Bt,n_blocks·B,h,w,C]`，以及更新后的 `RollingKVCache` | |

两个要点先记住：

1. **缓存里存的是 Pre-RoPE 的 K 和 V**，形状是 `[Bt,H,N,d_h]`，没有任何位置信息；位置只在“使用时”由 `pos` 决定。
2. **缓存的容量是固定的**：sink 占 $$S$$ 个 token，环形缓冲占 $$WT$$ 个 token，无论生成多久都不变。

## 4. 模块 1：`RollingKVCache`

### 4.1 要解决什么问题

流式生成时，当前块要对“之前的内容”做注意力。把所有历史都留着，显存随时间线性增长，最终放不下；只留最近 $$W$$ 块，又会丢掉“这个人长什么样”。解法是把缓存分成两部分：

- **sink（参考锚点）**：会话开始时把参考图 latent 过一遍网络，把每层的 K、V 存下来，**此后永不驱逐**。这与 [Attention Sink](https://arxiv.org/abs/2309.17453) [[9]](#ref-9) 在 LLM 里“保留开头几个 token 就能稳住无限长生成”是同一个想法，只是这里的“开头”是人为放进去的参考图。
- **环形历史缓冲**：最多保留最近 $$W$$ 个块；第 $$n$$ 块写进槽位 $$n\bmod W$$，写满后自然覆盖最旧的块。

<figure class="sfs">
<svg viewBox="0 0 960 330" role="img" aria-label="环形缓冲与时间坐标重映射">
 <text class="lbl" x="20" y="24">物理存储（固定大小）：处理第 5 块之前，W=3</text>
 <rect class="warm" x="20" y="40" width="150" height="56" rx="5"/><text class="lbl" x="95" y="62" text-anchor="middle">sink</text><text class="mono" x="95" y="80" text-anchor="middle">[L,Bt,H,S,d_h]</text>
 <rect class="blue" x="200" y="40" width="130" height="56" rx="5"/><text class="lbl" x="265" y="62" text-anchor="middle">slot 0</text><text class="mono" x="265" y="80" text-anchor="middle">块 3</text>
 <rect class="blue" x="340" y="40" width="130" height="56" rx="5"/><text class="lbl" x="405" y="62" text-anchor="middle">slot 1</text><text class="mono" x="405" y="80" text-anchor="middle">块 4</text>
 <rect class="blue" x="480" y="40" width="130" height="56" rx="5"/><text class="lbl" x="545" y="62" text-anchor="middle">slot 2</text><text class="mono" x="545" y="80" text-anchor="middle">块 2（最旧，将被块 5 覆盖）</text>
 <text class="sm" x="640" y="62">ring [L,Bt,H,W,T,d_h]：预先分配，</text><text class="sm" x="640" y="80">slot = 块号 % W，不再 cat、不再增长</text>
 <text class="lbl" x="20" y="140">逻辑顺序（get_kv 的输出：Pre-RoPE K/V + 重映射后的时间坐标）</text>
 <rect class="warm" x="20" y="156" width="150" height="56" rx="5"/><text class="lbl" x="95" y="178" text-anchor="middle">sink</text><text class="mono" x="95" y="196" text-anchor="middle">t = 0</text>
 <rect class="blue" x="200" y="156" width="130" height="56" rx="5"/><text class="lbl" x="265" y="178" text-anchor="middle">块 2（slot 2）</text><text class="mono" x="265" y="196" text-anchor="middle">t = 1, 2</text>
 <rect class="blue" x="340" y="156" width="130" height="56" rx="5"/><text class="lbl" x="405" y="178" text-anchor="middle">块 3（slot 0）</text><text class="mono" x="405" y="196" text-anchor="middle">t = 3, 4</text>
 <rect class="blue" x="480" y="156" width="130" height="56" rx="5"/><text class="lbl" x="545" y="178" text-anchor="middle">块 4（slot 1）</text><text class="mono" x="545" y="196" text-anchor="middle">t = 5, 6</text>
 <rect class="green" x="640" y="156" width="150" height="56" rx="5"/><text class="lbl" x="715" y="178" text-anchor="middle">当前块 5（query）</text><text class="mono" x="715" y="196" text-anchor="middle">t = 7, 8</text>
 <path class="arr w" marker-end="url(#sh-w)" d="M265,96 V156"/><path class="arr w" marker-end="url(#sh-w)" d="M405,96 L405,156"/><path class="arr w" marker-end="url(#sh-w)" d="M545,96 L545,156"/>
 <path class="arr w" marker-end="url(#sh-w)" d="M95,96 V156"/>
 <text class="lbl" x="20" y="262">时间坐标规则（块数 n 为已完成块数）</text>
 <text class="mono" x="20" y="284">cur_t0 = 1 + min(n, W)·B        当前块首帧；sink 固定在 0</text>
 <text class="mono" x="20" y="302">第 a 新的历史块首帧 = cur_t0 − a·B   →   第 500 块与第 5000 块送入注意力的坐标完全相同，最大值 (W+1)·B = 8</text>
</svg>
<figcaption>图 2　环形缓冲的物理布局（上）与送进注意力的逻辑顺序和时间坐标（下）。物理槽位 0、1、2 里放着块 3、4、2，按块号排序后得到“块 2 → 3 → 4”，时间坐标依次是 1、3、5，当前块是 7。右下的热力图（第 10 节）画的是同一个量。</figcaption>
</figure>

### 4.2 数据结构与代码

`RollingKVCache` 只有两个张量族。**关键设计是预分配**：`k_hist` 和 `v_hist` 在构造时就开到最大尺寸 `[L,Bt,H,W,T,d_h]`，之后只做原地写入；这样“显存恒定”不是一句口号，而是可以用 `data_ptr` 和 `numel` 断言的事实（第 5.5 节）。

```python
class RollingKVCache:
    """sink: [L,Bt,H,S,hd] filled once. ring: [L,Bt,H,W,T,hd] preallocated, slot = block_id % W. Stores PRE-RoPE K."""
    def __init__(self, c, Bt):
        self.c, self.n, self.slot_block = c, 0, [-1] * c.W          # n = blocks completed
        self.k_sink = torch.zeros(c.L, Bt, c.H, c.S, c.hd); self.v_sink = torch.zeros_like(self.k_sink)
        self.k_hist = torch.zeros(c.L, Bt, c.H, c.W, c.T, c.hd);    self.v_hist = torch.zeros_like(self.k_hist)

    def prefill_sink(self, l, k, v):                                 # k,v [Bt,H,S,hd], once per session
        self.k_sink[l], self.v_sink[l] = k.detach(), v.detach()

    def slots(self):                                                 # physical slots, oldest -> newest
        m = min(self.n, self.c.W)
        return torch.tensor([(self.n - m + i) % self.c.W for i in range(m)], dtype=torch.long)

    def get_kv(self, l):                                             # -> k,v [Bt,H,S+m*T,hd], pos [S+m*T,3]
        Bt, H, hd, T = self.k_sink.shape[1], self.c.H, self.c.hd, self.c.T
        idx = self.slots()                                           # [m]
        kh = self.k_hist[l][:, :, idx].reshape(Bt, H, -1, hd)        # [Bt,H,m*T,hd] copy, oldest first
        vh = self.v_hist[l][:, :, idx].reshape(Bt, H, -1, hd)
        return torch.cat([self.k_sink[l], kh], 2), torch.cat([self.v_sink[l], vh], 2), self.ctx_pos()

    def append_block(self, l, k, v):                                 # k,v [Bt,H,T,hd]; slot is overwritten after it was read
        s = self.n % self.c.W
        self.k_hist[l][:, :, s], self.v_hist[l][:, :, s] = k.detach(), v.detach()

    def advance(self):                                               # call once per block, after all layers wrote
        self.slot_block[self.n % self.c.W] = self.n
        self.n += 1

    # ---- window-relative time remap: sink = 0, history blocks right behind the current one, current ends at W*B+B
    def cur_t0(self): return 1 + min(self.n, self.c.W) * self.c.B    # first frame of the current block; capped at W*B+1
    def block_times(self): m = min(self.n, self.c.W); return [self.cur_t0() - (m - i) * self.c.B for i in range(m)]
    def cur_pos(self): return grid_pos(self.cur_t0(), self.c.B, self.c.h, self.c.w)          # [T,3]
    def ctx_pos(self):                                                                       # [S+m*T,3]
        c = self.c
        return torch.cat([grid_pos(0, 1, c.h, c.w)] + [grid_pos(t, c.B, c.h, c.w) for t in self.block_times()])
    def length(self): return self.c.S + min(self.n, self.c.W) * self.c.T
```

逐个方法看：

- **`prefill_sink(l, k, v)`**：第 `l` 层 sink 的 K、V，会话开始时由 `model.prefill_sink` 在 $$t=0$$ 下对参考图前向一次得到，写入 `k_sink[l]`。此后没有任何代码会再写它。
- **`slots()`**：已完成 $$n$$ 块时，有效的历史块是 $$\max(0,n-W)\ldots n-1$$，它们的物理槽位是 `块号 % W`。返回按“从旧到新”排好的槽位列表，长度 $$m=\min(n,W)$$。这一步把“环形”还原成“按时间排序”，是注意力需要的顺序（块间因果）。
- **`get_kv(l)`**：用 `slots()` 做高级索引取出 `[Bt,H,m,T,d_h]`，reshape 成 `[Bt,H,mT,d_h]`，前面拼上 sink，得到 `[Bt,H,S+mT,d_h]`；同时返回对应的位置坐标 `ctx_pos()`。高级索引返回的是**拷贝**，所以后续对环形缓冲的原地写入不会改变已经取出的张量。
- **`append_block(l, k, v)`**：把当前块第 `l` 层的 K、V 写进槽位 `n % W`。写满后这个槽位正是最旧的块，被原地覆盖。注意写入发生在**该层读取之后**（第 7 节里 `step_block` 先算完所有层再统一写），所以当前块在读缓存时看到的仍是“包括最旧块”的完整窗口。
- **`advance()`**：一块的所有层都写完以后调用一次，把块计数加一并记录槽位里是哪一块（`slot_block`，只用于画图）。

时间坐标的三个函数 `cur_t0`、`block_times`、`ctx_pos` 就是“窗口相对位置重映射”，第 5.3 节专门讲。

### 4.3 为什么缓存 Pre-RoPE 的 K：最容易写错的地方

RoPE 把位置 $$p$$ 的向量 $$x$$ 旋转 $$R_p x$$，注意力 logit 为

$$
\langle R_{p}q,\ R_{p'}k\rangle=\langle q,\ R_{p'-p}k\rangle ,
$$

只依赖相对位置 $$p'-p$$ [[8]](#ref-8)。于是有两种缓存方式：

- **Post-RoPE 缓存**：写入缓存时 K 已经旋转到它**当时的绝对位置**。读取时不用再旋转，快；Self-Forcing 官方代码就是这么做的（`CausalWanSelfAttention` 里把 `roped_key` 写进 `kv_cache["k"]`）。
- **Pre-RoPE 缓存**：缓存里存没旋转的 K，读出来后按**当前想要的坐标**再旋转。AURA 是这么做的（`aura/model.py` 的 `Block.forward` 先 `k_cache[:, start:end] = k` 再 `rope_apply(k, freqs_k)`）。

两者在“只有滑动窗口、没有 sink”时等价：窗口里的块两两之间的相对距离永远不变，已经旋转好的 K 即使窗口滑动也不需要改。**一旦有了永不驱逐的 sink，两者就分道扬镳**：

- sink 的绝对位置固定为 0，而当前块的绝对位置随时间一路增长。Post-RoPE 缓存里，sink 的 K 永远按位置 0 旋转，查询按绝对位置 $$p_{\text{cur}}$$ 旋转，logit 依赖 $$p_{\text{cur}}-0$$，**这个相对距离随生成长度无限增大**，很快超出训练时见过的范围（[开源架构篇第 6.2 节](/deep-learning/realtime-avatar-open-arch/#62-为什么不重映射就会崩手算-rope)手算过）。
- 想挽救 Post-RoPE，就得每滑一次窗口把整个缓存里的 K 反向旋转一遍（把位置减去 $$B$$）。这既要对缓存做一次读改写，又是**累积的数值操作**。
- Pre-RoPE 缓存则几乎免费：每个去噪步读缓存时，对 $$S+WT$$ 个 K 按**重映射后的坐标**旋转一次，成本是 $$O(N_c d_h)$$，远小于 $$QK^\top$$ 的 $$O(T N_c d_h)$$；并且位置可以任意规定，Rolling RoPE 的“重映射”就只是换一组 `pos`。

迷你版里用一个单测直接把这件事量出来（`test_rope_pre_vs_post`）：固定一个 $$q,k$$，训练时 sink 在 0、当前块首帧在 $$WB+1=7$$，logit 为 $$-0.3720$$；推理到第 500 块，Pre-RoPE + 重映射得到的 logit 依然是 $$-0.3720$$（完全相同），而 Post-RoPE 缓存下查询在绝对坐标 $$1+500B=1001$$ 处，logit 变成 $$+1.3251$$。RoPE 的相对性本身也被一并检验（把两个位置同时平移 100，logit 不变）：

```python
def test_rope_pre_vs_post(c):
    rope = RollingRoPE3D(c.hd)
    q, k = torch.randn(1, 1, 1, c.hd), torch.randn(1, 1, 1, c.hd)
    P = lambda t: torch.tensor([[t, 0, 0]])
    sc = lambda tq, tk: (rope(q, P(tq)) * rope(k, P(tk))).sum().item()
    assert abs(sc(7, 3) - sc(107, 103)) < 1e-4                          # RoPE logits only see the relative distance
    cache = RollingKVCache(c, 1)
    train = sc(c.W * c.B + 1, 0)                                        # training: sink 0, current block at W*B+1
    cache.n = 500
    assert cache.cur_t0() == c.W * c.B + 1 and abs(sc(cache.cur_t0(), 0) - train) < 1e-6   # Pre-RoPE + remap: identical at block 500
    post = sc(1 + 500 * c.B, 0)                                         # sink K rotated at 0, query at absolute coordinate
    assert abs(post - train) > 1e-2
    print(f"[ok] pre/post-RoPE: sink logit @ block 500 remapped={sc(cache.cur_t0(), 0):+.4f} == train {train:+.4f}; absolute={post:+.4f}")
```

## 5. 模块 2：`RollingRoPE3D` 与块因果自注意力

### 5.1 块因果掩码

一个块里的 $$B$$ 个 latent 帧要**一起**去噪（块内双向），后面的块依赖前面的块（块间因果），而参考 sink 要被所有块看到。把“块号”$$g$$ 赋给每个 token：sink 为 $$-1$$，第 $$f$$ 个 latent 帧为 $$\lfloor f/B\rfloor$$，则掩码为

$$
M_{ij}=\mathbb 1[g_j\le g_i],
$$

一行代码就把三件事同时表达了：同一块内 $$g_j=g_i$$ 互相可见（双向）；早的块对晚的块可见（因果）；$$g=-1$$ 的 sink 对所有 $$g_i\ge-1$$ 可见，而 sink 自己只能看到自己（它在会话开始时只前向一次，不应该受后面内容影响）。如果还要限制窗口（只看最近 $$W$$ 块），再加 $$g_i-g_j\le W$$，sink 豁免。

```python
def block_causal_mask(n_frames, B, S, window=None):
    """Tokens = 1 sink frame + n_frames frames. True = may attend. -> [N,N], N=(1+n_frames)*S"""
    g = torch.cat([torch.full((S,), -1), (torch.arange(n_frames) // B).repeat_interleave(S)])  # block id; sink = -1
    m = g[None, :] <= g[:, None]                       # same block bidirectional, earlier blocks, sink (g=-1) visible to all
    if window is not None:                             # only the last `window` blocks (+ own block, + sink)
        m &= (g[:, None] - g[None, :] <= window) | (g[None, :] == -1)
    return m
```

注意这个掩码**只在“整段前向”时需要**。流式前向时，当前块对缓存里的所有 token 都可见（缓存里只有 sink 和过去的块），块内双向，所以 `step_block` 里传的就是 `mask=None`。“块因果”在流式场景里是由**缓存里只放过去**这个事实自动保证的，不需要掩码。整段前向的掩码只用于训练（教师双向、或者 teacher forcing 式训练）和本文的等价性单测。

教师模型是“一个大块”：`block_causal_mask(F, F, S)` 里所有帧都在同一块，于是帧间完全双向，仅 sink 保持只看自己。这就是第 8 节 `causal=False` 的实现，不需要另写一份注意力。

### 5.2 三维 RoPE

视频 token 有三个坐标 $$(p_t,p_h,p_w)$$。和 Wan 一样，把每个头的 $$d_h$$ 维按坐标轴切成三段分别旋转（迷你版取 $$d_h/2$$ 给时间、$$d_h/4$$ 给高、$$d_h/4$$ 给宽；Wan 对 $$d_h=128$$ 的切法是 $$44/42/42$$，思路相同）。每一段内部是标准的 RoPE：把相邻两维（这里取前一半和后一半配对）当成复数旋转 $$\theta_i p$$，$$\theta_i=10000^{-2i/d}$$。

`RollingRoPE3D` 本身**不知道**窗口、缓存或重映射：它只接收一组 `pos [N,3]`，对 `[B,H,N,d_h]` 的 Q 或 K 做旋转。“Rolling”体现在**喂给它的 `pos`**（第 5.3 节）。

```python
class RollingRoPE3D:
    """Rotate head_dim split as (time, height, width) = (hd/2, hd/4, hd/4). Applied at USE time, to Pre-RoPE q/k."""
    def __init__(self, hd, base=10000.0):
        self.dims = (hd // 2, hd // 4, hd // 4)                                   # (8, 4, 4) for hd=16
        self.inv = [1.0 / base ** (torch.arange(0, dm, 2).float() / dm) for dm in self.dims]

    def __call__(self, x, pos):                                                   # x [B,H,N,hd], pos [N,3] long
        out = []
        for ax, (xs, inv) in enumerate(zip(x.split(self.dims, -1), self.inv)):
            ang = pos[:, ax, None].float() * inv                                  # [N, dm/2]
            cos, sin = ang.cos(), ang.sin()
            x1, x2 = xs.chunk(2, -1)                                              # [B,H,N,dm/2] each
            out.append(torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)) # [B,H,N,dm]
        return torch.cat(out, -1)                                                 # [B,H,N,hd]
```

### 5.3 块因果自注意力：Pre-RoPE 缓存 + 窗口相对位置重映射

自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）模块要做的事：

1. 一个线性层同时算出 Q、K、V；
2. 把缓存里的 Pre-RoPE K/V 拼在当前块的 K/V **前面**；
3. 对 Q 用当前块的位置旋转，对**拼接后的 K** 用“上下文位置 + 当前块位置”旋转；
4. 返回输出，以及**还没旋转**的新 K/V，供 `append_block` 写进缓存。

```python
class BlockCausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.qkv, self.o, self.rope = c, nn.Linear(c.d, 3 * c.d), nn.Linear(c.d, c.d), RollingRoPE3D(c.hd)

    def forward(self, x, pos, ctx=None, mask=None):
        # x [Bt,N,d]; pos [N,3] (remapped time coords of the queries); ctx = (k,v [Bt,H,Nc,hd] PRE-RoPE, cpos [Nc,3])
        Bt, N, _ = x.shape
        q, k, v = self.qkv(x).view(Bt, N, 3, self.c.H, self.c.hd).permute(2, 0, 3, 1, 4)   # 3 x [Bt,H,N,hd], no RoPE yet
        K, V, Kpos = k, v, pos
        if ctx is not None:
            K, V, Kpos = torch.cat([ctx[0], k], 2), torch.cat([ctx[1], v], 2), torch.cat([ctx[2], pos])  # [Bt,H,Nc+N,hd]
        o = attend(self.rope(q, pos), self.rope(K, Kpos), V, mask)                # rotate at use time, with CURRENT coords
        return self.o(o.transpose(1, 2).reshape(Bt, N, self.c.d)), (k, v)         # hand back PRE-RoPE k,v for the cache
```

位置坐标由 `RollingKVCache` 给出。规则是：

- sink 固定在时间坐标 $$0$$；
- 已完成 $$n$$ 块时，当前块首帧的坐标是 $$t_0=1+\min(n,W)\,B$$；
- 第 $$a$$ 新的历史块（$$a=1$$ 是最新的）首帧坐标是 $$t_0-aB$$；块内第 $$j$$ 帧再加 $$j$$，高宽坐标就是 token 在帧内的行列。

于是：

- **窗口未满**（$$n\le W$$）：$$t_0=1+nB$$，历史块第 $$j$$ 块首帧是 $$1+jB$$，**和不带 cache 的整段前向里的绝对坐标完全一致**——这是等价性单测成立的原因；
- **窗口已满**（$$n>W$$）：$$t_0$$ 封顶在 $$WB+1$$，历史块依次排在它前面，窗口里的相对位置**永远等于训练窗口里的相对位置**；送进注意力的时间坐标恒落在 $$[0,(W+1)B]$$（含 sink 在内的“$$W+1$$ 个块”宽度的训练窗口）里，不管生成到第 500 块还是第 5000 块。

每个块所见的 sink 距离固定在 $$t_0-0=WB+1$$ 上，即训练时见过的距离，这就是 Rolling RoPE 的全部：**不是改 RoPE 公式，而是改喂给它的坐标**。

### 5.4 附：为什么历史块之间不需要重映射、只有 sink 需要

历史块之间的相对距离在窗口滑动时本来就不变（每个块一起平移 $$B$$），所以即使是 Post-RoPE 缓存也没事；只有 sink 的绝对位置不动、其他块在动，才产生“漂移”的相对距离。迷你版把所有块的坐标都按“相对当前块”重新给出，是因为 Pre-RoPE 缓存里没有保存任何位置，这样写最统一：没有“哪些需要重映射”的分支判断。

### 5.5 代码检查：等价性与恒定显存

**检查 1：逐块带缓存的流式前向 = 不带缓存的整段块因果前向。** 取 $$W+1=4$$ 块（窗口恰好不会被截断），所有块用同一个 $$t$$、同样的随机噪声输入，整段前向用 `block_causal_mask`，流式前向每块调用一次 `step_block(write=True)`。这个检验同时验证了掩码、缓存读写、Pre-RoPE 与位置坐标四件事：任何一处偏一格，误差都会是 $$10^{-1}$$ 量级。

```python
def test_stream_equals_full(model, c):
    Bt, nb = 2, c.W + 1                                                 # blocks 0..W: window never truncates
    ref, x = torch.randn(Bt, 1, c.h, c.w, c.C), torch.randn(Bt, nb * c.B, c.h, c.w, c.C)
    audio, t = torch.randn(Bt, nb * c.B * c.AF, c.Da), torch.full((Bt,), 0.6)
    with torch.no_grad():
        full = model.forward_full(ref, x, t, audio, causal=True)
        cache = RollingKVCache(c, Bt); model.prefill_sink(ref, cache)
        outs = []
        for n in range(nb):
            outs.append(model.step_block(x[:, n * c.B:(n + 1) * c.B], t, audio_slice(audio, n * c.B, c.B, c), cache, write=True))
            cache.advance()
    err = (torch.cat(outs, 1) - full).abs().max().item()
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-5), err
    print(f"[ok] streaming(cache) == full block-causal forward, {nb} blocks, max|diff|={err:.2e}")
```

实测 `max|diff|=4.17e-07`，满足 `atol=1e-5`。

**检查 2：窗口满后上下文长度、缓存显存和时间坐标严格恒定。** 连续跑 60 块（窗口只有 3 块）：上下文 token 数从 4 增长到 28 后停住；环形缓冲的 `data_ptr` 与 `numel` 不变（没有重新分配）；送进注意力的最大时间坐标不超过 $$(W+1)B=8$$。

```python
def test_constant_memory(model, c):
    Bt = 1
    ref, audio = torch.randn(Bt, 1, c.h, c.w, c.C), torch.randn(Bt, 60 * c.B * c.AF, c.Da)
    cache = RollingKVCache(c, Bt); model.prefill_sink(ref, cache)
    ptr, numel, lens, tmax = cache.k_hist.data_ptr(), cache.k_hist.numel(), [], 0
    with torch.no_grad():
        for n in range(60):
            v = model.step_block(torch.randn(Bt, c.B, c.h, c.w, c.C), torch.full((Bt,), .5), audio_slice(audio, n * c.B, c.B, c), cache, write=True)
            lens.append(cache.length()); tmax = max(tmax, int(cache.ctx_pos()[:, 0].max()), int(cache.cur_pos()[:, 0].max()))
            cache.advance(); assert torch.isfinite(v).all()
    assert lens[c.W:] == [c.S + c.W * c.T] * (60 - c.W) and lens[:c.W + 1] == [c.S + min(i, c.W) * c.T for i in range(c.W + 1)]
    assert cache.k_hist.data_ptr() == ptr and cache.k_hist.numel() == numel            # no reallocation, no growth
    assert tmax <= (c.W + 1) * c.B, tmax                                               # time coords stay in [0, (W+1)*B]
    print(f"[ok] 60 blocks: ctx tokens {lens[0]}->{lens[c.W]} then constant {lens[-1]}; ring buffer {numel*4/1024:.1f} KiB fixed; max time coord {tmax} <= {(c.W+1)*c.B}")
```

实测输出：上下文 4→28 后恒为 28；环形缓冲固定 12.0 KiB；最大时间坐标 8。

窗口满以后没法再做等价性检验：这时缓存里历史块的 K/V 是它们**当时**在各自的窗口里算出来的，而整段前向里的同一个块能看到更早的内容，两者本来就不应该相等。这就是流式生成与整段训练之间“训练-推理不一致”的来源，Self-Forcing 要解决的正是它（第 8 节）。

## 6. 模块 3：`TemporalLocalAudioCrossAttention`

### 6.1 对齐规则

音频特征是 50 Hz，latent 帧是 6.25 Hz（25 fps 视频再做 4× 时间压缩），所以每个 latent 帧对应 $$r_a=8$$ 个音频特征（见[音频驱动口型篇第 5 节](/deep-learning/audio-driven-lipsync/#5-时间轴对齐从波形到-latent-帧)的一道算术题）。为了让嘴型领先于声音（口型要“预判”接下来的音素），每帧还要看前后各 $$\ell_b=\ell_a=1$$ 个 latent 帧的音频。第 $$f$$ 个 latent 帧的所有空间 token 只允许看音频特征

$$
\big[(f-\ell_b)\,r_a,\ (f+1+\ell_a)\,r_a\big) ,
$$

即共 $$(1+\ell_b+\ell_a)\,r_a=24$$ 个特征；超出这个区间的任何音频，对这一帧的输出**一点影响都不能有**，否则就是“串帧”：嘴型被远处的声音带偏。

<figure class="sfs">
<svg viewBox="0 0 960 230" role="img" aria-label="音频局部窗口">
 <text class="lbl" x="20" y="22">latent 帧（6 帧，每帧 4 个空间 token）</text>
 <g>
  <rect class="blue" x="20" y="34" width="144" height="34" rx="3"/><text class="sm" x="92" y="55" text-anchor="middle">f=0</text>
  <rect class="blue" x="164" y="34" width="144" height="34" rx="3"/><text class="sm" x="236" y="55" text-anchor="middle">f=1</text>
  <rect class="blue" x="308" y="34" width="144" height="34" rx="3"/><text class="sm" x="380" y="55" text-anchor="middle">f=2</text>
  <rect class="warm" x="452" y="34" width="144" height="34" rx="3"/><text class="lbl" x="524" y="55" text-anchor="middle">f=3（query）</text>
  <rect class="blue" x="596" y="34" width="144" height="34" rx="3"/><text class="sm" x="668" y="55" text-anchor="middle">f=4</text>
  <rect class="blue" x="740" y="34" width="144" height="34" rx="3"/><text class="sm" x="812" y="55" text-anchor="middle">f=5</text>
 </g>
 <text class="lbl" x="20" y="130">50 Hz 音频特征（每个 latent 帧 8 个）</text>
 <g>
  <rect class="io" x="20" y="142" width="144" height="34" rx="3"/><text class="mono" x="92" y="163" text-anchor="middle">0 … 7</text>
  <rect class="io" x="164" y="142" width="144" height="34" rx="3"/><text class="mono" x="236" y="163" text-anchor="middle">8 … 15</text>
  <rect class="green" x="308" y="142" width="144" height="34" rx="3"/><text class="mono" x="380" y="163" text-anchor="middle">16 … 23（look-back）</text>
  <rect class="green" x="452" y="142" width="144" height="34" rx="3"/><text class="mono" x="524" y="163" text-anchor="middle">24 … 31（同帧）</text>
  <rect class="green" x="596" y="142" width="144" height="34" rx="3"/><text class="mono" x="668" y="163" text-anchor="middle">32 … 39（look-ahead）</text>
  <rect class="io" x="740" y="142" width="144" height="34" rx="3"/><text class="mono" x="812" y="163" text-anchor="middle">40 … 47</text>
 </g>
 <path class="arr g" marker-end="url(#sh-g)" d="M524,68 L420,142"/><path class="arr g" marker-end="url(#sh-g)" d="M524,68 L524,142"/><path class="arr g" marker-end="url(#sh-g)" d="M524,68 L650,142"/>
 <text class="sm" x="20" y="205">f=3 的 4 个 token 只看特征 [16, 40)，共 24 个；其余 24 个特征的任何改动都不会影响 f=3 的输出（单测逐位相等）。</text>
</svg>
<figcaption>图 3　时间局部对齐：第 f 个 latent 帧的所有空间 token 只对 [(f−1)·8, (f+2)·8) 的音频特征做注意力。真实掩码矩阵见第 10 节图的右上角。</figcaption>
</figure>

### 6.2 切片与掩码

流式推理时，一次只拿到一块的音频，但要多取 $$\ell_b$$ 帧的前文和 $$\ell_a$$ 帧的后文。`audio_mask` 为第 `f0..f0+nf-1` 帧给出需要的**绝对**音频特征下标 `kidx`，以及每个 token 行对应的允许区间；`audio_slice` 把这些特征取出（流的两端越界部分补零，并在掩码里屏蔽）。同一份 `audio_mask` 既用于整段前向（`f0=0, nf=F`），也用于逐块流式，**所以两种模式下每一行的掩码完全相同**。

```python
def audio_mask(f0, nf, c, Ta):
    """Latent frames f0..f0+nf-1 -> (abs audio index of each key [Nk], mask [nf*S, Nk]). Frame f sees [(f-lb)*AF, (f+1+la)*AF)."""
    kidx = torch.arange((f0 - c.lb) * c.AF, (f0 + nf + c.la) * c.AF)               # [Nk] keys needed by this chunk
    f = torch.arange(f0, f0 + nf).repeat_interleave(c.S)                           # [nf*S] frame of each query token
    lo, hi = (f - c.lb) * c.AF, (f + 1 + c.la) * c.AF
    m = (kidx[None] >= lo[:, None]) & (kidx[None] < hi[:, None]) & (kidx[None] >= 0) & (kidx[None] < Ta)
    return kidx, m
```

```python
def audio_slice(audio, f0, nf, c):                                                 # audio [Bt,Ta,Da] -> feat [Bt,Nk,Da], mask
    kidx, m = audio_mask(f0, nf, c, audio.shape[1])
    ok = (kidx >= 0) & (kidx < audio.shape[1])
    feat = torch.zeros(audio.shape[0], len(kidx), c.Da)
    feat[:, ok] = audio[:, kidx[ok]]                                               # zero-pad outside the stream
    return feat, m
```

交叉注意力本身很短：Q 来自视频 token，K、V 来自音频特征，掩码决定每一行能看到哪些列。音频侧不加 RoPE（时间对齐已经由掩码和切片完成）。输出投影不带 bias，保证“整行被掩掉”（参考帧 sink 没有音频）时输出恰好为 0。

```python
class TemporalLocalAudioCrossAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.q, self.kv, self.o = c, nn.Linear(c.d, c.d), nn.Linear(c.Da, 2 * c.d), nn.Linear(c.d, c.d, bias=False)

    def forward(self, x, a, m):                                                    # x [Bt,N,d], a [Bt,Nk,Da], m [N,Nk]
        Bt, N, _ = x.shape
        q = self.q(x).view(Bt, N, self.c.H, self.c.hd).transpose(1, 2)             # [Bt,H,N,hd]
        k, v = self.kv(a).view(Bt, -1, 2, self.c.H, self.c.hd).permute(2, 0, 3, 1, 4)   # 2 x [Bt,H,Nk,hd]
        return self.o(attend(q, k, v, m).transpose(1, 2).reshape(Bt, N, self.c.d))      # rows with empty mask -> exactly 0
```

`attend` 里有两个细节：被掩掉的 logit 填 $$-10^{30}$$ 而不是 `-inf`（避免整行被掩时 softmax 出 NaN）；整行被掩的行在 softmax（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)）之后乘 `mask.any(-1)`，使输出恰为 0。

```python
def attend(q, k, v, mask=None):
    """q [B,H,Nq,hd], k/v [B,H,Nk,hd], mask [Nq,Nk] bool. Rows with no allowed key output 0."""
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])                          # [B,H,Nq,Nk]
    if mask is None:
        return s.softmax(-1) @ v
    p = s.masked_fill(~mask, -1e30).softmax(-1) * mask.any(-1, keepdim=True)
    return p @ v                                                                  # [B,H,Nq,hd]
```

真实系统里常见的实现是把 token 按帧拆开：把 `[b, (t n), c]` 重排成 `[(b t), n, c]`，让每个 latent 帧的 token 与该帧对齐好的音频 token 做一次小的交叉注意力（AURA 的 `inject_audio` 就是这样），**数学上和掩码版等价**，只是不构造 $$[T,N_k]$$ 的大掩码。迷你版用掩码，是因为掩码可以直接画出来、直接和切片版对拍。

### 6.3 代码检查：不串帧

两条检查：

1. 对第 3 帧，把它窗口**之外**的所有音频特征都加上 5，第 3 帧的输出必须**逐位相等**（`torch.equal`），而第 0 帧（窗口与改动重叠）的输出必须改变——说明检验有效；
2. 掩码版与“每帧单独切片、不用掩码”的写法数值一致（`atol=1e-5`）。

```python
def test_audio_locality(c):
    torch.manual_seed(1)
    Fr, Ta = 6, 6 * c.AF
    xa = TemporalLocalAudioCrossAttention(c)
    x, a = torch.randn(1, Fr * c.S, c.d), torch.randn(1, Ta, c.Da)
    feat, m = audio_slice(a, 0, Fr, c)
    y = xa(x, feat, m)
    f = 3                                                                              # perturb everything outside frame 3's window
    lo, hi = (f - c.lb) * c.AF, (f + 1 + c.la) * c.AF
    a2 = a.clone(); a2[:, :lo] += 5; a2[:, hi:] += 5
    y2 = xa(x, audio_slice(a2, 0, Fr, c)[0], m)
    rows = slice(f * c.S, (f + 1) * c.S)
    assert torch.equal(y[:, rows], y2[:, rows]) and not torch.allclose(y[:, :c.S], y2[:, :c.S])   # frame 3 unchanged, frame 0 sees the change
    ref = torch.cat([attend(xa.q(x[:, g * c.S:(g + 1) * c.S]).view(1, c.S, c.H, c.hd).transpose(1, 2),
                            *xa.kv(a[:, max(0, (g - c.lb) * c.AF):min(Ta, (g + 1 + c.la) * c.AF)]).view(1, -1, 2, c.H, c.hd).permute(2, 0, 3, 1, 4)
                            ).transpose(1, 2).reshape(1, c.S, c.d) for g in range(Fr)], 1)   # per-frame slicing, no mask
    assert torch.allclose(y, xa.o(ref), atol=1e-5)
    print(f"[ok] audio locality: frame {f} output ignores audio outside [{lo},{hi}); mask == per-frame slicing; each frame sees <= {(1+c.lb+c.la)*c.AF} keys")
```

实测输出：frame 3 的输出对 [16,40) 之外的音频完全不敏感；掩码版与逐帧切片版一致；每帧最多看到 24 个特征。

## 7. 模块 4：完整 `MiniStreamingAvatarDiT` 与 2–4 步推理循环

### 7.1 拼装

一个 `Block` 包含：adaLN（见[DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）调制（由时间步 $$t$$ 生成 shift/scale/gate）的块因果自注意力、不调制的音频交叉注意力、adaLN 调制的 MLP。迷你版为了让随机初始化的各分支都有非平凡贡献，gate 用 $$1+g$$ 而不是 $$g$$（真实的 adaLN-Zero 在训练前 gate 为 0，会让随机初始化的网络输出恒定，无法做数值检验）。

```python
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d, elementwise_affine=False), nn.LayerNorm(c.d, elementwise_affine=False)
        self.na = nn.LayerNorm(c.d)
        self.mod = nn.Linear(c.d, 6 * c.d)                                         # adaLN: shift/scale/gate for attn and MLP
        self.attn, self.xattn = BlockCausalSelfAttention(c), TemporalLocalAudioCrossAttention(c)
        self.mlp = nn.Sequential(nn.Linear(c.d, 4 * c.d), nn.GELU(), nn.Linear(4 * c.d, c.d))

    def forward(self, x, temb, pos, ctx, mask, a, am):                             # x,temb [Bt,N,d]
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(F.silu(temb)).chunk(6, -1)           # 6 x [Bt,N,d]
        h, kv = self.attn(self.n1(x) * (1 + sc1) + sh1, pos, ctx, mask)
        x = x + (1 + g1) * h                                                       # (1+g): toy init keeps every branch alive
        if a is not None:                                                          # the sink (reference) has no audio
            x = x + self.xattn(self.na(x), a, am)
        return x + (1 + g2) * self.mlp(self.n2(x) * (1 + sc2) + sh2), kv
```

`MiniStreamingAvatarDiT` 提供四个入口：

- `prefill_sink(ref, cache)`：参考图以 $$t=0$$ 前向一次，位置坐标 0，不做音频交叉注意力，把每层 K/V 存进 sink。
- `step_block(x, t, audio_blk, cache, write)`：流式推理的一步。当前块的 query 坐标取 `cache.cur_pos()`，上下文是 `cache.get_kv(l)`，`mask=None`；`write=True` 时把本次前向算出的 Pre-RoPE K/V 写进缓存。
- `forward_full(ref, x, t, audio, causal)`：整段前向，参考帧作为第 0 帧拼在最前面，绝对时间坐标，块因果（学生）或单块双向（教师）掩码。
- `_layers`：前面三者共用的层循环，返回每层的新 K/V。

```python
class MiniStreamingAvatarDiT(nn.Module):
    def __init__(self, c=Cfg()):
        super().__init__()
        self.c = c
        self.inp, self.out = nn.Linear(c.C, c.d), nn.Linear(c.d, c.C)
        self.tmlp = nn.Sequential(nn.Linear(c.d, c.d), nn.SiLU(), nn.Linear(c.d, c.d))
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.L)])
        self.nf, self.fmod = nn.LayerNorm(c.d, elementwise_affine=False), nn.Linear(c.d, 2 * c.d)

    def temb(self, t):                                                             # t [Bt] in [0,1] -> [Bt,1,d]
        fr = torch.exp(-math.log(1000.0) * torch.arange(self.c.d // 2) / (self.c.d // 2))
        a = t[:, None] * 1000 * fr
        return self.tmlp(torch.cat([a.cos(), a.sin()], -1))[:, None]

    def embed(self, x):                                                            # [Bt,nf,h,w,C] -> [Bt,nf*S,d]
        return self.inp(x.reshape(x.shape[0], -1, self.c.C))

    def head(self, x, te):                                                         # [Bt,N,d] -> [Bt,N,C]
        sh, sc = self.fmod(F.silu(te)).chunk(2, -1)
        return self.out(self.nf(x) * (1 + sc) + sh)

    def _layers(self, tok, te, pos, cache, mask, a, am):
        kvs = []
        for l, blk in enumerate(self.blocks):
            tok, kv = blk(tok, te, pos, cache.get_kv(l) if cache is not None else None, mask, a, am)
            kvs.append(kv)
        return tok, kvs                                                            # kvs[l] = (k,v) [Bt,H,N,hd] pre-RoPE

    def prefill_sink(self, ref, cache):                                            # ref [Bt,1,h,w,C]: once per session
        c, tok = self.c, self.embed(ref)                                           # [Bt,S,d]
        _, kvs = self._layers(tok, self.temb(torch.zeros(ref.shape[0])).expand_as(tok), grid_pos(0, 1, c.h, c.w), None, None, None, None)
        for l, (k, v) in enumerate(kvs):
            cache.prefill_sink(l, k, v)

    def step_block(self, x, t, audio_blk, cache, write):                           # x [Bt,B,h,w,C], t [Bt] -> velocity [Bt,B,h,w,C]
        c, tok = self.c, self.embed(x)                                             # [Bt,T,d]
        te = self.temb(t).expand_as(tok)
        h, kvs = self._layers(tok, te, cache.cur_pos(), cache, None, *audio_blk)   # mask=None: block is bidirectional, ctx fully visible
        if write:
            for l, (k, v) in enumerate(kvs):
                cache.append_block(l, k, v)
        return self.head(h, te).view(x.shape)

    def forward_full(self, ref, x, t, audio, causal=True):                         # whole clip at once: x [Bt,F,h,w,C]
        c, Bt, Fr = self.c, x.shape[0], x.shape[1]
        tok = torch.cat([self.embed(ref), self.embed(x)], 1)                       # [Bt,(1+F)*S,d]
        te = torch.cat([self.temb(torch.zeros(Bt)).expand(-1, c.S, -1), self.temb(t).expand(-1, Fr * c.S, -1)], 1)
        pos = torch.cat([grid_pos(0, 1, c.h, c.w), grid_pos(1, Fr, c.h, c.w)])     # absolute time: sink 0, frame f -> 1+f
        mask = block_causal_mask(Fr, c.B if causal else Fr, c.S)                   # teacher: one big block = bidirectional
        a, am = audio_slice(audio, 0, Fr, c)
        am = torch.cat([torch.zeros(c.S, am.shape[1], dtype=torch.bool), am])      # sink rows: no audio
        h, _ = self._layers(tok, te, pos, None, mask, a, am)
        return self.head(h[:, c.S:], te[:, c.S:]).view(x.shape)
```

三个入口共用同一份 `_layers` 与 `Block`，所以第 5.5 节的等价性检验才有意义：它验证的正是“同一组权重，缓存路径 = 掩码路径”。

### 7.2 2–4 步 Flow Matching 流式采样

采用 [Flow Matching](/deep-learning/flow-matching/) 的参数化：$$x_t=(1-t)x_0+t\epsilon$$，网络预测速度 $$v_\theta\approx\epsilon-x_0$$，所以

$$
\hat x_0=x_t-t\,v_\theta(x_t,t).
$$

少步采样（Self-Forcing、CausVid 的做法）**不走 ODE 小步**，而是每一步都先预测 $$\hat x_0$$，再把它加噪到下一个时间步：

$$
x_{t'}=(1-t')\,\hat x_0+t'\,\epsilon',\qquad \epsilon'\sim\mathcal N(0,I)\ \text{（每步新采样）}.
$$

迷你版取 $$t\in\{1,0.75,0.5,0.25\}$$ 的 4 步（实际系统的时间步表一般还有 shift，这里不影响结构）；`steps=2` 就是 $$\{1,0.5\}$$。每一块从纯噪声开始，$$n$$ 个块重复，块与块之间只通过缓存相连。

### 7.3 `history_corrupt` 开关：到底差哪两行

这一块写进缓存的 K/V 来自哪一次前向，是流式生成里最重要的设计选择之一（[开源架构篇第 7 节](/deep-learning/realtime-avatar-open-arch/#7-干净-kv-cache-与-history-corrupt)讲过原理）：

- **干净历史**（`history_corrupt=False`，Self-Forcing 的做法）：去噪循环里都**不写**缓存；得到最终干净的 $$\hat x_0$$ 以后，再用 $$t=0$$ 把它**多前向一次**，这次前向算出的 K/V 才写进缓存。代价是每块多一次 DiT 前向。
- **带噪历史**（`history_corrupt=True`，LiveAvatar 的 History Corrupt 思路）：末步去噪的那次前向本身，输入就是带噪的 $$x_t$$（迷你版末步 $$t=0.25$$），**直接把它算出的 K/V 写进缓存**。省掉了额外前向，而且缓存里本来就带着一点噪声，推理与“带噪历史训练”一致。

两种做法在代码里只差两处，已经在 `generate_stream` 里用箭头注释标出：

```python
v = model.step_block(x, t.expand(Bt), a, cache, write=history_corrupt and stop)   # 第 1 处：末步是否直接写缓存
...
if not history_corrupt:                                                           # 第 2 处：干净历史才多前向一次（t=0）
    model.step_block(x0.detach(), torch.zeros(Bt), a, cache, write=True)
```

完整的循环如下。`exit_idx` 与 `torch.set_grad_enabled(...)` 是留给第 8 节训练用的：推理时 `exit_idx=None`，整个函数在 `torch.no_grad()` 下调用，只在末步停止；训练时 `exit_idx=s` 表示只有第 `s` 步带梯度，并在这一步停止（Self-Forcing 的随机退出步）。

```python
def generate_stream(model, ref, audio, n_blocks, steps=4, history_corrupt=False, exit_idx=None, gen=None, trace=None):
    """Block-by-block flow-matching sampler. ref [Bt,1,h,w,C], audio [Bt,Ta,Da] -> [Bt,n_blocks*B,h,w,C], cache.
    exit_idx=None: inference (call under no_grad). exit_idx=s: Self-Forcing training, grad only through denoise step s."""
    c, Bt = model.c, ref.shape[0]
    cache = RollingKVCache(c, Bt)
    with torch.no_grad():
        model.prefill_sink(ref, cache)                                             # sink: written once, never evicted
    ts = torch.linspace(1, 0, steps + 1)[:-1]                                      # 4 steps: 1.0, .75, .5, .25 (then -> 0)
    out = []
    for n in range(n_blocks):
        if trace is not None:
            trace.append((list(cache.slot_block), cache.block_times(), cache.cur_t0()))
        a = audio_slice(audio, n * c.B, c.B, c)                                    # this block's audio + look-ahead context
        x = torch.randn(Bt, c.B, c.h, c.w, c.C, generator=gen)                     # pure-noise block, t = 1
        for i, t in enumerate(ts):
            stop = (i == steps - 1) if exit_idx is None else (i == exit_idx)
            with torch.set_grad_enabled(exit_idx is not None and i == exit_idx):
                v = model.step_block(x, t.expand(Bt), a, cache, write=history_corrupt and stop)  # <-- line 1: noisy history is written by the denoise pass itself
                x0 = x - t * v                                                     # \hat x_0 = x_t - t * v   (flow matching, x_t=(1-t)x0+t*eps)
            if stop:
                break
            tn = ts[i + 1]                                                         # re-noise \hat x_0 to the next level with FRESH noise
            x = (1 - tn) * x0.detach() + tn * torch.randn(x.shape, generator=gen)
        if not history_corrupt:                                                    # <-- line 2: clean history needs one extra t=0 forward
            with torch.no_grad():
                model.step_block(x0.detach(), torch.zeros(Bt), a, cache, write=True)
        cache.advance()
        out.append(x0)
    return torch.cat(out, 1), cache
```

### 7.4 代码检查：`history_corrupt` 两种模式

跑 6 块、每块 4 步：干净历史每块 5 次 DiT 前向（4 次去噪 + 1 次 $$t=0$$ 写缓存），共 30 次；带噪历史每块 4 次，共 24 次。两种模式输出形状正确、数值有限、缓存长度都停在 $$S+WT=28$$，且生成结果不同（缓存内容不同）。

```python
def test_history_corrupt(model, c):
    ref, audio = torch.randn(1, 1, c.h, c.w, c.C), torch.randn(1, 6 * c.B * c.AF, c.Da)
    res = {}
    for hc in (False, True):
        n = _count(model)
        with torch.no_grad():
            x, cache = generate_stream(model, ref, audio, 6, steps=4, history_corrupt=hc, gen=torch.Generator().manual_seed(0))
        res[hc] = x
        assert x.shape == (1, 6 * c.B, c.h, c.w, c.C) and torch.isfinite(x).all() and cache.length() == c.S + c.W * c.T
        print(f"[ok] history_corrupt={hc!s:5}: {n[0]} DiT forwards for 6 blocks x 4 steps ({n[0]//6}/block), cache ctx={cache.length()} tokens")
        del model.step_block
    assert not torch.allclose(res[False], res[True])
```

## 8. 模块 5：Self-Forcing + DMD 最小训练步

### 8.1 三个网络，各司其职

DMD2 [[3]](#ref-3) 和 Self-Forcing [[1]](#ref-1) 的训练涉及三个网络（[快速视频扩散篇第 4、7 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)讲过原理），这里直接看代码层面的分工：

| 网络 | 角色 | 结构 | 是否更新 |
|---|---|---|---|
| `teacher` | real score：给出“真实数据分布”在 $$x_t$$ 处的 $$\hat x_0$$ | 双向（`causal=False`） | 冻结 |
| `student` | 要训练的少步因果生成器 | 块因果，带滚动 KV Cache，`generate_stream` | 用 DMD 梯度更新 |
| `fake_score` | fake score：给出“学生当前输出分布”在 $$x_t$$ 处的 $$\hat x_0$$ | 双向，从 teacher 初始化 | 在线更新（对学生样本做普通的 flow matching 回归） |

### 8.2 Self-Forcing：像推理一样 rollout，但只回传一步

**问题**：如果训练时用真实视频当历史（teacher forcing），推理时用自己生成的历史，两者的分布不一致，误差会累积。**Self-Forcing 的做法**：训练时就让学生按推理方式逐块自回归生成整段视频，再对整段输出算分布匹配损失。

**难点**：整段 rollout 如果全部保留计算图，激活显存正比于 `块数 × 去噪步数 × 网络深度`。Self-Forcing 用两个技巧把它压到“一块只保留一步”：

1. **随机退出步**：每次训练迭代从 $$\{0,\dots,K-1\}$$ 随机选一个退出步 $$s$$；第 $$0..s-1$$ 步在 `no_grad` 下做（只为得到第 $$s$$ 步的输入），**只有第 $$s$$ 步带梯度**，并以这一步的 $$\hat x_0$$ 作为本块的输出（Self-Forcing 官方代码里 `exit_flag` 就是这个）。所有步数都有机会被训练到，而计算图始终只有一步深。
2. **梯度截断在块边界**：本块输出写缓存时，是**另起一次 `no_grad` 的 $$t=0$$ 前向**（Self-Forcing 里的“rerun with timestep zero to update the cache”），并且 `append_block` 里对 K/V 做了 `detach()`。所以后面的块对这一块的 K/V 没有梯度，**梯度不会沿着缓存回传到更早的块**。这是一种截断的时间反向传播（truncated BPTT，见[神经网络基础第 5 节](/deep-learning/nn-basics/#5-反向传播与-autograd)）。

这两个技巧都已经内置在上面的 `generate_stream` 里：`exit_idx` 控制谁带梯度；干净历史分支里的 `torch.no_grad()` 与 `detach()` 负责截断。

### 8.3 DMD 代理梯度

DMD 想最小化学生分布与真实分布的 KL。对生成器 $$G_\theta$$ 的输出 $$x=G_\theta(\cdot)$$ 加噪得到 $$x_t$$，KL 对 $$\theta$$ 的梯度是

$$
\nabla_\theta\mathrm{KL}=\mathbb E\Big[\big(s_{\text{fake}}(x_t)-s_{\text{real}}(x_t)\big)\frac{\partial x_t}{\partial\theta}\Big].
$$

在本文的 flow 参数化下，score 与 $$\hat x_0$$ 的关系是 $$s(x_t)=-\dfrac{x_t-(1-t)\hat x_0(x_t)}{t^2}$$，所以

$$
s_{\text{real}}-s_{\text{fake}}=\frac{1-t}{t^{2}}\big(\hat x_0^{\text{real}}-\hat x_0^{\text{fake}}\big).
$$

正的系数 $$(1-t)/t^2$$ 与 DMD 的做法一样，用一个归一化项代替（DMD/DMD2 用 $$\overline{|x-\hat x_0^{\text{real}}|}$$，Self-Forcing 的 `DMD._compute_kl_grad` 里也是这个 normalizer）。因此要**从 $$x$$ 里减去**的方向是

$$
g=\frac{\hat x_0^{\text{fake}}-\hat x_0^{\text{real}}}{\overline{|x-\hat x_0^{\text{real}}|}} ,
$$

并用一个“代理损失”让反向传播恰好把 $$g$$ 传给 $$x$$：

$$
\mathcal L=\tfrac12\big\|x-\operatorname{sg}(x-g)\big\|^2,\qquad \frac{\partial\mathcal L}{\partial x}=g .
$$

real score 还要做 CFG（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）：$$\hat x_0^{\text{real}}=\hat x_0^{u}+w\,(\hat x_0^{c}-\hat x_0^{u})$$，条件是音频，无条件是全零音频。迷你版取 $$w=3$$。**CFG 在这里不是装饰**：fake score 从 teacher 初始化，如果没有 CFG，训练刚开始 $$\hat x_0^{\text{fake}}=\hat x_0^{\text{real}}$$，梯度恒为 0，什么都学不到；带 CFG 之后真实分布被“推向”更强的音频条件，学生才有方向可学（[快速视频扩散篇第 3 节](/deep-learning/fast-video-diffusion/#3-cfg-与-cfg-蒸馏)）。

fake score 的更新是对**学生样本**做普通的 flow matching 回归：$$\|v_\phi(x_t,t)-(\epsilon-x)\|^2$$，其中 $$x$$ 取 `detach` 的学生输出，这样 fake score 持续跟踪“学生当前的分布”。

### 8.4 训练步代码

```python
def dmd_train_step(student, teacher, fake, opt_s, opt_f, ref, audio, n_blocks, steps=4, guidance=3.0, gen=None):
    Bt = ref.shape[0]
    exit_idx = int(torch.randint(0, steps, (1,), generator=gen))                   # random exit step, shared by all blocks
    x, _ = generate_stream(student, ref, audio, n_blocks, steps, False, exit_idx, gen)   # [Bt,F,h,w,C], autoregressive rollout
    # --- 1) student: DMD proxy gradient  (s_real - s_fake  ~  x0_real - x0_fake  up to a positive scale)
    with torch.no_grad():
        t = 0.2 + 0.6 * torch.rand(Bt, generator=gen)
        tt = t.view(Bt, 1, 1, 1, 1)
        xt = (1 - tt) * x.detach() + tt * torch.randn(x.shape, generator=gen)      # re-noise the rollout output
        x0_fake = xt - tt * fake.forward_full(ref, xt, t, audio, causal=False)
        x0_c = xt - tt * teacher.forward_full(ref, xt, t, audio, causal=False)
        x0_u = xt - tt * teacher.forward_full(ref, xt, t, torch.zeros_like(audio), causal=False)
        x0_real = x0_u + guidance * (x0_c - x0_u)                                  # CFG on the real score, as in DMD2
        grad = x0_fake - x0_real
        grad = grad / (x.detach() - x0_real).abs().mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-6)   # DMD normalizer
    loss_dmd = 0.5 * F.mse_loss(x, (x - grad).detach(), reduction="sum") / Bt      # d loss / d x = grad
    opt_s.zero_grad(); loss_dmd.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt_s.step()
    # --- 2) fake score: ordinary flow-matching regression on the student's samples
    xd = x.detach()
    t2 = torch.rand(Bt, generator=gen); t2v = t2.view(Bt, 1, 1, 1, 1)
    eps = torch.randn(xd.shape, generator=gen)
    loss_fake = F.mse_loss(fake.forward_full(ref, (1 - t2v) * xd + t2v * eps, t2, audio, causal=False), eps - xd)
    opt_f.zero_grad(); loss_fake.backward(); opt_f.step()
    return loss_dmd.item(), loss_fake.item(), gnorm.item(), exit_idx
```

这里省略了真实训练里的若干东西：学生与 fake score 的更新比例（DMD2 的 two time-scale update rule，常见 fake 多更新几次）、教师的时间步范围细节、混合精度（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）、梯度检查点（见[神经网络基础第 5.1 节](/deep-learning/nn-basics/#51-计算图和链式法则)）、多卡同步随机退出步，以及整段训练视频的 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）编码。结构不变。

### 8.5 代码检查：两个训练 step

用相同权重初始化 teacher、student、fake，冻结 teacher，AdamW（见[神经网络基础第 7.1 节](/deep-learning/nn-basics/#71-从-sgd-到-adamw)）学习率 $$10^{-3}$$，rollout 4 块、4 步采样，跑 **2 个真实的训练 step**，检查：损失与梯度范数有限且梯度范数大于 0；所有可训练参数的梯度有限；student 和 fake score 的权重都发生变化；teacher 一个数都没有变。

```python
def test_dmd(c):
    torch.manual_seed(0)
    teacher, student, fake = MiniStreamingAvatarDiT(c), MiniStreamingAvatarDiT(c), MiniStreamingAvatarDiT(c)
    student.load_state_dict(teacher.state_dict()); fake.load_state_dict(teacher.state_dict())
    for p in teacher.parameters(): p.requires_grad_(False)
    opt_s, opt_f = torch.optim.AdamW(student.parameters(), 1e-3), torch.optim.AdamW(fake.parameters(), 1e-3)
    ref, audio, gen = torch.randn(2, 1, c.h, c.w, c.C), torch.randn(2, 4 * c.B * c.AF, c.Da), torch.Generator().manual_seed(0)
    s0, f0 = [p.detach().clone() for p in student.parameters()], [p.detach().clone() for p in fake.parameters()]
    t0 = [p.detach().clone() for p in teacher.parameters()]
    for i in range(2):
        ld, lf, gn, ex = dmd_train_step(student, teacher, fake, opt_s, opt_f, ref, audio, 4, 4, 3.0, gen)
        assert math.isfinite(ld) and math.isfinite(lf) and math.isfinite(gn) and gn > 0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in list(student.parameters()) + list(fake.parameters()))
        print(f"[ok] step {i}: exit_step={ex} loss_dmd={ld:.4f} loss_fake={lf:.4f} |grad_student|={gn:.3f}")
    ds = sum((p - q).abs().sum().item() for p, q in zip(student.parameters(), s0))
    df = sum((p - q).abs().sum().item() for p, q in zip(fake.parameters(), f0))
    assert ds > 0 and df > 0 and all(torch.equal(p, q) for p, q in zip(teacher.parameters(), t0))
    print(f"[ok] DMD: student moved (L1 {ds:.3f}), fake_score moved (L1 {df:.3f}), teacher frozen")
```

实测输出（随机退出步每个 step 不同，损失值随 PyTorch 版本会有小幅差异）：

```text
[ok] step 0: exit_step=0 loss_dmd=2.8443 loss_fake=2.3223 |grad_student|=47.801
[ok] step 1: exit_step=2 loss_dmd=28.7050 loss_fake=2.0072 |grad_student|=213.174
[ok] DMD: student moved (L1 281.072), fake_score moved (L1 232.138), teacher frozen
```

两个 step 用的退出步不同（0 和 2），说明随机退出步确实在起作用。这只是“管线跑通”的检查：随机初始化的网络上，损失数值没有意义，不能解读为蒸馏效果。

## 9. 从迷你版映射到真实开源项目

下表把迷你版的每个模块对应到真实仓库。类名和文件路径是对照 2026 年 12 月时各仓库 `main` 分支源码核对的；仓库在演进，路径可能变，类名和函数名比较稳定。

| 迷你版 | Wan 2.1 / Self-Forcing | AURA | LiveTalk | LiveAvatar | 备注 |
|---|---|---|---|---|---|
| `Cfg`：`d,H,L` | Wan 1.3B：`dim=1536, num_heads=12, num_layers=30, ffn_dim=8960`（`wan/configs/wan_t2v_1_3B.py`），每头 128 维 | `AuraDiT`（`aura/model.py`） | 同 Wan | 14B 规格 | 迷你版 64/4/2，只是缩小 |
| 每帧 token 数 `S` | patch `(1,2,2)`，480×832 视频对应 latent 每帧 1560 个 token（Self-Forcing 里的 `frame_seq_length`） | 同 | 同 | 同 | 迷你版 4 |
| `Block` | `WanAttentionBlock` / Self-Forcing 的 `CausalWanAttentionBlock` | `Block` | `CausalDiTBlock` | `CausalWanS2VAttentionBlock` | 都是 adaLN 调制 + 自注意力 + 交叉注意力 + FFN |
| `BlockCausalSelfAttention` | `CausalWanSelfAttention`（`causal_model.py`）：缓存 `roped_key`（**Post-RoPE**），默认 `sink_size=0` | `Block.forward`：缓存 **Pre-RoPE** K，使用时 `rope_apply(k, freqs_k)` | `CausalSelfAttention`（带 `sink_size`） | `CausalWanS2VSelfAttention`；`_forward_sink` 单独前向 sink | 对应第 4.3 节的取舍 |
| `RollingRoPE3D` | `rope_apply`、`causal_rope_apply(start_frame=)`；频率按 `(d-4(d//6), 2(d//6), 2(d//6))` 切成时间/高/宽 | `rope_params`、`rope_freqs`、`rope_apply` | 沿用 Wan | Rolling RoPE | 迷你版切 `(d/2, d/4, d/4)` |
| 时间坐标重映射 | 无（用绝对 `start_frame`；长视频超出训练范围） | `KVCache.query_frame_indices`、`key_frame_indices`、`rope_max_block`（超过后冻结位置） | — | Rolling RoPE（论文方案） | 迷你版 `cur_t0`、`block_times`、`ctx_pos` |
| `block_causal_mask` | `CausalWanModel._prepare_blockwise_causal_attn_mask`（flex attention 的 block mask，`num_frame_per_block`） | 流式推理不需要，只用缓存 | 同 Self-Forcing | `_prepare_blockwise_causal_attn_mask` | 迷你版用稠密布尔矩阵 |
| `RollingKVCache` | `kv_cache["k"]/["v"]` + `local_end_index`、`global_end_index`；窗口满时把后面的内容**物理前移**（`.clone()` 后覆盖），前 `sink_size` 帧保留 | `aura/kv_cache.py::KVCache`：首块 + 最近 `window` 块；`advance()` 里同样是前移；参考帧不缓存，每步附加 | 同 Self-Forcing | 缓存 + TPP 流水线 | 迷你版用**环形下标**代替前移，避免每块一次整体拷贝 |
| sink（参考锚点） | `sink_size`（帧数）；默认 0 | **首块**常驻 + 参考帧每步附加 | `sink_size`、Anchor-Heavy Identity Sinks | Adaptive Attention Sink | 迷你版：参考帧的 K/V 预填充一次 |
| `TemporalLocalAudioCrossAttention` | 原本是文本交叉注意力 `WanT2VCrossAttention` | `inject_audio`：把 token 重排成 `[(b t), n, c]`，每帧只对自己对应的音频 token 注意；`AudioEncoder`、`AudioInjector` | `audio_pack.py`、`wav2vec.py`（OmniAvatar 式音频注入） | `causal_audio_encoder.py` | 迷你版用掩码，等价于逐帧重排 |
| `generate_stream` | `pipeline/causal_diffusion_inference.py` | 同名流程 + 蒸馏 | `pipeline/causal_inference.py` | `causal_s2v_pipeline.py`、TPP 版本 | 步数 2–4 |
| `history_corrupt` | 干净历史：最后用 `context_noise` 对应的时间步（干净历史即 0）再前向一次更新缓存 | 每个去噪步都**覆盖同一个槽位**，最终保留的是最后一步（带噪）的 K/V | 同 Self-Forcing | History Corrupt（论文方案） | 对应第 7.3 节的两行 |
| `dmd_train_step` | `model/dmd.py::DMD`（`_compute_kl_grad`、`generator_loss`、`critic_loss`）；`pipeline/self_forcing_training.py::SelfForcingTrainingPipeline.inference_with_trajectory`（`exit_flags`、`no_grad` 重算缓存） | 论文里的两阶段蒸馏 | `model/dmd.py` | 论文 | fake score 对应 `critic` |

读真实代码的顺序建议：先读 AURA 的 `aura/kv_cache.py`（81 行）和 `aura/model.py` 的 `Block.forward`、`AuraDiT.forward`，它们和本文第 4、5 节几乎一一对应；再读 Self-Forcing 的 `causal_model.py` 里 `CausalWanSelfAttention.forward` 的缓存分支，对照“Post-RoPE + 物理前移 + 绝对 `start_frame`”和本文的取舍；最后读 `self_forcing_training.py`，对照本文第 8 节。

**下手加 LoRA 时该改哪里**：LoRA（见 [LoRA 篇](/deep-learning/lora/)）一般加在自注意力的 `q/k/v/o`、交叉注意力的 `q/k/v/o` 和 FFN 的两个线性层上。对本文的结构有两点要特别注意：

1. **LoRA 的修改会进入缓存。** 自注意力的 K、V 投影加了 LoRA，缓存里存的就是带 LoRA 效果的 K/V（Pre-RoPE 与 Post-RoPE 缓存都是如此）。所以**切换 LoRA（或换说话人）时必须新建整个缓存，包括 sink**，否则 sink 里仍是旧权重算出的 K/V。
2. **sink 预填充要在权重确定之后做**，即本文的 `prefill_sink` 必须在加载 LoRA 之后调用，这与第 7 节的会话开始流程一致。

## 10. 运行结果与结构图

运行：

```bash
/Users/chaowang/Develop/venv_aas/bin/python code/avatar/mini_streaming_avatar.py
```

完整输出（总耗时约 1–2 秒，CPU）：

```text
params: 191,812  tokens/frame S=4, tokens/block T=8, window W=3
[ok] pre/post-RoPE: sink logit @ block 500 remapped=-0.3720 == train -0.3720; absolute=+1.3251
[ok] streaming(cache) == full block-causal forward, 4 blocks, max|diff|=4.17e-07
[ok] 60 blocks: ctx tokens 4->28 then constant 28; ring buffer 12.0 KiB fixed; max time coord 8 <= 8
[ok] audio locality: frame 3 output ignores audio outside [16,40); mask == per-frame slicing; each frame sees <= 24 keys
[ok] history_corrupt=False: 30 DiT forwards for 6 blocks x 4 steps (5/block), cache ctx=28 tokens
[ok] history_corrupt=True : 24 DiT forwards for 6 blocks x 4 steps (4/block), cache ctx=28 tokens
[ok] step 0: exit_step=0 loss_dmd=2.8443 loss_fake=2.3223 |grad_student|=47.801
[ok] step 1: exit_step=2 loss_dmd=28.7050 loss_fake=2.0072 |grad_student|=213.174
[ok] DMD: student moved (L1 281.072), fake_score moved (L1 232.138), teacher frozen
[ok] figure -> assets/streaming-avatar-from-scratch/block_causal_masks.png
all tests passed in 1.0s
```

脚本最后生成的图把**实际代码构造出来的**三样东西画在一起：

<figure class="sfs">
<img src="/deep-learning/assets/streaming-avatar-from-scratch/block_causal_masks.png" alt="Block-causal self-attention mask, temporal-local audio cross-attention mask, and 10-block KV cache time coordinates and ring-buffer slot occupancy"/>
<figcaption>图 4　由本文代码生成。(a) 块因果自注意力掩码：6 块 × 2 帧 × 4 token，窗口 W=3，第一列的 sink 对所有块可见；块 5 看不到块 0、1（被窗口驱逐），块 1 看不到块 2 以后。(b) 时间局部音频交叉注意力掩码：每个 latent 帧的 4 个 token 行对应一段 24 个特征宽的带，随帧号平移，流两端被截断。(c) 10 个流式块运行时，每块进入注意力的上下文块的时间坐标：sink 恒为 0，窗口满后（块 3 起）每一行都是 0 | 1 | 3 | 5 | 7，不再变化。(d) 环形缓冲的物理槽位占用：颜色是年龄，槽位 = 块号 % 3，块 3 覆盖槽 0 的块 0，块 4 覆盖槽 1 的块 1，依此类推。</figcaption>
</figure>

图 4 的 (c) 就是第 5.3 节的规则：从块 3 起，当前块恒为 7，前面三个历史块恒为 1、3、5，sink 恒为 0——**与生成到第几块无关**。(d) 说明物理上谁被覆盖：块 3 进来时窗口刚满，覆盖槽 0 里的块 0。

## 11. 总结

| 模块 | 关键设计 | 一句话检验 |
|---|---|---|
| `RollingKVCache` | sink 预填一次永不驱逐 + 预分配环形缓冲，slot = 块号 % W | 60 块后上下文恒 28 token，缓冲 `data_ptr`、`numel` 不变 |
| Pre-RoPE 缓存 | 缓存不含位置，使用时按“窗口相对坐标”旋转 | 第 500 块的 sink logit 与训练时完全相同 |
| 块因果掩码 | $$M_{ij}=\mathbb 1[g_j\le g_i]$$，sink 的 $$g=-1$$ | 流式 = 整段，`max|diff|` 约 4e-7 |
| 音频交叉注意力 | 每帧只看 $$[(f-\ell_b)r_a,(f+1+\ell_a)r_a)$$ | 窗口外的改动对该帧输出逐位无影响 |
| 流式采样 | 每步预测 $$\hat x_0$$ 再加噪到下一步；`history_corrupt` 只差两行 | 5 vs 4 次前向每块 |
| Self-Forcing + DMD | 逐块 rollout、随机退出步、梯度在块边界截断；CFG 的 real score | 2 个 step，student 与 fake 都更新，teacher 不变 |

三个贯穿始终的设计原则：

1. **缓存里不放位置信息。** 位置是使用时的“视图”，不是存储的一部分，所以窗口怎么滑、坐标怎么重映射都只是改 `pos`。
2. **容量是固定的。** 预分配加环形下标，让“无限流式”在显存上可证。
3. **训练的前向路径就是推理的前向路径。** 同一个 `generate_stream`、同一个 `step_block`，训练只是多了 `exit_idx`；这样训练-推理不一致被限制在“缓存里历史是干净还是带噪”这一个显式开关上。

## 12. 自检

1. 为什么缓存里存 Pre-RoPE 的 K 比存 Post-RoPE 的 K 更适合“有 sink 的长时流式”？两者什么时候等价？
2. 窗口已满（$$n>W$$）时，当前块首帧的时间坐标是多少？第 $$a$$ 新的历史块呢？若 $$W=3,B=2$$，把第 500 块的所有时间坐标写出来。
3. 为什么流式前向里 `mask=None` 就是“块因果”的？整段前向为什么需要 `block_causal_mask`？
4. 为什么窗口满之后，不能再要求“带缓存的流式前向”和“整段块因果前向”逐元素相等？
5. 音频掩码里，第 $$f$$ 个 latent 帧能看到哪些音频特征？$$N_k=(B+\ell_a+\ell_b)r_a$$ 是怎么来的？为什么越界的部分要在掩码里屏蔽，而不是只补零？
6. `history_corrupt=True` 与 `False` 在代码上差哪两处？各自每块要几次 DiT 前向（4 步采样）？
7. Self-Forcing 里“随机退出步”和“缓存重算用 `no_grad` + `detach`”分别在哪里省显存、各自带来什么近似？
8. DMD 梯度为什么是 $$\hat x_0^{\text{fake}}-\hat x_0^{\text{real}}$$（而不是反过来）？没有 CFG 时，fake score 初始化自 teacher 会发生什么？
9. 切换到另一个说话人的参考图（或切换 LoRA）时，缓存要怎样处理？

<details markdown="1">
<summary>参考答案</summary>

1. 有 sink 时，sink 的绝对位置固定为 0，而当前块的绝对位置一直增长，Post-RoPE 缓存里 sink 的 K 永远按 0 旋转，查询按绝对位置旋转，相对距离无限增大，超出训练范围；补救办法是每滑一次窗口把整个缓存的 K 反向旋转，既昂贵又累积数值误差。Pre-RoPE 缓存里没有位置，使用时按重映射后的坐标旋转，成本只是一次 $$O(N_cd_h)$$ 的旋转。**只有滑动窗口、没有 sink** 时两者等价：窗口内块之间的相对距离在窗口滑动时不变。
2. 当前块首帧 $$t_0=1+\min(n,W)B=WB+1$$；第 $$a$$ 新的历史块首帧 $$t_0-aB$$。$$W=3,B=2$$ 时：sink 在 0；历史块首帧 1、3、5（各含两帧，即 1–2、3–4、5–6）；当前块 7、8。第 500 块与第 3 块完全相同，最大坐标 $$(W+1)B=8$$。
3. 流式前向时缓存里只有 sink 和过去的块，当前块对它们全部可见、块内双向，天然满足块因果，不需要掩码。整段前向把所有块一起算，必须用 $$M_{ij}=\mathbb 1[g_j\le g_i]$$ 禁止未来块被看到。
4. 窗口满之后，缓存里历史块的 K/V 是它们当时在各自窗口里算出来的，而整段前向里同一个块可以看到更早的内容，两者的上下文本来就不同，不应该相等。这正是流式推理与整段训练的“训练-推理不一致”，Self-Forcing 通过训练时就按流式 rollout 来消除。
5. 第 $$f$$ 帧看 $$[(f-\ell_b)r_a,(f+1+\ell_a)r_a)$$：自己的 $$r_a$$ 个特征，加前 $$\ell_b$$ 帧、后 $$\ell_a$$ 帧各 $$r_a$$ 个，共 $$(1+\ell_b+\ell_a)r_a=24$$。$$N_k=(B+\ell_a+\ell_b)r_a$$ 是一块 $$B$$ 帧所需要的并集。越界部分只补零不够：补零后经过线性层仍会有 bias 项产生非零的 K/V，且 softmax 会给它分到权重，所以必须在掩码里屏蔽。
6. 第 1 处：`write=history_corrupt and stop`（带噪历史由末步去噪前向直接写缓存）；第 2 处：`if not history_corrupt:` 里用 $$t=0$$ 把干净的 $$\hat x_0$$ 再前向一次并写缓存。4 步采样时干净历史每块 5 次前向，带噪历史每块 4 次。
7. 随机退出步：每块只有一步带梯度，计算图始终一步深，近似是“只训练被选中的那一步”，靠随机性覆盖所有步。缓存重算用 `no_grad` 并 `detach` K/V：后面的块对这一块的 K/V 没有梯度，梯度不会沿缓存回传到更早的块，显存不随块数增长，近似是截断的时间反向传播。
8. KL 的梯度是 $$(s_{\text{fake}}-s_{\text{real}})\partial x/\partial\theta$$；flow 参数化下 $$s_{\text{real}}-s_{\text{fake}}\propto\hat x_0^{\text{real}}-\hat x_0^{\text{fake}}$$（系数为正），所以梯度方向（要从 $$x$$ 里减去的）是 $$\hat x_0^{\text{fake}}-\hat x_0^{\text{real}}$$。没有 CFG 时，fake score 与 teacher 初始相同，$$\hat x_0^{\text{fake}}=\hat x_0^{\text{real}}$$，梯度恒为 0；有 CFG 时 real 被推向更强的条件，才有可学的信号。
9. 必须新建缓存（或清空），重新 `prefill_sink`：sink 的 K/V 是用旧参考图（或旧 LoRA）算出来的，历史块的 K/V 也来自旧身份；只换参考图不重算 sink，生成的仍是旧人。切换 LoRA 同理，要在新权重下重算 sink。

</details>

## 13. 要点回顾

- 流式音频驱动数字人的核心就五件事：**参考锚点常驻的滚动 KV Cache、块因果自注意力、窗口相对的时间坐标、时间局部的音频交叉注意力、Self-Forcing + DMD 蒸馏**；迷你版约 310 行全部写出，CPU 一秒多跑完。
- 缓存预分配成 `sink [L,Bt,H,S,d_h]` + `ring [L,Bt,H,W,T,d_h]`，slot = 块号 % W；`get_kv` 把环形还原成按时间排序，长度先增后恒定（4→28 token）。
- **缓存存 Pre-RoPE 的 K**，使用时才按 `pos` 旋转：有 sink 时这是长时稳定的前提；Post-RoPE 缓存会让 sink 的相对距离随生成长度无限增大。
- **Rolling RoPE 不改 RoPE，只改坐标**：sink 在 0，当前块首帧 $$\min(n,W)B+1$$，历史块排在它前面；第 500 块与第 5000 块的坐标完全相同，范围 $$[0,(W+1)B]$$。
- 块因果掩码 $$M_{ij}=\mathbb 1[g_j\le g_i]$$（sink 的 $$g=-1$$）一行同时表达块内双向、块间因果、sink 全局可见；流式前向里缓存只放过去，所以 `mask=None`。
- 流式 = 整段（窗口未满时）`max|diff|≈4e-7`；窗口满后两者本就不该相等，这是训练-推理不一致的来源。
- 音频交叉注意力：第 $$f$$ 帧只看 $$[(f-\ell_b)r_a,(f+1+\ell_a)r_a)$$；窗口外的改动对该帧输出逐位无影响；掩码版 = 逐帧切片版。
- 少步采样每步预测 $$\hat x_0 = x_t-tv$$ 再加新噪声到下一个时间步；**`history_corrupt` 只差两行**：末步前向直接写缓存 vs 多一次 $$t=0$$ 前向再写；每块 4 vs 5 次前向。
- Self-Forcing：逐块 rollout，**随机退出步**只回传一步，缓存用 `no_grad` + `detach` 重算，梯度在块边界截断；DMD：梯度 $$\hat x_0^{\text{fake}}-\hat x_0^{\text{real}}$$ 加归一化，代理损失 $$\tfrac12\|x-\operatorname{sg}(x-g)\|^2$$，real score 用 CFG，fake score 在线回归。
- 对照真实代码：AURA 的 `KVCache` 与 `Block.forward` 是 Pre-RoPE + 坐标重映射的对应；Self-Forcing 的 `CausalWanSelfAttention` 是 Post-RoPE + 物理前移；`DMD`、`SelfForcingTrainingPipeline` 对应第 8 节。

> **易错点**
>
> 1. **“缓存的 K 已经带位置，省事”是陷阱。** 有 sink 时，Post-RoPE 缓存会让 sink 相对距离漂出训练范围；窗口里没有 sink 才等价。
> 2. **“窗口满后时间坐标继续加一没关系”不对。** RoPE 虽然只看相对位置，但 sink 的相对距离会一直增大；要把当前块的时间位置封顶。
> 3. **“流式前向要掩码”是误解。** 缓存里只有过去，`mask=None` 就是块因果；掩码是整段训练前向用的。
> 4. **音频窗口别忘了流的两端。** 越界部分要补零**并**在掩码里屏蔽。
> 5. **干净历史必须多一次 $$t=0$$ 前向。** 直接用去噪前向的 K/V 就是带噪历史，要和训练设置一致。
> 6. **Self-Forcing 里缓存必须 `detach`。** 否则梯度沿缓存传回所有历史块，显存随块数增长。
> 7. **没有 CFG 的 DMD 在 fake 从 teacher 初始化时梯度为 0。**
> 8. **本文的小模型只验证机制与管线**，损失数值、速度、显存都不能外推到任何真实系统。
