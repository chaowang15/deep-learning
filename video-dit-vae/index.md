---
date: 2026-12-02 17:10:00 -0800
updated: 2026-12-08 14:30:00 -0800
tags: [Video, VAE, DiT, Transformer]
keywords: >-
  video foundation model, Wan 2.1, Wan-VAE, Movie Gen, TAE, CogVideoX, Open-Sora, causal 3D VAE, CausalConv3d, causal convolution, feature cache, streaming decoding, 1+4k frames, temporal compression, 3D patchify, unpatchify, RoPE3D, 3D RoPE, rotary position embedding, d_t d_h d_w split, 44/42/42, relative position invariance, video DiT, 3D full attention, adaLN-Zero, QK-Norm, RMSNorm, SwiGLU, Flow Matching, Euler sampler, token count, attention FLOPs, PyTorch.
summary: >-
  从 2D 图像 VAE + DiT 走到 Wan 2.1 / Movie Gen 同构的视频基础模型，只差四级代码台阶。先手算为什么 2D 做法不行（125 帧 448×768 在像素空间有 4300 万 token，在 4×8×8 压缩 latent 加 2×2 patch 后只有 4.3 万，注意力 FLOPs 差 $$10^6$$ 倍）；再逐行写出因果 3D 卷积和帧缓存（整段前向和逐块流式前向逐元素等价）、1+4k 因果 3D VAE（首帧单独成一个 latent 帧，逐块流式解码）、3D patchify 与 3D RoPE（head 维度拆成 d_t/d_h/d_w，验证相对位置不变性）、带 adaLN-Zero、QK-Norm、3D 全注意力和 SwiGLU 的视频 DiT block，最后组装成 MiniVideoDiT 并跑通 Flow Matching 的训练和采样。全部代码约 400 行，CPU 几秒内跑完 5 组 assert 单测。
layout: note
title: "视频基础模型底座：因果 3D VAE、视频 DiT 与 3D RoPE 从零拆解"
description: "From 2D to video foundation models, module by module: causal 3D convolution with a feature cache, a 1+4k streaming causal 3D VAE, 3D patchify, 3D RoPE with a d_t/d_h/d_w split, a video DiT block with adaLN-Zero, QK-Norm, 3D full attention and SwiGLU, and Flow Matching training, all verified with CPU assertions."
---

<style>
.vd-fig{margin:1.4em 0}
.vd-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.vd-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124;stroke:none}
.vd-fig svg .sm{font-size:11px;fill:#667085}
.vd-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:10.5px;fill:#475467}
.vd-fig svg .b{font-weight:600}
.vd-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 视频基础模型底座：因果 3D VAE、视频 DiT 与 3D RoPE 从零拆解

[DiT 篇](/deep-learning/dit/)把图像 latent 切成 patch 送进 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)），[LDM 篇](/deep-learning/latent-diffusion/)用一个 2D VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）把图像压进 latent。这两块积木搬到视频上，需要同时改三个地方：VAE 的卷积要能“沿时间只看过去”并且能流式运行，Transformer 的位置编码要从二维扩成时间、高度、宽度三个轴，注意力 block 要在几万个 token 上稳定地训练。Wan 2.1 [[1]](#ref-1)、Movie Gen [[2]](#ref-2)、CogVideoX [[3]](#ref-3)、Open-Sora [[4]](#ref-4) 的主干都是这套结构，细节略有不同。

本文把这三处逐个写成代码，并用 CPU 上的 `assert` 逐项验证。读完以后，应该能自己写出：一个整段前向和流式前向逐元素相等的 `CausalConv3d`，一个把 `1+4k` 帧压成 `1+k` 个 latent 帧的因果 3D VAE，一个把 `d_head` 拆成三段的 `RoPE3D`，以及一个完整的 `VideoDiTBlock` 和用 Flow Matching（见[Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）训练的 `MiniVideoDiT`。所有代码在 `code/avatar/video_backbone.py`，自包含，不装额外的包，几秒内在 CPU 上跑完。

先把范围说清楚：本文的代码是**最小可验证版本**，通道数只有十几到几十，不是 Wan 的 14B；各处与官方实现的差异会在用到的地方明说，第 9 节集中对照。数字只来自论文和代码里能查到的配置，以及文中能自己算出来的量。

## 参考资料

本文主要参考 Wan 2.1 技术报告 [[1]](#ref-1) 和 Movie Gen [[2]](#ref-2) 的视频 VAE 与 DiT 设计，3D VAE 与 3D 全注意力的另一组做法见 CogVideoX [[3]](#ref-3) 和 Open-Sora [[4]](#ref-4)；位置编码来自 RoPE [[5]](#ref-5)，block 的组件来自 DiT [[6]](#ref-6)、QK-Norm [[7]](#ref-7) 和 SwiGLU [[8]](#ref-8)，训练目标是 Flow Matching [[9]](#ref-9)[[10]](#ref-10)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] Wan 2.1**：Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)，[官方代码](https://github.com/Wan-Video/Wan2.1)。因果 3D VAE（Wan-VAE，4×8×8 压缩、feature cache 流式）、DiT 的 3D RoPE 与 d_head 的拆分方式、QK 归一化、patch 大小都对照这篇和它的代码。
- <a id="ref-2"></a>**[2] Movie Gen**：Adam Polyak et al. *Movie Gen: A Cast of Media Foundation Models*. Meta, 2024. [arXiv:2410.13720](https://arxiv.org/abs/2410.13720)。时序自编码器（TAE）和 Transformer 主干的同构设计。
- <a id="ref-3"></a>**[3] CogVideoX**：Zhuoyi Yang et al. *CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer*. ICLR 2025. [arXiv:2408.06072](https://arxiv.org/abs/2408.06072)。因果 3D VAE 与 3D 全注意力 + 3D RoPE 的另一个公开实现。
- <a id="ref-4"></a>**[4] Open-Sora**：Xiangyu Peng et al. *Open-Sora 2.0: Training a Commercial-Level Video Generation Model in $200k*. 2025. [arXiv:2503.09642](https://arxiv.org/abs/2503.09642)。开源的视频 DiT 训练栈，用来对照 token 数与训练成本。
- <a id="ref-5"></a>**[5] RoPE**：Jianlin Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)。旋转位置编码的原始公式。
- <a id="ref-6"></a>**[6] DiT**：William Peebles, Saining Xie. *Scalable Diffusion Models with Transformers*. ICCV 2023. [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)。adaLN-Zero、patchify。
- <a id="ref-7"></a>**[7] QK-Norm**：Mostafa Dehghani et al. *Scaling Vision Transformers to 22 Billion Parameters*. ICML 2023. [arXiv:2302.05442](https://arxiv.org/abs/2302.05442)。对 Q 和 K 做归一化来稳定大模型训练；SD3 [arXiv:2403.03206](https://arxiv.org/abs/2403.03206) 也用了它。
- <a id="ref-8"></a>**[8] SwiGLU**：Noam Shazeer. *GLU Variants Improve Transformer*. 2020. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)。
- <a id="ref-9"></a>**[9] Flow Matching**：Yaron Lipman et al. *Flow Matching for Generative Modeling*. ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)。
- <a id="ref-10"></a>**[10] Rectified Flow**：Xingchao Liu et al. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023. [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 2D VAE + 2D DiT 为什么不能直接做视频；token 和注意力 FLOPs 手算；总览图 |
| 2 | 符号约定 | $$B, C, T, H, W$$、压缩比、patch、head 维度拆分 |
| 3 | 因果 3D 卷积与帧缓存 | 左填充 $$k_t-1$$；缓存最近 $$k_t-1$$ 帧；整段 == 流式的单测 |
| 4 | 1+4k 因果 3D VAE | 首帧独立成一个 latent 帧；Encoder / Decoder 全部代码；逐块流式解码 |
| 5 | 3D Patchify 与 Unpatchify | `(B,C,T,H,W)` $$\leftrightarrow$$ `(B,N,D)` |
| 6 | 3D RoPE | 44/42/42 拆分；频率表手算；相对位置不变性 |
| 7 | VideoDiTBlock | adaLN-Zero 的 6 个调制参数、QK-Norm、3D 全注意力、SwiGLU |
| 8 | MiniVideoDiT 与 Flow Matching | 端到端数据流、训练一步、Euler 采样、实验图 |
| 9 | 和 Wan 2.1 的差异 | 本文的简化与官方实现的对照 |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **DiT**：patchify、adaLN-Zero、unpatchify。见 [DiT 篇第 4 节](/deep-learning/dit/#4-patchify-与位置编码)和[第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)。
- **潜空间与 VAE**：见 [VAE 篇](/deep-learning/generative-models-1-vae/)和 [LDM 篇第 5 节](/deep-learning/latent-diffusion/#5-第一阶段感知压缩的自编码器)、[第 6 节](/deep-learning/latent-diffusion/#6-压缩倍数-f-怎么选)。
- **Flow Matching**：$$t=0$$ 是数据、$$t=1$$ 是噪声，目标是速度 $$\epsilon - x_0$$。见 [Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)和[第 9.1 节](/deep-learning/flow-matching/#91-logit-normal-时间采样)。
- **RoPE 和 SwiGLU**：见 [Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)和[第 6 节](/deep-learning/gpt2-to-llama/#6-swiglu)。
- **因果视频扩散与实时流式系统**：本文的因果 VAE 为流式生成服务，生成端的因果注意力见[快速视频扩散篇第 6 节](/deep-learning/fast-video-diffusion/#6-因果视频扩散diffusion-forcing-与-causvid)，端到端实时数字人中的视频 VAE 与 DiT 落地见 [Muse 实时数字人篇第 4.1 节](/deep-learning/muse-realtime-avatar/#41-视频-vae把像素压到-latent)与[第 6 节](/deep-learning/muse-realtime-avatar/#6-因果分块kv-cache-与-memory-aware-位置编码)。

## 1. 背景

### 1.1 把图像模型直接套在视频上会怎样

最朴素的做法有两种。第一种：对每一帧独立地用图像 VAE 编码、用图像 DiT 去噪。这样几乎不用改代码，但每一帧都是独立采样的，帧与帧之间没有任何约束，结果就是**时间闪烁**：同一个物体在相邻帧里纹理、颜色、边缘位置各自漂移。图像 VAE 的重建误差在每一帧里又是各不相同的，播放时就是肉眼可见的抖动。

第二种：把视频当成 $$T$$ 张图，沿时间展平后送进图像 DiT。这样 token 数是单张图的 $$T$$ 倍，而自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）的代价和 token 数的**平方**成正比，很快就算不动。视频比图像多出来的不是一个维度的小开销，而是把序列长度整体放大一到两个数量级。

所以视频底座要同时解决两件事：**压缩**（让 token 数降到可以做全注意力的程度，并且压缩过程本身对时间一致）和**建模**（让注意力能同时看到时间、高度、宽度，且位置信息能区分三个轴）。

### 1.2 手算：token 数和注意力 FLOPs

取一段 5 秒、25 fps、$$448 \times 768$$ 的视频，共 $$125 = 1 + 4 \times 31$$ 帧（凑成第 4 节要求的 `1+4k` 形式）。

**像素空间，一个像素一个 token。**

$$N_{\text{pix}} = 125 \times 448 \times 768 = 125 \times 344{,}064 = 43{,}008{,}000$$

**压缩 latent 空间。** 因果 3D VAE 压缩 $$4 \times 8 \times 8$$：时间 $$1 + 4 \times 31 \to 1 + 31 = 32$$ 个 latent 帧，空间 $$448 \times 768 \to 56 \times 96$$。再用 $$1 \times 2 \times 2$$ 的 patch（Wan 的 patch 大小 [[1]](#ref-1)）：

$$N_{\text{lat}} = 32 \times \frac{56}{2} \times \frac{96}{2} = 32 \times 28 \times 48 = 43{,}008$$

token 数正好差 $$43{,}008{,}000 / 43{,}008 = 1000$$ 倍。

**注意力 FLOPs：3D 全注意力 vs 时空分解注意力。** 设 patch 后的 latent 网格为 $$(T_g, H_g, W_g)$$，总 token 数 $$N = T_g H_g W_g$$，隐藏宽度为 $$D$$。一层自注意力里，$$QK^\top$$ 和 $$AV$$ 各是一个 $$N \times N \times D$$ 的矩阵乘，共 $$2 \times 2N^2 D = 4N^2 D$$ FLOPs（一次乘加算 2 FLOPs，忽略 softmax）；若改用“先帧内空间注意力、再逐位置时间注意力”的时空分解注意力（Spatial-Temporal Factorized Attention，原理见[视频生成基础篇第 4.4 节](/deep-learning/video-diffusion-basics/#44-时空分解注意力与全-3d-注意力)），单层注意力 FLOPs 对比如下：

<span id="eq-1"></span>

$$
\begin{aligned}
\mathrm{FLOPs}_{\text{3D-Full}} &= 4 (T_g H_g W_g)^2 D = 4 T_g^2 (H_g W_g)^2 D, \\
\mathrm{FLOPs}_{\text{Factorized}} &= 4 T_g (H_g W_g)^2 D + 4 (H_g W_g) T_g^2 D = 4 T_g H_g W_g (H_g W_g + T_g) D.
\end{aligned} \tag{1}
$$

取 $$D = 1536$$（Wan 2.1 1.3B 的 hidden size），对比像素空间与压缩 latent 空间的 3D 全注意力：

| 空间 | $$N$$ | 单层注意力 FLOPs $$4N^2 D$$ |
|---|---|---|
| 像素空间 | 43,008,000 | $$1.14 \times 10^{19}$$（约 1140 万 TFLOPs） |
| latent + patch | 43,008 | $$1.14 \times 10^{13}$$（约 11.4 TFLOPs） |

$$N$$ 缩小 $$1000$$ 倍，$$N^2$$ 就缩小 $$10^6$$ 倍：单层注意力从几乎不可能，变成现代加速器上以秒计的量级（完整的实时推理算力账见[快速视频扩散篇第 1.1 节](/deep-learning/fast-video-diffusion/#11-为什么实时视频难一笔算力账)，图像侧像素 vs latent 的压缩分析见 [LDM 篇第 3.1 节](/deep-learning/latent-diffusion/#31-算力花在哪了)）。再乘上层数（1.3B 版本是 30 层）和训练步数，压缩仍然是决定能不能训练的第一个因素。作为对照，同一模型 480p（$$480 \times 832$$）、81 帧的设置，latent 为 $$21 \times 60 \times 104$$，patch 后 $$21 \times 30 \times 52 = 32{,}760$$ 个 token，也是同一个量级。

顺带一个观察：在 latent 空间，4.3 万个 token 的 $$N^2$$ 仍有 $$1.8 \times 10^9$$ 项，**FlashAttention（见[高效推理第 4 节](/deep-learning/efficient-inference/#4-flashattention)）类 kernel 是必需的**；这也是为什么视频 DiT 普遍用全注意力而不是把时间和空间拆开：序列长度虽长，但已经在可算的范围内。

### 1.3 解法总览

<figure class="vd-fig">
<svg viewBox="0 0 780 330" role="img" aria-label="2D to 3D video foundation model overview">
<defs><marker id="vdA" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#344054"/></marker></defs>
<g stroke="#344054" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<text x="10" y="22" class="b">图像底座（2D）</text>
<rect x="10" y="32" width="130" height="58" rx="9" fill="#eef2f6"/>
<rect x="168" y="32" width="130" height="58" rx="9" fill="#eef2f6"/>
<rect x="326" y="32" width="130" height="58" rx="9" fill="#eef2f6"/>
<rect x="484" y="32" width="130" height="58" rx="9" fill="#eef2f6"/>
<rect x="642" y="32" width="128" height="58" rx="9" fill="#fde8e8"/>
<path d="M140,61 L166,61" fill="none" marker-end="url(#vdA)"/><path d="M298,61 L324,61" fill="none" marker-end="url(#vdA)"/><path d="M456,61 L482,61" fill="none" marker-end="url(#vdA)"/><path d="M614,61 L640,61" fill="none" marker-end="url(#vdA)"/>
<text x="75" y="55" text-anchor="middle" stroke="none">图像</text><text x="75" y="73" text-anchor="middle" class="mono" stroke="none">(B,3,H,W)</text>
<text x="233" y="55" text-anchor="middle" stroke="none">2D VAE ×8</text><text x="233" y="73" text-anchor="middle" class="mono" stroke="none">逐帧独立</text>
<text x="391" y="55" text-anchor="middle" stroke="none">latent</text><text x="391" y="73" text-anchor="middle" class="mono" stroke="none">(B,C,H/8,W/8)</text>
<text x="549" y="55" text-anchor="middle" stroke="none">2D patchify</text><text x="549" y="73" text-anchor="middle" class="mono" stroke="none">+ 2D 位置编码</text>
<text x="706" y="55" text-anchor="middle" stroke="none">DiT ×L</text><text x="706" y="73" text-anchor="middle" class="mono" stroke="none">逐帧 → 闪烁</text>
<text x="10" y="128" class="b">视频底座（Wan 2.1 / Movie Gen 同构）</text>
<rect x="10" y="138" width="130" height="62" rx="9" fill="#e3f0ff"/>
<rect x="168" y="138" width="130" height="62" rx="9" fill="#e6f6e6"/>
<rect x="326" y="138" width="130" height="62" rx="9" fill="#e6f6e6"/>
<rect x="484" y="138" width="130" height="62" rx="9" fill="#fff4d6"/>
<rect x="642" y="138" width="128" height="62" rx="9" fill="#fff4d6"/>
<path d="M140,169 L166,169" fill="none" marker-end="url(#vdA)"/><path d="M298,169 L324,169" fill="none" marker-end="url(#vdA)"/><path d="M456,169 L482,169" fill="none" marker-end="url(#vdA)"/><path d="M614,169 L640,169" fill="none" marker-end="url(#vdA)"/>
<text x="75" y="162" text-anchor="middle" stroke="none">视频</text><text x="75" y="180" text-anchor="middle" class="mono" stroke="none">(B,3,1+4k,H,W)</text>
<text x="233" y="162" text-anchor="middle" stroke="none">因果 3D VAE</text><text x="233" y="180" text-anchor="middle" class="mono" stroke="none">4×8×8，可流式</text>
<text x="391" y="162" text-anchor="middle" stroke="none">latent</text><text x="391" y="180" text-anchor="middle" class="mono" stroke="none">(B,C,1+k,H/8,W/8)</text>
<text x="549" y="162" text-anchor="middle" stroke="none">3D patchify</text><text x="549" y="180" text-anchor="middle" class="mono" stroke="none">(B,N,D) + RoPE3D</text>
<text x="706" y="162" text-anchor="middle" stroke="none">视频 DiT ×L</text><text x="706" y="180" text-anchor="middle" class="mono" stroke="none">3D 全注意力</text>
<path d="M706,200 C706,238 560,232 470,262" fill="none" stroke-dasharray="5 4" marker-end="url(#vdA)"/>
<text x="680" y="238" class="sm" stroke="none">Flow Matching 的速度 v</text>
<rect x="10" y="252" width="440" height="60" rx="9" fill="#f6f6f6" stroke-dasharray="4 3"/>
<text x="24" y="274" stroke="none">采样：噪声 latent → Euler 积分 → unpatchify →</text>
<text x="24" y="294" stroke="none">VAE 按 latent 块逐块解码，边生成边出帧（第 3、4 节）</text>
<rect x="470" y="252" width="300" height="60" rx="9" fill="#fff"/>
<text x="484" y="274" stroke="none">三个新台阶：① CausalConv3d + cache</text>
<text x="484" y="294" stroke="none">② 1+4k 因果 VAE　③ RoPE3D + 视频 block</text>
</g></svg>
<figcaption>图 1：从 2D 图像底座到视频底座。红框是 2D 做法的问题（逐帧独立导致闪烁）；绿框是时间维上因果的 VAE；黄框是在 3 个轴上同时建模的 Transformer。</figcaption>
</figure>

### 1.4 读完应该知道什么

后面各章按图 1 从左到右展开：第 3、4 节写 VAE，第 5、6、7 节写 DiT 的输入和 block，第 8 节把所有东西接起来，第 9 节对照 Wan 2.1 的真实实现。每个核心模块的最后都有 `assert` 形式的检查，全部汇总在文件末尾的 5 个测试里。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$B, C$$ | batch、通道 | `B`, `C` | |
| $$T, H, W$$ | 视频帧数、高、宽（像素或 latent，看上下文） | `T,H,W` | `(B,C,T,H,W)` |
| $$k$$ | 视频帧数写成 $$T = 1 + 4k$$ | | |
| $$k_t$$ | 卷积核的时间长度 | `kt` | |
| $$z$$ | VAE 的 latent，$$T_{\text{lat}} = 1+k$$，空间 $$/8$$ | `z` | `(B,Cz,1+k,H/8,W/8)` |
| $$(p_t,p_h,p_w)$$ | patch 大小（Wan：$$(1,2,2)$$） | `patch` | |
| $$N$$ | token 数 $$= T_g H_g W_g$$（$$g$$ 表示 patch 后的网格） | `N` | |
| $$D, h, d_h$$ | Transformer 宽度、头数、每头维度 | `dim, heads, dh` | `(B,N,D)` |
| $$d_t, d_h^{\text{rope}}, d_w$$ | 每头维度拆给 t/h/w 的三段 | `d_t,d_h,d_w` | $$d_t + d_h^{\text{rope}} + d_w = d_h$$ |
| $$\omega_i$$ | RoPE 的第 $$i$$ 对频率 | `inv_t/h/w` | |
| $$c$$ | 条件向量（时间步嵌入） | `c` | `(B,D)` |

记号冲突提醒：全站记号里 $$d_h$$ 是每头维度；本节为了避免和“高度”混淆，RoPE 里给高度的那一段写成 $$d_h^{\text{rope}}$$，代码里叫 `d_h`。后文凡是 RoPE 的拆分都带这个上标。

## 3. 因果 3D 卷积与帧缓存

### 3.1 普通 `Conv3d(padding=1)` 为什么不能流式

先看时间维。一个 `Conv3d(k=3, padding=1)`，输出第 $$t$$ 帧用到输入的 $$t-1, t, t+1$$ 三帧：

$$y_t = \sum_{j=-1}^{1} W_j\, x_{t+j}$$

这里 $$x_{t+1}$$ 是**未来帧**。生成式视频要“边生成边解码”，解码第 $$t$$ 帧时，$$t+1$$ 帧根本还不存在。更隐蔽的问题是编码端：如果 Encoder 的卷积会偷看未来，那么给视频**末尾追加几帧，前面已经编码好的 latent 就会变**，没法做长视频的分段编码，也没法保证首帧就是单张图像的编码。

### 3.2 因果卷积：时间只向左 pad $$k_t-1$$

让输出 $$t$$ 只依赖输入 $$\le t$$：

<span id="eq-2"></span>

$$
y_t = \sum_{j=0}^{k_t-1} W_j\, x_{t-j}, \qquad x_{s<0} = 0 \tag{2}
$$

实现上，时间维在**左边**补 $$k_t-1$$ 帧零、右边不补；高度和宽度照旧对称补 $$\lfloor k/2 \rfloor$$。输入 $$T$$ 帧，输出仍是 $$T$$ 帧。下图（图 2）左上是普通卷积的时间窗口，中间是因果卷积，下方是缓存机制。

<figure class="vd-fig">
<svg viewBox="0 0 780 400" role="img" aria-label="Causal conv left padding and streaming cache">
<g stroke="#344054" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<text x="10" y="22" class="b">① 普通 Conv3d(k_t=3, pad=1)：输出第 4 帧用到第 3、4、5 帧</text>
<g fill="#eef2f6">
<rect x="170" y="34" width="40" height="30" rx="5"/><rect x="220" y="34" width="40" height="30" rx="5"/><rect x="270" y="34" width="40" height="30" rx="5"/><rect x="320" y="34" width="40" height="30" rx="5" fill="#fde8e8"/><rect x="370" y="34" width="40" height="30" rx="5"/><rect x="420" y="34" width="40" height="30" rx="5" fill="#ffd0d0"/><rect x="470" y="34" width="40" height="30" rx="5"/><rect x="520" y="34" width="40" height="30" rx="5"/>
</g>
<text x="190" y="54" text-anchor="middle" stroke="none">0</text><text x="240" y="54" text-anchor="middle" stroke="none">1</text><text x="290" y="54" text-anchor="middle" stroke="none">2</text><text x="340" y="54" text-anchor="middle" stroke="none">3</text><text x="390" y="54" text-anchor="middle" stroke="none">4</text><text x="440" y="54" text-anchor="middle" stroke="none">5</text><text x="490" y="54" text-anchor="middle" stroke="none">6</text><text x="540" y="54" text-anchor="middle" stroke="none">7</text>
<path d="M316,70 L316,78 L464,78 L464,70" fill="none" stroke="#d92d20"/>
<text x="580" y="52" stroke="none" fill="#d92d20" style="fill:#d92d20">第 5 帧还没生成 → 偷看未来</text>
<text x="10" y="116" class="b">② CausalConv3d(k_t=3)：时间左补 2 帧零，输出第 4 帧只用第 2、3、4 帧</text>
<g fill="#fff" stroke-dasharray="4 3">
<rect x="70" y="128" width="40" height="30" rx="5"/><rect x="120" y="128" width="40" height="30" rx="5"/>
</g>
<text x="90" y="148" text-anchor="middle" class="sm" stroke="none">0</text><text x="140" y="148" text-anchor="middle" class="sm" stroke="none">0</text>
<g fill="#eef2f6">
<rect x="170" y="128" width="40" height="30" rx="5"/><rect x="220" y="128" width="40" height="30" rx="5"/><rect x="270" y="128" width="40" height="30" rx="5" fill="#e6f6e6"/><rect x="320" y="128" width="40" height="30" rx="5" fill="#e6f6e6"/><rect x="370" y="128" width="40" height="30" rx="5" fill="#bfe8bf"/><rect x="420" y="128" width="40" height="30" rx="5"/><rect x="470" y="128" width="40" height="30" rx="5"/><rect x="520" y="128" width="40" height="30" rx="5"/>
</g>
<text x="190" y="148" text-anchor="middle" stroke="none">0</text><text x="240" y="148" text-anchor="middle" stroke="none">1</text><text x="290" y="148" text-anchor="middle" stroke="none">2</text><text x="340" y="148" text-anchor="middle" stroke="none">3</text><text x="390" y="148" text-anchor="middle" stroke="none">4</text><text x="440" y="148" text-anchor="middle" stroke="none">5</text><text x="490" y="148" text-anchor="middle" stroke="none">6</text><text x="540" y="148" text-anchor="middle" stroke="none">7</text>
<path d="M266,164 L266,172 L414,172 L414,164" fill="none" stroke="#12803c"/>
<text x="580" y="148" stroke="none">只依赖 ≤ t 的帧</text>
<text x="10" y="216" class="b">③ 流式：分两块（A=帧 0–3，B=帧 4–7），缓存最近 k_t-1=2 帧</text>
<g fill="#e3f0ff">
<rect x="170" y="228" width="40" height="30" rx="5"/><rect x="220" y="228" width="40" height="30" rx="5"/><rect x="270" y="228" width="40" height="30" rx="5" fill="#ffe9a8"/><rect x="320" y="228" width="40" height="30" rx="5" fill="#ffe9a8"/>
</g>
<text x="190" y="248" text-anchor="middle" stroke="none">0</text><text x="240" y="248" text-anchor="middle" stroke="none">1</text><text x="290" y="248" text-anchor="middle" stroke="none">2</text><text x="340" y="248" text-anchor="middle" stroke="none">3</text>
<text x="400" y="248" stroke="none">块 A：cache 初始为零 → 输出 0–3，</text>
<text x="400" y="266" stroke="none">cache ← A 的最后 2 帧（2、3）</text>
<path d="M290,262 C290,284 290,290 290,304" fill="none" stroke-dasharray="5 4" marker-end="url(#vdB)"/>
<path d="M340,262 C340,284 340,290 340,304" fill="none" stroke-dasharray="5 4" marker-end="url(#vdB)"/>
<defs><marker id="vdB" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#344054"/></marker></defs>
<g fill="#ffe9a8"><rect x="270" y="308" width="40" height="30" rx="5"/><rect x="320" y="308" width="40" height="30" rx="5"/></g>
<g fill="#e6f6e6"><rect x="370" y="308" width="40" height="30" rx="5"/><rect x="420" y="308" width="40" height="30" rx="5"/><rect x="470" y="308" width="40" height="30" rx="5"/><rect x="520" y="308" width="40" height="30" rx="5"/></g>
<text x="290" y="328" text-anchor="middle" stroke="none">2</text><text x="340" y="328" text-anchor="middle" stroke="none">3</text><text x="390" y="328" text-anchor="middle" stroke="none">4</text><text x="440" y="328" text-anchor="middle" stroke="none">5</text><text x="490" y="328" text-anchor="middle" stroke="none">6</text><text x="540" y="328" text-anchor="middle" stroke="none">7</text>
<text x="80" y="328" stroke="none">块 B：cat([cache, B])</text>
<text x="170" y="368" stroke="none">卷积后只取最后 4 帧输出 → 与整段前向逐元素相同；cache 再更新为（6、7）</text>
<text x="170" y="388" class="sm" stroke="none">缓存里存的是该层的输入帧，每层一份，大小 k_t-1 帧，与视频总长度无关</text>
</g></svg>
<figcaption>图 2：①普通 3D 卷积的窗口含未来帧；②因果卷积在时间轴左侧补零，窗口只含过去；③流式运行时用缓存的最近 $$k_t-1$$ 帧代替左填充，显存与视频总长无关。</figcaption>
</figure>

### 3.3 Feature Cache：把“左填充”换成“缓存”

整段前向时，左边那 $$k_t-1$$ 帧是零。**流式**时，把视频切成块依次送进来，第 $$m$$ 块的左边应该是第 $$m-1$$ 块（以及更早）的**真实输入**，而不是零。于是每个因果卷积层维护一个长度 $$k_t-1$$ 的缓存：

1. 开始时缓存全零（和整段前向的左填充一致）；
2. 来了一块 `x`，先拼成 `cat([cache, x], dim=2)`，再做（时间上不再 pad 的）卷积，输出帧数等于 `x` 的帧数；
3. 把拼接结果的最后 $$k_t-1$$ 帧存回缓存。

因为缓存取的是**拼接之后**的最后 $$k_t-1$$ 帧，所以即使某一块比 $$k_t-1$$ 还短（比如单帧块），缓存也能正确滚动。Wan-VAE 的 `feat_cache` 就是这个机制，每个因果卷积层各有一份缓存 [[1]](#ref-1)。

空间维不需要缓存，每一帧内部对称补零即可。时间 stride 在本文的 `CausalConv3d` 里固定为 1；时间下采样放到第 4 节的 `Down` 里单独处理，这样缓存的逻辑只有一种。

### 3.4 代码：`CausalConv3d`

```python
class CausalConv3d(nn.Module):
    """Conv3d: time padded only on the left (k_t-1 frames), space padded symmetrically.
    stream=True keeps the last k_t-1 input frames in self.cache instead of zero padding."""

    def __init__(self, cin, cout, k=(3, 3, 3), stride=(1, 1, 1)):
        super().__init__()
        assert stride[0] == 1, "temporal stride is handled outside (see Down)"
        self.kt = k[0]
        self.sp_pad = (k[2] // 2, k[2] // 2, k[1] // 2, k[1] // 2)  # (W_l, W_r, H_l, H_r)
        self.conv = nn.Conv3d(cin, cout, k, stride=stride)
        self.cache = None

    def reset(self):
        self.cache = None

    def forward(self, x, stream=False, first=True):  # x: (B, C, T, H, W)
        if self.kt > 1:
            if stream:
                if self.cache is None:  # start of stream == zero left padding
                    self.cache = x.new_zeros(x.shape[0], x.shape[1], self.kt - 1, *x.shape[3:])
                x = torch.cat([self.cache, x], dim=2)  # (B, C, k_t-1+T, H, W)
                self.cache = x[:, :, -(self.kt - 1):]  # keep the newest k_t-1 frames
            else:
                x = F.pad(x, (0, 0, 0, 0, self.kt - 1, 0))  # left-only in time
        return self.conv(F.pad(x, self.sp_pad))
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`__init__`（第 5–11 行）**：断言 `stride[0] == 1` 把时间下采样解耦到 `Down`；`self.sp_pad` 只保留空间四边的对称填充 `(W_l, W_r, H_l, H_r)`，底层 `nn.Conv3d` 自身不设 `padding`，确保时间维的填充完全由 `forward` 控制。
- **`reset`（第 13–14 行）**：在开启一段新视频的流式推理前清空 `self.cache`，避免不同序列之间的历史帧串味。
- **`forward` 流式分支（第 18–22 行）**：当 `self.kt > 1` 且 `stream=True` 时，首块进入前用 `x.new_zeros(..., self.kt - 1, ...)` 初始化零缓存，与[式 (2)](#eq-2) 的 $$x_{s<0}=0$$ 边界条件严格等价；拼接 `torch.cat([self.cache, x], dim=2)` 后再取尾部 `x[:, :, -(self.kt - 1):]` 更新缓存，即使当前块只有 1 帧（短于 $$k_t - 1$$）也能正确滚动。
- **`forward` 整段分支与卷积调用（第 23–25 行）**：`stream=False` 时用 `F.pad(x, (0, 0, 0, 0, self.kt - 1, 0))` 仅在时间轴左侧补 $$k_t - 1$$ 帧零；随后统一补空间边缘并送入同一个 `self.conv`，保证整段与流式在算术上逐元素等价。

</details>

`F.pad` 的参数顺序是从最后一维往前：`(W_left, W_right, H_left, H_right, T_left, T_right)`，所以整段前向里的 `(0,0,0,0,kt-1,0)` 就是“只在时间左边补 $$k_t-1$$”。整段和流式两条路径走**同一个** `self.conv`，区别只在“左边那 $$k_t-1$$ 帧从哪来”：零，还是缓存。

### 3.5 代码检查

```python
def test_causal_conv():
    conv = CausalConv3d(3, 5, (3, 3, 3)).double()
    x = torch.randn(2, 3, 11, 6, 6).double()
    full = conv(x)
    outs = [conv(c, stream=True) for c in x.split([1, 3, 2, 4, 1], dim=2)]  # uneven chunks
    err = (full - torch.cat(outs, 2)).abs().max().item()
    assert torch.allclose(full, torch.cat(outs, 2), atol=1e-5), err
    x2 = x.clone()
    x2[:, :, 7:] += 1.0  # change the future
    assert torch.equal(conv(x2)[:, :, :7], full[:, :, :7])  # past outputs untouched
    plain = nn.Conv3d(3, 5, 3, padding=1).double()
    assert not torch.allclose(plain(x2)[:, :, :7], plain(x)[:, :, :7])  # plain Conv3d peeks at future
    print(f"[1] CausalConv3d full vs streamed max err = {err:.2e}  (past unaffected by future: OK)")
```

三个断言分别证明：整段与不均匀分块（块长 1、3、2、4、1）的流式输出完全一致（`atol=1e-5`，用 `float64` 时实测误差为 0）；改动第 7 帧以后的输入，前 7 帧的输出**逐位不变**；而普通 `Conv3d(padding=1)` 的前 7 帧输出会变，证明它偷看了未来。

## 4. `1+4k` 因果 3D VAE

### 4.1 为什么首帧单独成一个 latent 帧

视频有 $$T = 1 + 4k$$ 帧，latent 有 $$T_{\text{lat}} = 1 + k$$ 帧，时间压缩比是 $$4\times$$（$$k$$ 很大时），分组是：

<span id="eq-3"></span>

$$
T_{\text{lat}} = 1 + \frac{T - 1}{4}, \qquad \underbrace{\{x_0\}}_{z_0}\ \underbrace{\{x_1,\dots,x_4\}}_{z_1}\ \underbrace{\{x_5,\dots,x_8\}}_{z_2}\ \cdots \tag{3}
$$

两个原因：

1. **首帧兼容单张图像。** $$k=0$$ 时，一帧输入对应一个 latent 帧，视频 VAE 退化成图像 VAE，同一个模型可以联合训练图像和视频，图生视频时首帧就是图的编码。如果首帧也和后面一起 4 帧一组，一张图就要复制成 4 帧，浪费且不一致。
2. **其余每 4 帧一组便于流式块解码。** 每个 latent 帧恰好对应 4 个像素帧，解码时来一个 latent 帧就能吐出 4 帧；第一块比较特殊，来 $$j$$ 个 latent 帧吐出 $$1 + 4(j-1)$$ 帧。

Wan-VAE、Movie Gen 的 TAE 和 CogVideoX 的 VAE 都采用首帧特殊处理加因果卷积 [[1]](#ref-1)[[2]](#ref-2)[[3]](#ref-3)。

<details class="callout" markdown="1">
<summary>推导与直觉：为什么 Causal 3D Conv + 首帧单独编码 $$1 + (T-1)/4$$ 能同时实现图文共享 latent 与流式分块解码？</summary>

1. **为什么普通 $$4\times$$ 下采样做不到图文同分布**：若直接用两级对称 stride-2 时间卷积把 $$T \to T/2 \to T/4$$，单张图像（$$T = 1$$）必须复制成 4 帧才能过网络，此时时间卷积看到的是“4 帧零运动静止画面”，其统计分布与真实视频中“连续运动的 4 帧”不同；且若卷积不满足因果性，后续帧会反向污染首帧的隐表示。
2. **$$1 + (T-1)/4$$ 的递推不变性**：把每级时间 $$2\times$$ 下采样定义为“保留首帧、其余两两配对”，即 $$T \mapsto 1 + (T - 1)/2$$。连续应用两次恰好得到[式 (3)](#eq-3)：
   $$
   1 + 4k \;\longrightarrow\; 1 + 2k \;\longrightarrow\; 1 + k = 1 + \frac{T - 1}{4}
   $$
   当 $$k = 0$$（单张图像 $$T = 1$$）时，所有因果卷积[式 (2)](#eq-2) 的左侧均为零填充，时间维卷积核自然退化为 $$j = 0$$ 的纯空间切片；视频 VAE 无需任何分支切换就精确退化为 [LDM 篇第 5 节](/deep-learning/latent-diffusion/#5-第一阶段感知压缩的自编码器)的 2D 图像 VAE，图像与视频首帧严格共享同一套权重与 latent 分布。
3. **恒定显存的流式分块解码**：因果卷积 + 仅跨通道的 `ChannelRMSNorm` 保证了“当前块的输出只依赖当前块与各层保存的最近 $$k_t - 1$$ 帧边界缓存”。解码端首块输入 $$j$$ 个 latent 帧吐出 $$1 + 4(j-1)$$ 帧，此后每到来 $$\Delta T_{\text{lat}}$$ 个 latent 帧固定吐出 $$4\Delta T_{\text{lat}}$$ 帧，峰值激活显存仅与块长 $$O(\Delta T_{\text{lat}})$$ 成正比而与总视频时长 $$T$$ 无关——这也是 [Muse 实时数字人篇第 4.1 节](/deep-learning/muse-realtime-avatar/#41-视频-vae把像素压到-latent)能把视频流无限接下去解码的数学前提。

</details>

<figure class="vd-fig">
<svg viewBox="0 0 780 360" role="img" aria-label="1+4k causal 3D VAE chunk encode decode">
<defs><marker id="vdC" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#344054"/></marker></defs>
<g stroke="#344054" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<text x="10" y="20" class="b">像素帧 T=1+4k（图中 k=3，13 帧）</text>
<rect x="20" y="30" width="22" height="26" rx="4" fill="#cfe5ff"/>
<g fill="#ffe9a8"><rect x="50" y="30" width="22" height="26" rx="4"/><rect x="76" y="30" width="22" height="26" rx="4"/><rect x="102" y="30" width="22" height="26" rx="4"/><rect x="128" y="30" width="22" height="26" rx="4"/></g>
<g fill="#cfeccf"><rect x="158" y="30" width="22" height="26" rx="4"/><rect x="184" y="30" width="22" height="26" rx="4"/><rect x="210" y="30" width="22" height="26" rx="4"/><rect x="236" y="30" width="22" height="26" rx="4"/></g>
<g fill="#f9d3e4"><rect x="266" y="30" width="22" height="26" rx="4"/><rect x="292" y="30" width="22" height="26" rx="4"/><rect x="318" y="30" width="22" height="26" rx="4"/><rect x="344" y="30" width="22" height="26" rx="4"/></g>
<path d="M130,60 L130,92" fill="none" marker-end="url(#vdC)"/>
<text x="140" y="82" class="sm" stroke="none">Encoder：时间 2× 两次，空间 2× 三次</text>
<text x="10" y="112" class="b">latent 帧 T=1+k（4 帧）</text>
<rect x="20" y="122" width="30" height="30" rx="5" fill="#cfe5ff"/><rect x="108" y="122" width="30" height="30" rx="5" fill="#ffe9a8"/><rect x="204" y="122" width="30" height="30" rx="5" fill="#cfeccf"/><rect x="300" y="122" width="30" height="30" rx="5" fill="#f9d3e4"/>
<text x="35" y="142" text-anchor="middle" stroke="none">z0</text><text x="123" y="142" text-anchor="middle" stroke="none">z1</text><text x="219" y="142" text-anchor="middle" stroke="none">z2</text><text x="315" y="142" text-anchor="middle" stroke="none">z3</text>
<path d="M31,58 L35,120" fill="none" stroke-dasharray="3 3"/><path d="M99,58 L123,120" fill="none" stroke-dasharray="3 3"/><path d="M208,58 L219,120" fill="none" stroke-dasharray="3 3"/><path d="M316,58 L315,120" fill="none" stroke-dasharray="3 3"/>
<text x="400" y="50" stroke="none">编码：z0 只依赖帧 0；z_j 依赖帧 ≤ 4j</text>
<text x="400" y="70" stroke="none">→ 末尾追加帧不会改变已有的 latent</text>
<text x="400" y="90" class="sm" stroke="none">首帧 + 4 帧一组：T_lat=1+k 与图像 VAE 兼容</text>
<text x="10" y="186" class="b">流式解码：每个 CausalConv3d 各带一份缓存，逐块喂 latent</text>
<g fill="#fff">
<rect x="20" y="198" width="150" height="46" rx="8"/><rect x="200" y="198" width="150" height="46" rx="8"/><rect x="380" y="198" width="150" height="46" rx="8"/>
</g>
<text x="95" y="218" text-anchor="middle" stroke="none">chunk 0：z0, z1</text><text x="95" y="236" text-anchor="middle" class="mono" stroke="none">→ 5 帧（1+4×1）</text>
<text x="275" y="218" text-anchor="middle" stroke="none">chunk 1：z2</text><text x="275" y="236" text-anchor="middle" class="mono" stroke="none">→ 4 帧</text>
<text x="455" y="218" text-anchor="middle" stroke="none">chunk 2：z3</text><text x="455" y="236" text-anchor="middle" class="mono" stroke="none">→ 4 帧</text>
<path d="M170,221 L198,221" fill="none" marker-end="url(#vdC)"/><path d="M350,221 L378,221" fill="none" marker-end="url(#vdC)"/>
<text x="176" y="212" class="sm" stroke="none">cache</text><text x="356" y="212" class="sm" stroke="none">cache</text>
<text x="560" y="214" stroke="none">首块 first=True：首个 latent 帧</text>
<text x="560" y="232" stroke="none">在时间上采样中不加倍，其余加倍</text>
<text x="10" y="278" class="b">Encoder 的 shape 流程（例：输入 13×32×32，通道在括号里）</text>
<g fill="#eef2f6">
<rect x="10" y="290" width="130" height="50" rx="8"/><rect x="156" y="290" width="130" height="50" rx="8"/><rect x="302" y="290" width="150" height="50" rx="8"/><rect x="468" y="290" width="150" height="50" rx="8"/><rect x="634" y="290" width="136" height="50" rx="8" fill="#e6f6e6"/>
</g>
<text x="75" y="311" text-anchor="middle" class="mono" stroke="none">13×32×32 (3→16)</text><text x="75" y="329" text-anchor="middle" stroke="none">conv_in + Res</text>
<text x="221" y="311" text-anchor="middle" class="mono" stroke="none">13×16×16 (32)</text><text x="221" y="329" text-anchor="middle" stroke="none">Down 空间 2×</text>
<text x="377" y="311" text-anchor="middle" class="mono" stroke="none">7×8×8 (64)</text><text x="377" y="329" text-anchor="middle" stroke="none">Down 时间 2× + 空间 2×</text>
<text x="543" y="311" text-anchor="middle" class="mono" stroke="none">4×4×4 (64)</text><text x="543" y="329" text-anchor="middle" stroke="none">Down 时间 2× + 空间 2×</text>
<text x="702" y="311" text-anchor="middle" class="mono" stroke="none">4×4×4 (2×8)</text><text x="702" y="329" text-anchor="middle" stroke="none">Head → mean, logvar</text>
<path d="M140,315 L154,315" fill="none" marker-end="url(#vdC)"/><path d="M286,315 L300,315" fill="none" marker-end="url(#vdC)"/><path d="M452,315 L466,315" fill="none" marker-end="url(#vdC)"/><path d="M618,315 L632,315" fill="none" marker-end="url(#vdC)"/>
</g></svg>
<figcaption>图 3：`1+4k` 因果 3D VAE。上：像素帧与 latent 帧的分组关系（首帧独立）；中：逐块流式解码，每个因果卷积层各带一份缓存；下：Encoder 里 T×H×W 在各级的变化。</figcaption>
</figure>

### 4.2 结构和 shape

**Encoder**（输入 `(B,3,1+4k,H,W)`）：

- 时间下采样两次，每次 $$T \to 1 + (T-1)/2$$：$$1+4k \to 1+2k \to 1+k$$；
- 空间下采样三次，每次 $$\times 2$$：$$H \to H/8$$；
- 输出 `mean, logvar`，各 `(B, Cz, 1+k, H/8, W/8)`；训练时 $$z = \mu + \sigma\epsilon$$，加 KL（见 [VAE 篇](/deep-learning/generative-models-1-vae/)），本文只关心结构，所以测试里直接用均值。

**时间下采样 `Down`：** 首帧**单独保留**（复制成 2 份拼到通道维以复用同一个 `1×1×1` 卷积），其余 $$T-1$$ 帧两两配对、拼到通道维、再用 `1×1×1` 卷积合并。这样首帧永远不会和第二帧混在一起，因果性也保持：配对之前的所有卷积都是因果的，配对只合并相邻两帧到**较晚**那一帧的位置。

**时间上采样 `Up`：** 因果卷积把通道扩成 $$2C$$，再把多出来的一半通道拆成 2 个时间步，$$T \to 2T$$；全视频第一块的首个 latent 帧**不加倍**（`first=True` 时只取前 $$C$$ 个通道作为 1 帧），这样第一块 $$j$$ 帧吐出 $$1 + 4(j-1)$$ 帧，之后每个 latent 帧吐出 4 帧。

**归一化：** 用只对**通道**归一化的 `ChannelRMSNorm`，而不是 GroupNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）。GroupNorm 的统计量要在时间维上求平均，一旦某一帧的统计量依赖了未来帧，因果性就被破坏，流式也就和整段不等价。Wan-VAE 同样用了通道上的 RMSNorm（见[Llama 篇第 4 节](/deep-learning/gpt2-to-llama/#4-rmsnorm)）[[1]](#ref-1)。

### 4.3 代码：Encoder / Decoder 的构件

```python
class ChannelRMSNorm(nn.Module):
    """Normalise over channels only, so no statistic ever mixes different frames (GroupNorm would)."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.g, self.eps = nn.Parameter(torch.ones(1, c, 1, 1, 1)), eps

    def forward(self, x, stream=False, first=True):
        return x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + self.eps) * self.g
```

```python
class ResBlock3d(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = ChannelRMSNorm(cin), CausalConv3d(cin, cout)
        self.n2, self.c2 = ChannelRMSNorm(cout), CausalConv3d(cout, cout)
        self.skip = CausalConv3d(cin, cout, (1, 1, 1)) if cin != cout else nn.Identity()

    def forward(self, x, stream=False, first=True):
        h = self.c1(F.silu(self.n1(x)), stream)
        h = self.c2(F.silu(self.n2(h)), stream)
        return h + (self.skip(x, stream) if isinstance(self.skip, CausalConv3d) else x)
```

```python
class Down(nn.Module):
    """Spatial 2x (stride-2 conv); optionally temporal 2x on 1+2m frames -> 1+m frames:
    first frame is kept alone (duplicated to fill the 2C input), the rest are merged in pairs."""

    def __init__(self, cin, cout, time):
        super().__init__()
        self.time = time
        if time:
            self.tmix = nn.Conv3d(2 * cin, cin, 1)
        self.sp = CausalConv3d(cin, cout, (1, 3, 3), stride=(1, 2, 2))

    def forward(self, x, stream=False, first=True):
        if self.time:
            B, C, T, H, W = x.shape
            assert (T - 1) % 2 == 0
            head = self.tmix(torch.cat([x[:, :, :1]] * 2, dim=1))  # (B, C, 1, H, W)
            rest = x[:, :, 1:].reshape(B, C, (T - 1) // 2, 2, H, W)  # pair up frames
            rest = rest.permute(0, 1, 3, 2, 4, 5).reshape(B, 2 * C, (T - 1) // 2, H, W)
            x = torch.cat([head, self.tmix(rest)], dim=2)  # (B, C, 1+(T-1)/2, H, W)
        return self.sp(x)
```

```python
class Up(nn.Module):
    """Optional temporal 2x (causal conv -> 2C channels -> 2 frames) then spatial 2x.
    The first frame of the *whole video* is not doubled (first=True); later chunks always are."""

    def __init__(self, cin, cout, time):
        super().__init__()
        self.time = time
        if time:
            self.tconv = CausalConv3d(cin, 2 * cin, (3, 1, 1))
        self.sp = CausalConv3d(cin, cout, (1, 3, 3))

    def forward(self, x, stream=False, first=True):
        if self.time:
            y = self.tconv(x, stream)  # (B, 2C, T, H, W)
            B, C2, T, H, W = y.shape
            C = C2 // 2
            head = y[:, :C, :1] if first else None
            rest = y[:, :, 1:] if first else y
            Tr = rest.shape[2]
            rest = rest.reshape(B, 2, C, Tr, H, W).permute(0, 2, 3, 1, 4, 5).reshape(B, C, 2 * Tr, H, W)
            x = rest if head is None else torch.cat([head, rest], dim=2)
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.sp(x)
```

```python
class Head(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n, self.c = ChannelRMSNorm(cin), CausalConv3d(cin, cout)

    def forward(self, x, stream=False, first=True):
        return self.c(F.silu(self.n(x)), stream)
```

`ResBlock3d` 的两个 `CausalConv3d` 各自带缓存；`Down`、`Up` 的签名统一成 `forward(x, stream, first)`，这样整个 Encoder / Decoder 就是对一个 `ModuleList` 的顺序调用，流式状态通过 `stream` 和 `first` 两个标志传下去。

### 4.4 完整的 `StreamingCausalVAE3D`

```python
class StreamingCausalVAE3D(nn.Module):
    """(B,3,1+4k,H,W) <-> (B,zc,1+k,H/8,W/8). Time 4x = two temporal 2x stages, space 8x = three."""

    def __init__(self, zc=8, ch=(16, 32, 64)):
        super().__init__()
        c0, c1, c2 = ch
        self.enc = nn.ModuleList([
            CausalConv3d(3, c0), ResBlock3d(c0, c0), Down(c0, c1, time=False),
            ResBlock3d(c1, c1), Down(c1, c2, time=True), ResBlock3d(c2, c2),
            Down(c2, c2, time=True), ResBlock3d(c2, c2), Head(c2, 2 * zc)])
        self.dec = nn.ModuleList([
            CausalConv3d(zc, c2), ResBlock3d(c2, c2), Up(c2, c2, time=True),
            ResBlock3d(c2, c1), Up(c1, c1, time=True), ResBlock3d(c1, c0),
            Up(c0, c0, time=False), ResBlock3d(c0, c0), Head(c0, 3)])

    def reset(self):
        for m in self.modules():
            if isinstance(m, CausalConv3d):
                m.reset()

    def encode(self, x):  # x: (B,3,1+4k,H,W) -> mean, logvar: (B,zc,1+k,H/8,W/8)
        assert (x.shape[2] - 1) % 4 == 0
        for m in self.enc:
            x = m(x)
        return x.chunk(2, dim=1)

    def decode(self, z, stream=False, first=True):  # z: (B,zc,T_lat,h,w)
        for m in self.dec:
            z = m(z, stream, first)
        return z  # (B,3, 1+4(T_lat-1) if first else 4*T_lat, H, W)

    @torch.no_grad()
    def decode_stream(self, z_chunks):
        """Feed latent chunks one by one; yields pixel chunks. Chunk 0 may have any length >=1."""
        self.reset()
        for i, zc in enumerate(z_chunks):
            yield self.decode(zc, stream=True, first=(i == 0))
```

- 通道 `(16,32,64)` 只为在 CPU 上跑；Wan-VAE 的 latent 通道数是 16，本文取 8 只为小。
- `decode_stream` 先 `reset()` 清空所有缓存，再对每个 latent 块调用 `decode(..., stream=True, first=(i==0))`。使用时可以边采样边解码：DiT 每生成一个 latent 块就送进来。
- 一个重要的前提是**每个因果卷积的输入在整段与流式下完全一样**。`Up` 里的 `reshape`/`permute` 把通道拆成时间，是逐帧、与其他帧无关的操作；`F.interpolate` 只作用在空间；这三者都不破坏等价性。

### 4.5 代码检查

```python
def test_vae():
    vae = StreamingCausalVAE3D().eval()
    k = 3
    x = torch.randn(1, 3, 1 + 4 * k, 32, 32)
    with torch.no_grad():
        z, _ = vae.encode(x)
        assert z.shape == (1, 8, 1 + k, 4, 4), z.shape  # 1+4k -> 1+k, 8x spatial
        full = vae.decode(z)
        assert full.shape == x.shape, full.shape
        x2 = x.clone()
        x2[:, :, -4:] += 1.0
        z2, _ = vae.encode(x2)
        assert torch.equal(z2[:, :, :k], z[:, :, :k]) and not torch.equal(z2[:, :, k:], z[:, :, k:])
        pieces = list(vae.decode_stream(z.split([2, 1, 1], dim=2)))  # 1+1 latent, then 1, then 1
    assert [p.shape[2] for p in pieces] == [5, 4, 4]
    err = (full - torch.cat(pieces, 2)).abs().max().item()
    assert torch.allclose(full, torch.cat(pieces, 2), atol=1e-5), err
    print(f"[2] VAE {tuple(x.shape)} -> {tuple(z.shape)} -> {tuple(full.shape)}; chunks {[p.shape[2] for p in pieces]}; "
          f"stream-vs-full max err = {err:.2e}")
```

这里检查了四件事：形状 `(1,3,13,32,32) → (1,8,4,4,4) → (1,3,13,32,32)` 对上 `1+4k → 1+k`；Encoder 的**因果性**（改动最后 4 帧，前 `k` 个 latent 帧一字不动）；以 `[2,1,1]` 个 latent 帧分块解码，吐出 `[5,4,4]` 帧，共 13 帧；拼起来与整段解码相等（实测最大误差约 $$2.4\times10^{-7}$$，是 `float32` 的舍入量级）。

## 5. 3D Patchify 与 Unpatchify

latent 是 `(B,C,T,H,W)`，Transformer 吃 `(B,N,D)`。3D patchify（2D 版本见 [DiT 篇第 4.1 节](/deep-learning/dit/#41-patchify)）把每个 $$p_t \times p_h \times p_w$$ 的小立方体展平成一个 token：

<span id="eq-4"></span>

$$
N = \frac{T}{p_t}\cdot\frac{H}{p_h}\cdot\frac{W}{p_w},\qquad \text{token 维度} = C\,p_t p_h p_w \xrightarrow{\ \text{Linear}\ } D \tag{4}
$$

Wan 取 $$(p_t,p_h,p_w) = (1,2,2)$$ [[1]](#ref-1)：时间上不再合并（VAE 已经压了 4 倍），空间上再合并 $$2\times2$$。token 的顺序是 **t 主序**（先遍历时间，再高，再宽），后面 RoPE 的坐标必须和这个顺序严格一致。

```python
def patchify3d(x, p=(1, 2, 2)):  # (B,C,T,H,W) -> (B,N,C*pt*ph*pw), N=(T/pt)(H/ph)(W/pw)
    B, C, T, H, W = x.shape
    pt, ph, pw = p
    x = x.reshape(B, C, T // pt, pt, H // ph, ph, W // pw, pw)
    return x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, -1, C * pt * ph * pw)
```

```python
def unpatchify3d(x, grid, C, p=(1, 2, 2)):  # (B,N,C*pt*ph*pw) -> (B,C,T,H,W)
    (Tg, Hg, Wg), (pt, ph, pw) = grid, p
    x = x.reshape(x.shape[0], Tg, Hg, Wg, C, pt, ph, pw)
    return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(x.shape[0], C, Tg * pt, Hg * ph, Wg * pw)
```

```python
def grid_pos(T, H, W):  # (N,3) integer (t,h,w) coordinates, t-major, same order as patchify3d
    g = torch.stack(torch.meshgrid(torch.arange(T), torch.arange(H), torch.arange(W), indexing="ij"), -1)
    return g.reshape(-1, 3).float()
```

最容易写错的是 `permute`：patchify 把 `(C, T/pt, pt, H/ph, ph, W/pw, pw)` 重排成 `(T/pt, H/ph, W/pw, C, pt, ph, pw)`，前三维成为 token 网格、后四维成为 token 内部的特征；unpatchify 的 `permute(0,4,1,5,2,6,3,7)` 是它的逆。`grid_pos` 用 `meshgrid` 的 `ij` 顺序，展平后的第 $$n$$ 个 token 的 $$(t,h,w)$$ 与 patchify 的第 $$n$$ 个 token 一一对应（第 8.3 节的代码检查里有一条断言专门验证这一点）。

## 6. 3D RoPE（`RoPE3D`）

### 6.1 一维 RoPE 回顾

RoPE [[5]](#ref-5) 把 Q、K 的每两个维度看成一个复数（二维向量），按位置 $$p$$ 旋转角度 $$p\,\omega_i$$：

<span id="eq-5"></span>

$$
R(p\omega_i) = \begin{pmatrix}\cos p\omega_i & -\sin p\omega_i\\ \sin p\omega_i & \cos p\omega_i\end{pmatrix},\qquad \omega_i = \theta^{-2i/d} \tag{5}
$$

注意力 logit 为 $$\langle R(p)q,\ R(p')k\rangle = q^\top R(p)^\top R(p')\,k = q^\top R(p'-p)\,k$$：二维旋转 $$R$$ 是正交的，且 $$R(a)^\top R(b) = R(b-a)$$，所以**只依赖相对位移** $$p'-p$$。细节见 [Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)。

### 6.2 推广到 3D：把 `d_head` 拆成三段

视频 token 的位置是三元组 $$(t,h,w)$$。做法是把每个头的维度 $$d_h$$ 拆成三段 $$d_t + d_h^{\text{rope}} + d_w = d_h$$，**每一段只由一个坐标驱动旋转**：

$$\tilde q = \big[\, R_{d_t}(t)\,q_{[0:d_t)},\ \ R_{d_h^{\text{rope}}}(h)\,q_{[d_t:d_t+d_h^{\text{rope}})},\ \ R_{d_w}(w)\,q_{[\dots)}\,\big]$$

每段内部是普通的一维 RoPE，频率是 $$\omega^{(a)}_i = \theta^{-2i/d_a}$$（$$a \in \{t,h,w\}$$），段与段之间互不干扰。整体就是一个块对角的旋转，仍然是正交矩阵，所以：

<span id="eq-6"></span>

$$
\langle \tilde q(p),\ \tilde k(p')\rangle = q^\top\,\mathrm{diag}\!\big(R_{d_t}(\Delta t),\,R_{d_h^{\text{rope}}}(\Delta h),\,R_{d_w}(\Delta w)\big)\,k,\qquad \Delta = p'-p \tag{6}
$$

**3D 相对位置不变性**：logit 只依赖 $$(\Delta t,\Delta h,\Delta w)$$。

**拆分比例。** Wan 2.1 的 $$d_h = 128$$，拆法是 $$d^{\text{rope}}_h = d_w = 2\lfloor d_h/6\rfloor = 42$$，$$d_t = d_h - 2\cdot 42 = 44$$ [[1]](#ref-1)。每段都是偶数（要成对旋转）。时间轴多分几维，是因为时间可能很长（几十个 latent 帧甚至更多），需要更多频率来区分；空间两个轴对称。对 $$d_h=128$$：时间轴有 22 对频率，高、宽各 21 对。

### 6.3 手算频率表

取 $$\theta = 10^4$$。

- **时间轴** $$d_t=44$$：$$\omega_i = 10^{4\cdot(-2i/44)} = 10^{-4i/22}$$，$$i=0,\dots,21$$。$$\omega_0 = 1$$，$$\omega_1 = 10^{-0.1818} = 0.658$$，$$\omega_2 = 10^{-0.3636} = 0.433$$，……，$$\omega_{21} = 10^{-4\cdot21/22} = 1.52\times10^{-4}$$。
- **高度 / 宽度轴** $$d=42$$：$$\omega_i = 10^{-4i/21}$$，$$i=0,\dots,20$$。$$\omega_1 = 0.645$$，$$\omega_2 = 0.416$$，……，$$\omega_{20} = 1.55\times10^{-4}$$。

最快的一对（$$\omega_0=1$$）每移动一格转 1 弧度，大约 $$2\pi \approx 6.3$$ 格转一圈，用来区分相邻位置；最慢的一对周期是 $$2\pi/\omega_{21} \approx 4.1\times10^4$$ 格，在几十帧范围内几乎是常数，提供长程的粗位置。这和语言模型里 RoPE 的“高频看邻近、低频看全局”是同一回事。

<details class="callout" markdown="1">
<summary>推导与直觉：3D Full Attention $$O((T'H'W')^2)$$ 算力账单与 3D RoPE 频率轴分配直觉</summary>

1. **3D 全注意力的 $$O((T'H'W')^2)$$ 算力账单为何值得付**：把第 1.2 节[式 (1)](#eq-1) 的网格记为 $$(T', H', W')$$，3D 全注意力与时空分解注意力的单层算力之比为
   $$
   \frac{\mathrm{FLOPs}_{\text{3D-Full}}}{\mathrm{FLOPs}_{\text{Factorized}}} = \frac{T' H' W'}{H' W' + T'}
   $$
   代入第 1.2 节的 125 帧 448×768 示例（$$T'=32, H'=28, W'=48, H'W'=1344$$），该比值高达 $$43{,}008 / (1344 + 32) \approx 31.3\times$$——只要空间 token 数 $$H'W' \gg T'$$，全注意力就几乎比分解注意力贵 $$T'$$ 倍（完整推理延迟分析见[快速视频扩散篇第 1.1 节](/deep-learning/fast-video-diffusion/#11-为什么实时视频难一笔算力账)）。但分解注意力里，一个快速移动的物体从 $$(t, h_1, w_1)$$ 跳到 $$(t+1, h_2, w_2)$$ 时，单层内没有直连边，必须经“空间注意力 → 时间注意力”两跳中转；3D 全注意力在任意 $$(\Delta t, \Delta h, \Delta w)$$ 之间都是一跳直达，大幅缓解大幅度运动下的形变与闪烁，而 FlashAttention 把显存从 $$O(N^2)$$ 压回 $$O(N)$$，使这笔 $$O((T'H'W')^2)$$ 算力在现代 GPU 上变得可承受。
2. **为什么 3D RoPE 要按子空间拆轴（44/42/42），而不是展平成 1D RoPE**：若把三维网格直接按一维序列编号 $$n = t H' W' + h W' + w$$ 喂给 1D RoPE（见 [Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)），垂直相邻的两个 patch（$$\Delta h = 1, \Delta w = 0$$）在编号上会隔开 $$W'$$，且不同分辨率下 $$W'$$ 改变会导致位置语义错乱。按[式 (6)](#eq-6) 把 $$d_h$$ 拆成三个正交子空间后，内积精确拆成三轴相对位移的独立加和：
   $$
   \langle \tilde q(p), \tilde k(p') \rangle = q_t^\top R_{d_t}(\Delta t) k_t + q_h^\top R_{d_h^{\text{rope}}}(\Delta h) k_h + q_w^\top R_{d_w}(\Delta w) k_w
   $$
   三轴互不串扰且天然支持变分辨率、变时长。空间高宽对称因此均分 $$d_h^{\text{rope}} = d_w = 2\lfloor d_h / 6 \rfloor = 42$$，剩余维度归给时间轴 $$d_t = 44$$，让时间维多出一对频率（22 对 vs 21 对），在保持高频分辨相邻帧（$$\omega_0 = 1$$）与低频覆盖长程周期（$$2\pi/\omega_{\min} \approx 4.1\times 10^4$$）之间为长视频外推留出更密的频谱刻度。

</details>

### 6.4 代码：`RoPE3D`

```python
class RoPE3D(nn.Module):
    """Split d_head into d_t + d_h + d_w (Wan 2.1, d_head=128: 44/42/42); rotate pairs inside each
    segment by (coordinate * theta^(-2i/d_axis))."""

    def __init__(self, d_head, theta=10000.0):
        super().__init__()
        self.d_h = self.d_w = 2 * (d_head // 6)
        self.d_t = d_head - self.d_h - self.d_w
        for name, d in (("t", self.d_t), ("h", self.d_h), ("w", self.d_w)):
            self.register_buffer(f"inv_{name}", 1.0 / theta ** (torch.arange(0, d, 2).double() / d), persistent=False)

    def angles(self, pos):  # pos (N,3) -> (N, d_head/2)
        p = pos.double()
        return torch.cat([p[:, :1] * self.inv_t, p[:, 1:2] * self.inv_h, p[:, 2:] * self.inv_w], -1)

    def forward(self, x, pos):  # x (B,heads,N,d_head), pos (N,3)
        ang = self.angles(pos)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)  # (N, d/2)
        x1, x2 = x[..., 0::2], x[..., 1::2]  # (B,heads,N,d/2) each
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`__init__`（第 5–10 行）**：用 `2 * (d_head // 6)` 把空间两轴对齐到偶数（$$d_h = 128$$ 时为 42/42），余数全分给时间轴 `d_t`（44）；按[式 (5)](#eq-5) 为三轴分别预计算逆频率表 `inv_t/h/w`，并以 `float64` 注册为非持久化 buffer，避免长序列坐标放大时三角函数相位精度漂移。
- **`angles`（第 12–14 行）**：把 `(N, 3)` 坐标拆成三列，分别与 `(d_t/2,)`、`(d_h/2,)`、`(d_w/2,)` 广播相乘后拼成 `(N, d_head/2)` 的角度表；前 22 对只受 $$t$$ 驱动，中间 21 对只受 $$h$$ 驱动，最后 21 对只受 $$w$$ 驱动。
- **`forward`（第 16–20 行）**：先在 `float64` 下求 `cos`/`sin` 再转回 `x.dtype`；用切片 `x[..., 0::2]` 与 `x[..., 1::2]` 取出相邻维度对，按二维旋转矩阵 `x1 * cos - x2 * sin`、`x1 * sin + x2 * cos` 旋转后 `stack(..., -1).flatten(-2)` 交错还原为 `(B, heads, N, d_head)`，实现[式 (6)](#eq-6) 的块对角正交旋转。

</details>

### 6.5 代码检查：3D 相对位置不变性

```python
def test_rope3d():
    rope = RoPE3D(128)
    assert (rope.d_t, rope.d_h, rope.d_w) == (44, 42, 42)
    q, k = torch.randn(1, 1, 1, 128).double(), torch.randn(1, 1, 1, 128).double()
    P = lambda p: torch.tensor([p], dtype=torch.float64)
    dot = lambda pq, pk: (rope(q, P(pq)) * rope(k, P(pk))).sum().item()
    base = dot([2.0, 3.0, 5.0], [4.0, 7.0, 1.0])  # delta = (2, 4, -4)
    worst = 0.0
    for _ in range(20):
        s = torch.randn(3).mul(30).tolist()  # arbitrary shift, even non-integer
        a = [2.0 + s[0], 3.0 + s[1], 5.0 + s[2]]
        b = [4.0 + s[0], 7.0 + s[1], 1.0 + s[2]]
        worst = max(worst, abs(dot(a, b) - base))
    assert worst < 1e-8, worst
    assert abs(dot([0, 0, 0], [1, 0, 0]) - dot([0, 0, 0], [0, 1, 0])) > 1e-6  # axes are distinct
    print(f"[3] RoPE3D split {rope.d_t}/{rope.d_h}/{rope.d_w}; relative-shift invariance max dev = {worst:.2e}")
```

固定一对 $$q,k$$，把它们放在 $$(2,3,5)$$ 和 $$(4,7,1)$$，位移是 $$(\Delta t,\Delta h,\Delta w) = (2,4,-4)$$。然后给两者同时加 20 个随机的任意平移（连非整数都有），点积与基准的最大偏差约 $$10^{-14}$$（`float64`）。同时断言沿 t 和沿 h 偏移 1 格给出**不同**的点积，说明三个轴确实在用各自的频率段，而不是同一套。

图 4 画出 128 维如何拆分，以及 `VideoDiTBlock` 的内部数据流。

<figure class="vd-fig">
<svg viewBox="0 0 780 420" role="img" aria-label="RoPE3D split and VideoDiTBlock data flow">
<defs><marker id="vdD" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#344054"/></marker></defs>
<g stroke="#344054" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<text x="10" y="20" class="b">RoPE3D：每头 d_head=128 拆成三段（Wan 2.1）</text>
<rect x="40" y="32" width="241" height="38" rx="6" fill="#fde0dc"/><rect x="281" y="32" width="230" height="38" rx="6" fill="#dbeafe"/><rect x="511" y="32" width="230" height="38" rx="6" fill="#dcfce7"/>
<text x="160" y="52" text-anchor="middle" stroke="none">d_t = 44（22 对）← 坐标 t</text><text x="160" y="66" text-anchor="middle" class="sm" stroke="none">ω_i = 10000^(-2i/44)</text>
<text x="396" y="52" text-anchor="middle" stroke="none">d_h = 42（21 对）← 坐标 h</text><text x="396" y="66" text-anchor="middle" class="sm" stroke="none">ω_i = 10000^(-2i/42)</text>
<text x="626" y="52" text-anchor="middle" stroke="none">d_w = 42（21 对）← 坐标 w</text><text x="626" y="66" text-anchor="middle" class="sm" stroke="none">ω_i = 10000^(-2i/42)</text>
<text x="40" y="92" class="sm" stroke="none">每段内部：相邻两维一对，按“坐标 × ω_i”旋转；段间互不影响 → logit 只依赖 (Δt, Δh, Δw)</text>
<text x="10" y="128" class="b">VideoDiTBlock：x (B,N,D)，条件 c (B,D)</text>
<rect x="10" y="144" width="150" height="46" rx="8" fill="#fff4d6"/>
<text x="85" y="164" text-anchor="middle" stroke="none">c → SiLU → Linear(D,6D)</text><text x="85" y="182" text-anchor="middle" class="mono" stroke="none">shift1 scale1 gate1 / shift2 scale2 gate2</text>
<g fill="#eef2f6">
<rect x="190" y="144" width="110" height="46" rx="8"/><rect x="316" y="144" width="110" height="46" rx="8"/><rect x="442" y="144" width="120" height="46" rx="8" fill="#e6f6e6"/><rect x="578" y="144" width="90" height="46" rx="8"/><rect x="684" y="144" width="86" height="46" rx="8" fill="#fde8e8"/>
</g>
<text x="245" y="164" text-anchor="middle" stroke="none">LN·(1+scale1)</text><text x="245" y="182" text-anchor="middle" class="mono" stroke="none">+shift1</text>
<text x="371" y="164" text-anchor="middle" stroke="none">qkv Linear</text><text x="371" y="182" text-anchor="middle" class="mono" stroke="none">(B,h,N,dh)×3</text>
<text x="502" y="164" text-anchor="middle" stroke="none">QK-Norm</text><text x="502" y="182" text-anchor="middle" class="mono" stroke="none">→ RoPE3D(q,k)</text>
<text x="623" y="164" text-anchor="middle" stroke="none">SDPA</text><text x="623" y="182" text-anchor="middle" class="mono" stroke="none">N×N 全注意力</text>
<text x="727" y="164" text-anchor="middle" stroke="none">proj</text><text x="727" y="182" text-anchor="middle" class="mono" stroke="none">× gate1</text>
<path d="M160,167 L188,167" fill="none" stroke-dasharray="4 3" marker-end="url(#vdD)"/>
<path d="M300,167 L314,167" fill="none" marker-end="url(#vdD)"/><path d="M426,167 L440,167" fill="none" marker-end="url(#vdD)"/><path d="M562,167 L576,167" fill="none" marker-end="url(#vdD)"/><path d="M668,167 L682,167" fill="none" marker-end="url(#vdD)"/>
<path d="M727,190 C727,220 727,226 700,236" fill="none" marker-end="url(#vdD)"/>
<text x="560" y="224" class="sm" stroke="none">x ← x + gate1·Attn(…)（残差）</text>
<g fill="#eef2f6">
<rect x="460" y="238" width="130" height="46" rx="8"/><rect x="316" y="238" width="130" height="46" rx="8" fill="#fde8e8"/><rect x="170" y="238" width="130" height="46" rx="8"/>
</g>
<text x="525" y="258" text-anchor="middle" stroke="none">LN·(1+scale2)</text><text x="525" y="276" text-anchor="middle" class="mono" stroke="none">+shift2</text>
<text x="381" y="258" text-anchor="middle" stroke="none">SwiGLU FFN</text><text x="381" y="276" text-anchor="middle" class="mono" stroke="none">silu(w1 h)·(w3 h)→w2</text>
<text x="235" y="258" text-anchor="middle" stroke="none">× gate2 → +x</text><text x="235" y="276" text-anchor="middle" class="mono" stroke="none">输出 (B,N,D)</text>
<path d="M700,260 L592,260" fill="none" marker-end="url(#vdD)"/><path d="M460,261 L448,261" fill="none" marker-end="url(#vdD)"/><path d="M316,261 L302,261" fill="none" marker-end="url(#vdD)"/>
<rect x="10" y="316" width="760" height="86" rx="10" fill="#f9fafb" stroke-dasharray="4 3"/>
<text x="26" y="340" stroke="none">adaLN-Zero：mod 层零初始化 → 6 个参数初始全 0 → gate=0，两个残差支路初始都不输出，block 起初是恒等映射。</text>
<text x="26" y="362" stroke="none">QK-Norm：对每个头的 q、k 先做 RMSNorm 再旋转，限制 logit 的幅度，避免长序列上的注意力“尖峰”和 bf16 溢出。</text>
<text x="26" y="384" stroke="none">RoPE 只作用在 q、k，不作用在 v；所以位置信息只改变“谁关注谁”，不改变被聚合的内容。</text>
</g></svg>
<figcaption>图 4：上，`RoPE3D` 把每头 128 维按 44/42/42 拆给 t/h/w；下，`VideoDiTBlock` 的数据流：6 个调制参数控制两个残差支路，q 和 k 先 QK-Norm 再旋转，注意力是整个 $$N$$ 个 token 的全注意力。</figcaption>
</figure>

## 7. `VideoDiTBlock`

### 7.1 adaLN-Zero：6 个调制参数

和 [DiT 篇第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)相同：条件向量 $$c$$ 经 `SiLU + Linear(D, 6D)` 得到 6 个 `(B,D)` 向量，每个 block 内：

<span id="eq-7"></span>

$$
\begin{aligned}
x &\leftarrow x + \gamma_1 \odot \mathrm{Attn}\big(\mathrm{LN}(x)\odot(1+\alpha_1) + \beta_1\big)\\
x &\leftarrow x + \gamma_2 \odot \mathrm{FFN}\big(\mathrm{LN}(x)\odot(1+\alpha_2) + \beta_2\big)
\end{aligned} \tag{7}
$$

其中 $$(\beta_1,\alpha_1,\gamma_1,\beta_2,\alpha_2,\gamma_2)$$ 分别是 shift、scale、gate，这就是 “6 个调制参数”。线性层零初始化（见[神经网络基础第 3.1.2 节](/deep-learning/nn-basics/#312-零初始化让新模块从什么都不做开始)），所以训练开始时 $$\gamma=0$$，两条支路都不输出，每个 block 是恒等映射，大深度也能稳定起步。

### 7.2 QK-Norm：为什么视频 DiT 普遍要加

注意力 logit 是 $$q^\top k/\sqrt{d_h}$$，由 Cauchy–Schwarz 有 $$\lvert q^\top k \rvert \le \lVert q \rVert \lVert k \rVert$$。如果 $$q,k$$ 的范数在训练中不断增大，logit 就可以很大，softmax（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）趋向 one-hot（注意力熵坍缩），梯度几乎为 0 或出现数值溢出；视频 DiT 序列长（几万 token）、训练用 bf16（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)），更容易触发。QK-Norm 在做点积之前对每个头的 $$q$$ 和 $$k$$ 做 RMSNorm，范数被可学习的权重 $$w_q,w_k$$ 限制住，logit 的上界由这两组权重而不是由线性层输出的范数决定，训练更稳定 [[7]](#ref-7)。Wan 2.1 和 SD3 都用了 QK 归一化 [[1]](#ref-1)。

本文对**每个头**做 RMSNorm（维度 `d_head`）；Wan 的实现对整个 `D` 维 q、k 做 RMSNorm，两者作用相同，细节见第 9 节。QK-Norm 必须在 RoPE **之前**：旋转不改变范数，先归一化再旋转与先旋转再归一化等价，写成前者更直观。

### 7.3 3D 全注意力

所有 $$N = T_g H_g W_g$$ 个 token 一起做注意力，没有时间和空间的拆分，也没有掩码（整段视频一次去噪；若要像流式数字人那样逐块自回归生成，则需要把双向掩码换成块级因果掩码与 KV Cache，见[快速视频扩散篇第 6 节](/deep-learning/fast-video-diffusion/#6-因果视频扩散diffusion-forcing-与-causvid)及 [Muse 实时数字人篇第 4.4 节](/deep-learning/muse-realtime-avatar/#44-dit-block)）。时间、空间的区别只通过 `RoPE3D` 体现。为什么不用“空间注意力 + 时间注意力”交替？因为全注意力能一步直接建立任意两个时空位置之间的联系（运动的大范围对应），CogVideoX 的论文报告 3D 全注意力的运动一致性更好 [[3]](#ref-3)；代价是第 1.2 节算过的 $$N^2$$，所以必须用 FlashAttention 类 kernel，`F.scaled_dot_product_attention` 在 GPU 上会自动选用。

### 7.4 SwiGLU FFN

<span id="eq-8"></span>

$$
\mathrm{FFN}(x) = W_2\big(\mathrm{SiLU}(W_1 x)\odot W_3 x\big) \tag{8}
$$

隐层宽度取 $$\tfrac{8}{3}D$$ 使参数量与普通 $$4D$$ 的 GELU（见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)）MLP 相当 [[8]](#ref-8)（完整推导见 [Llama 篇第 6 节](/deep-learning/gpt2-to-llama/#6-swiglu)）。

### 7.5 代码

```python
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w
```

```python
class VideoDiTBlock(nn.Module):
    def __init__(self, dim, heads, rope, mlp_ratio=8 / 3):
        super().__init__()
        self.h, self.dh, self.rope = heads, dim // heads, rope
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)  # QK-Norm, per head
        hid = int(dim * mlp_ratio)
        self.w1, self.w3, self.w2 = nn.Linear(dim, hid), nn.Linear(dim, hid), nn.Linear(hid, dim)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))  # shift/scale/gate x 2
        nn.init.zeros_(self.mod[1].weight), nn.init.zeros_(self.mod[1].bias)  # adaLN-Zero

    def forward(self, x, c, pos):  # x (B,N,D), c (B,D), pos (N,3)
        B, N, D = x.shape
        s1, c1, g1, s2, c2, g2 = [m[:, None] for m in self.mod(c).chunk(6, -1)]  # (B,1,D)
        h = self.n1(x) * (1 + c1) + s1
        q, k, v = self.qkv(h).reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)  # (B,h,N,dh)
        q, k = self.rope(self.qn(q), pos), self.rope(self.kn(k), pos)
        o = F.scaled_dot_product_attention(q, k, v)  # full 3D attention, no mask
        x = x + g1 * self.proj(o.transpose(1, 2).reshape(B, N, D))
        h = self.n2(x) * (1 + c2) + s2
        return x + g2 * self.w2(F.silu(self.w1(h)) * self.w3(h))  # SwiGLU
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`__init__`（第 2–12 行）**：两处 `LayerNorm` 均设 `elementwise_affine=False`，把仿射缩放和平移完全交给 `self.mod`；`self.qn, self.kn` 是作用在每头 `d_head` 维上的 `RMSNorm`；`self.mod[1]` 权重和偏置零初始化，确保训练起点满足 adaLN-Zero（见 [DiT 篇第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)）。
- **adaLN 调制与 `qkv` 拆分（第 15–18 行）**：`self.mod(c).chunk(6, -1)` 产出 6 个 `(B, D)` 调制向量，经 `m[:, None]` 扩成 `(B, 1, D)` 以便沿 token 维 $$N$$ 广播；`qkv` 线性投影经 `reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)` 解包为 `(B, h, N, dh)` 的 `q, k, v`。
- **QK-Norm → RoPE3D → 3D 全注意力（第 19–21 行）**：先对 `q, k` 做每头 RMSNorm 限制范数，再施加 `RoPE3D` 注入 $$(t, h, w)$$ 相对位置（`v` 不旋转）；调用 `F.scaled_dot_product_attention` 执行无掩码全注意力（GPU 上自动调度 FlashAttention），输出拼回 `(B, N, D)` 后按[式 (7)](#eq-7) 乘门控 `g1` 加残差。
- **SwiGLU FFN 支路（第 22–23 行）**：经第二组调制 `(s2, c2)` 后按[式 (8)](#eq-8) 计算 `w2(silu(w1(h)) * w3(h))`，再乘门控 `g2` 加回残差流。

</details>

注意每个调制张量取 `m[:, None]` 变成 `(B,1,D)`，才能与 `x (B,N,D)` 广播；`self.qkv(h).reshape(B,N,3,heads,dh).permute(2,0,3,1,4)` 得到 `(3,B,heads,N,dh)`，解包后 q、k、v 各是 `(B,heads,N,dh)`，正好是 `RoPE3D.forward` 和 SDPA 想要的形状。

## 8. `MiniVideoDiT` 与 Flow Matching

### 8.1 端到端数据流

latent `x: (B,C,T,H,W)` 与时间步 `t: (B,)`：

1. `patchify3d` → `(B,N,C·pt·ph·pw)`，`embed` 线性层 → `(B,N,D)`；
2. 时间步 $$t\times1000$$ 做正弦嵌入 `(B,D)`，过两层 MLP 得到 $$c$$ `(B,D)`；
3. `grid_pos` 给出 `(N,3)` 坐标，经过 $$L$$ 个 `VideoDiTBlock`，shape 始终是 `(B,N,D)`；
4. 最后一层：LN + adaLN（shift、scale）+ 线性层 `(B,N,C·p)`，**零初始化**，所以初始输出恒为 0；
5. `unpatchify3d` → `(B,C,T,H,W)`，预测的是速度场 $$v$$。

```python
def timestep_embedding(t, dim, max_period=10000.0):  # t (B,) -> (B,dim)
    half = dim // 2
    f = torch.exp(-torch.log(torch.tensor(max_period)) * torch.arange(half) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.cos(), a.sin()], -1)
```

```python
class MiniVideoDiT(nn.Module):
    def __init__(self, in_ch=8, dim=128, depth=2, heads=4, patch=(1, 2, 2)):
        super().__init__()
        self.in_ch, self.patch, self.dim = in_ch, patch, dim
        self.embed = nn.Linear(in_ch * patch[0] * patch[1] * patch[2], dim)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.rope = RoPE3D(dim // heads)
        self.blocks = nn.ModuleList([VideoDiTBlock(dim, heads, self.rope) for _ in range(depth)])
        self.fn = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.fmod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, in_ch * patch[0] * patch[1] * patch[2])
        for l in (self.fmod[1], self.out):
            nn.init.zeros_(l.weight), nn.init.zeros_(l.bias)

    def forward(self, x, t):  # x (B,C,T,H,W) latent, t (B,) in [0,1]
        B, C, T, H, W = x.shape
        grid = (T // self.patch[0], H // self.patch[1], W // self.patch[2])
        pos = grid_pos(*grid)  # (N,3)
        h = self.embed(patchify3d(x, self.patch))  # (B,N,D)
        c = self.t_mlp(timestep_embedding(t * 1000, self.dim))  # (B,D)
        for blk in self.blocks:
            h = blk(h, c, pos)
        s, sc = self.fmod(c).chunk(2, -1)
        h = self.out(self.fn(h) * (1 + sc[:, None]) + s[:, None])  # (B,N,C*p)
        return unpatchify3d(h, grid, C, self.patch)  # (B,C,T,H,W)
```

### 8.2 Flow Matching：一步训练和 Euler 采样

沿用全站约定：$$t=0$$ 是数据，$$t=1$$ 是噪声：

<span id="eq-9"></span>

$$
x_t = (1-t)\,x_0 + t\,\epsilon,\qquad v^\star = \epsilon - x_0,\qquad \mathcal L = \mathbb E\,\big\lVert v_\theta(x_t,t) - (\epsilon - x_0)\big\rVert^2 \tag{9}
$$

采样是从 $$t=1$$ 到 $$t=0$$ 积分 $$\mathrm d x/\mathrm d t = v_\theta$$，Euler 一步为 $$x \leftarrow x - v_\theta(x,t)\,\Delta t$$。这里 $$x_0$$ 是 VAE 的 latent `(B,C,T,H,W)`，对视频而言除了时间维变长，训练目标与图像完全相同（见 [Flow Matching 篇第 5.1 节](/deep-learning/flow-matching/#51-直线路径)与[第 7.3 节](/deep-learning/flow-matching/#73-采样eulerheun-和-cfg)）。

```python
def flow_matching_loss(model, x0):  # t=0 data, t=1 noise: x_t=(1-t)x0+t*eps, target v=eps-x0
    t = torch.rand(x0.shape[0])
    eps = torch.randn_like(x0)
    xt = (1 - t.view(-1, 1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1, 1) * eps
    return F.mse_loss(model(xt, t), eps - x0)
```

```python
def sample(model, shape, steps=8):  # Euler from t=1 (noise) to t=0 (data)
    x = torch.randn(shape)
    for i in range(steps):
        t = torch.full((shape[0],), 1 - i / steps)
        x = x - model(x, t) / steps
    return x
```

### 8.3 代码检查

```python
def test_dit():
    xi = torch.arange(1 * 1 * 3 * 4 * 6).float().reshape(1, 1, 3, 4, 6)  # patchify round trip + token order
    tok = patchify3d(xi)
    assert torch.equal(unpatchify3d(tok, (3, 2, 3), 1), xi)
    pos = grid_pos(3, 2, 3)
    for n in (0, 7, 17):
        t_, h_, w_ = [int(v) for v in pos[n]]
        assert tok[0, n, 0] == xi[0, 0, t_, 2 * h_, 2 * w_]
    model = MiniVideoDiT()
    x0 = torch.randn(2, 8, 4, 8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = None
    for step in range(40):
        loss = flow_matching_loss(model, x0)
        opt.zero_grad(), loss.backward()
        if step == 5:  # after zero-init gates opened up every parameter must get a gradient
            for n, p in model.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), n
            assert all(p.grad.abs().sum() > 0 for p in model.blocks[0].qkv.parameters())
        opt.step()
        first = first or loss.item()
    y = model(x0, torch.rand(2))
    assert y.shape == x0.shape
    xs = sample(model, (1, 8, 4, 8, 8))
    assert xs.shape == (1, 8, 4, 8, 8) and torch.isfinite(xs).all()
    print(f"[4] MiniVideoDiT params={sum(p.numel() for p in model.parameters())/1e6:.2f}M, "
          f"FM loss {first:.3f} -> {loss.item():.3f}, grads finite, sample {tuple(xs.shape)}")
```

要点：

- 零初始化下，一次反传后 `qkv` 的梯度仍是 0（`gate=0` 挡住了），所以在**第 5 步**才检查“所有参数都有梯度、且有限、`qkv` 的梯度非零”，这正是 adaLN-Zero 的行为：先让调制层学起来，门打开后其他层才被训练。
- patchify / unpatchify 往返无损，且第 $$n$$ 个 token 的内容和 `grid_pos` 的第 $$n$$ 个坐标一致（RoPE 不会悄悄错位）；输出形状与输入相同；`sample` 得到有限值。
- 40 步 AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)）在一个固定 batch 上，Flow Matching 损失从约 2.02 降到约 1.89（具体值随种子略有变化）。它只是证明链路是通的，不是生成质量的实验；模型只有约 0.67M 参数，不会学到真实视频。

### 8.4 一张图：时间感受野和 RoPE3D

`make_figure` 输出了 `assets/video-dit-vae/causal_conv_and_rope3d.png`：

<figure>
<img src="/deep-learning/assets/video-dit-vae/causal_conv_and_rope3d.png" alt="Temporal receptive field of plain Conv3d vs CausalConv3d, RoPE3D logit decay on t/h/w axes and frequency tables" style="max-width:100%">
<figcaption>图 5：上排是用自动求导实测的时间感受野矩阵（行是输出帧，列是输入帧；蓝色表示依赖）：普通 `Conv3d` 的矩阵是一条三对角带，比因果卷积多出上对角线那一格，也就是偷看了未来；`CausalConv3d` 只有下三角。左下是 $$q=k=\mathbf 1$$ 时 `RoPE3D` 的归一化 logit 随单轴偏移的变化，三个轴都随偏移增大而下降并出现振荡；右下是时间轴（44 维）和高度轴（42 维）的频率表，纵轴为对数坐标，频率按等比数列下降。</figcaption>
</figure>

左下的曲线需要谨慎读：$$q=k=\mathbf 1$$ 是一个特例，它只说明 logit 在单轴上随偏移衰减，并不代表真实模型的注意力分布；高度和宽度两条线重合是因为这两段的 $$d$$ 和频率表完全一样，而时间那条略有不同是因为它是 44 维、频率稍高。

## 9. 和 Wan 2.1 的差异

本文的代码是最小版本。与 Wan 2.1 官方实现相比，需要知道这些差异 [[1]](#ref-1)：

| 模块 | 本文 | Wan 2.1 |
|---|---|---|
| VAE 时间下采样 | 首帧复制到通道维 + 帧对合并（`1×1×1` 卷积） | 带 stride 的因果时间卷积，并有专门的首块处理，也用 feature cache 流式 |
| VAE 缓存 | 每个 `CausalConv3d` 缓存 $$k_t-1$$ 帧 | 同样的 `feat_cache`，按块逐层传递 |
| latent 通道 / 压缩比 | 8 / 4×8×8 | 16 / 4×8×8 |
| 归一化 | 通道 RMSNorm | 通道 RMSNorm |
| patch 大小 | $$(1,2,2)$$ | $$(1,2,2)$$ |
| RoPE 拆分 | $$d_h=128$$ 时 44/42/42，$$\theta=10^4$$ | 同 |
| QK-Norm | 每头 RMSNorm | 对整个 `D` 维的 q、k 做 RMSNorm |
| 调制参数 | 每个 block 自己一份 `Linear(D,6D)` | 技术报告里说明时间嵌入投影在各 block 间共享、每个 block 只有各自的可学习偏置，以降低参数量 |
| 条件 | 只有时间步 | 另有对文本（umT5）的 cross-attention |

此外，Movie Gen 的 TAE 是 $$8\times8\times8$$ 压缩 [[2]](#ref-2)，CogVideoX 的 VAE 同样是 $$4\times8\times8$$ 压缩 [[3]](#ref-3)；压缩得越狠，DiT 上的 token 越少，但重建的细节上限越低，这是视频底座里最重要的权衡之一（图像侧压缩倍数的系统对比见 [LDM 篇第 6 节](/deep-learning/latent-diffusion/#6-压缩倍数-f-怎么选)）。

## 10. 总结

| 问题 | 2D 做法的缺陷 | 本文的解法 | 验证 |
|---|---|---|---|
| 时间闪烁 | 逐帧独立编码、去噪 | 因果 3D VAE + 3D 全注意力 | 因果性断言 |
| token 爆炸 | 像素 4300 万 / 逐帧 | 4×8×8 压缩 + $$1\times2\times2$$ patch，4.3 万 token，注意力 FLOPs 小 $$10^6$$ 倍 | 手算 |
| 不能流式 | Conv3d 偷看未来 | 左填充 $$k_t-1$$ + 缓存 | 整段 == 流式（$$<10^{-5}$$） |
| 首帧兼容图像 | 4 帧一组 | `1+4k → 1+k` | 形状断言 |
| 位置编码 | 1D / 2D | `RoPE3D`，44/42/42 | 3D 相对不变性 |
| 训练稳定 | 长序列 logit 爆炸 | QK-Norm + adaLN-Zero | 梯度有限 |

4 组 `assert` 测试和 1 张对比图都在 `video_backbone.py` 的最后，一次运行全部通过。

## 11. 自检

1. 为什么 `CausalConv3d` 在时间维只向左 pad $$k_t-1$$，而空间维对称 pad？
2. 流式缓存为什么取“拼接之后的最后 $$k_t-1$$ 帧”，而不是“上一块的最后 $$k_t-1$$ 帧”？
3. 为什么 VAE 里用通道 RMSNorm 而不用 GroupNorm？
4. $$T=1+4k$$ 的首帧为什么单独成一个 latent 帧？第一块解码 $$j$$ 个 latent 帧会得到几帧？
5. 手算：$$125$$ 帧 $$448\times768$$，$$4\times8\times8$$ 压缩加 $$1\times2\times2$$ patch，token 数是多少？注意力 FLOPs 比像素空间小多少倍？
6. `RoPE3D` 为什么满足 3D 相对位置不变性？$$d_h=128$$ 时三段各是多少维、多少对频率？
7. adaLN-Zero 的 6 个参数是什么？为什么它在零初始化时一次反传之后 `qkv` 的梯度仍为 0？
8. QK-Norm 为什么放在 RoPE 之前或之后都等价？它防止的是什么现象？

<details markdown="1">
<summary>参考答案</summary>

1. 时间有方向：输出第 $$t$$ 帧不能依赖未来，所以只向左补 $$k_t-1$$ 帧，窗口恰好是 $$t-k_t+1,\dots,t$$。空间没有因果方向，对称 pad 才能保持输出尺寸并让窗口居中。
2. 因为一块可能比 $$k_t-1$$ 还短（如单帧块），只取上一块的最后 $$k_t-1$$ 帧会丢掉更早的帧。拼接后再取尾部，缓存总是“到目前为止最新的 $$k_t-1$$ 帧”，与块长无关。
3. GroupNorm 在时间维上求均值方差，一帧的归一化统计量会依赖其他（包括未来的）帧，破坏因果性，也使整段与流式不等价；通道 RMSNorm 只在每个位置内部对通道归一化，不跨帧。
4. 首帧单独成 latent 帧让 $$k=0$$ 时视频 VAE 退化为图像 VAE（图像和视频能联合训练、图生视频以首帧编码为条件），之后每 4 帧一组使每个 latent 帧对应 4 个像素帧，便于流式。第一块 $$j$$ 个 latent 帧得到 $$1+4(j-1)$$ 帧。
5. $$32\times28\times48 = 43{,}008$$ 个 token，像素空间 $$43{,}008{,}000$$，token 少 1000 倍，注意力 FLOPs（$$\propto N^2$$）小 $$10^6$$ 倍。
6. 每段是一维 RoPE，整体是块对角的正交旋转；$$R(a)^\top R(b) = R(b-a)$$，所以 logit 只依赖 $$(\Delta t,\Delta h,\Delta w)$$。$$d_h=128$$ 时是 44/42/42 维，即 22/21/21 对频率。
7. shift、scale、gate 各两组，分别用于注意力支路和 FFN 支路。零初始化使 gate=0，注意力和 FFN 支路的输出被乘 0，所以反传到支路内部（如 `qkv`）的梯度为 0；但 gate 自己有梯度，很快变成非零，后面的层才开始被训练。
8. 旋转是正交变换，不改变范数，所以先归一化再旋转与先旋转再归一化结果相同。它限制 $$q,k$$ 的范数，防止 logit 增长到让 softmax 退化成 one-hot（注意力熵坍缩）和 bf16 溢出。

</details>

## 12. 要点回顾

- 2D 做法的两个问题：逐帧独立导致闪烁；token 随 $$T$$ 线性增长，注意力随 $$T^2$$ 增长。
- 手算：125 帧 $$448\times768$$，像素 token 为 $$4.3\times10^7$$，4×8×8 压缩 + $$1\times2\times2$$ patch 后 $$4.3\times10^4$$，注意力 FLOPs 小 $$10^6$$ 倍。
- `CausalConv3d`：时间向左 pad $$k_t-1$$，空间对称；流式时用缓存的最近 $$k_t-1$$ 帧代替左填充，整段与流式逐元素一致。
- `1+4k → 1+k`：首帧单独成 latent 帧，兼容图像；其余每 4 帧一组，便于流式解码。
- VAE 里用通道 RMSNorm 而不是 GroupNorm，保证没有跨帧统计量。
- 3D patchify 是 t 主序，坐标网格必须和它同序。
- `RoPE3D`：每头拆成 $$d_t + d_h + d_w$$（128 → 44/42/42），三个坐标各驱动一段旋转，logit 只依赖相对位移。
- `VideoDiTBlock`：adaLN-Zero 的 6 个调制参数、QK-Norm、3D 全注意力、SwiGLU。
- 易错点：`F.pad` 的维度顺序（从最后一维开始）；缓存要取**拼接之后**的尾部；`Up` 的首块不能把首个 latent 帧加倍；patchify 的 token 顺序与 `grid_pos` 不一致会让 RoPE 悄悄错位但不报错；零初始化下一次反传后内部层梯度为 0 是正常现象。
