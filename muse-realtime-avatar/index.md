---
date: 2026-11-26 12:07:00 -0800
updated: 2026-12-08 14:30:00 -0800
tags: [Diffusion, DiT, DMD, Self-Forcing, Distillation, "Video & Avatar"]
keywords: >-
  Audio-driven causal DiT, speech VQ tokens, KV cache, Self-Forcing, DMD distillation, real-time 25 fps inference.
summary: >-
  拆解 Meta Muse 实时数字人的网络架构：语音 token 如何同时驱动声音和画面，块因果 DiT 每个模块的输入输出与张量形状，参考图锚点和滚动 KV Cache，以及如何用 Self-Forcing + DMD 把 40 步教师蒸馏成 2 步实时学生。配论文风格架构图，区分博客原文与推断。
layout: note
title: "Meta Muse Realtime Avatar 技术解析"
description: "Meta Muse 实时数字人：音频驱动块因果 DiT 的网络架构、Self-Forcing + DMD 蒸馏与 25 fps 实时工程解析。"
---

<style>
.note-article{--card:#fff;--fg:#202124;--muted:#667085;--line:#e6e8eb;--code:#f3f5f7;
--accent:#2f5d8a;--accent-soft:#e6eef6;--warm:#b5651d;--warm-soft:#f8ece0;--green:#3f7a4f;--green-soft:#e5f1e7;
--violet:#6a4c93;--violet-soft:#efe8f6;--blog:#2f5d8a;--infer:#b5651d;
--sans:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;--mono:"SF Mono",Menlo,Consolas,monospace}
.note-article td.mono{font-family:var(--mono);font-size:13px;white-space:nowrap}
.note-article .meta{color:var(--muted);font-size:14px}
.note-article figure{max-width:none}
.note-article .tag{display:inline-block;font-size:12px;line-height:1;padding:4px 7px;border-radius:4px;vertical-align:2px;font-weight:600;white-space:nowrap}
.note-article .tag.b{background:var(--accent-soft);color:var(--blog)}
.note-article .tag.i{background:var(--warm-soft);color:var(--infer)}
.note-article .legend{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;font-size:15px}
.note-article .tldr{background:var(--accent-soft);border-left:4px solid var(--accent);padding:14px 18px;border-radius:0 8px 8px 0}
.note-article .tldr ol{margin:.4em 0 0;padding-left:1.3em}
.note-article figure{margin:2em 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 18px 10px}
.note-article figure svg{width:100%;height:auto;display:block}
.note-article figcaption{font-size:14px;color:var(--muted);margin-top:10px;line-height:1.6}
.note-article figcaption b{color:var(--fg)}
.note-article svg text{font-family:var(--sans);fill:var(--fg)}
.note-article svg .sm{font-size:11.5px;fill:var(--muted)}
.note-article svg .xs{font-size:10.5px;fill:var(--muted)}
.note-article svg .mono{font-family:var(--mono);font-size:11px;fill:var(--muted)}
.note-article svg .ttl{font-size:14px;font-weight:700}
.note-article svg .lbl{font-size:13px;font-weight:600}
.note-article svg .box{fill:var(--card);stroke:var(--fg);stroke-width:1.3}
.note-article svg .io{fill:var(--code);stroke:var(--muted);stroke-width:1.2}
.note-article svg .blue{fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5}
.note-article svg .warm{fill:var(--warm-soft);stroke:var(--warm);stroke-width:1.5}
.note-article svg .green{fill:var(--green-soft);stroke:var(--green);stroke-width:1.5}
.note-article svg .violet{fill:var(--violet-soft);stroke:var(--violet);stroke-width:1.5}
.note-article svg .grey{fill:var(--code);stroke:var(--line);stroke-width:1.2}
.note-article svg .dash{stroke-dasharray:5 4}
.note-article svg .group{fill:none;stroke:var(--muted);stroke-width:1.1;stroke-dasharray:3 3}
.note-article svg .arr{fill:none;stroke:var(--fg);stroke-width:1.4}
.note-article svg .arr.a{stroke:var(--accent)}
.note-article svg .arr.w{stroke:var(--warm)}
.note-article svg .arr.g{stroke:var(--green)}
.note-article svg .arr.v{stroke:var(--violet)}
.note-article svg .ah{fill:var(--fg)}
.note-article svg .ah.a{fill:var(--accent)} .note-article svg .ah.w{fill:var(--warm)} .note-article svg .ah.g{fill:var(--green)} .note-article svg .ah.v{fill:var(--violet)}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah w" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah g" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah v" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# Meta Muse Realtime Avatar 技术解析

<p class="meta">基于 Meta 官方博客 <a href="https://research.meta.ai/blog/bringing-your-muse-to-life">Bringing Your Muse to Life</a>（2026-09-23）与产品发布 <a href="https://about.fb.com/news/2026/11/introducing-muse-ai-voice-expressive-avatars/">Give Your Muse a Voice</a>（2026-11-05），结合公开论文推断整理。</p>

<div class="legend">
<b>标注约定</b>：<span class="tag b">博客</span> 原文明确写到；<span class="tag i">推断</span> 原文没写，根据相关论文与工程常识推测，括号内标可信度（高 / 中 / 低）。
图中 <b>实线框</b> = 博客明确，<b>虚线框</b> = 推断。原文没有作者、论文引用、参数量和训练数据描述，所以涉及这些的内容全部是推断。
博客原图不在本页转载，需要时点链接看原文。
</div>

## 参考资料

本文的事实部分来自 Meta 的技术博客 [[1]](#ref-1) 和产品发布 [[2]](#ref-2)。博客没有引用任何论文，也没有给出作者名；正文只点名了 self-forcing、distribution matching distillation、classifier-free guidance、Diffusion Transformer、NVIDIA CUDA Graph 和 4-bit 量化感知训练这几个方法。博客里的外链只有对比对象 [Runway Characters](https://runway.com/product/characters)、[HeyGen LiveAvatar](https://www.liveavatar.com/) 和 [Meta Video Seal](https://aidemos.meta.com/videoseal/)。正文中用 [n] 标注具体出处。

**官方资料**

- <a id="ref-1"></a>**[1] 技术博客**：Meta AI Research. *Bringing Your Muse to Life*. 2026-09-23. [research.meta.ai](https://research.meta.ai/blog/bringing-your-muse-to-life)。本文所有标 <span class="tag b">博客</span> 的内容都来自这里。
- <a id="ref-2"></a>**[2] 产品发布**：Meta. *Give Your Muse a Voice*. 2026-11-05. [about.fb.com](https://about.fb.com/news/2026/11/introducing-muse-ai-voice-expressive-avatars/)。上线范围和可打断等产品特性。

**补充文献**（博客没有引用，本文用来解释或对照）

- <a id="ref-3"></a>**[3] DMD**：Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park. *One-step Diffusion with Distribution Matching Distillation*. CVPR 2024. [arXiv:2311.18828](https://arxiv.org/abs/2311.18828)。分布匹配蒸馏，学生训练的损失。
- <a id="ref-4"></a>**[4] DMD2**：Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman. *Improved Distribution Matching Distillation for Fast Image Synthesis*. NeurIPS 2024. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867)。去掉回归损失、加 GAN 损失、多步学生。
- <a id="ref-5"></a>**[5] CausVid**：Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models*. CVPR 2025. [arXiv:2412.07772](https://arxiv.org/abs/2412.07772)。双向教师蒸馏成块因果学生的框架，第 7 节推断的训练流程以它为参照。
- <a id="ref-6"></a>**[6] Self-Forcing**：Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009)。博客点名的训练方法。
- <a id="ref-7"></a>**[7] Movie Gen**：Adam Polyak et al. *Movie Gen: A Cast of Media Foundation Models*. 2024. [arXiv:2410.13720](https://arxiv.org/abs/2410.13720)。Meta 的视频基础模型（时空 VAE + DiT + flow matching），推断的底座。
- <a id="ref-8"></a>**[8] Wan**：Team Wan et al. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)。开源视频模型，因果 3D VAE 的参照。
- <a id="ref-9"></a>**[9] MoCha**：Cong Wei et al. *MoCha: Towards Movie-Grade Talking Character Synthesis*. 2025. [arXiv:2503.23307](https://arxiv.org/abs/2503.23307)。Meta 的语音驱动角色生成，可能的技术前身。
- <a id="ref-10"></a>**[10] OmniHuman-1**：Gaojie Lin, Jianwen Jiang, Jiaqi Yang, Zerong Zheng, Chao Liang. *OmniHuman-1: Rethinking the Scaling-Up of One-Stage Conditioned Human Animation Models*. ICCV 2025. [arXiv:2502.01061](https://arxiv.org/abs/2502.01061)。非实时的音频驱动 DiT 数字人，多条件 CFG 和音频注入方式的参照。
- <a id="ref-11"></a>**[11] Hallo3**：Jiahao Cui et al. *Hallo3: Highly Dynamic and Realistic Portrait Image Animation with Video Diffusion Transformer*. 2024. [arXiv:2412.00733](https://arxiv.org/abs/2412.00733)。同上。
- <a id="ref-12"></a>**[12] Audio2Photoreal**：Evonne Ng, Javier Romero, Timur Bagautdinov, Shaojie Bai, Trevor Darrell, Angjoo Kanazawa, Alexander Richard. *From Audio to Photoreal Embodiment: Synthesizing Humans in Conversations*. 2024. [arXiv:2401.01885](https://arxiv.org/abs/2401.01885)。“音频 → 3D 动作 → 神经渲染”的另一条路线。
- <a id="ref-13"></a>**[13] Seamless Interaction**：Vasu Agrawal et al. *Seamless Interaction: Dyadic Audiovisual Motion Modeling and Large-Scale Dataset*. 2025. [arXiv:2506.22554](https://arxiv.org/abs/2506.22554)。Meta FAIR 的双人对话数据集（4000+ 小时），可能的数据来源。
- <a id="ref-14"></a>**[14] StreamingLLM**：Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)。attention sink 和滚动 KV Cache，用来解释 memory-aware 位置编码。
- <a id="ref-15"></a>**[15] AvatarForcing**：Liyuan Cui, Wentao Hu, Wenyuan Zhang, Zesong Yang, Fan Shi, Xiaoqiang Liu. *AvatarForcing: One-Step Streaming Talking Avatars via Local-Future Sliding-Window Denoising*. 2026. [arXiv:2603.14331](https://arxiv.org/abs/2603.14331)。公开的流式数字人系统，第 9.6 节的对照。
- <a id="ref-16"></a>**[16] LiveTalk**：Ethan Chern, Zhulin Hu, Bohao Tang, Jiadi Su, Steffi Chern, Zhijie Deng, Pengfei Liu. *LiveTalk: Real-Time Multimodal Interactive Video Diffusion via Improved On-Policy Distillation*. 2025. [arXiv:2512.23576](https://arxiv.org/abs/2512.23576)。同上。
- <a id="ref-17"></a>**[17] FlowAct-R1**：Lizhen Wang et al. *FlowAct-R1: Towards Interactive Humanoid Video Generation*. 2026. [arXiv:2601.10103](https://arxiv.org/abs/2601.10103)。同上。
- <a id="ref-18"></a>**[18] DynaForcing**：Yubo Huang, Sirui Zhao, Xinchen Yao, Zhengye Zhang, Jinyang Huang, Fengqi Cui, Shiwei Wu, Enhong Chen. *DynaForcing: Overcoming Dynamic Collapse in Self-Forcing Distillation for Streaming Avatar Generation*. ACM MM 2026. [arXiv:2608.17707](https://arxiv.org/abs/2608.17707)。Self-Forcing + DMD 蒸馏数字人时动作变弱的问题。
- <a id="ref-19"></a>**[19] 新闻报道**：[Unite.AI](https://unite.ai/meta-brings-real-time-voice-and-expressive-avatars-to-muse)、[PPC Land](https://ppc.land/metas-muse-gains-voice-and-avatars-in-the-us-not-yet-in-canada/)、[DataStudios](https://www.datastudios.org/post/meta-muse-voice-conversations-expressive-avatars-us)、[TokenPost](https://www.tokenpost.com/news/technology/51138)。上百种音色、可打断、算力成本等产品层面的信息。

## 背景

本节介绍读懂后文需要的基础知识，并用一笔算力账说明 Muse 要解决的问题。

### 前置知识

- **扩散 Transformer（DiT）**：把 latent 切成 patch token，用 Transformer 去噪，扩散时间通过 adaLN 调制每一层。见 [DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)。
- **Flow Matching**：从数据到噪声的直线路径，网络预测速度 $$v$$。见 [Flow Matching](/deep-learning/flow-matching/)。
- **少步蒸馏与因果视频扩散**：多条件 CFG、DMD、CausVid、Self-Forcing 和 4-bit 量化在 [实时视频扩散的关键技术](/deep-learning/fast-video-diffusion/) 里有完整推导，本文只讲 Muse 怎样组合它们。
- **KV Cache**：自回归生成时缓存历史 token 的 K、V，见 [高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)。

### 直观解释

传统的数字人管线是“语音 → 3D 人脸或骨骼动画 → 渲染”，每一级都是单独的模型。Muse 换了一个思路：把数字人当成一段**一边说话、一边往下生成的视频**。语音模型输出一条离散 token 流，一路解码成声音，另一路直接驱动一个视频扩散模型。视频模型每次生成 8 帧（320 ms），只看参考图和自己刚生成的几块画面，所以对话持续多久都能一直生成下去。图 1（第 3 节）画出了整条管线。

### 一笔算力账

以下数字都来自博客 [[1]](#ref-1)。输出 25 fps，每块 8 帧，所以每块的播放时长是 $$8/25 = 0.32$$ 秒，生成一块的时间必须短于 320 ms。

- 教师（teacher）模型每块要 40 步 × 3 路 CFG = 120 次网络调用，学生（student）模型只要 2 次，减少 60 倍。
- 单个会话在 GB200 上每块算 20 ms，$$320 / 20 = 16$$，即 16 倍实时余量。
- 一张 GB200 跑 12 路会话：$$12 \times 20 = 240$$ ms，占 320 ms 预算的 75%，剩下的留给调度和抖动（这一步是推断）。

### 一个可以运行的最小例子

下面的代码构造图 3(b) 那种块因果注意力 mask（参考块 + 3 个历史块 + 当前块，每块的 token 数缩小到 1–2 个），并复算上面的算力账：

```python
import numpy as np

# 每块的 token 数：参考块 + 3 个历史块 + 当前块（真实模型里约为 1344 和 2688，这里缩小）
sizes = [1, 2, 2, 2, 2]
block = np.repeat(np.arange(len(sizes)), sizes)    # 每个 token 属于第几块，参考块是 0
q, k = block[:, None], block[None, :]
mask = k <= q                  # 块内双向、块间只看过去；参考块编号最小，对所有块可见
print(mask.astype(int))

# 算力账：25 fps、每块 8 帧、每块计算 20 ms
fps, frames, compute_ms = 25, 8, 20
budget_ms = frames / fps * 1000                     # 每块的播放时长
print(budget_ms, budget_ms / compute_ms)            # 320.0 ms，16 倍实时余量
print(40 * 3, 2, 40 * 3 // 2)                       # 教师 120 次、学生 2 次网络调用，减少 60 倍
```

输出的 mask 是一个块下三角矩阵：同一块内的 token 互相可见，每块都能看到参考块和更早的块，看不到未来的块。

## 0. 全文路线

<div class="tldr">
Muse 的实时数字人<b>不是</b>“TTS → 音频特征 → 3D 人脸 / 骨骼动画 → 渲染”的传统管线，而是一个<b>直接在视频 VAE latent（隐变量）空间生成画面的音频驱动 Diffusion Transformer</b>。三个关键设计：
<ol>
<li><b>不吃波形，吃语音 token</b>：语音模型输出的离散 token（博客叫 VQs）同时送给音频解码器和视频模型，天然同步，省掉 wav2vec / Whisper 这类音频编码器的延迟 <a href="#ref-1">[1]</a>。</li>
<li><b>双向教师 → 因果学生蒸馏</b>：用 Self-Forcing + DMD 把 40 步、三路 CFG（每块 120 次前向）的双向模型，压成 2 步、无 guidance 的块因果自回归模型，固定长度 KV Cache，每块 8 帧流式生成 <a href="#ref-1">[1]</a>。</li>
<li><b>重度推理工程</b>：4-bit 量化感知训练、CUDA Graph、融合 kernel、持久化 KV Cache、动态 batching，一张 GB200 跑 12 路并发 25 fps <a href="#ref-1">[1]</a>。</li>
</ol></div>

| 节 | 内容 | 要点 |
| --- | --- | --- |
| 1 | 符号约定 | latent 形状、条件记号 |
| 2 | 产品层面：输入和输出 | 参考图 + 语音 token + 滚动窗口 → 448×768、25 fps |
| 3 | 端到端系统管线 | 同一条语音 token 流驱动声音和画面 |
| 4 | 网络架构逐模块拆解 | 视频 VAE、patchify、语音分支、块因果 DiT、2 步采样 |
| 5 | 张量形状一览 | 每块 2688 个 token，KV 约 12k 个 token |
| 6 | 因果分块、KV Cache 与 memory-aware 位置编码 | 参考锚点 + 最近 W 块；位置重映射 |
| 7 | 训练流程与损失 | 40 步教师 → Self-Forcing + DMD → 2 步学生 → 4-bit QAT |
| 8 | 如何做到 25 fps | 每块 20 ms；量化、CUDA Graph、动态 batching |
| 9 | 端到端延迟分析 | 全链路流式；870 ms 主要花在对话侧 |
| 10 | 口型、表情与肢体 | 没有显式的 3D 中间表示 |
| 11 | 训练数据 | 博客未提，全为推断 |
| 12 | 效果与评测 | 对 Runway 78% : 22%，对 HeyGen 88% : 12% |
| 13 | 相关工作 | CausVid、Self-Forcing、DMD 和 Meta 的相关工作 |
| 14–16 | 总结、自检、要点回顾 |  |

## 1. 符号约定

形状按“时间 4×、空间 8×、16 通道”的视频 VAE 估算，都是推断。

| 公式符号 | 含义 | shape |
| --- | --- | --- |
| $$x_0$$ | 一个块（8 帧）的干净视频 latent | `16×2×96×56` |
| $$t$$、$$\epsilon$$ | 扩散时间（$$t=0$$ 是数据，$$t=1$$ 是噪声）、高斯噪声 | `标量、同 x₀` |
| $$x_t = (1-t)\,x_0 + t\,\epsilon$$ | 加噪后的 latent | `同 x₀` |
| $$v$$ | 速度预测，目标是 $$\epsilon - x_0$$ | `同 x₀` |
| $$r$$、$$a$$、$$h$$ | 参考媒体、语音 token、历史 latent 窗口 |  |
| $$s_r$$、$$s_a$$ | 多条件 CFG 里参考图和语音各自的强度 | `标量` |
| $$G_\theta$$、$$z$$ | 2 步学生生成器、它的输入噪声，$$x = G_\theta(z)$$ | `同 x₀` |
| $$s_{\text{real}}$$、$$s_{\text{fake}}$$、$$\lambda_t$$ | 教师（带 CFG）和 fake score 网络给出的 score；DMD 梯度的权重 |  |
| $$d$$、$$L$$ | DiT 的宽度、层数 | `标量` |
| $$W$$ | KV Cache 里保留的历史块数（不是图像宽度） | `标量` |
| $$n_q$$、$$M$$ | 语音 token 的码本数、look-ahead 的 token 数 | `标量` |

和 [实时视频扩散第 2 节](/deep-learning/fast-video-diffusion/#2-符号约定) 的对应关系：那边把学生的输出记作 $$x$$，加噪写成 $$x_t = \alpha_t x + \sigma_t\epsilon$$；本文用直线路径 $$\alpha_t = 1-t$$、$$\sigma_t = t$$，两边一致。

## 2. 产品层面：输入和输出

### 输入

- <span class="tag b">博客</span> 一张**参考媒体**：人像、全身插画、动物，甚至物体。
- <span class="tag b">博客</span> Muse Realtime Voice 输出的**语音 token 流**（VQs），同时携带“说什么”（content）和“怎么说”（delivery：语气、韵律）。
- <span class="tag b">博客</span> 最近若干帧视频 latent 的**滚动窗口**，作为运动上下文。
- <span class="tag i">推断·高</span> 更上游：用户语音 → 端点检测 / 语音理解 → Muse 大模型（Spark 家族）生成回复 → Realtime Voice 生成语音 token。博客没说 Voice 内部是端到端语音 LLM 还是“文本 LLM + TTS”。产品发布和媒体报道提到支持打断（barge-in）和上百种音色 [[2]](#ref-2)[[19]](#ref-19)。

### 输出

- <span class="tag b">博客</span> 448×768 竖屏视频，25 fps，与语音同步 [[1]](#ref-1)。
- <span class="tag b">博客</span> 人像有细微表情；全身插画有手势和身体姿态变化；多轮对话外观一致。
- <span class="tag b">博客</span> 用户说完话到第一个音视频同步回复字节约 **870 ms**。
- <span class="tag b">博客</span> 视频带 Meta Video Seal 隐形水印，不增加延迟。

## 3. 端到端系统管线

<figure>
<svg viewBox="0 0 1040 335" role="img" aria-label="Muse 实时对话系统管线">
 <text class="sm" x="520" y="16" text-anchor="middle">⟵ 约 870 ms：用户说完 → 首个音视频同步字节 ⟶</text>
 <line x1="10" y1="24" x2="1030" y2="24" stroke="var(--line)"/>
 <rect class="io" x="10" y="40" width="110" height="56" rx="8"/><text class="lbl" x="65" y="64" text-anchor="middle">用户语音</text><text class="xs" x="65" y="82" text-anchor="middle">麦克风流</text>
 <rect class="box dash" x="150" y="40" width="120" height="56" rx="8"/><text class="lbl" x="210" y="64" text-anchor="middle">端点检测 / ASR</text><text class="xs" x="210" y="82" text-anchor="middle">推断</text>
 <rect class="box" x="300" y="40" width="120" height="56" rx="8"/><text class="lbl" x="360" y="64" text-anchor="middle">Muse LLM</text><text class="xs" x="360" y="82" text-anchor="middle">Spark 家族 · 生成回复</text>
 <rect class="blue" x="450" y="40" width="140" height="56" rx="8"/><text class="lbl" x="520" y="64" text-anchor="middle">Muse Realtime Voice</text><text class="xs" x="520" y="82" text-anchor="middle">流式语音生成</text>
 <rect class="violet" x="620" y="46" width="120" height="44" rx="22"/><text class="lbl" x="680" y="73" text-anchor="middle">语音 token (VQs)</text>
 <rect class="box" x="780" y="40" width="110" height="56" rx="8"/><text class="lbl" x="835" y="64" text-anchor="middle">Audio Decoder</text><text class="xs" x="835" y="82" text-anchor="middle">token → 波形</text>
 <rect class="green" x="920" y="40" width="110" height="250" rx="8"/>
 <text class="lbl" x="975" y="110" text-anchor="middle">A/V 同步编排</text>
 <text class="lbl" x="975" y="140" text-anchor="middle">实时视频引擎</text>
 <text class="lbl" x="975" y="170" text-anchor="middle">Video Seal 水印</text>
 <text class="lbl" x="975" y="200" text-anchor="middle">→ 客户端</text>
 <text class="xs" x="975" y="250" text-anchor="middle">448×768 @ 25 fps</text>
 <text class="xs" x="975" y="266" text-anchor="middle">推流协议未公开</text>
 <rect class="io" x="450" y="200" width="140" height="56" rx="8"/><text class="lbl" x="520" y="224" text-anchor="middle">参考媒体</text><text class="xs" x="520" y="242" text-anchor="middle">人像 / 插画 / 动物 / 物体</text>
 <rect class="blue" x="620" y="185" width="160" height="86" rx="8" style="stroke-width:2.2"/>
 <text class="ttl" x="700" y="213" text-anchor="middle">Muse Realtime Avatar</text>
 <text class="sm" x="700" y="233" text-anchor="middle">音频驱动 · 块因果 DiT</text>
 <text class="sm" x="700" y="251" text-anchor="middle">2 步 · 每块 8 帧</text>
 <rect class="box dash" x="800" y="200" width="100" height="56" rx="8"/><text class="lbl" x="850" y="224" text-anchor="middle">VAE 解码</text><text class="xs" x="850" y="242" text-anchor="middle">latent → 像素</text>
 <path class="arr" d="M120 68 H148" marker-end="url(#ah)"/>
 <path class="arr" d="M270 68 H298" marker-end="url(#ah)"/>
 <path class="arr" d="M420 68 H448" marker-end="url(#ah)"/>
 <path class="arr v" d="M590 68 H618" marker-end="url(#ah-v)"/>
 <path class="arr v" d="M740 68 H778" marker-end="url(#ah-v)"/>
 <path class="arr" d="M890 68 H918" marker-end="url(#ah)"/>
 <path class="arr v" d="M680 90 V183" marker-end="url(#ah-v)"/>
 <text class="xs" x="688" y="132">同一条 token 流</text><text class="xs" x="688" y="146">→ 天然音画同步</text>
 <path class="arr" d="M590 228 H618" marker-end="url(#ah)"/>
 <path class="arr" d="M780 228 H798" marker-end="url(#ah)"/>
 <path class="arr" d="M900 228 H918" marker-end="url(#ah)"/>
 <path class="arr w" d="M745 271 V305 H655 V273" marker-end="url(#ah-w)"/>
 <text class="sm" x="700" y="324" text-anchor="middle">每块最新 latent → 下一块的滚动上下文</text>
</svg>
<figcaption><b>图 1　系统管线。</b> 语音 token 一路送音频解码器，一路送视频模型；视频模型以“语音 token + 参考媒体 + 自己刚生成的 latent 窗口”为条件，每次产出 8 帧（320 ms）。端点检测 / ASR、VAE 解码、推流协议博客没写，为推断。对应博客原图见 <a href="https://research.meta.ai/blog/bringing-your-muse-to-life">原文</a> 中的流式架构图。</figcaption>
</figure>

### 为什么用语音 token 而不是波形驱动（核心设计）

传统 talking-head（Hallo、EMO、OmniHuman [[10]](#ref-10)、MoCha [[9]](#ref-9) 等）一般是 TTS 出波形 → wav2vec2 / Whisper 提音频特征 → 驱动视频。Muse 直接拿 TTS 的**中间离散 token**：

- **省延迟**：不用等波形解码，再跑一个音频编码器；token 一出来两路并行消费。
- **天然同步**：声音和画面来自同一个 token 序列，时间轴一一对应，不会 A/V 漂移。
- **信号更干净**：token 已编码音素（见[音频驱动篇第 3.4 节](/deep-learning/audio-driven-lipsync/#34-音素视素与协同发音)）和韵律 / 情绪，对口型和表情强度直接可用，不受音色、噪声干扰。
- <span class="tag i">推断·中</span> **可以“看未来”**：语音 token 生成速度远快于播放，生成第 n 块视频时可能已拿到之后几百毫秒的 token。人说话时嘴型会**提前**于声音（协同发音），所以 look-ahead 对口型很重要。博客未说明是否使用。
- <span class="tag i">推断·中</span> 代价：训练视频的真实音频要用同一个语音 tokenizer 编码成 VQ token 作为条件，avatar 与 voice 的 tokenizer 绑定，换语音模型就得重训条件分支。

## 4. 网络架构逐模块拆解

<span class="tag b">博客</span> 只给出：Audio-driven Diffusion Transformer；条件是语音 token 流、参考媒体、最近视频 latent 的滚动窗口；按短的因果 chunk 生成；固定长度 KV Cache；memory-aware positional encodings；教师双向 40 步三路 CFG，学生因果 2 步无 guidance [[1]](#ref-1)。下面把这些拼成一个完整、可实现的架构，所有具体数值都是**推断**，主要参照 Movie Gen [[7]](#ref-7) / Wan [[8]](#ref-8)（视频 VAE + DiT）、CausVid [[5]](#ref-5) / Self-Forcing [[6]](#ref-6)（因果蒸馏）、OmniHuman [[10]](#ref-10) / Hallo3 [[11]](#ref-11)（音频条件注入）。

<figure>
<svg viewBox="0 0 1040 585" role="img" aria-label="音频驱动块因果 DiT 架构">
 
  <rect class="io" x="10" y="53" width="120" height="54" rx="8"/><text class="lbl" x="70" y="76" text-anchor="middle">噪声 latent x_t</text><text class="mono" x="70" y="95" text-anchor="middle">16×2×96×56</text>
 <rect class="box" x="250" y="53" width="150" height="54" rx="8"/><text class="lbl" x="325" y="76" text-anchor="middle">Patchify 2×2 + Linear</text><text class="mono" x="325" y="95" text-anchor="middle">2688 × d · 当前块</text>
 <path class="arr" d="M130 80 H248" marker-end="url(#ah)"/>

 <rect class="grey" x="10" y="124" width="220" height="54" rx="8"/><text class="lbl" x="120" y="147" text-anchor="middle">历史块 latent（自己生成）</text><text class="xs" x="120" y="166" text-anchor="middle">每块生成后以 t=0 再前向一次写入</text>
 <rect class="warm" x="250" y="124" width="150" height="54" rx="8"/><text class="lbl" x="325" y="147" text-anchor="middle">KV Cache（定长）</text><text class="mono" x="325" y="166" text-anchor="middle">参考 + 最近 W 块</text>
 <path class="arr" d="M230 151 H248" marker-end="url(#ah)"/>

 <rect class="io" x="10" y="200" width="120" height="54" rx="8"/><text class="lbl" x="70" y="223" text-anchor="middle">参考图</text><text class="mono" x="70" y="242" text-anchor="middle">3×768×448</text>
 <rect class="box dash" x="146" y="200" width="88" height="54" rx="8"/><text class="lbl" x="190" y="223" text-anchor="middle">VAE Enc</text><text class="xs" x="190" y="242" text-anchor="middle">共享编码器</text>
 <rect class="warm" x="250" y="200" width="150" height="54" rx="8"/><text class="lbl" x="325" y="223" text-anchor="middle">参考 token</text><text class="mono" x="325" y="242" text-anchor="middle">1344 × d · 只算一次</text>
 <path class="arr" d="M130 227 H144" marker-end="url(#ah)"/><path class="arr" d="M234 227 H248" marker-end="url(#ah)"/>
 <path class="arr w" d="M325 200 V180" marker-end="url(#ah-w)"/>

 <rect class="violet" x="10" y="277" width="120" height="54" rx="8"/><text class="lbl" x="70" y="300" text-anchor="middle">语音 VQ token</text><text class="mono" x="70" y="319" text-anchor="middle">n_q × (8+M) @25Hz</text>
 <rect class="box dash" x="146" y="277" width="254" height="54" rx="8"/><text class="lbl" x="273" y="300" text-anchor="middle">n_q 个码本 Embedding 求和 + 时序 Conv</text><text class="mono" x="273" y="319" text-anchor="middle">c_a : (8+M) × d</text>
 <path class="arr v" d="M130 304 H144" marker-end="url(#ah-v)"/>

 <rect class="io" x="10" y="372" width="120" height="54" rx="8"/><text class="lbl" x="70" y="395" text-anchor="middle">扩散时间 t</text><text class="xs" x="70" y="414" text-anchor="middle">学生只有 2 个值</text>
 <rect class="box" x="146" y="372" width="254" height="54" rx="8"/><text class="lbl" x="273" y="395" text-anchor="middle">Sinusoidal + MLP</text><text class="xs" x="273" y="414" text-anchor="middle">→ 每层 adaLN 的 scale / shift / gate</text>

 
 <rect class="group" x="440" y="30" width="280" height="425" rx="12"/>
 <text class="ttl" x="580" y="50" text-anchor="middle">DiT Block × L</text>
 <rect class="grey dash" x="460" y="62" width="240" height="36" rx="6"/><text class="lbl" x="580" y="85" text-anchor="middle">adaLN-Zero (t)</text>
 <rect class="blue" x="460" y="114" width="240" height="140" rx="8"/>
 <text class="lbl" x="580" y="137" text-anchor="middle">Self-Attention（块因果）</text>
 <rect class="warm" x="474" y="152" width="44" height="22"/>
 <rect class="grey" x="518" y="152" width="40" height="22" style="stroke:var(--muted)"/><rect class="grey" x="558" y="152" width="40" height="22" style="stroke:var(--muted)"/><rect class="grey" x="598" y="152" width="40" height="22" style="stroke:var(--muted)"/>
 <rect class="blue" x="638" y="152" width="48" height="22" style="fill:var(--accent);opacity:.55"/>
 <text class="xs" x="496" y="188" text-anchor="middle">参考</text><text class="xs" x="578" y="188" text-anchor="middle">历史窗口 W 块</text><text class="xs" x="662" y="188" text-anchor="middle">当前</text>
 <text class="sm" x="580" y="212" text-anchor="middle">Q = 当前块；K, V = 整条可见序列</text>
 <text class="sm" x="580" y="230" text-anchor="middle">3D RoPE + memory-aware 位置重映射</text>
 <rect class="violet dash" x="460" y="280" width="240" height="48" rx="8"/><text class="lbl" x="580" y="300" text-anchor="middle">Cross-Attention → 语音特征</text><text class="xs" x="580" y="318" text-anchor="middle">按时间对齐的局部窗口</text>
 <rect class="grey dash" x="460" y="345" width="240" height="34" rx="6"/><text class="lbl" x="580" y="367" text-anchor="middle">adaLN-Zero (t)</text>
 <rect class="box" x="460" y="395" width="240" height="40" rx="6"/><text class="lbl" x="580" y="420" text-anchor="middle">FFN (SwiGLU)</text>
 <path class="arr" d="M580 98 V112" marker-end="url(#ah)"/>
 <path class="arr" d="M580 254 V278" marker-end="url(#ah)"/>
 <path class="arr" d="M580 328 V343" marker-end="url(#ah)"/>
 <path class="arr" d="M580 379 V393" marker-end="url(#ah)"/>
 
 <path class="arr a" d="M400 80 H458" marker-end="url(#ah-a)"/>
 <path class="arr w" d="M400 151 H458" marker-end="url(#ah-w)"/>
 <path class="arr v" d="M400 304 H458" marker-end="url(#ah-v)"/>
 <path class="arr" d="M400 399 H422 V362 H458" marker-end="url(#ah)"/>

 
 <rect class="box" x="460" y="480" width="240" height="50" rx="8"/><text class="lbl" x="580" y="501" text-anchor="middle">Final adaLN + Linear + Unpatchify</text><text class="mono" x="580" y="520" text-anchor="middle">v̂ 或 x̂₀ : 16×2×96×56</text>
 <path class="arr" d="M580 435 V478" marker-end="url(#ah)"/>

 
 <rect class="green" x="770" y="60" width="250" height="118" rx="8"/>
 <text class="ttl" x="895" y="84" text-anchor="middle">2 步采样器（学生）</text>
 <text class="sm" x="895" y="106" text-anchor="middle">t₁ = 1 → 预测 x̂₀ → 加噪到 t₂</text>
 <text class="sm" x="895" y="124" text-anchor="middle">t₂ → 预测 x̂₀ = 最终 latent</text>
 <text class="sm" x="895" y="142" text-anchor="middle">无 CFG（已蒸进权重）</text>
 <text class="xs" x="895" y="162" text-anchor="middle">教师：40 步 × 3 路 CFG</text>
 <path class="arr" d="M700 505 H740 V119 H768" marker-end="url(#ah)"/>
 <path class="arr g dash" d="M895 60 V8 H70 V51" marker-end="url(#ah-g)"/>
 <text class="xs" x="903" y="32">第 2 步：重新加噪后再过一遍网络</text>
 <rect class="blue" x="770" y="205" width="250" height="54" rx="8"/><text class="lbl" x="895" y="228" text-anchor="middle">第 n 块的干净 latent</text><text class="mono" x="895" y="247" text-anchor="middle">16×2×96×56（= 8 帧）</text>
 <path class="arr" d="M895 178 V203" marker-end="url(#ah)"/>
 <rect class="box dash" x="770" y="290" width="250" height="54" rx="8"/><text class="lbl" x="895" y="313" text-anchor="middle">因果 VAE 解码（带时间缓存）</text><text class="mono" x="895" y="332" text-anchor="middle">→ 8 × 3 × 768 × 448</text>
 <path class="arr" d="M895 259 V288" marker-end="url(#ah)"/>
 <rect class="io" x="770" y="375" width="250" height="54" rx="8"/><text class="lbl" x="895" y="398" text-anchor="middle">8 帧 RGB = 320 ms 播放</text><text class="xs" x="895" y="417" text-anchor="middle">→ 水印 → 视频引擎</text>
 <path class="arr" d="M895 344 V373" marker-end="url(#ah)"/>
 <text class="sm" x="895" y="458" text-anchor="middle">这个 latent 同时写回 KV Cache，</text>
 <text class="sm" x="895" y="475" text-anchor="middle">作为第 n+1 块的历史（自回归）</text>

 
 <rect class="box" x="10" y="470" width="28" height="16" rx="3"/><text class="xs" x="46" y="482">博客明确 / 必然存在</text>
 <rect class="box dash" x="10" y="496" width="28" height="16" rx="3"/><text class="xs" x="46" y="508">具体形式为推断</text>
 <text class="xs" x="10" y="540">d ≈ 2048–3072，L ≈ 28–40，M = 语音 look-ahead token 数</text>
 <text class="xs" x="10" y="558">形状按“时间 4× / 空间 8× / 16 通道”VAE 估算</text>
 <text class="xs" x="10" y="576">（全部为推断）</text>
</svg>
<figcaption><b>图 2　Muse Realtime Avatar 的推断架构（单个 8 帧块的一次去噪）。</b> 当前块的噪声 latent 被切成 token，经过 N 层 DiT block：块因果自注意力看“参考 token + 历史窗口 + 当前块”，交叉注意力看时间对齐的语音特征，扩散时间通过 adaLN 调制。2 步采样后得到干净 latent，一边解码成 8 帧画面，一边写回 KV Cache 供下一块使用。</figcaption>
</figure>

### 4.1 视频 VAE：把像素压到 latent

<span class="tag i">推断·高</span> 能 2.5 ms 出一帧的前提，是 DiT 不在像素上跑。几乎可以确定使用了一个**时空压缩的因果视频 VAE**（类似 Movie Gen 的 TAE [[7]](#ref-7)、Wan 的 causal 3D VAE [[8]](#ref-8)）。按最常见配置“时间 4×、空间 8×、16 通道”：

- 一帧 448×768 → latent 56×96（宽×高），16 通道。
- 时间 4× 压缩时，8 个像素帧对应 2 个 latent 帧，所以一个块的 latent 是 `16×2×96×56`。因果 VAE 通常把第一帧单独编码成一个 latent 帧，之后每 4 帧一个（输入长度是 1+4k 帧），所以这里说的是流式生成稳定以后每块的情况；第一块怎样对齐，博客没有说。
- 解码端必须是**因果的、带时间缓存**的（像 CausVid 那样逐块解码），否则块与块的边界会出现跳变。

### 4.2 Tokenizer：patchify 与参考 token

- **当前块**：2×2 空间 patch（时间 1）+ 线性投影，每个 latent 帧 48×28 = **1344 个 token**，一块 **2688 个 token**。
- **参考图** <span class="tag i">推断·中</span>：用同一个 VAE 编码成单个 latent 帧，再 patchify 得到 1344 个 token。会话开始时算一次 K/V 放进 cache 最前面，之后每块都能 attend 到，相当于一个“身份锚点 / attention sink”[[14]](#ref-14)。博客说的“跨轮次外观一致”应主要靠它。这种做法比把参考图在通道维拼接（Hallo 早期做法）更适合因果流式，因为参考不占用每块的计算。
- 全身插画、动物、物体也能当参考，说明参考分支不依赖人脸检测或关键点，纯靠 latent。

### 4.3 语音条件分支

<span class="tag i">推断·中</span> 本节都是推断。

- **输入**：语音 VQ token。若是 RVQ / 多码本结构（Mimi、EnCodec 类），每个时间步有 $$n_q$$ 个码本索引；最自然的帧率是 **12.5 Hz 或 25 Hz**。25 Hz 时恰好与 25 fps 视频一一对齐，一块 8 帧对应 8 个时间步。
- **编码**：每个码本一张 embedding 表，$$n_q$$ 个 embedding 求和得到每个时间步一个向量；再过一个小的时序卷积或 Transformer 做局部上下文聚合，输出 `c_a: (8+M) × d`。$$M$$ 是可能存在的 look-ahead（比如向后看 4–8 个 token，160–320 ms）。
- **注入方式**：两种主流方案。① **Cross-attention**：视频 token 作 Q、语音特征作 K/V，并加时间对齐的局部 mask（OmniHuman [[10]](#ref-10)、Hallo3 [[11]](#ref-11) 用这种）；② **按时间加和**：把语音特征按 latent 帧对齐后用 adaLN 调制或直接加到对应帧的 token 上。图 2 画的是 ①，因为它对 look-ahead 更灵活。
- 博客强调 token 同时承载 content 和 delivery，所以这一个分支同时驱动**口型**（content）和**表情强度 / 头部动作**（delivery），不需要单独的情绪编码器。

### 4.4 DiT block

<span class="tag i">推断·中</span> 标准的视频 DiT block（与 Movie Gen、Wan 同构），每层依次为：

1. **adaLN-Zero**：用扩散时间 t 的 embedding 生成 scale / shift / gate，调制 LayerNorm。学生只有两个时间值，这部分可以预先算好。
2. **块因果自注意力** <span class="tag b">博客：因果 + 定长 KV Cache</span>：Q 只来自当前块 2688 个 token；K/V 来自“参考 1344 + 最近 W 块 × 2688 + 当前块 2688”。块内是双向的，块间只能看过去。位置编码是 3D RoPE（时间 × 高 × 宽），时间轴做了重映射，详见[第 6 节](#6-因果分块kv-cache-与-memory-aware-位置编码)。
3. **交叉注意力**到语音特征（见 [4.3 节](#43-语音条件分支)）。
4. **FFN**（SwiGLU），残差连接。

**规模估算** <span class="tag i">推断·低</span>：单会话每块 20 ms、一张 GB200 撑 12 路，用 FP4 算力反推，模型大概在 **2–5B 参数**量级（$$d$$ ≈ 2048–3072，$$L$$ ≈ 28–40 层）。更大的模型在 2 步 + FP4 下也跑不进 12 路的预算。

### 4.5 输出头与采样

- 最后一层 adaLN + 线性层 + unpatchify，回到 `16×2×96×56`。预测目标是 flow matching 的速度 v（Movie Gen 用的就是 flow matching [[7]](#ref-7)），或者 DMD 蒸馏后常用的 x̂₀。
- <span class="tag b">博客</span> 学生 2 步、无 guidance：第 1 步从纯噪声（t=1）预测 x̂₀，再按 t₂ 重新加噪；第 2 步再预测一次 x̂₀，作为最终结果。
- <span class="tag i">推断·中</span> CausVid / Self-Forcing 的做法是生成完一块后，再用 t=0 的干净 latent 跑一次前向来**写 KV Cache** [[5]](#ref-5)[[6]](#ref-6)，这样下一块看到的是干净历史的 K/V。所以实际每块可能是“2 次去噪 + 1 次写 cache”。博客的“每块 20 ms”可能已把这些合计在内。

## 5. 张量形状一览

<span class="tag i">推断</span> 下表的形状全部按第 4 节的假设估算。

| 模块 | 输入 | 输出 | 说明 |
| --- | --- | --- | --- |
| 参考图 VAE 编码 | `3×768×448` | `16×1×96×56` | 会话开始做一次 |
| 参考 patchify | `16×1×96×56` | `1344×d` | K/V 常驻 cache |
| 当前块 patchify | `16×2×96×56` | `2688×d` | 8 帧 = 2 latent 帧 |
| 语音分支 | `n_q×(8+M) 索引` | `(8+M)×d` | 25 Hz 假设 |
| 时间嵌入 | `t（标量）` | `6d（每层）` | adaLN 参数 |
| Self-Attn | `Q 2688；KV 1344+2688(W+1)` | `2688×d` | W=3 时 KV ≈ 12k token |
| Cross-Attn | `Q 2688；KV (8+M)` | `2688×d` | 按帧对齐 |
| 输出头 | `2688×d` | `16×2×96×56` | v̂ 或 x̂₀ |
| VAE 解码 | `16×2×96×56` | `8×3×768×448` | 因果、带缓存 |

## 6. 因果分块、KV Cache 与 memory-aware 位置编码

<figure>
<svg viewBox="0 0 1040 296" role="img" aria-label="KV Cache 滚动窗口与注意力 mask">
 <text class="ttl" x="20" y="24">(a) 滚动窗口（W = 3 为例）</text>
 <path d="M270 70 V60 H544 V70" fill="none" stroke="var(--accent)" stroke-width="1.4"/>
 <text class="sm" x="407" y="56" text-anchor="middle" style="fill:var(--accent)">当前块可见的历史 + 自身</text>
 <rect class="warm" x="20" y="80" width="64" height="46" rx="6"/><text class="lbl" x="52" y="108" text-anchor="middle">参考</text>
 <text class="lbl" x="107" y="108" text-anchor="middle">…</text>
 <rect class="grey" x="130" y="80" width="64" height="46" rx="6" opacity=".55"/><text class="lbl" x="162" y="108" text-anchor="middle" style="fill:var(--muted)">n−5</text>
 <rect class="grey" x="200" y="80" width="64" height="46" rx="6" opacity=".55"/><text class="lbl" x="232" y="108" text-anchor="middle" style="fill:var(--muted)">n−4</text>
 <rect class="violet" x="270" y="80" width="64" height="46" rx="6"/><text class="lbl" x="302" y="108" text-anchor="middle">n−3</text>
 <rect class="violet" x="340" y="80" width="64" height="46" rx="6"/><text class="lbl" x="372" y="108" text-anchor="middle">n−2</text>
 <rect class="violet" x="410" y="80" width="64" height="46" rx="6"/><text class="lbl" x="442" y="108" text-anchor="middle">n−1</text>
 <rect class="blue" x="480" y="80" width="64" height="46" rx="6" style="stroke-width:2.2"/><text class="lbl" x="512" y="108" text-anchor="middle">n</text>
 <rect class="box dash" x="550" y="80" width="64" height="46" rx="6" opacity=".6"/><text class="lbl" x="582" y="108" text-anchor="middle" style="fill:var(--muted)">n+1</text>
 <path class="arr w" d="M52 80 C60 14 470 14 505 78" marker-end="url(#ah-w)"/>
 <text class="xs" x="197" y="146" text-anchor="middle">已驱逐，不再占显存</text>
 <text class="xs" x="582" y="146" text-anchor="middle">未生成</text>
 <text class="sm" x="20" y="182">原始时间位置</text>
 <text class="mono" x="52" y="200" text-anchor="middle">固定</text><text class="mono" x="302" y="200" text-anchor="middle">2n−6</text><text class="mono" x="372" y="200" text-anchor="middle">2n−4</text><text class="mono" x="442" y="200" text-anchor="middle">2n−2</text><text class="mono" x="512" y="200" text-anchor="middle">2n</text>
 <text class="sm" x="20" y="232">重映射后</text>
 <text class="mono" x="52" y="250" text-anchor="middle">固定</text><text class="mono" x="302" y="250" text-anchor="middle" style="fill:var(--accent)">0</text><text class="mono" x="372" y="250" text-anchor="middle" style="fill:var(--accent)">2</text><text class="mono" x="442" y="250" text-anchor="middle" style="fill:var(--accent)">4</text><text class="mono" x="512" y="250" text-anchor="middle" style="fill:var(--accent)">6</text>
 <text class="xs" x="20" y="278">原始位置随对话无限增长；重映射后窗口内位置始终落在训练见过的范围（推断）</text>

 <text class="ttl" x="700" y="24">(b) 学生的注意力 mask</text>
 <g transform="translate(760,50)">
  <text class="xs" x="20" y="-6" text-anchor="middle">R</text><text class="xs" x="60" y="-6" text-anchor="middle">c₁</text><text class="xs" x="100" y="-6" text-anchor="middle">c₂</text><text class="xs" x="140" y="-6" text-anchor="middle">c₃</text><text class="xs" x="180" y="-6" text-anchor="middle">n</text>
  <text class="xs" x="-10" y="25" text-anchor="end">R</text><text class="xs" x="-10" y="65" text-anchor="end">c₁</text><text class="xs" x="-10" y="105" text-anchor="end">c₂</text><text class="xs" x="-10" y="145" text-anchor="end">c₃</text><text class="xs" x="-10" y="185" text-anchor="end">n</text>
  <g stroke="var(--line)" fill="none"><rect x="0" y="0" width="200" height="200"/></g>
  <g class="cells">
   <rect class="warm" x="0" y="0" width="40" height="40"/>
   <rect class="warm" x="0" y="40" width="40" height="40"/><rect class="violet" x="40" y="40" width="40" height="40"/>
   <rect class="warm" x="0" y="80" width="40" height="40"/><rect class="violet" x="40" y="80" width="40" height="40"/><rect class="violet" x="80" y="80" width="40" height="40"/>
   <rect class="warm" x="0" y="120" width="40" height="40"/><rect class="violet" x="40" y="120" width="40" height="40"/><rect class="violet" x="80" y="120" width="40" height="40"/><rect class="violet" x="120" y="120" width="40" height="40"/>
   <rect class="warm" x="0" y="160" width="40" height="40"/><rect class="violet" x="40" y="160" width="40" height="40"/><rect class="violet" x="80" y="160" width="40" height="40"/><rect class="violet" x="120" y="160" width="40" height="40"/><rect class="blue" x="160" y="160" width="40" height="40"/>
  </g>
  <text class="xs" x="100" y="218" text-anchor="middle">行 = Query 块，列 = Key 块；块内双向</text>
 </g>
 <text class="xs" x="860" y="287" text-anchor="middle">教师是整段双向（满矩阵）</text>
</svg>
<figcaption><b>图 3　有界上下文。</b> (a) 参考 token 永远保留，历史只留最近 W 块，更早的被驱逐，所以计算和显存不随对话时长增长 <span class="tag b">博客</span>。时间位置做重映射，让窗口内位置不超出训练分布 <span class="tag i">推断·中</span>。(b) 块因果 mask：每块只能看参考和过去，教师则是整段双向。</figcaption>
</figure>

- <span class="tag b">博客</span> 每块 8 帧，块内最新 latent 作为下一块条件；固定长度 KV Cache；memory-aware positional encodings [[1]](#ref-1)。
- <span class="tag i">推断·中</span> “memory-aware”最可能的含义：RoPE 的时间索引不是全局帧号，而是相对于窗口的位置，参考 token 用固定的特殊位置。否则跑 10 分钟后位置索引远超训练长度，画面会崩。StreamingLLM [[14]](#ref-14) 的 attention sink + 位置重排是同一思路；AvatarForcing [[15]](#ref-15) 也把参考帧的 RoPE 位置重新索引到相对当前窗口的固定位置。
- <span class="tag i">推断</span> 块大小是延迟与质量的权衡：块越小首帧越快、越跟手，但每块的固定开销（参考与窗口 attention）占比越高，时序连贯也更难。按第 4.1 节的假设，8 帧对应 2 个 latent 帧，已经接近最小的合理单位 <span class="tag i">推断·低</span>。

## 7. 训练流程与损失

<figure>
<svg viewBox="0 0 1040 200" role="img" aria-label="训练阶段">
 <g>
  <rect class="box dash" x="10" y="20" width="180" height="150" rx="10"/>
  <text class="ttl" x="100" y="48" text-anchor="middle">① 视频基座预训练</text>
  <text class="sm" x="100" y="78" text-anchor="middle">通用 image-to-video DiT</text>
  <text class="sm" x="100" y="100" text-anchor="middle">海量视频 + 图像</text>
  <text class="sm" x="100" y="122" text-anchor="middle">可能源自 Movie Gen 系</text>
  <text class="xs" x="100" y="156" text-anchor="middle" style="fill:var(--infer)">推断·高</text>
 </g>
 <g>
  <rect class="blue" x="218" y="20" width="180" height="150" rx="10"/>
  <text class="ttl" x="308" y="48" text-anchor="middle">② 音频驱动教师</text>
  <text class="sm" x="308" y="78" text-anchor="middle">双向注意力</text>
  <text class="sm" x="308" y="100" text-anchor="middle">条件：VQ + 参考 + 上下文</text>
  <text class="sm" x="308" y="122" text-anchor="middle">40 步 · 三路 CFG</text>
  <text class="xs" x="308" y="156" text-anchor="middle" style="fill:var(--blog)">博客</text>
 </g>
 <g>
  <rect class="box dash" x="426" y="20" width="180" height="150" rx="10"/>
  <text class="ttl" x="516" y="48" text-anchor="middle">③ 因果化初始化</text>
  <text class="sm" x="516" y="78" text-anchor="middle">换成块因果 mask</text>
  <text class="sm" x="516" y="100" text-anchor="middle">回归教师 ODE 轨迹</text>
  <text class="sm" x="516" y="122" text-anchor="middle">（CausVid 的做法）</text>
  <text class="xs" x="516" y="156" text-anchor="middle" style="fill:var(--infer)">推断·中</text>
 </g>
 <g>
  <rect class="green" x="634" y="20" width="180" height="150" rx="10" style="stroke-width:2.2"/>
  <text class="ttl" x="724" y="48" text-anchor="middle">④ Self-Forcing + DMD</text>
  <text class="sm" x="724" y="78" text-anchor="middle">用自己生成的历史 rollout</text>
  <text class="sm" x="724" y="100" text-anchor="middle">分布匹配教师（含 CFG）</text>
  <text class="sm" x="724" y="122" text-anchor="middle">→ 2 步、无 guidance</text>
  <text class="xs" x="724" y="156" text-anchor="middle" style="fill:var(--blog)">博客</text>
 </g>
 <g>
  <rect class="warm" x="842" y="20" width="188" height="150" rx="10"/>
  <text class="ttl" x="936" y="48" text-anchor="middle">⑤ 4-bit QAT</text>
  <text class="sm" x="936" y="78" text-anchor="middle">量化感知微调</text>
  <text class="sm" x="936" y="100" text-anchor="middle">FP4 推理（GB200）</text>
  <text class="sm" x="936" y="122" text-anchor="middle">+ CUDA Graph / 融合 kernel</text>
  <text class="xs" x="936" y="156" text-anchor="middle" style="fill:var(--blog)">博客</text>
 </g>
 <path class="arr" d="M190 95 H216" marker-end="url(#ah)"/><path class="arr" d="M398 95 H424" marker-end="url(#ah)"/><path class="arr" d="M606 95 H632" marker-end="url(#ah)"/><path class="arr" d="M814 95 H840" marker-end="url(#ah)"/>
 <text class="xs" x="516" y="192" text-anchor="middle">质量来自教师（②），速度来自蒸馏（③④）和量化（⑤）</text>
</svg>
<figcaption><b>图 4　推断的训练阶段。</b> ②④⑤ 博客明确提到，①③ 是按 CausVid <a href="#ref-5">[5]</a> / Self-Forcing <a href="#ref-6">[6]</a> 论文的标准流程补全的。</figcaption>
</figure>

### 7.1 教师模型：flow matching 与三路 CFG

<span class="tag i">推断·中</span> 训练目标大概率是 flow matching（Movie Gen 同款 [[7]](#ref-7)）。条件 $$c=(r,a,h)$$ 分别是参考、语音、历史：

$$x_t=(1-t)\,x_0+t\,\epsilon,\qquad \mathcal L_{\text{FM}}=\mathbb E_{t,x_0,\epsilon}\big\|v_\theta(x_t,t,c)-(\epsilon-x_0)\big\|^2$$

训练时随机丢弃参考和语音条件，推理时用 <span class="tag b">博客</span> 的“三路 CFG，每步 3 次前向”。最可能的分解是 [实时视频扩散第 3.2 节](/deep-learning/fast-video-diffusion/#32-多条件-cfg) 的 [式 (2)](/deep-learning/fast-video-diffusion/#eq-2)（与 OmniHuman [[10]](#ref-10)、Hallo3 [[11]](#ref-11) 的多条件 CFG 一致）：三次调用分别是无条件、只有参考图、参考图加语音，$$s_r$$ 控制身份保持强度，$$s_a$$ 控制口型 / 表情跟随语音的强度。40 步 × 3 = 每块 120 次前向，正是博客说的 120 NFE [[1]](#ref-1)。

### 7.2 学生模型：Self-Forcing + DMD

<span class="tag b">博客</span> 学生是通过 self-forcing 和 distribution matching distillation 从教师蒸馏出来的 [[1]](#ref-1)。两项技术的推导见 [实时视频扩散第 4 节（DMD）](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏) 和 [第 7 节（Self-Forcing）](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)，这里只做概括。DMD [[3]](#ref-3) 不让学生回归教师的轨迹，而是让学生输出的**分布**与教师一致：学生样本 $$x = G_\theta(z)$$ 加噪成 $$x_t$$ 后，梯度是 $$\mathbb E\big[\lambda_t\,(s_{\text{fake}}(x_t,t)-s_{\text{real}}(x_t,t))^{\top}\,\partial x_t/\partial\theta\big]$$，其中 $$s_{\text{real}}$$ 来自冻结的教师（带三路 CFG），$$s_{\text{fake}}$$ 来自在线拟合学生分布的 fake score 网络。CFG 只放在教师一侧，学生学到的就是“带 guidance 的分布”，推理时不再需要 CFG，这对应博客说的 jointly distilled CFG。Self-Forcing [[6]](#ref-6) 让学生训练时就按推理方式逐块生成，第 n 块的上下文是自己前面生成的块，在整段 rollout 上算 DMD 损失，对应博客说的“在学生自己生成的上下文上训练以抵抗漂移”。

Muse 特有的数字 [[1]](#ref-1)：教师双向注意力、40 步、每步 3 次前向（每块 120 次）；学生块因果注意力加定长 KV Cache、2 步、无 CFG（每块 2 次），网络调用减少 60 倍。人类偏好上学生以 55% : 45% 略胜教师，与 DMD 系列论文的观察一致：分布匹配去掉了高 CFG 带来的过饱和，画面更自然。

<span class="tag i">推断·中</span> 反向 KL 偏向锁定高密度的模式，在数字人上可能表现为动作幅度变小。DynaForcing [[18]](#ref-18) 把 Self-Forcing + DMD 蒸馏数字人时学生趋于静止的现象称为 dynamic collapse，并用锚定真实动态的 rollout、运动奖励等办法缓解。博客没有说 Muse 是否遇到或怎样处理这个问题。

## 8. 如何做到 25 fps

- 25 fps → 每帧 40 ms 预算；每块 8 帧对应 320 ms 播放时长。
- <span class="tag b">博客</span> 单会话在 GB200 上：每块 20 ms，等效每帧 2.5 ms；相对“2 步 BF16 基线”吞吐提升 8×，一张 GB200 跑 12 路实时会话 [[1]](#ref-1)。
- <span class="tag i">推断</span> 单会话 20–40 ms 对 320 ms 播放，约 8–16× 实时余量，这个余量就是拿去做多路并发的。

### 8.1 系统与 kernel 工程

<span class="tag b">博客</span> 列出了下面这些优化，具体细节是 <span class="tag i">推断</span>。通用的原理见 [实时视频扩散第 8 节](/deep-learning/fast-video-diffusion/#8-推理加速4-bit-量化cuda-graph-与融合-kernel)。

- **4-bit QAT**：GB200 是 Blackwell，原生支持 FP4（NVFP4）tensor core；QAT 让 4-bit 下画质不掉，大概贡献了 8× 吞吐里的大头。
- **持久化 KV Cache**：会话常驻显存；**cache-aware routing** 把同一会话的请求固定路由到持有其 cache 的 GPU。
- **latency-aware 动态 batching**：多路会话的块拼 batch，同时保证每路不超实时截止时间。
- **融合 kernel + CUDA Graph**：2 步、小 batch 推理本来被 kernel launch 开销主导，CUDA Graph 把整段前向录成图一次提交。
- 与 NVIDIA 联合优化；自研实时视频引擎；端到端音视频编排。

### 8.2 870 ms 大致怎么分配

<span class="tag i">推断·低</span> 博客只给了总数，下表各段都是估计。

| 环节 | 估计 |
| --- | --- |
| 端点检测（判断用户说完） | 100–300 ms |
| LLM 首 token + Voice 首批语音 token | 200–400 ms |
| Avatar 首块（2 次前向 + VAE 解码） | 30–60 ms |
| 水印、编码、网络 | 50–150 ms |

视频生成只占很小一部分，瓶颈在对话侧。这也说明蒸馏到 2 步就够了，没必要再追 1 步。

## 9. 端到端延迟分析

Muse 的低延迟不是靠某一个模型特别快，而是**整条链路从头到尾都是流式的**：每一级拿到一点输入就开始工作，不等上一级把一整句话做完。视频模型在这条链路里是最便宜的一环。本节从流式粒度、延迟分配、视频流常驻、look-ahead 和算力五个方面分析。

### 9.1 token 级流式，而不是逐句处理

<span class="tag b">博客</span> 原文的说法是三者“组成一个单一的流式系统”（a single streaming system），Realtime Voice “产出一条语音 token 流”，音频解码器和 Avatar 模型“消费同一条流” [[1]](#ref-1)。所以不存在“语音模型先生成整句、再交给视频模型”这一步。

- Avatar 每块需要 8 帧，也就是 320 ms 语音对应的 token。只要 Voice 吐出了这 320 ms 的 token，第一块视频就可以开算，不用等整句话。
- 语音 token 的生成速度远快于播放速度（语音模型一般是几倍到十几倍实时），所以“攒够 320 ms 的 token”本身只需要几十毫秒。
- Avatar 算一块要 20 ms <span class="tag b">博客</span>，加上 VAE 解码，第一块视频在拿到 token 后几十毫秒内就能出来，和音频解码基本同时完成。

因此，加上数字人画面之后，比纯语音对话只多了几十到一百毫秒左右 <span class="tag i">推断·中</span>。

<figure>
<svg viewBox="0 0 1040 360" role="img" aria-label="一次回复的流式时间线">
 <text class="sm" x="537" y="18" text-anchor="middle">⟵ 约 870 ms（博客）：用户说完 → 首个音视频字节 ⟶</text>
 <path d="M320 26 V32 H755 V26" fill="none" stroke="var(--fg)" stroke-width="1.2"/>
 <line x1="320" y1="36" x2="320" y2="322" stroke="var(--muted)" stroke-dasharray="4 4"/>
 <line x1="755" y1="36" x2="755" y2="322" stroke="var(--green)" stroke-dasharray="4 4"/>
 <text class="lbl" x="10" y="62">用户说话</text>
 <rect class="io" x="120" y="47" width="200" height="22" rx="4"/><text class="xs" x="220" y="62" text-anchor="middle">…最后一句</text>
 <text class="lbl" x="10" y="96">端点检测</text>
 <rect class="box dash" x="320" y="81" width="100" height="22" rx="4"/><text class="xs" x="370" y="96" text-anchor="middle">判断说完</text>
 <text class="lbl" x="10" y="130">Muse LLM</text>
 <rect class="grey" x="420" y="115" width="125" height="22" rx="4"/><text class="xs" x="482" y="130" text-anchor="middle">首 token</text>
 <rect class="grey" x="545" y="115" width="475" height="22" rx="4" opacity=".55"/><text class="xs" x="780" y="130" text-anchor="middle">边想边流式输出</text>
 <text class="lbl" x="10" y="164">语音 token</text>
 <rect class="violet" x="545" y="149" width="475" height="22" rx="4"/>
 <g stroke="var(--violet)" stroke-width="1"><line x1="560" y1="152" x2="560" y2="168"/><line x1="575" y1="152" x2="575" y2="168"/><line x1="590" y1="152" x2="590" y2="168"/><line x1="605" y1="152" x2="605" y2="168"/><line x1="620" y1="152" x2="620" y2="168"/><line x1="635" y1="152" x2="635" y2="168"/></g>
 <text class="xs" x="800" y="164" text-anchor="middle">比实时快，提前攒出未来几百 ms</text>
 <text class="lbl" x="10" y="198">Avatar DiT</text>
 <rect class="grey" x="120" y="183" width="10" height="22"/><rect class="grey" x="280" y="183" width="10" height="22"/><rect class="grey" x="440" y="183" width="10" height="22"/>
 <text class="xs" x="205" y="223" text-anchor="middle">待机 / 倾听动作持续生成</text>
 <rect class="blue" x="580" y="183" width="12" height="22"/><rect class="blue" x="740" y="183" width="12" height="22"/><rect class="blue" x="900" y="183" width="12" height="22"/>
 <text class="xs" x="600" y="223">每块 8 帧，算 20 ms</text>
 <text class="lbl" x="10" y="250">音频解码</text>
 <rect class="box" x="580" y="235" width="12" height="22"/><rect class="box" x="740" y="235" width="12" height="22"/><rect class="box" x="900" y="235" width="12" height="22"/>
 <text class="lbl" x="10" y="284">编码 / 网络</text>
 <rect class="green dash" x="600" y="269" width="155" height="22" rx="4"/><text class="xs" x="677" y="284" text-anchor="middle">水印 · 编码 · 推流</text>
 <text class="lbl" x="10" y="318">手机播放</text>
 <rect class="blue" x="755" y="303" width="160" height="22" rx="4"/><text class="xs" x="835" y="318" text-anchor="middle">块 1 · 320 ms</text>
 <rect class="blue" x="915" y="303" width="105" height="22" rx="4" opacity=".7"/><text class="xs" x="967" y="318" text-anchor="middle">块 2 …</text>
 <g class="mono"><text x="120" y="348" text-anchor="middle">−400</text><text x="320" y="348" text-anchor="middle">0</text><text x="420" y="348" text-anchor="middle">200</text><text x="520" y="348" text-anchor="middle">400</text><text x="620" y="348" text-anchor="middle">600</text><text x="720" y="348" text-anchor="middle">800</text><text x="820" y="348" text-anchor="middle">1000</text><text x="920" y="348" text-anchor="middle">1200</text><text x="1015" y="348" text-anchor="end">ms</text></g>
 <line x1="120" y1="334" x2="1020" y2="334" stroke="var(--line)"/>
</svg>
<figcaption><b>图 5　一次回复的流式时间线（示意，各段时长为推断）。</b> 横轴以用户说完为 0。只有 870 ms 总数和“每块 8 帧、算 20 ms”来自博客。可以看到 Avatar 和音频解码只是时间线上的几个细条，大头在端点检测、LLM 首 token 和网络。</figcaption>
</figure>

### 9.2 870 ms 花在哪：视频几乎不占时间

[8.2 节](#82-870-ms-大致怎么分配)的表里粗估过：端点检测 100–300 ms，LLM 首 token 加语音首批 token 200–400 ms，Avatar 首块 30–60 ms，水印、编码、网络 50–150 ms <span class="tag i">推断·低</span>。视频部分只占 5% 左右。所以端到端延迟主要由对话侧决定，视频侧的目标是**不拖后腿**。

对话侧常见的几个提速手段（行业通用做法，Meta 没有公开 Muse 具体用了哪些）<span class="tag i">推断·中</span>：

- **预测式端点检测**：不是等用户静音 500 ms 再判断说完，而是用模型根据语义和语调提前判断“这句话说完了”，甚至在用户还没说完时就开始预先生成回答，说完了就直接用，没说完就丢掉。
- **LLM 流式输出**：LLM 一边生成，下游一边消费；回复的第一小段一出来语音就开始合成，不等整段回答。
- **语音模型的形态**：如果 Realtime Voice 是端到端的语音大模型（直接从对话生成语音 token），还能省掉“文本 → TTS”这一跳。新闻报道只确认了可以随时打断、有上百种音色，没有公开它是端到端还是 LLM + TTS 的级联。

### 9.3 一个容易忽略的点：视频流从来不停

<span class="tag b">博客</span> 说生成“随对话持续进行”，模型带着滚动窗口一直往下生成。<span class="tag i">推断·中</span> 这意味着用户说话时，Avatar 也在持续生成待机、倾听的画面（眨眼、轻微晃动），视频流和推流通道一直是热的。轮到它说话时，只是输入的语音 token 从“静音”变成了“有内容”，不存在“启动模型、建连接、加载参考图”这些冷启动开销。参考图 token 在会话开始时就已经算好放在 KV Cache 里了。

### 9.4 look-ahead 几乎是免费的

这是语音 token 驱动相对于麦克风音频驱动的一个大优势 <span class="tag i">推断·中</span>。人说话时嘴型比声音早，口型模型最好能看到未来几百毫秒的音频。

- 对比：公开的流式数字人论文 AvatarForcing [[15]](#ref-15)（浙大、快手可灵等，2026）用真实音频驱动，为了看未来要额外等 0.48 s，总延迟 0.51 s 里绝大部分就是这个 look-ahead。
- Muse 的音频是自己的语音模型生成的，而且生成得比播放快。所以生成第 n 块视频时，后面几百毫秒的 token 往往已经存在了，看未来**不额外增加延迟**，只有每次回复的第一块需要等一下。博客没说用没用，但从设计上看很顺手。

### 9.5 算力账：一张卡 12 路是怎么算出来的

- 单路：每 320 ms 的播放量只需要 20 ms 计算 <span class="tag b">博客</span>，即 16 倍实时余量。
- 12 路：12 × 20 ms = 240 ms，占 320 ms 的 75% <span class="tag i">推断</span>。剩下 25% 留给批处理调度和截止时间抖动。这和博客“latency-aware 动态 batching”对得上：要在保证每一路都不超过 320 ms 截止时间的前提下，尽量把 GPU 填满。
- 为什么 2 步就停、不追 1 步：视频侧已经只占 870 ms 的几十毫秒了，再砍一步对用户感受几乎没影响，主要收益是成本。扎克伯格在 10 月财报会上提到 Muse 还没全球推出是因为算力太贵（据 PPC Land 转述 [[19]](#ref-19)），说明现在的优化重点是吞吐和成本，不是延迟。

### 9.6 和公开的实时数字人系统对比

| 系统 | 机构 | 步数 | 速度 / 延迟 | 音频条件 |
| --- | --- | --- | --- | --- |
| **Muse Realtime Avatar** | Meta | 2（无 CFG） | 2.5 ms/帧（GB200），端到端 870 ms，448×768@25fps | 语音模型的 VQ token |
| AvatarForcing [[15]](#ref-15) | 浙大 / 快手可灵等 | 1 | 34 ms/帧，延迟 0.51 s（含 0.48 s look-ahead），832×480@25fps | 流式 Wav2Vec |
| LiveTalk [[16]](#ref-16) | 上海交大 GAIR 等 | 4 | 首帧 0.33 s，24.8 fps，512×512；多轮平均每轮 1.16 s | Qwen3-Omni 流式语音输出 |
| FlowAct-R1 [[17]](#ref-17) | 字节跳动 | 3 | 首帧约 1.5 s（A100），480p@25fps，FP8 | Whisper 特征 |

这几篇都不是 Meta 的，也都没有提到 Muse，放在这里只是作为同类技术的参照。它们的共同点和 Muse 一致：双向教师蒸馏成少步因果学生（Self-Forcing / DMD 系），参考图做 attention sink，滚动 KV Cache，DiT 和 VAE 解码流水线并行。Muse 领先的地方在于每帧算力低一个数量级（FP4 + 2 步 + 大量 kernel 工程），以及用语音 token 而不是音频特征，省掉了音频编码器和 look-ahead 等待。LiveTalk 是最接近 Muse 整体形态的公开系统：同样是“语音大模型流式输出 → 视频模型”的级联。

### 9.7 哪些是确定的，哪些还不知道

- **确定**：token 级流式共享、每块 8 帧 20 ms、870 ms 端到端、2 步因果学生、12 路 / GB200、可随时打断、上百种音色。
- **没有公开**：Realtime Voice 是端到端还是级联、语音 token 的码率和码本、是否用 look-ahead、端点检测怎么做、推流协议。Meta 没有发论文或模型卡，新闻报道里也没有研究员的采访细节。

## 10. 口型、表情与肢体

- **口型** <span class="tag b">博客</span> 靠共享 token 流实现音、唇、表情同步，lip sync 维度优于 Runway Characters 和 HeyGen LiveAvatar。<span class="tag i">推断</span> 没有显式 viseme（视素，见[音频驱动篇第 3.4 节](/deep-learning/audio-driven-lipsync/#34-音素视素与协同发音)）/ blendshape / 3DMM（见[数字人基础篇第 4.3 节](/deep-learning/talking-head-basics/#43-为什么是-pca基底与系数的分布)），是 DiT 从 token 到像素端到端学的。教师双向能看到未来音频，学到了提前张嘴等协同发音规律，蒸馏后学生继承这种分布。
- **表情 / 情绪** <span class="tag b">博客</span> token 携带 delivery，表情强度随说话方式变化；没有显式情绪控制接口。
- **肢体** <span class="tag b">博客</span> 全身插画会做手势、换姿态。<span class="tag i">推断·高</span> 同样没有骨骼 / SMPL 中间表示，手势是从大量带音频的人体视频中隐式学到的 co-speech gesture 分布。mannerism 维度对 Runway 打平，说明这里还不是强项。
- **沉默 / 倾听** <span class="tag i">推断</span> 无语音时 token 流应是静音 token，模型生成眨眼、轻微晃动等 idle 动作。是否对用户说话做“倾听反应”博客没说；Meta FAIR 的 Seamless Interaction [[13]](#ref-13) 专门研究过双人对话中的倾听行为。

## 11. 训练数据（博客完全未提，以下全为推断）

1. **视频基座预训练** <span class="tag i">高</span>：能让动物、物体、插画“说话”，说明底座是在海量通用视频上预训练的 image-to-video 模型（Meta 有 Movie Gen [[7]](#ref-7)，以及 MoCha [[9]](#ref-9) 这类语音驱动角色的工作），而不是只在人脸数据上训练的专用模型。
2. **说话人 / 全身说话视频** <span class="tag i">高</span>：数千到数万小时带同步音频的单人视频（访谈、vlog、讲课），覆盖头肩到全身；需要过滤 A/V 不同步、多人、镜头切换、字幕遮挡。
3. **Meta 自有对话数据** <span class="tag i">中</span>：FAIR 2025 年开源的 Seamless Interaction 数据集（4000+ 小时面对面双人对话 [[13]](#ref-13)）正好覆盖自然对话中的表情、手势、倾听反应。
4. **风格化数据** <span class="tag i">中</span>：动漫 / 插画 / 3D 角色的说话视频或合成数据。
5. **条件构造**：所有训练视频的音频都要过一遍 Muse Voice 的 tokenizer 得到 VQ token。
6. **蒸馏阶段**：DMD / Self-Forcing 主要依赖教师分布，基本不需要配对真实视频（DMD2 [[4]](#ref-4) 可额外加 GAN 损失，用少量真实数据提升质量）。

## 12. 效果与评测

<span class="tag b">博客</span> 本节内容都来自博客 [[1]](#ref-1)。

- 对比 Runway Characters、HeyGen LiveAvatar，各自用原生实时通话产品，评测者进行 2–3 分钟对话，身份匹配。
- 总体偏好：**78% vs 22%**（对 Runway），**88% vs 12%**（对 HeyGen）。
- 面部表现力、动作自然度、口型、角色保持、小动作各维度全部领先，只有 mannerism 对 Runway 统计上打平。
- 评测图和示例视频见 [原文](https://research.meta.ai/blog/bringing-your-muse-to-life)。

## 13. 相关工作

| 工作 | 关系 |
| --- | --- |
| CausVid [[5]](#ref-5) | 博客未提。双向教师 → 块因果少步学生的 DMD 蒸馏框架，Muse 的直接方法来源 |
| Self-Forcing [[6]](#ref-6) | 自生成上下文训练，解决自回归漂移；博客点名使用 |
| DMD [[3]](#ref-3) / DMD2 [[4]](#ref-4) | 分布匹配蒸馏 + CFG 蒸馏；博客点名使用 |
| Meta MoCha [[9]](#ref-9) | 语音 + 文本驱动的 talking characters，可能的技术前身 |
| Meta Movie Gen [[7]](#ref-7) | 视频基础模型与时空 VAE，可能的底座 |
| Seamless Interaction [[13]](#ref-13) | 双人对话动作数据与模型，可能的数据来源 |
| Audio2Photoreal [[12]](#ref-12) / Codec Avatars | 另一条路线：音频 → 3D 动作 → 神经渲染；Muse 没走这条 |
| OmniHuman [[10]](#ref-10)、Hallo3 [[11]](#ref-11) | 非实时的音频驱动 DiT 数字人，多条件 CFG 思路相似 |
| DynaForcing [[18]](#ref-18) | Self-Forcing + DMD 蒸馏数字人时的动作坍缩问题 |

DMD、Self-Forcing、CFG 蒸馏、4-bit 量化等技术的详细讲解见配套文章 [实时视频扩散的关键技术：DMD、Self-Forcing 与推理加速](/deep-learning/fast-video-diffusion/)。

## 14. 总结

下表把每个模块里博客写明的和本文推断的部分放在一起。

| 模块 | 博客明确 | 推断（可信度） |
| --- | --- | --- |
| 驱动信号 | 语音 token（VQs）同时送音频解码器和视频模型 | 码本数、码率、是否 look-ahead（中） |
| 主干网络 | 音频驱动 Diffusion Transformer，块因果 | 视频 VAE 压缩率、2–5B 参数、交叉注意力注入语音（中 / 低） |
| 长时间生成 | 参考媒体 + 滚动窗口，固定长度 KV Cache，memory-aware 位置编码 | RoPE 时间索引按窗口重映射（中） |
| 蒸馏 | 40 步三路 CFG 双向教师 → 2 步无 CFG 因果学生，Self-Forcing + DMD，偏好 55% : 45% | CausVid 式 ODE 初始化（中） |
| 推理工程 | 4-bit QAT、CUDA Graph、融合 kernel、cache-aware routing、动态 batching；每块 20 ms，12 路 / GB200 | 4-bit 贡献了 8 倍吞吐的大头（中） |
| 端到端延迟 | 约 870 ms | 视频侧只占几十毫秒，瓶颈在端点检测和 LLM 首 token（低） |
| 训练数据 | 无 | 通用视频预训练 + 说话人视频 + 对话数据（高 / 中） |

## 15. 自检

1. Muse 为什么用语音 token 而不是波形或 wav2vec 特征驱动视频？有什么代价？
2. 每块 8 帧、25 fps，生成一块的时间上限是多少？博客报告的单会话计算时间对应多少倍实时余量？
3. 教师每块要多少次网络调用？学生呢？分别是怎样算出来的？
4. 按“时间 4×、空间 8×、16 通道、2×2 patch”的假设，一块 8 帧有多少个视频 token？
5. 参考图 token 在注意力里起什么作用？为什么它不随会话变长而占用更多计算？
6. “memory-aware 位置编码”最可能解决什么问题？如果不处理会怎样？
7. 为什么 DMD 蒸馏出的学生推理时不需要 CFG？
8. Self-Forcing 解决的是什么问题？它和 DMD 是什么关系？
9. 870 ms 端到端延迟里，视频生成大约占多少？为什么说“蒸馏到 2 步就够了”？
10. 相对于 AvatarForcing 这类用麦克风音频驱动的系统，Muse 的 look-ahead 为什么几乎不增加延迟？

<details>
<summary>参考答案</summary>
<ol>
<li>语音 token 一出来就能同时给音频解码器和视频模型，省掉波形解码和音频编码器的延迟；两路来自同一个 token 序列，天然同步；token 已经编码了音素和韵律。代价是视频模型和语音 tokenizer 绑定，换语音模型要重训条件分支（推断）。</li>
<li>$$8/25 = 0.32$$ 秒，即 320 ms。单会话每块 20 ms，$$320/20 = 16$$ 倍余量。</li>
<li>教师 40 步 × 每步 3 次（三路 CFG）= 120 次；学生 2 步 × 1 次 = 2 次，减少 60 倍。</li>
<li>8 帧 → 2 个 latent 帧，每帧 96×56 → patch 后 48×28 = 1344 个 token，一块 2688 个 token。</li>
<li>参考 token 放在 KV Cache 最前面，每一块都能 attend 到，相当于身份锚点（attention sink），保证跨轮次外观一致。它只在会话开始时算一次 K/V，之后只读不写，而历史窗口只保留最近 W 块，所以总长度固定。</li>
<li>对话可以持续很久，如果 RoPE 用全局帧号，位置索引会远远超出训练时见过的范围，画面会崩。按窗口重映射后，窗口内的位置始终落在训练范围内（推断）。</li>
<li>CFG 只用在教师（real score）一侧，学生匹配的是“带 guidance 的分布”，所以学生一次调用直接输出带 guidance 效果的结果。</li>
<li>解决自回归生成的 exposure bias：训练时上下文是真实视频，推理时是自己生成的、带误差的帧，误差会逐块累积。Self-Forcing 是产生训练样本的方式（训练时按推理方式逐块 rollout），损失仍然是 DMD。</li>
<li>粗估 30–60 ms，约 5%；端到端延迟主要由端点检测、LLM 首 token 和网络决定。再从 2 步砍到 1 步，对延迟几乎没有影响，收益主要是成本。</li>
<li>语音 token 由 Muse 自己的语音模型生成，生成速度快于播放速度，生成第 n 块视频时后面几百毫秒的 token 往往已经存在；麦克风音频只能实时到达，看未来就必须等。</li>
</ol>
</details>

## 16. 要点回顾

- Muse 实时数字人是一个直接在视频 latent 空间生成画面的音频驱动块因果 DiT，不经过 3D 人脸或骨骼动画。
- **token 级耦合**：同一条语音 token 流同时驱动声音和画面，延迟低、天然同步；只要自己控制 TTS 就可以借鉴。
- **质量来自教师，速度来自蒸馏**：40 步三路 CFG 的双向教师，用 Self-Forcing + DMD 蒸馏成 2 步无 CFG 的因果学生，网络调用减少 60 倍，偏好反而略高。
- **有界上下文 + 参考锚点**是无限长生成的关键：KV Cache 只留参考和最近几块，位置编码要专门处理。
- **推理工程**：4-bit QAT、CUDA Graph、融合 kernel 和动态 batching 让每块只要 20 ms，一张 GB200 跑 12 路。
- **端到端延迟瓶颈在对话侧**，视频侧做到 2 步以后更多是吞吐和成本问题。
- **开放问题**：语音 token 码率与码本结构、是否有 look-ahead、是否建模倾听状态、参数量、VAE 压缩率、训练数据规模。
- **易错点**：博客只给了结论性的数字，架构细节、形状、参数量和训练数据全部是推断，引用时要区分“博客”和“推断”；Self-Forcing 不是新的损失，而是产生训练样本的方式；8 帧对应 2 个 latent 帧只是按常见 VAE 配置的估算。

<p class="meta">图均为自绘示意，非 Meta 官方。</p>
