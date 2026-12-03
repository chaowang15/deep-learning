---
date: 2026-12-02 14:30:00 -0800
tags: [Diffusion, DiT, KV Cache, Self-Forcing, Distillation, "Video & Avatar"]
keywords: >-
  open-source real-time avatar, streaming audio-driven talking head, SoulX-FlashHead, AURA, Kyutai, LiveTalk, Anchor-Heavy Identity Sinks, LiveAvatar, History Corrupt, timestep-forcing, Timestep-forcing Pipeline Parallelism, SoulX-FlashTalk, Wan2.1 1.3B, Wan2.1 14B, rolling KV cache, attention sink, RoPE re-indexing, Rolling RoPE, causal 3D VAE, first-frame latency, DiT VAE pipeline, 16GB consumer GPU, FP8, NVFP4.
summary: >-
  把 Muse 博客里“推断”的黑盒，用 2025–2026 年的开源流式数字人逐个打开：SoulX-FlashHead、Kyutai AURA、GAIR LiveTalk、LiveAvatar 和 SoulX-FlashTalk 的架构对比；1.3B 和 14B 的参数、算力、KV Cache 显存手算，以及 16GB 消费级显卡和 48–80GB 服务器卡的分工；参考锚点怎样注入（concat、KV sink、cross-attn）；滚动 KV Cache 为什么必须做 RoPE 重映射；LiveAvatar 为什么故意在 KV Cache 里存带噪历史；块大小、1+4k 对齐、因果 3D VAE 与 DiT/VAE 异步流水线对首帧延迟的影响。附一个 CPU 几秒跑完的玩具仿真，并给出面向中小规模与单卡部署、基于 Wan 2.1 1.3B 的选型结论。
layout: note
title: "开源实时数字人架构深挖：从 Muse 推断到 AURA、LiveTalk、FlashHead 与 LiveAvatar"
description: "Deep dive into open-source real-time audio-driven avatars (SoulX-FlashHead, Kyutai AURA, GAIR LiveTalk, LiveAvatar, SoulX-FlashTalk): 1.3B vs 14B hardware math, reference sinks, rolling KV cache with RoPE re-indexing, History Corrupt noisy KV cache, causal 3D VAE and DiT/VAE pipelining, plus a CPU toy simulation."
---

<style>
.rao{margin:1.6em 0}
.rao svg{width:100%;height:auto;display:block}
.rao img{width:100%;height:auto;display:block}
.rao figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.rao svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
.rao svg .sm{font-size:11.5px;fill:#667085}
.rao svg .xs{font-size:10.5px;fill:#667085}
.rao svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#667085}
.rao svg .lbl{font-size:13px;font-weight:600}
.rao svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.rao svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.rao svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.rao svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.rao svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.rao svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.rao svg .red{fill:#f9e4e1;stroke:#b3402f;stroke-width:1.5}
.rao svg .dash{stroke-dasharray:5 4}
.rao svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.rao svg .arr.a{stroke:#2f5d8a} .rao svg .arr.w{stroke:#b5651d} .rao svg .arr.g{stroke:#3f7a4f} .rao svg .arr.v{stroke:#6a4c93} .rao svg .arr.r{stroke:#b3402f}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b3402f" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 开源实时数字人架构深挖：从 Muse 推断到 AURA、LiveTalk、FlashHead 与 LiveAvatar

[Muse Realtime Avatar 技术解析](/deep-learning/muse-realtime-avatar/)把 Meta 那篇没有论文的博客拆成了一张架构图，但图里最关键的几处——参考图是不是 attention sink、“memory-aware 位置编码”（见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）到底是什么、块大小为什么是 8 帧、历史缓存存的是什么——都标着“推断”。[快速视频扩散篇](/deep-learning/fast-video-diffusion/)讲了这类系统共用的训练配方（DMD、Self-Forcing、因果化），但没有落到具体的数字人系统上。

2025 年底到 2026 年，有一批开源工作把这些细节摊开了：SoulX-FlashHead、Kyutai AURA、GAIR LiveTalk、LiveAvatar 和 SoulX-FlashTalk。它们有论文、有代码、有权重，可以逐项核对 Muse 的“推断”。本文是实时数字人系列的第 1 篇：先对比这几个系统，再把五个最关键的机制逐个讲透——1.3B 与 14B 的真实差异和硬件门槛、参考锚点怎么注入、滚动 KV Cache（见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)） 为什么必须重映射 RoPE（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）、LiveAvatar 为什么故意存带噪历史、因果分块和流式 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)） 怎样决定首帧延迟——最后落到一个具体问题：如果要针对特定说话人微调、并在单张 16GB 消费级显卡上实时推理，该选哪个基座。

## 参考资料

本文主要参考 AURA [[1]](#ref-1)、LiveAvatar [[2]](#ref-2)、LiveTalk [[3]](#ref-3)、SoulX-FlashHead [[4]](#ref-4) 和 SoulX-FlashTalk [[5]](#ref-5) 五篇开源数字人论文，底座是 Wan [[6]](#ref-6)；正文中用 [n] 标注具体出处。数字和结论凡是来自论文或官方仓库的都标了出处，凡是我自己手算或估算的会明确写“手算”或“估算”，没有实测的不当作结论。

- <a id="ref-1"></a>**[1] AURA**：Nathaniel Cohen, Nicolas Dufour, Amélie Royer, Alasdair Newson, Patrick Pérez. *AURA: AUdio-dRiven streaming Avatar*. arXiv 2026（BMVC 2026）. [arXiv:2611.26540](https://arxiv.org/abs/2611.26540)，[代码](https://github.com/kyutai-labs/aura)，[权重](https://huggingface.co/kyutai/AURA-1.3B)。1.3B / 5B 两个规格，Mimi 语音特征、块因果、滚动 KV Cache、两阶段蒸馏。权重许可证是 CC BY-NC 4.0（非商用）。
- <a id="ref-2"></a>**[2] LiveAvatar**：Live Avatar 团队（Alibaba Quark）. *Live Avatar: Streaming Real-time Audio-Driven Avatar Generation with Infinite Length*. ECCV 2026. [arXiv:2512.04677](https://arxiv.org/abs/2512.04677)，[项目页](https://liveavatar.github.io/)，[代码](https://github.com/Alibaba-Quark/LiveAvatar)。14B，History Corrupt、Adaptive Attention Sink、Rolling RoPE、TPP。
- <a id="ref-3"></a>**[3] LiveTalk**：Ethan Chern, Zhulin Hu, Bohao Tang, Jiadi Su, Steffi Chern, Zhijie Deng, Pengfei Liu. *LiveTalk: Real-Time Multimodal Interactive Video Diffusion via Improved On-Policy Distillation*. 2025.12. [arXiv:2512.23576](https://arxiv.org/abs/2512.23576)，[代码](https://github.com/GAIR-NLP/LiveTalk)。4 步因果、Anchor-Heavy Identity Sinks、Qwen3-Omni 作为说话端。
- <a id="ref-4"></a>**[4] SoulX-FlashHead**：Soul AI Lab. *SoulX-FlashHead: Oracle-guided Generation of Infinite Real-time Streaming Talking Heads*. 2026. [arXiv:2602.07449](https://arxiv.org/abs/2602.07449)，[代码](https://github.com/Soul-AILab/SoulX-FlashHead)。1.3B，Lite / Pro 两个版本，Temporal Audio Context Cache、Oracle-Guided Bidirectional Distillation。
- <a id="ref-5"></a>**[5] SoulX-FlashTalk**：Soul AI Lab. *SoulX-FlashTalk: Real-Time Infinite Streaming of Audio-Driven Avatars via Self-Correcting Bidirectional Distillation*. 2025.12. [arXiv:2512.23379](https://arxiv.org/abs/2512.23379)，[代码](https://github.com/Soul-AILab/SoulX-FlashTalk)。14B，块内双向注意力、自校正蒸馏。
- <a id="ref-6"></a>**[6] Wan**：Team Wan. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)，[代码](https://github.com/Wan-Video/Wan2.1)。上面几乎所有系统的底座：1.3B 和 14B 两个规格、因果 3D VAE、DiT 结构。
- <a id="ref-7"></a>**[7] Self-Forcing 及后续**：Xun Huang 等. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009)；Self-Forcing++：[arXiv:2510.02283](https://arxiv.org/abs/2510.02283)。滚动 KV Cache、“干净 KV Cache 刷新”这些做法的来源，详见[快速视频扩散篇第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)。
- <a id="ref-8"></a>**[8] Attention Sink**：Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)。在 LLM 里观察到“保留开头几个 token 的 KV 就能稳住无限长流式生成”。
- <a id="ref-9"></a>**[9] RoPE**：Jianlin Su 等. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)。
- <a id="ref-10"></a>**[10] Mimi / Moshi**：Alexandre Défossez 等. *Moshi: a speech-text foundation model for real-time dialogue*. 2024. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)。AURA 用的流式语音 codec Mimi 来自这里。
- <a id="ref-11"></a>**[11] LTX-Video**：Yoav HaCohen 等. *LTX-Video: Realtime Video Latent Diffusion*. 2024. [arXiv:2501.00103](https://arxiv.org/abs/2501.00103)。FlashHead Lite 用的高压缩率视频 VAE。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | Muse 博客里哪些是“推断”；开源系统能核对哪几项 |
| 2 | 符号约定 | 块、sink、窗口、RoPE 偏移、噪声水平 |
| 3 | 五个开源系统速览 | 对比表：底座、步数、历史、参考注入、速度；FlashHead 是“另一条路” |
| 4 | 1.3B 与 14B：架构差异与硬件门槛 | 参数、算力、KV Cache 显存手算；16GB 消费卡与服务器卡的分工 |
| 5 | 参考锚点与身份注入 | concat、KV sink、cross-attn 三种注入的代价；AHIS、AAS |
| 6 | 滚动 KV Cache 与 RoPE 时间位置重映射 | 为什么不重映射会崩；三种重映射方案 |
| 7 | 干净 KV Cache 与 History Corrupt | 误差递推；为什么带噪历史反而不累积误差；仿真 |
| 8 | 因果分块、流式因果 3D VAE 与异步流水线 | 1+4k 对齐；块大小与首帧延迟；DiT/VAE 并行；TPP |
| 9 | 面向中小规模与单卡部署的选型 | 为什么 Wan 2.1 1.3B 系是最佳基座；训练与部署分工 |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **DiT 与 Flow Matching**：视频扩散模型是“VAE + DiT + Flow Matching”。见 [DiT 篇第 3 节](/deep-learning/dit/#3-整体结构和前向过程)、[Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)。
- **DMD、Self-Forcing、因果化**：少步蒸馏、块因果注意力、训练时按推理方式 rollout。见[快速视频扩散篇](/deep-learning/fast-video-diffusion/)，尤其是第 4 节（DMD）、第 6 节（Diffusion Forcing 与 CausVid）和第 7 节（Self-Forcing）。
- **KV Cache**：缓存历史的 K、V，每步只算新 token。见[高效推理第 3 节](/deep-learning/efficient-inference/#3-kv-cache)。
- **RoPE**：按位置旋转 Q 和 K，让注意力分数只依赖相对位置。见 [Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)。第 6 节会用到它的频率结构。
- **Muse 的架构图**：本文反复和它对照。见 [Muse 解析第 4 节](/deep-learning/muse-realtime-avatar/#4-网络架构逐模块拆解)、[第 6 节](/deep-learning/muse-realtime-avatar/#6-因果分块kv-cache-与-memory-aware-位置编码)和[第 9.6 节](/deep-learning/muse-realtime-avatar/#96-和公开的实时数字人系统对比)。

## 1. 背景

### 1.1 Muse 博客留下的黑盒

Muse 解析里有六处判断是推断，不是博客原文。它们现在都可以拿开源工作来核对：

| Muse 里的推断 | 可信度 | 开源工作给出的证据 | 本文哪一节 |
|---|---|---|---|
| 参考图 token 常驻 KV Cache，充当“身份锚点 / attention sink” | 中 | AURA、LiveAvatar、LiveTalk 都是这样做的；FlashHead 是例外，用通道拼接 | 第 5 节 |
| “memory-aware 位置编码”是把 RoPE 的时间索引相对窗口重映射 | 中 | LiveAvatar 的 Rolling RoPE、AURA 的周期重索引和位置截断，都是为了这件事 | 第 6 节 |
| 历史缓存是某种 Self-Forcing 式的缓存 | 低 | Self-Forcing 存干净缓存；LiveAvatar 反其道存带噪缓存，AURA 也不额外做干净刷新 | 第 7 节 |
| 块大小 8 帧是延迟和质量的折中 | 低 | 开源系统都用 3–4 个 latent 帧一块；LiveAvatar 做了 1、2、3 个 latent 的消融 | 第 8 节 |
| DiT 和 VAE 解码流水线并行 | 中 | LiveAvatar 把 VAE 单独放一张卡；AURA 的实测吞吐暗示它没做并行 | 第 8 节 |
| 语音 token 而不是 Wav2Vec 特征驱动 | 中 | AURA 用 Mimi 的第一层语义 latent 做 cross-attn，是目前最接近的公开做法 | 第 3 节 |

### 1.2 先看一个最小的直觉：流式生成像“一直写一篇不能回头改的长文”

块因果数字人每次只生成约 1 秒的画面，然后把它当成“已经发生的历史”，接着生成下一块。这和 LLM 逐 token 生成很像，但有三点不同，也正是本文要讲的三个难题：

1. **身份会丢。** 一个人说话说了五分钟，脸要还是同一张脸。LLM 的“开头几个 token 不能丢”在这里变成“参考图不能丢”，这就是 sink（第 5 节）。
2. **位置会越界。** 视频模型是在几秒的片段上训练的，位置编码只见过很小的范围。推理时位置索引一直增长，sink 离当前块越来越远，远到训练时从没见过（第 6 节）。
3. **误差会滚雪球。** 每一块生成都有小瑕疵。如果下一块把上一块的细节原样“抄”过去，瑕疵就一代代放大（第 7 节）。

再加上一个工程问题：怎样让 DiT、VAE 和网络传输排成流水线，使首帧又快又不卡（第 8 节）。

### 1.3 读完应该知道什么

读完本文，应该能说清：这五个系统分别在“1.3B / 14B”“有无 KV Cache”“参考怎么注入”“历史怎么存”四个维度上的选择；为什么 14B 的 KV Cache 一项就能超过一张 16GB 的卡，而 1.3B 全部放进去还有富余；为什么不重映射 RoPE，sink 的注意力几分钟内就会塌掉；History Corrupt 为什么不矛盾——它不是在“故意变差”，而是把历史里不可信的高频细节过滤掉，把身份交给干净的 sink；以及对需要针对特定说话人微调的中小规模项目，为什么 Wan 2.1 1.3B 系是更合理的基座。第 6、7 节配了一个 CPU 几秒跑完的玩具仿真（[streaming_kv_sim.py](https://github.com/chaowang15/deep-learning/blob/main/code/avatar/streaming_kv_sim.py)），它只演示机制，不复现任何论文。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$b$$ | 一块包含的 latent 帧数（AURA 4，LiveAvatar、LiveTalk 3） | `b` | 标量 |
| $$P$$ | 每个 latent 帧的 token 数，$$P = \frac{H}{16}\cdot\frac{W}{16}$$（Wan VAE 8×8 压缩再 2×2 patchify） | `P` | 标量 |
| $$N_q,\ N_k$$ | 一次前向的 query 数、key 数：$$N_q = bP$$，$$N_k = (s+w+b)P$$ | | 标量 |
| $$s,\ w$$ | sink 占的 latent 帧数、滚动窗口占的 latent 帧数 | | 标量 |
| $$L,\ d$$ | DiT 层数、宽度 | | 标量 |
| $$K$$ | 每块去噪步数（4） | | 标量 |
| $$\omega_k$$ | RoPE 第 $$k$$ 个旋转对的角频率 | `OMEGA` | `(22,)` |
| $$\Delta$$ | key 位置减 query 位置（时间轴，单位 latent 帧） | `delta` | |
| $$\Delta_0$$ | 训练时 sink 超前当前块的偏移（AURA 为 10–40） | | 标量 |
| $$t$$ | 噪声水平，$$x_t=(1-t)x+t\epsilon$$（Wan 的 flow matching 约定，$$t=1$$ 是纯噪声） | `t` | 标量 |
| $$e_n$$ | 第 $$n$$ 块外观细节相对真值的误差 | `e` | `(D,)` |
| $$\sigma$$ | 缓存里注入的噪声强度（玩具模型里的高斯标准差） | `sigma` | 标量 |
| $$w_c,\ w_s$$ | 下一块对“缓存”和“sink”的依赖权重 | | 标量 |
| TTFF | 首帧延迟（time to first frame） | | 秒 |

与[快速视频扩散篇](/deep-learning/fast-video-diffusion/#2-符号约定)的记号一致：$$x_t=\alpha_t x+\sigma_t\epsilon$$ 在直线路径下取 $$\alpha_t=1-t$$、$$\sigma_t=t$$。

## 3. 五个开源系统速览

### 3.1 对比表

下表的数字都来自各自的论文或官方仓库（“未核实”表示我没有在论文或仓库里找到明确说法）。

| | SoulX-FlashHead [[4]](#ref-4) | AURA [[1]](#ref-1) | LiveTalk [[3]](#ref-3) | LiveAvatar [[2]](#ref-2) | SoulX-FlashTalk [[5]](#ref-5) |
|---|---|---|---|---|---|
| 规模 / 底座 | 1.3B，Wan2.1-T2V-1.3B | 1.3B（Wan2.1-T2V-1.3B）、5B（Wan2.2-5B 系的 TalkVerse） | 1.3B 级，对比基线是 OmniAvatar-1.3B | 14B（WanS2V 结构） | 14B（InfiniteTalk 系） |
| 去噪步数 | 未核实 | 4 | 4（每块 3 个 latent 帧） | 4（消融了 2 步） | 未核实（DMD 蒸馏） |
| 块内注意力 | 未核实 | 块内双向、块间因果 | 块内双向、块间因果 | 块内双向、块间因果 | 块内双向 |
| 历史怎么带 | **motion frames**（无 KV Cache） | 滚动 KV Cache：首块 + 最近 1 块 | 干净 KV 预填；sink 3 块 + 滚动 2 块 | 滚动 KV Cache，**存带噪历史** | motion frames |
| 参考怎么注入 | 参考 latent 与输入噪声**按通道拼接** | 参考帧在序列里，RoPE 位置固定超前于生成前沿 | sink（AHIS） | sink 帧，可替换为自己生成的首块（AAS） | cross-attn（CLIP + VAE 特征） |
| 音频 | Wav2Vec，8 秒音频上下文缓存 | Mimi 第一层语义 latent（512 维）+ cross-attn | Qwen3-Omni 流式语音输出 | 未核实 | Wav2Vec（中文定制版） |
| 速度 | Lite：4090 上 96 fps，可 3 路并发 25+ fps；Pro：4090 上 10.8 fps，实时需 2×5090 | 1.3B：H100 上端到端 20.7 fps（16 Hz 回放，576p）；5B：9.7 fps（720p） | 24.82 fps，首帧 0.33 s | 5×H100 上 45.2 fps，TTFF 1.21 s | 8×H800 上 32 fps，启动延迟 0.87 s |
| 长视频手段 | Oracle 引导蒸馏 | 滚动缓存 + RoPE 重索引 / 截断 | AHIS | History Corrupt + AAS + Rolling RoPE，验证到 10,000 秒 | 多步回溯自校正 |

几点需要说明：

- **FlashHead 和另外四个不是一条技术路线。** 它没有 KV Cache，历史靠 motion frames（上一块末尾的几帧作为条件），参考靠通道拼接。它和 AURA、LiveTalk 同属“Wan 2.1 1.3B 系”，但在“怎么带历史”上完全不同。把它放进“1.3B 基座”这个类别没问题，但不要把它当成滚动 KV Cache 的例子。
- **AURA 和 Muse 最接近。** 块因果、少步学生、滚动 KV Cache、参考锚点、语音 codec 特征、DMD 蒸馏，几乎一一对应。Muse 博客里的“语音 token”最合理的开源对应就是 AURA 用的 Mimi（12.5 Hz 的流式语音 codec [[10]](#ref-10)）的第一层语义 latent。
- **LiveTalk 是级联形态。** 它把“思考 + 说话”交给语音大模型（Qwen3-Omni），视频模型只负责把流式语音渲染成画面，和 [Muse 解析第 9.6 节](/deep-learning/muse-realtime-avatar/#96-和公开的实时数字人系统对比)的判断一致。
- **14B 靠多卡。** LiveAvatar 的 45 fps 用了 5 张 H100（4 张做 DiT，1 张做 VAE）；FlashTalk 的 32 fps 用了 8 张 H800，单卡推理要 64GB 以上显存。两者都不是单机消费级方案。

### 3.2 一张图看清五个系统的“历史”和“参考”

<figure class="rao">
<svg viewBox="0 0 1040 360" role="img" aria-label="五个系统怎样带历史、怎样注入参考">
 <text class="lbl" x="20" y="24">带历史的方式</text>
 <rect class="green" x="20" y="36" width="300" height="140" rx="10"/>
 <text class="lbl" x="170" y="58" text-anchor="middle">滚动 KV Cache</text>
 <text class="sm" x="170" y="76" text-anchor="middle">AURA · LiveTalk · LiveAvatar（Muse 推断同类）</text>
 <rect class="violet" x="40" y="92" width="52" height="34" rx="5"/><text class="xs" x="66" y="113" text-anchor="middle">sink</text>
 <rect class="blue" x="110" y="92" width="52" height="34" rx="5"/><text class="xs" x="136" y="113" text-anchor="middle">历史块</text>
 <rect class="blue" x="168" y="92" width="52" height="34" rx="5"/><text class="xs" x="194" y="113" text-anchor="middle">历史块</text>
 <rect class="warm" x="238" y="92" width="62" height="34" rx="5"/><text class="xs" x="269" y="113" text-anchor="middle">当前块</text>
 <path class="arr g" d="M66 92 V82 H269 V90" marker-end="url(#ah-g)"/>
 <text class="xs" x="170" y="150" text-anchor="middle">缓存 K、V，不重算；窗口固定，显存恒定</text>
 <text class="xs" x="170" y="166" text-anchor="middle">代价：必须处理位置重映射（第 6 节）</text>
 <rect class="warm" x="340" y="36" width="300" height="140" rx="10"/>
 <text class="lbl" x="490" y="58" text-anchor="middle">motion frames</text>
 <text class="sm" x="490" y="76" text-anchor="middle">SoulX-FlashHead · SoulX-FlashTalk</text>
 <rect class="blue" x="360" y="92" width="76" height="34" rx="5"/><text class="xs" x="398" y="113" text-anchor="middle">上一块末尾 n 帧</text>
 <rect class="warm" x="470" y="92" width="150" height="34" rx="5"/><text class="xs" x="545" y="113" text-anchor="middle">当前块（重新编码 motion）</text>
 <path class="arr w" d="M436 109 H468" marker-end="url(#ah-w)"/>
 <text class="xs" x="490" y="150" text-anchor="middle">历史当成“已知帧”重新送进网络</text>
 <text class="xs" x="490" y="166" text-anchor="middle">代价：每块多算 motion 帧；无位置外推问题</text>
 <rect class="io" x="660" y="36" width="360" height="140" rx="10"/>
 <text class="lbl" x="840" y="58" text-anchor="middle">两条路线的共同点</text>
 <text class="sm" x="840" y="82" text-anchor="middle">都用 DMD 把教师蒸成少步学生</text>
 <text class="sm" x="840" y="102" text-anchor="middle">都在训练里模拟自己 rollout 的历史</text>
 <text class="sm" x="840" y="122" text-anchor="middle">（Self-Forcing / Self-Forcing++ 思路）</text>
 <text class="sm" x="840" y="148" text-anchor="middle">差别在“历史怎么存、存什么”</text>
 <text class="lbl" x="20" y="212">参考注入的方式</text>
 <rect class="violet" x="20" y="224" width="320" height="120" rx="10"/>
 <text class="lbl" x="180" y="246" text-anchor="middle">KV sink（序列里的一帧）</text>
 <text class="sm" x="180" y="266" text-anchor="middle">AURA · LiveTalk · LiveAvatar</text>
 <text class="xs" x="180" y="292" text-anchor="middle">参考 latent 的 K、V 常驻缓存，所有块都能看到</text>
 <text class="xs" x="180" y="310" text-anchor="middle">注意力里多 P 个 key；位置编码要照顾</text>
 <rect class="blue" x="360" y="224" width="320" height="120" rx="10"/>
 <text class="lbl" x="520" y="246" text-anchor="middle">通道拼接（concat）</text>
 <text class="sm" x="520" y="266" text-anchor="middle">SoulX-FlashHead</text>
 <text class="xs" x="520" y="292" text-anchor="middle">参考 latent 与噪声沿通道维拼起来</text>
 <text class="xs" x="520" y="310" text-anchor="middle">注意力零额外代价；要求空间对齐</text>
 <rect class="warm" x="700" y="224" width="320" height="120" rx="10"/>
 <text class="lbl" x="860" y="246" text-anchor="middle">cross-attention</text>
 <text class="sm" x="860" y="266" text-anchor="middle">SoulX-FlashTalk（CLIP + VAE 特征）</text>
 <text class="xs" x="860" y="292" text-anchor="middle">参考特征当 K、V，只有少量 token</text>
 <text class="xs" x="860" y="310" text-anchor="middle">便宜，但像素级细节保真度较差</text>
</svg>
<figcaption><b>图 1　五个开源系统在“历史”和“参考”两个维度上的选择。</b> 上排：历史用滚动 KV Cache 还是 motion frames；下排：参考用 KV sink、通道拼接还是 cross-attn。各系统的归属来自论文，“代价”一行是本文的分析。</figcaption>
</figure>

## 4. 1.3B 与 14B：真实的架构差异与硬件门槛

### 4.1 同一个结构，两种规模

Wan 2.1 的 1.3B 和 14B 是同一种 DiT 结构（自注意力、对文本的交叉注意力和两层 MLP，adaLN 调制，见 [DiT 篇第 5 节](/deep-learning/dit/#5-条件注入)），差别只在层数、宽度和头数。下面的配置我是按官方代码里的配置读的，请以仓库为准：

| | 1.3B | 14B |
|---|---|---|
| 层数 $$L$$ | 30 | 40 |
| 宽度 $$d$$ | 1536 | 5120 |
| 头数 $$h$$ / 每头维度 $$d_h$$ | 12 / 128 | 40 / 128 |
| MLP 隐层 | 8960 | 13824 |
| 参数量（手算） | 1.39B | 14.05B |
| 每 token 的 KV 大小（BF16，手算） | 180 KiB | 800 KiB |

“手算”：每层参数 ≈ 自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)） $$4d^2$$ + 交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)） $$4d^2$$ + MLP $$2\,d\cdot d_{ff}$$，乘以 $$L$$。1.3B：$$30\times(8\times1536^2+2\times1536\times8960)=1.39\text{B}$$；14B：$$40\times(8\times5120^2+2\times5120\times13824)=14.05\text{B}$$，和名字吻合。每 token 的 KV 大小是 $$2\cdot L\cdot d\cdot 2\ \text{字节}$$：1.3B 是 $$2\times30\times1536\times2=184{,}320\ \text{B}=180\ \text{KiB}$$，14B 是 $$2\times40\times5120\times2=800\ \text{KiB}$$。

两个规格的**每头维度都是 128**，所以 RoPE 的频率结构完全一样（第 6 节）；差异是宽度和层数带来的参数、算力、KV 显存。

两者另一个重要差别在**VAE 压缩率**。FlashHead 的 Lite 版换成了 LTX-Video 的 VAE [[11]](#ref-11)，空间 32×32、时间 8× 压缩，论文给出的像素与 token 比是 8192:1，约是 Wan VAE（4×8×8=256:1）的 32 倍 [[4]](#ref-4)。如果 DiT 不再额外 patchify（我的假设，论文没明说，见[ViT 和 CLIP 篇第 3.2 节](/deep-learning/vit-clip/#32-patch-embedding)），512×512 的一帧在 Wan 上是 $$32\times32=1024$$ 个 token，在 LTX 上是 $$16\times16=256$$ 个，再加上时间 8× 对 4×，同样一秒视频的 token 数少约 8 倍。这是 Lite 版在 4090 上能到 96 fps 的主要原因之一，另一个是它是 1.3B。

### 4.2 一块的算力与显存：手算

一块有 $$N_q=bP$$ 个 query，attend 到 $$N_k=(s+w+b)P$$ 个 key。线性层（QKV、输出、MLP）的 FLOPs 约为 $$2\cdot\text{参数量}\cdot N_q$$，注意力的 FLOPs 为

<span id="eq-1"></span>

$$
\text{FLOP}_{\text{attn}} = 4\,L\,N_q N_k\,d
\tag{1}
$$

（$$QK^\top$$ 和 $$AV$$ 各 $$2N_qN_kd$$。）

以 AURA 1.3B 为例（768×512，$$P=48\times32=1536$$，$$b=4$$，窗口里是首块 4 个 latent + 最近 1 块 4 个 latent + 当前块 4 个 latent，所以 $$N_k=12P$$）：

- 线性层：$$2\times1.3\text{e}9\times6144\approx16.0$$ TFLOP / 步；
- 注意力，式 (1)：$$4\times30\times6144\times18432\times1536\approx20.9$$ TFLOP / 步；
- 4 步一块：$$4\times(16.0+20.9)\approx147$$ TFLOP。

**注意力的计算量比线性层还大**，所以窗口里到底放几块是个很贵的决定：AURA 的消融里把滚动窗口从 1 块加到 2 块，FVD 只好了一点点，但身份和口型变差，同时吞吐下降 [[1]](#ref-1)。

和论文对一下：AURA 在 H100 上 DiT 单独 28.8 fps [[1]](#ref-1)，一块 16 帧（4 个 latent，每个 4 帧）要 $$16/28.8=0.56$$ s，对应有效算力 $$147/0.56\approx265$$ TFLOPS，约是 H100 稠密 BF16（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)） 峰值（约 990 TFLOPS，NVIDIA 官方规格）的四分之一强，是个合理的利用率。手算和论文对得上。

KV Cache 显存（BF16，一个噪声级别，手算）：

| 配置 | 每 latent 帧 token $$P$$ | 每 latent 帧 KV | 窗口 | KV 总量 |
|---|---|---|---|---|
| AURA 1.3B，768×512 | 1536 | 270 MiB | 12 个 latent 帧 | 3.2 GiB |
| LiveTalk 1.3B 级，512×512（我假设） | 1024 | 180 MiB | sink 3 块 + 滚动 2 块 + 当前块，共 18 个 latent 帧 | 3.2 GiB |
| LiveAvatar 14B，720×400 | $$45\times25=1125$$ | 0.86 GiB | 以 5 块（15 个 latent 帧）为例 | 12.9 GiB |

LiveAvatar 的窗口大小 $$w$$ 我没在正文里读到确切值，这里用 5 块只是为了说明量级。

### 4.3 硬件视角：16GB 消费卡与服务器卡

**消费级 16GB 显卡（例如 16GB 显存的桌面级 GPU）。** 支持 FP8 / FP4 的新一代消费级 GPU 原生带有对应的低精度张量核（见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)）。这一档显卡的显存约 16GB，显存带宽与低精度算力都明显低于数据中心卡，且厂商标称的 FP4 峰值通常含稀疏，稠密 FP8 / BF16 算力要低一档到两档。具体规格请以厂商官方资料为准。

<figure class="rao">
<svg viewBox="0 0 1040 330" role="img" aria-label="不同规模和精度在 16GB 显存里的预算">
 <text class="lbl" x="20" y="22">显存预算（GiB，估算）</text>
 <g class="xs">
  <line x1="200" y1="34" x2="200" y2="272" stroke="#667085"/>
  <line x1="472" y1="30" x2="472" y2="276" stroke="#b3402f" stroke-width="1.8" stroke-dasharray="6 4"/>
  <text x="472" y="292" text-anchor="middle" style="fill:#b3402f">16 GiB（消费级）</text>
 </g>
 <text class="sm" x="190" y="60" text-anchor="end">1.3B · BF16</text>
 <rect class="blue" x="200" y="44" width="44" height="26" rx="3"/><text class="xs" x="222" y="61" text-anchor="middle">2.6</text>
 <rect class="violet" x="244" y="44" width="54" height="26" rx="3"/><text class="xs" x="271" y="61" text-anchor="middle">3.2</text>
 <rect class="io" x="298" y="44" width="68" height="26" rx="3"/><text class="xs" x="332" y="61" text-anchor="middle">其他 4</text>
 <text class="xs" x="376" y="61">≈ 9.8，富余 6 GiB</text>
 <text class="sm" x="190" y="108" text-anchor="end">1.3B · FP8</text>
 <rect class="blue" x="200" y="92" width="22" height="26" rx="3"/><text class="xs" x="211" y="109" text-anchor="middle">1.3</text>
 <rect class="violet" x="222" y="92" width="27" height="26" rx="3"/><text class="xs" x="235" y="109" text-anchor="middle">1.6</text>
 <rect class="io" x="249" y="92" width="68" height="26" rx="3"/><text class="xs" x="283" y="109" text-anchor="middle">其他 4</text>
 <text class="xs" x="327" y="109">≈ 6.9，可并存别的模型（语音端、渲染）</text>
 <text class="sm" x="190" y="156" text-anchor="end">14B · BF16</text>
 <rect class="blue" x="200" y="140" width="476" height="26" rx="3"/><text class="xs" x="438" y="157" text-anchor="middle">权重 28</text>
 <rect class="violet" x="676" y="140" width="219" height="26" rx="3" style="opacity:.6"/><text class="xs" x="785" y="157" text-anchor="middle">KV 12.9</text>
 <text class="xs" x="905" y="157">≥ 41，单卡 80GB 才放得下</text>
 <text class="sm" x="190" y="204" text-anchor="end">14B · FP8</text>
 <rect class="blue" x="200" y="188" width="238" height="26" rx="3"/><text class="xs" x="319" y="205" text-anchor="middle">权重 14</text>
 <rect class="violet" x="438" y="188" width="110" height="26" rx="3" style="opacity:.6"/><text class="xs" x="493" y="205" text-anchor="middle">KV(FP8) 6.4</text>
 <rect class="io" x="548" y="188" width="68" height="26" rx="3" style="opacity:.6"/><text class="xs" x="582" y="205" text-anchor="middle">其他 4</text>
 <text class="xs" x="626" y="205">≈ 24，仍超出</text>
 <text class="sm" x="190" y="252" text-anchor="end">14B · FP4</text>
 <rect class="blue" x="200" y="236" width="119" height="26" rx="3"/><text class="xs" x="260" y="253" text-anchor="middle">权重 7</text>
 <rect class="violet" x="319" y="236" width="110" height="26" rx="3"/><text class="xs" x="374" y="253" text-anchor="middle">KV 6.4</text>
 <rect class="io" x="429" y="236" width="68" height="26" rx="3" style="opacity:.6"/><text class="xs" x="463" y="253" text-anchor="middle">其他 4</text>
 <text class="xs" x="507" y="253">≈ 17.4，勉强超出，且质量风险大</text>
</svg>
<figcaption><b>图 2　1.3B 与 14B 在 16GiB 显存里的预算（估算）。</b> 蓝色是权重，紫色是 KV Cache（取上一节的窗口，FP8 缓存按 BF16 的一半计），灰色是 VAE、激活、框架开销的粗估（我取 4 GiB，没有实测）。虚线是消费级显卡的 16GiB。半透明部分是超出 16GiB 的部分。</figcaption>
</figure>

读图的结论：

- **1.3B 在 16GB 消费卡上显存绰绰有余，真正的约束是算力。** 上一节手算 AURA 1.3B 每秒视频要 147 TFLOP（4 步），16 fps 的实时要求大约 $$147\ \text{TFLOP}/\text{块} \div (16\ \text{帧/块}\div16\ \text{fps}=1\ \text{s})\approx147$$ TFLOPS 的有效算力。H100 上实测的 DiT 有效算力约 265 TFLOPS。16GB 消费卡的 BF16 稠密算力比 H100 低不少（我估算在 H100 的四分之一到五分之一量级，没有实测），所以 **BF16 跑不到实时，要靠 FP8 / FP4 + CUDA Graph + 融合 kernel**（见[快速视频扩散篇第 8 节](/deep-learning/fast-video-diffusion/#8-推理加速4-bit-量化cuda-graph-与融合-kernel)）。这是一个估算，实际能不能到 16 fps 要实测，我不打算在这里给承诺。FlashHead Lite 在 4090 上有 96 fps 的官方数字，说明 1.3B 加上高压缩 VAE，消费卡实时是现实的。
- **14B 在 16GB 上基本无解。** 就算权重压到 FP4（7 GiB，质量风险大），加上 KV 也勉强超。14B 走的是“多卡 + TPP”这条路，不是把它塞进一张消费卡。
- **零网络延迟是本地部署的结构性优势。** LiveAvatar 自己承认 TTFF 1.21 s 加上网络传输，端到端约 3 s [[2]](#ref-2)。本地渲染没有这一项；流媒体方案要再加 WebRTC 编码、网络往返和解码，每一项几十毫秒量级。对话式数字人里，这相当于直接给体验加了半秒到一秒。

**数据中心 / 工作站大显存训练卡（48–80GB 级，如 A100 等）做什么？** 主要是训练，不是推理。按混合精度 AdamW（见[神经网络基础第 7.1 节](/deep-learning/nn-basics/#71-从-sgd-到-adamw)） 每参数 16 字节算（BF16 权重 2 + 梯度 2 + FP32 主权重 4 + Adam 两个状态 8，见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）：

| | 全参数微调的状态 | 判断 |
|---|---|---|
| 1.3B | $$1.3\times16=20.8$$ GB，加激活 | 一张 40–80GB 的卡能放下，LoRA 更轻 |
| 14B | $$14\times16=224$$ GB | 必须 FSDP / ZeRO 多卡（见[大规模训练第 6 节](/deep-learning/large-scale-training/#6-zero-和-fsdp把模型状态切开)）；LoRA 单卡 80GB 勉强 |

蒸馏更重：DMD 要同时有生成器（可训练）、fake score（可训练）、teacher（冻结）三个模型，再加上因果 rollout 的显存。论文里的做法能说明量级：LiveAvatar 的 14B 训练在 128 张 H100 上做（Stage 1 约 25K 步、Stage 2 约 500 步）[[2]](#ref-2)，FlashHead 在 32 张 H20 上做 [[4]](#ref-4)。AURA 1.3B 的教师只用 31 小时真实视频 + LoRA（rank 128，见[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）训练，学生也用 LoRA [[1]](#ref-1)，这是中小规模团队能参考的配方。

### 4.4 手算一遍：用 TPP 的数字反推 14B 的有效算力

LiveAvatar 的 14B：720×400，$$P=1125$$，一块 $$b=3$$，$$N_q=3375$$。线性层 $$2\times14\text{e}9\times3375\approx94.5$$ TFLOP / 步（注意力还要另算，这里只算线性层）。论文说 4 张卡各做一步去噪，5 张卡共 45.2 fps [[2]](#ref-2)。如果一块按 12 帧算（3 个 latent，每个 4 帧，忽略首块的 1+4k 差别），则每块间隔 $$12/45.2=0.265$$ s，每张卡的有效算力至少约 $$94.5/0.265\approx356$$ TFLOPS（线性层，不含注意力），已经相当于 H100 稠密 BF16 峰值的三分之一以上。可见 14B 的实时是靠“把 4 步拆到 4 张卡上”硬换来的，每张卡都跑在比较高的利用率上。

## 5. 参考锚点与身份注入

### 5.1 三种注入方式

**要解决的问题**：长视频里，人脸不能变。谁来在每一块提醒模型“这个人长这样”？

<figure class="rao">
<svg viewBox="0 0 1040 250" role="img" aria-label="三种参考注入方式">
 <rect class="blue" x="20" y="20" width="320" height="210" rx="10"/>
 <text class="lbl" x="180" y="44" text-anchor="middle">① 通道拼接（FlashHead）</text>
 <rect class="io" x="40" y="62" width="90" height="48" rx="5"/><text class="xs" x="85" y="83" text-anchor="middle">噪声 latent</text><text class="mono" x="85" y="98" text-anchor="middle">(16, h, w)</text>
 <rect class="violet" x="40" y="118" width="90" height="48" rx="5"/><text class="xs" x="85" y="139" text-anchor="middle">参考 latent</text><text class="mono" x="85" y="154" text-anchor="middle">(16, h, w)</text>
 <path class="arr a" d="M132 86 H165 V114" /><path class="arr a" d="M132 142 H165 V118" />
 <rect class="box" x="150" y="112" width="70" height="40" rx="5"/><text class="xs" x="185" y="136" text-anchor="middle">concat → 32 ch</text>
 <path class="arr a" d="M222 132 H250" marker-end="url(#ah-a)"/>
 <rect class="box" x="252" y="112" width="70" height="40" rx="5"/><text class="xs" x="287" y="136" text-anchor="middle">patch embed</text>
 <text class="xs" x="180" y="192" text-anchor="middle">注意力不多一个 token</text>
 <text class="xs" x="180" y="210" text-anchor="middle">空间位置逐像素对齐，每块都重新看到</text>
 <rect class="violet" x="360" y="20" width="340" height="210" rx="10"/>
 <text class="lbl" x="530" y="44" text-anchor="middle">② KV sink（AURA / LiveTalk / LiveAvatar）</text>
 <rect class="violet" x="380" y="62" width="70" height="40" rx="5"/><text class="xs" x="415" y="86" text-anchor="middle">参考 P 个 K,V</text>
 <rect class="blue" x="460" y="62" width="100" height="40" rx="5"/><text class="xs" x="510" y="86" text-anchor="middle">滚动窗口 K,V</text>
 <rect class="warm" x="570" y="62" width="110" height="40" rx="5"/><text class="xs" x="625" y="86" text-anchor="middle">当前块 Q,K,V</text>
 <path class="arr v" d="M415 102 V122 H625 V104" marker-end="url(#ah-v)"/>
 <path class="arr a" d="M510 102 V114 H625" />
 <text class="xs" x="530" y="150" text-anchor="middle">当前块的每个 query 都能看到参考</text>
 <text class="xs" x="530" y="172" text-anchor="middle">额外 key 数 = P（约 1–3 个 latent 帧）</text>
 <text class="xs" x="530" y="192" text-anchor="middle">位置编码要管：sink 离当前块多远？</text>
 <text class="xs" x="530" y="212" text-anchor="middle">参考 KV 只算一次，常驻缓存</text>
 <rect class="warm" x="720" y="20" width="300" height="210" rx="10"/>
 <text class="lbl" x="870" y="44" text-anchor="middle">③ cross-attention（FlashTalk）</text>
 <rect class="violet" x="740" y="62" width="110" height="40" rx="5"/><text class="xs" x="795" y="80" text-anchor="middle">CLIP + VAE</text><text class="xs" x="795" y="94" text-anchor="middle">参考特征</text>
 <rect class="warm" x="870" y="62" width="130" height="40" rx="5"/><text class="xs" x="935" y="86" text-anchor="middle">视频 token Q</text>
 <path class="arr w" d="M850 82 H868" marker-end="url(#ah-w)"/>
 <text class="xs" x="870" y="132" text-anchor="middle">参考只当 K、V，token 很少</text>
 <text class="xs" x="870" y="152" text-anchor="middle">全局语义（谁）容易保，</text>
 <text class="xs" x="870" y="172" text-anchor="middle">像素级细节（发丝、纹理）较难</text>
 <text class="xs" x="870" y="200" text-anchor="middle">不需要位置对齐</text>
</svg>
<figcaption><b>图 3　三种参考注入方式。</b> ① 通道拼接把参考和噪声放在同一个空间网格上；② KV sink 把参考当序列里的一帧，其 K、V 长期缓存；③ cross-attention 只送少量全局特征。各系统的归属来自论文 [[1]](#ref-1)[[2]](#ref-2)[[3]](#ref-3)[[4]](#ref-4)[[5]](#ref-5)，优缺点是本文的分析。</figcaption>
</figure>

FlashHead 论文给出了选择通道拼接的理由：它“放弃复杂的注意力注入，改为把参考图 latent 与输入噪声沿通道拼接”，让参考的高频细节在像素级保持对齐，从而缓解长序列里的身份漂移 [[4]](#ref-4)。这对 1.3B 的小模型很合适——注意力不增加任何开销。代价是要求参考与输出在空间上对齐（正脸、固定构图），遇到大幅度动作或换视角，参考只能当“先验”而不能当“可以去 attend 的记忆”。

KV sink 则是 LLM 里 attention sink [[8]](#ref-8) 的视频版：参考 latent 的 K、V 常驻缓存，所有后续块都能 attend。AURA 论文明确说它是在“镜像流式语言模型里的 attention sink”[[1]](#ref-1)。这和 [Muse 解析第 4.2 节](/deep-learning/muse-realtime-avatar/#42-tokenizerpatchify-与参考-token)的推断一致。

> **易错点**
>
> 1. **sink 不等于“参考图”本身。** AURA 保留的是**首个生成块**作为固定 anchor，同时参考帧在序列里有固定超前的 RoPE 位置；LiveAvatar 在默认情况下用用户给的参考图做 sink，但 AAS 会在第一块生成后把它**换成模型自己生成的首块**（见下节）。参考图与首块 anchor 在 AURA 里怎样配合，论文的描述我没有完全读清，上表只写了论文明确说的部分。
> 2. **sink 要为每个 query 付出注意力计算。** 式 (1) 里 $$N_k$$ 含 $$sP$$，sink 越大越贵。

### 5.2 三种“锚点”的设计

**LiveTalk 的 AHIS（Anchor-Heavy Identity Sinks）**：一个固定大小的 KV 窗口分成两部分：前 3 块当永久 sink，后 2 块当滚动上下文，窗口共 5 块 [[3]](#ref-3)。关键洞见是：**同样的窗口预算下，把大部分位置给“高保真身份帧”而不是“最近的历史”**。最近的块往往带着刚生成的瑕疵，给它们的权重越少，累积的误差越小。这是不改模型、纯推理的做法（论文称 training-free）。

**LiveAvatar 的 AAS（Adaptive Attention Sink）**：参考图是真实照片，它的分布和模型自己生成的画面有微小差别（颜色、曝光、风格）。这个差别每一块都会通过 sink 推一把，积累起来就是整体变灰或偏色。AAS 的办法是：第一块生成之后，**用模型自己生成的首块 latent 替换参考图当 sink**，从此 sink 就落在模型熟悉的流形上 [[2]](#ref-2)。论文的消融：去掉 AAS 会出现逐渐褪色（ASE 降到 3.13）。

**AURA 的首块 anchor + 最近 1 块**：窗口里只留“首块 + 最近 1 块”（共 8 个 latent 帧）。论文把窗口从 1 块加到 2 块，FVD 从 195.5 降到 193.2，但 JEDi、身份和口型都变差，且 cache 更大、吞吐更低，所以保留 $$n=1$$ [[1]](#ref-1)。

这三个设计共享一个思想：**让“身份”来自少量可信的锚点，让“窗口”只负责局部运动**。第 7 节会把这个思想写成公式。

## 6. 滚动 KV Cache 与 RoPE 时间位置重映射

### 6.1 滚动 KV Cache 的结构

块因果注意力的 mask：把 latent 帧按块编号，第 $$i$$ 块里的帧只能看到编号 $$\le i$$ 的块，块内双向：

<span id="eq-2"></span>

$$
M_{(i,f),(j,g)}=\begin{cases}1,& j\le i\\ 0,& j>i\end{cases}\qquad f,g\in\text{块内帧}
\tag{2}
$$

训练时用一个 FlexAttention mask 一次前向完成；推理时则靠滚动缓存复现同样的可见集合：**sink 块 + 最近 $$n$$ 块 + 当前块** [[1]](#ref-1)。超出窗口的块被驱逐，所以显存和每块算力都不随视频长度增长。

<figure class="rao">
<svg viewBox="0 0 1040 330" role="img" aria-label="滚动 KV Cache 与 RoPE 位置">
 <text class="lbl" x="20" y="22">(a) 不重映射：sink 固定在位置 0，当前位置一直增长</text>
 <line x1="30" y1="60" x2="1010" y2="60" stroke="#667085"/>
 <g>
  <rect class="violet" x="30" y="36" width="50" height="32" rx="4"/><text class="xs" x="55" y="56" text-anchor="middle">sink@0</text>
  <rect class="io dash" x="130" y="36" width="60" height="32" rx="4" style="opacity:.55"/><text class="xs" x="160" y="56" text-anchor="middle">已驱逐</text>
  <rect class="io dash" x="200" y="36" width="60" height="32" rx="4" style="opacity:.55"/><text class="xs" x="230" y="56" text-anchor="middle">已驱逐</text>
  <rect class="blue" x="750" y="36" width="70" height="32" rx="4"/><text class="xs" x="785" y="56" text-anchor="middle">窗口 n−1</text>
  <rect class="warm" x="830" y="36" width="80" height="32" rx="4"/><text class="xs" x="870" y="56" text-anchor="middle">当前 n</text>
 </g>
 <path class="arr r" d="M60 70 V88 H860 V72" marker-end="url(#ah-r)"/>
 <text class="sm" x="460" y="106" text-anchor="middle" style="fill:#b3402f">Δ = −n：训练里只见过 Δ ∈ [10, 40]，这里远在范围之外</text>
 <text class="lbl" x="20" y="150">(b) 重映射（Rolling RoPE）：sink 的位置每块都更新，Δ 永远在训练范围内</text>
 <line x1="30" y1="188" x2="1010" y2="188" stroke="#667085"/>
 <rect class="warm" x="750" y="164" width="80" height="32" rx="4"/><text class="xs" x="790" y="184" text-anchor="middle">当前 n</text>
 <rect class="blue" x="660" y="164" width="80" height="32" rx="4"/><text class="xs" x="700" y="184" text-anchor="middle">窗口 n−1</text>
 <rect class="violet" x="890" y="164" width="110" height="32" rx="4"/><text class="xs" x="945" y="184" text-anchor="middle">sink @ n+Δ₀</text>
 <path class="arr g" d="M945 164 V148 H790 V162" marker-end="url(#ah-g)"/>
 <text class="sm" x="460" y="228" text-anchor="middle" style="fill:#3f7a4f">Δ = Δ₀ ∈ [10, 40]：与训练时的相对位置一致</text>
 <text class="lbl" x="20" y="268">(c) 另一种做法：把生成帧的位置截断在训练范围内（AURA-1.3B）</text>
 <rect class="warm" x="480" y="280" width="140" height="32" rx="4"/><text class="xs" x="550" y="300" text-anchor="middle">位置 = min(n, 训练上限)</text>
 <rect class="violet" x="640" y="280" width="140" height="32" rx="4"/><text class="xs" x="710" y="300" text-anchor="middle">sink @ 固定超前位置</text>
</svg>
<figcaption><b>图 4　滚动 KV Cache 的位置处理。</b> (a) 窗口里的块本身是相对位置，不受影响；出问题的是长期缓存的 sink。(b) LiveAvatar 的 Rolling RoPE 每块重设 sink 的位置，使它始终略超前于当前块。(c) AURA 对 1.3B 采用的是把生成帧位置截断在训练范围内 [[1]](#ref-1)。</figcaption>
</figure>

### 6.2 为什么不重映射就会崩：手算 RoPE

RoPE 把 query 和 key 的每一对通道旋转一个与位置成正比的角度 [[9]](#ref-9)。第 $$k$$ 对通道在位置 $$m$$ 的旋转角是 $$m\omega_k$$。点积后，这一对通道对注意力分数的贡献只依赖位置差 $$\Delta=n-m$$（key 位置减 query 位置）：

<span id="eq-3"></span>

$$
s(\Delta)=\sum_{k}\,A_k\cos(\omega_k\Delta+\phi_k)
\tag{3}
$$

$$A_k$$ 和 $$\phi_k$$ 取决于具体的 $$q$$、$$k$$ 向量。Wan 的头维度是 128，我读到的做法是把它拆成时间、高、宽三段（44 / 42 / 42），所以时间轴有 22 个旋转对，频率 $$\omega_k=10000^{-k/22}$$，$$k=0,\dots,21$$（具体拆法请以官方代码为准）。

先算一个最关键的数字。训练时 sink 在 $$\Delta\in[10,40]$$，推理跑 5 分钟，在 16 fps、4× 时间压缩下一秒有 4 个 latent，$$n=300\times4=1200$$。不重映射时 sink 在位置 0，所以 $$\Delta=-1200$$。逐频率看相位：

| $$k$$ | $$\omega_k$$ | $$40\,\omega_k$$（训练最远） | $$1200\,\omega_k$$（5 分钟） |
|---|---|---|---|
| 0 | 1 | 40.0 rad | 1200 rad |
| 5 | 0.123 | 4.93 rad | 148 rad |
| 10 | 0.0152 | 0.61 rad | 18.2 rad |
| 15 | 0.00187 | 0.075 rad | 2.25 rad |
| 21 | 0.000152 | 0.006 rad | 0.182 rad |

高频通道（$$k$$ 小）的相位早就转了好多圈，训练时靠 31 个整数 $$\Delta$$ 学出来的是“这些点上的值”；低频通道（$$k$$ 大）则是缓慢变化的“远近”信号，训练时它的相位只走过 $$[0,0.075]$$ rad（$$k=15$$），推理时却走到 2.25 rad。**中低频通道的相位进入了训练时从没访问过的区间**，而网络对这些通道的响应只在训练范围内被约束过。分数 $$s(\Delta)$$ 是这些通道的叠加，所以在范围外的值就是一个不受约束的外推。

> **易错点：不是所有位置都会出问题。** RoPE 只看相对位置，窗口里的历史块与当前块的距离永远小于窗口大小，所以窗口内是安全的，哪怕它们的绝对位置编号很大。出问题的只有**长期缓存、绝对位置固定的东西**：sink（在位置 0 或某固定值），以及任何训练时见过“超前偏移”而推理时偏移变化的参考帧。LiveAvatar 把这类问题归为“test-time conditioning drift”：sink 帧与当前目标块之间的 RoPE 相对位置，逐渐偏离训练时的设定，削弱身份线索 [[2]](#ref-2)。另外，位置索引或角度如果用 BF16 存，超过几百就不能精确表示整数，所以角度计算应当在 FP32 里做。

### 6.3 三种重映射方案

1. **Rolling RoPE（LiveAvatar）。** 每生成一块，就把 sink 缓存的 K 按新位置重新旋转（原地重算 RoPE），使 sink 的位置始终略超前于当前噪声块，相对距离在训练范围内。训练时 RoPE 位置也随机偏移，LiveAvatar 做了 10,000 秒的外推（RoPE 位置约 4 万，是训练范围的两个数量级以上）[[2]](#ref-2)；消融里去掉 Rolling RoPE，Dino-S 从 0.97 掉到 0.86，发丝和面部特征开始变化。
2. **周期重索引（AURA-5B）。** 训练时参考帧超前于生成前沿 10–40 个 latent。推理时每生成 30 个新 latent，就把参考帧位置 +30，于是它与生成前沿的距离在 +40 和 +10 之间循环：

<span id="eq-4"></span>

$$
\Delta_{\text{sink}}(n)=40-(n\bmod 30)\in[10,40]
\tag{4}
$$

3. **位置截断（AURA-1.3B）。** 对小一点的 1.3B，AURA 发现直接把生成帧的 RoPE 位置限制在训练见过的范围内更有效 [[1]](#ref-1)。

这一节回答了 [Muse 解析第 6 节](/deep-learning/muse-realtime-avatar/#6-因果分块kv-cache-与-memory-aware-位置编码)里的推断：“memory-aware 位置编码”很可能就是这一类方案。具体是三种中的哪一种，Muse 没有说。

### 6.4 玩具仿真：看一眼塌掉的样子

[streaming_kv_sim.py](https://github.com/chaowang15/deep-learning/blob/main/code/avatar/streaming_kv_sim.py) 用 numpy 做一个最小仿真（CPU 一两秒）：用 22 个 RoPE 频率的最小范数解，把 sink 的 logit 拟合到“训练范围 $$\Delta\in[10,40]$$ 内等于 3.0”，再看它在范围外会怎样。一个 softmax（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)） 里放 sink、前一块、当前块和 6 个 logit 为 0 的普通内容 key。

<figure class="rao">
<img src="/deep-learning/assets/realtime-avatar-open-arch/kv_drift_sim.png" alt="Toy simulation of RoPE remapping and clean vs noisy KV cache"/>
<figcaption><b>图 5　玩具仿真（本文脚本生成）。</b> (a) 拟合出的 sink logit 只在训练范围（绿带）内被约束，范围外是一条没有约束的振荡曲线；(b) 不重映射时 sink 的注意力占比从训练值 0.30 一路塌到 0.05 附近，重映射与截断始终是 0.30；(c) 误差累积：干净缓存（橙）线性增长，带噪缓存（蓝）有界。这是机制演示，不是对任何论文的复现。</figcaption>
</figure>

脚本输出（节选）：

```text
train  mean=0.303 std=0.000 min=0.303 max=0.303
abs    mean=0.050 std=0.030 min=0.011 max=0.253
remap  mean=0.303 std=0.000 min=0.303 max=0.303
no-remap: fraction of frames n>=20 with |mass - trained| > 50% of trained = 0.99
```

读法：

- 不重映射时，sink 的注意力占比在超过训练长度（20 个 latent）之后几乎总是偏离训练值一半以上，平均只有 0.05，约是训练值的六分之一——模型“忘了”身份在哪里。真实网络里这会表现为身份逐渐飘走，而不是一下子崩掉，因为窗口里还有历史块撑着局部连续。
- 重映射和截断下，sink 的相对位置就在训练范围内，占比始终等于训练值。这里是**按构造成立**的：仿真只验证了“位置在范围内 ⇒ logit 不变”，没有也不可能验证真实网络的泛化。
- 拟合出的曲线在范围外（图 (a)）不是系统性衰减，而是不受约束的振荡。这与论文的描述一致：“attention to the sink degrades”，而不是“attention to the sink becomes zero”。

## 7. 干净 KV Cache 与 History Corrupt

### 7.1 误差为什么会累积

Self-Forcing 的推理是：每块去噪完成后，**再用干净的输出跑一遍前向，把干净的 K、V 刷新进缓存**，让后面的块看到“好的”历史 [[7]](#ref-7)。直觉上很合理：给下一块的上下文越干净越好。

问题在于，干净缓存里**每个细节都是可信的证据**，模型被训练去精确复制它。对静态的数字人，发丝纹理、衣服图案在相邻块之间几乎不变，“照抄上一块的细节”是训练目标下最优的策略。上一块的瑕疵 $$\delta_n$$ 也就被原样抄进下一块：

<span id="eq-5"></span>

$$
e_{n+1}=w_c\,e_n+w_s\,\eta+\delta_n
\tag{5}
$$

这里 $$e_n$$ 是第 $$n$$ 块的细节误差，$$w_c$$ 是下一块对缓存的依赖权重，$$w_s$$ 是对 sink 的依赖权重，$$\eta$$ 是 sink（参考图）与模型生成流形之间的固定偏差，$$\delta_n$$ 是每块新增的生成误差，方差 $$s^2$$。这是个一阶线性递推，$$w_c=1$$ 就是一个单位根，也就是随机游走：

<span id="eq-6"></span>

$$
\mathrm{Var}[e_n]=n\,s^2\ (w_c=1),\qquad
\mathrm{Var}[e_\infty]=\frac{s^2}{1-w_c^2}\ (|w_c|<1)
\tag{6}
$$

LiveAvatar 把这个现象概括为三种失败：测试时条件漂移（第 6 节）、分布漂移（sink 与生成流形的差别）、误差累积（精细细节通过干净缓存被继承并放大）[[2]](#ref-2)。

### 7.2 History Corrupt：存带噪的历史

LiveAvatar 的做法：**训练和推理都只在 KV Cache 里存带噪的表示，不做干净缓存刷新**，论文称之为 History Corrupt。它的理由是一个“动态与身份解耦”的假设：对于场景基本静止的数字人，参考帧已经足够提供每一帧所需的身份和外观；那么滚动缓存的作用就只需传达**运动**，细节应当只来自 sink。它的解释有两层 [[2]](#ref-2)：

- **低通滤波。** 高斯噪声抹掉缓存表示里的高频细节（包括累积的瑕疵），保留低频的运动结构。模型被迫从带噪历史里读运动，从干净 sink 里读身份。于是前面块的误差不再被忠实地继承。
- **分布更紧。** 噪声水平越高，边缘分布 $$p_t(x_t)$$ 越接近高斯先验，占据的 latent 空间区域越紧凑。带噪缓存不容易漂到分布外；而干净缓存必须停留在窄的数据流形上，微小的扰动也会累积成分布漂移。

消融结果非常直接：去掉 History Corrupt 退化最严重（ASE 降到 2.90，IQA 降到 3.88，Dino-S 降到 0.81）[[2]](#ref-2)。

**“带噪”的两种做法。** 论文对比了三种缓存噪声调度（见[DDPM 篇第 4 节](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)）：干净缓存、固定噪声（$$t=557$$ 的固定带噪缓存）、以及 timestep-forcing（缓存的噪声水平与当前块的噪声水平相同）。固定噪声比干净好，因为解耦了身份和运动；但两者都有严重闪烁（T.Flicker 0.876 / 0.891），只有 timestep-forcing 才解决（0.971）[[2]](#ref-2)。timestep-forcing 还有一个意外的好处：每块在第 $$t_i$$ 步所需的缓存本来就在该步的噪声水平上，每张 GPU 只需要自己那份缓存，不需要 GPU 之间传输。这直接导出了 TPP（第 8 节）。

**AURA 的折中。** AURA 也没有做干净刷新。它借鉴了 CausVid 的“每块一个时间步”的混合时间步训练：当前块处在高噪声水平，已生成的块处在它们自己去噪过程中所达到的最低噪声水平，缓存里只存这一个水平的 K、V，而不是每一步一份。论文还专门试了“额外跑一步刷新缓存”的 5 步变体（$$t=0$$ 和 $$t=50$$），结果没有一致更好，$$t=50$$ 的变体在 10 秒内颜色漂移 $$\Delta\text{Col}$$ 达到 3.1，默认 4 步只有 0.4 [[1]](#ref-1)。

LiveTalk 走的是另一条路：保留干净 KV 预填，但用 AHIS 把窗口预算向 sink 倾斜（第 5 节）[[3]](#ref-3)。

### 7.3 手算：玩具模型怎样给出同样的结论

玩具模型把上面的论证放到最小：每块外观细节是一个向量 $$d\in\mathbb R^{256}$$，静态不变（真实数据里“静态细节在块间精确保持”）。下一块的预测是缓存和 sink 的线性组合

$$
\hat d_{n+1}=w_c\,\underbrace{(\hat d_n+\sigma\xi)}_{\text{带噪缓存}}+w_s\,\underbrace{(d+\eta)}_{\text{sink}}
$$

$$\eta\sim\mathcal N(0,0.3^2)$$ 是 sink 与生成流形的固定偏差，$$\sigma$$ 是缓存噪声。**权重 $$w_c,w_s$$ 不是手填的，而是用最小二乘在训练分布上拟合出来的。** 结果：

| 训练缓存 | $$w_c$$ | $$w_s$$ | 2000 块后的 RMS 误差 |
|---|---|---|---|
| 干净（$$\sigma=0$$） | 1.000 | 0.000 | 2.27 |
| 带噪（$$\sigma=0.5$$） | 0.248 | 0.687 | 0.31 |
| 只用 sink（参照） | 0 | 1 | 0.30 |

手算验证：

- **干净缓存**：$$w_c=1$$，式 (6) 的第一项，每块新增误差 $$s=0.05$$，$$n=2000$$：$$\sqrt{2000}\times0.05=2.236$$。仿真给出 2.265，吻合。
- **带噪缓存**：按逆方差融合，缓存的有效噪声 $$\sigma=0.5$$、sink 的偏差 0.3，缓存权重约 $$\frac{1/0.25}{1/0.25+1/0.09}=0.265$$，仿真拟合出 0.248（差别来自信号方差 1 带来的收缩）。稳态下，$$\mathrm{Var}=\dfrac{w_c^2\sigma^2+s^2}{1-w_c^2}=\dfrac{0.0615\times0.25+0.0025}{0.9385}\approx0.019$$，标准差 0.138；还有来自 sink 偏差的恒定偏置 $$w_s\eta/(1-w_c)\approx0.913\,\eta$$，RMS 0.274；合起来 $$\sqrt{0.138^2+0.274^2}\approx0.307$$，仿真是 0.31，吻合。

这个玩具模型的启示可以归结为两点：**(1) 带噪缓存把 $$w_c$$ 从 1 压到 1 以下，把单位根变成稳定的递推，误差有界；(2) 代价是 sink 的偏差 $$\eta$$ 以 $$w_s\eta/(1-w_c)$$ 的形式被保留下来。** 第二点正是 LiveAvatar 同时需要 AAS 的原因——用模型自己生成的首块替换真实参考图，就是在消掉这项偏置。在图 5(c) 里能看到：带噪缓存的误差在最初几十块反而比干净缓存高（它从一开始就带着 0.3 的偏置），但之后一直平稳，而干净缓存持续增长。

### 7.4 这个玩具模型没有说明什么

- 它假设细节是静态的，对应“数字人场景基本静止”这个前提。LiveAvatar 自己也把它列为局限：长视频稳定性策略建立在“人物和背景基本不变”的先验上 [[2]](#ref-2)。如果场景剧烈变化（镜头切换、大幅度运动），带噪历史丢掉的细节就是需要的信息。
- 它只有线性的单步预测，没有 DiT、没有 VAE、没有真实的噪声调度。它说明机制，不能用来比较方法的优劣或预测某个具体系统的表现。
- 真实系统里，“带噪”不是外加高斯噪声，而是训练目标带来的结果：模型被训练去适应带噪历史，所以不会像仿真里那样需要手动指定 $$w_c$$。

## 8. 因果分块、流式因果 3D VAE 与异步流水线

### 8.1 时间 4× 压缩与 1+4k 对齐

Wan 的 VAE 是一个因果 3D VAE：时间维用因果卷积，第一帧单独编码成一个 latent，之后每 4 帧压成一个 latent，所以 $$T$$ 帧视频对应 $$1+(T-1)/4$$ 个 latent 帧，要求 $$T=1+4k$$。AURA 的 77 帧对应 20 个 latent 就是例子（$$1+4\times19=77$$）[[1]](#ref-1)。

对流式生成，这带来两个具体影响：

- **第一块比后面的块少 3 帧。** 一块 $$b$$ 个 latent，首块解码出 $$4b-3$$ 帧，之后每块 $$4b$$ 帧。$$b=4$$ 时首块 13 帧、之后 16 帧。
- **解码是有状态的。** 因果卷积需要前几帧的特征，所以 VAE 解码器要缓存每层的最后几帧特征，一块一块地解码。Wan 官方的解码实现就是这样做的（带特征缓存的逐帧解码），这也是它能被用在流式场景的原因。

AURA 的 1.3B 以 16 Hz 回放，4 个 latent 一块，每块 16 帧 = 1 秒；5B 以 25 Hz 回放，每块 16 帧 = 0.64 秒（论文原文 $$\sim0.64$$ s）[[1]](#ref-1)。

### 8.2 块大小与首帧延迟：怎样权衡

首帧延迟（TTFF）可以拆成四项：

<span id="eq-8"></span>

$$
\text{TTFF}\approx t_{\text{audio}}(b)+K\,t_{\text{step}}(b)+t_{\text{vae}}(b)+t_{\text{net}}
\tag{8}
$$

$$t_{\text{audio}}$$ 是等够一块的音频，AURA 强调它只需要当前块的音频就能开始，不需要像双向模型那样等几秒的 look-ahead；$$K\,t_{\text{step}}$$ 是 $$K$$ 步去噪（串行时）；$$t_{\text{vae}}$$ 是解码；$$t_{\text{net}}$$ 是传输。三者都随 $$b$$ 增大而增大。

块越小，首帧越快，但有代价。LiveAvatar 做了块大小的消融：1 和 2 个 latent 帧时，音画同步指标 Sync-C 从 7.03 掉到 4.12 和 5.38 [[2]](#ref-2)。原因直观：一块太短，里面几乎没有一个完整音素的时间窗口，模型来不及把声音和嘴型对齐；同时每块都要付一次“sink + 窗口”的注意力固定开销，块越小这部分占比越高。开源系统因此都落在 3–4 个 latent 帧，也就是 0.6–1 秒的画面。这解释了 [Muse 解析第 6 节](/deep-learning/muse-realtime-avatar/#6-因果分块kv-cache-与-memory-aware-位置编码)里“8 帧已经接近最小的合理单位”的推断：8 帧 = 2 个 latent，是博客的数字；开源工作的经验是 3–4 个 latent 更稳。

**手算 TTFF 里的“步数项”。** LiveAvatar 的 TTFF 在 2 步时是 0.68 s，4 步时是 1.21 s [[2]](#ref-2)。两点之间每多一步加 $$(1.21-0.68)/2=0.265$$ s，恰好等于上一节反推的每块间隔 $$12/45.2=0.265$$ s。这符合 TPP 下“每张卡跑一步”的结构：首块要走完整个流水线，TTFF 是各级串联；剩下的 $$0.68-2\times0.265=0.15$$ s 是 VAE 解码和其他开销。

### 8.3 DiT 与 VAE 的异步流水线

如果 DiT 和 VAE 串行（先去噪完一块再解码），每块的时间是两者之和；如果它们异步，DiT 在去噪第 $$i+1$$ 块的同时，VAE 在解码第 $$i$$ 块，吞吐等于较慢的一级。

<figure class="rao">
<svg viewBox="0 0 1040 360" role="img" aria-label="串行、DiT/VAE 异步、TPP 三种时间线">
 <text class="lbl" x="20" y="22">(a) 单卡串行：每块 = 去噪 K 步 + 解码</text>
 <g>
  <rect class="blue" x="160" y="34" width="150" height="30" rx="3"/><text class="xs" x="235" y="54" text-anchor="middle">块 1 · DiT ×4 步</text>
  <rect class="green" x="310" y="34" width="40" height="30" rx="3"/><text class="xs" x="330" y="54" text-anchor="middle">VAE</text>
  <rect class="blue" x="350" y="34" width="150" height="30" rx="3"/><text class="xs" x="425" y="54" text-anchor="middle">块 2 · DiT ×4 步</text>
  <rect class="green" x="500" y="34" width="40" height="30" rx="3"/><text class="xs" x="520" y="54" text-anchor="middle">VAE</text>
  <rect class="blue" x="540" y="34" width="150" height="30" rx="3"/><text class="xs" x="615" y="54" text-anchor="middle">块 3 · DiT ×4 步</text>
  <rect class="green" x="690" y="34" width="40" height="30" rx="3"/><text class="xs" x="710" y="54" text-anchor="middle">VAE</text>
 </g>
 <text class="xs" x="20" y="54">AURA 实测 ≈ 串行</text>
 <text class="lbl" x="20" y="108">(b) DiT 与 VAE 异步（VAE 放另一个流 / 另一张卡）</text>
 <g>
  <text class="xs" x="20" y="136">DiT</text>
  <rect class="blue" x="160" y="122" width="150" height="26" rx="3"/><text class="xs" x="235" y="140" text-anchor="middle">块 1</text>
  <rect class="blue" x="310" y="122" width="150" height="26" rx="3"/><text class="xs" x="385" y="140" text-anchor="middle">块 2</text>
  <rect class="blue" x="460" y="122" width="150" height="26" rx="3"/><text class="xs" x="535" y="140" text-anchor="middle">块 3</text>
  <rect class="blue" x="610" y="122" width="150" height="26" rx="3"/><text class="xs" x="685" y="140" text-anchor="middle">块 4</text>
  <text class="xs" x="20" y="170">VAE</text>
  <rect class="green" x="310" y="156" width="40" height="26" rx="3"/><text class="xs" x="330" y="174" text-anchor="middle">1</text>
  <rect class="green" x="460" y="156" width="40" height="26" rx="3"/><text class="xs" x="480" y="174" text-anchor="middle">2</text>
  <rect class="green" x="610" y="156" width="40" height="26" rx="3"/><text class="xs" x="630" y="174" text-anchor="middle">3</text>
 </g>
 <text class="sm" x="790" y="150">吞吐 = 1 / max(t_DiT, t_VAE)</text>
 <text class="lbl" x="20" y="226">(c) TPP：每张卡固定一个去噪步，K 块同时在流水线里</text>
 <g>
  <text class="xs" x="20" y="252">GPU 1 (t₄→t₃)</text>
  <rect class="blue" x="160" y="238" width="60" height="22" rx="3"/><text class="xs" x="190" y="254" text-anchor="middle">块 1</text>
  <rect class="blue" x="220" y="238" width="60" height="22" rx="3"/><text class="xs" x="250" y="254" text-anchor="middle">块 2</text>
  <rect class="blue" x="280" y="238" width="60" height="22" rx="3"/><text class="xs" x="310" y="254" text-anchor="middle">块 3</text>
  <rect class="blue" x="340" y="238" width="60" height="22" rx="3"/><text class="xs" x="370" y="254" text-anchor="middle">块 4</text>
  <text class="xs" x="20" y="278">GPU 2 (t₃→t₂)</text>
  <rect class="blue" x="220" y="264" width="60" height="22" rx="3"/><text class="xs" x="250" y="280" text-anchor="middle">块 1</text>
  <rect class="blue" x="280" y="264" width="60" height="22" rx="3"/><text class="xs" x="310" y="280" text-anchor="middle">块 2</text>
  <rect class="blue" x="340" y="264" width="60" height="22" rx="3"/><text class="xs" x="370" y="280" text-anchor="middle">块 3</text>
  <text class="xs" x="20" y="304">GPU 3 (t₂→t₁)</text>
  <rect class="blue" x="280" y="290" width="60" height="22" rx="3"/><text class="xs" x="310" y="306" text-anchor="middle">块 1</text>
  <rect class="blue" x="340" y="290" width="60" height="22" rx="3"/><text class="xs" x="370" y="306" text-anchor="middle">块 2</text>
  <text class="xs" x="20" y="330">GPU 4 (t₁→0) + VAE 卡</text>
  <rect class="blue" x="340" y="316" width="60" height="22" rx="3"/><text class="xs" x="370" y="332" text-anchor="middle">块 1</text>
 </g>
 <path class="arr" d="M190 262 L224 262" /><path class="arr" d="M250 288 L284 288"/>
 <text class="sm" x="470" y="262">气泡只出现在开头（填满流水线）</text>
 <text class="sm" x="470" y="282">稳态：吞吐 = 1 / t_单步，与步数 K 无关</text>
 <text class="sm" x="470" y="302">TTFF ≈ K · t_单步 + t_VAE（首块必须走完整条）</text>
 <text class="sm" x="470" y="322">只传 latent（小），缓存各自留在本卡</text>
</svg>
<figcaption><b>图 6　三种调度的时间线。</b> (a) 串行；(b) DiT 和 VAE 异步，吞吐由较慢的一级决定；(c) LiveAvatar 的 TPP：每张 GPU 固定一个时间步，K 个块同时在流水线上，吞吐与 K 无关 [[2]](#ref-2)。</figcaption>
</figure>

**用 AURA 的数字手算。** AURA 1.3B 在 H100 上，DiT 单独 28.8 fps，VAE 单独 96.9 fps，端到端 20.7 fps [[1]](#ref-1)。串行时每帧的时间是两者之和：$$1/28.8+1/96.9=0.0450$$ s，对应 22.2 fps，与实测 20.7 fps 接近（剩下的差别是数据搬运等开销）。如果换成异步流水线，上限是 $$\min(28.8,96.9)=28.8$$ fps，约 39% 的潜在提升。这是我的推断：实测数字与串行估计对得上，说明 AURA 开源实现里 DiT 和 VAE 没有重叠。这对部署有直接意义：在 16GB 消费卡上，除了量化（见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)）和 CUDA Graph，**把 VAE 解码放到另一个 CUDA stream 上，是几乎免费的 30% 左右**。

**TPP 的约束。** TPP 把每个去噪步固定在一张卡上，每张卡有自己的 KV Cache，只向下一张卡传 latent。它依赖 timestep-forcing：缓存的噪声水平必须与该卡对应的步一致，否则卡之间要传缓存。所以 TPP 和 History Corrupt 是同一个设计的两面。论文给的 14B 数字：单卡 5 fps，传统 4 卡串行并行 6 fps，TPP 之后 45.2 fps，DiT 使用 4 张卡、VAE 另用 1 张 [[2]](#ref-2)。TPP 的前提是每张卡能装下完整的 14B 权重——对消费卡就是个问题。

**FlashHead 的另一种思路。** 没有 KV Cache，也就没有 TPP 的前提。它的加速来自：1.3B + 高压缩 VAE（token 少 8 倍左右）+ FlashAttention（见[高效推理第 4 节](/deep-learning/efficient-inference/#4-flashattention)）-2 + `torch.compile` 融合图 [[4]](#ref-4)。这条路对单卡友好。

## 9. 面向中小规模与单卡部署的选型

### 9.1 约束

目标是：（1）针对特定说话人的视频做微调；（2）在单张 16GB 消费卡上实时推理；（3）用 48–80GB 服务器卡（如 A100）做微调和蒸馏。

### 9.2 为什么选 Wan 2.1 1.3B 系

| 约束 | 1.3B 系 | 14B 系 |
|---|---|---|
| 16GB 消费卡推理 | 权重 + KV 约 6–10 GiB，有余量；靠 FP8 / FP4 + CUDA Graph 争取实时（需实测） | 权重 FP8 就占 14 GiB，KV 再 6 GiB 以上，放不下 |
| 自定义视频微调 | 全参数 20.8 GB 状态可单卡；LoRA 更轻；AURA 教师只用 31 小时数据 + LoRA | 全参数要 224 GB，需要 FSDP 多卡；LoRA 也要 80GB 卡 |
| 蒸馏 | 论文有完整配方，且参数量小，三模型的 DMD 在几张 80GB 卡上可行（估算） | LiveAvatar 用 128 张 H100 |
| 零网络延迟 | 可以做到 | 只能远程推流，要加 WebRTC 往返 |
| 生态 | FlashHead、AURA、LiveTalk 都以它为底，有公开权重可初始化 | 权重大，推理要多卡 |

### 9.3 在 1.3B 系里选什么设计

三条线可以拼起来，不是互斥的：

- **训练配方参考 AURA**：先训（或初始化）一个双向的、音频条件的 1.3B 教师，再两阶段蒸馏：阶段 1 在教师的 ODE 轨迹上回归，阶段 2 用 DMD + 后向模拟（backward simulation，让学生的中间输入来自自己上一步，解决多步学生的训练推理失配）[[1]](#ref-1)。LoRA rank 128 的做法可以直接沿用。注意权重许可证是 CC BY-NC 4.0，商业使用前要核对。
- **长视频稳定性参考 LiveAvatar 的 History Corrupt、AAS、Rolling RoPE**：它们是推理和蒸馏的设计，和 14B 无关，可以搬到 1.3B 上。AURA 的消融表明 1.3B 上直接截断位置比周期重索引更好，所以先试截断。
- **速度参考 FlashHead**：Lite 版换用 LTX-Video VAE 的高压缩率换来 96 fps；Pro 版用 Wan VAE 只有 10.8 fps。如果目标画质要求不高但要多路并发，高压缩 VAE 是最值得借鉴的一点；代价是 VAE 需要重新适配，而且它依赖 motion frames 而不是 KV Cache。
- **不要照搬的**：LiveAvatar 的 TPP（需要 4–5 张卡）、FlashTalk 的 14B 方案。

### 9.4 一个可行的分工

1. **服务器卡（如 A100 80GB）**：教师微调（LoRA 或全参数）→ 阶段 1 回归 → 阶段 2 DMD（含 History Corrupt / timestep-forcing）；导出 4 步学生。
2. **单卡本地部署（16GB 消费卡）**：BF16 先验证正确性；再 FP8（甚至 FP4）量化 + CUDA Graph + VAE 异步；实测帧率和 TTFF，按式 (8) 逐项定位瓶颈。
3. **备份路径**：如果本地算力不够，把推理搬到服务器卡，用 WebRTC 推流，代价是 $$t_{\text{net}}$$ 加到 TTFF 里。

以上全部是基于公开信息的设计推理，没有一项是我实测过的；特别是 16GB 消费卡上能否 16 fps 实时，需要实测。

## 10. 总结

| | 参考怎么注入 | 历史怎么存 | 位置怎么处理 | 速度 / 硬件 |
|---|---|---|---|---|
| FlashHead | 通道拼接 | motion frames（无 KV Cache） | 无外推问题 | 1.3B，4090 Lite 96 fps |
| AURA | KV sink（首块 + 参考帧位置超前） | 滚动 KV：首块 + 最近 1 块，缓存最低噪声水平 | 周期重索引（5B）/ 位置截断（1.3B） | 1.3B，H100 上 20.7 fps |
| LiveTalk | sink（AHIS，3 块） | 干净 KV 预填，滚动 2 块 | 窗口内相对位置 | 1.3B 级，24.82 fps，TTFF 0.33 s |
| LiveAvatar | sink，AAS 换成自生成首块 | **带噪 KV**，timestep-forcing | Rolling RoPE | 14B，5×H100，45.2 fps |
| FlashTalk | cross-attn | motion frames | 无外推问题 | 14B，8×H800，32 fps |

核心结论：

- Muse 的“推断”基本成立：参考做 sink、位置要重映射、少步块因果学生；不确定的是它具体选了哪种位置方案、缓存存干净还是带噪。
- 1.3B 与 14B 的差别不只是“大一点”：14B 的 KV 和权重让它离开单消费卡，TPP 这类多卡流水线是为它设计的；1.3B 的瓶颈是算力，靠量化和融合解决。
- 长视频稳定靠三件事：身份来自可信的 sink、位置在训练范围内、历史不忠实地传递细节。
- 首帧延迟由块大小、步数、解码和网络共同决定；DiT 与 VAE 异步是几乎免费的提升。

## 11. 自检

1. 为什么 FlashHead 不能算“滚动 KV Cache”的例子？它怎样带历史、怎样注入参考？
2. Wan 1.3B 与 14B 每层的参数大致由什么组成？把每 token 的 KV 大小算出来。
3. 式 (1) 里，为什么说注意力的计算量可能超过线性层？AURA 1.3B 的数字是多少？
4. 为什么窗口内的历史块不需要重映射位置，而 sink 需要？
5. 设训练时 sink 在 $$\Delta\in[10,40]$$，推理 5 分钟（4 个 latent/秒）不重映射，$$\Delta$$ 是多少？按式 (4) 重映射后呢？
6. 用式 (6) 解释干净缓存下误差为什么随 $$\sqrt n$$ 增长，以及带噪缓存为什么有界。
7. History Corrupt 带来的代价是什么？AAS 怎样缓解？
8. 为什么说 TPP 与 History Corrupt 是一体两面？
9. LiveAvatar 的 TTFF 从 2 步的 0.68 s 增加到 4 步的 1.21 s，每步的增量说明了什么？
10. AURA 的 DiT 28.8 fps、VAE 96.9 fps，端到端 20.7 fps。DiT 与 VAE 是否重叠？异步后上限是多少？

<details markdown="1">
<summary>参考答案</summary>

1. 它没有 KV Cache。历史靠 motion frames（上一块末尾几帧重新作为条件送入网络），参考 latent 与输入噪声沿通道拼接。它是 Wan 2.1 1.3B 系，但在“怎么带历史、怎么注入参考”上和 AURA、LiveTalk、LiveAvatar 不同。
2. 每层：自注意力 $$4d^2$$、交叉注意力 $$4d^2$$、MLP $$2\,d\,d_{ff}$$。KV 大小每 token $$2Ld\times2$$ 字节：1.3B 为 $$2\times30\times1536\times2=180$$ KiB，14B 为 $$2\times40\times5120\times2=800$$ KiB。
3. 式 (1)：$$4LN_qN_kd$$，当 $$N_k$$（窗口 + sink + 当前块，AURA 里是 12 个 latent 帧）远大于 $$N_q$$（一块 4 个 latent 帧）时，注意力的比例就会上升。AURA 1.3B 一步注意力约 20.9 TFLOP，线性层约 16.0 TFLOP。
4. RoPE 只看相对位置，窗口里的块与当前块的相对距离永远不超过窗口大小，绝对编号再大也没关系。sink 的绝对位置固定，距离当前块越来越远，$$\Delta$$ 会进入训练时没见过的区间。
5. 不重映射：$$\Delta=0-1200=-1200$$（sink 在位置 0）。按式 (4)：$$\Delta=40-(1200\bmod30)=40$$，始终在 $$[10,40]$$ 内。
6. $$w_c=1$$ 时每块的新增误差 $$\delta_n$$ 被完整继承，是单位根，方差 $$ns^2$$，标准差 $$\sqrt n\,s$$。带噪缓存下训练出的 $$w_c<1$$，式 (6) 第二项的方差有界，误差到一个稳态后不再增长。
7. 代价是丢掉缓存里的高频细节，因此依赖 sink 提供身份和细节；若 sink 有分布偏差 $$\eta$$，会被稳态保留（$$w_s\eta/(1-w_c)$$），表现为偏色褪色。AAS 用模型自己生成的首块替换参考图当 sink，使 $$\eta$$ 变小。
8. TPP 要求每张卡只拿自己那一步所需的缓存，不在卡间传缓存。timestep-forcing 让缓存的噪声水平与当前块在该步的噪声水平一致，缓存天然属于该卡；若缓存是干净的或固定噪声，则缓存与每一步都不匹配，需要额外的传输或重算。
9. 每多一步加 0.265 s，等于 TPP 下每块的流水线间隔（12 帧 ÷ 45.2 fps）。说明首块要串联走完所有步，而稳态吞吐与步数无关，所以步数只影响 TTFF 不影响 fps。
10. 串行估计 $$1/(1/28.8+1/96.9)=22.2$$ fps，与 20.7 接近，说明基本没有重叠。异步后上限 $$\min(28.8,96.9)=28.8$$ fps。

</details>

## 12. 要点回顾

- Muse 的几处推断（sink、位置重映射、块因果少步学生、DiT/VAE 并行）都能在开源工作里找到对应；FlashHead 是用 motion frames 和通道拼接的另一条路线。
- 1.3B 和 14B 是同一结构：层数 30 对 40、宽度 1536 对 5120，每头 128 维，参数 1.39B 对 14.05B，每 token 的 KV 180 KiB 对 800 KiB。
- 1.3B 的窗口 KV 约 3 GiB，可以放进 16GB 卡，约束是算力；14B 的权重加 KV 超出单卡，只能走多卡和 TPP。
- 注意力的计算量（式 (1)）可能超过线性层，窗口里放多少块要权衡；AURA 保留“首块 + 最近 1 块”。
- 参考注入有通道拼接、KV sink、cross-attn 三种；KV sink 要处理位置，通道拼接要求空间对齐。
- RoPE 只看相对位置，窗口内的块安全，**长期缓存的 sink 才需要重映射**；方案有 Rolling RoPE、周期重索引、位置截断。
- 干净 KV Cache 对静态细节是单位根，误差随 $$\sqrt n$$ 增长；History Corrupt 存带噪历史，把运动留给历史、身份留给 sink，误差有界；代价是 sink 偏差被保留，AAS 缓解。
- timestep-forcing 让缓存噪声水平匹配当前块，既减闪烁，又是 TPP 能成立的前提。
- 块大小 3–4 个 latent 是经验最优；TTFF 随步数线性增加，而稳态 fps 在 TPP 下不依赖步数。
- DiT 与 VAE 异步几乎免费；AURA 的实测数字提示它没有做。
- 中小规模单卡部署：Wan 2.1 1.3B 系 + AURA 的蒸馏配方 + LiveAvatar 的长视频策略；服务器卡训练，16GB 消费卡上量化后推理。

> **易错点**
>
> 1. **“History Corrupt 让质量变差”是误解。** 它让局部细节的来源从历史变成 sink，整体反而稳定；代价只在场景剧烈变化时出现。
> 2. **“位置不重映射所有东西都会崩”是误解。** 窗口内相对位置安全，只有长期缓存的 sink 会出问题。
> 3. **“14B 一定比 1.3B 好”要看约束。** 本文的玩具仿真和手算都说明，对中小规模单卡部署而言 1.3B 的稳定性与可部署性才是主要矛盾。
> 4. **本文的玩具仿真只演示机制**，不能当成任何系统的性能预测；16GB 消费卡上的帧率是估算，需要实测。
