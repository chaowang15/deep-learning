---
date: 2026-12-02 14:40:00 -0800
updated: 2026-12-08 14:30:00 -0800
tags: [DiT, Multimodal, Evaluation, Distillation, "Video & Avatar"]
keywords: >-
  audio-driven avatar, lip sync, waveform, sampling rate, STFT, spectrogram, mel spectrogram, log-mel, phoneme, viseme, Wav2Vec 2.0, HuBERT, Whisper, Mimi, RVQ, speech VQ tokens, semantic codebook, acoustic codebook, audio cross-attention, adaLN, multi-condition CFG, audio guidance scale, co-articulation, look-ahead, causal 3D VAE, temporal alignment, SyncNet, LSE-C, LSE-D, ArcFace CSIM, FVD, dynamic collapse, DynaForcing, AvatarForcing, AURA, personalized avatar.
summary: >-
  声音怎样精准、自然、低延迟地驱动数字人的口型、表情和头部微动。先从零补齐音频基础：波形与采样、STFT 与频谱、mel 谱，以及音素与视素；再对比两条音频表示路线：Wav2Vec 2.0 / Whisper 一类的连续语音编码器（多层分工、流式窗口的边界效应），以及 Mimi 一类的离散语音 VQ token（语义码本与声学码本）；逐级算清 16 kHz 波形到 50 Hz 特征、25 fps 视频帧、4 倍时间压缩的因果 3D VAE latent 之间的对齐；讲交叉注意力（带时间掩码）、adaLN 和帧级相加三种注入写法，以及多条件 CFG 中音频强度的作用；分析协同发音、look-ahead 和延迟的权衡，静音与倾听状态；评测（SyncNet 的 LSE-C / LSE-D 及其局限）、Dynamic Collapse，最后给出个人定制数字人的数据与选型建议。附一个 CPU 几秒跑完的协同发音与 look-ahead 权衡实验。
layout: note
title: "音频驱动与口型同步：Wav2Vec2、语音 VQ Token 与协同发音"
description: "How audio drives a real-time avatar: audio basics (sampling, STFT, log-mel, phonemes and visemes), continuous speech encoders (Wav2Vec 2.0, Whisper, HuBERT) versus discrete speech VQ tokens (Mimi, RVQ), time alignment from 16 kHz audio to 50 Hz features, 25 fps frames and 4x-compressed causal VAE latents, audio injection (masked cross-attention, adaLN, frame-wise addition), multi-condition CFG, co-articulation and look-ahead latency trade-offs, SyncNet LSE-C/LSE-D, dynamic collapse in Self-Forcing distillation, and advice for personalized avatars. Includes a CPU toy experiment."
---

<style>
.alf{margin:1.6em 0}
.alf svg{width:100%;height:auto;display:block}
.alf figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.alf svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
.alf svg .sm{font-size:12px;fill:#667085}
.alf svg .xs{font-size:10.5px;fill:#667085}
.alf svg .lbl{font-size:13px;font-weight:600}
.alf svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.alf svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.alf svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.4}
.alf svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.4}
.alf svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.4}
.alf svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.4}
.alf svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.alf svg .arr.a{stroke:#2f5d8a} .alf svg .arr.w{stroke:#b5651d} .alf svg .arr.g{stroke:#3f7a4f} .alf svg .arr.v{stroke:#6a4c93}
.alfimg{margin:1.6em 0}
.alfimg img{width:100%;height:auto;display:block}
.alfimg figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# 音频驱动与口型同步：Wav2Vec2、语音 VQ Token 与协同发音

做实时数字人，画面质量只是一半，另一半是“声音怎样驱动画面”：嘴型要对得上，表情的强弱要和语气一致，头部还要有恰当的微动，而这一切必须在几十到几百毫秒的延迟内完成。[Muse Realtime Avatar 技术解析](/deep-learning/muse-realtime-avatar/)一文讲了整个系统，其中第 [4.3 节](/deep-learning/muse-realtime-avatar/#43-语音条件分支)只用一小节概括了“语音条件分支”；[快速视频扩散篇](/deep-learning/fast-video-diffusion/) 讲了怎样把视频模型蒸馏成少步、因果的学生。本文把音频这一侧单独拆开：用什么表示声音、怎样和视频时间轴对齐、怎样注入 DiT（见[DiT 篇](/deep-learning/dit/)）、为什么需要 look-ahead，以及怎样评价和排查问题。它也是后面“用自己的视频微调个人数字人”的数据和选型基础。

## 参考资料

本文主要参考 Wav2Vec 2.0 [[1]](#ref-1) 的结构和 Pasad 等人对它逐层的分析 [[4]](#ref-4)、Moshi 论文里的 Mimi 编解码器 [[5]](#ref-5)，以及几篇公开的音频驱动视频系统：Wan-S2V [[7]](#ref-7)、AURA [[6]](#ref-6)、AvatarForcing [[8]](#ref-8)、SoulX-FlashTalk [[9]](#ref-9)、DynaForcing [[10]](#ref-10)；评测部分参考 SyncNet [[11]](#ref-11) 和 Wav2Lip [[12]](#ref-12)。正文中用 [n] 标注具体出处；论文没有说的内容明确标为“推断”。

- <a id="ref-1"></a>**[1] 主论文（Wav2Vec 2.0）**：Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, Michael Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. NeurIPS 2020. [arXiv:2006.11477](https://arxiv.org/abs/2006.11477)。用到它的卷积特征编码器（步长 320，50 Hz）和 12 层 Transformer。
- <a id="ref-2"></a>**[2] HuBERT**：Wei-Ning Hsu et al. *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units*. 2021. [arXiv:2106.07447](https://arxiv.org/abs/2106.07447)。同样 50 Hz，目标是聚类得到的离散单元。
- <a id="ref-3"></a>**[3] Whisper**：Alec Radford et al. *Robust Speech Recognition via Large-Scale Weak Supervision*. 2022. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)。多语种弱监督编码器；固定 30 秒输入，编码器输出 50 Hz。
- <a id="ref-4"></a>**[4] 逐层分析**：Ankita Pasad, Ju-Chieh Chou, Karen Livescu. *Layer-wise Analysis of a Self-supervised Speech Representation Model*. ASRU 2021. [arXiv:2107.04734](https://arxiv.org/abs/2107.04734)。第 4.2 节“多层分工”的依据：音素信息在中间层最强，最后几层又回到接近输入的表示。
- <a id="ref-5"></a>**[5] Moshi / Mimi**：Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave, Neil Zeghidour. *Moshi: a speech-text foundation model for real-time dialogue*. 2024. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)，[代码](https://github.com/kyutai-labs/moshi)。Mimi 编解码器：24 kHz → 12.5 Hz，8 个码本，第一个码本从 WavLM 蒸馏语义。
- <a id="ref-6"></a>**[6] AURA**：Nathaniel Cohen, Nicolas Dufour, Amélie Royer, Alasdair Newson, Patrick Pérez. *AURA: AUdio-dRiven streaming Avatar*. Kyutai, 2026. [arXiv:2611.26540](https://arxiv.org/abs/2611.26540)，[博客](https://kyutai.org/blog/2026-11-20-aura/)，[代码](https://github.com/kyutai-labs/aura)。用 Mimi 的第一层（语义）连续 512 维 latent，经交叉注意力注入；无 look-ahead 的分块因果学生。
- <a id="ref-7"></a>**[7] Wan-S2V**：*Wan-S2V: Audio-Driven Cinematic Video Generation*. 2025. [arXiv:2508.18621](https://arxiv.org/abs/2508.18621)，[代码](https://github.com/Wan-Video/Wan2.2)。Wav2Vec 多层加权求和、因果 1D 卷积压成每 latent 帧若干音频 token、逐 latent 帧的音频注入。
- <a id="ref-8"></a>**[8] AvatarForcing**：Liyuan Cui et al. *AvatarForcing: One-Step Streaming Talking Avatars via Local-Future Sliding-Window Denoising*. 2026. [arXiv:2603.14331](https://arxiv.org/abs/2603.14331)，[代码](https://github.com/KlingAIResearch/AvatarForcing)。麦克风式流式 Wav2Vec 音频，look-ahead 0.48 s，加性调制注入。
- <a id="ref-9"></a>**[9] SoulX-FlashTalk**：*SoulX-FlashTalk: Real-Time Infinite Streaming of Audio-Driven Avatars via Self-Correcting Bidirectional Distillation*. 2025. [arXiv:2512.23379](https://arxiv.org/abs/2512.23379)，[代码](https://github.com/Soul-AILab/SoulX-FlashTalk)。14B，`chinese-wav2vec2-base` + 音频交叉注意力。
- <a id="ref-10"></a>**[10] DynaForcing**：*DynaForcing: Overcoming Dynamic Collapse in Self-Forcing Distillation for Streaming Avatar Generation*. 2026. [arXiv:2608.17707](https://arxiv.org/abs/2608.17707)。第 9.4 节 Dynamic Collapse 的成因和数字。
- <a id="ref-11"></a>**[11] SyncNet**：Joon Son Chung, Andrew Zisserman. *Out of Time: Automated Lip Sync in the Wild*. ACCV Workshop 2016. [PDF](https://www.robots.ox.ac.uk/~vgg/publications/2016/Chung16a/chung16a.pdf)。第 9.1 节口型同步指标的原理。
- <a id="ref-12"></a>**[12] Wav2Lip**：K R Prajwal, Rudrabha Mukhopadhyay, Vinay Namboodiri, C V Jawahar. *A Lip Sync Expert Is All You Need for Speech to Lip Generation In The Wild*. ACM MM 2020. [arXiv:2008.10010](https://arxiv.org/abs/2008.10010)，[代码](https://github.com/Rudrabha/Wav2Lip)。提出 LSE-D / LSE-C 这两个名字和评测脚本。
- <a id="ref-13"></a>**[13] SUPERB**：Shu-wen Yang et al. *SUPERB: Speech processing Universal PERformance Benchmark*. Interspeech 2021. [arXiv:2105.01051](https://arxiv.org/abs/2105.01051)。对冻结的自监督语音模型各层做可学习加权求和，是后来数字人论文“层加权”的来源之一。
- <a id="ref-14"></a>**[14] Wan**：Team Wan et al. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)。4×8×8 的因果 3D VAE，第 6 节的时间压缩来源。
- <a id="ref-15"></a>**[15] ArcFace**：Jiankang Deng, Jia Guo, Niannan Xue, Stefanos Zafeiriou. *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*. CVPR 2019. [arXiv:1801.07698](https://arxiv.org/abs/1801.07698)。第 9.3 节身份保持指标 CSIM 用它的人脸嵌入。
- <a id="ref-16"></a>**[16] Meta Muse 博客**：Meta AI Research. *Bringing Your Muse to Life*. 2026-09-23. [research.meta.ai](https://research.meta.ai/blog/bringing-your-muse-to-life)。只给出“语音 VQ token 同时送音频解码器和视频模型”，细节见上一篇。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 为什么口型比“音量驱动开合”难；两条音频表示路线 |
| 2 | 符号约定 | 采样率、特征率、帧率、latent 率的记号 |
| 3 | 声音信号基础 | 波形与采样；STFT 与频谱；mel 谱与 log-mel；音素、视素与协同发音；numpy 最小实现 |
| 4 | 连续语音编码器路线 | Wav2Vec2 的 50 Hz 特征；多层分工与层加权；流式窗口的边界效应 |
| 5 | 离散语音 VQ token 路线 | Mimi 的语义 / 声学码本；content 与 delivery；为什么能省掉编码器 |
| 6 | 时间轴对齐 | 16 kHz → 50 Hz → 25 fps → 6.25 Hz 的索引和张量形状 |
| 7 | 注入 DiT 与音频 CFG | 带时间掩码的交叉注意力、adaLN、帧级相加；音频强度 $$s_a$$ |
| 8 | 协同发音、look-ahead 与延迟 | 嘴先于声音动；麦克风驱动 vs 自家语音流；静音和倾听状态；CPU 实验 |
| 9 | 评测与失败模式 | SyncNet / LSE-C / LSE-D 的原理和局限；CSIM、FVD；Dynamic Collapse |
| 10 | 个人定制数字人的工程启发 | 数据归一化、编码器选型、±40 ms 音画偏移 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

不需要音频或信号处理背景：[第 3 节](#3-声音信号基础)从波形讲起，把后文用到的采样率、频谱、mel 谱和音素 / 视素都补齐。下面几项是视频和生成模型一侧的前置知识。

- **DiT 与条件注入**：adaLN 和交叉注意力两种条件写法，见 [DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)、[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)。
- **多条件 CFG**（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）：$$s_r$$、$$s_a$$ 两个强度和三次网络调用，见[快速视频扩散篇第 3.2 节](/deep-learning/fast-video-diffusion/#32-多条件-cfg)。
- **因果视频模型与 Self-Forcing / DMD**：见[快速视频扩散篇第 4 节](/deep-learning/fast-video-diffusion/#4-dmd分布匹配蒸馏)和[第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)；第 9.4 节会用到反向 KL 的“找模式”性质，见[数学基础第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)。
- **视频 VAE 与 latent**：空间 8 倍、时间 4 倍压缩的因果 3D VAE，见 [Muse 篇第 4.1 节](/deep-learning/muse-realtime-avatar/#41-视频-vae把像素压到-latent)。
- **VQ-VAE 与多级码本**：离散码本的基本概念，见 [VAE 篇第 7 节](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent)。

## 1. 背景

### 1.1 “让嘴跟着声音动”为什么不简单

最朴素的办法是：取音频的响度（RMS 包络），响度大就张嘴，小就闭嘴。这在动画里叫“音量驱动嘴型”，能做出“在说话”的感觉，但一眼就假，原因至少有四个：

1. **嘴型由发音内容决定，不只由音量决定。** “妈”和“啊”可能一样响，但前者要闭唇再张开，后者是大开口。要区分它们，需要音素级的信息。
2. **嘴先于声音动。** 说“你好”时，嘴唇在声音出来之前就已经开始准备；这叫**协同发音**（co-articulation，见[第 8 节](#8-协同发音look-ahead-与延迟-口型权衡)）。只看当前时刻的声音，嘴型总会慢半拍。
3. **说话方式（语气、情绪）影响幅度和表情。** 同一句话，平静地说和激动地喊，嘴张的幅度、眉毛、头部动作都不同。
4. **没声音的时候也要有画面。** 停顿、听对方说话时，画面不能僵住，也不能乱动嘴。

所以音频一侧要回答三个问题（声音信号本身的基础知识先在第 3 节补齐）：**用什么表示声音**（第 4、5 节），**怎样让它和视频时间轴严格对齐**（第 6 节），**怎样把它送进视频模型**（第 7 节），然后是实时场景特有的**延迟与口型的权衡**（第 8 节）。

### 1.2 两条路线

<figure class="alf">
<svg viewBox="0 0 1040 330" role="img" aria-label="两条音频表示路线">
<rect class="io" x="20" y="125" width="120" height="70" rx="8"/><text class="lbl" x="80.0" y="157.0" text-anchor="middle">波形</text><text class="xs" x="80.0" y="173.0" text-anchor="middle">16 kHz，(N,)</text>
<text class="lbl" x="450" y="24" text-anchor="middle">路线 A：连续语音编码器</text>
<rect class="blue" x="190" y="40" width="150" height="60" rx="8"/><text class="lbl" x="265.0" y="67.0" text-anchor="middle">CNN 特征编码器</text><text class="xs" x="265.0" y="83.0" text-anchor="middle">步长 320 → 50 Hz</text>
<rect class="blue" x="370" y="40" width="150" height="60" rx="8"/><text class="lbl" x="445.0" y="67.0" text-anchor="middle">Transformer × 12</text><text class="xs" x="445.0" y="83.0" text-anchor="middle">(B,13,T,768)</text>
<rect class="blue" x="550" y="40" width="140" height="60" rx="8"/><text class="lbl" x="620.0" y="67.0" text-anchor="middle">层加权求和</text><text class="xs" x="620.0" y="83.0" text-anchor="middle">(B,T,768)</text>
<path class="arr " d="M140 150 C165 150 165 70 188 70" marker-end="url(#ah)"/>
<path class="arr a" d="M340 70 H368" marker-end="url(#ah-a)"/>
<path class="arr a" d="M520 70 H548" marker-end="url(#ah-a)"/>
<text class="lbl" x="450" y="236" text-anchor="middle">路线 B：离散语音 VQ token</text>
<rect class="violet" x="190" y="250" width="150" height="60" rx="8"/><text class="lbl" x="265.0" y="277.0" text-anchor="middle">因果卷积编码器</text><text class="xs" x="265.0" y="293.0" text-anchor="middle">步长 1920 → 12.5 Hz</text>
<rect class="violet" x="370" y="250" width="150" height="60" rx="8"/><text class="lbl" x="445.0" y="277.0" text-anchor="middle">Split RVQ × 8</text><text class="xs" x="445.0" y="293.0" text-anchor="middle">(B,8,T)</text>
<rect class="violet" x="550" y="250" width="140" height="60" rx="8"/><text class="lbl" x="620.0" y="277.0" text-anchor="middle">码本嵌入求和</text><text class="xs" x="620.0" y="293.0" text-anchor="middle">(B,T,512)</text>
<path class="arr " d="M140 170 C165 170 165 280 188 280" marker-end="url(#ah)"/>
<path class="arr v" d="M340 280 H368" marker-end="url(#ah-v)"/>
<path class="arr v" d="M520 280 H548" marker-end="url(#ah-v)"/>
<rect class="warm" x="560" y="150" width="130" height="50" rx="8"/><text class="lbl" x="625.0" y="172.0" text-anchor="middle">语音 LM / TTS</text><text class="xs" x="625.0" y="188.0" text-anchor="middle">直接产出 token</text>
<path class="arr w" d="M625 200 V248" marker-end="url(#ah-w)"/>
<rect class="box" x="760" y="125" width="130" height="70" rx="8"/><text class="lbl" x="825.0" y="157.0" text-anchor="middle">时间对齐</text><text class="xs" x="825.0" y="173.0" text-anchor="middle">重采样 + 因果 1D 卷积</text>
<path class="arr a" d="M690 70 C735 70 735 150 758 150" marker-end="url(#ah-a)"/>
<path class="arr v" d="M690 280 C735 280 735 175 758 175" marker-end="url(#ah-v)"/>
<rect class="green" x="920" y="125" width="100" height="70" rx="8"/><text class="lbl" x="970.0" y="157.0" text-anchor="middle">DiT</text><text class="xs" x="970.0" y="173.0" text-anchor="middle">音频注入</text>
<path class="arr g" d="M890 160 H918" marker-end="url(#ah-g)"/>
<text class="xs" x="360" y="125" text-anchor="middle">编码器读波形，偏声学 / 音素</text>
<text class="xs" x="360" y="215" text-anchor="middle">语义码本 + 声学码本</text>
</svg>
<figcaption><b>图 1　两条音频表示路线。</b> A：用冻结的语音编码器（Wav2Vec 2.0、HuBERT、Whisper）从波形里读出每 20 ms 一个的连续特征，常取多层加权。B：用神经语音编解码器（Mimi）把波形压成 12.5 Hz 的多码本离散 token；如果系统本身有语音模型（TTS / 语音 LM），这些 token 可以直接由它产出，不必先解码成波形再重新编码。两条路线最后都要经过“时间对齐”变成每个 latent 帧对应的若干个音频向量，再注入 DiT。</figcaption>
</figure>

- **路线 A：连续语音编码器。** Wan-S2V [[7]](#ref-7)、SoulX-FlashTalk [[9]](#ref-9)、AvatarForcing [[8]](#ref-8) 和 EchoMimicV3 的开源实现都用 Wav2Vec 系的编码器（具体版本以各自仓库为准；OmniHuman、Hallo3 等其他离线模型的音频编码器本文没有逐一核对）。优点是技术成熟、预训练模型多、有现成的中文版本；缺点是编码器本身是双向 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)），流式使用有边界效应，需要额外的 look-ahead。
- **路线 B：离散语音 VQ token。** AURA [[6]](#ref-6) 用 Mimi 的语义码本；Muse 博客 [[16]](#ref-16) 说语音模型的 VQ token 同时送给音频解码器和视频模型（具体 tokenizer 没有公开）。优点是 token 和声音天然同步，系统里不需要再跑一个音频编码器；缺点是视频模型和语音 tokenizer 耦合。

### 1.3 读完应该知道什么

读完本文，你应该能：说清 16 kHz 采样、25 ms 窗 / 10 ms 帧移的 STFT 和 80 维 log-mel 各是什么、为什么嘴型要按视素而不是音量来想；算出任意一个 latent 帧对应哪一段波形和哪几个 50 Hz 特征；说清为什么 Wav2Vec2 的最后几层不一定“更语义”、为什么常取多层；说清 Mimi 的两类码本各携带什么，以及它为什么能省掉一个音频编码器；知道交叉注意力为什么要加时间掩码、$$s_a$$ 调大调小会怎样；理解 look-ahead 与延迟的权衡，并知道麦克风驱动和自家语音流驱动在这件事上的本质差别；知道 LSE-C 能说明什么、不能说明什么，以及 Self-Forcing + DMD 蒸馏后动作变小的原因。后面按这个顺序展开，第 8.3 节有一个 CPU 几秒钟能跑完的实验，把协同发音和 look-ahead 的权衡画成曲线。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$w\in\mathbb{R}^{N}$$ | 16 kHz 单声道波形，$$N$$ 个采样点 | `wav` | `(B, N)` |
| $$f_s$$ | 采样率，本文取 16 kHz（Mimi 为 24 kHz） | `sr` | 标量 |
| $$N_{\text{win}},\ N_{\text{hop}},\ N_{\text{fft}}$$ | STFT 的窗长、帧移、FFT 点数（采样点），常取 400、160、400 | `win`、`hop`、`n_fft` | 整数 |
| $$\phi[n]$$ | 窗函数（Hann 窗） | `window` | `(N_win,)` |
| $$X[\ell,u]$$ | STFT 第 $$\ell$$ 帧、第 $$u$$ 个频率点的复数系数 | `spec` | `(B, T_s, N_fft/2+1)` |
| $$F_{b,u}$$ | mel 滤波器组：第 $$b$$ 个三角滤波器在频率点 $$u$$ 上的权重 | `fb` | `(n_mels, N_fft/2+1)` |
| $$S[\ell,b]$$ | log-mel 谱 | `logmel` | `(B, T_s, n_mels)` |
| $$h^{(l)}_t$$ | Wav2Vec2 第 $$l$$ 层、第 $$t$$ 个 50 Hz 特征（$$l=0$$ 是 CNN 投影后的输入） | `hidden_states[l]` | `(B, T_a, 768)` |
| $$\lambda_l$$ | 层加权的可学习权重，$$\mathrm{softmax}$$ 归一化 | `layer_w` | `(L+1,)` |
| $$a_t=\sum_l\lambda_l h^{(l)}_t$$ | 层加权后的音频特征 | `a` | `(B, T_a, 768)` |
| $$c_t^{(q)}$$ | Mimi 第 $$q$$ 个码本在第 $$t$$ 个 12.5 Hz 步的索引 | `codes` | `(B, Q, T_m)`，$$Q=8$$ |
| $$f_a,\ f_v,\ f_z$$ | 音频特征率、视频帧率、latent 率：50 Hz、25 fps、6.25 Hz | | 标量 |
| $$k$$、$$j$$ | 视频帧下标、latent 帧下标 | | 整数 |
| $$p,\ f$$ | 窗口向过去 / 未来看的特征个数（look-ahead 为 $$f/f_a$$ 秒） | | 整数 |
| $$s_r,\ s_a$$ | 参考图、音频的 CFG 强度 | | 标量 |
| $$M_{j,n}$$ | 交叉注意力的时间掩码，允许为 0、禁止为 $$-\infty$$ | `attn_mask` | `(f, T_a)` |
| $$m(t)$$ | 嘴部开合度（真值） | | 标量曲线 |
| $$\tau$$ | 音画偏移 | | ms |

## 3. 声音信号基础

这一节给没有接触过音频的读者补齐后文要用的概念：声音在计算机里是一个什么样的张量（3.1），怎样从波形里看出频率（3.2），语音模型为什么常用 mel 谱（3.3），以及从“声音”到“嘴型”之间隔着的音素和视素（3.4）。最后用几十行 numpy 把 log-mel 完整算一遍（3.5）。

### 3.1 波形与采样

声音是空气压强围绕大气压的微小起伏。麦克风把它变成电压，再每隔固定的时间取一个值（**采样**），得到一维序列 $$w[0],w[1],\dots,w[N-1]$$，这就是**波形**。每秒取的点数是**采样率** $$f_s$$：16 kHz 表示每 $$1/16000$$ 秒（62.5 μs）取一个点，1 秒音频就是 16000 个数。

**为什么语音常用 16 kHz。** 采样定理（奈奎斯特采样定理）说，采样率为 $$f_s$$ 时，只有低于 $$f_s/2$$ 的频率成分能被无失真地表示；$$f_s/2$$ 叫**奈奎斯特频率**，高于它的成分会“折叠”成假的低频（**混叠**），所以降采样之前要先做低通滤波。16 kHz 对应 8 kHz 的上限。决定元音音色的共振峰（见 3.2）大多在 4 kHz 以下，电话用 8 kHz 采样、只保留约 3.4 kHz 以下的成分也能听懂；16 kHz 再把 /s/、/f/ 这类清擦音在 4–8 kHz 的大部分能量保留下来，对语音识别和口型都已足够，数据量却只有 CD 音质（44.1 kHz）的约三分之一。Wav2Vec 2.0、HuBERT、Whisper 都在 16 kHz 上训练，其他采样率的音频要先重采样到 16 kHz。

**数值范围和声道。** 音频文件里的采样值常是 16 位整数（位深 16 bit，取值 $$-32768$$ 到 $$32767$$），读进来后除以 32768，归一化到 $$[-1,1)$$；立体声把两个声道取平均，变成单声道。所以模型的输入就是形状为 `(B, N)` 的浮点张量：$$B$$ 段音频，每段 $$N$$ 个采样点（第 2 节的 $$w$$）。

和图像相比，波形有两个特点：一是很长，1 秒就有 16000 个数；二是单个采样点几乎没有含义，它只是某一瞬间的气压，信息藏在几十到几百个点组成的振动模式里。这就是下一步要“看频率”的原因。

### 3.2 频谱与短时傅里叶变换（STFT）

**为什么看频率。** 同一个元音，不同的人、不同的音高说出来，波形细节千差万别，但它的“频率配方”相当稳定。元音和鼻音这类**浊音**由声带的周期振动产生，振动频率叫**基频**（男声约 100–150 Hz，女声约 200–250 Hz），能量集中在基频的整数倍（**谐波**）上；口腔和咽腔像一组共鸣腔，会放大某几个频段，这些能量峰叫**共振峰**（formant），从低到高记作 F1、F2、F3。嘴张得越大 F1 越高，舌位越靠前 F2 越高：/a/ 大约是 F1 ≈ 700 Hz、F2 ≈ 1200 Hz，/i/ 大约是 F1 ≈ 300 Hz、F2 ≈ 2300 Hz。共振峰由声道的形状决定，而嘴型是声道形状的一部分，这就是“从声音推出嘴型”的物理基础。/s/ 这类**清擦音**没有周期振动，是气流摩擦产生的宽带噪声，能量集中在 4 kHz 以上。

**离散傅里叶变换（DFT）** 把一段长为 $$K$$ 的信号写成 $$K$$ 个复正弦的叠加，第 $$u$$ 个系数的模衡量信号里有多少频率为 $$u f_s/K$$ Hz 的成分。语音的频率配方随时间不断变化（一个音素只持续几十到一百多毫秒），对整段做一次 DFT 会把不同时刻的内容混在一起。所以要**分帧**：取一小段，假设信号在这一小段内近似平稳，乘上窗函数后做 DFT；再向后挪一点，重复。这就是**短时傅里叶变换**（STFT）：

<span id="eq-1"></span>

$$
X[\ell,u]=\sum_{n=0}^{N_{\text{win}}-1} w[\ell N_{\text{hop}}+n]\;\phi[n]\;e^{-\mathrm{i}\,2\pi u n/N_{\text{fft}}},\qquad u=0,1,\dots,\tfrac{N_{\text{fft}}}{2}
\tag{1}
$$

其中 $$\ell$$ 是帧下标，第 $$\ell$$ 帧从第 $$\ell N_{\text{hop}}$$ 个采样点开始；$$N_{\text{win}}$$ 是窗长，$$N_{\text{hop}}$$ 是相邻两帧起点的距离（**帧移**）；$$\phi[n]$$ 是窗函数；$$N_{\text{fft}}$$ 是 DFT 的点数（不小于窗长，不足的部分补零，本文取两者相等）；$$\mathrm{i}$$ 是虚数单位；$$u$$ 是频率点，对应 $$u f_s/N_{\text{fft}}$$ Hz。实信号的 DFT 共轭对称，后一半是前一半的复制，所以只保留 $$N_{\text{fft}}/2+1$$ 个频率点（即 `rfft`）。

**常用设定。** 窗长 25 ms（400 点）、帧移 10 ms（160 点），相邻帧重叠 15 ms，每秒 100 帧；$$N_{\text{fft}}=400$$ 时有 201 个频率点，间隔 $$f_s/N_{\text{fft}}=40$$ Hz。窗函数常用 **Hann 窗** $$\phi[n]=\tfrac12-\tfrac12\cos(2\pi n/N_{\text{win}})$$：直接截一段相当于乘了矩形窗，两端的突变会在频谱上产生大量虚假的旁瓣（**频谱泄漏**），Hann 窗两端平滑地降到 0，泄漏小得多。帧数 $$T_s$$ 取决于是否在两端补边：

<span id="eq-2"></span>

$$
T_s=\left\lfloor\frac{N-N_{\text{win}}}{N_{\text{hop}}}\right\rfloor+1\ \ (\text{不补边}),\qquad
T_s=\left\lfloor\frac{N}{N_{\text{hop}}}\right\rfloor+1\ \ (\text{两端各补 } N_{\text{fft}}/2)
\tag{2}
$$

`torch.stft` 默认 `center=True`，就是第二种：两端各补 $$N_{\text{fft}}/2$$ 个点，让第 $$\ell$$ 帧的中心正好落在 $$\ell N_{\text{hop}}$$ 处。1 秒 16 kHz 音频不补边是 98 帧，补边是 101 帧。第 4.1 节 Wav2Vec 2.0 的帧数公式（式 (5)）是同一个形式，相当于窗长 400、帧移 320。

**时间分辨率和频率分辨率不能兼得。** 窗长同时决定两件事：频率点的间隔是 $$f_s/N_{\text{win}}$$，一帧在时间上覆盖 $$N_{\text{win}}/f_s$$，两者的乘积恒为 1。窗越长，频率越细，但时间越模糊（一次几十毫秒的闭唇可能被抹进相邻的元音里）；窗越短则反过来。25 ms 是语音的经典折中：能大致分开相距 100 Hz 以上的谐波，又比一个音素的持续时间短。

**幅度谱、功率谱与 dB。** $$|X[\ell,u]|$$ 是幅度谱，$$|X[\ell,u]|^2$$ 是功率谱。语音各频段的能量能差好几个数量级（元音的低频谐波比高频噪声强几十 dB），直接画线性值只能看到最亮的几条，所以通常取对数，用分贝表示：$$10\log_{10}|X[\ell,u]|^2$$ dB。对数也更接近人耳对响度的感知。以时间为横轴、频率为纵轴、dB 为颜色画出来，就是**语谱图**（spectrogram），见图 2(b)。

### 3.3 mel 谱与 log-mel

人耳对频率的分辨大致是对数式的：100 Hz 和 200 Hz 听起来差别很大，5000 Hz 和 5100 Hz 几乎听不出差别。STFT 的频率点却是等间隔的，201 个点里有一大半落在 4–8 kHz 这些对语音内容不那么关键的高频上。**mel 刻度**把频率 $$\nu$$（Hz）换成一个大致符合听感的刻度：

<span id="eq-3"></span>

$$
\mathrm{mel}(\nu)=2595\,\log_{10}\!\Big(1+\frac{\nu}{700}\Big)
\tag{3}
$$

它在约 700 Hz 以下近似线性，以上近似对数；1000 Hz 约等于 1000 mel，0–8 kHz 对应 0–2840 mel。

**三角滤波器组。** 在 mel 轴上从 0 到 $$\mathrm{mel}(f_s/2)$$ 等间隔取 $$n_{\text{mels}}+2$$ 个点，换回 Hz。相邻的三个点（左端、中心、右端）构成第 $$b$$ 个三角滤波器 $$F_{b,\cdot}$$：中心处权重为 1，向两端线性降到 0。这样低频的滤波器窄、高频的滤波器宽。把每一帧的功率谱用这组滤波器加权求和，再取对数，就是 **log-mel 谱**：

<span id="eq-4"></span>

$$
S[\ell,b]=\log\Big(\sum_{u=0}^{N_{\text{fft}}/2}F_{b,u}\,\big|X[\ell,u]\big|^2+\varepsilon\Big),\qquad b=0,\dots,n_{\text{mels}}-1
\tag{4}
$$

其中 $$\varepsilon$$ 是一个很小的正数（如 $$10^{-10}$$），避免对 0 取对数。每帧从 201 维压到 80 维：低频的细节基本保留，高频被合并，同时谐波的细条纹被部分抹平，剩下以共振峰为主的“谱包络”。这正是区分音素最有用的信息。

**常见设定和后文的位置。** 80 维 log-mel 是 TTS（声学模型输出、声码器输入）和 Whisper [[3]](#ref-3) 的常见设定。Whisper 用 16 kHz、25 ms 窗、10 ms 帧移的 80 维 log-mel（large-v3 改成 128 维），30 秒输入是 3000 帧，编码器开头步长为 2 的卷积再把它变成 1500 个 50 Hz 的特征（第 4.1 节）。各家实现在滤波器的归一化方式、对数之后的截断和缩放上不尽相同，训练和推理必须用同一套。对 log-mel 再做一次离散余弦变换（DCT）并保留前 13 维，就是 **MFCC**，第 9.1 节 SyncNet 的音频输入就是它。

后文几种音频模型的输入各不相同：

- **Wav2Vec 2.0、HuBERT 直接吃波形**（只做零均值、单位方差的归一化）。它们开头的 7 层卷积相当于一个可学习的“分帧 + 滤波器组”，总步长 320 点就是 20 ms 的帧移（第 4.1 节）。
- **Whisper 吃 log-mel**：分帧和滤波器组是固定的，学习从 log-mel 开始。
- **Mimi 吃 24 kHz 波形**（第 5.1 节），**SyncNet 吃 MFCC**（第 9.1 节）。

<figure class="alfimg">
<img src="/deep-learning/assets/audio-driven-lipsync/audio-basics.png" alt="Waveform, STFT log spectrogram and 80-band log-mel of a synthetic speech-like signal"/>
<figcaption><b>图 2　同一段 1 秒合成语音的三种表示。</b> 信号由脚本合成，不是真人录音：约 120 Hz 的声门脉冲串经过三个随时间变化的共振峰滤波器，模拟元音 /a/ 滑向 /i/，中间一段高通噪声模拟清擦音 /s/，最后再来一小段 /a/。(a) 波形：16 kHz 单声道，幅度在 $$[-1,1]$$ 内，只能看出哪里有声、哪里是噪声；(b) STFT 的对数功率谱（25 ms Hann 窗、10 ms 帧移、201 个频率点）：横向的细条纹是基频的谐波，亮带是共振峰，/a/→/i/ 时 F1 下降、F2 上升，/s/ 的能量集中在 4 kHz 以上；(c) 80 维 log-mel：低频被拉开、高频被压缩，共振峰的走向更醒目。纵轴是 mel 滤波器的编号，不是线性的 Hz。</figcaption>
</figure>

### 3.4 音素、视素与协同发音

**音素**（phoneme）是一种语言里能区分意义的最小语音单位。“八”（bā）和“趴”（pā）只差开头的 /b/ 和 /p/，所以它们是两个音素。普通话有 20 多个声母和 30 多个韵母，英语大约有 40 个音素。

**视素**（viseme）是从嘴型上能区分的类别。很多音素的差别发生在声带（是否振动）、气流（是否送气）或舌根，从外面看不见，所以音素到视素是**多对一**的。

| 视素类别 | 嘴型 | 对应的音素（例） |
|---|---|---|
| 双唇闭合 | 上下唇合拢 | /b/ /p/ /m/ |
| 唇齿 | 上齿轻触下唇 | /f/ /v/ |
| 大开口 | 下颌下降，嘴张大 | /a/ |
| 展唇 | 嘴角向两边拉开 | /i/ |
| 圆唇 | 嘴唇撮圆前突 | /u/ /o/ |
| 舌根音 | 嘴型由前后元音决定 | /g/ /k/ /h/ |

MPEG-4 的面部动画标准定义了 14 个视素再加一个中性嘴型；不同系统的分类粒度不同，但都比音素少得多。这有两个推论。第一，从嘴型读出说的是什么（唇读）是一对多的，有歧义；反过来，从声音推嘴型基本是多对一的，确定性高得多，这是“音频驱动口型”能学好的原因。现代系统一般不显式标注音素或视素，而是让语音编码器的特征隐式地携带音素信息（第 4.2 节）。

第二，嘴型**不能逐帧查表**。“苏”（sū）和“斯”（sī）的开头都是 /s/，但说“苏”时嘴唇在 /s/ 阶段就已经撮圆，说“斯”时则是展唇；同一个音素有两种嘴型，差别来自**后面**的元音。相邻音素的发音动作互相重叠，这就是**协同发音**，它的方向常常是“提前”：嘴为下一个音做准备的时候，那个音还没发出来。所以要决定 $$t$$ 时刻的嘴型，模型需要看到 $$t$$ 之后的一小段音频，这就是 **look-ahead** 的直觉来源；它和延迟怎样权衡，在[第 8 节](#8-协同发音look-ahead-与延迟-口型权衡)展开。

### 3.5 一个可以运行的最小例子：用 numpy 算 log-mel

下面的代码只用 numpy 实现分帧、Hann 窗、`rfft`、mel 滤波器组和对数，并和 `torch.stft` 对比（CPU 上不到 1 秒）。输入是 1 秒的线性调频信号（瞬时频率从 200 Hz 线性升到 1400 Hz），频率随时间变化，方便检查结果。

```python
import numpy as np
import torch

sr, n_fft, hop, n_mels = 16000, 400, 160, 80            # 25 ms 窗、10 ms 帧移、80 维 mel
t = np.arange(sr) / sr                                   # 1 秒
wav = 0.5 * np.sin(2 * np.pi * (200 + 600 * t) * t)      # 线性调频：瞬时频率 200 + 1200 t Hz
wav += 0.01 * np.random.default_rng(0).standard_normal(sr)

def stft_power(x, n_fft=400, hop=160):
    x = np.pad(x, n_fft // 2, mode="reflect")            # center=True：两端各补 n_fft/2
    T = (len(x) - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + hop * np.arange(T)[:, None]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)   # 周期 Hann 窗
    return np.abs(np.fft.rfft(x[idx] * win, axis=-1)) ** 2           # (T, n_fft//2+1)

def mel_filterbank(sr=16000, n_fft=400, n_mels=80):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = inv(np.linspace(0, mel(sr / 2), n_mels + 2))             # n_mels+2 个等 mel 间隔的端点
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))

P = stft_power(wav)
fb = mel_filterbank()
logmel = np.log10(np.maximum(P @ fb.T, 1e-10))
print(wav.shape, P.shape, fb.shape, logmel.shape)
# (16000,) (101, 201) (80, 201) (101, 80)

ref = torch.stft(torch.from_numpy(wav), n_fft, hop, window=torch.hann_window(n_fft, dtype=torch.float64),
                 center=True, pad_mode="reflect", return_complex=True).abs().pow(2).T.numpy()
print("max rel err vs torch.stft:", np.abs(ref - P).max() / ref.max())
# max rel err vs torch.stft: 9.129392986573423e-16
print("peak bin of frame 50:", P[50].argmax() * sr / n_fft, "Hz")
# peak bin of frame 50: 800.0 Hz
```

几个要点：

- **形状**：1 秒波形 `(16000,)` → 功率谱 `(101, 201)`（101 帧、201 个频率点）→ log-mel `(101, 80)`。加上 batch 维就是 `(B, T_s, 80)`，每秒 100 帧，是 Wav2Vec2 特征率（50 Hz）的 2 倍。
- **和 `torch.stft` 一致**：相对误差在 $$10^{-15}$$ 量级，只是 float64 的舍入误差。`torch.hann_window` 默认是“周期”Hann 窗（分母是 $$N_{\text{win}}$$ 而不是 $$N_{\text{win}}-1$$），手写时要对上。
- **频率读得出来**：第 50 帧的中心在 0.5 s，调频信号此刻的瞬时频率是 $$200+1200\times0.5=800$$ Hz，功率最大的频率点正好是 $$20\times40=800$$ Hz。

图 2 由 `code/avatar/audio_basics_figs.py` 生成，用的是同样的分帧、Hann 窗和 mel 滤波器组，只是把输入换成合成的元音和擦音（不装任何包，约 2 秒跑完）。

#### 代码检查

接着上面的代码运行：

```python
N = len(wav)
assert P.shape == (1 + N // hop, n_fft // 2 + 1) == (101, 201)    # 式 (2)，两端补边
assert (N - n_fft) // hop + 1 == 98                                # 式 (2)，不补边
assert abs(2595 * np.log10(1 + 1000 / 700) - 1000) < 0.1           # 1000 Hz ≈ 1000 mel
assert fb.shape == (80, 201) and (fb.sum(axis=1) > 0).all()        # 每个 mel 滤波器都非空
assert np.all(np.diff(fb.argmax(axis=1)) >= 0)                     # 滤波器中心频率单调不减
assert np.abs(ref - P).max() / ref.max() < 1e-10                   # 与 torch.stft 一致
assert abs(P[50].argmax() * sr / n_fft - 800) <= sr / n_fft        # 0.5 s 处的瞬时频率是 800 Hz
print("all checks passed")
# all checks passed
```

“每个 mel 滤波器都非空”值得单独检查：$$N_{\text{fft}}=400$$ 时频率点间隔 40 Hz，而 80 维 mel 在最低频处相邻中心只差约 20 Hz。如果用“把端点取整到最近的频率点”的写法，低频会出现全零的滤波器；上面按连续频率计算三角形的权重，就不会出现这个问题。`audio_basics_figs.py` 的 `checks()` 也用 `assert` 检查了同样的帧数、非空滤波器和与 `torch.stft` 的一致性。

## 4. 连续语音编码器路线

### 4.1 Wav2Vec 2.0 的前半段：波形怎样变成 50 Hz 的特征

Wav2Vec 2.0 [[1]](#ref-1) 由两部分组成：7 层一维卷积的**特征编码器**，和随后的 **Transformer 上下文网络**。卷积部分的核宽和步长是

$$
\text{kernel}=(10,3,3,3,3,2,2),\qquad \text{stride}=(5,2,2,2,2,2,2).
$$

总步长是各层步长的乘积 $$5\cdot2^6=320$$ 个采样点，16 kHz 下就是 20 ms，即 **50 Hz**。感受野（见[神经网络基础第 4.1.2 节](/deep-learning/nn-basics/#412-下采样与感受野)）按“每层累加 $$(k-1)\times$$ 前面各层步长的乘积”算：

$$
1+9\cdot1+2\cdot5+2\cdot10+2\cdot20+2\cdot40+1\cdot80+1\cdot160=400,
$$

也就是 400 个采样点（25 ms）。所以 $$N$$ 个采样点会得到

<span id="eq-5"></span>

$$
T_a=\left\lfloor\frac{N-400}{320}\right\rfloor+1
\tag{5}
$$

个特征。2 秒音频（$$N=32000$$）是 $$\lfloor 31600/320\rfloor+1=99$$ 个，不是整 100 个：这是后面“对齐”时要小心的一个小偏差。这个计算在第 8.3 节的脚本里用 `assert` 检查过。

<details class="callout" markdown="1">
<summary>推导：7 层 1D 卷积的 400 点感受野怎么算出来的？</summary>

设第 $$i$$ 层的卷积核宽为 $$k_i$$、步长为 $$s_i$$，前 $$i-1$$ 层的累积步长为 $$S_{i-1} = \prod_{m=1}^{i-1} s_m$$（$$S_0 = 1$$）。每经过一层，感受野按 $$r_i = r_{i-1} + (k_i - 1)\,S_{i-1}$$ 递增（$$r_0 = 1$$）：
- 第 1 层（$$k=10, s=5$$）：$$r_1 = 1 + 9\times 1 = 10$$，$$S_1 = 5$$；
- 第 2 层（$$k=3, s=2$$）：$$r_2 = 10 + 2\times 5 = 20$$，$$S_2 = 10$$；
- 第 3–5 层（均为 $$k=3, s=2$$）：依次得 $$r_3 = 40,\ r_4 = 80,\ r_5 = 160$$，$$S_5 = 80$$；
- 第 6–7 层（均为 $$k=2, s=2$$）：$$r_6 = 160 + 1\times 80 = 240$$，$$r_7 = 240 + 1\times 160 = 400$$，总步长 $$S_7 = 320$$。

等价地，整段 7 层 CNN 相当于一个核宽 400、步长 320 的单层卷积，因此长度为 $$N$$ 的波形输出点数就是式 (5) 的 $$\lfloor(N-400)/320\rfloor + 1$$。

</details>

之后是 12 层（Base）或 24 层（Large）Transformer，每个特征向量 768 维（Base）或 1024 维（Large）。Transformer 是**双向**的，用的是自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）：每个 50 Hz 的特征能看到整段输入。这一点决定了第 4.4 节的流式问题。HuBERT [[2]](#ref-2) 沿用同一套 CNN，所以也是 50 Hz；Whisper [[3]](#ref-3) 的输入是 100 Hz 的 80 维 log-mel，编码器里的步长为 2 的卷积把它降到 50 Hz，但它**固定吃 30 秒**的输入（不足补零），30 秒得到 1500 个特征，做流式要自己处理这个固定窗口。

### 4.2 多层的层级分工：为什么常取多层

直觉上会觉得“浅层偏声学、深层偏语义”。对 Wav2Vec 2.0 这个结论需要修正：Pasad 等人 [[4]](#ref-4) 逐层测量了表示和输入特征的相似度、以及和音素、词的互信息，发现它的表示变化像一个**自编码器**（见[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)）：

- 越往中间，表示越偏离输入、越“上下文化”；音素信息在 Base 模型的第 6–7 层附近最强；
- 再往后的层又回到接近输入的表示（因为预训练目标是在被遮盖的位置从干扰项里挑出正确的量化目标，所以最后几层要“还原”局部信息）；最后两层的行为还有些特殊。

对数字人来说，这个结论有两个直接后果。第一，**不要只取最后一层**：最后一层并不是最适合口型的层，而且在没有遮盖的输入上表现异常。第二，**浅层和中间层各有价值**：浅层保留音量、节奏、谱包络这类声学细节，对应嘴张多大、说话快慢、情绪强弱；中间层的音素信息对应嘴型是圆唇还是展唇、开口大小。最稳妥的做法是对各层做可学习的加权求和（SUPERB [[13]](#ref-13) 评测冻结语音模型时就这样用）：

<span id="eq-6"></span>

$$
a_t=\sum_{l=0}^{L}\lambda_l\,h_t^{(l)},\qquad \lambda=\mathrm{softmax}(\gamma),\ \gamma\in\mathbb{R}^{L+1}.
\tag{6}
$$

Wan-S2V [[7]](#ref-7) 的描述是：这样“把浅层的节奏、情绪线索和深层的词汇内容特征结合起来”，对唱歌或带情绪的语音同步更好；它的代码里，输入的音频张量形状就是 `[B, num_wav2vec_layer, C_a, T_a]`，也就是**把所有层都留着，由网络里的权重去混合**。另一种写法是把若干层直接拼接（通道维变大，由后面的线性层去学）。两者的差别是：加权求和的参数少、通道数不变；拼接保留每层的独立信息，但投影层更大。

> **提示**：“浅层偏声学、深层偏语义”只是一个粗略的说法，不同模型的分工不同。在自己的数据上，最可靠的办法是看学出来的 $$\lambda$$ 分布，或者做一个“只取某一层”的小消融，而不是凭直觉选层。

### 4.3 三个编码器怎么选

| | Wav2Vec 2.0 | HuBERT | Whisper 编码器 |
|---|---|---|---|
| 预训练 | 自监督，对比学习 + 量化目标 | 自监督，预测聚类得到的离散单元 | 68 万小时弱监督（语音识别、翻译） |
| 输出率 | 50 Hz | 50 Hz | 50 Hz（固定 30 s 输入） |
| 单语 / 多语 | 有英语、中文（`chinese-wav2vec2-base`）、多语（XLSR）等版本 | 以英语为主 | 多语种 |
| 流式友好度 | 差：全局注意力，Base 版还用 group norm 和整段输入归一化 | 差：同上 | 更差：30 s 固定窗口 |
| 特点 | 声学细节多，社区里数字人项目用得最多 | 音素信息强 | 对噪声和口音更鲁棒，语义强，但对精细的声学节奏不一定更好（推断） |

选型没有标准答案。对口型来说最重要的两点是：**训练和推理用同一个编码器（含同样的预处理）**，以及**语种要匹配**（第 10 节）。

### 4.4 流式使用：滑动窗口的边界效应与延迟

离线时整段音频一次送进编码器，每个特征都有完整的左右上下文。流式时只能把最近的 $$W$$ 秒送进去、每次取新增的那一小段特征，这会带来三个问题。

1. **右边界缺上下文。** 窗口最右边的特征看不到未来，它们和“整段处理”得到的特征不同；越靠近右边界差得越多。这是一个“越新的特征越不可靠”的区域，要么多等一会儿（把它变成窗口内部），要么让视频模型适应“不稳定的尾部特征”。
2. **归一化依赖窗口。** Wav2Vec 2.0 Base 一类的模型要求先对波形做零均值、单位方差的归一化，且卷积第一层用 group norm，统计量取决于送进去的这段音频。窗口一滑，同一时刻的特征会略有不同。
3. **计算量。** 每次重算整个窗口，开销和 $$W$$ 成正比；窗口太小则上下文不够。

所以“流式 Wav2Vec”实际上是“窗口长度 $$W$$、步长 $$H$$、右边界丢弃的特征数 $$R$$”三个量的折中，延迟下限是 $$H$$ 加上等待右边界稳定的时间 $$R/f_a$$。AvatarForcing [[8]](#ref-8) 用流式 Wav2Vec 编码，再配合它的局部未来窗口，把需要的未来音频定为 12 帧（0.48 s）；这个未来窗口主要是为视频去噪窗口服务的，论文没有单独分析编码器的右边界效应，本文的三点是从模型结构做的推断。

## 5. 离散语音 VQ token 路线

### 5.1 Mimi：把波形压成 12.5 Hz 的多码本 token

Mimi [[5]](#ref-5) 是 Kyutai 为 Moshi 设计的流式神经编解码器：

- 输入 24 kHz 波形，编码器是**全因果**的卷积网络（步长 $$4\cdot5\cdot6\cdot8\cdot2=1920$$），输出 **12.5 Hz**（每帧 80 ms）、512 维的连续 latent；
- 再用 **RVQ（残差向量量化，Residual Vector Quantization）** 离散成 $$Q=8$$ 个码本，每个 2048 项，约 1.1 kbps：第 1 级码本量化原始连续向量，第 2 级码本量化第 1 级的量化残差，依次逐级逼近（是 [VAE 篇第 7 节](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent) VQ-VAE 的多级扩展）；
- 它是**分裂的（split）RVQ**：第 1 个码本是**语义码本**，训练时用余弦损失把它蒸馏成非因果的 WavLM-Large 特征（16 kHz 下 50 Hz 的特征先池化到 12.5 Hz）；后面 7 个码本是**声学码本**，负责把波形还原得更好。

解码时把各码本的嵌入求和还原连续表示：

<span id="eq-7"></span>

$$
\hat z_t=\sum_{q=1}^{Q}E_q\big[c^{(q)}_t\big],\qquad E_q\in\mathbb{R}^{2048\times512},\quad \hat z\in\mathbb{R}^{B\times T_m\times512}.
\tag{7}
$$

给视频模型用时，同样可以对这 8 个码本做嵌入求和，得到每个 80 ms 一个 512 维向量，再接小网络做对齐。

### 5.2 content 与 delivery：两类码本各管什么

Muse 博客说语音 token 同时携带“说什么”和“怎么说” [[16]](#ref-16)（见 [Muse 篇第 4.3 节](/deep-learning/muse-realtime-avatar/#43-语音条件分支)，Muse 的具体 tokenizer 没有公开，以下按 Mimi 的结构来推断）：

- **语义码本 ≈ content**：被蒸馏成 WavLM 的特征，和音素、词的内容强相关，所以决定**嘴型**（开合、圆展、闭唇）。
- **声学码本 ≈ delivery + 音色**：负责还原波形细节，里面有能量、音高变化、语速、情绪、气声，也含说话人的音色。前者决定**表情强度、头部动作、语气**；后者对视频来说是**干扰信息**，因为它让条件里混进了“这是谁的声音”。

AURA [[6]](#ref-6) 的选择很有意思：它**只保留 Mimi 的第一个（语义）层**，并且用的是离散化之前的**连续 512 维 latent**，经交叉注意力注入。也就是说它主动放弃了声学码本，换来对说话人音色不敏感，代价是语气和情绪这类信息只能靠语义层里残留的部分（论文没有对此做消融，这里不下结论）。如果要做“个人数字人”，这是个值得对比的选择：保留声学码本可能让表情更有“语气”，但可能引入对音色的依赖。

### 5.3 为什么能省掉音频编码器、并且“近乎免费”地 look-ahead

分两件事：

**省编码器。** 路线 A 的链路是“语音模型生成波形 → 解码 → 再喂给 Wav2Vec 编码 → 视频模型”。路线 B 里，如果语音模型本身就输出 Mimi 一类的 token（Moshi 就是这样），那么 token 一产出就可以同时送去（a）解码成波形播放，（b）送给视频模型，不再需要“解码波形再编码”这一圈 [[16]](#ref-16)。Kyutai 的 Unmute 管线里，语音模型就建立在 Mimi 之上，AURA 的条件和它的声音表示是同一种 [[6]](#ref-6)。

**look-ahead 近乎免费。** 麦克风的音频只能“实时到达”，想看未来 160 ms 就得等 160 ms。但如果声音是**自己的语音模型生成的**，且生成速度快于播放速度，那么生成第 $$n$$ 块视频时，后面几百毫秒的 token 往往已经产出了。设语音模型每 1 秒墙钟时间产出 $$\rho>1$$ 秒的语音，那么回复开始后经过 $$\Delta t$$ 秒，已产出的 token 比播放进度多 $$(\rho-1)\Delta t$$ 秒；需要 $$f/f_a$$ 秒的 look-ahead，只要 $$\Delta t\ge \dfrac{f/f_a}{\rho-1}$$ 就已经具备，所以**只有每次回复的第一块需要等一下**（这是一个简化的估算模型，没有计入网络抖动和用户打断）。第 8.4 节会把这一点和麦克风驱动放在一起比较。需要注意的是，这个“免费”要求语音模型确实跑在播放前面；如果用户随时可以打断，提前生成的 token 就要作废并重新开始。

### 5.4 两条路线的对比

| 维度 | 连续编码器（Wav2Vec2 / Whisper / HuBERT） | 离散 token（Mimi / RVQ） |
|---|---|---|
| 输入来源 | 任意波形（真人录音、TTS、变声都行） | 需要同一个 tokenizer；真人录音要先过一遍 Mimi |
| 帧率 | 50 Hz（Whisper 也是 50 Hz） | 12.5 Hz（可上采样；某些设计用 25 Hz） |
| 信息 | 声学 + 音素 + 一部分语义，多层分工 | 语义码本（content）+ 声学码本（delivery、音色） |
| 流式 | 双向 Transformer，需要窗口和 look-ahead | 编码器全因果，天然适合流式 |
| 与生成系统的关系 | 独立模块，多一次编码 | 可直接复用语音模型的 token，同步免费 |
| 耦合 | 与视频模型解耦，换 TTS 不用重训 | 与 tokenizer 耦合，换语音模型要重训条件分支（推断） |
| 代表 | Wan-S2V、SoulX-FlashTalk、AvatarForcing | AURA；Muse（推断为 token 路线） |

## 6. 时间轴对齐：从波形到 latent 帧

### 6.1 一道算术题

视频 latent 的时间轴最“粗”，音频最“细”，中间要逐级换算。以 25 fps、Wan 系的因果 3D VAE [[14]](#ref-14) 为例：

1. **波形 → 50 Hz 特征**：每 320 个采样点一个特征，第 $$i$$ 个特征覆盖第 $$20i$$ 到 $$20i+25$$ ms 的音频（感受野 400 点，所以向后多看 5 ms；这 5 ms 对口型可以忽略）。
2. **50 Hz 特征 → 25 fps 视频帧**：$$f_a/f_v=2$$，所以视频帧 $$k$$ 对应特征 $$2k,\ 2k+1$$。比值是整数，不需要插值。
3. **视频帧 → latent 帧**：因果 3D VAE 在时间上压缩 4 倍，但**第 0 帧单独成一个 latent 帧**，之后每 4 帧一个。$$T=1+4n$$ 帧得到 $$n+1$$ 个 latent 帧。latent 帧 $$j\ge1$$ 对应视频帧 $$4j-3,\dots,4j$$，即 8 个 50 Hz 特征：$$8j-6,\dots,8j+1$$；latent 帧 0 只对应视频帧 0，特征 $$0,1$$。
4. **Mimi token**：12.5 Hz，每个 token 80 ms，恰好是 2 个视频帧、4 个 50 Hz 特征；每个 latent 帧（160 ms）对应 2 个 token。

<figure class="alf">
<svg viewBox="0 0 1040 340" role="img" aria-label="时间轴对齐阶梯">
<text class="lbl" x="8" y="72">50 Hz 特征</text>
<text class="lbl" x="8" y="142">25 fps 帧</text>
<text class="lbl" x="8" y="212">6.25 Hz latent</text>
<text class="lbl" x="8" y="282">12.5 Hz Mimi</text>
<rect class="blue" x="111.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="127.0" y="71" text-anchor="middle">0</text>
<rect class="blue" x="145.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="161.0" y="71" text-anchor="middle">1</text>
<rect class="blue" x="179.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="195.0" y="71" text-anchor="middle">2</text>
<rect class="blue" x="213.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="229.0" y="71" text-anchor="middle">3</text>
<rect class="blue" x="247.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="263.0" y="71" text-anchor="middle">4</text>
<rect class="blue" x="281.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="297.0" y="71" text-anchor="middle">5</text>
<rect class="blue" x="315.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="331.0" y="71" text-anchor="middle">6</text>
<rect class="blue" x="349.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="365.0" y="71" text-anchor="middle">7</text>
<rect class="blue" x="383.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="399.0" y="71" text-anchor="middle">8</text>
<rect class="blue" x="417.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="433.0" y="71" text-anchor="middle">9</text>
<rect class="blue" x="451.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="467.0" y="71" text-anchor="middle">10</text>
<rect class="blue" x="485.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="501.0" y="71" text-anchor="middle">11</text>
<rect class="blue" x="519.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="535.0" y="71" text-anchor="middle">12</text>
<rect class="blue" x="553.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="569.0" y="71" text-anchor="middle">13</text>
<rect class="blue" x="587.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="603.0" y="71" text-anchor="middle">14</text>
<rect class="blue" x="621.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="637.0" y="71" text-anchor="middle">15</text>
<rect class="blue" x="655.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="671.0" y="71" text-anchor="middle">16</text>
<rect class="blue" x="689.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="705.0" y="71" text-anchor="middle">17</text>
<rect class="blue" x="723.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="739.0" y="71" text-anchor="middle">18</text>
<rect class="blue" x="757.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="773.0" y="71" text-anchor="middle">19</text>
<rect class="blue" x="791.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="807.0" y="71" text-anchor="middle">20</text>
<rect class="blue" x="825.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="841.0" y="71" text-anchor="middle">21</text>
<rect class="blue" x="859.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="875.0" y="71" text-anchor="middle">22</text>
<rect class="blue" x="893.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="909.0" y="71" text-anchor="middle">23</text>
<rect class="blue" x="927.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="943.0" y="71" text-anchor="middle">24</text>
<rect class="blue" x="961.0" y="50" width="32.0" height="34" rx="3"/><text class="xs" x="977.0" y="71" text-anchor="middle">25</text>
<rect class="green" x="111.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="144.0" y="141" text-anchor="middle">f0</text>
<rect class="green" x="179.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="212.0" y="141" text-anchor="middle">f1</text>
<rect class="green" x="247.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="280.0" y="141" text-anchor="middle">f2</text>
<rect class="green" x="315.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="348.0" y="141" text-anchor="middle">f3</text>
<rect class="green" x="383.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="416.0" y="141" text-anchor="middle">f4</text>
<rect class="green" x="451.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="484.0" y="141" text-anchor="middle">f5</text>
<rect class="green" x="519.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="552.0" y="141" text-anchor="middle">f6</text>
<rect class="green" x="587.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="620.0" y="141" text-anchor="middle">f7</text>
<rect class="green" x="655.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="688.0" y="141" text-anchor="middle">f8</text>
<rect class="green" x="723.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="756.0" y="141" text-anchor="middle">f9</text>
<rect class="green" x="791.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="824.0" y="141" text-anchor="middle">f10</text>
<rect class="green" x="859.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="892.0" y="141" text-anchor="middle">f11</text>
<rect class="green" x="927.0" y="120" width="66.0" height="34" rx="3"/><text class="xs" x="960.0" y="141" text-anchor="middle">f12</text>
<rect class="warm" x="111.0" y="190" width="66.0" height="34" rx="3"/><text class="xs" x="144.0" y="211" text-anchor="middle">z0</text>
<rect class="warm" x="179.0" y="190" width="270.0" height="34" rx="3"/><text class="xs" x="314.0" y="211" text-anchor="middle">z1</text>
<rect class="warm" x="451.0" y="190" width="270.0" height="34" rx="3"/><text class="xs" x="586.0" y="211" text-anchor="middle">z2</text>
<rect class="warm" x="723.0" y="190" width="270.0" height="34" rx="3"/><text class="xs" x="858.0" y="211" text-anchor="middle">z3</text>
<rect class="violet" x="111.0" y="260" width="134.0" height="34" rx="3"/><text class="xs" x="178.0" y="281" text-anchor="middle">m0</text>
<rect class="violet" x="247.0" y="260" width="134.0" height="34" rx="3"/><text class="xs" x="314.0" y="281" text-anchor="middle">m1</text>
<rect class="violet" x="383.0" y="260" width="134.0" height="34" rx="3"/><text class="xs" x="450.0" y="281" text-anchor="middle">m2</text>
<rect class="violet" x="519.0" y="260" width="134.0" height="34" rx="3"/><text class="xs" x="586.0" y="281" text-anchor="middle">m3</text>
<rect class="violet" x="655.0" y="260" width="134.0" height="34" rx="3"/><text class="xs" x="722.0" y="281" text-anchor="middle">m4</text>
<rect class="violet" x="791.0" y="260" width="134.0" height="34" rx="3"/><text class="xs" x="858.0" y="281" text-anchor="middle">m5</text>
<path d="M178.0 228 V240 H450.0 V228" fill="none" stroke="#b5651d" stroke-width="1.4"/>
<text class="xs" x="314.0" y="254" text-anchor="middle">z1 ← f1–f4 ← 特征 2–9（160 ms）</text>
<path d="M110.0 228 V240 H178.0 V228" fill="none" stroke="#b5651d" stroke-width="1.4"/>
<line x1="110.0" y1="306" x2="110.0" y2="312" stroke="#667085"/><text class="xs" x="110.0" y="326" text-anchor="middle">0 ms</text>
<line x1="382.0" y1="306" x2="382.0" y2="312" stroke="#667085"/><text class="xs" x="382.0" y="326" text-anchor="middle">160 ms</text>
<line x1="654.0" y1="306" x2="654.0" y2="312" stroke="#667085"/><text class="xs" x="654.0" y="326" text-anchor="middle">320 ms</text>
<line x1="926.0" y1="306" x2="926.0" y2="312" stroke="#667085"/><text class="xs" x="926.0" y="326" text-anchor="middle">480 ms</text>
<line x1="110.0" y1="306" x2="994.0" y2="306" stroke="#667085"/>
</svg>
<figcaption><b>图 3　时间轴对齐阶梯（25 fps，前 520 ms）。</b> 最上面是 50 Hz 特征（每格 20 ms）；往下是 25 fps 视频帧；再往下是因果 3D VAE 的 latent 帧：z0 只含第 0 帧（40 ms），之后每个 latent 帧含 4 个视频帧（160 ms）；最下面是 12.5 Hz 的 Mimi token（80 ms）。橙色括号：z1 对应的音频是特征 2–9。</figcaption>
</figure>

### 6.2 张量形状一览

下表以“一个 8 帧块”（320 ms，和 Muse 的块大小一致，见 [Muse 篇第 4.2 节](/deep-learning/muse-realtime-avatar/#42-tokenizerpatchify-与参考-token)）为例，稳态下（不含第 0 帧特殊情况）。

| 阶段 | 率 | 每秒 | 一个 8 帧块（320 ms） | 说明 |
|---|---|---|---|---|
| 波形 | 16 kHz | `(16000,)` | `(5120,)` | Wav2Vec 另加 400 点感受野 |
| Wav2Vec2 特征 | 50 Hz | `(50, 768)` | `(16, 768)` | 第 $$i$$ 个覆盖 $$[20i,20i+20)$$ ms |
| Mimi token | 12.5 Hz | `(12.5, 8)` | `(4, 8)` | 8 个码本；嵌入求和后 `(4, 512)` |
| 视频帧 | 25 fps | `(25, 3, H, W)` | `(8, 3, H, W)` | |
| VAE latent | 6.25 Hz | `(6.25, 16, h, w)` | `(2, 16, h, w)` | $$h=H/8,\ w=W/8$$，因果；首块多一个单帧 latent |
| 每 latent 帧的音频 | | | Wav2Vec：`(2, 8, 768)`；Mimi：`(2, 2, 512)` | 先分到各 latent 帧，再压成每帧 $$t$$ 个音频 token |

关键的一步是最后一行：**不能把每个 latent 帧的音频压成一个向量**。一个 latent 帧包含 4 帧运动（160 ms），帧内嘴型的先后（比如先闭后开）需要从那 8 个 50 Hz 特征里分辨出来。Wan-S2V [[7]](#ref-7) 用几层因果 1D 卷积把音频特征压成“每个 latent 帧 $$t$$ 个音频 token”（它的开源实现里 `num_audio_token=4`），保留的就是帧内的时间细节。因果卷积也保证了第 $$j$$ 个 latent 帧的音频 token 不依赖更晚的音频。

> **易错点**
>
> 1. **首个 latent 帧只有 40 ms。** 因果 VAE 的第 0 个 latent 单独对应第 0 帧。如果把音频也按“每 latent 帧 160 ms”等分，会整体错位。
> 2. **按“覆盖的帧”切，不要按 $$j\times160$$ ms 取点。** z1 覆盖 40–200 ms（中心在 120 ms），既不从 $$1\times160=160$$ ms 开始，也不以它为中心；因果卷积的时间核还会让它依赖更早的帧。
> 3. **帧率不是 25 时比值不整。** Wan 2.1 的原生帧率是 16 fps（AURA 1.3B 用的就是 16 Hz，每个 latent 帧 250 ms，一个 4 帧 latent 的块是 1 s [[6]](#ref-6)），此时 $$50/16=3.125$$，每帧对应 3.125 个特征，需要沿时间插值或重采样；用 25 fps 的训练数据会省去这个问题。

### 6.3 手算一遍

取 25 fps、$$T=49$$ 帧（$$n=12$$）、2 秒音频。波形 $$N=32000$$ 个采样点：

- 特征数 $$T_a=\lfloor(32000-400)/320\rfloor+1=99$$（不是 100）；视频 49 帧需要 98 个特征，所以够用，只是最后 1 个多出来。
- latent 帧数 $$n+1=13$$；latent 12 对应视频帧 $$45,\dots,48$$，特征 $$90,\dots,97$$，时间段 $$1800$$–$$1960$$ ms；latent 1 对应视频帧 1–4、特征 2–9、时间段 40–200 ms；latent 0 对应视频帧 0、特征 0–1、0–40 ms。
- Mimi：2 秒得到 25 个 token；一个 latent 帧对应 2 个。

这些数字和 `code/avatar/audio_alignment_sim.py` 里 `index_check()` 用 `assert` 检查并打印的结果一致（第 8.3 节）。

## 7. 注入 DiT：三种写法与多条件 CFG

### 7.1 带时间掩码的交叉注意力

最常见的写法是在 DiT block 里加一个音频交叉注意力：视频 token 作 query，音频 token 作 key / value（交叉注意力的基本形式见 [LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）。SoulX-FlashTalk [[9]](#ref-9)、AURA [[6]](#ref-6) 都这样做；Wan-S2V [[7]](#ref-7) 的音频块是“每个 latent 帧只和属于它的那几个音频 token 做注意力”，而不是对所有视频 token 和音频 token 做完整的 3D 注意力，以节省计算并且天然同步。

如果不加限制，第 $$j$$ 个 latent 帧的 query 可以关注整段音频里的任意 token，结果往往是**串帧**：同一个元音在片段里出现了很多次，query 只看“长得像”，就可能把别处的音频信息拉过来，导致嘴型在错误的时刻张开。加一个时间掩码，把允许关注的音频限制在 latent 帧 $$j$$ 附近的窗口里：

<span id="eq-8"></span>

$$
\alpha_{i,n}=\mathrm{softmax}_n\!\Big(\tfrac{q_i^\top k_n}{\sqrt d}+M_{j(i),n}\Big),\qquad
M_{j,n}=\begin{cases}0,& n\in[\,s_j-p,\ e_j+f\,]\\ -\infty,&\text{否则}\end{cases}
\tag{8}
$$

窗口外加上 $$-\infty$$ 后，经 $$\operatorname{softmax}$$ 里的指数映射 $$\exp(-\infty)=0$$，对应音频 token 的注意力权重严格归零，不会分走窗口内的概率质量。其中 $$j(i)$$ 是 token $$i$$ 所属的 latent 帧，$$[s_j,e_j]$$ 是第 $$j$$ 个 latent 帧对应的音频 token 下标范围（第 6 节），$$p,f$$ 是向过去 / 未来多看多少个。$$p=f=0$$ 就是 Wan-S2V 那种“只看自己那一段”；$$f>0$$ 就是把 look-ahead 做进了注意力窗口，这也是 [Muse 篇第 4.3 节](/deep-learning/muse-realtime-avatar/#43-语音条件分支)说“交叉注意力对 look-ahead 更灵活”的含义。掩码还有一个好处：计算量从 $$O(f\cdot hw\cdot T_a)$$ 降到 $$O(f\cdot hw\cdot(s+p+f))$$，不随音频长度增长。

### 7.2 adaLN 调制

另一种写法是把音频变成**每帧一个向量**，通过 MLP 得到 $$(\gamma,\beta,g)$$，像 DiT 注入扩散时间那样调制归一化层（见 [DiT 篇第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）：

<span id="eq-9"></span>

$$
\mathrm{LN}(x)\ \to\ (1+\gamma_j)\odot\mathrm{LN}(x)+\beta_j,\qquad (\gamma_j,\beta_j,g_j)=\mathrm{MLP}(a_j)
\tag{9}
$$

同一帧内 $$h\cdot w$$ 个 token 共用这组参数。它便宜，参数量小，天然“每帧只拿自己那段音频”，但**没有空间选择性**：嘴部区域和背景拿到的是同一个调制，要靠后面层自己学“只有嘴周围才响应”。适合表达整体的“说话强度、语气”，对精细口型不如交叉注意力。

### 7.3 帧级相加或拼接

第三种最简单：把音频向量投影到模型维度，**按帧相加**到该帧的 patch token 上（AvatarForcing [[8]](#ref-8) 就是这样：音频嵌入投影后广播到整个空间网格，加到 patch token 上，在选定的层里做，不增加任何 attention 层）；或者拼接成额外的 token / 通道，让自注意力去处理。相加不增加序列长度，但同样没有空间选择性；拼接让序列变长，注意力更贵，但信息保留更完整。

<figure class="alf">
<svg viewBox="0 0 1040 320" role="img" aria-label="音频注入的三种写法">
<text class="lbl" x="170" y="24" text-anchor="middle">① 交叉注意力 + 时间掩码</text>
<rect x="60" y="50" width="21" height="21" fill="#2f5d8a"/>
<rect x="82" y="50" width="21" height="21" fill="#2f5d8a"/>
<rect x="104" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="126" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="148" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="170" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="192" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="214" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="236" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="258" y="50" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="72" width="21" height="21" fill="#2f5d8a"/>
<rect x="82" y="72" width="21" height="21" fill="#2f5d8a"/>
<rect x="104" y="72" width="21" height="21" fill="#2f5d8a"/>
<rect x="126" y="72" width="21" height="21" fill="#eef0f2"/>
<rect x="148" y="72" width="21" height="21" fill="#eef0f2"/>
<rect x="170" y="72" width="21" height="21" fill="#eef0f2"/>
<rect x="192" y="72" width="21" height="21" fill="#eef0f2"/>
<rect x="214" y="72" width="21" height="21" fill="#eef0f2"/>
<rect x="236" y="72" width="21" height="21" fill="#eef0f2"/>
<rect x="258" y="72" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="94" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="94" width="21" height="21" fill="#2f5d8a"/>
<rect x="104" y="94" width="21" height="21" fill="#2f5d8a"/>
<rect x="126" y="94" width="21" height="21" fill="#2f5d8a"/>
<rect x="148" y="94" width="21" height="21" fill="#eef0f2"/>
<rect x="170" y="94" width="21" height="21" fill="#eef0f2"/>
<rect x="192" y="94" width="21" height="21" fill="#eef0f2"/>
<rect x="214" y="94" width="21" height="21" fill="#eef0f2"/>
<rect x="236" y="94" width="21" height="21" fill="#eef0f2"/>
<rect x="258" y="94" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="116" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="116" width="21" height="21" fill="#eef0f2"/>
<rect x="104" y="116" width="21" height="21" fill="#2f5d8a"/>
<rect x="126" y="116" width="21" height="21" fill="#2f5d8a"/>
<rect x="148" y="116" width="21" height="21" fill="#2f5d8a"/>
<rect x="170" y="116" width="21" height="21" fill="#eef0f2"/>
<rect x="192" y="116" width="21" height="21" fill="#eef0f2"/>
<rect x="214" y="116" width="21" height="21" fill="#eef0f2"/>
<rect x="236" y="116" width="21" height="21" fill="#eef0f2"/>
<rect x="258" y="116" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="138" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="138" width="21" height="21" fill="#eef0f2"/>
<rect x="104" y="138" width="21" height="21" fill="#eef0f2"/>
<rect x="126" y="138" width="21" height="21" fill="#2f5d8a"/>
<rect x="148" y="138" width="21" height="21" fill="#2f5d8a"/>
<rect x="170" y="138" width="21" height="21" fill="#2f5d8a"/>
<rect x="192" y="138" width="21" height="21" fill="#eef0f2"/>
<rect x="214" y="138" width="21" height="21" fill="#eef0f2"/>
<rect x="236" y="138" width="21" height="21" fill="#eef0f2"/>
<rect x="258" y="138" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="160" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="160" width="21" height="21" fill="#eef0f2"/>
<rect x="104" y="160" width="21" height="21" fill="#eef0f2"/>
<rect x="126" y="160" width="21" height="21" fill="#eef0f2"/>
<rect x="148" y="160" width="21" height="21" fill="#2f5d8a"/>
<rect x="170" y="160" width="21" height="21" fill="#2f5d8a"/>
<rect x="192" y="160" width="21" height="21" fill="#2f5d8a"/>
<rect x="214" y="160" width="21" height="21" fill="#eef0f2"/>
<rect x="236" y="160" width="21" height="21" fill="#eef0f2"/>
<rect x="258" y="160" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="182" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="182" width="21" height="21" fill="#eef0f2"/>
<rect x="104" y="182" width="21" height="21" fill="#eef0f2"/>
<rect x="126" y="182" width="21" height="21" fill="#eef0f2"/>
<rect x="148" y="182" width="21" height="21" fill="#eef0f2"/>
<rect x="170" y="182" width="21" height="21" fill="#2f5d8a"/>
<rect x="192" y="182" width="21" height="21" fill="#2f5d8a"/>
<rect x="214" y="182" width="21" height="21" fill="#2f5d8a"/>
<rect x="236" y="182" width="21" height="21" fill="#eef0f2"/>
<rect x="258" y="182" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="204" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="204" width="21" height="21" fill="#eef0f2"/>
<rect x="104" y="204" width="21" height="21" fill="#eef0f2"/>
<rect x="126" y="204" width="21" height="21" fill="#eef0f2"/>
<rect x="148" y="204" width="21" height="21" fill="#eef0f2"/>
<rect x="170" y="204" width="21" height="21" fill="#eef0f2"/>
<rect x="192" y="204" width="21" height="21" fill="#2f5d8a"/>
<rect x="214" y="204" width="21" height="21" fill="#2f5d8a"/>
<rect x="236" y="204" width="21" height="21" fill="#2f5d8a"/>
<rect x="258" y="204" width="21" height="21" fill="#eef0f2"/>
<rect x="60" y="226" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="226" width="21" height="21" fill="#eef0f2"/>
<rect x="104" y="226" width="21" height="21" fill="#eef0f2"/>
<rect x="126" y="226" width="21" height="21" fill="#eef0f2"/>
<rect x="148" y="226" width="21" height="21" fill="#eef0f2"/>
<rect x="170" y="226" width="21" height="21" fill="#eef0f2"/>
<rect x="192" y="226" width="21" height="21" fill="#eef0f2"/>
<rect x="214" y="226" width="21" height="21" fill="#2f5d8a"/>
<rect x="236" y="226" width="21" height="21" fill="#2f5d8a"/>
<rect x="258" y="226" width="21" height="21" fill="#2f5d8a"/>
<rect x="60" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="82" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="104" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="126" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="148" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="170" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="192" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="214" y="248" width="21" height="21" fill="#eef0f2"/>
<rect x="236" y="248" width="21" height="21" fill="#2f5d8a"/>
<rect x="258" y="248" width="21" height="21" fill="#2f5d8a"/>
<text class="xs" x="170.0" y="288" text-anchor="middle">音频 token 时间 →</text>
<text class="xs" transform="translate(42 160.0) rotate(-90)" text-anchor="middle">latent 帧 →</text>
<text class="xs" x="170.0" y="306" text-anchor="middle">蓝：允许；灰：加 −∞</text>
<text class="lbl" x="520" y="24" text-anchor="middle">② adaLN 调制</text>
<rect class="violet" x="400" y="60" width="110" height="44" rx="8"/><text class="lbl" x="455.0" y="79.0" text-anchor="middle">音频 a_j</text><text class="xs" x="455.0" y="95.0" text-anchor="middle">第 j 帧</text>
<rect class="box" x="400" y="130" width="110" height="44" rx="8"/><text class="lbl" x="455.0" y="149.0" text-anchor="middle">MLP</text><text class="xs" x="455.0" y="165.0" text-anchor="middle">→ γ, β, g</text>
<path class="arr v" d="M455 104 V128" marker-end="url(#ah-v)"/>
<rect class="green" x="570" y="60" width="130" height="114" rx="8"/><text class="lbl" x="635.0" y="114.0" text-anchor="middle">DiT block</text><text class="xs" x="635.0" y="130.0" text-anchor="middle">第 j 帧所有 token</text>
<path class="arr v" d="M510 152 H568" marker-end="url(#ah-v)"/>
<text class="xs" x="540" y="205" text-anchor="middle">每帧一个向量，广播到 h·w 个 token</text>
<text class="xs" x="540" y="221" text-anchor="middle">便宜，但不区分空间位置</text>
<text class="lbl" x="885" y="24" text-anchor="middle">③ 帧级相加 / 拼接</text>
<rect class="green" x="815" y="70" width="30" height="30" rx="3"/>
<rect class="violet" x="815" y="130" width="30" height="30" rx="3"/>
<path class="arr v" d="M830 128 V104" marker-end="url(#ah-v)"/>
<rect class="green" x="849" y="70" width="30" height="30" rx="3"/>
<rect class="violet" x="849" y="130" width="30" height="30" rx="3"/>
<path class="arr v" d="M864 128 V104" marker-end="url(#ah-v)"/>
<rect class="green" x="883" y="70" width="30" height="30" rx="3"/>
<rect class="violet" x="883" y="130" width="30" height="30" rx="3"/>
<path class="arr v" d="M898 128 V104" marker-end="url(#ah-v)"/>
<rect class="green" x="917" y="70" width="30" height="30" rx="3"/>
<rect class="violet" x="917" y="130" width="30" height="30" rx="3"/>
<path class="arr v" d="M932 128 V104" marker-end="url(#ah-v)"/>
<text class="xs" x="885" y="60" text-anchor="middle">第 j 帧的 patch token</text>
<text class="xs" x="885" y="178" text-anchor="middle">同一帧的音频向量（投影后）</text>
<text class="xs" x="885" y="205" text-anchor="middle">相加：不增加序列长度</text>
<text class="xs" x="885" y="221" text-anchor="middle">拼接：序列变长，注意力更贵</text>
<text class="sm" x="520" y="290" text-anchor="middle">共同点：第 j 个 latent 帧只拿到属于它的那段音频；区别在于是否允许看邻近窗口</text>
</svg>
<figcaption><b>图 4　音频注入的三种写法。</b> ① 交叉注意力：用时间掩码把每个 latent 帧限制在邻近的音频 token 窗口内（蓝色带）；② adaLN：每帧一个向量，通过 MLP 变成缩放、平移和门控，广播到该帧所有 token；③ 帧级相加 / 拼接：同一帧的音频向量加到 patch token 上。三者都要求“第 $$j$$ 个 latent 帧只拿到属于它的音频”。</figcaption>
</figure>

| 写法 | 空间选择性 | 看邻近音频 | 额外计算 | 代表 |
|---|---|---|---|---|
| 交叉注意力 + 时间掩码 | 有（每个 token 自己算注意力） | 窗口大小可调，易加 look-ahead | 中 | SoulX-FlashTalk、AURA、Wan-S2V（窗口为 0） |
| adaLN | 无 | 只能靠每帧向量里已含的上下文 | 低 | DiT 式条件注入（见[第 7.2 节](#72-adaln-调制)） |
| 帧级相加 | 无 | 同上 | 最低 | AvatarForcing |
| 帧级拼接 | 有（经自注意力） | 序列内可见 | 高 | 部分早期方法 |

### 7.4 多条件 CFG 里的音频强度 $$s_a$$

有参考图 $$r$$ 和音频 $$a$$ 两个条件时，常用的三路 CFG 是（推导见[快速视频扩散篇第 3.2 节](/deep-learning/fast-video-diffusion/#32-多条件-cfg)）

$$
\hat v = v(\varnothing,\varnothing)+s_r\big[v(r,\varnothing)-v(\varnothing,\varnothing)\big]+s_a\big[v(r,a)-v(r,\varnothing)\big].
$$

$$s_a$$ 乘的是**“在已有参考图的前提下，音频带来的变化”**，也就是几乎所有的嘴部和表情运动。所以：

- **$$s_a$$ 调大**：嘴型对音频的响应被放大，口型更准、同步指标更高，但嘴张得夸张，表情僵硬，严重时出现牙齿和嘴唇的伪影；
- **$$s_a$$ 调小**：音频的作用被稀释，模型更多依赖参考图的先验，嘴部动作变小，甚至像“糊”的平均嘴型（因为要在多种可能的嘴型之间取平均）。

调 $$s_a$$ 是一个“准确度 vs 自然度”的旋钮。经过 DMD 蒸馏后，CFG 已被学生吸收（学生只调用一次，见[快速视频扩散篇第 3.3 节](/deep-learning/fast-video-diffusion/#33-把-cfg-蒸馏掉)），推理时就不能再调 $$s_a$$ 了，只能在蒸馏时调整教师一侧的 $$s_a$$。这也是第 9.4 节要强调的：蒸馏时选的 $$s_a$$ 和其后的“动作变小”会叠加。

## 8. 协同发音、look-ahead 与延迟-口型权衡

### 8.1 嘴先于声音动

说话时，发音器官的动作是连续的，相邻音素的动作互相重叠，这就是**协同发音**。其中“预期型”的协同发音使得嘴唇的准备动作发生在对应声音出现之前：比如要说一个圆唇元音，嘴唇在前面的辅音期间就已经开始变圆（第 3.4 节“苏”和“斯”的例子）；爆破音（b、p）要先闭唇，声音是闭唇之后的爆发。经典的 Cohen–Massaro 主导函数模型就是用“每个音素的影响窗口会向前后延伸、互相叠加”来描述它的。

提前量的大小因人、因语速、因音素而异；常见的说法是**百毫秒量级**（大致在 100–250 ms）。本文的合成实验固定取 120 ms，这是一个**设定值，不是测量值**。重点是：**只用当前及过去的音频**去预测嘴型，必然出现“开口偏晚”；要想追上，要么看未来，要么让模型学会根据前面的音素“猜”下一个音。

### 8.2 look-ahead 的最小模型

把嘴部开合度 $$m(t)$$ 看成音频特征的**因果滤波器输出**，对第 $$k$$ 个视频帧（时刻 $$t_k=40k$$ ms）：

$$
\hat m_k=\sum_{d=-p}^{f}\theta_d\,e_{2k+d}+b,
$$

其中 $$e_i$$ 是第 $$i$$ 个 50 Hz 特征（实验里用包络）。$$p$$ 是看过去的特征数，$$f$$ 是看未来的特征数，**延迟至少为 $$f/f_a$$ 秒**（实验里记作 look-ahead 的毫秒数）。三个设定：

1. $$f=0$$：只看过去，0 ms look-ahead；
2. $$p=12,\ f=8$$：看过去 240 ms、未来 160 ms；
3. 过长平滑：对 $$\pm600$$ ms 取平均，只学一个标量权重。

实际系统里，这个“窗口”的实现是第 7.1 节的注意力掩码，或者是 AvatarForcing 那样的滑动窗口（每个块等 $$(L-1)B/25$$ 秒的未来音频，$$L=4$$、$$B=4$$ 时是 0.48 s [[8]](#ref-8)）。

### 8.3 一个可以运行的最小例子：CPU 上的协同发音权衡

脚本 `code/avatar/audio_alignment_sim.py`（numpy + matplotlib，不装任何包，约 1 秒跑完）做三件事：

1. **索引检查**：用整数算术和 `assert` 检查第 6 节的对齐（99 个特征、13 个 latent 帧、各 latent 帧对应的特征区间、Mimi 的 2 token/latent）；
2. **合成数据**：25 fps 的语音包络（元音是几十毫秒宽的峰，爆破音是约 8 ms 宽的尖峰，中间有静音段），真实嘴型是元音峰**提前 120 ms** 的更平滑曲线，爆破音处嘴唇闭合（嘴型下沉）；
3. **极简拟合**：对上面三种因果窗口用岭回归（线性 FIR 投影）拟合 6 段训练语音，在另 1 段测试语音上算 MSE 和相关系数；再扫描 look-ahead 0–400 ms，并测试把音频平移 ±20/40/80 ms 的敏感度。

<figure class="alfimg">
<img src="/deep-learning/assets/audio-driven-lipsync/coarticulation_tradeoff.png" alt="Co-articulation, look-ahead and A/V offset trade-off"/>
<figcaption><b>图 5　协同发音与延迟的权衡（CPU 合成实验）。</b> (a) 测试语音 1–4 s 的追踪：红线（只看过去）对开口时机的把握更差、噪声更大，蓝线（+160 ms）贴合得最好，绿线（±600 ms）被抹平；(b) 测试 MSE 随 look-ahead 的变化，在约 140 ms 附近出现拐点，与设定的 120 ms 提前量相符，之后几乎不再下降；(c) 把音频延迟若干毫秒后用已训练好的映射②测试，MSE 呈 V 形。</figcaption>
</figure>

<figure class="alf">
<svg viewBox="0 0 1040 340" role="img" aria-label="协同发音与 look-ahead 窗口">
<text class="lbl" x="8" y="62">声音包络</text><text class="lbl" x="8" y="140">真实嘴型</text>
<path d="M368 80 C451 80 451 30 520 30 C589 30 589 80 672 80" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.6"/>
<path d="M192 160 C296 160 296 110 382 110 C468 110 468 160 572 160" fill="#f8ece0" stroke="#b5651d" stroke-width="1.6"/>
<line x1="405" y1="12" x2="405" y2="188" stroke="#667085" stroke-dasharray="4 4"/>
<text class="xs" x="405" y="204" text-anchor="middle">当前帧时刻 t</text>
<text class="xs" x="520" y="24" text-anchor="middle">元音峰值（声音）</text>
<text class="xs" x="382" y="178" text-anchor="middle">嘴型峰值提前约 120 ms</text>
<line x1="129" y1="232" x2="405" y2="232" stroke="#c0392b" stroke-width="6" stroke-linecap="round"/><text class="lbl" x="421" y="236">① 仅看过去</text><text class="xs" x="421" y="251">0 ms look-ahead：开口时机偏晚</text>
<line x1="129" y1="272" x2="589" y2="272" stroke="#2f5d8a" stroke-width="6" stroke-linecap="round"/><text class="lbl" x="605" y="276">② 局部窗口</text><text class="xs" x="605" y="291">+160 ms look-ahead：覆盖约 120 ms 的提前量</text>
<line x1="20" y1="312" x2="770" y2="312" stroke="#3f7a4f" stroke-width="6" stroke-linecap="round"/><text class="lbl" x="786" y="316">③ 过长平滑</text><text class="xs" x="786" y="331">±600 ms：延迟高，嘴型被抹平</text>
</svg>
<figcaption><b>图 6　三种因果窗口与协同发音（示意）。</b> 嘴型峰值比声音峰值早约 120 ms。窗口①到当前帧时刻为止，看不到即将到来的元音；窗口②向未来多看 160 ms，刚好覆盖提前量；窗口③过长，延迟高，而且把快速的开合平均掉。</figcaption>
</figure>

脚本的输出（节选）：

```text
[tradeoff] test utterance, mouth openness in [0,1.2]
  mapping                    | latency ms |   MSE  | corr
  (1) past only, 0 ms        |          0 | 0.0571 | 0.673
  (2) local, +160 ms         |        160 | 0.0206 | 0.897
  (3) long smooth, +-600 ms  |        600 | 0.0630 | 0.630
  knee (within 15% of best MSE 0.0192): 140 ms look-ahead (true anticipation = 120 ms)

[A/V offset] mapping (2) trained aligned, tested with shifted audio
  shift  -40 ms: MSE 0.0238  corr 0.880
  shift   +0 ms: MSE 0.0206  corr 0.897
  shift  +40 ms: MSE 0.0314  corr 0.837
```

从中可以读出：

- **look-ahead 把 MSE 降到约三分之一**：160 ms 的窗口 MSE 0.0206，比 0 ms 的 0.0571 低 64%，相关系数从 0.67 升到 0.90。
- **收益在“覆盖提前量”之后迅速饱和**：扫描中 MSE 从 0 ms 的 0.0571 降到 120 ms 的 0.0259、160 ms 的 0.0206，再往后到 400 ms 只降到 0.0192。拐点在 140 ms 附近，约等于设定的 120 ms 提前量。**多等 160 ms 买到大部分好处，再多等是纯延迟。**
- **过长平滑是反例**：延迟 600 ms，MSE 0.0630，比不看未来还差，因为单个标量权重只能输出平均包络，做不出快速的开合。窗口的“长”不等于“好”，延迟和精度都输了，处于帕累托前沿之外。
- **音画偏移很敏感**：把音频延迟 40 ms，MSE 从 0.0206 升到 0.0314（+52%）；提前 40 ms 是 0.0238（+16%）。不对称是因为训练时窗口里有一段未来，输入提前一些还能被部分吸收；输入变晚则不行。这也是第 10 节要把“±40 ms”当作硬指标的依据。

> **说明**：这是一个合成的线性玩具模型，数字只用来说明趋势，不能当作真实系统的结论。真实数据里没有“干净的包络”，提前量因人而异，DiT 也不是线性 FIR；但“看过去 → 看一点未来 → 再多看就饱和，过度平滑反而更差”的形状，与 AvatarForcing 选择窗口长度 $$L$$ 时的“稳定性–延迟”折中是同一类问题。

#### 代码检查

脚本里用 `assert` 检查了这几件事，任何一条不满足脚本就会报错：

- Wav2Vec2 卷积栈的步长乘积是 320、感受野是 400；
- 2 秒音频得到 99 个特征；49 帧得到 13 个 latent 帧；除 latent 0 外每个 latent 帧恰好对应 8 个 50 Hz 特征；
- Mimi 的 $$24000/1920=12.5$$ Hz，每个 latent 帧对应 2 个 token，Muse 的 8 帧块是 2 个 latent 帧 / 320 ms；
- 局部窗口 +160 ms 的 MSE 小于只看过去的一半，也小于过长平滑；
- 曲线拐点落在 100–240 ms；
- 平移 ±40 ms 后 MSE 都比对齐时高；
- 反向 KL 的玩具拟合（第 9.4 节）落在小动作模式上，正向 KL 落在均值附近。

### 8.4 麦克风驱动 vs 自家语音流驱动

把延迟拆开写：

$$
L_{\text{e2e}}=\underbrace{L_{\text{look}}}_{\text{等未来音频}}+\underbrace{L_{\text{chunk}}}_{\text{凑齐一块}}+L_{\text{enc}}+L_{\text{dit}}+L_{\text{vae}}+L_{\text{net}}.
$$

| | 麦克风 / 外部音频（AvatarForcing 类） | 自家语音流（Muse、AURA 在 Unmute 里的用法、LiveTalk 类） |
|---|---|---|
| 音频到达 | 实时到达，不会比播放更早 | 语音模型生成，通常快于播放 |
| 看未来 | 必须真等：$$L_{\text{look}}=f/f_a$$ | 大部分时候已经有了（第 5.3 节） |
| 代表数字 | AvatarForcing：look-ahead 0.48 s，端到端 0.51 s，34 ms/帧 [[8]](#ref-8) | Muse：一块 8 帧，算 20 ms，总延迟 870 ms 中视频只占很小一部分（见 [Muse 篇第 9.4 节](/deep-learning/muse-realtime-avatar/#94-look-ahead-几乎是免费的)） |
| 代价 | 延迟下限被 look-ahead 绑死 | 打断时要丢弃已生成的 token；视频模型要和语音模型耦合 |

AURA 走的是第三条路 [[6]](#ref-6)：**不用 look-ahead**，每个块只用当前块自己的音频。它的代价是“块等待”：一个块必须等它的音频说完才能开始生成，所以数字人比声音至少落后一个块再加生成时间；论文里 4 个 latent 帧（1 s 视频）一块，实际延迟约 2 s；Demo 里重训成 2 个 latent 帧（0.5 s）一块，延迟降到约 1.2 s，仍保持实时 [[6]](#ref-6)（Kyutai 博客）。注意块内部也是一种“窗口”：块内第 $$i$$ 帧能看到本块里排在它后面的音频，平均看到约一半块长的未来。所以**分块本身就是一种按块长计的 look-ahead**，只是它是用“延迟一个块”换来的，而不是额外去等。

### 8.5 静音与倾听状态

数字人不说话的时候也要有画面。静音段的难点在于“什么都没说”和“零向量”不是一回事：

1. **真实静音的特征不是零。** Wav2Vec2 对静音（含底噪）输出的是**有内容的向量**，而且因为双向上下文，邻近的语音会渗进来；Mimi 对静音也会输出特定的 token 模式。训练集里如果几乎全是说话片段，模型从没见过静音输入，推理时遇到就会“胡乱”动嘴。
2. **直接补零不稳。** 在特征层面补零向量，是训练从没见过的输入分布；AvatarForcing 的“anchor-audio zero-padding”把风格锚点对应的音频置零 [[8]](#ref-8)，那是把零当成“没有音频、不要驱动口型”的专用信号，而且训练时就是这样构造的，不能随便在推理时对任意静音段套用。
3. **推荐做法（推断）**：训练数据里**保留一定比例的停顿、听对方说话、呼吸的片段**，让静音有对应的“闭嘴、轻微眨眼、头部微动”的目标；条件丢弃（CFG）训练里用到的空音频 $$\varnothing$$ 也可以作为“无音频”的输入，但它代表“没有信息”，不等于“闭嘴”，需要用上面的静音数据来锚定。
4. **持续生成。** Muse 的视频流从来不停，用户说话时 Avatar 也在生成待机画面，轮到它说话时只是输入从“静音 token”变成“有内容的 token” [[16]](#ref-16)（Muse 篇第 9.3 节的推断）。“倾听”时数字人对用户的点头、表情反应需要额外的用户音频输入，Muse 博客没有说明做不做。

## 9. 评测与常见失败模式

### 9.1 SyncNet、LSE-D 与 LSE-C

SyncNet [[11]](#ref-11) 是一个**音画对应判别器**：音频流输入 13 维 MFCC（100 Hz，0.2 s = 20 个时间步），视频流输入嘴部区域的 5 帧灰度图（111×111，25 fps 下 0.2 s），各自编码成 256 维向量，用欧氏距离作为“是否同步”的度量，训练时同步的拉近、不同步的推远（对比损失）。

评测时（Wav2Lip [[12]](#ref-12) 的 LSE 脚本）对一段视频的每一帧算视频特征 $$v_k$$，对音频在多个时间平移 $$\tau$$ 下算音频特征，得到整段平均距离

$$
d(\tau)=\frac1K\sum_k\big\|f_v(k)-f_a(k+\tau)\big\|_2,\qquad \tau\in[-\tau_{\max},\tau_{\max}]\ \text{帧}.
$$

- **LSE-D**（Distance）$$=\min_\tau d(\tau)$$：越小越好；
- **LSE-C**（Confidence）$$=\operatorname{median}_\tau d(\tau)-\min_\tau d(\tau)$$：越大越好，表示“最佳对齐位置明显好于其他偏移”；
- 最小值所在的 $$\tau^\star$$ 就是估计出的**音画偏移**（单位是帧，所以分辨率 40 ms）。

### 9.2 局限：LSE-C 高不等于自然

1. **只在 0.2 s 的尺度、嘴部裁剪上看相关。** 它度量的是“嘴部运动的时间模式和音频模式像不像”，不看整张脸、不看表情、不看头部，也不看画质。
2. **夸张的嘴型得分更高。** 嘴张得大、开合明显的视频，嘴部运动和音频的相关性更强，LSE-C 更高；而自然说话常常是含蓄的，真人视频的 LSE-C 本身并不是最高值。DynaForcing [[10]](#ref-10) 就特别指出：它的训练奖励里包含 Sync-C，所以单看 Sync-C 的提升“不能排除奖励投机”，需要用没参与训练的指标（Dyn-Deg）交叉印证。
3. **对静音和非嘴部发音不敏感。** SyncNet 论文自己就承认“不是每个样本都有判别力”，比如那一刻什么也没说，所以要多取样本平均 [[11]](#ref-11)。静音片段多的视频，LSE-C 会被稀释。
4. **会惩罚“微笑说话”或带强表情的嘴型（推断）。** SyncNet 是在广播电视的人脸上训练的，对嘴角上扬、半闭嘴说话这类和训练分布不一样的嘴型，嘴部的特征可能偏离，导致距离变大、置信度变低——这是对“它在训练分布外会出错”的合理推断，不是论文里的测量结果。
5. **分辨率粗。** 偏移以帧为单位，40 ms 的平移已经是 1 帧，无法分辨更小的偏差。

所以 LSE 适合做“有没有明显错位”的**筛查和回归测试**，不适合当“是否自然”的最终裁判；最终要加人工的 A/B 评测。

### 9.3 身份保持与画质

- **ArcFace CSIM**（见[数字人基础篇第 9.2 节](/deep-learning/talking-head-basics/#92-身份csim)）：用 ArcFace [[15]](#ref-15) 提取参考人脸和生成帧人脸的嵌入，算余弦相似度（越大越像）。它度量**身份**，对表情和姿态相对不敏感，是个人定制数字人的第一指标。DynaForcing 用 DINO 系列视觉特征（见[ViT 和 CLIP 篇第 6.3 节](/deep-learning/vit-clip/#63-dino没有标签的自蒸馏)）的余弦相似度做类似的事。
- **FID / FVD**：图像分布和视频分布的质量与多样性（FID 见[评测指标篇第 5 节](/deep-learning/metrics/#5-fid)；FVD 把特征换成 I3D 视频分类网络，见[评测指标篇第 10 节](/deep-learning/metrics/#10-实际报告指标时)和[视频生成基础篇第 7.1 节](/deep-learning/video-diffusion-basics/#71-fvd)）。它们要大样本才稳定，且不管音画是否同步。
- **运动类指标**：DynaForcing 还报告表情方差（3DMM 表情系数在时间上的标准差，ExpVar）和 VBench（见[视频生成基础篇第 7.4 节](/deep-learning/video-diffusion-basics/#74-vbench)）的动态程度（Dyn-Deg），用来发现“画面很好看但几乎不动”。

一个好的评测集合是：**LSE-C / LSE-D（同步）+ CSIM（身份）+ FID / FVD（画质）+ ExpVar / Dyn-Deg（运动）+ 人工**。任何单项都会被钻空子。

### 9.4 Dynamic Collapse：为什么蒸馏后嘴型和动作变小

[快速视频扩散篇第 7 节](/deep-learning/fast-video-diffusion/#7-self-forcing训练时就像推理一样)讲了 Self-Forcing + DMD 把教师蒸馏成实时学生。DynaForcing [[10]](#ref-10) 发现了它的一个系统性问题，叫 **Dynamic Collapse**：学生输出的画面清晰、质量指标一路上升，但**时间上的动态被压到几乎静止**，对数字人来说就是口型和表情幅度变小，甚至嘴几乎不动。论文把原因归为两条。

**原因一：反向 KL 是“找模式”的。** DMD 最小化 $$\mathrm{KL}(p_\theta\Vert p_{\text{data}})$$（反向 KL，见[数学基础第 7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)）。它惩罚“学生在教师没有概率的地方放了概率”，却不惩罚“学生丢掉了一些模式”。而“几乎不动”恰好是一个很吸引人的模式：高密度、好拟合、画质高。一旦学生集中到这个模式里，fake score 很快就追平 real score，梯度信号消失，没有力量把它推回有动作的模式。

可以用一个一维玩具来看（`audio_alignment_sim.py` 里的 `kl_toy()`）：把“动作幅度”的真实分布取成两个峰——窄的小动作峰（均值 0.15，权重 0.6）和宽的大动作峰（均值 0.85，权重 0.4），用一个高斯去拟合。正向 KL（最大似然）的最优解是覆盖两个峰的宽高斯（均值 0.43、标准差 0.36）；反向 KL 的最优解则**锁在小动作峰上**（均值 0.15、标准差 0.05）。学生拟合到的平均动作幅度从 0.43 掉到 0.15，这就是“动作变小”的最小模型。真实视频里的分布当然复杂得多，这里只说明“反向 KL 会偏向少数窄而高的模式”。

**原因二：无锚定的自我条件。** Self-Forcing 里整个 KV cache 都是学生自己生成的内容，训练时没有真实数据来“拉回”。一旦某个块动得少，后面所有块都以这段“静止的历史”为条件，错误被放大，形成正反馈。论文用对比实验验证了这一点：用真值 latent 作为上下文的 CausVid 式训练，动态程度在 0.43 附近波动但不会塌；而在文生视频上复现 Self-Forcing，VBench 动态程度会在 8K 步里从 0.80 一路掉到 0.00 [[10]](#ref-10)。所以问题的关键不是自回归本身，也不是 DMD 本身，而是“条件里没有任何真实数据”。

DynaForcing 的对策分三层：**Hybrid Forcing**（rollout 时以一定概率混入真值上下文，$$p_{\text{data}}=0.3$$ 的平衡最好）、**动态感知奖励正则**（用 SyncNet 同步置信度和 3DMM 表情方差作为奖励，修正反向 KL 的偏向）、**参考图扰动**（扰动参考图，让模型不能只靠参考图里的静态细节，必须依赖音频来产生运动）。在论文的设置下，LiveAvatar 一类基线的 Dyn-Deg 是 0.31，教师是 0.72，DynaForcing 把它恢复到 0.73；ExpVar 从 0.69 提到 2.02（教师 1.81）；Sync-C 从 7.03 提到 7.68 [[10]](#ref-10)。后面两项因为参与了训练奖励，论文自己提醒不能单独当证据，所以它强调没参与训练的 Dyn-Deg。

### 9.5 常见失败模式速查

| 现象 | 可能原因 | 怎么查 |
|---|---|---|
| 嘴型总是慢半拍 | look-ahead 不够；音画整体偏移 | 做偏移扫描（第 10 节）；加大窗口的未来部分 |
| 嘴型张得夸张、僵硬 | $$s_a$$ 过大；教师 CFG 过强被蒸馏进学生 | 对比不同 $$s_a$$；看蒸馏教师的 $$s_a$$ |
| 嘴型糊、动作很小 | $$s_a$$ 过小；Dynamic Collapse | 看 ExpVar / Dyn-Deg 随训练步数的曲线 |
| 嘴型“串帧”（动作和别处的声音对上） | 交叉注意力没加时间掩码，或位置编码错位 | 加掩码；检查音频与 latent 帧的对应（第 6 节） |
| 块边界处嘴型跳变 | 流式编码器的右边界效应；VAE 解码没有时间缓存 | 比较流式特征与整段特征的差；用因果解码 |
| 静音时乱动嘴 | 训练集里没有静音；零向量不在训练分布里 | 加入静音 / 倾听片段（第 8.5 节） |
| 换了说话人 / 语种嘴型变差 | 编码器的语种或音色偏差 | 换多语编码器或加该语种数据（第 10 节） |
| 身份漂移 | 参考图条件弱；长时间累积误差 | 看 CSIM 随时间的曲线 |

## 10. 对个人定制数字人的工程启发

后面一篇会用自己的视频微调数字人，这里先把和**音频**有关的决定列出来。

**1. 数据采集和归一化**

- **音频格式**：统一成 16 kHz 单声道（Wav2Vec / Whisper 的输入）；用 Mimi 时是 24 kHz。训练和推理必须用**同一套重采样和预处理**。
- **音量**：录音时保持一个稳定的距离和增益；训练前对整段做响度归一化（例如按 LUFS 统一），再做削波检查。Wav2Vec2 Base 对输入做零均值单位方差归一化，能抹掉一部分整体音量差，但**底噪和房间混响不会被抹掉**，不同条件的录音混在一起训练会让条件分布变宽。
- **语速和内容**：个人数据一般只有几十分钟到几小时，要覆盖不同语速、停顿、情绪（平静、兴奋、疑问），并保留一定比例的**静音与倾听**片段（第 8.5 节）。只录“字正腔圆的朗读”会让模型在自由对话时嘴型呆板。
- **中英混合**：说中文夹英文的人，编码器要能处理两种语言（见下）。

**2. 编码器选型**

| 场景 | 建议 | 理由 |
|---|---|---|
| 只做中文口语的个人数字人 | `chinese-wav2vec2-base`（SoulX-FlashTalk 和 EchoMimicV3 的 Flash 版本使用中文 Wav2Vec，模型卡写明在 10k 小时的 WenetSpeech L 子集上预训练，只有音频、没有文本微调） | 和目标语种一致，社区里有成熟的开源数字人在用 |
| 中英混合 / 多语种 | 多语 Wav2Vec（如 XLSR）或 Whisper 编码器 | 不会在英文段落上失效；注意 Whisper 的 30 s 固定输入 |
| 流式、与自家语音模型联调 | Mimi 一类的因果 token（或自己语音模型的 token） | 编码器因果、免费同步；但与 tokenizer 耦合 |
| 先做离线验证 | 任意一个，先固定下来 | **不要在微调中途换编码器**：预训练的视频模型是在某个特征分布上学的音频条件 |

一个重要的约束：**微调要沿用预训练视频模型当初用的音频编码器和注入方式**。如果底座是 Wan-S2V 这类，就应该用它的 Wav2Vec 及层加权的流程；换成别的编码器等于要重新训练整个音频分支，个人少量数据做不到。个人微调通常是只训练 LoRA（见 [LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）加上音频注入层，这时音频特征的分布必须和预训练时一致。

**3. 音画偏移（±40 ms）**

第 8.3 节的实验里，把音频平移 40 ms，MSE 就增加 16%–52%。个人视频里最容易出现偏移的地方：

- **可变帧率（VFR）视频**：手机录像常是 VFR，直接按“第 $$k$$ 帧 = $$40k$$ ms”会越到后面偏得越多。先用 ffmpeg 转成恒定 25 fps，再提取音频；
- **音视频流起始时间不同**：容器里音轨和视频轨的起始时间戳可能不同，要读出来并补偿；
- **蓝牙话筒 / 采集延迟**：硬件延迟常有几十到上百毫秒；
- **剪辑软件**导出时的音画偏移。

检查办法：对每个训练片段用 SyncNet 的偏移搜索（第 9.1 节的 $$\tau^\star$$）得到估计偏移，或者用唇部关键点开合度和音频包络做互相关，找出峰值位置；**偏移超过一帧的片段要么校正、要么丢弃**。系统性偏移（所有片段都差一样的量）更要修，因为它会让模型把偏移学成“习惯”，换成其他音频源时就整体错位。

**4. 小数据下的其他提示**

- 微调时用的**音频强度 $$s_a$$ 是推理的重要旋钮**（教师模型尚未蒸馏时）；蒸馏后就固定了。
- 用自己的声音训练，上线时如果换成合成声音（TTS），要用同一个编码器、并适当混入合成语音做增强，否则会出现“真人声音上口型准，合成声音上口型差”。
- 蒸馏出实时学生时，监控 ExpVar / Dyn-Deg，不要只看 LSE-C 和画质（第 9.4 节）。

## 11. 总结

| 问题 | 要点 | 本文位置 |
|---|---|---|
| 声音在模型里长什么样 | 16 kHz 单声道波形 `(B, N)`；25 ms 窗、10 ms 帧移的 STFT；80 维 log-mel（Whisper 的输入）；嘴型按视素分类，音素到视素多对一 | 第 3 节 |
| 用什么表示声音 | 连续编码器：50 Hz、多层分工、取多层加权；离散 token：12.5 Hz、语义码本管 content、声学码本管 delivery 和音色 | 第 4、5 节 |
| 怎样对齐 | 16 kHz → 50 Hz（每 320 点）→ 25 fps（2 特征 / 帧）→ 6.25 Hz（每 latent 帧 8 特征，首帧例外） | 第 6 节 |
| 怎样注入 | 带时间掩码的交叉注意力最灵活；adaLN 和相加更便宜但没有空间选择性 | 第 7 节 |
| 音频 CFG | $$s_a$$ 控制“音频带来的变化”；大则准而夸张，小则糊 | 第 7.4 节 |
| 为什么要 look-ahead | 嘴先于声音动；约 100–200 ms 的 look-ahead 能买到大部分收益，再多只是延迟 | 第 8 节 |
| 麦克风 vs 自家语音流 | 前者必须真等，后者几乎免费；AURA 用分块因果、不用 look-ahead | 第 8.4 节 |
| 评测 | LSE 看同步但不看自然；加 CSIM、FVD、ExpVar / Dyn-Deg 和人工 | 第 9 节 |
| 蒸馏的坑 | 反向 KL + 无锚定自条件导致动作变小，需要真值锚定和动态奖励 | 第 9.4 节 |
| 个人定制 | 编码器与底座一致；语种匹配；±40 ms 偏移必须检查 | 第 10 节 |

## 12. 自检

1. 16 kHz 采样能表示的最高频率是多少？用 25 ms Hann 窗、10 ms 帧移、$$N_{\text{fft}}=400$$ 对 1 秒音频做 STFT（`center=True`），得到的功率谱是什么形状？每个频率点间隔多少 Hz？
2. 为什么语音模型常用 log-mel 而不是线性频率的 STFT？/b/、/p/、/m/ 为什么属于同一个视素，这对“从声音推嘴型”意味着什么？
3. Wav2Vec 2.0 的 50 Hz 是怎么来的？2 秒音频为什么是 99 个特征而不是 100？
4. 为什么不能只取 Wav2Vec2 的最后一层给口型模型？逐层分析发现了什么？
5. Mimi 的语义码本和声学码本分别携带什么？AURA 为什么只用语义层？
6. 25 fps 视频、4 倍时间压缩的因果 3D VAE，第 $$j\ge1$$ 个 latent 帧对应哪些视频帧和哪些 50 Hz 特征？第 0 个 latent 帧呢？
7. 为什么要把每个 latent 帧的音频压成若干个 token，而不是一个向量？
8. 交叉注意力为什么要加时间掩码？掩码的两个超参 $$p,f$$ 分别是什么意思？
9. 三路 CFG 里 $$s_a$$ 调大和调小各有什么后果？蒸馏后还能调吗？
10. 解释协同发音，以及为什么麦克风驱动的数字人延迟下限由 look-ahead 决定，而自家语音流驱动几乎没有这个问题。
11. 实验里“局部窗口 + 160 ms”“只看过去”“过长平滑”三者的 MSE 和延迟如何排序？为什么过长平滑落在帕累托前沿之外？
12. LSE-D 和 LSE-C 是怎么算的？为什么 LSE-C 高不代表自然？
13. Dynamic Collapse 的两个成因是什么？一维玩具里正向和反向 KL 的最优解有什么区别？
14. 做个人数字人时，音画偏移从哪里来、怎么检查、为什么 ±40 ms 就要重视？

<details markdown="1">
<summary>参考答案</summary>

1. 奈奎斯特频率 $$f_s/2=8$$ kHz。两端各补 200 点后帧数是 $$\lfloor16000/160\rfloor+1=101$$，`rfft` 有 $$400/2+1=201$$ 个频率点，所以形状是 `(101, 201)`；频率点间隔 $$16000/400=40$$ Hz。
2. 人耳对频率的分辨近似对数，mel 刻度在低频细、高频粗，80 个三角滤波器把 201 维压到 80 维，保留以共振峰为主的谱包络，抹掉一部分谐波细节，对区分音素更有效，对数又压缩了几十 dB 的动态范围。/b/ /p/ /m/ 的差别在声带振动、送气和鼻腔，从外面看都是双唇闭合，所以是同一个视素。音素到视素多对一，说明从声音推嘴型的歧义比唇读小得多；但嘴型还取决于前后音素（协同发音），需要一点 look-ahead。
3. 卷积特征编码器 7 层，步长乘积 $$5\cdot2^6=320$$ 个采样点，即 20 ms（50 Hz）。感受野是 400 点，所以 $$T_a=\lfloor(N-400)/320\rfloor+1$$，$$N=32000$$ 时是 99。
4. 预训练目标让最后几层回到接近输入的表示，音素信息在中间层最强（Base 的第 6–7 层附近），最后两层还有特殊行为 [[4]](#ref-4)。所以要用多层：浅层的节奏和情绪线索加上中层的音素信息，通常用可学习的层加权。
5. 语义码本被蒸馏成 WavLM 特征，对应说话内容，决定嘴型；声学码本负责还原波形，带有能量、音高、情绪，也含音色。AURA 只用语义层的连续 latent，这样对说话人音色不敏感，代价是语气信息可能变少（论文没有做相应消融）。
6. 第 $$j\ge1$$ 个 latent 对应视频帧 $$4j-3,\dots,4j$$，特征 $$8j-6,\dots,8j+1$$，共 8 个、160 ms；第 0 个 latent 只对应视频帧 0、特征 0–1、40 ms。
7. 一个 latent 帧包含 4 帧运动，帧内的嘴型先后（先闭后开）需要从 8 个特征里分辨出来，压成一个向量会丢掉帧内时间信息；Wan-S2V 用因果 1D 卷积压成每帧若干个 token。
8. 没有掩码时 query 可以关注整段音频，同一个音素在别处出现会把信息拉过来导致串帧，且计算量随音频长度增长。$$p$$ 是向过去多看多少个音频 token，$$f$$ 是向未来多看多少个（即 look-ahead）。
9. 大：口型准、同步指标高，但夸张、僵硬；小：音频作用被稀释，嘴部动作小、发糊。蒸馏后 CFG 被学生吸收，推理时不能再调，只能在蒸馏时调教师侧的 $$s_a$$。
10. 协同发音是相邻音素的发音动作互相重叠，嘴唇在声音出现前就做准备。麦克风音频实时到达，看未来 $$f/f_a$$ 秒就必须等这么久；自家语音模型生成快于播放，后面几百毫秒的 token 已经产出，只有每次回复的第一块需要等。
11. 延迟：只看过去 0 < 局部窗口 160 ms < 过长平滑 600 ms；MSE：局部窗口（0.0206）< 只看过去（0.0571）< 过长平滑（0.0630）。过长平滑延迟最高、误差反而最大，所以被另两种方案支配，不在帕累托前沿上。
12. 对每个平移 $$\tau$$ 算整段平均距离 $$d(\tau)$$：LSE-D 是最小值，LSE-C 是中位数减最小值。LSE-C 只看 0.2 s 尺度上嘴部运动与音频的相关性，夸张的嘴型相关性更强，因而得分更高；它不看表情、头部和画质。
13. 成因：反向 KL 偏向少数窄而高的“静止”模式；Self-Forcing 的上下文全是学生自己生成的，无真值锚定，静止被正反馈放大。玩具里正向 KL 的最优解是覆盖两个峰的宽高斯（均值 0.43），反向 KL 的最优解锁在小动作峰（均值 0.15）。
14. 来源：可变帧率视频、音视频轨起始时间不同、蓝牙话筒和采集延迟、剪辑导出。检查：SyncNet 偏移搜索或唇部开合度与音频包络互相关。实验里平移 40 ms 就让 MSE 增加 16%–52%，系统性偏移还会被模型学成习惯。

</details>

## 13. 要点回顾

- **声音的表示**：模型看到的是 16 kHz 单声道、归一化到 $$[-1,1]$$ 的波形 `(B, N)`；STFT 用 25 ms Hann 窗、10 ms 帧移把它变成每秒 100 帧的频谱，mel 滤波器组再压成 80 维 log-mel。Wav2Vec2 / HuBERT 直接吃波形，Whisper 吃 log-mel。
- **音素与视素**：音素到视素是多对一的（/b/ /p/ /m/ 都是双唇闭合），所以从声音推嘴型比唇读确定得多；但同一个音素的嘴型还取决于后面的音（协同发音），这是 look-ahead 的来源。
- **两条路线**：连续语音编码器（Wav2Vec2 / HuBERT / Whisper，50 Hz）技术成熟、解耦，但是双向模型，流式要窗口和 look-ahead；离散语音 token（Mimi，12.5 Hz，语义码本 + 声学码本）因果、可直接复用语音模型的输出，但和 tokenizer 耦合。
- **多层很重要**：Wav2Vec2 的音素信息在中间层最强，最后几层回到接近输入，所以取多层加权或拼接，而不是只取最后一层。
- **对齐**：16 kHz → 50 Hz（每 320 点）→ 25 fps（每帧 2 个特征）→ 6.25 Hz latent（每个 latent 帧 8 个特征，首帧只含 1 帧）；每个 latent 帧要保留若干音频 token 才能保住帧内时间细节。
- **注入**：交叉注意力 + 时间掩码最灵活，掩码同时防串帧并让计算量不随音频增长；adaLN 和相加便宜但没有空间选择性；$$s_a$$ 是“准确 vs 自然”的旋钮，蒸馏后被固定。
- **协同发音和延迟**：嘴先于声音动，约百毫秒量级的 look-ahead 买到大部分收益，再多是纯延迟；过长平滑窗口两头吃亏。麦克风驱动必须真等，自家语音流几乎免费，分块因果（AURA）用块等待换掉 look-ahead。
- **评测**：LSE-D / LSE-C 来自 SyncNet，适合筛查错位，不能说明自然；要配 CSIM、FID / FVD、ExpVar / Dyn-Deg 和人工评测。
- **Dynamic Collapse**：反向 KL 找模式 + 无锚定的自我条件，会让蒸馏后动作和口型变小，需要真值锚定、动态奖励和监控运动指标。
- **个人定制**：编码器要和底座一致、语种要匹配；训练数据要带静音和倾听片段；音画偏移要控制在 ±40 ms 以内。
- **易错点**：首个 latent 帧只有 1 帧；2 秒音频是 99 个特征；Wan 的 16 fps 与 50 Hz 不是整数比；只看最后一层、对静音补零、对偏移不检查，是最常见的三个坑。
