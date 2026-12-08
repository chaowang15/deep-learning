---
layout: note
title: "视频生成基础：从图像扩散到视频扩散"
description: "How image diffusion extends to video: the video tensor and temporal redundancy, optical flow and warping error, inflated and (2+1)D convolutions, factorized versus full 3D attention with identity initialization, the path from VDM to latent video DiTs, temporal compression and conditioning, and evaluation with FVD and temporal-consistency metrics."
date: 2026-12-08 13:30:00 -0800
tags: [Diffusion, Transformer, Evaluation, "Video & Avatar"]
keywords: >-
  video diffusion, video generation basics, image to video diffusion, video tensor B C T H W, frame rate, temporal redundancy, optical flow, brightness constancy, optical flow constraint equation, aperture problem, Lucas-Kanade, RAFT, warping, warping error, temporal consistency, flicker, inflated 3D convolution, I3D inflation, (2+1)D convolution, pseudo-3D convolution, identity initialization, zero initialization, temporal attention, factorized space-time attention, full 3D attention, attention complexity, VDM, Make-A-Video, Imagen Video, cascaded diffusion, temporal super-resolution, AnimateDiff, motion module, Video LDM, Stable Video Diffusion, data curation, Sora, HunyuanVideo, Wan, causal 3D VAE, temporal compression, text-to-video, image-to-video, noise augmentation, camera control, FVD, Frechet video distance, content bias, CLIP temporal consistency, VBench, correlated noise, PyTorch.
summary: >-
  给读过图像扩散、却还没接触过视频的读者的入门篇：视频就是多了一根时间轴的图像，难点是让帧与帧连贯。先讲视频怎么表示，从亮度恒定假设推出光流约束方程，用光流 warp 误差量化“闪烁”；再讲图像模型怎样扩展成视频模型：2D 卷积膨胀成 3D 或分解成 (2+1)D，时空分解注意力和全 3D 注意力的 reshape 与代价（21×30×52 的 latent 网格上差约 21 倍），时间层用恒等或零初始化保住预训练图像模型，并给出可运行的时间注意力块和 assert 检查。随后梳理 VDM、Make-A-Video / Imagen Video、AnimateDiff、Stable Video Diffusion 到 3D VAE + DiT + Flow Matching 的发展脉络，介绍时间压缩、文本 / 首帧条件、FVD 与时间一致性指标，最后用一个几秒钟的 CPU 小实验说明“相关”必须沿着运动轨迹才能消除闪烁。
---

<style>
.vb-fig{margin:1.4em 0}
.vb-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.vb-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124;stroke:none}
.vb-fig svg .sm{font-size:11px;fill:#667085}
.vb-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:10.5px;fill:#475467}
.vb-fig svg .b{font-weight:600}
.vb-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 视频生成基础：从图像扩散到视频扩散

图像扩散模型（见[扩散模型原理](/deep-learning/diffusion-study/)、[DDPM 篇](/deep-learning/ddpm-from-scratch/)、[Flow Matching 篇](/deep-learning/flow-matching/)）学会了从噪声里“画”出一张图。视频看上去只是“很多张图”，但把图像模型逐帧调用一遍，得到的往往是一段闪个不停的幻灯片：每一帧单独看都不错，连起来播放时纹理在抖、人物的脸在变。视频生成真正要解决的，是让帧与帧之间**连贯**。

本文是“视频与数字人”这一组文章的入门篇，面向读过本站图像扩散系列、但还没接触过视频的读者。它回答三个问题：视频在张量层面比图像多了什么、怎样衡量“连贯”；图像模型的卷积和注意力要怎样改，才能沿时间交换信息，又不丢掉预训练图像模型的能力；从 2022 年的 VDM（Video Diffusion Models）到今天的视频 DiT（Diffusion Transformer，见 [DiT 篇](/deep-learning/dit/)），主流做法是怎样一步步演化过来的。读完以后再看[视频基础模型底座篇](/deep-learning/video-dit-vae/)里的因果 3D VAE（variational autoencoder，变分自编码器，见 [VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）和视频 DiT，就能知道每一个设计在解决什么问题。

## 参考资料

本文的发展脉络主要参考 VDM [[1]](#ref-1)、Make-A-Video [[2]](#ref-2)、Imagen Video [[3]](#ref-3)、AnimateDiff [[4]](#ref-4)、Video LDM [[5]](#ref-5) 和 Stable Video Diffusion [[6]](#ref-6)，大模型阶段参考 Sora 技术报告 [[7]](#ref-7)、HunyuanVideo [[8]](#ref-8) 和 Wan [[9]](#ref-9)；卷积和注意力的分解来自 I3D [[10]](#ref-10)、R(2+1)D [[11]](#ref-11) 和 TimeSformer [[12]](#ref-12)；光流部分参考 Horn–Schunck [[13]](#ref-13)、Lucas–Kanade [[14]](#ref-14) 和 RAFT [[15]](#ref-15)；评测部分参考 FVD [[16]](#ref-16)、对 FVD 内容偏置的分析 [[17]](#ref-17) 和 VBench [[18]](#ref-18)；噪声相关性的讨论参考 PYoCo [[19]](#ref-19)。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] VDM**：Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, David J. Fleet. *Video Diffusion Models*. NeurIPS 2022. [arXiv:2204.03458](https://arxiv.org/abs/2204.03458)。时空分解的 3D U-Net、图像与视频联合训练。
- <a id="ref-2"></a>**[2] Make-A-Video**：Uriel Singer et al. *Make-A-Video: Text-to-Video Generation without Text-Video Data*. ICLR 2023. [arXiv:2209.14792](https://arxiv.org/abs/2209.14792)。伪 3D 卷积与注意力、时间层的恒等初始化、帧插值与空间超分。
- <a id="ref-3"></a>**[3] Imagen Video**：Jonathan Ho et al. *Imagen Video: High Definition Video Generation with Diffusion Models*. 2022. [arXiv:2210.02303](https://arxiv.org/abs/2210.02303)。基础模型加时间、空间超分的级联。
- <a id="ref-4"></a>**[4] AnimateDiff**：Yuwei Guo et al. *AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning*. ICLR 2024. [arXiv:2307.04725](https://arxiv.org/abs/2307.04725)。插到冻结图像模型里的运动模块。
- <a id="ref-5"></a>**[5] Video LDM**：Andreas Blattmann et al. *Align your Latents: High-Resolution Video Synthesis with Latent Diffusion Models*. CVPR 2023. [arXiv:2304.08818](https://arxiv.org/abs/2304.08818)。在预训练 LDM 里插入时间层，并在时间上微调解码器。
- <a id="ref-6"></a>**[6] Stable Video Diffusion**：Andreas Blattmann et al. *Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets*. 2023. [arXiv:2311.15127](https://arxiv.org/abs/2311.15127)。latent 视频扩散的三阶段训练、数据筛选、图生视频的条件方式。
- <a id="ref-7"></a>**[7] Sora**：OpenAI. *Video generation models as world simulators*. 技术报告, 2024. [openai.com/index/video-generation-models-as-world-simulators](https://openai.com/index/video-generation-models-as-world-simulators/)。时空 patch 加扩散 Transformer 的思路。
- <a id="ref-8"></a>**[8] HunyuanVideo**：Weijie Kong et al. *HunyuanVideo: A Systematic Framework For Large Video Generative Models*. 2024. [arXiv:2412.03603](https://arxiv.org/abs/2412.03603)。因果 3D VAE、全注意力 Transformer、Flow Matching。
- <a id="ref-9"></a>**[9] Wan**：Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models*. 2025. [arXiv:2503.20314](https://arxiv.org/abs/2503.20314)。Wan-VAE（4×8×8 压缩）和视频 DiT，本文的 token 数手算按它的 480p 配置。
- <a id="ref-10"></a>**[10] I3D**：João Carreira, Andrew Zisserman. *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset*. CVPR 2017. [arXiv:1705.07750](https://arxiv.org/abs/1705.07750)。把 2D 卷积核沿时间复制并除以核长的“膨胀”初始化；FVD 用的特征网络。
- <a id="ref-11"></a>**[11] R(2+1)D**：Du Tran et al. *A Closer Look at Spatiotemporal Convolutions for Action Recognition*. CVPR 2018. [arXiv:1711.11248](https://arxiv.org/abs/1711.11248)。把 3D 卷积分解成空间 2D 加时间 1D。
- <a id="ref-12"></a>**[12] TimeSformer**：Gedas Bertasius, Heng Wang, Lorenzo Torresani. *Is Space-Time Attention All You Need for Video Understanding?* ICML 2021. [arXiv:2102.05095](https://arxiv.org/abs/2102.05095)。分解（divided）时空注意力与联合时空注意力的对比。
- <a id="ref-13"></a>**[13] Horn–Schunck**：Berthold K. P. Horn, Brian G. Schunck. *Determining Optical Flow*. Artificial Intelligence, 1981。亮度恒定假设、光流约束方程和全局平滑正则。
- <a id="ref-14"></a>**[14] Lucas–Kanade**：Bruce D. Lucas, Takeo Kanade. *An Iterative Image Registration Technique with an Application to Stereo Vision*. IJCAI 1981。局部窗口内光流不变的最小二乘解。
- <a id="ref-15"></a>**[15] RAFT**：Zachary Teed, Jia Deng. *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*. ECCV 2020. [arXiv:2003.12039](https://arxiv.org/abs/2003.12039)。学习式光流估计，视频评测里常用来算 warp 误差和运动幅度。
- <a id="ref-16"></a>**[16] FVD**：Thomas Unterthiner et al. *Towards Accurate Generative Models of Video: A New Metric & Challenges*. 2018. [arXiv:1812.01717](https://arxiv.org/abs/1812.01717)。Fréchet 距离加 I3D 视频特征。
- <a id="ref-17"></a>**[17] FVD 的内容偏置**：Songwei Ge, Aniruddha Mahapatra, Gaurav Parmar, Jun-Yan Zhu, Jia-Bin Huang. *On the Content Bias in Fréchet Video Distance*. CVPR 2024. [arXiv:2404.12391](https://arxiv.org/abs/2404.12391)。FVD 对单帧质量敏感、对时间上的问题不敏感。
- <a id="ref-18"></a>**[18] VBench**：Ziqi Huang et al. *VBench: Comprehensive Benchmark Suite for Video Generative Models*. CVPR 2024. [arXiv:2311.17982](https://arxiv.org/abs/2311.17982)。按维度拆开的视频生成评测。
- <a id="ref-19"></a>**[19] PYoCo**：Songwei Ge et al. *Preserve Your Own Correlation: A Noise Prior for Video Diffusion Models*. ICCV 2023. [arXiv:2305.10474](https://arxiv.org/abs/2305.10474)。让各帧的初始噪声带相关性。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 视频 = 图像 + 时间轴；逐帧生成为什么闪烁；难在一致性、算力和数据 |
| 2 | 符号约定 | $$B, C, T, H, W$$；帧索引 $$t$$ 与扩散时间 $$\tau$$ 分开 |
| 3 | 视频怎么表示 | 张量形状与帧率；相邻帧冗余；亮度恒定 → 光流约束方程；孔径问题；warp 误差 |
| 4 | 从图像模型扩展到视频 | 膨胀 3D 卷积、(2+1)D 分解、恒等初始化；分解注意力 vs 全 3D 注意力；可运行的时间注意力块 |
| 5 | 发展脉络 | VDM → Make-A-Video / Imagen Video → AnimateDiff → Stable Video Diffusion → 3D VAE + DiT + Flow Matching |
| 6 | 压缩与条件 | 逐帧 VAE 为什么闪、时间压缩省多少 token；文本、首帧、相机条件 |
| 7 | 评测 | FVD（Fréchet video distance）及其内容偏置；相邻帧特征相似度、warp 误差；VBench |
| 8 | 实验：闪烁从哪里来 | 合成运动方块；独立噪声、屏幕空间相关、沿光流相关三种扰动的 warp 误差 |
| 9–11 | 总结、自检、要点回顾 | |

### 前置知识

- **扩散与 Flow Matching**：前向加噪、去噪训练、采样。见[扩散模型原理第 3 节](/deep-learning/diffusion-study/#3-前向过程逐步加噪)和 [Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)。
- **Latent 扩散与 Stable Diffusion**：先用 VAE 压缩再扩散；文本经 cross-attention 注入。见 [LDM 篇第 5 节](/deep-learning/latent-diffusion/#5-第一阶段感知压缩的自编码器)、[第 8 节](/deep-learning/latent-diffusion/#8-条件机制cross-attention-和拼接)和 [SD 篇第 6.5 节](/deep-learning/stable-diffusion/#65-spatial-cross-attention把文本注入特征图)。
- **注意力与 DiT**：缩放点积注意力、多头、patchify、adaLN-Zero。见 [Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)、[DiT 篇第 4 节](/deep-learning/dit/#4-patchify-与位置编码)和[第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)。
- **零初始化与 LoRA**：新加的支路从 0 开始，训练开始时不破坏原模型。见 [ControlNet 篇第 4.3 节](/deep-learning/controlnet/#43-为什么要零初始化)和 [LoRA 篇第 4.2 节](/deep-learning/lora/#42-初始化为什么-b--0)。
- **卷积和 FID（Fréchet Inception distance）**：见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-卷积神经网络)和[评测指标篇第 5 节](/deep-learning/metrics/#5-fid)。

## 1. 背景

### 1.1 视频是多了一根时间轴的图像

一张彩色图像是一个 $$C \times H \times W$$ 的数组：3 个颜色通道，每个通道是一张 $$H \times W$$ 的亮度表。视频就是把这样的图按时间顺序排起来，每秒排 24 或 25 张（帧率），于是多出一根时间轴，变成 $$C \times T \times H \times W$$。一段 5 秒、25 帧每秒的视频有 125 帧，数据量是单张图的 125 倍。

但视频不是 125 张互不相干的图。相邻两帧之间只隔 40 毫秒，画面几乎一样：背景没动，人物只挪了一点，光照也没变。可以把视频想成一本翻页动画书：每一页都是在上一页的基础上“稍微改一点”。这种冗余既是负担（数据量大、很多计算是重复的），也是线索（只要知道“东西往哪里挪了”，大部分内容就能从上一帧推出来）。

### 1.2 逐帧独立生成为什么不行

最朴素的做法，是拿一个训练好的文生图模型，用同一句提示词、给每一帧各采一份噪声，各自生成一张图，再拼成视频。问题马上就会出现：

- **闪烁**：每一帧的噪声是独立的，模型对细节（头发丝、树叶、衣服褶皱）的“选择”每一帧都不一样，播放时这些细节就在原地跳动。
- **身份漂移**：同一句“一个穿红衣服的女孩”，第 1 帧和第 10 帧可能是两个不同的女孩。图像模型只保证“每一张都符合描述”，不保证“这些图里是同一个人”。
- **没有运动**：即使用同一份噪声让每帧长得一样，得到的也只是一张静止图片重复 125 次。图像模型从来没有见过“下一帧应该怎样动”。

问题的根源是：逐帧生成时，帧与帧之间**没有任何通信**。好的视频模型必须让每一帧在生成时能“看到”其他帧，并且从视频数据里学到物体怎样运动。

### 1.3 难在哪里

把“让帧之间通信”落到实处，会碰到三个难点：

- **时间一致性**：人眼对时间上的不连续非常敏感。一个像素值在相邻帧之间跳动 5%，单看哪一帧都察觉不到，连起来播放就是明显的闪烁。所以“一致”需要专门度量，不能只看单帧画质。
- **算力**：如果让每个位置都和所有帧的所有位置交换信息，计算量随“帧数 × 每帧位置数”的**平方**增长。帧数一多，这个平方项很快就算不动。
- **数据**：高质量、带准确文字描述的视频远少于图像，视频还常有转场、字幕、静止画面这类“脏数据”。所以几乎所有视频模型都先借用图像模型或图像数据学到的“画面知识”，再用视频数据补上“运动知识”。

这三点决定了后文的几乎所有设计：用光流和 warp 误差度量一致性（第 3、7 节），把卷积和注意力拆成空间、时间两部分来省算力，并让新加的时间层从“什么都不做”开始，以保住预训练图像模型（第 4 节），再让 VAE 把视频压成 latent（隐变量）时在时间上也做压缩（第 6 节）。

### 1.4 整体思路

<figure class="vb-fig">
<svg viewBox="0 0 700 290" role="img" aria-label="per-frame image diffusion versus video diffusion">
<defs><marker id="vbA" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#202124"/></marker></defs>
<text x="20" y="26" class="b">朴素做法：逐帧独立生成</text>
<rect x="40" y="40" width="70" height="56" rx="4" fill="#f3f5f7" stroke="#667085"/>
<rect x="32" y="48" width="70" height="56" rx="4" fill="#f3f5f7" stroke="#667085"/>
<rect x="24" y="56" width="70" height="56" rx="4" fill="#f3f5f7" stroke="#667085"/>
<text x="68" y="132" text-anchor="middle" class="sm">T 份独立噪声</text>
<path d="M120,80 L168,80" fill="none" stroke="#202124" stroke-width="1.5" marker-end="url(#vbA)"/>
<rect x="175" y="50" width="200" height="60" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
<text x="275" y="75" text-anchor="middle">图像扩散模型</text>
<text x="275" y="95" text-anchor="middle" class="sm">每帧单独去噪，帧之间不通信</text>
<path d="M380,80 L428,80" fill="none" stroke="#202124" stroke-width="1.5" marker-end="url(#vbA)"/>
<rect x="440" y="50" width="52" height="60" rx="4" fill="#f8ece0" stroke="#b5651d"/>
<rect x="500" y="50" width="52" height="60" rx="4" fill="#f8ece0" stroke="#b5651d"/>
<rect x="560" y="50" width="52" height="60" rx="4" fill="#f8ece0" stroke="#b5651d"/>
<rect x="620" y="50" width="52" height="60" rx="4" fill="#f8ece0" stroke="#b5651d"/>
<circle cx="460" cy="80" r="11" fill="#b5651d"/>
<circle cx="530" cy="72" r="8" fill="#6a4c93"/>
<circle cx="580" cy="88" r="12" fill="#3f7a4f"/>
<circle cx="652" cy="76" r="9" fill="#2f5d8a"/>
<text x="556" y="132" text-anchor="middle" class="sm">位置、颜色、大小逐帧乱跳：闪烁与身份漂移</text>
<text x="20" y="170" class="b">视频扩散：把整段视频当作一个样本</text>
<rect x="40" y="184" width="70" height="56" rx="4" fill="#efe8f6" stroke="#6a4c93"/>
<rect x="32" y="192" width="70" height="56" rx="4" fill="#efe8f6" stroke="#6a4c93"/>
<rect x="24" y="200" width="70" height="56" rx="4" fill="#efe8f6" stroke="#6a4c93"/>
<text x="68" y="276" text-anchor="middle" class="sm">一份噪声 (C,T,H,W)</text>
<path d="M120,222 L168,222" fill="none" stroke="#202124" stroke-width="1.5" marker-end="url(#vbA)"/>
<rect x="175" y="184" width="200" height="76" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
<text x="275" y="207" text-anchor="middle">视频去噪网络</text>
<text x="275" y="227" text-anchor="middle" class="sm">空间层：每帧画什么</text>
<text x="275" y="245" text-anchor="middle" class="sm">时间层：帧与帧怎样动</text>
<path d="M380,222 L428,222" fill="none" stroke="#202124" stroke-width="1.5" marker-end="url(#vbA)"/>
<rect x="440" y="192" width="52" height="60" rx="4" fill="#e5f1e7" stroke="#3f7a4f"/>
<rect x="500" y="192" width="52" height="60" rx="4" fill="#e5f1e7" stroke="#3f7a4f"/>
<rect x="560" y="192" width="52" height="60" rx="4" fill="#e5f1e7" stroke="#3f7a4f"/>
<rect x="620" y="192" width="52" height="60" rx="4" fill="#e5f1e7" stroke="#3f7a4f"/>
<circle cx="456" cy="222" r="10" fill="#2f5d8a"/>
<circle cx="522" cy="222" r="10" fill="#2f5d8a"/>
<circle cx="588" cy="222" r="10" fill="#2f5d8a"/>
<circle cx="654" cy="222" r="10" fill="#2f5d8a"/>
<text x="556" y="276" text-anchor="middle" class="sm">同一个物体平滑地向右移动</text>
</svg>
<figcaption>图 1：逐帧独立生成与视频扩散的对比。上面一行每帧各用一份噪声、各自去噪，帧间没有约束；下面一行把整段视频当作一个张量去噪，网络里的时间层让各帧互相看到。</figcaption>
</figure>

视频扩散的核心想法很直接：**把整段视频当成一个样本**。训练时对整个 $$C \times T \times H \times W$$ 张量加噪，去噪网络一次处理全部帧；网络里一部分层像图像模型一样在每帧内部工作（决定每帧画什么），另一部分层沿时间轴工作（决定帧与帧怎样衔接）。扩散的数学（加噪、训练目标、采样器）完全不用改，改的只是去噪网络的结构和数据的形状。

这里有一个巧妙之处：时间层是**插进**预训练图像模型的，而且初始化成“什么都不做”。训练开始的那一刻，视频模型就等于逐帧运行的图像模型，已经能画出好看的单帧；训练只需要教它“怎么动”。这正是 [ControlNet](/deep-learning/controlnet/) 和 [LoRA](/deep-learning/lora/) 里用过的“从零开始的支路”思路，在视频上又用了一次。

### 1.5 读完应该知道什么

读完本文，应该能说清楚：视频张量的形状和相邻帧冗余；光流约束方程从哪里来、为什么一个像素解不出光流；怎样用 warp 误差度量闪烁；(2+1)D 卷积和分解注意力各省了多少计算、代价是什么；为什么时间层要从恒等映射开始；主流视频模型从 U-Net（见[神经网络基础第 4.4 节](/deep-learning/nn-basics/#44-编码器-解码器结构)）到 DiT 的演化中每一步解决了什么；以及 FVD 测的是什么、漏掉了什么。

第 3 节讲视频的表示和光流；第 4 节是核心，讲图像网络扩展成视频网络的原理并给出代码；第 5 节梳理代表性工作；第 6 节讲压缩和条件；第 7 节讲评测；第 8 节用一个几秒钟的小实验把前面的概念串起来。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$B, C, T, H, W$$ | batch、通道、帧数、高、宽 | `B, C, T, H, W` | `(B,C,T,H,W)` |
| $$t$$ | 帧索引（第 $$t$$ 帧），$$t = 0, \dots, T-1$$ | `t` | |
| $$\tau$$ | 扩散 / Flow Matching 的时间，$$\tau = 0$$ 是数据、$$\tau = 1$$ 是噪声 | | |
| $$f_{\text{fps}}$$ | 帧率，相邻帧间隔 $$1/f_{\text{fps}}$$ 秒 | | |
| $$I(x, y, t)$$ | 第 $$t$$ 帧在像素 $$(x, y)$$ 处的亮度 | `vid[t, y, x]` | `(T,H,W)` |
| $$I_x, I_y, I_t$$ | 亮度对 $$x$$、$$y$$、$$t$$ 的偏导（离散时用相邻像素、相邻帧的差分） | | |
| $$\mathbf f = (u, v)$$ | 光流：第 $$t$$ 帧的像素到第 $$t+1$$ 帧的位移 | `flow` | `(T-1,2,H,W)` |
| $$\mathcal W$$ | 按光流把第 $$t+1$$ 帧搬回第 $$t$$ 帧（warp） | `warp_back` | |
| $$M$$ | 有效像素 mask（去掉被遮挡的像素） | `valid_mask` | `(H,W)` |
| $$k, k_t$$ | 卷积核的空间边长、时间长度 | `k, kt` | |
| $$S = HW$$ | 每帧的空间位置（token）数 | `S` | |
| $$N = THW$$ | 全部时空位置（token）数 | `N` | |
| $$D, h, d_h$$ | Transformer 宽度、头数、每个头的维度 | `C, heads, dh` | `(B·H·W, T, C)` |
| $$z$$ | VAE 的 latent | `z` | `(B,C_z,T',H/8,W/8)` |
| $$\mu, \Sigma$$ | 特征的均值、协方差（FVD） | | |
| $$\sigma, \rho$$ | 实验里每帧噪声的标准差、相邻帧噪声的相关系数 | `sigma, rho` | |

两处记号提醒。第一，全站记号里离散扩散的步数也写 $$T$$（见[扩散模型原理第 2 节](/deep-learning/diffusion-study/#2-符号约定)），本文 $$T$$ 一律指**帧数**，扩散时间统一写 $$\tau$$，避免和帧索引 $$t$$ 混淆。第二，第 4 节的代码里时间注意力块的宽度沿用卷积特征图的通道数，变量名是 `C`，对应公式里的 $$D$$。

## 3. 视频怎么表示

### 3.1 帧率与张量形状

视频由帧率 $$f_{\text{fps}}$$（frames per second，每秒帧数）决定时间采样密度：电影常用 24 fps，电视和网络视频常用 25 或 30 fps。帧率越高，相邻帧越像，运动越平滑，数据量也越大。

在深度学习里，一个 batch 的图像是 `(B, C, H, W)`，一个 batch 的视频是 `(B, C, T, H, W)`，这是 PyTorch 的 `Conv3d` 默认的布局，本站视频文章都用它。也有代码把时间放在通道前面写成 `(B, T, C, H, W)`，两者只差一次 `transpose`，读代码时要先看清楚。

量一下规模。一帧 1080p 的 RGB（red, green, blue，红绿蓝三通道）图像未压缩时是 $$1920 \times 1080 \times 3 = 6{,}220{,}800$$ 字节，约 6.2 MB；5 秒 24 fps 就是 120 帧，约 746 MB。视频生成模型常用的 480p、81 帧（$$480 \times 832$$）片段，张量里有 $$3 \times 81 \times 480 \times 832 = 97{,}044{,}480$$ 个数，是同尺寸单张图（$$1{,}198{,}080$$ 个数）的 81 倍。

### 3.2 相邻帧高度冗余

相邻帧几乎一样，这一点可以直接算出来。取一个 $$8 \times 8$$ 的黑色画面，上面有一个 $$2 \times 2$$ 的白色方块，下一帧方块向右移动 1 个像素。两帧之间只有 4 个像素变了：方块左边离开的一列（2 个像素）变黑，右边进入的一列（2 个像素）变白，其余 60 个像素完全相同，**93.75% 的像素没有变化**。真实视频里，静止的背景、缓慢移动的物体都是这种情况。

视频编码器（如 H.264）正是利用了这种冗余：它不逐帧存整张图，而是存“这一块从上一帧的哪里搬过来”（运动矢量）加上一个很小的修正量。这里的“搬过来”就是下面要讲的光流和 warp。对生成模型来说，这种冗余意味着两件事：一是可以在时间上压缩（第 6 节的 3D VAE 把 4 帧压成 1 个 latent 帧），二是“相邻帧应该怎样相似”可以精确地写下来，变成一致性的度量。

### 3.3 光流与亮度恒定假设

光流（optical flow）描述的是：第 $$t$$ 帧里位于 $$(x, y)$$ 的那个点，到第 $$t+1$$ 帧移动到了哪里。把位移记作 $$\mathbf f = (u, v)$$，每个像素一个二维向量，整张图就是一个 $$2 \times H \times W$$ 的位移场。

光流本身看不见，能看见的只有亮度。经典方法 [[13]](#ref-13)[[14]](#ref-14) 的出发点是**亮度恒定假设**（brightness constancy）：一个点在运动过程中亮度不变，只是换了位置，即

<span id="eq-1"></span>

$$
I(x + u,\; y + v,\; t + 1) = I(x, y, t). \tag{1}
$$

这个等式里 $$u, v$$ 藏在函数的自变量里，没法直接解。假设运动很小，对左边在 $$(x, y, t)$$ 处做一阶泰勒展开：

<span id="eq-2"></span>

$$
\begin{aligned}
I(x + u, y + v, t + 1)
&\approx I(x, y, t) + \frac{\partial I}{\partial x} u + \frac{\partial I}{\partial y} v + \frac{\partial I}{\partial t} \cdot 1 \\
&= I(x, y, t) + I_x u + I_y v + I_t .
\end{aligned} \tag{2}
$$

把式 (2) 代回式 (1)，两边的 $$I(x, y, t)$$ 消掉：

<span id="eq-3"></span>

$$
\begin{aligned}
I(x, y, t) + I_x u + I_y v + I_t &= I(x, y, t) \\
\Longrightarrow\quad I_x u + I_y v + I_t &= 0 \\
\Longleftrightarrow\quad \nabla I \cdot \mathbf f + I_t &= 0, \qquad \nabla I = (I_x, I_y).
\end{aligned} \tag{3}
$$

这就是**光流约束方程**。它的含义很直观：$$I_t$$ 是“这个像素位置上亮度随时间的变化”，$$\nabla I \cdot \mathbf f$$ 是“图案移动 $$\mathbf f$$ 后，原位置上亮度应该变化多少”，两者必须抵消。离散图像上，$$I_x, I_y$$ 用相邻像素的差分估计，$$I_t$$ 用相邻两帧在同一位置的差分 $$I(x, y, t+1) - I(x, y, t)$$ 估计。

推导用了两个假设，它们也划定了方程的适用范围：亮度恒定（光照变化、高光、阴影会破坏它）和小位移（泰勒展开只在局部成立）。大位移的经典处理办法是图像金字塔：先在缩小的图上估计粗略的流，再逐层放大细化。今天常用的是学习式方法，例如 RAFT（Recurrent All-Pairs Field Transforms）[[15]](#ref-15)，它直接从大量数据里学习两帧之间的对应关系，在视频生成的评测里常被用来估计生成视频自身的光流。

### 3.4 孔径问题

式 (3) 对每个像素只给出**一个方程**，却有 $$u, v$$ **两个未知数**，单靠一个像素解不出光流。几何上看，$$\nabla I \cdot \mathbf f = -I_t$$ 只约束了 $$\mathbf f$$ 在梯度方向 $$\nabla I$$ 上的分量；沿着等亮度线（垂直于梯度）方向移动，亮度不会变化，方程感觉不到。

把 $$\mathbf f$$ 分解成沿梯度的分量 $$\mathbf f_n$$ 和垂直于梯度的分量 $$\mathbf f_\perp$$。因为 $$\nabla I \cdot \mathbf f_\perp = 0$$，方程只剩 $$\nabla I \cdot \mathbf f_n = -I_t$$；令 $$\mathbf f_n = \alpha \nabla I$$：

<span id="eq-4"></span>

$$
\begin{aligned}
\nabla I \cdot (\alpha \nabla I) &= -I_t \\
\alpha \lVert \nabla I \rVert^2 &= -I_t \\
\mathbf f_n &= -\frac{I_t}{\lVert \nabla I \rVert^2}\, \nabla I .
\end{aligned} \tag{4}
$$

$$\mathbf f_n$$ 叫**法向光流**（normal flow），是一个像素能确定的全部信息。这个现象叫**孔径问题**（aperture problem）：透过一个小孔看一条移动的斜线，只能看出它垂直于自身的那部分运动，看不出它是不是还在沿着自己滑动。理发店门口旋转的彩条看起来在向上移动，就是同一个道理。

要解出完整的光流，必须引入额外假设。Lucas–Kanade [[14]](#ref-14) 假设一个小窗口里所有像素的光流相同，于是窗口里每个像素各给一个方程，用最小二乘求解：

<span id="eq-5"></span>

$$
\begin{bmatrix} \sum I_x^2 & \sum I_x I_y \\ \sum I_x I_y & \sum I_y^2 \end{bmatrix}
\begin{bmatrix} u \\ v \end{bmatrix}
= -\begin{bmatrix} \sum I_x I_t \\ \sum I_y I_t \end{bmatrix} . \tag{5}
$$

左边的 $$2 \times 2$$ 矩阵只有在窗口里梯度方向足够多样（角点、纹理）时才可逆；在一条直边上，所有梯度同向，矩阵退化，孔径问题依然存在。Horn–Schunck [[13]](#ref-13) 则换一种假设：光流在整张图上平滑变化，加一个平滑正则项做全局优化。

### 3.5 用光流做 warp，衡量时间一致性

知道了光流，就可以把第 $$t+1$$ 帧“搬回”第 $$t$$ 帧的位置，这一步叫 **warp**（变形对齐）：对第 $$t$$ 帧的每个像素 $$p$$，到第 $$t+1$$ 帧的 $$p + \mathbf f(p)$$ 处取值。$$p + \mathbf f(p)$$ 一般不是整数坐标，用双线性插值读取。

如果视频在时间上是一致的，搬回来的图应该和第 $$t$$ 帧几乎一样；差得越多，说明有越多的变化**不是由运动解释的**，也就是闪烁。于是定义 warp 误差：

<span id="eq-6"></span>

$$
\begin{aligned}
\mathcal W(I_{t+1})(p) &= I_{t+1}\big(p + \mathbf f_{t \to t+1}(p)\big), \\
E_{\text{warp}} &= \frac{1}{\sum_p M(p)} \sum_p M(p)\, \big\lVert I_t(p) - \mathcal W(I_{t+1})(p) \big\rVert^2 .
\end{aligned} \tag{6}
$$

$$M(p)$$ 是有效像素 mask：第 $$t$$ 帧里有些像素到第 $$t+1$$ 帧被别的物体挡住了（遮挡），它们在下一帧里根本不存在，不应该计入误差。实际中常用“前向流和后向流是否互相抵消”来检测遮挡。

为什么不直接用相邻帧差 $$\lVert I_{t+1} - I_t \rVert^2$$？因为物体正常运动也会让相邻帧差变大：一个快速移动的物体，相邻帧差很大，但它可能一点都不闪。warp 先把运动“扣掉”，剩下的才是闪烁。第 8 节的实验会直接展示这两种度量的区别。

### 3.6 手算一遍

**(1) 一维斜坡。** 设一维图像 $$I(x, t) = 2x$$，下一帧整体向右平移 0.5 个像素：$$I(x, t+1) = 2(x - 0.5) = 2x - 1$$。于是 $$I_x = 2$$，$$I_t = (2x - 1) - 2x = -1$$。一维时式 (3) 是 $$I_x u + I_t = 0$$，解得 $$u = -I_t / I_x = 0.5$$，正好是真实位移。

**(2) 孔径问题。** 设二维图像 $$I(x, y, t) = 3x + y$$，下一帧整体平移 $$(u, v) = (1, 2)$$：$$I(x, y, t+1) = 3(x-1) + (y-2) = 3x + y - 5$$。于是 $$\nabla I = (3, 1)$$，$$I_t = -5$$，式 (3) 变成 $$3u + v = 5$$。真实位移 $$(1, 2)$$ 满足它，但 $$(0, 5)$$、$$(5/3, 0)$$ 也满足：一个方程解不出两个数。按式 (4)，法向光流是

$$
\mathbf f_n = -\frac{-5}{3^2 + 1^2}\,(3, 1) = \frac{5}{10}\,(3, 1) = (1.5,\; 0.5).
$$

验证：真实位移 $$(1, 2)$$ 在梯度方向上的投影是 $$\frac{(1, 2) \cdot (3, 1)}{10}(3, 1) = \frac{5}{10}(3, 1) = (1.5, 0.5)$$，和 $$\mathbf f_n$$ 一致；剩下的 $$(1, 2) - (1.5, 0.5) = (-0.5, 1.5)$$ 垂直于 $$(3, 1)$$（点积 $$-1.5 + 1.5 = 0$$），正是方程看不见的那部分。

**(3) 相邻帧差与 warp 误差。** 回到第 3.2 节的 $$8 \times 8$$ 画面，方块向右移动 1 个像素，真实光流在方块上是 $$(1, 0)$$。相邻帧差有 4 个像素各差 1，均方误差是 $$4 / 64 = 0.0625$$；按光流 warp 后，第 $$t$$ 帧每个方块像素 $$p$$ 都从第 $$t+1$$ 帧的 $$p + (1, 0)$$ 取到 1，背景像素取到 0，warp 误差是 **0**。这段视频完全没有闪烁，只是有运动。三个例子都在 `code/avatar/video_basics.py` 里用 `assert` 核对过。

## 4. 从图像模型扩展到视频

图像去噪网络里只有两类会让不同位置交换信息的层：卷积和注意力（归一化、MLP 都是逐位置的）。把图像网络扩展成视频网络，就是让这两类层也能沿时间交换信息。本节先讲卷积，再讲注意力，最后讲怎样初始化新加的时间层。

### 4.1 把 2D 卷积膨胀成 3D 卷积

最直接的扩展是把 $$k \times k$$ 的 2D 卷积核换成 $$k_t \times k \times k$$ 的 3D 卷积核（2D 卷积的回顾见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-卷积神经网络)）：每个输出位置同时看相邻 $$k_t$$ 帧里的 $$k \times k$$ 邻域。问题是新卷积核从哪里来。随机初始化会把预训练图像模型学到的东西全部丢掉。

I3D（Inflated 3D ConvNet，膨胀 3D 卷积网络）[[10]](#ref-10) 给出一个简单的“膨胀”（inflation）办法：把 2D 核沿时间复制 $$k_t$$ 份，再除以 $$k_t$$，即 $$w_{3D}(\delta, i, j) = w_{2D}(i, j) / k_t$$，其中 $$\delta$$ 是时间偏移。它保证在**静止视频**（每帧都等于同一张图 $$x_0$$）上，3D 卷积的输出和 2D 卷积逐帧的输出完全相同：

<span id="eq-7"></span>

$$
\begin{aligned}
y_{3D}(t, p)
&= \sum_{\delta} \sum_{(i, j)} w_{3D}(\delta, i, j)\; x(t + \delta,\; p + (i, j)) \\
&= \sum_{\delta} \sum_{(i, j)} \frac{w_{2D}(i, j)}{k_t}\; x_0(p + (i, j)) \qquad (\text{静止视频：} x(t+\delta) = x_0) \\
&= k_t \cdot \frac{1}{k_t} \sum_{(i, j)} w_{2D}(i, j)\; x_0(p + (i, j)) \qquad (\text{对 } \delta \text{ 求和的 } k_t \text{ 项都相同}) \\
&= y_{2D}(p).
\end{aligned} \tag{7}
$$

（时间方向用零填充时，首尾帧会少几项，式 (7) 只在内部帧严格成立。）膨胀初始化让 3D 网络从“图像网络在静止视频上的行为”出发，但它有两个缺点：一是参数量和计算量都变成 2D 的 $$k_t$$ 倍；二是空间和时间被绑在同一个核里，预训练权重被“摊薄”后要整体重新学。

### 4.2 (2+1)D 分解

R(2+1)D [[11]](#ref-11) 把一个 $$k_t \times k \times k$$ 的 3D 卷积拆成两步：先做一个 $$1 \times k \times k$$ 的空间卷积（每帧独立的 2D 卷积），再做一个 $$k_t \times 1 \times 1$$ 的时间卷积（每个空间位置独立的 1D 卷积）。Make-A-Video [[2]](#ref-2) 把同样的结构叫作伪 3D（pseudo-3D）卷积。VDM [[1]](#ref-1) 的做法更简单：只把 $$3 \times 3$$ 卷积换成只作用于空间的 $$1 \times 3 \times 3$$ 卷积，时间方向的信息交换完全交给时间注意力（第 4.4 节）。

<figure class="vb-fig">
<svg viewBox="0 0 760 215" role="img" aria-label="3D convolution versus (2+1)D convolution">
<defs><marker id="vbA2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#202124"/></marker></defs>
<text x="150" y="26" text-anchor="middle" class="b">3D 卷积（3×3×3）</text>
<rect x="128" y="50" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="148" y="50" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="168" y="50" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="128" y="70" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="148" y="70" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="168" y="70" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="128" y="90" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="148" y="90" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="168" y="90" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="114" y="64" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="134" y="64" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="154" y="64" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="114" y="84" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="134" y="84" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="154" y="84" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="114" y="104" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="134" y="104" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="154" y="104" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="100" y="78" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="120" y="78" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="140" y="78" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="100" y="98" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="120" y="98" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="140" y="98" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="100" y="118" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="120" y="118" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<rect x="140" y="118" width="20" height="20" fill="#efe8f6" stroke="#6a4c93" stroke-width="1"/>
<text x="196" y="66" class="sm">时间 3 层</text>
<text x="150" y="176" text-anchor="middle">一次同时混合 3 帧 × 3×3 邻域</text>
<text x="150" y="198" text-anchor="middle" class="sm">参数 27·C²，全部要从视频数据学</text>
<line x1="305" y1="20" x2="305" y2="205" stroke="#667085" stroke-dasharray="4 4"/>
<text x="545" y="26" text-anchor="middle" class="b">(2+1)D 卷积</text>
<rect x="375" y="68" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="395" y="68" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="415" y="68" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="375" y="88" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="395" y="88" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="415" y="88" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="375" y="108" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="395" y="108" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<rect x="415" y="108" width="20" height="20" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
<text x="405" y="150" text-anchor="middle" class="sm">空间 1×3×3</text>
<text x="405" y="58" text-anchor="middle" class="sm">逐帧 2D 卷积</text>
<path d="M450,98 L530,98" fill="none" stroke="#202124" stroke-width="1.5" marker-end="url(#vbA2)"/>
<rect x="545" y="88" width="20" height="20" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
<text x="555.0" y="102" text-anchor="middle" class="sm">0</text>
<rect x="565" y="88" width="20" height="20" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
<text x="575.0" y="102" text-anchor="middle" class="sm">I</text>
<rect x="585" y="88" width="20" height="20" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
<text x="595.0" y="102" text-anchor="middle" class="sm">0</text>
<text x="575" y="58" text-anchor="middle" class="sm">逐位置 1D 卷积</text>
<text x="575" y="132" text-anchor="middle" class="sm">时间 3×1×1</text>
<text x="575" y="150" text-anchor="middle" class="sm">初始化：中心为单位矩阵 I</text>
<text x="545" y="176" text-anchor="middle">先帧内 2D，再沿时间 1D</text>
<text x="545" y="198" text-anchor="middle" class="sm">参数 (9+3)·C²，空间部分沿用预训练 2D 权重</text>
</svg>
<figcaption>图 2：3D 卷积与 (2+1)D 卷积。左：3×3×3 的核一次混合相邻 3 帧的 3×3 邻域，参数全部要从视频数据学。右：先用 1×3×3 的空间卷积逐帧处理（权重可以直接取自预训练的 2D 卷积），再用 3×1×1 的时间卷积逐位置沿时间混合；时间卷积初始化时中心抽头是单位矩阵、两侧为 0，整体等于原来的 2D 卷积。</figcaption>
</figure>

设输入、输出通道都是 $$C$$，中间通道也取 $$C$$（R(2+1)D 原文会调整中间通道数，让总参数量和 3D 卷积相同；视频扩散里通常直接取 $$C$$），不计偏置时三种卷积的参数量是：

<span id="eq-8"></span>

$$
\begin{aligned}
P_{2D} &= k^2 C^2, \\
P_{3D} &= k_t k^2 C^2, \\
P_{(2+1)D} &= \underbrace{k^2 C^2}_{\text{空间，可复用 } P_{2D}} + \underbrace{k_t C^2}_{\text{时间，新增}} = (k^2 + k_t)\, C^2 .
\end{aligned} \tag{8}
$$

卷积的计算量是“每个输出位置的乘加次数 × 输出位置数”，每个输出位置的乘加次数正好等于参数量，所以 FLOPs（floating point operations，浮点运算次数）和参数量成同样的比例。$$k = k_t = 3$$ 时，3D 是 $$27C^2$$，(2+1)D 是 $$12C^2$$，后者只要前者的 $$12/27 \approx 44\%$$，而且其中 $$9C^2$$ 可以直接沿用预训练权重，真正要从视频里学的只有 $$3C^2$$。第 4.5 节用具体数字算一遍。

(2+1)D 的代价是表达能力：一个 3D 核可以表示“沿对角方向”的时空模式（例如一条斜向移动的边），(2+1)D 必须靠空间、时间两步组合，加上中间的非线性，才能近似。实践中这点损失通常被“能复用图像预训练”的好处抵消。

### 4.3 时间层从恒等映射开始

把时间层插进预训练图像模型时，最重要的一条经验是：**让新层在初始化时什么都不做**。常见的两种写法：

1. **恒等初始化**：时间卷积的中心抽头设为单位矩阵 $$I$$，其余抽头和偏置设为 0（图 2 右）。这时 $$y_t = I \cdot x_t = x_t$$，时间卷积原样输出。Make-A-Video [[2]](#ref-2) 就这样初始化时间卷积。
2. **残差加零初始化**：时间层写成残差形式（残差连接见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）$$y = x + g(x)$$，把 $$g$$ 的最后一个线性层（输出投影）的权重和偏置设为 0，于是 $$g(x) = 0$$、$$y = x$$。Make-A-Video 的时间注意力、AnimateDiff [[4]](#ref-4) 的运动模块都把输出投影零初始化；这和 [DiT 篇第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)的 adaLN-Zero、[ControlNet 篇](/deep-learning/controlnet/)的零卷积是同一个思路。

Video LDM（LDM 即 latent diffusion model，见 [LDM 篇](/deep-learning/latent-diffusion/)）[[5]](#ref-5) 用的是第三种等价思路：时间层的输出和空间层的输出按一个可学习的系数 $$\alpha$$ 混合，$$\alpha$$ 取到 1 时就只剩空间层，退回原图像模型。

为什么要这样做？因为这样一来，**训练第 0 步的视频模型，就是逐帧运行的预训练图像模型**。它一开始就能画出高质量的单帧（只是不会动、会闪），视频数据只需要教它“帧与帧怎样衔接”。如果随机初始化，时间层一开始就会把各帧的特征随机地搅在一起，相当于在每一层都注入噪声，预训练学到的画面知识被破坏，需要大量视频数据才能恢复；而视频数据恰恰是稀缺的（第 1.3 节）。

<details class="callout" markdown="1">
<summary>推导：输出投影全为零，梯度会不会也是零、导致学不动？</summary>

设时间注意力块写成 $$y = x + W_o\, o(x)$$，其中 $$o(x)$$ 是注意力的输出（拼接多头后的向量），$$W_o$$ 是输出投影，初始化为 0。对损失 $$L$$ 求梯度：

<span id="eq-9"></span>

$$
\begin{aligned}
\frac{\partial L}{\partial W_o} &= \frac{\partial L}{\partial y}\, o(x)^\top, \\
\frac{\partial L}{\partial o} &= W_o^\top \frac{\partial L}{\partial y} = 0 \qquad (W_o = 0), \\
\frac{\partial L}{\partial x} &= \frac{\partial L}{\partial y} + \Big(\frac{\partial o}{\partial x}\Big)^{\!\top} W_o^\top \frac{\partial L}{\partial y} = \frac{\partial L}{\partial y} .
\end{aligned} \tag{9}
$$

第一行：$$o(x)$$ 由随机初始化的 $$W_q, W_k, W_v$$ 算出，一般不为 0，所以 $$W_o$$ 的梯度不为 0，第一步更新后 $$W_o$$ 就离开了 0。第二行：在 $$W_o = 0$$ 的那一步，$$W_q, W_k, W_v$$ 收不到梯度；从第二步起 $$W_o \ne 0$$，它们也开始学习。第三行：梯度经残差连接原样传到前面的层，预训练部分的梯度和没有插入这个块时完全一样。所以零初始化只是让新支路“晚一步”开始学，不会卡死。更完整的讨论见 [ControlNet 篇第 4.4 节](/deep-learning/controlnet/#44-全零的权重为什么还能学)和 [LoRA 篇第 4.2 节](/deep-learning/lora/#42-初始化为什么-b--0)。

</details>

### 4.4 时空分解注意力与全 3D 注意力

注意力层的扩展有两种基本选择（注意力本身见 [Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）。设每帧有 $$S = HW$$ 个 token（U-Net 里是特征图的像素，DiT 里是 patch），共 $$T$$ 帧。

1. **时空分解注意力**（factorized space-time attention）：把一层注意力拆成两层。空间注意力把帧并进 batch，reshape 成 `(B·T, H·W, C)`，每个 token 只和**同一帧**的 $$S$$ 个 token 交互，这和图像模型里的自注意力（见 [Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）一模一样，可以直接用预训练权重；时间注意力把空间位置并进 batch，reshape 成 `(B·H·W, T, C)`，每个 token 只和**同一空间位置**的 $$T$$ 个 token 交互，这是新加的层。VDM [[1]](#ref-1)、Make-A-Video、AnimateDiff 都用这种结构，视频理解里的 TimeSformer [[12]](#ref-12) 把它叫作 divided space-time attention。
2. **全 3D 注意力**（full spatio-temporal attention）：把所有帧的所有 token 展平成一条长度为 $$N = THW$$ 的序列，reshape 成 `(B, T·H·W, C)`，每个 token 和其他所有 token 直接交互。Sora 类的视频 DiT（HunyuanVideo [[8]](#ref-8)、Wan [[9]](#ref-9)）用的是这种。

<figure class="vb-fig">
<svg viewBox="0 0 800 200" role="img" aria-label="spatial, temporal and full 3D attention patterns">
<text x="136.0" y="30" text-anchor="middle" class="b">空间注意力</text>
<rect x="20" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="33" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="46" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="59" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="20" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="33" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="46" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="59" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="20" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="33" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="46" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="59" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="20" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="33" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="46" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="59" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<text x="46.0" y="118" text-anchor="middle" class="sm">t=0</text>
<rect x="80" y="48" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="93" y="48" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="106" y="48" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="119" y="48" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="80" y="61" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="93" y="61" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="106" y="61" width="13" height="13" fill="#2f5d8a" stroke="#667085" stroke-width="0.8"/>
<rect x="119" y="61" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="80" y="74" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="93" y="74" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="106" y="74" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="119" y="74" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="80" y="87" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="93" y="87" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="106" y="87" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<rect x="119" y="87" width="13" height="13" fill="#e6eef6" stroke="#667085" stroke-width="0.8"/>
<text x="106.0" y="118" text-anchor="middle" class="sm">t=1</text>
<rect x="140" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="153" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="166" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="179" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="140" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="153" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="166" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="179" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="140" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="153" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="166" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="179" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="140" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="153" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="166" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="179" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<text x="166.0" y="118" text-anchor="middle" class="sm">t=2</text>
<rect x="200" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="213" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="226" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="239" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="200" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="213" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="226" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="239" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="200" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="213" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="226" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="239" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="200" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="213" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="226" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="239" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<text x="226.0" y="118" text-anchor="middle" class="sm">t=3</text>
<text x="136.0" y="142" text-anchor="middle" class="mono">(B·T, H·W, C)</text>
<text x="136.0" y="164" text-anchor="middle">每个 query 看本帧 HW 个</text>
<text x="136.0" y="186" text-anchor="middle" class="sm">O(T·(HW)²)</text>
<text x="400.0" y="30" text-anchor="middle" class="b">时间注意力</text>
<rect x="284" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="297" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="310" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="323" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="284" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="297" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="310" y="61" width="13" height="13" fill="#f8ece0" stroke="#667085" stroke-width="0.8"/>
<rect x="323" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="284" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="297" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="310" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="323" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="284" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="297" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="310" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="323" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<text x="310.0" y="118" text-anchor="middle" class="sm">t=0</text>
<rect x="344" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="357" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="370" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="383" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="344" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="357" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="370" y="61" width="13" height="13" fill="#b5651d" stroke="#667085" stroke-width="0.8"/>
<rect x="383" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="344" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="357" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="370" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="383" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="344" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="357" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="370" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="383" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<text x="370.0" y="118" text-anchor="middle" class="sm">t=1</text>
<rect x="404" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="417" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="430" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="443" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="404" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="417" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="430" y="61" width="13" height="13" fill="#f8ece0" stroke="#667085" stroke-width="0.8"/>
<rect x="443" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="404" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="417" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="430" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="443" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="404" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="417" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="430" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="443" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<text x="430.0" y="118" text-anchor="middle" class="sm">t=2</text>
<rect x="464" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="477" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="490" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="503" y="48" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="464" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="477" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="490" y="61" width="13" height="13" fill="#f8ece0" stroke="#667085" stroke-width="0.8"/>
<rect x="503" y="61" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="464" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="477" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="490" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="503" y="74" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="464" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="477" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="490" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<rect x="503" y="87" width="13" height="13" fill="#ffffff" stroke="#667085" stroke-width="0.8"/>
<text x="490.0" y="118" text-anchor="middle" class="sm">t=3</text>
<text x="400.0" y="142" text-anchor="middle" class="mono">(B·H·W, T, C)</text>
<text x="400.0" y="164" text-anchor="middle">每个 query 看同位置 T 个</text>
<text x="400.0" y="186" text-anchor="middle" class="sm">O(HW·T²)</text>
<text x="664.0" y="30" text-anchor="middle" class="b">全 3D 注意力</text>
<rect x="548" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="561" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="574" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="587" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="548" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="561" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="574" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="587" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="548" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="561" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="574" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="587" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="548" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="561" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="574" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="587" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<text x="574.0" y="118" text-anchor="middle" class="sm">t=0</text>
<rect x="608" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="621" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="634" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="647" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="608" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="621" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="634" y="61" width="13" height="13" fill="#3f7a4f" stroke="#667085" stroke-width="0.8"/>
<rect x="647" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="608" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="621" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="634" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="647" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="608" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="621" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="634" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="647" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<text x="634.0" y="118" text-anchor="middle" class="sm">t=1</text>
<rect x="668" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="681" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="694" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="707" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="668" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="681" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="694" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="707" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="668" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="681" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="694" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="707" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="668" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="681" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="694" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="707" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<text x="694.0" y="118" text-anchor="middle" class="sm">t=2</text>
<rect x="728" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="741" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="754" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="767" y="48" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="728" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="741" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="754" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="767" y="61" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="728" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="741" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="754" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="767" y="74" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="728" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="741" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="754" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<rect x="767" y="87" width="13" height="13" fill="#e5f1e7" stroke="#667085" stroke-width="0.8"/>
<text x="754.0" y="118" text-anchor="middle" class="sm">t=3</text>
<text x="664.0" y="142" text-anchor="middle" class="mono">(B, T·H·W, C)</text>
<text x="664.0" y="164" text-anchor="middle">每个 query 看全部 THW 个</text>
<text x="664.0" y="186" text-anchor="middle" class="sm">O((THW)²)</text>
</svg>
<figcaption>图 3：三种注意力的感受野。每个面板画了 4 帧，每帧 4×4 个 token；深色是 query（第 1 帧的一个位置），浅色是它在这一层里能直接看到的 key。空间注意力只看本帧，时间注意力只看同一位置的各帧，全 3D 注意力看所有帧的所有位置。</figcaption>
</figure>

自注意力的计算量和“序列长度的平方 × 序列条数”成正比（这里只看 $$QK^\top$$ 和乘 $$V$$ 两个矩阵乘，每一对 query-key 的代价都是 $$O(D)$$，下面略去公共因子 $$D$$）。三种注意力的 query-key 对数分别是：

<span id="eq-10"></span>

$$
\begin{aligned}
\text{全 3D：}&\quad 1 \text{ 条序列} \times (THW)^2 = T^2 (HW)^2, \\
\text{空间：}&\quad T \text{ 条序列} \times (HW)^2 = T\,(HW)^2, \\
\text{时间：}&\quad HW \text{ 条序列} \times T^2 = HW\,T^2, \\
\frac{\text{全 3D}}{\text{空间} + \text{时间}} &= \frac{T^2 (HW)^2}{T\,HW\,(HW + T)} = \frac{T\,HW}{HW + T} \;\approx\; T \quad (HW \gg T).
\end{aligned} \tag{10}
$$

也就是说，当每帧的 token 数远多于帧数时，分解注意力大约省下 $$T$$ 倍的注意力计算。代价在感受野（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-卷积神经网络)）：分解注意力里，空间层的一个 token 只能直接看到本帧的 $$HW$$ 个位置，时间层只能看到同一位置的 $$T$$ 个位置；空间层和时间层叠两层之后，信息虽然也能到达任意时空位置，但必须经过中转：第 $$t$$ 帧位置 $$p$$ 想了解第 $$t'$$ 帧位置 $$p'$$，要先由第 $$t'$$ 帧的空间层把 $$p'$$ 的信息汇总到 $$p$$，再由时间层沿 $$p$$ 传过来。物体大幅移动时（第 $$t$$ 帧在左边、第 $$t'$$ 帧在右边），这种间接的路径很难把“同一个物体”对应起来。全 3D 注意力则可以一步直接比较任意两个时空位置，这是大模型阶段改用全 3D 注意力的主要原因；能用得起，靠的是 3D VAE 先把 token 数压下来（第 6 节）和 FlashAttention 这类不显式存注意力矩阵的 kernel（见[高效推理第 4 节](/deep-learning/efficient-inference/#4-flashattention)）。

注意力本身不区分顺序，打乱输入顺序，输出跟着同样打乱。所以时间注意力必须加**时间位置编码**（位置编码见 [Transformer 篇第 3.2 节](/deep-learning/transformer-study/#32-数据预处理)），否则模型分不清哪一帧在前。U-Net 时代常用正余弦或相对位置编码，视频 DiT 普遍用 3D RoPE（rotary position embedding，旋转位置编码，一维 RoPE 见 [Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)），见[视频基础模型底座篇第 6 节](/deep-learning/video-dit-vae/#6-3d-roperope3d)。

### 4.5 手算一遍：参数量与注意力代价

**(1) 卷积。** 取 SD（Stable Diffusion）1.5 U-Net 第一层分辨率的通道数 $$C = 320$$，$$k = k_t = 3$$，按式 (8)：

| 卷积 | 参数量（不计偏置） | 其中需要从视频学的 |
|---|---|---|
| 2D，$$9C^2$$ | $$9 \times 320^2 = 921{,}600$$ | — |
| 3D，$$27C^2$$ | $$27 \times 320^2 = 2{,}764{,}800$$ | 全部（膨胀初始化也要整体微调） |
| (2+1)D，$$12C^2$$ | $$921{,}600 + 307{,}200 = 1{,}228{,}800$$ | 时间部分 $$3 \times 320^2 = 307{,}200$$ |

在 $$T = 16$$ 帧、$$64 \times 64$$ 的 latent 特征图上，输出位置数是 $$16 \times 64 \times 64 = 65{,}536$$，一次乘加记 2 FLOPs：3D 卷积是 $$2 \times 2{,}764{,}800 \times 65{,}536 \approx 3.62 \times 10^{11}$$ FLOPs，(2+1)D 是 $$2 \times 1{,}228{,}800 \times 65{,}536 \approx 1.61 \times 10^{11}$$ FLOPs，比值 $$27 / 12 = 2.25$$。

**(2) 注意力。** 取一个真实的视频 DiT 配置：480p（$$480 \times 832$$）、81 帧，经 $$4 \times 8 \times 8$$ 压缩的 3D VAE 得到 $$21 \times 60 \times 104$$ 的 latent，再用 $$1 \times 2 \times 2$$ 的 patch，得到 $$T = 21$$、$$HW = 30 \times 52 = 1560$$ 的 token 网格，$$N = 32{,}760$$（这正是 Wan 480p 的设置 [[9]](#ref-9)，推导见[视频基础模型底座篇第 1.2 节](/deep-learning/video-dit-vae/#12-手算token-数和注意力-flops)）。按式 (10)：

$$
\begin{aligned}
\text{全 3D：}&\quad 32{,}760^2 = 1{,}073{,}217{,}600 \approx 1.07 \times 10^{9}, \\
\text{空间：}&\quad 21 \times 1560^2 = 21 \times 2{,}433{,}600 = 51{,}105{,}600, \\
\text{时间：}&\quad 1560 \times 21^2 = 1560 \times 441 = 687{,}960, \\
\text{分解合计：}&\quad 51{,}105{,}600 + 687{,}960 = 51{,}793{,}560 \approx 5.18 \times 10^{7}, \\
\text{比值：}&\quad 1{,}073{,}217{,}600 / 51{,}793{,}560 \approx 20.7 .
\end{aligned}
$$

比值 20.7 和 $$T = 21$$ 非常接近，符合式 (10) 的近似。再乘上 $$4D$$（$$QK^\top$$ 和乘 $$V$$ 各 $$2N^2 D$$ FLOPs），取宽度 $$D = 1536$$：全 3D 注意力单层约 $$4 \times 1.07 \times 10^9 \times 1536 \approx 6.6 \times 10^{12}$$ FLOPs，分解注意力约 $$3.2 \times 10^{11}$$ FLOPs。还要注意，分解注意力里时间部分只占 $$687{,}960 / 51{,}793{,}560 \approx 1.3\%$$：时间注意力的序列很短，在计算上几乎是免费的，这也是早期视频模型普遍采用它的原因。

如果显式存储全 3D 的注意力矩阵，一个头就有 $$1.07 \times 10^9$$ 个元素，按 2 字节的半精度算约 2.1 GB，这就是为什么全 3D 注意力离不开 FlashAttention。

### 4.6 最小版本：零初始化的时间注意力块

下面是一个完整、可运行的时间注意力块，加上一个恒等初始化的 (2+1)D 卷积。代码在 `code/avatar/video_basics.py` 里，只依赖 PyTorch。

```python
import math
import torch
import torch.nn as nn


def sincos(n, dim):
    # 正余弦位置编码：第 t 行是第 t 帧的时间位置向量，shape (n, dim)
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2).float() / dim)
    pe = torch.zeros(n, dim)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


class TemporalAttention(nn.Module):
    """沿时间轴的自注意力：每个空间位置 (h, w) 只在自己的 T 帧之间交换信息。"""

    def __init__(self, C, heads=4, max_T=64):
        super().__init__()
        assert C % heads == 0
        self.h, self.dh = heads, C // heads
        self.norm = nn.LayerNorm(C)
        self.qkv = nn.Linear(C, 3 * C)
        self.proj = nn.Linear(C, C)
        # 输出投影全零：分支输出恒为 0，整个块在初始化时就是恒等映射
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        # 注意力本身对顺序不敏感，必须加时间位置编码才知道哪帧在前
        self.register_buffer("pos", sincos(max_T, C), persistent=False)

    def forward(self, x):                                  # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        # (B,C,T,H,W) -> (B,H,W,T,C) -> (B*H*W, T, C)：空间位置并进 batch，序列轴是时间
        s = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, C)
        a = self.norm(s) + self.pos[:T]                     # 位置编码只进注意力分支
        q, k, v = (self.qkv(a)
                   .reshape(B * H * W, T, 3, self.h, self.dh)
                   .permute(2, 0, 3, 1, 4))                 # 3 个 (B*H*W, h, T, dh)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)  # (B*H*W, h, T, T)
        o = att.softmax(dim=-1) @ v                         # (B*H*W, h, T, dh)
        o = o.transpose(1, 2).reshape(B * H * W, T, C)      # 拼回多头
        s = s + self.proj(o)                                # 残差：初始化时 proj(o) = 0
        # (B*H*W, T, C) -> (B,H,W,T,C) -> (B,C,T,H,W)
        return s.reshape(B, H, W, T, C).permute(0, 4, 3, 1, 2)


class Conv2Plus1D(nn.Module):
    """(2+1)D 卷积：先逐帧 2D 卷积（可直接用预训练权重），再逐位置 1D 时间卷积。"""

    def __init__(self, conv2d: nn.Conv2d, kt=3):
        super().__init__()
        self.spatial = conv2d
        C = conv2d.out_channels
        self.temporal = nn.Conv1d(C, C, kt, padding=kt // 2)
        # 时间卷积初始化为恒等：只有中心抽头是单位矩阵，其余抽头和偏置为 0
        with torch.no_grad():
            self.temporal.weight.zero_()
            self.temporal.weight[:, :, kt // 2] = torch.eye(C)
            self.temporal.bias.zero_()

    def forward(self, x):                                  # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        # 帧并进 batch，做普通 2D 卷积
        y = self.spatial(x.transpose(1, 2).reshape(B * T, C, H, W))
        C2, H2, W2 = y.shape[1:]
        # (B*T,C2,H2,W2) -> (B,H2,W2,C2,T) -> (B*H2*W2, C2, T)：空间位置并进 batch，沿时间做 1D 卷积
        y = y.reshape(B, T, C2, H2, W2).permute(0, 3, 4, 2, 1).reshape(B * H2 * W2, C2, T)
        y = self.temporal(y)
        return y.reshape(B, H2, W2, C2, T).permute(0, 3, 4, 1, 2)   # (B, C2, T, H2, W2)
```

两个 reshape 是这段代码的关键。时间注意力的 `permute(0, 3, 4, 2, 1)` 把 `(B, C, T, H, W)` 变成 `(B, H, W, T, C)`，再把前三维合并：每个空间位置成为 batch 里独立的一条长度为 $$T$$ 的序列，注意力只在这条序列内部计算，所以不同空间位置之间不会交换信息。空间注意力的 reshape 正好相反，把 `T` 并进 batch、把 `H·W` 作为序列轴。实际模型里两者交替出现：一个 block 先做空间注意力，再做时间注意力。

### 4.7 代码检查

```python
torch.manual_seed(0)
B, C, T, H, W = 2, 32, 8, 5, 6
x = torch.randn(B, C, T, H, W)

blk = TemporalAttention(C, heads=4)
y = blk(x)
assert y.shape == x.shape                                   # (1) shape 不变
assert torch.equal(y, x)                                    # (2) 初始化时逐元素严格恒等

with torch.no_grad():                                       # 随机化输出投影，模拟训练后的状态
    nn.init.normal_(blk.proj.weight, std=0.2)
x2 = x.clone()
x2[:, :, 3, 2, 4] += 1.0                                    # 只改第 3 帧、空间位置 (2, 4)
d = (blk(x2) - blk(x)).abs().sum(dim=(0, 1))                # 每个 (t, h, w) 的变化量，(T, H, W)
mask = torch.zeros(H, W, dtype=torch.bool)
mask[2, 4] = True
assert d[:, ~mask].max() == 0                               # (3) 其他空间位置完全不受影响
assert (d[:, mask].squeeze(-1) > 0).all()                   # (4) 同一位置的所有帧都被影响

conv = nn.Conv2d(C, C, 3, padding=1)
c21 = Conv2Plus1D(conv)
ref = conv(x.transpose(1, 2).reshape(B * T, C, H, W)).reshape(B, T, C, H, W).transpose(1, 2)
assert torch.allclose(c21(x), ref, atol=1e-6)               # (5) 恒等初始化时等于逐帧 2D 卷积
```

五条检查分别对应本节的结论：(1) 块的输入输出形状相同，可以插在任意两层之间；(2) 零初始化的输出投影让块在初始化时**逐元素严格**等于恒等映射（`torch.equal`，不是近似相等），插进预训练模型后第 0 步的输出不变；(3)(4) 改动一个时空位置，只有同一空间位置的各帧跟着变，其他空间位置的输出一个比特都不变，说明它只沿时间混合；(5) (2+1)D 卷积在恒等初始化时就是原来的 2D 卷积。脚本里还核对了式 (8) 的参数量和式 (7) 的膨胀性质（静止视频上内部帧的 3D 卷积输出等于 2D 卷积）。

## 5. 发展脉络

有了第 4 节的积木，就能看懂视频扩散这几年的主线。下面按时间顺序介绍几篇代表性工作，每篇只讲它在“图像 → 视频”这条路上新解决了什么。

<figure class="vb-fig">
<svg viewBox="0 0 780 230" role="img" aria-label="timeline of video diffusion models">
<line x1="20" y1="40" x2="760" y2="40" stroke="#667085" stroke-width="1.5"/>
<circle cx="80" cy="40" r="5" fill="#2f5d8a"/><circle cx="235" cy="40" r="5" fill="#2f5d8a"/><circle cx="390" cy="40" r="5" fill="#b5651d"/><circle cx="545" cy="40" r="5" fill="#b5651d"/><circle cx="700" cy="40" r="5" fill="#3f7a4f"/>
<text x="80" y="26" text-anchor="middle" class="sm">2022.04</text>
<text x="235" y="26" text-anchor="middle" class="sm">2022.09–10</text>
<text x="390" y="26" text-anchor="middle" class="sm">2023.07</text>
<text x="545" y="26" text-anchor="middle" class="sm">2023.11</text>
<text x="700" y="26" text-anchor="middle" class="sm">2024–2025</text>
<rect x="10" y="58" width="140" height="104" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
<text x="80" y="82" text-anchor="middle" class="b">VDM</text>
<text x="80" y="104" text-anchor="middle" class="sm">像素空间 3D U-Net</text>
<text x="80" y="122" text-anchor="middle" class="sm">时空分解注意力</text>
<text x="80" y="140" text-anchor="middle" class="sm">图像视频联合训练</text>
<rect x="165" y="58" width="140" height="104" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
<text x="235" y="82" text-anchor="middle" class="b">Make-A-Video</text>
<text x="235" y="100" text-anchor="middle" class="b">Imagen Video</text>
<text x="235" y="122" text-anchor="middle" class="sm">像素空间级联</text>
<text x="235" y="140" text-anchor="middle" class="sm">时间 / 空间超分</text>
<rect x="320" y="58" width="140" height="104" rx="8" fill="#f8ece0" stroke="#b5651d"/>
<text x="390" y="82" text-anchor="middle" class="b">AnimateDiff</text>
<text x="390" y="104" text-anchor="middle" class="sm">冻结的 SD U-Net</text>
<text x="390" y="122" text-anchor="middle" class="sm">插入运动模块</text>
<text x="390" y="140" text-anchor="middle" class="sm">复用社区图像模型</text>
<rect x="475" y="58" width="140" height="104" rx="8" fill="#f8ece0" stroke="#b5651d"/>
<text x="545" y="82" text-anchor="middle" class="b">SVD</text>
<text x="545" y="104" text-anchor="middle" class="sm">latent 视频扩散</text>
<text x="545" y="122" text-anchor="middle" class="sm">图生视频</text>
<text x="545" y="140" text-anchor="middle" class="sm">大规模数据筛选</text>
<rect x="630" y="58" width="140" height="104" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
<text x="700" y="82" text-anchor="middle" class="b">Sora、Wan 等</text>
<text x="700" y="104" text-anchor="middle" class="sm">因果 3D VAE</text>
<text x="700" y="122" text-anchor="middle" class="sm">DiT + 全 3D 注意力</text>
<text x="700" y="140" text-anchor="middle" class="sm">Flow Matching</text>
<rect x="120" y="186" width="14" height="14" rx="3" fill="#e6eef6" stroke="#2f5d8a"/>
<text x="140" y="198" class="sm">像素空间 U-Net</text>
<rect x="320" y="186" width="14" height="14" rx="3" fill="#f8ece0" stroke="#b5651d"/>
<text x="340" y="198" class="sm">latent 空间 U-Net（逐帧 2D VAE）</text>
<rect x="560" y="186" width="14" height="14" rx="3" fill="#e5f1e7" stroke="#3f7a4f"/>
<text x="580" y="198" class="sm">latent 空间 DiT</text>
</svg>
<figcaption>图 4：视频扩散的主线。颜色表示在哪个空间、用什么主干去噪：先是像素空间的 U-Net，然后是借用图像 VAE 的 latent U-Net，最后是带时间压缩的 3D VAE 加 DiT（Sora、HunyuanVideo、Wan 等）。</figcaption>
</figure>

### 5.1 VDM：3D U-Net 与图像视频联合训练

VDM（Video Diffusion Models）[[1]](#ref-1) 是第一个系统地把扩散模型用到视频上的工作。它的去噪网络是一个“分解的 3D U-Net”：把图像 U-Net 里的 2D 卷积换成只作用于空间的 $$1 \times 3 \times 3$$ 卷积，在每个空间注意力之后插入一个时间注意力（带相对位置编码），也就是第 4.4 节的时空分解注意力。扩散过程本身和图像 DDPM（denoising diffusion probabilistic model，见 [DDPM 篇](/deep-learning/ddpm-from-scratch/)）一样，只是作用对象变成整段视频。

它的另一个贡献是**图像与视频联合训练**：在每个视频 batch 后面接上一些独立的图像，当作“帧与帧不相关的视频”，对这些帧屏蔽时间注意力。这样网络的空间部分能从海量图像里学画面质量，时间部分从视频里学运动。这个思路后来几乎被所有视频模型继承。VDM 在像素空间生成低分辨率的短片段，更长、更大的视频要靠条件采样逐段扩展。

### 5.2 Make-A-Video 与 Imagen Video：级联与时空超分

2022 年秋天的两篇工作把分辨率和时长推了上去，用的都是**级联**（cascade）：先用一个基础模型生成低分辨率、低帧率的短视频，再用一串超分模型逐级放大。

- **Make-A-Video** [[2]](#ref-2) 在一个预训练的文生图模型上加入伪 3D 卷积和时间注意力（时间卷积恒等初始化，第 4.3 节），用无文字标注的视频学运动，因此不需要成对的“文字-视频”数据；后面接一个帧插值网络提高帧率，再接空间超分网络提高分辨率。
- **Imagen Video** [[3]](#ref-3) 把级联做得更彻底：一个基础视频模型后面接多个交替的时间超分（temporal super-resolution，在帧之间插帧）和空间超分（spatial super-resolution）模型，全部是视频扩散模型，最终输出 1280×768、24 fps 的视频。它也沿用了图像视频联合训练，并使用 v-prediction（见 [DDPM 篇第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)）。

级联的好处是每个模型只解决一个子问题，代价是推理要串行跑很多个模型，而且都在像素空间，算力开销很大。

### 5.3 AnimateDiff：给冻结的图像模型插运动模块

AnimateDiff [[4]](#ref-4) 换了一个角度：社区已经有大量基于 Stable Diffusion 的个性化模型（DreamBooth 模型、各种风格和人物 LoRA），能不能不重新训练它们就让它们动起来？它的做法是把 SD 1.5 U-Net **完全冻结**，在每个分辨率层插入一个**运动模块**（motion module），也就是一组时间注意力 Transformer 层（Transformer 见 [Transformer 篇](/deep-learning/transformer-study/)），输出投影零初始化；只在视频数据上训练运动模块。训练好的运动模块可以插到任何同源的个性化模型上。

这正是第 4.3、4.4 节的思路在工程上最纯粹的体现：空间层管“画什么”，时间层管“怎么动”，两者分开训练、自由组合。它和 LoRA 怎样配合，见 [LoRA 篇第 9.1 节](/deep-learning/lora/#91-animatediff让已有的图像-lora-直接动起来)。它的局限也来自这里：U-Net 和 VAE 都是逐帧的图像模型，运动幅度和时长有限，细节容易闪。

### 5.4 Stable Video Diffusion：latent 视频扩散与数据筛选

把扩散搬到 VAE 的 latent 空间（见 [LDM 篇](/deep-learning/latent-diffusion/)）能把算力降一个数量级。Video LDM [[5]](#ref-5) 先在预训练的 SD 里插入时间层，并在时间上微调 VAE 的解码器以减轻闪烁；SVD（Stable Video Diffusion）[[6]](#ref-6) 沿用这套结构并把规模做大，它的主要贡献有两点：

- **训练分三个阶段**：先在图像上预训练（直接用 SD 2.1），再在大规模、经过筛选的视频上预训练，最后在一小批高质量视频上微调。论文的实验表明，第二阶段的数据**质量**比数量更重要。
- **系统的数据筛选**：从原始视频里切出片段，用光流估计运动幅度去掉几乎静止的片段，用 OCR（optical character recognition，光学字符识别）去掉字幕多的片段，再按 CLIP（Contrastive Language–Image Pre-training，见 [ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）图文相似度和美学分数过滤。第 3 节的光流在这里成了一个数据清洗工具。

SVD 发布的主要是**图生视频**（image-to-video）模型：给定第一帧，生成后续的十几到二十几帧。它怎样把第一帧喂给网络，见第 6.4 节。

### 5.5 Sora 之后：3D VAE、DiT 与 Flow Matching

2024 年起，主流视频模型的结构收敛到一套新的组合，Sora 技术报告 [[7]](#ref-7) 描述了这个方向，HunyuanVideo [[8]](#ref-8)、Wan [[9]](#ref-9) 等开源模型给出了完整实现：

- **因果 3D VAE**：在空间压缩 8×8 的同时把时间也压缩 4 倍，token 数降到逐帧 VAE 的约四分之一，并从根本上减轻逐帧 VAE 带来的闪烁（第 6.1、6.2 节）。
- **DiT 主干加全 3D 注意力**：把 latent 切成时空 patch，送进 Transformer（见 [DiT 篇](/deep-learning/dit/)），每层都用第 4.4 节的全 3D 注意力，位置编码用 3D RoPE。
- **Flow Matching 训练目标**：用直线路径和速度预测代替 DDPM 的噪声预测（见 [Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）。

和前几代相比，这一代**不再强调复用图像 U-Net**：模型从头（或从同一架构的图像模型）训练，图像和视频混合训练，靠规模换质量。因果 3D VAE、3D patchify、3D RoPE 和视频 DiT block 的逐行实现，见[视频基础模型底座篇](/deep-learning/video-dit-vae/)。

### 5.6 对照表

| 工作 | 在哪个空间 | 主干与时间建模 | 新解决的问题 | 代价 |
|---|---|---|---|---|
| VDM | 像素 | 3D U-Net，时空分解注意力 | 扩散模型第一次系统地做视频；图像视频联合训练 | 分辨率低、片段短 |
| Make-A-Video | 像素 | 文生图模型 + 伪 3D 卷积 / 注意力，级联 | 不需要成对的文字-视频数据；恒等初始化复用图像模型 | 多模型串行，推理贵 |
| Imagen Video | 像素 | 视频 U-Net 级联，时间 / 空间超分 | 高分辨率、高帧率 | 多模型串行，算力开销极大 |
| AnimateDiff | latent（逐帧 2D VAE） | 冻结 SD + 运动模块 | 让社区的个性化图像模型直接动起来 | 运动幅度和时长有限，易闪 |
| SVD | latent（逐帧 2D VAE，解码器做时间微调） | SD U-Net + 时间层 | 规模化训练流程与数据筛选；高质量图生视频 | 时长短，仍是 U-Net 和分解结构 |
| Sora / HunyuanVideo / Wan | latent（因果 3D VAE） | DiT + 全 3D 注意力 + Flow Matching | 大运动、长时一致、可扩展 | 训练和推理算力都很大 |

## 6. 压缩与条件

### 6.1 逐帧图像 VAE 为什么会闪

AnimateDiff、Video LDM、SVD 都直接用 SD 的图像 VAE 逐帧编码和解码（VAE 的原理见 [LDM 篇第 5 节](/deep-learning/latent-diffusion/#5-第一阶段感知压缩的自编码器)）。这样做有两个问题。

第一是**闪烁**。图像 VAE 的解码器负责“脑补”高频细节（纹理、发丝），它在训练时只见过单张图，从没被要求“相邻两帧的细节要一致”。扩散模型生成的相邻两帧 latent 只要有一点点差别，解码器就可能补出两套不同的细节，播放时细节就在跳动。即使是真实视频，逐帧编码再解码，每帧的重建误差也是各自独立的。Video LDM 的应对办法是给解码器加时间层，在视频上微调它。

第二是**没有时间压缩**。逐帧 VAE 只在空间压缩 8×8，时间上一帧对应一个 latent 帧，相邻帧之间巨大的冗余（第 3.2 节）原封不动地留给了扩散模型。

### 6.2 带时间压缩的 3D VAE

3D VAE 用 3D 卷积（或 (2+1)D 卷积）同时在时间和空间上压缩，常见的配置是时间 4 倍、空间 8×8。还是取 480p、81 帧，patch 取 $$1 \times 2 \times 2$$：

| VAE | latent 帧数 | token 数 | 相对注意力代价（$$\propto N^2$$） |
|---|---|---|---|
| 逐帧 2D VAE，8×8 | 81 | $$81 \times 30 \times 52 = 126{,}360$$ | 14.9 |
| 3D VAE，4×8×8 | $$1 + 80/4 = 21$$ | $$21 \times 30 \times 52 = 32{,}760$$ | 1 |

token 数差 3.86 倍，全 3D 注意力的代价差约 15 倍。时间压缩让全 3D 注意力从“算不起”变成“算得起”。而且 3D VAE 的编码器一次看多帧，解码器一次输出多帧，相邻帧的细节由同一组 latent 生成，天然更一致。

latent 帧数写成 $$1 + 80/4$$ 而不是 $$81/4$$，是因为视频 VAE 普遍是**因果**的：第一帧单独编码成一个 latent 帧，之后每 4 帧压成 1 个，所以帧数要取 $$1 + 4k$$ 的形式。这样做的好处是第一帧的 latent 和一张图像的 latent 是同一种东西，图像和视频可以用同一个 VAE、同一个模型训练，因果卷积还能支持流式解码。细节见[视频基础模型底座篇第 3 节](/deep-learning/video-dit-vae/#3-因果-3d-卷积与帧缓存)和[第 4.1 节](/deep-learning/video-dit-vae/#41-为什么首帧单独成一个-latent-帧)。

### 6.3 文本条件

文生视频（text-to-video）和文生图的条件方式基本相同：文本编码器（CLIP 或 T5（Text-to-Text Transfer Transformer），见 [SD 篇第 3 节](/deep-learning/stable-diffusion/#3-文本编码tokenizer--clip)和[第 11.3 节](/deep-learning/stable-diffusion/#113-sd3-与-t5-文本编码器)）把提示词变成一串向量，去噪网络通过 cross-attention 读取（见 [SD 篇第 6.5 节](/deep-learning/stable-diffusion/#65-spatial-cross-attention把文本注入特征图)）。U-Net 时代，cross-attention 放在空间层里，每一帧的每个位置都去读同一串文本向量；视频 DiT 里，可以是单独的 cross-attention 层，也可以把文本 token 和视频 token 拼成一条序列做联合注意力（MMDiT（multimodal diffusion transformer）的做法，见 [DiT 篇第 9 节](/deep-learning/dit/#9-后续发展)）。推理时同样用 CFG（classifier-free guidance，无分类器引导，见 [DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）加强文本的作用。

视频特有的一点是：一句提示词要描述的不只是画面，还有**运动**（“镜头缓慢推近”“女孩转身”）。这要求训练数据的文字描述也写出运动，所以视频模型普遍用多模态大模型给训练视频重新写详细的描述。

### 6.4 图像条件：首帧怎么喂进去

图生视频要求输出的第一帧（或整段视频的外观）和给定图像一致。常见的注入方式有三种，往往组合使用。

(1) **沿通道拼接**：把条件图像编码成 latent $$z_c$$，沿时间复制 $$T'$$ 份，和带噪 latent 沿通道拼接后送进网络。SVD 就是这样做的 [[6]](#ref-6)。网络的第一层输入通道数因此翻倍，新增通道对应的权重零初始化，开始时等于原来的文生视频模型：

<span id="eq-11"></span>

$$
\begin{aligned}
\text{输入} &= \mathrm{concat}_{C}\big(z_\tau,\; \mathrm{repeat}_T(z_c)\big) \in \mathbb R^{B \times 2C_z \times T' \times h \times w}, \\
W_{\text{in}} &= \big[\, W_{\text{old}} \;\big|\; 0 \,\big] \quad\Longrightarrow\quad W_{\text{in}}\, \text{输入} = W_{\text{old}}\, z_\tau \ (\text{初始化时}).
\end{aligned} \tag{11}
$$

这和 [LDM 篇第 8.2 节](/deep-learning/latent-diffusion/#82-拼接空间对齐的条件)的“空间对齐条件用拼接”是同一个道理，只是多了一根时间轴。也有模型只在第一帧的位置放 $$z_c$$、其余帧补零，并额外拼一个 0/1 mask 通道告诉网络哪些帧是给定的。

(2) **沿时间拼接**：把干净的首帧 latent 当作序列里的第 0 帧，其余帧是带噪的 latent，首帧不加噪、不计损失。因果 3D VAE 的第一个 latent 帧恰好只编码第一帧（第 6.2 节），这种方式和它配合得很自然。

(3) **语义条件**：把条件图像的 CLIP 图像向量通过 cross-attention 送入（SVD 用它代替文本条件），提供“整体长什么样”的信息。

一个重要的训练技巧是**条件帧的噪声增强**（noise augmentation）：训练时给条件 latent 也加一点噪声，并把噪声强度作为额外条件告诉网络。原因有二：一是训练时的条件帧来自真实视频，推理时的输入图像可能来自别的分布（比如另一个生成模型的输出），加噪让网络不过度依赖条件帧的每一个像素；二是条件太“干净”时，网络倾向于直接复制首帧，生成的视频动得很少。SVD 的推理接口里这个强度是可调的，调大时视频和输入图像的相似度降低、运动变多。

### 6.5 相机与运动控制

除了文本和首帧，视频还有一类图像没有的条件：**怎么动**。常见的几种控制方式：

- **运动强度**：SVD 把帧率和一个表示运动幅度的数值（由光流统计得到）作为条件，推理时调节它就能让视频动得多或少。
- **相机轨迹**：把每一帧的相机内外参（见[三维基础篇](/deep-learning/3d-basics/)）编码成逐像素的射线表示（例如 Plücker 坐标），通过一个类似 ControlNet 的支路注入，例如 CameraCtrl。
- **轨迹和拖拽**：用户画出某个物体的运动轨迹，网络按轨迹生成运动。

这些控制方式的共同点是把“运动”变成和画面对齐的条件张量，再借用 [ControlNet](/deep-learning/controlnet/) 式的零初始化支路或拼接注入。数字人里用音频驱动口型和动作，也是同一类问题，见本组后面的文章。

## 7. 评测

### 7.1 FVD

FVD（Fréchet video distance，Fréchet 视频距离）[[16]](#ref-16) 是 FID（Fréchet Inception distance）在视频上的直接推广：公式完全相同，只是把逐图的 Inception 特征换成逐段视频的 I3D 特征。I3D 是第 4.1 节提到的膨胀 3D 卷积网络，在 Kinetics 动作识别数据集上训练，输入一段视频（常用 16 帧），输出一个特征向量。对真实视频和生成视频各抽取一批特征，各拟合一个高斯 $$\mathcal N(\mu_r, \Sigma_r)$$、$$\mathcal N(\mu_g, \Sigma_g)$$，计算

<span id="eq-12"></span>

$$
\mathrm{FVD} = \lVert \mu_g - \mu_r \rVert^2 + \operatorname{Tr}\!\Big(\Sigma_g + \Sigma_r - 2\,(\Sigma_g \Sigma_r)^{1/2}\Big). \tag{12}
$$

两项的含义、矩阵平方根的计算和样本数带来的偏差，都和 FID 一样，见[评测指标篇第 5.1 节](/deep-learning/metrics/#51-定义)和[第 5.3 节](/deep-learning/metrics/#53-样本数带来的偏差)。FVD 越低越好。和 FID 一样，不同论文的 FVD 常因视频分辨率、帧数、采样帧率、样本数和实现不同而不可直接比较，看数字时要先确认这些设置。

### 7.2 FVD 的弱点

FVD 的初衷是同时衡量画质和运动，但后续的分析 [[17]](#ref-17) 发现它有明显的**内容偏置**（content bias）：它对单帧画质的变化很敏感，对时间上的问题（运动不自然、物体时隐时现、时间顺序错乱）却不太敏感。一个直观的原因是 I3D 为动作分类而训练，而很多动作只看场景和物体的外观就能猜出来（看到泳池就猜“游泳”），所以它的特征主要编码外观。这篇工作建议改用自监督视频模型的特征来计算同样的距离，以减轻这种偏置。

另一个弱点是长度：I3D 一次只看十几帧，FVD 看不到长视频里几秒之后才出现的身份漂移。所以 FVD 适合作为一个总体指标，但必须配合专门的时间一致性指标和人工评估。

### 7.3 时间一致性指标

两种最常用的时间一致性度量，都直接对应前面的概念。

(1) **相邻帧特征相似度**：用 CLIP 或 DINO（self-distillation with no labels）的图像编码器（见 [ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)和[第 6.3 节](/deep-learning/vit-clip/#63-dino没有标签的自蒸馏)）提取每帧的特征 $$e_t$$，求相邻帧的平均余弦相似度（余弦相似度见[数学基础第 12.1 节](/deep-learning/math-foundation/#121-形状点积与余弦相似度)）：

<span id="eq-13"></span>

$$
\mathrm{TC} = \frac{1}{T-1} \sum_{t=0}^{T-2} \frac{e_t \cdot e_{t+1}}{\lVert e_t \rVert\, \lVert e_{t+1} \rVert}. \tag{13}
$$

TC（temporal consistency）衡量的是语义层面的一致：主体是不是同一个人、场景有没有突变。

(2) **warp 误差**：用 RAFT 等方法估计生成视频自身的光流，按式 (6) 计算。它衡量的是像素层面的一致：纹理有没有闪。

两者都有一个共同的漏洞：**一段完全静止的视频得分最好**。所以它们必须和“运动幅度”指标（例如生成视频光流的平均大小）一起看，否则会奖励不动的视频。

### 7.4 VBench

VBench [[18]](#ref-18) 把“视频好不好”拆成 16 个维度分别打分，大致分两组：视频质量（主体一致性、背景一致性、时间闪烁、运动平滑度、运动幅度、美学质量、成像质量等）和与条件的一致性（物体类别、多物体、人物动作、颜色、空间关系、场景、风格等）。每个维度用专门的模型和提示词集合来测，例如主体一致性用 DINO 特征的跨帧相似度，运动幅度用 RAFT 光流。它的价值在于把一个总分拆成可诊断的多个分数，便于看出模型具体在哪方面弱。

## 8. 实验：闪烁从哪里来

这一节用一个几秒钟的 CPU 小实验，把第 3 节的 warp 误差和第 4 节“帧之间要通信”的结论串起来。它只是一个示意，不是对任何生成模型的评测。

### 8.1 设置

合成一段 32 帧、$$64 \times 64$$ 的灰度视频：背景是静止的平滑图案，上面有一个 $$24 \times 24$$、带棋盘纹理的方块，每帧向右移动 1 个像素。因为视频是合成的，真实光流精确已知：方块上是 $$(1, 0)$$，背景上是 $$(0, 0)$$，被方块盖住的背景像素由 mask $$M$$ 排除。

逐帧独立生成时，每帧的细节是各自独立采样的。这里用“在干净视频上叠加噪声”来模拟这种细节的随机性：每帧叠加一份标准差 $$\sigma = 0.1$$ 的高斯噪声 $$n_t$$，比较三种噪声在时间上的关系：

1. **独立**：每帧的噪声互相独立，对应逐帧独立生成。
2. **屏幕空间相关**：噪声按 AR(1)（一阶自回归）过程在**同一像素位置**上随时间相关；
3. **沿光流相关**：先把上一帧的噪声按真实光流**搬到**新位置（噪声“粘”在物体上跟着走），再做同样的 AR(1) 更新；方块移走后新露出的背景没有历史，补一份新噪声。

后两种的更新公式是（$$\mathcal W_{\text{fwd}}$$ 表示按光流把上一帧搬到当前帧，屏幕空间相关时取恒等）：

<span id="eq-14"></span>

$$
n_t = \rho\, \mathcal W_{\text{fwd}}(n_{t-1}) + \sqrt{1 - \rho^2}\; \sigma\, \eta_t, \qquad \eta_t \sim \mathcal N(0, I). \tag{14}
$$

系数 $$\sqrt{1-\rho^2}$$ 保证每一帧噪声的方差都是 $$\sigma^2$$（$$\rho^2 \sigma^2 + (1 - \rho^2)\sigma^2 = \sigma^2$$），三种设置的**单帧**画质完全一样，差别只在帧与帧之间。度量用式 (6) 的 warp 误差，同时也报告不做 warp 的相邻帧均方差。代码在 `code/avatar/video_basics.py`。

### 8.2 结果

<figure class="vb-fig">
<img src="{{ '/assets/video-diffusion-basics/flicker_experiment.png' | relative_url }}" alt="Flicker experiment on a synthetic moving square: kymographs and flow-warped error versus noise correlation">
<figcaption>图 5：合成运动方块上的闪烁实验（由 <code>code/avatar/video_basics.py</code> 绘制）。上：三种噪声的时空切片（取穿过方块的一行像素，横轴是 x，纵轴是帧号），方块的运动是一条斜带；独立噪声是满屏的雪花，屏幕空间相关的噪声形成竖直的条纹（噪声停在屏幕上不动，方块从它下面滑过），沿光流相关的噪声形成和斜带平行的条纹（噪声跟着方块走）。左下：warp 误差随相关系数 ρ 的变化，虚线是理论值。右下：不做 warp 的相邻帧均方差和 warp 误差的对比，ρ 取 0.9。</figcaption>
</figure>

左下图里，沿光流相关的噪声的 warp 误差精确地落在 $$2\sigma^2(1-\rho)$$ 这条线上，$$\rho = 1$$ 时降到 0；屏幕空间相关的噪声在 $$\rho = 1$$ 时也只降到约 0.0029，降不到 0。原因在下面的推导里：方块在动，而噪声停在原地，对方块上的像素来说，相邻帧的噪声来自两个不同的位置，互不相关。

<details class="callout" markdown="1">
<summary>推导：两种相关噪声的 warp 误差分别是多少？</summary>

干净视频的 warp 误差是 0（第 3.6 节的例子 (3)），所以 warp 误差全部来自噪声：在有效像素 $$p$$ 上，误差是 $$n_t(p) - n_{t+1}(p + \mathbf f(p))$$ 的平方。两份噪声的方差都是 $$\sigma^2$$，设它们的协方差为 $$c$$：

<span id="eq-15"></span>

$$
\begin{aligned}
\mathbb E\big[(n_t(p) - n_{t+1}(p'))^2\big]
&= \mathbb E[n_t(p)^2] + \mathbb E[n_{t+1}(p')^2] - 2\,\mathbb E[n_t(p)\, n_{t+1}(p')] \\
&= \sigma^2 + \sigma^2 - 2c = 2\sigma^2 - 2c, \qquad p' = p + \mathbf f(p).
\end{aligned} \tag{15}
$$

**沿光流相关**：按式 (14)，$$n_{t+1}(p') = \rho\, n_t(p) + \sqrt{1-\rho^2}\,\sigma\,\eta$$，其中 $$\eta$$ 与 $$n_t$$ 独立，所以 $$c = \rho\sigma^2$$，误差 $$= 2\sigma^2(1 - \rho)$$，背景和方块上都一样。

**屏幕空间相关**：背景上 $$\mathbf f = 0$$，$$p' = p$$，同样得到 $$2\sigma^2(1-\rho)$$；方块上 $$p' = p + (1, 0)$$ 是另一个像素，而 $$n_{t+1}(p') = \rho\, n_t(p') + \dots$$ 只和 $$n_t(p')$$ 相关，和 $$n_t(p)$$ 无关，$$c = 0$$，误差 $$= 2\sigma^2$$，与 $$\rho$$ 无关。设有效像素中方块占比为 $$a$$，总误差是

$$
E_{\text{screen}} = (1 - a)\cdot 2\sigma^2(1 - \rho) + a \cdot 2\sigma^2 .
$$

本实验里 $$a = 0.141$$，$$2\sigma^2 = 0.02$$。$$\rho = 1$$ 时理论值 $$0.141 \times 0.02 = 0.00282$$，实测 0.00289；$$\rho = 0.9$$ 时理论值 $$0.859 \times 0.002 + 0.00282 = 0.00454$$，实测 0.00450。

</details>

右下图说明了第 3.5 节的一个结论：**相邻帧差会把运动误当成闪烁**。干净视频没有任何闪烁，但因为方块在动，相邻帧均方差已经有 0.0038；$$\rho = 0.9$$ 时，沿光流相关的噪声相邻帧差（0.0082）反而比屏幕空间相关的（0.0058）更大，因为噪声跟着方块走，在原位置上看它是变化的；可它的 warp 误差（0.0020）明显更小（屏幕空间相关是 0.0045）。只有先按光流扣掉运动，度量才反映真正的闪烁。独立噪声的 warp 误差是 0.0199，和理论值 $$2\sigma^2 = 0.02$$ 一致，约是 $$\rho = 0.9$$ 沿光流相关时的 10 倍。

### 8.3 这个实验说明什么、不说明什么

它说明的是：要消除闪烁，帧与帧之间的随机性必须**沿着运动轨迹**相关，只在屏幕的同一位置上相关是不够的，运动的物体上照样闪。这正是视频模型需要时间层（并且最好是能跨位置对应的全 3D 注意力）的原因：网络必须知道“上一帧的这块纹理现在跑到哪里了”，才能让它的细节保持一致。也有工作直接从噪声入手，例如 PYoCo [[19]](#ref-19) 让各帧的初始噪声共享一部分分量，这对应实验里的屏幕空间相关；按光流 warp 噪声的做法则对应第三种设置。

它不说明的是：真实的视频扩散模型并不是“干净视频加噪声”，细节的一致性是去噪网络在多步采样中逐渐建立的，不能用一个 $$\rho$$ 来概括；实验里的光流是已知的，真实视频里的光流需要估计，估计误差本身也会进入 warp 误差。

## 9. 总结

| 问题 | 图像扩散的做法 | 视频扩散的做法 | 关键原因 |
|---|---|---|---|
| 数据形状 | `(B, C, H, W)` | `(B, C, T, H, W)` | 多一根时间轴，相邻帧高度冗余 |
| 卷积 | 2D | 膨胀 3D，或 (2+1)D：空间 2D + 时间 1D | (2+1)D 复用预训练权重，计算约为 3D 的 44%（3×3×3） |
| 注意力 | 帧内自注意力 | 时空分解（空间 + 时间）或全 3D | 分解省约 $$T$$ 倍；全 3D 能直接对应大运动 |
| 新层初始化 | — | 恒等或零初始化 | 第 0 步等于预训练图像模型，只需学运动 |
| 压缩 | 2D VAE，8×8 | 因果 3D VAE，4×8×8 | token 少约 4 倍、注意力少约 15 倍，细节更一致 |
| 条件 | 文本 cross-attention | 文本 + 首帧（通道 / 时间拼接，噪声增强）+ 相机 / 运动 | 视频要控制“怎么动” |
| 评测 | FID | FVD + 时间一致性 + VBench | FVD 偏重单帧画质，一致性指标要配合运动幅度看 |

视频扩散没有改扩散的数学，改的是数据的形状和去噪网络的结构。整条发展线可以概括为三个问题的逐步解决：怎样让帧与帧通信（时间卷积、时间注意力，再到全 3D 注意力）；怎样不浪费图像模型已经学到的东西（膨胀、(2+1)D、恒等和零初始化、图像视频联合训练）；怎样让计算跟得上（级联、latent 空间、时间压缩的 3D VAE）。第 8 节的小实验则从反面说明了“通信”的本质：一致性必须沿着运动轨迹建立。

## 10. 自检

1. 视频张量 `(B, C, T, H, W)` 和 `(B, T, C, H, W)` 有什么区别？PyTorch 的 `Conv3d` 默认要哪一种？
2. 光流约束方程 $$I_x u + I_y v + I_t = 0$$ 是怎么来的？推导用了哪两个假设？
3. 什么是孔径问题？一个像素能确定光流的哪一部分？Lucas–Kanade 用什么额外假设解决它？
4. 为什么度量闪烁要用 warp 误差而不是相邻帧差？warp 误差里的 mask $$M$$ 排除的是什么像素？
5. I3D 的膨胀初始化为什么要除以 $$k_t$$？
6. $$C = 320$$、$$3 \times 3 \times 3$$ 时，3D 卷积和 (2+1)D 卷积的参数量各是多少？(2+1)D 里有多少需要从视频学？
7. 时间注意力把 `(B, C, T, H, W)` reshape 成什么？为什么这样它就只沿时间混合？
8. 在 $$T = 21$$、$$HW = 1560$$ 的 token 网格上，全 3D 注意力和分解注意力的计算量大约差多少倍？为什么接近 $$T$$？
9. 时间层的输出投影零初始化以后，第一步训练时哪些参数有梯度、哪些没有？为什么不会卡死？
10. 时间注意力为什么必须加时间位置编码？
11. 逐帧图像 VAE 为什么会让视频闪烁？3D VAE 把 81 帧压成多少个 latent 帧，为什么是 $$1 + 4k$$？
12. 图生视频里，条件帧的噪声增强起什么作用？
13. FVD 和 FID 的公式有什么不同？FVD 的内容偏置指什么？
14. 相邻帧 CLIP 相似度和 warp 误差有什么共同的漏洞？怎样弥补？
15. 第 8 节实验里，为什么屏幕空间相关的噪声在 $$\rho = 1$$ 时 warp 误差仍不为 0？

<details markdown="1">
<summary>参考答案</summary>

1. 两者只是维度顺序不同，差一次 `transpose(1, 2)`。PyTorch 的 `Conv3d` 要 `(B, C, T, H, W)`，即通道在时间前面。
2. 从亮度恒定假设 $$I(x+u, y+v, t+1) = I(x, y, t)$$ 出发，对左边做一阶泰勒展开得到 $$I + I_x u + I_y v + I_t$$，两边消去 $$I$$。两个假设是亮度恒定和小位移（泰勒展开只在局部成立）。
3. 一个像素只给一个方程，却有 $$u, v$$ 两个未知数；只能确定沿梯度方向的法向光流 $$\mathbf f_n = -I_t \nabla I / \lVert \nabla I \rVert^2$$，沿等亮度线的分量看不见。Lucas–Kanade 假设一个小窗口里光流相同，用最小二乘求解，要求窗口里梯度方向足够多样。
4. 物体正常运动也会让相邻帧差变大，相邻帧差把运动和闪烁混在一起；warp 先按光流扣掉运动，剩下的才是运动解释不了的变化。$$M$$ 排除的是在下一帧被遮挡、不再可见的像素。
5. 复制 $$k_t$$ 份后，在静止视频上对时间偏移求和会得到 $$k_t$$ 个相同的项，除以 $$k_t$$ 才能让输出和 2D 卷积相同（式 (7)）。
6. 3D：$$27 \times 320^2 = 2{,}764{,}800$$；(2+1)D：$$12 \times 320^2 = 1{,}228{,}800$$，其中空间部分 $$921{,}600$$ 可复用预训练权重，只有时间部分 $$307{,}200$$ 需要从视频学。
7. reshape 成 `(B·H·W, T, C)`：每个空间位置成为 batch 里一条独立的长度为 $$T$$ 的序列，注意力只在序列内部计算，不同空间位置之间不交换信息。
8. 约 20.7 倍。比值是 $$THW / (HW + T)$$，当 $$HW = 1560 \gg T = 21$$ 时分母近似 $$HW$$，比值近似 $$T$$。
9. 输出投影 $$W_o$$ 的梯度是 $$\frac{\partial L}{\partial y} o^\top$$，不为 0；$$W_q, W_k, W_v$$ 的梯度要经过 $$W_o$$，第一步为 0。第一步更新后 $$W_o \ne 0$$，它们也开始有梯度，所以只是晚一步，不会卡死；残差路径的梯度不受影响。
10. 注意力对输入顺序是置换等变的，没有位置编码时，模型分不清哪一帧在前，无法区分正放和倒放。
11. 图像 VAE 的解码器只见过单张图，相邻两帧 latent 的微小差别会被解码成不同的高频细节，而且它不在时间上压缩。因果 3D VAE 把 81 帧压成 $$1 + 80/4 = 21$$ 个 latent 帧；第一帧单独编码成一个 latent 帧，之后每 4 帧一个，所以帧数取 $$1 + 4k$$。
12. 让网络不过度依赖条件帧的每个像素，从而对推理时分布不同的输入图像更鲁棒；同时减轻直接复制首帧、视频几乎不动的倾向。噪声强度越大，运动越多，和输入图像的相似度越低。
13. 公式相同，都是两个高斯之间的 Fréchet 距离；FVD 用 I3D 的视频特征代替 Inception 的图像特征。内容偏置指 FVD 对单帧画质敏感、对运动和时间一致性的问题不敏感。
14. 完全静止的视频得分最好。要和运动幅度指标（例如光流的平均大小）一起看。
15. 屏幕空间相关的噪声停在原地，方块却在移动；对方块上的像素，warp 比较的是两个不同位置的噪声，它们互不相关，误差是 $$2\sigma^2$$，与 $$\rho$$ 无关。按方块占有效像素的比例 0.141 加权，得到约 0.0028。

</details>

## 11. 要点回顾

- 视频是 `(B, C, T, H, W)` 的张量，相邻帧高度冗余；视频生成的核心难点是帧间一致，而不是单帧画质。
- 逐帧独立生成时帧与帧之间没有通信，结果是闪烁、身份漂移和不会动。
- 光流约束方程 $$I_x u + I_y v + I_t = 0$$ 来自亮度恒定假设加一阶泰勒展开；一个像素只能确定法向光流（孔径问题）。
- warp 误差先按光流扣掉运动再比较相邻帧，才能把闪烁和正常运动区分开。
- 2D 卷积可以膨胀成 3D 卷积（复制后除以 $$k_t$$），也可以分解成 (2+1)D；后者复用预训练的空间权重，3×3×3 时计算约为 3D 的 44%。
- 时空分解注意力把空间位置或帧并进 batch，比全 3D 注意力省约 $$T$$ 倍；全 3D 注意力能一步对应大运动，靠 3D VAE 和 FlashAttention 才算得起。
- 新加的时间层要用恒等或零初始化，使第 0 步的视频模型等于逐帧运行的预训练图像模型。
- 主线是 VDM（分解 3D U-Net、联合训练）→ Make-A-Video / Imagen Video（级联超分）→ AnimateDiff（冻结 SD 加运动模块）→ SVD（latent 视频扩散、数据筛选）→ 因果 3D VAE + DiT + Flow Matching。
- 因果 3D VAE 在时间上压缩 4 倍，帧数取 $$1 + 4k$$；图生视频常把首帧 latent 沿通道或时间拼接，并对它做噪声增强。
- FVD 是用 I3D 特征算的 FID，偏重单帧画质；时间一致性指标要和运动幅度一起看。
- 易错点：本文 $$T$$ 是帧数，不是扩散步数；相邻帧差不等于闪烁；时间注意力不加位置编码就分不清帧序；静止视频会在一致性指标上拿满分。
