---
date: 2026-11-26 19:47:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Diffusion, LDM, CLIP, Transformer, Stable Diffusion]
keywords: >-
  Stable Diffusion 1.x, latent diffusion, CLIP tokenizer, CLIP text encoder, VAE, scaling factor, U-Net, cross-attention, TimeResBlock, DownBlock, UpBlock, scheduler, classifier-free guidance, training, inference, negative prompt, img2img, SDEdit, inpainting, textual inversion, SD 2.x, SDXL, SD3, T5, PyTorch.
summary: >-
  按数据流拆开经典 Stable Diffusion 1.x 的每个模块：Tokenizer + CLIP 文本编码、VAE 与 scaling factor、噪声调度与 scheduler、带时间编码和 cross-attention 的 U-Net（ResBlock、Down/Mid/UpBlock、完整网络），以及训练一步和带 CFG 的推理全流程；再讲负向提示、图生图、局部重绘、Textual Inversion 这些常用推理操作，和 SD 2.x、SDXL、SD3（含 T5 文本编码器）各改了什么。每个模块给出 tensor shape、可运行的 PyTorch 代码和易错点，并配有手绘的模块流程图。
layout: note
title: "Stable Diffusion 拆解：从 prompt 到图像的每个模块"
description: "Classic Stable Diffusion 1.x module by module: CLIP text encoding, VAE latents, scheduler, the conditional U-Net with cross-attention, training, CFG inference, common operations (negative prompt, img2img, inpainting, textual inversion) and what SD 2.x, SDXL and SD3 changed, with shapes, code and diagrams."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;fill:#475467}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.sd-img{margin:1.2em 0;text-align:center}
.sd-img img{max-width:100%;height:auto;border:1px solid #eaecf0;border-radius:6px}
.sd-img figcaption{color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Stable Diffusion 拆解：从 prompt 到图像的每个模块

上一篇 [LDM](/deep-learning/latent-diffusion/) 讲了“先用自编码器（见[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)）压缩图像，再在 latent 里做扩散”的框架，Stable Diffusion 就是它在大规模图文数据上的放大版。扩散模型本身（怎么加噪、怎么训练一个预测噪声的网络、怎么一步步或跳步采样）是前置知识，见 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/) 和 [DDIM](/deep-learning/ddim/)。Stable Diffusion 并没有改这套数学，它是在外面加了几样东西：

- **训练目标**：和 DDPM 完全相同，预测噪声的 MSE；
- **在 latent 空间里扩散**：先用 VAE（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）把图像压缩成小得多的 latent，在 latent 上加噪、去噪（见 [LDM 篇](/deep-learning/latent-diffusion/)）；
- **文本条件**：用 CLIP（见[ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）文本编码器把 prompt 变成一串向量；
- **cross-attention**：在 U-Net 里让图像特征去“读”这串文本向量；
- **CFG**（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）：推理时用 classifier-free guidance 加强文本的作用。

这一篇按数据流把这些模块逐个拆开，目标是**看懂一个 prompt 是怎么一步步变成一张图的，每一步的 tensor 是什么 shape，以及每个模块的核心代码怎么写**。以经典的 **Stable Diffusion 1.x（1.4 / 1.5）** 为准，生成 $$512 \times 512$$ 的图；负向提示、图生图、局部重绘这些常用操作放在第 10 节，SD 2.x、SDXL、SD3 的改动集中在第 11 节。

## 参考资料

本文主要参考 Latent Diffusion 论文 [1]（SD 就是它在大规模图文数据上的版本）和官方仓库 [2]；直观的图解推荐 [5]。第 10 节的推理操作参考 [7]–[9]，第 11 节的后续版本参考 [10]–[13]。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022. [arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752)。VAE latent、cross-attention 条件和整体结构都来自这篇，详见 [LDM 篇](/deep-learning/latent-diffusion/)。
- <a id="ref-2"></a>**[2] 官方仓库**：CompVis/stable-diffusion [github.com/CompVis/stable-diffusion](https://github.com/CompVis/stable-diffusion)。SD 1.x 的原始代码和配置（`v1-inference.yaml` 里有 U-Net 的全部超参数）。
- <a id="ref-3"></a>**[3] Diffusers 文档**：Hugging Face Diffusers [huggingface.co/docs/diffusers/en/index](https://huggingface.co/docs/diffusers/en/index)。第 7～9 节的 `UNet2DConditionModel`、scheduler 和 pipeline 用法。
- <a id="ref-4"></a>**[4] CLIP**：Radford et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. [arxiv.org/abs/2103.00020](https://arxiv.org/abs/2103.00020)。[第 3 节](#3-文本编码tokenizer--clip)的文本编码器。
- <a id="ref-5"></a>**[5] 图解博客（适合最先看）**：Jay Alammar. *The Illustrated Stable Diffusion*. [jalammar.github.io/illustrated-stable-diffusion/](https://jalammar.github.io/illustrated-stable-diffusion/)。把数据流画得很清楚，适合先看一遍建立整体印象。
- <a id="ref-6"></a>**[6] CFG**：Ho, Salimans. *Classifier-Free Diffusion Guidance*. 2022. [arxiv.org/abs/2207.12598](https://arxiv.org/abs/2207.12598)。[第 9 节](#9-推理全流程与-cfg)推理时的引导。
- <a id="ref-7"></a>**[7] SDEdit**：Meng et al. *SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations*. ICLR 2022. [arxiv.org/abs/2108.01073](https://arxiv.org/abs/2108.01073)。[第 10.2 节](#102-图生图img2img)图生图“加噪到中间一步再去噪”的做法，以及真实感和忠实度的权衡。
- <a id="ref-8"></a>**[8] RePaint**：Lugmayr et al. *RePaint: Inpainting using Denoising Diffusion Probabilistic Models*. CVPR 2022. [arxiv.org/abs/2201.09865](https://arxiv.org/abs/2201.09865)。[第 10.3 节](#103-局部重绘inpainting)免训练局部重绘的每步混合和重采样。
- <a id="ref-9"></a>**[9] Textual Inversion**：Gal et al. *An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion*. ICLR 2023. [arxiv.org/abs/2208.01618](https://arxiv.org/abs/2208.01618)。[第 10.4 节](#104-textual-inversion只学一个新词)只学一个新词向量的定制方法。
- <a id="ref-10"></a>**[10] SDXL**：Podell et al. *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis*. ICLR 2024. [arxiv.org/abs/2307.01952](https://arxiv.org/abs/2307.01952)。[第 11.2 节](#112-sdxl更大的-u-net-与尺寸条件)的 U-Net 结构、双文本编码器、尺寸和裁剪条件、refiner。
- <a id="ref-11"></a>**[11] SD3**：Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*. ICML 2024. [arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)。[第 11.3 节](#113-sd3-与-t5-文本编码器)的 MM-DiT、三个文本编码器和去掉 T5 的消融。
- <a id="ref-12"></a>**[12] Imagen**：Saharia et al. *Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding*. NeurIPS 2022. [arxiv.org/abs/2205.11487](https://arxiv.org/abs/2205.11487)。[第 11.3 节](#113-sd3-与-t5-文本编码器)“加大文本编码器比加大 U-Net 更有效”的结论。
- <a id="ref-13"></a>**[13] T5**：Raffel et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. JMLR 2020. [arxiv.org/abs/1910.10683](https://arxiv.org/abs/1910.10683)。[第 11.3 节](#113-sd3-与-t5-文本编码器) T5 的结构和 span corruption 预训练。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 用文字生成图要解决哪几件事；训练和推理两条数据流 |
| 2 | 符号约定 | 全文的 tensor shape |
| 3 | Tokenizer + CLIP 文本编码器 | prompt → `[B, 77, 768]` 的逐 token 向量；CLIP 为什么“懂画面”；tokenizer 无参数，CLIP 冻结 |
| 4 | VAE | 图像 `[B, 3, 512, 512]` ↔ latent `[B, 4, 64, 64]`；冻结；编码后乘 0.18215 |
| 5 | 噪声调度与 scheduler | 训练时一步加噪；推理时 scheduler 决定怎么走下一步；无参数 |
| 6 | U-Net（教学版） | $$(z_t, t, c) \to \hat\epsilon$$，时间走 ResBlock，文本走 cross-attention（含最小示例）；**唯一训练的部分** |
| 7 | 精确的 SD 1.5 U-Net | Spatial Transformer、每个 block 2～3 层、12 条 skip，参数量和官方一致 |
| 8 | 训练一步 | 编码 → 加噪 → 预测噪声 → MSE，10% 置空描述 |
| 9 | 推理全流程与 CFG | 编码一次 prompt，循环 U-Net + scheduler，最后解码一次；用 Diffusers 直接跑；手算一遍；代码检查 |
| 10 | 常用的推理操作 | 负向提示替换 CFG 的无条件分支；图生图由 strength 决定起点和步数；局部重绘的每步混合和 9 通道 U-Net；Textual Inversion 只学一个词向量 |
| 11 | 之后的版本 | SD 2.x 换 OpenCLIP 和 $$v$$-prediction；SDXL 的大 U-Net、双文本编码器和尺寸条件；SD3 的 MM-DiT、Rectified Flow、16 通道 VAE 和 T5；四代对照 |
| 12–14 | 总结、自检、要点回顾 | |

[第 6 节](#6-u-net带时间和文本条件的去噪网络)的 U-Net 是一个缩小版的教学实现（纯 PyTorch，可以直接跑），保留了 SD 的接口和信息流；[第 7 节](#7-精确的-sd-15-u-net逐模块实现)再把每个模块换成 SD 1.5 的真实结构，拼出参数量和官方完全相同的 U-Net；[第 8 节](#8-训练一步)、[第 9 节](#9-推理全流程与-cfg)的端到端代码直接用 Diffusers 的官方组件，输入输出约定和前面完全一致。

### 前置知识

Stable Diffusion 由几个已有的模块组合而成：扩散模型、VAE、Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）的注意力、CLIP。下表列出各模块所需的基础知识，后文不再重复；熟悉这些内容的读者可以直接阅读[第 1 节](#1-背景)。

| 模块 | 在 SD 里干什么 | 只需要知道 | 详细讲解 |
|---|---|---|---|
| 扩散模型（DDPM / DDIM） | 生成的核心：从噪声一步步去噪 | 训练是预测噪声的 MSE；采样是从纯噪声循环调用网络 | [DDPM 篇](/deep-learning/ddpm-from-scratch/)、[DDIM 篇](/deep-learning/ddim/) |
| Latent Diffusion | SD 的整体框架 | 先训一个自编码器并冻结，扩散在它的 latent 里做；latent 要乘缩放因子 | [LDM 篇](/deep-learning/latent-diffusion/) |
| VAE | 把图像压缩成小的 latent | 编码器 $$x \to z$$、解码器 $$z \to x$$，两者都冻结 | [VAE 篇](/deep-learning/generative-models-1-vae/)、[LDM 篇第 5 节](/deep-learning/latent-diffusion/#5-第一阶段感知压缩的自编码器) |
| 注意力（attention） | 让图像特征“读”文本 | $$\operatorname{softmax}(QK^\top/\sqrt{d_h})\,V$$；Q 和 K、V 可以来自不同的序列 | [Transformer 第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)、[第 3.8.3 节](/deep-learning/transformer-study/#383-交叉注意力) |
| CLIP | 把 prompt 变成向量 | 它的文本向量和图像语义是对齐的 | [第 3.2 节](#32-clip为什么它的文本向量懂画面) |

## 1. 背景

想做的事情很简单：输入一句话，例如 “a red car on a snowy road”，输出一张 $$512 \times 512$$ 的图。这件事看上去只是“扩散模型加一个文字输入”，但直接这样做会遇到几个问题。Stable Diffusion 的每个模块，都是为了解决其中一个问题。

### 1.1 用文字生成图，要解决哪几件事

1. **理解文字。** 网络吃不了字符串，prompt 必须先变成数。而且这些数不能只代表“字面”，要和画面对得上：`red car` 应该对应红色汽车的样子。SD 先用 tokenizer 把 prompt 切成 77 个位置的整数下标，再交给 CLIP 的文本编码器，得到 `[B, 77, 768]` 的逐 token 向量。CLIP 是用大量图文对训练出来的，它的文本向量本来就和图像语义对齐；保留每个词各自的向量，是因为后面图像的不同位置要去读不同的词（[第 3 节](#3-文本编码tokenizer--clip)）。
2. **在哪个空间里生成。** 扩散要把去噪网络反复调用很多步，如果直接在 $$512 \times 512$$ 的像素上做，每一步都要处理 `[B, 3, 512, 512]` 这么大的张量，太贵。SD 先训练一个自编码器（VAE）并冻结它，把图像压成 `[B, 4, 64, 64]` 的 latent，扩散只在 latent 里做，最后用解码器还原成图像。latent 的方差不是 1，要先乘一个缩放因子 0.18215，才能和扩散的假设对上（[第 4 节](#4-vae在-latent-空间里做扩散)）。
3. **怎么把文字注入去噪网络。** 去噪网络原本只看带噪图和时间步。一个朴素的想法是把整句话压成一个向量、加到整张图上，但这样图上所有位置听到的是同一句话，车所在的区域和背景区域没法各取所需。SD 在 U-Net 里加了 cross-attention：特征图的每个空间位置作为 query，去读文本的 77 个向量，每个位置自己决定该听哪个词；时间步则另走 ResBlock 注入（[第 6 节](#6-u-net带时间和文本条件的去噪网络)）。
4. **怎么让结果更贴合文字。** 即使网络看了文字，生成的图往往也只是“有点相关”。解决办法是 classifier-free guidance（CFG）：训练时以 10% 的概率把描述换成空串，让同一个 U-Net 同时学会有条件和无条件的预测；推理时把两者的差别放大 $$w = 7.5$$ 倍，沿“文字带来的差别”外推（[第 9 节](#9-推理全流程与-cfg)）。

另外两个模块不属于这四件事，只是配套：scheduler 决定推理时怎么从预测的噪声走到下一步（[第 5 节](#5-噪声调度与-scheduler)）；训练和推理的代码放在[第 8 节](#8-训练一步)和[第 9 节](#9-推理全流程与-cfg)。

下面这张图把这些模块按训练和推理两条数据流连起来，是后文所有章节的骨架。

### 1.2 整体流程：训练和推理两条数据流

<figure class="ddpm-fig">
<svg viewBox="0 0 760 450" role="img" aria-label="Stable Diffusion 训练和推理的数据流">
  <defs><marker id="sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="10" y="22" class="lane">训练（每个 batch 一次）</text>
  <rect x="10" y="40" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="60" text-anchor="middle">真实图像</text><text x="65" y="76" text-anchor="middle" class="mono">[B,3,512,512]</text>
  <rect x="150" y="40" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="205" y="60" text-anchor="middle">VAE 编码器</text><text x="205" y="76" text-anchor="middle" class="sm">冻结，乘 0.18215</text>
  <rect x="290" y="40" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="345" y="60" text-anchor="middle">干净 latent</text><text x="345" y="76" text-anchor="middle" class="mono">[B,4,64,64]</text>
  <rect x="430" y="40" width="110" height="46" rx="8" fill="#fff7ed" stroke="#f79009"/><text x="485" y="60" text-anchor="middle">一步加噪</text><text x="485" y="76" text-anchor="middle" class="sm">随机 t 和噪声</text>
  <rect x="570" y="40" width="80" height="46" rx="8" fill="#eef4ff" stroke="#2a6fdb" stroke-width="2"/><text x="610" y="60" text-anchor="middle">U-Net</text><text x="610" y="76" text-anchor="middle" class="sm">训练</text>
  <rect x="675" y="40" width="75" height="46" rx="8" fill="#fef3f2" stroke="#d92d20"/><text x="712" y="60" text-anchor="middle">MSE</text><text x="712" y="76" text-anchor="middle" class="sm">和真实噪声</text>
  <line x1="120" y1="63" x2="148" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="260" y1="63" x2="288" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="400" y1="63" x2="428" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="540" y1="63" x2="568" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="650" y1="63" x2="673" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <rect x="10" y="120" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="140" text-anchor="middle">图像的文字描述</text><text x="65" y="156" text-anchor="middle" class="sm">10% 换成空串</text>
  <rect x="150" y="120" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="205" y="140" text-anchor="middle">Tokenizer</text><text x="205" y="156" text-anchor="middle" class="mono">[B,77]</text>
  <rect x="290" y="120" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="345" y="140" text-anchor="middle">CLIP 文本编码器</text><text x="345" y="156" text-anchor="middle" class="sm">冻结</text>
  <rect x="430" y="120" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="485" y="140" text-anchor="middle">文本条件</text><text x="485" y="156" text-anchor="middle" class="mono">[B,77,768]</text>
  <line x1="120" y1="143" x2="148" y2="143" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="260" y1="143" x2="288" y2="143" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="400" y1="143" x2="428" y2="143" stroke="#475467" marker-end="url(#sa)"/>
  <path d="M540,143 L610,143 L610,88" fill="none" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="10" y1="200" x2="750" y2="200" stroke="#eaecf0" stroke-width="2"/>
  <text x="10" y="232" class="lane">推理（生成一张图）</text>
  <rect x="10" y="250" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="270" text-anchor="middle">两个 prompt</text><text x="65" y="286" text-anchor="middle" class="sm">正向、负向</text>
  <rect x="150" y="250" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="205" y="270" text-anchor="middle">CLIP 编码</text><text x="205" y="286" text-anchor="middle" class="sm">只算一次</text>
  <rect x="290" y="250" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="345" y="270" text-anchor="middle">两份文本条件</text><text x="345" y="286" text-anchor="middle" class="mono">[2B,77,768]</text>
  <line x1="120" y1="273" x2="148" y2="273" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="260" y1="273" x2="288" y2="273" stroke="#475467" marker-end="url(#sa)"/>
  <rect x="10" y="340" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="360" text-anchor="middle">随机 latent 噪声</text><text x="65" y="376" text-anchor="middle" class="mono">[B,4,64,64]</text>
  <rect x="290" y="325" width="250" height="76" rx="10" fill="#eef4ff" stroke="#2a6fdb" stroke-width="2"/>
  <text x="415" y="350" text-anchor="middle">U-Net（批大小翻倍）→ CFG 合并</text>
  <text x="415" y="370" text-anchor="middle">→ scheduler 更新 latent</text>
  <text x="415" y="390" text-anchor="middle" class="sm">重复 N 步（例如 50）</text>
  <line x1="120" y1="363" x2="288" y2="363" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="345" y1="296" x2="345" y2="323" stroke="#475467" marker-end="url(#sa)"/>
  <rect x="580" y="250" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="635" y="270" text-anchor="middle">VAE 解码器</text><text x="635" y="286" text-anchor="middle" class="sm">先除以 0.18215</text>
  <rect x="580" y="340" width="110" height="46" rx="8" fill="#ecfdf3" stroke="#12b76a"/><text x="635" y="360" text-anchor="middle">生成的图像</text><text x="635" y="376" text-anchor="middle" class="mono">[B,3,512,512]</text>
  <path d="M540,385 L560,385 L560,273 L578,273" fill="none" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="635" y1="296" x2="635" y2="338" stroke="#475467" marker-end="url(#sa)"/>
  <text x="10" y="435" class="sm">训练不用 VAE 解码器；纯文生图推理不用 VAE 编码器。负向 prompt 默认是空串。</text>
</svg>
<figcaption>灰色是冻结或无参数的模块，蓝色是唯一需要训练的 U-Net。</figcaption>
</figure>

训练时：图像经 VAE 编码成 latent，按 DDPM 的方式加噪，U-Net 一边看带噪 latent 和时间步、一边通过 cross-attention 读 CLIP 给出的文本向量，预测噪声，算 MSE。生成时：从随机 latent 出发，U-Net 在文本引导下反复去噪（用 DDIM 等采样器），最后交给 VAE 解码成图像。

整个系统里只有 U-Net 在训练；其余模块要么没有参数（tokenizer、scheduler），要么是预训练好之后冻结的（CLIP 文本编码器、VAE）。用公式写，推理就是三行 [[1]](#ref-1)[[5]](#ref-5)：

$$
\hat\epsilon = \epsilon_\theta(z_t, t, c),\qquad
z_{t'} = \operatorname{SchedulerStep}(z_t, \hat\epsilon, t),\qquad
\hat x = D(z_0 / 0.18215)
$$

其中 $$z_t$$ 是 latent 空间里的带噪样本，$$c$$ 是文本条件，$$t'$$ 是 scheduler 选的下一个时间步，$$D$$ 是 VAE 解码器。

### 1.3 本文怎样展开

整个系统里只有 U-Net 在训练，所以后文先把冻结的部分讲清楚：文本编码（[第 3 节](#3-文本编码tokenizer--clip)）、VAE（[第 4 节](#4-vae在-latent-空间里做扩散)）、scheduler（[第 5 节](#5-噪声调度与-scheduler)）；再用大篇幅实现 U-Net，先是缩小的教学版（[第 6 节](#6-u-net带时间和文本条件的去噪网络)），再是和官方一致的 SD 1.5 版（[第 7 节](#7-精确的-sd-15-u-net逐模块实现)）；然后把它们接成训练一步（[第 8 节](#8-训练一步)）和推理加 CFG（[第 9 节](#9-推理全流程与-cfg)）；在这个推理循环上改一两处，就得到负向提示、图生图、局部重绘和 Textual Inversion（[第 10 节](#10-常用的推理操作)）；最后看 SD 2.x、SDXL、SD3 在这套结构上各改了什么（[第 11 节](#11-之后的版本sd-2xsdxl-与-sd3)）。读完你应该能说清：一个 prompt 经过哪些模块变成图、每一步的 tensor 是什么 shape、每个模块的核心代码怎么写，以及日常的推理操作和后续版本分别动了哪个模块。

## 2. 符号约定

以 SD 1.x、$$512 \times 512$$ 为准：

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$x$$ | RGB 图像，归一化到 $$[-1, 1]$$ | `images` | `[B, 3, 512, 512]` |
| $$z_0$$ | 干净 latent（已乘 scaling factor） | `latents` | `[B, 4, 64, 64]` |
| $$z_t$$ | 时间步 $$t$$ 的带噪 latent | `noisy_latents` | `[B, 4, 64, 64]` |
| $$t$$ | 时间步，$$0 \dots 999$$ | `timesteps` | `[B]` |
| — | token 下标 | `input_ids` | `[B, 77]`，int64 |
| $$c$$ | 逐 token 的文本条件 | `text_embeddings` | `[B, 77, 768]` |
| $$\epsilon,\ \hat\epsilon$$ | 真实噪声、预测噪声 | `noise`, `predicted_noise` | `[B, 4, 64, 64]` |
| $$d,\ h,\ d_h = d/h$$ | 注意力的宽度（就是该层的通道数 $$C$$）、头数、每个头的维度 | `channels`, `num_heads`, `head_dim` | SD 1.5：$$h = 8$$，$$d_h$$ = 40 / 80 / 160 |
| $$w$$ | CFG 强度 | `guidance_scale` | 标量，常用 7.5 |

$$B$$ 是 batch 大小（CFG 推理时 U-Net 的 batch 是 $$2B$$），$$C, H, W$$ 是特征图的通道和高宽。注意力的投影写成右乘（$$Q = XW_Q$$，token 是行向量），缩放分母是 $$\sqrt{d_h}$$。

## 3. 文本编码：Tokenizer + CLIP

### 3.1 是什么、为什么分两步

网络不能直接吃字符串，所以文本条件分两步 [[4]](#ref-4)：

1. **Tokenizer**：把字符串切成子词（BPE），查词表得到整数下标，补齐到固定长度 77。它是一个确定的预处理算法，**没有可学习参数**。
2. **CLIP 文本编码器**：一个 12 层的 Transformer，把每个下标变成一个 768 维向量，并且通过 self-attention（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）让每个 token 的向量带上上下文信息。

$$
\text{prompt 列表}\ \xrightarrow{\text{Tokenizer}}\ \text{token 下标}\ [B, 77]\ \xrightarrow{\text{CLIP}}\ c\ [B, 77, 768]
$$

SD 1.x 用的是 OpenAI CLIP ViT-L/14 的**文本部分**（结构见[ViT 和 CLIP 篇第 4.3 节](/deep-learning/vit-clip/#43-文本编码器)）（约 1.2 亿参数）。CLIP 原本是图文对比学习训练出来的多模态模型，但 Stable Diffusion 只借用了它的文本编码器：图像编码器、图文相似度都不参与生成。

### 3.2 CLIP：为什么它的文本向量“懂画面”

CLIP [[4]](#ref-4) 用约 4 亿对网络图文做对比学习：同一个 batch 里配对的图和文，向量要尽量相似；不配对的，要尽量不相似。对称对比损失、可学习温度（见[LLM 基础第 6.3 节](/deep-learning/llm-basics/#63-温度)）和代码见 [ViT 和 CLIP 篇第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)，文本编码器的结构见该篇[第 4.3 节](/deep-learning/vit-clip/#43-文本编码器)。

对 SD 来说只需要记住结论：这样训练出来的文本编码器，输出的向量带着“这段话对应什么样的画面”的信息，比只在纯文本上训练的语言模型更适合指导图像生成。SD 1.x 只借用 CLIP ViT-L/14 的**文本编码器**，冻结不训练；用的是全部 77 个位置的逐 token 输出，而不是对比训练时用的那个句子向量（[第 3.4 节](#34-clip-文本编码器保留全部-77-个向量)）。

### 3.3 Tokenizer：77 个位置

77 个位置的组成是：一个开始符 `<BOS>`（id 49406）+ 最多 75 个内容 token + 一个结束符 `<EOS>`（id 49407），不够的用 padding 补齐。以 `"a photo of a cat"` 为例：

```text
位置:            0      1     2     3    4     5      6      7      8   ...  76
token:        <BOS>    a  photo   of    a   cat  <EOS>  <PAD>  <PAD> ... <PAD>
input_ids:    49406  320  1125   539  320  2368  49407  49407  49407 ... 49407
attention_mask:   1    1     1     1    1     1      1      0      0  ...     0
```

两个细节：

- **一个词不一定是一个 token。** BPE（见[LLM 基础第 4.2 节](/deep-learning/llm-basics/#42-bpe-的训练)）会把不常见的词拆成几个子词，每个子词占一个位置，所以“75 个 token”不等于“75 个词”。
- **padding 和 `<EOS>` 用的是同一个 id 49407。** 这是 Hugging Face `CLIPTokenizer`（SD 1.x 用的就是它）的约定；OpenAI 官方的 `clip.tokenize` 用 0 补齐（见[ViT 和 CLIP 篇第 4.3 节](/deep-learning/vit-clip/#43-文本编码器)）。SD 1.x 训练时用的是 49407，而 U-Net 会看到 padding 位置的输出（见下面易错点 3），推理时要保持一致。只看 `input_ids` 分不清哪个是真正的结束符，要看 `attention_mask`。

### 3.4 CLIP 文本编码器：保留全部 77 个向量

编码器内部是标准的 Transformer：

$$
h_i^{(0)} = E_{\text{token}}[\,\text{id}_i\,] + p_i,\qquad
c = \operatorname{Transformer}\big(h^{(0)}\big)\ \in \mathbb{R}^{B \times 77 \times 768}
$$

输出的每个位置都是**带上下文的**向量：同一个 token `bank` 在 “river bank” 和 “investment bank” 里会得到不同的向量。

文本分类之类的任务通常只要一个句子向量 `[B, 768]`，但 Stable Diffusion 保留全部 `[B, 77, 768]`。原因在 U-Net 的 cross-attention 里（[6.5 节](#65-spatial-cross-attention把文本注入特征图)）：**图像的每个空间位置要能去“看”不同的词**。生成 “a red car on a snowy road” 时，车所在的区域应该更多关注 `red`、`car`，背景区域更多关注 `snowy`、`road`。如果提前平均成一个向量，这种按位置选择词的能力就没有了。

所以代码里用的是 `last_hidden_state`，而不是 `pooler_output`（`[B, 768]`，只取 `<EOS>` 位置）：

```python
@torch.no_grad()
def encode_prompts(prompts, tokenizer, text_encoder, device):
    batch = tokenizer(
        list(prompts),
        padding="max_length",                    # 补齐到 77
        max_length=tokenizer.model_max_length,   # 77
        truncation=True,                         # 超过 77 的部分直接截掉
        return_tensors="pt",
    )
    input_ids = batch.input_ids.to(device)                    # [B, 77] int64
    # SD 1.x 的官方 pipeline 只传 input_ids，不传 attention_mask
    text_embeddings = text_encoder(input_ids).last_hidden_state   # [B, 77, 768]
    return text_embeddings
```

Tokenizer 和文本编码器返回的都不是单个 tensor，而是一个带多个字段的对象。各字段的用途：

```text
tokenizer(prompts, ...)  →  BatchEncoding
├── input_ids          [B, 77]        ← SD 实际使用
├── attention_mask     [B, 77]        ← SD 1.x 不使用
└── ...

text_encoder(input_ids)  →  BaseModelOutputWithPooling
├── last_hidden_state  [B, 77, 768]   ← U-Net 的 cross-attention 使用
├── pooler_output      [B, 768]       ← 句子向量，CLIP 检索、分类使用
├── hidden_states      可选，每一层的输出（"CLIP skip" 取倒数第二层就从这里拿）
└── attentions         可选，每一层的注意力权重
```

`pooler_output` 是最后一层在 `<EOS>` 位置的向量（经过最终的 LayerNorm）。只取一个位置也能代表整句话，是因为 CLIP 训练时就用这个位置做图文对比；而且经过多层 attention 后，`<EOS>` 已经看过它左边的所有 token。

> **易错点**
>
> 1. **77 是序列长度，768 是每个 token 的维度。** `input_ids` 是整数下标，不是 embedding，也不是 one-hot；下标的数值大小没有语义。
> 2. **超长的 prompt 会被静默截断。** 75 个 token 之后的内容进不了编码器，对生成没有任何影响。很多 WebUI 的“长 prompt”是把文本切成多段 77 分别编码再拼接，这是额外的工程技巧，不是模型本身的能力。
> 3. **padding 位置的向量并不是 0，U-Net 也会看到它们。** CLIP 文本编码器用的是因果（causal）attention，每个位置只看它左边的 token，所以 padding 不会影响前面真实 token 的向量；但 padding 位置自己的输出向量带着整句的信息，而 U-Net 的 cross-attention 对 77 个位置**都不加 mask**。这也是为什么 SD 1.x 的 pipeline 不传 `attention_mask`：模型就是在“不 mask”的条件下训练的，推理时保持一致即可。
> 4. **文本编码每次生成只算一次。** 所有去噪步共用同一个 $$c$$，循环里反复跑的只有 U-Net。
> 5. **`pooler_output` 找 `<EOS>` 的方法是对 `input_ids` 取 argmax。** `<EOS>` 的 id 49407 是词表里最大的，padding 也是 49407，而 argmax 返回第一个最大值的位置，正好是真正的结束符。自己改 tokenizer 的 padding id 时这个技巧会失效。
> 6. **不同版本的文本编码器不同。** SD 2.x 换成 OpenCLIP ViT-H，维度 1024，并且取的是**倒数第二层**的输出；SDXL 同时用两个文本编码器，把两者的输出拼起来，维度 2048。WebUI 里的 “CLIP skip” 指的就是取倒数第几层。

## 4. VAE：在 latent 空间里做扩散

### 4.1 是什么、为什么

为什么要先压缩到 latent、自编码器怎么训练（L1 + LPIPS + PatchGAN + 极弱的 KL 正则）、为什么训练扩散时要冻结它，都在 [LDM 篇第 3～4 节](/deep-learning/latent-diffusion/#3-为什么不在像素空间做)讲过 [[1]](#ref-1)。结论是：先用一个单独训练好的自编码器把图像压缩成小得多、感知上几乎无损的 latent，扩散只在 latent 里做。这里只列 SD 1.x 的具体设置。

SD 1.x 的 VAE（KL-f8）在空间上缩小 8 倍，通道数为 4，约 8400 万参数：

$$
x \in \mathbb{R}^{3 \times 512 \times 512}\ \xrightarrow{\ E\ }\ z \in \mathbb{R}^{4 \times 64 \times 64}\ \xrightarrow{\ D\ }\ \hat x \in \mathbb{R}^{3 \times 512 \times 512}
$$

元素个数少了 48 倍。VAE 在训练扩散模型时冻结。注意它在 U-Net **外面**，并不替代 U-Net 自己的下采样路径。

### 4.2 Scaling factor

VAE 编码出来的 latent 标准差大约是 5.5，而扩散的前向过程假设数据大致是单位方差，所以在 VAE latent 和扩散 latent 之间乘一个常数（原理见 [LDM 篇第 7.2 节](/deep-learning/latent-diffusion/#72-latent-缩放因子)）：

<span id="eq-1"></span>

$$
z_0 = 0.18215 \cdot E(x),\qquad \hat x = D\big(z_0 / 0.18215\big)
\tag{1}
$$

$$0.18215 \approx 1/5.49$$，是在训练数据上估计出来的 latent 标准差的倒数。代码里应该读 `vae.config.scaling_factor`，不要写死（SDXL 的是 0.13025）。

Diffusers 的 `vae.encode(images).latent_dist` 不是一个 tensor，而是一个对角高斯分布 $$q(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$$：编码器的卷积网络输出 8 个通道（`moments`，`[B, 8, 64, 64]`），前 4 个是 $$\mu$$，后 4 个是 $$\log\sigma^2$$。`sample()` 做一次重参数化（见[数学基础第 5.3 节](/deep-learning/math-foundation/#53-重参数化)）采样 $$z = \mu + \sigma \odot \xi$$，`mode()` 直接返回 $$\mu$$（KL 正则和这个分布的写法见 [LDM 篇第 5.2 节](/deep-learning/latent-diffusion/#52-两种正则kl-reg-和-vq-reg)、[第 5.3 节](/deep-learning/latent-diffusion/#53-一个最小的-kl-自编码器)）。

```python
@torch.no_grad()
def encode_images(images, vae, sample_posterior=True):
    # images: [B, 3, H, W]，范围 [-1, 1]
    posterior = vae.encode(images).latent_dist          # 均值、方差都是 [B, 4, H/8, W/8]
    raw = posterior.sample() if sample_posterior else posterior.mode()
    return raw * vae.config.scaling_factor  # z0 = 0.18215 · E(x)，[B, 4, H/8, W/8]

@torch.no_grad()
def decode_latents(latents, vae):
    # [B, 3, 8h, 8w]，约在 [-1, 1]
    decoded = vae.decode(latents / vae.config.scaling_factor).sample
    return (decoded / 2 + 0.5).clamp(0, 1)  # [-1, 1] → [0, 1]，用于显示或保存
```

什么时候用编码器、什么时候用解码器：

| 阶段 | VAE 编码器 | VAE 解码器 |
|---|---|---|
| 训练扩散模型 | 用（或事先把 latent 算好缓存），冻结 | 不用 |
| 文生图推理 | **不用**，直接从随机 latent 开始 | 最后用一次 |
| 图生图、局部重绘（[第 10.2](#102-图生图img2img)、[10.3 节](#103-局部重绘inpainting)） | 用来编码输入图 | 最后用一次 |

> **易错点**
>
> 1. **编码后要乘、解码前要除 scaling factor。** 忘了乘，训练数据的方差是 30 倍左右，和噪声尺度完全不匹配（[第 9.4 节](#94-数值示例一个-latent-元素的训练和一步-cfg)的数值示例里，$$t = 999$$ 时残留的信号从 0.05 变成 0.27）；忘了除，解码出来是一片过曝、发灰或者全是色块的图。这两个错误都不会报错。
> 2. **`sample()` 还是 `mode()`？** 训练时一般 `sample()`；做重建检查、图像编辑时用 `mode()`（均值），结果是确定的。KL 的权重只有 $$10^{-6}$$ 量级，训练好的 VAE 的 $$\sigma$$ 很小，两者的差别也很小。
> 3. **图像尺寸必须是 8 的倍数**，VAE 才能整除。U-Net 还要再下采样 3 次：Diffusers 的 `UNet2DConditionModel` 上采样时按 skip 的尺寸对齐（`upsample_size`），所以官方 pipeline 只要求 8 的倍数；[第 6 节](#6-u-net带时间和文本条件的去噪网络)的教学版直接放大 2 倍，要求 latent 能被 8 整除，也就是图像是 64 的倍数（[6.7 节](#67-拼成完整的-u-net)）。
> 4. **4 个 latent 通道不是 RGBA。** 它们是 VAE 学出来的抽象特征，直接当图片显示会大致看出轮廓，但颜色没有意义。

## 5. 噪声调度与 scheduler

### 5.1 训练：和 DDPM 一样的一步加噪

在 latent 空间里，前向过程和 DDPM 完全相同（[DDPM 篇第 5 节](/deep-learning/ddpm-from-scratch/#5-前向加噪forward-process)）：

<span id="eq-2"></span>

$$
z_t = \sqrt{\bar\alpha_t}\,z_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon \sim \mathcal{N}(0, I)
\tag{2}
$$

Diffusers 里这一步叫 `scheduler.add_noise(z0, noise, t)`，就是 DDPM 篇里的 `q_sample`。不同的是 SD 1.x 的噪声表：$$T = 1000$$，用的是 **scaled linear** 调度，在 $$\sqrt\beta$$ 上线性插值：

$$
\beta_t = \Big(\sqrt{0.00085} + \tfrac{t-1}{T-1}\big(\sqrt{0.012} - \sqrt{0.00085}\big)\Big)^2
$$

```python
T = 1000
betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T) ** 2   # scaled_linear，[T]
alpha_bars = torch.cumprod(1 - betas, dim=0)                    # ᾱ_t，[T]
```

![SD 1.x 噪声调度](/deep-learning/assets/stable-diffusion/schedule.png)

和 DDPM 原论文的线性调度（$$10^{-4} \to 0.02$$）相比，SD 的 $$\beta$$ 整体更小，加噪更温和：$$t = 500$$ 时 $$\bar\alpha$$ 是 0.28（DDPM 是 0.08）。代价是最后一步 $$\sqrt{\bar\alpha_{1000}} \approx 0.068$$，并没有完全变成纯噪声（DDPM 是 0.006），这一点在易错点 3 里会再提。

### 5.2 推理：scheduler 决定怎么走下一步

推理时 scheduler 做三件事：选出要走的时间步（例如从 1000 个里选 50 个）、按需缩放 U-Net 的输入、根据 U-Net 的输出算出下一个 latent。

```python
scheduler.set_timesteps(50)                       # 例如 [981, 961, ..., 1]
latents = latents * scheduler.init_noise_sigma    # DDIM 是 1；Euler 类是 σ_max
for t in scheduler.timesteps:
    model_input = scheduler.scale_model_input(latents, t)        # DDIM 不变；Euler 类要缩放
    eps = unet(model_input, t, encoder_hidden_states=text_embeddings).sample
    latents = scheduler.step(eps, t, latents).prev_sample        # 走到下一个选中的时间步
```

U-Net 决定“预测什么”，scheduler 决定“怎么走到下一步”。所以同一个 U-Net 可以换不同的 scheduler：

| Scheduler | 本质 | 常用步数 |
|---|---|---|
| DDPM | 随机的马尔可夫反向过程（[DDPM 篇第 8 节](/deep-learning/ddpm-from-scratch/#8-采样反向过程)） | 1000 |
| DDIM | $$\eta = 0$$ 时是 ODE 的一阶 Euler 解法（[DDIM 篇](/deep-learning/ddim/)） | 20～50 |
| PNDM | SD 1.x 官方默认，伪线性多步法 | 50 |
| Euler / Euler Ancestral | 在 $$\sigma$$ 参数化下的 ODE / SDE 解法 | 20～30 |
| DPM-Solver++ | 针对扩散 ODE 的高阶解法 | 15～25 |

> **易错点**
>
> 1. **`num_train_timesteps` 和 `num_inference_steps` 不是一回事。** 前者是训练时的 $$T = 1000$$，后者是推理时实际走几步。
> 2. **不同 scheduler 的循环写法不能混用。** Euler 类的 scheduler 要求初始 latent 乘 `init_noise_sigma`（约 14.6），每步输入要过 `scale_model_input`；DDIM 这两步都是恒等的。照着 DDIM 写循环、再换成 Euler scheduler，生成的图会是一片噪声。始终调用这两个接口最保险。
> 3. **SD 1.x 的终点不是纯噪声。** 训练时最大噪声水平下仍残留约 7% 的信号，但推理却从纯高斯噪声开始。这会让模型很难生成特别亮或特别暗的图（平均亮度被“锁”在中间）。后来的工作提出把调度改成终点信噪比为 0（zero terminal SNR），并配合 $$v$$-prediction 重新训练。
> 4. **预测类型要和模型一致。** SD 1.x 和 SD 2 base 是 $$\epsilon$$-prediction，SD 2 的 768 版本是 $$v$$-prediction（[DDPM 篇第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)）。scheduler 的 `prediction_type` 配错不会报错，只会生成乱码一样的图。

<details class="callout" markdown="1">
<summary>为什么“终点残留 7% 信号”会锁死整张图的亮度？</summary>

训练时在 $$t = 999$$，输入是 $$z_{999} = 0.068\,z_0 + 0.998\,\epsilon$$。尽管 0.068 很小，但对整张 $$64 \times 64$$ 特征图取**空间均值**时，独立噪声 $$\epsilon$$ 的均值会被 $$\sqrt{4096} = 64$$ 缩到约 $$0.015$$，而 $$0.068\,\bar z_0$$ 不会抵消——也就是说，网络在 $$t=999$$ 仍然能从输入的全局均值里“偷看”出原图偏亮还是偏暗！推理时我们却总是喂给它均值接近 0 的纯高斯噪声，模型就误以为“目标图的平均亮度应该是中等亮度”，从而很难画出纯黑夜景或纯白雪景。**Zero Terminal SNR** 强制把最后一步的 $$\bar\alpha_T$$ 归零彻底堵住这个泄密通道；而 $$\bar\alpha_T = 0$$ 时 $$\epsilon$$-prediction 在 $$t=T$$ 会变成平凡的恒等映射（输入就是噪声本身），因此需要配合 $$v$$-prediction（此时 $$v = -z_0$$，仍然预测图像内容）。

</details>

### 5.3 不用 Diffusers：预测目标和手写的一步反向更新

scheduler 没有可学习参数，自己写也就几行。训练时的监督目标有三种选法，网络结构不变，只是目标不同：

| `prediction_type` | 目标 | 公式 |
|---|---|---|
| `epsilon`（SD 1.5） | 加进去的噪声 | $$\epsilon$$ |
| `v_prediction`（SD 2 768） | 速度 | $$v = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,z_0$$ |
| `sample` | 干净 latent | $$z_0$$ |

```python
def training_target(z0, noise, t, alpha_bars, prediction_type="epsilon"):
    a = alpha_bars[t].view(-1, 1, 1, 1)                        # ᾱ_t，广播到 [B, 1, 1, 1]
    if prediction_type == "epsilon":
        return noise                                           # ε
    if prediction_type == "v_prediction":
        return a.sqrt() * noise - (1 - a).sqrt() * z0          # v = √ᾱ ε − √(1−ᾱ) z0
    if prediction_type == "sample":
        return z0
    raise ValueError(prediction_type)
```

推理时最简单的 scheduler 就是 DDPM 的相邻一步（推导见 [DDPM 篇第 8 节](/deep-learning/ddpm-from-scratch/#8-采样反向过程)）：先由 $$\hat\epsilon$$ 估计 $$\hat z_0$$，再代入后验均值和方差：

<span id="eq-3"></span>

$$
\begin{aligned}
\hat z_0 &= \frac{z_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}, \\
\mu &= \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,\hat z_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,z_t, \\
z_{t-1} &= \mu + \sqrt{\tilde\beta_t}\,\xi.
\end{aligned}
\tag{3}
$$

其中 $$\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$$。代入 $$\hat z_0$$ 化简，$$\mu$$ 就是 DDPM 篇里更常见的 $$\frac{1}{\sqrt{\alpha_t}}\big(z_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon\big)$$。

```python
def ddpm_step(z_t, eps, t, betas, alpha_bars, generator=None):   # t 是整数，z_t → z_{t-1}
    beta, a_bar = betas[t], alpha_bars[t]
    a_bar_prev = alpha_bars[t - 1] if t > 0 else torch.tensor(1.0)
    z0_hat = (z_t - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()                       # ẑ0
    mean = (a_bar_prev.sqrt() * beta / (1 - a_bar)) * z0_hat \
         + ((1 - beta).sqrt() * (1 - a_bar_prev) / (1 - a_bar)) * z_t  # μ，α_t = 1 − β_t
    if t == 0:
        return mean                              # 最后一步不加噪声
    var = beta * (1 - a_bar_prev) / (1 - a_bar)  # β̃_t
    noise = torch.randn(z_t.shape, generator=generator, device=z_t.device, dtype=z_t.dtype)
    return mean + var.sqrt() * noise
```

把 [9.2 节](#92-完整的生成函数)循环里的 `scheduler.step` 换成它、时间步换成 `range(999, -1, -1)`，就是完全手写的 1000 步 DDPM 采样。

> **易错点**
>
> 1. **这个更新只适用于相邻时间步。** 跳步时（50 步）要把 $$\bar\alpha_{t-1}$$ 换成下一个选中时间步的 $$\bar\alpha$$，或者直接用 DDIM（[DDIM 篇第 3 节](/deep-learning/ddim/#3-构造能跳步的反向过程)）。
> 2. **目标、损失和采样器必须用同一种 `prediction_type`。** 同一个 checkpoint 不能随意换：用 $$\epsilon$$ 训练的模型当 $$v$$ 去解读，采出来是噪声。

## 6. U-Net：带时间和文本条件的去噪网络

### 6.1 三条输入、一个输出

U-Net 的接口和 DDPM 篇里的 Tiny U-Net 一样是“图进、图出”，只是多了文本条件：

$$
\hat\epsilon = \epsilon_\theta(z_t, t, c):\qquad
[B, 4, 64, 64],\ [B],\ [B, 77, 768]\ \longrightarrow\ [B, 4, 64, 64]
$$

三种信息从三个地方进入网络：

| 信息 | 进入方式 | 作用 |
|---|---|---|
| 带噪 latent $$z_t$$ | 卷积编码器–解码器的主干 | 当前图像内容 |
| 时间步 $$t$$ | 正弦编码 → MLP → 加到每个 ResBlock 里 | 告诉共享的网络当前噪声有多大 |
| 文本 $$c$$ | 选定分辨率上的 cross-attention | 告诉网络要生成什么 |

输出必须和输入同 shape：网络预测的是加在 $$z_0$$ 每个元素上的噪声。

下面先实现基本模块，再拼成完整的 U-Net。所有代码共用这几个 import 和一个 GroupNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）工厂函数：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def group_norm(num_channels):
    # 扩散模型的 batch 往往很小，用 GroupNorm 而不是 BatchNorm：不依赖 batch 统计量
    return nn.GroupNorm(num_groups=32, num_channels=num_channels)
```

### 6.2 时间步编码

和 [DDPM 篇第 6.2 节](/deep-learning/ddpm-from-scratch/#62-时间步编码sinusoidal-timestep-embedding)完全相同的正弦编码，再过一个两层 MLP，得到一个所有 ResBlock 共用的时间向量：

$$
\operatorname{emb}(t) = \big[\cos(t\,\omega_0), \dots, \cos(t\,\omega_{D/2-1}),\ \sin(t\,\omega_0), \dots, \sin(t\,\omega_{D/2-1})\big],\qquad
\omega_i = 10000^{-i/(D/2)}
$$

```python
def sinusoidal_timestep_embedding(timesteps, dim, max_period=10_000):
    half = dim // 2
    # ω_i，[D/2]
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(half, device=timesteps.device) / half)
    angles = timesteps.float()[:, None] * freqs[None, :]  # t·ω_i，[B, D/2]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)  # [B, D]

class TimestepEncoder(nn.Module):
    def __init__(self, base_dim, time_dim):
        super().__init__()
        self.base_dim = base_dim
        self.mlp = nn.Sequential(nn.Linear(base_dim, time_dim), nn.SiLU(),
                                 nn.Linear(time_dim, time_dim))

    def forward(self, timesteps):                                  # [B]
        # [B, time_dim]
        return self.mlp(sinusoidal_timestep_embedding(timesteps, self.base_dim))
```

SD 1.5 里 `base_dim = 320`、`time_dim = 1280`（4 倍）。cos 在前、sin 在后，以及频率的分母用 $$D/2$$ 还是 $$D/2 - 1$$，不同实现各不相同，只要训练和推理一致就没有影响；但**加载别人的权重时必须完全照抄**。

### 6.3 TimeResBlock：把时间注入特征图

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/time_res_block.png"><img src="/deep-learning/assets/stable-diffusion/time_res_block.png" alt="TimeResBlock 流程图"></a>
<figcaption>TimeResBlock：时间向量投影成每个通道一个偏置，加到第一个卷积的输出上；输入通过 skip 投影直接加到输出。</figcaption>
</figure>

ResBlock 是 U-Net 的基本卷积单元。时间向量 `[B, time_dim]` 经过一个线性层投影到输出通道数，reshape 成 `[B, C_out, 1, 1]`，广播加到所有空间位置上：

$$
h = \operatorname{Conv}_1\big(\operatorname{SiLU}(\operatorname{GN}(x))\big) + W_t\,\operatorname{SiLU}(\operatorname{emb}),\qquad
\text{out} = \operatorname{Conv}_2\big(\operatorname{SiLU}(\operatorname{GN}(h))\big) + \operatorname{skip}(x)
$$

```python
class TimeResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
        self.norm2 = group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        # 通道数变了就用 1×1 卷积对齐，否则恒等
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels,
                out_channels, 1)

    # x: [B, C_in, H, W]，time_embedding: [B, time_dim]
    def forward(self, x, time_embedding):
        h = self.conv1(F.silu(self.norm1(x)))  # [B, C_out, H, W]
        # + [B, C_out, 1, 1]，广播
        h = h + self.time_projection(time_embedding)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))  # [B, C_out, H, W]
        return h + self.skip(x)                # 残差
```

和 DDPM 篇的 TimeResBlock 相比，这里用的是 **pre-activation** 顺序（GroupNorm → SiLU → Conv），也是 SD 实际使用的顺序。

### 6.4 下采样和上采样

```python
class Downsample(nn.Module):              # [B, C_in, H, W] → [B, C_out, H/2, W/2]
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)

class Upsample(nn.Module):                # [B, C_in, H, W] → [B, C_out, 2H, 2W]
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x):
        # 先最近邻放大再卷积，避免转置卷积常见的棋盘格伪影
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))
```

### 6.5 Spatial cross-attention：把文本注入特征图

#### Cross-attention：最小示例

SD 里文本影响图像的唯一入口是 cross-attention。它和 Transformer 里 Decoder 的 cross attention 是同一回事：**query 来自图像特征，key 和 value 来自文本**。用一个 $$2 \times 2$$ 的特征图（4 个位置）和 3 个文本 token 说明各步的 shape：

```python
import torch

torch.manual_seed(0)
C, d_h = 8, 8                                 # 特征通道数、注意力维度（单头，d_h 就是 Q、K 的维度）
feat = torch.randn(1, C, 2, 2)                # 图像特征 [B, C, H, W]
text = torch.randn(1, 3, 16)                  # 文本 token [B, 3, 16]（SD 里是 [B, 77, 768]）

W_q, W_k, W_v = torch.randn(C, d_h), torch.randn(16, d_h), torch.randn(16, d_h)
x = feat.flatten(2).transpose(1, 2)           # [B, HW, C] = [1, 4, 8]：每个位置是一个 token
Q = x @ W_q                                    # [1, 4, 8]  4 个图像位置的 query
K, V = text @ W_k, text @ W_v                  # [1, 3, 8]  3 个文本 token 的 key、value
A = (Q @ K.transpose(1, 2) / d_h ** 0.5).softmax(dim=-1)  # [1, 4, 3]
print(A[0].sum(dim=-1))                        # 每一行和为 1：每个位置在 3 个词上的分配
out = A @ V                                    # [1, 4, 8]  每个位置得到一份“加权的文本信息”
out = out.transpose(1, 2).reshape(1, d_h, 2, 2)  # 再变回特征图 [B, d_h, H, W]
```

注意力矩阵 `A` 的第 $$i$$ 行就是“第 $$i$$ 个像素位置该听哪个词的”。SD 里这个矩阵是 `[B, heads, HW, 77]`，把某一个词对应的那一列取出来、变回 $$H \times W$$，就能看到这个词在图上“管”哪片区域，Prompt-to-Prompt 等图像编辑方法就是在操作这张图。

#### 完整的 spatial cross-attention

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/spatial_cross_attention.png"><img src="/deep-learning/assets/stable-diffusion/spatial_cross_attention.png" alt="Spatial Cross Attention 流程图"></a>
<figcaption>Spatial cross-attention：图像特征展平成 H·W 个 token 作为 query，文本的 77 个向量作为 key 和 value。</figcaption>
</figure>

这是文本控制图像的唯一入口。把特征图的每个空间位置当成一个 token，作为 **query**；文本的 77 个向量作为 **key 和 value**：

$$
Q = X W_Q\ \ [B, HW, C],\qquad K = c\,W_K,\ \ V = c\,W_V\ \ [B, 77, C]
$$

<span id="eq-4"></span>

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\Big(\frac{Q K^\top}{\sqrt{d_h}}\Big) V
\tag{4}
$$

注意力矩阵是 `[B, heads, HW, 77]`：**每个空间位置在 77 个词上的一个概率分布**，决定这个位置从哪些词里取信息。多头时把 $$C$$ 拆成 $$h$$ 个头，每个头 $$d_h = C/h$$ 维（代码里的 `heads × head_dim`），上式对每个头分别计算。

```python
class SpatialCrossAttention(nn.Module):
    def __init__(self, channels, context_dim, num_heads=8):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads, self.head_dim = num_heads, channels // num_heads
        self.norm = group_norm(channels)
        self.to_q = nn.Linear(channels, channels, bias=False)       # 图像 → Q
        self.to_k = nn.Linear(context_dim, channels, bias=False)    # 文本 768 → K
        self.to_v = nn.Linear(context_dim, channels, bias=False)    # 文本 768 → V
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x, context):                # x: [B, C, H, W]，context: [B, L, D_text]
        B, C, H, W = x.shape
        L = context.shape[1]
        tokens = self.norm(x).flatten(2).transpose(1, 2)  # [B, C, H, W] → [B, HW, C]

        # 拆成多头：[B, N, C] → [B, N, heads, head_dim] → [B, heads, N, head_dim]
        q = self.to_q(tokens).view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(context).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(context).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # QKᵀ/√d_h，[B, heads, HW, L]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        weights = scores.softmax(dim=-1)  # 每个位置在 L 个词上归一化
        out = weights @ v                 # [B, heads, HW, head_dim]

        out = out.transpose(1, 2).reshape(B, H * W, C)                # 合并多头 → [B, HW, C]
        out = self.to_out(out)
        out = out.transpose(1, 2).reshape(B, C, H, W)  # 先换回 [B, C, HW] 再 reshape
        return x + out                                 # 残差，[B, C, H, W]
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 7–9 行（投影维度分离）**：`to_q` 把图像通道 $$C$$ 映射到 $$C$$，`to_k` / `to_v` 把文本维度 `context_dim`（768）映射到 $$C$$，使图像 query 与文本 key 落在同一个注意力子空间。
- **第 14 行（特征图展平）**：`flatten(2)` 把 `(H, W)` 合成 `HW`，再 `transpose(1, 2)` 变成 `[B, HW, C]`，确保每个空间位置是一个完整的 $$C$$ 维 token。
- **第 17–24 行（多头缩放点积）**：`scores` 的形状是 `[B, heads, HW, L]`，`softmax(dim=-1)` 在文本长度 $$L = 77$$ 上归一化，再右乘 `v` 得到每个空间位置的加权文本表示。
- **第 26–29 行（还原与残差）**：合并多头后先 `transpose(1, 2)` 回 `[B, C, HW]` 再 `reshape(B, C, H, W)`，最后加上原始输入 `x` 构成残差连接。

</details>

> **易错点**
>
> 1. **Q 来自图像，K、V 来自文本。** 反过来写 shape 也能对上（只要维度凑巧），但意思完全变了。`to_k`、`to_v` 的输入维度是文本的 768，不是图像的通道数。
> 2. **展平后要先 `transpose` 再 `reshape`。** `[B, C, H, W]` 直接 `reshape(B, HW, C)` 会把通道和空间位置混在一起，shape 对、结果错（[DDPM 篇 6.5 节](/deep-learning/ddpm-from-scratch/#65-可选在-bottleneck-加自注意力)同样的坑）。换回来时同理。
> 3. **softmax**（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）**在最后一维（77 个词）上做。** 每个空间位置在所有词上的权重和为 1，而不是每个词在所有位置上和为 1。
> 4. **cross-attention 比 self-attention 便宜得多。** 注意力矩阵是 $$HW \times 77$$；同分辨率的 self-attention 是 $$HW \times HW$$，在 $$64 \times 64$$ 上是 $$4096^2 \approx 1700$$ 万个元素，每个头一份。这也是 SD 1.5 的最高分辨率 attention 最吃显存的原因。
> 5. **真实的 SD 用的是 Spatial Transformer。** 每个 attention 位置其实是：GroupNorm → 1×1 投影 → [LayerNorm**（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）**→ **self-attention** → LayerNorm → **cross-attention** → LayerNorm → 前馈网络（GEGLU）] → 1×1 投影 → 残差（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）。这里只保留了最关键的 cross-attention。

### 6.6 DownBlock、MidBlock、UpBlock

把上面的模块组合成三种可复用的 block。每种 block 都在固定的分辨率上做“ResBlock + cross-attention”，区别在于数据怎么进出：

- **DownBlock**：处理完后**保存一份 skip 特征**，再按需下采样（`add_downsample`）。
- **MidBlock**：最低分辨率上的“ResBlock → attention → ResBlock”，不改变 shape。
- **UpBlock**：先把输入和对应分辨率的 skip **拼接**，再处理，最后按需上采样（`add_upsample`）。

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/down_block.png"><img src="/deep-learning/assets/stable-diffusion/down_block.png" alt="DownBlock 流程图"></a>
</figure>

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/mid_block.png"><img src="/deep-learning/assets/stable-diffusion/mid_block.png" alt="MidBlock 流程图"></a>
</figure>

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/up_block.png"><img src="/deep-learning/assets/stable-diffusion/up_block.png" alt="UpBlock 流程图"></a>
<figcaption>DownBlock、MidBlock、UpBlock 的手绘流程图（点击图片可查看大图）。</figcaption>
</figure>

图和下面代码有两处顺序上的差别，以代码为准：

- **DownBlock 里通道数在哪变。** 图中 ResBlock 不变通道，下采样时 $$C \to 2C$$；代码里是 ResBlock 把 `C_in` 变成 `C_out`，下采样只改分辨率。两者整体的 shape 变化一样，后一种和 Diffusers 的写法一致。
- **UpBlock 里先拼接还是先上采样。** 图中是“先上采样、再和 skip 拼接”，输出标的 `[B,2C,H/2,W/2]` 也应为 `[B,C,H,W]`；代码是“先和**同分辨率**的 skip 拼接、处理，最后再上采样”，这也是 Diffusers 的顺序。两种写法都能工作，区别只在 skip 和哪个分辨率的特征配对。

```python
class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim, context_dim, num_heads,
                 add_downsample=True):
        super().__init__()
        self.res_block = TimeResBlock(in_channels, out_channels, time_dim)
        self.attention = SpatialCrossAttention(out_channels, context_dim, num_heads)
        # 最后一个 block 不下采样
        self.downsample = Downsample(out_channels, out_channels) if add_downsample else None

    def forward(self, x, time_embedding, text_embeddings):     # x: [B, C_in, H, W]
        x = self.res_block(x, time_embedding)   # [B, C_out, H, W]
        x = self.attention(x, text_embeddings)  # [B, C_out, H, W]
        skip = x                                # 下采样之前保存，留给同分辨率的 UpBlock
        if self.downsample is not None:
            x = self.downsample(x)                             # [B, C_out, H/2, W/2]
        return x, skip

class MidBlock(nn.Module):
    def __init__(self, channels, time_dim, context_dim, num_heads):
        super().__init__()
        self.res_block1 = TimeResBlock(channels, channels, time_dim)
        self.attention = SpatialCrossAttention(channels, context_dim, num_heads)
        self.res_block2 = TimeResBlock(channels, channels, time_dim)

    def forward(self, x, time_embedding, text_embeddings):     # shape 不变
        x = self.res_block1(x, time_embedding)
        x = self.attention(x, text_embeddings)
        return self.res_block2(x, time_embedding)

class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, time_dim, context_dim,
                 num_heads, add_upsample=True):
        super().__init__()
        # 输入是拼接后的通道数
        self.res_block = TimeResBlock(in_channels + skip_channels, out_channels, time_dim)
        self.attention = SpatialCrossAttention(out_channels, context_dim, num_heads)
        # 最后一个 block 不上采样
        self.upsample = Upsample(out_channels, out_channels) if add_upsample else None

    def forward(self, x, skip, time_embedding, text_embeddings):   # x、skip 的 H、W 必须相同
        x = torch.cat([x, skip], dim=1)                        # [B, C_in + C_skip, H, W]
        x = self.res_block(x, time_embedding)                  # [B, C_out, H, W]
        x = self.attention(x, text_embeddings)                 # [B, C_out, H, W]
        if self.upsample is not None:
            x = self.upsample(x)                               # [B, C_out, 2H, 2W]
        return x
```

### 6.7 拼成完整的 U-Net

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/unet_overview.png"><img src="/deep-learning/assets/stable-diffusion/unet_overview.png" alt="Stable Diffusion U-Net 总流程图"></a>
<figcaption>以 4 个分辨率层级为例的完整 U-Net：红色虚线是时间向量，灰色虚线是文本条件，横向箭头是 skip 连接。图中 x_skip4 的 shape 应为 [B,4C,H/8,W/8]（DownBlock4 不下采样，skip 和它的输出同分辨率）。</figcaption>
</figure>

用 `channel_multipliers` 同时决定层级数和每层的通道数。$$N$$ 个分辨率层级就有 $$N$$ 个 DownBlock 和 $$N$$ 个 UpBlock，但**只有前 $$N-1$$ 个会下采样、上采样**：最后一个 DownBlock 和第一个 UpBlock 都在最低分辨率上。

```python
class ConditionalUNet(nn.Module):
    def __init__(self, latent_channels=4, base_channels=64, channel_multipliers=(1, 2, 4, 4),
                 context_dim=768, num_heads=8):
        super().__init__()
        chs = [base_channels * m for m in channel_multipliers]     # 例如 [64, 128, 256, 256]
        n = len(chs)
        self.num_sampling_operations = n - 1
        time_dim = base_channels * 4
        self.time_encoder = TimestepEncoder(base_channels, time_dim)
        self.input_conv = nn.Conv2d(latent_channels, chs[0], 3, padding=1)

        # 下行：第 i 个 block 输出 chs[i]，只有最后一个不下采样
        self.down_blocks = nn.ModuleList([
            DownBlock(chs[max(i - 1, 0)], chs[i], time_dim, context_dim, num_heads,
                      add_downsample=i < n - 1)
            for i in range(n)
        ])
        self.mid_block = MidBlock(chs[-1], time_dim, context_dim, num_heads)
        # 上行：按分辨率从低到高，第 i 层的输入来自更深一层（最深一层来自 mid），skip 来自同一层
        self.up_blocks = nn.ModuleList([
            UpBlock(chs[min(i + 1, n - 1)], chs[i], chs[i], time_dim, context_dim, num_heads,
                    add_upsample=i > 0)
            for i in reversed(range(n))
        ])
        self.output_norm = group_norm(chs[0])
        self.output_conv = nn.Conv2d(chs[0], latent_channels, 3, padding=1)

    def forward(self, noisy_latent, timesteps, text_embeddings):
        # noisy_latent: [B, 4, H, W]，timesteps: [B]，text_embeddings: [B, L, 768]
        factor = 2 ** self.num_sampling_operations
        assert noisy_latent.shape[-1] % factor == 0 and noisy_latent.shape[-2] % factor == 0
        t_emb = self.time_encoder(timesteps)  # [B, time_dim]，所有 block 共用
        x = self.input_conv(noisy_latent)     # [B, chs[0], H, W]

        skips = []
        for block in self.down_blocks:                             # 每个 DownBlock 存一个 skip
            x, skip = block(x, t_emb, text_embeddings)
            skips.append(skip)
        x = self.mid_block(x, t_emb, text_embeddings)  # [B, chs[-1], H/2^(n-1), W/2^(n-1)]
        for block, skip in zip(self.up_blocks, reversed(skips)):  # 倒序取出，分辨率一一对应
            x = block(x, skip, t_emb, text_embeddings)
        return self.output_conv(F.silu(self.output_norm(x)))       # [B, 4, H, W]
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 12–23 行（对称层级构造）**：`down_blocks` 从浅到深构建，只有前 $$n-1$$ 个做 2 倍下采样；`up_blocks` 按 `reversed(range(n))` 从深到浅构建，只有分辨率高于最低层的 $$n-1$$ 个做 2 倍上采样，且每个 `UpBlock` 的输入通道是“上一层输出通道 + 同层 skip 通道”。
- **第 29–30 行（尺寸整除校验）**：因为总共做 $$n-1$$ 次 2 倍下采样，输入的高宽必须能被 $$2^{n-1}$$ 整除，提前 `assert` 比在上采样 `torch.cat` 时才报错更易排查。
- **第 34–40 行（skip 栈配对）**：下行把每个 `DownBlock` 下采样前的特征依次压入 `skips`，经过 `mid_block` 后用 `reversed(skips)` 倒序弹出，保证每个 `UpBlock` 拼接到的都是同分辨率特征。

</details>

以 `base_channels=64`、`channel_multipliers=(1, 2, 4, 4)`、输入 `[B, 4, 64, 64]` 为例，shape 的变化是：

```text
input_conv          [B,   4, 64, 64] → [B,  64, 64, 64]
DownBlock 1         → skip1 [B,  64, 64, 64]，下采样 → [B,  64, 32, 32]
DownBlock 2         → skip2 [B, 128, 32, 32]，下采样 → [B, 128, 16, 16]
DownBlock 3         → skip3 [B, 256, 16, 16]，下采样 → [B, 256,  8,  8]
DownBlock 4         → skip4 [B, 256,  8,  8]，不下采样 → [B, 256,  8,  8]
MidBlock                                          → [B, 256,  8,  8]
UpBlock (+skip4)    cat [B, 512, 8, 8]   → [B, 256,  8,  8]，上采样 → [B, 256, 16, 16]
UpBlock (+skip3)    cat [B, 512, 16, 16] → [B, 256, 16, 16]，上采样 → [B, 256, 32, 32]
UpBlock (+skip2)    cat [B, 384, 32, 32] → [B, 128, 32, 32]，上采样 → [B, 128, 64, 64]
UpBlock (+skip1)    cat [B, 192, 64, 64] → [B,  64, 64, 64]，不上采样
output_conv                                       → [B,   4, 64, 64]
```

> **易错点**
>
> 1. **skip 要倒序取出。** 最先保存的 skip1 是最高分辨率的，要留给最后一个 UpBlock。用 `reversed(skips)` 或者栈的 `pop()`。
> 2. **UpBlock 的输入通道数是“上一层输出 + skip”。** 漏算 skip 的通道，`TimeResBlock` 的第一个卷积会报通道不匹配。
> 3. **latent 尺寸要能被 $$2^{N-1}$$ 整除。** 这个教学版上采样时固定放大 2 倍，尺寸不整除时某次下采样会向上取整，上采样回来和 skip 的尺寸对不上，`torch.cat` 报错，所以 `forward` 开头先 assert。按这个实现，SD 1.5 的 3 次下采样要求 latent 能被 8 整除，也就是图像尺寸是 64 的倍数。Diffusers 的 `UNet2DConditionModel` 在尺寸不整除时把 skip 的尺寸传给上采样层（`upsample_size`），直接插值到对应大小，所以官方 pipeline 只要求图像是 8 的倍数（[9.3 节](#93-用-diffusers-直接跑)）。
> 4. **“最后一个 block 不采样”不等于“它什么也不做”。** 它照样有 ResBlock 和 attention，只是保持分辨率。
> 5. **GroupNorm(32) 要求通道数能被 32 整除**，cross-attention 要求通道数能被头数整除。`base_channels` 不要随便取。

### 6.8 教学版和真实 SD 1.5 U-Net 的区别

真实的 SD 1.5 U-Net（约 8.6 亿参数）拓扑和上面一样，主要差在规模和每个 block 里的层数（[第 7 节](#7-精确的-sd-15-u-net逐模块实现)逐个模块实现）：

| | 本文教学版 | SD 1.5 |
|---|---|---|
| 每层通道数 | `base × (1, 2, 4, 4)` | `(320, 640, 1280, 1280)` |
| 时间向量维度 | `4 × base` | 1280 |
| 每个 block 里的层数 | 1 个 ResBlock + 1 个 attention | 下行每个 block 2 组 ResBlock + Transformer；上行每个 block 3 组 |
| 哪些 block 有 attention | 全部 | 最低分辨率（8×8）的 DownBlock 4 和 UpBlock 1 没有 cross-attention；MidBlock 有 |
| skip 数量 | 每个 DownBlock 1 个，共 4 个 | 每个 ResBlock 输出和每次下采样输出都存，加上输入卷积，共 12 个；上行 12 个 ResBlock 各取一个 |
| attention 结构 | 只有 cross-attention | Spatial Transformer：self-attention + cross-attention + 前馈网络 |
| 注意力头 | 8 个头 | 8 个头（配置里的字段名是 `attention_head_dim=8`，实际含义是头数，这是一个有名的历史命名错误） |

如果只是想用预训练的 U-Net，不需要自己写，直接 `UNet2DConditionModel.from_pretrained(..., subfolder="unet")`，调用约定和上面的教学版完全一样：

```python
predicted_noise = unet(
    sample=noisy_latents,                    # [B, 4, 64, 64]
    timestep=t,                              # [B] 或标量
    encoder_hidden_states=text_embeddings,   # [B, 77, 768]
).sample                                     # [B, 4, 64, 64]
```

## 7. 精确的 SD 1.5 U-Net：逐模块实现

[第 6 节](#6-u-net带时间和文本条件的去噪网络)的教学版只保留了信息流。这一节把每个模块换成 **SD 1.5 里真实的结构**：ResBlock 多了 dropout**（见[神经网络基础第 3.3 节](/deep-learning/nn-basics/#33-正则化与-train--eval-模式)）**，attention 位置换成完整的 Spatial Transformer（self-attention + cross-attention + 前馈网络），每个 DownBlock 有 2 层、每个 UpBlock 有 3 层，一共 12 条 skip。拼起来的网络参数量是 **859,520,964**，和官方 `UNet2DConditionModel` 的 SD 1.5 权重逐个数字相同（[7.8 节](#78-拼成完整的-sd15unet)末尾验证）。 [[2]](#ref-2)[[3]](#ref-3)

模块之间的包含关系：

```text
SD15UNet
├── 时间编码：正弦 [B,320] → MLP → temb [B,1280]（6.2 节）
├── conv_in：[B,4,64,64] → [B,320,64,64]
├── 4 × SD15DownBlock ─┬─ ResnetBlock2D（7.1）
├── SD15MidBlock       ├─ SpatialTransformer（7.4）
├── 4 × SD15UpBlock    │    └─ BasicTransformerBlock（7.3）
│                      │         ├─ Attention：self（7.2）
│                      │         ├─ Attention：cross（7.2）
│                      │         └─ FeedForward（GEGLU，7.3）
│                      └─ Downsample / Upsample（6.4）
└── GroupNorm → SiLU → conv_out：[B,320,64,64] → [B,4,64,64]
```

下面的代码沿用[第 6 节](#6-u-net带时间和文本条件的去噪网络)的 import、`sinusoidal_timestep_embedding`、`Downsample`、`Upsample`；类名加了 `SD15` 前缀，和[第 6 节](#6-u-net带时间和文本条件的去噪网络)的教学版区分开。

### 7.1 ResnetBlock2D

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_resnet_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_resnet_block.png" alt="ResnetBlock2D 流程图"></a>
<figcaption>ResnetBlock2D。上方虚线框表示 time embedding 的来历（整个网络只算一次），橙色框是这个 block 的输入。</figcaption>
</figure>

和 [6.3 节](#63-timeresblock把时间注入特征图)的 TimeResBlock 只差一个 dropout，公式是：

$$
h = \operatorname{Conv}_1\big(\operatorname{SiLU}(\operatorname{GN}_1(x))\big) + W_t\,\operatorname{SiLU}(\text{temb})
$$

$$
y = \operatorname{Conv}_2\big(\operatorname{Dropout}(\operatorname{SiLU}(\operatorname{GN}_2(h)))\big) + \operatorname{shortcut}(x)
$$

```python
class ResnetBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, temb_dim=1280, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-5)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_emb_proj = nn.Linear(temb_dim, out_channels)       # W_t：1280 → 当前通道数
        self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-5)
        self.dropout = nn.Dropout(dropout)                           # SD 1.5 训练时为 0
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.conv_shortcut = (nn.Identity() if in_channels == out_channels
                              # 通道变了才用 1×1 卷积
                              else nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, temb):                      # x: [B, C_in, H, W]，temb: [B, 1280]
        h = self.conv1(F.silu(self.norm1(x)))  # [B, C_out, H, W]
        # + W_t·SiLU(temb)，广播到 H×W
        h = h + self.time_emb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))           # [B, C_out, H, W]
        return h + self.conv_shortcut(x)                               # 残差
```

> **易错点**
>
> 1. **`temb` 的 1280 维和特征通道数没有关系。** 所有 ResBlock 共用同一个 `temb [B, 1280]`，每个 ResBlock 用自己的 `time_emb_proj` 投影到自己的 320 / 640 / 1280 个通道。
> 2. **时间偏置加在第一个卷积之后、第二个 GroupNorm 之前。** 加在输入上或者最后的残差上，网络也能训练，但已经不是 SD 的结构，权重加载不进来。
> 3. **skip 拼接不是 ResBlock 的事。** UpBlock 里“拼接后通道数变多”由 UpBlock 负责，ResBlock 只看到一个 `C_in` 更大的输入，靠 `conv_shortcut` 对齐残差。

### 7.2 多头注意力：self 和 cross 是同一个类

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_attention.png"><img src="/deep-learning/assets/stable-diffusion/sd15_attention.png" alt="多头注意力流程图"></a>
<figcaption>多头注意力（图中名为 CrossAttnBlock）。x 是 N 个图像 token，context 是 M 个文本 token；不传 context 时 K、V 也来自 x，就是 self-attention。</figcaption>
</figure>

[6.5 节](#65-spatial-cross-attention把文本注入特征图)把 GroupNorm、展平和残差都写在了 attention 里面。真实结构把它拆开：这里的 `Attention` 只处理 token 序列 `[B, N, C]`，**self-attention 和 cross-attention 用同一个类**，区别只是 K、V 从哪来：

$$
Q = x W_Q\ [B, N, C],\qquad K = s W_K,\ V = s W_V\ [B, M, C],\qquad
s = \begin{cases} x & \text{self-attention}\ (M = N) \\ c & \text{cross-attention}\ (M = 77) \end{cases}
$$

```python
class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, num_heads=8):
        super().__init__()
        context_dim = context_dim or query_dim               # 不给就是 self-attention
        self.num_heads, self.head_dim = num_heads, query_dim // num_heads
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, query_dim, bias=False)
        self.to_out = nn.Linear(query_dim, query_dim)

    def split_heads(self, t):  # [B, N, C] → [B, heads, N, head_dim]
        B, N, _ = t.shape
        return t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, context=None):  # x: [B, N, C]，context: [B, M, C_ctx] 或 None
        source = x if context is None else context
        q = self.split_heads(self.to_q(x))                     # Q，[B, h, N, d]
        k = self.split_heads(self.to_k(source))                # K，[B, h, M, d]
        v = self.split_heads(self.to_v(source))                # V，[B, h, M, d]
        # [B, h, N, M]
        weights = (q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)).softmax(dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(x.shape)   # 合并多头 → [B, N, C]
        return self.to_out(out)
```

> **易错点**
>
> 1. **SD 1.5 的头数固定是 8，`head_dim` 随通道变。** 320 / 640 / 1280 通道对应 `head_dim` 40 / 80 / 160。配置里叫 `attention_head_dim=8`，实际是头数（[6.8 节](#68-教学版和真实-sd-15-u-net-的区别)）；SD 2.x 改成了固定 `head_dim=64`，头数随通道变。
> 2. **Q、K、V 没有 bias，输出投影有。** 加载权重时 key 名对不上，多半是这里。
> 3. **最高分辨率的 self-attention 最贵。** $$64 \times 64$$ 特征图上 $$N = 4096$$，注意力矩阵每个头 $$4096^2$$；cross-attention 只有 $$4096 \times 77$$。xFormers、`scaled_dot_product_attention` 这类加速主要省的就是这里。

### 7.3 前馈网络（GEGLU）和 BasicTransformerBlock

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_feedforward.png"><img src="/deep-learning/assets/stable-diffusion/sd15_feedforward.png" alt="FeedForward 流程图"></a>
<figcaption>FeedForward：一个线性层同时输出 value 和 gate，value 逐元素乘 GELU(gate)，再投影回 C。</figcaption>
</figure>

前馈网络用的是 **GEGLU**（GELU-gated linear unit）。先回顾两个激活函数：

- **GELU**（Gaussian Error Linear Unit，见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)）：$$\operatorname{GELU}(x) = x\,\Phi(x)$$，$$\Phi$$ 是标准正态分布的 CDF。和 ReLU 的硬截断不同，它平滑地压低较小或负的输入，保留较大的正输入。
- **GLU**（Gated Linear Unit）：一个线性层输出两半 $$[v, g]$$，结果是 $$v \odot \sigma(g)$$。$$\sigma(g) \in (0, 1)$$ 像一个软开关，决定 value 的每一维通过多少。

GEGLU 把 sigmoid 换成 GELU：

$$
[v, g] = W x + b,\qquad \operatorname{GEGLU}(x) = v \odot \operatorname{GELU}(g),\qquad
\operatorname{FF}(x) = W_2\,\operatorname{GEGLU}(x)
$$

value 是要传下去的内容，gate 根据当前输入决定每一维关掉、保留还是放大。例如 value $$= [2, -1, 3]$$、$$\operatorname{GELU}(g) \approx [0, 0, 1.95]$$，输出约为 $$[0, 0, 5.85]$$：前两维被关掉，第三维被放大。和 sigmoid 门不同，GELU 门不限于 $$(0, 1)$$，可以放大，也可以取很小的负值（最小约 $$-0.17$$）。

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_transformer_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_transformer_block.png" alt="BasicTransformerBlock 流程图"></a>
<figcaption>BasicTransformerBlock：第一个 attention 是 self-attention（图中 context 留空），第二个是 cross-attention，然后是前馈网络；三处都是 LayerNorm 在前、残差在后（pre-norm）。</figcaption>
</figure>

$$
x \leftarrow x + \operatorname{SelfAttn}(\operatorname{LN}_1(x)),\qquad
x \leftarrow x + \operatorname{CrossAttn}(\operatorname{LN}_2(x),\ c),\qquad
x \leftarrow x + \operatorname{FF}(\operatorname{LN}_3(x))
$$

```python
class GEGLU(nn.Module):
    def __init__(self, dim, inner_dim):
        super().__init__()
        self.proj = nn.Linear(dim, inner_dim * 2)            # 一次算出 [v, g]

    def forward(self, x):                                   # [B, N, C] → [B, N, inner]
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * F.gelu(gate)                         # v ⊙ GELU(g)

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(GEGLU(dim, dim * mult), nn.Dropout(0.0),
                                 nn.Linear(dim * mult, dim))

    def forward(self, x):                                   # [B, N, C] → [B, N, C]
        return self.net(x)

class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, context_dim=768, num_heads=8):
        super().__init__()
        self.norm1, self.attn1 = nn.LayerNorm(dim), Attention(dim, None, num_heads)  # self
        # cross
        self.norm2, self.attn2 = nn.LayerNorm(dim), Attention(dim, context_dim, num_heads)
        self.norm3, self.ff = nn.LayerNorm(dim), FeedForward(dim)

    def forward(self, x, context):                  # x: [B, HW, C]，context: [B, 77, 768]
        x = x + self.attn1(self.norm1(x))           # 图像 token 之间互相看
        x = x + self.attn2(self.norm2(x), context)  # 图像 token 去读文本
        x = x + self.ff(self.norm3(x))              # 逐 token 的非线性变换
        return x
```

> **易错点**
>
> 1. **GEGLU 的线性层输出是 `2 × inner_dim`。** `inner_dim = 4C`，所以 `proj` 是 $$C \to 8C$$，再 `chunk` 成两半；第二个线性层是 $$4C \to C$$。按普通 MLP 写成 $$C \to 4C$$，参数量和权重 shape 都对不上。
> 2. **GELU 不是“大于等于”（greater than or equal to）的缩写**，是 Gaussian Error Linear Unit。
> 3. **前馈网络在每个 token 上独立计算**，token 之间的信息交换只发生在两个 attention 里。

### 7.4 SpatialTransformer：在特征图和 token 序列之间转换

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_spatial_transformer.png"><img src="/deep-learning/assets/stable-diffusion/sd15_spatial_transformer.png" alt="SpatialTransformer 流程图"></a>
<figcaption>SpatialTransformer：GroupNorm 和 1×1 投影后展平成 H·W 个 token，过一个 BasicTransformerBlock，再变回特征图、投影、加残差。图中的 Linear 在 SD 1.5 里实现为 1×1 卷积，两者等价。</figcaption>
</figure>

```python
class SpatialTransformer(nn.Module):
    def __init__(self, channels, context_dim=768, num_heads=8):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels, eps=1e-6)
        self.proj_in = nn.Conv2d(channels, channels, 1)      # 1×1 卷积 = 逐位置的线性层
        self.transformer_blocks = nn.ModuleList([BasicTransformerBlock(channels, context_dim,
                                                                       num_heads)])
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x, context):  # x: [B, C, H, W]，context: [B, 77, 768]
        B, C, H, W = x.shape
        h = self.proj_in(self.norm(x))                       # [B, C, H, W]
        h = h.flatten(2).transpose(1, 2)                     # [B, HW, C]：每个位置一个 token
        for block in self.transformer_blocks:
            h = block(h, context)                            # [B, HW, C]
        h = h.transpose(1, 2).reshape(B, C, H, W)            # 先换回 [B, C, HW] 再 reshape
        return x + self.proj_out(h)                          # 残差，[B, C, H, W]
```

> **易错点**
>
> 1. **SD 1.5 里每个 SpatialTransformer 只有 1 个 BasicTransformerBlock**（`transformer_layers_per_block=1`）。SDXL 在低分辨率上堆到 10 个，这是它参数量大的主要原因之一。
> 2. **`proj_in`/`proj_out` 在 SD 1.5 是 1×1 卷积，在 SD 2.x 是 `nn.Linear`**（`use_linear_projection=True`）。数学上等价，但权重 shape 不同（`[C, C, 1, 1]` 和 `[C, C]`），互相加载时要 reshape。
> 3. **这里的 GroupNorm 的 eps 是 `1e-6`，ResBlock 里是 `1e-5`。** 照抄权重时细节要一致，否则输出会有小偏差。

### 7.5 SD15DownBlock：2 层，存 2～3 条 skip

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_down_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_down_block.png" alt="SD 1.5 DownBlock 流程图"></a>
<figcaption>SD 1.5 的 DownBlock：(ResnetBlock2D → SpatialTransformer) 重复 2 次，每次的输出都存为 skip；再下采样，下采样的输出也存。最后一个 block 没有下采样，也就没有第 3 条 skip。图中通道写的是 C → 2C，实际只有 DownBlock 2、3 翻倍（320→640→1280），DownBlock 1、4 不变；DownBlock 4 没有 SpatialTransformer。</figcaption>
</figure>

```python
class SD15DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, has_attention=True, add_downsample=True,
                 num_layers=2):
        super().__init__()
        self.resnets = nn.ModuleList([  # 只有第 1 个 ResBlock 改通道
            ResnetBlock2D(in_channels if i == 0 else out_channels, out_channels)
            for i in range(num_layers)
        ])
        self.attentions = nn.ModuleList([
            SpatialTransformer(out_channels) for _ in range(num_layers)
        ]) if has_attention else None
        self.downsample = Downsample(out_channels, out_channels) if add_downsample else None

    def forward(self, x, temb, context):              # x: [B, C_in, H, W]
        skips = []
        for i, resnet in enumerate(self.resnets):
            x = resnet(x, temb)                                       # [B, C_out, H, W]
            if self.attentions is not None:
                x = self.attentions[i](x, context)
            skips.append(x)                                           # 每层的输出都存
        if self.downsample is not None:
            x = self.downsample(x)                                    # [B, C_out, H/2, W/2]
            skips.append(x)                                           # 下采样的输出也存
        return x, skips
```

加上 `conv_in` 的输出，编码器一共往栈里压 **1 + 3 + 3 + 3 + 2 = 12** 条 skip（$$512 \times 512$$ 输入）：

| 顺序 | 来源 | shape |
|---|---|---|
| 1 | `conv_in` | `[B, 320, 64, 64]` |
| 2、3 | DownBlock 1 的第 1、2 层 | `[B, 320, 64, 64]` |
| 4 | DownBlock 1 的下采样 | `[B, 320, 32, 32]` |
| 5、6 | DownBlock 2 的第 1、2 层 | `[B, 640, 32, 32]` |
| 7 | DownBlock 2 的下采样 | `[B, 640, 16, 16]` |
| 8、9 | DownBlock 3 的第 1、2 层 | `[B, 1280, 16, 16]` |
| 10 | DownBlock 3 的下采样 | `[B, 1280, 8, 8]` |
| 11、12 | DownBlock 4 的第 1、2 层（无 attention） | `[B, 1280, 8, 8]` |

换个角度看：**每个分辨率上都有 3 条 skip**，1 条是“进入这个分辨率时的特征”（`conv_in` 或上一个 block 的下采样输出），2 条是这个分辨率上两层的输出。这正好让每个 UpBlock 能在同一个分辨率上取 3 条。

### 7.6 SD15UpBlock：3 层，每层取 1 条 skip

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_up_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_up_block.png" alt="SD 1.5 UpBlock 流程图"></a>
<figcaption>SD 1.5 的 UpBlock：(拼接一条 skip → ResnetBlock2D → SpatialTransformer) 重复 3 次，最后上采样（最后一个 block 不上采样）。图中通道写的是 C → C/2，实际最深的两个 UpBlock 保持 1280，后两个是 1280→640、640→320；最深的 UpBlock 没有 SpatialTransformer。</figcaption>
</figure>

UpBlock 比 DownBlock 多一层：每层先 `pop()` 一条 skip、沿通道拼接，再过 ResBlock 和 SpatialTransformer。4 个 UpBlock × 3 层正好用完 12 条 skip。

```python
class SD15UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, has_attention=True,
                 add_upsample=True):
        super().__init__()
        self.resnets = nn.ModuleList()
        for i, c_skip in enumerate(skip_channels):  # skip_channels：3 次 pop 的通道数
            c_x = in_channels if i == 0 else out_channels
            # 输入是拼接后的通道数
            self.resnets.append(ResnetBlock2D(c_x + c_skip, out_channels))
        self.attentions = nn.ModuleList([
            SpatialTransformer(out_channels) for _ in skip_channels
        ]) if has_attention else None
        self.upsample = Upsample(out_channels, out_channels) if add_upsample else None

    def forward(self, x, skips, temb, context):       # skips：编码器的栈，这里会被 pop 3 次
        for i, resnet in enumerate(self.resnets):
            skip = skips.pop()                                        # 后进先出
            x = torch.cat([x, skip], dim=1)                           # H、W 必须相同，通道相加
            x = resnet(x, temb)                                       # [B, C_out, H, W]
            if self.attentions is not None:
                x = self.attentions[i](x, context)
        if self.upsample is not None:
            x = self.upsample(x)                                      # 整个 block 最后才上采样
        return x
```

12 次 `pop()` 的完整过程（“拼接后”是送进 ResBlock 的通道数）：

| UpBlock（分辨率） | 依次取出的 skip | 拼接后 | ResBlock 后 |
|---|---|---|---|
| 1（8×8） | 12、11、10：`1280, 1280, 1280` | 2560, 2560, 2560 | 1280 |
| 2（16×16） | 9、8、7：`1280, 1280, 640` | 2560, 2560, 1920 | 1280 |
| 3（32×32） | 6、5、4：`640, 640, 320` | 1920, 1280, 960 | 640 |
| 4（64×64） | 3、2、1：`320, 320, 320` | 960, 640, 640 | 320 |

例如 UpBlock 3 的第 1 层：输入来自 UpBlock 2（1280 通道，已上采样到 32×32），拼上 640 通道的 skip 6，是 1920；ResBlock 把它压到 640。之后两层的输入都是 640。

### 7.7 SD15MidBlock

最低分辨率上的 ResBlock → SpatialTransformer → ResBlock，不改 shape：

```python
class SD15MidBlock(nn.Module):
    def __init__(self, channels=1280):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(channels, channels),
                                      ResnetBlock2D(channels, channels)])
        self.attentions = nn.ModuleList([SpatialTransformer(channels)])

    def forward(self, x, temb, context):             # [B, 1280, 8, 8] → [B, 1280, 8, 8]
        x = self.resnets[0](x, temb)
        x = self.attentions[0](x, context)
        return self.resnets[1](x, temb)
```

> **易错点**
>
> 1. **skip 用栈，后进先出。** 最先压进去的 `conv_in` 输出最后才被用到，给最后一个 UpBlock 的最后一层。
> 2. **每次拼接只要求 H、W 相同，通道可以不同**（例如 1280 + 640）。本文的 `SD15UNet` 和教学版一样固定放大 2 倍，分辨率对不上通常是 latent 尺寸不能被 8 整除。
> 3. **DownBlock 每层后存 skip，UpBlock 每层前取 skip。** 只在 block 的边界存取（[第 6 节](#6-u-net带时间和文本条件的去噪网络)教学版的做法）也能训练，但 skip 数量和权重 shape 都和 SD 不同。
> 4. **最深的一对 block 没有 attention**（DownBlock 4、UpBlock 1，Diffusers 里叫 `DownBlock2D`、`UpBlock2D`），带 attention 的叫 `CrossAttnDownBlock2D`、`CrossAttnUpBlock2D`。MidBlock 有 attention。

### 7.8 拼成完整的 SD15UNet

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_unet.png"><img src="/deep-learning/assets/stable-diffusion/sd15_unet.png" alt="SD 1.5 完整 U-Net 流程图"></a>
<figcaption>完整的 SD 1.5 U-Net：红色虚线是 time embedding（图中 t_dim = 320，4·t_dim = 1280），灰色虚线是文本条件，横向箭头标出了 12 条 skip 的分组。图中 UpBlock 按分辨率编号（UpBlock4 最深、最先执行），和正文按执行顺序的编号相反。</figcaption>
</figure>

| block | 通道（输入 → 输出） | 分辨率 | attention | 结尾 |
|---|---|---|---|---|
| DownBlock 1 | 320 → 320 | 64×64 | 有 | 下采样 |
| DownBlock 2 | 320 → 640 | 32×32 | 有 | 下采样 |
| DownBlock 3 | 640 → 1280 | 16×16 | 有 | 下采样 |
| DownBlock 4 | 1280 → 1280 | 8×8 | 无 | — |
| MidBlock | 1280 → 1280 | 8×8 | 有 | — |
| UpBlock 1 | 1280 → 1280 | 8×8 | 无 | 上采样 |
| UpBlock 2 | 1280 → 1280 | 16×16 | 有 | 上采样 |
| UpBlock 3 | 1280 → 640 | 32×32 | 有 | 上采样 |
| UpBlock 4 | 640 → 320 | 64×64 | 有 | — |

```python
class SD15UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_mlp = nn.Sequential(                        # 正弦编码 320 → temb 1280
            nn.Linear(320, 1280), nn.SiLU(), nn.Linear(1280, 1280))
        self.conv_in = nn.Conv2d(4, 320, 3, padding=1)
        self.down_blocks = nn.ModuleList([
            SD15DownBlock(320, 320),
            SD15DownBlock(320, 640),
            SD15DownBlock(640, 1280),
            SD15DownBlock(1280, 1280, has_attention=False, add_downsample=False),
        ])
        self.mid_block = SD15MidBlock(1280)
        self.up_blocks = nn.ModuleList([              # skip_channels 按 pop 的顺序写
            SD15UpBlock(1280, 1280, [1280, 1280, 1280], has_attention=False),
            SD15UpBlock(1280, 1280, [1280, 1280, 640]),
            SD15UpBlock(1280, 640, [640, 640, 320]),
            SD15UpBlock(640, 320, [320, 320, 320], add_upsample=False),
        ])
        self.conv_norm_out = nn.GroupNorm(32, 320, eps=1e-5)
        self.conv_out = nn.Conv2d(320, 4, 3, padding=1)

    def forward(self, sample, timesteps, encoder_hidden_states):
        # sample: [B, 4, h, w]，timesteps: [B] 或标量，encoder_hidden_states: [B, 77, 768]
        timesteps = torch.as_tensor(timesteps,
                                    device=sample.device).reshape(-1).expand(sample.shape[0])
        # [B, 1280]
        temb = self.time_mlp(sinusoidal_timestep_embedding(timesteps, 320).to(sample.dtype))

        x = self.conv_in(sample)                                       # [B, 320, h, w]
        skips = [x]                                                    # 第 1 条 skip
        for block in self.down_blocks:
            x, new_skips = block(x, temb, encoder_hidden_states)
            skips.extend(new_skips)                                    # 3 + 3 + 3 + 2
        assert len(skips) == 12

        x = self.mid_block(x, temb, encoder_hidden_states)             # [B, 1280, h/8, w/8]
        for block in self.up_blocks:
            x = block(x, skips, temb, encoder_hidden_states)           # 每个 block pop 3 条
        assert not skips                                               # 12 条正好用完
        return self.conv_out(F.silu(self.conv_norm_out(x)))           # [B, 4, h, w]
```

在 $$64 \times 64$$ 的 latent 上完整跑一遍很吃内存（最高分辨率的 self-attention），检查结构时用小一点的 latent 就够了，拓扑和通道数不变：

```python
sd15 = SD15UNet().eval()
print(sum(p.numel() for p in sd15.parameters()))  # 859520964，和官方 SD 1.5 U-Net 相同
with torch.no_grad():
    out = sd15(torch.randn(1, 4, 16, 16), torch.tensor([500]), torch.randn(1, 77, 768))
print(out.shape)                                            # torch.Size([1, 4, 16, 16])
```

参数量能逐位对上，说明每个模块的层数、通道、bias 都和官方一致；只是参数的命名（state dict 的 key）没有完全照抄，不能直接加载官方权重。

> **易错点**
>
> 1. **参数主要在低分辨率。** 1280 通道的 block（DownBlock 3、4，MidBlock，UpBlock 1、2）占了大部分参数；计算量则相反，集中在 64×64 的高分辨率 attention 上。
> 2. **时间步要扩展到 batch 大小。** 推理时 scheduler 给的是一个标量 `t`，而 CFG 下 batch 是 $$2B$$，这里用 `reshape(-1).expand(B)` 统一成 `[B]`。
> 3. **正弦编码的细节要和权重一致。** SD 1.5 是 cos 在前、频率分母用 $$D/2$$（Diffusers 里 `flip_sin_to_cos=True`、`freq_shift=0`），[6.2 节](#62-时间步编码)的函数正好如此。

## 8. 训练一步

训练只更新 U-Net，目标和 DDPM 完全相同，只是换成了 latent 和带文本条件的网络：

<span id="eq-5"></span>

$$
\mathcal{L} = \mathbb{E}_{x,\,y,\,t,\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,z_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t,\ c(y)\big)\big\rVert^2\Big],\qquad z_0 = 0.18215 \cdot E(x)
\tag{5}
$$

其中 $$y$$ 是图像配的文字描述。为了推理时能用 CFG，训练时以 10% 的概率把描述换成空字符串，让同一个 U-Net 同时学会有条件和无条件的预测（[DDPM 篇第 10 节](/deep-learning/ddpm-from-scratch/#10-条件生成与-classifier-free-guidance)）。

```python
def stable_diffusion_training_step(images, prompts, tokenizer, text_encoder, vae, unet,
                                   noise_scheduler, optimizer, device,
                                   condition_dropout_prob=0.1):
    # 1. 冻结的 VAE：[B, 3, 512, 512] → z0 [B, 4, 64, 64]（已乘 scaling factor）
    latents = encode_images(images, vae, sample_posterior=True)

    # 2. 每张图随机一个 t 和一份噪声，一步加噪：z_t = √ᾱ_t z0 + √(1−ᾱ_t) ε
    noise = torch.randn_like(latents)  # ε，[B, 4, 64, 64]
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                              (latents.shape[0],), device=latents.device)          # [B]
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)           # z_t

    # 3. 10% 的描述换成空串（CFG 的无条件分支），再用冻结的 CLIP 编码
    drop = torch.rand(len(prompts)) < condition_dropout_prob
    prompts = ["" if d else p for d, p in zip(drop.tolist(), prompts)]
    # c，[B, 77, 768]
    text_embeddings = encode_prompts(prompts, tokenizer, text_encoder, device)

    # 4. 预测噪声，MSE，只更新 U-Net
    pred = unet(noisy_latents, timesteps, encoder_hidden_states=text_embeddings).sample  # ε̂
    loss = F.mse_loss(pred.float(), noise.float())  # ‖ε − ε̂‖²
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)  # 梯度范数超过 1 就整体缩放
    optimizer.step()
    return loss.item()
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 5 行（冻结 VAE 编码）**：在 `no_grad` 下把图像压成缩放后的 `z0`，默认从后验分布采样（`sample_posterior=True`）以增加微小的正则扰动。
- **第 8–11 行（一步加噪）**：为 batch 里每张图独立采样一个时间步 `t` 和一份标准高斯噪声 `noise`，按式 (2) 一次性算出 `noisy_latents`。
- **第 14–17 行（CFG 条件置空）**：按 `condition_dropout_prob`（默认 10%）把文本替换成空串 `""` 再送入冻结 CLIP，使同一个 U-Net 同时学会无条件与有条件预测。
- **第 20–25 行（单步 MSE 更新）**：U-Net 预测噪声，转为 `float32` 算 MSE，反向传播并裁剪梯度范数到 1.0 后仅更新 U-Net 参数。

</details>

| 组件 | 训练时的状态 |
|---|---|
| VAE 编码器 / 解码器 | 预训练，冻结（解码器不参与） |
| Tokenizer | 无参数 |
| CLIP 文本编码器 | 预训练，冻结 |
| U-Net | **训练** |
| Scheduler | 无参数 |

> **易错点**
>
> 1. **冻结的模块要 `eval()` 并 `requires_grad_(False)`，优化器只放 U-Net 的参数。** 否则显存会被 CLIP 和 VAE 的梯度占满，而且它们会被悄悄改掉。
> 2. **丢掉的描述换成空字符串 `""`，不是全零向量。** 推理时无条件分支用的也是 `encode_prompts([""])`，两边必须一致。空串编码后仍然是 `<BOS><EOS><PAD>...`，向量并不为零。
> 3. **loss 用 float32 算。** 混合精度（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）训练时 U-Net 输出是 fp16，直接算 MSE 精度不够，先 `.float()`。
> 4. **训练只跑一次 U-Net，不跑反向链，也不跑 VAE 解码器。** 大规模训练还会事先把所有图像的 latent 算好存下来，训练时连 VAE 编码器都不用跑。
> 5. **`clip_grad_norm_` 不是必需的，但很便宜。** 偶尔一个 batch 的梯度特别大时，它把整体范数缩放到 `max_norm`，避免 loss 突然尖峰或者 NaN。`zero_grad(set_to_none=True)` 把梯度设成 `None` 而不是 0，省内存，也让没收到梯度的参数被优化器跳过。
> 6. **把“准备数据”和“更新一步”分开更好测。** 这里为了紧凑写在一个函数里；实际代码常拆成三层：`prepare_batch`（冻结的 VAE、CLIP 和描述置空，在 `no_grad` 下）、`diffusion_loss`（加噪、前向、MSE，没有副作用）、`train_step`（反向和优化器）。这样 loss 可以单独单元测试，梯度累积（见[大规模训练第 3.3 节](/deep-learning/large-scale-training/#33-梯度累积)）、混合精度也只改最外层。
> 7. **完整的训练还需要** 混合精度、梯度累积、EMA（见[神经网络基础第 3.2.3 节](/deep-learning/nn-basics/#323-ema参数的滑动平均)）、多卡、按分辨率分桶等，这里只保留决定学习目标的核心路径。

## 9. 推理全流程与 CFG

### 9.1 CFG 的两个辅助函数

推理和 [DDPM 篇第 10 节](/deep-learning/ddpm-from-scratch/#10-条件生成与-classifier-free-guidance)的 CFG 完全一样，只是“无条件”换成了**负向 prompt**（默认是空串）[[6]](#ref-6)：

<span id="eq-6"></span>

$$
\hat\epsilon_{\text{cfg}} = \epsilon_\theta(z_t, t, c_{\text{neg}}) + w\,\big(\epsilon_\theta(z_t, t, c) - \epsilon_\theta(z_t, t, c_{\text{neg}})\big),\qquad w = 7.5
\tag{6}
$$

从得分函数的角度看，$$\epsilon_\theta(z_t, t, c) - \epsilon_\theta(z_t, t, c_{\text{neg}})$$ 近似正比于条件与负向（或无条件）对数密度梯度之差 $$-\nabla_{z_t}\log\frac{p(z_t \mid c)}{p(z_t \mid c_{\text{neg}})}$$，因此放大 $$w$$ 倍等价于从更尖锐的隐式分布 $$p(z_t \mid c)^w\, p(z_t \mid c_{\text{neg}})^{1-w}$$ 采样（详见 [DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）。

实现时把两份条件拼成一个 `2B` 的 batch，一次前向算完：

```python
@torch.no_grad()
def encode_cfg_prompts(prompts, negative_prompts, tokenizer, text_encoder, device):
    # c_neg，[B, 77, 768]
    uncond = encode_prompts(negative_prompts, tokenizer, text_encoder, device)
    # c，[B, 77, 768]
    cond = encode_prompts(prompts, tokenizer, text_encoder, device)
    return torch.cat([uncond, cond], dim=0)  # 无条件在前，[2B, 77, 768]

@torch.no_grad()
def predict_noise_with_cfg(latents, t, cfg_embeddings, unet, scheduler, guidance_scale):
    model_input = torch.cat([latents, latents], dim=0)  # 同一份 latent 复制两份，[2B, 4, h, w]
    model_input = scheduler.scale_model_input(model_input, t)
    # [2B, 4, h, w]
    noise = unet(model_input, t, encoder_hidden_states=cfg_embeddings).sample
    eps_uncond, eps_cond = noise.chunk(2)  # 顺序和 cfg_embeddings 的拼接顺序一致
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)       # ε_cfg，[B, 4, h, w]
```

### 9.2 完整的生成函数

```python
@torch.no_grad()
def generate_images(prompts, tokenizer, text_encoder, vae, unet, scheduler, device,
                    negative_prompts=None, height=512, width=512,
                    num_inference_steps=50, guidance_scale=7.5, seed=0):
    B = len(prompts)
    negative_prompts = negative_prompts or [""] * B

    # 1. 文本只编码一次：[2B, 77, 768]
    cfg_embeddings = encode_cfg_prompts(prompts, negative_prompts, tokenizer, text_encoder,
                                        device)

    # 2. 从 latent 空间的随机噪声开始：[B, 4, height/8, width/8]
    generator = torch.Generator(device).manual_seed(seed)
    latents = torch.randn(B, unet.config.in_channels, height // 8, width // 8,
                          generator=generator, device=device, dtype=cfg_embeddings.dtype)
    scheduler.set_timesteps(num_inference_steps, device=device)
    latents = latents * scheduler.init_noise_sigma

    # 3. 循环：U-Net（2B）→ CFG 合并 → scheduler 走一步
    for t in scheduler.timesteps:
        eps = predict_noise_with_cfg(latents, t, cfg_embeddings, unet, scheduler,
                                     guidance_scale)
        latents = scheduler.step(eps, t, latents).prev_sample          # [B, 4, h, w]

    # 4. VAE 只解码一次：[B, 3, height, width]，范围 [0, 1]
    return decode_latents(latents, vae)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 9–10 行（文本只编码一次）**：把负向与正向 prompt 拼成 `[2B, 77, 768]`，整个采样循环复用同一份 `cfg_embeddings`。
- **第 13–17 行（初始噪声与调度初始化）**：按 `height // 8, width // 8` 采样初始 latent 噪声，调用 `set_timesteps` 生成时间步序列，并乘上 `init_noise_sigma` 兼容 Euler 等 sigma 参数化采样器。
- **第 20–23 行（去噪循环）**：每一步将 `latents` 复制两份与 `cfg_embeddings` 一起过 U-Net，按式 (6) 合并 CFG 噪声预测，再由 `scheduler.step` 更新到下一时间步。
- **第 26 行（单次解码）**：循环结束后才除以 `scaling_factor` 并调用一次 VAE 解码器还原为 RGB 图像。

</details>

一次生成里各模块的调用次数（$$N$$ 为采样步数）：

| 模块 | 次数 |
|---|---|
| Tokenizer + CLIP | 1 次（正向、负向各一份） |
| U-Net | $$N$$ 次，每次 batch 是 $$2B$$ |
| Scheduler step | $$N$$ 次 |
| VAE 编码器 | 0 次 |
| VAE 解码器 | 1 次 |

绝大部分时间花在 U-Net 上，这就是为什么少步采样器（DDIM、DPM-Solver）和蒸馏方法能直接加速生成。

> **易错点**
>
> 1. **拼接顺序和 `chunk` 顺序必须一致。** 这里约定无条件在前、有条件在后；写反了相当于 $$w$$ 变成了负数方向，生成的东西会和 prompt 正好“相反”。
> 2. **负向 prompt 就是替换掉空串的无条件分支。** CFG 把结果推离 $$c_{\text{neg}}$$、推向 $$c$$，所以在负向 prompt 里写 “blurry, low quality” 能起作用。它没有额外的模型或训练。
> 3. **$$w$$ 太大会过饱和。** 7～8 是 SD 1.x 常用的值；15 以上颜色和对比度会明显失真。$$w = 1$$ 等于不用 CFG，可以省掉一半计算。
> 4. **dtype 要一致。** fp16 推理时 latent、文本条件、U-Net、VAE 必须是同一种精度；`torch.randn` 默认 float32，要指定 dtype。
> 5. **随机种子决定初始 latent。** 同一个种子、同一个 prompt、确定性的 scheduler（如 DDIM，$$\eta=0$$）会得到同一张图；换 scheduler 或步数，即使种子相同，图也会变化。

### 9.3 用 Diffusers 直接跑

想要的只是出图时，`StableDiffusionPipeline` 把上面 [9.2 节](#92-完整的生成函数)的所有步骤都包好了：

```python
import torch
from diffusers import StableDiffusionPipeline

if torch.cuda.is_available():
    device, dtype = "cuda", torch.float16          # GPU 上用 fp16，显存减半
elif torch.backends.mps.is_available():
    device, dtype = "mps", torch.float32           # Apple 芯片
else:
    device, dtype = "cpu", torch.float32           # 能跑，但很慢

# 模型 ID 是一个完整仓库：tokenizer、CLIP、VAE、U-Net、scheduler 的权重和配置都在里面
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=dtype, use_safetensors=True,
).to(device)

image = pipe(
    prompt="a photo of a corgi wearing sunglasses, high detail",
    negative_prompt="blurry, low quality, distorted",   # 推离这些描述，见 9.1 节
    height=512, width=512,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=torch.Generator("cpu").manual_seed(42),   # 在 CPU 上生成初始噪声，换设备也能复现
).images[0]                                             # PIL 图像
image.save("corgi.png")
```

环境：`pip install -U torch diffusers transformers accelerate safetensors pillow`。

拆开 pipeline 手动调用各组件时（就是 [9.2 节](#92-完整的生成函数)的 `generate_images`），有 5 条约定必须守住：

1. `scheduler.set_timesteps(N)` 决定实际走哪些时间步；初始 latent 乘 `scheduler.init_noise_sigma`。
2. 每次调用 U-Net 前先 `scheduler.scale_model_input(latents, t)`。
3. 同一个 `t` 同时传给 U-Net 和 `scheduler.step`。
4. scheduler 的 `prediction_type` 和 U-Net 训练时的一致（SD 1.5 是 `epsilon`）。
5. 解码前除以 `vae.config.scaling_factor`。

常用参数：

| 参数 | 常用值 | 作用 |
|---|---|---|
| `num_inference_steps` | 20～50 | scheduler 走几步；更多更慢，不一定更好 |
| `guidance_scale` | 7～8 | CFG 强度 $$w$$ |
| `negative_prompt` | `""` 或 “blurry, low quality” | 替换无条件分支 |
| `height`、`width` | 512 | SD 1.5 的训练分辨率；必须是 8 的倍数（不必是 64 的倍数，见 [6.7 节](#67-拼成完整的-u-net)易错点 3），偏离 512 太多容易出现重复的主体 |
| `generator` | 固定种子 | 决定初始 latent，用于复现和对比 |

> **易错点**
>
> 1. **模型 ID 指的是整个仓库**，不是某个 `.ckpt` / `.safetensors` 文件。单文件权重要用 `from_single_file` 加载。
> 2. **pipeline 默认带 safety checker**，手动拼组件时没有它。
> 3. **访问令牌用 `hf auth login` 管理**（旧版命令是 `huggingface-cli login`），不要写进脚本里。

### 9.4 数值示例：一个 latent 元素的训练和一步 CFG

只看 latent 里的一个元素，把训练和推理各算一步：

1. **编码并缩放。** VAE 编码器给出的原始值是 $$4.0$$（SD 的 VAE latent 标准差约 5.5，这是一个很普通的值），乘 scaling factor 得 $$z_0 = 0.18215 \times 4.0 = 0.729$$。
2. **一步加噪。** 取中间的时间步 $$t = 499$$（Diffusers 的时间步是 $$0 \dots 999$$），SD 1.x 的噪声表给出 $$\bar\alpha_{499} = 0.278$$，即 $$\sqrt{\bar\alpha} = 0.527$$、$$\sqrt{1-\bar\alpha} = 0.850$$。抽到噪声 $$\epsilon = 0.5$$，则 $$z_t = 0.527 \times 0.729 + 0.850 \times 0.5 = 0.809$$。U-Net 的训练目标就是从 $$z_t$$ 预测出 $$0.5$$。
3. **忘了缩放会怎样。** 在噪声最大的 $$t = 999$$，$$\sqrt{\bar\alpha} = 0.068$$。乘过 0.18215 时残留的信号是 $$0.068 \times 0.729 = 0.05$$，远小于噪声；不乘时是 $$0.068 \times 4.0 = 0.27$$，“纯噪声”里还留着一大块信号，和推理时从纯高斯噪声出发的假设对不上。
4. **一步 CFG。** 推理时 U-Net 对这个元素给出无条件预测 $$\epsilon_u = 0.20$$、有条件预测 $$\epsilon_c = 0.30$$，$$w = 7.5$$ 时 $$\hat\epsilon = 0.20 + 7.5 \times (0.30 - 0.20) = 0.95$$：沿“文本带来的差别”外推了 7.5 倍。

下面几行代码复现这些数：

```python
import torch

betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
abar = torch.cumprod(1 - betas, dim=0)                      # 下标就是时间步 t = 0..999
z0 = 0.18215 * 4.0
z_t = abar[499].sqrt() * z0 + (1 - abar[499]).sqrt() * 0.5
print(round(abar[499].item(), 3), round(z_t.item(), 3))     # 0.278 0.809
print(round((abar[-1].sqrt() * z0).item(), 2), round((abar[-1].sqrt() * 4.0).item(), 2))  # 0.05 0.27
eps_u, eps_c, w = 0.20, 0.30, 7.5
print(round(eps_u + w * (eps_c - eps_u), 2))                # 0.95
```

### 9.5 代码检查

不需要下载任何权重，用随机的 latent 和“假”的文本条件检查[第 6 节](#6-u-net带时间和文本条件的去噪网络)的 U-Net 和 [9.1 节](#91-cfg-的两个辅助函数)的 CFG 逻辑（[第 7 节](#7-精确的-sd-15-u-net逐模块实现)的精确 U-Net 在 [7.8 节](#78-拼成完整的-sd15unet)末尾单独检查过）：

```python
torch.manual_seed(0)
B, L, D_text = 2, 77, 768

# 1. 时间编码：[B] → [B, D]，取值在 [-1, 1]
emb = sinusoidal_timestep_embedding(torch.tensor([0, 999]), 320)
assert emb.shape == (2, 320) and emb.abs().max() <= 1

# 2. cross-attention：shape 不变，注意力权重在 77 个词上和为 1
attn = SpatialCrossAttention(channels=64, context_dim=D_text, num_heads=8)
x, context = torch.randn(B, 64, 16, 16), torch.randn(B, L, D_text)
assert attn(x, context).shape == x.shape
q = attn.to_q(attn.norm(x).flatten(2).transpose(1, 2)).view(B, 256, 8, 8).transpose(1, 2)
k = attn.to_k(context).view(B, L, 8, 8).transpose(1, 2)
w = (q @ k.transpose(-2, -1) / math.sqrt(8)).softmax(-1)
assert w.shape == (B, 8, 256, L) and torch.allclose(w.sum(-1), torch.ones(B, 8, 256))

# 3. 完整 U-Net：输出和输入同 shape；4 个层级只有 3 次采样
unet = ConditionalUNet(base_channels=32, channel_multipliers=(1, 2, 4, 4))
z_t = torch.randn(B, 4, 32, 32)
eps = unet(z_t, torch.tensor([800, 250]), torch.randn(B, L, D_text))
assert eps.shape == z_t.shape
assert unet.down_blocks[-1].downsample is None and unet.up_blocks[-1].upsample is None

# 4. 尺寸不能被 8 整除时直接报错，而不是在 cat 时才出错
try:
    unet(torch.randn(1, 4, 36, 36), torch.tensor([10]), torch.randn(1, L, D_text))
    raise RuntimeError("should have failed")
except AssertionError:
    pass

# 5. CFG 的拼接顺序：w = 1 时结果等于有条件预测，w = 0 时等于无条件预测
class FakeUNet:  # 输出 = latent + 文本条件的均值，便于区分两个分支
    class Out:
        def __init__(self, sample): self.sample = sample
    def __call__(self, sample, t, encoder_hidden_states):
        return self.Out(sample + encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1))

class IdentityScheduler:
    def scale_model_input(self, x, t): return x

latents = torch.randn(B, 4, 8, 8)
c_neg, c = torch.zeros(B, L, D_text), torch.ones(B, L, D_text)
cfg_embeddings = torch.cat([c_neg, c])
for w, expected in [(1.0, latents + 1), (0.0, latents)]:
    out = predict_noise_with_cfg(latents, 0, cfg_embeddings, FakeUNet(), IdentityScheduler(),
                                 w)
    assert torch.allclose(out, expected)

# 6. SD 1.x 的 scaled_linear 调度：终点信号系数约 0.068，不是 0
betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
assert abs(torch.cumprod(1 - betas, 0)[-1].sqrt().item() - 0.068) < 1e-3
```

## 10. 常用的推理操作

[第 9 节](#9-推理全流程与-cfg)的 `generate_images` 只做一件事：从纯噪声出发，按一个 prompt 生成一张图。日常使用里还有几种同样常用的操作。它们都不改 SD 的数学，大多也不改网络，只是在第 9 节的循环上动一两处：

| 操作 | 改了循环的哪里 | 要不要训练 |
|---|---|---|
| 负向提示 | CFG 的无条件分支换成负向 prompt 的编码 | 不要 |
| 图生图 | 起点不是纯噪声，而是把输入图加噪到中间某一步 | 不要 |
| 局部重绘 | 每步把洞外的区域换回原图；或者换一个多吃 5 个输入通道的 U-Net | 免训练版不要；专用模型要微调 |
| Textual Inversion | 词表里多一个新词，只学它的向量 | 只训练这一个向量 |

需要额外训练一个模块的方法（空间控制、图像提示、低秩微调）各有专门的文章：[ControlNet](/deep-learning/controlnet/)、[T2I-Adapter](/deep-learning/t2i-adapter/)、[IP-Adapter](/deep-learning/ip-adapter/)、[LoRA](/deep-learning/lora/)，这里不再展开。

### 10.1 负向提示（negative prompt）

**是什么。** [式 (6)](#eq-6) 里 CFG 的第一项本来是“无条件”预测，也就是空串的编码 $$c_\varnothing$$。负向提示就是把这个空串换成一句**不想要**的描述，例如 “blurry, low quality, watermark”：

<span id="eq-7"></span>

$$
\hat\epsilon = \epsilon_{\text{neg}} + w\,(\epsilon_c - \epsilon_{\text{neg}}),\qquad
\epsilon_{\text{neg}} = \epsilon_\theta(z_t, t, c_{\text{neg}}),\quad \epsilon_c = \epsilon_\theta(z_t, t, c)
\tag{7}
$$

其中 $$c_{\text{neg}}$$ 是负向 prompt 经 CLIP 编码后的 `[B, 77, 768]`，$$c$$ 是正向 prompt 的编码，$$w$$ 是 CFG 强度。它不来自某篇论文，而是社区（Stable Diffusion WebUI 等）在 CFG 的接口上发现的用法，没有额外的模型或训练：[9.1 节](#91-cfg-的两个辅助函数)的 `encode_cfg_prompts(prompts, negative_prompts, ...)` 本来就把负向 prompt 放在无条件分支的位置，只是默认值是空串。

**为什么有效。** 和普通的 CFG（无条件分支是空串，记 $$\epsilon_u = \epsilon_\theta(z_t, t, c_\varnothing)$$，结果记 $$\hat\epsilon_u = \epsilon_u + w(\epsilon_c - \epsilon_u)$$）相减，正向那一项抵消：

<span id="eq-8"></span>

$$
\hat\epsilon - \hat\epsilon_u = (1-w)\,\epsilon_{\text{neg}} - (1-w)\,\epsilon_u = -(w-1)\,\big(\epsilon_{\text{neg}} - \epsilon_u\big)
\tag{8}
$$

$$\epsilon_{\text{neg}} - \epsilon_u$$ 是“写上负向描述、相对于什么都不写，预测会往哪边偏”，也就是这个描述带来的方向。式 (8) 说的是：$$w > 1$$ 时，负向提示在普通 CFG 的结果上，再沿这个方向的**反方向**推 $$w - 1$$ 倍（$$w = 7.5$$ 时是 6.5 倍）。换成 9.1 节的分布语言，隐式分布从 $$p(z_t \mid c)^w\,p(z_t)^{1-w}$$ 变成

$$
p(z_t \mid c)^w\, p(z_t \mid c_{\text{neg}})^{1-w} = \frac{p(z_t \mid c)^w}{p(z_t \mid c_{\text{neg}})^{w-1}}
$$

在“很像负向描述”的区域，分母大，概率被压低。

下面用 [9.5 节](#95-代码检查)的 `FakeUNet`（输出等于 latent 加上文本条件的均值）验证这两个式子；换掉负向 prompt 只需要换 `cfg_embeddings` 的前一半，CFG 的函数一行不改：

```python
# 沿用 9.1 节的 predict_noise_with_cfg 和 9.5 节的 FakeUNet、IdentityScheduler
torch.manual_seed(0)
fake_clip = {"": 0.0, "a cat": 1.0, "blurry": -0.5}       # 假的文本编码：每个 prompt 对应一个常数
enc = lambda p: torch.full((1, 77, 768), fake_clip[p])      # [1, 77, 768]
latents = torch.randn(1, 4, 8, 8)
unet, sched, w = FakeUNet(), IdentityScheduler(), 7.5

eps_u = unet(latents, 0, enc("")).sample                     # 空串：普通 CFG 的无条件分支
eps_c = unet(latents, 0, enc("a cat")).sample                # 正向
eps_n = unet(latents, 0, enc("blurry")).sample               # 负向

cfg_empty = predict_noise_with_cfg(latents, 0, torch.cat([enc(""), enc("a cat")]), unet, sched, w)
cfg_neg = predict_noise_with_cfg(latents, 0, torch.cat([enc("blurry"), enc("a cat")]), unet, sched, w)
assert torch.allclose(cfg_neg, eps_n + w * (eps_c - eps_n))                 # 式 (7)
assert torch.allclose(cfg_neg - cfg_empty, -(w - 1) * (eps_n - eps_u))      # 式 (8)
print(round((cfg_neg - cfg_empty).mean().item(), 3))                        # 3.25
```

“blurry” 在这个玩具里把预测往 $$-0.5$$ 的方向带，负向提示就往反方向多推 $$6.5 \times 0.5 = 3.25$$。

**常见用法。** 画质类（“blurry, lowres, jpeg artifacts”）、结构类（“deformed, extra fingers”）、排除内容（“text, watermark, frame”）、排除风格（写实图里写 “cartoon, painting”）。Diffusers 里就是 `pipe(..., negative_prompt=...)`（[9.3 节](#93-用-diffusers-直接跑)），也可以传事先编码好的 `negative_prompt_embeds`。

> **注意**
>
> 1. **只在 $$w > 1$$ 时起作用。** 式 (8) 里的系数是 $$w - 1$$；Diffusers 在 `guidance_scale <= 1` 时干脆不做 CFG，`negative_prompt` 被直接忽略。
> 2. **只能推开模型认识的概念。** 负向 prompt 同样经过 CLIP 编码、由同一个 U-Net 解读。模型没学好的概念（例如“多出来的手指”），写进负向 prompt 也没有可靠的方向可推，所以 “bad hands” 的效果很有限。
> 3. **它是“推离”而不是“删除”。** 改变的是每一步的去噪方向，构图、配色都会跟着变，同一个种子出来的图可能完全不同；负向词写得又多又具体时，无条件分支变成了一个很强的条件，画面容易变得单调、过饱和。
> 4. **同样受 77 个 token 的限制**（[3.4 节](#34-clip-文本编码器保留全部-77-个向量)易错点 2），很长的负向列表后半部分被截掉；正负两边都写了的词，在差里抵消，等于没写。
> 5. **负向 prompt 也要有 $$B$$ 份**，和正向 prompt 一一对应；只给一个字符串时 pipeline 会复制成 $$B$$ 份。

### 10.2 图生图（img2img）

**是什么。** 输入一张图 $$x^{\text{init}}$$（草图、照片、上一次生成的结果）和一个 prompt，输出一张“布局像输入、内容按 prompt 改过”的图。做法来自 SDEdit [[7]](#ref-7)，思路是利用前向加噪的一个性质：加噪先盖住细节，再盖住大的结构。只加到中间某一步时，粗略的布局和颜色还在，细节已经被噪声淹没；从这一步开始按 prompt 去噪，模型就会在保留布局的前提下重画细节。

**怎么做。** 和[第 9 节](#9-推理全流程与-cfg)相比只改起点：

1. 用 VAE 编码输入图：$$z_0^{\text{init}} = 0.18215 \cdot E(x^{\text{init}})$$（[式 (1)](#eq-1)）。
2. 由强度（strength）$$s \in [0, 1]$$ 选一个起始时间步 $$t_{\text{start}} \approx s \cdot T$$，按[式 (2)](#eq-2) 一步加噪：

<span id="eq-9"></span>

$$
z_{t_{\text{start}}} = \sqrt{\bar\alpha_{t_{\text{start}}}}\,z_0^{\text{init}} + \sqrt{1-\bar\alpha_{t_{\text{start}}}}\,\epsilon,\qquad t_{\text{start}} \approx s \cdot T
\tag{9}
$$

3. 从 $$t_{\text{start}}$$ 开始，按 CFG 加 scheduler 走完剩下的步：$$N$$ 步的调度表只走后面约 $$s \cdot N$$ 步。
4. VAE 解码一次。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 220" role="img" aria-label="图生图的数据流，以及 strength 决定从调度表的哪一步开始">
  <defs><marker id="ia" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="10" y="20" width="105" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="62" y="40" text-anchor="middle">输入图像</text><text x="62" y="56" text-anchor="middle" class="mono">[B,3,512,512]</text>
  <rect x="137" y="20" width="105" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="189" y="40" text-anchor="middle">VAE 编码器</text><text x="189" y="56" text-anchor="middle" class="sm">乘 0.18215</text>
  <rect x="264" y="20" width="105" height="46" rx="8" fill="#fff7ed" stroke="#f79009"/><text x="316" y="40" text-anchor="middle">加噪到 t_start</text><text x="316" y="56" text-anchor="middle" class="sm">式 (9)</text>
  <rect x="391" y="20" width="105" height="46" rx="8" fill="#eef4ff" stroke="#2a6fdb" stroke-width="2"/><text x="443" y="40" text-anchor="middle">U-Net + CFG</text><text x="443" y="56" text-anchor="middle" class="sm">只走约 s·N 步</text>
  <rect x="518" y="20" width="105" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="570" y="40" text-anchor="middle">VAE 解码器</text><text x="570" y="56" text-anchor="middle" class="sm">除以 0.18215</text>
  <rect x="645" y="20" width="105" height="46" rx="8" fill="#ecfdf3" stroke="#12b76a"/><text x="697" y="48" text-anchor="middle">输出图像</text>
  <line x1="115" y1="43" x2="135" y2="43" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="242" y1="43" x2="262" y2="43" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="369" y1="43" x2="389" y2="43" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="496" y1="43" x2="516" y2="43" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="623" y1="43" x2="643" y2="43" stroke="#475467" marker-end="url(#ia)"/>
  <text x="188" y="116" text-anchor="middle" class="sm">跳过：前 (1−s)·N 步</text>
  <text x="508" y="116" text-anchor="middle" class="sm">实际去噪：int(s·N) 步</text>
  <rect x="60" y="124" width="256" height="22" fill="#eaecf0" stroke="#98a2b3"/>
  <rect x="316" y="124" width="384" height="22" fill="#eef4ff" stroke="#2a6fdb"/>
  <line x1="316" y1="118" x2="316" y2="154" stroke="#f79009" stroke-width="2"/>
  <text x="60" y="170" class="sm">t = 999（纯噪声）</text>
  <text x="316" y="170" text-anchor="middle" class="sm">t_start ≈ s·T</text>
  <text x="700" y="170" text-anchor="end" class="sm">t = 0（干净）</text>
  <text x="380" y="204" text-anchor="middle" class="sm">s 越大，起点越靠左：越贴合 prompt、越不像输入图；s = 1 时仍残留约 7.6% 的输入信号</text>
</svg>
<figcaption>图生图（以 strength s = 0.6 为例）：上排是数据流，下排是 N 步调度表，灰色部分被跳过，蓝色部分才真正调用 U-Net。</figcaption>
</figure>

**strength 是什么。** 它同时决定两件事：起点的噪声有多大（$$\bar\alpha_{t_{\text{start}}}$$），以及实际走几步。Diffusers 的 `StableDiffusionImg2ImgPipeline` 先照常 `set_timesteps(N)`，再用 `get_timesteps` 截掉调度表的前一段。下面是同样的逻辑，调度表用 SD 1.5 的 `DDIMScheduler`（[5.2 节](#52-推理scheduler-决定怎么走下一步)里 50 步时是 `[981, 961, ..., 1]`）：

```python
import torch

def ddim_timesteps(num_inference_steps, num_train_timesteps=1000, steps_offset=1):
    """SD 1.5 的 DDIMScheduler（timestep_spacing="leading"）：50 步时是 [981, 961, ..., 1]。"""
    step_ratio = num_train_timesteps // num_inference_steps
    return torch.arange(num_inference_steps - 1, -1, -1) * step_ratio + steps_offset

def img2img_timesteps(num_inference_steps, strength):
    """和 Diffusers 的 StableDiffusionImg2ImgPipeline.get_timesteps 相同（一阶 scheduler）。"""
    timesteps = ddim_timesteps(num_inference_steps)
    init_timestep = min(int(num_inference_steps * strength), num_inference_steps)  # 实际走几步
    t_start = max(num_inference_steps - init_timestep, 0)                         # 跳过几步
    return timesteps[t_start:]

betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
abar = torch.cumprod(1 - betas, dim=0)
for s in [0.3, 0.5, 0.75, 1.0]:
    ts = img2img_timesteps(50, s)
    print(f"strength={s}: {len(ts)} steps, start t={ts[0].item()}, "
          f"sqrt(abar)={abar[ts[0]].sqrt().item():.3f}")
# strength=0.3: 15 steps, start t=281, sqrt(abar)=0.789
# strength=0.5: 25 steps, start t=481, sqrt(abar)=0.550
# strength=0.75: 37 steps, start t=721, sqrt(abar)=0.266
# strength=1.0: 50 steps, start t=981, sqrt(abar)=0.076
assert len(img2img_timesteps(50, 0.01)) == 0          # strength 太小：一步都不走
```

最后一列 $$\sqrt{\bar\alpha_{t_{\text{start}}}}$$ 是输入图在起点里还剩多少：$$s = 0.3$$ 时还有 0.79，模型只能改改细节；$$s = 0.75$$ 时只剩 0.27，大的结构也能改；$$s = 1$$ 也不是纯噪声，因为 SD 1.x 的调度终点本来就残留信号（[5.2 节](#52-推理scheduler-决定怎么走下一步)易错点 3），而且 50 步的第一个时间步是 981 而不是 999。

**真实感和忠实度的权衡。** $$s$$ 越大，起点越接近纯噪声，结果越像模型自己生成的“真实”图、越贴合 prompt，但和输入越不像；$$s$$ 越小越忠实于输入，可是输入里不真实的部分（例如一张粗糙的涂鸦）也会被保留下来。SDEdit 论文把这叫做 realism–faithfulness trade-off，在它的实验里起点取在 $$0.3 T$$ 到 $$0.6 T$$ 之间比较平衡 [[7]](#ref-7)；Diffusers 的默认值是 `strength=0.8`。

把 [9.2 节](#92-完整的生成函数)的 `generate_images` 改成图生图，只需要换掉起点（需要预训练权重，不能离线运行）：

```python
@torch.no_grad()
def img2img(images, prompts, tokenizer, text_encoder, vae, unet, scheduler, device,
            strength=0.6, negative_prompts=None, num_inference_steps=50,
            guidance_scale=7.5, seed=0):
    B = len(prompts)
    negative_prompts = negative_prompts or [""] * B
    cfg_embeddings = encode_cfg_prompts(prompts, negative_prompts, tokenizer, text_encoder,
                                        device)                             # [2B, 77, 768]

    # 1. 起点：输入图的 latent，而不是随机噪声
    z0 = encode_images(images, vae, sample_posterior=False)                # [B, 4, h, w]

    # 2. 由 strength 决定从调度表的第几个时间步开始（同 get_timesteps）
    scheduler.set_timesteps(num_inference_steps, device=device)
    init_steps = min(int(num_inference_steps * strength), num_inference_steps)
    t_start = num_inference_steps - init_steps
    timesteps = scheduler.timesteps[t_start * scheduler.order:]
    if hasattr(scheduler, "set_begin_index"):
        scheduler.set_begin_index(t_start * scheduler.order)   # Euler 类按下标取 σ，要告诉它起点

    # 3. 一步加噪到第一个时间步，式 (9)；不再乘 init_noise_sigma
    generator = torch.Generator(device).manual_seed(seed)
    noise = torch.randn(z0.shape, generator=generator, device=device, dtype=z0.dtype)
    latents = scheduler.add_noise(z0, noise, timesteps[:1].repeat(B))

    # 4. 之后和 generate_images 完全一样
    for t in timesteps:
        eps = predict_noise_with_cfg(latents, t, cfg_embeddings, unet, scheduler,
                                     guidance_scale)
        latents = scheduler.step(eps, t, latents).prev_sample
    return decode_latents(latents, vae)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 7–8 行（文本编码）**：和文生图一样，正向、负向 prompt 只编码一次。
- **第 11 行（编码输入图）**：用 `mode()`（均值）得到确定的 $$z_0^{\text{init}}$$，已乘 scaling factor；Diffusers 默认用 `sample()`，两者差别很小（[4.2 节](#42-scaling-factor)易错点 2）。
- **第 14–19 行（截断调度表）**：`int(N · strength)` 是实际要走的步数，跳过调度表前面 `t_start` 个时间步。`scheduler.order` 是多步法每个时间步占的条目数（DDIM、Euler 是 1）；Euler 类 scheduler 内部按下标找对应的 $$\sigma$$，所以要 `set_begin_index`。
- **第 22–24 行（加噪起点）**：`add_noise` 按式 (9) 把 $$z_0^{\text{init}}$$ 直接加噪到第一个保留的时间步。它已经按那一步的噪声尺度加好，所以不乘 `init_noise_sigma`。
- **第 27–31 行（去噪和解码）**：循环和 9.2 节一字不差，只是少走了前面几步。

</details>

用 Diffusers（需要下载权重，建议在 GPU 上运行）：

```python
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from diffusers.utils import load_image

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16, use_safetensors=True,
).to("cuda")
# 已经加载了文生图 pipeline 时，可以共用组件：StableDiffusionImg2ImgPipeline(**txt2img_pipe.components)

init_image = load_image("sketch.png").convert("RGB").resize((512, 512))   # 本地路径或 URL
image = pipe(
    prompt="a fantasy landscape with a castle, matte painting, highly detailed",
    image=init_image,
    strength=0.6,               # 加噪到约 0.6 T，50 步里实际只走 int(50 × 0.6) = 30 步
    num_inference_steps=50,
    guidance_scale=7.5,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
image.save("castle.png")
```

> **易错点**
>
> 1. **`num_inference_steps` 不是实际步数。** 图生图实际调用 U-Net `int(num_inference_steps × strength)` 次；strength 太小时一步都不走，Diffusers 会直接报错。
> 2. **strength 不是“改动像素的比例”。** 它是噪声水平和步数的比例；由于调度表不是线性的，strength 0.5 时输入的信号系数是 0.55，不是 0.5。
> 3. **strength = 1 也不完全等于文生图。** 起点仍残留约 7.6% 的输入信号，输入图的平均颜色和大致明暗会透过来。
> 4. **输入图的尺寸要是 8 的倍数**，并且尽量接近训练分辨率；分辨率的约束和文生图相同（[9.3 节](#93-用-diffusers-直接跑)）。

### 10.3 局部重绘（inpainting）

**是什么。** 输入一张图 $$x$$、一张同样大小的掩码 $$m$$ 和一个 prompt：$$m = 1$$ 的区域（“洞”）按 prompt 重画，$$m = 0$$ 的区域保持不变。有两种做法：一种不训练，直接用原来的 U-Net，每步把洞外换回原图；另一种专门微调一个能“看见”原图和掩码的 U-Net。

**(a) 免训练：每步混合。** 洞外的内容是已知的，它在任意时间步的带噪版本都可以直接按式 (2) 算出来。于是每走一步，就把洞外替换成原图加噪到同一步的结果，只让模型负责洞里：

<span id="eq-10"></span>

$$
z_{t'} \leftarrow m \odot z_{t'}^{\text{gen}} + (1 - m) \odot z_{t'}^{\text{known}},\qquad
z_{t'}^{\text{known}} = \sqrt{\bar\alpha_{t'}}\,z_0^{\text{known}} + \sqrt{1-\bar\alpha_{t'}}\,\epsilon
\tag{10}
$$

其中 $$z_{t'}^{\text{gen}}$$ 是 `scheduler.step` 刚给出的下一个 latent，$$t'$$ 是下一个时间步，$$z_0^{\text{known}}$$ 是原图的 latent，$$\odot$$ 是逐元素相乘；$$m$$ 先缩小到 latent 的 $$64 \times 64$$，在 4 个通道上广播。最后一步（$$t' = 0$$）直接和干净的 $$z_0^{\text{known}}$$ 混合。这个想法在 RePaint [[8]](#ref-8) 里系统地用在无条件 DDPM 上。它的问题是**拼接痕迹**：洞里的内容在每一步只能通过带噪的洞外区域间接“看到”上下文，生成的部分和已知部分常常在颜色、光照、纹理上对不上。RePaint 的补救是重采样：走到 $$t-1$$ 之后再加噪回 $$t$$、重新去噪，反复几次，让洞里的内容有更多机会和边界协调，代价是步数成倍增加。在 SD 里还有两个额外的问题：掩码在 latent 里只有 1/8 的分辨率，边界只能落在 $$8 \times 8$$ 像素的格子上；VAE 解码也会轻微改变洞外的像素，所以很多工具在解码后再把洞外的原始像素贴回去。

一步混合的 shape（纯 PyTorch，可以直接运行）：

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
abar = torch.cumprod(1 - betas, dim=0)

mask_img = torch.zeros(1, 1, 512, 512)
mask_img[..., 128:384, 192:448] = 1.0                      # 1 = 要重画的区域
mask = F.interpolate(mask_img, size=(64, 64))              # 最近邻缩到 latent 大小，[1, 1, 64, 64]
z0_known = torch.randn(1, 4, 64, 64)                       # 原图的 latent（已乘 scaling factor）
noise = torch.randn(1, 4, 64, 64)                          # 整个循环共用一份噪声

t_next = 721
z_gen = torch.randn(1, 4, 64, 64)                          # 假装是 scheduler.step 刚给出的 z_{t'}
a = abar[t_next]
z_known = a.sqrt() * z0_known + (1 - a).sqrt() * noise     # 原图加噪到同一步，式 (2)
z_blend = mask * z_gen + (1 - mask) * z_known              # 式 (10)，mask 在 4 个通道上广播
assert z_blend.shape == (1, 4, 64, 64)
assert torch.equal(z_blend[..., 0, 0], z_known[..., 0, 0])       # 洞外：原图加噪
assert torch.equal(z_blend[..., 32, 40], z_gen[..., 32, 40])     # 洞内：模型生成
print(tuple(mask.shape), mask.mean().item())               # (1, 1, 64, 64) 0.25
```

放进 [9.2 节](#92-完整的生成函数)的循环时，这几行接在 `scheduler.step` 之后，`t_next` 换成调度表里的下一个时间步。

**(b) 专用的 inpainting U-Net。** 让 U-Net 在每一步都直接看到干净的原图和掩码。做法是把 `conv_in` 的输入从 4 个通道扩成 9 个，在通道维上拼三样东西：

<span id="eq-11"></span>

$$
\text{input} = \big[\, z_t\ (4)\ \big\Vert\ m_{\downarrow}\ (1)\ \big\Vert\ z^{\text{masked}}\ (4) \,\big] \in \mathbb{R}^{B \times 9 \times 64 \times 64},\qquad
z^{\text{masked}} = 0.18215 \cdot E\big(x \odot (1 - m)\big)
\tag{11}
$$

其中 $$\Vert$$ 表示沿通道拼接，$$m_{\downarrow}$$ 是缩小到 $$64 \times 64$$ 的掩码，$$z^{\text{masked}}$$ 是把洞挖掉（洞里填 0，在 $$[-1, 1]$$ 的范围里是灰色）之后的原图经 VAE 编码的 latent。拼接顺序按 Diffusers 的约定，是带噪 latent、掩码、挖洞图的 latent。U-Net 的其余部分不变，`conv_in` 之后一切照旧。

SD 1.5 的官方 inpainting 模型就是这样从普通 SD 权重继续微调出来的：新加的 5 个输入通道的权重初始化为 0，在随机生成的掩码上训练（模型卡说明其中 25% 的样本把整张图都遮住，让它也保留文生图的能力）。零初始化保证微调开始时，网络的输出和原模型完全一样，这和 [ControlNet 篇第 4.3 节](/deep-learning/controlnet/#43-为什么要零初始化)的理由相同：

```python
import torch.nn as nn                                      # 接着上一段代码（z_gen、mask、z0_known）

conv4 = nn.Conv2d(4, 320, 3, padding=1)                    # 原 U-Net 的 conv_in
conv9 = nn.Conv2d(9, 320, 3, padding=1)                    # inpainting U-Net 的 conv_in
with torch.no_grad():
    conv9.weight.zero_()
    conv9.weight[:, :4] = conv4.weight                     # 带噪 latent 的 4 个通道沿用原权重
    conv9.bias.copy_(conv4.bias)
masked_image_latents = z0_known * (1 - mask)               # 示意；真实做法是先挖洞再过 VAE 编码器
x9 = torch.cat([z_gen, mask, masked_image_latents], dim=1)   # Diffusers 的顺序：4 + 1 + 4
assert x9.shape == (1, 9, 64, 64)
assert torch.allclose(conv9(x9), conv4(z_gen), atol=1e-6)    # 初始化时和原 U-Net 完全一样
print(tuple(conv4.weight.shape), "->", tuple(conv9.weight.shape))
# (320, 4, 3, 3) -> (320, 9, 3, 3)
```

**Diffusers 用哪一种。** `StableDiffusionInpaintPipeline` 看 `unet.config.in_channels`：是 9（例如 `stable-diffusion-v1-5/stable-diffusion-inpainting` 这类专用权重）就走 (b)，每步把式 (11) 的 9 个通道拼起来喂给 U-Net，不做混合；是 4（普通的文生图权重）就走 (a)，每步按式 (10) 混合。专用模型能看到完整的上下文，拼接痕迹明显更少，所以能用专用权重时优先用它。下面的代码需要下载权重、建议在 GPU 上运行：

```python
import torch
from diffusers import StableDiffusionInpaintPipeline
from diffusers.utils import load_image

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting", torch_dtype=torch.float16,
).to("cuda")
print(pipe.unet.config.in_channels)                         # 9：走专用模型的路径

init_image = load_image("bench.png").convert("RGB").resize((512, 512))
mask_image = load_image("bench_mask.png").convert("L").resize((512, 512))   # 白色（1）= 重画
image = pipe(
    prompt="a white cat sitting on a park bench",
    image=init_image,
    mask_image=mask_image,
    num_inference_steps=50,
    guidance_scale=7.5,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
```

> **易错点**
>
> 1. **掩码的约定是白色（1）重画、黑色（0）保留**，写反了会把要保留的部分重画掉。
> 2. **9 个通道的顺序必须和训练时一致。** 掩码和挖洞图的 latent 放反了不会报错，只会生成混乱的结果。
> 3. **专用模型的权重不能直接换成普通 SD 的权重**（`conv_in` 的 shape 不同）；反过来，普通权重放进 inpainting pipeline 会自动退回混合做法，效果差一些但能用。
> 4. **洞外的像素并非完全不变。** 它们经过了一次 VAE 编码和解码，细节会轻微变化；需要像素级不变时，解码后再把洞外的原图贴回去。

### 10.4 Textual Inversion：只学一个新词

**是什么。** 给 3～5 张某个物体或某种风格的图，让模型学会画它，而 U-Net、VAE、CLIP 的权重一个都不改。Textual Inversion [[9]](#ref-9) 的做法是在词表里加一个伪词 $$S_*$$（例如 `<cat-toy>`），它在 CLIP 输入层的向量 $$v_* \in \mathbb{R}^{768}$$ 是**唯一**可训练的参数。训练目标就是[式 (5)](#eq-5) 的去噪损失，只是 prompt 换成含 $$S_*$$ 的模板（“a photo of $$S_*$$”“a rendering of $$S_*$$”……）：

<span id="eq-12"></span>

$$
v_* = \arg\min_{v}\ \mathbb{E}_{x,\,y,\,t,\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta\big(z_t,\ t,\ c_\phi(y;\, v)\big)\big\rVert^2\Big]
\tag{12}
$$

其中 $$y$$ 是含 $$S_*$$ 的模板 prompt，$$c_\phi(y; v)$$ 表示用冻结的 CLIP 文本编码器 $$c_\phi$$ 编码 $$y$$，而 $$S_*$$ 那个位置查表得到的向量是 $$v$$；$$z_t$$ 由这几张图的 latent 按式 (2) 加噪得到。$$v_*$$ 通常用一个粗略的类别词（例如 “toy”）的向量初始化。

**为什么能行。** CLIP 的输入向量空间很“宽”：已有的词向量之间还有大量没被用到的位置，经过 12 层 Transformer 之后能表达的组合远多于词表里的词。Textual Inversion 相当于在这个空间里找一个点，让冻结的模型把它解读成“这个物体”，即把图像“反演”成一个词。因为模型完全没变，学到的 $$v_*$$ 可以和任何 prompt 自由组合（“$$S_*$$ on the beach in the style of Monet”），并且能在使用同一个文本编码器的其他 SD 1.x 微调模型上直接用。

下面的玩具验证“梯度只流进新的那一行”：词表和“文本编码器”都冻结，新词的向量单独作为一个 `nn.Parameter` 接在词表后面：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
V, d = 1000, 32                                             # 玩具词表大小和宽度（SD 1.x 是 49408 和 768）
token_embedding = nn.Embedding(V, d).requires_grad_(False)  # 冻结的原词表
encoder = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=64, batch_first=True,
                                     dropout=0.0).requires_grad_(False)   # 冻结的“文本编码器”
init_id = 7                                                 # 用一个粗略的类别词初始化
v_star = nn.Parameter(token_embedding.weight[init_id].clone())   # S* 的向量，唯一可训练的参数
S_STAR = V                                                  # 新 token 的下标排在原词表之后

def embed(ids):
    table = torch.cat([token_embedding.weight, v_star[None]], dim=0)   # [V+1, d]
    return F.embedding(ids, table)

ids = torch.tensor([[1, 2, S_STAR, 3]])                     # “a photo of S* ...”
target = torch.randn(1, 4, d)                               # 代替去噪损失的玩具目标
opt = torch.optim.Adam([v_star], lr=5e-2)
losses = []
for _ in range(200):
    loss = F.mse_loss(encoder(embed(ids)), target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())

assert token_embedding.weight.grad is None                  # 原词表没有梯度
assert all(p.grad is None for p in encoder.parameters())    # 编码器没有梯度
assert v_star.grad is not None and v_star.grad.abs().sum() > 0
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}; trainable params: {v_star.numel()}")
# loss 2.030 -> 1.300; trainable params: 32
ids_plain = torch.tensor([[1, 2, 3]])                       # 不含 S* 的 prompt
assert torch.equal(embed(ids_plain), token_embedding(ids_plain))   # 结果和原模型完全一样
```

只有一个 768 维向量可调，玩具里的 loss 也降不到 0：表达能力有限正是它的特点。Diffusers 的训练脚本写法不同但效果相同：给 tokenizer 加新 token、把 CLIP 的词表扩一行，整个词表都打开梯度，但每步更新后把旧的行恢复原值。学出来的文件只有几 KB（768 个 fp32 是 3 KB），加载方式是：

```python
pipe.load_textual_inversion("sd-concepts-library/cat-toy")   # 往 tokenizer 加 "<cat-toy>"，往 CLIP 词表加一行
image = pipe("a <cat-toy> on a beach, oil painting").images[0]   # 需要预训练权重
```

**和 DreamBooth、LoRA 比。** 三者都用几张图教模型一个新概念，差别在于改了哪些参数（DreamBooth 和 DreamBooth-LoRA 的做法见 [LoRA 篇第 8.1 节](/deep-learning/lora/#81-dreambooth-的做法)）：

| 方法 | 训练什么 | 文件大小 | 特点 |
|---|---|---|---|
| Textual Inversion | 一个（或几个）新词向量 | 几 KB | 模型不变，只能用模型已有的“画法”去拼出新概念，细节还原有限；可以和任何 prompt、其他 LoRA 叠加 |
| DreamBooth（全量） | 整个 U-Net（可选文本编码器） | GB 级 | 还原度最高；容易过拟合、语言漂移，需要先验保留损失 |
| DreamBooth-LoRA | U-Net 注意力层里的低秩增量 | 几 MB | 折中，最常用 |

> **注意**
>
> 1. **新词只在 prompt 里出现时才起作用。** 不含 $$S_*$$ 的 prompt 生成结果和原模型完全一样（上面最后一个 `assert`）。
> 2. **向量只对应一种文本编码器。** SD 1.x 上训练的向量（768 维、CLIP ViT-L）不能用在 SD 2.x（1024 维）或 SDXL（两个编码器各要一份）上。
> 3. **也可以放进负向 prompt。** 社区常把“各种画坏的样子”训练成一个词向量，写在负向 prompt 里（[10.1 节](#101-负向提示negative-prompt)），推离的方向就是它学到的那一类缺陷。

## 11. 之后的版本：SD 2.x、SDXL 与 SD3

SD 1.5 之后的几代模型，改动集中在三处：**更强的文本编码器**、**更大或换掉的去噪网络**、**新的训练目标和 latent 空间**。前两代（SD 2.x、SDXL）仍是本文这套“VAE + U-Net + CLIP + DDPM 式训练”；SD3 把网络、训练目标和 latent 都换了。本节讲每一代改了什么、为什么改；SD3 用到的 MM-DiT（见[DiT 篇第 9 节](/deep-learning/dit/#9-后续发展)，双流和单流的结构见[Vecset 路线第 5.3 节](/deep-learning/3dgen-vecset/#53-mmdit双流和单流)）和 Rectified Flow（见[Flow Matching 篇第 5 节](/deep-learning/flow-matching/#5-rectified-flow直线路径与-reflow)）各有专门的文章，这里只说它们在 SD3 里的位置。

### 11.1 SD 2.x：OpenCLIP 与 v-prediction

1. **文本编码器换成 OpenCLIP ViT-H/14 的文本部分。** OpenCLIP 是在公开的 LAION 数据上复现、并放大了的 CLIP。它的文本编码器宽 1024、24 层，所以 $$c$$ 变成 `[B, 77, 1024]`，U-Net 里 cross-attention 的 K、V 投影输入维度随之从 768 改成 1024。SD 2.x 取的是**倒数第二层**的输出（[3.4 节](#34-clip-文本编码器保留全部-77-个向量)易错点 6）：最后一层直接服务于对比学习里那个句子向量，通常认为倒数第二层保留了更多逐 token 的信息。
2. **两个主模型：512-base 和 768-v。** `stable-diffusion-2-base` 在 $$512 \times 512$$ 上训练，仍是 $$\epsilon$$-prediction；`stable-diffusion-2`（768-v）从它继续在 $$768 \times 768$$ 上训练，预测目标换成 $$v = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,z_0$$（[5.3 节](#53-不用-diffusers预测目标和手写的一步反向更新)；三种目标的比较见 [DDPM 篇第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)）。$$v$$ 在所有噪声水平上的数值尺度都比较平稳，不会像 $$\epsilon$$ 那样在高噪声端把误差放大成 $$\hat z_0$$ 的大误差。用 768-v 模型时 scheduler 的 `prediction_type` 必须是 `v_prediction`（[5.2 节](#52-推理scheduler-决定怎么走下一步)易错点 4）。
3. **U-Net 结构基本不变**，约 8.7 亿参数；细节上注意力改成固定 `head_dim = 64`（[7.2 节](#72-多头注意力self-和-cross-是同一个类)易错点 1），`proj_in`/`proj_out` 改成线性层（[7.4 节](#74-spatialtransformer在特征图和-token-序列之间转换)易错点 2）。同一代还发布了 inpainting、depth-to-image（多一个深度图输入通道）和 4 倍超分模型。

### 11.2 SDXL：更大的 U-Net 与尺寸条件

SDXL [[10]](#ref-10) 仍是 latent 空间里的 U-Net，但几乎每个部件都放大或改过（以 base 模型为准）：

| | SD 1.5 | SDXL base |
|---|---|---|
| U-Net 参数量 | 约 8.6 亿 | 约 26 亿 |
| 分辨率层级与通道 | 4 级：320、640、1280、1280 | 3 级：320、640、1280 |
| 每级的 Transformer block 数 | 1、1、1、0（MidBlock 1） | 0、2、10（MidBlock 10） |
| 文本条件（cross-attention） | CLIP ViT-L，`[B, 77, 768]` | CLIP ViT-L（768）和 OpenCLIP ViT-bigG（1280）的倒数第二层拼接，`[B, 77, 2048]` |
| 全局条件（加到时间编码上） | 只有时间步 | 时间步 + bigG 的句子向量（1280）+ 6 个尺寸数值 |
| 原生分辨率 | $$512 \times 512$$ | $$1024 \times 1024$$，多种长宽比 |
| VAE | KL-f8，scaling factor 0.18215 | 同样的结构重新训练，scaling factor 0.13025 |

**算力放在低分辨率上。** $$1024 \times 1024$$ 的图，latent 是 $$128 \times 128$$。最高分辨率那一级有 16384 个 token，self-attention 的代价是 token 数的平方，所以 SDXL 在这一级干脆不放 Transformer block，把它们集中到 $$32 \times 32$$ 那一级（10 个）；SD 1.5 里不做注意力的 $$8 \times 8$$ 那一级也去掉了。

**两个文本编码器。** 两个编码器各自输出 77 个 token 的向量，按通道拼成 2048 维，供 cross-attention 读取；OpenCLIP ViT-bigG 的句子向量（`pooled`，1280 维）另走一路，作为全局条件加到时间编码上，和 [DiT 篇第 9 节](/deep-learning/dit/#9-后续发展)里“adaLN 注入时间和池化文本向量”是同一个思路。

**尺寸和裁剪条件（micro-conditioning）。** 这是 SDXL 最有意思的改动，解决的是两个数据问题：

- **小图怎么办。** 训练集里很多图的边长小于目标分辨率。丢掉它们会损失大量数据（论文统计，丢掉边长小于 256 的图会丢掉 39% 的数据）；放大后再训练，模型会学到放大带来的模糊。SDXL 把原图尺寸 $$(h_{\text{orig}}, w_{\text{orig}})$$ 作为条件告诉模型，推理时填 $$(1024, 1024)$$，模型就生成“像高分辨率原图”的清晰结果。
- **裁剪带来的截断。** 训练时随机裁剪会切掉物体的一部分，SD 1.x 生成的图里常见被切掉头顶的人物，就是这样学来的。SDXL 把裁剪的左上角坐标 $$(c_{\text{top}}, c_{\text{left}})$$ 也作为条件，推理时填 $$(0, 0)$$，物体就倾向于完整居中。

后来做多长宽比微调时又加了目标尺寸 $$(h_{\text{tgt}}, w_{\text{tgt}})$$。这 6 个数各自用和时间步一样的正弦编码（[6.2 节](#62-时间步编码)）变成 256 维，和 bigG 的句子向量拼在一起，经一个 MLP 加到时间编码上：

<span id="eq-13"></span>

$$
e = e_t + \operatorname{MLP}\Big(\big[\,\text{pooled}_{\text{bigG}}\ \Vert\ \operatorname{PE}(h_{\text{orig}}) \Vert \operatorname{PE}(w_{\text{orig}}) \Vert \operatorname{PE}(c_{\text{top}}) \Vert \operatorname{PE}(c_{\text{left}}) \Vert \operatorname{PE}(h_{\text{tgt}}) \Vert \operatorname{PE}(w_{\text{tgt}})\,\big]\Big)
\tag{13}
$$

其中 $$e_t$$ 是时间步编码（1280 维），$$\operatorname{PE}$$ 是 256 维的正弦编码，方括号里一共 $$1280 + 6 \times 256 = 2816$$ 维（Diffusers 配置里的 `projection_class_embeddings_input_dim`）。之后 $$e$$ 和 SD 1.5 一样进入每个 ResBlock。

**多长宽比训练。** 先在 256、512 的正方形图上预训练，最后按长宽比把图分桶（每个桶的像素数都约为 $$1024^2$$），每个 batch 只从一个桶里取，这样模型能直接生成横图、竖图，不再需要把所有图裁成正方形。

**Refiner。** SDXL 还附带一个 refiner：在同一个 latent 空间里另训的模型，专门处理噪声很小的最后一段去噪，用高质量数据训练，负责补细节。它的用法就是 [10.2 节](#102-图生图img2img)的图生图：base 生成 latent 后，refiner 只走低噪声的最后几步。refiner 只用 OpenCLIP bigG 一个文本编码器，并多一个美学评分条件。

**新 VAE。** 结构和 SD 1.x 相同，用更大的 batch 重新训练，局部细节更好；scaling factor 是 0.13025，SD 1.x 的 0.18215 不能混用（[4.2 节](#42-scaling-factor)）。它在 fp16 下容易数值溢出，Diffusers 默认把它升到 fp32 解码。

用 Diffusers 跑 base + refiner（需要下载权重、GPU）：

```python
import torch
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline

base = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
).to("cuda")
refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-refiner-1.0",
    text_encoder_2=base.text_encoder_2, vae=base.vae,     # 和 base 共用 bigG 与 VAE，省显存
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
).to("cuda")

prompt = "a majestic lion jumping from a big stone at night"
latents = base(
    prompt=prompt, num_inference_steps=40,
    denoising_end=0.8,                 # base 只走前 80% 的高噪声部分
    output_type="latent",              # 不解码，直接把 latent 交给 refiner
    # 尺寸条件的默认值：original_size=target_size=(1024, 1024)，crops_coords_top_left=(0, 0)
).images
image = refiner(
    prompt=prompt, num_inference_steps=40,
    denoising_start=0.8,               # refiner 从同一个位置接着走最后 20%
    image=latents,
).images[0]
```

### 11.3 SD3 与 T5 文本编码器

SD3 [[11]](#ref-11) 把 SD 1.5 的几个核心部件全换了，每一项都在别的文章里讲过：

- **去噪网络：MM-DiT。** U-Net 换成 Transformer，文本 token 和图像 token 各用一套权重，在注意力里拼在一起做联合注意力（公式见 [DiT 篇第 9 节](/deep-learning/dit/#9-后续发展)）。和 cross-attention 只让图像读文本不同，联合注意力里文本 token 也会随层数被图像更新。最大的模型约 80 亿参数，公开发布的 SD3 Medium 约 20 亿。
- **训练目标：Rectified Flow。** 不再预测噪声，而是预测从数据到噪声的直线路径上的速度（[Flow Matching 篇第 5 节](/deep-learning/flow-matching/#5-rectified-flow直线路径与-reflow)）；时间按 logit-normal 分布采样，高分辨率下做时间偏移（[Flow Matching 篇第 9 节](/deep-learning/flow-matching/#9-sd3-和-flux-里的-flow-matching)）。采样用 Euler（Diffusers 的 `FlowMatchEulerDiscreteScheduler`），默认 28 步；CFG 的公式不变。
- **latent：16 通道的 VAE。** 通道从 4 加到 16，文字和细节的重建好很多（[LDM 篇第 11.2 节](/deep-learning/latent-diffusion/#112-后来的发展)）。它的 config 里除了 `scaling_factor` 还有 `shift_factor`，编码后先减平移、再乘缩放。
- **三个文本编码器：CLIP ViT-L、OpenCLIP ViT-bigG、T5-XXL。** 两个 CLIP 的句子向量拼成 $$768 + 1280 = 2048$$ 维，和时间编码一起通过 adaLN 注入每个 block（全局条件）；两个 CLIP 的逐 token 输出（倒数第二层）按通道拼成 2048 维再补零到 4096 维，和 T5 的 4096 维逐 token 输出沿**序列**拼接，作为 MM-DiT 里的文本 token：

<span id="eq-14"></span>

$$
c_{\text{vec}} = \big[\,\text{pooled}_{\text{L}}\ \Vert\ \text{pooled}_{\text{bigG}}\,\big] \in \mathbb{R}^{2048},\qquad
c_{\text{ctx}} = \Big[\ \operatorname{pad}_{4096}\big(h_{\text{L}} \Vert h_{\text{bigG}}\big)\ ;\ h_{\text{T5}}\ \Big] \in \mathbb{R}^{(77 + L_{\text{T5}}) \times 4096}
\tag{14}
$$

其中 $$h_{\text{L}}, h_{\text{bigG}}$$ 是两个 CLIP 的 `[77, 768]`、`[77, 1280]` 逐 token 输出，$$\Vert$$ 是通道拼接，分号是序列拼接，$$L_{\text{T5}}$$ 是 T5 的 token 数（论文里也是 77，Diffusers 默认 256）。

**T5 是什么。** T5 [[13]](#ref-13) 是 Google 的编码器–解码器 Transformer，只在纯文本上预训练，所有任务都写成“输入一段文本、输出一段文本”。预训练任务是 **span corruption**：随机挖掉约 15% 的 token（挖的是连续的片段），每段换成一个哨兵 token，让解码器按顺序输出被挖掉的内容。例如原句 “Thank you for inviting me to your party last week.”：

```text
编码器输入：Thank you <X> me to your party <Y> week.
解码器目标：<X> for inviting <Y> last <Z>
```

要补对这些片段，编码器必须理解整句的语法、词序和词之间的关系；而且它是双向注意力，每个 token 都能看到前后文（CLIP 的文本编码器是因果的，见 [3.4 节](#34-clip-文本编码器保留全部-77-个向量)易错点 3）。文生图只用它的**编码器**并冻结：T5-XXL 一共约 110 亿参数，编码器约 47 亿，宽 4096。用 T5 编码器做文本条件的模型很多：Imagen、PixArt-α（[DiT 篇第 9 节](/deep-learning/dit/#9-后续发展)）、SD3、FLUX，以及视频模型 Wan 2.1 用的多语言版 umT5。

**为什么纯文本的大模型更好用。** Imagen [[12]](#ref-12) 比较了冻结的 CLIP 和 T5 文本编码器，结论是：**加大文本编码器对图文对齐和画质的提升，比加大扩散 U-Net 更明显**，人工评测也更偏好 T5-XXL 版本。CLIP 的文本编码器在这些地方偏弱：

- **对比学习不逼它理解词序。** 对比损失只要求把配对的描述和同一 batch 里的其他描述区分开，而大多数负样本在名词上就不同了，“马骑着宇航员”和“宇航员骑着马”这种只差词序的区分几乎从不需要，于是它的行为接近“词袋”（bag of words），对属性和物体的对应（“红色的方块和蓝色的球”）、空间关系、计数都不敏感。
- **训练文本短、容量小。** 网络图片的 alt-text 大多很短，再加上 77 个 token 的上限；SD 1.x 用的 CLIP ViT-L 文本编码器只有约 1.2 亿参数。
- **在图里写字。** 要把 prompt 里引号中的字逐个写对，需要细粒度的字面信息。SD3 论文的消融里，推理时去掉 T5 对美观度影响不大，但对复杂 prompt 的遵循和文字渲染下降明显。

**代价。** T5-XXL 编码器在 fp16 下约 9.4 GB，比 SD3 Medium 的 MM-DiT 本身还大。SD3 训练时对三个文本编码器各自独立地随机丢弃（置零）输出，所以推理时可以不加载 T5（下面代码的第二种写法），只用两个 CLIP，显存大幅降低，代价就是上面说的文字和复杂构图变差；另一个常见做法是把 T5 量化（见[高效推理第 6 节](/deep-learning/efficient-inference/#6-量化)）到 8 bit。

**FLUX 和视频模型。** FLUX.1 沿用这个模式并做了简化：只用 CLIP ViT-L 的句子向量做全局调制、T5-XXL 的 token 序列做文本 token，主干是双流加单流的 MM-DiT（[DiT 篇第 9 节](/deep-learning/dit/#9-后续发展)、[Vecset 路线第 5.3 节](/deep-learning/3dgen-vecset/#53-mmdit双流和单流)）。视频模型也是同样的结构：Wan 2.1 用冻结的 umT5 编码 prompt，DiT 通过 cross-attention 读取（[视频 DiT 篇第 9 节](/deep-learning/video-dit-vae/#9-和-wan-21-的差异)）。“冻结的大文本编码器 + 注意力读取逐 token 向量”从 SD 1.x 的 CLIP 一路沿用到现在，变的只是编码器的规模和读取方式。

用 Diffusers 跑 SD3（需要下载权重、GPU）：

```python
import torch
from diffusers import StableDiffusion3Pipeline

pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3-medium-diffusers", torch_dtype=torch.float16,
).to("cuda")
image = pipe(
    'a cat holding a sign that says "hello world"',
    num_inference_steps=28, guidance_scale=7.0,
).images[0]

# 不加载 T5：显存小得多，文字渲染和复杂 prompt 会变差
pipe_no_t5 = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3-medium-diffusers",
    text_encoder_3=None, tokenizer_3=None, torch_dtype=torch.float16,
).to("cuda")
```

### 11.4 四代对照

| | SD 1.5 | SD 2.x | SDXL | SD3 |
|---|---|---|---|---|
| 去噪网络 | U-Net，约 8.6 亿 | U-Net，约 8.7 亿 | U-Net，约 26 亿 | MM-DiT，约 20 亿（Medium）到 80 亿 |
| 文本编码器 | CLIP ViT-L（768） | OpenCLIP ViT-H（1024，倒数第二层） | CLIP ViT-L + OpenCLIP ViT-bigG（2048），另加 bigG 句子向量 | CLIP ViT-L + OpenCLIP ViT-bigG + T5-XXL |
| 文本注入 | cross-attention | cross-attention | cross-attention + 全局向量加到时间编码 | 联合注意力 + adaLN |
| latent 通道 | 4 | 4 | 4（新 VAE） | 16 |
| 训练目标 | $$\epsilon$$-prediction | 512-base：$$\epsilon$$；768-v：$$v$$ | $$\epsilon$$-prediction | Rectified Flow（预测速度） |
| 原生分辨率 | $$512^2$$ | $$512^2$$ / $$768^2$$ | $$1024^2$$，多长宽比 | $$1024^2$$，多长宽比 |

## 12. 总结

SD 1.x 的五个模块各管一件事，只有 U-Net 需要训练：

| 模块 | 输入 → 输出 | 参数 | 训练时 | 推理时 |
|---|---|---|---|---|
| Tokenizer | prompt → `[B, 77]` 下标 | 无 | 每个 batch 一次，10% 描述置空 | 正向、负向各一次 |
| CLIP 文本编码器 | `[B, 77]` → `[B, 77, 768]` | 约 1.2 亿，冻结 | 每个 batch 一次 | 只算一次，所有步共用 |
| VAE | 图像 ↔ `[B, 4, 64, 64]`，乘 / 除 0.18215 | 约 8400 万，冻结 | 只用编码器（或缓存 latent） | 只用解码器，一次 |
| U-Net | $$(z_t, t, c) \to \hat\epsilon$$ | 约 8.6 亿，**训练** | 每张图一次 | 每步一次，batch $$2B$$ |
| Scheduler | 加噪 / 走下一步 | 无 | 一次 `add_noise` | 每步一次 `step` |

训练和推理的对照：

| | 训练 | 文生图推理 |
|---|---|---|
| 起点 | 真实图像 $$x$$ | 随机 latent $$z_T$$ |
| VAE 编码器 | 用（或缓存 latent），编码后乘 0.18215 | 不用 |
| 加噪 | 一次 `add_noise`，随机 $$t$$ | 不用 |
| U-Net 调用 | 每张图一次 | 每步一次（CFG 时 batch 翻倍） |
| 文本条件 | 10% 换成空串 | 正向 + 负向两份 |
| 目标 | 已知的噪声 $$\epsilon$$ | 未知，靠 scheduler 迭代 |
| 损失和梯度 | MSE，反向传播只到 U-Net | 无 |
| VAE 解码器 | 不用 | 最后除以 0.18215 后用一次 |

最关键的一点：**训练时随机抽一个 $$t$$、一步造出 $$z_t$$，不需要走完整条链；推理时不知道干净的 latent，所以必须一步步反向走。** 这和 DDPM 完全一样，Stable Diffusion 只是把它搬到了 latent 空间，并加上了文本条件。

常用的推理操作都只改这条推理链上的一处（[第 10 节](#10-常用的推理操作)）：

| 操作 | 改动的位置 | 关键参数 |
|---|---|---|
| 负向提示 | CFG 的无条件分支：空串 → 负向 prompt | 只在 $$w > 1$$ 时起作用 |
| 图生图 | 起点：纯噪声 → 输入图加噪到 $$t_{\text{start}} \approx s \cdot T$$ | strength $$s$$：起点噪声和实际步数 $$\operatorname{int}(s \cdot N)$$ |
| 局部重绘 | 每步混合洞外的已知区域；或 `conv_in` 改成 9 通道 | 掩码 1 = 重画 |
| Textual Inversion | 词表多一个新词，只训练它的向量 | 一个 768 维向量 |

后续版本则沿三个方向改（[第 11 节](#11-之后的版本sd-2xsdxl-与-sd3)）：文本编码器从 CLIP ViT-L 换成 OpenCLIP ViT-H（SD 2.x）、两个 CLIP 拼接（SDXL）、再加上纯文本的 T5-XXL（SD3）；去噪网络从 8.6 亿参数的 U-Net 放大到 26 亿（SDXL），再换成 MM-DiT（SD3）；训练目标和 latent 从 $$\epsilon$$-prediction、4 通道换成 $$v$$-prediction（SD 2 768-v）和 Rectified Flow、16 通道（SD3）。不变的是“冻结的 VAE + 冻结的文本编码器 + 唯一训练的去噪网络”这个分工。

## 13. 自检

1. SD 由哪几个模块组成？哪些有参数、哪些训练？
2. 为什么 SD 保留 CLIP 的全部 77 个输出向量，而不是只用 `pooler_output`？
3. padding 和 `<EOS>` 都是 49407，怎样找到真正的结束位置？U-Net 会看到 padding 位置的向量吗？
4. scaling factor 0.18215 是怎么来的？编码后忘了乘、解码前忘了除，分别会怎样？
5. SD 1.x 的 scaled linear 调度和 DDPM 的线性调度有什么不同？“终点不是纯噪声”会带来什么问题？
6. 时间步 $$t$$ 和文本条件 $$c$$ 分别从哪里进入 U-Net？
7. cross-attention 里 Q、K、V 各来自哪里？注意力矩阵的 shape 是什么？softmax 在哪一维上做？
8. GEGLU 前馈网络的第一个线性层为什么是 $$C \to 8C$$？
9. SD 1.5 的 U-Net 为什么一共有 12 条 skip？UpBlock 为什么每个有 3 层？
10. 训练时为什么要以 10% 的概率把描述换成空串？为什么是空串而不是全零向量？
11. 一次 50 步、带 CFG 的生成里，U-Net、CLIP、VAE 解码器各调用几次？CFG 的拼接顺序写反会怎样？
12. 生成图像的宽高必须是 64 的倍数吗？
13. 负向 prompt 在 CFG 公式里替换了什么？和普通 CFG 相比，它多推了哪个方向？`guidance_scale = 1` 时它还有作用吗？
14. 用 SD 1.5 的 DDIM 调度做 50 步、strength = 0.6 的图生图，U-Net 实际调用几次（不算 CFG 的 batch 翻倍）？从哪个时间步开始？strength = 1 时和文生图完全一样吗？
15. SD3 为什么在两个 CLIP 之外再加 T5-XXL？推理时去掉 T5 会怎样？

<details markdown="1">
<summary>参考答案</summary>

1. Tokenizer、CLIP 文本编码器、VAE、U-Net、scheduler。Tokenizer 和 scheduler 没有参数；CLIP 和 VAE 预训练后冻结；只有 U-Net 训练。
2. U-Net 的每个空间位置要通过 cross-attention 关注不同的词（车的区域看 `red car`，背景看 `snowy road`）。平均或只取一个句子向量，这种按位置选词的能力就没有了。
3. argmax 返回第一个最大值的位置，就是真正的 `<EOS>`；或者看 `attention_mask`。U-Net 会看到：SD 1.x 对 77 个位置都不加 mask，padding 位置的输出带着整句的信息（因果注意力让它看过所有真实 token）。
4. 它是训练数据上 latent 标准差（约 5.49）的倒数，让 latent 接近单位方差，和噪声调度假设的数据尺度一致。忘了乘，训练数据尺度比噪声大 5 倍多，最后一步还残留大量信号；忘了除，解码出过曝、发灰或者色块的图。两者都不报错。
5. SD 在 $$\sqrt\beta$$ 上从 $$\sqrt{0.00085}$$ 线性插值到 $$\sqrt{0.012}$$，整体比 DDPM 的 $$10^{-4} \to 0.02$$ 温和；最大噪声水平下 $$\sqrt{\bar\alpha} \approx 0.068$$，还残留约 7% 的信号。推理却从纯高斯噪声开始，模型很难生成特别亮或特别暗的图。
6. 时间：正弦编码 → MLP 得到 `temb`（1280 维），每个 ResBlock 把它投影成每通道一个偏置加到特征图上。文本：在 Spatial Transformer 的 cross-attention 里作为 K、V。
7. Q 来自图像特征（每个空间位置一个 token），K、V 来自 77 个文本向量。注意力矩阵是 `[B, heads, HW, 77]`，softmax 在最后一维（77 个词）上做。
8. 线性层要一次输出 value 和 gate 两半，每半是 `inner_dim = 4C`，所以是 $$C \to 8C$$，再 `chunk` 成两份；第二个线性层是 $$4C \to C$$。
9. `conv_in` 的输出 1 条，前三个 DownBlock 各 2 层输出加 1 次下采样输出共 3 条，最后一个 DownBlock 不下采样只有 2 条：$$1 + 3 + 3 + 3 + 2 = 12$$。每个分辨率上正好有 3 条，所以每个 UpBlock 有 3 层、每层 pop 一条。
10. 让同一个 U-Net 同时学会有条件和无条件的预测，推理时才能做 CFG。推理时无条件分支用的是空串的 CLIP 编码（`<BOS><EOS><PAD>…`，并不为零），训练时必须一致。
11. U-Net 50 次（每次 batch $$2B$$）；CLIP 1 次（正向、负向一起编码）；VAE 解码器 1 次；VAE 编码器 0 次。写反了相当于往 prompt 的反方向推，生成的东西和 prompt “相反”。
12. 不必。官方 pipeline 只要求 8 的倍数（VAE 下采样 8 倍）；Diffusers 的 U-Net 在尺寸不整除时按 skip 的尺寸上采样。64 的倍数只是本文第 6 节教学版的要求，因为它上采样时固定放大 2 倍。
13. 替换了无条件分支：空串的编码 $$c_\varnothing$$ 换成负向 prompt 的编码 $$c_{\text{neg}}$$，即 $$\hat\epsilon = \epsilon_{\text{neg}} + w(\epsilon_c - \epsilon_{\text{neg}})$$。和普通 CFG 相比多出 $$-(w-1)(\epsilon_{\text{neg}} - \epsilon_u)$$，即沿“负向描述带来的方向”的反方向再推 $$w - 1$$ 倍。$$w = 1$$ 时这一项为 0，Diffusers 也不再做 CFG，负向 prompt 没有作用。
14. `int(50 × 0.6) = 30` 次，跳过调度表的前 20 个时间步，从 $$t = 981 - 20 \times 20 = 581$$ 开始。strength = 1 时从 $$t = 981$$ 开始，$$\sqrt{\bar\alpha_{981}} \approx 0.076$$，起点仍残留输入图的一部分信号，所以和从纯噪声出发的文生图不完全一样。
15. CLIP 的文本编码器是用对比学习在短的 alt-text 上训练的，只需区分配对和不配对的描述，对词序、属性和物体的对应、空间关系不敏感，接近词袋；也只有 77 个 token。T5 是在纯文本上用 span corruption 预训练的双向编码器，规模也大得多，更懂句子结构；Imagen 发现加大文本编码器比加大 U-Net 更有效。SD3 训练时对每个文本编码器独立随机丢弃，所以推理时可以不加载 T5，显存大幅降低，但复杂 prompt 的遵循和画面里的文字明显变差。

</details>

## 14. 要点回顾

- **Stable Diffusion 由哪些部分组成？** Tokenizer、CLIP 文本编码器、VAE、U-Net、scheduler。只有 U-Net 训练；tokenizer 和 scheduler 没有参数，CLIP 和 VAE 预训练后冻结。
- **和 DDPM 有什么不同？** 数学和训练目标相同。不同之处在于在 VAE 的 $$4 \times 64 \times 64$$ latent 里做扩散，用 CLIP 的逐 token 向量通过 cross-attention 做条件，推理时用 CFG。
- **文本怎么进入网络？** Prompt → 77 个 token → CLIP → `[B, 77, 768]`。在 U-Net 的 cross-attention 里，图像特征当 query，文本当 key/value，每个空间位置在 77 个词上做一次加权平均。保留全部 77 个向量，是为了让不同位置能关注不同的词。
- **时间怎么进入网络？** 正弦编码 → MLP → 在每个 ResBlock 里投影成每通道一个偏置，加到特征图上。
- **为什么要 scaling factor？** VAE latent 的标准差约 5.5，乘 0.18215 后接近 1，和扩散过程假设的数据尺度一致。编码后乘、解码前除。
- **U-Net 的结构？** $$N$$ 个 DownBlock（各存一个 skip，前 $$N-1$$ 个下采样）→ MidBlock → $$N$$ 个 UpBlock（倒序拼接 skip，前 $$N-1$$ 个上采样）。SD 1.5 是 4 层，通道 320/640/1280/1280，约 8.6 亿参数。
- **真实 SD 1.5 的 U-Net 比教学版多了什么？** ResBlock 后面的 attention 换成 Spatial Transformer（self-attention → cross-attention → GEGLU 前馈，都是 pre-norm 残差）；DownBlock 2 层、UpBlock 3 层；每层输出、每次下采样和 `conv_in` 都存 skip，共 12 条，UpBlock 每层 pop 一条。参数量 859,520,964。
- **一次训练做什么？** 编码图像 → 随机 $$t$$ 和噪声一步加噪 → 编码文本（10% 置空）→ U-Net 预测噪声 → MSE → 只更新 U-Net。
- **一次推理做什么？** 编码正向和负向 prompt 一次 → 从随机 latent 开始，每步 U-Net（batch 翻倍）+ CFG + scheduler → VAE 解码一次。
- **负向提示是什么？** 把 CFG 无条件分支里的空串换成负向 prompt，结果被推离负向描述；没有额外的模型和训练，只在 $$w > 1$$ 时起作用。
- **图生图怎么做？** VAE 编码输入图，按 strength $$s$$ 加噪到调度表里约 $$s \cdot T$$ 的位置，再走剩下的约 $$s \cdot N$$ 步。$$s$$ 越大越贴合 prompt、越不像输入。
- **局部重绘有哪两种？** 免训练版每步把洞外换回“原图加噪到同一步”，边界容易有拼接痕迹；专用模型把 `conv_in` 扩成 9 通道（带噪 latent 4 + 掩码 1 + 挖洞图 latent 4），新通道零初始化后微调。Diffusers 按 `unet.config.in_channels` 自动选择。
- **Textual Inversion 学什么？** 只学一个新词在 CLIP 输入层的向量，U-Net、CLIP、VAE 全部冻结，文件只有几 KB；还原度不如 DreamBooth 和 LoRA。
- **后续版本改了什么？** SD 2.x：OpenCLIP ViT-H（1024 维、倒数第二层），768 模型用 $$v$$-prediction。SDXL：26 亿参数的 3 级 U-Net，两个文本编码器拼成 2048 维，句子向量和原图尺寸、裁剪坐标、目标尺寸一起加到时间编码上，新 VAE 的 scaling factor 是 0.13025。SD3：MM-DiT + Rectified Flow + 16 通道 VAE，文本编码器再加 T5-XXL。
- **易错点**：scaling factor 编码后乘、解码前除；cross-attention 的 Q 来自图像、K/V 来自文本，softmax 在 77 个词上做；CFG 的拼接顺序和 `chunk` 顺序一致；scheduler 的 `prediction_type`、`init_noise_sigma`、`scale_model_input` 要和模型配套；官方 pipeline 只要求宽高是 8 的倍数；负向 prompt 替换的是无条件分支，不是额外的第三个分支；图生图的 `num_inference_steps` 不是实际步数，实际只走 `int(N × strength)` 步，strength = 1 也不是纯噪声；inpainting 掩码白色（1）表示重画，9 个输入通道的顺序要和训练时一致；SD 2 的 768 模型要配 `v_prediction`，SDXL 的 scaling factor 是 0.13025。
