---
date: 2026-11-27 03:55:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Diffusion, IP-Adapter, CLIP, Transformer, Control, Stable Diffusion]
keywords: >-
  IP-Adapter, image prompt, decoupled cross-attention, CLIP image embedding, OpenCLIP ViT-H/14, image projection, IP-Adapter Plus, IP-Adapter FaceID, Stable Diffusion 1.5, SDXL, ControlNet, T2I-Adapter, diffusers, PyTorch.
summary: >-
  IP-Adapter 怎么让 Stable Diffusion 接受"一张图"作为提示：用冻结的 CLIP 图像编码器提取参考图特征，投影成 4 个图像 token，再给 U-Net 的每个 cross-attention 加一对新的 K、V 投影，和文本分支解耦地各算一次注意力后相加。讲清楚为什么必须解耦、只训练 2200 万参数够在哪、训练数据和丢弃策略、推理时的 λ 和 CFG，给出 SD 1.5 上逐层精确并经过验证的实现，在 FashionMNIST 小扩散模型上实际训练并对比拼接和解耦、扫描 λ，以及 Diffusers 的用法、和 ControlNet / T2I-Adapter 的组合、Plus / Face / FaceID 等变体。
layout: note
title: "IP-Adapter：让扩散模型用图片当提示词"
description: "How IP-Adapter lets Stable Diffusion take an image as a prompt: CLIP image features projected to tokens, decoupled cross-attention with new key/value projections, why decoupling matters, training data and dropout, inference scale and CFG, an exact verified SD 1.5 implementation, diffusers usage, combining with ControlNet / T2I-Adapter, and the Plus / Face / FaceID variants."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# IP-Adapter：让扩散模型用图片当提示词

很多东西用文字说不清：一种具体的画风、一个人的长相、一件衣服的花纹。“把这张图的感觉画出来”最直接的办法是**把图本身当成提示**（image prompt）。

[T2I-Adapter](/deep-learning/t2i-adapter/) 和 [ControlNet](/deep-learning/controlnet/) 给的是**空间**条件：条件图和输出像素对齐，管的是“画在哪、什么形状”。IP-Adapter 给的是**内容和风格**条件：参考图和输出不需要对齐，管的是“画成什么样子”。它的做法是：

1. 用一个冻结的 CLIP 图像编码器（见[ViT 与 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）提取参考图的全局特征，投影成 **4 个图像 token**；
2. 在 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)）的每个 cross-attention（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）里，**另加一对 K、V 投影**专门处理这 4 个 token，和原来的文本注意力**分开算、结果相加**；
3. 只训练投影层和新加的 K、V，共约 **2200 万参数**，U-Net 和两个编码器都冻结。

训练完的 IP-Adapter 可以挂在同一底模的各种微调版本上，也可以和文本提示、ControlNet、T2I-Adapter 同时使用。

## 参考资料

本文主要参考 IP-Adapter 原论文 [[1]](#ref-1) 和官方仓库 [[2]](#ref-2)，Diffusers 的用法参考 [[3]](#ref-3)，权重文件见 [[4]](#ref-4)。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：Ye et al. *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models*. 2023. [arxiv.org/abs/2308.06721](https://arxiv.org/abs/2308.06721)。解耦 cross-attention、图像投影、训练数据和丢弃比例都来自这篇（第 4、5 节）。
- <a id="ref-2"></a>**[2] 官方仓库**：tencent-ailab/IP-Adapter [github.com/tencent-ailab/IP-Adapter](https://github.com/tencent-ailab/IP-Adapter)。训练脚本、Plus / FaceID 等变体的实现。
- <a id="ref-3"></a>**[3] Diffusers 文档**：Hugging Face Diffusers: IP-Adapter [huggingface.co/docs/diffusers/en/using-diffusers/ip_adapter](https://huggingface.co/docs/diffusers/en/using-diffusers/ip_adapter)。[第 9 节](#9-用-diffusers)的加载、调强度、缓存嵌入。
- <a id="ref-4"></a>**[4] 权重**：h94/IP-Adapter [huggingface.co/h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter)。[第 9.4 节](#94-常用权重)列出的各个权重文件。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景：要解决什么，朴素做法为什么不够，图像 token 为什么不能和文本 token 挤在一起 | 图像和文本各算各的注意力，再相加 |
| 2 | 符号约定 | $$c_t$$、$$c_i$$、$$W_k', W_v'$$、$$\lambda$$ 和哪些参数要训练 |
| 3 | 图像提示要解决什么，和 img2img（见[SD 篇第 10.2 节](/deep-learning/stable-diffusion/#102-图生图img2img)）、DreamBooth / LoRA、unCLIP 有什么不同 | 只训练一次，之后任何参考图都直接用 |
| 4 | 结构和公式：图像 token、解耦 cross-attention、为什么必须解耦 | 共用 Q，文本和图像各算一次 softmax，按 $$\lambda$$ 相加 |
| 5 | SD 1.5 上逐层精确的实现（2232 万参数），并验证 λ = 0 时等于原模型 | 残差不能在 attention 里再加一次 |
| 6 | 训练：数据、冻结、丢弃策略、训练一步 | 参考图 = 目标图；丢图像是把嵌入置零 |
| 7 | 推理：λ、CFG、和文本 / 空间控制组合 | λ 太大就不听文本 |
| 8 | 实验：在 FashionMNIST 的小扩散模型上对比拼接和解耦，扫描 λ | 拼接把文本挤掉；λ 越大越像参考图、越不听文本 |
| 9 | 用 Diffusers：加载、调强度、和 ControlNet 组合、缓存图像嵌入 | `load_ip_adapter`、`set_ip_adapter_scale` |
| 10 | 变体（Plus、Face、FaceID）、相关方法 | 主干不变，换的是参考图的特征 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

- **CLIP 图像编码器**：把一张图编码成一个和文本对齐的向量，见 [ViT 与 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)。
- **cross-attention**：U-Net 的每个位置用 query 去读文本 token 的 key / value，见 [Latent Diffusion 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)。
- **softmax**：注意力权重在所有 key 上归一化，和为 1，见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)。
- **ControlNet 和 T2I-Adapter**：同为“冻结 SD、加一个小模块”的思路，但给的是空间条件，见 [ControlNet 篇](/deep-learning/controlnet/)、[T2I-Adapter 篇](/deep-learning/t2i-adapter/)。

## 1. 背景

### 1.1 用一张参考图来提示，要解决什么

文字提示有它说不清的地方：同一句“一只狗在公园里”，画风、毛色、构图有无数种可能。如果手里有一张图，直觉上最省事的是**让模型照着这张图的“感觉”画**：借它的画风，借它里面的人物，或者借某个物体。这时参考图和输出不需要逐像素对齐，要传过去的是“画成什么样子”这类语义和风格，而不是“画在哪”（后者是 ControlNet 一类空间条件的事）。

### 1.2 朴素做法为什么不够

- **img2img**：把参考图加噪后当起点去噪，保留的是像素层面的布局和颜色，不是语义和风格。
- **[DreamBooth](/deep-learning/lora/#81-dreambooth-的做法) / [LoRA](/deep-learning/lora/#4-lora-的公式) 这类微调**：拿几张图微调模型，能学得很准，但每换一个人物、一种风格就要重新训练一次。
- **unCLIP 这类整个模型以图像嵌入为条件重新训练**：每个底模都要从头训练或全量微调，代价大。

此外还有一种最自然的轻量想法：不动模型，只把图像特征变成几个 token，直接拼到文本 token 后面，走原来的 cross-attention。这样做有一个更隐蔽的问题，下一小节会讲。前三种方法的逐项对比见[第 3.1 节](#31-几种参考一张图的方法)。

### 1.3 图像 token 不能和文本 token 挤在一起

IP-Adapter 把参考图变成 4 个 token，交给 U-Net 的 cross-attention 去读。最直接的做法是把它们拼到 77 个文本 token 后面，但这样两种 token 在同一个 softmax 里抢注意力。IP-Adapter 的做法是给图像 token 单独一套 key / value 和单独的 softmax，再把结果按 $$\lambda$$ 加到文本注意力的输出上（[第 4.3 节](#43-解耦-cross-attention)、[第 4.4 节](#44-为什么必须解耦)）。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 210" role="img" aria-label="拼接和解耦两种方式下，图像 token 分到的注意力">
  <text x="20" y="40" class="lane">拼接：81 个 token 共用一个 softmax</text>
  <rect x="20" y="55" width="680" height="34" fill="#eef4ff" stroke="#2a6fdb"/>
  <rect x="666" y="55" width="34" height="34" fill="#fffbeb" stroke="#f79009"/>
  <text x="340" y="77" text-anchor="middle">77 个文本 token：约 95%</text>
  <text x="705" y="106" text-anchor="end" class="sm" style="fill:#b54708">4 个图像 token：约 5%</text>
  <text x="20" y="140" class="lane">解耦：两个 softmax 各自归一化</text>
  <rect x="20" y="155" width="330" height="34" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="185" y="177" text-anchor="middle">文本注意力：权重和为 1</text>
  <text x="372" y="177" text-anchor="middle" class="lane">+ λ ×</text>
  <rect x="395" y="155" width="305" height="34" fill="#fffbeb" stroke="#f79009"/>
  <text x="547" y="177" text-anchor="middle">图像注意力：权重和也为 1</text>
</svg>
<figcaption>一个 query 的注意力分配（注意力分数差不多时）。拼接时图像 token 只占很小一部分；解耦后图像注意力单独归一化，它的影响由 λ 直接控制。</figcaption>
</figure>

### 1.4 IP-Adapter 巧妙在哪，读完应该知道什么

IP-Adapter 的思路可以概括成一句：**图像和文本各算各的注意力，最后再相加**。参考图先经冻结的 CLIP 图像编码器变成几个图像 token；每个 cross-attention 里给图像 token 另配一套可训练的 K、V，和原来的文本注意力解耦地各算一次 softmax，再按强度 $$\lambda$$ 相加。底模和编码器都不动，只训练一个小外挂，训练一次之后任何参考图都能直接使用，还能挂到同一底模的不同微调版本上。整体结构见[第 4.1 节](#41-整体数据流)。

读完这篇，应该能回答：为什么只靠 CLIP 图像特征传得过去语义和风格、传不过去细节（[第 3 节](#3-图像提示要解决什么)）；解耦 cross-attention 的公式和“为什么必须解耦”（[第 4 节](#4-结构和公式)）；SD 1.5 上怎样逐层精确地实现并验证（[第 5 节](#5-sd-15-上的精确实现)）；怎样训练和推理（[第 6 节](#6-训练)、[第 7 节](#7-推理)）；在一个小模型上实际训练出来，拼接和解耦差在哪、λ 怎样权衡（[第 8 节](#8-实验在-fashionmnist-上对比拼接和解耦)）；以及 Diffusers 用法和各种变体（[第 9 节](#9-用-diffusers)、[第 10 节](#10-变体和相关方法)）。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | SD 1.5 上的 shape |
|---|---|---|---|
| $$e_{\text{img}}$$ | CLIP 图像编码器输出的全局嵌入（冻结） | `image_embeds` | `[B, 1024]` |
| $$W_p, b_p$$ 和 LayerNorm | 投影层：图像嵌入 → $$N$$ 个 token（训练） | `ImageProjModel.proj`、`.norm` | $$W_p$$：$$(N \cdot 768) \times 1024$$ |
| $$N$$ | 图像 token 数 | `num_tokens` | 4（Plus 版 16） |
| $$c_t$$ | 文本 token | `text` | `[B, 77, 768]` |
| $$c_i$$ | 图像 token | `image_tokens` / `image_proj(...)` | `[B, 4, 768]` |
| $$Z$$ | U-Net 某一层的特征，作为 query 的输入 | `x` | `[B, HW, C]`，$$C$$ 为 320 / 640 / 1280 |
| $$W_q, W_k, W_v$$ | 原 cross-attention 的投影（冻结） | `to_q`、`to_k`、`to_v` | |
| $$W_k', W_v'$$ | 新加的图像 K、V 投影，每个 cross-attention 一对（训练，用 $$W_k, W_v$$ 初始化） | `to_k_ip`、`to_v_ip` | $$768 \to C$$ |
| $$\lambda$$ | 图像提示的强度，训练时为 1 | `scale` / `set_ip_adapter_scale()` | 标量 |
| $$d$$ | 注意力缩放用的维度 | `head_dim` | 每个头的维度 |

和全站记号的对应关系：本文沿用论文的写法，注意力公式里的 $$\sqrt d$$ 对应全站的 $$\sqrt{d_h}$$（每个头的维度）；$$c_t$$ 的下标 $$t$$ 表示文本（text），不是时间步。

## 3. 图像提示要解决什么

### 3.1 几种“参考一张图”的方法

| 方法 | 怎么用参考图 | 要训练吗 | 局限 |
|---|---|---|---|
| img2img | 参考图加噪后当作起点再去噪 | 不用 | 保留的是像素层面的**布局和颜色**；强度越大，保留得越少 |
| DreamBooth / LoRA | 拿几张参考图微调模型 | **每个新概念都要训练** | 每换一个人物、风格就要训一次 |
| unCLIP（如 DALL·E 2） | 整个模型用 CLIP 图像嵌入作条件训练 | 要从头训练或全量微调 | 代价大，而且换了底模就要重来 |
| **IP-Adapter** | CLIP 图像特征 → 新的 cross-attention 分支 | **只训练一次，之后任何参考图都直接用** | 细节保真度不如逐个微调；空间布局不受控 |

IP-Adapter 的定位是：像 unCLIP 一样“给一张图就能用”，又像 ControlNet 一样只训练一个外挂模块、底模冻结。

### 3.2 为什么用 CLIP 图像特征

CLIP 的图像编码器和文本编码器是对齐训练的，它的图像嵌入天然编码了“这张图是什么、什么风格”这类语义，而不是像素细节。SD 1.5 版本的 IP-Adapter 用的是 OpenCLIP **ViT-H/14**（见[ViT 与 CLIP 篇第 3 节](/deep-learning/vit-clip/#3-vit)），取的是它最后投影出来的全局图像嵌入（1024 维）。

这也决定了 IP-Adapter 的能力边界：**它看到的是 CLIP 看到的东西**。语义、风格、配色、大致构图能传过去；精确的人脸身份、文字、细小的花纹就容易丢，这正是后面 Plus、FaceID 等变体要补的地方（[10.1 节](#101-变体)）。

> **易错点**
>
> 1. **IP-Adapter 不是 img2img。** img2img 的参考图进入的是采样的**起点**，IP-Adapter 的参考图进入的是 **cross-attention 的条件**。前者保留像素层面的布局和颜色，后者保留语义和风格、不保留布局。
> 2. **图像编码器要和训练时一致。** SD 1.5 的 IP-Adapter 配 ViT-H/14；SDXL 的基础版配的是更大的 ViT-bigG/14。拿错图像编码器，嵌入维度可能刚好对得上（不报错），但语义完全错位。

## 4. 结构和公式

### 4.1 整体数据流

<figure class="ddpm-fig">
<svg viewBox="0 0 760 380" role="img" aria-label="IP-Adapter 整体结构">
  <defs><marker id="ia" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="io" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#f79009"/></marker></defs>
  <text x="20" y="40" class="lane">文本分支（原有）</text>
  <rect x="20" y="60" width="90" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="65" y="80" text-anchor="middle">文本提示</text><text x="65" y="96" text-anchor="middle" class="sm">“a dog …”</text>
  <rect x="130" y="60" width="120" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="190" y="80" text-anchor="middle">CLIP 文本编码器</text><text x="190" y="96" text-anchor="middle" class="sm">冻结</text>
  <rect x="270" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="325" y="80" text-anchor="middle">文本 token</text><text x="325" y="96" text-anchor="middle" class="sm">77 × 768</text>
  <line x1="110" y1="82" x2="128" y2="82" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="250" y1="82" x2="268" y2="82" stroke="#475467" marker-end="url(#ia)"/>
  <text x="20" y="230" class="lane" style="fill:#b54708">图像分支（新增）</text>
  <rect x="20" y="250" width="90" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="65" y="270" text-anchor="middle">图像提示</text><text x="65" y="286" text-anchor="middle" class="sm">参考图</text>
  <rect x="130" y="250" width="120" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="190" y="270" text-anchor="middle">CLIP 图像编码器</text><text x="190" y="286" text-anchor="middle" class="sm">冻结 · 1024 维</text>
  <rect x="270" y="250" width="110" height="44" rx="7" fill="#fffbeb" stroke="#f79009"/><text x="325" y="270" text-anchor="middle">Linear + LN</text><text x="325" y="286" text-anchor="middle" class="sm">→ 4 × 768</text>
  <line x1="110" y1="272" x2="128" y2="272" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="250" y1="272" x2="268" y2="272" stroke="#475467" marker-end="url(#ia)"/>
  <rect x="400" y="14" width="352" height="352" rx="10" fill="#eef4ff" stroke="#c7d7fe"/>
  <text x="412" y="40" class="lane">U-Net 里每个 cross-attention（16 个）</text>
  <rect x="420" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="475" y="80" text-anchor="middle">K, V 投影</text><text x="475" y="96" text-anchor="middle" class="sm">原有 · 冻结</text>
  <rect x="420" y="155" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="475" y="175" text-anchor="middle">Q 投影</text><text x="475" y="191" text-anchor="middle" class="sm">U-Net 特征 · 共用</text>
  <rect x="420" y="250" width="110" height="44" rx="7" fill="#fffbeb" stroke="#f79009"/><text x="475" y="270" text-anchor="middle">K′, V′ 投影</text><text x="475" y="286" text-anchor="middle" class="sm">新增 · 可训练</text>
  <line x1="380" y1="82" x2="418" y2="82" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="380" y1="272" x2="418" y2="272" stroke="#f79009" stroke-width="1.6" marker-end="url(#io)"/>
  <rect x="570" y="90" width="90" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="615" y="117" text-anchor="middle">Attention</text>
  <rect x="570" y="220" width="90" height="44" rx="7" fill="#fff" stroke="#f79009"/><text x="615" y="247" text-anchor="middle">Attention</text>
  <line x1="530" y1="88" x2="568" y2="104" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="530" y1="170" x2="568" y2="122" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="530" y1="184" x2="568" y2="232" stroke="#475467" marker-end="url(#ia)"/>
  <line x1="530" y1="266" x2="568" y2="250" stroke="#f79009" stroke-width="1.6" marker-end="url(#io)"/>
  <circle cx="690" cy="177" r="10" fill="#fff" stroke="#475467"/><text x="690" y="182" text-anchor="middle">+</text>
  <path d="M660,112 L690,112 L690,165" fill="none" stroke="#475467" marker-end="url(#ia)"/>
  <path d="M660,242 L690,242 L690,189" fill="none" stroke="#f79009" stroke-width="1.6" marker-end="url(#io)"/>
  <text x="696" y="222" class="sm" style="fill:#b54708">× λ</text>
  <line x1="700" y1="177" x2="744" y2="177" stroke="#475467" marker-end="url(#ia)"/>
  <text x="722" y="170" text-anchor="middle">Z</text>
  <text x="412" y="325" class="sm">K′、V′ 用文本的 K、V 权重初始化</text>
  <text x="412" y="343" class="sm">两个 softmax 分开算，λ = 0 时就是原模型</text>
  <text x="20" y="330" class="sm">橙色：可训练（投影层 + 16 对 K′、V′，共约 2200 万参数）</text>
  <text x="20" y="348" class="sm">其余全部冻结；图像嵌入每次生成只算一次</text>
</svg>
<figcaption>IP-Adapter 的结构（按论文图 2 重画）。左边是两个冻结的 CLIP 编码器，图像特征经过可训练的投影层变成 4 个 token。右边是 U-Net 里任意一个 cross-attention：Q 共用，文本和图像各有自己的 K、V，两次注意力的结果按 λ 相加。</figcaption>
</figure>

### 4.2 图像 token

CLIP 图像编码器输出一个 1024 维的全局嵌入 $$e_{\text{img}}$$。一个 1024 维的向量直接拿去做 cross-attention 只有 1 个 token，表达力太弱，所以先用一个线性层把它展开成 $$N = 4$$ 个 token，再做 LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）[[1]](#ref-1)：

$$
c_i = \operatorname{LN}\big(\operatorname{reshape}(W_p\, e_{\text{img}} + b_p)\big) \in \mathbb{R}^{N \times 768},\qquad W_p \in \mathbb{R}^{(N \cdot 768) \times 1024}
$$

768 是 SD 1.5 文本 token 的维度（`cross_attention_dim`），这样图像 token 和文本 token 形状一致。

### 4.3 解耦 cross-attention

原来的 cross-attention，$$Z$$ 是 U-Net 某一层的特征（作为 query），$$c_t$$ 是文本 token [[1]](#ref-1)：

$$
Z' = \operatorname{Attention}(Q, K, V) = \operatorname{Softmax}\Big(\frac{Q K^\top}{\sqrt d}\Big) V,\qquad
Q = Z W_q,\ K = c_t W_k,\ V = c_t W_v
$$

IP-Adapter 在**同一层**再加一组只给图像 token 用的 $$W_k', W_v'$$，**共用同一个 Q**，单独算一次注意力，然后相加：

$$
Z_{\text{new}} = \operatorname{Softmax}\Big(\frac{Q K^\top}{\sqrt d}\Big) V + \lambda \cdot \operatorname{Softmax}\Big(\frac{Q K'^\top}{\sqrt d}\Big) V',\qquad
K' = c_i W_k',\ V' = c_i W_v'
$$

其中 $$W_q, W_k, W_v$$ 冻结，训练的只有每个 cross-attention 新加的 $$W_k', W_v'$$（用 $$W_k, W_v$$ 初始化）和前面的投影层；$$\lambda$$ 训练时为 1，推理时设定（各符号的 shape 见[第 2 节](#2-符号约定)）。SD 1.5 的 U-Net 里有 16 个 cross-attention（编码器 6 个、中间 1 个、解码器 9 个），每个都加一对 $$W_k', W_v'$$。

### 4.4 为什么必须“解耦”

最直接的想法是把 4 个图像 token 拼到 77 个文本 token 后面，变成 81 个 token，走原来的 cross-attention。论文对比过这种做法，效果明显差。原因有两个 [[1]](#ref-1)：

1. **投影不对。** 原来的 $$W_k, W_v$$ 是为文本 token 训练的，现在冻结了。图像 token 只能靠前面的小投影层去“模仿”文本 token 的分布，才能被 $$W_k, W_v$$ 正确理解，这个约束太紧。解耦以后，图像有自己可训练的 $$W_k', W_v'$$。
2. **两种 token 在同一个 softmax**（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）**里抢注意力。** 拼在一起时，注意力权重在 81 个 token 上归一化，图像 token 多拿一点，文本 token 就少拿一点，两者互相挤占，也没有一个干净的旋钮来调图像的强度。解耦以后两个 softmax 各自归一化，$$\lambda$$ 就是图像分支的强度。

T2I-Adapter 论文里的 style adapter 用的就是拼接的做法（见 [T2I-Adapter 篇第 6.1 节](/deep-learning/t2i-adapter/#61-数据和冻结)），IP-Adapter 可以看作对它的改进。

#### 数值示例：拼接时图像 token 分到多少

假设某个 query 对所有 token 的注意力分数差不多。拼接时 81 个 token 平分权重，4 个图像 token 合起来只分到 $$4 / 81 \approx 4.9\%$$，参考图几乎不起作用；想让它起作用，就要让图像 token 的分数远高于文本，又会把文本挤掉。解耦后，图像注意力的权重在 4 个图像 token 上单独归一化，和为 1，再乘 $$\lambda$$：$$\lambda = 0$$ 时完全是原模型，$$\lambda = 1$$ 时图像和文本的贡献在同一个量级。

### 4.5 两个初始化细节

- **$$W_k', W_v'$$ 从 $$W_k, W_v$$ 复制。** 起点上图像分支和文本分支“说同一种语言”，训练只需要在这个基础上调整，收敛更快。
- **没有零初始化**（见[神经网络基础第 3.1.2 节](/deep-learning/nn-basics/#312-零初始化让新模块从什么都不做开始)）**。** 和 ControlNet 的零卷积（见[ControlNet 篇第 5.1 节](/deep-learning/controlnet/#51-零卷积)）不同，图像分支在 $$\lambda = 1$$ 时从第一步就会改变输出（[5.2 节](#52-验证参数量和-λ--0)的检查直接显示了这一点）。保证“能退回原模型”的是推理时的 $$\lambda = 0$$，而不是初始化。

> **易错点**
>
> 1. **残差连接**（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）**在 Transformer**（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）**block 里，不在 attention 里。** SD 的 `BasicTransformerBlock` 是 `x = attn2(norm2(x), context) + x`，cross-attention 本身只返回 $$Z_{\text{new}}$$。自己实现解耦 attention 时，如果在里面又加一次输入 $$x$$，残差就被加了两次，输出会整体漂移（$$\lambda = 0$$ 的检查也过不了）。
> 2. **λ 乘在注意力输出上，不是乘在图像 token 上。** 先把 $$c_i$$ 乘以 $$\lambda$$ 再算 $$K', V'$$，改变的是 softmax 之后注意力分布的形状，强度和 λ 不再是线性关系，调起来很难预测。

## 5. SD 1.5 上的精确实现

下面的代码直接挂在 [SD 篇](/deep-learning/stable-diffusion/)的 `SD15UNet` 上，结构和官方 `ip-adapter_sd15.bin` 一一对应。

#### 最小版本：拼接和解耦的对比

用随机的 query、key、value 比较拼接和解耦两种做法：

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
d = 64
q = torch.randn(1, 1, d)                                  # U-Net 里某个位置的 query
k_txt, v_txt = torch.randn(1, 77, d), torch.randn(1, 77, d)   # 77 个文本 token
k_img, v_img = torch.randn(1, 4, d), torch.randn(1, 4, d)     # 4 个图像 token

# 拼接：文本和图像 token 在同一个 softmax 里竞争
k_cat, v_cat = torch.cat([k_txt, k_img], 1), torch.cat([v_txt, v_img], 1)
w = torch.softmax(q @ k_cat.transpose(1, 2) / d ** 0.5, -1)
print(round(w[..., 77:].sum().item(), 3))                 # 图像 token 只分到很小一部分注意力

# 解耦：两个 softmax 分开算，再按 λ 相加
def decoupled(lam):
    z_txt = F.scaled_dot_product_attention(q, k_txt, v_txt)
    z_img = F.scaled_dot_product_attention(q, k_img, v_img)
    return z_txt + lam * z_img

z_text_only = F.scaled_dot_product_attention(q, k_txt, v_txt)
print(torch.equal(decoupled(0.0), z_text_only))           # True：λ = 0 精确退回原模型
# λ = 1：输出明显改变，图像分支开始起作用
print(round((decoupled(1.0) - z_text_only).norm().item(), 2))
```

### 5.1 投影层和解耦 cross-attention

```python
import math
import torch
import torch.nn as nn


class ImageProjModel(nn.Module):
    """CLIP 全局图像嵌入 [B, 1024] → 4 个图像 token [B, 4, 768]"""
    def __init__(self, image_embed_dim=1024, cross_attention_dim=768, num_tokens=4):
        super().__init__()
        self.num_tokens, self.dim = num_tokens, cross_attention_dim
        self.proj = nn.Linear(image_embed_dim, num_tokens * cross_attention_dim)
        self.norm = nn.LayerNorm(cross_attention_dim)

    def forward(self, image_embeds):
        tokens = self.proj(image_embeds).view(-1, self.num_tokens, self.dim)   # [B, 4, 768]
        return self.norm(tokens)


class IPCrossAttention(nn.Module):
    """解耦 cross-attention：同一个 Q，文本和图像各用自己的 K、V，结果相加"""
    def __init__(self, base_attn, image_context_dim=768, num_tokens=4, scale=1.0):
        super().__init__()
        self.base = base_attn.requires_grad_(False)              # 原来的 attn2（冻结）
        dim = base_attn.to_q.out_features
        self.to_k_ip = nn.Linear(image_context_dim, dim, bias=False)   # W'_k（可训练）
        self.to_v_ip = nn.Linear(image_context_dim, dim, bias=False)   # W'_v（可训练）
        with torch.no_grad():                                    # 用文本的 W_k、W_v 初始化
            self.to_k_ip.weight.copy_(base_attn.to_k.weight)
            self.to_v_ip.weight.copy_(base_attn.to_v.weight)
        self.num_tokens, self.scale = num_tokens, scale

    def attend(self, q, k, v):
        b = self.base
        k, v = b.split_heads(k), b.split_heads(v)
        weights = (q @ k.transpose(-2, -1) / math.sqrt(b.head_dim)).softmax(dim=-1)
        return weights @ v                                       # [B, h, N, d]

    def forward(self, x, context):
        # context = [文本 token (77) ; 图像 token (4)]，在最后 num_tokens 个位置切开
        text, image = context[:, :-self.num_tokens], context[:, -self.num_tokens:]
        b = self.base
        q = b.split_heads(b.to_q(x))                             # 共用的 Q，[B, h, N, d]
        out_text = self.attend(q, b.to_k(text), b.to_v(text))                # Attn(Q, K, V)
        # Attn(Q, K', V')
        out_image = self.attend(q, self.to_k_ip(image), self.to_v_ip(image))
        out = out_text + self.scale * out_image                  # Z = Z_text + λ·Z_image
        return b.to_out(out.transpose(1, 2).reshape(x.shape))    # 不在这里加残差


def install_ip_adapter(unet, num_tokens=4, scale=1.0):
    """把 SD15UNet 里所有 BasicTransformerBlock 的 attn2 换成解耦版；返回新增的模块"""
    unet.requires_grad_(False)
    new = []
    for m in unet.modules():
        if isinstance(m, BasicTransformerBlock):
            m.attn2 = IPCrossAttention(m.attn2, num_tokens=num_tokens, scale=scale)
            new.append(m.attn2)
    return new


def set_ip_scale(unet, scale):
    for m in unet.modules():
        if isinstance(m, IPCrossAttention):
            m.scale = scale
```

U-Net 的调用方式不用改：图像 token 拼在文本 token 后面作为同一个 `context` 传进去，由每个 `IPCrossAttention` 自己在最后 4 个位置切开。官方实现（以及 Diffusers 的 `IPAdapterAttnProcessor`）也是这样传的。

### 5.2 验证：参数量和 λ = 0

```python
torch.manual_seed(0)
unet = SD15UNet().eval()
z, t = torch.randn(1, 4, 16, 16), torch.tensor([500])
text = torch.randn(1, 77, 768)
with torch.no_grad():
    ref = unet(z, t, text)                                       # 原模型，只有文本

proj = ImageProjModel()
layers = install_ip_adapter(unet)
n_train = sum(p.numel() for p in proj.parameters()) + \
          sum(p.numel() for m in layers for p in m.parameters() if p.requires_grad)
print(len(layers), n_train)                                      # 16 22319616（论文：约 22M）

image_tokens = proj(torch.randn(1, 1024))                        # CLIP 图像嵌入 → [1, 4, 768]
context = torch.cat([text, image_tokens], dim=1)                 # [1, 81, 768]
with torch.no_grad():
    set_ip_scale(unet, 0.0)
    assert torch.allclose(unet(z, t, context), ref, atol=1e-5)   # λ = 0：等于原模型
    set_ip_scale(unet, 1.0)
    print((unet(z, t, context) - ref).abs().mean() > 0)          # tensor(True)：λ = 1 就有影响
```

参数量拆开看：

| 部分 | 参数 |
|---|---|
| 投影层 `Linear(1024, 3072)` + `LayerNorm(768)` | 3,150,336 |
| 16 对 $$W_k', W_v'$$（`768 → 320/640/1280`，无偏置） | 19,169,280 |
| 合计 | **22,319,616** |

只占 U-Net（8.6 亿）的 2.6%，比 T2I-Adapter（7700 万）和 ControlNet（3.6 亿）都小得多。

> **易错点**
>
> 1. **切分 token 的位置要和拼接一致。** 这里约定图像 token 在最后 `num_tokens` 个；如果拼接时放在前面、或者 Plus 版本换成了 16 个 token 而这里还写 4，代码不会报错，但文本和图像的 K、V 会错位。
> 2. **CFG**（见[DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）**的负分支也有图像 token。** 无条件分支用的是**全零图像嵌入**经过投影层得到的 token（和训练时“丢掉图像”的做法一致，见 [6.2 节](#62-丢弃策略)），不是直接去掉这 4 个 token。
> 3. **在 GPU 上做 λ = 0 的检查，要注意 TF32。** `context[:, :-num_tokens]` 切出来的文本 token 在内存里不连续，GPU 可能换一条计算路径；开着 TF32 时，结果和原模型会差 $$10^{-4}$$ 量级，看起来像实现错了。上面的检查在 CPU 上跑；在 GPU 上要关掉 TF32 再比较（[第 8.2 节](#82-λ--0-的检查)）。

## 6. 训练

### 6.1 数据和设置

- 数据：约 1000 万图文对（LAION-2B 和 COYO-700M 的子集）。**参考图就是目标图本身**，不需要成对的“参考图 → 结果图”数据； [[1]](#ref-1)
- 底模：SD 1.5，图像编码器 OpenCLIP ViT-H/14，两者和文本编码器都冻结；
- 分辨率 512，AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），学习率 $$10^{-4}$$，weight decay 0.01，8 张 V100 训练约 100 万步（每卡 batch 8）。

“参考图 = 目标图”看起来像在学复制，但 CLIP 的全局嵌入只保留了语义和风格，丢掉了大部分空间细节，所以模型学到的是“按这个语义和风格去生成”，而不是逐像素复制。

### 6.2 丢弃策略

为了推理时能用 CFG，训练时按小概率丢掉条件：

| 情况 | 概率 | 做法 |
|---|---|---|
| 只丢文本 | 0.05 | caption 换成空串 |
| 只丢图像 | 0.05 | CLIP 图像嵌入置零 |
| 同时丢 | 0.05 | 两者都丢 |
| 都保留 | 0.85 | |

### 6.3 训练一步

用 [5.1 节](#51-投影层和解耦-cross-attention)的模块，`unet` 是已经 `install_ip_adapter` 过的 `SD15UNet`；`vae`、文本编码器、图像编码器都冻结。图像编码器可以用 `transformers` 的 `CLIPVisionModelWithProjection`，它的 `.image_embeds` 就是 1024 维的全局嵌入：

```python
import torch
import torch.nn.functional as F


def ip_adapter_training_step(batch, vae, text_encoder, image_encoder, unet, image_proj,
                             noise_scheduler, empty_text):
    # batch["pixel_values"]: 目标图像 [B, 3, 512, 512]，范围 [-1, 1]
    # batch["clip_images"]: 同一张图按 CLIP 的方式预处理 [B, 3, 224, 224]
    # batch["input_ids"]: [B, 77]；empty_text: 空串的文本 token [1, 77, 768]
    B = batch["pixel_values"].shape[0]
    with torch.no_grad():
        latents = vae.encode(batch["pixel_values"]).latent_dist.sample()
        latents = latents * vae.config.scaling_factor            # 0.18215
        text = text_encoder(batch["input_ids"])[0]                # [B, 77, 768]
        image_embeds = image_encoder(batch["clip_images"]).image_embeds   # [B, 1024]

    # 6.2 节的丢弃：r < 0.05 丢图像，0.05～0.10 丢文本，0.10～0.15 都丢
    r = torch.rand(B, device=latents.device)
    drop_image = (r < 0.05) | ((r >= 0.10) & (r < 0.15))
    drop_text = (r >= 0.05) & (r < 0.15)
    image_embeds = torch.where(drop_image[:, None], torch.zeros_like(image_embeds),
                               image_embeds)
    text = torch.where(drop_text[:, None, None], empty_text.expand_as(text), text)

    noise = torch.randn_like(latents)
    t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (B,),
                      device=latents.device)
    noisy = noise_scheduler.add_noise(latents, noise, t)

    context = torch.cat([text, image_proj(image_embeds)], dim=1)  # [B, 81, 768]
    pred = unet(noisy, t, context)                                # 冻结，但不能 no_grad
    return F.mse_loss(pred.float(), noise.float())
```

优化器里只放 `image_proj.parameters()` 和每个 `IPCrossAttention` 的 `to_k_ip`、`to_v_ip`。

> **易错点**
>
> 1. **“丢图像”是把嵌入置零，不是去掉 token。** 全零嵌入经过 Linear 得到偏置 $$b_p$$，再过 LayerNorm 得到 $$\operatorname{LN}(b_p)$$，仍然是 4 个固定的 token（一般不等于 LayerNorm 的偏置 $$\beta$$）。推理时 CFG 的负分支要用同样的方式得到，否则训练和推理对不上。
> 2. **CLIP 预处理和 VAE**（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）**预处理是两套。** 进 VAE 的是 $$[-1, 1]$$、512×512；进 CLIP 的是按 CLIP 的均值方差归一化、224×224。直接把 VAE 的输入喂给 CLIP，不会报错，但嵌入是错的。
> 3. **底模冻结不等于 U-Net 前向可以 no_grad。** 梯度要穿过冻结的 U-Net 才能回到 $$W_k', W_v'$$ 和投影层。

## 7. 推理

### 7.1 λ 和 CFG

推理时有两个强度：

- **λ**（Diffusers 里用 `pipe.set_ip_adapter_scale()` 设置）：图像提示的强度，乘在图像分支的注意力输出上；
- **CFG 的 $$w$$**（`guidance_scale`）：正分支同时带文本和图像条件，负分支是空文本 + 全零图像嵌入：

$$
\hat\epsilon = \epsilon_\theta(z_t, \varnothing_t, \varnothing_i) + w\,\big(\epsilon_\theta(z_t, c_t, c_i) - \epsilon_\theta(z_t, \varnothing_t, \varnothing_i)\big)
$$

经验上：

| 用法 | λ | 文本 |
|---|---|---|
| 只用图像提示（生成参考图的“变体”） | 1.0 | 空串 |
| 图像 + 文本（参考图的风格，文本改内容） | 0.5 左右 | 正常写 |
| 只想借一点风格或配色 | 0.2～0.4 | 正常写 |

λ 太大时文本几乎不起作用（图像 token 的信息比文本具体得多），这是 IP-Adapter 最常见的“不听 prompt”问题，调小 λ 就好。[第 8.4 节](#84-λ-扫描)在一个小模型上量化了这个取舍。

### 7.2 和空间控制一起用

IP-Adapter 改的是 cross-attention，ControlNet 和 T2I-Adapter 改的是卷积特征和 skip，**三者作用在 U-Net 的不同位置，可以直接同时挂上**，各自的强度独立调：

| 组合 | 效果 |
|---|---|
| IP-Adapter + 文本 | 参考图的风格，文本描述的内容 |
| IP-Adapter + ControlNet / T2I-Adapter（姿态、深度、边缘） | 参考图的外观，条件图的结构 |
| IP-Adapter + LoRA | 一般可以叠加；两者都改了风格时要降低各自的强度 |

而且因为底模冻结，同一个 IP-Adapter 一般可以直接用在同一底模的社区微调版本上（比如 SD 1.5 的各种写实、动漫微调模型）。

> **易错点**
>
> 1. **图像嵌入每次生成只需要算一次。** CLIP 编码器不依赖 $$z_t$$ 和 $$t$$，图像 token 在整个采样过程中不变。批量生成、或者同一张参考图配多个 prompt 时，把嵌入缓存下来（[9.3 节](#93-缓存图像嵌入)）。
> 2. **参考图的背景也会被“学”过去。** CLIP 嵌入是整张图的语义，参考图里的背景、画框、文字水印都会影响结果。只想要主体时，先把参考图裁剪到主体。

## 8. 实验：在 FashionMNIST 上对比拼接和解耦

在 SD 1.5 上训练 IP-Adapter 要上千万对图文数据和几百个 GPU 日。这里把[第 5.1 节](#51-投影层和解耦-cross-attention)的同一份代码搬到 [ControlNet 篇第 6 节](/deep-learning/controlnet/)、[T2I-Adapter 篇第 7 节](/deep-learning/t2i-adapter/)用过的 FashionMNIST 小扩散模型上，回答三个问题：λ = 0 是不是真的等于原模型；同样训练下，拼接和解耦差在哪；λ 怎样在“像参考图”和“听文本”之间取舍。代码在 `code/adapters/ip_adapter.py`，在单张 A100 上全部跑完约 9 分钟。

### 8.1 设置

| SD 1.5 | 这里 |
|---|---|
| 文本编码器输出的 77 个文本 token | 每个类别 4 个可学习的“文本 token”（64 维）；第 11 个类别 ∅ 相当于空串 |
| U-Net 里的 16 个 cross-attention | Tiny U-Net（50 万参数）里的 2 个：14×14 的中间层和 28×28 的解码层，都是 `x = attn2(norm2(x), context) + x` |
| 冻结的 CLIP ViT-H 图像编码器，1024 维 | 在 FashionMNIST 上训练的小 CNN 分类器（测试准确率 89.5%），取 128 维全局特征，冻结 |
| 投影层 1024 → 4 × 768 | 128 → 4 × 64 |
| `ImageProjModel`、`IPCrossAttention` | 第 5.1 节的代码，只改了维度 |

底模要重新训练。ControlNet、T2I-Adapter、LoRA 三篇共用的 Tiny U-Net 把类别嵌入加在时间嵌入上，没有文本的 K、V，也就谈不上“拼接还是解耦”。这里的类别**只**通过 cross-attention 进入网络，和 SD 里文本的位置一样。底模训练 4000 步，10% 的样本丢掉类别（为了 CFG）。

两种注入方式都冻结底模，训练设置完全相同，都按[第 6 节](#6-训练)：参考图就是目标图本身；文本、图像、两者各以 5% 的概率丢弃；AdamW，学习率 $$10^{-4}$$，weight decay 0.01，batch 128，20000 步。

- **拼接**（[第 4.4 节](#44-为什么必须解耦)的朴素做法）：4 个图像 token 接在 4 个文本 token 后面，走原来冻结的 $$W_k, W_v$$ 和同一个 softmax，只训练投影层，33,152 个参数；
- **解耦**（IP-Adapter）：投影层，加上 2 对用 $$W_k, W_v$$ 初始化的 $$W_k', W_v'$$，共 51,584 个参数。

评估用 DDIM 20 步，CFG $$w = 3$$，负分支是空文本加全零图像嵌入（[第 5.2 节](#52-验证参数量和-λ--0)易错点 2），$$x_T$$ 固定。为了不让“当条件的网络”同时当裁判，另外训练了一个结构不同的 CNN（测试准确率 90.5%）专门打分：

- **参考图和文本冲突**（200 对：参考图是类别 A，文本是另一个类别 B）。**参考相似度**：生成图和参考图在打分网络特征上的余弦相似度。**文本遵从率**：生成图被判成 B 的比例。另外记下被判成 A 的比例。
- **参考图和文本一致**（另外 200 张，文本就是参考图自己的类别）。除了参考相似度和类别准确率，还做一次**检索**：在同类的 1000 张测试图里找出和生成图最像的 5 张，看参考图本身在不在里面（随机水平 0.5%）。这一项排除了“只是像这一类”，看的是这张参考图自己的特点有没有传过去。

### 8.2 λ = 0 的检查

[第 5.2 节](#52-验证参数量和-λ--0)的检查在这里也成立。随机输入下，λ = 0 的解耦模型和底模在 CPU 的 FP32 上最大误差是 **0**，逐位相同；λ = 1 时平均差 0.15。

第一次在 GPU 上跑，误差是 $$3.2\times10^{-4}$$。问题不在逻辑：底模自己分别用“连续的 context”和“从更长的 context 里切出来的、内存不连续的 context”算一次，也差这么多。`IPCrossAttention` 里的 `context[:, :-num_tokens]` 正是这样一个切片，GPU 对它换了一条计算路径，TF32（约 3 位有效数字）的误差就显出来了。把 `torch.backends.cudnn.allow_tf32` 和 `torch.backends.cuda.matmul.allow_tf32` 都关掉以后，GPU 上的误差是 $$7\times10^{-7}$$。所以在 GPU 上验证 λ = 0 时，要么关掉 TF32，要么把容差放宽到 $$10^{-3}$$ 量级，否则会误以为实现错了。

### 8.3 拼接 vs 解耦

| | 底模（只有文本） | 拼接 | 解耦（λ = 1） |
|---|---:|---:|---:|
| 训练损失（最后 1250 步的平均） | 0.0752 | 0.0731 | **0.0722** |
| 冲突：参考相似度 | 0.544 | 0.835 | 0.714 |
| 冲突：文本遵从率 | 81% | 21% | 53% |
| 冲突：被判成参考图的类别 | 2.5% | 44.5% | 16.5% |
| 一致：参考相似度 | 0.869 | 0.908 | **0.923** |
| 一致：类别准确率 | 86% | 77.5% | **87%** |
| 一致：参考图排进前 5 | 1% | 5% | **10%** |

（底模的训练损失是它自己训练最后 250 步的平均，没有图像条件，只作参照。）

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/ip-adapter/ip_adapter_training.png" alt="拼接和解耦的训练损失、参考相似度和文本遵从率随训练步数的变化">
  <figcaption>图 8.1：左：训练损失；中：文本和参考图一致时的参考相似度；右：冲突时的参考相似度（实线）和文本遵从率（虚线）。都在 λ = 1 下评估，点线是只有文本的底模。</figcaption>
</figure>

1. **拼接把文本挤掉了。** 冲突时只有 21% 的结果听文本，44.5% 直接画成了参考图的类别，而且训练越久，文本遵从率越低（图 8.1 右）。测一下拼接模型的注意力（`ip_adapter.py --attn-share`）：两个 cross-attention 里，4 个图像 token 合起来分到 49%–55% 的注意力，正是[第 4.4 节](#44-为什么必须解耦)数值示例里“分数差不多时按个数平分”的情形（这里是 $$4/8$$，SD 1.5 上是 $$4/81$$）。也就是说，文本分到的注意力从 100% 降到了一半左右；而图像 token 是经过文本的 $$W_k, W_v$$ 读进来的，相当于多了 4 个“说参考图那一类”的文本 token，生成结果自然被拉向参考图的类别。
2. **文本和参考图一致时，拼接也会伤到文本。** 两个条件说的是同一类，拼接的类别准确率却从底模的 86% 掉到 77.5%；解耦是 87%，和底模持平。参考相似度、检索、训练损失也都是解耦更好。
3. **只看冲突时的取舍，拼接并不更差。** 在[图 8.2](#84-λ-扫描) 右图里，拼接的点大致落在解耦的 λ 曲线往外延长的方向上，并没有被压在下面。它的问题是固定在“图像压倒文本”的那一端，没有旋钮可调。

### 8.4 λ 扫描

| λ | 冲突：参考相似度 | 冲突：文本遵从率 | 冲突：判成参考类 | 一致：参考相似度 | 一致：类别准确率 | 一致：参考图排进前 5 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.544 | 81% | 2.5% | 0.869 | 86% | 1% |
| 0.25 | 0.576 | 80.5% | 4% | 0.893 | 85.5% | 0.5% |
| 0.5 | 0.620 | 73.5% | 7.5% | 0.909 | 88% | 3% |
| 0.75 | 0.670 | 63.5% | 11% | 0.917 | 88% | 7.5% |
| 1.0 | 0.714 | 53% | 16.5% | 0.923 | 87% | 10% |
| 1.5 | 0.773 | 31.5% | 27.5% | 0.924 | 84.5% | 17% |

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/ip-adapter/ip_adapter_lambda_sweep.png" alt="λ 扫描：参考相似度和文本遵从率的取舍">
  <figcaption>图 8.2：参考图和文本冲突时的 λ 扫描。左：参考相似度、文本遵从率和“判成参考图类别”的比例随 λ 的变化，点线是拼接；右：两者的取舍，菱形是只有文本的底模，星号是拼接。</figcaption>
</figure>

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/ip-adapter/ip_adapter_samples.png" alt="不同 λ 下的生成样本">
  <figcaption>图 8.3：参考图和文本冲突时的样本。每行左边是参考图，行标签是参考图类别和文本类别；同一行用同一个 $$x_T$$，最后一列是拼接（没有 λ）。</figcaption>
</figure>

- **λ 是一个单调、可预测的旋钮。** 冲突时，参考相似度从 0.544 升到 0.773，文本遵从率从 81% 降到 31.5%；λ = 0 时和底模完全一样。
- **小的 λ 几乎不伤文本。** λ ≤ 0.25 时文本遵从率基本不变，0.5 时还有 73.5%，到 1.5 只剩 31.5%。这就是[第 7.1 节](#71-λ-和-cfg)的经验：图像加文本时取 0.5 左右，λ 太大就不听文本。
- **文本和参考图一致时，λ 到 1 都是净收益。** 类别准确率保持在 86%–88%，参考相似度和检索一路上升；λ = 1.5 时准确率才开始下降。
- **样本**：Boot → Sandal 那一行，λ = 0 是镂空的凉鞋，λ 越大鞋面越实、越像靴子，拼接直接画成了靴子的轮廓；Bag → Dress 那一行，λ 越大裙子越宽、越方。
- **个体细节传过去的有限。** 检索从 1% 升到 10%（λ = 1）、17%（λ = 1.5），远高于随机的 0.5%，说明参考图自己的特点也传过去了一些。但这里的“图像编码器”是个分类器，特征主要编码类别，这和[第 3.2 节](#32-为什么用-clip-图像特征)说的“它看到的是 CLIP 看到的东西”是同一个道理：编码器保留了什么，IP-Adapter 才能传什么。

### 8.5 局限

- 每个设置只跑了一个种子。
- 只有 2 个 cross-attention、4 个文本 token，和 SD 1.5 的 16 层、77 个 token 差得很远；第 4.4 节数值示例里的 $$4/81$$，在这里是 $$4/8$$。
- FashionMNIST 上参考图的信息主要就是类别，测不了“风格”的迁移。
- 拼接按论文对比的做法只训练投影层，可训练参数比解耦少 36%。
- 训练到 20000 步时曲线已基本走平，但没有完全收敛。3000 步时各项差距更小，方向相同。

## 9. 用 Diffusers

### 9.1 加载和生成

```python
import torch
from diffusers import StableDiffusionPipeline
from diffusers.utils import load_image

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
pipe.set_ip_adapter_scale(0.6)                       # λ

ref = load_image("reference.png")
out = pipe(
    prompt="a cat sitting on a sofa, best quality",
    negative_prompt="blurry, low quality",
    ip_adapter_image=ref,
    num_inference_steps=30,
    guidance_scale=7.5,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
```

`load_ip_adapter` 会同时加载图像编码器（同一个仓库的 `models/image_encoder`，即 ViT-H/14），并把 U-Net 的 cross-attention 换成解耦版，也就是[第 5 节](#5-sd-15-上的精确实现)做的事。`pipe.unload_ip_adapter()` 可以卸载，恢复原模型。 [[3]](#ref-3)

### 9.2 和 ControlNet 一起用

```python
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")
pipe.set_ip_adapter_scale(0.7)

out = pipe(
    prompt="best quality",
    image=canny_image,                   # 结构：来自 ControlNet
    ip_adapter_image=ref,                # 外观：来自 IP-Adapter
    controlnet_conditioning_scale=1.0,
    num_inference_steps=30,
).images[0]
```

T2I-Adapter 的 pipeline 同样支持 `load_ip_adapter`，用法相同。

### 9.3 缓存图像嵌入

```python
image_embeds = pipe.prepare_ip_adapter_image_embeds(
    ip_adapter_image=ref, ip_adapter_image_embeds=None, device="cuda",
    num_images_per_prompt=1, do_classifier_free_guidance=True)    # 负分支的全零嵌入也在里面

for prompt in ["a cat on a sofa", "a cat in the snow", "a cat in a spaceship"]:
    out = pipe(prompt=prompt, ip_adapter_image_embeds=image_embeds,
               num_inference_steps=30).images[0]
```

嵌入可以存成文件，下次直接加载，省掉每次跑 CLIP 图像编码器。

### 9.4 常用权重

`h94/IP-Adapter` 仓库里 SD 1.5 的几个版本 [[4]](#ref-4)：

| 权重 | 图像特征 | token 数 | 适合 |
|---|---|---|---|
| `ip-adapter_sd15.bin` | CLIP 全局嵌入 | 4 | 通用：风格、语义、整体外观 |
| `ip-adapter_sd15_light.bin` | CLIP 全局嵌入 | 4 | 更“轻”的图像影响，文本更容易起作用 |
| `ip-adapter-plus_sd15.bin` | CLIP patch 特征 + resampler | 16 | 更贴近参考图的细节 |
| `ip-adapter-plus-face_sd15.bin` | 同上，用裁好的人脸训练 | 16 | 人脸参考 |

FaceID 系列在单独的仓库里，需要额外的人脸识别模型和 LoRA（[10.1 节](#101-变体)，见[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）。SDXL 的权重在同一仓库的 `sdxl_models` 目录。

> **易错点**
>
> 1. **Plus 版本和图像编码器的输出要对上。** Plus 用的是 CLIP 倒数第二层的 patch 特征，不是全局嵌入；Diffusers 会根据权重自动处理，但自己写训练或推理代码时要换输入。
> 2. **用了 IP-Adapter 以后，负向图像也可以给。** `ip_adapter_image_embeds` 里负分支默认是全零嵌入；也可以换成一张“不想要的风格”图的嵌入，作用类似负向提示词（见[SD 篇第 10.1 节](/deep-learning/stable-diffusion/#101-负向提示negative-prompt)）。

## 10. 变体和相关方法

### 10.1 变体

| 变体 | 改了什么 | 解决什么 |
|---|---|---|
| **IP-Adapter Plus** | 用 CLIP 的 patch 特征（257 个 token），经过一个 Perceiver 式的 resampler 压成 16 个 token | 全局嵌入丢细节；Plus 更贴近参考图 |
| **Plus-Face / Full-Face** | 同样结构，用裁好的人脸图训练 | 人脸参考 |
| **FaceID** | 图像特征换成人脸识别模型（InsightFace）的身份嵌入，再加一个 U-Net 上的 LoRA | CLIP 嵌入对“是不是同一个人”不敏感；身份嵌入专门编码身份 |
| **FaceID-Plus** | 身份嵌入 + CLIP 人脸特征 | 身份和脸部外观都保留 |
| **SDXL 版** | 底模 SDXL，`cross_attention_dim` 2048 | 更高分辨率；基础版用 ViT-bigG，Plus 版用 ViT-H |

结构的主干（解耦 cross-attention + 投影层）都不变，变的是“用什么特征表示参考图”和“变成几个 token”。 [[2]](#ref-2)

### 10.2 相关方法

| 方法 | 和 IP-Adapter 的关系 |
|---|---|
| T2I-Adapter 的 style adapter | CLIP 图像特征拼到文本 token 后面，共用 K、V；IP-Adapter 把它改成解耦 |
| GLIGEN | 在 Transformer block 里加一个**门控**的新 attention 层，输入是“框 + 文本/图像”的 grounding token，管的是“什么东西放在哪个框里” |
| DreamBooth / LoRA / Textual Inversion | 每个新概念训练一次；保真度更高，但不是“给图就能用” |
| Prompt-to-Prompt | 不训练，只操作 cross-attention 的注意力图来编辑已有生成结果 |

### 10.3 和 T2I-Adapter、ControlNet 放在一起

| | ControlNet | T2I-Adapter | IP-Adapter |
|---|---|---|---|
| 条件 | 空间图（对齐） | 空间图（对齐） | 参考图（不对齐） |
| 管什么 | 结构 | 结构 | 内容、风格 |
| 注入位置 | skip + 中间层 | 编码器 block 内部 | 每个 cross-attention |
| 可训练参数（SD 1.5） | 3.61 亿 | 0.77 亿 | 0.22 亿 |
| 每次生成的额外前向 | 每步一次 | 一次 | 一次（CLIP 编码器） |
| 退回原模型 | 强度 0 | 强度 0 | λ = 0 |

## 11. 总结

| 环节 | 做法 | 要点 |
|---|---|---|
| 图像特征 | 冻结的 CLIP 图像编码器 → 1024 维全局嵌入 → Linear + LayerNorm → 4 个 token | 每次生成只算一次 |
| 注入 | 每个 cross-attention 加一对 $$W_k', W_v'$$，共用 Q：$$Z = \operatorname{Attn}(Q, K, V) + \lambda \operatorname{Attn}(Q, K', V')$$ | 两个 softmax 分开算（解耦） |
| 初始化 | $$W_k', W_v'$$ 复制文本的 $$W_k, W_v$$ | 不是零初始化，$$\lambda = 1$$ 从第一步就有影响 |
| 训练 | 参考图 = 目标图；只训练投影层和 16 对 K′、V′（SD 1.5 上 2232 万参数） | 文本、图像、两者各以 0.05 的概率丢弃 |
| 推理 | $$\lambda$$ 调参考图的强度；CFG 负分支用全零图像嵌入 | $$\lambda = 0$$ 精确退回原模型 |
| 组合 | 和文本、ControlNet、T2I-Adapter 同时用 | 参考图管“像什么”，条件图管“摆成什么样” |
| 变体 | Plus（patch 特征 + resampler，16 个 token）、Face、FaceID（人脸识别嵌入 + LoRA） | 主干结构不变 |
| 实验（FashionMNIST 小模型） | 同一份代码，拼接 vs 解耦，λ 从 0 扫到 1.5 | 拼接把文本挤掉（冲突时只有 21% 听文本），解耦的 λ 是单调的旋钮 |

## 12. 自检

1. IP-Adapter 和 ControlNet、T2I-Adapter 给的条件有什么本质不同？
2. 为什么要把 CLIP 的全局嵌入投影成 4 个 token，而不是直接当 1 个 token 用？
3. 为什么不能把图像 token 直接拼到文本 token 后面？背景里拼接时图像 token 大约分到多少注意力？
4. 解耦 cross-attention 的公式是什么？哪些参数是新加的、可训练的？
5. 新加的 $$W_k', W_v'$$ 为什么用文本的 $$W_k, W_v$$ 初始化？
6. $$\lambda = 0$$ 时输出为什么和原模型完全相同？这和 ControlNet 的零初始化有什么区别？
7. 训练时为什么让参考图就是目标图本身？这样会不会让模型只学会“复制”？
8. 推理时 CFG 的负分支里，图像条件怎么给？
9. $$\lambda$$ 调大和调小分别有什么效果？
10. 为什么同一个 IP-Adapter 可以挂在同一底模的各种微调版本上？
11. 第 8 节的实验里，文本和参考图说的是同一类时，拼接为什么也会降低类别准确率？

<details markdown="1">
<summary>参考答案</summary>

1. ControlNet 和 T2I-Adapter 给的是和输出像素对齐的空间条件，管结构（画在哪、什么形状）；IP-Adapter 给的是参考图的内容和风格，不要求对齐，管“像什么”。
2. 一个 token 做 cross-attention 时，softmax 只有一个选项，权重恒为 1，表达力太弱；投影成 4 个 token 后，U-Net 的不同位置可以读取参考图的不同方面。
3. 冻结的文本 $$W_k, W_v$$ 不适合图像 token，而且两种 token 在同一个 softmax 里互相挤占：分数相近时 4 个图像 token 只分到约 $$4/81 \approx 4.9\%$$。
4. $$Z = \operatorname{Attn}(Q, K, V) + \lambda \operatorname{Attn}(Q, K', V')$$，$$K' = c_i W_k'$$，$$V' = c_i W_v'$$。新加、可训练的是投影层和每个 cross-attention 里的 $$W_k', W_v'$$。
5. 让图像分支从一个“和文本分支同样会读 token”的起点出发，投影层只需要把图像特征映射到类似文本 token 的空间，训练更快。
6. $$\lambda = 0$$ 时第二项为 0，剩下的正是原模型的文本 cross-attention，而原模型的参数都冻结没动。区别是 ControlNet 的零卷积让训练开始时输出也等于原模型；IP-Adapter 不是零初始化，训练时 $$\lambda = 1$$，从第一步就改变了输出。
7. 这样不需要额外的配对数据，任何图文对都能用。模型拿到的是 CLIP 的全局嵌入（低维、丢掉了像素细节），只能学会“生成和参考图语义、风格相近的图”，学不会逐像素复制；文本、图像的随机丢弃也迫使它同时利用两种条件。
8. 用全零的图像嵌入，和训练时“丢弃图像条件”的做法一致。
9. 调大：生成结果越像参考图，但越不听文本提示；调小：越听文本，参考图的影响越弱。只用图像提示时常取 1，图像加文本时 0.5 左右，只借一点风格时 0.2～0.4（第 7.1 节）。
10. 训练时底模冻结，IP-Adapter 只学“怎样把图像特征送进 cross-attention”；同一底模的微调版本（风格模型、LoRA）的 cross-attention 结构和特征空间基本一致，所以可以直接挂上去。
11. 拼接时图像和文本 token 共用一个 softmax，实测图像 token 分走了约一半的注意力，文本分到的从 100% 降到一半左右，文本那一路的信号变弱；图像 token 又是经过文本的 $$W_k, W_v$$ 读进来的，投影层只能让它们“模仿”文本 token，表达不准。所以即使两个条件一致，结果也更不像目标类别。解耦时文本的 softmax 不受图像 token 影响，λ = 1 时类别准确率（87%）和底模（86%）持平。

</details>

## 13. 要点回顾

- IP-Adapter 把参考图当提示：冻结的 CLIP 图像编码器 → 全局嵌入 → Linear + LayerNorm → 4 个图像 token。
- 每个 cross-attention 加一对新的 $$W_k', W_v'$$（用文本的 $$W_k, W_v$$ 初始化），共用 Q，和文本注意力分开算再相加：$$Z = \operatorname{Attn}(Q, K, V) + \lambda \operatorname{Attn}(Q, K', V')$$。
- 解耦的原因：冻结的文本 K、V 不适合图像 token；两种 token 在同一个 softmax 里会互相挤占。
- SD 1.5 上只训练 2232 万参数；$$\lambda = 0$$ 精确退回原模型，但初始化不是零，$$\lambda = 1$$ 从第一步就有影响。
- 训练用参考图 = 目标图，文本、图像、两者各以 0.05 的概率丢弃，丢图像就是把嵌入置零，推理时 CFG 的负分支同样用全零嵌入。
- 推理时 λ 越大越像参考图、越不听文本；和 ControlNet / T2I-Adapter 作用在不同位置，可以直接组合成“参考图的外观 + 条件图的结构”。
- FashionMNIST 小模型上的实验：λ = 0 和底模逐位相同；拼接把文本挤掉（参考图和文本冲突时只有 21% 听文本），文本和参考图一致时也会降低类别准确率；解耦的 λ 单调地在“像参考图”和“听文本”之间取舍，λ ≤ 0.5 时文本基本不受影响。
- 易错点：残差只在 Transformer block 里加一次，不要在解耦 attention 里再加；λ 乘在注意力输出上，不乘在图像 token 上；图像编码器和 CLIP 预处理要和训练时一致；图像 token 的切分位置和个数要和拼接时一致。
