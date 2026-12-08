---
date: 2026-11-29 23:50:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Multimodal, LLaVA, CLIP, Transformer, LLM]
keywords: >-
  multimodal LLM, MLLM, vision-language model, VLM, LLaVA, LLaVA-1.5, LLaVA-NeXT, AnyRes, visual instruction tuning, vision encoder, CLIP ViT-L/14, penultimate layer, patch features, visual tokens, projector, linear projection, MLP projector, feature alignment, two-stage training, instruction data generation, GPT-4, image token count, Flamingo, Perceiver Resampler, gated cross-attention, BLIP-2, Q-Former, learned queries, Vicuna, Llama, PyTorch.
summary: >-
  多模态 LLM 让语言模型能看图回答问题。LLaVA 的做法非常简单：用现成的 CLIP 图像编码器把图片切成一格一格的特征，用一个线性层或两层 MLP 把它们翻译成 LLM 能读的"视觉 token"，和文字 token 拼在一起送进 LLM；训练分两阶段，先只训练投影层对齐特征，再用 GPT-4 生成的视觉指令数据微调。本文从背景讲起，逐个解释视觉编码器、投影层、两阶段训练、视觉指令数据和图像 token 数量，并和 Flamingo、BLIP-2 的 Q-Former 对比。最后在一个合成的"形状世界"里从零搭出迷你 LLaVA（迷你 CLIP + 小 Llama），在 CPU 上做两阶段训练和投影层、token 数量、冻结 LLM 等消融。
layout: note
title: "多模态 LLM：LLaVA"
description: "Multimodal LLMs through LLaVA: why connect a vision encoder to an LLM, CLIP patch features from the penultimate layer, linear and MLP projectors, two-stage training (feature alignment, visual instruction tuning), GPT-4 generated instruction data, image token count and AnyRes, comparison with Flamingo (Perceiver Resampler, gated cross-attention) and BLIP-2 (Q-Former), and a mini LLaVA built from a tiny CLIP and a small Llama with CPU experiments."
---

<style>
.mm-fig{margin:1.4em 0}
.mm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.mm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.mm-fig svg .sm{font-size:11px;fill:#667085}
.mm-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#475467}
.mm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 多模态 LLM：LLaVA

前面几篇的 LLM 只能读写文字。给它一张照片，问“图里的人在做什么”，它无从回答：它的输入只能是词表里的 token（见[LLM 基础第 4 节](/deep-learning/llm-basics/#4-分词把文本变成-token)）。**多模态 LLM**（multimodal LLM，MLLM，也叫视觉语言模型 vision-language model，VLM）就是让 LLM 也能“看”的模型：输入一张或多张图片加一段文字，输出文字。GPT-4V、Gemini、Claude、Qwen-VL 都属于这一类。

2023 年的 **LLaVA**（Large Language and Vision Assistant）[[1]](#ref-1) 给出了一个出乎意料地简单的做法：

1. 用一个现成的、已经训练好的图像编码器（CLIP 的 ViT，见 [ViT 与 CLIP 篇](/deep-learning/vit-clip/)）把图片变成一串特征向量，每个向量对应图片的一小块；
2. 用一个**投影层**（一个线性层，后来是两层 MLP）把这些向量变换到 LLM 的词向量空间，得到一串“视觉 token”；
3. 把视觉 token 和问题的文字 token 拼成一条序列，直接送进一个现成的 LLM。

整个模型里，新加的只有那个投影层。训练分两步：先只训练投影层，让视觉 token 和词向量“对齐”；再用一批由 GPT-4 生成的“看图问答”数据微调 LLM。这个方案的结构几乎没法更简单，效果却很好，后来的大量开源多模态模型（LLaVA-1.5、LLaVA-NeXT、Qwen-VL 系列、InternVL 等）都沿用了“视觉编码器 + 投影层 + LLM”这个骨架。

本文先从背景讲起：为什么要把视觉编码器和 LLM 接起来、早期的做法是什么；然后逐个讲 LLaVA 的组成部分：视觉编码器取哪一层的什么特征、投影层、两阶段训练、视觉指令数据怎样生成、一张图变成多少个 token；再和更早的 Flamingo、BLIP-2（Q-Former）对比，说明三种“接法”的区别。最后在一个合成的“形状世界”里，用迷你 CLIP（见[ViT 与 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）和小 Llama 从零搭出一个迷你 LLaVA，在 CPU 上做两阶段训练，并比较投影层的形式、视觉 token 的数量、跳过第一阶段、冻结 LLM 等设置。

## 参考资料

本文主要参考 LLaVA [[1]](#ref-1) 和 LLaVA-1.5 [[2]](#ref-2) 两篇论文，对比部分参考 Flamingo [[3]](#ref-3) 和 BLIP-2 [[4]](#ref-4)；Sebastian Raschka 的综述 [[6]](#ref-6) 很适合入门；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文（LLaVA）**：Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. *Visual Instruction Tuning*. NeurIPS 2023. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)，[项目主页和代码](https://llava-vl.github.io/)。提出用 GPT-4 生成视觉指令数据，以及“CLIP + 线性投影 + Vicuna”的两阶段训练。
- <a id="ref-2"></a>**[2] 主论文（LLaVA-1.5）**：Haotian Liu, Chunyuan Li, Yuheng Li, Yong Jae Lee. *Improved Baselines with Visual Instruction Tuning*. CVPR 2024. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)。投影层换成两层 MLP，分辨率升到 336，加入学术 VQA 数据和回答格式提示。
- <a id="ref-3"></a>**[3] 对比（Flamingo）**：Jean-Baptiste Alayrac et al. *Flamingo: a Visual Language Model for Few-Shot Learning*. NeurIPS 2022. [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)。Perceiver Resampler 加门控交叉注意力，把视觉信息“插”进冻结的 LLM 内部。
- <a id="ref-4"></a>**[4] 对比（BLIP-2）**：Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi. *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. ICML 2023. [arXiv:2301.12597](https://arxiv.org/abs/2301.12597)。用 Q-Former 的 32 个可学习查询从图像特征里“提问”，压缩成固定数量的 token。
- <a id="ref-5"></a>**[5] 高分辨率（LLaVA-NeXT）**：Haotian Liu et al. *LLaVA-NeXT: Improved reasoning, OCR, and world knowledge*. 2024. [博客](https://llava-vl.github.io/blog/2024-01-30-llava-next/)。AnyRes：把大图切成多块分别编码。
- <a id="ref-6"></a>**[6] 写得很清楚的综述**：Sebastian Raschka. *Understanding Multimodal LLMs*. 2024. [文章](https://magazine.sebastianraschka.com/p/understanding-multimodal-llms)。把多模态 LLM 分成“拼进输入序列”和“交叉注意力”两类，逐个比较近期模型。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 为什么把现成的视觉编码器和 LLM 接起来；三种接口设计；把图像变成“外语单词” |
| 2 | 符号约定 | 公式符号、代码变量、形状对照 |
| 3 | 整体结构 | 视觉编码器 + 投影层 + LLM；视觉 token 放在文字前面 |
| 4 | 视觉编码器 | 冻结的 CLIP ViT；取倒数第二层的全部 patch 特征 |
| 5 | 投影层 | LLaVA 用一个线性层，LLaVA-1.5 换成两层 MLP |
| 6 | 两阶段训练 | 第一阶段只训投影层（对齐），第二阶段训投影层 + LLM（指令微调）；损失只算在回答上 |
| 7 | 视觉指令数据 | 让纯文字的 GPT-4 根据图片的文字描述和物体框编写对话 |
| 8 | 图像 token 的数量 | 一张图 256 到几千个 token；分辨率、计算量和压缩的取舍 |
| 9 | 和 Flamingo、BLIP-2 对比 | 输入拼接、交叉注意力、Q-Former 三种接法 |
| 10 | 实现 | 形状世界数据、迷你 CLIP、小 Llama、投影层和训练循环 |
| 11 | 实验 | 两阶段训练的效果；投影层、token 数量、跳过第一阶段、冻结 LLM 的对比 |
| 12–14 | 总结、自检、要点回顾 | |

### 前置知识

- **ViT 和 CLIP**：ViT 把图像切成 patch，每个 patch 当作一个 token 送进 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）；CLIP 用对比学习训练一个图像编码器和一个文本编码器，让配对的图和文的向量靠近。见 [ViT 与 CLIP 篇](/deep-learning/vit-clip/)，特别是[第 3.2 节](/deep-learning/vit-clip/#32-patch-embedding)（patch embedding）和[第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)（对比损失）。
- **decoder-only LLM**：输入一串 token 的向量，逐个预测下一个 token。见 [LLM 基础第 5 节](/deep-learning/llm-basics/#5-decoder-only-transformer)和[从 GPT-2 到 Llama 第 3 节](/deep-learning/gpt2-to-llama/#3-整体结构)。本文实验里的 LLM 就是那篇的小 Llama。
- **词向量（embedding）**：LLM 的第一步是查表，把每个 token id 换成一个 $$d$$ 维向量，见[GPT-2 从零实现第 6.1 节](/deep-learning/gpt2-from-scratch/#61-embedding权重共享和前向)。LLM 后面的所有层只看这些向量，不看 id。这一点是 LLaVA 能成立的关键。
- **SFT 和“只在回答上算损失”**：把对话格式的数据拿来继续训练，损失只算在回答部分，见 [SFT 和 DPO 篇第 5.1 节](/deep-learning/sft-dpo/#51-只在回答上算损失)。LLaVA 的第二阶段就是带图片的 SFT。

## 1. 背景

### 1.1 多模态 LLM 要解决什么问题

**任务。** 给定一张图片 $$X_v$$ 和一段文字指令 $$X_q$$（例如“这张图有什么不寻常的地方？”），生成回答 $$X_a$$。这一个格式涵盖了很多以前分开研究的视觉任务：

| 以前的任务 | 换成指令的写法 |
|---|---|
| 图像描述（image captioning） | “简要描述这张图片。” |
| 视觉问答（VQA） | “图中的公交车是什么颜色？” |
| 文字识别（OCR） | “图中招牌上写的是什么？” |
| 图表理解 | “根据这张柱状图，哪一年销量最高？” |
| 视觉推理 | “如果把杯子再往左推一点，会发生什么？” |

以前每个任务各训练一个专门的模型，输出格式也各不相同（一个类别、一个框、一句话）。多模态 LLM 想要的是一个**通用的看图助手**：任何问题都用自然语言问，任何回答都用自然语言答，就像 ChatGPT 对文字所做的那样。

**为什么不从头训练一个。** 一个能看图又能对话的模型需要两种能力：看懂图像（物体、颜色、位置、文字……），和语言理解、推理、按指令回答。这两种能力各自都需要海量数据和算力才能学到：CLIP 用了 4 亿对图文，Llama 用了上万亿个 token。从头同时学两者代价极高。而这两种能力**已经分别存在**于训练好的视觉编码器和 LLM 里了。所以思路很自然：**把一个现成的视觉编码器和一个现成的 LLM 接起来，只学习“接口”**。

**真正的难点是“接口”。** 视觉编码器输出的是图像特征向量，LLM 的输入是词向量，两者在完全不同的空间里，维度也不同（例如 1024 维对 5120 维）。LLM 从没见过图像特征，直接塞进去它只会当成乱码。接口要做的，就是把图像特征翻译成 LLM 能“读懂”的形式。不同模型的区别，主要就在于接口怎样设计、在哪里接入 LLM，以及用什么数据训练它。

### 1.2 接口的三种设计

| 模型 | 视觉信息怎样进入 LLM | LLM |
|---|---|---|
| Flamingo（2022）[[3]](#ref-3) | 在 LLM 的层之间插入新的交叉注意力层 | 冻结，结构被修改 |
| BLIP-2（2023）[[4]](#ref-4) | Q-Former 把图像压缩成 32 个 token，放在文字前面 | 冻结，结构不变 |
| LLaVA（2023）[[1]](#ref-1) | 每个 patch 特征经线性层直接变成一个 token，放在文字前面 | 结构不变，第二阶段训练 |

LLaVA 最简单：没有新的注意力层，没有额外的预训练目标，LLM 的结构和训练代码几乎不用改。它的核心贡献其实在**数据**：用纯文字的 GPT-4 生成了 15.8 万条“看图对话”，第一次把 LLM 的指令微调搬到多模态上。三者的详细对比见[第 9 节](#9-和-flamingoblip-2-对比)。

### 1.3 核心想法：把图像变成“外语单词”

LLM 的第一层只看到一串 $$d$$ 维向量。正常情况下这些向量来自查词表，但 LLM 并不知道、也不在乎它们是怎么来的。如果我们能造出一些向量，让 LLM 把它们当成“描述这张图的词”来理解，图像就可以像文字一样输入了。

投影层做的就是这件事：它把每个图像 patch 的特征，翻译成词向量空间里的一个点。可以把视觉 token 想象成一门“外语”的单词：LLM 原本不认识这门语言，第一阶段训练就是在教 LLM 这门外语的“词典”（让翻译后的向量落在 LLM 能理解的位置），第二阶段再教它用这门语言做阅读理解和回答问题。

这个想法能成立，有两个前提：

1. **图像特征本身已经有语义。** CLIP 的图像编码器是和文字对齐训练出来的，它的特征已经编码了“这里有一只狗”“这是红色”之类的信息（见 [ViT 与 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）。投影层只需要做一个“换坐标系”式的变换，不需要从像素里重新学视觉。
2. **LLM 的输入空间足够“宽容”。** LLM 处理的是连续向量，不是离散符号；落在词向量附近、但不完全等于某个词向量的输入，它也能利用。

读完本章应该知道三件事：多模态 LLM 要做的是一个用自然语言问、用自然语言答的通用看图助手；做法是把现成的视觉编码器和现成的 LLM 接起来，只学习中间的接口；LLaVA 的接口就是把每个 patch 特征投影成一个视觉 token。后面各章这样展开：[第 2 节](#2-符号约定)约定符号，[第 3 节](#3-整体结构)给出整体结构和一次前向的张量形状，[第 4 节](#4-视觉编码器)和[第 5 节](#5-投影层)分别讲视觉编码器和投影层，[第 6 节](#6-两阶段训练)讲两阶段训练，[第 7 节](#7-视觉指令数据)讲视觉指令数据，[第 8 节](#8-图像-token-的数量)讨论图像 token 的数量，[第 9 节](#9-和-flamingoblip-2-对比)和 Flamingo、BLIP-2 对比，[第 10 节](#10-实现一个迷你-llava)和[第 11 节](#11-实验)在一个合成的小世界里实现并做实验。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape（实验中的取值） |
|---|---|---|---|
| $$X_v$$ | 输入图片 | `img` | `[B, 3, 32, 32]` |
| $$g$$ | 视觉编码器（CLIP 的 ViT，冻结）；$$g$$ 在全站没有固定含义，本文沿用 LLaVA 论文的写法 | `vision` | |
| $$Z_v = g(X_v)$$ | patch 特征（倒数第二层，去掉 [CLS]） | `f` | `[B, N, d_v]` = `[B, 16, 96]` |
| $$N$$ | patch 数 = 视觉 token 数（LLaVA 的做法下） | `n_img` | 16 |
| $$d_v$$, $$d$$ | 视觉特征维度、LLM 词向量维度 | `V_DIM`, `D` | 96, 128 |
| $$W$$ 或 $$\mathrm{MLP}$$ | 投影层 | `projector` | |
| $$H_v$$ | 视觉 token | `v` | `[B, N, d]` |
| $$X_q$$, $$X_a$$ | 文字指令（问题）、回答 | `q`, `a` | |
| $$T_a$$ | 回答的长度（token 数）；不用 $$L$$，$$L$$ 在全站表示层数 | | |
| $$f_\theta$$ | LLM | `llm` | |
| $$H_q$$ | 问题的词向量 | | `[B, T_q, d]` |
| $$\theta$$ | LLM 的参数 | `llm.parameters()` | |

## 3. 整体结构

LLaVA 的结构由三部分组成：视觉编码器 $$g$$、投影层 $$W$$、LLM $$f_\theta$$。一次前向是

<span id="eq-1"></span>

$$
\begin{aligned}
Z_v &= g(X_v), \\
H_v &= Z_v W, \\
\text{LLM 输入} &= \big[\,H_v;\ H_q\,\big]
\end{aligned}
\tag{1}
$$

其中 $$[\,\cdot\,;\,\cdot\,]$$ 表示沿序列方向拼接：先放 $$N$$ 个视觉 token，再放问题的词向量 $$H_q$$。之后 LLM 像处理普通文字一样自回归地生成回答 $$X_a$$ 的每一个 token。

<figure class="mm-fig">
<svg viewBox="0 0 780 330" role="img" aria-label="LLaVA 的结构">
  <defs><marker id="mar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#202124"/></marker></defs>
  <rect x="20" y="230" width="110" height="80" rx="6" fill="#fff" stroke="#667085"/>
  <g fill="#e6eef6" stroke="#98a2b3"><rect x="30" y="240" width="22" height="14"/><rect x="54" y="240" width="22" height="14"/><rect x="78" y="240" width="22" height="14"/><rect x="102" y="240" width="22" height="14"/>
  <rect x="30" y="256" width="22" height="14"/><rect x="54" y="256" width="22" height="14"/><rect x="78" y="256" width="22" height="14"/><rect x="102" y="256" width="22" height="14"/>
  <rect x="30" y="272" width="22" height="14"/><rect x="54" y="272" width="22" height="14"/><rect x="78" y="272" width="22" height="14"/><rect x="102" y="272" width="22" height="14"/>
  <rect x="30" y="288" width="22" height="14"/><rect x="54" y="288" width="22" height="14"/><rect x="78" y="288" width="22" height="14"/><rect x="102" y="288" width="22" height="14"/></g>
  <text x="75" y="225" text-anchor="middle" class="sm">图片 X_v，切成 N 个 patch</text>
  <rect x="160" y="245" width="150" height="50" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="235" y="266" text-anchor="middle">视觉编码器 g</text><text x="235" y="283" text-anchor="middle" class="sm">CLIP ViT，冻结</text>
  <path d="M130 270 H158" stroke="#202124" fill="none" marker-end="url(#mar)"/>
  <text x="235" y="320" text-anchor="middle" class="sm">倒数第二层的 N 个 patch 特征 Z_v</text>
  <rect x="340" y="245" width="120" height="50" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="400" y="266" text-anchor="middle">投影层 W</text><text x="400" y="283" text-anchor="middle" class="sm">线性层或两层 MLP</text>
  <path d="M310 270 H338" stroke="#202124" fill="none" marker-end="url(#mar)"/>
  <path d="M400 245 V200" stroke="#202124" fill="none" marker-end="url(#mar)"/>
  <g stroke="#b5651d" fill="#fbe9d6"><rect x="200" y="168" width="26" height="28" rx="3"/><rect x="230" y="168" width="26" height="28" rx="3"/><rect x="260" y="168" width="26" height="28" rx="3"/><rect x="290" y="168" width="26" height="28" rx="3"/></g>
  <text x="335" y="187" class="sm">…</text>
  <g stroke="#b5651d" fill="#fbe9d6"><rect x="350" y="168" width="26" height="28" rx="3"/><rect x="380" y="168" width="26" height="28" rx="3"/><rect x="410" y="168" width="26" height="28" rx="3"/></g>
  <g stroke="#3f7a4f" fill="#e5f1e7"><rect x="460" y="168" width="26" height="28" rx="3"/><rect x="490" y="168" width="26" height="28" rx="3"/><rect x="520" y="168" width="26" height="28" rx="3"/><rect x="550" y="168" width="26" height="28" rx="3"/><rect x="580" y="168" width="26" height="28" rx="3"/></g>
  <text x="318" y="160" text-anchor="middle" class="sm">N 个视觉 token H_v</text>
  <text x="533" y="160" text-anchor="middle" class="sm">问题的词向量 H_q</text>
  <rect x="640" y="240" width="120" height="60" rx="6" fill="#fff" stroke="#667085"/>
  <text x="700" y="262" text-anchor="middle">问题 X_q</text><text x="700" y="282" text-anchor="middle" class="sm">“what color is …”</text>
  <path d="M700 240 V215 H533 V200" stroke="#202124" fill="none" marker-end="url(#mar)"/>
  <text x="615" y="230" class="sm">查 LLM 的词表</text>
  <rect x="200" y="70" width="406" height="60" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="403" y="95" text-anchor="middle">LLM f_θ（decoder-only，结构不变）</text>
  <text x="403" y="114" text-anchor="middle" class="sm">把整条序列当作普通输入</text>
  <path d="M403 166 V132" stroke="#202124" fill="none" marker-end="url(#mar)"/>
  <path d="M403 70 V40" stroke="#202124" fill="none" marker-end="url(#mar)"/>
  <text x="403" y="30" text-anchor="middle">逐个生成回答 X_a 的 token</text>
</svg>
<figcaption>LLaVA 的结构。新加的只有投影层；视觉编码器始终冻结，LLM 在第一阶段冻结、第二阶段参与训练。</figcaption>
</figure>

训练目标是普通的下一个 token 预测（见[LLM 基础第 3.2 节](/deep-learning/llm-basics/#32-训练目标交叉熵和困惑度)），但只在回答的 token 上算损失（与纯文字 SFT 相同，见 [SFT 和 DPO 篇第 5.1 节](/deep-learning/sft-dpo/#51-只在回答上算损失)）：

<span id="eq-2"></span>

$$
\begin{aligned}
\mathcal{L}
&= -\log p_\theta\big(X_a \mid H_v,\ H_q\big) \\
&= -\sum_{i=1}^{T_a} \log p_\theta\big(x_{a,i} \mid H_v,\ H_q,\ x_{a,<i}\big)
\end{aligned}
\tag{2}
$$

其中 $$x_{a,i}$$ 是回答的第 $$i$$ 个 token，$$T_a$$ 是回答的长度（token 数），$$x_{a,<i}$$ 是它之前已经生成的回答 token。视觉 token 和问题只作为条件，模型不需要“预测”它们（视觉 token 也没有对应的词表 id 可以预测）。多轮对话时，每一轮的回答都算损失，问题都不算 [[1]](#ref-1)。

#### 数值示例：LLaVA-1.5 一次前向的张量形状

以 LLaVA-1.5-13B [[2]](#ref-2) 为例，问题是“What is unusual about this image?”：

| 步骤 | 张量 | 形状 |
|---|---|---|
| 输入图片 | 缩放到 336 × 336 的 RGB 图像 | $$3 \times 336 \times 336$$ |
| 切 patch | 每块 14 × 14，共 $$24 \times 24$$ 块 | 576 个 patch |
| CLIP ViT-L/14-336 | 取倒数第二层的 patch 特征（去掉 [CLS]） | $$576 \times 1024$$ |
| 投影层（两层 MLP） | $$1024 \to 5120 \to 5120$$ | $$576 \times 5120$$ |
| 文字 | 系统提示 + “USER:” + 问题 + “ASSISTANT:” 分词后约 50 个 token，查词表 | $$50 \times 5120$$ |
| 拼接 | 图片 token 放在问题之前 | $$626 \times 5120$$ |
| LLM（Vicuna-13B，40 层） | 和处理纯文字完全一样 | 输出 $$626 \times 32000$$ 的 logits，从最后一个位置开始生成回答 |

两点值得注意：一张图占了 576 个 token，比问题本身长 10 倍以上，图像 token 的数量直接决定了计算量（[第 8 节](#8-图像-token-的数量)）；投影层只有 $$1024 \times 5120 + 5120 \times 5120 \approx 3100$$ 万个参数，和 130 亿参数的 LLM 相比微不足道。

## 4. 视觉编码器

### 4.1 为什么用 CLIP

视觉编码器把图片变成特征向量。可选的编码器很多：ImageNet 上训练的分类网络、自监督的 DINOv2（见[ViT 与 CLIP 篇第 6.4 节](/deep-learning/vit-clip/#64-dinov2通用的冻结特征)）、CLIP 等。LLaVA 选择 CLIP 的 ViT-L/14 [[1]](#ref-1)，原因是：

1. **CLIP 的特征和语言对齐。** CLIP 训练时的目标就是让图像向量和描述它的文字向量靠近（见 [ViT 与 CLIP 篇第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)）。它的特征天然编码了“能用语言说出来”的概念：物体、属性、场景、甚至图中的文字。分类网络只学了 1000 个类别，特征偏向区分这些类别，丢掉了很多语言里会提到的信息。
2. **它见过的东西多。** 4 亿对网络图文覆盖了大量概念，远超任何人工标注的数据集。
3. **它是 ViT，输出本来就是 token 序列。** 每个 patch 一个向量，和 LLM 的输入格式天然契合（见 [ViT 与 CLIP 篇的背景部分](/deep-learning/vit-clip/#1-背景)中 ViT 在多模态上的优势）。

视觉编码器在整个训练过程中**冻结**，不更新参数。一是它已经很好了，二是用少量多模态数据微调它容易破坏它从 4 亿对图文中学到的泛化能力，三是省显存和计算。（后来的一些模型，如 LLaVA-NeXT 的部分版本和 Qwen2-VL，会在后期解冻视觉编码器以提升 OCR 等细粒度能力。）

### 4.2 取哪些特征：倒数第二层的全部 patch

CLIP 做对比学习时只用 [CLS] token 的输出（经过 `ln_post` 和投影）作为整张图的一个向量（见 [ViT 与 CLIP 篇第 4.2 节](/deep-learning/vit-clip/#42-图像编码器)）。LLaVA 不用它，而是取**所有 patch token** 的特征：

- **为什么不用 [CLS] 这一个向量？** 一个向量要概括整张图，空间信息和细节都被压缩掉了。“左上角的物体是什么颜色”这种问题，需要知道每个位置有什么。$$N$$ 个 patch 特征保留了一张“特征地图”：第 $$j$$ 个向量主要描述第 $$j$$ 块区域（同时通过自注意力融合了全图的上下文）。
- **为什么是倒数第二层？** CLIP 的最后一层是为对比损失服务的：它要把信息汇总到 [CLS] 上，和文字向量做比较，因此最后一层的 patch 特征反而更“抽象”、更偏全局。倒数第二层保留了更多局部细节。LLaVA 的论文对比过，用倒数第二层效果略好 [[1]](#ref-1)。

用 [ViT 与 CLIP 篇](/deep-learning/vit-clip/) 中 ViT 的写法，取特征只需要少跑最后一个 block、去掉 [CLS]：

```python
def patch_features(enc, img, layer=-2):
    """LLaVA 用的网格特征：倒数第二个 Transformer 层的 patch token（不含 [CLS]），
    不经过 ln_post 和投影。返回 [B, N, d_v]"""
    x = enc.patch_embed(img).flatten(2).transpose(1, 2)      # [B, N, d_v]
    x = torch.cat([enc.cls.expand(len(x), 1, -1), x], 1) + enc.pos
    x = enc.ln_pre(x)
    blocks = enc.tower.blocks
    for b in blocks[:len(blocks) + 1 + layer]:               # layer=-2：跳过最后一个 block
        x = b(x)
    return x[:, 1:]                                          # 去掉 [CLS]
```

<details class="callout" markdown="1">
<summary markdown="span">深入一问：为什么取 CLIP ViT 倒数第二层的 patch 特征，而不是最后一层、<code>[CLS]</code> 或投影头输出？</summary>

CLIP 做对比学习时（见 [ViT 与 CLIP 篇第 4.2 节](/deep-learning/vit-clip/#42-图像编码器)和[第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)），损失函数 $$\mathcal{L}_{\text{CLIP}}$$ 只读取第 $$L$$ 层（最后一层）的 `[CLS]` token，经过末端 `ln_post` 和线性投影头 $$W_{\text{proj}}$$ 后归一化：

$$
\mathbf{u} = \operatorname{normalize}\!\big(\mathrm{LN}_{\text{post}}(\mathbf{z}_L^{0})\,W_{\text{proj}}\big)
$$

观察梯度流可以立刻看出三者各自的局限：

1. **为什么不用 `[CLS]` 或投影头输出 $$\mathbf{u}$$**：单个全局向量把整张图的 $$N$$ 个空间位置压缩成 1 个点，丢失了“哪个物体在左上角”这类空间坐标；此外投影头 $$W_{\text{proj}}$$（如 ViT-L/14 中 $$1024 \to 768$$）只为匹配简短的网络标题服务，会把标题里很少出现的细粒度纹理、背景物体和局部文字投影掉。
2. **为什么不用最后一层 patch 输出 $$\mathbf{z}_L^{1:N}$$**：因为 $$\mathcal{L}_{\text{CLIP}}$$ 根本不读取 $$\mathbf{z}_L^{1:N}$$，它们受到的直接梯度恒为零：

$$
\frac{\partial \mathcal{L}_{\text{CLIP}}}{\partial \mathbf{z}_L^{j}} = \mathbf{0} \qquad (j = 1, \dots, N)
$$

第 $$L$$ 层的自注意力和 FFN 权重完全是为了把全图信息汇总进 `[CLS]` 而优化的：

$$
\mathbf{z}_L^{0} = \mathbf{z}_{L-1}^{0} + \sum_{j=0}^{N} \alpha_{0j}^{(L)}\,\mathbf{v}_j^{(L)} + \mathrm{FFN}_L(\cdots)
$$

因此第 $$L$$ 层的 patch 位置本身缺少直接监督，且更偏向全局语义摘要，局部定位信息有所退化。
3. **为什么倒数第二层 $$\mathbf{z}_{L-1}^{1:N}$$ 刚好合适**：在最后一层自注意力中，`[CLS]` 直接通过键 $$\mathbf{k}_j^{(L)}$$ 与值 $$\mathbf{v}_j^{(L)}$$ 读取每一个 $$\mathbf{z}_{L-1}^{j}$$，因此 $$\frac{\partial \mathcal{L}_{\text{CLIP}}}{\partial \mathbf{z}_{L-1}^{j}} \neq \mathbf{0}$$。倒数第二层是整张 ViT 中**最深、语义最丰富、同时每个 patch 位置依然直接受对比学习梯度监督并保留空间对应关系**的一层。

</details>

### 4.3 分辨率决定 token 数

ViT 的 patch 数 $$N = (H/p)^2$$，$$H$$ 是输入边长，$$p$$ 是 patch 边长。LLaVA 用 224 像素的 ViT-L/14，$$N = 16^2 = 256$$；LLaVA-1.5 换成 336 像素的版本，$$N = 24^2 = 576$$ [[2]](#ref-2)。分辨率越高，小物体和小字看得越清楚，但 token 数按平方增长。这个取舍在[第 8 节](#8-图像-token-的数量)详细讨论。

## 5. 投影层

### 5.1 LLaVA：一个线性层

投影层把每个 $$d_v$$ 维的 patch 特征变成 $$d$$ 维的视觉 token。LLaVA 用的是最简单的形式，一个矩阵 [[1]](#ref-1)：

<span id="eq-3"></span>

$$
H_v = Z_v W,\qquad W \in \mathbb{R}^{d_v \times d}
\tag{3}
$$

每个 patch 独立变换，用的是同一个 $$W$$，不改变 token 的数量和顺序。论文里 $$d_v = 1024$$（CLIP ViT-L），$$d = 5120$$（Vicuna-13B），$$W$$ 只有约 500 万个参数。

**为什么一个线性层就够了？** 回到“翻译”的比喻：CLIP 的特征空间和 LLM 的词向量空间都编码了语义，只是坐标系不同。如果两个空间的结构大致相似（比如“红色”和“蓝色”在两边都是相近的方向），一个线性变换就能把一边映射到另一边，就像旋转加缩放把一张地图对齐到另一张。线性层的另一个好处是参数少，用不多的数据就能训练好，不容易过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）。

### 5.2 LLaVA-1.5：两层 MLP

LLaVA-1.5 [[2]](#ref-2) 把线性层换成两层 MLP，中间用 GELU（见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)）：

<span id="eq-4"></span>

$$
H_v = \operatorname{GELU}(Z_v W_1)\,W_2,\qquad W_1 \in \mathbb{R}^{d_v \times d},\ W_2 \in \mathbb{R}^{d \times d}
\tag{4}
$$

这是受到自监督学习（见[ViT 和 CLIP 篇第 6.1 节](/deep-learning/vit-clip/#61-为什么要自监督)）的启发（SimCLR、MoCo v2 等发现，在特征后面加一个 MLP 投影头比线性头好）。非线性让投影层可以做更灵活的“翻译”，论文中各项基准都有提升，代价只是多了几千万个参数。之后的大多数开源模型都用两层 MLP。

```python
class MLP(nn.Module):                     # LLaVA-1.5：Linear -> GELU -> Linear，式 (4)
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(V_DIM, D), nn.GELU(), nn.Linear(D, D))

    def forward(self, f):                 # [B, N, d_v] -> [B, N, d]，逐个 patch 变换
        return self.net(f)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`nn.Sequential(nn.Linear(V_DIM, D), nn.GELU(), nn.Linear(D, D))`**：严格实现[式 (4)](#eq-4) 的两层 MLP 投影器——第一层把视觉特征从 $$d_v$$（`V_DIM`）映射到 LLM 的隐藏维 $$d$$（`D`），经 `GELU` 引入非线性，第二层在 $$d$$ 维空间内做进一步对齐变换。
- **`forward(self, f)`**：PyTorch 的 `nn.Linear` 只作用在张量的最后一维，因此输入 `[B, N, d_v]` 经 `self.net` 后输出 `[B, N, d]`，等价于对每个 patch 独立施加同一组权重，不改变视觉 token 数 $$N$$，也不在 patch 之间交换空间信息。
- **参数量级**：相比 LLaVA 第一版的单线性层（[式 (3)](#eq-3)，$$d_v \times d$$），仅多出一个 $$d \times d$$ 矩阵（本文实验中从 1.2 万增至 2.9 万；LLaVA-1.5-13B 中共约 3100 万，不到 13B LLM 参数量的 0.25%）。

</details>

注意投影层**逐个 patch** 作用，patch 之间不交换信息；位置之间的关系由视觉编码器（自注意力）和 LLM（自注意力）负责。

## 6. 两阶段训练

LLaVA 的训练分两个阶段 [[1]](#ref-1)。两个阶段的数据形式相同（图片 + 指令 + 回答），区别在于数据内容和哪些参数参与训练。

| | 第一阶段：特征对齐 | 第二阶段：视觉指令微调 |
|---|---|---|
| 训练的参数 | 只有投影层 $$W$$ | 投影层 $$W$$ + LLM $$\theta$$ |
| 冻结的参数 | 视觉编码器、LLM | 视觉编码器 |
| 数据（LLaVA） | CC3M 中过滤出的 59.5 万对图文，转成“请简要描述这张图”+ 原始标题 | 15.8 万条 GPT-4 生成的看图对话（[第 7 节](#7-视觉指令数据)） |
| 数据（LLaVA-1.5） | 55.8 万对图文 | 66.5 万条（对话 + 学术 VQA 等） |
| 训练量（LLaVA） | 1 个 epoch，8 张 A100 约 4 小时 | 3 个 epoch，约 10 小时 |

### 6.1 第一阶段：特征对齐

**目的。** 训练开始时投影层是随机的，视觉 token 对 LLM 来说是毫无意义的噪声。第一阶段要先把投影层训练到“翻译得基本对”：让视觉 token 落在 LLM 词向量空间中合适的位置，使 LLM 能从中读出图像内容。

**做法。** 用大量的（图片，标题）对，把每一对改写成一轮简单的指令：问题从十几个“请简要描述这张图片”的同义句里随机选一个，回答就是原始标题。冻结 LLM，只训练投影层。

**为什么冻结 LLM。** 这一阶段的数据是网络上的图片标题，质量参差、句式单一。如果让 LLM 也参与训练，它会为了拟合这些标题而改变自己，损失原有的语言能力（这种现象叫灾难性遗忘）。冻结 LLM 意味着：要降低损失，只能靠改变投影层，让视觉 token 适应 LLM，而不是让 LLM 适应视觉 token。这正是“对齐”的含义。

**为什么用描述任务。** 描述一张图需要把图中的主要内容都“说出来”，因此它迫使投影层把尽可能多的视觉信息传给 LLM。而且图文对的数据量大、容易获得。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：两阶段训练中，为什么阶段一必须同时冻结 ViT 和 LLM、只训练投影层？</summary>

记视觉编码器参数为 $$\phi$$、投影层参数为 $$W$$、LLM 参数为 $$\theta$$。结合[式 (1)](#eq-1) 与[式 (2)](#eq-2)，训练损失 $$\mathcal{L}(\phi, W, \theta) = -\log p_\theta\big(X_a \mid g_\phi(X_v) W,\ X_q\big)$$ 对三组参数的梯度由链式法则给出：

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial W} &= Z_v^\top \frac{\partial \mathcal{L}}{\partial H_v}, \\
\frac{\partial \mathcal{L}}{\partial \phi} &= \left(\frac{\partial Z_v}{\partial \phi}\right)^\top \frac{\partial \mathcal{L}}{\partial H_v}\,W^\top, \\
\frac{\partial \mathcal{L}}{\partial \theta} &= \sum_{\ell=1}^{L} \frac{\partial \mathcal{L}}{\partial \mathbf{h}^{(\ell)}} \frac{\partial \mathbf{h}^{(\ell)}}{\partial \theta}
\end{aligned}
$$

阶段一开始时，投影层权重 $$W^{(0)}$$ 是随机初始化的，投影后的视觉 token $$H_v^{(0)} = Z_v W^{(0)}$$ 落在 LLM 预训练词向量流形之外，导致初始交叉熵损失和误差梯度 $$\frac{\partial \mathcal{L}}{\partial H_v}$$ 幅度大、方向高度噪声化：

1. **若此时解冻 ViT（$$\phi$$）**：反传到视觉特征的梯度 $$\frac{\partial \mathcal{L}}{\partial Z_v} = \frac{\partial \mathcal{L}}{\partial H_v}(W^{(0)})^\top$$ 是误差信号经随机矩阵 $$(W^{(0)})^\top$$ 的一次**随机投影**；把这种无意义方向的梯度直接灌回在 4 亿图文对上预训练好的 CLIP ViT，会迅速破坏它原本结构良好的语义特征（这与迁移学习中“先线性探测再微调 / LP-FT”的原理一致）。
2. **若此时解冻 LLM（$$\theta$$）**：面对随机噪声前缀 $$H_v^{(0)}$$ 以及句式单一、噪声较多的网络标题（CC3M），解冻的 LLM 会走“优化捷径”——大幅改写内部注意力和 FFN 权重去压制陌生前缀、迎合短标题风格，造成原有语言理解和推理能力的**灾难性遗忘**。
3. **同时冻结 $$\phi$$ 与 $$\theta$$ 的作用**：优化问题被严格约束为只调节 $$W$$ 去最小化冻结 LLM 的预测损失，唯一的降损途径就是把 $$Z_v$$ 精准“翻译”进冻结 LLM 原本就能读懂的词向量子空间。等对齐完成、初始损失显著下降后（如[第 11.2 节](#112-两阶段训练的效果)实验中从 2.0 降到 1.3），阶段二再以小两个数量级的学习率解冻 LLM，此时梯度平稳得多，既能保住原有语言能力，又能充分学习如何按指令利用视觉 token。

</details>

### 6.2 第二阶段：视觉指令微调

**目的。** 第一阶段之后，LLM 能“看到”图片，但它只学会了一件事：描述图片。第二阶段教它按照各种各样的指令使用视觉信息：回答具体问题、详细描述、推理。这和纯文字 LLM 的 SFT（见 [SFT 和 DPO 篇第 5 节](/deep-learning/sft-dpo/#5-sft)）是同一回事，只是输入里多了图片。

**做法。** 解冻 LLM，和投影层一起在高质量的多轮看图对话上训练，学习率比第一阶段小得多（LLaVA 是 $$2\times10^{-5}$$，第一阶段是 $$2\times10^{-3}$$）。损失按[式 (2)](#eq-2) 只算在助手的回答上。当显存受限时（全量微调需要同时保存参数、梯度与优化器状态，见[LoRA 篇第 3.1 节](/deep-learning/lora/#31-三份成本)），阶段二也可以保持 LLM 底模冻结、只在其线性层上挂 **LoRA** 低秩适配器（见[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)）与投影层联合训练；LLaVA-1.5 论文验证了 LoRA 微调可以达到与全量微调相当的效果 [[2]](#ref-2)。

**为什么这时可以训练 LLM。** 指令数据的质量高、格式多样，而且投影层已经对齐，训练开始时的梯度不再是“随机噪声”引起的大梯度，LLM 的原有能力不容易被破坏。训练 LLM 让它可以学会怎样更好地利用视觉 token，这比只训练投影层的上限高得多（LLaVA 论文和本文实验都验证了这一点）。

### 6.3 对话模板

和纯文字的对话模型一样，每条样本按固定模板拼成一条序列（见 [SFT 和 DPO 篇第 4 节](/deep-learning/sft-dpo/#4-对话格式)）。LLaVA-1.5 使用 Vicuna 的模板，图片用一个占位符 `<image>` 表示：

```text
A chat between a curious human and an artificial intelligence assistant. ...
USER: <image>
What is unusual about this image? ASSISTANT: The unusual aspect is ...</s>
```

分词时 `<image>` 被替换成一个特殊的 id；送进 LLM 之前，把这个位置展开成 $$N$$ 个视觉 token（第 10 节的代码直接预留 $$N$$ 个占位符，然后整体替换）。只有 `ASSISTANT:` 之后到 `</s>` 为止的 token 参与损失。

## 7. 视觉指令数据

### 7.1 问题：没有数据

LLM 的指令微调有大量人工编写或模型生成的对话数据。但在 2023 年初，**带图片的指令数据几乎不存在**：现有的多模态数据要么是图片标题（一句话，没有问答），要么是 VQA 数据集（问题短，答案常常只有一两个词）。用它们训练出来的模型只会给出简短、机械的回答，不会像助手一样详细解释。

人工标注成本太高。而当时能看图的 GPT-4 还没有开放。

### 7.2 做法：让纯文字的 GPT-4“看”图

LLaVA 的关键观察是：**可以把图片用文字表示出来，交给只能读文字的 GPT-4**。COCO 数据集的每张图都有两种现成的文字标注：

1. **标题**：5 句人工写的描述，从不同角度说明图片内容；
2. **物体框**：每个物体的类别和它在图中的坐标，如 `person: [0.68, 0.24, 0.77, 0.69]`。

把这两样作为“图片”输入 GPT-4，再给几个人工编写的示例，让它生成三类数据 [[1]](#ref-1)：

| 类型 | 内容 | 数量 |
|---|---|---|
| 对话 | 多轮问答，问物体的类别、数量、位置、动作、相对位置等，回答要像“看着图”一样 | 5.8 万 |
| 详细描述 | 对图片做全面、细致的描述 | 2.3 万 |
| 复杂推理 | 需要结合常识一步步推理的问题，如“这些人可能面临什么困难？” | 7.7 万 |

合计 15.8 万条。GPT-4 从没看到真实的像素，但标题和物体框提供了足够的信息，它的语言能力和常识让生成的对话自然、详细、有推理。之后训练时，模型的输入换成**真实的图片**，学习目标是 GPT-4 写的回答。这样，GPT-4 的语言能力就被“蒸馏”给了多模态模型。

这种做法也有局限：GPT-4 只知道标注里有的东西，标注之外的细节（文字、细小物体）不会出现在数据里；它偶尔会编造标注里没有的内容，模型也会跟着学到这种“幻觉”。

### 7.3 LLaVA-1.5 的补充：学术数据和回答格式

只用 GPT-4 生成的对话训练，模型擅长长篇回答，却在 VQAv2、GQA（两个视觉问答数据集）这类要求简短答案的基准上表现不好。LLaVA-1.5 [[2]](#ref-2) 把这些学术 VQA 数据集也加进训练，并在这类问题后面加一句**回答格式提示**：“Answer the question using a single word or phrase.”。这样模型能分清什么时候该简短回答、什么时候该详细回答，两类能力互不干扰。总数据量 66.5 万条，在一台 8 卡 A100 上约一天就能训练完 13B 模型。

## 8. 图像 token 的数量

### 8.1 token 多意味着什么

每个视觉 token 在 LLM 里和文字 token 一样，每一层都要参与注意力和 FFN 的计算：

- **计算量和显存。** LLM 的计算量和序列长度成正比，注意力部分和长度的平方成正比；推理时每个 token 都要存 KV Cache（见[从 GPT-2 到 Llama 第 7.1 节](/deep-learning/gpt2-to-llama/#71-kv-cache生成时不重复计算)）。576 个视觉 token 比一个普通问题长 10 倍以上，图像几乎决定了推理的成本。
- **上下文长度。** 多张图片、视频（每帧一张图）会迅速占满上下文窗口。

但 token 少了，细节就丢了：OCR、图表、小物体都需要高分辨率。所以 token 的数量是一个“细节 vs 成本”的取舍。

### 8.2 更高的分辨率：AnyRes

CLIP 的 ViT 只能处理固定尺寸（如 336 × 336）。LLaVA-NeXT [[5]](#ref-5) 提出 **AnyRes**：把一张大图（如 672 × 672）切成若干块 336 × 336 的子图，每块单独用 ViT 编码，再加上一张整图缩小后的全局视图，把所有块的视觉 token 拼在一起。672 × 672 的图切成 4 块，加上全局视图共 5 × 576 = 2880 个 token。这样不用换视觉编码器，就能看清更多细节，代价是 token 数成倍增加。

### 8.3 减少 token：压缩

另一个方向是把 $$N$$ 个 patch 特征压缩成更少的 token：

- **池化或合并相邻 patch。** 把 $$2 \times 2$$ 的相邻 patch 拼接或平均成一个（一些模型叫 pixel shuffle 或 token merging），token 数变成 1/4。
- **可学习的查询。** 用 $$K$$ 个可学习的查询向量，通过交叉注意力（见[LDM 篇第 8.1 节](/deep-learning/latent-diffusion/#81-cross-attention通用的条件接口)）从全部 patch 特征里“提取”信息，输出固定的 $$K$$ 个 token（$$K$$ 通常是 32 或 64）。BLIP-2 的 Q-Former、Flamingo 的 Perceiver Resampler 都是这种做法（[第 9 节](#9-和-flamingoblip-2-对比)）。不管输入多少个 patch，输出的 token 数都固定。

本文的实验（[第 11.3 节](#113-投影层和视觉-token-的数量)）比较了 16 个 token、4 个查询 token 和 1 个平均 token 在需要空间信息的问题上的差别。

## 9. 和 Flamingo、BLIP-2 对比

### 9.1 Flamingo：交叉注意力插在 LLM 内部

DeepMind 的 Flamingo [[3]](#ref-3) 不改变 LLM 的输入，而是让文字 token 在 LLM 内部通过交叉注意力（见[Transformer 篇第 3.8.3 节](/deep-learning/transformer-study/#383-交叉注意力)）去“查看”图像特征。它由两个新组件组成：

1. **Perceiver Resampler。** 视觉编码器（Flamingo 用自己对比学习训练的 NFNet）输出的特征数量随图片（或视频帧数）变化，Perceiver Resampler 用 64 个可学习的潜在向量（latent queries）通过几层交叉注意力从中提取信息，固定输出 64 个视觉向量。
2. **门控交叉注意力层（gated cross-attention）。** 在冻结的 LLM（Chinchilla，700 亿参数）的每几层之间插入一个新层：文字 token 作为查询，对 64 个视觉向量做交叉注意力，再接一个 FFN。新层的输出乘以 $$\tanh(\alpha)$$，$$\alpha$$ 初始化为 0：

<span id="eq-5"></span>

$$
y = x + \tanh(\alpha)\cdot\operatorname{CrossAttn}(x,\ \text{视觉向量})
\tag{5}
$$

$$\alpha = 0$$ 时新层什么都不做，模型在训练开始时就和原来的 LLM 完全一样，训练过程中逐渐“打开”视觉通路。这和本站[神经网络基础第 3.1.2 节](/deep-learning/nn-basics/#312-零初始化让新模块从什么都不做开始)的零初始化、[LoRA 篇第 4 节](/deep-learning/lora/#4-lora-的公式)中把 $$B$$ 矩阵初始化为 0、ControlNet 的零卷积（见[ControlNet 篇第 5.1 节](/deep-learning/controlnet/#51-零卷积)）是同一个思路。

图像不占用 LLM 的输入序列，所以对多张图片、视频很高效；它在大规模的图文交错网页数据上训练，能在提示里给几个示例就学会新任务（few-shot）。缺点是要修改 LLM 的结构，训练成本高（最大的模型共 800 亿参数）。

### 9.2 BLIP-2：Q-Former 压缩，作为输入前缀

Salesforce 的 BLIP-2 [[4]](#ref-4) 的 **Q-Former** 是一个约 1.9 亿参数的小 Transformer（用 BERT-base 初始化），带有 32 个可学习的查询向量。查询之间做自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)），并通过交叉注意力读取冻结的图像编码器的特征；输出的 32 个向量经过一个线性层，作为 32 个“软提示”放在 LLM 的文字输入之前。图像编码器和 LLM 都冻结。

Q-Former 需要两阶段预训练：

1. **表示学习**（只接图像编码器）：同时用图文对比（ITC，和 CLIP 类似）、图文匹配（ITM，判断一对图文是否匹配）和以图生文（ITG）三种损失训练，让 32 个查询学会提取“和文字相关”的视觉信息；
2. **生成学习**（接上冻结的 LLM）：训练 Q-Former 和线性层，让 LLM 能根据 32 个 token 生成文字。

BLIP-2 的训练参数远少于 Flamingo（论文报告零样本 VQAv2 比 Flamingo-80B 高 8.7%，可训练参数少 54 倍）。但它当时没有视觉指令数据，对话能力有限。

### 9.3 三者对比

| | Flamingo | BLIP-2 | LLaVA / LLaVA-1.5 |
|---|---|---|---|
| 视觉信息怎样进入 LLM | 插入的交叉注意力层 | 输入序列前缀 | 输入序列前缀 |
| 接口模块 | Perceiver Resampler + 门控交叉注意力 | Q-Former（32 个查询）+ 线性层 | 线性层 / 两层 MLP |
| 每张图的 token 数 | 64（不占输入序列） | 32 | 256 / 576（每个 patch 一个） |
| LLM 的结构 | 修改（加层） | 不变 | 不变 |
| LLM 是否训练 | 冻结 | 冻结 | 第二阶段训练 |
| 接口的预训练 | 大规模图文交错数据 | 三种损失的专门预训练 | 只用描述任务对齐投影层 |
| 突出的能力 | 少样本学习，多图和视频 | 参数效率 | 指令跟随、对话 |

**为什么 LLaVA 的简单做法能赢？** LLaVA-1.5 的论文比较后认为 [[2]](#ref-2)：

- **不压缩信息。** 每个 patch 一个 token，视觉编码器提取到的信息全部交给 LLM，由 LLM 自己的注意力决定看哪里。Q-Former 把图像压到 32 个 token，在信息进入 LLM 之前就做了取舍，需要大量数据才能学会“该提取什么”。
- **训练 LLM。** 让 LLM 学会怎样使用视觉 token，比只训练接口的上限高。
- **数据比结构更重要。** 高质量的指令数据决定了模型是否“好用”。

代价是 token 多、推理贵。所以后来的模型在“不压缩”和“压缩”之间折中：Qwen-VL 用一层交叉注意力把图像压到 256 个 token；不少模型用 $$2 \times 2$$ 合并相邻 patch。今天大部分开源多模态模型的结构可以概括为“视觉编码器 + （可选的压缩）+ MLP 投影 + LLM”，正是 LLaVA 的骨架。

## 10. 实现：一个迷你 LLaVA

真实的 LLaVA 需要 130 亿参数的 LLM 和几十万张图片，无法在 CPU 上训练。下面在一个合成的小世界里，把 LLaVA 的每一个环节都从零搭出来：先预训练一个迷你 CLIP 和一个小 LLM（对应“现成的视觉编码器和 LLM”），再做 LLaVA 的两阶段训练。代码在仓库的 `code/mllm/`，视觉编码器复用 [ViT 与 CLIP 篇](/deep-learning/vit-clip/) 的 CLIP，LLM 复用[从 GPT-2 到 Llama](/deep-learning/gpt2-to-llama/) 的 Llama。

#### 最小版本：一个可以运行的最小例子

下面几行代码就是 LLaVA 的全部“新结构”：取图像特征，投影，和文字的词向量拼接，送进 LLM。

```python
import torch, torch.nn as nn

N, d_v, d = 16, 96, 128                     # patch 数、视觉特征维度、LLM 词向量维度
vocab = 50
patch_feats = torch.randn(1, N, d_v)        # 视觉编码器的输出（这里用随机数代替）
text_ids = torch.tensor([[5, 9, 2, 7]])     # 问题的 token id

projector = nn.Sequential(nn.Linear(d_v, d), nn.GELU(), nn.Linear(d, d))  # LLaVA-1.5 的 MLP
embed = nn.Embedding(vocab, d)              # LLM 的词表（来自 LLM，不是新加的）

visual_tokens = projector(patch_feats)      # [1, 16, 128]：图片变成 16 个"词向量"
text_tokens = embed(text_ids)               # [1, 4, 128]
inputs = torch.cat([visual_tokens, text_tokens], dim=1)   # [1, 20, 128]
print(inputs.shape)                         # 之后和普通文字输入一样送进 LLM 的各层
```

LLM 的各层只看到一个 $$20 \times 128$$ 的矩阵，不知道前 16 行来自图片。训练时，梯度会穿过 LLM 一直传到 `projector`，告诉它“怎样的向量能让 LLM 说出正确答案”。

### 10.1 形状世界

每张图是 32 × 32 的彩色图片，四个象限里随机放 1 到 3 个物体，每个物体有一种形状（正方形、圆、三角形、十字）和一种颜色（红、绿、蓝、黄、白），同一张图里的形状互不相同。图片的标题按象限顺序列出物体，例如 “a red circle at top left , a blue square at bottom right”。问题有六种：

| 类型 | 问题示例 | 回答示例 | 需要什么信息 |
|---|---|---|---|
| color | what color is the circle ? | red | 找到某个形状，读出颜色 |
| shape | what shape is at the top left ? | circle | 读出某个位置的形状 |
| count | how many shapes are there ? | two | 物体个数 |
| exist | is there a green triangle ? | yes / no | 颜色和形状的组合 |
| where | where is the square ? | bottom right | 物体的位置 |
| describe | describe the image . | 完整标题 | 全部信息 |

词表是 44 个词（按空格切分）。这个世界很小，但六种问题覆盖了 LLaVA 关心的几类能力：识别属性、空间位置、计数、整体描述。

### 10.2 第 0 步：准备“现成的”视觉编码器和 LLM

**迷你 CLIP。** 图像编码器是 4 层 ViT（宽 96，patch 8 × 8，共 16 个 patch），文本编码器是 3 层 Transformer，在（图片，标题）对上用对称对比损失训练 1500 步。训练好之后，给一张新图片，从 256 个候选标题里找出它自己的标题，准确率是 83%（候选里有不少标题只差一个词，所以不是 100%）。之后它就冻结，作为视觉编码器。

**小 Llama。** 4 层、宽 128 的 Llama，**只在文字上**预训练：把场景写成文字放在问题前面，例如（下面是一条序列，为了排版分成两行）

```text
scene : a red circle at top left , a blue square at bottom right ;
user : what color is the square ? assistant : blue <eos>
```

训练 2500 步（约 5 分钟）后，它在六种问题上的准确率如下（每种 100 个没见过的场景）：

| color | shape | count | exist | where | describe |
|---|---|---|---|---|---|
| 65% | 100% | 100% | 95% | 100% | 100% |

color 最低：模型要在场景里找到问题提到的形状，再读出它**前面**那个颜色词，4 层的小模型常常读成了另一个物体的颜色（例如场景里有 green circle 和 red cross，问 cross 的颜色时答 green）。这是这个小 LLM 自身的局限，后面的实验里 color 一项也一直停在 65% 到 70%。这一步对应真实 LLaVA 里“已经会对话、会推理的 Vicuna”：LLM 已经学会了根据场景描述回答问题，但从没见过图片。LLaVA 要做的，就是让视觉 token 取代 `scene : … ;` 这段文字。

### 10.3 多模态模型

序列的格式和[式 (1)](#eq-1) 一样：先放 $$N$$ 个占位 token `<img>`，再接问题和回答。前向时，先照常查词表得到所有位置的词向量，再把前 $$N$$ 个位置替换成投影后的视觉 token：

```python
class MLLM(nn.Module):
    def __init__(self, vision, llm, projector):
        super().__init__()
        self.vision, self.llm, self.projector = vision, llm, projector
        self.n_img = projector.n_out                     # 视觉 token 数 N

    def embed(self, img, ids):
        x = self.llm.model.embed_tokens(ids)             # [B, T, d]，前 N 个位置是 <img> 占位符
        with torch.no_grad():                            # 视觉编码器始终冻结
            f = patch_features(self.vision, img)         # Z_v：[B, 16, d_v]，第 4.2 节
        v = self.projector(f)                            # H_v：[B, N, d]，式 (3) 或 (4)
        return torch.cat([v, x[:, self.n_img:]], 1)      # 式 (1)：[H_v; H_q; …]

    def forward(self, img, ids, targets=None):
        x = self.embed(img, ids)
        cos, sin = rope_cos_sin(x.shape[1], D // self.llm.cfg.n_head,
                                self.llm.cfg.rope_theta)
        for layer in self.llm.model.layers:              # LLM 的各层，原样使用
            x = layer(x, cos, sin)
        logits = self.llm.lm_head(self.llm.model.norm(x))
        loss = None
        if targets is not None:                          # 式 (2)：targets 只在回答上不是 -100
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`embed` 中的 `with torch.no_grad():`**：视觉编码器在两个阶段都冻结，把 `patch_features` 放进 `no_grad` 可以省掉整个 ViT 的前向激活显存；但**不能**把 `self.projector(f)` 或后续 LLM 层放进 `no_grad`，因为反向传播时梯度必须穿过 LLM 回传到 `projector`。
- **`torch.cat([v, x[:, self.n_img:]], 1)`**：先对整条 `ids` 查 LLM 词表得到 `[B, T, d]`，再切掉前 `n_img` 个 `<img>` 占位符的词向量、用投影后的视觉 token `v`（`[B, N, d]`）直接拼在前面，严格实现[式 (1)](#eq-1) 的 $$[\,H_v;\ H_q\,]$$。
- **`rope_cos_sin` 与 `for layer in self.llm.model.layers:`**：按拼接后的总序列长度 `x.shape[1]` 计算旋转位置编码（见[从 GPT-2 到 Llama 第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)），原封不动送进 Llama 各层，视觉 token 与文字 token 共享同一套因果自注意力和位置索引。
- **`F.cross_entropy(..., ignore_index=-100)`**：把 `[B, T, V]` 的 `logits` 展平计算交叉熵，`targets` 中值为 `-100` 的位置（视觉 token、问题 token 与 padding）会被自动屏蔽，严格实现[式 (2)](#eq-2)。

</details>

只在回答上算损失的标签这样构造：序列是 `[<img>×N] + 问题 + 回答 + <eos>`，目标错开一位，除了回答和 `<eos>` 之外都设成 $$-100$$（`cross_entropy` 会忽略这些位置）：

```python
def pad_batch(prompts, answers, n_img=0):
    seqs = [[IMG] * n_img + p + r for p, r in zip(prompts, answers)]
    T = max(map(len, seqs))
    x = torch.full((len(seqs), T), PAD)
    y = torch.full((len(seqs), T), -100)                 # 默认不算损失
    for i, (s, p, r) in enumerate(zip(seqs, prompts, answers)):
        x[i, :len(s)] = torch.tensor(s)
        start = n_img + len(p)                           # 回答的第一个 token
        y[i, start - 1:len(s) - 1] = torch.tensor(s[start:])   # 位置 t 预测 t+1，只预测回答
    return x, y
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **`seqs = [[IMG] * n_img + p + r ...]`**：把 `n_img` 个图像占位符、问题 token `p` 和回答 token（末尾含 `<eos>`）`r` 拼成单条序列，再用 `PAD` 右填充到 batch 最大长度 `T`。
- **`y = torch.full((len(seqs), T), -100)`**：把所有位置的标签初始化为 `-100`，默认视觉 token、问题部分和尾部 padding 都不参与损失计算。
- **`start = n_img + len(p)` 与 `y[i, start - 1:len(s) - 1] = torch.tensor(s[start:])`**：自回归语言模型在位置 $$t$$ 预测位置 $$t+1$$ 的 token（见[LLM 基础第 3.3 节](/deep-learning/llm-basics/#33-并行训练一次前向算-t-个损失)和 [SFT 和 DPO 篇第 5.1 节](/deep-learning/sft-dpo/#51-只在回答上算损失)），因此要预测回答的第一个 token `s[start]`，标签必须填在它**前一位** `start - 1`（即问题最后一个 token，如 `assistant :` 的位置），一直错位到 `len(s) - 2` 预测结尾的 `<eos>`。

</details>

### 10.4 两阶段训练

```python
# 第一阶段：特征对齐。LLM 冻结，只训练投影层，任务只有 describe（看图说出标题）
for p in llm.parameters():
    p.requires_grad_(False)
train(model, list(projector.parameters()), steps=600, lr=1e-3, qtypes=["describe"])

# 第二阶段：视觉指令微调。解冻 LLM，和投影层一起在六种问题上训练，学习率更小
for p in llm.parameters():
    p.requires_grad_(True)
train(model, list(projector.parameters()) + list(llm.parameters()),
      steps=1000, lr=3e-4, qtypes=QTYPES)
```

`train` 是普通的训练循环：每步生成 64 张新图片和问题、前向、反向、AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)）更新，带 50 步预热（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）和梯度裁剪 1.0。评估时在每种问题各 100 张没见过的图片上贪心生成回答，和标准答案完全一致才算对。

> **易错点**
>
> 1. **视觉 token 的位置不能算损失。** 它们没有对应的词表 id，标签必须是 $$-100$$。问题部分也不算，否则模型会花力气去“预测问题”。
> 2. **冻结要真正冻结。** 第一阶段要对 LLM 的参数设 `requires_grad_(False)`，并且只把投影层的参数交给优化器。只是不把 LLM 交给优化器、却不关梯度，仍然会白白计算和存储 LLM 参数的梯度。注意梯度仍然要**穿过** LLM 传到投影层，所以不能用 `torch.no_grad()` 包住 LLM 的前向。
> 3. **视觉编码器的前向可以放在 `no_grad` 里。** 它在两个阶段都冻结，投影层之前的部分不需要梯度，这能省下视觉编码器的激活显存。
> 4. **取倒数第二层、去掉 [CLS]。** 直接调用 CLIP 的 `forward` 得到的是投影后的全局向量，只有一个，没有空间信息。
> 5. **生成时的序列也要带占位符。** 推理时同样先放 $$N$$ 个 `<img>`，否则文字 token 的位置会错开，和训练时不一致。
> 6. **视觉 token 的数量要和占位符一致。** 换成压缩型投影层（$$K$$ 个查询、平均池化）时，占位符的个数也要改成 $$K$$。

## 11. 实验

### 11.1 设置

| 组件 | 配置 | 参数量 |
|---|---|---|
| 视觉编码器 | 迷你 CLIP 的 ViT：4 层，宽 96，patch 8 × 8，16 个 patch；冻结 | 约 47 万 |
| LLM | Llama：4 层，宽 128，4 头，词表 44，只在文字场景上预训练过 | 约 80 万 |
| 投影层（默认） | 两层 MLP，$$96 \to 128 \to 128$$ | 2.9 万 |
| 第一阶段 | 只训练投影层，只做 describe，600 步，学习率 $$10^{-3}$$ | |
| 第二阶段 | 投影层 + LLM，六种问题，1000 步，学习率 $$3\times10^{-4}$$ | |

每步 64 张新生成的图片；评估时每种问题各 100 张没见过的图片，贪心解码，回答和标准答案完全一致才算对。每个设置在 CPU 上约 2 到 3 分钟。100 个样本的准确率大约有 ±5 个百分点的随机波动，下面只讨论明显的差别。

![形状世界的样本](/deep-learning/assets/llava/shapes_world.png)

图中的细线是 8 × 8 的 patch 网格：每张图被切成 16 个 patch，每个物体跨 2 到 4 个 patch。

### 11.2 两阶段训练的效果

<span id="tab-main"></span>

| 设置 | color | shape | count | exist | where | describe | 平均 |
|---|---|---|---|---|---|---|---|
| 不给图片（视觉 token 全为 0，只做第二阶段） | 17% | 25% | 39% | 46% | 25% | 0% | 25% |
| 只做第一阶段（只学了 describe） | 60% | 26% | 25% | 29% | 42% | 35% | 36% |
| **第一阶段 + 第二阶段（LLaVA 的做法）** | 67% | 88% | 99% | 67% | 73% | 74% | **78%** |
| 跳过第一阶段，只做第二阶段 | 66% | 78% | 97% | 89% | 56% | 59% | 74% |
| 第二阶段冻结 LLM（只训练投影层） | 66% | 51% | 89% | 72% | 55% | 37% | 62% |
| 参考：场景以文字给出（第 10.2 节的 LLM） | 65% | 100% | 100% | 95% | 100% | 100% | 93% |

1. **模型确实在用图片。** 把视觉 token 全部置零后，模型只能靠问题本身猜答案（例如 exist 问题大约一半是 yes），平均只有 25%，describe 一句也写不对。正常训练的模型平均 78%，[第 11.1 节](#111-设置)样本图中前四张图的 describe 回答有三个和标题完全一致，错的一个把 cross 认成了 triangle。
2. **第一阶段之后，LLM 已经能“看懂”一部分。** 第一阶段只训练了 2.9 万个参数，只学了描述图片，LLM 一个参数都没变。但 color 问题已经答对 60%，和 LLM 读文字场景时的 65% 差不多：视觉 token 已经被翻译到 LLM 能读出颜色的位置，LLM 用它原有的“读场景答颜色”的能力回答了一种从没在图片上训练过的问题。其他问题的格式和 describe 差别更大，没有迁移过来。这对应了 LLaVA 论文里第一阶段的定位：对齐特征，而不是学习任务。
3. **第二阶段训练 LLM 很重要。** 同样的 1000 步，冻结 LLM、只训练投影层，平均只有 62%，比训练 LLM 低 16 个百分点，第二阶段的损失也一直降不下去（下图绿线）。只靠投影层，视觉信息必须被翻译成 LLM 原本就能理解的形式；让 LLM 一起训练，它可以学会怎样读取视觉 token。
4. **跳过第一阶段，差别不大，但起点更差。** 在第二阶段步数相同时，跳过第一阶段的平均准确率是 74%，比 78% 略低，差别在随机波动的范围内；where 和 describe 低得多，exist 反而更高。下图显示，跳过第一阶段时第二阶段的初始损失是 2.0（对齐过的是 1.3），前 400 步一直更高。在这个小世界里，第二阶段有足够多的数据和步数，可以把对齐和指令学习一起完成。LLaVA 论文里，跳过第一阶段在 ScienceQA 上低 5.11 个百分点 [[1]](#ref-1)：真实场景里第二阶段的数据少得多（15.8 万条对 59.5 万对），第一阶段的作用更明显。

![第二阶段的训练损失](/deep-learning/assets/llava/stage2_curves.png)

### 11.3 投影层和视觉 token 的数量

| 投影层 | 视觉 token 数 | 投影层参数 | color | shape | count | exist | where | describe | 平均 |
|---|---|---|---|---|---|---|---|---|---|
| 线性层（LLaVA） | 16 | 1.2 万 | 67% | 71% | 98% | 72% | 57% | 58% | 70% |
| 两层 MLP（LLaVA-1.5） | 16 | 2.9 万 | 67% | 88% | 99% | 67% | 73% | 74% | 78% |
| 全部 patch 取平均 + MLP | 1 | 2.9 万 | 71% | 51% | 95% | 71% | 53% | 30% | 62% |
| 4 个可学习查询（Q-Former 式，2 层交叉注意力） | 4 | 42.6 万 | 70% | 80% | 100% | 90% | 84% | 57% | 80% |

1. **MLP 比线性层好。** 平均高 8 个百分点，差别主要在 shape、where、describe，和 LLaVA-1.5 的结论一致 [[2]](#ref-2)。
2. **把整张图压成 1 个 token，位置信息就丢了。** 取平均之后，“哪个物体在哪里”无法区分，where 降到 53%、describe 降到 30%；不需要位置的 color、count 几乎不受影响。这就是[第 4.2 节](#42-取哪些特征倒数第二层的全部-patch)不用单个 [CLS] 向量、而用全部 patch 的原因。
3. **可学习查询用 4 个 token 就达到了 16 个 token 的水平。** 4 个查询通过交叉注意力可以各自“盯住”图像的不同区域，平均 80%，where 甚至更高。但要注意两点：这个世界恰好只有 4 个象限，4 个查询正好够用，真实图像的信息量大得多；它的参数是 MLP 投影层的 15 倍。这说明压缩是可行的，只要压缩器能学会“提取什么”；它也解释了为什么 BLIP-2 需要专门的预训练来教 Q-Former 提取信息（[第 9.2 节](#92-blip-2q-former-压缩作为输入前缀)）。

### 11.4 这组实验能说明什么、不能说明什么

- **能说明的：** LLaVA 的每个环节在这个小世界里都起作用：投影层能把冻结的视觉特征“翻译”给冻结的 LLM（第一阶段后颜色问题就能迁移）；第二阶段训练 LLM 明显比只训练投影层好；保留空间结构的多个视觉 token 对位置类问题是必需的；MLP 投影层好于线性层。
- **不能说明的：** 真实 LLaVA 的能力来自 CLIP 和 LLM 在海量数据上学到的知识，以及 GPT-4 生成的多样化指令数据，这里的视觉编码器和 LLM 都只在一个 44 个词的世界里训练过，没有“迁移海量知识”这回事；跳过第一阶段、可学习查询这两项的结论和数据量、任务的结构有关，在真实规模下可能不同。4 层 LLM 的颜色绑定能力有限，所有设置的 color 准确率都在 70% 左右，这一项反映的是 LLM 的上限，而不是视觉部分。

## 12. 总结

| 部分 | LLaVA 的做法 | 为什么 |
|---|---|---|
| 视觉编码器 | CLIP ViT-L/14（224 或 336 像素），冻结 | 特征和语言对齐，见过的概念多，输出就是 token 序列 |
| 取哪些特征 | 倒数第二层的全部 patch，去掉 [CLS] | 保留空间细节；最后一层偏向对比学习的全局信息 |
| 投影层 | 线性层（v1）→ 两层 MLP（1.5） | 简单、参数少；MLP 的翻译更灵活 |
| 输入格式 | 视觉 token 放在问题之前，和文字 token 拼成一条序列 | LLM 结构不变，训练和推理代码几乎不用改 |
| 第一阶段 | 图文对改写成描述指令，只训练投影层 | 让视觉 token 对齐词向量空间，不破坏 LLM |
| 第二阶段 | 视觉指令数据，训练投影层 + LLM，损失只在回答上 | 学会按各种指令使用视觉信息 |
| 指令数据 | 纯文字 GPT-4 根据标题和物体框写对话、详细描述、复杂推理 | 当时没有现成的视觉指令数据 |
| token 数量 | 256 / 576 / AnyRes 2880 | 细节和计算量的取舍 |
| 和 Flamingo、BLIP-2 的区别 | 不插入新层、不压缩、训练 LLM | 结构最简单，信息损失最少，代价是 token 多 |

## 13. 自检

1. 多模态 LLM 为什么不从头训练，而是把现成的视觉编码器和 LLM 接起来？难点在哪里？
2. LLM 为什么能接受“不是来自词表”的输入向量？视觉 token 和普通词向量在 LLM 看来有什么区别？
3. LLaVA 为什么选 CLIP 的图像编码器，而不是 ImageNet 上训练的分类网络？
4. 为什么取倒数第二层的全部 patch 特征，而不是 CLIP 用于对比学习的那个全局向量？
5. 一个线性层为什么就能把图像特征“翻译”成 LLM 能用的输入？LLaVA-1.5 为什么换成 MLP？
6. 第一阶段为什么冻结 LLM、只训练投影层？用的为什么是描述任务？
7. 第二阶段为什么要训练 LLM？损失算在哪些 token 上？
8. LLaVA 的指令数据是怎样生成的？GPT-4 并没有看到图片，为什么生成的对话可用？有什么局限？
9. LLaVA-1.5 为什么要加“Answer the question using a single word or phrase.”？
10. 一张 336 × 336 的图片在 LLaVA-1.5 里变成多少个 token？分辨率翻倍会怎样？AnyRes 怎样做？
11. Flamingo 的门控交叉注意力为什么初始化为 0？它和 LLaVA 让视觉信息进入 LLM 的方式有什么不同？
12. BLIP-2 的 Q-Former 做了什么？为什么它需要专门的预训练？
13. 实验里把 16 个 patch 平均成 1 个 token，哪些问题受影响最大？为什么？
14. 实验里只做第一阶段，为什么颜色问题就能答对 60%？

<details markdown="1">
<summary>参考答案</summary>

1. 看懂图像和理解语言各自需要海量数据和算力，而这两种能力已经分别存在于训练好的视觉编码器和 LLM 中，只需学习连接两者的接口。难点是两者的表示空间完全不同，LLM 从没见过图像特征，接口要把图像特征翻译成 LLM 能利用的输入。
2. LLM 的第一步只是查表得到向量，之后的所有层只处理连续向量，不知道向量从哪里来。视觉 token 只是“不在词表里”的向量；通过训练，投影层让它们落在 LLM 能理解的位置。区别在于视觉 token 没有对应的 id，不能作为预测目标。
3. CLIP 的特征和语言对齐，编码了语言中会提到的物体、属性、场景和文字；它在 4 亿对图文上训练，覆盖的概念多；它是 ViT，输出天然是 token 序列。分类网络的特征偏向区分 1000 个类别。
4. 全局向量把整张图压成一个向量，丢失了空间信息和细节；patch 特征保留了每个区域的内容。最后一层服务于对比损失，信息向 [CLS] 汇总，更全局；倒数第二层保留更多局部细节，LLaVA 的消融中效果略好。
5. CLIP 特征空间和 LLM 词向量空间都编码了语义，结构大致相似，一个线性变换可以把一边映射到另一边。MLP 引入非线性，翻译更灵活，LLaVA-1.5 中各项基准都有提升，参数仍然很少。
6. 投影层初始是随机的；如果同时训练 LLM，单一、质量参差的标题数据会让 LLM 遗忘原有能力。冻结 LLM 迫使投影层去适应 LLM，即“对齐”。描述任务需要把图中主要内容都说出来，迫使投影层传递尽可能多的视觉信息，而且图文对数据量大。
7. 只训练投影层时，视觉信息必须被翻译成 LLM 原本就能理解的形式，上限有限；训练 LLM 让它学会怎样读取和使用视觉 token（实验中平均 78% 对 62%）。损失只算在助手回答的 token 上，图片 token 和问题不算。
8. 把 COCO 图片的 5 句人工标题和物体框（类别 + 坐标）作为文字输入纯文字的 GPT-4，配上人工编写的示例，让它生成对话、详细描述、复杂推理三类数据。标题和物体框提供了足够的图像信息，GPT-4 的语言能力和常识让对话自然、有推理。局限：标注之外的细节不会出现；GPT-4 可能编造标注中没有的内容，模型会学到幻觉。
9. 学术 VQA 数据要求简短答案，对话数据要求详细回答。加上格式提示，模型能根据提示决定回答的长短，两类数据互不干扰。
10. 336 / 14 = 24，共 576 个 token。分辨率翻倍，token 数变成 4 倍，计算量至少同样增长。AnyRes 把大图切成若干块 336 × 336 的子图分别编码，再加一张缩小的全局图，把所有 token 拼在一起（672 × 672 共 2880 个）。
11. 门控系数 $$\tanh(\alpha)$$ 在 $$\alpha = 0$$ 时为 0，新层输出为零，训练开始时模型和原来的 LLM 完全一样，不破坏它的能力，之后逐渐打开视觉通路。Flamingo 在 LLM 内部的层之间插入交叉注意力，图像不占输入序列；LLaVA 把视觉 token 放进输入序列，LLM 结构不变。
12. Q-Former 用 32 个可学习的查询通过交叉注意力从冻结的图像特征中提取信息，输出固定 32 个向量，经线性层作为 LLM 的输入前缀。它要在信息进入 LLM 之前决定“提取什么”，这需要学习；专门的预训练（图文对比、图文匹配、以图生文）让查询学会提取和文字相关的视觉信息。
13. where（16 个 token 时 73%，1 个 token 时 53%）、shape（按位置问形状，88% → 51%）和 describe（74% → 30%）受影响最大，因为它们都需要知道物体在哪里，平均之后每个 patch 的位置信息混在一起无法区分；color、count 不需要位置，几乎不受影响。
14. 第一阶段让视觉 token 对齐到 LLM 能读出图像内容的位置；LLM 在文字预训练时已经学会了“在场景中找到形状、读出颜色”，于是在图片上也能用这个能力，即使从没在图片上训练过颜色问题。它的准确率接近 LLM 读文字场景时的 65%。

</details>

## 14. 要点回顾

- 多模态 LLM 把现成的视觉编码器和现成的 LLM 接起来，只学习接口。LLaVA 的接口最简单：CLIP ViT 倒数第二层的全部 patch 特征，经一个线性层（LLaVA）或两层 MLP（LLaVA-1.5）变成视觉 token，放在问题前面，和文字 token 拼成一条序列送进结构不变的 LLM。
- 两阶段训练：第一阶段冻结 LLM，用图文对改写的描述指令只训练投影层，完成特征对齐；第二阶段用视觉指令数据训练投影层 + LLM，损失只算在回答上。
- 视觉指令数据由纯文字的 GPT-4 根据图片的标题和物体框生成：对话、详细描述、复杂推理共 15.8 万条。LLaVA-1.5 加入学术 VQA 数据和回答格式提示。
- 一张图是 256（224 像素）、576（336 像素）甚至几千个 token（AnyRes），决定了推理成本；压缩可以用池化、合并相邻 patch 或可学习的查询。
- Flamingo 在 LLM 内部插入初始为 0 的门控交叉注意力；BLIP-2 用 32 个查询的 Q-Former 压缩后作为前缀，LLM 冻结；LLaVA 不压缩、训练 LLM，结构最简单，成为后来开源多模态模型的通用骨架。
- 迷你 LLaVA 实验：视觉 token 全置零时平均 25%，两阶段训练后 78%；只做第一阶段，颜色问题就能迁移；第二阶段冻结 LLM 只有 62%；MLP 投影好于线性层；平均成 1 个 token 后位置类问题明显变差，4 个可学习查询能达到 16 个 token 的水平。
