---
date: 2026-11-28 21:05:00 -0800
tags: [Transformer, GPT, LLM]
keywords: >-
  GPT-2, nanoGPT, build-nanogpt, llm.c, decoder-only Transformer, causal self-attention, scaled_dot_product_attention, multi-head attention, MLP, GELU tanh, pre-LN, LayerNorm, residual stream, weight tying, token embedding, position embedding, initialization, residual scaling, AdamW, weight decay groups, cosine learning rate, warmup, gradient clipping, dropout, Tiny Shakespeare, FineWeb-Edu, tiktoken, data loader, gradient accumulation, bf16, checkpoint, BPE, top-p, Hugging Face, Conv1D transpose, PyTorch, backpropagation, manual backward pass, LayerNorm backward, softmax Jacobian, vector-Jacobian product, gradient check, NumPy.
summary: >-
  从零写出和官方完全一致的 GPT-2：因果自注意力、MLP、pre-LN block、embedding 与输出层的权重共享，每个模块给出公式、代码和张量形状，参数量精确对上 124,439,808。再讲数据流水线（分词、拼接成 token 流、uint16 分片、DataLoader）、初始化（std 0.02 和残差缩放）、训练配方和一个完整的训练脚本（梯度累积、bf16、评估、checkpoint 和断点续训）、生成和加载官方权重时的转置问题。附一个 290 万参数的小 GPT 在 Tiny Shakespeare 上的 CPU 训练，和上一篇的 n-gram 直接对比，以及去掉因果掩码的反例。最后像 llm.c 一样手写每一层的反向传播（交叉熵、GELU、LayerNorm、注意力的 softmax、残差和 embedding），推导公式、用 NumPy 实现，逐层和 PyTorch autograd 对照，并用手写梯度从头训练一个小模型。
layout: note
title: "GPT-2 从零实现：逐模块写出 124M 模型并训练"
description: "GPT-2 from scratch in PyTorch: causal self-attention, MLP, pre-LN blocks, weight tying, exact 124M parameter count, the data pipeline, initialization, the training recipe and a complete training script, generation and loading the official weights, with a small GPT trained on Tiny Shakespeare on CPU, and an llm.c-style hand-written backward pass in NumPy checked against autograd."
---

<style>
.gpt-fig{margin:1.4em 0}
.gpt-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.gpt-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.gpt-fig svg .sm{font-size:11px;fill:#667085}
.gpt-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#475467}
.gpt-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# GPT-2 从零实现：逐模块写出 124M 模型并训练

[LLM 基础](/deep-learning/llm-basics/)讲了 LLM 的整体图景：预测下一个 token、BPE 分词、decoder-only Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）、解码策略。本文把其中的模型完整写出来。对象选的是 OpenAI 2019 年的 **GPT-2** [[1]](#ref-1)，原因有三：

1. **它是现代 LLM 的骨架。** Llama、Qwen 等模型和它的主体结构相同，只替换了位置编码（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）、归一化、激活函数等几个组件。
2. **权重是公开的。** 自己的实现可以加载官方权重，逐个数字地检验对不对。
3. **有很好的复现资料。** Andrej Karpathy 的 nanoGPT [[3]](#ref-3)、build-nanogpt [[4]](#ref-4) 和 llm.c [[5]](#ref-5) 从零复现了 GPT-2，本文的代码结构和训练配方主要参考它们。

本文的代码和官方 checkpoint 使用相同的模块名，参数量精确等于 124,439,808。除了模型，还从原始文本开始讲数据怎么准备、一个能训练几天的完整训练脚本需要哪些部分。所有代码在仓库的 [`code/llm/`](https://github.com/chaowang15/deep-learning/tree/main/code/llm)。最后用一个 290 万参数的小配置在 Tiny Shakespeare 上用 CPU 训练，和上一篇的 n-gram 语言模型直接对比。[第 13 节](#13-手写反向传播不用-autograd-训练-gpt)像 llm.c 那样不用 autograd，手写每一层的反向传播，并逐层和 PyTorch 对照。

## 参考资料

本文主要参考 GPT-2 论文 [[1]](#ref-1) 和 Karpathy 的复现代码 [[3]](#ref-3)[[4]](#ref-4)，训练超参数参考 GPT-3 论文 [[2]](#ref-2)，复现用的数据集见 [[7]](#ref-7)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文（GPT-2）**：Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)，[官方代码](https://github.com/openai/gpt-2)（TensorFlow）
- <a id="ref-2"></a>**[2] 训练超参数（GPT-3）**：Tom B. Brown et al. *Language Models are Few-Shot Learners*. NeurIPS 2020. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)。附录 B 给出了 125M 模型的学习率、batch 大小、预热和权重衰减。
- <a id="ref-3"></a>**[3] 最简洁的复现（nanoGPT）**：Andrej Karpathy. [nanoGPT](https://github.com/karpathy/nanoGPT)。约 300 行的模型文件，本文的模块命名和 `from_pretrained` 都和它一致。
- <a id="ref-4"></a>**[4] 一步步复现的课程（build-nanogpt）**：Andrej Karpathy. [build-nanogpt](https://github.com/karpathy/build-nanogpt) 和配套视频 *Let's reproduce GPT-2 (124M)*。从空文件开始，逐个 commit 写出模型、加速训练、在 FineWeb-Edu 上复现 124M。
- <a id="ref-5"></a>**[5] 用 C / CUDA 实现（llm.c）**：Andrej Karpathy. [llm.c](https://github.com/karpathy/llm.c)。不依赖 PyTorch，手写前向和反向；在 8 张 A100 上约 90 分钟复现 124M。
- <a id="ref-6"></a>**[6] 图解**：Jay Alammar. [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)。写得很清楚的图解博客。
- <a id="ref-7"></a>**[7] 训练数据（FineWeb-Edu）**：Guilherme Penedo et al. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*. NeurIPS 2024 Datasets and Benchmarks. [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)，[数据集](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 为什么从零写 GPT-2；GPT-2 是什么；大致的 pipeline；读完应该知道什么 |
| 2 | 符号约定 | 公式符号、代码变量、形状对照 |
| 3 | 整体结构 | 模块名和官方 checkpoint 一致 |
| 4 | 因果自注意力 | 一个线性层算出 Q、K、V；分头；`is_causal=True` |
| 5 | MLP 和 Block | GELU（tanh 近似）；pre-LN；残差流 |
| 6 | GPT 主体 | embedding、权重共享、前向和损失；参数量 124,439,808 |
| 7 | 初始化 | std 0.02；残差输出层再乘 $$1/\sqrt{2L}$$；初始损失约 $$\ln V$$ |
| 8 | 数据 | 分词、所有文档拼成一条 token 流、uint16 分片、DataLoader 错开一位取 x 和 y |
| 9 | 训练 | AdamW 分组衰减、预热加余弦、梯度裁剪；完整训练循环（梯度累积、bf16、评估、checkpoint）；GPU 上的加速手段 |
| 10 | 生成 | 截断上下文、温度、top-k、top-p |
| 11 | 加载官方权重 | Conv1D 的权重要转置 |
| 12 | 实验 | Tiny Shakespeare 上训练小 GPT；去掉因果掩码的反例 |
| 13 | 手写反向传播 | LayerNorm、注意力 softmax、GELU、交叉熵的反向公式和 NumPy 实现；逐层与 autograd 对照，误差 $$10^{-16}$$；手写梯度训练的损失曲线与 PyTorch 完全重合 |
| 14 | 复现完整的 124M | 命令、显存、磁盘和时间 |
| 15–17 | 总结、自检、要点回顾 | |

### 前置知识

- **LLM 的基本概念**：下一个 token 预测、输入和目标错开一位、BPE、因果掩码、pre-LN、权重共享、参数量估算、解码策略。见 [LLM 基础](/deep-learning/llm-basics/)，特别是[第 3 节](/deep-learning/llm-basics/#3-语言模型预测下一个-token)和[第 5 节](/deep-learning/llm-basics/#5-decoder-only-transformer)。
- **多头注意力的计算细节**：Q、K、V 的投影、分头、缩放点积、拼接。见 [Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)、[第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)。
- **LayerNorm、残差连接、初始化、AdamW 和学习率调度**：见 [神经网络基础](/deep-learning/nn-basics/)第 [5](/deep-learning/nn-basics/#6-参数初始化)、[6](/deep-learning/nn-basics/#7-优化器与学习率)、[9](/deep-learning/nn-basics/#10-残差连接)、[10](/deep-learning/nn-basics/#11-归一化) 节。

## 1. 背景

### 1.1 为什么要从零写一个 GPT-2

“知道概念”和“写得出来”之间还有一段距离。下一个 token 预测、因果掩码、pre-LN、权重共享，这些概念单独看都不难；但要写成一个真正能训练、结果还能和官方模型对上的程序，必须回答一连串具体的问题：张量在每一步是什么形状，一个线性层怎么同时算出 Q、K、V，初始化用多大的标准差，原始文本怎样变成一个个 batch，官方的权重文件又怎样放进自己的模块。这些问题在概念层面没有答案，只有写出来才会遇到。

所以本文要做的事是：把 LLM 基础里的概念变成**能跑、能加载官方权重**的代码。“写对了”有一个很硬的判据：参数量精确等于 124,439,808，加载官方 checkpoint 后能逐个数字对上。

### 1.2 GPT-2 是什么

GPT-2 是 OpenAI 2019 年发布的一组 decoder-only 语言模型，在 WebText（约 800 万个网页，40GB 文本）上训练。论文的标题 *Language Models are Unsupervised Multitask Learners* 概括了它的主要发现：一个只做“预测下一个 token”的模型，规模足够大时，不经过任何针对性训练，就能做阅读理解、翻译、摘要等任务。

| 尺寸 | 参数量 | 层数 $$L$$ | 维度 $$d$$ | 头数 $$h$$ |
|---|---|---|---|---|
| small | 1.24 亿 | 12 | 768 | 12 |
| medium | 3.55 亿 | 24 | 1024 | 16 |
| large | 7.74 亿 | 36 | 1280 | 20 |
| XL | 15.6 亿 | 48 | 1600 | 25 |

四个尺寸结构完全相同，词表都是 50257，上下文长度都是 1024。本文实现的代码对四个尺寸都适用，只改这三个数。

### 1.3 大致的 pipeline

从一段原始文本到一个会续写文本的模型，大致经过下面几步：

1. **数据（[第 8 节](#8-数据从原始文本到训练-batch)）。** 用 GPT-2 自己的 BPE 分词器把文本切成 token，所有文档拼成一条长长的 token 流；每次取一段，输入 $$x$$ 和目标 $$y$$ 错开一位，目标就是“下一个 token”。
2. **模型（[第 3 节](#3-整体结构)到[第 6 节](#6-gpt-主体)）。** token 先查 embedding，加上位置信息，进入宽度固定的残差流，经过一摞结构相同的 block（因果自注意力加 MLP），最后一个 LayerNorm 和输出层把每个位置变成对整个词表的打分（logits）。
3. **训练（[第 7 节](#7-初始化)、[第 9 节](#9-训练)）。** 用交叉熵（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-交叉熵与-one-hot)）衡量预测和目标的差距，反向传播得到梯度，AdamW 更新参数；好的初始化和学习率调度决定训练是否稳定。
4. **使用（[第 10 节](#10-生成)、[第 11 节](#11-加载官方权重)）。** 训练好的模型一次采样一个 token，接在上下文后面继续预测；也可以不自己训练，直接加载官方权重。

最后的[第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)在小数据上完整地训练一次，[第 13 节](#13-手写反向传播不用-autograd-训练-gpt)再脱离 autograd，手写每一层的反向传播来验证对梯度的理解。

### 1.4 读完应该知道什么

读完这篇，应该能够：

- 画出 GPT-2 的模块结构，说出每个参数的名字、形状和它在前向里的位置，并算出参数量；
- 解释因果掩码为什么能让一次前向同时训练所有位置，pre-LN、残差缩放初始化和权重共享各自解决什么问题；
- 说明从原始文本到训练 batch 的数据流水线，以及一个完整训练脚本由哪几部分组成；
- 把官方权重加载进自己的实现，并知道哪些矩阵需要转置；
- 手写每一层的反向传播，并用 autograd 检查。

本文的代码和官方 checkpoint 使用相同的模块名，参数量精确等于 124,439,808。除了模型，还从原始文本开始讲数据怎么准备、一个能训练几天的完整训练脚本需要哪些部分。所有代码在仓库的 [`code/llm/`](https://github.com/chaowang15/deep-learning/tree/main/code/llm)。最后用一个 290 万参数的小配置在 Tiny Shakespeare 上用 CPU 训练，和上一篇的 n-gram 语言模型直接对比。[第 13 节](#13-手写反向传播不用-autograd-训练-gpt)像 llm.c 那样不用 autograd，手写每一层的反向传播，并逐层和 PyTorch 对照。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$B$$, $$T$$ | batch 大小、序列长度 | `B`, `T` | |
| $$T_{\max}$$ | 上下文长度（GPT-2 为 1024） | `block_size` | |
| $$V$$ | 词表大小（50257） | `vocab_size` | |
| $$L$$, $$h$$, $$d$$ | 层数、头数、隐藏维度（$$d$$ 即原论文的 $$d_{model}$$） | `n_layer`, `n_head`, `n_embd` | |
| $$d_h = d/h$$ | 每个头的维度（即 Transformer 篇的 $$d_k$$；GPT-2 small 为 64） | `C // n_head`、`hd` | |
| $$x_1, \dots, x_T$$ | 输入 token | `idx` | `[B, T]` |
| $$W_E$$ | token embedding（和输出层共享） | `wte.weight`, `lm_head.weight` | `[V, d]` |
| $$W_P$$ | 位置 embedding | `wpe.weight` | `[T_max, d]` |
| $$x^{(l)}$$ | 第 $$l$$ 层之后的残差流（带上标；带下标的 $$x_t$$ 是 token） | `x` | `[B, T, d]` |
| $$\tilde x$$ | 最终 LayerNorm 的输出 | `xf` | `[B, T, d]` |
| $$Q, K, V$$ | 查询、键、值（按头分开） | `q`, `k`, `v` | `[B, h, T, d_h]` |
| $$z$$ | logits | `logits` | `[B, T, V]` |
| $$\mathcal{L}$$ | 交叉熵损失 | `loss` | 标量 |

## 3. 整体结构

GPT-2 的前向只有四步：查 embedding，过 $$L$$ 个 block，最后一个 LayerNorm，乘以 embedding 矩阵的转置得到 logits（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)）。

<span id="eq-1"></span>

$$
x^{(0)} = W_E[x_{1:T}] + W_P[1{:}T],\qquad
x^{(l)} = \mathrm{Block}_l\big(x^{(l-1)}\big),\qquad
z = \mathrm{LN}_f\big(x^{(L)}\big)\,W_E^\top
\tag{1}
$$

<figure class="gpt-fig">
<svg viewBox="0 0 780 400" role="img" aria-label="GPT-2 的模块结构和参数名">
  <rect x="250" y="355" width="280" height="32" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="390" y="376" text-anchor="middle">wte(idx) + wpe(pos)　→　[B, T, d]</text>
  <rect x="150" y="105" width="480" height="232" rx="10" fill="none" stroke="#98a2b3" stroke-dasharray="5 4"/>
  <text x="620" y="124" text-anchor="end" class="sm">transformer.h[0 … L−1]，共 L 个 Block</text>
  <rect x="250" y="285" width="280" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="390" y="305" text-anchor="middle">ln_1</text>
  <rect x="250" y="240" width="280" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="390" y="255" text-anchor="middle">attn：c_attn（d → 3d）→ 12 头因果注意力</text><text x="390" y="269" text-anchor="middle" class="sm">→ c_proj（d → d）</text>
  <circle cx="390" cy="225" r="9" fill="#fff" stroke="#202124"/><text x="390" y="230" text-anchor="middle">+</text>
  <rect x="250" y="180" width="280" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="390" y="200" text-anchor="middle">ln_2</text>
  <rect x="250" y="135" width="280" height="34" rx="6" fill="#f8ece0" stroke="#b5651d"/>
  <text x="390" y="150" text-anchor="middle">mlp：c_fc（d → 4d）→ GELU</text><text x="390" y="164" text-anchor="middle" class="sm">→ c_proj（4d → d）</text>
  <circle cx="390" cy="120" r="9" fill="#fff" stroke="#202124"/><text x="390" y="125" text-anchor="middle">+</text>
  <path d="M390 355 V317 M390 285 V276 M390 240 V234 M390 216 V212 M390 180 V171 M390 135 V129" stroke="#202124" fill="none"/>
  <path d="M390 330 H200 V225 H381" stroke="#3f7a4f" fill="none" stroke-width="1.6"/>
  <path d="M390 216 H215 V120 H381" stroke="#3f7a4f" fill="none" stroke-width="1.6"/>
  <text x="185" y="285" class="sm" text-anchor="end">残差</text><text x="200" y="170" class="sm" text-anchor="end">残差</text>
  <rect x="250" y="62" width="280" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="390" y="82" text-anchor="middle">transformer.ln_f</text>
  <rect x="250" y="15" width="280" height="32" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/><text x="390" y="36" text-anchor="middle">lm_head（d → V，无偏置）→ [B, T, V]</text>
  <path d="M390 111 V94 M390 62 V49" stroke="#202124" fill="none"/>
  <path d="M530 31 H690 V371 H532" stroke="#b5651d" fill="none" stroke-dasharray="4 3"/>
  <text x="700" y="195" class="sm">同一个</text><text x="700" y="211" class="sm">[V, d] 矩阵</text><text x="700" y="227" class="sm">（权重共享）</text>
</svg>
<figcaption>GPT-2 的结构和参数名（和官方 checkpoint 一致）。每个 block 里有两条残差：注意力和 MLP 的输出都加回宽度为 d 的残差流；LayerNorm 只作用于子层的输入。</figcaption>
</figure>

#### 数值示例：一次前向的张量形状

以 GPT-2 small、batch $$B = 2$$、序列长度 $$T = 8$$ 为例：

| 步骤 | 张量 | 形状 |
|---|---|---|
| 输入 token | `idx` | `[2, 8]`（整数） |
| token embedding + 位置 embedding | `x` | `[2, 8, 768]` |
| 注意力里的 Q、K、V，分成 12 个头 | `q`, `k`, `v` | `[2, 12, 8, 64]` |
| 注意力分数 $$QK^\top/\sqrt{64}$$ | `att` | `[2, 12, 8, 8]`（上三角被掩掉） |
| 注意力输出，12 个头拼回来 | `y` | `[2, 8, 768]` |
| MLP 的中间层 | `c_fc` 的输出 | `[2, 8, 3072]` |
| 12 个 block 之后 | `x` | `[2, 8, 768]`（block 不改变形状） |
| 输出 logits | `logits` | `[2, 8, 50257]` |

整个网络只有在注意力内部、MLP 中间层和最后的 logits（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)）处改变形状，其余都在宽度 768 的**残差流**（residual stream）上做加法。

## 4. 因果自注意力

#### 最小例子：因果注意力

PyTorch 的 `F.scaled_dot_product_attention(..., is_causal=True)` 就是带因果掩码的注意力。下面手写一遍，和它对比，并验证“改变未来的 token 不影响过去的输出”：

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, h, T, dk = 2, 3, 5, 4
q, k, v = (torch.randn(B, h, T, dk) for _ in range(3))

def causal_attention(q, k, v):
    att = q @ k.transpose(-2, -1) / dk ** 0.5                   # [B, h, T, T]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)    # j > i 的位置为 True
    att = att.masked_fill(mask, float("-inf")).softmax(-1)      # 未来的权重变成 0
    return att @ v                                              # [B, h, T, dk]

y1 = causal_attention(q, k, v)
y2 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print((y1 - y2).abs().max())                 # 约 1e-7：两者相同

k2, v2 = k.clone(), v.clone()
k2[:, :, -1] += 10; v2[:, :, -1] += 10       # 只改最后一个位置
y3 = causal_attention(q, k2, v2)
print((y3[:, :, :-1] - y1[:, :, :-1]).abs().max())   # 0：前面的输出完全不变
```

第二个检查就是语言模型能一次前向训练所有位置的原因：位置 $$t$$ 的输出只依赖 $$x_{\le t}$$，用它预测 $$x_{t+1}$$ 不会泄露答案。

**注意力在做什么。** 注意力是 block 里唯一让不同位置交换信息的地方。每个位置 $$i$$ 由自己的向量算出三样东西：查询 $$q_i$$（“我在找什么信息”）、键 $$k_j$$（“我这里有什么信息”）和值 $$v_j$$（“如果你选中我，拿走的内容”）。位置 $$i$$ 用 $$q_i$$ 和每个位置的 $$k_j$$ 做内积，得到“相关程度”的分数，经 softmax（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)）变成加起来等于 1 的权重，再按权重把各位置的 $$v_j$$ 加权平均，作为自己的输出。例如读到 “The cat ... it” 里的 “it” 时，模型可以学会让它的查询和 “cat” 的键内积最大，从而把 “cat” 的信息搬过来。

**因果掩码 $$M$$。** 语言模型预测 $$x_{t+1}$$ 时不能偷看后面的 token，所以位置 $$i$$ 只能关注 $$j \le i$$ 的位置。做法是在 softmax 之前给“未来”的分数加上 $$-\infty$$：$$M_{ij} = 0$$（$$j \le i$$），$$M_{ij} = -\infty$$（$$j > i$$）。$$e^{-\infty} = 0$$，这些位置的权重就严格为 0。$$T = 3$$ 时，第 1 行只看位置 1，第 2 行看 1、2，第 3 行看 1、2、3，分数矩阵的上三角被整个遮掉。

**为什么要多个头。** 一个头只算出一组权重，只能表达一种“该关注谁”的模式。把宽度 $$d$$ 拆成 $$h$$ 个宽 $$d_h = d/h$$ 的头，每个头有自己的 Q、K、V，可以同时关注不同的东西：有的头看前一个 token，有的头找句子的主语，有的头对齐括号。拆分后总计算量和一个宽 $$d$$ 的头相同。

**为什么除以 $$\sqrt{d_h}$$。** 两个 $$d_h$$ 维随机向量的内积，方差随 $$d_h$$ 线性增长。分数太大，softmax 会接近 one-hot，梯度几乎为零。除以 $$\sqrt{d_h}$$ 把分数的方差拉回 1 左右（推导见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）。

**实现。** 注意力层先用**一个**线性层 `c_attn` 同时算出 Q、K、V（$$d \to 3d$$），再分成 $$h$$ 个头，每个头在维度 $$d_h$$ 上独立做带因果掩码的缩放点积注意力，最后拼接并用 `c_proj` 投影回 $$d$$：

<span id="eq-2"></span>

$$
\mathrm{head}_i = \mathrm{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_h}} + M\right)V_i,\qquad
\mathrm{Attn}(x) = \big[\mathrm{head}_1; \dots; \mathrm{head}_h\big]\,W_O
\tag{2}
$$

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # W_Q, W_K, W_V 合成一个矩阵
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)       # W_O
        self.c_proj.RESIDUAL_SCALE = True                      # 初始化时要缩小，见第 7 节
        self.n_head, self.n_embd = cfg.n_head, cfg.n_embd
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)    # 各 [B, T, C]
        # [B, T, C] -> [B, T, h, C/h] -> [B, h, T, C/h]：每个头独立计算
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # 式 (2)：softmax(q k^T / sqrt(d_h) + M) v；GPU 上会自动用 FlashAttention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)      # 拼接各头
        return self.resid_drop(self.c_proj(y))
```

> **易错点**
>
> 1. **分头是 `view` 再 `transpose`，顺序不能反。** `c_attn` 的输出里，同一个头的 64 个维度是连续的，所以先 `view(B, T, h, C/h)` 切出头，再把头的维度换到前面。直接 `view(B, h, T, C/h)` 形状对，但每个“头”拿到的是错乱的数据。
> 2. **拼接前要 `contiguous()`。** `transpose` 之后内存不连续，`view` 会报错；用 `reshape` 也可以。
> 3. **缩放因子是每个头的维度** $$\sqrt{d_h} = 8$$，不是 $$\sqrt{d}$$。
> 4. **dropout**（见[神经网络基础第 8 节](/deep-learning/nn-basics/#8-正则化与-train--eval-模式)）**只在训练时生效。** `F.scaled_dot_product_attention` 不知道模型处于训练还是评估模式，`dropout_p` 要自己按 `self.training` 设置。

## 5. MLP 和 Block

### 5.1 MLP

**MLP 的作用。** 注意力负责在位置之间搬运信息，但它本质上是对各位置 $$v_j$$ 的加权平均，对每个位置向量本身只做线性变换。MLP 对每个位置**独立地**做一次非线性变换（同一组参数用于所有位置），给模型提供“加工”信息的能力。一般认为模型记住的大量事实性知识，主要存在 MLP 的参数里：GPT-2 small 每个 block 的参数里，MLP 占三分之二（$$8d^2$$ 对注意力的 $$4d^2$$）。中间宽度取 $$4d$$ 是原始 Transformer 沿用下来的经验值，先升维再降维，让非线性在更宽的空间里起作用。

**结构。** 两层全连接，中间宽 $$4d$$，激活函数是 GELU（见[神经网络基础第 3.3 节](/deep-learning/nn-basics/#33-常用激活函数)）。GPT-2 当年用的是 GELU 的 tanh 近似，要加载官方权重就得用同一个：

$$
\mathrm{MLP}(x) = \mathrm{GELU}(x W_1 + b_1)\,W_2 + b_2,\qquad
\mathrm{GELU}(u) \approx \tfrac{1}{2}u\Big(1 + \tanh\!\big(\sqrt{2/\pi}\,(u + 0.044715\,u^3)\big)\Big)
$$

```python
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.gelu = nn.GELU(approximate="tanh")      # GPT-2 用的近似形式
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.c_proj(self.gelu(self.c_fc(x))))
```

### 5.2 Block：pre-LN 和残差流

<span id="eq-3"></span>

$$
x \leftarrow x + \mathrm{Attn}\big(\mathrm{LN}_1(x)\big),\qquad
x \leftarrow x + \mathrm{MLP}\big(\mathrm{LN}_2(x)\big)
\tag{3}
$$

```python
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))    # 只归一化子层的输入
        x = x + self.mlp(self.ln_2(x))     # 残差流本身从不归一化
        return x
```

**残差流的视角。** 可以把残差流 $$x$$ 看成一条从输入贯穿到输出的“总线”：每个注意力层和 MLP 层读取总线（经过 LayerNorm），算出一个增量再加回去。注意力负责在**位置之间**搬运信息（这是唯一让不同 token 交流的地方），MLP 在**每个位置内部**做变换。梯度沿着总线上的加法直接传回第一层，这是深层 pre-LN Transformer 容易训练的原因。

## 6. GPT 主体

### 6.1 Embedding、权重共享和前向

**Embedding 是查表。** `nn.Embedding(V, d)` 就是一个 $$V \times d$$ 的矩阵，输入 token id $$j$$，输出第 $$j$$ 行（见[神经网络基础第 13.1 节](/deep-learning/nn-basics/#131-embedding)）。它等价于“one-hot 向量乘以矩阵”，但不需要真的构造 $$V$$ 维的 one-hot。这个矩阵是可训练的参数：训练之后，用法相近的 token 会得到相近的行向量。

**位置 embedding。** 注意力对输入的顺序不敏感：把序列打乱，每个位置得到的加权平均不变（只是跟着换位置）。所以必须把“第几个位置”的信息加进去。原始 Transformer 用固定的正余弦函数；GPT-2 更简单，为 1024 个位置各学一个向量 `wpe`，和 token embedding 相加。代价是长度不能超过 1024，也不能外推到更长的序列；后来的 Llama 改用 RoPE 解决这个问题（[从 GPT-2 到 Llama 第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）。

**为什么输入和输出可以共享一个矩阵。** 输入时，embedding 把 token 映射成向量；输出时，LM head 给每个 token 打分，分数是隐藏向量和该 token 那一行的内积。两者需要的都是“token 的语义向量”：意思相近的 token，输入时应该得到相近的向量，输出时也应该在相似的上下文里得到相近的分数。共享之后参数少了 3860 万，而且低频 token 的输入向量也能从输出端得到梯度。

```python
@dataclass
class GPTConfig:
    block_size: int = 1024    # T_max
    vocab_size: int = 50257   # 256 字节 + 50000 次合并 + <|endoftext|>
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),    # W_E
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),    # W_P：可学习的位置 embedding
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight    # 权重共享：同一个 [V, d] 张量
        self.apply(self._init_weights)                       # 第 7 节

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size
        pos = torch.arange(T, device=idx.device)
        # 式 (1)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))      # [B, T, V]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
```

### 6.2 参数量

实例化 `GPT(GPTConfig())` 并数参数：

```python
n = sum(p.numel() for p in model.parameters())   # 共享的张量只算一次
print(f"{n:,}")                                   # 124,439,808
```

和 [LLM 基础第 5.4 节](/deep-learning/llm-basics/#54-参数量和计算量)手算的结果完全一致。其中 token embedding 占 3860 万（31%），12 个 block 占 8505 万。`model.parameters()` 对共享的张量只返回一次；如果手动把 `wte.weight` 和 `lm_head.weight` 分开相加，会多算 3860 万，得到 1.63 亿。

> **易错点**
>
> 1. **权重共享要共享同一个 `Parameter`，而不是复制数值。** `wte.weight = lm_head.weight` 让两者指向同一个张量，梯度会从输入和输出两条路径累加到它上面。用 `copy_` 复制数值，训练开始后两者就分开了。
> 2. **损失里用 `reshape` 而不是 `view`。** 目标常常是切片 `idx[:, 1:]` 得到的，内存不连续，`view` 会报错。
> 3. **位置 embedding 是学出来的，只有 $$T_{\max}$$ 个。** 输入长度超过 1024 会越界，生成时必须截断（[第 10 节](#10-生成)）。

## 7. 初始化

### 7.1 std 0.02 和残差缩放

GPT-2 的初始化规则：所有线性层和 embedding 的权重用 $$\mathcal{N}(0, 0.02^2)$$，偏置为 0；**写回残差流的两个投影层**（注意力和 MLP 里的 `c_proj`）的标准差再乘以 $$1/\sqrt{2L}$$。

**为什么要缩放。** 残差流是逐层累加的：$$x^{(L)} = x^{(0)} + \sum_{k=1}^{2L} f_k$$，每个 block 贡献两项。如果各项独立、方差都是 $$\sigma^2$$，累加后的方差是 $$2L\sigma^2$$，随层数线性增长。把每一项的标准差缩小 $$\sqrt{2L}$$ 倍，总方差就保持在 $$\sigma^2$$ 量级，和层数无关。

```python
def _init_weights(self, m):
    if isinstance(m, nn.Linear):
        std = 0.02
        if hasattr(m, "RESIDUAL_SCALE"):
            std *= (2 * self.cfg.n_layer) ** -0.5     # 每个 block 往残差流写两次
        nn.init.normal_(m.weight, mean=0.0, std=std)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
```

0.02 约等于 $$1/\sqrt{d}$$ 的量级（$$1/\sqrt{768} = 0.036$$），这是 Xavier 初始化的思路：保持每层输出的方差不随宽度变化（[神经网络基础第 6 节](/deep-learning/nn-basics/#6-参数初始化)）。

### 7.2 检查初始损失

初始化后，模型对下一个 token 的预测应接近均匀分布，损失接近 $$\ln V$$：

```python
idx = torch.randint(0, 50257, (4, 65))
_, loss = model(idx[:, :-1], idx[:, 1:])     # 输入和目标错开一位
print(loss)                                   # 约 10.99，ln(50257) = 10.825
_, wrong = model(idx[:, :-1], idx[:, :-1])    # 忘了错位：目标就是输入本身
print(wrong)                                  # 约 9.95，明显低于 10.8
```

第二行是一个有意思的现象：**忘了错位时，未经训练的模型损失就已经偏低**。因为权重共享，输出层给 token $$j$$ 的分数是 $$\mathrm{LN}_f(x^{(L)})\cdot W_E[j]$$，而残差流里本来就含有输入 token 的 embedding $$W_E[x_t]$$，所以“输出等于输入”天然得分更高。训练时这个漏洞会被迅速利用，损失降得很快，但模型什么也没学到。

## 8. 数据：从原始文本到训练 batch

前面几节写的是模型，模型的输入是一个 `[B, T]` 的整数张量。本节讲这个张量是怎么来的：下载原始文本，分词，存成 token 文件，切分训练集和验证集，训练时每一步取出一个 batch。代码在 [`prepare_data.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/prepare_data.py) 和 [`train_gpt2.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/train_gpt2.py) 的 `DataLoaderLite`，整体做法和 build-nanogpt [[4]](#ref-4) 相同。

<figure class="gpt-fig">
<svg viewBox="0 0 780 250" role="img" aria-label="数据流水线：原始文本、分词、拼接、存盘、取 batch">
  <defs><marker id="dar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#475467"/></marker></defs>
  <rect x="10" y="12" width="132" height="54" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="76" y="35" text-anchor="middle">原始文本</text><text x="76" y="53" text-anchor="middle" class="sm">一篇篇文档</text>
  <rect x="168" y="12" width="132" height="54" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="234" y="35" text-anchor="middle">分词</text><text x="234" y="53" text-anchor="middle" class="sm">文本 → 整数 id</text>
  <rect x="326" y="12" width="132" height="54" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="392" y="35" text-anchor="middle">拼成一条长序列</text><text x="392" y="53" text-anchor="middle" class="sm">每篇前加 EOT</text>
  <rect x="484" y="12" width="132" height="54" rx="6" fill="#f8ece0" stroke="#b5651d"/>
  <text x="550" y="35" text-anchor="middle">存成分片文件</text><text x="550" y="53" text-anchor="middle" class="sm">uint16，第 0 片做验证</text>
  <rect x="642" y="12" width="128" height="54" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="706" y="35" text-anchor="middle">DataLoader</text><text x="706" y="53" text-anchor="middle" class="sm">切出 x 和 y</text>
  <path d="M142 39 H164" stroke="#475467" marker-end="url(#dar)"/><path d="M300 39 H322" stroke="#475467" marker-end="url(#dar)"/><path d="M458 39 H480" stroke="#475467" marker-end="url(#dar)"/><path d="M616 39 H638" stroke="#475467" marker-end="url(#dar)"/>
  <text x="390" y="98" text-anchor="middle" class="sm">token 流（E 表示 &lt;|endoftext|&gt;，a、b、c 是三篇文档的 token）</text>
  <g font-family="SF Mono,Menlo,Consolas,monospace">
    <rect x="110" y="110" width="40" height="30" fill="#fde7e7" stroke="#98a2b3"/><text x="130" y="130" text-anchor="middle" class="mono">E</text>
    <rect x="150" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="170" y="130" text-anchor="middle" class="mono">a1</text>
    <rect x="190" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="210" y="130" text-anchor="middle" class="mono">a2</text>
    <rect x="230" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="250" y="130" text-anchor="middle" class="mono">a3</text>
    <rect x="270" y="110" width="40" height="30" fill="#fde7e7" stroke="#98a2b3"/><text x="290" y="130" text-anchor="middle" class="mono">E</text>
    <rect x="310" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="330" y="130" text-anchor="middle" class="mono">b1</text>
    <rect x="350" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="370" y="130" text-anchor="middle" class="mono">b2</text>
    <rect x="390" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="410" y="130" text-anchor="middle" class="mono">b3</text>
    <rect x="430" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="450" y="130" text-anchor="middle" class="mono">b4</text>
    <rect x="470" y="110" width="40" height="30" fill="#fde7e7" stroke="#98a2b3"/><text x="490" y="130" text-anchor="middle" class="mono">E</text>
    <rect x="510" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="530" y="130" text-anchor="middle" class="mono">c1</text>
    <rect x="550" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="570" y="130" text-anchor="middle" class="mono">c2</text>
    <rect x="590" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="610" y="130" text-anchor="middle" class="mono">c3</text>
    <rect x="630" y="110" width="40" height="30" fill="#fff" stroke="#98a2b3"/><text x="650" y="130" text-anchor="middle" class="mono">…</text>
  </g>
  <path d="M112 152 V160 H428 V152" stroke="#2f5d8a" fill="none" stroke-width="1.6"/>
  <text x="270" y="176" text-anchor="middle">x：一行 T = 8 个 token</text>
  <path d="M152 190 V198 H468 V190" stroke="#b5651d" fill="none" stroke-width="1.6"/>
  <text x="310" y="214" text-anchor="middle">y：同一段错开一位，位置 t 的目标是第 t+1 个 token</text>
  <text x="560" y="176" class="sm">下一行从 b4 开始接着取</text>
  <text x="390" y="240" text-anchor="middle" class="sm">一个窗口可以跨过文档边界；模型看到 E 就知道前面的内容和后面无关</text>
</svg>
<figcaption>数据流水线。所有文档拼成一条 token 流，训练时按固定长度切窗口，没有 padding，每个位置都在预测一个真实的下一个 token。</figcaption>
</figure>

### 8.1 数据集

| | Tiny Shakespeare | WebText（训练原版 GPT-2） | FineWeb-Edu sample-10BT（复现 124M） |
|---|---|---|---|
| 内容 | 莎士比亚剧本节选，单个文本文件 | Reddit 上获得至少 3 个赞的外链网页，去重、去掉维基百科 | 从 Common Crawl 网页中筛出的“有教育价值”的英文网页 |
| 规模 | 1,115,394 个字符（1.1 MB） | 约 800 万篇文档，40 GB | 约 100 亿个 GPT-2 token |
| 能否获取 | 公开，一个链接 | 未公开 | 公开，Hugging Face 上的数据集 |
| 本文的用途 | [第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)的 CPU 实验 | 无 | [第 14 节](#14-复现完整的-gpt-2-124m-需要什么)的完整复现 |

Tiny Shakespeare 的开头是这样的：

```
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.
```

FineWeb-Edu [[7]](#ref-7) 的做法是：先用 Llama-3-70B 给约 45 万个网页的“教育价值”打 0 到 5 分，用这些标注训练一个小分类器，再用分类器给全部 FineWeb 网页打分，保留 3 分及以上的部分。sample-10BT 是其中随机抽出的约 100 亿 token。数据集的每条记录有 `text`、`url`、`score` 等字段，训练只用 `text`。build-nanogpt 选它的原因是质量高：用 100 亿 token 训练的 124M 模型，在 HellaSwag 上就超过了用 WebText 训练的原版 GPT-2。

### 8.2 分词：用 GPT-2 自己的分词器

GPT-2 的分词器是字节级 BPE（原理和代码见 [LLM 基础第 4 节](/deep-learning/llm-basics/#4-分词把文本变成-token)），词表 50257 = 256 个字节 + 50000 次合并 + 1 个特殊 token `<|endoftext|>`（id 50256）。要加载官方权重或者和官方模型比较，必须用同一个分词器。OpenAI 的 `tiktoken` 库提供了它：

```python
import tiktoken
enc = tiktoken.get_encoding("gpt2")
enc.n_vocab                       # 50257
enc.eot_token                     # 50256，即 <|endoftext|>
enc.encode_ordinary("Hello world")         # [15496, 995]：'Hello'、' world'
enc.encode_ordinary(" Hello world")        # [18435, 995]：' Hello'、' world'
enc.encode_ordinary("ROMEO:\nBut, soft!")  # [33676, 4720, 25, 198, 1537, 11, 2705, 0]
                                           # 'ROM' 'EO' ':' '\n' 'But' ',' ' soft' '!'
```

两个现象值得注意：空格属于后面的词（`' world'` 是一个 token），所以开头有没有空格的 “Hello” 是两个不同的 token；网页里少见的大写词 ROMEO 被切成两段。用 GPT-2 的分词器处理 Tiny Shakespeare，训练部分 301,967 个 token、验证部分 36,060 个（各含开头的一个 `<|endoftext|>`），每个 token 平均约 3.3 个字符。在 FineWeb-Edu 的一个 100 万 token 的分片里，有 881 个 `<|endoftext|>`，即平均每篇文档约 1100 个 token。

本文[第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)的小实验没有用 GPT-2 的分词器，而是用了自己训练的 1024 词表 BPE。原因是 embedding 的大小：词表 50257、宽度 192 时，`wte` 一个矩阵就有 965 万参数，是模型其余部分（约 270 万）的三倍多；而 Tiny Shakespeare 用 GPT-2 分词后只有约 34 万个 token，大部分词表项一次都不出现。`prepare_data.py` 两种都支持：

```bash
python prepare_data.py shakespeare                      # GPT-2 分词器（tiktoken）
python prepare_data.py shakespeare --tokenizer bpe1024  # 自己的 BPE，只在训练集上训练
python prepare_data.py fineweb                          # FineWeb-Edu，100 个分片
```

### 8.3 存成 token 文件

分词只做一次，结果存在磁盘上，训练时直接读整数。`prepare_data.py` 里处理 FineWeb-Edu 的核心部分：

```python
def tokenize_doc(doc):
    ids = [eot] + enc.encode_ordinary(doc["text"])     # 每篇文档前面加 <|endoftext|>
    return np.array(ids, dtype=np.uint16)              # GPT-2 的 id 都小于 65536

buf = np.empty(shard_size, dtype=np.uint16)            # 一个分片 1 亿 token
fill, shard = 0, 0
for toks in pool.imap(tokenize_doc, dataset):          # 多进程分词
    while len(toks):                                   # 跨分片的文档拆成两半
        k = min(shard_size - fill, len(toks))
        buf[fill:fill + k] = toks[:k]
        fill, toks = fill + k, toks[k:]
        if fill == shard_size:
            split = "val" if shard == 0 else "train"   # 第 0 片做验证集
            np.save(f"{out}/{split}_{shard:06d}.npy", buf)
            shard, fill = shard + 1, 0
```

这几行里有四个设计选择：

1. **所有文档拼成一条长序列，不做 padding。** 每篇文档长度不同，如果每篇单独补齐到 1024，短文档会浪费大量计算。拼起来之后，每个训练窗口都填满真实的 token。窗口可能跨过文档边界，前面加的 `<|endoftext|>` 告诉模型“前面的内容和后面无关”；GPT-3 论文 [[2]](#ref-2) 明确写了这种打包方式，并且注意力不在文档边界处做额外的掩码，模型自己学会在 `<|endoftext|>` 之后忽略前文。这也是生成时用 `<|endoftext|>` 作为“从头开始写一篇新文档”的提示的原因。
2. **用 uint16 存。** 每个 token 2 字节，100 亿 token 是 20 GB；用 int64 要 80 GB。词表超过 65536 的模型（比如词表 128K 的 Llama 3）要改用 uint32。
3. **分片。** 每片 1 亿 token（200 MB），训练时一次只把一片读进内存，换片时再读下一片。
4. **验证集和训练集不重叠。** FineWeb-Edu 的文档本身是打乱过的，第 0 片当验证集即可。Tiny Shakespeare 是一整部剧本，按位置切：前 90% 的字符训练，后 10% 验证。自己的 BPE 也只在训练部分上训练，验证集对分词器同样是没见过的文本。

最后写一个 `meta.json`，记录分词器、词表大小、`<|endoftext|>` 的 id 和每个分片的 token 数，训练脚本读它来设置 `vocab_size`。Tiny Shakespeare 用 BPE-1024 分词后的结果：训练 411,158 个 token，验证 49,416 个 token；和 [LLM 基础第 9 节](/deep-learning/llm-basics/#9-实验tiny-shakespeare-上的分词和-n-gram-语言模型)用的是同一份分词。

### 8.4 DataLoader：每一步取出一个 batch

训练时，`DataLoaderLite` 从 token 流里连续取 $$BT + 1$$ 个 token，前 $$BT$$ 个排成 `x`，后 $$BT$$ 个排成 `y`，`y` 正好是 `x` 错开一位：

```python
class DataLoaderLite:
    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.pos : self.pos + B * T + 1]   # 多取一个，给最后一个位置当目标
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += B * T                                    # 下一个 batch 接着往后取
        if self.pos + B * T + 1 > len(self.tokens):          # 这一片用完了，换下一片
            self.reset((self.shard + 1) % len(self.shards))
        return x, y
```

以 $$B = 2$$、$$T = 4$$ 为例，`buf` 是 9 个 token $$t_0, \dots, t_8$$：`x` 的两行是 $$(t_0..t_3)$$ 和 $$(t_4..t_7)$$，`y` 的两行是 $$(t_1..t_4)$$ 和 $$(t_5..t_8)$$。顺序读取保证一遍下来每个 token 恰好被训练一次，即一个 epoch。

**顺序读取，还是随机取窗口？** 对 FineWeb-Edu，顺序读取没有问题：文档已经打乱，一步约 50 万个 token，覆盖几百篇不同的文档。对 Tiny Shakespeare 就不一样了：它是一整部按顺序排列的剧本，小实验一步只有 $$32 \times 128 = 4096$$ 个 token，顺序读取时一个 batch 的 32 行全来自同一场戏，相邻几步也来自相邻的场次，梯度高度相关。`DataLoaderLite` 因此还有一个随机模式（`--random_windows`），每一行从当前分片里随机选一个起点。同样的模型训练 300 步：

| 取 batch 的方式 | 第 100 步 | 第 200 步 | 第 300 步 |
|---|---|---|---|
| 顺序读取 | 4.91 | 4.58 | 4.46 |
| 随机窗口 | 4.74 | 4.32 | **4.21** |

数字是整个验证集上的损失（nats / token）。[第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)的实验用随机窗口。

> **易错点**
>
> 1. **要取 $$BT + 1$$ 个 token。** 只取 $$BT$$ 个，最后一个位置没有目标，`view` 也会对不上形状。
> 2. **uint16 读进来要转成 int64。** `nn.Embedding` 和 `F.cross_entropy` 要求 long 类型的下标；直接在 uint16 上做减法之类的运算还会溢出。
> 3. **验证集不能和训练集重叠。** 在同一段文本上随机取窗口分别当训练和验证，验证损失会因为见过的内容而偏低。
> 4. **用 `encode_ordinary` 而不是 `encode`。** 网页里可能真的出现 `<|endoftext|>` 这串字符；`encode_ordinary` 把它当普通文本切分，不会把它变成特殊 token。
> 5. **词表补到 50304 之后（[第 9.3 节](#93-gpu-上的加速手段)），多出的 47 个 id 从不出现在训练数据里。** 训练后它们的概率接近零，但生成时如果采到，分词器找不到对应的字节，要过滤掉。

## 9. 训练

### 9.1 训练配方

GPT-2 论文没有给出完整的训练细节，常用的配方来自 GPT-3 论文 [[2]](#ref-2) 里同尺寸（125M）的设置，build-nanogpt [[4]](#ref-4) 也照此复现：

| 项 | GPT-3 125M 的设置 | 本文的小实验 |
|---|---|---|
| 优化器 | AdamW，$$\beta = (0.9, 0.95)$$，$$\epsilon = 10^{-8}$$ | 相同 |
| 权重衰减 | 0.1，只作用于矩阵（线性层和 embedding 的权重） | 相同 |
| 学习率 | 峰值 $$6\times10^{-4}$$，线性预热后余弦衰减到峰值的 10% | 峰值 $$10^{-3}$$，预热 100 步，余弦到 $$10^{-4}$$ |
| batch 大小 | 约 50 万 token（如 $$512 \times 1024$$） | $$32 \times 128 = 4096$$ token |
| 梯度裁剪 | 全局范数 1.0 | 相同 |
| dropout | 0（数据足够多） | 0.2（数据只有 41 万 token） |

```python
def configure_optimizers(self, weight_decay, lr, betas=(0.9, 0.95)):
    params = [p for p in self.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]       # 权重矩阵和 embedding
    no_decay = [p for p in params if p.dim() < 2]     # 偏置和 LayerNorm 的参数
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8)

def lr_at(step):                                      # 预热 + 余弦
    if step < WARMUP:
        return MAX_LR * (step + 1) / WARMUP
    r = (step - WARMUP) / (STEPS - WARMUP)
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * r))

for step in range(STEPS):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = train_loader.next_batch()                  # y 是 x 错开一位（第 8.4 节）
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
```

这是最小的训练循环，[第 9.2 节](#92-完整的训练循环)把它扩展成完整的训练脚本。

**配方里各项的作用。**

- **AdamW**：给每个参数维护梯度的滑动平均（一阶矩）和梯度平方的滑动平均（二阶矩），用二者之比作为更新方向，各个参数的步长自动适应各自的梯度大小；权重衰减和梯度更新分开做。见[神经网络基础第 7.1 节](/deep-learning/nn-basics/#71-从-sgd-到-adamw)。
- **权重衰减**：每步把权重朝 0 拉一点，防止个别权重变得过大，是一种正则化。
- **学习率预热（warmup）**：训练刚开始时参数是随机的，梯度方向很不可靠，AdamW 的二阶矩估计也还不准，这时用大学习率容易一步把模型推到很差的区域，损失发散。预热让学习率从接近 0 线性增加到峰值。
- **余弦衰减**：训练后期把学习率逐渐降低，让参数在损失的低谷里稳定下来，而不是在谷底附近来回跳。两者的曲线见[神经网络基础第 7.2 节](/deep-learning/nn-basics/#72-学习率调度)。
- **梯度裁剪**：算出所有参数梯度拼成的一个大向量的范数（全局范数），超过 1.0 就把整个梯度按比例缩小到 1.0。偶尔遇到一个异常 batch，梯度突然很大，裁剪可以防止这一步把模型训坏；方向不变，只限制步长。
- **batch 大小**：每一步用来估计梯度的 token 数。越大，梯度的噪声越小，可以用越大的学习率，但每一步越贵。

**为什么 $$\beta_2 = 0.95$$。** 默认的 0.999 让二阶矩估计记住很久以前的梯度，大模型训练中偶尔出现的梯度尖峰之后，更新量会在很长一段时间里失准；0.95 让它更快适应。**为什么不衰减偏置和 LayerNorm。** 它们是一维的缩放和平移，参数很少，衰减它们只会削弱模型的表达能力，起不到正则化（见[神经网络基础第 8.2 节](/deep-learning/nn-basics/#82-正则化l2-与-l1)）作用。

### 9.2 完整的训练循环

上面的循环只够在 CPU 上跑几分钟。真正训练几个小时到几天，还需要梯度累积、混合精度（见[大规模训练篇第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）、定期评估和生成、日志、checkpoint 和断点续训。[`train_gpt2.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/train_gpt2.py) 把这些都放进一个文件，主循环是这样的：

```python
grad_accum = total_batch // (B * T)            # 例：2**19 // (16 * 1024) = 32
for step in range(start, max_steps + 1):
    if step % eval_every == 0:
        evaluate(model, val_loader)            # 固定的一批验证 token，model.eval() + no_grad
    if step > start and step % ckpt_every == 0:
        save(step)                             # 权重、优化器状态、步数、数据位置、随机数状态
    if step % sample_every == 0:
        sample(step)                           # 生成一小段文本，看模型学到了什么
    if step == max_steps:
        break

    opt.zero_grad(set_to_none=True)
    for _ in range(grad_accum):                # 一步更新 = grad_accum 个小 batch
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)              # 前向用 bf16，权重和梯度仍是 fp32
        (loss / grad_accum).backward()         # 梯度在 .grad 里累加
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    opt.step()
    log(step, loss, lr, norm, tokens_per_sec)
```

逐项说明：

**梯度累积。** 124M 的配方要求一步约 50 万个 token（$$2^{19} = 524{,}288$$），一张显卡一次放不下 $$512 \times 1024$$ 的 batch。做法是一次只算 $$B \times T$$ 个 token，连续算 `grad_accum` 次，梯度在 `.grad` 里累加，最后更新一次。因为 `F.cross_entropy` 对 batch 取平均，每次的损失要先除以 `grad_accum`，累加的结果才等于大 batch 的平均梯度。[`train_checks.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/train_checks.py) 在一个小 GPT 上验证了这一点：8 条序列一次算的梯度，和 4 个 2 条序列的小 batch 各除以 4 再累加的梯度，最大差 $$8 \times 10^{-9}$$（浮点误差）；忘了除以 4，梯度的范数正好是 4.000 倍。

**混合精度。** `torch.autocast(dtype=torch.bfloat16)` 让矩阵乘法用 bf16 计算，参数、梯度和优化器状态仍然是 fp32。bf16 的指数位和 fp32 一样多，数值范围相同，小梯度不会像 fp16 那样下溢成零，所以不需要 fp16 训练时的 `GradScaler`。它只改变计算精度：在同一个小 GPT 上，fp32 的损失是 6.9517，bf16 autocast 是 6.9516。RTX 30 系列以后的显卡都支持 bf16。

**评估。** 每隔 `eval_every` 步，在**固定的**一批验证 token 上算平均损失（每次都 `reset()` 到验证集开头），这样不同步数的验证损失可以直接比较。评估前 `model.eval()` 关掉 dropout，评估后 `model.train()` 打开。

**生成。** 每隔 `sample_every` 步用固定的提示和随机种子生成一段文本。损失的数字很抽象，样本能直接看出模型学到了哪一步。比如 Tiny Shakespeare 上第 300 步的样本已经有“角色名、冒号、换行”的格式，但大多数词还拼不对。

**checkpoint 和断点续训。** 训练几天，中途断电或者被抢占是常事。checkpoint 要存的不只是权重：

| 存什么 | 为什么 |
|---|---|
| 模型权重 | 训练的结果本身 |
| 优化器状态 | AdamW 的一阶、二阶矩，丢了相当于重新预热 |
| 步数 | 学习率调度要从这一步接着算 |
| DataLoader 的位置（第几片、第几个 token）和它的随机数状态 | 否则续训时会重复训练已经见过的数据 |
| 全局随机数状态 | dropout 等随机操作可以复现 |

在 Tiny Shakespeare 上的检查：训练 300 步存 checkpoint，退出后用 `--resume` 重新启动，第 300 步的验证损失和退出前完全相同（4.4499），之后接着训练。

**日志。** 每 10 步打印一行，同时写进 `log.txt`：

```
step    200 | loss 4.3487 | lr 9.94e-04 | norm 0.60 | 638 ms | 6,419 tok/s
```

训练时主要看这几个数：

| 数字 | 正常的样子 | 不正常时先查什么 |
|---|---|---|
| 第 0 步的损失 | 约 $$\ln V$$（[第 7.2 节](#72-检查初始损失)） | 初始化、错位 |
| 训练损失 | 稳定下降，偶尔小的尖峰 | 学习率太大；数据里有大量重复或乱码 |
| 训练和验证损失的差 | 数据多时几乎为零 | 差距越来越大是过拟合；验证损失比训练还低很多，查数据泄露或掩码（[第 12.3 节](#123-反例去掉因果掩码)） |
| 梯度范数 `norm` | 预热后在 1 附近或以下，缓慢变化 | 持续很大或剧烈跳动，说明训练不稳定 |
| 每秒 token 数 | 稳定 | 突然变慢，多半是数据读取或换片太慢 |

整个脚本支持 CUDA、Apple 的 MPS 和 CPU，在 GPU 上自动打开 TF32 和 bf16。用法：

```bash
cd code/llm
python prepare_data.py shakespeare --tokenizer bpe1024
python train_gpt2.py --data ../data/shakespeare_bpe1024 --preset tiny --random_windows
```

`--preset tiny` 是[第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)的小配置，`--preset gpt2-124m` 是完整的 124M 配方（[第 14 节](#14-复现完整的-gpt-2-124m-需要什么)）；命令行参数可以覆盖其中任何一项。

### 9.3 GPU 上的加速手段

在 GPU 上训练真正的 124M 模型时，build-nanogpt 依次加入了下面这些手段，每一项都不改变模型的数学，只改变计算方式：

| 手段 | 做法 | 作用 |
|---|---|---|
| TF32 / BF16 混合精度 | `torch.set_float32_matmul_precision("high")`、`torch.autocast(dtype=torch.bfloat16)` | 矩阵乘法用 tensor core，速度数倍 |
| `torch.compile` | 编译整个模型 | 融合逐元素操作，减少显存读写 |
| FlashAttention | `F.scaled_dot_product_attention` 自动选择 | 注意力不再把 $$T \times T$$ 的矩阵写回显存，见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention) |
| 词表补到 50304 | 50304 = 128 × 393，多出的 47 个 token 从不出现 | CUDA kernel 对 2 的幂的倍数更高效 |
| 梯度累积 | 多个小 batch 的梯度相加再更新一次 | 显存不够时也能用 50 万 token 的 batch |
| 多卡数据并行（DDP） | 每张卡算一部分 batch，梯度 all-reduce | 见[大规模训练篇第 5 节](/deep-learning/large-scale-training/#5-数据并行ddp) |

> **易错点**
>
> 1. **梯度累积时损失要除以累积步数。** `F.cross_entropy` 默认取平均；直接把 $$k$$ 个小 batch 的损失 `backward()` 累加，梯度是大 batch 的 $$k$$ 倍（[第 9.2 节](#92-完整的训练循环)的检查里正好是 4.000 倍）。
> 2. **权重共享的参数只能出现在一个优化器组里。** 按 `dim()` 分组时它只出现一次；如果按模块名分组，可能把同一个张量放进两组，PyTorch 会报错。
> 3. **评估时调用 `model.eval()`**，否则 dropout 仍然生效，验证损失偏高；评估完再 `model.train()`。

## 10. 生成

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    for _ in range(max_new_tokens):
        logits, _ = self(idx[:, -self.cfg.block_size:])      # 超过上下文长度就丢掉最早的 token
        logits = logits[:, -1, :] / temperature              # 只取最后一个位置
        if top_k is not None:
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits[logits < kth] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        if top_p is not None:
            sp, si = probs.sort(dim=-1, descending=True)
            sp[sp.cumsum(-1) - sp > top_p] = 0
            probs = torch.zeros_like(probs).scatter(-1, si, sp)
            probs = probs / probs.sum(-1, keepdim=True)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return idx
```

各个解码策略的含义见 [LLM 基础第 6 节](/deep-learning/llm-basics/#6-生成解码策略)。这个实现每步都把整段前文重新算一遍，生成 $$n$$ 个 token 的计算量是 $$O(n^2)$$ 次 token 前向；实际系统用 KV Cache 把前文的 K、V 存起来，每步只算新 token，实现见[从 GPT-2 到 Llama 第 7.1 节](/deep-learning/gpt2-to-llama/#71-kv-cache生成时不重复计算)。

## 11. 加载官方权重

因为模块名和官方 checkpoint 一致，加载权重基本上就是按名字复制。唯一的坑是：OpenAI 的原始实现（TensorFlow 写的，Hugging Face 照搬了它的权重格式）用的是一个叫 `Conv1D` 的层。它名字叫卷积，实际上就是全连接层（核大小为 1 的一维卷积，对每个位置做同样的线性变换），它的权重形状是 `[in, out]`，和 `nn.Linear` 的 `[out, in]` 相反，四类矩阵要转置：

```python
@classmethod
def from_pretrained(cls, name="gpt2"):
    from transformers import GPT2LMHeadModel
    sizes = {"gpt2": (12, 12, 768), "gpt2-medium": (24, 16, 1024),
             "gpt2-large": (36, 20, 1280), "gpt2-xl": (48, 25, 1600)}
    L, H, D = sizes[name]
    model = cls(GPTConfig(n_layer=L, n_head=H, n_embd=D))
    sd = model.state_dict()
    sd_hf = GPT2LMHeadModel.from_pretrained(name).state_dict()
    transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight",
                  "mlp.c_proj.weight")
    for k, v in sd_hf.items():
        if k.endswith(".attn.masked_bias") or k.endswith(".attn.bias"):
            continue                                   # 这两个是保存下来的因果掩码，不是参数
        with torch.no_grad():
            sd[k].copy_(v.t() if k.endswith(transposed) else v)
    return model
```

> **易错点**
>
> 1. **`c_attn.weight` 是 $$768 \times 2304$$，转不转置形状都对不上，容易发现；但 `attn.c_proj.weight` 是 $$768 \times 768$$ 的方阵，忘了转置不会报错**，只是输出全错。要按名字转置，不能靠“形状不对再转”。
> 2. Hugging Face 的 checkpoint 里 `attn.bias` 不是偏置，而是一个下三角的掩码缓冲区，要跳过。

**验证。** 在一台 MacBook 的 CPU 上（PyTorch 2.8、transformers 4.57）用上面的 `from_pretrained` 加载官方 124M 权重，和 Hugging Face 自己的 `GPT2LMHeadModel` 对同一个提示 “Hello, I'm a language model,” 做前向，整个过程约 13 秒：

| 检查项 | 结果 |
|---|---|
| 参数量 | 124,439,808 |
| 两个实现的 logits 最大差 | **0.0**（逐位相同） |
| 每个位置的 argmax 是否一致 | 是 |
| 一段普通英文上的损失 | 3.22 nats / token |

用本文的 `generate`（top-k 50）续写同一个提示，其中两条：

```
Hello, I'm a language model, so I can make sense of this syntax and do other things.

In languages like Swift and C#, the last two operators are the most
```

```
Hello, I'm a language model, a tool, a kind of humanist. In this case, I'm just
a person who wants to give a new generation of students a new look
```

logits 逐位相同，说明结构、模块顺序、GELU 的近似形式、LayerNorm 的 $$\epsilon$$、权重共享和转置全部和官方一致。

## 12. 实验：在 Tiny Shakespeare 上训练小 GPT

### 12.1 设置

数据的准备方法见[第 8 节](#8-数据从原始文本到训练-batch)，数据和分词器与 [LLM 基础第 9 节](/deep-learning/llm-basics/#9-实验tiny-shakespeare-上的分词和-n-gram-语言模型)完全相同：Tiny Shakespeare，前 90% 训练（41.1 万个 token）、后 10% 验证（4.9 万个 token），自己训练的字节级 BPE，词表 1024。模型就是上面的 `GPT` 类，只换一个小配置：

| $$L$$ | $$h$$ | $$d$$ | $$T_{\max}$$ | 参数量 | batch | 步数 | dropout |
|---|---|---|---|---|---|---|---|
| 6 | 6 | 192 | 128 | 289 万 | 32 × 128 token | 2000 | 0.2 |

训练配方见[第 9.1 节](#91-训练配方)，batch 用随机窗口取（[第 8.4 节](#84-dataloader每一步取出一个-batch)），CPU（4 线程）上约 18 分钟。验证损失在整个验证集上计算，并换算成每字符比特数（bpc），和上一篇的 n-gram 直接比较。

![小 GPT 在 Tiny Shakespeare 上的训练曲线](/deep-learning/assets/gpt2-from-scratch/train_curve.png)

### 12.2 结果

| 模型 | 参数量 | 验证集损失（nats / token） | 验证集 bpc |
|---|---|---|---|
| 均匀分布（$$\ln 1024$$） | 0 | 6.93 | 4.44 |
| 最好的 n-gram（BPE 2-gram，[LLM 基础第 9.2 节](/deep-learning/llm-basics/#92-n-gram-语言模型)） | 计数表 | | 2.63 |
| **小 GPT，2000 步** | 289 万 | **3.44** | **2.20** |

用[第 9.2 节](#92-完整的训练循环)的完整脚本 `train_gpt2.py --preset tiny --random_windows` 重跑一遍，第 2000 步的验证损失是 3.437（2.20 bpc），和上表一致。这次运行在第 1040 步左右被意外中断，用 `--resume` 从第 1000 步的 checkpoint 接着训练：续训后第 1000 步的验证损失和中断前完全相同（3.6537），之后正常下降。

1. **GPT 在第 300 到 400 步之间超过了最好的 n-gram**（每 100 步评估一次，验证集第 300 步 2.65 bpc，第 400 步 2.55 bpc），最终把每字符比特数从 2.63 降到 2.20，同样的文本少用约 16% 的比特。n-gram 一旦看更长的上下文就过拟合（见[神经网络基础第 8.1 节](/deep-learning/nn-basics/#81-欠拟合过拟合与泛化)）；GPT 用 128 个 token 的上下文，验证损失仍然一路下降。差别在于参数共享：相似的上下文得到相似的表示，没在训练集里出现过的组合也能给出合理的预测。
2. **训练损失和验证损失接近**（最后约 3.26 和 3.44）。数据只有 41 万个 token，模型过了约 20 遍数据，dropout 0.2 让过拟合保持在较小的程度。
3. **还没有收敛。** 验证损失在最后几百步仍在缓慢下降，更多步数或更大的模型还能继续改进；这里受 CPU 时间限制停在 2000 步。

从 “ROMEO:\n” 开始生成 150 个 token（截取开头）：

**温度**（见[LLM 基础第 6.3 节](/deep-learning/llm-basics/#63-温度)）**0.8：**

```
ROMEO:
All the house, who is my bold, and fled draw's bound
To return to myself.

ROMEO:
Speak, I am not.

PARIS:
Sir, I will contraw thy servant!
Are you a gentlemen, I am a power,
```

**温度 1.0，top-p**（见[LLM 基础第 6.4 节](/deep-learning/llm-basics/#64-top-k-和-top-p)）**0.9：**

```
ROMEO:
All the house with a grave as delivers,
Against thou shalt ready, but what I
Do God a wish for him; be call'd thee from
To so castivate: if that feelesses it knowled me?

LADY CAPULET:
To see how Edward?
```

**温度 0.3：**

```
ROMEO:
I am a little little, and nothing
As I am a mind of a boot;
And, as I am awake, as I may not be
Alas, that I could nothing, I'll not be
...
GLOUCESTER:
I'll not be so.

LADY ANNNNE:
I am not as I am not,
```

和上一篇 n-gram 的样本相比，GPT 学会了剧本的**长程格式**：角色名独占一行、以冒号结尾，台词按诗行断开，角色之间空一行。这些规律跨越几十个 token，n-gram 的 2–4 个 token 的上下文学不到。用词仍然有很多拼错和不通顺的地方（`contraw`、`feelesses`），这是 290 万参数和 41 万 token 的上限。温度的作用也比 n-gram 上清楚得多：0.3 时反复出现 “I'll not”、“I am not”，进入重复；1.0 加 top-p 时用词更丰富，但更容易出现生造的词。

### 12.3 反例：去掉因果掩码

同样的模型和配方，只把 `is_causal=True` 改成 `False`，训练 1000 步（图中橙色曲线）：

- 前 400 步，损失和正常模型几乎一样：模型还没有学会“看下一个位置”；
- **第 400 到 500 步之间，训练和验证损失突然从 3.4 掉到 0.1 以下**，最终约 0.03。模型发现了捷径：位置 $$t$$ 的目标 $$x_{t+1}$$ 就在输入里，直接注意过去抄过来即可。验证损失同样接近零，因为评估时也没有掩码，捷径照样可用；
- **生成完全失败。** 三种采样设置都只输出 `ROMEO:\nROMEO:\nROMEO:...`。生成时最后一个位置的“下一个 token”还不存在，模型学会的只有“抄下一个位置”，没有学会预测。

这个现象说明，**训练损失低得不正常，往往是信息泄露，而不是模型很强**。它的验证损失也很低，所以只看验证损失发现不了问题，必须看生成结果，或者检查掩码。

## 13. 手写反向传播：不用 autograd 训练 GPT

前面所有代码都只写了前向，梯度由 PyTorch 的 autograd（自动求导，见[神经网络基础第 5.2 节](/deep-learning/nn-basics/#52-autograd-的几个行为)）自动算出。本节把 GPT-2 每一层的**反向传播**也亲手写出来：推导公式，用 NumPy 实现，再逐层和 autograd 对照。这正是 llm.c [[5]](#ref-5) 的做法，它用 C 和 CUDA 写出了 GPT-2 每一层的前向和反向，完全不依赖 PyTorch。

### 13.1 为什么要手写反向传播

**背景。** 反向传播（backpropagation）是用链式法则从损失出发、逐层往回计算梯度的算法，它的基本原理和一个两层 MLP 的完整推导见[神经网络基础第 5.1 节](/deep-learning/nn-basics/#51-计算图和链式法则)，一个最小的标量 autograd 见[第 5.4 节](/deep-learning/nn-basics/#54-从零实现一个最小的-autograd)。那里的例子只有线性层、ReLU 和交叉熵。GPT-2 里还有三种运算没有出现过：**LayerNorm**（每个位置的向量减均值、除以标准差）、**注意力里的 softmax**（每一行的概率互相耦合）和 **GELU**。它们的梯度不像 ReLU 那样一眼就能写出来，正是本节的重点。

**为什么要自己写。** 实际训练当然用 autograd，手写的意义在于理解：

1. **知道 autograd 在做什么。** 调用 `loss.backward()` 时，PyTorch 为每个运算调用的正是下面这样的反向函数。写过一遍，就清楚梯度在每一层是怎样流动、在哪里分叉和汇合的。
2. **理解显存从哪里来。** 反向时每一层都要用到前向的中间结果（例如 LayerNorm 的归一化输出、注意力的概率矩阵），所以前向必须把它们存下来。这些“缓存”就是训练时**激活值**（activation）占用的显存，它随 batch、序列长度和层数增长；[大规模训练篇第 3.4 节](/deep-learning/large-scale-training/#34-激活重计算)的激活重计算，就是不存一部分缓存、反向时重新算一遍。
3. **能写高效的融合算子。** FlashAttention（见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention)）、llm.c 的 CUDA kernel 都要自己写反向，因为它们把多个运算合成一个，autograd 无法自动处理。

**本节的结构。** 先讲每一层统一的接口（第 13.2 节），然后从输出往输入，依次推导交叉熵（第 13.3 节）、GELU（第 13.4 节）、LayerNorm（第 13.5 节）、注意力（第 13.6 节）的反向，再处理残差和 embedding（第 13.7 节），最后把它们拼成整个 GPT，和 autograd 逐个参数对照，并用手写的梯度从头训练一个小模型（第 13.8 节）。完整代码在仓库的 [`code/llm/gpt2_numpy.py`](https://github.com/chaowang15/deep-learning/blob/main/code/llm/gpt2_numpy.py)。

### 13.2 每一层的接口：前向存缓存，反向收梯度

**向量-雅可比积。** 链式法则 $$\frac{\partial\mathcal{L}}{\partial x} = \frac{\partial\mathcal{L}}{\partial y}\frac{\partial y}{\partial x}$$ 中，$$\partial y/\partial x$$ 是**雅可比矩阵**（第 $$(i, j)$$ 个元素是 $$\partial y_i/\partial x_j$$，见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)）。GPT-2 的 logits 有 $$B \times T \times V$$ 个元素，雅可比矩阵大得根本存不下。好在从来不需要它本身，只需要“上游梯度乘以雅可比”这个乘积，即**向量-雅可比积**（vector-Jacobian product）。每一层的反向函数就是直接写出这个乘积的公式，不构造矩阵。

记号：对任意张量 $$a$$，用 $$\bar a$$ 表示 $$\partial\mathcal{L}/\partial a$$，形状和 $$a$$ 相同（代码里写作 `da`）。于是每一层是一对函数：

| 函数 | 输入 | 输出 |
|---|---|---|
| `*_forward` | 层的输入 $$x$$、参数 | 输出 $$y$$，缓存 `cache`（反向要用的中间结果） |
| `*_backward` | 上游梯度 $$\bar y$$、`cache` | 输入梯度 $$\bar x$$，参数梯度 |

**线性层**是最简单的例子。$$y = xW^\top + b$$，其中 $$x$$ 的形状是 $$[B, T, d_{\text{in}}]$$，$$W$$ 是 `nn.Linear` 的布局 $$[d_{\text{out}}, d_{\text{in}}]$$。把 $$B \times T$$ 个位置展平成 $$N = BT$$ 行后，它就是[神经网络基础第 5.1 节](/deep-learning/nn-basics/#51-计算图和链式法则)表格里的两条规则：

<span id="eq-4"></span>

$$
\bar x = \bar y\,W,\qquad
\bar W = \bar y^\top x,\qquad
\bar b = \sum_{n=1}^{N}\bar y_n
\tag{4}
$$

这里 $$\bar y^\top x$$ 是 $$[d_{\text{out}}, N] \times [N, d_{\text{in}}]$$，对所有位置求和：同一个 $$W$$ 作用在每个位置上，每个位置都贡献一份梯度。

```python
def linear_forward(x, w, b):
    return x @ w.T + b, (x, w)                 # 缓存输入 x，反向算 dW 要用

def linear_backward(dy, cache):
    x, w = cache
    x2, dy2 = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])   # [N, ·]
    dw = dy2.T @ x2                            # 式 (4)：对所有位置求和
    db = dy2.sum(0)
    dx = dy @ w
    return dx, dw, db
```

<figure class="gpt-fig">
<svg viewBox="0 0 780 250" role="img" aria-label="一个 pre-LN block 的前向和反向">
  <text x="20" y="16" class="sm">前向（左 → 右），每一步把反向要用的中间结果存进缓存</text>
  <g>
    <rect x="20" y="50" width="70" height="34" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="55" y="72" text-anchor="middle">x</text>
    <rect x="120" y="50" width="70" height="34" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="155" y="72" text-anchor="middle">ln_1</text>
    <rect x="220" y="50" width="70" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="255" y="72" text-anchor="middle">c_attn</text>
    <rect x="320" y="50" width="90" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="365" y="72" text-anchor="middle">注意力</text>
    <rect x="440" y="50" width="70" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="475" y="72" text-anchor="middle">c_proj</text>
    <circle cx="560" cy="67" r="11" fill="#fff" stroke="#202124"/><text x="560" y="72" text-anchor="middle">+</text>
    <rect x="610" y="50" width="150" height="34" rx="6" fill="#f8ece0" stroke="#b5651d"/><text x="685" y="72" text-anchor="middle">MLP 半个 block</text>
    <path d="M90 67 H118" stroke="#202124" fill="none" marker-end="url(#ar)"/><path d="M190 67 H218" stroke="#202124" fill="none" marker-end="url(#ar)"/><path d="M290 67 H318" stroke="#202124" fill="none" marker-end="url(#ar)"/><path d="M410 67 H438" stroke="#202124" fill="none" marker-end="url(#ar)"/><path d="M510 67 H547" stroke="#202124" fill="none" marker-end="url(#ar)"/><path d="M571 67 H608" stroke="#202124" fill="none" marker-end="url(#ar)"/>
    <path d="M55 50 V36 H560 V54" stroke="#3f7a4f" fill="none" stroke-width="1.6"/>
    <text x="300" y="31" class="sm" fill="#3f7a4f">残差：x 原样送到加号</text>
  </g>
  <g>
    <rect x="120" y="110" width="70" height="26" rx="5" fill="#fff" stroke="#98a2b3" stroke-dasharray="4 3"/><text x="155" y="127" text-anchor="middle" class="mono">x̂, rstd</text>
    <rect x="220" y="110" width="70" height="26" rx="5" fill="#fff" stroke="#98a2b3" stroke-dasharray="4 3"/><text x="255" y="127" text-anchor="middle" class="mono">输入 a</text>
    <rect x="320" y="110" width="90" height="26" rx="5" fill="#fff" stroke="#98a2b3" stroke-dasharray="4 3"/><text x="365" y="127" text-anchor="middle" class="mono">q, k, v, P</text>
    <rect x="440" y="110" width="70" height="26" rx="5" fill="#fff" stroke="#98a2b3" stroke-dasharray="4 3"/><text x="475" y="127" text-anchor="middle" class="mono">输入 y</text>
    <path d="M155 84 V108 M255 84 V108 M365 84 V108 M475 84 V108" stroke="#98a2b3" fill="none" stroke-dasharray="3 3"/>
    <text x="560" y="127" class="sm">缓存</text>
  </g>
  <text x="20" y="168" class="sm">反向（右 → 左，同样的模块调用各自的 backward），每一步读缓存，把上游梯度变成输入梯度；加号把梯度原样复制给两条路，分叉处把两份梯度相加</text>
  <g>
    <rect x="20" y="185" width="70" height="34" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="55" y="207" text-anchor="middle">dx</text>
    <rect x="120" y="185" width="70" height="34" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="155" y="207" text-anchor="middle">ln_1</text>
    <rect x="220" y="185" width="70" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="255" y="207" text-anchor="middle">c_attn</text>
    <rect x="320" y="185" width="90" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="365" y="207" text-anchor="middle">注意力</text>
    <rect x="440" y="185" width="70" height="34" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="475" y="207" text-anchor="middle">c_proj</text>
    <circle cx="560" cy="202" r="11" fill="#fff" stroke="#202124"/><text x="560" y="207" text-anchor="middle">+</text>
    <rect x="610" y="185" width="150" height="34" rx="6" fill="#f8ece0" stroke="#b5651d"/><text x="685" y="207" text-anchor="middle">来自上一层的梯度</text>
    <path d="M608 202 H573" stroke="#b42318" fill="none" marker-end="url(#ar2)"/><path d="M549 202 H512" stroke="#b42318" fill="none" marker-end="url(#ar2)"/><path d="M438 202 H412" stroke="#b42318" fill="none" marker-end="url(#ar2)"/><path d="M318 202 H292" stroke="#b42318" fill="none" marker-end="url(#ar2)"/><path d="M218 202 H192" stroke="#b42318" fill="none" marker-end="url(#ar2)"/><path d="M118 202 H92" stroke="#b42318" fill="none" marker-end="url(#ar2)"/>
    <path d="M560 213 V236 H55 V221" stroke="#3f7a4f" fill="none" stroke-width="1.6" marker-end="url(#ar3)"/>
    <text x="300" y="248" class="sm" fill="#3f7a4f">残差：梯度原样直达 x，再与 ln_1 一路传回的梯度相加</text>
  </g>
  <defs>
    <marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#202124"/></marker>
    <marker id="ar2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#b42318"/></marker>
    <marker id="ar3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#3f7a4f"/></marker>
  </defs>
</svg>
<figcaption>注意力那半个 block 的前向和反向。前向存下的缓存（虚线框）就是训练时激活值占用的显存。</figcaption>
</figure>

### 13.3 softmax + 交叉熵

**是什么。** 损失是所有 $$N = BT$$ 个位置的交叉熵（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-交叉熵与-one-hot)）的平均。对一个位置，logits $$z \in \mathbb{R}^V$$，$$p = \operatorname{softmax}(z)$$，目标 token 是 $$y$$：

$$
\ell = -\log p_y,\qquad p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

**先推 softmax 的雅可比。** softmax 的每个输出都依赖所有输入（分母里有所有 $$z_j$$），所以它不是逐元素运算。对 $$p_i = e^{z_i}/S$$（$$S = \sum_k e^{z_k}$$）用商的求导法则：

$$
\frac{\partial p_i}{\partial z_j}
= \frac{\mathbb{1}[i=j]\,e^{z_i}S - e^{z_i}e^{z_j}}{S^2}
= p_i\big(\mathbb{1}[i=j] - p_j\big)
$$

因此给定上游梯度 $$\bar p$$，

<span id="eq-5"></span>

$$
\bar z_j = \sum_i \bar p_i\,\frac{\partial p_i}{\partial z_j}
= p_j\Big(\bar p_j - \sum_i \bar p_i\,p_i\Big)
\tag{5}
$$

即“每个元素的梯度减去它们按 $$p$$ 加权的平均，再乘以 $$p$$”。[第 13.6 节](#136-因果自注意力)的注意力会直接用到这个公式。

**再接上交叉熵。** $$\ell = -\log p_y$$ 只依赖 $$p_y$$，所以 $$\bar p_i = -\mathbb{1}[i=y]/p_y$$。代入式 (5)：$$\sum_i \bar p_i p_i = -1$$，于是 $$\bar z_j = p_j\big(-\mathbb{1}[j=y]/p_j + 1\big) = p_j - \mathbb{1}[j=y]$$。对 $$N$$ 个位置取平均，再除以 $$N$$：

<span id="eq-6"></span>

$$
\bar z = \frac{1}{N}\big(p - \operatorname{onehot}(y)\big)
\tag{6}
$$

这和[神经网络基础第 5.1 节](/deep-learning/nn-basics/#51-计算图和链式法则)分类问题的结论相同，只是这里的“样本”是 $$B \times T$$ 个位置。实现时把 softmax 和交叉熵合在一起算，直接用式 (6)，既省去 $$1/p_y$$ 这个在 $$p_y$$ 很小时数值不稳定的中间量，也不用存 $$V$$ 维的 $$\bar p$$。

```python
def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)         # 减去最大值，防止 exp 溢出；结果不变
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)

def cross_entropy_forward(logits, targets):    # logits [B, T, V], targets [B, T]
    B, T, V = logits.shape
    p = softmax(logits)
    loss = -np.log(p.reshape(-1, V)[np.arange(B * T), targets.reshape(-1)]).mean()
    return loss, (p, targets)

def cross_entropy_backward(cache):
    p, targets = cache
    B, T, V = p.shape
    dlogits = p.copy().reshape(-1, V)
    dlogits[np.arange(B * T), targets.reshape(-1)] -= 1.0      # 式 (6)：p - onehot
    return (dlogits / (B * T)).reshape(B, T, V)                # 除以位置数 N = BT
```

**输出层和权重共享。** logits 是 $$z = \tilde x\,W_E^\top$$（$$\tilde x$$ 是最终 LayerNorm 的输出，见[第 6.1 节](#61-embedding权重共享和前向)）。按式 (4)，$$\bar{\tilde x} = \bar z\,W_E$$，输出层对 $$W_E$$ 的梯度是 $$\bar z^\top \tilde x$$。因为 $$W_E$$ 同时是 token embedding，它在输入端还会收到一份梯度（[第 13.7 节](#137-残差和-embedding梯度的分叉与汇合)），两份**相加**才是 $$W_E$$ 的总梯度。

### 13.4 GELU

**是什么。** GELU 是 MLP 中间的激活函数（见[神经网络基础第 3.3 节](/deep-learning/nn-basics/#33-常用激活函数)），GPT-2 用它的 tanh 近似（[第 5.1 节](#51-mlp)）。它逐元素作用，所以雅可比是对角矩阵，反向就是“上游梯度乘以导数”：$$\bar u = \bar y \odot \mathrm{GELU}'(u)$$。

**求导。** 记 $$c = \sqrt{2/\pi}$$，$$s(u) = c\,(u + 0.044715\,u^3)$$，$$t = \tanh s(u)$$，则 $$\mathrm{GELU}(u) = \tfrac12 u(1+t)$$。用乘积法则，以及 $$\tanh' = 1 - \tanh^2$$：

<span id="eq-7"></span>

$$
\mathrm{GELU}'(u) = \tfrac12(1+t) + \tfrac12\,u\,(1-t^2)\,c\,(1 + 3\times0.044715\,u^2)
\tag{7}
$$

第一项是“把 $$t$$ 当常数”时的导数，第二项来自 $$t$$ 本身随 $$u$$ 的变化。和 ReLU 不同，GELU 在负半轴也有一点梯度，且处处光滑。

```python
C_GELU = math.sqrt(2.0 / math.pi)

def gelu_forward(x):
    t = np.tanh(C_GELU * (x + 0.044715 * x ** 3))
    return 0.5 * x * (1.0 + t), (x, t)                         # 缓存 x 和 tanh 的值

def gelu_backward(dy, cache):
    x, t = cache
    ds_dx = C_GELU * (1.0 + 3 * 0.044715 * x ** 2)
    return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * ds_dx)   # 式 (7)
```

### 13.5 LayerNorm

**是什么。** LayerNorm（见[神经网络基础第 11.1 节](/deep-learning/nn-basics/#111-四种归一化)）对每个位置的 $$d$$ 维向量单独归一化，再做逐维的缩放和平移。对一个位置的向量 $$x \in \mathbb{R}^d$$：

$$
\begin{aligned}
&\mu = \frac1d\sum_{j} x_j,\qquad
\sigma^2 = \frac1d\sum_{j}(x_j-\mu)^2,\qquad
r = \frac{1}{\sqrt{\sigma^2+\epsilon}},\\
&\hat x = (x-\mu)\,r,\qquad
y = \gamma\odot\hat x + \beta
\end{aligned}
$$

其中 $$\gamma$$、$$\beta$$ 是可学习参数（代码里是 `ln.weight`、`ln.bias`），$$r$$ 是标准差的倒数（代码里叫 `rstd`）。注意 $$\sigma^2$$ 除以 $$d$$ 而不是 $$d-1$$，和 PyTorch 一致。

**为什么它的反向不简单。** $$\mu$$ 和 $$\sigma^2$$ 都由整个向量算出，所以改动任一个 $$x_j$$，所有 $$\hat x_i$$ 都会变。反向时要把这三条路径（直接、经过 $$\mu$$、经过 $$\sigma^2$$）的影响都算进去。

**推导。** 参数的梯度很直接：$$y_i = \gamma_i\hat x_i + \beta_i$$，所以对所有位置求和，

$$
\bar\gamma = \sum_{n} \bar y_n \odot \hat x_n,\qquad \bar\beta = \sum_n \bar y_n
$$

对输入，先记 $$g = \bar y \odot \gamma$$，它就是 $$\bar{\hat x}$$。再求 $$\partial\hat x_i/\partial x_j$$。三个基本导数是 $$\partial\mu/\partial x_j = 1/d$$；$$\partial\sigma^2/\partial x_j = \frac2d(x_j-\mu)$$（求和里 $$\mu$$ 的变化项是 $$-\frac2d\sum_k(x_k-\mu)\cdot\frac1d = 0$$）；以及

$$
\frac{\partial r}{\partial x_j} = -\tfrac12(\sigma^2+\epsilon)^{-3/2}\cdot\frac2d(x_j-\mu) = -\frac{r^3(x_j-\mu)}{d}
$$

于是，对 $$\hat x_i = (x_i - \mu)\,r$$ 用乘积法则：

$$
\frac{\partial\hat x_i}{\partial x_j}
= r\Big(\mathbb{1}[i=j] - \frac1d\Big) - (x_i-\mu)\frac{r^3(x_j-\mu)}{d}
= r\Big(\mathbb{1}[i=j] - \frac1d - \frac{\hat x_i\hat x_j}{d}\Big)
$$

三项分别对应直接路径、均值路径和方差路径。最后 $$\bar x_j = \sum_i g_i\,\partial\hat x_i/\partial x_j$$，把求和写成平均值：

<span id="eq-8"></span>

$$
\bar x = r\Big(g - \operatorname{mean}(g) - \hat x\odot\operatorname{mean}(g\odot\hat x)\Big),\qquad g = \bar y\odot\gamma
\tag{8}
$$

其中 $$\operatorname{mean}$$ 是对这个位置的 $$d$$ 维求平均，得到一个标量。式 (8) 有直观的含义：归一化后的向量均值为 0、方差为 1，这两个约束把梯度里“整体平移”（减 $$\operatorname{mean}(g)$$）和“沿 $$\hat x$$ 方向缩放”（减最后一项）的分量去掉了，因为这两种改动会被归一化抵消，对输出没有影响。

```python
def layernorm_forward(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)              # 除以 d，不是 d-1
    rstd = 1.0 / np.sqrt(var + eps)                            # r
    xhat = (x - mu) * rstd
    return xhat * w + b, (xhat, rstd, w)                       # 缓存 x̂ 和 r 就够了

def layernorm_backward(dy, cache):
    xhat, rstd, w = cache
    dw = (dy * xhat).reshape(-1, xhat.shape[-1]).sum(0)        # dγ：对所有位置求和
    db = dy.reshape(-1, dy.shape[-1]).sum(0)                   # dβ
    g = dy * w                                                 # g = dy ⊙ γ = d x̂
    dx = rstd * (g - g.mean(-1, keepdims=True)                 # 式 (8)
                 - xhat * (g * xhat).mean(-1, keepdims=True))
    return dx, dw, db
```

### 13.6 因果自注意力

**是什么。** 注意力层（[第 4 节](#4-因果自注意力)，[式 (2)](#eq-2)）在 `c_attn` 之后、`c_proj` 之前的部分没有参数，只有矩阵乘法、掩码和 softmax。对一个头，记 $$s = 1/\sqrt{d_h}$$ 为缩放因子，$$M$$ 为因果掩码（未来位置为 $$-\infty$$，其余为 0）：

$$
S = s\,QK^\top + M,\qquad P = \operatorname{softmax}(S)\ \text{（按行）},\qquad Y = PV
$$

形状：$$Q, K, V, Y$$ 是 $$[T, d_h]$$，$$S, P$$ 是 $$[T, T]$$。代码里对 batch 和头的维度一起批量计算。

**推导。** 从后往前三步，每步都是已有的规则：

1. $$Y = PV$$ 是矩阵乘法，按式 (4) 的同一规则：$$\bar P = \bar Y V^\top$$，$$\bar V = P^\top \bar Y$$。
2. $$P = \operatorname{softmax}(S)$$ 按行进行，每一行用[式 (5)](#eq-5)：$$\bar S = P \odot \big(\bar P - \operatorname{rowsum}(\bar P \odot P)\big)$$。
3. $$S = s\,QK^\top + M$$：$$M$$ 是常数，没有梯度；$$\bar Q = s\,\bar S K$$，$$\bar K = s\,\bar S^\top Q$$。

<span id="eq-9"></span>

$$
\bar V = P^\top\bar Y,\qquad
\bar S = P\odot\big(\bar Y V^\top - \operatorname{rowsum}(\bar Y V^\top \odot P)\big),\qquad
\bar Q = s\,\bar S K,\qquad
\bar K = s\,\bar S^\top Q
\tag{9}
$$

**掩码不用单独处理。** 被掩码的位置 $$P_{ij} = 0$$，式 (9) 里 $$\bar S_{ij}$$ 前面乘了 $$P_{ij}$$，自动为 0：梯度不会流向未来的位置。$$\bar K$$ 的第 $$j$$ 行也只收到来自 $$i \ge j$$ 的查询的梯度，正好对应“位置 $$j$$ 只被它之后的位置看到”。

**分头和合并的反向。** 前向的 `reshape` 和 `transpose` 只是重排元素，反向就按相反的顺序重排回去；三个梯度 $$\bar Q, \bar K, \bar V$$ 在最后一维拼接，就是 `c_attn` 输出的梯度（前向的 `split` 的反向是 `concatenate`）。

```python
def attention_forward(qkv, n_head):            # qkv [B, T, 3C]，即 c_attn 的输出
    B, T, C3 = qkv.shape
    C = C3 // 3; hd = C // n_head
    q, k, v = np.split(qkv, 3, axis=-1)
    split = lambda a: a.reshape(B, T, n_head, hd).transpose(0, 2, 1, 3)   # [B, h, T, hd]
    q, k, v = split(q), split(k), split(v)
    scale = 1.0 / math.sqrt(hd)                                # s
    s = (q @ k.transpose(0, 1, 3, 2)) * scale                  # S，[B, h, T, T]
    mask = np.triu(np.ones((T, T), dtype=bool), 1)             # 对角线以上 = 未来
    p = softmax(np.where(mask, -np.inf, s))                    # P，未来位置恰好为 0
    y = (p @ v).transpose(0, 2, 1, 3).reshape(B, T, C)         # Y，合并各头
    return y, (q, k, v, p, scale)                              # P 是最大的缓存

def attention_backward(dy, cache):
    q, k, v, p, scale = cache
    B, h, T, hd = q.shape
    dy = dy.reshape(B, T, h, hd).transpose(0, 2, 1, 3)         # 合并的反向：拆回各头
    dp = dy @ v.transpose(0, 1, 3, 2)                          # 式 (9)：dP = dY V^T
    dv = p.transpose(0, 1, 3, 2) @ dy                          #         dV = P^T dY
    ds = p * (dp - (dp * p).sum(-1, keepdims=True))            # 式 (5)，逐行
    ds *= scale
    dq = ds @ k                                                # dQ = s dS K
    dk = ds.transpose(0, 1, 3, 2) @ q                          # dK = s dS^T Q
    merge = lambda a: a.transpose(0, 2, 1, 3).reshape(B, T, h * hd)
    return np.concatenate([merge(dq), merge(dk), merge(dv)], axis=-1)   # split 的反向
```

**缓存的大小。** 反向需要整个概率矩阵 $$P$$，形状 $$[B, h, T, T]$$，随序列长度平方增长。GPT-2 124M 在 $$B = 8$$、$$T = 1024$$ 时，每层的 $$P$$ 有 $$8 \times 12 \times 1024^2 \approx 10^8$$ 个数，fp32 是 400 MB，12 层就是 4.8 GB。FlashAttention 不存 $$P$$，只存每一行 softmax 的归一化常数，反向时分块重新算出 $$P$$，用多一点计算换掉了这块显存。

### 13.7 残差和 embedding：梯度的分叉与汇合

**残差。** 前向 $$x_{\text{out}} = x + f(x)$$ 中，加法对两个输入的导数都是 1，所以 $$\bar x_{\text{out}}$$ **原样复制**给两条路：一份直接给 $$x$$，一份进入子层 $$f$$ 往回传。$$f$$ 那条路传回 $$x$$ 时，两份梯度相加：

$$
\bar x = \bar x_{\text{out}} + \Big(\frac{\partial f}{\partial x}\Big)^{\!\top}\bar x_{\text{out}}
$$

第一项不经过任何层、不会被缩小，这就是梯度能沿残差流直接传到第一层的原因（[第 5.2 节](#52-blockpre-ln-和残差流)）。

**embedding。** 前向 $$x^{(0)}_{b,t} = W_E[x_{b,t}] + W_P[t]$$ 是查表。查表的反向是“按下标加回去”（scatter-add）：

$$
\bar W_E[v] \mathrel{+}= \sum_{(b,t):\,x_{b,t}=v} \bar x^{(0)}_{b,t},\qquad
\bar W_P[t] = \sum_b \bar x^{(0)}_{b,t}
$$

同一个 token 在 batch 里出现多次，它那一行就收到多份梯度，要累加。NumPy 里必须用 `np.add.at(dW, idx, dx)`：写成 `dW[idx] += dx` 时，重复的下标只会生效一次，梯度会少算。没有出现在 batch 里的 token，embedding 这一份梯度为 0，但由于权重共享，输出层那一份（[第 13.3 节](#133-softmax--交叉熵)）对所有 $$V$$ 行都不为 0。

### 13.8 拼成整个 GPT，和 autograd 对照

把上面的函数按前向的顺序调用、把缓存存进列表，再按相反的顺序调用反向函数，就得到整个 GPT 的梯度：

```python
def gpt_forward_backward(P, idx, targets, n_layer, n_head):
    """P: 参数字典，名字和 PyTorch 版相同。返回损失和同名的梯度字典。"""
    B, T = idx.shape
    G = {k: np.zeros_like(v) for k, v in P.items()}

    def lin(x, name):                                # 线性层前向
        return linear_forward(x, P[name + ".weight"], P[name + ".bias"])

    def ln(x, name):                                 # LayerNorm 前向
        return layernorm_forward(x, P[name + ".weight"], P[name + ".bias"])

    def lin_back(dy, cache, name):                   # 反向，参数梯度写进 G
        dx, G[name + ".weight"], G[name + ".bias"] = linear_backward(dy, cache)
        return dx

    def ln_back(dy, cache, name):
        dx, G[name + ".weight"], G[name + ".bias"] = layernorm_backward(dy, cache)
        return dx

    # ---------------- 前向：式 (1)、(3) ----------------
    caches = []
    x = P["transformer.wte.weight"][idx] + P["transformer.wpe.weight"][:T]
    for l in range(n_layer):
        h = f"transformer.h.{l}."
        a, c1 = ln(x, h + "ln_1")
        qkv, c2 = lin(a, h + "attn.c_attn")
        y, c3 = attention_forward(qkv, n_head)
        o, c4 = lin(y, h + "attn.c_proj")
        x = x + o                                    # 残差 1
        m, c5 = ln(x, h + "ln_2")
        f, c6 = lin(m, h + "mlp.c_fc")
        g, c7 = gelu_forward(f)
        o2, c8 = lin(g, h + "mlp.c_proj")
        x = x + o2                                   # 残差 2
        caches.append((c1, c2, c3, c4, c5, c6, c7, c8))
    xf, cf = ln(x, "transformer.ln_f")
    W_E = P["transformer.wte.weight"]
    logits = xf @ W_E.T                              # lm_head，与 wte 共享
    loss, cce = cross_entropy_forward(logits, targets)

    # ---------------- 反向：同样的步骤倒过来 ----------------
    dlogits = cross_entropy_backward(cce)            # 式 (6)
    V, C = W_E.shape
    # W_E 的第一份梯度：来自输出层
    G["transformer.wte.weight"] += dlogits.reshape(-1, V).T @ xf.reshape(-1, C)
    dx = ln_back(dlogits @ W_E, cf, "transformer.ln_f")
    for l in reversed(range(n_layer)):
        h = f"transformer.h.{l}."
        c1, c2, c3, c4, c5, c6, c7, c8 = caches[l]
        # 残差 2：dx 原样进入 MLP 分支，算完再和直连的 dx 相加
        dg = lin_back(dx, c8, h + "mlp.c_proj")
        df = gelu_backward(dg, c7)                   # 式 (7)
        dm = lin_back(df, c6, h + "mlp.c_fc")
        dx = dx + ln_back(dm, c5, h + "ln_2")        # 式 (8)
        # 残差 1
        dy = lin_back(dx, c4, h + "attn.c_proj")
        dqkv = attention_backward(dy, c3)            # 式 (9)
        da = lin_back(dqkv, c2, h + "attn.c_attn")
        dx = dx + ln_back(da, c1, h + "ln_1")
    # W_E 的第二份梯度：来自 embedding 查表，scatter-add
    np.add.at(G["transformer.wte.weight"], idx, dx)
    G["transformer.wpe.weight"][:T] += dx.sum(0)
    return loss, G
```

**检查方法。** 用 float64，在同一组输入和随机的上游梯度下，比较手写梯度和 autograd 的结果，报告最大相对误差 $$\max\lvert a-b\rvert \,/\, \max\lvert b\rvert$$。float64 的舍入误差约为 $$10^{-16}$$，两边的运算顺序不同，误差在 $$10^{-15}$$ 以内就说明公式完全正确；公式错了，误差会在 $$10^{-2}$$ 以上。另外对 LayerNorm 和注意力再做一次有限差分（[神经网络基础第 5.1 节](/deep-learning/nn-basics/#51-计算图和链式法则)），它不依赖 PyTorch，误差约 $$10^{-10}$$ 是有限差分本身的精度。PyTorch 的初始化把偏置和 LayerNorm 的 $$\beta$$ 设成 0、$$\gamma$$ 设成 1，为了让检查也覆盖这些参数，先给它们加上随机扰动。

| 检查对象 | 方法 | 最大相对误差 |
|---|---|---|
| 线性层，式 (4) | vs autograd | $$1.2\times10^{-16}$$ |
| softmax + 交叉熵，式 (6) | vs autograd | $$1.4\times10^{-16}$$ |
| GELU，式 (7) | vs autograd | $$6.0\times10^{-16}$$ |
| LayerNorm，式 (8) | vs autograd / 有限差分 | $$5.2\times10^{-16}$$ / $$4.6\times10^{-10}$$ |
| 因果注意力，式 (9) | vs autograd / 有限差分 | $$2.6\times10^{-16}$$ / $$5.4\times10^{-10}$$ |
| 整个 GPT（2 层，28 个参数张量） | 损失 / 每个参数的梯度 vs autograd | 损失相同到小数点后 12 位 / 最差 $$6.6\times10^{-16}$$ |

**用手写的梯度从头训练。** 梯度对了还不够直观，再做一个端到端的对照：同一个小 GPT（2 层、4 头、$$d = 64$$、词表 1024，17 万个参数），同样的初始化和同样的 batch（Tiny Shakespeare，$$B = 16$$、$$T = 64$$），一边用手写反向加 NumPy 写的 AdamW（[神经网络基础第 7.1 节](/deep-learning/nn-basics/#71-从-sgd-到-adamw)），一边用 autograd 加 `torch.optim.AdamW`，各训练 300 步。

| 步数 | 手写反向 + NumPy AdamW | autograd + PyTorch AdamW |
|---|---|---|
| 0 | 6.933802 | 6.933802 |
| 50 | 5.847140 | 5.847140 |
| 100 | 5.576322 | 5.576322 |
| 200 | 5.093182 | 5.093182 |
| 299 | 4.754815 | 4.754815 |

300 步里两边每一步的损失之差最大为 $$1.8\times10^{-15}$$，训练结束时两边参数之差的最大 Frobenius 范数（矩阵所有元素平方和再开方）为 $$2.4\times10^{-12}$$：两边走出的是同一条轨迹，只差浮点舍入。损失从 $$\ln 1024 = 6.93$$ 降到 4.75，模型确实在学习，只是比[第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)的模型小、步数少。CPU 上 NumPy 版 300 步用了 53 秒，PyTorch 版 49 秒：这个规模下时间主要花在矩阵乘法上，两边调用的是同样的 BLAS 库，所以速度接近。模型变大、换到 GPU 上之后，速度主要取决于算子的实现，这正是 llm.c 手写 CUDA kernel 要解决的问题。

> **易错点**
>
> 1. **偏置和权重的梯度要对所有位置求和。** 线性层、LayerNorm 的参数作用在 $$B \times T$$ 个位置上，梯度是所有位置之和（[式 (4)](#eq-4)）。只对 batch 求和、忘了 $$T$$ 这一维，形状会报错；用错了 `axis`，形状可能碰巧对上。
> 2. **交叉熵除以 $$N = BT$$。** `F.cross_entropy` 默认对所有位置取平均，梯度里要除以 $$BT$$，不是 $$B$$。
> 3. **softmax 前减最大值。** 不减时 logits 稍大就 `exp` 溢出成 `inf`；减去每行最大值后结果不变（分子分母同乘 $$e^{-c}$$）。掩码用 $$-\infty$$ 时，减最大值也保证每行至少有一个 `exp(0) = 1`，不会出现 0/0。
> 4. **LayerNorm 的方差除以 $$d$$。** `np.var` 默认也是除以 $$d$$，但 `torch.var` 默认除以 $$d-1$$，混用会让前向就差一点。反向的式 (8) 有三项，漏掉最后一项（方差路径）时误差约 $$10^{-1}$$，梯度检查一眼就能发现。
> 5. **embedding 的反向要用 `np.add.at`。** `dW[idx] += dx` 遇到重复的 token id 只加一次。PyTorch 里对应的是 `index_add_`。
> 6. **权重共享时 $$W_E$$ 的梯度是两份之和。** 只算输出层那一份或只算 embedding 那一份，训练都能跑，但都是错的。
> 7. **残差处梯度是复制，汇合处是相加。** 分支的反向算完后要 `dx = dx + d分支`，写成 `dx = d分支` 会丢掉直连的那一份，深层的梯度很快消失。
> 8. **反向函数不要原地修改缓存。** 缓存里的数组可能被多处使用（例如 $$\hat x$$）；`cross_entropy_backward` 先 `p.copy()` 再减 1，就是这个原因。

## 14. 复现完整的 GPT-2 124M 需要什么

本文的小实验只说明“代码是对的、能学”。要真正复现 GPT-2 124M 的效果，代码不用改，缺的是数据和算力：

| 项 | build-nanogpt / llm.c 的做法 |
|---|---|
| 数据 | FineWeb-Edu sample-10BT，用 GPT-2 的分词器切成 100 个分片、每片 1 亿 token（[第 8 节](#8-数据从原始文本到训练-batch)） |
| 训练量 | 每步 $$2^{19} \approx 52$$ 万 token，共 19073 步，正好一遍 100 亿 token |
| 学习率 | 峰值 $$6\times10^{-4}$$，预热 715 步，余弦衰减到 $$6\times10^{-5}$$ |
| 计算量 | $$6ND \approx 6 \times 1.24\times10^8 \times 10^{10} \approx 7.5\times10^{18}$$ FLOPs（[LLM 基础式 (6)](/deep-learning/llm-basics/#eq-6)） |
| 硬件和时间 | 8 张 A100 约 1.5 小时（llm.c 报告约 90 分钟，云上约 20 美元） |
| 评估 | 验证损失，以及 HellaSwag 常识推理准确率；复现的模型在 HellaSwag 上达到并超过原版 GPT-2 124M |

能用更少的数据追上原版，主要是因为 FineWeb-Edu 的数据质量高于 2019 年的 WebText。

**用本文的脚本在单张 RTX 3080（10GB）上跑。** `--preset gpt2-124m` 就是上表的配方：

```bash
cd code/llm
pip install torch numpy tiktoken datasets
python prepare_data.py fineweb          # 下载 + 分词，输出约 20 GB 的 token 文件
python train_gpt2.py --data ../data/fineweb_gpt2 --preset gpt2-124m --B 8 --compile
# 中断之后加 --resume 接着训练
```

几点估算：

1. **显存。** 参数、梯度和 AdamW 的两个矩都是 fp32，共 $$124\text{M} \times 16$$ 字节 ≈ 2 GB。激活值随 $$B$$ 线性增长。粗略估算：12 个 block 的激活在 $$B = 16$$ 时约 5 GB；logits 有 $$B \times T \times V = 16 \times 1024 \times 50304 \approx 8.2\times10^8$$ 个数，bf16 的 logits 本身按 2 字节算约 1.6 GB，计算交叉熵（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-交叉熵与-one-hot)）时转成 fp32 的副本按 4 字节算约 3.3 GB，反向时同样大小的 fp32 梯度又是约 3.3 GB，这几项共约 8 GB，合计约 13 GB，超过 3080 的显存。$$B = 8$$ 时约 7 GB，加上 2 GB 的状态，刚好放得下。放不下就用 `--B 4`，梯度累积的步数会自动加倍（$$B = 8$$ 时是 64，$$B = 4$$ 时是 128），每步的有效 batch 和训练结果都不变，只是更慢。
2. **磁盘。** token 文件 100 亿 × 2 字节 = 20 GB，另外 Hugging Face 的下载缓存还要占几十 GB，分词完可以删掉。
3. **时间。** 3080 的 bf16 算力约为 A100 的五分之一，按 8 张 A100 约 1.5 小时推算，一张 3080 跑完 100 亿 token 要两到三天。只跑十分之一（`--max_steps 1900`），几个小时就能得到一个能写出通顺英文的小模型。

本文的脚本没有包含的两项：多卡数据并行（DDP，用 `torchrun` 启动，见 build-nanogpt [[4]](#ref-4) 和[大规模训练篇第 5 节](/deep-learning/large-scale-training/#5-数据并行ddp)），和 HellaSwag 评估（build-nanogpt 的 `hellaswag.py`）。单卡训练用不到前者；后者只影响评估，不影响训练。

## 15. 总结

| 部分 | 实现要点 | 对应的公式或数字 |
|---|---|---|
| Embedding | token embedding + 可学习的位置 embedding | [式 (1)](#eq-1)；`wpe` 只有 1024 个位置 |
| 注意力 | 一个 `c_attn` 算 Q、K、V；`view` 再 `transpose` 分头；`is_causal=True` | [式 (2)](#eq-2)；缩放 $$\sqrt{d_h}$$ |
| MLP | $$d \to 4d \to d$$，GELU 的 tanh 近似 | |
| Block | pre-LN，两条残差 | [式 (3)](#eq-3) |
| 输出 | 最终 LayerNorm；`lm_head` 和 `wte` 共享权重 | 参数量 124,439,808 |
| 初始化 | std 0.02；`c_proj` 再乘 $$1/\sqrt{2L}$$ | 初始损失约 $$\ln V = 10.8$$ |
| 数据 | 文档前加 `<\|endoftext\|>`，拼成一条 token 流；uint16 分片；验证集不重叠；取 $$BT+1$$ 个 token 错开一位 | 100 亿 token = 20 GB |
| 训练 | AdamW（0.9, 0.95），只衰减矩阵；预热 + 余弦；梯度裁剪 1.0 | $$C \approx 6ND$$ |
| 训练脚本 | 梯度累积（损失除以步数）、bf16 autocast、固定验证集评估、定期生成、checkpoint 存优化器和数据位置 | 每步 $$2^{19}$$ token |
| 生成 | 截断到 $$T_{\max}$$，温度、top-k、top-p | |
| 官方权重 | 四类 Conv1D 矩阵要转置；跳过掩码缓冲区 | |
| 手写反向 | 每层前向存缓存、反向收梯度；softmax + 交叉熵 $$p - \text{onehot}$$；LayerNorm 三条路径；注意力的 softmax 逐行反向；残差复制、分叉相加；embedding scatter-add，共享权重两份梯度相加 | [式 (4)–(9)](#eq-4)；与 autograd 误差 $$10^{-16}$$ |

## 16. 自检

1. GPT-2 的一次前向里，哪几处改变了张量形状？其余部分为什么都是在宽度 $$d$$ 上做加法？
2. 注意力分头时为什么是先 `view(B, T, h, d_h)` 再 `transpose(1, 2)`？反过来会怎样？
3. 注意力的缩放因子为什么是 $$\sqrt{d_h}$$？
4. pre-LN 的 block 里，LayerNorm 作用在哪里？残差流本身有没有被归一化？
5. 权重共享为什么能省参数？代码上怎样正确地共享？数参数时要注意什么？
6. 为什么写回残差流的投影层初始化要再乘 $$1/\sqrt{2L}$$？
7. 刚初始化的 GPT-2，损失应该是多少？为什么忘了错位时，未训练的模型损失就偏低？
8. 为什么把所有文档拼成一条长序列，而不是每篇文档单独 padding 到 1024？`<|endoftext|>` 起什么作用？
9. token 文件为什么用 uint16 存？什么情况下不够用？
10. 在 Tiny Shakespeare 上为什么要随机取窗口，FineWeb-Edu 上顺序读取却没有问题？
11. AdamW 为什么只衰减矩阵、不衰减偏置和 LayerNorm？$$\beta_2$$ 为什么取 0.95？
12. 梯度累积时损失要怎样处理？用 bf16 训练为什么不需要 `GradScaler`？
13. 断点续训时，checkpoint 里除了模型权重还要存什么？
14. 加载官方权重时哪些矩阵要转置？为什么不能靠“形状对不上就转置”来判断？
15. 小 GPT 在验证集上比最好的 n-gram 好多少？它好在哪里？
16. 去掉因果掩码之后，训练损失和生成结果分别会怎样？为什么？
17. 反向传播为什么不需要构造雅可比矩阵？前向为什么要存缓存，缓存和训练显存有什么关系？
18. softmax + 交叉熵对 logits 的梯度是什么？注意力里的 softmax 为什么不能直接用这个结果？
19. LayerNorm 的输入梯度式 (8) 里三项各来自哪里？为什么要减去 $$\operatorname{mean}(g)$$？
20. 权重共享时，$$W_E$$ 的梯度由哪两部分组成？embedding 的反向为什么要用 `np.add.at`？

<details markdown="1">
<summary>参考答案</summary>

1. 注意力内部（分头成 $$[B, h, T, d_h]$$，注意力分数 $$[B, h, T, T]$$）、MLP 中间层（$$4d$$）、最后的 logits（$$V$$）。其余每个子层的输出都加回残差流，所以必须保持宽度 $$d$$。
2. `c_attn` 输出里同一个头的 $$d_h$$ 个维度是相邻的，先 `view` 才能把它们切成一组，再把头的维度换到前面。直接 `view(B, h, T, d_h)` 形状正确，但会把不同位置、不同头的数据混在一起。
3. 点积 $$q^\top k$$ 的方差和向量维度成正比，这里的向量是每个头的 $$d_h$$ 维；除以 $$\sqrt{d_h}$$ 让分数的方差保持在 1 附近，softmax（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)）不会过早饱和。
4. 只作用在子层（注意力、MLP）的输入上；残差流从输入到最后一个 LayerNorm 之前都没有被归一化，是一条纯加法的通路。
5. 输入 embedding 和输出层都是 $$V \times d$$，共享后只存一份（GPT-2 small 省 3860 万）。代码上让两个模块的 `weight` 指向同一个 `Parameter`；数参数时用 `model.parameters()`，它对共享张量只返回一次。
6. 每个 block 往残差流里加两项，$$L$$ 层共 $$2L$$ 项，方差随层数线性累积；把这些层的初始权重缩小 $$\sqrt{2L}$$ 倍，累加后的方差与层数无关。
7. 约 $$\ln 50257 \approx 10.8$$。权重共享时，输出给 token $$j$$ 的分数是隐藏向量和 $$W_E[j]$$ 的内积，而隐藏向量里本来就含有输入 token 的 embedding，所以“预测输入本身”天然得分更高。
8. 每篇文档长度不同，单独 padding 会让短文档浪费大量计算；拼起来之后每个窗口都是真实的 token。`<|endoftext|>` 标出文档边界，告诉模型前面的内容和后面无关；生成时也可以用它作为“开始一篇新文档”的提示。
9. GPT-2 的 id 都小于 65536，uint16 每个 token 只占 2 字节，100 亿 token 是 20 GB，用 int64 要 80 GB。词表超过 65536（如 Llama 3 的 128K）时要用 uint32。
10. Tiny Shakespeare 是一整部按顺序排列的剧本，小实验一步只有 4096 个 token，顺序读取时一个 batch 全来自同一场戏，相邻几步的梯度高度相关（300 步时验证损失 4.46，随机窗口是 4.21）。FineWeb-Edu 的文档已经打乱，一步约 50 万 token、覆盖几百篇文档，顺序读取的 batch 本身就足够多样，还能保证每个 token 每个 epoch 恰好训练一次。
11. 偏置和 LayerNorm 参数是一维的、数量很少，衰减它们只会限制模型的平移和缩放能力，起不到正则化作用。$$\beta_2 = 0.95$$ 让二阶矩估计更快地忘掉旧梯度，梯度尖峰之后更新量更快恢复正常，大模型训练更稳定。
12. 每个小 batch 的损失除以累积步数再 `backward()`，这样累加得到的梯度等于大 batch 的平均梯度（忘了除，梯度是 $$k$$ 倍）。bf16 的指数位和 fp32 一样多，数值范围相同，小梯度不会下溢成零；fp16 的指数范围小，才需要 `GradScaler` 把损失放大再缩回来。
13. 优化器状态（AdamW 的一阶、二阶矩）、当前步数（学习率调度要接着算）、DataLoader 的位置和随机数状态（不重复训练已经见过的数据）、全局随机数状态。只存权重，续训相当于换了一个优化器重新预热（见[神经网络基础第 7.2 节](/deep-learning/nn-basics/#72-学习率调度)）。
14. `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj` 的权重（原实现是 Conv1D，形状为 `[in, out]`）。`attn.c_proj` 是方阵，不转置也不会报错，只会输出错误结果，所以必须按名字转置。
15. 验证集从 2.63 bpc 降到 2.20 bpc。n-gram 只能对见过的上下文计数，上下文一长就过拟合；GPT 通过参数共享把相似的上下文映射到相似的表示，能用 128 个 token 的上下文而不过拟合，学到了角色名、诗行等长程格式。
16. 前几百步正常，之后训练和验证损失突然掉到接近零：目标 $$x_{t+1}$$ 就在输入里，模型学会了直接抄。验证时同样没有掩码，所以验证损失也很低。生成时最后一个位置没有下一个 token 可抄，只会输出重复的片段。
17. 只需要“上游梯度乘以雅可比”这个乘积，每层的反向公式直接给出它（向量-雅可比积），雅可比本身大得存不下。反向公式要用前向的中间结果（LayerNorm 的 $$\hat x$$ 和 $$r$$、注意力的 $$P$$、线性层的输入），所以前向要把它们存下来；这些缓存就是激活值显存，随 $$B$$、$$T$$、层数增长，注意力的 $$P$$ 还随 $$T^2$$ 增长。
18. $$(p - \text{onehot}(y))/N$$。这是 softmax 的一般反向[式 (5)](#eq-5) 在上游梯度恰好来自 $$-\log p_y$$ 时的特例；注意力里 softmax 之后接的是和 $$V$$ 的矩阵乘法，上游梯度 $$\bar P = \bar Y V^\top$$ 是任意的，只能用式 (5)。
19. 第一项 $$g$$ 是直接路径，第二项来自均值 $$\mu$$ 对所有 $$x_j$$ 的依赖，第三项来自方差 $$\sigma^2$$。归一化后的输出对“整体平移输入”和“沿 $$\hat x$$ 方向缩放输入”不敏感，后两项正是去掉梯度在这两个方向上的分量。
20. 输出层的 $$\bar z^\top \tilde x$$（所有 $$V$$ 行都有）和输入端查表的 scatter-add（只有出现过的 token 行），两者相加。同一个 token 可能在 batch 里出现多次，每次都要加一份梯度；`dW[idx] += dx` 遇到重复下标只生效一次，`np.add.at` 会逐个累加。

</details>

## 17. 要点回顾

- GPT-2 = token embedding + 位置 embedding → $$L$$ 个 pre-LN block（因果自注意力 + MLP，各一条残差）→ 最终 LayerNorm → 与 embedding 共享权重的输出层。
- 和官方 checkpoint 使用相同的模块名，参数量精确为 **124,439,808**；四个尺寸只改 $$L$$、$$h$$、$$d$$。
- 注意力：一个线性层算出 Q、K、V，`view` 再 `transpose` 分头，`F.scaled_dot_product_attention(is_causal=True)` 完成掩码和缩放。
- 初始化：std 0.02，写回残差流的投影层再乘 $$1/\sqrt{2L}$$；初始损失应接近 $$\ln V$$，否则先查实现。
- 数据：每篇文档前加 `<|endoftext|>`，拼成一条 token 流，存成 uint16 分片；验证集和训练集不重叠；DataLoader 取 $$BT+1$$ 个 token，`x` 和 `y` 错开一位。单个有序文档（Tiny Shakespeare）要随机取窗口。
- 训练脚本：梯度累积时损失除以累积步数；bf16 autocast 不需要 `GradScaler`；在固定的验证 token 上评估；checkpoint 要存优化器状态、步数和数据位置。
- 训练配方：输入和目标错开一位；AdamW $$(0.9, 0.95)$$，只衰减矩阵；预热 + 余弦；梯度裁剪 1.0。GPU 上再加混合精度、`torch.compile`、FlashAttention（见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention)）和梯度累积。
- 加载官方权重时，四类 Conv1D 矩阵按名字转置。
- 手写反向（llm.c 的做法）：每层前向存缓存、反向把上游梯度变成输入和参数的梯度。softmax + 交叉熵的梯度是 $$p - \text{onehot}$$；LayerNorm 的输入梯度要去掉均值和方差两条路径的分量；注意力的 softmax 逐行用 $$P \odot (\bar P - \text{rowsum}(\bar P \odot P))$$，掩码位置梯度自动为 0；残差把梯度复制给两条路；embedding 用 scatter-add，共享的 $$W_E$$ 收两份梯度。全部和 autograd 对上到 $$10^{-16}$$。
- 实验：289 万参数的小 GPT 在 Tiny Shakespeare 上 CPU 训练 18 分钟，验证集 2.20 bpc，好于最好的 n-gram（2.63），并学会了剧本的长程格式；去掉因果掩码后损失掉到 0.03，生成却只会重复，说明低得不正常的损失往往是信息泄露。
