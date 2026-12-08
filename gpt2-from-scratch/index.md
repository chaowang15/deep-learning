---
date: 2026-11-28 21:05:00 -0800
updated: 2026-12-08 01:20:00 -0800
tags: [Transformer, GPT, LLM]
keywords: >-
  GPT-2, nanoGPT, build-nanogpt, llm.c, decoder-only Transformer, causal self-attention, scaled_dot_product_attention, multi-head attention, MLP, GELU tanh, pre-LN, LayerNorm, residual stream, weight tying, token embedding, position embedding, initialization, residual scaling, AdamW, weight decay groups, cosine learning rate, warmup, gradient clipping, dropout, Tiny Shakespeare, FineWeb-Edu, tiktoken, data loader, gradient accumulation, bf16, checkpoint, BPE, top-p, Hugging Face, Conv1D transpose, PyTorch, backpropagation, manual backward pass, LayerNorm backward, softmax Jacobian, vector-Jacobian product, gradient check, NumPy.
summary: >-
  从零写出和官方完全一致的 GPT-2：因果自注意力、MLP、pre-LN block、embedding 与输出层的权重共享，每个模块给出公式、代码和张量形状，参数量精确对上 124,439,808。再讲数据流水线（分词、拼接成 token 流、uint16 分片、DataLoader）、初始化（std 0.02 和残差缩放）、训练配方和一个完整的训练脚本（梯度累积、bf16、评估、checkpoint 和断点续训）、生成和加载官方权重时的转置问题。附一个 290 万参数的小 GPT 在 Tiny Shakespeare 上的 CPU 训练，和上一篇的 n-gram 直接对比，以及去掉因果掩码的反例。每一层的手写反向传播（llm.c 风格的纯 NumPy 实现与 autograd 对照）单独成篇，见《GPT-2 手写反向传播》。
layout: note
title: "GPT-2 从零实现：逐模块写出 124M 模型并训练"
description: "GPT-2 from scratch in PyTorch: causal self-attention, MLP, pre-LN blocks, weight tying, exact 124M parameter count, the data pipeline, initialization, the training recipe and a complete training script, generation and loading the official weights, with a small GPT trained on Tiny Shakespeare on CPU."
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

1. **它是现代 LLM 的骨架。** Llama、Qwen 等模型和它的主体结构相同，只替换了位置编码（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）、归一化（见[RMSNorm](/deep-learning/gpt2-to-llama/#4-rmsnorm)）、激活函数（见[SwiGLU](/deep-learning/gpt2-to-llama/#6-swiglu)）等几个组件。
2. **权重是公开的。** 自己的实现可以加载官方权重，逐个数字地检验对不对。
3. **有很好的复现资料。** Andrej Karpathy 的 nanoGPT [[3]](#ref-3)、build-nanogpt [[4]](#ref-4) 和 llm.c [[5]](#ref-5) 从零复现了 GPT-2，本文的代码结构和训练配方主要参考它们。

本文的代码和官方 checkpoint 使用相同的模块名，参数量精确等于 124,439,808。除了模型，还从原始文本开始讲数据怎么准备、一个能训练几天的完整训练脚本需要哪些部分。所有代码在仓库的 `code/llm/`。最后用一个 290 万参数的小配置在 Tiny Shakespeare 上用 CPU 训练，和上一篇的 n-gram 语言模型直接对比。不用 autograd、像 llm.c 那样手写每一层反向传播的推导和纯 NumPy 实现已拆成独立一篇：[GPT-2 手写反向传播](/deep-learning/gpt2-backprop/)。

## 参考资料

本文主要参考 GPT-2 论文 [[1]](#ref-1) 和 Karpathy 的复现代码 [[3]](#ref-3)[[4]](#ref-4)，训练超参数参考 GPT-3 论文 [[2]](#ref-2)，复现用的数据集见 [[7]](#ref-7)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文（GPT-2）**：Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)，[官方代码](https://github.com/openai/gpt-2)（TensorFlow）
- <a id="ref-2"></a>**[2] 训练超参数（GPT-3）**：Tom B. Brown et al. *Language Models are Few-Shot Learners*. NeurIPS 2020. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)。附录 B 给出了 125M 模型的学习率、batch 大小、预热和权重衰减。
- <a id="ref-3"></a>**[3] 最简洁的复现（nanoGPT）**：Andrej Karpathy. [nanoGPT](https://github.com/karpathy/nanoGPT)。约 300 行的模型文件，本文的模块命名和 `from_pretrained` 都和它一致。
- <a id="ref-4"></a>**[4] 一步步复现的课程（build-nanogpt）**：Andrej Karpathy. [build-nanogpt](https://github.com/karpathy/build-nanogpt) 和配套视频 *Let's reproduce GPT-2 (124M)*。从空文件开始，逐个 commit 写出模型、加速训练、在 FineWeb-Edu 上复现 124M。
- <a id="ref-5"></a>**[5] 用 C / CUDA 实现（llm.c）**：Andrej Karpathy. [llm.c](https://github.com/karpathy/llm.c)。不依赖 PyTorch，手写前向和反向；在 8 张 A100 上约 90 分钟复现 124M。
- <a id="ref-6"></a>**[6] 图解**：Jay Alammar. [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/)。写得很清楚的图解博客。
- <a id="ref-7"></a>**[7] 训练数据（FineWeb-Edu）**：Guilherme Penedo et al. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*. NeurIPS 2024 Datasets and Benchmarks. [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)，[数据集](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- <a id="ref-8"></a>**[8] 从零讲起的视频课程（Neural Networks: Zero to Hero）**：Andrej Karpathy. [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)。其中 *Let's build GPT* 一讲从“下三角平均”一步步推出自注意力，第 4 节开头的三步直觉就是沿用这条思路。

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
| 13 | 复现完整的 124M | 命令、显存、磁盘和时间 |
| 14–16 | 总结、自检、要点回顾 | |

### 前置知识

- **LLM 的基本概念**：下一个 token 预测、输入和目标错开一位、BPE、因果掩码、pre-LN、权重共享、参数量估算、解码策略。见 [LLM 基础](/deep-learning/llm-basics/)，特别是[第 3 节](/deep-learning/llm-basics/#3-语言模型预测下一个-token)和[第 5 节](/deep-learning/llm-basics/#5-decoder-only-transformer)。
- **多头注意力的计算细节**：Q、K、V 的投影、分头、缩放点积、拼接。见 [Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)、[第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)。
- **LayerNorm、残差连接、初始化、AdamW 和学习率调度**：见 [神经网络基础](/deep-learning/nn-basics/)第 [6](/deep-learning/nn-basics/#31-参数初始化)、[7](/deep-learning/nn-basics/#32-优化器与学习率)、[10](/deep-learning/nn-basics/#42-残差连接)、[11](/deep-learning/nn-basics/#43-归一化) 节。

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
3. **训练（[第 7 节](#7-初始化)、[第 9 节](#9-训练)）。** 用交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）衡量预测和目标的差距，反向传播得到梯度，AdamW 更新参数；好的初始化和学习率调度决定训练是否稳定。
4. **使用（[第 10 节](#10-生成)、[第 11 节](#11-加载官方权重)）。** 训练好的模型一次采样一个 token，接在上下文后面继续预测；也可以不自己训练，直接加载官方权重。

最后的[第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)在小数据上完整地训练一次，[第 13 节](#13-复现完整的-gpt-2-124m-需要什么)算清楚复现完整 124M 需要的资源；想脱离 autograd 亲手推导并写出每一层反向传播，接着看下一篇 [GPT-2 手写反向传播](/deep-learning/gpt2-backprop/)。

### 1.4 读完应该知道什么

读完这篇，应该能够：

- 画出 GPT-2 的模块结构，说出每个参数的名字、形状和它在前向里的位置，并算出参数量；
- 解释因果掩码为什么能让一次前向同时训练所有位置，pre-LN、残差缩放初始化和权重共享各自解决什么问题；
- 说明从原始文本到训练 batch 的数据流水线，以及一个完整训练脚本由哪几部分组成；
- 把官方权重加载进自己的实现，并知道哪些矩阵需要转置；
- 如需进一步手写每一层的反向传播并用 autograd 检查，可继续阅读[下一篇](/deep-learning/gpt2-backprop/)。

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

GPT-2 的前向只有四步：查 embedding，过 $$L$$ 个 block，最后一个 LayerNorm，乘以 embedding 矩阵的转置得到 logits（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）。

<span id="eq-1"></span>

$$
\begin{aligned}
x^{(0)} &= W_E[x_{1:T}] + W_P[1{:}T], \\
x^{(l)} &= \mathrm{Block}_l\big(x^{(l-1)}\big), \qquad l = 1, \dots, L, \\
z &= \mathrm{LN}_f\big(x^{(L)}\big)\,W_E^\top
\end{aligned}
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

整个网络只有在注意力内部、MLP 中间层和最后的 logits（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）处改变形状，其余都在宽度 768 的**残差流**（residual stream）上做加法。

## 4. 因果自注意力

**先看三步直觉**（思路来自 Karpathy 的 *Let's build GPT* [[8]](#ref-8)）。自注意力可以从一个最朴素的想法一步步长出来：每个位置想要“过去所有 token 的某种汇总”。最简单的汇总是**等权平均**；然后把“平均”换成可以调整的权重；最后让权重由数据本身决定。三步只差几行代码（`x` 是 `[T, d]` 的输入）：

```python
tril = torch.tril(torch.ones(T, T))                       # 下三角：位置 i 只能看 j <= i

# ① 固定的等权平均：每个位置对过去（含自己）取平均
w = tril / tril.sum(1, keepdim=True)                      # 每行和为 1
y = w @ x

# ② 换成 softmax：先给每对位置一个“亲和度”（这里全是 0），未来位置填 -inf
w = torch.zeros(T, T).masked_fill(tril == 0, float("-inf")).softmax(-1)   # 结果和 ① 完全相同
y = w @ x

# ③ 让亲和度由数据决定：query 和 key 的点积（除以 sqrt(d_k) 防止 softmax 饱和）
w = (q @ k.transpose(-2, -1) / d_k ** 0.5).masked_fill(tril == 0, float("-inf")).softmax(-1)
y = w @ v                                                 # 对 value 加权，而不是直接对 x
```

①到②没有改变结果，只是把“权重”从写死的 $$1/n$$ 变成了 softmax 的输出，这样才可以引入可学习的亲和度；②到③把 0 换成 $$q_i \cdot k_j / \sqrt{d_k}$$：每个 token 发出一个 query（“我在找什么”），每个 token 也有一个 key（“我有什么”），点积越大，权重越高。所以**自注意力就是数据驱动的加权历史平均**；`-inf` 加 softmax 的掩码保证了每一行只在过去的位置上归一化，这正是下面 `CausalSelfAttention` 里 `is_causal=True` 的含义。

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

**注意力在做什么。** 注意力是 block 里唯一让不同位置交换信息的地方。每个位置 $$i$$ 由自己的向量算出三样东西：查询 $$q_i$$（“我在找什么信息”）、键 $$k_j$$（“我这里有什么信息”）和值 $$v_j$$（“如果你选中我，拿走的内容”）。位置 $$i$$ 用 $$q_i$$ 和每个位置的 $$k_j$$ 做内积，得到“相关程度”的分数，经 softmax（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）变成加起来等于 1 的权重，再按权重把各位置的 $$v_j$$ 加权平均，作为自己的输出。例如读到 “The cat ... it” 里的 “it” 时，模型可以学会让它的查询和 “cat” 的键内积最大，从而把 “cat” 的信息搬过来。

**因果掩码 $$M$$。** 语言模型预测 $$x_{t+1}$$ 时不能偷看后面的 token，所以位置 $$i$$ 只能关注 $$j \le i$$ 的位置（原始 Decoder 掩码实现见[Transformer 篇第 3.8.2 节](/deep-learning/transformer-study/#382-第一个多头注意力带-mask-的自注意力)）。做法是在 softmax 之前给“未来”的分数加上 $$-\infty$$：$$M_{ij} = 0$$（$$j \le i$$），$$M_{ij} = -\infty$$（$$j > i$$）。$$e^{-\infty} = 0$$，这些位置的权重就严格为 0。$$T = 3$$ 时，第 1 行只看位置 1，第 2 行看 1、2，第 3 行看 1、2、3，分数矩阵的上三角被整个遮掉。

**为什么要多个头。** 一个头只算出一组权重，只能表达一种“该关注谁”的模式。把宽度 $$d$$ 拆成 $$h$$ 个宽 $$d_h = d/h$$ 的头，每个头有自己的 Q、K、V，可以同时关注不同的东西：有的头看前一个 token，有的头找句子的主语，有的头对齐括号。拆分后总计算量和一个宽 $$d$$ 的头相同。

**为什么除以 $$\sqrt{d_h}$$。** 两个 $$d_h$$ 维随机向量的内积，方差随 $$d_h$$ 线性增长。分数太大，softmax 会接近 one-hot，梯度几乎为零。除以 $$\sqrt{d_h}$$ 把分数的方差拉回 1 左右（推导见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）。

**实现。** 注意力层先用**一个**线性层 `c_attn` 同时算出 Q、K、V（$$d \to 3d$$），再分成 $$h$$ 个头，每个头在维度 $$d_h$$ 上独立做带因果掩码的缩放点积注意力，最后拼接并用 `c_proj` 投影回 $$d$$（其反向传播推导见[GPT-2 手写反向传播第 7 节](/deep-learning/gpt2-backprop/#7-因果自注意力)）：

<span id="eq-2"></span>

$$
\begin{aligned}
\mathrm{head}_i &= \mathrm{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_h}} + M\right)V_i, \qquad
M_{ij} = \begin{cases} 0, & j \le i, \\ -\infty, & j > i, \end{cases} \\
\mathrm{Attn}(x) &= \big[\mathrm{head}_1; \dots; \mathrm{head}_h\big]\,W_O
\end{aligned}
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

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 4–6 行**：`c_attn` 用一次 $$d \to 3d$$ 的矩阵乘法把 $$W_Q, W_K, W_V$$ 合并计算（比三个独立线性层少两次 kernel 启动，也与官方 checkpoint 参数名一致）；`c_proj` 对应 [式 (2)](#eq-2) 的输出投影 $$W_O$$，挂上自定义属性 `RESIDUAL_SCALE = True` 供第 7 节的 `_init_weights` 识别并做 $$1/\sqrt{2L}$$ 缩放。
- **第 12–13 行**：输入 `x` 形状为 `[B, T, C]`（此处 $$C = d$$）。`self.c_attn(x)` 得到 `[B, T, 3C]`，沿最后一维 `split(self.n_embd, dim=2)` 均分成三个 `[B, T, C]` 张量 `q`、`k`、`v`。
- **第 15–17 行**：先 `view(B, T, n_head, C // n_head)` 将宽度 $$C$$ 拆为 $$h$$ 个宽度 $$d_h$$ 的头，再 `transpose(1, 2)` 交换序列维与头维，得到 `[B, h, T, d_h]`，使后面的批矩阵乘法把 `B` 和 `h` 一并当作批量维并行处理。
- **第 19–20 行**：调用 PyTorch 内置的 `F.scaled_dot_product_attention`，内部自动完成除以 $$\sqrt{d_h}$$、加上因果掩码 $$M$$、softmax 和乘以 `v`，在支持的 GPU 上会透明切换到 FlashAttention（见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention)）；注意按 `self.training` 手动控制注意力权重上的 `dropout_p`。
- **第 21–22 行**：`transpose(1, 2)` 把头维换回倒数第二维，`contiguous()` 整理内存布局后 `view(B, T, C)` 拼接所有头，最后经输出投影 `c_proj` 和残差 dropout `resid_drop` 返回，准备加回残差流。

</details>

> **易错点**
>
> 1. **分头是 `view` 再 `transpose`，顺序不能反。** `c_attn` 的输出里，同一个头的 64 个维度是连续的，所以先 `view(B, T, h, C/h)` 切出头，再把头的维度换到前面。直接 `view(B, h, T, C/h)` 形状对，但每个“头”拿到的是错乱的数据。
> 2. **拼接前要 `contiguous()`。** `transpose` 之后内存不连续，`view` 会报错；用 `reshape` 也可以。
> 3. **缩放因子是每个头的维度** $$\sqrt{d_h} = 8$$，不是 $$\sqrt{d}$$。
> 4. **dropout**（见[神经网络基础第 3.3 节](/deep-learning/nn-basics/#33-正则化与-train--eval-模式)）**只在训练时生效。** `F.scaled_dot_product_attention` 不知道模型处于训练还是评估模式，`dropout_p` 要自己按 `self.training` 设置。

## 5. MLP 和 Block

### 5.1 MLP

**MLP 的作用。** 注意力负责在位置之间搬运信息，但它本质上是对各位置 $$v_j$$ 的加权平均，对每个位置向量本身只做线性变换。MLP 对每个位置**独立地**做一次非线性变换（同一组参数用于所有位置），给模型提供“加工”信息的能力。一般认为模型记住的大量事实性知识，主要存在 MLP 的参数里：GPT-2 small 每个 block 的参数里，MLP 占三分之二（$$8d^2$$ 对注意力的 $$4d^2$$）。中间宽度取 $$4d$$ 是原始 Transformer 沿用下来的经验值，先升维再降维，让非线性在更宽的空间里起作用。

**结构。** 两层全连接，中间宽 $$4d$$，激活函数是 GELU（见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)，导数推导见[GPT-2 手写反向传播第 5 节](/deep-learning/gpt2-backprop/#5-gelu)）。GPT-2 当年用的是 GELU 的 tanh 近似，要加载官方权重就得用同一个：

$$
\begin{aligned}
\mathrm{MLP}(x) &= \mathrm{GELU}(x W_1 + b_1)\,W_2 + b_2, \\
\mathrm{GELU}(u) &\approx \tfrac{1}{2}u\Big(1 + \tanh\!\big(\sqrt{2/\pi}\,(u + 0.044715\,u^3)\big)\Big)
\end{aligned}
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
\begin{aligned}
u^{(l)} &= x^{(l-1)} + \mathrm{Attn}\!\big(\mathrm{LN}_1(x^{(l-1)})\big), \\
x^{(l)} &= u^{(l)} + \mathrm{MLP}\!\big(\mathrm{LN}_2(u^{(l)})\big)
\end{aligned}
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

**残差流的视角。** 可以把残差流 $$x$$ 看成一条从输入贯穿到输出的“总线”：每个注意力层和 MLP 层读取总线（经过 LayerNorm，见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)与[GPT-2 手写反向传播第 6 节](/deep-learning/gpt2-backprop/#6-layernorm)），算出一个增量再加回去。注意力负责在**位置之间**搬运信息（这是唯一让不同 token 交流的地方），MLP 在**每个位置内部**做变换。梯度沿着总线上的加法直接传回第一层（梯度分叉与汇合推导见[GPT-2 手写反向传播第 8 节](/deep-learning/gpt2-backprop/#8-残差和-embedding梯度的分叉与汇合)），这是深层 pre-LN Transformer 容易训练的原因。

## 6. GPT 主体

### 6.1 Embedding、权重共享和前向

**Embedding 是查表。** `nn.Embedding(V, d)` 就是一个 $$V \times d$$ 的矩阵，输入 token id $$j$$，输出第 $$j$$ 行（见[神经网络基础第 4.5.1 节](/deep-learning/nn-basics/#451-embedding)）。它等价于“one-hot 向量乘以矩阵”，但不需要真的构造 $$V$$ 维的 one-hot。这个矩阵是可训练的参数：训练之后，用法相近的 token 会得到相近的行向量。

**位置 embedding。** 注意力对输入的顺序不敏感：把序列打乱，每个位置得到的加权平均不变（只是跟着换位置）。所以必须把“第几个位置”的信息加进去。原始 Transformer 用固定的正余弦函数（见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）；GPT-2 更简单，为 1024 个位置各学一个向量 `wpe`，和 token embedding 相加。代价是长度不能超过 1024，也不能外推到更长的序列；后来的 Llama 改用 RoPE 解决这个问题（[从 GPT-2 到 Llama 第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）。

**为什么输入和输出可以共享一个矩阵。** 输入时，embedding 把 token 映射成向量；输出时，LM head 给每个 token 打分，分数是隐藏向量和该 token 那一行的内积。两者需要的都是“token 的语义向量”：意思相近的 token，输入时应该得到相近的向量，输出时也应该在相似的上下文里得到相近的分数。共享之后参数少了 3860 万，而且低频 token 的输入向量也能从输出端得到梯度。最终 LayerNorm 后的输出 $$\tilde{x}$$ 经共享矩阵 $$W_E^\top$$ 得到 logits，再与错位一位的目标 $$y_{1:T}$$ 计算平均交叉熵损失（反向传播推导见[GPT-2 手写反向传播第 4 节](/deep-learning/gpt2-backprop/#4-softmax--交叉熵)）：

<span id="eq-4"></span>

$$
\begin{aligned}
\tilde{x} &= \mathrm{LN}_f\big(x^{(L)}\big), \qquad z_t = \tilde{x}_t\,W_E^\top \in \mathbb{R}^V, \\
\mathcal{L} &= -\frac{1}{T}\sum_{t=1}^{T}\log\frac{\exp(z_{t, y_t})}{\sum_{v=1}^{V}\exp(z_{t, v})}
\end{aligned}
\tag{4}
$$

<details class="callout" markdown="1">
<summary markdown="span">深入一问：Weight Tying 共享 token embedding 与 LM head 权重，为什么既能省下 31% 参数，又能在表示空间上保持对称？</summary>

1. **参数节省的精确账本**：token embedding 矩阵 $$W_E \in \mathbb{R}^{V \times d}$$ 在 GPT-2 small（$$V = 50257, d = 768$$）中共有 $$50257 \times 768 = 38{,}597{,}376$$ 个参数。若输入与输出各存一份，总参数量将从 $$124.4\text{M}$$ 暴涨至 $$163.0\text{M}$$；共享后直接省掉 3860 万参数，占总参数量的 **31%**，同时省去一份 FP32 权重、梯度和 AdamW 两阶矩（共 $$38.6\text{M} \times 16 \approx 618\text{ MB}$$ 显存）。
2. **输入—输出表示空间的几何对称性**：输入端查表等价于用 one-hot 向量左乘 $$W_E$$，即 $$e_{x_t}^\top W_E = W_E[x_t]$$；输出端 [式 (4)](#eq-4) 对候选 token $$v$$ 的打分是内积 $$z_{t, v} = \tilde{x}_t^\top W_E[v]$$。共享 $$W_E$$ 强迫模型把“token 的输入表示”和“预测该 token 时上下文应指向的目标方向”落在**同一个 $$\mathbb{R}^d$$ 语义空间**内——两个可互换的近义词（如 `big` 与 `large`）既会在相似上下文中获得相近的输出内积，也会在作为输入时送入相近的向量。
3. **梯度汇合与低频词受益**：由于同一个张量在计算图头尾各出现一次，反向传播时两条路径的梯度直接相加（见[GPT-2 手写反向传播第 8 节](/deep-learning/gpt2-backprop/#8-残差和-embedding梯度的分叉与汇合)）：

   $$
   \frac{\partial \mathcal{L}}{\partial W_E} = \left.\frac{\partial \mathcal{L}}{\partial W_E}\right\rvert_{\text{in}} + \left.\frac{\partial \mathcal{L}}{\partial W_E}\right\rvert_{\text{out}}.
   $$

   一个低频词 $$v$$ 即使在当前 batch 中**从未作为输入出现**（输入端梯度为 0），它仍然出现在每个位置 $$t$$ 的 softmax 分母 $$\sum_{u=1}^{V}\exp(z_{t,u})$$ 中，每一步都会从输出端收到“把它的行向量推离当前上下文 $$\tilde{x}_t$$”的负样本梯度，从而更快在表示空间里找到合适位置。

</details>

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

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–9 行**：`GPTConfig` 用 `dataclass` 集中管理超参数，默认值正是 GPT-2 small（124M）；调整 `n_layer`、`n_head`、`n_embd` 即可切换 medium / large / XL 或第 12 节的小配置。
- **第 14–21 行**：用 `nn.ModuleDict` 按 `transformer.{wte, wpe, drop, h, ln_f}` 组织子模块，键名与 Hugging Face 的 `GPT2LMHeadModel` 完全一致，为第 11 节按名字加载官方权重铺路。
- **第 22–24 行**：`lm_head` 设 `bias=False` 以匹配 [式 (4)](#eq-4) 的无偏置投影 $$z_t = \tilde{x}_t W_E^\top$$；紧接着把 `wte.weight` 直接指向 `lm_head.weight`，使二者共享同一个 `nn.Parameter` 对象（反向传播时梯度自动累加到同一份内存）；最后 `self.apply(self._init_weights)` 递归初始化所有子模块（见第 7 节，因两者共享同一张量，初始化一次即可）。
- **第 27–33 行**：校验序列长度 $$T \le T_{\max}$$ 后，在 `idx.device` 上生成位置索引 `0..T-1`，查表得到 `wte(idx)`（`[B, T, d]`）与 `wpe(pos)`（`[T, d]`，按广播规则沿 batch 维对齐）相加并做 dropout，依次穿过 `L` 个 pre-LN `Block`（[式 (3)](#eq-3)）。
- **第 34–38 行**：经最终 LayerNorm `ln_f` 与 `lm_head` 得到 `[B, T, V]` 的 `logits`；仅当传入 `targets`（训练或评估）时，把 `[B, T, V]` 展平为 `[B*T, V]`、把 `targets` 展平为 `[B*T]` 计算 [式 (4)](#eq-4) 的平均交叉熵（用 `reshape` 而非 `view` 以兼容非连续切片）。

</details>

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

GPT-2 的初始化规则：所有线性层和 embedding 的权重用 $$\mathcal{N}(0, 0.02^2)$$，偏置为 0；**写回残差流的两个投影层**（注意力和 MLP 里的 `c_proj`）的标准差再乘以 $$1/\sqrt{2L}$$：

<span id="eq-5"></span>

$$
\begin{aligned}
W_{\text{base}} &\sim \mathcal{N}(0,\, 0.02^2), \qquad b = 0, \\
W_{\text{proj}} &\sim \mathcal{N}\!\left(0,\, \left(\frac{0.02}{\sqrt{2L}}\right)^2\right)
\end{aligned}
\tag{5}
$$

**为什么要缩放。** 残差流是逐层累加的：$$x^{(L)} = x^{(0)} + \sum_{k=1}^{2L} f_k$$，每个 block 贡献两项。如果各项独立、方差都是 $$\sigma^2$$，累加后的方差是 $$2L\sigma^2$$，随层数线性增长。把每一项的标准差缩小 $$\sqrt{2L}$$ 倍，总方差就保持在 $$\sigma^2$$ 量级，和层数无关。

<details class="callout" markdown="1">
<summary markdown="span">推导：为什么残差投影层按 $$1/\sqrt{2L}$$ 缩放初始化，可以防止深层残差流方差随层数线性爆炸？</summary>

把 [式 (3)](#eq-3) 沿 $$L$$ 个 block 展开，残差流在顶层的状态是初始嵌入与 $$2L$$ 个子层输出（$$L$$ 个注意力 + $$L$$ 个 MLP）之和：

$$
x^{(L)} = x^{(0)} + \sum_{k=1}^{2L} f_k, \qquad f_k = h_k\,W_{\text{proj}, k}.
$$

在初始化时刻，各层权重零均值且相互独立，子层输出 $$f_k$$ 近似零均值且彼此不相关。对任意一个坐标分量取方差（方差传播原理见[神经网络基础第 3.1.1 节](/deep-learning/nn-basics/#311-为什么方差很重要)）：

$$
\begin{aligned}
\mathrm{Var}\!\big(x^{(L)}\big)
&= \mathrm{Var}\!\big(x^{(0)}\big) + \sum_{k=1}^{2L} \mathrm{Var}(f_k) \\
&= \mathrm{Var}\!\big(x^{(0)}\big) + \sum_{k=1}^{2L} d_{\text{in}, k}\,\mathrm{Var}(h_k)\,\mathrm{Var}\!\big(W_{\text{proj}, k}\big).
\end{aligned}
$$

- **不缩放的情况**：若每个 `c_proj` 都按常数标准差 $$\sigma_0 = 0.02$$ 初始化，则每项贡献相近的方差 $$\mathrm{Var}(f_k) \approx \sigma^2$$，于是

  $$
  \mathrm{Var}\!\big(x^{(L)}\big) \approx \mathrm{Var}\!\big(x^{(0)}\big) + 2L\,\sigma^2.
  $$

  残差流的方差随深度 $$L$$ **线性增长**（标准差按 $$\sqrt{2L}$$ 增长）。以 GPT-2 XL（$$L = 48, 2L = 96$$）为例，顶层残差流的方差会被放大近两个数量级，导致深层残差分支在训练初期主导整条总线、浅层与深层的有效步长严重失衡。
- **按 [式 (5)](#eq-5) 缩放 $$1/\sqrt{2L}$$ 之后**：令 $$\mathrm{Var}(W_{\text{proj}, k}) = \frac{\sigma_0^2}{2L}$$，则每项子层输出的方差缩小为原来的 $$\frac{1}{2L}$$，累加后深度因子恰好消掉：

  $$
  \mathrm{Var}\!\big(x^{(L)}\big) \approx \mathrm{Var}\!\big(x^{(0)}\big) + 2L \cdot \frac{\sigma^2}{2L} = \mathrm{Var}\!\big(x^{(0)}\big) + \sigma^2 = O(1).
  $$

  无论模型是 12 层还是 48 层，初始化时残差流的尺度都保持在常数 $$O(1)$$ 量级，训练一开始就能稳定启动。

</details>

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

0.02 约等于 $$1/\sqrt{d}$$ 的量级（$$1/\sqrt{768} = 0.036$$），这是 Xavier 初始化的思路：保持每层输出的方差不随宽度变化（[神经网络基础第 3.1 节](/deep-learning/nn-basics/#31-参数初始化)）。

### 7.2 检查初始损失

初始化后，模型对下一个 token 的预测应接近均匀分布，损失接近 $$\ln V$$（训练前初始损失诊断见[神经网络基础第 3.1.3 节](/deep-learning/nn-basics/#313-训练前的初始损失检查与训练中诊断)）：

```python
idx = torch.randint(0, 50257, (4, 65))
_, loss = model(idx[:, :-1], idx[:, 1:])     # 输入和目标错开一位
print(loss)                                   # 约 10.99，ln(50257) = 10.825
_, wrong = model(idx[:, :-1], idx[:, :-1])    # 忘了错位：目标就是输入本身
print(wrong)                                  # 约 9.95，明显低于 10.8
```

第二行是一个有意思的现象：**忘了错位时，未经训练的模型损失就已经偏低**。因为权重共享，输出层给 token $$j$$ 的分数是 $$\mathrm{LN}_f(x^{(L)})\cdot W_E[j]$$，而残差流里本来就含有输入 token 的 embedding $$W_E[x_t]$$，所以“输出等于输入”天然得分更高。训练时这个漏洞会被迅速利用，损失降得很快，但模型什么也没学到。

## 8. 数据：从原始文本到训练 batch

前面几节写的是模型，模型的输入是一个 `[B, T]` 的整数张量。本节讲这个张量是怎么来的：下载原始文本，分词，存成 token 文件，切分训练集和验证集，训练时每一步取出一个 batch。代码在 `prepare_data.py` 和 `train_gpt2.py` 的 `DataLoaderLite`，整体做法和 build-nanogpt [[4]](#ref-4) 相同。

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
| 本文的用途 | [第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)的 CPU 实验 | 无 | [第 13 节](#13-复现完整的-gpt-2-124m-需要什么)的完整复现 |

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

线性预热加余弦衰减的学习率调度公式为：

<span id="eq-6"></span>

$$
\eta(t) = \begin{cases}
\eta_{\max}\cdot\dfrac{t+1}{T_{\text{warmup}}}, & t < T_{\text{warmup}}, \\[6pt]
\eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min})\!\left(1 + \cos\!\left(\pi\cdot\dfrac{t - T_{\text{warmup}}}{T_{\text{total}} - T_{\text{warmup}}}\right)\right), & T_{\text{warmup}} \le t < T_{\text{total}}
\end{cases}
\tag{6}
$$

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

- **AdamW**：给每个参数维护梯度的滑动平均（一阶矩）和梯度平方的滑动平均（二阶矩），用二者之比作为更新方向，各个参数的步长自动适应各自的梯度大小；权重衰减和梯度更新分开做。见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)。
- **权重衰减**：每步把权重朝 0 拉一点，防止个别权重变得过大，是一种正则化。
- **学习率预热（warmup）**：训练刚开始时参数是随机的，梯度方向很不可靠，AdamW 的二阶矩估计也还不准，这时用大学习率容易一步把模型推到很差的区域，损失发散。预热让学习率从接近 0 线性增加到峰值。
- **余弦衰减**：训练后期把学习率逐渐降低，让参数在损失的低谷里稳定下来，而不是在谷底附近来回跳。两者的曲线见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)。
- **梯度裁剪**：算出所有参数梯度拼成的一个大向量的范数（全局范数），超过 1.0 就把整个梯度按比例缩小到 1.0。偶尔遇到一个异常 batch，梯度突然很大，裁剪可以防止这一步把模型训坏；方向不变，只限制步长。
- **batch 大小**：每一步用来估计梯度的 token 数。越大，梯度的噪声越小，可以用越大的学习率，但每一步越贵。

**为什么 $$\beta_2 = 0.95$$。** 默认的 0.999 让二阶矩估计记住很久以前的梯度，大模型训练中偶尔出现的梯度尖峰之后，更新量会在很长一段时间里失准；0.95 让它更快适应。**为什么不衰减偏置和 LayerNorm。** 它们是一维的缩放和平移，参数很少，衰减它们只会削弱模型的表达能力，起不到正则化（见[神经网络基础第 3.3.2 节](/deep-learning/nn-basics/#332-正则化l2-与-l1)）作用。

### 9.2 完整的训练循环

上面的循环只够在 CPU 上跑几分钟。真正训练几个小时到几天，还需要梯度累积、混合精度（见[大规模训练篇第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）、定期评估和生成、日志、checkpoint 和断点续训。`train_gpt2.py` 把这些都放进一个文件，主循环是这样的：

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

**梯度累积**（原理见[大规模训练篇第 3.3 节](/deep-learning/large-scale-training/#33-梯度累积)）。124M 的配方要求一步约 50 万个 token（$$2^{19} = 524{,}288$$），一张显卡一次放不下 $$512 \times 1024$$ 的 batch。做法是一次只算 $$B \times T$$ 个 token，连续算 `grad_accum` 次，梯度在 `.grad` 里累加，最后更新一次。因为 `F.cross_entropy` 对 batch 取平均，每次的损失要先除以 `grad_accum`，累加的结果才等于大 batch 的平均梯度。`train_checks.py` 在一个小 GPT 上验证了这一点：8 条序列一次算的梯度，和 4 个 2 条序列的小 batch 各除以 4 再累加的梯度，最大差 $$8 \times 10^{-9}$$（浮点误差）；忘了除以 4，梯度的范数正好是 4.000 倍。

**混合精度。** `torch.autocast(dtype=torch.bfloat16)` 让矩阵乘法用 bf16 计算，参数、梯度和优化器状态仍然是 fp32。bf16 的指数位和 fp32 一样多，数值范围相同，小梯度不会像 fp16 那样下溢成零，所以不需要 fp16 训练时的 `GradScaler`。它只改变计算精度：在同一个小 GPT 上，fp32 的损失是 6.9517，bf16 autocast 是 6.9516。RTX 30 系列以后的显卡都支持 bf16。

**评估。** 每隔 `eval_every` 步，在**固定的**一批验证 token 上算平均损失（每次都 `reset()` 到验证集开头），这样不同步数的验证损失可以直接比较。评估前 `model.eval()` 关掉 dropout，评估后 `model.train()` 打开（见[神经网络基础第 3.3.5 节](/deep-learning/nn-basics/#335-train--eval-模式)）。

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

`--preset tiny` 是[第 12 节](#12-实验在-tiny-shakespeare-上训练小-gpt)的小配置，`--preset gpt2-124m` 是完整的 124M 配方（[第 13 节](#13-复现完整的-gpt-2-124m-需要什么)）；命令行参数可以覆盖其中任何一项。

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

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–3 行**：`@torch.no_grad()` 关闭梯度跟踪以省显存并加速推理；循环 `max_new_tokens` 步，每步自回归地追加 1 个新 token。
- **第 4 行**：`idx[:, -self.cfg.block_size:]` 在上下文超过 $$T_{\max}$$（1024）时截断最早的 token，防止位置编码 `wpe` 越界；前向返回 `[B, T, V]` 的 `logits`（未传 `targets` 故损失为 `None`）。
- **第 5 行**：只取最后一个位置 `logits[:, -1, :]`（形状 `[B, V]`），再除以 `temperature` 调节分布尖锐度（温度越低越接近贪心，越高越随机）。
- **第 6–8 行**：若启用 `top_k`，用 `torch.topk` 找出第 $$k$$ 大的分数 `kth`（保留末尾维度便于广播），把所有低于 `kth` 的位置设为 $$-\infty$$，经下一行 `softmax` 后概率严格为 0。
- **第 9–14 行**：若启用 `top_p`（核采样），先将概率降序排列得到排序值 `sp` 与原索引 `si`；`sp.cumsum(-1) - sp > top_p` 巧妙地**保留**使累积概率首次跨过 `top_p` 的那个边界 token，仅将它之后的长尾清零；再用 `scatter` 按原索引写回，并除以剩余概率之和重新归一化。
- **第 15–16 行**：按最终分布 `probs` 用 `torch.multinomial(probs, 1)` 采样出 `[B, 1]` 的下一个 token id，沿序列维 `dim=1` 拼回 `idx`，进入下一步。

</details>

各个解码策略的含义见 [LLM 基础第 6 节](/deep-learning/llm-basics/#6-生成解码策略)。这个实现每步都把整段前文重新算一遍，生成 $$n$$ 个 token 的计算量是 $$O(n^2)$$ 次 token 前向；实际系统用 KV Cache 把前文的 K、V 存起来，每步只算新 token，实现见[从 GPT-2 到 Llama 第 7.1 节](/deep-learning/gpt2-to-llama/#71-kv-cache生成时不重复计算)，系统级显存与吞吐分析见[高效推理篇第 3 节](/deep-learning/efficient-inference/#3-kv-cache)。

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

1. **GPT 在第 300 到 400 步之间超过了最好的 n-gram**（每 100 步评估一次，验证集第 300 步 2.65 bpc，第 400 步 2.55 bpc），最终把每字符比特数从 2.63 降到 2.20，同样的文本少用约 16% 的比特。n-gram 一旦看更长的上下文就过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）；GPT 用 128 个 token 的上下文，验证损失仍然一路下降。差别在于参数共享：相似的上下文得到相似的表示，没在训练集里出现过的组合也能给出合理的预测。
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

## 13. 复现完整的 GPT-2 124M 需要什么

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

1. **显存**（完整显存账本见[大规模训练篇第 3.1 节](/deep-learning/large-scale-training/#31-显存账本)）。参数、梯度和 AdamW 的两个矩都是 fp32，共 $$124\text{M} \times 16$$ 字节 ≈ 2 GB。激活值随 $$B$$ 线性增长。粗略估算：12 个 block 的激活在 $$B = 16$$ 时约 5 GB；logits 有 $$B \times T \times V = 16 \times 1024 \times 50304 \approx 8.2\times10^8$$ 个数，bf16 的 logits 本身按 2 字节算约 1.6 GB，计算交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）时转成 fp32 的副本按 4 字节算约 3.3 GB，反向时同样大小的 fp32 梯度又是约 3.3 GB，这几项共约 8 GB，合计约 13 GB，超过 3080 的显存。$$B = 8$$ 时约 7 GB，加上 2 GB 的状态，刚好放得下。放不下就用 `--B 4`，梯度累积的步数会自动加倍（$$B = 8$$ 时是 64，$$B = 4$$ 时是 128），每步的有效 batch 和训练结果都不变，只是更慢。
2. **磁盘。** token 文件 100 亿 × 2 字节 = 20 GB，另外 Hugging Face 的下载缓存还要占几十 GB，分词完可以删掉。
3. **时间。** 3080 的 bf16 算力约为 A100 的五分之一，按 8 张 A100 约 1.5 小时推算，一张 3080 跑完 100 亿 token 要两到三天。只跑十分之一（`--max_steps 1900`），几个小时就能得到一个能写出通顺英文的小模型。

本文的脚本没有包含的两项：多卡数据并行（DDP，用 `torchrun` 启动，见 build-nanogpt [[4]](#ref-4) 和[大规模训练篇第 5 节](/deep-learning/large-scale-training/#5-数据并行ddp)），和 HellaSwag 评估（build-nanogpt 的 `hellaswag.py`）。单卡训练用不到前者；后者只影响评估，不影响训练。

## 14. 总结

| 部分 | 实现要点 | 对应的公式或数字 |
|---|---|---|
| Embedding | token embedding + 可学习的位置 embedding | [式 (1)](#eq-1)；`wpe` 只有 1024 个位置 |
| 注意力 | 一个 `c_attn` 算 Q、K、V；`view` 再 `transpose` 分头；`is_causal=True` | [式 (2)](#eq-2)；缩放 $$\sqrt{d_h}$$ |
| MLP | $$d \to 4d \to d$$，GELU 的 tanh 近似 | |
| Block | pre-LN，两条残差 | [式 (3)](#eq-3) |
| 输出 | 最终 LayerNorm；`lm_head` 和 `wte` 共享权重 | [式 (4)](#eq-4)；参数量 124,439,808 |
| 初始化 | std 0.02；`c_proj` 再乘 $$1/\sqrt{2L}$$ | [式 (5)](#eq-5)；初始损失约 $$\ln V = 10.8$$ |
| 数据 | 文档前加 `<\|endoftext\|>`，拼成一条 token 流；uint16 分片；验证集不重叠；取 $$BT+1$$ 个 token 错开一位 | 100 亿 token = 20 GB |
| 训练 | AdamW（0.9, 0.95），只衰减矩阵；预热 + 余弦；梯度裁剪 1.0 | [式 (6)](#eq-6)；$$C \approx 6ND$$ |
| 训练脚本 | 梯度累积（损失除以步数）、bf16 autocast、固定验证集评估、定期生成、checkpoint 存优化器和数据位置 | 每步 $$2^{19}$$ token |
| 生成 | 截断到 $$T_{\max}$$，温度、top-k、top-p | |
| 官方权重 | 四类 Conv1D 矩阵要转置；跳过掩码缓冲区 | |

## 15. 自检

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

<details markdown="1">
<summary>参考答案</summary>

1. 注意力内部（分头成 $$[B, h, T, d_h]$$，注意力分数 $$[B, h, T, T]$$）、MLP 中间层（$$4d$$）、最后的 logits（$$V$$）。其余每个子层的输出都加回残差流，所以必须保持宽度 $$d$$。
2. `c_attn` 输出里同一个头的 $$d_h$$ 个维度是相邻的，先 `view` 才能把它们切成一组，再把头的维度换到前面。直接 `view(B, h, T, d_h)` 形状正确，但会把不同位置、不同头的数据混在一起。
3. 点积 $$q^\top k$$ 的方差和向量维度成正比，这里的向量是每个头的 $$d_h$$ 维；除以 $$\sqrt{d_h}$$ 让分数的方差保持在 1 附近，softmax（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）不会过早饱和。
4. 只作用在子层（注意力、MLP）的输入上；残差流从输入到最后一个 LayerNorm 之前都没有被归一化，是一条纯加法的通路。
5. 输入 embedding 和输出层都是 $$V \times d$$，共享后只存一份（GPT-2 small 省 3860 万）。代码上让两个模块的 `weight` 指向同一个 `Parameter`；数参数时用 `model.parameters()`，它对共享张量只返回一次。
6. 每个 block 往残差流里加两项，$$L$$ 层共 $$2L$$ 项，方差随层数线性累积；把这些层的初始权重缩小 $$\sqrt{2L}$$ 倍，累加后的方差与层数无关。
7. 约 $$\ln 50257 \approx 10.8$$。权重共享时，输出给 token $$j$$ 的分数是隐藏向量和 $$W_E[j]$$ 的内积，而隐藏向量里本来就含有输入 token 的 embedding，所以“预测输入本身”天然得分更高。
8. 每篇文档长度不同，单独 padding 会让短文档浪费大量计算；拼起来之后每个窗口都是真实的 token。`<|endoftext|>` 标出文档边界，告诉模型前面的内容和后面无关；生成时也可以用它作为“开始一篇新文档”的提示。
9. GPT-2 的 id 都小于 65536，uint16 每个 token 只占 2 字节，100 亿 token 是 20 GB，用 int64 要 80 GB。词表超过 65536（如 Llama 3 的 128K）时要用 uint32。
10. Tiny Shakespeare 是一整部按顺序排列的剧本，小实验一步只有 4096 个 token，顺序读取时一个 batch 全来自同一场戏，相邻几步的梯度高度相关（300 步时验证损失 4.46，随机窗口是 4.21）。FineWeb-Edu 的文档已经打乱，一步约 50 万 token、覆盖几百篇文档，顺序读取的 batch 本身就足够多样，还能保证每个 token 每个 epoch 恰好训练一次。
11. 偏置和 LayerNorm 参数是一维的、数量很少，衰减它们只会限制模型的平移和缩放能力，起不到正则化作用。$$\beta_2 = 0.95$$ 让二阶矩估计更快地忘掉旧梯度，梯度尖峰之后更新量更快恢复正常，大模型训练更稳定。
12. 每个小 batch 的损失除以累积步数再 `backward()`，这样累加得到的梯度等于大 batch 的平均梯度（忘了除，梯度是 $$k$$ 倍）。bf16 的指数位和 fp32 一样多，数值范围相同，小梯度不会下溢成零；fp16 的指数范围小，才需要 `GradScaler` 把损失放大再缩回来。
13. 优化器状态（AdamW 的一阶、二阶矩）、当前步数（学习率调度要接着算）、DataLoader 的位置和随机数状态（不重复训练已经见过的数据）、全局随机数状态。只存权重，续训相当于换了一个优化器重新预热（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）。
14. `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj` 的权重（原实现是 Conv1D，形状为 `[in, out]`）。`attn.c_proj` 是方阵，不转置也不会报错，只会输出错误结果，所以必须按名字转置。
15. 验证集从 2.63 bpc 降到 2.20 bpc。n-gram 只能对见过的上下文计数，上下文一长就过拟合；GPT 通过参数共享把相似的上下文映射到相似的表示，能用 128 个 token 的上下文而不过拟合，学到了角色名、诗行等长程格式。
16. 前几百步正常，之后训练和验证损失突然掉到接近零：目标 $$x_{t+1}$$ 就在输入里，模型学会了直接抄。验证时同样没有掩码，所以验证损失也很低。生成时最后一个位置没有下一个 token 可抄，只会输出重复的片段。

</details>

## 16. 要点回顾

- GPT-2 = token embedding + 位置 embedding → $$L$$ 个 pre-LN block（因果自注意力 + MLP，各一条残差）→ 最终 LayerNorm → 与 embedding 共享权重的输出层。
- 和官方 checkpoint 使用相同的模块名，参数量精确为 **124,439,808**；四个尺寸只改 $$L$$、$$h$$、$$d$$。
- 注意力：一个线性层算出 Q、K、V，`view` 再 `transpose` 分头，`F.scaled_dot_product_attention(is_causal=True)` 完成掩码和缩放。
- 初始化：std 0.02，写回残差流的投影层再乘 $$1/\sqrt{2L}$$；初始损失应接近 $$\ln V$$，否则先查实现。
- 数据：每篇文档前加 `<|endoftext|>`，拼成一条 token 流，存成 uint16 分片；验证集和训练集不重叠；DataLoader 取 $$BT+1$$ 个 token，`x` 和 `y` 错开一位。单个有序文档（Tiny Shakespeare）要随机取窗口。
- 训练脚本：梯度累积时损失除以累积步数；bf16 autocast 不需要 `GradScaler`；在固定的验证 token 上评估；checkpoint 要存优化器状态、步数和数据位置。
- 训练配方：输入和目标错开一位；AdamW $$(0.9, 0.95)$$，只衰减矩阵；预热 + 余弦；梯度裁剪 1.0。GPU 上再加混合精度、`torch.compile`、FlashAttention（见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention)）和梯度累积。
- 加载官方权重时，四类 Conv1D 矩阵按名字转置。
- 实验：289 万参数的小 GPT 在 Tiny Shakespeare 上 CPU 训练 18 分钟，验证集 2.20 bpc，好于最好的 n-gram（2.63），并学会了剧本的长程格式；去掉因果掩码后损失掉到 0.03，生成却只会重复，说明低得不正常的损失往往是信息泄露。
