---
date: 2026-05-01 00:00:00 -0800
tags: [Transformer]
keywords: >-
  Transformer, attention, self-attention, cross-attention, multi-head attention, positional encoding, mask, label smoothing, seq2seq, RNN.
summary: >-
  从 RNN seq2seq 的局限出发，引出注意力机制，再逐个模块讲解 Transformer：Embedding 与位置编码、缩放点积注意力、多头注意力、残差与 LayerNorm、Encoder、带 mask 的 Decoder、Cross-Attention、Label Smoothing 损失和逐词推理，每个模块给出公式和对应的 PyTorch 代码。
layout: note
title: "Transformer：从 Seq2Seq、注意力到完整架构"
description: "Transformer from RNN seq2seq to attention, multi-head attention, encoder-decoder, masks, label smoothing and inference, with formulas and PyTorch code."
---

<style>
.tf-fig{margin:1.2em 0}
.tf-fig svg{width:100%;height:auto;display:block;max-width:720px;margin:0 auto}
.tf-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.tf-fig svg .sm{font-size:11.5px;fill:#667085}
.tf-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Transformer：从 Seq2Seq、注意力到完整架构

Transformer 是 2017 年为机器翻译提出的模型 [[1]](#ref-1)，今天的 LLM（GPT、LLaMA）、视觉模型（ViT）以及扩散模型的主干网络（[DiT](/deep-learning/dit/)、Stable Diffusion 中 U-Net 的注意力层）都由它的基本模块搭成。它的核心是**注意力机制（Attention）**：序列中每个位置直接与所有其他位置计算相关度，再按相关度加权汇总信息，因此不需要像 RNN 那样逐步传递状态，可以整句并行计算。

本文按照"为什么需要注意力 → 注意力怎么计算 → 整个 Transformer 怎么搭 → 怎么训练和推理"的顺序展开：

1. **[第 1 节](#1-以-rnn-为代表的-seq2seq-模型回顾)** 回顾 RNN 做序列到序列（seq2seq）任务的方式，以及它的两个问题：无法并行、信息必须挤进一个定长向量。
2. **[第 2 节](#2-attention-流程和机制)** 介绍在 RNN 上加入的注意力机制，这是 Transformer 注意力的前身。
3. **[第 3 节](#3-transformer-框架和流程)** 逐个模块讲解 Transformer：Embedding（见[神经网络基础第 11.1 节](/deep-learning/nn-basics/#111-embedding)） 与位置编码、Self-Attention、Multi-Head Attention、残差（见[神经网络基础第 8 节](/deep-learning/nn-basics/#8-残差连接)）与 LayerNorm（见[神经网络基础第 9.1 节](/deep-learning/nn-basics/#91-四种归一化)）、前馈网络、Encoder、带 mask 的 Decoder、Cross-Attention、Label Smoothing 损失和逐词推理，每个模块都给出公式和对应的 PyTorch 代码。
4. **[第 4 节](#4-总结)、[第 5 节](#5-自检)、[第 6 节](#6-要点回顾)** 用一张表总结整个流程，给出自检题，并列出要点。

## 参考资料

本文主要参考 Transformer 原论文 [1] 和 Harvard NLP 的逐行实现 [5]，图解参考 [2][4][6]，注意力的代码入门参考 [3]；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：Vaswani et al. *Attention Is All You Need*. NeurIPS 2017. [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)。模型结构、缩放点积注意力、位置编码和训练设置都以它为准。
- <a id="ref-2"></a>**[2] 注意力机制的图解**：Jay Alammar. [Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention)](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/)。用动图讲 RNN seq2seq 和注意力，[第 1 节](#1-以-rnn-为代表的-seq2seq-模型回顾)、[第 2 节](#2-attention-流程和机制)的动图出自这里。
- <a id="ref-3"></a>**[3] 从零写注意力**：Sebastian Raschka. [Understanding and Coding the Self-Attention Mechanism of Large Language Models From Scratch](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html)。逐行代码实现 Self-Attention，适合最先看；只讲注意力，不涉及完整的 Transformer。
- <a id="ref-4"></a>**[4] 全流程动画**：Michael Phi. [Illustrated Guide to Transformers – Step by Step Explanation](https://towardsdatascience.com/illustrated-guide-to-transformers-step-by-step-explanation-f74876522bc0)（配套[视频](https://youtu.be/4Bdc55j80l8)）。每一步都有动画，没有代码。
- <a id="ref-5"></a>**[5] 逐行代码实现**：Harvard NLP. [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)。按论文逐段实现的 PyTorch 代码（不是原作者的代码，原作者的实现在 Google 的 tensor2tensor 中），本文[第 3 节](#3-transformer-框架和流程)的代码以它为基础，下文称为"参考实现"。
- <a id="ref-6"></a>**[6] 结构图解**：Jay Alammar. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)。全程用图展示张量的流动，没有公式，适合与本文对照阅读。

建议的阅读顺序：先看 [3] 和 [4] 建立直观，再读本文跟一遍公式和代码，最后对照 [5] 动手实现。想进一步理解注意力在大模型中的作用，可以看 Andrej Karpathy 在 Stanford CS25 的讲座 [Introduction to Transformers](https://www.youtube.com/watch?v=XfpMkf4rD6E)。

## 背景：序列、Embedding 与注意力

本节介绍后文用到的基础知识和基本概念。

### 需要的预备知识

- **神经网络基础**：全连接层 `nn.Linear`、ReLU、softmax（见[神经网络基础第 2.1 节](/deep-learning/nn-basics/#21-logits-与-softmax)）、交叉熵（见[神经网络基础第 2.2 节](/deep-learning/nn-basics/#22-交叉熵与-one-hot)）损失、反向传播（见[神经网络基础第 3 节](/deep-learning/nn-basics/#3-反向传播与-autograd)）和优化器。
- **PyTorch 张量操作**：`matmul` 的批量矩阵乘法（只对最后两维做矩阵乘，前面的维度当作 batch）、`view` / `transpose` 改变形状、广播（broadcasting）。[第 3 节](#3-transformer-框架和流程)的代码大量用到这些操作。
- 本站的 [VAE](/deep-learning/generative-models-1-vae/) 和 [GAN](/deep-learning/generative-models-2-gan/) 两篇不是本文的前置，但读完本文后可以接着读 [DiT](/deep-learning/dit/)，它把扩散模型的 U-Net（见[神经网络基础第 10.2 节](/deep-learning/nn-basics/#102-u-net)） 换成了本文的 Transformer。

### 基本概念

- **token 与词表（vocabulary）**：文本先被切成一个个 token（单词或子词），每个 token 在词表中有一个整数编号（id）。一个句子就是一个整数序列，例如 `[12, 5, 873, 2]`。
- **Embedding**：用一张可学习的查找表把每个 id 映射成一个 $$d$$ 维向量。长度为 $$n$$ 的句子因此变成一个 $$n\times d$$ 的矩阵，后面所有计算都在这个矩阵上进行。
- **seq2seq 任务**：输入一个序列、输出另一个序列，例如把英文句子翻译成中文句子。输入和输出的长度一般不同。
- **Encoder–Decoder**：Encoder 读完整个输入序列，把它编码成一组向量；Decoder 根据这组向量逐个生成输出 token，每一步都把已经生成的 token 作为输入。
- **注意力（Attention）**：对序列中的某个位置，计算它与所有位置的相关度，把相关度用 softmax 归一化成权重，再对所有位置的向量做加权平均。下图中，第 3 个 token 作为查询（query），与 4 个位置分别计算相关度，得到的权重相加为 1，输出是 4 个向量的加权和。

<figure class="tf-fig">
<svg viewBox="0 0 720 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="注意力机制示意图">
  <defs><marker id="tfa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#667085"/></marker></defs>
  <text x="20" y="40">输入序列</text>
  <g>
    <rect x="110" y="18" width="110" height="36" rx="8" fill="#e8f0fe" stroke="#4c6ef5"/><text x="165" y="41" text-anchor="middle">x₁ 小猫</text>
    <rect x="240" y="18" width="110" height="36" rx="8" fill="#e8f0fe" stroke="#4c6ef5"/><text x="295" y="41" text-anchor="middle">x₂ 坐在</text>
    <rect x="370" y="18" width="110" height="36" rx="8" fill="#fff4e5" stroke="#f08c00" stroke-width="2"/><text x="425" y="41" text-anchor="middle">x₃ 它（query）</text>
    <rect x="500" y="18" width="110" height="36" rx="8" fill="#e8f0fe" stroke="#4c6ef5"/><text x="555" y="41" text-anchor="middle">x₄ 上面</text>
  </g>
  <text x="20" y="110">相关度</text>
  <text x="20" y="128" class="sm">softmax 后</text>
  <g fill="#4c6ef5" opacity="0.85">
    <rect x="145" y="78" width="40" height="54"/>
    <rect x="275" y="120" width="40" height="12"/>
    <rect x="405" y="102" width="40" height="30"/>
    <rect x="535" y="126" width="40" height="6"/>
  </g>
  <text x="165" y="150" text-anchor="middle" class="sm">0.60</text>
  <text x="295" y="150" text-anchor="middle" class="sm">0.12</text>
  <text x="425" y="150" text-anchor="middle" class="sm">0.23</text>
  <text x="555" y="150" text-anchor="middle" class="sm">0.05</text>
  <g stroke="#667085" fill="none" marker-end="url(#tfa)">
    <path d="M165,158 C165,190 330,190 355,205"/>
    <path d="M295,158 C295,185 340,195 360,203"/>
    <path d="M425,158 C425,185 390,195 375,203"/>
    <path d="M555,158 C555,190 420,192 385,205"/>
  </g>
  <rect x="190" y="206" width="340" height="34" rx="8" fill="#ebfbee" stroke="#2f9e44"/>
  <text x="360" y="228" text-anchor="middle">输出 = 0.60·x₁ + 0.12·x₂ + 0.23·x₃ + 0.05·x₄</text>
</svg>
<figcaption>注意力的直观含义：代词"它"与"小猫"最相关，输出向量中"小猫"的信息占比最大。权重为示意数值。</figcaption>
</figure>

### 一个手算的数值例子

取 3 个 token，每个是 2 维向量，为了简单令 $$Q=K=V=X$$：

$$
X=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix},\qquad
\frac{QK^\top}{\sqrt{2}}=\frac{1}{\sqrt 2}\begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix}
$$

对每一行做 softmax 得到注意力权重 $$A$$，再乘以 $$V$$ 得到输出：

| token | 权重（对 x₁, x₂, x₃） | 输出 $$AV$$ |
|---|---|---|
| x₁ = (1, 0) | 0.401, 0.198, 0.401 | (0.802, 0.599) |
| x₂ = (0, 1) | 0.198, 0.401, 0.401 | (0.599, 0.802) |
| x₃ = (1, 1) | 0.248, 0.248, 0.503 | (0.752, 0.752) |

可以看到：每一行权重之和为 1；x₁ 与自己和 x₃ 的点积都是 1，与 x₂ 的点积是 0，所以它的输出主要由 x₁、x₃ 组成。输出的每一行都是 $$V$$ 各行的加权平均，形状与输入相同。

### 一个可以运行的最小实现

下面十几行实现了[第 3.4 节](#34-self-attention-单头注意力机制)的缩放点积注意力，第一部分复现上表，第二部分加上 Decoder 用的因果 mask（每个位置只能看到自己和之前的位置），并与 PyTorch 自带的 `F.scaled_dot_product_attention` 对比：

```python
import math, torch
import torch.nn.functional as F

def attention(q, k, v, mask=None):
    # q: (b, n, d_k), k: (b, m, d_k), v: (b, m, d_v), mask: 可广播到 (b, n, m)，0 表示屏蔽
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))   # (b, n, m)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)            # 屏蔽位置 softmax 后约为 0
    a = scores.softmax(dim=-1)                                  # 每一行和为 1
    return a @ v, a                                             # (b, n, d_v), (b, n, m)

# 1) 上面的数值例子：3 个 token，d = 2，Q = K = V = X
X = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]])
out, a = attention(X, X, X)
print(a.round(decimals=3)); print(out.round(decimals=3))

# 2) 带因果 mask 的自注意力，并与 PyTorch 自带实现对比
torch.manual_seed(0)
b, n, d = 2, 5, 8
x = torch.randn(b, n, d)
Wq, Wk, Wv = (torch.nn.Linear(d, d, bias=False) for _ in range(3))
q, k, v = Wq(x), Wk(x), Wv(x)
causal = torch.tril(torch.ones(n, n)).unsqueeze(0)              # (1, n, n)，下三角为 1
y, a = attention(q, k, v, causal)
y_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(y.shape, torch.allclose(y, y_ref, atol=1e-6))             # torch.Size([2, 5, 8]) True
print(a[0].round(decimals=2))                                   # 上三角全为 0
```

### 记号

后文的公式和代码使用下面的记号：

| 公式 | 代码 | 含义 | 典型值 |
|---|---|---|---|
| $$b$$ | `batch_size` | batch 大小 | 32 |
| $$n$$ | `seq_len` | 当前 batch 中句子的长度（不足的补 pad） | 几十 |
| $$m$$ | `src_len` | Cross-Attention 中 K、V 的长度（源句子长度） | 几十 |
| $$d_{model}$$ | `d_model` | embedding 维度，也是每层输入输出的维度 | 512 |
| $$h$$ | `h` | 注意力头数 | 8 |
| $$d_k=d_v$$ | `d_k` | 每个头的维度，$$d_{model}/h$$ | 64 |
| $$d_{ff}$$ | `d_ff` | 前馈网络中间层维度 | 2048 |
| $$N$$ | `N` | Encoder / Decoder 的层数 | 6 |
| $$V$$ | `vocab` | 词表大小 | 上万 |

$$Q,K,V$$ 分别是 query、key、value 矩阵；[第 1 节](#1-以-rnn-为代表的-seq2seq-模型回顾)回顾 RNN 时用 $$T$$ 表示句子长度、$$D$$ 表示 hidden units 个数，与这里的 $$n$$、$$d_{model}$$ 对应。

## 1. 以 RNN 为代表的 Seq2Seq 模型回顾

本节内容参考 [[1]](#ref-1)[[2]](#ref-2)。

RNN 和 LSTM 的共同点是每一个隐状态 $$\mathbf{h}_t$$ 的计算都依赖上一步的 $$\mathbf{h}_{t-1}$$，因此一个句子内的计算**无法并行**，训练很慢。LSTM 通过门控（gates）可以记住更长的距离，但仍然有梯度消失（见[神经网络基础第 3.3 节](/deep-learning/nn-basics/#33-梯度消失与爆炸)）问题，能有效利用的上下文长度有限；而且它每一步的计算比 RNN 多，训练有时更慢。

Transformer 原论文 [[1]](#ref-1) 对循环网络的评价：

> Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states $h_t$, as a function of the previous hidden state $h_{t-1}$ and the input for position $t$.
> 

下面先回顾 RNN 这类循环网络的基本结构，再引出注意力机制。

### 1.1 序列到序列的映射模型 Sequential to Sequential (seq2seq) Model

本小节的内容和动图主要来自 [[2]](#ref-2)。

sequence-to-sequence（seq2seq）模型就是把一个序列映射成另一个序列的模型：

![seq2seq_1.gif](/deep-learning/assets/transformer-study/seq2seq_1.gif)

以机器翻译的模型为例,这个序列可以是一个句子(单词序列),模型就会按照单词传入顺序一个一个处理:

![seq2seq_2.gif](/deep-learning/assets/transformer-study/seq2seq_2.gif)

### 1.2 RNN为代表的 seq2seq model 原理

通常这种 seq2seq model 都会给出一个 Encoder 和一个 Decoder,其中 Encoder 传入输入序列,将其编码为称作  context vectors (或者直接称为 context)的结果,然后传入 Decoder 解码出最终的输出。

![seq2seq_3.gif](/deep-learning/assets/transformer-study/seq2seq_3.gif)

机器翻译中也是如此

![seq2seq_4.gif](/deep-learning/assets/transformer-study/seq2seq_4.gif)

那么 context 是什么呢？对于**每个全部的输入 items，例如单词words，**它会被 Encoder 编码成为一个 context vector,  可以认为就是一个1D vector 向量（如果是高维那么flatten开后还是一维）。例如下图中设定了一个长度为 4 的 context vector（实际应用中通常更长一些，例如256, 512 or 1024等）。这个维度值通常就是 **hidden units or hidden size**。

![image.png](/deep-learning/assets/transformer-study/image.png)

在 Transformer 出现之前，Encoder 和 Decoder 通常都是循环神经网络（recurrent neural network, RNN）。recurrent 指的是同一组权重在每个时间步上重复使用：每读入一个 token，就用这组权重把"当前输入"和"上一步的隐状态"合成新的隐状态。

通常 context vector 的⻓度就是 RNN 模型的 hidden  units 的个数。例如如果设计一个 hidden units = 512 的 RNN/LSTM 网络,那么每个 context vector ⻓度 就是  512, 因此所有输入 items 的 context vectors 就是 Nx512 数组。

### 1.3 对原始输入单词做 **Vector Embedding**

在机器翻译任务中，我们通常首先要把原始的 word 单词先做一个 embedding 得到 embedding vector，然后再传入 RNN Encoder 中。这个 word embedding 有专门的算法来做，就类似一个 word to vector 的 one-on-one mapping，并且 vector 的结果考虑到了单词之间的语义信息（例如两个相近的单词的vectors也相近，之类的）。coding 时通常使用 pytorch 提供的 embedding 即可。通常 vector size 有200或者300之类的，数值上通常都是-1到1之间的。下图是以长度为 4 的 vector embedding 为例简化一下。

![image.png](/deep-learning/assets/transformer-study/image%201.png)

下面是 [[3]](#ref-3) 中的一段简单代码，将一个6个单词输入的句子中的每个 word index 映射到 embedding vector 上。

```python
import torch
sentence = 'Life is short, eat dessert first'
sentence_split = sentence.replace(',', '').split()
dc = {s:i for i,s in enumerate(sorted(sentence_split))}

sentence_int = torch.tensor([dc[s] for s in sentence_split])
print(sentence_int)

torch.manual_seed(123)
embed = torch.nn.Embedding(6, 16)
embedded_sentence = embed(sentence_int).detach()

```

注意，在代码实现中，我们通常是将每个word先转换成它对应的 word index integer，例如可以使用一个包含了全部 words 的 word-to-index dictionary。然后再将word index做 embedding得到 vector。

### 1.4 RNN流程和细节

下面总结 RNN 模型的流程（LSTM本质上和RNN是类似的，只是增加了多个gates操作使得对历史记忆能力提升了，框架不变）。首先看动图。

![RNN_1.gif](/deep-learning/assets/transformer-study/RNN_1.gif)

#### 1.4.1 单层RNN的计算步骤

RNN也分为单层和多层，这里首先以单层 single layer 为例。

RNN 中定义了 hidden state，长度就是 Hidden units 的长度。先只看当前输入：每个 hidden unit $$i$$ 有一个一维的 weight vector $$\mathbf{w}_i$$，它的长度和输入的每一个 word embedding vector $$\mathbf{v}_t$$ 长度相等，再加一个标量 bias $$b_i$$，做的事情就类似这样的点乘再求和：

$$
h_{it} = \mathbf{w}_i\mathbf{v}_t +b_i
$$

这里的 $t$ 就是输入单词的 index，而 $i$ 则是 hidden unit index， $b_i$ 是 *i*-th hidden unit 对应的 bias，注意它是一个标量。因此最后的 $h_{it}$ 也是一个标量。RNN 每次每次传入一个 $\mathbf{v}_t$ ，我们通常称为一个 time step，如上面的动图。

<div class="note-callout">
❗

<strong>注</strong>：本文中的某些符号的格式可能会有些不一致。比如通常应该用粗体表示向量，但是为了简单，本文有时候会忽略，因此请注意符号意义以及标量相乘和点乘的区别。

</div>

记 $D$ **是 #hidden units,** $T$ **是输入的句子的单词总个数**。

不妨以 $D=256$ 为例。那么，对于每一步 $t$ 像刚刚这样的 $h_{it}$ 的计算就会有 256 次，因此得到的全部的 256 个 $h_{it}$ 就组成了这一个 time step $t$ 的 **hidden state 的结果**，显然它是长度为 256 的一维向量，记录为：

$$
\mathbf{h}_t = (h_{1t}, h_{2t}, \ldots, h_{Dt})
$$

通常 RNN 还会考虑到上一步的 hidden state，并且最后要过一个非线性激活（标准 RNN 用 tanh），因此刚刚这个计算会纠正为这样：

$$
h_{it}=\tanh\big(\mathbf{w}_i \mathbf{v}_t + \mathbf{u}_i \mathbf{h}_{t-1} + b_i\big)
$$

$$\mathbf{h}_{t-1}$$ 就是上一步的 hidden state 结果，$$\mathbf{u}_i$$ 是第 $$i$$ 个 hidden unit 用来"看"上一步 hidden state 的循环权重（recurrent weight），它是一个向量，长度就是 #hidden units；$$b_i$$ 是标量 bias。把全部 hidden units 写成矩阵形式就是常见的 $$\mathbf{h}_t = \tanh(W_{xh}\mathbf{v}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b})$$。

<div class="note-callout">
❗

<strong>注</strong>：下面我画的示意图里写的 $b_i$ 指的就是这里的循环权重 $\mathbf{u}_i$（不是 bias），并且为了简洁省略了 bias 和 tanh。

</div>

可以看出，对于**每个 time step的计算中，使用的都是同一批即全部的 hidden units 中的** $\mathbf{w}, \mathbf{u}, b$ **一起运算**，而不是每次的输入都有新的。最终，重复了 $T$ 次（即**单词总个数**）计算后，得到了最终的 hidden state 结果，而这个**最后一个 time step 就是我们上面所称的 context vector** 了，可以看出它的长度是和 hidden units 相等的。

下面是我绘制的整个流程的计算示意图（下面图中以 **hidden units 改为 8** 为例方便绘制）。这里将核心运算画在了不同的框里是为了方便理解，每个框中的权重其实是同一批。对照这张图再看上面 RNN 的动图，可以看出动图中每个时间步做的就是这里的一列计算。注意图中有些向量没有用粗体。

![image.png](/deep-learning/assets/transformer-study/image%202.png)

不难看出，记输入 embedding vector 的长度为 $$E$$，这个 RNN 模块中的参数就是 $$D \times E$$（全部 $$\mathbf{w}_i$$）$$+ D \times D$$（全部 $$\mathbf{u}_i$$）$$+ D$$（全部 $$b_i$$），其中 $$D$$ 是 #hidden units。（PyTorch 的 `nn.RNN` 给两部分各配了一个 bias，所以是 $$D \times E + D \times D + 2D$$。）

另外，通常在 pytorch 等代码实现中，类似的 RNN 结构通常会同时返回：

1. 每一个 time step 得到的全部 hidden states 结果，即全部 $T$ 个单词的 $\mathbf{h}_1, \mathbf{h}_2, \ldots, \mathbf{h}_T$
2. 最后一个 time step $T$ 的 hidden state $\mathbf{h}_T$（即 context vector）。

#### 1.4.2 多层RNN结构

多层的 RNN 结构就相当于上面单层的一个扩展，上面这一排我们就认为是一层，因此多层就是（在图例中所示的上面）多增加几层，然后每一层的节点的输入是下面一层的 hidden state 输出。

下图给出了两层 RNN 的一个例子。这里每个符号增加了一个上标1和2代表了属于第1层和第2层（横向上看）。第2层的（下面方向来的）输入此时不是 $\mathbf{v}_t$，而是对应的第1层输出的 hidden state，其余的流程全都一样。整个网络的输出此时多了一层的结果，例如 pytorch LSTM 会同时返回：

1. 每一个time step得到的最后一层（图中就是第2层）的全部 hidden states 结果，即：

$$
\mathbf{h}_1^2, \mathbf{h}_2^2, \ldots, \mathbf{h}_{T}^2
$$

2. 最后一个时间步 $T$ 的所有层的 hidden state（图中就是 $\mathbf{h}_T^1, \mathbf{h}_T^2$）。

前者维度就还是 $T$，后者维度变成了 #Layers x #(hidden units)，因为每一层都会输出。例如，pytorch LSTM 的 API 介绍（[LSTM ‒ PyTorch 2.0 documentation](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)），它返回的参数中，output 就是1，而 $h_n$ 就是2。

![image.png](/deep-learning/assets/transformer-study/image%203.png)

#### 1.4.3 总结 RNN 并引出 Attention 机制

继续以机器翻译为例，RNN是这样工作的

![seq2seq_5.gif](/deep-learning/assets/transformer-study/seq2seq_5.gif)

Decoder 同样维护一个 hidden state，逐步向后传递，上图中没有画出。

下面是一个 seq2seq model 的完整的例子。下图中是把 Encoder module 和 Decoder Module 分别画了很多个 copy 方便理解，实际上还都是只有一个而已。这种结构的问题在于：整个输入句子只被压缩成最后一个 context vector，句子越长，前面的信息丢失越多。即使把 Encoder 的所有 hidden states 都传给 Decoder（例如 LSTM 的 output 返回的就是全部 hidden states），如果只是简单拼接或平均，这些 hidden states **之间也没有偏向性，即它们起到的作用（权重）是相同的**。注意力机制正是为了解决这个问题。

![seq2seq_6.gif](/deep-learning/assets/transformer-study/seq2seq_6.gif)

---

## 2. Attention 流程和机制

本节内容参考 [[2]](#ref-2)，动图均出自 [[2]](#ref-2)。

### 2.1 Attention 机制

相比于前面介绍的以 RNN 为代表的 seq2seq 模型传入的 hidden states，以 Attention 机制为基础的 Decoder 的区别是：

1. **它传入数据更多。**Attention机制会传入 Encoder 的每一个 time step 的全部的 hidden states到 Decoder，而不是像前面一样只传入最后一步的 states；
2. **它会提前对 hidden states 做一步额外操作：**给每个 hidden state 打一个评分（score），然后得到 scored/weighted hidden states，目的是将打分高的 hidden states 给较高的权重，提升其在 Decoder 中的作用，相反会降低得分低的 states 的重要性。

可以看出，**Attention 机制会有选择的对不同的数据给不同的"attention"**。这是因为，通常在以机器翻译为例的任务中，翻译结果中某些单词显然会和原始输入之间某一些单词关系更大，而和其他的单词关系小。注意力机制能够把关系紧密的输入和输出对应起来。

下图展示了这个机制的一个例子，可以看出它展示了上面的第1点，将全部的hidden states传入 Decoder。

![seq2seq_7.gif](/deep-learning/assets/transformer-study/seq2seq_7.gif)

这里用一个简单的例子介绍一下 Attention Decoder 流程具体在做什么事情。这里是以 step 4 为例（这里还是延续了此前的例子，即只有3个单词的输入。因此这里的 step4 其实就指的是 Decoder 的第1个step）。Attention Decoder首先会对 Encoder Hidden States做一个打分，然后用 hidden vector 和 scores 相乘得到加权 weighted states，最后再全部相加得到这一步的最终的 context vector。

![image.png](/deep-learning/assets/transformer-study/image%204.png)

### 2.2 Attention 流程

整个Attention流程机制如下所示。

![attention_tensor_dance.gif](/deep-learning/assets/transformer-study/attention_tensor_dance.gif)

打分在 Decoder 的每一个时间步都要重新做一次。动图中以 time step 4 即 Decoder 第一步（其实就是 Encoder 结束后，因为输入单词就3个）为例：

1. Decoder RNN 这一步的输入有两个：1) 上一步输出的单词的 embedding，因为这是 Decoder 第一步，这里用的是代表 `<END>` 这个单词的 embedding vector；2) Decoder RNN 上一步的 hidden state（第一步就用初始的 decoder hidden state）。全部的 Encoder hidden states 不进 RNN，而是在第 3 步打分时用到。
2. 接着就是常规的 RNN 流程。得到 Decoder Hidden States output vector $\mathbf{h}_i$;
3. 额外处理：用 Decoder 当前的 hidden state $\mathbf{h}_i$ 与 Encoder 的每个 hidden state 计算一个分数（例如点积，或一个小的可学习网络），再对所有分数做 softmax，使它们都在 0–1 之间且总和为 1。
4. 打分后，对每个score乘以对应的 hidden vector，再相加得到最终的 attention context vector。
5. 之后，将这个 attention context vector 和 Decoder RNN 返回的 hidden state 拼接到一起，组成更长的向量，作为一个新的 feedforward neural network 的输入，它的输出就是这一个 step 预测的单词（在整个 vocabulary 上的分布）。RNN 本身的 output 不再使用。
6. 对下一个时间步重复以上过程。

下面是这个流程的具体例子，用不同颜色深浅度代表 score 大小，很好显示单词之间的关联度。

![seq2seq_9.gif](/deep-learning/assets/transformer-study/seq2seq_9.gif)

另一个更长的机器翻译例子（英译法），对齐关系更明显（图源 [[2]](#ref-2)）：

![image.png](/deep-learning/assets/transformer-study/image%205.png)

这里的注意力仍然依附在 RNN 上：Decoder 的 hidden state 还是逐步计算的。Transformer 进一步去掉了 RNN，**只用注意力**来建模序列内部和序列之间的关系，这就是论文标题 *Attention Is All You Need* 的含义。

---

## 3. Transformer 框架和流程

本节内容参考 [[4]](#ref-4)[[5]](#ref-5)，代码以 [[5]](#ref-5) 为基础。

首先回顾注意力机制的特点：生成每个单词时，可以直接关注到任意一个历史单词。

在预测将来的每个单词时，attention机制可以将注意力集中到过去每一个关系紧密的历史单词上。

通过和 RNN 以及 GRU/LSTM 的对比可以更清楚：RNN的 reference window最小，体现为记忆力最短;  LSTM/GRUs 的框架可以更⻓一些。作为对比,注意力机制理论上可以利用任意长度的上下文（代价是计算量随序列长度平方增长），所有相关的历史信息都可以直接用到。下图出自 [[4]](#ref-4)：

![image.png](/deep-learning/assets/transformer-study/image%206.png)

### 3.1 Transformer 流程图

Transformer 的整体结构如下（原论文 Figure 1，图源 [[1]](#ref-1)），左边是 Encoder，右边是 Decoder：

![image.png](/deep-learning/assets/transformer-study/image%207.png)

整个框架流程可以分为几大模块：

- Data Preprocessing 预处理：包含 input embedding 和 Positional Encoding。
- Encoder 模块：针对输入数据做 Encoding，核心就是 Multi-Headed Attention
- Decoder 模块：针对输入和输出数据一起做 Decoding，核心也是 Multi-Headed Attention

其中的核心模块是 Multi-Headed Attention。它在 Transformer 中有两种用法：Q、K、V 来自同一个序列时称为 **Self-Attention**（Encoder 中的注意力、Decoder 中的第一个注意力）；Q 来自 Decoder、K 和 V 来自 Encoder 输出时称为 **Cross-Attention**（Decoder 中的第二个注意力，见 [3.8.3 节](#383-cross-attention-交叉注意力机制)）。

![image.png](/deep-learning/assets/transformer-study/image%208.png)

### 3.2 Data Preprocessing 数据预处理

数据预处理就包含两个部分： input word embedding 和 Positional Encoding 。

#### 3.2.1 输入处理 Input Embedding

这个没有变化，前面 Section 1.3 讲过了，将每个单词映射为一个 **embedding vector。**图中以 Embedding Dimension=3 为例。

![image.png](/deep-learning/assets/transformer-study/image%209.png)

**简单实现**

用一个6个单词的句子为输入（即认为vocabulary size=6），Embedding dimension=16。

```python
import torch
sentence = 'Life is short, eat dessert first'
sentence_split = sentence.replace(',', '').split()
# 使用当前sentence建立word-to-pos dictionary
dc = {s:i for i,s in enumerate(sorted(sentence_split))}
# 使用当前dictionary中每个单词的位置
sentence_int = torch.tensor([dc[s] for s in sentence_split])
print(sentence_int)

torch.manual_seed(123)
# Embedding会将word index映射到vector
embed = torch.nn.Embedding(len(sentence_split), 16)
embedded_sentence = embed(sentence_int).detach() # 6x16 array

```

而实际实现中，我们经常会用预定义的 vocabulary dictionary来定义 tokenizer，将每个word转成对应的 index，然后做 embedding。

**参考实现**

以下代码来自 [[5]](#ref-5)。

```python
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)
```

代码中经常用 $d_{model}$ **这个参数代表 embedding vector dimension**，例如 $d_{model}=512$。注意，Transformer标准流程中，做完 Embedding 后还会再乘以 $\sqrt{d_{model}}$ 做一下标准化缩放处理。

#### 3.2.2 Positional Encoding 增加位置信息到 Embedding Vectors

- 其他参考：[A Gentle Introduction to Positional Encoding in Transformer Models, Part 1 - MachineLearningMastery.](https://machinelearningmastery.com/a-gentle-introduction-to-positional-encoding-in-transformer-models-part-1/)

这一步就是流程图中的，接着 Input Embedding 后面的这个符号：

![image.png](/deep-learning/assets/transformer-study/image%2010.png)

原文说，目的是给 embedding vectors 增加一个 word position index 信息，原因是 Transformer 中已经没有 RNN 这种 recurrent network 结构了（即分为 time steps 这种1-by-1输入的流程），而是类似一群 Linear Layers 这种，因此需要对每个单词的 embedding 做一个位置上的区分和记录。

> Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence.
> 

作者的方法是增加一种特别的 position encoding 到 embedding vector 中。方法是使用了 sin/cos 函数。下图中的公式所示。

![image.png](/deep-learning/assets/transformer-study/image%2011.png)

其中 $pos$ 是 position index，即前面的 step 值，即每个单词传入顺序的 index ，范围就是 $[0,T-1]$， $T$ is max length of all sentences。而 $2i$ 和 $2i+1$ 是在 embedding dimension 中的 index 位置，所以 $i$ 的范围是 $[0, D/2-1]$，而 D 是 embedding dimension size，即图中的 $d_{model}$

上面公式是针对奇数和偶数的 embedding index 位置交替使用 sin/cos 函数计算。不难看出，最终每个单词的 Positional Embedding 结果也是长度 $D$ 的向量，因此可以和原始的 vector embedding X 相加，得到最终的 Positional Embedding Vector。即结果：X = X + PE。它会作为后面的整个 Encoder Layer 的输入。

值得注意的是，Positional Embedding 这个计算流程**是独立于 X 存在的**（即它并非X的函数），它**不包含待训练的参数**（代码中可以用 `requires_grad_(False)` 标明）

**参考实现**

以下代码来自 [[5]](#ref-5) 的 Positional Encoding 一节。

```python
class PositionalEncoding(nn.Module):
    "Implement the PE function."

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        # 注意这里只计算偶数位置，对应就是公式中的2i。
        # 另外这里用了 exp(-2i*ln(10000)/d_model) = 1/10000^(2i/d_model) 来计算公式里的分母（log 是
        # 自然对数）
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        # 按照位置的奇偶性来分配sin or cos计算
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # 最后增加最前面维度，方便和输入的x相加
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (b,T,d_model), pe: (1,max_len,d_model)
        # T通常是这个batch中的所有sentences的max length
        # max_len则通常是整个数据集全部sentences的max length，所以max_len>=T
        # 因此下面两者可以相加
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)

```

**NOTE for this code：**

- 它使用了 exp 和 log 结合的方式来计算公式中的 $10000^{2i/d_{model}}$（先算 $-2i \ln 10000 / d_{model}$ 再取 exp，得到的是它的倒数，数值上更稳定）。
- 注意公式中的 2i 和 2i+1 只是为了区分奇数和偶数位置。实现中，2i会作为整体传入，而它显然就是个偶数。因此 div_term 中只实现了偶数位置的计算，而在下面一行的 pe 计算时，分成 sin/cos 计算并放在 pe 中的对应的奇数和偶数的位置。
- 注意，Positional Embedding 的实现是无需参与训练的，因此要设置为 requires_grad_(False)

### 3.3 Encoder 流程图

整个 Encoder Layer 以及 Encoder Input 形式是这样。它包含了 N 个重复模块，每个模块称为一个 EncoderLayer，其中的核心是 Multi-Headed Attention 以及 Feed Forward。接下几个章节分开介绍。

![image.png](/deep-learning/assets/transformer-study/image%2012.png)

![image.png](/deep-learning/assets/transformer-study/image%2013.png)

### 3.4 Self Attention 单头注意力机制

Multi-Headed Attention 多头注意力机制的核心还是 Self Attention，也可以认为是 Single Headed Attention 单头机制。

Self Attention的流程如下图所示（注意不包括最上面最后的两个Concat和Linear层，它们是Multi-Headed Attention用的）。其核心是将上一步的结果即 Positional Embedding Vector 分成三个分支 Q, K, V 再分开处理。

![image.png](/deep-learning/assets/transformer-study/image%2014.png)

详细流程如下图（图源 [[3]](#ref-3)）。接下来分成多个小节分开解释。

![image.png](/deep-learning/assets/transformer-study/image%2015.png)

Self attention模块的输入 **x** 是 embeded vector array，图中记为 $n \times d$ 维度， $n$ 是 number of tokens（代码实现中经常记为 seq_len，定义为当前batch的所有句子的最长的单词个数max length of tokens/words of all sentences in the batch）， $d$ 就是 embedding vector dimension，比如常见例子是512。

#### 1) 通过 Linear Layers 计算 Q, K, V

首先 Encoder Layer 会将输入的 Positional Embedding Vectors 传入三个 Linear Layers，分别是 Query, Key,  Value层，得到三个数组 **Q,K,V**。从图中不难看出，**Q,K** 的 embedding 维度是相同的，即 $d_q=d_k$ ，而 **V** 的 embedding 维度是 $d_v$ 可以不同。实际实现中这三个维度通常都相同，例如多头注意力里一个常见的例子 $d_q=d_k=d_v=64$ 。**Self Attention** 和 **Cross Attention** 的区别不在维度，而在于 Q 和 K、V 来自哪里：前者三者都来自同一个输入，后者 Q 来自 Decoder、K 和 V 来自 Encoder 的输出（后面讲），所以 Q 和 K 的**token 个数**可以不同。

#### 2) Q and K 点乘得到 Scores 数组

直接两个数组相乘：

$$
 Scores=QK^T
$$

Scores数组代表了每个输入向量（即单词）和其他单词之间的关系程度（比如数值越大代表关系越紧密），也代表了模型会尽量 focus 到那些单词上。它是 $n\times n$ 的方阵。其中每一行 ith row 就代表了 ith word 和其他所有 words 之间的 attention scores，即关系的紧密程度等。

这里是一个 $d_q=d_k=d_v=3$ 的例子（注意下图左边Q和K的维度颠倒了，应该是Q是4x3，K是3x4才对）。右图是一个scores的例子，可以表明单词之间的相关性。

![image.png](/deep-learning/assets/transformer-study/image%2016.png)

#### 3) 修改尺度 **Scaling Down Attention Scores**

这里就是简单将 Score matrix 除以 $\sqrt{d_k}$ 。原因是：如果 q、k 的每一维是均值 0、方差 1 的独立变量，它们点乘的结果方差是 $d_k$，$d_k$ 越大数值越大。数值很大时 softmax 会非常"尖"，几乎变成 one-hot，这时 softmax 的梯度非常小（vanishing gradient），训练很难进行。除以 $\sqrt{d_k}$ 正好把方差拉回 1（原论文 3.2.1 节的解释）。

![image.png](/deep-learning/assets/transformer-study/image%2017.png)

Attention Scores 数组的含义其实就是每个 token 和其他 tokens 的关联度打分。

#### 4) 使用 Mask 屏蔽 Invalid Tokens (Optional but common)

前面得到的 Attention Scores 数组的含义其实就是每个 token 和其他 tokens 的关联度打分。不过，batch 中经常会有句子末尾补上的 pad token，它们不对应任何真实单词，需要屏蔽。原因是，我们的训练数据比如句子的 words 个数即每个句子长度显然很可能不同，而训练中的Batch则必须是一个固定大小的数组，例如 (batch_size, seq_len)，其中 seq_len 是一个对于当前batch的固定值，通常设定成当前batch中全部句子的最大长度（有时也会设置成一个全局的整个数据集的全部句子的最大长度）。因此，不难看出，batch中会有很多句子会提前结束。那么**句子结束到 seq_len 这一段**如何处理？通常我们的做法是给这一段**pad一个默认的invalid index，例如 pad 0**，并把 id=0 认为是 invalid token。（不在词表中的单词则不同：它们会被映射到一个专门的 `<unk>` token，`<unk>` 是正常参与计算的 token，不会被 mask。）这样的话，在计算 scores 数组时，我们要排除掉这些 invalid token 和其他 tokens之间的关联，即将这些位置 mask 掉，使得 softmax 之后它们的权重是 0（具体怎么做见下面，不是直接把 scores 设成 0）。

![image.png](/deep-learning/assets/transformer-study/image%2018.png)

这个实现就比较直观了，我们只需要设计一个针对 words ID 的一个binary mask，将那些 ID=0 的位置标记出来为0，剩下的是1即可。例如，如果 word ID 数组是 src is (batch, seq_len），保存的是batch每个句子每个单词对应的 word integer ID，创建它的时候已经做了 pad 0 操作在每个句子末尾。因此，它对应的 mask 就是 `src_mask = (src != pad)` ，where pad=0，很简单。而为了后续使用，还要接着用 unsqueeze(-2)（即 unsqueeze(1)）操作变成 (batch_size, 1, seq_len)，这样就可以作用到 scores 数组上。

scores数组是 (batch, seq_len, seq_len)。方法可以使用 `scores = scores.masked_fill(src_mask == 0, -1e9)`。这里 `masked_fill()` 支持 broadcasting，它会将 mask (batch_size, 1, seq_len) 先变成 (batch_size, seq_len, seq_len) 然后再将 scores 中 mask 为 0 的位置设置为一个很大的负数 -1e9（作用相当于 $$-\infty$$）。之所以不设成 0，是因为接下来要用 Softmax(Scores) 把 scores 转成 [0,1] 之间的概率：softmax 的公式是 $$e^{x_i}/\sum_j e^{x_j}$$，score 为 0 时 $$e^0=1$$，仍会分到权重；只有 score 趋于 $$-\infty$$ 时 $$e^{x}\to 0$$。代码中用 -1e9 而不用真正的 -inf，是为了避免整行都被屏蔽时 softmax 出现 NaN。

**不过，在 Encoder 和 Decoder 中使用的 mask 不同，**这是因为 Encoder 的输入是整个输入句子，每个单词都可以看到句子里过去和未来的全部单词，因此这时的 mask 只需要屏蔽 pad，如上面所示。而 Decoder 则不同，它是逐个预测单词的，预测当前单词时不能用到未来的单词（训练时虽然整句一起送进去，也要用 mask 把未来的单词挡住）。因此这时的 mask 的设计需要屏蔽掉未来单词的影响。具体参见后面 Decoder 中的介绍。

#### 5) 使用 Softmax 平衡 Softmax of Scaled Scores

接着是对全部的 scores 数值做 softmax，目的显然就是将数值转变为概率值，同时数值较大的score就会显得更大并且比较接近1.0，较小的score会进一步压缩为更小的。这使得后面更加容易focus 到较高的 scores 上面。

这一步后得到的结果就是最终的 **attention score matrix**。

$$
 A=\textbf{Softmax}(Scores)
$$

注意 Softmax 的计算是在**最后一个维度即dim=-1上**。如果是上面的图例的话就是右图中的横向的维度，它会将每一行的scores数值变到0-1之间，同时保留相对大小（而同一行的scores总和是1.0）。

![image.png](/deep-learning/assets/transformer-study/image%2019.png)

#### 6) 将 Softmax Scores 和 Values 相乘

注意力的输出就是权重矩阵与 V 相乘：

$$
\textbf{Output}=AV
$$

不过注意这次数组相乘的顺序是刚刚得到的 attention score matrix A 在前面，V在后面。从前面流程图看出，A is $n \times n$ ，而 V is $n \times d_v$ ，这样相乘后才会得到 $n \times d_v$ 的最终结果.

![image.png](/deep-learning/assets/transformer-study/image%2020.png)

<div class="note-callout">
💡

Query、Key、Value 的含义可以类比检索系统（出自 Cross Validated 上的<a href="https://stats.stackexchange.com/questions/421935/what-exactly-are-keys-queries-and-values-inattention-mechanisms">一个回答</a>）：

The key/value/query concept is analogous to retrieval systems. For example, when you search for  videos on Youtube, the search engine will map your query (text in the search bar) against a set of  keys (video title, description, etc.) associated with candidate videos in their database, then present  you the best matched videos (values).

对应到注意力：query 相当于搜索框中输入的内容，key 相当于数据库中每条数据的标签（标题、关键字），value 相当于数据本身（视频）。query 与每个 key 的点积就是这条数据的匹配分数，最终的输出是所有 value 按匹配分数加权后的结果。区别在于检索系统只返回最匹配的几条，注意力返回的是所有 value 的"软"加权平均。

</div>

#### 总结流程

用简单的计算公式总结一下整个 Attention 的流程如下：

$$
\begin{align*}Q,K,V &= Linear_Q(X),Linear_K(X),Linear_V(X)\\Scores &= QK^T / \sqrt{d_k}\\Scores &= Mask(Scores) \\A &= Softmax(Scores) \\Output &= AV\end{align*}
$$

#### 参考实现

以下代码来自 [[5]](#ref-5)。PyTorch 2.0 之后也自带了同样功能的 `F.scaled_dot_product_attention`（背景一节的最小实现中用它做了对比）。这里只给出 attention 函数本身：它的输入已经是 Q、K、V，三个 Linear 层在调用前完成。

```python
# Attention定义
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    # Q,K,V的维度个数不确定，self attention时候是(b,n,d)，而multi-head attention
    # 则会是 (b,h,n,d)。不过无论哪一种，我们只针对最后两个维度做矩阵相乘，因此只需要转置
    # K的最后两维。而 torch.matmul(A,B) 计算中，如果A,B前1个或2个维度相同，那么它只做
    # batch multiplication，即只针对每个batch的最后两个维度做乘法，保留前面的维度. 
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # mask 有两种：Encoder 里的 src_mask 只屏蔽 pad；Decoder self-attention 里的 tgt_mask
    # 还要屏蔽未来单词，因为 Decoder 是逐个预测单词的，单词不能和未来单词相关联，
    # 于是要用一个下三角的 mask 将上三角部分给清掉。这里用了-1e9一个很大的负数，是为了
    # 使得计算 softmax 后这个值变成0.
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    # softmax针对最后一个维度
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    # (n,n) x (n,d_v) = (n,d_v)
    return torch.matmul(p_attn, value), p_attn
```

### 3.5 Multi-Headed Attention 多头注意力机制

Multi-Headed Attention 其实就是上面的 Single Head 的扩展，相当于 Single Head attention 的多个副本，各个 head 之间相互独立，即每个 head 有自己单独的query, key, value矩阵（这和RNN那种稍微复杂一点的多层还不一样，后者是层之间有联系的)。**出发点是,每个 Head 会学到不同类别的关联信息**。流程是下左图。

多头注意力机制其实就完全是使用了 $h$ 个 Self Attention 并行而已， $h$  **is number of heads，**没有其他特别之处。如下左图的 two-headed attention。当然，因为维度升高了一维，即多了一个 h，因此实现上稍有区别。另外，当Attention计算完成后，需要将全部 heads 的结果给再次合并 concatenate 起来，最后再经过一层 Linear，如下面右图。

![image.png](/deep-learning/assets/transformer-study/image%2021.png)

流程上可以看出，多头注意力机制首先还是用 attention 机制，只是用在多头上。不过注意，最后 attention 结束后，还要**把所有heads的结果给合并 concatenate 到一起，最后再过一层 Linear Layer**（流程图中的上面红框）。而 self attention 则不需要这一步。

#### 参考实现

以下代码来自 [[5]](#ref-5)。多头机制内部仍然调用前面的 attention 函数。

参考实现中，attention() 方法的输入直接就是Q,K,V，而它们的计算是在外面实现的。这是为了方便 self attention 和 cross attention 可以用同一个attention接口，只是Q,K,V的实现不同而已。多头机制中会再引入一个新的参数 h 代表 number of heads（一个常见的值是 h=8），而此时 Attention 的输入即 embedding vector array 会因此多了一个维度，从前面讲的 $(b, n, d_{model})$  变成了 $(b,h,n,d_k)$ ，其中 h is number of heads，而 $d_k = d_{model} // h$（取整数）。即，其实它就相当于将最后一个维度 $d_{model}$ 给分解成两个维度 h 和 $d_k$ 了，变化流程是: $(b, n, d_{model}) \rightarrow (b, n, h, d_k) \rightarrow (b, h, n, d_k)$ ，其中最后一步是转置了第1和2这两个维度。这种维度增加和变化并不会影响 Attention 的计算，因为我们只针对这里的 Q,K,V 的最后两个维度做计算。

例如，经常用 d_model=512, h=8，那么此时 $d_k=512/8=64$（其实这里的 $d_k$ 就是前面Attention机制中的那个 $d_k$ ）。

```python
# Multi-Head Attention中生成Q,K,V并调用Attention
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        ...
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        ...

    def forward(self, query, key, value, mask=None):
        # 通常输入的Q,K,V还是三个维度 (batch_size, seq_len, d_model)
        if mask is not None:
            # 增加 head 维度: (b, 1, seq_len) -> (b, 1, 1, seq_len), 或 (b, n, n) -> (b, 1, n,
            # n)
            mask = mask.unsqueeze(1)
        batch_size = query.size(0)

        # 对Q,K,V都经过对应的Linear层。下面是一个简洁写法。
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, h, d_k)
        # NOTE: 1) these two lines are equivalent to the following commented lines for each
        # of query, key, value:
        # 2) the zip(A,B) operation can align the length of A and B by taking the minimum
        # length of the two, and
        #   here A,B could be either list or tuples.
        query, key, value = [
            lin(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]
        """
        # 上面的简单写法展开后如下所示，下面是以Query为例，K,V类似。
        # Split the above lines into the following commented lines for each of query, key,
        # value:
        # (batch_size, seq_len, d_model)
        query = self.linears[0](query)
        # (batch_size, seq_len, h, d_k), since d_k = d_model // h
        query = query.view(batch_size, -1, self.h, self.d_k)
        # (batch_size, h, seq_len, d_k), since we want to compute attention on the last two
        # dimensions, for each head
        query = query.transpose(1, 2)
        """

        # 直接调用attention()方法，里面已经设计好，可以处理多头机制
        # x: (batch_size, h, seq_len, d_k), attn: (batch_size, h, seq_len, seq_len)
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # 合并全部heads的结果，然后恢复 (batch_size, seq_len, d_model) 的形式
        # concat results of all heads together and merge the two dimensions.
        # (batch_size, h, seq_len, d_k) -> (batch_size, seq_len, d_model), since d_model = h
        # * d_k
        # What this line does is:
        # 1) transpose(1, 2): Swaps dimensions 1 and 2, changing tensor from shape
        # [batch_size, h, seq_len, d_k] to [batch_size, seq_len, h, d_k]
        # 2) contiguous(): Makes the tensor contiguous in memory after transposing, which is
        # a MUST and required for view() to work correctly, otherwise
        # it will raise an error during runtime (since transpose() only changes the "viewing"
        # shape of the tensor but not the memory layout, while the
        #   view() function MUST take a continuous tensor to reshape).
        # 3) view(batch_size, -1, self.h * self.d_k): Reshapes the tensor to [batch_size,
        # seq_len, d_model] where d_model = h * d_k
        # The -1 automatically calculates the seq_len dimension based on the total number of
        # elements
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)

        # It might be not that necessary to release memory here, but just to be safe that
        # they won't be used anywhere else after this.
        del query, key, value

        # 最后经过Linear层
        # Remember to run the last linear layer. (batch_size, seq_len, d_model) ->
        # (batch_size, seq_len, d_model)
        return self.linears[-1](x)

```

### 3.6 Encoder中 Attention 后的其他操作

流程上看，多头注意力操作后，还有几个相关的操作。如下右边图。可以看出它要经过两个 Add & Norm，并且中间夹一个 Feed Forward层，下面说明。

![image.png](/deep-learning/assets/transformer-study/image%2022.png)

#### 1) Residual Connection

这个就是直接将 Muti-Headed Attention 的输入 X 和输出加起来即可。多头注意力机制中最后有一层 Linear，可以确保输出的 dims 和输入 X 尺度相同。

$$
X = X + Multi\_Headed\_Attention
$$

![image.png](/deep-learning/assets/transformer-study/image%2023.png)

#### 2) Layer Normalization

针对上一步的 Residual Connection 结果，做一个 LayerNorm(.)。 参考实现中，LayerNorm 只作用在最后一个维度即 d_model 维度上。

LayerNorm 的定义见 PyTorch 文档 [nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html#torch.nn.LayerNorm)。 

#### 3) Position-wise Feed-Forward Networks

针对上一步的 Layer Norm 的结果，引入这个 Position-wise Feed-Forward Module（有时也被称为 Point-wise）。它只包含两个Linear Layers以及中间的一个 ReLU 层。并且注意，这个结束后，在最后还会**再次引入一个 residual connection**。

![image.png](/deep-learning/assets/transformer-study/image%2024.png)

写成公式就是 $$\text{FFN}(x)=\max(0,\,xW_1+b_1)W_2+b_2$$。两个 Linear 层中间的维度会升高，论文中第一个 Linear 是 $$(d_{model}, 2048)$$，第二个是 $$(2048, d_{model})$$，$$d_{model}=512$$，即中间层是输入的 4 倍。注意力层只负责在 token 之间混合信息，本身是线性加权；FFN 对每个 token 独立地做非线性变换，升维让这一步有更大的容量。所谓 position-wise，指的是同一个 FFN 的参数作用在每个位置上，位置之间不交互。

#### 总结流程

整个Attention之后的全部后续环节操作如下：

$$
\begin{align*}
X &= X + Multi\_headed\_result \\
X &= LayerNorm(X) \\
X &= X + Linear(ReLU(Linear(X)))\\
X &= LayerNorm(X)
\end{align*}
$$

不难看出，这里 Residual Connection 和 LayerNorm 都用了两次。

<div class="note-callout">
❗

<strong>注：论文和参考实现的 LayerNorm 位置不一样。</strong>上面的公式是原论文的写法，先残差相加再 LayerNorm，即 $X = \text{LayerNorm}(X + \text{Sublayer}(X))$，称为 Post-LN。而下面参考实现 <a href="#ref-5">[5]</a> 里的 `SublayerConnection` 写的是 `x + dropout(sublayer(norm(x)))`，即先对子层的输入做 LayerNorm，再残差相加：$X = X + \text{Sublayer}(\text{LayerNorm}(X))$，称为 Pre-LN。Pre-LN 训练更稳定，后来的 GPT 等模型基本都用它；代价是残差相加后的结果没有被归一化，所以 Encoder 和 Decoder 的最后都要再补一层 LayerNorm（<a href="#373-encoderlayer-模块以及最终的-encoder-class">3.7.3 节</a>代码里的 `self.norm`）。

</div>

#### 参考实现

以下代码来自 [[5]](#ref-5)。

我们再看一下多头注意力机制和后续操作这整个模块：

![image.png](/deep-learning/assets/transformer-study/image%2025.png)

其实不难看出，开始的 Multi-Headed Attention + Add&Norm，以及后面的 Feed Forward + Add&Norm，这俩模块是一个套路，都是一个开头的 Module + 后面的 Add&Norm。因此，代码实现上可以定义一个类做这个操作，可以让代码更简洁。

参考实现中定义了一个 SublayerConnection 类，将 LayerNorm 和 Add Residual 操作都放在其中，然后用一个输入参数 sublayer 来切换第一个模块是 Multi-Headed Attention 或 Feed Forward.

```python
# SublayerConnection用于封装几个相关操作：dropout, LayerNorm以及Residual Connection
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        # 注意LayerNorm只作用在最后一个维度即 d_model 维度上（实现中size=d_model)
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        # 这里定义了LayerNorm以及Add Residual的重复操作（注意是 Pre-LN：先 norm 再进 sublayer，见上面
        # 的注），并且输入sublayer，它可以
        # 是Multi-Headed Attention，也可以是 Feed Forward，这样就避免重复实现，使代码简洁
        return x + self.dropout(sublayer(self.norm(x)))

# FeedForward实现
class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        # 通常中间会升维，例如d_model=512, d_ff=2048
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))

# 调用就很方便了
...
self.sublayer = clones(SublayerConnection(size, dropout), 2)
x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask)) # Multi-Headed attention 
x = self.sublayer[1](x, self.feed_forward) # Feed Forward

```

### 3.7 整个 Encoder 的代码实现

本小节把前面各小节的代码组合成完整的 Encoder，代码来自 [[5]](#ref-5)；另有一份基于 [[5]](#ref-5) 的英译中实现 [Annotated-Transformer-English-to-Chinese-Translator](https://github.com/cuicaihao/Annotated-Transformer-English-to-Chinese-Translator) 补充了更多图示，可以参考。

前面已经讲述了 Encoder 的全部基础模块了。从流程图可以看出，整个 Encoder 包括 N 个 EncoderLayer，每个 EncoderLayer 包括前面讲述的那些基础模块。

![image.png](/deep-learning/assets/transformer-study/image%2026.png)

#### 3.7.1 Attention 和 MultiHeaded Attention

直接照搬前面讲述过的代码即可。

```python
def clones(module, N):
    """
    Produce N identical layers.
    复制N个module模块返回list of modules. 用处很多所以为了简洁定义了这个函数
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

def attention(query, key, value, mask=None, dropout=None):
    """

    Args:
        query: size [b, n, d_model] for single head, or [b, h, n, d_q] for multi-headed
        key: size [b, m, d_model] for single head,
             or [b, h, m, d_k] for multi-headed. d_q = d_k
        value: size [b, m, d_model] for single head or [b, h, m, d_v] for multi-headed.
        mask: size [b, 1, m] for src_mask, or [b, n, n] for tgt_mask
        dropout: nn.Dropout, dropout layer

        NOTE: Transformer 流程中有 2 Self Attentions 和 1 Cross Attention:
        self-attention: Q,K,V 来源相同(都是src 或都是 tgt), 此时m=n,
            且 mask 会对应 src_mask or tgt_mask
        cross attention: 那么通常 Q 来自 tgt 而 K,V 来自 src,
            此时 n=tgt_seq_len, m=src_seq_len, 两者通常不同, 而对应的 mask 是 src_mask

        实现中的 d_q, d_k, d_v 通常是完全相等的,
        且 d_q = d_k = d_v = d_model // h, h is the number of heads
        例如 d_model = 512, h = 8, d_q = d_k = d_v = 64

    Returns:
        output: torch.Tensor, attention output, [b, n, d_model] or [b, h, n, d_v]
        p_attn: torch.Tensor, attention weights (scores), size [b, n, m] or [b, h, n, m]
    """
    d_k = query.size(-1)

    # Q: (b,h,n,d_q), K: (b,h,m,d_k), d_q = d_k, 而 n,m 在 cross attention 时不等
    # NOTE: matmul(A,B)中, 如果A,B前面1-2维度完全相同并且后两维可以支持数组相乘, 那么它的结果就是
    # multiplication per batch,
    # 即它会认为前面两维 b,h 是 batch 然后对后两维相乘. 结果就是 (b,h,n,m)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # NOTE: 两种情况
        # 1) self attention: mask=src_mask or tgt_mask: [b, 1, n] or [b, n, n], 此时 scores都
        # 是[b, h, n, n] (n=m)
        # 2) cross attention: mask=src_mask: [b,1,m], 此时 scores=[b, h, n, m]
        # "masked_fill()" supports broadcasting, 所以无论哪种情况都可以运行
        #
        # 注意这里将等于0的位置设置为很大的负数 -1e9（相当于 -inf），而不是0。这是因为此后 scores 要做
        # softmax，
        # 其公式是 e^x/sum(e^x)，我们希望 softmax 后这些 invalid 位置的权重为 0，而只有 e^(-inf)=0
        scores = scores.masked_fill(mask == 0, -1e9)

    # 只针对最后一个维度计算 softmax
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)

    # 最后和V相乘, [b,h,n,m] * [b,h,m,d_v] -> [b,h,n,d_v]
    return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        # h: number of heads (e.g. 8), d_model: embedding size (e.g. 512), dropout: dropout
        # ratio (e.g. 0.1)
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0

        # We assume d_v always equals d_k
        self.d_k = d_model // h  # e.g. 512 // 8 = 64
        self.h = h  # e.g. 8

        # Clone a list of 4 Linear layers. First 3 for Q,K,V, last for the final linear
        # output layer
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: torch.Tensor, query tensor, size [batch_size, seq_len, d_model]
            key: torch.Tensor, key tensor, size [batch_size, seq_len, d_model]
            value: torch.Tensor, value tensor, size [batch_size, seq_len, d_model]
            mask: torch.Tensor, mask tensor to mask out certain positions,
                size [batch_size, 1, seq_len] or [batch_size, seq_len, seq_len]

        Returns:
            output: torch.Tensor, attention output, size [batch_size, seq_len, d_model]
        """
        if mask is not None:
            # 增加 head 维度，使同一个 mask 作用到所有 h 个头上:
            # (b, 1, seq_len) -> (b, 1, 1, seq_len)，或 (b, seq_len, seq_len) -> (b, 1,
            # seq_len, seq_len)
            mask = mask.unsqueeze(1)
        batch_size = query.size(0)

        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, h, d_k)
        # NOTE: 1) these two lines are equivalent to the following commented lines for each
        # of query, key, value:
        # 2) the zip(A,B) operation can align the length of A and B by taking the minimum
        # length of the two, and
        #   here A,B could be either list or tuples.
        query, key, value = [
            lin(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]
        """
        # Split the above lines into the following commented lines for each of query, key,
        # value:
        # (batch_size, seq_len, d_model)
        query = self.linears[0](query)
        # (batch_size, seq_len, h, d_k), since d_k = d_model // h
        query = query.view(batch_size, -1, self.h, self.d_k)
        # (batch_size, h, seq_len, d_k), since we want to compute attention on the last two
        # dimensions, for each head
        query = query.transpose(1, 2)
        """

        # x: (batch_size, h, seq_len, d_k), attn: (batch_size, h, seq_len, seq_len)
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # concat results of all heads together and merge the two dimensions.
        # (batch_size, h, seq_len, d_k) -> (batch_size, seq_len, d_model), since d_model = h
        # * d_k
        # What this line does is:
        # 1) transpose(1, 2): Swaps dimensions 1 and 2, changing tensor from shape
        # [batch_size, h, seq_len, d_k] to [batch_size, seq_len, h, d_k]
        # 2) contiguous(): Makes the tensor contiguous in memory after transposing, which is
        # a MUST and required for view() to work correctly,
        # otherwise it will raise an error during runtime (since transpose() only changes the
        # "viewing" shape of the tensor but not the memory
        # layout, while the view() function MUST take a continuous tensor to reshape).
        # 3) view(batch_size, -1, self.h * self.d_k): Reshapes the tensor to [batch_size,
        # seq_len, d_model] where d_model = h * d_k
        # The -1 automatically calculates the seq_len dimension based on the total number of
        # elements
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)

        # It might be not that necessary to release memory here, but just to be safe that
        # they won't be used anywhere else after this.
        del query, key, value

        # Remember to run the last linear layer. (batch_size, seq_len, d_model) ->
        # (batch_size, seq_len, d_model)
        return self.linears[-1](x)
```

#### 3.7.2 使用 SublayerConnection 实现 FirstModule + Add & Norm

此后定义 SublayerConnection instance 并在调用 forward() 时，再传入不同的 sublayer。

```python

# SublayerConnection封装几个操作：dropout, LayerNorm以及Residual Connection
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

# FeedForward实现
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        # 通常中间会升维，例如d_model=512, d_ff=2048
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))
```

#### 3.7.3 EncoderLayer 模块以及最终的 Encoder Class

每个 Encoder Instance 中包含 N 个相同的 EncoderLayer.

```python
class EncoderLayer(nn.Module):
    """
    包括两个步骤:
    1) MultiHeadedAttention -> SublayerConnection (包含 LayerNorm -> Add Residual)
    2) FeedForward -> SublayerConnection (包含 LayerNorm -> Add Residual)
    Dropout 层已经在 SublayerConnection 添加了, 这里只是传入 dropout ratio
    """

    def __init__(self, size, self_attn, feed_forward, dropout):
        # size: embedding size, 通常等于 d_model, self_attn 和 feed_forward 要提前定义好,
        # dropout: dropout ratio
        # size 在 EncoderLayer 里用于 SublayerConnection 中 LayerNorm 的定义, 另外 Encoder 也会读
        # 取 layer.size 定义最后的 LayerNorm
        super(EncoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

    def forward(self, x, mask):
        # x: (batch_size, seq_len, d_model)
        # mask: (batch_size, 1, seq_len) or (batch_size, seq_len, seq_len)
        # return: (batch_size, seq_len, d_model)
        #! NOTE: 注意 SublayerConnection() 的第二个参数是关于 attention 的函数而不是数值。
        #! 这是因为，从SublayerConnection.forward()函数不难看出，它的第二个参数sublayer在里面用法是
        #! sublayer(.)，即它应该是一个 Layer module, 因此设计成函数作为输入便可以用做 Layer module
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        # 第2步就是 FeedForward -> SublayerConnection
        return self.sublayer[1](x, self.feed_forward)

class Encoder(nn.Module):
    """
    这就是 Encoder 最顶层的类了, 它包含 N 个相同的 EncoderLayer, 例如 Transformer 中一个例子 N=6
    """

    def __init__(self, layer, N):
        # 调用时, layer 通常是提前定义好的 EncoderLayer, N的一个例子 N=6
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        # x: (batch_size, seq_len, d_model)
        # mask: (batch_size, 1, seq_len) or (batch_size, seq_len, seq_len), depends on
        # self.layers API
        # return: (batch_size, seq_len, d_model)
        # 输入的x,mask这个接口完全取决于EncoderLayer.forward()的定义
        for layer in self.layers:
            x = layer(x, mask)

        # 注意整个 Encoder 结束后, 参考实现又加上了一层 Layer Norm, 流程图上并没有。原因是这份代码用的是
        # Pre-LN 写法 (见 3.6 节的说明): 每个子层只对输入做 LayerNorm, 残差相加后的结果没有归一化,
        # 所以最后要补一层 LayerNorm, 让送进 Decoder 的输出是归一化过的
        return self.norm(x)
```

#### 3.7.4 建立 Encoder Instance

这里是如何使用 Encoder Class 建立 Instance。注意这代码还包含了 Transformer 的其他模块，例如 Decoder, Generator 等。

```python
def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    """
    Args:
        src_vocab: source vocabulary size,
        tgt_vocab: target vocabulary size
        N: number of repeated EncoderLayer and DecoderLayer modules,
        d_model: embedding size
        d_ff: feed forward layer size,
        h: number of heads
        dropout: dropout ratio
    """
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    pos_embed = PositionalEncoding(d_model, dropout)

    encoder = Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)
    decoder = Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N)
    src_embed = nn.Sequential(Embeddings(d_model, src_vocab), pos_embed)
    tgt_embed = nn.Sequential(Embeddings(d_model, tgt_vocab), pos_embed)
    generator = Generator(d_model, tgt_vocab)

    model = Transformer(encoder, decoder, src_embed, tgt_embed, generator)

    # This was important from their code.
    # Initialize parameters with Glorot / fan_avg.
    # Paper title: Understanding the difficulty of training deep feedforward neural networks
    # Xavier
    # 参考实现中的初始化方法 (Xavier/Glorot uniform)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
```

### 3.8 Decoder 全流程

整个 Decoder 流程如下图。

![image.png](/deep-learning/assets/transformer-study/image%2027.png)

Decoder流程的特点是：

- 和Encoder类似的，Decoder的核心模块也是 Multi-Headed Attention，只是它会用多个 Attention Modules来增大网络；
- 和Encoder不同的，Decoder中间的Multi-Headed Attention模块同时引入Encoder的输出结果和Decoder前面的Output的Decode结果，用于建立 Input 和 Output 之间的关联。
- 另一点和 Encoder 不同的是，**Decoder 需要 word-by-word prediction来预测下一个 token**，因此它不能有 Output 这块的未来信息。它预测每一个单词时，会用到 Encoder 对**整个输入句子**的输出（通过 cross attention），以及 Decoder 已经生成的全部历史单词。推理时它只能一个一个单词地生成；训练时则把整个目标句子一次性送进去（teacher forcing），靠 look-ahead mask 保证每个位置只能看到它之前的单词，这样不用写循环也能并行训练。

#### 3.8.1 Data Preprocessing 数据预处理

这点其实和整个Transformer的 Encoder开始前的数据预处理完全相同。参见 Section 3.2。

#### 3.8.2 First Multi-Headed Attention 第一个多头注意力模块

Decoder中的第一个多头注意力模块依然还是 Self Attention，其输入的 Q, K, V 全都来自 Decoder 最开始的输入 tgt。其结构和 Encoder 中的多头注意力模块是完全相同的，但一些细节稍有不同。因为 Decoder 是 word-by-word prediction，每次通过历史的所有单词来预测未来的一个单词。训练时为了并行，我们还是会把整个目标句子一次性输入，因此在计算 Attention 中的那个 Score Matrix（即 $QK^T$ 的结果）之后、softmax 之前，必须要屏蔽掉和未来信息相关的那些 scores 值。

如下面右图所示的是 Self Attention 中的 Softmax 的结果，显然划掉的那些数值是不存在的，因为它们都用到了未来信息。

![image.png](/deep-learning/assets/transformer-study/image%2028.png)

为了实现这点，作者引入了一个新的 Look-Ahead Mask，作用是将Softmax数组的右上三角部分都变成一个极小值。

![image.png](/deep-learning/assets/transformer-study/image%2029.png)

这里填的是 $$-\infty$$（代码中用 -1e9）而不是 0，原因与 [3.4 节](#34-self-attention-单头注意力机制)相同：softmax 之后只有 $$e^{-\infty}=0$$ 才能让这些位置的权重为 0。

再次回顾一下 Encoder 的 Attention 中的这个 mask 矩阵的设计。它的作用是屏蔽掉 scores 中的某些元素。为何需要？这是因为，我们的训练数据通常是句子 sentences，而每个句子的长度显然是不同的，而训练中的Batch则通常是一个固定大小的数组，例如 (batch_size, seq_len)，其中 seq_len 是一个对于当前batch的固定值，通常设定成当前batch中全部句子的最大长度（有时也会设置成一个全局的整个数据集的最大长度）。因此，不难看出，batch中会有很多句子结束后是空的。那么如何处理？通常我们的做法是，**给句子后面pad一个默认的invalid index，例如 pad 0**，并把 id=0 认为是一个 invalid token（不在词表中的单词映射到 `<unk>`，不属于这一类）。这样的话，在计算 scores 数组时，我们想要排除掉这些 invalid token 和其他 tokens之间的关联，即将这些位置 mask 掉（softmax 之后权重为 0）。

Encoder 中的 Attention 使用的 src_mask 和 Decoder 中使用的 tgt_mask 作用不同。src_mask 用在 Encoder 的 self attention 和 Decoder 的 cross attention 中（cross attention 的 K、V 来自 Encoder，屏蔽的是 src 里的 pad），而 tgt_mask 只用在 Decoder 的 self attention 中。因为 Encoder 中每个单词可以看到整个输入句子，因此 src_mask 只需要屏蔽掉 pad，即 id=0 的位置。因此它的实现非常简单：`src_mask = (src != 0)` 即可，其中 src 就是 (b, seq_len)，它在创建时 dataset 时建立，包含的是每个单词对应的 word idx。

而 tgt_mask 则不然，因为 Decoder 中当前单词是不能看到未来信息的，因此 tgt_mask 不但要屏蔽 invalid token，还要屏蔽未来token，后者就是上面讲的 look-ahead mask 来实现的。因此 tgt_mask 最终就是相当于 src_mask 这种形式的 mask 和 look-ahead mask 的“且&”操作的结果。

代码实现时，用 `torch.triu()` 先得到上三角阵，再取反得到下三角的 look-ahead mask，与 pad mask 做"且"运算得到 tgt_mask。

```python
#Encoder 中的src_mask的设计：很简单，只需要屏蔽invalid token即id=0的地方即可，这里通常pad=0
src_mask= (src!= pad).unsqueeze(-2)

# Decoder tgt_mask 设计
def make_std_mask(tgt: torch.Tensor, pad: int) -> torch.Tensor:
    # [batch_size, 1, seq_len], all original non-zero elements are 1, and the rest 0 (by
    # default pad=0)
    # NOTE 本方法用于建立 Decoder 中使用的 tgt_mask，它既要屏蔽 pad（id=0），
    # 还要屏蔽未来的 words。下面这行是为了前者。
    tgt_mask = (tgt != pad).unsqueeze(-2) # (b, 1, seq_len)

    # NOTE: here the subsequent_mask() returns the look-ahead mask [1, seq_len, seq_len],
    # with
    # all lower left triangle is 1 (include diagonal) the rest 0. So how and why this "&"
    # operation works
    # on two tensors with size [batch_size, 1, seq_len] and [1, seq_len, seq_len]? The answer
    # is that,
    # pytorch will broadcast the two tensors to fit each other's size. That is, it first
    # broadcasts the left
    # tensor [batch_size, 1, seq_len] to [batch_size, seq_len, seq_len], and also broadcast
    # the right tensor
    # [1, seq_len, seq_len] to [batch_size, seq_len, seq_len], and then do the "&" operation.
    # So the final result
    # is a [batch_size, seq_len, seq_len].
    # 这里 & 后面的mask就是为了屏蔽未来words，因此设置成了一个binary下三角阵，下三角部分和对角线上都是1，其
    # 余是0。两个 masks做了
    # 且运算后得到最终的mask，兼顾了两种功能。
    tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)
    return tgt_mask # (b, seq_len, seq_len)

def subsequent_mask(size):
    # 计算binary下三角阵，下三角和对角线是1，其余是0
    attn_shape = (1, size, size)
    # triu() 生成上三角矩阵，diagnoal=1表明去掉对角线，其结果是只有右上三角是1（不包括对角线），其余是0。
    # 接下来返回的是 subsequent_mask == 0，因此取反后，只有左下角和对角线是1，其余是0。
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(
        torch.uint8
    )
    return subsequent_mask == 0
```

#### 3.8.3 Cross-Attention 交叉注意力机制

Decoder 中接下来（第二个） Attention 模块是 Cross Attention。顾名思义，它和 Self Attention 区别是，前者的输入的 QKV 会来自两个不同的来源，因此称为 Cross 交叉注意力。如下图。

![image.png](/deep-learning/assets/transformer-study/image%2030.png)

流程如下图，其实它和 Self-Attention 几乎一样，区别是：

1. Q, K, V 的来源有所不同。通常，Q 的来源是 target data 即 Decoder 中的输入，而 K, V 来源则是 Encoder 的输出结果（且 K, V 的来源相同，例如图中的 $x_2$）。因此两者的 number of tokens 显然可能不等。不过这其实完全不影响计算流程，所有的计算还是 Self Attention 中的计算不变，只是中间变量的 sizes 可能有所区别，例如中间的 $QK^T$和 $A$ 等数组。
2. mask 的设计有所区别。上一小节已经讲了。

![image.png](/deep-learning/assets/transformer-study/image%2031.png)

#### 3.8.4 整个 Decoder 流程实现

Decoder 中的剩下的模块，即本章 Section 3.8 中剩下没讲的，其原理都和 Encoder 中的完全相同，例如 Add & Norm, Feed Forward 等。这里就不再重复了。

代码实现中，和 Encoder 类似的， Decoder 中也会设计 DecoderLayer ，然后用 Decoder Instance 包括 N 个相同的 DecoderLayer。对比 EncoderLayer 和 DecoderLayer，后者多增加了一个 Cross Attention + 后续的 Add & Norm 模块。

![image.png](/deep-learning/assets/transformer-study/image%2027.png)

```python
class DecoderLayer(nn.Module):
    """
    和 EncoderLayer 类似但是会多一个步骤, 包括3个步骤:
    1) MultiHeadedAttention (self attention with target data only)
       -> SublayerConnection (包含 LayerNorm -> Add Residual)
    2) MultiHeadedAttention (cross attention, takes input both Encoder output
       and the last self attention output) -> SublayerConnection
    3) FeedForward -> SublayerConnection

    Dropout 层已经在 SublayerConnection 添加了, 这里只是传入 dropout ratio
    """

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        # size: embedding size, 通常等于 d_model
        # self_attn, src_attn, feed_forward 要提前定义好, 其中 src_attn 是使用了 Encoder source
        # data 的 attention 机制
        # dropout: dropout ratio
        # 类似的, size 在 DecoderLayer 里用于 SublayerConnection 中 LayerNorm 的定义, Decoder 也
        # 会读取 layer.size
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (batch_size, seq_len, d_model)
        # memory: (batch_size, src_len, d_model)
        # src_mask: (batch_size, 1, src_len), tgt_mask: (batch_size, seq_len, seq_len)
        # return: (batch_size, seq_len, d_model)
        # ! NOTE: 同样类似 Encoder 中的定义, 这里的某些 SublayerConnection() 的第二个参数是关于
        # attention的函数而不是数值。
        #! 这是为了将其作为类似一个 Layer 的形式传入

        # 1) MultiHeadedAttention (self attention) -> SublayerConnection (包含 LayerNorm ->
        # Add Residual)
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        # 2) MultiHeadedAttention (cross attention) -> SublayerConnection
        x = self.sublayer[1](x, lambda x: self.src_attn(x, memory, memory, src_mask))
        # 3) FeedForward -> SublayerConnection
        return self.sublayer[2](x, self.feed_forward)

class Decoder(nn.Module):
    """
    这就是 Decoder 最顶层的类了, 和 Encoder 很类似, 它包含 N 个相同的 DecoderLayer, 例如 N=6
    """

    def __init__(self, layer, N):
        # layer 通常是提前定义好的 DecoderLayer, N的一个例子 N=6
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (batch_size, tgt_len, d_model), memory: (batch_size, src_len, d_model)
        # src_mask: (batch_size, 1, src_len), tgt_mask: (batch_size, tgt_len, tgt_len)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)

        # 类似 Encoder, 这里当 Decoder 结束后, 参考实现也加上了一层 Layer Norm
        return self.norm(x)
```

### 3.9 整个 Transformer 架构实现

除了前面讲述的 Encoder 和 Decoder 外，注意 Decoder 后面最后来接着一个 Linear + 一个 Softmax，这一部分合并称为 Generator。它作用很简单，将 Decoder 输出的 (b, seq_len, d_model) 数组转成最终的输出 out = (b, seq_len, vocab) 的数组。这里 vocab 就是 Target Dataset 的 vocabulary size。我们目标是预测单词，而代码实现中，预测单词是通过预测其概率值来实现的。即，对于每个单词，我们都预测整个 vocab 中的全部单词的概率，然后期待我们希望的单词对应的概率值最大，其余的值都非常小。

![image.png](/deep-learning/assets/transformer-study/image%2032.png)

整个 Transformer 就包括了 Encoder, Decoder, Generator 这几个模块了。Generator 以及整个 Transformer Class 的代码实现：

```python
class Generator(nn.Module):
    """
    Generator 就是 Decoder 之后到最终输出的这几层, 很简单只包含 Linear -> Softmax.
    其中 Linear 作用是将最后一维的 Embedding size (d_model) 重新变为 vocab_size,
    而 Softmax 则是将数值重新变成概率值
    """

    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        # return: (batch_size, seq_len, vocab)
        # 注意最后使用了 log(softmax) 而不是 softmax
        return F.log_softmax(self.proj(x), dim=-1)

class Transformer(nn.Module):
    """
    Transformer 就是 Encoder + Decoder + Generator.
    参考实现 [5] 把这个类命名为 EncoderDecoder, 这里改名为 Transformer
    (前面提到的英译中实现也是这样命名的)
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        # encoder, decoder, src_embed, tgt_embed, generator 都是提前定义好的. 注意:
        # 1) src_embed, tgt_embed 都包括了 Word Embedding -> Positional Embedding 这两个步骤,
        # 通常可以用 src_embed = nn.Sequential(Embedding, PositionalEmbedding) 这样提前定义好然后
        # 传入
        # 2) generator只是传入进来但没有包含到流程中, 它会在外面显式调用, 方便操作

        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def encode(self, src, src_mask):
        # src: (batch_size, seq_len)
        # src_mask: (batch_size, 1, seq_len) or (batch_size, seq_len, seq_len)
        # return: (batch_size, seq_len, d_model)
        # NOTE 注意 src 是 raw word ID 数组, 因此预先要做 Embedding
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        # memory: (batch_size, seq_len, d_model), basically the Encoder result on src
        # src_mask: (batch_size, 1, seq_len) or (batch_size, seq_len, seq_len)
        # tgt: (batch_size, seq_len)
        # tgt_mask: (batch_size, seq_len, seq_len)
        # return: (batch_size, seq_len, d_model)
        # NOTE 注意 tgt 也是 raw word ID 数组, 因此预先要做 Embedding
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        # src: (batch_size, src_len), tgt: (batch_size, tgt_len)
        # src_mask: (batch_size, 1, src_len), tgt_mask: (batch_size, tgt_len, tgt_len)
        # return: (batch_size, tgt_len, d_model)
        # 注意它只有 Encode -> Decoder 流程, 不包括 Generator, 后者会在外面显式调用
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)
```

以及建立整个 Transformer Model Instance 的代码

```python
def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    """
    Args:
        src_vocab: source vocabulary size,
        tgt_vocab: target vocabulary size
        N: number of repeated EncoderLayer and DecoderLayer modules,
        d_model: embedding size
        d_ff: feed forward layer size,
        h: number of heads
        dropout: dropout ratio
    """
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    pos_embed = PositionalEncoding(d_model, dropout)

    encoder = Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)
    decoder = Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N)
    src_embed = nn.Sequential(Embeddings(d_model, src_vocab), pos_embed)
    tgt_embed = nn.Sequential(Embeddings(d_model, tgt_vocab), pos_embed)
    generator = Generator(d_model, tgt_vocab)

    model = Transformer(encoder, decoder, src_embed, tgt_embed, generator)

    # This was important from their code.
    # Initialize parameters with Glorot / fan_avg.
    # Paper title: Understanding the difficulty of training deep feedforward neural networks
    # Xavier
    # 参考实现中的初始化方法 (Xavier/Glorot uniform)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
```

### 3.10 Loss 设计

#### 3.10.1 Label Smoothing Loss

Label Smoothing 出自 Szegedy et al. *Rethinking the Inception Architecture for Computer Vision*（[arXiv:1512.00567](https://arxiv.org/abs/1512.00567)），Transformer 原论文训练时使用了 $$\epsilon_{ls}=0.1$$ [[1]](#ref-1)。

我们使用 Transformer 来预测未来的每个单词，那么如何计算 Loss？常规的想法是：我们预测的是整个 vocab 单词库中所有单词的概率值，其中那个我们需要的正确的单词的概率是最大的，其余尽量最小。即，我们预测一个长度是 $y=[v]$ 的向量，假设正确的单词即 Groundtruth Word ID 的位置是 $j$ 的话，我们期待是 $v_j$ 最大，例如 1.0，其他全部位置的 $v_i$ 都尽量小，例如 0.0。这样的 y 就可以认为是一个 **Groundtruth Distribution 即真实分布了。**然后，用我们的网络预测值 $\hat{y}$ 和这个真实值 $y$ 对比计算 Loss 即可，例如可以用 KL Divergence 来计算两个分布之间的距离： [https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html#kldivloss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html#kldivloss) 

举例：例如 $v=8$ , 对应的 Groundtruth word ID index $j=3$ ，那么理想的 $y = [0,0,0,1,0,0,0,0]$

问题在于，one-hot 目标要求正确位置的概率等于 1，这只有在 logits（见[神经网络基础第 2.1 节](/deep-learning/nn-basics/#21-logits-与-softmax)） 趋于无穷大时才能达到，模型会被推向过度自信（over-confident），容易过拟合、泛化变差。因此，Label Smoothing 方法的作用是：生成一种经过平滑的分布 $y'$ ：它的 Groundtruth word ID 这个位置的值是一个 confidence 值，通常不是1.0，而是通常稍微低于1.0，例如 0.9。而其他位置的值中，对应 PAD 单词所在的位置依然是 0， 剩下的值则是一个很小的值而不是0，通常这样计算： $s/(v-2)$ ，其中 $s$ 是 smoothing factor，它通常就等于 1 - confidence。例如这里就是 1-0.9=0.1。而分母的 $v-2$ 的目的是减去PAD和正确的位置这两个位置，确保整个分布的总和还是1.0。

例如，前面同样的例子中, 假设 PAD 所在位置是 0， $v=8$ ,  那么平滑后的分布就变成了： $y'=[0.0,\ 0.0166,\  0.0166,\  0.9,\  0.0166,\  0.0166,\  0.0166,\  0.0166]$

平滑后的目标不再要求正确位置的概率为 1，相当于一种正则化（见[神经网络基础第 6.2 节](/deep-learning/nn-basics/#62-正则化l2-与-l1)）。原论文 [[1]](#ref-1) 的观察是：label smoothing 会让模型的 perplexity（见[LLM 基础第 2.2 节](/deep-learning/llm-basics/#22-训练目标交叉熵和困惑度)） 变差（模型对预测更"不确定"），但翻译的准确率和 BLEU 分数更高。

```python
class LabelSmoothing(nn.Module):
    """
    Implement label smoothing regularization technique.
    实现一个 smoothing distribution 来替代传统的 distribution 的比较方式. 具体见 forward() 中的记录
    """

    def __init__(self, size, padding_idx, smoothing=0.0):
        # size: vocabulary size 注意这个不是 d_model 了
        # padding_idx: index of padding token in vocabulary, usually 0
        # smoothing: smoothing parameter (epsilon), default is 0.0 (no smoothing) 通常用较小的
        # 值例如 0.1
        super(LabelSmoothing, self).__init__()

        # KLDivLoss expects log probabilities as input and probabilities as target
        # reduction="sum" means the loss will be summed over all elements
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing  # Probability assigned to correct class
        self.smoothing = smoothing  # Smoothing parameter (epsilon)
        self.size = size  # Vocabulary size
        self.true_dist = None  # Store distribution for visualization/debugging

    def forward(self, x, target):
        # x: model output logits after log_softmax, shape [b, v], where v is vocabulary size
        # target: groundtruth true labels, shape [b]
        # return: loss value
        #NOTE: 通常 x 传入时就已经被reshape成了只有2个维度, 即类似 [b,n,v] -> [b*n,v], 故 x=[b,v] 中
        # 的 b 其实指的是 batch size * seq_len. target同理, 被reshape成了只有1个维度, 类似 [b,n] ->
        # [b*n]

        # Ensure input has correct vocabulary size dimension
        assert x.size(1) == self.size

        # Create a copy of input tensor to build our smoothed target distribution
        # [b, v]
        true_dist = x.data.clone()

        # Fill with small probability for all classes
        # We divide by (size-2) to account for correct class and padding token
        # 默认全部赋予一个非常小的值, 例如 smoothing=0.1, size=10000, 那么这个值接近 1e-5
        # [b, v]
        true_dist.fill_(self.smoothing / (self.size - 2))

        # Put the confidence (1-smoothing) probability on the correct class
        # unsqueeze(1) converts target from [batch_size] to [batch_size, 1]
        #!NOTE: self.scatter_(dim, index, src) is a very useful function, it will copy
        #! the value of src to the index position of the dim dimension.
        #! 它的作用是将 src 中的每个数值 src[i,j] 赋给 self 数组中的第 dim 维度下的第 index[i,j]
        #! 这个位置. 即: 它只修改第 dim 维度. 例如这里, true_dist is (b, v), dim=1, index is (b,1)
        # ! 而 src=self.confidence 是一个 scalar 固定值. 因此, dim=1 说明修改的是 true_dist 的 v 这
        # 个
        # ! 维度即 vocab. 具体的话就是 true_dist[0,index[0][0]] = src, true_dist[1,index[1][0]]
        # = src, ...
        #! 而 index=target.data.unsqueeze(1) 其实就是 target word ID index.
        # ! 总结的话就是, 把 true_dist 的维度 dim=1 这里维度上的, index = groundtruth word ID from
        # target 的这些
        #! 位置上都赋值为 confidence 值, 例如 0.9 (剩下全部位置还是上面计算得到的一个极小值)
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)

        # Set probability for padding token to 0 将pad所在的位置全部设为0
        true_dist[:, self.padding_idx] = 0

        # Find positions where target is padding token
        # 找到 target 中的 pad 所在的全部位置的 indices
        mask = torch.nonzero(target.data == self.padding_idx)

        # If padding tokens exist in target
        if mask.dim() > 0:
            # index_fill_(dim, index, value) 是将第dim维度中的index数组记录的位置都设置为value
            # 这里就是将 true_dist 中的这些 (对应target中的) pad indices 都设为 0
            true_dist.index_fill_(0, mask.squeeze(), 0.0)

        self.true_dist = true_dist  # 这就是新的 Smoothed Groundtruth distribution

        # 计算 x 和新的 smoothed groundtruth distribution 的 KL Divergence Loss
        # !NOTE: 本函数的输入x通常是Transformer整个流程的输出结果, 其最后一层是 Generator. 从它的
        # forward 函数定义
        # ! 看, 它的最后一层是 log_softmax, 即计算了 softmax 后再取了log. 即, x 的值是已经计算了log的.
        # 不过，显然这里的
        # ! true_dist并没有计算log, 那么下面这个方法为何正确呢？这是因为, criterion 即
        # nn.KLDivLoss(input, target) 比较特别
        # ! 它的输入 input 已经被要求要在 log-space 了, 而 target 则默认没有被要求(有个参数可以切换
        # target 是否已经
        #! 在这里面了）
        return self.criterion(x, true_dist)

```

#### 3.10.2 最终的 Loss 实现

参考实现 [[5]](#ref-5) 将最终的 Loss 计算封装到了一个类 SimpleLossCompute 中，并实现了 `__call__()` 函数，这样调用它的 instance 时就和普通的 Loss function 一样。它在初始化时还传入了 Generator instance，即 `__call__()` 中同时运行了 Generator 的前向计算（也可以把 Generator 放进 Transformer 的 `forward()` 中，两种写法结果相同）。调用时，首先定义 LabelSmoothing instance，然后传入到 SimpleLossCompute Instance 中，之后调用即可。不过，因为 generator 推理也放在这边了，因此 loss call() 的传入的 x 其实是 Decoder 的输出结果（即 Generator 的输入），即 `[b, seq_len, d_model]` 的数组。

```python
class SimpleLossCompute:
    """
    A simple loss compute and train function based on the output of the model.

    NOTE 把计算 loss 的 Criterion 给封装到一个 wrapper 中, 好处是:
    1) 区分 training loss 和 evaluation loss 时的不同: 前者有 optimizer, 后者不需要.
    而其他流程都相同. 故封装成 wrapper 后定义两个 instances 来使用, 使得代码简洁
    2) 计算 loss 时候初始化的 generator, criterion, optimizer 都是固定值, 然后每次计算
    新的输入 x,y 之间的 loss, 因此用一个wrapper类先初始化这些固定参数, 然后调用它来计算新的
    (x,y) 的 loss 比较简单
    """

    def __init__(self, generator, criterion, opt=None):
        # generator: Generator module that projects to vocabulary size
        # criterion: Loss function (typically LabelSmoothing)
        # opt: Optimizer (optional, can be None for evaluation)
        self.generator = generator
        self.criterion = criterion
        self.opt = opt

    def __call__(self, x, y, norm_factor):
        # x: Transformer model output tensor (batch_size, seq_len, d_model)
        # y: target tensor with ground truth indices (batch_size, seq_len)
        # norm_factor: normalization factor, typically the number of tokens in the batch
        # return: loss value, one scalar
        #! NOTE: 注意这个函数被设计为 __call__() 作用是可以将这个类的 instance 用作类似一个函数,
        #! 其实就是类似 nn.Module 中的 forward() 函数, 只是这个类不是 nn.Module, 所以只能设计成
        #! __call__()函数来代替. 用法也一样, 例如: 定义 sc = SimpleLossCompute(...), 然后调用
        #! loss = sc(x,y,norm_factor) 就行了

        # Apply final projection to vocabulary size
        #! NOTE: 注意 Transformer 中的最后的 Generator 是在这里被调用的, 位置比较隐蔽,
        #! 也可以改为放在 Transformer 类的 forward() 中
        x = self.generator(x)  # (batch_size, seq_len, vocab_size)

        # Reshape tensors for loss computation:
        # - Flatten batch and sequence dimensions to compute loss over all tokens
        # - contiguous() ensures memory layout is optimized for the view operation
        # NOTE: 计算 backward loss 时候通常要除以一个 norm_factor, 通常它是 #tokens in batch
        # 即计算的是 loss per token, 这是为了 stable gradient descent, 避免某些 batch 中的
        # tokens 过多导致 gradients 过大, 使得其他 tokens 的 gradients 被稀释.
        loss = (
            # Normalize loss by token count for stable gradients during training
            self.criterion(x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1))
            / norm_factor
        )

        # Update weights if optimizer is provided (training mode)
        # NOTE: training mode 才有 opt 传入, 而 validation 的话就不用
        if self.opt is not None:
            # Compute gradients through backpropagation only if optimizer is provided
            # (training mode)
            loss.backward()

            self.opt.step()  # Apply gradients to update weights
            self.opt.optimizer.zero_grad()  # Reset gradients for next batch

        # Return the un-normalized loss value (multiplied back by norm_factor)
        # This gives the actual total loss for reporting/monitoring purposes
        # while keeping gradients normalized during the backward pass
        # NOTE: 最终返回的 loss 还会乘以 norm_factor, 使得最终的 loss 变回和 batch size 相关,
        # 这是因为这个最终的 loss 通常会被用来统计全部 batches 的 loss 总和, 因此要用原始的 loss
        return loss.item() * norm_factor
```

Loss Instance 的调用比较直观，参见下面代码。值得注意的是，这个 loss(x,y) 输入的 x,y 是什么？显然 x 是 Transformer 网络输出结果，而 y 则是 groundtruth。具体呢？

训练中，对于一个 Batch，我们已知：

1. Training Source Dataset 全部信息。例如，如果是 English-to-Chinese translation，那么 src 就是全部 English 数据集。类似 `batch.src` 
2. Target dataset 当前 t 时刻之前（从0开始）的全部历史单词信息，类似 `batch.tgt[:, 0:t]`，即这个 `batch_size * t` 个单词。这种"训练时输入真实的历史单词而不是模型自己的预测"的做法称为 teacher forcing。

我们最终想要预测得到的是：Target Dataset 中的当前 t 时刻的单词信息。类似 `batch.tgt[:,t]` 即这个 batch 个单词。

而实现中，我们通常会把要预测的值 y 设计成从时刻1开始到 t  的所有单词，即 `batch.tgt[:, 1:t+1]` 这样。即，它同已知的 `batch.tgt[:, 0:t]` 正好每个位置错开1位到将来的单词。它就是 loss(x,y) 计算时候的 y 了。这样好处是不用写一个 for loop 了。

而在随后的推理 Inference 中，我们就从这样的预测值 y 中只提取时刻 t 即最后一列单词信息即可，即 `y[:, -1]` 这样。

```python
# 提前定义 Loss Instance
loss_compute = SimpleLossCompute(self.model.generator, criterion, opt=self.optimizer)

def run_epoch(self, data, loss_compute):
    # data: data iterator, yield batches of data
    # loss_compute: loss function and optimizer wrapper
    # epoch: current epoch number
    # return: loss per token
    start = time.time()
    total_loss = 0
    tokens = 0
    total_tokens = 0
    batch_interval = 50
    for i, batch in enumerate(data):
        batch = batch.to(self.device)
        out = self.model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        # 调用时，follow __call__() API in SimpleLossCompute()，而 tgt_y 就是提到的每个位置错开一位
        # 的 tgt[:, 1:] 这样
        loss = loss_compute(out, batch.tgt_y, batch.ntokens)
        total_loss += loss
        total_tokens += batch.ntokens
        tokens += batch.ntokens
        if i % batch_interval == 1:
            elapsed = time.time() - start
            print(
                f"  Epoch {self.current_epoch}, Batch {i}, tokens {batch.ntokens}, "
                f"tokens/sec {tokens / elapsed:.3f}, loss {loss / batch.ntokens:.3f}"
            )
            start = time.time()
            tokens = 0

    # 最终返回 loss per token
    return total_loss / total_tokens
```

### 3.11 推理 Inference

推理时没有目标句子，Decoder 只能逐个生成单词（自回归，autoregressive），下面的实现使用最简单的贪心解码（每步取概率最大的单词；原论文使用的是 beam search）。值得注意的几个点：

- 如上一章所讲，Generator 并未放在 Transformer 类中，而 Transformer decode() 返回的只是 Decoder 的输出（即 Generator 的输入），因此，在得到 decode() 输出后，要再显式调用 Generator 推理来输出最终的 y_pred，它是 `[b, seq_len, vocab]` 的。而在推理中我们只需要它的最后一个单词即当前时刻 t 的单词的信息，因此就是 `y_pred[b, -1]` 这样，它是 `[b, vocab]` 大小，然后从中找到概率最大的那个位置 max_idx 对应的单词就是我们所需的最终输出了。
- 我们的推理流程是类似一个循环，每次用此前预测的全部结果 [0:t] 来预测将来时刻 t 的结果。因此，当按照上面方法预测得到时刻 t 的单词后，我们要将其加入到历史信息中，然后在这个循环中接着预测下一个单词。那么什么时候结束？实际上我们通常是设定一个 max_pred_len，其实就是 max_tokens，例如 100。这个预测循环会预测全部 100 个单词（也可以在所有句子都生成了 EOS 后提前结束），其中通常会有 EOS 这种 label 值（我们在创建 training dataset 中加入过，用于表示每个句子的结尾）。因此，推理结束后，从这 100 个单词从左往右找，遇到 EOS 就结尾，这之前的全部的预测单词就是我们所需的整个句子的最终结果。

一个推理实现的例子。

```python
def evaluate(self, src, pad=0, bos_id=2, max_len=50):
    # src: input sentence word ID tensor, (b, src_len)
    # max_len: maximum output length
    # return: output sentence IDs, (b, tgt_len)
    self.model.eval()
    with torch.no_grad():
        src = torch.from_numpy(src).to(self.device)
        src_mask = (src != pad).unsqueeze(-2).to(src.device)  # (b, 1, src_len)
        memory = self.model.encode(src, src_mask)  # (b, src_len, d_model)
        # (b, 1), tgt data starts with bos_id ("BOS")
        tgt = (
            torch.ones(src.shape[0], 1)
            .fill_(bos_id)
            .type_as(src.data)
            .to(src.device)
        )
        for t in range(max_len - 1):
            tgt_mask = (
                subsequent_mask(tgt.size(-1)).type_as(src.data).to(src.device)
            )

            # (b, tgt_len, d_model)
            out = self.model.decode(memory, src_mask, tgt, tgt_mask)

            # NOTE 根据我们的 decoder 设计, 输入 tgt 中的 dim=1 即 tgt_len 这个维度
            # 的范围是 [0:t-1], 预测的 out 中的 tgt_len 这个维度的范围是 [1:t] (参见 Batch 中的 tgt
            # 和 tgt_y)
            # 即我们用从 0 开始到当前的 t-1 时刻的所有单词来预测未来时刻 t 的单词. 因此, 每次预测后
            # 只需要位置 t 的这个新的预测值, 它正是 dim=1 这个维度的最后一个位置, 即 out[:, -1]
            # (b, d_model) -> (b, vocab_size)
            prob = self.model.generator(out[:, -1])

            # (b), positions of max elements along dim=1
            _, next_word = torch.max(prob, dim=1)

            # 将新的预测值合并历史记录, 构成新的 concat (b, tgt_len) with (b, 1) to get (b,
            # tgt_len+1)
            tgt = torch.cat([tgt, next_word.unsqueeze(-1)], dim=1)

    return tgt
```

## 4. 总结

下表按数据流动的顺序总结整个 Transformer（以机器翻译、参考实现的默认超参数为例）：

| 步骤 | 计算 | 形状变化 |
|---|---|---|
| 1. 输入 | 源句子和目标句子的 token id，句尾补 pad | src $$(b, m)$$，tgt $$(b, n)$$ |
| 2. Embedding + 位置编码 | $$X = \text{Embed}(\text{ids})\cdot\sqrt{d_{model}} + PE$$ | $$(b, m) \to (b, m, d_{model})$$ |
| 3. Encoder（$$N$$ 层） | 每层：Self-Attention（src_mask 屏蔽 pad）→ Add & Norm → FFN → Add & Norm | 形状不变，输出 memory $$(b, m, d_{model})$$ |
| 4. Decoder（$$N$$ 层） | 每层：Masked Self-Attention（tgt_mask 屏蔽 pad 和未来位置）→ Add & Norm → Cross-Attention（Q 来自 Decoder，K、V 来自 memory）→ Add & Norm → FFN → Add & Norm | $$(b, n, d_{model})$$ |
| 5. Generator | Linear 投影到词表 + log_softmax | $$(b, n, d_{model}) \to (b, n, V)$$ |
| 6. 训练 | 输入 tgt[:, :-1]，预测 tgt[:, 1:]（teacher forcing）；Label Smoothing + KL 散度损失，按 token 数归一化 | 一个标量 loss |
| 7. 推理 | Encoder 只算一次；Decoder 从 `<bos>` 开始，每步取最后一个位置的预测，拼接到输入后继续，直到 `<eos>` 或最大长度 | 每步 tgt 长度加 1 |

其中每个注意力模块内部都是同一套计算：

$$
\text{MultiHead}(Q,K,V)=\text{Concat}(\text{head}_1,\ldots,\text{head}_h)\,W^O,\qquad
\text{head}_i=\text{softmax}\!\Big(\frac{QW_i^Q\,(KW_i^K)^\top}{\sqrt{d_k}}+M\Big)\,VW_i^V
$$

$$M$$ 是 mask：允许的位置为 0，屏蔽的位置为 $$-\infty$$。

## 5. 自检

1. RNN 做 seq2seq 有哪两个主要问题？注意力怎样解决？
2. 写出缩放点积注意力的公式。为什么要除以 $$\sqrt{d_k}$$？
3. $$Q$$、$$K$$、$$V$$ 分别来自哪里？在 Encoder 的 self-attention、Decoder 的 masked self-attention 和 cross-attention 里各是什么？
4. Multi-Head 的参数量和单头相比是多少？多头的好处是什么？
5. 为什么需要位置编码？sin/cos 编码有什么性质？
6. Post-LN 和 Pre-LN 有什么区别？Pre-LN 为什么要在最后再加一层 LayerNorm？
7. Encoder 和 Decoder 的 mask 各屏蔽什么？mask 位置为什么填一个很大的负数而不是 0？
8. 训练时 Decoder 为什么能整句并行？推理时为什么不行？
9. Decoder 的输入和预测目标为什么要错开一位？
10. Generator 输出 log_softmax 时，为什么损失用 `KLDivLoss` 而不是 `CrossEntropyLoss`？

<details markdown="1">
<summary>参考答案</summary>

1. 一是必须按顺序逐步计算隐状态，不能并行；二是整个输入被压进一个定长向量，长句信息丢失。注意力让每个输出位置直接访问所有输入位置，按相关性加权；Transformer 再去掉 RNN，只用注意力，训练可以完全并行。
2. $$\operatorname{softmax}(QK^\top / \sqrt{d_k})\,V$$。$$q$$、$$k$$ 各维独立、方差为 1 时，点积的方差是 $$d_k$$；不缩放时 $$d_k$$ 大则点积很大，softmax 接近 one-hot，梯度几乎为 0。除以 $$\sqrt{d_k}$$ 让方差回到 1。
3. 都是输入乘以各自的投影矩阵。Encoder self-attention：三者都来自源句。Decoder masked self-attention：三者都来自目标句（已生成部分）。cross-attention：$$Q$$ 来自 Decoder，$$K$$、$$V$$ 来自 Encoder 的输出 memory。
4. 一样：$$h$$ 个 $$d_k = d_{model}/h$$ 维的头合起来的投影矩阵大小和一个 $$d_{model}$$ 维的单头相同，再加一个输出投影 $$W^O$$。好处是每个头可以在不同的子空间里关注不同类型的关系。
5. 注意力对输入顺序是置换不变的，不加位置信息就分不出词序。sin/cos 编码不需要训练；相对位移固定时，两个位置的编码之间是一个线性变换（旋转），模型容易学到相对位置。
6. Post-LN 在残差相加之后做 LayerNorm；Pre-LN 在子层之前做，残差通路上没有归一化，训练更稳定。正因为残差通路上没有归一化，最后的输出没有被归一化过，所以在 Encoder / Decoder 末尾要再加一层 LayerNorm。
7. Encoder 只屏蔽 pad；Decoder 的 self-attention 屏蔽 pad 和未来位置。填 0 时 $$e^0 = 1$$，被屏蔽的位置仍会分到权重；填一个很大的负数，softmax 后才接近 0。
8. 训练时整句目标已知（teacher forcing），用 look-ahead mask 保证每个位置只看到它之前的词，一次前向就能算出所有位置的预测。推理时后面的词还不存在，必须生成一个、拼回输入，再生成下一个。
9. 位置 $$i$$ 的输出要预测第 $$i + 1$$ 个词：输入 tgt[:, :-1]（从 `<bos>` 开始），目标 tgt[:, 1:]（到 `<eos>` 结束）。
10. `KLDivLoss` 要求输入已经在 log 空间，正好配合 log_softmax 和 label smoothing 后的目标分布。`CrossEntropyLoss` 内部会再做一次 log_softmax，若 Generator 已经做过就重复了。

</details>

## 6. 要点回顾

1. RNN 必须逐步计算隐状态，无法并行，且整个输入被压缩进定长向量；注意力让每个位置直接访问所有位置，Transformer 进一步去掉了 RNN，只用注意力。
2. 缩放点积注意力：$$\text{softmax}(QK^\top/\sqrt{d_k})V$$。除以 $$\sqrt{d_k}$$ 是为了让点积的方差保持在 1 附近，避免 softmax 饱和、梯度消失。
3. Multi-Head 把 $$d_{model}$$ 拆成 $$h$$ 个 $$d_k$$ 维的头，各自计算注意力后拼接，再过一个 Linear；参数量与单头相同，但每个头可以关注不同类型的关系。
4. 注意力本身不区分位置顺序，需要在输入上加位置编码；原论文用固定的 sin/cos 编码，不需要训练。
5. 每个子层外面都有残差连接和 LayerNorm；原论文是 Post-LN，参考实现和后来的大多数模型用 Pre-LN，后者需要在 Encoder / Decoder 末尾再加一层 LayerNorm。
6. Encoder 的 mask 只屏蔽 pad；Decoder 的 self-attention mask 同时屏蔽 pad 和未来位置；Cross-Attention 使用 src_mask。
7. 训练时整句并行（teacher forcing + look-ahead mask），推理时只能逐词生成。

> **易错点**
> - mask 的位置填的是很大的负数（-1e9），不是 0：填 0 时 $$e^0=1$$，被屏蔽的位置仍会分到权重。
> - softmax 在最后一维（key 的维度）上做，每一行（每个 query）的权重和为 1。
> - `transpose` 之后必须先 `contiguous()` 再 `view`，否则会报错；也可以直接用 `reshape`。
> - mask 的形状要能广播到 scores：src_mask 是 $$(b, 1, m)$$，tgt_mask 是 $$(b, n, n)$$，多头时再 `unsqueeze(1)` 增加 head 维度。
> - Embedding 的输出要乘以 $$\sqrt{d_{model}}$$ 再加位置编码，否则位置编码相对 embedding 的数值过大。
> - 训练时 Decoder 的输入和预测目标错开一位：输入 tgt[:, :-1]，目标 tgt[:, 1:]。
> - 参考实现中 Generator 输出的是 log_softmax，因此损失用 `nn.KLDivLoss`（要求输入在 log 空间）；如果改用 `nn.CrossEntropyLoss`，Generator 就不能再做 log_softmax。
> - 不在词表中的单词映射到 `<unk>`，它是正常的 token，不能和 pad 一起被 mask 掉。
