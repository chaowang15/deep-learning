---
date: 2026-11-04 21:55:00 -0800
updated: 2026-12-07 16:15:00 -0800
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
.tf-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.tf-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124;stroke:none}
.tf-fig svg .sm{font-size:11.5px;fill:#667085}
.tf-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#202124}
.tf-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Transformer：从 Seq2Seq、注意力到完整架构

Transformer 是 2017 年为机器翻译提出的模型 [[1]](#ref-1)，今天的 LLM（GPT、LLaMA）、视觉模型（ViT）以及扩散模型的主干网络（[DiT](/deep-learning/dit/)、Stable Diffusion 中 U-Net 的注意力层）都由它的基本模块搭成。它的核心是**注意力机制（Attention）**：序列中每个位置直接与所有其他位置计算相关度，再按相关度加权汇总信息，因此不需要像 RNN 那样逐步传递状态，可以整句并行计算。

本文按照“为什么需要注意力 → 注意力怎么计算 → 整个 Transformer 怎么搭 → 怎么训练和推理”的顺序展开，各节的内容见[第 0 节](#0-全文路线)。

## 参考资料

本文主要参考 Transformer 原论文 [1] 和 Harvard NLP 的逐行实现 [5]，图解参考 [2][4][6]，注意力的代码入门参考 [3]；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文**：Vaswani et al. *Attention Is All You Need*. NeurIPS 2017. [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)。模型结构、缩放点积注意力、位置编码和训练设置都以它为准。
- <a id="ref-2"></a>**[2] 注意力机制的图解**：Jay Alammar. [Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention)](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/)。用动图讲 RNN seq2seq 和注意力，[第 1 节](#1-背景从-rnn-seq2seq-到注意力)的动图出自这里。
- <a id="ref-3"></a>**[3] 从零写注意力**：Sebastian Raschka. [Understanding and Coding the Self-Attention Mechanism of Large Language Models From Scratch](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html)。逐行代码实现 Self-Attention，适合最先看；只讲注意力，不涉及完整的 Transformer。
- <a id="ref-4"></a>**[4] 全流程动画**：Michael Phi. [Illustrated Guide to Transformers – Step by Step Explanation](https://towardsdatascience.com/illustrated-guide-to-transformers-step-by-step-explanation-f74876522bc0)（配套[视频](https://youtu.be/4Bdc55j80l8)）。每一步都有动画，没有代码。
- <a id="ref-5"></a>**[5] 逐行代码实现**：Harvard NLP. [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)。按论文逐段实现的 PyTorch 代码（不是原作者的代码，原作者的实现在 Google 的 tensor2tensor 中），本文[第 3 节](#3-transformer-框架和流程)的代码以它为基础，下文称为“参考实现”。
- <a id="ref-6"></a>**[6] 结构图解**：Jay Alammar. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)。全程用图展示张量的流动，没有公式，适合与本文对照阅读。

建议的阅读顺序：先看 [3] 和 [4] 建立直观，再读本文跟一遍公式和代码，最后对照 [5] 动手实现。想进一步理解注意力在大模型中的作用，可以看 Andrej Karpathy 在 Stanford CS25 的讲座 [Introduction to Transformers](https://www.youtube.com/watch?v=XfpMkf4rD6E)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1. 背景：从 RNN Seq2Seq 到注意力 | 1.1–1.4 seq2seq、Encoder–Decoder、Embedding、单层和多层 RNN 的计算；1.5–1.6 RNN Decoder 上的注意力：打分、softmax、加权求和；1.7 Transformer 的核心想法和大致流程 | RNN 的隐状态必须逐步计算，无法并行，整个输入被压进最后一个隐状态（context vector）；注意力让 Decoder 每一步都对 Encoder 的全部隐状态重新加权；Transformer 去掉 RNN，只用注意力，整句并行 |
| 2. 符号约定 | 本文的记号，以及和原论文记号的对应 | 原论文的 $$d_{model}$$、$$d_k$$ 在本文写作 $$d$$、$$d_h$$ |
| 3. Transformer 框架和流程 | 3.1 整体结构；3.2 Embedding 与位置编码；3.3–3.7 Encoder（缩放点积注意力和手算例子、多头注意力、残差与 LayerNorm、FFN）；3.8 Decoder（look-ahead mask、交叉注意力）；3.9 组装；3.10 Label Smoothing 损失；3.11 推理 | 注意力就是把相关度 softmax 成权重，再对 value 加权平均；每个模块的公式和参考实现的代码 |
| 4–6. 总结、自检、要点回顾 | 按数据流动顺序的总结表、问答题、要点和易错点 | |

### 前置知识

[第 1 节](#1-背景从-rnn-seq2seq-到注意力)从 seq2seq 和 RNN 讲起，不需要事先了解它们，只用到下面第一项的神经网络基础；其余几项到[第 3 节](#3-transformer-框架和流程)的公式和代码才用到。

- **神经网络基础**：全连接层 `nn.Linear`（见[神经网络基础第 2.1.1 节](/deep-learning/nn-basics/#211-线性层)）、ReLU（见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)）、softmax（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）、交叉熵损失（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）、反向传播（见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)）和优化器（如 AdamW，见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)）。
- **PyTorch 张量操作**：`matmul` 的批量矩阵乘法（只对最后两维做矩阵乘，前面的维度当作 batch）、`view` / `transpose` 改变形状、广播（broadcasting）。[第 3 节](#3-transformer-框架和流程)的代码大量用到这些操作。
- 本站的 [VAE](/deep-learning/generative-models-1-vae/) 和 [GAN](/deep-learning/generative-models-2-gan/) 两篇不是本文的前置，但读完本文后可以接着读 [DiT](/deep-learning/dit/)，它把扩散模型的 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)）换成了本文的 Transformer。

## 1. 背景：从 RNN Seq2Seq 到注意力

本节内容参考 [[1]](#ref-1)[[2]](#ref-2)。

Transformer 最初是为机器翻译设计的：输入一个英文句子，输出一个中文句子。要理解它为什么设计成现在这样，先要看它之前的主流做法：用循环神经网络（RNN）做 seq2seq，以及后来加在 RNN 上的注意力机制。

RNN 和 LSTM 的共同点是每一个隐状态 $$\mathbf{h}_t$$ 的计算都依赖上一步的 $$\mathbf{h}_{t-1}$$，因此一个句子内的计算**无法并行**，训练很慢。LSTM 通过门控（gates）可以记住更长的距离，但仍然有梯度消失（见[神经网络基础第 2.3.3 节](/deep-learning/nn-basics/#233-梯度消失与爆炸)）问题，能有效利用的上下文长度有限；而且它每一步的计算比 RNN 多，训练有时更慢。

Transformer 原论文 [[1]](#ref-1) 对循环网络的评价：

> Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states $$h_t$$, as a function of the previous hidden state $$h_{t-1}$$ and the input for position $$t$$.

下面先回顾 RNN 这类循环网络的基本结构（1.1–1.4 节），再引出注意力机制（1.5–1.6 节），最后说明 Transformer 怎样只用注意力来完成整个任务（[1.7 节](#17-从注意力到-transformer)）。

### 1.1 序列到序列（seq2seq）模型

本小节的内容和动图主要来自 [[2]](#ref-2)。

sequence-to-sequence（seq2seq）模型把一个序列映射成另一个序列，例如把英文句子翻译成中文句子，输入和输出的长度一般不同：

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_1.gif" alt="seq2seq 模型把输入序列映射成输出序列"><figcaption>seq2seq 模型：输入一个序列，输出另一个序列。图源：[2]</figcaption></figure>

以机器翻译为例，输入序列是一个句子（单词序列），模型按顺序逐个读入单词：

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_2.gif" alt="机器翻译中逐个读入单词"><figcaption>机器翻译：模型逐个读入源句子的单词，再输出译文。图源：[2]</figcaption></figure>

### 1.2 以 RNN 为代表的 seq2seq 模型原理

seq2seq 模型通常由一个 Encoder 和一个 Decoder 组成：Encoder 读入输入序列，把它编码成一个称为 context vector（或直接叫 context）的向量，再交给 Decoder 解码出输出序列。Decoder 逐个生成输出 token，每一步都把上一步生成的 token 作为输入（[1.6 节](#16-注意力的计算流程)有具体的例子）。

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_3.gif" alt="Encoder 把输入编码成 context，Decoder 解码出输出"><figcaption>Encoder 把输入编码成 context，Decoder 再从 context 解码出输出。图源：[2]</figcaption></figure>

机器翻译也是这样：

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_4.gif" alt="机器翻译中的 Encoder 和 Decoder"><figcaption>机器翻译中的 Encoder–Decoder。图源：[2]</figcaption></figure>

在 Transformer 出现之前，Encoder 和 Decoder 通常都是循环神经网络（recurrent neural network，RNN）。recurrent 指的是同一组权重在每个时间步上重复使用：每读入一个 token，就用这组权重把“当前输入”和“上一步的隐状态”合成新的隐状态。

context vector 就是 **Encoder 最后一个时间步的隐状态** $$\mathbf h_T$$（计算过程见 [1.4.1 节](#141-单层-rnn-的计算步骤)）。它是一个一维向量，长度等于 RNN 隐状态的维度 $$d$$，即 hidden units 的个数（也叫 hidden size）。下图用长度为 4 的 context vector 示意，实际中通常是 256、512 或 1024。

<figure><img src="/deep-learning/assets/transformer-study/context-vector-alammar.png" alt="长度为 4 的 context vector"><figcaption>长度为 4 的 context vector，右边用颜色深浅表示数值大小。图源：[2]</figcaption></figure>

Encoder 每读入一个 token 都会产生一个隐状态，长度为 $$T$$ 的句子共有 $$T$$ 个隐状态，合起来是一个 $$T\times d$$ 的矩阵；不带注意力的 seq2seq 只把其中最后一个 $$\mathbf h_T$$ 作为 context 交给 Decoder。[第 1.5 节](#15-注意力机制)的注意力机制会用到全部 $$T$$ 个隐状态，并在 Decoder 的每一步重新加权，得到这一步自己的 context vector。

### 1.3 输入单词的 Embedding

机器翻译中，单词要先映射成 embedding 向量，再送进 RNN Encoder。文本先被切成一个个 token（单词或子词），每个 token 在词表（vocabulary）中有一个整数编号（id），一个句子就是一个整数序列，例如 `[12, 5, 873, 2]`。代码里分两步：先用这张“token → 整数编号”的词表把每个单词换成 id，再用 `nn.Embedding` 把 id 换成向量，这一步就是 Embedding（见[神经网络基础第 4.5.1 节](/deep-learning/nn-basics/#451-embedding)）。`nn.Embedding(V, d)` 就是一张 $$\lvert\mathcal V\rvert\times d$$ 的可学习查找表，第 $$i$$ 行是 id 为 $$i$$ 的 token 的向量。长度为 $$T$$ 的句子因此变成一个 $$T$$ 行的矩阵，每行是一个 token 的向量：RNN 逐行读入它，Transformer 则在整个矩阵上一起计算。

Transformer 的 embedding 表随模型一起从头训练：初始值是随机数，训练时和其他参数一样通过反向传播更新。训练之后，用法相近的词的向量往往也相近，但这是训练的结果，不是查找表本身带来的。早期的 RNN 翻译模型常用 word2vec、GloVe 这类单独预训练好的词向量（几百维）初始化这张表，Transformer 原论文没有这样做。

下图用长度为 4 的 embedding 简化示意：

<figure><img src="/deep-learning/assets/transformer-study/word-embedding-alammar.png" alt="3 个单词各自映射成长度为 4 的向量"><figcaption>3 个法语单词各自映射成一个长度为 4 的 embedding 向量（数值为示意）。图源：[2]</figcaption></figure>

下面是 [[3]](#ref-3) 中的一段代码，把一个 6 个单词的句子中的每个单词换成 id，再映射成 16 维的 embedding 向量：

```python
import torch
sentence = 'Life is short, eat dessert first'
sentence_split = sentence.replace(',', '').split()
dc = {s: i for i, s in enumerate(sorted(sentence_split))}   # 用这句话本身建一个“单词 → id”的词表

sentence_int = torch.tensor([dc[s] for s in sentence_split])
print(sentence_int)                                          # tensor([0, 4, 5, 2, 1, 3])

torch.manual_seed(123)
embed = torch.nn.Embedding(6, 16)                            # 词表大小 6，embedding 维度 16
embedded_sentence = embed(sentence_int).detach()             # (6, 16)
```

实际中词表是预先建好的（由 tokenizer 定义），不会用一句话现建。

### 1.4 RNN 的计算流程

下面以 RNN（简介见[神经网络基础第 4.5.2 节](/deep-learning/nn-basics/#452-rnn)）为例说明计算流程。LSTM 在 RNN 的基础上增加了几个门控，增强了对较早信息的记忆能力，整体框架不变。先看动图：

<figure><img src="/deep-learning/assets/transformer-study/RNN_1.gif" alt="RNN 逐个时间步更新隐状态"><figcaption>RNN 逐个时间步读入输入，每一步用上一步的隐状态和当前输入计算新的隐状态。图源：[2]</figcaption></figure>

#### 1.4.1 单层 RNN 的计算步骤

RNN 分为单层和多层，先看单层。

RNN 的隐状态（hidden state）是一个长度为 $$d$$ 的向量，$$d$$ 就是 hidden units 的个数。记第 $$t$$ 步输入的 embedding 为 $$\mathbf v_t$$（长度 $$d_e$$），$$t = 1, \dots, T$$，$$T$$ 是句子的单词数。每读入一个 $$\mathbf v_t$$ 称为一个时间步（time step）。

先只看当前输入。每个 hidden unit $$i$$ 有一个长度为 $$d_e$$ 的权重向量 $$\mathbf w_i$$ 和一个标量 bias $$b_i$$，它做一次点积再加上 bias：

$$
h_{t,i} = \mathbf w_i^\top \mathbf v_t + b_i
$$

$$h_{t,i}$$ 是一个标量。以 $$d = 256$$ 为例，每个时间步要做 256 次这样的计算，256 个结果组成这一步的隐状态：

$$
\mathbf{h}_t = (h_{t,1}, h_{t,2}, \ldots, h_{t,d})
$$

实际的 RNN 还要用到上一步的隐状态，并在最后过一个非线性激活（标准 RNN 用 tanh），所以完整的计算是：

<span id="eq-1"></span>

$$
h_{t,i}=\tanh\big(\mathbf w_i^\top \mathbf v_t + \mathbf u_i^\top \mathbf h_{t-1} + b_i\big)
\tag{1}
$$

其中 $$\mathbf u_i$$ 是第 $$i$$ 个 hidden unit 作用在上一步隐状态上的循环权重（recurrent weight），长度为 $$d$$；$$\mathbf h_0$$ 是初始隐状态，通常取全 0。把全部 hidden units 写成矩阵形式，就是常见的 $$\mathbf h_t = \tanh(W_{xh}\mathbf v_t + W_{hh}\mathbf h_{t-1} + \mathbf b)$$：$$W_{xh}$$ 的第 $$i$$ 行是 $$\mathbf w_i^\top$$，$$W_{hh}$$ 的第 $$i$$ 行是 $$\mathbf u_i^\top$$。

每个时间步用的都是同一组 $$W_{xh}$$、$$W_{hh}$$、$$\mathbf b$$，不会随时间步变化。重复 $$T$$ 次之后得到最后一步的隐状态 $$\mathbf h_T$$，它就是 [1.2 节](#12-以-rnn-为代表的-seq2seq-模型原理)所说的 context vector，长度为 $$d$$。

下图画出了整个计算过程（为了方便绘制，取 $$d = 8$$）。每个框里的权重是同一组，分开画只是为了看清每一步；对照前面的动图，动图中每个时间步做的就是图中的一个框。

<figure><img src="/deep-learning/assets/transformer-study/rnn-single-layer.png" alt="单层 RNN 的计算过程"><figcaption>单层 RNN 的计算过程，d = 8：每个时间步共享同一组输入权重 w<sub>i</sub>、循环权重 u<sub>i</sub> 和偏置 b<sub>i</sub>，经过 tanh 得到隐状态 h<sub>t</sub>。</figcaption></figure>

单层 RNN 的参数量是 $$d \times d_e$$（全部 $$\mathbf w_i$$）$$+\ d \times d$$（全部 $$\mathbf u_i$$）$$+\ d$$（全部 $$b_i$$）。PyTorch 的 `nn.RNN` 给两部分各配了一个 bias，所以是 $$d \times d_e + d \times d + 2d$$。

PyTorch 中的 RNN 类模块通常同时返回两样结果：

1. 每个时间步的隐状态 $$\mathbf{h}_1, \mathbf{h}_2, \ldots, \mathbf{h}_T$$；
2. 最后一个时间步的隐状态 $$\mathbf{h}_T$$，即 context vector。

#### 1.4.2 多层 RNN 结构

多层 RNN 是单层的扩展：把上面这一排看作一层，在它上面再叠几层，每一层在第 $$t$$ 步的输入是下面一层在第 $$t$$ 步输出的隐状态。

下图是两层 RNN 的例子，上标 1、2 表示第 1、2 层。第 2 层的输入不再是 $$\mathbf v_t$$，而是第 1 层的隐状态 $$\mathbf h_t^1$$，其余计算不变。以 PyTorch 的 [`nn.LSTM`](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html) 为例，它返回：

1. `output`：最后一层（图中是第 2 层）在每个时间步的隐状态 $$\mathbf{h}_1^2, \mathbf{h}_2^2, \ldots, \mathbf{h}_{T}^2$$，形状是 $$(T, B, d)$$（`batch_first=True` 时是 $$(B, T, d)$$）；
2. `h_n`：每一层在最后一个时间步的隐状态（图中是 $$\mathbf{h}_T^1$$、$$\mathbf{h}_T^2$$），形状是 $$(\text{层数}, B, d)$$。LSTM 还会返回同样形状的细胞状态 `c_n`。

<figure><img src="/deep-learning/assets/transformer-study/rnn-two-layer.png" alt="两层 RNN 的计算过程"><figcaption>两层 RNN 的计算过程，上标表示层号；右侧标出 PyTorch nn.RNN 返回的 output（顶层各步隐状态）与 h_n（各层最后一步隐状态）。</figcaption></figure>

#### 1.4.3 RNN 的局限与注意力机制的引出

继续以机器翻译为例，RNN 的工作方式如下：

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_5.gif" alt="RNN Encoder 逐词更新隐状态"><figcaption>RNN Encoder 逐个读入单词、更新隐状态，最后的隐状态作为 context 交给 Decoder。图源：[2]</figcaption></figure>

Decoder 同样维护一个隐状态并逐步向后传递，上图没有画出。

下图是一个完整的 seq2seq 例子。图中把 Encoder 和 Decoder 沿时间展开画了很多份，实际上各自只有一个，每个时间步共用参数。这种结构的问题是：整个输入句子只被压缩成最后一个 context vector，句子越长，前面的信息丢失越多。即使把 Encoder 的全部隐状态都传给 Decoder（例如 LSTM 返回的 `output` 就是全部隐状态），如果只是简单拼接或平均，每个隐状态的权重都相同，Decoder 无法侧重与当前输出最相关的那几个输入。注意力机制就是为了解决这个问题。

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_6.gif" alt="展开后的 RNN seq2seq"><figcaption>沿时间展开的 RNN seq2seq：Encoder 读完整句后，Decoder 从 context 出发逐词生成。图源：[2]</figcaption></figure>

### 1.5 注意力机制

本小节和 1.6 节的内容参考 [[2]](#ref-2)，动图均出自 [[2]](#ref-2)。

与上面的 RNN seq2seq 相比，带注意力的 Decoder 有两点不同：

1. **传入的信息更多**：Encoder 每个时间步的隐状态都传给 Decoder，而不只是最后一步的隐状态。
2. **多了一步加权**：Decoder 在每一步给每个 Encoder 隐状态打一个分数（score），再按分数加权求和。分数高的隐状态在这一步起的作用大，分数低的作用小。

也就是说，注意力会有选择地把“注意力”放在不同的输入上。机器翻译中，输出的某个单词往往只和输入中的少数几个单词关系密切，注意力能把这些关系密切的输入和输出对应起来。

下图展示了第 1 点：Encoder 的全部隐状态都传给 Decoder。

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_7.gif" alt="Encoder 的全部隐状态传给 Decoder"><figcaption>带注意力的 seq2seq：Encoder 的全部隐状态都传给 Decoder。图源：[2]</figcaption></figure>

下面以时间步 4 为例说明 Decoder 的一步在做什么。延续前面的例子，输入只有 3 个单词，所以时间步 1–3 属于 Encoder，时间步 4 是 Decoder 的第 1 步。Decoder 先给 Encoder 的每个隐状态打分，对分数做 softmax，再用 softmax 后的分数给隐状态加权，最后相加，得到这一步的 context vector。

<figure><img src="/deep-learning/assets/transformer-study/attention-step-alammar.png" alt="Decoder 第 4 个时间步的注意力计算"><figcaption>Decoder 在时间步 4 的注意力：给 3 个 Encoder 隐状态打分（13、9、9），softmax 后得到 0.96、0.02、0.02，加权求和得到这一步的 context vector。图源：[2]</figcaption></figure>

### 1.6 注意力的计算流程

整个注意力的流程如下：

<figure><img src="/deep-learning/assets/transformer-study/attention_tensor_dance.gif" alt="带注意力的 RNN Decoder 的一个时间步"><figcaption>带注意力的 RNN Decoder 的一个时间步：RNN 计算隐状态，与 Encoder 隐状态打分、加权得到 context，两者拼接后经过前馈网络输出单词。图源：[2]</figcaption></figure>

Decoder 的每个时间步都要重新打一次分。以时间步 4（Decoder 第 1 步）为例：

1. Decoder RNN 这一步有两个输入：上一步输出的单词的 embedding（第 1 步还没有输出，用一个表示开始的特殊 token，动图中是 `<END>`）；Decoder RNN 上一步的隐状态（第 1 步用初始隐状态）。Encoder 的隐状态不进 RNN，在第 3 步打分时才用到。
2. 正常做一步 RNN 计算，得到 Decoder 这一步的隐状态 $$\mathbf h^{\text{dec}}_t$$。
3. 用 $$\mathbf h^{\text{dec}}_t$$ 和 Encoder 的每个隐状态计算一个分数（例如点积，或一个小的可学习网络），再对所有分数做 softmax，使它们都在 0 到 1 之间、总和为 1。
4. 用 softmax 后的分数对 Encoder 的隐状态加权求和，得到这一步的 context vector。
5. 把 context vector 和 $$\mathbf h^{\text{dec}}_t$$ 拼接成一个更长的向量，送进一个前馈网络，输出这一步预测的单词（在整个词表上的分布）。RNN 本身的输出不再使用。
6. 下一个时间步重复以上过程。

下面是这个流程的一个例子，颜色越深表示分数越高，可以看出单词之间的对应关系：

<figure><img src="/deep-learning/assets/transformer-study/seq2seq_9.gif" alt="逐词翻译时每一步的注意力分布"><figcaption>逐词翻译时每一步的注意力分布，颜色深浅表示分数大小。图源：[2]</figcaption></figure>

另一个更长的英译法例子，对齐关系更明显：

<figure><img src="/deep-learning/assets/transformer-study/attention-alignment-alammar.png" alt="英译法的注意力权重矩阵"><figcaption>英译法时的注意力权重：每一行是一个法语输出单词，每一列是一个英语输入单词，越亮表示权重越大。图源：[2]，原图出自 Bahdanau et al. 2015。</figcaption></figure>

这里的注意力仍然依附在 RNN 上：Decoder 的隐状态还是逐步计算的。Transformer 进一步去掉了 RNN，**只用注意力**来建模序列内部和序列之间的关系，这就是论文标题 *Attention Is All You Need* 的含义。

### 1.7 从注意力到 Transformer

把前面讲的 RNN seq2seq 的问题归纳一下，有两个：

1. **无法并行**：隐状态 $$\mathbf h_t$$ 必须等 $$\mathbf h_{t-1}$$ 算完才能算，一个句子有多少个词就要串行算多少步，训练很慢。
2. **远距离的信息难以传递**：两个相隔很远的词之间，信息要经过很多步隐状态才能传到；不带注意力时，整个源句子还要被压进一个定长的 context vector，句子越长丢的信息越多。

1.5–1.6 节的注意力解决了第 2 个问题的一半：Decoder 每一步都可以直接从 Encoder 的任意一个隐状态取信息。但 Encoder 和 Decoder 自己仍然是 RNN，第 1 个问题还在。

Transformer 的想法是：既然注意力能让 Decoder 直接从源句子的任意位置取信息，那么同一个句子**内部**的词与词之间也可以用注意力直接交换信息，不再需要 RNN 一步一步地传递。这就是自注意力（self-attention）：句子中的每个 token 都作为查询（query），和同一个句子中的所有 token 计算相关度，用 softmax 把相关度归一化成权重，再对所有 token 的向量做加权平均，得到它自己新的向量。计算方法和 1.6 节的第 3、4 步相同，只是打分的双方换成了同一个句子里的词。下图中，第 3 个 token “它”作为 query，与 4 个位置分别计算相关度，得到的权重相加为 1，输出是 4 个向量的加权和：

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
<figcaption>注意力的直观含义：代词“它”与“小猫”最相关，输出向量中“小猫”的信息占比最大。权重为示意数值。</figcaption>
</figure>

这样做有两个直接的好处。第一，每个 token 的计算只依赖上一层的全部向量，不依赖同一层其他 token 的结果，整个句子可以写成几次矩阵乘法一起算，训练时可以完全并行。第二，任意两个位置之间都只隔一步，距离不再是障碍。[[4]](#ref-4) 把这一点概括为注意力有“无限的参考窗口”（infinite reference window）：RNN 能有效利用的上下文最短，LSTM、GRU 长一些，而注意力理论上可以利用任意长度的上下文，所有相关的历史信息都可以直接用到；代价是计算量随序列长度平方增长，因为每两个 token 之间都要算一个分数。

去掉 RNN 之后还要补上两样东西：自注意力本身不知道词的先后顺序，所以要在输入上加上表示位置的位置编码（[3.2.2 节](#322-位置编码)）；Decoder 生成第 $$t$$ 个词时不能看到后面的词，所以要用 mask 把未来的位置挡住（[3.8.2 节](#382-第一个多头注意力带-mask-的自注意力)）。

以英译中为例，Transformer 的大致流程如下（完整的结构图和可以逐个模块点开的交互图见 [3.1 节](#31-transformer-流程图)）：

1. **输入**：源句子切成 token、转成 id，查 embedding 表并加上位置编码，每个 token 得到一个向量。
2. **Encoder**：若干个相同的层叠起来，每层先做一次自注意力（每个源 token 看所有源 token），再让每个 token 各自经过一个小的前馈网络。输出是每个源 token 一个“看过整句上下文”的向量。
3. **Decoder**：同样是若干个相同的层。每层先做带 mask 的自注意力（每个目标 token 只看它自己和之前已经生成的 token），再做一次交叉注意力（cross-attention）：用 Decoder 这一侧的向量作为 query，去 Encoder 的输出上打分、加权，作用和 1.5–1.6 节 RNN 上的注意力相同；最后也是一个前馈网络。
4. **输出**：一个 Linear 层加 softmax，给出下一个词在整个词表上的概率。训练时整个目标句子一次送进去，所有位置并行计算；推理时只能一个词一个词地生成。

读完这一节，应该知道：Transformer 要解决的是 RNN 必须逐步计算、远距离信息难以传递这两个问题；它的核心想法是用注意力代替循环，让每个位置直接对所有位置加权求和；整体上仍是 Encoder–Decoder 结构。[第 2 节](#2-符号约定)约定后文的记号，[第 3 节](#3-transformer-框架和流程)按上面的流程逐个模块给出公式和代码：3.2 节是 embedding 和位置编码，3.3–3.7 节是 Encoder（其中 3.4 节讲清楚注意力具体怎么算，并手算一个例子），3.8 节是 Decoder，3.9 节把它们组装起来，3.10、3.11 节是训练的损失和推理。

## 2. 符号约定

本文讲的是原始 Transformer。原论文把模型宽度记作 $$d_{model}$$，把每个头的维度记作 $$d_k$$（$$=d_v$$）；本文按全站记号写作 $$d$$ 和 $$d_h = d/h$$。代码沿用参考实现 [[5]](#ref-5) 的变量名，所以代码里仍是 `d_model` 和 `d_k`。

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$B$$ | batch 大小，例如 32 | `batch_size` | 标量 |
| $$T$$ | 序列长度：当前 batch 中最长句子的 token 数（不足的补 pad）；交叉注意力中指 query 一侧（目标句子）的长度 | `seq_len`、`tgt_len` | 标量 |
| $$S$$ | 交叉注意力中 key、value 一侧（源句子）的长度 | `src_len` | 标量 |
| $$d$$ | 模型宽度：embedding 的维度，也是每层输入输出的维度，即原论文的 $$d_{model}$$，例如 512 | `d_model` | 标量 |
| $$h$$ | 注意力头数，例如 8 | `h` | 标量 |
| $$d_h$$ | 每个头的维度 $$d/h$$，即原论文的 $$d_k = d_v$$，例如 64 | `d_k` | 标量 |
| $$d_{ff}$$ | 前馈网络中间层的维度，例如 2048 | `d_ff` | 标量 |
| $$L$$ | Encoder / Decoder 的层数，例如 6（原论文图 1 中的“N×”） | `N` | 标量 |
| $$\lvert\mathcal V\rvert$$ | 词表大小（全站记作 $$V$$，本文为了和 value 矩阵 $$V$$ 区分，写作 $$\lvert\mathcal V\rvert$$） | `vocab`、`src_vocab`、`tgt_vocab` | 标量 |
| $$X$$ | 一层的输入：embedding 加位置编码的结果，或上一层的输出 | `x` | $$(B, T, d)$$ |
| $$Q, K, V$$ | query、key、value 矩阵 | `query`、`key`、`value` | 单头 $$(B, T, d_h)$$，多头 $$(B, h, T, d_h)$$；交叉注意力中 $$K$$、$$V$$ 的长度是 $$S$$ |
| $$A$$ | 注意力权重（softmax 之后） | `p_attn`、`self.attn` | $$(B, h, T, S)$$ |
| $$M$$ | mask：允许的位置为 0，屏蔽的位置为 $$-\infty$$；代码里是 0/1 张量，0 表示屏蔽 | `src_mask`、`tgt_mask` | $$(B, 1, S)$$ 或 $$(B, T, T)$$ |
| $$PE$$ | 位置编码 | `pe` | $$(1, \mathrm{max\_len}, d)$$ |
| $$\epsilon_{ls}$$ | label smoothing 系数，例如 0.1 | `smoothing` | 标量 |

上表的记号从[第 3 节](#3-transformer-框架和流程)开始使用。[第 1 节](#1-背景从-rnn-seq2seq-到注意力)回顾 RNN 时，$$d$$ 表示隐状态的维度（hidden units 的个数），$$d_e$$ 表示输入 embedding 的维度，$$T$$ 是句子的单词数；第 $$t$$ 步的隐状态沿用惯例写作粗体 $$\mathbf h_t$$，它和头数 $$h$$ 无关。引用 [3] 的图里用 $$n$$、$$m$$ 表示 token 数，对应本文的 $$T$$、$$S$$。

## 3. Transformer 框架和流程

本节内容参考 [[4]](#ref-4)[[5]](#ref-5)，代码以 [[5]](#ref-5) 为基础。

### 3.1 Transformer 流程图

Transformer 的整体结构如下，左边是 Encoder，右边是 Decoder：

<figure><img src="/deep-learning/assets/transformer-study/transformer-architecture.png" alt="Transformer 的整体结构"><figcaption>Transformer 的整体结构。左边灰框是一个 Encoder 层，右边灰框是一个 Decoder 层，“N×”表示重复 N 次（本文记作 L）。图源：Vaswani et al. 2017 图 1 [1]</figcaption></figure>

整个框架可以分为几大模块：

- 数据预处理：输入 embedding 和位置编码，即图中最下面的 Input / Output Embedding 和 Positional Encoding。
- Encoder：对输入句子编码，核心是多头注意力（Multi-Head Attention）。
- Decoder：结合 Encoder 的输出和已经生成的输出做解码，核心也是多头注意力。
- 最上面的 Linear 和 Softmax：把 Decoder 的输出变成词表上的概率分布，参考实现中称为 Generator（[3.9 节](#39-完整的-transformer-实现)）。

其中的核心模块是多头注意力。它在 Transformer 中有两种用法：Q、K、V 来自同一个序列时称为 **Self-Attention**（Encoder 中的注意力、Decoder 中的第一个注意力）；Q 来自 Decoder、K 和 V 来自 Encoder 输出时称为 **Cross-Attention**（Decoder 中的第二个注意力，见 [3.8.3 节](#383-交叉注意力)）。

<figure class="tf-fig">
<svg viewBox="0 0 760 510" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Transformer 编码器-解码器完整架构示意">
  <defs>
    <marker id="tf-arch-ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0 0 L8 4 L0 8 z" fill="#475467"/>
    </marker>
    <marker id="tf-arch-ar-blue" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0 0 L8 4 L0 8 z" fill="#2f5d8a"/>
    </marker>
  </defs>

  <!-- Title labels -->
  <text x="180" y="24" text-anchor="middle" font-weight="600" fill="#2f5d8a">Encoder（编码器 × L）</text>
  <text x="555" y="24" text-anchor="middle" font-weight="600" fill="#b5651d">Decoder（解码器 × L）</text>

  <!-- Encoder outer container -->
  <rect x="42" y="138" width="276" height="236" rx="10" fill="#f8fafc" stroke="#2f5d8a" stroke-dasharray="5 4" stroke-width="1.4"/>
  <text x="54" y="158" class="sm" fill="#2f5d8a" font-weight="600">EncoderLayer × L</text>

  <!-- Encoder blocks (bottom to top) -->
  <rect x="78" y="454" width="204" height="34" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="180" y="476" text-anchor="middle">源序列输入（Inputs）</text>

  <rect x="78" y="396" width="204" height="38" rx="6" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="180" y="419" text-anchor="middle">Input Embedding + PE</text>

  <rect x="78" y="324" width="204" height="36" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="180" y="347" text-anchor="middle">Multi-Head Self-Attention</text>

  <rect x="78" y="274" width="204" height="30" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="180" y="294" text-anchor="middle">Add &amp; Norm</text>

  <rect x="78" y="218" width="204" height="36" rx="6" fill="#f8ece0" stroke="#b5651d"/>
  <text x="180" y="241" text-anchor="middle">Feed Forward (FFN)</text>

  <rect x="78" y="168" width="204" height="30" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="180" y="188" text-anchor="middle">Add &amp; Norm</text>

  <!-- Encoder arrows -->
  <path d="M180 454 V436" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M180 396 V362" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M180 324 V306" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M180 274 V256" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M180 218 V200" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>

  <!-- Encoder residual arcs (left side) -->
  <path d="M180 368 H58 V289 H76" stroke="#3f7a4f" stroke-width="1.3" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M180 264 H58 V183 H76" stroke="#3f7a4f" stroke-width="1.3" fill="none" marker-end="url(#tf-arch-ar)"/>

  <!-- Decoder outer container -->
  <rect x="414" y="138" width="292" height="236" rx="10" fill="#fffaf5" stroke="#b5651d" stroke-dasharray="5 4" stroke-width="1.4"/>
  <text x="426" y="158" class="sm" fill="#b5651d" font-weight="600">DecoderLayer × L</text>

  <!-- Decoder blocks (bottom to top) -->
  <rect x="448" y="454" width="224" height="34" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="560" y="476" text-anchor="middle">目标序列（右移 Outputs）</text>

  <rect x="448" y="396" width="224" height="38" rx="6" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="560" y="419" text-anchor="middle">Output Embedding + PE</text>

  <rect x="448" y="330" width="224" height="32" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="560" y="350" text-anchor="middle" font-size="12">Masked Multi-Head Self-Attn</text>

  <rect x="448" y="294" width="224" height="24" rx="5" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="560" y="310" text-anchor="middle" font-size="12">Add &amp; Norm</text>

  <rect x="448" y="250" width="224" height="32" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.5"/>
  <text x="560" y="270" text-anchor="middle" font-size="12">Multi-Head Cross-Attention</text>

  <rect x="448" y="214" width="224" height="24" rx="5" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="560" y="230" text-anchor="middle" font-size="12">Add &amp; Norm</text>

  <rect x="448" y="172" width="224" height="30" rx="6" fill="#f8ece0" stroke="#b5651d"/>
  <text x="560" y="191" text-anchor="middle" font-size="12">Feed Forward (FFN) + Add &amp; Norm</text>

  <!-- Output Head (Linear + Softmax) -->
  <rect x="448" y="88" width="224" height="32" rx="6" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="560" y="109" text-anchor="middle">Linear + Softmax</text>

  <rect x="448" y="40" width="224" height="32" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="560" y="61" text-anchor="middle">词表概率分布 Output Probs</text>

  <!-- Decoder arrows -->
  <path d="M560 454 V436" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 396 V364" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 330 V320" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 294 V284" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 250 V240" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 214 V204" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 172 V122" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 88 V74" stroke="#475467" stroke-width="1.4" fill="none" marker-end="url(#tf-arch-ar)"/>

  <!-- Decoder residual arcs (right side) -->
  <path d="M560 368 H692 V306 H674" stroke="#3f7a4f" stroke-width="1.3" fill="none" marker-end="url(#tf-arch-ar)"/>
  <path d="M560 288 H692 V226 H674" stroke="#3f7a4f" stroke-width="1.3" fill="none" marker-end="url(#tf-arch-ar)"/>

  <!-- Cross-Attention K, V connection from Encoder to Decoder -->
  <path d="M180 168 V116 H364 V266 H446" stroke="#2f5d8a" stroke-width="1.8" fill="none" marker-end="url(#tf-arch-ar-blue)"/>
  <rect x="328" y="182" width="72" height="36" rx="5" fill="#ffffff" stroke="#2f5d8a" stroke-width="1"/>
  <text x="364" y="198" text-anchor="middle" font-size="11.5" fill="#2f5d8a" font-weight="600">K, V</text>
  <text x="364" y="212" text-anchor="middle" font-size="10.5" fill="#667085">memory</text>
  <text x="572" y="290" class="sm" fill="#b5651d">Q</text>
</svg>
<figcaption>Transformer 完整编码器-解码器架构：左侧 Encoder（×L）对源序列做双向自注意力与 FFN 编码，将最终表示作为 K、V 送入右侧 Decoder（×L）的 Cross-Attention；Decoder 底部先经因果 Masked Self-Attention，顶层经 Linear + Softmax 输出词表概率分布。</figcaption>
</figure>

下面的交互图把上面的结构图拆开：点选任意模块可以看到它的输入输出形状、公式、参考实现里的代码和对应的小节，带 + 的模块可以展开内部；也可以点“下一步”，按数据流动的顺序走完一次前向。读后面各小节时可以随时回来对照。

<figure class="viz-figure">
<div class="viz" data-viz="transformer"><p class="viz-fallback">这里是一个交互式的 Transformer 结构浏览器，需要启用 JavaScript 才能显示。整体结构见上图，各模块的形状见第 4 节的总结表。</p></div>
<figcaption>Transformer 结构浏览器（英译中的例子，B = 1，S = 7，T = 6）：点选模块查看输入输出形状、公式和代码，带 + 的模块可以展开；“下一步”按顺序走完一次前向；右上角可以修改 d、h，或者把形状换成具体数字。注意力格子里的深浅是示意数值。</figcaption>
</figure>

### 3.2 数据预处理

数据预处理包括输入 embedding 和位置编码两部分。

#### 3.2.1 输入 Embedding

与 [1.3 节](#13-输入单词的-embedding)相同：每个 token id 通过一张可学习的查找表映射成一个 $$d$$ 维向量，1.3 节给出了一个 6 个单词的小例子。实际中先用预先定义好的词表（tokenizer）把文本切成 token 并转成 id，再做 embedding。

**参考实现**

以下代码来自 [[5]](#ref-5)。

```python
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)   # 查找表，(|V|, d)
        self.d_model = d_model

    def forward(self, x):
        # x: (B, T) 的 token id -> (B, T, d)
        return self.lut(x) * math.sqrt(self.d_model)
```

查表之后，输出还乘了 $$\sqrt d$$。原论文 3.4 节只写了“在 embedding 层把权重乘以 $$\sqrt{d_{model}}$$”，没有给出理由。常见的解释是：embedding 的初始值较小（参考实现用 Xavier 初始化，方差保持原理见[神经网络基础第 3.1.1 节](/deep-learning/nn-basics/#311-为什么方差很重要)，词表很大时每个元素远小于 1），乘以 $$\sqrt d$$ 之后，它的数值和取值在 $$[-1, 1]$$ 之间的位置编码相当，两者相加时词的信息不至于被位置编码盖过。

#### 3.2.2 位置编码

- 其他参考：[A Gentle Introduction to Positional Encoding in Transformer Models, Part 1 - MachineLearningMastery](https://machinelearningmastery.com/a-gentle-introduction-to-positional-encoding-in-transformer-models-part-1/)。

位置编码在 Input Embedding 之后，即结构图中的 Positional Encoding 和它旁边的加号。Transformer 中没有 RNN 那样逐个时间步输入的结构，不加位置编码的自注意力是置换等变的：把输入的 token 顺序打乱，每个 token 得到的输出不变，只是跟着换了位置。因此模型分不出词序，需要给每个位置的 embedding 加上位置信息。原论文的说法是：

> Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence.

原论文用 sin / cos 函数构造位置编码：

<span id="eq-2"></span>

$$
\begin{aligned}
PE_{(pos,\,2i)} &= \sin\!\Big(\frac{pos}{10000^{2i/d}}\Big), \\
PE_{(pos,\,2i+1)} &= \cos\!\Big(\frac{pos}{10000^{2i/d}}\Big)
\end{aligned}
\tag{2}
$$

其中 $$pos$$ 是 token 在句子中的位置，取值 $$0, 1, \dots, T-1$$；$$2i$$ 和 $$2i+1$$ 是 embedding 维度上的下标，$$i = 0, 1, \dots, d/2-1$$。偶数维用 sin，奇数维用 cos，同一对 $$(2i, 2i+1)$$ 的频率相同，$$i$$ 越大频率越低。

每个位置的编码也是长度为 $$d$$ 的向量，所以可以直接和 embedding 相加：$$X = X + PE$$，结果作为第一个 Encoder 层的输入。位置编码只取决于位置，不取决于输入 $$X$$，也不包含可训练的参数。

<details class="callout" markdown="1">
<summary>推导：为什么正弦位置编码能把相对位置 $$PE_{pos+k}$$ 表示为 $$PE_{pos}$$ 的线性变换？</summary>

记第 $$i$$ 对维度的角频率为 $$\omega_i = 1 / 10000^{2i/d}$$，由[式 (2)](#eq-2) 可知位置 $$pos$$ 在该对维度上的编码为 $$(\sin(\omega_i\,pos),\,\cos(\omega_i\,pos))^\top$$。对任意固定的相对偏移 $$k$$，利用三角函数的和角公式展开位置 $$pos+k$$ 的编码：

$$
\begin{aligned}
PE_{(pos+k,\,2i)} &= \sin(\omega_i\,pos + \omega_i k) = \cos(\omega_i k)\,\sin(\omega_i\,pos) + \sin(\omega_i k)\,\cos(\omega_i\,pos), \\
PE_{(pos+k,\,2i+1)} &= \cos(\omega_i\,pos + \omega_i k) = -\sin(\omega_i k)\,\sin(\omega_i\,pos) + \cos(\omega_i k)\,\cos(\omega_i\,pos).
\end{aligned}
$$

写成矩阵形式，就是一个只依赖偏移量 $$k$$、与绝对位置 $$pos$$ 无关的 $$2\times 2$$ 旋转矩阵：

$$
\begin{pmatrix} PE_{(pos+k,\,2i)} \\ PE_{(pos+k,\,2i+1)} \end{pmatrix}
= \begin{pmatrix} \cos(\omega_i k) & \sin(\omega_i k) \\ -\sin(\omega_i k) & \cos(\omega_i k) \end{pmatrix}
\begin{pmatrix} PE_{(pos,\,2i)} \\ PE_{(pos,\,2i+1)} \end{pmatrix}.
$$

把全部 $$d/2$$ 对维度拼在一起，整个向量 $$PE_{pos+k}$$ 等于 $$PE_{pos}$$ 乘以一个只取决于 $$k$$ 的分块对角正交矩阵；而且两者的点积 $$PE_{pos}^\top PE_{pos+k} = \sum_{i=0}^{d/2-1}\cos(\omega_i k)$$ 也只与相对距离 $$k$$ 有关。因此注意力层的线性投影很容易学到相对位置关系，并泛化到比训练更长的序列。

</details>

**参考实现**

以下代码来自 [[5]](#ref-5) 的 Positional Encoding 一节。

```python
class PositionalEncoding(nn.Module):
    "Implement the PE function."

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 预先算好前 max_len 个位置的编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)            # (max_len, 1)
        # 只对偶数下标 2i 计算频率：exp(-2i·ln(10000)/d) = 1/10000^(2i/d)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )                                                            # (d/2,)
        pe[:, 0::2] = torch.sin(position * div_term)                 # 偶数维用 sin
        pe[:, 1::2] = torch.cos(position * div_term)                 # 奇数维用 cos
        pe = pe.unsqueeze(0)                                         # (1, max_len, d)，便于和 batch 相加
        self.register_buffer("pe", pe)                               # buffer 不是参数，不会被训练

    def forward(self, x):
        # x: (B, T, d)，要求 T <= max_len
        # requires_grad_(False) 是多余的：pe 是 buffer，本来就不需要梯度
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)
```

几点说明：

- 代码用 exp 和 log 计算公式中的 $$1/10000^{2i/d}$$：先算 $$-2i\ln 10000/d$$，再取 exp。
- 公式中的 $$2i$$ 和 $$2i+1$$ 只是用来区分偶数维和奇数维。`torch.arange(0, d_model, 2)` 直接给出全部偶数下标 $$2i$$，所以 `div_term` 只算一次，再分别用 sin、cos 填进 `pe` 的偶数列和奇数列。
- `pe` 用 `register_buffer` 注册：它会随 `model.to(device)` 移动、随 `state_dict` 保存，但不在 `model.parameters()` 里，优化器不会更新它。`forward` 里的 `requires_grad_(False)` 因此是多余的，去掉也不影响结果。

### 3.3 Encoder 的结构

Encoder 由 $$L$$ 个结构相同的层堆叠而成（原论文 $$L = 6$$），每层称为一个 EncoderLayer，对应 [3.1 节](#31-transformer-流程图)结构图左边灰框里的部分：一个多头注意力和一个前馈网络（Feed Forward），各自后面跟一个 Add & Norm。下图是一个 EncoderLayer 的展开：输入是加了位置编码的 embedding，输出是同样形状的向量序列，送给下一层。接下来几小节分别介绍其中的模块。

<figure><img src="/deep-learning/assets/transformer-study/encoder-layer-phi.png" alt="一个 Encoder 层的结构"><figcaption>一个 Encoder 层：多头注意力 → Add & Norm → 前馈网络 → Add & Norm，输入和输出都是每个 token 一个向量。图源：[4]</figcaption></figure>

### 3.4 缩放点积注意力（单头）

多头注意力由 $$h$$ 个并行的头组成，每个头做的都是同一种计算：缩放点积注意力（scaled dot-product attention）。本节只看一个头。

这里要区分两组概念。单头和多头说的是并行计算几组注意力；自注意力（self-attention）和交叉注意力（cross-attention）说的是 Q、K、V 从哪里来：三者来自同一个序列时是自注意力，Q 来自一个序列、K 和 V 来自另一个序列时是交叉注意力（[3.8.3 节](#383-交叉注意力)）。两组概念互相独立：Encoder 中的注意力是多头自注意力，Decoder 中间的注意力是多头交叉注意力。下面以 Encoder 的自注意力为例。

注意力的流程如下图。输入 X（加了位置编码的 embedding）分成三路，分别得到 Q、K、V：

<figure><img src="/deep-learning/assets/transformer-study/attention-flow-phi.png" alt="注意力的计算流程"><figcaption>注意力的计算流程：Q、K、V 各经过一个 Linear 层，Q 与 K 相乘、缩放、softmax，再与 V 相乘。最上面的 Concat 和 Linear 是多头注意力才有的步骤，单头时没有。图源：[4]</figcaption></figure>

下图标出了每一步的形状：

<figure><img src="/deep-learning/assets/transformer-study/self-attention-shapes-raschka.png" alt="单头自注意力每一步的形状"><figcaption>单头自注意力每一步的形状。图中的 n 是 token 数，对应本文的 T；d 是 embedding 维度；d<sub>q</sub> = d<sub>k</sub> 和 d<sub>v</sub> 是投影后的维度，多头时对应本文的 d<sub>h</sub>；输出记作 Z。图源：[3]</figcaption></figure>

注意力的输入 X 的形状是 $$T\times d$$（省略 batch 维）：$$T$$ 是 token 数（代码中常记为 `seq_len`，取当前 batch 中最长句子的长度），$$d$$ 是 embedding 维度，例如 512。下面分步说明。

#### 1) 用 Linear 层计算 Q、K、V

X 分别经过三个 Linear 层（query、key、value 层），得到三个矩阵 Q、K、V：

<span id="eq-3"></span>

$$
Q = XW^Q,\qquad K = XW^K,\qquad V = XW^V
\tag{3}
$$

Q 和 K 要做点积（见[数学基础第 12.1 节](/deep-learning/math-foundation/#121-形状点积与余弦相似度)），所以它们的维度必须相同（$$d_q = d_k$$）；V 的维度 $$d_v$$ 可以不同。实际实现中三者通常相等，多头注意力中常见的取值是每个头 64 维。自注意力中 Q、K、V 都来自同一个 X，token 数都是 $$T$$；交叉注意力中 K、V 来自另一个序列，token 数可以和 Q 不同。

#### 2) Q 与 K 相乘得到 scores

$$
\text{Scores}=QK^\top
$$

Scores 是 $$T\times T$$ 的方阵，第 $$i$$ 行第 $$j$$ 列是第 $$i$$ 个 token 的 query 与第 $$j$$ 个 token 的 key 的点积，表示第 $$i$$ 个 token 应该在多大程度上关注第 $$j$$ 个 token。第 $$i$$ 行就是第 $$i$$ 个 token 对所有 token 的分数。下图是 4 个 token、每个头 3 维的例子，右边是一个 scores 矩阵的示意。

<figure><img src="/deep-learning/assets/transformer-study/qk-scores-phi.png" alt="query 与 key 相乘得到 scores"><figcaption>左：4×3 的 Q 乘以 3×4 的 K<sup>⊤</sup> 得到 4×4 的 scores（高亮项为第 1 个 query 与第 2 个 key 的点积）；右：scores 的示意数值，每一行是一个 token 对所有 token 的分数。</figcaption></figure>

#### 3) 缩放

把 scores 除以 $$\sqrt{d_h}$$：

<span id="eq-4"></span>

$$
\text{Scores}=\frac{QK^\top}{\sqrt{d_h}}
\tag{4}
$$

原因是：如果 q、k 的每一维是均值 0、方差 1 的独立变量，它们点积的方差是 $$d_h$$，$$d_h$$ 越大，点积的数值越大。数值很大时 softmax 会非常“尖”，几乎变成 one-hot，这时 softmax 的梯度非常小，训练很难进行。除以 $$\sqrt{d_h}$$ 正好把方差拉回 1（原论文 3.2.1 节的解释）。

<details class="callout" markdown="1">
<summary>推导：缩放点积注意力为什么要除以 $$\sqrt{d_h}$$？</summary>

设单个 query 向量 $$q = (q_1,\dots,q_{d_h})^\top$$ 与 key 向量 $$k = (k_1,\dots,k_{d_h})^\top$$ 的各分量相互独立，且均满足 $$\mathbb{E}[q_i]=\mathbb{E}[k_i]=0$$、$$\operatorname{Var}(q_i)=\operatorname{Var}(k_i)=1$$（方差与独立性性质见[数学基础第 4.2 节](/deep-learning/math-foundation/#42-方差和协方差)）。点积 $$q^\top k = \sum_{i=1}^{d_h} q_i k_i$$ 的均值与方差为：

$$
\begin{aligned}
\mathbb{E}[q^\top k] &= \sum_{i=1}^{d_h} \mathbb{E}[q_i]\,\mathbb{E}[k_i] = 0, \\
\operatorname{Var}(q^\top k) &= \sum_{i=1}^{d_h} \operatorname{Var}(q_i k_i)
= \sum_{i=1}^{d_h} \Big(\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] - (\mathbb{E}[q_i]\,\mathbb{E}[k_i])^2\Big)
= \sum_{i=1}^{d_h} (1\cdot 1 - 0) = d_h.
\end{aligned}
$$

因此点积的标准差随 $$\sqrt{d_h}$$ 放大。例如 $$d_h = 64$$ 时标准差为 $$8$$，若直接送入 softmax，最大项与次大项之间很容易差出十几，指数运算后 softmax 输出迅速饱和为近似 one-hot 向量；此时 softmax 雅可比矩阵 $$\operatorname{diag}(a) - aa^\top$$ 的各项都趋近于 $$0$$，反向传播发生梯度消失。

按[式 (4)](#eq-4) 除以 $$\sqrt{d_h}$$ 后：

$$
\operatorname{Var}\!\Big(\frac{q^\top k}{\sqrt{d_h}}\Big) = \frac{1}{d_h}\operatorname{Var}(q^\top k) = 1.
$$

这样无论头维度 $$d_h$$ 取 64 还是 128，送入 softmax 的分数方差都稳定在 $$1$$ 左右，避免进入饱和区。

</details>

#### 4) 用 mask 屏蔽无效位置（可选，但很常用）

一个 batch 里的句子长度一般不同，但 batch 必须是固定形状的张量 $$(B, T)$$，$$T$$ 通常取当前 batch 中最长句子的长度（有时取整个数据集的最大长度）。短句子在末尾补上一个专门的 pad token，id 通常取 0。pad 不对应任何真实的单词，计算注意力时，任何 token 都不应该关注 pad 所在的位置，所以要把 scores 中的这些位置屏蔽掉，使它们在 softmax 之后的权重为 0。不在词表中的单词则不同：它们被映射到专门的 `<unk>` token，`<unk>` 是正常的 token，参与计算，不会被屏蔽。

<figure class="tf-fig">
<svg viewBox="0 0 760 245" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Padding Mask 屏蔽 pad 列并使 softmax 后权重归零的矩阵示意">
  <defs>
    <marker id="tf-pad-ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0 0 L8 4 L0 8 z" fill="#475467"/>
    </marker>
  </defs>

  <!-- Panel 1: Raw Scores -->
  <text x="128" y="20" text-anchor="middle" font-weight="600" fill="#202124">1. 缩放点积分数 Scores</text>
  <text x="128" y="36" text-anchor="middle" class="sm">Key 列：I / like / AI / &lt;pad&gt;</text>
  <g transform="translate(52, 48)">
    <!-- Column headers -->
    <text x="19" y="12" text-anchor="middle" class="sm">I</text>
    <text x="57" y="12" text-anchor="middle" class="sm">like</text>
    <text x="95" y="12" text-anchor="middle" class="sm">AI</text>
    <text x="133" y="12" text-anchor="middle" class="sm" fill="#b5651d">&lt;pad&gt;</text>
    <!-- Row headers -->
    <text x="-8" y="38" text-anchor="end" class="sm">I</text>
    <text x="-8" y="74" text-anchor="end" class="sm">like</text>
    <text x="-8" y="110" text-anchor="end" class="sm">AI</text>
    <text x="-8" y="146" text-anchor="end" class="sm" fill="#b5651d">&lt;pad&gt;</text>
    <!-- Cells -->
    <rect x="0" y="18" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="19" y="40" text-anchor="middle" class="mono">1.2</text>
    <rect x="38" y="18" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="57" y="40" text-anchor="middle" class="mono">0.8</text>
    <rect x="76" y="18" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="95" y="40" text-anchor="middle" class="mono">0.4</text>
    <rect x="114" y="18" width="38" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="133" y="40" text-anchor="middle" class="mono">0.5</text>

    <rect x="0" y="52" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="19" y="74" text-anchor="middle" class="mono">0.6</text>
    <rect x="38" y="52" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="57" y="74" text-anchor="middle" class="mono">1.5</text>
    <rect x="76" y="52" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="95" y="74" text-anchor="middle" class="mono">1.1</text>
    <rect x="114" y="52" width="38" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="133" y="74" text-anchor="middle" class="mono">0.3</text>

    <rect x="0" y="86" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="19" y="108" text-anchor="middle" class="mono">0.2</text>
    <rect x="38" y="86" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="57" y="108" text-anchor="middle" class="mono">0.9</text>
    <rect x="76" y="86" width="38" height="34" fill="#e6eef6" stroke="#98a2b3"/><text x="95" y="108" text-anchor="middle" class="mono">1.8</text>
    <rect x="114" y="86" width="38" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="133" y="108" text-anchor="middle" class="mono">0.7</text>

    <rect x="0" y="120" width="38" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="19" y="142" text-anchor="middle" class="mono">0.1</text>
    <rect x="38" y="120" width="38" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="57" y="142" text-anchor="middle" class="mono">0.2</text>
    <rect x="76" y="120" width="38" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="95" y="142" text-anchor="middle" class="mono">0.1</text>
    <rect x="114" y="120" width="38" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="133" y="142" text-anchor="middle" class="mono">0.4</text>
  </g>

  <!-- Plus sign / arrow 1 -->
  <text x="234" y="135" text-anchor="middle" font-size="20" font-weight="600" fill="#475467">+</text>

  <!-- Panel 2: Padding Mask -->
  <text x="356" y="20" text-anchor="middle" font-weight="600" fill="#b5651d">2. Padding Mask（广播至每行）</text>
  <text x="356" y="36" text-anchor="middle" class="sm">有效 token = 0，&lt;pad&gt; 列 = −∞</text>
  <g transform="translate(280, 48)">
    <text x="19" y="12" text-anchor="middle" class="sm">I</text>
    <text x="57" y="12" text-anchor="middle" class="sm">like</text>
    <text x="95" y="12" text-anchor="middle" class="sm">AI</text>
    <text x="133" y="12" text-anchor="middle" class="sm" fill="#b5651d">&lt;pad&gt;</text>
    <!-- Row 1..4 -->
    <rect x="0" y="18" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="19" y="40" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="38" y="18" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="57" y="40" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="76" y="18" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="95" y="40" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="114" y="18" width="38" height="34" fill="#f8ece0" stroke="#b5651d"/><text x="133" y="40" text-anchor="middle" class="mono" fill="#b5651d">−∞</text>

    <rect x="0" y="52" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="19" y="74" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="38" y="52" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="57" y="74" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="76" y="52" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="95" y="74" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="114" y="52" width="38" height="34" fill="#f8ece0" stroke="#b5651d"/><text x="133" y="74" text-anchor="middle" class="mono" fill="#b5651d">−∞</text>

    <rect x="0" y="86" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="19" y="108" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="38" y="86" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="57" y="108" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="76" y="86" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="95" y="108" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="114" y="86" width="38" height="34" fill="#f8ece0" stroke="#b5651d"/><text x="133" y="108" text-anchor="middle" class="mono" fill="#b5651d">−∞</text>

    <rect x="0" y="120" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="19" y="142" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="38" y="120" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="57" y="142" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="76" y="120" width="38" height="34" fill="#e5f1e7" stroke="#98a2b3"/><text x="95" y="142" text-anchor="middle" class="mono" fill="#3f7a4f">0</text>
    <rect x="114" y="120" width="38" height="34" fill="#f8ece0" stroke="#b5651d"/><text x="133" y="142" text-anchor="middle" class="mono" fill="#b5651d">−∞</text>
  </g>

  <!-- Arrow to Softmax -->
  <path d="M448 130 H526" stroke="#475467" stroke-width="1.6" fill="none" marker-end="url(#tf-pad-ar)"/>
  <text x="486" y="122" text-anchor="middle" class="sm" font-weight="600" fill="#2f5d8a">逐行 Softmax</text>
  <text x="486" y="148" text-anchor="middle" class="sm">e^(−∞) = 0</text>

  <!-- Panel 3: Attention Weights after Softmax -->
  <text x="630" y="20" text-anchor="middle" font-weight="600" fill="#2f5d8a">3. 注意力权重 A（每行和为 1）</text>
  <text x="630" y="36" text-anchor="middle" class="sm">&lt;pad&gt; 列权重严格归零</text>
  <g transform="translate(544, 48)">
    <text x="21" y="12" text-anchor="middle" class="sm">I</text>
    <text x="63" y="12" text-anchor="middle" class="sm">like</text>
    <text x="105" y="12" text-anchor="middle" class="sm">AI</text>
    <text x="147" y="12" text-anchor="middle" class="sm" fill="#b5651d">&lt;pad&gt;</text>

    <rect x="0" y="18" width="42" height="34" fill="#c7dcf0" stroke="#2f5d8a"/><text x="21" y="40" text-anchor="middle" class="mono">0.47</text>
    <rect x="42" y="18" width="42" height="34" fill="#dceaf7" stroke="#2f5d8a"/><text x="63" y="40" text-anchor="middle" class="mono">0.32</text>
    <rect x="84" y="18" width="42" height="34" fill="#eaf2fa" stroke="#2f5d8a"/><text x="105" y="40" text-anchor="middle" class="mono">0.21</text>
    <rect x="126" y="18" width="42" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="147" y="40" text-anchor="middle" class="mono" fill="#98a2b3">0.00</text>

    <rect x="0" y="52" width="42" height="34" fill="#eaf2fa" stroke="#2f5d8a"/><text x="21" y="74" text-anchor="middle" class="mono">0.20</text>
    <rect x="42" y="52" width="42" height="34" fill="#c7dcf0" stroke="#2f5d8a"/><text x="63" y="74" text-anchor="middle" class="mono">0.48</text>
    <rect x="84" y="52" width="42" height="34" fill="#dceaf7" stroke="#2f5d8a"/><text x="105" y="74" text-anchor="middle" class="mono">0.32</text>
    <rect x="126" y="52" width="42" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="147" y="74" text-anchor="middle" class="mono" fill="#98a2b3">0.00</text>

    <rect x="0" y="86" width="42" height="34" fill="#eff5fb" stroke="#2f5d8a"/><text x="21" y="108" text-anchor="middle" class="mono">0.13</text>
    <rect x="42" y="86" width="42" height="34" fill="#e1edf8" stroke="#2f5d8a"/><text x="63" y="108" text-anchor="middle" class="mono">0.25</text>
    <rect x="84" y="86" width="42" height="34" fill="#b7d2ec" stroke="#2f5d8a"/><text x="105" y="108" text-anchor="middle" class="mono">0.62</text>
    <rect x="126" y="86" width="42" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="147" y="108" text-anchor="middle" class="mono" fill="#98a2b3">0.00</text>

    <rect x="0" y="120" width="42" height="34" fill="#f8fafc" stroke="#98a2b3" stroke-dasharray="3 2"/><text x="21" y="142" text-anchor="middle" class="mono" fill="#667085">0.32</text>
    <rect x="42" y="120" width="42" height="34" fill="#f8fafc" stroke="#98a2b3" stroke-dasharray="3 2"/><text x="63" y="142" text-anchor="middle" class="mono" fill="#667085">0.36</text>
    <rect x="84" y="120" width="42" height="34" fill="#f8fafc" stroke="#98a2b3" stroke-dasharray="3 2"/><text x="105" y="142" text-anchor="middle" class="mono" fill="#667085">0.32</text>
    <rect x="126" y="120" width="42" height="34" fill="#f3f5f7" stroke="#98a2b3"/><text x="147" y="142" text-anchor="middle" class="mono" fill="#98a2b3">0.00</text>
  </g>
  <text x="380" y="230" text-anchor="middle" class="sm">参考实现只屏蔽 &lt;pad&gt; 所在的列（不让任何 token 关注 pad）；&lt;pad&gt; 自己那一行（虚线）照常计算，后续在损失中忽略。</text>
</svg>
<figcaption>Padding Mask 矩阵示意：缩放点积分数加上广播后的 Padding Mask（有效 token 列为 0，&lt;pad&gt; 列为 −∞），逐行做 softmax 后 &lt;pad&gt; 列权重严格归零，不会影响任何有效 token 的加权求和。</figcaption>
</figure>

实现很直接：根据 token id 做一个 0/1 mask，pad 的位置为 0，其余为 1。设 `src` 是形状为 $$(B, T)$$ 的 token id 张量（建 batch 时已经在句子末尾补好了 pad），那么 `src_mask = (src != pad)`，其中 `pad = 0`。为了作用到 scores 上，还要用 `unsqueeze(-2)` 把它变成 $$(B, 1, T)$$。

scores 的形状是 $$(B, T, T)$$，用 `scores = scores.masked_fill(src_mask == 0, -1e9)` 屏蔽。`masked_fill` 支持广播：$$(B, 1, T)$$ 的 mask 先扩展成 $$(B, T, T)$$，即每一行屏蔽同样的列，然后把 mask 为 0 的位置设成 -1e9（作用相当于 $$-\infty$$）。不设成 0 是因为接下来要做 softmax：$$\text{softmax}(x)_i = e^{x_i}/\sum_j e^{x_j}$$，score 为 0 时 $$e^0=1$$，仍会分到权重；只有 score 趋于 $$-\infty$$ 时 $$e^{x}\to 0$$。代码中用 -1e9 而不用真正的 `-inf`，是为了避免整行都被屏蔽时 softmax 出现 NaN。

Encoder 和 Decoder 使用的 mask 不同。Encoder 的输入是完整的源句子，每个单词都可以看到句子里前后的全部单词，所以 mask 只需要屏蔽 pad。Decoder 逐个预测单词，预测当前单词时不能用到后面的单词（训练时虽然整句一起送进去，也要用 mask 把后面的单词挡住），所以还要屏蔽未来的位置，见 [3.8.2 节](#382-第一个多头注意力带-mask-的自注意力)。

#### 5) softmax

对 scores 的每一行做 softmax，把分数变成权重：每个值在 0 到 1 之间，同一行的总和为 1，相对大小不变；指数运算还会拉大差距，分数大的位置权重更接近 1，分数小的更接近 0，使注意力集中到分数高的位置上。得到的就是注意力权重矩阵：

$$
A=\text{softmax}(\text{Scores})
$$

softmax 在最后一维（`dim=-1`）上做，即每个 query（每一行）在所有 key 上归一化。本节后面的[手算例子](#手算一遍)给出了一个具体的 $$A$$。

#### 6) 与 V 相乘

注意力的输出是权重矩阵与 V 的乘积：

$$
\text{Output}=AV
$$

注意顺序是 $$A$$ 在前、$$V$$ 在后：$$A$$ 是 $$T \times T$$，$$V$$ 是 $$T \times d_v$$，乘积是 $$T \times d_v$$。输出的第 $$i$$ 行是 $$V$$ 的各行按 $$A$$ 第 $$i$$ 行的权重做的加权平均，本节后面的手算例子演示了这一步。

Query、Key、Value 这三个名字可以类比检索系统（出自 Cross Validated 上的[一个回答](https://stats.stackexchange.com/questions/421935/what-exactly-are-keys-queries-and-values-inattention-mechanisms)）：在视频网站上搜索时，搜索引擎把 query（搜索框中输入的文字）和数据库中每个视频的 key（标题、描述等）做匹配，再把最匹配的视频（value）呈现出来。对应到注意力：query 与每个 key 的点积就是这条数据的匹配分数，输出是所有 value 按匹配分数加权后的结果。区别在于检索系统只返回最匹配的几条，注意力返回的是所有 value 的“软”加权平均。

#### 流程总结

用公式总结单头注意力的流程：

<span id="eq-5"></span>

$$
\begin{aligned}
Q,K,V &= XW^Q,\ XW^K,\ XW^V\\
\text{Scores} &= QK^\top / \sqrt{d_h}\\
\text{Scores} &= \text{Mask}(\text{Scores})\\
A &= \text{softmax}(\text{Scores})\\
\text{Output} &= AV
\end{aligned}
\tag{5}
$$

#### 手算一遍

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

#### 参考实现

以下代码来自 [[5]](#ref-5)，注释是本文加的。PyTorch 2.0 之后也自带了同样功能的 `F.scaled_dot_product_attention`（后面的例子会和它对比）。这里只给出 attention 函数本身：它的输入已经是 Q、K、V，三个 Linear 层在调用前完成，这样自注意力和交叉注意力可以共用这一个函数，只是传入的 Q、K、V 不同。

```python
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    # 单头：query (B, T, d_h)，key / value (B, S, d_h)
    # 多头：query (B, h, T, d_h)，key / value (B, h, S, d_h)
    # 自注意力时 S = T；交叉注意力时 query 来自 Decoder（长度 T），key / value 来自 Encoder（长度 S）
    # mask：Encoder 自注意力和交叉注意力用 src_mask (B, 1, S)，Decoder 自注意力用 tgt_mask (B, T, T)；
    #       多头时 head 维已经在外面加好
    d_k = query.size(-1)
    # matmul 只对最后两维做矩阵乘，前面的 B、h 当作 batch：(..., T, d_h) @ (..., d_h, S) -> (..., T, S)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # mask 为 0 的位置填一个很大的负数，softmax 后权重约为 0；masked_fill 支持广播
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)                 # 在 key 所在的最后一维上归一化
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn      # (..., T, d_h), (..., T, S)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 8–10 行**：`d_k = query.size(-1)` 取每个头的维度 $$d_h$$；`key.transpose(-2, -1)` 转置最后两维，用批量矩阵乘法 `matmul` 一次性算出 $$(..., T, S)$$ 的原始分数并除以 $$\sqrt{d_h}$$（对应[式 (4)](#eq-4)）。
- **第 11–13 行**：在 softmax 前用 `masked_fill(mask == 0, -1e9)` 屏蔽无效位置（pad 或未来 token），靠广播同时适配单头与多头；填 `-1e9` 而非 `-inf` 是为了防止整行都被屏蔽时出现 `NaN`。
- **第 14–16 行**：在最后一维（key 维）做 softmax 得到每行和为 1 的注意力权重 `p_attn`，训练时再对权重做 dropout（推理时由 `eval()` 自动关闭）。
- **第 17 行**：将注意力权重 `p_attn` 与 `value` 相乘得到加权平均输出 `(..., T, d_h)`（对应[式 (5)](#eq-5)），同时返回 `p_attn` 供可视化或检查。

</details>

下面用这个函数复现上面的手算例子，再加上 Decoder 用的因果 mask（每个位置只能看到自己和之前的位置，见 [3.8.2 节](#382-第一个多头注意力带-mask-的自注意力)），并与 PyTorch 自带的 `F.scaled_dot_product_attention` 对比：

```python
import math, torch
import torch.nn.functional as F
# attention() 即上面的函数

# 1) 手算例子：3 个 token，d = 2，Q = K = V = X
X = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]])
out, a = attention(X, X, X)
print(a.round(decimals=3)); print(out.round(decimals=3))

# 2) 带因果 mask 的自注意力，并与 PyTorch 自带实现对比
torch.manual_seed(0)
B, T, d = 2, 5, 8
x = torch.randn(B, T, d)
Wq, Wk, Wv = (torch.nn.Linear(d, d, bias=False) for _ in range(3))
q, k, v = Wq(x), Wk(x), Wv(x)
causal = torch.tril(torch.ones(T, T)).unsqueeze(0)              # (1, T, T)，下三角为 1
y, a = attention(q, k, v, causal)
y_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(y.shape, torch.allclose(y, y_ref, atol=1e-6))             # torch.Size([2, 5, 8]) True
print(a[0].round(decimals=2))                                   # 上三角全为 0
```

### 3.5 多头注意力

多头注意力（Multi-Head Attention）就是把缩放点积注意力复制 $$h$$ 份并行计算。各个头相互独立，每个头有自己的 query、key、value 投影（这和多层 RNN 不同，多层 RNN 的层与层之间是串联的）。出发点是让每个头学到不同类型的关联。

下图左边是多头注意力的流程，右边是两个头的示意：每个头各自计算注意力，结束后把所有头的结果拼接（Concat）起来，再经过一个 Linear 层（左图红框）。单头注意力不需要这一步。

<figure><img src="/deep-learning/assets/transformer-study/multi-head-phi.png" alt="多头注意力示意"><figcaption>左：多头注意力的流程，红框中的 Concat 和 Linear 是多头特有的；右：两个头各自用自己的 query、key、value 计算自注意力，图中的 N = 2 指头数，本文记作 h。图源：[4]</figcaption></figure>

写成公式：

<span id="eq-6"></span>

$$
\begin{aligned}
\text{MultiHead}(Q,K,V) &= \text{Concat}(\text{head}_1,\ldots,\text{head}_h)\,W^O, \\
\text{head}_i &= \text{Attention}(QW_i^Q,\,KW_i^K,\,VW_i^V)
\end{aligned}
\tag{6}
$$

其中 $$W_i^Q, W_i^K, W_i^V$$ 都是 $$d\times d_h$$，$$W^O$$ 是 $$d\times d$$。实现中把 $$h$$ 个 $$W_i^Q$$ 并排拼成一个 $$d\times d$$ 的矩阵，用一个 `nn.Linear(d, d)` 一次算出所有头的 query，K、V 同理，所以四个投影都是 $$d\times d$$，共 $$4d^2$$ 个权重（不计 bias）。

#### 参考实现

以下代码来自 [[5]](#ref-5)，多头注意力内部调用前面的 attention 函数。

多头时，Q、K、V 的形状从 $$(B, T, d)$$ 变成 $$(B, h, T, d_h)$$：先把最后一维 $$d$$ 拆成 $$h$$ 和 $$d_h$$ 两维，再交换第 1、2 维，即 $$(B, T, d) \to (B, T, h, d_h) \to (B, h, T, d_h)$$。attention 函数只在最后两维上计算，多出的 $$h$$ 维和 $$B$$ 一样被当作 batch，所以函数不需要改动。例如 $$d = 512$$、$$h = 8$$ 时 $$d_h = 64$$，这就是 3.4 节中每个头的维度。

```python
def clones(module, N):
    "把 module 深拷贝 N 份，放进一个 ModuleList"
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        # h：头数，如 8；d_model：模型宽度 d，如 512
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h   # 每个头的维度 d_h，如 64；这里假设 d_v = d_k
        self.h = h
        # 4 个 d×d 的 Linear：前 3 个是 Q、K、V 的投影（所有头拼在一起），最后一个是输出投影 W^O
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        # query: (B, T, d)，key / value: (B, S, d)；自注意力时三者是同一个张量
        # mask: (B, 1, S) 或 (B, T, T)
        if mask is not None:
            # 增加 head 维，让同一个 mask 作用到所有头上：(B, 1, S) -> (B, 1, 1, S)，(B, T, T) -> (B, 1, T, T)
            mask = mask.unsqueeze(1)
        batch_size = query.size(0)

        # 投影后拆成多头：(B, T, d) -> (B, T, h, d_h) -> (B, h, T, d_h)
        # zip 按较短的一方截断，所以这里只用到前 3 个 Linear
        query, key, value = [
            lin(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # x: (B, h, T, d_h)，self.attn: (B, h, T, S)
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # 拼接所有头：(B, h, T, d_h) -> (B, T, h, d_h) -> (B, T, d)
        # transpose 只改变访问顺序，不改变内存布局；view 要求内存连续，所以中间要 contiguous()
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        del query, key, value
        return self.linears[-1](x)   # 输出投影 W^O，(B, T, d)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–3 行**：`clones` 用 `copy.deepcopy` 创建 $$N$$ 份参数彼此独立的模块副本，并放进 `nn.ModuleList` 让 PyTorch 自动注册参数。
- **第 9–15 行**：检查模型宽度 $$d$$ 能被头数 $$h$$ 整除并算出每头维度 $$d_h = d/h$$；用 4 个 $$d\times d$$ 的线性层分别实现合并后的 $$W^Q, W^K, W^V$$ 与输出投影 $$W^O$$（共 $$4d^2$$ 个权重）。
- **第 20–23 行**：`mask.unsqueeze(1)` 在第 1 维插入长度为 1 的 head 维，通过广播把同一份 mask 施加到全部 $$h$$ 个头。
- **第 27–30 行**：`zip(self.linears, (query, key, value))` 只取前 3 个线性层；投影后用 `view` 把最后一维 $$d$$ 拆成 `(h, d_h)`，再 `transpose(1, 2)` 交换序列维与头维，得到 `(B, h, T, d_h)`（或 `(B, h, S, d_h)`），使 $$h$$ 个头可以直接并行送进 `attention`。
- **第 33–39 行**：调用 `attention` 得到多头输出并缓存权重 `self.attn`；随后 `transpose(1, 2)` 换回头维、`contiguous()` 重排内存并用 `view` 拼回 `(B, T, d)`，最后由 `self.linears[-1]`（即 $$W^O$$）融合各头信息（对应[式 (6)](#eq-6)）。

</details>

### 3.6 Encoder 中注意力之后的操作

多头注意力之后还有几个操作：两个 Add & Norm，中间夹一个前馈网络（Feed Forward），对应 [3.1 节](#31-transformer-流程图)结构图左边灰框中多头注意力上面的部分。下面分别说明。

#### 1) 残差连接

把多头注意力的输入 X 和输出直接相加。多头注意力最后的 Linear 保证输出和 X 的形状相同，都是 $$(B, T, d)$$：

$$
X = X + \text{MultiHead}(X)
$$

#### 2) LayerNorm

对残差（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）相加的结果做 LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）。参考实现中 LayerNorm 只作用在最后一维（$$d$$）上，即对每个 token 的向量单独归一化。LayerNorm 的定义见 PyTorch 文档 [nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html#torch.nn.LayerNorm)；参考实现自己写了一个 `LayerNorm` 类，作用相同。

#### 3) 逐位置前馈网络

接下来是逐位置前馈网络（position-wise feed-forward network，也称 point-wise）：两个 Linear 层，中间一个 ReLU。它后面**同样有一个残差连接**和 LayerNorm。

写成公式：

<span id="eq-7"></span>

$$
\text{FFN}(x) = \max(0,\,xW_1+b_1)\,W_2 + b_2
\tag{7}
$$

两个 Linear 层中间的维度会升高：论文中第一个 Linear 是 $$d \times d_{ff}$$，第二个是 $$d_{ff} \times d$$，$$d = 512$$、$$d_{ff} = 2048$$，即中间层是输入的 4 倍。注意力层只负责在 token 之间混合信息，本身是线性加权；FFN 对每个 token 独立地做非线性变换，升维让这一步有更大的容量。所谓 position-wise，指的是同一个 FFN 的参数作用在每个位置上，位置之间不交互。

#### 流程总结

注意力之后的全部操作如下：

<span id="eq-8"></span>

$$
\begin{aligned}
X &= X + \text{MultiHead}(X) \\
X &= \text{LayerNorm}(X) \\
X &= X + \text{FFN}(X)\\
X &= \text{LayerNorm}(X)
\end{aligned}
\tag{8}
$$

残差连接和 LayerNorm 各用了两次。

**论文和参考实现的 LayerNorm 位置不一样。**上面的[式 (8)](#eq-8)是原论文的写法，先残差相加再 LayerNorm，即 $$X = \text{LayerNorm}(X + \text{Sublayer}(X))$$，称为 Post-LN。而下面参考实现 [[5]](#ref-5) 里的 `SublayerConnection` 写的是 `x + dropout(sublayer(norm(x)))`，即先对子层的输入做 LayerNorm，再残差相加：$$X = X + \text{Sublayer}(\text{LayerNorm}(X))$$，称为 Pre-LN。Pre-LN 训练更稳定，后来的 GPT 等模型基本都用它；代价是残差相加后的结果没有被归一化，所以 Encoder 和 Decoder 的最后都要再补一层 LayerNorm（[3.7.3 节](#373-encoderlayer-和-encoder)代码里的 `self.norm`）。

<details class="callout" markdown="1">
<summary>直觉：为什么 Pre-LN 比 Post-LN 更容易稳定训练？</summary>

把第 $$l$$ 层写成一个残差块，比较两种结构的梯度通路：
- **Pre-LN**：$$X_{l+1} = X_l + \mathcal{F}_l(\text{LN}(X_l))$$。从顶层 $$X_L$$ 展开到底层 $$X_0$$，有一条完全不被任何归一化或非线性截断的恒等直连通路 $$X_L = X_0 + \sum_{l=0}^{L-1}\mathcal{F}_l(\text{LN}(X_l))$$，反向传播时梯度 $$\frac{\partial \mathcal{L}}{\partial X_0}$$ 包含完整的直达项 $$\frac{\partial \mathcal{L}}{\partial X_L}$$，深层网络在训练初期就不容易梯度消失或爆炸。
- **Post-LN**：$$X_{l+1} = \text{LN}(X_l + \mathcal{F}_l(X_l))$$。主残差通路上每层都夹着一次 LayerNorm（会除以标准差缩放梯度），在随机初始化阶段靠近输出层的梯度往往远大于底层，通常必须配合精调的学习率 warmup（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）才能收敛。

</details>

#### 参考实现

以下代码来自 [[5]](#ref-5)。

多头注意力加 Add & Norm 与前馈网络加 Add & Norm 是同一个模式：一个子层（sublayer）加上后面的 Add & Norm。所以参考实现定义了一个 `SublayerConnection` 类，把 LayerNorm、dropout（见[神经网络基础第 3.3.3 节](/deep-learning/nn-basics/#333-dropout)）和残差相加放在里面，再用参数 `sublayer` 传入多头注意力或前馈网络。

```python
class SublayerConnection(nn.Module):
    "LayerNorm + 子层 + dropout + 残差相加"

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)          # 只作用在最后一维，size = d
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        # Pre-LN：先 norm 再进 sublayer（见上面的说明）；sublayer 可以是多头注意力，也可以是前馈网络
        return x + self.dropout(sublayer(self.norm(x)))

class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        # 中间层升维，如 d = 512、d_ff = 2048
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))

# 在 EncoderLayer 中的用法（完整代码见 3.7.3 节）
self.sublayer = clones(SublayerConnection(size, dropout), 2)
x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))   # 多头自注意力
x = self.sublayer[1](x, self.feed_forward)                         # 前馈网络
```

### 3.7 完整的 Encoder 实现

本小节把前面各小节的代码组合成完整的 Encoder，代码来自 [[5]](#ref-5)；另有一份基于 [[5]](#ref-5) 的英译中实现 [Annotated-Transformer-English-to-Chinese-Translator](https://github.com/cuicaihao/Annotated-Transformer-English-to-Chinese-Translator) 补充了更多图示，可以参考。

Encoder 包括 $$L$$ 个 EncoderLayer，每个 EncoderLayer 由前面讲的基础模块组成。

#### 3.7.1 注意力和多头注意力

直接使用 [3.4 节](#34-缩放点积注意力单头)的 `attention` 函数和 [3.5 节](#35-多头注意力)的 `clones`、`MultiHeadedAttention`，这里不再重复。

#### 3.7.2 用 SublayerConnection 实现子层加 Add & Norm

直接使用 [3.6 节](#36-encoder-中注意力之后的操作)的 `SublayerConnection` 和 `PositionwiseFeedForward`：先创建 `SublayerConnection` 实例，调用 `forward()` 时再传入不同的 sublayer。

#### 3.7.3 EncoderLayer 和 Encoder

一个 Encoder 实例包含 $$L$$ 个相同的 EncoderLayer。

```python
class EncoderLayer(nn.Module):
    """
    两个子层：
    1) 多头自注意力 -> SublayerConnection（LayerNorm、残差相加）
    2) 前馈网络 -> SublayerConnection
    dropout 已经放在 SublayerConnection 里，这里只传入比例
    """

    def __init__(self, size, self_attn, feed_forward, dropout):
        # size = d，用于 SublayerConnection 中的 LayerNorm；Encoder 也会读取 layer.size
        # self_attn、feed_forward 是提前建好的模块
        super(EncoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

    def forward(self, x, mask):
        # x: (B, T, d)，mask: (B, 1, T)，返回 (B, T, d)
        # SublayerConnection 的第二个参数要能以 sublayer(x) 的方式调用，所以传入的是函数而不是计算结果
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)

class Encoder(nn.Module):
    "最顶层的 Encoder：L 个相同的 EncoderLayer，原论文 L = 6"

    def __init__(self, layer, N):
        # layer 是提前建好的 EncoderLayer，N 即层数 L
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        # x: (B, T, d)，mask: (B, 1, T)，返回 (B, T, d)
        for layer in self.layers:
            x = layer(x, mask)
        # 结构图上没有这一层 LayerNorm：这份代码是 Pre-LN（见 3.6 节），残差相加后的结果没有归一化，
        # 所以最后补一层，让送进 Decoder 的输出是归一化过的
        return self.norm(x)
```

#### 3.7.4 建立 Encoder 实例

Encoder 的实例在 `make_model` 中创建：`Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)`。`make_model` 同时创建了 Decoder、Generator 等模块，完整代码见 [3.9 节](#39-完整的-transformer-实现)。

### 3.8 Decoder 全流程

Decoder 是 [3.1 节](#31-transformer-流程图)结构图的右半部分：同样由 $$L$$ 个相同的层（DecoderLayer）堆叠而成，每层自下而上依次是带 mask 的多头自注意力（Masked Multi-Head Attention）、多头交叉注意力和前馈网络，各自后面跟一个 Add & Norm；最上面是 Linear 和 Softmax。

Decoder 的特点：

- 和 Encoder 一样，Decoder 的核心模块也是多头注意力，只是每层有两个注意力模块。
- 和 Encoder 不同，Decoder 中间的多头注意力同时用到 Encoder 的输出和 Decoder 前一个子层的输出，用来建立输入句子和输出句子之间的关联。
- 另一点不同是，**Decoder 逐词预测下一个 token**，因此不能看到输出句子中未来的信息。它预测每一个单词时，会用到 Encoder 对**整个输入句子**的输出（通过交叉注意力），以及 Decoder 已经生成的全部单词。推理时它只能一个一个单词地生成；训练时则把整个目标句子一次性送进去（teacher forcing），靠 look-ahead mask 保证每个位置只能看到它之前的单词，这样不用写循环也能并行训练。

#### 3.8.1 数据预处理

与 Encoder 之前的数据预处理完全相同（[3.2 节](#32-数据预处理)），只是用的是目标语言的词表。

#### 3.8.2 第一个多头注意力（带 mask 的自注意力）

Decoder 中的第一个多头注意力仍然是自注意力，Q、K、V 都来自 Decoder 的输入 tgt，结构和 Encoder 中的多头注意力完全相同，区别在于 mask。Decoder 逐词预测，每次用之前的所有单词预测下一个单词；训练时为了并行，整个目标句子是一次性输入的，所以在算出 scores（即 $$QK^\top/\sqrt{d_h}$$）之后、softmax 之前，必须屏蔽掉与未来位置有关的分数。

为此，原论文引入了 look-ahead mask：给 scores 中右上三角（对角线以上，即 key 在 query 之后）的元素加上 $$-\infty$$，其余位置加 0，再做 softmax。下面是 4 个 token（`<start> I am fine`）的例子：

$$
\underbrace{\begin{pmatrix}0.7&0.1&0.1&0.1\\0.1&0.6&0.2&0.1\\0.1&0.3&0.6&0.1\\0.1&0.3&0.3&0.3\end{pmatrix}}_{\text{缩放后的 scores}}
+\underbrace{\begin{pmatrix}0&-\infty&-\infty&-\infty\\0&0&-\infty&-\infty\\0&0&0&-\infty\\0&0&0&0\end{pmatrix}}_{\text{look-ahead mask}}
=\begin{pmatrix}0.7&-\infty&-\infty&-\infty\\0.1&0.6&-\infty&-\infty\\0.1&0.3&0.6&-\infty\\0.1&0.3&0.3&0.3\end{pmatrix}
$$

$$
A=\text{softmax}(\cdot)=\begin{pmatrix}1&0&0&0\\0.378&0.622&0&0\\0.258&0.316&0.426&0\\0.214&0.262&0.262&0.262\end{pmatrix}
$$

第 $$i$$ 行是第 $$i$$ 个 token 的注意力权重：屏蔽之后，每一行只在它自己和之前的位置上分配权重，总和仍为 1。例如 `I` 所在的第 2 行只关注 `<start>` 和 `I`。

这里填的是 $$-\infty$$（代码中用 -1e9）而不是 0，原因与 [3.4 节](#34-缩放点积注意力单头)第 4 步相同：softmax 之后只有 $$e^{-\infty}=0$$ 才能让这些位置的权重为 0。

Decoder 的输入同样有 pad，所以 Decoder 自注意力的 mask 要同时屏蔽 pad 和未来位置。几种 mask 的用法如下：

- `src_mask` 只屏蔽源句子中的 pad（pad mask 的做法见 [3.4 节](#34-缩放点积注意力单头)第 4 步），用在 Encoder 的自注意力和 Decoder 的交叉注意力中（交叉注意力的 K、V 来自 Encoder，要屏蔽的是源句子里的 pad）。它的实现是 `src_mask = (src != pad).unsqueeze(-2)`，`src` 是建 batch 时得到的 $$(B, S)$$ token id 张量。
- `tgt_mask` 只用在 Decoder 的自注意力中，它既要屏蔽目标句子中的 pad，也要屏蔽未来位置，等于 pad mask 和 look-ahead mask 做“且”运算的结果。

代码实现时，先用 `torch.triu()` 得到上三角矩阵，取反得到下三角的 look-ahead mask，再与 pad mask 做“且”运算得到 `tgt_mask`：

```python
# Encoder 的 src_mask：只屏蔽 pad，(B, 1, S)
src_mask = (src != pad).unsqueeze(-2)

# Decoder 的 tgt_mask
def make_std_mask(tgt: torch.Tensor, pad: int) -> torch.Tensor:
    tgt_mask = (tgt != pad).unsqueeze(-2)                 # pad mask，(B, 1, T)
    # (B, 1, T) & (1, T, T)：两边都广播成 (B, T, T) 再逐元素“且”，同时屏蔽 pad 和未来位置
    tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)
    return tgt_mask                                       # (B, T, T)

def subsequent_mask(size):
    # look-ahead mask：下三角和对角线为 True，其余为 False，(1, T, T)
    attn_shape = (1, size, size)
    # triu(diagonal=1) 只保留对角线以上（不含对角线）的 1，取反后得到下三角
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(
        torch.uint8
    )
    return subsequent_mask == 0
```

#### 3.8.3 交叉注意力

Decoder 中的第二个注意力是交叉注意力（Cross-Attention），即 3.1 节结构图右边中间的那个 Multi-Head Attention，它的一路输入来自左边的 Encoder。和自注意力相比，它的 Q 和 K、V 来自两个不同的序列，因此称为“交叉”。

它的计算和自注意力完全相同，区别只有两点：

1. Q、K、V 的来源不同。Q 来自 Decoder（上一个子层的输出），K、V 来自 Encoder 的输出 memory（下图中的 $$x_2$$）。两边的 token 数一般不等（$$T$$ 和 $$S$$），但不影响计算，只是中间结果的形状变了：$$QK^\top$$ 和 $$A$$ 是 $$T\times S$$，输出仍是 $$T\times d_v$$。
2. mask 不同：用的是屏蔽源句子 pad 的 `src_mask`，上一小节已经讲过。

<figure><img src="/deep-learning/assets/transformer-study/cross-attention-shapes-raschka.png" alt="交叉注意力每一步的形状"><figcaption>交叉注意力每一步的形状：Q 来自 x<sub>1</sub>（Decoder 一侧，n 个 token），K、V 来自 x<sub>2</sub>（Encoder 输出，m 个 token），标 *new* 的是与自注意力不同的地方。图中的 n、m 对应本文的 T、S。图源：[3]</figcaption></figure>

#### 3.8.4 整个 Decoder 的实现

Decoder 中剩下的模块，例如 Add & Norm 和前馈网络，原理都和 Encoder 中的完全相同，这里不再重复。

代码实现中，和 Encoder 类似，Decoder 也先定义 DecoderLayer，再由 Decoder 包含 $$L$$ 个相同的 DecoderLayer。与 EncoderLayer 相比，DecoderLayer 多了一个交叉注意力加 Add & Norm 的子层（对照 3.1 节结构图的右半部分）。

```python
class DecoderLayer(nn.Module):
    """
    三个子层：
    1) 多头自注意力（只用目标句子，tgt_mask）-> SublayerConnection
    2) 多头交叉注意力（Q 来自上一个子层，K、V 来自 Encoder 的输出 memory，src_mask）-> SublayerConnection
    3) 前馈网络 -> SublayerConnection
    """

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        # size = d；self_attn、src_attn（交叉注意力）、feed_forward 是提前建好的模块
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (B, T, d)，memory: (B, S, d)，src_mask: (B, 1, S)，tgt_mask: (B, T, T)，返回 (B, T, d)
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, memory, memory, src_mask))
        return self.sublayer[2](x, self.feed_forward)

class Decoder(nn.Module):
    "最顶层的 Decoder：L 个相同的 DecoderLayer"

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        # x: (B, T, d)，memory: (B, S, d)，src_mask: (B, 1, S)，tgt_mask: (B, T, T)
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)   # 与 Encoder 相同，Pre-LN 需要在最后补一层 LayerNorm
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 9–16 行**：`DecoderLayer` 接收三个独立子模块（自注意力 `self_attn`、交叉注意力 `src_attn`、前馈网络 `feed_forward`），并克隆 3 个 `SublayerConnection` 各自管理自己的 LayerNorm、dropout 与残差相加。
- **第 20–22 行**：用 `lambda` 把多参数的注意力调用包装成单参数函数 `sublayer(x)`，确保 `SublayerConnection` 在 Pre-LN 时先对 `x` 做 `LayerNorm` 再送入子层；第 20 行 Q/K/V 均来自目标序列 `x` 并用 `tgt_mask` 屏蔽 pad 和未来位置，第 21 行 Q 来自 `x`、K/V 来自 Encoder 输出 `memory` 并用 `src_mask` 屏蔽源句 pad，第 22 行经过逐位置 FFN（对应[式 (7)](#eq-7)）。
- **第 27–30 行**：`Decoder` 深拷贝 $$L$$ 层 `DecoderLayer`，并额外准备一层顶部的 `LayerNorm`。
- **第 34–36 行**：同一份 Encoder 输出 `memory` 重复喂给全部 $$L$$ 层（Encoder 只需前向一次）；循环结束后再补一层 `self.norm(x)`，弥补 Pre-LN 最后一次残差相加未经归一化的问题。

</details>

### 3.9 完整的 Transformer 实现

除了 Encoder 和 Decoder，Decoder 后面还有一个 Linear 和一个 Softmax（3.1 节结构图最上面的两个模块），参考实现把它们合起来称为 Generator。它把 Decoder 输出的 $$(B, T, d)$$ 变成 $$(B, T, \lvert\mathcal V\rvert)$$，$$\lvert\mathcal V\rvert$$ 是目标语言的词表大小。模型通过预测概率来预测单词：每个位置都输出整个词表上的概率分布，训练希望正确单词的概率最大、其他单词的概率很小。

整个 Transformer 就由 Encoder、Decoder、Generator 这几个模块组成。Generator 和整个 Transformer 类的代码：

```python
class Generator(nn.Module):
    "Linear 把 d 维投影到词表大小，再做 log_softmax"

    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        # x: (B, T, d) -> (B, T, |V|)
        # 输出的是 log(softmax)，所以 3.10 节的损失用 KLDivLoss
        return F.log_softmax(self.proj(x), dim=-1)

class Transformer(nn.Module):
    """
    Encoder + Decoder + Generator。
    参考实现 [5] 把这个类命名为 EncoderDecoder，这里改名为 Transformer（前面提到的英译中实现也这样命名）
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        # src_embed、tgt_embed 都是 nn.Sequential(Embeddings, PositionalEncoding)
        # generator 只保存下来，不在 forward 中调用，由外面（3.10.2 节的损失）显式调用
        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def encode(self, src, src_mask):
        # src: (B, S) 的 token id，src_mask: (B, 1, S)，返回 memory (B, S, d)
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        # memory: (B, S, d)，tgt: (B, T) 的 token id，tgt_mask: (B, T, T)，返回 (B, T, d)
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        # 只有 Encoder -> Decoder，不包括 Generator；返回 (B, T, d)
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)
```

建立整个 Transformer 实例的代码：

```python
def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    # src_vocab、tgt_vocab：源、目标词表大小；N：层数 L；d_model：d；d_ff：FFN 中间维度；h：头数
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

    # 参考实现的初始化：所有矩阵参数用 Xavier（Glorot）均匀分布初始化
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
```

### 3.10 损失函数

#### 3.10.1 Label Smoothing 损失

Label Smoothing 出自 Szegedy et al. *Rethinking the Inception Architecture for Computer Vision*（[arXiv:1512.00567](https://arxiv.org/abs/1512.00567)），Transformer 原论文训练时使用了 $$\epsilon_{ls}=0.1$$ [[1]](#ref-1)。

模型在每个位置预测整个词表上的概率分布，希望正确单词的概率最大，其余尽量小。设词表大小为 $$\lvert\mathcal V\rvert$$，正确单词的 id 是 $$j$$，最直接的目标分布 $$y$$ 是一个 one-hot 向量：第 $$j$$ 个位置为 1，其余为 0。用模型的预测 $$\hat y$$ 和这个目标分布计算损失即可，例如用交叉熵（见[数学基础第 7.1 节](/deep-learning/math-foundation/#71-熵和交叉熵)）或 KL 散度（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）衡量两个分布之间的差异（见 PyTorch 文档 [KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html#kldivloss)）。

例如 $$\lvert\mathcal V\rvert=8$$、$$j=3$$ 时，$$y = [0,0,0,1,0,0,0,0]$$。

问题在于，one-hot 目标要求正确位置的概率等于 1，这只有在 logits（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）趋于无穷大时才能达到，模型会被推向过度自信（over-confident），容易过拟合、泛化变差。Label Smoothing 改用一个平滑过的目标分布 $$y'$$：正确位置的值是一个略小于 1 的 confidence，例如 0.9；pad 所在的位置仍为 0；其余位置是一个很小的值 $$\epsilon_{ls}/(\lvert\mathcal V\rvert-2)$$，其中 $$\epsilon_{ls} = 1 - \text{confidence}$$，这里是 0.1。分母减 2 是去掉 pad 和正确单词这两个位置，保证整个分布的总和仍为 1：

<span id="eq-9"></span>

$$
y'_k = \begin{cases}
1 - \epsilon_{ls}, & k = j \text{（正确词）}, \\
0, & k = \text{pad}, \\
\dfrac{\epsilon_{ls}}{\lvert\mathcal V\rvert - 2}, & \text{其余词}
\end{cases}
\tag{9}
$$

还是上面的例子，设 pad 的 id 是 0，平滑后的分布是 $$y'=[0,\ 0.0167,\ 0.0167,\ 0.9,\ 0.0167,\ 0.0167,\ 0.0167,\ 0.0167]$$。

平滑后的目标不再要求正确位置的概率为 1，相当于一种正则化（见[神经网络基础第 3.3.2 节](/deep-learning/nn-basics/#332-正则化l2-与-l1)）。原论文 [[1]](#ref-1) 的观察是：label smoothing 会让模型的 perplexity（见[LLM 基础第 3.2 节](/deep-learning/llm-basics/#32-训练目标交叉熵和困惑度)）变差（模型对预测更“不确定”），但翻译的准确率和 BLEU 分数更高。

```python
class LabelSmoothing(nn.Module):
    "Implement label smoothing."

    def __init__(self, size, padding_idx, smoothing=0.0):
        # size：词表大小 |V|（不是 d）；padding_idx：pad 的 id，通常为 0；smoothing：ε_ls，通常取 0.1
        super(LabelSmoothing, self).__init__()
        # KLDivLoss 要求输入是 log 概率、目标是概率；reduction="sum" 表示对所有元素求和
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing   # 正确单词的目标概率
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None               # 保存平滑后的目标分布，便于查看

    def forward(self, x, target):
        # x: (N_tok, |V|)，Generator 输出的 log 概率；target: (N_tok,)，正确单词的 id
        # 调用前 batch 和序列两维已经合并：(B, T, |V|) -> (B*T, |V|)，(B, T) -> (B*T,)
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        # 所有位置先填 ε/(|V|-2)；例如 ε = 0.1、|V| = 10000 时约为 1e-5
        true_dist.fill_(self.smoothing / (self.size - 2))
        # 把每一行中正确单词的位置设成 confidence：true_dist[i, target[i]] = confidence
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        # pad 这一列设为 0
        true_dist[:, self.padding_idx] = 0
        # 目标本身是 pad 的那些行（补齐的位置）整行设为 0，不参与损失
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        self.true_dist = true_dist
        # x 已经是 log 概率（Generator 最后是 log_softmax），true_dist 是普通概率，正好符合 KLDivLoss 的要求
        return self.criterion(x, true_dist)
```

#### 3.10.2 最终的损失实现

参考实现 [[5]](#ref-5) 把最终的损失计算封装在 `SimpleLossCompute` 类中，并实现了 `__call__()`，这样它的实例可以像普通的损失函数一样调用。它在初始化时还传入了 Generator，即 `__call__()` 中同时完成了 Generator 的前向计算（也可以把 Generator 放进 Transformer 的 `forward()`，两种写法结果相同）。使用时先创建 `LabelSmoothing` 实例，再传给 `SimpleLossCompute`。因为 Generator 在这里调用，传入的 `x` 是 Decoder 的输出（即 Generator 的输入），形状是 $$(B, T, d)$$。

```python
class SimpleLossCompute:
    """
    把 Generator、损失函数和优化器封装在一起：
    1) 训练和验证的流程相同，只是训练时有 optimizer，建两个实例即可
    2) generator、criterion、optimizer 初始化一次，之后每个 batch 直接调用
    """

    def __init__(self, generator, criterion, opt=None):
        # generator：Generator；criterion：通常是 LabelSmoothing；opt：优化器，验证时为 None
        self.generator = generator
        self.criterion = criterion
        self.opt = opt

    def __call__(self, x, y, norm_factor):
        # x: (B, T, d)，Decoder 的输出；y: (B, T)，目标 token id；norm_factor：通常是 batch 中的 token 数
        # 返回一个标量 loss。定义成 __call__ 是为了像函数一样调用：loss = sc(x, y, norm_factor)
        x = self.generator(x)   # (B, T, |V|)，Generator 在这里调用
        # 合并 batch 和序列两维后算损失，再除以 token 数，得到每个 token 的平均损失，
        # 避免梯度大小随 batch 中 token 数变化
        loss = (
            self.criterion(x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1))
            / norm_factor
        )
        # 只有训练时传入了 opt，才做反向传播和参数更新
        if self.opt is not None:
            loss.backward()
            self.opt.step()
            self.opt.optimizer.zero_grad()
        # 返回总损失（乘回 norm_factor），便于统计所有 batch 的损失之和
        return loss.item() * norm_factor
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 8–12 行**：把输出投影 `generator`、损失函数 `criterion`（如按[式 (9)](#eq-9) 构造目标分布的 `LabelSmoothing`）与可选优化器 `opt` 封装在一起；验证阶段传 `opt=None` 即可直接复用同一份计算逻辑。
- **第 17 行**：将 Decoder 输出 `(B, T, d)` 经 `Generator` 投影到词表维并做 `log_softmax`，得到 `(B, T, |V|)` 的对数概率。
- **第 20–23 行**：把 batch 与序列两维展平为 `(B*T, |V|)` 和 `(B*T,)` 送入 `KLDivLoss(reduction="sum")`，再除以有效 token 数 `norm_factor` 得到逐 token 平均损失，避免不同 batch 长度引起梯度幅度抖动。
- **第 25–28 行**：训练分支依次执行反向传播 `loss.backward()`、参数更新（含学习率调度封装 `self.opt.step()`）与梯度清零。
- **第 30 行**：通过 `.item()` 脱离计算图释放显存，再乘回 `norm_factor` 返回本批总损失，便于外层 `run_epoch` 按全 epoch 总有效 token 数精确加权平均。

</details>

损失的输入 `x` 是 Transformer 的输出，`y` 是目标。具体来说，训练时对一个 batch 已知：

1. 源句子的全部内容。例如英译中时，源句子就是英文句子，即 `batch.src`。
2. 目标句子在位置 $$t$$ 之前（从 0 开始）的全部单词，即 `batch.tgt[:, 0:t]`。训练时输入真实的历史单词而不是模型自己的预测，这种做法称为 teacher forcing。

要预测的是目标句子在位置 $$t$$ 的单词，即 `batch.tgt[:, t]`。

实现中把所有位置的预测目标放在一起：输入 `batch.tgt[:, :-1]`，目标是 `batch.tgt[:, 1:]`，两者错开一位，每个位置的目标都是它的下一个单词。这就是 `loss(x, y)` 中的 `y`（参考实现中的 `batch.tgt_y`），这样不需要写循环，一次前向就能算出所有位置的损失。推理时（[3.11 节](#311-推理)）只取最后一个位置的预测，即 `out[:, -1]`。

```python
# 提前定义损失实例
loss_compute = SimpleLossCompute(self.model.generator, criterion, opt=self.optimizer)

def run_epoch(self, data, loss_compute):
    # data：batch 迭代器；loss_compute：上面的 SimpleLossCompute
    # 返回每个 token 的平均损失
    start = time.time()
    total_loss = 0
    tokens = 0
    total_tokens = 0
    batch_interval = 50
    for i, batch in enumerate(data):
        batch = batch.to(self.device)
        out = self.model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        # batch.tgt_y 就是错开一位的目标 tgt[:, 1:]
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

    return total_loss / total_tokens
```

### 3.11 推理

推理时没有目标句子，Decoder 只能逐个生成单词（自回归，autoregressive，见[LLM 基础第 6.1 节](/deep-learning/llm-basics/#61-自回归生成)）。下面的实现使用最简单的贪心解码：每一步取概率最大的单词（原论文使用的是 beam search，见[LLM 基础第 6.2 节](/deep-learning/llm-basics/#62-贪心和-beam-search)），并在进入推理前调用 `self.model.eval()` 关闭 dropout（见[神经网络基础第 3.3.5 节](/deep-learning/nn-basics/#335-train--eval-模式)）。需要注意几点：

- Generator 不在 Transformer 类的 `forward()` 中，`decode()` 返回的只是 Decoder 的输出 `out`，形状 $$(B, T, d)$$，要再显式调用 Generator 得到词表上的预测。推理时只需要最后一个位置（当前要生成的单词）的预测，即 `out[:, -1]`，经过 Generator 后形状是 $$(B, \lvert\mathcal V\rvert)$$，其中概率最大的位置就是这一步生成的单词。
- 推理是一个循环：每次用已经生成的全部单词预测下一个单词，把它拼接到已生成的序列后面，再预测下一个。循环的次数由 `max_len` 决定（下面的代码中为 50）：从 `<bos>` 开始，最多再生成 `max_len - 1` 个单词，也可以在所有句子都生成了 `<eos>` 后提前结束（下面的代码没有做）。`<eos>` 是建训练数据时加在每个句子末尾的结束符，推理结束后，从左往右找到第一个 `<eos>`，它之前的单词就是最终的输出句子。

一个推理实现的例子：

```python
def evaluate(self, src, pad=0, bos_id=2, max_len=50):
    # src: (B, S) 的 token id 张量；max_len：输出的最大长度（含开头的 <bos>）
    # 返回 (B, max_len) 的 token id，每一行需要在第一个 <eos> 处截断
    self.model.eval()
    with torch.no_grad():
        src = src.to(self.device)
        src_mask = (src != pad).unsqueeze(-2)              # (B, 1, S)
        memory = self.model.encode(src, src_mask)          # (B, S, d)，Encoder 只算一次
        # 每个句子都从 <bos> 开始，(B, 1)
        tgt = torch.full((src.size(0), 1), bos_id, dtype=src.dtype, device=src.device)
        for t in range(max_len - 1):
            tgt_mask = subsequent_mask(tgt.size(-1)).type_as(src.data).to(src.device)
            out = self.model.decode(memory, src_mask, tgt, tgt_mask)   # (B, 当前长度, d)
            # 位置 i 的输出预测的是第 i + 1 个单词，所以只取最后一个位置
            prob = self.model.generator(out[:, -1])                    # (B, |V|)
            _, next_word = torch.max(prob, dim=1)                      # (B,)
            tgt = torch.cat([tgt, next_word.unsqueeze(-1)], dim=1)     # 长度加 1

    return tgt
```

## 4. 总结

下表按数据流动的顺序总结整个 Transformer（以机器翻译、参考实现的默认超参数为例）：

| 步骤 | 计算 | 形状变化 |
|---|---|---|
| 1. 输入 | 源句子和目标句子的 token id，句尾补 pad | src $$(B, S)$$，tgt $$(B, T)$$ |
| 2. Embedding + 位置编码 | $$X = \text{Embed}(\text{ids})\cdot\sqrt{d} + PE$$ | $$(B, S) \to (B, S, d)$$ |
| 3. Encoder（$$L$$ 层） | 每层：Self-Attention（src_mask 屏蔽 pad）→ Add & Norm → FFN → Add & Norm | 形状不变，输出 memory $$(B, S, d)$$ |
| 4. Decoder（$$L$$ 层） | 每层：Masked Self-Attention（tgt_mask 屏蔽 pad 和未来位置）→ Add & Norm → Cross-Attention（Q 来自 Decoder，K、V 来自 memory）→ Add & Norm → FFN → Add & Norm | $$(B, T, d)$$ |
| 5. Generator | Linear 投影到词表 + log_softmax | $$(B, T, d) \to (B, T, \lvert\mathcal V\rvert)$$ |
| 6. 训练 | 输入 tgt[:, :-1]，预测 tgt[:, 1:]（teacher forcing）；Label Smoothing + KL 散度损失，按 token 数归一化 | 一个标量 loss |
| 7. 推理 | Encoder 只算一次；Decoder 从 `<bos>` 开始，每步取最后一个位置的预测，拼接到输入后继续，直到 `<eos>` 或最大长度 | 每步 tgt 长度加 1 |

其中每个注意力模块内部都是同一套计算：

<span id="eq-10"></span>

$$
\begin{aligned}
\text{MultiHead}(Q,K,V) &= \text{Concat}(\text{head}_1,\ldots,\text{head}_h)\,W^O, \\
\text{head}_i &= \text{softmax}\!\Big(\frac{QW_i^Q\,(KW_i^K)^\top}{\sqrt{d_h}}+M\Big)\,VW_i^V
\end{aligned}
\tag{10}
$$

$$M$$ 是 mask：允许的位置为 0，屏蔽的位置为 $$-\infty$$。

## 5. 自检

1. RNN 做 seq2seq 有哪两个主要问题？注意力怎样解决？
2. 写出缩放点积注意力的公式。为什么要除以 $$\sqrt{d_h}$$？
3. $$Q$$、$$K$$、$$V$$ 分别来自哪里？在 Encoder 的 self-attention、Decoder 的 masked self-attention 和 cross-attention 里各是什么？
4. 多头注意力的参数量和单头相比是多少？多头的好处是什么？
5. 为什么需要位置编码？sin/cos 编码有什么性质？
6. Post-LN 和 Pre-LN 有什么区别？Pre-LN 为什么要在最后再加一层 LayerNorm？
7. Encoder 和 Decoder 的 mask 各屏蔽什么？mask 位置为什么填一个很大的负数而不是 0？
8. 训练时 Decoder 为什么能整句并行？推理时为什么不行？
9. Decoder 的输入和预测目标为什么要错开一位？
10. Generator 输出 log_softmax 时，为什么损失用 `KLDivLoss` 而不是 `CrossEntropyLoss`？

<details markdown="1">
<summary>参考答案</summary>

1. 一是必须按顺序逐步计算隐状态，不能并行；二是整个输入被压进一个定长向量，长句信息丢失。注意力让每个输出位置直接访问所有输入位置，按相关性加权；Transformer 再去掉 RNN，只用注意力，训练可以完全并行。
2. $$\operatorname{softmax}(QK^\top / \sqrt{d_h})\,V$$。$$q$$、$$k$$ 各维独立、方差为 1 时，点积的方差是 $$d_h$$；不缩放时 $$d_h$$ 大则点积很大，softmax 接近 one-hot，梯度几乎为 0。除以 $$\sqrt{d_h}$$ 让方差回到 1。
3. 都是输入乘以各自的投影矩阵。Encoder self-attention：三者都来自源句。Decoder masked self-attention：三者都来自目标句（已生成部分）。cross-attention：$$Q$$ 来自 Decoder，$$K$$、$$V$$ 来自 Encoder 的输出 memory。
4. 相同。多头的 Q、K、V 投影各是 $$h$$ 个 $$d\times d_h$$ 的矩阵，拼起来各是 $$d\times d$$，再加输出投影 $$W^O$$（$$d\times d$$），共 $$4d^2$$ 个权重（不计 bias），和带输出投影的 $$d$$ 维单头注意力一样。好处是每个头可以在不同的子空间里关注不同类型的关系。
5. 不加位置编码的自注意力是置换等变的：打乱输入顺序，每个 token 的输出不变，只是跟着换了位置，所以模型分不出词序。sin/cos 编码不需要训练；相对位移固定时，两个位置的编码之间是一个线性变换（旋转），模型容易学到相对位置。
6. Post-LN 在残差相加之后做 LayerNorm；Pre-LN 在子层之前做，残差通路上没有归一化，训练更稳定。正因为残差通路上没有归一化，最后的输出没有被归一化过，所以在 Encoder / Decoder 末尾要再加一层 LayerNorm。
7. Encoder 只屏蔽 pad；Decoder 的 self-attention 屏蔽 pad 和未来位置。填 0 时 $$e^0 = 1$$，被屏蔽的位置仍会分到权重；填一个很大的负数，softmax 后才接近 0。
8. 训练时整句目标已知（teacher forcing），用 look-ahead mask 保证每个位置只看到它之前的词，一次前向就能算出所有位置的预测。推理时后面的词还不存在，必须生成一个、拼回输入，再生成下一个。
9. 位置 $$i$$ 的输出要预测第 $$i + 1$$ 个词：输入 tgt[:, :-1]（从 `<bos>` 开始），目标 tgt[:, 1:]（到 `<eos>` 结束）。
10. `KLDivLoss` 要求输入已经在 log 空间，正好配合 log_softmax 和 label smoothing 后的目标分布。`CrossEntropyLoss` 内部会再做一次 log_softmax，若 Generator 已经做过就重复了。

</details>

## 6. 要点回顾

1. RNN 必须逐步计算隐状态，无法并行，且整个输入被压缩进定长向量；注意力让每个位置直接访问所有位置，Transformer 进一步去掉了 RNN，只用注意力。
2. 缩放点积注意力：$$\text{softmax}(QK^\top/\sqrt{d_h})V$$。除以 $$\sqrt{d_h}$$ 是为了让点积的方差保持在 1 附近，避免 softmax 饱和、梯度消失。
3. 多头注意力把 $$d$$ 拆成 $$h$$ 个 $$d_h$$ 维的头，各自计算注意力后拼接，再过一个 Linear；参数量 $$4d^2$$，与带输出投影的单头注意力相同，但每个头可以关注不同类型的关系。
4. 不加位置编码的自注意力是置换等变的，分不出词序，需要在输入上加位置编码；原论文用固定的 sin/cos 编码，不需要训练。
5. 每个子层外面都有残差连接和 LayerNorm；原论文是 Post-LN，参考实现和后来的大多数模型用 Pre-LN，后者需要在 Encoder / Decoder 末尾再加一层 LayerNorm。
6. Encoder 的 mask 只屏蔽 pad；Decoder 的 self-attention mask 同时屏蔽 pad 和未来位置；Cross-Attention 使用 src_mask。
7. 训练时整句并行（teacher forcing + look-ahead mask），推理时只能逐词生成。

> **易错点**
> - mask 加在 softmax 之前的 scores 上，屏蔽位置填很大的负数（-1e9），不是 0：填 0 时 $$e^0=1$$，被屏蔽的位置仍会分到权重。
> - softmax 在最后一维（key 的维度）上做，每一行（每个 query）的权重和为 1。
> - `transpose` 之后必须先 `contiguous()` 再 `view`，否则会报错；也可以直接用 `reshape`。
> - mask 的形状要能广播到 scores：src_mask 是 $$(B, 1, S)$$，tgt_mask 是 $$(B, T, T)$$，多头时再 `unsqueeze(1)` 增加 head 维度。
> - Embedding 的输出要乘以 $$\sqrt{d}$$ 再加位置编码。原论文没有说明理由，常见的解释是让 embedding 的数值和位置编码相当，避免位置编码盖过词的信息。
> - 训练时 Decoder 的输入和预测目标错开一位：输入 tgt[:, :-1]，目标 tgt[:, 1:]。
> - 参考实现中 Generator 输出的是 log_softmax，因此损失用 `nn.KLDivLoss`（要求输入在 log 空间）；如果改用 `nn.CrossEntropyLoss`，Generator 就不能再做 log_softmax。
> - 不在词表中的单词映射到 `<unk>`，它是正常的 token，不能和 pad 一起被 mask 掉。
