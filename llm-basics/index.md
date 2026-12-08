---
date: 2026-11-28 20:31:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Transformer, GPT, Sampling, LLM]
keywords: >-
  large language model, language modeling, next-token prediction, chain rule, cross-entropy, perplexity, bits per character, tokenization, BPE, byte-level BPE, UTF-8, GPT-2 regex, cl100k_base, special tokens, SentencePiece, SolidGoldMagikarp, minbpe, decoder-only Transformer, causal mask, pre-LN, weight tying, parameter count, FLOPs, 6ND, greedy decoding, beam search, temperature, top-k, top-p, nucleus sampling, scaling laws, Chinchilla, in-context learning, SFT, RLHF, reward model, PPO, DPO, n-gram.
summary: >-
  LLM（大语言模型）的基础：语言模型为什么就是"预测下一个 token"，交叉熵和困惑度怎样衡量它；BPE 分词怎样把文本切成 token（附从零实现），包括 UTF-8 字节、GPT-2 与 GPT-4 的预切分正则、特殊 token 与防注入、SentencePiece 的差异，以及分词带来的 7 种 LLM“怪病”；decoder-only Transformer 的因果掩码、结构、参数量和计算量；温度、top-k、top-p 等解码策略；scaling law 和 Chinchilla 的"每个参数约 20 个 token"；以及从预训练模型到对话助手的 SFT、RLHF 和 DPO。附 Tiny Shakespeare 上的 BPE 和 n-gram 语言模型小实验。
layout: note
title: "LLM 基础：从预测下一个 token 到对话助手"
description: "LLM fundamentals: next-token prediction, cross-entropy and perplexity, BPE tokenization from scratch, decoder-only Transformers with causal masks, parameter and FLOP counts, decoding strategies, scaling laws, and post-training with SFT, RLHF and DPO."
---

<style>
.llm-fig{margin:1.4em 0}
.llm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.llm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.llm-fig svg .sm{font-size:11.5px;fill:#667085}
.llm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# LLM 基础：从预测下一个 token 到对话助手

ChatGPT、Claude、Llama 这些 LLM（large language model，大语言模型）做的事情，归根到底只有一件：**给定前面的文字，预测下一个 token 的概率分布**。把这个分布采样出一个 token，接到输入后面，再预测下一个，如此循环，就生成了一段回答。

这个目标看起来简单，但要预测得准，模型必须“懂”语法、事实、推理和对话的规律。GPT-2 [[1]](#ref-1) 和 GPT-3 [[2]](#ref-2) 发现，只要把这件事用足够大的 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）、足够多的文本做下去，模型就会出现翻译、问答、写代码等能力，而这些能力从来没有被单独训练过。

本文讲清楚这条路线的每一个环节：文本怎样变成 token、模型结构是什么、怎样训练和采样、模型和数据该多大，以及怎样把一个“续写文本”的模型变成一个“听指令”的助手。下一篇 [GPT-2 从零实现](/deep-learning/gpt2-from-scratch/) 会把这里的模型完整写出来并训练。

## 参考资料

本文主要参考 GPT-2 [[1]](#ref-1)、GPT-3 [[2]](#ref-2) 两篇论文，分词参考 BPE [[3]](#ref-3) 以及 Karpathy 的 minbpe [[8]](#ref-8) 和视频课程 [[7]](#ref-7)，模型规模参考 Chinchilla [[4]](#ref-4)，后训练参考 InstructGPT [[5]](#ref-5)；正文中用 [n] 标注具体出处，其他论文在用到的地方直接给出链接。

- <a id="ref-1"></a>**[1] 主论文（GPT-2）**：Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- <a id="ref-2"></a>**[2] 规模带来的能力（GPT-3）**：Tom B. Brown et al. *Language Models are Few-Shot Learners*. NeurIPS 2020. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
- <a id="ref-3"></a>**[3] 子词分词（BPE）**：Rico Sennrich, Barry Haddow, Alexandra Birch. *Neural Machine Translation of Rare Words with Subword Units*. ACL 2016. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909)
- <a id="ref-4"></a>**[4] 模型和数据该多大（Chinchilla）**：Jordan Hoffmann et al. *Training Compute-Optimal Large Language Models*. NeurIPS 2022. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- <a id="ref-5"></a>**[5] 从语言模型到助手（InstructGPT）**：Long Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- <a id="ref-6"></a>**[6] 写得很清楚的教程和代码**：Andrej Karpathy 的 [minbpe](https://github.com/karpathy/minbpe)（BPE 分词）、[nanoGPT](https://github.com/karpathy/nanoGPT) 和 [build-nanogpt](https://github.com/karpathy/build-nanogpt)（GPT-2 复现），以及配套的视频课程 *Neural Networks: Zero to Hero*。
- <a id="ref-7"></a>**[7] 视频课程（Neural Networks: Zero to Hero）**：Andrej Karpathy. [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)。本文第 3.2 节的“计数 bigram 等价于单层网络”来自 makemore 的前两讲，第 4 节的分词和各种“怪病”来自 *Let's build the GPT Tokenizer*。
- <a id="ref-8"></a>**[8] 分词器实现（minbpe）**：Andrej Karpathy. [karpathy/minbpe](https://github.com/karpathy/minbpe)。约 300 行的 BasicTokenizer、RegexTokenizer（GPT-2 / GPT-4 预切分、特殊 token）和 GPT4Tokenizer（与 tiktoken 对齐）。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 从“预测下一个 token”出发的导读：语言模型是什么，n-gram 为什么不够，全文怎样展开 |
| 2 | 符号约定 | |
| 3 | 语言模型 | 训练目标就是每个位置预测下一个 token 的交叉熵；一次前向同时算 $$T$$ 个位置；计数 bigram 等价于单层网络 |
| 4 | 分词 | BPE 反复合并最频繁的相邻对；UTF-8 字节与 GPT-2 / GPT-4 预切分；7 种分词“怪病”；特殊 token、词表扩展、SentencePiece |
| 5 | decoder-only Transformer | 因果掩码；pre-LN block；参数量约 $$12Ld^2$$，训练计算量约 $$6ND$$ |
| 6 | 生成 | 贪心、beam search、温度、top-k、top-p |
| 7 | Scaling law | 损失随参数量、数据量、计算量按幂律下降；算力最优约每参数 20 个 token |
| 8 | 从预训练到助手 | 上下文学习；SFT；RLHF（奖励模型 + PPO）；DPO |
| 9 | 实验 | Tiny Shakespeare 上的 BPE 和 n-gram（分词效率对比图见第 4.4 节） |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **Transformer**：自注意力、多头注意力、编码器和解码器、训练时的掩码。见 [Transformer 篇第 3 节](/deep-learning/transformer-study/#3-transformer-框架和流程)。本文用到的是其中的**解码器**部分（[第 3.8 节](/deep-learning/transformer-study/#38-decoder-全流程)）。
- **交叉熵与 softmax**：分类网络输出 logits，经过 softmax 得到概率，用交叉熵训练。见 [神经网络基础第 2.2 节](/deep-learning/nn-basics/#22-输出层与损失函数)。
- **最大似然、熵与 KL 散度**：见 [数学基础第 7 节](/deep-learning/math-foundation/#7-信息论熵交叉熵与-kl-散度)、[第 8 节](/deep-learning/math-foundation/#8-最大似然估计)。
- **残差连接、LayerNorm、AdamW**：见 [神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)、[第 4.3 节](/deep-learning/nn-basics/#43-归一化)、[第 3.2 节](/deep-learning/nn-basics/#32-优化器与学习率)。

## 1. 背景

在手机上打出“今天天气”，输入法的候选栏会给出“真好”“不错”。这就是语言模型最朴素的样子：看到前面的字，猜后面最可能出现什么。ChatGPT 这样的 LLM 做的是同一件事，只是它能看的前文长到几千上万个 token，猜得也准到能写文章、答题、写代码。本章从这个问题出发，说明为什么“预测下一个 token”这样简单的目标就够用，最朴素的办法为什么走不远，以及全文接下来怎样展开。

### 1.1 什么是语言模型

**语言模型**给一段文本 $$x_1, x_2, \dots, x_T$$ 赋予一个概率 $$p(x_1, \dots, x_T)$$。按概率的链式法则（[第 3.1 节](#31-链式法则)推导），这个概率总可以拆成一连串“下一个 token”的条件概率相乘：第一个 token 的概率，乘以给定它时第二个 token 的概率，再乘以给定前两个时第三个的概率，依此类推。

所以只要有一个模型能回答“给定前文 $$x_{<t}$$，下一个 token $$x_t$$ 是什么的概率”，就同时得到了：

1. **打分**：任意一段文本有多“像话”；
2. **生成**：从 $$p(x_1)$$ 采样一个 token，再从 $$p(x_2 \mid x_1)$$ 采样一个，依次类推。

<figure class="llm-fig">
<svg viewBox="0 0 780 200" role="img" aria-label="自回归生成：前文送进语言模型，得到下一个 token 的分布，采样后接到前文后面">
  <defs><marker id="bgar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#475467"/></marker></defs>
  <g fill="#f3f5f7" stroke="#667085">
    <rect x="20" y="70" width="52" height="30" rx="5"/><rect x="76" y="70" width="52" height="30" rx="5"/>
  </g>
  <text x="46" y="90" text-anchor="middle">the</text><text x="102" y="90" text-anchor="middle">cat</text>
  <text x="74" y="60" text-anchor="middle" class="sm">前文 x_&lt;t</text>
  <path d="M132 85 H180" stroke="#475467" marker-end="url(#bgar)"/>
  <rect x="184" y="62" width="130" height="46" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="249" y="82" text-anchor="middle">语言模型</text><text x="249" y="99" text-anchor="middle" class="sm">输出 logits，softmax</text>
  <path d="M318 85 H366" stroke="#475467" marker-end="url(#bgar)"/>
  <g fill="#cfe0f7" stroke="#2f5d8a">
    <rect x="380" y="38" width="34" height="72"/><rect x="420" y="74" width="34" height="36"/><rect x="460" y="92" width="34" height="18"/><rect x="500" y="102" width="34" height="8"/>
  </g>
  <line x1="374" y1="110" x2="544" y2="110" stroke="#98a2b3"/>
  <g class="sm" text-anchor="middle"><text x="397" y="126">sat</text><text x="437" y="126">is</text><text x="477" y="126">ran</text><text x="517" y="126">…</text></g>
  <text x="462" y="30" text-anchor="middle" class="sm">p(x_t | x_&lt;t)，V 个 token 的分布</text>
  <path d="M548 85 H596" stroke="#475467" marker-end="url(#bgar)"/>
  <rect x="600" y="62" width="70" height="46" rx="8" fill="#f8ece0" stroke="#b5651d"/><text x="635" y="90" text-anchor="middle">采样</text>
  <path d="M674 85 H706" stroke="#475467" marker-end="url(#bgar)"/>
  <rect x="710" y="70" width="52" height="30" rx="5" fill="#e5f1e7" stroke="#3f7a4f"/><text x="736" y="90" text-anchor="middle">sat</text>
  <path d="M736 104 V170 H102 V104" stroke="#3f7a4f" fill="none" stroke-dasharray="5 4" marker-end="url(#bgar)"/>
  <text x="420" y="188" text-anchor="middle" class="sm">把采到的 token 接到前文后面，再预测下一个，直到生成结束符</text>
</svg>
<figcaption>自回归生成。语言模型每一步只回答一个问题：给定前文，下一个 token 的概率分布是什么；采样一个 token 接到前文后面，再重复。</figcaption>
</figure>

这里的 token 是文本的基本单位，可以是一个字符、一个词，或者介于两者之间的“子词”（[第 4 节](#4-分词把文本变成-token)）。

### 1.2 从 n-gram 到神经网络

早期的语言模型是 **n-gram**：只看前 $$n-1$$ 个 token，用训练语料里的出现次数估计概率。它的问题是上下文一长，绝大多数组合在语料里从没出现过，概率估不出来（[第 9.2 节](#92-n-gram-语言模型)的实验）。神经网络语言模型用参数共享解决这个问题：相似的上下文得到相似的表示，没见过的组合也能泛化。Transformer 让上下文可以长到几千甚至上百万个 token。

### 1.3 全文怎样展开

整条路线可以看成一条流水线：文本先被**分词**成 token 序列（[第 4 节](#4-分词把文本变成-token)）；token 送进 **decoder-only Transformer**，输出下一个 token 的分布（[第 5 节](#5-decoder-only-transformer)）；训练时用交叉熵让真实文本的概率最大（[第 3 节](#3-语言模型预测下一个-token)），生成时从分布里采样（[第 6 节](#6-生成解码策略)）。在此之上，**scaling law** 回答模型和数据该多大（[第 7 节](#7-scaling-law模型和数据该多大)），**SFT、RLHF 和 DPO** 把一个“续写文本”的模型变成听指令的助手（[第 8 节](#8-从预训练模型到对话助手)）。最后在 Tiny Shakespeare 上做一个分词和 n-gram 的小实验（[第 9 节](#9-实验tiny-shakespeare-上的分词和-n-gram-语言模型)）。

读完本文，应该能回答这些问题：为什么语言模型的训练损失就是逐位置的交叉熵，初始值应该是多少；BPE 怎样把文本切成 token，分词会带来哪些怪现象；一个 GPT 的参数量和训练计算量怎样估算；温度、top-k、top-p 怎样改变采样；模型和数据应该按什么比例增长；以及一个预训练模型怎样一步步变成对话助手。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$V$$ | 词表大小（GPT-2 为 50257） | `vocab_size` | |
| $$x_1, \dots, x_T$$ | token 序列，$$x_t \in \{0, \dots, V-1\}$$ | `idx` | `[B, T]` |
| $$x_{<t}$$ | 位置 $$t$$ 之前的所有 token | | |
| $$T$$ | 序列长度，最大为上下文长度 $$T_{\max}$$ | `T`, `block_size` | |
| $$B$$ | batch 大小 | `B` | |
| $$d$$ | 隐藏维度，即原论文的 $$d_{model}$$（GPT-2 small 为 768） | `n_embd` | |
| $$L$$ | Transformer block 层数 | `n_layer` | |
| $$h$$ | 注意力头数 | `n_head` | |
| $$d_h = d/h$$ | 每个头的维度，即 Transformer 篇的 $$d_k$$ | | |
| $$x$$（不带下标） | 残差流，即每个 block 的输入和输出 | `x` | `[B, T, d]` |
| $$z_t \in \mathbb{R}^V$$ | 位置 $$t$$ 输出的 logits | `logits` | `[B, T, V]` |
| $$p_\theta(x_t \mid x_{<t})$$ | 模型预测的下一个 token 分布，$$= \mathrm{softmax}(z_{t-1})$$ | | |
| $$N$$ | 模型参数量。Kaplan 的 scaling law 里不含 embedding；本文用 $$6ND$$ 估算时直接用总参数量 | | |
| $$D$$ | 训练用的 token 总数 | | |
| $$C$$ | 训练计算量（FLOPs） | | |
| $$\tau$$ | 采样温度 | `temperature` | |

**下标的约定。** 位置 $$t$$ 的输出 $$z_t$$ 用来预测**下一个** token $$x_{t+1}$$。这是实现语言模型时最容易错的地方（[第 3.3 节](#33-并行训练一次前向算-t-个损失)）。$$x_1$$ 之前还有一个起始 token $$x_0$$（BOS；GPT-2 用 `<|endoftext|>`），所以 $$t = 1$$ 时用的是它的输出 $$z_0$$。

## 3. 语言模型：预测下一个 token

语言模型的训练目标是让模型给真实文本尽可能高的概率。本节说明这个目标就是逐位置的交叉熵，以及 Transformer 为什么能一次前向把所有位置的损失都算出来。

### 3.1 链式法则

<span id="eq-1"></span>

$$
p_\theta(x_1, \dots, x_T) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
\tag{1}
$$

这一步没有任何近似，任何序列分布都可以这样分解。模型的设计只决定条件概率 $$p_\theta(x_t \mid x_{<t})$$ 怎样计算：n-gram 只看最近 $$n-1$$ 个 token，RNN（见[神经网络基础第 4.5.2 节](/deep-learning/nn-basics/#452-rnn)）把前文压成一个固定长度的向量，Transformer 直接对前文的所有 token 做注意力。

### 3.2 训练目标：交叉熵和困惑度

[最大似然](/deep-learning/math-foundation/#8-最大似然估计)就是最大化训练文本的对数概率。对 [式 (1)](#eq-1) 取负对数并对位置取平均：

<span id="eq-2"></span>

$$
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
\tag{2}
$$

每一项就是一个 $$V$$ 类分类问题的[交叉熵](/deep-learning/math-foundation/#71-熵和交叉熵)：正确答案是真实的下一个 token。所以训练语言模型在代码上就是 `F.cross_entropy(logits, targets)`，和图像分类没有区别。

常用的两个派生指标：

<span id="eq-3"></span>

$$
\mathrm{PPL} = e^{\mathcal{L}},\qquad
\mathrm{bpc} = \frac{\mathcal{L}\cdot(\text{token 数})}{\ln 2\cdot(\text{字符数})}
\tag{3}
$$

- **困惑度**（perplexity，PPL）：等效的“每步候选个数”。
- **每字符比特数**（bits per character，bpc）：把损失换算成比特，再除以字符数而不是 token 数。不同分词器的 token 长度不同，每 token 的损失不能直接比较，换算到每字符之后才可以比（[第 9 节](#9-实验tiny-shakespeare-上的分词和-n-gram-语言模型)）。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：为什么 $$\mathrm{PPL} = \exp(\mathcal{L}_{\text{CE}})$$ 可以理解为“每步平均有效分支数”，以及为什么不能跨词表直接比较 PPL？</summary>

把 [式 (2)](#eq-2) 代入 [式 (3)](#eq-3)，将指数与求和展开为连乘：

$$
\begin{aligned}
\mathrm{PPL}
&= \exp\!\left(-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t \mid x_{<t})\right) \\
&= \left(\prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})\right)^{-1/T} \\
&= \left(\prod_{t=1}^{T} \frac{1}{p_\theta(x_t \mid x_{<t})}\right)^{1/T}.
\end{aligned}
$$

- **为什么是“有效分支数”**：如果模型在每一步都面对 $$K$$ 个等可能的候选（即每步概率 $$p_\theta(x_t \mid x_{<t}) = 1/K$$），代入上式恰好得到 $$\mathrm{PPL} = K$$。对一般分布而言，$$1 / p_\theta(x_t \mid x_{<t})$$ 是第 $$t$$ 步的“瞬时等效分支数”，而 $$\mathrm{PPL}$$ 正是全序列各步等效分支数的**几何平均**。从信息论（[数学基础第 7.1 节](/deep-learning/math-foundation/#71-熵和交叉熵)）看，交叉熵 $$\mathcal{L}$$ 度量平均每个 token 的信息量（nats），取指数 $$\exp(\mathcal{L})$$（若用 $$\log_2$$ 则是 $$2^{H_2}$$）恰好把对数尺度还原回“等价均匀状态数”。
- **为什么不同词表大小不能直接横向比 PPL**：设同一段文本共 $$M$$ 个字符，分词器 A 把它切成 $$T_A$$ 个 token，分词器 B 把它切成 $$T_B$$ 个 token。即便两个模型对整段文本赋予**完全相同**的联合概率 $$p(\text{text})$$（压缩能力一模一样），两者的每 token 交叉熵分别是：

  $$
  \mathcal{L}_A = -\frac{1}{T_A}\log p(\text{text}),\qquad
  \mathcal{L}_B = -\frac{1}{T_B}\log p(\text{text}),
  $$

  于是 $$\mathrm{PPL}_A = p(\text{text})^{-1/T_A}$$、$$\mathrm{PPL}_B = p(\text{text})^{-1/T_B}$$。词表更小、切分更细的模型（$$T_A > T_B$$）把同一份总负对数似然分摊到更多步上，每步 $$\mathcal{L}_A$$ 更小，$$\mathrm{PPL}_A$$ 就会**系统性偏低**。例如字符级模型每步只在几十个字符里猜，PPL 往往是个位数，但这绝不意味着它比词表 50257、PPL 为 20 的 GPT-2 更强。
- **正确的跨分词器比法**：把分母换成与分词无关的物理单位，即每字符比特数 $$\mathrm{bpc}$$（[式 (3)](#eq-3)）或每字节比特数 $$\mathrm{bpb} = \frac{\mathcal{L}\cdot T}{\ln 2 \cdot (\text{UTF-8 字节数})}$$，它们衡量的都是压缩同一段原始文本所需的平均比特数。

</details>

#### 手算一遍

设模型对 “the cat sat” 三个 token 依次给出

$$
p(\text{the}) = 0.05,\quad p(\text{cat} \mid \text{the}) = 0.01,\quad p(\text{sat} \mid \text{the cat}) = 0.2
$$

1. **整句概率**：$$0.05 \times 0.01 \times 0.2 = 10^{-4}$$。
2. **平均负对数似然**（每个 token 的交叉熵损失）：$$-\frac{1}{3}\ln 10^{-4} = \frac{9.21}{3} = 3.07$$ nats。nat 是信息量的单位：用自然对数 $$\ln$$ 算出的信息量单位是 nat，用 $$\log_2$$ 算出的单位是比特（bit），$$1\ \text{nat} = 1/\ln 2 \approx 1.44$$ 比特。PyTorch 的交叉熵用的是自然对数，所以训练日志里的损失都是 nats。
3. **困惑度**（perplexity）：$$e^{3.07} = 21.5$$。可以理解为“模型在每个位置平均像是在 21.5 个等可能的候选里猜”。
4. **对比：完全不懂的模型。** 如果词表有 $$V = 50257$$ 个 token（GPT-2 的大小），对每个 token 都给 $$1/V$$，损失是 $$\ln 50257 = 10.82$$，困惑度就是 50257。一个刚初始化的语言模型，损失应该就在这个值附近，这是检查实现对不对的第一个信号。

#### 用代码跑一遍

用字符级的二元模型（bigram，只看前一个字符）统计频率、计算损失并生成文本：

```python
import torch

text = "hello world. hello there. how are you? " * 50
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([stoi[c] for c in text])

# 统计 "前一个字符 -> 下一个字符" 的次数，加 1 平滑后归一化成条件概率表
counts = torch.ones(V, V)
counts.index_put_((ids[:-1], ids[1:]), torch.ones(len(ids) - 1), accumulate=True)
P = counts / counts.sum(1, keepdim=True)          # P[a, b] = p(下一个是 b | 当前是 a)

nll = -P[ids[:-1], ids[1:]].log().mean()          # 每个字符的平均交叉熵
print(f"loss {nll:.3f} nats, perplexity {nll.exp():.2f}, "
      f"uniform {torch.log(torch.tensor(V)):.3f}")

g = torch.Generator().manual_seed(0)
x = [stoi["h"]]
for _ in range(40):                                # 自回归生成：采样一个，接上，再采样
    x.append(torch.multinomial(P[x[-1]], 1, generator=g).item())
print("".join(chars[i] for i in x))
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–6 行**：从 `text` 提取所有去重并排序的字符构成词表 `chars`（大小 $$V$$），建立字符到编号的映射 `stoi`，再把整段文本转成 1D 整数张量 `ids`。
- **第 8–11 行**：`counts = torch.ones(V, V)` 用全 1 初始化 $$V \times V$$ 计数矩阵（即拉普拉斯加 1 平滑，避免未见过的字符对概率为 0、取对数时出现 $$-\infty$$）。`ids[:-1]` 与 `ids[1:]` 错开一位，分别对应所有相邻转移 $$(x_t, x_{t+1})$$；`index_put_(..., accumulate=True)` 把每对相邻字符的出现次数累加到 `counts[a, b]`。随后按行归一化 `counts / counts.sum(1, keepdim=True)`，使每一行之和为 1，得到条件概率表 $$P[a, b] = p(b \mid a)$$。
- **第 13–15 行**：用高级索引 `P[ids[:-1], ids[1:]]` 一次性取出文本中每个真实转移的预测概率，取负对数再求平均，直接对应 [式 (2)](#eq-2) 的交叉熵 `nll`；`nll.exp()` 对应 [式 (3)](#eq-3) 的困惑度，同时打印均匀基线 $$\ln V$$ 作为对照。
- **第 17–21 行**：固定随机种子 `g`，以 `"h"` 为起点循环 40 步；每步用当前最后一个字符 `x[-1]` 查出条件分布 `P[x[-1]]`，由 `torch.multinomial(..., 1)` 按概率采一个字符编号并追加到序列末尾，最后把编号还原为字符串。

</details>

损失远低于均匀分布的 $$\ln V$$，生成的文本有局部的样子，但没有长程结构。把“查表”换成以整个前文为输入的 Transformer，就是 GPT。

在这之前，值得先看清一件事：**这张“计数查表”的 bigram，和一个单层神经网络在数学上是同一个模型**。把前一个字符写成 one-hot 向量 $$e_a$$，乘一个 $$V \times V$$ 的权重矩阵 $$W$$（结果恰好是 $$W$$ 的第 $$a$$ 行，所以 one-hot 乘矩阵就是查表），再过 softmax，就得到下一个字符的分布；用 [式 (2)](#eq-2) 的交叉熵做梯度下降：

```python
W = torch.zeros(V, V, requires_grad=True)
logits = F.one_hot(x, V).float() @ W                  # 等价于 W[x]：查第 x 行
loss = F.cross_entropy(logits, y) + lam * (W ** 2).mean()   # 交叉熵 + L2 正则
```

不加正则时，最大似然的最优解就是“计数后归一化”的那张概率表（$$W$$ 的每一行是对数概率）。加上 L2 正则后，$$W$$ 被拉向 0，而全零的 logits 经过 softmax 正好是均匀分布，所以**正则化强度 $$\lambda$$ 的作用就是把每一行往均匀分布收缩**。这和上面代码里“每个格子先加 1”的平滑是同一种思想：平滑计数把少数几次观察到的频率和均匀分布混合，$$\lambda$$ 越大就越接近均匀。区别只在优化方式：计数是一步闭式解，神经网络是梯度下降。

两者的差别在上下文变长时才显现。看前 $$n-1$$ 个 token 的查表需要 $$V^{n-1}$$ 行，$$V = 50257$$ 时，两个 token 的上下文就有约 $$2.5 \times 10^9$$ 行，而且大部分组合在训练集里一次也没出现过（[第 9.2 节](#92-n-gram-语言模型)的实验会看到过拟合有多快）。神经网络的做法是把每个 token 先映射成一个 $$d$$ 维的 embedding，再拼接或混合后输出 logits，参数量只随 $$n$$ 线性增长，而且相似的上下文共享同一组参数。这就是从 n-gram 走向神经网络、最终走向 Transformer 的出发点。

### 3.3 并行训练：一次前向算 $$T$$ 个损失

**Teacher forcing。** 训练时，模型预测第 $$t$$ 个 token 用的前文 $$x_{<t}$$ 是训练文本里的**真实** token，而不是模型自己前几步生成的 token，好比老师在旁边把每一步的正确答案递给学生，这种做法叫 teacher forcing。它的好处是每个位置的输入都是确定的，不必等前一步生成完，各个位置可以独立地算损失；代价是训练和生成不完全一致：生成时前文来自模型自己，一旦前面某步出错，模型面对的是训练时没见过的前文，错误可能越积越多（这称为 exposure bias）。实践中，模型足够大、数据足够多时这个问题并不严重，所以 LLM 的预训练都用 teacher forcing。

RNN（循环神经网络）训练时同样用 teacher forcing，但它的隐藏状态要按时间一步一步更新，第 $$t$$ 步必须等第 $$t-1$$ 步算完。Transformer 用**因果掩码**（[第 5.2 节](#52-因果掩码)）保证位置 $$t$$ 只看得到 $$x_{\le t}$$，于是一条长度 $$T$$ 的序列一次前向就同时给出 $$T$$ 个预测：

```python
# idx: [B, T+1] 的一段连续 token
x, y = idx[:, :-1], idx[:, 1:]          # 输入和目标错开一位
logits = model(x)                        # [B, T, V]；logits[:, t] 只依赖 x[:, :t+1]
loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))   # 式 (2)
```

一条 1024 个 token 的序列提供 1024 个训练样本，这是 Transformer 语言模型训练效率高的原因之一。

> **易错点**
>
> 1. **输入和目标要错开一位。** `x = idx[:, :-1]`、`y = idx[:, 1:]`。忘了错位，模型只要把输入抄到输出就能让损失趋近于零，但什么也没学到。
> 2. **因果掩码不能漏。** 漏了掩码，位置 $$t$$ 能看到 $$x_{t+1}$$，训练损失会低得不正常，生成时却完全不会说话。训练损失远低于预期时，先查掩码。
> 3. **初始损失应接近 $$\ln V$$。** GPT-2 的词表下约 10.8。明显偏高说明输出层初始化太大，logits 过于自信。

## 4. 分词：把文本变成 token

模型的输入是整数序列，所以第一步要把文本切成 token 并编号。切法决定了词表大小、序列长度，也影响模型擅长什么、不擅长什么。

### 4.1 字符、词还是子词

| 切法 | 词表大小 | 序列长度 | 问题 |
|---|---|---|---|
| 字符（或字节） | 很小（字节只有 256） | 很长 | 注意力的计算量随长度平方增长；模型要自己从字母拼出词 |
| 词 | 很大（几十万），仍有未登录词 | 短 | 新词、拼写错误、词形变化都变成 `<unk>`；罕见词的 embedding 学不好 |
| **子词**（BPE 等） | 可控（几万到十几万） | 适中 | 常见词是一个 token，罕见词拆成几段，任何文本都能表示 |

现在的 LLM 都用子词。最常用的算法是 **BPE**（byte pair encoding）[[3]](#ref-3)，它原本是一种数据压缩算法。

### 4.2 BPE 的训练

从最小单位（字符或字节）出发，**反复把训练语料里出现次数最多的相邻 token 对合并成一个新 token**，直到词表达到目标大小：

1. 把语料切成最小单位，词表 = 所有最小单位；
2. 统计所有相邻对的出现次数；
3. 把最频繁的一对 $$(a, b)$$ 合并成新 token $$ab$$，加入词表，记下这条合并规则；
4. 回到第 2 步，直到词表有 $$V$$ 个 token。

例如语料里 “low lower lowest newer newest” 各出现若干次，第一次合并可能是 `w`+`e` → `we`，然后 `l`+`o` → `lo`，再 ` `+`lo` → ` lo`，最后 ` lowest` 整个成为一个 token。合并规则的顺序就是 token 的“出生顺序”，编码新文本时也按这个顺序应用。

```python
from collections import Counter

def merge(ids, pair, new_id):
    """把元组 ids 里所有的相邻对 pair 替换成 new_id。"""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return tuple(out)

def train_bpe(chunks, vocab_size):
    """chunks: 预切分后的文本片段列表（见 4.3 节）。返回合并规则和词表。"""
    words = Counter(tuple(c.encode("utf-8")) for c in chunks)   # 片段 -> 字节元组，带出现次数
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for new_id in range(256, vocab_size):
        stats = Counter()
        for w, n in words.items():                # 统计相邻对，按片段出现次数加权
            for p in zip(w, w[1:]):
                stats[p] += n
        pair = max(stats, key=stats.get)          # 最频繁的一对
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        words = Counter({merge(w, pair, new_id): n for w, n in words.items()})
    return merges, vocab

def encode(chunk, merges):
    ids = tuple(chunk.encode("utf-8"))
    while len(ids) >= 2:                          # 每次合并"出生最早"的那一对
        pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return list(ids)

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–10 行（`merge`）**：从左到右扫描元组 `ids`，每遇到相邻的 `(ids[i], ids[i + 1]) == pair`，就输出 `new_id` 并把指针前移两位（`i += 2`），否则原样保留当前 token 并前移一位（`i += 1`）。用 `i += 2` 保证非重叠替换（例如 `aaa` 合并 `aa` 时只合并前两个，得到 `(new_id, a)`，不会重复消费中间元素）。
- **第 12–25 行（`train_bpe`）**：第 14 行把预切分后的片段编码为 UTF-8 字节元组并用 `Counter` 去重计数，避免对重复词重复统计；第 15 行初始化基础词表为 0–255 共 256 个单字节。主循环每轮分配一个新编号 `new_id`（从 256 递增到 `vocab_size - 1`）：第 17–20 行用 `zip(w, w[1:])` 遍历每个片段的所有相邻对，并按该片段在语料中的频次 `n` 加权累加到 `stats`；第 21–23 行选出频次最高的 `pair`，记录合并规则 `merges[pair] = new_id` 并把两个子 token 的字节拼接成新词条；第 24 行把所有片段中的 `pair` 替换为 `new_id` 进入下一轮。
- **第 27–34 行（`encode`）**：把新片段先转成原始 UTF-8 字节序列，只要长度 $$\ge 2$$，就在当前所有相邻对里挑出**在 `merges` 中编号最小**（即训练时“出生最早”）的一对——`merges.get(p, float("inf"))` 把未出现在规则表中的对排到无穷大；若最小的对也不在 `merges` 中说明已无可合并对，跳出循环；否则用 `merge` 执行合并并继续。
- **第 36–37 行（`decode`）**：先把所有 token 对应的字节串拼接成完整 `bytes`，再统一做 UTF-8 解码；`errors="replace"` 在模型生成了不合法的残缺字节序列时用替换符（U+FFFD）兜底，防止抛出 `UnicodeDecodeError`。

</details>

### 4.3 字节级 BPE 和 GPT-2 的预切分

GPT-2 [[1]](#ref-1) 做了两个关键选择：

- **字节级**：最小单位是 UTF-8 的 256 个字节，而不是 Unicode 字符。任何文本（中文、emoji、乱码）都能无损表示，永远不会出现未登录 token。GPT-2 的词表是 256 个字节 + 50000 次合并 + 1 个特殊 token `<|endoftext|>` = **50257**。
- **正则预切分**：先用一个正则表达式把文本切成“词、数字、标点、空白”这样的片段，BPE 只在片段内部合并。否则会学出 `dog.`、`dog!`、`dog?` 这样把词和标点粘在一起的 token，浪费词表。GPT-2 的正则是

```python
import regex as re   # 需要支持 \p{L} 的 regex 库，不是标准库 re
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
print(re.findall(GPT2_PAT, "Hello world, it's 2024!"))
# ['Hello', ' world', ',', ' it', "'s", ' 2024', '!']
```

注意空格是**跟在后面的词一起**的：`" world"` 是一个片段，所以 `"world"` 和 `" world"` 是两个不同的 token。

#### 为什么在 UTF-8 字节上，而不是 Unicode 码点上

直接以 Unicode 码点为最小单位看起来更自然，但有两个麻烦：Unicode 已有 15 万个以上的码点并且还在增加，基础词表就大得离谱，大部分码点在语料里极其罕见，对应的 embedding 几乎学不到东西；而且新字符（新 emoji）出现时词表要改。UTF-8 把每个码点编码成 1–4 个字节：

```python
for s in ["a", "é", "中", "😀"]:
    print(s, list(s.encode("utf-8")))
# a [97]   é [195, 169]   中 [228, 184, 173]   😀 [240, 159, 152, 128]
```

英文字母 1 个字节，常见汉字 3 个字节，emoji 4 个字节。基础词表固定是 256，任何文本都能表示；常见的多字节序列（比如一个汉字的 3 个字节）再由 BPE 合并成一个 token。代价是**模型可能生成不合法的字节序列**（比如只有半个汉字），所以解码时要写 `bytes.decode("utf-8", errors="replace")`：遇到残缺的字节就替换成 `�`（U+FFFD），而不是让整个程序崩溃。

#### GPT-2 和 GPT-4 的预切分正则

GPT-4 用的 `cl100k_base` 分词器依然是“正则预切分 + 字节级 BPE”，只是正则被改了三处，每一处都对应一个工程教训：

```python
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
GPT4_PAT = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
```

1. **缩写大小写不敏感**：`(?i:[sdmt]|ll|ve|re)`。GPT-2 的 `'s` 只认小写，`HOW'S` 会被切成 `HOW`、`'`、`S`，和 `how's` 的切法完全不同。
2. **数字最多 1–3 位一组**：`\p{N}{1,3}`。GPT-2 的 `\p{N}+` 把一串连续数字整体当成一个片段，BPE 对这个片段怎么合并取决于训练集里是否见过它，于是 `2024` 和 `2025` 可能被切得完全不一样。限制在 3 位以内之后，`" 2024"` 固定切成 `" "`、`"202"`、`"4"`，`" 2025"` 是 `" "`、`"202"`、`"5"`，同样的数位总是以相似的方式出现，也不会再有一整串长数字被当成一个怪 token。
3. **连续空白整体处理**：`\s*[\r\n]` 把“尾随空白 + 换行”合成一个片段，`\s+(?!\S)` 则让一段缩进空白整体成为一个片段。这本身还不足以让缩进变便宜；还需要训练 tokenizer 的语料里有足够多的代码，BPE 才会学出“4 个空格”“8 个空格”这样的 token。GPT-2 的词表在这两点上都吃了亏，一段 Python 缩进会被拆成很多个单空格 token（[第 4.4 节](#44-分词带来的现象)会量化这个差距）。

用本节的 BPE 实现，可以在同一份语料上分别训练两种预切分，并对比同样的缩进代码：

```python
# 8 个空格缩进的 "return x"（词表大小 1024，同一份语料训练）
# GPT-2 风格：['\n', ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' return', ' ', 'x']   -> 11 个 token
# GPT-4 风格：['\n', '       ', ' return', ' ', 'x']                           -> 5 个 token
```

### 4.4 分词带来的现象

分词不是无关紧要的预处理。很多 LLM 的“怪”行为直接来自分词。下面 7 种最经典：

- **数单词里的字母**：“strawberry” 可能被切成 `str`、`aw`、`berry` 三个 token，模型看到的是三个编号而不是十个字母，所以数 r 的个数很困难。拼写、倒序输出单词、反转字符串这类“字符级”任务都是同一个原因。
- **算术**：数字被切成长短不一的片段（`2024` 可能是一个 token，`2025` 是两个），模型很难学会逐位运算。较新的分词器把数字按三位一组切分（[第 4.3 节](#43-字节级-bpe-和-gpt-2-的预切分)），但进位仍然要跨 token 完成。
- **非英语更贵**：词表主要从英语语料学来，同样的意思用中文或其他语言表达，token 数可能是英语的两三倍，上下文更快用完、推理更贵。极端情况下一个汉字的 3 个字节就是 3 个 token。
- **空格敏感**：`"Hello"` 和 `" Hello"` 是不同的 token；提示词末尾多一个空格，可能让模型的续写明显变差，因为模型在训练时几乎总是看到“空格和下一个词粘在一起”的 token，单独的结尾空格是一个罕见的分布外输入。
- **Python 缩进和结构化格式的效率**：缩进空白、引号、花括号、逗号都要占 token。GPT-2 的词表里没有学到多空格 token，一段 4 空格缩进的 Python 代码里，缩进被拆成很多个单空格 token，既浪费上下文，也让模型更难学好代码；GPT-4 的分词器在含大量代码的语料上训练，缩进空白被合并成少数几个 token，写代码的效率大为改善。同样的道理也适用于数据格式：同一批记录写成 YAML 往往比 JSON 省下可观的 token，因为 JSON 里每个键都要加引号、每个值之间有逗号和花括号。
- **“幽灵词”（SolidGoldMagikarp）**：2023 年有人发现，向 GPT 系列输入 ` SolidGoldMagikarp` 这样的字符串会触发胡言乱语、拒答甚至答非所问。原因是训练 tokenizer 的语料和训练 LLM 的语料不是同一份：前者包含大量 Reddit 用户名（这个词来自一个计数论坛的用户名），频率够高，于是被合并成独立的 token；但后者经过清洗，这些词几乎没出现过。于是这个 token 的 embedding 在整个训练中**几乎从未收到梯度**，停留在随机初始化附近；输入它时，模型看到的是一个从未见过的“噪声向量”，行为不可预期。教训是：tokenizer 的训练数据最好和模型的训练数据一致，并且要检查词表里是否有从未被训练过的 token。
- **为什么大家一直想干掉 tokenizer**：以上问题都源于“先切分、再建模”这个多出来的阶段，所以研究界不断尝试直接以字节为输入的模型（如 MegaByte、Byte Latent Transformer）。但直接按字节处理，序列长度会变成原来的 3–4 倍，而注意力的计算量随长度平方增长，也就是 $$3^2$$ 到 $$4^2$$，即 9–16 倍。目前主流的 LLM 仍然保留 tokenizer，把它当作一个必要的“压缩层”。

为了把前面几点量化，下面用本节的 BPE 实现做一个小实验。在同一份混合语料（英文、中文、Python、JSON/YAML）上用 1024 的词表分别训练两个 tokenizer：一个是“GPT-2 风格”（GPT-2 的正则，且空白字符不合并，模拟没学到缩进 token 的词表），一个是“GPT-4 风格”（上面的 `GPT4_PAT`，整段空白是一个片段，数字三位一组），再在一份留出的文本上比较压缩率（每 token 平均的字节数，越高越好）：

![同一份语料上，GPT-2 风格与 GPT-4 风格预切分的压缩率对比；词表大小对压缩率的影响](/deep-learning/assets/llm-basics/tokenizer_efficiency.png)

*图：(a) 不同类型文本的压缩率（字节 / token）。英文基本持平；Python 缩进代码从约 2.0 提高到约 4.2，JSON 从约 1.5 提高到约 3.5，差距几乎全部来自空白的处理；（实验语料是程序生成的合成数据，绝对数值只用来比较两种预切分的相对差别，不代表真实 tokenizer 的数值）。(b) 随词表增大（256 个字节 + 合并次数），压缩率先快后慢地提高，GPT-4 风格始终更高。*

几个具体数字（词表 1024，留出文本）：4 空格缩进的 Python 代码 2226 字节，GPT-2 风格 1098 个 token，GPT-4 风格 535 个，**少了约一半**；同一批记录写成 JSON 是 2106（GPT-2 风格）和 881（GPT-4 风格）个 token，写成 YAML 是 699 和 643 个，**YAML 比 JSON 在 GPT-2 风格下省 67%，在 GPT-4 风格下仍省 27%**。英文散文两者都是 330 个 token，中文也几乎一样，说明预切分的差别主要体现在空白和数字上，而语言之间的成本差距来自训练语料里各语言的占比，这份合成语料没法体现这一点。

> **易错点**
>
> 1. **编码要按合并的顺序，而不是贪心地找最长的 token。** 训练时先学的合并在编码时也要先用，否则同一段文本可能得到和训练时不同的切分。
> 2. **解码要先拼字节，再整体解码 UTF-8。** 一个汉字是 3 个字节，可能被切到两个 token 里；单独解码某一个 token 会得到半个字符。
> 3. **特殊 token 不参与 BPE。** `<|endoftext|>` 这样的 token 要在预切分之前单独识别，否则用户输入里的同样字符串会被当成控制符号（详见下一节）。

### 4.5 特殊 token、模型词表扩展与 SentencePiece 的差异

#### 特殊 token：注册、切分和防注入

除了 BPE 学出来的 token，词表里还有一小批**特殊 token**：`<|endoftext|>`（文档边界）、`<|im_start|>` / `<|im_end|>`（对话轮次，见[第 8.2 节](#82-监督微调sft)）、`<|fim_prefix|>` / `<|fim_middle|>` / `<|fim_suffix|>`（代码补全的“填空”格式）等。它们有三个特点：

- **不参与 BPE 合并**：它们不是从语料统计出来的，而是人为追加在词表末尾的 id（GPT-2 的 50256 就是 `<|endoftext|>`）。
- **编码时要先按特殊 token 切分**：把文本在特殊 token 处断开，特殊 token 直接映射成它的 id，其余部分才走正则预切分和 BPE。否则 `<|endoftext|>` 会被当成 `<`、`|`、`endoftext` 之类的普通字符。
- **必须由调用方显式允许**：如果把用户输入的文本里出现的 `<|endoftext|>` 也编码成控制 id，用户就能伪造文档边界或对话轮次，这是一种 **prompt 注入**。所以 tiktoken 的 `encode` 默认遇到特殊 token 会报错，调用者要通过 `allowed_special` 明确表示“这段文本是我自己拼的模板，里面的特殊 token 是真的”；对用户输入则按普通文本编码。

```python
class RegexTokenizer:
    def register_special(self, tokens):                   # {"<|endoftext|>": 50256, ...}
        self.special = tokens
        self.inv_special = {i: t.encode() for t, i in tokens.items()}

    def encode(self, text, allowed_special="none_raise"):
        if allowed_special == "none_raise" and any(t in text for t in self.special):
            raise ValueError("文本里含有特殊 token，请显式指定 allowed_special")
        if allowed_special == "all":                       # 受信任的模板：按特殊 token 切开
            parts = re.split("(" + "|".join(map(re.escape, self.special)) + ")", text)
        else:                                              # 用户输入：整段当普通文本
            parts = [text]
        ids = []
        for part in parts:
            ids += [self.special[part]] if part in self.special else self.encode_ordinary(part)
        return ids
```

实验里的断言验证了这三点：`"hello<|endoftext|>world"` 在 `allowed_special="all"` 下，特殊 token 的 id 恰好出现 1 次；默认模式下抛出异常；按普通文本编码（`allowed_special="none"`）时不含任何特殊 id，并且解码后能还原原字符串。

#### 给预训练模型新增特殊 token：要改两处

假设要给 GPT-2 加一个 `<|im_start|>`，只改 tokenizer 是不够的，因为模型的参数形状是按旧词表大小定的。必须同时改：

1. **输入端的 embedding 矩阵 `wte`**（形状 $$[V, d]$$）：增加新的行；
2. **输出端的 `lm_head`**（形状 $$[d, V]$$）：增加对应的新列，让模型能“预测”出这个新 token。GPT-2 把这两个矩阵共享（见[第 5.3 节](#53-一个-block)的权重共享段落），所以只需扩一次；不共享的模型两处都要扩。

```python
old_V = model.wte.num_embeddings
new = torch.nn.Embedding(old_V + k, d)
new.weight.data[:old_V] = model.wte.weight.data                  # 旧行原样拷贝
torch.nn.init.normal_(new.weight.data[old_V:], std=0.02)         # 新行小随机初始化
model.wte = new                                                  # lm_head 同理（或与 wte 共享）
# 微调时可以只训练新增的 k 行：冻结旧权重，让梯度只更新新行
```

新行是从头学的，所以用一批含有新 token 的数据微调：要么整个模型一起训，要么**冻结旧权重、只训新行**（成本低，但新 token 的表达能力受限于其他层）。这也提示了“幽灵词”的另一面：一个没训练好的 token 一旦进入输入就会带来问题。

#### SentencePiece（Llama / Mistral）和 tiktoken（GPT-2 / GPT-4）

两者都是 BPE，工作的层次不同：

| | tiktoken（GPT-2 / GPT-4） | SentencePiece（Llama 2 / Mistral 等） |
|---|---|---|
| 基本单位 | 先正则预切分，再在 **UTF-8 字节**上做 BPE | 直接在 **Unicode 码点**上做 BPE，不依赖正则预切分 |
| 罕见字符 | 总能拆成字节，永远不会未登录 | 词表里没有的码点退回 `byte_fallback`：拆成 `<0x..>` 形式的字节 token |
| 空格 | 空格是普通字节，粘在后一个词开头 | 用 `▁`（U+2581）表示空格；默认 `add_dummy_prefix`，句首也加一个 `▁`，使 `"world"` 和句中的 `" world"` 切法一致 |
| 训练 | 只有编码（训练代码需自己写，如 minbpe） | 同时提供训练和推理，参数多（规范化、字符覆盖率等） |

所以 SentencePiece 的 Llama 2 分词器里，句子 `Hello world` 的开头是 `▁Hello`，而 tiktoken 是 `Hello`、` world`。SentencePiece 可配置项很多，容易因为默认值（如 dummy prefix、空白规范化）踩坑；从 Llama 3 开始，Meta 改用了基于 tiktoken 的、有 12.8 万词表的分词器。无论哪一种，上面 4.4 节讨论的现象都存在，因为它们源于“按统计频率合并”这个共同的设计。

## 5. Decoder-only Transformer

现在的 LLM 几乎都是 **decoder-only** 的 Transformer：只保留原始 Transformer 的解码器，去掉编码器和交叉注意力（见[Transformer 篇第 3.8.3 节](/deep-learning/transformer-study/#383-交叉注意力)）。本节讲它的结构，以及参数量和计算量怎样估算。完整的代码实现见下一篇 [GPT-2 从零实现](/deep-learning/gpt2-from-scratch/)。

### 5.1 从编码器-解码器到只有解码器

原始 Transformer（[Transformer 篇第 3 节](/deep-learning/transformer-study/#3-transformer-框架和流程)）为机器翻译设计：编码器读源语言句子，解码器一边看编码器的输出（交叉注意力），一边自回归地生成目标语言。

语言模型没有“源句子”，只有一条序列，所以只需要解码器，交叉注意力也随之去掉。GPT（2018）最早这样做。同年的 BERT（[Devlin et al., 2018](https://arxiv.org/abs/1810.04805)）走了另一条路：只保留编码器，不加因果掩码，训练任务是把句子里随机遮住的词猜出来（掩码语言模型，masked LM）。每个位置能同时看到左右两边的上下文，适合分类、抽取这类理解任务，但它不是按“下一个 token”建模的，不能直接用来生成文本。后来的经验是：decoder-only 结构最简单，任何任务都可以写成“给前文、续写后文”，扩展规模时最省心。

### 5.2 因果掩码

自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）里，位置 $$i$$ 对位置 $$j$$ 的注意力分数是 $$q_i^\top k_j / \sqrt{d_h}$$（$$d_h = d/h$$ 是每个头的维度）。因果掩码（见[Transformer 篇第 3.8.2 节](/deep-learning/transformer-study/#382-第一个多头注意力带-mask-的自注意力)和[GPT-2 篇第 4 节](/deep-learning/gpt2-from-scratch/#4-因果自注意力)）把 $$j > i$$ 的分数设成 $$-\infty$$，softmax 之后权重为零：

<span id="eq-4"></span>

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V,\qquad
M_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}
\tag{4}
$$

<figure class="llm-fig">
<svg viewBox="0 0 780 340" role="img" aria-label="因果掩码和 decoder-only Transformer 结构">
  <text x="150" y="16" text-anchor="middle" font-weight="600">因果掩码 M（行：查询位置 i，列：键位置 j）</text>
  <g transform="translate(40,52)">
    <g font-size="12">
      <text x="20" y="-6" class="sm" text-anchor="middle">The</text><text x="60" y="-6" class="sm" text-anchor="middle">cat</text><text x="100" y="-6" class="sm" text-anchor="middle">sat</text><text x="140" y="-6" class="sm" text-anchor="middle">on</text><text x="180" y="-6" class="sm" text-anchor="middle">the</text><text x="220" y="-6" class="sm" text-anchor="middle">mat</text>
    </g>
    <g>
      <rect x="0" y="0" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="40" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="40" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="80" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="80" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="80" y="80" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="80" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="120" y="120" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="40" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="80" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="120" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/><rect x="160" y="160" width="40" height="40" fill="#cfe0f7" stroke="#fff"/>
      <rect x="0" y="200" width="240" height="40" fill="#cfe0f7" stroke="#fff"/>
      <path d="M40 0 H240 V200 H200 V160 H160 V120 H120 V80 H80 V40 H40 Z" fill="#f2f4f7"/>
      <rect x="0" y="0" width="240" height="240" fill="none" stroke="#98a2b3"/>
      <text x="170" y="60" class="sm" text-anchor="middle">−∞（看不到未来）</text>
      <text x="60" y="190" class="sm" text-anchor="middle">0（可见）</text>
    </g>
    <g class="sm">
      <text x="-8" y="25" text-anchor="end">The</text><text x="-8" y="65" text-anchor="end">cat</text><text x="-8" y="105" text-anchor="end">sat</text><text x="-8" y="145" text-anchor="end">on</text><text x="-8" y="185" text-anchor="end">the</text><text x="-8" y="225" text-anchor="end">mat</text>
    </g>
    <text x="120" y="268" class="sm" text-anchor="middle">第 i 行的输出用来预测第 i+1 个 token</text>
  </g>
  <g transform="translate(420,20)">
    <text x="170" y="2" text-anchor="middle" font-weight="600">decoder-only Transformer（GPT-2）</text>
    <rect x="70" y="270" width="200" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="170" y="290" text-anchor="middle">token embedding + 位置 embedding</text>
    <rect x="40" y="95" width="260" height="160" rx="10" fill="none" stroke="#98a2b3" stroke-dasharray="4 3"/>
    <text x="292" y="112" class="sm" text-anchor="end">× L 层</text>
    <rect x="80" y="210" width="180" height="30" rx="6" fill="#e6eef6" stroke="#2f5d8a"/><text x="170" y="230" text-anchor="middle">LayerNorm → 因果自注意力</text>
    <rect x="80" y="160" width="180" height="30" rx="6" fill="#f8ece0" stroke="#b5651d"/><text x="170" y="180" text-anchor="middle">LayerNorm → MLP（4d）</text>
    <text x="275" y="230" font-size="16">⊕</text><text x="275" y="180" font-size="16">⊕</text>
    <text x="300" y="205" class="sm">残差</text>
    <rect x="80" y="55" width="180" height="30" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="170" y="75" text-anchor="middle">最终 LayerNorm</text>
    <rect x="80" y="12" width="180" height="30" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/><text x="170" y="32" text-anchor="middle">LM head → logits [B, T, V]</text>
    <path d="M170 270 V242 M170 210 V192 M170 160 V122 M170 105 V87 M170 55 V44" stroke="#202124" fill="none"/>
    <text x="268" y="26" class="sm">与输入嵌入</text><text x="268" y="41" class="sm">共享权重</text>
  </g>
</svg>
<figcaption>左：因果掩码让每个位置只能注意自己和之前的 token。右：GPT-2 的结构，每个 block 是“LayerNorm → 子层 → 残差相加”，重复 L 次。</figcaption>
</figure>

### 5.3 一个 block

GPT-2 的 block 是 **pre-LN**（见[GPT-2 篇第 5.2 节](/deep-learning/gpt2-from-scratch/#52-blockpre-ln-和残差流)）的：LayerNorm 放在子层之前，残差路径上不做归一化：

<span id="eq-5"></span>

$$
x \leftarrow x + \mathrm{Attn}\big(\mathrm{LN}_1(x)\big),\qquad
x \leftarrow x + \mathrm{MLP}\big(\mathrm{LN}_2(x)\big)
\tag{5}
$$

这里的 $$x$$ 是残差流，形状 $$[B, T, d]$$（不带下标，和 token $$x_t$$ 区分）。

- **注意力**：$$h$$ 个头，每头维度 $$d_h = d/h$$，带因果掩码；
- **MLP**：$$d \to 4d \to d$$，激活函数是 GELU（见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)）；
- 所有 block 之后再接一个 LayerNorm，然后是输出层（LM head）：$$z = \mathrm{LN}_f(x)\,W_E^\top$$，把隐藏向量映射成 $$V$$ 维的 logits。

**为什么是 pre-LN 而不是 post-LN。** 原始 Transformer 是 post-LN：先相加再归一化，$$x \leftarrow \mathrm{LN}\big(x + \mathrm{Attn}(x)\big)$$。两者的区别在残差路径上有没有 LayerNorm：

- **post-LN**：每个 block 的输出都要再过一次 LayerNorm，从第 1 层到第 $$L$$ 层，信号和反向传播的梯度要连续穿过 $$L$$ 个 LayerNorm。层数一多，靠近输入的层梯度很小，训练初期很不稳定，必须用学习率预热（warmup）小心地起步，否则损失会发散。
- **pre-LN**：LayerNorm 只作用在送进子层的那一支上，残差路径本身是 $$x^{(L)} = x^{(0)} + \sum_\ell f_\ell(\cdot)$$ 这样的纯加法。对 $$x^{(0)}$$ 求导时恒有一项单位矩阵，梯度可以不衰减地直达底层（残差连接的这一性质见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）。代价是残差流的数值会随层数逐渐变大，所以在所有 block 之后要补一个最终的 LayerNorm $$\mathrm{LN}_f$$。

GPT-2 起几乎所有 LLM 都用 pre-LN，因为它在几十上百层时依然好训练。

**权重共享（weight tying，见[GPT-2 篇第 6.1 节](/deep-learning/gpt2-from-scratch/#61-embedding权重共享和前向)）。** 输入的 token embedding $$W_E \in \mathbb{R}^{V \times d}$$ 和输出层用同一个矩阵：输入时按行取向量，输出时和每一行做内积打分。GPT-2 small 里它有 3860 万个参数，占总量的 31%，共享省下了这么多参数，而且效果通常不差。

### 5.4 参数量和计算量

一个 block 的参数（忽略偏置和 LayerNorm）：注意力的 $$W_Q, W_K, W_V, W_O$$ 共 $$4d^2$$，MLP 的两层共 $$8d^2$$，合计 $$12d^2$$。所以

<span id="eq-6"></span>

$$
N \approx 12\,L\,d^2,\qquad C_{\text{train}} \approx 6\,N\,D,\qquad C_{\text{forward}} \approx 2N \text{ FLOPs / token}
\tag{6}
$$

**为什么是 $$6ND$$。** 前向时每个参数参与一次乘法和一次加法，每个 token 约 $$2N$$ FLOPs；反向要对激活和权重各求一次梯度，约是前向的 2 倍，合计 $$6N$$ 每 token，乘以训练 token 数 $$D$$。这里忽略了注意力分数 $$QK^\top$$ 的计算，它和上下文长度成正比，序列不太长时占比很小。

**算一遍 GPT-2 small。** $$L = 12$$、$$d = 768$$、$$V = 50257$$、$$T_{\max} = 1024$$：

| 部分 | 参数量 |
|---|---|
| 每个 block：$$12d^2 + 13d$$（含偏置和两个 LayerNorm） | 7,087,872 |
| 12 个 block | 85,054,464 |
| token embedding $$V \times d$$（和输出层共享） | 38,597,376 |
| 位置 embedding $$T_{\max} \times d$$ | 786,432 |
| 最终 LayerNorm | 1,536 |
| **合计** | **124,439,808** |

这就是“GPT-2 124M”的来历。用 100 亿个 token 训练它，$$N$$ 取含 embedding 的总参数量，计算量约 $$6 \times 1.24\times10^8 \times 10^{10} \approx 7.5 \times 10^{18}$$ FLOPs；一张 A100 的 BF16（见[大规模训练篇第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）峰值约 $$3\times10^{14}$$ FLOPs/s，按 40% 的利用率算约 17 小时。

### 5.5 GPT 系列的规模

| 模型 | 年份 | 参数量 | 层数 $$L$$ | 维度 $$d$$ | 上下文 | 训练 token |
|---|---|---|---|---|---|---|
| GPT | 2018 | 1.17 亿 | 12 | 768 | 512 | BooksCorpus（约 7000 本书） |
| GPT-2 small | 2019 | 1.24 亿 | 12 | 768 | 1024 | WebText 40GB |
| GPT-2 XL | 2019 | 15.6 亿 | 48 | 1600 | 1024 | WebText 40GB |
| GPT-3 | 2020 | 1750 亿 | 96 | 12288 | 2048 | 3000 亿 |

GPT-2 的四个尺寸（1.24 亿、3.55 亿、7.74 亿、15.6 亿参数，精确计数见 [GPT-2 篇的背景部分](/deep-learning/gpt2-from-scratch/#12-gpt-2-是什么)）结构完全相同，只改 $$L$$、$$d$$、$$h$$。从 GPT-2 到现代的 Llama 等模型，主体结构没有变，改动集中在几个组件：[RoPE 位置编码](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)、[RMSNorm](/deep-learning/gpt2-to-llama/#4-rmsnorm)、[SwiGLU](/deep-learning/gpt2-to-llama/#6-swiglu) 激活、[分组查询注意力（GQA）](/deep-learning/gpt2-to-llama/#72-mhamqagqa)，以及更长的上下文。这几项在[从 GPT-2 到 Llama](/deep-learning/gpt2-to-llama/)里逐个讲解和实现。

## 6. 生成：解码策略

训练好的模型给出的是每一步的概率分布。怎样从分布里选出 token，对生成质量影响很大。本节介绍常用的几种解码策略。

### 6.1 自回归生成

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    for _ in range(max_new_tokens):
        logits = model(idx[:, -T_max:])[:, -1, :]          # 只要最后一个位置的预测
        logits = logits / temperature                       # 式 (7)
        if top_k is not None:                               # 只保留概率最大的 k 个
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits[logits < kth] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        if top_p is not None:                               # 只保留累计概率达到 p 的最小集合
            sp, si = probs.sort(dim=-1, descending=True)
            drop = sp.cumsum(-1) - sp > top_p               # 前面的累计已超过 p 的 token 去掉
            sp[drop] = 0
            probs = torch.zeros_like(probs).scatter(-1, si, sp)
            probs = probs / probs.sum(-1, keepdim=True)
        nxt = torch.multinomial(probs, 1)                   # 按概率采样
        idx = torch.cat([idx, nxt], dim=1)
    return idx
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1 行**：`@torch.no_grad()` 关闭自动求导，推理时不保存中间激活图，显著降低显存占用并加快速度。
- **第 4 行**：`idx[:, -T_max:]` 把输入裁到模型支持的最大上下文长度 $$T_{\max}$$ 以内（防止位置编码越界）；前向输出形状为 `[B, T, V]`，`[:, -1, :]` 只取最后一个时间步的 logits（形状 `[B, V]`），用来预测下一个 token。
- **第 5 行**：把 logits 除以温度 `temperature`（对应 [式 (7)](#eq-7)）；$$\tau < 1$$ 放大 logits 差距使分布更尖，$$\tau > 1$$ 缩小差距使分布更平。
- **第 6–8 行（Top-k 过滤）**：`torch.topk(logits, top_k).values[:, -1:]` 取出每个样本第 $$k$$ 大的 logit 值（保持 `[B, 1]` 以便广播），把所有严格小于该阈值的 logit 置为 $$-\infty$$；随后做 softmax 时它们的概率恰好变为 0。
- **第 9 行**：`F.softmax(logits, dim=-1)` 在词表维上把截断并缩放后的 logits 归一化成概率分布 `probs`。
- **第 10–15 行（Top-p / Nucleus 过滤）**：先按概率降序排列得到排序概率 `sp` 与原始下标 `si`；`sp.cumsum(-1) - sp` 计算的是**不含当前 token 在内、排在它前面的累计概率**，因此判断 `> top_p` 会保证即使第 1 个 token 的概率本身已超过 `top_p`，其前面累计为 0 也不会被删（至少保留 1 个 token）。把落出核集合的概率清零后，用 `scatter(-1, si, sp)` 按原始词表顺序写回，最后再除以剩余概率之和重新归一化。
- **第 16–17 行**：`torch.multinomial(probs, 1)` 按最终分布为每个样本采出 1 个 token（形状 `[B, 1]`），并用 `torch.cat` 拼到序列末尾作为下一步的前文。

</details>

每生成一个 token 都要把整段前文重新算一遍，大部分计算是重复的（完整实现见[GPT-2 篇第 10 节](/deep-learning/gpt2-from-scratch/#10-生成)，prefill 与 decode 两个阶段的性能差异见[高效推理篇第 1.1 节](/deep-learning/efficient-inference/#11-自回归生成的两个阶段)）。实际系统用 **KV Cache** 把前文的 K、V 存下来，每步只算新 token，原理和实现见[从 GPT-2 到 Llama 第 7.1 节](/deep-learning/gpt2-to-llama/#71-kv-cache生成时不重复计算)，显存和系统层面的优化见[高效推理篇第 3 节](/deep-learning/efficient-inference/#3-kv-cache)。

### 6.2 贪心和 beam search

- **贪心**：每步取概率最大的 token。确定、快，但容易陷入重复（“I think that I think that...”）。
- **beam search**（束搜索）：贪心每步只看眼前，可能因为第一步选了概率最大的词，错过了整体概率更高的句子。beam search 同时保留 $$k$$ 条候选序列（$$k$$ 叫束宽）。每一步把每条候选各扩展一个 token，得到 $$k \times V$$ 个新序列，按整句的对数概率之和排序，只留下最好的 $$k$$ 条；遇到结束符的候选就不再扩展。例如 $$k = 2$$ 时，第一步留下 “The” 和 “A”，第二步在 “The ...” 和 “A ...” 的所有续写里挑出总分最高的两条，可能两条都以 “A” 开头。它适合翻译、摘要这类答案比较确定的任务；用在开放式生成时，文本往往平淡、重复，因为人写的文本并不是概率最高的那一条。

### 6.3 温度

把 logits 除以温度 $$\tau$$ 再做 softmax：

<span id="eq-7"></span>

$$
p_i = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)}
\tag{7}
$$

$$\tau < 1$$ 让分布更尖锐（更保守，$$\tau \to 0$$ 就是贪心），$$\tau > 1$$ 让分布更平（更多样，也更容易胡说）。例如 logits $$(2, 1, 0)$$：$$\tau = 1$$ 时概率 $$(0.67, 0.24, 0.09)$$；$$\tau = 0.5$$ 时 $$(0.87, 0.12, 0.02)$$；$$\tau = 2$$ 时 $$(0.51, 0.31, 0.19)$$。

### 6.4 top-k 和 top-p

纯采样的问题是**长尾**：词表有几万个 token，每个都有一点点概率，加起来不小，偶尔采到一个离谱的 token，后面的文本就跑偏了。

- **top-k**：只在概率最大的 $$k$$ 个 token 里采样。缺点是 $$k$$ 固定：分布很尖时 $$k$$ 个里混进了不该选的，分布很平时又砍掉了合理的候选。
- **top-p**（nucleus sampling，[Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)）：取概率从大到小累加、刚好达到 $$p$$ 的最小集合（例如 $$p = 0.9$$），只在这个集合里采样。集合大小随分布自动变化，是目前最常用的方法，通常和温度一起用。

> **易错点**
>
> 1. **温度要在 softmax 之前作用于 logits**，而不是对概率做幂次之后忘了重新归一化。
> 2. **top-p 至少保留一个 token。** 上面代码里的 `cumsum - sp > top_p` 保证概率最大的 token 一定留下，即使它单独的概率已经超过 $$p$$。
> 3. **生成时要截断到上下文长度。** 位置 embedding 只有 $$T_{\max}$$ 个，超出后要丢掉最早的 token（`idx[:, -T_max:]`）。

## 7. Scaling law：模型和数据该多大

同样的算力，应该训练一个更大的模型，还是用更多的数据训练一个小模型？scaling law 回答的就是这个问题。

### 7.1 损失随规模按幂律下降

[Kaplan et al., 2020](https://arxiv.org/abs/2001.08361) 在很宽的范围内观察到，测试损失和参数量 $$N$$、数据量 $$D$$、计算量 $$C$$ 之间是幂律关系（在对数坐标下是直线），只要另外两个因素不成为瓶颈：

<span id="eq-8"></span>

$$
L(N) \approx \Big(\frac{N_c}{N}\Big)^{\alpha_N},\qquad
L(D) \approx \Big(\frac{D_c}{D}\Big)^{\alpha_D}
\tag{8}
$$

**幂律是什么意思。** 两边取对数，$$\log L = \alpha_N \log N_c - \alpha_N \log N$$，所以在横轴 $$\log N$$、纵轴 $$\log L$$ 的图上它是一条斜率为 $$-\alpha_N$$ 的直线。这条直线的实用价值在于**外推**：先用一批小模型（几百万到几亿参数）把直线拟合出来，就能在真正花钱训练之前，预测一个大一百倍的模型能达到多低的损失。各家实验室决定下一代模型的规模，用的就是这种方法。

**指数很小意味着什么。** Kaplan 拟合出 $$\alpha_N \approx 0.076$$、$$\alpha_D \approx 0.095$$。参数量翻一倍，损失只乘上 $$2^{-0.076} \approx 0.95$$，即下降约 5%；要让损失减半，参数量要乘 $$2^{1/0.076} \approx 9000$$ 倍。这就是 LLM 的规模一路从上亿涨到上千亿的原因：持续的进步需要成数量级的投入。

另一方面，模型的形状（层数和宽度的比例、头数）在很大范围内影响不大，主要看总参数量。

### 7.2 Chinchilla：算力最优的配比

**问题是什么。** 训练算力由 [式 (6)](#eq-6) 决定：$$C \approx 6ND$$。算力预算 $$C$$ 固定时，$$N$$ 和 $$D$$ 此消彼长：模型大一倍，能喂的数据就少一半。模型太小，学不下那么多知识；数据太少，大模型又没被充分训练。两头之间有一个损失最低的配比。

Kaplan 的结论建议“算力增加时主要加大模型”，于是有了 GPT-3（1750 亿参数、3000 亿 token）和 DeepMind 的 Gopher（2800 亿参数、3000 亿 token）这样“大模型、少数据”的配置。Chinchilla [[4]](#ref-4) 重新做了更仔细的实验，其中最直观的一种叫 **IsoFLOP**（等算力）分析：固定若干个算力预算，在每个预算下训练一系列不同大小的模型（模型越大，token 越少），画出最终损失随 $$N$$ 变化的曲线。每条曲线都是 U 形，谷底就是这个预算下的最优 $$N_{\text{opt}}$$。把各个预算的谷底连起来，得到：

$$
N_{\text{opt}} \propto C^{0.5},\qquad D_{\text{opt}} \propto C^{0.5},\qquad D_{\text{opt}} \approx 20\,N_{\text{opt}}
$$

<details class="callout" markdown="1">
<summary markdown="span">推导：从 Chinchilla 损失公式 $$L(N, D) = E + A/N^\alpha + B/D^\beta$$ 推出最优配比 $$N_{\text{opt}} \propto C^a,\ D_{\text{opt}} \propto C^b$$</summary>

Chinchilla [[4]](#ref-4) 用如下参数化形式同时建模参数量 $$N$$ 和数据量 $$D$$ 对最终损失的贡献：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta},
$$

其中 $$E$$ 是自然语言的不可约熵下界，$$A/N^\alpha$$ 与 $$B/D^\beta$$ 分别刻画模型容量有限与训练 token 有限带来的超额损失（$$A, B, \alpha, \beta > 0$$）。在固定训练算力预算 $$C = 6ND$$（[式 (6)](#eq-6)）的约束下最小化 $$L(N, D)$$，构造拉格朗日函数：

$$
\mathcal{J}(N, D, \lambda) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} + \lambda\,(6ND - C).
$$

分别对 $$N$$ 和 $$D$$ 求偏导并令其为 0：

$$
\begin{aligned}
\frac{\partial \mathcal{J}}{\partial N} &= -\alpha A N^{-\alpha - 1} + 6\lambda D = 0
\implies 6\lambda ND = \alpha A N^{-\alpha}, \\
\frac{\partial \mathcal{J}}{\partial D} &= -\beta B D^{-\beta - 1} + 6\lambda N = 0
\implies 6\lambda ND = \beta B D^{-\beta}.
\end{aligned}
$$

两式左边同为 $$6\lambda ND = \lambda C$$，说明最优点处“加大模型”与“增加数据”的边际收益必须相等：

$$
\alpha A N^{-\alpha} = \beta B D^{-\beta}
\implies D = \left(\frac{\beta B}{\alpha A}\right)^{1/\beta} N^{\alpha / \beta}.
$$

把上式代回算力约束 $$6ND = C$$，整理即得最优模型规模与最优数据规模关于算力 $$C$$ 的幂律关系：

$$
\begin{aligned}
6\left(\frac{\beta B}{\alpha A}\right)^{1/\beta} N^{1 + \alpha/\beta} = C
&\implies N_{\text{opt}}(C) = G\left(\frac{C}{6}\right)^a, \qquad a = \frac{\beta}{\alpha + \beta}, \\
D_{\text{opt}}(C) = \frac{C}{6\,N_{\text{opt}}(C)}
&\implies D_{\text{opt}}(C) = G^{-1}\left(\frac{C}{6}\right)^b, \qquad b = \frac{\alpha}{\alpha + \beta},
\end{aligned}
$$

其中常数 $$G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$$，且恒有 $$a + b = 1$$。Chinchilla 论文的参数拟合得到 $$\alpha \approx 0.34$$、$$\beta \approx 0.28$$（结合 IsoFLOP 等多种方法综合估计 $$a \approx 0.50,\ b \approx 0.50$$）：因为 $$\alpha$$ 与 $$\beta$$ 十分接近，所以 $$a = \frac{\beta}{\alpha+\beta} \approx 0.45\text{–}0.50$$、$$b = \frac{\alpha}{\alpha+\beta} \approx 0.50\text{–}0.55$$，由此得出核心结论——算力翻倍时 $$N$$ 和 $$D$$ 应近乎**同比例**扩大，且最优比例约 $$D_{\text{opt}} \approx 20\,N_{\text{opt}}$$。

</details>

即参数量和数据量应该**同比例**增长，**每个参数约 20 个训练 token**。Kaplan 的结论偏向大模型，一个主要原因是他们对所有模型用了同样长度的学习率调度，小模型在数据较多时没有被训练到最好。按 Chinchilla 配比训练的 Chinchilla 模型（700 亿参数、1.4 万亿 token）用和 Gopher 相同的算力，效果全面超过后者。

**例子。** GPT-2 small（总参数 1.24 亿）的算力最优数据量约 $$20 \times 1.24 \times 10^8 \approx 25$$ 亿 token。build-nanogpt 用 100 亿 token 训练它，超出了这个配比，但能得到更好的小模型。

### 7.3 推理成本改变了配比

“算力最优”只考虑训练成本。模型上线后要服务大量请求，推理成本和参数量成正比，于是更划算的做法是**训练一个更小的模型，喂远多于 20 倍的数据**。例如 Llama 3 8B 训练了约 15 万亿 token，是“每参数 20 个”的近 100 倍。损失仍在下降，只是下降得慢。

## 8. 从预训练模型到对话助手

预训练得到的模型（base model）只会续写文本：问它一个问题，它可能接着写出更多问题，而不是回答。本节介绍怎样把它变成一个能听懂指令、回答有用且安全的助手。

### 8.1 上下文学习

GPT-3 [[2]](#ref-2) 发现，足够大的 base model 不用更新参数，只要在输入里给几个例子，就能完成新任务：

```
英译中：
sea otter => 海獭
cheese => 奶酪
peppermint =>
```

这叫**上下文学习**（in-context learning）。提示里给 $$k$$ 个例子叫 $$k$$-shot：不给例子、只写任务描述是 zero-shot，给一个是 one-shot，给几个是 few-shot。这里的“学习”不改变任何参数，只是模型在读到前面几行之后，下一个 token 的条件分布发生了变化。

**为什么会出现。** 预训练的目标只是预测下一个 token，但网页上本来就有大量“格式重复的列表”：词典、习题和答案、问答页面。要把这类文本预测好，模型必须从前几行看出规律，再套用到下一行。模型越大，这种能力越强：GPT-3 论文里，小模型加例子几乎没有提升，1750 亿参数的模型提升明显。

**在整个流程里的位置。** 上下文学习说明预训练已经学到了大量任务，只需要合适的提示把它“唤出来”。但写提示很费事，模型也不一定照做；而且 base model 只会续写，直接提问时它可能接着编更多问题。后训练（SFT、RLHF）就是为了让模型不靠精心设计的例子，也能直接听懂指令。

### 8.2 监督微调（SFT）

SFT 和 DPO 的完整实现（对话模板、只在回答上算损失、DPO 的推导和训练）见[后训练实战：SFT 和 DPO](/deep-learning/sft-dpo/#5-sft)，本节只介绍思路。

收集“指令 → 好的回答”的示范数据（通常几万到几十万条，由人写或由更强的模型生成），用和预训练**完全相同的**下一个 token 损失继续训练。区别只有两点：

- 数据是[对话格式](/deep-learning/sft-dpo/#4-对话格式)，用特殊 token 标出谁在说话，例如 `<|user|> ... <|assistant|> ...`；
- **[只在回答部分计算损失](/deep-learning/sft-dpo/#51-只在回答上算损失)**，提示部分的 token 不算损失（它们是给定的，不需要学会生成）。

SFT 之后，模型就学会了“看到用户的问题，就以助手的身份回答”。

### 8.3 RLHF：用人的偏好继续优化

SFT 只能模仿示范，而“语气更得体”“不编造事实”这类差异很难写成示范；人却很容易比较两个回答哪个更好。RLHF（reinforcement learning from human feedback，基于人类反馈的强化学习）利用的就是这种比较信号。用强化学习的语言说，语言模型就是**策略** $$\pi_\theta$$：状态是提示 $$x$$ 加已生成的前文，动作是下一个 token，一个完整的回答 $$y$$ 写完后得到一个奖励 $$r(x, y)$$。InstructGPT [[5]](#ref-5) 的 RLHF 分两步：

| 步骤 | 做什么 | 公式 | 详细讲解 |
|---|---|---|---|
| 1. 奖励模型 | 人对同一提示的两个回答标出更好的 $$y_w$$ 和更差的 $$y_l$$；奖励模型 $$r_\phi$$ 从 SFT 模型初始化，输出层换成一个标量，用 Bradley–Terry 损失训练 | [式 (9)](#eq-9) | [SFT 和 DPO 篇第 7.1 节](/deep-learning/sft-dpo/#71-rlhf-的目标) |
| 2. 强化学习 | 用 PPO 最大化奖励，同时用 KL 惩罚防止策略离 SFT 模型 $$\pi_{\text{ref}}$$ 太远 | [式 (10)](#eq-10) | [GRPO 篇第 3 节](/deep-learning/grpo/#3-策略梯度)、[第 4 节](/deep-learning/grpo/#4-ppo) |

<span id="eq-9"></span>

$$
\mathcal{L}_{\text{RM}} = -\log\sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big),\qquad \sigma(z) = \frac{1}{1 + e^{-z}}
\tag{9}
$$

<span id="eq-10"></span>

$$
\max_\theta\ \mathbb{E}_{x,\ y \sim \pi_\theta}\big[r_\phi(x, y)\big] - \beta\,\mathrm{KL}\big(\pi_\theta(\cdot \mid x)\,\Vert\,\pi_{\text{ref}}(\cdot \mid x)\big)
\tag{10}
$$

- **奖励模型**只学两个回答的分数之差：人只需比较、不必给绝对分数，奖励整体平移也不影响结果。
- **PPO（见[GRPO 篇第 4 节](/deep-learning/grpo/#4-ppo)）**：奖励对参数不可导，所以用策略梯度**（见[GRPO 篇第 3 节](/deep-learning/grpo/#3-策略梯度)）**，提高得分高于基线的回答的概率、降低低于基线的。基线由一个价值网络估计（来自 actor-critic 方法）；PPO 自己的贡献是**裁剪**，限制每次更新时策略变化的幅度。
- **KL 项**（KL 散度见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）：奖励模型只在训练数据附近可靠，没有约束时策略会钻它的漏洞（如回答越写越长），这叫 **reward hacking**（奖励投机）。

InstructGPT 的结果是：13 亿参数的 RLHF 模型，人类评估更喜欢它的回答，而不是 1750 亿参数的 GPT-3。

### 8.4 DPO：不训练奖励模型

RLHF 要同时维护策略、参考模型（见[SFT 和 DPO 篇第 7.5 节](/deep-learning/sft-dpo/#75-β-和参考模型)）、奖励模型和价值网络，PPO 也不太稳定。DPO（[Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)）证明了 [式 (10)](#eq-10) 的最优策略有闭式解，于是奖励可以写成策略的函数；代回 [式 (9)](#eq-9) 后，奖励模型和强化学习都消失了，只剩一个直接在偏好对（见[SFT 和 DPO 篇第 6.2 节](/deep-learning/sft-dpo/#62-偏好从哪来)）上训练的损失：

<span id="eq-11"></span>

$$
\mathcal{L}_{\text{DPO}} = -\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta\log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
\tag{11}
$$

形式上和 [式 (9)](#eq-9) 一样，只是“奖励”换成了策略和参考模型的对数概率比；训练只需要两个模型的前向，像监督学习一样简单。推导、梯度的含义和从零实现见 [SFT 和 DPO 篇第 7 节](/deep-learning/sft-dpo/#7-dpo-的推导)。

### 8.5 小结

| 阶段 | 数据 | 损失 | 得到什么 |
|---|---|---|---|
| 预训练 | 数万亿 token 的网页、书、代码 | 下一个 token 的交叉熵 | 会续写、有知识的 base model |
| SFT | 几万到几十万条示范对话 | 同上，只算回答部分 | 会按对话格式回答 |
| RLHF / DPO | 人（或模型）标注的偏好对 | 奖励模型 + PPO，或 DPO | 回答更有用、更符合人的偏好、更安全 |

几乎全部的计算量和知识都来自预训练，后训练改变的是“行为方式”。近年来的推理模型还在后训练里加入了针对数学、代码等可验证任务的强化学习，让模型学会先写出较长的思考过程再回答（见 [GRPO 篇第 5 节](/deep-learning/grpo/#5-grpo)）。

## 9. 实验：Tiny Shakespeare 上的分词和 n-gram 语言模型

数据是 Tiny Shakespeare（莎士比亚剧本，111.5 万个字符），前 90% 训练，后 10% 验证。分词器是本文第 4 节的字节级 BPE（GPT-2 的正则预切分），在训练集上学到 4096 个 token；更小的词表取合并列表的前缀。用 1024 的词表分词后，训练集是 411,158 个 token，验证集是 49,416 个 token（[GPT-2 篇第 12 节](/deep-learning/gpt2-from-scratch/#12-实验在-tiny-shakespeare-上训练小-gpt)用的就是这一份分词）。全部实验在 CPU 上约 1 分钟。

![BPE 词表大小与序列长度；n-gram 语言模型的训练和验证损失](/deep-learning/assets/llm-basics/bpe_ngram.png)

### 9.1 BPE

| 词表大小 | 256（纯字节） | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| 每字符的 token 数 | 1.00 | 0.53 | 0.44 | 0.39 | 0.35 |

- **前 256 次合并就把序列缩短了近一半**，之后收益递减：每次合并只省掉一个越来越罕见的组合。
- 第 4.4 节的[分词效率图](#44-分词带来的现象)用另一份合成语料比较了两种预切分的压缩率；本节的真实语料上则看到，最先学到的合并是英文里最常见的字母组合。
- **最早学到的合并**依次是 ` t`、`he`、` a`、`ou`、` s`、` m`、`in`、` w`、`re`、`ha`，第 11 次就是 ` the`。预切分让空格和后面的词粘在一起，所以很多 token 以空格开头。
- 用 1024 的词表切 “ROMEO:\nBut, soft! what light through yonder window breaks?”：`ROMEO` 是一个 token（剧本里反复出现的人名），` what` 也是，而 ` yonder` 被切成 ` y`、`ond`、`er`，` breaks` 被切成 ` bre`、`ak`、`s`。常见词完整，罕见词拆开，这正是 BPE 的设计目标。

### 9.2 n-gram 语言模型

用前 $$n-1$$ 个 token 的出现次数估计下一个 token 的概率（加 0.01 平滑），损失换算成每字符比特数（[式 (3)](#eq-3)），所以字节级和 BPE 可以直接比较。

| $$n$$ | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 字节级，训练 | 4.77 | 3.54 | 2.75 | 2.18 | 1.88 | 1.74 |
| 字节级，验证 | 4.83 | 3.59 | 2.99 | **2.65** | 2.73 | 3.28 |
| BPE-1024，训练 | 3.40 | 2.14 | 1.45 | 1.33 | 1.32 | 1.34 |
| BPE-1024，验证 | 3.65 | **2.63** | 2.84 | 3.44 | 3.85 | 4.07 |

1. **上下文越长，训练损失越低，但验证损失先降后升。** 字节级在 $$n = 4$$（看前 3 个字符）时验证最好，BPE 在 $$n = 2$$（看前 1 个 token）时最好。再长的上下文组合在训练集里大多只出现过一两次，模型只是在背训练集，遇到新组合就只能靠平滑猜。这就是 n-gram 的根本限制：**它不能在相似的上下文之间共享统计**。（[第 3.2 节](#32-训练目标交叉熵和困惑度)说过，计数查表和“one-hot + softmax + 交叉熵”的单层网络是同一个模型；这里表格行数随 $$n$$ 指数增长，每一行又只靠自己的几次计数估计，所以必须换成参数共享的神经网络。）
2. **BPE 让同样的 $$n$$ 覆盖更长的文本**：一个 BPE token 平均约 2.3 个字符，所以 BPE 的 2-gram 已经和字节级的 4-gram 差不多好。但 BPE 的组合数也多得多，过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）来得更早。
3. **最好的 n-gram 是约 2.6 bpc。** [GPT-2 从零实现第 12 节](/deep-learning/gpt2-from-scratch/#12-实验在-tiny-shakespeare-上训练小-gpt)用一个 290 万参数的小 GPT 在同样的数据上训练，验证集降到 2.20 bpc：神经网络把“见过的上下文”推广到“相似的上下文”，这正是 n-gram 做不到的。

### 9.3 采样

用 BPE 4-gram 模型（遇到没见过的上下文退回 2-gram）从 “ROMEO:\n” 开始生成 60 个 token：

| 设置 | 生成的文本（开头） |
|---|---|
| $$\tau = 0.3$$ | Nay, but hear me. / DUKE VINCENTIO: / These eyes, that now are dimm'd like a portly gentleman! |
| $$\tau = 1.0$$ | So prosperous days! / Utter your gravity, / In hand and hope of life and victors wear at the |
| $$\tau = 1.5$$ | There let him sink, and be misery itself forswear this again. / Fetch hither Richard? |
| $$\tau = 1.0$$，top-p 0.8 | Following him a breathing nature's tears: a bride! / Thy father was, and I'll find such a man, |

每一段在局部都像莎士比亚，但整体不连贯；生成文本里最长的、和训练集逐字相同的片段有 27–33 个字符，说明 4-gram 很大程度上是在拼接训练集的片段。这里温度的效果不明显，因为 4-gram 的条件分布本身已经很稀疏（大多数上下文只有一两个后续），温度改变不了只有一个候选的分布。在神经网络语言模型上，温度和 top-p 的作用会清楚得多。

## 10. 总结

| 环节 | 做什么 | 关键公式或数字 |
|---|---|---|
| 目标 | 预测下一个 token | $$p(x_{1:T}) = \prod_t p(x_t \mid x_{<t})$$；损失 = 交叉熵，初始约 $$\ln V$$ |
| 分词 | 字节级 BPE，反复合并最频繁的相邻对；GPT-4 预切分：数字 1–3 位一组、空白整段 | GPT-2：256 + 50000 + 1 = 50257；特殊 token 要显式允许 |
| 结构 | decoder-only Transformer：因果掩码、pre-LN、权重共享 | $$N \approx 12Ld^2$$；GPT-2 small 1.24 亿 |
| 训练 | 输入、目标错开一位，一次前向算所有位置 | $$C \approx 6ND$$ |
| 生成 | 自回归采样，温度 + top-p；KV Cache 加速 | $$p_i \propto \exp(z_i/\tau)$$ |
| 规模 | 损失随规模按幂律下降 | 算力最优约每参数 20 个 token |
| 后训练 | SFT → RLHF（奖励模型 + PPO）或 DPO | 只算回答部分的损失；KL 约束 |

## 11. 自检

1. 为什么任何序列分布都可以写成“下一个 token”条件概率的乘积？语言模型的设计决定的是哪一部分？
2. 语言模型的训练损失和分类网络的交叉熵有什么关系？一个刚初始化的 GPT-2 损失应该是多少？
3. 为什么比较不同分词器的模型时要用每字符比特数，而不是每 token 的损失？
4. Transformer 为什么一次前向就能算出整条序列所有位置的损失？输入和目标是怎样对应的？
5. 什么是 teacher forcing？它带来的训练和生成之间的不一致是什么？
6. BPE 训练的每一步做什么？编码新文本时，合并的顺序为什么重要？
7. GPT-2 为什么用字节级 BPE？为什么要先用正则预切分？
8. 举出至少四个由分词造成的 LLM 行为问题。为什么 GPT-2 写 Python 缩进很浪费 token？SolidGoldMagikarp 是怎么回事？
9. pre-LN 和 post-LN 有什么区别？现代 LLM 为什么都用 pre-LN？
10. 推导一个 block 约 $$12d^2$$ 个参数，以及训练计算量约 $$6ND$$。
11. 温度、top-k、top-p 分别怎样改变采样分布？top-p 比 top-k 好在哪里？
12. 参数量翻一倍，Kaplan scaling law 预测损失大约下降多少？为什么说幂律的价值在于外推？
13. Chinchilla 的结论是什么？为什么实际的模型经常用远多于“每参数 20 个 token”的数据？
14. SFT 和预训练的损失有什么异同？RLHF 里的 KL 项起什么作用？DPO 省掉了什么？
15. RLHF 的两步分别训练什么？奖励模型为什么只学两个回答的分数之差？PPO 相对普通的策略梯度多了什么？
16. 为什么现代分词器在 UTF-8 字节而不是 Unicode 码点上做 BPE？GPT-4 的预切分正则相对 GPT-2 有哪三处改进？
17. 为什么特殊 token 要在预切分之前处理，并且要由调用者显式允许？给预训练模型新增一个特殊 token，要改哪两处？SentencePiece 和 tiktoken 的底层差异是什么？
18. 计数查表的 bigram 和单层神经网络是什么关系？平滑和 L2 正则怎样对应？上下文变长时为什么必须换成神经网络？

<details markdown="1">
<summary>参考答案</summary>

1. 概率的链式法则对任意联合分布都成立，没有近似。模型只决定每个条件概率 $$p(x_t \mid x_{<t})$$ 怎样从前文计算。
2. 每个位置是一个 $$V$$ 类分类，正确类别是真实的下一个 token，损失就是这些交叉熵的平均。初始化时输出接近均匀分布，损失约 $$\ln 50257 \approx 10.8$$。
3. 不同分词器的 token 长度不同：token 越长，每个 token 包含的信息越多，每 token 的损失自然越大。按字符归一化之后衡量的是“压缩同一段文本需要多少比特”，可以直接比较。
4. 因果掩码保证位置 $$t$$ 只依赖 $$x_{\le t}$$，所以每个位置的输出都是一个合法的“给定前文的预测”，彼此不泄露答案。输入是 `idx[:, :-1]`，目标是 `idx[:, 1:]`，位置 $$t$$ 的输出预测 $$x_{t+1}$$。
5. 训练时，预测每个位置所用的前文都是训练文本里的真实 token，而不是模型自己生成的 token。生成时前文来自模型自己，前面一步出错，后面面对的就是训练时没见过的前文，错误可能累积（exposure bias）。
6. 统计所有相邻对的出现次数，把最频繁的一对合并成新 token 并记下规则。编码时要按学到的顺序应用合并，否则得到的切分和训练时不一致，同一段文本会被编成模型没见过的 token 序列。
7. 字节级保证任何文本都能表示，没有未登录词，基础词表只有 256。预切分让合并不跨越词、数字和标点的边界，避免学出 `dog.`、`dog!` 这样的冗余 token。
8. 数单词中的字母（模型看到的是子词编号，不是字母）；算术（数字被切成长短不一的片段）；非英语的 token 数更多；提示末尾的空格改变切分；缩进和 JSON 的符号占很多 token；幽灵词（词在 tokenizer 语料里频繁、在模型语料里几乎没有，embedding 没被训练）。GPT-2 的词表没学到多空格 token，缩进被拆成很多单空格 token。
9. pre-LN 把 LayerNorm 放在子层之前，残差路径是纯粹的恒等映射；post-LN 在残差相加之后归一化。pre-LN 的梯度可以沿恒等路径直接传到底层，深层网络训练更稳定，对学习率预热（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）的依赖更小。
10. 注意力有 $$W_Q, W_K, W_V, W_O$$ 四个 $$d \times d$$ 矩阵，共 $$4d^2$$；MLP 有 $$d \times 4d$$ 和 $$4d \times d$$ 两个矩阵，共 $$8d^2$$。前向每个参数每 token 一次乘加，即 $$2N$$ FLOPs；反向对激活和权重各求一次梯度，约 $$4N$$；合计 $$6N$$ 每 token，乘以 $$D$$。
11. 温度缩放 logits，控制分布的尖锐程度；top-k 只保留概率最大的 $$k$$ 个；top-p 保留累计概率达到 $$p$$ 的最小集合。top-p 的候选数随分布自适应：分布尖时只留很少几个，分布平时保留更多。
12. 损失乘以 $$2^{-0.076} \approx 0.95$$，约下降 5%。在对数坐标下幂律是一条直线，用一批小模型拟合出直线，就能在训练大模型之前预测它的损失，从而决定投入多大规模。
13. 给定算力时，参数量和数据量应同比例增长，大约每参数 20 个 token。这只最小化了训练成本；模型上线后的推理成本和参数量成正比，所以训练一个更小但数据更多的模型，总成本更低。
14. 损失形式相同，都是下一个 token 的交叉熵；SFT 用对话格式的示范数据，只在回答部分算损失。KL 项让策略不要离 SFT 模型太远，防止利用奖励模型的漏洞、生成退化的文本。DPO 省掉了单独的奖励模型和 PPO 的强化学习循环，直接在偏好对上做监督式训练。
15. 先用偏好对和 Bradley–Terry 损失训练奖励模型，再把语言模型当作策略，用 PPO 最大化奖励并加 KL 约束。人更擅长比较两个回答而不是给绝对分数，不同标注者的绝对分数也难统一；只用分数之差，奖励整体平移不影响结果。价值网络作为基线来自 actor-critic 方法，PPO 自己的贡献是裁剪：限制每次更新时策略变化的幅度。
16. Unicode 有 15 万以上码点且在增长，基础词表太大、稀有码点学不好；UTF-8 字节只有 256 种，任何文本都能表示，解码用 `errors="replace"` 处理残缺字节。三处改进：缩写大小写不敏感；数字最多三位一组；空白整段处理（配合含代码的语料学出多空格 token）。
17. 特殊 token 不是统计出来的，要先按它们切分再编码；若用户输入里的同样字符串也被编成控制 id，就是 prompt 注入，所以默认按普通文本，由 `allowed_special` 显式放行。新增 token 要扩 `wte` 的行和 `lm_head` 的列（共享权重时只扩一次），新行需要微调训练。SentencePiece 直接在码点上做 BPE，带 `byte_fallback`，用 `▁` 表示空格并默认加 dummy prefix；tiktoken 先正则预切分，再在 UTF-8 字节上做 BPE。
18. one-hot 乘权重矩阵就是查表，softmax + 交叉熵的最优解就是归一化的计数表；L2 正则把 logits 拉向 0，即向均匀分布收缩，作用和加 $$k$$ 平滑相同。上下文变长时表的行数按 $$V^{n-1}$$ 增长且大多数组合没见过，网络用 embedding 共享参数。

</details>

## 12. 要点回顾

- 语言模型就是**预测下一个 token**：链式法则把序列概率拆成条件概率的乘积，训练损失是每个位置的交叉熵，初始值约 $$\ln V$$；计数查表的 bigram 等价于 one-hot + softmax 的单层网络，平滑对应向均匀分布收缩的正则。
- **分词**：现代 LLM 用字节级 BPE，反复合并最频繁的相邻对；GPT-2 词表 50257，先用正则预切分。很多“怪”行为（数字母、算术、多语言成本、缩进和 JSON 的开销、幽灵词）来自分词；UTF-8 字节解决未登录问题，GPT-4 的正则（缩写不区分大小写、数字三位一组、空白整段）进一步提高效率；特殊 token 要显式允许以防注入，扩词表要同时改 `wte` 和 `lm_head`；SentencePiece 在码点上做 BPE，用 `▁` 表示空格。
- **结构**：decoder-only Transformer，因果掩码、pre-LN、MLP 宽 $$4d$$、输入输出权重共享；参数量约 $$12Ld^2$$，GPT-2 small 是 124,439,808 个。
- **训练**：输入和目标错开一位，一次前向算所有位置；训练计算量约 $$6ND$$。
- **生成**：自回归采样；温度控制尖锐程度，top-p 截掉长尾；KV Cache 避免重复计算。
- **规模**：损失随参数、数据、计算按幂律下降；Chinchilla 的算力最优配比约每参数 20 个 token，考虑推理成本时用更多数据训练更小的模型。
- **后训练**：SFT 教会对话格式，RLHF（奖励模型 + PPO + KL 约束）或 DPO 让回答更符合人的偏好。
- **n-gram 实验**：上下文一长就过拟合，因为它不能在相似上下文之间共享统计，这正是神经网络语言模型要解决的问题。
