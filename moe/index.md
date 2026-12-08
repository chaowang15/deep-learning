---
date: 2026-11-29 17:38:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [MoE, Transformer, LLM]
keywords: >-
  mixture of experts, MoE, sparse MoE, sparsely-gated MoE, conditional computation, router, gating network, top-k routing, top-1, top-2, Switch Transformer, GShard, ST-MoE, Mixtral 8x7B, DeepSeekMoE, DeepSeek-V3, fine-grained experts, shared experts, load balancing, auxiliary loss, router collapse, capacity factor, token dropping, router z-loss, auxiliary-loss-free load balancing, expert bias, total parameters, active parameters, expert parallelism, all-to-all, SwiGLU, Llama, Tiny Shakespeare, PyTorch.
summary: >-
  MoE（混合专家）把 Transformer 里的一个 FFN 换成很多个并列的 FFN（专家），每个 token 由一个小的路由网络挑出其中几个来算。参数量可以成倍增加，每个 token 的计算量却几乎不变，Mixtral、DeepSeek-V3、Qwen3 都是这种结构。本文讲清路由和 top-k 门控、负载均衡（辅助损失、容量因子、z-loss、DeepSeek-V3 的无辅助损失偏置）、DeepSeekMoE 的细粒度专家和共享专家，从零实现一个 MoE 层并放进小 Llama，在 Tiny Shakespeare 上和稠密模型对比，并做负载均衡的消融。
layout: note
title: "混合专家模型 MoE"
description: "Mixture of Experts for LLMs from scratch: router and top-k gating, total vs active parameters, load balancing (Switch auxiliary loss, capacity factor, router z-loss, DeepSeek-V3 auxiliary-loss-free bias), DeepSeekMoE fine-grained and shared experts, a sorted-dispatch PyTorch implementation inside a small Llama, and experiments on Tiny Shakespeare comparing dense and MoE models and load-balancing strategies."
---

<style>
.lm-fig{margin:1.4em 0}
.lm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.lm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.lm-fig svg .sm{font-size:11px;fill:#667085}
.lm-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.lm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 混合专家模型 MoE

[从 GPT-2 到 Llama](/deep-learning/gpt2-to-llama/) 讲的是**稠密**（dense）模型：每个 token 经过每一层时，都要用到这一层的全部参数。模型越大越强（[LLM 基础第 7 节](/deep-learning/llm-basics/#7-scaling-law模型和数据该多大)的 scaling law），但参数量翻倍，每个 token 的计算量也跟着翻倍。**混合专家模型**（mixture of experts，MoE）打破了这种绑定：把每层的 FFN 换成很多个并列的 FFN，称为**专家**（expert），每个 token 只由一个小的**路由网络**（router）挑出其中几个来算。

| 模型 | 总参数 | 每个 token 激活的参数 | 专家数（每层） | 每个 token 用几个 |
|---|---|---|---|---|
| Llama 3 8B（稠密） | 80 亿 | 80 亿 | — | — |
| Mixtral 8x7B [[4]](#ref-4) | 467 亿 | 129 亿 | 8 | 2 |
| DeepSeek-V3 [[7]](#ref-7) | 6710 亿 | 370 亿 | 256 + 1 个共享 | 8 + 1 |

Mixtral 的参数是 Llama 3 8B 的近 6 倍，每个 token 的计算量却只有它的 1.6 倍左右。今天的大型开源 LLM（DeepSeek-V3、Qwen3、Llama 4 等）大多是 MoE。

本文先讲 MoE 层的结构：路由怎样给每个专家打分、top-k 门控怎样挑专家、总参数和激活参数怎样计算；再讲 MoE 训练中最核心的问题，**负载均衡**：不加约束时路由会把 token 都送给少数几个专家。然后介绍 DeepSeekMoE 的细粒度专家和共享专家。代码部分从零实现一个 MoE 层，放进 [从 GPT-2 到 Llama](/deep-learning/gpt2-to-llama/) 的小 Llama 里，在 Tiny Shakespeare 上和稠密模型对比，并比较三种负载均衡方式。全部实验在 CPU 上约 50 分钟。

## 参考资料

本文主要参考 Switch Transformer [[2]](#ref-2)、Mixtral [[4]](#ref-4) 和 DeepSeekMoE [[5]](#ref-5)，Hugging Face 的博客 [[8]](#ref-8) 是很好的综述；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 现代 MoE 的起点**：Noam Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. ICLR 2017. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)。在 LSTM 之间插入有上千个专家的 MoE 层，提出带噪声的 top-k 门控和负载均衡损失。
- <a id="ref-2"></a>**[2] 主论文（负载均衡）**：William Fedus, Barret Zoph, Noam Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR 2022. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)。每个 token 只用 1 个专家（top-1），给出今天最常用的辅助损失和容量因子。
- <a id="ref-3"></a>**[3] 训练稳定性**：Barret Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models*. 2022. [arXiv:2202.08906](https://arxiv.org/abs/2202.08906)。提出 router z-loss，系统讨论 MoE 的训练不稳定和微调问题。
- <a id="ref-4"></a>**[4] 主论文（结构）**：Albert Q. Jiang et al. *Mixtral of Experts*. 2024. [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)。Llama 式结构，每层 8 个 SwiGLU 专家，每个 token 用 2 个。
- <a id="ref-5"></a>**[5] 主论文（细粒度和共享专家）**：Damai Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. 2024. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)。
- <a id="ref-6"></a>**[6] 无辅助损失的负载均衡**：Lean Wang et al. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*. 2024. [arXiv:2408.15664](https://arxiv.org/abs/2408.15664)。
- <a id="ref-7"></a>**[7] 大规模应用**：DeepSeek-AI. *DeepSeek-V3 Technical Report*. 2024. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)。第 2.1.2 节是 MoE 部分：sigmoid 打分、无辅助损失的偏置、序列级的辅助损失。
- <a id="ref-8"></a>**[8] 写得很清楚的博客**：Hugging Face. *Mixture of Experts Explained*. 2023. [huggingface.co/blog/moe](https://huggingface.co/blog/moe)。
- <a id="ref-9"></a>**[9] dropless 的实现**：Trevor Gale et al. *MegaBlocks: Efficient Sparse Training with Mixture-of-Experts*. MLSys 2023. [arXiv:2211.15841](https://arxiv.org/abs/2211.15841)。把专家计算写成块稀疏矩阵乘法，每个专家处理不定数量的 token，不需要容量和丢弃。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 参数多和计算少可以兼得；稀疏激活带来的新问题 |
| 2 | 符号约定 | 公式符号和代码变量对照 |
| 3 | MoE 层 | 专家、路由和 top-k 门控；总参数和激活参数；一个 token 的路由 |
| 4 | 负载均衡 | 路由坍塌；辅助损失、容量因子、z-loss、无辅助损失的偏置 |
| 5 | 细粒度专家和共享专家 | DeepSeekMoE 的两处改动：组合更多，公共知识不重复学 |
| 6 | 实现 | 最小例子；按专家排序、分组计算、`index_add_` 合并；放进小 Llama |
| 7 | 实验 | 同计算量下稠密 vs MoE；负载均衡的消融；细粒度 + 共享专家 |
| 8 | 训练和部署中的实际问题 | 专家并行和 all-to-all、显存和推理、稳定性和微调、真实模型的配置 |
| 9–11 | 总结、自检、要点回顾 | |


### 前置知识

- **Llama 的整体结构**：每层是“注意力 + FFN”，都带残差和 RMSNorm，见[从 GPT-2 到 Llama 第 3 节](/deep-learning/gpt2-to-llama/#3-整体结构)。MoE 只替换其中的 FFN，注意力不变。
- **SwiGLU**：Llama 的 FFN，$$W_{\text{down}}\big(\operatorname{silu}(W_{\text{gate}} x) \odot W_{\text{up}} x\big)$$，见[从 GPT-2 到 Llama 第 6 节](/deep-learning/gpt2-to-llama/#6-swiglu)。本文的每个专家就是一个 SwiGLU。
- **softmax 和 logits**：见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)。路由网络给每个专家打的分就是 logits。
- **scaling law**：损失随参数量和数据量按幂律下降，见[LLM 基础第 7 节](/deep-learning/llm-basics/#7-scaling-law模型和数据该多大)。
- **all-to-all 通信和专家并行**：多卡训练时把专家放在不同卡上，见[大规模训练第 4.1 节](/deep-learning/large-scale-training/#41-集合通信)和[第 8.4 节](/deep-learning/large-scale-training/#84-序列并行和上下文并行)。本文只在[第 8 节](#8-训练和部署中的实际问题)用到。

## 1. 背景

稠密模型想要更强，就要加大参数量，而每个 token 要用到全部参数，计算量跟着一起涨。MoE 的想法是把参数和计算分开：参数可以很多，但每个 token 只用其中一小部分。这样做省下了计算，也带来几个稠密模型里没有的新问题。本章先讲这个想法，再列出新问题，最后说明读完应该知道什么。


### 1.1 参数多和计算少可以兼得

稠密模型里，每个 token 都用到全部参数，所以“每个 token 的计算量”和“参数量”成正比：一次前向里每个参数大约做一次乘加，即每个 token 约 $$2 \times$$ 参数量次浮点运算（见 [LLM 基础第 5.4 节](/deep-learning/llm-basics/#54-参数量和计算量)）。想要更多参数（更多“知识”），就得付出成比例的算力。

一个 FFN 层的参数占了 Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）的大约三分之二。MoE 的想法是**条件计算**（conditional computation）：把一个 FFN 换成 $$E$$ 个同样结构的 FFN，每个 token 只用其中 $$k$$ 个（通常 $$k = 1$$、2 或 8）。FFN 的参数变成原来的 $$E$$ 倍，每个 token 的 FFN 计算量只变成 $$k$$ 倍（把专家做小时甚至不变）。用哪 $$k$$ 个，由一个线性层组成的路由网络根据当前 token 的隐状态决定，不同 token 走不同的专家。

<figure class="lm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="稠密 FFN 和 MoE 层的对比：MoE 层里路由为每个 token 选出 2 个专家，输出是它们的加权和">
  <text x="20" y="28" style="font-weight:600">稠密：每个 token 都经过同一个 FFN</text>
  <rect x="40" y="120" width="70" height="34" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="75" y="142" text-anchor="middle">token x</text>
  <line x1="110" y1="137" x2="150" y2="137" stroke="#667085" marker-end="url(#ar)"/>
  <rect x="150" y="105" width="90" height="64" rx="6" fill="#f2f4f7" stroke="#344054"/>
  <text x="195" y="135" text-anchor="middle">FFN</text>
  <text x="195" y="153" text-anchor="middle" class="sm">隐藏层 512</text>
  <line x1="240" y1="137" x2="280" y2="137" stroke="#667085" marker-end="url(#ar)"/>
  <text x="300" y="142">y</text>
  <line x1="345" y1="20" x2="345" y2="285" stroke="#e4e7ec"/>
  <text x="365" y="28" style="font-weight:600">MoE：路由挑 2 个专家，按门控值加权</text>
  <rect x="365" y="120" width="70" height="34" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="400" y="142" text-anchor="middle">token x</text>
  <rect x="455" y="48" width="80" height="30" rx="6" fill="#fffbeb" stroke="#f79009"/>
  <text x="495" y="68" text-anchor="middle">路由 W_r</text>
  <line x1="400" y1="120" x2="455" y2="70" stroke="#f79009"/>
  <text x="545" y="68" class="sm">打分 → 取前 2 名 → softmax</text>
  <g>
    <rect x="470" y="98"  width="110" height="24" rx="5" fill="#2a6fdb" stroke="#2a6fdb"/><text x="525" y="115" text-anchor="middle" style="fill:#fff">专家 1　g=0.73</text>
    <rect x="470" y="128" width="110" height="24" rx="5" fill="#f2f4f7" stroke="#d0d5dd"/><text x="525" y="145" text-anchor="middle" class="sm">专家 2（不算）</text>
    <rect x="470" y="158" width="110" height="24" rx="5" fill="#2a6fdb" stroke="#2a6fdb"/><text x="525" y="175" text-anchor="middle" style="fill:#fff">专家 3　g=0.27</text>
    <rect x="470" y="188" width="110" height="24" rx="5" fill="#f2f4f7" stroke="#d0d5dd"/><text x="525" y="205" text-anchor="middle" class="sm">专家 4（不算）</text>
    <text x="525" y="232" text-anchor="middle" class="sm">… 共 E 个，每个隐藏层 256</text>
  </g>
  <line x1="435" y1="137" x2="470" y2="110" stroke="#667085"/>
  <line x1="435" y1="137" x2="470" y2="170" stroke="#667085"/>
  <line x1="580" y1="110" x2="630" y2="137" stroke="#667085"/>
  <line x1="580" y1="170" x2="630" y2="137" stroke="#667085"/>
  <circle cx="642" cy="137" r="12" fill="#fff" stroke="#344054"/><text x="642" y="142" text-anchor="middle">Σ</text>
  <line x1="654" y1="137" x2="690" y2="137" stroke="#667085" marker-end="url(#ar)"/>
  <text x="698" y="142">y</text>
  <text x="365" y="268" class="sm">y = 0.73 · E₁(x) + 0.27 · E₃(x)。另一个 token 可能选专家 2 和 4。</text>
  <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
</svg>
<figcaption>稠密 FFN 和 MoE 层。MoE 的专家结构和 FFN 相同；每个 token 只计算被选中的 k 个专家，其余专家的参数这一次不参与计算。</figcaption>
</figure>

MoE 并不是新想法。1991 年 Jacobs、Jordan、Nowlan、Hinton 提出“混合局部专家”，用一个门控网络把输入分给不同的小网络。2017 年 Shazeer 等人 [[1]](#ref-1) 把它做成“稀疏”的：每个样本只用少数几个专家，在 LSTM 语言模型里放进了上千个专家、1370 亿参数。之后 GShard（2020）把 MoE 放进 Transformer 做多语种翻译，Switch Transformer（2021）[[2]](#ref-2)简化到每个 token 只用 1 个专家，做到 1.6 万亿参数。2023 年底的 Mixtral [[4]](#ref-4) 让 MoE 成为开源 LLM 的常见选择，DeepSeekMoE [[5]](#ref-5)、DeepSeek-V3 [[7]](#ref-7) 又把专家做得更多、更小。

### 1.2 稀疏激活带来的新问题

每个 token 只走一部分专家，意味着要有人来决定“走哪几个”，而这个决定会连带出几个问题：

- **路由**：由一个小的路由网络给每个专家打分，挑出分数最高的 $$k$$ 个，输出是它们的加权和。挑选这一步本身没有梯度，路由要靠门控值学习，见[第 3.2 节](#32-路由和-top-k-门控)。
- **负载均衡**：路由可能把大部分 token 都送给少数几个专家，其他专家得不到训练，也就越来越不会被选中。[第 3.2 节](#32-路由和-top-k-门控)末尾的数值示例和下面的最小例子都能看出苗头，[第 4 节](#4-负载均衡)专门讲它的几种解法。
- **通信**：多卡训练时专家分在不同的卡上，token 要被发到对应专家所在的卡，算完再发回来；一个专家过载，所在的卡就拖慢整步，见[第 8.1 节](#81-专家并行和-all-to-all)。
- **显存**：省下的是计算，不是显存，所有专家的参数都要放得下，见[第 8.2 节](#82-显存和推理)。

### 1.3 读完应该知道什么

读完本文，你应该能回答：

- MoE 层怎样替换 FFN，路由和 top-k 门控怎样工作，总参数和激活参数怎样计算（[第 3 节](#3-moe-层)）；
- 路由为什么会坍塌，辅助损失、容量因子、z-loss 和偏置怎样解决它（[第 4 节](#4-负载均衡)）；
- 细粒度专家和共享专家改了什么（[第 5 节](#5-细粒度专家和共享专家)）；
- 怎样从零实现一个 MoE 层，并在小模型上做实验（[第 6 节](#6-实现)、[第 7 节](#7-实验)）；
- 多卡训练和部署时还有哪些实际问题（[第 8 节](#8-训练和部署中的实际问题)）。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$N$$ | 一个 batch 里的 token 数（$$B \times T$$）。全站记号里 $$N$$ 是参数量，本文沿用 MoE 论文的写法，$$N$$ 只表示 token 数 | `N` | |
| $$d$$ | 隐状态维度 | `d` / `n_embd` | |
| $$E$$ | 每层的路由专家数 | `n_experts` / `self.E` | |
| $$k$$ | 每个 token 选几个专家 | `top_k` / `self.k` | |
| $$x$$ | 一个 token 进入 MoE 层的隐状态 | `x` | $$[N, d]$$ |
| $$W_r$$ | 路由网络的权重 | `router.weight` | $$[E, d]$$ |
| $$s$$ | 路由分数（logits），$$s = W_r x$$ | `logits` | $$[N, E]$$ |
| $$\mathcal T$$ | 选中的 $$k$$ 个专家的下标 | `idx` | $$[N, k]$$ |
| $$g_i$$ | 专家 $$i$$ 的门控值 | `gates` | $$[N, k]$$ |
| $$E_i(\cdot)$$ | 第 $$i$$ 个专家（一个 SwiGLU） | `experts[i]` | |
| $$f_i$$ | 专家 $$i$$ 实际分到的分配比例 | `frac` | $$[E]$$ |
| $$P_i$$ | 路由给专家 $$i$$ 的平均概率 | `P` | $$[E]$$ |
| $$\alpha$$ | 辅助损失（[式 (3)](#eq-3)）的权重 | `aux_alpha` | 0.01 |
| $$c_z$$ | router z-loss（[式 (5)](#eq-5)）的系数（ST-MoE 的记号） | `z_beta` | 本文实验为 0 |
| $$b_i$$ | 无辅助损失均衡用的偏置（[式 (6)](#eq-6)–[(7)](#eq-7)） | `bias` | $$[E]$$ |
| $$\gamma$$ | 偏置的更新步长 | `bias_gamma` / `self.gamma` | 0.001 |
| $$c_i$$ | 专家 $$i$$ 这一步分到的分配数 | `counts` | $$[E]$$ |
| $$C$$ | 每个专家的容量（[式 (4)](#eq-4)，最多处理多少个分配） | `cap` | |
| $$K_s$$ | 共享专家的个数 | `n_shared` | |

“分配”（assignment）指一个 (token, 专家) 对。每个 token 有 $$k$$ 个分配，一个 batch 共 $$Nk$$ 个。

## 3. MoE 层

MoE 层是对 FFN 的直接替换：输入、输出都是 $$[N, d]$$，放在注意力之后的同一个位置，外面的残差和 RMSNorm 都不变。本节讲它内部的三件事：专家、路由、门控。

### 3.1 专家

每个专家就是一个普通的[逐位置前馈网络](/deep-learning/transformer-study/#36-encoder-中注意力之后的操作)（FFN）。Mixtral 的专家和 Llama 的 [SwiGLU](/deep-learning/gpt2-to-llama/#6-swiglu) 完全相同：

$$
E_i(x) = W_{\text{down}}^{(i)}\Big(\operatorname{silu}\big(W_{\text{gate}}^{(i)} x\big) \odot W_{\text{up}}^{(i)} x\Big).
$$

不同专家结构相同、参数独立。训练开始时它们只是随机初始化不同，“专长”完全是在训练中由路由分配的数据决定的。

### 3.2 路由和 top-k 门控

路由网络是一个没有偏置的线性层，给每个专家打一个分：

<span id="eq-1"></span>

$$
s = W_r\, x \in \mathbb R^E. \tag{1}
$$

然后选出分数最高的 $$k$$ 个专家，只在它们之间做 softmax 得到门控值，输出是这 $$k$$ 个专家输出的加权和：

<span id="eq-2"></span>

$$
\begin{aligned}
\mathcal T &= \operatorname{TopK}(s, k), \\
g_i &= \frac{e^{s_i}}{\sum_{j \in \mathcal T} e^{s_j}} \quad (i \in \mathcal T), \\
y &= \sum_{i \in \mathcal T} g_i\, E_i(x).
\end{aligned} \tag{2}
$$

门控值有几种常见的写法，区别在 softmax 和 top-k 谁先谁后、用 softmax 还是 sigmoid：

| 写法 | 门控值 | 用在 |
|---|---|---|
| 先 top-k 再 softmax | 在选中的 $$k$$ 个分数上 softmax，和为 1 | Mixtral [[4]](#ref-4)，本文的实现；GShard（见下） |
| 先 softmax 再 top-k | 在全部 $$E$$ 个分数上 softmax，取选中的那几个，和小于 1 | Switch [[2]](#ref-2)（$$k = 1$$）、DeepSeekMoE [[5]](#ref-5) |
| sigmoid 再归一化 | 每个分数单独过 sigmoid，再在选中的 $$k$$ 个里除以它们的和 | DeepSeek-V3 [[7]](#ref-7) |

选专家这一步（排序取前 $$k$$）没有梯度，但**门控值有**：$$g_i$$ 是分数 $$s$$ 的可微函数，损失通过 $$y = \sum g_i E_i(x)$$ 传到 $$g_i$$，再传到路由的权重 $$W_r$$。如果某个专家的输出让损失下降，它的门控值就被调大，下次更可能被选中。

$$k = 1$$ 时，“先 top-k 再 softmax”的门控值恒为 1，对分数没有梯度，路由就学不到东西。所以 Switch Transformer 用的是“先 softmax 再 top-k”：门控值是这个专家在全部专家上的 softmax 概率，小于 1，可以求导。这也是表中两种写法并存的原因之一。GShard 的 top-2 门控先在全部专家上 softmax，取前两名 $$g_1, g_2$$ 后再各自除以 $$g_1 + g_2$$，和又变回 1；这在数学上等于只在两个选中的分数上做 softmax，所以归在第一种写法里。

Shazeer 等人 [[1]](#ref-1) 还在分数上加了可学习幅度的高斯噪声（noisy top-k），让路由在训练早期多探索。后来的 Switch、Mixtral 都不再加噪声，靠下一节的负载均衡损失让专家都被用到。

#### 数值示例：一个 token 的路由


设一层有 4 个专家，每个 token 用 2 个（top-2）。某个 token 的隐状态经过路由网络（一个 $$d \times 4$$ 的线性层）得到 4 个分数：

$$
s = (2.0,\ 0.5,\ 1.0,\ -1.0).
$$

1. **选专家**：分数最高的两个是专家 1（2.0）和专家 3（1.0）。
2. **算门控值**：只对这两个分数做 softmax：$$g_1 = e^{2.0} / (e^{2.0} + e^{1.0}) = 0.731$$，$$g_3 = 0.269$$。
3. **输出**：$$y = 0.731\, E_1(x) + 0.269\, E_3(x)$$。专家 2、4 这一次完全不计算。

计算量：每个专家的隐藏层是稠密 FFN 的一半时，算两个专家正好等于一个稠密 FFN，但 FFN 的总参数是稠密的 $$4 \times \tfrac{1}{2} = 2$$ 倍。专家越多，这个倍数越大。

负载均衡要解决的问题也可以从这里看出来：如果路由对所有 token 都给专家 1 最高分，专家 1 就要处理全部 token，其他专家几乎得不到训练，也就越来越不会被选中。[第 4 节](#4-负载均衡)专门讲这个问题。

### 3.3 总参数和激活参数

MoE 模型通常报两个参数量：

- **总参数**（total）：所有专家加在一起，决定显存占用和模型“容量”。
- **激活参数**（active）：一个 token 实际用到的参数，即注意力、embedding 等共用部分加上 $$k$$ 个专家，决定每个 token 的计算量。

以 Mixtral 8x7B 为例（32 层，$$d = 4096$$，专家的隐藏层 14336，注意力是 32 个 query 头、8 个 KV 头的 [GQA](/deep-learning/gpt2-to-llama/#72-mhamqagqa)，词表 32000）：

| 部分 | 每层参数 | 32 层合计 |
|---|---|---|
| 注意力 $$W_q, W_o$$：$$2 \times 4096^2$$；$$W_k, W_v$$：$$2 \times 4096 \times 1024$$ | 4194 万 | 13.4 亿 |
| 一个专家：$$3 \times 4096 \times 14336$$ | 1.76 亿 | |
| 8 个专家 | 14.1 亿 | 451 亿 |
| 路由 $$8 \times 4096$$、两个 RMSNorm | 4 万 | 0.01 亿 |
| embedding 和输出层 $$2 \times 32000 \times 4096$$ | | 2.6 亿 |
| **总参数** | | **467 亿** |
| **激活参数**（只算 2 个专家） | | **129 亿** |

“8x7B”这个名字容易误解：它不是 8 个 70 亿参数的模型拼起来（那样是 560 亿），因为注意力和 embedding 是所有专家共用的，只有 FFN 被复制了 8 份。

## 4. 负载均衡

MoE 最大的实际问题是负载不均。本节先说明为什么不加约束时路由会坍塌，再介绍四种常用的对策。

### 4.1 路由坍塌

训练刚开始时，总有几个专家碰巧分到更多 token。它们得到更多训练、变得更好，路由就更倾向于选它们；其他专家分到的 token 越来越少，几乎不更新，就更不会被选中。这个“强者越强”的正反馈最后可能让一层只剩一两个专家在工作，叫做**路由坍塌**（routing collapse）。

坍塌有两个代价：

1. **浪费参数**：没被用到的专家等于白占显存，MoE 退化成一个小的稠密模型。
2. **浪费硬件**：多卡训练时专家分在不同的卡上（[第 8 节](#8-训练和部署中的实际问题)），一个专家负载过重，它所在的卡就成了瓶颈，其他卡在等。

### 4.2 辅助损失

Switch Transformer [[2]](#ref-2) 给每个 MoE 层加一个**负载均衡辅助损失**（auxiliary loss）：

<span id="eq-3"></span>

$$
\begin{aligned}
\mathcal L_{\text{aux}} &= \alpha \cdot E \cdot \sum_{i=1}^{E} f_i\, P_i, \\
f_i &= \frac{\#\{\text{分给专家 } i \text{ 的分配}\}}{N k}, \qquad
P_i = \frac{1}{N} \sum_{n=1}^{N} \operatorname{softmax}(s^{(n)})_i.
\end{aligned} \tag{3}
$$

- $$f_i$$ 是专家 $$i$$ **实际**分到的比例，由 top-k 的结果数出来，没有梯度。
- $$P_i$$ 是路由给专家 $$i$$ 的**平均概率**（在全部 $$E$$ 个专家上做 softmax），可以求导。
- $$\alpha$$ 是权重，Switch 用 0.01。

为什么乘积能衡量不均衡：$$\sum_i f_i P_i$$ 在 $$f$$、$$P$$ 都均匀（每个都是 $$1/E$$）时最小，等于 $$1/E$$，乘以 $$E$$ 后损失恰好是 $$\alpha$$。若两个专家包揽了全部分配、路由也给它们各一半的概率，$$\sum_i f_i P_i = 2 \times 0.5 \times 0.5 = 0.5$$，损失变成 $$4 \times 0.5 \times \alpha = 2\alpha$$（$$E = 4$$）。

梯度只经过 $$P_i$$：对专家 $$i$$ 的平均概率的梯度是 $$\alpha E f_i$$，正比于它当前的负载。负载越重的专家，它的概率被压得越狠。这就是“拿不可导的负载 $$f_i$$ 当权重，去推可导的概率 $$P_i$$”。

<details class="callout" markdown="1">
<summary markdown="span">推导：Switch 辅助损失为何在均匀分布时取最小值 α，以及不可微的 fᵢ 如何驱动路由均衡</summary>

**1. 为何在 $$f_i = P_i = 1/E$$ 时取最小值 $$\alpha$$？**

注意 $$f$$ 与 $$P$$ 并非两个互不相关的概率分布：它们由**同一组**路由分数 $$s^{(n)}$$ 产生，因此实际分配比例 $$f_i$$ 与平均路由概率 $$P_i$$ 高度同向（当路由坍塌到少数专家时，这些专家同时拥有高 $$f_i$$ 和高 $$P_i$$）。在 $$f_i \approx P_i$$（同向对齐）的情形下，由柯西–施瓦茨不等式及 $$\sum_{i=1}^{E} P_i = 1$$ 可得：

$$
\begin{aligned}
1 = \left(\sum_{i=1}^{E} 1 \cdot P_i\right)^2
&\le \left(\sum_{i=1}^{E} 1^2\right)\left(\sum_{i=1}^{E} P_i^2\right)
= E \sum_{i=1}^{E} P_i^2 \\
\Longrightarrow \quad \mathcal L_{\text{aux}}
&= \alpha E \sum_{i=1}^{E} f_i\, P_i
\approx \alpha E \sum_{i=1}^{E} P_i^2 \ge \alpha E \cdot \frac{1}{E} = \alpha.
\end{aligned}
$$

等号成立当且仅当 $$P_1 = \dots = P_E = \frac{1}{E}$$（且 $$f_i = \frac{1}{E}$$），此时 $$\mathcal L_{\text{aux}} = \alpha$$。若只有 $$m < E$$ 个专家平分全部 token（$$f_i = P_i = 1/m$$，其余为 0），则 $$\mathcal L_{\text{aux}} = \frac{E}{m}\alpha > \alpha$$；极端坍塌到 1 个专家时损失高达 $$E\alpha$$。

**2. $$f_i$$ 不可微，为何仍能给路由正确方向的梯度？**

记第 $$n$$ 个 token 在全部 $$E$$ 个专家上的 softmax 概率为 $$p^{(n)} = \operatorname{softmax}(s^{(n)})$$。因为 top-k 计数 $$f_i$$ 几乎处处导数为 0（反向传播时视为常数），用 softmax 雅可比矩阵 $$\frac{\partial p_i^{(n)}}{\partial s_j^{(n)}} = p_i^{(n)}(\delta_{ij} - p_j^{(n)})$$ 对[式 (3)](#eq-3)求导：

$$
\begin{aligned}
\frac{\partial \mathcal L_{\text{aux}}}{\partial s_j^{(n)}}
&= \sum_{i=1}^{E} \frac{\partial \mathcal L_{\text{aux}}}{\partial P_i} \frac{\partial P_i}{\partial s_j^{(n)}}
= \frac{\alpha E}{N} \sum_{i=1}^{E} f_i\, p_i^{(n)}(\delta_{ij} - p_j^{(n)}) \\
&= \frac{\alpha E}{N}\, p_j^{(n)} \left(f_j - \sum_{i=1}^{E} f_i\, p_i^{(n)}\right).
\end{aligned}
$$

记 $$\bar f^{(n)} = \sum_{i=1}^{E} f_i\, p_i^{(n)}$$ 为按该 token 当前路由概率加权的平均负载：

- 若专家 $$j$$ **过载**（$$f_j > \bar f^{(n)}$$），则 $$\frac{\partial \mathcal L_{\text{aux}}}{\partial s_j^{(n)}} > 0$$，梯度下降会**压低** $$s_j^{(n)}$$，把 token 推离该专家；
- 若专家 $$j$$ **欠载**（$$f_j < \bar f^{(n)}$$），则 $$\frac{\partial \mathcal L_{\text{aux}}}{\partial s_j^{(n)}} < 0$$，梯度下降会**抬高** $$s_j^{(n)}$$，把 token 拉向该专家；
- 当实际分配完全均匀（$$f_1 = \dots = f_E = 1/E$$）时，$$f_j - \bar f^{(n)} = \frac{1}{E} - \frac{1}{E}\sum_{i=1}^{E} p_i^{(n)} = 0$$，辅助损失的梯度**自动归零**，不再干扰主语言模型损失。

这也是 Switch 不直接最小化 $$\alpha E \sum_i P_i^2$$ 的原因：仅惩罚 $$P_i$$ 只能把软概率拉平，硬 top-k 仍可能集中落在少数专家上；乘上硬负载 $$f_i$$ 才能保证梯度只在**真实分配**均衡时消失。

</details>

辅助损失是一个折中：$$\alpha$$ 太小压不住坍塌，太大则会逼路由去平均分配、不管哪个专家更合适，伤害语言模型的损失本身。

### 4.3 容量因子和丢弃 token

在多卡上，每个专家的输入 buffer 大小要事先定好，所以 GShard 和 Switch 给每个专家设一个**容量**：

<span id="eq-4"></span>

$$
C = \text{capacity factor} \times \frac{N k}{E}. \tag{4}
$$

$$\tfrac{Nk}{E}$$ 是完全均匀时每个专家分到的分配数。容量因子取 1.0 到 1.25 时，超出容量的分配被**丢弃**（token dropping）：这个 token 在这个专家上不计算，只走残差连接，相当于这一层对它的这一部分输出是 0。容量因子越大，丢得越少，但空着的 buffer 越多，算力浪费越多。

现在的实现常常不设容量、不丢弃 token（dropless），代价是要支持每个专家处理不定数量的 token（[第 6.2 节](#62-按专家分组计算)的“按专家排序”就是这样做的）。例如 Mixtral 论文 [[4]](#ref-4) 提到用 MegaBlocks [[9]](#ref-9) 的块稀疏矩阵乘法实现专家计算，MegaBlocks 本身就是按 dropless 设计的；DeepSeek-V3 报告训练时靠负载均衡做到不丢 token [[7]](#ref-7)。Mixtral 论文没有说明训练时是否丢弃 token。

### 4.4 router z-loss

ST-MoE [[3]](#ref-3) 发现，大规模 MoE 的训练不稳定常常来自路由的 logits 越来越大：数值大时 softmax 和 bf16（见[大规模训练第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）的舍入误差都被放大。它加了一个惩罚 logits 大小的项：

<span id="eq-5"></span>

$$
\mathcal L_z = c_z \cdot \frac{1}{N} \sum_{n=1}^{N} \Big(\log \sum_{i=1}^{E} e^{s^{(n)}_i}\Big)^2, \qquad c_z \approx 10^{-3}. \tag{5}
$$

括号里的 $$\log\sum_i e^{s_i}$$ 叫 log-sum-exp，是 softmax 的分母取对数，可以看作“所有分数里最大值”的平滑版本：分数整体越大，它越大。对它的平方做惩罚，就是把路由的 logits 往 0 附近拉。它不直接管负载，只让分数保持在小的范围里。实现里的系数 $$c_z$$ 是 `z_beta` 参数，本文的实验没有开。

### 4.5 无辅助损失的偏置

DeepSeek-V3 [[7]](#ref-7) 用了另一种做法 [[6]](#ref-6)：不加辅助损失，而是给每个专家一个偏置 $$b_i$$，**只在选专家时**加到分数上，算门控值时不用：

<span id="eq-6"></span>

$$
\mathcal T = \operatorname{TopK}(s + b, k), \qquad g_i \text{ 仍按 } s_i \text{ 计算（式 (2)）}. \tag{6}
$$

每个训练步之后，按负载调整偏置：负载高于平均的专家偏置减小，低于平均的增大，

<span id="eq-7"></span>

$$
b_i \leftarrow b_i + \gamma \cdot \operatorname{sign}(\bar c - c_i), \tag{7}
$$

$$c_i$$ 是专家 $$i$$ 这一步分到的分配数，$$\bar c$$ 是平均值，$$\gamma$$ 是更新速度（DeepSeek-V3 用 0.001）。$$\operatorname{sign}$$ 是符号函数，正数取 $$+1$$、负数取 $$-1$$，所以每步偏置只按固定步长 $$\gamma$$ 加或减，不看负载差了多少。

偏置不是参数，不参与反向传播（见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)），所以它不会给语言模型的损失加任何额外的梯度，只改变“谁被选中”。这避免了辅助损失和主损失互相拉扯。DeepSeek-V3 另外保留了一个权重很小的序列级辅助损失，防止单条序列内部极端不均衡。

| 方法 | 怎么起作用 | 对主损失的干扰 | 额外的超参数 |
|---|---|---|---|
| 不处理 | — | 无 | 无 |
| 辅助损失 [[2]](#ref-2) | 梯度压低负载重的专家的概率 | 有，$$\alpha$$ 越大越明显 | $$\alpha$$ |
| 容量因子 | 超出容量的分配直接丢掉 | 被丢的 token 少算一个专家 | 容量因子 |
| 偏置 [[6]](#ref-6) | 调整选专家时的分数，不经过梯度 | 无（门控值不变） | $$\gamma$$ |

## 5. 细粒度专家和共享专家

DeepSeekMoE [[5]](#ref-5) 在 Mixtral 式的“8 选 2”上做了两处改动，后来被 DeepSeek-V2/V3、Qwen 的 MoE 模型沿用。

**细粒度专家**（fine-grained experts）：把每个专家切成 $$m$$ 个更小的专家（隐藏层变成 $$1/m$$），同时每个 token 选的专家数也乘以 $$m$$。总参数和计算量都不变，但组合方式多了很多。论文里的例子：16 个专家选 2 个，有 $$\binom{16}{2} = 120$$ 种组合；切成 64 个、选 8 个，有 $$\binom{64}{8} \approx 44$$ 亿种。组合越多，每个 token 越能拼出适合它的“知识组合”，单个专家也可以更专一。

**共享专家**（shared experts）：拿出 $$K_s$$ 个专家，让**每个** token 都经过它们，不经过路由：

<span id="eq-8"></span>

$$
y = \sum_{j=1}^{K_s} E^{\text{shared}}_j(x) + \sum_{i \in \mathcal T} g_i\, E_i(x). \tag{8}
$$

动机是：有些知识（常见的语法、高频词的用法）每个 token 都需要。没有共享专家时，好几个路由专家都要各自学一遍这些公共知识，造成冗余。共享专家专门学公共部分，路由专家就可以只学各自擅长的部分。

<details class="callout" markdown="1">
<summary markdown="span">直觉：细粒度专家如何指数级放大组合空间，以及共享专家为何能消除路由冗余</summary>

**1. 细粒度切分：总参数与激活算力严格不变，组合空间呈指数级膨胀**

设粗粒度 MoE 有 $$E$$ 个隐藏层宽度为 $$d_{\text{ff}}$$ 的专家，每个 token 选 $$k$$ 个。将每个专家切成 $$m$$ 个宽度为 $$d_{\text{ff}}/m$$ 的小专家，同时每个 token 选 $$mk$$ 个：

- 总 FFN 参数 $$\propto (mE)\cdot (d_{\text{ff}}/m) = E d_{\text{ff}}$$，**严格不变**；
- 激活 FFN 参数与算力 $$\propto (mk)\cdot (d_{\text{ff}}/m) = k d_{\text{ff}}$$，**严格不变**；
- 但每个 token 可选的子专家组合数从 $$\binom{E}{k}$$ 跃升为 $$\binom{mE}{mk}$$。按斯特林近似，记激活比例 $$p = k/E$$ 与二元熵 $$H(p) = -p\ln p - (1-p)\ln(1-p)$$：

$$
\log \binom{mE}{mk} \approx m E \cdot H\!\left(\frac{k}{E}\right),
$$

即组合数随细粒度倍数 $$m$$ 近似呈**指数增长**（大约变为原来的 $$m$$ 次方）：

| 配置 | 路由专家数 / 选中数 | 组合表达空间 | 相对 8 选 2 的倍数 |
|---|---|---|---|
| Mixtral 8x7B | 8 选 2 | $$\binom{8}{2} = 28$$ | $$1\times$$ |
| 细粒度 $$m=2$$ | 16 选 4 | $$\binom{16}{4} = 1{,}820$$ | $$65\times$$ |
| DeepSeekMoE 16B（路由部分） | 64 选 6（+ 2 共享） | $$\binom{64}{6} \approx 7.5 \times 10^7$$ | $$2.7 \times 10^6\times$$ |
| DeepSeekMoE 论文示例 | 64 选 8 | $$\binom{64}{8} \approx 4.4 \times 10^9$$ | $$1.6 \times 10^8\times$$ |
| DeepSeek-V3（路由部分） | 256 选 8（+ 1 共享） | $$\binom{256}{8} \approx 4.3 \times 10^{14}$$ | $$1.5 \times 10^{13}\times$$ |

粗粒度 8 选 2 时，每个专家被迫身兼多种职责；细粒度切分后，每个小专家只需聚焦更窄的功能子空间，token 通过灵活拼接 $$mk$$ 个小专家来表达复杂语义，知识专一化程度显著提高。

**2. 共享专家：把“公共底座”从路由竞争中剥离，减少参数冗余**

在自然语言中，标点、虚词、基础句法等通用模式几乎被每个 token 共享。若没有共享专家，路由会把不同 token 分到不同专家，导致**多个路由专家不得不各自重复学习一份相同的通用知识**，挤占了本可用于专长知识的容量。

按[式 (8)](#eq-8)划出 $$K_s$$ 个常驻共享专家，并相应把路由激活数减为 $$mk - K_s$$（总参数与激活算力仍不变）：通用知识集中沉淀到共享专家中只存一份，路由专家则只需表达“跨 token 的差异部分”。虽然路由组合空间从 $$\binom{mE}{mk}$$ 略微变为 $$\binom{mE - K_s}{mk - K_s}$$（例如 $$\binom{64}{6} \approx 7.5 \times 10^7$$ 仍远超 $$\binom{8}{2}=28$$），却换来了更低的路由冗余和更稳定的表征底座。

</details>

<figure class="lm-fig">
<svg viewBox="0 0 760 210" role="img" aria-label="三种专家划分：8 选 2，16 选 4 的细粒度专家，以及 15 选 3 加 1 个共享专家；激活的计算量相同">
  <text x="20" y="30" style="font-weight:600">(a) 8 个专家选 2 个</text>
  <g>
    <rect x="20"  y="45" width="40" height="40" rx="4" fill="#2a6fdb"/><rect x="66"  y="45" width="40" height="40" rx="4" fill="#f2f4f7" stroke="#d0d5dd"/>
    <rect x="112" y="45" width="40" height="40" rx="4" fill="#f2f4f7" stroke="#d0d5dd"/><rect x="158" y="45" width="40" height="40" rx="4" fill="#2a6fdb"/>
    <rect x="20"  y="91" width="40" height="40" rx="4" fill="#f2f4f7" stroke="#d0d5dd"/><rect x="66"  y="91" width="40" height="40" rx="4" fill="#f2f4f7" stroke="#d0d5dd"/>
    <rect x="112" y="91" width="40" height="40" rx="4" fill="#f2f4f7" stroke="#d0d5dd"/><rect x="158" y="91" width="40" height="40" rx="4" fill="#f2f4f7" stroke="#d0d5dd"/>
  </g>
  <text x="20" y="160" class="sm">组合数 C(8,2) = 28</text>
  <text x="270" y="30" style="font-weight:600">(b) 细粒度：16 个半大的专家选 4 个</text>
  <text x="520" y="30" style="font-weight:600">(c) 共享 1 个 + 15 选 3</text>
  <text x="270" y="160" class="sm">组合数 C(16,4) = 1820</text>
  <text x="520" y="160" class="sm">橙色：共享专家，每个 token 都算</text>
  <text x="20" y="195" class="sm">蓝色：这个 token 激活的部分。三种划分里激活的总面积（计算量）相同，总参数也相同（(c) 是 16 个半大专家，其中 1 个变成共享）。</text>
  <rect x="270" y="45" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="316" y="45" width="40" height="19" rx="3" fill="#2a6fdb"/>
  <rect x="362" y="45" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="408" y="45" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="270" y="68" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="316" y="68" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="362" y="68" width="40" height="19" rx="3" fill="#2a6fdb"/>
  <rect x="408" y="68" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="270" y="91" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="316" y="91" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="362" y="91" width="40" height="19" rx="3" fill="#2a6fdb"/>
  <rect x="408" y="91" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="270" y="114" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="316" y="114" width="40" height="19" rx="3" fill="#2a6fdb"/>
  <rect x="362" y="114" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="408" y="114" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="520" y="45" width="40" height="19" rx="3" fill="#f79009"/>
  <rect x="566" y="45" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="612" y="45" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="658" y="45" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="520" y="68" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="566" y="68" width="40" height="19" rx="3" fill="#2a6fdb"/>
  <rect x="612" y="68" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="658" y="68" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="520" y="91" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="566" y="91" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="612" y="91" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="658" y="91" width="40" height="19" rx="3" fill="#2a6fdb"/>
  <rect x="520" y="114" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="566" y="114" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
  <rect x="612" y="114" width="40" height="19" rx="3" fill="#2a6fdb"/>
  <rect x="658" y="114" width="40" height="19" rx="3" fill="#f2f4f7" stroke="#d0d5dd"/>
</svg>
<figcaption>细粒度专家和共享专家。(b) 把每个专家切成两半，选的个数也翻倍，计算量不变，组合方式变多；(c) 把其中一个固定给所有 token 用。</figcaption>
</figure>

## 6. 实现

本节把下面最小例子里的双重循环改成可以训练的实现，放进 [从 GPT-2 到 Llama](/deep-learning/gpt2-to-llama/) 的 `Llama` 里。完整代码在 `code/moe/moe.py`。

#### 一个可以运行的最小例子


8 个 token、4 个专家、top-2 的路由，用最直接的双重循环实现：

```python
import torch

torch.manual_seed(0)
N, d, E, k = 8, 16, 4, 2                        # token 数、维度、专家数、每个 token 用几个专家
x = torch.randn(N, d)
router = torch.nn.Linear(d, E, bias=False)
experts = [torch.nn.Linear(d, d) for _ in range(E)]   # 真实模型里每个专家是一个 SwiGLU

logits = router(x)                              # [N, E]，每个 token 给每个专家打分
top_val, top_idx = logits.topk(k, dim=-1)       # 每个 token 选分数最高的 k 个专家
gates = torch.softmax(top_val, dim=-1)          # 只在选中的 k 个里归一化，和为 1

y = torch.zeros_like(x)
for n in range(N):
    for j in range(k):
        y[n] += gates[n, j] * experts[top_idx[n, j]](x[n])

print(top_idx.tolist())   # [[0, 3], [0, 3], [2, 0], [0, 3], [2, 3], [3, 1], [0, 1], [2, 0]]
print(gates[0].tolist())  # [0.639, 0.361]
# [6, 2, 3, 5]：专家 1 只分到 2 次
print(torch.bincount(top_idx.flatten(), minlength=E).tolist())
```

16 次分配里专家 0 拿到 6 次，专家 1 只有 2 次。这还只是随机初始化，训练中这种不均衡会被放大。下面的 6.1 到 6.4 把这个双重循环改写成按专家分组的批量计算。

### 6.1 路由

```python
def route(self, x):
    """x: [N, d] -> 选中的专家 [N, k]，门控值 [N, k]，路由分数 [N, E]"""
    logits = self.router(x)                                          # 式 (1)：s = W_r x
    # 式 (6)：偏置只用来选专家
    choose = logits + self.bias if self.balance == "bias" else logits
    idx = choose.topk(self.k, dim=-1).indices                        # T = TopK(s + b, k)
    gates = F.softmax(logits.gather(-1, idx), dim=-1)                # 式 (2)：门控值只用原始分数
    return idx, gates, logits
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3 行（线性打分）**：`self.router(x)` 计算路由 logits $$s = W_r x$$（[式 (1)](#eq-1)），形状为 `[N, E]`。
- **第 4–6 行（Top-K 选专家）**：若采用无辅助损失偏置（`self.balance == "bias"`），将偏置 buffer `self.bias` 加到 `logits` 上构成 `choose`（[式 (6)](#eq-6)），再沿专家维做 `topk(self.k, dim=-1)` 取出前 $$k$$ 个专家下标 `idx`（形状 `[N, k]`）；偏置只影响“选谁”，不影响后续门控权重。
- **第 7 行（选中专家内 softmax）**：用 `logits.gather(-1, idx)` 从**原始** `logits` 取出选中专家的分数并做 `softmax`，得到和为 1 的门控值 `gates`（[式 (2)](#eq-2)）；梯度正是通过这一步的 `gather` 与 `softmax` 反传到路由器权重。
- **第 8 行（返回值）**：同时返回 `idx`、`gates` 与完整 `logits`，后者留给[第 6.3 节](#63-负载均衡)计算辅助损失和 router z-loss。

</details>

### 6.2 按专家分组计算

背景里的双重循环对每个 token 单独调用专家，一次只算一个向量，非常慢。实际实现反过来：**按专家循环**，把分给同一个专家的 token 收集起来一次算完。

<figure class="lm-fig">
<svg viewBox="0 0 760 200" role="img" aria-label="把 token 的分配按专家排序，每个专家对自己那一段做一次批量计算，再按门控值加回各自的 token">
  <text x="20" y="25" style="font-weight:600">① 展开成 Nk 个分配</text>
  <text x="20" y="45" class="mono">tok: 0 0 1 1 2 2 3 3</text>
  <text x="20" y="63" class="mono">exp: 0 3 0 3 2 0 0 3</text>
  <text x="270" y="25" style="font-weight:600">② 按专家排序（stable）</text>
  <text x="270" y="45" class="mono">exp: 0 0 0 0 | 2 | 3 3 3</text>
  <text x="270" y="63" class="mono">tok: 0 1 2 3 | 2 | 0 1 3</text>
  <text x="270" y="81" class="sm">counts = bincount(exp) = [4, 0, 1, 3]</text>
  <text x="520" y="25" style="font-weight:600">③ 每段一次批量计算</text>
  <text x="520" y="45" class="mono">E₀(x[[0,1,2,3]])</text>
  <text x="520" y="63" class="mono">E₂(x[[2]])</text>
  <text x="520" y="81" class="mono">E₃(x[[0,1,3]])</text>
  <text x="20" y="125" style="font-weight:600">④ 乘以门控值，用 index_add 加回各自的 token：y[tok] += g · E(x[tok])</text>
  <text x="20" y="150" class="sm">每个专家处理的 token 数不固定，不需要容量，也不丢 token（dropless）。GPU 上把 ③ 合成一次“分组矩阵乘法”（grouped GEMM）；</text>
  <text x="20" y="168" class="sm">多卡时 ② 之后用 all-to-all 把每段发到对应专家所在的卡上，算完再发回来（第 8 节）。</text>
</svg>
<figcaption>MoE 的分发（dispatch）和合并（combine）：4 个 token、top-2，展开成 8 个分配，排序后每个专家只算属于自己的那一段。</figcaption>
</figure>

```python
def forward(self, x):
    shape = x.shape
    x = x.reshape(-1, shape[-1])  # [N, d]，N = B*T 个 token
    N = x.shape[0]
    idx, gates, logits = self.route(x)

    # ① 展开：N*k 个 (token, 专家, 门控值)
    flat_e = idx.reshape(-1)                                         # [N*k]
    flat_tok = torch.arange(N, device=x.device).repeat_interleave(self.k)
    flat_g = gates.reshape(-1)
    # ② 按专家排序
    order = flat_e.argsort(stable=True)
    flat_e, flat_tok, flat_g = flat_e[order], flat_tok[order], flat_g[order]
    counts = torch.bincount(flat_e, minlength=self.E)                # c_i：每个专家分到几个

    keep = torch.ones_like(flat_g, dtype=torch.bool)
    if self.cf is not None:  # 容量：每个专家只保留前 C 个
        cap = int(self.cf * self.k * N / self.E)
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(len(flat_e), device=x.device) - start[flat_e]
        keep = rank < cap

    # ③ ④ 每个专家对自己那一段算一次，按门控值加回去
    y = torch.zeros_like(x)
    offs = [0] + torch.cumsum(counts, 0).tolist()
    for e in range(self.E):
        a, b = offs[e], offs[e + 1]
        if a == b:
            continue
        sel = keep[a:b]
        tok, g = flat_tok[a:b][sel], flat_g[a:b][sel]
        if len(tok):
            y.index_add_(0, tok, g[:, None] * self.experts[e](x[tok]))
    if self.shared is not None:                                      # 共享专家：所有 token 都算
        y = y + self.shared(x)
    ...
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–5 行（展平与路由）**：将 `[B, T, d]` 展平为 `[N, d]`（$$N = B \times T$$），调用 `self.route(x)` 得到选中的专家下标 `idx`、门控值 `gates` 与原始 `logits`。
- **第 8–10 行（步骤 ① 展开分配）**：把 $$N \times k$$ 个 `(token, 专家)` 分配拉平为长度为 $$Nk$$ 的一维张量；`repeat_interleave(self.k)` 把 token 下标重复 $$k$$ 次（`0, 0, ..., 1, 1, ...`）以对齐 `flat_e` 与 `flat_g`。
- **第 12–14 行（步骤 ② 稳定排序与计数）**：按 `flat_e` 做 `argsort(stable=True)`，将分到同一专家的 token 聚成连续段且保持原顺序；`bincount(..., minlength=self.E)` 统计各专家分配数 $$c_i$$，避免末尾专家分到 0 个时张量长度不足 `self.E`。
- **第 16–21 行（容量截断，可选）**：默认 `keep` 全为 `True`（dropless）；当设置了容量因子 `self.cf` 时，按[式 (4)](#eq-4)算出容量 `cap`，由 `start = cumsum(counts) - counts` 求各专家段起点，再算每个分配在所属专家段内的顺位 `rank`，只保留 `rank < cap` 的分配，超出部分直接丢弃（该分支输出为 0）。
- **第 24–33 行（步骤 ③ ④ 分组前向与合并）**：`offs` 记录每个专家区间 `[a, b)` 的起止下标；跳过空专家后，对过滤后的 `x[tok]` 做一次批量前向 `self.experts[e](x[tok])`，将输出乘以广播门控 `g[:, None]`，再用 `y.index_add_(0, tok, ...)` 累加回对应 token 的输出位置（[式 (2)](#eq-2)）。
- **第 34–35 行（共享专家）**：若配置了共享专家 `self.shared`（等价合并为 $$K_s$$ 倍隐藏宽度的单个 SwiGLU），对所有 token 直接前向并加到 `y` 上，实现[式 (8)](#eq-8)。

</details>

> **易错点**
> 1. **合并用 `index_add_` 累加。** 一个 token 有 $$k$$ 个分配，分别落在 $$k$$ 个专家的段里，它的输出是这 $$k$$ 份结果之和。`index_add_` 在下标重复时会全部累加；而 `y[tok] += v` 在 `tok` 有重复时只加一次。这里每段内的下标不重复，逐段写 `+=` 也对，但把所有段拼成一次操作时（GPU 实现常这样做）就必须用 `index_add_` 或 `scatter_add_`。
> 2. **门控值要乘在专家输出上，而不是输入上。** $$g_i E_i(x)$$ 和 $$E_i(g_i x)$$ 不一样（专家是非线性的），而且只有前者能让梯度正确地传到路由。
> 3. **排序用 `stable=True`。** 容量截断时“前 $$C$$ 个”按 token 在 batch 里的顺序保留，结果可复现。
> 4. **共享专家写成一个隐藏层为 $$K_s$$ 倍的 SwiGLU。** 几个并列的、每个 token 都要算的 SwiGLU，在数学上等于一个隐藏层是它们之和的 SwiGLU（隐藏层各维之间本来就互不影响），一次矩阵乘法更快。

### 6.3 负载均衡

`forward` 的后半部分计算[式 (3)](#eq-3)的辅助损失与[式 (5)](#eq-5)的 router z-loss，并在训练时按[式 (7)](#eq-7)更新偏置：

```python
    frac = counts.float() / (N * self.k)                             # f_i，没有梯度
    aux = x.new_zeros(())
    if self.balance == "aux":
        P = F.softmax(logits, dim=-1).mean(0)  # P_i，在全部 E 个专家上 softmax
        aux = self.aux_alpha * self.E * (frac.detach() * P).sum()    # 式 (3)
    if self.z_beta:                            # 式 (5)：router z-loss（4.4 节）
        aux = aux + self.z_beta * torch.logsumexp(logits, -1).pow(2).mean()
    if self.balance == "bias" and self.training:  # 式 (7)：b_i += γ sign(c̄ - c_i)
        with torch.no_grad():
            self.bias += self.gamma * torch.sign(counts.float().mean() - counts.float())
    return y.reshape(shape), aux
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–2 行（实际负载比例与损失初始化）**：由整数计数 `counts` 算出各专家的实际分配比例 $$f_i = c_i / (Nk)$$，并用 `x.new_zeros(())` 在同设备、同精度下初始化标量辅助损失 `aux`。
- **第 3–5 行（Switch 辅助损失）**：在**全部** $$E$$ 个专家上对 `logits` 做 `softmax` 后沿 token 维取平均得到 $$P_i$$，按[式 (3)](#eq-3)计算 $$\alpha E \sum_i f_i P_i$$；`frac.detach()` 明确截断 $$f_i$$ 的梯度，只让梯度经 $$P_i$$ 反传给路由器。
- **第 6–7 行（router z-loss）**：当 `z_beta > 0` 时，按[式 (5)](#eq-5)累加每个 token 的 $$\big(\log\sum_i e^{s_i}\big)^2$$ 均值，抑制路由 logits 漂移过大。
- **第 8–10 行（无辅助损失偏置更新）**：仅在训练模式且 `torch.no_grad()` 上下文中按[式 (7)](#eq-7)原地更新 `self.bias`——欠载专家（$$\bar c - c_i > 0$$）加 $$\gamma$$，过载专家减 $$\gamma$$，全程不产生梯度。
- **第 11 行（恢复形状）**：把展平的输出 `y` 还原为输入形状 `[B, T, d]`，与本层辅助损失 `aux` 一并返回。

</details>

偏置用 `register_buffer` 注册：它会跟着模型保存和加载，但不是参数，优化器不会更新它，也没有梯度。

### 6.4 放进 Llama

每个 `Block` 的 FFN 换成 `MoE`，每层的辅助损失加到语言模型的损失上：

```python
class MoEBlock(Block):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.mlp = MoE(cfg.n_embd, cfg.n_experts, cfg.top_k, cfg.expert_hidden, cfg.n_shared,
                       cfg.balance, cfg.aux_alpha, cfg.z_beta, cfg.bias_gamma,
                       cfg.capacity_factor)

    def forward(self, x, cos, sin, start_pos=0, use_cache=False):
        x = x + self.drop(self.self_attn(self.input_layernorm(x), cos, sin, start_pos,
                                         use_cache))
        h, aux = self.mlp(self.post_attention_layernorm(x))
        self.aux = aux                                               # 每层记下自己的辅助损失
        return x + h

# 训练循环里：
_, loss = model(x, y)
loss = loss + model.aux_loss()          # 所有层的辅助损失之和；balance 为 "none" 或 "bias" 时是 0
```

### 6.5 代码检查

`code/moe/moe_checks.py` 几秒钟跑完：

```text
1. dispatch vs per-token loop: max abs diff 1.79e-07
2. aux loss formula at perfectly uniform f and P: 0.0100  (= alpha)
   two experts take everything, router agrees: 0.0200  (= 2 alpha)
3. capacity factor 1.0, skewed router: counts [100, 0, 100, 0], cap 50,
   dropped 100 of 200 assignments
4. model                         total     active
   dense 512                      3.05M    3.05M
   dense 2048                     8.36M    8.36M
   MoE 8x256 top-2                8.37M    3.06M
   MoE 15x128 top-3 + 1 shared    8.38M    3.07M
   Mixtral 8x7B: total 46.7B, active 12.9B
```

第 1 项说明按专家分组的实现和上面最小例子里的双重循环结果一致；第 4 项是[第 7 节](#7-实验)实验用到的模型，以及[第 3.3 节](#33-总参数和激活参数) Mixtral 的参数量。

## 7. 实验

本节把 MoE 层放进小 Llama，回答三个问题：同样的计算量下 MoE 是否更好；不做负载均衡会怎样，三种均衡方式有什么区别；细粒度专家加共享专家有什么效果。代码在 `code/moe/moe_exp.py`。

### 7.1 设置

沿用[从 GPT-2 到 Llama 第 9 节](/deep-learning/gpt2-to-llama/#9-实验在-tiny-shakespeare-上从-gpt-2-逐项换成-llama)的设置：Tiny Shakespeare，词表 1024 的 BPE 分词（见[LLM 基础第 4.2 节](/deep-learning/llm-basics/#42-bpe-的训练)），6 层、$$d = 192$$、6 个头的 Llama（RMSNorm、RoPE、SwiGLU、无偏置），batch $$32 \times 128$$，AdamW（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），学习率 $$10^{-3}$$，warmup（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）50 步后余弦下降，训练 600 步，dropout（见[神经网络基础第 3.3.3 节](/deep-learning/nn-basics/#333-dropout)）0.2。每 100 步在整个验证集上算一次损失，并统计每层每个专家分到的分配比例。

| 模型 | FFN | 总参数 | 激活参数 |
|---|---|---|---|
| 稠密，FFN 512 | 一个 SwiGLU，隐藏层 512（$$\approx 8d/3$$，Llama 的比例） | 305 万 | 305 万 |
| 稠密，FFN 2048 | 一个 SwiGLU，隐藏层 2048 | 836 万 | 836 万 |
| MoE 8×256 top-2 | 8 个专家，每个隐藏层 256，选 2 个 | 837 万 | 306 万 |
| MoE 15×128 top-3 + 1 共享 | 15 个路由专家 + 1 个共享专家，每个隐藏层 128，选 3 个 | 838 万 | 307 万 |

“稠密 512”就是 [Llama 篇第 9.1 节](/deep-learning/gpt2-to-llama/#91-逐项替换)的 Llama 去掉 GQA（6 个头各有自己的 K、V）：那里的最终模型用 GQA，276 万参数、验证损失 3.480；这里不用 GQA，K、V 投影每层多出约 5 万参数，共 305 万，验证损失 3.473，两者在换种子的波动范围内。本文的 MoE 模型同样不用 GQA，和“稠密 512”只差在 FFN 上。

两个 MoE 每个 token 激活的 FFN 隐藏层都是 512，和“稠密 512”计算量相同；总参数和“稠密 2048”相同。辅助损失的权重 $$\alpha = 0.01$$，偏置的更新速度 $$\gamma = 0.001$$（和 DeepSeek-V3 相同）。每个设置只跑一个种子；在 [Llama 篇](/deep-learning/gpt2-to-llama/#91-逐项替换)的同一套设置下，换种子带来的差别约 0.003。

### 7.2 稠密 vs MoE

<figure class="lm-fig">
<img src="/deep-learning/assets/moe/val_loss.png" alt="稠密和 MoE 模型的验证损失曲线">
<figcaption>验证损失（括号里是 600 步时的值）。图里有五条 MoE 曲线：除了下表的两个，另外三条是第 7.3 节的负载均衡消融（不处理、两种偏置）。五条几乎重合，都在两个稠密模型下面。</figcaption>
</figure>

| 模型 | 激活参数 | 验证损失（600 步） | 训练时间（CPU） |
|---|---|---|---|
| 稠密，FFN 512 | 305 万 | 3.473 | 5.9 分钟 |
| 稠密，FFN 2048 | 836 万 | 3.460 | 9.9 分钟 |
| MoE 8×256 top-2，辅助损失 | 306 万 | **3.398** | 6.5 分钟 |
| MoE 15×128 top-3 + 1 共享，辅助损失 | 307 万 | 3.401 | 7.5 分钟 |

- **同样的计算量，MoE 明显更好。** MoE 和“稠密 512”每个 token 的计算量相同，损失低 0.075，是换种子差别的 20 多倍。多出来的专家参数确实被用上了。
- **MoE 比“稠密 2048”还好一些，但不要从这里推广。** 在这个规模上，FFN 从 512 加宽到 2048 只降低了 0.013，说明这里的瓶颈不在 FFN 的宽度。论文里的一般结论是：总参数相同时稠密模型通常更好（但计算量是 MoE 的好几倍），激活参数相同时 MoE 更好 [[2]](#ref-2)。这个小实验只能可靠地说明后一点。
- **CPU 上 MoE 比同计算量的稠密模型慢约 10%。** 多出来的是路由、排序和按专家的 Python 循环。GPU 上要用分组矩阵乘法消掉这个开销；多卡时还要加上 all-to-all 的通信（[第 8 节](#8-训练和部署中的实际问题)）。

### 7.3 负载均衡

同一个 MoE 8×256 top-2，只换负载均衡的方式。下图是训练结束时，在整个验证集上每层（行）每个专家（列）分到的分配比例，完全均匀时每格是 12.5%：

<figure class="lm-fig">
<img src="/deep-learning/assets/moe/loads.png" alt="四种负载均衡设置下每层每个专家分到的分配比例">
<figcaption>每层每个专家的负载（%）。标题里的 max/mean 是最忙的专家的负载除以平均负载，对 6 层取平均，1.0 表示完全均匀。</figcaption>
</figure>

<figure class="lm-fig">
<img src="/deep-learning/assets/moe/imbalance.png" alt="训练过程中负载不均衡程度的变化">
<figcaption>训练过程中 max/mean 的变化。第 0 步是随机初始化的路由。</figcaption>
</figure>

| 负载均衡 | max/mean | 最少的专家 | 负载低于 3% 的专家（共 48 个） | 验证损失 |
|---|---|---|---|---|
| 不处理 | 2.67 | 0% | 7 | 3.409 |
| 辅助损失，$$\alpha = 0.01$$ | **1.21** | 10.4% | 0 | **3.398** |
| 偏置，$$\gamma = 0.001$$ | 1.72 | 2.9% | 2 | 3.412 |
| 偏置，$$\gamma = 0.01$$ | **1.13** | 10.3% | 0 | 3.415 |

- **不处理时，路由很快就不均衡了。** 第 100 步 max/mean 已经到 2.65，之后一直维持。第 3 层有两个专家的负载是 0，专家 1 在后三层都拿到约 40%。这就是[第 4.1 节](#41-路由坍塌)的路由坍塌，只是在 600 步内还没有坍塌到只剩一个专家。
- **辅助损失把负载压到接近均匀**，每个专家都在 10% 到 16% 之间，验证损失也是最低的。
- **$$\gamma = 0.001$$ 的偏置太慢。** 偏置每步最多变 0.001，600 步最多变 0.6，而路由分数之间的差距比这大，所以负载虽然一直在变均匀（从 2.48 降到 1.72），训练结束时还没到位。DeepSeek-V3 训练了上万亿 token、几十万步，这个速度是够的。把 $$\gamma$$ 调到 0.01 后，200 步时 max/mean 就降到 1.18，最后是 1.13，比辅助损失还均匀。
- **偏置没有带来更低的损失。** 无辅助损失方法的卖点是不给主损失加额外的梯度，但在这里两组偏置的损失（3.412、3.415）都比辅助损失（3.398）略高，差距是换种子差别的 5 倍左右。可能的原因是 $$\alpha = 0.01$$ 的辅助损失本来就很小，对主损失的干扰可以忽略，而偏置让被选中的专家在训练中频繁切换。论文 [[6]](#ref-6) 的优势是在 10 亿参数以上、上千亿 token 的规模上测出来的，这个小实验不足以复现。
- **在这个规模上，负载均衡对损失的影响很小。** 不处理时损失只高 0.011。原因是单卡上空闲的专家不浪费时间，而且 600 步还不足以坍塌到只剩一两个专家。负载均衡真正的价值在多卡上：不均衡时最忙的卡决定了整步的时间（[第 8.1 节](#81-专家并行和-all-to-all)）。

### 7.4 细粒度专家和共享专家

MoE 15×128 top-3 + 1 共享和 MoE 8×256 top-2 的总参数、激活参数都相同，验证损失 3.401 对 3.398，在这个规模上没有区别；负载同样均匀（max/mean 1.20）。DeepSeekMoE [[5]](#ref-5) 报告的收益来自几十亿参数、上千亿 token 的训练，专家要有足够多的数据才能“专一”起来；6 层、41 万训练 token 的小模型看不到这个效果。它在这里的代价是训练慢了约 15%（专家更多，循环次数更多）。

## 8. 训练和部署中的实际问题

小实验只能说明 MoE 层本身怎样工作。真实规模上，MoE 的主要难点在系统和训练稳定性上。

### 8.1 专家并行和 all-to-all

一个 MoE 模型的专家通常放不进一张卡。**专家并行**（expert parallelism）把不同的专家放在不同的卡上：每张卡先算自己那份 token 的路由，按[第 6.2 节](#62-按专家分组计算)的方法排好序，然后用一次 all-to-all 把每段 token 发到对应专家所在的卡上（all-to-all 是一种集合通信，见[大规模训练第 4.1 节](/deep-learning/large-scale-training/#41-集合通信)：$$n$$ 张卡中，每张卡都给其余每张卡发一段不同的数据，同时也从每张卡收一段，好比 $$n$$ 个人互相交换信件）；专家算完，再用一次 all-to-all 发回原来的卡，合并成输出（见[大规模训练第 8.4 节](/deep-learning/large-scale-training/#84-序列并行和上下文并行)）。

每个 MoE 层前后各一次 all-to-all，通信量和 token 数成正比，往往是 MoE 训练的主要开销。这也是负载均衡在多卡上格外重要的原因：一个专家过载，它所在的卡最晚算完，所有卡都要等它。DeepSeek-V3 还限制每个 token 最多发往 4 个节点，减少跨节点的通信 [[7]](#ref-7)。

### 8.2 显存和推理

MoE 省的是计算，不是显存：推理时所有专家都要装在显存里，因为下一个 token 可能用到任何一个。Mixtral 8x7B 的计算量和一个 13B 的稠密模型差不多，显存却要按 47B 准备（bf16 约 94 GB，即 87 GiB；训练时再加上梯度和优化器状态，见[大规模训练第 3.1 节](/deep-learning/large-scale-training/#31-显存账本)；部署时常用[量化](/deep-learning/efficient-inference/#6-量化)来压缩专家权重的显存占用）。

批量大小也会改变 MoE 的速度优势。生成时每步只有少数几个 token，几乎每个专家都至少被一个 token 选中，所有专家的权重都要从显存读一遍。这时速度受显存带宽限制（见[高效推理篇第 1.2 节](/deep-learning/efficient-inference/#12-为什么-decode-卡在显存带宽上)），读的字节数接近总参数，而不是激活参数。只有[批处理](/deep-learning/efficient-inference/#51-为什么要批处理)的 batch 足够大、每个专家分到很多 token 时，“只算激活参数”的优势才完全体现出来。

### 8.3 训练稳定性和微调

ST-MoE [[3]](#ref-3) 总结了大规模 MoE 的几个常见问题：

- **训练发散**：路由的 logits 变大后，bf16 下的 softmax 误差被放大，损失突然变大。对策是 router z-loss（[第 4.4 节](#44-router-z-loss)），以及路由的计算用 fp32。
- **微调过拟合**（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）：MoE 的参数多，而单个专家在微调数据上分到的 token 少，比同样激活参数的稠密模型更容易过拟合。常用的做法是微调时冻结专家、只训练其他部分，或者用更大的 dropout。
- **专家并不按“主题”分工**：Mixtral 的论文 [[4]](#ref-4) 分析了路由，发现专家的分工主要和语法、token 的类型有关（比如缩进、某些标点总是去同一个专家），而不是“数学专家”“生物专家”这样的领域划分。

### 8.4 真实模型的配置

| 模型 | 年份 | 总参数 / 激活 | 每层专家 | 每个 token | 负载均衡 |
|---|---|---|---|---|---|
| Switch-C [[2]](#ref-2) | 2021 | 1.6 万亿 / — | 2048 | 1 | 辅助损失 + 容量因子 |
| Mixtral 8x7B [[4]](#ref-4) | 2023 | 467 亿 / 129 亿 | 8 | 2 | 辅助损失 |
| DeepSeek-V3 [[7]](#ref-7) | 2024 | 6710 亿 / 370 亿 | 256 + 1 共享 | 8 + 1 | 偏置 + 很小的序列级辅助损失 |
| Qwen3-235B-A22B | 2025 | 2350 亿 / 220 亿 | 128 | 8 | 辅助损失 |
| Llama 4 Maverick | 2025 | 4000 亿 / 170 亿 | 128 + 1 共享 | 1 + 1 | — |

趋势很清楚：专家越来越多、越来越小，激活参数在总参数里的占比越来越低：Mixtral 约 28%，Qwen3-235B-A22B 约 9%，DeepSeek-V3 约 5.5%，Llama 4 Maverick 约 4.3%。DeepSeek-V3 的前 3 层、Llama 4 Maverick 的一半层仍然是稠密 FFN，不是每一层都换成 MoE。

## 9. 总结

| 环节 | 做法 | 要点 |
|---|---|---|
| 结构 | 每层的 FFN 换成 $$E$$ 个并列的 SwiGLU 专家 + 一个线性路由 | 注意力、残差、RMSNorm 不变 |
| 路由 | $$s = W_r x$$，取分数最高的 $$k$$ 个专家 | 选专家没有梯度，门控值有 |
| 门控 | 在选中的 $$k$$ 个分数上 softmax，$$y = \sum g_i E_i(x)$$ | $$k = 1$$ 时要先 softmax 再取 top-1，否则门控值恒为 1 |
| 参数 | 总参数决定显存，激活参数决定每个 token 的计算 | Mixtral 467 亿 / 129 亿 |
| 负载均衡 | 辅助损失 $$\alpha E \sum f_i P_i$$；或只在选专家时加偏置 $$b_i$$ | 不处理时路由会坍塌 |
| 容量 | 每个专家最多 $$C$$ 个分配，超出的丢弃 | 新模型多为 dropless |
| 细粒度 + 共享 | 专家切小、多选几个；少数专家每个 token 都算 | 组合更多，公共知识不重复学 |
| 实现 | 按专家排序，每个专家对自己那段一次算完，`index_add_` 合并 | 多卡时排序后接 all-to-all |
| 本文实验 | Tiny Shakespeare 上的 6 层小 Llama：同计算量下 MoE 损失低 0.075；不均衡时最忙专家的负载是平均的 2.7 倍，辅助损失压到 1.2 倍 | 单个种子、小规模，只能可靠地说明同计算量下的比较 |

## 10. 自检

1. MoE 层替换的是 Transformer 的哪一部分？注意力为什么一般不换？
2. 背景的数值例子里，分数是 $$(2.0, 0.5, 1.0, -1.0)$$、top-2，门控值是多少？哪些专家不计算？
3. 选专家的 top-k 操作不可导，路由网络的参数是怎样得到梯度的？
4. 为什么 $$k = 1$$ 时不能“先 top-k 再 softmax”？Switch Transformer 怎样处理？
5. Mixtral 8x7B 为什么总参数是 467 亿，而不是 $$8 \times 70$$ 亿？激活参数 129 亿是怎么来的？
6. 什么是路由坍塌？为什么不加约束时容易发生？
7. 辅助损失 $$\alpha E \sum_i f_i P_i$$ 中，$$f_i$$ 和 $$P_i$$ 哪个有梯度？完全均匀时损失是多少？
8. 无辅助损失的偏置方法里，偏置为什么只加在选专家的分数上，而不加在门控值上？
9. 容量因子取 1.0 时，超出容量的 token 会怎样？
10. 细粒度专家在计算量不变的前提下改变了什么？共享专家想解决什么问题？
11. 实现里合并专家输出时为什么用 `index_add_`？门控值为什么乘在输出上？
12. MoE 推理时为什么省计算却不省显存？batch 很小时激活参数少的优势为什么体现不出来？

<details markdown="1">
<summary>参考答案</summary>

1. 替换 FFN（SwiGLU）。FFN 占了大部分参数，而且对每个 token 独立计算，天然适合“不同 token 用不同参数”；注意力要在 token 之间交互，所有 token 需要用同一套 $$Q, K, V$$ 投影，拆成专家没有自然的含义。
2. 选专家 1 和专家 3；$$g_1 = e^{2}/(e^{2} + e^{1}) = 0.731$$，$$g_3 = 0.269$$。专家 2 和 4 不计算。
3. 门控值 $$g_i$$ 是分数的可微函数（softmax），输出 $$y = \sum g_i E_i(x)$$，损失对 $$g_i$$ 有梯度，经过 softmax 传到 $$s$$，再传到 $$W_r$$。选中的专家输出有用，它的分数就被调高；辅助损失还会通过 $$P_i$$ 给路由额外的梯度。
4. 在一个分数上做 softmax 结果恒为 1，对分数没有梯度，路由学不到东西。Switch 先在全部专家上 softmax，再取最大的那个，门控值是这个专家的概率，小于 1，可以求导。
5. 只有 FFN 被复制成 8 个专家，注意力、embedding、输出层是共用的。每层注意力约 4194 万，32 层 13.4 亿；一个专家 1.76 亿，每层 8 个、32 层共 451 亿；加上 embedding 和输出层 2.6 亿，总共 467 亿。激活参数只算每层 2 个专家：$$32 \times 2 \times 1.76$$ 亿 $$\approx 113$$ 亿，加上共用部分 16 亿，共 129 亿。
6. 路由把大部分 token 送给少数几个专家，其余专家几乎不被使用。原因是正反馈：被选多的专家训练得更好，路由更愿意选它；被选少的专家得不到训练，更不会被选。
7. $$f_i$$ 是数出来的比例，没有梯度；$$P_i$$ 是 softmax 概率的平均，有梯度。完全均匀时 $$f_i = P_i = 1/E$$，损失是 $$\alpha E \cdot E \cdot (1/E)^2 = \alpha$$。
8. 偏置只用来决定“谁被选中”，让负载变均匀；门控值仍由原始分数决定，所以偏置不改变被选中的专家之间的权重，也不进入反向传播，不会给语言模型的损失加额外的梯度。
9. 每个专家只保留排在前面的 $$C = Nk/E$$ 个分配，其余的被丢弃：这个 token 在这个专家上不计算，这一份输出为 0，只剩残差连接（如果它的另一个专家没被丢，还有那一份）。
10. 细粒度专家把专家切小、选的个数相应增加，总参数和计算量不变，但可选的组合大大增多（16 选 2 是 120 种，64 选 8 约 44 亿种），专家可以更专一。共享专家让每个 token 都经过固定的几个专家，专门学公共知识，避免多个路由专家各自重复学习这些内容。
11. 一个 token 的 $$k$$ 份输出落在不同专家的段里，合并时要把它们加起来，`index_add_` 在下标重复时会全部累加。门控值乘在输出上，$$y = \sum g_i E_i(x)$$，梯度才能正确地传到路由；乘在输入上 $$E_i(g_i x)$$ 是另一个函数，也不是 MoE 的定义。
12. 下一个 token 可能用到任何专家，所以所有专家都要常驻显存。batch 很小时，几乎每个专家都至少被一个 token 选中，每一步要从显存读出几乎全部专家的权重，速度受带宽限制，读的量接近总参数；只有 batch 大时，每个专家的权重读一次能服务很多 token，计算量少的优势才体现出来。

</details>

## 11. 要点回顾

- **MoE 是什么？** 把 FFN 换成 $$E$$ 个专家和一个路由，每个 token 只算 $$k$$ 个专家。参数随 $$E$$ 增长，计算随 $$k$$ 增长。
- **门控怎么算？** 路由打分 $$s = W_r x$$，取前 $$k$$ 个，在它们之间 softmax 得到门控值，输出是专家输出的加权和。梯度经过门控值传给路由。
- **总参数和激活参数？** 前者决定显存，后者决定计算。Mixtral 8x7B 是 467 亿和 129 亿，因为只有 FFN 被复制。
- **为什么要负载均衡？** 路由有“强者越强”的正反馈，会坍塌到少数专家；多卡时负载不均还会让最忙的卡拖慢所有卡。
- **怎样均衡？** Switch 的辅助损失 $$\alpha E \sum f_i P_i$$；容量因子加丢弃；z-loss 控制 logits 的大小；DeepSeek-V3 只在选专家时加一个按负载调整的偏置，不经过梯度。
- **DeepSeekMoE 改了什么？** 专家切小、多选几个（组合更多），再加每个 token 都用的共享专家（公共知识不重复学）。
- **怎样实现？** 按专家排序，每个专家对自己那一段一次算完，`index_add_` 合并；GPU 上是分组矩阵乘法，多卡上前后各一次 all-to-all。
- **代价是什么？** 显存按总参数算；小 batch 推理时受带宽限制；通信、训练稳定性和微调都比稠密模型难。
- **易错点**：$$k = 1$$ 时不能先 top-k 再 softmax；合并专家输出要用 `index_add_` 累加；门控值乘在专家的输出上；偏置不参与反向传播；激活参数少不等于显存少。
