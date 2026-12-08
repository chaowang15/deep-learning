---
date: 2026-12-02 13:30:00 -0800
updated: 2026-12-07 14:35:00 -0800
tags: [Transformer, GPT, LLM]
keywords: >-
  GPT-2, llm.c, backpropagation, manual backward pass, vector-Jacobian product, VJP, softmax Jacobian, cross-entropy backward, GELU backward, LayerNorm backward, causal self-attention backward, residual stream gradient, embedding scatter-add, weight tying gradient, gradient check, NumPy.
summary: >-
  像 llm.c 一样不用 PyTorch autograd，亲手推导并写出 GPT-2 每一层的反向传播：统一的前向缓存与向量-雅可比积接口、softmax 与交叉熵、GELU、LayerNorm、因果自注意力、残差流和共享权重的 embedding。用纯 NumPy 实现完整 GPT 的前向与反向，逐层和 PyTorch autograd 对照到 10⁻¹⁶，并用手写梯度从头训练一个小模型验证轨迹完全重合。
layout: note
title: "GPT-2 手写反向传播：不用 autograd 训练 GPT"
description: "Hand-written backward pass for GPT-2 in pure NumPy (llm.c style): vector-Jacobian product interface, cross-entropy + softmax, GELU, LayerNorm, causal self-attention, residual connections and weight-tied embeddings, verified against PyTorch autograd to 1e-16."
---

<style>
.gpt-fig{margin:1.4em 0}
.gpt-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.gpt-fig img{width:100%;height:auto;display:block;max-width:780px;margin:0 auto;border:1px solid #eaecf0;border-radius:6px}
.gpt-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.gpt-fig svg .sm{font-size:11px;fill:#667085}
.gpt-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#475467}
.gpt-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# GPT-2 手写反向传播：不用 autograd 训练 GPT

[GPT-2 从零实现](/deep-learning/gpt2-from-scratch/)把 GPT-2 的前向模型、数据流水线和训练循环都写了一遍，但梯度完全交给了 PyTorch 的 autograd（自动求导，见[神经网络基础第 2.3.2 节](/deep-learning/nn-basics/#232-autograd-的几个行为)）。本文把 GPT-2 每一层的**反向传播**也亲手写出来：从输出往输入逐层推导公式、用纯 NumPy 实现，再逐层和 autograd 对照，最后完全不用 autograd 训练一个小模型。这正是 Karpathy 的 llm.c [[3]](#ref-3) 的做法——完整代码在仓库的 `code/llm/gpt2_numpy.py`。

## 参考资料

本文的模块结构与符号沿用 [GPT-2 从零实现](/deep-learning/gpt2-from-scratch/)，手动反向传播的整体组织参考 llm.c [[3]](#ref-3)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文（GPT-2）**：Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- <a id="ref-2"></a>**[2] nanoGPT**：Andrej Karpathy. [nanoGPT](https://github.com/karpathy/nanoGPT)。本文对照的 PyTorch 前向实现与参数命名同它一致。
- <a id="ref-3"></a>**[3] 用 C / CUDA 手写前向与反向（llm.c）**：Andrej Karpathy. [llm.c](https://github.com/karpathy/llm.c)。不依赖 PyTorch，逐层写出 GPT-2 的前向和反向 kernel。
- <a id="ref-4"></a>**[4] 手推反向传播的视频课程（Neural Networks: Zero to Hero）**：Andrej Karpathy. [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)。其中 *Building makemore Part 4: Becoming a Backprop Ninja* 手推了 softmax + 交叉熵的 `dlogits = probs - one_hot`。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 为什么要手写反向传播；它如何连接显存、autograd 和融合算子 |
| 2 | 符号约定 | 上游梯度 $$\bar a$$、张量形状与缓存记号 |
| 3 | 每一层的接口 | 向量-雅可比积（VJP）；前向存缓存、反向收梯度；线性层反向 |
| 4 | softmax + 交叉熵 | 一般 softmax 反向与交叉熵特例 $$p - \text{onehot}$$；输出层与权重共享 |
| 5 | GELU | tanh 近似的逐元素求导 |
| 6 | LayerNorm | 直接、均值、方差三条路径；减去 $$\operatorname{mean}(g)$$ 与沿 $$\hat x$$ 投影 |
| 7 | 因果自注意力 | 矩阵乘法、逐行 softmax 反向与因果掩码位置的零梯度 |
| 8 | 残差和 embedding | 残差复制梯度、分叉汇合相加；embedding 的 `np.add.at` scatter-add |
| 9 | 拼成整个 GPT 并对照 | 逐层与 autograd 对照（误差 $$10^{-16}$$）；纯 NumPy 训练 300 步曲线完全重合 |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **反向传播基础**：计算图、链式法则与两层 MLP 的手推反向，见[神经网络基础第 2.3.1 节](/deep-learning/nn-basics/#231-计算图和链式法则)；标量 autograd 见[第 2.3.4 节](/deep-learning/nn-basics/#234-从零实现一个最小的-autograd)。
- **GPT-2 前向结构**：因果自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）、MLP、pre-LN Block、embedding 与输出层权重共享，见 [GPT-2 篇](/deep-learning/gpt2-from-scratch/)第 3–6 节。
- **雅可比矩阵**：向量对向量的导数定义，见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)。

## 1. 背景

### 1.1 为什么要手写反向传播

反向传播（backpropagation）是用链式法则从损失出发、逐层往回计算梯度的算法。两层 MLP 的例子里只有线性层、ReLU 和交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)），梯度几乎能一眼写出；但 GPT-2 里还有三种运算没有出现过：**LayerNorm**（每个位置的向量减均值、除以标准差，各维彼此耦合，见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）、**注意力里的 softmax**（每一行的概率互相耦合，且后面接的不是交叉熵而是矩阵乘法，见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）和 **GELU**（tanh 近似的复合函数，见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)）。

实际训练当然用 autograd，亲手把它们写一遍的意义在于三件事：

1. **知道 autograd 在做什么。** 调用 `loss.backward()` 时，PyTorch 为每个运算调用的正是下面这样的反向函数。写过一遍，就清楚梯度在每一层是怎样流动、在哪里分叉和汇合的。
2. **理解显存从哪里来。** 反向时每一层都要用到前向的中间结果（例如 LayerNorm 的归一化输出、注意力的概率矩阵），所以前向必须把它们存下来。这些“缓存”就是训练时**激活值**（activation）占用的显存，它随 batch、序列长度和层数增长；[大规模训练篇第 3.4 节](/deep-learning/large-scale-training/#34-激活重计算)的激活重计算，就是不存一部分缓存、反向时重新算一遍。
3. **能写高效的融合算子。** FlashAttention（见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention)）、llm.c [[3]](#ref-3) 的 CUDA kernel 都要自己写反向，因为它们把多个运算合成一个，autograd 无法自动处理。

### 1.2 读完应该知道什么

读完本文应该清楚：为什么反向传播从不构造雅可比矩阵，只算向量-雅可比积；前向为什么要存缓存，以及每层缓存分别是什么；softmax + 交叉熵、GELU、LayerNorm、因果自注意力、残差（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）和共享权重的 embedding 的反向公式怎么推、怎么写成纯 NumPy 代码并和 PyTorch 对齐到 $$10^{-16}$$。

下面先在[第 2 节](#2-符号约定)约定符号，[第 3 节](#3-每一层的接口前向存缓存反向收梯度)定下每一层统一的接口，再从输出往输入依次推导[交叉熵](#4-softmax--交叉熵)、[GELU](#5-gelu)、[LayerNorm](#6-layernorm)、[注意力](#7-因果自注意力)以及[残差和 embedding](#8-残差和-embedding梯度的分叉与汇合)，最后在[第 9 节](#9-拼成整个-gpt和-autograd-对照)拼成完整的 GPT 和 autograd 逐个参数对照并从头训练。

## 2. 符号约定

| 符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$\mathcal{L}$$ | 标量训练损失（平均交叉熵） | `loss` | 标量 |
| $$\bar a$$ | $$\partial\mathcal{L}/\partial a$$（损失对任意张量 $$a$$ 的梯度） | `da` | 与 $$a$$ 相同 |
| $$B, T, d$$ | batch 大小、序列长度、隐藏维度 | `B, T, d` | 整数 |
| $$h, d_h$$ | 注意力头数、每头维度（$$d = h\,d_h$$） | `h, dh` | 整数 |
| $$V$$ | 词表大小 | `V` | 整数 |
| $$z, p$$ | logits 与 softmax 概率 | `logits, probs` | `[B, T, V]` |
| $$\hat x, r$$ | LayerNorm 的归一化结果与标准差倒数 $$1/\sqrt{\sigma^2+\epsilon}$$ | `xhat, r` | `[B, T, d]` / `[B, T, 1]` |
| $$S, P, M$$ | 注意力分数、注意力权重矩阵、因果掩码 | `S, P, mask` | `[B, h, T, T]` |
| $$W_E$$ | token embedding 与输出层共享的权重矩阵 | `wte` | `[V, d]` |

## 3. 每一层的接口：前向存缓存，反向收梯度

**向量-雅可比积。** 链式法则 $$\frac{\partial\mathcal{L}}{\partial x} = \frac{\partial\mathcal{L}}{\partial y}\frac{\partial y}{\partial x}$$ 中，$$\partial y/\partial x$$ 是**雅可比矩阵**（第 $$(i, j)$$ 个元素是 $$\partial y_i/\partial x_j$$，见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)）。GPT-2 的 logits（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)） 有 $$B \times T \times V$$ 个元素，雅可比矩阵大得根本存不下。好在从来不需要它本身，只需要“上游梯度乘以雅可比”这个乘积，即**向量-雅可比积**（vector-Jacobian product）。每一层的反向函数就是直接写出这个乘积的公式，不构造矩阵。

记号：对任意张量 $$a$$，用 $$\bar a$$ 表示 $$\partial\mathcal{L}/\partial a$$，形状和 $$a$$ 相同（代码里写作 `da`）。于是每一层是一对函数：

| 函数 | 输入 | 输出 |
|---|---|---|
| `*_forward` | 层的输入 $$x$$、参数 | 输出 $$y$$，缓存 `cache`（反向要用的中间结果） |
| `*_backward` | 上游梯度 $$\bar y$$、`cache` | 输入梯度 $$\bar x$$，参数梯度 |

**线性层**是最简单的例子。$$y = xW^\top + b$$，其中 $$x$$ 的形状是 $$[B, T, d_{\text{in}}]$$，$$W$$ 是 `nn.Linear` 的布局 $$[d_{\text{out}}, d_{\text{in}}]$$。把 $$B \times T$$ 个位置展平成 $$N = BT$$ 行后，它就是[神经网络基础第 2.3.1 节](/deep-learning/nn-basics/#231-计算图和链式法则)表格里的两条规则：

<span id="eq-1"></span>

$$
\bar x = \bar y\,W,\qquad
\bar W = \bar y^\top x,\qquad
\bar b = \sum_{n=1}^{N}\bar y_n
\tag{1}
$$

这里 $$\bar y^\top x$$ 是 $$[d_{\text{out}}, N] \times [N, d_{\text{in}}]$$，对所有位置求和：同一个 $$W$$ 作用在每个位置上，每个位置都贡献一份梯度。

```python
def linear_forward(x, w, b):
    return x @ w.T + b, (x, w)                 # 缓存输入 x，反向算 dW 要用

def linear_backward(dy, cache):
    x, w = cache
    x2, dy2 = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])   # [N, ·]
    dw = dy2.T @ x2                            # 式 (1)：对所有位置求和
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

## 4. softmax + 交叉熵

**是什么。** 损失是所有 $$N = BT$$ 个位置的交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）的平均。对一个位置，logits $$z \in \mathbb{R}^V$$，$$p = \operatorname{softmax}(z)$$，目标 token 是 $$y$$：

$$
\ell = -\log p_y,\qquad p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

**先推 softmax 的雅可比。** softmax 的每个输出都依赖所有输入（分母里有所有 $$z_j$$），所以它不是逐元素运算。对 $$p_i = e^{z_i}/S$$（$$S = \sum_k e^{z_k}$$）用商的求导法则：

$$
\begin{aligned}
\frac{\partial p_i}{\partial z_j}
&= \frac{\mathbb{1}[i=j]\,e^{z_i}S - e^{z_i}e^{z_j}}{S^2} \\
&= p_i\big(\mathbb{1}[i=j] - p_j\big).
\end{aligned}
$$

因此给定上游梯度 $$\bar p$$，按链式法则对所有输出 $$i$$ 求和：

<span id="eq-2"></span>

$$
\begin{aligned}
\bar z_j
&= \sum_i \bar p_i\,\frac{\partial p_i}{\partial z_j}
= \sum_i \bar p_i\,p_i\big(\mathbb{1}[i=j] - p_j\big) \\
&= \bar p_j\,p_j - p_j\sum_i \bar p_i\,p_i
= p_j\Big(\bar p_j - \sum_i \bar p_i\,p_i\Big).
\end{aligned}
\tag{2}
$$

即“每个元素的梯度减去它们按 $$p$$ 加权的平均，再乘以 $$p$$”。[第 7 节](#7-因果自注意力)的注意力会直接用到这个公式。

**再接上交叉熵。** $$\ell = -\log p_y$$ 只依赖 $$p_y$$，所以 $$\bar p_i = -\mathbb{1}[i=y]/p_y$$。代入式 (2)：$$\sum_i \bar p_i p_i = -1$$，于是 $$\bar z_j = p_j\big(-\mathbb{1}[j=y]/p_j + 1\big) = p_j - \mathbb{1}[j=y]$$。对 $$N$$ 个位置取平均，再除以 $$N$$：

<span id="eq-3"></span>

$$
\bar z = \frac{1}{N}\big(p - \operatorname{onehot}(y)\big)
\tag{3}
$$

这和[神经网络基础第 2.3.1 节](/deep-learning/nn-basics/#231-计算图和链式法则)分类问题的结论相同，只是这里的“样本”是 $$B \times T$$ 个位置。实现时把 softmax 和交叉熵合在一起算，直接用式 (3)，既省去 $$1/p_y$$ 这个在 $$p_y$$ 很小时数值不稳定的中间量，也不用存 $$V$$ 维的 $$\bar p$$。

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
    dlogits[np.arange(B * T), targets.reshape(-1)] -= 1.0      # 式 (3)：p - onehot
    return (dlogits / (B * T)).reshape(B, T, V)                # 除以位置数 N = BT
```

**式 (3) 的力学直觉。** 把 $$p - \operatorname{onehot}(y)$$ 看成作用在 logits 上的一组“力”：正确类别那一项是 $$p_y - 1 \le 0$$，梯度下降会**拉高**它的 logit；其余每一项是 $$p_j \ge 0$$，会**压低**对应的 logit。两个性质一眼就能看出来：

1. **每一行梯度的和恒为 0。** $$\sum_j (p_j - \mathbb{1}[j=y]) = 1 - 1 = 0$$，所以对正确答案的拉力恰好等于对所有错误答案的推力之和，logits 整体的平移不会改变损失（和 softmax 对平移不变一致）。例如 $$p = (0.7, 0.2, 0.1)$$、正确类是第 0 类时梯度是 $$(-0.3,\ +0.2,\ +0.1)$$，拉 0.3，推 0.2 + 0.1。
2. **力的大小就是“错得多离谱”。** 正确类的拉力大小是 $$1 - p_y$$。模型极其自信地猜错（$$p_y \to 0$$，如正确类是第 2 类，$$p = (0.7, 0.2, 0.1)$$ 的梯度是 $$(+0.7,\ +0.2,\ -0.9)$$），拉力和推力都接近最大，纠正得最用力；当 $$p_y \to 1$$ 时，整行梯度几乎为 0，已经学会的位置不再浪费更新。这也是交叉熵比均方误差更适合分类的原因之一：均方误差的梯度还要乘以 softmax 的导数 $$p(1-p)$$，在“自信地猜错”时反而趋近于 0，推不动。这个直觉在 Karpathy 的 *Becoming a Backprop Ninja* 里同样是手推 `dlogits` 的核心 [[4]](#ref-4)。

**输出层和权重共享。** logits 是 $$z = \tilde x\,W_E^\top$$（$$\tilde x$$ 是最终 LayerNorm 的输出，见[GPT-2 篇第 6.1 节](/deep-learning/gpt2-from-scratch/#61-embedding权重共享和前向)）。按式 (1)，$$\bar{\tilde x} = \bar z\,W_E$$，输出层对 $$W_E$$ 的梯度是 $$\bar z^\top \tilde x$$。因为 $$W_E$$ 同时是 token embedding，它在输入端还会收到一份梯度（[第 8 节](#8-残差和-embedding梯度的分叉与汇合)），两份**相加**才是 $$W_E$$ 的总梯度。

## 5. GELU

**是什么。** GELU 是 MLP 中间的激活函数（见[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)），GPT-2 用它的 tanh 近似（[GPT-2 篇第 5.1 节](/deep-learning/gpt2-from-scratch/#51-mlp)）。它逐元素作用，所以雅可比是对角矩阵，反向就是“上游梯度乘以导数”：$$\bar u = \bar y \odot \mathrm{GELU}'(u)$$。

**求导。** 记 $$c = \sqrt{2/\pi}$$，$$s(u) = c\,(u + 0.044715\,u^3)$$，$$t = \tanh s(u)$$，则 $$\mathrm{GELU}(u) = \tfrac12 u(1+t)$$。用乘积法则，以及 $$\tanh' = 1 - \tanh^2$$：

<span id="eq-4"></span>

$$
\mathrm{GELU}'(u) = \tfrac12(1+t) + \tfrac12\,u\,(1-t^2)\,c\,(1 + 3\times0.044715\,u^2)
\tag{4}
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
    return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * ds_dx)   # 式 (4)
```

## 6. LayerNorm

**是什么。** LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）对每个位置的 $$d$$ 维向量单独归一化，再做逐维的缩放和平移。对一个位置的向量 $$x \in \mathbb{R}^d$$：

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
\begin{aligned}
\frac{\partial\hat x_i}{\partial x_j}
&= r\Big(\mathbb{1}[i=j] - \frac1d\Big) - (x_i-\mu)\frac{r^3(x_j-\mu)}{d} \\
&= r\Big(\mathbb{1}[i=j] - \frac1d - \frac{\hat x_i\hat x_j}{d}\Big).
\end{aligned}
$$

三项分别对应直接路径、均值路径和方差路径。最后按 $$\bar x_j = \sum_i g_i\,\partial\hat x_i/\partial x_j$$ 逐项求和并把 $$\frac{1}{d}\sum_i$$ 写成平均值：

$$
\begin{aligned}
\bar x_j
&= \sum_i g_i\,r\Big(\mathbb{1}[i=j] - \frac1d - \frac{\hat x_i\hat x_j}{d}\Big) \\
&= r\Big(g_j - \frac1d\sum_i g_i - \hat x_j\cdot\frac1d\sum_i g_i\hat x_i\Big).
\end{aligned}
$$

写成向量形式即：

<span id="eq-5"></span>

$$
\bar x = r\Big(g - \operatorname{mean}(g) - \hat x\odot\operatorname{mean}(g\odot\hat x)\Big),\qquad g = \bar y\odot\gamma
\tag{5}
$$

其中 $$\operatorname{mean}$$ 是对这个位置的 $$d$$ 维求平均，得到一个标量。式 (5) 有直观的含义：归一化后的向量均值为 0、方差为 1，这两个约束把梯度里“整体平移”（减 $$\operatorname{mean}(g)$$）和“沿 $$\hat x$$ 方向缩放”（减最后一项）的分量去掉了，因为这两种改动会被归一化抵消，对输出没有影响。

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
    dx = rstd * (g - g.mean(-1, keepdims=True)                 # 式 (5)
                 - xhat * (g * xhat).mean(-1, keepdims=True))
    return dx, dw, db
```

## 7. 因果自注意力

**是什么。** 注意力层（[GPT-2 篇第 4 节](/deep-learning/gpt2-from-scratch/#4-因果自注意力)，[GPT-2 篇式 (2)](/deep-learning/gpt2-from-scratch/#eq-2)）在 `c_attn` 之后、`c_proj` 之前的部分没有参数，只有矩阵乘法、掩码和 softmax。对一个头，记 $$s = 1/\sqrt{d_h}$$ 为缩放因子，$$M$$ 为因果掩码（未来位置为 $$-\infty$$，其余为 0，见[LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)）：

$$
S = s\,QK^\top + M,\qquad P = \operatorname{softmax}(S)\ \text{（按行）},\qquad Y = PV
$$

形状：$$Q, K, V, Y$$ 是 $$[T, d_h]$$，$$S, P$$ 是 $$[T, T]$$。代码里对 batch 和头的维度一起批量计算。

**推导。** 从后往前三步，每步都是已有的规则：

1. $$Y = PV$$ 是矩阵乘法，按式 (1) 的同一规则：$$\bar P = \bar Y V^\top$$，$$\bar V = P^\top \bar Y$$。
2. $$P = \operatorname{softmax}(S)$$ 按行进行，每一行用[式 (2)](#eq-2)：$$\bar S = P \odot \big(\bar P - \operatorname{rowsum}(\bar P \odot P)\big)$$。
3. $$S = s\,QK^\top + M$$：$$M$$ 是常数，没有梯度；$$\bar Q = s\,\bar S K$$，$$\bar K = s\,\bar S^\top Q$$。

<span id="eq-6"></span>

$$
\bar V = P^\top\bar Y,\qquad
\bar S = P\odot\big(\bar Y V^\top - \operatorname{rowsum}(\bar Y V^\top \odot P)\big),\qquad
\bar Q = s\,\bar S K,\qquad
\bar K = s\,\bar S^\top Q
\tag{6}
$$

**掩码不用单独处理。** 被掩码的位置 $$P_{ij} = 0$$，式 (6) 里 $$\bar S_{ij}$$ 前面乘了 $$P_{ij}$$，自动为 0：梯度不会流向未来的位置。$$\bar K$$ 的第 $$j$$ 行也只收到来自 $$i \ge j$$ 的查询的梯度，正好对应“位置 $$j$$ 只被它之后的位置看到”。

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
    dp = dy @ v.transpose(0, 1, 3, 2)                          # 式 (6)：dP = dY V^T
    dv = p.transpose(0, 1, 3, 2) @ dy                          #         dV = P^T dY
    ds = p * (dp - (dp * p).sum(-1, keepdims=True))            # 式 (2)，逐行
    ds *= scale
    dq = ds @ k                                                # dQ = s dS K
    dk = ds.transpose(0, 1, 3, 2) @ q                          # dK = s dS^T Q
    merge = lambda a: a.transpose(0, 2, 1, 3).reshape(B, T, h * hd)
    return np.concatenate([merge(dq), merge(dk), merge(dv)], axis=-1)   # split 的反向
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 4–7 行（前向拆头）**：`np.split(qkv, 3, axis=-1)` 拆出 $$Q, K, V$$，再 `reshape + transpose` 到 `[B, h, T, hd]`，以便对所有头批量做矩阵乘法。
- **第 9–12 行（因果掩码与缓存）**：上三角位置填 `-np.inf` 让未来位置概率严格为 0；返回缓存 `(q, k, v, p, scale)`，其中 `p` 占 $$O(BhT^2)$$ 显存，是训练激活值的大头。
- **第 17–25 行（反向顺序）**：严格按前向逆序展开：先拆头还原 `dy`，由 `Y = PV` 算 `dp`、`dv`，再按式 (2) 逐行过 softmax 反向得 `ds`，乘回 `scale` 后由 `QK^T` 算 `dq`、`dk`，最后合并各头并 `concatenate` 还原为 `dqkv`。

</details>

**缓存的大小。** 反向需要整个概率矩阵 $$P$$，形状 $$[B, h, T, T]$$，随序列长度平方增长。GPT-2 124M 在 $$B = 8$$、$$T = 1024$$ 时，每层的 $$P$$ 有 $$8 \times 12 \times 1024^2 \approx 10^8$$ 个数，fp32 是 400 MB，12 层就是 4.8 GB。FlashAttention（见[高效推理第 4 节](/deep-learning/efficient-inference/#4-flashattention)）不存 $$P$$，只存每一行 softmax 的归一化常数，反向时分块重新算出 $$P$$，用多一点计算换掉了这块显存。

## 8. 残差和 embedding：梯度的分叉与汇合

**残差。** 前向 $$x_{\text{out}} = x + f(x)$$ 中，加法对两个输入的导数都是 1，所以 $$\bar x_{\text{out}}$$ **原样复制**给两条路：一份直接给 $$x$$，一份进入子层 $$f$$ 往回传。$$f$$ 那条路传回 $$x$$ 时，两份梯度相加：

$$
\bar x = \bar x_{\text{out}} + \Big(\frac{\partial f}{\partial x}\Big)^{\!\top}\bar x_{\text{out}}
$$

第一项不经过任何层、不会被缩小，这就是梯度能沿残差流直接传到第一层的原因（[GPT-2 篇第 5.2 节](/deep-learning/gpt2-from-scratch/#52-blockpre-ln-和残差流)）。

**embedding。** 前向 $$x^{(0)}_{b,t} = W_E[x_{b,t}] + W_P[t]$$ 是查表。查表的反向是“按下标加回去”（scatter-add）：

$$
\bar W_E[v] \mathrel{+}= \sum_{(b,t):\,x_{b,t}=v} \bar x^{(0)}_{b,t},\qquad
\bar W_P[t] = \sum_b \bar x^{(0)}_{b,t}
$$

同一个 token 在 batch 里出现多次，它那一行就收到多份梯度，要累加。NumPy 里必须用 `np.add.at(dW, idx, dx)`：写成 `dW[idx] += dx` 时，重复的下标只会生效一次，梯度会少算。没有出现在 batch 里的 token，embedding 这一份梯度为 0，但由于权重共享，输出层那一份（[第 4 节](#4-softmax--交叉熵)）对所有 $$V$$ 行都不为 0。

## 9. 拼成整个 GPT，和 autograd 对照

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
    dlogits = cross_entropy_backward(cce)            # 式 (3)
    V, C = W_E.shape
    # W_E 的第一份梯度：来自输出层
    G["transformer.wte.weight"] += dlogits.reshape(-1, V).T @ xf.reshape(-1, C)
    dx = ln_back(dlogits @ W_E, cf, "transformer.ln_f")
    for l in reversed(range(n_layer)):
        h = f"transformer.h.{l}."
        c1, c2, c3, c4, c5, c6, c7, c8 = caches[l]
        # 残差 2：dx 原样进入 MLP 分支，算完再和直连的 dx 相加
        dg = lin_back(dx, c8, h + "mlp.c_proj")
        df = gelu_backward(dg, c7)                   # 式 (4)
        dm = lin_back(df, c6, h + "mlp.c_fc")
        dx = dx + ln_back(dm, c5, h + "ln_2")        # 式 (5)
        # 残差 1
        dy = lin_back(dx, c4, h + "attn.c_proj")
        dqkv = attention_backward(dy, c3)            # 式 (6)
        da = lin_back(dqkv, c2, h + "attn.c_attn")
        dx = dx + ln_back(da, c1, h + "ln_1")
    # W_E 的第二份梯度：来自 embedding 查表，scatter-add
    np.add.at(G["transformer.wte.weight"], idx, dx)
    G["transformer.wpe.weight"][:T] += dx.sum(0)
    return loss, G
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 20–36 行（前向与缓存栈）**：每个 Transformer block 依次保存 8 份中间缓存 `(c1..c8)` 压入 `caches`，最终 LayerNorm 输出 `xf` 乘以权重共享的 `W_E.T` 得到 logits。
- **第 41–45 行（输出层梯度）**：先由 `cross_entropy_backward` 得 `dlogits`，把来自输出层的**第一份** `W_E` 梯度累加到 `G["transformer.wte.weight"]`，并把梯度传回 `ln_f`。
- **第 46–61 行（倒序反向与残差汇合）**：倒序弹出每层缓存，两个残差分支都写成 `dx = dx + ...` 保证直连梯度不丢失；离开第 0 层后，用 `np.add.at` 把来自 embedding 查表的**第二份** `W_E` 梯度累加进同一个张量，完成权重共享的梯度汇合。

</details>

**检查方法。** 用 float64，在同一组输入和随机的上游梯度下，比较手写梯度和 autograd 的结果，报告最大相对误差 $$\max\lvert a-b\rvert \,/\, \max\lvert b\rvert$$。float64 的舍入误差约为 $$10^{-16}$$，两边的运算顺序不同，误差在 $$10^{-15}$$ 以内就说明公式完全正确；公式错了，误差会在 $$10^{-2}$$ 以上。另外对 LayerNorm 和注意力再做一次有限差分（[神经网络基础第 2.3.1 节](/deep-learning/nn-basics/#231-计算图和链式法则)），它不依赖 PyTorch，误差约 $$10^{-10}$$ 是有限差分本身的精度。PyTorch 的初始化把偏置和 LayerNorm 的 $$\beta$$ 设成 0、$$\gamma$$ 设成 1，为了让检查也覆盖这些参数，先给它们加上随机扰动。

| 检查对象 | 方法 | 最大相对误差 |
|---|---|---|
| 线性层，式 (1) | vs autograd | $$1.2\times10^{-16}$$ |
| softmax + 交叉熵，式 (3) | vs autograd | $$1.4\times10^{-16}$$ |
| GELU，式 (4) | vs autograd | $$6.0\times10^{-16}$$ |
| LayerNorm，式 (5) | vs autograd / 有限差分 | $$5.2\times10^{-16}$$ / $$4.6\times10^{-10}$$ |
| 因果注意力，式 (6) | vs autograd / 有限差分 | $$2.6\times10^{-16}$$ / $$5.4\times10^{-10}$$ |
| 整个 GPT（2 层，28 个参数张量） | 损失 / 每个参数的梯度 vs autograd | 损失相同到小数点后 12 位 / 最差 $$6.6\times10^{-16}$$ |

下图左面板汇总了迷你 GPT-2（2 层、4 头、$$d=32$$、词表 64）各模块手写反向与 PyTorch autograd 的 float64 最大相对误差，右面板则按上面 `gpt_forward_backward` 实际保存的缓存拆解了 GPT-2 124M（FP32）在不同 $$(B, T)$$ 下的显存构成（脚本见 `code/llm/backprop_check_figs.py`）：

<figure class="gpt-fig">
<img src="/deep-learning/assets/gpt2-backprop/backprop_grad_and_mem.png" alt="GPT-2 手写反向逐模块梯度误差检验与 124M 训练显存拆解">
<figcaption>左：迷你 GPT-2 各模块（Embedding、LayerNorm、因果注意力、MLP+GELU、LM Head+交叉熵及整网 28 个参数中最差项）的手写反向与 PyTorch autograd 在 float64 下的最大相对误差，全部落在 10⁻¹⁵ 量级以内；右：GPT-2 124M（FP32）在不同 batch 与序列长度下的显存拆解，参数+梯度固定约 0.93 GB，随着 B 与 T 增大，前向缓存的激活值占比升至 93%（其中随 T² 增长的注意力概率矩阵 P 达 4.50 GB，LM Head 概率与 MLP 缓存亦占大头）。</figcaption>
</figure>

**用手写的梯度从头训练。** 梯度对了还不够直观，再做一个端到端的对照：同一个小 GPT（2 层、4 头、$$d = 64$$、词表 1024，17 万个参数），同样的初始化和同样的 batch（Tiny Shakespeare，$$B = 16$$、$$T = 64$$），一边用手写反向加 NumPy 写的 AdamW（[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)），一边用 autograd 加 `torch.optim.AdamW`，各训练 300 步。

| 步数 | 手写反向 + NumPy AdamW | autograd + PyTorch AdamW |
|---|---|---|
| 0 | 6.933802 | 6.933802 |
| 50 | 5.847140 | 5.847140 |
| 100 | 5.576322 | 5.576322 |
| 200 | 5.093182 | 5.093182 |
| 299 | 4.754815 | 4.754815 |

300 步里两边每一步的损失之差最大为 $$1.8\times10^{-15}$$，训练结束时两边参数之差的最大 Frobenius 范数（矩阵所有元素平方和再开方）为 $$2.4\times10^{-12}$$：两边走出的是同一条轨迹，只差浮点舍入。损失从 $$\ln 1024 = 6.93$$ 降到 4.75，模型确实在学习，只是比[GPT-2 篇第 12 节](/deep-learning/gpt2-from-scratch/#12-实验在-tiny-shakespeare-上训练小-gpt)的模型小、步数少。CPU 上 NumPy 版 300 步用了 53 秒，PyTorch 版 49 秒：这个规模下时间主要花在矩阵乘法上，两边调用的是同样的 BLAS 库，所以速度接近。模型变大、换到 GPU 上之后，速度主要取决于算子的实现，这正是 llm.c 手写 CUDA kernel 要解决的问题。

> **易错点**
>
> 1. **偏置和权重的梯度要对所有位置求和。** 线性层、LayerNorm 的参数作用在 $$B \times T$$ 个位置上，梯度是所有位置之和（[式 (1)](#eq-1)）。只对 batch 求和、忘了 $$T$$ 这一维，形状会报错；用错了 `axis`，形状可能碰巧对上。
> 2. **交叉熵除以 $$N = BT$$。** `F.cross_entropy` 默认对所有位置取平均，梯度里要除以 $$BT$$，不是 $$B$$。
> 3. **softmax 前减最大值。** 不减时 logits 稍大就 `exp` 溢出成 `inf`；减去每行最大值后结果不变（分子分母同乘 $$e^{-c}$$）。掩码用 $$-\infty$$ 时，减最大值也保证每行至少有一个 `exp(0) = 1`，不会出现 0/0。
> 4. **LayerNorm 的方差除以 $$d$$。** `np.var` 默认也是除以 $$d$$，但 `torch.var` 默认除以 $$d-1$$，混用会让前向就差一点。反向的式 (5) 有三项，漏掉最后一项（方差路径）时误差约 $$10^{-1}$$，梯度检查一眼就能发现。
> 5. **embedding 的反向要用 `np.add.at`。** `dW[idx] += dx` 遇到重复的 token id 只加一次。PyTorch 里对应的是 `index_add_`。
> 6. **权重共享时 $$W_E$$ 的梯度是两份之和。** 只算输出层那一份或只算 embedding 那一份，训练都能跑，但都是错的。
> 7. **残差处梯度是复制，汇合处是相加。** 分支的反向算完后要 `dx = dx + d分支`，写成 `dx = d分支` 会丢掉直连的那一份，深层的梯度很快消失。
> 8. **反向函数不要原地修改缓存。** 缓存里的数组可能被多处使用（例如 $$\hat x$$）；`cross_entropy_backward` 先 `p.copy()` 再减 1，就是这个原因。


## 10. 总结

| 层 / 运算 | 前向需要存的缓存 | 核心反向公式 | 易错点 |
|---|---|---|---|
| 线性层 $$y = xW^\top + b$$ | 输入 $$x$$、权重 $$W$$ | $$\bar x = \bar y W$$，$$\bar W = \bar y^\top x$$，$$\bar b = \sum \bar y$$（[式 (1)](#eq-1)） | $$\bar W, \bar b$$ 要对所有 $$B\times T$$ 位置求和 |
| 一般 softmax | 概率 $$p$$ | $$\bar z = p \odot (\bar p - \sum_k \bar p_k p_k)$$（[式 (2)](#eq-2)） | 注意力里的 softmax 不能用 $$p - \text{onehot}$$ |
| softmax + 交叉熵 | 概率 $$p$$、标签 $$y$$ | $$\bar z = (p - \text{onehot}(y)) / N$$（[式 (3)](#eq-3)） | 别忘了除以有效位置数 $$N$$，不要原地改缓存 |
| GELU（tanh 近似） | 输入 $$u$$（及中间量） | $$\bar u = \bar y \odot \mathrm{GELU}'(u)$$（[式 (4)](#eq-4)） | 系数 $$\sqrt{2/\pi}$$ 和 $$0.044715$$ 别写错 |
| LayerNorm | $$\hat x$$、$$r$$、$$\gamma$$ | 三条路径合并（[式 (5)](#eq-5)）：减均值、减沿 $$\hat x$$ 投影 | 对最后一维求均值，$$\bar\gamma, \bar\beta$$ 对前两维求和 |
| 因果自注意力 | $$Q, K, V, P$$ | $$\bar V = P^\top \bar Y$$，$$\bar P = \bar Y V^\top$$，$$\bar S$$ 用[式 (2)](#eq-2)，再乘 $$1/\sqrt{d_h}$$（[式 (6)](#eq-6)） | 掩码位置 $$P_{ij}=0$$，梯度自动为 0 |
| 残差与分叉 | 无需额外缓存 | 加法把上游梯度原样复制给两路；分叉处把多路梯度相加 | 漏掉残差分支的梯度累加 |
| Embedding 与权重共享 | token 下标 `idx` | `np.add.at(dW, idx, dx)`；$$W_E$$ 把输出层与输入端两份梯度相加 | `dW[idx] += dx` 遇重复下标只加一次 |

## 11. 自检

1. 反向传播为什么不需要构造雅可比矩阵？前向为什么要存缓存，缓存和训练显存有什么关系？
2. softmax + 交叉熵对 logits 的梯度是什么？注意力里的 softmax 为什么不能直接用这个结果？
3. LayerNorm 的输入梯度[式 (5)](#eq-5)里三项各来自哪里？为什么要减去 $$\operatorname{mean}(g)$$？
4. 因果自注意力里，被掩码遮住的未来位置为什么在反向时自动得到零梯度？
5. 权重共享时，$$W_E$$ 的梯度由哪两部分组成？embedding 的反向为什么要用 `np.add.at`？
6. 用纯 NumPy 和 PyTorch 在 CPU 上训练同一个小 GPT 300 步，为什么速度接近，而放大模型换到 GPU 后差距会拉大？

<details markdown="1">
<summary>参考答案</summary>

1. 只需要“上游梯度乘以雅可比”这个乘积，每层的反向公式直接给出它（向量-雅可比积），雅可比本身大得存不下。反向公式要用前向的中间结果（LayerNorm 的 $$\hat x$$ 和 $$r$$、注意力的 $$P$$、线性层的输入），所以前向要把它们存下来；这些缓存就是激活值显存，随 $$B$$、$$T$$、层数增长，注意力的 $$P$$ 还随 $$T^2$$ 增长。
2. $$(p - \text{onehot}(y))/N$$。这是 softmax 的一般反向[式 (2)](#eq-2)在上游梯度恰好来自 $$-\log p_y$$ 时的特例；注意力里 softmax 之后接的是和 $$V$$ 的矩阵乘法，上游梯度 $$\bar P = \bar Y V^\top$$ 是任意的，只能用[式 (2)](#eq-2)。
3. 第一项 $$g$$ 是直接路径，第二项来自均值 $$\mu$$ 对所有 $$x_j$$ 的依赖，第三项来自方差 $$\sigma^2$$。归一化后的输出对“整体平移输入”和“沿 $$\hat x$$ 方向缩放输入”不敏感，后两项正是去掉梯度在这两个方向上的分量。
4. 前向时未来位置的分数被加上 $$-\infty$$，经过 softmax 后概率 $$P_{ij} = 0$$。按[式 (2)](#eq-2)，$$\bar S_{ij} = P_{ij}(\bar P_{ij} - \sum_k \bar P_{ik} P_{ik})$$，最外层乘了 $$P_{ij} = 0$$，所以这些位置的梯度天然为 0，不会泄露给未来的 $$K$$ 和 $$V$$。
5. 输出层的 $$\bar z^\top \tilde x$$（所有 $$V$$ 行都有）和输入端查表的 scatter-add（只有出现过的 token 行），两者相加。同一个 token 可能在 batch 里出现多次，每次都要加一份梯度；`dW[idx] += dx` 遇到重复下标只生效一次，`np.add.at` 会逐个累加。
6. 小规模 CPU 上时间主要花在矩阵乘法上，NumPy 和 PyTorch 底层调用的是同样的 BLAS 库，所以耗时接近（53 秒 vs 49 秒）。模型变大并换到 GPU 后，瓶颈转向显存带宽和算子融合（例如把 softmax、LayerNorm 或 FlashAttention 融进同一个 CUDA kernel，减少中间读写），这正是 llm.c 手写 CUDA kernel 要解决的问题。

</details>

## 12. 要点回顾

- **统一接口**：每一层是一对 `forward` / `backward` 函数，前向存下反向要用的中间量（即激活值显存），反向直接算向量-雅可比积，不构造雅可比矩阵。
- **softmax 与交叉熵**：一般 softmax 的反向是 $$\bar z = p \odot (\bar p - \sum_k \bar p_k p_k)$$；当上游是交叉熵损失时，它化简为 $$(p - \text{onehot}(y)) / N$$。
- **LayerNorm**：输入梯度有三条路径（直接、经均值、经方差），合起来就是把 $$g = \bar y \odot \gamma$$ 去掉均值分量和沿 $$\hat x$$ 的分量，再乘 $$r$$。
- **因果自注意力**：反向按 $$Y = PV \to P = \operatorname{softmax}(S) \to S = s QK^\top + M$$ 倒着写，掩码位置因 $$P_{ij}=0$$ 自动梯度为 0。
- **残差与共享权重**：残差加法把梯度原样复制给两路，分叉处把梯度相加；embedding 反向用 `np.add.at` 累加重复 token，共享的 $$W_E$$ 要把输出层和输入端两份梯度相加。
- **校验标准**：先用有限差分或 PyTorch autograd 逐层核对每个张量的梯度（fp64 误差 $$\sim 10^{-16}$$），再拼成完整模型跑多步训练，确认损失轨迹重合。
