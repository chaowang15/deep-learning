---
date: 2026-11-29 01:08:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Transformer, GPT, Llama, KV Cache, LLM]
keywords: >-
  Llama, Llama 2, Llama 3, GPT-2, modern LLM architecture, RMSNorm, LayerNorm, RoPE, rotary position embedding, relative position, rope theta, SwiGLU, GLU, SiLU, gated MLP, grouped-query attention, GQA, multi-query attention, MQA, KV cache, prefill, decode, no bias, SmolLM2, Hugging Face LlamaForCausalLM, length extrapolation, PyTorch.
summary: >-
  Llama 和今天大多数开源 LLM 的结构，相对 GPT-2 只改了五处：RMSNorm 代替 LayerNorm、旋转位置编码 RoPE 代替学出来的位置表、门控的 SwiGLU 代替 GELU MLP、分组查询注意力 GQA 让多个头共用 K 和 V、去掉所有偏置；再加上生成时必备的 KV Cache。每一处讲清楚旧做法的问题、新做法的公式和代码，并在 GPT-2 的代码上只改这一处。实现和 Hugging Face 的 Llama 逐位一致，能直接加载 SmolLM2-135M；附逐项替换的小实验、长度外推和 KV Cache 的速度对比。
layout: note
title: "从 GPT-2 到 Llama：现代 LLM 的五处结构改动"
description: "From GPT-2 to Llama: RMSNorm, rotary position embedding (RoPE), SwiGLU, grouped-query attention and the KV cache, each explained with formulas and PyTorch code, verified against Hugging Face Llama and SmolLM2-135M, with a step-by-step ablation on Tiny Shakespeare."
---

<style>
.lm-fig{margin:1.4em 0}
.lm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.lm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.lm-fig svg .sm{font-size:11px;fill:#667085}
.lm-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#475467}
.lm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 从 GPT-2 到 Llama：现代 LLM 的五处结构改动

[GPT-2 从零实现](/deep-learning/gpt2-from-scratch/)写出了 2019 年的 GPT-2。四年后 Meta 发布的 **Llama** [[1]](#ref-1) 成了开源 LLM 的标准结构：Llama 2、Llama 3 [[2]](#ref-2)，以及 Qwen、Mistral、SmolLM 等大多数开源模型，主体都是同一套设计。它和 GPT-2 一样是 decoder-only（见[LLM 基础第 5.1 节](/deep-learning/llm-basics/#51-从编码器-解码器到只有解码器)）Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)），一样是 pre-norm、残差流（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-残差连接)）、因果注意力、预测下一个 token，区别只在五个组件上：

| 组件 | GPT-2 | Llama | 主要为了什么 |
|---|---|---|---|
| 归一化 | LayerNorm（[神经网络基础第 4.3 节](/deep-learning/nn-basics/#43-归一化)） | **RMSNorm**（[第 4 节](#4-rmsnorm)） | 更简单、更快，效果相当 |
| 位置信息 | 学出来的位置表，加在输入上 | **RoPE**（rotary position embedding，旋转位置编码，[第 5 节](#5-rope旋转位置编码)），在注意力里旋转 Q 和 K | 注意力只依赖相对位置；不受位置表长度限制 |
| MLP | $$d \to 4d \to d$$，GELU（[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)） | **SwiGLU**（[第 6 节](#6-swiglu)），三个矩阵、带门控 | 同样参数量下效果更好 |
| 注意力的 K、V | 每个头各一份 | **GQA**（grouped-query attention，分组查询注意力，[第 7 节](#7-kv-cache-和-gqa)），几个头共用一份 | 生成时 KV Cache 小几倍 |
| 偏置 | 线性层和 LayerNorm 都有 | **全部去掉** | 训练更稳定，参数更少 |

本文逐个讲这五处：旧做法有什么问题，新做法的公式和直观含义，代码怎么写，然后在 GPT-2 的代码上只改这一处。生成时必不可少的 **KV Cache**（缓存已经算过的 K、V）也在这里一起讲原理和实现（[第 7.1 节](#71-kv-cache生成时不重复计算)），因为 GQA 就是为了缩小它而设计的；它的显存账和系统层面的优化见[高效推理篇](/deep-learning/efficient-inference/#3-kv-cache)。实现和 Hugging Face 的 `LlamaForCausalLM` 使用相同的参数名，能直接加载真实的 Llama 结构模型。

## 参考资料

本文主要参考 Llama 的三篇技术报告 [[1]](#ref-1)[[2]](#ref-2) 和各组件的原始论文 [[3]](#ref-3)[[4]](#ref-4)[[5]](#ref-5)，代码和 Hugging Face 的实现 [[6]](#ref-6) 对齐；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文（Llama）**：Hugo Touvron et al. *LLaMA: Open and Efficient Foundation Language Models*. 2023. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)。第 2.2 节列出了相对 GPT-3 的全部结构改动。
- <a id="ref-2"></a>**[2] 后续版本（Llama 2、Llama 3）**：Hugo Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023. [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)；Llama Team, AI @ Meta. *The Llama 3 Herd of Models*. 2024. [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)。GQA、更大的词表、更长的上下文。
- <a id="ref-3"></a>**[3] RoPE**：Jianlin Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)。作者苏剑林的博客[《Transformer 升级之路》](https://kexue.fm/archives/8265)有更直观的中文推导。
- <a id="ref-4"></a>**[4] GQA**：Joshua Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)。它的前身是 Noam Shazeer 的 MQA：*Fast Transformer Decoding: One Write-Head is All You Need*, 2019, [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)。
- <a id="ref-5"></a>**[5] SwiGLU 和 RMSNorm**：Noam Shazeer. *GLU Variants Improve Transformer*. 2020. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)；Biao Zhang, Rico Sennrich. *Root Mean Square Layer Normalization*. NeurIPS 2019. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)。
- <a id="ref-6"></a>**[6] 参考实现**：Hugging Face transformers 的 [`modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)，以及 Meta 的 [llama](https://github.com/meta-llama/llama/blob/main/llama/model.py) 仓库。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 为什么不直接用 GPT-2 的结构；几代模型的配置 |
| 2 | 符号约定 | |
| 3 | 整体结构 | 一个 block 的前后对比；参数名和 Hugging Face 一致 |
| 4 | RMSNorm | 只除以均方根，不减均值 |
| 5 | RoPE | 旋转 Q 和 K；内积只依赖相对位置；两种维度配对方式 |
| 6 | SwiGLU | 门控 MLP，隐藏宽度取 $$8d/3$$ 使参数量不变 |
| 7 | KV Cache 和 GQA | 生成时缓存 K、V；GQA 让几个头共用 K、V，缓存小几倍 |
| 8 | 完整模型和真实权重 | 和 Hugging Face 逐位一致；加载 SmolLM2-135M |
| 9 | 实验 | 逐项替换；长度外推；KV Cache 的速度 |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **GPT-2 的完整实现**：因果自注意力（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）、MLP、pre-LN block、残差流、权重共享、训练和生成。见 [GPT-2 从零实现](/deep-learning/gpt2-from-scratch/)，本文的代码直接在它上面修改。
- **LLM 的基本概念**：下一个 token 预测、解码、参数量和计算量的估算。见 [LLM 基础](/deep-learning/llm-basics/)。
- **LayerNorm、GELU 等激活函数**：见 [神经网络基础](/deep-learning/nn-basics/)第 [11](/deep-learning/nn-basics/#43-归一化) 节；那里也简单提到了 RMSNorm 和 GEGLU。
- **二维旋转矩阵**：把平面上的向量逆时针转 $$\theta$$ 角，是乘以 $$\begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}$$。旋转不改变向量长度，两个向量各转一个角度后，内积只取决于转角之差。RoPE 就建立在这一点上。

## 1. 背景

### 1.1 改动从哪里来

GPT-2 之后，GPT-3（2020）几乎没改结构，只是放大。改动来自之后几年各家模型的经验：PaLM（Google 2022 年的 5400 亿参数模型）用了 SwiGLU 和去掉偏置，GPT-NeoX 和 GPT-J（EleutherAI 的开源 GPT 复现）用了 RoPE，T5（见[SD 篇第 11.3 节](/deep-learning/stable-diffusion/#113-sd3-与-t5-文本编码器)）和 Gopher（Google、DeepMind 的模型）用了 RMSNorm。Llama 1 的论文 [[1]](#ref-1) 把这些经过验证的改动集中到一起，并且公开了权重，此后这套结构就成了开源模型的默认选择。

### 1.2 推理成本和 KV Cache

Llama 的另一个出发点是**推理成本**。Chinchilla（DeepMind 2022 年关于模型和数据配比的研究）的结论是“给定训练算力，模型参数和数据量应按约 1:20 分配”（[LLM 基础第 7 节](/deep-learning/llm-basics/#7-scaling-law模型和数据该多大)），但模型训练一次、要被调用无数次，小模型推理更便宜（见[LLM 基础第 7.3 节](/deep-learning/llm-basics/#73-推理成本改变了配比)）。Llama 因此用远超 Chinchilla 比例的数据训练较小的模型：7B 模型训练了 1 万亿 token，Llama 3 的 8B 模型训练了超过 15 万亿 token。推理成本成为主要矛盾之后，KV Cache 的大小就很重要（推理为什么受显存限制，见[高效推理篇的背景部分](/deep-learning/efficient-inference/#12-为什么-decode-卡在显存带宽上)），这是 GQA 出现的原因。

### 1.3 几代模型的配置

下面是几代模型的配置：

| 模型 | 参数量 | $$L$$ | $$d$$ | 头数 $$h$$ | K/V 头数 $$h_{kv}$$ | MLP 隐藏宽度 | 词表 | 上下文 | RoPE 的 $$\theta$$ |
|---|---|---|---|---|---|---|---|---|---|
| GPT-2 small | 1.24 亿 | 12 | 768 | 12 | 12 | 3072 | 50257 | 1024 | 无 |
| SmolLM2-135M | 1.35 亿 | 30 | 576 | 9 | 3 | 1536 | 49152 | 8192 | 100000 |
| Llama 2 7B | 67.4 亿 | 32 | 4096 | 32 | 32 | 11008 | 32000 | 4096 | 10000 |
| Llama 3 8B | 80.3 亿 | 32 | 4096 | 32 | 8 | 14336 | 128256 | 8192 | 500000 |

SmolLM2-135M 是 Hugging Face 训练的一个 Llama 结构小模型，大小和 GPT-2 small 相当，本文用它检验实现是否正确（[第 8 节](#8-完整模型和真实权重)）。表中的参数量都是用本文的代码在这些配置上数出来的，和官方数字一致。

### 1.4 读完应该知道什么

读完本文应该知道：Llama 相对 GPT-2 的五处改动各自解决什么问题，公式和代码怎么写，以及它们怎样拼成一个能加载真实权重的模型。后面先看整体结构（[第 3 节](#3-整体结构)），再依次讲 RMSNorm（[第 4 节](#4-rmsnorm)）、RoPE（[第 5 节](#5-rope旋转位置编码)）、SwiGLU（[第 6 节](#6-swiglu)）、KV Cache 和 GQA（[第 7 节](#7-kv-cache-和-gqa)），最后拼成完整模型并和 Hugging Face 对齐（[第 8 节](#8-完整模型和真实权重)），在小数据上做逐项替换的实验（[第 9 节](#9-实验在-tiny-shakespeare-上从-gpt-2-逐项换成-llama)）。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$B$$, $$T$$ | batch 大小、序列长度 | `B`, `T` | |
| $$L$$, $$d$$ | 层数、隐藏维度（$$d$$ 即原论文的 $$d_{model}$$） | `n_layer`, `n_embd` | |
| $$h$$, $$h_{kv}$$ | 查询头数、K/V 头数 | `n_head`, `n_kv_head` | |
| $$d_h = d / h$$ | 每个头的维度（即 Transformer 篇的 $$d_k$$） | `hd` | |
| $$x$$ | 残差流，即每个 block 的输入和输出 | `x` | `[B, T, d]` |
| $$d_{ff}$$ | MLP 隐藏宽度 | `ffn_hidden` | |
| $$m$$, $$n$$ | 查询和键所在的位置 | `pos` | |
| $$\theta$$ | RoPE 的基数（如 10000、500000） | `rope_theta` | |
| $$\omega_i = \theta^{-2i/d_h}$$ | 第 $$i$$ 对维度的旋转频率 | `inv_freq` | `[d_h/2]` |
| $$R_m$$ | 位置 $$m$$ 的旋转矩阵 | `cos`, `sin` | `[T, d_h]` |
| $$q_m$$, $$k_n$$ | 某个头在位置 $$m$$ 的查询、位置 $$n$$ 的键 | `q`, `k` | `[B, h, T, d_h]`、`[B, h_kv, T, d_h]` |
| $$g$$ | RMSNorm 的缩放参数 | `weight` | `[d]` |

## 3. 整体结构

Llama 的前向和 GPT-2 一样分四步：查 embedding，过 $$L$$ 个 block，最后一个归一化，乘以输出矩阵得到 logits（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）。一个 block 内部：

<span id="eq-1"></span>

$$
x' = x + \mathrm{Attn}\big(\mathrm{RMSNorm}(x)\big),\qquad
x_{\text{out}} = x' + \mathrm{SwiGLU}\big(\mathrm{RMSNorm}(x')\big)
\tag{1}
$$

和 [GPT-2 的式 (3)](/deep-learning/gpt2-from-scratch/#eq-3) 完全同构，只是换了归一化和 MLP，位置信息从输入搬进了注意力。

<figure class="lm-fig">
<svg viewBox="0 0 780 420" role="img" aria-label="GPT-2 和 Llama 的 block 对比">
  <text x="190" y="22" text-anchor="middle" font-weight="600">GPT-2</text>
  <text x="590" y="22" text-anchor="middle" font-weight="600">Llama</text>
  <!-- GPT-2 column -->
  <rect x="80" y="370" width="220" height="32" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="190" y="391" text-anchor="middle">wte(idx) + <tspan fill="#b5651d">wpe(pos)</tspan></text>
  <rect x="80" y="300" width="220" height="28" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="190" y="319" text-anchor="middle">LayerNorm（减均值、有偏置）</text>
  <rect x="80" y="250" width="220" height="38" rx="6" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="190" y="266" text-anchor="middle">多头注意力，12 组 Q、K、V</text><text x="190" y="281" text-anchor="middle" class="sm">线性层带偏置</text>
  <circle cx="190" cy="234" r="9" fill="#fff" stroke="#202124"/><text x="190" y="239" text-anchor="middle">+</text>
  <rect x="80" y="190" width="220" height="28" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="190" y="209" text-anchor="middle">LayerNorm</text>
  <rect x="80" y="140" width="220" height="38" rx="6" fill="#f8ece0" stroke="#b5651d"/>
  <text x="190" y="156" text-anchor="middle">MLP：d → 4d → GELU → d</text><text x="190" y="171" text-anchor="middle" class="sm">两个矩阵</text>
  <circle cx="190" cy="124" r="9" fill="#fff" stroke="#202124"/><text x="190" y="129" text-anchor="middle">+</text>
  <rect x="80" y="70" width="220" height="28" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="190" y="89" text-anchor="middle">LayerNorm → lm_head（与 wte 共享）</text>
  <path d="M190 370 V330 M190 300 V290 M190 250 V243 M190 225 V220 M190 190 V180 M190 140 V133 M190 115 V100" stroke="#202124" fill="none"/>
  <path d="M190 345 H60 V234 H181" stroke="#3f7a4f" fill="none" stroke-width="1.5"/>
  <path d="M190 225 H60 V124 H181" stroke="#3f7a4f" fill="none" stroke-width="1.5"/>
  <!-- Llama column -->
  <rect x="480" y="370" width="220" height="32" rx="6" fill="#f3f5f7" stroke="#667085"/>
  <text x="590" y="391" text-anchor="middle">embed_tokens(idx)，不加位置</text>
  <rect x="480" y="300" width="220" height="28" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/><text x="590" y="319" text-anchor="middle"><tspan font-weight="600">RMSNorm</tspan>（只除均方根）</text>
  <rect x="480" y="250" width="220" height="38" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="590" y="266" text-anchor="middle">注意力：<tspan font-weight="600">RoPE</tspan> 旋转 Q、K</text><text x="590" y="281" text-anchor="middle" class="sm"><tspan font-weight="600">GQA</tspan>：32 个 Q 头共用 8 组 K、V；无偏置</text>
  <circle cx="590" cy="234" r="9" fill="#fff" stroke="#202124"/><text x="590" y="239" text-anchor="middle">+</text>
  <rect x="480" y="190" width="220" height="28" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/><text x="590" y="209" text-anchor="middle">RMSNorm</text>
  <rect x="480" y="140" width="220" height="38" rx="6" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="590" y="156" text-anchor="middle"><tspan font-weight="600">SwiGLU</tspan>：silu(W_g x) ⊙ (W_u x) → W_d</text><text x="590" y="171" text-anchor="middle" class="sm">三个矩阵，宽度约 8d/3</text>
  <circle cx="590" cy="124" r="9" fill="#fff" stroke="#202124"/><text x="590" y="129" text-anchor="middle">+</text>
  <rect x="480" y="70" width="220" height="28" rx="6" fill="#f3f5f7" stroke="#667085"/><text x="590" y="89" text-anchor="middle">RMSNorm → lm_head（大模型不共享）</text>
  <path d="M590 370 V330 M590 300 V290 M590 250 V243 M590 225 V220 M590 190 V180 M590 140 V133 M590 115 V100" stroke="#202124" fill="none"/>
  <path d="M590 345 H460 V234 H581" stroke="#3f7a4f" fill="none" stroke-width="1.5"/>
  <path d="M590 225 H460 V124 H581" stroke="#3f7a4f" fill="none" stroke-width="1.5"/>
  <text x="390" y="215" text-anchor="middle" class="sm">残差流、pre-norm、</text>
  <text x="390" y="231" text-anchor="middle" class="sm">因果掩码都不变</text>
  <rect x="300" y="40" width="180" height="1" fill="none"/>
  <text x="390" y="56" text-anchor="middle" class="sm">虚线框内重复 L 次</text>
  <rect x="44" y="110" width="292" height="230" rx="8" fill="none" stroke="#98a2b3" stroke-dasharray="5 4"/>
  <rect x="444" y="110" width="292" height="230" rx="8" fill="none" stroke="#98a2b3" stroke-dasharray="5 4"/>
</svg>
<figcaption>GPT-2 和 Llama 的一个 block。绿色是 Llama 改动的部分；整体的 pre-norm 残差结构不变。</figcaption>
</figure>

参数名沿用 Hugging Face 的约定，这样真实的 checkpoint 可以按名字直接加载，不需要任何转置（GPT-2 的 Conv1D 转置问题在这里不存在）：

| 模块 | 参数名 | 形状（Llama 3 8B） |
|---|---|---|
| token embedding | `model.embed_tokens.weight` | `[128256, 4096]` |
| 第 $$l$$ 层注意力 | `model.layers.l.self_attn.{q,k,v,o}_proj.weight` | q、o：`[4096, 4096]`；k、v：`[1024, 4096]` |
| 第 $$l$$ 层 MLP | `model.layers.l.mlp.{gate,up,down}_proj.weight` | gate、up：`[14336, 4096]`；down：`[4096, 14336]` |
| 第 $$l$$ 层两个归一化 | `model.layers.l.{input,post_attention}_layernorm.weight` | `[4096]` |
| 最后的归一化、输出层 | `model.norm.weight`、`lm_head.weight` | `[4096]`、`[128256, 4096]` |

K、V 的投影只有 $$h_{kv} d_h = 8 \times 128 = 1024$$ 行，这就是 GQA。

#### 数值示例：Llama 3 8B 一次前向的张量形状

batch $$B = 1$$、序列长度 $$T = 8$$：

| 步骤 | 张量 | 形状 |
|---|---|---|
| 输入 token | `idx` | `[1, 8]` |
| token embedding（没有位置 embedding） | `x` | `[1, 8, 4096]` |
| Q，32 个头，每头 128 维 | `q` | `[1, 32, 8, 128]` |
| K、V，只有 8 个头 | `k`, `v` | `[1, 8, 8, 128]` |
| K、V 复制给 32 个查询头用 | `k`, `v` | `[1, 32, 8, 128]` |
| RoPE 旋转 Q 和 K | `q`, `k` | 形状不变 |
| 注意力输出，拼回来 | `y` | `[1, 8, 4096]` |
| SwiGLU 的中间层（两路相乘） | `h` | `[1, 8, 14336]` |
| 32 个 block 之后 | `x` | `[1, 8, 4096]` |
| 输出 logits | `logits` | `[1, 8, 128256]` |

和 [GPT-2 的形状表](/deep-learning/gpt2-from-scratch/#3-整体结构)相比，只有 K、V 的头数和 MLP 的宽度不同，位置信息不再加到输入上。

## 4. RMSNorm

**为什么要归一化。** 残差流是逐层累加的，不同 token、不同层的向量大小可能差很多。子层（注意力、MLP）如果直接吃这样的输入，有的位置分数过大、softmax 饱和，有的位置信号太弱，训练不稳定。pre-LN 结构在每个子层的入口先把向量“标准化”到固定的尺度，子层看到的输入大小总是差不多，学习率也就更好设（归一化的一般讨论见[神经网络基础第 4.3 节](/deep-learning/nn-basics/#43-归一化)）。

**LayerNorm 做了什么。** 对每个 token 的 $$d$$ 维向量 $$x$$，先减去均值，再除以标准差，最后乘以可学习的缩放 $$g$$、加上偏置 $$b$$：$$\mathrm{LN}(x) = g \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + b$$。

[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)的归一化对比表里已经列出了 RMSNorm，这里展开讲。

**RMSNorm 的改动。** Zhang 和 Sennrich [[5]](#ref-5) 认为 LayerNorm 起作用主要靠“缩放不变性”：把输入整体乘以 10，均值和标准差也都乘以 10，除完之后输出不变，所以上一层输出的大小怎么漂移都不影响下一层。减均值带来的是“平移不变性”（输入整体加一个常数，输出不变），他们的实验表明这一项不是必须的。于是去掉减均值和偏置，只除以均方根：

<span id="eq-2"></span>

$$
\mathrm{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}}
\tag{2}
$$

少算一次均值、少一个偏置，论文报告在多个模型上提速 7% 到 64%，效果和 LayerNorm 相当。

**数值例子。** $$x = (3, 4, 5, 6)$$：均方根是 $$\sqrt{(9+16+25+36)/4} = 4.637$$，RMSNorm 的结果是 $$(0.647, 0.863, 1.078, 1.294)$$，仍然全是正数、保留了“整体偏大”的信息；LayerNorm 的结果是 $$(-1.342, -0.447, 0.447, 1.342)$$，均值被减成 0。在残差流里，网络可以通过 $$g$$ 和后面的线性层适应这两种形式，实践中效果相当。

```python
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))       # g，初始化为 1；没有偏置

    def forward(self, x):
        dtype = x.dtype
        x = x.float()                                   # 平方和在 fp32 里算
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)   # 式 (2)
        return self.weight * x.to(dtype)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–5 行**：保存防止除零的常数 `eps`，并把可学习缩放向量 `weight`（即 [式 (2)](#eq-2) 中的 $$g \in \mathbb{R}^d$$）初始化为全 1；与 LayerNorm 不同，这里没有任何偏置项 `bias`。
- **第 7–9 行**：记录原始精度 `dtype`（训练和推理时通常是 bf16 或 fp16），再调用 `x.float()` 把张量升到 fp32，避免 $$d$$ 个平方项在低精度下累加产生显著舍入误差或溢出。
- **第 10 行**：`x.pow(2).mean(-1, keepdim=True)` 沿最后一个特征维求均方 $$\frac{1}{d}\sum_{j=1}^{d} x_j^2$$，`keepdim=True` 保持 `[B, T, 1]` 以便广播；`torch.rsqrt(...)` 一步算出倒数平方根 $$1 / \sqrt{\cdot + \epsilon}$$，比先开方再做除法更快且数值更稳。
- **第 11 行**：把归一化结果转回原始精度 `x.to(dtype)`，再与 `[d]` 形状的 `self.weight` 逐维广播相乘输出。

</details>

> **易错点**
>
> 1. **在 fp32 里算平方和。** bf16（16 位浮点，混合精度训练和推理的常用格式，见[大规模训练篇第 3.2 节](/deep-learning/large-scale-training/#32-混合精度)）的尾数只有 8 位二进制（7 位显式 + 1 位隐含），约合 2 到 3 位十进制有效数字，$$d = 4096$$ 个平方相加误差明显；Hugging Face 和 Meta 的实现都先转成 fp32，归一化后再转回去。
> 2. **$$\epsilon$$ 要和 checkpoint 一致。** Llama 1 用 $$10^{-6}$$，Llama 2/3 和 SmolLM2 用 $$10^{-5}$$；加载权重时从配置里读，不要写死。
> 3. **`weight` 初始化为 1，不是随机数**，否则一开始每一维被随机缩放。

## 5. RoPE：旋转位置编码

### 5.1 学出来的位置表有什么问题

GPT-2 给每个位置学一个向量 $$W_P[m]$$，加到 token embedding 上（[GPT-2 式 (1)](/deep-learning/gpt2-from-scratch/#eq-1)；原始 Transformer 用正弦绝对位置编码，见[Transformer 篇第 3.2.2 节](/deep-learning/transformer-study/#322-位置编码)）。它有两个问题：

1. **长度固定。** 表只有 1024 行，位置 1024 及以后没有向量可用，模型根本不能处理更长的输入。
2. **编码的是绝对位置。** 但语言里重要的往往是相对位置：“前一个词是什么”比“这是第 517 个词”有用得多。用绝对位置时，“相隔 3 个词”这个关系在每个位置都要重新学一遍。

### 5.2 二维情形：旋转让内积只依赖相对位置

注意力分数是查询和键的内积 $$q_m^\top k_n$$。RoPE 的想法是：**不给输入加位置向量，而是把位置 $$m$$ 的查询和键按 $$m$$ 的倍数旋转。** 先看二维，把位置 $$m$$ 的向量逆时针旋转 $$m\omega$$ 角：

$$
R_m = \begin{pmatrix}\cos m\omega & -\sin m\omega\\ \sin m\omega & \cos m\omega\end{pmatrix},\qquad
\tilde q_m = R_m q,\quad \tilde k_n = R_n k
$$

旋转矩阵满足 $$R_m^\top = R_{-m}$$、$$R_{-m}R_n = R_{n-m}$$，所以

<span id="eq-3"></span>

$$
\tilde q_m^\top \tilde k_n = q^\top R_m^\top R_n\, k = q^\top R_{n-m}\, k
\tag{3}
$$

内积只依赖 $$n - m$$：两个向量各自转了一个角度，它们之间的夹角只差 $$(n-m)\omega$$。这样做有三个好处：

- 位置信息只进入注意力分数，而且只以相对距离的形式进入；
- 旋转不改变向量长度，不会像加位置向量那样改变 token 表示本身的大小；
- 没有要学的参数，也没有长度上限，任何位置都能算出 $$R_m$$。

### 5.3 高维：每一对维度一个频率

每个头的 $$d_h$$ 维向量被分成 $$d_h/2$$ 对，第 $$i$$ 对按频率 $$\omega_i$$ 旋转：

<span id="eq-4"></span>

$$
\omega_i = \theta^{-2i/d_h},\quad i = 0, 1, \dots, \tfrac{d_h}{2} - 1,\qquad \theta = 10000
\tag{4}
$$

$$\omega_0 = 1$$，每个位置转 1 弧度，转得最快；$$\omega_{d_h/2-1} \approx 1/\theta$$，要上万个位置才转一圈。这和钟表的秒针、分针、时针类似：快的那几对区分相邻的 token，慢的那几对区分相距很远的 token。式 (3) 对每一对都成立，所以整个内积仍然只依赖 $$n - m$$。

<figure class="lm-fig">
<svg viewBox="0 0 780 250" role="img" aria-label="RoPE：不同频率的维度对按位置旋转">
  <defs><marker id="rar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#2f5d8a"/></marker>
  <marker id="rar2" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#b5651d"/></marker></defs>
  <g transform="translate(130,120)">
    <circle r="70" fill="none" stroke="#d0d5dd"/>
    <line x1="0" y1="0" x2="70" y2="0" stroke="#2f5d8a" stroke-width="2" marker-end="url(#rar)"/>
    <line x1="0" y1="0" x2="37.8" y2="-58.9" stroke="#2f5d8a" stroke-width="2" marker-end="url(#rar)" opacity=".7"/>
    <line x1="0" y1="0" x2="-29.1" y2="-63.6" stroke="#2f5d8a" stroke-width="2" marker-end="url(#rar)" opacity=".5"/>
    <line x1="0" y1="0" x2="-69.3" y2="-9.9" stroke="#2f5d8a" stroke-width="2" marker-end="url(#rar)" opacity=".35"/>
    <text x="76" y="4" class="sm">m=0</text><text x="40" y="-64" class="sm">m=1</text><text x="-48" y="-70" class="sm">m=2</text><text x="-108" y="-8" class="sm">m=3</text>
    <text x="0" y="100" text-anchor="middle">第 0 对：ω = 1</text><text x="0" y="116" text-anchor="middle" class="sm">每个位置转 1 弧度（约 57°）</text>
  </g>
  <g transform="translate(390,120)">
    <circle r="70" fill="none" stroke="#d0d5dd"/>
    <line x1="0" y1="0" x2="70" y2="0" stroke="#b5651d" stroke-width="2" marker-end="url(#rar2)"/>
    <line x1="0" y1="0" x2="69.7" y2="-7" stroke="#b5651d" stroke-width="2" marker-end="url(#rar2)" opacity=".7"/>
    <line x1="0" y1="0" x2="68.6" y2="-14" stroke="#b5651d" stroke-width="2" marker-end="url(#rar2)" opacity=".5"/>
    <line x1="0" y1="0" x2="66.9" y2="-20.8" stroke="#b5651d" stroke-width="2" marker-end="url(#rar2)" opacity=".35"/>
    <text x="0" y="100" text-anchor="middle">中间某一对：ω = 0.1</text><text x="0" y="116" text-anchor="middle" class="sm">每个位置转约 6°</text>
  </g>
  <g transform="translate(640,120)">
    <text x="0" y="-60" text-anchor="middle">位置 m 处，第 i 对维度</text>
    <text x="0" y="-36" text-anchor="middle" class="mono">(x_i, x_{i+d/2})</text>
    <text x="0" y="-14" text-anchor="middle">旋转 m·ω_i 弧度</text>
    <text x="0" y="16" text-anchor="middle" class="sm">快的对：区分相邻 token</text>
    <text x="0" y="34" text-anchor="middle" class="sm">慢的对：区分相距很远的 token</text>
    <text x="0" y="58" text-anchor="middle" class="sm">q、k 都转；v 不转</text>
  </g>
</svg>
<figcaption>RoPE 把每个头的向量分成 d_h/2 对，每对是一个二维平面上的向量，按位置旋转，不同的对转速不同。</figcaption>
</figure>

### 5.4 代码：两种维度配对方式

#### 最小版本：RoPE 只看相对位置

RoPE 把位置 $$m$$ 处的向量按 $$m$$ 的倍数旋转。下面验证“查询在位置 $$m$$、键在位置 $$n$$ 时，旋转后的内积只依赖 $$n - m$$”：

```python
import torch

def rope(x, m, theta=10000.0):
    """把 x 的第 i 维和第 i + d/2 维看成一对，旋转 m * theta^(-2i/d) 弧度。"""
    d = x.shape[-1]
    ang = m * theta ** (-torch.arange(0, d, 2).float() / d)    # 每一对的转角
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[: d // 2], x[d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos])

torch.manual_seed(0)
q, k = torch.randn(64), torch.randn(64)
print(rope(q, 5) @ rope(k, 2))        # n - m = -3
print(rope(q, 105) @ rope(k, 102))    # n - m = -3，结果相同
print(rope(q, 2) @ rope(k, 5))        # n - m = 3，结果不同
print(q.norm(), rope(q, 77).norm())   # 旋转不改变长度
```

前两行相同（本文代码给出 −4.39186 和 −4.39188，差别来自浮点误差），第三行不同：注意力分数只依赖两个 token 之间的距离和方向，与它们在序列中的绝对位置无关。

#### 用向量运算实现

实现时不需要构造旋转矩阵。第 $$i$$ 对 $$(x_a, x_b)$$ 旋转 $$\phi$$ 角，就是 $$(x_a\cos\phi - x_b\sin\phi,\; x_a\sin\phi + x_b\cos\phi)$$。把所有对写成向量运算：

<span id="eq-5"></span>

$$
\mathrm{RoPE}(x, m) = x \odot \cos(m\boldsymbol\omega) + \mathrm{rotate\_half}(x) \odot \sin(m\boldsymbol\omega)
\tag{5}
$$

其中 $$\mathrm{rotate\_half}(x)$$ 把 $$x$$ 的前一半和后一半交换，并给新的前一半取负号。

```python
def rope_cos_sin(T, head_dim, theta=10000.0, start=0):
    # 式 (4)，[hd/2]
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    pos = torch.arange(start, start + T).float()  # 位置 m；用 KV Cache 时从 start 开始
    ang = torch.outer(pos, inv_freq)              # [T, hd/2]，转角 m * omega_i
    ang = torch.cat([ang, ang], dim=-1)           # [T, hd]：第 i 维和第 i + hd/2 维同一个角
    return ang.cos(), ang.sin()

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)                           # 前一半、后一半
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(x, cos, sin):                              # x: [B, h, T, hd]
    return x * cos + rotate_half(x) * sin                 # 式 (5)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–3 行**：按 [式 (4)](#eq-4) 在 fp32 中生成 `hd / 2` 个递减角频率 `inv_freq`，其中 `torch.arange(0, head_dim, 2)` 给出 $$2i = 0, 2, \dots, d_h - 2$$，除以 `head_dim` 即指数 $$-2i / d_h$$。
- **第 4–6 行**：`pos` 从 `start` 到 `start + T - 1` 列出当前步的绝对位置（训练和 prefill 时 `start = 0`，decode 阶段 `start` 为已有缓存长度）；`torch.outer(pos, inv_freq)` 计算外积得到 `[T, hd/2]` 的转角矩阵 $$m\omega_i$$；`torch.cat([ang, ang], dim=-1)` 把转角拼成 `[T, hd]`，使第 $$i$$ 维和第 $$i + d_h/2$$ 维共享同一个角，最后返回 `cos`、`sin` 表。
- **第 9–11 行**：`rotate_half` 沿最后一维把 `x` 均分为前一半 `x1` 和后一半 `x2`，拼成 `[-x2, x1]`；这样第 $$i$$ 维变成 $$-x_{i+d_h/2}$$，第 $$i + d_h/2$$ 维变成 $$x_i$$。
- **第 13–14 行**：`x * cos + rotate_half(x) * sin` 精确实现 [式 (5)](#eq-5)：前半段得 $$x_1\cos\phi - x_2\sin\phi$$，后半段得 $$x_2\cos\phi + x_1\sin\phi$$，等价于对每一对 $$(x_i, x_{i+d_h/2})$$ 施加二维旋转矩阵，且 `cos`、`sin` 的 `[T, hd]` 会自动向 `x` 的 `[B, h, T, hd]` 广播。

</details>

这里第 $$i$$ 维和第 $$i + d_h/2$$ 维配成一对，是 Hugging Face 的写法。Meta 的原始代码和 RoFormer 论文把**相邻的**第 $$2i$$ 和 $$2i+1$$ 维配成一对（用复数乘法实现）。两种配对在数学上等价，只是维度的排列不同；Hugging Face 在转换 Meta 的权重时，把 $$W_Q$$、$$W_K$$ 的行重新排列过，所以每份权重必须配它自己的写法。

在注意力里，分头之后、算内积之前，旋转 Q 和 K：

```python
q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)        # [B, h,    T, hd]
k = self.k_proj(x).view(B, T, self.h_kv, self.hd).transpose(1, 2)     # [B, h_kv, T, hd]
v = self.v_proj(x).view(B, T, self.h_kv, self.hd).transpose(1, 2)
q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)              # v 不旋转
```

### 5.5 基数 $$\theta$$ 和更长的上下文

最慢那一对的周期约为 $$2\pi\theta$$ 个位置。$$\theta = 10000$$ 时约 6 万，对 2K 到 4K 的上下文足够；Llama 3 要支持更长的上下文，把 $$\theta$$ 提高到 500000，让慢的那几对转得更慢，在很长的距离上转角仍然能区分。要把训练好的模型扩展到更长的上下文，常用的办法也是调整这些频率（位置插值、NTK 缩放、YaRN 等，都是按不同规则把频率调慢，让训练时见过的转角范围覆盖更长的距离），再用长文本继续训练一小段；Llama 3.1 用这类方法把上下文扩展到了 128K。

RoPE 虽然能算出任意位置的旋转，但**模型没有在超过训练长度的位置上训练过**，直接用更长的输入效果会变差，[第 9.2 节](#92-长度外推)的实验能看到这一点。“能运行”和“能外推”是两回事。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：RoPE 用复数/旋转矩阵如何严格导出相对位置 $$m - n$$，以及长上下文外推时调大 $$\theta$$ / NTK-aware scaling 的几何直觉是什么？</summary>

把查询 $$q$$ 与键 $$k$$ 的第 $$i$$ 对二维分量写成复数 $$z_q^{(i)} = q_a^{(i)} + \mathrm{i}\, q_b^{(i)}$$、$$z_k^{(i)} = k_a^{(i)} + \mathrm{i}\, k_b^{(i)}$$。在复平面上逆时针旋转 $$m\omega_i$$ 弧度就是乘以单位复数 $$e^{\mathrm{i} m \omega_i}$$，于是旋转后的实内积可以逐对展开为：

$$
\begin{aligned}
\langle R_{m,\omega_i} q^{(i)},\; R_{n,\omega_i} k^{(i)} \rangle
&= \mathrm{Re}\!\left[\big(z_q^{(i)} e^{\mathrm{i} m\omega_i}\big)\,\overline{\big(z_k^{(i)} e^{\mathrm{i} n\omega_i}\big)}\right] \\
&= \mathrm{Re}\!\left[z_q^{(i)} \overline{z_k^{(i)}}\, e^{\mathrm{i}(m - n)\omega_i}\right] \\
&= \big(q^{(i)}\big)^\top R_{(n - m),\omega_i}\, k^{(i)}.
\end{aligned}
$$

对全部 $$i = 0, \dots, d_h/2 - 1$$ 求和后，整条头的注意力分数 $$\tilde q_m^\top \tilde k_n$$ **严格只依赖相对位置 $$m - n$$**（与 [式 (3)](#eq-3) 的矩阵推导等价）。同时，由于 $$\lvert e^{\mathrm{i} m\omega_i}\rvert = 1$$（对应实矩阵 $$R_m$$ 正交），旋转严格保长：$$\Vert \tilde q_m \Vert_2 = \Vert q \Vert_2$$、$$\Vert \tilde k_n \Vert_2 = \Vert k \Vert_2$$，不会改变 token 表示的范数。

再看长上下文外推的几何直觉。第 $$i$$ 对维度的波长为 $$\lambda_i = 2\pi / \omega_i = 2\pi \theta^{2i/d_h}$$。若想把上下文从训练长度 $$L_{\text{train}}$$ 扩到 $$L_{\text{new}} = s \cdot L_{\text{train}}$$：

- **线性位置插值（PI）**把所有位置统一除以 $$s$$（等价于所有 $$\omega_i \mapsto \omega_i / s$$），虽然所有转角都落回训练区间内，但高频对（$$i \approx 0$$，类似“秒针”）的相邻位置角距也被压扁 $$s$$ 倍，导致局部相对顺序变模糊。
- **调大基频 $$\theta$$ / NTK-aware scaling** 则改为把基数放缩为 $$\theta' = \theta \cdot s^{d_h / (d_h - 2)}$$（Llama 3 直接将 $$\theta$$ 从 $$10000$$ 提到 $$500000$$ 也是同一思路）。代回 [式 (4)](#eq-4)：

$$
\begin{aligned}
\omega'_i
&= (\theta')^{-2i/d_h}
= \theta^{-2i/d_h} \cdot s^{-\frac{2i}{d_h - 2}}
= \omega_i \cdot s^{-\frac{2i}{d_h - 2}}.
\end{aligned}
$$

看两端的极限行为：对最快的第 $$0$$ 对（$$i = 0$$），缩放系数为 $$s^0 = 1$$，高频“秒针”完全不变，保留了对相邻 token 的分辨力；对最慢的第 $$d_h/2 - 1$$ 对，缩放系数恰好为 $$s^{-1}$$，与线性插值一致，把“时针”拉慢 $$s$$ 倍以免在更长距离上转过头产生相位混叠；中间各对则按对数尺度平滑过渡。YaRN 等方法进一步把频率分成“不缩、平滑过渡、线性插值”三段，本质上都是在**保住高频局部精度**与**拉长低频波长**之间做折中。

</details>

> **易错点**
>
> 1. **只旋转 Q 和 K，不旋转 V。** 位置信息只需要进入注意力分数；V 是被加权求和的内容。
> 2. **两种配对方式不能混用。** 用相邻配对的代码加载 Hugging Face 的权重（或者反过来），形状完全对得上，不会报错，输出却是错的。
> 3. **用 KV Cache 生成时，新 token 的位置是 `start_pos`，不是 0。** 每一步只输入一个 token，如果每步都从位置 0 算转角，所有新 token 都被当成第一个 token（[第 7.1 节](#71-kv-cache生成时不重复计算)）。
> 4. **在分头之后做旋转。** 旋转作用在每个头的 $$d_h$$ 维上，不是整个 $$d$$ 维。

## 6. SwiGLU

[神经网络基础第 2.1.3 节](/deep-learning/nn-basics/#213-常用激活函数)介绍过 GLU 门控和 SiLU 激活，Stable Diffusion（见[SD 篇的整体流程](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流)）用的 GEGLU 也是同一类结构；这里讲 Llama 用的 SwiGLU。

**GLU 的想法。** 普通 MLP 是 $$W_2\,\sigma(W_1 x)$$。门控线性单元（GLU）多一个矩阵，用它的输出经过激活函数当作“门”，逐元素地乘到另一路线性输出上，决定每一维放多少过去。Shazeer [[5]](#ref-5) 比较了多种激活函数的 GLU，发现用 Swish（也叫 SiLU，$$\mathrm{silu}(z) = z\,\sigma(z)$$，其中 $$\sigma(z) = 1/(1+e^{-z})$$ 是 sigmoid）的版本效果最好，称为 SwiGLU。SiLU 的形状和 GELU 很像：$$z$$ 很大时约等于 $$z$$，$$z$$ 很负时趋于 0，在 0 附近平滑过渡，负半轴有一个小小的下凹（最小值约 $$-0.28$$），不像 ReLU 那样在 0 处折断。公式是：

<span id="eq-6"></span>

$$
\mathrm{SwiGLU}(x) = W_{\text{down}}\big(\mathrm{silu}(W_{\text{gate}}\, x) \odot W_{\text{up}}\, x\big)
\tag{6}
$$

**隐藏宽度为什么是 $$8d/3$$。** GLU 有三个矩阵，GPT-2 的 MLP（见[GPT-2 篇第 5.1 节](/deep-learning/gpt2-from-scratch/#51-mlp)）只有两个。为了参数量不变，把隐藏宽度从 $$4d$$ 缩到 $$\frac{2}{3}\cdot 4d = \frac{8d}{3}$$：$$3 \cdot d \cdot \frac{8d}{3} = 8d^2 = 2 \cdot d \cdot 4d$$。Llama 再把它向上取整到 256 的倍数：$$d = 4096$$ 时 $$\frac{8}{3}\cdot 4096 = 10923$$，取整为 11008（Llama 2 7B）；Llama 3 又乘了 1.3 的系数，得到 14336。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：SwiGLU 把隐藏宽度缩到 $$\frac{8}{3}d$$，为什么能同时让总参数量与前向计算量都和标准 $$4d$$ MLP 等价？</summary>

忽略偏置，标准两矩阵 GELU MLP 的权重为 $$W_1 \in \mathbb{R}^{4d \times d}$$ 与 $$W_2 \in \mathbb{R}^{d \times 4d}$$；SwiGLU（[式 (6)](#eq-6)）的三个权重矩阵为 $$W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{ff} \times d}$$ 与 $$W_{\text{down}} \in \mathbb{R}^{d \times d_{ff}}$$。按 [LLM 基础第 5.4 节](/deep-learning/llm-basics/#54-参数量和计算量)的口径，每个矩阵权重在单 token 前向中贡献 1 次乘加（即 2 次浮点运算），因此两者的参数量 $$N$$ 与单 token 前向矩阵乘计算量 $$\mathrm{FLOPs}$$ 分别为：

$$
\begin{aligned}
N_{\text{MLP}} &= 2 \cdot d \cdot (4d) = 8d^2, &
\mathrm{FLOPs}_{\text{MLP}} &= 2\, N_{\text{MLP}} = 16d^2, \\
N_{\text{SwiGLU}} &= 3 \cdot d \cdot d_{ff}, &
\mathrm{FLOPs}_{\text{SwiGLU}} &= 2\, N_{\text{SwiGLU}} = 6\, d\, d_{ff}.
\end{aligned}
$$

令 $$N_{\text{SwiGLU}} = N_{\text{MLP}}$$，立得：

$$
\begin{aligned}
3\, d\, d_{ff} = 8d^2 \implies d_{ff} = \frac{8}{3}\, d,
\end{aligned}
$$

此时 $$\mathrm{FLOPs}_{\text{SwiGLU}} = 6\, d \cdot \frac{8}{3} d = 16d^2 = \mathrm{FLOPs}_{\text{MLP}}$$，**参数量与主导计算量同步等价**（逐元素的 `silu` 与乘法仅占 $$O(d_{ff})$$，相对 $$O(d\,d_{ff})$$ 的矩阵乘可忽略）。工程上再向上取整到 256 的倍数，是为了对齐 GPU Tensor Core 的分块尺寸；而 Llama 3 在用 GQA 省下部分 K、V 投影参数后，把一部分参数预算补回 MLP，因此将 `ffn_hidden` 放大到 14336。顺便一提，稀疏混合专家模型（MoE）里的每个“专家”同样常采用 SwiGLU 结构，只需把 Llama `Block` 中的单个 `MLP` 替换成路由器和多个 SwiGLU 专家即可（见[MoE 篇第 3.1 节](/deep-learning/moe/#31-专家)和[第 6.4 节](/deep-learning/moe/#64-放进-llama)）。

</details>

```python
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))   # 式 (6)
```

**为什么门控有用。** 普通 MLP 的每个隐藏单元只能“按输入的大小决定输出多少”。门控把这件事拆成两路：一路决定“放不放”（$$\mathrm{silu}$$ 在负半轴接近 0），另一路决定“放什么”（线性，可正可负）。两者相乘让 MLP 能表示输入之间的乘法关系。Shazeer 的论文对此的说法很坦白：实验上就是更好，原因没有完全说清楚。

> **易错点**
>
> 1. **`gate_proj` 和 `up_proj` 不能交换。** $$\mathrm{silu}$$ 只作用在 `gate_proj` 的输出上；加载权重时两个矩阵形状相同，弄反了不会报错。
> 2. **比较结构时要让参数量相同。** 直接把 GELU MLP 换成隐藏宽度 $$4d$$ 的 SwiGLU，参数量多了一半，效果变好不能说明门控本身更好。

## 7. KV Cache 和 GQA

### 7.1 KV Cache：生成时不重复计算

本节讲 KV Cache 的原理和实现。它在推理服务里占多少显存、怎样分页管理和复用，见[高效推理篇第 3 节](/deep-learning/efficient-inference/#3-kv-cache)和[第 5 节](/deep-learning/efficient-inference/#5-批处理和显存管理)。

逐个 token 生成时，[GPT-2 的 `generate`](/deep-learning/gpt2-from-scratch/#10-生成) 每一步都把整段前文重新算一遍。看第 $$t$$ 步：新 token 的查询 $$q_t$$ 要和前面所有位置的键、值做注意力，

$$
o_t = \mathrm{softmax}\!\left(\frac{q_t\,[k_1, \dots, k_t]^\top}{\sqrt{d_h}}\right)[v_1, \dots, v_t]
$$

因果注意力里，位置 $$n$$ 的 $$k_n$$、$$v_n$$ 只依赖 $$x_{\le n}$$，之后永远不会变。所以只需要**把每一层算过的 K、V 存下来**，每一步只为新 token 算 Q、K、V，新的 K、V 接到缓存后面，再用新 token 的 Q 去注意全部缓存。

生成分成两个阶段：

- **prefill**：把整个提示一次性输入，并行算出所有位置的 K、V 存进缓存，和训练时的前向一样；
- **decode**：每步输入一个新 token，它的位置是当前缓存的长度 `start_pos`。

```python
def forward(self, x, cos, sin, start_pos=0, use_cache=False):
    ...  # 算 q、k、v，并用位置 start_pos.. 旋转
    if use_cache:
        if start_pos == 0:                                # prefill：缓存从头开始
            self.cache_k, self.cache_v = k, v
        else:                                             # decode：接在后面
            self.cache_k = torch.cat([self.cache_k, k], dim=2)
            self.cache_v = torch.cat([self.cache_v, v], dim=2)
        k, v = self.cache_k, self.cache_v                 # [B, h_kv, start_pos + T, hd]
    S = k.shape[2]
    ...
    if T == S:                                            # 训练或 prefill：普通的因果掩码
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:                                                 # decode：第 t 个查询在位置 S - T + t
        mask = torch.ones(T, S, dtype=torch.bool).tril(S - T)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–9 行**：当 `use_cache=True` 时，若 `start_pos == 0`（一次新生成的 prefill 阶段），直接把当前算出的 `k`、`v` 写入缓存，清掉上一次请求的残留；否则（decode 阶段）沿序列维 `dim=2` 把新 token 的 `k`、`v` 拼接到历史缓存末尾，随后令 `k, v` 指向完整缓存 `[B, h_kv, start_pos + T, hd]`（注意缓存发生在 GQA 复制之前，只存 $$h_{kv}$$ 个头）。
- **第 10 行**：取完整键/值长度 `S = k.shape[2]`；在省略号处若 `h_kv < h`，再按 [第 7.2 节](#72-mhamqagqa) 用 `repeat_interleave` 把 `k`、`v` 扩展到 $$h$$ 个头。
- **第 12–13 行**：训练或 prefill 时查询数等于键数（$$T = S$$），直接启用 `is_causal=True` 让 PyTorch 调用融合的因果 FlashAttention kernel，无需在显存里显式构造掩码矩阵。
- **第 14–16 行**：当 $$T < S$$（decode 阶段，包括单步 $$T=1$$ 或投机解码等多 token 验证场景），构造 $$T \times S$$ 布尔矩阵并用 `.tril(S - T)` 将主对角线右移 $$S - T$$ 列，使第 $$t$$ 个新查询恰能看到所有位置 $$\le S - T + t$$ 的历史与当前键，传入 `attn_mask=mask` 完成注意力计算。

</details>

代码里有三处要和缓存对齐：

1. **RoPE 的位置。** 新 token 的转角从 `start_pos` 开始算（[第 8.2 节](#82-模型主体)的 `rope_cos_sin(T, …, start_pos)`），而不是从 0 开始；否则每个新 token 都被当成序列的第一个 token。
2. **掩码按右下角对齐。** 这一步有 $$T$$ 个查询、$$S$$ 个键（$$S$$ 包括缓存），第 $$t$$ 个查询（$$t = 0, \dots, T-1$$）在整条序列里的位置是 $$S - T + t$$，能看到位置 $$\le S - T + t$$ 的键。所以掩码是 $$T \times S$$ 的下三角、对角线向右偏移 $$S - T$$，即 `tril(S - T)`。例如 $$S = 5$$、$$T = 2$$ 时两行分别是 `1 1 1 1 0` 和 `1 1 1 1 1`。`is_causal=True` 按左上角对齐，只在 $$T = S$$ 时正确；decode 时 $$T = 1$$，新 token 能看到全部缓存，也可以不加掩码。
3. **缓存从哪里开始。** `start_pos == 0` 时把缓存整个替换掉，这样每次新的生成都从空缓存开始；之后每一步 `start_pos` 加上这一步输入的 token 数（[第 8.2 节](#82-模型主体)的 `generate`）。

生成 $$n$$ 个 token，不用缓存要做 $$1 + 2 + \dots + n = O(n^2)$$ 个 token 的前向；用缓存每步只算 1 个 token，共 $$O(n)$$ 个（注意力本身每步仍要读整个缓存）。[第 8.3 节](#83-检验和-hugging-face-逐位一致)检查了用和不用缓存的生成结果完全相同，[第 9.3 节](#93-kv-cache-的速度)测了速度。代价是显存：**每个 token 在每一层都要存一份 K 和一份 V**，

<span id="eq-7"></span>

$$
\text{每个 token 的缓存} = 2 \times L \times h_{kv} \times d_h \times \text{每个数的字节数}
\tag{7}
$$

> **易错点**
>
> 1. **RoPE 位置或掩码写错时，模型照样能输出**，只是结果变差，很难从样本上看出来。检查的办法是用和不用缓存各贪心生成一段，两者必须逐个 token 相同（[第 8.3 节](#83-检验和-hugging-face-逐位一致)）。
> 2. **缓存按 $$h_{kv}$$ 个头存。** 如果先把 K、V 复制给所有查询头（[第 7.2 节](#72-mhamqagqa)）再存进缓存，结果不变，但缓存大了 $$h/h_{kv}$$ 倍，GQA 就白做了。

### 7.2 MHA、MQA、GQA

按式 (7) 算，bf16 下每个 token 的 KV Cache：

| 模型 | $$L$$ | $$h_{kv}$$ | $$d_h$$ | 每个 token | 一条 4K 长的序列 |
|---|---|---|---|---|---|
| GPT-2 small | 12 | 12 | 64 | 36 KiB | （上下文只有 1K） |
| Llama 2 7B（MHA） | 32 | 32 | 128 | 512 KiB | 2 GiB |
| Llama 3 8B（GQA） | 32 | **8** | 128 | **128 KiB** | 512 MiB |

一个 7B 模型的权重在 bf16 下约 13.5 GB；用 MHA 时，同时处理七条 4K 长的序列，缓存就超过了权重本身。服务时能同时处理多少请求，主要受缓存大小限制，而 decode 阶段每一步都要把整个缓存从显存读一遍，缓存越大越慢。

减小缓存的办法是**减少 K、V 的头数**，让多个查询头共用：

- **MHA**（multi-head attention，即普通的多头注意力，见 [Transformer 篇第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)）：$$h_{kv} = h$$，每个查询头有自己的 K、V；
- **MQA**（multi-query attention，Shazeer 2019 [[4]](#ref-4)）：$$h_{kv} = 1$$，所有头共用一份，缓存最小，但质量有可见的下降，训练也不稳定；
- **GQA**（grouped-query attention [[4]](#ref-4)）：介于两者之间，$$h$$ 个查询头分成 $$h_{kv}$$ 组，每组共用一份 K、V。Llama 3 用 32 个查询头、8 组，缓存是 MHA 的 1/4，质量接近 MHA。

<figure class="lm-fig">
<svg viewBox="0 0 780 200" role="img" aria-label="MHA、GQA、MQA 的查询头与 K/V 头">
  <g font-size="11">
  <text x="130" y="20" text-anchor="middle" font-weight="600">MHA：h_kv = h</text>
  <text x="390" y="20" text-anchor="middle" font-weight="600">GQA：h_kv = 2</text>
  <text x="650" y="20" text-anchor="middle" font-weight="600">MQA：h_kv = 1</text>
  </g>
  <g fill="#e6eef6" stroke="#2f5d8a">
    <rect x="40" y="40" width="34" height="24" rx="4"/><rect x="85" y="40" width="34" height="24" rx="4"/><rect x="130" y="40" width="34" height="24" rx="4"/><rect x="175" y="40" width="34" height="24" rx="4"/>
    <rect x="300" y="40" width="34" height="24" rx="4"/><rect x="345" y="40" width="34" height="24" rx="4"/><rect x="390" y="40" width="34" height="24" rx="4"/><rect x="435" y="40" width="34" height="24" rx="4"/>
    <rect x="560" y="40" width="34" height="24" rx="4"/><rect x="605" y="40" width="34" height="24" rx="4"/><rect x="650" y="40" width="34" height="24" rx="4"/><rect x="695" y="40" width="34" height="24" rx="4"/>
  </g>
  <g fill="#f8ece0" stroke="#b5651d">
    <rect x="40" y="130" width="34" height="24" rx="4"/><rect x="85" y="130" width="34" height="24" rx="4"/><rect x="130" y="130" width="34" height="24" rx="4"/><rect x="175" y="130" width="34" height="24" rx="4"/>
    <rect x="322" y="130" width="34" height="24" rx="4"/><rect x="412" y="130" width="34" height="24" rx="4"/>
    <rect x="627" y="130" width="34" height="24" rx="4"/>
  </g>
  <g stroke="#667085">
    <path d="M57 64 V130 M102 64 V130 M147 64 V130 M192 64 V130"/>
    <path d="M317 64 L339 130 M362 64 L339 130 M407 64 L429 130 M452 64 L429 130"/>
    <path d="M577 64 L644 130 M622 64 L644 130 M667 64 L644 130 M712 64 L644 130"/>
  </g>
  <g class="sm" text-anchor="middle">
    <text x="20" y="57" class="sm">Q</text><text x="16" y="147" class="sm">K,V</text>
    <text x="130" y="180" class="sm">缓存 4 份</text><text x="390" y="180" class="sm">缓存 2 份；每 2 个查询头一组</text><text x="650" y="180" class="sm">缓存 1 份</text>
  </g>
</svg>
<figcaption>4 个查询头时的三种注意力。查询头的数量和计算方式都不变，变的只是 K、V 有几份。</figcaption>
</figure>

GQA 的代码改动很小：K、V 的投影只输出 $$h_{kv} d_h$$ 维，缓存也按 $$h_{kv}$$ 个头存；算注意力之前，把每个 K/V 头复制给它那一组的查询头用：

```python
rep = self.h // self.h_kv                     # 每组几个查询头
k = k.repeat_interleave(rep, dim=1)           # [B, h_kv, S, hd] -> [B, h, S, hd]
v = v.repeat_interleave(rep, dim=1)
```

复制只发生在计算时，缓存里存的仍然是 $$h_{kv}$$ 个头。高效的推理 kernel（如 FlashAttention，见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention)）直接按组索引，连这次复制都省掉。从已有的 MHA 模型得到 GQA 模型，GQA 论文的做法是把同一组的 K、V 投影矩阵取平均，再用约 5% 的原始训练量继续训练。更进一步把 K、V 压进低秩潜空间的 MLA 见[高效推理篇第 3.3 节](/deep-learning/efficient-inference/#33-kv-cache-的显存以及-mqagqamla)。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：GQA 对 KV Cache 显存占用与 decode 阶段算术强度的精确缩放比是多少？</summary>

记每组共用同一份 K、V 的查询头数为分组因子 $$g = h / h_{kv}$$（MHA 为 $$g = 1$$，Llama 3 8B 为 $$g = 32 / 8 = 4$$，MQA 为 $$g = h$$），每个数值占 $$b$$ 字节（bf16 下 $$b = 2$$）。

1. **KV Cache 显存与单步访存量严格缩为 $$1/g$$**：对 batch 大小 $$B$$、已缓存长度 $$S$$ 的请求，由 [式 (7)](#eq-7) 直接可得：

$$
\begin{aligned}
M_{\text{KV}}^{\text{GQA}}
&= 2\, B\, S\, L\, h_{kv}\, d_h\, b
= \frac{1}{g}\, M_{\text{KV}}^{\text{MHA}}.
\end{aligned}
$$

2. **decode 阶段注意力的算术强度严格提升 $$g$$ 倍**：在单步 decode（$$T = 1$$）里，单层单条序列的所有 $$h$$ 个查询头都要和长度为 $$S$$ 的缓存算 $$q_t K^\top$$ 与 $$P V$$，因此总矩阵乘计算量**完全不变**，而从 HBM 读入缓存的字节数下降 $$g$$ 倍：

$$
\begin{aligned}
\mathrm{FLOPs}_{\text{attn}} &= 2\,(h\, S\, d_h) + 2\,(h\, S\, d_h) = 4\, h\, S\, d_h, \\
\mathrm{Bytes}_{\text{KV}} &= 2\, h_{kv}\, S\, d_h\, b = \frac{2}{g}\, h\, S\, d_h\, b, \\
\mathrm{AI}_{\text{attn}}^{\text{GQA}}
&= \frac{\mathrm{FLOPs}_{\text{attn}}}{\mathrm{Bytes}_{\text{KV}}}
= \frac{4\, h\, S\, d_h}{\frac{2}{g}\, h\, S\, d_h\, b}
= \frac{2g}{b}
= g \cdot \mathrm{AI}_{\text{attn}}^{\text{MHA}}.
\end{aligned}
$$

在 bf16（$$b = 2$$）下，MHA 的 decode 注意力算术强度只有 $$1\ \text{FLOP/Byte}$$，远远低于现代 GPU 数百 $$\text{FLOP/Byte}$$ 的计算/带宽拐点，严重受显存带宽限制（见[高效推理篇第 1.2 节](/deep-learning/efficient-inference/#12-为什么-decode-卡在显存带宽上)）。Llama 3 8B 取 $$g = 4$$ 后，不仅把单条序列的缓存占满量压低 $$4\times$$（同等显存下可承载 $$4\times$$ 更大的并发 batch），同时把每读一份 K、V 复用的计算量提高到 $$4\ \text{FLOP/Byte}$$。注意：这一带宽收益要求底层 kernel 直接按组复用片上 SRAM 中的 K、V，而不是像教学代码那样在显存里用 `repeat_interleave` 真的复制一份。

</details>

> **易错点**
>
> 1. **`repeat_interleave` 和 `repeat` 不一样。** 前者得到 $$k_0, k_0, k_1, k_1$$（K/V 头 $$j$$ 服务查询头 $$j \cdot \text{rep}$$ 到 $$(j+1)\cdot\text{rep}-1$$），后者得到 $$k_0, k_1, k_0, k_1$$。Hugging Face 的 checkpoint 按前者训练，用后者形状相同、结果错误。

## 8. 完整模型和真实权重

### 8.1 其余的小改动

- **去掉偏置。** 所有线性层都没有偏置，RMSNorm 也没有。偏置在大模型里作用很小：每个子层的输入都先经过归一化，输出又加回宽度上千的残差流，一个常数平移很容易被其他参数吸收。PaLM 报告去掉偏置让大模型训练更稳定，参数也少一点。
- **输出层是否和 embedding 共享。** Llama 的 7B 及以上不共享（词表 128K 时，共享能省的参数只占总量的 6%，不共享更灵活）；SmolLM2 这类小模型仍然共享（见 [GPT-2 篇第 6.1 节](/deep-learning/gpt2-from-scratch/#61-embedding权重共享和前向)），因为 embedding 占小模型参数的比例很大（SmolLM2-135M 里约 21%）。
- **词表变大。** Llama 1/2 用 32000 的 SentencePiece BPE（Google 的分词库，直接在原始文本上训练 BPE，不需要先按空格切词，见[LLM 基础第 4.2 节](/deep-learning/llm-basics/#42-bpe-的训练)），Llama 3 换成 128256 的 tiktoken 式 BPE（tiktoken 见 [GPT-2 篇第 8.2 节](/deep-learning/gpt2-from-scratch/#82-分词用-gpt-2-自己的分词器)，两种分词器的差异对比见[LLM 基础第 4.5 节](/deep-learning/llm-basics/#45-特殊-token模型词表扩展与-sentencepiece-的差异)），同样的文本 token 数更少，多语言更好。
- **上下文变长**：2048（Llama 1）、4096（Llama 2）、8192（Llama 3）、128K（Llama 3.1）。
- **训练配方基本不变**：AdamW（[神经网络基础第 3.2 节](/deep-learning/nn-basics/#32-优化器与学习率)）$$(0.9, 0.95)$$、权重衰减 0.1、预热加余弦、梯度裁剪 1.0，和 [GPT-2 篇第 9.1 节](/deep-learning/gpt2-from-scratch/#91-训练配方)相同。

### 8.2 模型主体

```python
class Llama(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = nn.ModuleDict(dict(
            embed_tokens=nn.Embedding(cfg.vocab_size, cfg.n_embd),     # 没有位置 embedding
            layers=nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
            norm=RMSNorm(cfg.n_embd, cfg.norm_eps)))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:                                       # 小模型共享，大模型不共享
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, idx, targets=None, start_pos=0, use_cache=False):
        B, T = idx.shape
        x = self.model.embed_tokens(idx)
        cos, sin = rope_cos_sin(T, self.cfg.n_embd // self.cfg.n_head,
                                self.cfg.rope_theta, start_pos)       # 所有层共用同一组转角
        for layer in self.model.layers:
            x = layer(x, cos, sin, start_pos, use_cache)               # 式 (1)
        logits = self.lm_head(self.model.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
```

生成时，第一步输入整个提示（`start_pos = 0`），之后每步只输入上一步生成的那个 token，`start_pos` 累加：

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    out, cur, start = idx, idx, 0
    for _ in range(max_new_tokens):
        logits, _ = self(cur, start_pos=start, use_cache=True)
        start += cur.shape[1]
        logits = logits[:, -1, :] / temperature
        ...                                                          # top-k，和 GPT-2 相同
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        out, cur = torch.cat([out, nxt], dim=1), nxt                 # 下一步只输入新 token
    return out
```

### 8.3 检验：和 Hugging Face 逐位一致

参数名和 Hugging Face 相同，加载权重就是 `load_state_dict`，不需要任何转置或改名：

```python
@classmethod
def from_pretrained(cls, name):
    from transformers import AutoConfig, AutoModelForCausalLM
    hc = AutoConfig.from_pretrained(name)
    cfg = LlamaConfig(vocab_size=hc.vocab_size, n_layer=hc.num_hidden_layers,
                      n_head=hc.num_attention_heads, n_kv_head=hc.num_key_value_heads,
                      n_embd=hc.hidden_size, ffn_hidden=hc.intermediate_size,
                      norm_eps=hc.rms_norm_eps, rope_theta=hc.rope_theta,
                      tie_embeddings=hc.tie_word_embeddings,
                      max_seq_len=hc.max_position_embeddings)
    model = cls(cfg)
    sd = AutoModelForCausalLM.from_pretrained(name).state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if "rotary_emb" not in k},
                          strict=False)
    return model
```

做了三项检查：

| 检查 | 结果 |
|---|---|
| 随机初始化一个 3 层、8 个查询头、2 个 K/V 头的 `LlamaForCausalLM`，权重复制进本文的模型 | 参数名完全相同；logits 最大差 **0.0** |
| 同一个模型贪心生成 40 个 token，用和不用 KV Cache | 完全相同 |
| 在一台 MacBook 的 CPU 上（PyTorch 2.8、transformers 4.57）加载真实的 SmolLM2-135M | 参数量 134,515,008，和 Hugging Face 相同；logits 最大差 $$5\times10^{-5}$$（fp32 下运算顺序不同带来的误差），每个位置的 argmax 相同；贪心生成 40 个 token，和 Hugging Face 的 `generate` 逐个相同 |

用本文的 `generate` 让 SmolLM2-135M 续写（贪心）：

```
Gravity is the force that holds the Earth and the Moon together.

The Moon is a satellite of the Earth. It is a rocky body that orbits the Earth.
The Moon is the only natural satellite of the Earth.
```

温度（见[LLM 基础第 6.3 节](/deep-learning/llm-basics/#63-温度)）0.8、top-k（见[LLM 基础第 6.4 节](/deep-learning/llm-basics/#64-top-k-和-top-p)）50 的一条采样：

```
Once upon a time, in a land far, far away, there was a magical place called the
Realm of Reality. In this magical place, everyone was different, and some people
liked to be alone, while others wanted to be with friends.
```

同一台机器上生成 200 个 token：用 KV Cache 2.3 秒，不用 8.6 秒。

## 9. 实验：在 Tiny Shakespeare 上从 GPT-2 逐项换成 Llama

### 9.1 逐项替换

数据、分词器和训练配方与 [GPT-2 篇第 12 节](/deep-learning/gpt2-from-scratch/#12-实验在-tiny-shakespeare-上训练小-gpt)相同（BPE-1024，batch 32 × 128，随机窗口，dropout 0.2，AdamW，峰值学习率 $$10^{-3}$$，余弦衰减到 $$10^{-4}$$），只是总步数从 2000 减到 600、预热从 100 步改为 50 步；模型 6 层、$$d = 192$$、6 个头，输出层不共享。从 GPT-2 出发，每一行在上一行的基础上多换一处，各训练 600 步（CPU 上每个约 6 分钟），报告整个验证集上的损失：

| 模型 | 参数量 | 第 200 步 | 第 400 步 | 第 600 步 | 相对上一行 |
|---|---|---|---|---|---|
| GPT-2（LayerNorm、学出来的位置表、GELU MLP、有偏置） | 309 万 | 4.222 | 3.981 | 3.883 | |
| + RMSNorm | 308 万 | 4.225 | 3.977 | 3.883 | 0.000 |
| + RoPE | 306 万 | 3.962 | 3.732 | **3.651** | **−0.232** |
| + SwiGLU（隐藏宽度 $$8d/3$$，参数量不变） | 306 万 | 3.868 | 3.579 | **3.473** | **−0.178** |
| + 去掉偏置、GQA（6 个查询头共用 2 组 K、V）= Llama | 276 万 | 3.901 | 3.587 | 3.480 | +0.007 |

![从 GPT-2 逐项换成 Llama 的验证损失曲线](/deep-learning/assets/gpt2-to-llama/ladder.png)

GPT-2 和最后一行各用另一个随机种子重跑了一次，第 600 步分别是 3.884 和 3.478，和第一次相差不到 0.003，所以表中 0.1 以上的差别不是随机波动。

1. **RMSNorm 和 LayerNorm 几乎完全一样**（都是 3.883）。这和论文的结论一致：RMSNorm 的好处是省计算，不是效果更好。
2. **RoPE 的提升最大**，同样 600 步验证损失低 0.23。学出来的位置表要从数据里为 128 个位置各学一个向量，并且“相隔几个 token”的规律要在每个位置分别学；RoPE 不需要学任何位置参数，相对位置直接体现在注意力分数里。数据只有 41 万 token、只训练 600 步时，这个差别特别明显。
3. **SwiGLU 在参数量不变的情况下又降低了 0.18。**
4. **去掉偏置、换成 GQA，损失基本不变**（+0.007），参数少了 10%，生成时的 KV Cache 小 3 倍。GQA 的目的本来就是在质量基本不变的前提下省缓存。

这个实验的规模很小（300 万参数、600 步），能说明的是“每一处改动在这里都有效或无害，并且方向和文献一致”。各项改动在几十亿参数的模型上的收益要小得多，不能把这里的数字直接外推到大模型上；Llama 选择这套结构，依据的是各家在大模型上反复验证的结果。

### 9.2 长度外推

两个模型都只在长度 128 的窗口上训练过。用不同长度的窗口评估验证损失：

| 评估窗口长度 | 64 | 128（训练长度） | 256 | 512 |
|---|---|---|---|---|
| 学出来的位置表（“+ RMSNorm” 一行） | 3.884 | 3.883 | 无法运行 | 无法运行 |
| RoPE（“+ RoPE” 一行） | 3.665 | **3.651** | 3.709 | 3.900 |

1. 学出来的位置表只有 128 行，位置 128 及以后没有向量，模型根本无法处理更长的输入。
2. RoPE 可以处理任意长度，但**超过训练长度后损失变差**：256 时比 128 高 0.06，512 时高 0.25。更长的上下文本来应该让预测更准，这里却更差，因为注意力从没见过这么大的相对距离，那些转角组合对模型来说是陌生的。这就是 [第 5.5 节](#55-基数-theta-和更长的上下文) 说的“能运行不等于能外推”，也是长上下文模型都要在长文本上继续训练、并调整 RoPE 频率的原因。
3. 窗口 64 比 128 略差，是因为每个位置能看到的上文更短。

### 9.3 KV Cache 的速度

一个随机初始化的 3400 万参数模型（8 层、$$d = 512$$、8 个头，词表 8192），从 16 个 token 的提示开始贪心生成 512 个 token，CPU：

| 设置 | 生成 512 个 token 的时间 | 每个 token 的缓存（fp32） |
|---|---|---|
| 不用 KV Cache，8 个 K/V 头 | 29.24 秒 | 0 |
| KV Cache，8 个 K/V 头（MHA） | 3.73 秒 | 32 KiB |
| KV Cache，2 个 K/V 头（GQA） | 2.86 秒 | 8 KiB |

1. **KV Cache 快 7.8 倍**（29.24 / 3.73），而且生成越长差距越大：不用缓存时第 $$n$$ 步要算 $$n$$ 个 token，用缓存时只算 1 个。
2. **GQA 的缓存小 4 倍**，速度也略快（K、V 的投影更小，每步读的缓存也更少）。在 GPU 上 decode 主要受显存带宽限制，缓存小带来的加速比 CPU 上更明显。
3. 这里是随机初始化的模型，只测速度。真实模型上的结果见 [第 8.3 节](#83-检验和-hugging-face-逐位一致)：SmolLM2-135M 生成 200 个 token，用缓存 2.3 秒，不用 8.6 秒。

## 10. 总结

| 改动 | 公式或做法 | 代码要点 | 主要收益 |
|---|---|---|---|
| RMSNorm | [式 (2)](#eq-2)：只除以均方根 | fp32 里算；`weight` 初始化为 1；无偏置 | 更简单、更快 |
| RoPE | [式 (3)](#eq-3)–[(5)](#eq-5)：按位置旋转 Q、K | 不旋转 V；配对方式和权重一致；位置从 `start_pos` 开始 | 注意力只依赖相对位置；无长度上限 |
| SwiGLU | [式 (6)](#eq-6)：门控 MLP | 隐藏宽度约 $$8d/3$$；`silu` 只作用于 gate | 同参数量下效果更好 |
| KV Cache | 缓存每层的 K、V | prefill 一次，decode 每步一个 token；掩码右下角对齐 | 生成 $$O(n^2) \to O(n)$$ |
| GQA | $$h$$ 个查询头分 $$h_{kv}$$ 组共用 K、V | K、V 投影只有 $$h_{kv} d_h$$ 维；`repeat_interleave` | 缓存小 $$h/h_{kv}$$ 倍，[式 (7)](#eq-7) |
| 其余 | 去掉偏置；大模型不共享输出层；更大的词表和更长的上下文 | 参数名和 Hugging Face 一致，直接加载 | |

## 11. 自检

1. Llama 相对 GPT-2 改了哪五处？哪些地方没有变？
2. RMSNorm 和 LayerNorm 的区别是什么？为什么平方和要在 fp32 里算？
3. GPT-2 学出来的位置表有哪两个问题？
4. 为什么旋转之后，查询和键的内积只依赖相对位置？写出推导。
5. RoPE 里不同维度对的转速为什么不同？$$\theta$$ 从 10000 提高到 500000 有什么作用？
6. 为什么 V 不旋转？
7. RoPE 的两种维度配对方式有什么区别？用错了会发生什么？
8. SwiGLU 的隐藏宽度为什么是 $$8d/3$$ 而不是 $$4d$$？
9. KV Cache 为什么可行？prefill 和 decode 两个阶段分别做什么？
10. decode 时为什么不能直接用 `is_causal=True`？新 token 的 RoPE 位置是多少？
11. 按式 (7) 算一下 Llama 3 8B 每个 token 的 KV Cache，和同样大小的 MHA 模型比较。
12. MHA、MQA、GQA 的区别是什么？GQA 为什么用 `repeat_interleave` 而不是 `repeat`？
13. 在本文的小实验里，哪一项改动的效果最明显？为什么在这种规模下很难看出每一项的作用？
14. RoPE 的模型能处理比训练时更长的输入吗？效果怎样？

<details markdown="1">
<summary>参考答案</summary>

1. 归一化（RMSNorm）、位置信息（RoPE）、MLP（SwiGLU）、K/V 的头数（GQA）、偏置（全部去掉）。decoder-only、pre-norm、残差流、因果掩码（见[LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)）、预测下一个 token、训练配方都没有变。
2. RMSNorm 不减均值、没有偏置，只除以均方根再乘以 $$g$$。$$d$$ 个平方相加，bf16 的精度不够，误差会进入每一层的输入。
3. 长度固定（表外的位置没有向量）；编码的是绝对位置，“相隔几个 token”这种相对关系要在每个位置分别学。
4. $$\tilde q_m^\top \tilde k_n = (R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k$$，用到 $$R_m^\top = R_{-m}$$ 和旋转角相加。
5. 快的对在相邻 token 之间转角差别大，用来区分近距离；慢的对要很长距离才转一圈，用来区分远距离。提高 $$\theta$$ 让慢的对转得更慢，在更长的上下文里转角仍不重复。
6. 位置只需要影响“注意谁”（注意力分数），不需要改变被取出的内容；旋转 V 会把位置信息混进输出的表示里。
7. Hugging Face 把第 $$i$$ 和第 $$i + d_h/2$$ 维配对，Meta 原始代码把第 $$2i$$ 和第 $$2i+1$$ 维配对，两者差一个维度排列。用错了形状完全对得上，不报错，但旋转的是错误的维度对，输出全错。
8. SwiGLU 有三个矩阵，宽度取 $$8d/3$$ 时参数量 $$3 \cdot d \cdot 8d/3 = 8d^2$$，和两个矩阵、宽度 $$4d$$ 的 GELU MLP 相同，比较才公平。
9. 因果注意力里前面位置的 K、V 只依赖前面的 token，生成新 token 时不会变。prefill 一次算出整个提示的 K、V 并缓存；decode 每步只算新 token 的 Q、K、V，把 K、V 接到缓存后面，用 Q 注意整个缓存。
10. `is_causal=True` 按左上角对齐，查询数少于键数时会掩掉缓存里的位置；要让第 $$t$$ 个新查询看到位置 $$\le S - T + t$$ 的键。新 token 的位置是 `start_pos`，即缓存里已有的 token 数。
11. $$2 \times 32 \times 8 \times 128 \times 2$$ 字节 = 128 KiB；MHA（Llama 2 7B，32 个 K/V 头）是 512 KiB，GQA 小 4 倍。
12. MHA 每个查询头一份 K、V；MQA 所有头共用一份；GQA 分组共用。checkpoint 训练时 K/V 头 $$j$$ 服务的是相邻的一组查询头，`repeat_interleave` 得到 $$k_0,k_0,k_1,k_1$$ 才和它对应。
13. RoPE（−0.23）和 SwiGLU（−0.18）；RMSNorm 和 LayerNorm 几乎相同，去掉偏置加 GQA 基本不变但省参数和缓存。模型只有 300 万参数、训练 600 步，学出来的位置表在这种数据量下特别吃亏；这些改动在大模型上的收益小得多，而且各项之间有相互作用，小实验只能说明方向。
14. 能运行（学出来的位置表在 128 之后根本无法运行），但没有在更长的位置上训练过，超过训练长度后损失变差（本文的实验里 512 比 128 高 0.25）。要真正用更长的上下文，需要调整 RoPE 的频率并在长文本上继续训练。

</details>

## 12. 要点回顾

- Llama 相对 GPT-2 只改了五处：**RMSNorm**、**RoPE**、**SwiGLU**、**GQA**、**去掉偏置**；pre-norm 残差结构、因果注意力和训练配方都不变。
- RMSNorm 只除以均方根（[式 (2)](#eq-2)），在 fp32 里算。
- RoPE 按位置旋转 Q 和 K，内积只依赖相对位置（[式 (3)](#eq-3)）；每对维度一个频率（[式 (4)](#eq-4)）；只转 Q、K，配对方式要和权重一致。
- SwiGLU 是门控 MLP（[式 (6)](#eq-6)），隐藏宽度约 $$8d/3$$，参数量和 GELU MLP 相同。
- KV Cache 把生成从 $$O(n^2)$$ 降到 $$O(n)$$ 次 token 前向；代价是每个 token $$2 L h_{kv} d_h$$ 个数的显存（[式 (7)](#eq-7)）。GQA 让几个查询头共用 K、V，Llama 3 8B 的缓存因此是 MHA 的 1/4。
- 参数名和 Hugging Face 一致，本文的实现和 `LlamaForCausalLM` 输出逐位相同，可以直接加载 SmolLM2-135M。
- 实验：从 GPT-2 逐项换成 Llama，RoPE 和 SwiGLU 分别把验证损失降低 0.23 和 0.18，RMSNorm 和 GQA 基本不变；RoPE 能运行在比训练更长的输入上，但损失变差；KV Cache 让生成快 7.8 倍，GQA 再把缓存缩小 4 倍。
