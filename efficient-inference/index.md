---
date: 2026-11-28 10:52:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [KV Cache, FlashAttention, Quantization, LLM, Systems, Transformer]
keywords: >-
  LLM inference, KV cache, prefill, decode, memory-bound, roofline, MQA, GQA, FlashAttention, online softmax, continuous batching, PagedAttention, vLLM, quantization, GPTQ, AWQ, speculative decoding, diffusion inference.
summary: >-
  大模型训练好之后怎样高效地用起来。从自回归生成的两个阶段（prefill 和 decode）出发，解释为什么推理通常卡在显存带宽而不是算力上，然后逐个介绍主要的优化：KV Cache 及其显存计算、MQA / GQA、FlashAttention 的分块和在线 softmax、连续批处理和 PagedAttention（vLLM）、权重量化、投机解码，以及推理时的并行和评价指标；最后对照扩散模型的推理加速。每部分配有图、公式和可以运行的 PyTorch 代码。
layout: note
title: "高效推理：KV Cache、FlashAttention 与大模型推理优化"
description: "How trained large models are served efficiently: prefill and decode, why inference is memory-bound, the KV cache and its memory, MQA and GQA, FlashAttention with tiling and online softmax, continuous batching and PagedAttention (vLLM), weight quantization, speculative decoding, parallelism and metrics for serving, and a comparison with diffusion model inference."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;fill:#475467}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 高效推理：KV Cache、FlashAttention 与大模型推理优化

[上一篇](/deep-learning/large-scale-training/)讲的是怎样用很多张卡把模型训练出来。这一篇讲训练好之后怎样**用**它：给一段 prompt，让模型尽快、尽量便宜地生成回答。

推理和训练的关注点很不一样：

| | 训练 | 推理 |
|---|---|---|
| 计算 | 前向 + 反向 + 参数更新 | 只有前向 |
| 显存里的大头 | 优化器状态、梯度、激活值 | 权重和 **KV Cache** |
| 一次处理多少 | 一个大 batch，所有 token 同时算 | 文本生成时**一次只生成一个 token**，用户请求随时到来、长度各不相同 |
| 关心的指标 | 总训练时间、MFU | 首 token 延迟、每个 token 的生成速度、每秒服务的总 token 数、每个 token 的成本 |
| 瓶颈 | 通常是算力 | 通常是**显存带宽** |

本文以 LLM（自回归 Transformer）的推理为主线，因为 KV Cache、PagedAttention、投机解码这些方法都是为它设计的；FlashAttention 和量化对训练、对扩散模型也同样有用。最后一节对照扩散模型的推理加速。

## 参考资料

本文主要参考 FlashAttention [1]、vLLM / PagedAttention [2]、投机解码 [3]、GQA [4]、GPTQ [5] 和 AWQ [6]，其余几篇是正文提到的方法的出处。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] FlashAttention**：Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022. [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)。分块计算和在线 softmax，不存 $$T \times T$$ 的注意力矩阵。
- <a id="ref-2"></a>**[2] vLLM / PagedAttention**：Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023. [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)。像操作系统的分页一样管理 KV Cache。
- <a id="ref-3"></a>**[3] 投机解码**：Leviathan et al. *Fast Inference from Transformers via Speculative Decoding*. ICML 2023. [arxiv.org/abs/2211.17192](https://arxiv.org/abs/2211.17192)。小模型起草、大模型验证，输出分布和大模型完全相同。
- <a id="ref-4"></a>**[4] GQA**：Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. [arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)。多个 query 头共享一组 K、V，减小 KV Cache。
- <a id="ref-5"></a>**[5] GPTQ**：Frantar et al. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023. [arxiv.org/abs/2210.17323](https://arxiv.org/abs/2210.17323)。逐层把权重量化到 3–4 位。
- <a id="ref-6"></a>**[6] AWQ**：Lin et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys 2024. [arxiv.org/abs/2306.00978](https://arxiv.org/abs/2306.00978)。按激活值的大小保护重要的权重通道。
- <a id="ref-7"></a>**[7] 投机采样（DeepMind）**：Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. [arxiv.org/abs/2302.01318](https://arxiv.org/abs/2302.01318)。和 [3] 同期独立提出同样的接受 / 拒绝规则，在 Chinchilla 70B 上加速 2–2.5 倍。
- <a id="ref-8"></a>**[8] Orca**：Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models*. OSDI 2022. [usenix.org](https://www.usenix.org/conference/osdi22/presentation/yu)。按迭代调度（iteration-level scheduling），即连续批处理。
- <a id="ref-9"></a>**[9] LLM.int8()**：Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022. [arxiv.org/abs/2208.07339](https://arxiv.org/abs/2208.07339)。激活值的离群特征和混合精度分解。
- <a id="ref-10"></a>**[10] MLA（DeepSeek-V2）**：DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. 2024. [arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)。Multi-head Latent Attention，把 K、V 压缩成低维潜在向量缓存。
- <a id="ref-11"></a>**[11] MQA**：Noam Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need*. 2019. [arxiv.org/abs/1911.02150](https://arxiv.org/abs/1911.02150)。所有 query 头共享一组 K、V。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 推理的两个阶段；为什么 decode 卡在显存带宽上；各条优化路线分别缓解哪个瓶颈 |
| 2 | 符号约定 | 和全站的 Transformer 记号一致 |
| 3 | KV Cache | 原理回顾；显存 $$2 L h_{kv} d_h T B$$ × 字节数；MQA、GQA、MLA 怎样缩小它 |
| 4 | FlashAttention | 显存层级；分块和在线 softmax，结果精确，显存 $$O(T)$$ |
| 5 | 批处理和显存管理 | 连续批处理按 token 调度；PagedAttention 按块分配 KV Cache；前缀缓存 |
| 6 | 量化 | 仅权重量化减少 decode 读的字节数；离群值；GPTQ、AWQ、KV Cache 量化 |
| 7 | 投机解码 | 草稿起草、大模型一次验证；接受 / 拒绝规则让输出分布不变 |
| 8 | 推理时的并行、指标和工具 | 张量并行降延迟，多副本提吞吐；TTFT、TPOT、吞吐量 |
| 9 | 对照：扩散模型的推理加速 | 没有 KV Cache，靠减少步数和每步计算 |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **自注意力**（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)）**和因果掩码**：每个 token 只能看到自己和前面的 token（见 [LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)）。
- **KV Cache 的实现**：prefill 和 decode、缓存怎样追加、掩码和 RoPE 位置怎样对齐，见[从 GPT-2 到 Llama 第 7 节](/deep-learning/gpt2-to-llama/#7-kv-cache-和-gqa)。本文只讲它在推理服务里的代价和管理。
- **显存账本和硬件带宽**：见[大规模训练第 3.1 节](/deep-learning/large-scale-training/#31-显存账本)和[第 4.3 节](/deep-learning/large-scale-training/#43-硬件和带宽)。本文会用到 A100 的两个数字：bf16 算力约 312 TFLOPS，显存（HBM）带宽约 2 TB/s。
- **softmax 的数值稳定写法**：$$\mathrm{softmax}(x)_i = e^{x_i - \max x} / \sum_j e^{x_j - \max x}$$（softmax 见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）。FlashAttention 的在线 softmax 就是在这个写法上做的。

## 1. 背景

### 1.1 自回归生成的两个阶段

语言模型生成文本时，一次只能生成一个 token（[LLM 基础第 6.1 节](/deep-learning/llm-basics/#61-自回归生成)）：把已有的序列送进模型，得到下一个 token 的概率分布，采样出一个 token，接到序列后面，再重复。用户发来一段 1000 个 token 的 prompt，要模型回答 500 个 token，推理分成两个阶段：

1. **prefill（预填充）**：把 1000 个 token 的 prompt 一次性送进模型，算出第一个输出 token。这一步和训练时的前向类似，所有 token 并行计算，矩阵乘法很大，**算力是瓶颈**。
2. **decode（解码）**：之后每一步只新增 1 个 token，要做 500 步。每一步的矩阵乘法只有一行（batch 为 1 时），计算量很小，但模型的全部权重都要从显存里读一遍，**显存带宽是瓶颈**。

### 1.2 为什么 decode 卡在显存带宽上

以 7B 模型、bf16、batch 为 1 为例，生成一个 token：

- **计算量**：约 $$2N = 1.4 \times 10^{10}$$ 次浮点运算（每个参数一次乘法一次加法，见[LLM 基础第 5.4 节](/deep-learning/llm-basics/#54-参数量和计算量)）。A100 算力 312 TFLOPS，只需约 0.045 毫秒。
- **读显存**：全部权重 14 GB 都要读一遍。A100 显存带宽约 2 TB/s，至少需要 7 毫秒。

读数据的时间是计算时间的 150 多倍，GPU 绝大部分时间在等数据。所以单个请求的生成速度上限约为每秒 140 个 token，和算力几乎无关。

更一般地，用 Roofline 模型里的**算术强度**（arithmetic intensity，每从显存读 1 字节，做多少次浮点运算）与硬件**脊点**（ridge point，算力与显存带宽之比）来判断瓶颈：

<span id="eq-1"></span>

$$
\begin{aligned}
I_{\text{op}} &= \frac{\text{FLOPs}}{\text{Bytes}}, \qquad
I_{\text{ridge}} = \frac{\text{Peak FLOPs/s}}{\text{HBM Bandwidth}}, \\
I_{\text{decode}}(B) &\approx \frac{2 N B}{2 N} = B \quad \text{（bf16 权重，忽略 KV Cache 时）}
\end{aligned}
\tag{1}
$$

对 A100 而言，脊点 $$I_{\text{ridge}} = 312 \times 10^{12} / (2 \times 10^{12}) \approx 156$$ FLOPs/字节：算术强度高于它，算力是瓶颈；低于它，带宽是瓶颈。按[式 (1)](#eq-1)，decode 时一个 bf16 权重（2 字节）被 batch 里的 $$B$$ 个 token 各用一次（$$2B$$ 次运算），算术强度约为 $$B$$；batch 为 1 时强度约为 1，远低于 156。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：为什么 prefill 是 Compute-bound，而 decode（$$B=1$$）几乎一定是 Memory-bound？</summary>

按 Roofline 模型，实际可达算力受算力上限与带宽上限两者中较小者制约：

$$
\text{Achievable FLOPs/s} = \min\!\Big(\text{Peak FLOPs/s},\; I_{\text{op}} \cdot \text{HBM Bandwidth}\Big).
$$

比较同一批 bf16 权重（共 $$2N$$ 字节）在两个阶段中被复用的次数：

- **prefill 阶段**（batch 为 $$B$$、prompt 长度为 $$T_p$$）：一次前向并行处理 $$M = B T_p$$ 个 token，每个 2 字节的权重参与 $$2M$$ 次浮点运算，忽略激活与注意力读写时，矩阵乘法的算术强度为

  $$
  I_{\text{prefill}} \approx \frac{2 N \cdot (B T_p)}{2 N} = B T_p.
  $$

  即便单请求（$$B = 1$$）、$$T_p = 1000$$，$$I_{\text{prefill}} \approx 1000 \gg I_{\text{ridge}} \approx 156$$ FLOPs/字节，落在 Roofline 的平顶区，Tensor Core 接近满载（**Compute-bound**）。
- **decode 阶段**（单步只新增 1 个 token）：同一批权重只被 $$M = B$$ 个新 token 复用，算术强度退化为 $$I_{\text{decode}} \approx \frac{2B}{2} = B$$ FLOPs/字节。当 $$B = 1$$ 时，$$I_{\text{decode}} \approx 1 \ll 156$$，落在 Roofline 的斜坡区，实际算力利用率只有 $$1 / 156 \approx 0.64\%$$（**Memory-bound**）；如果再把每步读取 KV Cache 的字节数算进分母，算术强度还会进一步下降。
- **由此推出两个工程推论**：（1）增大 batch $$B$$ 能把 $$I_{\text{decode}}$$ 线性推向脊点 $$I_{\text{ridge}}$$，直到受限于 KV Cache 显存或读缓存带宽；（2）把权重从 16 位量化到 4 位，相当于把分母从 $$2$$ 字节降到 $$0.5$$ 字节，同等 $$B$$ 下算术强度提高 4 倍（$$I_{\text{decode}} \approx 4B$$），在带宽受限区直接换来近 4 倍提速。

</details>

这个分析决定了推理优化的大方向：

| 方向 | 做法 | 本文 |
|---|---|---|
| 少读权重 | 一次读取服务更多请求（批处理），或者权重变小（量化） | [第 5 节](#5-批处理和显存管理)、[第 6 节](#6-量化) |
| 少读、少存 KV | KV Cache 不重复计算；MQA / GQA 让 KV 更小；分页管理避免浪费 | [第 3 节](#3-kv-cache)、[第 5 节](#5-批处理和显存管理) |
| 少读写中间结果 | 注意力不把 $$T \times T$$ 矩阵写回显存（FlashAttention） | [第 4 节](#4-flashattention) |
| 一次读取多生成几个 token | 投机解码 | [第 7 节](#7-投机解码) |

### 1.3 各条优化路线缓解哪个瓶颈

后面各节按下面的顺序展开，每一条缓解的瓶颈不同：

- **KV Cache（[第 3 节](#3-kv-cache)）**：缓存算过的 K、V，让每一步只为新 token 计算，省掉重复计算。代价是缓存占显存，decode 每步还要读一遍缓存；MQA、GQA、MLA 通过减少 K、V 的头数或压缩 K、V 来缩小它。
- **FlashAttention（[第 4 节](#4-flashattention)）**：针对读写中间结果的开销。分块计算注意力，$$T \times T$$ 的矩阵不再写回显存，既省带宽也省显存。
- **批处理和显存管理（[第 5 节](#5-批处理和显存管理)）**：针对读权重的开销。把多个请求放在一起 decode，权重只读一次、被 $$B$$ 个 token 共用；连续批处理让 batch 始终是满的，PagedAttention 按块分配 KV Cache、减少浪费，前缀缓存避免相同前缀反复 prefill。
- **量化（[第 6 节](#6-量化)）**：权重存得更小，decode 每步要读的字节数随之减少。
- **投机解码（[第 7 节](#7-投机解码)）**：针对“每读一遍权重只生成一个 token”：让草稿模型先起草几个 token，大模型一次验证，输出分布不变。
- **并行、指标和工具（[第 8 节](#8-推理时的并行指标和工具)）**：把模型切到多张卡上降低单个请求的延迟，多副本提高总吞吐量；并给出评价这些优化的指标。
- **对照：扩散模型（[第 9 节](#9-对照扩散模型的推理加速)）**：扩散模型没有 KV Cache，加速靠减少步数和每步的计算。

### 1.4 读完应该知道什么

读完应该能回答：为什么 decode 的速度主要由读权重和读缓存的字节数决定而不是算力；KV Cache 有多大、怎样缩小；FlashAttention、批处理、量化、投机解码各自针对哪一部分开销，又各自付出什么代价。

## 2. 符号约定

| 公式符号 | 含义 | 例子（Llama 2 7B） |
|---|---|---|
| $$N$$ | 参数量 | $$7 \times 10^9$$ |
| $$L$$ | 层数 | 32 |
| $$d$$ | 宽度（隐藏维度） | 4096 |
| $$h$$ | query 头数 | 32 |
| $$h_{kv}$$ | K、V 的头数（组数）。多头注意力 $$h_{kv} = h$$，MQA $$h_{kv} = 1$$，GQA 介于两者之间 | 32 |
| $$d_h = d / h$$ | 每个头的维度 | 128 |
| $$T$$ | 当前序列长度（prompt + 已生成） | |
| $$B$$ | 同时处理的请求数（batch） | |
| $$k$$ | 投机解码中一次起草的 token 数 | |

这些记号和全站一致。[大规模训练篇](/deep-learning/large-scale-training/#2-符号约定)沿用 ZeRO 和 Megatron 论文的记号：用 $$\Psi$$ 表示参数量、$$N$$ 表示 GPU 数，用 $$h, a, s, b$$ 表示宽度、头数、序列长度、micro-batch；本文的 $$N$$ 是参数量（如每个 token $$2N$$ 次运算）。只有[第 4.3 节](#43-分块和在线-softmax)的示例代码沿用 FlashAttention 论文的写法，用 `N` 表示序列长度。


## 3. KV Cache

### 3.1 为什么要缓存

KV Cache 的原理和实现在[从 GPT-2 到 Llama 第 7 节](/deep-learning/gpt2-to-llama/#7-kv-cache-和-gqa)讲过，这里只回顾结论。decode 的第 $$t$$ 步，新 token 的 query $$q_t$$ 要和前面所有 token 的 key、value 做注意力：

<span id="eq-2"></span>

$$
o_t = \mathrm{softmax}\!\left(\frac{q_t\,[k_1, \dots, k_t]^\top}{\sqrt{d_h}}\right)[v_1, \dots, v_t]
\tag{2}
$$

因为有因果掩码（[LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)），$$k_1, \dots, k_{t-1}$$ 和 $$v_1, \dots, v_{t-1}$$ 在之前的步骤里已经算过，而且之后不会再变。把每一层算过的 K、V 存起来，每一步只为新 token 算 Q、K、V，生成 $$n$$ 个 token 的前向就从 $$O(n^2)$$ 个 token 降到 $$O(n)$$ 个。代价是两件事，也是本节和[第 5 节](#5-批处理和显存管理)关心的：缓存要占显存，而且 decode 的每一步都要把整个缓存从显存读一遍。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 280" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="KV Cache：prefill 一次算出 prompt 所有 token 的 K、V 并存入缓存；decode 每步只算新 token，把它的 K、V 追加到缓存">
  <defs><marker id="kv" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="170" y="22" text-anchor="middle">prefill：prompt 一次性并行计算</text>
  <g transform="translate(30,40)">
    <g fill="#e6eef8" stroke="#2b6cb0"><rect x="0" y="0" width="44" height="28" rx="4"/><rect x="50" y="0" width="44" height="28" rx="4"/><rect x="100" y="0" width="44" height="28" rx="4"/><rect x="150" y="0" width="44" height="28" rx="4"/><rect x="200" y="0" width="44" height="28" rx="4"/></g>
    <g class="sm" text-anchor="middle"><text x="22" y="19">我</text><text x="72" y="19">喜</text><text x="122" y="19">欢</text><text x="172" y="19">猫</text><text x="222" y="19">，</text></g>
    <line x1="122" y1="32" x2="122" y2="62" stroke="#667085" marker-end="url(#kv)"/>
    <rect x="0" y="66" width="244" height="40" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="122" y="91" text-anchor="middle">模型（每层算出 5 个 token 的 K、V）</text>
    <line x1="122" y1="110" x2="122" y2="140" stroke="#667085" marker-end="url(#kv)"/>
    <g fill="#fde7d0" stroke="#d9822b"><rect x="0" y="144" width="44" height="40" rx="4"/><rect x="50" y="144" width="44" height="40" rx="4"/><rect x="100" y="144" width="44" height="40" rx="4"/><rect x="150" y="144" width="44" height="40" rx="4"/><rect x="200" y="144" width="44" height="40" rx="4"/></g>
    <g class="mono" text-anchor="middle"><text x="22" y="168">k₁v₁</text><text x="72" y="168">k₂v₂</text><text x="122" y="168">k₃v₃</text><text x="172" y="168">k₄v₄</text><text x="222" y="168">k₅v₅</text></g>
    <text x="122" y="204" text-anchor="middle" class="sm">存入 KV Cache（每层一份）</text>
  </g>
  <text x="560" y="22" text-anchor="middle">decode：每步只算 1 个新 token</text>
  <g transform="translate(390,40)">
    <rect x="250" y="0" width="44" height="28" rx="4" fill="#e6eef8" stroke="#2b6cb0"/><text x="272" y="19" text-anchor="middle" class="sm">它</text>
    <line x1="272" y1="32" x2="272" y2="62" stroke="#667085" marker-end="url(#kv)"/>
    <rect x="200" y="66" width="144" height="40" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="272" y="84" text-anchor="middle">模型</text><text x="272" y="100" text-anchor="middle" class="sm">只算 q₆、k₆、v₆</text>
    <line x1="272" y1="110" x2="272" y2="140" stroke="#667085" marker-end="url(#kv)"/>
    <g fill="#fde7d0" stroke="#d9822b"><rect x="0" y="144" width="44" height="40" rx="4"/><rect x="50" y="144" width="44" height="40" rx="4"/><rect x="100" y="144" width="44" height="40" rx="4"/><rect x="150" y="144" width="44" height="40" rx="4"/><rect x="200" y="144" width="44" height="40" rx="4"/></g>
    <rect x="250" y="144" width="44" height="40" rx="4" fill="#d9822b" stroke="#d9822b"/>
    <g class="mono" text-anchor="middle"><text x="22" y="168">k₁v₁</text><text x="72" y="168">k₂v₂</text><text x="122" y="168">k₃v₃</text><text x="172" y="168">k₄v₄</text><text x="222" y="168">k₅v₅</text><text x="272" y="168" style="fill:#fff">k₆v₆</text></g>
    <text x="147" y="204" text-anchor="middle" class="sm">q₆ 和缓存里全部 6 个 K、V 做注意力；k₆、v₆ 追加进缓存</text>
  </g>
  <text x="380" y="272" text-anchor="middle" class="sm">没有缓存时，每一步都要把整个序列重新算一遍；有了缓存，前面 token 的 K、V 只算一次</text>
</svg>
<figcaption>KV Cache。prefill 是计算密集的大矩阵乘法；decode 每步只处理一个新 token，主要时间花在读权重和读缓存上。</figcaption>
</figure>

### 3.2 实现

prefill 填满缓存、decode 每步追加一个 token，掩码按右下角对齐（$$T_{\text{new}} \times S$$ 的下三角，对角线偏移 $$S - T_{\text{new}}$$），RoPE（[从 GPT-2 到 Llama 第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）用新 token 在整条序列里的绝对位置 `start_pos`：这些细节和两个最常见的错误见[从 GPT-2 到 Llama 第 7.1 节](/deep-learning/gpt2-to-llama/#71-kv-cache生成时不重复计算)。本文的 `kv_cache.py` 用一个随机初始化的 2 层小模型做贪心解码 200 步，有缓存和没缓存生成的 token 完全相同，CPU 上用时从 0.45 秒降到 0.13 秒。序列越长，差距越大。

### 3.3 KV Cache 的显存，以及 MQA、GQA、MLA

KV Cache 的大小为

<span id="eq-3"></span>

$$
\text{KV Cache（字节）} = 2 \times L \times h_{kv} \times d_h \times T \times B \times \text{每个数的字节数}
\tag{3}
$$

它随序列长度 $$T$$ 和并发请求数 $$B$$ 线性增长。按[式 (3)](#eq-3)，bf16 下：

| 模型 | $$L$$ | $$h$$ | $$h_{kv}$$ | $$d_h$$ | 每个 token | 4096 个 token × 32 个请求 |
|---|---|---|---|---|---|---|
| Llama 2 7B（MHA） | 32 | 32 | 32 | 128 | 512 KiB | 64 GiB |
| Llama 3 8B（GQA） | 32 | 32 | 8 | 128 | 128 KiB | 16 GiB |
| Llama 2 70B（GQA） | 80 | 64 | 8 | 128 | 320 KiB | 40 GiB |
| Llama 2 70B 如果用 MHA | 80 | 64 | 64 | 128 | 2.5 MiB | 320 GiB |

长上下文、高并发时，KV Cache 很容易超过权重本身。它对推理系统有两方面的影响：

- **决定并发数。** 显存减去权重之后剩下的部分，基本都用来放 KV Cache，能同时服务多少请求、每个请求能有多长的上下文，由它决定。KV Cache 缩小 4 倍，同样的显存就能多放约 4 倍的请求，吞吐量随之提高（[第 5.1 节](#51-为什么要批处理)）。
- **决定 decode 的带宽开销。** 每一步除了读一遍权重，还要读一遍这个请求的整个缓存。batch 大、上下文长时，读缓存的字节数会超过读权重，成为新的瓶颈；而且权重可以被 batch 里所有请求共用，缓存却是每个请求各自一份，批处理摊不薄它。

减小它的办法是减少 K、V 的头数，或者压缩 K、V：

- **MQA**（Multi-Query Attention）[[11]](#ref-11)：所有 query 头共享**同一组** K、V，$$h_{kv} = 1$$。KV Cache 缩小 $$h$$ 倍，但模型质量会有所下降。
- **GQA**（Grouped-Query Attention）[[4]](#ref-4)：折中方案，$$h$$ 个 query 头分成 $$h_{kv}$$ 组，每组共享一组 K、V。Llama 2 70B 用 $$h = 64$$、$$h_{kv} = 8$$，KV Cache 缩小 8 倍，质量接近[多头注意力](/deep-learning/transformer-study/#35-多头注意力)。现在 Llama 3、Mistral、Qwen 等主流模型基本都用 GQA。结构、代码和从多头注意力转换的方法见[从 GPT-2 到 Llama 第 7.2 节](/deep-learning/gpt2-to-llama/#72-mhamqagqa)。
- **MLA**（Multi-head Latent Attention）[[10]](#ref-10)：把 K、V 压缩成一个低维的潜在向量缓存起来，用的时候再投影回去。DeepSeek-V2 报告 KV Cache 比 DeepSeek 67B（稠密模型）减少了 93.3%。

GQA 在计算时把每组 K、V 复制给组里的 query 头，但缓存里只存 $$h_{kv}$$ 组；高效的 kernel（如 FlashAttention）直接按组索引，连复制都省掉。所以 GQA 省下的既是缓存的显存，也是 decode 时读缓存的带宽，计算量基本不变。

长上下文下的差距非常悬殊：用 `code/systems/bench_figs.py` 对 BF16、$$B=1$$、上下文长度 1K–128K 做解析计算并用 PyTorch 张量分配核验（实测与公式完全一致），到 128K 上下文时，Llama 2 70B 若用 MHA 单条请求就要 **343.6 GB**（超过 4 张 80 GB 卡），而改用 GQA（$$h_{kv}=8$$）后降为 **43.0 GB**（缩小 8 倍）；Llama 2 7B（MHA）为 **68.7 GB**，Llama 3 8B（GQA）仅 **17.2 GB**（完整对比曲线见[第 7.3 节](#73-加速比和变体)图 (a)）。

另一个思路是**滑动窗口注意力**（Mistral 7B 等）：每个 token 只看最近 $$w$$ 个 token，KV Cache 只需保留最近 $$w$$ 个，大小不再随序列增长。

#### 数值示例：KV Cache 有多大

Llama 2 7B（$$L = 32$$ 层，宽度 $$d = 4096$$，32 个头，每层的 K、V 都是 4096 维），bf16：

$$
\text{每个 token 的 KV Cache} = 2\ (\text{K 和 V}) \times 32\ (\text{层}) \times 4096 \times 2\ \text{字节} = 524288\ \text{字节} = 512\ \text{KiB}
$$

一个 4096 token 的对话就是 2 GiB。如果同时服务 32 个这样的请求，KV Cache 有 64 GiB，比权重（14 GB，约 13 GiB）还大得多。**推理时能同时服务多少请求，往往由 KV Cache 的显存决定。** 这就是为什么后来的模型用 GQA（见上面的 MQA、GQA、MLA）：Llama 2 70B 每层只有 8 组 K、V（每组 128 维），每个 token 的 KV Cache 为 $$2 \times 80 \times 8 \times 128 \times 2$$ 字节 $$= 320$$ KiB，如果用普通的多头注意力（64 组，见[Transformer 篇第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)）则是 2.5 MiB。

（本文的显存单位：KiB、MiB、GiB 分别是 $$2^{10}$$、$$2^{20}$$、$$2^{30}$$ 字节；GB 是 $$10^9$$ 字节，只用于权重这类按“参数量 × 字节数”直接算的量。）

#### 一个可以运行的最小例子

下面的代码估算 decode 的速度上限和 KV Cache 大小：

```python
def decode_tokens_per_s(params, bytes_per_param=2, hbm_tb_s=2.0):
    return hbm_tb_s * 1e12 / (params * bytes_per_param)        # batch=1：每个 token 读一遍权重

def kv_cache_kib_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per / 2**10  # K 和 V，单位 KiB

print(round(decode_tokens_per_s(7e9)))     # 143：A100 上 7B 模型 batch=1 的上限
print(round(decode_tokens_per_s(7e9, bytes_per_param=0.5)))  # 571：4 位量化后
print(kv_cache_kib_per_token(32, 32, 128))   # 512.0：Llama 2 7B
print(kv_cache_kib_per_token(80, 8, 128),    # 320.0：Llama 2 70B（GQA）
      kv_cache_kib_per_token(80, 64, 128))   # 2560.0（2.5 MiB）：如果是普通多头注意力
```

## 4. FlashAttention

### 4.1 GPU 的显存层级

GPU 的存储分两级：

- **HBM**（高带宽显存，平常说的“显存”）：A100 有 40 GB 或 80 GB，带宽约 1.5–2 TB/s；
- **SRAM**（片上存储，每个计算单元旁边的共享内存）：A100 的 108 个计算单元每个约 192 KB，总共约 20 MB，带宽约 19 TB/s。

计算只能在 SRAM 里的数据上进行。一个运算的耗时，很多时候不取决于计算量，而取决于在 HBM 和 SRAM 之间搬运了多少数据。

### 4.2 标准注意力的问题

标准实现分三步，每一步都要读写 HBM：

1. $$S = QK^\top / \sqrt{d_h}$$：读 $$Q, K$$，把 $$T \times T$$ 的 $$S$$ **写回 HBM**；
2. $$P = \mathrm{softmax}(S)$$：读 $$S$$，把 $$T \times T$$ 的 $$P$$ **写回 HBM**；
3. $$O = PV$$：读 $$P, V$$，写 $$O$$。

$$T = 4096$$、32 个头时，一层的 $$S$$ 和 $$P$$ 各有 5 亿多个数。注意力的计算量其实不大（相对 MLP），时间主要花在反复读写这两个大矩阵上；训练时还要把 $$P$$ 存下来给反向用，激活值显存随 $$T^2$$ 增长（[大规模训练第 3.1 节](/deep-learning/large-scale-training/#31-显存账本)激活值公式里的 $$5as^2b$$ 项，那篇用 $$a$$、$$s$$、$$b$$ 表示头数、序列长度和 micro-batch）。

### 4.3 分块和在线 softmax

FlashAttention [[1]](#ref-1) 的做法是**分块**：把 $$K, V$$ 切成小块，每次把一块 $$Q$$ 和一块 $$K, V$$ 读进 SRAM，在 SRAM 里算完这一块对输出的贡献，累加到输出上，**$$T \times T$$ 的矩阵从来不写回 HBM**。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="FlashAttention：Q 的一块留在 SRAM，依次读入 K、V 的各块，在线更新 softmax 的最大值、分母和输出">
  <defs><marker id="fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="20" y="30" width="300" height="180" rx="10" fill="#f8fafc" stroke="#98a2b3"/>
  <text x="170" y="22" text-anchor="middle">HBM（大、慢）</text>
  <g transform="translate(40,50)">
    <rect x="0" y="0" width="40" height="120" fill="#e6eef8" stroke="#2b6cb0"/><rect x="0" y="0" width="40" height="30" fill="#2b6cb0"/><text x="20" y="140" text-anchor="middle" class="mono">Q</text>
    <rect x="70" y="0" width="40" height="120" fill="#fde7d0" stroke="#d9822b"/><rect x="70" y="30" width="40" height="30" fill="#d9822b"/><text x="90" y="140" text-anchor="middle" class="mono">K</text>
    <rect x="140" y="0" width="40" height="120" fill="#fde7d0" stroke="#d9822b"/><rect x="140" y="30" width="40" height="30" fill="#d9822b"/><text x="160" y="140" text-anchor="middle" class="mono">V</text>
    <rect x="210" y="0" width="40" height="120" fill="#e7f5ec" stroke="#2f855a"/><rect x="210" y="0" width="40" height="30" fill="#2f855a"/><text x="230" y="140" text-anchor="middle" class="mono">O</text>
  </g>
  <rect x="430" y="40" width="310" height="172" rx="10" fill="#fff" stroke="#2b6cb0" stroke-width="1.5"/>
  <text x="585" y="32" text-anchor="middle">SRAM（小、快）：一次只放一块</text>
  <g transform="translate(450,58)" class="sm">
    <text x="0" y="14">1. 读入 Q 的第 i 块（留在 SRAM）</text>
    <text x="0" y="36">2. 依次读入 K、V 的第 j 块：</text>
    <text x="16" y="56" class="mono">S = Q_i K_jᵀ（只是一小块）</text>
    <text x="16" y="76" class="mono">m 新 = max(m, 行最大值)</text>
    <text x="16" y="96" class="mono">l = l·e^(m−m新) + Σ e^(S−m新)</text>
    <text x="16" y="116" class="mono">O = O·e^(m−m新) + e^(S−m新) V_j</text>
    <text x="0" y="138">3. 所有块处理完，O / l 写回 HBM</text>
  </g>
  <line x1="320" y1="100" x2="426" y2="100" stroke="#667085" marker-end="url(#fa)"/>
  <line x1="426" y1="150" x2="320" y2="150" stroke="#667085" marker-end="url(#fa)"/>
  <text x="373" y="92" text-anchor="middle" class="sm">读一块</text><text x="373" y="168" text-anchor="middle" class="sm">只写 O</text>
  <text x="380" y="242" text-anchor="middle" class="sm">T × T 的注意力矩阵只以小块的形式在 SRAM 中出现，从不写回 HBM</text>
</svg>
<figcaption>FlashAttention 的分块计算。在线 softmax 让每处理一块就能更新结果，不需要先看到整行。</figcaption>
</figure>

难点在 softmax：它要对整行求最大值和求和，而分块时一次只看到一行的一部分。解决办法是**在线 softmax**：对每一行维护三个量，到目前为止的最大值 $$m$$、分母 $$l = \sum e^{s_j - m}$$、未归一化的输出 $$o = \sum e^{s_j - m} v_j$$。读入新的一块分数后，如果最大值变成了 $$m'$$，之前累积的 $$l$$ 和 $$o$$ 只要乘以 $$e^{m - m'}$$ 就能换成以 $$m'$$ 为基准：

<span id="eq-4"></span>

$$
\begin{aligned}
m' &= \max\!\big(m,\, \max_j s_j\big), \\
l' &= e^{m - m'}\,l + \sum_j e^{s_j - m'}, \\
o' &= e^{m - m'}\,o + \sum_j e^{s_j - m'}\,v_j
\end{aligned}
\tag{4}
$$

所有块处理完后，$$o / l$$ 就是精确的注意力输出。这不是近似，结果和标准注意力完全相同（只差浮点舍入）。下面的代码就是这个过程（`flash_online_softmax.py`）：

```python
import torch
torch.manual_seed(0)
N, d, Bc = 256, 64, 32                    # 序列长度、头维度、K/V 块大小
q, k, v = torch.randn(N, d), torch.randn(N, d), torch.randn(N, d)
ref = torch.softmax(q @ k.T / d ** 0.5, dim=-1) @ v      # 标准做法：生成 N x N 矩阵

o = torch.zeros(N, d)                     # 未归一化的输出
m = torch.full((N, 1), -float("inf"))     # 每行到目前为止的最大值
l = torch.zeros(N, 1)                     # 每行的 softmax 分母
for j in range(0, N, Bc):                 # 每次只处理一块 K、V
    s = q @ k[j:j + Bc].T / d ** 0.5      # (N, Bc)：只有这一块的分数
    m_new = torch.maximum(m, s.max(-1, keepdim=True).values)
    p = torch.exp(s - m_new)
    scale = torch.exp(m - m_new)          # 把之前的累积量换到新的最大值基准
    l = l * scale + p.sum(-1, keepdim=True)
    o = o * scale + p @ v[j:j + Bc]
    m = m_new
print((o / l - ref).abs().max().item())   # 5e-07
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–5 行**：构造序列长度 `N = 256`、头维度 `d = 64`、K/V 块大小 `Bc = 32` 的随机 `q, k, v`，并用标准缩放点积注意力算出参考输出 `ref`（显式物化 $$N \times N$$ 分数与概率矩阵）。
- **第 7–9 行**：为每一行初始化在线 softmax 的三个运行统计量：未归一化输出 `o`（全 0）、历史行最大值 `m`（$$-\infty$$，确保第一块能自然接管最大值）和归一化分母 `l`（全 0）。
- **第 10–12 行**：沿序列维按步长 `Bc` 遍历 K、V 块，只计算当前块的局部注意力分数 `s`（形状 `(N, Bc)`），再按 [式 (4)](#eq-4) 第一行求新旧最大值的逐行极大值 `m_new`。
- **第 13–17 行**：`p = torch.exp(s - m_new)` 计算当前块在 `m_new` 基准下的未归一化权重；`scale = torch.exp(m - m_new)` 把先前累积的 `l` 和 `o` 从旧基准 `m` 重缩放到 `m_new`（因为 $$e^{s - m} \cdot e^{m - m'} = e^{s - m'}$$），再累加当前块的分母和与加权值 `p @ v[j:j + Bc]`，最后更新 `m = m_new`。
- **第 18 行**：所有块归约完成后只需做一次除法 `o / l` 即得精确注意力输出，与标准实现的最大绝对误差在 FP32 舍入量级（约 $$5 \times 10^{-7}$$）。

</details>

### 4.4 效果和后续版本

- **显存**：不再存 $$T \times T$$ 的矩阵，注意力的额外显存从 $$O(T^2)$$ 降到 $$O(T)$$。按 `code/systems/bench_figs.py` 实测（$$H=32, B=1$$），序列长度到 16K 时标准注意力在 HBM 中落盘 $$S, P$$ 需要 **34.4 GB**，而 FlashAttention 仅需保存行统计量 $$m, l$$ 约 **4.2 MB**（减少 **8,192 倍**）；在 $$N=256\text{–}2048$$ 上实测分块在线 softmax 与标准 softmax 的最大绝对误差不超过 **$$5.07 \times 10^{-7}$$**（FP32 舍入量级，见[第 6.2 节](#62-对称量化)图 (a)）。训练时反向需要的注意力矩阵，用保存下来的 $$m$$、$$l$$ 在反向时按块重新计算（又一次“用计算换显存”，见[大规模训练第 3.4 节](/deep-learning/large-scale-training/#34-激活重计算)，但因为少读写 HBM，总体反而更快）。
- **速度**：FlashAttention 论文报告 GPT-2（序列长度 1K）训练提速 3 倍，BERT-large 端到端提速 15% [[1]](#ref-1)。
- **FlashAttention-2**（2023）改进了并行方式和工作划分，速度约为第一版的 2 倍；**FlashAttention-3**（2024）针对 H100 的异步执行和 FP8 做了优化。
- PyTorch 的 `F.scaled_dot_product_attention` 在条件满足时会自动调用 FlashAttention 类的实现。

FlashAttention 在训练和推理中都有用：训练时省下激活值显存、支持更长序列；推理的 prefill 阶段也是长序列的大注意力。decode 阶段 query 只有一个，瓶颈变成读 KV Cache，有专门的 Flash-Decoding 等实现把长序列的 KV Cache 切开并行读取。

## 5. 批处理和显存管理

### 5.1 为什么要批处理

[第 1.2 节](#12-为什么-decode-卡在显存带宽上)算过：batch 为 1 时，decode 的算术强度约为 1，GPU 算力几乎全部闲置。把 $$B$$ 个请求放在一起 decode，权重只读一次，被 $$B$$ 个 token 共用，吞吐量几乎提高 $$B$$ 倍，直到算术强度接近平衡点（A100 上 $$B$$ 约 150）、读 KV Cache 的开销追上读权重的开销，或者 KV Cache 把显存占满（[第 3.3 节](#33-kv-cache-的显存以及-mqagqamla)）。所以**服务端推理的核心问题是：怎样让尽可能多的请求同时在 GPU 上跑。**

### 5.2 静态批处理和连续批处理

**静态批处理**：凑齐一批请求，一起 prefill、一起 decode，等这一批全部生成完毕再换下一批。问题是请求的输出长度差别很大：有的回答 10 个 token 就结束了，有的要 1000 个，先结束的请求只能空等，新请求也只能排队。

**连续批处理**（continuous batching，Orca [[8]](#ref-8) 提出的 iteration-level scheduling）：以“生成一个 token”为调度单位。每一步之后，已经结束的请求立刻移出，排队的新请求立刻加入（新请求先做 prefill）。GPU 上的 batch 始终是满的。这是今天所有推理框架的标准做法。

### 5.3 PagedAttention

连续批处理之后，瓶颈变成 KV Cache 的显存管理。早期的系统给每个请求按“最大可能长度”预先分配一块连续显存来放 KV Cache。设一个请求最多可能生成 2048 个 token，实际生成了 100 个，vLLM 论文 [[2]](#ref-2) 把这块显存的浪费分成三类：

- **预留（reserved）**：为这个请求将来要生成、之后会用上的 token 预留的位置。例如生成到第 50 个 token 时，第 51–100 个 token 的位置已经分配，但要等生成到它们时才用上；在此之前，这些显存别的请求也用不了；
- **内部碎片（internal fragmentation）**：按最大长度分配、但最终用不上的部分，即第 101–2048 个位置。请求结束前谁也不知道它会生成多长，所以只能按最大长度预留；
- **外部碎片（external fragmentation）**：分配器造成的空隙。不同请求的最大长度不同，大小不一的连续块分配、释放之后，显存中留下许多放不下一个新请求的小空洞。

vLLM 论文 [[2]](#ref-2) 测量发现，已有系统中实际用于存放 token 状态的只占 KV Cache 显存的 20%–40%。

**PagedAttention** 借用操作系统的**虚拟内存分页**：把 KV Cache 切成固定大小的**块**（例如每块存 16 个 token 的 K、V），一个请求的 KV Cache 由若干个物理上不连续的块组成，用一张**块表**记录“第几个逻辑块在哪个物理块”。注意力的计算 kernel 按块表去读。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="PagedAttention：每个请求的逻辑块通过块表映射到不连续的物理块">
  <defs><marker id="pg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="120" y="22" text-anchor="middle">请求 A 的逻辑块</text>
  <g transform="translate(40,34)"><rect x="0" y="0" width="52" height="30" fill="#e6eef8" stroke="#2b6cb0"/><rect x="54" y="0" width="52" height="30" fill="#e6eef8" stroke="#2b6cb0"/><rect x="108" y="0" width="52" height="30" fill="#fff" stroke="#2b6cb0" stroke-dasharray="4 3"/><g class="sm" text-anchor="middle"><text x="26" y="20">A0</text><text x="80" y="20">A1</text><text x="134" y="20">A2 半满</text></g></g>
  <text x="120" y="112" text-anchor="middle">请求 B 的逻辑块</text>
  <g transform="translate(40,124)"><rect x="0" y="0" width="52" height="30" fill="#fde7d0" stroke="#d9822b"/><rect x="54" y="0" width="52" height="30" fill="#fff" stroke="#d9822b" stroke-dasharray="4 3"/><g class="sm" text-anchor="middle"><text x="26" y="20">B0</text><text x="80" y="20">B1 半满</text></g></g>
  <text x="560" y="22" text-anchor="middle">GPU 显存中的物理块</text>
  <g transform="translate(420,34)">
    <g stroke="#98a2b3" fill="#f8fafc">
      <rect x="0" y="0" width="64" height="34"/><rect x="68" y="0" width="64" height="34"/><rect x="136" y="0" width="64" height="34"/><rect x="204" y="0" width="64" height="34"/>
      <rect x="0" y="40" width="64" height="34"/><rect x="68" y="40" width="64" height="34"/><rect x="136" y="40" width="64" height="34"/><rect x="204" y="40" width="64" height="34"/>
      <rect x="0" y="80" width="64" height="34"/><rect x="68" y="80" width="64" height="34"/><rect x="136" y="80" width="64" height="34"/><rect x="204" y="80" width="64" height="34"/>
    </g>
    <rect x="68" y="0" width="64" height="34" fill="#e6eef8" stroke="#2b6cb0"/><rect x="204" y="40" width="64" height="34" fill="#e6eef8" stroke="#2b6cb0"/><rect x="0" y="80" width="64" height="34" fill="#e6eef8" stroke="#2b6cb0"/>
    <rect x="136" y="0" width="64" height="34" fill="#fde7d0" stroke="#d9822b"/><rect x="68" y="80" width="64" height="34" fill="#fde7d0" stroke="#d9822b"/>
    <g class="sm" text-anchor="middle"><text x="100" y="22">A0</text><text x="236" y="62">A1</text><text x="32" y="102">A2</text><text x="168" y="22">B0</text><text x="100" y="102">B1</text></g>
    <text x="134" y="136" text-anchor="middle" class="sm">空闲块可以分给任何请求；块不需要连续</text>
  </g>
  <line x1="204" y1="49" x2="414" y2="49" stroke="#2b6cb0" stroke-dasharray="3 3" marker-end="url(#pg)"/>
  <line x1="150" y1="139" x2="414" y2="125" stroke="#d9822b" stroke-dasharray="3 3" marker-end="url(#pg)"/>
  <text x="300" y="74" text-anchor="middle" class="sm">块表：A → [1, 7, 8]</text>
  <text x="300" y="164" text-anchor="middle" class="sm">块表：B → [2, 9]</text>
  <text x="380" y="220" text-anchor="middle" class="sm">每个请求只在最后一个块里有少量空位；新 token 写满一块后再申请下一块</text>
</svg>
<figcaption>PagedAttention：KV Cache 按固定大小的块分配，用块表把逻辑块映射到物理块。</figcaption>
</figure>

好处：

- **几乎没有浪费**：块按需一块一块地申请，不再为将来的 token 预留，也不按最大长度分配；所有块大小相同，没有外部碎片。浪费只剩每个请求最后一块里的空位。vLLM 报告浪费降到 4% 以下，同样延迟下吞吐量是之前系统的 2–4 倍 [[2]](#ref-2)；
- **共享**：多个请求有相同的前缀（同一个系统提示词、并行采样多个回答、束搜索），它们的块表可以指向同一批物理块，写的时候再复制（copy-on-write）。

### 5.4 前缀缓存

很多请求有相同的开头：同一个系统提示词、同一篇长文档上的多次提问、多轮对话的历史。**前缀缓存**（prefix caching）把已经算过的前缀的 KV Cache 保留下来，新请求的前缀命中时直接复用，跳过这部分 prefill。SGLang 的 RadixAttention 用基数树管理这些前缀。对长系统提示词或多轮对话，首 token 延迟可以大幅下降。

## 6. 量化

### 6.1 为什么量化对推理特别有用

decode 卡在读权重上（背景一节）。权重从 bf16（2 字节）变成 int8（1 字节），读的数据减半，速度上限翻倍；变成 4 位，再翻倍。同时显存占用也成比例下降，能放下更大的模型或更多的 KV Cache。

最常用的是**仅权重量化**（weight-only）：权重以低精度存储，计算时在 kernel 里临时反量化成 bf16 再做乘法。激活值保持 bf16。因为 decode 是带宽瓶颈，计算多出的反量化几乎不影响速度。

### 6.2 对称量化

最简单的 int8 对称量化：对权重矩阵的每一行（每个输出通道）找出最大绝对值，按它缩放到 $$[-127, 127]$$ 再取整，反量化时再乘回缩放因子 $$s_i$$：

<span id="eq-5"></span>

$$
\begin{aligned}
s_i &= \frac{\max_j \lvert W_{ij}\rvert}{127}, \\
W^{q}_{ij} &= \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{W_{ij}}{s_i}\right),\, -127,\, 127\right), \\
\hat{W}_{ij} &= W^{q}_{ij} \cdot s_i
\end{aligned}
\tag{5}
$$

如果数值分布明显不关于 0 对称（例如部分激活值或低比特分组权重），则会改用**非对称量化**（asymmetric quantization），引入整数零点 $$z_i$$ 把区间 $$[\min_j W_{ij},\, \max_j W_{ij}]$$ 线性映射到无符号整数范围 $$[0,\, 2^b - 1]$$（$$b$$ 为位宽）：

<span id="eq-6"></span>

$$
\begin{aligned}
s_i &= \frac{\max_j W_{ij} - \min_j W_{ij}}{2^b - 1}, \qquad
z_i = \mathrm{round}\!\left(-\frac{\min_j W_{ij}}{s_i}\right), \\
W^{q}_{ij} &= \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{W_{ij}}{s_i}\right) + z_i,\, 0,\, 2^b - 1\right), \qquad
\hat{W}_{ij} = (W^{q}_{ij} - z_i) \cdot s_i
\end{aligned}
\tag{6}
$$

非对称量化多存一个零点 $$z_i$$，但能更充分地利用 $$2^b$$ 个离散刻度；对称量化相当于 $$z_i = 0$$，反量化只需一次乘法，kernel 更简洁。下面的 PyTorch 代码按[式 (5)](#eq-5)演示逐通道对称量化，并对照注入单个离群值后的逐张量量化：

```python
import torch
torch.manual_seed(0)
W = torch.randn(4096, 4096) * 0.02        # 和 nn.Linear.weight 一样，(输出, 输入)
x = torch.randn(8, 4096)

scale = W.abs().amax(dim=1, keepdim=True) / 127          # 每个输出通道一个 scale
W_q = torch.clamp(torch.round(W / scale), -127, 127).to(torch.int8)
W_dq = W_q.float() * scale                                # 反量化（实际在 kernel 里临时做）
y, y_q = x @ W.T, x @ W_dq.T
print(((y_q - y).norm() / y.norm()).item())              # 0.0087：输出的相对误差不到 1%

W2 = W.clone(); W2[0, 0] = 5.0                            # 加一个离群值，整个矩阵用一个 scale
s2 = W2.abs().max() / 127
y2 = x @ (torch.round(W2 / s2).clamp(-127, 127) * s2).T
print(((y2 - x @ W2.T).norm() / (x @ W2.T).norm()).item())   # 0.56：误差变得很大
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–4 行**：按线性层常见初始化尺度（标准差 0.02）生成 `4096 × 4096` 权重矩阵 `W`（行对应输出通道、列对应输入通道），以及 batch 为 8 的输入激活 `x`。
- **第 6–8 行**：严格实现 [式 (5)](#eq-5)：`amax(dim=1, keepdim=True)` 为每个输出通道单独求 $$\max_j \lvert W_{ij}\rvert$$ 并除以 127 得到 `scale`；`W / scale` 四舍五入并截断到 $$[-127, 127]$$ 存入 `int8`；计算前再乘回 `scale` 反量化成浮点权重 `W_dq`。
- **第 9–10 行**：分别用原始权重和反量化权重计算线性层输出 `y`、`y_q`，用 Frobenius 范数比 $$\Vert y_q - y \Vert_F / \Vert y \Vert_F$$ 度量相对误差，结果不到 1%。
- **第 12–15 行**：在 `W2[0, 0]` 注入一个比常规权重（约 0.02）大 250 倍的离群值 `5.0`，并改用全矩阵共享的单个 `s2` 做 per-tensor 量化；此时 $$s_2 \approx 5.0 / 127 \approx 0.039$$，导致大量正常权重四舍五入为 0，输出相对误差飙升至 56%。

</details>

完整的脚本在 `quant_int8.py`（对应定量实验在 `code/systems/bench_figs.py`）。第二个例子说明了量化的核心困难：**离群值**。只要有一个数特别大，scale 就被拉大，其他所有数都被量化得很粗（大部分直接变成 0）。所以实际量化都是按通道、甚至按更小的组（如每 128 个数一个 scale）来做。

<figure class="ddpm-fig">
<img src="/deep-learning/assets/efficient-inference/flash_and_quant.png" alt="左：标准注意力 O(N^2) 与 FlashAttention O(N) 的 HBM 显存及在线 softmax 误差；右：INT8 per-tensor 与 per-channel 对称量化在离群权重下的 SNR 和输出最大误差" style="width:100%;height:auto;display:block;max-width:760px;margin:0 auto">
<figcaption>FlashAttention 显存收益与 INT8 量化离群值实测（<code>code/systems/bench_figs.py</code>，图内为英文标签）。(a) <code>H=32, B=1</code> 下标准注意力落盘 <code>S, P</code>（BF16）的 HBM 显存随 <code>N²</code> 暴增，<code>N=16K</code> 时达 34.4 GB，FlashAttention 仅需 4.2 MB（减少 8,192 倍）；在 <code>N=256–2048</code> 上实测分块在线 softmax 与标准实现的 FP32 最大绝对误差仅 <code>5.07e-7</code>。(b) <code>1024×1024</code> 权重矩阵（<code>std=0.02</code>）注入单个离群值（0.08–10.0）后的 INT8 对称量化：离群值升至 5.0 时，per-tensor 的权重 SNR 从 39.3 dB 跌至 5.2 dB，线性层输出相对误差飙升到 55.1%（输出最大绝对误差 1.45）；per-channel 将影响隔离在单个通道内，SNR 仍保持 34.5 dB，输出相对误差仅 2.00%（输出最大绝对误差 0.64）。</figcaption>
</figure>

### 6.3 大模型量化的难点和主要方法

- **激活值的离群特征**：LLM.int8() [[9]](#ref-9) 发现，模型规模超过约 67 亿参数后，激活值中会出现少数几个数值特别大的维度，直接把激活值量化到 int8 效果会明显变差。它的做法是把这些离群维度单独用 fp16 计算，其余用 int8。
- **GPTQ** [[5]](#ref-5)：逐层量化，每量化一列权重，就用二阶信息（基于这一层输入的 Hessian 近似）调整还没量化的列，补偿量化误差。可以把 1750 亿参数的模型量化到 3–4 位，单张 GPU 几个小时完成。
- **AWQ** [[6]](#ref-6)：观察到只有约 1% 的权重通道（对应激活值较大的输入通道）对效果影响最大。量化前把这些通道乘以一个大于 1 的系数（同时把对应的激活值除以同样的系数，乘积不变），让它们的相对量化误差变小。不需要反向传播（见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)），泛化性好。
- **FP8**：H100 支持 FP8 矩阵乘法，权重和激活值都可以用 8 位浮点，训练和推理都能用，比 int8 更容易保持精度。
- **KV Cache 量化**：把缓存的 K、V 也量化到 8 位或 4 位，直接减少长上下文时的显存和读取量。
- **量化与微调结合（QLoRA）**：4 位权重量化不只用于推理——把冻结的底模以 4-bit NormalFloat（NF4）加双重量化存进显存、前向按块反量化回 bf16，再只训练 16 位的低秩适配器，就能在单卡上微调超大模型（公式与机制见[LoRA 篇第 11 节](/deep-learning/lora/#11-常见变体)）。

> **易错点：量化不一定变快。** 仅权重量化在 decode（带宽瓶颈）时效果明显；但在 prefill 或大 batch（算力瓶颈）时，反量化的额外计算可能抵消掉收益，甚至变慢。是否加速要看具体的 batch 大小和 kernel 实现。

## 7. 投机解码

### 7.1 思路

decode 每步只生成一个 token，而大模型读一遍权重的时间几乎不随“这一步处理几个 token”变化（带宽瓶颈）。如果能**一次让大模型验证好几个 token**，读一遍权重就能前进好几步。

**投机解码**（speculative decoding）[[3]](#ref-3)：

1. 用一个小而快的**草稿模型**（如同系列的 1B 模型）连续生成 $$k$$ 个候选 token；
2. 把这 $$k$$ 个 token 一起送进大模型（**目标模型**）做一次前向，得到它在这 $$k + 1$$ 个位置上的概率分布（和 prefill 一样是并行计算）；
3. 从第一个候选开始逐个检查：接受就继续，拒绝就在这个位置按修正后的分布重新采样一个 token，丢掉后面的候选；如果 $$k$$ 个全部接受，再从大模型最后一个位置的分布中多采样一个。

每一轮大模型只做一次前向，却能生成 1 到 $$k + 1$$ 个 token。

### 7.2 为什么输出分布不变

接受和拒绝的规则保证了最终的输出**和直接用大模型采样的分布完全相同**，不是近似。设大模型在某个位置的分布是 $$p$$，草稿模型是 $$q$$，草稿给出的 token 是 $$x \sim q$$：

<span id="eq-7"></span>

$$
\begin{aligned}
a(x) &= \min\!\left(1,\, \frac{p(x)}{q(x)}\right) &&\text{（接受草稿 } x \text{ 的概率）}, \\
r(x) &= \frac{\max\!\big(p(x) - q(x),\, 0\big)}{\sum_{y} \max\!\big(p(y) - q(y),\, 0\big)} &&\text{（拒绝后重采样的修正分布）}
\end{aligned}
\tag{7}
$$

- 以概率 $$a(x)$$ 接受 $$x$$；
- 如果拒绝，从修正分布 $$r(x)$$ 中重新采样。

按[式 (7)](#eq-7)得到的 token 恰好服从 $$p$$，且单步接受率为 $$\beta = \sum_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q)$$（$$\mathrm{TV}$$ 为全变差距离），草稿模型越接近大模型，接受率越高。

<details class="callout" markdown="1">
<summary markdown="span">推导：为什么经过“接受 / 拒绝重采样”后，输出分布严格等于目标模型 $$p(x)$$？</summary>

把最终输出 token 记为随机变量 $$X$$，分“直接接受”和“拒绝后重采样”两个互斥事件计算 $$P(X = x)$$：

1. **草稿抽到 $$x$$ 且被接受的概率**：
   $$
   P(\text{accept } x) = q(x)\,\min\!\left(1,\, \frac{p(x)}{q(x)}\right) = \min\!\big(p(x),\, q(x)\big).
   $$
   （若 $$q(x) = 0$$，该项自然为 0。）
2. **总接受率 $$\beta$$ 与总拒绝率 $$1 - \beta$$**：对所有词表元素 $$y$$ 求和，并利用 $$\sum_y p(y) = 1$$ 与恒等式 $$p(y) - \min(p(y), q(y)) = \max(p(y) - q(y), 0)$$：
   $$
   \begin{aligned}
   \beta &= \sum_{y} \min\!\big(p(y),\, q(y)\big), \\
   1 - \beta &= \sum_{y} \Big(p(y) - \min\!\big(p(y),\, q(y)\big)\Big)
              = \sum_{y} \max\!\big(p(y) - q(y),\, 0\big).
   \end{aligned}
   $$
   注意 $$\sum_y \max(p(y) - q(y), 0) = \frac{1}{2}\sum_y \lvert p(y) - q(y)\rvert = \mathrm{TV}(p, q)$$，因此总接受率恰为 $$\beta = 1 - \mathrm{TV}(p, q)$$。
3. **发生拒绝且从 $$r$$ 中重采到 $$x$$ 的概率**：$$1 - \beta$$ 正好与[式 (7)](#eq-7)中 $$r(x)$$ 的归一化分母消掉：
   $$
   P(\text{reject and resample } x) = (1 - \beta)\,r(x) = \max\!\big(p(x) - q(x),\, 0\big).
   $$
4. **两条路径相加得到边际分布**：
   $$
   \begin{aligned}
   P(X = x) &= P(\text{accept } x) + P(\text{reject and resample } x) \\
            &= \min\!\big(p(x),\, q(x)\big) + \max\!\big(p(x) - q(x),\, 0\big) \\
            &= p(x).
   \end{aligned}
   $$
   逐情况验证最后一步：若 $$p(x) \ge q(x)$$，则 $$q(x) + (p(x) - q(x)) = p(x)$$；若 $$p(x) < q(x)$$，则 $$p(x) + 0 = p(x)$$。

因此，无论草稿分布 $$q$$ 与 $$p$$ 相差多大，输出分布都**严格无损**地等于目标模型 $$p$$；草稿质量只决定接受率 $$\beta = 1 - \mathrm{TV}(p, q)$$（从而决定加速比），不会引入任何分布偏差。

</details>

用蒙特卡洛（见[数学基础第 4.4 节](/deep-learning/math-foundation/#44-蒙特卡洛估计)）验证（`speculative.py`）：

```python
import numpy as np
rng = np.random.default_rng(0)
p = np.array([0.40, 0.25, 0.20, 0.10, 0.05])     # 目标模型
q = np.array([0.10, 0.40, 0.20, 0.20, 0.10])     # 草稿模型（故意选得很不准）

def one_step():
    x = rng.choice(5, p=q)                        # 草稿模型给出候选
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True                            # 接受
    r = np.maximum(p - q, 0); r /= r.sum()        # 拒绝：从修正分布重采样
    return rng.choice(5, p=r), False

out = [one_step() for _ in range(200_000)]
# ≈ [0.4 0.25 0.2 0.1 0.05]，和 p 一样
print(np.bincount([o[0] for o in out], minlength=5) / len(out))
print(np.mean([o[1] for o in out]), 1 - 0.5 * np.abs(p - q).sum())   # ≈ 0.700 0.7：接受率
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 3–4 行**：在 5 个 token 的玩具词表上设定目标分布 `p` 与故意偏离较大的草稿分布 `q`，用来验证即便 `q` 很不准也不会改变最终采样分布。
- **第 6–9 行**：`one_step()` 先从草稿分布 `q` 采样候选 `x`，再生成 $$[0, 1)$$ 均匀随机数并与 [式 (7)](#eq-7) 的接受概率 $$\min(1, p(x)/q(x))$$ 比较；命中则直接返回 `(x, True)`。
- **第 10–11 行**：若被拒绝，计算残差正部 `np.maximum(p - q, 0)` 并归一化得到修正分布 `r`，从中重采样一个 token 返回 `(x_new, False)`。
- **第 13–16 行**：重复 20 万次蒙特卡洛试验，统计输出 token 的经验频率（与 `p` 完全一致），并把经验接受率与理论值 $$1 - \mathrm{TV}(p, q) = 1 - \frac{1}{2}\sum_x \lvert p(x) - q(x)\rvert = 0.7$$ 对照。

</details>

即使草稿模型很不准，输出分布也和目标模型一样，只是接受率低、加速少。

### 7.3 加速比和变体

设每个候选被接受的概率约为 $$\alpha$$，草稿模型单步相对大模型的延迟比为 $$c = t_{\text{draft}}/t_{\text{target}}$$，则一轮平均生成的 token 数与有效加速比为 [[3]](#ref-3)：

<span id="eq-8"></span>

$$
\mathbb{E}[\text{每轮生成 token 数}] = \frac{1 - \alpha^{k+1}}{1 - \alpha}, \qquad
\text{有效加速比} = \frac{1 - \alpha^{k+1}}{(1 - \alpha)(1 + c k)}
\tag{8}
$$

按[式 (8)](#eq-8)，$$\alpha = 0.8$$、$$k = 4$$ 时每轮平均生成约 3.4 个 token。扣掉草稿模型的开销，实际加速通常在 2–3 倍。Leviathan 等人在 T5-XXL（见[SD 篇第 11.3 节](/deep-learning/stable-diffusion/#113-sd3-与-t5-文本编码器)）上报告了 2–3 倍的加速，DeepMind 同期的工作 [[7]](#ref-7) 在 Chinchilla（见[LLM 基础第 7.2 节](/deep-learning/llm-basics/#72-chinchilla算力最优的配比)）70B 上报告了 2–2.5 倍。

<figure class="ddpm-fig">
<img src="/deep-learning/assets/efficient-inference/kv_and_speculative.png" alt="左：7B/70B 模型 MHA 与 GQA 在 1K–128K 上下文下的 KV Cache 显存占用；右：投机解码理论与蒙特卡洛实测加速比随接受率 alpha 和草稿步数 K 的变化" style="width:100%;height:auto;display:block;max-width:760px;margin:0 auto">
<figcaption>KV Cache 显存扩展与投机解码加速比实测（<code>code/systems/bench_figs.py</code>，图内为英文标签）。(a) BF16、<code>B=1</code>、上下文 1K–128K 下典型 7B/70B 模型的 KV Cache 占用：128K 时 Llama 2 70B MHA 需 343.6 GB，GQA（<code>h_kv=8</code>）降为 43.0 GB（缩小 8 倍），Llama 3 8B GQA 仅 17.2 GB。(b) 草稿代价 <code>c=0.05</code> 时有效加速比随接受率 <code>α</code> 和草稿步数 <code>K</code> 的变化（实线为解析式，散点为 20,000 轮蒙特卡洛模拟，二者贴合）：<code>α=0.8, K=4</code> 时实测加速 2.81×，<code>α=0.9, K=6</code> 达 4.01×；而 <code>α &lt; 0.3</code> 时过大的 <code>K</code> 会因草稿开销反而低于 1×。</figcaption>
</figure>

变体主要在“草稿从哪里来”：

- **Medusa**：不用单独的草稿模型，在大模型最后一层上加几个额外的预测头，分别预测后面第 2、3、4 个 token；
- **EAGLE**：用一个很小的网络在大模型的特征层面上做预测，接受率更高；
- **Lookahead / n-gram**：从 prompt 或已生成的文本中查找重复的片段作为草稿，在代码补全、文档改写这类输出和输入重复多的任务上很有效。

## 8. 推理时的并行、指标和工具

### 8.1 并行

[大规模训练](/deep-learning/large-scale-training/)中的并行方式在推理中也用，但目标不同：

- **张量并行（见[大规模训练第 7 节](/deep-learning/large-scale-training/#7-张量并行)）**：一个模型切到同一台服务器的多张卡上，每张卡读的权重变少，**单个请求的延迟降低**。模型放不下一张卡时（如 70B 模型 bf16 有 140 GB）是必需的。
- **流水线并行**（见[大规模训练第 8 节](/deep-learning/large-scale-training/#8-流水线并行)）：主要用于跨节点放下超大模型，对单个请求的延迟没有帮助。
- **数据并行**（多副本，见[大规模训练第 5 节](/deep-learning/large-scale-training/#5-数据并行ddp)）：同一个模型部署多份，各自处理不同的请求，提高总吞吐量。
- **专家并行**：MoE 模型（见 [MoE 篇](/deep-learning/moe/)）把不同专家放在不同卡上。
- **prefill / decode 分离**：prefill 是算力瓶颈，decode 是带宽瓶颈，放在同一组 GPU 上会互相干扰（一个长 prompt 的 prefill 会卡住所有正在 decode 的请求）。一些系统把两者放在不同的 GPU 上，prefill 完成后把 KV Cache 传给 decode 节点。

### 8.2 指标

| 指标 | 含义 | 主要受什么影响 |
|---|---|---|
| TTFT（time to first token） | 从发出请求到收到第一个 token | prefill 的计算、排队时间 |
| TPOT / ITL（time per output token） | 之后每个 token 的间隔 | decode 的带宽、batch 大小 |
| 吞吐量 | 每秒服务的总 token 数 | batch 大小、KV Cache 显存 |
| 每个 token 的成本 | GPU 费用 / 吞吐量 | 以上全部 |

延迟和吞吐量之间是**权衡**：batch 越大，吞吐量越高、每个 token 越便宜，但每个请求的 TPOT 会变长。在线聊天要求低延迟，离线批量处理（如数据合成）追求高吞吐。

### 8.3 工具

| 工具 | 特点 |
|---|---|
| vLLM | PagedAttention 的原始实现，连续批处理、前缀缓存、多种量化，社区最活跃 |
| SGLang | RadixAttention 前缀缓存，适合多轮对话和结构化生成 |
| TensorRT-LLM | NVIDIA 官方，针对 NVIDIA GPU 深度优化 |
| llama.cpp / Ollama | CPU、Mac、消费级显卡上的本地推理，GGUF 量化格式 |
| Hugging Face Transformers | `model.generate` 内置 KV Cache，方便实验，但不是为高并发服务设计的 |

## 9. 对照：扩散模型的推理加速

扩散模型（[DDPM](/deep-learning/ddpm-from-scratch/)、[DiT](/deep-learning/dit/)）不是自回归的：每一步把整张图（所有 latent token）一起去噪，没有“前面的 token 算过就不再变”的结构，所以**没有 KV Cache**。它的推理代价是“采样步数 × 每步网络的计算量”，并且每步处理大量 token，通常是**算力瓶颈**。优化方向因此不同：

| 方向 | 方法 | 对应 LLM 的什么 |
|---|---|---|
| 减少步数 | 更好的采样器（[DDIM](/deep-learning/ddim/)、DPM-Solver）、[Flow Matching](/deep-learning/flow-matching/) 的直路径、蒸馏和一致性模型（1–4 步） | 投机解码（都是减少“大模型跑几次”） |
| 每步更便宜 | FlashAttention、量化（FP8 / int8）、更小的 patch 数 | 相同 |
| 步与步之间复用 | 相邻步骤的特征很相似，缓存深层特征跳过部分计算（DeepCache、视频 DiT 的特征缓存） | 和 KV Cache 一样是“不重复算” |
| CFG 的代价 | 条件和无条件两次前向合成一个 batch；或者把 CFG 蒸馏进模型 | |
| 并行 | 多卡切分 token 序列（序列并行），或者不同卡负责不同的 patch | 张量并行降低延迟 |

实时视频和数字人场景（[实时视频扩散](/deep-learning/fast-video-diffusion/)）中，逐帧或逐块生成的视频模型重新带回了自回归结构，KV Cache 也随之回到扩散模型中：已经生成的帧的 K、V 被缓存下来，供后面的帧做注意力。

## 10. 总结

| 方法 | 解决什么 | 原理 | 代价 |
|---|---|---|---|
| KV Cache | decode 重复计算 | 缓存之前 token 的 K、V | 显存随序列长度和并发数线性增长 |
| MQA / GQA / MLA | KV Cache 太大 | 多个 query 头共享 K、V，或压缩到低维 | 需要在训练时就采用（或少量继续训练） |
| FlashAttention | 注意力读写 HBM 多、显存 $$O(T^2)$$ | 分块 + 在线 softmax，矩阵不落 HBM | 需要专门的 kernel |
| 连续批处理 | 请求长度不一导致的空等 | 每生成一个 token 就重新调度 batch | 调度更复杂 |
| PagedAttention | KV Cache 显存碎片和预留浪费 | 固定大小的块 + 块表 | 注意力 kernel 要按块表读取 |
| 前缀缓存 | 相同前缀反复 prefill | 复用已算好的前缀 KV | 占显存，需要淘汰策略 |
| 权重量化 | decode 读权重慢、显存不够 | 低位存储，计算时反量化 | 精度损失；大 batch 时未必加速 |
| 投机解码 | 每次读权重只生成一个 token | 草稿模型起草、大模型并行验证，输出分布不变 | 需要草稿模型或额外的头；接受率低时收益小 |

## 11. 自检

1. 为什么说 decode 是显存带宽瓶颈？batch 为 1 时 7B 模型在 A100 上每秒最多生成多少个 token？
2. KV Cache 为什么可行？它依赖了模型的什么性质？
3. Llama 2 7B 每个 token 的 KV Cache 是多少？怎样算？
4. GQA 是怎样减小 KV Cache 的？它和 MQA 有什么区别？
5. FlashAttention 是近似算法吗？它为什么更快？
6. 在线 softmax 中，最大值更新为 $$m'$$ 后，之前累积的分母和输出要怎样处理？
7. 连续批处理和 PagedAttention 分别解决什么问题？
8. 为什么量化时一个离群值会让整个矩阵的误差变大？怎样缓解？
9. 投机解码为什么不会改变输出的分布？接受率由什么决定？
10. 扩散模型为什么没有 KV Cache？它的推理加速主要靠什么？

<details markdown="1">
<summary>参考答案</summary>

1. 每生成一个 token 要读一遍全部权重（14 GB），计算只有约 $$1.4 \times 10^{10}$$ 次运算。读数据要 7 毫秒，计算只要约 0.045 毫秒，所以上限约为每秒 140 个 token，由带宽决定。
2. 依赖 causal mask：前面的 token 看不到后面的 token，所以它们的 K、V 在生成后续 token 时不会改变，算一次就可以一直复用。双向注意力的模型（如 BERT）或扩散模型不满足这个条件。
3. $$2 \times L \times h_{kv} \times d_h \times 2$$ 字节 $$= 2 \times 32 \times 32 \times 128 \times 2 = 524288$$ 字节，即 512 KiB。4096 个 token 约 2 GiB。
4. 把 $$h$$ 个 query 头分成 $$h_{kv}$$ 组，每组共享一组 K、V，KV Cache 缩小 $$h/h_{kv}$$ 倍。MQA 是 $$h_{kv} = 1$$ 的极端情况，缓存最小但质量下降较多；GQA 在两者之间折中。省下的既是显存（能同时服务更多请求），也是 decode 每步读缓存的带宽。
5. 不是近似，结果和标准注意力相同。它更快是因为不把 $$T \times T$$ 的注意力矩阵写回 HBM，大幅减少了显存读写；计算量并没有减少（训练时反向还要重新计算一部分）。
6. 都乘以 $$e^{m - m'}$$，把它们换到新的最大值基准下，再加上新一块的贡献。
7. 连续批处理解决“一批请求长度不同、先结束的空等、新请求排队”的问题，按 token 粒度调度。PagedAttention 解决按最大长度预留连续显存造成的三种浪费（为将来 token 预留的位置、最终用不上的内部碎片、分配器造成的外部碎片），按固定大小的块按需分配，并支持前缀共享。
8. scale 由最大绝对值决定，离群值把 scale 拉大，其他数被量化得很粗，大部分变成 0。缓解办法：按通道或按小组量化，单独处理离群维度（LLM.int8()），或者像 AWQ 一样先对重要通道做缩放。
9. 以 $$\min(1, p/q)$$ 接受草稿，拒绝时从 $$\max(p - q, 0)$$ 归一化后重采样，两部分加起来恰好是 $$p$$。接受率是 $$\sum \min(p, q) = 1 - \mathrm{TV}(p, q)$$，草稿模型越接近目标模型越高。
10. 扩散模型每一步对所有 token 做双向注意力，所有 token 的值每一步都在变，没有可以复用的 K、V。加速主要靠减少采样步数（更好的采样器、蒸馏、一致性模型），以及降低每步的计算量（FlashAttention、量化、特征缓存）。

</details>

## 12. 要点回顾

- **推理分 prefill 和 decode 两个阶段**：prefill 并行处理 prompt，算力瓶颈；decode 每步一个 token，显存带宽瓶颈（算术强度约等于 batch 大小）。
- **KV Cache** 利用因果掩码，把之前 token 的 K、V 缓存起来，每步只算新 token；它的大小是 $$2Lh_{kv}d_h T B$$ × 字节数，长上下文、高并发时比权重还大，决定了并发数和 decode 读缓存的带宽。实现细节见从 GPT-2 到 Llama 篇。
- **MQA / GQA / MLA** 让多个 query 头共享或压缩 K、V，是缩小 KV Cache 最直接的办法，现在的主流模型都用 GQA。
- **FlashAttention** 用分块和在线 softmax，不把 $$T \times T$$ 矩阵写回 HBM：结果精确，显存 $$O(T)$$，速度更快。
- **连续批处理**按 token 调度请求，**PagedAttention** 用块和块表管理 KV Cache，两者让一张卡能同时服务尽可能多的请求；前缀缓存复用相同前缀。
- **量化**主要是仅权重量化（int8 / int4 / FP8），减少 decode 时读的数据量；难点是离群值，GPTQ、AWQ 是常用的方法。
- **投机解码**用草稿模型起草、大模型一次验证多个 token，接受 / 拒绝规则保证输出分布和大模型完全相同，通常加速 2–3 倍。
- **指标**：TTFT、TPOT、吞吐量、成本；延迟和吞吐量之间要权衡。
- **扩散模型**没有 KV Cache，推理加速主要靠减少步数和降低每步计算量；逐帧生成的视频模型重新用上了 KV Cache。
- **易错点**：KV Cache 按 $$h_{kv}$$ 个头存，复制给 query 头之后再存就白做了 GQA；显存单位分清 KiB / MiB / GiB 和 GB；仅权重量化在 prefill 和大 batch 时不一定变快；投机解码的加速取决于接受率。
