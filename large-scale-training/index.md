---
date: 2026-11-28 10:46:00 -0800
updated: 2026-12-08 01:20:00 -0800
tags: [Distributed Training, LLM, Systems]
keywords: >-
  distributed training, data parallel, DDP, all-reduce, NCCL, ZeRO, FSDP, tensor parallel, Megatron-LM, pipeline parallel, 1F1B, mixed precision, activation checkpointing, MFU, PyTorch.
summary: >-
  从只会单卡训练出发，讲清楚大模型是怎样在成百上千张 GPU 上训练的：先算清楚一张卡的显存花在参数、梯度、优化器状态和激活值的哪里，再介绍单卡上的混合精度、梯度累积和激活重计算；然后是多卡通信的基础（集合通信、ring all-reduce、NVLink 和 InfiniBand），最经典的数据并行 DDP，以及 ZeRO / FSDP、Megatron 张量并行、流水线并行（GPipe、1F1B）、序列并行和 3D 并行；最后是 MFU、checkpoint、容错、多机启动等工程考量。每部分配有图、公式和 PyTorch 代码。
layout: note
title: "大规模训练：从单卡到多机多卡"
description: "How large models are trained on hundreds or thousands of GPUs, starting from single-GPU training: memory accounting, mixed precision, gradient accumulation and checkpointing, collective communication and ring all-reduce, data parallel (DDP), ZeRO and FSDP, Megatron tensor parallelism, pipeline parallelism (GPipe, 1F1B), sequence parallelism, 3D parallelism, and engineering concerns such as MFU, checkpointing and fault tolerance."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;fill:#475467}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 大规模训练：从单卡到多机多卡

前面各篇的实验都在一张卡（甚至 CPU）上完成：一个模型、一个优化器、一个训练循环。可是 GPT-3、Llama、Stable Diffusion（见[SD 篇](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流)）和 Stable Diffusion 3（见 [Flow Matching 篇第 9 节](/deep-learning/flow-matching/#9-sd3-和-flux-里的-flow-matching)）这样的模型，参数量从几十亿到几千亿，训练数据有上万亿个 token，它们是在成百上千张 GPU 上同时训练出来的。

这篇文章假设读者只会单卡训练，从零讲清楚“多卡训练”到底在做什么：

1. 为什么一张卡不够：显存放不下，或者算得太慢；
2. 单卡上能做的优化：混合精度、梯度累积、激活重计算；
3. 多卡之间怎样通信：集合通信和 ring all-reduce；
4. 几种并行方式：**数据并行**（最经典，也最常用）、ZeRO / FSDP、张量并行、流水线并行、序列并行，以及它们的组合；
5. 真正训练时的工程问题：怎样估算时间和成本、checkpoint、硬件故障、多机启动。

推理阶段的优化（[KV Cache](/deep-learning/efficient-inference/#3-kv-cache)、[FlashAttention](/deep-learning/efficient-inference/#4-flashattention)、[量化](/deep-learning/efficient-inference/#6-量化)与[推理并行](/deep-learning/efficient-inference/#81-并行)等）放在[高效推理篇](/deep-learning/efficient-inference/)。

## 参考资料

本文主要参考 PyTorch DDP 的论文 [1]、ZeRO [2]、Megatron-LM 的两篇论文 [3][4]、GPipe [5] 和混合精度训练 [6]；激活值显存的公式来自 [7]。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] PyTorch DDP**：Li et al. *PyTorch Distributed: Experiences on Accelerating Data Parallel Training*. VLDB 2020. [arxiv.org/abs/2006.15704](https://arxiv.org/abs/2006.15704)。DDP 的设计：梯度分桶、通信和反向计算重叠。
- <a id="ref-2"></a>**[2] ZeRO**：Rajbhandari et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*. SC 2020. [arxiv.org/abs/1910.02054](https://arxiv.org/abs/1910.02054)。显存账本（每个参数 16 字节）和三级切分；PyTorch 的 FSDP 是同一思路。
- <a id="ref-3"></a>**[3] Megatron-LM**：Shoeybi et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. 2019. [arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053)。Transformer 的张量并行。
- <a id="ref-4"></a>**[4] Megatron 3D 并行**：Narayanan et al. *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*. SC 2021. [arxiv.org/abs/2104.04473](https://arxiv.org/abs/2104.04473)。张量、流水线、数据并行的组合，交错式 1F1B，以及怎样选并行配置。
- <a id="ref-5"></a>**[5] GPipe**：Huang et al. *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*. NeurIPS 2019. [arxiv.org/abs/1811.06965](https://arxiv.org/abs/1811.06965)。微批次流水线和“气泡”。
- <a id="ref-6"></a>**[6] 混合精度训练**：Micikevicius et al. *Mixed Precision Training*. ICLR 2018. [arxiv.org/abs/1710.03740](https://arxiv.org/abs/1710.03740)。fp32 主权重和 loss scaling。
- <a id="ref-7"></a>**[7] 激活值显存**：Korthikanti et al. *Reducing Activation Recomputation in Large Transformer Models*. MLSys 2023. [arxiv.org/abs/2205.05198](https://arxiv.org/abs/2205.05198)。每层激活值的字节数公式和序列并行。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 为什么一张卡不够；从两张卡到上万张卡；三个切分方向 |
| 2 | 符号约定 | 沿用 ZeRO 和 Megatron 论文的记号，和全站记号的对应 |
| 3 | 单卡 | 显存账本（每参数 16 字节）、混合精度、梯度累积、激活重计算 |
| 4 | 通信基础 | 集合通信；ring all-reduce 每卡发送 $$2\frac{N-1}{N}M$$；节点内外的带宽差 |
| 5 | 数据并行 DDP | 和大 batch 等价；分桶和反向重叠；代码；大 batch 的学习率 |
| 6 | ZeRO 和 FSDP | 依次切优化器状态、梯度、参数；ZeRO-1/2 通信量和 DDP 相同，ZeRO-3 是 1.5 倍 |
| 7 | 张量并行 | MLP 先按列切再按行切，注意力按头切；每层都要 all-reduce |
| 8 | 流水线并行 | GPipe 的微批次和气泡、1F1B；序列、上下文、专家并行 |
| 9 | 组合起来 | 3D 并行和怎样选配置 |
| 10 | 工程考量 | MFU、数据加载、checkpoint、容错、调试、工具 |
| 11–13 | 总结、自检、要点回顾 | |

### 前置知识

- **一次训练迭代**：前向计算损失 → 反向计算梯度 → 优化器用梯度更新参数。多卡训练的所有方法，都是在把这三步中的某些部分分到不同的卡上做。
- **Adam 优化器**（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)）：每个参数除了参数本身和梯度，还要存两个状态，一阶矩 $$m$$ 和二阶矩 $$v$$。这让优化器状态的显存是参数的两倍以上（[第 3.1 节](#31-显存账本)）。
- **Transformer 的结构**：注意力和 MLP，见 [Transformer](/deep-learning/transformer-study/)。张量并行和序列并行都是按 Transformer 的结构来切分的。
- **GPU 的两种资源**：**显存**（存放参数、激活值等，A100 / H100 为 80 GB，消费级的 RTX 4090 为 24 GB）和**算力**（每秒浮点运算次数，A100 的 bf16 稠密算力约 312 TFLOPS）。多卡训练要同时解决“放不下”和“算得慢”两个问题。

## 1. 背景

### 1.1 为什么一张卡不够

**原因一：放不下。** 用 Adam 和混合精度训练时，每个参数大约要 16 字节的显存（[第 3.1 节](#31-显存账本)）。一个 70 亿参数（7B）的模型光是参数、梯度和优化器状态就要 112 GB，超过一张 80 GB 的卡，还没算激活值。GPT-3（175B）需要约 2.8 TB。

**原因二：算得太慢。** 训练一个 Transformer 的计算量约为 $$6\Psi D$$ 次浮点运算（推导见[语言模型基础第 5.4 节](/deep-learning/llm-basics/#54-参数量和计算量)与 [Chinchilla 配比](/deep-learning/llm-basics/#72-chinchilla算力最优的配比)），$$\Psi$$ 是参数量（即全站记号里的 $$N$$，见[第 2 节](#2-符号约定)），$$D$$ 是训练的 token 数（前向约 $$2\Psi D$$，反向约 $$4\Psi D$$）。Llama 2 7B 用 2 万亿个 token 训练，计算量约 $$6 \times 7 \times 10^{9} \times 2 \times 10^{12} \approx 8.4 \times 10^{22}$$。一张 A100 如果能发挥 40% 的峰值算力（约 125 TFLOPS），需要约 21 年；用 1024 张卡，约 8 天。Llama 2 论文报告的实际用量是 18.4 万 A100 GPU 小时，折算下来是每张卡约 127 TFLOPS（$$8.4 \times 10^{22} / (1.84 \times 10^{5} \times 3600\ \text{s})$$），约为峰值的 41%，和这个估算一致。

所以多卡训练有两个目标：**把放不下的模型拆开放**，以及**把要算很久的计算分摊出去**。不同的并行方式解决的是其中一个或两个。

### 1.2 历史：从两张卡到上万张卡

| 年份 | 工作 | 做了什么 |
|---|---|---|
| 2012 | AlexNet | 一张 GTX 580 只有 3 GB 显存，放不下模型，于是把网络的通道分到**两张卡**上，只在部分层之间交换数据。这是最早的“模型并行”之一 |
| 2012–2014 | DistBelief、参数服务器 | Google 和李沐等人的参数服务器：几台服务器存参数，大量 worker 算梯度后推给服务器。异步更新，服务器带宽容易成为瓶颈 |
| 2017 | Horovod、ring all-reduce | 百度把 HPC 领域的 ring all-reduce 引入深度学习，Uber 做成 Horovod：没有中心服务器，所有卡平等地交换梯度。同年 Facebook 用 256 张 GPU、batch 8192 在 1 小时内训完 ImageNet（Goyal 等），提出线性缩放学习率和 warmup |
| 2018–2020 | PyTorch DDP、NCCL | 数据并行成为标准做法，PyTorch 内置 DDP [[1]](#ref-1) |
| 2019 | Megatron-LM、GPipe | 模型太大、一张卡放不下时，按层内（张量并行 [[3]](#ref-3)）或按层间（流水线并行 [[5]](#ref-5)）切开 |
| 2019–2021 | ZeRO、FSDP | 数据并行时每张卡不再存完整的优化器状态、梯度和参数，按需通信 [[2]](#ref-2) |
| 2021 | Megatron 3D 并行 | 张量、流水线、数据并行组合，在 3072 张 A100 上训练 1 万亿参数的模型，达到峰值算力的 52% [[4]](#ref-4) |
| 2022 至今 | 序列并行、上下文并行、专家并行 | 处理长序列（上下文并行）和 MoE 模型（专家并行）。Llama 3 405B 在 1.6 万张 H100 上训练 |

### 1.3 一张图看懂几种并行

一个模型的训练可以从三个方向切开：

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="三种并行方式：数据并行切数据，张量并行切每一层的权重矩阵，流水线并行按层切">
  <text x="127" y="22" text-anchor="middle">数据并行</text>
  <text x="127" y="40" text-anchor="middle" class="sm">每张卡一份完整模型，各算一部分数据</text>
  <g transform="translate(22,56)">
    <rect x="0" y="0" width="96" height="150" rx="8" fill="#e6eef8" stroke="#2b6cb0"/>
    <rect x="12" y="14" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/><rect x="12" y="46" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/><rect x="12" y="78" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/><rect x="12" y="110" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/>
    <text x="48" y="172" text-anchor="middle" class="sm">GPU 0：数据 1/2</text>
    <rect x="114" y="0" width="96" height="150" rx="8" fill="#e6eef8" stroke="#2b6cb0"/>
    <rect x="126" y="14" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/><rect x="126" y="46" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/><rect x="126" y="78" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/><rect x="126" y="110" width="72" height="24" rx="4" fill="#fff" stroke="#2b6cb0"/>
    <text x="162" y="172" text-anchor="middle" class="sm">GPU 1：数据 2/2</text>
    <line x1="96" y1="196" x2="114" y2="196" stroke="#d9822b" stroke-width="2"/>
    <text x="105" y="216" text-anchor="middle" class="sm" style="fill:#d9822b">反向后 all-reduce 梯度</text>
  </g>
  <text x="380" y="22" text-anchor="middle">张量并行</text>
  <text x="380" y="40" text-anchor="middle" class="sm">每一层的权重矩阵按列/行切开</text>
  <g transform="translate(290,56)">
    <rect x="0" y="0" width="84" height="150" rx="8" fill="#fde7d0" stroke="#d9822b"/>
    <rect x="96" y="0" width="84" height="150" rx="8" fill="#fde7d0" stroke="#d9822b"/>
    <rect x="12" y="14" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/><rect x="108" y="14" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/>
    <rect x="12" y="46" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/><rect x="108" y="46" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/>
    <rect x="12" y="78" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/><rect x="108" y="78" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/>
    <rect x="12" y="110" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/><rect x="108" y="110" width="60" height="24" rx="4" fill="#fff" stroke="#d9822b"/>
    <text x="42" y="30" text-anchor="middle" class="sm">左半</text><text x="138" y="30" text-anchor="middle" class="sm">右半</text>
    <text x="90" y="172" text-anchor="middle" class="sm">每层都切成两半，</text>
    <text x="90" y="188" text-anchor="middle" class="sm">两张卡一起算同一批数据</text>
    <text x="90" y="216" text-anchor="middle" class="sm" style="fill:#d9822b">每层内部都要通信</text>
  </g>
  <text x="633" y="22" text-anchor="middle">流水线并行</text>
  <text x="633" y="40" text-anchor="middle" class="sm">按层切：前几层一张卡，后几层一张卡</text>
  <g transform="translate(540,56)">
    <rect x="0" y="0" width="84" height="150" rx="8" fill="#e7f5ec" stroke="#2f855a"/>
    <rect x="102" y="0" width="84" height="150" rx="8" fill="#e7f5ec" stroke="#2f855a"/>
    <rect x="12" y="30" width="60" height="24" rx="4" fill="#fff" stroke="#2f855a"/><rect x="12" y="90" width="60" height="24" rx="4" fill="#fff" stroke="#2f855a"/>
    <rect x="114" y="30" width="60" height="24" rx="4" fill="#fff" stroke="#2f855a"/><rect x="114" y="90" width="60" height="24" rx="4" fill="#fff" stroke="#2f855a"/>
    <text x="42" y="46" text-anchor="middle" class="sm">层 1</text><text x="42" y="106" text-anchor="middle" class="sm">层 2</text>
    <text x="144" y="46" text-anchor="middle" class="sm">层 3</text><text x="144" y="106" text-anchor="middle" class="sm">层 4</text>
    <line x1="84" y1="75" x2="102" y2="75" stroke="#2f855a" stroke-width="2"/>
    <text x="93" y="172" text-anchor="middle" class="sm">只在相邻阶段之间</text>
    <text x="93" y="188" text-anchor="middle" class="sm">传激活值和梯度</text>
    <text x="93" y="216" text-anchor="middle" class="sm" style="fill:#2f855a">问题：等待造成“气泡”</text>
  </g>
  <text x="380" y="292" text-anchor="middle" class="sm">大模型训练通常三者同时用：节点内张量并行，节点间流水线并行，最外层数据并行（3D 并行，见第 9 节）</text>
</svg>
<figcaption>三种基本的并行方式。ZeRO / FSDP 是数据并行的省显存版本：每张卡仍然算不同的数据，但模型状态切开存放。</figcaption>
</figure>

| 方式 | 切的是什么 | 解决的问题 | 通信 | 第几节 |
|---|---|---|---|---|
| 数据并行（DDP） | 数据（batch） | 算得慢 | 每步一次梯度 all-reduce | 5 |
| ZeRO / FSDP | 数据 + 模型状态的存放 | 算得慢 + 模型状态放不下 | 比 DDP 多约 50%（ZeRO-3） | 6 |
| 张量并行 | 每层的权重矩阵 | 单层或激活值放不下 | 每层多次 all-reduce，通信量大，只适合节点内 | 7 |
| 流水线并行 | 层 | 模型放不下 | 相邻阶段点对点，通信量小，但有气泡 | 8 |
| 序列 / 上下文并行 | 序列长度 | 长序列的激活值放不下 | 每层 all-gather / reduce-scatter 或环形传 K、V | 8.4 |

**读完这一章应该知道**：训练大模型要同时解决“放不下”和“算得慢”两件事，三个切分方向（数据、层内、层间）各解决其中一部分，实际训练是把它们组合起来用。后面各章的展开顺序是：先算清楚一张卡的显存并把它用好（[第 3 节](#3-单卡先把一张卡用好)），再讲卡与卡之间怎样通信（[第 4 节](#4-通信基础)），然后依次是数据并行（[第 5 节](#5-数据并行ddp)）、ZeRO / FSDP（[第 6 节](#6-zero-和-fsdp把模型状态切开)）、张量并行（[第 7 节](#7-张量并行)）、流水线并行（[第 8 节](#8-流水线并行)），最后是它们的组合（[第 9 节](#9-组合起来3d-并行)）和工程问题（[第 10 节](#10-工程考量)）。

## 2. 符号约定

| 公式符号 | 含义 | 例子（7B 模型） |
|---|---|---|
| $$\Psi$$ | 参数量 | $$7 \times 10^9$$ |
| $$L, h, a$$ | 层数、隐藏维度、注意力头数 | 32, 4096, 32 |
| $$s$$ | 序列长度（token 数） | 4096 |
| $$b$$ | 一张卡上一次前向的 batch（micro-batch） | 1 |
| $$B$$ | 全局 batch，每次参数更新用到的样本总数 | 例如 1024 |
| $$N$$ | GPU 总数 | |
| $$d, t, p$$ | 数据并行、张量并行、流水线并行的路数，$$N = d \cdot t \cdot p$$ | 例如 $$d=16, t=8, p=8$$ |
| $$m$$ | 流水线里一个全局 batch 被分成的 micro-batch 数 | |
| $$D$$ | 训练的 token 总数 | $$2 \times 10^{12}$$ |

这里的 $$\Psi$$、$$N$$ 沿用 ZeRO 论文 [[2]](#ref-2)；$$h$$、$$a$$、$$s$$、$$b$$ 和并行路数 $$d, t, p$$ 沿用 Megatron 的论文 [[4]](#ref-4)[[7]](#ref-7)。它们和全站记号的对应关系是：

| 本文 | 全站记号 | 说明 |
|---|---|---|
| $$\Psi$$（参数量） | $$N$$ | 训练计算量写成 $$6\Psi D$$，即全站的 $$6ND$$ |
| $$N$$（GPU 数） | — | 本文的 $$N$$ 只表示 GPU 数，不是参数量 |
| $$h$$（隐藏维度） | $$d$$ | 本文的 $$h$$ 不表示头数 |
| $$a$$（头数） | $$h$$ | |
| $$s$$（序列长度） | $$T$$ | |
| $$d$$（数据并行路数） | — | 本文的 $$d$$ 不表示宽度 |
| $$B$$（全局 batch）、$$D$$（token 数）、$$L$$（层数） | 相同 | |

## 3. 单卡：先把一张卡用好

### 3.1 显存账本

训练时显存里有四类东西：

1. **参数**：$$\Psi$$ 个数；
2. **梯度**：和参数一样多；
3. **优化器状态**：Adam 每个参数有 $$m$$、$$v$$ 两个状态；
4. **激活值**：前向时每一层的中间结果，要留到反向时算梯度用。

前三项合称**模型状态**，大小只和参数量有关；激活值和 batch、序列长度有关。此外还有临时缓冲区和显存碎片，通常再多占 10%–20%。

**模型状态：每个参数 16 字节。** 混合精度训练（[第 3.2 节](#32-混合精度)）时，前向和反向用 bf16（或 fp16），但优化器更新用 fp32 [[2]](#ref-2)[[6]](#ref-6)：

| 内容 | 精度 | 每个参数的字节数 |
|---|---|---|
| 参数（前向、反向用） | bf16 | 2 |
| 梯度 | bf16 | 2 |
| 主权重（master weights，优化器更新的是它） | fp32 | 4 |
| Adam 一阶矩 $$m$$ | fp32 | 4 |
| Adam 二阶矩 $$v$$ | fp32 | 4 |
| **合计** | | **16** |

ZeRO 论文 [[2]](#ref-2) 把模型状态显存记为：

<span id="eq-1"></span>

$$
\begin{aligned}
M_{\text{states}}
&= \underbrace{2\Psi}_{\text{bf16 参数}} + \underbrace{2\Psi}_{\text{bf16 梯度}} + \underbrace{(4 + 4 + 4)\Psi}_{\text{fp32 主权重与 Adam } m, v} \\
&= (4 + K)\Psi = 16\Psi\ \text{字节} \qquad (K = 12).
\end{aligned}
\tag{1}
$$

可以看到，**优化器相关的部分（$$K\Psi = 12\Psi$$）占了四分之三**，这正是 ZeRO 先切优化器状态的原因（[第 6 节](#6-zero-和-fsdp把模型状态切开)）。

**激活值。** 对 GPT 结构的一层 Transformer，不做任何并行和重计算时，16 位精度下需要保存的激活值约为 [[7]](#ref-7)

<span id="eq-2"></span>

$$
\begin{aligned}
M_{\text{act}}^{\text{layer}}
&= s\,b\,h \left(34 + 5\,\frac{a\,s}{h}\right) = 34\,s\,b\,h + 5\,a\,b\,s^2 \quad \text{（标准注意力，含 } O(s^2) \text{ 项）}, \\
M_{\text{act, FA}}^{\text{layer}}
&\approx 34\,s\,b\,h \quad \text{（FlashAttention，降为 } O(s)\text{）}.
\end{aligned}
\tag{2}
$$

$$34\,sbh$$ 来自各个线性层的输入、LayerNorm（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）、GeLU、dropout（见[神经网络基础第 3.3 节](/deep-learning/nn-basics/#33-正则化与-train--eval-模式)）掩码等；$$5\,as^2b$$ 来自注意力分数矩阵（见[Transformer 篇第 3.4 节](/deep-learning/transformer-study/#34-缩放点积注意力单头)；$$a$$ 个头，每个 $$s \times s$$），它随序列长度**平方**增长。7B 模型、$$s = 4096$$ 时，后一项是前一项的近 5 倍。FlashAttention（见[高效推理篇第 4 节](/deep-learning/efficient-inference/#4-flashattention)）不把注意力矩阵存下来，反向时重新计算，这一项就没有了。

这个公式是 Korthikanti 等人 [[7]](#ref-7) 对 GPT 结构推出来的（LayerNorm、GeLU MLP、每层有 dropout）。Llama 结构用 RMSNorm（见[Llama 篇第 4 节](/deep-learning/gpt2-to-llama/#4-rmsnorm)）、SwiGLU（见[Llama 篇第 6 节](/deep-learning/gpt2-to-llama/#6-swiglu)）（中间层是 $$\tfrac{8}{3}h$$ 宽的两路）、没有 dropout，常数 34 和 5 都会有所不同，用它估算 Llama 的激活值只是近似。

> **易错点：激活值和 batch 成正比，模型状态和 batch 无关。** 显存不够时，减小 batch 只能减少激活值。如果连 batch = 1 都放不下，问题出在模型状态上，要靠 ZeRO 或模型并行，而不是调小 batch。

#### 数值示例：一个 7B 模型

以 Llama 结构的 7B 模型为例（$$L = 32$$ 层，隐藏维度 $$h = 4096$$，32 个头，序列长度 4096），用 bf16 混合精度和 Adam 训练。激活值一行用的是 Korthikanti 等人针对 GPT 结构（GeLU MLP、带 dropout）推出的公式 [[7]](#ref-7)，Llama 的 SwiGLU、RMSNorm、没有 dropout（见[神经网络基础第 3.3.3 节](/deep-learning/nn-basics/#333-dropout)）会让常数项有所不同，所以只是近似：

| 项目 | 显存 | 计算方法 |
|---|---|---|
| bf16 参数 | 14 GB | 2 字节 × 70 亿 |
| bf16 梯度 | 14 GB | 2 字节 × 70 亿 |
| fp32 主权重 + Adam 的 $$m$$、$$v$$ | 84 GB | 12 字节 × 70 亿 |
| **模型状态合计** | **112 GB** | 16 字节 × 70 亿 |
| 激活值（micro-batch 为 1，普通注意力） | 约 104 GB | 上面的公式 |
| 激活值（用 FlashAttention） | 约 18 GB | 不存注意力矩阵 |

一张 80 GB 的卡连模型状态都放不下。用 8 张卡和 ZeRO-3（[第 6 节](#6-zero-和-fsdp把模型状态切开)）把模型状态切开，每张卡只要 14 GB。

#### 一个可以运行的最小例子

下面的函数按上表的规则估算显存和训练时间（完整版在 `code/systems/memory.py`）：

```python
def model_states_gb(params, zero_stage=0, n_gpus=1):
    p, g, o = 2 * params, 2 * params, 12 * params     # bf16 参数、bf16 梯度、fp32 优化器相关
    if zero_stage >= 1: o /= n_gpus                   # ZeRO-1：切优化器状态
    if zero_stage >= 2: g /= n_gpus                   # ZeRO-2：再切梯度
    if zero_stage >= 3: p /= n_gpus                   # ZeRO-3：再切参数
    return (p + g + o) / 1e9

def activations_gb(layers, seq, micro_batch, hidden, heads, flash=True):
    per_layer = seq * micro_batch * hidden * (34
                                              + (0 if flash else 5 * heads * seq / hidden))
    return layers * per_layer / 1e9

def train_days(params, tokens, n_gpus, peak_tflops=312, mfu=0.4):
    return 6 * params * tokens / (n_gpus * peak_tflops * 1e12 * mfu) / 86400

P = 7e9
print(model_states_gb(P), model_states_gb(P, 3, 8))              # 112.0 14.0
print(round(activations_gb(32, 4096, 1, 4096, 32, flash=False)),
      round(activations_gb(32, 4096, 1, 4096, 32)))               # 104 18
print(round(train_days(P, 2e12, 1) / 365), round(train_days(P, 2e12, 1024), 1))   # 21 7.6
```


### 3.2 混合精度

| 格式 | 符号位 | 指数位 | 尾数位 | 最大值 | 说明 |
|---|---|---|---|---|---|
| fp32 | 1 | 8 | 23 | $$3.4 \times 10^{38}$$ | 传统训练的默认精度 |
| fp16 | 1 | 5 | 10 | 65504 | 范围小，小梯度容易变成 0（下溢） |
| bf16 | 1 | 8 | 7 | $$3.4 \times 10^{38}$$ | 范围和 fp32 一样，精度低；A100 起支持 |

用 16 位做矩阵乘法，速度是 fp32 的数倍（GPU 的 Tensor Core 为 16 位设计），显存和带宽也减半。但全部用 16 位训练会出问题，混合精度训练 [[6]](#ref-6) 用了三个办法：

1. **保留一份 fp32 主权重。** 参数更新 $$\theta \leftarrow \theta - \eta g$$ 中，$$\eta g$$ 往往比 $$\theta$$ 小几个数量级，在 16 位下直接加会被舍入掉。所以优化器在 fp32 的主权重上更新，每步再转成 16 位给前向用。
2. **loss scaling（只有 fp16 需要）。** fp16 的最小正数约为 $$6 \times 10^{-8}$$，很多梯度比这还小，会变成 0。做法是把损失乘以一个大数（如 $$2^{16}$$）再反向，梯度也就放大了同样倍数，更新前再除回来。如果出现 inf，说明放大过头了，跳过这一步并减小倍数。
3. **某些运算保持 fp32。** softmax（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）、LayerNorm、损失函数等对精度敏感，自动混合精度会让它们用 fp32 计算。

**bf16 的指数位和 fp32 一样，不会下溢，所以不需要 loss scaling。** 现在大模型训练基本都用 bf16。PyTorch 的写法：

```python
model = model.cuda()                         # 参数保持 fp32（就是主权重）
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
scaler = torch.amp.GradScaler()              # 只有 fp16 需要；bf16 可以去掉
for x, y in loader:
    with torch.autocast("cuda", dtype=torch.float16):    # 前向中的矩阵乘法用 16 位
        loss = loss_fn(model(x), y)
    opt.zero_grad()
    scaler.scale(loss).backward()            # loss × scale 再反向
    scaler.step(opt)                         # 先把梯度除以 scale；有 inf 则跳过这一步
    scaler.update()                          # 调整 scale
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 1–2 行**：`model.cuda()` 让模型参数保持默认 fp32 精度，它们本身就是混合精度训练中的**主权重（master weights）**，供 `AdamW`（见[神经网络基础第 3.2.1 节](/deep-learning/nn-basics/#321-从-sgd-到-adamw)）直接做高精度更新。
- **第 3 行**：实例化 `GradScaler` 用于动态维护 loss scaling 因子 $$S$$；若改用 `dtype=torch.bfloat16`，因 bf16 与 fp32 拥有相同的 8 位指数域不会下溢，可省略 `scaler`，直接 `loss.backward(); opt.step()`（另见 [GPT-2 从零实现第 9.3 节](/deep-learning/gpt2-from-scratch/#93-gpu-上的加速手段)）。
- **第 5–6 行**：`torch.autocast` 上下文会自动分派算子精度——`Linear`、`Conv`、`bmm` 等矩阵乘法切到 fp16 走 Tensor Core，而 `softmax`、`LayerNorm`、交叉熵损失等对数值范围敏感的算子自动保持 fp32。
- **第 7–8 行**：`scaler.scale(loss)` 将损失乘以 $$S$$ 再调用 `.backward()`，使所有梯度同步放大 $$S$$ 倍，避免微小梯度在 fp16 中下溢为 0；反向传播会自动沿用前向记录的精度策略，不需要把 `.backward()` 放进 `autocast` 块内。
- **第 9–10 行**：`scaler.step(opt)` 先把梯度除以 $$S$$ 还原（若要做梯度裁剪，应在其前显式调用 `scaler.unscale_(opt)` 再裁剪），并扫描是否出现 `inf`/`nan`：若正常则执行 `opt.step()`，若溢出则跳过本次参数更新；最后 `scaler.update()` 根据是否溢出动态增大或缩小 $$S$$。

</details>

这种写法（autocast）里参数本身是 fp32，16 位的副本在前向时临时生成；DeepSpeed、Megatron 等框架则是显式地存一份 16 位参数和一份 fp32 主权重。两种方式在显存账本上略有不同，但思路一样。

### 3.3 梯度累积

想要全局 batch 为 $$B$$，但一张卡一次只能放下 $$b$$ 个样本时，可以连续做 $$B / b$$ 次前向和反向，把梯度累加起来，再更新一次参数：

```python
accum = B // b
for i, (x, y) in enumerate(loader):          # loader 每次给 b 个样本
    loss = loss_fn(model(x), y) / accum       # 除以 accum，累加后等于大 batch 的平均损失
    loss.backward()                           # 梯度在 .grad 里累加
    if (i + 1) % accum == 0:
        opt.step()
        opt.zero_grad()
```

梯度累积在数学上和大 batch 等价（BatchNorm 除外，它的统计量只在每个小 batch 内算），代价是时间：没有并行，只是分几次算。在多卡训练中，它常和数据并行一起用：全局 batch = 每卡 micro-batch × 累积步数 × 数据并行路数。

### 3.4 激活重计算

激活值是“前向存下来、反向时用”的。**激活重计算**（activation checkpointing，也叫 gradient checkpointing）的做法是：前向时只保存每个 block 的输入，丢掉 block 内部的中间结果；反向到这个 block 时，用保存的输入把这个 block 的前向再算一遍，得到中间结果后再反向。

- 显存：每层只存一个输入（$$2sbh$$ 字节），激活值从每层 $$sbh(34 + 5as/h)$$ 降到约 $$2sbh$$；
- 代价：每个 block 多做一次前向，前向约占一次迭代计算量的 1/3，所以总计算量增加约 33%。

```python
from torch.utils.checkpoint import checkpoint

class Model(nn.Module):
    def forward(self, x):
        for blk in self.blocks:
            x = checkpoint(blk, x, use_reentrant=False)   # 只存 x，blk 内部反向时重算
        return self.head(x)
```

实际中常用**选择性重计算** [[7]](#ref-7)：只重算注意力分数这类“占显存多、计算量小”的部分，其余照常保存，用很小的计算代价换回大部分显存。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：为什么激活重计算只需约 33% 额外算力，就能把深度为 $$L$$ 的网络峰值激活显存从 $$O(L)$$ 降到 $$O(\sqrt{L})$$？</summary>

先看**额外算力为何约 33%**：对单个 Transformer block，前向计算量约为 $$2\Psi_{\text{blk}} D_{\text{step}}$$，反向传播需要同时算对激活值的梯度（传给上一层）和对权重的梯度，计算量约为前向的两倍，即 $$4\Psi_{\text{blk}} D_{\text{step}}$$，一次完整迭代共 $$6\Psi_{\text{blk}} D_{\text{step}}$$。激活重计算让每个 block 在反向时多跑一遍前向，总计算量从 $$6\Psi_{\text{blk}} D_{\text{step}}$$ 变为 $$8\Psi_{\text{blk}} D_{\text{step}}$$，相对增幅恰好是

$$
\frac{2}{2 + 4} = \frac{1}{3} \approx 33.3\%.
$$

再看**显存为何能从 $$O(L)$$ 降到 $$O(\sqrt{L})$$**（Chen 等，2016）：设网络有 $$L$$ 层，每层激活值大小相同（记为 1 单位）。如果不做重计算，必须保存全部 $$L$$ 层的激活值，峰值显存为 $$O(L)$$。现在把 $$L$$ 层按每段 $$k$$ 层切分为 $$L / k$$ 段，前向时只保存每段入口的检查点（共 $$L / k$$ 个张量）；反向执行到某一段时，从该段入口重新做一次段内前向，临时存下段内 $$k$$ 层的激活值，算完该段反向后立即释放。此时峰值激活显存为：

$$
\begin{aligned}
M(k)
&= \underbrace{\frac{L}{k}}_{\text{各段边界检查点}} + \underbrace{k}_{\text{当前段重算出的中间激活}} \\
&\ge 2\sqrt{\frac{L}{k}\cdot k} = 2\sqrt{L},
\end{aligned}
$$

由均值不等式，当且仅当 $$k^* = \sqrt{L}$$ 时取到最小值 $$2\sqrt{L} = O(\sqrt{L})$$，而每层仍只需重算一次前向（总算力增幅不超过 $$1/3$$）。上面代码中对每个 Transformer block 都设一个检查点（相当于 $$k = 1$$，但把 block 内部的十余个算子打包成一段），由于 block 边界只有 1 个隐状态（$$2sbh$$ 字节），而 block 内部激活值高达 [式 (2)](#eq-2) 的 $$sbh(34 + 5as/h)$$，在 $$L$$ 不算极深时就已经把激活显存压掉了 15 倍以上。

</details>

### 3.5 单卡小结

| 方法 | 省什么 | 代价 |
|---|---|---|
| 混合精度（bf16） | 激活值和参数副本减半，计算更快 | 需要 fp32 主权重；fp16 还要 loss scaling |
| 梯度累积 | 用小 micro-batch 得到大的全局 batch | 时间（串行） |
| 激活重计算 | 激活值大幅减少 | 计算量约 +33% |
| FlashAttention | 注意力矩阵不再存储 | 几乎没有，反而更快（见[高效推理篇第 4.3 节](/deep-learning/efficient-inference/#43-分块和在线-softmax)） |

这些都用上之后，单卡还是放不下、或者算得太慢，就要用多卡了。

## 4. 通信基础

### 4.1 集合通信

多卡训练中，卡之间交换数据的方式基本都是几种固定的**集合通信**（collective communication）操作。设有 $$N$$ 张卡，第 $$i$$ 张卡上有一个向量 $$x_i$$：

| 操作 | 结果 | 在哪里用 |
|---|---|---|
| broadcast | 所有卡都得到 $$x_0$$ | 开始时同步初始参数 |
| reduce | 第 0 张卡得到 $$\sum_i x_i$$ | |
| **all-reduce** | 所有卡都得到 $$\sum_i x_i$$ | DDP 的梯度求和、张量并行 |
| **reduce-scatter** | 第 $$i$$ 张卡得到 $$\sum_j x_j$$ 的第 $$i$$ 段 | ZeRO 的梯度、序列并行 |
| **all-gather** | 所有卡都得到 $$[x_0, x_1, \dots, x_{N-1}]$$ 拼接 | ZeRO-3 收集参数、序列并行 |
| all-to-all | 第 $$i$$ 张卡把 $$x_i$$ 的第 $$j$$ 段发给第 $$j$$ 张卡 | MoE 的专家并行 |

一个重要的关系：**all-reduce = reduce-scatter + all-gather**。先让每张卡负责求和一段，再把各段求好的和分发给所有卡。ZeRO 就是利用了这个分解（[第 6 节](#6-zero-和-fsdp把模型状态切开)）。

在 PyTorch 里，这些操作都在 `torch.distributed` 中，例如 `dist.all_reduce(tensor)` 会把所有卡上的 `tensor` 原地替换为它们的和。NVIDIA GPU 之间的通信由 **NCCL** 库实现，CPU 上可以用 gloo 后端（本文的示例代码都可以在 CPU 上用 gloo 运行）。

### 4.2 Ring all-reduce

最直接的 all-reduce 是把所有向量发给一张卡求和，再发回去。这张卡要收发 $$2(N-1)$$ 个向量，卡越多越慢。**Ring all-reduce** 把 $$N$$ 张卡连成一个环，每张卡只和左右邻居通信：

<figure class="ddpm-fig">
<svg viewBox="0 0 760 270" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ring all-reduce：4 张卡、向量分成 4 段，先 reduce-scatter 3 步，每张卡得到一段完整的和；再 all-gather 3 步">
  <defs><marker id="ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#d9822b"/></marker></defs>
  <text x="190" y="20" text-anchor="middle">第一阶段：reduce-scatter（N−1 步）</text>
  <text x="570" y="20" text-anchor="middle">第二阶段：all-gather（N−1 步）</text>
  <g transform="translate(40,40)">
    <g class="sm">
      <text x="0" y="22">GPU 0</text><text x="0" y="62">GPU 1</text><text x="0" y="102">GPU 2</text><text x="0" y="142">GPU 3</text>
    </g>
    <g stroke="#98a2b3">
      <rect x="50" y="8" width="56" height="22" fill="#f8fafc"/><rect x="106" y="8" width="56" height="22" fill="#e6eef8"/><rect x="162" y="8" width="56" height="22" fill="#f8fafc"/><rect x="218" y="8" width="56" height="22" fill="#f8fafc"/>
      <rect x="50" y="48" width="56" height="22" fill="#f8fafc"/><rect x="106" y="48" width="56" height="22" fill="#f8fafc"/><rect x="162" y="48" width="56" height="22" fill="#e6eef8"/><rect x="218" y="48" width="56" height="22" fill="#f8fafc"/>
      <rect x="50" y="88" width="56" height="22" fill="#f8fafc"/><rect x="106" y="88" width="56" height="22" fill="#f8fafc"/><rect x="162" y="88" width="56" height="22" fill="#f8fafc"/><rect x="218" y="88" width="56" height="22" fill="#e6eef8"/>
      <rect x="50" y="128" width="56" height="22" fill="#e6eef8"/><rect x="106" y="128" width="56" height="22" fill="#f8fafc"/><rect x="162" y="128" width="56" height="22" fill="#f8fafc"/><rect x="218" y="128" width="56" height="22" fill="#f8fafc"/>
    </g>
    <g class="sm"><text x="78" y="0" text-anchor="middle">段0</text><text x="134" y="0" text-anchor="middle">段1</text><text x="190" y="0" text-anchor="middle">段2</text><text x="246" y="0" text-anchor="middle">段3</text></g>
    <g class="mono">
      <text x="134" y="24" text-anchor="middle">Σ段1</text><text x="190" y="64" text-anchor="middle">Σ段2</text><text x="246" y="104" text-anchor="middle">Σ段3</text><text x="78" y="144" text-anchor="middle">Σ段0</text>
    </g>
    <text x="162" y="182" text-anchor="middle" class="sm">每步：把一段发给下一张卡，对方加到自己的那段上</text>
    <text x="162" y="200" text-anchor="middle" class="sm">N−1 步后，每张卡恰好有一段是所有卡的和（蓝色）</text>
  </g>
  <g transform="translate(420,40)">
    <g class="sm">
      <text x="0" y="22">GPU 0</text><text x="0" y="62">GPU 1</text><text x="0" y="102">GPU 2</text><text x="0" y="142">GPU 3</text>
    </g>
    <g stroke="#98a2b3" fill="#e6eef8">
      <rect x="50" y="8" width="56" height="22"/><rect x="106" y="8" width="56" height="22"/><rect x="162" y="8" width="56" height="22"/><rect x="218" y="8" width="56" height="22"/>
      <rect x="50" y="48" width="56" height="22"/><rect x="106" y="48" width="56" height="22"/><rect x="162" y="48" width="56" height="22"/><rect x="218" y="48" width="56" height="22"/>
      <rect x="50" y="88" width="56" height="22"/><rect x="106" y="88" width="56" height="22"/><rect x="162" y="88" width="56" height="22"/><rect x="218" y="88" width="56" height="22"/>
      <rect x="50" y="128" width="56" height="22"/><rect x="106" y="128" width="56" height="22"/><rect x="162" y="128" width="56" height="22"/><rect x="218" y="128" width="56" height="22"/>
    </g>
    <text x="162" y="182" text-anchor="middle" class="sm">每步：把已经求好和的段传给下一张卡（直接覆盖）</text>
    <text x="162" y="200" text-anchor="middle" class="sm">N−1 步后，所有卡都有完整的和</text>
  </g>
  <path d="M330,95 C350,60 380,60 400,95" fill="none" stroke="#d9822b" stroke-width="2" marker-end="url(#ra)"/>
  <text x="380" y="255" text-anchor="middle" class="sm">环：GPU 0 → 1 → 2 → 3 → 0。每张卡每步只发 1/N 的数据，所有卡同时收发，链路都被用上</text>
</svg>
<figcaption>Ring all-reduce（N = 4）：向量切成 N 段，先 reduce-scatter 再 all-gather，共 2(N−1) 步。</figcaption>
</figure>

每一步，每张卡发送 $$1/N$$ 的数据，共 $$2(N-1)$$ 步，所以**每张卡发送的总数据量是**

<span id="eq-3"></span>

$$
\begin{aligned}
V_{\text{ring}}
&= \underbrace{(N-1)\cdot \frac{M}{N}}_{\text{reduce-scatter}} + \underbrace{(N-1)\cdot \frac{M}{N}}_{\text{all-gather}} \\
&= 2\,\frac{N-1}{N}\,M < 2M.
\end{aligned}
\tag{3}
$$

$$M$$ 是向量的大小。这个量几乎和卡数 $$N$$ 无关（$$N$$ 很大时趋近 $$2M$$），而且所有卡同时收发，所有链路的带宽都用上了。这是数据并行能扩展到大量 GPU 的基础。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：为什么 Ring All-Reduce 的单卡通信量 $$2\frac{N-1}{N}M$$ 几乎与卡数 $$N$$ 无关，而超大集群为何还会切到树形算法？</summary>

可以从**带宽项**和**延迟项**两方面拆解单次集合通信的耗时（$$\alpha\text{-}\beta$$ 模型，其中 $$\alpha$$ 为单跳启动延迟，$$\beta$$ 为单条链路有效带宽）：

$$
\begin{aligned}
T_{\text{PS}} &= 2\alpha + \frac{2(N-1)M}{\beta} \qquad &&\text{（中心参数服务器，带宽项随 } N \text{ 线性爆炸）}, \\
T_{\text{ring}} &= 2(N-1)\alpha + 2\,\frac{N-1}{N}\,\frac{M}{\beta} \qquad &&\text{（Ring All-Reduce，带宽项有上界 } 2M/\beta\text{）}.
\end{aligned}
$$

- **带宽最优性**：要把 $$N$$ 张卡的数据汇总再分发给所有卡，任何算法中每张卡至少要把非本地的 $$(N-1)/N$$ 份信息送出（reduce-scatter 下界 $$\frac{N-1}{N}M$$）并再接收 $$(N-1)/N$$ 份最终结果（all-gather 下界 $$\frac{N-1}{N}M$$）。Ring All-Reduce 把 $$N$$ 条点对点链路在每一步同时打满，因此达到理论带宽下界，且与 $$N$$ 近似无关。
- **延迟瓶颈**：Ring All-Reduce 需要串行走 $$2(N-1)$$ 跳，总延迟为 $$2(N-1)\alpha$$。当数据量 $$M$$ 很大（例如几十 MB 的梯度桶）且 $$N$$ 不算极大时，带宽项占主导；但在上千张卡的超大规模集群上，或者同步小张量时，$$2(N-1)\alpha$$ 会变得不可忽略。因此 NCCL 在大 $$N$$ 或小 $$M$$ 场景下会自动切换到**双二叉树（Double Binary Tree）**等树形算法，把跳数从 $$O(N)$$ 降到 $$O(\log N)$$，同时保持近似的满带宽。

</details>

下面用 numpy 模拟这个过程，验证结果正确、每张卡的发送量符合公式（`ring_allreduce.py`）：

```python
import numpy as np

def ring_allreduce(xs):
    N = len(xs)
    chunks = [np.array_split(x.copy(), N) for x in xs]       # chunks[卡][段]
    sent = 0
    for k in range(N - 1):                                   # reduce-scatter
        msgs = [(i, (i - k) % N, chunks[i][(i - k) % N].copy()) for i in range(N)]
        for i, c, data in msgs:
            chunks[(i + 1) % N][c] += data                   # 发给下一张卡，对方累加
            sent += data.size
    for k in range(N - 1):                                   # all-gather
        msgs = [(i, (i + 1 - k) % N, chunks[i][(i + 1 - k) % N].copy()) for i in range(N)]
        for i, c, data in msgs:
            chunks[(i + 1) % N][c] = data                    # 发给下一张卡，对方覆盖
            sent += data.size
    return [np.concatenate(c) for c in chunks], sent / N

rng = np.random.default_rng(0)
for N in (2, 4, 8):
    xs = [rng.normal(size=1000) for _ in range(N)]
    out, per_gpu = ring_allreduce(xs)
    print(N, all(np.allclose(o, sum(xs)) for o in out), per_gpu, 2 * (N - 1) / N * 1000)
# 2 True 1000.0 1000.0
# 4 True 1500.0 1500.0
# 8 True 1750.0 1750.0
```

实际的 NCCL 会根据拓扑选择环形、树形等算法，但通信量的量级就是这个公式。

### 4.3 硬件和带宽

通信要花多少时间，取决于卡之间的连接方式。一台服务器（一个**节点**）通常装 8 张 GPU：

| 连接 | 范围 | 带宽（大致） | 说明 |
|---|---|---|---|
| HBM（显存） | 卡内 | A100 约 2 TB/s，H100 约 3.35 TB/s | 计算单元读显存 |
| NVLink / NVSwitch | 节点内，卡与卡之间 | A100 每卡 600 GB/s，H100 每卡 900 GB/s | 数据中心 GPU 才有 |
| PCIe 4.0 x16 | 卡与 CPU、无 NVLink 的卡之间 | 单向约 32 GB/s | 消费级显卡（如 RTX 4090）多卡只能走这里 |
| InfiniBand / RoCE | 节点之间 | 每块网卡 200–400 Gb/s（25–50 GB/s），每节点常配 8 块 | 跨节点比节点内慢一个数量级 |

两个直接的结论：

1. **节点内比节点间快约 10 倍。** 所以通信最频繁的并行方式（张量并行）放在节点内，通信少的（数据并行、流水线并行）跨节点。这是[第 9 节](#9-组合起来3d-并行)选择配置的基本原则。
2. **通信时间可以估算。** 一次 all-reduce 的时间约为 $$2\frac{N-1}{N} \cdot \frac{M}{\text{带宽}}$$。例如 7B 模型的 bf16 梯度 $$M = 14$$ GB，8 张 A100 用 NVLink（按 300 GB/s 的单向有效带宽算）约需 0.08 秒；如果跨节点、每节点 200 GB/s，约 0.12 秒；如果是消费级显卡走 PCIe（约 25 GB/s 有效），约 1 秒。和一步计算时间相比，通信能否被“藏起来”（[第 5.3 节](#53-ddp-的实现细节分桶和重叠)）决定了多卡能加速多少。

<figure class="ddpm-fig">
<img src="/deep-learning/assets/large-scale-training/ring_allreduce_scaling.png" alt="左：Ring AllReduce 单卡通信量与 Parameter Server 瓶颈通信量随卡数 P 的对比；右：不同互联带宽与通信重叠下的 7B 模型 DP 扩展效率" style="width:100%;height:auto;display:block;max-width:760px;margin:0 auto">
<figcaption>Ring AllReduce 通信量与数据并行扩展效率分析（<code>code/systems/bench_figs.py</code>，图内为英文标签）。(a) 瓶颈通信量随卡数 <code>P</code> 的变化：Parameter Server 中心节点需收发 <code>2(P−1)M</code>（<code>P=128</code> 时达 254M），而 Ring AllReduce 单卡仅 <code>2(P−1)/P · M</code>，随 <code>P</code> 增大趋近常数 <code>2M</code>（<code>P=2..32</code> 橙色散点为 NumPy 环模拟实测值，与公式完全吻合）。(b) 7B 模型（梯度 <code>M=14 GB</code>，单步计算 <code>T_comp=0.30 s</code>，单跳延迟 40 μs）在不同带宽/计算比 <code>γ</code> 下的 DP 扩展效率：NVLink（300 GB/s）开启分桶重叠后在 64 卡仍保持 96.9%；InfiniBand（100 GB/s）在 64 卡时是否与反向重叠使效率从 51.7% 提升至 78.8%；而 PCIe/200GbE（25 GB/s）受带宽瓶颈限制仅约 24.8%。</figcaption>
</figure>

## 5. 数据并行（DDP）

数据并行是最经典、最常用的多卡训练方式。只要模型能放进一张卡，第一选择就是它。

### 5.1 原理

$$N$$ 张卡各放一份**完全相同**的模型。每一步：

1. 把全局 batch 平均分成 $$N$$ 份，每张卡拿一份；
2. 每张卡独立做前向和反向，得到自己那份数据上的梯度 $$g_i$$；
3. **all-reduce 梯度并取平均**：$$\bar g = \frac{1}{N}\sum_i g_i$$，所有卡得到同样的 $$\bar g$$；
4. 每张卡用 $$\bar g$$ 做同样的优化器更新。

因为初始参数相同、每步用的梯度相同，所有卡上的参数始终保持一致，不需要再同步参数。

**为什么和单卡大 batch 完全等价。** 损失是对 batch 求平均，梯度是线性的：

<span id="eq-4"></span>

$$
\nabla_\theta \frac{1}{B}\sum_{k=1}^{B} \ell_k = \frac{1}{N}\sum_{i=1}^{N} \underbrace{\nabla_\theta \frac{1}{B/N}\sum_{k \in \text{第 } i \text{ 份}} \ell_k}_{g_i}
\tag{4}
$$

左边是单卡用全局 batch $$B$$ 的梯度，右边是 $$N$$ 张卡各自梯度的平均。所以 DDP 在数学上就是“用 $$N$$ 张卡算一个大 batch”，只是把计算分摊了。本文的示例代码在 2 个和 4 个进程上运行，和单进程大 batch 训练的参数差别在 $$3 \times 10^{-8}$$（浮点舍入误差）以内。

> **易错点：BatchNorm**（见[神经网络基础第 4.3.1 节](/deep-learning/nn-basics/#431-四种归一化)）**不等价。** BatchNorm 的均值和方差只在每张卡自己的 $$B/N$$ 个样本上算，和单卡大 batch 不同。每卡 batch 很小时（检测、分割常见）会影响效果，可以用 `SyncBatchNorm` 在卡之间同步统计量，代价是额外的通信。Transformer 用的 LayerNorm 对每个样本单独归一化，没有这个问题。

### 5.2 进程、rank 和启动

多卡训练的基本单位是**进程**：通常一张 GPU 对应一个进程，每个进程跑一份完全相同的训练脚本，只是编号不同。

- **world size**：进程总数 $$N$$；
- **rank**：全局编号 $$0, 1, \dots, N-1$$。rank 0 通常负责打印日志、保存 checkpoint；
- **local rank**：在本节点内的编号，用来选择使用哪张 GPU（`cuda:{local_rank}`）。

PyTorch 用 `torchrun` 启动：它在每个节点上创建若干进程，设置好 `RANK`、`WORLD_SIZE`、`LOCAL_RANK`、`MASTER_ADDR` 等环境变量；进程里调用 `dist.init_process_group` 时，各进程通过 `MASTER_ADDR:MASTER_PORT` 找到彼此、建立通信。

```bash
# 单机 8 卡
torchrun --nproc_per_node=8 train.py
# 两台机器各 8 卡：在两台机器上分别运行，只有 node_rank 不同
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 \
         --master_addr=10.0.0.1 --master_port=29500 train.py     # 第 1 台
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 \
         --master_addr=10.0.0.1 --master_port=29500 train.py     # 第 2 台
```

### 5.3 DDP 的实现细节：分桶和重叠

朴素的做法是：反向全部结束后，对每个参数的梯度各做一次 all-reduce。这有两个问题：小张量的通信效率很低（每次通信都有固定的启动延迟）；而且通信要等反向全部算完才开始，GPU 在通信时是空闲的。

PyTorch DDP 的做法 [[1]](#ref-1)：

- **分桶**：把梯度按顺序装进大小约 25 MB 的桶里，一个桶做一次 all-reduce。
- **和反向重叠**：反向是从最后一层往前算的。DDP 在参数上注册 hook，一个桶里的梯度全部算好，就立刻在后台对这个桶发起 all-reduce，同时 GPU 继续算前面层的梯度。等反向算完，大部分桶的通信也已经完成了。

所以 DDP 的额外时间不是“计算时间 + 通信时间”，而是“通信时间中没能藏进反向计算的那一部分”。模型越大、每步计算越多，通信越容易被藏住，加速比越接近线性。

> **易错点：梯度累积时用 `no_sync`。** 梯度累积（[第 3.3 节](#33-梯度累积)）的前几次 backward 不需要同步梯度，只有最后一次需要。直接写的话，DDP 每次 backward 都会 all-reduce，白白多了几倍通信。应该把前几次放在 `with model.no_sync():` 里。

### 5.4 代码

完整的 DDP 训练脚本（`ddp_train.py`，用 `torchrun --nproc_per_node=2 ddp_train.py` 在 CPU 上也能运行）。和单卡脚本相比，只多了标有注释的几行：

```python
import os
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def main():
    dist.init_process_group("nccl")                    # ① 建立通信（CPU 上用 "gloo"）
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)                  # ② 每个进程用自己的那张卡

    # ③ 每个进程拿 1/world 的数据
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=global_batch // world, sampler=sampler)

    # ④ 包一层 DDP：广播初始参数、注册梯度 hook
    model = DDP(make_model().cuda(), device_ids=[local_rank])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)                       # ⑤ 每个 epoch 换一种打乱方式
        for x, y in loader:
            loss = F.cross_entropy(model(x.cuda()), y.cuda())
            opt.zero_grad()
            loss.backward()                            # 梯度在这里被 all-reduce 并取平均
            opt.step()
        if rank == 0:                                  # ⑥ 只在 rank 0 保存，去掉 DDP 外壳
            torch.save(model.module.state_dict(), f"ckpt_{epoch}.pt")
    dist.destroy_process_group()
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 6–9 行**：`dist.init_process_group("nccl")` 根据 `torchrun` 注入的 `RANK`、`WORLD_SIZE`、`MASTER_ADDR` 建立进程组；随后取本进程的全局 `rank`、总进程数 `world` 以及节点内编号 `local_rank`，用 `torch.cuda.set_device(local_rank)` 将当前进程绑定到专属 GPU。
- **第 12–13 行**：`DistributedSampler` 按 `rank` 和 `world` 把数据集切成互不重叠的 `world` 份，保证每张卡只读自己的 $$1/N$$ 数据；`DataLoader` 的 `batch_size` 是**单卡** micro-batch，故传入 `global_batch // world` 才能维持期望的全局 batch $$B$$。
- **第 16–17 行**：`DDP(make_model().cuda(), device_ids=[local_rank])` 做两件事：构造时把 rank 0 的初始权重广播给所有卡，保证起点一致；同时在参数上注册 autograd hook，按 25 MB 分桶并在反向计算时异步发起梯度 all-reduce。
- **第 19–25 行**：每轮开头的 `sampler.set_epoch(epoch)` 用轮次作为随机种子重新打乱分片顺序；进入迭代后，前向只算本卡数据，`loss.backward()` 在反向传播期间触发分桶 all-reduce 并除以 `world` 得到 [式 (4)](#eq-4) 的全局平均梯度（若配合梯度累积，前几次 backward 应包在 `with model.no_sync():` 内跳过冗余通信），随后各卡独立执行相同的 `opt.step()`。
- **第 26–28 行**：只在 `rank == 0` 落盘，防止多进程并发写坏同一个 checkpoint 文件；通过 `model.module` 剥离 `DDP` 包装层，避免权重键名多出 `module.` 前缀，最后调用 `destroy_process_group()` 释放通信资源。

</details>

| 步骤 | 作用 | 忘了会怎样 |
|---|---|---|
| ① `init_process_group` | 进程之间建立通信 | 无法通信，DDP 报错 |
| ② `set_device` | 每个进程固定一张卡 | 所有进程挤在 0 号卡上 |
| ③ `DistributedSampler` | 每个进程拿不同的数据 | 所有卡算同样的数据，等于没有并行 |
| ④ `DDP(model)` | 广播 rank 0 的初始参数，反向时 all-reduce 梯度 | 各卡参数逐渐不同 |
| ⑤ `set_epoch` | 每个 epoch 的打乱顺序不同 | 每个 epoch 数据顺序都一样 |
| ⑥ rank 0 保存、`.module` | 避免多个进程同时写同一个文件；保存的权重名不带 `module.` 前缀 | 文件损坏；加载时键名对不上 |

> **易错点：每张卡的 batch 和全局 batch。** `batch_size` 是**每张卡**的 batch。从单卡改到 8 卡时，如果保持每卡 batch 不变，全局 batch 就变成了 8 倍，学习率通常也要调整（下一小节）。

### 5.5 全局 batch 变大以后：学习率怎么调

卡多了，全局 batch 通常也会变大。batch 变大后，每个 epoch 的更新次数变少，如果学习率不变，训练会变慢甚至变差。Goyal 等人（2017）在 ImageNet 上给出了两个经验规则：

- **线性缩放**：batch 变成 $$k$$ 倍，学习率也乘 $$k$$。他们用 256 张 GPU、batch 8192（学习率是 batch 256 时的 32 倍）在 1 小时内训完 ResNet-50，精度和小 batch 相同。
- **warmup**（见[神经网络基础第 3.2.2 节](/deep-learning/nn-basics/#322-学习率调度)）：前几个 epoch 学习率从小逐渐升到目标值，避免训练初期梯度大时更新过猛。

这些规则有适用范围：batch 大到一定程度（ResNet-50 上约 8K 以上）后，线性缩放不再成立，需要 LARS、LAMB 这类按层调整学习率的优化器。对 Adam，常用的经验是学习率按 $$\sqrt{k}$$ 缩放。LLM 通常直接沿用论文里调好的全局 batch 和学习率，数据并行路数变化时，用梯度累积保持全局 batch 不变。

## 6. ZeRO 和 FSDP：把模型状态切开

### 6.1 数据并行的冗余

DDP 里每张卡都存着**完整**的参数、梯度和优化器状态。$$N$$ 张卡就存了 $$N$$ 份一模一样的东西，而其中最大的优化器状态（每个参数 12 字节）只在 `opt.step()` 时用一次。ZeRO（Zero Redundancy Optimizer）[[2]](#ref-2) 的想法是：**每张卡只负责 $$1/N$$ 的模型状态**，需要的时候再通过通信拿到。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ZeRO 三个阶段：逐步把优化器状态、梯度、参数切分到各张卡上">
  <g class="sm"><text x="20" y="62">DDP</text><text x="20" y="112">ZeRO-1</text><text x="20" y="162">ZeRO-2</text><text x="20" y="212">ZeRO-3</text></g>
  <text x="210" y="24" text-anchor="middle">GPU 0</text><text x="460" y="24" text-anchor="middle">GPU 1</text>
  <g transform="translate(90,40)">
    <rect x="0" y="0" width="40" height="30" fill="#2b6cb0"/><rect x="40" y="0" width="40" height="30" fill="#d9822b"/><rect x="80" y="0" width="160" height="30" fill="#2f855a"/>
    <rect x="250" y="0" width="40" height="30" fill="#2b6cb0"/><rect x="290" y="0" width="40" height="30" fill="#d9822b"/><rect x="330" y="0" width="160" height="30" fill="#2f855a"/>
    <rect x="0" y="50" width="40" height="30" fill="#2b6cb0"/><rect x="40" y="50" width="40" height="30" fill="#d9822b"/><rect x="80" y="50" width="80" height="30" fill="#2f855a"/><rect x="160" y="50" width="80" height="30" fill="#fff" stroke="#2f855a" stroke-dasharray="4 3"/>
    <rect x="250" y="50" width="40" height="30" fill="#2b6cb0"/><rect x="290" y="50" width="40" height="30" fill="#d9822b"/><rect x="330" y="50" width="80" height="30" fill="#fff" stroke="#2f855a" stroke-dasharray="4 3"/><rect x="410" y="50" width="80" height="30" fill="#2f855a"/>
    <rect x="0" y="100" width="40" height="30" fill="#2b6cb0"/><rect x="40" y="100" width="20" height="30" fill="#d9822b"/><rect x="60" y="100" width="20" height="30" fill="#fff" stroke="#d9822b" stroke-dasharray="4 3"/><rect x="80" y="100" width="80" height="30" fill="#2f855a"/><rect x="160" y="100" width="80" height="30" fill="#fff" stroke="#2f855a" stroke-dasharray="4 3"/>
    <rect x="250" y="100" width="40" height="30" fill="#2b6cb0"/><rect x="290" y="100" width="20" height="30" fill="#fff" stroke="#d9822b" stroke-dasharray="4 3"/><rect x="310" y="100" width="20" height="30" fill="#d9822b"/><rect x="330" y="100" width="80" height="30" fill="#fff" stroke="#2f855a" stroke-dasharray="4 3"/><rect x="410" y="100" width="80" height="30" fill="#2f855a"/>
    <rect x="0" y="150" width="20" height="30" fill="#2b6cb0"/><rect x="20" y="150" width="20" height="30" fill="#fff" stroke="#2b6cb0" stroke-dasharray="4 3"/><rect x="40" y="150" width="20" height="30" fill="#d9822b"/><rect x="60" y="150" width="20" height="30" fill="#fff" stroke="#d9822b" stroke-dasharray="4 3"/><rect x="80" y="150" width="80" height="30" fill="#2f855a"/><rect x="160" y="150" width="80" height="30" fill="#fff" stroke="#2f855a" stroke-dasharray="4 3"/>
    <rect x="250" y="150" width="20" height="30" fill="#fff" stroke="#2b6cb0" stroke-dasharray="4 3"/><rect x="270" y="150" width="20" height="30" fill="#2b6cb0"/><rect x="290" y="150" width="20" height="30" fill="#fff" stroke="#d9822b" stroke-dasharray="4 3"/><rect x="310" y="150" width="20" height="30" fill="#d9822b"/><rect x="330" y="150" width="80" height="30" fill="#fff" stroke="#2f855a" stroke-dasharray="4 3"/><rect x="410" y="150" width="80" height="30" fill="#2f855a"/>
  </g>
  <g transform="translate(610,52)">
    <rect x="0" y="0" width="14" height="14" fill="#2b6cb0"/><text x="20" y="12" class="sm">bf16 参数（2Ψ）</text>
    <rect x="0" y="24" width="14" height="14" fill="#d9822b"/><text x="20" y="36" class="sm">bf16 梯度（2Ψ）</text>
    <rect x="0" y="48" width="14" height="14" fill="#2f855a"/><text x="20" y="60" class="sm">fp32 优化器（12Ψ）</text>
    <rect x="0" y="72" width="14" height="14" fill="#fff" stroke="#98a2b3" stroke-dasharray="4 3"/><text x="20" y="84" class="sm">不存（在别的卡上）</text>
  </g>
  <text x="380" y="242" text-anchor="middle" class="sm">两张卡的情况。宽度表示显存。每一级多切一类模型状态，每张卡只存自己负责的那 1/N</text>
</svg>
<figcaption>ZeRO 的三个阶段（N = 2）。</figcaption>
</figure>

| 阶段 | 每张卡存什么 | 每卡显存（字节） | 7.5B 模型、64 卡 [[2]](#ref-2) | 通信量（相对 DDP） |
|---|---|---|---|---|
| DDP | 全部 | $$16\Psi$$ | 120 GB | 1× |
| ZeRO-1 | 切优化器状态 | $$4\Psi + 12\Psi / N$$ | 31.4 GB | 1× |
| ZeRO-2 | 再切梯度 | $$2\Psi + 14\Psi / N$$ | 16.6 GB | 1× |
| ZeRO-3 | 再切参数 | $$16\Psi / N$$ | 1.9 GB | 1.5× |

结合 [式 (1)](#eq-1) 的模型状态账本与 [式 (3)](#eq-3) 的集合通信量（一份 bf16 参数或梯度的大小为 $$2\Psi$$ 字节，大 $$N$$ 下单次 reduce-scatter 或 all-gather 每卡约传 $$2\Psi$$ 字节，DDP 一次 all-reduce 约传 $$4\Psi$$ 字节），三级切分的单卡显存 $$M$$ 与每步通信量 $$V$$ 可以写为：

<span id="eq-5"></span>

$$
\begin{aligned}
M_{\text{ZeRO-1}} &= 4\Psi + \frac{12\Psi}{N}, & V_{\text{ZeRO-1}} &\approx 2\Psi\ (\text{RS}) + 2\Psi\ (\text{AG}) = 4\Psi\ \text{（}1\times\text{ DDP）}, \\
M_{\text{ZeRO-2}} &= 2\Psi + \frac{14\Psi}{N}, & V_{\text{ZeRO-2}} &\approx 2\Psi\ (\text{RS}) + 2\Psi\ (\text{AG}) = 4\Psi\ \text{（}1\times\text{ DDP）}, \\
M_{\text{ZeRO-3}} &= \frac{16\Psi}{N}, & V_{\text{ZeRO-3}} &\approx 2\Psi\ (\text{前向 AG}) + 2\Psi\ (\text{反向 AG}) + 2\Psi\ (\text{反向 RS}) = 6\Psi\ \text{（}1.5\times\text{ DDP）}.
\end{aligned}
\tag{5}
$$

### 6.2 每一级怎样工作

**ZeRO-1（切优化器状态）。** 每张卡仍然有完整的参数，照常前向、反向，反向时也在本卡上存完整的梯度。第 $$i$$ 张卡只负责第 $$i$$ 段参数的更新，所以它只需要第 $$i$$ 段梯度的和：梯度同步用 **reduce-scatter** 而不是 all-reduce。更新时，第 $$i$$ 张卡用自己那 $$1/N$$ 段的优化器状态更新那一段参数，然后用 all-gather 把更新好的各段参数拼回完整参数。通信量：reduce-scatter + all-gather 正好等于一次 all-reduce（[第 4.1 节](#41-集合通信)），所以和 DDP 一样 [[2]](#ref-2)。（如果先照常 all-reduce 梯度、更新后再 all-gather 参数，通信量会变成 DDP 的 1.5 倍。）

**ZeRO-2（再切梯度）。** 通信方式和 ZeRO-1 相同，区别在显存：既然第 $$i$$ 张卡只需要第 $$i$$ 段的梯度，其他段的梯度在反向中一算完、reduce-scatter 出去就可以丢掉，不用在本卡存一份完整的梯度。通信量仍然和 DDP 一样，显存又省了一块。

**ZeRO-3（再切参数）。** 每张卡平时只存 $$1/N$$ 的参数。前向算到某一层时，用 all-gather 临时拼出这一层的完整参数，算完立刻丢掉；反向时再 all-gather 一次，算出梯度后 reduce-scatter。每步要 2 次参数 all-gather 和 1 次梯度 reduce-scatter，通信量是 DDP 的 1.5 倍，换来模型状态显存随卡数线性下降。

**Offload。** 显存还是不够时，可以把优化器状态和更新计算放到 CPU 内存里（ZeRO-Offload），甚至放到 NVMe 硬盘上（ZeRO-Infinity）。代价是 CPU 和 GPU 之间的 PCIe 传输，速度会明显变慢，适合卡很少、想训练大模型的场合。

> **易错点：ZeRO 不减少激活值。** ZeRO 切的是模型状态；激活值仍然在每张卡上完整保存。长序列、大 micro-batch 时激活值占大头，要配合激活重计算、序列并行或张量并行。

<figure class="ddpm-fig">
<img src="/deep-learning/assets/large-scale-training/zero_memory_breakdown.png" alt="左：7B 模型在 8 卡下 DDP 与 ZeRO-1/2/3 及梯度检查点的单卡显存拆解；右：1 到 64 卡的单卡总显存扩展曲线" style="width:100%;height:auto;display:block;max-width:760px;margin:0 auto">
<figcaption>7B 模型（BF16 + Adam，FlashAttention，<code>s=4096, b=1</code>）在不同并行策略与卡数下的单卡显存精确拆解（<code>code/systems/bench_figs.py</code>，图内为英文标签）。(a) <code>N=8</code> 卡时的四项显存构成：DDP 单卡需 130.3 GB（超出 80 GB 显存上限）；ZeRO-1/2/3 依次切分优化器状态、梯度和参数，将单卡显存降至 56.8 / 44.5 / 32.3 GB；再开启激活重计算（CKPT）后激活值从 18.3 GB 降至 1.1 GB，总计仅 15.1 GB。(b) <code>N=1, 4, 8, 16, 64</code> 卡的扩展曲线：单纯 ZeRO-3 在 64 卡时受限于未切分的 18.3 GB 激活值下界（总计 20.0 GB），配合 CKPT 后 64 卡单卡仅需 2.8 GB。</figcaption>
</figure>

### 6.3 FSDP

**FSDP**（Fully Sharded Data Parallel）是 PyTorch 内置的 ZeRO-3 实现（也可以配置成相当于 ZeRO-2 的模式）。它按“单元”（通常是一个 Transformer block）切分和收集参数：前向到某个 block 时 all-gather 这个 block 的参数，同时预取下一个 block 的参数，让通信和计算重叠。

```python
# PyTorch 2.x 的 FSDP2 接口
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for block in model.blocks:
    fully_shard(block, mp_policy=mp)       # 每个 Transformer block 是一个切分单元
fully_shard(model, mp_policy=mp)           # 剩下的参数（embedding、输出层）作为最外层单元
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)   # 优化器只看到本卡的那一份参数
# 训练循环和单卡完全一样：loss.backward(); opt.step()
```

DeepSpeed 的 ZeRO 和 PyTorch FSDP 是两套主流实现，原理相同，前者配置文件驱动、功能多（offload 等），后者和 PyTorch 原生集成。

## 7. 张量并行

### 7.1 为什么要切到层内部

ZeRO-3 把参数切开存放，但每一层计算时仍然要把这一层的完整参数和完整激活值放在一张卡上。如果单个矩阵乘法的激活值太大，或者希望多张卡一起加快同一个样本的计算，就要把一层的计算本身切开，这就是**张量并行**（tensor parallelism，TP）。

### 7.2 MLP：先按列切，再按行切

Transformer 的 MLP 是 $$Y = \mathrm{GeLU}(XA)\,B$$，$$A \in \mathbb{R}^{h \times 4h}$$，$$B \in \mathbb{R}^{4h \times h}$$。Megatron [[3]](#ref-3) 的切法：

<figure class="ddpm-fig">
<svg viewBox="0 0 760 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Megatron MLP 张量并行：A 按列切、B 按行切，每张卡算 GeLU(X A_i) B_i，最后 all-reduce 求和">
  <defs><marker id="tp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="20" y="85" width="60" height="60" rx="6" fill="#f2f4f7" stroke="#98a2b3"/><text x="50" y="120" text-anchor="middle">X</text>
  <text x="50" y="162" text-anchor="middle" class="sm">每张卡都有</text>
  <line x1="80" y1="105" x2="130" y2="60" stroke="#667085" marker-end="url(#tp)"/>
  <line x1="80" y1="125" x2="130" y2="170" stroke="#667085" marker-end="url(#tp)"/>
  <text x="104" y="118" text-anchor="middle" class="mono">f</text>
  <g transform="translate(134,30)">
    <rect x="0" y="0" width="120" height="56" rx="6" fill="#e6eef8" stroke="#2b6cb0"/><text x="60" y="24" text-anchor="middle">X A₁</text><text x="60" y="42" text-anchor="middle" class="sm">A 的左半列</text>
    <line x1="120" y1="28" x2="150" y2="28" stroke="#667085" marker-end="url(#tp)"/>
    <rect x="154" y="0" width="90" height="56" rx="6" fill="#e6eef8" stroke="#2b6cb0"/><text x="199" y="33" text-anchor="middle">GeLU</text>
    <line x1="244" y1="28" x2="274" y2="28" stroke="#667085" marker-end="url(#tp)"/>
    <rect x="278" y="0" width="120" height="56" rx="6" fill="#e6eef8" stroke="#2b6cb0"/><text x="338" y="24" text-anchor="middle">· B₁</text><text x="338" y="42" text-anchor="middle" class="sm">B 的上半行</text>
  </g>
  <g transform="translate(134,140)">
    <rect x="0" y="0" width="120" height="56" rx="6" fill="#fde7d0" stroke="#d9822b"/><text x="60" y="24" text-anchor="middle">X A₂</text><text x="60" y="42" text-anchor="middle" class="sm">A 的右半列</text>
    <line x1="120" y1="28" x2="150" y2="28" stroke="#667085" marker-end="url(#tp)"/>
    <rect x="154" y="0" width="90" height="56" rx="6" fill="#fde7d0" stroke="#d9822b"/><text x="199" y="33" text-anchor="middle">GeLU</text>
    <line x1="244" y1="28" x2="274" y2="28" stroke="#667085" marker-end="url(#tp)"/>
    <rect x="278" y="0" width="120" height="56" rx="6" fill="#fde7d0" stroke="#d9822b"/><text x="338" y="24" text-anchor="middle">· B₂</text><text x="338" y="42" text-anchor="middle" class="sm">B 的下半行</text>
  </g>
  <line x1="532" y1="58" x2="590" y2="105" stroke="#667085" marker-end="url(#tp)"/>
  <line x1="532" y1="168" x2="590" y2="125" stroke="#667085" marker-end="url(#tp)"/>
  <rect x="594" y="88" width="80" height="50" rx="6" fill="#f2f4f7" stroke="#98a2b3"/><text x="634" y="110" text-anchor="middle">all-reduce</text><text x="634" y="127" text-anchor="middle" class="mono">g：求和</text>
  <line x1="674" y1="113" x2="704" y2="113" stroke="#667085" marker-end="url(#tp)"/><text x="728" y="118" text-anchor="middle">Y</text>
  <text x="380" y="222" text-anchor="middle" class="sm">GPU 0（蓝）和 GPU 1（橙）。GeLU 是逐元素的，两张卡之间不用通信；整个 MLP 只在最后 all-reduce 一次</text>
</svg>
<figcaption>MLP 的张量并行（t = 2）。前向：f 是恒等，g 是 all-reduce；反向正好相反：f 是 all-reduce，g 是恒等。</figcaption>
</figure>

1. **第一个矩阵 $$A$$ 按列切**：$$A = [A_1, A_2]$$。每张卡算 $$XA_i$$，得到隐藏单元的一部分。GeLU 是逐元素的，可以各自算，**不需要通信**。（如果按行切 $$A$$，每张卡得到的是部分和，必须先求和才能做 GeLU，多一次通信。）
2. **第二个矩阵 $$B$$ 按行切**：$$B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$$。每张卡算 $$\mathrm{GeLU}(XA_i) B_i$$，得到输出的一个**部分和**。
3. **一次 all-reduce** 把部分和加起来，利用分块矩阵乘法恒等式还原完整输出：

<span id="eq-6"></span>

$$
\begin{aligned}
Y
&= \mathrm{GeLU}\!\big(X [A_1, \dots, A_t]\big)
\begin{bmatrix} B_1 \\ \vdots \\ B_t \end{bmatrix} \\
&= \big[\mathrm{GeLU}(X A_1), \dots, \mathrm{GeLU}(X A_t)\big]
\begin{bmatrix} B_1 \\ \vdots \\ B_t \end{bmatrix}
= \sum_{i=1}^{t} \mathrm{GeLU}(X A_i)\,B_i.
\end{aligned}
\tag{6}
$$

可以直接验证这个等式（`tp_check.py`，单进程模拟 4 路张量并行）：

```python
import torch, torch.nn.functional as F
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
b, s, h, t = 2, 5, 16, 4
x = torch.randn(b, s, h)
A, B = torch.randn(h, 4 * h), torch.randn(4 * h, h)
y_full = F.gelu(x @ A) @ B

A_shards = A.chunk(t, dim=1)                 # 按列切：每份 (h, 4h/t)
B_shards = B.chunk(t, dim=0)                 # 按行切：每份 (4h/t, h)
y_tp = sum(F.gelu(x @ A_i) @ B_i for A_i, B_i in zip(A_shards, B_shards))  # sum = all-reduce
print((y_tp - y_full).abs().max().item())    # 2.8e-14
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–6 行**：设为 `float64` 避免低精度舍入干扰数值检验，构造输入 `x`（形状 $$(b, s, h)$$）以及标准两层 MLP 的升维矩阵 `A`（$$(h, 4h)$$）和降维矩阵 `B`（$$(4h, h)$$），先算出单卡基线输出 `y_full`。
- **第 8–9 行**：`A.chunk(t, dim=1)` 沿输出维度把 `A` 按**列**均匀切成 `t` 份，每张卡只存 `(h, 4h/t)`；`B.chunk(t, dim=0)` 沿输入维度把 `B` 按**行**均匀切成 `t` 份，每张卡只存 `(4h/t, h)`，两者在中间维度 `4h/t` 上天然对齐。
- **第 10 行**：第 $$i$$ 张卡用本地分片独立计算 `F.gelu(x @ A_i) @ B_i`，中间 `GeLU` 逐元素执行无需跨卡通信；外层的 `sum(...)` 对应 [式 (6)](#eq-6) 中唯一的一次跨卡 `all-reduce` 求和。
- **第 11 行**：检验张量并行结果与单卡基线的最大绝对误差 $$\max \lvert y_{\text{tp}} - y_{\text{full}} \rvert$$，约为 $$2.8 \times 10^{-14}$$（纯双精度浮点舍入误差），证明切分在数学上严格等价。

</details>

### 7.3 注意力：按头切

多头注意力（见[Transformer 篇第 3.5 节](/deep-learning/transformer-study/#35-多头注意力)）天然可以按头切：$$a$$ 个头分到 $$t$$ 张卡上，每张卡负责 $$a/t$$ 个头。$$W_Q$$、$$W_K$$、$$W_V$$ 按列切（每张卡得到自己那些头的 Q、K、V），各卡独立算注意力；输出投影 $$W_O$$ 按行切，最后一次 all-reduce。结构和 MLP 完全一样。

所以一个 Transformer 层在前向时有 **2 次 all-reduce**（注意力后、MLP 后），反向时也是 2 次，每次的数据量是 $$b \cdot s \cdot h$$ 个激活值。和数据并行每步只同步一次梯度不同，张量并行的通信**每一层都有，并且在计算的关键路径上**：下一步计算要用到这次 all-reduce 的结果。要让它和计算重叠，需要专门的实现（例如把矩阵乘法切成小块，一边算一边通信），普通的实现里这部分时间直接加在每层的计算上。所以张量并行几乎只在节点内（NVLink）使用，路数通常不超过 8。

### 7.4 张量并行的效果

- **显存**：每张卡上的参数、梯度、优化器状态都变成 $$1/t$$；层内部的大部分激活值（注意力分数、MLP 中间结果）也变成 $$1/t$$，但 LayerNorm、dropout 处的激活值没有切（[第 8.4 节](#84-序列并行和上下文并行)的序列并行解决这部分）。
- **计算**：每张卡的矩阵乘法变小。$$t$$ 太大时矩阵太小，GPU 利用率下降。
- Megatron-LM 用 8 路张量并行加数据并行，在 512 张 V100 上训练 83 亿参数的 GPT-2，扩展效率 76% [[3]](#ref-3)。

## 8. 流水线并行

### 8.1 按层切开

把 $$L$$ 层分成 $$p$$ 段，每段（一个**阶段**，stage）放在一张卡上：GPU 0 放前 $$L/p$$ 层，GPU 1 放接下来的 $$L/p$$ 层……前向时激活值从 GPU 0 传到 GPU 1，反向时梯度反方向传回来。只有相邻阶段之间点对点地传一个激活张量（$$b \cdot s \cdot h$$），通信量远小于张量并行，适合跨节点。

问题是：**朴素的做法里，同一时刻只有一张卡在工作。** GPU 1 要等 GPU 0 算完前向才能开始，GPU 0 要等所有后面的阶段反向回来才能算自己的反向。$$p$$ 张卡的利用率只有 $$1/p$$。

### 8.2 GPipe：切成微批次

GPipe [[5]](#ref-5) 把一个 batch 切成 $$m$$ 个**微批次**（micro-batch），像工厂流水线一样依次送进去：GPU 0 算完第 1 个微批次的前向，交给 GPU 1，自己马上开始第 2 个。所有微批次的前向做完后，再依次做反向，最后统一更新参数（梯度在微批次之间累积，和梯度累积等价）。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GPipe 和 1F1B 的流水线时间线：4 个阶段、8 个微批次，灰色为气泡">
  <text x="20" y="22">GPipe：先做完所有前向，再做所有反向</text>
  <g transform="translate(80,32)">
    <text x="-60" y="16" class="sm">GPU 0</text>
    <rect x="0" y="2" width="396" height="20" fill="#e4e7ec"/>
    <text x="-60" y="40" class="sm">GPU 1</text>
    <rect x="0" y="26" width="396" height="20" fill="#e4e7ec"/>
    <text x="-60" y="64" class="sm">GPU 2</text>
    <rect x="0" y="50" width="396" height="20" fill="#e4e7ec"/>
    <text x="-60" y="88" class="sm">GPU 3</text>
    <rect x="0" y="74" width="396" height="20" fill="#e4e7ec"/>
    <rect x="0" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="6.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="12" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="18.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="24" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="30.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="36" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="12" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="18.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="24" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="30.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="36" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="48" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="54.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="24" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="30.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="36" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="48" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="54.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="60" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="66.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="36" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="48" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="54.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="60" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="66.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="72" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="78.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="48" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="54.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="60" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="66.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="72" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="78.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="84" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="90.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="60" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="66.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="72" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="78.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="84" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="90.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="96" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="102.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="72" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="78.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="84" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="90.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="96" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="102.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="108" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="114.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="84" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="90.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="96" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="102.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="108" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="114.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="120" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="126.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="132" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="144.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="156" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="168.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="156" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="168.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="180" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="192.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="180" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="192.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="180" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="192.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="204" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="216.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="204" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="216.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="204" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="216.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="204" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="216.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="228" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="240.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="228" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="240.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="228" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="240.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="228" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="240.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="252" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="264.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="252" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="264.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="252" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="264.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="252" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="264.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="276" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="288.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="276" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="288.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="276" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="288.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="276" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="288.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="300" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="312.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="300" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="312.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="300" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="312.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="300" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="312.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="324" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="336.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="324" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="336.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="324" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="336.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="348" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="360.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="348" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="360.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="372" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="384.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <text x="406" y="40" class="sm">总时间 33 个单位</text>
    <text x="406" y="58" class="sm">GPU 0 最多同时保存</text><text x="406" y="74" class="sm">8 个微批次的激活值</text>
  </g>
  <text x="20" y="172">1F1B：填满流水线后，一个前向、一个反向交替</text>
  <g transform="translate(80,182)">
    <text x="-60" y="16" class="sm">GPU 0</text>
    <rect x="0" y="2" width="396" height="20" fill="#e4e7ec"/>
    <text x="-60" y="40" class="sm">GPU 1</text>
    <rect x="0" y="26" width="396" height="20" fill="#e4e7ec"/>
    <text x="-60" y="64" class="sm">GPU 2</text>
    <rect x="0" y="50" width="396" height="20" fill="#e4e7ec"/>
    <text x="-60" y="88" class="sm">GPU 3</text>
    <rect x="0" y="74" width="396" height="20" fill="#e4e7ec"/>
    <rect x="0" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="6.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="12" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="18.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="24" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="30.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="36" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="12" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="18.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="24" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="30.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="36" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="48" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="60.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="24" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="30.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="36" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="72" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="84.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="72" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="78.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="36" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="42.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="96" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="108.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="96" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="102.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="84" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="96.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="120" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="132.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">1</text>
    <rect x="120" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="126.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="108" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="120.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="108" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="114.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="144" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="150.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="132" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="144.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="132" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="138.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="120" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="132.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="156" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="168.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">2</text>
    <rect x="156" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="162.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="144" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="156.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="144" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="150.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="180" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="186.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="168" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="180.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="168" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="174.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="156" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="168.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="192" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="204.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">3</text>
    <rect x="192" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="198.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="180" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="192.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="180" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="186.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="216" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="222.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="204" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="216.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="204" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="210.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="192" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="204.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="228" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="240.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">4</text>
    <rect x="228" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="234.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="216" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="228.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="216" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="222.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="252" y="2" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="258.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="240" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="252.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="240" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="246.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="228" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="240.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="264" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="276.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">5</text>
    <rect x="264" y="26" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="270.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="252" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="264.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="252" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="258.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="276" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="288.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="276" y="50" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="282.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="264" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="276.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="300" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="312.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">6</text>
    <rect x="288" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="300.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="288" y="74" width="12" height="20" fill="#2b6cb0" stroke="#fff"/><text x="294.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="312" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="324.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="300" y="74" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="312.0" y="88" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="336" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="348.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">7</text>
    <rect x="324" y="50" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="336.0" y="64" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="348" y="26" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="360.0" y="40" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <rect x="372" y="2" width="24" height="20" fill="#d9822b" stroke="#fff"/><text x="384.0" y="16" text-anchor="middle" class="mono" style="fill:#fff">8</text>
    <text x="406" y="40" class="sm">总时间 33 个单位</text>
    <text x="406" y="58" class="sm">GPU 0 最多同时保存</text><text x="406" y="74" class="sm">4 个微批次的激活值</text>
  </g>
  <g transform="translate(80,292)"><rect x="0" y="-10" width="14" height="12" fill="#2b6cb0"/><text x="20" y="0" class="sm">前向（1 个单位）</text><rect x="130" y="-10" width="14" height="12" fill="#d9822b"/><text x="150" y="0" class="sm">反向（2 个单位）</text><rect x="270" y="-10" width="14" height="12" fill="#e4e7ec"/><text x="290" y="0" class="sm">气泡（空闲）</text><text x="380" y="0" class="sm">方块里的数字是微批次编号</text></g>
</svg>
<figcaption>p = 4 个阶段、m = 8 个微批次，按前向 1 个单位、反向 2 个单位模拟得到的调度。两种调度总时间相同（33 个单位，其中每张卡空闲 9 个单位），1F1B 每张卡同时保存的激活值更少。</figcaption>
</figure>

图中灰色的部分就是**气泡**（bubble）：流水线刚开始填充和最后排空时，有的卡没事做。设一个微批次在一个阶段上的前向加反向时间为 $$t_{\text{mb}} = t_F + t_B$$，气泡时间约为 $$(p-1)\,t_{\text{mb}}$$，有效计算时间为 $$m\,t_{\text{mb}}$$，总步长为 $$(p-1+m)\,t_{\text{mb}}$$，所以气泡率（气泡占总时间的比例）以及气泡与有效计算之比 [[4]](#ref-4)[[5]](#ref-5) 分别为

<span id="eq-7"></span>

$$
\begin{aligned}
t_{\text{bubble}} &= (p - 1)\,t_{\text{mb}}, \qquad t_{\text{ideal}} = m\,t_{\text{mb}}, \qquad t_{\text{total}} = (p - 1 + m)\,t_{\text{mb}}, \\
\text{气泡率} &= \frac{t_{\text{bubble}}}{t_{\text{total}}} = \frac{p - 1}{p - 1 + m}, \qquad
\frac{t_{\text{bubble}}}{t_{\text{ideal}}} = \frac{p - 1}{m}.
\end{aligned}
\tag{7}
$$

要让气泡小，微批次数 $$m$$ 要远大于阶段数 $$p$$（例如 $$m \ge 4p$$）。但 $$m$$ 大意味着全局 batch 大，或者每个微批次很小（GPU 利用率低），这是流水线并行的基本矛盾。

### 8.3 1F1B 和交错式调度

GPipe 要先做完所有 $$m$$ 个微批次的前向，每张卡要同时保存 $$m$$ 份激活值。**1F1B**（one forward one backward，PipeDream-Flush）调整了顺序：每张卡先做几个前向把流水线填满，之后一个前向、一个反向交替进行，一个微批次的反向做完，它的激活值就可以释放。这样每张卡最多同时保存 $$p$$ 份激活值，和 $$m$$ 无关。气泡大小不变。

**交错式 1F1B**（interleaved）[[4]](#ref-4)：每张卡不是负责连续的一段层，而是负责 $$v$$ 段不连续的层（例如 GPU 0 负责第 1–2 层和第 9–10 层）。每段变小，流水线填充得更快，气泡与有效计算之比降到 $$\frac{p-1}{m \cdot v}$$，代价是通信次数变为 $$v$$ 倍。

<details class="callout" markdown="1">
<summary markdown="span">深入一问：为什么 1F1B 与 GPipe 的气泡率完全相同，却能把峰值激活显存从 $$O(m)$$ 降到 $$O(p)$$？</summary>

1. **为什么气泡率完全相同**：设单阶段单微批次的前向、反向耗时分别为 $$t_F$$ 和 $$t_B$$。无论采用 GPipe 还是 1F1B，微批次 1 都必须串行穿过全部 $$p$$ 个阶段的前向再折返穿过全部 $$p$$ 个阶段的反向，而且每张卡都要完成全部 $$m$$ 个微批次的前向和反向（有效计算 $$m(t_F + t_B)$$）。在无通信阻塞的理想调度下，两种方式从 GPU 0 启动第 1 个前向到完成第 $$m$$ 个反向的总时长同为 $$(p - 1 + m)(t_F + t_B)$$（如上图 $$p=4, m=8, t_F=1, t_B=2$$ 时均为 $$33$$ 个单位）。因此每张卡的空闲时间恒为 $$(p - 1)(t_F + t_B)$$，气泡率严格相同，均为 [式 (7)](#eq-7) 中的 $$\frac{p-1}{p-1+m}$$。
2. **为什么激活显存从 $$O(m)$$ 降到 $$O(p)$$**：一个微批次的激活值从该阶段完成它的前向时分配，直到完成它的反向后才能释放，因此峰值激活显存正比于**同时“在途”（in-flight）的微批次数**。
   - **GPipe**：GPU 0 必须先做完所有 $$m$$ 个前向，才开始收第 1 个微批次的反向，所以同时在途的微批次高达 $$m$$ 个，峰值激活显存为 $$O(m)$$；想靠增大 $$m$$ 压低气泡率时，显存会随之线性暴涨。
   - **1F1B**：第 $$i$$ 个阶段（$$i \in \{0, \dots, p-1\}$$）在预热阶段只发射 $$p - i$$ 个前向，随后进入稳态——每完成 1 个反向立刻释放 1 份激活值，再紧接着做 1 个前向分配 1 份新激活值，在途微批次数被严格封顶在 $$p - i \le p$$（例如上图中 GPU 0 最多只同时保存 $$4$$ 份，而不是 $$8$$ 份），峰值激活显存为 $$O(p)$$，**与 $$m$$ 无关**。
3. **工程意义**：1F1B 解耦了“压低气泡率”（需要 $$m \gg p$$）与“激活显存”（只依赖 $$p$$）之间的直接冲突，使得大 $$m$$ 调度成为可能。

</details>

> **易错点：流水线并行要求各阶段的计算量均衡。** 流水线的速度由最慢的阶段决定。第一阶段有 embedding，最后一阶段有输出层和损失（词表很大时这部分很重），按层数平均分往往不均衡，实际中常给首尾阶段少分几层。

### 8.4 序列并行和上下文并行

**序列并行**（sequence parallelism）[[7]](#ref-7)：张量并行只切了注意力和 MLP 内部，LayerNorm 和 dropout 处的激活值（每层约 $$10\,sbh$$ 字节）仍然在每张卡上完整保存。这些运算对每个 token 独立，可以沿序列维度切开。Megatron 把张量并行的 all-reduce 拆成 reduce-scatter（之后进入按序列切分的 LayerNorm / dropout 区域）和 all-gather（之后进入张量并行区域），通信量不变，激活值全部变成 $$1/t$$。

**上下文并行**（context parallelism，Ring Attention 等）：序列长到几十万 token 时，连注意力本身都放不下。把序列切成 $$c$$ 段分到 $$c$$ 张卡上，每张卡算自己那段 query 的注意力，K、V 分块在卡之间环形传递，配合 FlashAttention 的分块计算，最后得到和完整注意力一样的结果。

**专家并行**（expert parallelism）：MoE 模型（见 [MoE 篇](/deep-learning/moe/)及[第 8.1 节](/deep-learning/moe/#81-专家并行和-all-to-all)）有很多个“专家”MLP，每个 token 只用其中几个。把不同的专家放在不同的卡上，token 通过 all-to-all 发到它要用的专家所在的卡，算完再发回来。

## 9. 组合起来：3D 并行

### 9.1 怎样组合

真正训练大模型时，几种并行同时使用。$$N = d \cdot t \cdot p$$ 张卡排成一个三维网格：

- **张量并行 $$t$$**：放在**节点内**（通常 $$t = 8$$，正好一台服务器），因为它通信最多；
- **流水线并行 $$p$$**：跨节点，只在相邻阶段点对点通信；
- **数据并行 $$d$$**：最外层，跨节点，每步一次梯度 all-reduce，可以和反向重叠（通常配合 ZeRO-1 切优化器状态）。

Narayanan 等人 [[4]](#ref-4) 用这种组合在 3072 张 A100 上训练了 1 万亿参数的 GPT，达到每卡峰值算力的 52%。Llama 3 405B 在 16384 张 H100 上训练，用的是张量并行 8 × 流水线并行 16 × 数据并行 128（另有上下文并行用于长序列阶段），BF16 下 MFU 约 38%–43%。

### 9.2 怎样选配置：经验规则

| 情况 | 做法 |
|---|---|
| 模型能放进一张卡 | 只用 DDP；显存紧张时加混合精度、激活重计算 |
| 模型状态放不下，但单层能放下 | FSDP / ZeRO（先试 ZeRO-2，不够再 ZeRO-3） |
| 一台 8 卡服务器内，模型很大 | 张量并行 $$t \le 8$$，再加 FSDP 或数据并行 |
| 多台服务器，模型非常大 | 节点内张量并行，节点间流水线并行，最外层数据并行 |
| 序列很长（数万 token 以上） | 加序列并行、上下文并行 |
| MoE 模型 | 加专家并行 |

Narayanan 等人总结的原则 [[4]](#ref-4)：张量并行用到一台服务器的 GPU 数为止；模型再放不下时用流水线并行；剩下的 GPU 全部用于数据并行。每卡的 micro-batch 要在“GPU 利用率”和“流水线气泡”之间权衡。

## 10. 工程考量

### 10.1 MFU：训练得有多快

**MFU**（Model FLOPs Utilization）衡量 GPU 的算力用上了多少：

<span id="eq-8"></span>

$$
\text{MFU} = \frac{\text{每秒处理的 token 数} \times 6\Psi}{N \times \text{每卡峰值 FLOPS}}
\tag{8}
$$

分子是“模型理论上需要的计算量”（激活重计算多做的那部分不算），分母是硬件的峰值。大模型训练的 MFU 一般在 35%–55% 之间（PaLM 约 46%，Llama 3 约 40%）。

用它可以在训练前估算时间和成本：总计算量 $$6\Psi D$$ 除以（GPU 数 × 峰值 × 预期 MFU）。这正是背景一节估算“7B 模型、2T token、1024 张 A100 约 8 天”的方法。MFU 明显偏低时，常见原因是：通信没有和计算重叠、流水线气泡大、数据加载跟不上、micro-batch 太小、用了太多 Python 层面的小操作。

### 10.2 数据加载

GPU 每秒处理的数据量很大，数据准备一旦跟不上，GPU 就会空等：

- 大规模训练通常**提前做好分词**，把 token 存成二进制文件，训练时用内存映射直接读取（示例见 [GPT-2 从零实现第 8.3 节](/deep-learning/gpt2-from-scratch/#83-存成-token-文件)）；
- 图像、视频数据用 WebDataset 等格式打包成大文件，顺序读取，避免海量小文件；
- `DataLoader` 用多个 worker 预取，`pin_memory=True` 加快 CPU 到 GPU 的拷贝；
- 多卡时每个 rank 读不同的数据（`DistributedSampler` 或按 rank 分片），并记录读到的位置，以便断点续训时数据不重复、不遗漏。

### 10.3 Checkpoint 和容错

训练几周、用几千张卡时，**硬件故障是常态**。Llama 3 405B 的 54 天训练中，共有 466 次作业中断，其中 419 次是意外中断，约 78% 来自确认的硬件问题，GPU 故障是最主要的原因。所以：

- **定期保存 checkpoint**：包括模型参数、优化器状态、学习率调度器、随机数状态、数据读取位置。只保存参数是不能无缝续训的。
- **分布式 checkpoint**：用了 ZeRO / FSDP / 张量并行时，每个 rank 只保存自己那一份（PyTorch 的 `torch.distributed.checkpoint`），避免把所有参数先收集到一张卡上；加载时还可以换成另一种并行配置。
- **异步保存**：先把状态拷到 CPU 内存，再在后台写盘，训练不用停下来等。
- **自动重启**：作业失败后自动从最新的 checkpoint 恢复，并把故障节点换掉。

### 10.4 调试多卡训练

- **hang（卡住不动）**：最常见的原因是各个 rank 执行的集合通信不一致，比如某个 rank 进了一个 `if` 分支多做了一次 all-reduce，其他 rank 永远等不到。设置 `NCCL_DEBUG=INFO`、`TORCH_DISTRIBUTED_DEBUG=DETAIL` 可以看到卡在哪里。
- **只在 rank 0 打印和保存**，但不要只在 rank 0 调用集合通信。
- **随机种子**：模型初始化在所有 rank 上要一致（DDP 会从 rank 0 广播，但自己写的初始化逻辑要注意）；dropout、数据增强在各 rank 上应该不同。
- **loss spike（损失突然飙升）**：大模型训练中常见，常用的应对是梯度裁剪（见[神经网络基础第 2.3.3 节](/deep-learning/nn-basics/#233-梯度消失与爆炸)与 [GPT-2 从零实现第 9.1 节](/deep-learning/gpt2-from-scratch/#91-训练配方)）、跳过异常 batch、从之前的 checkpoint 回退并跳过这段数据，以及降低学习率。

### 10.5 常用工具

| 工具 | 特点 |
|---|---|
| PyTorch DDP / FSDP | 原生支持，最基础，适合从这里开始 |
| DeepSpeed | 微软。ZeRO 1/2/3、offload、流水线并行，配置文件驱动 |
| Megatron-LM / Megatron Core | NVIDIA。张量、流水线、序列、上下文、专家并行最完整，LLM 预训练的主流选择 |
| PyTorch TorchTitan | PyTorch 官方的大模型训练参考实现，FSDP2 + 张量并行 + 流水线并行 |
| Hugging Face Accelerate | 在 DDP / FSDP / DeepSpeed 之上的一层简单封装，改几行代码就能多卡 |
| JAX / pjit | Google 系。用“分片标注”描述张量怎样分布，编译器自动插入通信 |

## 11. 总结

| 方法 | 切分对象 | 每卡模型状态 | 激活值 | 通信 | 典型用法 |
|---|---|---|---|---|---|
| DDP | 数据 | $$16\Psi$$ | 不变 | 每步一次梯度 all-reduce，可与反向重叠 | 模型放得下时的首选 |
| ZeRO-1 / 2 | 数据 + 优化器状态 / 梯度 | $$4\Psi + 12\Psi/N$$ / $$2\Psi + 14\Psi/N$$ | 不变 | 与 DDP 相同 | 几乎“免费”省显存 |
| ZeRO-3 / FSDP | 数据 + 全部模型状态 | $$16\Psi/N$$ | 不变 | DDP 的 1.5 倍 | 中等规模模型、卡数不多 |
| 张量并行 | 层内矩阵 | $$16\Psi/t$$ | 大部分 $$1/t$$ | 每层 4 次 all-reduce，在关键路径上，难以重叠 | 节点内，$$t \le 8$$ |
| 流水线并行 | 层 | $$16\Psi/p$$ | 每卡 $$p$$ 份微批次（1F1B） | 相邻阶段点对点 | 跨节点；需要 $$m \gg p$$ |
| 序列 / 上下文并行 | 序列 | 不变 | $$1/t$$ 或 $$1/c$$ | reduce-scatter / all-gather，或环形传 K、V | 长序列 |

## 12. 自检

1. 用 Adam 和混合精度训练时，为什么每个参数要 16 字节？其中哪部分最大？
2. 显存不够时把 batch 减到 1 还是放不下，应该怎么办？
3. 为什么 bf16 训练不需要 loss scaling，fp16 需要？
4. DDP 训练为什么和单卡用全局 batch 训练在数学上等价？什么情况下不等价？
5. Ring all-reduce 中每张卡发送的数据量是多少？为什么说它能扩展到很多卡？
6. ZeRO-1、ZeRO-2 和 DDP 的通信量为什么一样？
7. 张量并行切 MLP 时，为什么第一个矩阵按列切、第二个按行切？
8. 为什么张量并行一般只在节点内用，数据并行和流水线并行可以跨节点？
9. 流水线并行的气泡比例是多少？怎样减小？1F1B 改进的是什么？
10. 如何估算训练一个模型需要多少 GPU 天？

<details markdown="1">
<summary>参考答案</summary>

1. bf16 参数 2 字节、bf16 梯度 2 字节、fp32 主权重 4 字节、Adam 的 $$m$$ 和 $$v$$ 各 4 字节。优化器相关的 12 字节最大，占四分之三。
2. 说明模型状态本身放不下，减小 batch 只能减少激活值。应该用 ZeRO / FSDP 把模型状态切到多张卡上，或者用张量 / 流水线并行切模型；只有一张卡时可以试 offload。
3. fp16 只有 5 位指数，最小正数约 $$6 \times 10^{-8}$$，小梯度会下溢成 0，所以要把损失放大。bf16 有 8 位指数，范围和 fp32 一样，不会下溢。
4. 损失是 batch 上的平均，梯度是线性的，各卡梯度的平均就等于全局 batch 的梯度；初始参数相同、每步梯度相同，参数始终一致。BatchNorm 例外，它的统计量只在每张卡的小 batch 上算。
5. $$2\frac{N-1}{N}M$$，几乎和卡数无关；所有卡同时收发、所有链路都被用上，不存在一个中心节点的瓶颈。
6. DDP 的 all-reduce 等于 reduce-scatter 加 all-gather。ZeRO-1 和 ZeRO-2 都对梯度做 reduce-scatter（每卡只更新自己那段参数，只要那段梯度的和），更新后对参数做 all-gather，加起来和一次 all-reduce 一样。两者的区别只在显存：ZeRO-2 不在本卡保留其他段的梯度。
7. 第一个按列切，每张卡得到一部分隐藏单元的完整值，GeLU 逐元素计算不需要通信；第二个按行切，正好接上这部分隐藏单元，得到输出的部分和，最后只需一次 all-reduce。反过来切的话，GeLU 之前就要通信。
8. 张量并行每层都有 all-reduce，而且在计算的关键路径上，普通实现里不能和计算重叠，需要 NVLink 这样的高带宽；节点间带宽低一个数量级。数据并行每步只通信一次且可与反向重叠，流水线并行只在相邻阶段传一个激活张量。
9. 气泡时间与有效计算时间之比约为 $$(p-1)/m$$，增大微批次数 $$m$$ 或用交错式调度（变成 $$(p-1)/(mv)$$）可以减小。1F1B 不改变气泡大小，改进的是激活值显存：每卡最多保存 $$p$$ 份而不是 $$m$$ 份。
10. 总计算量约 $$6\Psi D$$；除以 GPU 数 × 每卡峰值 FLOPS × 预期 MFU（通常 35%–55%）。例如 7B 模型、2T token、A100 峰值 312 TFLOPS、MFU 40%，1024 张卡约 7.6 天。

</details>

## 13. 要点回顾

- **多卡训练解决两个问题**：模型放不下（显存），以及算得太慢（时间）。训练计算量约为 $$6\Psi D$$（$$\Psi$$ 是参数量）。
- **显存账本**：模型状态每个参数 16 字节（Adam + 混合精度），优化器相关占四分之三；激活值和 batch、序列长度成正比，注意力分数随序列长度平方增长。
- **单卡优化**：bf16 混合精度（保留 fp32 主权重）、梯度累积、激活重计算（计算量约 +33%）。
- **通信**：all-reduce = reduce-scatter + all-gather；ring all-reduce 每卡发送 $$2\frac{N-1}{N}M$$；节点内 NVLink 比节点间网络快约一个数量级。
- **DDP** 是最经典的方式：每卡完整模型、不同数据，反向时分桶 all-reduce 梯度并与计算重叠，数学上等价于大 batch。记住 `DistributedSampler`、`set_epoch`、rank 0 保存、`no_sync`。
- **ZeRO / FSDP** 去掉数据并行的冗余：依次切优化器状态、梯度、参数，ZeRO-1/2 的通信量和 DDP 相同，ZeRO-3 是 1.5 倍。
- **张量并行**：MLP 先按列切再按行切，注意力按头切，每层前向 2 次 all-reduce，放在节点内。
- **流水线并行**：按层切，微批次减少气泡，气泡比例 $$(p-1)/m$$；1F1B 降低激活值显存。
- **3D 并行**：节点内张量并行、节点间流水线并行、最外层数据并行；长序列加序列 / 上下文并行，MoE 加专家并行。
- **工程**：用 MFU 估算时间和成本；数据加载要跟上；checkpoint 要包含优化器和数据位置；大规模训练中硬件故障是常态，要能自动恢复。
- **易错点**：ZeRO 不减少激活值；梯度累积时用 `no_sync`；`batch_size` 是每张卡的 batch；BatchNorm 在 DDP 下不等价；本文的 $$N$$ 是 GPU 数，参数量是 $$\Psi$$。
