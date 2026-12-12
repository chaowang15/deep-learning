---
date: 2026-11-28 11:18:00 -0800
updated: 2026-12-12 12:30:00 -0800
tags: [Neural Networks]
keywords: >-
  neural network basics, NumPy from scratch, MLP, activation functions, ReLU, GELU, SiLU, GLU, softmax, cross entropy, BCE, one-hot, label smoothing, backpropagation, autograd, micrograd, gradient check, initialization, Xavier, Kaiming, SGD, momentum, Adam, AdamW, warmup, cosine schedule, EMA, learning rate range test, initial loss check, update to data ratio, dead neurons, causal convolution, bigram, nn-zero-to-hero, overfitting, regularization, L2 regularization, L1 regularization, dropout, weight decay, convolution, im2col, pooling, receptive field, transposed convolution, checkerboard artifacts, ResNet, residual connection, BatchNorm, LayerNorm, GroupNorm, RMSNorm, adaptive normalization, AutoEncoder, PCA, U-Net, embedding, RNN, PyTorch training loop.
summary: >-
  面向刚入门机器学习的读者，整理后续 Transformer、扩散模型各篇用到的神经网络基础：MLP 和激活函数、softmax 与交叉熵、手写反向传播和一个最小的 autograd、初始化、SGD 到 AdamW 和学习率调度、EMA、过拟合与正则化（L2、dropout）、卷积与转置卷积、残差连接、BatchNorm / LayerNorm / GroupNorm / RMSNorm、AutoEncoder 与 U-Net、Embedding 与 RNN，最后给出训练循环。正文分为五章：背景与符号、模型与梯度、让训练稳定、常用结构、训练循环。每个公式都解释了各个符号；卷积、转置卷积、感受野、反向传播、残差、RNN 等处配有示意图；softmax、交叉熵、反向传播、优化器、卷积、训练循环等经典单元同时给出 NumPy 从零实现和 PyTorch 写法，并验证两者数值一致。
layout: note
title: "神经网络基础：组件、训练与常用结构"
description: "Neural network basics for ML beginners, used throughout the blog: MLPs, activations, losses, backprop and a minimal autograd, initialization, optimizers and schedules, overfitting and regularization, convolutions and transposed convolutions, residual connections, normalization layers, autoencoders, U-Net, embeddings and RNNs, with NumPy-from-scratch implementations next to the PyTorch versions, runnable checks and small experiments."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124;stroke:none}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 神经网络基础：组件、训练与常用结构

本文面向刚接触机器学习的读者，整理后续各篇默认读者已经掌握的神经网络知识。每一节先说明概念是什么，再给出公式并解释公式里的每个符号，最后给出代码。softmax、交叉熵、反向传播、优化器、卷积、训练循环这类经典的小单元，同一个代码块里同时给出 **NumPy 从零实现**和 **PyTorch 写法**，并验证两者的数值一致；归一化、U-Net 这类用 NumPy 写起来很长、意义不大的部分只给 PyTorch 写法。用到的数学（期望、方差、KL 散度（Kullback–Leibler divergence）、最大似然等）见 [数学基础](/deep-learning/math-foundation/)。

## 参考资料

本文主要参考 Goodfellow 等人的教材 [1] 第 6–9 章和《动手学深度学习》[2]，各个具体方法参考对应的原论文。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 教材**：Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 6–9. MIT Press, 2016. [deeplearningbook.org](https://www.deeplearningbook.org/)。前馈网络、正则化、优化、卷积网络的系统讲解。
- <a id="ref-2"></a>**[2] 带代码的教材**：Zhang, Lipton, Li, Smola. *Dive into Deep Learning*. [zh.d2l.ai](https://zh.d2l.ai/)。每个概念都有 PyTorch 实现，中文版完整。
- <a id="ref-3"></a>**[3] 初始化**：Glorot, Bengio. *Understanding the difficulty of training deep feedforward neural networks*. AISTATS 2010；He, Zhang, Ren, Sun. *Delving Deep into Rectifiers*. ICCV 2015. [arxiv.org/abs/1502.01852](https://arxiv.org/abs/1502.01852)。Xavier 和 Kaiming 初始化的出处。
- <a id="ref-4"></a>**[4] 优化器**：Kingma, Ba. *Adam: A Method for Stochastic Optimization*. ICLR 2015. [arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980)；Loshchilov, Hutter. *Decoupled Weight Decay Regularization*. ICLR 2019. [arxiv.org/abs/1711.05101](https://arxiv.org/abs/1711.05101)。Adam 和 AdamW。
- <a id="ref-5"></a>**[5] Dropout**：Srivastava et al. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 2014.
- <a id="ref-6"></a>**[6] 卷积的尺寸计算**：Dumoulin, Visin. *A guide to convolution arithmetic for deep learning*. 2016. [arxiv.org/abs/1603.07285](https://arxiv.org/abs/1603.07285)，动画见 [vdumoulin/conv_arithmetic](https://github.com/vdumoulin/conv_arithmetic)。卷积和转置卷积的各种 stride / padding 组合都有动画演示，强烈推荐。
- <a id="ref-7"></a>**[7] 棋盘格伪影**：Odena, Dumoulin, Olah. *Deconvolution and Checkerboard Artifacts*. Distill, 2016. [distill.pub/2016/deconv-checkerboard](https://distill.pub/2016/deconv-checkerboard/)。可交互地调 kernel 和 stride 观察伪影。
- <a id="ref-8"></a>**[8] 残差网络**：He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016. [arxiv.org/abs/1512.03385](https://arxiv.org/abs/1512.03385)。
- <a id="ref-9"></a>**[9] 归一化**：Ioffe, Szegedy. *Batch Normalization*. ICML 2015. [arxiv.org/abs/1502.03167](https://arxiv.org/abs/1502.03167)；Ba, Kiros, Hinton. *Layer Normalization*. 2016. [arxiv.org/abs/1607.06450](https://arxiv.org/abs/1607.06450)；Wu, He. *Group Normalization*. ECCV 2018. [arxiv.org/abs/1803.08494](https://arxiv.org/abs/1803.08494)；Zhang, Sennrich. *Root Mean Square Layer Normalization*. NeurIPS 2019. [arxiv.org/abs/1910.07467](https://arxiv.org/abs/1910.07467)。
- <a id="ref-10"></a>**[10] 激活函数**：Hendrycks, Gimpel. *Gaussian Error Linear Units (GELUs)*. 2016. [arxiv.org/abs/1606.08415](https://arxiv.org/abs/1606.08415)；Shazeer. *GLU Variants Improve Transformer*. 2020. [arxiv.org/abs/2002.05202](https://arxiv.org/abs/2002.05202)。
- <a id="ref-11"></a>**[11] U-Net**：Ronneberger, Fischer, Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. [arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597)。
- <a id="ref-12"></a>**[12] 课程笔记**：Stanford CS231n. [cs231n.github.io](https://cs231n.github.io/)。反向传播、卷积网络、训练技巧的讲义，例子清楚；第 5.1 节的螺旋数据集也来自这里。
- <a id="ref-13"></a>**[13] 最小的 autograd**：Karpathy. *micrograd*. [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd)。一百行左右的标量自动求导引擎，第 2.3.4 节的实现参考了它。
- <a id="ref-14"></a>**[14] 从零到英雄**：Karpathy. *Neural Networks: Zero to Hero*（课程代码 [github.com/karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)）及配套的 [karpathy/makemore](https://github.com/karpathy/makemore)。从 micrograd 到 bigram、MLP、BatchNorm、手写反向传播和 WaveNet 的系列课程；本文第 2.2.2、2.3.4、3.1.3、3.2.2、4.1.4、4.3.1、4.5.1 节的几个直觉和诊断方法参考了它。

## 0. 全文路线

正文分成五章：第 1–3 章是“一个网络怎样被训练出来”，第 4 章是搭网络用的各种结构，第 5 章把前面的内容组装成可以直接使用的训练代码。

| 章 | 节 | 内容 | 要点 | 主要用在 |
|---|---|---|---|---|
| 1. 背景与符号 | [1.1 基本概念](#11-基本概念)、[1.2 符号约定](#12-符号约定) | 模型、损失、梯度、batch 等基本概念；全文符号 | 训练的每一步都是“前向 → 损失 → 反向 → 更新” | 全文 |
| 2. 模型、损失与梯度 | [2.1 MLP 与激活函数](#21-mlp-与激活函数) | 线性层、ReLU（rectified linear unit） / GELU（Gaussian error linear unit） / SiLU（sigmoid linear unit）、门控 GLU（gated linear unit） | 没有非线性，多层等于一层 | Transformer 的前馈网络、Stable Diffusion 的 GEGLU（GELU-gated linear unit）、DiT（diffusion Transformer）的 SiLU |
| | [2.2 输出层与损失](#22-输出层与损失函数) | softmax、交叉熵、BCE（binary cross-entropy）、one-hot | 损失函数接收 logits；查表式 bigram 等价于单层网络 | 分类、[CLIP](/deep-learning/vit-clip/) 的对比损失、GAN（generative adversarial network）判别器 |
| | [2.3 反向传播](#23-反向传播与-autograd) | 计算图、手写梯度、梯度检查、最小的 autograd | 链式法则；梯度默认累加；二十行的 MLP（multilayer perceptron）就能把训练闭环跑通 | 理解所有训练代码 |
| 3. 让训练稳定有效 | [3.1 初始化](#31-参数初始化) | Xavier / Kaiming、零初始化、训练前的初始损失检查与逐层诊断 | 保持各层方差；初始损失应为 $$\ln V$$；`update/data` ≈ 1e-3 | [DiT](/deep-learning/dit/) 的 adaLN-Zero、[ControlNet](/deep-learning/controlnet/) 的零卷积、[LoRA](/deep-learning/lora/) 的 B = 0 |
| | [3.2 优化器与学习率](#32-优化器与学习率) | SGD（stochastic gradient descent）、Adam、AdamW、warmup + cosine、学习率扫描、EMA（exponential moving average） | AdamW 解耦 weight decay；用指数增长的学习率扫描定量级 | 所有训练；扩散模型用 EMA 权重采样 |
| | [3.3 正则化](#33-正则化与-train--eval-模式) | 过拟合、L2 / L1 正则、dropout、train / eval 模式 | 正则化强度在验证集上挑 | classifier-free guidance 的条件丢弃、所有推理代码 |
| 4. 常用网络结构 | [4.1 卷积](#41-卷积神经网络) | 尺寸公式、感受野、转置卷积、一维因果卷积 | 转置卷积不是逆运算，注意棋盘格；因果卷积的感受野随层数指数增长 | [VAE](/deep-learning/generative-models-1-vae/)、[GAN](/deep-learning/generative-models-2-gan/)、[DDPM](/deep-learning/ddpm-from-scratch/) 的 U-Net |
| | [4.2 残差连接](#42-残差连接) | ResBlock，为什么深层网络能训练 | 梯度有恒等通路 | 所有 U-Net 和 Transformer |
| | [4.3 归一化](#43-归一化) | BatchNorm / LayerNorm / GroupNorm / RMSNorm、条件归一化 | 区别只在统计的维度；BatchNorm 会耦合同一 batch 的样本 | U-Net 的 GroupNorm、Transformer 的 LayerNorm、DiT 的 adaLN |
| | [4.4 编码器-解码器](#44-编码器-解码器结构) | AutoEncoder、U-Net | 跨层连接保留高分辨率细节 | [VAE](/deep-learning/generative-models-1-vae/)、[LDM](/deep-learning/latent-diffusion/)、扩散模型主干 |
| | [4.5 序列与嵌入](#45-序列与嵌入) | Embedding、RNN（recurrent neural network） | 查表 = one-hot 乘矩阵 | [Transformer](/deep-learning/transformer-study/) |
| 5. 训练循环 | [5.1](#51-最小的训练循环numpy-与-pytorch-对照)–[5.3](#53-代码检查) | NumPy 与 PyTorch 的最小训练循环对照、完整的训练脚本骨架，最后是代码检查 | 前向、反向、更新、清零 | 所有实验代码 |
| [6](#6-总结)–[8](#8-要点回顾) | | 总结、自检、要点回顾 | | |

表中“主要用在”一列只是说明这些知识在本站哪里用到，其中的缩写都是后面各篇的模型或方法：[VAE](/deep-learning/generative-models-1-vae/)（variational autoencoder，变分自编码器）、[GAN](/deep-learning/generative-models-2-gan/)（generative adversarial network，生成对抗网络）、[DDPM](/deep-learning/ddpm-from-scratch/)（denoising diffusion probabilistic model，去噪扩散概率模型）、[LDM](/deep-learning/latent-diffusion/)（latent diffusion model，潜在扩散模型）、[DiT](/deep-learning/dit/)（Diffusion Transformer，用 Transformer 做主干的扩散模型）、[CLIP](/deep-learning/vit-clip/)（Contrastive Language-Image Pre-training，图文对比预训练）、[LoRA](/deep-learning/lora/)（low-rank adaptation，低秩适配），adaLN 是 adaptive LayerNorm（见[第 4.3.2 节](#432-条件归一化)）。“内容”一列的缩写在对应小节第一次出现时给出全称。

### 前置知识

- **Python 和 NumPy**：矩阵乘法 `@`、广播（形状不同的数组按规则自动扩展后逐元素运算）、按某个轴求和或取最大值（`sum(axis=...)`、`max(axis=...)`）。PyTorch 的张量（tensor）用法和 NumPy 数组几乎一样，区别是它能在 GPU（graphics processing unit，图形处理器）上运行、能自动求梯度；本文的代码会把两者放在一起对照。
- **求导和链式法则**：知道导数表示“输入变一点，输出变多少”即可。
- 用到的概率和信息论（期望、方差、KL、最大似然等）见 [数学基础](/deep-learning/math-foundation/)。

## 1. 背景与符号

本章是全文的起点：第 1.1 节说明模型、损失、梯度等基本概念，第 1.2 节统一符号。熟悉的读者可以直接跳到第 2 章。

### 1.1 基本概念

下面这些词在全文反复出现，先统一说明。

- **模型与参数。** 神经网络是一个带参数的函数 $$f_\theta(x)$$：输入 $$x$$（一张图、一段文本、一组特征），输出预测（类别的概率、一个数值等）。$$\theta$$ 是网络里所有可调的数（权重、偏置）的统称，叫作**参数**。
- **训练与损失函数。** **损失函数** $$\mathcal{L}$$ 用一个数衡量预测和真实答案（**标签**）差多远，越小越好。**训练**就是在一批带标签的数据上不断调整 $$\theta$$，让损失变小。
- **梯度。** 损失对参数的**梯度** $$\partial\mathcal{L}/\partial\theta$$ 是由损失对每个参数的偏导数组成的向量（或与参数同形状的数组），表示“每个参数增大一点，损失会怎样变化”。梯度指向损失增长最快的方向。
- **梯度下降。** 沿负梯度方向把参数挪一小步，损失就会下降；反复这样做就是**梯度下降**。每步挪多远由**学习率**控制（[第 3.2 节](#32-优化器与学习率)）。
- **batch、mini-batch 与 epoch。** 一次送进网络的一组样本叫一个 **batch**，样本个数叫 batch 大小。每步只用随机抽取的一小批数据（**mini-batch**）估计梯度，就是随机梯度下降（stochastic gradient descent，SGD）。把整个训练集完整过一遍叫一个 **epoch**。
- **超参数。** 学习率、batch 大小、层数、宽度这类由人事先设定、不由梯度下降学习的量，叫**超参数**。
- **训练集、验证集与测试集。** 数据通常分成三份：**训练集**用来更新参数；**验证集**不参与训练，用来挑选超参数、判断什么时候停止训练；**测试集**只在最后用一次，报告模型在新数据上的效果。
- **泛化与过拟合。** 模型在没见过的数据上表现好，叫**泛化**好。在训练集上很好、在新数据上明显变差，叫**过拟合**；防止过拟合的方法统称**正则化**，见[第 3.3 节](#33-正则化与-train--eval-模式)。

训练的每一步都是同一个循环：前向算出预测和损失，反向算出梯度，再用梯度更新参数。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 170" role="img" aria-label="训练一步的循环：前向、损失、反向、更新">
  <defs><marker id="nb-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="20" y="30" width="130" height="60" rx="10" fill="#f8f9fa" stroke="#98a2b3"/>
  <text x="85" y="56" text-anchor="middle">一批数据</text><text x="85" y="76" text-anchor="middle" class="sm">输入 x、标签 y</text>
  <rect x="200" y="30" width="150" height="60" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="275" y="56" text-anchor="middle">前向：网络 f_θ</text><text x="275" y="76" text-anchor="middle" class="sm">预测 ŷ = f_θ(x)</text>
  <rect x="400" y="30" width="150" height="60" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="475" y="56" text-anchor="middle">损失 L(ŷ, y)</text><text x="475" y="76" text-anchor="middle" class="sm">一个数，越小越好</text>
  <rect x="600" y="30" width="140" height="60" rx="10" fill="#fff4ec" stroke="#e0662b"/>
  <text x="670" y="56" text-anchor="middle">反向</text><text x="670" y="76" text-anchor="middle" class="sm">梯度 ∂L/∂θ</text>
  <rect x="300" y="115" width="200" height="44" rx="10" fill="#fff4ec" stroke="#e0662b"/>
  <text x="400" y="142" text-anchor="middle">更新：θ ← θ − η · ∂L/∂θ</text>
  <line x1="150" y1="60" x2="198" y2="60" stroke="#475467" marker-end="url(#nb-ar)"/>
  <line x1="350" y1="60" x2="398" y2="60" stroke="#475467" marker-end="url(#nb-ar)"/>
  <line x1="550" y1="60" x2="598" y2="60" stroke="#475467" marker-end="url(#nb-ar)"/>
  <path d="M670,90 L670,137 L502,137" fill="none" stroke="#475467" marker-end="url(#nb-ar)"/>
  <path d="M300,137 L275,137 L275,92" fill="none" stroke="#475467" marker-end="url(#nb-ar)"/>
</svg>
<figcaption>训练一步的循环。蓝色是前向，橙色是反向和更新；更新后的参数用于下一批数据。第 2.3 节讲反向，第 3.2 节讲更新，第 5 章把它们组装成完整的训练循环。</figcaption>
</figure>

本文是参考型文章，不必从头读到尾，需要哪一块就按[第 0 节](#0-全文路线)的路线查哪一节。图中的前向、损失、反向分别对应第 2.1、2.2、2.3 节，更新对应第 3.2 节；手算一步梯度下降和最小的可运行例子放在[第 2.3.1 节](#231-计算图和链式法则)末尾。

### 1.2 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$B$$ | batch 大小 | `B`、`x.shape[0]` | 标量 |
| $$x$$ | 输入，每行一个样本。$$\mathbb{R}^{B \times d_{\text{in}}}$$ 表示 $$B$$ 行 $$d_{\text{in}}$$ 列的实数矩阵 | `x` | `(B, d_in)` |
| $$d_{\text{in}}, d_{\text{out}}, d_{\text{hid}}$$ | 输入、输出、隐藏层的宽度 | `d_in`、`d_out`、`H` | 标量 |
| $$W, b$$ | 权重、偏置 | `layer.weight`、`layer.bias` | `nn.Linear`：`(d_out, d_in)`、`(d_out,)` |
| $$\theta$$ | 模型全部参数的统称 | `model.parameters()` | |
| $$C, H, W$$ | 图像的通道数、高、宽 | `x.shape` | `(B, C, H, W)` |
| $$K$$ | 类别数 | `K` | 标量 |
| $$z$$ | 一个样本或一个 batch 的 logits（第 2.2、2.3 节） | `z` | `(B, K)` |
| $$\eta$$ | 学习率 | `lr` | 标量 |
| $$\mathcal{L}$$ | 损失 | `loss` | 标量 |
| $$\partial\mathcal{L}/\partial\theta$$ | 损失对参数的梯度 | `param.grad` | 同 $$\theta$$ |
| $$A^\top$$ | 矩阵 $$A$$ 的转置（行列互换） | `A.T` | |
| $$a \odot b$$ | 逐元素相乘（两个同形状的数组对应位置相乘） | `a * b` | 同 `a` |
| $$\mathbb{1}[\cdot]$$ | 指示函数：括号里的条件成立取 1，否则取 0 | `(cond).astype(float)` | |
| $$\lVert v\rVert$$ | 向量的 L2 范数（长度）：$$\sqrt{\sum_i v_i^2}$$；$$\lVert v\rVert^2$$ 就是各分量的平方和 | `np.linalg.norm(v)` | 标量 |
| $$\leftarrow$$ | 赋值：用右边算出的值更新左边的变量 | `=` | |

公式里的 $$W$$ 都表示权重，图像宽度只出现在形状 `(B, C, H, W)` 里。正文中“式 (n)”指本文第 n 个编号公式，点击可跳转。

代码块的约定：带 NumPy 实现的代码块分成“NumPy”“PyTorch”“对照”三段，第 2.1.1 节的代码块里导入 `numpy as np`、`torch`、`torch.nn as nn`、`torch.nn.functional as F`，后面的代码块沿用这些名字和前面定义过的函数（如 `softmax`、`relu`），按顺序粘贴到同一个 notebook 里即可运行。少数字母在不同小节里含义不同，遇到时会重新说明：$$m$$ 在第 3.2.1 节是动量，在第 3.3.3 节是 dropout 的掩码；$$s$$ 在第 3.1.1 节是权重的标准差，在第 4.1 节是卷积的 stride；$$p$$ 在第 3.3.3 节是丢弃概率，在第 4.1 节是 padding；$$z$$ 在第 2.2、2.3 节是 logits，在第 4.4.1 节是 AutoEncoder 的编码。

## 2. 模型、损失与梯度

一个最小的“能学习的网络”需要三样东西：一个带参数的函数（第 2.1 节的 MLP），一个衡量预测好坏的损失（第 2.2 节），以及算出损失对每个参数梯度的方法（第 2.3 节的反向传播）。本章依次讲这三样，最后用二十行代码把它们串成一个能训练的闭环。

### 2.1 MLP 与激活函数

本节介绍最基本的网络结构**多层感知机**（multilayer perceptron，MLP）。它由线性层和激活函数交替堆叠而成，Transformer 的前馈层（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)）、扩散模型的时间嵌入网络里都有它。

#### 2.1.1 线性层

**线性层**（也叫全连接层）是神经网络最基本的组件：每个输出都是全部输入的加权和再加上一个偏置，相当于对输入向量做一次仿射变换。它有 $$d_{\text{out}}$$ 个输出，每个输出各有一组 $$d_{\text{in}}$$ 个权重和一个偏置，这些权重和偏置就是训练要学的参数。

在 PyTorch 中，`nn.Linear(d_in, d_out)` 对一个 batch 的输入（每行一个样本）计算

<span id="eq-1"></span>

$$
y = xW^\top + b, \qquad x \in \mathbb{R}^{B \times d_{\text{in}}},\ W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}},\ b \in \mathbb{R}^{d_{\text{out}}}. \tag{1}
$$

其中 $$d_{\text{in}}$$、$$d_{\text{out}}$$ 是输入、输出向量的长度；$$x$$ 的每一行是一个样本；$$W$$ 的第 $$o$$ 行是第 $$o$$ 个输出的那组权重；$$b$$ 是偏置向量，加法时自动加到每一行上（广播）；输出 $$y \in \mathbb{R}^{B \times d_{\text{out}}}$$，第 $$i$$ 行第 $$o$$ 列是 $$y_{io} = \sum_{j} x_{ij}W_{oj} + b_o$$，即第 $$i$$ 个样本的第 $$o$$ 个输出。

注意 PyTorch 存的权重形状是 `(d_out, d_in)`，所以公式里有转置。参数量是 $$d_{\text{in}} d_{\text{out}} + d_{\text{out}}$$。线性层对输入的最后一维操作，前面的维度都当作 batch：形状为 `(B, N, d)` 的 token 序列直接送进 `nn.Linear(d, d')`，得到 `(B, N, d')`，Transformer 里的所有投影都是这样用的。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# ---------- NumPy ----------
# x: (..., d_in)，W: (d_out, d_in)，b: (d_out,)
def linear(x, W, b):
    return x @ W.T + b                # 式 (1)；前面的维度都当作 batch

# ---------- PyTorch ----------
lin = nn.Linear(4, 3)
# (B, N, d_in)：一个 batch 的 token 序列
x = torch.randn(2, 5, 4)
print(lin.weight.shape)               # torch.Size([3, 4])：(d_out, d_in)

# ---------- 对照 ----------
W, b = lin.weight.detach().numpy(), lin.bias.detach().numpy()
# 输出：~1e-7（float32 舍入）
print(np.abs(linear(x.numpy(), W, b) - lin(x).detach().numpy()).max())
```

#### 2.1.2 为什么需要非线性

两个线性层叠在一起仍然是线性的：$$(xW_1)W_2 = x(W_1W_2)$$，再多层也等价于一层。在线性层之间插入非线性的**激活函数** $$\sigma$$，网络才能表示复杂的函数。一个两层的 MLP 写成

<span id="eq-2"></span>

$$
\operatorname{MLP}(x) = \sigma(xW_1^\top + b_1)\,W_2^\top + b_2. \tag{2}
$$

其中第一个线性层 $$W_1 \in \mathbb{R}^{d_{\text{hid}} \times d_{\text{in}}}$$、$$b_1 \in \mathbb{R}^{d_{\text{hid}}}$$ 把输入映射到 $$d_{\text{hid}}$$ 维，$$d_{\text{hid}}$$ 叫**隐藏层宽度**，中间结果 $$\sigma(xW_1^\top + b_1)$$ 叫**隐藏层**（它既不是输入也不是输出）；$$\sigma$$ 是激活函数，逐元素作用；第二个线性层 $$W_2 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{hid}}}$$、$$b_2 \in \mathbb{R}^{d_{\text{out}}}$$ 再映射到输出维度。

只要隐藏层足够宽，这样的两层网络可以以任意精度逼近任意连续函数（万能逼近定理）。实际中更常用“更深”而不是“更宽”，因为深层网络用更少的参数就能表示同样复杂的函数。

```python
# ---------- NumPy ----------
def relu(z):
    return np.maximum(0, z)

def mlp(x, W1, b1, W2, b2):           # 式 (2)，σ 取 ReLU
    return linear(relu(linear(x, W1, b1)), W2, b2)

# ---------- PyTorch ----------
net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
x = torch.randn(5, 4)

# ---------- 对照：把 PyTorch 的参数拿出来，用 NumPy 再算一遍 ----------
W1, b1, W2, b2 = [p.detach().numpy() for p in net.parameters()]
# 输出：~1e-7
print(np.abs(mlp(x.numpy(), W1, b1, W2, b2) - net(x).detach().numpy()).max())
```

#### 2.1.3 常用激活函数

**激活函数**是逐元素作用的非线性函数，放在线性层之后。早期网络常用 sigmoid 和 tanh，现在卷积神经网络（convolutional neural network，CNN，[第 4.1 节](#41-卷积神经网络)）默认用 ReLU，Transformer 和扩散模型多用更平滑的 GELU、SiLU。下表中 $$z$$ 是激活函数的输入（一个实数，通常是线性层的某个输出），$$e \approx 2.718$$ 是自然常数。表中的**饱和**指输入的绝对值很大时函数几乎是平的，导数接近 0，梯度传不过去（[第 2.3.3 节](#233-梯度消失与爆炸)）：

| 激活函数 | 公式 | 特点 | 用在 |
|---|---|---|---|
| sigmoid | $$\frac{1}{1 + e^{-z}}$$ | 输出在 (0, 1)；两端饱和，梯度接近 0 | 二分类输出、门控 |
| tanh | $$\frac{e^z - e^{-z}}{e^z + e^{-z}}$$ | 输出在 (−1, 1)，以 0 为中心；同样饱和 | RNN、把输出限制到 [−1, 1] |
| ReLU（rectified linear unit，修正线性单元） | $$\max(0, z)$$ | 计算简单，正半轴梯度恒为 1；负半轴梯度为 0（“死神经元”） | CNN 的默认选择 |
| GELU（Gaussian error linear unit） | $$z\,\Phi(z)$$，$$\Phi(z)$$ 是标准正态分布的累积分布函数（cumulative distribution function，CDF），即标准正态随机变量小于 $$z$$ 的概率 | ReLU 的平滑版本 [[10]](#ref-10) | BERT（bidirectional encoder representations from Transformers）、GPT（generative pre-trained Transformer）、ViT（vision Transformer） |
| SiLU（sigmoid linear unit）/ Swish | $$z \cdot \operatorname{sigmoid}(z)$$ | 平滑、非单调 | 扩散模型的 U-Net 和 DiT |

表中 RNN 是循环神经网络（recurrent neural network，[第 4.5.2 节](#452-rnn)）；BERT（Bidirectional Encoder Representations from Transformers）、GPT（Generative Pre-trained Transformer）和 [ViT](/deep-learning/vit-clip/)（Vision Transformer）都是以 Transformer 为主干的模型。

<figure>
<img src="/deep-learning/assets/nn-basics/activations.png" alt="五种激活函数的曲线">
<figcaption>五种激活函数。GELU 和 SiLU 在正半轴接近 ReLU，在 0 附近是平滑的，负半轴有一小段负值。</figcaption>
</figure>

**门控线性单元**（gated linear unit，GLU）是激活函数的一种变体：它把前馈层第一个线性层的输出拆成两半，一半经过激活后逐元素乘到另一半上，像一个“阀门”控制每个分量通过多少：

<span id="eq-3"></span>

$$
\operatorname{GLU}(x) = (xW_a) \odot \sigma(xW_b). \tag{3}
$$

其中 $$x$$ 是这一层的输入（每行一个 token 或样本）；$$W_a$$、$$W_b$$ 是两个形状相同的权重矩阵，各自把 $$x$$ 映射到隐藏层宽度（这里省略了偏置）；$$\sigma$$ 是激活函数，$$\sigma(xW_b)$$ 就是“阀门”，每个分量决定 $$xW_a$$ 对应分量通过多少；$$\odot$$ 是逐元素相乘。

$$\sigma$$ 取 GELU 就是 **GEGLU**（[Stable Diffusion 第 7.3 节](/deep-learning/stable-diffusion/#73-前馈网络geglu和-basictransformerblock)的前馈网络），取 SiLU 就是 **SwiGLU**（LLaMA 等大语言模型（large language model，LLM），为什么用它、隐藏层宽度怎么取以及完整实现见[Llama 篇第 6 节](/deep-learning/gpt2-to-llama/#6-swiglu)）[[10]](#ref-10)。

下面用 NumPy 写出各个激活函数和 SwiGLU，并和 PyTorch 的内置函数对照。NumPy 没有误差函数 erf，所以 GELU 用的是常见的 tanh 近似，它和精确的 $$z\,\Phi(z)$$ 最多相差约 $$4 \times 10^{-4}$$，PyTorch 用 `F.gelu(x, approximate="tanh")` 选择这个近似。

```python
# ---------- NumPy ----------
def sigmoid(z): return 1 / (1 + np.exp(-z))
# 即 np.tanh
def tanh(z):    return (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))
def silu(z):    return z * sigmoid(z)
# NumPy 没有 erf，用 tanh 近似；精确版 z·Φ(z) 可用 scipy.special.erf
def gelu(z):
    u = np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)
    return 0.5 * z * (1 + np.tanh(u))
def swiglu(x, Wa, Wb):                # 式 (3)，σ 取 SiLU
    return (x @ Wa) * silu(x @ Wb)

# ---------- PyTorch ----------
z = np.linspace(-3, 3, 7, dtype=np.float32); zt = torch.from_numpy(z)
pairs = [(sigmoid, torch.sigmoid), (tanh, torch.tanh), (relu, F.relu),
         (silu, F.silu), (gelu, lambda t: F.gelu(t, approximate="tanh"))]
for f_np, f_pt in pairs:
    # 输出：都在 1e-7 量级
    print(f_np.__name__, np.abs(f_np(z) - f_pt(zt).numpy()).max())
# 输出：精确与近似相差约 4e-4
print((F.gelu(zt) - F.gelu(zt, approximate="tanh")).abs().max())
x, Wa, Wb = torch.randn(5, 4), torch.randn(4, 8), torch.randn(4, 8)
ref = (x @ Wa) * F.silu(x @ Wb)
print(np.abs(swiglu(x.numpy(), Wa.numpy(), Wb.numpy()) - ref.numpy()).max())
```

### 2.2 输出层与损失函数

网络最后一层的输出要变成任务需要的形式（概率、数值），再和真实标签比较得到**损失函数**，训练就是让损失变小。本节介绍分类用的 softmax 和交叉熵、二分类用的二元交叉熵（binary cross-entropy，BCE），以及回归用的均方误差（mean squared error，MSE）和 L1 损失。

#### 2.2.1 logits 与 softmax

分类网络最后一层输出的是 $$K$$ 个任意实数（每个类别一个），叫 **logits**。它们可正可负、和也不为 1，还不是概率。**softmax** 先取指数让它们都变成正数，再除以总和归一化，得到一个概率分布：

<span id="eq-4"></span>

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}. \tag{4}
$$

其中 $$z = (z_1, \dots, z_K)$$ 是一个样本的 $$K$$ 个 logits；$$k$$ 是要计算的那个类别的编号；分母里的 $$j$$ 是求和用的下标，遍历全部 $$K$$ 个类别。输出的 $$K$$ 个数都在 0 和 1 之间、和为 1，第 $$k$$ 个就是模型认为“属于类别 $$k$$”的概率。logits 越大，对应的概率越大，而且指数会把差距放大。

两个实用细节。

**数值稳定。** $$e^{z}$$ 在 $$z$$ 较大时会溢出成 `inf`。由于 softmax 对所有 logits 加同一个常数不变，实现时先减去最大值：

<span id="eq-5"></span>

$$
\operatorname{softmax}(z) = \operatorname{softmax}\big(z - \max_j z_j\big). \tag{5}
$$

$$\max_j z_j$$ 是 $$K$$ 个 logits 里最大的那个。减去它以后最大的指数是 $$e^0 = 1$$，不会溢出；分子分母同时乘了 $$e^{-\max_j z_j}$$，结果不变。`torch.softmax` 和 `log_softmax` 内部都这样做了。

**温度。** $$\operatorname{softmax}(z/\tau)$$，$$\tau > 0$$ 叫温度：$$\tau < 1$$ 把 logits 之间的差距放大，分布更尖锐；$$\tau > 1$$ 缩小差距，分布更平坦。CLIP（contrastive language–image pre-training）的可学习温度（见[ViT 和 CLIP 篇第 4 节](/deep-learning/vit-clip/#4-clip)）、语言模型采样的 temperature 都是这个 $$\tau$$。

下面的 NumPy 实现里还有一个 `log_softmax`：交叉熵（第 2.2.2 节）要用 softmax 的对数，先算 softmax 再取 log 在概率很小时会得到 $$\log 0 = -\infty$$，所以直接按 $$\log\operatorname{softmax}(z)_k = z_k - \log\sum_j e^{z_j}$$ 计算，其中 $$\log\sum_j e^{z_j}$$ 同样先减去最大值再算（这个技巧叫 log-sum-exp）。

```python
# ---------- NumPy ----------
def softmax(z, axis=-1, tau=1.0):
    z = z / tau                                       # 温度 τ
    # 式 (5)：先减最大值，exp 不会溢出
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)        # 式 (4)

# log softmax = z - log Σ e^z（log-sum-exp）
def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))

# ---------- PyTorch ----------
logits = np.array([[1000.0, 1001.0, 1002.0],
                   [1.0, 2.0, 3.0]], dtype=np.float32)
lt = torch.from_numpy(logits)
with np.errstate(over="ignore", invalid="ignore"):
    # 输出 [nan nan nan]：直接取指数，溢出成 inf/inf
    print(np.exp(logits[0]) / np.exp(logits[0]).sum())
print(softmax(logits))   # 两行都是 [0.090 0.245 0.665]
print(np.abs(softmax(logits) - torch.softmax(lt, -1).numpy()).max())   # 0
# 输出：0
print(np.abs(log_softmax(logits) - torch.log_softmax(lt, -1).numpy()).max())
# 输出：τ 小更尖锐，τ 大更平坦
print(softmax(logits[1], tau=0.5), softmax(logits[1], tau=2.0))
```

> **广播与 `keepdim=True` 的静默坑**：写 `e / e.sum(axis=-1, keepdims=True)` 时，如果漏掉 `keepdims=True`（PyTorch 里是 `keepdim=True`），当 `e` 恰好是方阵 `(V, V)`（例如 Bigram 转移矩阵）时，行和的形状会从 `(V, 1)` 变成 `(V,)`；按广播规则右对齐扩展成 `(1, V)` 后，每一**列**会被除以对应行和——代码**完全不报错**，得到的却不是合法的行概率分布。凡是按轴归约后再和原张量做运算，务必显式保留 `keepdim=True`。

#### 2.2.2 交叉熵与 one-hot

真实类别 $$y$$ 写成 **one-hot 向量**：长度为 $$K$$，第 $$y$$ 位是 1，其余是 0。类别用 one-hot 而不用整数 1, 2, 3, … 编码，是因为整数之间有大小和距离关系（3 比 1 “更大”），而类别之间没有。

**交叉熵损失**衡量预测的概率分布离真实标签有多远：它是 one-hot 分布和预测分布之间的交叉熵，化简后就是正确类别的负对数概率：

<span id="eq-6"></span>

$$
\mathcal{L}_{\text{CE}} = -\sum_k \mathbb{1}[k = y]\,\log\operatorname{softmax}(z)_k = -\log\operatorname{softmax}(z)_y. \tag{6}
$$

其中 $$z$$ 是一个样本的 logits，$$y$$ 是它的真实类别编号；$$\mathbb{1}[k = y]$$ 是指示函数，$$k = y$$ 时为 1、否则为 0，它就是 one-hot 向量的第 $$k$$ 位；$$\log$$ 是自然对数。求和里只有 $$k = y$$ 那一项不为 0，所以化简成最右边的形式。一个 batch 的损失是 $$B$$ 个样本的损失取平均。

模型给正确类别的概率越接近 1，损失越接近 0。它也是“类别分布”假设下的负对数似然（negative log-likelihood，NLL），见[数学基础第 7.1 节](/deep-learning/math-foundation/#71-熵和交叉熵)和[第 8 节](/deep-learning/math-foundation/#8-最大似然估计)。

PyTorch 的 `F.cross_entropy(logits, y)` **接收 logits 和整数标签**，不要先自己做 softmax 再传进去。除了避免重复算一次 `softmax`，实际训练几乎一律用它而不是手写 `exp / sum / log`，有三个工程原因：**前向融合**，不单独分配巨大的 `exp` 和概率中间张量，省显存；**反向简化**，直接走解析梯度 $$p - \text{onehot}(y)$$，不必沿 `exp`、`sum`、`log` 逐算子回传；**数值稳定**，内部自动减去每行最大值，避免大 logits 取指数溢出成 `inf/nan`。下面的例子会把这三点逐条算一遍：前向融合见第 (2) 部分，数值稳定见第 (3) 部分，反向简化见第 (5) 部分。

**例子：一张 2×2 小图的 12 个分类问题。** 沿用[生成模型概览](/deep-learning/generative-models/#32-三色纯色图的例子独立像素与链式法则)里的 2×2 纯色图，但把每个通道从 256 级简化成 8 级（0–7），全红像素就是 $$(7, 0, 0)$$。一张全红图按“左上、右上、左下、右下，像素内 R、G、B”展开成 12 个数，它们就是 12 个分类问题的标签：

$$
y = (7, 0, 0,\ 7, 0, 0,\ 7, 0, 0,\ 7, 0, 0).
$$

每个数要从 8 个类别里选一个，所以 `logits` 的形状是 `[12, 8]`（12 行，每行 8 个类别的 logits），`y` 的形状是 `[12]`，每个元素是 0–7 的整数。假设网络输出的 12 行 logits 只有三种：

| 类型 | logits $$z$$（类别 0, 1, …, 7） | 出现在 | 标签 | 预测 |
|---|---|---|---|---|
| A | $$(1, 0, 0, 0, 0, 0, 0, 2)$$ | 第 1、4、7、10 行（四个像素的 R） | 7 | 偏向 7，对 |
| B | $$(3, 0, 0, 0, 0, 0, 0, 0)$$ | 除第 3 行外的 G、B 通道（7 行） | 0 | 很确定是 0，对 |
| C | $$(0, 0, 0, 0, 0, 0, 0, 2)$$ | 第 3 行（左上像素的 B） | 0 | 自信地猜成 7，错 |

**(1) 理论实现：先算概率，再取负对数。** 按式 (4) 和式 (6) 手算第 1 行（A 行，标签 7）：

- 取指数：$$(e^1, 1, 1, 1, 1, 1, 1, e^2) = (2.718, 1, 1, 1, 1, 1, 1, 7.389)$$，总和 16.107。
- 除以总和得到 softmax：$$(0.169, 0.062, 0.062, 0.062, 0.062, 0.062, 0.062, 0.459)$$，8 个数加起来是 1。
- 用标签 7 当下标，取出第 7 类的概率 0.459，损失是 $$-\ln 0.459 = 0.779$$。

**(2) 实际实现：log-sum-exp，不经过概率。** 把式 (4) 代进式 (6) 的对数里，用 $$\ln\frac{a}{b} = \ln a - \ln b$$ 和 $$\ln e^{z_y} = z_y$$，分子里的指数和对数正好抵消：

$$
\begin{aligned}
\mathcal{L}_{\text{CE}} = -\ln\frac{e^{z_y}}{\sum_j e^{z_j}}
&= -\Big(\ln e^{z_y} - \ln\sum_j e^{z_j}\Big) \\
&= -z_y + \ln\sum_j e^{z_j}.
\end{aligned}
$$

第一项直接读正确类别的 logit，不用先算 $$e^{z_y}$$ 再取对数；要算的只剩第二项 $$\ln\sum_j e^{z_j}$$，叫 log-sum-exp。代入第 1 行（$$y = 7$$，$$z_7 = 2$$）：

$$
\ln\sum_j e^{z_j} = \ln\big(e^1 + 6 \cdot e^0 + e^2\big) = \ln(2.718 + 6 + 7.389) = \ln 16.107 = 2.779,
$$

$$
\mathcal{L}_{\text{CE}} = -2 + 2.779 = 0.779,
$$

和上面经过概率算出来的一样。

**(3) 数值稳定：每行先减最大值。** 算 log-sum-exp 时，框架按式 (5) 先减去这一行的最大值 $$m = \max_j z_j$$，最后再加回来：

$$
\ln\sum_j e^{z_j} = m + \ln\sum_j e^{z_j - m}.
$$

第 1 行的最大值是 $$m = 2$$，减完是 $$(-1, -2, -2, -2, -2, -2, -2, 0)$$：

$$
\ln\sum_j e^{z_j - m} = \ln\big(e^{-1} + 6 \cdot e^{-2} + e^{0}\big) = \ln(0.368 + 0.812 + 1) = \ln 2.180 = 0.779.
$$

加回 $$m$$ 得 $$2 + 0.779 = 2.779$$，和上面相同。减完以后最大的指数是 $$e^0 = 1$$，其余都小于 1，不会溢出。如果把 12 行 logits 都加上 1000（softmax 的结果不变），直接算 $$e^{1002}$$ 在 float32 下是 `inf`，手写的公式得到 `inf / inf = nan`；`F.cross_entropy` 先减最大值，结果仍是 0.656（见下面的代码）。

**(4) 12 行一起算：`reduction` 和 batch 形状。** 同理，B 行的损失是 $$-\ln\frac{e^3}{e^3 + 7} = \ln(e^3 + 7) - 3 = 0.299$$；C 行的正确类别 0 只分到 $$\frac{1}{7 + e^2} = 0.070$$，损失 $$\ln(7 + e^2) = 2.666$$，是猜对的 A 行的三倍多。12 行的平均是 $$(4 \times 0.779 + 7 \times 0.299 + 2.666)/12 = 0.656$$，这就是 `F.cross_entropy(logits, y)` 默认返回的值：

```python
# 全红 2×2 图，每个通道 8 级：12 个通道值就是 12 个分类问题的标签
y = torch.tensor([7, 0, 0] * 4)                          # [12]
zA = torch.tensor([1., 0, 0, 0, 0, 0, 0, 2])             # 偏向 7，猜对
zB = torch.tensor([3., 0, 0, 0, 0, 0, 0, 0])             # 很确定是 0，猜对
zC = torch.tensor([0., 0, 0, 0, 0, 0, 0, 2])             # 自信地猜成 7，猜错
logits = torch.stack([zA, zB, zC] + [zA, zB, zB] * 3)    # [12, 8]

# 手写：softmax 后用标签当下标，取出正确类别的概率，再取 -log
p = torch.softmax(logits, dim=-1)                        # [12, 8]
manual = -torch.log(p[torch.arange(12), y])              # [12]
print(manual)                                            # 0.779 0.299 2.666 0.779 0.299 0.299 ...
print(F.cross_entropy(logits, y, reduction="none"))      # 逐行损失，和上面相同
print(F.cross_entropy(logits, y))                        # 0.656：默认对 12 行取平均
# 求和就是这张图的 -log p(x)：12 个条件概率的负对数之和
print(F.cross_entropy(logits, y, reduction="sum"))       # 7.877

# 数值稳定：logits 全部加上 1000，手写公式里 e^1002 溢出成 inf
big = logits + 1000
print(-torch.log(torch.exp(big[0, 7]) / torch.exp(big[0]).sum()))   # nan：inf / inf
print(F.cross_entropy(big, y))                           # 0.656：内部先减每行最大值

# 一个 batch 的图：logits [B, 12, 8]，标签 [B, 12]
lb, yb = logits.expand(2, 12, 8), y.expand(2, 12)
print(F.cross_entropy(lb.reshape(-1, 8), yb.reshape(-1)))   # 0.656：摊平成 24 个样本
print(F.cross_entropy(lb.permute(0, 2, 1), yb))             # 0.656：把类别维换到第 1 维
# 直接传 F.cross_entropy(lb, yb) 会报错：多维输入时第 1 维被当成类别维，
# 这里第 1 维是 12 个位置，报 Expected target size [2, 8], got [2, 12]

# 反向：autograd 沿 softmax、取下标、log 逐步回传，结果就是 p - onehot(y)
z = zA.clone().requires_grad_()
(-torch.log(torch.softmax(z, dim=-1)[7])).backward()
print(z.grad)                                            # 0.169 0.062 ... 0.062 -0.541
print(torch.softmax(zA, dim=-1) - F.one_hot(torch.tensor(7), 8))   # 同上：直接用解析式
```

`reduction` 决定 12 行怎样合并：`"mean"`（默认）取平均，`"none"` 返回每一行，`"sum"` 求和。求和的结果 7.877 就是这张图按链式法则得到的 $$-\log p(x)$$，对应概率 $$e^{-7.877} \approx 0.0004$$，主要被猜错的第 3 行拉低。[生成模型概览第 4.1 节](/deep-learning/generative-models/#41-链式法则把联合分布拆成条件分布)的代码就是这样算的，只是每个通道是 256 级、一次算一个 batch。最后两行是一个常见的坑：输入超过两维时，`F.cross_entropy` 要求类别在第 1 维（形状 `[B, K, ...]`），而网络通常输出 `[B, 12, K]`，要先摊平成 `[B·12, K]` 或者把类别维换到第 1 维。

**(5) 反向简化：梯度直接是 $$p - \text{onehot}(y)$$。** 对上面化简后的 $$\mathcal{L}_{\text{CE}} = -z_y + \ln\sum_j e^{z_j}$$ 求第 $$k$$ 个 logit 的导数。第一项只在 $$k = y$$ 时有导数 $$-1$$；第二项用链式法则，$$\ln u$$ 的导数是 $$1/u$$，$$\sum_j e^{z_j}$$ 对 $$z_k$$ 的导数是 $$e^{z_k}$$：

$$
\frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_k}
= -\mathbb{1}[k = y] + \frac{e^{z_k}}{\sum_j e^{z_j}}
= p_k - \mathbb{1}[k = y].
$$

第 1 行代入第 (1) 部分算出的 $$p$$ 和标签 7：

$$
\begin{aligned}
\nabla_z \mathcal{L}_{\text{CE}} &= (0.169,\ 0.062,\ \dots,\ 0.062,\ 0.459) - (0,\ 0,\ \dots,\ 0,\ 1) \\
&= (0.169,\ 0.062,\ \dots,\ 0.062,\ -0.541).
\end{aligned}
$$

也就是说，前向时已经算好的 $$p$$，在正确类别上减 1，就是全部梯度。手写 `exp / sum / log` 时，autograd 要按算子一步步回传：先过 $$-\ln$$，得到 $$\partial\mathcal{L}/\partial p_7 = -1/p_7 = -1/0.459 = -2.180$$；再过 softmax，乘它的导数 $$\partial p_7/\partial z_k = p_7\big(\mathbb{1}[k = 7] - p_k\big)$$：

$$
\frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_k} = -\frac{1}{p_7}\cdot p_7\big(\mathbb{1}[k = 7] - p_k\big) = p_k - \mathbb{1}[k = 7].
$$

结果一样（见代码最后几行），但 $$1/p_7$$ 和 $$p_7$$ 是先算出来再抵消的：要多存 `exp`、`p` 这些中间张量，多跑几个算子；$$p_y$$ 很小时 $$1/p_y$$ 非常大，$$p_y$$ 下溢成 0 时就是 `inf`。`F.cross_entropy` 直接用化简后的 $$p - \text{onehot}(y)$$。第 (7) 部分从这个式子读出梯度怎样调整每个类别。

**(6) 标签平滑。** 标签平滑（label smoothing）是交叉熵的一个小改动：把 one-hot 目标换成

<span id="eq-7"></span>

$$
\tilde y = (1 - \varepsilon)\cdot\text{onehot}(y) + \varepsilon/K, \tag{7}
$$

其中 $$\varepsilon$$ 是一个小的超参数（常用 0.1），$$\tilde y$$ 是平滑后的目标分布（长度为 $$K$$ 的向量），$$\varepsilon/K$$ 加到每个分量上。即正确类别分走 $$1-\varepsilon$$，其余 $$\varepsilon$$ 平均分给所有类别（正确类别也分到一份 $$\varepsilon/K$$），防止模型对训练标签过度自信（在 Transformer 机器翻译中的实际用法见[Transformer 篇第 3.10.1 节](/deep-learning/transformer-study/#3101-label-smoothing-损失)）。此时损失是 $$-\sum_k \tilde y_k \log\operatorname{softmax}(z)_k$$，$$\varepsilon = 0$$ 时退化成[式 (6)](#eq-6)。

```python
# ---------- NumPy ----------
# z: (B, K) logits，y: (B,) 整数标签，eps: 标签平滑 ε
def cross_entropy(z, y, eps=0.0):
    B, K = z.shape
    target = np.full((B, K), eps / K)        # 式 (7)：每个类别先分到 ε/K
    # 正确类别再加 1-ε；eps=0 时就是 one-hot
    target[np.arange(B), y] += 1 - eps
    # 式 (6)，再对 batch 取平均
    return -(target * log_softmax(z)).sum(axis=1).mean()

# ---------- PyTorch ----------
z = np.random.randn(6, 10).astype(np.float32)
y = np.random.randint(0, 10, 6)
zt, yt = torch.from_numpy(z), torch.from_numpy(y)
print(cross_entropy(z, y), F.cross_entropy(zt, yt).item())   # 相等
# 相等
print(cross_entropy(z, y, eps=0.1),
      F.cross_entropy(zt, yt, label_smoothing=0.1).item())
```

**(7) 交叉熵的梯度：推和拉。** 对 logits $$z$$ 求导，softmax 加交叉熵给出一个非常干净的结果（推导见第 (5) 部分，计算图上的推导见[第 2.3.1 节](#231-计算图和链式法则)）：

$$
\frac{\partial \mathcal{L}}{\partial z_k} = p_k - y_k,\qquad p = \operatorname{softmax}(z).
$$

这个式子可以当作“推和拉”的物理图像来读：

- **守恒**：$$\sum_k (p_k - y_k) = 1 - 1 = 0$$，一个样本的 logits 梯度之和恒为 0。有人被拉上去，就一定有人被压下来，总量不变；
- **正确类别**被拉高，推力是 $$1 - p_y$$：模型已经很有把握（$$p_y \to 1$$）时几乎不再用力；
- **错误类别** $$k$$ 被压低，力度正比于它**被错误赋予的概率** $$p_k$$：一个错误类别占的概率越大，被压得越狠。

所以模型“自信地猜错”时（$$p_y \approx 0$$、某个错误类别 $$p_k \approx 1$$），梯度幅度最大，纠正得最快；而 MSE 在 sigmoid 饱和处梯度会消失。这也是交叉熵配 softmax 成为分类标配的原因之一。

**(8) 查表式的 bigram 与单层神经网络是同一个模型。** 字符级语言模型最朴素的做法是 **bigram**：数一遍语料里“字符 $$i$$ 后面接字符 $$j$$”的次数，得到计数矩阵 $$N_{ij}$$，每行归一化得到 $$P_{ij} = N_{ij}/\sum_j N_{ij}$$，预测时直接查表。另一种做法是把它写成单层神经网络：输入是 one-hot 的当前字符，一个 $$V \times V$$ 的权重矩阵 $$W$$ 当作 logits 表（one-hot 乘矩阵就是取一行，见[第 4.5.1 节](#451-embedding)），再过 softmax，用交叉熵训练：

$$
p(j \mid i) = \operatorname{softmax}(W_{i,:})_j,\qquad \mathcal{L} = -\frac1n\sum_{(i,j)\in\text{data}} \log p(j \mid i) .
$$

最小化这个损失，等于最大化对数似然。每一行 $$W_{i,:}$$ 单独求极值并加上“概率和为 1”的约束，解正是**频率**：$$p(j \mid i) = P_{ij}$$。两种做法在数学上是同一个模型：计数是它的解析解，梯度下降是迭代求解；神经网络版的好处是可以直接换成更深的网络、更长的上下文，而计数表的大小随上下文长度指数增长（$$V^{\text{context}}$$）。

**(9) 为什么最优解正好是频率。** 固定当前字符 $$i$$，只看以 $$i$$ 开头的转移。记 $$N_{ij}$$ 为“$$i$$ 后面接 $$j$$”的次数，$$q_j = p(j \mid i)$$ 是要求的概率。这一行对总损失的贡献是 $$-\sum_j N_{ij}\log q_j$$（每出现一次贡献一项），约束是 $$\sum_j q_j = 1$$。带约束求极值用**拉格朗日乘子法**：把约束乘一个待定系数 $$\nu$$ 加进目标，再令对每个 $$q_j$$ 的导数为 0：

$$
\frac{\partial}{\partial q_j}\Big(-\sum_{j'} N_{ij'}\log q_{j'} + \nu\big(\textstyle\sum_{j'} q_{j'} - 1\big)\Big) = -\frac{N_{ij}}{q_j} + \nu = 0
\quad\Longrightarrow\quad q_j = \frac{N_{ij}}{\nu}.
$$

代回约束 $$\sum_j q_j = 1$$ 得 $$\nu = \sum_j N_{ij}$$，所以 $$q_j = N_{ij}/\sum_{j'} N_{ij'} = P_{ij}$$。$$-\log$$ 是凸函数，这个驻点就是最小值。softmax 能表示任意一个各分量都为正的分布（取 $$W_{ij} = \log P_{ij}$$ 再加任意常数），所以单层网络能达到这个最优解。如果某个 $$N_{ij} = 0$$，最优的 $$W_{ij}$$ 是 $$-\infty$$，梯度下降只能无限逼近，这也是计数法要加平滑的原因之一。

两个对应关系值得记住：

- **平滑 ≈ 权重衰减。** 计数法里常给每个计数加 $$k$$ 个“假计数”（拉普拉斯平滑），避免零概率；网络里对应的做法是给 $$W$$ 加 L2 正则（[第 3.3.2 节](#332-正则化l2-与-l1)），把每一行拉向全 0 的 logits，也就是均匀分布。假计数越多、$$\lambda$$ 越大，分布越平；
- 如果正则趋于无穷大，两种做法都收敛到均匀分布，损失为 $$-\ln(1/V) = \ln V$$，这正是[第 3.1.3 节](#313-训练前的初始损失检查与训练中诊断)用来检查初始化的基准。

实验验证（合成语料，$$V = 27$$，30 万个字符转移；脚本 `z2h_diagnostics.py`）：用 $$W$$ 全 0 起步做全批量梯度下降，4000 步后单层网络的 NLL 和计数法的 NLL 同为 3.1768，差值约 1e-10，各概率之差的最大值约 4e-6；每一步 logits 梯度的行和都是 0（断言通过）。给 $$W$$ 加 L2 系数 $$\lambda = 0, 10^{-4}, 10^{-3}, 10^{-2}$$ 时，各行平均熵从 3.178 升到 3.194、3.255、3.294，逼近均匀分布的 $$\ln 27 = 3.296$$。收敛曲线见[第 3.2.2 节](#322-学习率调度)图的右半部分。

#### 2.2.3 BCE 和回归损失

不是所有任务都是“从 K 类里选一类”。本小节介绍另外两类常见任务的损失。

**二分类 / 多标签。** 每个输出独立地回答一个“是或否”的问题，经过 sigmoid 后表示“是 1 的概率” $$\hat p$$，损失用**二元交叉熵**（BCE）：

<span id="eq-8"></span>

$$
\mathcal{L}_{\text{BCE}} = -\big[\,y\log\hat p + (1 - y)\log(1 - \hat p)\,\big], \qquad \hat p = \operatorname{sigmoid}(z). \tag{8}
$$

其中 $$z$$ 是这个输出的 logit（一个实数），$$\hat p \in (0, 1)$$ 是预测“是”的概率，$$y \in \{0, 1\}$$ 是真实答案。$$y = 1$$ 时损失是 $$-\log\hat p$$，$$y = 0$$ 时是 $$-\log(1 - \hat p)$$，相当于只有两个类别的交叉熵。

GAN 的判别器损失就是 BCE（见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）。应当用 `F.binary_cross_entropy_with_logits(logits, y)`：它把 sigmoid 和 log 合并计算，在 logits 很大时依然准确。把 $$\hat p = 1/(1 + e^{-z})$$ 代入[式 (8)](#eq-8) 化简。先算两个对数：

$$
\log\hat p = -\log\big(1 + e^{-z}\big), \qquad
\log(1 - \hat p) = \log\frac{e^{-z}}{1 + e^{-z}} = -z - \log\big(1 + e^{-z}\big).
$$

代入式 (8)，$$\log(1 + e^{-z})$$ 的系数 $$y + (1 - y)$$ 合并成 1，得到 $$\mathcal{L}_{\text{BCE}} = z - zy + \log(1 + e^{-z})$$。这个式子在 $$z \ge 0$$ 时没有问题，但 $$z$$ 是很大的负数时 $$e^{-z}$$ 会溢出。此时改用恒等式 $$\log(1 + e^{-z}) = -z + \log(1 + e^{z})$$，得到 $$-zy + \log(1 + e^{z})$$。两种情况可以写成一个式子：

$$
\mathcal{L}_{\text{BCE}} = \max(z, 0) - z\,y + \log\big(1 + e^{-\lvert z\rvert}\big),
$$

其中 $$e^{-\lvert z\rvert} \le 1$$，任何 $$z$$ 都能准确计算。反过来，先算 $$\hat p$$ 再取 log 的写法在 $$z = 30$$ 时 $$\hat p$$ 在 float32 下舍入成 1，$$\log(1 - \hat p) = \log 0$$，PyTorch 只能把它截断成 $$-100$$。

**回归。** 输出是连续数值时，直接度量预测 $$\hat y$$ 和目标 $$y$$ 之间的距离（对所有输出分量和样本取平均）：

- **MSE**（均方误差，mean squared error）：$$\lVert y - \hat y\rVert^2$$，即各分量差的平方和。扩散模型的噪声预测用它。
- **L1**（平均绝对误差，mean absolute error）：$$\lvert y - \hat y\rvert$$，即各分量差的绝对值之和。大误差不会被平方放大，对离群值不敏感，图像重建常用。
- **Huber**：两者的折中。记误差 $$r = \lvert y - \hat y\rvert$$，$$r < \delta$$ 时取 $$\tfrac12 r^2$$，否则取 $$\delta(r - \tfrac12\delta)$$，$$\delta$$ 是分界的阈值（常取 1）。

```python
# ---------- NumPy ----------
def bce_with_logits(z, y):                   # 式 (8) 化简后的稳定形式
    return (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()
def mse(y_hat, y): return ((y_hat - y) ** 2).mean()
def l1(y_hat, y):  return np.abs(y_hat - y).mean()
def huber(y_hat, y, delta=1.0):              # |r| < δ 时是平方，否则是线性
    r = np.abs(y_hat - y)
    return np.where(r < delta, 0.5 * r**2, delta * (r - 0.5 * delta)).mean()

# ---------- PyTorch ----------
z = np.array([30.0, -2.0, 0.5], dtype=np.float32)
y = np.array([0.0, 0.0, 1.0], dtype=np.float32)
zt, yt = torch.from_numpy(z), torch.from_numpy(y)
# 都是 10.20
print(bce_with_logits(z, y),
      F.binary_cross_entropy_with_logits(zt, yt).item())
# 输出：33.53：sigmoid(30) 舍入成 1，log 0 被截断成 -100
print(F.binary_cross_entropy(torch.sigmoid(zt), yt).item())
a = np.random.randn(100).astype(np.float32)
b = 3 * np.random.randn(100).astype(np.float32)
at, bt = torch.from_numpy(a), torch.from_numpy(b)
print(mse(a, b) - F.mse_loss(at, bt).item(),
      l1(a, b) - F.l1_loss(at, bt).item(),
      huber(a, b) - F.huber_loss(at, bt, delta=1.0).item())   # 都 ≈ 0
```

### 2.3 反向传播与 autograd

训练神经网络就是用梯度下降最小化损失，需要知道损失对每个参数的梯度（梯度的定义见[第 1.1 节](#11-基本概念)）。一个网络有成千上万个参数，逐个求偏导太慢。本节介绍怎样一次性高效地算出所有梯度（反向传播），用 NumPy 手写一遍并检查结果，再介绍 PyTorch 自动求导（autograd）的几个需要注意的行为，最后从零实现一个最小的 autograd。

#### 2.3.1 计算图和链式法则

**前向计算**指从输入一步步算到损失的过程。它可以画成一张**计算图**：每个节点是一个中间结果（张量），每条边表示“这个结果由哪些输入经过什么运算得到”。**反向传播**（backpropagation）从损失出发，沿图反向逐个节点用链式法则算梯度。若 $$y$$ 由 $$x$$ 算出、损失 $$\mathcal{L}$$ 又由 $$y$$ 算出，则

<span id="eq-9"></span>

$$
\frac{\partial\mathcal{L}}{\partial x} = \frac{\partial\mathcal{L}}{\partial y}\cdot\frac{\partial y}{\partial x}. \tag{9}
$$

其中 $$\partial\mathcal{L}/\partial y$$ 是损失对这个运算输出的梯度（从后面传回来的），$$\partial y/\partial x$$ 是这个运算自己的局部导数（只和这一个运算有关），两者相乘就得到损失对输入的梯度。$$x$$、$$y$$ 是向量时，$$\partial y/\partial x$$ 是一个矩阵（雅可比矩阵，第 $$(i, j)$$ 个元素是 $$\partial y_i/\partial x_j$$），乘法变成矩阵乘法。

所以每个运算只需要知道“输出的梯度”，就能算出“输入的梯度”。下面以两层 MLP 加交叉熵为例，手写全部梯度，并与 autograd 的结果对照。前向计算是（这里 $$W_1$$ 的形状直接取 $$d_{\text{in}} \times d_{\text{hid}}$$，省去转置）：

<span id="eq-10"></span>

$$
\begin{aligned}
h_{\text{pre}} &= xW_1 + b_1, & h &= \operatorname{ReLU}(h_{\text{pre}}), \\
z &= hW_2 + b_2, & \mathcal{L} &= \frac{1}{B}\sum_{i=1}^{B} \operatorname{CE}(z_i, y_i).
\end{aligned} \tag{10}
$$

其中 $$x \in \mathbb{R}^{B \times d_{\text{in}}}$$ 是一个 batch 的输入，$$y_i$$ 是第 $$i$$ 个样本的类别；$$W_1 \in \mathbb{R}^{d_{\text{in}} \times d_{\text{hid}}}$$、$$b_1 \in \mathbb{R}^{d_{\text{hid}}}$$ 是第一层，$$d_{\text{hid}}$$ 是隐藏层宽度（代码里是 `H`）；$$h_{\text{pre}}$$ 是激活之前的值（pre-activation），$$h$$ 是激活之后的隐藏层，形状都是 $$B \times d_{\text{hid}}$$；$$W_2 \in \mathbb{R}^{d_{\text{hid}} \times K}$$、$$b_2 \in \mathbb{R}^{K}$$ 是第二层，$$z \in \mathbb{R}^{B \times K}$$ 是 logits，$$z_i$$ 是它的第 $$i$$ 行；$$\operatorname{CE}(z_i, y_i)$$ 是单个样本的交叉熵（cross entropy，CE），即[式 (6)](#eq-6)。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 220" role="img" aria-label="两层 MLP 加交叉熵的计算图：上面是前向，下面是反向传回的梯度">
  <defs><marker id="cg-f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2f5d8a"/></marker><marker id="cg-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#b5651d"/></marker></defs>
  <rect x="28" y="82" width="64" height="36" rx="18" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="60" y="105" text-anchor="middle">x</text>
  <rect x="208" y="82" width="64" height="36" rx="18" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="240" y="105" text-anchor="middle">h<tspan dy="4" font-size="0.78em">pre</tspan><tspan dy="-4">​</tspan></text>
  <rect x="358" y="82" width="64" height="36" rx="18" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="390" y="105" text-anchor="middle">h</text>
  <rect x="538" y="82" width="64" height="36" rx="18" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="570" y="105" text-anchor="middle">z</text>
  <rect x="678" y="82" width="64" height="36" rx="18" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.2"/>
  <text x="710" y="105" text-anchor="middle">L</text>
  <line x1="92" y1="100" x2="206" y2="100" stroke="#2f5d8a" stroke-width="1.3" marker-end="url(#cg-f)"/>
  <text x="150" y="92" text-anchor="middle" class="sm">·W<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan> + b<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan></text>
  <line x1="272" y1="100" x2="356" y2="100" stroke="#2f5d8a" stroke-width="1.3" marker-end="url(#cg-f)"/>
  <text x="315" y="92" text-anchor="middle" class="sm">ReLU</text>
  <line x1="422" y1="100" x2="536" y2="100" stroke="#2f5d8a" stroke-width="1.3" marker-end="url(#cg-f)"/>
  <text x="480" y="92" text-anchor="middle" class="sm">·W<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan> + b<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan></text>
  <line x1="602" y1="100" x2="676" y2="100" stroke="#2f5d8a" stroke-width="1.3" marker-end="url(#cg-f)"/>
  <text x="640" y="92" text-anchor="middle" class="sm">CE(·, y)</text>
  <rect x="105" y="22" width="90" height="30" rx="6" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <text x="150" y="42" text-anchor="middle">W<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan>, b<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan></text>
  <line x1="150" y1="52" x2="150" y2="78" stroke="#6a4c93" stroke-width="1" stroke-dasharray="5 4"/>
  <rect x="435" y="22" width="90" height="30" rx="6" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <text x="480" y="42" text-anchor="middle">W<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan>, b<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan></text>
  <line x1="480" y1="52" x2="480" y2="78" stroke="#6a4c93" stroke-width="1" stroke-dasharray="5 4"/>
  <text x="20" y="30" text-anchor="start" style="fill:#2f5d8a" font-weight="600">前向</text>
  <path d="M710,118 C710,150 570,150 570,120" fill="none" stroke="#b5651d" stroke-width="1.3" marker-end="url(#cg-b)"/>
  <text x="640" y="166" text-anchor="middle" class="sm">(p − onehot(y)) / B</text>
  <path d="M570,118 C570,150 390,150 390,120" fill="none" stroke="#b5651d" stroke-width="1.3" marker-end="url(#cg-b)"/>
  <text x="480" y="166" text-anchor="middle" class="sm">·W<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan><tspan dy="-5" font-size="0.78em">T</tspan><tspan dy="5">​</tspan></text>
  <path d="M390,118 C390,150 240,150 240,120" fill="none" stroke="#b5651d" stroke-width="1.3" marker-end="url(#cg-b)"/>
  <text x="315" y="166" text-anchor="middle" class="sm">⊙ 1[h<tspan dy="4" font-size="0.78em">pre</tspan><tspan dy="-4">​</tspan> &gt; 0]</text>
  <text x="20" y="168" text-anchor="start" style="fill:#b5651d" font-weight="600">反向</text>
  <text x="380" y="205" text-anchor="middle" class="sm">参数梯度：∂L/∂W<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan> = h<tspan dy="-5" font-size="0.78em">T</tspan><tspan dy="5">​</tspan> · ∂L/∂z，∂L/∂W<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan> = x<tspan dy="-5" font-size="0.78em">T</tspan><tspan dy="5">​</tspan> · ∂L/∂h<tspan dy="4" font-size="0.78em">pre</tspan><tspan dy="-4">​</tspan>，偏置的梯度对 batch 求和</text>
</svg>
<figcaption>式 (10) 的计算图。蓝色箭头是前向，每个箭头上写着这一步的运算；橙色箭头是反向，从损失开始逐个节点传回梯度，箭头下写着“把上游梯度乘以什么”得到这个节点的梯度，对应下表中 ∂L/∂z、∂L/∂h、∂L/∂h<sub>pre</sub> 三行；紫色是参数，它们的梯度由经过的那个节点的梯度算出。</figcaption>
</figure>

按链式法则从后往前，得到各个梯度（完整 Transformer 每一层的手写反向传播与缓存接口见[手写 GPT-2 反向传播第 3 节](/deep-learning/gpt2-backprop/#3-每一层的接口前向存缓存反向收梯度)与[第 4 节](/deep-learning/gpt2-backprop/#4-softmax--交叉熵)）。第一行最关键：对单个样本，记 $$p = \operatorname{softmax}(z_i)$$，把[式 (6)](#eq-6) 写成 $$-z_{i,y_i} + \log\sum_j e^{z_{ij}}$$ 后对 $$z_{ik}$$ 求导：第一项只在 $$k = y_i$$ 时有导数 $$-1$$；第二项的导数是 $$e^{z_{ik}}/\sum_j e^{z_{ij}} = p_k$$。合起来得到 $$p_k - \mathbb{1}[k = y_i]$$，即“预测概率减去 one-hot 标签”；再除以 $$B$$ 是因为损失对 batch 取了平均。

| 梯度 | 公式 | 说明 |
|---|---|---|
| $$\partial\mathcal{L}/\partial z$$ | $$(\operatorname{softmax}(z) - \text{onehot}(y))/B$$ | softmax + 交叉熵的梯度形式很简洁 |
| $$\partial\mathcal{L}/\partial W_2$$ | $$h^\top\,\partial\mathcal{L}/\partial z$$ | 线性层：权重梯度 = 输入转置 × 输出梯度 |
| $$\partial\mathcal{L}/\partial b_2$$ | 对 batch 求和 | |
| $$\partial\mathcal{L}/\partial h$$ | $$\partial\mathcal{L}/\partial z\;W_2^\top$$ | 线性层：输入梯度 = 输出梯度 × 权重转置 |
| $$\partial\mathcal{L}/\partial h_{\text{pre}}$$ | $$\partial\mathcal{L}/\partial h \odot \mathbb{1}[h_{\text{pre}} > 0]$$ | ReLU 只让正的位置通过梯度 |
| $$\partial\mathcal{L}/\partial W_1$$、$$\partial\mathcal{L}/\partial b_1$$ | $$x^\top\,\partial\mathcal{L}/\partial h_{\text{pre}}$$、对 batch 求和 | 和第二层同样的规则 |

表中 $$\text{onehot}(y)$$ 是把每个样本的标签写成 one-hot 后组成的 $$B \times K$$ 矩阵；$$\odot$$ 是逐元素相乘；$$\mathbb{1}[h_{\text{pre}} > 0]$$ 对 $$h_{\text{pre}}$$ 的每个元素判断是否大于 0，得到同形状的 0/1 矩阵（ReLU 的导数在正半轴是 1、负半轴是 0）。手写张量级反向传播有两条**形状法则**：(1) **矩阵乘法看维度对齐，就能写出转置**。对 $$z = h W_2$$（$$(B, d_{\text{hid}})\times(d_{\text{hid}}, K)\to(B, K)$$），$$\partial\mathcal{L}/\partial h$$ 必须与 $$h$$ 同形状 $$(B, d_{\text{hid}})$$，唯一能把 $$(B, K)$$ 和 $$(d_{\text{hid}}, K)$$ 乘成 $$(B, d_{\text{hid}})$$ 的组合就是 $$(\partial\mathcal{L}/\partial z)W_2^\top$$。(2) **前向哪里广播，反向就沿哪一维求和**。偏置 $$b$$ 前向被广播到 batch 的每一行，反向梯度就对 batch 维求和（`sum(0)`），保持梯度和原参数同形状。

手写的梯度公式要怎么确认没写错？常用**梯度检查**（gradient check）：把某个参数 $$\theta_j$$ 加、减一个很小的 $$\epsilon$$，用 $$\big(\mathcal{L}(\theta_j + \epsilon) - \mathcal{L}(\theta_j - \epsilon)\big)/2\epsilon$$ 近似这个偏导数（**有限差分**），再和公式算出的值比较。它要对每个参数各做两次前向，太慢，只用来检查。用两边各取一点的**中心差分**而不是单边的 $$\big(\mathcal{L}(\theta_j + \epsilon) - \mathcal{L}(\theta_j)\big)/\epsilon$$，是因为它更准：泰勒展开 $$\mathcal{L}(\theta_j \pm \epsilon) = \mathcal{L} \pm \epsilon\mathcal{L}' + \tfrac{\epsilon^2}{2}\mathcal{L}'' \pm \tfrac{\epsilon^3}{6}\mathcal{L}''' + \cdots$$，两式相减时二阶项抵消，误差是 $$O(\epsilon^2)$$，单边差分的误差是 $$O(\epsilon)$$。检查时要用 float64：$$\epsilon$$ 很小时分子是两个很接近的数相减，float32 只有约 7 位有效数字，舍入误差再除以 $$2\epsilon$$ 会被放大。下面的代码先用 NumPy 写出前向和反向，再分别和有限差分、PyTorch autograd 对照：

```python
# 默认 float64：双精度让后面有限差分的舍入误差足够小
rng = np.random.default_rng(0)
B, Din, H, K = 8, 5, 16, 3
x, y = rng.standard_normal((B, Din)), rng.integers(0, K, B)
W1, b1 = rng.standard_normal((Din, H)) * 0.5, np.zeros(H)
W2, b2 = rng.standard_normal((H, K)) * 0.5, np.zeros(K)

# ---------- NumPy：前向 + 手写反向 ----------
def forward_backward(W1, b1, W2, b2):
    h_pre = x @ W1 + b1                          # 式 (10)
    h = np.maximum(0, h_pre)
    z = h @ W2 + b2
    p = softmax(z)
    # p[np.arange(B), y]：每个样本取出真实类别的概率
    loss = -np.log(p[np.arange(B), y]).mean()
    # (softmax(z) - onehot(y)) / B；先 copy，避免改掉 p
    dz = p.copy(); dz[np.arange(B), y] -= 1; dz /= B
    # 输入转置 × 输出梯度；偏置对 batch 求和
    dW2, db2 = h.T @ dz, dz.sum(0)
    dh = dz @ W2.T                               # 输出梯度 × 权重转置
    # ReLU 的局部导数是 0/1 掩码：只有 h_pre > 0 的位置有梯度
    dh_pre = dh * (h_pre > 0)
    dW1, db1 = x.T @ dh_pre, dh_pre.sum(0)
    return loss, [dW1, db1, dW2, db2]

loss, grads = forward_backward(W1, b1, W2, b2)

# ---------- 对照 1：有限差分的数值梯度 ----------
# 中心差分 (L(θ+ε) - L(θ-ε)) / 2ε，截断误差是 O(ε²)
def numerical_grad(param, i, eps=1e-5):
    old = param.flat[i]
    param.flat[i] = old + eps; lp = forward_backward(W1, b1, W2, b2)[0]
    param.flat[i] = old - eps; lm = forward_backward(W1, b1, W2, b2)[0]
    param.flat[i] = old
    return (lp - lm) / (2 * eps)
print(max(abs(numerical_grad(W1, i) - grads[0].flat[i])   # ~1e-10
          for i in range(W1.size)))

# ---------- 对照 2：PyTorch autograd ----------
# 同一批 float64 数组包成叶子张量，backward 后逐个比较 .grad
P = [torch.tensor(a, requires_grad=True) for a in (W1, b1, W2, b2)]
h = (torch.tensor(x) @ P[0] + P[1]).relu()
F.cross_entropy(h @ P[2] + P[3], torch.tensor(y)).backward()
# 输出：~1e-17
print(max(np.abs(g - p.grad.numpy()).max() for g, p in zip(grads, P)))
```

**1. 数值示例：手算一步梯度下降**

最简单的“网络”只有一个参数 $$w$$：预测 $$\hat y = wx$$，损失是平方误差 $$\mathcal{L} = (wx - y)^2$$。取一个样本 $$x = 2$$、$$y = 3$$，初始 $$w = 0.5$$，学习率 $$\eta = 0.1$$：

1. **前向**：$$\hat y = 0.5 \times 2 = 1$$，损失 $$\mathcal{L} = (1 - 3)^2 = 4$$。
2. **反向**：由链式法则，$$\partial\mathcal{L}/\partial w = 2(wx - y)\cdot x = 2 \times (-2) \times 2 = -8$$。梯度为负，说明增大 $$w$$ 能让损失变小。
3. **更新**：$$w \leftarrow 0.5 - 0.1 \times (-8) = 1.3$$。

更新后的预测是 $$1.3 \times 2 = 2.6$$，损失降到 $$(2.6 - 3)^2 = 0.16$$。真实网络有成千上万个参数，每一步做的事情完全一样，只是梯度要用反向传播一次算出来（本节前面的 NumPy 实现）。

**2. 一个可以运行的最小例子**

用 PyTorch 重复上面的计算。`requires_grad=True` 让 PyTorch 记录计算过程，`backward()` 自动算出梯度：

```python
import torch

w = torch.tensor(0.5, requires_grad=True)
x, y = 2.0, 3.0
loss = (w * x - y) ** 2
loss.backward()                               # 反向：算出 ∂L/∂w
print(loss.item(), w.grad.item())             # 4.0 -8.0
with torch.no_grad():
    w -= 0.1 * w.grad                         # 更新：w ← w - η·梯度
print(f"{w.item():.2f} {((w * x - y) ** 2).item():.2f}")   # 1.30 0.16
```

#### 2.3.2 autograd 的几个行为

**autograd** 是 PyTorch 自动完成反向传播的机制：前向计算时记下计算图，调用 `backward()` 时沿图自动算出所有梯度，[第 2.3.1 节](#231-计算图和链式法则)手写的过程它都替我们做了（它的原理见[第 2.3.4 节](#234-从零实现一个最小的-autograd)）。下面几个行为在训练代码里经常用到：

- `requires_grad=True` 的张量参与的运算会被记录到计算图中；`loss.backward()` 把梯度写进各个**叶子张量**的 `.grad`。叶子张量指由用户直接创建、而不是由其他张量运算得到的张量，模型的参数都是叶子张量。
- **梯度是累加的**：连续调用两次 `backward()`，`.grad` 是两次之和。所以每步训练前要 `optimizer.zero_grad()`。[大规模训练第 3.3 节](/deep-learning/large-scale-training/#33-梯度累积)的梯度累积正是利用了这一点。
- `with torch.no_grad():` 内的运算不建图，推理和 EMA 更新时使用，省显存。
- `x.detach()` 返回一个共享数据、但切断梯度的张量。GAN 训练判别器时对生成的假图 `detach()`，就是不让判别器的损失把梯度传到生成器。

```python
w = torch.tensor(2.0, requires_grad=True)
(w * 3).backward(); (w * 3).backward()
print(w.grad)          # 6.0，不是 3.0
```

#### 2.3.3 梯度消失与爆炸

链式法则意味着深层网络第一层的梯度是很多个雅可比矩阵（[第 2.3.1 节](#231-计算图和链式法则)）的连乘。每一层若把梯度缩小一点，几十层后就接近 0（**梯度消失**）；若放大一点，就变成 `inf`（**梯度爆炸**）。sigmoid、tanh 在饱和区导数接近 0，是早期深层网络难训练的主要原因。例如 sigmoid 的导数是 $$\sigma(z)(1 - \sigma(z))$$，最大只有 0.25（在 $$z = 0$$ 处）；即使每一层都处在导数最大的位置，10 层连乘后也只剩 $$0.25^{10} \approx 10^{-6}$$。解决办法分散在后面几节：合适的初始化（[第 3.1 节](#31-参数初始化)）、残差连接（[第 4.2 节](#42-残差连接)）、归一化（[第 4.3 节](#43-归一化)），以及**梯度裁剪**：把所有参数的梯度拼成一个向量 $$g$$，总范数超过阈值 $$c$$ 时整体缩小，防止单步更新过大：

<span id="eq-11"></span>

$$
g \leftarrow g\cdot\min\!\Big(1,\ \frac{c}{\lVert g\rVert}\Big). \tag{11}
$$

其中 $$\lVert g\rVert = \sqrt{\sum_j g_j^2}$$ 是这个拼接向量的 L2 范数，即所有参数梯度的平方和再开方；$$c$$ 是阈值（常取 1.0）。$$\lVert g\rVert \le c$$ 时缩放系数是 1，梯度不变；超过时整体乘以 $$c/\lVert g\rVert$$，方向不变、总长度变成 $$c$$。

PyTorch 中写作 `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`，放在 `backward()` 之后、`optimizer.step()` 之前。它原地修改各参数的 `.grad`，返回裁剪前的总范数（训练时常把它记进日志，用来观察训练是否稳定）。

```python
# ---------- NumPy ----------
def clip_grad_norm(grads, c):                    # 式 (11)
    # 所有参数梯度拼成一个向量后的 L2 范数
    total = np.sqrt(sum((g ** 2).sum() for g in grads))
    scale = min(1.0, c / (total + 1e-6))
    return [g * scale for g in grads], total

# ---------- PyTorch ----------
gs = [np.random.randn(3, 4), np.random.randn(5)]
params = [torch.zeros(g.shape, dtype=torch.float64, requires_grad=True)
          for g in gs]
for p, g in zip(params, gs):
    p.grad = torch.tensor(g)
# 原地缩放 .grad，返回缩放前的范数
total_pt = torch.nn.utils.clip_grad_norm_(params, 1.0)
clipped, total = clip_grad_norm(gs, 1.0)
print(total, total_pt.item())                                # 相等
# 输出：0
print(max(np.abs(a - p.grad.numpy()).max() for a, p in zip(clipped, params)))
```

#### 2.3.4 从零实现一个最小的 autograd

autograd 背后的机制并不复杂，用一百行以内的 Python 就能写出一个能用的版本 [[13]](#ref-13)。这里只处理标量（每个节点是一个数），思路和 PyTorch 完全相同：

1. **前向时建图。** 每个运算（加、乘、tanh……）返回一个新节点 `out`，记住它由哪些节点（`_parents`）算出，并附上一个 `_backward` 函数，写明这个运算的局部导数，即[式 (9)](#eq-9) 里的 $$\partial y/\partial x$$。
2. **反向时按拓扑序调用。** `backward()` 先对计算图做**拓扑排序**：把节点排成一列，保证每个节点都排在算出它的那些输入节点之后。然后从损失开始倒着走，依次调用每个节点的 `_backward`，把 `out.grad`（损失对 `out` 的梯度）乘以局部导数，加到输入节点的 `.grad` 上。倒着走保证处理一个节点时，所有用到它的后续节点都已经把梯度传回来了。
3. **梯度用 `+=` 累加。** 一个节点可能被用到多次（下例中的 `x1`），它的梯度是每条路径传回的梯度之和。这也是 PyTorch 的 `.grad` 默认累加（[第 2.3.2 节](#232-autograd-的几个行为)）的原因。

```python
import math

class Value:
    """一个标量节点。data 是数值，grad 是 ∂L/∂(本节点)，
    _backward 负责把 grad 传给输入节点。"""
    def __init__(self, data, parents=()):
        self.data, self.grad = float(data), 0.0
        self._parents, self._backward = parents, lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def _backward():                         # ∂(a+b)/∂a = ∂(a+b)/∂b = 1
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():                         # ∂(ab)/∂a = b，∂(ab)/∂b = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def _backward():                         # tanh'(u) = 1 - tanh(u)²
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,))
        def _backward():                         # (e^u)' = e^u
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):                        # k 是普通数字
        out = Value(self.data ** k, (self,))
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    __radd__, __rmul__ = __add__, __mul__        # 支持 2 * a、1 + a
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)

    def backward(self):
        order, seen = [], set()
        # 拓扑排序：一个节点排在它的所有输入之后
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0                          # ∂L/∂L = 1
        # 从输出往输入走，每个节点的 grad 此时已经收齐
        for v in reversed(order):
            v._backward()

# ---------- 用 Value 搭一个"神经元"：L = tanh(w1·x1 + w2·x2 + b)·x1 ----
x1, x2 = Value(2.0), Value(-1.0)
w1, w2, b = Value(0.3), Value(-0.5), Value(0.1)
# x1 用了两次，它的梯度是两条路径之和
L = (w1 * x1 + w2 * x2 + b).tanh() * x1
L.backward()

# ---------- PyTorch ----------
t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True)
     for k, v in dict(x1=2.0, x2=-1.0, w1=0.3, w2=-0.5, b=0.1).items()}
Lt = torch.tanh(t["w1"] * t["x1"] + t["w2"] * t["x2"] + t["b"]) * t["x1"]
Lt.backward()
for name, v in dict(x1=x1, x2=x2, w1=w1, w2=w2, b=b).items():
    print(name, v.grad, t[name].grad.item())     # 两列相同
```

**把 `Value` 串成一个能训练的 MLP。** 有了这些节点，神经元、层、MLP 只是几行“把 `Value` 拼起来”的代码，不需要新的求导逻辑：

```python
import random

class Neuron:
    def __init__(self, n_in):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
    def __call__(self, x):                        # tanh(Σ w·x + b)
        return sum((wi * xi for wi, xi in zip(self.w, x)), self.b).tanh()

class Layer:
    def __init__(self, n_in, n_out):
        self.neurons = [Neuron(n_in) for _ in range(n_out)]
    def __call__(self, x):
        return [n(x) for n in self.neurons]

class MLP:
    def __init__(self, sizes):                    # 如 [3, 4, 4, 1]
        self.layers = [Layer(i, o) for i, o in zip(sizes, sizes[1:])]
        self.params = [p for l in self.layers for n in l.neurons for p in n.w + [n.b]]
    def __call__(self, x):
        for l in self.layers:
            x = l(x)
        return x[0]

random.seed(1)
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]
net = MLP([3, 4, 4, 1])
for step in range(20):
    loss = sum((net(x) - y) ** 2 for x, y in zip(xs, ys))   # 前向：平方误差
    for p in net.params:
        p.grad = 0.0                              # 反向之前必须清零
    loss.backward()
    for p in net.params:
        p.data -= 0.05 * p.grad                   # 梯度下降
    if step % 5 == 0 or step == 19:
        print(step, round(loss.data, 4))
# 输出：4.5167 → 0.3726 → 0.1225 → 0.069 → 0.0503（第 0、5、10、15、19 步）
```

20 步梯度下降，损失从 4.52 降到 0.05，闭环就是“前向建图 → 清零 → 反向 → 更新”四步，和 PyTorch 的训练循环（[第 5 章](#5-训练循环)）一一对应。**每步必须清零 `p.grad = 0.0`**，原因就是[第 2.3.2 节](#232-autograd-的几个行为)的“梯度是累加的”：`_backward` 里用的是 `+=`，上一步的梯度不清掉，就会叠加到这一步上。去掉那一行再跑同样的 20 步，会得到一串忽大忽小的更新（本例中第 10 步的损失反弹到 7.99），不再是在做梯度下降。

**计算图的粒度可以自由选择。** 上面的 `tanh` 是一个整体节点，局部导数 $$1 - t^2$$ 是我们手写的。也可以把它拆成更细的运算 $$\tanh(x) = \frac{e^{2x} - 1}{e^{2x} + 1}$$，只用 `exp`、加减乘和 `**-1` 来搭：

```python
a, b = Value(0.7), Value(0.7)
t1 = a.tanh()                                  # 整体节点
e = (b * 2).exp(); t2 = (e - 1) * (e + 1) ** -1   # 拆成 exp、加减、乘、倒数
t1.backward(); t2.backward()
print(t1.data - t2.data, a.grad - b.grad)      # 0.0、~1e-16：值和梯度都相同
```

两种写法的前向值与梯度在舍入误差内一致。这说明反向传播只要求**每个节点的局部导数是对的**，至于节点粒度是粗是细（一个 `tanh` 还是五个小运算）可以自由选择：粗粒度更快、更省内存，细粒度更灵活。PyTorch 里像 `softmax`、`LayerNorm` 这类常用组合，也是先拆成基本运算验证，再包成一个算子的。

PyTorch 的 autograd 在此基础上把节点换成张量，每个运算的 `_backward` 用矩阵形式写出（例如[第 2.3.1 节](#231-计算图和链式法则)表格里线性层的两条规则），再加上 GPU 实现，原理是一样的。

## 3. 让训练稳定有效

有了模型、损失和梯度，训练在原理上就能进行了，但实际中常常训练不动、训练得慢或者在新数据上表现差。本章讲三类应对办法：从哪里出发（第 3.1 节的初始化和诊断）、每一步怎么走（第 3.2 节的优化器和学习率），以及怎样防止只记住训练数据（第 3.3 节的正则化）。

### 3.1 参数初始化

训练开始前，网络的权重要先设成随机的初始值。初始值的尺度决定了信号和梯度在层与层之间是放大还是缩小，选得不好，深层网络一开始就训练不动。本节说明初始化该怎么选，以及“把某一层初始化为 0”这个在本站反复出现的技巧。

#### 3.1.1 为什么方差很重要

**方差** $$\operatorname{Var}(\cdot)$$ 衡量一个随机量偏离自己均值的程度，是“与均值之差的平方”的期望（平均值）；标准差是方差开方，可以理解为这个量的典型大小。初始化讨论的就是各层激活值的方差怎样随层数变化。

考虑一层线性变换 $$y = Wx$$（省略偏置；$$x \in \mathbb{R}^{d_{\text{in}}}$$ 是输入向量，$$y$$ 的第 $$i$$ 个分量是 $$y_i = \sum_j W_{ij}x_j$$）。若 $$x$$ 的各分量独立、均值为 0、方差为 $$v$$，$$W$$ 的元素独立、均值为 0、方差为 $$s^2$$，则输出每个分量是 $$d_{\text{in}}$$ 项乘积之和，方差是

<span id="eq-12"></span>

$$
\operatorname{Var}(y_i) = \sum_{j=1}^{d_{\text{in}}} \operatorname{Var}(W_{ij}x_j) = d_{\text{in}}\,s^2\,v. \tag{12}
$$

第一个等号用到“独立随机量之和的方差等于方差之和”，第二个等号用到“两个独立、均值为 0 的随机量之积的方差等于方差之积”：$$\operatorname{Var}(W_{ij}x_j) = \mathbb{E}[W_{ij}^2x_j^2] - \big(\mathbb{E}[W_{ij}]\,\mathbb{E}[x_j]\big)^2 = \mathbb{E}[W_{ij}^2]\,\mathbb{E}[x_j^2] = s^2 v$$（方差的基本运算性质见[数学基础第 4.2 节](/deep-learning/math-foundation/#42-方差和协方差)）。可见每经过一层，方差乘以 $$d_{\text{in}}\,s^2$$。要让信号在层与层之间既不放大也不缩小，需要 $$d_{\text{in}}\,s^2 \approx 1$$（再考虑激活函数的影响）。两种常用的初始化就是按这个思路定出权重方差（$$d_{\text{in}}$$、$$d_{\text{out}}$$ 是这一层的输入、输出维度，也叫 fan-in、fan-out）：

| 方法 | 权重方差 | 适用 |
|---|---|---|
| Xavier（Glorot）[[3]](#ref-3) | $$\frac{2}{d_{\text{in}} + d_{\text{out}}}$$ | tanh、sigmoid、线性 |
| Kaiming（He）[[3]](#ref-3) | $$\frac{2}{d_{\text{in}}}$$ | ReLU（ReLU 把一半的值置 0，方差减半，所以分子是 2） |

Xavier 的分母为什么是 $$d_{\text{in}} + d_{\text{out}}$$？前向要求 $$d_{\text{in}}\,s^2 = 1$$；反向传播时梯度经过 $$W^\top$$（[第 2.3.1 节](#231-计算图和链式法则)的表），同样的推导要求 $$d_{\text{out}}\,s^2 = 1$$。输入、输出维度不同时两者不能同时满足，Xavier 取折中 $$s^2 = 2/(d_{\text{in}} + d_{\text{out}})$$，也就是两个条件 $$1/d_{\text{in}}$$ 和 $$1/d_{\text{out}}$$ 的调和平均。

**为什么 ReLU 要取方差 $$2 / d_{\text{in}}$$。** 设第 $$\ell$$ 层的线性输出为 $$y_\ell = W_\ell x_\ell$$（偏置初始化为 0），其中输入 $$x_\ell = \operatorname{ReLU}(y_{\ell-1})$$ 是上一层经过 ReLU 后的激活。注意 $$x_\ell \ge 0$$，它的均值**不再为 0**，不能直接套用“零均值独立变量乘积的方差等于方差之积”，而要改用二阶矩：因为 $$W_{\ell,ij}$$ 均值为 0 且与 $$x_{\ell,j}$$ 独立，有 $$\mathbb{E}[W_{\ell,ij} x_{\ell,j}] = 0$$，于是

$$
\begin{aligned}
\operatorname{Var}(y_{\ell,i})
&= \sum_{j=1}^{d_{\text{in}}} \operatorname{Var}(W_{\ell,ij} x_{\ell,j})
 = \sum_{j=1}^{d_{\text{in}}} \mathbb{E}\big[W_{\ell,ij}^2 x_{\ell,j}^2\big] \\
&= d_{\text{in}}\,\operatorname{Var}(W_{\ell,ij})\,\mathbb{E}\big[x_{\ell,j}^2\big].
\end{aligned}
$$

若上一层权重 $$W_{\ell-1}$$ 服从关于 0 对称的分布且偏置为 0，则 $$y_{\ell-1,j}$$ 关于 0 对称且均值为 0。ReLU 把负半轴全部置 0、正半轴原样保留，因此 $$x_{\ell,j}^2 = \max(0, y_{\ell-1,j})^2$$ 的期望恰好只保留了原来二阶矩的一半：

$$
\begin{aligned}
\mathbb{E}\big[x_{\ell,j}^2\big]
&= \frac{1}{2}\,\mathbb{E}\big[y_{\ell-1,j}^2\big]
 = \frac{1}{2}\,\operatorname{Var}(y_{\ell-1,j}), \\
\operatorname{Var}(y_{\ell,i})
&= \left(\frac{1}{2}\,d_{\text{in}}\,s^2\right)\operatorname{Var}(y_{\ell-1,j}).
\end{aligned}
$$

令层间方差保持不变，即 $$\frac{1}{2}\,d_{\text{in}}\,s^2 = 1$$，就得到前向方差保持条件 $$s^2 = 2 / d_{\text{in}}$$（同理，令反向梯度方差不变得到 $$s^2 = 2 / d_{\text{out}}$$）。如果把 Xavier 的 $$s^2 = 2 / (d_{\text{in}} + d_{\text{out}}) = 1/d$$ 用在 ReLU 网络里，每层方差都会乘以 $$1/2$$，经过 30 层后标准差缩小约 $$2^{-15} \approx 3 \times 10^{-5}$$——这正是下面 30 层实验表里 Xavier 配 ReLU 得到 `2e-5` 的直接原因。

`nn.Linear` 和 `nn.Conv2d` 的默认初始化是一种均匀分布的 Kaiming 变体：权重服从 $$[-1/\sqrt{d_{\text{in}}},\ 1/\sqrt{d_{\text{in}}}]$$ 上的均匀分布（卷积的 $$d_{\text{in}}$$ 是 $$C_{\text{in}}k^2$$），方差是 $$1/(3d_{\text{in}})$$（区间 $$[-a, a]$$ 上均匀分布的方差是 $$a^2/3$$），比 Kaiming 的 $$2/d_{\text{in}}$$ 小。网络不太深、又有残差和归一化时，这点差别影响不大，大多数情况下不需要手动改。

下面让 4096 个随机输入穿过 30 层宽度 512 的网络，看最后一层激活值的标准差（理想情况保持在 1 的量级）。$$\mathcal{N}(0, s^2)$$ 表示均值为 0、方差为 $$s^2$$ 的正态分布：

| 初始化 | tanh | ReLU |
|---|---|---|
| $$\mathcal{N}(0, 0.01^2)$$ | 4e-20（消失） | 1e-24（消失） |
| $$\mathcal{N}(0, 1)$$ | 0.98（全部饱和在 ±1） | 7e35（爆炸） |
| Xavier | 0.14 | 2e-5（对 ReLU 偏小） |
| Kaiming | 0.56 | 0.70 |

$$\mathcal{N}(0,1)$$ 配 tanh 时标准差看起来正常，其实是几乎所有值都被压到了 ±1，此时梯度接近 0，同样训练不动。

```python
rng = np.random.default_rng(0)
# n 个输入穿过 L 层宽度 d 的网络
def final_std(std_of, act, L=30, d=512, n=4096):
    h = rng.standard_normal((n, d))
    for _ in range(L):
        W = rng.standard_normal((d, d)) * std_of(d)   # 权重 ~ N(0, s²)
        h = act(h @ W)
    return h.std()

inits = {"N(0, 0.01²)": lambda d: 0.01,
         "N(0, 1)":     lambda d: 1.0,
         "Xavier":      lambda d: np.sqrt(2 / (d + d)),   # 2/(d_in+d_out)
         "Kaiming":     lambda d: np.sqrt(2 / d)}         # 方差 2/d_in
with np.errstate(over="ignore", invalid="ignore"):
    for name, std_of in inits.items():
        t, r = final_std(std_of, np.tanh), final_std(std_of, relu)
        print(f"{name:12s} tanh {t:.2g}   relu {r:.2g}")

# ---------- PyTorch：内置的初始化函数，标准差和上面的公式一致 ----------
# 形状 (d_out, d_in)，fan_in = 512
w = torch.empty(512, 512)
print(nn.init.xavier_normal_(w).std().item(), np.sqrt(2 / 1024))
print(nn.init.kaiming_normal_(w, nonlinearity="relu").std().item(),
      np.sqrt(2 / 512))
```

#### 3.1.2 零初始化：让新模块从“什么都不做”开始

在已经训练好的网络上加一个新分支时，常把**分支的最后一层初始化为 0**，于是训练开始时新分支的输出为 0，整个网络和原来完全一样，训练从一个已知良好的起点出发。本站的几个例子：

- [DiT 第 5.4 节](/deep-learning/dit/#54-adaln-zero每个-block-从恒等映射开始)的 adaLN-Zero：每个 block 的门控系数初始化为 0，block 一开始是恒等映射。
- [ControlNet 第 4.3 节](/deep-learning/controlnet/#43-为什么要零初始化)的零卷积：控制分支一开始对冻结的 U-Net 没有任何影响。
- [LoRA](/deep-learning/lora/) 的 $$B = 0$$：$$\Delta W = BA$$ 一开始为 0。

注意不能把**所有**层都初始化为 0：同一层的神经元（每个输出分量）会得到完全相同的梯度，更新后仍然相同，永远保持一样，相当于整层只有一个神经元，这叫对称性无法打破。随机初始化的作用之一就是让每个神经元一开始各不相同。上面几个例子都只对最后一层置零，前面的层仍是随机初始化，所以梯度可以流动，见 [ControlNet 第 4.4 节](/deep-learning/controlnet/#44-全零的权重为什么还能学)。

#### 3.1.3 训练前的初始损失检查与训练中诊断

初始化好不好，不用等训练很久才知道。Karpathy 的 makemore 系列把它总结成几条几乎零成本的检查，每条都能在训练开始的几十步内发现问题 [[14]](#ref-14)。下面用一个合成字符语料（$$V = 27$$ 个字符，上下文 3 个字符，Embedding + 100 个 tanh 隐单元，脚本 `z2h_diagnostics.py`）演示。

**1. 初始损失校验（曲棍球杆曲线）。** 网络刚初始化时还什么都没学，最合理的预测是对 $$V$$ 个类别均匀猜测，期望的初始损失就是

$$
\mathcal{L}_0 = -\ln\frac1V = \ln V,\qquad V = 27:\ \ln 27 = 3.296.
$$

如果第 0 步的损失远大于这个值，说明初始 logits 就很极端，网络一开始是在“自信地乱猜”。原因通常是输出层权重太大：logits 的数值很大，softmax 几乎是 one-hot，猜错的样本损失可以高达几十。此时前几百步的梯度下降全部花在把 logits 压回 0 附近，损失曲线先陡降再平缓，像一根曲棍球杆，这段时间完全是浪费。本例中输出层权重为标准正态时，初始损失是 15.2，前 50 步平均 9.50，要到约 400 步才追上均匀基准；把输出层权重乘 0.01、偏置置 0 之后，初始损失是 3.299，前 50 步平均 3.25，从第一步起就在真正地学习。

解法一句话：**输出层权重缩小（乘 0.1 或 0.01），偏置置 0**，让初始 logits 接近 0（这与[第 3.1.2 节](#312-零初始化让新模块从什么都不做开始)“最后一层置零”的想法相通）。

**2. 激活直方图与死神经元。** 在隐藏层用 tanh 时，每一层都要看激活值的分布，因为 tanh 的反向是

$$
\frac{\partial t}{\partial u} = 1 - t^2 .
$$

激活落到 $$\pm 1$$ 附近时 $$1 - t^2 \approx 0$$，梯度被乘上一个接近 0 的数，这一层学不动，这叫**饱和**。如果某个神经元对几乎所有样本都饱和（把“样本 × 神经元”的饱和情况画成黑白矩阵，就是一整列全白），它的参数几乎收不到梯度，叫**死神经元**。下图 (b) 在 6 层、宽度 100 的 tanh 网络的最后一层比较两种初始化：权重过大时（权重标准差放大 8 倍，再加较大的偏置）83% 的激活值落在 $$\lvert t\rvert > 0.97$$ 里，32% 的神经元对 90% 以上的样本都饱和，平均 $$1 - t^2$$ 只有 0.082；用 tanh 的 Kaiming 增益（$$5/3$$）时，激活分布铺满整个区间，饱和只占 6%，没有死神经元，平均 $$1 - t^2$$ 是 0.568。直方图呈 U 形（两端堆积）就是警告信号。

**3. 逐层梯度分布与 `update/data`。** 光看激活还不够，还要看**参数更新相对参数本身有多大**。对每个权重矩阵，计算

$$
r = \log_{10}\frac{\eta\cdot\operatorname{std}(\text{grad})}{\operatorname{std}(\text{data})}
$$

其中 $$\eta$$ 是学习率，分子是这一步更新量的典型大小，分母是参数本身的典型大小。经验上 $$r \approx -3$$（即每步更新约是参数的千分之一）比较健康：$$r$$ 明显低于 $$-3$$ 说明学得太慢，学习率偏小；明显高于 $$-3$$（比如 $$-1$$）说明每步改动了参数的百分之十，学习率偏大，容易震荡。更重要的是**各层是否同一节奏**：如果某一层的 $$r$$ 比别的层高或低一两个数量级，说明初始化缩放不一致，该层要么在飞速变化，要么几乎不动。图 (c) 用 `lr = 0.1` 训练 300 步：四个隐藏层的 $$r$$ 都从约 $$-3.3$$ 升到 $$-2.5$$ 附近，节奏基本一致；输出层是例外，它的 $$r$$ 从 $$-0.7$$ 缓慢降到 $$-1.5$$，比其他层高一个数量级以上，这是因为输出层初始权重被刻意缩小了（乘 0.1），权重本身的 std 很小，同样大小的更新就显得很大，训练一段时间后会随权重变大而回落。这种“差别”正是诊断想发现的信号：它告诉我们哪一层的缩放不匹配。

<figure>
<img src="/deep-learning/assets/nn-basics/init_and_saturation_diag.png" alt="初始损失、激活饱和与 update/data 诊断三联图">
<figcaption>三项训练前后的诊断（图内为英文标签）。(a) 输出层权重过大时，初始损失为 15.2，远高于均匀猜测的基准 3.30，曲线呈曲棍球杆形；缩小输出层并把偏置置 0 后，从第一步起就贴着基准下降。(b) 6 层 tanh 网络最后一层的激活直方图（纵轴为对数）：权重过大时两端堆积、83% 饱和、32% 的神经元近乎死亡；Kaiming 增益下分布铺开，饱和仅 6%。(c) 各层 log10(update/data) 随训练步数的变化，虚线是 1e-3（即 -3.0）参考线：四个隐藏层节奏一致、接近 -3 到 -2.5，输出层偏高。</figcaption>
</figure>

这些检查在代码里只需要几行（不需要任何额外工具）：

```python
loss0 = F.cross_entropy(model(x_batch), y_batch)            # 检查 1：应当 ≈ ln V
sat = (h.abs() > 0.97).float().mean()                       # 检查 2：某层 tanh 激活的饱和比例
ratio = [((lr * p.grad.std()) / p.data.std()).log10().item() # 检查 3：每个参数的 update/data
         for p in model.parameters() if p.ndim == 2]
```

三项检查的共同思路是：**在训练真正开始前，先用一两个 batch 验证“应该成立的数字”是否成立**：初始损失是 $$\ln V$$，激活不饱和，`update/data` 约 1e-3。BatchNorm 能让这些检查对初始化的缩放不那么敏感，但代价见[第 4.3.1 节](#431-四种归一化)。

### 3.2 优化器与学习率

**优化器**根据梯度更新参数，**学习率**决定每一步走多远。本节从最简单的 SGD 讲到现在的默认选择 AdamW，再介绍学习率调度、EMA，最后用一个小实验比较几种优化器。

#### 3.2.1 从 SGD 到 AdamW

**1. SGD**（stochastic gradient descent，随机梯度下降）是最基本的优化器：每步随机取一小批数据（mini-batch），算出损失对参数的梯度 $$g$$，沿负梯度方向走一小步。“随机”指梯度是用随机抽取的一小批数据估计的，而不是用全部数据：

<span id="eq-13"></span>

$$
\theta \leftarrow \theta - \eta\,g. \tag{13}
$$

其中 $$\theta$$ 是全部参数，$$g = \partial\mathcal{L}/\partial\theta$$ 是在当前 mini-batch 上算出的梯度（与 $$\theta$$ 同形状），$$\eta$$ 是学习率（例如 0.1 或 1e-3），$$\leftarrow$$ 表示用右边的结果更新 $$\theta$$。

**2. 动量**（momentum）：用过去各步梯度按比例衰减后的累加代替当前梯度，减小震荡、加快在一致方向上的移动：

<span id="eq-14"></span>

$$
\begin{aligned}
m &\leftarrow \beta m + g, \\
\theta &\leftarrow \theta - \eta\,m.
\end{aligned} \tag{14}
$$

其中 $$m$$ 叫**动量缓冲**（与 $$\theta$$ 同形状，初始为 0），它累积了过去各步的梯度，越早的梯度权重越小；$$\beta \in [0, 1)$$ 是动量系数，常用 0.9，$$\beta = 0$$ 时就是普通 SGD。梯度方向在各步之间来回变化时，正负相互抵消；方向一致时不断累加，步子越走越大。[式 (14)](#eq-14) 是 PyTorch `torch.optim.SGD` 的写法，$$g$$ 前面没有 $$1 - \beta$$，所以 $$m$$ 是带衰减的累加而不是平均：梯度一直为 $$g$$ 时，$$m$$ 趋于 $$g/(1 - \beta)$$（$$\beta = 0.9$$ 时是 $$10g$$）。它和下面 Adam 的一阶矩（指数滑动平均）只差一个常数因子 $$1/(1 - \beta)$$，这个因子相当于并进了学习率。

**3. Adam**（adaptive moment estimation，自适应矩估计）[[4]](#ref-4) 同时维护梯度的一阶矩 $$m$$ 和二阶矩 $$v$$，每个参数的步长按自己梯度的大小自适应缩放：

<span id="eq-15"></span>

$$
\begin{aligned}
m &\leftarrow \beta_1 m + (1 - \beta_1)\,g, & v &\leftarrow \beta_2 v + (1 - \beta_2)\,g^2,\\
\hat m &= m/(1 - \beta_1^t), & \hat v &= v/(1 - \beta_2^t),\\
\theta &\leftarrow \theta - \eta\,\hat m/(\sqrt{\hat v} + \epsilon).
\end{aligned} \tag{15}
$$

其中 $$m$$ 是梯度的滑动平均，叫**一阶矩**（梯度的均值估计）；$$v$$ 是梯度逐元素平方 $$g^2$$ 的滑动平均，叫**二阶矩**（梯度大小的估计）；两者都与 $$\theta$$ 同形状、初始为 0。$$\beta_1, \beta_2$$ 是两者的衰减系数，常用 $$\beta_1 = 0.9$$，$$\beta_2 = 0.999$$；$$t$$ 是当前的步数（从 1 开始），$$\beta_1^t$$ 是 $$\beta_1$$ 的 $$t$$ 次方；$$\epsilon$$ 是防止除以 0 的小常数（常用 1e-8）；平方、开方和除法都是逐元素的。

更新量 $$\hat m/\sqrt{\hat v}$$ 相当于把每个参数的梯度除以它自己的典型大小，所以每个参数每步移动的距离都在 $$\eta$$ 的量级，和梯度的绝对大小无关。$$\hat m, \hat v$$ 是**偏差修正**：$$m, v$$ 从 0 开始，前几步会偏小。把递推展开，$$m_t = (1 - \beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k$$；若各步梯度的期望都是 $$\mathbb{E}[g]$$，由等比数列求和，$$\mathbb{E}[m_t] = (1 - \beta_1)\cdot\frac{1 - \beta_1^t}{1 - \beta_1}\,\mathbb{E}[g] = (1 - \beta_1^t)\,\mathbb{E}[g]$$，所以除以 $$1 - \beta_1^t$$ 正好补回来，$$v$$ 同理。例如第 1 步 $$m_1 = 0.1\,g_1$$，修正后 $$\hat m_1 = g_1$$。$$t$$ 很大时 $$\beta^t \to 0$$，修正就不再起作用。

**4. AdamW**（Adam with decoupled weight decay）[[4]](#ref-4)：weight decay（每步把参数乘以略小于 1 的数，防止权重过大）如果写成“在梯度上加 $$\lambda\theta$$”，在 Adam 里会被 $$\sqrt{\hat v}$$ 一起缩放，效果不对。AdamW 把它和梯度更新**解耦**，每步在 Adam 更新之外单独做一次

<span id="eq-16"></span>

$$
\theta \leftarrow \theta - \eta\lambda\theta. \tag{16}
$$

其中 $$\lambda$$ 是 weight decay 系数（常用 0.01 到 0.1），每步把参数缩小为原来的 $$1 - \eta\lambda$$ 倍。weight decay 和“L2 正则”的关系见[第 3.3.2 节](#332-正则化l2-与-l1)。

**为什么 weight decay 必须和自适应学习率解耦。** 把 L2 正则项 $$\tfrac{\lambda}{2}\lVert\theta\rVert^2$$ 直接加进损失里（**Adam + L2**）时，进入 Adam 的梯度变成 $$g_t^{\text{L2}} = g_t + \lambda\theta_t$$。把一阶矩拆成数据梯度和正则项两部分的滑动平均（记 $$\tilde\theta_t$$ 为 $$\theta$$ 的滑动平均，暂略去偏差修正因子），单步更新写成

$$
\begin{aligned}
\text{Adam + L2：}\quad \theta_{t+1}
&= \theta_t - \eta\,\frac{m_t + \lambda\tilde\theta_t}{\sqrt{v_t^{\text{L2}}} + \epsilon}
 = \theta_t - \underbrace{\frac{\eta\lambda}{\sqrt{v_t^{\text{L2}}} + \epsilon}}_{\text{随历史梯度变化的衰减率}}\tilde\theta_t - \eta\,\frac{m_t}{\sqrt{v_t^{\text{L2}}} + \epsilon}, \\
\text{AdamW：}\quad \theta_{t+1}
&= (1 - \eta\lambda)\,\theta_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.
\end{aligned}
$$

两者的关键差异就在衰减系数里多出来的分母 $$\sqrt{v_t^{\text{L2}}} + \epsilon$$：

1. **衰减力度被梯度尺度扭曲**：历史梯度大的参数（$$\sqrt{v_{t,i}}$$ 大），L2 惩罚反而被缩得很小；历史梯度小的参数（$$\sqrt{v_{t,i}}$$ 小），反而承受远超预期的衰减。这违背了“对所有权重施加统一收缩”的正则初衷。
2. **超参数 $$\eta$$ 与 $$\lambda$$ 耦合**：在 AdamW 中，每个参数每步都精确按统一比例 $$1 - \eta\lambda$$ 收缩，与各自的梯度尺度无关，调节学习率调度 $$\eta(s)$$ 和正则强度 $$\lambda$$ 时彼此干扰小得多，因此在 Transformer 与扩散模型上泛化明显更稳 [[4]](#ref-4)。

这是现在训练 Transformer 和扩散模型的默认优化器。Adam 为每个参数多存 $$m$$、$$v$$ 两份状态，这是大模型优化器状态占显存的主要原因（[大规模训练第 3.1 节](/deep-learning/large-scale-training/#31-显存账本)）。

下面用 NumPy 写出带动量的 SGD 和 AdamW，把同一串随机梯度分别交给它们和 `torch.optim`，参数轨迹完全一致：

```python
# ---------- NumPy ----------
class SGD:                                       # PyTorch 默认的无阻尼动量
    def __init__(self, lr, momentum=0.0):
        # m 从标量 0 开始，第一步与 g 相加时自动广播成 g 的形状
        self.lr, self.beta, self.m = lr, momentum, 0.0
    def step(self, theta, g):
        # 式 (14)；momentum=0 时就是式 (13)
        self.m = self.beta * self.m + g
        return theta - self.lr * self.m

class AdamW:                                     # weight_decay=0 时就是 Adam
    def __init__(self, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        self.lr, self.eps, self.wd = lr, eps, weight_decay
        self.b1, self.b2 = betas
        self.m = self.v = 0.0
        self.t = 0
    def step(self, theta, g):
        self.t += 1                                 # 步数 t 从 1 开始
        # 式 (16)：解耦的 weight decay，先于自适应的一步，且不进入 m、v
        theta = theta - self.lr * self.wd * theta
        # 式 (15)：一阶矩
        self.m = self.b1 * self.m + (1 - self.b1) * g
        # 二阶矩（逐元素平方）
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        # 偏差修正：m、v 从 0 开始，前几步偏小
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

# ---------- 对照：同一串梯度，分别交给 NumPy 版和 torch.optim ----------
theta0, grads = np.random.randn(10), [np.random.randn(10) for _ in range(20)]
pairs = [(SGD(0.1, momentum=0.9),
          lambda p: torch.optim.SGD([p], lr=0.1, momentum=0.9)),
         (AdamW(1e-2, weight_decay=0.1),
          lambda p: torch.optim.AdamW([p], lr=1e-2, weight_decay=0.1))]
for ours, make_theirs in pairs:
    theta, p = theta0.copy(), torch.tensor(theta0, requires_grad=True)
    theirs = make_theirs(p)
    for g in grads:
        theta = ours.step(theta, g)
        p.grad = torch.tensor(g); theirs.step()
    # 输出：~1e-16，20 步之后仍只差 float64 舍入，每一步的更新顺序和官方实现一致
    print(type(ours).__name__, np.abs(theta - p.detach().numpy()).max())
```

#### 3.2.2 学习率调度

学习率是最重要的超参数，而且训练过程中不必固定不变。**学习率调度**（schedule）规定学习率随训练步数怎样变化。最常用的调度是 **warmup + 余弦衰减**：前几百到几千步从 0 线性升到最大值，之后按余弦曲线降到 0（或一个很小的值）。warmup 的作用是在训练初期、Adam 的二阶矩估计还不准时避免步长过大。

<span id="eq-17"></span>

$$
\eta(s) = \begin{cases}\eta_{\max}\cdot\dfrac{s}{s_{\text{warm}}}, & s < s_{\text{warm}}\\[2mm] \eta_{\max}\cdot\dfrac12\Big(1 + \cos\big(\pi\,\dfrac{s - s_{\text{warm}}}{S - s_{\text{warm}}}\big)\Big), & s \ge s_{\text{warm}}\end{cases} \tag{17}
$$

其中 $$s$$ 是当前训练步数，$$\eta(s)$$ 是第 $$s$$ 步用的学习率，$$\eta_{\max}$$ 是最大学习率，$$s_{\text{warm}}$$ 是 warmup 的步数，$$S$$ 是总步数。余弦那一段里，分数 $$\frac{s - s_{\text{warm}}}{S - s_{\text{warm}}}$$ 从 0 增长到 1，$$\cos$$ 从 1 降到 $$-1$$，整个括号乘以 $$\frac12$$ 后从 1 平滑地降到 0。

<figure>
<img src="/deep-learning/assets/nn-basics/warmup-cosine.png" alt="warmup 加余弦衰减的学习率曲线" style="max-width:520px">
<figcaption>总共 1000 步、warmup 100 步、最大学习率 1e-3 的调度曲线。</figcaption>
</figure>

```python
import math

def lr_at(step, total=1000, warm=100, base=1e-3):       # 式 (17)
    if step < warm:
        # 从第 0 步开始，所以用 step+1
        return base * (step + 1) / warm
    progress = (step - warm) / (total - warm)            # 0 → 1
    return base * 0.5 * (1 + math.cos(math.pi * progress))

# ---------- PyTorch：LambdaLR 返回的是"相对 base 学习率的倍数" ----------
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1e-3)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / 1e-3)
lrs = []
for s in range(1000):
    lrs.append(opt.param_groups[0]["lr"])
    # 每个训练步调用一次 sched.step()
    opt.step(); sched.step()
print(max(abs(a - lr_at(s)) for s, a in enumerate(lrs)))   # ~1e-19
```

**学习率扫描（learning rate range test，LR range test）。** 最大学习率 $$\eta_{\max}$$ 怎么定？一个只需跑一遍的办法：让学习率从很小（如 $$10^{-3}$$）按**指数**增长到很大（如 $$10$$），每步用当前学习率训练一个 batch，记录损失，画“$$\log_{10}\eta$$ 对损失”的曲线。曲线通常有三段：学习率太小时损失几乎不动；进入合适区间后损失明显下降；学习率过大后损失开始震荡，随后爆炸。取损失最低点**稍靠左**（大约低半个到一个数量级）作为 $$\eta_{\max}$$ 的量级，因为扫描时学习率每步在变，最低点已经在发散的边缘，不适合直接拿来长期训练。用对数轴是因为合适的学习率只能确定到数量级，线性网格会把几乎所有点浪费在太大的区间。

<figure>
<img src="/deep-learning/assets/nn-basics/lr_range_and_bigram.png" alt="学习率扫描与 bigram 等价性两联图">
<figcaption>(a) 在上一节的小 MLP 上，学习率从 1e-3 指数增长到 10、共 1000 步（图内为英文标签）：损失从 3.30 缓慢下降，降到一半的位置约在 lr = 0.09，最低点 2.86 约在 lr = 0.86，之后迅速发散。绿色区间是下降明显的合适范围，实际取 0.1 到 0.3 的量级。(b) 第 2.2.2 节的 bigram 计数法与单层神经网络：网络的 NLL 与计数法之差随梯度下降步数线性地下降到 1e-10，概率矩阵的最大误差降到 4e-6；两者的 NLL 都是 3.1768。</figcaption>
</figure>

训练中也可以用[第 3.1.3 节](#313-训练前的初始损失检查与训练中诊断)的 `update/data` 交叉验证扫描得到的学习率：选定的学习率下各层 $$r$$ 应在 $$-3$$ 附近，而不是 $$-1$$。

#### 3.2.3 EMA：参数的滑动平均

**EMA**（exponential moving average，指数滑动平均）是训练时另存的一份“平滑版”参数。它不参与梯度计算，每步按下式向当前参数靠近一点：

<span id="eq-18"></span>

$$
\theta_{\text{EMA}} \leftarrow \mu\,\theta_{\text{EMA}} + (1 - \mu)\,\theta, \qquad \mu \approx 0.999 \sim 0.9999. \tag{18}
$$

其中 $$\theta$$ 是优化器刚更新完的当前参数，$$\theta_{\text{EMA}}$$ 是另存的平滑参数（训练开始时复制一份 $$\theta$$），$$\mu$$ 是衰减系数：每步保留旧值的 $$\mu$$，再混入当前值的 $$1 - \mu$$。$$\theta_{\text{EMA}}$$ 相当于最近约 $$1/(1 - \mu)$$ 步参数的平均，抹平了 SGD 噪声带来的抖动：把递推展开，$$k$$ 步之前的参数的权重是 $$(1 - \mu)\mu^k$$，按等比数列衰减，所有权重加起来是 1；由 $$\mu^{1/(1-\mu)} \approx e^{-1}$$，权重降到最新一步的 $$1/e$$ 大约需要 $$1/(1 - \mu)$$ 步，$$\mu = 0.999$$ 时就是最近约 1000 步。扩散模型几乎都用 EMA 权重做采样，效果明显好于最后一步的原始权重。

```python
ema = copy.deepcopy(model).eval().requires_grad_(False)
@torch.no_grad()
def ema_update(ema, model, mu=0.999):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(mu).add_(pm, alpha=1 - mu)
```

#### 3.2.4 小实验：三种优化器

在一个三分类的二维螺旋数据集上，用 4 层带残差的 MLP 比较 SGD、SGD + 动量和 Adam，各训练 1500 步（batch 128）。

<figure>
<img src="/deep-learning/assets/nn-basics/optimizers.png" alt="SGD、动量和 Adam 在螺旋数据上的训练损失" style="max-width:620px">
<figcaption>三种优化器都能把这个小问题训练好（验证准确率 0.98–0.99）。Adam 用默认学习率 1e-3 就能工作，SGD 需要把学习率调到 0.1 左右。</figcaption>
</figure>

这个结果说明的是：在小而简单的问题上，各优化器差别不大，**调对学习率比选哪个优化器更重要**。Adam 的优势主要在于对学习率不那么敏感、不同参数的梯度尺度差异很大时（例如 Transformer 的嵌入层和注意力层）依然稳定，这正是大模型都用 AdamW 的原因。

### 3.3 正则化与 train / eval 模式

训练的目的不是在训练集上取得低损失，而是让模型在没见过的数据上也表现好。本节先说明过拟合是什么，再介绍防止过拟合的各种方法（统称正则化）：L2 / L1 正则、dropout 和其他常用手段，最后说明 dropout 等层为什么要区分训练模式和推理模式。

#### 3.3.1 欠拟合、过拟合与泛化

模型在训练集上的误差叫**训练误差**，在没参与训练的新数据上的误差叫**泛化误差**，实际中用验证集上的误差（**验证误差**）来估计它。两者对比，可以分出三种情况：

- **欠拟合**（underfitting）：训练误差和验证误差都高。模型太简单，或者训练得不够，连训练数据的规律都没学到。
- **过拟合**（overfitting）：训练误差很低，验证误差明显更高。模型把训练数据里的噪声和偶然细节也“背”了下来，这些细节在新数据上并不成立。
- **泛化良好**：两者都低，而且相差不大。

模型的参数越多、训练数据越少，越容易过拟合。下面是一个最小的例子：真实函数是 $$\sin(2\pi x)$$，只有 10 个带噪声的训练点，用 9 次多项式 $$\hat y = \theta_0 + \theta_1 x + \dots + \theta_9 x^9$$ 去拟合（10 个参数 $$\theta_0, \dots, \theta_9$$，和训练点一样多）。

<figure>
<img src="/deep-learning/assets/nn-basics/overfit.png" alt="9 次多项式拟合 10 个点：不加正则时剧烈震荡，λ 很小时贴近真实函数，λ 很大时几乎是一条直线">
<figcaption>不加正则（λ = 0，橙色）的多项式穿过了每一个训练点，但在点之间剧烈震荡，这是过拟合；加一点 L2 正则（λ = 1e-6，蓝色；λ 是正则化强度，见第 3.3.2 节）后曲线接近真实函数；正则太强（λ = 1，绿色）时曲线几乎是平的，这是欠拟合。</figcaption>
</figure>

#### 3.3.2 正则化：L2 与 L1

**正则化**（regularization）泛指为了降低泛化误差（而不是训练误差）而对模型或训练过程所做的修改 [[1]](#ref-1)。注意它和[第 4.3 节](#43-归一化)的**归一化**（normalization）是两回事：归一化是网络里的一种层，把激活值调整到固定的均值和方差；正则化是防止过拟合的一类方法。两个词的中文都带“化”，英文完全不同。

最直接的正则化是在损失里加一项**惩罚项**，惩罚过大的参数：

$$
\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{data}}(\theta) + \lambda\,R(\theta).
$$

其中 $$\mathcal{L}_{\text{data}}$$ 是原来的损失（如交叉熵、MSE），衡量对训练数据拟合得好不好；$$R(\theta)$$ 是惩罚项，只和参数有关，参数越大它越大；$$\lambda \ge 0$$ 是正则化强度，一个超参数，$$\lambda = 0$$ 就是不加正则，$$\lambda$$ 越大越偏向小参数。最常用的两种惩罚项是：

| 名称 | $$R(\theta)$$ | 对梯度的影响 | 效果 |
|---|---|---|---|
| **L2 正则**（ridge） | $$\tfrac12\lVert\theta\rVert^2 = \tfrac12\sum_j \theta_j^2$$ | 梯度多出 $$\lambda\theta$$ | 所有参数都被均匀地压小，但很少恰好为 0 |
| **L1 正则**（lasso） | $$\lVert\theta\rVert_1 = \sum_j \lvert\theta_j\rvert$$ | 梯度多出 $$\lambda\operatorname{sign}(\theta)$$ | 许多参数被压到恰好为 0，得到稀疏的参数 |

表中 $$\theta_j$$ 是第 $$j$$ 个参数，$$\operatorname{sign}(\cdot)$$ 是符号函数（正数取 1、负数取 −1）；L2 前面的 $$\tfrac12$$ 只是为了求导后系数干净。为什么限制参数大小能防止过拟合？过拟合的曲线要在训练点之间急剧拐弯，需要很大的系数相互抵消（上例 λ = 0 时 $$\lVert\theta\rVert$$ 达到 $$4.6 \times 10^6$$）；限制参数大小，就是偏向更平滑、更简单的函数。

下面在上一小节的例子上比较不同的 $$\lambda$$。对多项式回归，带 L2 正则的 MSE 损失有闭式解（直接解一个线性方程组，不需要梯度下降）。代码最小化 $$\tfrac12\mathrm{MSE} + \lambda R(\theta)$$，$$R(\theta) = \tfrac12\lVert\theta\rVert^2$$ 与上表一致；MSE 前的 $$\tfrac12$$ 只是让 $$\lambda$$ 和闭式解里的系数对齐。代码中 $$X$$ 的第 $$k$$ 列是 $$x^k$$，$$n$$ 是训练点数：

```python
rng = np.random.default_rng(1)
f = lambda x: np.sin(2 * np.pi * x)                          # 真实函数
# 10 个训练点
x_tr = np.sort(rng.uniform(0, 1, 10))
y_tr = f(x_tr) + 0.2 * rng.standard_normal(10)
# 200 个验证点
x_va = rng.uniform(0, 1, 200)
y_va = f(x_va) + 0.2 * rng.standard_normal(200)
# 9 次多项式：10 个参数 θ_0..θ_9
feats = lambda x: np.stack([x ** k for k in range(10)], axis=1)

# 最小化 ½·(1/n)Σ(预测 - y)² + λ·½‖θ‖²，闭式解 θ = (XᵀX + nλI)⁻¹ Xᵀy
def fit(lam):
    X = feats(x_tr)
    n = len(x_tr)
    return np.linalg.solve(X.T @ X + n * lam * np.eye(10), X.T @ y_tr)

for lam in [0, 1e-6, 1e-4, 1e-2, 1]:
    th = fit(lam)
    tr = ((feats(x_tr) @ th - y_tr) ** 2).mean()
    va = ((feats(x_va) @ th - y_va) ** 2).mean()
    norm = np.linalg.norm(th)
    print(f"λ={lam:<6g} train {tr:.3f}  val {va:.3f}  ‖θ‖ {norm:.3g}")
```

| $$\lambda$$ | 训练 MSE | 验证 MSE | $$\lVert\theta\rVert$$ | 情况 |
|---|---|---|---|---|
| 0 | 0.000 | 11.4 | 4.6e6 | 过拟合 |
| 1e-6 | 0.003 | **0.040** | 27 | 最好 |
| 1e-4 | 0.014 | 0.065 | 10 | |
| 1e-2 | 0.079 | 0.219 | 1.6 | 开始欠拟合 |
| 1 | 0.229 | 0.504 | 0.18 | 欠拟合 |

随着 $$\lambda$$ 增大，训练误差单调上升，验证误差先降后升。正则化强度是一个超参数，要在验证集上挑选，不能看训练误差。

**L2 正则与 weight decay。** 用梯度下降训练时，L2 正则让梯度多出 $$\lambda\theta$$，SGD 的一步变成

$$
\begin{aligned}
\theta &\leftarrow \theta - \eta\,(g + \lambda\theta) \\
       &= (1 - \eta\lambda)\,\theta - \eta\,g,
\end{aligned}
$$

即“先把参数乘以 $$1 - \eta\lambda$$ 缩小一点，再正常走一步梯度”，这正是 weight decay（[式 (16)](#eq-16)）。所以对 SGD 来说两者完全等价。但对 Adam，加在梯度上的 $$\lambda\theta$$ 会和梯度一起被 $$\sqrt{\hat v}$$ 缩放，梯度大的参数反而衰减得少，两者不再等价，这就是 AdamW 把 weight decay 单独拿出来的原因（[第 3.2.1 节](#321-从-sgd-到-adamw)）。深度学习框架里通常不在损失里写 L2 项，而是在优化器里设 `weight_decay`。

```python
# 用梯度下降时，L2 正则只是在梯度上多加一项 λθ；
# 对 SGD 来说它和 weight decay 完全等价
theta, g, lr, lam = np.random.randn(5), np.random.randn(5), 0.1, 0.01
# 损失里加 (λ/2)‖θ‖²，梯度多出 λθ
step_l2 = theta - lr * (g + lam * theta)
# 先把 θ 缩小一点，再走梯度
step_wd = (1 - lr * lam) * theta - lr * g
print(np.abs(step_l2 - step_wd).max())                  # 0
```

#### 3.3.3 Dropout

**Dropout** [[5]](#ref-5) 是专门用于神经网络的正则化方法：训练时，每次前向都随机“关掉”一部分神经元（把它们的输出置 0），每次关掉的是不同的一批。设某一层的输出（激活值）是向量 $$h$$，dropout 层的输出是

<span id="eq-19"></span>

$$
h' = \frac{m \odot h}{1 - p}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p), \qquad \mathbb{E}[h'] = h. \tag{19}
$$

各个符号的含义：

- $$h$$：dropout 层的输入，通常是某个隐藏层激活之后的输出，形状任意（例如 $$B \times d_{\text{hid}}$$），$$h_i$$ 是它的第 $$i$$ 个元素。
- $$p$$：丢弃概率，一个超参数（常用 0.1 到 0.5）。
- $$m$$：**掩码**（mask），和 $$h$$ 形状相同的 0/1 数组，每次前向重新随机生成。$$m_i \sim \operatorname{Bernoulli}(1 - p)$$ 表示 $$m_i$$ 服从参数为 $$1 - p$$ 的伯努利分布：以概率 $$1 - p$$ 取 1（保留），以概率 $$p$$ 取 0（丢弃），各个 $$m_i$$ 相互独立。
- $$m \odot h$$：逐元素相乘，即把 $$m_i = 0$$ 的位置置 0，其余保持不变。
- $$1/(1 - p)$$：把保留下来的值放大，使输出的期望不变。
- $$h'$$：dropout 的输出；$$\mathbb{E}[h']$$ 是对随机掩码 $$m$$ 求的期望（平均值）。每个元素的期望是 $$\mathbb{E}[h'_i] = (1 - p)\cdot\frac{h_i}{1 - p} + p \cdot 0 = h_i$$，所以 $$\mathbb{E}[h'] = h$$。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 235" role="img" aria-label="dropout：训练时随机关掉部分神经元，推理时全部保留">
  <defs><marker id="dp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="170" y="22" text-anchor="middle" font-weight="600">训练：每次前向随机关掉一部分</text>
  <line x1="61" y1="69" x2="129" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="69" x2="129" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="69" x2="129" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="103" x2="129" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="103" x2="129" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="103" x2="129" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="137" x2="129" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="137" x2="129" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="137" x2="129" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="171" x2="129" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="171" x2="129" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="61" y1="171" x2="129" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="52" x2="219" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="52" x2="219" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="52" x2="219" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="120" x2="219" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="120" x2="219" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="120" x2="219" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="188" x2="219" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="188" x2="219" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="151" y1="188" x2="219" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="241" y1="86" x2="309" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="241" y1="86" x2="309" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="241" y1="120" x2="309" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="241" y1="120" x2="309" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="241" y1="188" x2="309" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="241" y1="188" x2="309" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <circle cx="50" cy="69" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="50" cy="103" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="50" cy="137" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="50" cy="171" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="140" cy="52" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="140" cy="86" r="11" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="3 2"/>
  <line x1="134" y1="80" x2="146" y2="92" stroke="#98a2b3" stroke-width="1.2"/>
  <line x1="134" y1="92" x2="146" y2="80" stroke="#98a2b3" stroke-width="1.2"/>
  <circle cx="140" cy="120" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="140" cy="154" r="11" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="3 2"/>
  <line x1="134" y1="148" x2="146" y2="160" stroke="#98a2b3" stroke-width="1.2"/>
  <line x1="134" y1="160" x2="146" y2="148" stroke="#98a2b3" stroke-width="1.2"/>
  <circle cx="140" cy="188" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="230" cy="52" r="11" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="3 2"/>
  <line x1="224" y1="46" x2="236" y2="58" stroke="#98a2b3" stroke-width="1.2"/>
  <line x1="224" y1="58" x2="236" y2="46" stroke="#98a2b3" stroke-width="1.2"/>
  <circle cx="230" cy="86" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="230" cy="120" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="230" cy="154" r="11" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1.2" stroke-dasharray="3 2"/>
  <line x1="224" y1="148" x2="236" y2="160" stroke="#98a2b3" stroke-width="1.2"/>
  <line x1="224" y1="160" x2="236" y2="148" stroke="#98a2b3" stroke-width="1.2"/>
  <circle cx="230" cy="188" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="320" cy="103" r="11" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.2"/>
  <circle cx="320" cy="137" r="11" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.2"/>
  <text x="570" y="22" text-anchor="middle" font-weight="600">推理：全部保留，不做缩放</text>
  <line x1="461" y1="69" x2="529" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="69" x2="529" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="69" x2="529" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="69" x2="529" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="69" x2="529" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="103" x2="529" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="103" x2="529" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="103" x2="529" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="103" x2="529" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="103" x2="529" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="137" x2="529" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="137" x2="529" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="137" x2="529" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="137" x2="529" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="137" x2="529" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="171" x2="529" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="171" x2="529" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="171" x2="529" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="171" x2="529" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="461" y1="171" x2="529" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="52" x2="619" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="52" x2="619" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="52" x2="619" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="52" x2="619" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="52" x2="619" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="86" x2="619" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="86" x2="619" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="86" x2="619" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="86" x2="619" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="86" x2="619" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="120" x2="619" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="120" x2="619" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="120" x2="619" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="120" x2="619" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="120" x2="619" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="154" x2="619" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="154" x2="619" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="154" x2="619" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="154" x2="619" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="154" x2="619" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="188" x2="619" y2="52" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="188" x2="619" y2="86" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="188" x2="619" y2="120" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="188" x2="619" y2="154" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="551" y1="188" x2="619" y2="188" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="52" x2="709" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="52" x2="709" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="86" x2="709" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="86" x2="709" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="120" x2="709" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="120" x2="709" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="154" x2="709" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="154" x2="709" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="188" x2="709" y2="103" stroke="#98a2b3" stroke-width="0.8"/>
  <line x1="641" y1="188" x2="709" y2="137" stroke="#98a2b3" stroke-width="0.8"/>
  <circle cx="450" cy="69" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="450" cy="103" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="450" cy="137" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="450" cy="171" r="11" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2"/>
  <circle cx="540" cy="52" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="540" cy="86" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="540" cy="120" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="540" cy="154" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="540" cy="188" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="630" cy="52" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="630" cy="86" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="630" cy="120" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="630" cy="154" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="630" cy="188" r="11" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <circle cx="720" cy="103" r="11" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.2"/>
  <circle cx="720" cy="137" r="11" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.2"/>
  <text x="170" y="222" text-anchor="middle" class="sm">被关掉的神经元输出为 0，其余的乘以 1/(1 − p)</text>
  <text x="570" y="222" text-anchor="middle" class="sm">由于训练时已经放大过，两种模式输出的期望相同</text>
</svg>
<figcaption>dropout 作用在两个隐藏层上。训练时每次前向重新抽一次掩码，被关掉的神经元（灰色虚线圈）和它的连线都不起作用，下一次前向关掉的是另一批；推理时所有神经元都参与。</figcaption>
</figure>

推理时 dropout 什么都不做（$$h' = h$$）。因为训练时已经除以了 $$1 - p$$，两个阶段输出的期望一致，推理时不需要再做任何缩放（这种写法叫 inverted dropout，PyTorch 就是这样实现的）。

它为什么能防止过拟合？每个神经元都可能被随机关掉，网络就不能依赖少数几个神经元的特定组合，只能学到更分散、更稳健的特征；也可以把它看作同时训练了许多共享参数的子网络，推理时取它们的平均。扩散模型的 classifier-free guidance 训练时“以 10% 概率丢掉条件”，是同样的思路用在条件输入上（[DDPM 第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)）。

```python
# ---------- NumPy ----------
def dropout(h, p, training, rng=np.random.default_rng(0)):
    if not training or p == 0:
        return h                                        # 推理时什么都不做
    # 掩码 m：每个位置以概率 1-p 为 1（保留）
    m = rng.random(h.shape) >= p
    # 式 (19)：保留的值放大 1/(1-p)
    return h * m / (1 - p)

# ---------- PyTorch ----------
h = np.ones(1_000_000, dtype=np.float32)
out = dropout(h, 0.3, training=True)
# 输出：≈1.0（期望不变）, 1.4286 = 1/(1-0.3), ≈0.3
print(out.mean(), out.max(), (out == 0).mean())
d = nn.Dropout(0.3); ht = torch.from_numpy(h)
d.train(); o = d(ht)
# 输出和上面的 NumPy 版一致（随机数不同，数值略有差别）
print(o.mean().item(), o.max().item(), (o == 0).float().mean().item())
d.eval()
# 输出 True True：推理时两者都是恒等映射
print(d(ht).equal(ht), np.array_equal(dropout(h, 0.3, training=False), h))
```

#### 3.3.4 其他常用的正则化手段

除了上面两种，下面几种方法也属于正则化，它们都不改变网络结构，只改变数据或训练过程：

- **数据增强**（data augmentation）：训练时对每个样本做随机的、不改变标签的变换，例如图像的随机翻转、裁剪、颜色变化，相当于免费得到更多训练数据。[ViT 与 CLIP 第 5.2 节](/deep-learning/vit-clip/#52-位置编码学到了什么)就观察到水平翻转让位置编码学出了左右对称。
- **早停**（early stopping）：训练过程中定期计算验证误差，验证误差不再下降（开始过拟合）时停止训练，取验证误差最低时保存的那份参数。
- **标签平滑**：把 one-hot 目标换成“正确类别 $$1 - \varepsilon$$、其余平均分 $$\varepsilon$$”，防止模型过度自信，见[式 (7)](#eq-7)。
- **增加数据**：最根本的办法。数据越多，过拟合越难发生，这也是大模型虽然参数极多、但在海量数据上很少严重过拟合的原因。

#### 3.3.5 train / eval 模式

dropout 在训练和推理时的行为不同，BatchNorm 也是（[第 4.3.1 节](#431-四种归一化)）。PyTorch 用 `model.train()` 和 `model.eval()` 在两种模式之间切换：它们递归地设置每个子模块的 `training` 标志，dropout 等层据此决定怎样计算。

`model.train()` 和 `model.eval()` 切换的是这些层的行为，**和是否计算梯度无关**。推理时要同时写 `model.eval()` 和 `torch.no_grad()`，前者改变层的行为，后者关闭计算图（[第 2.3.2 节](#232-autograd-的几个行为)）。忘记 `model.eval()` 时，dropout 仍在随机丢弃，同一个输入每次的输出都不一样。

## 4. 常用网络结构

前三章都用 MLP 举例。处理图像、序列和很深的网络时，需要更合适的结构。本章介绍本站各篇反复用到的几种：卷积（第 4.1 节）、残差连接（第 4.2 节）、归一化（第 4.3 节）、编码器-解码器与 U-Net（第 4.4 节），以及处理离散 token 和序列的 Embedding 与 RNN（第 4.5 节）。

### 4.1 卷积神经网络

**卷积神经网络**（CNN）是处理图像的标准结构，扩散模型的 U-Net、VAE（variational autoencoder，见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）和 GAN 都由卷积层搭成。本节介绍卷积层的计算和尺寸公式、下采样与感受野，以及用来放大特征图的转置卷积。

#### 4.1.1 卷积层

先说明两个词。图像在网络里是形状为 `(C, H, W)` 的数组：$$H \times W$$ 是空间尺寸，$$C$$ 是**通道**数，彩色图像的 R、G、B 就是 3 个通道。网络中间层输出的同样形状的数组叫**特征图**（feature map），它的每个通道可以看作一种特征（例如某个方向的边缘）在各个位置的响应强度。

**卷积层**用一个小的 $$k \times k$$ 核（kernel，也叫滤波器）在图像上滑动，在每个位置对 $$C_{\text{in}} \times k \times k$$ 个输入做加权求和，得到一个输出值；$$C_{\text{out}}$$ 个核得到 $$C_{\text{out}}$$ 个输出通道。stride 为 $$s$$、不考虑 padding 时，输出通道 $$o$$ 在位置 $$(i, j)$$ 的值是

<span id="eq-20"></span>

$$
y_{o,i,j} = b_o + \sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W_{o,c,u,v}\; x_{c,\,si+u,\,sj+v}. \tag{20}
$$

其中 $$x$$ 是输入特征图，$$x_{c,a,b}$$ 是第 $$c$$ 个通道第 $$a$$ 行第 $$b$$ 列的值；$$y_{o,i,j}$$ 是输出第 $$o$$ 个通道在第 $$i$$ 行第 $$j$$ 列的值；$$W$$ 是卷积核，形状为 $$C_{\text{out}} \times C_{\text{in}} \times k \times k$$，$$W_{o,c,u,v}$$ 是第 $$o$$ 个核在输入通道 $$c$$、核内第 $$u$$ 行第 $$v$$ 列的权重；$$b_o$$ 是第 $$o$$ 个输出通道的偏置；$$u, v$$ 是核内的偏移；**stride** $$s$$ 是核每次滑动的步长，所以输出位置 $$(i, j)$$ 对应输入里从 $$(si, sj)$$ 开始的 $$k \times k$$ 区域。三重求和就是“把这个区域和核逐元素相乘再全部加起来”。（严格说这是互相关而不是数学上的卷积，后者要把核翻转；深度学习里统一叫卷积。）

下图 (a) 是一个单通道的数值例子：4×4 的输入、3×3 的核，没有补零，stride 为 1。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 285" role="img" aria-label="卷积的计算过程：3×3 的核在 4×4 的输入上滑动；以及补零和步长 2 的情形">
  <defs><marker id="cv-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="20" y="22" text-anchor="start" font-weight="600">(a) k = 3、s = 1、p = 0：4×4 → 2×2</text>
  <rect x="20" y="45" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="35" y="65" text-anchor="middle">1</text>
  <rect x="50" y="45" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="65" y="65" text-anchor="middle">2</text>
  <rect x="80" y="45" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="95" y="65" text-anchor="middle">0</text>
  <rect x="110" y="45" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="125" y="65" text-anchor="middle">1</text>
  <rect x="20" y="75" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="35" y="95" text-anchor="middle">0</text>
  <rect x="50" y="75" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="65" y="95" text-anchor="middle">1</text>
  <rect x="80" y="75" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="95" y="95" text-anchor="middle">3</text>
  <rect x="110" y="75" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="125" y="95" text-anchor="middle">1</text>
  <rect x="20" y="105" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="35" y="125" text-anchor="middle">2</text>
  <rect x="50" y="105" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="65" y="125" text-anchor="middle">1</text>
  <rect x="80" y="105" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="95" y="125" text-anchor="middle">0</text>
  <rect x="110" y="105" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="125" y="125" text-anchor="middle">2</text>
  <rect x="20" y="135" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="35" y="155" text-anchor="middle">1</text>
  <rect x="50" y="135" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="65" y="155" text-anchor="middle">0</text>
  <rect x="80" y="135" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="95" y="155" text-anchor="middle">1</text>
  <rect x="110" y="135" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="125" y="155" text-anchor="middle">3</text>
  <text x="80" y="185" text-anchor="middle" class="sm">输入 x</text>
  <text x="160" y="115" text-anchor="middle" style="font-size:24px">∗</text>
  <rect x="180" y="60" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="195" y="80" text-anchor="middle">1</text>
  <rect x="210" y="60" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="225" y="80" text-anchor="middle">0</text>
  <rect x="240" y="60" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="255" y="80" text-anchor="middle">1</text>
  <rect x="180" y="90" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="195" y="110" text-anchor="middle">0</text>
  <rect x="210" y="90" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="225" y="110" text-anchor="middle">1</text>
  <rect x="240" y="90" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="255" y="110" text-anchor="middle">0</text>
  <rect x="180" y="120" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="195" y="140" text-anchor="middle">1</text>
  <rect x="210" y="120" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="225" y="140" text-anchor="middle">0</text>
  <rect x="240" y="120" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="255" y="140" text-anchor="middle">1</text>
  <text x="225" y="185" text-anchor="middle" class="sm">卷积核 W</text>
  <text x="285" y="110" text-anchor="middle">=</text>
  <rect x="305" y="75" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="320" y="95" text-anchor="middle">4</text>
  <rect x="335" y="75" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="350" y="95" text-anchor="middle">9</text>
  <rect x="305" y="105" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="320" y="125" text-anchor="middle">6</text>
  <rect x="335" y="105" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="350" y="125" text-anchor="middle">5</text>
  <text x="335" y="185" text-anchor="middle" class="sm">输出 y</text>
  <text x="20" y="215" text-anchor="start" class="sm">y<tspan dy="4" font-size="0.78em">00</tspan><tspan dy="-4">​</tspan> = 1·1 + 2·0 + 0·1 + 0·0 + 1·1 + 3·0 + 2·1 + 1·0 + 0·1 = 4</text>
  <text x="20" y="235" text-anchor="start" class="sm">蓝色窗口每次右移或下移 1 格，得到下一个输出</text>
  <text x="420" y="22" text-anchor="start" font-weight="600">(b) 补零 p = 1、步长 s = 2：4×4 → 2×2</text>
  <rect x="420" y="64" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="435" y="84" text-anchor="middle" class="sm">0</text>
  <rect x="450" y="64" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="465" y="84" text-anchor="middle" class="sm">0</text>
  <rect x="480" y="64" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="495" y="84" text-anchor="middle" class="sm">0</text>
  <rect x="510" y="64" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="525" y="84" text-anchor="middle" class="sm">0</text>
  <rect x="540" y="64" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="555" y="84" text-anchor="middle" class="sm">0</text>
  <rect x="570" y="64" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="585" y="84" text-anchor="middle" class="sm">0</text>
  <rect x="420" y="94" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="435" y="114" text-anchor="middle" class="sm">0</text>
  <rect x="450" y="94" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="465" y="114" text-anchor="middle">1</text>
  <rect x="480" y="94" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="495" y="114" text-anchor="middle">2</text>
  <rect x="510" y="94" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="525" y="114" text-anchor="middle">0</text>
  <rect x="540" y="94" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="555" y="114" text-anchor="middle">1</text>
  <rect x="570" y="94" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="585" y="114" text-anchor="middle" class="sm">0</text>
  <rect x="420" y="124" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="435" y="144" text-anchor="middle" class="sm">0</text>
  <rect x="450" y="124" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="465" y="144" text-anchor="middle">0</text>
  <rect x="480" y="124" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="495" y="144" text-anchor="middle">1</text>
  <rect x="510" y="124" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="525" y="144" text-anchor="middle">3</text>
  <rect x="540" y="124" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="555" y="144" text-anchor="middle">1</text>
  <rect x="570" y="124" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="585" y="144" text-anchor="middle" class="sm">0</text>
  <rect x="420" y="154" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="435" y="174" text-anchor="middle" class="sm">0</text>
  <rect x="450" y="154" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="465" y="174" text-anchor="middle">2</text>
  <rect x="480" y="154" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="495" y="174" text-anchor="middle">1</text>
  <rect x="510" y="154" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="525" y="174" text-anchor="middle">0</text>
  <rect x="540" y="154" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="555" y="174" text-anchor="middle">2</text>
  <rect x="570" y="154" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="585" y="174" text-anchor="middle" class="sm">0</text>
  <rect x="420" y="184" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="435" y="204" text-anchor="middle" class="sm">0</text>
  <rect x="450" y="184" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="465" y="204" text-anchor="middle">1</text>
  <rect x="480" y="184" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="495" y="204" text-anchor="middle">0</text>
  <rect x="510" y="184" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="525" y="204" text-anchor="middle">1</text>
  <rect x="540" y="184" width="30" height="30" rx="0" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="555" y="204" text-anchor="middle">3</text>
  <rect x="570" y="184" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="585" y="204" text-anchor="middle" class="sm">0</text>
  <rect x="420" y="214" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="435" y="234" text-anchor="middle" class="sm">0</text>
  <rect x="450" y="214" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="465" y="234" text-anchor="middle" class="sm">0</text>
  <rect x="480" y="214" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="495" y="234" text-anchor="middle" class="sm">0</text>
  <rect x="510" y="214" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="525" y="234" text-anchor="middle" class="sm">0</text>
  <rect x="540" y="214" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="555" y="234" text-anchor="middle" class="sm">0</text>
  <rect x="570" y="214" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="585" y="234" text-anchor="middle" class="sm">0</text>
  <rect x="420" y="64" width="90" height="90" fill="none" stroke="#2f5d8a" stroke-width="2.5"/>
  <rect x="480" y="64" width="90" height="90" fill="none" stroke="#b5651d" stroke-width="2.5" stroke-dasharray="6 3"/>
  <line x1="465" y1="57" x2="521" y2="57" stroke="#475467" stroke-width="1.3" marker-end="url(#cv-a)"/>
  <text x="495" y="52" text-anchor="middle" class="sm">s = 2</text>
  <rect x="640" y="109" width="30" height="30" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="655" y="129" text-anchor="middle">2</text>
  <rect x="670" y="109" width="30" height="30" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <text x="685" y="129" text-anchor="middle">2</text>
  <rect x="640" y="139" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="655" y="159" text-anchor="middle">3</text>
  <rect x="670" y="139" width="30" height="30" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="685" y="159" text-anchor="middle">5</text>
  <text x="670" y="204" text-anchor="middle" class="sm">输出</text>
  <text x="420" y="272" text-anchor="start" class="sm">虚线格是补的 0；窗口每次移动 2 格，⌊(4 + 2 − 3)/2⌋ + 1 = 2</text>
</svg>
<figcaption>单通道卷积的计算。(a) 核和输入里蓝色的 3×3 窗口逐元素相乘再求和，得到输出左上角的 4；窗口滑到其他位置得到其余三个值。(b) 四周补一圈 0 再以步长 2 滑动，蓝色实线框和橙色虚线框是前两个窗口，输出尺寸由式 (21) 给出。多通道时，每个输出通道对所有输入通道各用一个 k×k 的核，把结果加在一起。</figcaption>
</figure>

和全连接层相比，它有两个先验：**局部连接**（每个输出只看一小块邻域）和**权重共享**（所有位置用同一组核）。参数量是 $$C_{\text{out}}C_{\text{in}}k^2 + C_{\text{out}}$$，与图像大小无关。例如把 $$3 \times 32 \times 32$$ 的图像变成 $$64 \times 32 \times 32$$ 的特征图，3×3 卷积只要 $$64 \cdot 3 \cdot 9 + 64 = 1792$$ 个参数；同样输入输出大小的全连接层要 $$3072 \times 65536 \approx 2 \times 10^8$$ 个。

输出尺寸（每个空间维度）：

<span id="eq-21"></span>

$$
n_{\text{out}} = \Big\lfloor\frac{n_{\text{in}} + 2p - d(k - 1) - 1}{s}\Big\rfloor + 1, \tag{21}
$$

其中 $$n_{\text{in}}$$、$$n_{\text{out}}$$ 是输入、输出在这个维度上的尺寸（高或宽）；$$p$$ 是 **padding**，在输入的每一侧补 $$p$$ 圈 0，用来控制输出尺寸、让边缘像素也能处在核的中心；$$s$$ 是 stride；$$d$$ 是 **dilation**（空洞），核内相邻元素在输入上的间隔，默认 1 表示紧挨着；$$\lfloor\cdot\rfloor$$ 是向下取整。分子 $$n_{\text{in}} + 2p - d(k - 1) - 1$$ 是补零后的尺寸减去核实际覆盖的宽度，除以步长就是能滑动的次数，再加上起始的那一个位置。几种常用组合：

| 设置 | 效果 | 例子 |
|---|---|---|
| $$k = 3, s = 1, p = 1$$ | 尺寸不变 | ResBlock 内部的卷积 |
| $$k = 3, s = 2, p = 1$$ | 尺寸减半 | U-Net 的下采样 |
| $$k = 1$$ | 只在通道之间做线性组合，相当于对每个像素用同一个 `nn.Linear` | 改变通道数、残差的捷径分支 |
| $$k = p,\ s = p$$ | 不重叠的 $$p \times p$$ 块 | ViT / DiT 的 patchify |

**卷积就是矩阵乘法。** 把每个输出位置对应的 $$C_{\text{in}} \times k \times k$$ 个输入展开成一列（这一步叫 **im2col**，即 image to column，PyTorch 中是 `F.unfold`），卷积就变成核矩阵 `(C_out, C_in·k·k)` 乘以这些列。这也是 GPU 上实现卷积的一种方式。下面先按[式 (20)](#eq-20) 直接写四重循环，再写 im2col 版本，都和 `nn.Conv2d` 对照：

```python
# ---------- NumPy：按式 (20) 直接写四重循环 ----------
# x: (C_in, H, W_)，W: (C_out, C_in, k, k)，b: (C_out,)
def conv2d_loop(x, W, b, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    # 上下左右各补 pad 圈 0
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    H_out = (x.shape[1] - k) // s + 1                   # 式 (21)，d = 1
    W_out = (x.shape[2] - k) // s + 1
    y = np.zeros((C_out, H_out, W_out))
    for o in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                # (C_in, k, k)
                patch = x[:, s*i : s*i + k, s*j : s*j + k]
                # 对 c、u、v 三个下标求和
                y[o, i, j] = b[o] + (W[o] * patch).sum()
    return y

# ---------- NumPy：im2col，每个邻域展开成一列，卷积变成一次矩阵乘法 ----
def conv2d_im2col(x, W, b, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    H_out = (x.shape[1] - k) // s + 1
    W_out = (x.shape[2] - k) // s + 1
    # cols: (C_in·k·k, H_out·W_out)，每列是一个输出位置对应的邻域
    cols = np.stack([x[:, s*i : s*i + k, s*j : s*j + k].ravel()
                     for i in range(H_out) for j in range(W_out)], axis=1)
    y = W.reshape(C_out, -1) @ cols + b[:, None]     # (C_out, H_out·W_out)
    return y.reshape(C_out, H_out, W_out)

# ---------- PyTorch ----------
conv = nn.Conv2d(3, 8, 3, stride=2, padding=1)
x = torch.randn(1, 3, 10, 10)
W, b = conv.weight.detach().numpy(), conv.bias.detach().numpy()
y_pt = conv(x).detach().numpy()[0]                           # (8, 5, 5)
print(np.abs(conv2d_loop(x.numpy()[0], W, b, 2, 1) - y_pt).max())     # ~1e-7
print(np.abs(conv2d_im2col(x.numpy()[0], W, b, 2, 1) - y_pt).max())   # ~1e-7
print(sum(p.numel() for p in conv.parameters()))   # 224 = 8·3·3·3 + 8
```

#### 4.1.2 下采样与感受野

**下采样**指把特征图的空间尺寸变小，**感受野**指一个输出位置能“看到”的输入区域。两者决定了网络能利用多大范围的上下文。

stride 为 2 的卷积或**池化**把空间尺寸减半。池化层没有参数：把特征图切成不重叠的 $$k \times k$$ 小块（常用 $$k = 2$$），每块只输出一个数，取最大值叫最大池化（max pooling），取平均值叫平均池化（average pooling）。

感受野的大小可以逐层推算。记第 $$l$$ 层的核大小为 $$k_l$$、stride 为 $$s_l$$，$$r_l$$ 是经过前 $$l$$ 层后一个位置在输入上的感受野（$$r_0 = 1$$），则

$$
r_l = r_{l-1} + (k_l - 1)\prod_{i=1}^{l-1} s_i .
$$

原因是：第 $$l$$ 层的核比单个位置多看 $$k_l - 1$$ 个位置，而它的输入上相邻两个位置，在原始输入上相距前面各层 stride 的乘积。堆叠 $$L$$ 个 $$3 \times 3$$、stride 1 的卷积，每层加 2，感受野是 $$2L + 1$$（3 层为 7）；stride 为 2 时乘积每层翻倍，感受野按倍数增长：4 个 stride 2 的 $$3 \times 3$$ 卷积依次得到 $$3, 7, 15, 31$$。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 225" role="img" aria-label="感受野随层数增长：stride 1 时线性增长，stride 2 时成倍增长">
  <text x="20" y="22" text-anchor="start" font-weight="600">(a) 3 层 k = 3、s = 1</text>
  <rect x="22" y="190" width="20" height="20" rx="3" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="46" y="190" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="70" y="190" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="94" y="190" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="118" y="190" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="142" y="190" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="166" y="190" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="190" y="190" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="214" y="190" width="20" height="20" rx="3" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="204" text-anchor="start" class="sm">输入：7 个</text>
  <rect x="46" y="140" width="20" height="20" rx="3" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="70" y="140" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="94" y="140" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="118" y="140" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="142" y="140" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="166" y="140" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="190" y="140" width="20" height="20" rx="3" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="154" text-anchor="start" class="sm">第 1 层：5</text>
  <rect x="70" y="90" width="20" height="20" rx="3" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="94" y="90" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="118" y="90" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="142" y="90" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="166" y="90" width="20" height="20" rx="3" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="104" text-anchor="start" class="sm">第 2 层：3</text>
  <rect x="118" y="40" width="20" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="244" y="54" text-anchor="start" class="sm">第 3 层：1</text>
  <line x1="80" y1="160" x2="56" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="80" y1="160" x2="80" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="80" y1="160" x2="104" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="104" y1="160" x2="80" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="104" y1="160" x2="104" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="104" y1="160" x2="128" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="160" x2="104" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="160" x2="128" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="160" x2="152" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="152" y1="160" x2="128" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="152" y1="160" x2="152" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="152" y1="160" x2="176" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="176" y1="160" x2="152" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="176" y1="160" x2="176" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="176" y1="160" x2="200" y2="190" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="104" y1="110" x2="80" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="104" y1="110" x2="104" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="104" y1="110" x2="128" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="110" x2="104" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="110" x2="128" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="110" x2="152" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="152" y1="110" x2="128" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="152" y1="110" x2="152" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="152" y1="110" x2="176" y2="140" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="60" x2="104" y2="90" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="60" x2="128" y2="90" stroke="#2f5d8a" stroke-width="0.9"/>
  <line x1="128" y1="60" x2="152" y2="90" stroke="#2f5d8a" stroke-width="0.9"/>
  <text x="400" y="22" text-anchor="start" font-weight="600">(b) 3 层 k = 3、s = 2</text>
  <rect x="402" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="419.5" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="437" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="454.5" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="472" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="489.5" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="507" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="524.5" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="542" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="559.5" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="577" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="594.5" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="612" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="629.5" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="647" y="190" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="670.5" y="204" text-anchor="start" class="sm">输入：15 个</text>
  <rect x="419.5" y="140" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="454.5" y="140" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="489.5" y="140" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="524.5" y="140" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="559.5" y="140" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="594.5" y="140" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="629.5" y="140" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="670.5" y="154" text-anchor="start" class="sm">第 1 层：7</text>
  <rect x="454.5" y="90" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="524.5" y="90" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="594.5" y="90" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="670.5" y="104" text-anchor="start" class="sm">第 2 层：3</text>
  <rect x="524.5" y="40" width="13.5" height="20" rx="3" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <text x="670.5" y="54" text-anchor="start" class="sm">第 3 层：1</text>
  <line x1="426.25" y1="160" x2="408.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="426.25" y1="160" x2="426.25" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="426.25" y1="160" x2="443.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="461.25" y1="160" x2="443.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="461.25" y1="160" x2="461.25" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="461.25" y1="160" x2="478.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="496.25" y1="160" x2="478.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="496.25" y1="160" x2="496.25" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="496.25" y1="160" x2="513.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="160" x2="513.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="160" x2="531.25" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="160" x2="548.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="566.25" y1="160" x2="548.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="566.25" y1="160" x2="566.25" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="566.25" y1="160" x2="583.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="601.25" y1="160" x2="583.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="601.25" y1="160" x2="601.25" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="601.25" y1="160" x2="618.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="636.25" y1="160" x2="618.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="636.25" y1="160" x2="636.25" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="636.25" y1="160" x2="653.75" y2="190" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="461.25" y1="110" x2="426.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="461.25" y1="110" x2="461.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="461.25" y1="110" x2="496.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="110" x2="496.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="110" x2="531.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="110" x2="566.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="601.25" y1="110" x2="566.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="601.25" y1="110" x2="601.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="601.25" y1="110" x2="636.25" y2="140" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="60" x2="461.25" y2="90" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="60" x2="531.25" y2="90" stroke="#2f5d8a" stroke-width="0.8"/>
  <line x1="531.25" y1="60" x2="601.25" y2="90" stroke="#2f5d8a" stroke-width="0.8"/>
</svg>
<figcaption>一维示意的感受野（二维时每个方向都一样）。每个格子是一个位置，连线表示一个输出用到了下一层的哪 3 个位置。(a) stride 1 时，每多一层感受野两边各多 1 个，3 层是 7。(b) stride 2 时，上一层相邻两个位置在输入上相距越来越远（1、2、4 个位置），感受野按 3、7、15 成倍增长。右侧数字是顶层那个输出在每一层用到的位置数，最下面一行就是它的感受野。</figcaption>
</figure>

这就是 U-Net 要先下采样再上采样的原因：在低分辨率层上，每个位置都能看到整张图的大范围上下文。

**分组卷积**（groups > 1）把通道分成若干组，组内做卷积、组间不连接，参数量和计算量按组数减少；每组一个通道就是 **depthwise 卷积**，MobileNet 等轻量网络大量使用。

```python
# ---------- NumPy ----------
# x: (C, H, W_)，H、W_ 能被 k 整除；窗口不重叠（stride = k）
def maxpool2d(x, k=2):
    C, H, W_ = x.shape
    return x.reshape(C, H // k, k, W_ // k, k).max(axis=(2, 4))
def avgpool2d(x, k=2):
    C, H, W_ = x.shape
    return x.reshape(C, H // k, k, W_ // k, k).mean(axis=(2, 4))

# ---------- PyTorch ----------
x = torch.randn(1, 4, 8, 8)
# 输出：0
print(np.abs(maxpool2d(x.numpy()[0]) - F.max_pool2d(x, 2).numpy()[0]).max())
# 输出：~1e-8
print(np.abs(avgpool2d(x.numpy()[0]) - F.avg_pool2d(x, 2).numpy()[0]).max())
```

#### 4.1.3 转置卷积

U-Net 的解码器、VAE 和 GAN 的生成器都需要把特征图放大，常用**转置卷积**（transposed convolution，也常被叫作反卷积 deconvolution，但它并不是卷积的逆运算）。

**1. 它是什么。** 卷积是一个线性映射：把输入特征图拉平成向量 $$x$$、输出拉平成向量 $$y$$，就可以写成矩阵乘法 $$y = Cx$$，矩阵 $$C$$ 由卷积核的权重按位置排列而成（[第 4.1.1 节](#411-卷积层)的 im2col 就是在构造它）。转置卷积就是用这个矩阵的转置：$$x' = C^\top y$$。如果卷积把 $$n \times n$$ 映射到 $$m \times m$$，同参数的转置卷积就把 $$m \times m$$ 映射回 $$n \times n$$。它只恢复**形状**，不恢复数值：$$C^\top C \ne I$$。$$C^\top$$ 也正是卷积对输入求梯度时用的运算，所以转置卷积 = 卷积的反向传播。

**2. 直观的做法。** stride 为 $$s$$ 时，相当于先在输入的相邻像素之间插入 $$s - 1$$ 个 0，再在外圈补 $$k - 1 - p$$ 圈 0，然后做一次普通的 stride 1 卷积。所以转置卷积的 stride 表示“把输入撑开多少”，padding 越大输出反而越小，和普通卷积的含义正好相反 [[6]](#ref-6)。输出尺寸：

<span id="eq-22"></span>

$$
n_{\text{out}} = (n_{\text{in}} - 1)\,s - 2p + d(k - 1) + p_{\text{out}} + 1, \tag{22}
$$

其中 $$n_{\text{in}}$$、$$n_{\text{out}}$$ 是转置卷积的输入、输出尺寸；$$k$$、$$s$$、$$p$$、$$d$$ 是与它对应的那个普通卷积的参数，含义同[式 (21)](#eq-21)；$$p_{\text{out}}$$（`output_padding`）只在输出一侧补一行，用来消除 stride > 1 时尺寸的歧义（几个不同的输入尺寸经过卷积会得到同一个输出尺寸）。

| 输入 | $$k$$ | $$s$$ | $$p$$ | 输出 |
|---|---|---|---|---|
| 2×2 | 3 | 1 | 0 | 4×4 |
| 5×5 | 3 | 1 | 1 | 5×5 |
| 2×2 | 3 | 2 | 0 | 5×5 |
| 3×3 | 3 | 2 | 1 | 5×5 |
| 16×16 | 4 | 2 | 1 | 32×32（U-Net、DCGAN（deep convolutional GAN）最常用的 2 倍放大） |

这几种组合的动画演示见 [[6]](#ref-6)。

**3. NumPy 实现。** 转置卷积还有一种更容易实现的等价看法：输入的每个像素把“自己的值 × 整个核”叠加到输出的一块 $$k \times k$$ 区域上，相邻像素对应的区域间隔 $$s$$，重叠的部分相加；最后从输出四周各裁掉 $$p$$ 圈。这正是卷积“每个输出收集一块输入”的反过程。下图用全 1 的输入和核把这个过程画了出来，也顺便说明了后面的棋盘格：

<figure class="ddpm-fig">
<svg viewBox="0 0 760 270" role="img" aria-label="转置卷积的叠加：每个输入像素把核盖到输出上，重叠处相加，k=3、s=2 时出现棋盘格">
  <defs><marker id="tc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="69" y="50" text-anchor="middle" class="sm">输入 3×3</text>
  <rect x="30" y="70" width="26" height="26" rx="0" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <rect x="56" y="70" width="26" height="26" rx="0" fill="#f8ece0" stroke="#b5651d" stroke-width="1"/>
  <rect x="82" y="70" width="26" height="26" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="30" y="96" width="26" height="26" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="56" y="96" width="26" height="26" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="82" y="96" width="26" height="26" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="30" y="122" width="26" height="26" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="56" y="122" width="26" height="26" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <rect x="82" y="122" width="26" height="26" rx="0" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <line x1="123" y1="109" x2="190" y2="109" stroke="#475467" stroke-width="1.3" marker-end="url(#tc-a)"/>
  <text x="150" y="79" text-anchor="middle" class="sm">每个输入像素</text>
  <text x="150" y="95" text-anchor="middle" class="sm">× 3×3 的核</text>
  <text x="150" y="131" text-anchor="middle" class="sm">落点间隔 s = 2</text>
  <rect x="205" y="30" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="218" y="48" text-anchor="middle" class="sm">1</text>
  <rect x="231" y="30" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="48" text-anchor="middle" class="sm">1</text>
  <rect x="257" y="30" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="270" y="48" text-anchor="middle" class="sm">2</text>
  <rect x="283" y="30" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="296" y="48" text-anchor="middle" class="sm">1</text>
  <rect x="309" y="30" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="322" y="48" text-anchor="middle" class="sm">2</text>
  <rect x="335" y="30" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="348" y="48" text-anchor="middle" class="sm">1</text>
  <rect x="361" y="30" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="374" y="48" text-anchor="middle" class="sm">1</text>
  <rect x="205" y="56" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="218" y="74" text-anchor="middle" class="sm">1</text>
  <rect x="231" y="56" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="74" text-anchor="middle" class="sm">1</text>
  <rect x="257" y="56" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="270" y="74" text-anchor="middle" class="sm">2</text>
  <rect x="283" y="56" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="296" y="74" text-anchor="middle" class="sm">1</text>
  <rect x="309" y="56" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="322" y="74" text-anchor="middle" class="sm">2</text>
  <rect x="335" y="56" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="348" y="74" text-anchor="middle" class="sm">1</text>
  <rect x="361" y="56" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="374" y="74" text-anchor="middle" class="sm">1</text>
  <rect x="205" y="82" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="218" y="100" text-anchor="middle" class="sm">2</text>
  <rect x="231" y="82" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="100" text-anchor="middle" class="sm">2</text>
  <rect x="257" y="82" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="270" y="100" text-anchor="middle" class="sm">4</text>
  <rect x="283" y="82" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="296" y="100" text-anchor="middle" class="sm">2</text>
  <rect x="309" y="82" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="322" y="100" text-anchor="middle" class="sm">4</text>
  <rect x="335" y="82" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="348" y="100" text-anchor="middle" class="sm">2</text>
  <rect x="361" y="82" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="374" y="100" text-anchor="middle" class="sm">2</text>
  <rect x="205" y="108" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="218" y="126" text-anchor="middle" class="sm">1</text>
  <rect x="231" y="108" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="126" text-anchor="middle" class="sm">1</text>
  <rect x="257" y="108" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="270" y="126" text-anchor="middle" class="sm">2</text>
  <rect x="283" y="108" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="296" y="126" text-anchor="middle" class="sm">1</text>
  <rect x="309" y="108" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="322" y="126" text-anchor="middle" class="sm">2</text>
  <rect x="335" y="108" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="348" y="126" text-anchor="middle" class="sm">1</text>
  <rect x="361" y="108" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="374" y="126" text-anchor="middle" class="sm">1</text>
  <rect x="205" y="134" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="218" y="152" text-anchor="middle" class="sm">2</text>
  <rect x="231" y="134" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="152" text-anchor="middle" class="sm">2</text>
  <rect x="257" y="134" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="270" y="152" text-anchor="middle" class="sm">4</text>
  <rect x="283" y="134" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="296" y="152" text-anchor="middle" class="sm">2</text>
  <rect x="309" y="134" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="322" y="152" text-anchor="middle" class="sm">4</text>
  <rect x="335" y="134" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="348" y="152" text-anchor="middle" class="sm">2</text>
  <rect x="361" y="134" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="374" y="152" text-anchor="middle" class="sm">2</text>
  <rect x="205" y="160" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="218" y="178" text-anchor="middle" class="sm">1</text>
  <rect x="231" y="160" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="178" text-anchor="middle" class="sm">1</text>
  <rect x="257" y="160" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="270" y="178" text-anchor="middle" class="sm">2</text>
  <rect x="283" y="160" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="296" y="178" text-anchor="middle" class="sm">1</text>
  <rect x="309" y="160" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="322" y="178" text-anchor="middle" class="sm">2</text>
  <rect x="335" y="160" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="348" y="178" text-anchor="middle" class="sm">1</text>
  <rect x="361" y="160" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="374" y="178" text-anchor="middle" class="sm">1</text>
  <rect x="205" y="186" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="218" y="204" text-anchor="middle" class="sm">1</text>
  <rect x="231" y="186" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="244" y="204" text-anchor="middle" class="sm">1</text>
  <rect x="257" y="186" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="270" y="204" text-anchor="middle" class="sm">2</text>
  <rect x="283" y="186" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="296" y="204" text-anchor="middle" class="sm">1</text>
  <rect x="309" y="186" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="322" y="204" text-anchor="middle" class="sm">2</text>
  <rect x="335" y="186" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="348" y="204" text-anchor="middle" class="sm">1</text>
  <rect x="361" y="186" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="374" y="204" text-anchor="middle" class="sm">1</text>
  <rect x="205" y="30" width="78" height="78" fill="none" stroke="#2f5d8a" stroke-width="2.5"/>
  <rect x="257" y="30" width="78" height="78" fill="none" stroke="#b5651d" stroke-width="2.5" stroke-dasharray="6 3"/>
  <text x="296" y="232" text-anchor="middle" class="sm">输出 7×7：每格被叠加的次数</text>
  <text x="574" y="26" text-anchor="middle" class="sm">对比：k = 4、s = 2</text>
  <rect x="470" y="36" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="54" text-anchor="middle" class="sm">1</text>
  <rect x="496" y="36" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="54" text-anchor="middle" class="sm">1</text>
  <rect x="522" y="36" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="54" text-anchor="middle" class="sm">2</text>
  <rect x="548" y="36" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="54" text-anchor="middle" class="sm">2</text>
  <rect x="574" y="36" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="54" text-anchor="middle" class="sm">2</text>
  <rect x="600" y="36" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="54" text-anchor="middle" class="sm">2</text>
  <rect x="626" y="36" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="54" text-anchor="middle" class="sm">1</text>
  <rect x="652" y="36" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="54" text-anchor="middle" class="sm">1</text>
  <rect x="470" y="62" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="80" text-anchor="middle" class="sm">1</text>
  <rect x="496" y="62" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="80" text-anchor="middle" class="sm">1</text>
  <rect x="522" y="62" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="80" text-anchor="middle" class="sm">2</text>
  <rect x="548" y="62" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="80" text-anchor="middle" class="sm">2</text>
  <rect x="574" y="62" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="80" text-anchor="middle" class="sm">2</text>
  <rect x="600" y="62" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="80" text-anchor="middle" class="sm">2</text>
  <rect x="626" y="62" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="80" text-anchor="middle" class="sm">1</text>
  <rect x="652" y="62" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="80" text-anchor="middle" class="sm">1</text>
  <rect x="470" y="88" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="106" text-anchor="middle" class="sm">2</text>
  <rect x="496" y="88" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="106" text-anchor="middle" class="sm">2</text>
  <rect x="522" y="88" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="106" text-anchor="middle" class="sm">4</text>
  <rect x="548" y="88" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="106" text-anchor="middle" class="sm">4</text>
  <rect x="574" y="88" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="106" text-anchor="middle" class="sm">4</text>
  <rect x="600" y="88" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="106" text-anchor="middle" class="sm">4</text>
  <rect x="626" y="88" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="106" text-anchor="middle" class="sm">2</text>
  <rect x="652" y="88" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="106" text-anchor="middle" class="sm">2</text>
  <rect x="470" y="114" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="132" text-anchor="middle" class="sm">2</text>
  <rect x="496" y="114" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="132" text-anchor="middle" class="sm">2</text>
  <rect x="522" y="114" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="132" text-anchor="middle" class="sm">4</text>
  <rect x="548" y="114" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="132" text-anchor="middle" class="sm">4</text>
  <rect x="574" y="114" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="132" text-anchor="middle" class="sm">4</text>
  <rect x="600" y="114" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="132" text-anchor="middle" class="sm">4</text>
  <rect x="626" y="114" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="132" text-anchor="middle" class="sm">2</text>
  <rect x="652" y="114" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="132" text-anchor="middle" class="sm">2</text>
  <rect x="470" y="140" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="158" text-anchor="middle" class="sm">2</text>
  <rect x="496" y="140" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="158" text-anchor="middle" class="sm">2</text>
  <rect x="522" y="140" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="158" text-anchor="middle" class="sm">4</text>
  <rect x="548" y="140" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="158" text-anchor="middle" class="sm">4</text>
  <rect x="574" y="140" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="158" text-anchor="middle" class="sm">4</text>
  <rect x="600" y="140" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="158" text-anchor="middle" class="sm">4</text>
  <rect x="626" y="140" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="158" text-anchor="middle" class="sm">2</text>
  <rect x="652" y="140" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="158" text-anchor="middle" class="sm">2</text>
  <rect x="470" y="166" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="184" text-anchor="middle" class="sm">2</text>
  <rect x="496" y="166" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="184" text-anchor="middle" class="sm">2</text>
  <rect x="522" y="166" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="184" text-anchor="middle" class="sm">4</text>
  <rect x="548" y="166" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="184" text-anchor="middle" class="sm">4</text>
  <rect x="574" y="166" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="184" text-anchor="middle" class="sm">4</text>
  <rect x="600" y="166" width="26" height="26" fill="#9fbcd8" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="184" text-anchor="middle" class="sm">4</text>
  <rect x="626" y="166" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="184" text-anchor="middle" class="sm">2</text>
  <rect x="652" y="166" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="184" text-anchor="middle" class="sm">2</text>
  <rect x="470" y="192" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="210" text-anchor="middle" class="sm">1</text>
  <rect x="496" y="192" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="210" text-anchor="middle" class="sm">1</text>
  <rect x="522" y="192" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="210" text-anchor="middle" class="sm">2</text>
  <rect x="548" y="192" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="210" text-anchor="middle" class="sm">2</text>
  <rect x="574" y="192" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="210" text-anchor="middle" class="sm">2</text>
  <rect x="600" y="192" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="210" text-anchor="middle" class="sm">2</text>
  <rect x="626" y="192" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="210" text-anchor="middle" class="sm">1</text>
  <rect x="652" y="192" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="210" text-anchor="middle" class="sm">1</text>
  <rect x="470" y="218" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="483" y="236" text-anchor="middle" class="sm">1</text>
  <rect x="496" y="218" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="509" y="236" text-anchor="middle" class="sm">1</text>
  <rect x="522" y="218" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="535" y="236" text-anchor="middle" class="sm">2</text>
  <rect x="548" y="218" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="561" y="236" text-anchor="middle" class="sm">2</text>
  <rect x="574" y="218" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="587" y="236" text-anchor="middle" class="sm">2</text>
  <rect x="600" y="218" width="26" height="26" fill="#d5e2ef" stroke="#98a2b3" stroke-width="1"/>
  <text x="613" y="236" text-anchor="middle" class="sm">2</text>
  <rect x="626" y="218" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="639" y="236" text-anchor="middle" class="sm">1</text>
  <rect x="652" y="218" width="26" height="26" fill="#ffffff" stroke="#98a2b3" stroke-width="1"/>
  <text x="665" y="236" text-anchor="middle" class="sm">1</text>
  <text x="574" y="264" text-anchor="middle" class="sm">内部每格都是 4，没有棋盘格</text>
</svg>
<figcaption>转置卷积的“叠加”看法（全 1 输入、全 1 核，不裁边）。左边每个输入像素把整个 3×3 核乘上自己的值，盖到输出的一块 3×3 区域上；相邻像素的落点间隔 s = 2，所以蓝色和橙色虚线两块区域重叠一列，重叠处相加。中间是每个输出格被叠加的次数：k = 3 不能被 s = 2 整除，次数在 1、2、4 之间交替，这就是棋盘格。右边 k = 4 时内部每格都被叠加 4 次，输出均匀。</figcaption>
</figure>

下面的代码按这个看法实现：

```python
# ---------- NumPy：每个输入像素把"自己的值 × 核"叠加到输出的 k×k 区域 ----
# y: (C_out, h, w)，W: (C_out, C_in, k, k)，与对应卷积同一个核
def conv_transpose2d(y, W, s=1, pad=0):
    C_out, C_in, k, _ = W.shape
    _, h, w = y.shape
    full = np.zeros((C_in, (h - 1) * s + k, (w - 1) * s + k))
    for i in range(h):
        for j in range(w):
            patch = np.tensordot(y[:, i, j], W, axes=1)    # (C_in, k, k)
            full[:, s*i : s*i + k, s*j : s*j + k] += patch
    # padding 是从输出上裁掉
    return full[:, pad : full.shape[1] - pad, pad : full.shape[2] - pad]

# ---------- PyTorch ----------
w = torch.randn(4, 3, 3, 3)
y = torch.randn(1, 4, 5, 5)
# (3, 9, 9)：式 (22)
ref = F.conv_transpose2d(y, w, stride=2, padding=1).numpy()[0]
# 输出：~1e-6
print(np.abs(conv_transpose2d(y.numpy()[0], w.numpy(), 2, 1) - ref).max())

# ---------- 棋盘格：全 1 输入、全 1 的 3×3 核、stride 2 ----------
out = conv_transpose2d(np.ones((1, 4, 4)), np.ones((1, 1, 3, 3)), s=2)
print(out[0, 2:7, 2:7])                  # 内部的值在 1、2、4 之间交替
```

下面再验证“转置卷积就是 $$C^\top$$”：对任意 $$x, y$$，有 $$\langle Cx, y\rangle = \langle x, C^\top y\rangle$$（$$\langle a, b\rangle$$ 是内积，即逐元素相乘再求和）：

```python
w = torch.randn(4, 3, 3, 3)                               # 卷积核 (C_out=4, C_in=3, 3, 3)
x, y = torch.randn(1, 3, 9, 9), torch.randn(1, 4, 5, 5)
lhs = (F.conv2d(x, w, stride=2, padding=1) * y).sum()     # <Cx, y>
rhs = (x * F.conv_transpose2d(y, w, stride=2, padding=1)).sum()   # <x, Cᵀy>
print(lhs, rhs)                                           # 相等：转置卷积就是 Cᵀ
x_rec = F.conv_transpose2d(F.conv2d(x, w, stride=2, padding=1), w, stride=2, padding=1)
print(x_rec.shape, ((x_rec - x).norm() / x.norm()))       # 形状恢复成 (1,3,9,9)，数值完全不同
```

**4. 棋盘格伪影** [[7]](#ref-7)。当 kernel 大小不能被 stride 整除时，输出中不同位置被叠加的次数不同：用全 1 的 3×3 核、stride 2 作用在全 1 的输入上，输出内部的值在 1、2、4 之间交替，形成棋盘格。kernel 为 4、stride 为 2 时每个内部位置都被叠加 4 次，输出均匀。网络可以学着去抵消这种不均匀，但很难完全消除，生成的图像上常能看到细小的网格纹理。常用的解决办法：

1. 让 kernel 能被 stride 整除，例如 $$k = 4, s = 2$$；
2. **先插值放大，再接普通卷积**（最近邻或双线性放大 + 3×3 卷积）。Stable Diffusion 的 U-Net 和 VAE 解码器都采用这种做法（见[Stable Diffusion 篇的整体流程](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流)）。

<figure>
<img src="/deep-learning/assets/nn-basics/checkerboard.png" alt="三种上采样方式作用在全 1 输入上的结果">
<figcaption>三种 2 倍上采样作用在 6×6 的全 1 输入上（颜色越深数值越大）。k=3、s=2 的转置卷积出现 1、2、4 交替的棋盘格；k=4、s=2 内部均匀；最近邻放大加 3×3 卷积也均匀，只有边缘因 padding 不同。</figcaption>
</figure>

#### 4.1.4 一维因果卷积与层级感受野

卷积不止能用于图像。把序列看成 `(B, C, L)`（$$L$$ 是序列长度，$$C$$ 是通道，即每个位置的特征维度），沿 $$L$$ 滑动的一维卷积就是序列上的局部特征提取器。语言模型和音频生成要求**因果**：位置 $$t$$ 的输出不能依赖 $$t$$ 之后的输入。做法是**只在序列左侧补零** $$(k-1)\cdot d$$ 个位置（$$k$$ 是卷积核大小，$$d$$ 是膨胀率），这样输出长度不变，且每个输出只看当前及过去。

想让模型看到很长的上下文时，最直接的做法是把 $$T$$ 个位置的 embedding 展平、拼成一个长向量，送进一个很大的全连接层，参数量随 $$T$$ 线性增长，而且把所有位置一视同仁。**层级结构**（WaveNet 的思路，也是 makemore 第 5 讲的做法）更省：每层只把相邻两个位置合并（核大小 2），或者用**膨胀卷积**（间隔 $$d$$ 取样）。第 $$l$$ 层膨胀率取 $$2^{l-1}$$（1, 2, 4, 8, …）、核大小为 2 时，感受野按

$$
\text{RF}(L) = 1 + \sum_{l=1}^{L}(k-1)\,2^{l-1} = 2^L
$$

指数增长：$$L = 4$$ 层就能看到 16 个位置，10 层 1024 个，而参数量只随层数线性增长。与[第 4.1.2 节](#412-下采样与感受野)堆叠普通卷积感受野只线性增长（$$2L+1$$）相比，差别很明显；这种“一层合并一点”的树状结构，也是后面因果视频模型、音频模型中因果卷积的基础。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 235" role="img" aria-label="膨胀因果卷积：四层膨胀率 1、2、4、8，最后一个输出依赖前 16 个输入">
  <text x="20" y="219" text-anchor="start" class="sm">输入</text>
  <text x="20" y="174" text-anchor="start" class="sm">d = 1</text>
  <text x="20" y="129" text-anchor="start" class="sm">d = 2</text>
  <text x="20" y="84" text-anchor="start" class="sm">d = 4</text>
  <text x="20" y="39" text-anchor="start" class="sm">d = 8</text>
  <line x1="135" y1="177" x2="135" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="135" y1="177" x2="95" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="215" y1="177" x2="215" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="215" y1="177" x2="175" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="295" y1="177" x2="295" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="295" y1="177" x2="255" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="375" y1="177" x2="375" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="375" y1="177" x2="335" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="455" y1="177" x2="455" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="455" y1="177" x2="415" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="535" y1="177" x2="535" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="535" y1="177" x2="495" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="615" y1="177" x2="615" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="615" y1="177" x2="575" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="177" x2="695" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="177" x2="655" y2="208" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="215" y1="132" x2="215" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="215" y1="132" x2="135" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="535" y1="132" x2="535" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="535" y1="132" x2="455" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="375" y1="132" x2="375" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="375" y1="132" x2="295" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="132" x2="695" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="132" x2="615" y2="163" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="87" x2="695" y2="118" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="87" x2="535" y2="118" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="375" y1="87" x2="375" y2="118" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="375" y1="87" x2="215" y2="118" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="42" x2="695" y2="73" stroke="#2f5d8a" stroke-width="1.1"/>
  <line x1="695" y1="42" x2="375" y2="73" stroke="#2f5d8a" stroke-width="1.1"/>
  <circle cx="95" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="135" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="175" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="215" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="255" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="295" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="335" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="375" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="415" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="455" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="495" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="535" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="575" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="615" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="655" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="695" cy="215" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="95" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="135" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="175" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="215" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="255" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="295" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="335" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="375" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="415" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="455" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="495" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="535" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="575" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="615" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="655" cy="170" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="695" cy="170" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="95" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="135" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="175" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="215" cy="125" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="255" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="295" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="335" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="375" cy="125" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="415" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="455" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="495" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="535" cy="125" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="575" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="615" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="655" cy="125" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="695" cy="125" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="95" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="135" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="175" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="215" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="255" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="295" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="335" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="375" cy="80" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="415" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="455" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="495" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="535" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="575" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="615" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="655" cy="80" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="695" cy="80" r="7" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1"/>
  <circle cx="95" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="135" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="175" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="215" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="255" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="295" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="335" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="375" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="415" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="455" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="495" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="535" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="575" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="615" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="655" cy="35" r="7" fill="#f2f4f7" stroke="#98a2b3" stroke-width="1"/>
  <circle cx="695" cy="35" r="7" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1"/>
  <text x="685" y="21" text-anchor="end" class="sm">当前位置的输出</text>
</svg>
<figcaption>四层膨胀因果卷积（核大小 2，膨胀率 1、2、4、8）。每个位置只连到当前位置和往左 d 个位置，从不连向右边，所以是因果的。绿色输出的依赖关系是一棵二叉树，正好覆盖最近的 2⁴ = 16 个输入，下方代码的梯度检查验证的就是这一点。</figcaption>
</figure>

```python
class CausalConv1d(nn.Module):
    """输入 (B, C, L)；只看当前及过去，输出长度不变。"""
    def __init__(self, c_in, c_out, k=2, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation              # 只在左边补零
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)
    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))

net = nn.Sequential(*[m for d in (1, 2, 4, 8)
                      for m in (CausalConv1d(16, 16, 2, d), nn.BatchNorm1d(16), nn.Tanh())])
x = torch.randn(4, 16, 32).requires_grad_(True)   # (B, C, L)
net.eval()
y = net(x)
y[0, :, 20].sum().backward()                      # 看第 20 个位置的输出依赖哪些输入
nz = x.grad[0].abs().sum(0).nonzero().flatten()
print(y.shape, nz.min().item(), nz.max().item(), len(nz))
# 输出：torch.Size([4, 16, 32]) 5 20 16：只依赖第 5 到 20 个位置，共 2^4 = 16 个
```

**工程上的经典坑：`nn.BatchNorm1d` 期望输入是 `(B, C, L)`，不是 `(B, L, C)`。** `nn.Embedding` 的输出是 `(B, L, C)`，进卷积前要 `transpose(1, 2)`；如果把 `(B, L, C)` 直接交给 `BatchNorm1d(C)`，它会把第 1 维（这里是 $$L$$）当成通道，通常会报形状不匹配（本例中 `running_mean should contain 32 elements not 16`）；更糟的是当 $$L$$ 恰好等于 $$C$$ 或用 `BatchNorm1d(L)` 时**不会报错**，却是在“每个位置”上、跨样本和通道统计，语义完全错了。训练时最好顺手打印每层输出的形状。

### 4.2 残差连接

**残差连接**（residual connection，也叫 skip connection）是把一个模块的输入直接加到它的输出上。它是训练很深网络的关键，后面所有的 U-Net 和 Transformer 都由带残差连接的模块堆叠而成。本节说明它为什么有效，并用一个小实验对比有无残差和归一化的深层网络。

**残差块**让一层学习“在输入上加多少”，而不是“输出是什么” [[8]](#ref-8)：

<span id="eq-23"></span>

$$
y = x + F(x). \tag{23}
$$

其中 $$x$$ 是模块的输入，$$F$$ 是残差分支（例如两层卷积或一个 MLP），$$F(x)$$ 必须和 $$x$$ 形状相同才能相加，$$y$$ 是模块的输出。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 210" role="img" aria-label="残差块：输入经过残差分支 F 后与输入本身相加">
  <defs><marker id="rs-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker><marker id="rs-o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#b5651d"/></marker></defs>
  <text x="45" y="115" text-anchor="middle">x</text>
  <line x1="58" y1="110" x2="128" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <rect x="122" y="72" width="520" height="76" rx="10" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="382" y="164" text-anchor="middle" class="sm">残差分支 F(x)：输出与 x 同形状</text>
  <rect x="130" y="92" width="72" height="36" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="166" y="115" text-anchor="middle">归一化</text>
  <line x1="202" y1="110" x2="214" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <rect x="215" y="92" width="72" height="36" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="251" y="115" text-anchor="middle">激活</text>
  <line x1="287" y1="110" x2="299" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <rect x="300" y="92" width="72" height="36" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="336" y="115" text-anchor="middle">卷积</text>
  <line x1="372" y1="110" x2="384" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <rect x="385" y="92" width="72" height="36" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="421" y="115" text-anchor="middle">归一化</text>
  <line x1="457" y1="110" x2="469" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <rect x="470" y="92" width="72" height="36" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="506" y="115" text-anchor="middle">激活</text>
  <line x1="542" y1="110" x2="554" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <rect x="555" y="92" width="72" height="36" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="591" y="115" text-anchor="middle">卷积</text>
  <line x1="627" y1="110" x2="676" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <circle cx="690" cy="110" r="13" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.2"/>
  <text x="690" y="115" text-anchor="middle">+</text>
  <line x1="703" y1="110" x2="735" y2="110" stroke="#475467" stroke-width="1.3" marker-end="url(#rs-a)"/>
  <text x="748" y="115" text-anchor="middle">y</text>
  <path d="M70,110 L70,28 L690,28 L690,95" fill="none" stroke="#b5651d" stroke-width="1.6" marker-end="url(#rs-o)"/>
  <text x="380" y="22" text-anchor="middle" class="sm">恒等捷径：y = x + F(x)，反向时贡献 ∂y/∂x 中的 I</text>
  <text x="382" y="195" text-anchor="middle" class="sm">通道数不同时，捷径上加一个 1×1 卷积把 x 的通道对齐</text>
</svg>
<figcaption>扩散模型 U-Net 里常见的残差块。紫色虚线框里是残差分支 F，橙色是恒等捷径；两者在绿色的加号处相加。由式 (24)，梯度既沿 F 传回，也沿捷径原样传回。</figcaption>
</figure>

对输入求导得到

<span id="eq-24"></span>

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}. \tag{24}
$$

其中 $$\partial F/\partial x$$ 是分支 $$F$$ 的雅可比矩阵，$$I$$ 是单位矩阵（对角线为 1、其余为 0，乘任何向量都不改变它），对应捷径 $$y = x$$ 那一项的导数。即使 $$F$$ 的梯度很小，恒等项 $$I$$ 也保证梯度能原样传回前面的层，梯度不再随深度连乘而消失（反向传播时残差支路与主干的梯度分叉和汇合实现见[手写 GPT-2 反向传播第 8 节](/deep-learning/gpt2-backprop/#8-残差和-embedding梯度的分叉与汇合)）。另一个角度：如果多出来的层没用，它只要学 $$F = 0$$ 就行，网络加深不会变差。ResNet（residual network，残差网络）用它训练了 152 层的网络；之后所有的 U-Net 和 Transformer 都由残差块堆叠而成（Transformer 的 Add & Norm 结构见[Transformer 篇第 3.6 节](/deep-learning/transformer-study/#36-encoder-中注意力之后的操作)）。

扩散模型 U-Net 里的 ResBlock 通常写成“归一化 → 激活 → 卷积”两次，再加上输入；输入和输出通道数不同时，捷径分支用 1×1 卷积对齐通道（[DDPM 第 6.3 节](/deep-learning/ddpm-from-scratch/#63-带时间条件的残差块timeresblock)）。

**小实验：深度、残差和归一化。** 同样在螺旋数据上，比较三种 MLP：普通堆叠（plain）、每层加残差（residual）、残差并在每个分支前加 LayerNorm（pre-norm，Transformer 的标准写法）。宽度 64，用 Adam 训练 1500 步。

| 网络 | 深度 | 初始时第一层的梯度范数 | 最终训练损失 | 验证准确率 |
|---|---|---|---|---|
| plain | 4 | 1.6e-3 | 0.044 | 0.988 |
| plain | 32 | **2.2e-14** | 1.098 | **0.313** |
| residual | 4 | 0.13 | 0.014 | 0.987 |
| residual | 32 | **59.9** | 0.063 | 0.988 |
| residual + LayerNorm | 4 | 0.13 | 0.012 | 0.988 |
| residual + LayerNorm | 32 | 0.66 | 0.049 | 0.986 |

<figure>
<img src="/deep-learning/assets/nn-basics/depth-residual.png" alt="32 层网络三种结构的训练损失" style="max-width:620px">
<figcaption>32 层时，普通 MLP 的梯度在初始时就消失了（第一层梯度 2e-14），损失停在 ln 3 ≈ 1.10，准确率等于随机猜测；加残差后可以训练，但初始梯度和损失都很大（损失从约 150 开始）；再加 LayerNorm，初始梯度和损失都回到正常范围。</figcaption>
</figure>

残差解决了“梯度传不回去”，但每一层的输出都直接加到主干上，32 层叠加后数值会越来越大；归一化把每个分支的输入拉回固定尺度，两者配合，网络才在任何深度下都稳定。

### 4.3 归一化

**归一化层**把每层的激活值重新调整到固定的均值和方差，防止数值在层层传递中越来越大或越来越小，让训练更稳定、可以用更大的学习率。本节比较四种常用的归一化，再介绍让条件信息控制网络每一层的条件归一化。

#### 4.3.1 四种归一化

归一化层把一组数减去均值、除以标准差，再乘以可学习的缩放 $$\gamma$$、加上可学习的平移 $$\beta$$：

<span id="eq-25"></span>

$$
\begin{aligned}
\hat x &= \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \\
y &= \gamma\,\hat x + \beta.
\end{aligned} \tag{25}
$$

其中 $$x$$ 是参与统计的一组数中的一个；$$\mu$$ 和 $$\sigma^2$$ 是这组数的均值和方差；$$\epsilon$$ 是防止除以 0 的小常数（常用 1e-5）；$$\hat x$$ 是标准化后的值，这组数的均值变成 0、方差变成 1；$$\gamma$$、$$\beta$$ 是可学习的参数（每个通道或每个特征维各一个，初始为 1 和 0），让网络在需要时把尺度和偏移再调回来。这里的 $$\beta$$ 与 Adam 的 $$\beta_1, \beta_2$$ 无关。

不同的归一化方法，区别只在于**在哪些维度上统计** $$\mu$$ 和 $$\sigma^2$$ [[9]](#ref-9)：

| 方法 | 对图像 `(B, C, H, W)` 的统计范围 | 对序列 `(B, N, D)` | 依赖 batch | 主要用在 |
|---|---|---|---|---|
| BatchNorm | 每个通道，跨 `B, H, W` | — | 是 | 传统 CNN、DCGAN |
| LayerNorm | 每个样本，跨 `C, H, W` | 每个 token，跨 `D` | 否 | Transformer、DiT |
| GroupNorm | 每个样本的每组通道，跨 `C/G, H, W` | — | 否 | 扩散模型的 U-Net、VAE |
| RMSNorm | — | 每个 token，只除以均方根（root mean square，RMS），不减均值 | 否 | LLaMA 等 LLM、Stable Diffusion 3 中对注意力 query 和 key 的归一化 |

下面的交互图把表中“统计范围”一列画了出来，另外加上了 InstanceNorm（每个样本的每个通道单独统计）。可以对照着看：LayerNorm 和 InstanceNorm 分别是 GroupNorm 在 $$G = 1$$ 和 $$G = C$$ 时的特例，只有 BatchNorm 的一组统计量跨越了不同的样本。

<figure class="viz-figure">
<div class="viz" data-viz="norm"><p class="viz-fallback">这里是一个对比四种归一化统计范围的交互图，需要启用 JavaScript 才能显示。统计范围见上表。</p></div>
<figcaption>四种归一化的统计范围：每个小方阵是一个样本（行是通道，列是展平的 H·W 个位置），同一种颜色的格子共用一组均值和方差。切换方法、拖动滑块改变 B、C、H、W 和 GroupNorm 的组数；悬停或点一个格子，高亮和它一起统计的元素，下方显示这一组数归一化前后的分布。数值是随机生成的示例。</figcaption>
</figure>

**1. BatchNorm 的 train / eval 差异。** 训练时用当前 batch 的统计量（方差用有偏估计，分母为 $$m$$），同时维护一份滑动平均的 `running_mean` / `running_var`（PyTorch 更新 `running_var` 时采用分母为 $$m-1$$ 的 Bessel 无偏校正，手写核对时要注意这一处差一个 $$\frac{m}{m-1}$$ 系数）；`eval()` 后改用滑动平均值。所以 BatchNorm 在 batch 很小时统计量不准，并且训练和推理的行为不一致。极端情况下每个通道只有一个值参与统计（例如 `BatchNorm1d` 的输入是 `(1, C)`），训练模式会直接报错；`BatchNorm2d` 在 $$B = 1$$ 时还能用 $$H \times W$$ 个值统计，可以运行，但统计量只来自一张图。扩散模型的 batch 往往很小、而且每张图的噪声水平不同，混在一起统计没有意义，所以 U-Net 用不依赖 batch 的 GroupNorm（通常 32 组）。

**2. BatchNorm 的双刃剑。** BatchNorm 让网络对初始化和权重缩放不再敏感：每层的输入都被拉回均值 0、方差 1，即使前面某层的权重大了 10 倍，归一化也会把它抵消，所以大学习率、较随意的初始化也能训练，这是它当年能训练很深网络的原因 [[9]](#ref-9)。但代价同样来自“跨样本统计”：

- 同一个 batch 内的样本被**耦合**起来，一个样本的输出依赖同批的其他样本。这带来一点噪声，起到隐式正则化的作用，但也是训练、推理行为不一致（`running_mean` / `running_var` 与 batch 统计量不同）、batch 太小时不稳定、不同样本之间“互相泄露”的根源；
- 插入位置要对：线性层、卷积层之后、非线性之前最常见，并且它自带平移 $$\beta$$，前一层的偏置变得多余；
- 维度要对：`nn.BatchNorm1d` 的输入是 `(B, C)` 或 `(B, C, L)`，序列模型里 `(B, L, C)` 的布局很容易用错（见[第 4.1.4 节](#414-一维因果卷积与层级感受野)）。

**3. 反向传播的闭式。** BatchNorm 的均值、方差都依赖整个 batch，反向时每个输入 $$x_i$$ 的梯度要把“直接路径”“经过均值的路径”“经过方差的路径”三项合并。对一个特征，设 batch 大小为 $$m$$，$$\hat x_i$$ 是标准化后的值，$$g_i = \partial\mathcal{L}/\partial\hat x_i$$（由 $$y_i = \gamma\hat x_i + \beta$$，它等于 $$\gamma\,\partial\mathcal{L}/\partial y_i$$），$$\sigma^2$$ 是这个特征在 batch 上的方差，则

$$
\frac{\partial \mathcal{L}}{\partial x_i} = \frac{1}{m\sqrt{\sigma^2+\epsilon}}\Big(m\,g_i - \sum_j g_j - \hat x_i\sum_j g_j\hat x_j\Big).
$$

括号里三项分别对应直接路径、减去均值带来的修正、除以标准差带来的修正。结果是一个只需两个求和（$$\sum g_j$$、$$\sum g_j\hat x_j$$）的简洁形式，不需要把均值、方差的计算图一步步展开。它还说明了一个有意思的性质：括号内对 $$i$$ 求和为 0，所以 BatchNorm 的反向梯度在 batch 内的和恒为 0，与前向“去均值”呼应。

这个闭式可以直接推出来。 记 $$\hat\sigma = \sqrt{\sigma^2 + \epsilon}$$，$$\hat x_j = (x_j - \mu)/\hat\sigma$$，其中 $$\mu = \frac1m\sum_k x_k$$，$$\sigma^2 = \frac1m\sum_k (x_k - \mu)^2$$。每个 $$\hat x_j$$ 都通过 $$\mu$$ 和 $$\hat\sigma$$ 依赖所有 $$x_i$$，所以 $$\partial\mathcal{L}/\partial x_i = \sum_j g_j\,\partial\hat x_j/\partial x_i$$。先求两个中间量的导数：

$$
\frac{\partial\mu}{\partial x_i} = \frac1m, \qquad
\frac{\partial\sigma^2}{\partial x_i} = \frac2m(x_i - \mu), \qquad
\frac{\partial\hat\sigma}{\partial x_i} = \frac{1}{2\hat\sigma}\cdot\frac{\partial\sigma^2}{\partial x_i} = \frac{\hat x_i}{m}.
$$

求 $$\sigma^2$$ 的导数时，经过 $$\mu$$ 的那一项是 $$-\frac2m\sum_k (x_k - \mu)\cdot\frac1m = 0$$，因为偏差之和为 0。再对 $$\hat x_j = (x_j - \mu)/\hat\sigma$$ 用商的求导法则（$$\delta_{ij}$$ 在 $$i = j$$ 时为 1，否则为 0）：

$$
\frac{\partial\hat x_j}{\partial x_i}
= \frac{\delta_{ij} - \frac1m}{\hat\sigma} - \frac{x_j - \mu}{\hat\sigma^2}\cdot\frac{\hat x_i}{m}
= \frac{1}{\hat\sigma}\Big(\delta_{ij} - \frac1m - \frac{\hat x_i\hat x_j}{m}\Big).
$$

乘以 $$g_j$$ 对 $$j$$ 求和，三项分别得到 $$g_i$$、$$-\frac1m\sum_j g_j$$、$$-\frac{\hat x_i}{m}\sum_j g_j\hat x_j$$，提出 $$\frac1m$$ 就是上面的闭式。对 $$i$$ 求和时，用 $$\sum_i\hat x_i = 0$$，括号内三项之和为 $$m\sum_j g_j - m\sum_j g_j - 0 = 0$$。

**4. 归一化对梯度流和尺度不变性的影响。** 归一化层不仅能稳住前向激活的均值和方差，更重要的是改变了**权重的尺度不变性**与**反向梯度流**：

1. **尺度不变性带来自动步长调节**：忽略极小项 $$\epsilon$$，把线性层权重放大 $$\alpha > 0$$ 倍（$$W \to \alpha W$$）会使预激活 $$x \to \alpha x$$、$$\mu \to \alpha\mu$$、$$\sigma \to \alpha\sigma$$，标准化输出 $$\hat x(\alpha W) = \hat x(W)$$ 完全不变。对等式两边求导可得
   $$
   \begin{aligned}
   \hat x(\alpha W) &= \hat x(W) \\
   \Longrightarrow\quad \frac{\partial \mathcal{L}}{\partial (\alpha W)} &= \frac{1}{\alpha}\,\frac{\partial \mathcal{L}}{\partial W}.
   \end{aligned}
   $$
   也就是说，权重范数越大，收到的梯度反而按 $$1/\alpha$$ 自动缩小；权重范数越小，梯度反而放大。这相当于给每层装了一个“自动阻尼器”，让训练对学习率和初始化尺度都钝感得多。
2. **BatchNorm 与 LayerNorm 的差异在“耦合维度”**：
   - **BatchNorm** 沿 batch 统计，对**每个输出通道的权重行** $$W_{o,:} \to \alpha_o W_{o,:}$$ 都独立具有尺度不变性，且反向梯度在 batch 维上满足 $$\sum_{i=1}^m \partial\mathcal{L}/\partial x_i = 0$$。但代价是样本间梯度互相耦合：小 batch 或扩散模型（同一 batch 内不同样本噪声水平差异极大）下，跨样本统计会引入有害噪声。
   - **LayerNorm** 沿特征维 $$D$$ 统计，对**整层权重矩阵** $$W \to \alpha W$$ 具有尺度不变性，前向与反向均保持样本间、token 间完全独立；其反向梯度与上面的闭式同构（同样减去均值并扣掉沿 $$\hat x$$ 方向的投影，只是求和从 batch 维换成特征维 $$D$$），完整推导与手写实现见[手写 GPT-2 反向传播第 6 节](/deep-learning/gpt2-backprop/#6-layernorm)。

**5. RMSNorm** 去掉了减均值这一步，只除以均方根（root mean square；它的动机、数值细节和在 Llama 里的实现见[Llama 篇第 4 节](/deep-learning/gpt2-to-llama/#4-rmsnorm)）：

<span id="eq-26"></span>

$$
y = \gamma\,\frac{x}{\sqrt{\frac1D\sum_{i=1}^{D} x_i^2 + \epsilon}}. \tag{26}
$$

其中 $$x \in \mathbb{R}^D$$ 是一个 token 的特征向量，$$x_i$$ 是它的第 $$i$$ 维，$$D$$ 是特征维度，分母是均方根（各维平方的平均再开方）；$$\gamma \in \mathbb{R}^D$$ 是可学习的缩放，逐元素相乘；没有 $$\beta$$。计算更省，效果和 LayerNorm 相当。

```python
x = torch.randn(8, 6, 5, 5) * 3 + 1
def norm(x, dims):                                        # 在给定维度上标准化
    return (x - x.mean(dims, keepdim=True)) / (x.var(dims, unbiased=False, keepdim=True)
                                               + 1e-5).sqrt()
print((norm(x, (0, 2, 3)) - nn.BatchNorm2d(6)(x)).abs().max())  # BatchNorm：跨 B,H,W
# LayerNorm：每个样本跨 C,H,W
print((norm(x, (1, 2, 3)) - nn.LayerNorm([6, 5, 5],
                                         elementwise_affine=False)(x)).abs().max())
g = norm(x.view(8, 2, 3, 5, 5), (2, 3, 4)).view_as(x)  # GroupNorm：2 组，每组 3 个通道
print((g - nn.GroupNorm(2, 6, affine=False)(x)).abs().max())
t = torch.randn(2, 7, 16)
print((t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
       - nn.RMSNorm(16, eps=1e-6, elementwise_affine=False)(t)).abs().max())     # RMSNorm
```

#### 4.3.2 条件归一化

**条件归一化**是归一化层的一个变体：把 $$\gamma$$、$$\beta$$ 从固定参数换成**由条件 $$c$$ 算出来的值**（通常用一个小 MLP），就能让条件（时间步、类别、风格等）控制网络的每一层：

<span id="eq-27"></span>

$$
y = \gamma(c)\,\hat x + \beta(c). \tag{27}
$$

其中 $$\hat x$$ 是[式 (25)](#eq-25) 标准化后的值，$$c$$ 是条件向量（如时间步的嵌入），$$\gamma(c)$$、$$\beta(c)$$ 是由 $$c$$ 经过一个小网络算出的缩放和平移，每个样本可以不同。

这一招在生成模型里反复出现：风格迁移的 AdaIN（adaptive instance normalization）、StyleGAN（$$c$$ 是风格向量）、扩散 U-Net 的时间步注入（有的实现用时间嵌入生成 GroupNorm 之后的 scale 和 shift）、[DiT](/deep-learning/dit/) 的 adaLN（$$c$$ 是时间和类别嵌入，见 [DiT 第 5.3 节](/deep-learning/dit/#53-adaln让条件控制每一层的归一化)）。

### 4.4 编码器-解码器结构

**编码器-解码器**结构先把输入压缩成一个较小的中间表示，再从它恢复出输出。本节介绍最简单的 AutoEncoder（以及它和 PCA（principal component analysis）的关系），和扩散模型的经典主干 U-Net。

#### 4.4.1 AutoEncoder

**自编码器**（AutoEncoder）是一个学着“先压缩、再还原”自己输入的网络。它由编码器 $$z = f_\phi(x)$$ 和解码器 $$\hat x = g_\theta(z)$$ 组成，训练目标是重建输入：

<span id="eq-28"></span>

$$
\mathcal{L} = \lVert x - g_\theta(f_\phi(x))\rVert^2. \tag{28}
$$

其中 $$x$$ 是输入（例如一张图拉平的向量），$$f_\phi$$ 是编码器，下标 $$\phi$$ 表示它的参数；$$z$$ 是编码，也叫 latent（隐变量）；$$g_\theta$$ 是解码器，参数为 $$\theta$$；$$\hat x$$ 是重建结果；$$\lVert\cdot\rVert^2$$ 是各分量差的平方和。中间的 $$z$$ 维度远小于 $$x$$，网络被迫学到数据的压缩表示。它不需要标签，是无监督学习的一种。

**和 PCA 的关系。** **PCA**（principal component analysis，主成分分析，完整推导与代码实现见[数学基础第 12.5 节](/deep-learning/math-foundation/#125-主成分分析pca)）是经典的线性降维方法：找出数据方差最大的 $$k$$ 个相互正交的方向（主成分），把数据投影到这些方向上，可以用矩阵的奇异值分解（singular value decomposition，SVD，见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)）直接算出。编码器、解码器都是**没有激活函数的线性层**、损失是 MSE 时，自编码器的最优解张成的子空间就是 PCA 的前 $$k$$ 个主成分，重建误差和 PCA 相同（证明见[生成模型概览第 5.3 节](/deep-learning/generative-models/#53-和-pca-的关系)）。加上非线性后，自编码器能学到弯曲的低维结构，PCA 不能。

```python
# 20 维数据，内在 3 维
Z = torch.randn(4000, 3); X = Z @ torch.randn(3, 20) + 0.05 * torch.randn(4000, 20)
X = X - X.mean(0)
_, _, Vh = torch.linalg.svd(X, full_matrices=False)
k = 2
pca_err = ((X - X @ Vh[:k].T @ Vh[:k]) ** 2).mean()
enc, dec = nn.Linear(20, k, bias=False), nn.Linear(k, 20, bias=False)
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-2)
for _ in range(3000):
    loss = ((dec(enc(X)) - X) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(pca_err, loss)  # 两者几乎相等（实验中 k=2：0.5034 vs 0.5035；k=3：0.00211 vs 0.00214）
```

普通自编码器不约束 latent 的分布，随便取一个 $$z$$ 解码出来往往不是合理的图像，所以不能直接用来生成，原因和例子见[生成模型概览第 5.4 节](/deep-learning/generative-models/#54-为什么普通-autoencoder-不能直接生成)。[VAE](/deep-learning/generative-models-1-vae/) 给 $$z$$ 加上“接近标准高斯”的约束，解决了这个问题；[LDM](/deep-learning/latent-diffusion/) 则先训练一个自编码器做压缩，再在 $$z$$ 空间里训练扩散模型。去噪自编码器、[MAE](/deep-learning/generative-models/#55-autoencoder-的变体和后续用途)（masked autoencoder，掩码自编码器）等变体和 latent 压缩器的用法见[生成模型概览第 5.5 节](/deep-learning/generative-models/#55-autoencoder-的变体和后续用途)。

#### 4.4.2 U-Net

U-Net [[11]](#ref-11) 是一个编码器-解码器，加上**跨层连接**（skip connection）：编码器每个分辨率的特征图，直接拼接（`torch.cat` 在通道维）到解码器同分辨率的位置。

- 编码器逐级下采样，感受野扩大，获取全局信息；
- 解码器逐级上采样，恢复分辨率；
- 跨层连接把编码器的高分辨率细节直接送到解码器，不必全部挤过低分辨率的瓶颈。

输出和输入同样大小，并且每个像素都同时依赖局部细节和全局上下文，这正是“逐像素预测噪声”所需要的，所以 U-Net 成为扩散模型的标准主干（直到 [DiT](/deep-learning/dit/) 用 Transformer 取代它）。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="一个两级 U-Net 的结构：编码器下采样、解码器上采样、跨层连接">
  <defs><marker id="ua" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker>
  <marker id="ub" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e0662b"/></marker></defs>
  <rect x="20" y="40" width="110" height="46" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="75" y="60" text-anchor="middle">e1：卷积</text><text x="75" y="77" text-anchor="middle" class="sm">(B, c, 28, 28)</text>
  <rect x="170" y="150" width="120" height="46" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="230" y="170" text-anchor="middle">e2：stride 2 卷积</text><text x="230" y="187" text-anchor="middle" class="sm">(B, 2c, 14, 14)</text>
  <rect x="320" y="150" width="120" height="46" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="380" y="170" text-anchor="middle">mid：卷积</text><text x="380" y="187" text-anchor="middle" class="sm">(B, 2c, 14, 14)</text>
  <rect x="470" y="150" width="120" height="46" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="530" y="170" text-anchor="middle">up：转置卷积</text><text x="530" y="187" text-anchor="middle" class="sm">(B, c, 28, 28)</text>
  <rect x="610" y="40" width="130" height="46" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="675" y="60" text-anchor="middle">拼接后卷积 → 输出</text><text x="675" y="77" text-anchor="middle" class="sm">(B, 1, 28, 28)</text>
  <g stroke="#667085" stroke-width="1.4" fill="none" marker-end="url(#ua)">
    <path d="M100,86 L190,148"/><line x1="290" y1="173" x2="318" y2="173"/><line x1="440" y1="173" x2="468" y2="173"/><path d="M560,150 L650,88"/>
  </g>
  <path d="M130,58 L606,58" stroke="#e0662b" stroke-width="1.6" stroke-dasharray="6 4" fill="none" marker-end="url(#ub)"/>
  <text x="368" y="48" text-anchor="middle" class="sm">跨层连接：e1 的输出直接拼接到解码器（通道维 torch.cat）</text>
  <text x="140" y="232" class="sm">编码器：分辨率减半、通道翻倍</text>
  <text x="470" y="232" class="sm">解码器：分辨率加倍、通道减半</text>
</svg>
<figcaption>一个两级 U-Net。扩散模型的 U-Net 还会在每个 ResBlock 里注入时间嵌入，在低分辨率层加入注意力。</figcaption>
</figure>

```python
class TinyUNet(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        # 归一化都用不依赖 batch 的 GroupNorm，激活用 SiLU，和扩散模型的 U-Net 一致
        # e1：k=3、p=1 保持 28×28，通道 1 → c
        self.e1  = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.GroupNorm(4, c),
                                 nn.SiLU())
        # e2：stride 2 把尺寸减半到 14×14，通道翻倍
        self.e2  = nn.Sequential(nn.Conv2d(c, 2*c, 3, stride=2, padding=1),
                                 nn.GroupNorm(8, 2*c), nn.SiLU())
        # mid：在低分辨率上继续卷积，感受野更大
        self.mid = nn.Sequential(nn.Conv2d(2*c, 2*c, 3, padding=1), nn.GroupNorm(8, 2*c),
                                 nn.SiLU())
        # up：k=4 能被 s=2 整除，没有棋盘格（第 4.1.3 节）；通道减半回 c
        self.up  = nn.ConvTranspose2d(2*c, c, 4, stride=2, padding=1)
        # d1 的输入是拼接后的 2c 个通道
        self.d1  = nn.Sequential(nn.Conv2d(2*c, c, 3, padding=1), nn.GroupNorm(4, c),
                                 nn.SiLU())
        # out：1×1 卷积投影回 1 个通道，不加激活，输出可以是任意实数
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):                   # x: (B, 1, 28, 28)
        h1 = self.e1(x)                     # (B, c, 28, 28)，留给跨层连接
        h = self.mid(self.e2(h1))           # (B, 2c, 14, 14)
        h = self.up(h)                      # (B, c, 28, 28)
        # 跨层连接：解码器的特征和编码器的高分辨率细节在通道维拼接，(B, 2c, 28, 28)
        h = torch.cat([h, h1], dim=1)
        return self.out(self.d1(h))         # (B, 1, 28, 28)

print(TinyUNet()(torch.randn(2, 1, 28, 28)).shape)   # torch.Size([2, 1, 28, 28])
```

带时间嵌入和注意力的完整版本见 [DDPM 从零实现第 6 节](/deep-learning/ddpm-from-scratch/#6-噪声预测网络)，Stable Diffusion 1.5 的真实 U-Net 见 [Stable Diffusion 拆解第 6 节](/deep-learning/stable-diffusion/#6-u-net带时间和文本条件的去噪网络)和[第 7 节](/deep-learning/stable-diffusion/#7-精确的-sd-15-u-net逐模块实现)。

### 4.5 序列与嵌入

文本 token、类别标签这类离散的输入，要先变成向量才能送进网络；序列数据还需要能处理任意长度的结构。本节介绍 Embedding，以及 Transformer 出现之前处理序列的标准方法 RNN。

#### 4.5.1 Embedding

**Embedding**（嵌入）把每个离散的 id 映射成一个可学习的向量。`nn.Embedding(V, D)` 是一张 $$V \times D$$ 的表，输入整数 id，输出对应的那一行。它等价于“one-hot 向量乘以权重矩阵”，只是不用真的构造 one-hot：

<span id="eq-29"></span>

$$
\operatorname{Embedding}(i) = \text{onehot}(i)^\top W = W_{i,:}. \tag{29}
$$

其中 $$i \in \{0, \dots, V-1\}$$ 是输入的 id，$$V$$ 是 id 的总数（例如词表大小），$$D$$ 是向量维度；$$W \in \mathbb{R}^{V \times D}$$ 是可学习的嵌入表；$$\text{onehot}(i)$$ 是长度为 $$V$$、第 $$i$$ 位为 1 的向量；$$W_{i,:}$$ 表示 $$W$$ 的第 $$i$$ 行。一个 one-hot 向量乘矩阵，结果就是把那一行挑出来。

文本的 token（见[Transformer 篇第 3.2.1 节](/deep-learning/transformer-study/#321-输入-embedding)）、扩散模型的类别标签都先经过 Embedding 变成向量。

**为什么查表和 one-hot 乘矩阵是同一件事，以及它为什么能“学到几何”。** 这与[第 2.2.2 节](#222-交叉熵与-one-hot)的 bigram 单层网络是同一个观察：one-hot 输入的 $$x^\top W$$ 就是挑出 $$W$$ 的一行，所以 $$W$$ 的第 $$i$$ 行既可以看成“id 为 $$i$$ 的向量”，也可以看成“输入为 $$i$$ 时的权重”。反向传播时，只有被查到的那几行拿到梯度（one-hot 为 0 的位置乘出来的梯度为 0；重复出现的 id 需把多份梯度累加，见[手写 GPT-2 反向传播第 8 节](/deep-learning/gpt2-backprop/#8-残差和-embedding梯度的分叉与汇合)），所以一次更新只改动 batch 里出现过的 id；而且频繁出现的 id 更新得更多。

训练目标会让**上下文相似的 id 得到相似的向量**：如果两个字符经常出现在相似的前后文里（比如元音 a、e、i、o、u），为了让后面的预测损失更小，网络会把它们放在 embedding 空间里相近的位置，因为下游层对相近的输入给出相近的输出。Karpathy 在字符级模型里把 embedding 降到二维画图，元音、辅音、句点等符号会自然聚成几簇；词向量里“语义相近的词靠得近”也是同样的原因 [[14]](#ref-14)。这种几何结构不是人为规定的，而是“预测下一个符号”的训练目标逼出来的，也是后面 Transformer 里 token embedding 能迁移的基础。

```python
# ---------- NumPy ----------
V, D = 10, 4
W = np.random.randn(V, D)                # 嵌入表：第 i 行就是 id = i 的向量
ids = np.array([3, 7, 3])
onehot = np.eye(V)[ids]                  # (3, V)
print(np.abs(W[ids] - onehot @ W).max()) # 0：查表 = one-hot 乘矩阵，式 (29)

# ---------- PyTorch ----------
emb = nn.Embedding(V, D)
emb.weight.data = torch.from_numpy(W)
# 输出：0
print(np.abs(emb(torch.from_numpy(ids)).detach().numpy() - W[ids]).max())
```

> **把上下文嵌入拼平时的 `view` 零拷贝 vs `cat` 拷贝**：如果一个窗口取了 $$T$$ 个 token，查表得到 `(B, T, D)`，想拼成 `(B, T*D)` 送进线性层，应优先写 `x.view(B, -1)`（或 `x.reshape(B, -1)`）而不是把 `T` 个切片 `torch.cat` 起来。PyTorch 张量底层都是一段连续的一维内存（`storage`），`view` 只改形状和步长（stride）元数据，**零内存拷贝**；而 `torch.cat` 会新分配一整块显存把数据复制一遍。只有张量经 `transpose` 等操作变成非连续（`is_contiguous() == False`）时，`view` 才会报错，此时用 `.contiguous().view(...)` 或 `.reshape(...)`。

#### 4.5.2 RNN

**循环神经网络**（RNN）按时间步依次处理序列，用一个**隐状态** $$h_t$$ 记住到目前为止看过的内容。每一步用当前输入和上一步的隐状态算出新的隐状态：

<span id="eq-30"></span>

$$
h_t = \tanh(W_{ih}x_t + W_{hh}h_{t-1} + b). \tag{30}
$$

其中 $$t = 1, 2, \dots, T$$ 是时间步（序列中的位置），$$T$$ 是序列长度；$$x_t \in \mathbb{R}^{d_x}$$ 是第 $$t$$ 步的输入（如一个词的嵌入）；$$h_t \in \mathbb{R}^{d_h}$$ 是第 $$t$$ 步的隐状态，$$h_0 = 0$$；$$W_{ih} \in \mathbb{R}^{d_h \times d_x}$$ 把输入映射到隐状态空间（下标 ih 表示 input→hidden），$$W_{hh} \in \mathbb{R}^{d_h \times d_h}$$ 把上一步的隐状态映射过来（hidden→hidden）；$$b$$ 是偏置；tanh 把结果限制在 (−1, 1)。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 215" role="img" aria-label="RNN 沿时间展开：每一步用同一组权重，由上一步隐状态和当前输入算出新的隐状态">
  <defs><marker id="rn-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker><marker id="rn-o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#b5651d"/></marker></defs>
  <text x="60" y="100" text-anchor="middle">h<tspan dy="4" font-size="0.78em">0</tspan><tspan dy="-4">​</tspan> = 0</text>
  <rect x="130" y="73" width="80" height="44" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="170" y="100" text-anchor="middle">tanh(·)</text>
  <line x1="100" y1="95" x2="128" y2="95" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="105" y="87" text-anchor="middle" class="sm">W<tspan dy="4" font-size="0.78em">hh</tspan><tspan dy="-4">​</tspan></text>
  <line x1="170" y1="157" x2="170" y2="119" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="170" y="173" text-anchor="middle">x<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan></text>
  <text x="188" y="142" text-anchor="start" class="sm">W<tspan dy="4" font-size="0.78em">ih</tspan><tspan dy="-4">​</tspan></text>
  <line x1="210" y1="95" x2="212" y2="95" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="230" y="100" text-anchor="middle">h<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan></text>
  <rect x="300" y="73" width="80" height="44" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="340" y="100" text-anchor="middle">tanh(·)</text>
  <line x1="248" y1="95" x2="298" y2="95" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="275" y="87" text-anchor="middle" class="sm">W<tspan dy="4" font-size="0.78em">hh</tspan><tspan dy="-4">​</tspan></text>
  <line x1="340" y1="157" x2="340" y2="119" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="340" y="173" text-anchor="middle">x<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan></text>
  <text x="358" y="142" text-anchor="start" class="sm">W<tspan dy="4" font-size="0.78em">ih</tspan><tspan dy="-4">​</tspan></text>
  <line x1="380" y1="95" x2="382" y2="95" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="400" y="100" text-anchor="middle">h<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan></text>
  <rect x="470" y="73" width="80" height="44" rx="6" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.2"/>
  <text x="510" y="100" text-anchor="middle">tanh(·)</text>
  <line x1="418" y1="95" x2="468" y2="95" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="445" y="87" text-anchor="middle" class="sm">W<tspan dy="4" font-size="0.78em">hh</tspan><tspan dy="-4">​</tspan></text>
  <line x1="510" y1="157" x2="510" y2="119" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="510" y="173" text-anchor="middle">x<tspan dy="4" font-size="0.78em">3</tspan><tspan dy="-4">​</tspan></text>
  <text x="528" y="142" text-anchor="start" class="sm">W<tspan dy="4" font-size="0.78em">ih</tspan><tspan dy="-4">​</tspan></text>
  <line x1="550" y1="95" x2="552" y2="95" stroke="#475467" stroke-width="1.3" marker-end="url(#rn-a)"/>
  <text x="570" y="100" text-anchor="middle">h<tspan dy="4" font-size="0.78em">3</tspan><tspan dy="-4">​</tspan></text>
  <text x="605" y="100" text-anchor="start">…</text>
  <path d="M570,77 C570,28 230,28 230,77" fill="none" stroke="#b5651d" stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#rn-o)"/>
  <text x="400" y="30" text-anchor="middle" class="sm">反向：∂h<tspan dy="4" font-size="0.78em">3</tspan><tspan dy="-4">​</tspan>/∂h<tspan dy="4" font-size="0.78em">1</tspan><tspan dy="-4">​</tspan> = diag(1 − h<tspan dy="4" font-size="0.78em">3</tspan><tspan dy="-4">​</tspan><tspan dy="-5" font-size="0.78em">2</tspan><tspan dy="5">​</tspan>) W<tspan dy="4" font-size="0.78em">hh</tspan><tspan dy="-4">​</tspan> · diag(1 − h<tspan dy="4" font-size="0.78em">2</tspan><tspan dy="-4">​</tspan><tspan dy="-5" font-size="0.78em">2</tspan><tspan dy="5">​</tspan>) W<tspan dy="4" font-size="0.78em">hh</tspan><tspan dy="-4">​</tspan></text>
  <text x="380" y="200" text-anchor="middle" class="sm">三个蓝框是同一个模块，共用同一组 W<tspan dy="4" font-size="0.78em">ih</tspan><tspan dy="-4">​</tspan>、W<tspan dy="4" font-size="0.78em">hh</tspan><tspan dy="-4">​</tspan>、b</text>
</svg>
<figcaption>把 RNN 沿时间展开，就是一个层数等于序列长度、每层共享权重的深网络。前向必须从左到右逐步计算；反向时梯度沿橙色虚线从后往前传，每经过一步就乘一次 W<sub>hh</sub> 和 tanh 的导数。</figcaption>
</figure>

所有时间步共享同一组权重。它的两个问题是：必须逐步计算，无法并行；信息要经过很多步的连乘才能传到远处，容易梯度消失，长距离依赖学不好（LSTM（long short-term memory，长短期记忆网络）、GRU（gated recurrent unit，门控循环单元）用门控缓解了这一点）。Transformer 用注意力让任意两个位置直接交互，同时解决了这两个问题，见 [Transformer 第 1 节](/deep-learning/transformer-study/#1-背景从-rnn-seq2seq-到注意力)。

**为什么容易梯度消失。** 训练 RNN 时，把它沿时间展开成上图那样的深网络，再做普通的反向传播，这叫 BPTT（backpropagation through time，随时间反向传播）。由[式 (30)](#eq-30)，记 $$a_t = W_{ih}x_t + W_{hh}h_{t-1} + b$$，则 $$h_t = \tanh(a_t)$$，一步的雅可比是

$$
\frac{\partial h_t}{\partial h_{t-1}} = \operatorname{diag}\big(1 - h_t^2\big)\,W_{hh},
\qquad
\frac{\partial h_T}{\partial h_1} = \prod_{t=2}^{T}\operatorname{diag}\big(1 - h_t^2\big)\,W_{hh}.
$$

其中 $$\operatorname{diag}(1 - h_t^2)$$ 是对角线为 tanh 导数的对角矩阵，每个对角元都不超过 1。所以远处的梯度是同一个矩阵 $$W_{hh}$$ 的 $$T - 1$$ 次连乘：$$W_{hh}$$ 的最大奇异值（矩阵能把向量放大的最大倍数）小于 1 时，梯度随距离指数衰减；大于 1 时可能指数增长。这就是[第 2.3.3 节](#233-梯度消失与爆炸)的梯度消失和爆炸在序列上的样子，训练 RNN 时通常都要配合梯度裁剪。

```python
# ---------- NumPy ----------
# xs: (T, d_x)，W_ih: (d_h, d_x)，W_hh: (d_h, d_h)
def rnn_forward(xs, W_ih, W_hh, b_ih, b_hh):
    h = np.zeros(W_hh.shape[0])                  # h_0 = 0
    hs = []
    for x_t in xs:                               # 逐个时间步，必须串行
        # 式 (30)；PyTorch 有两个偏置，b = b_ih + b_hh
        h = np.tanh(W_ih @ x_t + b_ih + W_hh @ h + b_hh)
        hs.append(h)
    return np.stack(hs)                          # (T, d_h)：每一步的隐状态

# ---------- PyTorch ----------
rnn, seq = nn.RNN(4, 5, batch_first=True), torch.randn(1, 6, 4)
# out: (1, 6, 5) 每步隐状态，h_last: (1, 1, 5)
out, h_last = rnn(seq)
P = [p.detach().numpy() for p in
     (rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0)]
ours = rnn_forward(seq.numpy()[0], *P)
print(np.abs(ours - out.detach().numpy()[0]).max())   # ~1e-7
```

## 5. 训练循环

前面各章分别介绍了模型、损失、反向传播和优化器，本章把它们组装成训练循环。先用 NumPy 和 PyTorch 各写一个最小的训练循环并逐步对照，再给出本站实验代码共同使用的完整模板。

### 5.1 最小的训练循环：NumPy 与 PyTorch 对照

任何训练循环都是同样的四步，重复很多次：

1. **前向**：用当前参数算出预测和损失；
2. **反向**：算出损失对每个参数的梯度（[第 2.3 节](#23-反向传播与-autograd)）；
3. **更新**：优化器用梯度更新参数（[第 3.2 节](#32-优化器与学习率)）；
4. **清零**：把梯度清零，准备下一步（NumPy 版每步重新计算梯度，不需要这一步；PyTorch 的梯度会累加，必须清零）。

下面在一个三分类的二维螺旋数据集 [[12]](#ref-12) 上训练两层 MLP（隐藏层宽度 64，Kaiming 初始化）。为了让两边逐步可比，每一步都用全部 300 个样本（全量梯度下降），学习率固定为 0.5，训练 3000 步。NumPy 版手写反向传播和 SGD 更新，PyTorch 版从完全相同的初始参数出发，反向和更新交给 `loss.backward()` 和 `torch.optim.SGD`：

```python
# ---------- 数据：三类二维螺旋，每类 100 个点 ----------
def make_spiral(n=100, K=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k in range(K):
        r = np.linspace(0.05, 1, n)                                   # 半径
        # 角度 + 噪声
        t = np.linspace(4 * k, 4 * (k + 1), n) + 0.2 * rng.standard_normal(n)
        X.append(np.stack([r * np.sin(t), r * np.cos(t)], axis=1))
        y.append(np.full(n, k))
    return np.concatenate(X), np.concatenate(y)

X, y = make_spiral()                              # X: (300, 2)，y: (300,)
rng = np.random.default_rng(1)
H, lr, steps = 64, 0.5, 3000
# Kaiming 初始化：权重方差 2/d_in
init = [rng.standard_normal((2, H)) * np.sqrt(2 / 2), np.zeros(H),
        rng.standard_normal((H, 3)) * np.sqrt(2 / H), np.zeros(3)]

# ---------- NumPy：前向 → 损失 → 手写反向 → SGD 更新 ----------
W1, b1, W2, b2 = [a.copy() for a in init]
losses_np = []
for step in range(steps):
    h_pre = X @ W1 + b1                           # 前向
    h = np.maximum(0, h_pre)
    z = h @ W2 + b2
    p = softmax(z)
    losses_np.append(-np.log(p[np.arange(len(y)), y]).mean())   # 交叉熵
    # 反向（第 2.3.1 节的表）
    dz = p.copy(); dz[np.arange(len(y)), y] -= 1; dz /= len(y)
    dh_pre = (dz @ W2.T) * (h_pre > 0)
    grads = [X.T @ dh_pre, dh_pre.sum(0), h.T @ dz, dz.sum(0)]
    for param, g in zip((W1, b1, W2, b2), grads):
        # SGD：θ ← θ - η g，原地修改
        param -= lr * g
acc_np = (z.argmax(1) == y).mean()

# ---------- PyTorch：同样的初始值，同样的步骤，反向和更新交给框架 ----------
Xt, yt = torch.tensor(X), torch.tensor(y)
params = [torch.tensor(a, requires_grad=True) for a in init]
opt = torch.optim.SGD(params, lr=lr)
losses_pt = []
for step in range(steps):
    z_t = (Xt @ params[0] + params[1]).relu() @ params[2] + params[3]
    loss = F.cross_entropy(z_t, yt)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses_pt.append(loss.item())
acc_pt = (z_t.argmax(1) == yt).float().mean().item()

# 输出：1.244（接近 ln 3 ≈ 1.10）、0.012、1.0
print(losses_np[0], losses_np[-1], acc_np)
# 输出：两条损失曲线逐步相同
print(max(abs(a - b) for a, b in zip(losses_np, losses_pt)), acc_pt)
```

两条损失曲线在每一步都相同（差别在 $$10^{-16}$$ 量级，是浮点舍入），最终训练准确率都是 100%。初始损失是 1.244，接近 $$\ln 3 \approx 1.10$$（三个类别等概率时的交叉熵）。初始的 logits 不完全为 0，预测不是严格的等概率，所以略高于 $$\ln 3$$，但相差不大，说明初始化合理。实际训练中每步只随机取一个 mini-batch，并且要在验证集上评估，这些都在下面的完整模板里。

### 5.2 完整的训练循环模板

下面是本站各篇实验代码共同的骨架。和上面的最小循环相比，多了 mini-batch 数据加载、随机种子、AdamW、学习率调度、梯度裁剪、EMA、定期评估和保存 checkpoint（把模型和优化器的状态存到文件，中断后可以从这里继续训练）。

```python
import copy, math, torch, torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available()
                                                   else "cpu")

model = MyModel().to(device)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
total, warm = 10_000, 500
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm
                   else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

step = 0
while step < total:
    model.train()                                   # dropout、BatchNorm 进入训练模式
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)             # 梯度会累加，每步先清零
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():                       # EMA 更新
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        step += 1
        if step % 1000 == 0:
            model.eval()                            # 评估：eval 模式 + no_grad
            with torch.no_grad():
                acc = sum((ema(xv.to(device)).argmax(-1) == yv.to(device)).sum().item()
                          for xv, yv in val_loader) / len(val_loader.dataset)
            print(step, loss.item(), acc)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "opt": opt.state_dict(), "step": step}, "ckpt.pt")
            model.train()
        if step >= total:
            break
```

几个容易出错的地方：

- 忘记 `opt.zero_grad()`，梯度跨步累加，相当于学习率越来越大。
- 评估时忘记 `model.eval()`，dropout 仍在随机丢弃、BatchNorm 用了评估数据的统计量，结果偏低且不稳定。
- 张量和模型不在同一个设备上（`cuda` / `mps` / `cpu`，其中 `mps` 是 Apple 芯片上的 Metal Performance Shaders 后端）会直接报错；数据类型不一致（`float64` 的 numpy 数组转成张量后是 `float64`）也会报错或悄悄变慢。
- 学习率调度器的 `step()` 每个训练步调用一次还是每个 epoch 调用一次，要和调度函数的定义一致。
- checkpoint 只存 `model.state_dict()` 而不存优化器状态，恢复训练时 Adam 的 $$m, v$$ 从 0 开始，相当于重新 warmup。

多卡训练、混合精度、梯度累积见 [大规模训练](/deep-learning/large-scale-training/)。

### 5.3 代码检查

下面几条 `assert` 检查前文几个最容易写错的行为，运行时打印 `ok`。全文的数值结果和图可以用仓库里的 `code/foundations/nn_checks.py` 和 `code/foundations/nn_numpy.py` 复现。

```python
import torch, torch.nn as nn, torch.nn.functional as F
# 1) 交叉熵接收 logits
lg, y = torch.randn(4, 5), torch.randint(0, 5, (4,))
assert torch.allclose(F.cross_entropy(lg, y), -lg.log_softmax(-1)[range(4), y].mean())
# 2) 转置卷积 k=4, s=2, p=1 把尺寸翻倍
assert nn.ConvTranspose2d(1, 1, 4, 2, 1)(torch.zeros(1, 1, 16, 16)).shape[-1] == 32
# 3) dropout 在 eval 模式下是恒等映射
d = nn.Dropout(0.5).eval(); x = torch.randn(10)
assert torch.equal(d(x), x)
# 4) GroupNorm 不依赖 batch：单个样本和整个 batch 里的同一个样本结果相同
gn, xb = nn.GroupNorm(2, 4), torch.randn(3, 4, 5, 5)
assert torch.allclose(gn(xb)[:1], gn(xb[:1]), atol=1e-6)
print("ok")
```

## 6. 总结

| 主题 | 要点 | 在 PyTorch 中 |
|---|---|---|
| 线性层 | $$y = xW^\top + b$$，只作用于最后一维 | `nn.Linear(d_in, d_out)`，权重形状 `(d_out, d_in)` |
| 激活函数 | 没有它多层等于一层；扩散用 SiLU，Transformer 用 GELU / SwiGLU | `F.silu`、`F.gelu` |
| 分类损失 | softmax + 交叉熵 = 正确类别的负对数概率 | `F.cross_entropy(logits, y)`，传 logits |
| 二分类损失 | sigmoid + BCE | `F.binary_cross_entropy_with_logits` |
| 反向传播 | 链式法则；softmax + 交叉熵的梯度是 $$p - \text{onehot}(y)$$；用有限差分检查 | `loss.backward()`、`opt.zero_grad()` |
| 初始化 | 保持各层方差；新分支最后一层置零 | 默认即 Kaiming；`nn.init.zeros_` |
| 训练诊断 | 初始损失应为 $$\ln V$$；看激活饱和比例；各层 `update/data` ≈ 1e-3 | `F.cross_entropy` 的第 0 步值；`p.grad.std() / p.data.std()` |
| 优化器 | AdamW：自适应步长 + 解耦 weight decay | `torch.optim.AdamW` |
| 学习率 | warmup + 余弦；用指数增长的学习率扫描定量级 | `LambdaLR` |
| EMA | 参数滑动平均，扩散模型用它采样 | 见[第 3.2.3 节](#323-ema参数的滑动平均) |
| 过拟合 | 训练误差低、验证误差高；正则化强度在验证集上挑 | 划分训练集 / 验证集 |
| 正则化 | L2（= SGD 的 weight decay）、L1、dropout、数据增强、早停 | `weight_decay=`、`nn.Dropout`；`model.eval()` 关闭 dropout |
| 卷积 | 局部连接 + 权重共享；尺寸公式；感受野 $$r_l = r_{l-1} + (k_l - 1)\prod_{i<l} s_i$$ | `nn.Conv2d` |
| 转置卷积 | 卷积矩阵的转置，不是逆；注意棋盘格 | `nn.ConvTranspose2d(k=4, s=2, p=1)` 或插值 + 卷积 |
| 残差 | $$y = x + F(x)$$，梯度有恒等通路 | 写在 `forward` 里 |
| 序列卷积 | 因果卷积只在左侧补零；膨胀卷积感受野 $$2^L$$ | `nn.Conv1d` + `F.pad`；`BatchNorm1d` 要 `(B, C, L)` |
| 归一化 | BatchNorm 跨 batch 且耦合样本；LayerNorm / GroupNorm / RMSNorm 不依赖 batch | `nn.GroupNorm`、`nn.LayerNorm`、`nn.RMSNorm` |
| U-Net | 编码器 + 解码器 + 跨层拼接 | `torch.cat([h, skip], dim=1)` |
| Embedding | one-hot 乘矩阵 = 查表 | `nn.Embedding` |

## 7. 自检

1. 两个线性层之间如果不加激活函数，网络能表示什么样的函数？为什么？
2. `F.cross_entropy` 应该传 softmax 之后的概率还是 logits？传错了会怎样？
3. softmax 加交叉熵对 logits 的梯度是什么？第 2.3.1 节末尾手算的例子里，$$w = 0.5$$ 时损失对 $$w$$ 的梯度为什么是 $$-8$$？
4. 连续调用两次 `loss.backward()` 而不清零，`.grad` 里是什么？训练循环里为什么每步要 `zero_grad()`？
5. 权重方差取 $$1/d_{\text{in}}$$ 和 $$2/d_{\text{in}}$$ 分别适合什么激活函数？把所有层都初始化为 0 会怎样？
6. [式 (14)](#eq-14) 的动量缓冲 $$m$$ 和 Adam 的一阶矩有什么区别？
7. 对 SGD，L2 正则和 weight decay 为什么等价？对 Adam 为什么不等价？
8. dropout 训练时为什么要把保留的值除以 $$1 - p$$？推理时它做什么？
9. 一个 stride 2、$$k = 3$$、$$p = 1$$ 的卷积作用在 $$32 \times 32$$ 的输入上，输出尺寸是多少？转置卷积用 $$k = 3$$、$$s = 2$$ 为什么会出现棋盘格？
10. 残差连接为什么能让深层网络的梯度传回去？32 层的残差网络不加归一化时初始损失为什么很大？
11. BatchNorm 和 GroupNorm 分别在哪些维度上统计均值和方差？扩散模型的 U-Net 为什么用 GroupNorm？
12. 普通 AutoEncoder 和 PCA 是什么关系？它为什么不能直接用来生成？
13. 一个 27 类的分类网络刚初始化时，第 0 步的交叉熵应该是多少？如果看到 15，最可能是什么问题？怎么修？
14. `log10(lr * grad.std() / data.std())` 在训练中通常应该在多少附近？某一层比其他层高一个数量级说明什么？
15. 4 个 $$3 \times 3$$、stride 2 的卷积依次堆叠，最后一层的一个位置在输入上的感受野是多少？如果 stride 都是 1 呢？
16. Adam 第 1 步如果不做偏差修正（$$\beta_1 = 0.9$$，$$\beta_2 = 0.999$$），更新量 $$m_1/\sqrt{v_1}$$ 是多少？修正后是多少？
17. 为什么 BatchNorm 对输入的梯度在 batch 内的和恒为 0？
18. 为什么 RNN 很难学到长距离依赖？和 $$W_{hh}$$ 有什么关系？

<details markdown="1">
<summary>参考答案</summary>

1. 只能表示线性（仿射）函数：$$(xW_1)W_2 = x(W_1W_2)$$，多层线性层等价于一层（第 2.1.2 节）。
2. 传 logits，函数内部会做数值稳定的 log-softmax。如果先做 softmax 再传进去，相当于做了两次 softmax，损失和梯度都不对，而且不会报错。
3. 梯度是 $$(\operatorname{softmax}(z) - \text{onehot}(y))/B$$（第 2.3.1 节）。第 2.3.1 节末尾手算的例子里 $$\partial\mathcal{L}/\partial w = 2(wx - y)x = 2 \times (1 - 3) \times 2 = -8$$。
4. 两次梯度之和，因为 `.grad` 是累加的。不清零的话每一步的梯度都叠加了之前所有步的梯度，更新方向和大小都错了（第 2.3.2 节）。
5. $$1/d_{\text{in}}$$ 量级（Xavier）适合 tanh、sigmoid 和线性层；$$2/d_{\text{in}}$$（Kaiming）适合 ReLU，因为 ReLU 把一半的值置 0、方差减半。全部初始化为 0 时同一层的神经元梯度完全相同，永远一样，对称性无法打破（第 3.1 节）。
6. [式 (14)](#eq-14) 没有 $$1 - \beta$$ 因子，是带衰减的累加，梯度不变时趋于 $$g/(1 - \beta)$$；Adam 的一阶矩是指数滑动平均，趋于 $$g$$。两者只差常数因子 $$1/(1 - \beta)$$（第 3.2.1 节）。
7. SGD 下 L2 正则让梯度多出 $$\lambda\theta$$，一步更新等于先把参数乘以 $$1 - \eta\lambda$$ 再走梯度，正是 weight decay。Adam 会把加在梯度上的 $$\lambda\theta$$ 一起除以 $$\sqrt{\hat v}$$，梯度大的参数衰减得少，所以 AdamW 把 weight decay 单独做（第 3.3.2 节）。
8. 为了让输出的期望不变：$$\mathbb{E}[h'_i] = (1 - p) \cdot h_i/(1 - p) = h_i$$。推理时它是恒等映射，不需要再缩放（第 3.3.3 节）。
9. $$\lfloor(32 + 2 - 2 - 1)/2\rfloor + 1 = 16$$。转置卷积 $$k = 3$$、$$s = 2$$ 时 kernel 不能被 stride 整除，输出的不同位置被叠加的次数不同（1、2、4 交替），形成棋盘格（第 4.1.3 节）。
10. 残差块的雅可比是 $$I + \partial F/\partial x$$，恒等项让梯度能原样传回前面的层。不加归一化时每层的输出都直接加到主干上，32 层叠加后数值越来越大，logits 很大，初始损失约 150（第 4.2 节）。
11. BatchNorm 对每个通道跨 $$B, H, W$$ 统计；GroupNorm 对每个样本的每组通道跨 $$C/G, H, W$$ 统计，不依赖 batch。扩散模型的 batch 往往很小，而且每张图的噪声水平不同，混在一起统计没有意义（第 4.3.1 节）。
12. 编码器、解码器都是线性层、损失是 MSE 时，最优解张成的子空间就是 PCA 的前 $$k$$ 个主成分。它不约束 latent 的分布，随便取一个 $$z$$ 解码出来往往不是合理的图像（第 4.4.1 节）。
13. $$\ln 27 \approx 3.30$$。看到 15 说明初始 logits 极端，通常是输出层权重太大，网络一开始“自信地乱猜”，前几百步在把 logits 压回 0，损失曲线呈曲棍球杆形；把输出层权重乘 0.1 或 0.01、偏置置 0 即可（第 3.1.3 节）。
14. 约 $$-3$$，即每步更新约为参数的千分之一。明显更低说明学习率偏小；明显更高（如 $$-1$$）说明偏大。某一层比其他层高或低一个数量级，说明该层的初始化缩放与其他层不一致，学习节奏不同步（第 3.1.3 节）。
15. 由 $$r_l = r_{l-1} + (k_l - 1)\prod_{i<l} s_i$$，依次是 3、7、15、31，所以是 31；stride 都是 1 时每层只加 2，是 $$2 \times 4 + 1 = 9$$（第 4.1.2 节）。
16. $$m_1 = 0.1\,g$$，$$v_1 = 0.001\,g^2$$，$$m_1/\sqrt{v_1} = 0.1/\sqrt{0.001}\cdot\operatorname{sign}(g) \approx 3.16\operatorname{sign}(g)$$，第一步会走 $$3.16\eta$$ 那么远；修正后 $$\hat m_1 = g$$、$$\hat v_1 = g^2$$，更新量是 $$\operatorname{sign}(g)$$，步长正好是 $$\eta$$（第 3.2.1 节）。
17. 由闭式 $$\partial\mathcal{L}/\partial x_i \propto m\,g_i - \sum_j g_j - \hat x_i\sum_j g_j\hat x_j$$，对 $$i$$ 求和得 $$m\sum g - m\sum g - \big(\sum_i \hat x_i\big)\sum_j g_j\hat x_j$$，而标准化后 $$\sum_i \hat x_i = 0$$，所以和为 0。直观上，前向减去了 batch 均值，所有输入同时加一个常数不改变输出，梯度在这个方向上的分量就是 0（第 4.3.1 节）。
18. 沿时间展开后，$$\partial h_T/\partial h_1$$ 是 $$T - 1$$ 个 $$\operatorname{diag}(1 - h_t^2)\,W_{hh}$$ 的连乘，tanh 的导数不超过 1；$$W_{hh}$$ 的最大奇异值小于 1 时梯度随距离指数衰减，远处的输入几乎收不到梯度（第 4.5.2 节）。

</details>

## 8. 要点回顾

- 本文的经典单元都给了 NumPy 实现：线性层、MLP、激活函数、softmax / log-softmax、交叉熵、BCE、手写反向传播与梯度检查、最小 autograd、梯度裁剪、初始化、SGD / AdamW、学习率调度、L2 正则、dropout、卷积（循环与 im2col）、池化、转置卷积、Embedding、RNN 和完整的训练循环，并都和 PyTorch 对照过。
- PyTorch 的线性层权重形状是 `(d_out, d_in)`，计算 $$xW^\top + b$$；对任意前导维度都适用。
- 交叉熵函数接收 logits，内部做数值稳定的 log-softmax；BCE 用 `with_logits` 版本。
- 梯度默认累加，每步要清零；`model.eval()` 和 `torch.no_grad()` 是两件不同的事。
- 正则化（regularization）防止过拟合，和归一化（normalization）是两回事；L2 正则在 SGD 下等价于 weight decay；dropout 训练时随机置零并放大 $$1/(1-p)$$，推理时什么都不做。
- 初始化要保持各层激活值的方差；在已训练的网络上加新分支时，把分支的最后一层初始化为 0。
- 训练前先做三件事：检查第 0 步损失是否 ≈ $$\ln V$$（太大就缩小输出层）；检查 tanh 激活是否饱和；检查各层 `log10(update/data)` 是否在 $$-3$$ 附近且各层一致。学习率先用指数增长的扫描定数量级。
- bigram 计数表和“one-hot + 线性层 + softmax + 交叉熵”是同一个模型；交叉熵的 logits 梯度 $$p - y$$ 行和为 0；Embedding 查表就是 one-hot 乘矩阵。
- 感受野逐层累加 $$(k_l - 1)$$ 乘以前面各层 stride 的乘积：stride 1 时线性增长，下采样后成倍增长。
- 序列上的因果卷积只在左侧补零，膨胀卷积使感受野按 $$2^L$$ 增长；`BatchNorm1d` 的输入是 `(B, C, L)`。
- AdamW 把 weight decay 从梯度里解耦出来；warmup + 余弦是最常用的学习率调度；扩散模型用 EMA 权重采样。
- 转置卷积是卷积矩阵的转置，只恢复形状；kernel 不能被 stride 整除时会产生棋盘格，可改用 $$k = 4, s = 2$$ 或“插值 + 卷积”。
- 残差连接给梯度一条恒等通路，归一化控制每层的数值尺度，两者配合才能稳定训练很深的网络。
- BatchNorm 依赖 batch 统计量，会耦合同一 batch 的样本，扩散模型的 U-Net 用 GroupNorm，Transformer 用 LayerNorm 或 RMSNorm；条件归一化（adaLN 等）让条件通过 scale 和 shift 控制每一层。
- U-Net = 编码器 + 解码器 + 同分辨率的跨层拼接，是扩散模型的经典主干。
- 易错点：`F.cross_entropy` 传 logits 而不是概率；忘记 `zero_grad()` 梯度会跨步累加；推理时忘记 `model.eval()`，dropout 仍在随机丢弃；PyTorch 的动量 SGD 是带衰减的累加，不是滑动平均。
