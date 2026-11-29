---
date: 2026-11-28 13:00:00 -0800
tags: [Neural Networks]
keywords: >-
  neural network basics, MLP, activation functions, ReLU, GELU, SiLU, GLU, softmax, cross entropy, BCE, one-hot, label smoothing, backpropagation, autograd, initialization, Xavier, Kaiming, SGD, momentum, Adam, AdamW, warmup, cosine schedule, EMA, dropout, weight decay, convolution, receptive field, transposed convolution, checkerboard artifacts, ResNet, residual connection, BatchNorm, LayerNorm, GroupNorm, RMSNorm, adaptive normalization, AutoEncoder, PCA, U-Net, embedding, RNN, PyTorch training loop.
summary: >-
  后续 Transformer、扩散模型各篇默认读者已经掌握的神经网络基础，集中在这一篇：MLP 和激活函数、softmax 与交叉熵、手写反向传播、初始化、SGD 到 AdamW 和学习率调度、EMA、dropout、卷积与转置卷积（棋盘格伪影）、残差连接、BatchNorm / LayerNorm / GroupNorm / RMSNorm、AutoEncoder 与 PCA、U-Net、Embedding 与 RNN，最后给出一个完整的训练循环模板。每一节都有可以运行的代码和数值验证，并附深度与残差、初始化、优化器三组小实验。
layout: note
title: "神经网络基础：从 MLP 到 U-Net"
description: "Neural network basics used throughout the blog: MLPs, activations, losses, backprop, initialization, optimizers and schedules, regularization, convolutions and transposed convolutions, residual connections, normalization layers, autoencoders, U-Net, embeddings and RNNs, with runnable PyTorch checks and small experiments."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 神经网络基础：从 MLP 到 U-Net

本文整理后续各篇默认读者已经掌握的神经网络知识。每一节给出定义、必要的公式、PyTorch 中的写法和一段数值验证；用到的数学（期望、KL、最大似然等）见 [数学基础](/deep-learning/math-foundation/)。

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
- <a id="ref-12"></a>**[12] 课程笔记**：Stanford CS231n. [cs231n.github.io](https://cs231n.github.io/)。反向传播、卷积网络、训练技巧的讲义，例子清楚。

## 背景

本节介绍本文内容和后续各篇的对应关系。读者需要会写一个最简单的 PyTorch 训练循环（定义 `nn.Module`、前向、`loss.backward()`、`optimizer.step()`）。

### 各节用在哪里

| 本文章节 | 内容 | 主要用在 |
|---|---|---|
| [1. MLP 与激活函数](#1-mlp-与激活函数) | 线性层、ReLU / GELU / SiLU、门控 GLU | Transformer 的前馈网络、SD 的 GEGLU、DiT 的 SiLU |
| [2. 输出层与损失](#2-输出层与损失函数) | softmax、交叉熵、BCE、one-hot | 分类、[CLIP](/deep-learning/vit-clip/) 的对比损失、GAN 判别器 |
| [3. 反向传播](#3-反向传播与-autograd) | 计算图、手写梯度、梯度累加 | 理解所有训练代码 |
| [4. 初始化](#4-参数初始化) | Xavier / Kaiming、零初始化 | [DiT](/deep-learning/dit/) 的 adaLN-Zero、[ControlNet](/deep-learning/controlnet/) 的零卷积、[LoRA](/deep-learning/lora/) 的 B = 0 |
| [5. 优化器与学习率](#5-优化器与学习率) | SGD、Adam、AdamW、warmup + cosine、EMA | 所有训练；扩散模型用 EMA 权重采样 |
| [6. 正则化](#6-正则化与-train--eval-模式) | dropout、weight decay、train / eval 模式 | CFG 的条件丢弃、所有推理代码 |
| [7. 卷积](#7-卷积神经网络) | 尺寸公式、感受野、转置卷积 | [VAE](/deep-learning/generative-models-1-vae/)、[GAN](/deep-learning/generative-models-2-gan/)、[DDPM](/deep-learning/ddpm-from-scratch/) 的 U-Net |
| [8. 残差连接](#8-残差连接) | ResBlock，为什么深层网络能训练 | 所有 U-Net 和 Transformer |
| [9. 归一化](#9-归一化) | BN / LN / GN / RMSNorm、条件归一化 | U-Net 的 GroupNorm、Transformer 的 LayerNorm、DiT 的 adaLN |
| [10. 编码器-解码器](#10-编码器-解码器结构) | AutoEncoder、U-Net | [VAE](/deep-learning/generative-models-1-vae/)、[LDM](/deep-learning/latent-diffusion/)、扩散模型主干 |
| [11. 序列与嵌入](#11-序列与嵌入) | Embedding、RNN | [Transformer](/deep-learning/transformer-study/) |
| [12. 训练循环模板](#12-一个完整的训练循环) | 一个完整的训练脚本骨架 | 所有实验代码 |

### 记号

| 记号 | 含义 | 代码 |
|---|---|---|
| $$B$$ | batch 大小 | `x.shape[0]` |
| $$x \in \mathbb{R}^{B \times d_{\text{in}}}$$ | 输入，每行一个样本 | `x` |
| $$W, b$$ | 权重、偏置 | `layer.weight`、`layer.bias` |
| $$C, H, W$$ | 图像的通道数、高、宽；张量形状为 `(B, C, H, W)` | `x.shape` |
| $$\eta$$ | 学习率 | `lr` |
| $$\mathcal{L}$$ | 损失 | `loss` |
| 式 (n) | 本文第 n 个编号公式，点击可跳转 | |

## 1. MLP 与激活函数

本节介绍最基本的网络结构**多层感知机**（MLP）。它由线性层和激活函数交替堆叠而成，Transformer（见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)） 的前馈层、扩散模型的时间嵌入网络里都有它。

### 1.1 线性层

**线性层**（也叫全连接层）是神经网络最基本的组件：每个输出都是全部输入的加权和再加上一个偏置，相当于对输入向量做一次仿射变换。它有 $$d_{\text{out}}$$ 个输出，每个输出各有一组 $$d_{\text{in}}$$ 个权重和一个偏置，这些权重和偏置就是训练要学的参数。

在 PyTorch 中，`nn.Linear(d_in, d_out)` 对一个 batch 的输入（每行一个样本）计算

<span id="eq-1"></span>

$$
y = xW^\top + b, \qquad x \in \mathbb{R}^{B \times d_{\text{in}}},\ W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}},\ b \in \mathbb{R}^{d_{\text{out}}}. \tag{1}
$$

注意 PyTorch 存的权重形状是 `(d_out, d_in)`，所以公式里有转置。参数量是 $$d_{\text{in}} d_{\text{out}} + d_{\text{out}}$$。线性层对输入的最后一维操作，前面的维度都当作 batch：形状为 `(B, N, d)` 的 token 序列直接送进 `nn.Linear(d, d')`，得到 `(B, N, d')`，Transformer 里的所有投影都是这样用的。

### 1.2 为什么需要非线性

两个线性层叠在一起仍然是线性的：$$(xW_1)W_2 = x(W_1W_2)$$，再多层也等价于一层。在线性层之间插入非线性的**激活函数** $$\sigma$$，网络才能表示复杂的函数。一个两层的 MLP 写成

<span id="eq-2"></span>

$$
\operatorname{MLP}(x) = \sigma(xW_1^\top + b_1)\,W_2^\top + b_2. \tag{2}
$$

只要隐藏层足够宽，这样的两层网络可以以任意精度逼近任意连续函数（万能逼近定理）。实际中更常用"更深"而不是"更宽"，因为深层网络用更少的参数就能表示同样复杂的函数。

### 1.3 常用激活函数

**激活函数**是逐元素作用的非线性函数，放在线性层之后。早期网络常用 sigmoid 和 tanh，现在 CNN 默认用 ReLU，Transformer 和扩散模型多用更平滑的 GELU、SiLU：

| 激活函数 | 公式 | 特点 | 用在 |
|---|---|---|---|
| sigmoid | $$\frac{1}{1 + e^{-z}}$$ | 输出在 (0, 1)；两端饱和，梯度接近 0 | 二分类输出、门控 |
| tanh | $$\frac{e^z - e^{-z}}{e^z + e^{-z}}$$ | 输出在 (−1, 1)，以 0 为中心；同样饱和 | RNN、把输出限制到 [−1, 1] |
| ReLU | $$\max(0, z)$$ | 计算简单，正半轴梯度恒为 1；负半轴梯度为 0（"死神经元"） | CNN 的默认选择 |
| GELU | $$z\,\Phi(z)$$，$$\Phi$$ 是标准高斯的 CDF | ReLU 的平滑版本 [[10]](#ref-10) | BERT、GPT、ViT |
| SiLU / Swish | $$z \cdot \operatorname{sigmoid}(z)$$ | 平滑、非单调 | 扩散模型的 U-Net 和 DiT |

<figure>
<img src="/deep-learning/assets/nn-basics/activations.png" alt="五种激活函数的曲线">
<figcaption>五种激活函数。GELU 和 SiLU 在正半轴接近 ReLU，在 0 附近是平滑的，负半轴有一小段负值。</figcaption>
</figure>

**门控线性单元**（GLU）是激活函数的一种变体：它把前馈层第一个线性层的输出拆成两半，一半经过激活后逐元素乘到另一半上，像一个"阀门"控制每个分量通过多少：

<span id="eq-3"></span>

$$
\operatorname{GLU}(x) = (xW_a) \odot \sigma(xW_b). \tag{3}
$$

$$\sigma$$ 取 GELU 就是 **GEGLU**（[Stable Diffusion 第 6.3 节](/deep-learning/stable-diffusion/#63-前馈网络geglu和-basictransformerblock)的前馈网络），取 SiLU 就是 **SwiGLU**（LLaMA 等 LLM，为什么用它、隐藏层宽度怎么取以及完整实现见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-swiglu)）[[10]](#ref-10)。

```python
import torch, torch.nn as nn, torch.nn.functional as F
lin = nn.Linear(4, 3); x = torch.randn(5, 4)
print(lin.weight.shape)                                          # torch.Size([3, 4])：(d_out, d_in)
print((lin(x) - (x @ lin.weight.T + lin.bias)).abs().max())      # 0
z = torch.linspace(-3, 3, 7)
print((F.gelu(z) - z * 0.5 * (1 + torch.erf(z / 2**0.5))).abs().max())   # GELU = zΦ(z)
print((F.silu(z) - z * torch.sigmoid(z)).abs().max())                     # SiLU = z·sigmoid(z)
```

## 2. 输出层与损失函数

网络最后一层的输出要变成任务需要的形式（概率、数值），再和真实标签比较得到**损失函数**，训练就是让损失变小。本节介绍分类用的 softmax 和交叉熵、二分类用的 BCE，以及回归用的 MSE 和 L1。

### 2.1 logits 与 softmax

分类网络最后一层输出的是 $$K$$ 个任意实数（每个类别一个），叫 **logits**。它们可正可负、和也不为 1，还不是概率。**softmax** 先取指数让它们都变成正数，再除以总和归一化，得到一个概率分布：

<span id="eq-4"></span>

$$
\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}. \tag{4}
$$

两个实用细节。

**数值稳定。** $$e^{z}$$ 在 $$z$$ 较大时会溢出成 `inf`。由于 softmax 对所有 logits 加同一个常数不变，实现时先减去最大值：

<span id="eq-5"></span>

$$
\operatorname{softmax}(z) = \operatorname{softmax}\big(z - \max_j z_j\big). \tag{5}
$$

`torch.softmax` 和 `log_softmax` 内部都这样做了。

**温度。** $$\operatorname{softmax}(z/\tau)$$：$$\tau < 1$$ 让分布更尖锐，$$\tau > 1$$ 更平坦。CLIP（见[ViT 和 CLIP 篇第 3 节](/deep-learning/vit-clip/#3-clip)） 的可学习温度、语言模型采样的 temperature 都是这个 $$\tau$$。

### 2.2 交叉熵与 one-hot

真实类别 $$y$$ 写成 **one-hot 向量**：长度为 $$K$$，第 $$y$$ 位是 1，其余是 0。类别用 one-hot 而不用整数 1, 2, 3, … 编码，是因为整数之间有大小和距离关系（3 比 1 "更大"），而类别之间没有。

**交叉熵损失**衡量预测的概率分布离真实标签有多远：它是 one-hot 分布和预测分布之间的交叉熵，化简后就是正确类别的负对数概率：

<span id="eq-6"></span>

$$
\mathcal{L}_{\text{CE}} = -\sum_k \mathbb{1}[k = y]\,\log\operatorname{softmax}(z)_k = -\log\operatorname{softmax}(z)_y. \tag{6}
$$

模型给正确类别的概率越接近 1，损失越接近 0。它也是"类别分布"假设下的负对数似然，见[数学基础第 5.1 节](/deep-learning/math-foundation/#51-熵和交叉熵)和[第 6 节](/deep-learning/math-foundation/#6-最大似然估计)。

PyTorch 的 `F.cross_entropy(logits, y)` **接收 logits 和整数标签**，内部做 `log_softmax`，不要先自己做 softmax 再传进去。

**标签平滑**（label smoothing）是交叉熵的一个小改动：把 one-hot 目标换成

<span id="eq-7"></span>

$$
\tilde y = (1 - \varepsilon)\cdot\text{onehot}(y) + \varepsilon/K, \tag{7}
$$

即正确类别分走 $$1-\varepsilon$$，其余 $$\varepsilon$$ 平均分给所有类别，防止模型对训练标签过度自信。

### 2.3 BCE 和回归损失

不是所有任务都是"从 K 类里选一类"。本小节介绍另外两类常见任务的损失。

**二分类 / 多标签。** 每个输出独立地回答一个"是或否"的问题，经过 sigmoid 后表示"是 1 的概率" $$\hat p$$，损失用**二元交叉熵**（BCE）：

<span id="eq-8"></span>

$$
\mathcal{L}_{\text{BCE}} = -\big[\,y\log\hat p + (1 - y)\log(1 - \hat p)\,\big], \qquad \hat p = \operatorname{sigmoid}(z). \tag{8}
$$

GAN（见[GAN 篇第 2 节](/deep-learning/generative-models-2-gan/#2-gan-原理和推导)） 的判别器损失就是 BCE。应当用 `F.binary_cross_entropy_with_logits(logits, y)`：它把 sigmoid 和 log 合并计算，在 logits 很大时依然准确。

**回归。** 输出是连续数值时，直接度量预测和目标之间的距离：MSE $$\lVert y - \hat y\rVert^2$$（扩散模型的噪声预测）、L1 $$\lvert y - \hat y\rvert$$（对离群值不敏感，图像重建常用）、Huber（两者的折中）。

```python
logits = torch.tensor([1000.0, 1001.0, 1002.0])
print(torch.exp(logits) / torch.exp(logits).sum())       # [nan, nan, nan]：溢出
print(torch.softmax(logits, 0))                          # [0.090, 0.245, 0.665]：正常

lg, y = torch.randn(6, 10), torch.randint(0, 10, (6,))
manual = -lg.log_softmax(-1)[torch.arange(6), y].mean()
print(manual, F.cross_entropy(lg, y))                    # 相等

big, t0 = torch.tensor([30.0]), torch.tensor([0.0])
print(F.binary_cross_entropy(torch.sigmoid(big), t0))    # 100.0：sigmoid 已经舍入成 1，log 被截断
print(F.binary_cross_entropy_with_logits(big, t0))       # 30.0：正确值
```

## 3. 反向传播与 autograd

训练神经网络就是用梯度下降最小化损失，需要知道损失对每个参数的梯度。本节介绍怎样高效地算出所有梯度（反向传播），以及 PyTorch 自动求导（autograd）的几个需要注意的行为。

### 3.1 计算图和链式法则

前向计算可以画成一张**计算图**：每个节点是一个张量，每条边是一个运算。**反向传播**从损失出发，沿图反向逐个节点用链式法则算梯度。若 $$y$$ 由 $$x$$ 算出，则

<span id="eq-9"></span>

$$
\frac{\partial\mathcal{L}}{\partial x} = \frac{\partial\mathcal{L}}{\partial y}\cdot\frac{\partial y}{\partial x}. \tag{9}
$$

每个运算只需要知道"输出的梯度"，就能算出"输入的梯度"。下面以两层 MLP 加交叉熵为例，手写全部梯度，并与 autograd 的结果对照。前向计算是（这里 $$W_1$$ 的形状直接取 $$d_{\text{in}} \times H$$，省去转置）：

<span id="eq-10"></span>

$$
h_{\text{pre}} = xW_1 + b_1,\quad h = \operatorname{ReLU}(h_{\text{pre}}),\quad z = hW_2 + b_2,\quad \mathcal{L} = \frac1B\sum_{i=1}^{B} \operatorname{CE}(z_i, y_i). \tag{10}
$$

按链式法则从后往前，得到各个梯度：

| 梯度 | 公式 | 说明 |
|---|---|---|
| $$\partial\mathcal{L}/\partial z$$ | $$(\operatorname{softmax}(z) - \text{onehot}(y))/B$$ | softmax + 交叉熵的梯度形式很简洁 |
| $$\partial\mathcal{L}/\partial W_2$$ | $$h^\top\,\partial\mathcal{L}/\partial z$$ | 线性层：权重梯度 = 输入转置 × 输出梯度 |
| $$\partial\mathcal{L}/\partial b_2$$ | 对 batch 求和 | |
| $$\partial\mathcal{L}/\partial h$$ | $$\partial\mathcal{L}/\partial z\;W_2^\top$$ | 线性层：输入梯度 = 输出梯度 × 权重转置 |
| $$\partial\mathcal{L}/\partial h_{\text{pre}}$$ | $$\partial\mathcal{L}/\partial h \odot \mathbb{1}[h_{\text{pre}} > 0]$$ | ReLU 只让正的位置通过梯度 |

```python
B, Din, H, Dout = 8, 5, 16, 3
x, y = torch.randn(B, Din), torch.randint(0, Dout, (B,))
W1 = torch.randn(Din, H, requires_grad=True); b1 = torch.zeros(H, requires_grad=True)
W2 = torch.randn(H, Dout, requires_grad=True); b2 = torch.zeros(Dout, requires_grad=True)
h_pre = x @ W1 + b1; h = h_pre.relu(); z = h @ W2 + b2
F.cross_entropy(z, y).backward()                          # autograd

with torch.no_grad():                                     # 手写
    dz = (z.softmax(-1) - F.one_hot(y, Dout)) / B
    dW2, db2 = h.T @ dz, dz.sum(0)
    dh_pre = (dz @ W2.T) * (h_pre > 0)
    dW1, db1 = x.T @ dh_pre, dh_pre.sum(0)
print([(a - b).abs().max().item() for a, b in [(dW1, W1.grad), (db1, b1.grad), (dW2, W2.grad), (db2, b2.grad)]])  # 全为 0
```

### 3.2 autograd 的几个行为

**autograd** 是 PyTorch 自动完成反向传播的机制：前向计算时记下计算图，调用 `backward()` 时沿图自动算出所有梯度，[第 3.1 节](#31-计算图和链式法则)手写的过程它都替我们做了。下面几个行为在训练代码里经常用到：

- `requires_grad=True` 的张量参与的运算会被记录到计算图中；`loss.backward()` 把梯度写进各个叶子张量的 `.grad`。
- **梯度是累加的**：连续调用两次 `backward()`，`.grad` 是两次之和。所以每步训练前要 `optimizer.zero_grad()`。[大规模训练第 2.3 节](/deep-learning/large-scale-training/#23-梯度累积)的梯度累积正是利用了这一点。
- `with torch.no_grad():` 内的运算不建图，推理和 EMA 更新时使用，省显存。
- `x.detach()` 返回一个共享数据、但切断梯度的张量。GAN 训练判别器时对生成的假图 `detach()`，就是不让判别器的损失把梯度传到生成器。

```python
w = torch.tensor(2.0, requires_grad=True)
(w * 3).backward(); (w * 3).backward()
print(w.grad)          # 6.0，不是 3.0
```

### 3.3 梯度消失与爆炸

链式法则意味着深层网络第一层的梯度是很多个雅可比矩阵的连乘。每一层若把梯度缩小一点，几十层后就接近 0（**梯度消失**）；若放大一点，就变成 `inf`（**梯度爆炸**）。sigmoid、tanh 在饱和区导数接近 0，是早期深层网络难训练的主要原因。解决办法分散在后面几节：合适的初始化（[第 4 节](#4-参数初始化)）、残差连接（[第 8 节](#8-残差连接)）、归一化（[第 9 节](#9-归一化)），以及**梯度裁剪**：把所有参数的梯度拼成一个向量 $$g$$，总范数超过阈值 $$c$$ 时整体缩小，防止单步更新过大：

<span id="eq-11"></span>

$$
g \leftarrow g\cdot\min\!\Big(1,\ \frac{c}{\lVert g\rVert}\Big). \tag{11}
$$

PyTorch 中写作 `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`，放在 `backward()` 之后、`optimizer.step()` 之前。

## 4. 参数初始化

训练开始前，网络的权重要先设成随机的初始值。初始值的尺度决定了信号和梯度在层与层之间是放大还是缩小，选得不好，深层网络一开始就训练不动。本节说明初始化该怎么选，以及"把某一层初始化为 0"这个在本站反复出现的技巧。

### 4.1 为什么方差很重要

考虑一层线性变换 $$y = Wx$$。若 $$x$$ 的各分量独立、均值为 0、方差为 $$v$$，$$W$$ 的元素独立、均值为 0、方差为 $$s^2$$，则输出每个分量是 $$d_{\text{in}}$$ 项乘积之和，方差是

<span id="eq-12"></span>

$$
\operatorname{Var}(y_i) = \sum_{j=1}^{d_{\text{in}}} \operatorname{Var}(W_{ij}x_j) = d_{\text{in}}\,s^2\,v. \tag{12}
$$

要让信号在层与层之间既不放大也不缩小，需要 $$d_{\text{in}}\,s^2 \approx 1$$（再考虑激活函数的影响）。两种常用的初始化就是按这个思路定出权重方差：

| 方法 | 权重方差 | 适用 |
|---|---|---|
| Xavier（Glorot）[[3]](#ref-3) | $$\frac{2}{d_{\text{in}} + d_{\text{out}}}$$ | tanh、sigmoid、线性 |
| Kaiming（He）[[3]](#ref-3) | $$\frac{2}{d_{\text{in}}}$$ | ReLU（ReLU 把一半的值置 0，方差减半，所以分子是 2） |

`nn.Linear` 和 `nn.Conv2d` 的默认初始化是一种均匀分布的 Kaiming 变体，大多数情况下不需要手动改。

下面让 4096 个随机输入穿过 30 层宽度 512 的网络，看最后一层激活值的标准差（理想情况在 1 附近）：

| 初始化 | tanh | ReLU |
|---|---|---|
| $$\mathcal{N}(0, 0.01^2)$$ | 4e-20（消失） | 1e-24（消失） |
| $$\mathcal{N}(0, 1)$$ | 0.98（全部饱和在 ±1） | inf（爆炸） |
| Xavier | 0.13 | 2e-5（对 ReLU 偏小） |
| Kaiming | 0.56 | 0.98 |

$$\mathcal{N}(0,1)$$ 配 tanh 时标准差看起来正常，其实是几乎所有值都被压到了 ±1，此时梯度接近 0，同样训练不动。

### 4.2 零初始化：让新模块从"什么都不做"开始

在已经训练好的网络上加一个新分支时，常把**分支的最后一层初始化为 0**，于是训练开始时新分支的输出为 0，整个网络和原来完全一样，训练从一个已知良好的起点出发。本站的几个例子：

- [DiT](/deep-learning/dit/) 的 adaLN-Zero：每个 block 的门控系数初始化为 0，block 一开始是恒等映射。
- [ControlNet](/deep-learning/controlnet/) 的零卷积：控制分支一开始对冻结的 U-Net 没有任何影响。
- [LoRA](/deep-learning/lora/) 的 $$B = 0$$：$$\Delta W = BA$$ 一开始为 0。

注意不能把**所有**层都初始化为 0：同一层的神经元会得到完全相同的梯度，永远保持一样（对称性无法打破）。上面几个例子都只对最后一层置零，前面的层仍是随机初始化，所以梯度可以流动，见 [ControlNet 第 2.4 节](/deep-learning/controlnet/#24-全零的权重为什么还能学)。

## 5. 优化器与学习率

**优化器**根据梯度更新参数，**学习率**决定每一步走多远。本节从最简单的 SGD 讲到现在的默认选择 AdamW，再介绍学习率调度、EMA，最后用一个小实验比较几种优化器。

### 5.1 从 SGD 到 AdamW

**SGD**（随机梯度下降）是最基本的优化器：每步随机取一小批数据（mini-batch），算出损失对参数的梯度 $$g$$，沿负梯度方向走一小步：

<span id="eq-13"></span>

$$
\theta \leftarrow \theta - \eta\,g. \tag{13}
$$

**动量**（momentum）：用梯度的指数滑动平均代替当前梯度，减小震荡、加快在一致方向上的移动：

<span id="eq-14"></span>

$$
m \leftarrow \beta m + g, \qquad \theta \leftarrow \theta - \eta\,m. \tag{14}
$$

**Adam** [[4]](#ref-4) 同时维护梯度的一阶矩 $$m$$ 和二阶矩 $$v$$，每个参数的步长按自己梯度的大小自适应缩放：

<span id="eq-15"></span>

$$
\begin{aligned}
m &\leftarrow \beta_1 m + (1 - \beta_1)\,g, & v &\leftarrow \beta_2 v + (1 - \beta_2)\,g^2,\\
\hat m &= m/(1 - \beta_1^t), & \hat v &= v/(1 - \beta_2^t),\\
\theta &\leftarrow \theta - \eta\,\hat m/(\sqrt{\hat v} + \epsilon).
\end{aligned} \tag{15}
$$

$$\hat m, \hat v$$ 是**偏差修正**：$$m, v$$ 从 0 开始，前几步会偏小，除以 $$1 - \beta^t$$ 补回来。常用 $$\beta_1 = 0.9$$，$$\beta_2 = 0.999$$。

**AdamW** [[4]](#ref-4)：weight decay（每步把参数乘以略小于 1 的数，防止权重过大）如果写成"在梯度上加 $$\lambda\theta$$"，在 Adam 里会被 $$\sqrt{\hat v}$$ 一起缩放，效果不对。AdamW 把它和梯度更新**解耦**，每步在 Adam 更新之外单独做一次

<span id="eq-16"></span>

$$
\theta \leftarrow \theta - \eta\lambda\theta. \tag{16}
$$

这是现在训练 Transformer 和扩散模型的默认优化器。Adam 为每个参数多存 $$m$$、$$v$$ 两份状态，这是大模型优化器状态占显存的主要原因（[大规模训练第 2.1 节](/deep-learning/large-scale-training/#21-显存账本)）。

```python
p0, grads = torch.randn(10), [torch.randn(10) for _ in range(20)]
lr, b1, b2, eps, wd = 1e-2, 0.9, 0.999, 1e-8, 0.1
p_t = p0.clone().requires_grad_(True)
opt = torch.optim.AdamW([p_t], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
p, m, v = p0.clone(), torch.zeros(10), torch.zeros(10)
for t, g in enumerate(grads, 1):
    p_t.grad = g.clone(); opt.step()
    p = p - lr * wd * p                                       # 解耦的 weight decay
    m = b1 * m + (1 - b1) * g;  v = b2 * v + (1 - b2) * g * g
    p = p - lr * (m / (1 - b1**t)) / ((v / (1 - b2**t)).sqrt() + eps)
print((p - p_t.detach()).abs().max())                         # 0：和 torch.optim.AdamW 一致
```

### 5.2 学习率调度

学习率是最重要的超参数，而且训练过程中不必固定不变。**学习率调度**（schedule）规定学习率随训练步数怎样变化。最常用的调度是 **warmup + 余弦衰减**：前几百到几千步从 0 线性升到最大值，之后按余弦曲线降到 0（或一个很小的值）。warmup 的作用是在训练初期、Adam 的二阶矩估计还不准时避免步长过大。

<span id="eq-17"></span>

$$
\eta(s) = \begin{cases}\eta_{\max}\cdot\dfrac{s}{s_{\text{warm}}}, & s < s_{\text{warm}}\\[2mm] \eta_{\max}\cdot\dfrac12\Big(1 + \cos\big(\pi\,\dfrac{s - s_{\text{warm}}}{S - s_{\text{warm}}}\big)\Big), & s \ge s_{\text{warm}}\end{cases} \tag{17}
$$

<figure>
<img src="/deep-learning/assets/nn-basics/warmup-cosine.png" alt="warmup 加余弦衰减的学习率曲线" style="max-width:520px">
<figcaption>总共 1000 步、warmup 100 步、最大学习率 1e-3 的调度曲线。</figcaption>
</figure>

```python
def lr_at(step, total=1000, warm=100, base=1e-3):
    if step < warm:
        return base * (step + 1) / warm
    progress = (step - warm) / (total - warm)
    return base * 0.5 * (1 + math.cos(math.pi * progress))
# 在 PyTorch 中：torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s) / 1e-3)，每步 scheduler.step()
```

### 5.3 EMA：参数的滑动平均

**EMA**（exponential moving average，指数滑动平均）是训练时另存的一份"平滑版"参数。它不参与梯度计算，每步按下式向当前参数靠近一点：

<span id="eq-18"></span>

$$
\theta_{\text{EMA}} \leftarrow \mu\,\theta_{\text{EMA}} + (1 - \mu)\,\theta, \qquad \mu \approx 0.999 \sim 0.9999. \tag{18}
$$

$$\theta_{\text{EMA}}$$ 相当于最近约 $$1/(1 - \mu)$$ 步参数的平均，抹平了 SGD 噪声带来的抖动。扩散模型几乎都用 EMA 权重做采样，效果明显好于最后一步的原始权重。

```python
ema = copy.deepcopy(model).eval().requires_grad_(False)
@torch.no_grad()
def ema_update(ema, model, mu=0.999):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(mu).add_(pm, alpha=1 - mu)
```

### 5.4 小实验：三种优化器

在一个三分类的二维螺旋数据集上，用 4 层带残差的 MLP 比较 SGD、SGD + 动量和 Adam，各训练 1500 步（batch 128）。

<figure>
<img src="/deep-learning/assets/nn-basics/optimizers.png" alt="SGD、动量和 Adam 在螺旋数据上的训练损失" style="max-width:620px">
<figcaption>三种优化器都能把这个小问题训练好（验证准确率 0.98–0.99）。Adam 用默认学习率 1e-3 就能工作，SGD 需要把学习率调到 0.1 左右。</figcaption>
</figure>

这个结果说明的是：在小而简单的问题上，各优化器差别不大，**调对学习率比选哪个优化器更重要**。Adam 的优势主要在于对学习率不那么敏感、不同参数的梯度尺度差异很大时（例如 Transformer 的嵌入层和注意力层）依然稳定，这正是大模型都用 AdamW 的原因。

## 6. 正则化与 train / eval 模式

**正则化**指防止模型过拟合（在训练集上很好、在新数据上变差）的各种手段。本节列出常用的几种，并说明它们和 `model.train()` / `model.eval()` 的关系。

- **Weight decay**：见[第 5.1 节](#51-从-sgd-到-adamw)，限制权重大小。
- **数据增强**：随机翻转、裁剪、颜色变化等，增加数据的多样性。[ViT 与 CLIP 第 4.2 节](/deep-learning/vit-clip/#42-位置编码学到了什么)就观察到水平翻转让位置编码学出了左右对称。
- **早停**：验证损失不再下降时停止训练。

**Dropout** [[5]](#ref-5) 在训练时随机"关掉"一部分神经元：以概率 $$p$$ 把每个激活值置 0，剩下的乘以 $$1/(1 - p)$$，保持期望不变：

<span id="eq-19"></span>

$$
h' = \frac{m \odot h}{1 - p}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p), \qquad \mathbb{E}[h'] = h. \tag{19}
$$

推理时什么都不做。它防止网络依赖少数几个神经元。扩散模型的 classifier-free guidance 训练时"以 10% 概率丢掉条件"，是同样的思路用在条件输入上（[DDPM 第 9.2 节](/deep-learning/ddpm-from-scratch/#92-classifier-free-guidancecfg)）。

`model.train()` 和 `model.eval()` 切换的是 dropout 和 BatchNorm 的行为（[第 9.1 节](#91-四种归一化)），**和是否计算梯度无关**。推理时要同时写 `model.eval()` 和 `torch.no_grad()`，前者改变层的行为，后者关闭计算图。

```python
d = nn.Dropout(0.3); x = torch.ones(1_000_000)
d.train(); out = d(x)
print(out.mean(), out.max())     # ≈1.0（期望不变）, 1.4286 = 1/(1-0.3)
d.eval();  print(d(x).equal(x))  # True：推理时是恒等映射
```

## 7. 卷积神经网络

**卷积神经网络**（CNN）是处理图像的标准结构，扩散模型的 U-Net、VAE（见[VAE 篇第 3 节](/deep-learning/generative-models-1-vae/#3-vae-原理推导)）、GAN 都由卷积层搭成。本节介绍卷积层的计算和尺寸公式、下采样与感受野，以及用来放大特征图的转置卷积。

### 7.1 卷积层

**卷积层**用一个小的 $$k \times k$$ 核（kernel，也叫滤波器）在图像上滑动，在每个位置对 $$C_{\text{in}} \times k \times k$$ 个输入做加权求和，得到一个输出值；$$C_{\text{out}}$$ 个核得到 $$C_{\text{out}}$$ 个输出通道。stride 为 $$s$$、不考虑 padding 时，输出通道 $$o$$ 在位置 $$(i, j)$$ 的值是

<span id="eq-20"></span>

$$
y_{o,i,j} = b_o + \sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W_{o,c,u,v}\; x_{c,\,si+u,\,sj+v}. \tag{20}
$$

和全连接层相比，它有两个先验：**局部连接**（每个输出只看一小块邻域）和**权重共享**（所有位置用同一组核）。参数量是 $$C_{\text{out}}C_{\text{in}}k^2 + C_{\text{out}}$$，与图像大小无关。

输出尺寸（每个空间维度）：

<span id="eq-21"></span>

$$
n_{\text{out}} = \Big\lfloor\frac{n_{\text{in}} + 2p - d(k - 1) - 1}{s}\Big\rfloor + 1, \tag{21}
$$

$$p$$ 是 padding，$$s$$ 是 stride，$$d$$ 是 dilation（默认 1）。几种常用组合：

| 设置 | 效果 | 例子 |
|---|---|---|
| $$k = 3, s = 1, p = 1$$ | 尺寸不变 | ResBlock 内部的卷积 |
| $$k = 3, s = 2, p = 1$$ | 尺寸减半 | U-Net 的下采样 |
| $$k = 1$$ | 只在通道之间做线性组合，相当于对每个像素用同一个 `nn.Linear` | 改变通道数、残差的捷径分支 |
| $$k = p,\ s = p$$ | 不重叠的 $$p \times p$$ 块 | ViT / DiT 的 patchify |

**卷积就是矩阵乘法。** 把每个输出位置对应的 $$C_{\text{in}} \times k \times k$$ 个输入展开成一列（`F.unfold`），卷积就变成核矩阵 `(C_out, C_in·k·k)` 乘以这些列。这也是 GPU 上实现卷积的一种方式。

```python
conv = nn.Conv2d(3, 8, 3, padding=1)
print(sum(p.numel() for p in conv.parameters()))          # 224 = 8·3·3·3 + 8
x = torch.randn(2, 3, 10, 10)
cols = F.unfold(x, 3, padding=1)                          # (2, 27, 100)：每列是一个 3×3×3 的邻域
y = (conv.weight.view(8, -1) @ cols + conv.bias[:, None]).view(2, 8, 10, 10)
print((y - conv(x)).abs().max())                          # 0
```

### 7.2 下采样与感受野

**下采样**指把特征图的空间尺寸变小，**感受野**指一个输出位置能"看到"的输入区域。两者决定了网络能利用多大范围的上下文。

stride 为 2 的卷积或池化（max pooling、average pooling）把空间尺寸减半。**感受野**是一个输出位置能"看到"的输入区域大小。堆叠 $$L$$ 个 $$3 \times 3$$、stride 1 的卷积，感受野是 $$2L + 1$$（3 层为 7）；每次下采样后，后续层的感受野按倍数增长（4 个 stride 2 的 $$3 \times 3$$ 卷积，感受野就达到 31）。这就是 U-Net 要先下采样再上采样的原因：在低分辨率层上，每个位置都能看到整张图的大范围上下文。

**分组卷积**（groups > 1）把通道分成若干组，组内做卷积、组间不连接，参数量和计算量按组数减少；每组一个通道就是 **depthwise 卷积**，MobileNet 等轻量网络大量使用。

### 7.3 转置卷积

U-Net 的解码器、VAE 和 GAN 的生成器都需要把特征图放大，常用**转置卷积**（transposed convolution，也常被叫作反卷积 deconvolution，但它并不是卷积的逆运算）。

**它是什么。** 卷积是一个线性映射，可以写成矩阵 $$y = Cx$$（[第 7.1 节](#71-卷积层)）。转置卷积就是用这个矩阵的转置：$$x' = C^\top y$$。如果卷积把 $$n \times n$$ 映射到 $$m \times m$$，同参数的转置卷积就把 $$m \times m$$ 映射回 $$n \times n$$。它只恢复**形状**，不恢复数值：$$C^\top C \ne I$$。$$C^\top$$ 也正是卷积对输入求梯度时用的运算，所以转置卷积 = 卷积的反向传播。

**直观的做法。** stride 为 $$s$$ 时，相当于先在输入的相邻像素之间插入 $$s - 1$$ 个 0，再在外圈补 $$k - 1 - p$$ 圈 0，然后做一次普通的 stride 1 卷积。所以转置卷积的 stride 表示"把输入撑开多少"，padding 越大输出反而越小，和普通卷积的含义正好相反 [[6]](#ref-6)。输出尺寸：

<span id="eq-22"></span>

$$
n_{\text{out}} = (n_{\text{in}} - 1)\,s - 2p + d(k - 1) + p_{\text{out}} + 1, \tag{22}
$$

$$p_{\text{out}}$$（`output_padding`）只在输出一侧补一行，用来消除 stride > 1 时尺寸的歧义（几个不同的输入尺寸经过卷积会得到同一个输出尺寸）。

| 输入 | $$k$$ | $$s$$ | $$p$$ | 输出 |
|---|---|---|---|---|
| 2×2 | 3 | 1 | 0 | 4×4 |
| 5×5 | 3 | 1 | 1 | 5×5 |
| 2×2 | 3 | 2 | 0 | 5×5 |
| 3×3 | 3 | 2 | 1 | 5×5 |
| 16×16 | 4 | 2 | 1 | 32×32（U-Net、DCGAN 最常用的 2 倍放大） |

这几种组合的动画演示见 [[6]](#ref-6)。

```python
w = torch.randn(4, 3, 3, 3)                               # 卷积核 (C_out=4, C_in=3, 3, 3)
x, y = torch.randn(1, 3, 9, 9), torch.randn(1, 4, 5, 5)
lhs = (F.conv2d(x, w, stride=2, padding=1) * y).sum()     # <Cx, y>
rhs = (x * F.conv_transpose2d(y, w, stride=2, padding=1)).sum()   # <x, Cᵀy>
print(lhs, rhs)                                           # 相等：转置卷积就是 Cᵀ
x_rec = F.conv_transpose2d(F.conv2d(x, w, stride=2, padding=1), w, stride=2, padding=1)
print(x_rec.shape, ((x_rec - x).norm() / x.norm()))       # 形状恢复成 (1,3,9,9)，数值完全不同
```

**棋盘格伪影** [[7]](#ref-7)。当 kernel 大小不能被 stride 整除时，输出中不同位置被叠加的次数不同：用全 1 的 3×3 核、stride 2 作用在全 1 的输入上，输出内部的值在 1、2、4 之间交替，形成棋盘格。kernel 为 4、stride 为 2 时每个内部位置都被叠加 4 次，输出均匀。网络可以学着去抵消这种不均匀，但很难完全消除，生成的图像上常能看到细小的网格纹理。常用的解决办法：

1. 让 kernel 能被 stride 整除，例如 $$k = 4, s = 2$$；
2. **先插值放大，再接普通卷积**（最近邻或双线性放大 + 3×3 卷积）。Stable Diffusion（见[SD 篇第 1 节](/deep-learning/stable-diffusion/#1-总览训练和推理两条数据流)） 的 U-Net 和 VAE 解码器都采用这种做法。

<figure>
<img src="/deep-learning/assets/nn-basics/checkerboard.png" alt="三种上采样方式作用在全 1 输入上的结果">
<figcaption>三种 2 倍上采样作用在 6×6 的全 1 输入上（颜色越深数值越大）。k=3、s=2 的转置卷积出现 1、2、4 交替的棋盘格；k=4、s=2 内部均匀；最近邻放大加 3×3 卷积也均匀，只有边缘因 padding 不同。</figcaption>
</figure>

## 8. 残差连接

**残差连接**（residual connection，也叫 skip connection）是把一个模块的输入直接加到它的输出上。它是训练很深网络的关键，后面所有的 U-Net 和 Transformer 都由带残差连接的模块堆叠而成。本节说明它为什么有效，并用一个小实验对比有无残差和归一化的深层网络。

**残差块**让一层学习"在输入上加多少"，而不是"输出是什么" [[8]](#ref-8)：

<span id="eq-23"></span>

$$
y = x + F(x). \tag{23}
$$

对输入求导得到

<span id="eq-24"></span>

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}. \tag{24}
$$

即使 $$F$$ 的梯度很小，恒等项 $$I$$ 也保证梯度能原样传回前面的层，梯度不再随深度连乘而消失。另一个角度：如果多出来的层没用，它只要学 $$F = 0$$ 就行，网络加深不会变差。ResNet 用它训练了 152 层的网络；之后所有的 U-Net 和 Transformer 都由残差块堆叠而成。

扩散模型 U-Net 里的 ResBlock 通常写成"归一化 → 激活 → 卷积"两次，再加上输入；输入和输出通道数不同时，捷径分支用 1×1 卷积对齐通道（[DDPM 第 5.3 节](/deep-learning/ddpm-from-scratch/#53-带时间条件的残差块timeresblock)）。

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

残差解决了"梯度传不回去"，但每一层的输出都直接加到主干上，32 层叠加后数值会越来越大；归一化把每个分支的输入拉回固定尺度，两者配合，网络才在任何深度下都稳定。

## 9. 归一化

**归一化层**把每层的激活值重新调整到固定的均值和方差，防止数值在层层传递中越来越大或越来越小，让训练更稳定、可以用更大的学习率。本节比较四种常用的归一化，再介绍让条件信息控制网络每一层的条件归一化。

### 9.1 四种归一化

归一化层把一组数减去均值、除以标准差，再乘以可学习的缩放 $$\gamma$$、加上可学习的平移 $$\beta$$：

<span id="eq-25"></span>

$$
\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma\,\hat x + \beta. \tag{25}
$$

不同的归一化方法，区别只在于**在哪些维度上统计** $$\mu$$ 和 $$\sigma^2$$ [[9]](#ref-9)：

| 方法 | 对图像 `(B, C, H, W)` 的统计范围 | 对序列 `(B, N, D)` | 依赖 batch | 主要用在 |
|---|---|---|---|---|
| BatchNorm | 每个通道，跨 `B, H, W` | — | 是 | 传统 CNN、DCGAN |
| LayerNorm | 每个样本，跨 `C, H, W` | 每个 token，跨 `D` | 否 | Transformer、DiT |
| GroupNorm | 每个样本的每组通道，跨 `C/G, H, W` | — | 否 | 扩散模型的 U-Net、VAE |
| RMSNorm | — | 每个 token，只除以均方根，不减均值 | 否 | LLaMA 等 LLM、SD3 的 QK 归一化 |

**BatchNorm 的 train / eval 差异。** 训练时用当前 batch 的统计量，同时维护一份滑动平均的 `running_mean` / `running_var`；`eval()` 后改用滑动平均值。所以 BatchNorm 在 batch 很小时统计量不准（batch 为 1 时训练模式直接报错），并且训练和推理的行为不一致。扩散模型的 batch 往往很小、而且每张图的噪声水平不同，混在一起统计没有意义，所以 U-Net 用不依赖 batch 的 GroupNorm（通常 32 组）。

**RMSNorm** 去掉了减均值这一步，只除以均方根（root mean square；它的动机、数值细节和在 Llama 里的实现见[Llama 篇第 3 节](/deep-learning/gpt2-to-llama/#3-rmsnorm)）：

<span id="eq-26"></span>

$$
y = \gamma\,\frac{x}{\sqrt{\frac1D\sum_{i=1}^{D} x_i^2 + \epsilon}}. \tag{26}
$$

计算更省，效果和 LayerNorm 相当。

```python
x = torch.randn(8, 6, 5, 5) * 3 + 1
def norm(x, dims):                                        # 在给定维度上标准化
    return (x - x.mean(dims, keepdim=True)) / (x.var(dims, unbiased=False, keepdim=True) + 1e-5).sqrt()
print((norm(x, (0, 2, 3)) - nn.BatchNorm2d(6)(x)).abs().max())                    # BN：跨 B,H,W
print((norm(x, (1, 2, 3)) - nn.LayerNorm([6, 5, 5], elementwise_affine=False)(x)).abs().max())   # LN
g = norm(x.view(8, 2, 3, 5, 5), (2, 3, 4)).view_as(x)                              # GN：2 组，每组 3 个通道
print((g - nn.GroupNorm(2, 6, affine=False)(x)).abs().max())
t = torch.randn(2, 7, 16)
print((t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
       - nn.RMSNorm(16, eps=1e-6, elementwise_affine=False)(t)).abs().max())     # RMSNorm
```

### 9.2 条件归一化

**条件归一化**是归一化层的一个变体：把 $$\gamma$$、$$\beta$$ 从固定参数换成**由条件 $$c$$ 算出来的值**（通常用一个小 MLP），就能让条件（时间步、类别、风格等）控制网络的每一层：

<span id="eq-27"></span>

$$
y = \gamma(c)\,\hat x + \beta(c). \tag{27}
$$

这一招在生成模型里反复出现：风格迁移的 AdaIN、StyleGAN（$$c$$ 是风格向量）、扩散 U-Net 的时间步注入（有的实现用时间嵌入生成 GroupNorm 之后的 scale 和 shift）、[DiT](/deep-learning/dit/) 的 adaLN（$$c$$ 是时间和类别嵌入，见 [DiT 第 4.3 节](/deep-learning/dit/#43-adaln让条件控制每一层的归一化)）。

## 10. 编码器-解码器结构

**编码器-解码器**结构先把输入压缩成一个较小的中间表示，再从它恢复出输出。本节介绍最简单的 AutoEncoder（以及它和 PCA 的关系），和扩散模型的经典主干 U-Net。

### 10.1 AutoEncoder

**自编码器**（AutoEncoder）是一个学着"先压缩、再还原"自己输入的网络。它由编码器 $$z = f_\phi(x)$$ 和解码器 $$\hat x = g_\theta(z)$$ 组成，训练目标是重建输入：

<span id="eq-28"></span>

$$
\mathcal{L} = \lVert x - g_\theta(f_\phi(x))\rVert^2. \tag{28}
$$

中间的 $$z$$ 维度远小于 $$x$$，网络被迫学到数据的压缩表示。它不需要标签，是无监督学习的一种。

**和 PCA 的关系。** 编码器、解码器都是**没有激活函数的线性层**、损失是 MSE 时，自编码器的最优解张成的子空间就是 PCA 的前 $$k$$ 个主成分，重建误差和 PCA 相同。加上非线性后，自编码器能学到弯曲的低维结构，PCA 不能。

```python
Z = torch.randn(4000, 3); X = Z @ torch.randn(3, 20) + 0.05 * torch.randn(4000, 20)   # 20 维数据，内在 3 维
X = X - X.mean(0)
_, _, Vh = torch.linalg.svd(X, full_matrices=False)
k = 2
pca_err = ((X - X @ Vh[:k].T @ Vh[:k]) ** 2).mean()
enc, dec = nn.Linear(20, k, bias=False), nn.Linear(k, 20, bias=False)
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-2)
for _ in range(3000):
    loss = ((dec(enc(X)) - X) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(pca_err, loss)          # 两者几乎相等（实验中 k=2：0.5034 vs 0.5035；k=3：0.00211 vs 0.00214）
```

普通自编码器的 $$z$$ 空间没有任何约束，随便取一个 $$z$$ 解码出来往往不是合理的图像，所以它不能直接用来生成。[VAE](/deep-learning/generative-models-1-vae/) 给 $$z$$ 加上"接近标准高斯"的约束，解决了这个问题；[LDM](/deep-learning/latent-diffusion/) 则先训练一个自编码器做压缩，再在 $$z$$ 空间里训练扩散模型。

### 10.2 U-Net

U-Net [[11]](#ref-11) 是一个编码器-解码器，加上**跨层连接**（skip connection）：编码器每个分辨率的特征图，直接拼接（`torch.cat` 在通道维）到解码器同分辨率的位置。

- 编码器逐级下采样，感受野扩大，获取全局信息；
- 解码器逐级上采样，恢复分辨率；
- 跨层连接把编码器的高分辨率细节直接送到解码器，不必全部挤过低分辨率的瓶颈。

输出和输入同样大小，并且每个像素都同时依赖局部细节和全局上下文，这正是"逐像素预测噪声"所需要的，所以 U-Net 成为扩散模型的标准主干（直到 [DiT](/deep-learning/dit/) 用 Transformer 取代它）。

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
        self.e1  = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.GroupNorm(4, c), nn.SiLU())
        self.e2  = nn.Sequential(nn.Conv2d(c, 2*c, 3, stride=2, padding=1), nn.GroupNorm(8, 2*c), nn.SiLU())
        self.mid = nn.Sequential(nn.Conv2d(2*c, 2*c, 3, padding=1), nn.GroupNorm(8, 2*c), nn.SiLU())
        self.up  = nn.ConvTranspose2d(2*c, c, 4, stride=2, padding=1)     # k=4, s=2：没有棋盘格
        self.d1  = nn.Sequential(nn.Conv2d(2*c, c, 3, padding=1), nn.GroupNorm(4, c), nn.SiLU())
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):                   # x: (B, 1, 28, 28)
        h1 = self.e1(x)                     # (B, c, 28, 28)
        h = self.mid(self.e2(h1))           # (B, 2c, 14, 14)
        h = self.up(h)                      # (B, c, 28, 28)
        h = torch.cat([h, h1], dim=1)       # 跨层连接：(B, 2c, 28, 28)
        return self.out(self.d1(h))         # (B, 1, 28, 28)

print(TinyUNet()(torch.randn(2, 1, 28, 28)).shape)   # torch.Size([2, 1, 28, 28])
```

带时间嵌入和注意力的完整版本见 [DDPM 从零实现第 5 节](/deep-learning/ddpm-from-scratch/#5-噪声预测网络)，Stable Diffusion 1.5 的真实 U-Net 见 [Stable Diffusion 拆解第 5 节](/deep-learning/stable-diffusion/#5-u-net带时间和文本条件的去噪网络)和[第 6 节](/deep-learning/stable-diffusion/#6-精确的-sd-15-u-net逐模块实现)。

## 11. 序列与嵌入

文本 token、类别标签这类离散的输入，要先变成向量才能送进网络；序列数据还需要能处理任意长度的结构。本节介绍 Embedding，以及 Transformer 出现之前处理序列的标准方法 RNN。

### 11.1 Embedding

**Embedding**（嵌入）把每个离散的 id 映射成一个可学习的向量。`nn.Embedding(V, D)` 是一张 $$V \times D$$ 的表，输入整数 id，输出对应的那一行。它等价于"one-hot 向量乘以权重矩阵"，只是不用真的构造 one-hot：

<span id="eq-29"></span>

$$
\operatorname{Embedding}(i) = \text{onehot}(i)^\top W = W_{i,:}. \tag{29}
$$

文本的 token、扩散模型的类别标签都先经过 Embedding 变成向量。

```python
emb, ids = nn.Embedding(10, 4), torch.tensor([3, 7, 3])
print((emb(ids) - F.one_hot(ids, 10).float() @ emb.weight).abs().max())   # 0
```

### 11.2 RNN

**循环神经网络**（RNN）按时间步依次处理序列，用一个**隐状态** $$h_t$$ 记住到目前为止看过的内容。每一步用当前输入和上一步的隐状态算出新的隐状态：

<span id="eq-30"></span>

$$
h_t = \tanh(W_{ih}x_t + W_{hh}h_{t-1} + b). \tag{30}
$$

所有时间步共享同一组权重。它的两个问题是：必须逐步计算，无法并行；信息要经过很多步的连乘才能传到远处，容易梯度消失，长距离依赖学不好（LSTM、GRU 用门控缓解了这一点）。Transformer 用注意力让任意两个位置直接交互，同时解决了这两个问题，见 [Transformer 第 1 节](/deep-learning/transformer-study/#1-以-rnn-为代表的-seq2seq-模型回顾)。

```python
rnn, seq = nn.RNN(4, 5, batch_first=True), torch.randn(1, 6, 4)
_, h_last = rnn(seq)
h = torch.zeros(5)
for t in range(6):
    h = torch.tanh(seq[0, t] @ rnn.weight_ih_l0.T + rnn.bias_ih_l0 + h @ rnn.weight_hh_l0.T + rnn.bias_hh_l0)
print((h - h_last[0, 0]).abs().max())        # 0
```

## 12. 一个完整的训练循环

下面是本站各篇实验代码共同的骨架。和最简单的训练循环相比，多了随机种子、学习率调度、梯度裁剪、EMA、定期评估和保存 checkpoint。

```python
import copy, math, torch, torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

model = MyModel().to(device)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
total, warm = 10_000, 500
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

step = 0
while step < total:
    model.train()                                   # dropout、BN 进入训练模式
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
- 张量和模型不在同一个设备上（`cuda` / `mps` / `cpu`）会直接报错；数据类型不一致（`float64` 的 numpy 数组转成张量后是 `float64`）也会报错或悄悄变慢。
- 学习率调度器的 `step()` 每个训练步调用一次还是每个 epoch 调用一次，要和调度函数的定义一致。
- checkpoint 只存 `model.state_dict()` 而不存优化器状态，恢复训练时 Adam 的 $$m, v$$ 从 0 开始，相当于重新 warmup。

多卡训练、混合精度、梯度累积见 [大规模训练](/deep-learning/large-scale-training/)。

## 13. 总结

| 主题 | 要点 | 在 PyTorch 中 |
|---|---|---|
| 线性层 | $$y = xW^\top + b$$，只作用于最后一维 | `nn.Linear(d_in, d_out)`，权重形状 `(d_out, d_in)` |
| 激活函数 | 没有它多层等于一层；扩散用 SiLU，Transformer 用 GELU / SwiGLU | `F.silu`、`F.gelu` |
| 分类损失 | softmax + 交叉熵 = 正确类别的负对数概率 | `F.cross_entropy(logits, y)`，传 logits |
| 二分类损失 | sigmoid + BCE | `F.binary_cross_entropy_with_logits` |
| 反向传播 | 链式法则；梯度会累加 | `loss.backward()`、`opt.zero_grad()` |
| 初始化 | 保持各层方差；新分支最后一层置零 | 默认即 Kaiming；`nn.init.zeros_` |
| 优化器 | AdamW：自适应步长 + 解耦 weight decay | `torch.optim.AdamW` |
| 学习率 | warmup + 余弦 | `LambdaLR` |
| EMA | 参数滑动平均，扩散模型用它采样 | 见[第 5.3 节](#53-ema参数的滑动平均) |
| 正则化 | dropout、weight decay、数据增强 | `nn.Dropout`；`model.eval()` 关闭 |
| 卷积 | 局部连接 + 权重共享；尺寸公式 | `nn.Conv2d` |
| 转置卷积 | 卷积矩阵的转置，不是逆；注意棋盘格 | `nn.ConvTranspose2d(k=4, s=2, p=1)` 或插值 + 卷积 |
| 残差 | $$y = x + F(x)$$，梯度有恒等通路 | 写在 `forward` 里 |
| 归一化 | BN 跨 batch；LN / GN / RMSNorm 不依赖 batch | `nn.GroupNorm`、`nn.LayerNorm`、`nn.RMSNorm` |
| U-Net | 编码器 + 解码器 + 跨层拼接 | `torch.cat([h, skip], dim=1)` |
| Embedding | one-hot 乘矩阵 = 查表 | `nn.Embedding` |

## 14. 自检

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

## 15. 要点回顾

- PyTorch 的线性层权重形状是 `(d_out, d_in)`，计算 $$xW^\top + b$$；对任意前导维度都适用。
- 交叉熵函数接收 logits，内部做数值稳定的 log-softmax；BCE 用 `with_logits` 版本。
- 梯度默认累加，每步要清零；`model.eval()` 和 `torch.no_grad()` 是两件不同的事。
- 初始化要保持各层激活值的方差；在已训练的网络上加新分支时，把分支的最后一层初始化为 0。
- AdamW 把 weight decay 从梯度里解耦出来；warmup + 余弦是最常用的学习率调度；扩散模型用 EMA 权重采样。
- 转置卷积是卷积矩阵的转置，只恢复形状；kernel 不能被 stride 整除时会产生棋盘格，可改用 $$k = 4, s = 2$$ 或"插值 + 卷积"。
- 残差连接给梯度一条恒等通路，归一化控制每层的数值尺度，两者配合才能稳定训练很深的网络。
- BatchNorm 依赖 batch 统计量，扩散模型的 U-Net 用 GroupNorm，Transformer 用 LayerNorm 或 RMSNorm；条件归一化（adaLN 等）让条件通过 scale 和 shift 控制每一层。
- U-Net = 编码器 + 解码器 + 同分辨率的跨层拼接，是扩散模型的经典主干。
