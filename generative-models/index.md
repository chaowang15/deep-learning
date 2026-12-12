---
date: 2026-11-04 21:51:00 -0800
updated: 2026-12-12 12:30:00 -0800
tags: [VAE, GAN, Diffusion]
keywords: >-
  generative models, density estimation, maximum likelihood, KL divergence, taxonomy of generative models, explicit density, implicit density, autoregressive model, FVBN, PixelRNN, PixelCNN, masked convolution, blind spot, normalizing flow, AutoEncoder, reconstruction loss, binary cross-entropy, PCA, Eckart-Young, denoising autoencoder, score, MAE, VAE, GAN, diffusion.
summary: >-
  生成模型系列的第一篇：生成模型要学什么（数据分布、最大似然与 KL 散度），按"显式密度 / 隐式密度 / 学习向量场"给自回归模型、Normalizing Flow、VAE、GAN、扩散模型和 Flow Matching 分类并对比。然后详细讲第一类可以精确计算似然的模型：从链式法则到 PixelRNN、PixelCNN 的 masked convolution，附代码和二值化 FashionMNIST 上的实验。最后介绍 AutoEncoder 的结构、重建损失和它与 PCA 的关系，用同一个小例子说明它为什么不能直接生成，引出 VAE，并说明去噪 AutoEncoder 和扩散模型的联系。
layout: note
title: "生成模型概览：分类、自回归模型与 AutoEncoder"
description: "What generative models learn (maximum likelihood and KL), a taxonomy comparing autoregressive models, normalizing flows, VAE, GAN, diffusion and flow matching, PixelRNN and PixelCNN with masked convolution code and an experiment, and the AutoEncoder as the bridge to VAE."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.sd-img{margin:1.2em 0;text-align:center}
.sd-img img{max-width:100%;height:auto;border:1px solid #eaecf0;border-radius:6px}
.sd-img figcaption{color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 生成模型概览：分类、自回归模型与 AutoEncoder

**生成模型**（generative model）从一批训练数据中学习数据的分布，学好之后可以从这个分布中采样，得到训练集里没有、但看起来和训练数据“同一类”的新数据。本站后面的 VAE（variational autoencoder）、GAN（generative adversarial network）、扩散模型、Flow Matching，以及预测下一个 token 的 LLM（large language model），都是生成模型。

本文是生成模型系列的第一篇：先直观介绍生成模型要做什么、难在哪里（[第 1 节](#1-背景)），再系统讲清生成模型的训练目标（最大似然与 KL 散度（Kullback–Leibler divergence）的等价推导）及几大类方法的分类与对比（[第 3 节](#3-生成模型基础训练目标与分类)）；然后详细讲第一类能精确计算似然的模型，自回归模型 PixelRNN 和 PixelCNN，附代码和实验（[第 4 节](#4-自回归模型pixelrnn-与-pixelcnn)）；最后介绍 AutoEncoder，说明它为什么不能直接用来生成，从而引出下一篇的 VAE（[第 5 节](#5-autoencoder从压缩到生成的桥)）。

## 参考资料

本文的分类和 PixelRNN / PixelCNN 部分主要参考 Stanford CS231n 的生成模型一讲 [1] 和 Goodfellow 的 GAN 教程 [2]，PixelCNN 的细节参考原论文 [3][4][5]，AutoEncoder 部分参考 [6][7][8][10][11]。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] Stanford CS231n Lecture 12: Generative Models**：[视频（从 VAE 之前的部分开始）](https://youtu.be/5WoItGTWV54?t=26m32s)，[课件](http://cs231n.stanford.edu/slides/2021/lecture_12.pdf)。本文第 1、4、5 节的几张图来自这份课件。
- <a id="ref-2"></a>**[2] 生成模型的分类**：Goodfellow. *NIPS 2016 Tutorial: Generative Adversarial Networks*. [arxiv.org/abs/1701.00160](https://arxiv.org/abs/1701.00160)。第 3 节“显式 / 隐式密度”的分类树出自这里。
- <a id="ref-3"></a>**[3] PixelRNN 和 PixelCNN**：van den Oord, Kalchbrenner, Kavukcuoglu. *Pixel Recurrent Neural Networks*. ICML 2016. [arxiv.org/abs/1601.06759](https://arxiv.org/abs/1601.06759)。masked convolution 的 A / B 两种 mask 出自这篇。
- <a id="ref-4"></a>**[4] Gated PixelCNN**：van den Oord et al. *Conditional Image Generation with PixelCNN Decoders*. NeurIPS 2016. [arxiv.org/abs/1606.05328](https://arxiv.org/abs/1606.05328)。解决了盲区（blind spot）问题，并加入了条件。
- <a id="ref-5"></a>**[5] PixelCNN++**：Salimans et al. *PixelCNN++: Improving the PixelCNN with Discretized Logistic Mixture Likelihood and Other Modifications*. ICLR 2017. [arxiv.org/abs/1701.05517](https://arxiv.org/abs/1701.05517)。
- <a id="ref-6"></a>**[6] AutoEncoder 与 PCA**：Toronto CSC 411 (Fall 2018), Lecture 12 [课件](http://www.cs.toronto.edu/~rgrosse/courses/csc411_f18/slides/lec12-slides.pdf)，[课程主页](http://www.cs.toronto.edu/~rgrosse/courses/csc411_f18/)。[第 5.2 节](#52-重建损失)的两种重建损失参考了这里。
- <a id="ref-7"></a>**[7] 深度 AutoEncoder**：Hinton, Salakhutdinov. *Reducing the Dimensionality of Data with Neural Networks*. Science 2006. [doi.org/10.1126/science.1127647](https://doi.org/10.1126/science.1127647)。[第 5.3 节](#53-和-pca-的关系)和 PCA 的对比图出自这篇。
- <a id="ref-8"></a>**[8] 图解 AutoEncoder 的博客**：Naresh Nagabushan. *A Wizard's Guide to Adversarial Autoencoders: Part 1, Autoencoder?* [towardsdatascience.com](https://towardsdatascience.com/a-wizards-guide-to-adversarial-autoencoders-part-1-autoencoder-d9a5f8795af4)；同一作者的另一篇 [Auto-Encoder: What Is It? And What Is It Used For?](https://towardsdatascience.com/auto-encoder-what-is-it-and-what-is-it-used-for-part-1-3e5c6f017726)。[第 5.1 节](#51-结构编码器和解码器)的结构图来自这里。
- <a id="ref-9"></a>**[9] Normalizing Flow**：Dinh, Sohl-Dickstein, Bengio. *Density Estimation using Real NVP*. ICLR 2017. [arxiv.org/abs/1605.08803](https://arxiv.org/abs/1605.08803)；Kingma, Dhariwal. *Glow*. NeurIPS 2018. [arxiv.org/abs/1807.03039](https://arxiv.org/abs/1807.03039)。
- <a id="ref-10"></a>**[10] 去噪 AutoEncoder**：Vincent, Larochelle, Bengio, Manzagol. *Extracting and Composing Robust Features with Denoising Autoencoders*. ICML 2008. [doi.org/10.1145/1390156.1390294](https://doi.org/10.1145/1390156.1390294)。
- <a id="ref-11"></a>**[11] 去噪 AutoEncoder 与 score**：Vincent. *A Connection Between Score Matching and Denoising Autoencoders*. Neural Computation, 2011. [doi.org/10.1162/NECO_a_00142](https://doi.org/10.1162/NECO_a_00142)。[第 5.5 节](#55-autoencoder-的变体和后续用途)的推导出自这篇。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| [1](#1-背景) | 背景：生成模型要学什么、高维下难在哪里、后面各类方法各自在解决什么问题 | 对比分类与生成；既要能训练，又要能采样 |
| [2](#2-符号约定) | 符号约定 | |
| [3](#3-生成模型基础训练目标与分类) | 生成模型基础：一张图片的概率是什么（2×2 彩色图的例子）、最大似然与前向 KL 散度的等价推导和数值示例，以及四大类方法分类对比 | 最大似然等价于最小化 $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$；各类在似然与采样速度间取舍 |
| [4](#4-自回归模型pixelrnn-与-pixelcnn) | 自回归模型：链式法则和 2×2 例子的完整代码，换成 RNN（recurrent neural network，PixelRNN）和 masked convolution（PixelCNN）时代码改哪里，二值化 FashionMNIST 实验 | 似然精确；loss 是每个位置的交叉熵之和；训练并行，生成串行 |
| [5](#5-autoencoder从压缩到生成的桥) | AutoEncoder：结构、重建损失作为负对数似然的推导、线性时等价于 PCA（principal component analysis）的证明、2×2 例子上的 latent 空白，以及去噪 AutoEncoder 和 score 的联系 | 不约束 latent（隐变量）的分布，引出 VAE；去噪 AutoEncoder 通向扩散模型 |
| [6](#6-本站的生成模型文章) | 本站各类生成模型文章的导航 | |
| [7](#7-总结)–[9](#9-要点回顾) | 总结、自检、要点回顾 | |

### 前置知识

| 内容 | 用在哪里 | 详细讲解 |
|---|---|---|
| 条件概率、链式法则 | [第 4 节](#4-自回归模型pixelrnn-与-pixelcnn)的分解 | [数学基础第 3.2 节](/deep-learning/math-foundation/#32-联合边缘和条件分布) |
| 最大似然、KL 散度 | [第 3.3 节](#33-训练目标最大似然与-kl-散度)的训练目标与等价推导 | [数学基础第 8 节](/deep-learning/math-foundation/#8-最大似然估计)、[第 7.2 节](/deep-learning/math-foundation/#72-kl-散度) |
| 卷积、交叉熵、BCE（binary cross-entropy） | [第 4 节](#4-自回归模型pixelrnn-与-pixelcnn) PixelCNN、[第 5 节](#5-autoencoder从压缩到生成的桥)的重建损失 | [神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-卷积神经网络)、[第 2.2.3 节](/deep-learning/nn-basics/#223-bce-和回归损失) |


## 1. 背景

分类模型学的是 $$p(y \mid x)$$：给一张图，说它是什么。生成模型学的是 $$p(x)$$ 本身：哪些图“常见”、哪些图“不可能”，学好之后再从中采样。举一个最小的例子：2×2 的小彩色图，每个像素只取红、绿、蓝三种颜色之一，4 个像素一共 $$3^4 = 81$$ 种图，$$p(x)$$ 就是这 81 种图各自的概率。假设数据里只有 3 种纯色图（四个像素同色），各占 1/3。下图对比了两种模型能学到什么，本文后面一直用这个例子（[第 3.2 节](#32-三色纯色图的例子独立像素与链式法则)把它写成数学，[第 4 节](#4-自回归模型pixelrnn-与-pixelcnn)用代码实现）。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 260" role="img" aria-label="2×2 三色纯色图上的数据分布、独立像素模型和自回归模型">
  <text x="130" y="22" text-anchor="middle" class="lane">数据分布 p_data</text>
  <rect x="52" y="126.7" width="30" height="43.3" fill="#2a6fdb"/><text x="67" y="120.7" text-anchor="middle" class="sm">1/3</text><rect x="56" y="178" width="11" height="11" fill="#e5484d"/><rect x="67" y="178" width="11" height="11" fill="#e5484d"/><rect x="56" y="189" width="11" height="11" fill="#e5484d"/><rect x="67" y="189" width="11" height="11" fill="#e5484d"/><rect x="94" y="126.7" width="30" height="43.3" fill="#2a6fdb"/><text x="109" y="120.7" text-anchor="middle" class="sm">1/3</text><rect x="98" y="178" width="11" height="11" fill="#30a46c"/><rect x="109" y="178" width="11" height="11" fill="#30a46c"/><rect x="98" y="189" width="11" height="11" fill="#30a46c"/><rect x="109" y="189" width="11" height="11" fill="#30a46c"/><rect x="136" y="126.7" width="30" height="43.3" fill="#2a6fdb"/><text x="151" y="120.7" text-anchor="middle" class="sm">1/3</text><rect x="140" y="178" width="11" height="11" fill="#3e63dd"/><rect x="151" y="178" width="11" height="11" fill="#3e63dd"/><rect x="140" y="189" width="11" height="11" fill="#3e63dd"/><rect x="151" y="189" width="11" height="11" fill="#3e63dd"/><rect x="178" y="168.5" width="30" height="1.5" fill="#2a6fdb"/><text x="193" y="162.5" text-anchor="middle" class="sm">0</text><rect x="182" y="178" width="11" height="11" fill="#e5484d"/><rect x="193" y="178" width="11" height="11" fill="#3e63dd"/><rect x="182" y="189" width="11" height="11" fill="#3e63dd"/><rect x="193" y="189" width="11" height="11" fill="#e5484d"/>
  <path d="M44,170 L216,170" stroke="#98a2b3"/>
  <text x="193" y="216" text-anchor="middle" class="sm">其余 78 种</text>
  <text x="130" y="242" text-anchor="middle" class="sm">只有 3 种纯色图</text>
  <text x="380" y="22" text-anchor="middle" class="lane">每个像素独立</text>
  <rect x="302" y="168.4" width="30" height="1.6" fill="#e0662b"/><text x="317" y="162.4" text-anchor="middle" class="sm">1/81</text><rect x="306" y="178" width="11" height="11" fill="#e5484d"/><rect x="317" y="178" width="11" height="11" fill="#e5484d"/><rect x="306" y="189" width="11" height="11" fill="#e5484d"/><rect x="317" y="189" width="11" height="11" fill="#e5484d"/><rect x="344" y="168.4" width="30" height="1.6" fill="#e0662b"/><text x="359" y="162.4" text-anchor="middle" class="sm">1/81</text><rect x="348" y="178" width="11" height="11" fill="#30a46c"/><rect x="359" y="178" width="11" height="11" fill="#30a46c"/><rect x="348" y="189" width="11" height="11" fill="#30a46c"/><rect x="359" y="189" width="11" height="11" fill="#30a46c"/><rect x="386" y="168.4" width="30" height="1.6" fill="#e0662b"/><text x="401" y="162.4" text-anchor="middle" class="sm">1/81</text><rect x="390" y="178" width="11" height="11" fill="#3e63dd"/><rect x="401" y="178" width="11" height="11" fill="#3e63dd"/><rect x="390" y="189" width="11" height="11" fill="#3e63dd"/><rect x="401" y="189" width="11" height="11" fill="#3e63dd"/><rect x="428" y="44.8" width="30" height="125.2" fill="#e0662b"/><text x="443" y="38.8" text-anchor="middle" class="sm">0.963</text><rect x="432" y="178" width="11" height="11" fill="#e5484d"/><rect x="443" y="178" width="11" height="11" fill="#3e63dd"/><rect x="432" y="189" width="11" height="11" fill="#3e63dd"/><rect x="443" y="189" width="11" height="11" fill="#e5484d"/>
  <path d="M294,170 L466,170" stroke="#98a2b3"/>
  <text x="443" y="216" text-anchor="middle" class="sm">其余 78 种</text>
  <text x="380" y="242" text-anchor="middle" class="sm">NLL 4.394：学不到“同色”</text>
  <text x="630" y="22" text-anchor="middle" class="lane">自回归 p(c₁) p(c₂ | c₁) …</text>
  <rect x="552" y="126.7" width="30" height="43.3" fill="#12b76a"/><text x="567" y="120.7" text-anchor="middle" class="sm">1/3</text><rect x="556" y="178" width="11" height="11" fill="#e5484d"/><rect x="567" y="178" width="11" height="11" fill="#e5484d"/><rect x="556" y="189" width="11" height="11" fill="#e5484d"/><rect x="567" y="189" width="11" height="11" fill="#e5484d"/><rect x="594" y="126.7" width="30" height="43.3" fill="#12b76a"/><text x="609" y="120.7" text-anchor="middle" class="sm">1/3</text><rect x="598" y="178" width="11" height="11" fill="#30a46c"/><rect x="609" y="178" width="11" height="11" fill="#30a46c"/><rect x="598" y="189" width="11" height="11" fill="#30a46c"/><rect x="609" y="189" width="11" height="11" fill="#30a46c"/><rect x="636" y="126.7" width="30" height="43.3" fill="#12b76a"/><text x="651" y="120.7" text-anchor="middle" class="sm">1/3</text><rect x="640" y="178" width="11" height="11" fill="#3e63dd"/><rect x="651" y="178" width="11" height="11" fill="#3e63dd"/><rect x="640" y="189" width="11" height="11" fill="#3e63dd"/><rect x="651" y="189" width="11" height="11" fill="#3e63dd"/><rect x="678" y="168.5" width="30" height="1.5" fill="#12b76a"/><text x="693" y="162.5" text-anchor="middle" class="sm">0</text><rect x="682" y="178" width="11" height="11" fill="#e5484d"/><rect x="693" y="178" width="11" height="11" fill="#3e63dd"/><rect x="682" y="189" width="11" height="11" fill="#3e63dd"/><rect x="693" y="189" width="11" height="11" fill="#e5484d"/>
  <path d="M544,170 L716,170" stroke="#98a2b3"/>
  <text x="693" y="216" text-anchor="middle" class="sm">其余 78 种</text>
  <text x="630" y="242" text-anchor="middle" class="sm">NLL 1.099：和数据分布一致</text>
</svg>
<figcaption>2×2 的小彩色图，每个像素取红、绿、蓝之一，4 个像素一共 3⁴ = 81 种图：3 种纯色图，78 种混色图（最右一列合在一起画，图标是其中一种）。数据里只有纯色图，各占 1/3（左）。只学每个像素各自是什么颜色（中），每个像素单看都对，但 81 种图一样常见，采样几乎都是混色图；用链式法则逐个学“这个像素在前面像素给定时是什么颜色”（右），就能完全还原数据分布。图中的 NLL 是 negative log-likelihood（负对数似然），即 −ln p_θ(x) 在数据上的平均，越小说明模型给真实数据的概率越大，定义见<a href="#33-训练目标最大似然与-kl-散度">第 3.3 节</a>。</figcaption>
</figure>

给定从某个未知分布 $$p_{\text{data}}$$ 中采出的训练数据，生成模型要学一个分布 $$p_\theta$$，让它尽可能接近 $$p_{\text{data}}$$ [[1]](#ref-1)。学好之后，从 $$p_\theta$$ 中采样就能得到新的数据。

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/cs231n-pdata-pmodel.png" alt="生成模型：学一个和训练数据分布相近的分布 p_model">
<figcaption>左边是训练数据，来自 p_data；右边是模型生成的样本，来自 p_model（即本文的 p_θ）。生成模型希望两者像是同一个分布。图源：CS231n [1]。</figcaption>
</figure>

**难在哪里。** 以 28×28 的二值图为例，一张图有 $$2^{784}$$ 种可能的取值，不可能为每种取值单独存一个概率。生成模型要用一个参数有限的网络表示这个分布，并且要同时满足两个条件：

1. **能训练**：有办法衡量模型分布和真实数据分布的差距并算出梯度（例如算出数据概率的对数或其近似）；
2. **能采样**：能从学好的分布里高效地采出新样本。

除了采样，生成模型还有两个常见用途：**估计密度**（判断一个样本在数据分布下是否“常见”，例如异常检测），以及**学表示**（训练好的 latent 可以作为特征用于下游任务）。

**读完本章应该知道什么。** 生成模型要从数据里学出未知的数据分布，同时要兼顾“能训练”和“能高效采样”。后面各类方法就是围绕这两点各自取舍，解决上一类方法留下的问题：

- **自回归模型**（[第 4 节](#4-自回归模型pixelrnn-与-pixelcnn)）用链式法则把联合概率拆成精确可算的条件概率，解决“似然怎么算”，代价是采样串行、很慢；
- **AutoEncoder**（[第 5 节](#5-autoencoder从压缩到生成的桥)）本身不能采样，但它的 latent 引出 **VAE**：用 ELBO（evidence lower bound，见[数学基础第 9.2 节](/deep-learning/math-foundation/#92-证据下界-elbo)）近似似然，换来一次前向就能采样；
- **GAN** 干脆不写出显式概率密度，用对抗训练直接得到快速采样的生成器；
- **扩散模型**和 **Flow Matching** 用多步采样换来稳定的训练和高质量的样本。

[第 3 节](#3-生成模型基础训练目标与分类)先正式推导生成模型的训练目标，再把这几类方法放在一张分类图里对比；[第 6 节](#6-本站的生成模型文章)是各篇文章的导航。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape（[第 4.4 节](#44-实验二值化-fashionmnist)的实验） |
|---|---|---|---|
| $$x = (x_1, \dots, x_n)$$ | 一个数据样本，例如一张图片的 $$n$$ 个像素 | `x` | `[B, 1, 28, 28]`，$$n = 784$$ |
| $$x^{(j)}$$、$$N$$ | 第 $$j$$ 个训练样本、训练样本数 | — | — |
| $$p_{\text{data}}(x)$$ | 真实的数据分布，只能通过训练样本看到 | — | — |
| $$p_\theta(x)$$ | 模型表示的分布，参数为 $$\theta$$ | `model` | — |
| $$x_{<i}$$ | 第 $$i$$ 个像素之前的所有像素 $$(x_1, \dots, x_{i-1})$$ | — | — |
| $$p(x_i = 1 \mid x_{<i})$$ | PixelCNN 预测的条件概率 | `torch.sigmoid(model(x))` | `[B, 1, 28, 28]` |
| $$z$$ | latent：AutoEncoder 的编码、VAE 的 latent | — | 第 5.1 节的 MLP（multilayer perceptron） AutoEncoder 中是 2 维 |
| $$f_\phi$$、$$g_\theta$$ | AutoEncoder 的编码器、解码器 | — | — |
| $$\hat x$$ | 重建结果 | — | 同 $$x$$ |

其中 $$B$$ 是 batch 大小。正文中“式 (n)”指本文第 n 个编号公式。

## 3. 生成模型基础：训练目标与分类

### 3.1 一张图片的概率是什么

[第 1 节](#1-背景)说生成模型学的是 $$p(x)$$。“一张图片的概率”听起来有点奇怪，这一节用一张 2×2 的彩色图把它说清楚。

**一张图片就是一组数。** 2×2 的 RGB 图有 4 个像素，每个像素有红、绿、蓝 3 个通道，每个通道是 0 到 255 的整数（8 bit）。按固定顺序排开（左上、右上、左下、右下，每个像素内按 R、G、B），一张图就是 12 个整数：

$$
x = (x_1, x_2, \dots, x_{12}),\qquad x_i \in \{0, 1, \dots, 255\}.
$$

所有可能的 2×2 彩色图组成一个有限集合 $$\mathcal{X} = \{0, 1, \dots, 255\}^{12}$$，共 $$256^{12} = 2^{96} \approx 7.9 \times 10^{28}$$ 个元素，每张具体的图是其中一个点。28×28 的灰度图同理，只是 $$x$$ 有 784 个分量。

**这个集合上的一个分布。** $$\mathcal{X}$$ 上的一个概率分布 $$p$$，就是给每张可能的图一个非负的数，所有图加起来等于 1：

$$
p(x) \ge 0,\qquad \sum_{x \in \mathcal{X}} p(x) = 1.
$$

可以把它想成一张 $$2^{96}$$ 行的表，每行是一张图和它的概率。

**数据分布 $$p_{\text{data}}$$ 是什么意思。** 设想一个产生图片的过程，例如“从世界上所有的 2×2 小图标里随机挑一张”。反复挑很多次，恰好挑到某一组 12 个数的比例，就是 $$p_{\text{data}}(x)$$。它说的是“这张图有多常见”，不是“这张图像不像真的”的打分。真实图片的分布非常集中：随机取 12 个数，得到的几乎都是彩色噪点，它们在 $$p_{\text{data}}$$ 下的概率接近 0；概率集中在极少数“像样”的图上。训练集就是从这个过程里采到的 $$N$$ 张图 $$x^{(1)}, \dots, x^{(N)}$$。

**生成就是采样。** 按 $$p_{\text{data}}$$ 采样时，常见的图常被采到，噪点图几乎采不到，所以采出来的图大多和真实数据相似。“生成一张像真的图”翻译成数学，就是“从 $$p_{\text{data}}$$ 中采一个样本”。$$p_{\text{data}}$$ 不知道，于是学一个参数为 $$\theta$$ 的分布 $$p_\theta$$ 去逼近它，再从 $$p_\theta$$ 中采样。

**为什么最大化训练图的概率能学到像样的图。** 总概率固定为 1，模型要让训练图的 $$p_\theta(x^{(j)})$$ 变大，就必须把概率从别的图那里挪过来。最大似然的结果是概率堆到训练数据所在的区域，噪点图分到的越来越少。[第 3.3 节](#33-训练目标最大似然与-kl-散度)会证明，这正是在最小化 $$p_{\text{data}}$$ 到 $$p_\theta$$ 的 KL 散度。

### 3.2 三色纯色图的例子：独立像素与链式法则

用[第 1 节](#1-背景)的例子：训练集里只有 3 种 2×2 图，四个像素全是红 $$(255, 0, 0)$$、全是绿 $$(0, 255, 0)$$ 或全是蓝 $$(0, 0, 255)$$，各占 1/3。$$p_{\text{data}}$$ 在 $$2^{96}$$ 张图里只给这 3 张各 1/3，其余都是 0，它的熵是 $$\ln 3 = 1.099$$ nats。为了好算，下面只考虑每个像素是哪种颜色：记第 $$k$$ 个像素的颜色为 $$c_k \in \{\text{红}, \text{绿}, \text{蓝}\}$$，$$k = 1, \dots, 4$$，每个 $$c_k$$ 决定 12 个数里的 3 个。四个像素的颜色组合一共 $$3^4 = 81$$ 种，其中 3 种是纯色图。

**1. 模型 A：四个像素互相独立。** 数据里每个像素取三种颜色的比例都是 1/3，所以这个模型的最大似然解是每个像素各自以 1/3 的概率取每种颜色。全红图的概率是 $$(1/3)^4 = 1/81$$，其他纯色图也一样，平均负对数似然是 $$\ln 81 = 4.394$$ nats。从它采样，81 种组合一样常见，只有 $$3/81 = 1/27$$ 的样本是纯色图，其余都是混色图，训练集里一张都没有。

模型 A 离数据分布有多远，用 KL 散度衡量：两个分布完全相同时为 0，差得越多越大（定义和性质见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）。数据分布 $$p_{\text{data}}$$ 到模型分布 $$p_\theta$$ 的前向 KL 散度定义为

$$
\mathrm{KL}\big(p_{\text{data}} \,\Vert\, p_\theta\big) = \sum_{x} p_{\text{data}}(x) \ln \frac{p_{\text{data}}(x)}{p_\theta(x)}.
$$

**按定义代入。** 求和遍历全部 81 种颜色组合，但 78 张混色图的 $$p_{\text{data}}(x) = 0$$，按约定 $$0 \cdot \ln \frac{0}{q} = 0$$，这些项都没有贡献。剩下 3 张纯色图，每张都是 $$p_{\text{data}}(x) = 1/3$$、$$p_\theta(x) = 1/81$$，概率之比都是 27：

$$
\mathrm{KL}\big(p_{\text{data}} \,\Vert\, p_\theta\big) = 3 \times \frac13 \ln \frac{1/3}{1/81} = \ln 27 \approx 3.296 \text{ nats}.
$$

**拆成两项。** 用 $$\ln\frac{a}{b} = \ln a - \ln b$$ 把定义拆开，两项都写成在 $$p_{\text{data}}$$ 下的期望：

$$
\begin{aligned}
\mathrm{KL}\big(p_{\text{data}} \,\Vert\, p_\theta\big)
&= \underbrace{\mathbb{E}_{x\sim p_{\text{data}}}\big[-\ln p_\theta(x)\big]}_{\text{模型 A 的 NLL} \,=\, \ln 81}
\;-\; \underbrace{\mathbb{E}_{x\sim p_{\text{data}}}\big[-\ln p_{\text{data}}(x)\big]}_{\text{数据的熵 } H(p_{\text{data}}) \,=\, \ln 3} \\
&= \ln 81 - \ln 3 = \ln (81/3) = \ln 27.
\end{aligned}
$$

第一项是模型在数据上的平均负对数似然，第二项是数据分布的熵。所以模型 A 的 NLL 比数据的熵高出 $$\ln 27 = 3.296$$ nats，高出的部分正好就是它和数据分布的 KL 散度。这个拆法对任何模型都成立，[第 3.3 节](#33-训练目标最大似然与-kl-散度)的 $$\mathrm{NLL} = H(p_{\text{data}}) + \mathrm{KL}$$ 就是它的一般形式。

**2. 模型 B：用链式法则。** 把联合概率精确地拆成一串条件概率：

$$
p(c_1, c_2, c_3, c_4) = p(c_1)\,p(c_2 \mid c_1)\,p(c_3 \mid c_1, c_2)\,p(c_4 \mid c_1, c_2, c_3).
$$

最大似然学到 $$p(c_1)$$ 对三种颜色各是 1/3，后面每个像素“和前面同色”的条件概率都是 1。于是全红图的概率是 $$\frac13 \times 1 \times 1 \times 1 = \frac13$$，和数据一致；平均负对数似然是 $$\ln 3 = 1.099$$ nats，正好等于数据的熵。代入同一个 KL 定义：3 张纯色图上 $$p_\theta(x) = p_{\text{data}}(x) = 1/3$$，每一项的概率之比都是 1，$$\ln 1 = 0$$，所以 KL 散度为 0。从它采样，只会得到纯色图。

两个模型的差别在于有没有学像素之间的依赖：模型 A 的每个像素单看都对（三种颜色各 1/3），但它不知道“四个像素同色”。[第 4.1 节](#41-链式法则把联合分布拆成条件分布)把模型 B 的做法推广到 12 个通道值，并用代码实现，就是自回归模型。

### 3.3 训练目标：最大似然与 KL 散度

生成模型希望让模型分布 $$p_\theta$$ 尽可能接近真实数据分布 $$p_{\text{data}}$$。最常用的训练原则是**最大似然估计**（maximum likelihood estimation，MLE，见[数学基础第 8 节](/deep-learning/math-foundation/#8-最大似然估计)）：选让训练数据 $$x^{(1)}, \dots, x^{(N)}$$ 出现概率最大的参数：

<span id="eq-1"></span>

$$
\theta^* = \arg\max_\theta \sum_{j=1}^{N}\log p_\theta\big(x^{(j)}\big). \tag{1}
$$

**为什么数据足够多时，最大似然等价于最小化 KL 散度？** 把式 (1) 和前向 KL 散度（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）的定义对齐，只需三步：

1. **样本平均按取值分组，再由大数定律变成期望。** 给目标乘以正数 $$\frac{1}{N}$$ 不改变最优解 $$\theta^*$$。把重复的样本合并：记值 $$x$$ 在训练集里出现了 $$N_x$$ 次，平均对数似然就是按频率加权的求和。训练样本独立同分布地从 $$p_{\text{data}}$$ 中采出，由大数定律，频率 $$N_x / N$$ 随 $$N \to \infty$$ 收敛到概率 $$p_{\text{data}}(x)$$（每一步的细节见[数学基础第 8.2 节](/deep-learning/math-foundation/#82-mle-等价于最小化前向-kl)）：

   $$
   \begin{aligned}
   \frac{1}{N}\sum_{j=1}^{N}\log p_\theta\big(x^{(j)}\big) &= \sum_{x}\frac{N_x}{N}\log p_\theta(x) \\
   &\xrightarrow{N\to\infty} \sum_{x} p_{\text{data}}(x)\log p_\theta(x) = \mathbb{E}_{x\sim p_{\text{data}}}\big[\log p_\theta(x)\big].
   \end{aligned}
   $$

2. **展开前向 KL 散度的定义。** 用 $$\log\frac{a}{b} = \log a - \log b$$ 把 $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ 拆成两项：

   $$
   \begin{aligned}
   \mathrm{KL}\big(p_{\text{data}} \,\Vert\, p_\theta\big)
   &= \mathbb{E}_{x\sim p_{\text{data}}}\!\left[\log \frac{p_{\text{data}}(x)}{p_\theta(x)}\right] \\
   &= \underbrace{\mathbb{E}_{x\sim p_{\text{data}}}\big[\log p_{\text{data}}(x)\big]}_{-H(p_{\text{data}})，\text{与 }\theta\text{ 无关}} \;-\; \mathbb{E}_{x\sim p_{\text{data}}}\big[\log p_\theta(x)\big].
   \end{aligned}
   $$

3. **消去与 $$\theta$$ 无关的常数项。** 第一项是真实数据分布的负熵 $$-H(p_{\text{data}})$$，不依赖模型参数 $$\theta$$（对 $$\theta$$ 求梯度为 0），因此最小化前向 KL 散度严格等价于最大化期望对数似然：

   <span id="eq-2"></span>

   $$
   \begin{aligned}
   \arg\min_\theta\ \mathrm{KL}\big(p_{\text{data}} \,\Vert\, p_\theta\big)
   &= \arg\min_\theta\Big(-\mathbb{E}_{x\sim p_{\text{data}}}\big[\log p_\theta(x)\big]\Big) \\
   &= \arg\max_\theta\ \mathbb{E}_{x\sim p_{\text{data}}}\big[\log p_\theta(x)\big] \\
   &= \theta^* \quad (N \to \infty).
   \end{aligned} \tag{2}
   $$

   最后一个等号用的是第 1 步：$$N \to \infty$$ 时，[式 (1)](#eq-1) 的目标除以 $$N$$ 就是这个期望，所以最小化前向 KL 散度得到的，正是最大似然估计 $$\theta^*$$。

这里藏着一个很关键的性质：我们其实**根本不知道**真实分布 $$p_{\text{data}}(x)$$ 的具体概率值，但前向 KL 把未知的 $$\log p_{\text{data}}(x)$$ 甩进了常数项里，而期望 $$\mathbb{E}_{x\sim p_{\text{data}}}[\cdot]$$ 恰好能直接用训练样本平均来近似——这就是为什么只拿着一批样本，就能把模型分布往真实分布上推。更多关于 KL 散度非负性、以及前向 KL 与反向 KL 行为差异（覆盖模式 vs 锁定模式）的性质，见[数学基础第 7.2–7.3 节](/deep-learning/math-foundation/#73-前向-kl-与反向-kl)与[第 8 节](/deep-learning/math-foundation/#8-最大似然估计)。后面所有显式密度的模型（自回归模型、VAE、扩散模型）本质上都在优化 [式 (1)](#eq-1) 或它的下界。

**数值示例：最大似然在比较什么。** 由上面的拆项，平均负对数似然（NLL，negative log-likelihood，也就是交叉熵）满足 $$\mathrm{NLL} = H(p_{\text{data}}) + \mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$：它以数据自身的熵为固定下界，高出下界的那部分恰好就是 KL 散度。看[第 3.2 节](#32-三色纯色图的例子独立像素与链式法则)的 2×2 三色图，数据熵 $$H(p_{\text{data}}) = \ln 3 = 1.099$$ nats：

- **模型 A（每个像素独立）**：每张纯色图的概率是 $$1/81$$，NLL $$= \ln 81 = 4.394$$ nats，比下界高出 $$\ln 81 - \ln 3 = \ln 27 = 3.296$$ nats，这就是它与真实分布的 KL 散度（逐项计算见[第 3.2 节](#32-三色纯色图的例子独立像素与链式法则)的推导）。
- **模型 B（自回归）**：每张纯色图的概率是 $$1/3$$，和数据一致，NLL $$= 1.099$$ nats，正好降到数据分布的熵，此时 $$\mathrm{KL} = 0$$，不可能再低。

NLL 越低，模型越接近数据分布（[式 (2)](#eq-2)）。[第 4.4 节](#44-实验二值化-fashionmnist)在 784 个像素的图像上做的是同一件事：独立像素基线和 PixelCNN 的差别，就是“学没学像素之间的依赖”。

### 3.4 生成模型的分类

Goodfellow 的教程 [[2]](#ref-2) 按“是否显式写出 $$p_\theta(x)$$”把生成模型分成两大类。下图在原分类的基础上加入了之后出现的扩散模型和 Flow Matching：

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" role="img" aria-label="生成模型的分类树：显式密度（精确、近似）、隐式密度、学习向量场">
  <defs><marker id="ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="300" y="12" width="160" height="38" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="380" y="36" text-anchor="middle" class="lane">生成模型</text>
  <rect x="40" y="88" width="250" height="38" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="165" y="112" text-anchor="middle" class="lane">显式密度：写出 p(x)</text>
  <rect x="330" y="88" width="180" height="38" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="420" y="112" text-anchor="middle" class="lane">隐式密度：只会采样</text>
  <rect x="545" y="88" width="195" height="38" rx="6" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="642" y="112" text-anchor="middle" class="lane">学习向量场</text>
  <g stroke="#667085" stroke-width="1.4" fill="none" marker-end="url(#ga)">
    <path d="M340,50 L180,86"/><path d="M390,50 L420,86"/><path d="M430,50 L630,86"/>
    <path d="M120,126 L95,166"/><path d="M210,126 L235,166"/><path d="M420,126 L420,166"/><path d="M642,126 L642,166"/>
  </g>
  <rect x="15" y="168" width="160" height="34" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="95" y="190" text-anchor="middle">精确可算</text>
  <rect x="190" y="168" width="110" height="34" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="245" y="190" text-anchor="middle">近似：下界</text>
  <rect x="345" y="168" width="150" height="34" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="420" y="190" text-anchor="middle">对抗训练</text>
  <rect x="555" y="168" width="175" height="34" rx="6" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="642" y="190" text-anchor="middle">score 或速度场</text>
  <text x="95" y="226" text-anchor="middle">自回归：PixelRNN、</text>
  <text x="95" y="244" text-anchor="middle">PixelCNN、GPT</text>
  <text x="95" y="268" text-anchor="middle">Normalizing Flow：</text>
  <text x="95" y="286" text-anchor="middle">RealNVP、Glow</text>
  <text x="245" y="226" text-anchor="middle">VAE（ELBO）</text>
  <text x="245" y="250" text-anchor="middle">DDPM（ELBO）</text>
  <text x="420" y="226" text-anchor="middle">GAN、WGAN、</text>
  <text x="420" y="244" text-anchor="middle">StyleGAN</text>
  <text x="642" y="226" text-anchor="middle">Score SDE（score）</text>
  <text x="642" y="250" text-anchor="middle">Flow Matching（速度）</text>
  <text x="642" y="274" text-anchor="middle">DDPM 也可看作这一类</text>
  <text x="380" y="318" text-anchor="middle" class="sm">本文第 4 节讲“精确可算”中的自回归模型；其余各类见第 6 节的文章导航</text>
</svg>
<figcaption>按 Goodfellow [2] 的“显式 / 隐式密度”分类重画，并加入扩散模型和 Flow Matching 所在的“学习向量场”一支。DDPM（denoising diffusion probabilistic model）既可以从 ELBO 推导，也可以看成学 score，所以出现在两处。</figcaption>
</figure>

- **显式密度，精确可算**：模型直接写出 $$p_\theta(x)$$，并且能精确计算。
  - **自回归模型**（autoregressive model）用概率的链式法则把 $$p(x)$$ 拆成一串一维条件概率的乘积，每一项用网络预测。早期叫 FVBN（Fully Visible Belief Network，“所有变量都可见”，没有 latent），代表是 PixelRNN、PixelCNN [[3]](#ref-3)，LLM 也属于这一类。见[第 4 节](#4-自回归模型pixelrnn-与-pixelcnn)。
  - **Normalizing Flow** 用一串**可逆**的变换把高斯噪声 $$z$$ 变成数据 $$x$$，用变量替换公式（见[数学基础第 6 节](/deep-learning/math-foundation/#6-变量替换与-jacobian)）精确算出 $$p(x)$$ [[9]](#ref-9)。代价是每一层都必须可逆、Jacobian 行列式要好算，网络结构受限。
- **显式密度，近似**：$$p_\theta(x)$$ 写得出但算不出，只能优化它的一个下界。
  - **VAE** 引入 latent $$z$$，$$p(x) = \int p(z)\,p(x \mid z)\,dz$$ 积不出来，于是最大化**证据下界 ELBO**（见[数学基础第 9.2 节](/deep-learning/math-foundation/#92-证据下界-elbo)）。见 [VAE 与 VQ-VAE](/deep-learning/generative-models-1-vae/)。
  - **DDPM** 把“逐步加噪”的每一步当作 latent，训练目标同样是 ELBO。见[扩散模型原理](/deep-learning/diffusion-study/)。
- **隐式密度**：不写出 $$p_\theta(x)$$，只学一个能采样的生成器。**GAN** 用一个判别器和生成器对抗训练，判别器提供“生成的样本像不像真的”这一信号。见 [GAN](/deep-learning/generative-models-2-gan/)。
- **学习向量场**：不直接表示 $$p(x)$$，而是学一个把噪声逐步搬到数据的“方向”。Score SDE（stochastic differential equation）学 **score**（$$\nabla_x \log p(x)$$，见[数学基础第 10 节](/deep-learning/math-foundation/#10-score-函数)），Flow Matching 学速度场；生成时解一个 SDE 或 ODE（ordinary differential equation）。见 [Score SDE](/deep-learning/score-sde/) 和 [Flow Matching](/deep-learning/flow-matching/)。

几类方法的对比：

| 类别 | 训练目标 | 能算 $$p(x)$$ 吗 | 采样速度 | 典型问题 |
|---|---|---|---|---|
| 自回归（PixelCNN、GPT，即 generative pre-trained Transformer） | 精确的最大似然 | 能，精确 | 慢：$$n$$ 个变量要 $$n$$ 次前向 | 生成顺序是人为规定的，采样串行 |
| Normalizing Flow | 精确的最大似然 | 能，精确 | 快：一次前向 | 网络必须可逆，表达能力受限 |
| VAE | ELBO（似然的下界） | 只能算下界 | 快：一次前向 | 样本偏模糊 |
| GAN | 对抗（判别器的分类损失） | 不能 | 快：一次前向 | 训练不稳定、模式坍缩 |
| 扩散 / Score / Flow Matching | ELBO、去噪或回归向量场 | 可以借助 ODE 算，但很贵 | 慢：几十到上千步，蒸馏后可以 1–4 步 | 采样步数多 |

这张表可以看成整个生成模型系列的路线：VAE 和 GAN 解决了自回归模型“采样慢”的问题，但一个样本模糊、一个训练不稳定；扩散模型用多步采样换来了稳定的训练和高质量的样本；之后的 [DDIM](/deep-learning/ddim/)、[一致性模型](/deep-learning/consistency-models/) 等又在想办法把步数降下来。

## 4. 自回归模型：PixelRNN 与 PixelCNN

自回归模型是最直接的显式密度模型：用链式法则把一张图的联合分布拆开，每一项都是“给定前面的像素，预测下一个像素”的分类问题。这和 [LLM 预测下一个 token](/deep-learning/llm-basics/#31-链式法则) 是完全相同的思路。

### 4.1 链式法则：把联合分布拆成条件分布

一张图片 $$x$$ 的概率 $$p(x)$$ 是它所有像素的联合概率 $$p(x_1, x_2, \dots, x_n)$$。按某个固定顺序（通常是从左上角开始逐行扫描，即 raster scan）排列像素，由概率的乘法法则（见[数学基础第 3.2 节](/deep-learning/math-foundation/#32-联合边缘和条件分布)）可以把它**精确地**写成 [[1]](#ref-1)：

<span id="eq-3"></span>

$$
p(x) = \prod_{i=1}^{n} p\big(x_i \mid x_1, \dots, x_{i-1}\big) = \prod_{i=1}^{n} p\big(x_i \mid x_{<i}\big). \tag{3}
$$

这一步没有任何近似，任何分布都可以这样写。难点在于每个条件分布 $$p(x_i \mid x_{<i})$$ 都很复杂，于是用一个神经网络来表示它：输入前面的像素，输出第 $$i$$ 个像素取各个值的概率。

每个条件分布都是一个离散分布：二值图像就是一个伯努利分布（网络输出一个概率），8 bit 灰度图像就是 256 类的 softmax。所以

$$
-\log p(x) = \sum_{i=1}^{n} -\log p\big(x_i \mid x_{<i}\big)
$$

就是 $$n$$ 个分类问题的交叉熵之和，可以直接用 [式 (1)](#eq-1) 训练，得到的也是**精确的**对数似然。这是自回归模型相对 VAE、GAN 最大的优点：似然可以直接拿来比较不同模型的好坏。

**以 2×2 彩色图为例。** 对[第 3.1 节](#31-一张图片的概率是什么)的 12 个通道值，[式 (3)](#eq-3) 有 12 个因子，每个因子是一个 256 类的 softmax：

$$
\begin{aligned}
p_\theta(x) &= \prod_{i=1}^{12} p_\theta(x_i \mid x_{<i}), \\
p_\theta(x_i = v \mid x_{<i}) &= \operatorname{softmax}\big(f_\theta(x_{<i})\big)_v,\quad v \in \{0, 1, \dots, 255\},
\end{aligned}
$$

其中 $$f_\theta$$ 是网络：输入前面的通道值，输出 256 个 logits。第 1 个因子没有前文，网络只输出一组固定的 logits。

- **算一张图的概率**：把图的 12 个数依次作为输入，第 $$i$$ 步从 softmax 里读出真实值 $$x_i$$ 那一类的概率，12 个概率相乘。以全红图 $$(255, 0, 0, 255, 0, 0, \dots)$$ 为例，第 1 步读 $$p_\theta(x_1 = 255)$$，第 2 步读 $$p_\theta(x_2 = 0 \mid x_1 = 255)$$，第 3 步读 $$p_\theta(x_3 = 0 \mid x_1 = 255, x_2 = 0)$$，依此类推。
- **训练**：负对数似然 $$-\log p_\theta(x) = \sum_{i=1}^{12} -\log p_\theta(x_i \mid x_{<i})$$ 是 12 个分类交叉熵之和，每个分类的标签就是图里真实的通道值。训练时 12 个值都已知，12 个交叉熵可以一起算；[第 4.3 节](#43-pixelcnn用-masked-convolution-并行训练)的 masked convolution 就是为此设计的。
- **生成**：从第 1 个 softmax 中采出 $$x_1$$，把它作为输入算出第 2 个 softmax、采出 $$x_2$$，依次采完 12 个数，就得到一张新图。每一步都要等前一步的结果，所以生成是串行的。

把像素值看成连续的实数（例如缩放到 $$[-1, 1]$$）时，$$p$$ 从概率表变成概率密度，求和换成积分，思路不变。VAE 和扩散模型假设像素服从高斯分布，这时负对数似然就是 MSE（mean squared error，见[数学基础第 8.3 节](/deep-learning/math-foundation/#83-常用损失都是负对数似然)）。

#### 4.1.1 代码：2×2 彩色图上的完整流程

下面把上面三件事写成一段完整、可以直接运行的代码，数据处理、网络、loss、训练、算概率和采样都在里面。为了看清每一步，网络用最简单的 MLP，不用卷积。完整脚本是 `code/pixelcnn/fvbn_2x2.py`，4 核 CPU 约 3 秒。

**1. 数据。** 就是[第 1 节](#1-背景)和[第 3.2 节](#32-三色纯色图的例子独立像素与链式法则)的例子：5000 张 2×2 的纯色图，颜色从红、绿、蓝里等概率选一种，4 个像素同色。数据分布只在 3 张图上各有 1/3 的概率，熵是 $$\ln 3 = 1.099$$ nats，这是平均 NLL 能达到的下限（[第 3.3 节](#33-训练目标最大似然与-kl-散度)）。每张图按扫描顺序展开成 12 个 0–255 的整数，就是[第 3.1 节](#31-一张图片的概率是什么)的 $$x = (x_1, \dots, x_{12})$$。

**2. 一张图怎样变成 12 个分类样本。** 网络 $$f_\theta$$ 的输入有两部分：一是“前文”，即 12 个数除以 255（255 变成 1.0，0 还是 0，128 会变成 0.502），其中第 $$i$$ 个及之后的位置置 0；二是第 $$i$$ 个位置的 one-hot，告诉网络这次要预测哪一个数。只看前文分不清“这个数本来是 0”和“这个数还没看到、被置成了 0”，所以要把位置一起给进去。以全红图 $$x = (255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0)$$ 为例：

| 因子 | 前文（12 维，除以 255，未看到的位置为 0） | 位置（12 维 one-hot） | 标签（256 类之一） |
|---|---|---|---|
| $$p(x_1)$$ | $$(0, 0, 0, 0, \dots, 0)$$ | $$e_1$$ | 255 |
| $$p(x_2 \mid x_1)$$ | $$(1, 0, 0, 0, \dots, 0)$$ | $$e_2$$ | 0 |
| $$p(x_3 \mid x_{1:2})$$ | $$(1, 0, 0, 0, \dots, 0)$$ | $$e_3$$ | 0 |
| $$p(x_4 \mid x_{1:3})$$ | $$(1, 0, 0, 0, \dots, 0)$$ | $$e_4$$ | 255 |
| $$p(x_5 \mid x_{1:4})$$ | $$(1, 0, 0, 1, 0, \dots, 0)$$ | $$e_5$$ | 0 |
| … | … | … | … |
| $$p(x_{12} \mid x_{1:11})$$ | $$(1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0)$$ | $$e_{12}$$ | 0 |

每一行是一个普通的 256 类分类问题：输入 24 维，输出 256 个 logits，标签是这个位置的真实值。这张图的 loss 是 12 行交叉熵之和，正好等于 $$-\log p_\theta(x)$$；一个 batch 的 loss 是这个和在 batch 上的平均。最后一行的前文里也不含 $$x_{12}$$ 本身，所以网络不能“抄答案”。

除以 255 只是把**网络的输入**缩放到 $$[0, 1]$$。直接输入 0–255 的原值也能训练，但第一层的输出会大上百倍，和初始化设定的尺度不匹配，同样的学习率下容易不稳（见[神经网络基础第 3.1 节](/deep-learning/nn-basics/#31-参数初始化)）。**标签不缩放**，仍是 0–255 的整数，因为它在下面是当类别编号用的。

**3. 真实值怎样进入 loss：当作下标，不做相减。** 网络输出的不是一个预测的像素值，而是 256 个 logits，softmax 之后是“这个位置取 0、1、…、255 各自的概率”。真实值只用来**挑出其中一个概率**：真实值是 255，就取第 255 类的概率 $$p_\theta(x_i = 255 \mid x_{<i})$$，这一步的 loss 是它的负对数。以训练好的模型和全红图为例：

(1) 第 1 步没有前文。训练集里只有红图的 $$x_1 = 255$$（约 1/3），绿图和蓝图的 $$x_1$$ 都是 0，所以模型给出 $$p_\theta(x_1 = 255) = 0.342$$、$$p_\theta(x_1 = 0) = 0.658$$。真实值是 255，loss 是 $$-\ln 0.342 = 1.072$$。

(2) 第 2 步看到 $$x_1 = 255$$，只可能是红图，模型给出 $$p_\theta(x_2 = 0 \mid x_1 = 255) \approx 1.000$$，loss 约为 0。后面 10 步同理，loss 都接近 0。

12 步加起来是 1.074，就是 $$-\ln p_\theta(\text{全红图})$$，对应概率 0.341。作为对照，如果第 1 步看到的是 $$x_1 = 0$$（绿图或蓝图），第 2 步两种可能各占约一半，$$p_\theta(x_2 = 0 \mid x_1 = 0) = 0.548$$：还分不清的时候，模型就把概率分开放。

“相减”只出现在梯度里：交叉熵对 logits 的梯度是 softmax 概率向量减去真实值的 one-hot（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）。对全红图的第 1 步，梯度在第 255 类是 $$0.342 - 1 = -0.658$$，把这一类的 logit 往上推；在第 0 类是 $$0.658 - 0 = 0.658$$，往下压。相减的是两个 256 维的概率向量，不是像素值。让网络直接输出一个数、再和真实像素值相减求平方，是回归（MSE）的做法，对应把像素当成连续值的高斯似然，也就是上面“把像素值看成连续的实数”那一段。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 每张图 12 个数（4 个像素 × 3 个通道），每个数 256 类。
# 代码里位置从 0 编号：正文的 x_1, ..., x_12 对应 x[:, 0] 到 x[:, 11]。
D, K = 12, 256
palette = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255]])               # 红、绿、蓝
# 严格下三角：第 i 行在位置 0, ..., i-1 上是 1，决定预测第 i 个数时能看到哪些数。
visible = torch.tril(torch.ones(D, D), diagonal=-1)
eye = torch.eye(D)


def make_data(n=5000):
    """uint8 图片 [n, 2, 2, 3] -> 整数向量 [n, 12]。

    每张图从 3 种颜色里随机选一种，expand 铺满 2×2，再按“左上、右上、左下、右下，
    像素内 R、G、B”展开。这就是全部的数据处理：标签就是 0–255 的整数类别，不做归一化。
    """
    colour = torch.randint(0, len(palette), (n,))
    imgs = palette[colour][:, None, None, :].expand(-1, 2, 2, -1)    # [n, 2, 2, 3]，4 个像素同色
    return imgs.reshape(-1, D)                                       # [n, 12]


class MLPModel(nn.Module):
    """f_θ(x_<i, i) -> x_i 的 256 个 logits。

    输入 24 维 = 12 维前文 + 12 维位置 one-hot；12 个条件分布共用这一个网络，靠位置区分。
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * D, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, K))

    def forward(self, x):
        """[B, 12] 整数图片 -> [B, 12, 256]：一次算出所有 i 的 p(x_i | x_<i) 的 logits。

        对整个 batch 同时构造上表的 12 行：每张图复制成 12 行，第 i 行只留前 i 个数，
        再拼上位置 one-hot。第 i 行的输入里没有 x_i 本身，网络不能“抄答案”。
        """
        B = x.shape[0]
        ctx = (x.float() / 255)[:, None, :] * visible                # [B, 12, 12]：缩放到 [0, 1]，第 i 行只留 x_<i
        pos = eye.expand(B, D, D)                                    # [B, 12, 12]：第 i 行是 one-hot(i)
        return self.net(torch.cat([ctx, pos], dim=-1))               # [B, 12, 256]


def nll(model, x):
    """每张图的负对数似然 -log p(x) = 12 个交叉熵之和，单位 nats。

    把 logits 和标签摊平成 B × 12 个普通的 256 类分类样本，逐个算
    -log softmax(logits)[x_i]，再按图把 12 个加起来。
    """
    lg = model(x)
    return F.cross_entropy(lg.reshape(-1, K), x.reshape(-1), reduction="none").view(-1, D).sum(1)


def train(model, x, steps=501, batch_size=256, lr=3e-3):
    """最大似然（式 (1)）= 最小化平均 NLL。

    第 0 步 NLL 约 66.4 ≈ 12 ln 256 = 66.5：初始网络对 256 个值几乎一视同仁。
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        batch = x[torch.randint(0, len(x), (batch_size,))]
        loss = nll(model, batch).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            print(f"step {step:3d}  NLL {loss.item():.3f} nats / image")


@torch.no_grad()
def evaluate(model, x):
    # 训练完约 1.105，几乎到了下限 ln 3 = 1.099：基本学到了数据分布。
    print(f"model NLL {nll(model, x).mean():.3f}   data entropy ln 3 = {math.log(3):.3f}")
    # 对照：第 3.2 节的模型 A。先把每个像素换成颜色编号 c，
    # 再让 4 个像素各自按训练集里的颜色频率独立取色。NLL ≈ ln 81 = 4.394：
    # 每个像素单看都对，但不知道像素之间的关系。
    c = (x.view(-1, 4, 1, 3) == palette).all(-1).float().argmax(-1)       # [N, 4]：每个像素的颜色编号
    freq = torch.stack([(c == k).float().mean(0) for k in range(len(palette))], 1)   # [4 个像素, 3 种颜色]
    ind = -torch.log(freq[torch.arange(4), c]).sum(1).mean()
    print(f"independent-pixels baseline NLL {ind:.3f}   ln 81 = {math.log(81):.3f}")
    # 一张图的概率 p(x) = exp(-NLL(x))：全红图约 0.341（真实值 1/3 ≈ 0.333）；
    # 左列红、右列蓝的图训练集里没有，概率只有约 5.8e-9。
    red = palette[0].repeat(4)[None]
    mixed = torch.cat([palette[0], palette[2], palette[0], palette[2]])[None]
    print(f"p(solid red) = {torch.exp(-nll(model, red)).item():.3f}   "
          f"p(red/blue mix) = {torch.exp(-nll(model, mixed)).item():.1e}")


@torch.no_grad()
def sample(model, n=8):
    """一个数一个数地生成。

    从全 0 开始，第 i 步用已采出的前 i 个数算第 i 行的 softmax，采一个值写回 s[:, i]。
    模型每次都算 12 行，但第 i 行只看得到 s 的前 i 个数，后面还没采的 0 不影响它。
    12 步必须一步接一步，这就是“生成是串行的”。
    """
    s = torch.zeros(n, D, dtype=torch.long)
    for i in range(D):
        p = F.softmax(model(s)[:, i], dim=-1)
        s[:, i] = torch.multinomial(p, 1).squeeze(1)
    return s


def main():
    torch.manual_seed(0)
    x = make_data()
    model = MLPModel()
    train(model, x)
    evaluate(model, x)
    s = sample(model).view(-1, 4, 3)
    # 8 个样本都应是 3 种颜色之一，并且 4 个像素同色。
    print(s[:, 0].tolist())                                          # 每个样本左上角像素的颜色
    print("all 4 pixels equal:", (s == s[:, :1]).all(dim=(1, 2)).tolist())


if __name__ == "__main__":
    main()
```

运行结果：

```text
step   0  NLL 66.462 nats / image
step 100  NLL 1.346 nats / image
step 200  NLL 1.119 nats / image
step 300  NLL 1.099 nats / image
step 400  NLL 1.102 nats / image
step 500  NLL 1.116 nats / image
model NLL 1.105   data entropy ln 3 = 1.099
independent-pixels baseline NLL 4.394   ln 81 = 4.394
p(solid red) = 0.341   p(red/blue mix) = 5.8e-09
[[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 255, 0], [0, 0, 255], [255, 0, 0], [0, 0, 255], [255, 0, 0]]
all 4 pixels equal: [True, True, True, True, True, True, True, True]
```

这段代码为每张图显式地造了 12 份输入，12 个数还好；28×28 的图有 784 个数，就要造 784 份，太浪费。[第 4.2 节](#42-pixelrnn用-rnn-记住前面的像素)和[第 4.3 节](#43-pixelcnn用-masked-convolution-并行训练)只换掉模型类（`MLPModel` 的 `forward`），分别用 RNN 和 masked convolution 来保证“第 $$i$$ 个输出只看 $$x_{<i}$$”；`make_data`、`nll`、`train`、`evaluate` 和 `sample` 都和上面一样。

### 4.2 PixelRNN：用 RNN 记住前面的像素

最直接的做法是用一个 [RNN / LSTM](/deep-learning/nn-basics/#452-rnn)（循环神经网络：按顺序读入序列，用一个隐状态记住之前读过的内容）按扫描顺序依次读入像素，用隐状态记住“前面所有像素”，再预测下一个像素 [[3]](#ref-3)。

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/pixelrnn-dependency.png" alt="PixelRNN：从左上角开始，用 LSTM 建模和之前像素的依赖">
<figcaption>PixelRNN 从左上角开始逐个生成像素（绿色是已生成的像素，箭头是依赖关系），用 LSTM（long short-term memory）建模和之前像素的依赖。缺点是训练和生成都是串行的，很慢。图源：CS231n [1]。</figcaption>
</figure>

问题在于 RNN 必须按顺序计算：即使训练时所有像素都已知，第 $$i$$ 个位置的隐状态也要等前 $$i-1$$ 个算完。一张 28×28 的图就要串行 784 步，训练和生成都很慢。

#### 4.2.1 代码：把 MLP 换成 GRU

在 [第 4.1 节](#41-链式法则把联合分布拆成条件分布)的 2×2 例子上，只把 `MLPModel` 换成一个 GRU（gated recurrent unit，LSTM 的简化版，用法相同），其余代码不变（完整脚本是 `code/pixelcnn/fvbn_2x2_variants.py rnn`）：

```python
class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(K + 1, 32)           # 256 个取值，外加一个起始符 START = 256
        self.rnn = nn.GRU(32, 128, batch_first=True)
        self.head = nn.Linear(128, K)

    def forward(self, x):                            # [B, 12] -> [B, 12, 256]
        start = torch.full((x.shape[0], 1), K)
        inp = torch.cat([start, x[:, :-1]], dim=1)   # 右移一位：第 i 步读入 x_{i-1}，第 1 步读 START
        h, _ = self.rnn(self.emb(inp))               # [B, 12, 128]：第 i 步的隐状态只汇总了 x_<i
        return self.head(h)                          # [B, 12, 256]
```

和 4.1 的 MLP 相比有三处不同：

- **“只看前面”靠右移和顺序计算保证，不需要 `visible` 掩码。** 输入序列整体右移一位、开头补一个起始符，第 $$i$$ 步读到的是 $$x_{i-1}$$；RNN 的隐状态只能汇总已经读过的输入，所以第 $$i$$ 步的输出只依赖 $$x_{<i}$$。
- **不需要位置 one-hot。** RNN 一步一步走，走到第几步本身就是位置信息。
- **输入用 embedding，不再除以 255。** 每个取值当成一个类别，查表得到 32 维向量；和输出端的 256 类 softmax 对称。

训练时 `forward` 仍然一次返回 12 个位置的 logits，`nll` 和 `train` 完全不变；但 GRU 内部要按顺序走 12 步，这就是上面说的“训练也是串行的”。采样可以直接用 4.1 的 `sample`，每一步把整段序列重新跑一遍；更省的写法是保留隐状态，每一步只喂一个新值。500 步训练后 NLL 是 1.104，采样出的 8 张图都是纯色图。

### 4.3 PixelCNN：用 masked convolution 并行训练

PixelCNN [[3]](#ref-3) 换用卷积（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-卷积神经网络)）：位置 $$i$$ 的输出只由它周围一个窗口内的像素计算。为了满足 [式 (3)](#eq-3) “只能看前面的像素”，把卷积核中对应“当前像素之后”的那些权重**固定为 0**，这叫 **masked convolution**（带掩码的卷积）。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 220" role="img" aria-label="5x5 卷积核的两种 mask：mask A 不看中心像素，mask B 可以看中心像素">
  <g transform="translate(110,30)">
    <text x="75" y="-8" text-anchor="middle" class="lane">mask A（第一层）</text>
    <g stroke="#98a2b3">
      <rect x="0" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="0" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="30" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="60" width="30" height="30" fill="#fff" stroke="#e0662b" stroke-width="2.5"/><rect x="90" y="60" width="30" height="30" fill="#fff"/><rect x="120" y="60" width="30" height="30" fill="#fff"/>
      <rect x="0" y="90" width="30" height="30" fill="#fff"/><rect x="30" y="90" width="30" height="30" fill="#fff"/><rect x="60" y="90" width="30" height="30" fill="#fff"/><rect x="90" y="90" width="30" height="30" fill="#fff"/><rect x="120" y="90" width="30" height="30" fill="#fff"/>
      <rect x="0" y="120" width="30" height="30" fill="#fff"/><rect x="30" y="120" width="30" height="30" fill="#fff"/><rect x="60" y="120" width="30" height="30" fill="#fff"/><rect x="90" y="120" width="30" height="30" fill="#fff"/><rect x="120" y="120" width="30" height="30" fill="#fff"/>
    </g>
  </g>
  <g transform="translate(330,30)">
    <text x="75" y="-8" text-anchor="middle" class="lane">mask B（后面的层）</text>
    <g stroke="#98a2b3">
      <rect x="0" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="0" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="30" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="60" width="30" height="30" fill="#2a6fdb" stroke="#e0662b" stroke-width="2.5"/><rect x="90" y="60" width="30" height="30" fill="#fff"/><rect x="120" y="60" width="30" height="30" fill="#fff"/>
      <rect x="0" y="90" width="30" height="30" fill="#fff"/><rect x="30" y="90" width="30" height="30" fill="#fff"/><rect x="60" y="90" width="30" height="30" fill="#fff"/><rect x="90" y="90" width="30" height="30" fill="#fff"/><rect x="120" y="90" width="30" height="30" fill="#fff"/>
      <rect x="0" y="120" width="30" height="30" fill="#fff"/><rect x="30" y="120" width="30" height="30" fill="#fff"/><rect x="60" y="120" width="30" height="30" fill="#fff"/><rect x="90" y="120" width="30" height="30" fill="#fff"/><rect x="120" y="120" width="30" height="30" fill="#fff"/>
    </g>
  </g>
  <g transform="translate(540,60)">
    <rect x="0" y="0" width="18" height="18" fill="#2a6fdb" stroke="#98a2b3"/><text x="26" y="14">权重保留（1）</text>
    <rect x="0" y="30" width="18" height="18" fill="#fff" stroke="#98a2b3"/><text x="26" y="44">权重置 0</text>
    <rect x="0" y="60" width="18" height="18" fill="#fff" stroke="#e0662b" stroke-width="2.5"/><text x="26" y="74">当前像素（中心）</text>
  </g>
  <text x="380" y="210" text-anchor="middle" class="sm">mask A 让第一层的输出不包含当前像素自己；之后各层的中心已经只含“之前”的信息，所以 mask B 可以看中心</text>
</svg>
<figcaption>5×5 卷积核的两种 mask [3]。中心是当前像素，只保留它上面的所有行和同一行左边的权重。</figcaption>
</figure>

为什么要两种 mask：第一层直接看输入图像，如果中心权重不为 0，输出就会“偷看”到要预测的像素本身，所以第一层用 **mask A**（中心也置 0）。经过第一层之后，每个位置的特征只包含它之前的像素信息，后面的层再看中心位置就不会泄露，所以用 **mask B**（保留中心）。

masked convolution 带来的关键好处是**训练可以并行**：训练时整张图都已知，一次前向就能同时算出全部 $$n$$ 个位置的条件概率，每个位置都只用到了它之前的真实像素（这和 LLM 训练时用[因果掩码](/deep-learning/llm-basics/#52-因果掩码)一次算出所有位置的损失是同一个道理）。但**生成仍然是串行的**：第 $$i$$ 个像素要等前面的像素都采出来，所以生成一张 28×28 的图仍然要做 784 次前向 [[1]](#ref-1)。

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/pixelcnn-context-region.png" alt="PixelCNN：用 masked convolution 在上下文区域上建模依赖">
<figcaption>PixelCNN 用卷积在当前像素之前的上下文区域（灰色区域，红色虚线是卷积窗口）上预测当前像素（黑色）。训练可以并行，生成依然要逐个像素。图源：CS231n [1]，原图出自 [3]。</figcaption>
</figure>

#### 4.3.1 代码：把 MLP 换成 masked convolution

还是 [第 4.1 节](#41-链式法则把联合分布拆成条件分布)的 2×2 例子，把 12 个数看成一条长度为 12 的一维序列，把 `MLPModel` 换成一维的 masked convolution，其余代码不变（完整脚本是 `code/pixelcnn/fvbn_2x2_variants.py cnn`）：

```python
class MaskedConv1d(nn.Conv1d):
    """mask A：不看当前位置（第一层）；mask B：可以看当前位置（后面的层）。"""
    def __init__(self, mask_type, cin, cout, k):
        super().__init__(cin, cout, k, padding=k // 2)
        mask = torch.ones(k)
        mask[k // 2 + (mask_type == "B"):] = 0       # A：中心及右边置 0；B：只把中心右边置 0
        self.register_buffer("mask", mask)

    def forward(self, h):
        return F.conv1d(h, self.weight * self.mask, self.bias, padding=self.padding)


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(K, 32)
        self.pos = nn.Parameter(torch.zeros(1, 32, D))   # 位置编码：卷积本身分不清当前是 R、G 还是 B
        self.net = nn.Sequential(MaskedConv1d("A", 32, 128, 23), nn.ReLU(),   # 23 = 左 11 + 中心 + 右 11
                                 MaskedConv1d("B", 128, 128, 3), nn.ReLU(), nn.Conv1d(128, K, 1))

    def forward(self, x):                            # [B, 12] -> [B, 12, 256]
        h = self.emb(x).transpose(1, 2) + self.pos   # [B, 32, 12]：Conv1d 要求通道在第 2 维
        return self.net(h).transpose(1, 2)           # [B, 12, 256]：一次前向，第 i 列只依赖 x_<i
```

和 4.1 的 MLP 相比：

- **`visible` 掩码挪进了卷积核。** 4.1 为每张图造 12 份输入、每份用 `visible` 的一行遮住后面的数；这里只送一份输入，卷积核里“当前位置之后”的权重固定为 0，一次前向就得到 12 个位置的 logits。这就是 PixelCNN 能并行训练的原因。
- **第一层 mask A，后面 mask B。** 第一层的中心权重也置 0，第 $$i$$ 列的输出不含 $$x_i$$ 本身；之后各层的第 $$i$$ 列已经只含 $$x_{<i}$$ 的信息，可以看中心。脚本里有一个检查：改动 $$x_6, \dots, x_{12}$$，前 6 个位置的 logits 不变。
- **位置编码。** 卷积在每个位置用同一组权重，分不清当前要预测的是 R、G 还是 B，所以给输入加一个可学习的位置向量 `self.pos`，作用和 4.1 的位置 one-hot 一样。
- **感受野。** 第一层的核长 23，第 $$i$$ 列能看到左边全部 11 个位置。核短的时候要叠很多层才能看到很远的位置，这正是二维 PixelCNN 感受野有限、有盲区的来源（见下文）。

500 步训练后 NLL 是 1.100，采样出的 8 张图都是纯色图。

#### 4.3.2 图像上的 PixelCNN：二维 masked convolution

真实的 PixelCNN 在二维图像上做同样的事：mask 保留当前像素上面的所有行和同一行左边的权重。下面是[第 4.4 节](#44-实验二值化-fashionmnist)实验用的网络（完整代码在 `code/pixelcnn/pixelcnn.py`），输入是二值图像，所以每个位置只输出一个 logit，表示这个像素为 1 的概率，loss 用 BCE：

```python
class MaskedConv2d(nn.Conv2d):
    """mask 'A'：不看当前像素（第一层）；mask 'B'：可以看当前像素（后面的层）。"""
    def __init__(self, mask_type, *args, **kw):
        super().__init__(*args, **kw)
        kH, kW = self.kernel_size
        mask = torch.ones(kH, kW)
        mask[kH // 2, kW // 2 + (mask_type == 'B'):] = 0   # 当前行：中心（A）或中心右边（B）置 0
        mask[kH // 2 + 1:] = 0                          # 下面所有行置 0
        self.register_buffer('mask', mask[None, None])  # [1, 1, kH, kW]，广播到所有输入输出通道

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride, self.padding)

class PixelCNN(nn.Module):
    def __init__(self, c=64, n_layers=6):
        super().__init__()
        layers = [MaskedConv2d('A', 1, c, 7, padding=3), nn.ReLU()]
        for _ in range(n_layers):
            layers += [MaskedConv2d('B', c, c, 3, padding=1), nn.ReLU()]
        layers += [nn.Conv2d(c, 1, 1)]          # 1x1 卷积不跨位置，不需要 mask
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # x: [B, 1, H, W]，取值 0/1
        return self.net(x)                      # [B, 1, H, W] 的 logit：p(x_i = 1 | x_<i)

def nll(model, x):                              # 训练：一次前向算出所有像素的条件概率
    return F.binary_cross_entropy_with_logits(model(x), x, reduction='sum') / x.shape[0]

@torch.no_grad()
def sample(model, n, H=28, W=28):               # 生成：H*W 次前向，逐个像素采样
    x = torch.zeros(n, 1, H, W)
    for i in range(H):
        for j in range(W):
            p = torch.sigmoid(model(x)[:, :, i, j])
            x[:, :, i, j] = torch.bernoulli(p)
    return x
```

和上面的一维版本相比，只有两处不同：

- **mask 是二维的**：当前行中心（mask A）或中心右边（mask B）置 0，下面所有行置 0。最后的 1×1 卷积不跨位置，不需要 mask。
- **输出是伯努利分布**：每个像素是 0 或 1，网络输出一个 logit，[BCE](/deep-learning/nn-basics/#223-bce-和回归损失) 就是它的负对数似然，`reduction='sum'` 对所有像素**求和**才是整张图的 NLL，再除以 batch 大小。采样（`sample`）仍然是 4.1 那样的循环，只是变成按行、列的双重循环，每次取第 $$(i, j)$$ 个位置的输出。

几个容易出错的地方：

- **第一层必须是 mask A。** 如果第一层也用 mask B，模型可以直接把输入的当前像素复制到输出，训练 loss 会迅速降到接近 0，但采样出来全是噪声。这是检查 PixelCNN 实现时最常见的 bug。
- **用梯度检查因果性。** 对某个位置的输出求关于输入的梯度，梯度不为 0 的输入像素就是它依赖的像素，结果应当是不依赖当前及之后的任何像素。对上面的网络（`code/pixelcnn/check_mask.py`）：

  ```text
  依赖当前或之后的像素: False
  实际看到的之前像素个数: 159 / 406
  ```

- **生成时可以用整张图做输入。** 后面还没采样的位置是 0，但因为 mask，它们不会影响当前位置的输出。代价是每一步都重新计算了整张图，这也是生成慢的原因之一。

**盲区（blind spot）。** 叠加多层 mask B 卷积后，感受野并不能覆盖“之前的所有像素”：当前像素右上方有一块三角形区域永远看不到 [[4]](#ref-4)。上面的检查里，位置 (14, 14) 之前有 406 个像素，7 层网络实际只看到其中的 159 个，一部分是感受野有限，一部分就是盲区。Gated PixelCNN [[4]](#ref-4) 把卷积拆成竖直和水平两个分支解决了盲区，并加入门控激活；PixelCNN++ [[5]](#ref-5) 又改用离散化的 logistic 混合分布作为输出、加入下采样和跨层连接，似然进一步提高。

PixelRNN 和 PixelCNN 的优缺点可以总结如下 [[1]](#ref-1)：

| 优点 | 缺点 | 常见的改进 |
|---|---|---|
| 能精确计算似然 $$p(x)$$；训练数据的似然可以直接作为评价指标；样本质量不错 | 生成是串行的，很慢 | 门控卷积、跨层连接、离散化 logistic 损失、多尺度、训练技巧，见 Gated PixelCNN [[4]](#ref-4) 和 PixelCNN++ [[5]](#ref-5) |

### 4.4 实验：二值化 FashionMNIST

在二值化的 FashionMNIST（像素值大于 0.5 记为 1，否则为 0）上训练上面的 PixelCNN（64 通道，1 层 7×7 mask A + 6 层 3×3 mask B，约 23 万参数，Adam 学习率 $$10^{-3}$$，batch 128，3 个 epoch，4 核 CPU 约 12 分钟）。作为对照，再用一个最简单的基线：**每个像素独立**的伯努利分布，$$p(x) = \prod_i p_i^{x_i}(1-p_i)^{1-x_i}$$，$$p_i$$ 取训练集上像素 $$i$$ 为 1 的比例。

| 模型 | 测试集 NLL（nats / 图） | bits / dim |
|---|---|---|
| 每个像素独立（基线） | 383.1 | 0.705 |
| PixelCNN | 111.4 | 0.205 |

**bits / dim** 是把 NLL 换成以 2 为底、再除以像素数，表示平均每个像素需要多少 bit 来编码，是比较图像生成模型似然的常用单位。

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/pixelcnn_samples.png" alt="二值化 FashionMNIST：真实图像、独立像素基线的采样、PixelCNN 的采样">
<figcaption>第 1 行：二值化的测试图像。第 2 行：独立像素基线的采样，每个像素单独掷硬币，只有一个模糊的“平均轮廓”加上噪点。第 3 行：PixelCNN 的采样，局部是连贯的大块黑白区域，有些能看出上衣、裤子、鞋的轮廓，但整体结构经常不完整。</figcaption>
</figure>

几点观察：

- **条件依赖带来的提升很大。** PixelCNN 的 NLL 从基线的 383.1 降到 111.4 nats / 图，降了约 70%。基线的每个像素只知道“这个位置平均有多大概率是 1”，PixelCNN 知道“左边和上面已经画了什么”，所以能把边缘延续下去、把大块区域填满。似然可以直接比较，正是显式密度模型的好处。
- **样本的局部合理、全局较弱。** 这个网络只有 7 层，每个像素实际只看得到之前 406 个像素中的 159 个（[第 4.3 节](#43-pixelcnn用-masked-convolution-并行训练)的检查），再加上盲区，它很难把握“这是一件完整的衣服”这种全局结构。加深网络、使用 Gated PixelCNN [[4]](#ref-4) 去掉盲区、训练更久都能改善。
- **生成很慢。** 采样 16 张 28×28 的图要做 784 次前向，用了 12.9 秒，而同一个网络对一个 batch 计算训练损失只需要一次前向。图像越大差距越大：一张 256×256 的彩色图有约 20 万个子像素，就要 20 万次前向。

### 4.5 小结：自回归的思想在后面反复出现

自回归模型的优点是似然精确、训练稳定（就是分类问题）；缺点是采样串行，图像越大越慢，而且像素的“先后顺序”是人为规定的。这个思想在后面多次出现：

- **LLM** 就是文本上的自回归模型，GPT 的训练和 PixelCNN 一样“并行训练、串行生成”，见 [LLM 基础](/deep-learning/llm-basics/)；
- **VQ-VAE（vector quantized VAE）的第二阶段**用一个自回归模型（原论文用 PixelCNN）学离散 token 的分布，作为生成时的先验，见 [VAE 与 VQ-VAE 第 7.4 节](/deep-learning/generative-models-1-vae/#74-第二阶段学习先验)；
- 在 latent token 而不是像素上做自回归，序列短了很多，是后来 VQGAN（vector quantized GAN） + Transformer、以及很多图像和视频生成模型的做法。

## 5. AutoEncoder：从压缩到生成的桥

AutoEncoder（自编码器）本身不是生成模型，但它是理解 VAE 的起点：VAE 的结构就是一个 AutoEncoder，只是对中间的 latent 加了约束。AutoEncoder 的基础内容（包括一个可运行的和 PCA 对比的小实验）在[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)，这里只讲和生成模型有关的部分。

### 5.1 结构：编码器和解码器

AutoEncoder 是一个被训练成“输出尽量还原输入”的网络 [[8]](#ref-8)。它不需要标签，训练目标就是输入本身，所以是一种无监督学习。

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/autoencoder-diagram.png" alt="AutoEncoder：编码器把输入压缩成低维表示，解码器再还原">
<figcaption>Encoder 把输入（左）压缩成一个低维的表示（中间的小方块），Decoder 再从它还原输入（右）。图源：[8]。</figcaption>
</figure>

它由两部分组成：

- **Encoder（编码器）**：把输入 $$x$$ 映射成一个通常低维得多的表示 $$z$$，称为 **latent**（编码）。
- **Decoder（解码器）**：从 $$z$$ 还原出一个和输入同样形状的输出 $$\hat x$$。

<span id="eq-4"></span>

$$
z = f_\phi(x), \qquad \hat x = g_\theta(z) = g_\theta\big(f_\phi(x)\big). \tag{4}
$$

训练就是在训练集 $$\{x^{(1)}, \dots, x^{(N)}\}$$ 上最小化平均重建损失，Encoder 和 Decoder 一起用梯度下降更新：

$$
\min_{\phi, \theta} \; \frac{1}{N} \sum_{j=1}^{N} \ell\Big(x^{(j)}, \; g_\theta\big(f_\phi(x^{(j)})\big)\Big),
$$

其中 $$\ell$$ 衡量重建结果和输入差多少，两种常用选法见[第 5.2 节](#52-重建损失)。

因为 $$z$$ 的维度比 $$x$$ 小得多（例如下图中 784 → 2），网络无法简单地“复制”输入，只能学会保留数据中最重要的信息。这个“瓶颈”是必需的：如果 $$z$$ 的维度不小于 $$x$$，Encoder 和 Decoder 可以都学成恒等映射，重建损失为 0，但什么也没学到。要么让 $$z$$ 比 $$x$$ 小，要么像[第 5.5 节](#55-autoencoder-的变体和后续用途)的去噪 AutoEncoder 那样给任务加难度。

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/mlp-autoencoder-784-2.png" alt="一个 MLP AutoEncoder：784 → 1000 → 1000 → 2 → 1000 → 1000 → 784">
<figcaption>一个 MLP AutoEncoder：28×28 的图像展平成 784 维，经过两层 1000 维隐藏层压缩到 2 维 latent，再对称地解码回 784 维。图源：[8]。</figcaption>
</figure>

### 5.2 重建损失

训练目标是让 $$\hat x$$ 尽量接近 $$x$$。按数据类型不同，常用两种损失 [[6]](#ref-6)：二值输入用交叉熵，连续输入用平方误差。

**1. 二值输入（例如二值化的 MNIST）：交叉熵（BCE）。** 解码器最后一层用 sigmoid，输出 $$\hat x_k \in (0, 1)$$ 表示第 $$k$$ 个像素为 1 的概率：

<span id="eq-5"></span>

$$
\ell(x, \hat x) = -\sum_{k}\Big[x_k \log \hat x_k + (1 - x_k)\log(1 - \hat x_k)\Big]. \tag{5}
$$

逐项看：$$x_k = 1$$ 时第二项为 0，损失是 $$-\log \hat x_k$$，$$\hat x_k$$ 越接近 1 损失越小；$$x_k = 0$$ 时第一项为 0，损失是 $$-\log(1 - \hat x_k)$$，$$\hat x_k$$ 越接近 0 损失越小。输出本身是连续的概率，需要二值结果时再取阈值（例如大于 0.5 记为 1）。

**2. 连续输入：平方误差（MSE）。** 解码器最后一层不加激活（线性输出）：

<span id="eq-6"></span>

$$
\ell(x, \hat x) = \frac{1}{2}\sum_k (\hat x_k - x_k)^2. \tag{6}
$$

**两种损失都是负对数似然。** 把 Decoder 的输出 $$\hat x = g_\theta(z)$$ 看成一个分布 $$p_\theta(x \mid z)$$ 的参数，并假设给定 $$z$$ 后各个像素互相独立：

$$
p_\theta(x \mid z) = \prod_k p_\theta(x_k \mid z).
$$

二值像素用伯努利分布，$$p_\theta(x_k \mid z) = \hat x_k^{\,x_k}(1 - \hat x_k)^{1 - x_k}$$（$$x_k = 1$$ 时是 $$\hat x_k$$，$$x_k = 0$$ 时是 $$1 - \hat x_k$$）。取负对数：

$$
-\log p_\theta(x \mid z) = -\sum_k \Big[x_k \log \hat x_k + (1 - x_k) \log (1 - \hat x_k)\Big],
$$

正是[式 (5)](#eq-5)。连续像素用方差固定为 $$\sigma^2$$ 的高斯分布，$$p_\theta(x_k \mid z) = \mathcal{N}(x_k; \hat x_k, \sigma^2)$$。设一共 $$d$$ 个像素，取负对数：

$$
-\log p_\theta(x \mid z) = \frac{1}{2\sigma^2} \sum_k (x_k - \hat x_k)^2 + \frac{d}{2} \log (2\pi\sigma^2).
$$

第二项和网络参数无关；$$\sigma = 1$$ 时第一项就是[式 (6)](#eq-6)。对普通 AutoEncoder 来说 $$\sigma$$ 取多少无所谓，它只把损失整体放缩，相当于换了学习率。但在 VAE 里，重建项旁边还有一个 KL 项，$$\sigma$$ 决定了两项之间的比例，取错会让结果完全不同，见 [VAE 与 VQ-VAE 第 4.2 节](/deep-learning/generative-models-1-vae/#42-vae-损失的计算)。

和[第 3.2 节](#32-三色纯色图的例子独立像素与链式法则)对照：“给定 $$z$$ 后像素独立”就是那里的“每个像素独立”模型，只是每个像素的分布参数由 $$z$$ 决定。像素之间的关系（例如 4 个像素同色）全部要靠 $$z$$ 来传递。第 4 节的自回归模型是另一条路：不引入 $$z$$，直接用链式法则写出像素之间的依赖。

### 5.3 和 PCA 的关系

**PCA**（主成分分析，完整推导与代码实现见[数学基础第 12.5 节](/deep-learning/math-foundation/#125-主成分分析pca)）把数据投影到方差最大的 $$k$$ 个方向上，是最经典的线性降维方法。可以证明：如果 AutoEncoder 的编码器和解码器**都是线性的**、损失用 MSE，那么它的最优解张成的子空间就是 PCA 的前 $$k$$ 个主成分 [[6]](#ref-6)（数值验证见[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)）。

**推导。** 设数据已经减去均值，排成 $$N \times d$$ 的矩阵 $$X$$（每行一个样本）。线性的 Encoder 和 Decoder 是 $$z = W_e x$$、$$\hat x = W_d z$$，其中 $$W_e$$ 是 $$k \times d$$，$$W_d$$ 是 $$d \times k$$。整个数据集的重建是 $$\hat X = X W_e^\top W_d^\top$$，MSE 损失是 $$\lVert X - \hat X \rVert_F^2$$（$$\lVert \cdot \rVert_F$$ 是所有元素平方和再开方）。

1. $$\hat X$$ 是 $$X W_e^\top$$（$$N \times k$$）乘 $$W_d^\top$$（$$k \times d$$），所以秩不超过 $$k$$。
2. 由 Eckart–Young 定理（见[数学基础第 12.4 节](/deep-learning/math-foundation/#124-svd-与低秩近似)），在所有秩不超过 $$k$$ 的矩阵里，离 $$X$$ 最近的是截断 SVD（singular value decomposition）：设 $$X = U S V^\top$$，$$V_k$$ 是 $$V$$ 的前 $$k$$ 列（也就是前 $$k$$ 个主成分方向），则最优的近似是 $$X V_k V_k^\top$$，误差是被丢掉的奇异值的平方和 $$\sum_{j > k} s_j^2$$。
3. 这个最优值可以取到：令 $$W_e = V_k^\top$$、$$W_d = V_k$$，就有 $$\hat X = X V_k V_k^\top$$。这正是 PCA：投影到前 $$k$$ 个主成分，再映射回原空间。
4. 反过来，任何最优解都满足 $$\hat X = X V_k V_k^\top$$（假设 $$s_k > s_{k+1}$$，最优近似唯一）。$$\hat X$$ 的每一行都是 $$W_d$$ 各列的线性组合，而 $$X V_k V_k^\top$$ 的行恰好铺满前 $$k$$ 个主成分张成的 $$k$$ 维子空间，所以 $$W_d$$ 的 $$k$$ 列张成的也正是这个子空间。

最优解并不唯一：对任意可逆的 $$k \times k$$ 矩阵 $$A$$，把 $$W_e$$ 换成 $$A W_e$$、$$W_d$$ 换成 $$W_d A^{-1}$$，重建结果不变。所以线性 AutoEncoder 学到的是**和 PCA 相同的子空间**，但 latent 的每一维不一定正好是某个主成分，也不一定互相正交。

加入非线性激活之后，AutoEncoder 可以学到弯曲的低维结构，在同样的维度下重建得更好：

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/autoencoder-vs-pca-mnist.png" alt="MNIST 上 30 维深度 AutoEncoder、logistic PCA 和 PCA 的重建对比">
<figcaption>MNIST 上的重建对比。从上到下依次是真实图像、30 维深度 AutoEncoder、30 维 logistic PCA、30 维 PCA 的重建：同样压缩到 30 维，深度 AutoEncoder 的重建清晰得多。图源：[7]。</figcaption>
</figure>

AutoEncoder 早期的另一个常见用途是**预训练**：先用大量无标签数据训练 AutoEncoder，然后丢掉 Decoder，把 Encoder 输出的 latent 接一个分类器，用少量有标签数据微调 [[1]](#ref-1)。

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/encoder-pretraining.png" alt="用训练好的 Encoder 初始化有监督模型">
<figcaption>训练好的 Encoder 把输入 x 映射成特征 z，再接一个分类器预测标签，在下游任务上和分类器一起微调。图源：CS231n [1]。</figcaption>
</figure>

### 5.4 为什么普通 AutoEncoder 不能直接生成

AutoEncoder 可以很好地重建输入，包括训练集之外的输入。但要**生成**新数据，需要在没有输入的情况下直接取一个 latent $$z$$ 送进 Decoder。问题在于：

- 训练只要求“编码再解码能还原”，没有约束 latent 空间的形状。训练数据的 latent 可能挤在空间中几个很小的区域里，区域之间有大片空白；
- 我们不知道 latent 服从什么分布，没法从中采样。随便取一个 $$z$$，它很可能落在空白区域，Decoder 从没见过这样的输入，解码出来往往不是一张合理的图。

换句话说，AutoEncoder 只学了 Decoder（相当于 $$p(x \mid z)$$），没有学 latent 的分布 $$p(z)$$，所以写不出 $$p(x)$$，也没法采样。

#### 5.4.1 代码：在 2×2 三色图上看 latent 的空白

还是[第 4.1 节](#41-链式法则把联合分布拆成条件分布)的数据：5000 张 2×2 纯色图，颜色从红、绿、蓝里等概率选一种。这次把 12 个数除以 255 当成连续值，用 MSE 训练一个 12 → 2 → 12 的 AutoEncoder，再看看随便取一个 $$z$$ 能解码出什么。完整脚本是 `code/pixelcnn/ae_2x2.py`，CPU 约 2 秒。

```python
import torch
import torch.nn as nn

palette = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255]]).float() / 255   # 红、绿、蓝


def make_data(n=5000):
    """和 4.1 相同的图，缩放到 [0, 1]：[n, 12]，4 个像素同色。"""
    colour = torch.randint(0, len(palette), (n,))
    return palette[colour].repeat(1, 4)


class AutoEncoder(nn.Module):
    """12 -> 2 -> 12，最后一层 sigmoid 把输出限制在 (0, 1)。"""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 2))
        self.dec = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 12), nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.enc(x))


def train(model, x, steps=1001, batch_size=256, lr=3e-3):
    """只要求“编码再解码能还原”，即式 (6)。"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        batch = x[torch.randint(0, len(x), (batch_size,))]
        loss = 0.5 * ((model(batch) - batch) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"step {step:4d}  recon loss {loss.item():.5f}")


def is_valid(img, tol=0.1):
    """4 个像素都离同一种颜色足够近（每个通道差小于 0.1，约 25 / 255），才算一张“合理”的图。"""
    px = img.view(-1, 4, 1, 3)
    close = ((px - palette).abs().amax(-1) < tol).all(1)          # [B, 3 种颜色]
    return close.any(-1)


@torch.no_grad()
def inspect_latent(model, x):
    # 3 种图各自的 latent。训练集里只有 3 种不同的图，所以 5000 个 latent 只占 3 个点。
    codes = model.enc(palette.repeat(1, 4))
    for name, z in zip(["red", "green", "blue"], codes):
        print(f"z({name:6s}) = ({z[0]:6.2f}, {z[1]:6.2f})")
    print(f"distinct training codes: {torch.unique(model.enc(x).round(decimals=4), dim=0).shape[0]}")

    # 不知道 latent 的分布，只能猜一个：从标准高斯采样，或者在 3 个点围成的矩形里均匀采样。
    z_prior = torch.randn(10000, 2)
    lo, hi = codes.min(0).values, codes.max(0).values
    z_box = lo + (hi - lo) * torch.rand(10000, 2)
    print(f"valid images, z ~ N(0, I):         {is_valid(model.dec(z_prior)).float().mean():.1%}")
    print(f"valid images, z uniform in the box: {is_valid(model.dec(z_box)).float().mean():.1%}")

    # 红和蓝两个 latent 的中点：落在两点之间的空白处。
    mid = model.dec((codes[0] + codes[2])[None] / 2).view(4, 3) * 255
    print("decode midpoint of red and blue:", mid.round().int().tolist())


def main():
    torch.manual_seed(0)
    x = make_data()
    model = AutoEncoder()
    train(model, x)
    inspect_latent(model, x)


if __name__ == "__main__":
    main()
```

运行结果：

```text
step    0  recon loss 1.51665
step  250  recon loss 0.00004
step  500  recon loss 0.00002
step  750  recon loss 0.00001
step 1000  recon loss 0.00001
z(red   ) = ( -1.32,   5.09)
z(green ) = ( -4.72,  -0.67)
z(blue  ) = (  1.99,  -3.31)
distinct training codes: 3
valid images, z ~ N(0, I):         16.3%
valid images, z uniform in the box: 54.2%
decode midpoint of red and blue: [[169, 59, 26], [185, 55, 27], [190, 45, 32], [173, 49, 38]]
```

结果正好对应上面两个问题：

- **重建是完美的。** 重建损失降到 $$10^{-5}$$，3 种图都能原样还原。只看重建，这个 AutoEncoder 没有任何问题。
- **latent 只占 3 个点，位置也是任意的。** 5000 张训练图的 latent 只有 3 个不同的值，散在离原点好几个单位远的地方（红色在 $$(-1.32, 5.09)$$）；换一个随机种子，3 个点又会落到别处。平面上其余的地方，Decoder 从来没有被训练过。
- **随便取 $$z$$ 多半解码不出合理的图。** 从 $$\mathcal N(0, I)$$ 采样，只有 16.3% 解码成 3 种纯色图之一；即使知道 3 个点的范围、在它们围成的矩形里均匀采样，也只有一半左右（54.2%）。红和蓝中点解码出的是一张偏橙褐色的图，既不是红也不是蓝，4 个像素还各不相同，数据里根本没有这样的图。

对比[第 4.1 节](#41-链式法则把联合分布拆成条件分布)：同样的数据，自回归模型采出的 8 张图全部是纯色图，因为它学的就是 $$p(x)$$ 本身。AutoEncoder 学会了压缩和还原，却没有学到“该从哪里取 $$z$$”。

**VAE** 的做法是给 latent 加上约束：让编码出来的 latent 分布接近一个已知的先验（标准高斯 $$\mathcal{N}(0, I)$$），这样生成时直接从标准高斯中采样 $$z$$ 再解码即可。为了做到这一点，VAE 把 Encoder 的输出改成一个分布，训练目标变成 ELBO。详见下一篇 [VAE 与 VQ-VAE](/deep-learning/generative-models-1-vae/)，其中[第 1 节](/deep-learning/generative-models-1-vae/#1-背景latent-空间的空白)用例子展示了普通 AutoEncoder latent 空间的问题。

### 5.5 AutoEncoder 的变体和后续用途

AutoEncoder 本身不能生成，但“编码再解码”的结构和“从损坏的输入还原”的训练方式，在后面的生成模型里反复出现。

**1. 去噪 AutoEncoder（denoising AutoEncoder，DAE）** [[10]](#ref-10)。输入不再是原图，而是加了噪声的 $$\tilde x = x + \sigma \epsilon$$（$$\epsilon \sim \mathcal N(0, I)$$），目标仍然是干净的 $$x$$：

<span id="eq-7"></span>

$$
\min_r \; \mathbb{E}_{x \sim p_{\text{data}}, \, \epsilon} \Big[\big\lVert r(\tilde x) - x \big\rVert^2\Big]. \tag{7}
$$

这里 $$r$$ 是整个“编码再解码”的网络。即使 latent 不比输入小，网络也不能学成恒等映射，因为输入和目标不一样。它和生成模型的联系可以直接推出来：

(1) MSE 的最优解是条件期望（[数学基础第 4.3 节](/deep-learning/math-foundation/#43-条件期望)）：$$r^*(\tilde x) = \mathbb{E}[x \mid \tilde x]$$，即“看到这张带噪的图，干净的图平均是什么样”。

(2) 由 Tweedie 公式（[数学基础第 10.4 节](/deep-learning/math-foundation/#104-tweedie-公式预测噪声等价于估计-score)），$$\mathbb{E}[x \mid \tilde x] = \tilde x + \sigma^2 \nabla_{\tilde x} \log p_\sigma(\tilde x)$$，其中 $$p_\sigma$$ 是加噪后数据的分布。

(3) 所以 $$\big(r^*(\tilde x) - \tilde x\big) / \sigma^2 = \nabla_{\tilde x} \log p_\sigma(\tilde x)$$：训练好的去噪 AutoEncoder 指向的方向，就是加噪数据分布的 score（对数密度的梯度）[[11]](#ref-11)。

score 知道“往哪个方向走概率变大”，有了它就能用 Langevin 采样从噪声一步步走到数据。这就是去噪 score matching（[Score SDE 第 3.2 节](/deep-learning/score-sde/#32-去噪-score-matching)），DDPM 预测噪声的训练目标也是同一件事（[扩散模型原理](/deep-learning/diffusion-study/)）。可以说，扩散模型就是在许多个噪声级别上训练的去噪 AutoEncoder。

**2. 换一种损坏方式：遮住再还原。** 不加噪声，而是遮住输入的一部分再还原，就是 MAE（masked AutoEncoder）：把图像切成 patch，遮住 75% 再重建，用来做自监督预训练，见 [ViT 与 CLIP 第 6.2 节](/deep-learning/vit-clip/#62-mae遮住大部分-patch-再重建)。BERT（bidirectional encoder representations from Transformers）遮住一部分 token 再预测，也是同样的思路。

**3. 当压缩器用。** 在 latent 上做生成，比在像素上便宜得多。Stable Diffusion 先训练一个 AutoEncoder，把 512×512×3 的图压成 64×64×4 的 latent，再在 latent 里训练扩散模型；为了让 latent 不要太“散”，这个 AutoEncoder 加了一个很弱的 KL 项或者向量量化，见 [Latent Diffusion 第 5 节](/deep-learning/latent-diffusion/#5-第一阶段感知压缩的自编码器)。[VQ-VAE](/deep-learning/generative-models-1-vae/#7-vq-vae离散的-latent) 把 latent 变成离散 token，再用一个自回归模型学 token 的分布，正好把第 4 节和第 5 节结合在一起。

这些做法有一个共同点：AutoEncoder 负责压缩和还原，另一个模型负责学 latent 或噪声的分布。VAE 则把两件事放进同一个模型、同一个训练目标里，见下一篇。

## 6. 本站的生成模型文章

| 文章 | 类别 | 讲什么 |
|---|---|---|
| [VAE 与 VQ-VAE](/deep-learning/generative-models-1-vae/) | 显式密度（近似） | ELBO 推导、重参数化、代码和实验；离散 latent 的 VQ-VAE 和它的自回归先验 |
| [GAN](/deep-learning/generative-models-2-gan/) | 隐式密度 | 价值函数、最优判别器和 JS 散度（Jensen–Shannon divergence）、DCGAN（deep convolutional GAN）、WGAN-GP（Wasserstein GAN with gradient penalty）、StyleGAN、VQGAN |
| [扩散模型原理](/deep-learning/diffusion-study/) | 显式密度（近似） | DDPM 的前向加噪、反向去噪和 ELBO 推导 |
| [DDPM 从零实现](/deep-learning/ddpm-from-scratch/) | 显式密度（近似） | 噪声调度、U-Net、训练和采样、CFG（classifier-free guidance）的完整代码 |
| [Flow Matching 与 Rectified Flow](/deep-learning/flow-matching/) | 学习向量场 | 回归速度场、直线路径、Reflow |
| [Score-based 生成模型与 SDE](/deep-learning/score-sde/) | 学习向量场 | score、Langevin 采样、SDE 和概率流 ODE |
| [LLM 基础](/deep-learning/llm-basics/) | 自回归 | 文本上的自回归模型：分词、decoder-only Transformer、解码策略 |

## 7. 总结

| 概念 | 公式 / 做法 | 本文的结论 |
|---|---|---|
| 训练目标 | 最大似然 [式 (1)](#eq-1)，等价于最小化 $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ [式 (2)](#eq-2) | 显式密度模型都在优化它或它的下界 |
| 分类 | 显式精确 / 显式近似 / 隐式 / 学习向量场 | 各类在“似然能不能算”和“采样快不快”之间取舍 |
| 自回归 | 链式法则 [式 (3)](#eq-3)，每一项是一个分类问题，loss 是交叉熵之和 | 2×2 三色图上 NLL 从独立像素的 4.394 降到约 1.10（下限 1.099）；似然精确；训练并行（masked convolution），生成串行 |
| PixelCNN | 第一层 mask A，之后 mask B | 二值 FashionMNIST 上 NLL 从 383.1 降到 111.4 nats / 图；有盲区 |
| AutoEncoder | Encoder + Decoder，BCE 或 MSE 重建 [式 (5)](#eq-5)、[式 (6)](#eq-6) | 线性时等价于 PCA；2×2 例子上 latent 只占 3 个点，随机 $$z$$ 只有 16.3% 解码成合理的图，引出 VAE |
| 去噪 AutoEncoder | 从 $$x + \sigma\epsilon$$ 还原 $$x$$ [式 (7)](#eq-7) | 最优解减去输入就是 score 乘 $$\sigma^2$$，通向扩散模型 |

## 8. 自检

1. 一张 2×2 的 RGB 图对应多少种可能的取值？“这张图的概率是 $$10^{-6}$$”是什么意思？为什么从 $$p_{\text{data}}$$ 采样就相当于生成像样的图？
2. 为什么最大化训练数据的对数似然等价于最小化 $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$？
3. 背景里 2×2 三色图的例子，独立像素模型的 NLL 为什么不能低于 4.394？自回归模型的 NLL 为什么不能低于 1.099？
4. 链式法则 [式 (3)](#eq-3) 有没有做任何近似？自回归模型的“近似”发生在哪里？
5. 显式密度、隐式密度、学习向量场三类模型各举一个例子，说明它们怎样训练、能不能算 $$p(x)$$。
6. PixelCNN 的第一层如果也用 mask B，训练和采样会出现什么现象？
7. PixelCNN 为什么能并行训练，却不能并行生成？
8. 什么是盲区？Gated PixelCNN 怎样解决它？
9. BCE 和 MSE 两种重建损失分别对应什么样的概率假设？
10. 普通 AutoEncoder 为什么不能直接用来生成？VAE 改了什么？
11. 线性 AutoEncoder 的最优解和 PCA 是什么关系？它学到的 latent 每一维一定是主成分吗？
12. 去噪 AutoEncoder 的最优解是什么？它和 score、扩散模型有什么关系？

<details markdown="1">
<summary>参考答案</summary>

1. $$256^{12} = 2^{96} \approx 7.9 \times 10^{28}$$ 种，每张图是 12 个 0–255 整数组成的一个点。概率 $$10^{-6}$$ 的意思是：从产生图片的过程里反复随机取图，平均一百万次里恰好取到这 12 个数一次，它衡量这张图有多常见。真实图片的概率集中在极少数像样的图上，噪点图的概率几乎为 0，所以按 $$p_{\text{data}}$$ 采样得到的几乎都是像样的图。
2. $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta) = \mathbb{E}_{p_{\text{data}}}[\log p_{\text{data}}] - \mathbb{E}_{p_{\text{data}}}[\log p_\theta]$$，第一项和 $$\theta$$ 无关，所以最小化 KL 就是最大化 $$\mathbb{E}_{p_{\text{data}}}[\log p_\theta]$$；训练数据的平均对数似然是它的蒙特卡洛估计。
3. 独立模型里每个像素取每种颜色的最优概率都是 1/3（数据里每个像素的颜色比例），所以每张纯色图的概率只能是 $$(1/3)^4 = 1/81$$，NLL 是 $$\ln 81 = 4.394$$。NLL 的下限是数据分布自己的熵（KL 为 0 时取到），这里是 $$\ln 3 = 1.099$$；自回归模型恰好能表示数据分布，所以取到这个下限。
4. 没有，任何分布都可以精确地这样分解。近似在于用一个参数有限的网络表示每个条件分布 $$p(x_i \mid x_{<i})$$，以及 PixelCNN 的感受野有限、有盲区，实际只用到了一部分 $$x_{<i}$$。
5. 显式：PixelCNN（精确最大似然，能算 $$p(x)$$）、VAE（最大化 ELBO，只能算下界）。隐式：GAN（对抗训练，不能算 $$p(x)$$）。学习向量场：Flow Matching（回归速度场，可以借助 ODE 算似然，但很贵）。
6. 第一层能看到当前像素，网络可以把输入直接复制到输出，训练损失很快接近 0；但采样时当前像素还没生成（是 0），模型从没学过真正的预测，采出来是噪声。
7. 训练时整张图已知，一次前向就能同时算出所有位置的条件概率；生成时第 $$i$$ 个像素要以前面已经采出的像素为输入，必须一个一个来，28×28 的图要 784 次前向。
8. 叠加多层 3×3 的 mask B 卷积后，当前像素右上方有一块三角形区域永远进不了感受野。Gated PixelCNN 把卷积拆成竖直和水平两个分支：竖直分支看上面所有行，水平分支看当前行左边，合起来没有盲区。
9. BCE 对应每个像素服从以 $$\hat x_k$$ 为参数的伯努利分布；MSE 对应每个像素服从以 $$\hat x_k$$ 为均值、方差固定的高斯分布。两者都是负对数似然。
10. 它只学了从 latent 到数据的映射，没有学 latent 的分布：训练数据的 latent 可能挤在几个小区域里，随便取一个 latent 很可能落在 Decoder 没见过的地方。VAE 让 Encoder 输出一个分布，并用 KL 项把它拉向标准高斯，生成时从标准高斯采样即可。
11. 最优的重建是截断 SVD $$X V_k V_k^\top$$，所以 Decoder 的列张成的就是前 $$k$$ 个主成分的子空间，误差和 PCA 相同。但 latent 不一定是主成分本身：对任意可逆矩阵 $$A$$，$$(A W_e, W_d A^{-1})$$ 的重建完全一样，latent 只确定到一个可逆线性变换。
12. MSE 的最优解是条件期望 $$\mathbb{E}[x \mid \tilde x]$$；由 Tweedie 公式它等于 $$\tilde x + \sigma^2 \nabla \log p_\sigma(\tilde x)$$，所以 $$(r^*(\tilde x) - \tilde x) / \sigma^2$$ 就是加噪数据分布的 score。在多个噪声级别上训练去噪网络、再用 score 一步步去噪，就是去噪 score matching 和扩散模型。

</details>

## 9. 要点回顾

- 一张图片是一组离散的数（2×2 RGB 图是 12 个 0–255 的整数），$$p(x)$$ 给每一组数一个概率，表示这张图有多常见；生成就是从这个分布中采样。
- 生成模型学一个分布 $$p_\theta$$ 去逼近数据分布 $$p_{\text{data}}$$。最大似然 [式 (1)](#eq-1) 等价于最小化 $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ [式 (2)](#eq-2)。
- 按“能否写出 $$p(x)$$”分类：显式精确（自回归、Normalizing Flow）、显式近似（VAE、DDPM，优化 ELBO）、隐式（GAN）、学习向量场（Score SDE、Flow Matching）。不同类别在“似然能否算”和“采样快不快”之间做取舍。
- 自回归模型用链式法则 [式 (3)](#eq-3) 精确分解 $$p(x)$$，每一项是一个分类问题，一张图的 loss 是所有位置交叉熵之和。MLP、RNN、masked convolution 只是“第 $$i$$ 个输出只看 $$x_{<i}$$”的三种实现。PixelCNN 用 masked convolution（第一层 mask A，之后 mask B）做到并行训练，但生成仍然要逐像素串行。
- AutoEncoder 由 Encoder 和 Decoder 组成，用 BCE 或 MSE 重建输入，两者分别是伯努利和高斯假设下的负对数似然；线性 AutoEncoder 的最优解就是 PCA 的子空间。它不约束 latent 的分布，所以不能直接采样生成：2×2 例子上训练数据的 latent 只占 3 个点，随机取 $$z$$ 多半解码不出合理的图。VAE 正是为了解决这一点。
- 去噪 AutoEncoder 从加噪的输入还原原图，最优解给出加噪数据分布的 score；在多个噪声级别上做这件事，就是扩散模型。AutoEncoder 也常用作压缩器，让扩散模型或自回归模型在 latent 上工作。
