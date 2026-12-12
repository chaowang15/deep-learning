---
date: 2026-11-04 21:50:00 -0800
updated: 2026-12-12 12:30:00 -0800
tags: [Math]
keywords: >-
  probability, Bayes rule, conditional expectation, Monte Carlo, importance sampling, self-normalized importance sampling, Gaussian distribution, reparameterization, conditional Gaussian, Schur complement, change of variables, Jacobian, entropy, cross entropy, KL divergence, maximum likelihood, Jensen inequality, ELBO, score function, Langevin dynamics, Tweedie formula, ODE, Euler method, trace, SVD, low rank, PCA, principal component analysis.
summary: >-
  后续 VAE、GAN、扩散模型、Flow Matching、Transformer 各篇用到的数学，集中在这一篇：概率与贝叶斯、期望方差与条件期望、蒙特卡洛估计与重要性采样、高斯分布的各种性质（含联合高斯的条件分布）、变量替换、熵与 KL 散度、最大似然、Jensen 不等式与 ELBO、score 函数与 Tweedie 公式、ODE 与 Euler 法、迹、低秩分解与 PCA。每条结论都附有可以运行的数值验证，并标出它在哪一篇里用到。
layout: note
title: "深度学习中的数学基础"
description: "The math behind the generative-model posts: probability, expectation, Monte Carlo and importance sampling, Gaussians (including conditionals of jointly Gaussian variables), change of variables, KL divergence, maximum likelihood, ELBO, score functions, Tweedie's formula, ODE solvers, linear algebra and PCA, each with a numerical check."
---

# 深度学习中的数学基础

本文整理后续各篇反复用到的数学工具。每一节先说明这个工具是什么、用来解决什么问题，再给出定义、结论和推导，最后用几行 PyTorch 做数值验证。重要的公式带有编号，正文和其他文章可以直接跳转引用。神经网络本身的基础知识（激活函数、损失函数、优化器、卷积、归一化等）放在 [神经网络基础](/deep-learning/nn-basics/) 一篇。

## 参考资料

本文的概率和信息论部分主要参考 Goodfellow 等人的教材 [1] 第 3 章和 Bishop 的教材 [2] 第 1、2 章，矩阵公式参考 [3]，score 函数与 Langevin 采样参考 [4][5]，Tweedie 公式参考 [6]。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 概率与信息论入门**：Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 3: Probability and Information Theory. MIT Press, 2016. [deeplearningbook.org](https://www.deeplearningbook.org/contents/prob.html)。随机变量、期望、常见分布、熵与 KL 散度，篇幅短，适合先读。
- <a id="ref-2"></a>**[2] 高斯分布与贝叶斯推断**：Bishop. *Pattern Recognition and Machine Learning*, Chapter 1–2. Springer, 2006. 高斯分布的条件、边缘、配方（completing the square）推导最完整的参考。
- <a id="ref-3"></a>**[3] 矩阵公式速查**：Petersen, Pedersen. *The Matrix Cookbook*. 2012. [math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf)。迹、行列式、二次型期望、高斯 KL 等公式都可以在这里查到。
- <a id="ref-4"></a>**[4] Score 函数和 Langevin 采样**：Song. *Generative Modeling by Estimating Gradients of the Data Distribution*. 博客，2021. [yang-song.net/blog/2021/score](https://yang-song.net/blog/2021/score/)。从 score 讲到 score-based 扩散模型，配图直观。
- <a id="ref-5"></a>**[5] Score matching 原论文**：Hyvärinen. *Estimation of Non-Normalized Statistical Models by Score Matching*. JMLR, 2005. 说明为什么不知道归一化常数也能学 score。
- <a id="ref-6"></a>**[6] Tweedie 公式**：Efron. *Tweedie's Formula and Selection Bias*. JASA, 2011. [第 10.4 节](#104-tweedie-公式预测噪声等价于估计-score)“预测噪声等价于估计 score”的出处。
- <a id="ref-7"></a>**[7] KL 散度的直观解释**：Count Bayesie. *Kullback-Leibler Divergence Explained*. 2017. [countbayesie.com](https://www.countbayesie.com/blog/2017/5/9/kullback-leibler-divergence-explained)。用一个具体例子解释“用 q 近似 p 损失多少信息”。
- <a id="ref-8"></a>**[8] 两个高斯之间的 KL**：*KL divergence between two univariate Gaussians*. Cross Validated. [stats.stackexchange.com/questions/7440](https://stats.stackexchange.com/questions/7440/kl-divergence-between-two-univariate-gaussians)。[第 7.2.3 节](#723-两个高斯之间的-kl)一维情形的推导参考了这里的回答。

## 0. 全文路线

| 节 | 内容 | 要点 | 主要用在 |
|---|---|---|---|
| [1. 背景](#1-背景) | 生成模型需要哪几类数学 | 四类问题对应四组工具 | 全文 |
| [3. 概率基础](#3-概率基础) | 概率密度、联合 / 边缘 / 条件分布、贝叶斯、似然、马尔可夫链 | 带 latent（隐变量）的模型，难点都来自边缘化积分 | [VAE 第 4.1 节的推导](/deep-learning/generative-models-1-vae/#41-vae-的推导以及证据下界-elbo)、[扩散原理第 4.3 节的后验](/deep-learning/diffusion-study/#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差) |
| [4. 期望与方差](#4-期望方差与协方差) | 线性性、方差可加的条件、条件期望、蒙特卡洛、重要性采样 | MSE（mean squared error）的最优解是条件期望；换一个分布采样要乘权重 $$p/q$$ | 所有损失函数都是期望；[Flow Matching 第 4.2 节](/deep-learning/flow-matching/#42-边缘速度场条件速度的条件期望)；[GRPO 第 4.1 节的重要性比率](/deep-learning/grpo/#41-重要性比率和裁剪) |
| [5. 高斯分布](#5-高斯分布) | 重参数化、独立相加、配方、高维球壳、联合高斯的条件分布 | 线性变换、相加、相乘、取条件后仍是高斯 | [DDPM 第 5 节的前向加噪](/deep-learning/ddpm-from-scratch/#5-前向加噪forward-process)、[扩散原理第 4.3 节的后验](/deep-learning/diffusion-study/#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差)、[Flow Matching 第 7.1 节的闭式速度场](/deep-learning/flow-matching/#71-最小版本一维高斯) |
| [6. 变量替换](#6-变量替换与-jacobian) | Jacobian 行列式 | 密度要除以体积放大的倍数 | Normalizing Flow、[Flow Matching 第 3.2 节的连续性方程](/deep-learning/flow-matching/#32-连续性方程) |
| [7. 信息论](#7-信息论熵交叉熵与-kl-散度) | 熵、交叉熵、KL（Kullback–Leibler）、前向与反向 KL、JS 散度（Jensen–Shannon divergence） | KL 非负、不对称；前向覆盖，反向锁峰 | [VAE 第 4.2 节的 KL 项](/deep-learning/generative-models-1-vae/#42-vae-损失的计算)、[GAN 第 3.4 节的 JS 散度](/deep-learning/generative-models-2-gan/#34-全局最优生成器的目标是-js-散度)、[实时视频扩散的 DMD](/deep-learning/fast-video-diffusion/) |
| [8. 最大似然](#8-最大似然估计) | MLE（maximum likelihood estimation）的定义；经验分布和大数定律怎样把它连到前向 KL；MSE、交叉熵的来历 | 常用损失都是负对数似然 | 几乎所有训练目标 |
| [9. Jensen 与 ELBO](#9-jensen-不等式与-elbo) | latent 变量模型的下界 | 对数似然 = ELBO（evidence lower bound） + KL | [VAE 第 4.1 节](/deep-learning/generative-models-1-vae/#41-vae-的推导以及证据下界-elbo)、[扩散原理第 4.2 节](/deep-learning/diffusion-study/#42-证据下界-elbo) |
| [10. Score 函数](#10-score-函数) | score、Langevin 采样、Tweedie 公式 | 预测噪声等价于估计 score | 扩散模型的 score 视角、DMD（distribution matching distillation） |
| [11. ODE 数值解](#11-ode-与数值解法) | Euler、Heun、SDE（stochastic differential equation） | 1 阶和 2 阶方法的误差差别 | [DDIM 第 4.2 节](/deep-learning/ddim/#42-确定性-ddim-是一个-ode-的-euler-法)、[Flow Matching 第 7.3 节](/deep-learning/flow-matching/#73-采样eulerheun-和-cfg) 的采样器 |
| [12. 线性代数](#12-线性代数) | 点积与余弦、迹、二次型期望、SVD（singular value decomposition）与低秩、主成分分析（principal component analysis，PCA），最后是全文的代码检查 | 迹的循环置换；最优低秩近似；线性降维与最大方差 | [Transformer](/deep-learning/transformer-study/) 注意力、[CLIP 第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)、[LoRA 第 3.3 节](/deep-learning/lora/#33-低秩假设)、[AutoEncoder 与 PCA](/deep-learning/generative-models/#53-和-pca-的关系) |
| [13](#13-总结)–[15](#15-要点回顾) | 总结、自检、要点回顾 | | |

### 前置知识

- **微积分**：求导、积分、链式法则、分部积分。
- **线性代数**：矩阵乘法、转置、逆、行列式。
- **PyTorch 张量运算**：本文的数值验证都用 PyTorch 写成。神经网络本身（损失函数、反向传播、优化器、卷积、归一化）见 [神经网络基础](/deep-learning/nn-basics/)。

## 1. 背景

### 1.1 生成模型需要哪几类数学

生成模型手里只有一堆样本 $$x_1, \dots, x_n$$，它们来自一个未知的数据分布 $$p_{\text{data}}(x)$$。模型要学一个分布 $$p_\theta(x)$$ 去接近 $$p_{\text{data}}$$，再从 $$p_\theta$$ 中采样得到新数据。这句话包含四个问题，分别对应本文的四组工具：

1. **怎样描述分布、怎样由观测推断未知量**：概率、贝叶斯公式、期望、高斯分布和变量替换（第 3–6 节）。
2. **怎样衡量两个分布差多少**：熵、KL 散度和 JS 散度（第 7 节）。
3. **怎样把“差得少”变成可以优化的损失**：最大似然、Jensen 不等式和 ELBO（第 8、9 节）。
4. **训练好之后怎样采样**：score 函数、Langevin 采样和 ODE（ordinary differential equation）数值解法（第 10、11 节）。

线性代数（第 12 节）贯穿其中，主要用在张量形状、迹和低秩分解上。

<figure>
<svg viewBox="0 0 760 170" width="100%" role="img" aria-label="生成模型的四个问题和对应的数学工具" style="max-width:760px;font-size:13px">
  <defs><marker id="mf-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="10" y="40" width="160" height="90" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="90" y="68" text-anchor="middle">描述分布</text>
  <text x="90" y="92" text-anchor="middle" font-size="11">概率、贝叶斯、期望</text>
  <text x="90" y="110" text-anchor="middle" font-size="11">高斯、变量替换</text>
  <rect x="200" y="40" width="160" height="90" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="280" y="68" text-anchor="middle">衡量差距</text>
  <text x="280" y="92" text-anchor="middle" font-size="11">熵、KL、JS</text>
  <text x="280" y="110" text-anchor="middle" font-size="11">KL(p_data ‖ p_θ)</text>
  <rect x="390" y="40" width="160" height="90" rx="10" fill="#fff4ec" stroke="#e0662b"/>
  <text x="470" y="68" text-anchor="middle">训练目标</text>
  <text x="470" y="92" text-anchor="middle" font-size="11">最大似然、MSE、CE</text>
  <text x="470" y="110" text-anchor="middle" font-size="11">Jensen、ELBO</text>
  <rect x="580" y="40" width="170" height="90" rx="10" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="665" y="68" text-anchor="middle">采样</text>
  <text x="665" y="92" text-anchor="middle" font-size="11">score、Langevin</text>
  <text x="665" y="110" text-anchor="middle" font-size="11">ODE：Euler、Heun</text>
  <line x1="170" y1="85" x2="198" y2="85" stroke="#475467" marker-end="url(#mf-ar)"/>
  <line x1="360" y1="85" x2="388" y2="85" stroke="#475467" marker-end="url(#mf-ar)"/>
  <line x1="550" y1="85" x2="578" y2="85" stroke="#475467" marker-end="url(#mf-ar)"/>
  <text x="380" y="22" text-anchor="middle">样本 x₁, …, xₙ ~ p_data　→　学 p_θ ≈ p_data　→　从 p_θ 采样</text>
  <text x="380" y="158" text-anchor="middle" font-size="11">线性代数（形状、迹、二次型、SVD）贯穿全部四步</text>
</svg>
<figcaption>生成模型的四个问题和本文对应的工具。从左到右依次是第 3–6 节、第 7 节、第 8–9 节、第 10–11 节。</figcaption>
</figure>

本文是参考型文章，不必从头读到尾：遇到不熟的工具，先在[第 0 节](#0-全文路线)的路线表里找到对应小节，再按需查阅；符号见[第 2 节](#2-符号约定)。上面四类问题分别对应第 3–6 节、第 7 节、第 8–9 节、第 10–11 节，其余各节按这个顺序展开。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$x, z$$ | 随机变量或它的取值；$$z$$ 通常表示 latent。粗体省略，向量和标量从上下文区分 | `x`、`z` | 标量，或 `[N]`、`[N, d]`（$$N$$ 个样本） |
| $$d$$ | 向量维度 | `d` | 标量 |
| $$p(x)$$、$$p(x \mid y)$$ | 概率密度（连续）或概率质量（离散）；条件分布 | `dist.log_prob(x)` 给出 $$\log p(x)$$ | 同 `x` 去掉最后一维 |
| $$\mathbb{E}_{x \sim p}[f(x)]$$ | $$x$$ 服从 $$p$$ 时 $$f(x)$$ 的期望，不会混淆时简写为 $$\mathbb{E}[f(x)]$$ | 样本平均 `f(x).mean()` | 标量 |
| $$\mathcal{N}(\mu, \sigma^2)$$、$$\mathcal{N}(\mu, \Sigma)$$ | 一维、多维高斯分布，第二个参数是方差 / 协方差 | `D.Normal(mu, sigma)`（**第二个参数是标准差**）、`D.MultivariateNormal(mu, Sigma)` | `mu`：`[d]`，`Sigma`：`[d, d]` |
| $$\epsilon$$ | 标准高斯噪声，$$\epsilon \sim \mathcal{N}(0, I)$$ | `torch.randn(...)` | 同 `x` |
| $$\mathrm{KL}(p \Vert q)$$、$$\mathrm{JS}(p \Vert q)$$ | KL 散度、JS 散度 | `D.kl_divergence(p, q)` | 标量 |
| $$s(x) = \nabla_x \log p(x)$$ | score 函数 | `score` | 同 `x` |
| $$a_t, \sigma_t$$ | 加噪 $$x_t = a_t x_0 + \sigma_t\epsilon$$ 的信号系数和噪声标准差；DDPM（denoising diffusion probabilistic model）中 $$a_t = \sqrt{\bar\alpha_t}$$，$$\sigma_t = \sqrt{1 - \bar\alpha_t}$$ | `a`、`s` | 标量 |
| $$h$$ | ODE 数值解法的步长 | `h` | 标量 |
| $$\operatorname{tr}(A)$$、$$\lvert A \rvert$$ | 矩阵的迹、行列式 | `torch.trace(A)`、`torch.linalg.det(A)` | 标量 |
| $$s_i$$ | 矩阵的第 $$i$$ 个奇异值（只在第 12.4、12.5 节出现，和 score $$s(x)$$ 无关） | `S[i]` | 标量 |

`D` 是 `torch.distributions` 的简写。正文中“式 (n)”指本文第 n 个编号公式，点击可跳转。

## 3. 概率基础

生成模型的目标是学习数据的概率分布，并从中采样。本节介绍描述概率分布的基本工具：如何描述一个随机变量（3.1），多个变量之间如何关联（3.2），已知一个变量时如何推断另一个（3.3），两个常被混淆的概念“概率”和“似然”（3.4），以及扩散模型用到的马尔可夫链（3.5）。

### 3.1 概率质量、概率密度和累积分布

随机变量的取值是不确定的，需要一个函数描述它取各个值的可能性。离散变量和连续变量用的函数不同。

**1. 离散随机变量**用**概率质量函数**（probability mass function，PMF）描述，它直接给出取某个值的概率：

$$
p(x) = P(X = x), \qquad \sum_x p(x) = 1.
$$

**2. 连续随机变量**用**概率密度函数**（probability density function，PDF）描述。密度本身不是概率，落在一个区间里的概率才是密度在这个区间上的积分：

<span id="eq-1"></span>

$$
P(a \le X \le b) = \int_a^b p(x)\,dx, \qquad p(x) \ge 0, \qquad \int_{-\infty}^{\infty} p(x)\,dx = 1. \tag{1}
$$

由此有两个容易混淆的结论：

- 连续变量取**某一个精确值**的概率是 0（区间长度为 0，积分为 0），但这一点的**密度** $$p(x)$$ 一般不是 0。
- 密度可以大于 1。例如均值为 0、标准差为 0.1 的高斯分布 $$\mathcal{N}(0, 0.1^2)$$（定义见[第 5.1 节](#51-定义)）在 0 处的密度约为 3.99，只要整条曲线下的面积是 1 即可。

**3. 累积分布函数**（cumulative distribution function，CDF）给出变量不超过某个值的概率。它是密度从负无穷开始的积分；反过来，对 CDF 求导就得到密度：

$$
F(x) = P(X \le x) = \int_{-\infty}^{x} p(u)\,du, \qquad F'(x) = p(x).
$$

### 3.2 联合、边缘和条件分布

一个模型里通常不止一个随机变量，例如 VAE（variational autoencoder）里有图像 $$x$$ 和 latent $$z$$（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）。latent 也叫隐变量：模型假设存在、但数据里观测不到的变量，例如“这张图画的是哪个数字、笔画有多粗”。描述多个变量需要三种分布。

两个变量的**联合分布** $$p(x, z)$$ 描述它们同时取某些值的可能性。由它可以得到另外两种分布。

**1. 边缘分布**：只关心其中一个变量时，把另一个变量积掉（离散时求和）。这一步叫**边缘化**（marginalization）：

<span id="eq-2"></span>

$$
p(x) = \int p(x, z)\,dz. \tag{2}
$$

**2. 条件分布**：固定一个变量的取值后，另一个变量的分布：

$$
p(z \mid x) = \frac{p(x, z)}{p(x)}.
$$

把条件分布的定义反过来写就是**乘法法则**（product rule），推广到多个变量就是**链式法则**：

<span id="eq-3"></span>

$$
p(x, z) = p(x \mid z)\,p(z), \qquad p(x_1, \dots, x_n) = p(x_1)\prod_{i=2}^{n} p(x_i \mid x_1, \dots, x_{i-1}). \tag{3}
$$

链式法则是自回归模型（PixelRNN、GPT，即 generative pre-trained Transformer）的基础：一张图或一句话的概率，等于逐个元素在“已经生成的部分”条件下的概率连乘。

**3. 独立**指知道 $$x$$ 对 $$z$$ 没有任何信息。数学上表示为联合分布等于边缘分布之积，等价于条件分布等于边缘分布：

$$
p(x, z) = p(x)\,p(z) \quad\Longleftrightarrow\quad p(z \mid x) = p(z).
$$

latent 变量模型（VAE、扩散模型）的核心困难都来自边缘化。模型定义了先验 $$p(z)$$ 和生成过程 $$p(x \mid z)$$，但数据的概率

$$
p(x) = \int p(x \mid z)\,p(z)\,dz
$$

在 $$z$$ 是高维时积不出来。[第 9 节](#9-jensen-不等式与-elbo) 的 ELBO 就是为了绕开这个积分。

### 3.3 贝叶斯公式

贝叶斯公式回答“观察到 $$x$$ 之后，$$z$$ 的分布变成了什么”。它由乘法法则 $$p(x, z) = p(x \mid z)\,p(z) = p(z \mid x)\,p(x)$$ 直接得到：

<span id="eq-4"></span>

$$
\underbrace{p(z \mid x)}_{\text{后验}} = \frac{\overbrace{p(x \mid z)}^{\text{似然}}\;\overbrace{p(z)}^{\text{先验}}}{\underbrace{p(x)}_{\text{证据}}}. \tag{4}
$$

在所有分布上再加一个条件 $$c$$，公式照样成立：

$$
p(z \mid x, c) = \frac{p(x \mid z, c)\,p(z \mid c)}{p(x \mid c)}.
$$

四个量的含义：

- **先验** $$p(z)$$：观察到 $$x$$ 之前对 $$z$$ 的认识；
- **似然** $$p(x \mid z)$$：如果 $$z$$ 取这个值，观察到 $$x$$ 的可能性有多大（和“概率”的区别见[第 3.4 节](#34-概率与似然)）；
- **证据** $$p(x)$$：观察到 $$x$$ 的总概率，由边缘化 $$p(x) = \int p(x \mid z)\,p(z)\,dz$$ 得到（[式 (2)](#eq-2)）。它不含 $$z$$，只起归一化作用，所以常写成 $$p(z \mid x) \propto p(x \mid z)\,p(z)$$；
- **后验** $$p(z \mid x)$$：看到 $$x$$ 之后对 $$z$$ 的新认识。

[第 4.3 节](#431-手算一遍从带噪的观测猜原值)有一个完整的手算例子：从一个带噪声的观测反推原值。

扩散模型里的后验 $$q(x_{t-1} \mid x_t, x_0)$$ 就是用这个带条件的版本（$$c = x_0$$）算出来的，见 [扩散原理第 4.3 节](/deep-learning/diffusion-study/#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差)。

### 3.4 概率与似然

“概率”和“似然”指的是同一个式子 $$p(x \mid \theta)$$，区别在于把哪个量看作变量：

- 固定参数 $$\theta$$，把它看成 $$x$$ 的函数：这是**概率**（密度），对 $$x$$ 积分等于 1。
- 固定观测到的数据 $$x$$，把它看成 $$\theta$$ 的函数：这是**似然**（likelihood），记作 $$L(\theta) = p(x \mid \theta)$$。它对 $$\theta$$ 积分一般不等于 1，所以不是 $$\theta$$ 的概率分布。

“最大似然估计”就是在第二种读法下找让 $$L(\theta)$$ 最大的 $$\theta$$，即“哪个参数最能解释已经看到的数据”，见 [第 8 节](#8-最大似然估计)。

### 3.5 马尔可夫链

一串按时间排列的随机变量，如果每一步只依赖前一步、与更早的历史无关，就称为**马尔可夫链**。此时链式法则（[式 (3)](#eq-3)）中的每个条件分布都只剩一个条件，联合分布大大简化：

$$
q(x_{0:T}) = q(x_0)\prod_{t=1}^{T} q(x_t \mid x_{t-1}).
$$

DDPM 的前向加噪过程就是一条马尔可夫链，见 [DDPM 第 5 节](/deep-learning/ddpm-from-scratch/#5-前向加噪forward-process)。

## 4. 期望、方差与协方差

训练神经网络时最小化的损失，几乎都是某个量在数据分布下的**平均值**，也就是期望。本节介绍期望和方差的定义与运算规则（4.1、4.2），以及两个在生成模型里特别重要的结论：条件期望是 MSE 的最优解（4.3），期望可以用采样平均来估计（4.4）；最后是样本来自另一个分布时怎样修正（4.5）。

### 4.1 期望

期望是随机变量按概率加权的平均值：

$$
\mathbb{E}[X] = \int x\,p(x)\,dx \quad(\text{连续}),\qquad \mathbb{E}[X] = \sum_i x_i\,p(x_i) \quad(\text{离散}).
$$

对一个函数 $$f(X)$$ 求期望，不需要先求 $$f(X)$$ 的分布，直接用 $$X$$ 的分布加权即可：

$$
\mathbb{E}[f(X)] = \int f(x)\,p(x)\,dx.
$$

**1. 为什么可以直接用 $$X$$ 的分布：LOTUS（law of the unconscious statistician）。** 按期望的严格定义，令新随机变量 $$Y = f(X)$$，把 $$X$$ 和 $$Y$$ 的分布分别记作 $$p_X(x)$$ 与 $$p_Y(y)$$，本应先求出 $$Y$$ 自己的分布 $$p_Y(y)$$，再计算 $$\mathbb{E}[Y] = \int y\,p_Y(y)\,dy$$。可以直接改写为 $$\int f(x)\,p_X(x)\,dx$$，其实不是定义，而是一条定理——**无意识统计学家法则（LOTUS, Law of the Unconscious Statistician）**。它成立的原因分两种情况看非常直白：

- **离散情况（乘法分配律）**：设 $$X \in \{-1, 0, 1\}$$，概率分别为 $$0.3, 0.2, 0.5$$，令 $$Y = f(X) = X^2$$。注意 $$Y$$ 和 $$X$$ 的分布并不相同（$$P(Y=1) = P(X=-1) + P(X=1) = 0.8$$），但把括号拆开两者严格相等：

  $$
  \begin{aligned}
  \mathbb{E}[Y] &= 0 \cdot 0.2 + 1 \cdot (0.3 + 0.5) \\
  &= 0^2 \cdot 0.2 + (-1)^2 \cdot 0.3 + 1^2 \cdot 0.5 = \sum_x f(x)\,P(X = x).
  \end{aligned}
  $$

  用 $$p_Y(y)$$ 是先把产出相同 $$y$$ 的 $$x$$ 合并同类项，用 $$p_X(x)$$ 是逐个 $$x$$ 分别加权再求和。

- **连续情况（概率质量守恒）**：设 $$y = f(x)$$ 单调可微。变量变换后密度会因区间伸缩而改变，$$p_Y(y) = p_X(x)\left\lvert\frac{dx}{dy}\right\rvert \neq p_X(x)$$，但微元上的概率质量守恒（$$p_Y(y)\,dy = p_X(x)\,dx$$）。代入定义并换元 $$dy = \left\lvert\frac{dy}{dx}\right\rvert dx$$，伸缩因子恰好抵消：

  $$
  \mathbb{E}[Y] = \int y\,\underbrace{p_X(x)\left\lvert\frac{dx}{dy}\right\rvert}_{p_Y(y)}\,\underbrace{\left\lvert\frac{dy}{dx}\right\rvert dx}_{dy} = \int f(x)\,p_X(x)\,dx.
  $$

  （若 $$f$$ 非单调，切成若干单调区间分别抵消再相加，结论同样成立。）

在深度学习里，当 $$f$$ 是神经网络时，输出 $$Y = f(X)$$ 的解析分布 $$p_Y(y)$$ 根本无法写出；借助 LOTUS，只需从已知的简单输入分布 $$p_X(x)$$ 采样，用样本平均 $$\frac{1}{N}\sum f(x_i)$$ 即可无偏估计 $$\mathbb{E}[f(X)]$$。

**2. 多变量的联合期望。** 当表达式同时依赖一对随机变量 $$(X, Y)$$（服从[第 3.2 节](#32-联合边缘和条件分布)的联合分布 $$p(x, y)$$）时，在期望符号右下角标出两个变量，表示按联合分布做二重积分：

$$
\mathbb{E}_{X, Y}[h(X, Y)] = \iint h(x, y)\,p(x, y)\,dx\,dy.
$$

一个常用推论是：**如果括号里的函数其实只依赖其中一个变量**（例如只含 $$Y$$、不含 $$X$$ 的 $$f(Y)$$），把不含 $$x$$ 的部分提到外层，内层由边缘化公式（[式 (2)](#eq-2)）把 $$x$$ 积掉，联合期望就会自动退化为单变量期望：

$$
\begin{aligned}
\mathbb{E}_{X, Y}[f(Y)]
&= \iint f(y)\,p(x, y)\,dx\,dy \\
&= \int f(y)\,\underbrace{\left[\int p(x, y)\,dx\right]}_{p(y)}\,dy \\
&= \int f(y)\,p(y)\,dy = \mathbb{E}_Y[f(Y)].
\end{aligned}
$$

**3. 期望是线性的**，对任意的 $$X, Y$$ 都成立，不需要独立：

<span id="eq-5"></span>

$$
\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c. \tag{5}
$$

一个特例是常数 1 的期望，它对任何分布都等于 1：

$$
\mathbb{E}[1] = \int p(x)\,dx = 1.
$$

推导中常把与 $$x$$ 无关的项直接提到期望外面，依据就是这两条。

**4. 乘积的期望**只有在独立时才能拆开：

$$
X, Y \text{ 独立} \quad\Longrightarrow\quad \mathbb{E}[XY] = \mathbb{E}[X]\,\mathbb{E}[Y].
$$

### 4.2 方差和协方差

方差衡量随机变量偏离其均值的程度，定义为偏差平方的期望。它还有一个常用的等价形式：

<span id="eq-6"></span>

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big] = \mathbb{E}[X^2] - \mathbb{E}[X]^2. \tag{6}
$$

第二个等号的推导：记 $$m = \mathbb{E}[X]$$（一个常数），展开平方后用期望的线性性（[式 (5)](#eq-5)）：

$$
\mathbb{E}[X^2 - 2mX + m^2] = \mathbb{E}[X^2] - 2m\,\mathbb{E}[X] + m^2 = \mathbb{E}[X^2] - m^2.
$$

方差有两条常用性质。第一，缩放和平移：

$$
\operatorname{Var}(aX + b) = a^2\,\operatorname{Var}(X).
$$

第二，两个变量之和的方差：

<span id="eq-7"></span>

$$
\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y), \tag{7}
$$

其中协方差衡量两个变量一起变化的程度：

$$
\operatorname{Cov}(X, Y) = \mathbb{E}\big[(X - \mathbb{E}X)(Y - \mathbb{E}Y)\big].
$$

所以**方差可以直接相加的前提是两者不相关**（独立一定不相关）。DDPM 里“两次加噪合成一次”能成立，正是因为每一步的噪声互相独立。

对多维变量 $$x \in \mathbb{R}^d$$，方差推广为**协方差矩阵**。它的对角线是各维度的方差，非对角线是两两之间的协方差：

$$
\operatorname{Cov}(x) = \mathbb{E}\big[(x - \mu)(x - \mu)^\top\big] \in \mathbb{R}^{d \times d}, \qquad \mu = \mathbb{E}[x].
$$

对 $$x$$ 做线性变换后，均值和协方差的变化规律是：

<span id="eq-8"></span>

$$
\mathbb{E}[Ax + b] = A\mu + b, \qquad \operatorname{Cov}(Ax + b) = A\,\operatorname{Cov}(x)\,A^\top. \tag{8}
$$

推导只需把 $$y = Ax + b$$ 代入协方差定义（平移项 $$b$$ 在减去均值 $$A\mu + b$$ 时抵消），再利用期望线性性把常数矩阵 $$A, A^\top$$ 提到期望外面：

$$
\begin{aligned}
\operatorname{Cov}(Ax + b)
&= \mathbb{E}\big[(Ax - A\mu)(Ax - A\mu)^\top\big] \\
&= \mathbb{E}\big[A(x - \mu)(x - \mu)^\top A^\top\big]
= A\,\operatorname{Cov}(x)\,A^\top.
\end{aligned}
$$

#### 4.2.1 代码验证：相关变量的方差与协方差

```python
import torch
# 2_000_000 是 Python 的数字分隔写法，等于 2000000；样本多，随机波动小。
# x ~ N(0, 1)，y = 0.5x + 0.8ε（ε 与 x 独立）。理论值：
# Var(x) = 1，Var(y) = 0.5² + 0.8² = 0.89，Cov(x, y) = 0.5 Var(x) = 0.5。
x = torch.randn(2_000_000)
y = 0.5 * x + 0.8 * torch.randn(2_000_000)          # y 和 x 相关
# torch.cov 约定每行一个变量、每列一个样本（[N, d] 的数据要先转置 .T），默认分母 N − 1。
# 返回 2×2 矩阵 [[Var x, Cov], [Cov, Var y]] ≈ [[1.00, 0.50], [0.50, 0.89]]，[0, 1] 取右上角。
cov = torch.cov(torch.stack([x, y]))[0, 1]
# 式 (7)：Var(x + y) = 1 + 0.89 + 2 × 0.5 = 2.89
print((x + y).var(), x.var() + y.var() + 2 * cov)   # 两者相等，约 2.89
print(x.var() + y.var())                            # 约 1.89，漏掉协方差项就错了
```

### 4.3 条件期望

条件期望是“已知 $$Y = y$$ 时 $$X$$ 的平均值”。当 $$y$$ 取某个具体数值时，它是一个确定的数；结果随 $$y$$ 而变，所以是 $$y$$ 的函数：

$$
\mathbb{E}[X \mid Y = y] = \int x\,p(x \mid y)\,dx.
$$

如果不把 $$Y$$ 固定为某个具体值，而是保留为随机变量，记作 $$\mathbb{E}[X \mid Y]$$，它本身就成了一个**随 $$Y$$ 变化的随机变量**（等价于按 $$Y$$ 分组后，每组各自的组内均值）。

两条性质在后文反复使用。

**1. 全期望公式**（tower property）：先在条件下求平均，再对条件求平均，等于直接求总体平均（当多个期望嵌套时，在 $$\mathbb{E}$$ 的右下角标出所针对的变量以区分内外层）：

$$
\mathbb{E}_Y\big[\mathbb{E}_{X \mid Y}[X \mid Y]\big] = \mathbb{E}_X[X].
$$

在深度学习论文中，也常把所依据的分布直接写在下标里，语义完全等价：

$$
\mathbb{E}_{y \sim p(y)}\big[\mathbb{E}_{x \sim p(x \mid y)}[x]\big] = \mathbb{E}_{x \sim p(x)}[x].
$$

直觉上就是“按条件分组求均值，再按各组概率加权汇总等于总体均值”。用积分展开，内层按 $$p(x \mid y)$$ 对 $$x$$ 积分、外层按 $$p(y)$$ 对 $$y$$ 积分，两者相乘拼回联合分布 $$p(x, y)$$ 后把 $$y$$ 边缘化消掉即可：

$$
\begin{aligned}
\mathbb{E}_Y\big[\mathbb{E}_{X \mid Y}[X \mid Y]\big]
&= \int \mathbb{E}[X \mid Y = y]\,p(y)\,dy \\
&= \iint x\,p(x \mid y)\,p(y)\,dx\,dy \\
&= \iint x\,p(x, y)\,dx\,dy \\
&= \int x\,p(x)\,dx
= \mathbb{E}_X[X].
\end{aligned}
$$

**例子：全校身高。** 设 $$X$$ 是从一所高中随机抽一名学生的身高，$$Y \in \{\text{高一}, \text{高二}, \text{高三}\}$$ 是该生所在年级。假设三个年级人数占比分别为 $$0.4, 0.3, 0.3$$，各年级平均身高分别为 $$170\,\text{cm}, 173\,\text{cm}, 175\,\text{cm}$$。

- **条件期望 $$\mathbb{E}[X \mid Y]$$ 为什么是一个随机变量**：固定具体年级时，$$\mathbb{E}[X \mid Y = \text{高一}] = 170$$ 是一个确定的数；但抽人前年级 $$Y$$ 本身是随机的，因此 $$\mathbb{E}[X \mid Y]$$ 是一个随 $$Y$$ 取值的随机变量——抽到高一就取 $$170$$，高二取 $$173$$，高三取 $$175$$。
- **全期望公式 $$\mathbb{E}_Y\big[\mathbb{E}_{X \mid Y}[X \mid Y]\big] = \mathbb{E}_X[X]$$**：内层 $$\mathbb{E}_{X \mid Y}[X \mid Y]$$ 先按年级分组算出三个组内均值（$$170, 173, 175$$），外层 $$\mathbb{E}_Y[\cdots]$$ 再按各年级人数占比加权平均：

  $$
  0.4 \times 170 + 0.3 \times 173 + 0.3 \times 175 = 172.4\,\text{cm},
  $$

  结果与把全校所有学生直接求平均 $$\mathbb{E}_X[X]$$ 完全相等。

**2. 条件期望是 MSE 意义下的最优预测。** 考虑一个预测问题：每次抽样得到一对关联的量 $$(X, Y)$$，真实目标 $$X$$ 不可直接观测，只能看到线索 $$Y$$。用基于 $$Y$$ 的任意预测函数 $$g(Y)$$ 去估计 $$X$$，衡量预测好坏的**均方误差（MSE, Mean Squared Error）**定义为预测误差平方在联合分布 $$p(x, y)$$ 下的期望（若没有任何线索 $$Y$$、只能用固定常数 $$\mathbb{E}[X]$$ 去猜，它就退化为方差 $$\operatorname{Var}(X)$$）：

$$
\mathbb{E}_{X, Y}\big[(X - g(Y))^2\big] = \iint \big(x - g(y)\big)^2\,p(x, y)\,dx\,dy.
$$

为避免混淆，下文中记 $$m(y) = \mathbb{E}[X \mid Y = y]$$（注意积分后 $$x$$ 已消去，$$m(y)$$ **只是 $$y$$ 的函数，不含 $$x$$**），随机变量形式记作 $$m(Y) = \mathbb{E}[X \mid Y]$$。对任意 $$g$$，均方误差都可以分解为两项：

<span id="eq-9"></span>

$$
\mathbb{E}_{X, Y}\big[(X - g(Y))^2\big] = \mathbb{E}_{X, Y}\big[(X - m(Y))^2\big] + \mathbb{E}_Y\big[(m(Y) - g(Y))^2\big]. \tag{9}
$$

推导过程只需在括号内加减 $$m(Y)$$ 并展开平方（第二项 $$(m(Y) - g(Y))^2$$ 不含 $$X$$，由[第 4.1 节](#41-期望)的边缘化推论，其联合期望 $$\mathbb{E}_{X, Y}$$ 自动退化为 $$\mathbb{E}_Y$$）：

$$
\begin{aligned}
\mathbb{E}_{X, Y}\big[(X - g(Y))^2\big]
&= \mathbb{E}_{X, Y}\Big[\big((X - m(Y)) + (m(Y) - g(Y))\big)^2\Big] \\
&= \mathbb{E}_{X, Y}\big[(X - m(Y))^2\big] + \mathbb{E}_Y\big[(m(Y) - g(Y))^2\big] \\
&\quad + 2\,\mathbb{E}_{X, Y}\Big[\big(X - m(Y)\big)\big(m(Y) - g(Y)\big)\Big] \\
&= \mathbb{E}_{X, Y}\big[(X - m(Y))^2\big] + \mathbb{E}_Y\big[(m(Y) - g(Y))^2\big].
\end{aligned}
$$

最后一步交叉项为 0，直接写成二重积分一目了然：把联合分布拆成 $$p(x, y) = p(x \mid y)\,p(y)$$，由于 $$m(y) - g(y)$$ 不含 $$x$$，可以直接提出对 $$x$$ 的内层积分：

$$
\begin{aligned}
\mathbb{E}_{X, Y}\Big[\big(X - m(Y)\big)\big(m(Y) - g(Y)\big)\Big]
&= \iint \big(x - m(y)\big)\big(m(y) - g(y)\big)\,p(x, y)\,dx\,dy \\
&= \int \big(m(y) - g(y)\big)\,\left[\int \big(x - m(y)\big)\,p(x \mid y)\,dx\right] p(y)\,dy \\
&= \int \big(m(y) - g(y)\big)\,\big(m(y) - m(y)\cdot 1\big)\,p(y)\,dy = 0.
\end{aligned}
$$

回到[式 (9)](#eq-9)：第一项 $$\mathbb{E}_{X, Y}\big[(X - m(Y))^2\big]$$ 反映的是给定 $$Y$$ 后 $$X$$ 自身的固有随机性，与预测函数 $$g$$ 无关；第二项 $$\mathbb{E}_Y\big[(m(Y) - g(Y))^2\big]$$ 非负，且只在 $$g(Y) = m(Y)$$ 时取到最小值 0，所以最优预测是

$$
g^*(Y) = m(Y) = \mathbb{E}[X \mid Y].
$$

**还是全校身高的例子。** 只告诉你某位同学的年级 $$Y$$，让你写一个预测规则 $$g(Y)$$ 去猜他的身高 $$X$$，目标是让全校范围内的均方误差 $$\mathbb{E}_{X, Y}\big[(X - g(Y))^2\big]$$ 最小。按[式 (9)](#eq-9)：

- **第一项 $$\mathbb{E}_{X, Y}\big[(X - m(Y))^2\big]$$**：同年级内部同学身高参差不齐带来的固有涨落，只看年级信息不可能消除；
- **第二项 $$\mathbb{E}_Y\big[(m(Y) - g(Y))^2\big]$$**：你的预测偏离各年级均高所付出的额外惩罚——例如对高一学生不报 $$170\,\text{cm}$$ 而改报 $$172\,\text{cm}$$，该年级每人都会凭空多出 $$(170 - 172)^2 = 4$$ 的平方误差；
- **结论**：想把均方误差压到最低，最优策略就是“看到哪个年级，就报该年级的平均身高”，即 $$g^*(Y) = \mathbb{E}[X \mid Y]$$。

这条性质解释了扩散模型为什么用 MSE 训练。网络 $$\epsilon_\theta(x_t, t)$$ 用 MSE 去拟合噪声 $$\epsilon$$，最优解就是 $$\mathbb{E}[\epsilon \mid x_t]$$，即“看到 $$x_t$$ 后对噪声的最佳猜测”。所以模型学到的是一个**平均值**，在不确定的地方会输出模糊的结果。[第 10.4 节](#104-tweedie-公式预测噪声等价于估计-score) 会把它和 score 联系起来。

#### 4.3.1 手算一遍：从带噪的观测猜原值

下面用一个手算的小例子把贝叶斯公式和条件期望串起来：$$x_0$$ 等概率取 $$-1$$ 或 $$1$$（先验 $$P(x_0 = 1) = P(x_0 = -1) = \tfrac12$$），能观测到的是加了噪声的 $$x_t = x_0 + 0.5\,\epsilon$$，$$\epsilon \sim \mathcal{N}(0, 1)$$。现在观测到 $$x_t = 0.5$$，在 MSE 意义下对 $$x_0$$ 的最优预测是多少？

由上一节的结论，MSE 意义下的最优预测是条件期望 $$\mathbb{E}[x_0 \mid x_t = 0.5]$$：

$$
\mathbb{E}[x_0 \mid x_t = 0.5] = 1\cdot P(x_0 = 1 \mid x_t = 0.5) + (-1)\cdot P(x_0 = -1 \mid x_t = 0.5).
$$

其中的后验概率可以套用贝叶斯公式（[式 (4)](#eq-4)），并把分母 $$p(x_t)$$ 按 $$x_0 \in \{1, -1\}$$ 两种可能展开（离散版边缘化，[式 (2)](#eq-2)）：

$$
\begin{aligned}
P(x_0 = 1 \mid x_t)
&= \frac{p(x_t \mid x_0 = 1)\,P(x_0 = 1)}{p(x_t)} \\
&= \frac{p(x_t \mid x_0 = 1)\,P(x_0 = 1)}{p(x_t \mid x_0 = 1)\,P(x_0 = 1) + p(x_t \mid x_0 = -1)\,P(x_0 = -1)}.
\end{aligned}
$$

为此需要先算出公式中的似然 $$p(x_t \mid x_0)$$。给定 $$x_0$$ 时，$$x_t = x_0 + 0.5\,\epsilon$$ 服从均值为 $$x_0$$、方差 $$\sigma^2 = 0.5^2 = 0.25$$ 的高斯分布 $$\mathcal{N}(x_0, 0.25)$$，因此似然就是高斯概率密度函数（[式 (11)](#eq-11)）。记公共归一化常数为 $$C = \frac{1}{\sqrt{2\pi\sigma^2}}$$，有

$$
p(x_t \mid x_0) = C \exp\!\left(-\frac{(x_t - x_0)^2}{2\sigma^2}\right), \qquad \sigma^2 = 0.25.
$$

代入 $$x_t = 0.5$$（$$2\sigma^2 = 0.5$$），得到两种情况各自的似然：

- $$p(x_t = 0.5 \mid x_0 = 1) = C\cdot\exp(-0.5^2 / 0.5) = C\cdot e^{-0.5} \approx 0.6065\,C$$；
- $$p(x_t = 0.5 \mid x_0 = -1) = C\cdot\exp(-1.5^2 / 0.5) = C\cdot e^{-4.5} \approx 0.0111\,C$$。

将它们代回贝叶斯公式，分子分母同时约掉公共因子 $$\tfrac12 C$$：

$$
\begin{aligned}
P(x_0 = 1 \mid x_t = 0.5)
&= \frac{\tfrac12 C \cdot e^{-0.5}}{\tfrac12 C \cdot e^{-0.5} + \tfrac12 C \cdot e^{-4.5}} \\
&= \frac{e^{-0.5}}{e^{-0.5} + e^{-4.5}}
\approx \frac{0.6065}{0.6065 + 0.0111} \approx 0.982.
\end{aligned}
$$

于是 $$P(x_0 = -1 \mid x_t = 0.5) \approx 0.018$$，代回最开始的期望式即得

$$
\mathbb{E}[x_0 \mid x_t = 0.5] \approx 1 \times 0.982 + (-1) \times 0.018 = 0.964.
$$

更一般地，对任意观测值 $$x_t$$，把上面两种似然的指数展开平方：

$$
-\frac{(x_t - 1)^2}{2\sigma^2} = -\frac{x_t^2 + 1}{2\sigma^2} + \frac{x_t}{\sigma^2}, \qquad
-\frac{(x_t + 1)^2}{2\sigma^2} = -\frac{x_t^2 + 1}{2\sigma^2} - \frac{x_t}{\sigma^2}.
$$

代入贝叶斯公式后，公共因子 $$\tfrac12 C \exp\!\big(-(x_t^2 + 1)/(2\sigma^2)\big)$$ 分子分母一并约掉。记 $$z = x_t / \sigma^2 = x_t / 0.25$$，则

$$
P(x_0 = 1 \mid x_t) = \frac{e^z}{e^z + e^{-z}}, \qquad
P(x_0 = -1 \mid x_t) = \frac{e^{-z}}{e^z + e^{-z}},
$$

于是条件期望正好化简为双曲正切函数 $$\tanh$$：

$$
\begin{aligned}
\mathbb{E}[x_0 \mid x_t]
&= 1\cdot P(x_0 = 1 \mid x_t) + (-1)\cdot P(x_0 = -1 \mid x_t) \\
&= \frac{e^z - e^{-z}}{e^z + e^{-z}}
= \tanh(z) = \tanh\!\left(\frac{x_t}{0.25}\right).
\end{aligned}
$$

代入 $$x_t = 0.5$$ 即得 $$\tanh 2 \approx 0.964$$。这个后验均值就是上面说的 MSE 意义下对 $$x_0$$ 的最佳预测，也就是扩散模型的去噪网络要学的量；[第 10.4 节](#104-tweedie-公式预测噪声等价于估计-score)的 Tweedie 公式说明它可以由加噪后分布的 score 算出来。

**为什么最优预测是 $$0.964$$ 而不是真实取值 $$1$$。** 真实数据 $$x_0$$ 只能取 $$-1$$ 或 $$1$$，永远不会等于 $$0.964$$，但 MSE 最优解刻意输出了一个“不在真实数据集合里”的折中值：

- **规避猜错的平方惩罚**：如果直接押注最可能的真值 $$1$$，有 $$1.8\%$$ 的概率真值其实是 $$-1$$，会吃下 $$(1 - (-1))^2 = 4$$ 的重罚，条件 MSE 为 $$0.018 \times 4 = 0.072$$；把预测略微拉回 $$0.964$$，猜对时只多付极小代价 $$0.036^2 \approx 0.0013$$，猜错时的惩罚降到 $$1.964^2 \approx 3.857$$，总条件 MSE 降为 $$0.982 \times 0.036^2 + 0.018 \times 1.964^2 \approx 0.0707 < 0.072$$。
- **观测越模糊，折中越明显**：当 $$x_t = 0$$（离 $$-1$$ 和 $$1$$ 一样远）时，$$\tanh(0) = 0$$，最优预测正好落在两个真值正中间的“无人区”。
- **对扩散模型的启示**：把 $$-1$$ 和 $$1$$ 想成两张不同的清晰图像。噪声很大时，用 MSE 训练的去噪网络为了最小化平均平方误差，会输出所有可能原图的后验加权平均——即一团**模糊的图像**。这正是扩散模型不能一步直接去噪、需要分多步逐步降低不确定性的数学原因。

**代码验证**

**(1) 验证条件期望确实使 MSE 最小。**在上面的 $$x_0 \in \{-1, 1\}$$、$$x_t = x_0 + 0.5\,\epsilon$$ 设定下，对比条件期望 $$\tanh(x_t / 0.25)$$ 与另一个直觉预测（把 $$x_t$$ 直接截断到 $$[-1, 1]$$）的均方误差：

```python
N = 2_000_000
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1     # randint 等概率给出 0 或 1，乘 2 减 1 映射到 ±1
xt = x0 + 0.5 * torch.randn(N)                     # 观测：加标准差 0.5 的噪声
# 两个预测函数的经验 MSE：条件期望 tanh(xt / 0.25)，以及把 xt 直接截断到 [-1, 1]
print(((x0 - torch.tanh(xt / 0.25)) ** 2).mean())   # 0.068：条件期望
print(((x0 - xt.clamp(-1, 1)) ** 2).mean())         # 0.125：另一个看起来合理的预测
```

**(2) 用采样直接验证条件期望数值。**生成大量 $$(x_0, x_t)$$ 对，只保留 $$x_t$$ 落在 $$0.5$$ 附近的样本，它们的 $$x_0$$ 平均值就是条件期望 $$\mathbb{E}[x_0 \mid x_t = 0.5]$$：

```python
import math
import torch

N = 4_000_000
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1     # 等概率取 ±1
xt = x0 + 0.5 * torch.randn(N)
# 连续分布下 xt 恰好等于 0.5 的概率是 0，用很窄的窗口 |xt − 0.5| < 0.02 近似这个条件
near = (xt - 0.5).abs() < 0.02
# 窗口内 x0 的平均就是经验条件期望，对照解析值 tanh(0.5 / 0.25) = tanh 2
print(x0[near].mean(), math.tanh(2.0))              # 都约为 0.964
```

### 4.4 蒙特卡洛估计

期望是积分，高维时算不出来。蒙特卡洛方法的思路是从分布中采样若干个点，用样本平均代替积分：

<span id="eq-10"></span>

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{n}\sum_{i=1}^{n} f(x_i), \qquad x_i \sim p. \tag{10}
$$

这个估计是**无偏**的：样本平均 $$\bar f_n$$ 本身是随机的，换一批样本结果就会变，但它的期望恰好等于要估计的真值，$$\mathbb{E}[\bar f_n] = \frac1n\sum_i \mathbb{E}[f(x_i)] = \mathbb{E}[f(x)]$$（期望的线性性）。误差的标准差按 $$1/\sqrt{n}$$ 缩小、与维度 $$d$$ 无关。原因直接来自[式 (7)](#eq-7)：记样本均值为 $$\bar f_n = \frac{1}{n}\sum_{i=1}^n f(x_i)$$，由于各样本 $$x_i$$ **独立同分布**（independent and identically distributed，i.i.d.：互相独立，并且都来自同一个分布 $$p$$），[式 (7)](#eq-7) 中的协方差项都是 0，方差可以逐项相加，再由缩放性质提出 $$1/n^2$$：

$$
\operatorname{Var}(\bar f_n)
= \frac{1}{n^2}\sum_{i=1}^{n}\operatorname{Var}\big(f(x_i)\big)
= \frac{\operatorname{Var}\big(f(x)\big)}{n},
$$

开方即得标准差 $$\sqrt{\operatorname{Var}(f(x))}/\sqrt{n}$$——式子中不出现维度 $$d$$，采样数翻 4 倍，估计误差减半。

训练时每个 mini-batch 的平均损失，就是对“整个数据集上的期望损失”的蒙特卡洛估计；扩散模型每个样本只随机抽一个时间步 $$t$$ 和一份噪声 $$\epsilon$$，也是同样的道理。

#### 4.4.1 代码验证：样本量增大时蒙特卡洛估计收敛

```python
for n in [100, 10_000, 1_000_000]:
    print(n, (torch.randn(n) ** 2).mean())   # E[x²] = 1：0.88、1.0007、0.999
```

### 4.5 重要性采样

[式 (10)](#eq-10) 要求样本来自 $$p$$ 本身，实际中常常做不到或者不划算：$$p$$ 可能很难直接采样；手里的样本可能来自另一个分布，例如 PPO（proximal policy optimization） / GRPO（group relative policy optimization）用旧策略生成的回答去更新新策略；$$f$$ 也可能只在 $$p$$ 很少到达的区域不为 0（例如估计尾部概率），直接从 $$p$$ 采样，绝大多数样本都浪费了。**重要性采样**（importance sampling）的做法是换一个容易采样的**提议分布**（proposal）$$q$$，从 $$q$$ 采样，再给每个样本乘一个权重，把分布不同带来的偏差修正回来。

只要在 $$p(x) f(x) \neq 0$$ 的地方都有 $$q(x) > 0$$，就可以在积分里同时乘、除 $$q(x)$$：

<span id="eq-10a"></span>

$$
\mathbb{E}_{x \sim p}[f(x)] = \int q(x)\,\frac{p(x)}{q(x)}\,f(x)\,dx = \mathbb{E}_{x \sim q}\big[w(x)\,f(x)\big] \approx \frac{1}{n}\sum_{i=1}^{n} w(x_i)\,f(x_i), \qquad w(x) = \frac{p(x)}{q(x)},\quad x_i \sim q. \tag{10a}
$$

$$w(x)$$ 叫**重要性权重**（importance weight）：$$q$$ 比 $$p$$ 采得多的地方（$$w < 1$$）调低权重，采得少的地方（$$w > 1$$）调高权重。离散变量把积分换成求和，结论相同。

**1. 无偏。** 由[式 (10a)](#eq-10a) 的第一个等号，$$\mathbb{E}_q[w f] = \mathbb{E}_p[f]$$，样本平均是无偏估计。取 $$f \equiv 1$$ 得到 $$\mathbb{E}_{x \sim q}[w(x)] = 1$$：权重的期望总是 1。

**2. 方差取决于 $$q$$ 选得好不好。** 记 $$\mu_f = \mathbb{E}_p[f]$$。和[第 4.4 节](#44-蒙特卡洛估计)一样，估计的方差等于单个样本的方差除以 $$n$$，而单个样本的方差是

$$
\operatorname{Var}_{x \sim q}\big(w(x) f(x)\big) = \mathbb{E}_q\big[w^2 f^2\big] - \mu_f^2 = \int \frac{p(x)^2 f(x)^2}{q(x)}\,dx - \mu_f^2.
$$

由此可以得到两条选 $$q$$ 的原则：

- **$$q$$ 应该在 $$p\,\lvert f\rvert$$ 大的地方也大。** $$f \ge 0$$ 时取 $$q^*(x) = p(x) f(x) / \mu_f$$，每个样本的 $$w f$$ 都恰好等于 $$\mu_f$$，方差为 0。$$q^*$$ 里含有待求的 $$\mu_f$$，实际中用不了，但它指明了方向：在对积分贡献大的地方多采样。估计尾部概率时把 $$q$$ 移到尾部，就是这个道理。
- **$$q$$ 不能比 $$p\,\lvert f\rvert$$ 窄。** 上式被积函数 $$p^2 f^2 / q$$ 的分母是 $$q$$：如果 $$q$$ 的尾部比 $$p$$ 衰减得快，远处的 $$p^2 / q$$ 反而越来越大，方差可能是无穷大。这时估计仍然无偏，却由极少数权重极大的样本主导：多数时候结果偏小，偶尔一个样本让结果跳一大截。例如 $$p = \mathcal{N}(0, 1)$$、$$q = \mathcal{N}(0, s^2)$$ 时 $$p^2 / q \propto \exp\!\big(-x^2(1 - \tfrac{1}{2s^2})\big)$$，$$s^2 \le \tfrac12$$ 时积分发散。实践中可以检查权重：最大的权重远大于其余，或者**有效样本数** $$(\sum_i w_i)^2 / \sum_i w_i^2$$ 远小于 $$n$$，都说明 $$q$$ 选得不好。

**3. 自归一化。** 很多时候 $$p$$ 只知道到一个常数为止：$$p(x) = \tilde p(x) / Z$$，$$\tilde p$$ 能算，归一化常数 $$Z = \int \tilde p(x)\,dx$$ 算不出来（贝叶斯后验、能量模型都是这种情况）。由于 $$\mathbb{E}_q[\tilde p / q] = Z$$，可以用同一组样本同时估计分子和分母：

<span id="eq-10b"></span>

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{\sum_{i=1}^{n} \tilde w_i\,f(x_i)}{\sum_{i=1}^{n} \tilde w_i}, \qquad \tilde w_i = \frac{\tilde p(x_i)}{q(x_i)},\quad x_i \sim q. \tag{10b}
$$

$$Z$$ 在分子分母中约掉了。代价是估计不再严格无偏（比值的期望不等于期望的比值），但样本数增大时偏差趋于 0。

后文用到重要性采样的地方：

- **PPO / GRPO 的重要性比率**：一批回答从旧策略 $$\pi_{\theta_{\text{old}}}$$ 采样，却要估计当前策略 $$\pi_\theta$$ 下的目标，于是每个 token 乘以 $$\rho = \pi_\theta / \pi_{\theta_{\text{old}}}$$，即[式 (10a)](#eq-10a) 中 $$p = \pi_\theta$$、$$q = \pi_{\theta_{\text{old}}}$$ 时的 $$w$$。$$\rho$$ 离 1 太远就是上面说的“权重极大、方差很大”，PPO 用裁剪把它限制在 $$[1 - \varepsilon, 1 + \varepsilon]$$ 内，见 [GRPO 篇第 4.1 节](/deep-learning/grpo/#41-重要性比率和裁剪)。
- **KL 的估计**：GRPO 的 KL 估计量用到 $$\mathbb{E}_{y \sim \pi_\theta}[\pi_{\text{ref}}(y) / \pi_\theta(y)] = 1$$，正是“权重的期望为 1”，见 [GRPO 篇第 5.3 节](/deep-learning/grpo/#53-kl-的估计)。
- **NeRF 的粗到细采样**：先用粗网络算出射线上各段的权重，再按这个权重做逆 CDF 采样，在表面附近多放点，思路正是“在 $$p\,\lvert f\rvert$$ 大的地方多采样”；不过 NeRF 没有给样本乘权重 $$w$$，而是把所有点当成一组不等长的分段重新做数值积分，见 [NeRF 篇第 6.2 节](/deep-learning/nerf/#62-粗到细逆-cdf-采样)和[第 6.3 节](/deep-learning/nerf/#63-和重要性采样的关系)。

#### 4.5.1 代码验证：提议分布选得好坏对方差的影响

```python
import torch
D = torch.distributions
torch.manual_seed(0)
p, n = D.Normal(0., 1.), 10_000                    # 目标分布 p = N(0, 1)，每次估计用 n 个样本
# 要估计的量：尾部概率 P(x > 3) = E_p[1(x > 3)]，真值由 CDF 给出
f = lambda x: (x > 3).float()
print(f"{1 - p.cdf(torch.tensor(3.)):.5f}")        # 真值 0.00135

def is_est(q, f, reps=200):
    """从 q 采 reps × n 个样本，按式 (10a) 得到 reps 个独立的估计，返回它们的均值 ± 标准差。"""
    y = q.sample((reps, n))
    w = (p.log_prob(y) - q.log_prob(y)).exp()      # 权重 w = p/q，在对数域相减更稳定
    est = (w * f(y)).mean(1)
    return f"{est.mean():.5f} ± {est.std():.5f}"

# q = p 就是普通蒙特卡洛：1 万个样本里平均只有十几个落在 x > 3，相对误差约 25%
print(is_est(p, f))                                # 0.00140 ± 0.00036
# q 移到 N(3, 1)：约一半样本落在尾部，再用权重修正，标准差小了一个数量级
print(is_est(D.Normal(3., 1.), f))                 # 0.00135 ± 0.00003

# 估计 E_p[x²] = 1。p|f| ∝ x² exp(-x²/2) 比 p 宽，所以更宽的 q = N(0, 2²) 方差反而更小；
# q = N(0, 0.5²) 满足 s² ≤ 1/2，方差无穷大：200 次估计的平均明显偏小、波动很大，换个种子也会差很多
g = lambda x: x ** 2
for s in [1.0, 2.0, 0.5]:                          # q = N(0, s²)
    print(s, is_est(D.Normal(0., s), g))           # 1.0: 0.99983 ± 0.01476；2.0: 1.00017 ± 0.00742；0.5: 0.92915 ± 0.36852

# 自归一化（式 (10b)）：只用未归一化的 p̃(x) = exp(-x²/2)，用不到 Z = √(2π)
q = D.Normal(0., 2.)
y = q.sample((n,))
wt = (-y ** 2 / 2).exp() / q.log_prob(y).exp()
print(f"{(wt * y ** 2).sum() / wt.sum():.4f}")     # 1.0066
```

## 5. 高斯分布

高斯分布（正态分布）是生成模型里最常用的分布：扩散模型加的噪声、VAE 的 latent 先验、Flow Matching（见[Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）的起点都是标准高斯。它好用的原因是一组非常简洁的性质：线性变换后仍是高斯，独立高斯相加仍是高斯，高斯乘高斯仍是高斯。本节依次介绍定义（5.1）、均值和方差（5.2）、重参数化（5.3）、两条组合性质（5.4、5.5）、高维高斯一个反直觉的特点（5.6），以及联合高斯的条件分布（5.7）。

### 5.1 定义

一维高斯分布 $$x \sim \mathcal{N}(\mu, \sigma^2)$$ 由均值 $$\mu$$ 和方差 $$\sigma^2$$ 决定，密度是一条以 $$\mu$$ 为中心的钟形曲线：

<span id="eq-11"></span>

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\Big(-\frac{(x - \mu)^2}{2\sigma^2}\Big). \tag{11}
$$

$$d$$ 维高斯分布 $$x \sim \mathcal{N}(\mu, \Sigma)$$ 由均值向量 $$\mu \in \mathbb{R}^d$$ 和协方差矩阵 $$\Sigma \in \mathbb{R}^{d \times d}$$ 决定。$$\Sigma$$ 必须对称正定：对任意非零向量 $$v$$ 都有 $$v^\top \Sigma v > 0$$。由[式 (8)](#eq-8)，$$v^\top \Sigma v$$ 就是投影 $$v^\top x$$ 的方差，所以正定的意思是数据沿任何方向都有一点波动，没有退化到更低维的子空间里。这保证了 $$\Sigma^{-1}$$ 存在、行列式 $$\lvert\Sigma\rvert > 0$$：

<span id="eq-12"></span>

$$
p(x) = \frac{1}{(2\pi)^{d/2}\lvert\Sigma\rvert^{1/2}} \exp\!\Big(-\frac12 (x - \mu)^\top \Sigma^{-1} (x - \mu)\Big). \tag{12}
$$

$$d = 1$$ 时 $$\Sigma = \sigma^2$$，[式 (12)](#eq-12) 就退化为[式 (11)](#eq-11)。当 $$\Sigma = \sigma^2 I$$ 时，各维度独立、方差相同，记作 $$\mathcal{N}(\mu, \sigma^2 I)$$。扩散模型里的噪声都是这种情形。

后文最常用的是对数密度。在 $$\Sigma = \sigma^2 I$$ 时，它是 $$x$$ 的二次函数：

<span id="eq-13"></span>

$$
\log p(x) = -\frac{1}{2\sigma^2}\lVert x - \mu \rVert^2 - \frac{d}{2}\log(2\pi\sigma^2). \tag{13}
$$

第一项就是均方误差。这就是“高斯似然 ⇔ MSE 损失”的来源（[第 8 节](#8-最大似然估计)）。

### 5.2 标准高斯的均值和方差

本节验证 $$\mathcal{N}(0, 1)$$ 的均值是 0、方差是 1，再由此推出一般高斯的均值和方差。

记 $$x \sim \mathcal{N}(0, 1)$$ 的密度为

$$
\varphi(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}.
$$

推导需要用到高斯积分，它保证了 $$\int \varphi = 1$$：

$$
\int_{-\infty}^{\infty} e^{-x^2/2}\,dx = \sqrt{2\pi}.
$$

**1. 高斯积分为什么等于 $$\sqrt{2\pi}$$。** 记 $$I = \int e^{-x^2/2}\,dx$$。$$e^{-x^2/2}$$ 没有初等原函数，直接积不出来。技巧是把它平方，变成一个二维积分，再换成极坐标 $$x = r\cos\theta$$、$$y = r\sin\theta$$，面积元 $$dx\,dy = r\,dr\,d\theta$$：

$$
I^2 = \iint e^{-(x^2 + y^2)/2}\,dx\,dy = \int_0^{2\pi}\!\!\int_0^{\infty} e^{-r^2/2}\,r\,dr\,d\theta = 2\pi\Big[-e^{-r^2/2}\Big]_0^{\infty} = 2\pi.
$$

多出来的因子 $$r$$ 正好是 $$-e^{-r^2/2}$$ 的导数，积分就能直接算了。$$I > 0$$，所以 $$I = \sqrt{2\pi}$$。面积元里的 $$r$$ 是极坐标变换的 Jacobian 行列式，见[第 6 节](#6-变量替换与-jacobian)。

**2. 均值为 0。** $$x\,\varphi(x)$$ 是奇函数（$$f(-x) = -f(x)$$），在对称区间上的积分为 0。也可以直接求原函数。由于

$$
\frac{d}{dx}\big(-e^{-x^2/2}\big) = x\,e^{-x^2/2},
$$

所以

$$
\mathbb{E}[x] = \frac{1}{\sqrt{2\pi}}\Big[-e^{-x^2/2}\Big]_{-\infty}^{\infty} = 0.
$$

**3. 方差为 1。** 用分部积分，把被积函数拆成 $$u = x$$ 与 $$dv = x\,e^{-x^2/2}dx$$（对应的原函数 $$v = -e^{-x^2/2}$$）：

$$
\begin{aligned}
\int_{-\infty}^{\infty} x^2 e^{-x^2/2}\,dx
&= \int_{-\infty}^{\infty} x \cdot \big(x\,e^{-x^2/2}\,dx\big) \\
&= \Big[-x\,e^{-x^2/2}\Big]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx \\
&= 0 + \sqrt{2\pi}.
\end{aligned}
$$

边界项为 0，是因为 $$e^{-x^2/2}$$ 趋于 0 的速度远快于 $$x$$ 增长的速度。于是

$$
\operatorname{Var}(x) = \mathbb{E}[x^2] - \mathbb{E}[x]^2 = \frac{\sqrt{2\pi}}{\sqrt{2\pi}} - 0 = 1.
$$

**4. 一般情形不需要再积一次分。** 若 $$\epsilon \sim \mathcal{N}(0, 1)$$，令 $$x = \mu + \sigma\epsilon$$，由 [式 (5)](#eq-5) 和[第 4.2 节](#42-方差和协方差)的缩放性质，

$$
\mathbb{E}[x] = \mu, \qquad \operatorname{Var}(x) = \sigma^2.
$$

[第 6 节](#6-变量替换与-jacobian) 的变量替换公式可以进一步验证 $$x$$ 的密度正是 $$\mathcal{N}(\mu, \sigma^2)$$。

多维时同理。$$\epsilon \sim \mathcal{N}(0, I)$$ 的各分量独立且方差为 1，所以 $$\mathbb{E}[\epsilon\epsilon^\top] = I$$。取任意满足 $$LL^\top = \Sigma$$ 的矩阵 $$L$$（例如 Cholesky 分解），令 $$x = \mu + L\epsilon$$，由 [式 (8)](#eq-8)：

$$
\mathbb{E}[x] = \mu, \qquad \operatorname{Cov}(x) = L\,I\,L^\top = \Sigma.
$$

### 5.3 重参数化

把上面的结论反过来用，就是**重参数化**（reparameterization）：从 $$\mathcal{N}(\mu, \sigma^2 I)$$ 采样，等价于先采一个标准高斯噪声，再缩放、平移：

<span id="eq-14"></span>

$$
x \sim \mathcal{N}(\mu, \sigma^2 I) \quad\Longleftrightarrow\quad x = \mu + \sigma\,\epsilon,\quad \epsilon \sim \mathcal{N}(0, I). \tag{14}
$$

它的意义在于：“从一个依赖参数的分布中采样”这一步本身不可导，改写后变成了“对一个固定的噪声做可导的变换”，梯度可以穿过 $$\mu$$ 和 $$\sigma$$ 传回网络。VAE 的编码器（[VAE 第 4.5 节](/deep-learning/generative-models-1-vae/#45-重参数化)）和扩散模型的加噪（`mu + sigma * torch.randn_like(x)`）都写成这个形式。

#### 5.3.1 代码验证：用 Cholesky 分解对多维高斯重参数化采样

```python
Sigma = torch.tensor([[2.0, 0.6], [0.6, 1.0]]); mu = torch.tensor([1.0, -2.0])
L = torch.linalg.cholesky(Sigma)                  # 下三角矩阵 L，满足 L @ L.T == Sigma
# 单个列向量写作 x = mu + L ε；这里每行一个样本（[N, 2]），所以右乘 L.T
x = mu + torch.randn(2_000_000, 2) @ L.T
# x.mean(0) 沿样本维求均值；torch.cov 要求每行一个变量，所以传 x.T（[2, N]）
print(x.mean(0), torch.cov(x.T))                  # ≈ mu, ≈ Sigma
```

### 5.4 独立高斯相加

两个独立的高斯变量相加，结果仍是高斯，均值和方差分别相加。若 $$a \sim \mathcal{N}(\mu_1, \sigma_1^2)$$、$$b \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ 互相独立，则

<span id="eq-15"></span>

$$
a + b \sim \mathcal{N}(\mu_1 + \mu_2,\ \sigma_1^2 + \sigma_2^2). \tag{15}
$$

均值、方差相加来自 [式 (5)](#eq-5) 和 [式 (7)](#eq-7)；“和仍然是高斯”是高斯分布的特殊性质，一般分布相加后形状会变。

扩散模型中最常用的形式是两份独立噪声的线性组合：

$$
\alpha\,\epsilon_1 + \beta\,\epsilon_2 \sim \mathcal{N}\big(0, (\alpha^2 + \beta^2) I\big),
$$

即它等价于一份标准差为 $$\sqrt{\alpha^2 + \beta^2}$$ 的噪声。DDPM 把 $$t$$ 次加噪合并成一次，

$$
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon,
$$

靠的就是这一条。

### 5.5 两个高斯相乘：配方

贝叶斯推断中经常出现“高斯先验 × 高斯似然”，结果仍是高斯，均值和方差可以用**配方**（completing the square）直接读出来。

设先验 $$x \sim \mathcal{N}(m_0, v_0)$$，观测 $$y \mid x \sim \mathcal{N}(x, v_1)$$。目标是求后验 $$p(x \mid y)$$。由贝叶斯公式（[式 (4)](#eq-4)），分母 $$p(y)$$ 不含 $$x$$，因此后验正比于先验与似然之积：

$$
p(x \mid y) \propto p(x)\,p(y \mid x).
$$

两边取对数，把所有不含 $$x$$ 的项统一归入常数 $$\text{const}$$，再把两个平方展开并按 $$x^2$$ 与 $$x$$ 合并同类项：

$$
\begin{aligned}
\log p(x \mid y)
&= -\frac{(x - m_0)^2}{2v_0} - \frac{(y - x)^2}{2v_1} + \text{const} \\
&= -\frac{x^2 - 2m_0 x}{2v_0} - \frac{x^2 - 2yx}{2v_1} + \text{const} \\
&= -\frac12\Big(\frac{1}{v_0} + \frac{1}{v_1}\Big)x^2 + \Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big)x + \text{const}.
\end{aligned}
$$

另一方面，把标准形式 $$\mathcal{N}(m, v)$$ 的指数展开，有

$$
-\frac{(x - m)^2}{2v} = -\frac{1}{2v}x^2 + \frac{m}{v}x + \text{const}.
$$

因此任何指数部分形如 $$-\frac{1}{2v}x^2 + \frac{m}{v}x + \text{const}$$ 的密度都必然是 $$\mathcal{N}(m, v)$$。对照两式的 $$x^2$$ 和 $$x$$ 系数，立即得到后验的方差和均值：

<span id="eq-16"></span>

$$
\frac{1}{v_{\text{post}}} = \frac{1}{v_0} + \frac{1}{v_1}, \qquad m_{\text{post}} = v_{\text{post}}\Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big). \tag{16}
$$

即**精度**（方差的倒数 $$1/v$$）相加，均值是按精度加权的平均。[扩散原理第 4.3 节](/deep-learning/diffusion-study/#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差) 求 $$q(x_{t-1} \mid x_t, x_0)$$ 的均值和方差，用的就是同样的配方步骤，只是系数更多。

**例子：两个温度计融合读数。** 假设你事先估计房间温度 $$x$$ 大约是 $$m_0 = 20^\circ\text{C}$$（不确定性较大，方差 $$v_0 = 4$$，精度 $$1/4 = 0.25$$）；接着用一支较准的温度计测得 $$y = 24^\circ\text{C}$$（测量噪声方差 $$v_1 = 1$$，精度 $$1/1 = 1$$）。套用[式 (16)](#eq-16)：

- **后验精度相加**：$$1/v_{\text{post}} = 0.25 + 1 = 1.25$$，于是 $$v_{\text{post}} = 0.8$$——融合后的不确定性比**两者单独任何一个都小**（$$0.8 < 1 < 4$$）；
- **后验均值按精度加权**：温度计的精度是先验的 4 倍，权重占 $$1 / 1.25 = 80\%$$，因此

  $$
  m_{\text{post}} = 0.2 \times 20 + 0.8 \times 24 = 23.2^\circ\text{C},
  $$

  自然更信任更准的那一方。若温度计噪声极大（$$v_1 \to \infty$$，精度趋于 0），后验就退回先验 $$20^\circ\text{C}$$。

#### 5.5.1 代码验证：配方闭式解与网格数值积分对比

```python
m0, v0, y, v1 = 0.0, 1.0, 2.0, 0.5
# 式 (16) 的闭式解：精度相加，均值按精度加权
v_post = 1 / (1 / v0 + 1 / v1)                    # 0.333
m_post = v_post * (m0 / v0 + y / v1)               # 1.333
# 数值验证：在 [-6, 8] 上取 20 万个格点，把“先验对数密度 + 似然对数密度”送进 softmax，
# 相当于对两个密度的乘积做离散归一化，得到每个格点的后验权重 w_i
grid = torch.linspace(-6, 8, 200001)
w = torch.softmax(-(grid - m0)**2 / (2*v0) - (y - grid)**2 / (2*v1), 0)
# Σ w_i x_i 和 Σ w_i (x_i − m_post)² 就是数值算出的后验均值和方差
print((w * grid).sum(), (w * (grid - m_post)**2).sum())   # 1.3333, 0.3333
```

### 5.6 高维高斯集中在一个“球壳”上

直觉上，高斯样本应该集中在密度最大的原点附近，但在高维时恰恰相反。$$\epsilon \sim \mathcal{N}(0, I_d)$$ 的模长平方是 $$d$$ 个独立的 $$\epsilon_i^2$$ 之和，每个的期望都是 1，所以

$$
\mathbb{E}\big[\lVert\epsilon\rVert^2\big] = d, \qquad \lVert\epsilon\rVert \approx \sqrt{d}.
$$

而且模长的标准差约为 $$1/\sqrt{2} \approx 0.71$$，不随 $$d$$ 增长。原因可以直观算出：对标准正态变量 $$\epsilon_i$$ 有 $$\mathbb{E}[\epsilon_i^4] = 3$$（和[第 5.2 节](#52-标准高斯的均值和方差)求方差一样做分部积分，取 $$u = x^3$$、$$dv = x\,e^{-x^2/2}dx$$，得到 $$\int x^4 e^{-x^2/2}dx = 3\int x^2 e^{-x^2/2}dx = 3\sqrt{2\pi}$$），故 $$\operatorname{Var}(\epsilon_i^2) = \mathbb{E}[\epsilon_i^4] - (\mathbb{E}[\epsilon_i^2])^2 = 2$$；$$d$$ 个独立项相加得 $$\operatorname{Var}(\lVert\epsilon\rVert^2) = 2d$$（标准差 $$\sqrt{2d}$$）。记 $$\lVert\epsilon\rVert^2 = d + \Delta$$，高维时 $$\Delta$$ 相对 $$d$$ 很小，一阶泰勒展开得

$$
\lVert\epsilon\rVert = \sqrt{d + \Delta} \approx \sqrt{d} + \frac{\Delta}{2\sqrt{d}},
$$

因此 $$\lVert\epsilon\rVert$$ 的标准差约为 $$\frac{\sqrt{2d}}{2\sqrt{d}} = \frac{1}{\sqrt{2}} \approx 0.71$$。也就是说，高维标准高斯样本几乎都落在半径为 $$\sqrt{d}$$ 的薄球壳上，原点附近反而几乎没有样本：

| 维度 $$d$$ | $$\lVert\epsilon\rVert$$ 的均值 | 标准差 | $$\sqrt d$$ |
|---|---|---|---|
| 2 | 1.24 | 0.65 | 1.41 |
| 64 | 7.96 | 0.71 | 8.00 |
| 4096 | 64.00 | 0.71 | 64.00 |

这解释了 [DDIM 第 7.4 节](/deep-learning/ddim/#74-噪声空间插值) 在噪声空间插值时为什么用球面插值（slerp）而不是直线插值：两个噪声直线连线的中点模长约为 $$\sqrt{d/2}$$，落在了几乎没有样本的区域。

### 5.7 联合高斯的条件分布

[第 5.5 节](#55-两个高斯相乘配方)从“先验 × 似然”出发求后验。另一种常见的情形是：两个量 $$x$$ 和 $$y$$ 一起服从一个高斯分布，观测到 $$y$$ 之后问 $$x$$ 的分布。数据是高斯时，扩散模型相邻两步的 $$x_{t-1}$$ 和 $$x_t$$、Flow Matching 里的 $$x_0$$ 和 $$x_t$$ 都是这种关系。结论是：$$x$$ 的条件分布仍是高斯，均值是 $$y$$ 的线性函数，方差与观测到的 $$y$$ 无关。

**1. 联合高斯。** 把 $$x \in \mathbb{R}^{d_x}$$ 和 $$y \in \mathbb{R}^{d_y}$$ 拼成一个向量，如果它服从[式 (12)](#eq-12) 的多维高斯，就说 $$x$$ 和 $$y$$ **联合高斯**（jointly Gaussian）：

$$
\begin{pmatrix} x \\ y \end{pmatrix} \sim \mathcal{N}\left(\begin{pmatrix} \mu_x \\ \mu_y \end{pmatrix},\ \begin{pmatrix} \Sigma_{xx} & \Sigma_{xy} \\ \Sigma_{yx} & \Sigma_{yy} \end{pmatrix}\right),
$$

其中 $$\mu_x, \mu_y$$ 是两者的均值；$$\Sigma_{xx} = \operatorname{Cov}(x)$$、$$\Sigma_{yy} = \operatorname{Cov}(y)$$ 是各自的协方差矩阵；$$\Sigma_{xy} = \operatorname{Cov}(x, y)$$ 是 $$d_x \times d_y$$ 的交叉协方差，$$\Sigma_{yx} = \Sigma_{xy}^\top$$。最常见的来源是 $$x$$ 和 $$y$$ 都是同一组独立高斯变量的线性组合，例如 $$x_0$$ 和 $$\epsilon$$ 都是高斯时的 $$x_0$$ 与 $$x_t = a_t x_0 + \sigma_t\epsilon$$。只知道 $$x$$、$$y$$ 各自是高斯还不够。

**2. 联合高斯时，不相关等价于独立。** 一般的分布中，协方差为 0 推不出独立。但如果 $$(r, y)$$ 联合高斯且 $$\operatorname{Cov}(r, y) = 0$$，协方差矩阵就是分块对角的，代入[式 (12)](#eq-12) 后行列式和指数里的二次型都拆成只含 $$r$$ 和只含 $$y$$ 的两部分，密度分解为 $$p(r)\,p(y)$$，所以两者独立。下面的推导只用到这一条。

**3. 一维情形。** 先看 $$x, y$$ 都是标量，方差为 $$\sigma_x^2, \sigma_y^2$$，协方差为 $$\sigma_{xy}$$。思路是从 $$x$$ 中减去“能由 $$y$$ 线性解释的部分”，剩下一个与 $$y$$ 独立的余量：

$$
r = x - a\,y, \qquad a = \frac{\sigma_{xy}}{\sigma_y^2}.
$$

由协方差的双线性性（[第 4.2 节](#42-方差和协方差)），$$\operatorname{Cov}(r, y) = \sigma_{xy} - a\,\sigma_y^2 = 0$$。$$r$$ 是 $$(x, y)$$ 的线性函数，所以 $$(r, y)$$ 仍然联合高斯，由上一段，$$r$$ 与 $$y$$ 独立。$$r$$ 的均值和方差是

$$
\mathbb{E}[r] = \mu_x - a\,\mu_y, \qquad
\operatorname{Var}(r) = \sigma_x^2 - 2a\,\sigma_{xy} + a^2\sigma_y^2 = \sigma_x^2 - \frac{\sigma_{xy}^2}{\sigma_y^2}.
$$

现在固定 $$y$$：$$x = a\,y + r$$ 中 $$a\,y$$ 是常数，而 $$r$$ 与 $$y$$ 独立，知道 $$y$$ 不改变 $$r$$ 的分布，它仍是 $$\mathcal{N}\big(\mathbb{E}[r], \operatorname{Var}(r)\big)$$。于是

$$
x \mid y \sim \mathcal{N}\Big(\mu_x + \frac{\sigma_{xy}}{\sigma_y^2}(y - \mu_y),\ \ \sigma_x^2 - \frac{\sigma_{xy}^2}{\sigma_y^2}\Big)
= \mathcal{N}\Big(\mu_x + \rho\,\frac{\sigma_x}{\sigma_y}(y - \mu_y),\ \ (1 - \rho^2)\,\sigma_x^2\Big),
$$

其中 $$\rho = \sigma_{xy} / (\sigma_x \sigma_y)$$ 是相关系数。

**4. 多维情形。** 把 $$a$$ 换成矩阵 $$A = \Sigma_{xy}\Sigma_{yy}^{-1}$$（$$d_x \times d_y$$），令 $$r = x - A y$$。同样有 $$\operatorname{Cov}(r, y) = \Sigma_{xy} - A\,\Sigma_{yy} = 0$$，所以 $$r$$ 与 $$y$$ 独立。把 $$r$$ 写成 $$\begin{pmatrix} I & -A \end{pmatrix}\begin{pmatrix} x \\ y \end{pmatrix}$$，由[式 (8)](#eq-8)：

$$
\operatorname{Cov}(r) = \Sigma_{xx} - A\,\Sigma_{yx} - \Sigma_{xy}A^\top + A\,\Sigma_{yy}A^\top = \Sigma_{xx} - \Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx},
$$

后三项化简后都等于 $$\Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}$$（用到 $$\Sigma_{yy}$$ 对称）。和一维时一样固定 $$y$$，得到

<span id="eq-16a"></span>

$$
x \mid y \sim \mathcal{N}\Big(\mu_x + \Sigma_{xy}\Sigma_{yy}^{-1}(y - \mu_y),\ \ \Sigma_{xx} - \Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}\Big). \tag{16a}
$$

条件协方差 $$\Sigma_{xx} - \Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}$$ 叫作 $$\Sigma_{yy}$$ 在整个协方差矩阵中的**舒尔补**（Schur complement）。[式 (16a)](#eq-16a) 可以从四个方面理解：

- **条件均值就是线性回归。** $$\mathbb{E}[x \mid y]$$ 是 $$y$$ 的线性函数，系数 $$\Sigma_{xy}\Sigma_{yy}^{-1}$$ 就是用 $$y$$ 对 $$x$$ 做最小二乘线性回归得到的系数。由[第 4.3 节](#43-条件期望)，条件期望是 MSE 意义下最优的预测；联合高斯时，这个最优预测恰好是线性的。
- **条件方差与观测值无关。** 条件协方差里没有 $$y$$：不论观测到什么值，剩下的不确定性都一样。这是高斯特有的性质。一般的分布中，有些观测值比别的更有信息量，例如[第 4.3 节](#43-条件期望)中 $$x_0 \in \{-1, 1\}$$ 的例子，$$x_t$$ 离 0 越远，$$x_0$$ 越确定。
- **观测只会减少不确定性。** 减去的 $$M = \Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}$$ 是半正定矩阵，即对任意向量 $$v$$ 都有 $$v^\top M v \ge 0$$：记 $$w = \Sigma_{yx}v$$，则 $$v^\top M v = w^\top \Sigma_{yy}^{-1} w \ge 0$$，因为正定矩阵的逆也正定。所以条件方差不超过边缘方差 $$\Sigma_{xx}$$。一维时条件方差是 $$(1 - \rho^2)\sigma_x^2$$，$$\lvert\rho\rvert$$ 越接近 1 剩下的越少；$$\Sigma_{xy} = 0$$ 时观测 $$y$$ 什么也不改变。
- **配方是它的特例。** [第 5.5 节](#55-两个高斯相乘配方)的设定可以写成 $$x \sim \mathcal{N}(m_0, v_0)$$、$$y = x + n$$，噪声 $$n \sim \mathcal{N}(0, v_1)$$ 与 $$x$$ 独立，于是 $$\sigma_{xy} = v_0$$、$$\sigma_y^2 = v_0 + v_1$$。代入一维公式，条件均值为 $$m_0 + \frac{v_0}{v_0 + v_1}(y - m_0)$$，条件方差为 $$v_0 - \frac{v_0^2}{v_0 + v_1} = \frac{v_0 v_1}{v_0 + v_1}$$，和[式 (16)](#eq-16) 相同。

**5. 例子：数据是标准高斯时，扩散模型的反向一步。** 设 $$x_0 \sim \mathcal{N}(0, I)$$。前向每一步都保持方差（$$\alpha_t + \beta_t = 1$$），所以每个 $$x_{t-1}$$ 都服从 $$\mathcal{N}(0, I)$$；又 $$x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t$$，其中 $$\epsilon_t \sim \mathcal{N}(0, I)$$ 与 $$x_{t-1}$$ 独立，所以 $$(x_{t-1}, x_t)$$ 联合高斯，且

$$
\Sigma_{xx} = \Sigma_{yy} = I, \qquad \Sigma_{xy} = \operatorname{Cov}\big(x_{t-1},\ \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t\big) = \sqrt{\alpha_t}\,I.
$$

取 $$x = x_{t-1}$$、$$y = x_t$$ 代入[式 (16a)](#eq-16a)：

$$
q(x_{t-1} \mid x_t) = \mathcal{N}\big(\sqrt{\alpha_t}\,x_t,\ (1 - \alpha_t)I\big) = \mathcal{N}\big(\sqrt{\alpha_t}\,x_t,\ \beta_t I\big).
$$

这种情况下真实的反向方差恰好是 $$\beta_t$$，即 DDPM 两种方差取法中较大的一个，见[扩散原理第 4.4 节](/deep-learning/diffusion-study/#44-从-kl-到预测噪声)末尾的补充说明。

**6. 例子：Flow Matching 一维高斯的条件期望。** 设 $$x_0 \sim \mathcal{N}(\mu, \sigma^2)$$、$$\epsilon \sim \mathcal{N}(0, 1)$$ 独立，$$x_t = (1 - t)\,x_0 + t\,\epsilon$$。$$x_0$$、$$\epsilon - x_0$$、$$x_t$$ 都是 $$(x_0, \epsilon)$$ 的线性组合，任意两个都联合高斯。由[第 4.2 节](#42-方差和协方差)的运算规则，需要的矩是

$$
\begin{aligned}
\mathbb{E}[x_t] &= (1 - t)\mu, & \operatorname{Var}(x_t) &= (1 - t)^2\sigma^2 + t^2, \\
\operatorname{Cov}(x_0, x_t) &= (1 - t)\sigma^2, & \operatorname{Cov}(\epsilon - x_0, x_t) &= t - (1 - t)\sigma^2.
\end{aligned}
$$

记 $$V_t = \operatorname{Var}(x_t)$$，观测值 $$x_t = x$$。代入一维公式：

$$
\begin{aligned}
\mathbb{E}[x_0 \mid x_t = x] &= \mu + \frac{(1 - t)\sigma^2}{V_t}\big(x - (1 - t)\mu\big), \\
\operatorname{Var}(x_0 \mid x_t = x) &= \sigma^2 - \frac{(1 - t)^2\sigma^4}{V_t} = \frac{t^2\sigma^2}{V_t}, \\
\mathbb{E}[\epsilon - x_0 \mid x_t = x] &= -\mu + \frac{t - (1 - t)\sigma^2}{V_t}\big(x - (1 - t)\mu\big).
\end{aligned}
$$

第二行就是这个例子的边缘速度场 $$u_t(x)$$（[Flow Matching 第 4.2 节](/deep-learning/flow-matching/#42-边缘速度场条件速度的条件期望)的式 (4)），[Flow Matching 第 7.1 节](/deep-learning/flow-matching/#71-最小版本一维高斯)的最小例子直接用它把噪声搬运成数据，不训练网络。第一行是这个设定下的后验均值，也可以由 Tweedie 公式得到：$$p_t = \mathcal{N}\big((1 - t)\mu, V_t\big)$$ 的 score 是 $$-\big(x - (1 - t)\mu\big)/V_t$$，代入[式 (32)](#eq-32)（$$a_t = 1 - t$$，$$\sigma_t = t$$），化简后与上式相同。

#### 5.7.1 代码验证：条件均值、条件方差与回归和分箱统计对比

```python
import torch
torch.manual_seed(0)
# (1) 矩阵公式 vs 样本上的线性回归：x 是 1 维，y 是 2 维，变量顺序 (x, y1, y2)
Sigma = torch.tensor([[2.0, 0.8, -0.5], [0.8, 1.0, 0.3], [-0.5, 0.3, 1.5]])
mu = torch.tensor([1.0, -1.0, 0.5])
z = mu + torch.randn(1_000_000, 3) @ torch.linalg.cholesky(Sigma).T   # 同第 5.3 节，采 100 万个样本
Sxy, Syy = Sigma[:1, 1:], Sigma[1:, 1:]                 # Σ_xy：[1, 2]，Σ_yy：[2, 2]
A = Sxy @ torch.linalg.inv(Syy)                         # 式 (16a) 的回归系数 Σ_xy Σ_yy⁻¹
# 条件方差（舒尔补）0.9716，明显小于边缘方差 Σ_xx = 2
print(A, Sigma[0, 0] - (A @ Sxy.T).item())              # [[0.9574, -0.5248]]，条件方差 0.9716
# 不用公式，直接在样本上做最小二乘 x ≈ A (y − μ_y) + b，最后一列全 1 对应截距 b
Y = torch.cat([z[:, 1:] - mu[1:], torch.ones(len(z), 1)], 1)
coef = torch.linalg.lstsq(Y, z[:, :1]).solution
# 系数与公式一致，截距 ≈ μ_x = 1，残差方差 ≈ 条件方差
print(coef.T, (z[:, :1] - Y @ coef).var())              # [[0.9584, -0.5250, 0.9994]]，残差方差 0.9726

# (2) Flow Matching 的一维例子：x0 ~ N(2, 0.5²)，ε ~ N(0, 1)，x_t = (1 − t) x0 + t ε
m, s, t, N = 2.0, 0.5, 0.6, 4_000_000
x0, eps = m + s * torch.randn(N), torch.randn(N)
xt = (1 - t) * x0 + t * eps
V = (1 - t) ** 2 * s ** 2 + t ** 2                      # Var(x_t) = 0.4² × 0.25 + 0.36 = 0.4
# 在 x_t = 0 和 1.5 两处各取一个窄窗口（各约 2 万个样本），统计窗口内的条件均值和方差，与闭式解比较。
# 两处的条件方差都约为 0.225，说明它与观测值无关；第三位小数的差异来自采样误差。
for x in [0.0, 1.5]:
    near = (xt - x).abs() < 0.01                        # 只保留 x_t ≈ x 的样本
    print(f"x={x}: E[x0|xt] {x0[near].mean():.3f} vs {m + (1 - t) * s**2 / V * (x - (1 - t) * m):.3f}, "
          f"E[ε−x0|xt] {(eps - x0)[near].mean():.3f} vs {-m + (t - (1 - t) * s**2) / V * (x - (1 - t) * m):.3f}, "
          f"Var[x0|xt] {x0[near].var():.3f} vs {s**2 * t**2 / V:.3f}")
# x=0.0: E[x0|xt] 1.801 vs 1.800, E[ε−x0|xt] -3.001 vs -3.000, Var[x0|xt] 0.222 vs 0.225
# x=1.5: E[x0|xt] 2.176 vs 2.175, E[ε−x0|xt] -1.128 vs -1.125, Var[x0|xt] 0.224 vs 0.225
```

## 6. 变量替换与 Jacobian

对一个随机变量做变换后，新变量的分布是什么？例如 Normalizing Flow 用一个可逆网络把高斯噪声变成图像，就需要知道变换后图像的概率密度。本节给出这个问题的通用公式。

**1. 一维。** 设 $$x = f(z)$$，$$f$$ 单调递增且可导。$$x \le a$$ 当且仅当 $$z \le f^{-1}(a)$$，所以两者的累积分布函数（[第 3.1 节](#31-概率质量概率密度和累积分布)）相等：$$F_x(a) = F_z\big(f^{-1}(a)\big)$$。两边对 $$a$$ 求导，由链式法则和反函数求导：

$$
p_x(x) = p_z\big(f^{-1}(x)\big)\,\frac{d f^{-1}(x)}{dx} = \frac{p_z(z)}{f'(z)}, \qquad z = f^{-1}(x).
$$

$$f$$ 单调递减时导数为负，不等号方向也反过来，结果多一个负号。两种情况合起来，就是除以 $$\lvert f'(z)\rvert$$。

**2. 多维。** 一维的导数换成 **Jacobian 矩阵** $$J = \partial f(z) / \partial z$$：第 $$i$$ 行第 $$j$$ 列是 $$\partial f_i / \partial z_j$$。它给出 $$f$$ 在 $$z$$ 附近的线性近似 $$f(z + \delta) \approx f(z) + J\delta$$。一个线性变换把体积放大的倍数是它的行列式的绝对值 $$\lvert\det J\rvert$$，例如二维时，单位正方形经过 $$J$$ 变成一个平行四边形，面积是 $$\lvert\det J\rvert$$。设 $$z$$ 的密度为 $$p_z$$，$$x = f(z)$$，$$f$$ 可逆且可导，则 $$x$$ 的密度是

<span id="eq-17"></span>

$$
p_x(x) = p_z\big(f^{-1}(x)\big)\,\Big\lvert \det \frac{\partial f^{-1}(x)}{\partial x} \Big\rvert = p_z(z)\,\Big\lvert \det \frac{\partial f(z)}{\partial z} \Big\rvert^{-1}. \tag{17}
$$

直观理解是概率质量守恒：$$f$$ 把 $$z$$ 附近的一小块体积放大了 $$\lvert\det J\rvert$$ 倍，同样多的概率摊在更大的体积上，密度就要除以这个倍数。一维时 $$\det J$$ 就是导数 $$f'(z)$$。

**3. 例子：线性变换。** $$z \sim \mathcal{N}(0, I)$$，$$x = Az$$。由 [式 (17)](#eq-17)：

$$
p_x(x) = \frac{p_z(A^{-1}x)}{\lvert\det A\rvert},
$$

代入标准高斯的密度：指数部分是 $$-\frac12 (A^{-1}x)^\top(A^{-1}x) = -\frac12 x^\top (AA^\top)^{-1} x$$，分母是 $$(2\pi)^{d/2}\lvert\det A\rvert = (2\pi)^{d/2}\lvert AA^\top\rvert^{1/2}$$。对照[式 (12)](#eq-12)，结果正是 $$\mathcal{N}(0, AA^\top)$$。这也验证了[第 5.2 节](#52-标准高斯的均值和方差)的结论：$$x = \mu + L\epsilon$$ 的密度是 $$\mathcal{N}(\mu, \Sigma)$$，[式 (12)](#eq-12) 中的归一化因子 $$\lvert\Sigma\rvert^{1/2} = \lvert\det L\rvert$$ 正是 Jacobian 带来的。

**4. 例子：非线性变换。** $$z \sim \mathcal{N}(0, 1)$$，$$x = e^z$$。此时 $$f'(z) = e^z = x$$，所以

$$
p_x(x) = \frac{\varphi(\log x)}{x},
$$

即对数正态分布。

### 6.1 代码验证：变量替换公式与 PyTorch 对数正态密度对比

```python
x = torch.tensor(1.7)
# 变量替换公式 p_x(x) = φ(log x) / x：先算标准正态在 log x 处的密度，再除以 Jacobian 因子 f'(z) = e^z = x
p_formula = torch.distributions.Normal(0., 1.).log_prob(torch.log(x)).exp() / x
p_true = torch.distributions.LogNormal(0., 1.).log_prob(x).exp()   # PyTorch 内置的对数正态密度
print(p_formula, p_true)                           # 都是 0.2039
```

这个公式是 Normalizing Flow 的全部基础：用一串可逆网络 $$f$$ 把高斯变成数据，用 [式 (17)](#eq-17) 精确计算 $$\log p_x(x)$$ 并做最大似然。它的连续时间版本就是 [Flow Matching 第 3.2 节的连续性方程](/deep-learning/flow-matching/#32-连续性方程)。

## 7. 信息论：熵、交叉熵与 KL 散度

训练生成模型，本质上是让模型分布 $$q$$ 接近数据分布 $$p$$，这需要一个衡量“两个分布差多少”的量，信息论提供了这类工具。本节从熵讲起（7.1），再集中讲最常用的 KL 散度（7.2：定义与性质、前向与反向 KL 的差异、两个高斯之间的闭式解），最后介绍对称有界的 JS 散度（7.3），原始 GAN（generative adversarial network）的训练目标就与它有关（见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）。

### 7.1 熵和交叉熵

一个事件的概率越小，它发生时带来的“信息量”越大，定义为 $$-\log p(x)$$。取对数是为了让独立事件的信息量可以相加：两个独立事件同时发生的概率是 $$p_1 p_2$$，信息量是 $$-\log(p_1 p_2) = -\log p_1 - \log p_2$$。对数以 2 为底时单位是 bit，以 $$e$$ 为底时单位是 nats（1 nat ≈ 1.44 bit）；本站的公式和代码默认用自然对数。信息量的期望就是分布的**熵**：

<span id="eq-18"></span>

$$
H(p) = -\mathbb{E}_{x \sim p}[\log p(x)]. \tag{18}
$$

熵衡量分布的不确定性：均匀分布的熵最大，确定性分布的熵为 0。

**交叉熵**（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)）是“数据来自 $$p$$，却用 $$q$$ 来编码”时的平均信息量：

<span id="eq-19"></span>

$$
H(p, q) = -\mathbb{E}_{x \sim p}[\log q(x)]. \tag{19}
$$

**例子：用二进制编码长度理解熵、交叉熵与 KL 散度。** 以 2 为底取对数时，$$-\log_2 p(x)$$ 正好是传递事件 $$x$$ 所需的最优二进制编码比特数。假设天气有 4 种情况，真实概率分布为 $$p = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$$：

- **熵 $$H(p)$$**：按真实概率 $$p$$ 设计最优编码（分别用 1、2、3、3 bit），平均每次传达天气需要

  $$
  H(p) = \tfrac12 \times 1 + \tfrac14 \times 2 + \tfrac18 \times 3 + \tfrac18 \times 3 = 1.75\text{ bit}.
  $$

- **交叉熵 $$H(p, q)$$**：如果你误以为四种天气等概率，即用 $$q = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$$ 来设计编码（全都用 $$-\log_2(1/4) = 2\text{ bit}$$），在真实天气 $$p$$ 下平均每次要花

  $$
  H(p, q) = (\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18) \times 2 = 2.00\text{ bit}.
  $$

- **KL 散度 $$\mathrm{KL}(p \,\Vert\, q) = H(p, q) - H(p)$$**（定义和性质见[第 7.2 节](#72-kl-散度)）：用错分布 $$q$$ 导致每次平均多浪费的比特数，即 $$2.00 - 1.75 = 0.25\text{ bit}$$。这也能直观说明为什么 KL 散度永远 $$\ge 0$$——用任何错误的编码方案都不可能比真实分布的最优编码更省。

分类任务的交叉熵损失就是这个量：$$p$$ 是 one-hot 的真实标签，$$q$$ 是模型输出的 softmax 概率（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）。此时求和中只有正确类别 $$y$$ 一项不为 0：

$$
H(p, q) = -\log q(y),
$$

即正确类别的负对数概率。

### 7.2 KL 散度

#### 7.2.1 定义与基本性质

**KL 散度**衡量用 $$q$$ 近似 $$p$$ 时多付出的信息量 [[7]](#ref-7)，它等于交叉熵减去熵：

<span id="eq-20"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{x \sim p}\Big[\log\frac{p(x)}{q(x)}\Big] = H(p, q) - H(p). \tag{20}
$$

它有三条性质：

1. **非负**：$$\mathrm{KL}(p \,\Vert\, q) \ge 0$$，当且仅当 $$p = q$$ 时等于 0（证明见 [第 9.1 节](#91-jensen-不等式)）。
2. **不对称**：一般 $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$，所以它不是距离。
3. **与交叉熵只差一个常数**：$$H(p)$$ 由数据决定，和模型无关。所以最小化交叉熵 $$H(p, q)$$ 和最小化 $$\mathrm{KL}(p \,\Vert\, q)$$ 是一回事。

下面的交互图把[式 (20)](#eq-20) 拆开来看：期望里每个 $$x$$ 的贡献是 $$p(x)\log\frac{p(x)}{q(x)}$$，画在下半部分，它和 0 线围成的净面积就是 $$\mathrm{KL}(p \,\Vert\, q)$$。$$p > q$$ 的地方贡献为正，$$q > p$$ 的地方贡献为负，但正的部分总是更多，所以净面积 $$\ge 0$$（性质 1）；只有两条曲线完全重合时，每一点的贡献都是 0，KL 才等于 0。图里同时给出反过来的 $$\mathrm{KL}(q \,\Vert\, p)$$，可以看到两者一般不相等（性质 2）。

<figure class="viz-figure">
<div class="viz" data-viz="kl-basic"><p class="viz-fallback">这里是一个演示 KL 散度定义的交互图，需要启用 JavaScript 才能显示。结论见上方正文。</p></div>
<figcaption>KL 散度的逐点贡献：上图是固定的 p(x) 和可调的 q(x)，下图是 p(x) log(p(x)/q(x))，紫色是正贡献，红色是负贡献，净面积就是 KL(p‖q)。可以切换 P、Q 的形状（单峰或双峰），在上图左右拖动或用滑块平移 Q、改变它的宽度；“让 Q 与 P 重合”把 KL 降到 0。</figcaption>
</figure>

一个直接的推论：在只有 $$K$$ 个取值的分布里，均匀分布 $$u(x) = 1/K$$ 的熵最大。因为

$$
\mathrm{KL}(p \,\Vert\, u) = \sum_x p(x)\log\frac{p(x)}{1/K} = \log K - H(p) \ge 0,
$$

所以 $$H(p) \le \log K$$，只有 $$p = u$$ 时取等号。[第 7.1 节](#71-熵和交叉熵)说的“均匀分布的熵最大”就是这个意思。

**代码验证：熵、交叉熵与 KL 散度的关系及不对称性**

```python
p = torch.tensor([0.5, 0.25, 0.25]); q = torch.tensor([0.4, 0.4, 0.2])
# 按定义计算熵、交叉熵和前向 KL（log 是自然对数，单位 nats）
H  = -(p * p.log()).sum()
CE = -(p * q.log()).sum()
KL = (p * (p / q).log()).sum()
print(CE, H + KL)                                  # 都是 1.0896：H(p, q) = H(p) + KL(p‖q)
print(KL, (q * (q / p).log()).sum())               # 0.0499 vs 0.0541：KL(p‖q) ≠ KL(q‖p)
```

<span id="73-前向-kl-与反向-kl"></span>

#### 7.2.2 前向 KL 与反向 KL

由于 KL 不对称，“用 $$q$$ 拟合 $$p$$”时把哪个分布放在前面，结果会完全不同。用一个简单的分布 $$q$$（例如单个高斯）去拟合复杂的 $$p$$（例如双峰）时：

- **前向 KL** $$\mathrm{KL}(p \,\Vert\, q)$$：期望在 $$p$$ 下取。凡是 $$p > 0$$ 而 $$q \approx 0$$ 的地方，$$\log(p/q)$$ 会非常大，所以 $$q$$ 必须**覆盖** $$p$$ 的所有区域（mode covering），结果是一个很宽、横跨两个峰的高斯。最大似然训练就是在最小化前向 KL（[第 8 节](#8-最大似然估计)）。
- **反向 KL** $$\mathrm{KL}(q \,\Vert\, p)$$：期望在 $$q$$ 下取。$$q$$ 只要在自己有质量的地方和 $$p$$ 吻合就行，可以完全忽略 $$p$$ 的其他峰，结果是**锁定**其中一个峰（mode seeking）。VAE 的变分推断、[实时视频扩散](/deep-learning/fast-video-diffusion/) 中的 DMD 最小化的都是反向 KL，后者因此生成清晰但多样性偏低。

<figure class="viz-figure">
<div class="viz" data-viz="kl"><p class="viz-fallback">这里是一个前向 KL 与反向 KL 的交互对比图，需要启用 JavaScript 才能显示。静态对比结论见上方正文。</p></div>
<figcaption>交互式对比前向 KL（mode covering）与反向 KL（mode seeking）：切换目标分布预设、拖动滑块或在图上左右拖动调节单高斯 q(x) = N(μ, σ²)，也可以点击按钮观察梯度下降分别收敛到两个方向的最优解。</figcaption>
</figure>

<span id="74-两个高斯之间的-kl"></span>

#### 7.2.3 两个高斯之间的 KL

VAE 的正则项、扩散模型 ELBO 中的每一项，都是两个高斯之间的 KL。它有闭式解，下面分一维和多维推导。

**1. 一维情形**，$$p = \mathcal{N}(\mu_1, \sigma_1^2)$$，$$q = \mathcal{N}(\mu_2, \sigma_2^2)$$ [[8]](#ref-8)。把 [式 (11)](#eq-11) 代入对数比：

$$
\log\frac{p(x)}{q(x)} = \log\frac{\sigma_2}{\sigma_1} - \frac{(x - \mu_1)^2}{2\sigma_1^2} + \frac{(x - \mu_2)^2}{2\sigma_2^2}.
$$

对 $$x \sim p$$ 求期望，逐项计算。第二项中 $$\mathbb{E}_p[(x - \mu_1)^2] = \sigma_1^2$$，所以该项为 $$-\frac12$$。第三项在括号内加减 $$\mu_1$$ 后展开平方：

$$
\begin{aligned}
\mathbb{E}_p\big[(x - \mu_2)^2\big]
&= \mathbb{E}_p\Big[\big((x - \mu_1) + (\mu_1 - \mu_2)\big)^2\Big] \\
&= \underbrace{\mathbb{E}_p\big[(x - \mu_1)^2\big]}_{\sigma_1^2} + 2(\mu_1 - \mu_2)\underbrace{\mathbb{E}_p[x - \mu_1]}_{0} + (\mu_1 - \mu_2)^2 \\
&= \sigma_1^2 + (\mu_1 - \mu_2)^2.
\end{aligned}
$$

把三项代回 $$\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_p\big[\log\frac{p(x)}{q(x)}\big]$$ 合并即得：

<span id="eq-21"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12. \tag{21}
$$

**2. 多维情形**，$$p = \mathcal{N}(\mu_1, \Sigma_1)$$，$$q = \mathcal{N}(\mu_2, \Sigma_2)$$。把 [式 (12)](#eq-12) 代入对数比：

$$
\begin{aligned}
\log\frac{p(x)}{q(x)}
&= \frac12\log\frac{\lvert\Sigma_2\rvert}{\lvert\Sigma_1\rvert} - \frac12 (x - \mu_1)^\top\Sigma_1^{-1}(x - \mu_1) \\
&\quad + \frac12 (x - \mu_2)^\top\Sigma_2^{-1}(x - \mu_2).
\end{aligned}
$$

后两项的期望需要二次型期望公式 [式 (40)](#eq-40)（证明见 [第 12.3 节](#123-二次型的期望)）：若 $$x$$ 的均值为 $$m$$、协方差为 $$\Sigma$$，则

$$
\mathbb{E}\big[(x - c)^\top A (x - c)\big] = \operatorname{tr}(A\Sigma) + (m - c)^\top A (m - c).
$$

对 $$x \sim p$$（均值 $$\mu_1$$、协方差 $$\Sigma_1$$）分别代入：

- 第二项取 $$A = \Sigma_1^{-1}$$，$$c = \mu_1$$，得 $$\operatorname{tr}(\Sigma_1^{-1}\Sigma_1) = \operatorname{tr}(I) = d$$；
- 第三项取 $$A = \Sigma_2^{-1}$$，$$c = \mu_2$$，得 $$\operatorname{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_1 - \mu_2)^\top\Sigma_2^{-1}(\mu_1 - \mu_2)$$。

合起来：

<span id="eq-22"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \frac12\Big[\log\frac{\lvert\Sigma_2\rvert}{\lvert\Sigma_1\rvert} - d + \operatorname{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_2 - \mu_1)^\top\Sigma_2^{-1}(\mu_2 - \mu_1)\Big]. \tag{22}
$$

$$d = 1$$ 时它退化为 [式 (21)](#eq-21)。

**3. VAE 用到的特例**：$$q = \mathcal{N}(0, I)$$，$$p = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$$。此时 $$\mu_2 = 0, \Sigma_2 = I$$，而对角阵 $$\Sigma_1 = \operatorname{diag}(\sigma_1^2, \dots, \sigma_d^2)$$ 满足 $$\log\lvert\Sigma_1\rvert = \sum_j \log\sigma_j^2$$、$$\operatorname{tr}(\Sigma_1) = \sum_j \sigma_j^2$$、$$\mu^\top\mu = \sum_j \mu_j^2$$，代入[式 (22)](#eq-22) 即化简为各维度之和：

<span id="eq-23"></span>

$$
\mathrm{KL} = \frac12\sum_{j=1}^{d}\big(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2\big). \tag{23}
$$

**4. 代码验证：高斯 KL 闭式解与 PyTorch 内置计算对比**

```python
D = torch.distributions
# 一维高斯 KL 的闭式解，式 (21)。D.Normal(m, s) 的第二个参数是标准差 σ，不是方差。
m1, s1, m2, s2 = 0.3, 0.7, -0.5, 1.3
kl = math.log(s2 / s1) + (s1**2 + (m1 - m2)**2) / (2 * s2**2) - 0.5
print(kl, D.kl_divergence(D.Normal(m1, s1), D.Normal(m2, s2)))       # 0.4534 两者相等

# VAE 的编码器通常输出 logvar = log σ²（数值更稳定，也不用限制正负）：
# 方差是 logvar.exp()，标准差是 (0.5 * logvar).exp()。代入式 (23)：
mu, logvar = torch.tensor([0.5, -1.0, 0.2]), torch.tensor([-0.3, 0.4, 0.0])
kl_vae = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum()
kl_torch = D.kl_divergence(D.Normal(mu, (0.5 * logvar).exp()), D.Normal(0., 1.)).sum()
print(kl_vae, kl_torch)   # 都是 0.7113
```

<span id="75-js-散度"></span>

### 7.3 JS 散度

KL 不对称，并且两个分布不重叠时会变成无穷大。JS 散度把两个分布都和它们的平均 $$m = \frac12(p + q)$$ 比较，得到一个对称、有界的量：

<span id="eq-24"></span>

$$
\mathrm{JS}(p \,\Vert\, q) = \frac12\mathrm{KL}(p \,\Vert\, m) + \frac12\mathrm{KL}(q \,\Vert\, m), \qquad 0 \le \mathrm{JS} \le \log 2. \tag{24}
$$

**两个界的来历。** JS 是两个 KL 的平均，所以非负，$$p = q$$ 时为 0。上界来自 $$m = \frac12(p + q) \ge \frac12 p$$：于是 $$\log\frac{p}{m} \le \log 2$$，$$\mathrm{KL}(p \,\Vert\, m) = \mathbb{E}_p\big[\log\frac{p}{m}\big] \le \log 2$$，同理 $$\mathrm{KL}(q \,\Vert\, m) \le \log 2$$。所以 JS 永远不会是无穷大。当 $$p$$ 和 $$q$$ 完全不重叠时（$$p > 0$$ 的地方 $$q = 0$$，反之亦然），$$p$$ 所在之处 $$m = p/2$$，两个 KL 都恰好等于 $$\log 2$$。

原始 GAN 在判别器最优时，生成器优化的正是 JS 散度。当 $$p$$ 和 $$q$$ 几乎不重叠时，JS 恒为 $$\log 2$$，不随生成分布的移动而变化，生成器得不到梯度（见[GAN 第 3.8 节](/deep-learning/generative-models-2-gan/#38-训练中的难点)）。这是 WGAN（Wasserstein GAN）改用 Wasserstein 距离的原因，见 [GAN 第 3.4 节](/deep-learning/generative-models-2-gan/#34-全局最优生成器的目标是-js-散度) 和 [第 5.2 节](/deep-learning/generative-models-2-gan/#52-wgan-和-wgan-gp)。

## 8. 最大似然估计

有了数据和一个带参数的模型，如何选择参数？最常用的原则是**最大似然估计**（MLE）：选让观测数据出现概率最大的参数。本节先给出定义（8.1），再一步步推导它为什么等价于最小化前向 KL 散度（8.2），最后说明常见的损失函数都是它的特例（8.3）。

### 8.1 定义

给定独立同分布的数据 $$x_1, \dots, x_n$$ 和模型 $$p_\theta(x)$$，所有数据的联合概率是各自概率的连乘 $$\prod_{i=1}^n p_\theta(x_i)$$。由于 $$\log$$ 严格单调递增，最大化连乘等价于最大化它的对数（同时把连乘化为连加，避免大量小于 1 的概率相乘导致数值下溢）：

<span id="eq-25"></span>

$$
\theta^* = \arg\max_\theta \sum_{i=1}^{n}\log p_\theta(x_i). \tag{25}
$$

### 8.2 MLE 等价于最小化前向 KL

[式 (25)](#eq-25) 是对训练样本求和，KL 散度是对分布求期望，两者看起来不是一回事。把它们连起来要四步：先把求和换成平均；再把平均按取值分组，写成“按频率加权”的求和；然后认出这正是一个交叉熵；最后用大数定律把频率换成真实概率。

**第 1 步：把和换成平均。** 给目标乘以正数 $$\frac1n$$，每个 $$\theta$$ 的目标值按同一个比例缩小，谁大谁小不变，所以最优解不变：

$$
\arg\max_\theta \sum_{i=1}^{n}\log p_\theta(x_i) = \arg\max_\theta \frac1n\sum_{i=1}^{n}\log p_\theta(x_i).
$$

平均对数似然和样本数无关，不同大小的数据集可以直接比较。

**第 2 步：按取值分组。** 先看 $$x$$ 只取有限个值的情形，图片的像素值就是这样（见[生成模型概览第 3.1 节](/deep-learning/generative-models/#31-一张图片的概率是什么)）。样本里会有重复的值：记值 $$x$$ 在 $$n$$ 个样本里出现了 $$n_x$$ 次，$$\sum_x n_x = n$$。把相同的项合并：

<span id="eq-25a"></span>

$$
\begin{aligned}
\frac1n\sum_{i=1}^{n}\log p_\theta(x_i)
&= \frac1n\sum_{x} n_x\log p_\theta(x) \\
&= \sum_{x}\hat p_{\text{data}}(x)\log p_\theta(x),
\end{aligned} \tag{25a}
$$

其中 $$\hat p_{\text{data}}(x) = n_x / n$$。左边对样本求和，中间和右边对所有可能的取值求和，没出现过的值 $$n_x = 0$$，不贡献。这一步只是重新分组，严格相等。$$\hat p_{\text{data}}$$ 叫**经验分布**（empirical distribution）：每个值的概率就是它在样本里出现的频率。它非负、总和为 1，是一个真正的概率分布。

**第 3 步：认出交叉熵。** 对照[式 (19)](#eq-19)，[式 (25a)](#eq-25a) 的右边正是 $$-H(\hat p_{\text{data}}, p_\theta)$$。再用[式 (20)](#eq-20) 把交叉熵拆成熵加 KL：$$H(\hat p_{\text{data}}, p_\theta) = H(\hat p_{\text{data}}) + \mathrm{KL}(\hat p_{\text{data}} \,\Vert\, p_\theta)$$，其中 $$H(\hat p_{\text{data}})$$ 只由样本决定，与 $$\theta$$ 无关。于是

<span id="eq-25b"></span>

$$
\begin{aligned}
\theta^*
&= \arg\max_\theta \sum_x \hat p_{\text{data}}(x)\log p_\theta(x) \\
&= \arg\min_\theta H(\hat p_{\text{data}}, p_\theta) \\
&= \arg\min_\theta \mathrm{KL}(\hat p_{\text{data}} \,\Vert\, p_\theta).
\end{aligned} \tag{25b}
$$

这个结论对有限的 $$n$$ 就精确成立，没有用到任何极限：**最大似然就是让模型分布尽量接近经验分布**。

**第 4 步：大数定律把经验分布换成真实分布。** 经验分布只是真实分布的近似，样本越多越准。对一个固定的值 $$x$$，定义指示变量 $$\mathbb{1}[x_i = x]$$：第 $$i$$ 个样本等于 $$x$$ 时为 1，否则为 0。频率就是这些指示变量的平均：

$$
\hat p_{\text{data}}(x) = \frac{n_x}{n} = \frac1n\sum_{i=1}^{n}\mathbb{1}[x_i = x].
$$

样本 $$x_i$$ 独立地从 $$p_{\text{data}}$$ 中采出，所以每个指示变量是一次伯努利试验，均值是 $$p_{\text{data}}(x)$$，方差是 $$p_{\text{data}}(x)\big(1 - p_{\text{data}}(x)\big)$$。按[第 4.4 节](#44-蒙特卡洛估计)的推导，它们的平均 $$\hat p_{\text{data}}(x)$$ 的期望就是 $$p_{\text{data}}(x)$$，方差是 $$p_{\text{data}}(x)\big(1 - p_{\text{data}}(x)\big)/n$$，随 $$n$$ 增大趋于 0，也就是 $$\hat p_{\text{data}}(x)$$ 越来越集中在 $$p_{\text{data}}(x)$$ 附近。这就是**大数定律**：独立同分布的随机变量，样本平均收敛到期望，

$$
\hat p_{\text{data}}(x) \xrightarrow{n\to\infty} p_{\text{data}}(x).
$$

代回[式 (25a)](#eq-25a)：

$$
\begin{aligned}
\frac1n\sum_{i=1}^{n}\log p_\theta(x_i) &= \sum_x \hat p_{\text{data}}(x)\log p_\theta(x) \\
&\xrightarrow{n\to\infty} \sum_x p_{\text{data}}(x)\log p_\theta(x) \\
&= \mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)] = -H(p_{\text{data}}, p_\theta).
\end{aligned}
$$

期望的定义本来就是“按真实概率加权的平均”，样本平均是“按样本频率加权的平均”，频率趋于概率，两者也就趋于一致。$$x$$ 取连续值时，样本几乎不会重复，没法按取值分组，但结论相同：$$\log p_\theta(x_1), \dots, \log p_\theta(x_n)$$ 本身就是一组独立同分布的随机变量，它们的平均直接按大数定律收敛到期望，这正是[式 (10)](#eq-10) 的蒙特卡洛估计。

**把真实分布下的期望和 KL 连起来。** 对真实分布重复第 3 步，按定义把前向 KL 散度拆成两项（即[式 (20)](#eq-20)）：

$$
\mathrm{KL}(p_{\text{data}} \,\Vert\, p_\theta)
= \mathbb{E}_{x \sim p_{\text{data}}}\!\left[\log\frac{p_{\text{data}}(x)}{p_\theta(x)}\right]
= \underbrace{\mathbb{E}_{x \sim p_{\text{data}}}[\log p_{\text{data}}(x)]}_{-H(p_{\text{data}})，\text{与 }\theta\text{ 无关}} - \mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)].
$$

第一项只依赖未知的真实分布、对 $$\theta$$ 是常数（求导为 0），因此最大化期望对数似然与最小化前向 KL 散度严格等价：

<span id="eq-26"></span>

$$
\begin{aligned}
\arg\max_\theta \mathbb{E}_{p_{\text{data}}}[\log p_\theta(x)]
&= \arg\min_\theta H(p_{\text{data}}, p_\theta) \\
&= \arg\min_\theta \mathrm{KL}(p_{\text{data}} \,\Vert\, p_\theta).
\end{aligned} \tag{26}
$$

**数值例子。** 取只有两个像素的二值图，一共 4 种图：真实分布是 00、11 各 0.4，01、10 各 0.1。设 10 个训练样本恰好是 00 四次、11 四次、01 和 10 各一次，模型给四种图的概率记作 $$q_{00}, q_{01}, q_{10}, q_{11}$$。按[式 (25a)](#eq-25a)，

$$
\frac{1}{10}\big(4\log q_{00} + 4\log q_{11} + \log q_{01} + \log q_{10}\big)
= 0.4\log q_{00} + 0.4\log q_{11} + 0.1\log q_{01} + 0.1\log q_{10}.
$$

右边的系数就是经验分布 $$\hat p_{\text{data}}$$。这 10 个样本的频率恰好等于真实概率；一般不会恰好相等，但样本越多越接近。

- **每个像素独立、为 1 的概率都是 0.5**：四个 $$q$$ 都是 0.25，平均对数似然是 $$\ln 0.25 = -1.386$$ nats。经验分布的熵是 $$H(\hat p_{\text{data}}) = -(2\times 0.4\ln 0.4 + 2\times 0.1\ln 0.1) = 1.194$$ nats，所以 $$\mathrm{KL}(\hat p_{\text{data}} \,\Vert\, q) = 1.3863 - 1.1936 = 0.193$$ nats。
- **$$q = \hat p_{\text{data}}$$**：平均对数似然是 $$-1.194$$ nats，KL 为 0，在所有模型里最大。

**两点推论。**

1. **最优解在哪里。** KL 非负，只在两个分布相等时为 0（[第 7.2.1 节](#721-定义与基本性质)）。所以模型足够灵活、数据足够多时，MLE 的解就是 $$p_\theta = p_{\text{data}}$$。
2. **有限数据下会过拟合。** 由[式 (25b)](#eq-25b)，有限数据时 MLE 追的是经验分布 $$\hat p_{\text{data}}$$，不是 $$p_{\text{data}}$$。如果模型灵活到能任意分配概率，最优解就是 $$p_\theta = \hat p_{\text{data}}$$：概率全部放在训练样本上，没见过的值概率为 0。对生成模型来说，这就是“背下训练集”，采样只能复现训练图。实际中靠有限的模型容量、网络结构带来的平滑性和正则化，模型才会把概率分给训练样本附近、没见过的值。

这也解释了为什么即使不知道 $$p_{\text{data}}(x)$$ 的解析表达式，只凭训练集采样就能最小化它到 $$p_\theta$$ 的前向 KL 散度：未知项被隔离成了常数。

#### 8.2.1 代码验证：平均对数似然等于经验分布下的负交叉熵

```python
torch.manual_seed(0)
# 四种两像素图按 00、01、10、11 编号；p_data 是真实分布，q 是随意取的一个模型分布
p_data = torch.tensor([0.4, 0.1, 0.1, 0.4]); q = torch.tensor([0.5, 0.1, 0.1, 0.3])
for n in [10, 1_000, 100_000]:
    x = torch.multinomial(p_data, n, replacement=True)     # n 个样本的编号
    p_hat = torch.bincount(x, minlength=4) / n              # 经验分布：每个编号出现的频率
    # 第一列直接对样本求平均对数似然，第二列按式 (25a) 用频率加权求和。
    # 两者对每个 n 都相等（第 2 步是严格的）；n 增大时趋于最后一行的期望（第 4 步）。
    print(n, q.log()[x].mean(), (p_hat * q.log()).sum())   # 两列相等：-1.270、-1.221、-1.218
print((p_data * q.log()).sum())                             # 极限 Σ p_data log q = -1.219
```

### 8.3 常用损失都是负对数似然

把网络的输出看成某个分布的参数，这个分布下的负对数似然就是常用的损失：

| 假设模型输出的分布 | 负对数似然（去掉常数） | 对应的损失 |
|---|---|---|
| 高斯 $$\mathcal{N}(\hat y, \sigma^2 I)$$，$$\sigma$$ 固定 | $$\frac{1}{2\sigma^2}\lVert y - \hat y\rVert^2$$ | MSE |
| 伯努利，$$P(y = 1) = \hat p$$ | $$-\big[y\log\hat p + (1 - y)\log(1 - \hat p)\big]$$ | BCE（binary cross-entropy） |
| 类别分布，$$P(y = k) = \operatorname{softmax}(\text{logits})_k$$ | $$-\log\hat p_y$$ | 交叉熵 |

例如一维高斯 $$\mathcal{N}(\mu, \sigma^2)$$，由[式 (11)](#eq-11)，平均对数似然是

$$
\frac1n\sum_{i=1}^n \log p(x_i) = -\frac{1}{2\sigma^2}\cdot\frac1n\sum_{i=1}^n (x_i - \mu)^2 - \frac12\log(2\pi\sigma^2).
$$

对 $$\mu$$ 求导并令其为 0，得到 $$\hat\mu = \frac1n\sum_i x_i$$，即样本均值。把 $$\hat\mu$$ 代回，记 $$v = \sigma^2$$、$$S = \frac1n\sum_i (x_i - \hat\mu)^2$$，目标变成 $$-\frac{S}{2v} - \frac12\log(2\pi v)$$；对 $$v$$ 求导得 $$\frac{S}{2v^2} - \frac{1}{2v} = 0$$，所以 $$\hat\sigma^2 = S$$。注意分母是 $$n$$ 而不是 $$n - 1$$：MLE 的方差估计平均略偏小（$$\mathbb{E}[\hat\sigma^2] = \frac{n-1}{n}\sigma^2$$），样本多时差别可以忽略。VAE 解码器用 MSE 还是 BCE 作为重建损失，取决于假设像素服从高斯还是伯努利分布（[VAE 第 4.3 节](/deep-learning/generative-models-1-vae/#43-vae-损失的最终形式)）。

#### 8.3.1 代码验证：手写伯努利负对数似然与 PyTorch BCE 等价

```python
logits, y = torch.randn(10), torch.randint(0, 2, (10,)).float()
p = torch.sigmoid(logits)                          # 把任意实数压成伯努利概率 p̂ ∈ (0, 1)
bce = -(y * p.log() + (1 - y) * (1 - p).log()).mean()   # 按上表手算负对数似然
# 实际训练应优先用 binary_cross_entropy_with_logits：它直接由 logits 稳定地算对数，
# 避免 p 接近 0 或 1 时 log(0) 溢出
print(bce, torch.nn.functional.binary_cross_entropy_with_logits(logits, y))   # 相等
```

## 9. Jensen 不等式与 ELBO

[第 3.2 节](#32-联合边缘和条件分布) 提到，latent 变量模型的似然 $$\log p_\theta(x)$$ 包含一个积不出来的积分，无法直接做最大似然。本节先介绍 Jensen 不等式（9.1），再用它给对数似然找一个可以计算的下界，即 ELBO（9.2）。VAE 和扩散模型都通过最大化 ELBO 来训练。

### 9.1 Jensen 不等式

Jensen 不等式描述凹函数（如 $$\log$$）与期望的关系：函数的期望不超过期望的函数。

<span id="eq-27"></span>

$$
\mathbb{E}[\log X] \le \log\mathbb{E}[X]. \tag{27}
$$

直观上，凹函数的弦在曲线下方，所以“先平均再取 log”比“先取 log 再平均”大。一般地，对任意凹函数 $$f$$ 有 $$\mathbb{E}[f(X)] \le f(\mathbb{E}[X])$$；对凸函数（例如 $$x^2$$、$$-\log x$$）不等号反向。$$f$$ 严格凹（例如 $$\log$$）时，等号只在 $$X$$ 是常数时成立。

**数值例子。** $$X$$ 等概率取 1 或 4。$$\mathbb{E}[\log X] = \frac12(\log 1 + \log 4) = 0.693$$，而 $$\log\mathbb{E}[X] = \log 2.5 = 0.916$$，前者更小。换成凸函数 $$x^2$$：$$\mathbb{E}[X^2] = 8.5 \ge (\mathbb{E}[X])^2 = 6.25$$，两者之差正是方差 2.25（[式 (6)](#eq-6)）。

**用它证明 KL 非负：**

$$
\begin{aligned}
-\mathrm{KL}(p \,\Vert\, q)
&= \mathbb{E}_p\Big[\log\frac{q(x)}{p(x)}\Big] \\
&\le \log\mathbb{E}_p\Big[\frac{q(x)}{p(x)}\Big] \\
&= \log\int q(x)\,dx = \log 1 = 0.
\end{aligned}
$$

等号要求 $$q(x)/p(x)$$ 是常数；两个分布都积分为 1，这个常数只能是 1，即 $$p = q$$。这就是 KL “当且仅当 $$p = q$$ 时为 0”的来历。

### 9.2 证据下界 ELBO

为了绕开积分 $$\log p_\theta(x) = \log\int p_\theta(x, z)\,dz$$，引入任意一个关于 $$z$$ 的分布 $$q(z)$$（VAE 里就是编码器 $$q_\phi(z \mid x)$$），在积分里同乘同除 $$q(z)$$，再套用 [式 (27)](#eq-27)：

$$
\begin{aligned}
\log p_\theta(x)
&= \log\int q(z)\,\frac{p_\theta(x, z)}{q(z)}\,dz \\
&= \log\mathbb{E}_{z \sim q}\Big[\frac{p_\theta(x, z)}{q(z)}\Big] \\
&\ge \mathbb{E}_{z \sim q}\Big[\log\frac{p_\theta(x, z)}{q(z)}\Big] =: \mathrm{ELBO}.
\end{aligned}
$$

右边是一个对 $$q$$ 的期望，可以用采样估计（[式 (10)](#eq-10)）。不等式差了多少？把联合分布按条件概率拆成 $$p_\theta(x, z) = p_\theta(z \mid x)\,p_\theta(x)$$ 代入 ELBO 定义，立刻就能算出精确差值：

$$
\begin{aligned}
\mathrm{ELBO}
&= \mathbb{E}_{z \sim q}\Big[\log\frac{p_\theta(z \mid x)\,p_\theta(x)}{q(z)}\Big] \\
&= \mathbb{E}_{z \sim q}[\log p_\theta(x)] - \mathbb{E}_{z \sim q}\Big[\log\frac{q(z)}{p_\theta(z \mid x)}\Big] \\
&= \log p_\theta(x) - \mathrm{KL}\big(q(z) \,\Vert\, p_\theta(z \mid x)\big).
\end{aligned}
$$

移项即得：

<span id="eq-28"></span>

$$
\log p_\theta(x) = \mathrm{ELBO} + \mathrm{KL}\big(q(z) \,\Vert\, p_\theta(z \mid x)\big). \tag{28}
$$

由此得到三个结论：

1. ELBO 永远是对数似然的下界，因为 KL 非负；
2. $$q$$ 越接近真实后验 $$p_\theta(z \mid x)$$，下界越紧，两者相等时 ELBO 就等于 $$\log p_\theta(x)$$；
3. 最大化 ELBO 同时在做两件事：提高似然，并让 $$q$$ 逼近后验。

把 $$p_\theta(x, z) = p_\theta(x \mid z)\,p(z)$$ 代入，就得到 VAE 的损失形式：

<span id="eq-29"></span>

$$
\mathrm{ELBO} = \underbrace{\mathbb{E}_{z \sim q}[\log p_\theta(x \mid z)]}_{\text{重建项}} - \underbrace{\mathrm{KL}\big(q(z) \,\Vert\, p(z)\big)}_{\text{先验正则项}}. \tag{29}
$$

扩散模型把 $$z$$ 换成 $$x_{1:T}$$、把 $$q$$ 换成固定的加噪过程，推导完全一样，见 [扩散原理第 4.2 节](/deep-learning/diffusion-study/#42-证据下界-elbo)。

#### 9.2.1 代码验证：验证 ELBO 与精确对数似然的差值

下面在一个能算出精确答案的小例子上验证 [式 (28)](#eq-28)。设

$$
z \sim \mathcal{N}(0, 1), \qquad x \mid z \sim \mathcal{N}(z, 0.5^2).
$$

由独立高斯相加（[式 (15)](#eq-15)），$$x = z + 0.5\,\epsilon$$ 的边缘分布为 $$p(x) = \mathcal{N}(0, 1 + 0.25) = \mathcal{N}(0, 1.25)$$；由配方公式（[式 (16)](#eq-16)），真实后验方差满足 $$1/v_{\text{post}} = 1/1 + 1/0.25 = 5$$（即 $$v_{\text{post}} = 0.2$$），均值为 $$m_{\text{post}} = 0.2(0/1 + x/0.25) = 0.8x$$，即 $$p(z \mid x) = \mathcal{N}(0.8x, 0.2)$$。

```python
D = torch.distributions
x = torch.tensor(1.0)
log_px = D.Normal(0., 1.25 ** 0.5).log_prob(x)                       # 精确的 log p(x=1) = -1.4305，作为对照

def elbo(qm, qs, n=400_000):
    """蒙特卡洛估计 ELBO：从 q = N(qm, qs²) 重参数化采样 z，
    对 log p(z) + log p(x | z) − log q(z) 取平均。"""
    z = qm + qs * torch.randn(n)
    log_joint = D.Normal(0., 1.).log_prob(z) + D.Normal(z, 0.5).log_prob(x)
    return (log_joint - D.Normal(qm, qs).log_prob(z)).mean()

print(elbo(0.0, 1.0))           # -4.22：q 取先验，下界很松
print(elbo(0.8, 0.2 ** 0.5))    # -1.4305：q 取真实后验 N(0.8, 0.2)，KL 为 0，下界等于 log p(x)
print(D.kl_divergence(D.Normal(0., 1.), D.Normal(0.8, 0.2 ** 0.5)))  # 2.79 = 两者之差，即式 (28) 的 KL
```

## 10. Score 函数

前面几节都在直接处理概率密度 $$p(x)$$。但对图像这样的高维数据，$$p(x)$$ 的归一化常数根本算不出来。Score 函数换了一个思路：不学密度本身，而是学密度的梯度方向。它是理解扩散模型的另一个视角，也是 score-based 模型、SDE 统一框架（见[Score SDE 篇第 5 节](/deep-learning/score-sde/#5-连续时间sde)）和 DMD 蒸馏的基础。本节介绍它的定义（10.1）、如何只用 score 采样（10.2），以及它和扩散模型“预测噪声”之间的精确关系（10.3、10.4）。

### 10.1 定义

分布 $$p(x)$$ 的 **score** 是对数密度对 $$x$$ 的梯度 [[4]](#ref-4)：

<span id="eq-30"></span>

$$
s(x) = \nabla_x \log p(x). \tag{30}
$$

注意是对**数据** $$x$$ 求导，不是对参数求导。它是一个和 $$x$$ 同形状的向量场，在每个位置指向“密度上升最快”的方向。

两个性质让它特别适合生成模型。

**不需要归一化常数。** 若 $$p(x) = \tilde p(x)/Z$$，则

$$
\nabla_x\log p(x) = \nabla_x\log\tilde p(x) - \nabla_x\log Z = \nabla_x\log\tilde p(x),
$$

常数 $$Z$$ 求导后消失，而 $$Z$$ 恰恰是最难算的部分 [[5]](#ref-5)。

**高斯的 score 是线性的。** 对 [式 (13)](#eq-13) 求梯度，$$p = \mathcal{N}(\mu, \sigma^2 I)$$ 时

$$
\nabla_x\log p(x) = -\frac{x - \mu}{\sigma^2},
$$

它从 $$x$$ 指回均值，离得越远越大。

#### 10.1.1 代码验证：自动求导验证高斯的线性 score

```python
x = torch.tensor(0.4, requires_grad=True)
torch.distributions.Normal(1.5, 0.7).log_prob(x).backward()
print(x.grad, -(0.4 - 1.5) / 0.7**2)        # 都是 2.2449
```

### 10.2 Langevin 采样：只用 score 就能采样

只要知道 score，就可以从 $$p$$ 中采样。**Langevin 动力学**从任意初始点出发，反复执行

<span id="eq-31"></span>

$$
x \leftarrow x + \eta\,\nabla_x\log p(x) + \sqrt{2\eta}\,z, \qquad z \sim \mathcal{N}(0, I). \tag{31}
$$

第二项把点往高密度处推，第三项加入随机扰动，防止所有点都挤到峰顶。步长 $$\eta$$ 足够小、步数足够多时，$$x$$ 的分布收敛到 $$p$$。

用一维标准高斯可以直接验证。$$p = \mathcal{N}(0, 1)$$ 的 score 是 $$-x$$（[第 10.1 节](#101-定义)），更新变成 $$x \leftarrow (1 - \eta)\,x + \sqrt{2\eta}\,z$$。如果 $$x$$ 的方差已经稳定在某个值 $$v$$，更新后的方差还应该是 $$v$$；$$z$$ 与 $$x$$ 独立，由[式 (7)](#eq-7)：

$$
v = (1 - \eta)^2 v + 2\eta \quad\Longrightarrow\quad v = \frac{2\eta}{1 - (1 - \eta)^2} = \frac{2}{2 - \eta} \approx 1.
$$

$$\eta$$ 越小越接近 1，有限步长只带来 $$O(\eta)$$ 的偏差。两项缺一不可：去掉噪声项，$$x$$ 每步乘 $$1 - \eta$$，所有点都缩到峰顶 0；去掉 score 项，方差每步加 $$2\eta$$，越走越散。噪声的系数取 $$\sqrt{2\eta}$$，正好让这两种作用平衡在 $$p$$ 上。

<figure>
<img src="/deep-learning/assets/math-foundation/score-langevin.png" alt="二维混合高斯的 score 场和 Langevin 采样结果">
<figcaption>两个等权高斯混合的 score 场（灰色箭头，已归一化长度）和 Langevin 采样 1000 步后的 2000 个点（橙色）。落在右侧峰的比例为 0.498，右峰样本均值 (1.99, 1.00)，与真实值 0.5 和 (2, 1) 吻合。</figcaption>
</figure>

#### 10.2.1 代码验证：二维混合高斯上的 Langevin 采样

```python
means = torch.tensor([[-2.0, 0.0], [2.0, 1.0]])
def log_p(x):
    """两个等权高斯的混合 log(½ p1(x) + ½ p2(x))。
    x[:, None, :] 把 [N, 2] 扩成 [N, 1, 2]，和两个中心 [2, 2] 广播，得到每个样本在两个分量下的
    对数密度 [N, 2]；logsumexp 再数值稳定地把两个分量加起来。"""
    comp = torch.distributions.MultivariateNormal(means, 0.3 * torch.eye(2))
    return torch.logsumexp(comp.log_prob(x[:, None, :]), dim=1) + math.log(0.5)

def score(x):
    """用 autograd 求 ∇x log p(x)。各样本互相独立，对 log_p(x).sum() 求导就是每个样本各自的梯度。"""
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(log_p(x).sum(), x)[0]

# 从较宽的初始分布出发，迭代式 (31) 1000 步
x, eta = torch.randn(2000, 2) * 3, 0.01
for _ in range(1000):
    x = x + eta * score(x) + (2 * eta) ** 0.5 * torch.randn_like(x)
print((x[:, 0] > 0).float().mean())                    # 落在右峰的比例 ≈ 0.5
```

真实数据的 score 未知，需要用网络 $$s_\theta(x)$$ 去学。直接在数据上学有一个问题：低密度区域几乎没有样本，score 学不准，而 Langevin 恰恰从这些地方出发。解决办法是先给数据加不同强度的噪声，在每个噪声强度上学 score，这就是 score-based 扩散模型的出发点。

### 10.3 加噪后的分布

扩散模型的前向过程是

$$
x_t = a_t x_0 + \sigma_t\,\epsilon,
$$

DDPM 中 $$a_t = \sqrt{\bar\alpha_t}$$，$$\sigma_t = \sqrt{1 - \bar\alpha_t}$$。给定 $$x_0$$ 时，$$x_t \sim \mathcal{N}(a_t x_0, \sigma_t^2 I)$$，由[第 10.1 节](#101-定义)，它的 score 可以直接写出：

$$
\nabla_{x_t}\log p(x_t \mid x_0) = -\frac{x_t - a_t x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}.
$$

也就是说，在已知 $$x_0$$ 时，加进去的噪声本身就决定了 score。

### 10.4 Tweedie 公式：预测噪声等价于估计 score

实际采样时不知道 $$x_0$$，需要的是加噪后**边缘分布**的 score：

$$
p_t(x_t) = \int p(x_t \mid x_0)\,p(x_0)\,dx_0.
$$

Tweedie 公式把它和后验均值联系起来 [[6]](#ref-6)：

<span id="eq-32"></span>

$$
\mathbb{E}[x_0 \mid x_t] = \frac{x_t + \sigma_t^2\,\nabla_{x_t}\log p_t(x_t)}{a_t}. \tag{32}
$$

推导直接从边缘分布的 score 定义出发，依次利用梯度穿进积分、对数求导恒等式 $$\nabla p = p\,\nabla\log p$$、贝叶斯公式 $$p(x_t \mid x_0)\,p(x_0)/p_t(x_t) = p(x_0 \mid x_t)$$ 以及上一节的条件高斯 score：

$$
\begin{aligned}
\nabla_{x_t}\log p_t(x_t)
&= \frac{\nabla_{x_t} p_t(x_t)}{p_t(x_t)} \\
&= \frac{1}{p_t(x_t)} \int \nabla_{x_t} p(x_t \mid x_0)\,p(x_0)\,dx_0 \\
&= \int \frac{p(x_t \mid x_0)\,p(x_0)}{p_t(x_t)}\,\nabla_{x_t}\log p(x_t \mid x_0)\,dx_0 \\
&= \int p(x_0 \mid x_t)\left(-\frac{x_t - a_t x_0}{\sigma_t^2}\right)dx_0 \\
&= -\frac{x_t - a_t\,\mathbb{E}[x_0 \mid x_t]}{\sigma_t^2}.
\end{aligned}
$$

整理即得 [式 (32)](#eq-32)。再把前向关系写成 $$\epsilon = (x_t - a_t x_0)/\sigma_t$$，两边取给定 $$x_t$$ 的条件期望并代入[式 (32)](#eq-32)，就得到噪声的条件期望：

<span id="eq-33"></span>

$$
\mathbb{E}[\epsilon \mid x_t]
= \frac{x_t - a_t\,\mathbb{E}[x_0 \mid x_t]}{\sigma_t}
= -\sigma_t\,\nabla_{x_t}\log p_t(x_t). \tag{33}
$$

结合 [式 (9)](#eq-9)（MSE 的最优解是条件期望）：用 MSE 训练的噪声预测网络 $$\epsilon_\theta(x_t, t)$$ 的最优解就是 $$\mathbb{E}[\epsilon \mid x_t]$$，所以

<span id="eq-34"></span>

$$
\nabla_{x_t}\log p_t(x_t) \approx -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}. \tag{34}
$$

**DDPM 学到的噪声预测网络，乘以 $$-1/\sigma_t$$ 就是 score 网络。** 这是把 DDPM、score-based 模型和 SDE 统一起来的关键一步。[实时视频扩散](/deep-learning/fast-video-diffusion/) 中 DMD 的“两个 score 之差”，就是两个扩散模型的噪声预测之差乘上这个系数。

#### 10.4.1 代码验证：用 Tweedie 公式由 score 反推后验均值

```python
# x0 等概率取 ±1，xt = a·x0 + s·ε。真实后验均值 E[x0|xt] = tanh(a·xt / s²)
a, s = 0.8, 0.6
xt = torch.tensor([0.3, -1.1, 2.0], requires_grad=True)
# p_t(xt) 是均值 ±a、标准差 s 的两个等权高斯的混合，logsumexp 算出 log p_t；
# 少加的常数 log 0.5 求导后消失，不影响 score
log_pt = torch.logsumexp(torch.distributions.Normal(a * torch.tensor([-1., 1.]), s)
                         .log_prob(xt[:, None]), dim=1)
score = torch.autograd.grad(log_pt.sum(), xt)[0]  # 自动求导得到 ∇ log p_t(xt)
print((xt + s**2 * score) / a)                   # Tweedie，式 (32)
print(torch.tanh(a * xt / s**2))                 # 精确值，两者相同
```

## 11. ODE 与数值解法

DDIM（denoising diffusion implicit model）和 Flow Matching 都把“从噪声生成图像”描述成一个随时间连续变化的过程，即一个常微分方程（ODE），采样就是数值求解这个 ODE。本节介绍 ODE 的基本概念（11.1）、两种最常用的解法以及它们的精度差别（11.2），最后简单介绍带随机项的 SDE（11.3）。

### 11.1 ODE

常微分方程描述一个量随时间的变化率：

<span id="eq-35"></span>

$$
\frac{dx}{dt} = f(x, t). \tag{35}
$$

$$f$$ 称为**速度场**：在时刻 $$t$$、位置 $$x$$ 处，$$x$$ 往哪个方向、以多快的速度变化。给定起点 $$x(t_0)$$，沿着速度场走出的轨迹是唯一的（$$f$$ 足够光滑时）。DDIM 的确定性采样、Flow Matching 的生成过程，都是从 $$t = 1$$ 的噪声出发，沿着一个学出来的速度场走到 $$t = 0$$。

### 11.2 Euler 法和 Heun 法

大多数 ODE 没有解析解，只能离散成小步去走。记步长为 $$h$$。

**1. Euler 法**（1 阶）用当前点的速度走一整步：

<span id="eq-36"></span>

$$
x_{n+1} = x_n + h\,f(x_n, t_n). \tag{36}
$$

**2. Heun 法**（2 阶）先用 Euler 试走一步，再取起点和试走终点两处速度的平均：

<span id="eq-37"></span>

$$
\tilde x = x_n + h\,f(x_n, t_n), \qquad x_{n+1} = x_n + \frac{h}{2}\big[f(x_n, t_n) + f(\tilde x, t_{n+1})\big]. \tag{37}
$$

**3. 阶数从哪里来。** 把真实解在 $$t_n$$ 处做泰勒展开：$$x(t_n + h) = x(t_n) + h\,x'(t_n) + \frac{h^2}{2}x''(t_n) + O(h^3)$$，其中 $$x'(t_n) = f(x_n, t_n)$$。Euler 只保留前两项，每一步差 $$O(h^2)$$；从 0 走到 1 要 $$1/h$$ 步，误差累积起来是 $$O(h^2) \times \frac1h = O(h)$$，所以叫 1 阶。Heun 用两端斜率的平均（梯形公式），把 $$\frac{h^2}{2}x''$$ 这一项也算对了，每步误差 $$O(h^3)$$，总误差 $$O(h^2)$$，是 2 阶。一般地，$$p$$ 阶方法的总误差按 $$h^p$$ 缩小：步数翻倍时，Euler 的误差减半，Heun 的误差变为四分之一。代价是 Heun 每步要算两次 $$f$$，在扩散模型里就是两次网络前向。

#### 11.2.1 代码验证：对比 Euler 与 Heun 在不同步数下的收敛阶数

```python
def solve(n, method):
    """测试方程 dx/dt = -x，x(0) = 1，精确解 x(1) = e^{-1}。从 t = 0 走到 1，步长 h = 1/n。"""
    h, x = 1.0 / n, 1.0
    for _ in range(n):
        f = -x                           # 当前点的斜率
        if method == "euler":
            x = x + h * f                # 式 (36)
        else:                            # heun，式 (37)：先试走一步，再平均两端的斜率
            x_try = x + h * f
            x = x + h * 0.5 * (f + (-x_try))
    return x
# 步数每次翻倍：Euler 的误差约减半，Heun 的误差约降为 1/4
for n in [2, 4, 8, 16, 32]:
    print(n, abs(solve(n, "euler") - math.exp(-1)), abs(solve(n, "heun") - math.exp(-1)))
```

<figure>
<img src="/deep-learning/assets/math-foundation/euler-heun.png" alt="Euler 和 Heun 在 dx/dt=-x 上的误差随步数的变化" style="max-width:520px">
<figcaption>对数坐标下，Euler 的误差斜率为 −1（1 阶），Heun 为 −2（2 阶）。32 步时 Euler 误差 5.8e-3，Heun 误差 6.1e-5。</figcaption>
</figure>

[DDIM 第 4.2 节](/deep-learning/ddim/#42-确定性-ddim-是一个-ode-的-euler-法) 说明确定性 DDIM 就是某个 ODE 的 Euler 法；[Flow Matching 第 8.2 节](/deep-learning/flow-matching/#82-采样器的阶数) 比较了 Euler 和 Heun 在图像生成上的效果；EDM（Elucidating the Design Space of Diffusion Models）、DPM-Solver 等采样器则是更高阶、或更贴合扩散 ODE 结构的解法。

### 11.3 SDE 一瞥

如果在 ODE 的每一步再加入随机噪声，就是**随机微分方程**（SDE）：

<span id="eq-38"></span>

$$
dx = f(x, t)\,dt + g(t)\,dw. \tag{38}
$$

$$dw$$ 是布朗运动的增量。布朗运动在不重叠的时间段上的增量互相独立，长度为 $$h$$ 的一段增量服从 $$\mathcal{N}(0, hI)$$：方差和时间长度成正比。这样不管把一段时间切成多少小段，各段独立增量的方差加起来（[式 (15)](#eq-15)）都一样。所以离散后是 $$\sqrt{h}\,z$$，$$z \sim \mathcal{N}(0, I)$$：标准差是 $$\sqrt{h}$$，不是 $$h$$。最简单的解法是 Euler–Maruyama：

$$
x_{n+1} = x_n + h\,f(x_n, t_n) + g(t_n)\sqrt{h}\,z.
$$

Langevin 采样（[式 (31)](#eq-31)）就是一个 SDE 的 Euler–Maruyama 离散，DDPM 的反向采样也是。DDPM 的前向加噪、反向去噪和 DDIM 的 ODE 如何统一到 SDE 框架中，见 [Score SDE 篇](/deep-learning/score-sde/)。

## 12. 线性代数

神经网络的计算几乎都是矩阵运算，而很多推导（高斯 KL、LoRA 的低秩假设、AutoEncoder 与线性降维的联系）也依赖线性代数中的几个结论。本节介绍代码中最常遇到的形状与相似度（12.1）、迹的性质（12.2）、二次型的期望（12.3）、低秩分解（12.4），以及经典的主成分分析 PCA（12.5）。

### 12.1 形状、点积与余弦相似度

深度学习代码里的线性代数主要是**形状**问题。`A @ B` 要求 `A` 的最后一维等于 `B` 的倒数第二维；更高维的张量只对最后两维做矩阵乘，前面的维度当作 batch（并按广播规则对齐）。注意力里的 $$QK^\top$$ 就是形状为 `(B, heads, N, d)` 和 `(B, heads, d, N)` 的批量矩阵乘，结果是 `(B, heads, N, N)`。

**点积**同时反映两个向量的方向和长度：

$$
u^\top v = \lVert u\rVert\,\lVert v\rVert\cos\theta.
$$

除掉长度只保留方向，就得到**余弦相似度**：

<span id="eq-39"></span>

$$
\cos(u, v) = \frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert}. \tag{39}
$$

CLIP（contrastive language–image pre-training）先把图像和文本向量各自归一化到单位长度，再做点积，就是在算余弦相似度（[CLIP 第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)）。注意力要除以 $$\sqrt{d}$$，是因为 $$d$$ 维独立标准高斯向量的点积方差为 $$d$$（由 [式 (7)](#eq-7)），除以 $$\sqrt d$$ 后方差回到 1，softmax 不会过早饱和。

### 12.2 迹

方阵的**迹**是对角线元素之和 [[3]](#ref-3)：

$$
\operatorname{tr}(A) = \sum_i A_{ii}.
$$

它看似简单，但能把“标量形式的二次型”改写成“矩阵乘积的迹”，从而让期望和矩阵运算交换顺序，是推导高斯 KL 的关键。常用性质如下。

**1. 线性：**

$$
\operatorname{tr}(A + B) = \operatorname{tr}(A) + \operatorname{tr}(B), \qquad \operatorname{tr}(cA) = c\,\operatorname{tr}(A).
$$

**2. 乘积可以交换。** 只要乘积是方阵，即使 $$A$$ 是 $$m \times n$$、$$B$$ 是 $$n \times m$$，也有

$$
\operatorname{tr}(AB) = \operatorname{tr}(BA).
$$

按定义展开即可：$$\operatorname{tr}(AB) = \sum_i (AB)_{ii} = \sum_i\sum_j A_{ij}B_{ji} = \sum_j\sum_i B_{ji}A_{ij} = \sum_j (BA)_{jj} = \operatorname{tr}(BA)$$。

**3. 循环置换不变。** 它是性质 2 的推论：把 $$AB$$ 看成一个矩阵，$$\operatorname{tr}\big((AB)C\big) = \operatorname{tr}\big(C(AB)\big)$$。

$$
\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA).
$$

但不能任意换序，一般 $$\operatorname{tr}(ABC) \ne \operatorname{tr}(ACB)$$。

**4. 标量等于自己的迹。** $$a^\top C b$$ 是 $$1 \times 1$$ 的矩阵，再用性质 3：

$$
a^\top C b = \operatorname{tr}(a^\top C b) = \operatorname{tr}(C\,b\,a^\top), \qquad a^\top C a = \operatorname{tr}(C\,a a^\top).
$$

**5. 期望与迹可交换。** 迹是求和，期望是线性的，所以

$$
\mathbb{E}[\operatorname{tr}(X)] = \operatorname{tr}(\mathbb{E}[X]).
$$

**6. 与特征值的关系。** 迹等于特征值之和，行列式等于特征值之积：

$$
\operatorname{tr}(A) = \sum_i\lambda_i, \qquad \lvert A\rvert = \prod_i\lambda_i.
$$

#### 12.2.1 代码验证：迹的循环置换性质与特征值之和

```python
A, B = torch.randn(3, 4), torch.randn(4, 3)
print(torch.trace(A @ B), torch.trace(B @ A))                  # 相等，即使 A、B 不是方阵
C, D, E = torch.randn(3, 3), torch.randn(3, 3), torch.randn(3, 3)
# 前两个相等，第三个不同
print(torch.trace(C @ D @ E), torch.trace(E @ C @ D), torch.trace(C @ E @ D))
print(torch.trace(C), torch.linalg.eigvals(C).real.sum())      # 迹 = 特征值之和
```

### 12.3 二次型的期望

形如 $$z^\top A z$$ 的标量称为**二次型**。高斯的对数密度（[式 (12)](#eq-12)）的指数部分就是一个二次型，所以计算与高斯相关的期望时经常需要它。

设 $$x$$ 的均值为 $$\mu$$、协方差为 $$\Sigma$$（不要求高斯），$$A$$ 是常数矩阵。记 $$z = x - \mu$$，用[第 12.2 节](#122-迹)的性质 4 和性质 5：

$$
\begin{aligned}
\mathbb{E}[z^\top A z]
&= \mathbb{E}[\operatorname{tr}(A\,z z^\top)] \\
&= \operatorname{tr}\big(A\,\mathbb{E}[z z^\top]\big) \\
&= \operatorname{tr}(A\Sigma).
\end{aligned}
$$

若中心不是均值而是任意常数 $$c$$，令 $$d = \mu - c$$（确定向量），则 $$x - c = z + d$$，展开后因为 $$\mathbb{E}[z] = \mathbb{E}[x - \mu] = 0$$，两个交叉项的期望均为 0：

<span id="eq-40"></span>

$$
\begin{aligned}
\mathbb{E}\big[(x - c)^\top A (x - c)\big]
&= \mathbb{E}\big[(z + d)^\top A (z + d)\big] \\
&= \mathbb{E}[z^\top A z] + \mathbb{E}[z]^\top A d + d^\top A\,\mathbb{E}[z] + d^\top A d \\
&= \operatorname{tr}(A\Sigma) + (\mu - c)^\top A (\mu - c).
\end{aligned} \tag{40}
$$

[第 7.2.3 节](#723-两个高斯之间的-kl) 多维高斯 KL 的推导用的就是这个公式。

### 12.4 SVD 与低秩近似

一个大矩阵往往可以用少数几个“方向”近似表示，奇异值分解（SVD）给出了做这种近似的最优方法。任意矩阵 $$W \in \mathbb{R}^{m \times n}$$ 都可以分解为

<span id="eq-41"></span>

$$
W = U S V^\top = \sum_{i} s_i\,u_i v_i^\top, \qquad s_1 \ge s_2 \ge \dots \ge 0. \tag{41}
$$

$$U$$、$$V$$ 的列都是两两正交的单位向量（$$U^\top U = I$$、$$V^\top V = I$$），$$s_i$$ 是奇异值，每一项 $$s_i u_i v_i^\top$$ 是一个秩为 1 的矩阵。矩阵的**秩**是它的列（或行）里线性无关的最大个数，也就是它的列能张成的空间的维数；秩为 1 的矩阵，每一列都是同一个向量 $$u_i$$ 的倍数。

只保留前 $$r$$ 项得到的 $$W_r$$，是所有秩不超过 $$r$$ 的矩阵中离 $$W$$ 最近的，这叫 **Eckart–Young 定理**。“最近”用 **Frobenius 范数** $$\lVert W\rVert_F = \sqrt{\sum_{ij} W_{ij}^2}$$ 衡量，即把矩阵摊平成一个长向量时的长度；最小的误差是丢掉的奇异值的平方和，$$\lVert W - W_r\rVert_F^2 = \sum_{i > r} s_i^2$$。

秩为 $$r$$ 的矩阵可以写成两个瘦矩阵的乘积：

$$
W_r = BA, \qquad B \in \mathbb{R}^{m \times r},\ A \in \mathbb{R}^{r \times n},
$$

参数量从 $$mn$$ 降到 $$r(m + n)$$。[LoRA 第 3.3 节](/deep-learning/lora/#33-低秩假设) 的假设是：微调时权重的**变化量** $$\Delta W$$ 近似低秩，因此只训练 $$\Delta W = BA$$。

#### 12.4.1 代码验证：用 SVD 做低秩近似恢复矩阵

下面的例子中，$$W$$ 本身是一个秩 8 的矩阵加上很小的噪声，保留前 8 个奇异值就几乎完全恢复：

```python
# 两个瘦矩阵 [64, 8] @ [8, 64] 相乘得到精确秩 8 的矩阵，再加一点很小的噪声
W = torch.randn(64, 8) @ torch.randn(8, 64) + 0.01 * torch.randn(64, 64)   # 近似秩 8
U, S, Vh = torch.linalg.svd(W)                     # S 从大到小排列，Vh 就是 V^T
for r in [1, 4, 8, 16]:
    Wr = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]     # 只保留前 r 项
    # 相对 Frobenius 误差 ‖W − W_r‖_F / ‖W‖_F，r 到达真实秩 8 时骤降
    print(r, ((W - Wr).norm() / W.norm()).item())   # 0.88, 0.52, 0.003, 0.002
```

### 12.5 主成分分析（PCA）

真实世界的高维数据——图像像素、3D 人体扫描网格、手势关节坐标、神经网络中间层特征——各个维度之间往往高度相关，真正有信息量的变化只集中在少数几个方向上。**主成分分析（Principal Component Analysis，PCA）** 是最经典的**线性降维**方法：它找出一组两两正交的单位方向（称为**主成分**），把 $$d$$ 维数据投影到最重要的前 $$k$$ 个方向上（$$k < d$$），在尽量少丢失信息的前提下压缩维度。

在深度学习里，PCA 是理解自编码器的直接参照系：**编码器和解码器都是线性层、损失是 MSE 的 AutoEncoder，其最优解张成的子空间正好就是 PCA 的前 $$k$$ 个主成分**（见[生成模型概览第 5.3 节](/deep-learning/generative-models/#53-和-pca-的关系)和[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)）。此外，3D 参数化人体模型 SMPL（skinned multi-person linear model）的形状基底也直接对数千个人体扫描做 PCA 得到（见[3D 动画基础](/deep-learning/3d-animation/)）。

<figure>
<img src="/deep-learning/assets/math-foundation/pca-geometry.png" alt="PCA 的二维几何直观与 20 维数据的方差解释率">
<figcaption>左：二维中心化样本的几何直观。沿第一主成分 PC1 投影时样本展开最宽（方差最大），同时各样本到 PC1 的垂直残差（棕色虚线）平方和最小。右：20 维数据（内在维度 3 叠加噪声）的各主成分方差解释率与累计曲线，前 3 个主成分已解释 95.5% 的总方差，之后进入噪声平台。</figcaption>
</figure>

#### 12.5.1 数学推导：最大方差与最小重建误差的等价性

设有 $$N$$ 个 $$d$$ 维样本，按行排成数据矩阵 $$X \in \mathbb{R}^{N \times d}$$（第 $$i$$ 行为 $$x_i^\top$$）。第一步是**中心化**：减去样本均值 $$\mu = \frac{1}{N}\sum_{i=1}^N x_i$$，得到中心化矩阵 $$\tilde X \in \mathbb{R}^{N \times d}$$（第 $$i$$ 行为 $$\tilde x_i = x_i - \mu$$）。中心化之后，数据的样本协方差矩阵（回顾[第 4.2 节](#42-方差和协方差)）可简写为

$$
S = \frac{1}{N}\sum_{i=1}^N \tilde x_i \tilde x_i^\top = \frac{1}{N}\tilde X^\top \tilde X \in \mathbb{R}^{d \times d}.
$$

> 分母用 $$N$$ 还是 $$N - 1$$ 只差一个正标量系数，所有特征向量的方向完全不变，特征值按同比例缩放。如果不先中心化，第一主成分会被拉向数据的均值方向，而不是数据变化最大的方向。

**视角一：最大化投影方差。** 先找第一主成分——一个单位向量 $$u \in \mathbb{R}^d$$（$$\lVert u\rVert^2 = u^\top u = 1$$），使得样本在 $$u$$ 上的标量投影 $$z_i = \tilde x_i^\top u$$ 的方差最大。因为 $$\tilde X$$ 已经中心化，投影均值为 $$\frac{1}{N}\sum_i \tilde x_i^\top u = 0$$，所以投影方差为

$$
\begin{aligned}
\operatorname{Var}(z)
&= \frac{1}{N}\sum_{i=1}^N (\tilde x_i^\top u)^2 \\
&= \frac{1}{N}\sum_{i=1}^N u^\top \tilde x_i \tilde x_i^\top u \\
&= u^\top \left(\frac{1}{N}\sum_{i=1}^N \tilde x_i \tilde x_i^\top\right) u \\
&= u^\top S u.
\end{aligned}
$$

这是一个带单位长度约束的优化问题：$$\max_u u^\top S u$$，约束为 $$u^\top u = 1$$。引入拉格朗日乘子 $$\lambda$$，写出拉格朗日函数：

$$
\mathcal{L}(u, \lambda) = u^\top S u - \lambda (u^\top u - 1).
$$

因为协方差矩阵 $$S$$ 是对称矩阵，有 $$\nabla_u (u^\top S u) = 2Su$$。令梯度为 0：

$$
\nabla_u \mathcal{L}(u, \lambda) = 2Su - 2\lambda u = 0 \implies Su = \lambda u.
$$

这正是特征值方程。把 $$Su = \lambda u$$ 代回投影方差：

$$
u^\top S u = u^\top (\lambda u) = \lambda (u^\top u) = \lambda.
$$

因此，使投影方差最大的单位方向 $$v_1$$，就是**协方差矩阵 $$S$$ 最大特征值 $$\lambda_1$$ 对应的单位特征向量**，而最大投影方差恰好就是 $$\lambda_1$$。

接下来寻找与 $$v_1$$ 正交（$$v_2^\top v_1 = 0$$）且投影方差最大的第二个单位方向 $$v_2$$。在拉格朗日函数中加入正交约束 $$-\alpha (v_2^\top v_1)$$ 后求导并左乘 $$v_1^\top$$，利用 $$S v_1 = \lambda_1 v_1$$ 可立即推得 $$\alpha = 0$$，于是仍满足 $$S v_2 = \lambda_2 v_2$$。依次归纳，前 $$k$$ 个主成分就是 $$S$$ 按特征值从大到小排列的前 $$k$$ 个单位特征向量 $$v_1, \dots, v_k$$，按列拼成矩阵 $$V_k = [v_1, \dots, v_k] \in \mathbb{R}^{d \times k}$$（满足 $$V_k^\top V_k = I_k$$）。

**视角二：最小化重建误差。** 用 $$V_k$$ 把每个中心化样本压缩成 $$k$$ 维坐标 $$z_i = V_k^\top \tilde x_i \in \mathbb{R}^k$$，再映射回原空间得到线性重建 $$\hat{\tilde x}_i = V_k z_i = V_k V_k^\top \tilde x_i$$。利用 $$V_k^\top V_k = I_k$$ 展开平均平方重建误差：

$$
\begin{aligned}
\frac{1}{N}\sum_{i=1}^N \lVert \tilde x_i - V_k V_k^\top \tilde x_i\rVert^2
&= \frac{1}{N}\sum_{i=1}^N \Big(\tilde x_i^\top \tilde x_i - 2\,\tilde x_i^\top V_k V_k^\top \tilde x_i + \tilde x_i^\top V_k \underbrace{V_k^\top V_k}_{I_k} V_k^\top \tilde x_i\Big) \\
&= \frac{1}{N}\sum_{i=1}^N \lVert \tilde x_i\rVert^2 - \frac{1}{N}\sum_{i=1}^N \lVert V_k^\top \tilde x_i\rVert^2 \\
&= \underbrace{\operatorname{tr}(S)}_{\text{数据总方差（常数）}} - \operatorname{tr}(V_k^\top S V_k).
\end{aligned}
$$

这是一个高维勾股定理：**数据总方差 = 投影保留的方差 + 重建损失的误差**。因为 $$\operatorname{tr}(S) = \sum_{j=1}^d \lambda_j$$ 只由数据本身决定，所以**最小化重建 MSE 与最大化投影总方差完全等价**。取前 $$k$$ 个主成分时，保留的方差为 $$\sum_{j=1}^k \lambda_j$$，丢弃的重建误差恰好是被舍弃的特征值之和 $$\sum_{j=k+1}^d \lambda_j$$。工程上常用前 $$k$$ 个主成分的**方差解释率（explained variance ratio，EVR）**来决定降到多少维：

<span id="eq-42"></span>

$$
\text{EVR}_k = \frac{\sum_{j=1}^k \lambda_j}{\sum_{j=1}^d \lambda_j}. \tag{42}
$$

**与 SVD 的关系：工程上如何直接求解。** 结合[第 12.4 节](#124-svd-与低秩近似)的 SVD，对中心化数据矩阵做奇异值分解 $$\tilde X = U D V^\top$$（记号同[式 (41)](#eq-41)：$$U^\top U = I$$，$$D = \operatorname{diag}(s_1, s_2, \dots)$$，奇异值 $$s_1 \ge s_2 \ge \dots \ge 0$$；这里不用 $$S$$，因为 $$S$$ 已经表示协方差矩阵），代入协方差矩阵：

$$
S = \frac{1}{N}\tilde X^\top \tilde X = \frac{1}{N} V D \underbrace{U^\top U}_{I} D V^\top = V \left(\frac{D^2}{N}\right) V^\top.
$$

无需显式构造 $$d \times d$$ 的协方差矩阵 $$S$$，SVD 直接给出了 PCA 的全部结果：
- **主成分方向**：右奇异矩阵 $$V$$ 的前 $$k$$ 列（即 `Vh[:k].T`），这就是上面的 $$V_k$$；
- **各主成分方差（特征值）**：$$\lambda_j = s_j^2 / N$$；
- **数值优势**：当特征维度 $$d$$ 很大时省去构造 $$d \times d$$ 矩阵的显存/内存开销，同时也避免计算 $$\tilde X^\top \tilde X$$ 导致矩阵条件数平方、损失浮点精度。

#### 12.5.2 优缺点与适用边界

- **优点**：
  - **闭式全局最优**：没有局部极小值，也不需要调学习率或迭代训练，只需确定保留维度 $$k$$（或累计方差解释率阈值，如 95%）；
  - **去相关与降噪**：投影后的新坐标协方差矩阵为对角阵 $$\operatorname{diag}(\lambda_1, \dots, \lambda_k)$$，各维两两不相关，丢弃尾部小特征值往往能顺带滤掉随机噪声；
  - **可解释、可量化**：每个主成分贡献了多少比例的方差一目了然（[式 (42)](#eq-42)）。
- **缺点**：
  - **只能捕捉线性结构**：PCA 找的是平坦的线性子空间；如果数据分布在弯曲的非线性流形上（如自然图像、瑞士卷），PCA 的重建误差会显著高于非线性 AutoEncoder 或 VAE；
  - **对特征尺度和离群点敏感**：不同特征量纲相差悬殊时，数值大的维度会主导方差（通常需要先做标准化）；平方距离也容易被少数异常值拉偏主方向；
  - **无监督**：方差最大的方向未必是对下游分类/回归最有区分度的方向。

#### 12.5.3 代码实现与数值验证

下面给出一个通用的 PyTorch `PCA` 实现（基于 SVD），并在 20 维（内在 3 维叠加噪声）的示例数据上验证三件事：SVD 解与协方差特征分解一致、勾股恒等式（总方差 = 投影方差 + 重建误差）成立、前 3 维解释了绝大多数方差：

```python
import torch

class PCA:
    def __init__(self, n_components: int):
        self.k = n_components

    def fit(self, X: torch.Tensor):
        # X: (N, D)。先中心化，再对 Xc 做经济型 SVD（full_matrices=False），不构造 D×D 的协方差矩阵
        self.mean_ = X.mean(dim=0, keepdim=True)
        Xc = X - self.mean_
        _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vh[:self.k].T              # (D, k)：V 的前 k 列，即前 k 个主成分 V_k
        eigvals = (S ** 2) / X.shape[0]               # λ_j = s_j² / N：各主成分方向上的方差
        self.explained_variance_ = eigvals[:self.k]
        self.explained_variance_ratio_ = eigvals[:self.k] / eigvals.sum()
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mean_) @ self.components_    # (N, k)：减去均值后右乘 V_k

    def inverse_transform(self, Z: torch.Tensor) -> torch.Tensor:
        return Z @ self.components_.T + self.mean_    # (N, D)：乘回 V_k^T 再加回均值

# 示例：1000 个 20 维样本，由 3 维潜在信号线性映射 + 高斯噪声生成。
# 三个真实方向的标准差是 3.0、2.0、1.2，再叠标准差 0.2 的各向同性噪声；内在维度 3 已知，便于对照。
torch.manual_seed(0)
N, D = 1000, 20
Z_true = torch.randn(N, 3) * torch.tensor([3.0, 2.0, 1.2])
W_true, _ = torch.linalg.qr(torch.randn(D, 3))        # (D, 3) 正交基底
X = Z_true @ W_true.T + 0.2 * torch.randn(N, D)

# 1) 对比 SVD 与显式协方差矩阵特征分解（eigh）。
# eigh 专用于实对称矩阵，特征值按升序排列，所以用 flip 翻成降序；
# 特征向量允许差一个整体正负号，所以比较余弦的绝对值。
Xc = X - X.mean(dim=0, keepdim=True)
evals_eigh, evecs_eigh = torch.linalg.eigh((Xc.T @ Xc) / N)
evals_eigh, evecs_eigh = evals_eigh.flip(0), evecs_eigh.flip(1)

pca = PCA(n_components=3).fit(X)
print("特征值最大差值:", (pca.explained_variance_ - evals_eigh[:3]).abs().max().item())       # 1e-6 量级
print("方向对齐最小余弦:", (pca.components_ * evecs_eigh[:, :3]).sum(dim=0).abs().min().item())  # 1.0000

# 2) 验证不同 k 下的方差解释率与“总方差 = 投影方差 + 重建误差”。
# 每个 k 都满足 proj_var + recon_err = total_var；k 到真实内在维度 3 时累计 EVR 跳到 95.5%，
# 再增到 5 只多解释 0.65%，说明第 4 维以后基本都是噪声。
total_var = (Xc ** 2).sum(dim=1).mean().item()
for k in [1, 2, 3, 5]:
    p = PCA(n_components=k).fit(X)
    Z = p.transform(X)
    X_hat = p.inverse_transform(Z)
    proj_var = (Z ** 2).sum(dim=1).mean().item()
    recon_err = ((X - X_hat) ** 2).sum(dim=1).mean().item()
    evr = p.explained_variance_ratio_.sum().item()
    print(f"k={k}: cum EVR={evr:.4f}, proj_var={proj_var:.4f}, recon_err={recon_err:.4f}, sum={proj_var+recon_err:.4f} (total={total_var:.4f})")
# k=1: cum EVR=0.5912, proj_var=9.0044, recon_err=6.2254, sum=15.2298 (total=15.2298)
# k=2: cum EVR=0.8569, proj_var=13.0497, recon_err=2.1800, sum=15.2298 (total=15.2298)
# k=3: cum EVR=0.9551, proj_var=14.5466, recon_err=0.6831, sum=15.2298 (total=15.2298)
# k=5: cum EVR=0.9616, proj_var=14.6448, recon_err=0.5850, sum=15.2298 (total=15.2298)
```

### 12.6 代码检查

下面几条 `assert` 汇总了前文的几个关键数值结论，可以一起运行（CPU 上几秒）。全文所有的数值结果都可以用仓库里的 `code/foundations/math_checks.py` 复现。

```python
import math, torch
D = torch.distributions
# 1) 方差可加需要不相关
x = torch.randn(10**6); y = 0.5 * x + 0.8 * torch.randn(10**6)
assert abs((x + y).var() - (x.var() + y.var())) > 0.5
# 2) 两个高斯的 KL 闭式解
kl = math.log(1.3 / 0.7) + (0.7**2 + 0.8**2) / (2 * 1.3**2) - 0.5
assert abs(kl - D.kl_divergence(D.Normal(0.3, 0.7), D.Normal(-0.5, 1.3))) < 1e-6
# 3) tr(AB) = tr(BA)
A, B = torch.randn(3, 4), torch.randn(4, 3)
assert abs(torch.trace(A @ B) - torch.trace(B @ A)) < 1e-4
# 4) 高斯 score
x = torch.tensor(0.4, requires_grad=True); D.Normal(1.5, 0.7).log_prob(x).backward()
assert abs(x.grad + (0.4 - 1.5) / 0.49) < 1e-5
# 5) 重要性采样：从 N(0, 2²) 采样，估计 N(0, 1) 下的 E[x²] = 1
p, q = D.Normal(0., 1.), D.Normal(0., 2.); y = q.sample((10**6,))
assert abs(((p.log_prob(y) - q.log_prob(y)).exp() * y**2).mean() - 1) < 0.02
# 6) 联合高斯的条件分布：x − (σ_xy/σ_y²) y 与 y 不相关，方差等于舒尔补 1 − 0.8²
x = torch.randn(10**6); y = 0.8 * x + 0.6 * torch.randn(10**6)
r = x - 0.8 * y
assert abs(torch.cov(torch.stack([r, y]))[0, 1]) < 0.01 and abs(r.var() - 0.36) < 0.01
print("ok")
```

## 13. 总结

| 工具 | 一句话 | 公式 | 典型用法 |
|---|---|---|---|
| 边缘化、贝叶斯 | 边缘分布要积掉 latent，难算；后验 = 似然 × 先验 / 证据 | [式 (2)](#eq-2)、[式 (4)](#eq-4) | latent 变量模型的困难所在；扩散后验 |
| 期望线性性 | 对任意变量成立；方差相加需要不相关 | [式 (5)](#eq-5)、[式 (7)](#eq-7) | 推导中提出常数、拆分求和 |
| 条件期望 | MSE 的最优解 | [式 (9)](#eq-9) | 扩散、Flow Matching 用 MSE 训练的原因 |
| 蒙特卡洛 | 采样平均代替积分，误差按样本数的平方根下降 | [式 (10)](#eq-10) | mini-batch 损失；随机采样时间步 |
| 重要性采样 | 从 $$q$$ 采样、乘权重 $$p/q$$；$$q$$ 太窄时方差爆炸 | [式 (10a)](#eq-10a)、[式 (10b)](#eq-10b) | PPO / GRPO 的重要性比率；NeRF 的粗到细采样 |
| 重参数化 | 采样 = 标准噪声的缩放和平移 | [式 (14)](#eq-14) | VAE、扩散加噪 |
| 独立高斯相加 | 方差相加，仍是高斯 | [式 (15)](#eq-15) | DDPM 的一步加噪闭式解 |
| 配方 | 精度相加，均值按精度加权 | [式 (16)](#eq-16) | 扩散的后验 |
| 联合高斯的条件分布 | 条件均值是线性回归，条件协方差是舒尔补、与观测值无关 | [式 (16a)](#eq-16a) | 扩散反向方差的上界 $$\beta_t$$；Flow Matching 一维例子的闭式速度场 |
| 变量替换 | 密度除以 Jacobian 行列式 | [式 (17)](#eq-17) | Normalizing Flow；连续性方程 |
| KL 散度 | 非负、不对称；前向覆盖、反向锁峰 | [式 (20)](#eq-20)–[(23)](#eq-23) | VAE 正则项；DMD |
| 最大似然 | 等价于最小化前向 KL；MSE、BCE、CE（cross entropy）都是负对数似然 | [式 (26)](#eq-26) | 几乎所有训练目标 |
| Jensen 不等式 | 凹函数：函数的期望不超过期望的函数 | [式 (27)](#eq-27) | KL 非负；ELBO 是下界 |
| ELBO | 对数似然 = ELBO + 近似后验与真实后验的 KL | [式 (28)](#eq-28)、[式 (29)](#eq-29) | VAE、扩散的训练目标 |
| Score、Tweedie | 噪声预测乘以 $$-1/\sigma_t$$ 就是 score | [式 (30)](#eq-30)–[(34)](#eq-34) | score 视角的扩散；Langevin、SDE |
| Euler、Heun | 1 阶、2 阶 ODE 解法 | [式 (36)](#eq-36)、[式 (37)](#eq-37) | DDIM、Flow Matching 采样器 |
| 二次型期望 | 中心化二次型的期望等于 tr(AΣ) | [式 (40)](#eq-40) | 高斯 KL 推导 |
| SVD | 最优低秩近似 | [式 (41)](#eq-41) | LoRA |
| PCA | 线性降维：最大投影方差 = 最小重建误差，可用 SVD 直接求解 | [式 (42)](#eq-42) | 线性 AutoEncoder 对照、SMPL 形状基底 |

## 14. 自检

1. 一维高斯 $$\mathcal{N}(0, 0.1^2)$$ 在 0 处的密度约为 3.99，大于 1。这和“概率不超过 1”矛盾吗？
2. $$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$$ 什么时候成立？DDPM 把多步加噪合成一步时用到了哪个条件？
3. 用 MSE 训练一个网络从 $$x_t$$ 预测 $$x_0$$，训练到最优时它输出什么？为什么在不确定的地方输出会变模糊？
4. 重参数化 $$x = \mu + \sigma\epsilon$$ 解决了什么问题？如果直接调用“从 $$\mathcal{N}(\mu, \sigma^2)$$ 采样”，梯度会怎样？
5. $$z \sim \mathcal{N}(0, 1)$$，$$x = 3z$$。用变量替换公式写出 $$x$$ 的密度，并说明为什么要除以 3。
6. 为什么最小化交叉熵和最小化 $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ 等价？
7. 用一个高斯去拟合双峰分布，前向 KL 和反向 KL 的解分别是什么样子？最大似然对应哪一个？
8. ELBO 和 $$\log p_\theta(x)$$ 差多少？什么情况下两者相等？
9. score $$\nabla_x \log p(x)$$ 为什么不需要知道归一化常数？对 $$\mathcal{N}(\mu, \sigma^2 I)$$，score 指向哪里？
10. 由 Tweedie 公式，噪声预测网络 $$\epsilon_\theta(x_t, t)$$ 和 score 是什么关系？
11. Euler 法和 Heun 法的阶数分别是多少？步数从 16 增加到 32，两者的误差大约各变成原来的几分之一？
12. $$\operatorname{tr}(ABC) = \operatorname{tr}(BCA)$$ 一定成立吗？$$\operatorname{tr}(ABC) = \operatorname{tr}(ACB)$$ 呢？
13. $$(x, y)$$ 联合高斯，$$\operatorname{Var}(x) = 4$$，$$\operatorname{Var}(y) = 1$$，$$\operatorname{Cov}(x, y) = 1.6$$。观测到 $$y$$ 之后，$$x$$ 的条件方差是多少？观测到 $$y = 0$$ 和 $$y = 3$$ 时，条件分布有什么区别？
14. 训练集只有 $$n$$ 个样本时，最大似然精确地在最小化哪个 KL 散度？如果模型可以任意分配概率，最优解是什么？这对生成模型意味着什么？
15. 为什么 JS 散度不超过 $$\log 2$$？什么时候取到 $$\log 2$$？这对原始 GAN 的训练有什么影响？
16. Langevin 采样 [式 (31)](#eq-31) 如果去掉噪声项，或者去掉 score 项，分别会发生什么？

<details markdown="1">
<summary>参考答案</summary>

1. 不矛盾。密度不是概率，概率是密度在区间上的积分（[式 (1)](#eq-1)）。$$\mathcal{N}(0, 0.1^2)$$ 的曲线又高又窄，曲线下的总面积仍然是 1。
2. 两个变量不相关时成立（[式 (7)](#eq-7)），独立是一个充分条件。DDPM 每一步加的噪声互相独立，所以方差可以直接相加，再加上“独立高斯之和仍是高斯”（[式 (15)](#eq-15)），多步加噪就合成了一步。
3. 输出条件期望 $$\mathbb{E}[x_0 \mid x_t]$$（[式 (9)](#eq-9)）。一个 $$x_t$$ 可能来自多个不同的 $$x_0$$ 时，条件期望是它们的加权平均，平均之后的图像就是模糊的。背景中的例子里，$$x_t = 0.5$$ 时最优预测是 0.964，而不是 $$\pm 1$$ 中的某一个。
4. 采样这一步本身不可导，梯度传不回 $$\mu$$ 和 $$\sigma$$。改写成固定噪声 $$\epsilon$$ 的可导变换后，$$\partial x / \partial \mu = 1$$，$$\partial x / \partial \sigma = \epsilon$$，梯度可以正常反向传播（[式 (14)](#eq-14)，见[神经网络基础第 2.3 节](/deep-learning/nn-basics/#23-反向传播与-autograd)）。
5. $$p_x(x) = \varphi(x/3) / 3$$，即 $$\mathcal{N}(0, 9)$$。变换把长度拉伸了 3 倍，同样的概率摊在 3 倍宽的区间上，密度就要除以 3（[式 (17)](#eq-17)）。
6. 由 [式 (20)](#eq-20)，$$\mathrm{KL}(p \Vert q) = H(p, q) - H(p)$$，$$H(p_{\text{data}})$$ 只由数据决定，和参数无关，所以两者的最优参数相同。最大似然也和它们等价（[式 (26)](#eq-26)）。
7. 前向 KL 要求 $$q$$ 覆盖 $$p$$ 的所有区域，解是一个横跨两个峰的宽高斯；反向 KL 允许 $$q$$ 忽略 $$p$$ 的一部分，解是贴住其中一个峰的窄高斯。最大似然对应前向 KL。
8. 差 $$\mathrm{KL}\big(q(z) \Vert p_\theta(z \mid x)\big)$$（[式 (28)](#eq-28)）。KL 非负，所以 ELBO 是下界；$$q$$ 等于真实后验时 KL 为 0，两者相等。
9. $$\log p = \log \tilde p - \log Z$$，$$Z$$ 和 $$x$$ 无关，对 $$x$$ 求导后消失。高斯的 score 是 $$-(x - \mu)/\sigma^2$$，从 $$x$$ 指回均值，离均值越远越大。
10. $$\nabla_{x_t} \log p_t(x_t) \approx -\epsilon_\theta(x_t, t) / \sigma_t$$（[式 (34)](#eq-34)）：噪声预测乘以 $$-1/\sigma_t$$ 就是 score。
11. Euler 是 1 阶，Heun 是 2 阶。步数翻倍、步长减半时，Euler 的误差约变为 1/2，Heun 约变为 1/4。
12. 第一个一定成立，迹对循环置换不变；第二个一般不成立，因为 $$ACB$$ 不是 $$ABC$$ 的循环置换。
13. 由[式 (16a)](#eq-16a)，条件方差是 $$4 - 1.6^2 / 1 = 1.44$$，即 $$(1 - \rho^2) \times 4$$，其中 $$\rho = 1.6 / (2 \times 1) = 0.8$$，比边缘方差 4 小。条件方差与观测值无关，所以 $$y = 0$$ 和 $$y = 3$$ 时方差都是 1.44；区别只在条件均值 $$\mu_x + 1.6\,(y - \mu_y)$$，它随 $$y$$ 线性变化。
14. 由[式 (25b)](#eq-25b)，有限样本时 MLE 精确地最小化 $$\mathrm{KL}(\hat p_{\text{data}} \Vert p_\theta)$$，$$\hat p_{\text{data}}$$ 是样本频率构成的经验分布；只有 $$n \to \infty$$ 时，大数定律才把它换成 $$p_{\text{data}}$$。模型能任意分配概率时，最优解是 $$p_\theta = \hat p_{\text{data}}$$，概率全放在训练样本上，生成模型只会复现训练集；能生成新样本，靠的是模型容量有限和网络结构带来的平滑性。
15. $$m = \frac12(p + q) \ge \frac12 p$$，所以 $$\mathrm{KL}(p \Vert m) \le \log 2$$，$$\mathrm{KL}(q \Vert m)$$ 同理，平均起来也不超过 $$\log 2$$。$$p$$ 和 $$q$$ 完全不重叠时取到 $$\log 2$$。生成分布和数据分布不重叠时，不管生成分布离数据近还是远，JS 都是常数 $$\log 2$$，生成器得不到“往哪边移”的梯度。
16. 去掉噪声项就是在 $$\log p$$ 上做梯度上升，所有点都收敛到峰顶，采不出分布的宽度；去掉 score 项就是纯随机游走，方差每步增加 $$2\eta$$，越走越散。一维标准高斯上两项一起作用，平稳方差是 $$2/(2 - \eta) \approx 1$$。

</details>

## 15. 要点回顾

- 连续变量的密度不是概率，可以大于 1；取某一个精确值的概率为 0，但密度一般不为 0。
- 期望的线性性对任意变量成立；方差直接相加需要两个变量不相关（[式 (7)](#eq-7)）。
- 用 MSE 训练的网络学到的是条件期望（[式 (9)](#eq-9)），所以扩散模型的噪声预测是“平均噪声”。
- 从另一个分布 $$q$$ 采样时，每个样本乘以重要性权重 $$p/q$$ 仍得到无偏估计（[式 (10a)](#eq-10a)）；$$q$$ 应在 $$p\,\lvert f\rvert$$ 大的地方也大，比 $$p$$ 窄时方差可能无穷大。PPO / GRPO 的比率 $$\pi_\theta / \pi_{\theta_{\text{old}}}$$ 就是这个权重。
- 高斯的三个核心性质：重参数化、独立高斯相加方差相加、高斯先验乘高斯似然仍是高斯（配方）。
- 联合高斯的条件分布仍是高斯：条件均值是对 $$y$$ 的线性回归，条件协方差是舒尔补 $$\Sigma_{xx} - \Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}$$，与观测值无关、不超过边缘协方差（[式 (16a)](#eq-16a)）。
- 变量替换时，密度要除以 Jacobian 行列式的绝对值（[式 (17)](#eq-17)）。
- 最小化交叉熵、最小化前向 KL、最大似然三者等价；前向 KL 覆盖所有峰，反向 KL 锁定一个峰。
- 平均对数似然按取值分组就是 $$\sum_x \hat p_{\text{data}}(x)\log p_\theta(x)$$：有限样本时 MLE 精确地最小化到经验分布的 KL，大数定律再让经验分布趋于真实分布。
- 对数似然等于 ELBO 加上一个非负的 KL（[式 (28)](#eq-28)），近似后验等于真实后验时取等号。
- Score 与归一化常数无关；由 Tweedie 公式，噪声预测网络乘以 $$-1/\sigma_t$$ 就是 score（[式 (34)](#eq-34)）。
- Euler 是 1 阶、Heun 是 2 阶，步数翻倍时误差分别减半和降为四分之一。
- $$\operatorname{tr}(AB) = \operatorname{tr}(BA)$$ 总成立；三个矩阵只能循环置换。
- PCA 先中心化，再用协方差特征分解或 SVD 找前 $$k$$ 个正交主成分；最大化投影方差与最小化重建误差等价，且线性 AutoEncoder + MSE 的最优子空间与 PCA 一致（[式 (42)](#eq-42)）。
- 易错点：`torch.distributions.Normal(mu, sigma)` 的第二个参数是标准差，而 $$\mathcal{N}(\mu, \sigma^2)$$ 的第二个参数是方差；score 是对数据 $$x$$ 求梯度，不是对参数求梯度。
