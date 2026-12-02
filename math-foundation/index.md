---
date: 2026-11-04 21:50:00 -0800
tags: [Math]
keywords: >-
  probability, Bayes rule, conditional expectation, Monte Carlo, Gaussian distribution, reparameterization, change of variables, Jacobian, entropy, cross entropy, KL divergence, maximum likelihood, Jensen inequality, ELBO, score function, Langevin dynamics, Tweedie formula, ODE, Euler method, trace, SVD, low rank.
summary: >-
  后续 VAE、GAN、扩散模型、Flow Matching、Transformer 各篇用到的数学，集中在这一篇：概率与贝叶斯、期望方差与条件期望、蒙特卡洛估计、高斯分布的各种性质、变量替换、熵与 KL 散度、最大似然、Jensen 不等式与 ELBO、score 函数与 Tweedie 公式、ODE 与 Euler 法、迹和低秩分解。每条结论都附有可以运行的数值验证，并标出它在哪一篇里用到。
layout: note
title: "深度学习中的数学基础"
description: "The math behind the generative-model posts: probability, expectation, Gaussians, change of variables, KL divergence, maximum likelihood, ELBO, score functions, Tweedie's formula, ODE solvers and linear algebra, each with a numerical check."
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
- <a id="ref-8"></a>**[8] 两个高斯之间的 KL**：*KL divergence between two univariate Gaussians*. Cross Validated. [stats.stackexchange.com/questions/7440](https://stats.stackexchange.com/questions/7440/kl-divergence-between-two-univariate-gaussians)。[第 7.4 节](#74-两个高斯之间的-kl)一维情形的推导参考了这里的回答。

## 0. 全文路线

| 节 | 内容 | 要点 | 主要用在 |
|---|---|---|---|
| [1. 背景](#1-背景) | 生成模型需要哪几类数学 | 四类问题对应四组工具 | 全文 |
| [3. 概率基础](#3-概率基础) | 概率密度、联合 / 边缘 / 条件分布、贝叶斯、似然、马尔可夫链 | 带 latent（隐变量）的模型，难点都来自边缘化积分 | [VAE 第 4.1 节的推导](/deep-learning/generative-models-1-vae/#41-vae-的推导以及证据下界-elbo)、[扩散原理第 4.3 节的后验](/deep-learning/diffusion-study/#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差) |
| [4. 期望与方差](#4-期望方差与协方差) | 线性性、方差可加的条件、条件期望、蒙特卡洛 | MSE 的最优解是条件期望 | 所有损失函数都是期望；[Flow Matching 第 4.2 节](/deep-learning/flow-matching/#42-边缘速度场条件速度的条件期望) |
| [5. 高斯分布](#5-高斯分布) | 重参数化、独立相加、配方、高维球壳 | 线性变换、相加、相乘后仍是高斯 | [DDPM 第 5 节的前向加噪](/deep-learning/ddpm-from-scratch/#5-前向加噪forward-process)、[扩散原理第 4.3 节的后验](/deep-learning/diffusion-study/#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差) |
| [6. 变量替换](#6-变量替换与-jacobian) | Jacobian 行列式 | 密度要除以体积放大的倍数 | Normalizing Flow、[Flow Matching 第 3.2 节的连续性方程](/deep-learning/flow-matching/#32-连续性方程) |
| [7. 信息论](#7-信息论熵交叉熵与-kl-散度) | 熵、交叉熵、KL、前向与反向 KL、JS 散度 | KL 非负、不对称；前向覆盖，反向锁峰 | [VAE 第 4.2 节的 KL 项](/deep-learning/generative-models-1-vae/#42-vae-损失的计算)、[GAN 第 3.4 节的 JS 散度](/deep-learning/generative-models-2-gan/#34-全局最优生成器的目标是-js-散度)、[实时视频扩散的 DMD](/deep-learning/fast-video-diffusion/) |
| [8. 最大似然](#8-最大似然估计) | MLE 与 KL、MSE、交叉熵的关系 | 常用损失都是负对数似然 | 几乎所有训练目标 |
| [9. Jensen 与 ELBO](#9-jensen-不等式与-elbo) | latent 变量模型的下界 | 对数似然 = ELBO + KL | [VAE 第 4.1 节](/deep-learning/generative-models-1-vae/#41-vae-的推导以及证据下界-elbo)、[扩散原理第 4.2 节](/deep-learning/diffusion-study/#42-证据下界-elbo) |
| [10. Score 函数](#10-score-函数) | score、Langevin 采样、Tweedie 公式 | 预测噪声等价于估计 score | 扩散模型的 score 视角、DMD |
| [11. ODE 数值解](#11-ode-与数值解法) | Euler、Heun、SDE | 1 阶和 2 阶方法的误差差别 | [DDIM 第 4.2 节](/deep-learning/ddim/#42-确定性-ddim-是一个-ode-的-euler-法)、[Flow Matching 第 7.3 节](/deep-learning/flow-matching/#73-采样eulerheun-和-cfg) 的采样器 |
| [12. 线性代数](#12-线性代数) | 点积与余弦、迹、二次型期望、SVD 与低秩，最后是全文的代码检查 | 迹的循环置换；最优低秩近似 | [Transformer](/deep-learning/transformer-study/) 注意力、[CLIP 第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)、[LoRA 第 3.3 节](/deep-learning/lora/#33-低秩假设) |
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
4. **训练好之后怎样采样**：score 函数、Langevin 采样和 ODE 数值解法（第 10、11 节）。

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
| $$a_t, \sigma_t$$ | 加噪 $$x_t = a_t x_0 + \sigma_t\epsilon$$ 的信号系数和噪声标准差；DDPM 中 $$a_t = \sqrt{\bar\alpha_t}$$，$$\sigma_t = \sqrt{1 - \bar\alpha_t}$$ | `a`、`s` | 标量 |
| $$h$$ | ODE 数值解法的步长 | `h` | 标量 |
| $$\operatorname{tr}(A)$$、$$\lvert A \rvert$$ | 矩阵的迹、行列式 | `torch.trace(A)`、`torch.linalg.det(A)` | 标量 |
| $$s_i$$ | 矩阵的第 $$i$$ 个奇异值（只在第 12.4 节出现，和 score $$s(x)$$ 无关） | `S[i]` | 标量 |

`D` 是 `torch.distributions` 的简写。正文中“式 (n)”指本文第 n 个编号公式，点击可跳转。

## 3. 概率基础

生成模型的目标是学习数据的概率分布，并从中采样。本节介绍描述概率分布的基本工具：如何描述一个随机变量（3.1），多个变量之间如何关联（3.2），已知一个变量时如何推断另一个（3.3），两个常被混淆的概念“概率”和“似然”（3.4），以及扩散模型用到的马尔可夫链（3.5）。

### 3.1 概率质量、概率密度和累积分布

随机变量的取值是不确定的，需要一个函数描述它取各个值的可能性。离散变量和连续变量用的函数不同。

**离散随机变量**用**概率质量函数**（PMF）描述，它直接给出取某个值的概率：

$$
p(x) = P(X = x), \qquad \sum_x p(x) = 1.
$$

**连续随机变量**用**概率密度函数**（PDF）描述。密度本身不是概率，落在一个区间里的概率才是密度在这个区间上的积分：

<span id="eq-1"></span>

$$
P(a \le X \le b) = \int_a^b p(x)\,dx, \qquad p(x) \ge 0, \qquad \int_{-\infty}^{\infty} p(x)\,dx = 1. \tag{1}
$$

由此有两个容易混淆的结论：

- 连续变量取**某一个精确值**的概率是 0（区间长度为 0，积分为 0），但这一点的**密度** $$p(x)$$ 一般不是 0。
- 密度可以大于 1。例如 $$\mathcal{N}(0, 0.1^2)$$ 在 0 处的密度约为 3.99，只要整条曲线下的面积是 1 即可。

**累积分布函数**（CDF）给出变量不超过某个值的概率。它是密度从负无穷开始的积分；反过来，对 CDF 求导就得到密度：

$$
F(x) = P(X \le x) = \int_{-\infty}^{x} p(u)\,du, \qquad F'(x) = p(x).
$$

### 3.2 联合、边缘和条件分布

一个模型里通常不止一个随机变量，例如 VAE 里有图像 $$x$$ 和 latent $$z$$（见[VAE 篇第 4 节](/deep-learning/generative-models-1-vae/#4-vae-原理推导)）。描述多个变量需要三种分布。

两个变量的**联合分布** $$p(x, z)$$ 描述它们同时取某些值的可能性。由它可以得到另外两种分布。

**边缘分布**：只关心其中一个变量时，把另一个变量积掉（离散时求和）。这一步叫**边缘化**（marginalization）：

<span id="eq-2"></span>

$$
p(x) = \int p(x, z)\,dz. \tag{2}
$$

**条件分布**：固定一个变量的取值后，另一个变量的分布：

$$
p(z \mid x) = \frac{p(x, z)}{p(x)}.
$$

把条件分布的定义反过来写就是**乘法法则**（product rule），推广到多个变量就是**链式法则**：

<span id="eq-3"></span>

$$
p(x, z) = p(x \mid z)\,p(z), \qquad p(x_1, \dots, x_n) = p(x_1)\prod_{i=2}^{n} p(x_i \mid x_1, \dots, x_{i-1}). \tag{3}
$$

链式法则是自回归模型（PixelRNN、GPT）的基础：一张图或一句话的概率，等于逐个元素在“已经生成的部分”条件下的概率连乘。

**独立**指知道 $$x$$ 对 $$z$$ 没有任何信息。数学上表示为联合分布等于边缘分布之积，等价于条件分布等于边缘分布：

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

训练神经网络时最小化的损失，几乎都是某个量在数据分布下的**平均值**，也就是期望。本节介绍期望和方差的定义与运算规则（4.1、4.2），以及两个在生成模型里特别重要的结论：条件期望是 MSE 的最优解（4.3），期望可以用采样平均来估计（4.4）。

### 4.1 期望

期望是随机变量按概率加权的平均值：

$$
\mathbb{E}[X] = \int x\,p(x)\,dx \quad(\text{连续}),\qquad \mathbb{E}[X] = \sum_i x_i\,p(x_i) \quad(\text{离散}).
$$

对一个函数 $$f(X)$$ 求期望，不需要先求 $$f(X)$$ 的分布，直接用 $$X$$ 的分布加权即可：

$$
\mathbb{E}[f(X)] = \int f(x)\,p(x)\,dx.
$$

**期望是线性的**，对任意的 $$X, Y$$ 都成立，不需要独立：

<span id="eq-5"></span>

$$
\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c. \tag{5}
$$

一个特例是常数 1 的期望，它对任何分布都等于 1：

$$
\mathbb{E}[1] = \int p(x)\,dx = 1.
$$

推导中常把与 $$x$$ 无关的项直接提到期望外面，依据就是这两条。

**乘积的期望**只有在独立时才能拆开：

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

```python
import torch
x = torch.randn(2_000_000)
y = 0.5 * x + 0.8 * torch.randn(2_000_000)          # y 和 x 相关
cov = torch.cov(torch.stack([x, y]))[0, 1]
print((x + y).var(), x.var() + y.var() + 2 * cov)   # 两者相等，约 2.89
print(x.var() + y.var())                            # 约 1.89，漏掉协方差项就错了
```

### 4.3 条件期望

条件期望是“已知 $$Y = y$$ 时 $$X$$ 的平均值”。它的结果随 $$y$$ 而变，所以是 $$y$$ 的函数：

$$
\mathbb{E}[X \mid Y = y] = \int x\,p(x \mid y)\,dx.
$$

两条性质在后文反复使用。

**（1）全期望公式**（tower property）：先在条件下求平均，再对条件求平均，等于直接求平均：

$$
\mathbb{E}\big[\mathbb{E}[X \mid Y]\big] = \mathbb{E}[X].
$$

**（2）条件期望是 MSE 意义下的最优预测。** 用 $$Y$$ 的任意函数 $$g(Y)$$ 去预测 $$X$$，均方误差可以分解为两项：

<span id="eq-9"></span>

$$
\mathbb{E}\big[(X - g(Y))^2\big] = \mathbb{E}\big[(X - \mathbb{E}[X \mid Y])^2\big] + \mathbb{E}\big[(\mathbb{E}[X \mid Y] - g(Y))^2\big]. \tag{9}
$$

推导方法是把 $$X - g$$ 写成 $$(X - \mathbb{E}[X \mid Y]) + (\mathbb{E}[X \mid Y] - g)$$ 再展开平方，交叉项在给定 $$Y$$ 时期望为 0。第一项和 $$g$$ 无关，第二项在 $$g = \mathbb{E}[X \mid Y]$$ 时为 0，所以最优预测是

$$
g^*(Y) = \mathbb{E}[X \mid Y].
$$

这条性质解释了扩散模型为什么用 MSE 训练。网络 $$\epsilon_\theta(x_t, t)$$ 用 MSE 去拟合噪声 $$\epsilon$$，最优解就是 $$\mathbb{E}[\epsilon \mid x_t]$$，即“看到 $$x_t$$ 后对噪声的最佳猜测”。所以模型学到的是一个**平均值**，在不确定的地方会输出模糊的结果。[第 10.4 节](#104-tweedie-公式预测噪声等价于估计-score) 会把它和 score 联系起来。

```python
# 下面“手算一遍”的例子：x0 等概率取 ±1，观测 xt = x0 + 0.5·噪声。
# E[x0 | xt] = tanh(xt / 0.25)
N = 2_000_000
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1
xt = x0 + 0.5 * torch.randn(N)
print(((x0 - torch.tanh(xt / 0.25)) ** 2).mean())   # 0.068：条件期望
print(((x0 - xt.clamp(-1, 1)) ** 2).mean())         # 0.125：另一个看起来合理的预测
```

#### 手算一遍：从带噪的观测猜原值

下面用一个手算的小例子把贝叶斯公式和条件期望串起来：$$x_0$$ 等概率取 $$-1$$ 或 $$+1$$，能观测到的是加了噪声的 $$x_t = x_0 + 0.5\,\epsilon$$，$$\epsilon \sim \mathcal{N}(0, 1)$$。现在观测到 $$x_t = 0.5$$，$$x_0$$ 应该是多少？

用贝叶斯公式（[式 (4)](#eq-4)）。两种取值的先验都是 $$1/2$$；似然是高斯密度 $$\propto \exp\big(-(x_t - x_0)^2 / (2 \times 0.25)\big)$$，两种情况的归一化常数相同，相除时会消掉：

- $$x_0 = +1$$：$$\exp(-0.5^2 / 0.5) = e^{-0.5} \approx 0.6065$$；
- $$x_0 = -1$$：$$\exp(-1.5^2 / 0.5) = e^{-4.5} \approx 0.0111$$。

所以

$$
P(x_0 = +1 \mid x_t = 0.5) = \frac{0.6065}{0.6065 + 0.0111} \approx 0.982, \qquad \mathbb{E}[x_0 \mid x_t = 0.5] = 0.982 - 0.018 = 0.964.
$$

一般地，$$\mathbb{E}[x_0 \mid x_t] = \tanh(x_t / 0.25)$$，代入 $$x_t = 0.5$$ 得 $$\tanh 2 \approx 0.964$$。这个后验均值就是上面说的 MSE 意义下对 $$x_0$$ 的最佳预测，也就是扩散模型的去噪网络要学的量；[第 10.4 节](#104-tweedie-公式预测噪声等价于估计-score)的 Tweedie 公式说明它可以由加噪后分布的 score 算出来。

#### 一个可以运行的最小例子

用采样验证上面的结果：生成大量 $$(x_0, x_t)$$ 对，只保留 $$x_t$$ 落在 0.5 附近的样本，它们的 $$x_0$$ 平均值就是条件期望 $$\mathbb{E}[x_0 \mid x_t = 0.5]$$。

```python
import math
import torch

N = 4_000_000
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1     # 等概率取 ±1
xt = x0 + 0.5 * torch.randn(N)
near = (xt - 0.5).abs() < 0.02                      # 只保留 xt ≈ 0.5 的样本
print(x0[near].mean(), math.tanh(2.0))              # 都约为 0.964
```

### 4.4 蒙特卡洛估计

期望是积分，高维时算不出来。蒙特卡洛方法的思路是从分布中采样若干个点，用样本平均代替积分：

<span id="eq-10"></span>

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{n}\sum_{i=1}^{n} f(x_i), \qquad x_i \sim p. \tag{10}
$$

这个估计是无偏的，误差的标准差按 $$1/\sqrt{n}$$ 缩小，和维度无关。

训练时每个 mini-batch 的平均损失，就是对“整个数据集上的期望损失”的蒙特卡洛估计；扩散模型每个样本只随机抽一个时间步 $$t$$ 和一份噪声 $$\epsilon$$，也是同样的道理。

```python
for n in [100, 10_000, 1_000_000]:
    print(n, (torch.randn(n) ** 2).mean())   # E[x²] = 1：0.88、1.0007、0.999
```

## 5. 高斯分布

高斯分布（正态分布）是生成模型里最常用的分布：扩散模型加的噪声、VAE 的 latent 先验、Flow Matching（见[Flow Matching 篇第 4 节](/deep-learning/flow-matching/#4-flow-matching)）的起点都是标准高斯。它好用的原因是一组非常简洁的性质：线性变换后仍是高斯，独立高斯相加仍是高斯，高斯乘高斯仍是高斯。本节依次介绍定义（5.1）、均值和方差（5.2）、重参数化（5.3）、两条组合性质（5.4、5.5），以及高维高斯一个反直觉的特点（5.6）。

### 5.1 定义

一维高斯分布 $$x \sim \mathcal{N}(\mu, \sigma^2)$$ 由均值 $$\mu$$ 和方差 $$\sigma^2$$ 决定，密度是一条以 $$\mu$$ 为中心的钟形曲线：

<span id="eq-11"></span>

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\Big(-\frac{(x - \mu)^2}{2\sigma^2}\Big). \tag{11}
$$

$$d$$ 维高斯分布 $$x \sim \mathcal{N}(\mu, \Sigma)$$ 由均值向量 $$\mu \in \mathbb{R}^d$$ 和对称正定的协方差矩阵 $$\Sigma \in \mathbb{R}^{d \times d}$$ 决定：

<span id="eq-12"></span>

$$
p(x) = \frac{1}{(2\pi)^{d/2}\lvert\Sigma\rvert^{1/2}} \exp\!\Big(-\frac12 (x - \mu)^\top \Sigma^{-1} (x - \mu)\Big). \tag{12}
$$

当 $$\Sigma = \sigma^2 I$$ 时，各维度独立、方差相同，记作 $$\mathcal{N}(\mu, \sigma^2 I)$$。扩散模型里的噪声都是这种情形。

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

**均值为 0。** $$x\,\varphi(x)$$ 是奇函数（$$f(-x) = -f(x)$$），在对称区间上的积分为 0。也可以直接求原函数。由于

$$
\frac{d}{dx}\big(-e^{-x^2/2}\big) = x\,e^{-x^2/2},
$$

所以

$$
\mathbb{E}[x] = \frac{1}{\sqrt{2\pi}}\Big[-e^{-x^2/2}\Big]_{-\infty}^{\infty} = 0.
$$

**方差为 1。** 用分部积分，取 $$u = x$$，$$dv = x\,e^{-x^2/2}dx$$，则 $$v = -e^{-x^2/2}$$：

$$
\int_{-\infty}^{\infty} x^2 e^{-x^2/2}\,dx = \Big[-x\,e^{-x^2/2}\Big]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx = 0 + \sqrt{2\pi}.
$$

边界项为 0，是因为 $$e^{-x^2/2}$$ 趋于 0 的速度远快于 $$x$$ 增长的速度。于是

$$
\operatorname{Var}(x) = \mathbb{E}[x^2] - \mathbb{E}[x]^2 = \frac{\sqrt{2\pi}}{\sqrt{2\pi}} - 0 = 1.
$$

**一般情形不需要再积一次分。** 若 $$\epsilon \sim \mathcal{N}(0, 1)$$，令 $$x = \mu + \sigma\epsilon$$，由 [式 (5)](#eq-5) 和[第 4.2 节](#42-方差和协方差)的缩放性质，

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

```python
Sigma = torch.tensor([[2.0, 0.6], [0.6, 1.0]]); mu = torch.tensor([1.0, -2.0])
L = torch.linalg.cholesky(Sigma)                  # L @ L.T == Sigma
x = mu + torch.randn(2_000_000, 2) @ L.T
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

设先验 $$x \sim \mathcal{N}(m_0, v_0)$$，观测 $$y \mid x \sim \mathcal{N}(x, v_1)$$。由贝叶斯公式（[式 (4)](#eq-4)），后验正比于两个高斯密度的乘积，指数部分是 $$x$$ 的二次函数：

$$
-\frac{(x - m_0)^2}{2v_0} - \frac{(y - x)^2}{2v_1} = -\frac12\Big(\frac{1}{v_0} + \frac{1}{v_1}\Big)x^2 + \Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big)x + \text{const}.
$$

而任何指数部分形如

$$
-\frac{1}{2v}x^2 + \frac{m}{v}x + \text{const}
$$

的密度都是 $$\mathcal{N}(m, v)$$。对照两式的系数，得到后验的方差和均值：

<span id="eq-16"></span>

$$
\frac{1}{v_{\text{post}}} = \frac{1}{v_0} + \frac{1}{v_1}, \qquad m_{\text{post}} = v_{\text{post}}\Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big). \tag{16}
$$

即**精度**（方差的倒数）相加，均值是按精度加权的平均。[扩散原理第 4.3 节](/deep-learning/diffusion-study/#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差) 求 $$q(x_{t-1} \mid x_t, x_0)$$ 的均值和方差，用的就是同样的配方步骤，只是系数更多。

```python
m0, v0, y, v1 = 0.0, 1.0, 2.0, 0.5
v_post = 1 / (1 / v0 + 1 / v1)                    # 0.333
m_post = v_post * (m0 / v0 + y / v1)               # 1.333
grid = torch.linspace(-6, 8, 200001)               # 数值验证：直接在网格上归一化
w = torch.softmax(-(grid - m0)**2 / (2*v0) - (y - grid)**2 / (2*v1), 0)
print((w * grid).sum(), (w * (grid - m_post)**2).sum())   # 1.3333, 0.3333
```

### 5.6 高维高斯集中在一个“球壳”上

直觉上，高斯样本应该集中在密度最大的原点附近，但在高维时恰恰相反。$$\epsilon \sim \mathcal{N}(0, I_d)$$ 的模长平方是 $$d$$ 个独立的 $$\epsilon_i^2$$ 之和，每个的期望都是 1，所以

$$
\mathbb{E}\big[\lVert\epsilon\rVert^2\big] = d, \qquad \lVert\epsilon\rVert \approx \sqrt{d}.
$$

而且模长的标准差约为 $$1/\sqrt{2} \approx 0.71$$，不随 $$d$$ 增长。也就是说，高维标准高斯样本几乎都落在半径为 $$\sqrt{d}$$ 的薄球壳上，原点附近反而几乎没有样本：

| 维度 $$d$$ | $$\lVert\epsilon\rVert$$ 的均值 | 标准差 | $$\sqrt d$$ |
|---|---|---|---|
| 2 | 1.24 | 0.65 | 1.41 |
| 64 | 7.96 | 0.71 | 8.00 |
| 4096 | 64.00 | 0.71 | 64.00 |

这解释了 [DDIM 第 7.4 节](/deep-learning/ddim/#74-噪声空间插值) 在噪声空间插值时为什么用球面插值（slerp）而不是直线插值：两个噪声直线连线的中点模长约为 $$\sqrt{d/2}$$，落在了几乎没有样本的区域。

## 6. 变量替换与 Jacobian

对一个随机变量做变换后，新变量的分布是什么？例如 Normalizing Flow 用一个可逆网络把高斯噪声变成图像，就需要知道变换后图像的概率密度。本节给出这个问题的通用公式。

设 $$z$$ 的密度为 $$p_z$$，$$x = f(z)$$，$$f$$ 可逆且可导，则 $$x$$ 的密度是

<span id="eq-17"></span>

$$
p_x(x) = p_z\big(f^{-1}(x)\big)\,\Big\lvert \det \frac{\partial f^{-1}(x)}{\partial x} \Big\rvert = p_z(z)\,\Big\lvert \det \frac{\partial f(z)}{\partial z} \Big\rvert^{-1}. \tag{17}
$$

直观理解是概率质量守恒：$$f$$ 把 $$z$$ 附近的一小块体积放大了 $$\lvert\det J\rvert$$ 倍，同样多的概率摊在更大的体积上，密度就要除以这个倍数。一维时 $$\det J$$ 就是导数 $$f'(z)$$。

**例 1（线性变换）**：$$z \sim \mathcal{N}(0, I)$$，$$x = Az$$。由 [式 (17)](#eq-17)：

$$
p_x(x) = \frac{p_z(A^{-1}x)}{\lvert\det A\rvert},
$$

结果正是 $$\mathcal{N}(0, AA^\top)$$。这也验证了[第 5.2 节](#52-标准高斯的均值和方差)的结论：$$x = \mu + L\epsilon$$ 的密度是 $$\mathcal{N}(\mu, \Sigma)$$，[式 (12)](#eq-12) 中的归一化因子 $$\lvert\Sigma\rvert^{1/2} = \lvert\det L\rvert$$ 正是 Jacobian 带来的。

**例 2（非线性变换）**：$$z \sim \mathcal{N}(0, 1)$$，$$x = e^z$$。此时 $$f'(z) = e^z = x$$，所以

$$
p_x(x) = \frac{\varphi(\log x)}{x},
$$

即对数正态分布。

```python
x = torch.tensor(1.7)
p_formula = torch.distributions.Normal(0., 1.).log_prob(torch.log(x)).exp() / x
p_true = torch.distributions.LogNormal(0., 1.).log_prob(x).exp()
print(p_formula, p_true)                           # 都是 0.2039
```

这个公式是 Normalizing Flow 的全部基础：用一串可逆网络 $$f$$ 把高斯变成数据，用 [式 (17)](#eq-17) 精确计算 $$\log p_x(x)$$ 并做最大似然。它的连续时间版本就是 [Flow Matching 第 3.2 节的连续性方程](/deep-learning/flow-matching/#32-连续性方程)。

## 7. 信息论：熵、交叉熵与 KL 散度

训练生成模型，本质上是让模型分布 $$q$$ 接近数据分布 $$p$$，这需要一个衡量“两个分布差多少”的量，信息论提供了这类工具。本节从熵讲起（7.1），引出最常用的 KL 散度（7.2）及其两个方向的区别（7.3），推导两个高斯之间 KL 的闭式解（7.4），最后介绍 JS 散度（7.5），原始 GAN 的训练目标就与它有关（见[GAN 篇第 3 节](/deep-learning/generative-models-2-gan/#3-gan-原理和推导)）。

### 7.1 熵和交叉熵

一个事件的概率越小，它发生时带来的“信息量”越大，定义为 $$-\log p(x)$$。信息量的期望就是分布的**熵**：

<span id="eq-18"></span>

$$
H(p) = -\mathbb{E}_{x \sim p}[\log p(x)]. \tag{18}
$$

熵衡量分布的不确定性：均匀分布的熵最大，确定性分布的熵为 0。

**交叉熵**（见[神经网络基础第 4.2 节](/deep-learning/nn-basics/#42-交叉熵与-one-hot)）是“数据来自 $$p$$，却用 $$q$$ 来编码”时的平均信息量：

<span id="eq-19"></span>

$$
H(p, q) = -\mathbb{E}_{x \sim p}[\log q(x)]. \tag{19}
$$

分类任务的交叉熵损失就是这个量：$$p$$ 是 one-hot 的真实标签，$$q$$ 是模型输出的 softmax 概率（见[神经网络基础第 4.1 节](/deep-learning/nn-basics/#41-logits-与-softmax)）。此时求和中只有正确类别 $$y$$ 一项不为 0：

$$
H(p, q) = -\log q(y),
$$

即正确类别的负对数概率。

### 7.2 KL 散度

**KL 散度**衡量用 $$q$$ 近似 $$p$$ 时多付出的信息量 [[7]](#ref-7)，它等于交叉熵减去熵：

<span id="eq-20"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{x \sim p}\Big[\log\frac{p(x)}{q(x)}\Big] = H(p, q) - H(p). \tag{20}
$$

它有三条性质：

1. **非负**：$$\mathrm{KL}(p \,\Vert\, q) \ge 0$$，当且仅当 $$p = q$$ 时等于 0（证明见 [第 9.1 节](#91-jensen-不等式)）。
2. **不对称**：一般 $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$，所以它不是距离。
3. **与交叉熵只差一个常数**：$$H(p)$$ 由数据决定，和模型无关。所以最小化交叉熵 $$H(p, q)$$ 和最小化 $$\mathrm{KL}(p \,\Vert\, q)$$ 是一回事。

```python
p = torch.tensor([0.5, 0.25, 0.25]); q = torch.tensor([0.4, 0.4, 0.2])
H  = -(p * p.log()).sum()
CE = -(p * q.log()).sum()
KL = (p * (p / q).log()).sum()
print(CE, H + KL)                                  # 都是 1.0896
print(KL, (q * (q / p).log()).sum())               # 0.0499 vs 0.0541，不对称
```

### 7.3 前向 KL 与反向 KL

由于 KL 不对称，“用 $$q$$ 拟合 $$p$$”时把哪个分布放在前面，结果会完全不同。用一个简单的分布 $$q$$（例如单个高斯）去拟合复杂的 $$p$$（例如双峰）时：

- **前向 KL** $$\mathrm{KL}(p \,\Vert\, q)$$：期望在 $$p$$ 下取。凡是 $$p > 0$$ 而 $$q \approx 0$$ 的地方，$$\log(p/q)$$ 会非常大，所以 $$q$$ 必须**覆盖** $$p$$ 的所有区域（mode covering），结果是一个很宽、横跨两个峰的高斯。最大似然训练就是在最小化前向 KL（[第 8 节](#8-最大似然估计)）。
- **反向 KL** $$\mathrm{KL}(q \,\Vert\, p)$$：期望在 $$q$$ 下取。$$q$$ 只要在自己有质量的地方和 $$p$$ 吻合就行，可以完全忽略 $$p$$ 的其他峰，结果是**锁定**其中一个峰（mode seeking）。VAE 的变分推断、[实时视频扩散](/deep-learning/fast-video-diffusion/) 中的 DMD 最小化的都是反向 KL，后者因此生成清晰但多样性偏低。

<figure>
<img src="/deep-learning/assets/math-foundation/kl-forward-reverse.png" alt="用一个高斯分别按前向 KL 和反向 KL 拟合双峰分布">
<figcaption>用一个高斯拟合双峰分布 p。前向 KL 的解（实线）均值 0、标准差 2.57，覆盖两个峰；反向 KL 的解（虚线）均值 2.50、标准差 0.60，只贴住一个峰。</figcaption>
</figure>

### 7.4 两个高斯之间的 KL

VAE 的正则项、扩散模型 ELBO 中的每一项，都是两个高斯之间的 KL。它有闭式解，下面分一维和多维推导。

**一维情形**，$$p = \mathcal{N}(\mu_1, \sigma_1^2)$$，$$q = \mathcal{N}(\mu_2, \sigma_2^2)$$ [[8]](#ref-8)。把 [式 (11)](#eq-11) 代入对数比：

$$
\log\frac{p(x)}{q(x)} = \log\frac{\sigma_2}{\sigma_1} - \frac{(x - \mu_1)^2}{2\sigma_1^2} + \frac{(x - \mu_2)^2}{2\sigma_2^2}.
$$

对 $$x \sim p$$ 求期望，逐项计算。第二项中 $$\mathbb{E}_p[(x - \mu_1)^2] = \sigma_1^2$$，所以该项为 $$-\frac12$$。第三项把 $$x - \mu_2$$ 写成 $$(x - \mu_1) + (\mu_1 - \mu_2)$$ 展开：

$$
\mathbb{E}_p[(x - \mu_2)^2] = \underbrace{\mathbb{E}_p[(x - \mu_1)^2]}_{\sigma_1^2} + 2(\mu_1 - \mu_2)\underbrace{\mathbb{E}_p[x - \mu_1]}_{0} + (\mu_1 - \mu_2)^2.
$$

三项合起来：

<span id="eq-21"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12. \tag{21}
$$

**多维情形**，$$p = \mathcal{N}(\mu_1, \Sigma_1)$$，$$q = \mathcal{N}(\mu_2, \Sigma_2)$$。把 [式 (12)](#eq-12) 代入对数比：

$$
\log\frac{p(x)}{q(x)} = \frac12\log\frac{\lvert\Sigma_2\rvert}{\lvert\Sigma_1\rvert} - \frac12 (x - \mu_1)^\top\Sigma_1^{-1}(x - \mu_1) + \frac12 (x - \mu_2)^\top\Sigma_2^{-1}(x - \mu_2).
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

**VAE 用到的特例**：$$q = \mathcal{N}(0, I)$$，$$p = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$$。此时 $$\Sigma_2 = I$$，$$\Sigma_1$$ 是对角阵，[式 (22)](#eq-22) 化简为各维度之和：

<span id="eq-23"></span>

$$
\mathrm{KL} = \frac12\sum_{j=1}^{d}\big(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2\big). \tag{23}
$$

```python
D = torch.distributions
m1, s1, m2, s2 = 0.3, 0.7, -0.5, 1.3
kl = math.log(s2 / s1) + (s1**2 + (m1 - m2)**2) / (2 * s2**2) - 0.5
print(kl, D.kl_divergence(D.Normal(m1, s1), D.Normal(m2, s2)))       # 0.4534 两者相等

mu, logvar = torch.tensor([0.5, -1.0, 0.2]), torch.tensor([-0.3, 0.4, 0.0])
kl_vae = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum()
kl_torch = D.kl_divergence(D.Normal(mu, (0.5 * logvar).exp()), D.Normal(0., 1.)).sum()
print(kl_vae, kl_torch)   # 都是 0.7113
```

### 7.5 JS 散度

KL 不对称，并且两个分布不重叠时会变成无穷大。JS 散度把两个分布都和它们的平均 $$m = \frac12(p + q)$$ 比较，得到一个对称、有界的量：

<span id="eq-24"></span>

$$
\mathrm{JS}(p \,\Vert\, q) = \frac12\mathrm{KL}(p \,\Vert\, m) + \frac12\mathrm{KL}(q \,\Vert\, m), \qquad 0 \le \mathrm{JS} \le \log 2. \tag{24}
$$

原始 GAN 在判别器最优时，生成器优化的正是 JS 散度。当 $$p$$ 和 $$q$$ 几乎不重叠时，JS 恒为 $$\log 2$$，不随生成分布的移动而变化，生成器得不到梯度（见[GAN 第 3.8 节](/deep-learning/generative-models-2-gan/#38-训练中的难点)）。这是 WGAN 改用 Wasserstein 距离的原因，见 [GAN 第 3.4 节](/deep-learning/generative-models-2-gan/#34-全局最优生成器的目标是-js-散度) 和 [第 5.2 节](/deep-learning/generative-models-2-gan/#52-wgan-和-wgan-gp)。

## 8. 最大似然估计

有了数据和一个带参数的模型，如何选择参数？最常用的原则是**最大似然估计**（MLE）：选让观测数据出现概率最大的参数。本节说明它和 KL 散度的关系，以及常见的损失函数都是它的特例。

给定独立同分布的数据 $$x_1, \dots, x_n$$ 和模型 $$p_\theta(x)$$，所有数据的联合概率是各自概率的连乘，取对数后变成求和：

<span id="eq-25"></span>

$$
\theta^* = \arg\max_\theta \sum_{i=1}^{n}\log p_\theta(x_i). \tag{25}
$$

**MLE 等价于最小化前向 KL。** $$n \to \infty$$ 时，平均对数似然趋于数据分布下的期望：

$$
\frac1n\sum_{i=1}^{n}\log p_\theta(x_i) \;\to\; \mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)] = -H(p_{\text{data}}, p_\theta).
$$

再由 [式 (20)](#eq-20)，$$H(p_{\text{data}})$$ 与 $$\theta$$ 无关，于是

<span id="eq-26"></span>

$$
\arg\max_\theta \mathbb{E}_{p_{\text{data}}}[\log p_\theta(x)] = \arg\min_\theta H(p_{\text{data}}, p_\theta) = \arg\min_\theta \mathrm{KL}(p_{\text{data}} \,\Vert\, p_\theta). \tag{26}
$$

常用损失都是某个分布假设下的负对数似然：

| 假设模型输出的分布 | 负对数似然（去掉常数） | 对应的损失 |
|---|---|---|
| 高斯 $$\mathcal{N}(\hat y, \sigma^2 I)$$，$$\sigma$$ 固定 | $$\frac{1}{2\sigma^2}\lVert y - \hat y\rVert^2$$ | MSE |
| 伯努利，$$P(y = 1) = \hat p$$ | $$-\big[y\log\hat p + (1 - y)\log(1 - \hat p)\big]$$ | BCE |
| 类别分布，$$P(y = k) = \operatorname{softmax}(\text{logits})_k$$ | $$-\log\hat p_y$$ | 交叉熵 |

例如高斯模型的 MLE 就是样本均值和样本标准差。VAE 解码器用 MSE 还是 BCE 作为重建损失，取决于假设像素服从高斯还是伯努利分布（[VAE 第 4.3 节](/deep-learning/generative-models-1-vae/#43-vae-损失的最终形式)）。

```python
logits, y = torch.randn(10), torch.randint(0, 2, (10,)).float()
p = torch.sigmoid(logits)
bce = -(y * p.log() + (1 - y) * (1 - p).log()).mean()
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

直观上，凹函数的弦在曲线下方，所以“先平均再取 log”比“先取 log 再平均”大。凸函数时不等号反向。

**用它证明 KL 非负：**

$$
-\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_p\Big[\log\frac{q(x)}{p(x)}\Big] \le \log\mathbb{E}_p\Big[\frac{q(x)}{p(x)}\Big] = \log\int q(x)\,dx = \log 1 = 0.
$$

### 9.2 证据下界 ELBO

为了绕开积分 $$\log p_\theta(x) = \log\int p_\theta(x, z)\,dz$$，引入任意一个关于 $$z$$ 的分布 $$q(z)$$（VAE 里就是编码器 $$q_\phi(z \mid x)$$），在积分里乘一下再除一下，然后用 [式 (27)](#eq-27)：

$$
\log p_\theta(x) = \log\mathbb{E}_{z \sim q}\Big[\frac{p_\theta(x, z)}{q(z)}\Big] \ge \mathbb{E}_{z \sim q}\Big[\log\frac{p_\theta(x, z)}{q(z)}\Big] =: \mathrm{ELBO}.
$$

右边是一个对 $$q$$ 的期望，可以用采样估计（[式 (10)](#eq-10)）。不等式差了多少？直接计算可以得到一个等式：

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

下面在一个能算出精确答案的小例子上验证 [式 (28)](#eq-28)。设

$$
z \sim \mathcal{N}(0, 1), \qquad x \mid z \sim \mathcal{N}(z, 0.5^2),
$$

则 $$p(x) = \mathcal{N}(0, 1.25)$$，真实后验是 $$\mathcal{N}(0.8x, 0.2)$$。

```python
D = torch.distributions
x = torch.tensor(1.0)
log_px = D.Normal(0., 1.25 ** 0.5).log_prob(x)                       # -1.4305

def elbo(qm, qs, n=400_000):                                         # 蒙特卡洛估计 ELBO
    z = qm + qs * torch.randn(n)
    log_joint = D.Normal(0., 1.).log_prob(z) + D.Normal(z, 0.5).log_prob(x)
    return (log_joint - D.Normal(qm, qs).log_prob(z)).mean()

print(elbo(0.0, 1.0))           # -4.22：q 取先验，下界很松
print(elbo(0.8, 0.2 ** 0.5))    # -1.4305：q 取真实后验，下界等于 log p(x)
print(D.kl_divergence(D.Normal(0., 1.), D.Normal(0.8, 0.2 ** 0.5)))  # 2.79 = 两者之差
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

<figure>
<img src="/deep-learning/assets/math-foundation/score-langevin.png" alt="二维混合高斯的 score 场和 Langevin 采样结果">
<figcaption>两个等权高斯混合的 score 场（灰色箭头，已归一化长度）和 Langevin 采样 1000 步后的 2000 个点（橙色）。落在右侧峰的比例为 0.498，右峰样本均值 (1.99, 1.00)，与真实值 0.5 和 (2, 1) 吻合。</figcaption>
</figure>

```python
means = torch.tensor([[-2.0, 0.0], [2.0, 1.0]])
def log_p(x):                                          # 两个等权高斯的混合
    comp = torch.distributions.MultivariateNormal(means, 0.3 * torch.eye(2))
    return torch.logsumexp(comp.log_prob(x[:, None, :]), dim=1) + math.log(0.5)

def score(x):                                          # 用 autograd 求 ∇x log p(x)
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(log_p(x).sum(), x)[0]

x, eta = torch.randn(2000, 2) * 3, 0.01
for _ in range(1000):
    x = x + eta * score(x) + (2 * eta) ** 0.5 * torch.randn_like(x)
print((x[:, 0] > 0).float().mean())                    # ≈ 0.5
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

推导：对 $$p_t(x_t)$$ 求梯度，梯度可以穿进积分，并且

$$
\nabla_{x_t} p(x_t \mid x_0) = p(x_t \mid x_0)\cdot\Big(-\frac{x_t - a_t x_0}{\sigma_t^2}\Big).
$$

两边除以 $$p_t(x_t)$$，再用贝叶斯公式 $$p(x_t \mid x_0)\,p(x_0)/p_t(x_t) = p(x_0 \mid x_t)$$：

$$
\nabla\log p_t(x_t) = \int p(x_0 \mid x_t)\Big(-\frac{x_t - a_t x_0}{\sigma_t^2}\Big)dx_0 = -\frac{x_t - a_t\,\mathbb{E}[x_0 \mid x_t]}{\sigma_t^2}.
$$

整理即得 [式 (32)](#eq-32)。再把 $$x_0 = (x_t - \sigma_t\epsilon)/a_t$$ 代入，得到噪声的条件期望：

<span id="eq-33"></span>

$$
\mathbb{E}[\epsilon \mid x_t] = -\sigma_t\,\nabla_{x_t}\log p_t(x_t). \tag{33}
$$

结合 [式 (9)](#eq-9)（MSE 的最优解是条件期望）：用 MSE 训练的噪声预测网络 $$\epsilon_\theta(x_t, t)$$ 的最优解就是 $$\mathbb{E}[\epsilon \mid x_t]$$，所以

<span id="eq-34"></span>

$$
\nabla_{x_t}\log p_t(x_t) \approx -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}. \tag{34}
$$

**DDPM 学到的噪声预测网络，乘以 $$-1/\sigma_t$$ 就是 score 网络。** 这是把 DDPM、score-based 模型和 SDE 统一起来的关键一步。[实时视频扩散](/deep-learning/fast-video-diffusion/) 中 DMD 的“两个 score 之差”，就是两个扩散模型的噪声预测之差乘上这个系数。

```python
# x0 等概率取 ±1，xt = a·x0 + s·ε。真实后验均值 E[x0|xt] = tanh(a·xt / s²)
a, s = 0.8, 0.6
xt = torch.tensor([0.3, -1.1, 2.0], requires_grad=True)
log_pt = torch.logsumexp(torch.distributions.Normal(a * torch.tensor([-1., 1.]), s)
                         .log_prob(xt[:, None]), dim=1)  # 常数 log 0.5 不影响 score
score = torch.autograd.grad(log_pt.sum(), xt)[0]
print((xt + s**2 * score) / a)                   # Tweedie
print(torch.tanh(a * xt / s**2))                 # 精确值，两者相同
```

## 11. ODE 与数值解法

DDIM 和 Flow Matching 都把“从噪声生成图像”描述成一个随时间连续变化的过程，即一个常微分方程（ODE），采样就是数值求解这个 ODE。本节介绍 ODE 的基本概念（11.1）、两种最常用的解法以及它们的精度差别（11.2），最后简单介绍带随机项的 SDE（11.3）。

### 11.1 ODE

常微分方程描述一个量随时间的变化率：

<span id="eq-35"></span>

$$
\frac{dx}{dt} = f(x, t). \tag{35}
$$

$$f$$ 称为**速度场**：在时刻 $$t$$、位置 $$x$$ 处，$$x$$ 往哪个方向、以多快的速度变化。给定起点 $$x(t_0)$$，沿着速度场走出的轨迹是唯一的（$$f$$ 足够光滑时）。DDIM 的确定性采样、Flow Matching 的生成过程，都是从 $$t = 1$$ 的噪声出发，沿着一个学出来的速度场走到 $$t = 0$$。

### 11.2 Euler 法和 Heun 法

大多数 ODE 没有解析解，只能离散成小步去走。记步长为 $$h$$。

**Euler 法**（1 阶）用当前点的速度走一整步：

<span id="eq-36"></span>

$$
x_{n+1} = x_n + h\,f(x_n, t_n). \tag{36}
$$

**Heun 法**（2 阶）先用 Euler 试走一步，再取起点和试走终点两处速度的平均：

<span id="eq-37"></span>

$$
\tilde x = x_n + h\,f(x_n, t_n), \qquad x_{n+1} = x_n + \frac{h}{2}\big[f(x_n, t_n) + f(\tilde x, t_{n+1})\big]. \tag{37}
$$

$$p$$ 阶方法的总误差按 $$h^p$$ 缩小：步数翻倍时，Euler 的误差减半，Heun 的误差变为四分之一。代价是 Heun 每步要算两次 $$f$$，在扩散模型里就是两次网络前向。

```python
def solve(n, method):                    # dx/dt = -x, x(0)=1, 精确解 x(1)=e^{-1}
    h, x = 1.0 / n, 1.0
    for _ in range(n):
        f = -x
        if method == "euler":
            x = x + h * f
        else:                            # heun
            x_try = x + h * f
            x = x + h * 0.5 * (f + (-x_try))
    return x
for n in [2, 4, 8, 16, 32]:
    print(n, abs(solve(n, "euler") - math.exp(-1)), abs(solve(n, "heun") - math.exp(-1)))
```

<figure>
<img src="/deep-learning/assets/math-foundation/euler-heun.png" alt="Euler 和 Heun 在 dx/dt=-x 上的误差随步数的变化" style="max-width:520px">
<figcaption>对数坐标下，Euler 的误差斜率为 −1（1 阶），Heun 为 −2（2 阶）。32 步时 Euler 误差 5.8e-3，Heun 误差 6.1e-5。</figcaption>
</figure>

[DDIM 第 4.2 节](/deep-learning/ddim/#42-确定性-ddim-是一个-ode-的-euler-法) 说明确定性 DDIM 就是某个 ODE 的 Euler 法；[Flow Matching 第 8.2 节](/deep-learning/flow-matching/#82-采样器的阶数) 比较了 Euler 和 Heun 在图像生成上的效果；EDM、DPM-Solver 等采样器则是更高阶、或更贴合扩散 ODE 结构的解法。

### 11.3 SDE 一瞥

如果在 ODE 的每一步再加入随机噪声，就是**随机微分方程**（SDE）：

<span id="eq-38"></span>

$$
dx = f(x, t)\,dt + g(t)\,dw. \tag{38}
$$

$$dw$$ 是布朗运动的增量，离散后就是 $$\sqrt{h}\,z$$，$$z \sim \mathcal{N}(0, I)$$。最简单的解法是 Euler–Maruyama：

$$
x_{n+1} = x_n + h\,f(x_n, t_n) + g(t_n)\sqrt{h}\,z.
$$

Langevin 采样（[式 (31)](#eq-31)）就是一个 SDE 的 Euler–Maruyama 离散，DDPM 的反向采样也是。DDPM 的前向加噪、反向去噪和 DDIM 的 ODE 如何统一到 SDE 框架中，见 [Score SDE 篇](/deep-learning/score-sde/)。

## 12. 线性代数

神经网络的计算几乎都是矩阵运算，而很多推导（高斯 KL、LoRA 的低秩假设）也依赖线性代数中的几个结论。本节介绍代码中最常遇到的形状与相似度（12.1）、迹的性质（12.2）、二次型的期望（12.3），以及低秩分解（12.4）。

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

CLIP 先把图像和文本向量各自归一化到单位长度，再做点积，就是在算余弦相似度（[CLIP 第 4.4 节](/deep-learning/vit-clip/#44-对称对比损失和可学习温度)）。注意力要除以 $$\sqrt{d}$$，是因为 $$d$$ 维独立标准高斯向量的点积方差为 $$d$$（由 [式 (7)](#eq-7)），除以 $$\sqrt d$$ 后方差回到 1，softmax 不会过早饱和。

### 12.2 迹

方阵的**迹**是对角线元素之和 [[3]](#ref-3)：

$$
\operatorname{tr}(A) = \sum_i A_{ii}.
$$

它看似简单，但能把“标量形式的二次型”改写成“矩阵乘积的迹”，从而让期望和矩阵运算交换顺序，是推导高斯 KL 的关键。常用性质如下。

**（1）线性：**

$$
\operatorname{tr}(A + B) = \operatorname{tr}(A) + \operatorname{tr}(B), \qquad \operatorname{tr}(cA) = c\,\operatorname{tr}(A).
$$

**（2）乘积可以交换。** 只要乘积是方阵，即使 $$A$$ 是 $$m \times n$$、$$B$$ 是 $$n \times m$$，也有

$$
\operatorname{tr}(AB) = \operatorname{tr}(BA).
$$

**（3）循环置换不变：**

$$
\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA).
$$

但不能任意换序，一般 $$\operatorname{tr}(ABC) \ne \operatorname{tr}(ACB)$$。

**（4）标量等于自己的迹。** $$a^\top C b$$ 是 $$1 \times 1$$ 的矩阵，再用性质 (3)：

$$
a^\top C b = \operatorname{tr}(a^\top C b) = \operatorname{tr}(C\,b\,a^\top), \qquad a^\top C a = \operatorname{tr}(C\,a a^\top).
$$

**（5）期望与迹可交换。** 迹是求和，期望是线性的，所以

$$
\mathbb{E}[\operatorname{tr}(X)] = \operatorname{tr}(\mathbb{E}[X]).
$$

**（6）与特征值的关系。** 迹等于特征值之和，行列式等于特征值之积：

$$
\operatorname{tr}(A) = \sum_i\lambda_i, \qquad \lvert A\rvert = \prod_i\lambda_i.
$$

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

设 $$x$$ 的均值为 $$\mu$$、协方差为 $$\Sigma$$（不要求高斯），$$A$$ 是常数矩阵。记 $$z = x - \mu$$，用[第 12.2 节](#122-迹)的性质 (4) 和性质 (5)：

$$
\mathbb{E}[z^\top A z] = \mathbb{E}[\operatorname{tr}(A\,z z^\top)] = \operatorname{tr}\big(A\,\mathbb{E}[z z^\top]\big) = \operatorname{tr}(A\Sigma).
$$

若中心不是均值而是任意常数 $$c$$，把 $$x - c$$ 写成 $$z + (\mu - c)$$ 展开，交叉项期望为 0：

<span id="eq-40"></span>

$$
\mathbb{E}\big[(x - c)^\top A (x - c)\big] = \operatorname{tr}(A\Sigma) + (\mu - c)^\top A (\mu - c). \tag{40}
$$

[第 7.4 节](#74-两个高斯之间的-kl) 多维高斯 KL 的推导用的就是这个公式。

### 12.4 SVD 与低秩近似

一个大矩阵往往可以用少数几个“方向”近似表示，奇异值分解（SVD）给出了做这种近似的最优方法。任意矩阵 $$W \in \mathbb{R}^{m \times n}$$ 都可以分解为

<span id="eq-41"></span>

$$
W = U S V^\top = \sum_{i} s_i\,u_i v_i^\top, \qquad s_1 \ge s_2 \ge \dots \ge 0. \tag{41}
$$

$$U$$、$$V$$ 的列互相正交，$$s_i$$ 是奇异值，每一项 $$s_i u_i v_i^\top$$ 是一个秩为 1 的矩阵。只保留前 $$r$$ 项得到的 $$W_r$$，是所有秩不超过 $$r$$ 的矩阵中离 $$W$$ 最近的（Frobenius 范数意义下，Eckart–Young 定理）。

秩为 $$r$$ 的矩阵可以写成两个瘦矩阵的乘积：

$$
W_r = BA, \qquad B \in \mathbb{R}^{m \times r},\ A \in \mathbb{R}^{r \times n},
$$

参数量从 $$mn$$ 降到 $$r(m + n)$$。[LoRA 第 3.3 节](/deep-learning/lora/#33-低秩假设) 的假设是：微调时权重的**变化量** $$\Delta W$$ 近似低秩，因此只训练 $$\Delta W = BA$$。下面的例子中，$$W$$ 本身是一个秩 8 的矩阵加上很小的噪声，保留前 8 个奇异值就几乎完全恢复：

```python
W = torch.randn(64, 8) @ torch.randn(8, 64) + 0.01 * torch.randn(64, 64)   # 近似秩 8
U, S, Vh = torch.linalg.svd(W)
for r in [1, 4, 8, 16]:
    Wr = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]
    print(r, ((W - Wr).norm() / W.norm()).item())   # 0.88, 0.52, 0.003, 0.002
```

### 12.5 代码检查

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
print("ok")
```

## 13. 总结

| 工具 | 一句话 | 公式 | 典型用法 |
|---|---|---|---|
| 边缘化、贝叶斯 | 边缘分布要积掉 latent，难算；后验 = 似然 × 先验 / 证据 | [式 (2)](#eq-2)、[式 (4)](#eq-4) | latent 变量模型的困难所在；扩散后验 |
| 期望线性性 | 对任意变量成立；方差相加需要不相关 | [式 (5)](#eq-5)、[式 (7)](#eq-7) | 推导中提出常数、拆分求和 |
| 条件期望 | MSE 的最优解 | [式 (9)](#eq-9) | 扩散、Flow Matching 用 MSE 训练的原因 |
| 蒙特卡洛 | 采样平均代替积分，误差按样本数的平方根下降 | [式 (10)](#eq-10) | mini-batch 损失；随机采样时间步 |
| 重参数化 | 采样 = 标准噪声的缩放和平移 | [式 (14)](#eq-14) | VAE、扩散加噪 |
| 独立高斯相加 | 方差相加，仍是高斯 | [式 (15)](#eq-15) | DDPM 的一步加噪闭式解 |
| 配方 | 精度相加，均值按精度加权 | [式 (16)](#eq-16) | 扩散的后验 |
| 变量替换 | 密度除以 Jacobian 行列式 | [式 (17)](#eq-17) | Normalizing Flow；连续性方程 |
| KL 散度 | 非负、不对称；前向覆盖、反向锁峰 | [式 (20)](#eq-20)–[(23)](#eq-23) | VAE 正则项；DMD |
| 最大似然 | 等价于最小化前向 KL；MSE、BCE、CE 都是负对数似然 | [式 (26)](#eq-26) | 几乎所有训练目标 |
| ELBO | 对数似然 = ELBO + 近似后验与真实后验的 KL | [式 (28)](#eq-28)、[式 (29)](#eq-29) | VAE、扩散的训练目标 |
| Score、Tweedie | 噪声预测乘以 $$-1/\sigma_t$$ 就是 score | [式 (30)](#eq-30)–[(34)](#eq-34) | score 视角的扩散；Langevin、SDE |
| Euler、Heun | 1 阶、2 阶 ODE 解法 | [式 (36)](#eq-36)、[式 (37)](#eq-37) | DDIM、Flow Matching 采样器 |
| 二次型期望 | 中心化二次型的期望等于 tr(AΣ) | [式 (40)](#eq-40) | 高斯 KL 推导 |
| SVD | 最优低秩近似 | [式 (41)](#eq-41) | LoRA |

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

<details markdown="1">
<summary>参考答案</summary>

1. 不矛盾。密度不是概率，概率是密度在区间上的积分（[式 (1)](#eq-1)）。$$\mathcal{N}(0, 0.1^2)$$ 的曲线又高又窄，曲线下的总面积仍然是 1。
2. 两个变量不相关时成立（[式 (7)](#eq-7)），独立是一个充分条件。DDPM 每一步加的噪声互相独立，所以方差可以直接相加，再加上“独立高斯之和仍是高斯”（[式 (15)](#eq-15)），多步加噪就合成了一步。
3. 输出条件期望 $$\mathbb{E}[x_0 \mid x_t]$$（[式 (9)](#eq-9)）。一个 $$x_t$$ 可能来自多个不同的 $$x_0$$ 时，条件期望是它们的加权平均，平均之后的图像就是模糊的。背景中的例子里，$$x_t = 0.5$$ 时最优预测是 0.964，而不是 $$\pm 1$$ 中的某一个。
4. 采样这一步本身不可导，梯度传不回 $$\mu$$ 和 $$\sigma$$。改写成固定噪声 $$\epsilon$$ 的可导变换后，$$\partial x / \partial \mu = 1$$，$$\partial x / \partial \sigma = \epsilon$$，梯度可以正常反向传播（[式 (14)](#eq-14)，见[神经网络基础第 5 节](/deep-learning/nn-basics/#5-反向传播与-autograd)）。
5. $$p_x(x) = \varphi(x/3) / 3$$，即 $$\mathcal{N}(0, 9)$$。变换把长度拉伸了 3 倍，同样的概率摊在 3 倍宽的区间上，密度就要除以 3（[式 (17)](#eq-17)）。
6. 由 [式 (20)](#eq-20)，$$\mathrm{KL}(p \Vert q) = H(p, q) - H(p)$$，$$H(p_{\text{data}})$$ 只由数据决定，和参数无关，所以两者的最优参数相同。最大似然也和它们等价（[式 (26)](#eq-26)）。
7. 前向 KL 要求 $$q$$ 覆盖 $$p$$ 的所有区域，解是一个横跨两个峰的宽高斯；反向 KL 允许 $$q$$ 忽略 $$p$$ 的一部分，解是贴住其中一个峰的窄高斯。最大似然对应前向 KL。
8. 差 $$\mathrm{KL}\big(q(z) \Vert p_\theta(z \mid x)\big)$$（[式 (28)](#eq-28)）。KL 非负，所以 ELBO 是下界；$$q$$ 等于真实后验时 KL 为 0，两者相等。
9. $$\log p = \log \tilde p - \log Z$$，$$Z$$ 和 $$x$$ 无关，对 $$x$$ 求导后消失。高斯的 score 是 $$-(x - \mu)/\sigma^2$$，从 $$x$$ 指回均值，离均值越远越大。
10. $$\nabla_{x_t} \log p_t(x_t) \approx -\epsilon_\theta(x_t, t) / \sigma_t$$（[式 (34)](#eq-34)）：噪声预测乘以 $$-1/\sigma_t$$ 就是 score。
11. Euler 是 1 阶，Heun 是 2 阶。步数翻倍、步长减半时，Euler 的误差约变为 1/2，Heun 约变为 1/4。
12. 第一个一定成立，迹对循环置换不变；第二个一般不成立，因为 $$ACB$$ 不是 $$ABC$$ 的循环置换。

</details>

## 15. 要点回顾

- 连续变量的密度不是概率，可以大于 1；取某一个精确值的概率为 0，但密度一般不为 0。
- 期望的线性性对任意变量成立；方差直接相加需要两个变量不相关（[式 (7)](#eq-7)）。
- 用 MSE 训练的网络学到的是条件期望（[式 (9)](#eq-9)），所以扩散模型的噪声预测是“平均噪声”。
- 高斯的三个核心性质：重参数化、独立高斯相加方差相加、高斯先验乘高斯似然仍是高斯（配方）。
- 变量替换时，密度要除以 Jacobian 行列式的绝对值（[式 (17)](#eq-17)）。
- 最小化交叉熵、最小化前向 KL、最大似然三者等价；前向 KL 覆盖所有峰，反向 KL 锁定一个峰。
- 对数似然等于 ELBO 加上一个非负的 KL（[式 (28)](#eq-28)），近似后验等于真实后验时取等号。
- Score 与归一化常数无关；由 Tweedie 公式，噪声预测网络乘以 $$-1/\sigma_t$$ 就是 score（[式 (34)](#eq-34)）。
- Euler 是 1 阶、Heun 是 2 阶，步数翻倍时误差分别减半和降为四分之一。
- $$\operatorname{tr}(AB) = \operatorname{tr}(BA)$$ 总成立；三个矩阵只能循环置换。
- 易错点：`torch.distributions.Normal(mu, sigma)` 的第二个参数是标准差，而 $$\mathcal{N}(\mu, \sigma^2)$$ 的第二个参数是方差；score 是对数据 $$x$$ 求梯度，不是对参数求梯度。
