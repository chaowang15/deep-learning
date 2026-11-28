---
date: 2025-01-01 00:00:00 -0800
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

本文整理后续各篇反复用到的数学工具。每一节先给定义和结论，再给推导，最后用几行 PyTorch 做数值验证。神经网络本身的基础知识（激活函数、损失函数、优化器、卷积、归一化等）放在 [神经网络基础](/deep-learning/nn-basics/) 一篇。

## 参考资料

本文的概率和信息论部分主要参考 Goodfellow 等人的教材 [1] 第 3 章和 Bishop 的教材 [2] 第 1、2 章，矩阵公式参考 [3]，score 函数与 Langevin 采样参考 [4][5]，Tweedie 公式参考 [6]。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 概率与信息论入门**：Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 3: Probability and Information Theory. MIT Press, 2016. [deeplearningbook.org](https://www.deeplearningbook.org/contents/prob.html)。随机变量、期望、常见分布、熵与 KL 散度，篇幅短，适合先读。
- <a id="ref-2"></a>**[2] 高斯分布与贝叶斯推断**：Bishop. *Pattern Recognition and Machine Learning*, Chapter 1–2. Springer, 2006. 高斯分布的条件、边缘、配方（completing the square）推导最完整的参考。
- <a id="ref-3"></a>**[3] 矩阵公式速查**：Petersen, Pedersen. *The Matrix Cookbook*. 2012. [math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf)。迹、行列式、二次型期望、高斯 KL 等公式都可以在这里查到。
- <a id="ref-4"></a>**[4] Score 函数和 Langevin 采样**：Song. *Generative Modeling by Estimating Gradients of the Data Distribution*. 博客，2021. [yang-song.net/blog/2021/score](https://yang-song.net/blog/2021/score/)。从 score 讲到 score-based 扩散模型，配图直观。
- <a id="ref-5"></a>**[5] Score matching 原论文**：Hyvärinen. *Estimation of Non-Normalized Statistical Models by Score Matching*. JMLR, 2005. 说明为什么不知道归一化常数也能学 score。
- <a id="ref-6"></a>**[6] Tweedie 公式**：Efron. *Tweedie's Formula and Selection Bias*. JASA, 2011. 第 8.4 节"预测噪声等价于估计 score"的出处。
- <a id="ref-7"></a>**[7] KL 散度的直观解释**：Count Bayesie. *Kullback-Leibler Divergence Explained*. 2017. [countbayesie.com](https://www.countbayesie.com/blog/2017/5/9/kullback-leibler-divergence-explained)。用一个具体例子解释"用 q 近似 p 损失多少信息"。
- <a id="ref-8"></a>**[8] 两个高斯之间的 KL**：*KL divergence between two univariate Gaussians*. Cross Validated. [stats.stackexchange.com/questions/7440](https://stats.stackexchange.com/questions/7440/kl-divergence-between-two-univariate-gaussians)。第 5.4 节一维情形的推导参考了这里的回答。

## 背景

本节介绍本文内容和后续各篇的对应关系。读者只需要具备微积分（求导、积分、链式法则）和线性代数（矩阵乘法、转置、逆）的基础。

### 各节用在哪里

| 本文章节 | 内容 | 主要用在 |
|---|---|---|
| 1. 概率基础 | 条件概率、边缘化、贝叶斯、马尔可夫链 | [VAE](/deep-learning/generative-models-1-vae/) 的推导、[扩散原理](/deep-learning/diffusion-study/) 的后验 |
| 2. 期望与方差 | 线性性、方差可加的条件、条件期望、蒙特卡洛 | 所有损失函数都是期望；[Flow Matching](/deep-learning/flow-matching/) 背景中"条件期望是 MSE 的最优解" |
| 3. 高斯分布 | 重参数化、线性变换、独立相加、配方 | [DDPM](/deep-learning/ddpm-from-scratch/) 的前向加噪、[扩散原理](/deep-learning/diffusion-study/) 第 3.3 节的后验 |
| 4. 变量替换 | Jacobian 行列式 | Normalizing Flow、[Flow Matching](/deep-learning/flow-matching/) 的连续性方程 |
| 5. 信息论 | 熵、交叉熵、KL、前向与反向 KL、JS 散度 | [VAE](/deep-learning/generative-models-1-vae/) 的 KL 项、[GAN](/deep-learning/generative-models-2-gan/) 的 JS 散度、[实时视频扩散](/deep-learning/fast-video-diffusion/) 的 DMD |
| 6. 最大似然 | MLE 与 KL、MSE、交叉熵的关系 | 几乎所有训练目标 |
| 7. Jensen 与 ELBO | 隐变量模型的下界 | [VAE](/deep-learning/generative-models-1-vae/)、[扩散原理](/deep-learning/diffusion-study/) 第 3.2 节 |
| 8. Score 函数 | score、Langevin 采样、Tweedie 公式 | 扩散模型的 score 视角、DMD |
| 9. ODE 数值解 | Euler、Heun | [DDIM](/deep-learning/ddim/)、[Flow Matching](/deep-learning/flow-matching/) 的采样器 |
| 10. 线性代数 | 点积与余弦、迹、二次型期望、SVD 与低秩 | [Transformer](/deep-learning/transformer-study/) 注意力、[CLIP](/deep-learning/vit-clip/)、[LoRA](/deep-learning/lora/) |

### 记号

| 记号 | 含义 |
|---|---|
| $$x, z$$ | 随机变量或它的取值；粗体省略，向量和标量从上下文区分 |
| $$p(x)$$ | 概率密度（连续）或概率质量（离散） |
| $$p(x \mid y)$$ | 条件分布 |
| $$\mathbb{E}_{x \sim p}[f(x)]$$ | $$x$$ 服从 $$p$$ 时 $$f(x)$$ 的期望，不会混淆时简写为 $$\mathbb{E}[f(x)]$$ |
| $$\mathcal{N}(\mu, \sigma^2)$$、$$\mathcal{N}(\mu, \Sigma)$$ | 一维、多维高斯分布 |
| $$\epsilon$$ | 标准高斯噪声，$$\epsilon \sim \mathcal{N}(0, I)$$ |
| $$d$$ | 向量维度 |
| $$\operatorname{tr}(A)$$、$$\lvert A \rvert$$ | 矩阵的迹、行列式 |

## 1. 概率基础

### 1.1 概率质量、概率密度和累积分布

**离散随机变量**用**概率质量函数**（PMF）描述：$$p(x) = P(X = x)$$，所有取值的概率加起来等于 1。

**连续随机变量**用**概率密度函数**（PDF）描述。密度本身不是概率，落在区间里的概率才是密度的积分：

$$
P(a \le X \le b) = \int_a^b p(x)\,dx, \qquad p(x) \ge 0, \qquad \int_{-\infty}^{\infty} p(x)\,dx = 1.
$$

由此有两个容易混淆的结论：

- 连续变量取**某一个精确值**的概率是 0（区间长度为 0，积分为 0），但这一点的**密度** $$p(x)$$ 一般不是 0。
- 密度可以大于 1。例如 $$\mathcal{N}(0, 0.1^2)$$ 在 0 处的密度约为 3.99，只要整条曲线下的面积是 1 即可。

**累积分布函数**（CDF）是 $$F(x) = P(X \le x) = \int_{-\infty}^{x} p(u)\,du$$，它的导数就是密度：$$F'(x) = p(x)$$。

### 1.2 联合、边缘和条件分布

两个变量的**联合分布** $$p(x, z)$$ 描述它们同时取某些值的可能性。由它可以得到两种分布：

- **边缘分布**：把另一个变量积掉（离散时求和）。这一步叫**边缘化**（marginalization）：

$$
p(x) = \int p(x, z)\,dz.
$$

- **条件分布**：固定一个变量后另一个变量的分布：

$$
p(z \mid x) = \frac{p(x, z)}{p(x)}.
$$

把条件分布的定义反过来写就是**乘法法则**（product rule），推广到多个变量就是**链式法则**：

$$
p(x, z) = p(x \mid z)\,p(z), \qquad p(x_1, \dots, x_n) = p(x_1)\prod_{i=2}^{n} p(x_i \mid x_1, \dots, x_{i-1}).
$$

链式法则是自回归模型（PixelRNN、GPT）的基础：一张图或一句话的概率，等于逐个元素在"已经生成的部分"条件下的概率连乘。

**独立**：$$p(x, z) = p(x)\,p(z)$$，等价于 $$p(z \mid x) = p(z)$$，即知道 $$x$$ 对 $$z$$ 没有任何信息。

隐变量模型（VAE、扩散模型）的核心困难都来自边缘化：模型定义了 $$p(z)$$ 和 $$p(x \mid z)$$，但 $$p(x) = \int p(x \mid z)\,p(z)\,dz$$ 这个积分在 $$z$$ 是高维时算不出来。第 7 节的 ELBO 就是为了绕开这个积分。

### 1.3 贝叶斯公式

由乘法法则 $$p(x, z) = p(x \mid z)\,p(z) = p(z \mid x)\,p(x)$$ 直接得到：

$$
\underbrace{p(z \mid x)}_{\text{后验}} = \frac{\overbrace{p(x \mid z)}^{\text{似然}}\;\overbrace{p(z)}^{\text{先验}}}{\underbrace{p(x)}_{\text{证据}}}.
$$

在所有分布上再加一个条件 $$c$$，公式照样成立：

$$
p(z \mid x, c) = \frac{p(x \mid z, c)\,p(z \mid c)}{p(x \mid c)}.
$$

扩散模型里的后验 $$q(x_{t-1} \mid x_t, x_0)$$ 就是用这个带条件的版本（$$c = x_0$$）算出来的，见 [扩散原理](/deep-learning/diffusion-study/) 第 3.3 节。

### 1.4 概率与似然

$$p(x \mid \theta)$$ 这个式子有两种读法：

- 固定参数 $$\theta$$，把它看成 $$x$$ 的函数：这是**概率**（密度），对 $$x$$ 积分等于 1。
- 固定观测到的数据 $$x$$，把它看成 $$\theta$$ 的函数：这是**似然**（likelihood），记作 $$L(\theta) = p(x \mid \theta)$$。它对 $$\theta$$ 积分一般不等于 1，所以不是 $$\theta$$ 的概率分布。

"最大似然估计"就是在第二种读法下找让 $$L(\theta)$$ 最大的 $$\theta$$，即"哪个参数最能解释已经看到的数据"，见第 6 节。

### 1.5 马尔可夫链

如果一串变量 $$x_0, x_1, \dots, x_T$$ 中，每个 $$x_t$$ 只依赖前一个 $$x_{t-1}$$，就称为马尔可夫链。此时链式法则大大简化：

$$
q(x_{0:T}) = q(x_0)\prod_{t=1}^{T} q(x_t \mid x_{t-1}).
$$

DDPM 的前向加噪过程就是一条马尔可夫链，见 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/) 第 4 节。

## 2. 期望、方差与协方差

### 2.1 期望

$$
\mathbb{E}[X] = \int x\,p(x)\,dx \quad(\text{连续}),\qquad \mathbb{E}[X] = \sum_i x_i\,p(x_i) \quad(\text{离散}).
$$

对一个函数 $$f(X)$$ 求期望，不需要先求 $$f(X)$$ 的分布，直接用 $$X$$ 的分布加权即可：$$\mathbb{E}[f(X)] = \int f(x)\,p(x)\,dx$$。

**期望是线性的**（对任意的 $$X, Y$$ 都成立，不需要独立）：

$$
\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c.
$$

一个特例：常数 1 的期望 $$\mathbb{E}[1] = \int p(x)\,dx = 1$$，这对任何分布都成立。推导中常把与 $$x$$ 无关的项直接提到期望外面，依据就是这两条。

**乘积的期望**只有在独立时才能拆开：$$X, Y$$ 独立 $$\Rightarrow \mathbb{E}[XY] = \mathbb{E}[X]\,\mathbb{E}[Y]$$。

### 2.2 方差和协方差

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big] = \mathbb{E}[X^2] - \mathbb{E}[X]^2.
$$

第二个等号的推导：记 $$m = \mathbb{E}[X]$$（一个常数），展开平方后用期望的线性性，

$$
\mathbb{E}[X^2 - 2mX + m^2] = \mathbb{E}[X^2] - 2m\,\mathbb{E}[X] + m^2 = \mathbb{E}[X^2] - m^2.
$$

方差的两条常用性质：

$$
\operatorname{Var}(aX + b) = a^2\,\operatorname{Var}(X),
$$

$$
\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y).
$$

其中 $$\operatorname{Cov}(X, Y) = \mathbb{E}\big[(X - \mathbb{E}X)(Y - \mathbb{E}Y)\big]$$。所以**方差可以直接相加的前提是两者不相关**（独立一定不相关）。DDPM 里"两次加噪合成一次"能成立，正是因为每一步的噪声互相独立。

对多维变量 $$x \in \mathbb{R}^d$$，方差推广为**协方差矩阵**：

$$
\operatorname{Cov}(x) = \mathbb{E}\big[(x - \mu)(x - \mu)^\top\big] \in \mathbb{R}^{d \times d}, \qquad \mu = \mathbb{E}[x].
$$

对角线是各维度的方差，非对角线是两两之间的协方差。线性变换下：

$$
\mathbb{E}[Ax + b] = A\mu + b, \qquad \operatorname{Cov}(Ax + b) = A\,\operatorname{Cov}(x)\,A^\top.
$$

```python
import torch
x = torch.randn(2_000_000)
y = 0.5 * x + 0.8 * torch.randn(2_000_000)          # y 和 x 相关
cov = torch.cov(torch.stack([x, y]))[0, 1]
print((x + y).var(), x.var() + y.var() + 2 * cov)   # 两者相等，约 2.89
print(x.var() + y.var())                            # 约 1.89，漏掉协方差项就错了
```

### 2.3 条件期望

$$\mathbb{E}[X \mid Y = y] = \int x\,p(x \mid y)\,dx$$ 是在已知 $$Y = y$$ 时 $$X$$ 的平均值，它是 $$y$$ 的函数。两条性质在后文反复使用：

**（1）全期望公式**（tower property）：先在条件下求平均，再对条件求平均，等于直接求平均：

$$
\mathbb{E}\big[\mathbb{E}[X \mid Y]\big] = \mathbb{E}[X].
$$

**（2）条件期望是 MSE 意义下的最优预测。** 用 $$Y$$ 的任意函数 $$g(Y)$$ 去预测 $$X$$，均方误差最小的就是 $$g^*(Y) = \mathbb{E}[X \mid Y]$$：

$$
\mathbb{E}\big[(X - g(Y))^2\big] = \mathbb{E}\big[(X - \mathbb{E}[X \mid Y])^2\big] + \mathbb{E}\big[(\mathbb{E}[X \mid Y] - g(Y))^2\big].
$$

（展开 $$X - g = (X - \mathbb{E}[X \mid Y]) + (\mathbb{E}[X \mid Y] - g)$$ 的平方，交叉项在给定 $$Y$$ 时期望为 0。）第一项和 $$g$$ 无关，第二项在 $$g = \mathbb{E}[X \mid Y]$$ 时为 0。

这条性质解释了扩散模型为什么用 MSE 训练：网络 $$\epsilon_\theta(x_t, t)$$ 用 MSE 去拟合噪声 $$\epsilon$$，最优解就是 $$\mathbb{E}[\epsilon \mid x_t]$$，即"看到 $$x_t$$ 后对噪声的最佳猜测"。所以模型学到的是一个**平均值**，在不确定的地方会输出模糊的结果（第 8.4 节会把它和 score 联系起来）。

```python
# x0 等概率取 ±1，观测 xt = x0 + 0.5·噪声。E[x0 | xt] = tanh(xt / 0.25)
N = 2_000_000
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1
xt = x0 + 0.5 * torch.randn(N)
print(((x0 - torch.tanh(xt / 0.25)) ** 2).mean())   # 0.068：条件期望
print(((x0 - xt.clamp(-1, 1)) ** 2).mean())         # 0.125：另一个看起来合理的预测
```

### 2.4 蒙特卡洛估计

期望是积分，高维时算不出来，但可以**采样求平均**：

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{n}\sum_{i=1}^{n} f(x_i), \qquad x_i \sim p.
$$

这个估计是无偏的，误差的标准差按 $$1/\sqrt{n}$$ 缩小，和维度无关。训练时每个 mini-batch 的平均损失，就是对"整个数据集上的期望损失"的蒙特卡洛估计；扩散模型每个样本只随机抽一个时间步 $$t$$ 和一份噪声 $$\epsilon$$，也是同样的道理。

```python
for n in [100, 10_000, 1_000_000]:
    print(n, (torch.randn(n) ** 2).mean())   # E[x²] = 1：0.88、1.0007、0.999
```

## 3. 高斯分布

### 3.1 定义

一维高斯分布 $$x \sim \mathcal{N}(\mu, \sigma^2)$$ 的密度是

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\Big(-\frac{(x - \mu)^2}{2\sigma^2}\Big).
$$

$$d$$ 维高斯分布 $$x \sim \mathcal{N}(\mu, \Sigma)$$，$$\mu \in \mathbb{R}^d$$，$$\Sigma \in \mathbb{R}^{d \times d}$$ 对称正定：

$$
p(x) = \frac{1}{(2\pi)^{d/2}\lvert\Sigma\rvert^{1/2}} \exp\!\Big(-\frac12 (x - \mu)^\top \Sigma^{-1} (x - \mu)\Big).
$$

$$\Sigma = \sigma^2 I$$ 时各维度独立、方差相同，扩散模型里的噪声都是这种情形，记作 $$\mathcal{N}(\mu, \sigma^2 I)$$。

对数密度在后文最常用，它是 $$x$$ 的二次函数：

$$
\log p(x) = -\frac{1}{2\sigma^2}\lVert x - \mu \rVert^2 - \frac{d}{2}\log(2\pi\sigma^2) \quad(\Sigma = \sigma^2 I).
$$

第一项就是均方误差。这就是"高斯似然 ⇔ MSE 损失"的来源（第 6 节）。

### 3.2 标准高斯的均值和方差

设 $$x \sim \mathcal{N}(0, 1)$$，$$\varphi(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}$$。先记住高斯积分 $$\int_{-\infty}^{\infty} e^{-x^2/2}\,dx = \sqrt{2\pi}$$，它保证了 $$\int \varphi = 1$$。

**均值为 0。** $$x\,\varphi(x)$$ 是奇函数（$$f(-x) = -f(x)$$），在对称区间上积分为 0。也可以直接求原函数：$$\frac{d}{dx}\big(-e^{-x^2/2}\big) = x\,e^{-x^2/2}$$，所以

$$
\mathbb{E}[x] = \frac{1}{\sqrt{2\pi}}\Big[-e^{-x^2/2}\Big]_{-\infty}^{\infty} = 0.
$$

**方差为 1。** 用分部积分，取 $$u = x$$，$$dv = x\,e^{-x^2/2}dx$$，则 $$v = -e^{-x^2/2}$$：

$$
\int_{-\infty}^{\infty} x^2 e^{-x^2/2}\,dx = \Big[-x\,e^{-x^2/2}\Big]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx = 0 + \sqrt{2\pi}.
$$

边界项为 0，是因为 $$e^{-x^2/2}$$ 趋于 0 的速度远快于 $$x$$ 增长的速度。于是 $$\operatorname{Var}(x) = \mathbb{E}[x^2] = 1$$。

**一般情形不需要再积一次分。** 若 $$\epsilon \sim \mathcal{N}(0, 1)$$，令 $$x = \mu + \sigma\epsilon$$，由 2.1、2.2 节的线性性质，$$\mathbb{E}[x] = \mu$$，$$\operatorname{Var}(x) = \sigma^2$$。再由第 4 节的变量替换公式可以验证 $$x$$ 的密度正是 $$\mathcal{N}(\mu, \sigma^2)$$。多维时同理：$$\epsilon \sim \mathcal{N}(0, I)$$ 的各分量独立，所以 $$\mathbb{E}[\epsilon\epsilon^\top] = I$$；令 $$x = \mu + L\epsilon$$，其中 $$LL^\top = \Sigma$$（例如 Cholesky 分解），则 $$\operatorname{Cov}(x) = L\,I\,L^\top = \Sigma$$。

### 3.3 重参数化

上面的结论反过来就是**重参数化**（reparameterization）：

$$
x \sim \mathcal{N}(\mu, \sigma^2 I) \quad\Longleftrightarrow\quad x = \mu + \sigma\,\epsilon,\quad \epsilon \sim \mathcal{N}(0, I).
$$

"从一个依赖参数的分布中采样"变成了"对一个固定的噪声做可导的变换"，梯度可以穿过 $$\mu$$ 和 $$\sigma$$ 传回网络。VAE 的编码器（[VAE](/deep-learning/generative-models-1-vae/) 第 3.4 节）和扩散模型的加噪（`mu + sigma * torch.randn_like(x)`）都写成这个形式。

```python
Sigma = torch.tensor([[2.0, 0.6], [0.6, 1.0]]); mu = torch.tensor([1.0, -2.0])
L = torch.linalg.cholesky(Sigma)                  # L @ L.T == Sigma
x = mu + torch.randn(2_000_000, 2) @ L.T
print(x.mean(0), torch.cov(x.T))                  # ≈ mu, ≈ Sigma
```

### 3.4 独立高斯相加

若 $$a \sim \mathcal{N}(\mu_1, \sigma_1^2)$$，$$b \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ **互相独立**，则

$$
a + b \sim \mathcal{N}(\mu_1 + \mu_2,\ \sigma_1^2 + \sigma_2^2).
$$

均值、方差相加来自 2.1、2.2 节；"和仍然是高斯"是高斯分布的特殊性质（一般分布相加后形状会变）。扩散模型中最常用的形式是 $$\alpha\,\epsilon_1 + \beta\,\epsilon_2 \sim \mathcal{N}\big(0, (\alpha^2 + \beta^2) I\big)$$，即两份独立噪声的组合等价于一份标准差为 $$\sqrt{\alpha^2 + \beta^2}$$ 的噪声。DDPM 把 $$t$$ 次加噪合并成一次 $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon$$，靠的就是这一条。

### 3.5 两个高斯相乘：配方

设先验 $$x \sim \mathcal{N}(m_0, v_0)$$，观测 $$y \mid x \sim \mathcal{N}(x, v_1)$$。由贝叶斯公式，后验正比于两个高斯密度的乘积。指数部分是 $$x$$ 的二次函数：

$$
-\frac{(x - m_0)^2}{2v_0} - \frac{(y - x)^2}{2v_1} = -\frac12\Big(\frac{1}{v_0} + \frac{1}{v_1}\Big)x^2 + \Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big)x + \text{const}.
$$

任何"指数是 $$-\frac{1}{2v}x^2 + \frac{m}{v}x + \text{const}$$"的密度，都是 $$\mathcal{N}(m, v)$$。对照系数（这一步叫**配方**，completing the square）得到

$$
\frac{1}{v_{\text{post}}} = \frac{1}{v_0} + \frac{1}{v_1}, \qquad m_{\text{post}} = v_{\text{post}}\Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big).
$$

即**精度**（方差的倒数）相加，均值是按精度加权的平均。[扩散原理](/deep-learning/diffusion-study/) 第 3.3 节求 $$q(x_{t-1} \mid x_t, x_0)$$ 的均值和方差，用的就是同样的配方步骤，只是系数更多。

```python
m0, v0, y, v1 = 0.0, 1.0, 2.0, 0.5
v_post = 1 / (1 / v0 + 1 / v1)                    # 0.333
m_post = v_post * (m0 / v0 + y / v1)               # 1.333
grid = torch.linspace(-6, 8, 200001)               # 数值验证：直接在网格上归一化
w = torch.softmax(-(grid - m0)**2 / (2*v0) - (y - grid)**2 / (2*v1), 0)
print((w * grid).sum(), (w * (grid - m_post)**2).sum())   # 1.3333, 0.3333
```

### 3.6 高维高斯集中在一个"球壳"上

$$\epsilon \sim \mathcal{N}(0, I_d)$$ 的模长平方 $$\lVert\epsilon\rVert^2 = \sum_i \epsilon_i^2$$ 的期望是 $$d$$，所以 $$\lVert\epsilon\rVert \approx \sqrt{d}$$，而且标准差约为 $$1/\sqrt{2} \approx 0.71$$，不随 $$d$$ 增长。也就是说，高维标准高斯样本几乎都落在半径 $$\sqrt{d}$$ 的薄球壳上，密度最大的原点附近反而几乎没有样本。

| 维度 $$d$$ | $$\lVert\epsilon\rVert$$ 的均值 | 标准差 | $$\sqrt d$$ |
|---|---|---|---|
| 2 | 1.24 | 0.65 | 1.41 |
| 64 | 7.96 | 0.71 | 8.00 |
| 4096 | 64.00 | 0.71 | 64.00 |

这解释了 [DDIM](/deep-learning/ddim/) 第 8.4 节在噪声空间插值时为什么用球面插值（slerp）而不是直线插值：直线中点的模长约为 $$\sqrt{d/2}$$，落在了几乎没有样本的区域。

## 4. 变量替换与 Jacobian

设 $$z$$ 的密度为 $$p_z$$，$$x = f(z)$$，$$f$$ 可逆且可导。$$x$$ 的密度是

$$
p_x(x) = p_z\big(f^{-1}(x)\big)\,\Big\lvert \det \frac{\partial f^{-1}(x)}{\partial x} \Big\rvert = p_z(z)\,\Big\lvert \det \frac{\partial f(z)}{\partial z} \Big\rvert^{-1}.
$$

直观理解：概率质量守恒。$$f$$ 把 $$z$$ 附近的一小块体积放大了 $$\lvert\det J\rvert$$ 倍，同样多的概率摊在更大的体积上，密度就要除以这个倍数。一维时 $$\det J$$ 就是导数 $$f'(z)$$。

**例 1（线性变换）**：$$x = Az$$，$$z \sim \mathcal{N}(0, I)$$，则 $$p_x(x) = p_z(A^{-1}x)/\lvert\det A\rvert$$，结果正是 $$\mathcal{N}(0, AA^\top)$$。3.2 节"$$x = \mu + L\epsilon$$ 的密度是 $$\mathcal{N}(\mu, \Sigma)$$"就是这样验证的：密度前面的 $$\lvert\Sigma\rvert^{1/2} = \lvert\det L\rvert$$ 正是 Jacobian 带来的因子。

**例 2（非线性）**：$$z \sim \mathcal{N}(0, 1)$$，$$x = e^z$$，则 $$p_x(x) = \varphi(\log x)/x$$，即对数正态分布。

```python
x = torch.tensor(1.7)
p_formula = torch.distributions.Normal(0., 1.).log_prob(torch.log(x)).exp() / x
p_true = torch.distributions.LogNormal(0., 1.).log_prob(x).exp()
print(p_formula, p_true)                           # 都是 0.2039
```

这个公式是 Normalizing Flow 的全部基础：用一串可逆网络 $$f$$ 把高斯变成数据，用上式精确计算 $$\log p_x(x)$$ 并做最大似然。它的连续时间版本就是 [Flow Matching](/deep-learning/flow-matching/) 第 2.2 节的连续性方程。

## 5. 信息论：熵、交叉熵与 KL 散度

### 5.1 熵和交叉熵

一个事件的概率越小，发生时带来的"信息量"越大，定义为 $$-\log p(x)$$。它的期望就是分布的**熵**：

$$
H(p) = -\mathbb{E}_{x \sim p}[\log p(x)].
$$

熵衡量分布的不确定性：均匀分布熵最大，确定性的分布熵为 0。

**交叉熵**是"数据来自 $$p$$，却用 $$q$$ 来编码"的平均信息量：

$$
H(p, q) = -\mathbb{E}_{x \sim p}[\log q(x)].
$$

分类任务的交叉熵损失就是这个量：$$p$$ 是 one-hot 的真实标签，$$q$$ 是模型输出的 softmax 概率，此时 $$H(p, q) = -\log q(y)$$，即正确类别的负对数概率。

### 5.2 KL 散度

**KL 散度**衡量用 $$q$$ 近似 $$p$$ 时多付出的信息量 [[7]](#ref-7)：

$$
\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{x \sim p}\Big[\log\frac{p(x)}{q(x)}\Big] = H(p, q) - H(p).
$$

三条性质：

1. **非负**：$$\mathrm{KL}(p \,\Vert\, q) \ge 0$$，当且仅当 $$p = q$$ 时等于 0（证明见第 7.1 节）。
2. **不对称**：一般 $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$，所以它不是距离。
3. **与交叉熵只差一个常数**：$$H(p)$$ 由数据决定，和模型无关，所以最小化交叉熵 $$H(p, q)$$ 和最小化 $$\mathrm{KL}(p \,\Vert\, q)$$ 是一回事。

```python
p = torch.tensor([0.5, 0.25, 0.25]); q = torch.tensor([0.4, 0.4, 0.2])
H  = -(p * p.log()).sum()
CE = -(p * q.log()).sum()
KL = (p * (p / q).log()).sum()
print(CE, H + KL)                                  # 都是 1.0896
print(KL, (q * (q / p).log()).sum())               # 0.0499 vs 0.0541，不对称
```

### 5.3 前向 KL 与反向 KL

用一个简单的分布 $$q$$（例如单个高斯）去拟合复杂的 $$p$$（例如双峰）时，两个方向的 KL 给出完全不同的结果：

- **前向 KL** $$\mathrm{KL}(p \,\Vert\, q)$$：期望在 $$p$$ 下取。凡是 $$p > 0$$ 而 $$q \approx 0$$ 的地方，$$\log(p/q)$$ 会非常大，所以 $$q$$ 必须**覆盖** $$p$$ 的所有区域（mode covering），结果是一个很宽、横跨两个峰的高斯。最大似然训练就是在最小化前向 KL（第 6 节）。
- **反向 KL** $$\mathrm{KL}(q \,\Vert\, p)$$：期望在 $$q$$ 下取。$$q$$ 只要在自己有质量的地方和 $$p$$ 吻合就行，可以完全忽略 $$p$$ 的其他峰，结果是**锁定**其中一个峰（mode seeking）。VAE 的变分推断、[实时视频扩散](/deep-learning/fast-video-diffusion/) 中的 DMD 最小化的都是反向 KL，后者因此生成清晰但多样性偏低。

<figure>
<img src="/deep-learning/assets/math-foundation/kl-forward-reverse.png" alt="用一个高斯分别按前向 KL 和反向 KL 拟合双峰分布">
<figcaption>用一个高斯拟合双峰分布 p。前向 KL 的解（实线）均值 0、标准差 2.57，覆盖两个峰；反向 KL 的解（虚线）均值 2.50、标准差 0.60，只贴住一个峰。</figcaption>
</figure>

### 5.4 两个高斯之间的 KL

**一维**，$$p = \mathcal{N}(\mu_1, \sigma_1^2)$$，$$q = \mathcal{N}(\mu_2, \sigma_2^2)$$ [[8]](#ref-8)。代入对数密度：

$$
\log\frac{p(x)}{q(x)} = \log\frac{\sigma_2}{\sigma_1} - \frac{(x - \mu_1)^2}{2\sigma_1^2} + \frac{(x - \mu_2)^2}{2\sigma_2^2}.
$$

对 $$x \sim p$$ 求期望。第二项中 $$\mathbb{E}_p[(x - \mu_1)^2] = \sigma_1^2$$，所以该项为 $$-\frac12$$。第三项把 $$x - \mu_2$$ 写成 $$(x - \mu_1) + (\mu_1 - \mu_2)$$ 展开：

$$
\mathbb{E}_p[(x - \mu_2)^2] = \underbrace{\mathbb{E}_p[(x - \mu_1)^2]}_{\sigma_1^2} + 2(\mu_1 - \mu_2)\underbrace{\mathbb{E}_p[x - \mu_1]}_{0} + (\mu_1 - \mu_2)^2.
$$

合起来：

$$
\mathrm{KL}(p \,\Vert\, q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12.
$$

**多维**，$$p = \mathcal{N}(\mu_1, \Sigma_1)$$，$$q = \mathcal{N}(\mu_2, \Sigma_2)$$：

$$
\log\frac{p(x)}{q(x)} = \frac12\log\frac{\lvert\Sigma_2\rvert}{\lvert\Sigma_1\rvert} - \frac12 (x - \mu_1)^\top\Sigma_1^{-1}(x - \mu_1) + \frac12 (x - \mu_2)^\top\Sigma_2^{-1}(x - \mu_2).
$$

需要一个二次型期望公式（证明见第 10.3 节）：若 $$x$$ 的均值为 $$m$$、协方差为 $$\Sigma$$，则

$$
\mathbb{E}\big[(x - c)^\top A (x - c)\big] = \operatorname{tr}(A\Sigma) + (m - c)^\top A (m - c).
$$

对 $$x \sim p$$（均值 $$\mu_1$$、协方差 $$\Sigma_1$$）：第二项取 $$A = \Sigma_1^{-1}$$，$$c = \mu_1$$，得 $$\operatorname{tr}(\Sigma_1^{-1}\Sigma_1) = \operatorname{tr}(I) = d$$；第三项取 $$A = \Sigma_2^{-1}$$，$$c = \mu_2$$，得 $$\operatorname{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_1 - \mu_2)^\top\Sigma_2^{-1}(\mu_1 - \mu_2)$$。合起来：

$$
\mathrm{KL}(p \,\Vert\, q) = \frac12\Big[\log\frac{\lvert\Sigma_2\rvert}{\lvert\Sigma_1\rvert} - d + \operatorname{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_2 - \mu_1)^\top\Sigma_2^{-1}(\mu_2 - \mu_1)\Big].
$$

$$d = 1$$ 时退化为一维公式。

**VAE 用到的特例**：$$q = \mathcal{N}(0, I)$$，$$p = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$$，上式化简为

$$
\mathrm{KL} = \frac12\sum_{j=1}^{d}\big(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2\big).
$$

```python
D = torch.distributions
m1, s1, m2, s2 = 0.3, 0.7, -0.5, 1.3
kl = math.log(s2 / s1) + (s1**2 + (m1 - m2)**2) / (2 * s2**2) - 0.5
print(kl, D.kl_divergence(D.Normal(m1, s1), D.Normal(m2, s2)))       # 0.4534 两者相等

mu, logvar = torch.tensor([0.5, -1.0, 0.2]), torch.tensor([-0.3, 0.4, 0.0])
kl_vae = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum()
print(kl_vae, D.kl_divergence(D.Normal(mu, (0.5 * logvar).exp()), D.Normal(0., 1.)).sum())  # 0.7113
```

### 5.5 JS 散度

为了得到一个对称、有界的量，可以把两个分布都和它们的平均 $$m = \frac12(p + q)$$ 比较：

$$
\mathrm{JS}(p \,\Vert\, q) = \frac12\mathrm{KL}(p \,\Vert\, m) + \frac12\mathrm{KL}(q \,\Vert\, m), \qquad 0 \le \mathrm{JS} \le \log 2.
$$

原始 GAN 在判别器最优时，生成器优化的正是 JS 散度；当 $$p$$ 和 $$q$$ 几乎不重叠时 JS 恒为 $$\log 2$$、梯度消失，这是 WGAN 改用 Wasserstein 距离的原因，见 [GAN](/deep-learning/generative-models-2-gan/) 第 2.3、4.2 节。

## 6. 最大似然估计

给定数据 $$x_1, \dots, x_n$$（独立同分布）和带参数的模型 $$p_\theta(x)$$，**最大似然估计**（MLE）选让数据出现概率最大的参数。连乘取对数后变成求和：

$$
\theta^* = \arg\max_\theta \sum_{i=1}^{n}\log p_\theta(x_i).
$$

**MLE 等价于最小化前向 KL。** $$n \to \infty$$ 时，平均对数似然趋于 $$\mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)] = -H(p_{\text{data}}, p_\theta)$$，于是

$$
\arg\max_\theta \mathbb{E}_{p_{\text{data}}}[\log p_\theta(x)] = \arg\min_\theta H(p_{\text{data}}, p_\theta) = \arg\min_\theta \mathrm{KL}(p_{\text{data}} \,\Vert\, p_\theta).
$$

常用损失都是某个分布假设下的负对数似然：

| 假设模型输出的分布 | 负对数似然（去掉常数） | 对应的损失 |
|---|---|---|
| 高斯 $$\mathcal{N}(\hat y, \sigma^2 I)$$，$$\sigma$$ 固定 | $$\frac{1}{2\sigma^2}\lVert y - \hat y\rVert^2$$ | MSE |
| 伯努利，$$P(y = 1) = \hat p$$ | $$-\big[y\log\hat p + (1 - y)\log(1 - \hat p)\big]$$ | BCE |
| 类别分布，$$P(y = k) = \operatorname{softmax}(\text{logits})_k$$ | $$-\log\hat p_y$$ | 交叉熵 |

例如高斯模型的 MLE 就是样本均值和样本标准差；VAE 解码器用 MSE 还是 BCE 作为重建损失，取决于假设像素服从高斯还是伯努利分布（[VAE](/deep-learning/generative-models-1-vae/) 第 3.3 节）。

```python
logits, y = torch.randn(10), torch.randint(0, 2, (10,)).float()
p = torch.sigmoid(logits)
bce = -(y * p.log() + (1 - y) * (1 - p).log()).mean()
print(bce, torch.nn.functional.binary_cross_entropy_with_logits(logits, y))   # 相等
```

## 7. Jensen 不等式与 ELBO

### 7.1 Jensen 不等式

$$f$$ 是凹函数（如 $$\log$$）时，函数的期望不超过期望的函数：

$$
\mathbb{E}[\log X] \le \log\mathbb{E}[X].
$$

直观上，凹函数的弦在曲线下方，"先平均再取 log"比"先取 log 再平均"大。凸函数时不等号反向。

**用它证明 KL 非负：**

$$
-\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_p\Big[\log\frac{q(x)}{p(x)}\Big] \le \log\mathbb{E}_p\Big[\frac{q(x)}{p(x)}\Big] = \log\int q(x)\,dx = \log 1 = 0.
$$

### 7.2 证据下界 ELBO

隐变量模型的 $$\log p_\theta(x) = \log\int p_\theta(x, z)\,dz$$ 算不出来（第 1.2 节）。引入任意一个分布 $$q(z)$$（VAE 里是编码器 $$q_\phi(z \mid x)$$），乘一下再除一下，然后用 Jensen：

$$
\log p_\theta(x) = \log\mathbb{E}_{z \sim q}\Big[\frac{p_\theta(x, z)}{q(z)}\Big] \ge \mathbb{E}_{z \sim q}\Big[\log\frac{p_\theta(x, z)}{q(z)}\Big] =: \mathrm{ELBO}.
$$

不等式差了多少？直接算可以得到一个等式：

$$
\log p_\theta(x) = \mathrm{ELBO} + \mathrm{KL}\big(q(z) \,\Vert\, p_\theta(z \mid x)\big).
$$

所以：(1) ELBO 永远是对数似然的下界；(2) $$q$$ 越接近真实后验 $$p_\theta(z \mid x)$$，下界越紧，相等时 ELBO 就等于 $$\log p_\theta(x)$$；(3) 最大化 ELBO 同时在做两件事，提高似然、让 $$q$$ 逼近后验。

把 $$p_\theta(x, z) = p_\theta(x \mid z)\,p(z)$$ 代入，得到 VAE 的损失形式：

$$
\mathrm{ELBO} = \underbrace{\mathbb{E}_{z \sim q}[\log p_\theta(x \mid z)]}_{\text{重建项}} - \underbrace{\mathrm{KL}\big(q(z) \,\Vert\, p(z)\big)}_{\text{先验正则项}}.
$$

扩散模型把 $$z$$ 换成 $$x_{1:T}$$、把 $$q$$ 换成固定的加噪过程，推导完全一样，见 [扩散原理](/deep-learning/diffusion-study/) 第 3.2 节。

下面在一个能算出精确答案的小例子上验证：$$z \sim \mathcal{N}(0, 1)$$，$$x \mid z \sim \mathcal{N}(z, 0.5^2)$$，于是 $$p(x) = \mathcal{N}(0, 1.25)$$，真实后验是 $$\mathcal{N}(0.8x, 0.2)$$。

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

## 8. Score 函数

### 8.1 定义

分布 $$p(x)$$ 的 **score** 是对数密度对 $$x$$ 的梯度 [[4]](#ref-4)：

$$
s(x) = \nabla_x \log p(x).
$$

注意是对**数据** $$x$$ 求导，不是对参数求导。它是一个和 $$x$$ 同形状的向量场，在每个位置指向"密度上升最快"的方向。

两个性质让它特别适合生成模型：

- **不需要归一化常数。** 若 $$p(x) = \tilde p(x)/Z$$，则 $$\nabla_x\log p = \nabla_x\log\tilde p$$，常数 $$Z$$ 求导后消失。而 $$Z$$ 恰恰是最难算的部分 [[5]](#ref-5)。
- **高斯的 score 是线性的。** $$p = \mathcal{N}(\mu, \sigma^2 I)$$ 时，$$\nabla_x\log p(x) = -\dfrac{x - \mu}{\sigma^2}$$，从 $$x$$ 指回均值。

```python
x = torch.tensor(0.4, requires_grad=True)
torch.distributions.Normal(1.5, 0.7).log_prob(x).backward()
print(x.grad, -(0.4 - 1.5) / 0.7**2)        # 都是 2.2449
```

### 8.2 Langevin 采样：只用 score 就能采样

只要知道 score，就可以从 $$p$$ 中采样。**Langevin 动力学**从任意初始点出发，反复执行

$$
x \leftarrow x + \eta\,\nabla_x\log p(x) + \sqrt{2\eta}\,z, \qquad z \sim \mathcal{N}(0, I).
$$

第二项把点往高密度处推，第三项加入随机扰动防止所有点都挤到峰顶。步长 $$\eta$$ 足够小、步数足够多时，$$x$$ 的分布收敛到 $$p$$。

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

真实数据的 score 未知，所以要用网络 $$s_\theta(x)$$ 去学。直接在数据上学有一个问题：低密度区域几乎没有样本，score 学不准，而 Langevin 恰恰从这些地方出发。解决办法是先给数据加不同强度的噪声，在每个噪声强度上学 score，这就是 score-based 扩散模型的出发点。

### 8.3 加噪后的分布

扩散模型的前向过程是 $$x_t = a_t x_0 + s_t\,\epsilon$$（DDPM 中 $$a_t = \sqrt{\bar\alpha_t}$$，$$s_t = \sqrt{1 - \bar\alpha_t}$$）。给定 $$x_0$$ 时 $$x_t \sim \mathcal{N}(a_t x_0, s_t^2 I)$$，它的 score 由 8.1 节可以直接写出：

$$
\nabla_{x_t}\log p(x_t \mid x_0) = -\frac{x_t - a_t x_0}{s_t^2} = -\frac{\epsilon}{s_t}.
$$

### 8.4 Tweedie 公式：预测噪声等价于估计 score

对加噪后的**边缘分布** $$p_t(x_t) = \int p(x_t \mid x_0)\,p(x_0)\,dx_0$$，有 Tweedie 公式 [[6]](#ref-6)：

$$
\mathbb{E}[x_0 \mid x_t] = \frac{x_t + s_t^2\,\nabla_{x_t}\log p_t(x_t)}{a_t}.
$$

推导：对 $$p_t(x_t)$$ 求梯度，梯度可以穿进积分，$$\nabla_{x_t} p(x_t \mid x_0) = p(x_t \mid x_0)\cdot\big(-(x_t - a_t x_0)/s_t^2\big)$$，再除以 $$p_t(x_t)$$ 并用贝叶斯公式 $$p(x_t \mid x_0)\,p(x_0)/p_t(x_t) = p(x_0 \mid x_t)$$：

$$
\nabla\log p_t(x_t) = \int p(x_0 \mid x_t)\Big(-\frac{x_t - a_t x_0}{s_t^2}\Big)dx_0 = -\frac{x_t - a_t\,\mathbb{E}[x_0 \mid x_t]}{s_t^2}.
$$

整理即得 Tweedie 公式。再把 $$x_0 = (x_t - s_t\epsilon)/a_t$$ 代入，得到噪声的条件期望：

$$
\mathbb{E}[\epsilon \mid x_t] = -s_t\,\nabla_{x_t}\log p_t(x_t).
$$

结合 2.3 节"MSE 的最优解是条件期望"：用 MSE 训练的噪声预测网络 $$\epsilon_\theta(x_t, t)$$ 的最优解就是 $$\mathbb{E}[\epsilon \mid x_t]$$，所以

$$
\nabla_{x_t}\log p_t(x_t) \approx -\frac{\epsilon_\theta(x_t, t)}{s_t}.
$$

**DDPM 学到的噪声预测网络，乘以 $$-1/s_t$$ 就是 score 网络。** 这是把 DDPM、score-based 模型和 SDE 统一起来的关键一步；[实时视频扩散](/deep-learning/fast-video-diffusion/) 中 DMD 的"两个 score 之差"，就是两个扩散模型的噪声预测之差乘上这个系数。

```python
# x0 等概率取 ±1，xt = a·x0 + s·ε。真实后验均值 E[x0|xt] = tanh(a·xt / s²)
a, s = 0.8, 0.6
xt = torch.tensor([0.3, -1.1, 2.0], requires_grad=True)
log_pt = torch.logsumexp(torch.distributions.Normal(a * torch.tensor([-1., 1.]), s)
                         .log_prob(xt[:, None]), dim=1)                  # 常数 log 0.5 不影响 score
score = torch.autograd.grad(log_pt.sum(), xt)[0]
print((xt + s**2 * score) / a)                   # Tweedie
print(torch.tanh(a * xt / s**2))                 # 精确值，两者相同
```

## 9. ODE 与数值解法

### 9.1 ODE

常微分方程（ODE）描述一个量随时间的变化率：

$$
\frac{dx}{dt} = f(x, t).
$$

$$f$$ 是**速度场**：在时刻 $$t$$、位置 $$x$$ 处，$$x$$ 往哪个方向、以多快的速度变化。给定起点 $$x(t_0)$$，沿着速度场走出的轨迹是唯一的（$$f$$ 足够光滑时）。DDIM 的确定性采样、Flow Matching 的生成过程，都是从 $$t = 1$$ 的噪声出发、沿着一个学出来的速度场走到 $$t = 0$$。

### 9.2 Euler 法和 Heun 法

大多数 ODE 没有解析解，只能离散成小步去走。步长 $$h$$：

**Euler 法**（1 阶）：用当前点的速度走一整步，

$$
x_{n+1} = x_n + h\,f(x_n, t_n).
$$

**Heun 法**（2 阶）：先用 Euler 试走一步，再取起点和试走终点两处速度的平均，

$$
\tilde x = x_n + h\,f(x_n, t_n), \qquad x_{n+1} = x_n + \frac{h}{2}\big[f(x_n, t_n) + f(\tilde x, t_{n+1})\big].
$$

$$p$$ 阶方法的总误差按 $$h^p$$ 缩小：步数翻倍，Euler 误差减半，Heun 误差变为四分之一。代价是 Heun 每步要算两次 $$f$$（扩散模型里就是两次网络前向）。

```python
import math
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

[DDIM](/deep-learning/ddim/) 第 5.2 节说明确定性 DDIM 就是某个 ODE 的 Euler 法；[Flow Matching](/deep-learning/flow-matching/) 第 7.2 节比较了 Euler 和 Heun 在图像生成上的效果；EDM、DPM-Solver 等采样器则是更高阶或更贴合扩散 ODE 结构的解法。

### 9.3 SDE 一瞥

如果在 ODE 的每一步再加入随机噪声，就是**随机微分方程**（SDE）：

$$
dx = f(x, t)\,dt + g(t)\,dw,
$$

$$dw$$ 是布朗运动的增量，离散后就是 $$\sqrt{h}\,z$$，$$z \sim \mathcal{N}(0, I)$$。最简单的解法 Euler–Maruyama 是 $$x_{n+1} = x_n + h\,f(x_n, t_n) + g(t_n)\sqrt{h}\,z$$。8.2 节的 Langevin 采样就是一个 SDE 的 Euler–Maruyama 离散，DDPM 的反向采样也是。DDPM 的前向加噪、反向去噪和 DDIM 的 ODE 如何统一到 SDE 框架中，属于 score-based 扩散模型的内容。

## 10. 线性代数

### 10.1 形状、点积与余弦相似度

深度学习代码里的线性代数主要是**形状**问题。`A @ B` 要求 `A` 的最后一维等于 `B` 的倒数第二维；更高维的张量只对最后两维做矩阵乘，前面的维度当作 batch（并按广播规则对齐）。注意力里的 $$QK^\top$$ 就是形状为 `(B, heads, N, d)` 和 `(B, heads, d, N)` 的批量矩阵乘，结果是 `(B, heads, N, N)`。

**点积** $$u^\top v = \lVert u\rVert\,\lVert v\rVert\cos\theta$$ 同时反映方向和长度。除掉长度就得到**余弦相似度**：

$$
\cos(u, v) = \frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert}.
$$

CLIP 先把图像和文本向量各自归一化到单位长度，再做点积，就是在算余弦相似度（[ViT 与 CLIP](/deep-learning/vit-clip/) 第 3.4 节）。注意力除以 $$\sqrt{d}$$，是因为 $$d$$ 维独立标准高斯向量的点积方差为 $$d$$（2.2 节），除以 $$\sqrt d$$ 后方差回到 1，softmax 不会过早饱和。

### 10.2 迹

方阵的**迹**是对角线元素之和，$$\operatorname{tr}(A) = \sum_i A_{ii}$$ [[3]](#ref-3)。常用性质：

1. 线性：$$\operatorname{tr}(A + B) = \operatorname{tr}(A) + \operatorname{tr}(B)$$，$$\operatorname{tr}(cA) = c\,\operatorname{tr}(A)$$。
2. **乘积可以交换**：只要乘积是方阵，$$\operatorname{tr}(AB) = \operatorname{tr}(BA)$$，即使 $$A$$ 是 $$m \times n$$、$$B$$ 是 $$n \times m$$。
3. **循环置换不变**：$$\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA)$$。但不能任意换序，一般 $$\operatorname{tr}(ABC) \ne \operatorname{tr}(ACB)$$。
4. **标量等于自己的迹**：$$a^\top C b$$ 是 $$1 \times 1$$ 的矩阵，所以 $$a^\top C b = \operatorname{tr}(a^\top C b) = \operatorname{tr}(C\,b\,a^\top)$$。特别地，$$a^\top C a = \operatorname{tr}(C\,a a^\top)$$。
5. **期望与迹可交换**：迹是求和，期望也是线性的，所以 $$\mathbb{E}[\operatorname{tr}(X)] = \operatorname{tr}(\mathbb{E}[X])$$。
6. **等于特征值之和**：$$\operatorname{tr}(A) = \sum_i\lambda_i$$；相应地，行列式等于特征值之积，$$\lvert A\rvert = \prod_i\lambda_i$$。

```python
A, B = torch.randn(3, 4), torch.randn(4, 3)
print(torch.trace(A @ B), torch.trace(B @ A))                  # 相等，即使 A、B 不是方阵
C, D, E = torch.randn(3, 3), torch.randn(3, 3), torch.randn(3, 3)
print(torch.trace(C @ D @ E), torch.trace(E @ C @ D), torch.trace(C @ E @ D))  # 前两个相等，第三个不同
print(torch.trace(C), torch.linalg.eigvals(C).real.sum())      # 迹 = 特征值之和
```

### 10.3 二次型的期望

设 $$x$$ 的均值为 $$\mu$$、协方差为 $$\Sigma$$（不要求高斯），$$A$$ 是常数矩阵。记 $$z = x - \mu$$，用 10.2 节的性质 4、5：

$$
\mathbb{E}[z^\top A z] = \mathbb{E}[\operatorname{tr}(A\,z z^\top)] = \operatorname{tr}\big(A\,\mathbb{E}[z z^\top]\big) = \operatorname{tr}(A\Sigma).
$$

若中心不是均值而是任意常数 $$c$$，把 $$x - c$$ 写成 $$z + (\mu - c)$$ 展开，交叉项期望为 0：

$$
\mathbb{E}\big[(x - c)^\top A (x - c)\big] = \operatorname{tr}(A\Sigma) + (\mu - c)^\top A (\mu - c).
$$

5.4 节多维高斯 KL 的推导用的就是这个公式。

### 10.4 SVD 与低秩近似

任意矩阵 $$W \in \mathbb{R}^{m \times n}$$ 可以做**奇异值分解**（SVD）：

$$
W = U S V^\top = \sum_{i} s_i\,u_i v_i^\top, \qquad s_1 \ge s_2 \ge \dots \ge 0.
$$

$$U$$、$$V$$ 的列互相正交，$$s_i$$ 是奇异值。只保留前 $$r$$ 项得到的 $$W_r$$，是所有秩不超过 $$r$$ 的矩阵中离 $$W$$ 最近的（Frobenius 范数意义下，Eckart–Young 定理）。秩为 $$r$$ 的矩阵可以写成两个瘦矩阵的乘积 $$BA$$，$$B \in \mathbb{R}^{m \times r}$$，$$A \in \mathbb{R}^{r \times n}$$，参数量从 $$mn$$ 降到 $$r(m + n)$$。

[LoRA](/deep-learning/lora/) 的假设是：微调时权重的**变化量** $$\Delta W$$ 近似低秩，因此只训练 $$\Delta W = BA$$。下面的例子中，$$W$$ 本身是一个秩 8 的矩阵加上很小的噪声，保留前 8 个奇异值就几乎完全恢复：

```python
W = torch.randn(64, 8) @ torch.randn(8, 64) + 0.01 * torch.randn(64, 64)   # 近似秩 8
U, S, Vh = torch.linalg.svd(W)
for r in [1, 4, 8, 16]:
    Wr = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]
    print(r, ((W - Wr).norm() / W.norm()).item())   # 0.88, 0.52, 0.003, 0.002
```

## 11. 总结

| 工具 | 一句话 | 典型用法 |
|---|---|---|
| 边缘化、贝叶斯 | $$p(x) = \int p(x, z)dz$$ 难算；后验 = 似然 × 先验 / 证据 | 隐变量模型的困难所在；扩散后验 |
| 期望线性性 | 对任意变量成立；乘积的期望和方差相加需要独立 | 推导中提出常数、拆分求和 |
| 条件期望 | MSE 的最优解 | 扩散、Flow Matching 用 MSE 训练的原因 |
| 蒙特卡洛 | 采样平均，误差 $$\propto 1/\sqrt n$$ | mini-batch 损失；随机采样时间步 |
| 重参数化 | $$x = \mu + \sigma\epsilon$$ | VAE、扩散加噪 |
| 独立高斯相加 | 方差相加，仍是高斯 | DDPM 的一步加噪闭式解 |
| 配方 | 精度相加，均值按精度加权 | 扩散的后验 $$q(x_{t-1} \mid x_t, x_0)$$ |
| 变量替换 | 密度除以 Jacobian 行列式 | Normalizing Flow；连续性方程 |
| KL 散度 | 非负、不对称；前向覆盖、反向锁峰 | VAE 正则项；DMD |
| 最大似然 | = 最小化前向 KL；MSE、BCE、CE 都是负对数似然 | 几乎所有训练目标 |
| ELBO | $$\log p(x) = \mathrm{ELBO} + \mathrm{KL}(q \Vert p(z \mid x))$$ | VAE、扩散的训练目标 |
| Score、Tweedie | $$\nabla\log p_t(x_t) = -\mathbb{E}[\epsilon \mid x_t]/s_t$$ | 噪声预测 = score 估计；Langevin、SDE |
| Euler、Heun | 1 阶、2 阶 ODE 解法 | DDIM、Flow Matching 采样器 |
| 迹、二次型期望 | $$\mathbb{E}[z^\top A z] = \operatorname{tr}(A\Sigma)$$ | 高斯 KL 推导 |
| SVD | 最优低秩近似 | LoRA |

## 12. 自检

本文所有的数值结论都可以用一个脚本复现（约 10 秒，CPU 即可）。几个关键检查：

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

## 13. 要点回顾

- 连续变量的密度不是概率，可以大于 1；取某一个精确值的概率为 0，但密度一般不为 0。
- 期望的线性性对任意变量成立；$$\operatorname{Var}(X + Y) = \operatorname{Var}X + \operatorname{Var}Y$$ 需要 $$X, Y$$ 不相关。
- 用 MSE 训练的网络学到的是条件期望，所以扩散模型的噪声预测是"平均噪声"。
- 高斯的三个核心性质：重参数化、独立高斯相加方差相加、高斯先验乘高斯似然仍是高斯（配方）。
- 变量替换时密度要除以 Jacobian 行列式的绝对值。
- 最小化交叉熵 = 最小化前向 KL = 最大似然；前向 KL 覆盖所有峰，反向 KL 锁定一个峰。
- $$\log p(x) = \mathrm{ELBO} + \mathrm{KL}(q \,\Vert\, p(z \mid x))$$，ELBO 是下界，$$q$$ 等于真实后验时取等号。
- Score $$\nabla_x\log p(x)$$ 与归一化常数无关；由 Tweedie 公式，噪声预测网络乘以 $$-1/s_t$$ 就是 score。
- Euler 是 1 阶、Heun 是 2 阶，步数翻倍时误差分别减半和降为四分之一。
- $$\operatorname{tr}(AB) = \operatorname{tr}(BA)$$ 总成立；三个矩阵只能循环置换。
