---
date: 2026-11-04 21:54:00 -0800
updated: 2026-12-08 13:00:00 -0800
tags: [Diffusion, DDPM, Math]
keywords: >-
  Diffusion models, DDPM, forward process, reverse process, Markov chain, ELBO, KL divergence, posterior q(x_{t-1}|x_t,x_0), noise prediction, beta schedule, training loss, sampling.
summary: >-
  扩散模型（DDPM）的原理推导：前向过程如何逐步加噪并得到任意时刻的闭式解，反向过程为什么可以用高斯近似，ELBO 的两种分解，已知 x₀ 时反向一步的后验均值和方差怎么推出来，以及训练目标为什么最后简化成预测噪声的 MSE。附 beta schedule 的选择、训练与采样算法、一个可运行的二维小例子和总结表。
layout: note
title: "扩散模型原理：前向加噪、反向去噪与 ELBO"
description: "Diffusion models and DDPM from first principles: forward process, closed form q(x_t|x_0), reverse process, two ELBO decompositions, posterior mean and variance, the simplified noise-prediction loss, beta schedules, training and sampling."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124;stroke:none}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 扩散模型原理：前向加噪、反向去噪与 ELBO

扩散模型（Diffusion Model）是目前图像、视频生成的主流方法，Stable Diffusion（见[SD 篇的整体流程](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流)）、DALL·E 2/3、Sora 等都建立在它之上。它的思路是：先定义一个**固定的**加噪过程，把真实图像一步步变成纯高斯噪声；再训练一个神经网络学习**反过来**的去噪过程。生成时从纯噪声出发，反复调用这个网络去噪，就得到一张新图像。

本文是扩散模型的原理篇，也是本站 DDPM（denoising diffusion probabilistic model，去噪扩散概率模型）推导（闭式的 $$q(x_t \mid x_0)$$、后验的均值和方差、ELBO）最完整的一篇，章节安排见[第 0 节](#0-全文路线)。

完整的 PyTorch 实现（U-Net、训练、采样、在 FashionMNIST 上的实验）见 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/)；少步采样见 [DDIM](/deep-learning/ddim/)（denoising diffusion implicit model，去噪扩散隐式模型）。

## 参考资料

本文主要参考 DDPM 论文 [1] 和 Lilian Weng 的综述博客 [3]，推导的细节参考 [4][5]；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] DDPM 主论文**：Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. [arxiv.org/abs/2006.11239](https://arxiv.org/abs/2006.11239)。前向过程的参数化、简化损失 $$L_\text{simple}$$、训练和采样算法都来自这篇。
- <a id="ref-2"></a>**[2] 扩散模型的起点**：Sohl-Dickstein et al. *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*. ICML 2015. [arxiv.org/abs/1503.03585](https://arxiv.org/abs/1503.03585)。最早提出“逐步加噪、学习逆过程”的扩散概率模型（diffusion probabilistic model，DPM）。
- <a id="ref-3"></a>**[3] 写得最清楚的综述博客**：Lilian Weng. [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) 2021。推导完整，[第 3 节](#3-前向过程逐步加噪)、[第 4 节](#4-反向过程与训练目标)的大部分公式可以和它对照。
- <a id="ref-4"></a>**[4] 推导最细的长文**：Calvin Luo. *Understanding Diffusion Models: A Unified Perspective*. 2022. [arxiv.org/abs/2208.11970](https://arxiv.org/abs/2208.11970)。ELBO 的两种分解（[4.2 节](#42-证据下界-elbo)）按这篇的思路展开。
- <a id="ref-5"></a>**[5] 入门教程**：LearnOpenCV. [An In-Depth Guide to Denoising Diffusion Probabilistic Models](https://learnopencv.com/denoising-diffusion-probabilistic-models/)；以及 Kemal Erdem. [Step by Step Visual Introduction to Diffusion Models](https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models)。前者讲动机和整体流程，后者每一步都配了图和最终公式，适合先看。
- <a id="ref-6"></a>**[6] 中文推导**：张振虎. [扩散概率模型](https://www.zhangzhenhu.com/aigc/%E6%89%A9%E6%95%A3%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B.html)。中文里公式推导最详细的一篇，[第 1.1 节](#11-扩散模型在做什么)对前向、反向过程的部分表述参考了它。
- <a id="ref-7"></a>**[7] Improved DDPM**：Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021. [arxiv.org/abs/2102.09672](https://arxiv.org/abs/2102.09672)。余弦噪声调度（[3.5 节](#35-noise-schedule-的选择)）和学习反向方差（[4.4 节](#44-从-kl-到预测噪声)）出自这篇。

建议的阅读顺序：先看 [5] 建立直观，再读本文或 [3] 跟一遍推导，[4] 用来查推导细节，最后读 [1] 原文和 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/) 的代码。

## 0. 全文路线

全文围绕四个问题：前向加噪怎么定义、反向去噪为什么可以学、训练目标从哪来、怎么训练和采样。

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 代码里的系数和损失需要推导来解释；推导主线：前向闭式解 → 反向一步用高斯近似 → ELBO → 已知 $$x_0$$ 的后验 → 预测噪声 |
| 2 | 符号约定 | $$t$$ 从 1 编号，$$T = 1000$$；单步噪声 $$\epsilon_t$$ 和合并后的噪声 $$\epsilon$$ 不同 |
| 3 | 前向过程：逐步加噪 | 单步是 $$\sqrt{\alpha_t}\,x_{t-1}$$ 加噪声；闭式解 $$q(x_t \mid x_0)$$ 让训练时一步得到任意 $$x_t$$；一个像素的手算和验证代码；系数带根号是为了保持方差；线性和余弦两种 noise schedule |
| 4 | 反向过程与训练目标 | 小步时反向一步近似高斯；从最大似然（见[数学基础第 8 节](/deep-learning/math-foundation/#8-最大似然估计)）推出 ELBO 的两种分解；ELBO 和似然之差是一个 KL；后验 $$q(x_{t-1} \mid x_t, x_0)$$ 的均值和方差及一个手算例子；化简成预测噪声的 MSE，以及它和 score 的关系 |
| 5 | 训练与采样 | DDPM 的算法 1、2；每一步只去掉约 0.6%～2% 的噪声估计；一个可运行的二维小例子 |
| 6–8 | 总结、自检、要点回顾 | |

### 前置知识

推导只用到概率论的基础知识，下面几条会反复出现，更详细的推导见[数学基础篇](/deep-learning/math-foundation/)。[第 4.2 节](#42-证据下界-elbo)的 ELBO（evidence lower bound，证据下界）和 [VAE](/deep-learning/generative-models-1-vae/)（variational autoencoder，变分自编码器）的推导思路相同，读过 VAE 篇会更容易，但不是必须的。

**1. 高斯分布与重参数化**（见[数学基础第 5.3 节](/deep-learning/math-foundation/#53-重参数化)）**。** 若 $$x \sim \mathcal{N}(\mu, \sigma^2 I)$$，则可以写成

$$
x = \mu + \sigma \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).
$$

这样“从分布中采样”就变成了“对一个标准噪声做确定的线性变换”。

**2. 方差的缩放。** $$\mathrm{Var}(a x) = a^2 \mathrm{Var}(x)$$；独立变量之和的方差等于方差之和。

**3. 贝叶斯公式。** $$p(a \mid b) = \dfrac{p(b \mid a)\,p(a)}{p(b)}$$，加上条件 $$c$$ 时同样成立：$$p(a \mid b, c) = \dfrac{p(b \mid a, c)\,p(a \mid c)}{p(b \mid c)}$$。

**4. 马尔可夫链**（见[数学基础第 3.5 节](/deep-learning/math-foundation/#35-马尔可夫链)）**。** 若 $$x_t$$ 只依赖 $$x_{t-1}$$（给定 $$x_{t-1}$$ 后与更早的历史条件独立），联合分布可以写成相邻两步条件分布的连乘：$$q(x_{0:T}) = q(x_0)\prod_{t=1}^{T} q(x_t \mid x_{t-1})$$。这里 $$x_{0:T}$$ 是 $$x_0, x_1, \dots, x_T$$ 的简写。

**5. 边缘化与多变量期望**（见[数学基础第 3.2 节](/deep-learning/math-foundation/#32-联合边缘和条件分布)、[第 4.1 节](/deep-learning/math-foundation/#41-期望)）**。** 对联合分布下的期望 $$\mathbb{E}_{q(x_{1:T} \mid x_0)}[f(\cdot)]$$，若 $$f$$ 只依赖其中一两个变量，其余无关变量积分为 1 会自动消去；需要把期望改写成内层 KL 时，可利用 $$q(a, b) = q(b)\,q(a \mid b)$$ 拆成两层嵌套期望。

**6. Jensen 不等式与 KL 散度**（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)、[第 9.1 节](/deep-learning/math-foundation/#91-jensen-不等式)）**。** 对凹函数 $$\log$$ 有 $$\log\mathbb{E}[X] \ge \mathbb{E}[\log X]$$。KL 散度（Kullback-Leibler divergence）衡量两个分布 $$q$$、$$p$$ 的差异，$$\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q}\big[\log \frac{q}{p}\big] \ge 0$$，两者相等时为 0（注意 $$\mathbb{E}_q\big[\log\frac{p}{q}\big] = -\mathrm{KL}(q \,\Vert\, p)$$）。两个高斯之间的 KL 有闭式解，[第 4.4 节](#44-从-kl-到预测噪声)用到时再给出。

## 1. 背景

这一章不推公式，只说明这篇推导要回答什么问题、推导的主线是什么。扩散模型“先加噪、再学着去噪”的直观想法，[DDPM 从零实现第 1 节](/deep-learning/ddpm-from-scratch/#1-背景)已经讲过，这里只简要回顾，重点放在理论这一侧。

### 1.1 扩散模型在做什么

一张 $$256 \times 256$$ 的彩色图像可以看成 $$256 \times 256 \times 3 \approx 20$$ 万维空间中的一个点。在这个巨大的空间里，绝大多数点只是杂乱的噪声，“看起来像向日葵”的图像只占极小的一块区域。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="扩散模型前向加噪与反向去噪双向流程示意">
  <defs>
    <marker id="diff-fwd" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0 0 L8 4 L0 8 z" fill="#b5651d"/>
    </marker>
    <marker id="diff-rev" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0 0 L8 4 L0 8 z" fill="#2f5d8a"/>
    </marker>
  </defs>

  <!-- Top forward banner -->
  <text x="380" y="22" text-anchor="middle" font-weight="600" fill="#b5651d">前向加噪过程 q(x<tspan baseline-shift="sub" font-size="9">t</tspan> | x<tspan baseline-shift="sub" font-size="9">t−1</tspan>)（固定高斯加噪，无参数）→</text>

  <!-- Forward arrows (left to right) -->
  <path d="M168 74 Q212 42 256 74" stroke="#b5651d" stroke-width="1.8" fill="none" marker-end="url(#diff-fwd)"/>
  <text x="212" y="50" text-anchor="middle" class="sm" fill="#b5651d">加噪</text>

  <path d="M352 74 Q396 42 440 74" stroke="#b5651d" stroke-width="1.8" fill="none" marker-end="url(#diff-fwd)"/>
  <text x="396" y="50" text-anchor="middle" class="sm" fill="#b5651d">q(x<tspan baseline-shift="sub" font-size="9">t</tspan> | x<tspan baseline-shift="sub" font-size="9">t−1</tspan>)</text>

  <path d="M536 74 Q580 42 624 74" stroke="#b5651d" stroke-width="1.8" fill="none" marker-end="url(#diff-fwd)"/>
  <text x="580" y="50" text-anchor="middle" class="sm" fill="#b5651d">加噪</text>

  <!-- State 1: x_0 (clean sample) -->
  <rect x="44" y="76" width="128" height="92" rx="10" fill="#e5f1e7" stroke="#3f7a4f" stroke-width="1.5"/>
  <!-- Stylized clean pattern inside x_0 -->
  <circle cx="108" cy="108" r="14" fill="#ffffff" stroke="#3f7a4f" stroke-width="1.4"/>
  <circle cx="108" cy="108" r="6" fill="#3f7a4f"/>
  <text x="108" y="142" text-anchor="middle" font-weight="600" fill="#202124">干净样本 x₀</text>
  <text x="108" y="159" text-anchor="middle" class="sm">x₀ ~ p<tspan baseline-shift="sub" font-size="9">data</tspan>(x)</text>

  <!-- State 2: x_{t-1} -->
  <rect x="242" y="76" width="114" height="92" rx="10" fill="#e6eef6" stroke="#2f5d8a" stroke-width="1.5"/>
  <circle cx="299" cy="108" r="14" fill="#ffffff" stroke="#2f5d8a" stroke-width="1.2" stroke-dasharray="4 2"/>
  <circle cx="299" cy="108" r="5" fill="#2f5d8a" opacity="0.7"/>
  <circle cx="282" cy="96" r="1.6" fill="#667085"/><circle cx="318" cy="100" r="1.6" fill="#667085"/>
  <circle cx="286" cy="120" r="1.6" fill="#667085"/><circle cx="315" cy="118" r="1.6" fill="#667085"/>
  <text x="299" y="142" text-anchor="middle" font-weight="600" fill="#202124">中间态 xₜ₋₁</text>
  <text x="299" y="159" text-anchor="middle" class="sm">轻度含噪</text>

  <!-- State 3: x_t -->
  <rect x="426" y="76" width="114" height="92" rx="10" fill="#efe8f6" stroke="#6a4c93" stroke-width="1.5"/>
  <circle cx="483" cy="108" r="14" fill="#ffffff" stroke="#6a4c93" stroke-width="1" stroke-dasharray="2 3" opacity="0.65"/>
  <circle cx="466" cy="94" r="1.8" fill="#6a4c93"/><circle cx="478" cy="102" r="1.6" fill="#6a4c93"/>
  <circle cx="496" cy="96" r="1.8" fill="#6a4c93"/><circle cx="504" cy="110" r="1.6" fill="#6a4c93"/>
  <circle cx="472" cy="116" r="1.8" fill="#6a4c93"/><circle cx="488" cy="118" r="1.6" fill="#6a4c93"/>
  <circle cx="498" cy="122" r="1.8" fill="#6a4c93"/><circle cx="482" cy="93" r="1.5" fill="#6a4c93"/>
  <text x="483" y="142" text-anchor="middle" font-weight="600" fill="#202124">中间态 xₜ</text>
  <text x="483" y="159" text-anchor="middle" class="sm">较强含噪</text>

  <!-- State 4: x_T (pure Gaussian noise) -->
  <rect x="610" y="76" width="128" height="92" rx="10" fill="#f8ece0" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="650" cy="94" r="1.7" fill="#b5651d"/><circle cx="662" cy="99" r="1.8" fill="#b5651d"/>
  <circle cx="674" cy="92" r="1.6" fill="#b5651d"/><circle cx="688" cy="96" r="1.8" fill="#b5651d"/>
  <circle cx="698" cy="104" r="1.7" fill="#b5651d"/><circle cx="655" cy="109" r="1.6" fill="#b5651d"/>
  <circle cx="668" cy="112" r="1.8" fill="#b5651d"/><circle cx="681" cy="107" r="1.7" fill="#b5651d"/>
  <circle cx="692" cy="115" r="1.6" fill="#b5651d"/><circle cx="648" cy="120" r="1.8" fill="#b5651d"/>
  <circle cx="661" cy="122" r="1.7" fill="#b5651d"/><circle cx="676" cy="120" r="1.8" fill="#b5651d"/>
  <circle cx="689" cy="123" r="1.6" fill="#b5651d"/><circle cx="701" cy="116" r="1.7" fill="#b5651d"/>
  <text x="674" y="142" text-anchor="middle" font-weight="600" fill="#202124">纯高斯噪声 x<tspan baseline-shift="sub" font-size="9">T</tspan></text>
  <text x="674" y="159" text-anchor="middle" class="sm">x<tspan baseline-shift="sub" font-size="9">T</tspan> ~ N(0, I)</text>

  <!-- Dots indicators between steps -->
  <text x="206" y="126" text-anchor="middle" font-weight="600" fill="#667085">···</text>
  <text x="574" y="126" text-anchor="middle" font-weight="600" fill="#667085">···</text>

  <!-- Reverse arrows (right to left) -->
  <path d="M624 170 Q580 202 536 170" stroke="#2f5d8a" stroke-width="1.8" fill="none" marker-end="url(#diff-rev)"/>
  <text x="580" y="206" text-anchor="middle" class="sm" fill="#2f5d8a">去噪</text>

  <path d="M440 170 Q396 202 352 170" stroke="#2f5d8a" stroke-width="1.8" fill="none" marker-end="url(#diff-rev)"/>
  <text x="396" y="206" text-anchor="middle" class="sm" fill="#2f5d8a">p<tspan baseline-shift="sub" font-size="9">θ</tspan>(x<tspan baseline-shift="sub" font-size="9">t−1</tspan> | x<tspan baseline-shift="sub" font-size="9">t</tspan>)</text>

  <path d="M256 170 Q212 202 168 170" stroke="#2f5d8a" stroke-width="1.8" fill="none" marker-end="url(#diff-rev)"/>
  <text x="212" y="206" text-anchor="middle" class="sm" fill="#2f5d8a">去噪</text>

  <!-- Bottom reverse banner -->
  <text x="380" y="236" text-anchor="middle" font-weight="600" fill="#2f5d8a">← 反向去噪过程 p<tspan baseline-shift="sub" font-size="9">θ</tspan>(x<tspan baseline-shift="sub" font-size="9">t−1</tspan> | x<tspan baseline-shift="sub" font-size="9">t</tspan>)（神经网络逐步还原高维空间中的真实样本）</text>
</svg>
<figcaption>扩散模型的双向流程：真实图像（高维像素空间中极小区域内的干净样本 x₀）经固定的前向过程 q(x<sub>t</sub> | x<sub>t−1</sub>) 逐步加噪，变为纯高斯噪声 x<sub>T</sub>；再由神经网络学习反向过程 p<sub>θ</sub>(x<sub>t−1</sub> | x<sub>t</sub>)，从噪声一步步去噪，得到新样本。</figcaption>
</figure>

我们可以把真实图像看成从某个未知分布 $$p_\text{data}(x)$$ 中采样得到的样本。**生成模型**要做的，就是只根据一批样本 $$x^{(1)}, \dots, x^{(N)}$$，学到一个能采样的模型 $$p_\theta(x) \approx p_\text{data}(x)$$，$$\theta$$ 是网络的参数。这个分布极其复杂，无法写出解析式；让网络一步把随机噪声变成图像（GAN（generative adversarial network，生成对抗网络）、VAE 的做法）各有难处，见 [DDPM 从零实现第 1.2 节](/deep-learning/ddpm-from-scratch/#12-一步生成为什么难)。

扩散模型换了一种做法，它由两个方向相反的马尔可夫链组成 [[1]](#ref-1)：

- **前向过程（forward / diffusion process）**：$$x_0 \to x_1 \to \dots \to x_T$$，从真实图像 $$x_0$$ 出发，每一步给上一步加一点高斯噪声，$$T$$ 步之后变成纯噪声 $$x_T$$。每一步记为 $$q(x_t \mid x_{t-1})$$，是人为固定的，**没有可训练参数**。
- **反向过程（reverse process）**：$$x_T \to x_{T-1} \to \dots \to x_0$$，每一步去掉一点噪声，记为 $$p_\theta(x_{t-1} \mid x_t)$$，由神经网络学习。生成新图像就是从一张随机噪声出发运行反向过程，所以它也叫**采样过程**。

<figure><img src="/deep-learning/assets/diffusion-study/ddpm-markov-chain.png" alt="DDPM 的前向和反向马尔可夫链"><figcaption>DDPM 的两条马尔可夫链。标着 q(x_t | x_{t-1}) 的箭头从左往右，是前向加噪；标着 p(x_{t-1} | x_t) 的箭头从右往左，是反向去噪（图中省略了下标 θ）。下面三张图分别是 x₀、中间某个 x_t 和 x_T。图源：DDPM [1] 图 2。</figcaption></figure>

为什么拆成很多小步就容易学、为什么训练时有现成的“标准答案”，[DDPM 从零实现第 1.3 节](/deep-learning/ddpm-from-scratch/#13-核心想法把加噪反过来)用墨水在清水里扩散的类比讲过，这里不再重复。

### 1.2 为什么要推导

读过 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/) 的代码会发现，训练只有几行：拿一张原图 $$x_0$$ 和一份随机噪声，用一个带根号的公式直接造出第 $$t$$ 步的带噪图 $$x_t$$；让网络猜加进去的是什么噪声，用均方误差（mean squared error，MSE）打分。采样时，每一步按一个由 $$\beta_t$$（第 $$t$$ 步加入的噪声方差）算出的系数，从当前图像里减去一部分预测的噪声，再加回一点随机噪声。

代码能跑，但几乎每一行都藏着一个“为什么”：

- 加噪公式里的系数为什么带根号？（[第 3.4 节](#34-为什么是这样的系数)）
- 加噪明明是一步一步做的，训练时为什么可以从 $$x_0$$ 直接跳到任意一步 $$x_t$$？（[第 3.2 节](#32-任意时刻的闭式解)）
- 生成模型的本意是让 $$p_\theta$$ 尽量接近 $$p_\text{data}$$，也就是最大化真实数据的似然；为什么最后训练的却是一个“猜噪声”的 MSE？两者是什么关系？（[第 4.2 节](#42-证据下界-elbo)到[第 4.4 节](#44-从-kl-到预测噪声)）
- 网络为什么预测噪声，而不是直接预测干净的图像？（[第 4.4 节](#44-从-kl-到预测噪声)）
- 采样时减去噪声的那个系数、每步加回的随机噪声的大小，又是从哪里来的？（[第 4.3 节](#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差)、[第 4.4 节](#44-从-kl-到预测噪声)）

本文就是逐个回答这些问题。弄清楚它们不只是为了“知道为什么”：后面不少方法直接建立在这里推出的式子上。例如 [DDIM](/deep-learning/ddim/) 的跳步采样用到了从 $$x_t$$ 一步估计 $$x_0$$ 的公式；让网络改为预测 $$x_0$$ 或速度 $$v$$，也要靠这些式子互相换算。

### 1.3 推导的主线

整条推导是一条链，每一步解决上一步留下的问题：

<figure class="ddpm-fig">
<svg viewBox="0 0 760 290" role="img" aria-label="推导主线的流程图">
  <defs><marker id="dfa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="15" y="45" width="160" height="76" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="95" y="72" text-anchor="middle" style="font-weight:600">前向单步</text>
  <text x="95" y="93" text-anchor="middle" class="sm">缩小一点，加一点噪声</text>
  <text x="95" y="111" text-anchor="middle" class="sm">3.1 节</text>
  <rect x="205" y="45" width="160" height="76" rx="8" fill="#e6eef6" stroke="#2f5d8a"/>
  <text x="285" y="72" text-anchor="middle" style="font-weight:600">闭式解 q(x<tspan baseline-shift="sub" font-size="10">t</tspan> | x<tspan baseline-shift="sub" font-size="10">0</tspan>)</text>
  <text x="285" y="93" text-anchor="middle" class="sm">从 x₀ 一步得到任意 x<tspan baseline-shift="sub" font-size="9">t</tspan></text>
  <text x="285" y="111" text-anchor="middle" class="sm">3.2 节</text>
  <rect x="395" y="45" width="160" height="76" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="475" y="72" text-anchor="middle" style="font-weight:600">反向一步</text>
  <text x="475" y="93" text-anchor="middle" class="sm">用高斯 p<tspan baseline-shift="sub" font-size="9">θ</tspan> 近似</text>
  <text x="475" y="111" text-anchor="middle" class="sm">4.1 节</text>
  <rect x="585" y="45" width="160" height="76" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="665" y="72" text-anchor="middle" style="font-weight:600">训练目标</text>
  <text x="665" y="93" text-anchor="middle" class="sm">最大似然 → ELBO</text>
  <text x="665" y="111" text-anchor="middle" class="sm">4.2 节</text>
  <line x1="175" y1="83" x2="203" y2="83" stroke="#475467" marker-end="url(#dfa)"/>
  <line x1="365" y1="83" x2="393" y2="83" stroke="#475467" marker-end="url(#dfa)"/>
  <line x1="555" y1="83" x2="583" y2="83" stroke="#475467" marker-end="url(#dfa)"/>
  <path d="M665,121 L665,152 L95,152 L95,183" fill="none" stroke="#475467" marker-end="url(#dfa)"/>
  <rect x="15" y="185" width="160" height="76" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="95" y="212" text-anchor="middle" style="font-weight:600">后验 q(x<tspan baseline-shift="sub" font-size="10">t−1</tspan> | x<tspan baseline-shift="sub" font-size="10">t</tspan>, x<tspan baseline-shift="sub" font-size="10">0</tspan>)</text>
  <text x="95" y="233" text-anchor="middle" class="sm">已知 x₀ 时的“标准答案”</text>
  <text x="95" y="251" text-anchor="middle" class="sm">4.3 节</text>
  <rect x="205" y="185" width="160" height="76" rx="8" fill="#f8ece0" stroke="#b5651d"/>
  <text x="285" y="212" text-anchor="middle" style="font-weight:600">化简 KL</text>
  <text x="285" y="233" text-anchor="middle" class="sm">变成预测噪声的 MSE</text>
  <text x="285" y="251" text-anchor="middle" class="sm">4.4 节</text>
  <rect x="395" y="185" width="160" height="76" rx="8" fill="#f3f5f7" stroke="#475467"/>
  <text x="475" y="212" text-anchor="middle" style="font-weight:600">训练与采样</text>
  <text x="475" y="233" text-anchor="middle" class="sm">两个算法和二维小例子</text>
  <text x="475" y="251" text-anchor="middle" class="sm">第 5 节</text>
  <line x1="175" y1="223" x2="203" y2="223" stroke="#475467" marker-end="url(#dfa)"/>
  <line x1="365" y1="223" x2="393" y2="223" stroke="#475467" marker-end="url(#dfa)"/>
  <text x="380" y="284" text-anchor="middle" class="sm">蓝：前向过程（固定、无参数）　橙：反向过程与训练目标　灰：最后得到的算法</text>
</svg>
<figcaption>推导的主线。每个框是一个结论，框里最后一行是推导它的章节；箭头表示后一个结论要用到前一个。</figcaption>
</figure>

1. **前向过程有闭式解。** 每一步加噪都是“把上一步缩小一点，再加一点高斯噪声”。各步的噪声互相独立，而独立的高斯噪声可以合并成一个，所以不管隔了多少步，$$x_t$$ 都能由 $$x_0$$ 和一份噪声一步写出来。训练时因此可以随机抽一个 $$t$$，直接构造 $$x_t$$。
2. **反向一步用高斯近似。** 真实的反向一步要用到整个数据分布，算不出来；但每一步加的噪声足够小时，它非常接近高斯，所以让网络给出一个高斯 $$p_\theta(x_{t-1} \mid x_t)$$ 来近似它。
3. **用 ELBO 代替似然。** 直接计算数据的对数似然 $$\log p_\theta(x_0)$$，要对所有中间步 $$x_1, \dots, x_T$$ 积分，同样算不出来。和 VAE 一样，改为最大化一个能计算的下界，即证据下界 ELBO；下界提高了，似然也跟着被推高。
4. **已知 $$x_0$$ 时，反向一步有“标准答案”。** 把 ELBO 适当拆开后，主体变成一系列比较：网络给出的反向一步，和“已知原图 $$x_0$$ 时真实的反向一步” $$q(x_{t-1} \mid x_t, x_0)$$。后者是严格的高斯，均值和方差都有闭式解。
5. **比较化简成猜噪声。** 两个高斯的方差都是固定的，比较只剩均值之差；而“标准答案”的均值里唯一未知的量就是当初加进去的噪声，于是网络只需要猜这份噪声，损失化简成噪声的 MSE。

第 4、5 步可以想成老师批改作业。出题的人（前向过程）知道原图 $$x_0$$，能精确算出“从 $$x_t$$ 应该退回到哪里”；学生（网络）看不到 $$x_0$$，只看到带噪的 $$x_t$$，要学着给出同样的答案。ELBO 把每一步“学生和老师的差距”加起来作为总分；化简之后会发现，两人的答案只差在“加进去的噪声”这一项上，所以批改时只需要看噪声猜得准不准。

最后，[第 5 节](#5-训练与采样)把这些结论组装成 DDPM 的训练和采样算法，并在一个二维的小例子上完整跑一遍。

### 1.4 它大致相当于什么

常见的几类生成模型思路不同：

<figure><img src="/deep-learning/assets/diffusion-study/generative-model-families.png" alt="GAN、VAE、归一化流和扩散模型的结构对比"><figcaption>四类生成模型的结构，从上到下依次是 GAN、VAE、归一化流和扩散模型。前三类都在数据 x 和隐变量 z 之间一步完成映射，扩散模型把它拆成 x₀ → x₁ → … → z 的很多小步。图源：Lilian Weng [3]。</figcaption></figure>

- **GAN**：生成器把噪声 $$z$$ 直接映射成图像，用判别器对抗训练，见 [GAN 篇](/deep-learning/generative-models-2-gan/)。
- **VAE**：编码器把 $$x$$ 压缩成隐变量 $$z$$，解码器再还原，训练时最大化证据下界 ELBO，见 [VAE 篇](/deep-learning/generative-models-1-vae/)。
- **归一化流（Normalizing Flow）**：用一串可逆变换把数据分布变成简单分布，生成时反过来做。
- **扩散模型**：把“数据 → 噪声”拆成很多个小步，每一步只加一点噪声；网络只需学会“去掉一点噪声”这件简单的事，反复做很多次就能从噪声得到数据。

从推导的角度看，扩散模型和 VAE 最接近：两者都可以看成“编码到隐变量、再解码回来”，训练目标都是 ELBO。区别在于：扩散模型的“编码器”（加噪过程）是固定的、没有参数；隐变量 $$x_1, \dots, x_T$$ 和原图尺寸相同；编码和解码都分成很多步。所以[第 4.2 节](#42-证据下界-elbo)的推导和 VAE 的 ELBO 推导思路一致，只是 VAE 的 ELBO 分成重建和 KL 两项，扩散模型的分成 $$T + 1$$ 项。

### 1.5 读完本章应该知道什么

扩散模型代码里的系数和那个 MSE 损失，都可以从“最大化真实数据的似然”一步步推出来。推导的主线是：前向过程有闭式解 → 反向一步用高斯近似 → 用 ELBO 代替似然 → 已知 $$x_0$$ 的后验给出每一步的“标准答案” → 和标准答案的比较化简成预测噪声的 MSE。

后面各章按这条主线展开：[第 2 节](#2-符号约定)约定符号；[第 3 节](#3-前向过程逐步加噪)是前向过程，包括闭式解、一个像素的手算和验证代码、系数为什么带根号以及 noise schedule 的选择；[第 4 节](#4-反向过程与训练目标)是反向过程与训练目标，依次是高斯近似、ELBO 的两种分解、后验的均值和方差、化简成预测噪声；[第 5 节](#5-训练与采样)是训练和采样算法以及一个可运行的二维小例子。

## 2. 符号约定

本文沿用 DDPM 论文 [[1]](#ref-1) 的记号，也就是全站的默认记号。代码变量一列对应 [5.2 节](#52-一个可运行的小例子)的小例子。

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$T$$ | 总步数。本文的推导和数值按 DDPM 取 $$T = 1000$$；5.2 节的小例子取 200；从 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/) 开始的实验改用 $$T = 300$$ | `T` | 标量 |
| $$t \in \{1, \dots, T\}$$ | 时间步，从 1 编号；$$t = 0$$ 表示原图 $$x_0$$ | `t`、`i`（0-based 下标，等于 $$t-1$$） | `(N,)` |
| $$x_0$$ | 原图（真实数据） | `x0` | `(N, 2)` |
| $$x_t$$ | 第 $$t$$ 步的带噪样本；$$x_{0:T}$$ 是 $$x_0, \dots, x_T$$ 的简写 | `x_t` | `(N, 2)` |
| $$\beta_t$$ | 前向第 $$t$$ 步加入的噪声方差（noise schedule） | `betas[t-1]` | `(T,)` |
| $$\alpha_t = 1 - \beta_t$$ | 单步信号保留比例 | `alphas[t-1]` | `(T,)` |
| $$\bar\alpha_t = \prod_{i=1}^{t} \alpha_i$$ | 累计信号保留比例，约定 $$\bar\alpha_0 = 1$$ | `alpha_bars[t-1]` | `(T,)` |
| $$\epsilon_t$$ | 前向第 $$t$$ 步（从 $$x_{t-1}$$ 到 $$x_t$$）新加的标准高斯噪声，各步独立 | 无 | |
| $$\epsilon$$ | 闭式解 $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ 里合并后的噪声，也是网络要预测的目标 | `eps` | `(N, 2)` |
| $$\epsilon_\theta(x_t, t)$$ | 网络预测的噪声 | `model(x_t, t)` | `(N, 2)` |
| $$q(\cdot)$$、$$p_\theta(\cdot)$$ | 前向过程（固定、无参数）和反向过程（网络） | 无 | |
| $$\tilde\mu_t,\ \tilde\beta_t$$ | 已知 $$x_0$$ 时反向一步的后验 $$q(x_{t-1} \mid x_t, x_0)$$ 的均值和方差（[4.3 节](#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差)） | 无 | |
| $$\mu_\theta,\ \sigma_t^2$$ | 网络的反向一步 $$p_\theta(x_{t-1} \mid x_t)$$ 的均值和方差。$$\sigma_t^2$$ 是**方差**，不学习，取 $$\beta_t$$ 或 $$\tilde\beta_t$$ | `mean`、`betas[i]`（小例子取 $$\sigma_t^2 = \beta_t$$） | |
| $$z$$ | 采样时每一步新抽的标准高斯噪声 | `z` | `(N, 2)` |

其中 $$N$$ 是 batch 大小，小例子的数据是二维点；图像数据的 shape 是 $$[B, C, H, W]$$。前置知识里的 $$x = \mu + \sigma\epsilon$$ 是一般的重参数化写法，那里的 $$\sigma$$ 是任意高斯的标准差，和反向过程的 $$\sigma_t$$ 无关。

## 3. 前向过程：逐步加噪

### 3.1 单步定义

DDPM 把每一步定义为一个线性高斯变换 [[1]](#ref-1)：

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\ \sqrt{1 - \beta_t}\, x_{t-1},\ \beta_t I\big),
$$

用重参数化写成采样的形式就是

$$
x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, I).
$$

- $$\beta_t \in (0, 1)$$ 是第 $$t$$ 步加入噪声的方差，是人为设定的超参数，称为 **noise schedule**。通常随 $$t$$ 增大：前期加噪少，后期加噪多。DDPM 用 $$T = 1000$$，$$\beta_t$$ 从 $$10^{-4}$$ 线性增加到 $$0.02$$。
- 均值 $$\sqrt{1 - \beta_t}\, x_{t-1}$$ 是上一步按比例缩小，方差 $$\beta_t$$ 和 $$x_{t-1}$$ 无关。

为了书写简洁，定义

$$
\alpha_t = 1 - \beta_t, \qquad \bar\alpha_t = \prod_{i=1}^{t} \alpha_i .
$$

$$\bar\alpha_t$$ 是累计乘积，从 $$\bar\alpha_1 \approx 1$$ 单调减小到 $$\bar\alpha_T \approx 0$$。

### 3.2 任意时刻的闭式解

前向过程有一个重要性质：**不需要一步步迭代，可以从 $$x_0$$ 直接算出任意 $$x_t$$** [[1]](#ref-1)[[3]](#ref-3)。我们的目标是把 $$x_t$$ 写成只含 $$x_0$$ 和一份标准高斯噪声的表达式。

推导只需要高斯分布的一个性质：**独立高斯相加仍是高斯，方差相加。** 若 $$\epsilon_1, \epsilon_2 \sim \mathcal{N}(0, I)$$ 相互独立，则

$$
a\,\epsilon_1 + b\,\epsilon_2 \sim \mathcal{N}\big(0,\ (a^2 + b^2) I\big),
$$

也就是说，它可以等价地写成一个标准高斯噪声乘以总标准差 $$\sqrt{a^2 + b^2}\,\bar\epsilon$$（其中 $$\bar\epsilon \sim \mathcal{N}(0, I)$$）。从单步公式出发，将 $$x_{t-1}$$ 的定义代入 $$x_t$$：

$$
\begin{aligned}
x_t &= \sqrt{\alpha_t}\, x_{t-1} + \sqrt{1 - \alpha_t}\, \epsilon_{t} \\
&= \sqrt{\alpha_t}\big(\sqrt{\alpha_{t-1}}\, x_{t-2} + \sqrt{1 - \alpha_{t-1}}\, \epsilon_{t-1}\big) + \sqrt{1 - \alpha_t}\, \epsilon_{t} \\
&= \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \underbrace{\sqrt{\alpha_t (1 - \alpha_{t-1})}\, \epsilon_{t-1} + \sqrt{1 - \alpha_t}\, \epsilon_{t}}_{\text{两个独立高斯之和}} \\
&= \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \sqrt{1 - \alpha_t \alpha_{t-1}}\, \bar\epsilon \\
&= \dots \\
&= \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon .
\end{aligned}
$$

第 3 到第 4 行把两个独立噪声合并成一个：它们的方差之和为

$$
\alpha_t(1 - \alpha_{t-1}) + (1 - \alpha_t)
= \alpha_t - \alpha_t \alpha_{t-1} + 1 - \alpha_t
= 1 - \alpha_t \alpha_{t-1},
$$

因此令 $$\bar\epsilon = \dfrac{\sqrt{\alpha_t(1-\alpha_{t-1})}\,\epsilon_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t}{\sqrt{1-\alpha_t\alpha_{t-1}}} \sim \mathcal{N}(0, I)$$，即可合并为单项。按同样规律继续展开到 $$x_0$$，合并后的总噪声记为 $$\epsilon \sim \mathcal{N}(0, I)$$（它是 $$\epsilon_1, \dots, \epsilon_t$$ 的归一化线性组合，与单步噪声 $$\epsilon_t$$ 不同）。于是得到任意时刻的闭式分布：

$$
\boxed{\ q(x_t \mid x_0) = \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I\big), \qquad x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon\ }
$$

这个式子是训练的基础：训练时随机抽一个 $$t$$，直接用它构造 $$x_t$$，不用把前面 $$t-1$$ 步都跑一遍。$$\sqrt{\bar\alpha_t}$$ 叫信号系数，$$\sqrt{1 - \bar\alpha_t}$$ 叫噪声系数，两者的平方和恒为 1。

下图是逐步加噪的示意：每一步把上一步的输出和一份新的高斯噪声相加，作为下一步的输入，几步之后原图的信息就被噪声淹没。

<figure><img src="/deep-learning/assets/diffusion-study/forward-process-steps.png" alt="前向过程逐步加噪的示意图"><figcaption>前向过程的逐步加噪示意：从原图 x₀ 出发，每一步加入高斯噪声得到 x₁, x₂, …, x_t，直到 T = 1000 步接近纯高斯噪声 x_T。</figcaption></figure>

<div class="note-callout" markdown="1">
**前向过程小结**

$$
\begin{aligned}
q(x_t \mid x_{t-1}) &= \mathcal{N}\big(x_t;\ \sqrt{\alpha_t}\, x_{t-1},\ (1 - \alpha_t) I\big) \\
q(x_t \mid x_0) &= \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I\big) \\
x_t &= \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) \\
\alpha_t &= 1 - \beta_t, \qquad \bar\alpha_t = \textstyle\prod_{i=1}^{t} \alpha_i
\end{aligned}
$$

</div>

### 3.3 手算一遍：一个像素的加噪

用一个像素的具体数字，把逐步加噪和上面的闭式解各算一遍。把一张图归一化到 $$[-1, 1]$$ 后，看其中一个像素值 $$x_0 = 0.6$$（和 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/)、[DDIM](/deep-learning/ddim/) 里手算例子用的是同一个像素）。设每一步 $$\beta = 0.1$$（真实模型里 $$\beta_t$$ 要小得多，这里只为看清变化），每一步做

$$
x_t = \sqrt{1 - \beta}\, x_{t-1} + \sqrt{\beta}\, \epsilon_t .
$$

如果某次采样的噪声依次是 $$\epsilon_1 = 0.5,\ \epsilon_2 = -1.2,\ \epsilon_3 = 0.3$$，则（$$\sqrt{0.9} = 0.949$$，$$\sqrt{0.1} = 0.316$$，结果按未取整的中间值计算）

| 步 | 计算 | 结果 |
|---|---|---|
| $$x_1$$ | $$0.949 \times 0.6 + 0.316 \times 0.5$$ | 0.727 |
| $$x_2$$ | $$0.949 \times 0.727 - 0.316 \times 1.2$$ | 0.311 |
| $$x_3$$ | $$0.949 \times 0.311 + 0.316 \times 0.3$$ | 0.389 |

原信号 0.6 前面的系数每步乘以 0.949，三步后剩 $$0.949^3 \approx 0.854$$；噪声的方差逐步累积，三步后是 $$1 - 0.9^3 = 0.271$$。这正是闭式解在 $$\bar\alpha_3 = 0.9^3 = 0.729$$ 时的两个系数：$$\sqrt{\bar\alpha_3} \approx 0.854$$，$$1 - \bar\alpha_3 = 0.271$$。所以把三步的噪声都看成随机变量时，$$x_3$$ 服从 $$\mathcal{N}(0.854 \times 0.6,\ 0.271) = \mathcal{N}(0.512,\ 0.271)$$，也就可以写成一步：$$x_3 = 0.854 \times 0.6 + \sqrt{0.271}\,\epsilon$$。例如合并后的噪声恰好是 $$\epsilon = -1.2$$ 时，$$x_3 = 0.512 + 0.521 \times (-1.2) = -0.112$$。步数足够多时原信号的系数趋近 0，噪声方差趋近 1，$$x_T$$ 就变成标准高斯噪声。

**用代码验证。** 下面几行（只用 Python 标准库）先按上表逐步加噪，再把三步加噪重复 20 万次，检查 $$x_3$$ 的均值和方差是否和闭式解一致：

```python
import math
import random

random.seed(0)
beta, x0 = 0.1, 0.6

# 表格里的三步：噪声依次取 0.5, -1.2, 0.3
x = x0
for eps in [0.5, -1.2, 0.3]:
    x = math.sqrt(1 - beta) * x + math.sqrt(beta) * eps
print(f"x_3 = {x:.3f}")                                  # 0.389

# 重复很多次：x_3 的均值和方差与闭式解一致
def forward(x0, steps):
    x = x0
    for _ in range(steps):
        x = math.sqrt(1 - beta) * x + math.sqrt(beta) * random.gauss(0, 1)
    return x

xs = [forward(x0, 3) for _ in range(200_000)]
mean = sum(xs) / len(xs)
var = sum((v - mean) ** 2 for v in xs) / len(xs)
abar = (1 - beta) ** 3
print(f"模拟：均值 {mean:.3f}，方差 {var:.3f}")             # 约 0.512、0.271
print(f"闭式解：均值 {math.sqrt(abar) * x0:.3f}，方差 {1 - abar:.3f}")  # 0.512、0.271
```

### 3.4 为什么是这样的系数

**为什么 $$x_{t-1}$$ 前面要乘一个小于 1 的系数？** 我们希望 $$T$$ 步之后 $$x_T$$ 和原图无关，并且服从标准高斯 $$\mathcal{N}(0, I)$$，这样生成时才能从标准高斯出发。只有每一步都把上一步缩小一点，原图的成分 $$\sqrt{\bar\alpha_t}\, x_0$$ 才会随 $$t$$ 增大逐渐趋于 0。

**为什么系数是 $$\sqrt{1 - \beta_t}$$，而不是 $$1 - \beta_t$$？** 为了让方差保持不变（variance preserving）。因为 $$\epsilon_t$$ 与 $$x_{t-1}$$ 独立，若 $$x_{t-1}$$ 各维度的方差为 1（数据归一化后近似成立），则每一步加噪后的方差仍为

$$
\mathrm{Var}(x_t) = (1 - \beta_t)\,\mathrm{Var}(x_{t-1}) + \beta_t = 1 - \beta_t + \beta_t = 1 .
$$

每一步方差都维持在 1，最后 $$x_T$$ 正好是方差为 1 的标准高斯（即使初始数据的方差不严格等于 1，由闭式解 $$\mathrm{Var}(x_t) = \bar\alpha_t\,\mathrm{Var}(x_0) + (1 - \bar\alpha_t)$$ 可见，随着 $$\bar\alpha_t \to 0$$，方差同样会收敛到 1）。如果去掉根号，写成 $$x_t = (1 - \beta_t)\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$，方差递推就变成 $$\mathrm{Var}(x_t) = (1 - \beta_t)^2\,\mathrm{Var}(x_{t-1}) + \beta_t$$：当 $$\mathrm{Var}(x_{t-1}) = 1$$ 时，第一步就降为 $$1 - \beta_1 + \beta_1^2 < 1$$，随后持续向约 $$\frac{1}{2 - \beta_t} \approx 0.5$$ 衰减。用 DDPM 的线性 schedule 实际算一下，1000 步后方差只剩约 0.505，$$x_T$$ 不再是标准高斯，和采样起点 $$\mathcal{N}(0, I)$$ 对不上。同时信号系数从 $$\sqrt{\bar\alpha_t}$$ 变成了 $$\bar\alpha_t$$：例如 $$\bar\alpha_t = 0.01$$ 时，带根号的信号系数是 0.1，不带根号只有 0.01，原图的信息消失得过快，后面大部分时间步都只剩噪声，可学习的信号很少。

### 3.5 noise schedule 的选择

DDPM 的 $$\beta_t$$ 是在 $$[10^{-4}, 0.02]$$ 上线性均匀取 $$T = 1000$$ 个值 [[1]](#ref-1)：

```python
import torch

T = 1000
betas = torch.linspace(1e-4, 0.02, T)          # beta_1 ... beta_T（代码下标 0 ... T-1）
alphas = 1.0 - betas                            # alpha_t
alpha_bars = torch.cumprod(alphas, dim=0)       # bar alpha_t
```

Stable Diffusion 用的是另一种写法，称为 scaled linear：先在 $$\sqrt{\beta}$$ 上线性取值，再平方。

```python
beta_start, beta_end, T = 0.00085, 0.012, 1000
betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T, dtype=torch.float64) ** 2
```

两端的值不变，中间的 $$\beta_t$$ 是 $$t$$ 的二次函数：前期增长慢、后期增长快，也就是前期每一步加的噪声更少，原图的细节保留得更久。下图对比了这两种取法在 $$[0.00085, 0.012]$$ 上的曲线：

<figure><img src="/deep-learning/assets/diffusion-study/beta-schedule-linear-vs-scaled.png" alt="线性和 scaled linear 两种 beta 曲线的对比"><figcaption>β_t 在 [0.00085, 0.012] 上的两种取法，T = 1000。橙线是线性取值；蓝线是 scaled linear（在 √β 上线性取值再平方），由上面两段代码直接画出。</figcaption></figure>

后来 Improved DDPM [[7]](#ref-7) 提出了余弦噪声调度（noise 的 cosine schedule，和训练时学习率的余弦调度不是一回事）。它不再先定 $$\beta_t$$，而是直接规定 $$\bar\alpha_t$$ 的形状：

$$
\bar\alpha_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\Big(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\Big),
$$

其中 $$s = 0.008$$ 是一个小偏移，让 $$t$$ 接近 0 时 $$\beta_t$$ 不至于过小。每一步的 $$\beta_t$$ 再由 $$\beta_t = 1 - \bar\alpha_t / \bar\alpha_{t-1}$$ 反推出来，并截断到不超过 0.999，防止 $$t$$ 接近 $$T$$ 时 $$\beta_t$$ 趋于 1。

下图对比两种 schedule。线性 schedule 的信号系数 $$\sqrt{\bar\alpha_t}$$ 在 $$t \approx 670$$ 之后已经低于 0.1，最后约三分之一的时间步几乎全是噪声，网络在这些步上学不到多少东西；余弦 schedule 让 $$\sqrt{\bar\alpha_t}$$ 大致匀速下降。右图用[信噪比](/deep-learning/ddpm-from-scratch/#112-信噪比snr和误差放大)（signal-to-noise ratio，SNR）$$\mathrm{SNR}(t) = \bar\alpha_t / (1 - \bar\alpha_t)$$ 描述每一步“信号和噪声谁占上风”，余弦 schedule 的 $$\log \mathrm{SNR}$$ 在中间一大段都下降得更平缓。

<figure><img src="/deep-learning/assets/diffusion-study/alpha-bar-linear-vs-cosine.png" alt="线性和余弦两种 noise schedule 的信号系数与信噪比对比"><figcaption>T = 1000 时线性 schedule（橙，β<sub>t</sub> 从 10<sup>−4</sup> 线性增加到 0.02）和余弦 schedule（蓝，s = 0.008）的对比。左：信号系数 √ᾱ<sub>t</sub>；右：以 10 为底的 log SNR(t)，虚线是 SNR = 1，即信号和噪声的方差相等。由 <code>code/diffusion/scripts/theory_figs.py</code> 画出。</figcaption></figure>

Stable Diffusion 3、FLUX 等则改用 [Flow Matching](/deep-learning/flow-matching/) 的线性插值路径。schedule 的选择会影响训练效率和画质，但不改变本文的推导。

## 4. 反向过程与训练目标

### 4.1 反向过程用高斯近似

生成时要从 $$x_T$$ 一步步得到 $$x_0$$，需要知道真实的反向分布 $$q(x_{t-1} \mid x_t)$$。按贝叶斯公式它等于 $$q(x_t \mid x_{t-1})\, q(x_{t-1}) / q(x_t)$$，其中 $$q(x_{t-1})$$、$$q(x_t)$$ 要对整个数据分布积分，无法计算。

所以我们用一个神经网络来近似它。DDPM 假设每一步反向分布也是高斯 [[1]](#ref-1)：

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big(x_{t-1};\ \mu_\theta(x_t, t),\ \Sigma_\theta(x_t, t)\big).
$$

这个假设的依据是：当每一步加的噪声足够小（$$\beta_t$$ 很小）时，真实的反向分布 $$q(x_{t-1} \mid x_t)$$ 也非常接近高斯 [[2]](#ref-2)。这也是扩散模型要分成很多小步的原因：步子小，每一步的反向分布才简单。

下图在二维数据上展示了这一点：

<figure><img src="/deep-learning/assets/diffusion-study/swiss-roll-forward-reverse.png" alt="二维螺旋数据上的前向轨迹、反向轨迹和漂移方向"><figcaption>二维螺旋数据上的扩散模型，三列分别是 t = 0、T/2、T。第一行是前向过程 q(x_{0:T})，螺旋逐渐变成噪声；第二行是学到的反向过程 p_θ(x_{0:T})，从噪声还原出螺旋；第三行是网络学到的漂移方向 μ_θ(x_t, t) − x_t。图源：Sohl-Dickstein et al. [2] 图 1。</figcaption></figure>

把每一步连起来，前向和反向两个过程的联合分布分别是

$$
q(x_{0:T}) = q(x_0) \prod_{t=1}^{T} q(x_t \mid x_{t-1}), \qquad
p_\theta(x_{0:T}) = p(x_T) \prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t),
$$

其中 $$q(x_0)$$ 就是真实数据分布，$$p(x_T) = \mathcal{N}(0, I)$$ 是反向过程的起点。把前向联合分布两边除以 $$q(x_0)$$，立刻得到给定原图 $$x_0$$ 时整条加噪轨迹的条件分布：

$$
q(x_{1:T} \mid x_0) = \frac{q(x_{0:T})}{q(x_0)} = \prod_{t=1}^{T} q(x_t \mid x_{t-1}).
$$

下一节的 ELBO 就从 $$p_\theta(x_{0:T})$$ 和 $$q(x_{1:T} \mid x_0)$$ 这两个连乘出发。

### 4.2 证据下界 ELBO

训练的目标是最大化数据的对数似然 $$\log p_\theta(x_0)$$。只有 $$x_0$$ 是观测到的，$$x_{1:T}$$ 都是隐变量，所以

$$
p_\theta(x_0) = \int p_\theta(x_{0:T})\, dx_{1:T} ,
$$

这个积分无法直接计算。和 [VAE](/deep-learning/generative-models-1-vae/) 一样，引入前向过程 $$q(x_{1:T} \mid x_0)$$ 作为隐变量的分布，用 Jensen 不等式得到一个下界 [[4]](#ref-4)：

$$
\begin{aligned}
\log p_\theta(x_0)
&= \log \int q(x_{1:T} \mid x_0)\, \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\, dx_{1:T} \\
&= \log \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\Big] \\
&\ge \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\Big] \;=:\; \text{ELBO} .
\end{aligned}
$$

第 3 行用了 Jensen 不等式：$$\log$$ 是凹函数，所以 $$\log \mathbb{E}[X] \ge \mathbb{E}[\log X]$$。这里先对单个样本 $$x_0$$ 推导下界；在整个数据集上训练时，再对 $$x_0 \sim q(x_0)$$ 取期望，最大化 $$\mathbb{E}_{q(x_0)}[\text{ELBO}]$$ 就间接地最大化了真实数据的对数似然。

Jensen 不等式丢掉的差距可以精确写出来。把 $$p_\theta(x_{0:T}) = p_\theta(x_0)\, p_\theta(x_{1:T} \mid x_0)$$ 代入 ELBO，$$\log p_\theta(x_0)$$ 与 $$x_{1:T}$$ 无关，可以提到期望外面：

$$
\text{ELBO} = \log p_\theta(x_0) - \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{q(x_{1:T} \mid x_0)}{p_\theta(x_{1:T} \mid x_0)}\Big]
= \log p_\theta(x_0) - \mathrm{KL}\big(q(x_{1:T} \mid x_0) \,\Vert\, p_\theta(x_{1:T} \mid x_0)\big) .
$$

所以似然和 ELBO 之差正好是一个 KL，KL 非负，ELBO 确实是下界。前向过程 $$q$$ 是固定的，这个差距只能靠反向过程缩小：$$p_\theta$$ 学得越好，它反推出的“给定 $$x_0$$ 时整条轨迹的分布” $$p_\theta(x_{1:T} \mid x_0)$$ 就越接近前向过程，下界也越紧。

接下来把 ELBO 展开成若干项，先看一种最直接的拆法为什么走不通，再引出 DDPM 实际采用的第二种分解。

#### 第一种分解：按前向的相邻两步

最自然的想法是直接把分子和分母的联合分布按马尔可夫链展开，再把相邻时间步配对：

$$
\begin{aligned}
\text{ELBO}
&= \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p(x_T) \prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t)}{\prod_{t=1}^{T} q(x_t \mid x_{t-1})}\Big] \\
&= \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p(x_T)\, p_\theta(x_0 \mid x_1) \prod_{t=1}^{T-1} p_\theta(x_t \mid x_{t+1})}{q(x_T \mid x_{T-1}) \prod_{t=1}^{T-1} q(x_t \mid x_{t-1})}\Big] \\
&= \mathbb{E}_{q(x_{1:T} \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]
 + \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p(x_T)}{q(x_T \mid x_{T-1})}\Big] \\
&\quad + \sum_{t=1}^{T-1} \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p_\theta(x_t \mid x_{t+1})}{q(x_t \mid x_{t-1})}\Big] .
\end{aligned}
$$

第 2 行把分子中 $$t = 1$$ 的 $$p_\theta(x_0 \mid x_1)$$ 和分母中 $$t = T$$ 的 $$q(x_T \mid x_{T-1})$$ 各拆出来；分子剩下的 $$\prod_{t=2}^{T} p_\theta(x_{t-1} \mid x_t)$$ 做变量代换（令新下标为 $$t - 1$$，范围随之变为 $$1$$ 到 $$T - 1$$），即可写成 $$\prod_{t=1}^{T-1} p_\theta(x_t \mid x_{t+1})$$；第 3 行把 $$\log$$ 内的乘积拆成求和，并交换求和与期望。

随后把每一项的期望缩小到真正用到的变量上（对其余无关变量边缘化积掉）。以第一项为例，$$\log p_\theta(x_0 \mid x_1)$$ 只依赖 $$x_1$$，对 $$x_{2:T}$$ 积分恒为 1：

$$
\begin{aligned}
\mathbb{E}_{q(x_{1:T} \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]
&= \int q(x_1 \mid x_0) \log p_\theta(x_0 \mid x_1) \Big[\int q(x_{2:T} \mid x_1)\, dx_{2:T}\Big] dx_1 \\
&= \mathbb{E}_{q(x_1 \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big].
\end{aligned}
$$

第二项只依赖 $$(x_{T-1}, x_T)$$，把联合分布拆成 $$q(x_{T-1}, x_T \mid x_0) = q(x_{T-1} \mid x_0)\,q(x_T \mid x_{T-1})$$ 后写成两层嵌套期望，再利用 $$\log\frac{p}{q} = -\log\frac{q}{p}$$，内层对 $$x_T$$ 的期望正好化成一个负 KL 散度：

$$
\begin{aligned}
\mathbb{E}_{q(x_{T-1}, x_T \mid x_0)}\Big[\log \frac{p(x_T)}{q(x_T \mid x_{T-1})}\Big]
&= -\mathbb{E}_{q(x_{T-1} \mid x_0)}\Big[\mathbb{E}_{q(x_T \mid x_{T-1})}\Big[\log \frac{q(x_T \mid x_{T-1})}{p(x_T)}\Big]\Big] \\
&= -\mathbb{E}_{q(x_{T-1} \mid x_0)}\big[\mathrm{KL}\big(q(x_T \mid x_{T-1}) \,\Vert\, p(x_T)\big)\big].
\end{aligned}
$$

于是三项合起来写成

$$
\begin{aligned}
\text{ELBO}
&= \underbrace{\mathbb{E}_{q(x_1 \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]}_{\text{重建项}}
 - \underbrace{\mathbb{E}_{q(x_{T-1} \mid x_0)}\big[\mathrm{KL}\big(q(x_T \mid x_{T-1}) \,\Vert\, p(x_T)\big)\big]}_{\text{先验匹配项}} \\
&\quad + \sum_{t=1}^{T-1} \mathbb{E}_{q(x_{t-1}, x_t, x_{t+1} \mid x_0)}\Big[\log \frac{p_\theta(x_t \mid x_{t+1})}{q(x_t \mid x_{t-1})}\Big]
\end{aligned}
$$

（其中 $$t = 1$$ 时 $$x_{t-1} = x_0$$ 已给定，该项只需对 $$q(x_1, x_2 \mid x_0)$$ 求期望）。

注意最后这个求和项**不能**直接写成 $$-\mathbb{E}_{q(x_{t-1}, x_{t+1} \mid x_0)}\big[\mathrm{KL}(q(x_t \mid x_{t-1}) \,\Vert\, p_\theta(x_t \mid x_{t+1}))\big]$$：在马尔可夫链 $$x_{t-1} \to x_t \to x_{t+1}$$ 中，$$x_{t+1}$$ 由 $$x_t$$ 生成，两者在给定 $$x_{t-1}$$ 时并不条件独立，因此 $$q(x_{t-1}, x_t, x_{t+1} \mid x_0) = q(x_{t-1} \mid x_0)\,q(x_t \mid x_{t-1})\,q(x_{t+1} \mid x_t) \neq q(x_{t-1}, x_{t+1} \mid x_0)\,q(x_t \mid x_{t-1})$$。也就是说，由于分子 $$p_\theta(x_t \mid x_{t+1})$$ 和分母 $$q(x_t \mid x_{t-1})$$ 的条件方向相反，这一项既无法解析化简为两个高斯之间的 KL 散度，直接用蒙特卡洛估计（见[数学基础第 4.4 节](/deep-learning/math-foundation/#44-蒙特卡洛估计)）时又要同时采样相邻的多个随机变量，方差很大、训练不稳定 [[4]](#ref-4)。

#### 第二种分解：以 $$x_0$$ 为条件

<figure class="ddpm-fig">
<svg viewBox="0 0 760 275" role="img" aria-label="两种 ELBO 分解里被比较的两个分布的条件方向">
  <defs>
    <marker id="elbo-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2f5d8a"/></marker>
    <marker id="elbo-o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b5651d"/></marker>
  </defs>
  <text x="380" y="20" text-anchor="middle" style="font-weight:600">第一种分解：比较的两个分布条件方向相反</text>
  <rect x="162" y="54" width="76" height="36" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="200" y="77" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:10px">t−1</tspan></text>
  <rect x="342" y="54" width="76" height="36" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="380" y="77" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:10px">t</tspan></text>
  <rect x="522" y="54" width="76" height="36" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="560" y="77" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:10px">t+1</tspan></text>

  <path d="M238,62 Q290,36 340,62" fill="none" stroke="#2f5d8a" stroke-width="1.6" marker-end="url(#elbo-b)"/>
  <text x="290" y="38" text-anchor="middle" style="fill:#2f5d8a">q(x<tspan baseline-shift="sub" style="font-size:10px">t</tspan> | x<tspan baseline-shift="sub" style="font-size:10px">t−1</tspan>)</text>
  <path d="M522,62 Q470,36 420,62" fill="none" stroke="#b5651d" stroke-width="1.6" marker-end="url(#elbo-o)"/>
  <text x="470" y="38" text-anchor="middle" style="fill:#b5651d">p<tspan baseline-shift="sub" style="font-size:10px">θ</tspan>(x<tspan baseline-shift="sub" style="font-size:10px">t</tspan> | x<tspan baseline-shift="sub" style="font-size:10px">t+1</tspan>)</text>
  <text x="380" y="118" text-anchor="middle" class="sm">一个以 x<tspan baseline-shift="sub" style="font-size:10px">t−1</tspan> 为条件，一个以 x<tspan baseline-shift="sub" style="font-size:10px">t+1</tspan> 为条件：合不成一个 KL，期望要同时对三个变量采样</text>
  <line x1="40" y1="138" x2="720" y2="138" stroke="#e4e7ec"/>
  <text x="380" y="162" text-anchor="middle" style="font-weight:600">第二种分解：两个分布都是“由 x<tspan baseline-shift="sub" style="font-size:10px">t</tspan> 推 x<tspan baseline-shift="sub" style="font-size:10px">t−1</tspan>”</text>
  <rect x="122" y="204" width="76" height="36" rx="8" fill="#e5f1e7" stroke="#3f7a4f"/>
  <text x="160" y="227" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:10px">0</tspan></text>
  <rect x="342" y="204" width="76" height="36" rx="8" fill="#efe8f6" stroke="#6a4c93"/>
  <text x="380" y="227" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:10px">t−1</tspan></text>
  <rect x="562" y="204" width="76" height="36" rx="8" fill="#f3f5f7" stroke="#667085"/>
  <text x="600" y="227" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:10px">t</tspan></text>

  <path d="M562,212 Q490,182 420,212" fill="none" stroke="#2f5d8a" stroke-width="1.6" marker-end="url(#elbo-b)"/>
  <path d="M198,212 Q270,182 340,212" fill="none" stroke="#2f5d8a" stroke-width="1.6" stroke-dasharray="5 3" marker-end="url(#elbo-b)"/>
  <text x="490" y="186" text-anchor="middle" style="fill:#2f5d8a">q(x<tspan baseline-shift="sub" style="font-size:10px">t−1</tspan> | x<tspan baseline-shift="sub" style="font-size:10px">t</tspan>, x<tspan baseline-shift="sub" style="font-size:10px">0</tspan>)</text>
  <text x="270" y="186" text-anchor="middle" class="sm" style="fill:#2f5d8a">x<tspan baseline-shift="sub" style="font-size:10px">0</tspan> 也是条件</text>
  <path d="M562,232 Q490,262 420,232" fill="none" stroke="#b5651d" stroke-width="1.6" marker-end="url(#elbo-o)"/>
  <text x="490" y="268" text-anchor="middle" style="fill:#b5651d">p<tspan baseline-shift="sub" style="font-size:10px">θ</tspan>(x<tspan baseline-shift="sub" style="font-size:10px">t−1</tspan> | x<tspan baseline-shift="sub" style="font-size:10px">t</tspan>)</text>
</svg>
<figcaption>两种分解里每一项比较的分布。紫色框是这一项要描述的变量，蓝色是前向过程给出的分布，橙色是网络的反向一步。第一种分解里两者依赖的变量不同；第二种分解用贝叶斯公式把前向的一步翻转过来，两者都描述“已知 x<sub>t</sub> 时 x<sub>t−1</sub> 在哪里”，差别正好是一个 KL 散度。</figcaption>
</figure>

为了把求和项真正化成解析的 KL 散度，需要让分母里前向过程的单步和分子 $$p_\theta(x_{t-1} \mid x_t)$$ 保持**相同的条件方向**（由 $$x_t$$ 指向 $$x_{t-1}$$）。由于前向过程是马尔可夫链，$$x_t$$ 在给定紧邻的前一步 $$x_{t-1}$$ 后与更早的 $$x_0$$ 条件独立，因此多加一个条件 $$x_0$$ 并不改变分布（$$q(x_t \mid x_{t-1}) = q(x_t \mid x_{t-1}, x_0)$$）；接着套用带条件 $$x_0$$ 的贝叶斯公式，就把条件方向从 $$x_{t-1} \to x_t$$ 翻转成了 $$x_t \to x_{t-1}$$：

$$
q(x_t \mid x_{t-1}) = q(x_t \mid x_{t-1}, x_0) = \frac{q(x_{t-1} \mid x_t, x_0)\; q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)} .
$$

当 $$t = 1$$ 时右边的分母是 $$q(x_0 \mid x_0)$$，没有意义，所以我们只对 $$t \ge 2$$ 使用这个翻转公式。先把 ELBO 分子分母中 $$t = 1$$ 的项单独提出来，再对其余 $$t \ge 2$$ 的分母项代入上式：

$$
\begin{aligned}
\text{ELBO}
&= \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p(x_T)\, p_\theta(x_0 \mid x_1) \prod_{t=2}^{T} p_\theta(x_{t-1} \mid x_t)}{q(x_1 \mid x_0) \prod_{t=2}^{T} q(x_t \mid x_{t-1})}\Big] \\
&= \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p(x_T)\, p_\theta(x_0 \mid x_1) \prod_{t=2}^{T} p_\theta(x_{t-1} \mid x_t)}{q(x_1 \mid x_0) \prod_{t=2}^{T} q(x_{t-1} \mid x_t, x_0) \cdot \prod_{t=2}^{T} \frac{q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)}}\Big] .
\end{aligned}
$$

分母末尾的连乘正好是一个望远镜乘积，前一项的分子与后一项的分母逐项抵消，只剩首尾两项：

$$
\begin{aligned}
\prod_{t=2}^{T} \frac{q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)}
&= \frac{q(x_2 \mid x_0)}{q(x_1 \mid x_0)} \cdot \frac{q(x_3 \mid x_0)}{q(x_2 \mid x_0)} \cdots \frac{q(x_T \mid x_0)}{q(x_{T-1} \mid x_0)} \\
&= \frac{q(x_T \mid x_0)}{q(x_1 \mid x_0)} .
\end{aligned}
$$

剩下的 $$1 / q(x_1 \mid x_0)$$ 又恰好和前面提出来的 $$q(x_1 \mid x_0)$$ 相消，分母干净地化为 $$q(x_T \mid x_0) \prod_{t=2}^{T} q(x_{t-1} \mid x_t, x_0)$$。将 $$\log$$ 内的乘积拆成三组求和，再把每组的期望边缘化到真正涉及的变量上 [[1]](#ref-1)[[4]](#ref-4)：

$$
\begin{aligned}
\text{ELBO}
&= \mathbb{E}_{q(x_{1:T} \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]
 + \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p(x_T)}{q(x_T \mid x_0)}\Big] \\
&\quad + \sum_{t=2}^{T} \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p_\theta(x_{t-1} \mid x_t)}{q(x_{t-1} \mid x_t, x_0)}\Big] \\
&= \mathbb{E}_{q(x_1 \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]
 + \mathbb{E}_{q(x_T \mid x_0)}\Big[\log \frac{p(x_T)}{q(x_T \mid x_0)}\Big] \\
&\quad + \sum_{t=2}^{T} \mathbb{E}_{q(x_t \mid x_0)}\Big[\mathbb{E}_{q(x_{t-1} \mid x_t, x_0)}\Big[\log \frac{p_\theta(x_{t-1} \mid x_t)}{q(x_{t-1} \mid x_t, x_0)}\Big]\Big] \\
&= \underbrace{\mathbb{E}_{q(x_1 \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]}_{-L_0\text{：重建项}}
 - \underbrace{\mathrm{KL}\big(q(x_T \mid x_0) \,\Vert\, p(x_T)\big)}_{L_T\text{：先验匹配项}} \\
&\quad - \sum_{t=2}^{T} \underbrace{\mathbb{E}_{q(x_t \mid x_0)}\Big[\mathrm{KL}\big(q(x_{t-1} \mid x_t, x_0) \,\Vert\, p_\theta(x_{t-1} \mid x_t)\big)\Big]}_{L_{t-1}\text{：去噪匹配项}} .
\end{aligned}
$$

第二个等号处，求和项只依赖 $$(x_{t-1}, x_t)$$，按 $$q(x_{t-1}, x_t \mid x_0) = q(x_t \mid x_0)\, q(x_{t-1} \mid x_t, x_0)$$ 分解后，内层对 $$x_{t-1}$$ 的期望严格等于一个负 KL 散度。因为最大化 $$\text{ELBO}$$ 等价于最小化 $$-\text{ELBO} = L_T + \sum_{t=2}^{T} L_{t-1} + L_0$$，这就是 DDPM 论文 [[1]](#ref-1) 中的变分损失分解。三项的含义分别是：

- **$$L_T$$** 比较前向过程的终点和标准高斯，两者都没有可训练参数，是常数，训练时忽略。
- **$$L_{t-1}$$** 要求网络的反向一步 $$p_\theta(x_{t-1} \mid x_t)$$ 去逼近“已知 $$x_0$$ 时的真实反向一步” $$q(x_{t-1} \mid x_t, x_0)$$。现在每一项只对**一个**随机变量 $$x_t$$ 求期望，而 $$x_t$$ 可以用 [3.2 节](#32-任意时刻的闭式解)的闭式解一步采样。这是训练的主体。
- **$$L_0$$** 是最后一步的重建项，DDPM 用一个离散的解码器处理；简化损失里它和 $$L_{t-1}$$ 合并成同一个形式。

$$q(x_{t-1} \mid x_t)$$ 无法计算，但加上条件 $$x_0$$ 后的 $$q(x_{t-1} \mid x_t, x_0)$$ 可以算出闭式解，这正是第二种分解可行的原因。下一节推导它。

### 4.3 后验 $$q(x_{t-1} \mid x_t, x_0)$$ 的均值和方差

把上一节的贝叶斯翻转式移项，当 $$t \ge 2$$ 时，右边三个分布都已知且都是各向同性的高斯分布：

$$
q(x_{t-1} \mid x_t, x_0) = \frac{q(x_t \mid x_{t-1})\, q(x_{t-1} \mid x_0)}{q(x_t \mid x_0)} \propto q(x_t \mid x_{t-1})\, q(x_{t-1} \mid x_0),
$$

其中分母 $$q(x_t \mid x_0)$$ 不含变量 $$x_{t-1}$$，作为与 $$x_{t-1}$$ 无关的归一化因子直接并入比例符号 $$\propto$$；分子的两个分布分别为

$$
q(x_t \mid x_{t-1}) = \mathcal{N}(\sqrt{\alpha_t}\, x_{t-1},\ \beta_t I), \qquad
q(x_{t-1} \mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_{t-1}}\, x_0,\ (1 - \bar\alpha_{t-1}) I).
$$

因为协方差矩阵都是标量乘单位矩阵 $$I$$，各维坐标彼此独立，下面只需对单个坐标做配方（对向量则是把平方理解为 $$\Vert \cdot \Vert^2$$、乘积理解为内积）。高斯密度 $$\propto \exp\big(-\frac{(x - \mu)^2}{2\sigma^2}\big)$$，两个高斯相乘对应指数相加，展开后按 $$x_{t-1}^2$$ 和 $$x_{t-1}$$ 合并同类项 [[3]](#ref-3)：

$$
\begin{aligned}
q(x_{t-1} \mid x_t, x_0)
&\propto \exp\Big(-\frac{1}{2}\Big(\frac{(x_t - \sqrt{\alpha_t}\, x_{t-1})^2}{\beta_t} + \frac{(x_{t-1} - \sqrt{\bar\alpha_{t-1}}\, x_0)^2}{1 - \bar\alpha_{t-1}}\Big)\Big) \\
&= \exp\Big(-\frac{1}{2}\Big(\frac{x_t^2 - 2\sqrt{\alpha_t}\, x_t {\color{blue}{x_{t-1}}} + \alpha_t {\color{red}{x_{t-1}^2}}}{\beta_t} + \frac{ {\color{red}{x_{t-1}^2}} - 2\sqrt{\bar\alpha_{t-1}}\, x_0 {\color{blue}{x_{t-1}}} + \bar\alpha_{t-1} x_0^2}{1 - \bar\alpha_{t-1}}\Big)\Big) \\
&= \exp\Big(-\frac{1}{2}\Big({\color{red}{\Big(\frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar\alpha_{t-1}}\Big)}}\, x_{t-1}^2 - {\color{blue}{\Big(\frac{2\sqrt{\alpha_t}}{\beta_t}\, x_t + \frac{2\sqrt{\bar\alpha_{t-1}}}{1 - \bar\alpha_{t-1}}\, x_0\Big)}}\, x_{t-1} + C(x_t, x_0)\Big)\Big)
\end{aligned}
$$

其中 $$C(x_t, x_0)$$ 收集了所有与 $$x_{t-1}$$ 无关的项。指数部分是 $$x_{t-1}$$ 的二次函数，因此后验仍是高斯分布（见[数学基础第 5.5 节配方](/deep-learning/math-foundation/#55-两个高斯相乘配方)），记为 $$\mathcal{N}(x_{t-1};\ \tilde\mu_t,\ \tilde\beta_t I)$$。将它与标准高斯的指数展开式 $$\exp\big(-\frac{1}{2}\big(\frac{1}{\tilde\beta_t} x_{t-1}^2 - \frac{2\tilde\mu_t}{\tilde\beta_t} x_{t-1} + \frac{\tilde\mu_t^2}{\tilde\beta_t}\big)\big)$$ 逐项对比系数，先由二次项系数解出方差 $$\tilde\beta_t$$（中间用到 $$\alpha_t \bar\alpha_{t-1} = \bar\alpha_t$$ 和 $$\alpha_t + \beta_t = 1$$）：

$$
\begin{aligned}
\frac{1}{\tilde\beta_t}
&= \frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar\alpha_{t-1}} \\
&= \frac{\alpha_t(1 - \bar\alpha_{t-1}) + \beta_t}{\beta_t(1 - \bar\alpha_{t-1})} \\
&= \frac{\alpha_t - \bar\alpha_t + \beta_t}{\beta_t(1 - \bar\alpha_{t-1})}
= \frac{1 - \bar\alpha_t}{\beta_t(1 - \bar\alpha_{t-1})},
\end{aligned}
$$

取倒数即得后验方差：

$$
\tilde\beta_t = \color{blue}{\frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\, \beta_t} .
$$

再对比一次项系数，有

$$
\frac{2\tilde\mu_t}{\tilde\beta_t} = \frac{2\sqrt{\alpha_t}}{\beta_t}\, x_t + \frac{2\sqrt{\bar\alpha_{t-1}}}{1 - \bar\alpha_{t-1}}\, x_0.
$$

两边约去 2、同乘刚算出的 $$\tilde\beta_t$$ 并消去公因式，得到后验均值：

$$
\begin{aligned}
\tilde\mu_t(x_t, x_0)
&= \Big(\frac{\sqrt{\alpha_t}}{\beta_t}\, x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1 - \bar\alpha_{t-1}}\, x_0\Big)\, \tilde\beta_t \\
&= \frac{\sqrt{\alpha_t}}{\beta_t}\cdot\frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\,\beta_t\, x_t
 + \frac{\sqrt{\bar\alpha_{t-1}}}{1 - \bar\alpha_{t-1}}\cdot\frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\,\beta_t\, x_0 \\
&= \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t + \frac{\sqrt{\bar\alpha_{t-1}}\, \beta_t}{1 - \bar\alpha_t}\, x_0 .
\end{aligned}
$$

均值是 $$x_t$$ 和 $$x_0$$ 的线性组合。但采样时我们并不知道 $$x_0$$，为了把 $$\tilde\mu_t$$ 改写成只依赖 $$x_t$$ 和加噪所用噪声 $$\epsilon$$ 的形式，利用 [3.2 节](#32-任意时刻的闭式解)的闭式解反解出 $$x_0$$：

$$
x_0 = \frac{1}{\sqrt{\bar\alpha_t}}\big(x_t - \sqrt{1 - \bar\alpha_t}\, \epsilon\big),
$$

将其代入上式，并利用 $$\frac{\sqrt{\bar\alpha_{t-1}}}{\sqrt{\bar\alpha_t}} = \frac{1}{\sqrt{\alpha_t}}$$ 与 $$\alpha_t(1 - \bar\alpha_{t-1}) + \beta_t = 1 - \bar\alpha_t$$ 合并 $$x_t$$ 的系数：

$$
\begin{aligned}
\tilde\mu_t
&= \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t
 + \frac{\sqrt{\bar\alpha_{t-1}}\, \beta_t}{1 - \bar\alpha_t}\cdot \frac{1}{\sqrt{\bar\alpha_t}}\big(x_t - \sqrt{1 - \bar\alpha_t}\, \epsilon\big) \\
&= \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t
 + \frac{\beta_t}{\sqrt{\alpha_t}\,(1 - \bar\alpha_t)}\, x_t
 - \frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}\, \epsilon \\
&= \frac{\alpha_t(1 - \bar\alpha_{t-1}) + \beta_t}{\sqrt{\alpha_t}\,(1 - \bar\alpha_t)}\, x_t
 - \frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}\, \epsilon \\
&= \frac{1 - \bar\alpha_t}{\sqrt{\alpha_t}\,(1 - \bar\alpha_t)}\, x_t
 - \frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}\, \epsilon \\
&= \color{red}{\frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon\Big)} .
\end{aligned}
$$

这里的 $$\epsilon$$ 就是从 $$x_0$$ 加噪得到 $$x_t$$ 时用的那个合并噪声。

<div class="note-callout" markdown="1">
**后验小结**

$$
\begin{aligned}
q(x_{t-1} \mid x_t, x_0) &= \mathcal{N}\big(x_{t-1};\ \tilde\mu_t,\ \tilde\beta_t I\big) \\
\tilde\mu_t &= \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon\Big)
= \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t + \frac{\sqrt{\bar\alpha_{t-1}}\, \beta_t}{1 - \bar\alpha_t}\, x_0 \\
\tilde\beta_t &= \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\, \beta_t
\end{aligned}
$$

</div>

**手算一遍：已知两端，中间一步在哪里。** 沿用 [3.3 节](#33-手算一遍一个像素的加噪)的像素：$$x_0 = 0.6$$，每步 $$\beta = 0.1$$，表格里两步加噪得到 $$x_1 = 0.727$$、$$x_2 = 0.311$$。现在只告诉我们 $$x_0$$ 和 $$x_2$$，问 $$x_1$$ 服从什么分布。$$t = 2$$ 时 $$\bar\alpha_1 = 0.9$$、$$\bar\alpha_2 = 0.81$$，代入后验小结：

$$
\begin{aligned}
\tilde\beta_2 &= \frac{1 - 0.9}{1 - 0.81} \times 0.1 = 0.0526, \\
\tilde\mu_2 &= \frac{\sqrt{0.9} \times (1 - 0.9)}{1 - 0.81}\, x_2 + \frac{\sqrt{0.9} \times 0.1}{1 - 0.81}\, x_0 = 0.499 \times 0.311 + 0.499 \times 0.6 = 0.455 .
\end{aligned}
$$

（两个系数恰好相等，是因为每步的 $$\beta$$ 相同且 $$t = 2$$，一般情况下并不相等。）也可以用噪声形式验证：由闭式解反解出合并噪声 $$\epsilon = (x_2 - \sqrt{0.81} \times 0.6) / \sqrt{0.19} = -0.526$$，代入 $$\tilde\mu_2 = \big(x_2 - \frac{0.1}{\sqrt{0.19}}\,\epsilon\big) / \sqrt{0.9} = 0.455$$，两种写法结果相同。

真实的 $$x_1 = 0.727$$ 比均值 0.455 大约 1.2 个标准差（$$\sqrt{0.0526} = 0.229$$），是这个后验分布里一个普通的样本。后验方差 0.0526 只有单步噪声方差 $$\beta = 0.1$$ 的一半左右：同时知道了起点 $$x_0$$ 和终点 $$x_2$$，中间这一步的不确定性就小了很多。反过来，如果不知道 $$x_0$$，$$x_1$$ 可能来自任何一张图，分布要宽得多，这正是 $$q(x_{t-1} \mid x_t)$$ 算不出来、而 $$q(x_{t-1} \mid x_t, x_0)$$ 可以算的原因。

**用代码验证。** 下面从 $$x_0$$ 出发做两步加噪，重复 400 万次，只保留 $$x_2$$ 落在 0.311 附近的样本，看它们的 $$x_1$$ 是否服从上面的高斯：

```python
import numpy as np

rng = np.random.default_rng(0)
beta, x0, x2_obs = 0.1, 0.6, 0.311

# 从 x0 出发做两步加噪，重复 N 次
N = 4_000_000
x1 = np.sqrt(1 - beta) * x0 + np.sqrt(beta) * rng.standard_normal(N)
x2 = np.sqrt(1 - beta) * x1 + np.sqrt(beta) * rng.standard_normal(N)

# 只留下 x2 ≈ 0.311 的样本：它们的 x1 近似服从 q(x1 | x2, x0)
keep = np.abs(x2 - x2_obs) < 0.005
print(f"保留 {keep.sum()} 个样本")                                    # 约 3.2 万
print(f"模拟：均值 {x1[keep].mean():.3f}，方差 {x1[keep].var():.4f}")  # 约 0.456、0.0525

# 后验小结的闭式解：t = 2，ᾱ_1 = 1 - β，ᾱ_2 = (1 - β)²
ab1, ab2 = 1 - beta, (1 - beta) ** 2
var = (1 - ab1) / (1 - ab2) * beta
mean = (np.sqrt(1 - beta) * (1 - ab1) * x2_obs + np.sqrt(ab1) * beta * x0) / (1 - ab2)
print(f"公式：均值 {mean:.3f}，方差 {var:.4f}")                        # 0.455、0.0526
```

### 4.4 从 KL 到“预测噪声”

$$L_{t-1}$$ 是两个各向同性高斯分布之间的 KL 散度。DDPM 把反向过程的方差固定为与时间步相关的常数 $$\Sigma_\theta(x_t, t) = \sigma_t^2 I$$（不参与学习），而后验的方差 $$\tilde\beta_t$$ 也是已知常数。两个 $$d$$ 维各向同性高斯之间的 KL 散度有闭式解：

$$
\mathrm{KL}\big(\mathcal{N}(\mu_1, \sigma_1^2 I) \,\Vert\, \mathcal{N}(\mu_2, \sigma_2^2 I)\big)
= \frac{1}{2\sigma_2^2}\Vert \mu_1 - \mu_2 \Vert^2
+ \frac{d}{2}\Big(\frac{\sigma_1^2}{\sigma_2^2} - 1 + \log\frac{\sigma_2^2}{\sigma_1^2}\Big).
$$

注意均值差前面的系数只取决于第二个分布的方差 $$\sigma_2^2$$，而后面与方差比值有关的项不含可训练参数 $$\theta$$（当 $$\sigma_1 = \sigma_2$$ 时该项为 0）。将其代入 $$L_{t-1}$$，并在整个数据分布 $$x_0 \sim q(x_0)$$ 上取期望，与 $$\theta$$ 无关的项合并进常数 $$C$$ [[1]](#ref-1)：

$$
\mathbb{E}_{q(x_0)}[L_{t-1}]
= \mathbb{E}_{q(x_0),\, q(x_t \mid x_0)}\Big[\frac{1}{2\sigma_t^2}\big\Vert \tilde\mu_t(x_t, x_0) - \mu_\theta(x_t, t)\big\Vert^2\Big] + C .
$$

网络可以直接输出 $$\mu_\theta$$，但 [4.3 节](#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差)已经表明真实后验均值可以写成 $$\frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon\big)$$，其中 $$x_t$$ 是网络的已知输入，唯一未知的量只有噪声 $$\epsilon$$。因此让网络 $$\epsilon_\theta(x_t, t)$$ 直接预测噪声，再按完全相同的形式构造均值：

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\Big).
$$

将 $$\tilde\mu_t$$ 与 $$\mu_\theta$$ 相减，其中的 $$x_t$$ 项正好抵消：

$$
\begin{aligned}
\tilde\mu_t(x_t, x_0) - \mu_\theta(x_t, t)
&= \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon\Big)
 - \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\Big) \\
&= -\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}\big(\epsilon - \epsilon_\theta(x_t, t)\big).
\end{aligned}
$$

取平方范数并除以 $$2\sigma_t^2$$，同时利用重参数化 $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$（$$\epsilon \sim \mathcal{N}(0, I)$$）把对 $$q(x_t \mid x_0)$$ 的期望改写为对 $$\epsilon$$ 的期望：

$$
\mathbb{E}_{q(x_0)}[L_{t-1}]
= \mathbb{E}_{x_0 \sim q(x_0),\ \epsilon \sim \mathcal{N}(0, I)}\Big[\frac{\beta_t^2}{2\sigma_t^2\, \alpha_t\, (1 - \bar\alpha_t)}\big\Vert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,\ t\big)\big\Vert^2\Big] + C .
$$

DDPM 进一步发现，**去掉前面随 $$t$$ 变化的权重**（并把 $$t = 1$$ 的重建项合并进来），训练更简单，生成质量反而更好 [[1]](#ref-1)。同时，总损失是对所有时间步求和 $$\sum_{t=1}^{T} (\cdots)$$，而对 $$t \in \{1, \dots, T\}$$ 求和正好等于 $$T$$ 倍的均匀分布期望 $$T\cdot\mathbb{E}_{t \sim \mathcal{U}\{1, T\}}[\cdots]$$；常数因子 $$T$$ 不改变最优点，因此训练每一步只需随机抽一个 $$t$$ 做蒙特卡洛估计，不必把全部 $$T$$ 步都算一遍。这就是最终的训练目标：

$$
\boxed{\ L_\text{simple} = \mathbb{E}_{t \sim \mathcal{U}\{1, T\},\ x_0 \sim q(x_0),\ \epsilon \sim \mathcal{N}(0, I)}\Big[\big\Vert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,\ t\big)\big\Vert^2\Big]\ }
$$

也就是**加噪时用的真实噪声和网络预测的噪声之间的均方误差**。注意它是差的平方（MSE），不是差本身。去掉随 $$t$$ 变化的权重相当于降低极小 $$t$$（几乎没有噪声、任务简单）的比重，相对加大噪声较大、更难的时间步的比重，让网络把容量集中在决定图像全局结构的去噪任务上。

**预测噪声和 score 的关系。** 对闭式解 $$q(x_t \mid x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I\big)$$ 的对数密度求 $$x_t$$ 的梯度：

$$
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar\alpha_t}\, x_0}{1 - \bar\alpha_t} = -\frac{\epsilon}{\sqrt{1 - \bar\alpha_t}} .
$$

对数密度的梯度叫 score，它指向概率变大最快的方向。上式说明，加进去的噪声乘以 $$-1/\sqrt{1 - \bar\alpha_t}$$ 就是这个 score。$$L_\text{simple}$$ 的最优解是给定 $$x_t$$ 时噪声的条件期望 $$\epsilon_\theta(x_t, t) = \mathbb{E}[\epsilon \mid x_t]$$，对应的 $$-\epsilon_\theta / \sqrt{1 - \bar\alpha_t}$$ 正好是边缘分布 $$q(x_t)$$ 的 score（Tweedie 公式，见[数学基础第 10.4 节](/deep-learning/math-foundation/#104-tweedie-公式预测噪声等价于估计-score)）。所以训练一个预测噪声的网络，等价于用去噪 score matching 学每个噪声水平下的 score，这是 [Score 与 SDE](/deep-learning/score-sde/#32-去噪-score-matching) 一篇的出发点。

<details class="callout" markdown="1">
<summary markdown="span">补充：ELBO 里的权重 $$w_t = \frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}$$ 在不同时间步相差多大？</summary>

取 $$\sigma_t^2 = \beta_t$$，权重化简为 $$w_t = \dfrac{\beta_t}{2\alpha_t(1 - \bar\alpha_t)}$$。在 DDPM 的线性 schedule（$$\beta_t: 10^{-4} \to 0.02,\ T = 1000$$）下：

- $$t = 1$$ 时，$$1 - \bar\alpha_1 = \beta_1$$，$$w_1 = \dfrac{1}{2\alpha_1} \approx 0.500$$；
- $$t = 10$$ 时，$$w_{10} \approx 0.074$$；
- $$t = 100$$ 时，$$w_{100} \approx 0.010$$；
- $$t = 500$$ 时，$$w_{500} \approx 0.0055$$；
- $$t = 1000$$ 时，$$w_{1000} \approx 0.010$$。

原始 ELBO 给 $$t = 1$$ 的权重几乎是 $$t = 500$$ 的 **90 倍**。极小 $$t$$ 对应肉眼几乎不可察觉的微弱噪声，模型花大量梯度去拟合这些像素级微调反而会牺牲中后期的结构生成质量，因此去掉 $$w_t$$ 后样本视觉质量明显更好。

</details>

关于方差 $$\sigma_t^2$$ 的取值，DDPM 试了 $$\sigma_t^2 = \beta_t$$ 和 $$\sigma_t^2 = \tilde\beta_t$$ 两种，结果相近 [[1]](#ref-1)。论文 3.2 节指出，前者在 $$x_0 \sim \mathcal{N}(0, I)$$ 时最优，后者在 $$x_0$$ 固定为一个点时最优，真实数据介于两者之间。Improved DDPM [[7]](#ref-7) 后来让网络学习在两者之间插值。

<details class="callout" markdown="1">
<summary markdown="span">补充：为什么 $$\sigma_t^2 = \beta_t$$ 和 $$\sigma_t^2 = \tilde\beta_t$$ 恰好是反向方差的两个极端？</summary>

- **下界 $$\tilde\beta_t$$（数据退化为单个确定点）**：如果整个数据分布集中在某一个固定样本 $$x_0$$ 上，那么知道 $$x_0$$ 并不提供额外信息，真实的反向分布就等于条件后验 $$q(x_{t-1} \mid x_t) = q(x_{t-1} \mid x_t, x_0)$$，其方差严格为 $$\tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\,\beta_t$$（特别地，$$t = 1$$ 时 $$\bar\alpha_0 = 1$$，$$\tilde\beta_1 = 0$$，与采样最后一步不加噪声吻合）。
- **上界 $$\beta_t$$（数据本身是标准高斯）**：如果 $$x_0 \sim \mathcal{N}(0, I)$$，由方差保持性质，每一步都有 $$x_{t-1} \sim \mathcal{N}(0, I)$$ 且 $$x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t \sim \mathcal{N}(0, I)$$，两者联合高斯且协方差为 $$\sqrt{\alpha_t}\,I$$。由联合高斯的条件分布公式（见[数学基础第 5.7 节](/deep-learning/math-foundation/#57-联合高斯的条件分布)），$$q(x_{t-1} \mid x_t) = \mathcal{N}(\sqrt{\alpha_t}\,x_t,\ (1 - \alpha_t)I) = \mathcal{N}(\sqrt{\alpha_t}\,x_t,\ \beta_t I)$$，方差严格为 $$\beta_t$$。

由于 $$\tilde\beta_t < \beta_t$$（对所有 $$t \ge 1$$），真实图像分布的反向单步方差通常落在这两者之间。

</details>

除了预测噪声 $$\epsilon$$，网络也可以预测 $$x_0$$ 或速度 $$v = \sqrt{\bar\alpha_t}\, \epsilon - \sqrt{1 - \bar\alpha_t}\, x_0$$，三者可以互相换算，见 [DDPM 从零实现第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)。

## 5. 训练与采样

### 5.1 两个算法

DDPM 论文的算法 1 和算法 2 [[1]](#ref-1)：

**训练**（重复直到收敛）：

1. 从数据集取一张图 $$x_0$$；
2. 随机取时间步 $$t \sim \mathcal{U}\{1, \dots, T\}$$；
3. 采样噪声 $$\epsilon \sim \mathcal{N}(0, I)$$；
4. 构造 $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$；
5. 对 $$\big\Vert \epsilon - \epsilon_\theta(x_t, t)\big\Vert^2$$ 做一步梯度下降。

**采样**：

1. 采样 $$x_T \sim \mathcal{N}(0, I)$$；
2. 对 $$t = T, T-1, \dots, 1$$：
   - 若 $$t > 1$$，采样 $$z \sim \mathcal{N}(0, I)$$，否则 $$z = 0$$；
   - $$x_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\Big(x_t - \dfrac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\Big) + \sigma_t z$$；
3. 返回 $$x_0$$。

采样的每一步就是“用网络算出后验均值 $$\mu_\theta$$，再加上方差为 $$\sigma_t^2$$ 的随机噪声”。最后一步（$$t = 1$$）不再加噪声，直接取均值：

$$
x_0 = \frac{1}{\sqrt{\alpha_1}}\Big(x_1 - \frac{\beta_1}{\sqrt{1 - \bar\alpha_1}}\, \epsilon_\theta(x_1, 1)\Big).
$$

下图是反向过程的几步示意：每一步网络预测出噪声，从当前图像中减去其中一小部分，再加回一点随机噪声。

<figure><img src="/deep-learning/assets/diffusion-study/reverse-process-steps.png" alt="反向过程逐步去噪的示意图"><figcaption>反向过程的逐步去噪示意：t 从 T 递减到 1（β_t 随之递减），每一步网络预测全部噪声 ε_θ(x_t, t)，按公式减去其中一小部分，再加回 √β_t·ε（t = 1 最后一步不加），最终得到样本 x₀。</figcaption></figure>

**每一步去掉多少噪声？** 网络预测的 $$\epsilon_\theta$$ 是从 $$x_0$$ 到 $$x_t$$ 累积的**全部**噪声，但每一步只减去它的一小部分，系数是 $$\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}$$。用 DDPM 的线性 schedule 计算，这个系数在 $$t = 1000$$ 时约 0.020，在 $$t = 500$$ 时约 0.011，在 $$t = 100$$ 到 $$t = 10$$ 之间约 0.006 到 0.007，在 $$t = 1$$ 时约 0.010。也就是每一步只去掉约 0.6% 到 2% 的噪声估计，所以需要上千步；直接 $$x_t - \epsilon_\theta$$ 并不会得到 $$x_0$$，因为 $$x_t$$ 里的噪声乘了系数 $$\sqrt{1 - \bar\alpha_t}$$，信号也乘了 $$\sqrt{\bar\alpha_t}$$。从 $$x_t$$ 一步估计 $$x_0$$ 的正确公式是 [4.3 节](#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差)的 $$\hat x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\, \epsilon_\theta) / \sqrt{\bar\alpha_t}$$，[DDIM](/deep-learning/ddim/) 正是利用这个估计实现了跳步采样。

### 5.2 一个可运行的小例子

下面在二维数据（单位圆上的点）上完整地训练并采样一个扩散模型，用一个小 MLP（multilayer perceptron，多层感知机）代替 U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)），CPU 上约 15 秒。代码和上面两个算法逐行对应。

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)

# 数据：单位圆上的点，x0 形状 (N, 2)
def sample_data(n):
    theta = torch.rand(n) * 2 * math.pi
    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)

# noise schedule（代码下标 0..T-1 对应公式里的 t = 1..T）
T = 200
betas = torch.linspace(1e-4, 0.05, T)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

# 噪声预测网络 eps_theta(x_t, t)：输入 x_t 和归一化的 t，输出与 x_t 同形状的噪声
class EpsMLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x_t, t):
        # 直接把 t/T 当成一个标量输入；图像模型通常改用正弦编码
        t_in = (t.float() / T).unsqueeze(1)          # (B, 1)
        return self.net(torch.cat([x_t, t_in], dim=1))

model = EpsMLP()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)

# 训练（算法 1）
for step in range(4000):
    x0 = sample_data(512)                              # 1. 取数据
    t = torch.randint(0, T, (512,))                    # 2. t ~ U{1..T}（代码 0..T-1）
    eps = torch.randn_like(x0)                         # 3. eps ~ N(0, I)
    ab = alpha_bars[t].unsqueeze(1)                    # (B,) → (B, 1)，才能和 (B, 2) 的 x0 广播
    x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps       # 4. 闭式加噪（3.2 节）
    loss = ((eps - model(x_t, t)) ** 2).mean()         # 5. L_simple
    opt.zero_grad()
    loss.backward()
    opt.step()

# 采样（算法 2），sigma_t^2 取 beta_t
@torch.no_grad()
def sample(n):
    x = torch.randn(n, 2)                              # x_T ~ N(0, I)
    for i in reversed(range(T)):                       # t = T..1
        t = torch.full((n,), i)
        eps_hat = model(x, t)
        # μ_θ = (x_t − β_t / √(1 − ᾱ_t) · ε_θ) / √α_t（4.4 节）
        mean = (x - betas[i] / (1 - alpha_bars[i]).sqrt() * eps_hat) / alphas[i].sqrt()
        # i == 0 即公式的 t = 1：最后一步不加噪声
        z = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
        x = mean + betas[i].sqrt() * z                 # σ_t² = β_t 是方差，乘 z 前开根号
    return x

samples = sample(2000)
radius = samples.norm(dim=1)
print(f"final loss {loss.item():.3f}, "
      f"sample radius mean {radius.mean():.3f}, std {radius.std():.3f}")
```

真实数据的半径恒为 1。训练后采样点的平均半径接近 1（一次运行的结果：平均半径 0.999，标准差 0.031），说明模型从纯噪声中还原出了圆环分布。

这里网络直接把 $$t/T$$ 当成一个标量和 $$x_t$$ 拼在一起输入。数据是二维点、网络是小 MLP 时这样做就够用；图像模型通常先用正弦编码把 $$t$$ 变成向量，再注入网络的每一层，见 [DDPM 从零实现第 6.2 节](/deep-learning/ddpm-from-scratch/#62-时间步编码sinusoidal-timestep-embedding)。

<blockquote markdown="1">
**易错点**

- **时间步下标差一位**：公式里 $$t = 1, \dots, T$$，代码里是 $$0, \dots, T-1$$；`alpha_bars[i]` 对应公式的 $$\bar\alpha_{i+1}$$。采样循环里“最后一步不加噪声”对应的是代码 `i == 0`。
- **广播**：`alpha_bars[t]` 形状是 `(B,)`，要 `unsqueeze` 到能和 `x0` 相乘的形状；图像数据是 `(B, 1, 1, 1)`。
- **损失是 MSE**：$$\Vert \epsilon - \epsilon_\theta \Vert^2$$ 取平均，不是 $$\epsilon - \epsilon_\theta$$ 本身。
- **数据范围**：图像要先归一化到 $$[-1, 1]$$，和 $$\mathcal{N}(0, I)$$ 的尺度一致；生成后再映射回 $$[0, 1]$$ 或 $$[0, 255]$$。
- **采样系数**：均值里噪声的系数是 $$\beta_t / \sqrt{1 - \bar\alpha_t}$$，分母是累计乘积 $$\bar\alpha_t$$，外面再除以 $$\sqrt{\alpha_t}$$（单步的 $$\alpha_t$$），两个 $$\alpha$$ 容易写混。

</blockquote>

## 6. 总结

| 步骤 | 公式 | 说明 |
|---|---|---|
| noise schedule | $$\beta_t$$；$$\alpha_t = 1 - \beta_t$$；$$\bar\alpha_t = \prod_{i \le t} \alpha_i$$ | 人为设定，DDPM 线性 $$10^{-4} \to 0.02$$，$$T = 1000$$ |
| 前向单步 | $$x_t = \sqrt{\alpha_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$ | 方差保持为 1 |
| 前向闭式解 | $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$ | 训练时一步得到任意 $$x_t$$ |
| 后验 | $$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}(\tilde\mu_t, \tilde\beta_t I)$$ | 已知 $$x_0$$ 时反向一步的真值 |
| 后验方差 | $$\tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\, \beta_t$$ | 采样时可取 $$\sigma_t^2 = \tilde\beta_t$$ 或 $$\beta_t$$ |
| 反向均值 | $$\mu_\theta = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\big)$$ | 网络只预测噪声 |
| 训练目标 | $$\mathbb{E}\Vert \epsilon - \epsilon_\theta(x_t, t)\Vert^2$$ | ELBO 去掉权重后的 $$L_\text{simple}$$ |
| 采样一步 | $$x_{t-1} = \mu_\theta + \sigma_t z$$，$$t = 1$$ 时 $$z = 0$$ | 从 $$x_T \sim \mathcal{N}(0, I)$$ 循环 $$T$$ 步 |

## 7. 自检

1. 前向过程单步为什么写成 $$x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$，而不是直接 $$x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$？
2. 推导 $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$。用到了高斯的什么性质？
3. [3.3 节](#33-手算一遍一个像素的加噪)一个像素的例子：$$x_0 = 0.6$$、每步 $$\beta = 0.1$$，三步后 $$x_3$$ 的分布是什么？（不看具体的噪声取值）
4. 为什么真实的反向一步 $$q(x_{t-1} \mid x_t)$$ 算不出来，而 $$q(x_{t-1} \mid x_t, x_0)$$ 可以？
5. ELBO 分解后有哪几项？哪一项和网络参数无关？
6. 为什么“预测均值”可以改写成“预测噪声”？写出 $$\mu_\theta$$ 和 $$\epsilon_\theta$$ 的关系。
7. $$L_\text{simple}$$ 相对完整的 ELBO 去掉了什么？这样做有什么效果？
8. 训练一步和采样一步分别要做什么？为什么训练可以随机抽一个 $$t$$，采样却要从 $$T$$ 走到 1？
9. 采样的最后一步（$$t = 1$$）为什么不加随机噪声？
10. $$\sigma_t^2$$ 取 $$\beta_t$$ 和取 $$\tilde\beta_t$$ 有什么区别？
11. ELBO 的第二种分解里，为什么 $$t = 1$$ 的项要单独拆出来？连乘相消之后分母剩下什么？
12. 用 DDPM 的线性 schedule，采样初期（$$t$$ 接近 $$T$$）和后期（$$t$$ 接近 1）每一步减去的噪声比例哪个大？
13. [4.3 节](#43-后验-qx_t-1-mid-x_t-x_0-的均值和方差)的例子里，已知 $$x_0 = 0.6$$、$$x_2 = 0.311$$（每步 $$\beta = 0.1$$），$$x_1$$ 的后验方差是多少？为什么它比单步的噪声方差 $$\beta$$ 小？

<details markdown="1">
<summary>参考答案</summary>

1. 乘 $$\sqrt{1 - \beta_t}$$ 让方差保持为 1：若 $$x_{t-1}$$ 方差为 1，则 $$x_t$$ 的方差是 $$(1 - \beta_t) + \beta_t = 1$$。直接加噪声时方差每步增加 $$\beta_t$$，$$T$$ 步后不会是标准高斯。
2. 把单步公式递推展开，每一步的噪声都是独立的零均值高斯，独立高斯之和仍是高斯，方差相加；系数的乘积是 $$\sqrt{\bar\alpha_t}$$，噪声的总方差是 $$1 - \bar\alpha_t$$。
3. $$\bar\alpha_3 = 0.9^3 = 0.729$$，所以 $$x_3 \sim \mathcal N(\sqrt{0.729} \times 0.6,\ 1 - 0.729) = \mathcal N(0.512, 0.271)$$。
4. $$q(x_{t-1} \mid x_t) = q(x_t \mid x_{t-1})\,q(x_{t-1}) / q(x_t)$$ 需要数据的边缘分布 $$q(x_{t-1})$$，它包含整个数据分布，算不出来。已知 $$x_0$$ 后，三个分布都是已知的高斯，由贝叶斯公式可以得到闭式的高斯后验。
5. 重建项 $$L_0$$、各个时间步的 KL 项 $$L_{t-1}$$（网络的反向一步对后验的 KL）、先验项 $$L_T$$。$$L_T$$ 只和前向过程有关，和网络参数无关。
6. 后验均值可以用 $$x_t$$ 和 $$\epsilon$$ 表示：$$\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\epsilon\big)$$，其中 $$x_t$$ 已知，只有 $$\epsilon$$ 未知。于是让网络预测 $$\epsilon$$，按同样的公式算出 $$\mu_\theta$$。
7. 去掉了每个时间步 KL 项前面依赖 $$t$$ 的权重，只保留噪声的 MSE。这相当于相对加大了大 $$t$$（噪声多、更难）的权重，实践中样本质量更好，实现也更简单。
8. 训练：抽一张图、一个 $$t$$、一份噪声，用闭式解一步得到 $$x_t$$，让网络预测噪声，算 MSE。采样：从 $$x_T \sim \mathcal N(0, I)$$ 开始，每一步用网络预测的噪声算出 $$\mu_\theta$$，加一点随机噪声得到 $$x_{t-1}$$。训练时有闭式解，任意 $$t$$ 都能直接构造；采样时不知道 $$x_0$$，只能一步一步往回走。
9. 最后一步输出的就是生成结果，再加噪声只会让图像变脏；$$t = 1$$ 时直接取均值。
10. 两者是反向方差的两个极端：$$\beta_t$$ 对应数据是标准高斯时的最优值，$$\tilde\beta_t$$ 对应数据是一个确定点时的最优值。DDPM 发现两者生成质量差不多。
11. 贝叶斯翻转 $$q(x_t \mid x_{t-1}) = q(x_{t-1} \mid x_t, x_0)\,q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ 在 $$t = 1$$ 时分母是 $$q(x_0 \mid x_0)$$，没有意义，所以只对 $$t \ge 2$$ 代入。$$\prod_{t=2}^{T} q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ 逐项相消剩 $$q(x_T \mid x_0) / q(x_1 \mid x_0)$$，其中的 $$q(x_1 \mid x_0)$$ 又和拆出来的 $$t = 1$$ 项相消，分母最后是 $$q(x_T \mid x_0) \prod_{t=2}^{T} q(x_{t-1} \mid x_t, x_0)$$。
12. 系数 $$\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}$$ 在 $$t = 1000$$ 时约 0.020，在 $$t = 10$$ 时约 0.006，所以采样初期减得多。采样时 $$t$$ 从 $$T$$ 往 1 走，$$\beta_t$$ 是递减的。
13. $$\tilde\beta_2 = \frac{1 - 0.9}{1 - 0.81} \times 0.1 \approx 0.053$$，约为 $$\beta$$ 的一半。前向的一步只知道起点，不确定性是 $$\beta$$；后验同时知道起点 $$x_0$$ 和终点 $$x_2$$，中间一步被两端夹住，所以更确定。

</details>

## 8. 要点回顾

- **扩散模型做什么？** 把“噪声 → 数据”拆成很多小步，网络每一步只学去掉一点噪声。
- **前向过程为什么要 $$\sqrt{1 - \beta_t}$$？** 保持方差为 1，使 $$x_T$$ 正好是标准高斯，同时原图信息不会过早消失。
- **为什么能一步得到 $$x_t$$？** 每步的噪声都是独立高斯，可以合并成一个，得到 $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$。
- **为什么反向过程可以用高斯？** 每步噪声很小时，真实的反向一步近似高斯；已知 $$x_0$$ 时，后验 $$q(x_{t-1} \mid x_t, x_0)$$ 严格是高斯，有闭式解。
- **训练目标怎么来的？** 最大化 ELBO；按 $$x_0$$ 条件分解后，主体是一系列“网络反向一步 vs 后验”的 KL，化简成噪声的 MSE，再去掉权重得到 $$L_\text{simple}$$。
- **为什么采样需要很多步？** 每一步只减去约 0.6% 到 2% 的噪声估计并重新加一点随机噪声；少步采样需要 [DDIM](/deep-learning/ddim/) 这样的确定性采样器，或 [Flow Matching](/deep-learning/flow-matching/) 这样更直的路径。
- **易错点**：公式里 $$t$$ 从 1 编号，代码下标从 0 开始；$$\sigma_t^2$$ 是方差，乘随机噪声前要开根号；采样均值里分母是 $$\sqrt{1 - \bar\alpha_t}$$（累计），外面除的是 $$\sqrt{\alpha_t}$$（单步）；网络预测的是累积的全部噪声，直接 $$x_t - \epsilon_\theta$$ 不是 $$x_0$$。
