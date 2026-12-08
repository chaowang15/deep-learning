---
date: 2026-11-27 22:49:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [Diffusion, Flow Matching, Rectified Flow, Sampling]
keywords: >-
  Flow Matching, Rectified Flow, Reflow, conditional flow matching, velocity field, probability path, continuity equation, ODE, Euler, Heun, DDIM, v-prediction, logit-normal, timestep shift, Stable Diffusion 3, FLUX, PyTorch.
summary: >-
  Flow Matching 与 Rectified Flow：为什么只要回归一个"速度" ε − x₀ 就能学会把噪声搬成数据。从速度场、概率路径和连续性方程讲起，推导条件 Flow Matching 损失为什么和真正的目标等价，Rectified Flow 的直线路径与 Reflow 拉直，和 DDPM / DDIM / v-prediction 的精确对应（线性路径上 Euler 一步就是 DDIM 一步），再到 SD3、FLUX 实际用的 logit-normal 时间采样和分辨率相关的时间偏移。附二维 Reflow 实验和 FashionMNIST 上的完整实现。
layout: note
title: "Flow Matching 与 Rectified Flow：从速度场到 SD3"
description: "Flow matching and rectified flow from scratch: velocity fields, the conditional flow matching loss, straight paths and reflow, the exact link to DDPM/DDIM, SD3/FLUX training details, and a PyTorch implementation with experiments."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Flow Matching 与 Rectified Flow：从速度场到 SD3

[DDPM](/deep-learning/ddpm-from-scratch/) 把生成拆成几百个“去掉一点噪声”的小步；[DDIM](/deep-learning/ddim/) 发现确定性的采样其实是在解一个 ODE，于是可以用几十步走完。**Flow Matching** 把这个观察推到底：既然最终用的是 ODE，那就**直接学这个 ODE 的速度场**，不再经过“加噪的马尔可夫链”（见[数学基础第 3.5 节](/deep-learning/math-foundation/#35-马尔可夫链)）和“预测噪声”这层包装。

它最常用的形式（Rectified Flow）只有两行：

$$
x_t = (1-t)\,x_0 + t\,\epsilon,\qquad \mathcal{L} = \mathbb{E}\,\big\lVert v_\theta(x_t, t) - (\epsilon - x_0)\big\rVert^2
$$

即在数据和噪声之间连一条直线，让网络预测沿直线运动的速度。Stable Diffusion 3（见[SD 篇的整体流程](/deep-learning/stable-diffusion/#12-整体流程训练和推理两条数据流)）、FLUX，以及 Movie Gen、Wan、HunyuanVideo 等视频模型都用这个目标训练。

本文的记号和前面的扩散系列一致：**$$t = 0$$ 是数据，$$t = 1$$ 是噪声**，生成时从 $$t = 1$$ 走到 $$t = 0$$。这和 SD3 论文相同，但和 Flow Matching、Rectified Flow 两篇原论文的方向相反，[第 2 节](#2-符号约定)给出对照表。

## 参考资料

本文主要参考 Flow Matching 原论文 [1] 和 Rectified Flow 原论文 [2]，SD3 的训练设定来自 [3]；想系统学习可以看 Meta 的教程和代码库 [4]，和扩散模型的对应关系推荐看博客 [5]。正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] Flow Matching 主论文**：Lipman, Chen, Ben-Hamu, Nickel, Le. *Flow Matching for Generative Modeling*. ICLR 2023. [arxiv.org/abs/2210.02747](https://arxiv.org/abs/2210.02747)。条件 Flow Matching 损失和它与边缘目标等价的证明（[第 4 节](#4-flow-matching)）出自这篇。
- <a id="ref-2"></a>**[2] Rectified Flow 主论文**：Liu, Gong, Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023. [arxiv.org/abs/2209.03003](https://arxiv.org/abs/2209.03003)。直线插值、Reflow 及其性质（[第 5 节](#5-rectified-flow直线路径与-reflow)）出自这篇。
- <a id="ref-3"></a>**[3] SD3**：Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*. ICML 2024. [arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)。logit-normal 时间采样、分辨率相关的时间偏移（[第 9 节](#9-sd3-和-flux-里的-flow-matching)）出自这篇。
- <a id="ref-4"></a>**[4] 最系统的教程和代码**：Lipman et al. *Flow Matching Guide and Code*. 2024. [arxiv.org/abs/2412.06264](https://arxiv.org/abs/2412.06264)，代码库 [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)。定义、证明和各种变体都有，推导细节不清楚时查这篇。
- <a id="ref-5"></a>**[5] 讲清和扩散关系的博客**：Gao, Hoogeboom, Heek, Bortoli, Murphy, Salimans. *Diffusion Meets Flow Matching: Two Sides of the Same Coin*. 2024. [diffusionflow.github.io](https://diffusionflow.github.io/)。[第 6 节](#6-和-ddpmddim-的关系)“Euler 一步等于 DDIM 一步”、损失加权的换算都可以在这里找到更多讨论。
- <a id="ref-6"></a>**[6] Reflow 用在大模型上**：Liu et al. *InstaFlow: One Step is Enough for High-Quality Diffusion-Based Text-to-Image Generation*. ICLR 2024. [arxiv.org/abs/2309.06380](https://arxiv.org/abs/2309.06380)。对 Stable Diffusion 做 Reflow 再蒸馏，得到一步生成的模型（[第 5.4 节](#54-reflow-之后一步生成)）。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 扩散留下的问题；直接学速度场；只回归条件速度；整体 pipeline |
| 2 | 符号约定 | $$t=0$$ 数据、$$t=1$$ 噪声；和原论文方向相反 |
| 3 | 用 ODE 生成数据 | 速度场、概率路径、连续性方程 |
| 4 | Flow Matching | 边缘速度场写不出来，但可以回归条件速度场，梯度相同 |
| 5 | Rectified Flow | 直线路径；边缘轨迹仍是弯的；Reflow 把它拉直 |
| 6 | 和 DDPM / DDIM 的关系 | 同属高斯路径；预测目标、损失加权可以互换；Euler 一步就是 DDIM 一步 |
| 7 | 实现 | 训练损失、时间采样、Euler / Heun 采样、CFG、代码检查 |
| 8 | FashionMNIST 实验 | 步数、采样器阶数 |
| 9 | SD3 / FLUX 的做法 | logit-normal 时间采样、分辨率相关的时间偏移、引导蒸馏 |
| 10–12 | 总结、自检、要点回顾 | |

### 前置知识

- **DDPM 的前向加噪** $$x_t = a_t x_0 + s_t \epsilon$$（$$a_t = \sqrt{\bar\alpha_t}$$，$$s_t = \sqrt{1-\bar\alpha_t}$$），以及 ε / x₀ / v 三种预测目标：见 [DDPM 从零实现第 5 节](/deep-learning/ddpm-from-scratch/#5-前向加噪forward-process)、[第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)。
- **ODE 和 Euler 法**（见[数学基础第 11.2 节](/deep-learning/math-foundation/#112-euler-法和-heun-法)），以及“确定性 DDIM 是一个 ODE 的 Euler 法”：见 [DDIM](/deep-learning/ddim/) 的背景一节，以及本文[第 6 节](#6-和-ddpmddim-的关系)。
- **生成模型要解决的问题**（从一个简单分布采样，变成从数据分布采样）：见 [VAE](/deep-learning/generative-models-1-vae/)、[GAN](/deep-learning/generative-models-2-gan/)。本文的二维实验和 GAN 篇用的是同一个“8 个高斯”的数据，可以对照着看。

## 1. 背景

扩散模型已经能生成很好的图像，用起来却有些别扭。本章先说它留下了什么问题，再说 Flow Matching 的想法，以及它为什么只需要回归一个很简单的目标。DDPM 和 DDIM 本身不再重讲，见 [DDPM 从零实现](/deep-learning/ddpm-from-scratch/)和 [DDIM](/deep-learning/ddim/)。

### 1.1 扩散模型留下了什么问题

- **轨迹弯曲，步数多。** DDPM 把生成拆成几百个“去掉一点噪声”的小步；DDIM 发现确定性采样其实是在解一个 ODE，几十步就能走完。但这条 ODE 的轨迹是弯的，Euler 法这样的数值解法沿着弯路走，每步都带一点误差，步子一大就偏，所以步数很难再降。
- **各种设计的差异太多。** [噪声调度](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)怎么选，网络预测 $$\epsilon$$、$$x_0$$ 还是 $$v$$，损失按什么权重，采样用 DDPM 还是 DDIM，每一项都有好几种选法，而且互相牵连：换一项，常常要把别的也重新调一遍。
- **训练目标绕了一层。** 网络预测的是“加进去的噪声”，要靠调度表换算成移动方向，采样器才能用。真正需要的其实是“这个点接下来往哪走”。

### 1.2 速度场和流


想象平面上每个位置都画着一个小箭头，表示“一个粒子到了这里，下一瞬间往哪个方向、以多快的速度走”。这些箭头合起来叫**速度场**（vector field）$$u_t(x)$$，它可以随时间 $$t$$ 变化。把一个粒子放在某处，让它一直顺着箭头走，走出的轨迹满足 ODE

$$
\frac{dx_t}{dt} = u_t(x_t)
$$

把**一大群**粒子同时放进去，它们整体的分布也会随之变化。Flow Matching 要做的，就是找一个速度场，使得：把一群服从标准高斯的粒子放在 $$t = 1$$，顺着箭头反向走到 $$t = 0$$，它们恰好变成服从数据分布的一群点。

<figure class="ddpm-fig">
<svg viewBox="0 0 760 280" role="img" aria-label="速度场把一团高斯噪声搬运成两团数据">
  <defs><marker id="fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#98a2b3"/></marker>
  <marker id="fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e0662b"/></marker></defs>
  <circle cx="620" cy="140" r="70" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="620" y="236" text-anchor="middle">t = 1：标准高斯噪声 ε</text>
  <ellipse cx="130" cy="78" rx="42" ry="26" fill="#fff4ec" stroke="#e0662b"/>
  <ellipse cx="130" cy="202" rx="42" ry="26" fill="#fff4ec" stroke="#e0662b"/>
  <text x="130" y="258" text-anchor="middle">t = 0：数据 x₀（两团）</text>
  <g stroke="#98a2b3" stroke-width="1.2" marker-end="url(#fa)">
    <line x1="520" y1="95" x2="485" y2="88"/><line x1="520" y1="140" x2="485" y2="140"/><line x1="520" y1="185" x2="485" y2="192"/>
    <line x1="420" y1="80" x2="385" y2="72"/><line x1="420" y1="125" x2="385" y2="112"/><line x1="420" y1="155" x2="385" y2="168"/><line x1="420" y1="200" x2="385" y2="208"/>
    <line x1="320" y1="70" x2="285" y2="70"/><line x1="320" y1="110" x2="285" y2="96"/><line x1="320" y1="170" x2="285" y2="184"/><line x1="320" y1="210" x2="285" y2="210"/>
    <line x1="230" y1="75" x2="195" y2="76"/><line x1="230" y1="205" x2="195" y2="203"/>
  </g>
  <path d="M600,120 C500,110 420,100 300,80 C240,72 200,76 160,78" fill="none" stroke="#e0662b" stroke-width="2.2" marker-end="url(#fb)"/>
  <path d="M640,165 C540,180 430,195 300,203 C240,206 200,204 160,202" fill="none" stroke="#e0662b" stroke-width="2.2" marker-end="url(#fb)"/>
  <circle cx="600" cy="120" r="4" fill="#2a6fdb"/><circle cx="640" cy="165" r="4" fill="#2a6fdb"/>
  <text x="380" y="30" text-anchor="middle" class="sm">灰色箭头：速度场 u_t(x)，每个位置、每个时刻一个方向</text>
  <text x="380" y="50" text-anchor="middle" class="sm">橙色曲线：单个粒子顺着速度场走出的轨迹（从 t = 1 走到 t = 0）</text>
</svg>
<figcaption>Flow Matching 学的是灰色箭头。生成时从右边的高斯里抽一个点，顺着箭头走到左边，就得到一个数据样本。</figcaption>
</figure>

和 DDPM 对比：DDPM 学的是“每一步该减掉多少噪声”，采样器再把它换算成移动方向；Flow Matching 直接学移动方向本身，采样器就是普通的 ODE 解法。

### 1.3 核心想法：直接学一个从噪声流向数据的速度场

既然最终用的是 ODE，那就**直接学这个 ODE 的速度场**：给每个位置、每个时刻一个箭头，一团标准高斯噪声顺着箭头流动，就变成数据。可以把噪声想成一堆散沙，数据是摆好的图案，速度场告诉每一粒沙往哪个方向走。

这条路径还可以自己指定，不必沿用扩散的调度。最简单的是：取一张干净的数据 $$x_0$$ 和一份标准高斯噪声 $$\epsilon$$，在它们之间连一条直线，匀速走过去：

$$
x_t = (1-t)\,x_0 + t\,\epsilon
$$

$$t$$ 从 0 到 1，位置从 $$x_0$$ 走到 $$\epsilon$$，整段位移是 $$\epsilon - x_0$$，所以每单位时间的速度恒为 $$\epsilon - x_0$$。直线有一个好处：速度在轨迹上不变，Euler 法一步就能精确走到终点，不会像弯路那样越走越偏。生成时反过来，从噪声 $$t=1$$ 走回数据 $$t=0$$。

### 1.4 巧妙在哪里：只回归条件速度就够

想让网络拟合的是速度场本身：位置 $$x$$ 处所有经过它的路径的平均速度。可是这要对未知的数据分布求平均，写不出来，也就没法直接当训练目标。

Flow Matching 的观察是：**不需要知道它。** 每次训练随机抽一对 $$(x_0, \epsilon)$$，这一对连成的直线速度 $$\epsilon - x_0$$ 是现成已知的，就让网络在 $$x_t$$ 处回归这个只属于这一对样本的速度。同一个 $$x_t$$ 会被许多对样本经过，网络不可能同时拟合它们，只能输出平均，而这个平均恰好就是想要的速度场（原因在[第 4.3 节](#43-条件-flow-matching-损失)证明）。于是训练只是一个普通的 MSE 回归：不用解 ODE，不用算似然，也没有噪声调度表。

代价是平均会让生成轨迹在直线的交叉处重新弯起来（[第 5.2 节](#52-条件路径是直线生成轨迹却是弯的)），[第 5.3 节](#53-reflow用模型自己的配对重新训练)的 Reflow 再把它拉直。

### 1.5 大致的 pipeline

**训练**，每一步：

1. 取一张数据 $$x_0$$，抽一份标准高斯噪声 $$\epsilon$$，抽一个时间 $$t \in [0, 1]$$；
2. 在直线上取点 $$x_t = (1-t)x_0 + t\epsilon$$；
3. 网络 $$v_\theta(x_t, t)$$ 预测速度，和 $$\epsilon - x_0$$ 做 MSE。

**采样**：

1. 从标准高斯抽一个点，作为 $$t = 1$$ 时的 $$x$$；
2. 用 ODE 解法（Euler、Heun）顺着 $$v_\theta$$ 从 $$t = 1$$ 积分到 $$t = 0$$，步数可以很少；
3. $$t = 0$$ 处的点就是生成的样本。

读完本章应该知道：扩散的弯路径和繁杂选择是动机，Flow Matching 用直线加条件速度回归把它们简化掉。后面各章展开：[第 3 节](#3-用-ode-生成数据)说明怎样用 ODE 生成数据，[第 4 节](#4-flow-matching)推导为什么条件回归是对的，[第 5 节](#5-rectified-flow直线路径与-reflow)讲直线路径和 Reflow，[第 6 节](#6-和-ddpmddim-的关系)把它和 DDPM、DDIM 精确对应，[第 7 节](#7-实现)和[第 8 节](#8-实验fashionmnist)是实现和实验，[第 9 节](#9-sd3-和-flux-里的-flow-matching)是 SD3 和 FLUX 的做法。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape |
|---|---|---|---|
| $$t \in [0, 1]$$ | 连续时间，$$t=0$$ 数据，$$t=1$$ 噪声 | `t` | `[B]` |
| $$x_0 \sim p_{\text{data}}$$ | 干净数据 | `x0` | `[B, C, H, W]` |
| $$\epsilon \sim \mathcal{N}(0, I)$$ | 标准高斯噪声，也就是 $$t=1$$ 的样本 | `eps` | `[B, C, H, W]` |
| $$x_t$$ | 时刻 $$t$$ 的中间状态 | `x_t` | `[B, C, H, W]` |
| $$a_t,\ s_t$$ | 一般高斯路径 $$x_t = a_t x_0 + s_t \epsilon$$ 的两个系数 | `a_t`, `s_t` | `[B, 1, 1, 1]` |
| $$p_t$$ | $$x_t$$ 的边缘分布（概率路径），$$p_0 = p_{\text{data}}$$，$$p_1 = \mathcal{N}(0, I)$$ | 无 | |
| $$u_t(x \mid x_0, \epsilon)$$ | 条件速度：单条路径 $$x_t$$ 对 $$t$$ 的导数 | `u` | `[B, C, H, W]` |
| $$u_t(x)$$ | 边缘速度场：所有经过 $$x$$ 的路径速度的平均 | 无（写不出来） | |
| $$v_\theta(x_t, t)$$ | 网络预测的速度 | `model(x_t, t)`、`v` | `[B, C, H, W]` |
| $$\hat v$$ | $$v_\theta(x_t, t)$$ 的简写：对直线路径速度 $$\epsilon - x_0$$ 的估计 | `v`、`v_hat` | `[B, C, H, W]` |
| $$\hat x_0,\ \hat\epsilon$$ | 由 $$\hat v$$ 换算出的数据和噪声估计（式 8） | 无 | `[B, C, H, W]` |
| $$N$$ | 采样步数 | `num_steps` | int |

**两个“速度”不要混淆。** 本文的 $$v$$、$$\hat v$$ 都指直线路径上对时间 $$t$$ 求导的速度 $$\epsilon - x_0$$。[DDPM 篇第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)的 $$v$$ 是 v-prediction 的目标 $$a_t\epsilon - s_t x_0$$（方差保持路径，对“角度” $$\phi$$ 求导）。两者不是同一个量，方向也不同，[第 6.2 节](#62-预测目标可以互相换算)给出换算。

**和原论文的记号对照。** 不同论文对时间方向和变量名的约定不同，本文统一成和扩散系列、SD3 一致的写法：

| | 数据在 | 噪声在 | 直线路径 | 速度目标 |
|---|---|---|---|---|
| 本文、SD3 [[3]](#ref-3) | $$t = 0$$，$$x_0$$ | $$t = 1$$，$$\epsilon$$ | $$(1-t)x_0 + t\epsilon$$ | $$\epsilon - x_0$$ |
| Flow Matching [[1]](#ref-1) | $$t = 1$$，$$x_1$$ | $$t = 0$$，$$x_0$$ | $$t x_1 + (1-t)x_0$$（取 $$\sigma_{\min}=0$$） | $$x_1 - x_0$$ |
| Rectified Flow [[2]](#ref-2) | $$t = 1$$，$$X_1$$ | $$t = 0$$，$$X_0$$ | $$tX_1 + (1-t)X_0$$ | $$X_1 - X_0$$ |

原论文里 $$x_0$$ 是**噪声**、$$x_1$$ 是数据，正好和 DDPM 相反；对照原文时，把 $$t$$ 换成 $$1-t$$、速度取负号即可。

## 3. 用 ODE 生成数据

### 3.1 流和概率路径

给定速度场 $$u_t(x)$$，从任意起点 $$x_1$$ 出发解 ODE $$dx_t/dt = u_t(x_t)$$，得到一条轨迹。把“起点 $$\mapsto$$ 时刻 $$t$$ 的位置”这个映射记作 $$\psi_t$$，叫做**流**（flow）。如果起点服从 $$p_1 = \mathcal{N}(0, I)$$，那么 $$\psi_t(x_1)$$ 服从某个分布 $$p_t$$，随 $$t$$ 连续变化，这一族分布叫做**概率路径**（probability path）。

生成模型的目标可以写成：**找一个速度场，使它产生的概率路径在 $$t = 0$$ 时等于 $$p_{\text{data}}$$。** 采样时从 $$\mathcal{N}(0, I)$$ 抽一个点，用 ODE 解法从 $$t = 1$$ 积分到 $$t = 0$$ 即可。

### 3.2 连续性方程

速度场和它产生的概率路径之间的关系由**连续性方程**给出：

$$
\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big(p_t(x)\, u_t(x)\big) = 0
\tag{1}
$$

它表达的是“概率质量守恒”：某处的密度变化，等于流入和流出这一点的概率之差。$$p_t u_t$$ 是概率通量（向量场），$$\nabla\cdot$$ 是**散度**（divergence），对向量场 $$F(x) = (F_1, \dots, F_d)$$ 定义为各分量沿各自坐标的偏导之和 $$\nabla \cdot F = \sum_{j=1}^d \frac{\partial F_j}{\partial x_j}$$，衡量该点的净流出率。只要 $$u_t$$ 和 $$p_t$$ 满足式 (1)，就说 **$$u_t$$ 产生 $$p_t$$**。[第 4.2 节](#42-边缘速度场条件速度的条件期望)靠这个方程证明边缘速度场是正确的。

### 3.3 难点在哪里

用 ODE 做生成模型的想法比 Flow Matching 更早，叫 Continuous Normalizing Flow（CNF）。CNF 用最大似然（见[数学基础第 8 节](/deep-learning/math-foundation/#8-最大似然估计)）训练：要算 $$\log p_0(x)$$，必须把 ODE 从头到尾解一遍，还要沿途积分速度场的散度。每个训练样本都要跑一次 ODE 求解器，训练极慢，很难扩展到图像。

Flow Matching 换了一个思路：**先人为指定概率路径 $$p_t$$，再直接回归产生它的速度场**，训练时完全不需要解 ODE。困难在于：路径上的边缘速度场 $$u_t(x)$$ 写不出来。[第 4 节](#4-flow-matching)解决这个问题。

## 4. Flow Matching

### 4.1 先给每对样本设计一条路径

直接设计边缘的 $$p_t$$ 很难，但给**一对具体的样本** $$(x_0, \epsilon)$$ 设计一条路径很容易，比如 [[1]](#ref-1)

$$
x_t = a_t x_0 + s_t \epsilon,\qquad a_0 = 1,\ s_0 = 0,\qquad a_1 = 0,\ s_1 = 1
\tag{2}
$$

$$t = 0$$ 时是数据，$$t = 1$$ 时是噪声。这条路径（**条件路径**）的速度可以直接求导得到：

$$
u_t(x_t \mid x_0, \epsilon) = \frac{dx_t}{dt} = \dot a_t\, x_0 + \dot s_t\, \epsilon
\tag{3}
$$

$$\dot a_t$$、$$\dot s_t$$ 表示对 $$t$$ 的导数。对所有 $$(x_0, \epsilon)$$ 对取平均，就得到边缘概率路径：

$$
p_t(x) = \mathbb{E}_{x_0, \epsilon}\big[\, p_t(x \mid x_0, \epsilon)\,\big]
$$

这和 DDPM 的前向过程一样：给定 $$x_0$$，$$x_t$$ 是一个高斯；对 $$x_0$$ 取平均，就是 $$x_t$$ 的边缘分布。$$p_0 = p_{\text{data}}$$，$$p_1 = \mathcal{N}(0, I)$$，满足[第 3 节](#3-用-ode-生成数据)的要求。

### 4.2 边缘速度场：条件速度的条件期望

产生边缘路径 $$p_t$$ 的速度场是

$$
\begin{aligned}
u_t(x)
&= \mathbb{E}\big[\, u_t(x_t \mid x_0, \epsilon) \;\big|\; x_t = x \,\big] \\
&= \mathbb{E}\big[\, \dot a_t x_0 + \dot s_t \epsilon \;\big|\; x_t = x \,\big]
\end{aligned}
\tag{4}
$$

即：所有恰好在时刻 $$t$$ 经过位置 $$x$$ 的条件路径，把它们的速度取平均。

**证明。** 记条件变量 $$z = (x_0, \epsilon)$$。对固定的 $$z$$，确定性条件路径 $$x_t = a_t x_0 + s_t \epsilon$$ 对应的条件分布是集中在该点上的 Dirac 分布 $$p_t(x \mid z) = \delta\big(x - (a_t x_0 + s_t\epsilon)\big)$$（也可看作方差趋于 0 的高斯路径极限），它与条件速度 $$u_t(x \mid z)$$ 满足连续性方程：

$$
\frac{\partial p_t(x \mid z)}{\partial t} + \nabla\cdot\big(p_t(x \mid z)\, u_t(x \mid z)\big) = 0.
$$

两边对 $$z \sim q(z)$$ 取期望，第一项变成 $$\partial_t \mathbb{E}_z[p_t(x \mid z)] = \partial_t p_t(x)$$；第二项中，由贝叶斯公式 $$p_t(x \mid z)\,q(z) = p_t(x)\,q(z \mid x_t = x)$$：

$$
\begin{aligned}
\mathbb{E}_z\big[p_t(x \mid z)\, u_t(x \mid z)\big]
&= \int p_t(x \mid z)\,q(z)\,u_t(x \mid z)\,dz \\
&= p_t(x)\int q(z \mid x_t = x)\,u_t(x \mid z)\,dz \\
&= p_t(x)\,\mathbb{E}\big[u_t(x \mid z) \mid x_t = x\big] = p_t(x)\, u_t(x).
\end{aligned}
$$

代回即得 $$\partial_t p_t + \nabla\cdot(p_t u_t) = 0$$，所以 $$u_t$$ 产生 $$p_t$$。$$\square$$

[第 7.1 节](#71-最小版本一维高斯)里的一维高斯例子用的就是式 (4)：$$x_t$$ 和 $$\epsilon - x_0$$ 是联合高斯，条件期望有闭式解（见[数学基础第 5.7 节](/deep-learning/math-foundation/#57-联合高斯的条件分布)）。一般的数据分布没有闭式解，因为要对所有可能经过 $$x$$ 的 $$x_0$$ 求平均，而 $$x_0$$ 的分布正是我们不知道的东西。

### 4.3 条件 Flow Matching 损失

想要的训练目标是让网络逼近边缘速度场（Flow Matching 损失）：

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t,\, x_t \sim p_t}\big\lVert v_\theta(x_t, t) - u_t(x_t)\big\rVert^2
$$

$$u_t(x_t)$$ 算不出来，这个损失没法直接用。Flow Matching 的关键结论是：把目标换成**条件速度**，得到的条件 Flow Matching（CFM）损失

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t,\, x_0,\, \epsilon}\big\lVert v_\theta(x_t, t) - u_t(x_t \mid x_0, \epsilon)\big\rVert^2
\tag{5}
$$

和 $$\mathcal{L}_{\text{FM}}$$ **只差一个与 $$\theta$$ 无关的常数**，因此梯度相同、最优解相同 [[1]](#ref-1)。

**证明。** 记 $$v = v_\theta(x_t, t)$$，$$u_c = u_t(x_t \mid x_0, \epsilon)$$，$$u = u_t(x_t)$$。展开平方：

$$
\lVert v - u_c\rVert^2 = \lVert v\rVert^2 - 2\langle v, u_c\rangle + \lVert u_c\rVert^2
$$

先固定 $$x_t$$、对 $$(x_0, \epsilon)$$ 取条件期望。$$v$$ 只依赖 $$x_t$$，所以 $$\mathbb{E}[\langle v, u_c\rangle \mid x_t] = \langle v, \mathbb{E}[u_c \mid x_t]\rangle = \langle v, u\rangle$$（式 4）。再用全期望公式（见[数学基础第 4.3 节](/deep-learning/math-foundation/#43-条件期望)）对 $$x_t$$ 和 $$t$$ 取期望，配凑出 $$\lVert v - u\rVert^2$$：

$$
\begin{aligned}
\mathcal{L}_{\text{CFM}}
&= \mathbb{E}\big[\lVert v\rVert^2 - 2\langle v, u\rangle\big] + \mathbb{E}\lVert u_c\rVert^2 \\
&= \mathbb{E}\big[\lVert v\rVert^2 - 2\langle v, u\rangle + \lVert u\rVert^2\big] + \mathbb{E}\lVert u_c\rVert^2 - \mathbb{E}\lVert u\rVert^2 \\
&= \mathcal{L}_{\text{FM}} + \underbrace{\mathbb{E}\lVert u_c\rVert^2 - \mathbb{E}\lVert u\rVert^2}_{\text{与 }\theta\text{ 无关}}.
\qquad\square
\end{aligned}
$$

这里用到一个事实：用 MSE 训练一个网络 $$f(x)$$ 去拟合随机目标 $$y$$，最优解是**条件期望**（完整推导见[数学基础第 4.3 节](/deep-learning/math-foundation/#43-条件期望)）：

$$
\arg\min_f\ \mathbb{E}\,\lVert f(x) - y \rVert^2 = \mathbb{E}[\,y \mid x\,]
$$

同一个输入 $$x$$ 对应多个可能的目标时，网络学到的是它们的平均。[DDIM 篇 4.1 节](/deep-learning/ddim/#41-如果噪声预测是完美的一步就够)“一步得到的是一张模糊的平均图”就是这个原因，[第 5.2 节](#52-条件路径是直线生成轨迹却是弯的)会再用到它。

这正是证明里的情形：用同一个输入 $$x_t$$ 去回归许多个不同的条件速度，网络学到的就是它们的平均，也就是式 (4) 的边缘速度场。

**这个常数不是 0。** 同一个 $$x_t$$ 可以由许多不同的 $$(x_0, \epsilon)$$ 产生，它们的条件速度各不相同，网络不可能同时拟合所有这些目标。所以 CFM 损失**不会降到 0**，训练曲线停在一个较高的值附近是正常的（[第 8 节](#8-实验fashionmnist)的损失曲线最后约 0.25），不能据此判断模型没训好。

### 4.4 常见的路径选择

式 (2) 里 $$a_t, s_t$$ 怎么选，决定了是哪一种方法。它们都属于**高斯路径**：给定 $$x_0$$，$$x_t \sim \mathcal{N}(a_t x_0, s_t^2 I)$$。

| 路径 | $$a_t$$ | $$s_t$$ | 条件速度 $$\dot a_t x_0 + \dot s_t \epsilon$$ | 出处 |
|---|---|---|---|---|
| 直线（Rectified Flow） | $$1 - t$$ | $$t$$ | $$\epsilon - x_0$$ | [[2]](#ref-2)、SD3 [[3]](#ref-3) |
| Flow Matching 的“最优传输”路径 | $$1 - t$$ | $$\sigma_{\min} + (1-\sigma_{\min})\,t$$ | $$(1-\sigma_{\min})\,\epsilon - x_0$$ | [[1]](#ref-1)，$$\sigma_{\min}$$ 如 $$10^{-4}$$ |
| 方差保持（DDPM 的连续版本） | $$\sqrt{\bar\alpha(t)}$$ | $$\sqrt{1-\bar\alpha(t)}$$ | 随调度而定，轨迹是圆弧 | DDPM、DDIM |
| 余弦 | $$\cos\frac{\pi t}{2}$$ | $$\sin\frac{\pi t}{2}$$ | $$\frac{\pi}{2}\big(\cos\tfrac{\pi t}{2}\,\epsilon - \sin\tfrac{\pi t}{2}\,x_0\big)$$ | 改进版 DDPM 的余弦调度 |

Flow Matching 论文 [[1]](#ref-1) 里的 $$\sigma_{\min}$$ 让 $$t = 0$$ 时保留一点点噪声，实践中几乎都直接取 0，就是第一行的直线。这几种路径的区别只是“在什么时刻加多少噪声”，[第 6 节](#6-和-ddpmddim-的关系)会看到它们可以互相换算。

> **易错点**
>
> 1. **网络学到的是边缘速度，不是条件速度。** 训练目标是 $$\epsilon - x_0$$，但网络在 $$x_t$$ 处看不到 $$x_0$$ 和 $$\epsilon$$，只能输出所有可能目标的平均。生成时顺着这个平均速度走出来的轨迹，和训练用的直线不是一回事（[第 5.2 节](#52-条件路径是直线生成轨迹却是弯的)）。
> 2. **CFM 损失有一个降不下去的下限。** 它等于条件速度在给定 $$x_t$$ 下的方差。比较不同路径、不同数据集的损失绝对值没有意义。
> 3. **时间是连续的。** 训练时 $$t \sim U(0, 1)$$（或[第 9 节](#9-sd3-和-flux-里的-flow-matching)的 logit-normal），不是从 $$\{1, \dots, T\}$$ 里抽整数。网络的时间编码要能接收小数；本文沿用 DDPM 的正弦编码，输入前把 $$t$$ 乘以 1000，放大到 0–1000，和整数时间步处于同一量级（DDPM 原论文 $$T = 1000$$；DDPM 篇用 $$T = 300$$，范围是 0–299）。

## 5. Rectified Flow：直线路径与 Reflow

### 5.1 直线路径

Rectified Flow [[2]](#ref-2) 取最简单的路径：在 $$x_0$$ 和 $$\epsilon$$ 之间连直线，匀速走过去。

$$
x_t = (1-t)\,x_0 + t\,\epsilon,\qquad u_t(x_t \mid x_0, \epsilon) = \epsilon - x_0
\tag{6}
$$

损失就是

$$
\mathcal{L}_{\text{RF}}(\theta) = \mathbb{E}_{t \sim U(0,1),\, x_0,\, \epsilon}\big\lVert v_\theta\big((1-t)x_0 + t\epsilon,\ t\big) - (\epsilon - x_0)\big\rVert^2
\tag{7}
$$

选直线的理由是：**直线是用 Euler 法最容易积分准确的轨迹**。如果 ODE 的轨迹全是直线，速度在轨迹上不变，Euler 法一步就能精确走到终点。

### 5.2 条件路径是直线，生成轨迹却是弯的

训练时 $$x_0$$ 和 $$\epsilon$$ 是**独立随机配对**的，不同的直线会大量交叉（下图 a）。在交叉点 $$x_t$$，网络看到的是“往好几个方向走”的训练目标，只能输出它们的平均（式 4）。顺着平均速度走出来的轨迹不会交叉，但会**弯曲**（下图 b）：从高斯中心出发的点，先朝所有数据的平均方向走，越接近终点才越确定自己要去哪个模式。

![二维 Rectified Flow 与 Reflow 的轨迹](/deep-learning/assets/flow-matching/toy_paths.png)

图中数据是半径 3 的圆上 8 个高斯（和 GAN 篇的二维实验相同），网络是一个 4 层 MLP。(a) 是训练时随机配对的直线；(b) 是训练好的模型用 100 步 Euler 解 ODE 得到的轨迹，靠近中心的点轨迹明显弯曲；(c) 是[第 5.3 节](#53-reflow用模型自己的配对重新训练) Reflow 之后的轨迹。

轨迹弯曲的直接后果是**少步采样不准**。下图上面一行是同一个模型用不同步数采样：

![二维实验：不同步数的采样结果](/deep-learning/assets/flow-matching/toy_steps.png)

- **1 步**：所有点都落在原点附近。$$t = 1$$ 时 $$x_1 = \epsilon$$ 和 $$x_0$$ 完全无关，网络学到的速度是 $$\mathbb{E}[\epsilon - x_0 \mid \epsilon] = \epsilon - \mathbb{E}[x_0]$$，走一整步就落在数据的平均值 $$\mathbb{E}[x_0] = 0$$ 上。这和 DDIM 篇“一步得到平均图”是同一个现象。
- **2 步、4 步**：点停在 8 个模式之间的连线上，还没分开。
- **100 步**：96.6% 的点落在某个模式 0.5 以内，8 个模式都覆盖到了。

### 5.3 Reflow：用模型自己的配对重新训练

既然弯曲来自“随机配对导致的交叉”，那就换一种不交叉的配对。Rectified Flow 的做法是 [[2]](#ref-2)：

1. 训练好第一个模型（称为 1-Rectified Flow）；
2. 抽大量噪声 $$\epsilon$$，用它解 ODE 得到对应的生成结果 $$\hat x_0 = \mathrm{ODE}(\epsilon)$$，得到配对 $$(\hat x_0, \epsilon)$$；
3. 在**这些固定配对**上用同样的损失 (7) 重新训练一个模型（2-Rectified Flow）。

这个操作叫 **Reflow**，可以重复多次（k-Rectified Flow）。它有三个性质 [[2]](#ref-2)：

- **边缘分布不变。** 第 1 步模型的 ODE 把 $$\mathcal{N}(0, I)$$ 搬到它学到的数据分布，所以新配对里 $$\epsilon$$ 仍然服从标准高斯、$$\hat x_0$$ 仍然服从（模型学到的）数据分布，只是配对方式变了。
- **新的直线几乎不交叉。** ODE 的轨迹不会交叉，用它产生的配对连成的直线也很少交叉，于是在每个 $$x_t$$ 上，训练目标几乎是唯一的，网络学到的平均速度就是那条直线自己的速度，轨迹变直。
- **传输代价不增加。** 对任意凸代价函数 $$c$$，$$\mathbb{E}\,c(\hat x_0 - \epsilon)$$ 在 Reflow 后不会变大。直观地说，配对变得更“就近”了。

二维实验里，用 1-RF 的 100 步 ODE 生成 5 万对 $$(\hat x_0, \epsilon)$$，再训练一个同样结构的 2-RF。上面的图 (c) 中轨迹几乎都是直线，第二张图的下面一行在 **1 步**时已经覆盖了全部 8 个模式。用“直度”$$S = \mathbb{E}_t\lVert v_\theta(x_t, t) - (\epsilon - \hat x_0)\rVert^2$$ 来量化：沿模型自己从 $$\epsilon$$ 到 $$\hat x_0$$ 的轨迹，测量每一处的速度和首尾连线方向的偏差，0 表示完全是直线。

| | 直度 $$S$$ | 1 步 | 2 步 | 4 步 | 8 步 | 100 步 |
|---|---|---|---|---|---|---|
| 1-RF：落在模式附近的比例 | 2.23 | 0% | 17.8% | 78.5% | 90.6% | 96.6% |
| 1-RF：和自己 100 步结果的平方误差 | | 8.85 | 0.88 | 0.089 | 0.022 | 0 |
| 2-RF：落在模式附近的比例 | 0.0027 | 78.9% | 81.4% | 84.9% | 88.0% | 91.4% |
| 2-RF：和自己 100 步结果的平方误差 | | 0.050 | 0.025 | 0.011 | 0.0033 | 0 |

Reflow 让直度下降了约 800 倍，1 步的误差从 8.85 降到 0.05。代价是 2-RF 在 100 步时的质量（91.4%）**低于** 1-RF（96.6%）：第二个模型学的是第一个模型的输出，第一个模型的误差被继承下来，第二次训练又引入新的误差。这正是论文和后续工作通常只做一到两次 Reflow、然后接蒸馏的原因。

### 5.4 Reflow 之后：一步生成

2-RF 的轨迹已经很直，再把“多步 ODE 的结果”蒸馏进一个一步模型就容易得多。InstaFlow [[6]](#ref-6) 对 Stable Diffusion 1.5 做了一次 Reflow，再做蒸馏，得到一步出图的文生图模型。直接对原始 SD 做一步蒸馏效果很差，因为原始模型的轨迹弯曲，“噪声 → 图像”的映射太复杂，学生网络学不会。

除了 Reflow，还有别的办法让配对更“就近”，例如在每个 batch 内部用最优传输重新配对噪声和数据（minibatch OT），思路相同，这里不展开。

> **易错点**
>
> 1. **Reflow 的配对必须固定。** 第 3 步训练时 $$(\hat x_0, \epsilon)$$ 是一起抽出来的，不能再把 $$\hat x_0$$ 和新抽的随机噪声配对，否则又退回了独立配对，什么也没改变。
> 2. **生成配对要用确定性的 ODE。** 用随机采样器（比如每步加噪的 SDE）得到的 $$\hat x_0$$ 和 $$\epsilon$$ 之间没有确定的对应关系，配对没有意义。
> 3. **Reflow 不是免费的。** 每做一次，都要先用 ODE 生成大量配对（二维实验里是 5 万对 × 100 步），再从头训练；多步采样的质量还可能下降。它的价值在于少步和一步生成。

### 5.5 手算一遍：一个像素


取 SD3 的直线路径 $$x_t = (1-t)x_0 + t\epsilon$$，干净像素 $$x_0 = 0.6$$，噪声 $$\epsilon = -1.2$$（和 DDPM 篇背景里的数值示例相同）：

1. **构造训练样本。** 随机抽到 $$t = 0.5$$，带噪像素 $$x_{0.5} = 0.5 \times 0.6 + 0.5 \times (-1.2) = -0.3$$。
2. **训练目标。** 这条直线的速度是 $$\epsilon - x_0 = -1.2 - 0.6 = -1.8$$，和 $$t$$ 无关。网络只看到 $$x_{0.5} = -0.3$$ 和 $$t = 0.5$$，假设它预测 $$\hat v = -1.7$$，损失就是 $$(-1.7 + 1.8)^2 = 0.01$$。
3. **往回走一步（采样）。** 从 $$t = 0.5$$ 走到 $$t = 0.4$$，Euler 法：$$x_{0.4} = x_{0.5} + (0.4 - 0.5)\times\hat v = -0.3 + 0.17 = -0.13$$。
4. **一步走到底。** 如果直接从 $$t = 0.5$$ 走到 $$t = 0$$：$$\hat x_0 = -0.3 + 0.5 \times 1.7 = 0.55$$，离真实的 0.6 不远。路径是直线时，速度估得准，一步就能走到终点。

## 6. 和 DDPM、DDIM 的关系

### 6.1 同一个家族

[第 4.4 节](#44-常见的路径选择)的表格说明：DDPM 的前向过程 $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ 也是一条高斯路径，只是 $$a_t, s_t$$ 不同。**扩散模型和 Flow Matching 用的是同一类条件路径，区别只在三处**：

1. 路径系数 $$a_t, s_t$$（噪声调度）；
2. 网络预测什么（$$\epsilon$$、$$x_0$$ 还是速度）；
3. 损失在不同 $$t$$ 上的权重。

下面逐一说明这三者都可以互相换算 [[5]](#ref-5)。

### 6.2 预测目标可以互相换算

在直线路径上，$$x_t = (1-t)x_0 + t\epsilon$$、$$u = \epsilon - x_0$$，这是关于 $$(x_0, \epsilon)$$ 的两个线性方程，解出来：

$$
\hat x_0 = x_t - t\,\hat v,\qquad \hat\epsilon = x_t + (1-t)\,\hat v
\tag{8}
$$

验证：$$x_t - t(\epsilon - x_0) = (1-t)x_0 + t\epsilon - t\epsilon + tx_0 = x_0$$。所以一个预测速度的网络，同时也就给出了 $$\hat x_0$$ 和 $$\hat\epsilon$$，[DDPM 篇第 11 节](/deep-learning/ddpm-from-scratch/#11-网络到底该预测什么εx-还是-v)里 $$\hat\epsilon$$ 和 $$\hat x_0$$ 之间的换算在这里同样成立（v-prediction 的 $$v$$ 是另一个量，见下文）。

**和 DDPM 篇 v-prediction 的关系。** 方差保持（VP）路径 $$x^{\text{VP}} = a\,x_0 + s\,\epsilon$$ 满足 $$a^2 + s^2 = 1$$，可以写成 $$a = \cos\phi$$、$$s = \sin\phi$$。v-prediction 的目标 $$v^{\text{VP}} = a\epsilon - s x_0 = dx^{\text{VP}}/d\phi$$ 是 VP 路径自身对角度的导数。如果把 VP 路径按某个调度 $$\phi(t)$$ 看成时间的函数，它对时间的导数 $$(d\phi/dt)\,v^{\text{VP}}$$ 和 $$v^{\text{VP}}$$ 方向相同、只差倍数；但这是 VP 路径的速度，不是直线路径的速度 $$\epsilon - x_0$$。

两条路径之间的关系是**缩放加时间重参数化**。把 $$x^{\text{VP}}$$ 除以 $$a + s$$：

$$
\frac{x^{\text{VP}}}{a+s} = \frac{a}{a+s}\,x_0 + \frac{s}{a+s}\,\epsilon = x_t,\qquad t = \frac{s}{a+s} = \frac{\sin\phi}{\cos\phi + \sin\phi}
$$

也就是说，同一对 $$(x_0, \epsilon)$$ 在 VP 路径角度 $$\phi$$ 处的点，缩小 $$a + s$$ 倍后正好是直线路径在时刻 $$t$$ 的点；反过来，给定直线路径的 $$t$$，$$a = (1-t)\,c$$、$$s = t\,c$$，$$c = 1/\sqrt{(1-t)^2 + t^2}$$。速度之间的换算由 $$\epsilon = a\,v^{\text{VP}} + s\,x^{\text{VP}}$$、$$x_0 = a\,x^{\text{VP}} - s\,v^{\text{VP}}$$ 两式相减得到：

$$
\begin{aligned}
u = \epsilon - x_0
&= \big(a\,v^{\text{VP}} + s\,x^{\text{VP}}\big) - \big(a\,x^{\text{VP}} - s\,v^{\text{VP}}\big) \\
&= (a + s)\,v^{\text{VP}} + (s - a)\,x^{\text{VP}}.
\end{aligned}
$$

多出的 $$(s-a)\,x^{\text{VP}}$$ 项和当前位置有关，只在 $$a = s$$（$$\phi = \pi/4$$，$$t = 1/2$$）时为 0，所以两种“速度”一般方向不同。要用一个 v-prediction 网络当直线路径的速度网络：在直线路径的 $$(x_t, t)$$ 处算出 $$a, s$$，把 $$x^{\text{VP}} = (a+s)\,x_t$$ 和对应的时间输入网络得到 $$v^{\text{VP}}$$，再代入上式。

### 6.3 损失权重可以互相换算

由式 (8)，预测误差之间的关系是

$$
\hat\epsilon - \epsilon = (1-t)(\hat v - u),\qquad \hat x_0 - x_0 = -t\,(\hat v - u)
$$

所以

$$
\lVert \hat v - u\rVert^2 = \frac{1}{(1-t)^2}\,\lVert\hat\epsilon - \epsilon\rVert^2 = \frac{1}{t^2}\,\lVert\hat x_0 - x_0\rVert^2
\tag{9}
$$

也就是说，**Flow Matching 的速度损失，等价于“预测噪声的 DDPM 损失乘以权重 $$1/(1-t)^2$$”**。这个权重在 $$t \to 1$$（高噪声端）时变大，相当于让模型更重视高噪声端，而原始 DDPM 的 $$\epsilon$$ 损失在高噪声端的权重偏小。SD3 论文 [[3]](#ref-3) 就是在这个统一视角下比较了十几种“路径 × 预测目标 × 权重”的组合（[第 9 节](#9-sd3-和-flux-里的-flow-matching)）。

### 6.4 线性路径上，Euler 一步就是 DDIM 一步

DDIM（$$\eta = 0$$）的一步是：用网络估计 $$\hat x_0$$、$$\hat\epsilon$$，保持它们不变，把时间从 $$t$$ 换到更早的 $$t' < t$$（DDIM 篇记作 $$s$$，这里为了不和噪声系数 $$s_t$$ 混淆改写成 $$t'$$），重新组合：

$$
x_{t'}^{\text{DDIM}} = a_{t'}\,\hat x_0 + s_{t'}\,\hat\epsilon
$$

在直线路径上 $$a_{t'} = 1 - t'$$、$$s_{t'} = t'$$；Euler 法的一步是 $$x_{t'} = x_t + (t' - t)\,\hat v$$。代入式 (8)：

$$
\begin{aligned}
(1-t')\,\hat x_0 + t'\,\hat\epsilon
&= (1-t')(x_t - t\hat v) + t'(x_t + (1-t)\hat v) \\
&= \big((1-t') + t'\big)x_t + \big(-t(1-t') + t'(1-t)\big)\hat v \\
&= x_t + (t' - t)\,\hat v.
\end{aligned}
$$

**两者完全相同。** 原因很直接：DDIM 的一步是“沿着由当前 $$\hat x_0$$、$$\hat\epsilon$$ 确定的那条条件路径走到 $$t'$$”；直线路径上的条件路径就是一条直线，沿直线走等于用当前速度乘以步长。[第 8 节](#8-实验fashionmnist)的代码在训练好的网络上数值验证了这一点（最大误差 $$10^{-7}$$ 量级，即浮点误差）。

因此，在 SD3 这样的模型上，“Euler 采样器”和“DDIM 采样器”是同一个东西；[DDIM 篇第 4.2 节](/deep-learning/ddim/#42-确定性-ddim-是一个-ode-的-euler-法)“DDIM 是在 $$(\bar x, \lambda)$$ 坐标下做 Euler”的结论，到了直线路径上就变成了“直接在 $$(x, t)$$ 坐标下做 Euler”。

### 6.5 对照表

| | DDPM / DDIM（本系列前两篇） | Flow Matching / Rectified Flow |
|---|---|---|
| 时间 | 离散 $$t \in \{1, \dots, T\}$$ | 连续 $$t \in [0, 1]$$ |
| 路径 | $$\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$（圆弧） | $$(1-t)x_0 + t\epsilon$$（直线） |
| 网络预测 | 噪声 $$\epsilon$$ | 速度 $$\epsilon - x_0$$ |
| 损失 | $$\lVert\hat\epsilon - \epsilon\rVert^2$$ | $$\lVert\hat v - u\rVert^2 = \lVert\hat\epsilon-\epsilon\rVert^2/(1-t)^2$$ |
| 起点（$$t = T$$ 或 $$t = 1$$）是否纯噪声 | 不是（$$\bar\alpha_T > 0$$，有残留信号） | 是（$$a_1 = 0$$） |
| 采样 | DDPM（SDE）或 DDIM（ODE） | ODE：Euler、Heun 等 |
| 少步采样 | DDIM 约 20–50 步 | Euler 约 20–50 步；Reflow 或蒸馏后 1–4 步 |

“起点是否纯噪声”这一行值得注意：DDPM 篇里 $$T = 300$$ 时 $$\sqrt{\bar\alpha_T} \approx 0.22$$，最后一步仍有残留信号，训练和采样的起点不一致；直线路径在 $$t = 1$$ 时 $$a_1 = 0$$，严格是纯噪声，没有这个问题。

## 7. 实现

### 7.1 最小版本：一维高斯


数据是一维高斯 $$\mathcal{N}(2, 0.5^2)$$ 时，边缘速度场（[第 4.2 节](#42-边缘速度场条件速度的条件期望)）可以精确写出来。下面直接用它把标准高斯搬运成数据分布，不训练任何网络：

```python
import torch

mu, sigma = 2.0, 0.5                     # 数据分布 p_data = N(2, 0.5²)

def u(x, t):
    """边缘速度场 u_t(x) = E[ε − x0 | x_t = x]，x_t = (1−t) x0 + t ε。一维高斯可以精确算出。"""
    var = (1 - t) ** 2 * sigma ** 2 + t ** 2          # Var(x_t)
    cov = t - (1 - t) * sigma ** 2                    # Cov(ε − x0, x_t)
    return -mu + cov / var * (x - (1 - t) * mu)

x = torch.randn(100_000)                 # t = 1：标准高斯噪声
N = 50
for i in range(N):                       # Euler 法，从 t = 1 走到 t = 0
    t = 1 - i / N
    x = x + (-1 / N) * u(x, t)           # x_{t−Δt} = x_t − Δt · u_t(x_t)
print(x.mean(), x.std())                 # 约 2.00、0.48：噪声被搬成了数据分布
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 5–9 行**：当 $$x_0 \sim \mathcal{N}(\mu, \sigma^2)$$、$$\epsilon \sim \mathcal{N}(0, 1)$$ 独立时，$$x_t = (1-t)x_0 + t\epsilon$$ 与 $$u = \epsilon - x_0$$ 是二元联合高斯（矩的计算见[数学基础第 4.2 节](/deep-learning/math-foundation/#42-方差和协方差)），因此条件期望有精确闭式（见[数学基础第 5.7 节](/deep-learning/math-foundation/#57-联合高斯的条件分布)的例二） $$\mathbb{E}[u \mid x_t = x] = \mathbb{E}[u] + \frac{\operatorname{Cov}(u, x_t)}{\operatorname{Var}(x_t)}(x - \mathbb{E}[x_t])$$，其中 $$\mathbb{E}[u] = -\mu$$、$$\mathbb{E}[x_t] = (1-t)\mu$$。
- **第 11–16 行**：从 $$t=1$$ 的标准高斯出发，用步长 $$\Delta t = -1/N$$ 倒推回 $$t=0$$，10 万个样本的均值和标准差精准收敛到目标分布 $$\mathcal{N}(2, 0.5^2)$$。

</details>

标准差是 0.48 而不是 0.5，差的部分是 Euler 法的离散误差：$$N = 200$$ 时变成 0.496。真实问题里 $$u_t$$ 写不出来，要用神经网络 $$v_\theta$$ 去拟合，这就是 Flow Matching。


### 7.2 训练

把式 (7) 直接写成代码。网络沿用 DDPM 篇的类别条件 Tiny U-Net（见[神经网络基础第 4.4.2 节](/deep-learning/nn-basics/#442-u-net)），只把时间输入从整数步换成 $$[0, 1]$$ 里的小数：

```python
import torch
import torch.nn.functional as F

TIME_SCALE = 1000.0      # 正弦时间编码是为整数步 0..T-1 设计的，t ∈ [0,1] 先放大到同一量级


class FlowUNet(ClassConditionedTinyUNet):              # DDPM 篇第 10 节的类别条件 U-Net
    """v_θ(x_t, t, y)：t 是 [0,1] 里的连续时间，输出和 x_t 同形状的速度。"""
    def forward(self, x_t, t, labels=None):
        return super().forward(x_t, t * TIME_SCALE, labels)


def fm_loss(model, x0, labels, p_drop=0.1):
    """条件 Flow Matching 损失（直线路径），式 (7)。x0: [B,C,H,W]，已归一化到 [-1,1]。"""
    B = x0.shape[0]
    eps = torch.randn_like(x0)                         # ε ~ N(0, I)
    t = torch.rand(B, device=x0.device)                # t ~ U(0, 1)，每张图一个
    tt = t.view(B, 1, 1, 1)                            # [B] -> [B,1,1,1]，便于广播
    x_t = (1 - tt) * x0 + tt * eps                     # x_t = (1−t) x0 + t ε，式 (6)
    u = eps - x0                                       # 目标速度 u = ε − x0
    drop = torch.rand(B, device=x0.device) < p_drop    # CFG：10% 的样本丢掉类别
    labels = torch.where(drop, torch.full_like(labels, model.null_class_id), labels)
    return F.mse_loss(model(x_t, t, labels), u)        # ‖v_θ(x_t, t, y) − u‖²
```

和 DDPM 的训练循环相比，变化只有三处：时间是连续的；$$x_t$$ 用直线插值，没有噪声调度表（见[DDPM 篇第 4 节](/deep-learning/ddpm-from-scratch/#4-噪声调度noise-schedule)）；目标从 `noise` 换成 `eps - x0`。

时间 $$t$$ 也可以不均匀采样。SD3 用 logit-normal 分布（[第 9.1 节](#91-logit-normal-时间采样)），代码只差一行：

```python
def sample_t(B, mode="uniform", m=0.0, s=1.0):
    if mode == "uniform":
        return torch.rand(B)                           # t ~ U(0, 1)
    if mode == "logit_normal":
        return torch.sigmoid(m + s * torch.randn(B))   # t = sigmoid(n)，n ~ N(m, s²)
    raise ValueError(mode)
```

### 7.3 采样：Euler、Heun 和 CFG

生成就是从 $$t = 1$$ 到 $$t = 0$$ 解 ODE $$dx/dt = v_\theta(x, t)$$。把 $$[0, 1]$$ 分成 $$N$$ 段，时间点 $$1 = t_0 > t_1 > \dots > t_N = 0$$，步长 $$\Delta = t_{i+1} - t_i < 0$$：

- **Euler（一阶）**：$$x_{t_{i+1}} = x_{t_i} + \Delta\, v_\theta(x_{t_i}, t_i)$$。每步调用一次网络。
- **Heun（二阶）**：先用 Euler 预测一个点 $$\tilde x = x_{t_i} + \Delta\, v_\theta(x_{t_i}, t_i)$$，再用起点和预测点两处速度的平均走一步：$$x_{t_{i+1}} = x_{t_i} + \tfrac{\Delta}{2}\big(v_\theta(x_{t_i}, t_i) + v_\theta(\tilde x, t_{i+1})\big)$$。每步调用两次网络，误差随步长平方下降。最后一步走到 $$t = 0$$ 时通常退回 Euler，因为 $$t = 0$$ 附近网络不太可靠。

Classifier-free guidance 直接作用在速度上：

$$
\tilde v = v_\theta(x, t, \varnothing) + w\,\big(v_\theta(x, t, y) - v_\theta(x, t, \varnothing)\big)
$$

由式 (8)，$$\hat\epsilon$$ 是 $$\hat v$$ 的仿射函数，两路共享同一个 $$x_t$$，所以对速度做 CFG 和对噪声做 CFG 是等价的，$$w$$ 的含义和 [DDPM 篇第 10.2 节](/deep-learning/ddpm-from-scratch/#102-classifier-free-guidancecfg)相同。

```python
@torch.no_grad()
def velocity(model, x, t, labels, w):
    """CFG 后的速度：v = v_uncond + w (v_cond − v_uncond)。两路拼成一个 2B 的 batch 一次算完。"""
    B = x.shape[0]
    tb = torch.full((B,), float(t), device=x.device)
    null = torch.full_like(labels, model.null_class_id)
    v = model(torch.cat([x, x]), torch.cat([tb, tb]), torch.cat([labels, null]))
    v_c, v_u = v.chunk(2)
    return v_u + w * (v_c - v_u)


@torch.no_grad()
def sample(model, eps, labels, num_steps, w=3.0, solver="euler"):
    """从 t=1（x = ε）积分到 t=0。eps: [B,C,H,W]，labels: [B]。"""
    x = eps.clone()
    ts = torch.linspace(1.0, 0.0, num_steps + 1)       # t_0 = 1 > t_1 > ... > t_N = 0
    for i in range(num_steps):
        t, t_next = ts[i], ts[i + 1]
        dt = t_next - t                                # Δ < 0
        v = velocity(model, x, t, labels, w)
        if solver == "euler" or t_next == 0:           # Heun 的最后一步退回 Euler
            x = x + dt * v                             # Euler：x ← x + Δ·v
        else:
            x_pred = x + dt * v                        # Heun：先预测
            v_next = velocity(model, x_pred, t_next, labels, w)
            x = x + dt * 0.5 * (v + v_next)            # 再用两端速度的平均
    return x                                           # 约在 [-1, 1]，显示前 (x+1)/2
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–10 行（`velocity`）**：把有条件分支 `labels` 与空类别分支 `null` 在 batch 维拼成 `2B` 一次前向，再 `chunk(2)` 拆分并按 CFG 权重 $$w$$ 外推。
- **第 16–20 行**：`torch.linspace(1.0, 0.0, num_steps + 1)` 生成递减的时间网格，每步步长 `dt = t_next - t < 0`，因此 Euler 更新 `x + dt * v` 自动沿速度反方向从噪声走向数据。
- **第 21–26 行**：Heun 先用 Euler 走一步试探到 `x_pred`，在该点再算一次速度 `v_next` 并取两端平均；最后一步 `t_next == 0` 处直接退回 Euler，避免在 $$t=0$$ 边界处调用网络。

</details>

### 7.4 训练和采样的完整流程

| 步骤 | 训练（每个 batch） | 采样 |
|---|---|---|
| 1 | 取数据 $$x_0$$，抽 $$\epsilon \sim \mathcal{N}(0, I)$$、$$t \sim U(0,1)$$ | 抽 $$x \sim \mathcal{N}(0, I)$$，$$t = 1$$ |
| 2 | $$x_t = (1-t)x_0 + t\epsilon$$ | 选时间点 $$1 = t_0 > \dots > t_N = 0$$ |
| 3 | 以概率 0.1 把类别换成空类别 | 每步算有条件、无条件两路速度，做 CFG |
| 4 | 损失 $$\lVert v_\theta(x_t, t, y) - (\epsilon - x_0)\rVert^2$$ | Euler：$$x \leftarrow x + (t_{i+1} - t_i)\,\tilde v$$ |
| 5 | 反向传播，更新 $$\theta$$，更新 EMA | 走到 $$t = 0$$，输出 $$x$$ |

> **易错点**
>
> 1. **时间方向和符号。** 本文 $$t = 1$$ 是噪声，采样时 $$t$$ 递减，步长 $$\Delta$$ 是负数，更新是 $$x + \Delta\cdot v$$。照着 Flow Matching 原论文（$$t = 1$$ 是数据）写代码时，速度目标是 $$x_{\text{data}} - x_{\text{noise}}$$，采样时 $$t$$ 递增。两种约定混用，会得到方向完全相反的速度，模型能训练，但采样结果是噪声。加载别人的权重前要先确认约定。
> 2. **目标是 $$\epsilon - x_0$$，不是 $$\epsilon$$。** 从 DDPM 改代码时最容易漏改这一处。
> 3. **$$t$$ 要广播到图像的形状。** `t` 是 `[B]`，插值前要 `view(B, 1, 1, 1)`；直接写 `(1 - t) * x0` 会报错，或者在 B 恰好等于某个维度时静默地广播错。
> 4. **时间编码的尺度。** 正弦编码的频率是为 0 到几百的整数设计的；直接输入 $$[0, 1]$$ 的 $$t$$，大部分频率几乎不变，网络很难分辨不同时刻。乘以 1000（或者改编码的频率范围）后再输入。
> 5. **端点处的数值问题。** 用式 (8) 由 $$\hat v$$ 反推 $$\hat x_0$$ 时没有除法，不会像 DDPM 那样在高噪声端放大误差；但如果自己写的换算里出现 $$1/t$$ 或 $$1/(1-t)$$（例如由 $$\hat\epsilon$$ 反推速度），在端点附近要截断 $$t$$，如限制在 $$[10^{-5}, 1 - 10^{-5}]$$。
> 6. **CFG 时两路共用同一个 $$t$$ 和 $$x$$。** 把有条件和无条件拼成一个 2B 的 batch 时，时间和输入都要复制两份，标签一半是真实类别、一半是空类别。

### 7.5 代码检查

下面的检查不需要训练好的模型，可以在改动代码后快速确认公式没有写错：

```python
import torch

x0, eps = torch.randn(4, 1, 28, 28), torch.randn(4, 1, 28, 28)
t = torch.rand(4).view(4, 1, 1, 1)
x_t = (1 - t) * x0 + t * eps
u = eps - x0

# 1. 端点：t=0 是数据，t=1 是噪声
assert torch.allclose((1 - 0) * x0 + 0 * eps, x0) and torch.allclose(0 * x0 + 1 * eps, eps)

# 2. 速度和 x_t 关于 t 的数值导数一致
h = 1e-3
x_th = (1 - (t + h)) * x0 + (t + h) * eps
assert torch.allclose((x_th - x_t) / h, u, atol=1e-3)

# 3. 式 (8)：由真实速度精确还原 x0 和 ε
assert torch.allclose(x_t - t * u, x0, atol=1e-5)
assert torch.allclose(x_t + (1 - t) * u, eps, atol=1e-5)

# 4. 速度完美时，Euler 一步从 t=1 走到 t=0 就精确还原 x0（路径是直线）
assert torch.allclose(eps + (0 - 1) * u, x0, atol=1e-5)

# 5. 式 (9)：速度误差和噪声误差的换算
dv = torch.randn_like(u)
eps_hat = x_t + (1 - t) * (u + dv)
assert torch.allclose(eps_hat - eps, (1 - t) * dv, atol=1e-5)

# 6. 第 6.4 节：任意速度下，Euler 一步等于 DDIM 一步
v_hat, t_prev = torch.randn_like(u), 0.3
t1 = torch.full_like(t, 0.8); x1 = (1 - t1) * x0 + t1 * eps
euler = x1 + (t_prev - t1) * v_hat
ddim = (1 - t_prev) * (x1 - t1 * v_hat) + t_prev * (x1 + (1 - t1) * v_hat)
assert torch.allclose(euler, ddim, atol=1e-5)

# 7. 第 6.2 节：直线路径速度和 v-prediction 目标的换算
c = 1 / torch.sqrt((1 - t) ** 2 + t ** 2)
a, s = (1 - t) * c, t * c                              # 对应的 VP 系数，a² + s² = 1
x_vp, v_vp = a * x0 + s * eps, a * eps - s * x0
assert torch.allclose(x_vp, (a + s) * x_t, atol=1e-5)
assert torch.allclose(u, (a + s) * v_vp + (s - a) * x_vp, atol=1e-4)
print("all checks passed")
```

## 8. 实验：FashionMNIST

网络与 DDPM 篇相同（类别条件 Tiny U-Net，`base_channels = 48`，46 万参数），用[第 7.2 节](#72-训练)的损失训练 2500 步（batch 128，Adam，峰值学习率 $$10^{-3}$$，EMA 0.999），在 4 核 CPU 上约 19 分钟。训练设置和 [DDPM 篇第 7.3 节](/deep-learning/ddpm-from-scratch/#73-结果)的实验不同（那里是 AdamW、不用 EMA、4000 步），所以下面和 DDPM 模型的比较只是定性的。下面所有采样都用 EMA（见[神经网络基础第 3.2.3 节](/deep-learning/nn-basics/#323-ema参数的滑动平均)）权重、CFG $$w = 3$$。

![Flow Matching 训练损失](/deep-learning/assets/flow-matching/fmnist_curve.png)

损失在前 500 步降到 0.3 以下，之后缓慢降到约 0.25 就几乎不动。如[第 4.3 节](#43-条件-flow-matching-损失)所说，这是条件速度的方差决定的下限，不代表模型停止进步。

### 8.1 步数

每行一个类别（裤子、运动鞋、包、短靴、连衣裙、套头衫），同一行从同一个 $$\epsilon$$ 出发，只改 Euler 的步数：

![FashionMNIST：不同 Euler 步数](/deep-learning/assets/flow-matching/fmnist_steps.png)

- **1 步**：一步从 $$t = 1$$ 走到 $$t = 0$$，得到的是 $$\hat x_0 = \epsilon - \hat v$$，也就是网络在纯噪声上对 $$x_0$$ 的平均猜测：轮廓和类别对，但模糊，和二维实验的 1 步、DDIM 篇的 1 步是同一个现象。
- **2 步**已经能看出具体形状，**5 步**基本成形，**10 步以后**和 50 步几乎看不出区别。同一行的图形状一致，说明它们是同一条 ODE 轨迹在不同精度下的近似。
- 这个模型没有做 Reflow，少步的表现和 DDIM 篇里 DDPM 模型用 DDIM 采样时相近（两边的训练设置不同，只能定性比较），符合[第 6.4 节](#64-线性路径上euler-一步就是-ddim-一步)的结论：在线性路径上 Euler 就是 DDIM。

在这个训练好的网络上，取 $$t = 0.7$$、$$t' = 0.4$$，分别用 Euler 一步和“先由式 (8) 换算 $$\hat x_0, \hat\epsilon$$ 再做 DDIM 一步”，两者最大差值为 $$3.6 \times 10^{-7}$$，即 float32 的舍入误差。

### 8.2 采样器的阶数

用 64 个不同的 $$\epsilon$$，以 200 步 Heun 的结果为参照，比较 Euler 和 Heun 在相同网络调用次数下的误差：

![Euler 与 Heun 的收敛](/deep-learning/assets/flow-matching/fmnist_solvers.png)

- 网络调用次数很少（3、5 次）时，Heun 只能走 2、3 步，和 Euler 差不多，没有优势。
- 调用次数到 10 次以上，Heun 明显更准：约 20 次调用时，Euler 的误差是 $$1.7 \times 10^{-3}$$，Heun 是 $$5.0 \times 10^{-4}$$，约小 3.4 倍。
- Euler 在双对数坐标下的斜率约为 $$-2$$（10 次到 50 次调用，平方误差从 $$5.3 \times 10^{-3}$$ 降到 $$3.0 \times 10^{-4}$$），和 [DDIM 篇第 7.2 节](/deep-learning/ddim/#72-收敛速度)一样，是一阶方法的特征。Heun 的斜率更陡，但小于理论上的 $$-4$$，因为参照本身也只是 200 步的近似解，而且 CFG 让速度场不那么平滑。

实际的大模型里两种都常用：SD3 默认 Euler，EDM 风格的采样器用 Heun。轨迹越弯，高阶方法的优势越大；轨迹越直（例如 Reflow 之后），Euler 就越够用。

## 9. SD3 和 FLUX 里的 Flow Matching

SD3 [[3]](#ref-3) 在同一个网络结构上系统比较了多种“路径 × 预测目标 × 时间采样”的组合（[第 6 节](#6-和-ddpmddim-的关系)的统一视角），最后选择 Rectified Flow 加 logit-normal 时间采样。下面是它在[第 7 节](#7-实现)基础上的主要改动。

### 9.1 logit-normal 时间采样

均匀采样 $$t$$ 时，每个时刻得到的训练量相同。但 $$t$$ 接近 0 或 1 时任务相对简单：接近 0 时 $$x_t \approx x_0$$，图像已经确定，只剩下去掉一点点噪声；接近 1 时 $$x_t \approx \epsilon$$，输入里几乎没有图像信息，最优速度就是 $$\epsilon - \mathbb{E}[x_0]$$，网络能学到的东西很少。决定图像结构的是中间段。SD3 让 $$t$$ 服从 logit-normal 分布：

$$
t = \operatorname{sigmoid}(n),\quad n \sim \mathcal{N}(m, s^2),\qquad
\pi(t) = \frac{1}{s\sqrt{2\pi}}\,\frac{1}{t(1-t)}\exp\!\Big(-\frac{(\operatorname{logit}(t) - m)^2}{2s^2}\Big)
$$

其中 $$\operatorname{logit}(t) = \log\frac{t}{1-t}$$ 是 $$\operatorname{sigmoid}$$ 的反函数；密度前面多出的因子 $$\frac{1}{t(1-t)} = \frac{d}{dt}\operatorname{logit}(t)$$ 正来自概率密度的[变量替换公式](/deep-learning/math-foundation/#6-变量替换与-jacobian)（Jacobian）。$$m = 0, s = 1$$ 时密度在 $$t = 0.5$$ 附近最高，两端趋于 0。论文的消融实验中，这个设置（记作 rf/lognorm(0.00, 1.00)）在不同采样步数下综合表现最好。代码就是[第 7.2 节](#72-训练) `sample_t` 的 `logit_normal` 分支。

由式 (9)，对 $$t$$ 做非均匀采样等价于给损失乘一个随 $$t$$ 变化的权重，所以它和[第 6.3 节](#63-损失权重可以互相换算)“不同预测目标对应不同权重”是同一类调整。

### 9.2 分辨率相关的时间偏移

同样的 $$t$$，对高分辨率图像来说“噪声不够多”：图像越大，相邻像素越相关，同样强度的独立噪声更容易被平均掉，粗略的结构在较大的 $$t$$ 时仍然可见。SD3 的做法是把时间往高噪声端推 [[3]](#ref-3)：

$$
t' = \frac{\alpha\, t}{1 + (\alpha - 1)\, t},\qquad \alpha = \sqrt{\frac{m}{n}}
$$

其中 $$n$$ 是基准分辨率的像素数，$$m$$ 是目标分辨率的像素数。$$\alpha = 1$$ 时不变；$$\alpha > 1$$ 时，$$t' \ge t$$，每个时刻的噪声更多，并且 $$t' = 0, 1$$ 两个端点不变。SD3 在 1024×1024 上用 $$\alpha = 3$$，训练和采样都做这个偏移。

```python
def shift_t(t, alpha=3.0):
    """t' = α t / (1 + (α−1) t)。α > 1 把时间往高噪声端推。"""
    return alpha * t / (1 + (alpha - 1) * t)

ts = shift_t(torch.linspace(1.0, 0.0, num_steps + 1))  # 采样用的时间点也要偏移
```

FLUX 用的是同一个函数，写法是 $$t' = e^{\mu}/(e^{\mu} + (1/t - 1))$$，即 $$\alpha = e^{\mu}$$，并让 $$\mu$$ 随图像 token 数线性增大：分辨率越高，偏移越多。

### 9.3 其他

- **主干网络。** SD3 和 FLUX 都把 U-Net 换成了 Transformer（MM-DiT，见[DiT 篇第 9 节](/deep-learning/dit/#9-后续发展)，见[Transformer 篇第 3.1 节](/deep-learning/transformer-study/#31-transformer-流程图)），文本 token 和图像 token 在同一个注意力里交互。Flow Matching 只决定训练目标和采样方式，和网络结构无关；本文的 Tiny U-Net 换成任意“输入 $$x_t, t$$、输出同形状速度”的网络都可以。
- **latent 空间。** 和 [LDM](/deep-learning/latent-diffusion/) 一样，$$x_0$$ 是自编码器（见[神经网络基础第 4.4.1 节](/deep-learning/nn-basics/#441-autoencoder)）的 latent，不是像素。SD3 的 latent 有 16 个通道（SD 1.5 是 4 个）。
- **采样步数。** SD3 默认用 28 步 Euler；在线性路径上这就是 28 步 DDIM（[第 6.4 节](#64-线性路径上euler-一步就是-ddim-一步)）。
- **引导蒸馏。** FLUX.1-dev 把 CFG 的 $$w$$ 当成一个输入（类似时间 $$t$$）蒸馏进网络，每步只需调用一次网络，不再需要两路；FLUX.1-schnell 进一步蒸馏到 1–4 步。

## 10. 总结

扩散模型和 Flow Matching 都在数据和噪声之间指定一族高斯路径 $$x_t = a_t x_0 + s_t\epsilon$$，再训练网络去逼近“沿路径往回走”所需的量。各种做法的差别可以归到下面几项：

| | DDPM / DDIM | Flow Matching（直线路径，Rectified Flow） | Reflow 之后 |
|---|---|---|---|
| 路径 | 方差保持，圆弧 | $$(1-t)x_0 + t\epsilon$$，直线 | 同左，但配对由 ODE 给出 |
| 网络预测 | $$\epsilon$$（或 $$x_0$$、v-prediction） | 速度 $$\epsilon - x_0$$ | 速度 |
| 损失和 $$\epsilon$$ 损失的关系 | 本身就是 $$\epsilon$$ 损失 | $$\epsilon$$ 损失乘 $$1/(1-t)^2$$（式 9） | 同左 |
| 采样 | DDPM（随机）或 DDIM（ODE） | Euler / Heun 解 ODE；Euler 一步等于 DDIM 一步 | Euler，1–4 步即可 |
| 生成轨迹 | 弯曲 | 仍然弯曲（边缘速度是平均） | 几乎是直线 |
| 少步表现 | 20–50 步 | 20–50 步（二维实验 1 步落在均值上） | 1 步已覆盖全部模式，多步质量略降 |

三条主线：

1. **训练为什么可行。** 边缘速度场等于条件速度的条件期望（式 4），所以对条件速度做 MSE 回归（式 5）和对边缘速度回归梯度相同；代价是损失有一个降不下去的下限。
2. **和扩散模型的关系。** 预测目标通过式 (8) 互相换算，损失权重通过式 (9) 互相换算；直线路径的速度和 v-prediction 的目标方向不同，但两条路径只差一个缩放和时间重参数化（[第 6.2 节](#62-预测目标可以互相换算)）。
3. **少步生成靠拉直轨迹。** 直线条件路径本身不保证生成轨迹是直的；Reflow 换成不交叉的配对把轨迹拉直，再接蒸馏才能一步生成。SD3 / FLUX 在这个框架上再加 logit-normal 时间采样和分辨率相关的时间偏移。

## 11. 自检

1. 本文的时间方向和 Flow Matching 原论文有什么不同？照着原论文写代码时要改哪几处？
2. 为什么用条件速度 $$\epsilon - x_0$$ 做回归，能学到边缘速度场 $$u_t(x)$$？
3. CFM 损失训练到最后停在 0.25 左右不再下降，说明模型没训好吗？
4. 条件路径都是直线，为什么训练好的 Rectified Flow 生成轨迹是弯的？
5. 1-RF 用 1 步 Euler 采样时，所有点为什么落在原点附近？
6. Reflow 的三个步骤是什么？为什么配对必须用确定性 ODE 生成，并且训练时不能重新抽噪声？
7. 网络预测了速度 $$\hat v$$，怎样得到 $$\hat x_0$$ 和 $$\hat\epsilon$$？
8. 直线路径的速度 $$\epsilon - x_0$$ 和 DDPM 篇 v-prediction 的目标 $$a_t\epsilon - s_t x_0$$ 是同一个量吗？怎样换算？
9. 为什么在直线路径上 Euler 一步就是 DDIM 一步？
10. 把 Flow Matching 的速度损失写成 $$\epsilon$$ 损失，权重是多少？它更重视哪一端？
11. SD3 为什么用 logit-normal 采样 $$t$$？为什么高分辨率要把时间往高噪声端偏移？
12. 时间 $$t \in [0, 1]$$ 直接送进 DDPM 的正弦时间编码会有什么问题？

<details markdown="1">
<summary>参考答案</summary>

1. 本文 $$t = 0$$ 是数据、$$t = 1$$ 是噪声，原论文相反。按原论文写时，速度目标是 $$x_{\text{data}} - x_{\text{noise}}$$（和本文差一个负号），采样时 $$t$$ 从 0 递增到 1；时间要换成 $$1 - t$$。
2. 网络在 $$x_t$$ 处看不到 $$x_0$$、$$\epsilon$$，MSE 的最优解是目标的条件期望 $$\mathbb{E}[\epsilon - x_0 \mid x_t]$$，这正是边缘速度场（式 4）。CFM 损失和 FM 损失只差一个与 $$\theta$$ 无关的常数，梯度相同。
3. 不说明。同一个 $$x_t$$ 对应许多不同的条件速度，网络只能输出它们的平均，剩下的方差就是损失的下限；损失的绝对值不能直接反映生成质量。
4. 训练时 $$x_0$$ 和 $$\epsilon$$ 随机配对，直线大量交叉；在交叉点网络学到的是多个方向的平均。顺着平均速度走出的轨迹不交叉，但会弯曲：先朝数据均值走，接近终点才分向各个模式。
5. $$t = 1$$ 时 $$x_1 = \epsilon$$ 与 $$x_0$$ 独立，最优速度是 $$\epsilon - \mathbb{E}[x_0]$$；走一整步得到 $$\epsilon - (\epsilon - \mathbb{E}[x_0]) = \mathbb{E}[x_0]$$，而 8 个高斯的均值是原点。
6. 训练 1-RF；抽噪声 $$\epsilon$$，用 1-RF 的 ODE 得到 $$\hat x_0$$；在固定的 $$(\hat x_0, \epsilon)$$ 配对上用同样的损失训练 2-RF。随机采样器给出的 $$\hat x_0$$ 和 $$\epsilon$$ 没有确定的对应关系；训练时重新抽噪声又退回了独立配对，直线照样交叉。
7. 由 $$x_t = (1-t)x_0 + t\epsilon$$ 和 $$\hat v = \hat\epsilon - \hat x_0$$ 解出 $$\hat x_0 = x_t - t\hat v$$、$$\hat\epsilon = x_t + (1-t)\hat v$$（式 8）。
8. 不是，方向一般也不同。VP 路径的点除以 $$a + s$$ 就是直线路径在 $$t = s/(a+s)$$ 处的点；速度满足 $$\epsilon - x_0 = (a+s)\,v^{\text{VP}} + (s-a)\,x^{\text{VP}}$$，多出的一项和当前位置有关，只在 $$a = s$$ 时为 0。
9. DDIM 一步保持 $$\hat x_0$$、$$\hat\epsilon$$ 不变，沿它们确定的条件路径走到 $$t'$$；直线路径上这条条件路径是直线，沿直线走就是当前速度乘步长。代入式 (8) 可以直接验证两者相等。
10. $$\lVert\hat v - u\rVert^2 = \lVert\hat\epsilon - \epsilon\rVert^2/(1-t)^2$$，权重 $$1/(1-t)^2$$ 在 $$t \to 1$$ 时变大，更重视高噪声端。
11. $$t$$ 接近 0 或 1 时任务简单、可学的东西少，决定图像结构的是中间段，logit-normal 把训练量集中到中间。高分辨率图像相邻像素相关性强，同样的噪声更容易被平均掉，粗结构在较大的 $$t$$ 仍然可见，所以用 $$t' = \alpha t/(1 + (\alpha-1)t)$$ 往高噪声端推。
12. 正弦编码的频率是为 0 到几百的整数设计的，输入 $$[0, 1]$$ 时大部分频率分量几乎不变，网络很难分辨不同时刻；要先乘以 1000 或改编码的频率范围。

</details>

## 12. 要点回顾

- **Flow Matching 学的是速度场。** 生成就是从标准高斯出发解 ODE $$dx/dt = v_\theta(x, t)$$，从 $$t = 1$$ 积分到 $$t = 0$$。
- **为什么能训练。** 边缘速度场写不出来，但它等于条件速度的条件期望（式 4）；用条件速度做 MSE 回归（式 5），梯度和直接回归边缘速度场完全相同。
- **Rectified Flow 用直线路径。** $$x_t = (1-t)x_0 + t\epsilon$$，目标 $$\epsilon - x_0$$，代码比 DDPM 还短；$$t = 1$$ 严格是纯噪声。
- **生成轨迹仍然是弯的。** 随机配对的直线会交叉，网络在交叉处学到的是平均速度；1 步采样落在数据均值上。Reflow 用模型自己的配对重新训练，把轨迹拉直，换来少步生成，代价是多步质量可能略降。
- **和扩散模型是一回事的不同写法。** 都是高斯路径；预测 $$\epsilon$$、$$x_0$$、速度可以互相换算（式 8）；速度损失等于加权的噪声损失（式 9）；在直线路径上 Euler 一步就是 DDIM 一步。
- **SD3 / FLUX 的实际配方。** Rectified Flow + logit-normal 时间采样 + 随分辨率偏移的时间 + Transformer 主干 + Euler 采样。
- **易错点。** 时间方向和速度符号要和权重的约定一致；目标是 $$\epsilon - x_0$$ 而不是 $$\epsilon$$；直线路径的速度不是 v-prediction 的 $$v$$；CFM 损失降不到 0；Reflow 的配对必须固定。
