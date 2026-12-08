---
date: 2026-11-29 12:40:00 -0800
updated: 2026-12-08 02:00:00 -0800
tags: [GRPO, Reinforcement Learning, LLM]
keywords: >-
  reinforcement learning, policy gradient, REINFORCE, log-derivative trick, baseline, advantage, PPO, clipped surrogate objective, importance ratio, value model, critic, GAE, GRPO, group relative policy optimization, DeepSeekMath, DeepSeek-R1, R1-Zero, reasoning model, chain of thought, long CoT, RLVR, verifiable reward, rule-based reward, outcome reward, process reward, KL penalty, k3 estimator, Dr. GRPO, DAPO, clip-higher, dynamic sampling, token-level loss, length bias, entropy collapse, reward hacking, distillation, TRL GRPOTrainer, PyTorch.
summary: >-
  推理模型（如 DeepSeek-R1）的关键一步，是在数学、代码这类能自动判对错的任务上做在线强化学习。本文从策略梯度讲起，经过 PPO，推出 GRPO：每个问题采样一组回答，用组内平均奖励当基线，省掉价值模型。代码从零实现采样、奖励、组内优势、带裁剪和 KL 项的损失；实验在上一篇的小 Llama 上进行：一是和 DPO、RFT 对比并做消融，二是在三数相加任务上观察只奖励最终答案时，模型会不会自己选择分步推理。
layout: note
title: "推理模型的强化学习：GRPO"
description: "Reinforcement learning for reasoning LLMs from scratch: policy gradient, baselines and advantages, PPO's clipped objective, and GRPO's group-relative advantages without a value model; the KL penalty, Dr. GRPO and DAPO fixes, and the DeepSeek-R1 pipeline. A tiny Llama is trained with verifiable rewards: GRPO versus DPO and RFT with ablations, and a three-number addition task where an outcome-only reward makes the model choose step-by-step answers."
---

<style>
.lm-fig{margin:1.4em 0}
.lm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.lm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.lm-fig svg .sm{font-size:11px;fill:#667085}
.lm-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.lm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 推理模型的强化学习：GRPO

[上一篇](/deep-learning/sft-dpo/)实现了 SFT 和 DPO：SFT 模仿示范，DPO 用一批事先采好的偏好对调整模型。两者都是**离线**的：训练数据在训练开始前就定好了。当回答的好坏可以由程序自动判断时（数学题的答案对不对、代码能不能通过测试），还有一种更直接的做法：让模型边训练边生成回答，当场打分，用强化学习把概率推向得分高的回答。这就是 OpenAI o1、DeepSeek-R1 这类**推理模型**训练中的关键一步，常用的算法是 **GRPO**（group relative policy optimization）[[1]](#ref-1)。

| 方法 | 训练数据从哪来 | 用到什么信号 | 需要的模型 |
|---|---|---|---|
| SFT | 人写的示范 | 只有好的回答 | 策略 |
| RFT（拒绝采样微调） | 模型自己采样，筛掉错的 | 只有对的回答 | 策略 |
| DPO | 事先采好的偏好对（离线） | 一对回答哪个更好 | 策略 + 参考模型 |
| PPO（RLHF） | 训练中当场采样（在线） | 每个回答的奖励 | 策略 + 参考 + 奖励模型 + 价值模型 |
| **GRPO** | 训练中当场采样，每个问题一组 | 每个回答的奖励，和同组其他回答比 | 策略 + 参考（奖励可以是程序） |

本文先从策略梯度讲起，说明为什么需要“基线”，再讲 PPO 的裁剪目标，然后推出 GRPO：每个问题采样一组回答，用组内平均奖励当基线，于是不再需要 PPO 里和策略一样大的价值模型。实验沿用上一篇的小世界和 180 万参数的小 Llama，做两件事：一是在同一个起点上比较 GRPO 和上一篇的 DPO、RFT（见[SFT 和 DPO 篇第 9 节](/deep-learning/sft-dpo/#9-实验)），并做几组消融；二是设计一个“写出中间步骤更容易答对”的任务，看只奖励最终答案时，模型会不会自己转向分步推理。全部实验在 CPU 上约 50 分钟。

## 参考资料

本文主要参考提出 GRPO 的 DeepSeekMath [[1]](#ref-1) 和 DeepSeek-R1 [[2]](#ref-2)，实现细节对照 Hugging Face TRL [[6]](#ref-6)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文（GRPO）**：Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)。第 4 节提出 GRPO，并把 SFT、RFT、DPO、PPO、GRPO 放在同一个梯度公式下比较。
- <a id="ref-2"></a>**[2] 推理模型（DeepSeek-R1）**：DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. 2025. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)。R1-Zero 直接在 base model 上用 GRPO 和规则奖励训练，以及 R1 的完整流程。
- <a id="ref-3"></a>**[3] PPO**：John Schulman et al. *Proximal Policy Optimization Algorithms*. 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)。裁剪目标的出处。
- <a id="ref-4"></a>**[4] GRPO 的偏差（Dr. GRPO）**：Zichen Liu et al. *Understanding R1-Zero-Like Training: A Critical Perspective*. 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)。指出按长度和按标准差归一化带来的偏差。
- <a id="ref-5"></a>**[5] 大规模训练的改进（DAPO）**：Qiying Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)。clip-higher、动态采样、token 级损失。
- <a id="ref-6"></a>**[6] 参考实现（TRL）**：Hugging Face [TRL 文档](https://huggingface.co/docs/trl/index)的 `GRPOTrainer`，文档里也整理了各种损失变体。

阅读顺序：先读 [[1]](#ref-1) 第 4 节了解 GRPO，再读 [[2]](#ref-2) 第 2 节了解它怎样用于推理模型；[[4]](#ref-4)、[[5]](#ref-5) 在需要自己调训练时再看。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | 推理模型和可验证的奖励；一组回答，组内比较 |
| 2 | 符号约定 | 公式符号和代码变量对照 |
| 3 | 策略梯度 | 对数导数技巧、基线和优势、序列和 token |
| 4 | PPO | 重要性比率、裁剪、价值模型、KL 惩罚 |
| 5 | GRPO | 组内优势、损失、KL 估计量；和 SFT / RFT / DPO 的关系 |
| 6 | 实现 | 采样和打分、组内优势、token 对数概率、损失、训练循环 |
| 7 | 实验一：纠正示范里的错误 | 和 DPO、RFT 比较；基线、标准差、组大小、KL 的消融 |
| 8 | 实验二：学会分步推理 | 三数相加，只奖励最终答案，回答风格怎样变化 |
| 9 | 已知问题和改进 | 长度偏差、难度偏差（Dr. GRPO）、DAPO、熵塌缩、奖励作弊 |
| 10 | DeepSeek-R1 的流程 | R1-Zero、冷启动、多阶段训练、蒸馏到小模型 |
| 11 | 在真实模型上 | TRL 的 `GRPOTrainer` |
| 12–14 | 总结、自检、要点回顾 | |

### 前置知识

- **SFT、DPO 和实验世界**：本文的模型、对话模板、三种技能和判对错的函数都来自 [SFT 和 DPO 篇第 3 节](/deep-learning/sft-dpo/#3-实验世界和-base-model)，起点模型是那篇[第 9.2 节](/deep-learning/sft-dpo/#92-示范数据有错时dpo-能纠正学来的错误)在“示范有错”的数据上 SFT 得到的模型。
- **序列对数概率**：一个回答的对数概率是每个 token 对数概率之和（见 [SFT 和 DPO 篇第 8.2 节](/deep-learning/sft-dpo/#82-序列对数概率)）。
- **RLHF 的目标**：最大化奖励，同时用 KL 散度约束策略不要离参考模型太远（见 [SFT 和 DPO 篇第 7.1 节](/deep-learning/sft-dpo/#71-rlhf-的目标)；流程概览见 [LLM 基础第 8.3 节](/deep-learning/llm-basics/#83-rlhf用人的偏好继续优化)）。
- **期望和采样估计**：期望可以用样本平均近似（见[数学基础第 4.4 节](/deep-learning/math-foundation/#44-蒙特卡洛估计)）。

## 1. 背景

### 1.1 推理模型和可验证的奖励

2024 年起出现的推理模型（OpenAI o1、DeepSeek-R1 等）在回答之前先写出一段很长的思考过程（chain of thought，思维链），在数学、代码等任务上远好于直接回答。这种能力主要不是从示范里模仿来的：DeepSeek-R1-Zero [[2]](#ref-2) 直接从 base model 出发，只用两条规则给奖励（最终答案对不对、格式对不对），用 GRPO 训练几千步后，AIME 2024 的 pass@1 从 15.6% 升到 71.0%，回答长度从几百个 token 自己增长到几千个，模型开始在回答里检查和修改前面的步骤。

这类训练常被称为 **RLVR**（reinforcement learning with verifiable rewards）：奖励不来自学出来的奖励模型，而来自可以直接执行的检查，例如比对标准答案、运行单元测试。规则奖励不会被“骗”，也不需要额外训练一个模型，但只适用于答案能自动检查的任务。

和上一篇的 DPO 相比，强化学习有两个不同：

1. **在线**：每一步都用当前的模型重新采样，模型犯的错误变了，训练信号也跟着变；DPO 的偏好对是训练前用 SFT 模型采好的。
2. **直接用奖励**：一个问题采样多少个回答都可以，每个回答都有自己的奖励，不需要两两配对。

### 1.2 一组回答，组内比较

GRPO 的做法可以用一张图说明：对一个问题采样 $$G$$ 个回答，逐个打分，用组内的平均分做基线；高于平均的回答，概率往上推，低于平均的往下压。

<figure class="lm-fig">
<svg viewBox="0 0 780 270" xmlns="http://www.w3.org/2000/svg">
  <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="10" y="95" width="150" height="70" rx="10" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="85" y="122" text-anchor="middle" font-weight="600">问题 x</text>
  <text x="85" y="144" text-anchor="middle" class="mono">Compute 753 + 828.</text>
  <rect x="215" y="20" width="270" height="220" rx="10" fill="#eef4ff" stroke="#84adff"/>
  <text x="350" y="44" text-anchor="middle" font-weight="600">当前策略采样 G = 4 个回答</text>
  <text x="230" y="80" class="mono">y₁  753 + 828 = 1581.</text>
  <text x="230" y="120" class="mono">y₂  753 + 828 = 1681.</text>
  <text x="230" y="160" class="mono">y₃  753 + 828 = 1581.</text>
  <text x="230" y="200" class="mono">y₄  753 + 828 = 1571.</text>
  <text x="455" y="80" text-anchor="end" fill="#067647">r = 1</text>
  <text x="455" y="120" text-anchor="end" fill="#b42318">r = 0</text>
  <text x="455" y="160" text-anchor="end" fill="#067647">r = 1</text>
  <text x="455" y="200" text-anchor="end" fill="#b42318">r = 0</text>
  <rect x="540" y="20" width="230" height="220" rx="10" fill="#ecfdf3" stroke="#6ce9a6"/>
  <text x="655" y="44" text-anchor="middle" font-weight="600">组内优势 Â = (r − 均值) / 标准差</text>
  <text x="560" y="80" class="mono" fill="#067647">Â₁ = +0.87  概率 ↑</text>
  <text x="560" y="120" class="mono" fill="#b42318">Â₂ = −0.87  概率 ↓</text>
  <text x="560" y="160" class="mono" fill="#067647">Â₃ = +0.87  概率 ↑</text>
  <text x="560" y="200" class="mono" fill="#b42318">Â₄ = −0.87  概率 ↓</text>
  <text x="655" y="228" text-anchor="middle" class="sm">均值 0.5，标准差 0.577</text>
  <path d="M160,130 L211,130" stroke="#667085" stroke-width="1.6" marker-end="url(#ah)"/>
  <path d="M485,130 L536,130" stroke="#667085" stroke-width="1.6" marker-end="url(#ah)"/>
  <text x="390" y="262" text-anchor="middle" class="sm">更新后用新的策略重新采样；一组回答全对或全错时，优势全为 0，这个问题不产生梯度</text>
</svg>
<figcaption>图 1：GRPO 的一步。基线来自同一问题的其他回答，而不是一个单独训练的价值模型。</figcaption>
</figure>

基线从哪里来，是 PPO 和 GRPO 的分歧所在：PPO 要额外训练一个和策略一样大的价值模型来估计基线，GRPO 直接用同一问题的一组回答来估计（见[第 4.2 节](#42-价值模型和-kl-惩罚)）。

读完这篇，你应该知道：策略梯度为什么需要基线；PPO 的裁剪目标和价值模型各起什么作用；GRPO 怎样用组内标准化的奖励代替价值模型，以及这样做的代价；怎样用上一篇的小世界实现它，并和 DPO、RFT 比较；再往后是已知的偏差、DeepSeek-R1 的训练流程和真实模型上的做法。后面各章的安排见上面的全文路线。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape（本文实验） |
|---|---|---|---|
| $$x$$ | 提示（问题），含对话模板 | `chat_prompt(q)` | 长度约 20–40 的 id 列表 |
| $$y_i = (y_{i,1}, \dots, y_{i,\lvert y_i\rvert})$$ | 同一提示下第 $$i$$ 个采样回答 | `examples[i]` 的标签部分 | 长度约 15–60 |
| $$G$$ | 每个提示采样的回答数（组大小） | `G` | 8 |
| $$P$$ | 每一步的提示数 | `P` | 32 |
| $$\pi_\theta$$ | 正在训练的策略（语言模型） | `model` | 180 万参数 |
| $$\pi_{\theta_{\text{old}}}$$ | 采样时的策略（这一步更新之前的参数） | `old`（它的对数概率） | `[P·G, T]` |
| $$\pi_{\text{ref}}$$ | 参考模型：冻结的 SFT 模型 | `ref` | 同上 |
| $$r_i$$ | 第 $$i$$ 个回答的奖励 | `r` | `[P·G]` |
| $$\hat A_i$$ | 第 $$i$$ 个回答的优势（同一个回答的所有 token 共用） | `adv` | `[P·G]` |
| $$\rho_{i,t} = \frac{\pi_\theta(y_{i,t}\mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t}\mid x, y_{i,<t})}$$ | 重要性比率 | `ratio` | `[P·G, T]` |
| $$\varepsilon$$ | 裁剪范围 | `clip` | 0.2 |
| $$\beta$$ | KL 惩罚的系数，乘在逐 token 的 KL 估计量上（和 DPO 的序列级 $$\beta$$ 层级不同，数值不能直接比较） | `beta` | 0.04 |
| $$m_{i,t}$$ | 第 $$t$$ 个位置是不是回答 token | `mask` | `[P·G, T]` |

## 3. 策略梯度

本节说明怎样对“采样之后打分”这个不可导的过程求梯度，以及为什么要减去一个基线。

### 3.1 目标

把语言模型看作一个**策略**：给定提示 $$x$$，它按 $$\pi_\theta(y \mid x)$$ 生成回答 $$y$$。强化学习的目标是让奖励的期望最大：

<span id="eq-1"></span>

$$
J(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\ \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big]
\tag{1}
$$

难点在于：$$r$$ 是一个程序（比如比较字符串），对 $$y$$ 不可导；$$y$$ 是离散的采样结果，对 $$\theta$$ 也不可导。和 [VAE 的重参数化](/deep-learning/math-foundation/#53-重参数化)不同，离散的 token 没法写成“确定函数加噪声”。

### 3.2 对数导数技巧

对固定的 $$x$$，期望是对所有可能回答的加权和，$$\theta$$ 只出现在权重 $$\pi_\theta(y)$$ 里：

$$
\begin{aligned}
\nabla_\theta J
&= \nabla_\theta \sum_y \pi_\theta(y)\, r(y) \\
&= \sum_y r(y)\,\nabla_\theta \pi_\theta(y) \\
&= \sum_y \pi_\theta(y)\, r(y)\,\nabla_\theta \log\pi_\theta(y).
\end{aligned}
$$

最后一步用了 $$\nabla \pi = \pi\,\nabla\log\pi$$，它就是对数求导的链式法则 $$\nabla\log\pi = \nabla\pi / \pi$$ 两边乘以 $$\pi$$。这样改写的目的，是把“对概率求导”变回“按概率加权求和”的形式，也就是一个期望。右边又是一个对 $$\pi_\theta$$ 的期望，可以用采样估计：

<span id="eq-2"></span>

$$
\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\big[r(y)\,\nabla_\theta \log\pi_\theta(y)\big] \approx \frac{1}{N}\sum_{i=1}^{N} r(y_i)\,\nabla_\theta\log\pi_\theta(y_i)
\tag{2}
$$

这就是 **REINFORCE**。它的含义很直观：$$\nabla\log\pi_\theta(y_i)$$ 是“让 $$y_i$$ 更可能”的方向，奖励越高，往这个方向走得越多。实现时只要构造一个“替代损失” $$-\frac{1}{N}\sum_i r_i \log\pi_\theta(y_i)$$，对它求梯度就得到[式 (2)](#eq-2) 的相反数。它和 SFT 的损失形式一样，只是每个回答多了一个权重 $$r_i$$：**策略梯度就是按奖励加权的 SFT，而数据是模型自己采样的。**

### 3.3 基线和优势

[式 (2)](#eq-2) 是无偏的（采样无穷多次的平均正好等于真实梯度），但方差很大：每次只采样几个回答，估计出的梯度方向在不同批次之间差别很大，训练会很慢、很抖。奖励全是正数时（比如 0/1 奖励里的 1），每个采样到的回答都被往上推，只是推的程度不同；错误回答奖励为 0，完全不被压低。

减去一个不依赖于 $$y$$ 的**基线** $$b(x)$$，梯度的期望不变：

$$
\begin{aligned}
\mathbb{E}_{y\sim\pi_\theta}\big[b\,\nabla_\theta\log\pi_\theta(y)\big]
&= b\sum_y \pi_\theta(y)\,\nabla_\theta\log\pi_\theta(y) \\
&= b\sum_y \nabla_\theta\pi_\theta(y)
= b\,\nabla_\theta \sum_y \pi_\theta(y)
= b\,\nabla_\theta 1 = 0.
\end{aligned}
$$

于是

<span id="eq-3"></span>

$$
\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\big[\big(r(y) - b\big)\,\nabla_\theta \log\pi_\theta(y)\big]
\tag{3}
$$

$$A = r - b$$ 叫**优势**（advantage）：这个回答比“平常水平”好多少。好于平常的回答被推高，差于平常的被压低。$$b$$ 越接近这个提示下的平均奖励 $$\mathbb{E}_{y}[r]$$，方差越小。不同的算法主要区别在于 $$b$$ 怎么得到：PPO 训练一个价值模型去预测它，GRPO 直接用同一提示下几个采样的平均奖励。

### 3.4 序列和 token

回答是一个 token 序列，$$\log\pi_\theta(y) = \sum_t \log\pi_\theta(y_t \mid x, y_{<t})$$。所以[式 (3)](#eq-3) 等于把同一个优势 $$A$$ 加到这个回答的**每个 token** 上：

$$
(r - b)\,\nabla_\theta\log\pi_\theta(y) = \sum_t (r - b)\,\nabla_\theta\log\pi_\theta(y_t \mid x, y_{<t})
$$

奖励只在回答结束时给出一次（答案对不对），中间的 token 没有单独的分数。一个回答对了，它的每个 token 都被同样地推高，包括那些其实无关紧要的 token；哪些 token 真正决定了对错，要靠大量样本的平均自己显现出来。这是“结果奖励”（outcome reward）的局限，也是有人尝试给每一步打分（过程奖励，process reward）的原因 [[1]](#ref-1)。

> **易错点**
> - 替代损失 $$-A\log\pi_\theta(y)$$ 的数值本身没有意义（不像交叉熵那样越小越好），只有它的梯度有意义。训练时要看奖励和测试答对率，而不是这个损失。
> - 优势必须当作常数：计算它用到的奖励、均值和标准差都不能对 $$\theta$$ 求梯度。代码里奖励来自字符串比较，天然没有梯度；但如果用模型自己的输出算基线（比如价值模型），要 `detach`。
> - 采样必须来自**当前**策略，[式 (2)](#eq-2) 才成立。用旧数据训练要乘重要性比率（下一节）。

## 4. PPO

PPO [[3]](#ref-3) 是 RLHF（见 [LLM 基础第 8.3 节](/deep-learning/llm-basics/#83-rlhf用人的偏好继续优化)）里用的强化学习算法。它是一种 actor-critic 方法：用一个**价值模型**（critic）估计基线，这一做法来自更早的 actor-critic 算法（如 A2C、TRPO），并不是 PPO 提出的；PPO 自己的贡献是**裁剪**，让一批采样可以安全地用来更新好几次。GRPO 保留裁剪，去掉价值模型。

### 4.1 重要性比率和裁剪

采样（生成几百个 token）比一次梯度更新贵得多，所以希望一批采样多用几次。但更新一次以后，策略就变了，这批数据不再来自当前策略。用**重要性采样**（见[数学基础第 4.5 节](/deep-learning/math-foundation/#45-重要性采样)）修正。重要性采样的一般形式是：想求 $$\mathbb{E}_{y\sim p}[f(y)]$$，手里却只有从另一个分布 $$q$$ 采来的样本，那么 $$\mathbb{E}_{y\sim p}[f(y)] = \sum_y q(y)\frac{p(y)}{q(y)}f(y) = \mathbb{E}_{y\sim q}\big[\tfrac{p(y)}{q(y)}f(y)\big]$$，每个样本乘以概率之比作为权重即可。这里 $$p$$ 是当前策略 $$\pi_\theta$$，$$q$$ 是采样时的旧策略 $$\pi_{\theta_{\text{old}}}$$：

$$
\mathbb{E}_{y \sim \pi_{\theta_{\text{old}}}}\big[\rho\,A\big], \qquad \rho = \frac{\pi_\theta(y)}{\pi_{\theta_{\text{old}}}(y)}
$$

对 $$\theta$$ 求导并在 $$\theta = \theta_{\text{old}}$$ 处取值（注意分母 $$\pi_{\theta_{\text{old}}}$$ 是常数）：

$$
\left.\nabla_\theta\left(\frac{\pi_\theta(y)}{\pi_{\theta_{\text{old}}}(y)}\,A\right)\right|_{\theta = \theta_{\text{old}}}
= \frac{\nabla_\theta \pi_\theta(y)}{\pi_\theta(y)}\,A
= A\,\nabla_\theta\log\pi_\theta(y),
$$

所以它在 $$\theta = \theta_{\text{old}}$$ 处的梯度正好回到[式 (3)](#eq-3)。但 $$\rho$$ 离 1 太远时，估计的方差会很大，策略可能一步走太远。PPO 把比率限制在 $$[1-\varepsilon, 1+\varepsilon]$$ 里：

<span id="eq-4"></span>

$$
\mathcal{L}^{\text{CLIP}} = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\,A_t\big)\Big]
\tag{4}
$$

（这是要最大化的目标，实现时取负号作为损失。）分两种情况看：

| | 比率 $$\rho$$ 往哪边走会提高目标 | 裁剪的效果 |
|---|---|---|
| $$A > 0$$（好的回答） | 增大 | $$\rho > 1+\varepsilon$$ 后目标不再增加，梯度为 0 |
| $$A < 0$$（差的回答） | 减小 | $$\rho < 1-\varepsilon$$ 后目标不再增加，梯度为 0 |

<details class="callout" markdown="1">
<summary>直觉：为什么必须同时取 min 和 clip？</summary>

取 $$\varepsilon = 0.2$$（裁剪区间 $$[0.8, 1.2]$$）：
- **好回答 $$A = 1$$**：
  - 往好方向冲过头（$$\rho = 1.5$$）：$$\min(1.5, 1.2) = 1.2$$，落到常数平台上，梯度为 0（不再继续猛推）；
  - 往坏方向退步（$$\rho = 0.5$$）：$$\min(0.5, 0.8) = 0.5$$，**不裁剪**，梯度照常把它拉回来。
- **差回答 $$A = -1$$**：
  - 往好方向（压低概率）压过头（$$\rho = 0.5$$）：$$\min(-0.5, -0.8) = -0.8$$，落到常数平台上，梯度为 0；
  - 往坏方向（差回答概率反而涨了，$$\rho = 1.5$$）：$$\min(-1.5, -1.2) = -1.5$$，**不裁剪**，梯度照常把它压下去。

也就是说，`min` 永远只截断“已经占够便宜”的那一侧，对“走反了”的那一侧永远保留真实惩罚梯度。

</details>

取 min 保证裁剪只在“已经往好的方向走够了”时起作用；往坏的方向走（比如好回答的概率反而下降）时不裁剪，梯度照常把它拉回来。在 LLM 里，比率按 **token** 计算：$$\rho_t = \pi_\theta(y_t\mid\cdot)/\pi_{\theta_{\text{old}}}(y_t\mid\cdot)$$。

如果每批采样只更新一次，并且在采样之后立刻更新，那么 $$\theta = \theta_{\text{old}}$$，$$\rho \equiv 1$$，裁剪永远不起作用，[式 (4)](#eq-4) 的梯度就是[式 (3)](#eq-3)。

### 4.2 价值模型和 KL 惩罚

RLHF 里的 PPO 还有两个组成部分：

- **价值模型**（critic）$$V_\psi(x, y_{<t})$$：预测从当前位置往后能拿到的奖励，作为每个 token 的基线，再用 GAE（generalized advantage estimation，广义优势估计）算出每个 token 的优势。GAE 的做法是看每一步之后价值预测的变化：生成某个 token 之后，价值模型对“最终得分”的预测上升了，说明这个 token 是好的，优势为正；再把后面若干步的这种变化按指数衰减加权求和，在偏差和方差之间取一个折中。它通常和策略一样大，也要训练。
- **KL 惩罚**：把 $$-\beta\log\frac{\pi_\theta(y_t)}{\pi_{\text{ref}}(y_t)}$$ 加到每个 token 的奖励里，让策略不要离 SFT 模型太远。它是 RLHF 目标（[SFT 和 DPO 篇的式 (2)](/deep-learning/sft-dpo/#71-rlhf-的目标)）里 KL 项的逐 token 形式：对一个采样出的回答，$$\sum_t \log\frac{\pi_\theta(y_t)}{\pi_{\text{ref}}(y_t)}$$ 正是 $$\mathrm{KL}(\pi_\theta\Vert\pi_{\text{ref}})$$ 的单样本估计。

所以 RLHF 的 PPO 要同时放四个模型：策略、参考模型、奖励模型、价值模型。价值模型的问题在于：LLM 的奖励通常只在最后给出一次，要让它学会给中间每个 token 预测“最终能拿多少分”很难，训练不准时，优势也不准 [[1]](#ref-1)。

## 5. GRPO

GRPO [[1]](#ref-1) 在 PPO 的基础上做了一处关键的简化：不训练价值模型，基线直接取同一提示下一组采样的平均奖励。

### 5.1 组内优势

对每个提示 $$x$$，用 $$\pi_{\theta_{\text{old}}}$$ 采样 $$G$$ 个回答 $$y_1, \dots, y_G$$，得到奖励 $$r_1, \dots, r_G$$。每个回答的优势是组内标准化的奖励：

<span id="eq-5"></span>

$$
\hat A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}
\tag{5}
$$

同一个回答的所有 token 共用 $$\hat A_i$$。和[第 3.3 节](#33-基线和优势)对照：组内均值就是这个提示的平均奖励 $$\mathbb{E}_{y}[r]$$ 的采样估计，正是方差最小的那种基线，而且不需要任何额外的模型。代价是每个提示要采样 $$G$$ 次（DeepSeekMath 用 $$G = 64$$）。本文只讨论奖励在回答结尾给出一次的结果奖励（outcome supervision）；DeepSeekMath 第 4.1.3 节还给出了过程监督（process supervision）的版本：奖励模型给每个推理步骤打分，同样在组内对所有步骤的奖励做标准化，一个 token 的优势是它之后各步标准化奖励之和 [[1]](#ref-1)。

除以标准差把每个提示的优势缩放到相近的大小，不论这一组的奖励差别有多大。这一步不是必需的，[第 9.1 节](#91-两种归一化带来的偏差dr-grpo)会讲它带来的偏差。

#### 手算一遍：组内优势

接着图 1 的例子，四个回答的奖励是 $$r = (1, 0, 1, 0)$$。组内均值是 0.5，标准差（无偏估计，除以 $$G-1$$）是 $$\sqrt{(4 \times 0.25)/3} = 0.577$$，所以

$$
\hat A = \frac{r - 0.5}{0.577} = (+0.87,\ -0.87,\ +0.87,\ -0.87)
$$

再看另外两种组：

| 组内奖励 | 均值 | 标准差 | 优势 | 含义 |
|---|---|---|---|---|
| (1, 0, 1, 0) | 0.5 | 0.577 | (+0.87, −0.87, +0.87, −0.87) | 对错各半，信号最强 |
| (1, 1, 1, 0) | 0.75 | 0.5 | (+0.5, +0.5, +0.5, −1.5) | 大多数对：唯一的错误被重罚 |
| (1, 1, 1, 1) | 1 | 0 | (0, 0, 0, 0) | 全对：没有可学的东西 |
| (0, 0, 0, 0) | 0 | 0 | (0, 0, 0, 0) | 全错：也没有信号 |

最后两行很重要：太简单（全对）和太难（全错）的问题都不产生梯度。GRPO 的训练力气自动集中在模型“有时对、有时错”的问题上。这和上一篇里“全对或全错的提示不产生偏好对”是同一回事。

### 5.2 损失

GRPO 的目标是[式 (4)](#eq-4) 的裁剪目标，加上直接写进损失的 KL 项：

<span id="eq-6"></span>

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{\lvert y_i\rvert}\sum_{t=1}^{\lvert y_i\rvert}\Big(\min\big(\rho_{i,t}\hat A_i,\ \operatorname{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat A_i\big) - \beta\, \mathbb{D}_{\text{KL}}^{(i,t)}\Big)\Bigg]
\tag{6}
$$

和 PPO 的区别：

1. **优势来自组内比较**（[式 (5)](#eq-5)），没有价值模型。
2. **KL 项直接加在损失里**，而不是加进奖励。这样奖励只表示答案好坏，优势的计算不受 KL 干扰。
3. **先对一个回答的 token 求平均，再对回答求平均**（$$\frac{1}{\lvert y_i\rvert}$$）。这一点后来被认为会带来长度偏差（[第 9.1 节](#91-两种归一化带来的偏差dr-grpo)）。

### 5.3 KL 的估计

$$\mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$$（定义见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）要对所有可能的回答求和，没法精确计算，只能用采样到的 token 估计。GRPO 用的是一个总是非负、在一定条件下无偏的估计量（常被称为 k3）：

<span id="eq-7"></span>

$$
\mathbb{D}_{\text{KL}}^{(i,t)} = \frac{\pi_{\text{ref}}(y_{i,t}\mid\cdot)}{\pi_\theta(y_{i,t}\mid\cdot)} - \log\frac{\pi_{\text{ref}}(y_{i,t}\mid\cdot)}{\pi_\theta(y_{i,t}\mid\cdot)} - 1
\tag{7}
$$

记 $$u = \pi_{\text{ref}}/\pi_\theta$$。因为 $$u - \log u - 1 \ge 0$$（等号在 $$u = 1$$ 时成立），每个 token 的估计都非负；又因为 $$\mathbb{E}_{y_t \sim \pi_\theta}[u] = \sum_{y_t}\pi_{\text{ref}}(y_t) = 1$$，它的期望正好是 $$\mathbb{E}_{\pi_\theta}[-\log u] = \mathrm{KL}(\pi_\theta\Vert\pi_{\text{ref}})$$。直接用 $$-\log u$$ 也是无偏的，但它可正可负，方差更大。

“无偏”有两个前提，GRPO 的实际用法都不完全满足：

1. **样本要来自 $$\pi_\theta$$。** 上面的推导用了 $$y_t \sim \pi_\theta$$。GRPO 的样本来自 $$\pi_{\theta_{\text{old}}}$$，严格说要乘重要性比率 $$\rho$$ 才无偏；第一次更新时 $$\theta = \theta_{\text{old}}$$，之后两者很接近，所以实践中直接忽略。
2. **无偏的是 KL 的值，不是 KL 的梯度。** 把 k3 直接当作损失项求导时，只对式里显式出现的 $$\pi_\theta$$ 求导，没有考虑“样本的分布也随 $$\theta$$ 变化”这一部分。利用 $$\nabla_\theta u = \nabla_\theta(\pi_{\text{ref}}/\pi_\theta) = -u\,\nabla_\theta\log\pi_\theta$$，对单个 token 求导再在 $$\pi_\theta$$ 下取期望：

$$
\begin{aligned}
\nabla_\theta(u - \log u - 1)
&= (-u + 1)\,\nabla_\theta\log\pi_\theta = (1 - u)\,\nabla_\theta\log\pi_\theta, \\
\mathbb{E}_{y_t \sim \pi_\theta}\big[(1 - u)\,\nabla_\theta\log\pi_\theta\big]
&= \underbrace{\mathbb{E}_{\pi_\theta}[\nabla_\theta\log\pi_\theta]}_{0} - \sum_{y_t}\pi_\theta \frac{\pi_{\text{ref}}}{\pi_\theta}\nabla_\theta\log\pi_\theta \\
&= -\mathbb{E}_{y_t \sim \pi_{\text{ref}}}\big[\nabla_\theta\log\pi_\theta\big].
\end{aligned}
$$

这恰好是**反方向**的 $$\mathrm{KL}(\pi_{\text{ref}} \Vert \pi_\theta)$$ 的梯度（而不是 $$\nabla_\theta\mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$$）。在 $$\pi_\theta$$ 接近 $$\pi_{\text{ref}}$$ 时两者近似相等，它仍然起到“把策略拉回参考模型”的作用。

所以更准确的说法是：k3 是一个非负、低方差的 KL 惩罚项，在策略变化不大时近似 KL 散度。

$$\beta$$ 的取值：DeepSeekMath 用 0.04；后来不少推理模型的训练（包括 DAPO [[5]](#ref-5)）干脆去掉 KL 项（$$\beta = 0$$），理由是推理训练本来就希望模型离初始模型越来越远，而规则奖励也不怕被钻漏洞。TRL 目前的默认值也是 $$\beta = 0$$。

### 5.4 和 SFT、RFT、DPO 的关系

DeepSeekMath [[1]](#ref-1) 把几种方法的梯度写成同一个形式：

$$
\nabla_\theta\mathcal{J} = \mathbb{E}_{(x, y) \sim \mathcal{D}}\Big[\frac{1}{\lvert y\rvert}\sum_t \underbrace{\mathrm{GC}(x, y, t)}_{\text{梯度系数}}\ \nabla_\theta\log\pi_\theta(y_t \mid x, y_{<t})\Big]
$$

| 方法 | 数据 $$\mathcal{D}$$ 从哪来 | 梯度系数 GC |
|---|---|---|
| SFT | 人写的示范 | 1 |
| RFT | SFT 模型的采样，只留对的（离线） | 对的回答 1，错的不用 |
| 在线 RFT | 当前模型的采样，只留对的 | 同上 |
| DPO | SFT 模型采样的偏好对（离线） | chosen 为正、rejected 为负，按“排错的程度”加权 |
| GRPO | 当前模型的采样 | 组内优势 $$\hat A_i$$（加上 KL 的梯度），可正可负 |

从上往下，数据越来越“在线”，梯度系数越来越细：RFT 只会推高对的回答，GRPO 同时压低错的回答，而且对错的程度随这一组的情况变化。[第 7 节](#7-实验一纠正示范里的错误)的实验把其中几种放在同一个起点上比较。

> **易错点**
> - 组内标准差为 0（全对或全错）时，[式 (5)](#eq-5) 是 0/0。实现里分母加一个小常数，结果是优势为 0，这一组不产生梯度，不是 bug。
> - $$\pi_{\theta_{\text{old}}}$$ 和 $$\pi_{\text{ref}}$$ 是两个不同的东西：前者是“采样时的策略”，每一步都在变，只用来算比率；后者是冻结的 SFT 模型，只用来算 KL。
> - 一个回答没有在长度上限内结束时，它仍然参与训练（奖励按规则给 0）。不要强行给它补一个结束符：训练的是模型实际生成的序列。

## 6. 实现

代码在 `code/posttrain/grpo.py`，复用上一篇的模型、对话模板和 `collate`。

#### 最小版本：三选一的 GRPO

还是上一篇的三选一：一个问题只有三个可能的回答 A、B、C，策略用三个 logits（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）表示，起点偏向 B。只有 A 是对的（奖励 1），B、C 奖励 0。每一步采样 4 个回答，算组内优势，用策略梯度更新：

```python
import torch

torch.manual_seed(0)
reward = torch.tensor([1.0, 0.0, 0.0])                       # 只有 A 是对的
logits = torch.tensor([0.0, 1.0, 0.5], requires_grad=True)
opt = torch.optim.SGD([logits], lr=0.5)
G = 4
for step in range(201):
    p = torch.softmax(logits, -1)
    y = torch.multinomial(p.detach(), G, replacement=True)   # 一组 G 个回答
    r = reward[y]
    adv = (r - r.mean()) / (r.std() + 1e-4)                   # 组内标准化
    loss = -(adv * torch.log(p[y])).mean()                    # 策略梯度
    opt.zero_grad(); loss.backward(); opt.step()
```

```
step  samples       rewards       adv                    p
   0  [2, 2, 1, 2]  [0, 0, 0, 0]  [0, 0, 0, 0]           [0.186, 0.506, 0.307]
  10  [0, 0, 1, 0]  [1, 1, 0, 1]  [0.5, 0.5, -1.5, 0.5]  [0.753, 0.102, 0.144]
  30  [0, 0, 0, 0]  [1, 1, 1, 1]  [0, 0, 0, 0]           [0.960, 0.020, 0.020]
 200  [0, 0, 0, 0]  [1, 1, 1, 1]  [0, 0, 0, 0]           [0.997, 0.001, 0.002]
```

（`samples` 里 0、1、2 分别是 A、B、C；`p` 是这一步更新后的概率。）

三个现象在后面的真实训练里都会出现：

1. **只有采样到的回答才会被调整。** 第 0 步没有采到 A，四个回答都错，优势全为 0，这一步什么都没学到。强化学习只能强化模型自己采样得到的东西：一个正确答案如果从来不会被采到，它就永远得不到奖励。
2. **基线让“错”的回答被主动压低。** 第 10 步的组里有一个 B，它的优势是 −1.5，B 的概率被直接压下去。如果没有基线（直接用奖励 0 当权重），错误回答的梯度是 0，只能靠正确回答的概率上升间接挤掉它们。
3. **学会之后信号消失。** 第 30 步以后几乎每组都是全对，优势全为 0，训练自动停在 $$p(A) \approx 1$$ 附近。和 DPO 的最小例子不同，这里不需要靠早停来防止跑到极端，但模型也失去了多样性：B 和 C 再也不会被采到。

### 6.1 采样和打分

每个提示采样 $$G$$ 次，逐个检查。训练样本的格式和 SFT 一样：提示部分的标签设为 −100，只在采样出的回答上算对数概率。

```python
def rollout(model, tasks, G, reward_fn, temperature=1.0, max_new=40, seed=0):
    """每个提示采样 G 个回答。tasks: [(kind, args, ans, question)]。
    返回训练样本（提示已屏蔽）、奖励 (P*G,) 和解码后的回答。"""
    prompts = [chat_prompt(t[3]) for t in tasks for _ in range(G)]      # 同一提示连续 G 份
    outs = generate(model, prompts, max_new=max_new, temperature=temperature, stop=toy.END,
                    seed=seed)
    examples, rewards, replies = [], [], []
    for i, (p, o) in enumerate(zip(prompts, outs)):
        kind, args, ans, _ = tasks[i // G]
        ended = bool(o) and o[-1] == toy.END
        reply = toy.decode(o[:-1] if ended else o)
        rewards.append(reward_fn(kind, args, ans, reply, ended))
        replies.append(reply)
        ids = p + o
        labels = [IGNORE] * (len(p) - 1) + ids[len(p):]                  # 只学采样出的回答
        examples.append((ids[:-1], labels))
    return examples, torch.tensor(rewards, dtype=torch.float), replies


def correct_reward(kind, args, ans, reply, ended):
    """结果奖励：结束了这一轮、并且最终答案对，给 1；否则 0。"""
    return float(ended and toy.is_correct(kind, args, ans, reply))
```

采样温度（见[LLM 基础第 6.3 节](/deep-learning/llm-basics/#63-温度)）用 1：温度太低时一组里的回答几乎一样，组内没有差别，也就没有信号。

### 6.2 组内优势

```python
def group_advantages(r, G, scale="std", eps=1e-4):
    """式 (5)。scale='std'：减组内均值再除以组内标准差（GRPO）；
    scale='mean'：只减均值（Dr. GRPO）；scale='no_baseline'：直接用奖励（REINFORCE）。"""
    g = r.view(-1, G)                                    # 每行是同一个提示的 G 个回答
    if scale == "no_baseline":
        return r.clone()
    a = g - g.mean(1, keepdim=True)
    if scale == "std":
        a = a / (g.std(1, keepdim=True) + eps)           # 全对或全错时 std = 0，优势为 0
    return a.view(-1)
```

`r.view(-1, G)` 依赖 `rollout` 里“同一个提示的 $$G$$ 份连在一起”的顺序。

### 6.3 token 对数概率

DPO 只需要整个回答的对数概率；GRPO 的比率和 KL 都按 token 算，所以保留每个位置的值：

```python
def token_logprobs(model, X, Y):
    """每个标签位置的 log pi(y_t | x, y_<t)；标签为 IGNORE 的位置是 0。"""
    logits, _ = model(X)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok = torch.gather(logp, 2, Y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return tok * (Y != IGNORE)
```

### 6.4 损失

```python
def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip=0.2, beta=0.04, agg="seq"):
    """式 (6) 取负号。logp/old_logp/ref_logp/mask: (N, T)；adv: (N,)。
    agg='seq'：先对每个回答的 token 平均，再对回答平均（GRPO 论文）；
    agg='token'：对整批的回答 token 平均（DAPO / Dr. GRPO）。"""
    ratio = torch.exp(logp - old_logp)                   # 式 (4) 的 rho，按 token
    A = adv.unsqueeze(1)                                 # 同一个回答的 token 共用优势
    surr = torch.min(ratio * A, torch.clamp(ratio, 1 - clip, 1 + clip) * A)
    d = ref_logp - logp
    kl = torch.exp(d) - d - 1                            # 式 (7)，k3 估计量，>= 0
    per_tok = -(surr - beta * kl) * mask
    if agg == "seq":
        loss = (per_tok.sum(1) / mask.sum(1).clamp(min=1)).mean()
    else:
        loss = per_tok.sum() / mask.sum()
    with torch.no_grad():
        n = mask.sum()
        clipped = ((ratio - 1).abs() > clip).float() * mask
        stats = {"kl": ((kl * mask).sum() / n).item(),
                 "clip_frac": (clipped.sum() / n).item()}
    return loss, stats
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 5–7 行**：对数概率相减再取 `exp` 得到逐 token 重要性比率 $$\rho_{i,t} = \pi_\theta / \pi_{\theta_{\text{old}}}$$（比直接做概率除法数值稳定得多）；`adv.unsqueeze(1)` 把整条回答的优势广播到该回答的每个 token，再按式 (4) 计算裁剪代理目标 `surr`。
- **第 8–10 行**：用 `d = ref_logp - logp` 计算 `exp(d) - d - 1` 即式 (7) 的 k3 非负 KL 估计量；总目标最大化 `surr - beta * kl`，因此损失取负号并乘以 `mask` 屏蔽 prompt 与 padding。
- **第 11–14 行**：`agg == "seq"` 先对每条回答内求平均（`mask.sum(1)`），再对所有回答求平均（GRPO 原论文写法）；`agg == "token"` 直接对全批所有有效回答 token 求平均（DAPO / Dr. GRPO 用来消除长度偏差）。

</details>

| 公式 | 代码 |
|---|---|
| $$\rho_{i,t}$$ | `ratio = exp(logp - old_logp)` |
| $$\min(\rho\hat A, \operatorname{clip}(\rho)\hat A)$$ | `surr` |
| $$\mathbb{D}_{\text{KL}}^{(i,t)}$$，[式 (7)](#eq-7) | `kl = exp(d) - d - 1`，`d = ref_logp - logp` |
| $$\frac{1}{G}\sum_i\frac{1}{\lvert y_i\rvert}\sum_t$$ | `agg="seq"` 分支 |

### 6.5 训练循环

每一步：用当前模型采样 $$P \times G$$ 个回答，算优势；记下采样时的对数概率（$$\pi_{\theta_{\text{old}}}$$）和参考模型的对数概率；再把这批样本分成两个小批，依次更新两次。第一次更新时 $$\rho = 1$$，第二次更新时模型已经变了一点，比率和裁剪才起作用。

```python
def train_grpo(model, ref, sample_tasks, steps=100, P=32, G=8, lr=1e-5, beta=0.04, clip=0.2,
               scale="std", agg="seq", n_minibatch=2, reward_fn=correct_reward, max_new=40,
               seed=0,
               log_every=10, eval_fn=None, eval_every=None):
    rng = random.Random(seed)
    opt = model.configure_optimizers(0.0, lr)
    ref.eval()
    hist = []
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1, (step + 1) / 10)  # 10 步 warmup，之后恒定
        tasks = sample_tasks(rng, P)
        examples, r, replies = rollout(model, tasks, G, reward_fn, max_new=max_new,
                                       seed=seed * 100003 + step)
        adv = group_advantages(r, G, scale)
        X, Y = collate(examples)
        mask = (Y != IGNORE).float()
        with torch.no_grad():
            model.eval()
            old = token_logprobs(model, X, Y)                      # pi_old：采样时的策略
            refl = token_logprobs(ref, X, Y) if beta > 0 else old  # pi_ref：冻结的 SFT 模型
        model.train()
        perm = torch.randperm(len(examples), generator=torch.Generator().manual_seed(step))
        for idx in perm.chunk(n_minibatch):
            lp = token_logprobs(model, X[idx], Y[idx])
            loss, st = grpo_loss(lp, old[idx], refl[idx], adv[idx], mask[idx], clip, beta,
                                 agg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ...   # 记录：平均奖励、全对 / 全错的组所占比例、KL、裁剪比例、回答长度、测试答对率
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 12–16 行（在线采样与组内优势）**：每个外层 `step` 抽取 `P` 道题，用当前策略各采样 `G` 个回答并打分，按组算出相对优势 `adv`。
- **第 18–21 行（冻结旧策略与参考对数概率）**：在 `no_grad()` + `eval()` 下算一次采样时的对数概率 `old`（$$\pi_{\theta_{\text{old}}}$$）和参考模型 `refl`（$$\pi_{\text{ref}}$$），防止 dropout 引入随机噪声。
- **第 23–30 行（多小批更新）**：把这批采样打乱后切成 `n_minibatch` 份依次更新：第 1 份更新时 $$\theta = \theta_{\text{old}}$$（$$\rho \equiv 1$$），从第 2 份开始参数已发生变化，重要性比率与 PPO 裁剪真正开始工作。

</details>

训练时要看的指标：

| 指标 | 含义 | 正常的走势 |
|---|---|---|
| 平均奖励 | 训练采样的答对率 | 上升 |
| 全对的组 / 全错的组 | 不产生梯度的提示所占比例 | 全对的比例上升；两者都高时，有效的样本很少 |
| KL | 策略离参考模型多远 | 缓慢上升；突然变大说明更新太猛 |
| 裁剪比例 | 比率超出 $$[1-\varepsilon, 1+\varepsilon]$$ 的 token 比例 | 很小（通常 < 1%）；很大说明学习率太大 |
| 回答长度 | 平均每个回答的 token 数 | 取决于任务；推理任务里常常上升 |

> **易错点**
> - `old` 必须在任何一次更新之前算好，并且不带梯度。如果每个小批都用当前模型重新算 `old`，比率永远是 1，裁剪形同虚设。
> - 参考模型要在 `eval` 模式下，并且不参与优化器。模型里有 dropout（见[神经网络基础第 3.3.3 节](/deep-learning/nn-basics/#333-dropout)）时，`old` 和 `ref` 也都要在 `eval` 模式下算。
> - 采样占了绝大部分时间：本文的实验里，一步中生成 256 个回答的时间是两次梯度更新的好几倍。真实系统用 vLLM 一类推理引擎专门负责采样（见[高效推理](/deep-learning/efficient-inference/)）。

## 7. 实验一：纠正示范里的错误

本节把 GRPO 放在上一篇 DPO 实验的同一个起点上，和 DPO、RFT 直接比较，再逐个去掉 GRPO 的组成部分，看哪些在这个规模上起作用。代码在 `code/posttrain/exp_grpo.py`。

### 7.1 设置

起点是 [SFT 和 DPO 篇第 9.2 节](/deep-learning/sft-dpo/#92-示范数据有错时dpo-能纠正学来的错误)的模型：SFT 数据里 25% 的回答被故意改错了一个字符，模型把这些错误也学了进去。它贪心解码答对 91.3%，但温度 1 采样只答对 70.3%：正确答案的概率最高，但错误答案也分到了不少概率。

GRPO 每步取 32 个训练提示（三种技能随机混合），每个提示采样 $$G = 8$$ 个回答，奖励是[第 6.1 节](#61-采样和打分)的 0/1 规则奖励；学习率 $$2\times10^{-5}$$，$$\beta = 0.04$$，$$\varepsilon = 0.2$$，训练 60 步。一共采样 15360 个回答，和 DPO、RFT 用的 12000 个采样（3000 个提示 × 4）在同一个量级。测试集是 300 道没在任何训练数据里出现过的题。

### 7.2 和 DPO、RFT 比较

| 方法 | 贪心 | 温度 1 | 加法 | 反转 | 排序 |
|---|---|---|---|---|---|
| SFT（示范 25% 有错，起点） | 91.3% | 70.3% | 51% | 81% | 79% |
| + DPO，$$\beta = 0.1$$（上一篇） | 82.7% | 72.7% | 64% | 93% | 61% |
| + DPO，$$\beta = 0.5$$（上一篇） | 90.7% | 84.7% | 67% | 94% | 93% |
| + RFT（上一篇） | 91.7% | 86.0% | 69% | 94% | 95% |
| **+ GRPO**（$$G = 8$$，$$\beta = 0.04$$） | **91.3%** | **86.7%** | **70%** | **95%** | **95%** |

（加法、反转、排序三列是温度 1 下的答对率。DPO 的 $$\beta$$ 和 GRPO 的 $$\beta$$ 都是 KL 项的系数，但不能直接比较：DPO 的 $$\beta$$ 乘在整个回答的对数概率比上（[SFT 和 DPO 篇第 7.5 节](/deep-learning/sft-dpo/#75-β-和参考模型)），GRPO 的 $$\beta$$ 乘在逐 token 的 k3 估计量上，再对 token 平均（[式 (6)](#eq-6)）。）

<figure>
<img src="/deep-learning/assets/grpo/grpo_test.png" alt="GRPO 训练过程中的测试答对率" style="max-width:760px;width:100%">
<figcaption>图 2：GRPO 训练过程中的测试答对率（温度 1 采样，每 10 步在 300 道题上评估）。灰线是起点和上一篇 DPO、RFT 的最终结果。基准学习率下的五种变体几乎重合；学习率 ×10 的两组上升更快，波动也更大（见第 7.3 节）。</figcaption>
</figure>

几点观察：

1. **GRPO 稳定地把采样答对率从 70% 提到 87%**，曲线单调上升，没有出现上一篇 DPO（$$\beta = 0.1$$）那种先升后降：DPO 的偏好对是固定的，训练久了会在这一批数据上过拟合（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）；GRPO 每一步都用当前模型重新采样，模型已经学会的题自动变成“全对的组”，不再产生梯度（训练后期每批里约一半的组全对）。
2. **贪心答对率没有下降**（91.3%），说明它没有破坏模型原有的能力；KL 一直很小（< 0.03）。
3. **最终结果和 RFT 几乎一样。** 这个任务里奖励只有 0/1，对的回答本来就占多数，“推高对的”（RFT）和“推高对的、同时压低错的”（GRPO）效果相近。DeepSeekMath [[1]](#ref-1) 在 7B 模型的数学题上的比较是：在线 RFT 好于离线 RFT，GRPO 又好于在线 RFT，原因正是 GRPO 能按奖励的高低给出不同大小、可正可负的梯度系数。

### 7.3 消融

在同样的设置下逐个改一处：

| 设置 | 改了什么 | 贪心 | 温度 1 | 加法 | 反转 | 排序 |
|---|---|---|---|---|---|---|
| GRPO | 基准：$$G = 8$$，$$\beta = 0.04$$，学习率 $$2\times10^{-5}$$ | 91.3% | 86.7% | 70% | 95% | 95% |
| 去掉 KL | $$\beta = 0$$ | 91.0% | 86.3% | 70% | 94% | 95% |
| 不除以标准差 | 优势只减均值（Dr. GRPO） | 91.7% | 86.3% | 70% | 95% | 94% |
| 去掉基线 | 优势直接用 0/1 奖励（REINFORCE） | 91.7% | 86.7% | 71% | 95% | 94% |
| 组大小 2 | $$G = 2$$，每步 128 个提示（采样总数不变） | 91.3% | 86.0% | 71% | 95% | 92% |
| 学习率 ×10 | 学习率 $$2\times10^{-4}$$ | 90.3% | 87.7% | 69% | 98% | 96% |
| 学习率 ×10，去掉 KL | 学习率 $$2\times10^{-4}$$，$$\beta = 0$$ | 87.7% | 84.3% | 64% | 98% | 91% |

结果和预期不太一样：在基准学习率下，**所有变体的结果都在 86%–87% 之间**，测试集只有 300 题，1 个百分点的差别（3 道题）在噪声范围内。原因有几个：

1. **任务太容易。** 起点模型已经答对七成，对的回答占多数。只“推高对的回答”（去掉基线）时，[softmax](/deep-learning/nn-basics/#221-logits-与-softmax) 的归一化会把概率从错的回答那里挪走，效果和“同时压低错的”差不多。基线减小方差的好处，在奖励稀疏的难题上（大多数回答都错）才明显。
2. **Adam 会把梯度的整体大小归一化。** 优势乘上一个常数（比如除不除以标准差），在 Adam 下对更新几乎没有影响；标准差只在组与组之间改变相对权重，而这个任务里各组的难度差别不大。
3. **更新很小。** 学习率 $$2\times10^{-5}$$ 下比率几乎不离开 1，裁剪比例一直是 0，KL 一直小于 0.03，有没有 KL 项都一样。

把学习率调大 10 倍以后，差别开始出现：训练快得多（第 10 步就到了 84%），裁剪比例升到约 0.5%，KL 项也开始起作用：去掉 KL 的那一组贪心答对率掉到 87.7%，排序掉了 5 个点，说明更新太猛时模型开始偏离起点、损坏原有的能力；保留 KL 的一组则基本保持住了（90.3%）。这只是一次运行的结果，但方向和 KL 项的作用一致。

组大小 $$G = 2$$ 时，每组只有两个回答，训练后期 80% 的组两个都对、不产生梯度；靠更多的提示数弥补，最终也到了 86%。$$G$$ 越小，“全对或全错”的组越多，有效样本越少，这也是实践中 $$G$$ 通常取 8 以上的原因。

> **易错点**
> - 小实验里各变体“差不多”，不代表在大模型、难任务上也差不多。这里的结论只是：在简单、奖励不稀疏的任务上，GRPO 的各个部件都不是关键；它们的作用要在更难的设定下才显现（见[第 9 节](#9-已知问题和改进)）。
> - $$\beta = 0$$ 时代码不再计算参考模型的对数概率（省一次前向），日志里的 KL 也就不再有意义。

## 8. 实验二：学会分步推理

推理模型最显著的变化是“先写思考过程再回答”。这个实验在小世界里构造一个能看到同一机制的任务：两种回答方式都在 SFT 数据里，奖励只看最终答案，看强化学习之后模型选哪一种。代码在 `code/posttrain/reason.py`。

### 8.1 任务：三数相加

问题是三个 0–499 之间的数相加，例如 `What is 308 + 232 + 217?`。SFT 数据里一半的示范直接给答案，一半先写中间步骤：

```
直接回答    308 + 232 + 217 = 757.
分步回答    308 + 232 = 540. 540 + 217 = 757. The answer is 757.
```

两种示范都是对的。预训练里模型只见过两个数相加；分步回答把问题拆成两次两数相加，每一步都是它会的，直接回答则要求它一次算出三个数的和，这是它从没练过的。奖励函数只取最终的数字（`The answer is` 之后，或者直接回答里 `=` 之后）和标准答案比较，**完全不看回答用的是哪种方式**。

SFT 分两段：先在三种原技能和新任务的混合数据上训练（和上一篇相同的设置），这时模型还不能可靠地把第三个数抄进第二步；再只用新任务的数据多训练 500 步。之后的 SFT 模型大约一半时候直接回答、一半时候分步回答，和示范的比例一致。

### 8.2 结果

GRPO 设置和实验一相同（每步 32 个提示 × 8 个回答，60 步），只是生成长度上限放宽到 64 个 token。测试集是 300 道没在训练里出现过的题：

| | 分步回答的比例 | 直接回答的答对率 | 分步回答的答对率 | 总答对率 | 平均回答长度（token） |
|---|---|---|---|---|---|
| SFT，贪心 | 46% | 5% | 59% | 30.0% | 36 |
| SFT，温度 1 | 53% | 4% | 51% | 28.7% | 39 |
| **GRPO 后，贪心** | **100%** | — | 62% | **62.3%** | 53 |
| **GRPO 后，温度 1** | **98%** | 0% | 48% | **47.0%** | 52 |

<figure>
<img src="/deep-learning/assets/grpo/reason_curves.png" alt="三数相加任务上 GRPO 训练过程中的回答风格、答对率和长度" style="max-width:780px;width:100%">
<figcaption>图 3：三数相加任务上的 GRPO 训练过程（每 5 步在 300 道测试题上以温度 1 采样评估）。左：分步回答的比例；中：答对率，虚线分别是两种风格各自的答对率；右：平均回答长度。</figcaption>
</figure>

同一道题，SFT 模型和 GRPO 之后的模型的贪心回答：

```
问题     Compute 369 + 125 + 478.                          （答案 972）
SFT      369 + 125 + 478 = 983.                            ✗
GRPO     369 + 125 = 494. 494 + 478 = 972. The answer is 972.   ✓

问题     What is 394 + 445 + 340?                          （答案 1179）
SFT      394 + 445 + 340 = 1175.                           ✗
GRPO     394 + 445 = 839. 839 + 340 = 1179. The answer is 1179. ✓
```

### 8.3 发生了什么

1. **模型自己转向了分步回答。** 分步回答的比例在前 25 步从一半升到 94%，之后稳定在 97%–100%。奖励里没有任何一项鼓励分步回答；它被选中，只是因为它更常答对：直接回答几乎总是错的，它的优势总是负的，被持续压低。
2. **答对率的提升几乎全部来自“选对方式”。** 分步回答**自己的**答对率只从 59% 变到 62%（贪心；温度 1 下从 51% 变到 48%），总答对率却从 30% 翻倍到 62%。模型没有在 60 步里学会更好的加法；它学会的是在这个任务上用自己更擅长的方式回答。
3. **回答变长了。** 平均长度从 36–39 个 token 升到 52 个，曲线和分步回答的比例几乎重合。长度不是目标，是更好的回答方式的副产品。

这三点和 DeepSeek-R1-Zero 的观察方向一致：只奖励最终答案，回答变长、开始写出中间步骤，答对率上升。不同的是规模和来源：R1-Zero 的 base model 从预训练里就会各种推理的写法，强化学习让其中有用的写法越来越常出现；这里的两种写法是 SFT 明确教的，强化学习只是在两者之间做选择。实验也说明了强化学习的边界：分步回答本身的错误（第一步的加法算错，或者把第三个数抄错）几乎没有被纠正，因为同一道题的 8 个回答常常犯同样的错，组内没有对比。

> **易错点**
> - 奖励函数要对两种风格同样严格：这里两种回答都必须以完整的句子结束、最终数字完全一致才给分。如果对某一种风格的检查更宽松（比如分步回答只要中间出现正确的数就给分），模型学到的就是钻检查的漏洞，而不是更好的回答方式。
> - 生成长度上限要给足：分步回答比直接回答长，上限太小时它会被截断、拿 0 分，强化学习反而会把模型推向更短的直接回答。

## 9. 已知问题和改进

GRPO 被大量用于推理模型之后，几篇工作分析了它的问题，并提出了改进。这些改进大多已经成为默认做法，TRL 的 `GRPOTrainer` 都有对应的选项。

### 9.1 两种归一化带来的偏差（Dr. GRPO）

Dr. GRPO [[4]](#ref-4) 指出[式 (6)](#eq-6) 里的两处归一化会带来偏差：

1. **按回答长度平均（$$\frac{1}{\lvert y_i\rvert}$$）带来长度偏差。** 每个 token 的梯度权重是 $$\hat A_i / \lvert y_i\rvert$$。对正确的回答（$$\hat A > 0$$），越短的回答每个 token 被推得越多，模型偏向短的正确回答；对错误的回答（$$\hat A < 0$$），越长的回答每个 token 被罚得越少，错误的回答于是倾向越写越长。推理模型训练中“回答越来越长”，有一部分可能来自这个偏差，而不全是推理能力的提升。
2. **除以组内标准差带来难度偏差。** 几乎全对或几乎全错的问题，组内标准差很小，除完之后优势被放大；对错各半的问题反而被相对缩小。于是太简单和太难的问题在梯度里占了过大的比重。

Dr. GRPO 的改法很简单：优势只减均值、不除以标准差；损失对所有 token 求和后除以一个常数（例如最大生成长度），而不是除以各自的长度。

### 9.2 DAPO 的几处改动

DAPO [[5]](#ref-5) 在 Qwen2.5-32B 上做大规模推理训练时，提出了四处改动：

| 改动 | 问题 | 做法 |
|---|---|---|
| clip-higher | 裁剪上限 $$1+\varepsilon$$ 让低概率的 token 很难被大幅提高，模型越来越确定，**熵塌缩**，不再探索 | 上下限分开：$$\varepsilon_{\text{low}} = 0.2$$，$$\varepsilon_{\text{high}} = 0.28$$ |
| 动态采样 | 全对或全错的组优势为 0，随着训练进行，一批里有效的样本越来越少 | 丢掉这些组，继续采样，直到凑满一批有效的组 |
| token 级损失 | 和 Dr. GRPO 的第 1 点相同：长回答里的 token 被稀释 | 对整批的 token 求平均（本文代码的 `agg="token"`） |
| 超长惩罚 | 超过长度上限被截断的回答直接给 0 分，可能惩罚了其实合理的推理 | 在接近上限的一段里线性扣分，或者把截断的样本排除在损失外 |

DAPO 还去掉了 KL 项。TRL 现在的默认 `loss_type` 就是 `"dapo"`。

### 9.3 其他常见问题

- **熵塌缩和多样性下降。** 背景中的最小例子已经显示：学会之后，其他回答再也不会被采到。在真实训练里，这表现为 pass@1（一次答对的比例）上升，但 pass@k（采 $$k$$ 次至少对一次）提升有限，甚至下降：强化学习更多是把模型本来就能采到的正确答案变得更常出现，而不是教会它全新的解法。这一点仍有争论，但它解释了为什么基础模型越强，强化学习的效果越好。
- **奖励作弊（reward hacking）。** 规则奖励也有漏洞。比如只检查最后一个数字时，模型可能学会输出好几个答案；只检查格式时，模型可能写出空洞的思考过程。奖励函数要写得严格，并定期人工抽查回答。
- **采样成本。** 每个提示 $$G$$ 个回答、每个回答几千个 token，采样占了训练的大部分时间。这也是 PPO 价值模型被去掉之后，GRPO 一类方法仍然很贵的原因。

## 10. DeepSeek-R1 的流程

GRPO 最有名的应用是 DeepSeek-R1 [[2]](#ref-2)。它的训练分成几步，每一步解决上一步留下的问题：

| 阶段 | 做什么 | 解决什么 |
|---|---|---|
| R1-Zero | 直接在 DeepSeek-V3-Base 上做 GRPO；奖励只有两条规则：答案对不对，思考过程是否放在 `<think>` 和 `</think>` 之间 | 验证推理能力可以只靠强化学习出现；但回答可读性差，中英文混杂 |
| 1. 冷启动 SFT | 用几千条人工整理的长思维链数据做 SFT | 给强化学习一个可读的起点 |
| 2. 推理强化学习 | 在数学、代码、逻辑题上做 GRPO，加一个“语言一致性”奖励 | 提高推理能力，同时减少语言混杂 |
| 3. 拒绝采样 + SFT | 用第 2 步的模型采样，留下正确且可读的约 60 万条推理数据，加上约 20 万条写作、问答等通用数据，从 base model 重新 SFT | 把推理能力和通用能力合在一起 |
| 4. 全场景强化学习 | 推理题用规则奖励，通用对话用奖励模型（有用性、安全性） | 让模型在各种任务上都表现好 |

还有一个对小模型很重要的发现：用 R1 生成的约 80 万条数据直接 SFT 小模型（Qwen、Llama 的 1.5B 到 70B），效果比在小模型上直接做强化学习好得多。也就是说，强大的推理行为一旦被大模型通过强化学习找到，就可以通过**蒸馏**（模仿大模型的输出）便宜地传给小模型。

R1-Zero 里观察到的“回答越来越长”和“顿悟时刻”（aha moment，模型在回答中途停下来重新检查），本文的小实验当然复现不了；但[第 8 节](#8-实验二学会分步推理)用一个小得多的任务展示了同一个机制：奖励只看最终答案，模型自己选择了更长、更容易答对的回答方式。

## 11. 在真实模型上

真实的 GRPO 训练一般用 TRL [[6]](#ref-6) 的 `GRPOTrainer`。它把本文的几个函数都封装好了：按 `num_generations` 分组采样（可以接 vLLM 加速）、调用奖励函数、组内优势、裁剪和 KL、各种损失变体和监控指标。下面是在 GSM8K 小学数学题上训练一个小模型的写法（按 TRL 1.x 的接口，参数名随版本会有变化，以文档为准；本文没有在这里实际运行）：

```python
import re
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

# 数据：一列 prompt（对话格式），其余列（这里是 answer）会作为关键字参数传给奖励函数
data = load_dataset("openai/gsm8k", "main", split="train")
data = data.map(lambda x: {
    "prompt": [{"role": "user",
                "content": x["question"] + " Put the final answer after '####'."}],
    "answer": x["answer"].split("####")[-1].strip(),
})

def correctness(completions, answer, **kwargs):
    """规则奖励：#### 之后的数字和标准答案一致给 1，否则 0（本文的 correct_reward）。"""
    out = []
    for c, a in zip(completions, answer):
        m = re.search(r"####\s*(-?[\d,\.]+)", c[0]["content"])
        out.append(1.0 if m and m.group(1).replace(",", "") == a.replace(",", "") else 0.0)
    return out

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=correctness,                # 可以传一个列表，多个奖励相加
    train_dataset=data,
    args=GRPOConfig(output_dir="qwen-grpo", learning_rate=1e-6,
                    num_generations=8,       # 组大小 G
                    max_completion_length=512,
                    beta=0.0,                # KL 系数，默认 0
                    epsilon=0.2,             # 裁剪范围；epsilon_high 可单独设（clip-higher）
                    scale_rewards="group",   # 除以组内标准差；"none" 即 Dr. GRPO
                    loss_type="dapo"),       # token 级平均；"grpo" 是式 (6) 的按回答平均
)
trainer.train()     # 日志里的 reward、kl、clip_ratio、completions/mean_length 对应第 6.5 节的指标
```

几处和本文的对应关系：

- `num_generations` 是 $$G$$；一个批次的提示数由 batch size 除以 $$G$$ 决定。
- `num_iterations`（默认 1）是每批采样更新几次；本文把一批分成两个小批依次更新，效果上相当于 TRL 的 `steps_per_generation=2`。
- 奖励函数的签名是 `(prompts, completions, **kwargs)`，返回每个回答一个分数；数据集里的其他列（这里的 `answer`）作为关键字参数传入。
- 显存不够时，常和 [LoRA](/deep-learning/lora/#4-lora-的公式) 一起用：参考模型就是去掉 LoRA 增量的原模型，不需要第二份权重。

## 12. 总结

| 步骤 | 做什么 | 代码 |
|---|---|---|
| 1. 采样 | 每个提示用当前策略、温度 1 采样 $$G$$ 个回答 | `rollout` |
| 2. 打分 | 规则奖励：结束了这一轮、最终答案对，给 1，否则 0 | `correct_reward` |
| 3. 优势 | 组内减均值、除以标准差（[式 (5)](#eq-5)）；全对或全错的组优势为 0 | `group_advantages` |
| 4. 记下旧概率 | 更新前算好 $$\log\pi_{\theta_{\text{old}}}$$ 和 $$\log\pi_{\text{ref}}$$，不带梯度 | `token_logprobs` |
| 5. 更新 | 裁剪的策略梯度 + KL 项（[式 (6)](#eq-6)、[式 (7)](#eq-7)），一批采样更新一到几次 | `grpo_loss` |
| 6. 监控 | 奖励、全对 / 全错组的比例、KL、裁剪比例、回答长度、测试答对率 | `train_grpo` 的 `hist` |

| | PPO（RLHF） | GRPO |
|---|---|---|
| 基线 | 价值模型（和策略一样大，要训练） | 同一提示下 $$G$$ 个回答的平均奖励 |
| 优势 | 每个 token 不同（GAE） | 同一个回答的 token 共用 |
| KL | 加进奖励 | 直接加进损失（k3 估计量） |
| 奖励 | 奖励模型 | 常用规则（可验证的任务），也可以是奖励模型 |
| 内存里的模型 | 策略、参考、奖励、价值 | 策略、参考（$$\beta = 0$$ 时只要策略） |
| 典型超参数 | $$\varepsilon = 0.2$$，KL 系数约 0.01–0.1 | $$G = 8$$–64，$$\varepsilon = 0.2$$（DAPO 上限 0.28），$$\beta = 0$$–0.04，学习率约 $$10^{-6}$$ |

## 13. 自检

1. 为什么不能像 VAE 那样用重参数化对“采样一个回答”求梯度？对数导数技巧是怎样绕开这个问题的？
2. 证明减去一个不依赖于回答的基线不改变梯度的期望。基线取什么值时方差最小（直观地说）？
3. 0/1 奖励、没有基线时，错误的回答得到多大的梯度？加上组内均值作基线后呢？
4. 每批采样只更新一次时，PPO 的裁剪会不会起作用？为什么？
5. 对一个 $$A < 0$$ 的 token，比率从 1 降到 0.7（$$\varepsilon = 0.2$$）。继续降低它的概率还有梯度吗？如果比率反而升到 1.5 呢？
6. GRPO 为什么可以不要价值模型？它付出了什么代价？
7. 一组 8 个回答，奖励是 (1, 0, 0, 0, 0, 0, 0, 0)。写出组内优势（用无偏标准差）。和 (1, 1, 1, 1, 1, 1, 1, 0) 比较，哪一组里“少数派”的优势绝对值更大？
8. 解释 k3 估计量 $$u - \log u - 1$$ 为什么非负，在什么条件下无偏。GRPO 里把它直接当损失项，这些条件满足吗？
9. Dr. GRPO 指出的两种偏差分别来自[式 (6)](#eq-6) 的哪一部分？各自怎么改？
10. 实验一里，去掉基线（直接用奖励作权重）为什么学得慢？从“错误回答得到多少梯度”的角度解释。
11. 实验二里，奖励函数完全不看回答的风格，为什么分步回答的比例会上升？如果直接回答和分步回答一样准，会发生什么？
12. 实验二里，分步回答本身的答对率提高了多少？总答对率的提升主要来自哪里？
13. 为什么强化学习之后 pass@1 上升，但 pass@k 不一定上升？这和背景中的最小例子有什么关系？
14. DeepSeek-R1 为什么在强化学习之前先做一次冷启动 SFT？R1-Zero 缺了这一步会怎样？

<details markdown="1">
<summary>参考答案</summary>

1. 回答是离散的 token，不能写成“参数的确定函数加独立噪声”；奖励（字符串比较）对回答也不可导。对数导数技巧把 $$\nabla\sum_y\pi(y)r(y)$$ 改写成 $$\mathbb{E}_{y\sim\pi}[r\,\nabla\log\pi(y)]$$，只需要对 $$\log\pi$$ 求导，不需要对 $$r$$ 或采样过程求导。
2. $$\mathbb{E}[b\nabla\log\pi] = b\sum_y\nabla\pi(y) = b\nabla\sum_y\pi(y) = b\nabla 1 = 0$$。基线越接近这个提示下的期望奖励，$$r - b$$ 的波动越小，方差越小（严格的最优基线还带 $$\lVert\nabla\log\pi\rVert^2$$ 的权重，实践中用期望奖励）。
3. 没有基线时错误回答的权重是 0，梯度为 0，只能靠正确回答的概率上升把它挤掉。减去均值后，它的优势是负的，概率被直接压低。
4. 不会。更新前 $$\theta = \theta_{\text{old}}$$，比率恒为 1，不会超出 $$[1-\varepsilon, 1+\varepsilon]$$。只有同一批采样更新第二次及以后，裁剪才起作用。
5. 比率 0.7 < 0.8 时，$$\operatorname{clip}(\rho)A = 0.8A$$ 比 $$\rho A = 0.7A$$ 小（因为 $$A<0$$），min 取裁剪项，它对 $$\theta$$ 是常数，梯度为 0：已经降够了，不再继续降。比率 1.5 时，min 取 $$\rho A$$（更小），不裁剪，梯度照常把概率拉回来。
6. 基线用同一提示下几个回答的平均奖励来估计，不需要单独的模型去预测。代价是每个提示要采样 $$G$$ 次；优势只能在回答层面给出，不能区分同一个回答里不同 token 的好坏。
7. 第一组：均值 0.125，标准差 0.354，优势是 +2.47 和 7 个 −0.35。第二组：均值 0.875，标准差 0.354，优势是 7 个 +0.35 和一个 −2.47。两组里“少数派”的优势绝对值一样大（2.47），只是方向相反：难题上唯一的正确回答被大幅推高，易题上唯一的错误回答被大幅压低。
8. 函数 $$f(u) = u - \log u - 1$$ 在 $$u = 1$$ 取最小值 0，所以非负。$$y_t \sim \pi_\theta$$ 时 $$\mathbb{E}[u] = \sum\pi_\theta\cdot\pi_{\text{ref}}/\pi_\theta = 1$$，所以 $$\mathbb{E}[f(u)] = 1 - \mathbb{E}[\log u] - 1 = \mathbb{E}_{\pi_\theta}[\log(\pi_\theta/\pi_{\text{ref}})] = \mathrm{KL}(\pi_\theta\Vert\pi_{\text{ref}})$$。这要求样本来自 $$\pi_\theta$$，而且只说明估计的**值**无偏。GRPO 的样本来自 $$\pi_{\theta_{\text{old}}}$$（两者接近，忽略了重要性比率）；把它直接当损失求导，梯度的期望是 $$-\mathbb{E}_{\pi_{\text{ref}}}[\nabla\log\pi_\theta]$$，不等于 $$\nabla\mathrm{KL}(\pi_\theta\Vert\pi_{\text{ref}})$$，只在 $$\pi_\theta$$ 接近 $$\pi_{\text{ref}}$$ 时近似相等。
9. 长度偏差来自对每个回答除以 $$\lvert y_i\rvert$$：改为对所有 token 求和后除以一个常数（或整批 token 数）。难度偏差来自优势除以组内标准差：改为只减均值。
10. 0/1 奖励下，错误回答的权重是 0，得不到梯度；正确回答全部被推高，包括那些本来就很确定的。学习信号只来自“推高对的”，没有“压低错的”，而且梯度的大小随批次里答对的数量波动，方差大。
11. 分步回答更常答对，得到正奖励的更多是分步回答，它们的概率被推高；答错的直接回答被压低。策略梯度只看结果，回答风格是“随着答对一起被强化”的。如果两种风格一样准，两者得到的平均优势相同，比例不会有系统性的变化。
12. 见[第 8.2 节](#82-结果)的表：分步回答自己的答对率在贪心解码下从 59% 到 62%，温度 1 下从 51% 到 48%，基本没变；总答对率的提升（贪心 30% → 62%）几乎全部来自“选择分步回答”的比例从一半左右升到接近全部。
13. 强化学习主要把模型本来就能采到的正确答案的概率推高，同时压低其他回答，分布变尖、多样性下降。pass@k 靠的是 $$k$$ 次采样里的多样性，分布变尖以后，原来偶尔能采到的其他正确解法也采不到了。最小例子里，B、C 在学会之后再也不会被采到。
14. R1-Zero 的回答可读性差、中英文混杂。冷启动 SFT 用几千条可读的长思维链给模型一个好的起点：强化学习只能强化模型已经会采到的行为，起点的格式和语言会被一直带下去。

</details>

## 14. 要点回顾

- 策略梯度 = 按优势加权的 SFT，数据是模型自己采样的；对数导数技巧让不可导的采样和奖励也能求梯度。
- 基线不改变梯度的期望，只降低方差；它让低于平均的回答被主动压低。GRPO 的基线是同一提示下 $$G$$ 个回答的平均奖励，因此不需要价值模型。
- PPO 的裁剪让一批采样可以安全地更新多次；只更新一次时裁剪不起作用。KL 项在 GRPO 里直接加进损失，用 k3 估计量；推理训练里常把它去掉。
- 全对和全错的组不产生梯度，训练的力气集中在模型“有时对、有时错”的问题上；这也意味着强化学习只能强化模型本来就能采到的东西。
- 实现的关键：同一提示的 $$G$$ 个回答连续排列；旧概率和参考概率在更新前算好、不带梯度；温度 1 采样；监控奖励、全对 / 全错组的比例、KL、裁剪比例和回答长度。
- 已知问题：按长度平均带来长度偏差，除以标准差带来难度偏差（Dr. GRPO）；熵塌缩（clip-higher）；无效的组越来越多（动态采样）；奖励作弊。
- **易错点**：`old` 要在任何一次更新之前算好、不带梯度；组内标准差为 0 时优势为 0，不是 bug；k3 只在样本来自 $$\pi_\theta$$ 时无偏，当作损失求导时梯度并不等于 KL 的梯度；GRPO 的 $$\beta$$ 作用在逐 token 的 KL 项上，和 DPO 的 $$\beta$$ 不能直接比较。
