---
date: 2026-11-29 03:14:00 -0800
updated: 2026-12-07 14:35:00 -0800
tags: [DPO, Fine-tuning, LLM]
keywords: >-
  post-training, supervised fine-tuning, SFT, instruction tuning, chat template, special tokens, loss masking, ignore_index, padding, EOS, preference data, chosen, rejected, Bradley-Terry, RLHF, KL regularization, direct preference optimization, DPO, implicit reward, reference model, beta, rejection sampling fine-tuning, RFT, on-policy, iterative DPO, IPO, KTO, SimPO, ORPO, length bias, likelihood displacement, TRL, PyTorch.
summary: >-
  预训练得到的 base model 只会续写，后训练把它变成会按格式回答、并且更常答对的助手。本文从零实现后训练最常用的两步：SFT（对话模板、只在回答上算损失、padding 和结束符）和 DPO（从 RLHF 的目标推出损失，序列对数概率、参考模型和 β 的作用、训练时该看哪些指标）。实验在一个可以自动判对错的小世界里进行：小 Llama 先在加法、反转、排序的“原始事实”上预训练，SFT 教会它对话格式，DPO 再用它自己采样、自动判过对错的回答做偏好对，并和只用正确回答的 RFT 对比。
layout: note
title: "后训练实战：SFT 和 DPO"
description: "Post-training from scratch: supervised fine-tuning (chat templates, prompt loss masking, padding, end-of-turn tokens) and direct preference optimization (derivation from the KL-regularized RLHF objective, implicit rewards, the reference model and beta, sequence log-probabilities, training metrics), with a tiny Llama in a fully checkable toy world: pretrain on raw facts, SFT to a chat format, then DPO on the model's own verified samples, compared with rejection-sampling fine-tuning."
---

<style>
.lm-fig{margin:1.4em 0}
.lm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.lm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.lm-fig svg .sm{font-size:11px;fill:#667085}
.lm-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.lm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# 后训练实战：SFT 和 DPO

预训练得到的模型（base model）只会续写文本。[LLM 基础第 8 节](/deep-learning/llm-basics/#8-从预训练模型到对话助手)介绍了把它变成对话助手的流程：先用示范数据做**监督微调**（SFT），再用偏好数据做 **RLHF** 或 **DPO**。那一节只给了公式，本文把这两步从零实现出来，并在一个小实验里看清楚每一步改变了模型的什么。

| 阶段 | 数据 | 损失 | 模型学到什么 |
|---|---|---|---|
| 预训练 | 大量无标注文本 | 下一个 token 的交叉熵 | 知识和技能，但只会续写 |
| **SFT**（[第 5 节](#5-sft)） | 示范对话：提示 + 好的回答 | 同上，只在回答部分计算 | 对话格式：什么时候开口、怎么回答、什么时候停 |
| **DPO**（[第 7、8 节](#7-dpo-的推导)） | 偏好对：同一提示下一好一差两个回答 | 好回答和差回答的对数概率比之差 | 在自己会犯的错误上，把概率从差的挪到好的 |

为了能**自动判断回答的对错**，实验用一个人造的小世界：三种技能（三位数加法、单词反转、字母排序），一个 180 万参数的小 Llama（[从 GPT-2 到 Llama](/deep-learning/gpt2-to-llama/) 里写的结构）。预训练语料是 `347+128=475` 这种“原始事实”和少量普通问答文本，没有对话模板；SFT 教它在模板里回答 `What is 347 plus 128?` 这样的问题；DPO 再用它自己采样、经过自动检查的回答构造偏好对，并和只用正确回答继续 SFT 的做法（RFT）对比。实验的结论有正有反：DPO 能纠正 SFT 从示范数据里学到的错误，但不能教会模型本来不会的东西，而且训练稍久就会变差。全部实验在 CPU 上约 40 分钟。

## 参考资料

本文主要参考 DPO 论文 [[1]](#ref-1) 和 InstructGPT [[2]](#ref-2)，实现细节对照 Hugging Face TRL [[3]](#ref-3)；正文中用 [n] 标注具体出处。

- <a id="ref-1"></a>**[1] 主论文（DPO）**：Rafael Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)。第 4 节是推导，附录 A.1 是最优策略的证明。
- <a id="ref-2"></a>**[2] RLHF 的标准流程（InstructGPT）**：Long Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)。SFT → 奖励模型 → PPO 三步。
- <a id="ref-3"></a>**[3] 参考实现（TRL）**：Hugging Face [TRL 文档](https://huggingface.co/docs/trl/index)的 `SFTTrainer` 和 `DPOTrainer`，以及 transformers 的 [chat template 文档](https://huggingface.co/docs/transformers/main/en/chat_templating)。
- <a id="ref-4"></a>**[4] DPO 的实际配方（Zephyr）**：Lewis Tunstall et al. *Zephyr: Direct Distillation of LM Alignment*. 2023. [arXiv:2310.16944](https://arxiv.org/abs/2310.16944)。7B 模型上 SFT + DPO 的完整设置，β = 0.1 等超参数的来源之一。
- <a id="ref-5"></a>**[5] 用自己的对错样本做 DPO**：Richard Yuanzhe Pang et al. *Iterative Reasoning Preference Optimization*. NeurIPS 2024. [arXiv:2404.19733](https://arxiv.org/abs/2404.19733)。从模型自己的采样里按答案对错构造偏好对，和本文实验的做法相同。
- <a id="ref-6"></a>**[6] DPO 的问题和变体**：Mohammad Gheshlaghi Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*（IPO）. 2023. [arXiv:2310.12036](https://arxiv.org/abs/2310.12036)；Yu Meng et al. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. NeurIPS 2024. [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)。

## 0. 全文路线

| 节 | 内容 | 要点 |
|---|---|---|
| 1 | 背景 | base model 为什么不会对话；只做 SFT 为什么不够；RLHF 的麻烦和 DPO 的巧妙 |
| 2 | 符号约定 | 公式符号和代码变量对照 |
| 3 | 实验世界和 base model | 三种可以自动判对错的技能；预训练 |
| 4 | 对话格式 | 特殊 token、chat template、真实模型的模板 |
| 5 | SFT | 只在回答上算损失、padding、结束符；实验和两个反例 |
| 6 | 偏好数据 | 为什么需要“差的回答”；从模型自己的采样里构造 |
| 7 | DPO 的推导 | KL 约束下的最优策略、隐式奖励、梯度的含义、β 的作用；数值示例 |
| 8 | DPO 的实现 | 三选一最小例子；序列对数概率、损失、参考模型、监控指标 |
| 9 | 实验 | SFT → DPO，和只用正确回答的 RFT 对比，β 的影响 |
| 10 | 常见问题和变体 | chosen 概率下降、长度偏差、IPO / SimPO / KTO / ORPO、在线 DPO |
| 11 | 在真实模型上 | TRL 的写法 |
| 12–14 | 总结、自检、要点回顾 | |

### 前置知识

- **语言模型的训练目标**：预测下一个 token，损失是交叉熵（见[神经网络基础第 2.2.2 节](/deep-learning/nn-basics/#222-交叉熵与-one-hot)），生成时逐个 token 采样（见 [LLM 基础第 6 节](/deep-learning/llm-basics/#6-生成解码策略)）。
- **模型代码**：本文直接用[从 GPT-2 到 Llama 第 8 节](/deep-learning/gpt2-to-llama/#8-完整模型和真实权重)写好的 `Llama` 类，以及它的 KV Cache 生成。
- **sigmoid 和 log-sigmoid**：$$\sigma(z) = 1/(1+e^{-z})$$ 把任意实数压到 (0, 1)。$$-\log\sigma(z)$$ 在 $$z$$ 很大时接近 0，在 $$z$$ 很负时接近 $$-z$$；PyTorch 里写 `-F.logsigmoid(z)`，比先算 sigmoid 再取对数数值更稳定。
- **KL 散度**：衡量两个分布的差异（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)）。

## 1. 背景

### 1.1 预训练模型离对话助手还差什么

预训练模型读过大量文本，知识和技能不少，但它的“工作方式”是续写：给它半句话，它接着写下去。要变成能用的对话助手，至少还差两件事。第一是**格式和角色**：什么时候该开口、以助手的身份回答问题、答完以后停下来。第二是**质量**：同一个问题，模型能写出很多种回答，有的对、有的错、有的啰嗦，要让它更倾向于好的那些。前一件事靠监督微调（SFT），后一件事靠偏好优化（RLHF 或 DPO）。本章先看 base model 为什么不会对话，再回答三个问题：只做 SFT 为什么不够，RLHF 的麻烦在哪，DPO 巧妙在哪。

### 1.2 base model 为什么不会对话

预训练数据是网页、书和代码。模型学到的是“这段文本接下来最可能是什么”，而网页上一个问题后面接的，常常是另一个问题、一段广告，或者论坛里的下一条帖子。所以直接问 base model 一个问题，它会续写，但不一定回答。

SFT 解决的是**格式和角色**：给它几千到几十万条“用户说了什么、助手应该怎么回答”的示范，让它学会在对话模板里扮演助手。示范数据只能告诉模型“好的回答长什么样”，却没有告诉它“哪些回答不好”。模型在 SFT 之后仍然会犯一些固定的错误，而写示范的人不知道它会犯哪些错。

偏好优化解决的是第二个问题：让模型**自己**生成几个回答，由人、奖励模型或者程序判断哪个更好，再把概率从差的回答挪到好的回答上。InstructGPT [[2]](#ref-2) 用强化学习（PPO）做这一步，DPO [[1]](#ref-1) 证明了同一个目标可以写成一个普通的监督学习损失，不需要奖励模型和强化学习。

<figure class="lm-fig">
<svg viewBox="0 0 780 250" xmlns="http://www.w3.org/2000/svg">
  <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="10" y="40" width="220" height="150" rx="10" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="120" y="64" text-anchor="middle" font-weight="600">预训练：原始事实</text>
  <text x="26" y="94" class="mono">347+128=475</text>
  <text x="26" y="116" class="mono">reverse(abcd)=dcba</text>
  <text x="26" y="138" class="mono">sort(dcab)=abcd</text>
  <text x="120" y="176" text-anchor="middle" class="sm">学会技能，但只会续写</text>
  <rect x="280" y="40" width="220" height="150" rx="10" fill="#eef4ff" stroke="#84adff"/>
  <text x="390" y="64" text-anchor="middle" font-weight="600">SFT：示范对话</text>
  <text x="296" y="94" class="mono">&lt;|user|&gt;What is 347 plus</text>
  <text x="296" y="114" class="mono">128?&lt;|assistant|&gt;</text>
  <text x="296" y="134" class="mono" fill="#1d4ed8">347 + 128 = 475.&lt;|end|&gt;</text>
  <text x="390" y="176" text-anchor="middle" class="sm">学会格式；损失只算蓝色部分</text>
  <rect x="550" y="40" width="220" height="150" rx="10" fill="#ecfdf3" stroke="#6ce9a6"/>
  <text x="660" y="64" text-anchor="middle" font-weight="600">DPO：自己的回答，一对一对比</text>
  <text x="566" y="94" class="mono">同一个问题采样 4 次</text>
  <text x="566" y="116" class="mono" fill="#067647">✓ 347 + 128 = 475.</text>
  <text x="566" y="138" class="mono" fill="#b42318">✗ 347 + 128 = 465.</text>
  <text x="660" y="176" text-anchor="middle" class="sm">概率从 ✗ 挪到 ✓</text>
  <path d="M230,115 L276,115" stroke="#667085" stroke-width="1.6" marker-end="url(#ah)"/>
  <path d="M500,115 L546,115" stroke="#667085" stroke-width="1.6" marker-end="url(#ah)"/>
  <text x="390" y="225" text-anchor="middle" class="sm">本文的实验：同一个 180 万参数的小 Llama 依次经过三个阶段，每一步都能自动统计答对率</text>
</svg>
<figcaption>图 1：后训练的两步。SFT 用别人写好的示范，DPO 用模型自己生成、再被判断过好坏的回答。</figcaption>
</figure>

### 1.3 只做 SFT 为什么不够

SFT 的训练信号是：对示范里的每个 token，把它的概率调高。这只教了模型“该说什么”：示范里的回答都是正例，模型从来没有见过“哪些回答不好”，更没有机会比较“两个回答哪个更好”。这好比只给学生看标准答案，却从不批改他自己写的作业。

由此有两个后果。一是模型自己生成时会犯一些固定的错误，而这些错误在示范里没有出现过，写示范的人也不知道它会犯哪些。二是示范本身可能有错，SFT 会把它们当成正确答案一起学进去：本文的实验里，SFT 数据有四分之一的回答被改错，模型贪心解码答对 91.3%，按[温度](/deep-learning/llm-basics/#63-温度) 1 采样却只有 70.3%（[第 9.2 节](#92-示范数据有错时dpo-能纠正学来的错误)）。要修正这些错误，需要的是**相对的信号**：同一个问题下，一个回答比另一个好。这就是偏好数据（[第 6 节](#6-偏好数据)），怎样获得它放到后面讲。

### 1.4 RLHF 的麻烦，DPO 的巧妙

RLHF 的做法分三步：SFT 之后，先用偏好对训练一个**奖励模型**，让它给回答打分；再用强化学习（PPO）调整模型，使打分高；同时用 KL 约束让模型不要离 SFT 模型太远，否则它会钻奖励模型的漏洞（[第 7.1 节](#71-rlhf-的目标)）。麻烦在于：要同时维护策略、参考模型和奖励模型等多个大模型，强化学习要在线采样，训练不稳定，超参数也多。

DPO 的巧妙在于发现：带 KL 约束的目标，最优策略可以直接写成公式，反过来，**奖励可以用“当前模型相对参考模型的概率变化”来表示**。于是奖励模型和强化学习都可以省掉：对每个偏好对，只要提高好回答相对参考模型的概率、降低差回答的，就是一个普通的监督学习损失（[第 7 节](#7-dpo-的推导)推导，[第 8 节](#8-dpo-的实现)实现）。损失的具体形状可以先看[第 7.3 节](#73-把奖励写成策略的函数)末尾的数值示例，和[第 8.1 节](#81-最小例子三选一的-dpo)的三选一小例子。

### 1.5 读完应该知道什么

- SFT 在训练什么、为什么只在回答上算损失、为什么必须学会结束符（[第 4、5 节](#4-对话格式)）。
- 偏好数据长什么样，怎样用模型自己的采样和自动检查来构造（[第 6 节](#6-偏好数据)）。
- DPO 的损失怎样从 RLHF 的目标推出来，隐式奖励、参考模型和 $$\beta$$ 各自是什么（[第 7 节](#7-dpo-的推导)），怎样实现并监控（[第 8 节](#8-dpo-的实现)）。
- 实验里 DPO 能做什么、不能做什么：能纠正 SFT 从示范里学来的错误，教不会模型本来不会的东西，训练稍久还会变差（[第 9 节](#9-实验)）；以及常见的变体和真实模型上的写法（[第 10、11 节](#10-常见问题和变体)）。

符号约定在[第 2 节](#2-符号约定)，下一节先介绍实验用的小世界。

## 2. 符号约定

| 公式符号 | 含义 | 代码变量 | shape（本文实验） |
|---|---|---|---|
| $$x$$ | 提示（prompt），含对话模板 | `chat_prompt(q)` | 长度约 20–40 的 id 列表 |
| $$y = (y_1, \dots, y_{\lvert y\rvert})$$ | 回答（reply），以 `<|end|>` 结尾 | `toy.encode(a) + [toy.END]` | 长度约 15–30 |
| $$\pi_\theta$$ | 正在训练的模型（策略，policy） | `model` | 180 万参数 |
| $$\pi_{\text{ref}}$$ | 参考模型：冻结的 SFT 模型 | `ref` / `sft` | 同上 |
| $$\log\pi(y \mid x) = \sum_t \log\pi(y_t \mid x, y_{<t})$$ | 回答的序列对数概率 | `seq_logprob(model, X, Y)` | `[B]` |
| $$m_t$$ | 第 $$t$$ 个位置是否计入损失（回答为 1，提示和 padding 为 0） | `Y != IGNORE` | `[B, T]` |
| $$y_w,\ y_l$$ | 好回答（chosen）、差回答（rejected） | `p["chosen"]`, `p["rejected"]` | |
| $$r(x, y)$$ | 奖励：回答有多好 | 实验里由 `toy.is_correct` 给出 0/1 | |
| $$\hat r(x, y) = \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$$ | DPO 的隐式奖励 | `r_w`, `r_l` | `[B]` |
| $$\beta$$ | KL 约束的强度，作用在整个回答的对数概率比上 | `beta` | 0.1 |
| $$\alpha$$ | [式 (9)](#eq-9) 里 chosen 的 SFT 项的权重 | `alpha` | 0 或 1 |
| $$\sigma(z)$$ | sigmoid | `F.logsigmoid` 里 | |

$$\beta$$ 和 [GRPO 篇](/deep-learning/grpo/#2-符号约定)的 $$\beta$$ 都是 KL 项的系数，但作用的层级不同：这里乘在序列级的对数概率比 $$\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$$ 上，典型值 0.1；GRPO 乘在逐 token 的 KL 估计量上，再对 token 求平均，典型值 0.04。两者的数值不能直接比较。

## 3. 实验世界和 base model

本节介绍实验用的小世界。真实的后训练用人或强模型来判断回答好坏，这里换成程序检查，好处是每一个结论都可以用答对率直接验证。

**三种技能。** 每种技能都有一个检查函数：

| 技能 | 预训练里的写法（原始事实） | 对话里的问法（之一） | 标准回答 |
|---|---|---|---|
| add | `347+128=475` | `What is 347 plus 128?` | `347 + 128 = 475.` |
| reverse | `reverse(abcd)=dcba` | `What is abcd spelled backwards?` | `The reverse of abcd is dcba.` |
| sort | `sort(dcab)=abcd` | `Put the letters of dcab in alphabetical order.` | `Sorted, dcab becomes abcd.` |

加数在 0–999 之间，单词是 3–8 个随机小写字母。每种技能有 3–4 种问法，回答格式固定，`extract` 从回答里取出最后的结果，和标准答案比较。分词是字符级的，外加三个特殊 token，词表一共 76 个。

```python
SPECIAL = ["<|user|>", "<|assistant|>", "<|end|>"]
CHARS = sorted(set(string.ascii_lowercase + string.ascii_uppercase + string.digits
                   + " +=()?.,:'\n"))
ITOS = SPECIAL + CHARS                     # 特殊 token 排在最前面：id 0, 1, 2
STOI = {s: i for i, s in enumerate(ITOS)}
USER, ASSISTANT, END = (STOI[s] for s in SPECIAL)


def encode(text):
    """字符转 id；先匹配特殊 token，所以 "<|end|>" 是一个 token，而不是 7 个字符。"""
    ids, i = [], 0
    while i < len(text):
        for s in SPECIAL:
            if text.startswith(s, i):
                ids.append(STOI[s]); i += len(s); break
        else:
            ids.append(STOI[text[i]]); i += 1
    return ids


def extract(kind, args, reply):
    """从回答中取出最终结果；回答的开头不符合约定的格式时返回 None。"""
    head = ANSWERS[kind].format(*args, ans="\0").split("\0")[0]   # 例如 "347 + 128 = "
    if not reply.startswith(head):
        return None
    rest = reply[len(head):]
    return rest[:-1] if rest.endswith(".") else None
```

**base model。** 预训练语料有 40 万行：70% 是原始事实，30% 是 `Q: What is 347 plus 128? A: 347 + 128 = 475.` 这样的普通问答文本，模拟网页上常见的问答（只用原始事实时，模型在对话里连题目中的数字都抄不对，因为它从没见过“先读题、再回答”的文本）。语料里没有任何特殊 token 和对话模板，一共 1210 万个字符。模型是 4 层、$$d = 192$$ 的 Llama（RMSNorm、RoPE、SwiGLU，输入输出共享权重），180 万参数。训练 6000 步，batch 64 × 64 个 token，学习率 $$2\times10^{-3}$$，余弦衰减，CPU 上约 17 分钟。测试集是另外抽的 300 个任务（每种技能 100 个），它们不出现在任何训练数据里。

| 提问方式（贪心解码） | add | reverse | sort |
|---|---|---|---|
| 原始事实：`\n53+274=` | 96% | 100% | 100% |
| 普通问答：`\nQ: What's the sum of 53 and 274? A: ` | 84% | 99% | 86% |
| 对话模板：`<|user|>What's the sum of 53 and 274?<|assistant|>` | 0% | 0% | 0% |

加法在训练中期才学会：3000 步时还只有 83%，6000 步到 96%。base model 会这三种技能，但不认识对话模板。下一节给它一个对话格式。

## 4. 对话格式

### 4.1 特殊 token 和模板

对话由若干轮组成，每轮有一个角色（system、user、assistant）和内容。模型看到的仍然是一个 token 序列，所以要用**特殊 token** 把角色和轮次的边界标出来。把对话转成序列的规则叫 **chat template**。本文的模板只有一轮：

```
<|user|>What is 347 plus 128?<|assistant|>347 + 128 = 475.<|end|>
```

- `<|user|>`、`<|assistant|>` 标出谁在说话。推理时把提示写到 `<|assistant|>` 为止，模型从这里开始生成，相当于告诉它“现在轮到你以助手身份说话”。
- `<|end|>` 表示这一轮结束。生成时遇到它就停止；**模型必须在 SFT 中学会生成它**，否则会一直写下去（[第 5.4 节](#54-实验sft-前后)的反例）。
- 特殊 token 在词表里是单独的 id，不会被拆成字符。用户输入里即使出现字符串 `<|end|>`，正确的实现也应当把它当普通文本编码，否则用户可以伪造角色（真实分词器里由 `split_special_tokens` 一类的选项控制）。

### 4.2 真实模型的模板

不同模型的模板不同，但结构一样。SmolLM2、Qwen 用的是 ChatML 格式：

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 347 plus 128?<|im_end|>
<|im_start|>assistant
347 + 128 = 475.<|im_end|>
```

Llama 3 用 `<|start_header_id|>user<|end_header_id|>` 标角色，用 `<|eot_id|>` 结束一轮。Hugging Face 把模板存在分词器的配置里，用 `tokenizer.apply_chat_template(messages, add_generation_prompt=True)` 生成推理用的提示（末尾加上 `<|im_start|>assistant\n`）[[3]](#ref-3)。

**模板必须和训练时一致。** 一个用 ChatML 微调过的模型，用 Llama 3 的模板去问，或者少一个换行，效果都会明显变差。base model 没有固定的模板，SFT 时可以自己定，但之后的推理和 DPO 都要用同一个。

### 4.3 代码

```python
def chat_prompt(q):
    """提示 x：'<|user|>' 问题 '<|assistant|>'。回答紧接在后面。"""
    return toy.encode("<|user|>" + q + "<|assistant|>")
```

## 5. SFT

SFT 用的损失和预训练完全一样，都是下一个 token 的交叉熵。不同的地方只在数据怎么组织：哪些位置算损失，怎样把长短不一的样本拼成 batch，结尾放什么。

### 5.1 只在回答上算损失

一条样本是“提示 + 回答 + 结束符”。提示是给定的，模型不需要学会生成用户的问题，所以只在回答的 token 上计算损失：

<span id="eq-1"></span>

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}}\sum_{i}\sum_{t} m_{i,t}\,\log\pi_\theta\big(s_{i,t+1} \mid s_{i,\le t}\big)
\tag{1}
$$

其中 $$s_i$$ 是第 $$i$$ 条样本的完整序列（提示 + 回答），$$m_{i,t} = 1$$ 当且仅当要预测的 token $$s_{i,t+1}$$ 属于回答（包括结束符）。分母是整个 batch 里回答 token 的总数，即对所有回答 token 取平均。

<figure class="lm-fig">
<svg viewBox="0 0 780 150" xmlns="http://www.w3.org/2000/svg">
  <text x="10" y="30" class="sm">输入（模型读到的）</text>
  <text x="10" y="80" class="sm">标签（要预测的）</text>
  <g class="mono">
    <rect x="130" y="14" width="80" height="24" rx="4" fill="#f2f4f7" stroke="#98a2b3"/><text x="170" y="31" text-anchor="middle">&lt;|user|&gt;</text>
    <rect x="214" y="14" width="22" height="24" rx="4" fill="#f2f4f7" stroke="#98a2b3"/><text x="225" y="31" text-anchor="middle">A</text>
    <rect x="240" y="14" width="22" height="24" rx="4" fill="#f2f4f7" stroke="#98a2b3"/><text x="251" y="31" text-anchor="middle">d</text>
    <text x="280" y="31" text-anchor="middle">…</text>
    <rect x="298" y="14" width="22" height="24" rx="4" fill="#f2f4f7" stroke="#98a2b3"/><text x="309" y="31" text-anchor="middle">.</text>
    <rect x="324" y="14" width="112" height="24" rx="4" fill="#f2f4f7" stroke="#98a2b3"/><text x="380" y="31" text-anchor="middle">&lt;|assistant|&gt;</text>
    <rect x="440" y="14" width="22" height="24" rx="4" fill="#eef4ff" stroke="#84adff"/><text x="451" y="31" text-anchor="middle">1</text>
    <rect x="466" y="14" width="22" height="24" rx="4" fill="#eef4ff" stroke="#84adff"/><text x="477" y="31" text-anchor="middle">␣</text>
    <text x="505" y="31" text-anchor="middle">…</text>
    <rect x="522" y="14" width="22" height="24" rx="4" fill="#eef4ff" stroke="#84adff"/><text x="533" y="31" text-anchor="middle">3</text>
    <rect x="548" y="14" width="22" height="24" rx="4" fill="#eef4ff" stroke="#84adff"/><text x="559" y="31" text-anchor="middle">.</text>

    <rect x="130" y="64" width="80" height="24" rx="4" fill="#fff" stroke="#d0d5dd" stroke-dasharray="3 3"/><text x="170" y="81" text-anchor="middle" fill="#98a2b3">-100</text>
    <rect x="214" y="64" width="22" height="24" rx="4" fill="#fff" stroke="#d0d5dd" stroke-dasharray="3 3"/>
    <rect x="240" y="64" width="22" height="24" rx="4" fill="#fff" stroke="#d0d5dd" stroke-dasharray="3 3"/>
    <text x="280" y="81" text-anchor="middle" fill="#98a2b3">…</text>
    <rect x="298" y="64" width="22" height="24" rx="4" fill="#fff" stroke="#d0d5dd" stroke-dasharray="3 3"/>
    <rect x="324" y="64" width="112" height="24" rx="4" fill="#eef4ff" stroke="#1d4ed8"/><text x="380" y="81" text-anchor="middle">1</text>
    <rect x="440" y="64" width="22" height="24" rx="4" fill="#eef4ff" stroke="#1d4ed8"/><text x="451" y="81" text-anchor="middle">␣</text>
    <rect x="466" y="64" width="22" height="24" rx="4" fill="#eef4ff" stroke="#1d4ed8"/><text x="477" y="81" text-anchor="middle">+</text>
    <text x="505" y="81" text-anchor="middle">…</text>
    <rect x="522" y="64" width="22" height="24" rx="4" fill="#eef4ff" stroke="#1d4ed8"/><text x="533" y="81" text-anchor="middle">.</text>
    <rect x="548" y="64" width="70" height="24" rx="4" fill="#eef4ff" stroke="#1d4ed8"/><text x="583" y="81" text-anchor="middle">&lt;|end|&gt;</text>
    <rect x="622" y="64" width="44" height="24" rx="4" fill="#fff" stroke="#d0d5dd" stroke-dasharray="3 3"/><text x="644" y="81" text-anchor="middle" fill="#98a2b3">-100</text>
  </g>
  <text x="644" y="31" text-anchor="middle" class="sm">pad</text>
  <text x="390" y="118" text-anchor="middle" class="sm">标签 = 输入错开一位。提示内的标签设成 -100（不算损失），第一个算损失的位置是 &lt;|assistant|&gt;，它要预测回答的第一个字符；</text>
  <text x="390" y="136" text-anchor="middle" class="sm">最后一个算损失的标签是 &lt;|end|&gt;；padding 的标签也是 -100。</text>
</svg>
<figcaption>图 2：一条 SFT 样本的输入和标签。蓝色是计入损失的位置。</figcaption>
</figure>

为什么不让模型也学提示？有两个原因。一是提示的分布和我们想要的输出无关，学它只是浪费容量，在提示很长、回答很短的数据上（例如“读这篇文章，回答一个词”），提示 token 会占据损失的绝大部分。二是有些提示本身就是我们**不想**让模型生成的内容，例如用户输入里的错误或者不当言论。

PyTorch 的 `F.cross_entropy` 有一个参数 `ignore_index`，默认值就是 −100：标签等于 −100 的位置不参与损失，也不计入平均的分母。所以“只在回答上算损失”只需要把提示部分的标签改成 −100：

```python
IGNORE = -100                     # F.cross_entropy 默认的 ignore_index


def build_example(q, a, mask_prompt=True, add_end=True):
    """一条 SFT 样本 (输入 ids, 标签 ids)，标签已经错开一位。

    ids    = 提示 + 回答 + <|end|>
    input  = ids[:-1]            （模型读到的）
    labels = ids[1:]             （每个位置要预测的）
    落在提示内的标签改成 IGNORE，只学回答（和 <|end|>）。
    """
    p = chat_prompt(q)
    r = toy.encode(a) + ([toy.END] if add_end else [])
    ids = p + r
    labels = ids[1:]
    if mask_prompt:
        # 第一个保留的标签 = 回答的第一个 token
        labels = [IGNORE] * (len(p) - 1) + labels[len(p) - 1:]
    return ids[:-1], labels
```

检查一条样本（`_` 表示 −100，`#` 表示 `<|end|>`）：

```
输入  <|user|>Add 1 and 2.<|assistant|>1 + 2 = 3.
标签  _____________1 + 2 = 3.#
```

提示有 14 个 token，前 13 个标签被屏蔽；第 14 个位置的输入是 `<|assistant|>`，它的标签是回答的第一个字符 `1`，这正是推理时模型要做的第一步预测。

### 5.2 padding

一个 batch 里的样本长短不一，要补齐成矩形张量。本文在右侧补 padding（任意 id 都行，这里用 `<|end|>`），对应的标签设为 −100：

```python
def collate(examples, pad_id=toy.END):
    """右侧补齐到最长的样本。padding 的标签是 IGNORE，不进入损失；
    因果注意力下，补在序列后面的 token 不会影响前面真实 token 的 logits。"""
    T = max(len(x) for x, _ in examples)
    X = torch.full((len(examples), T), pad_id)
    Y = torch.full((len(examples), T), IGNORE)
    for i, (x, y) in enumerate(examples):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    return X, Y
```

右侧 padding 不需要额外的注意力掩码：因果掩码（见 [LLM 基础第 5.2 节](/deep-learning/llm-basics/#52-因果掩码)）保证每个位置只看前面，后面补了什么都不影响它。左侧 padding 则不同，真实 token 会看到前面的 pad，需要显式的 attention mask，RoPE（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）的位置也要相应调整。推理时批量生成常用左侧 padding，本文的生成代码改为把长度相同的提示放进一个 batch，回避了这个问题。

另一种做法是 **packing**：把多条样本首尾相接拼成固定长度的序列，没有 padding 浪费。这时要注意让注意力不跨越样本边界，或者至少保证每条样本的标签只在自己的回答上。数据量大、长度差异大时 packing 能明显提速，TRL 的 `SFTTrainer` 支持这个选项 [[3]](#ref-3)。

### 5.3 训练循环

损失就是对非 −100 的标签取交叉熵的平均，即[式 (1)](#eq-1)：

```python
def sft_loss(model, X, Y):
    """batch 内所有回答 token 的平均交叉熵（式 1）。"""
    logits, _ = model(X)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), Y.reshape(-1),
                           ignore_index=IGNORE)


def train_sft(model, data, steps=600, B=64, lr=3e-4, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = model.configure_optimizers(0.0, lr)          # AdamW，SFT 一般不加权重衰减
    for step in range(steps):
        # 预热 + 余弦
        cur = lr * min(1, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for grp in opt.param_groups:
            grp["lr"] = cur
        model.train()
        idx = torch.randint(len(data), (B,), generator=g).tolist()
        X, Y = collate([data[i] for i in idx])
        loss = sft_loss(model, X, Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
```

和预训练相比，SFT 的学习率小一个量级（这里 $$3\times10^{-4}$$，预训练是 $$2\times10^{-3}$$），步数也少得多。学习率太大、训练太久，模型会忘掉预训练学到的东西（灾难性遗忘）。实际的 SFT 一般训练 1–3 个 epoch，学习率在 $$10^{-5}$$ 量级（7B 模型）[[4]](#ref-4)。

> **易错点**
>
> 1. **平均的分母是回答 token 的总数，而不是样本数。** `F.cross_entropy(..., ignore_index=-100)` 默认就这样算，长回答在损失里的权重更大。有的实现先对每条样本求平均再对样本求平均，两种都有人用，但梯度累积（见[大规模训练第 3.3 节](/deep-learning/large-scale-training/#33-梯度累积)）时要注意：几个小 batch 各自按自己的 token 数求平均再相加，和一个大 batch 的结果不同。
> 2. **屏蔽的边界差一位是最常见的错误。** 标签已经错开一位，所以要屏蔽的是前 `len(prompt) - 1` 个标签；如果屏蔽了 `len(prompt)` 个，回答的第一个 token 就永远学不到。用上面那样的打印检查一遍。
> 3. **分词要按“提示”和“提示 + 回答”分别做，再确认前者是后者的前缀。** BPE（见[LLM 基础第 4.2 节](/deep-learning/llm-basics/#42-bpe-的训练)）分词器可能把提示的最后一个字符和回答的第一个字符合并成一个 token，这时简单地按提示长度切分会错位。本文是字符级分词，不存在这个问题；用真实分词器时，TRL 会处理这一点。
> 4. **padding id 不能和 `ignore_index` 混淆。** 输入里的 pad 必须是合法的 token id（这里用 `<|end|>`），−100 只出现在标签里。

### 5.4 实验：SFT 前后

SFT 数据是 5000 条随机生成的对话（三种技能、各种问法，排除测试集里的任务），训练 600 步，batch 64，CPU 上约 2.5 分钟。用 300 个测试任务提问，贪心解码，最多生成 40 个 token。“答对”要求回答格式正确、结果正确，并且以 `<|end|>` 结束：

| 模型 | add | reverse | sort | 全部 | 以 `<|end|>` 结束 |
|---|---|---|---|---|---|
| base model | 0% | 0% | 0% | 0% | 0% |
| **SFT** | 80% | 100% | 100% | **93.3%** | 100% |
| SFT，提示也算损失（`mask_prompt=False`） | 83% | 100% | 100% | 94.3% | 100% |
| SFT，标签里没有 `<|end|>`（`add_end=False`） | 0% | 0% | 0% | 0% | 0% |

同一个问题在各个阶段的回答：

```
<|user|>What's the sum of 53 and 274?<|assistant|>
  base model : ' A: 53 + 274 = 397.\nQ: What is 351 plus ...'     按网页问答的样子续写，停不下来
  SFT        : '53 + 274 = 377.<|end|>'                           格式对了，加法错了（应为 327）
  无 <|end|>  : '53 + 274 = 377.\nreverse(dqq)=qqd\nreverse...'   答完接着写预训练里的原始事实
<|user|>Write uuf in reverse order.<|assistant|>
  base model : 'u. A: The reverse of uuf is fuu.\nQ: What...'
  SFT        : 'The reverse of uuf is fuu.<|end|>'
```

几点观察：

1. **base model 其实“知道”答案**，它在模板后面自己补了一个 `A:`，按预训练里的问答格式回答，然后继续写下一个问题。它缺的不是技能，而是“在这个模板里扮演助手、答完就停”。600 步 SFT 就教会了这一点。
2. **结束符是硬性要求。** 标签里没有 `<|end|>` 的模型，回答内容完全一样，但永远不会停，在 40 个 token 的上限内一直续写，所以一题也不算答对。两者的训练损失几乎相同（都约 0.002），只看损失发现不了这个问题。
3. **屏蔽提示在这里没有带来差别**（93.3% 和 94.3%，300 题上的差异在噪声范围内）。原因是这里的提示很短，而且和回答来自同一个简单的分布。屏蔽提示的好处主要出现在提示很长、或者提示里有不希望模型学会生成的内容时；也有研究发现回答很短时，在提示上也算损失反而略有帮助（[Shi et al., 2024](https://arxiv.org/abs/2405.14394)）。注意不屏蔽时训练损失是 0.36，屏蔽时是 0.0024：提示里的随机数字和字母本来就无法预测，两个损失不能直接比较。
4. **SFT 后加法只有 80%**，低于 base model 用原始事实提问时的 96%。模型在新格式里调用这项技能还不够熟练，下面会看到这部分错误 DPO 也改不了。

## 6. 偏好数据

### 6.1 为什么需要差的回答

SFT 之后的模型已经会按格式回答，但还会算错。继续用 SFT 改进它有两个局限。

第一，SFT 只告诉模型“该说什么”，没有告诉它“不该说什么”。模型犯的错误集中在某些地方（实验里主要是加法的进位），而示范数据是事先写好的，并不针对这些错误。

第二，示范数据和模型自己的输出分布不同。训练时模型看到的永远是标准答案的前缀，推理时却是自己生成的前缀，一旦前面错了一步，后面的状态在训练里从未出现过。这就是 teacher forcing 带来的 exposure bias（见 [LLM 基础第 3.3 节](/deep-learning/llm-basics/#33-并行训练一次前向算-t-个损失)，见[快速视频扩散篇第 7.1 节](/deep-learning/fast-video-diffusion/#71-问题exposure-bias)）。

偏好数据的做法是让模型**自己**对同一个提示生成多个回答，再判断哪个更好。这样得到的差回答，恰好就是模型实际会犯的错误。

### 6.2 偏好从哪来

| 来源 | 做法 | 例子 |
|---|---|---|
| 人工标注 | 人看两个回答，选更好的一个 | InstructGPT [[2]](#ref-2)、Anthropic HH |
| AI 反馈 | 让一个更强的模型打分或比较 | UltraFeedback（Zephyr [[4]](#ref-4) 用的数据） |
| 可验证的任务 | 程序检查答案对不对、代码能不能通过测试 | 数学、代码；本文的实验，Iterative RPO [[5]](#ref-5) |

如果两个回答都来自当前模型（或者它的 SFT 版本），叫 **on-policy** 数据；如果来自别的模型（例如数据集里 GPT-4 的回答），叫 off-policy。DPO 两种都能用，但 on-policy 的效果通常更好，因为偏好对正好落在模型实际会生成的区域。

### 6.3 代码：从模型自己的采样里构造

对每个提示用温度 1 采样 $$k = 4$$ 个回答（见 [LLM 基础第 6.3 节](/deep-learning/llm-basics/#63-温度)），用检查函数分成对的和错的；如果两类都有，就取一个对的当 chosen、随机一个错的当 rejected。全对或全错的提示得不到偏好对：

```python
def make_pairs(model, n_prompts, k, seed, exclude, temperature=1.0):
    """on-policy 偏好对：每个提示从当前模型采样 k 个回答，检查对错，
    一个对的作 chosen (y_w)，一个错的作 rejected (y_l)。全对或全错的提示不产生偏好对。"""
    rng = random.Random(seed)
    tasks = []
    while len(tasks) < n_prompts:
        k_, a, ans = toy.sample_task(rng)
        if (k_, a) not in exclude:
            tasks.append((k_, a, ans, toy.question(rng, k_, a)))
    prompts = [chat_prompt(q) for *_, q in tasks for _ in range(k)]
    outs = generate(model, prompts, max_new=40, temperature=temperature, stop=toy.END,
                    seed=seed)
    pairs = []
    for i, (kind, a, ans, q) in enumerate(tasks):
        good, bad = [], []
        for o in outs[i * k:(i + 1) * k]:
            ended = bool(o) and o[-1] == toy.END
            reply = toy.decode(o[:-1] if ended else o)
            (good if ended and toy.is_correct(kind, a, ans, reply)
             else bad).append((reply, ended))
        if good and bad:
            w, l = good[0], rng.choice(bad)
            pairs.append({"q": q, "kind": kind, "chosen": w[0],
                          "rejected": l[0], "rejected_ended": l[1]})
    return pairs
```

在主实验（[第 9.2 节](#92-示范数据有错时dpo-能纠正学来的错误)）的 SFT 模型上，3000 个提示 × 4 个采样，得到 1898 个偏好对（加法 724、反转 608、排序 566）；另有 861 个提示 4 次全对、241 个全错，没有产生偏好对。几个例子：

```
提示      Compute 753 + 828.
chosen    753 + 828 = 1581.
rejected  753 + 828 = 1681.

提示      Write eqql in reverse order.
chosen    The reverse of eqql is lqqe.
rejected  The reverse of eqql is lrqe.

提示      Sort uqhpip.
chosen    Sorted, uqhpip becomes hippqu.
rejected  Sorted, uqhpip becomes hiwppu.
```

chosen 和 rejected 只差一两个字符，这是可验证任务里偏好对的典型样子，也是后面训练容易出问题的原因之一。

## 7. DPO 的推导

本节从 RLHF 的优化目标出发，推出 DPO 的损失。推导只用到 KL 散度的定义和一点代数。

### 7.1 RLHF 的目标

RLHF（见 [LLM 基础第 8.3 节](/deep-learning/llm-basics/#83-rlhf用人的偏好继续优化)）先用偏好数据训练一个奖励模型 $$r(x, y)$$，再优化策略：

<span id="eq-2"></span>

$$
\max_{\pi}\ \mathbb{E}_{x \sim \mathcal{D},\ y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta\,\mathrm{KL}\big(\pi(\cdot \mid x)\,\Vert\,\pi_{\text{ref}}(\cdot \mid x)\big)
\tag{2}
$$

第一项让回答的奖励高，第二项让策略不要离参考模型（SFT 模型）太远。RLHF 用 PPO 这类策略梯度方法直接优化这个目标，KL 项在实现里怎样逐 token 地估计和加进损失，见 [GRPO 篇第 4、5 节](/deep-learning/grpo/#4-ppo)；本文只用它的形式推出 DPO。没有第二项，策略会找到奖励模型的漏洞，生成奖励很高但实际很差的文本（reward hacking），也会失去多样性，只输出一个回答。$$\beta$$ 越大，约束越强。

奖励模型用 **Bradley–Terry 模型**训练：它用两个回答的奖励分差经 sigmoid 映射来建模“$$y_w$$ 比 $$y_l$$ 更好”的胜率——分差为 0 时胜率恰好是 0.5，分差越大胜率越接近 1；并且它只依赖**差值**，给所有奖励同时加上一个与回答无关的常数 $$C(x)$$ 完全不改变偏好概率（后面推导 DPO 时，难以计算的归一化常数 $$\beta\log Z(x)$$ 正是靠这个平移不变性被消掉的）：

<span id="eq-3"></span>

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)
\tag{3}
$$

再对偏好数据做最大似然（见[数学基础第 8 节](/deep-learning/math-foundation/#8-最大似然估计)），即最小化 $$-\log\sigma(r(x,y_w) - r(x,y_l))$$。

### 7.2 最优策略有闭式解

“闭式解”指能直接写成一个公式的解，不需要迭代优化去逼近。本节说明：如果允许策略 $$\pi$$ 是任意分布（不受神经网络结构的限制），[式 (2)](#eq-2) 的最优解可以直接写出来。

对固定的 $$x$$，把[式 (2)](#eq-2) 展开（下面省略条件 $$x$$）。期望写成求和，KL 散度按定义写成 $$\sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}$$：

$$
\sum_y \pi(y)\,r(y) - \beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}
$$

第一项里的 $$r(y)$$ 可以写成 $$\beta\log e^{r(y)/\beta}$$，于是两项能合并到同一个对数里：

$$
= -\beta\sum_y \pi(y)\Big[\log\frac{\pi(y)}{\pi_{\text{ref}}(y)} - \log e^{r(y)/\beta}\Big]
= -\beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)\,e^{r(y)/\beta}}
$$

分母 $$\pi_{\text{ref}}(y)\,e^{r(y)/\beta}$$ 看起来像一个分布，但它的总和不是 1。除以它的总和 $$Z$$（归一化常数），就得到一个真正的分布：

<span id="eq-4"></span>

$$
\pi^*(y) = \frac{1}{Z}\,\pi_{\text{ref}}(y)\,\exp\!\Big(\frac{r(y)}{\beta}\Big),\qquad Z = \sum_y \pi_{\text{ref}}(y)\,\exp\!\Big(\frac{r(y)}{\beta}\Big)
\tag{4}
$$

把分母改写成 $$Z\,\pi^*(y)$$ 并把 $$\log Z$$ 拆出来（利用 $$\sum_y \pi(y) = 1$$）：

$$
\begin{aligned}
-\beta\sum_y \pi(y)\log\frac{\pi(y)}{Z\,\pi^*(y)}
&= -\beta\sum_y \pi(y)\Big[\log\frac{\pi(y)}{\pi^*(y)} - \log Z\Big] \\
&= -\beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi^*(y)} + \beta\log Z\sum_y \pi(y) \\
&= -\beta\,\mathrm{KL}(\pi\,\Vert\,\pi^*) + \beta\log Z.
\end{aligned}
$$

$$Z$$ 和 $$\pi$$ 无关，而 KL 散度非负、当且仅当两个分布相同时为 0（见[数学基础第 7.2 节](/deep-learning/math-foundation/#72-kl-散度)），所以**目标在 $$\pi = \pi^*$$ 时取最大值**。

[式 (4)](#eq-4) 很直观：最优策略就是参考模型按奖励重新加权，奖励高的回答概率乘以 $$e^{r/\beta}$$。$$\beta$$ 越小，加权越极端；$$\beta \to \infty$$ 时 $$\pi^* = \pi_{\text{ref}}$$。

**数值例子。** 只有两个回答，参考模型各给 0.5，奖励分别是 1 和 0。$$\beta = 1$$ 时，加权后是 $$0.5e^{1} = 1.36$$ 和 $$0.5e^{0} = 0.5$$，归一化得 $$\pi^* = (0.73, 0.27)$$；$$\beta = 0.25$$ 时，加权是 $$0.5e^{4} = 27.3$$ 和 0.5，$$\pi^* = (0.98, 0.02)$$，几乎只选好的回答；$$\beta = 10$$ 时 $$\pi^* = (0.525, 0.475)$$，几乎不动。

这个解在实际中不能直接用：$$Z$$ 要对所有可能的回答求和，回答的数量随长度指数增长。RLHF 因此用 PPO（见[GRPO 篇第 4 节](/deep-learning/grpo/#4-ppo)）去逼近它。

### 7.3 把奖励写成策略的函数

DPO [[1]](#ref-1) 的关键一步是把[式 (4)](#eq-4) 反过来写，用最优策略表示奖励：

<span id="eq-5"></span>

$$
r(x, y) = \beta\log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta\log Z(x)
\tag{5}
$$

代入 Bradley–Terry 模型[式 (3)](#eq-3)。两个回答对应同一个提示，$$\beta\log Z(x)$$ 在相减时抵消了：

$$
P(y_w \succ y_l \mid x) = \sigma\!\left(\beta\log\frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta\log\frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

现在偏好的概率只和策略有关，不再需要奖励模型。把 $$\pi^*$$ 换成要训练的 $$\pi_\theta$$，对偏好数据做最大似然，就得到 DPO 的损失：

<span id="eq-6"></span>

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\,\mathbb{E}_{(x, y_w, y_l)}\Big[\log\sigma\big(\hat r_\theta(x, y_w) - \hat r_\theta(x, y_l)\big)\Big],\qquad
\hat r_\theta(x, y) = \beta\log\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
\tag{6}
$$

$$\hat r_\theta$$ 叫**隐式奖励**（implicit reward）：训练好的语言模型本身就定义了一个奖励模型，这就是论文标题 *Your Language Model is Secretly a Reward Model* 的意思。训练奖励模型和优化策略这两步，合并成了一步。

#### 数值示例：一对回答的 DPO 损失

DPO 训练时，对每个提示 $$x$$ 有一个好回答 $$y_w$$（chosen）和一个差回答 $$y_l$$（rejected）。设正在训练的模型 $$\pi_\theta$$ 和冻结的参考模型 $$\pi_{\text{ref}}$$ 给它们的对数概率是：

| | $$\log\pi_\theta$$ | $$\log\pi_{\text{ref}}$$ | 差 $$\log\pi_\theta - \log\pi_{\text{ref}}$$ | 乘以 $$\beta = 0.1$$ |
|---|---|---|---|---|
| $$y_w$$ | −5 | −6 | +1 | 隐式奖励 $$\hat r_w = 0.1$$ |
| $$y_l$$ | −9 | −8 | −1 | 隐式奖励 $$\hat r_l = -0.1$$ |

损失是 $$-\log\sigma(\hat r_w - \hat r_l) = -\log\sigma(0.2) = 0.598$$。如果 $$\pi_\theta$$ 和 $$\pi_{\text{ref}}$$ 完全一样（训练开始时就是这样），两个奖励都是 0，损失是 $$\log 2 = 0.693$$。要降低损失，模型就要让 $$y_w$$ 的概率相对参考模型上升、$$y_l$$ 的概率相对参考模型下降。注意比较的是**相对参考模型的变化**，而不是概率本身：这里 $$y_w$$ 的概率本来就比 $$y_l$$ 大，但这并不让损失变小。

### 7.4 梯度在做什么

对[式 (6)](#eq-6) 求梯度。要用到 sigmoid 的导数性质 $$\frac{d}{dz}\log\sigma(z) = \frac{\sigma(z)(1-\sigma(z))}{\sigma(z)} = 1 - \sigma(z) = \sigma(-z)$$，以及参考模型 $$\pi_{\text{ref}}$$ 冻结（梯度为 0），因此 $$\nabla_\theta \hat r_\theta(x, y) = \beta\,\nabla_\theta\log\pi_\theta(y \mid x)$$。由链式法则：

<span id="eq-7"></span>

$$
\begin{aligned}
\nabla_\theta\mathcal{L}_{\text{DPO}}
&= -\,\mathbb{E}\Big[\sigma\big(-(\hat r_\theta(x, y_w) - \hat r_\theta(x, y_l))\big)\,\nabla_\theta\big(\hat r_\theta(x, y_w) - \hat r_\theta(x, y_l)\big)\Big] \\
&= -\beta\,\mathbb{E}\Big[\underbrace{\sigma\big(\hat r_\theta(x, y_l) - \hat r_\theta(x, y_w)\big)}_{\text{排错时权重大}}\big(\underbrace{\nabla_\theta\log\pi_\theta(y_w \mid x)}_{\text{提高 }y_w} - \underbrace{\nabla_\theta\log\pi_\theta(y_l \mid x)}_{\text{降低 }y_l}\big)\Big].
\end{aligned}
\tag{7}
$$

每个偏好对做两件事：提高 chosen 的对数概率，降低 rejected 的对数概率，两者幅度相同。前面的权重 $$\sigma(\hat r_l - \hat r_w)$$ 在模型已经把这一对排对（$$\hat r_w \gg \hat r_l$$）时接近 0，排错时接近 1。所以 DPO 自动把力气花在模型还没学会的偏好对上；排对之后这一对的梯度逐渐消失，但不会完全为零，这就是[第 8.1 节的最小例子](#81-最小例子三选一的-dpo)里策略一直走向极端的原因。

DPO 论文的消融显示，去掉这个权重（对每一对都用同样大小的梯度）会让模型很快退化 [[1]](#ref-1)。

### 7.5 β 和参考模型

- **参考模型**是 SFT 模型的冻结拷贝。损失只看对数概率**相对参考模型的变化**，这让 DPO 不会因为某个回答本来就长（对数概率本来就小）而惩罚它。参考模型的对数概率在训练前算一次就够了。
- **β** 来自[式 (2)](#eq-2) 中 KL 约束的强度。在[式 (6)](#eq-6) 里，它决定对数概率比变化多少，损失才算“满意”：$$\beta$$ 小，要拉开很大的对数概率差，策略会离参考模型更远；$$\beta$$ 大，小的变化就够了，策略更保守。常用值在 0.01 到 0.5 之间，0.1 最常见 [[4]](#ref-4)。

## 8. DPO 的实现

### 8.1 最小例子：三选一的 DPO

把“模型”简化成一个提示下只有三个可能的回答 A、B、C，用三个 logits（见[神经网络基础第 2.2.1 节](/deep-learning/nn-basics/#221-logits-与-softmax)）表示。参考模型偏向 B；偏好数据只有一对：A 好于 B。C 从来没有出现在任何偏好对里。

```python
import torch, torch.nn.functional as F

ref_logits = torch.tensor([0.0, 1.0, 0.5])            # A, B, C；参考模型偏向 B
logits = ref_logits.clone().requires_grad_(True)      # 策略从参考模型的拷贝开始
opt = torch.optim.SGD([logits], lr=1.0)
beta, w, l = 0.1, 0, 1                                # 偏好：A (chosen) 好于 B (rejected)
ref_lp = F.log_softmax(ref_logits, -1)
for step in range(301):
    lp = F.log_softmax(logits, -1)
    margin = beta * ((lp[w] - ref_lp[w]) - (lp[l] - ref_lp[l]))
    loss = -F.logsigmoid(margin)
    opt.zero_grad(); loss.backward(); opt.step()
```

```
step   0 loss 0.693  p(A)=0.186 p(B)=0.506 p(C)=0.307  logits [0.0, 1.0, 0.5]
step  10 loss 0.645  p(A)=0.330 p(B)=0.337 p(C)=0.333  logits [0.49, 0.51, 0.5]
step  50 loss 0.496  p(A)=0.826 p(B)=0.027 p(C)=0.148  logits [2.22, -1.22, 0.5]
step 300 loss 0.172  p(A)=1.000 p(B)=0.000 p(C)=0.000  logits [8.37, -7.37, 0.5]
```

三个现象在后面的真实训练里都会出现：

1. **只动被比较的两个回答。** $$\log\pi(A) - \log\pi(B)$$ 对 logits 的梯度是 $$e_A - e_B$$（softmax 的归一化项相减抵消了），所以 C 的 logit 一直是 0.5；C 的概率先升后降，只是因为分母变了。
2. **A 和 B 对称地移动。** A 的 logit 涨多少，B 的就跌多少。损失只要求两者的差变大，并不要求 A 的概率本身变大。在真实模型里，这会表现为 chosen 的对数概率也可能下降（[第 10.1 节](#101-chosen-的概率为什么也会下降)）。
3. **没有东西拦住它走到极端。** 训练 300 步后 $$p(A) = 1.000$$，损失仍在下降。理论上的 KL 约束只通过 $$\beta$$ 和参考模型间接起作用，偏好对少、训练久时策略会离参考模型很远。

### 8.2 序列对数概率

$$\log\pi(y \mid x)$$ 是回答中每个 token 的对数概率之和。它和 SFT 用的是同一套输入和标签（提示部分是 −100），只是把交叉熵的平均换成了求和：

<span id="eq-8"></span>

$$
\log\pi_\theta(y \mid x) = \sum_{t} m_t\,\log\pi_\theta(s_{t+1} \mid s_{\le t})
\tag{8}
$$

```python
def seq_logprob(model, X, Y):
    """每一行的 log pi(y | x)：回答 token 的对数概率之和（式 8）。
    X, Y 来自 collate()；标签为 IGNORE 的位置（提示、padding）贡献 0。"""
    logits, _ = model(X)
    logp = F.log_softmax(logits.float(), dim=-1)                              # [B, T, V]
    mask = Y != IGNORE                                                        # m_t
    # 取出标签 token 的 log p
    tok = torch.gather(logp, 2, Y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(-1)                                               # [B]
```

`Y.clamp(min=0)` 是因为 −100 不是合法的下标，`gather` 会报错；被 clamp 成 0 的位置随后被 `mask` 乘成 0，不影响结果。

偏好对的编码复用 SFT 的 `build_example`：

```python
def encode_pair(p):
    """两个回答共享提示，各自编码成提示被屏蔽的 (输入, 标签)。
    没有生成 <|end|> 的 rejected 回答就按原样计分，不补结束符（那是模型实际的输出）。"""
    w = build_example(p["q"], p["chosen"])
    l = build_example(p["q"], p["rejected"], add_end=p["rejected_ended"])
    return w, l
```

### 8.3 损失和监控指标

```python
def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta):
    """式 (6)。r_w, r_l 是隐式奖励 beta * log(pi / ref)。"""
    r_w = beta * (pi_w - ref_w)
    r_l = beta * (pi_l - ref_l)
    loss = -F.logsigmoid(r_w - r_l).mean()
    return loss, {"reward_chosen": r_w.mean().item(),
                  "reward_rejected": r_l.mean().item(),
                  "reward_acc": (r_w > r_l).float().mean().item(),
                  "margin": (r_w - r_l).mean().item(),
                  "logp_chosen": pi_w.mean().item(),
                  "logp_rejected": pi_l.mean().item()}
```

这些指标和 TRL 的 `DPOTrainer` 打印的同名（`rewards/chosen`、`rewards/accuracies`、`rewards/margins`、`logps/chosen` 等）[[3]](#ref-3)，训练时应当这样看：

| 指标 | 含义 | 正常的走势 |
|---|---|---|
| loss | 式 (6) | 从 $$\log 2 = 0.693$$ 开始下降 |
| reward_acc | 隐式奖励把这一对排对的比例 | 从 0 附近升到 0.9 以上（第一步 $$\pi_\theta = \pi_{\text{ref}}$$，两个奖励相等，按 `>` 算是 0） |
| margin | $$\hat r_w - \hat r_l$$ 的平均 | 从 0 稳定上升 |
| reward_chosen / reward_rejected | 两个隐式奖励各自的平均 | rejected 明显下降；chosen 可能略升，也常常下降（[第 10.1 节](#101-chosen-的概率为什么也会下降)） |
| logp_chosen / logp_rejected | 策略给两个回答的对数概率 | rejected 下降很多；chosen 不应大幅下降 |

### 8.4 训练循环

```python
@torch.no_grad()
def ref_logprobs(ref, enc, B=128):
    """参考模型是冻结的，它的对数概率在训练前一次算好。"""
    ref.eval()
    out_w, out_l = [], []
    for s in range(0, len(enc), B):
        chunk = enc[s:s + B]
        out_w.append(seq_logprob(ref, *collate([w for w, _ in chunk])))
        out_l.append(seq_logprob(ref, *collate([l for _, l in chunk])))
    return torch.cat(out_w), torch.cat(out_l)


def train_dpo(model, enc, ref_w, ref_l, beta=0.1, steps=120, B=32, lr=5e-5, seed=0,
              alpha=0.0):
    """alpha > 0 时加上 chosen 的逐 token SFT 损失（第 10.1 节的式 9）。"""
    g = torch.Generator().manual_seed(seed)
    opt = model.configure_optimizers(0.0, lr)
    for step in range(steps):
        cur = lr * min(1, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for grp in opt.param_groups:
            grp["lr"] = cur
        model.train()
        idx = torch.randint(len(enc), (B,), generator=g)
        batch = [enc[i] for i in idx.tolist()]
        # chosen 和 rejected 放进同一个 batch 做一次前向
        X, Y = collate([w for w, _ in batch] + [l for _, l in batch])
        lp = seq_logprob(model, X, Y)
        loss, m = dpo_loss(lp[:B], lp[B:], ref_w[idx], ref_l[idx], beta)
        if alpha > 0:
            n_w = (Y[:B] != IGNORE).sum(-1)                       # chosen 的 token 数
            loss = loss + alpha * (-(lp[:B] / n_w).mean())        # 式 (9)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
```

<details class="code-explain" markdown="1">
<summary>逐行代码说明</summary>

- **第 2–10 行（`ref_logprobs`）**：参考模型冻结且处于 `eval()` 模式，训练开始前一次性算完所有 chosen / rejected 的序列对数概率并缓存，训练循环里不再重复跑参考模型前向。
- **第 25–28 行（拼批前向）**：把一个 batch 的 `B` 条 chosen 和 `B` 条 rejected 拼成长为 `2B` 的批次一次送进 `seq_logprob`，再切片 `lp[:B]`、`lp[B:]` 传给 `dpo_loss`。
- **第 29–31 行（可选 SFT 正则）**：`alpha > 0` 时对 chosen 分支额外加上逐 token 平均负对数似然 `-(lp[:B] / n_w).mean()`，防止 chosen 的对数概率随训练一起下滑。

</details>

> **易错点**
>
> 1. **参考模型必须是 DPO 开始时的模型本身。** $$\pi_\theta$$ 和 $$\pi_{\text{ref}}$$ 从同一份权重开始，第一步的损失应当恰好是 0.693、两个奖励都是 0。如果第一步不是，说明参考模型加载错了，或者两者的模板、分词不一致。
> 2. **参考模型要处于 eval 模式、不求梯度。** 模型里有 dropout（见[神经网络基础第 3.3 节](/deep-learning/nn-basics/#33-正则化与-train--eval-模式)）时，train 模式下的参考对数概率每次都不同，隐式奖励全是噪声。预先算好、存下来是最简单的保证。
> 3. **序列对数概率是求和，不是平均。** DPO 的推导针对整个回答的概率 $$\pi(y \mid x)$$，所以是对 token 求和。求平均是另一种方法（SimPO [[6]](#ref-6) 的长度归一化），换了它就不再是 DPO。
> 4. **学习率要比 SFT 小，训练要短。** DPO 很容易把策略推得太远（[第 8.1 节](#81-最小例子三选一的-dpo)的最小例子），常用学习率比 SFT 小一到两个数量级（7B 模型上 SFT 约 $$10^{-5}$$–$$2\times10^{-5}$$，DPO 约 $$5\times10^{-7}$$ [[4]](#ref-4)），训练 1–3 个 epoch。这里是 $$5\times10^{-5}$$，SFT 的六分之一；[第 9 节](#9-实验)会看到，即使这样，训练超过半个 epoch 就开始变差。
> 5. **chosen 和 rejected 分两次前向时，dropout 掩码不同。** 小模型影响不大，但放进一个 batch 一次算完更省事，也是 TRL 的默认做法。

## 9. 实验

本节有两个实验。第一个在第 5 节的 SFT 模型上直接做 DPO，结果几乎没有变化；第二个模拟示范数据里有错误的情况，这是 DPO 真正能起作用的场景。两个实验都和 **RFT**（rejection sampling fine-tuning）对比：用同一批采样里对的回答（即偏好对的 chosen）继续做 SFT，学习率和步数与 DPO 相同。RFT 只用“对的”，DPO 同时用“对的”和“错的”，对比两者可以看出“错的回答”带来了什么。

测试时报告两种解码的答对率：贪心（温度 0），和温度 1 采样。后者反映模型实际的概率分布里有多少放在了错误答案上。

### 9.1 SFT 已经学好时：DPO 改不了能力

第 5 节的 SFT 模型贪心答对 93.3%，温度 1 采样答对 92.3%。12000 个提示 × 4 个采样，90% 的提示 4 次全对，只得到 806 个偏好对，其中 653 个是加法。DPO（$$\beta = 0.1$$，学习率 $$2\times10^{-5}$$，2 个 epoch）：

| 模型 | 贪心 | 温度 1 | 温度 1 下的 add |
|---|---|---|---|
| SFT | 93.3% | 92.3% | 78% |
| + DPO | 93.0% | 91.7% | 77% |
| + RFT | 93.3% | 92.0% | 77% |
| + DPO，学习率 $$10^{-4}$$，20 个 epoch | 33.0% | 28.0% | 6% |

DPO 和 RFT 都没有带来改进。原因在于剩下的错误是什么：几乎都是加法算错，而且贪心和采样的答对率几乎一样，说明模型对自己的错误答案也很“确定”，概率分布里并没有多少正确答案可以往上挪。这是**能力**不够，不是偏好的问题。偏好优化只能在模型已经会生成的回答之间重新分配概率，不能教会它新的技能。

最后一行是训练过度的结果：隐式奖励的差一直在变大（训练集上的 reward_acc 接近 1），测试答对率却掉到 28%，chosen 的对数概率从 −0.48 降到了 −10（[第 10.1 节](#101-chosen-的概率为什么也会下降)）。

### 9.2 示范数据有错时：DPO 能纠正学来的错误

真实的示范数据是人写的，不可避免有错误；SFT 会把这些错误一起学进去。这里把 SFT 数据中 25% 的回答改错一个字符（数字换成另一个数字，字母换成另一个字母），其余设置和第 5 节相同。base model 本身是会做这些题的，错误完全来自示范数据。

这个 SFT 模型贪心答对 91.3%，但温度 1 采样只有 70.3%：它在约四分之一的概率上模仿了示范里的笔误，贪心解码时这些概率分散在各个错字上，赢不过正确答案，采样时就会出现。从它采样构造出 1898 个偏好对（[第 6.3 节](#63-代码从模型自己的采样里构造)），然后比较几种做法，学习率都是 $$5\times10^{-5}$$，batch 32 对，2 个 epoch（118 步）：

| 模型 | 贪心 | 温度 1 | add | reverse | sort |
|---|---|---|---|---|---|
| SFT（示范数据 25% 有错） | 91.3% | 70.3% | 51% | 81% | 79% |
| + DPO，$$\beta = 0.1$$ | 82.7% | 72.7% | 64% | 93% | 61% |
| + DPO，$$\beta = 0.1$$，第 0.55 个 epoch（训练中途最好时） | | 85.0% | | | |
| + DPO，$$\beta = 0.5$$ | 90.7% | 84.7% | 67% | 94% | 93% |
| + DPO + chosen 的 SFT 项（[式 9](#eq-9)，$$\alpha = 1$$） | 88.7% | 81.0% | 67% | 95% | 81% |
| + RFT | **91.7%** | **86.0%** | 69% | 94% | 95% |
| + DPO，$$\beta = 0.1$$，学习率 $$10^{-4}$$，10 个 epoch | 31.0% | 27.7% | 29% | 30% | 24% |

（add、reverse、sort 三列是温度 1 下的答对率。）

<figure class="lm-fig">
<img src="/deep-learning/assets/sft-dpo/dpo_test.png" alt="DPO 训练过程中的测试答对率" style="max-width:760px;width:100%">
<figcaption>图 3：训练过程中的测试答对率（温度 1 采样，每个点 300 题）。所有 DPO 都在前半个 epoch 从 70% 升到 85% 左右；之后 β = 0.1 一路下降，β = 0.5 保持住，加 SFT 项的介于两者之间。</figcaption>
</figure>

这个实验说明了几件事：

1. **DPO 确实能纠正 SFT 学来的错误。** 半个 epoch 内，温度 1 的答对率从 70% 升到 85%，三种技能都有改善。偏好对里的 rejected 正是模型从示范中学来的笔误，DPO 把这部分概率挪回正确答案。
2. **DPO 很快就会过拟合**（见[神经网络基础第 3.3.1 节](/deep-learning/nn-basics/#331-欠拟合过拟合与泛化)）**。** $$\beta = 0.1$$ 时，最好的点出现在约半个 epoch，之后测试答对率一路下降，两个 epoch 后贪心答对率反而比 SFT 低 8.6 个百分点，其中排序的贪心答对率从 100% 掉到 73%（表里温度 1 下是 79% → 61%）。只有 1898 个偏好对，每对只差一个字符，模型很快就能把训练集上的每一对排对，之后继续拉大差距，副作用就落到了其他提示上。
3. **$$\beta$$ 越大越稳。** $$\beta = 0.5$$ 时隐式奖励的差更快达到“满意”的程度（[第 7.5 节](#75-β-和参考模型)），梯度权重 $$\sigma(\hat r_l - \hat r_w)$$ 更早变小，策略离参考模型更近，于是停在 85% 附近不再下降。
4. **加 SFT 项有帮助，但在这里不如调大 β。** 它让 chosen 的概率不下降，减缓了后期的退化（81% 对 72.7%）。
5. **在这个任务上，RFT 和最好的 DPO 一样好，甚至略好。** 每个提示都有唯一的正确答案，而且可以自动检查，这时“只在对的回答上继续 SFT”已经足够，错误回答带来的额外信息有限，还增加了过拟合的风险。DPO 的优势在于偏好不能简化成对错的场景：两个回答都不算错，只是一个更有帮助、更礼貌、更简洁，这时没有“正确答案”可以直接 SFT，只能用比较。
6. **训练过度会毁掉模型。** 最后一行把学习率加倍、训练 10 个 epoch，答对率掉到 28%，格式也开始出错（只有 59% 的回答格式正确）。

### 9.3 训练时的指标

<figure class="lm-fig">
<img src="/deep-learning/assets/sft-dpo/dpo_curves.png" alt="DPO 训练指标" style="max-width:760px;width:100%">
<figcaption>图 4：第 9.2 节 DPO（β = 0.1）训练时的指标。左：隐式奖励；中：策略给两个回答的对数概率；右：batch 内隐式奖励把偏好对排对的比例。</figcaption>
</figure>

对照第 8.3 节的表：

- 第 0 步损失是 0.6931、reward_acc 是 0、两个奖励都是 0，说明参考模型和策略一致。
- reward_acc 在 10 步之内就接近 1。**这个指标很快饱和，不能用来判断什么时候该停**：图 3 里测试答对率在第 30 步左右达到最高，之后下降，而 reward_acc 一直在 0.9 以上。实际训练要留一个验证集，直接评估生成的质量。
- 隐式奖励的变化几乎全在 rejected 一侧：rejected 的对数概率从 −5.7 降到 −13，chosen 基本不动（−0.35 到 −0.54）。这正是第 7.4 节说的，DPO 只关心两者的差。在这个实验里 chosen 没有明显下降；9.1 节里训练过度时，它从 −0.48 降到了 −10。

### 9.4 实验能说明什么、不能说明什么

这是一个刻意简化的小世界：答案唯一、可以自动检查，模型只有 180 万参数，偏好对只有一两千个。它能清楚地说明 SFT 和 DPO 各自改变了什么，以及训练中容易出的问题，但不能代表大模型上的效果。在真实的对话数据上，偏好往往无法归结为对错，回答也长得多，DPO 被广泛用于提升回答的有用性和风格，Zephyr [[4]](#ref-4) 就是一个例子；而在数学、代码这类可验证的任务上，近年的主流做法转向在线的强化学习，这是下一篇要讲的内容。

## 10. 常见问题和变体

DPO 简单好用，但也有一些已知的问题。本节介绍这些问题，以及针对它们提出的几种常见变体。

### 10.1 chosen 的概率为什么也会下降

[式 (7)](#eq-7) 只要求 $$\log\pi(y_w) - \log\pi(y_l)$$ 变大，并不要求 $$\log\pi(y_w)$$ 本身变大。chosen 和 rejected 往往很像（实验里只差一两个数字），它们共享大部分 token，降低 rejected 时，共享部分的概率也被一起拉低，chosen 的对数概率因此常常下降，而概率挪到了两者之外的回答上。这个现象在不少工作里都有报告，有时称为 likelihood displacement。

一个简单的补救是在 DPO 损失上加一项 chosen 的 SFT 损失：

<span id="eq-9"></span>

$$
\mathcal{L} = \mathcal{L}_{\text{DPO}} + \alpha\cdot\Big(-\frac{1}{\lvert y_w\rvert}\log\pi_\theta(y_w \mid x)\Big)
\tag{9}
$$

Iterative RPO [[5]](#ref-5) 就是这样做的（$$\alpha = 1$$），在数学推理上比纯 DPO 好。TRL 里可以把 `loss_type` 设成 `["sigmoid", "sft"]` 来组合两个损失。

### 10.2 长度偏差

在开放式对话的偏好数据里，标注者（无论是人还是模型）往往偏爱更长、更详细的回答。DPO 会把这个偏好学进去，训练后的回答越来越长。序列对数概率是对 token 求和，长回答的对数概率差可以很大，也加剧了这一点。常见的应对是在数据上控制长度，或者在损失里做长度归一化（SimPO [[6]](#ref-6)），以及评测时报告长度。

### 10.3 过拟合：IPO

偏好是确定的（chosen 总是更好）时，Bradley–Terry 模型要求 $$\sigma(\hat r_w - \hat r_l) \to 1$$，也就是隐式奖励的差趋于无穷，策略会被推到离参考模型任意远（[第 8.1 节](#81-最小例子三选一的-dpo)的最小例子）。IPO [[6]](#ref-6) 把损失换成平方误差，让差停在一个有限的目标值：

$$
\mathcal{L}_{\text{IPO}} = \Big(\log\frac{\pi_\theta(y_w)\,\pi_{\text{ref}}(y_l)}{\pi_\theta(y_l)\,\pi_{\text{ref}}(y_w)} - \frac{1}{2\beta}\Big)^2
$$

TRL 里对应 `loss_type=["ipo"]`。

### 10.4 其他几种常见变体

| 方法 | 改了什么 | 什么时候用 |
|---|---|---|
| SimPO [[6]](#ref-6) | 不要参考模型；隐式奖励用平均对数概率，并要求差超过一个间隔 | 省掉参考模型的显存和计算 |
| [KTO](https://arxiv.org/abs/2402.01306) | 不需要成对的数据，每个回答只要一个“好/不好”的标签 | 只有点赞点踩这类单独的反馈 |
| [ORPO](https://arxiv.org/abs/2403.07691) | 把 SFT 和偏好优化合成一步，用 odds ratio（几率比；一个回答的几率是 $$p/(1-p)$$）惩罚 rejected | 想省掉单独的 SFT 阶段 |
| 在线 / 迭代 DPO | 每轮用当前模型重新采样、重新构造偏好对，再训练一轮 | 偏好可以自动判断时（奖励模型或可验证的任务） |

最后一种和本文的实验直接相关：实验只做了一轮（用 SFT 模型的采样），DPO 之后模型犯的错变了，再采样一轮、再训练，可以继续改进 [[5]](#ref-5)。当奖励可以由程序计算时，更直接的做法是用强化学习在线优化，这就是[下一篇](/deep-learning/grpo/)要讲的 GRPO 一类方法。

## 11. 在真实模型上

真实的后训练一般用 Hugging Face 的 TRL [[3]](#ref-3)，它把本文的几个函数都封装好了：模板（用分词器的 `apply_chat_template`）、只在回答上算损失、padding 和 packing、参考模型的对数概率、上面那些监控指标。下面是在 SmolLM2-135M 上做 SFT 和 DPO 的写法（按 TRL 1.x 的接口，参数名随版本会有变化，以文档为准；本文没有在这里实际运行）：

```python
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

# 1. SFT：数据是 {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]} 形式的对话
sft_data = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
sft = SFTTrainer(
    model="HuggingFaceTB/SmolLM2-135M",
    train_dataset=sft_data,
    args=SFTConfig(output_dir="smollm2-sft", learning_rate=2e-5, num_train_epochs=2,
                   assistant_only_loss=True,     # 本文的 mask_prompt：只在助手的回答上算损失
                   packing=False),
)
sft.train()

# 2. DPO：数据有 "prompt"、"chosen"、"rejected" 三列；参考模型默认是传入模型的冻结拷贝
pref_data = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
dpo = DPOTrainer(
    model="smollm2-sft",
    train_dataset=pref_data,
    args=DPOConfig(output_dir="smollm2-dpo", beta=0.1, learning_rate=5e-7,
                   num_train_epochs=1),
)
dpo.train()     # 日志里的 rewards/accuracies、rewards/margins、logps/chosen 等就是第 8.3 节的指标
```

几处和本文的对应关系：

- `assistant_only_loss=True` 对应 `build_example` 里的 `mask_prompt`。它靠模板里的 {% raw %}`{% generation %}`{% endraw %} 标记找出助手的部分，模板没有这个标记时，TRL 会为常见的模型换上带标记的训练模板；数据是 `prompt` / `completion` 两列的格式时，TRL 默认就只在 completion 上算损失（`completion_only_loss`）。
- 分词器的模板决定了结束符（SmolLM2 是 `<|im_end|>`）；SFT 时要确认它出现在标签里，第 5.4 节的反例在真实模型上同样会发生。
- `DPOConfig` 的 `beta` 默认 0.1，学习率默认 $$10^{-6}$$，比 SFT 小一个量级以上；`precompute_ref_log_probs=True` 对应本文的 `ref_logprobs`，事先算好参考模型的对数概率，训练时就不用把参考模型放在显存里。
- 显存不够时，常和 [LoRA](/deep-learning/lora/#4-lora-的公式) 一起用：只训练低秩增量，参考模型就是去掉 LoRA 的原模型，不需要第二份权重。

## 12. 总结

| 步骤 | SFT | DPO |
|---|---|---|
| 输入数据 | (提示 $$x$$, 示范回答 $$y$$) | (提示 $$x$$, 好回答 $$y_w$$, 差回答 $$y_l$$) |
| 编码 | 模板拼接 `提示 + 回答 + 结束符`，标签错开一位，提示和 padding 的标签设为 −100 | 两个回答各自按 SFT 的方式编码 |
| 前向 | 一个模型 | 训练的模型 $$\pi_\theta$$；参考模型 $$\pi_{\text{ref}}$$ 的对数概率事先算好 |
| 每条样本算什么 | 回答 token 的交叉熵 | 两个回答的序列对数概率（求和），得到隐式奖励 $$\hat r = \beta\log(\pi_\theta/\pi_{\text{ref}})$$ |
| 损失 | [式 (1)](#eq-1)，对所有回答 token 平均 | [式 (6)](#eq-6)：$$-\log\sigma(\hat r_w - \hat r_l)$$ |
| 典型超参数（7B） | 学习率 $$\sim 10^{-5}$$，1–3 epoch | $$\beta = 0.1$$，学习率 $$\sim 5\times10^{-7}$$，1–3 epoch |
| 训练时看什么 | 回答部分的损失；抽样看生成是否按格式、是否会停 | loss 从 0.693 下降、reward_acc 上升、margin 上升、chosen 的对数概率不大幅下降 |
| 学到什么 | 对话格式、角色、何时结束 | 在模型自己会犯的错误上，把概率从差的回答挪到好的回答 |

## 13. 自检

1. base model 直接按对话模板提问时，为什么答对率是 0，而用它在预训练里见过的写法提问却能答对？
2. 一条样本的提示有 14 个 token，标签已经错开一位。应该屏蔽前几个标签？屏蔽多了一个会有什么后果？
3. 为什么 SFT 时一定要让 `<|end|>` 出现在标签里？去掉它，损失会更高还是更低？
4. 右侧 padding 为什么不需要 attention mask，左侧 padding 为什么需要？
5. 写出 KL 约束下最优策略的形式（[式 (4)](#eq-4)），解释 $$\beta \to 0$$ 和 $$\beta \to \infty$$ 两个极端。
6. DPO 的推导中，配分函数 $$Z(x)$$ 是怎么消掉的？如果两个回答来自不同的提示，还能消掉吗？
7. 训练开始时 DPO 的损失是多少？为什么？如果不是这个值，最可能是哪里错了？
8. 根据[式 (7)](#eq-7)，模型已经把某一对排对时，这一对还有梯度吗？第 8.1 节的最小例子说明了什么？
9. 为什么 DPO 训练中 chosen 的对数概率可能下降？怎样缓解？
10. 序列对数概率为什么用求和而不是平均？用平均会变成什么方法？
11. 本文实验里，RFT 和 DPO 用的是同一批采样。两者用到的信息有什么不同？
12. 第 9.1 节里，DPO 和 RFT 为什么都几乎没有效果？第 9.2 节的情况有什么不同？
13. 为什么偏好对最好是 on-policy 的？用别的模型生成的回答做偏好对，可能出什么问题？
14. 如果想继续提高答对率，第 10.4 节的在线 / 迭代 DPO 具体要怎么做？

<details markdown="1">
<summary>参考答案</summary>

1. 预训练语料里没有 `<|user|>`、`<|assistant|>` 这些特殊 token，模型不知道看到它们之后该做什么，只会续写成它见过的原始事实。技能本身是会的，用 `Q: ... A:` 或 `a+b=` 的写法提问就能答对。SFT 教的是格式，不是技能。
2. 前 13 个。第 14 个位置的输入是 `<|assistant|>`，它的标签是回答的第一个 token，必须保留。屏蔽了 14 个，模型永远学不到回答的第一个 token，推理时开头就可能出错。
3. 推理时模型要自己生成 `<|end|>` 才会停。去掉之后每条样本少一个要预测的 token，损失可能还略低，但模型不会停，会一直写下去（第 5.4 节的反例）。
4. 因果注意力里每个位置只看前面的 token，补在后面的 pad 不会被真实 token 看到；补在前面的 pad 会被看到，必须用 mask 屏蔽，位置编码（见[Llama 篇第 5 节](/deep-learning/gpt2-to-llama/#5-rope旋转位置编码)）也要从第一个真实 token 开始算。
5. $$\pi^*(y) \propto \pi_{\text{ref}}(y)\exp(r(y)/\beta)$$。$$\beta \to 0$$ 时只剩奖励最高的回答（贪心地最大化奖励）；$$\beta \to \infty$$ 时 $$\pi^* = \pi_{\text{ref}}$$，完全不动。
6. 两个回答对应同一个提示 $$x$$，Bradley–Terry 模型只用奖励之差，$$\beta\log Z(x)$$ 在相减时抵消。来自不同提示时 $$Z$$ 不同，消不掉，所以偏好对必须共享提示。
7. $$\log 2 \approx 0.693$$。开始时 $$\pi_\theta = \pi_{\text{ref}}$$，两个隐式奖励都是 0，$$-\log\sigma(0) = \log 2$$。不是这个值，通常是参考模型和策略不是同一份权重，或者两者的模板、标签不一致，或者参考模型处在 train 模式。
8. 有，但权重 $$\sigma(\hat r_l - \hat r_w)$$ 很小，不会完全为零。所以只要一直训练，隐式奖励的差会继续增大，策略会走向极端，最小例子里 $$p(A)$$ 到了 1.000。
9. 损失只要求两者的差变大。chosen 和 rejected 共享大部分 token，降低 rejected 时共享部分也被拉低。可以在损失里加 chosen 的 SFT 项（[式 (9)](#eq-9)），或者减小学习率、减少训练步数。
10. 推导针对的是整个回答的概率，就是 token 概率之积，取对数是求和。用平均就是 SimPO 一类长度归一化的方法，它的隐式奖励不再对应[式 (2)](#eq-2) 的最优解。
11. RFT 只用对的回答做 SFT，等于只告诉模型“该说什么”；DPO 同时用错的回答，告诉模型“这个错法不要”，而且是相对参考模型调整，有 β 约束。在本文这种答案唯一、可以自动检查的任务上，两者效果相近（RFT 86.0%，最好的 DPO 约 85%），DPO 还更容易过拟合；偏好无法归结为对错时，只能用 DPO 这类比较的方法。
12. 9.1 节剩下的错误几乎都是加法算错，而且贪心和采样的答对率几乎相同，模型对错误答案也很确定，分布里没有多少正确答案的概率可以挪：这是能力不够，偏好优化只能在模型已经会生成的回答之间重新分配概率。9.2 节的错误是 SFT 从示范数据里学来的笔误，base model 本身会做，正确答案在分布里占大头（贪心 91%），DPO 只要把笔误那部分概率挪回去，所以温度 1 的答对率能从 70% 升到 85%。
13. on-policy 的差回答正是模型实际会犯的错；别的模型的回答可能本来就很少被当前模型生成，降低它们的概率对当前模型的行为影响很小，而且两个回答的风格差异（例如长度、措辞）可能比好坏的差异更容易学，模型就学到了风格而不是质量。
14. 用 DPO 之后的模型重新采样、检查、构造新的偏好对，以它为新的参考模型再训练一轮，重复几轮。每轮的偏好对都对准当前模型的错误。

</details>

## 14. 要点回顾

- 后训练不教新知识，教的是行为：SFT 教对话格式和角色，偏好优化教“在自己会犯的错误上选更好的回答”。
- SFT 的损失和预训练相同，区别全在数据：模板、只在回答上算损失（标签设为 −100）、右侧 padding、标签里必须有结束符。
- DPO 从 KL 约束的 RLHF 目标出发：最优策略是参考模型按 $$e^{r/\beta}$$ 加权，反过来写出奖励，代入 Bradley–Terry 模型后配分函数抵消，得到只依赖 $$\pi_\theta$$ 和 $$\pi_{\text{ref}}$$ 的损失。
- 隐式奖励 $$\hat r = \beta\log(\pi_\theta/\pi_{\text{ref}})$$；梯度同时提高 chosen、降低 rejected，并按“排错的程度”加权。
- 实现的关键：序列对数概率对回答 token 求和；参考模型冻结、事先算好；第一步损失应当是 0.693。
- 训练时看 reward_acc、margin 和 chosen 的对数概率，但 reward_acc 很快饱和，判断何时停止要靠验证集上的生成质量；chosen 的概率下降、回答变长、过拟合是 DPO 的常见问题，IPO、SimPO、加 SFT 项等变体分别针对它们。
- 实验的结论：SFT 教会格式，结束符必须在标签里；DPO 能纠正 SFT 从示范中学来的错误（温度 1 答对率 70% → 85%），但补不了模型本来不会的能力，训练超过半个 epoch 就开始变差，β 大一些更稳；在答案可验证的任务上，只用正确回答的 RFT 同样有效。
- **易错点**：屏蔽提示时差一位；标签里漏掉结束符（损失照样很低，模型却停不下来）；序列对数概率要求和而不是平均；参考模型必须是 DPO 起点的冻结拷贝，第一步损失不是 0.693 就说明有错；DPO 的 $$\beta$$ 作用在序列级，和 GRPO 的 $$\beta$$ 不能直接比较。
