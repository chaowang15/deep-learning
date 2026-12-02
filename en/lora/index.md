---
date: 2026-11-27 03:37:00 -0800
tags: [Diffusion, LoRA, Fine-tuning, Stable Diffusion]
keywords: >-
  LoRA, low-rank adaptation, parameter-efficient fine-tuning, PEFT, intrinsic rank, merge weights, Stable Diffusion LoRA, DreamBooth, prior preservation, style LoRA, AnimateDiff, MotionLoRA, QLoRA, DoRA, LyCORIS, diffusers, PyTorch.
summary: >-
  Why training just a pair of low-rank matrices is enough to fine-tune a large model: the formula, initialization, alpha/r scaling, zero inference overhead after merging, and the paper's analysis of why the update matrix is low-rank. We train a style LoRA on a tiny diffusion model, then cover LoRA in Stable Diffusion, DreamBooth, AnimateDiff and variants.
layout: note
lang: en
title: "LoRA: fine-tuning large models with low-rank updates"
description: "How LoRA fine-tunes large models by training a low-rank update: math, initialization, alpha/r scaling, merging, a runnable implementation, a style-LoRA experiment on a tiny diffusion model, LoRA in Stable Diffusion, DreamBooth, AnimateDiff MotionLoRA, multi-LoRA composition and variants."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig svg .it{font-style:italic;font-family:"Times New Roman",serif;font-size:16px}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# LoRA: fine-tuning large models with low-rank updates

Suppose you want a pretrained large model to learn something new: an art style, a character, or text from a specific domain. The most direct approach is **full fine-tuning**, where every parameter is trained. The problem is that this becomes unaffordable as models grow: every task needs its own full copy of the model, and training needs gradients and optimizer states for every parameter.

LoRA (Low-Rank Adaptation; Hu et al., ICLR 2022, in the paper *LoRA: Low-Rank Adaptation of Large Language Models*) takes a different approach: **freeze all the weights of the original model, add a pair of small matrices $$B A$$ next to some of the linear layers, and update only that pair during training**. It was first used on large language models such as GPT-3, and has since become the standard way to customize styles, characters and concepts in the [Stable Diffusion](/deep-learning/en/stable-diffusion/) community: a LoRA file is only a few MB to a few hundred MB, and can be loaded at any time, scaled in strength, and stacked with other LoRAs.

## References

This post mainly follows the original LoRA paper [[1]](#ref-1) and the official code [[2]](#ref-2). For Stable Diffusion usage we follow the Diffusers documentation [[3]](#ref-3); the two applications come from DreamBooth [[4]](#ref-4) and AnimateDiff [[5]](#ref-5). Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022. [arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685). The formula, initialization, α/r scaling, the GPT-3 results, and the low-rank analysis in [Section 4.5](#45-why-low-rank-is-enough-the-papers-analysis) (Section 7 of the paper).
- <a id="ref-2"></a>**[2] Official code**: microsoft/LoRA [github.com/microsoft/LoRA](https://github.com/microsoft/LoRA). `loralib`; the implementation in [Section 5](#5-implementation) can be compared against it.
- <a id="ref-3"></a>**[3] Diffusers LoRA training docs**: Hugging Face Diffusers: LoRA [huggingface.co/docs/diffusers/en/training/lora](https://huggingface.co/docs/diffusers/en/training/lora). The training script and loading methods for SD in [Section 7](#7-lora-in-stable-diffusion).
- <a id="ref-4"></a>**[4] DreamBooth**: Ruiz et al. *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation*. CVPR 2023. [arxiv.org/abs/2208.12242](https://arxiv.org/abs/2208.12242). The rare token and prior preservation loss in [Section 8](#8-application-1-customizing-characters-objects-and-styles).
- <a id="ref-5"></a>**[5] AnimateDiff**: Guo et al. *AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning*. ICLR 2024. [arxiv.org/abs/2307.04725](https://arxiv.org/abs/2307.04725). The motion module and MotionLoRA in [Section 9](#9-application-2-lora-in-video-generation); code at [guoyww/AnimateDiff](https://github.com/guoyww/AnimateDiff).
- <a id="ref-6"></a>**[6] QLoRA**: Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023. [arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314). The first row of the variants table in [Section 11](#11-common-variants).
- <a id="ref-7"></a>**[7] LyCORIS**: KohakuBlueleaf/LyCORIS [github.com/KohakuBlueleaf/LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS); paper: Yeh et al. *Navigating Text-To-Image Customization: From LyCORIS Fine-Tuning to Model Evaluation*. ICLR 2024. [arxiv.org/abs/2309.14859](https://arxiv.org/abs/2309.14859). LoCon in [Section 5.2](#52-convolution-layer), and LoHa / LoKr in [Section 11](#11-common-variants).
- <a id="ref-8"></a>**[8] DoRA**: Liu et al. *DoRA: Weight-Decomposed Low-Rank Adaptation*. ICML 2024. [arxiv.org/abs/2402.09353](https://arxiv.org/abs/2402.09353). DoRA in the variants table in [Section 11](#11-common-variants).
- <a id="ref-9"></a>**[9] LoRA+**: Hayou et al. *LoRA+: Efficient Low Rank Adaptation of Large Models*. ICML 2024. [arxiv.org/abs/2402.12354](https://arxiv.org/abs/2402.12354). LoRA+ in the variants table in [Section 11](#11-common-variants).
- <a id="ref-10"></a>**[10] LCM-LoRA**: Luo et al. *LCM-LoRA: A Universal Stable-Diffusion Acceleration Module*. 2023. [arxiv.org/abs/2311.05556](https://arxiv.org/abs/2311.05556). The last row of the variants table in [Section 11](#11-common-variants).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: the problems with full fine-tuning, why naive alternatives fall short, the idea behind LoRA | Learn only a low-rank increment; parallel branch, mergeable |
| 2 | Notation | $$W_0$$, $$A$$, $$B$$, $$r$$, $$\alpha$$, $$s$$; $$h$$, $$d$$, $$k$$ follow the paper |
| 3 | Why full fine-tuning is expensive, and what is wrong with existing parameter-efficient methods | Gradients and optimizer states scale with trainable parameters; Adapter layers are serial and slow down inference |
| 4 | The LoRA formula: low-rank factorization, initialization, $$\alpha/r$$ scaling, merging; why low rank is enough | $$B = 0$$ makes the starting point equal to the original model; zero inference overhead after merging |
| 5 | Implementation: `LoRALinear`, `LoRAConv2d`, injection, merging, saving only the LoRA weights | Freeze first, then inject; save only the `lora_` parameters |
| 6 | Experiment: a "line-art style" LoRA on a FashionMNIST tiny diffusion model | $$r = 4$$ gets close to full fine-tuning with 5.6% of the parameters |
| 7 | LoRA in Stable Diffusion: where it goes, how large it is, training and inference with Diffusers | By default added to attention q / k / v / out |
| 8 | Application 1: DreamBooth-style character / object / style customization | Rare token + prior preservation loss |
| 9 | Application 2: video generation, AnimateDiff and MotionLoRA | Image LoRA handles appearance, MotionLoRA handles camera motion |
| 10 | Combining multiple LoRAs, strength and merging; common training problems | Stacking is linear, but LoRAs that modify the same layers interfere with each other |
| 11 | Common variants (QLoRA, DoRA, LoHa/LoKr, etc.) | Quantized base model, a different parameterization, a different learning rate |
| 12–14 | Summary, self-check, key takeaways | |

### Prerequisites

- **Linear layers and matrix multiplication**: a linear layer is just $$y = W x$$, where $$W$$ is a $$d \times k$$ matrix; see [the neural network basics post](/deep-learning/en/nn-basics/).
- **Matrix rank and SVD**: the rank is the number of linearly independent directions in a matrix; truncated SVD gives the best low-rank approximation. See [the math foundations post, Section 12.4](/deep-learning/en/math-foundation/#124-svd-and-low-rank-approximation).
- **The q / k / v projections in attention**: these are the linear layers LoRA is most often added to; see [the Transformer post](/deep-learning/en/transformer-study/).
- **Adam**: it stores two extra states per parameter (first and second moments); see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw).
- **The Stable Diffusion U-Net**: the target of the applications in Sections 7–9; see [the Stable Diffusion post](/deep-learning/en/stable-diffusion/).

## 1. Background

We start from the problem: first why LoRA is needed, then how it works.

### 1.1 What is wrong with full fine-tuning

A pretrained large model already knows a lot, but to make it learn an art style, a character, or text from a specific domain, the most direct approach is **full fine-tuning**: treat all parameters as trainable and keep training on the new data. It works, but it becomes unaffordable as models grow. The trouble is mainly in two places:

- **GPU memory**: besides the parameter itself, each trainable parameter also needs a gradient and optimizer states, about 16 bytes in total with Adam. Fully fine-tuning the 175B-parameter GPT-3 needs 2.8 TB for these alone;
- **One full copy of the weights per task**: learning one art style means storing an entire model (the SD 1.5 U-Net is about 3.4 GB in fp32). To serve several tasks you either keep several copies in memory or swap whole sets of weights frequently.

The detailed accounting is in [Section 3.1](#31-three-costs).

### 1.2 Why naive alternatives fall short

Since full fine-tuning is too expensive, the natural idea is to "train only a small subset of parameters". There are two common families, each with its own problem:

- **Adapter layers**: insert a small bottleneck module **in series** in each layer. There are fewer parameters, but the Adapter adds extra computation at inference time that cannot be removed, which clearly hurts low-latency settings;
- **Prompt / prefix tuning**: prepend learnable tokens to the input. This uses the fewest parameters, but it consumes sequence length, training is unstable, and quality does not improve monotonically with the number of parameters.

In other words, it was hard to get "few parameters", "no slower inference" and "no loss in quality" all at once; see [Section 3.2](#32-existing-parameter-efficient-methods) for details.

### 1.3 Learn only a low-rank increment

The clever part of LoRA (Low-Rank Adaptation) is that it changes the viewpoint: **it leaves the original weights alone and learns only the "change in the weights" $$\Delta W$$, written as the product of two very thin matrices $$B A$$**. The reasoning is that the $$\Delta W$$ produced by fine-tuning is already close to low rank, and a few directions contain almost all of the change ([Section 3.3](#33-the-low-rank-hypothesis)), so there is no need to learn a full large matrix.

This has three benefits. First, only $$B$$ and $$A$$ need gradients and optimizer states, so memory and storage drop sharply. Second, $$BA$$ is a branch **in parallel** with the original layer, so after training it can be added straight back into $$W_0$$ and inference is as fast as the original model. Third, only $$B$$ and $$A$$ are saved, so the file is small and can be loaded at any time, scaled in strength, and stacked with other LoRAs. The figure below shows a single linear layer:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="LoRA: a frozen large matrix plus the product of two small matrices">
  <rect x="40" y="40" width="170" height="170" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="125" y="120" text-anchor="middle" class="lane">W₀</text>
  <text x="125" y="140" text-anchor="middle" class="sm">d × k, frozen</text>
  <text x="125" y="232" text-anchor="middle" class="sm">768 × 768 = 589,824</text>
  <text x="245" y="132" text-anchor="middle" class="lane">+</text>
  <rect x="285" y="40" width="22" height="170" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="296" y="30" text-anchor="middle" class="lane">B</text>
  <text x="296" y="232" text-anchor="middle" class="sm">d × r</text>
  <text x="330" y="132" text-anchor="middle" class="lane">×</text>
  <rect x="350" y="114" width="170" height="22" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="435" y="105" text-anchor="middle" class="lane">A</text>
  <text x="435" y="156" text-anchor="middle" class="sm">r × k</text>
  <text x="435" y="232" text-anchor="middle" class="sm">r = 8: 768×8 + 8×768 = 12,288</text>
  <text x="640" y="95" text-anchor="middle">Train only B and A</text>
  <text x="640" y="118" text-anchor="middle" class="sm">B initialized to 0: start = original model</text>
  <text x="640" y="138" text-anchor="middle" class="sm">Mergeable: W = W₀ + (α/r)·BA</text>
  <text x="640" y="158" text-anchor="middle" class="sm">Or keep separate; toggle with strength s</text>
</svg>
<figcaption>LoRA leaves the pretrained weight W₀ untouched and learns only an increment ΔW = (α/r)·BA of rank at most r next to it. For a 768-dimensional linear layer with r = 8, the trainable parameters are only 2% of the original.</figcaption>
</figure>

### 1.4 What you should know after reading

After reading this post you should be able to answer: what the LoRA formula is, why $$B$$ is initialized to 0, why we multiply by $$\alpha/r$$, and why merging gives zero inference overhead ([Section 4](#4-the-lora-formula)); how to implement it with a runnable `LoRALinear` ([Section 5](#5-implementation)) and verify it on a tiny diffusion model ([Section 6](#6-experiment-training-a-line-art-style-lora-on-a-tiny-diffusion-model)); where it goes in Stable Diffusion and how large it is ([Section 7](#7-lora-in-stable-diffusion)); how it is used for character/style customization and video generation ([Sections 8–9](#8-application-1-customizing-characters-objects-and-styles)); how multiple LoRAs are combined; and what the common variants are.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$W_0$$ | Pretrained weight, frozen | `base.weight` | $$d \times k$$ (output × input) |
| $$A$$ | Down-projection matrix, randomly initialized | `lora_A` | $$r \times k$$ |
| $$B$$ | Up-projection matrix, initialized to 0 | `lora_B` | $$d \times r$$ |
| $$\Delta W = \frac{\alpha}{r} B A$$ | The learned weight update, rank $$\le r$$ | `delta_weight()` | $$d \times k$$ |
| $$r$$ | rank, much smaller than $$d$$ and $$k$$ | `r` | typically 4–128 |
| $$\alpha$$ | Scaling constant | `alpha` | usually $$r$$ or $$2r$$ |
| $$s$$ | LoRA strength at inference | `scale` | roughly 0–1 |
| $$x$$, $$h$$ | Input and output of the linear layer | `x`, return value | $$k$$-dim, $$d$$-dim |

How this relates to the notation used across the site: this post follows the notation of the LoRA paper. $$d$$ and $$k$$ are the output and input dimensions of one linear layer (not the Transformer width), and $$h$$ is the output of the linear layer (not the number of heads). $$\alpha$$ is LoRA's scaling constant and has nothing to do with the diffusion model's $$\alpha_t$$.

## 3. Why full fine-tuning is expensive

### 3.1 Three costs

Take the Adam optimizer and fp32 training as an example. Each trainable parameter takes 4 bytes for the parameter itself, 4 bytes for its gradient and 8 bytes for Adam's two moments, about 16 bytes in total. Fully fine-tuning the 175B-parameter GPT-3 needs 2.8 TB of GPU memory for these alone. Even for a U-Net like SD 1.5 with 860M parameters (see [the neural network basics post, Section 12.2](/deep-learning/en/nn-basics/#122-u-net)), full fine-tuning needs more than ten GB, and:

1. **Training memory**: gradients and optimizer states scale with the number of trainable parameters;
2. **Storage and distribution**: every fine-tuning task needs a full copy of the model (the SD 1.5 U-Net is about 3.4 GB in fp32 / 1.7 GB in fp16);
3. **Switching cost**: to serve several tasks you either keep several copies of the model in memory or swap whole sets of weights frequently.

### 3.2 Existing parameter-efficient methods

Before LoRA, the common methods that "train only a small subset of parameters" fell into two families, both with clear drawbacks:

- **Adapter layers**: insert a small bottleneck MLP in series in every layer of the Transformer **(see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart))**. It has few parameters, but because it is **in series**, every layer does one extra computation at inference time. This clearly hurts small-batch, low-latency settings, and it cannot be removed.
- **Prefix / prompt tuning**: prepend learnable tokens to the input. It has even fewer parameters, but it uses up sequence length, training is unstable, and quality does not change monotonically with the number of trainable parameters.

LoRA starts from this question: can we add a trainable branch **in parallel** and, after training, **merge it back into the original weights**, so that inference has no extra overhead at all?

### 3.3 The low-rank hypothesis

Earlier work found that fine-tuning a pretrained model has a very low "intrinsic dimension": optimizing in just a small random subspace already recovers most of the effect of full fine-tuning. LoRA goes one step further and hypothesizes that **the weight change $$\Delta W$$ produced by fine-tuning is itself low-rank**. If this holds, there is no need to learn a full $$d \times k$$ matrix; the product of two thin matrices is enough.

## 4. The LoRA formula

### 4.1 Forward pass

For a linear layer $$h = W_0 x$$ ($$W_0 \in \mathbb{R}^{d \times k}$$), LoRA turns it into [[1]](#ref-1)

$$
h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r}\, B A x,
\qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k)
$$

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" role="img" aria-label="LoRA structure, redrawn from Figure 1 of the paper">
  <defs><marker id="ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <!-- input x -->
  <rect x="250" y="285" width="260" height="30" rx="6" fill="#fff" stroke="#475467"/>
  <text x="380" y="305" text-anchor="middle">Input x (k-dim)</text>
  <!-- output h -->
  <rect x="250" y="15" width="260" height="30" rx="6" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="380" y="35" text-anchor="middle">Output h (d-dim)</text>
  <!-- sum -->
  <circle cx="380" cy="75" r="12" fill="#fff" stroke="#475467"/><text x="380" y="80" text-anchor="middle">+</text>
  <line x1="380" y1="63" x2="380" y2="47" stroke="#475467" marker-end="url(#ra)"/>
  <!-- W0 -->
  <rect x="150" y="115" width="160" height="140" rx="8" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="230" y="175" text-anchor="middle" class="lane">Pretrained weight W₀</text>
  <text x="230" y="196" text-anchor="middle" class="sm">d × k, frozen</text>
  <path d="M300,285 L300,270 L230,270 L230,257" fill="none" stroke="#475467" marker-end="url(#ra)"/>
  <path d="M230,115 L230,75 L366,75" fill="none" stroke="#475467" marker-end="url(#ra)"/>
  <!-- A trapezoid (wide bottom k -> narrow top r) -->
  <polygon points="450,255 610,255 565,205 495,205" fill="#fff7ed" stroke="#f79009"/>
  <text x="530" y="236" text-anchor="middle">A: r × k</text>
  <text x="640" y="238" class="sm">random init</text>
  <!-- bottleneck r -->
  <rect x="500" y="178" width="60" height="22" rx="4" fill="#fff" stroke="#98a2b3"/>
  <text x="530" y="194" text-anchor="middle" class="sm">r-dim</text>
  <!-- B trapezoid (narrow bottom r -> wide top d) -->
  <polygon points="495,170 565,170 610,120 450,120" fill="#fff7ed" stroke="#f79009"/>
  <text x="530" y="150" text-anchor="middle">B: d × r</text>
  <text x="640" y="150" class="sm">initialized to 0</text>
  <path d="M460,285 L460,270 L530,270 L530,257" fill="none" stroke="#475467" marker-end="url(#ra)"/>
  <path d="M530,118 L530,75 L394,75" fill="none" stroke="#475467" marker-end="url(#ra)"/>
  <text x="540" y="100" class="sm">× α/r (× strength s at inference)</text>
  <text x="380" y="110" text-anchor="middle" class="sm">two parallel paths</text>
</svg>
<figcaption>Redrawn from Figure 1 of the LoRA paper. The blue W₀ is frozen; only the orange A and B are trained, and the middle has only r dimensions. B is initialized to 0, so at the start of training the output is exactly the same as the original model.</figcaption>
</figure>

Key points:

- **Parameter count**: for a $$d \times k$$ layer, full fine-tuning trains $$dk$$ parameters, while LoRA trains only $$r(d + k)$$. For example, with $$d = k = 768$$ and $$r = 4$$ it is 6144 versus 589,824, about 1%.
- **Computation**: in the forward pass we first compute $$Ax$$ (down to $$r$$ dimensions) and then multiply by $$B$$. The $$d \times k$$ matrix $$BA$$ is never built explicitly, and the extra computation is also only on the order of $$r(d + k)$$.
- **Gradients**: $$W_0$$ needs no gradient and no optimizer state. But backpropagation **(see [the neural network basics post, Section 5](/deep-learning/en/nn-basics/#5-backpropagation-and-autograd))** still has to **pass through** $$W_0$$ (to send gradients to the earlier layers and to $$A$$), so those activations cannot be saved.

#### Worked example: how much is saved

Take a $$768 \times 768$$ linear layer (the width of the SD 1.5 text encoder and of many attention layers):

- Full fine-tuning: $$768 \times 768 = 589{,}824$$ trainable parameters. Adam stores two more copies, so about 1.77 million numbers in total;
- LoRA with $$r = 8$$: $$B$$ is $$768 \times 8$$ and $$A$$ is $$8 \times 768$$, for a total of $$8 \times (768 + 768) = 12{,}288$$, about 2.1%, and the Adam states shrink to 2.1% as well;
- Saved file: only $$B$$ and $$A$$, about 24 KB in fp16, while the layer itself is about 1.2 MB.

Why LoRA does not lose much quality: the paper found that the weight increment $$\Delta W$$ learned in fine-tuning is already "low-rank", with a few directions containing almost all of the change ([Section 4.5](#45-why-low-rank-is-enough-the-papers-analysis)).

### 4.2 Initialization: why B = 0

The paper initializes $$A$$ with random Gaussian values and $$B$$ with 0 (implementations often use Kaiming uniform for $$A$$, which works equally well). At the start of training $$\Delta W = BA = 0$$, so **the model is bit-for-bit identical to the pretrained model**. Fine-tuning starts from the original model and is not disturbed by a random branch right away. This is the same idea as the zero convolution in [ControlNet](/deep-learning/en/controlnet/).

Why not set both to 0? Because

$$
\frac{\partial L}{\partial B} = \frac{\alpha}{r} \cdot \frac{\partial L}{\partial h}\, (A x)^\top,\qquad
\frac{\partial L}{\partial A} = \frac{\alpha}{r} \cdot B^\top \frac{\partial L}{\partial h}\, x^\top
$$

When $$A = 0$$ the gradient of $$B$$ is 0, and when $$B = 0$$ the gradient of $$A$$ is 0, so if both are 0 nothing is ever learned. With only $$B = 0$$: at the first step $$B$$ has a gradient and $$A$$ does not; as soon as $$B$$ moves away from 0, $$A$$ starts to update too.

### 4.3 α/r scaling

$$\Delta W x$$ is multiplied by a constant $$\alpha / r$$. The reason: with a fixed initialization scale for $$A$$, the larger $$r$$ is, the larger the initial update $$BAx$$ becomes, and the learning rate would have to be retuned for every $$r$$. Dividing by $$r$$ cancels this out. We set $$\alpha$$ to the first $$r$$ we try and then stop tuning it (in the paper's words, tuning $$\alpha$$ is roughly the same as tuning the learning rate). In practice $$\alpha = r$$ (a scale of 1) or $$\alpha = 2r$$ is common.

> Note that different tools use different defaults for $$\alpha$$: some default to $$\alpha = r$$, others to $$\alpha = 1$$. Two LoRAs that are both labeled "rank 32" can differ by a factor of 32 in effective strength.

### 4.4 Merging: zero extra inference cost

After training, the LoRA can be added straight back into the original weights:

$$
W = W_0 + s \cdot \frac{\alpha}{r} B A
$$

After merging we have an ordinary linear layer, and **inference is exactly as fast as the original model**. This is its biggest advantage over Adapter layers. To switch tasks, subtract it again: $$W_0 = W - s \frac{\alpha}{r} BA$$. If we do not merge, the strength $$s$$ can be adjusted at any time during inference: $$s = 0$$ gives exactly the original model, $$s = 1$$ gives the effect seen in training, and $$0 < s < 1$$ lies in between.

### 4.5 Why low rank is enough: the paper's analysis

On GPT-3 175B, the paper adds LoRA only to the self-attention (see [the Transformer post, Section 3.4](/deep-learning/en/transformer-study/#34-scaled-dot-product-attention-single-head)) matrices $$W_q$$ and $$W_v$$ (the MLP and all other layers are frozen), and observes [[1]](#ref-1):

- **About 10,000 times fewer trainable parameters and about 3 times less training memory** (1.2 TB → 350 GB). The weight file per task drops from 350 GB to about 35 MB, and training throughput also improves by about 25% (most parameters need no gradient). It matches or beats full fine-tuning on several benchmarks.
- **A very small $$r$$ is enough**: when adapting only $$W_q$$ and $$W_v$$, $$r = 1$$ or 2 is already very close to $$r = 64$$. The $$\Delta W$$ learned with different $$r$$ share highly overlapping top singular directions, and the extra directions gained by increasing $$r$$ are mostly noise.
- **$$\Delta W$$ amplifies directions that the original model has but does not emphasize**: $$\Delta W$$ is not strongly correlated with the top directions of $$W_0$$. Instead it amplifies feature directions that already exist in $$W_0$$ but have small weight, and the amplification factor is large (about 20 times for $$r = 4$$ in the paper). In other words, fine-tuning is more like "bringing out what the model can already do that is relevant to the new task" than learning something entirely new, which is why low rank works.
- **Adapting several matrices beats adapting one with a larger $$r$$**: under the same parameter budget, using $$r = 4$$ on both $$W_q$$ and $$W_v$$ is better than using $$r = 8$$ on $$W_q$$ alone.

> **Pitfalls (principles)**
>
> 1. **LoRA does not save the forward and backward activations.** What it saves are gradients, optimizer states and storage; backpropagation still has to pass through the frozen $$W_0$$. So the memory reduction in LoRA fine-tuning comes mainly from the optimizer, and activations must be saved by other means such as gradient checkpointing (see [the large-scale training post, Section 3.4](/deep-learning/en/large-scale-training/#sec-3.4)) and mixed precision (see [the large-scale training post, Section 3.2](/deep-learning/en/large-scale-training/#sec-3.2)).
> 2. **$$A$$ and $$B$$ cannot both be initialized to 0.** If both are 0, the gradients are always 0; only $$B = 0$$ both keeps the initial output unchanged and still lets the model learn.
> 3. **A larger $$r$$ is not always better.** A larger $$r$$ means more parameters and a higher risk of overfitting (see [the neural network basics post, Section 8.1](/deep-learning/en/nn-basics/#81-underfitting-overfitting-and-generalization)), especially on small datasets (for example a dozen photos of a person). Start with a small $$r$$.
> 4. **The $$\alpha$$ convention must match.** When you switch training tools or load someone else's LoRA, first check $$\alpha$$ and $$r$$, or the strength can be far off.

## 5. Implementation

#### Minimal version

We use SVD to see where the energy of a low-rank increment is concentrated, and check that with $$B = 0$$ the LoRA layer's output is identical to the original layer's ([Section 4.2](#42-initialization-why-b--0)):

```python
import torch

torch.manual_seed(0)
d, k, r = 768, 768, 8
W0 = torch.randn(d, k) / k ** 0.5                       # pretrained weight (frozen)
# A made-up "fine-tuning increment": rank-8 structure + a little noise
dW = 0.01 * torch.randn(d, r) @ torch.randn(r, k) + 0.002 * torch.randn(d, k)
S = torch.linalg.svdvals(dW)                            # singular values, descending
# 0.995: the top 8 directions are almost everything
print(round(((S[:r] ** 2).sum() / (S ** 2).sum()).item(), 3))
print(d * k, r * (d + k))                               # 589824 12288: 48x fewer parameters

A = 0.01 * torch.randn(r, k)                            # LoRA: A random, B zero
B = torch.zeros(d, r)
x = torch.randn(4, k)
# True: identical to the original model at the start of training
print(torch.equal(x @ W0.T, x @ W0.T + (x @ A.T) @ B.T))
```

### 5.1 Linear layer

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """y = W0 x + (α/r) · B A x; W0 is frozen, only A and B are trained"""
    def __init__(self, base: nn.Linear, r=4, alpha=4.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))   # A: [r, k]
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))  # B: [d, r], init 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.scale = 1.0  # LoRA strength, adjustable at inference

    def forward(self, x):
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()  # B A x, never builds the d×k matrix
        return self.base(x) + self.scale * self.scaling * delta

    def delta_weight(self):
        return self.scaling * self.lora_B @ self.lora_A  # ΔW = (α/r) B A, [d, k]
```

### 5.2 Convolution layer

Most of a diffusion U-Net is convolutions. Treat a $$C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w$$ convolution as a linear layer whose input is a $$C_{\text{in}} k_h k_w$$-dimensional patch and whose output is $$C_{\text{out}}$$-dimensional, and LoRA extends naturally: $$A$$ is a $$k_h \times k_w$$ convolution that reduces $$C_{\text{in}}$$ to $$r$$, and $$B$$ is a $$1 \times 1$$ convolution that raises $$r$$ to $$C_{\text{out}}$$. The community calls this LoCon, from the LyCORIS project [[7]](#ref-7).

```python
class LoRAConv2d(nn.Module):
    """Conv version: A is a k×k conv with r output channels, B is a 1×1 conv; rank of ΔW ≤ r"""
    def __init__(self, base: nn.Conv2d, r=4, alpha=4.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride,
                                base.padding, bias=False)
        self.lora_B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)  # B = 0 → initial ΔW = 0
        self.scaling = alpha / r
        self.scale = 1.0

    def forward(self, x):
        return self.base(x) + self.scale * self.scaling * self.lora_B(self.lora_A(x))

    def delta_weight(self):
        # [out, r, 1, 1] times [r, in, kh, kw] → [out, in, kh, kw]
        return self.scaling * torch.einsum("or,rikl->oikl", self.lora_B.weight[:, :, 0, 0],
                                           self.lora_A.weight)
```

### 5.3 Injecting, merging and saving

```python
def inject_lora(model, r=4, alpha=4.0, target=(nn.Linear, nn.Conv2d)):
    """Replace all target layers in place with LoRA layers; freeze the model first"""
    model.requires_grad_(False)
    for name, child in model.named_children():
        if isinstance(child, nn.Linear) and nn.Linear in target:
            setattr(model, name, LoRALinear(child, r, alpha))
        elif isinstance(child, nn.Conv2d) and nn.Conv2d in target:
            setattr(model, name, LoRAConv2d(child, r, alpha))
        else:
            inject_lora(child, r, alpha, target)                           # recurse
    return model


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, (LoRALinear, LoRAConv2d))]


def set_lora_scale(model, scale):
    for m in lora_modules(model):
        m.scale = scale


def lora_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}


@torch.no_grad()
def merge_lora(model):
    """W ← W0 + s·ΔW, then swap LoRA layers back to plain layers: zero inference overhead"""
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, (LoRALinear, LoRAConv2d)):
                child.base.weight += child.scale * child.delta_weight()
                setattr(parent, name, child.base)
    return model
```

A few checks to confirm that the implementation matches the formulas (using the `ClassConditionedTinyUNet` from [the DDPM post](/deep-learning/en/ddpm-from-scratch/)):

```python
torch.manual_seed(0)
unet = ClassConditionedTinyUNet(10, in_channels=1, base_channels=48, time_dim=128)
x = torch.randn(4, 1, 28, 28)
t, y = torch.tensor([1, 50, 100, 200]), torch.tensor([0, 1, 2, 10])
with torch.no_grad():
    out_base = unet(x, t, y)

inject_lora(unet, r=4, alpha=4)
n_lora = sum(p.numel() for p in unet.parameters() if p.requires_grad)
# 25708 (5.6% of the original 461633)
print(n_lora)
with torch.no_grad():
    # B = 0: initial output bit-identical
    assert torch.equal(unet(x, t, y), out_base)

# pretend it was trained: give B nonzero values
for m in lora_modules(unet):
    nn.init.normal_(m.lora_B if isinstance(m, LoRALinear) else m.lora_B.weight, std=0.02)
with torch.no_grad():
    out_lora = unet(x, t, y)
    set_lora_scale(unet, 0.0)
    # s = 0: exactly the original model
    assert torch.equal(unet(x, t, y), out_base)
    set_lora_scale(unet, 1.0)
    merge_lora(unet)
    # outputs match before and after merging (only floating-point error)
    assert torch.allclose(unet(x, t, y), out_lora, atol=1e-4)
```

> **Pitfalls (implementation)**
>
> 1. **Freeze first, then inject.** The first line of `inject_lora` calls `requires_grad_(False)` on the whole model, and the newly created `lora_A` and `lora_B` have `requires_grad=True` by default. If you reverse the order, the LoRA parameters you just created are frozen too. Put only the parameters with `requires_grad` into the optimizer.
> 2. **Save only the LoRA weights.** `lora_state_dict` picks only the tensors whose names contain `lora_`; saving the whole `state_dict` defeats the purpose of a small file.
> 3. **After merging, the strength can no longer be adjusted.** Merging bakes $$s$$ into the weights; if you want to adjust the strength or stack other LoRAs, do not merge yet.
> 4. **Biases, normalization layers and Embeddings** (see [the neural network basics post, Section 13.1](/deep-learning/en/nn-basics/#131-embedding)) **do not get LoRA by default.** They either have few parameters (and can simply be trained in full) or are not matrix multiplications. The transposed convolution (see [the neural network basics post, Section 9.3](/deep-learning/en/nn-basics/#93-transposed-convolution)) `up` in this post's Tiny U-Net also gets no LoRA; if needed, you can write one following `LoRAConv2d`.

## 6. Experiment: training a "line-art style" LoRA on a tiny diffusion model

We simulate the most common LoRA scenario: **we already have a trained generative model and want it to learn a new art style**.

- **Base model**: the class-conditional Tiny U-Net trained in [the DDPM post](/deep-learning/en/ddpm-from-scratch/) (FashionMNIST, $$T = 300$$, 48 base channels, 460K parameters). It generates ordinary grayscale clothing;
- **New style**: "line art". We run Canny edge detection on every training image to get white lines on a black background, use these as the new training target, and keep the class labels unchanged;
- **Four kinds of fine-tuning**: full fine-tuning (learning rate $$10^{-4}$$), and LoRA on all convolution and linear layers with $$r = 1, 4, 16$$ ($$\alpha = r$$, learning rate $$10^{-3}$$);
- Each is trained for 1000 steps with batch size 64 and 10% label dropout. For evaluation we use the line-art versions of 512 test images and compute the denoising loss at fixed timesteps and noise;
- Sampling: DDIM (see [the DDIM post, Section 3](/deep-learning/en/ddim/#3-constructing-a-reverse-process-that-can-skip-steps)) with 50 steps and CFG $$w = 3$$, one image per class, with the same initial noise for all four methods.

### 6.1 Strength s: a smooth transition from the original model to the new style

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/lora/lora_scale_sweep.png" alt="Generated results as the LoRA strength goes from 0 to 1">
  <figcaption>The same r = 4 LoRA and the same initial noise; only the inference-time strength s changes. The last row shows one real line-art image per class (what the training target looks like).</figcaption>
</figure>

- **$$s = 0$$ is pixel-identical to the base model** (`torch.equal` is true in the program). LoRA changes none of the base model's weights, so turning it off returns exactly to the original model. Full fine-tuning cannot do this: to get back to the original model you have to reload another copy of the weights.
- From $$s = 0.25$$ to 1, the images change **continuously** from solid grayscale clothing to white lines, while the overall shape and position of the clothing mostly follow the base model (same initial noise). This is what knobs like "LoRA weight 0.6" in SD do.
- After 1000 training steps the line-art style has been learned, but the lines are messier than real line art, with many stray strokes inside the clothing. One reason is the small number of training steps; the other is that 1-pixel-wide lines are inherently hard for such a small model (even the clothing textures the base model generates are fairly noisy). This is not specific to LoRA: full fine-tuning gives the same result (see the figure below).

### 6.2 Comparison with full fine-tuning

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/lora/lora_vs_full.png" alt="Generated results of full fine-tuning and LoRA with different ranks">
  <figcaption>Four fine-tuning methods, the same initial noise, all at strength 1.</figcaption>
</figure>

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/lora/lora_val_curves.png" alt="Loss curves of the four fine-tuning methods on the line-art validation set">
  <figcaption>Denoising loss on the line-art validation set (lower is better). Step 0 is the base model itself.</figcaption>
</figure>

| Method | Trainable parameters | Share of base model | File to save (fp32) | Line-art validation loss (1000 steps) |
|---|---|---|---|---|
| Full fine-tuning | 461,633 | 100% | 1.85 MB (whole model) | 0.0764 |
| LoRA $$r = 1$$ | 6,427 | 1.4% | 26 KB | 0.0951 |
| LoRA $$r = 4$$ | 25,708 | 5.6% | 103 KB | 0.0802 |
| LoRA $$r = 16$$ | 102,832 | 22% | 411 KB | 0.0760 |

(The base model's loss on line art is 0.224.)

- **$$r = 4$$ reaches most of the effect of full fine-tuning with 5.6% of the parameters**, and $$r = 16$$ is essentially on par with full fine-tuning. $$r = 1$$ is clearly worse, but it already brings the loss down from 0.224 to 0.095, and its generated images are in the line-art style too.
- This base model is tiny (460K parameters), so the share taken by LoRA looks fairly large. The parameter count is $$r(d + k)$$ versus $$dk$$, so the wider the layer, the smaller the ratio: with the same $$r = 4$$, it is only 0.09% on SD 1.5 ([Section 7](#7-lora-in-stable-diffusion)).
- Merge check: after merging the $$r = 4$$ LoRA into the weights and sampling again, the maximum difference from the unmerged result is $$4 \times 10^{-5}$$ (floating-point error). The merged model contains no LoRA layers, so inference is as fast as the original model.

> **Pitfalls (experiment)**
>
> 1. **Set the LoRA learning rate separately.** Here LoRA uses $$10^{-3}$$ and full fine-tuning uses $$10^{-4}$$, a common pairing. Reusing the full fine-tuning learning rate for LoRA usually converges much more slowly, and with the same number of steps it is easy to reach the wrong conclusion that "LoRA is worse than full fine-tuning".
> 2. **The strength during training must be 1.** The inference-time $$s$$ is only a coefficient multiplied onto $$\Delta W$$. During training it stays at 1; otherwise the magnitudes learned by $$B$$ and $$A$$ would shift along with it.
> 3. **Compare with the same initial noise.** The differences between methods and between strengths are subtle to begin with. If the noise changes, the differences between images come mainly from sampling randomness, and the differences between the methods themselves are hard to see.

## 7. LoRA in Stable Diffusion

### 7.1 Where it goes

When the SD community first applied LoRA to diffusion models (late 2022), it followed the paper's "adapt only attention" idea: add LoRA to **$$W_q, W_k, W_v, W_{\text{out}}$$ of every attention module** in the U-Net, in both self-attention and cross-attention (see [the LDM post, Section 8.1](/deep-learning/en/latent-diffusion/#81-cross-attention-a-general-interface-for-conditions)). The Diffusers training script targets exactly these four by default (called `to_q`, `to_k`, `to_v`, `to_out.0` in Diffusers).

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="Where LoRA goes in a Transformer block of the SD U-Net">
  <defs><marker id="sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="20" y="24" class="lane">One BasicTransformerBlock in the SD U-Net (16 in total)</text>
  <rect x="20" y="50" width="90" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="65" y="74" text-anchor="middle">Feature tokens</text>
  <rect x="140" y="40" width="190" height="60" rx="8" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="235" y="60" text-anchor="middle">Self-attention</text>
  <text x="235" y="82" text-anchor="middle" style="fill:#d92d20">q · k · v · out + LoRA</text>
  <rect x="360" y="40" width="190" height="60" rx="8" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="455" y="60" text-anchor="middle">Cross-attention</text>
  <text x="455" y="82" text-anchor="middle" style="fill:#d92d20">q · k · v · out + LoRA</text>
  <rect x="580" y="40" width="150" height="60" rx="8" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="655" y="60" text-anchor="middle">Feed-forward GEGLU</text>
  <text x="655" y="82" text-anchor="middle" class="sm">Not added by default (optional)</text>
  <line x1="110" y1="70" x2="138" y2="70" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="330" y1="70" x2="358" y2="70" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="550" y1="70" x2="578" y2="70" stroke="#475467" marker-end="url(#sa)"/>
  <rect x="360" y="140" width="190" height="40" rx="7" fill="#f2f4f7" stroke="#98a2b3"/><text x="455" y="164" text-anchor="middle">CLIP text tokens [77, 768]</text>
  <line x1="455" y1="140" x2="455" y2="102" stroke="#475467" marker-end="url(#sa)"/>
  <text x="525" y="125" class="sm">input to k, v</text>
  <rect x="20" y="200" width="300" height="34" rx="7" fill="#f2f4f7" stroke="#98a2b3"/><text x="170" y="222" text-anchor="middle" class="sm">ResNet block convs: not by default; if added, LoCon</text>
  <rect x="360" y="200" width="370" height="34" rx="7" fill="#f2f4f7" stroke="#98a2b3"/><text x="545" y="222" text-anchor="middle" class="sm">CLIP text encoder: optional, q/k/v/out_proj can take LoRA too</text>
</svg>
<figcaption>The red text marks where LoRA is added by default. The k and v of cross-attention act directly on the text tokens, so here LoRA changes the "text → image" correspondence, which is the most effective place for learning new concepts and styles.</figcaption>
</figure>

We can count it with the `SD15UNet` from [the Stable Diffusion post, Section 7](/deep-learning/en/stable-diffusion/#7-the-exact-sd-15-u-net-module-by-module) (adapting only the four attention projections, 128 linear layers):

```python
def inject_lora_by_name(model, names=("to_q", "to_k", "to_v", "to_out"), r=4, alpha=4.0):
    """Replace only the linear layers whose names are in names with LoRA (the SD default)"""
    model.requires_grad_(False)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in names and isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, r, alpha))
    return model


unet = inject_lora_by_name(SD15UNet(), r=4)
print(sum(p.numel() for p in unet.parameters() if p.requires_grad))   # 797184
```

| rank $$r$$ | Trainable parameters | Share of U-Net (860M) | File size (fp16) |
|---|---|---|---|
| 1 | 199K | 0.023% | 0.4 MB |
| 4 | 797K | 0.093% | 1.6 MB |
| 16 | 3.19M | 0.37% | 6.4 MB |
| 64 | 12.75M | 1.5% | 26 MB |
| 128 | 25.51M | 3.0% | 51 MB |

Common SD 1.5 LoRA files in the community range from a few MB to one or two hundred MB. The difference comes from the rank, whether convolution layers and the text encoder are also adapted, and whether fp16 or fp32 is stored. All are small compared with the 1.7 GB full U-Net.

### 7.2 Training with Diffusers

The training loop is exactly the same as full fine-tuning in [the Stable Diffusion post, Section 8](/deep-learning/en/stable-diffusion/#8-one-training-step), with only three differences: the U-Net is frozen and LoRA is attached, the optimizer holds only the LoRA parameters, and only the LoRA weights are saved. Diffusers implements LoRA through the PEFT library [[3]](#ref-3):

```python
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from diffusers import StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers

unet.requires_grad_(False)                       # freeze vae and text_encoder too
unet.add_adapter(LoraConfig(
    r=4, lora_alpha=4, init_lora_weights="gaussian",
    target_modules=["to_k", "to_q", "to_v", "to_out.0"],
))
lora_params = [p for p in unet.parameters() if p.requires_grad]
# one order of magnitude larger than full fine-tuning (about 1e-5)
optimizer = torch.optim.AdamW(lora_params, lr=1e-4)

# ... training loop: VAE encode → add noise → unet predicts noise → MSE,
# same as full fine-tuning ...

StableDiffusionPipeline.save_lora_weights(       # save only the LoRA: a few MB
    "outputs/my_lora",
    unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
)
```

You can also use the script that ships with Diffusers (`examples/text_to_image/train_text_to_image_lora.py`) directly:

```bash
accelerate launch train_text_to_image_lora.py \
  --pretrained_model_name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5" \
  --dataset_name="YOUR_IMAGE_CAPTION_DATASET" \
  --resolution=512 --center_crop --random_flip \
  --train_batch_size=1 --gradient_accumulation_steps=4 \
  --max_train_steps=15000 --learning_rate=1e-04 --lr_scheduler="cosine" \
  --rank=4 --mixed_precision="fp16" \
  --validation_prompt="YOUR TEST PROMPT" \
  --output_dir="outputs/my_lora"
```

### 7.3 Inference with Diffusers

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
pipe.load_lora_weights("outputs/my_lora", adapter_name="style")
pipe.set_adapters(["style"], adapter_weights=[0.8])        # strength s = 0.8
image = pipe("a castle on a hill, in my style", num_inference_steps=30).images[0]

pipe.fuse_lora(lora_scale=0.8)       # merge into the weights: no extra overhead afterwards
pipe.unfuse_lora()                   # subtract it again
pipe.unload_lora_weights()           # unload completely, back to the original model
```

> **Pitfalls (LoRA in SD)**
>
> 1. **A LoRA is tied to its base model.** A LoRA trained on SD 1.5 only works on SD 1.5 and its fine-tuned versions (layer names and shapes must match); SDXL and SD 3 have different architectures and cannot be mixed in. Using it on a fine-tuned model that differs a lot from the training base also degrades the result.
> 2. **The learning rate should be larger than for full fine-tuning.** LoRA commonly uses $$10^{-4}$$ and full fine-tuning $$10^{-5}$$; with the full fine-tuning learning rate, a LoRA often shows no change even after several thousand steps.
> 3. **fp16 is fine for training, but keep the LoRA parameters in fp32.** The base model uses half precision to save memory; the LoRA has few parameters, and storing it in fp32 avoids small updates being rounded away (the Diffusers script does this by default).
> 4. **Whether to add LoRA to the text encoder.** When learning a new character or a new word (for example a rare token), adding LoRA to the text encoder as well often works better; for pure style transfer, the U-Net alone is usually enough.

## 8. Application 1: customizing characters, objects and styles

The most common use of LoRA in image generation is **customization**: teaching the model a specific object it did not know (a person, a dog, a product) or a specific style, and then combining it freely in new prompts. The representative method is DreamBooth (Ruiz et al., CVPR 2023). The original DreamBooth fully fine-tunes the whole model; the community soon combined it with LoRA (DreamBooth-LoRA), which became the most common way to customize.

### 8.1 How DreamBooth works

With only 3–5 photos of an object, how do we make the model learn it? [[4]](#ref-4)

1. **Use a rare token as the name**: give all training images the same prompt, such as "a photo of **sks** dog". `sks` is a token to which the model attaches almost no prior meaning, so after training it is "bound" to this dog; the "dog" after it is the class word, which lets the model borrow its existing knowledge about dogs.
2. **Prior preservation loss**: if we train on just these few images, the model quickly suffers from **language drift**: the word "dog" itself gets pulled off course, every dog starts to look like this one, and diversity drops. DreamBooth's remedy is to first use the **original model** to generate a few hundred "ordinary dogs" from "a photo of dog", and train them together with the instance images:

$$
\mathcal{L} =
\underbrace{\mathbb{E}\Big[\big\|\epsilon - \epsilon_\theta(z_t, t, c_{\text{inst}})\big\|^2\Big]}_{\text{learn this sks dog}}
+ \lambda\,
\underbrace{\mathbb{E}\Big[\big\|\epsilon' - \epsilon_\theta(z'_{t'}, t', c_{\text{class}})\big\|^2\Big]}_{\text{keep the meaning of "dog"}}
$$

where $$c_{\text{inst}}$$ is "a photo of sks dog", $$c_{\text{class}}$$ is "a photo of dog", $$z'$$ comes from the class images generated by the original model, and $$\lambda$$ is usually 1.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 270" role="img" aria-label="Training data flow of DreamBooth LoRA">
  <defs><marker id="da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="20" y="22" class="lane">Before training: generate class images (once)</text>
  <rect x="20" y="36" width="160" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="100" y="60" text-anchor="middle">"a photo of dog"</text>
  <rect x="210" y="36" width="150" height="40" rx="7" fill="#f2f4f7" stroke="#98a2b3"/><text x="285" y="54" text-anchor="middle">Original model (no LoRA)</text><text x="285" y="69" text-anchor="middle" class="sm">sample 200–1000 images</text>
  <rect x="390" y="36" width="150" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="465" y="60" text-anchor="middle">Class images (ordinary dogs)</text>
  <line x1="180" y1="56" x2="208" y2="56" stroke="#475467" marker-end="url(#da)"/>
  <line x1="360" y1="56" x2="388" y2="56" stroke="#475467" marker-end="url(#da)"/>
  <line x1="10" y1="96" x2="750" y2="96" stroke="#eaecf0" stroke-width="2"/>
  <text x="20" y="122" class="lane">Training: each batch is half instance, half class</text>
  <rect x="20" y="138" width="160" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="100" y="155" text-anchor="middle">3–5 instance images</text><text x="100" y="170" text-anchor="middle" class="sm">"a photo of sks dog"</text>
  <rect x="20" y="198" width="160" height="40" rx="7" fill="#fff" stroke="#475467"/><text x="100" y="215" text-anchor="middle">Class images</text><text x="100" y="230" text-anchor="middle" class="sm">"a photo of dog"</text>
  <rect x="220" y="160" width="190" height="56" rx="8" fill="#eef4ff" stroke="#2a6fdb" stroke-width="2"/>
  <text x="315" y="183" text-anchor="middle">Frozen SD + LoRA</text>
  <text x="315" y="202" text-anchor="middle" class="sm">Train only LoRA (text encoder optional)</text>
  <path d="M180,158 L200,158 L200,180 L218,180" fill="none" stroke="#475467" marker-end="url(#da)"/>
  <path d="M180,218 L200,218 L200,198 L218,198" fill="none" stroke="#475467" marker-end="url(#da)"/>
  <rect x="450" y="140" width="140" height="40" rx="7" fill="#fef3f2" stroke="#d92d20"/><text x="520" y="157" text-anchor="middle">Instance loss</text><text x="520" y="172" text-anchor="middle" class="sm">learn the sks dog</text>
  <rect x="450" y="196" width="140" height="40" rx="7" fill="#fef3f2" stroke="#d92d20"/><text x="520" y="213" text-anchor="middle">Prior loss × λ</text><text x="520" y="228" text-anchor="middle" class="sm">keep "dog" meaning</text>
  <path d="M410,180 L430,180 L430,160 L448,160" fill="none" stroke="#475467" marker-end="url(#da)"/>
  <path d="M410,198 L430,198 L430,216 L448,216" fill="none" stroke="#475467" marker-end="url(#da)"/>
  <rect x="620" y="168" width="120" height="40" rx="7" fill="#ecfdf3" stroke="#12b76a"/><text x="680" y="185" text-anchor="middle">LoRA file</text><text x="680" y="200" text-anchor="middle" class="sm">a few MB</text>
  <path d="M590,188 L618,188" fill="none" stroke="#475467" marker-end="url(#da)"/>
</svg>
<figcaption>DreamBooth-LoRA: first generate class images with the original model; during training, instance images and class images each take half of the batch, and only the LoRA is updated. At inference, "a sks dog on the beach" draws this dog.</figcaption>
</figure>

### 8.2 One training step

Instance and class images are concatenated into one batch and passed through the model together, and the prediction is then split in half to compute the two losses separately (this is also what the Diffusers DreamBooth script does):

```python
def dreambooth_lora_step(unet, vae, text_encoder, batch, noise_scheduler, optimizer,
                         prior_loss_weight=1.0):
    # first half of the batch: instance images ("a photo of sks dog");
    # second half: class images
    with torch.no_grad():
        latents = vae.encode(batch["pixel_values"]).latent_dist.sample()
        latents = latents * vae.config.scaling_factor
    noise = torch.randn_like(latents)
    num_t = noise_scheduler.config.num_train_timesteps
    t = torch.randint(0, num_t, (latents.shape[0],), device=latents.device)
    noisy = noise_scheduler.add_noise(latents, noise, t)
    # do not use no_grad if the text encoder has LoRA
    text = text_encoder(batch["input_ids"])[0]
    pred = unet(noisy, t, encoder_hidden_states=text).sample

    pred_inst, pred_prior = pred.chunk(2)
    noise_inst, noise_prior = noise.chunk(2)
    loss = F.mse_loss(pred_inst.float(), noise_inst.float())                   # instance loss
    # prior loss
    loss = loss + prior_loss_weight * F.mse_loss(pred_prior.float(), noise_prior.float())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()
```

The corresponding Diffusers script is `examples/dreambooth/train_dreambooth_lora.py`. The key arguments are `--instance_prompt="a photo of sks dog"`, `--with_prior_preservation --class_prompt="a photo of dog" --num_class_images=200`, `--rank` and `--train_text_encoder`.

### 8.3 Style LoRAs versus character LoRAs

| | Object / character LoRA | Style LoRA |
|---|---|---|
| Data | 3–20 images of the same object, with as much variety in angle and background as possible | 20 to a few hundred images in the same style, with as much variety in content as possible |
| Text | Rare token + class word: "a photo of sks dog" | A descriptive caption for every image, plus a style trigger word |
| Prior preservation | Commonly used, to prevent class-word drift | Usually not used |
| Main risk | Overfitting: background, pose and clothing are all "memorized" | The style is not learned, or the training set's content is learned too |
| Inference strength | Usually 0.7–1.0 | Usually 0.5–1.0, can be stacked with other LoRAs |

> **Pitfalls (customization)**
>
> 1. **Make the data varied, and let captions describe "what you do not want learned".** If all photos of a person have a white background, the model treats the white background as part of "sks". If the captions spell out the background, actions and clothing, these factors are handed over to the text and are not bound to the trigger word.
> 2. **More steps are not always better.** DreamBooth on a few images overfits easily: the outputs nearly copy the training images, and changing the prompt does not change the pose. Look at samples with a fixed seed every few hundred steps and pick the earliest checkpoint that "looks right".
> 3. **Class images must be generated by the original model.** Using images from another dataset as the prior introduces yet another distribution; the point of the prior loss is to keep the model's understanding of "dog" as it was in the original model.

## 9. Application 2: LoRA in video generation

Video diffusion models are much larger than image models, and training data is harder to obtain, so "freeze the big model and train only a small increment" is even more attractive for video. LoRA has two typical uses in video generation.

### 9.1 AnimateDiff: making existing image LoRAs move

The starting point of AnimateDiff (Guo et al., ICLR 2024) is this: the community already has thousands upon thousands of personalized SD 1.5 models (DreamBooth models and LoRAs). Can we make them generate video **without retraining them**? [[5]](#ref-5)

Its approach is to insert a **motion module** into every resolution level of the **frozen** SD 1.5 U-Net: a group of Transformer layers that apply attention along the time dimension. The original U-Net layers process frames one by one (folding the frame count into the batch dimension), while the motion module takes the features at the same spatial position across different frames and applies self-attention, taking care of "how things move from frame to frame". The motion module is trained once on video data and can then be plugged into any personalized model with the same origin.

A video generation system is thus built by **stacking** four parts:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 290" role="img" aria-label="How the image LoRA, motion module and MotionLoRA stack in AnimateDiff">
  <rect x="20" y="20" width="460" height="250" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="250" y="44" text-anchor="middle" class="lane">Frozen SD 1.5 U-Net (spatial, per frame)</text>
  <rect x="40" y="60" width="200" height="190" rx="8" fill="#fff" stroke="#98a2b3"/>
  <text x="140" y="82" text-anchor="middle">Spatial layers (per frame)</text>
  <text x="140" y="104" text-anchor="middle" class="sm">ResNet + self/cross-attention</text>
  <rect x="58" y="120" width="164" height="50" rx="7" fill="#fff7ed" stroke="#f79009"/>
  <text x="140" y="142" text-anchor="middle">Image LoRA</text>
  <text x="140" y="160" text-anchor="middle" class="sm">character / style (existing)</text>
  <text x="140" y="200" text-anchor="middle" class="sm">Decides "what each frame</text>
  <text x="140" y="216" text-anchor="middle" class="sm">shows and looks like"</text>
  <rect x="260" y="60" width="200" height="190" rx="8" fill="#fff" stroke="#12b76a"/>
  <text x="360" y="82" text-anchor="middle">Motion module (after each level)</text>
  <text x="360" y="104" text-anchor="middle" class="sm">self-attention along time</text>
  <rect x="278" y="120" width="164" height="50" rx="7" fill="#fff7ed" stroke="#f79009"/>
  <text x="360" y="142" text-anchor="middle">MotionLoRA</text>
  <text x="360" y="160" text-anchor="middle" class="sm">one camera move (zoom, pan…)</text>
  <text x="360" y="200" text-anchor="middle" class="sm">Decides "how things move</text>
  <text x="360" y="216" text-anchor="middle" class="sm">between frames"</text>
  <rect x="510" y="20" width="230" height="250" rx="10" fill="#f9fafb" stroke="#d0d5dd"/>
  <text x="625" y="44" text-anchor="middle" class="lane">Where each part comes from</text>
  <text x="525" y="76" class="sm">SD 1.5: image-pretrained, frozen</text>
  <text x="525" y="104" class="sm">Image LoRA: trained on images</text>
  <text x="525" y="120" class="sm">(reused as is, no retraining)</text>
  <text x="525" y="148" class="sm">Motion module: trained once on</text>
  <text x="525" y="164" class="sm">large-scale video, SD frozen</text>
  <text x="525" y="192" class="sm">MotionLoRA: LoRA on the motion module,</text>
  <text x="525" y="208" class="sm">trained on ~20–50 videos of the same</text>
  <text x="525" y="224" class="sm">camera motion</text>
  <text x="525" y="252" class="sm">Both orange blocks are LoRAs: scalable, composable</text>
</svg>
<figcaption>The division of labor in AnimateDiff: the spatial layers handle content and appearance, and the motion module handles change over time. LoRAs can be attached on both sides without interfering with each other.</figcaption>
</figure>

Image LoRAs can be reused directly precisely because of the "increment" nature of LoRA: it only changes the weights of the spatial layers, and the motion module only reads the outputs of the spatial layers, so the two work on different layers.

### 9.2 MotionLoRA: learning one camera motion with LoRA

The motion module learns "general motion". For a specific camera motion (zoom in, zoom out, pan left/right, rotate), AnimateDiff adds LoRA to the attention layers of the motion module and trains it on **just a few dozen videos of the same kind of camera motion** to learn that motion pattern. Different MotionLoRAs can also be stacked by weight to get combined camera motions (for example zooming out while panning). [[5]](#ref-5)

Inference with Diffusers (the motion module is called `MotionAdapter`; MotionLoRA and image LoRA share the same `load_lora_weights` / `set_adapters` interface):

```python
import torch
from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter
from diffusers.utils import export_to_gif

adapter = MotionAdapter.from_pretrained(
    "guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=torch.float16)
pipe = AnimateDiffPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",      # or any personalized SD 1.5 model
    motion_adapter=adapter, torch_dtype=torch.float16).to("cuda")
pipe.scheduler = DDIMScheduler.from_config(
    pipe.scheduler.config, beta_schedule="linear", clip_sample=False,
    timestep_spacing="linspace", steps_offset=1)

pipe.load_lora_weights("guoyww/animatediff-motion-lora-zoom-out", adapter_name="zoom-out")
pipe.load_lora_weights("path/to/my_style_lora", adapter_name="style")   # ordinary image LoRA
pipe.set_adapters(["zoom-out", "style"], adapter_weights=[0.8, 0.7])

frames = pipe("a lighthouse on a cliff at sunset", num_frames=16,
              num_inference_steps=25, guidance_scale=7.5).frames[0]
export_to_gif(frames, "lighthouse.gif")
```

### 9.3 LoRA on large video models

Open-source video diffusion models since 2024 (DiT-based, with billions to tens of billions of parameters) are even costlier to fully fine-tune, and LoRA is almost the only realistic way for the community to customize them: training character consistency, specific art styles, and special effects (action effects such as "explosion" or "melting"). The method is the same as for images: LoRA is added to the Transformer's attention (sometimes the feed-forward layers too). The difference is that the training data are short video clips with captions, and the memory per step is far larger than for images, so it is often combined with low resolution, few frames and gradient checkpointing. If memory is still not enough, the frozen base model can also be quantized (see [the efficient inference post, Section 6](/deep-learning/en/efficient-inference/#sec-6)), keeping only the LoRA in high precision. This is the idea of QLoRA in [Section 11](#11-common-variants).

> **Pitfalls (video)**
>
> 1. **The MotionLoRA and the motion module versions must match.** It is an increment added to a specific motion module; if the motion module version changes, the layer names or weight distribution no longer line up and the results go wrong.
> 2. **The image LoRA strength may need to be lowered.** Every frame is affected by the same LoRA, and at too high a strength you tend to get flicker between frames or stiff motion.
> 3. **Keep the motion consistent when training a video LoRA.** The few dozen videos for a MotionLoRA should all show the same camera motion with varied content; with messy motion, what is learned is only an average jitter.

## 10. Combination, strength and common problems

### 10.1 Stacking multiple LoRAs

A LoRA is an increment added to the weights, so stacking several LoRAs means adding their increments with weights:

$$
W = W_0 + \sum_i s_i \cdot \frac{\alpha_i}{r_i} B_i A_i
$$

For example, a character LoRA plus a style LoRA can draw "this character in this style". Stacking is linear and independent of loading order, but the network as a whole is nonlinear, so **when two LoRAs modify the same layers they interfere with each other**: each works well alone, but stacked the character stops looking right, or the style gets weaker. The usual mitigations are to lower each strength to 0.5–0.8, or to make one LoRA handle only content and the other only style during training (for example, the style LoRA is added to only some of the layers).

Using the modules from [Section 5](#5-implementation), merge several LoRAs into the same model one after another:

```python
def merge_loras_into(base_model_fn, loras, r=4, alpha=4.0):
    """loras: [(lora_state_dict, scale), ...]; inject, load, set strength, merge, in turn"""
    model = base_model_fn()
    for state, scale in loras:
        inject_lora(model, r=r, alpha=alpha)
        model.load_state_dict(state, strict=False)       # loads only lora_A / lora_B
        set_lora_scale(model, scale)
        merge_lora(model)                                # add s·ΔW into W0
    return model
```

(This assumes all the LoRAs were trained with the same injection rules, so that the layer names match.)

### 10.2 Adjusting the strength

The inference-time strength $$s$$ is the most commonly used knob:

- $$s = 0$$ is exactly the original model (the experiment in [Section 6](#6-experiment-training-a-line-art-style-lora-on-a-tiny-diffusion-model) shows this directly);
- as $$s$$ goes from 0 to 1, the effect transitions continuously from the original model to the effect seen in training;
- $$s > 1$$ is extrapolation: the style gets heavier, but oversaturation and structural breakdown become likely;
- you can also use the LoRA only at some of the denoising steps, or use different strengths for different layers (the community calls this "LoRA block weight"), for fine-grained control over whether it changes the composition or the details.

### 10.3 Common training problems

| Symptom | Common cause | Fix |
|---|---|---|
| No visible change after a long training run | Learning rate too small (the full fine-tuning rate was used), $$\alpha$$ too small, LoRA not attached | Learning rate on the order of $$10^{-4}$$; check the number of trainable parameters and $$\alpha/r$$ |
| Outputs nearly copy the training images | Too little data, too many steps, $$r$$ too large | Stop early, lower $$r$$, add more varied data, write good captions |
| Changing the prompt does not change the background or pose | These factors were bound to the trigger word | Describe them in the captions; make them vary in the data |
| Quality drops after stacking another LoRA | The two LoRAs modified the same layers | Lower each strength; train on separate layers |
| Stops working after switching the base model | The LoRA depends on the base model weights it was trained on | Train on the target base model (or its direct ancestor) |

> **Pitfalls (combination)**
>
> 1. **The merge order does not affect the result, but strengths add up.** Stacking two style LoRAs that are both at strength 1 doubles the total style update, which easily goes too far.
> 2. **Once merged into the weights, they cannot be separated.** To keep the flexibility to adjust or unload at any time, do not merge; if you want deployment speed, merge and save a separate copy.

## 11. Common variants

| Method | What it changes | Problem it solves |
|---|---|---|
| **QLoRA** (2023) [[6]](#ref-6) | The base model is quantized to 4 bits (NF4 format) and frozen, while the LoRA is still trained in 16 bits; adds paged optimizers | Memory: a single 48 GB GPU can fine-tune a 65B language model |
| **LoCon** (LyCORIS) [[7]](#ref-7) | Adds LoRA to convolution layers too (the form in [Section 5.2](#52-convolution-layer)) | Style details are not fully learned when only attention is adapted |
| **LoHa / LoKr** (LyCORIS) [[7]](#ref-7) | $$\Delta W$$ is represented as an element-wise (Hadamard) product / Kronecker product of low-rank matrices | Can represent a higher-rank $$\Delta W$$ with the same number of parameters |
| **DoRA** (2024) [[8]](#ref-8) | Splits the weight into "magnitude × direction"; the direction is updated with LoRA and the magnitude is learned separately | Makes LoRA's learning behavior closer to full fine-tuning |
| **LoRA+** (2024) [[9]](#ref-9) | Sets the learning rate of $$B$$ much larger than that of $$A$$ | Convergence is slow when $$A$$ and $$B$$ share one learning rate |
| **LCM-LoRA** (2023) [[10]](#ref-10) | Distills the ability to sample in few steps into a LoRA | Once attached, SD can produce images in 4–8 steps, and it can be stacked with style LoRAs |

The last row shows that LoRA can learn not only "content" but also "sampling behavior": any capability that can be expressed as a small weight increment can be packaged as a LoRA, distributed and combined.

## 12. Summary

| Stage | What we do | Key points |
|---|---|---|
| Forward | $$h = W_0 x + \frac{\alpha}{r} B A x$$ | $$W_0$$ is frozen; train only $$B$$ ($$d \times r$$) and $$A$$ ($$r \times k$$) |
| Initialization | $$A$$ random, $$B = 0$$ | The starting point is exactly the original model, and both matrices receive gradients |
| Scaling | Multiply by $$\alpha / r$$ | No need to retune the learning rate when changing $$r$$ |
| Training | Learning rate about 10 times that of full fine-tuning | Saves gradients, optimizer states and storage, but not activations |
| Inference | Merge $$W = W_0 + s\,\Delta W$$, or keep separate and toggle with strength $$s$$ | Zero extra overhead after merging; $$s = 0$$ returns exactly to the original model |
| Where | SD: attention q / k / v / out (optionally conv layers); LLM: linear layers in attention and MLP | About 800K parameters for $$r = 4$$ on SD 1.5 |
| This post's experiment | A "line-art style" on a FashionMNIST tiny diffusion model | $$r = 4$$ reaches most of the effect of full fine-tuning with 5.6% of the parameters; $$r = 16$$ is about on par |

## 13. Self-check

1. When fully fine-tuning a large model, where do the memory and storage go? What does LoRA save, and what does it not save?
2. For a $$d \times k$$ linear layer with a rank-$$r$$ LoRA, how many parameters are trainable? What is the number for $$768 \times 768$$ with $$r = 8$$ in the background section?
3. Why is $$B$$ initialized to 0 and $$A$$ random? What happens if both are initialized to 0?
4. What does the $$\alpha / r$$ scaling do?
5. After the LoRA is merged into the weights, is inference as fast as the original model? What is the benefit of not merging?
6. Why is a low-rank increment enough?
7. Why is the LoRA learning rate usually larger than for full fine-tuning?
8. When the inference strength is $$s = 0$$, is the output identical to the base model? Can full fine-tuning do this?
9. What problem does DreamBooth's "prior preservation loss" solve?
10. Why can AnimateDiff directly reuse image LoRAs trained by the community?
11. Why can two stacked LoRAs interfere with each other? How can this be mitigated?

<details markdown="1">
<summary>Answers</summary>

1. The parameters themselves, gradients, optimizer states (two copies per parameter for Adam), activations, and a full copy of the model saved for each task. LoRA saves the vast majority of the gradients and optimizer states, and the storage (only $$B$$ and $$A$$ are saved); it does not save the forward activations, and the whole base model still has to be loaded.
2. $$r(d + k)$$. $$8 \times (768 + 768) = 12{,}288$$, about 2.1% of $$768^2$$.
3. $$B = 0$$ makes $$\Delta W = 0$$, so at the start of training the model is identical to the original and does not destroy the pretrained abilities right away; a random $$A$$ ensures that the gradient of $$B$$, which is $$\propto (A x)$$, is not 0. If both are 0, both matrices have zero gradient and nothing is ever learned.
4. It keeps the scale of $$\Delta W$$ from changing with $$r$$, so the learning rate need not be retuned when $$r$$ changes; usually $$\alpha = r$$ or $$2r$$.
5. Yes, it is the same: after merging it is an ordinary $$d \times k$$ matrix with no extra computation. The benefit of not merging is that you can adjust the strength at any time, switch or stack different LoRAs, and store the base model only once.
6. The pretrained model has already learned most of its abilities, and fine-tuning mainly amplifies some directions that exist but are not emphasized, so the effective rank of $$\Delta W$$ is very low; the paper measured that a very small $$r$$ already comes close to full fine-tuning.
7. $$B$$ starts at 0, so $$\Delta W$$ is small at first, there are few trainable parameters, and the update directions are restricted; with the small learning rate of full fine-tuning, convergence is very slow. Common settings are $$10^{-5}$$–$$10^{-4}$$ for full fine-tuning and $$10^{-4}$$–$$10^{-3}$$ for LoRA.
8. Exactly identical (in this post's experiment `torch.equal` is true), because not a single base weight was changed. Full fine-tuning changes all the weights, and the only way back to the original model is to reload the original weights.
9. When fine-tuning on just a few photos of one object, the model draws the whole class (for example all dogs) as this one dog and loses diversity (language drift). The prior preservation loss trains on same-class images generated by the original model itself, so that the model keeps its understanding of the whole class.
10. AnimateDiff freezes the image model and trains only the inserted temporal (motion) module. An image LoRA modifies the weights of the spatial layers, which do not conflict with the motion module, so it can be attached directly to the same base model.
11. Both LoRAs are increments added to the same weights, and the directions they learn may overlap or conflict, so after stacking some features are over-amplified or cancel each other out. Mitigations are to lower each strength, stack only on some layers, or use dedicated merging methods.

</details>

## 14. Key takeaways

- LoRA freezes $$W_0$$ and learns only a low-rank increment $$\Delta W = \frac{\alpha}{r} B A$$, reducing the parameters from $$dk$$ to $$r(d + k)$$.
- $$B$$ is initialized to 0 and $$A$$ is random: the starting point is exactly the original model, and both matrices can learn.
- After training it can be merged into the weights with zero inference overhead; if not merged, the strength $$s$$ can be adjusted at any time, and $$s = 0$$ returns exactly to the original model.
- It saves gradients, optimizer states and storage, but not activations; the learning rate should be about one order of magnitude larger than for full fine-tuning.
- Why low rank is enough: fine-tuning mainly amplifies directions that the original model already has but does not emphasize, so the effective rank of $$\Delta W$$ is low to begin with.
- In SD it is added to attention q/k/v/out by default; $$r = 4$$ has only about 800K parameters (0.09% of the U-Net).
- Classic uses: DreamBooth-style character/object customization (rare token + prior preservation), style LoRAs, and AnimateDiff for video (image LoRAs reused directly, MotionLoRA learning camera motion); multiple LoRAs can be stacked by weight.
- Pitfalls: $$A$$ and $$B$$ cannot both be initialized to 0; freeze the base model first and then inject LoRA; set the LoRA learning rate separately; different tools have different defaults for $$\alpha$$; a LoRA is tied to the base model it was trained on, and after merging into the weights the strength can no longer be adjusted.
