---
date: 2026-11-27 03:54:00 -0800
tags: [Diffusion, T2I-Adapter, Control, Stable Diffusion]
keywords: >-
  T2I-Adapter, spatial conditioning, sketch, canny, depth, pose, segmentation, pixel unshuffle, adapter, frozen U-Net, composable adapters, ControlNet comparison, Stable Diffusion 1.5, SDXL, diffusers, PyTorch.
summary: >-
  How T2I-Adapter adds edge, depth and pose control to a frozen Stable Diffusion with a 77M-parameter, timestep-independent network that runs only once per generation. Covers the architecture, where features are added, composing adapters, and cubic timestep sampling, with an exact SD 1.5 implementation, a Canny adapter trained on FashionMNIST and compared with ControlNet, and Diffusers usage.
layout: note
lang: en
title: "T2I-Adapter: controlling diffusion models with a small adapter"
description: "How T2I-Adapter adds spatial control to a frozen Stable Diffusion with a small, timestep-independent network: architecture, where features are added, why it runs once per generation, composing adapters, cubic timestep sampling, the exact SD 1.5 adapter, a FashionMNIST experiment against ControlNet, and diffusers usage."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# T2I-Adapter: controlling diffusion models with a small adapter

[ControlNet](/deep-learning/en/controlnet/) adds spatial control to [Stable Diffusion](/deep-learning/en/stable-diffusion/) by copying the first half of the U-Net to process the condition map. It works very well, but it is expensive: on SD 1.5 ControlNet has 360M parameters, and it **runs once at every denoising step**.

T2I-Adapter starts from a different observation: the control signal does not need such a large network. A very small convolutional network that is **independent of the timestep** is enough:

1. The condition map (sketch, edges, depth, pose, ...) goes through a small network of about 77M parameters and comes out as feature maps at 4 resolutions.
2. These 4 feature maps are **added directly** to the features of the frozen U-Net encoder at the matching resolutions.
3. The small network sees neither $$z_t$$ nor the timestep $$t$$, so **the whole sampling process needs to compute it only once**, and every step reuses the result.

The price is that control precision is usually slightly lower than ControlNet's. The benefit is that both training and inference are much cheaper, and several adapters can simply be combined by weighted addition.

## References

This post mainly follows the original T2I-Adapter paper [[1]](#ref-1) and the official repository [[2]](#ref-2); the Diffusers usage follows [[3]](#ref-3). Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Mou et al. *T2I-Adapter: Learning Adapters to Dig out More Controllable Ability for Text-to-Image Diffusion Models*. AAAI 2024. [arxiv.org/abs/2302.08453](https://arxiv.org/abs/2302.08453). The architecture (Figure 3 of the paper), multi-scale feature addition, composable control and cubic timestep sampling all come from this paper.
- <a id="ref-2"></a>**[2] Official repository**: TencentARC/T2I-Adapter [github.com/TencentARC/T2I-Adapter](https://github.com/TencentARC/T2I-Adapter). Adapter weights for various conditions, and the training code.
- <a id="ref-3"></a>**[3] Diffusers documentation**: Hugging Face Diffusers: T2I-Adapter [huggingface.co/docs/diffusers/en/using-diffusers/t2i_adapter](https://huggingface.co/docs/diffusers/en/using-diffusers/t2i_adapter). Inference and `MultiAdapter` in [Section 8](#8-using-diffusers).


## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: what spatial conditioning must solve, the cost of ControlNet, the adapter idea | ControlNet has many parameters and runs at every step; the adapter is small and runs once |
| 2 | Notation | $$C$$, $$F_c^i$$, $$F_{\text{enc}}^i$$, $$\omega$$ and their shapes on SD 1.5 |
| 3 | The problem to solve; three forms of conditions; how the starting point differs from ControlNet | We only need to translate a structure signal into features the U-Net understands |
| 4 | Architecture and equations: where features are added, why it runs once, how to combine adapters | Added inside the encoder blocks; sees neither $$z_t$$ nor $$t$$, so one computation per sampling run |
| 5 | The exact layer-by-layer T2I-Adapter on SD 1.5 (77.37M parameters) and how to plug it into the U-Net | pixel unshuffle ×8 + 4 stages of ResBlocks |
| 6 | Training: data, what is frozen, cubic timestep sampling | $$t = (1 - u^3) T$$ favors high noise |
| 7 | Experiment: train a Canny adapter on FashionMNIST and compare with ControlNet | Fast start, slightly lower ceiling, cheap inference |
| 8 | Inference with Diffusers, composing several adapters, writing a training step yourself | Features go through `down_intrablock_additional_residuals` |
| 9 | Comparison with ControlNet | Pick the adapter if speed matters, ControlNet if precision matters |
| 10–12 | Summary, self-check, key takeaways | |

### Prerequisites

- **ControlNet**: freeze SD, copy the encoder, add zero-convolution residuals. This post compares against it throughout; see [the ControlNet post](/deep-learning/en/controlnet/).
- **The SD U-Net**: the encoder has 4 resolutions (64, 32, 16, 8), and the adapter features are added at exactly these 4 levels; see [the Stable Diffusion post](/deep-learning/en/stable-diffusion/).
- **Sampling steps and timesteps in diffusion**: the early, high-noise steps decide structure and the late, low-noise steps fill in details; see [the DDPM post](/deep-learning/en/ddpm-from-scratch/) and [the DDIM post](/deep-learning/en/ddim/).
- **pixel unshuffle**: moves every $$r \times r$$ block of pixels into the channel dimension, so the resolution drops by a factor of $$r$$ and the channels grow by a factor of $$r^2$$, with no information lost.


## 1. Background

### 1.1 What spatial conditioning must solve

Text is good at saying "what to draw", but poor at saying "where, what shape, what pose". The same sentence "a person sitting by the window" fits countless compositions, while designers and illustrators often already have a sketch, an edge map or a human pose and want the result to "follow this outline". This is **spatial conditioning**: besides the text, the generated image must also agree with a **pixel-aligned condition map**.

The most naive approach is to feed the condition map as an extra input and fine-tune the whole Stable Diffusion. Then every new kind of condition (edges, depth, pose, ...) requires retraining a huge network, and it may even damage the model's original drawing ability. A better idea is to **freeze the original model and learn a small extra module** that is solely responsible for feeding the condition map in.

### 1.2 Where ControlNet's cost comes from

[ControlNet](/deep-learning/en/controlnet/) is one way to do exactly that: copy the first half of the U-Net to process the condition map, and add the result back into the frozen U-Net. It controls very precisely, but the cost shows up in two places:

- **Many parameters**: the copied branch has 360M parameters on SD 1.5, which is not light for training or storage.
- **Runs at every step**: the input of the copied branch contains the current noisy image and the timestep, which differ at every denoising step, so the branch must be recomputed at every sampling step. The longer the sampling and the more CFG is used (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)), the more expensive it gets (see [Section 9](#9-comparison-with-controlnet) for concrete numbers).

So the question becomes: to tell the model "where to draw", do we really need a network this big that must be recomputed at every step?

### 1.3 What makes T2I-Adapter clever

T2I-Adapter's answer is no. SD can already draw structured images; what is missing is only an interface that "translates" the condition map into features the U-Net understands. The translation does not need to know which sampling step we are at, so this translator:

- can be very small: about 77M parameters, just a convolutional network;
- looks only at the condition map, not at the noisy image or the timestep, so its output stays **the same throughout sampling**. It therefore needs to be computed only once, and every later step simply reuses it.

The overall flow is: condition map → small network → features at 4 resolutions → added to the matching layers of the frozen U-Net encoder. The details of the architecture are in [Section 4](#4-architecture-and-equations); an intuitive picture of "why once is enough" is in the next subsection, and the derivation is in [Section 4.4](#44-why-it-only-needs-to-run-once). The price is that every timestep receives the same guidance, so the precision is slightly lower than ControlNet's.

### 1.4 A network that sees only the condition map runs once

<figure class="ddpm-fig">
<svg viewBox="0 0 760 230" role="img" aria-label="In 50-step sampling, ControlNet runs at every step while T2I-Adapter runs only once">
  <text x="20" y="40" class="lane">ControlNet</text>
  <text x="20" y="74" class="sm">Input: z_t, t, cond</text>
  <rect x="150" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="161" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="172" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="183" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="194" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="205" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="216" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="227" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="238" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="249" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="260" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="271" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="282" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="293" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="304" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="315" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="326" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="337" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="348" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="359" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="370" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="381" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="392" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="403" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="414" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="425" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="436" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="447" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="458" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="469" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="480" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="491" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="502" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="513" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="524" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="535" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="546" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="557" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="568" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="579" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="590" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="601" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="612" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="623" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="634" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="645" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="656" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="667" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="678" y="58" width="8" height="22" fill="#2a6fdb"/><rect x="689" y="58" width="8" height="22" fill="#2a6fdb"/>
  <text x="700" y="74" class="sm">50 runs</text>
  <text x="20" y="130" class="lane">T2I-Adapter</text>
  <text x="20" y="164" class="sm">Cond. map only</text>
  <rect x="120" y="148" width="22" height="22" fill="#12b76a"/>
  <rect x="150" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="161" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="172" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="183" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="194" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="205" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="216" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="227" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="238" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="249" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="260" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="271" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="282" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="293" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="304" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="315" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="326" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="337" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="348" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="359" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="370" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="381" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="392" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="403" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="414" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="425" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="436" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="447" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="458" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="469" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="480" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="491" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="502" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="513" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="524" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="535" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="546" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="557" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="568" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="579" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="590" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="601" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="612" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="623" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="634" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="645" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="656" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="667" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="678" y="148" width="8" height="22" fill="#d0d5dd"/><rect x="689" y="148" width="8" height="22" fill="#d0d5dd"/>
  <text x="700" y="164" class="sm">1 run</text>
  <text x="150" y="200" class="sm">Gray: the 50 denoising steps of the U-Net, each adding the same adapter features directly</text>
  <text x="150" y="216" class="sm">(With CFG the U-Net runs twice per step, and so does ControlNet)</text>
</svg>
<figcaption>Number of calls of the two methods in 50-step sampling. T2I-Adapter sees neither the noisy latent nor the timestep, so its output is the same throughout sampling and computing it once is enough (Section 4.4).</figcaption>
</figure>

### 1.5 What you should know after reading

After reading this post, you should be able to answer:

- Why spatial conditions need separate handling instead of being stuffed into the text ([Section 3](#3-the-problem-to-solve)).
- The structure of the adapter, where its features are added in the U-Net, and how several adapters are combined ([Section 4](#4-architecture-and-equations)).
- The exact implementation on SD 1.5, and the timestep sampling trick used in training ([Section 5](#5-the-exact-implementation-on-sd-15), [Section 6](#6-training)).
- How an adapter performs when trained on a small dataset ([Section 7](#7-experiment-training-a-canny-adapter-on-fashionmnist)), and how to use it in Diffusers ([Section 8](#8-using-diffusers)).
- Compared with ControlNet, how much cheaper it is, how much precision it gives up, and how to choose ([Section 9](#9-comparison-with-controlnet)).

## 2. Notation

| Symbol | Meaning | Code variable | Shape on SD 1.5 |
|---|---|---|---|
| $$C$$ | Condition map | `cond` | `[B, 3, 512, 512]` (1 channel for sketch and Canny), range $$[0, 1]$$ |
| $$\mathcal{F}_{\text{AD}}$$ | Adapter network | `adapter` | |
| $$F_c = \{F_c^1, \dots, F_c^4\}$$ | The 4 features output by the adapter | `feats` / `adapter_feats` | `[B,320,64,64]` `[B,640,32,32]` `[B,1280,16,16]` `[B,1280,8,8]` |
| $$F_{\text{enc}}^i$$ | Output of the last layer of the $$i$$-th downsampling block of the frozen U-Net | `x` | Same as $$F_c^i$$ |
| $$\omega$$ | Control strength, 1 during training | `scale` / `adapter_conditioning_scale` | Scalar, default 1 |
| $$z_t$$, $$t$$ | Noisy latent, timestep | `noisy` / `sample`, `t` | `[B, 4, 64, 64]`, `[B]` |
| $$c_{\text{text}}$$ | Text condition | `text` / `encoder_hidden_states` | `[B, 77, 768]` |
| $$u$$ | Uniform random number in cubic timestep sampling | `u` | `[B]` |

Relation to the notation used across this site: $$C$$ follows the paper and denotes the condition map, not the channel count used elsewhere on this site (this post writes channel counts as plain numbers). $$T$$ is the total number of training timesteps (1000 for SD), consistent with the discrete-time diffusion notation used across this site.

## 3. The problem to solve

### 3.1 Giving "where to draw" a signal

Text is good at saying "what to draw" but poor at saying "where, what shape, what pose". Conditions for a diffusion model fall roughly into three kinds by form:

| Form | Shape | Examples | How it is usually injected |
|---|---|---|---|
| Global vector | `[B, D]` | Class label, CLIP image embedding | Added to the time embedding, or projected into a few tokens |
| Token sequence | `[B, L, D]` | Text, image patch features | cross-attention |
| Spatial map | `[B, C, H, W]` | Sketch, edges, depth, pose, segmentation | **Aligned by resolution and added to the convolutional features** |

T2I-Adapter and ControlNet both handle the third kind: the condition map is pixel-aligned with the output image, so the most natural approach is to add the condition features at "the same position" in the U-Net. (IP-Adapter handles the first two kinds; see [the IP-Adapter post](/deep-learning/en/ip-adapter/).)

### 3.2 Starting point: the pretrained model can already generate structure

The paper's observation is that SD already has a strong ability to generate structure, but the text interface cannot specify structure precisely. So what has to be learned is not "how to draw this structure" but "**how to translate an external structure signal into features the U-Net understands**". This translation task is much simpler than generation itself, and a small network is enough. [[1]](#ref-1)

This leads to two design choices:

- The original model is **completely frozen**, so adding control does not make it lose its original abilities.
- The adapter is just a mapping from the condition map to features, and it **does not need to know the current noisy image or timestep**.

The second point is the most fundamental difference from ControlNet: the input of ControlNet's copied branch contains $$z_t$$ and $$t$$, so its result differs at every step, whereas the output of T2I-Adapter depends only on the condition map.

> **Pitfalls**
>
> 1. **"Lightweight" is relative to ControlNet.** The full adapter for SD 1.5 still has 77M parameters, about 300 MB in fp32, much larger than a LoRA (see [the LoRA post, Section 4](/deep-learning/en/lora/#4-the-lora-formula)).
> 2. **An adapter is tied to its base model.** It learns "what to add to these particular features of this U-Net", so a base model with a different channel count or structure (for example SD 1.5 vs. SDXL) needs its own adapter. Fine-tuned models with the same structure (community SD 1.5 fine-tunes) can usually use it directly.

## 4. Architecture and equations

### 4.1 Overall data flow

<figure class="ddpm-fig">
<svg viewBox="0 0 760 400" role="img" aria-label="Overall architecture of T2I-Adapter">
  <defs><marker id="ta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="tr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d92d20"/></marker></defs>
  <rect x="8" y="8" width="744" height="170" rx="10" fill="#eef4ff" stroke="#c7d7fe"/>
  <text x="20" y="30" class="lane">Frozen U-Net encoder (runs at every denoising step)</text>
  <text x="740" y="30" text-anchor="end" class="sm">Text → cross-attention (unchanged)</text>
  <rect x="20" y="60" width="80" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="60" y="80" text-anchor="middle">z</text><text x="60" y="96" text-anchor="middle" class="sm">64×64×4</text>
  <rect x="125" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="180" y="80" text-anchor="middle">Down 1</text><text x="180" y="96" text-anchor="middle" class="sm">320 · 64×64</text>
  <rect x="260" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="315" y="80" text-anchor="middle">Down 2</text><text x="315" y="96" text-anchor="middle" class="sm">640 · 32×32</text>
  <rect x="395" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="450" y="80" text-anchor="middle">Down 3</text><text x="450" y="96" text-anchor="middle" class="sm">1280 · 16×16</text>
  <rect x="530" y="60" width="110" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="585" y="80" text-anchor="middle">Down 4</text><text x="585" y="96" text-anchor="middle" class="sm">1280 · 8×8</text>
  <rect x="665" y="60" width="78" height="44" rx="7" fill="#fff" stroke="#2a6fdb"/><text x="704" y="80" text-anchor="middle">Mid + Up</text><text x="704" y="96" text-anchor="middle" class="sm">→ noise</text>
  <line x1="100" y1="82" x2="123" y2="82" stroke="#475467" marker-end="url(#ta)"/>
  <line x1="235" y1="82" x2="258" y2="82" stroke="#475467" marker-end="url(#ta)"/>
  <line x1="370" y1="82" x2="393" y2="82" stroke="#475467" marker-end="url(#ta)"/>
  <line x1="505" y1="82" x2="528" y2="82" stroke="#475467" marker-end="url(#ta)"/>
  <line x1="640" y1="82" x2="663" y2="82" stroke="#475467" marker-end="url(#ta)"/>
  <circle cx="180" cy="140" r="10" fill="#fff" stroke="#d92d20"/><text x="180" y="145" text-anchor="middle" style="fill:#d92d20">+</text>
  <circle cx="315" cy="140" r="10" fill="#fff" stroke="#d92d20"/><text x="315" y="145" text-anchor="middle" style="fill:#d92d20">+</text>
  <circle cx="450" cy="140" r="10" fill="#fff" stroke="#d92d20"/><text x="450" y="145" text-anchor="middle" style="fill:#d92d20">+</text>
  <circle cx="585" cy="140" r="10" fill="#fff" stroke="#d92d20"/><text x="585" y="145" text-anchor="middle" style="fill:#d92d20">+</text>
  <line x1="180" y1="130" x2="180" y2="106" stroke="#d92d20" marker-end="url(#tr)"/>
  <line x1="315" y1="130" x2="315" y2="106" stroke="#d92d20" marker-end="url(#tr)"/>
  <line x1="450" y1="130" x2="450" y2="106" stroke="#d92d20" marker-end="url(#tr)"/>
  <line x1="585" y1="130" x2="585" y2="106" stroke="#d92d20" marker-end="url(#tr)"/>
  <text x="196" y="160" class="sm">× ω</text><text x="331" y="160" class="sm">× ω</text><text x="466" y="160" class="sm">× ω</text><text x="601" y="160" class="sm">× ω</text>
  <rect x="8" y="196" width="744" height="196" rx="10" fill="#fffbeb" stroke="#fde68a"/>
  <text x="20" y="218" class="lane">T2I-Adapter (trainable)</text>
  <rect x="20" y="300" width="80" height="44" rx="7" fill="#fff" stroke="#475467"/><text x="60" y="320" text-anchor="middle">Cond. map</text><text x="60" y="336" text-anchor="middle" class="sm">512×512</text>
  <rect x="20" y="236" width="80" height="44" rx="7" fill="#fff" stroke="#f79009"/><text x="60" y="254" text-anchor="middle" class="sm">unshuffle ×8</text><text x="60" y="270" text-anchor="middle" class="sm">+ conv_in</text>
  <line x1="60" y1="300" x2="60" y2="282" stroke="#475467" marker-end="url(#ta)"/>
  <rect x="125" y="236" width="110" height="60" rx="7" fill="#fff" stroke="#f79009"/><text x="180" y="256" text-anchor="middle">Stage 1</text><text x="180" y="272" text-anchor="middle" class="sm">2 × ResBlock</text><text x="180" y="287" text-anchor="middle" class="sm">320 · 64×64</text>
  <rect x="260" y="236" width="110" height="60" rx="7" fill="#fff" stroke="#f79009"/><text x="315" y="256" text-anchor="middle">Stage 2</text><text x="315" y="272" text-anchor="middle" class="sm">2 × ResBlock</text><text x="315" y="287" text-anchor="middle" class="sm">640 · 32×32</text>
  <rect x="395" y="236" width="110" height="60" rx="7" fill="#fff" stroke="#f79009"/><text x="450" y="256" text-anchor="middle">Stage 3</text><text x="450" y="272" text-anchor="middle" class="sm">2 × ResBlock</text><text x="450" y="287" text-anchor="middle" class="sm">1280 · 16×16</text>
  <rect x="530" y="236" width="110" height="60" rx="7" fill="#fff" stroke="#f79009"/><text x="585" y="256" text-anchor="middle">Stage 4</text><text x="585" y="272" text-anchor="middle" class="sm">2 × ResBlock</text><text x="585" y="287" text-anchor="middle" class="sm">1280 · 8×8</text>
  <line x1="100" y1="258" x2="123" y2="258" stroke="#475467" marker-end="url(#ta)"/>
  <line x1="235" y1="266" x2="258" y2="266" stroke="#475467" marker-end="url(#ta)"/>
  <line x1="370" y1="266" x2="393" y2="266" stroke="#475467" marker-end="url(#ta)"/>
  <line x1="505" y1="266" x2="528" y2="266" stroke="#475467" marker-end="url(#ta)"/>
  <text x="315" y="320" text-anchor="middle" class="sm">Stages 2–4: AvgPool ↓2 first</text>
  <path d="M180,236 L180,151" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#tr)"/>
  <path d="M315,236 L315,151" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#tr)"/>
  <path d="M450,236 L450,151" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#tr)"/>
  <path d="M585,236 L585,151" fill="none" stroke="#d92d20" stroke-width="1.6" marker-end="url(#tr)"/>
  <text x="460" y="350" class="sm">Input: condition map only (no z_t, no t)</text>
  <text x="460" y="368" class="sm">Computed once, reused at every step</text>
  <text x="125" y="350" class="sm">Red: the 4 features F_c, added after × ω</text>
</svg>
<figcaption>Data flow of T2I-Adapter (redrawn from Figure 3 of the paper, with the concrete channel counts of SD 1.5). The top part is the frozen U-Net encoder and the bottom part is the adapter. The 4 adapter features are added to the features inside the 4 downsampling blocks; after the addition, the features both continue downward and enter the skip connections used by the decoder.</figcaption>
</figure>

### 4.2 Equations

Denote the features of the frozen U-Net encoder at scale $$i$$ by $$F_{\text{enc}}^i$$, the adapter by $$\mathcal{F}_{\text{AD}}$$, and the condition map by $$C$$ [[1]](#ref-1):

$$
F_c = \mathcal{F}_{\text{AD}}(C) = \{F_c^1, F_c^2, F_c^3, F_c^4\},\qquad
\hat F_{\text{enc}}^i = F_{\text{enc}}^i + \omega \cdot F_c^i,\quad i = 1, \dots, 4
$$

$$\omega$$ is the control strength at inference time (called `adapter_conditioning_scale` in Diffusers) and equals 1 during training. The training objective is still the ordinary noise-prediction MSE, only with the extra condition $$C$$:

$$
\mathcal{L} = \mathbb{E}_{z_0,\,t,\,c_{\text{text}},\,C,\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta\big(z_t,\ t,\ c_{\text{text}},\ \mathcal{F}_{\text{AD}}(C)\big)\big\rVert_2^2\Big]
$$

The gradient updates only the parameters of $$\mathcal{F}_{\text{AD}}$$; the U-Net, the VAE (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)) and the text encoder are all frozen. The shape of each symbol on SD 1.5 is listed in [Section 2](#2-notation).

### 4.3 Where exactly the features are added

Each of the 4 downsampling blocks of the SD 1.5 encoder consists of "ResBlock → Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart))" repeated twice, followed (in the first 3 blocks) by a downsampling convolution. The adapter features are added **to the output of the last ResBlock/Transformer pair of each block, before downsampling**:

```text
Down 1:  Res → Attn → Res → Attn → (+ ω·F_c^1) → skip → Downsample → skip
Down 2:  Res → Attn → Res → Attn → (+ ω·F_c^2) → skip → Downsample → skip
Down 3:  Res → Attn → Res → Attn → (+ ω·F_c^3) → skip → Downsample → skip
Down 4:  Res → Res → (+ ω·F_c^4) → skip
```

This is quite different from ControlNet:

| | Where it is added | After the addition |
|---|---|---|
| ControlNet | The 12 skip connections and the middle-layer output | Used only by the decoder; **does not change the features the encoder continues to compute** |
| T2I-Adapter | Features inside the 4 downsampling blocks | Goes into the skip connection **and also continues down into the deeper encoder layers** |

So the condition added by T2I-Adapter is processed further by the later encoder layers, and 4 features are enough to influence the whole network. ControlNet only modifies the skip connections, so it has to prepare a residual for every one of them. In Diffusers the two kinds of injection are two different arguments: ControlNet uses `down_block_additional_residuals` (added to the skips), and T2I-Adapter uses `down_intrablock_additional_residuals` (added inside the blocks).

### 4.4 Why it only needs to run once

The only input of the adapter is the condition map $$C$$. $$C$$ does not change within one generation, so neither does $$F_c$$:

$$
\underbrace{F_c = \mathcal{F}_{\text{AD}}(C)}_{\text{computed once before sampling}}\quad\longrightarrow\quad
\epsilon_\theta(z_t,\ t,\ c_{\text{text}},\ F_c),\quad t = T, \dots, 1
$$

With 50 sampling steps, the extra cost of T2I-Adapter is one forward pass of a small network. ControlNet needs 50 forward passes of "half a U-Net" (twice that with CFG). This is the main reason the paper stresses that the method is "simple and lightweight".

The drawback comes from the same place: the adapter does not know how much noise there currently is, so it can only give the same guidance to every timestep. ControlNet can handle composition at high noise and details at low noise; the adapter cannot. The timestep sampling trick in [Section 6.2](#62-non-uniform-timestep-sampling) is meant to mitigate this problem.

### 4.5 Combining multiple adapters

Since an adapter's output is just an increment added to the features, several conditions (for example sketch + color, or pose + depth) can be combined by a simple weighted sum [[1]](#ref-1):

$$
F_c = \sum_{k=1}^{K} \omega_k\, \mathcal{F}_{\text{AD}}^k(C_k)
$$

Each adapter is trained separately, and **no retraining is needed** when combining them. The paper calls this composable controlling. As with [stacking LoRAs](/deep-learning/en/lora/), the network as a whole is nonlinear, so when two conditions conflict (for example a sketch and a depth map that disagree) the result gets worse, and the weights usually need to be turned down.

> **Pitfalls**
>
> 1. **The features are added inside the blocks, not on the skips.** If you implement this yourself and add the adapter features to the skips like ControlNet residuals, the code runs, but the condition does not reach the deeper encoder layers and the result is much worse. Diffusers uses different argument names for the two kinds of injection (see pitfall 1 in [Section 8.3](#83-writing-a-training-step-yourself)).
> 2. **The adapter has no zero initialization** (see [the neural network basics post, Section 6.2](/deep-learning/en/nn-basics/#62-zero-initialization-letting-a-new-module-start-by-doing-nothing)). Unlike ControlNet, the paper's adapter uses ordinary initialization, so it perturbs the U-Net features right from the start of training. In the small experiment in [Section 7](#7-experiment-training-a-canny-adapter-on-fashionmnist), the samples at step 0 are already clearly scrambled. The upside is that there is no ControlNet-style "nothing happens for the first few hundred steps and then it suddenly converges": the control effect starts to improve from the very first step. If you want the starting point to be exactly the original model, you can add a zero-initialized 1×1 convolution after each output; this is an optional modification, not the paper's original recipe.
> 3. **Running once applies only to inference.** During training the condition maps differ from batch to batch, so the adapter needs a forward and a backward pass at every step.

## 5. The exact implementation on SD 1.5

Below is an implementation that matches the official full SD 1.5 adapter (`FullAdapter` in Diffusers) layer by layer. [[2]](#ref-2)

#### Minimal version: how the condition map gets to latent resolution

This example shows how the first step of the adapter, pixel unshuffle, brings a 512×512 condition map to latent resolution, and counts how many times each method is called in 50-step sampling:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
cond = torch.rand(1, 3, 512, 512)  # condition map (edges, depth, ...), range [0, 1]
x = nn.PixelUnshuffle(8)(cond)     # move each 8x8 pixel block into the channel dim
print(tuple(x.shape))              # (1, 192, 64, 64): same resolution as the SD latent

calls = {"adapter": 0, "controlnet": 0}
adapter = nn.Conv2d(192, 320, 1)                # stand-in for the real adapter: sees only cond
def run_adapter(c):
    calls["adapter"] += 1
    return adapter(c)

def run_controlnet(z, t, c):                  # ControlNet sees z_t and t: recomputed each step
    calls["controlnet"] += 1
    return z + c.mean() * t

feats = run_adapter(x)                          # computed once before sampling
z = torch.randn(1, 4, 64, 64)
for t in torch.linspace(1, 0, 50):              # 50 steps; with CFG, 2 forward passes per step
    for _ in range(2):
        _ = feats                               # adapter: reuse the same features each step
        _ = run_controlnet(z, t, x)
print(calls)                                    # {'adapter': 1, 'controlnet': 100}
```

### 5.1 The adapter itself

The first step is **pixel unshuffle**: it rearranges every $$8 \times 8$$ block of the $$512 \times 512$$ condition map into channels, giving $$64 \times 64 \times 192$$. It has no parameters, yet it brings the resolution straight to the latent's $$64 \times 64$$. After that come 4 stages, each made of 2 residual blocks without normalization layers:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdapterResnetBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.block2 = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return x + self.block2(F.relu(self.block1(x)))            # no norm layer, no timestep


class AdapterBlock(nn.Module):
    def __init__(self, in_channels, out_channels, down=False):
        super().__init__()
        self.downsample = nn.AvgPool2d(2, stride=2, ceil_mode=True) if down else None
        self.in_conv = (nn.Conv2d(in_channels, out_channels, 1)
                        if in_channels != out_channels else None)
        self.resnets = nn.Sequential(AdapterResnetBlock(out_channels),
                                     AdapterResnetBlock(out_channels))

    def forward(self, x):
        if self.downsample is not None:
            x = self.downsample(x)
        if self.in_conv is not None:
            x = self.in_conv(x)
        return self.resnets(x)


class FullAdapter(nn.Module):
    """Condition map [B, 3, 512, 512] → 4 features:
    [B,320,64,64] [B,640,32,32] [B,1280,16,16] [B,1280,8,8]"""
    def __init__(self, in_channels=3, channels=(320, 640, 1280, 1280), downscale_factor=8):
        super().__init__()
        # 512×512×3 → 64×64×192, no params
        self.unshuffle = nn.PixelUnshuffle(downscale_factor)
        self.conv_in = nn.Conv2d(in_channels * downscale_factor ** 2, channels[0], 3,
                                 padding=1)
        self.body = nn.ModuleList([
            AdapterBlock(channels[0], channels[0]),
            AdapterBlock(channels[0], channels[1], down=True),
            AdapterBlock(channels[1], channels[2], down=True),
            AdapterBlock(channels[2], channels[3], down=True),
        ])

    def forward(self, cond):
        x = self.conv_in(self.unshuffle(cond))
        feats = []
        for block in self.body:
            x = block(x)
            feats.append(x)
        return feats
```

```python
adapter = FullAdapter()
print(sum(p.numel() for p in adapter.parameters()))            # 77369280, ~77M as in the paper
# 77000640 (sketch, Canny)
print(sum(p.numel() for p in FullAdapter(in_channels=1).parameters()))
with torch.no_grad():
    print([tuple(f.shape) for f in adapter(torch.randn(1, 3, 512, 512))])
# [(1, 320, 64, 64), (1, 640, 32, 32), (1, 1280, 16, 16), (1, 1280, 8, 8)]
```

Most of the parameters are in the $$3 \times 3$$ convolutions of Stages 3 and 4 (1280 channels, about 14.75M parameters each). For comparison, the SD 1.5 ControlNet has 361M parameters, and the U-Net itself 860M.

### 5.2 Plugging into the U-Net

Using the `SD15UNet` from [the SD post](/deep-learning/en/stable-diffusion/), we rewrite its forward with just one extra step: after the last ResBlock/Transformer pair of each downsampling block, add $$\omega \cdot F_c^i$$.

```python
def sd15_forward_with_adapter(unet, sample, timesteps, context, adapter_feats, scale=1.0):
    """SD15UNet forward with one extra step: add F_c after the last resnet/attention pair
    of each downsampling block"""
    timesteps = torch.as_tensor(timesteps, device=sample.device)
    timesteps = timesteps.reshape(-1).expand(sample.shape[0])
    temb = unet.time_mlp(sinusoidal_timestep_embedding(timesteps, 320).to(sample.dtype))

    x = unet.conv_in(sample)
    skips = [x]
    for block, feat in zip(unet.down_blocks, adapter_feats):
        for i, resnet in enumerate(block.resnets):
            x = resnet(x, temb)
            if block.attentions is not None:
                x = block.attentions[i](x, context)
            if i == len(block.resnets) - 1:
                x = x + scale * feat  # F_enc^i ← F_enc^i + ω·F_c^i
            skips.append(x)           # store after adding: the skip carries the condition too
        if block.downsample is not None:
            x = block.downsample(x)
            skips.append(x)

    x = unet.mid_block(x, temb, context)
    for block in unet.up_blocks:
        x = block(x, skips, temb, context)
    return unet.conv_out(F.silu(unet.conv_norm_out(x)))
```

We check two things: with $$\omega = 0$$ the output is identical to the original U-Net, and with $$\omega = 1$$ the output changes. A small $$16 \times 16$$ latent (corresponding to a $$128 \times 128$$ condition map) is enough:

```python
torch.manual_seed(0)
unet = SD15UNet().eval()
z, t, text = torch.randn(1, 4, 16, 16), torch.tensor([500]), torch.randn(1, 77, 768)
cond = torch.randn(1, 3, 128, 128)  # a 16×16 latent corresponds to a 128×128 condition map
with torch.no_grad():
    feats = adapter(cond)                                      # computed once per sampling run
    ref = unet(z, t, text)
    out0 = sd15_forward_with_adapter(unet, z, t, text, feats, scale=0.0)
    assert torch.allclose(out0, ref, atol=1e-5)                 # ω = 0: same as base
    out1 = sd15_forward_with_adapter(unet, z, t, text, feats)
    print((out1 - ref).abs().mean() > 0)                         # tensor(True)
```

When sampling, put `feats = adapter(cond)` **outside** the sampling loop, and pass the same `feats` in at every step of the loop.

> **Pitfalls**
>
> 1. **The condition map must have 8 times the resolution of the latent.** After pixel unshuffle the resolution must match the latent so that the 4 features line up with the 4 blocks. When generating non-512 sizes, resize the condition map to the corresponding 8× size too, preferably a multiple of 64 (so that no odd size appears after the 3 downsamplings).
> 2. **SDXL has a different structure.** The SDXL U-Net has only 3 resolutions and different channel counts, and its adapter (`FullAdapterXL` in Diffusers) differs in the number of layers and in where it downsamples, so an SD 1.5 adapter cannot be used with it.

## 6. Training

### 6.1 Data and what is frozen

Each kind of condition gets its own adapter. The data are "image + text + condition map" triples, where the condition maps are all **extracted automatically from the image**:

| Condition | How it is obtained | Channels |
|---|---|---|
| Sketch | Lines extracted by an edge detection model (such as PiDiNet) | 1 |
| Canny | `cv2.Canny` | 1 |
| Depth | Monocular depth estimation (such as MiDaS) | 3 |
| Pose (keypose) | Human keypoint detection, drawn as a skeleton image | 3 |
| Segmentation | Semantic segmentation, colored by class | 3 |
| Color | The image heavily downsampled and then enlarged, giving a map of color blocks | 3 |

Besides these spatial conditions, the paper also has a **style adapter**: a CLIP image encoder (see [the ViT and CLIP post, Section 4](/deep-learning/en/vit-clip/#4-clip)) extracts the features of a reference image and turns them into a few tokens appended after the text tokens. It does not use the convolutional structure above, and its idea is closer to the later IP-Adapter. [The IP-Adapter post, Section 4.4](/deep-learning/en/ip-adapter/#44-why-decoupling-is-necessary) discusses why "appending after the text" works worse than a decoupled cross-attention (see [the LDM post, Section 8.1](/deep-learning/en/latent-diffusion/#81-cross-attention-a-general-interface-for-conditions)).

During training the U-Net, VAE and text encoder are all frozen, and only the adapter is trained. Because the network is small and the forward pass does not go through a copy of the U-Net, training is much cheaper than for ControlNet.

### 6.2 Non-uniform timestep sampling

The paper analyzes a phenomenon: **the generated structure is mainly decided early in sampling (the high-noise stage)**. If the adapter is added only in the second half of sampling, the control is very weak; if it is added only in the first half, the structure is basically already fixed. [[1]](#ref-1)

But in ordinary training $$t$$ is sampled uniformly from $$[0, T)$$, so the high-noise timesteps make up only part of the samples. The paper switches to a cubic function so that $$t$$ lands more often on large values:

$$
u \sim \mathcal{U}(0, 1),\qquad t = \big(1 - u^3\big) \cdot T
$$

$$u^3$$ is biased toward 0, so $$1 - u^3$$ is biased toward 1 and $$t$$ toward $$T$$. For example, the probability of $$t > T/2$$ goes from 0.5 under uniform sampling to $$0.5^{1/3} \approx 0.79$$.

```python
def sample_timesteps_cubic(batch_size, num_train_timesteps=1000, device="cpu"):
    u = torch.rand(batch_size, device=device)
    t = (1 - u ** 3) * num_train_timesteps                 # biased toward large t (high noise)
    return t.long().clamp_(0, num_train_timesteps - 1)


t = sample_timesteps_cubic(100000)
print((t >= 500).float().mean())                                # about 0.79; uniform gives 0.5
```

This is the same issue as the limitation described in [Section 4.4](#44-why-it-only-needs-to-run-once): the adapter can only give all timesteps the same features, so we let it first learn the timesteps that matter most for structure.

> **Pitfalls**
>
> 1. **The condition map must be strictly aligned with the image.** Data augmentation (random crop, flip) must apply exactly the same transform to the image and the condition map, otherwise the adapter learns misaligned control.
> 2. **Preprocessing must match between training and inference.** If you train on sketches extracted by PiDiNet but feed hand-drawn sketches at inference, or train with Canny thresholds 100/200 and use other thresholds at inference, the results get worse.
> 3. **Multiply the latent by `scaling_factor`.** As in all SD training, the latent encoded by the VAE must be multiplied by 0.18215 before noise is added (see the code in [Section 8.3](#83-writing-a-training-step-yourself)). Forgetting it raises no error, but the trained adapter will not match the distribution of the base model.

## 7. Experiment: training a Canny adapter on FashionMNIST

We use **exactly the same** setup as [the ControlNet post, Section 6](/deep-learning/en/controlnet/#6-experiments-training-a-canny-controlnet-on-fashionmnist) and only replace the ControlNet branch with a T2I-Adapter, so the two can be compared directly:

- Frozen base: the class-conditional Tiny U-Net trained in the DDPM post (FashionMNIST, $$T = 300$$, 48 base channels, 460K parameters), which has two resolutions ($$28 \times 28$$ and $$14 \times 14$$).
- Condition: edge maps extracted by OpenCV Canny (thresholds 50/150).
- Training: batch 64, AdamW (see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw)), learning rate $$10^{-4}$$, 2000 steps, class labels dropped with 50% probability; uniform timestep sampling (kept the same as in the ControlNet experiment).
- Evaluation: use the edge maps of the first 64 test images as conditions, give no class, and run DDIM (see [the DDIM post, Section 3](/deep-learning/en/ddim/#3-constructing-a-reverse-process-that-can-skip-steps)) for 20 steps; extract Canny edges from the generated images and compute the F1 against the condition edge maps (with a 1-pixel tolerance). Without control, F1 is about 0.64.

### 7.1 Tiny T2I-Adapter

The base has only two resolutions, so the adapter needs only two levels: the first outputs 48 channels at $$28 \times 28$$, and the second applies AvgPool to $$14 \times 14$$ and a 1×1 convolution up to 96 channels. The images are small, so pixel unshuffle is not needed:

```python
class TinyT2IAdapter(nn.Module):
    """Condition map [B, 1, H, W] → [f0: [B, c, H, W], f1: [B, 2c, H/2, W/2]]
    matching the two resolutions of the Tiny U-Net"""
    def __init__(self, cond_channels=1, base_channels=48):
        super().__init__()
        c = base_channels
        self.conv_in = nn.Conv2d(cond_channels, c, 3, padding=1)
        self.stage0 = nn.Sequential(AdapterResnetBlock(c), AdapterResnetBlock(c))
        self.down = nn.AvgPool2d(2)
        self.in_conv1 = nn.Conv2d(c, 2 * c, 1)
        self.stage1 = nn.Sequential(AdapterResnetBlock(2 * c), AdapterResnetBlock(2 * c))

    def forward(self, cond):
        f0 = self.stage0(self.conv_in(cond))                       # [B, c, H, W]
        f1 = self.stage1(self.in_conv1(self.down(f0)))             # [B, 2c, H/2, W/2]
        return [f0, f1]


def tiny_unet_forward_with_adapter(unet, x_t, t, labels, feats, scale=1.0):
    """Frozen ClassConditionedTinyUNet; add adapter features to the encoder features
    at both resolutions"""
    emb = unet.time_mlp(sinusoidal_timestep_embedding(t, unet.time_dim))
    emb = emb + unet.class_embedding(labels)
    skip = unet.encoder(x_t, emb) + scale * feats[0]              # level 1: into skip and down
    h = unet.bottleneck(unet.down(skip), emb) + scale * feats[1]  # level 2
    h = unet.attention(h)
    h = torch.cat([unet.up(h), skip], dim=1)
    return unet.output(unet.decoder(h, emb))
```

This adapter has **236,160** parameters; the control branch in the ControlNet experiment has 328,433.

### 7.2 Results

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/t2i-adapter/f1_vs_controlnet.png" alt="Edge F1 of T2I-Adapter and ControlNet as a function of training steps">
  <figcaption>Edge F1 as a function of training steps. The dashed (blue) line is the zero-initialized ControlNet from the ControlNet post under the same setup; the dotted line is the level without control.</figcaption>
</figure>

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/t2i-adapter/samples.png" alt="Samples generated during T2I-Adapter training, and ControlNet at the same step count">
  <figcaption>Same edge maps, same $$x_T$$, no class given. The middle rows are the adapter's results after N training steps, and the second-to-last row is the ControlNet trained for 2000 steps.</figcaption>
</figure>

| | ControlNet | T2I-Adapter |
|---|---|---|
| Trainable parameters | 328,433 | 236,160 |
| F1 at step 0 | 0.62 (equals the base) | 0.71 (already perturbed) |
| F1 at step 2000 | 0.849 | 0.820 |
| Generate 64 images, DDIM 20 steps (CPU) | 1.90 s | 1.45 s |

(All F1 values are computed on the 64 evaluation images; the level without control is 0.64; running the frozen base alone takes 1.21 s. The ControlNet column comes from the same training run as in [the ControlNet post, Section 6](/deep-learning/en/controlnet/#6-experiments-training-a-canny-controlnet-on-fashionmnist).)

- **The start is completely different.** ControlNet's F1 does not move for the first 250 steps (the zero convolutions make the output equal to the base) and starts to rise suddenly at around step 300. The adapter has no zero initialization and already changes the output at step 0, so its F1 rises from the first step and stays ahead for the first 500 steps. But the step-0 samples also show the cost: an adapter with ordinary initialization scrambles the generated images at first (second row in the figure above).
- **ControlNet has higher final precision.** ControlNet overtakes after 600 steps, and at 2000 steps it is 0.849 against 0.820. In the samples, the adapter follows the outlines of shoes and tops well, but the trousers in column 3 do not come out as trousers while ControlNet gets them right (in column 4 neither does well). This agrees with the paper and with community experience: T2I-Adapter controls the large-scale structure but its detail precision is below ControlNet's. The reason is also straightforward: the adapter does not know the current $$z_t$$ and $$t$$, and can only give all timesteps the same features.
- **Inference overhead is small.** When the adapter features are computed only once, it adds 0.24 s over the base, against 0.69 s for ControlNet. If the adapter is written to be recomputed at every step (the wrong but common way), the time becomes 2.38 s, slower than ControlNet: this small adapter runs its convolutions at the full $$28 \times 28$$ resolution, which is not cheap relative to such a tiny base. On SD the U-Net is far larger than the adapter, and the advantage of "computing once" is much more pronounced.

Next we sweep the features multiplied by $$\omega$$ at inference (the adapter trained for 2000 steps):

| $$\omega$$ | 0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| Edge F1 (64 images) | 0.62 | 0.72 | 0.82 | 0.90 | 0.94 |

$$\omega = 0$$ falls back exactly to the base, and a larger $$\omega$$ follows the edge map more closely, matching the behavior of ControlNet's control scale. F1 is higher for $$\omega > 1$$, but this is a setting never seen in training, and on SD the usual side effects are stiff textures and oversaturated colors.

> **Pitfalls (experiment)**
>
> 1. **Compare under the same setup.** Here the base, data, condition, learning rate, batch size, label-drop ratio, evaluation set and $$x_T$$ are all identical to the ControlNet experiment, with only the control module changed; that is what makes the curves comparable.
> 2. **One seed, a small model.** The exact steps and F1 gaps vary with the seed; this only shows the trend: the adapter starts fast, has a slightly lower ceiling, and is cheap at inference.
> 3. **When timing, put the adapter outside the sampling loop.** Otherwise you measure "run the adapter at every step", which wipes out its biggest advantage.

## 8. Using Diffusers

### 8.1 Inference

A Canny adapter on SDXL [[3]](#ref-3):

```python
import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionXLAdapterPipeline, T2IAdapter

# 1. Condition map: Canny edges, single channel
image = np.array(Image.open("input.png").convert("RGB").resize((1024, 1024)))
cond_image = Image.fromarray(cv2.Canny(image, 100, 200))       # mode 'L', [1024, 1024]

# 2. Load
adapter = T2IAdapter.from_pretrained(
    "TencentARC/t2i-adapter-canny-sdxl-1.0", torch_dtype=torch.float16)
pipe = StableDiffusionXLAdapterPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", adapter=adapter, torch_dtype=torch.float16,
).to("cuda")

# 3. Generate
out = pipe(
    prompt="a futuristic building at sunset, high quality",
    negative_prompt="blurry, low quality",
    image=cond_image,
    num_inference_steps=30,
    guidance_scale=7.5,                    # CFG, controls the text
    adapter_conditioning_scale=0.8,        # ω, controls the condition map
    adapter_conditioning_factor=1.0,       # use the adapter in the first X% of denoising steps
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
```

SD 1.5 uses `StableDiffusionAdapterPipeline`. Loading works the same way; just switch to the SD 1.5 adapter weights and base model:

```python
from diffusers import StableDiffusionAdapterPipeline, T2IAdapter

adapter = T2IAdapter.from_pretrained("TencentARC/t2iadapter_canny_sd15v2",
                                     torch_dtype=torch.float16)
pipe = StableDiffusionAdapterPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", adapter=adapter, torch_dtype=torch.float16,
).to("cuda")
# cond channels must match: 1 for sketch/Canny, 3 for depth/pose
print(adapter.config.in_channels)
```

`adapter_conditioning_factor` corresponds to the observation in [Section 6.2](#62-non-uniform-timestep-sampling): setting it to 0.5 adds the adapter features only in the first half of the denoising steps (the high-noise ones) and lets the model generate details freely in the second half. The structure stays basically the same, and textures and details often look more natural.

### 8.2 Composing multiple adapters

```python
from diffusers import MultiAdapter

adapters = MultiAdapter([adapter_sketch, adapter_depth])   # two independently trained adapters
pipe = StableDiffusionAdapterPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", adapter=adapters,
    torch_dtype=torch.float16,
).to("cuda")
out = pipe(
    prompt="a cozy living room",
    image=[sketch_image, depth_image],                           # one per adapter
    adapter_conditioning_scale=[0.8, 0.6],                       # ω_k from Section 4.5
).images[0]
```

### 8.3 Writing a training step yourself

Compared with the training step in [the ControlNet post, Section 9.2](/deep-learning/en/controlnet/#92-one-training-step), there are three differences: the adapter does not take $$z_t$$ and $$t$$; timesteps use cubic sampling; and the features are passed to the U-Net through `down_intrablock_additional_residuals`.

```python
import torch
import torch.nn.functional as F
from diffusers import T2IAdapter

# adapter = T2IAdapter(in_channels=1, channels=[320, 640, 1280, 1280],
#                      num_res_blocks=2, downscale_factor=8, adapter_type="full_adapter")
# vae / text_encoder / unet all requires_grad_(False)
# only adapter.parameters() go into the optimizer

def t2i_adapter_training_step(batch, vae, text_encoder, unet, adapter, noise_scheduler):
    # batch["pixel_values"]: target images [B, 3, 512, 512], range [-1, 1]
    # batch["conditioning_pixel_values"]: condition maps [B, 1, 512, 512], range [0, 1]
    # batch["input_ids"]: [B, 77]
    with torch.no_grad():
        latents = vae.encode(batch["pixel_values"]).latent_dist.sample()
        latents = latents * vae.config.scaling_factor           # 0.18215, don't forget
        text = text_encoder(batch["input_ids"])[0]               # [B, 77, 768]

    noise = torch.randn_like(latents)
    num_t = noise_scheduler.config.num_train_timesteps
    t = sample_timesteps_cubic(latents.shape[0], num_t, latents.device)   # Section 6.2
    noisy = noise_scheduler.add_noise(latents, noise, t)

    feats = adapter(batch["conditioning_pixel_values"])          # 4 features; no noisy, no t
    pred = unet(noisy, t, encoder_hidden_states=text,           # frozen, but not under no_grad
                down_intrablock_additional_residuals=[f for f in feats]).sample
    return F.mse_loss(pred.float(), noise.float())
```

> **Pitfalls**
>
> 1. **The argument name is `down_intrablock_additional_residuals`.** Early versions of Diffusers used `down_block_additional_residuals` to receive both ControlNet residuals and T2I-Adapter features. In current versions the old argument name still works but is deprecated: if you pass only it and not `mid_block_additional_residual`, the U-Net emits a deprecation warning and still treats it as an adapter (adding inside the blocks); only if the mid residual is passed too is it treated as ControlNet residuals added to the skips (the difference from [Section 4.3](#43-where-exactly-the-features-are-added)). Behavior may differ across versions, so new code should simply use `down_intrablock_additional_residuals`.
> 2. **Pass a fresh list on every call.** The U-Net internally `pop`s the features out of this list one by one, so the same list passed in a second time is empty. When reusing the features in a sampling loop, pass `[f.clone() for f in feats]` or at least `list(feats)`; the pipeline does exactly this internally.
> 3. **With CFG** (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)), **the features must be duplicated too.** Both the conditional and the unconditional branch need the adapter features (the condition map does not change with the prompt), so when the batch is concatenated the features must be duplicated along the batch dimension as well.

## 9. Comparison with ControlNet

| | ControlNet | T2I-Adapter |
|---|---|---|
| Structure | Copy of the U-Net encoder + middle layers | A separate small convolutional network (pixel unshuffle + 4 stages of ResBlocks) |
| Trainable parameters (SD 1.5) | 361M | 77M |
| Input | Condition map + $$z_t$$ + $$t$$ + text | Condition map only |
| Forward passes per generation | 1 per denoising step (2 with CFG) | 1 |
| Injection point | 12 skips + middle layer | Inside the 4 downsampling blocks |
| Initialization | Copied weights + zero convolutions | Ordinary initialization |
| Control precision | Higher, especially for details | Structure is right, details slightly weaker |
| Adjustable by timestep | Yes (different result at every step) | No (the same features); you can only choose which steps to add them to |
| Composition | Add the residuals of several ControlNets | Add the features of several adapters |

How to choose: if memory and speed matter (mobile, real-time preview, several conditions at once), use T2I-Adapter; if structural precision matters (pose, line-art colorization), use ControlNet.

#### Worked example: how big is the cost difference

SD 1.5, DDIM (see [the DDIM post, Section 3](/deep-learning/en/ddim/#3-constructing-a-reverse-process-that-can-skip-steps)) with 50 steps and CFG (the U-Net runs twice per step, see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)):

- **ControlNet**: the 361M-parameter network also runs twice per step, 100 times in total; that is roughly 42% extra U-Net compute at every step.
- **T2I-Adapter**: 77M parameters, run only once for the entire sampling, which is negligible next to 100 U-Net forward passes.

The cost comes from the same place: all timesteps receive the **same** control features and cannot adapt to the current $$z_t$$ as ControlNet does, so the control precision is slightly lower (the experiment in [Section 7.2](#72-results): edge F1 of 0.820 vs. 0.849 at 2000 steps).

## 10. Summary

| Part | What is done | Key points |
|---|---|---|
| Structure | pixel unshuffle ×8 → conv → 4 stages of ResBlocks, outputting features at 4 resolutions | 77.37M parameters on SD 1.5, channels 320 / 640 / 1280 / 1280 |
| Injection | $$\hat F_{\text{enc}}^i = F_{\text{enc}}^i + \omega F_c^i$$, added inside the 4 downsampling blocks of the U-Net encoder | In Diffusers it goes through `down_intrablock_additional_residuals` |
| Computation | Sees neither $$z_t$$ nor $$t$$; computed once per sampling run | Almost no inference overhead; all timesteps share one set of features |
| Training | Freeze SD and train only the adapter; timesteps $$t = (1 - u^3) T$$ | Biased toward the high-noise stage, where structure is mostly decided |
| Composition | Features of several adapters added with weights | No joint training needed |
| Experiment in this post | Canny adapter on FashionMNIST, same setup as ControlNet | Fast start, slightly lower ceiling (0.820 vs. 0.849), cheap inference (+0.24 s vs. +0.69 s) |

## 11. Self-check

1. Why does T2I-Adapter need to be computed only once per sampling run? Why can't ControlNet do the same?
2. In the example in the background section, how many times do ControlNet and the adapter each run with 50 steps and CFG?
3. What is the price of computing only once?
4. What shape does pixel unshuffle ×8 turn a $$3 \times 512 \times 512$$ condition map into? Why use it instead of ordinary downsampling?
5. Where in the U-Net are the adapter features added? How does this differ from where ControlNet injects its residuals?
6. Why sample timesteps with $$t = (1 - u^3) T$$ in training? What is the probability of $$t > T/2$$?
7. T2I-Adapter has no zero initialization. What is observed at step 0 in this post's experiment?
8. How are several adapters combined? Why is no joint training needed?
9. Why must the adapter be placed outside the sampling loop when timing?
10. In which scenarios should you pick T2I-Adapter, and in which ControlNet?

<details markdown="1">
<summary>Answers</summary>

1. The only input of the adapter is the condition map, and its output does not depend on $$z_t$$ or $$t$$, so it stays the same throughout sampling and can be computed once and cached. The input of ControlNet contains $$z_t$$ and $$t$$, which differ at every step, so it must be recomputed at every step.
2. ControlNet runs 100 times (50 steps × 2), the adapter 1 time.
3. All timesteps receive the same control features, which cannot adapt to the current noisy latent, so the control precision (especially for details) is slightly lower than ControlNet's.
4. $$192 \times 64 \times 64$$. Pixel unshuffle only rearranges pixels and loses no information, and it brings the resolution down to the latent size in one step, which makes the later convolutions cheaper.
5. Inside the 4 downsampling blocks of the U-Net encoder (one set of features per resolution). ControlNet's residuals are added to the 12 skip connections and the middle layer.
6. Structure is mostly decided early, at high noise, and the adapter can only give all timesteps the same features, so we let it first learn the timesteps that matter most for structure. The probability is $$0.5^{1/3} \approx 0.79$$.
7. The output at step 0 is already perturbed by the randomly initialized adapter (F1 0.71, not the base's 0.62), but for the same reason it starts learning from the very first step and rises faster than ControlNet early on.
8. Add the features of the adapters with weights and inject the sum. Each adapter just adds one set of features to the same frozen U-Net, and addition is linear, so they do not need to coordinate with one another.
9. The adapter's biggest advantage is that it runs only once. If it is recomputed at every step inside the loop, the cost becomes 50 times larger or more, the measured time is even slower than ControlNet's, and the advantage is wiped out.
10. Pick T2I-Adapter when memory or speed matters (mobile, real-time preview, several conditions at once), and ControlNet when structural precision matters (pose, line-art colorization).

</details>

## 12. Key takeaways

- T2I-Adapter freezes the whole SD and trains only a small network that translates the condition map into 4 multi-scale features, which are added directly inside the 4 downsampling blocks of the U-Net encoder: $$\hat F_{\text{enc}}^i = F_{\text{enc}}^i + \omega F_c^i$$.
- Structure on SD 1.5: pixel unshuffle ×8 → conv → 4 stages (each with 2 ResBlocks without normalization, channels 320/640/1280/1280), 77.37M parameters in total.
- The adapter sees neither $$z_t$$ nor $$t$$, so **it needs to be computed only once per sampling run** and adds almost no inference overhead; the price is that all timesteps share the same guidance.
- Structure is mostly decided at high noise, so training uses $$t = (1 - u^3) T$$ to favor large timesteps; at inference you can add the adapter only in the first part of the steps.
- Several adapters can be combined directly by weighted addition, with no joint training.
- Pitfalls: in Diffusers the features go through `down_intrablock_additional_residuals`, which must not be mixed up with ControlNet's `down_block_additional_residuals`; during sampling, compute the adapter once outside the loop and pass a fresh feature list on every U-Net call; the condition map must have 8 times the latent resolution, and preprocessing must match training.
