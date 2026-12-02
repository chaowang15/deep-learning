---
date: 2026-11-26 13:47:00 -0800
tags: [Diffusion, DMD, Self-Forcing, Distillation, Sampling, "Video & Avatar"]
keywords: >-
  real-time video diffusion, multi-condition CFG, guidance distillation, Distribution Matching Distillation, DMD, DMD2, TTUR, SDS, VSD, Diff-Instruct, SiD, Diffusion Forcing, CausVid, Self-Forcing, Self-Forcing++, exposure bias, KV cache, 4-bit QAT, NVFP4, SVDQuant, CUDA Graph, fused kernels.
summary: >-
  The key techniques behind real-time video diffusion, using Meta Muse's realtime avatar as the example: multi-condition CFG and CFG distillation, how DMD trains a few-step generator from the difference of two score networks, DMD2's four improvements, how Diffusion Forcing and CausVid turn a bidirectional video model into a streaming causal one, how Self-Forcing removes the train-inference mismatch, and 4-bit QAT, CUDA Graph and fused kernels. Includes a 1D distribution-matching toy example.
layout: note
lang: en
title: "Real-time video diffusion: DMD, Self-Forcing and inference acceleration"
description: "Key techniques behind real-time video diffusion (e.g. Meta Muse realtime avatar): multi-condition CFG and guidance distillation, DMD / DMD2 distribution matching distillation, Diffusion Forcing, CausVid, Self-Forcing, 4-bit QAT, CUDA Graph and fused kernels."
---

<style>
.fvd{margin:1.6em 0}
.fvd svg{width:100%;height:auto;display:block}
.fvd figcaption{color:#667085;font-size:.9em;margin-top:.5em;line-height:1.6}
.fvd svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;fill:#202124}
.fvd svg .sm{font-size:11.5px;fill:#667085}
.fvd svg .xs{font-size:10.5px;fill:#667085}
.fvd svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11px;fill:#667085}
.fvd svg .lbl{font-size:13px;font-weight:600}
.fvd svg .box{fill:#fff;stroke:#202124;stroke-width:1.3}
.fvd svg .io{fill:#f3f5f7;stroke:#667085;stroke-width:1.2}
.fvd svg .blue{fill:#e6eef6;stroke:#2f5d8a;stroke-width:1.5}
.fvd svg .warm{fill:#f8ece0;stroke:#b5651d;stroke-width:1.5}
.fvd svg .green{fill:#e5f1e7;stroke:#3f7a4f;stroke-width:1.5}
.fvd svg .violet{fill:#efe8f6;stroke:#6a4c93;stroke-width:1.5}
.fvd svg .dash{stroke-dasharray:5 4}
.fvd svg .arr{fill:none;stroke:#202124;stroke-width:1.4}
.fvd svg .arr.a{stroke:#2f5d8a} .fvd svg .arr.w{stroke:#b5651d} .fvd svg .arr.g{stroke:#3f7a4f} .fvd svg .arr.v{stroke:#6a4c93}
.fvd svg .ah{fill:#202124} .fvd svg .ah.a{fill:#2f5d8a} .fvd svg .ah.w{fill:#b5651d} .fvd svg .ah.g{fill:#3f7a4f} .fvd svg .ah.v{fill:#6a4c93}
</style>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
 <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#202124" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#2f5d8a" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#b5651d" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#3f7a4f" d="M0,0 L10,5 L0,10 z"/></marker>
 <marker id="ah-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path fill="#6a4c93" d="M0,0 L10,5 L0,10 z"/></marker>
</defs></svg>

# Real-time video diffusion: DMD, Self-Forcing and inference acceleration

Video diffusion models already produce good quality, but they usually need dozens of denoising steps. Each step also costs one or two extra network calls for CFG (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)), and the whole clip is generated at once, so playback cannot start until everything is finished. Real-time video (for example a conversational avatar) has to **play while it generates**, and each frame can only afford a few network calls.

Meta's Muse realtime avatar (see [the Muse post](/deep-learning/en/muse-realtime-avatar/)) is a typical example. It distills a bidirectional video model with 40 steps and three-way CFG (the teacher) into a block-causal model with 2 steps and no CFG (the student), then adds 4-bit quantization (see [the efficient inference post, Section 6](/deep-learning/en/efficient-inference/#sec-6)) and CUDA Graph to reach 25 fps on a single GB200. Its blog post names self-forcing, distribution matching distillation (DMD), CFG, the Diffusion Transformer (DiT, see [the DiT post, Section 3](/deep-learning/en/dit/#3-overall-structure-and-forward-pass)), 4-bit quantization-aware training and CUDA Graph, but cites no papers. This post explains these techniques one by one: what problem each solves, what the core formulas are, and what each costs.

## References

This post mainly follows two papers on distribution matching distillation, DMD [[1]](#ref-1) and DMD2 [[2]](#ref-2), and three works on autoregressive video diffusion [[3]](#ref-3)[[4]](#ref-4)[[5]](#ref-5). Specific sources are cited in the text as [n]; other papers are linked where they are used.

- <a id="ref-1"></a>**[1] Main paper (DMD)**: Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park. *One-step Diffusion with Distribution Matching Distillation*. CVPR 2024. [arXiv:2311.18828](https://arxiv.org/abs/2311.18828), [project page](https://tianweiy.github.io/dmd/)
- <a id="ref-2"></a>**[2] Improved DMD (DMD2)**: Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman. *Improved Distribution Matching Distillation for Fast Image Synthesis*. NeurIPS 2024. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867), [code](https://github.com/tianweiy/DMD2)
- <a id="ref-3"></a>**[3] Foundation of causal video diffusion**: Boyuan Chen, Diego Martí Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann. *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*. NeurIPS 2024. [arXiv:2407.01392](https://arxiv.org/abs/2407.01392)
- <a id="ref-4"></a>**[4] Distilling a bidirectional teacher into a causal student (CausVid)**: Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models*. CVPR 2025. [arXiv:2412.07772](https://arxiv.org/abs/2412.07772), [code](https://github.com/tianweiy/CausVid)
- <a id="ref-5"></a>**[5] Generating the way inference does, already during training (Self-Forcing)**: Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025. [arXiv:2506.08009](https://arxiv.org/abs/2506.08009), [code](https://github.com/guandeh17/Self-Forcing) (built on Wan 1.3B; inference runs on a single GPU, so it is good for hands-on experiments)
- <a id="ref-6"></a>**[6] CFG distillation**: Chenlin Meng, Robin Rombach, Ruiqi Gao, Diederik Kingma, Stefano Ermon, Jonathan Ho, Tim Salimans. *On Distillation of Guided Diffusion Models*. CVPR 2023. [arXiv:2210.03142](https://arxiv.org/abs/2210.03142)

## 0. Roadmap

<figure class="fvd">
<svg viewBox="0 0 1040 300" role="img" aria-label="Lineage of techniques from few-step distillation to streaming video">
 <g class="sm" font-weight="700"><text x="105" y="22" text-anchor="middle">2022</text><text x="315" y="22" text-anchor="middle">2023</text><text x="525" y="22" text-anchor="middle">2024</text><text x="735" y="22" text-anchor="middle">2025</text><text x="945" y="22" text-anchor="middle">2026</text></g>
 <rect class="box" x="20" y="40" width="170" height="40" rx="8"/><text class="lbl" x="105" y="58" text-anchor="middle">Classifier-Free Guidance</text><text class="mono" x="105" y="73" text-anchor="middle">2207.12598</text>
 <rect class="box" x="20" y="110" width="170" height="40" rx="8"/><text class="lbl" x="105" y="128" text-anchor="middle">Guidance Distillation</text><text class="mono" x="105" y="143" text-anchor="middle">2210.03142</text>
 <rect class="box" x="20" y="180" width="170" height="40" rx="8"/><text class="lbl" x="105" y="198" text-anchor="middle">SDS (DreamFusion)</text><text class="mono" x="105" y="213" text-anchor="middle">2209.14988</text>
 <rect class="box" x="230" y="40" width="170" height="40" rx="8"/><text class="lbl" x="315" y="58" text-anchor="middle">Diff-Instruct</text><text class="mono" x="315" y="73" text-anchor="middle">2305.18455</text>
 <rect class="green" x="230" y="110" width="170" height="40" rx="8" style="stroke-width:2.2"/><text class="lbl" x="315" y="128" text-anchor="middle">DMD</text><text class="mono" x="315" y="143" text-anchor="middle">2311.18828</text>
 <rect class="box" x="230" y="180" width="170" height="40" rx="8"/><text class="lbl" x="315" y="198" text-anchor="middle">VSD (ProlificDreamer)</text><text class="mono" x="315" y="213" text-anchor="middle">2305.16213</text>
 <rect class="green" x="440" y="110" width="170" height="40" rx="8"/><text class="lbl" x="525" y="128" text-anchor="middle">DMD2</text><text class="mono" x="525" y="143" text-anchor="middle">2405.14867</text>
 <rect class="violet" x="440" y="180" width="170" height="40" rx="8"/><text class="lbl" x="525" y="198" text-anchor="middle">CausVid</text><text class="mono" x="525" y="213" text-anchor="middle">2412.07772</text>
 <rect class="box" x="440" y="250" width="170" height="40" rx="8"/><text class="lbl" x="525" y="268" text-anchor="middle">Diffusion Forcing</text><text class="mono" x="525" y="283" text-anchor="middle">2407.01392</text>
 <rect class="violet" x="650" y="180" width="170" height="40" rx="8" style="stroke-width:2.2"/><text class="lbl" x="735" y="198" text-anchor="middle">Self-Forcing</text><text class="mono" x="735" y="213" text-anchor="middle">2506.08009</text>
 <rect class="violet" x="650" y="250" width="170" height="40" rx="8"/><text class="lbl" x="735" y="268" text-anchor="middle">Self-Forcing++</text><text class="mono" x="735" y="283" text-anchor="middle">2510.02283</text>
 <rect class="blue" x="860" y="180" width="170" height="40" rx="8" style="stroke-width:2.2"/><text class="lbl" x="945" y="198" text-anchor="middle">Muse Realtime Avatar</text><text class="xs" x="945" y="213" text-anchor="middle">Meta, no paper</text>
 <path class="arr" d="M105 80 V108" marker-end="url(#ah)"/>
 <path class="arr" d="M190 130 H228" marker-end="url(#ah)"/>
 <path class="arr" d="M190 200 H228" marker-end="url(#ah)"/>
 <path class="arr" d="M315 180 V152" marker-end="url(#ah)"/>
 <path class="arr" d="M315 80 V108" marker-end="url(#ah)"/>
 <path class="arr g" d="M400 130 H438" marker-end="url(#ah-g)"/>
 <path class="arr g" d="M525 150 V178" marker-end="url(#ah-g)"/>
 <path class="arr" d="M525 250 V222" marker-end="url(#ah)"/>
 <path class="arr v" d="M610 200 H648" marker-end="url(#ah-v)"/>
 <path class="arr v" d="M735 220 V248" marker-end="url(#ah-v)"/>
 <path class="arr a" d="M820 200 H858" marker-end="url(#ah-a)"/>
 <text class="xs" x="20" y="260">Green: few-step distillation (images)</text><text class="xs" x="20" y="276">Violet: streaming / autoregressive video</text>
</svg>
<figcaption><b>Figure 1. The lineage of techniques from CFG and score distillation to streaming video generation.</b> The number under each box is its arXiv ID. The Muse blog post names two of these nodes, DMD and Self-Forcing; the rest are the upstream and downstream work needed to understand them.</figcaption>
</figure>

| Section | Content | Key points |
|---|---|---|
| 1 | Background | The compute budget for real-time video; which term each speedup route saves |
| 2 | Notation | $$x_t = \alpha_t x + \sigma_t\epsilon$$; the real and fake scores |
| 3 | CFG and CFG distillation | Multi-condition CFG takes 3 calls per step; no CFG needed after distillation |
| 4 | DMD | The reverse-KL gradient = difference of two scores; the fake score tracks the student online |
| 5 | DMD2 and related methods | No regression loss, TTUR, GAN loss, multi-step student |
| 6 | Causal video: Diffusion Forcing and CausVid | Independent noise per frame; asymmetric distillation from a bidirectional teacher to a causal student |
| 7 | Self-Forcing | Roll out block by block during training, and compute the distribution matching loss on the whole video |
| 8 | Inference acceleration | 4-bit QAT, NVFP4, CUDA Graph, fused kernels |
| 9–11 | Summary, self-check, key takeaways | |

### Prerequisites

- **CFG**: $$\hat v = v_u + w(v_c - v_u)$$, which needs two network calls per step, one conditional and one unconditional. See [the flow matching post, Section 7.3](/deep-learning/en/flow-matching/#73-sampling-euler-heun-and-cfg) and [the Stable Diffusion post, Section 9](/deep-learning/en/stable-diffusion/#9-full-inference-and-cfg).
- **Score and Tweedie's formula**: the clean sample $$\hat x_0$$ predicted by a denoising network can be converted into the score $$\nabla_x\log p_t(x)$$. The DMD gradient is exactly the difference of two scores. See [the math foundations post, Section 10.4](/deep-learning/en/math-foundation/#104-tweedies-formula-predicting-the-noise-is-equivalent-to-estimating-the-score) and [the score SDE post, Section 3.2](/deep-learning/en/score-sde/#32-denoising-score-matching).
- **Reverse KL**: $$\mathrm{KL}(q\,\Vert\,p)$$ tends to "lock onto" a few modes, giving sharp samples but lower diversity. See [the math foundations post, Section 7.3](/deep-learning/en/math-foundation/#73-forward-kl-versus-reverse-kl).
- **Few-step methods along the trajectory**: progressive distillation, Reflow and consistency models; see [the consistency models post](/deep-learning/en/consistency-models/). DMD takes a different route: it does not require pointwise correspondence and only matches distributions.
- **Backbone**: video models are generally "spatiotemporal VAE (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)) + DiT + flow matching", for example Meta Movie Gen ([arXiv:2410.13720](https://arxiv.org/abs/2410.13720)) and Wan ([arXiv:2503.20314](https://arxiv.org/abs/2503.20314)). See [the DiT post](/deep-learning/en/dit/) and [the flow matching post](/deep-learning/en/flow-matching/).
- **KV cache and FlashAttention**: see [the efficient inference post, Section 3](/deep-learning/en/efficient-inference/#sec-3) and [Section 4](/deep-learning/en/efficient-inference/#sec-4). Causal video models bring the KV cache back into diffusion models.

## 1. Background

### 1.1 Why real-time video is hard: a compute budget

Take Muse as an example (the numbers come from its blog post). The output is 25 fps with 8 frames per block, so generating one block must take no more than $$8 / 25 = 0.32$$ seconds.

| | Teacher | Student |
|---|---|---|
| Denoising steps | 40 | 2 |
| Network calls per step | 3 (three-way CFG, [Section 3.2](#32-multi-condition-cfg)) | 1 (CFG is distilled into the model) |
| Network calls per block | 120 | 2 |
| Generation mode | Bidirectional: the whole clip is generated together, and playback waits for all of it | Block-causal: generate a block, play a block, with history in the KV cache |

The number of network calls drops by 60 times; that is the contribution of distillation. The remaining question, how fast each call can be, is answered by 4-bit quantization, CUDA Graph and fused kernels ([Section 8](#8-inference-acceleration-4-bit-quantization-cuda-graph-and-fused-kernels)); Muse reports another 8 times higher throughput than a 2-step BF16 baseline (for BF16, see [the large-scale training post, Section 3.2](/deep-learning/en/large-scale-training/#sec-3.2)). Moving from bidirectional to causal generation is what allows the first-frame latency to drop below one second ([Section 6](#6-causal-video-diffusion-diffusion-forcing-and-causvid)).

So real-time video has three problems to solve, and this post follows them in this order:

1. **Steps and CFG**: how to generate with 1–4 steps and no CFG without being worse than the teacher? The answer is distribution matching distillation (DMD).
2. **Streaming**: how to turn a bidirectional model that can only generate the whole clip into a causal model that generates block by block? The answer is Diffusion Forcing and CausVid.
3. **Long-run stability**: errors accumulate during block-by-block generation, so how can the model see its own errors during training? The answer is Self-Forcing.

### 1.2 Which term each speedup route saves

The compute budget above has four terms we can save on: network calls per step, denoising steps, generation mode (whole clip or block by block), and the time per call. The sections of this post line up with these terms. Here is a one- or two-sentence summary of each, in the order of the text.

- **CFG and CFG distillation** ([Section 3](#3-cfg-and-cfg-distillation)): saves "network calls per step". Multi-condition CFG needs 3 calls per step; after the guidance is distilled into the model, the student needs only 1 call per step.
- **DMD** ([Section 4](#4-dmd-distribution-matching-distillation)): saves "denoising steps". It does not ask the student to imitate the teacher pointwise, only to produce the same output distribution; the gradient comes from the difference of two scores, so 40 steps can be compressed to 2.
- **DMD2 and related methods** ([Section 5](#5-dmd2-and-related-methods)): also about "denoising steps", as an improvement on DMD. It removes the regression loss, which requires generating a large number of paired samples offline, so a few-step student trains more stably and can use 2–4 steps.
- **Diffusion Forcing and CausVid** ([Section 6](#6-causal-video-diffusion-diffusion-forcing-and-causvid)): saves the waiting caused by the "generation mode". They turn a bidirectional model into a block-causal one, so a block can be played as soon as it is generated, with history in the KV cache; the first-frame latency drops from 219 seconds to about 1.3 seconds.
- **Self-Forcing** ([Section 7](#7-self-forcing-train-the-way-inference-runs)): does not save compute directly, but protects what has been saved. Errors accumulate during block-by-block generation, so we roll out the way inference does already during training; only then is a few-step causal model stable over a long time.
- **Inference acceleration** ([Section 8](#8-inference-acceleration-4-bit-quantization-cuda-graph-and-fused-kernels)): saves the "time per call". 4-bit quantization, CUDA Graph and fused kernels make each call faster; Muse reports another 8 times higher throughput than a 2-step BF16 baseline.

### 1.3 What you should know after reading

After reading this post, you should be able to explain: why multi-condition CFG needs 3 calls per step and how it becomes 1 after distillation; why the DMD gradient equals the difference of two scores, and why the fake score network must track the student online; what DMD2 changes; how a causal model achieves streaming generation, and what exposure bias, which Self-Forcing addresses, is; and where quantization, CUDA Graph and fused kernels each save time. The following sections go through these in order. [Section 2](#2-notation) fixes the notation first, and [Section 4.6](#46-a-minimal-runnable-example-1d-distribution-matching) has a 1D distribution-matching example that you can run directly.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$z$$ | The student's input noise | `z` | `(B, C, H, W)` |
| $$G_\theta$$ | The student generator (1–4 steps), $$x = G_\theta(z)$$ | `G`, `x` | `x`: `(B, C, H, W)` |
| $$x_t = \alpha_t x + \sigma_t\epsilon$$ | A sample noised to time $$t$$. On a straight path, $$\alpha_t = 1 - t$$ and $$\sigma_t = t$$ (the same notation as [the score SDE post](/deep-learning/en/score-sde/)) | `x_t`, `alpha[t]`, `sigma[t]` | `(B, C, H, W)` |
| $$p_{\text{real},t}$$, $$p_{\text{fake},t}$$ | The teacher distribution and the student distribution after noising to $$t$$ | | |
| $$s_{\text{real}}$$, $$s_{\text{fake}}$$ | The scores $$\nabla_x\log p_t(x)$$ of these two distributions | | |
| $$\mu_{\text{real}}$$, $$\mu_{\text{fake}}$$ | The clean samples $$\hat x_0$$ predicted by the frozen teacher network and the online-trained fake network | `mu_real`, `mu_fake` | `(B, C, H, W)` |
| $$\psi$$ | Parameters of the fake score network | parameters of `fake` | |
| $$\lambda_t$$ | The weight of each noise level (each sample) in the DMD gradient | `weight` | `(B, 1, 1, 1)` |
| $$c$$; $$r$$, $$a$$ | The condition; the reference image and audio for an avatar | `cond` | |
| $$w$$; $$s_r$$, $$s_a$$ | CFG strength; the separate strengths for the reference image and the audio in multi-condition CFG | | scalar |
| $$\varnothing$$ | The null condition | | |
| Block (chunk) | The group of frames an autoregressive video model generates at once (8 frames in Muse) | | |

The code writes shapes for images as `(B, C, H, W)`; for video there is one more time dimension, giving `(B, C, T, H, W)`.

## 3. CFG and CFG distillation

CFG (classifier-free guidance) is the standard way to make a conditional diffusion model follow its condition more closely, at the price of one or two extra network calls per step. This section covers CFG with multiple conditions and how to distill it away.

### 3.1 Review

During training, the condition $$c$$ is replaced with the null condition $$\varnothing$$ with some probability (for example 10%), so a single network learns both conditional and unconditional prediction. Sampling then extrapolates:

<span id="eq-1"></span>

$$
\hat v = v(x_t, \varnothing) + w\,\big[v(x_t, c) - v(x_t, \varnothing)\big]
\tag{1}
$$

With $$w > 1$$, samples follow the condition more closely and look sharper, at the cost of lower diversity, oversaturated colors and double the computation per step. The paper is Ho & Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598). For the derivation and implementation see [the flow matching post, Section 7.3](/deep-learning/en/flow-matching/#73-sampling-euler-heun-and-cfg); for the view of CFG as adding scores see [the score SDE post, Section 10](/deep-learning/en/score-sde/#10-conditional-generation-scores-can-be-added).

### 3.2 Multi-condition CFG

With several conditions, we can control the strength of each separately. Take an audio-driven avatar, where the conditions are a reference image $$r$$ and audio $$a$$:

<span id="eq-2"></span>

$$
\hat v = v(\varnothing, \varnothing) + s_r\big[v(r, \varnothing) - v(\varnothing, \varnothing)\big] + s_a\big[v(r, a) - v(r, \varnothing)\big]
\tag{2}
$$

Each of the three terms needs one network call; this is the "three-way CFG" in the Muse blog post. $$s_r$$ controls how closely the identity matches the reference image, and $$s_a$$ controls how closely the lip movement and expression follow the audio. InstructPix2Pix, OmniHuman and Hallo3 all use similar forms.

> **Pitfalls**
>
> 1. **The nesting order of the conditions matters.** The second difference in [Eq. (2)](#eq-2) is $$v(r, a) - v(r, \varnothing)$$, that is, "the change audio brings given that the reference image is already present", not $$v(\varnothing, a) - v(\varnothing, \varnothing)$$. During training, we must drop $$a$$ alone with some probability, and drop both $$r$$ and $$a$$ together with some probability, so that all three combinations appear.
> 2. **When $$s_r = s_a = 1$$, this reduces to the plain conditional prediction** $$v(r, a)$$, which needs no extra calls.

### 3.3 Distilling CFG away

There are two approaches:

- **Guidance Distillation** [[6]](#ref-6): first train a student whose single call directly outputs the result after CFG ($$w$$ can be an input), then do step distillation. LCM likewise takes $$w$$ as an input; see [the consistency models post, Section 6](/deep-learning/en/consistency-models/#6-lcm-applying-consistency-distillation-to-stable-diffusion).
- **The DMD approach**: CFG is used only on the teacher side (the real score), and the student matches the "guided distribution", so no CFG is needed at inference after training. This is the "two unguided evaluations" in the Muse blog post: 2 steps with 1 call each. The cost is that the guidance strength is fixed during training and cannot be changed at inference.

## 4. DMD: distribution matching distillation

DMD (Distribution Matching Distillation) [[1]](#ref-1) trains a one-step or few-step student generator whose **output distribution** matches the teacher's, without requiring each sample to match a teacher sample pointwise. The Muse student is trained with it (together with the Self-Forcing of [Section 7](#7-self-forcing-train-the-way-inference-runs)). This section covers its core derivation and training procedure.

### 4.1 The core idea

Traditional distillation makes the student imitate the teacher pointwise: given the same input noise, the student's output should equal the teacher's result after solving the ODE (progressive distillation and consistency models are of this kind). This asks the student to learn the endpoint of a curved trajectory in one step, which is hard, and images tend to be blurry when the step count is very small.

DMD changes the goal: **we do not require each sample to match the teacher's, only that the distribution of all the student's samples matches the teacher's distribution**. The gap between the two distributions is measured with the KL divergence (see [the math foundations post, Section 7.2](/deep-learning/en/math-foundation/#72-kl-divergence)), and the gradient of the KL divergence with respect to the student's parameters can be computed from the difference of two diffusion models (score functions).

### 4.2 The formulas

We cannot compare the student distribution $$p_{\text{fake}}$$ and the teacher distribution $$p_{\text{real}}$$ directly: both are concentrated on a very thin layer of a high-dimensional space and barely overlap, so the KL divergence and its gradient are meaningless. DMD compares them **after adding noise**. Noising spreads the two distributions out so that they overlap, and we average over all noise levels:

<span id="eq-3"></span>

$$
x_t = \alpha_t\,G_\theta(z) + \sigma_t\,\epsilon,\qquad
\mathcal{L}(\theta) = \mathbb{E}_t\big[\,\mathrm{KL}\big(p_{\text{fake},t}\,\Vert\,p_{\text{real},t}\big)\big]
\tag{3}
$$

Note that this is the **reverse KL**: the expectation is taken under the student distribution ([the math foundations post, Section 7.3](/deep-learning/en/math-foundation/#73-forward-kl-versus-reverse-kl)). Differentiating with respect to $$\theta$$, the gradient of the KL divergence depends only on the difference of the two distributions' scores:

<span id="eq-4"></span>

$$
\nabla_\theta\mathcal{L} = \mathbb{E}_{z,t,\epsilon}\Big[\lambda_t\,\big(s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)\big)^{\top}\,\frac{\partial x_t}{\partial\theta}\Big]
\tag{4}
$$

**Key steps of the derivation.** $$\mathrm{KL}(p_\theta\Vert p) = \mathbb{E}_{x\sim p_\theta}[\log p_\theta(x) - \log p(x)]$$. Write $$x$$ as $$x = g_\theta(\text{noise})$$ and differentiate with respect to $$\theta$$ (reparameterization). This gives two terms. One is $$\nabla_x(\log p_\theta - \log p)\cdot\partial x/\partial\theta$$, which is the expression above. The other is $$\mathbb{E}_{x\sim p_\theta}[\nabla_\theta\log p_\theta(x)]$$, which equals $$\nabla_\theta\int p_\theta = 0$$. $$\lambda_t$$ is the weight of each noise level. The DMD paper writes the derivative with respect to $$\partial G_\theta/\partial\theta$$; since $$\partial x_t/\partial\theta = \alpha_t\,\partial G_\theta/\partial\theta$$, the two forms differ only by a factor $$\alpha_t$$ that is absorbed into $$\lambda_t$$.

A diffusion model is itself a score estimator. If the denoising network $$\mu(x_t, t)$$ predicts the clean sample, Tweedie's formula gives $$s(x_t) = -\big(x_t - \alpha_t\,\mu(x_t, t)\big)/\sigma_t^2$$, so

<span id="eq-5"></span>

$$
s_{\text{fake}} - s_{\text{real}} = \frac{\alpha_t}{\sigma_t^2}\,\big(\mu_{\text{fake}}(x_t, t) - \mu_{\text{real}}(x_t, t)\big)
\tag{5}
$$

**Intuition.** Noise the student's sample, then let the teacher and the "fake network" each denoise it. The teacher thinks it should turn into $$\mu_{\text{real}}$$, while the fake network thinks the student usually generates something that looks like $$\mu_{\text{fake}}$$. Their difference says "which way the student's sample should change": gradient descent moves the sample along $$-(\mu_{\text{fake}} - \mu_{\text{real}})$$, from "what the student looks like" toward "what the teacher looks like". The 1D example in [Section 4.6](#46-a-minimal-runnable-example-1d-distribution-matching) is [Eq. (4)](#eq-4) in the case where both scores have closed forms.

### 4.3 The two score networks

- **Real score**: the frozen pretrained teacher. We can add CFG when calling it ([Eq. (1)](#eq-1), [Eq. (2)](#eq-2)), so the student learns the guided distribution.
- **Fake score**: initialized from the teacher and **trained online** with the ordinary denoising loss on the samples the student generates **right now**:

<span id="eq-6"></span>

$$
\min_\psi\ \mathbb{E}_{z,t,\epsilon}\,\big\Vert\mu_{\text{fake},\psi}(x_t, t) - \mathrm{sg}(x)\big\Vert^2,\qquad x = G_\theta(z)
\tag{6}
$$

$$\mathrm{sg}$$ is the stop-gradient. The student keeps changing, so the fake score must keep updating along with it. Training therefore involves three networks at once: the student, the real score and the fake score, and the memory cost is one of the main costs of DMD.

<figure class="fvd">
<svg viewBox="0 0 1040 340" role="img" aria-label="DMD training diagram">
 <rect class="io" x="20" y="120" width="90" height="50" rx="8"/><text class="lbl" x="65" y="150" text-anchor="middle">Noise z</text>
 <rect class="green" x="140" y="110" width="150" height="70" rx="8" style="stroke-width:2.2"/><text class="lbl" x="215" y="138" text-anchor="middle">Student G_θ</text><text class="xs" x="215" y="158" text-anchor="middle">1–4 step generation</text>
 <rect class="blue" x="320" y="120" width="110" height="50" rx="8"/><text class="lbl" x="375" y="150" text-anchor="middle">Sample x</text>
 <rect class="box" x="460" y="115" width="130" height="60" rx="8"/><text class="lbl" x="525" y="140" text-anchor="middle">Noise to random t</text><text class="xs" x="525" y="160" text-anchor="middle">x_t = α_t x + σ_t ε</text>
 <rect class="blue" x="630" y="40" width="200" height="60" rx="8"/><text class="lbl" x="730" y="65" text-anchor="middle">Real score μ_real</text><text class="xs" x="730" y="85" text-anchor="middle">Frozen teacher (with CFG)</text>
 <rect class="warm" x="630" y="190" width="200" height="60" rx="8"/><text class="lbl" x="730" y="215" text-anchor="middle">Fake score μ_fake</text><text class="xs" x="730" y="235" text-anchor="middle">Trained online, tracks the student</text>
 <rect class="violet" x="860" y="110" width="165" height="70" rx="8"/><text class="lbl" x="942" y="138" text-anchor="middle">μ_fake − μ_real</text><text class="xs" x="942" y="158" text-anchor="middle">= gradient direction</text>
 <path class="arr" d="M110 145 H138" marker-end="url(#ah)"/>
 <path class="arr" d="M290 145 H318" marker-end="url(#ah)"/>
 <path class="arr" d="M430 145 H458" marker-end="url(#ah)"/>
 <path class="arr a" d="M590 135 H610 V70 H628" marker-end="url(#ah-a)"/>
 <path class="arr w" d="M590 155 H610 V220 H628" marker-end="url(#ah-w)"/>
 <path class="arr a" d="M830 70 H900 V108" marker-end="url(#ah-a)"/>
 <path class="arr w" d="M830 220 H900 V182" marker-end="url(#ah-w)"/>
 <path class="arr g dash" d="M942 180 V300 H215 V182" marker-end="url(#ah-g)"/>
 <text class="sm" x="580" y="318" text-anchor="middle" style="fill:#3f7a4f">Updates the student only (gradient flows through x_t back to G_θ)</text>
 <path class="arr w dash" d="M375 170 V270 H730 V252" marker-end="url(#ah-w)"/>
 <text class="xs" x="520" y="264" text-anchor="middle">Denoising training on student samples</text>
</svg>
<figcaption><b>Figure 2. DMD training.</b> The student generates a sample and noises it; the frozen teacher and the online-trained fake model each denoise it, and the difference of the two is the student's gradient. The fake model is also trained with the ordinary denoising loss on the student's samples, so it always tracks the student's current distribution.</figcaption>
</figure>

### 4.4 The training loop

```python
for step in range(num_steps):
    z = torch.randn(B, C, H, W)
    x = G(z)                                    # student generates (1 or a few steps)
    t = sample_t(B); eps = torch.randn_like(x)
    x_t = alpha[t] * x + sigma[t] * eps         # Eq. (3)

    with torch.no_grad():
        mu_real = teacher_cfg(x_t, t, cond)     # frozen teacher, with CFG
        mu_fake = fake(x_t, t, cond)            # current fake score
        # normalized weight λ_t
        weight = 1.0 / (x - mu_real).abs().mean(dim=(1, 2, 3), keepdim=True)
        grad = weight * (mu_fake - mu_real)     # Eq. (5), constants folded into weight

    # surrogate target: the gradient of 0.5·||x − sg(x − grad)||² w.r.t. x is exactly grad
    loss_G = 0.5 * ((x - (x - grad).detach()) ** 2).sum()
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    # update the fake score: plain denoising loss on student samples, Eq. (6)
    for _ in range(k):                          # k = 5 in DMD2 (Section 5.1)
        x_t = alpha[t] * x.detach() + sigma[t] * eps
        loss_F = ((fake(x_t, t, cond) - x.detach()) ** 2).mean()
        opt_F.zero_grad(); loss_F.backward(); opt_F.step()
```

> **Pitfalls**
>
> 1. **The gradient flows back to the student only through $$x_t$$, not through the two score networks.** Both `mu_real` and `mu_fake` are computed under `no_grad`. If the gradient passed through the fake network, the student would try to "change the fake network's judgment" instead of changing its own samples.
> 2. **How the surrogate target is written.** `(x - grad).detach()` is a constant target, and the gradient of `0.5·||x − target||²` with respect to $$x$$ is exactly `grad`. This is a common trick for injecting a precomputed gradient into the computation graph.
> 3. **The normalized weight.** DMD uses $$1/\operatorname{mean}\lvert x - \mu_{\text{real}}\rvert$$ to keep the gradient magnitude consistent across noise levels and samples; this is simplified here by averaging per sample.
> 4. **Training can diverge if the fake score cannot keep up.** The fake score describes "the student's distribution right now"; if it lags too far behind, the gradient direction is wrong. DMD2's TTUR ([Section 5.1](#51-dmds-problem-and-dmd2s-four-improvements)) is designed to solve this problem.

### 4.5 Why the student can be better than the teacher

The Muse blog post reports that the 2-step student is preferred over the 40-step teacher 55% to 45% by human raters, and the DMD2 paper also observes students that beat the teacher on images. There are roughly three reasons:

- The teacher is sharp only with a high CFG, but a high CFG causes oversaturation and stiff motion. DMD matches distributions, so it does not copy the multi-step sampling errors pointwise.
- Reverse KL favors "locking onto" high-density modes, trading some diversity for cleaner individual samples. For an avatar, diversity matters little; being stable and good-looking matters more.
- With a GAN loss added (see [the GAN post, Section 3](/deep-learning/en/generative-models-2-gan/#3-gan-theory-and-derivation); [Section 5.1](#51-dmds-problem-and-dmd2s-four-improvements)), the student can learn from real data the details the teacher did not learn well.

These are observations and explanations from the papers and the blog post, not guarantees: the student's upper bound is still limited by the quality of the teacher's score.

### 4.6 A minimal runnable example: 1D distribution matching

The core of DMD is this: **noise the student's samples, and use "the student distribution's score minus the teacher distribution's score" as the gradient that pushes the student's samples**. For a 1D Gaussian, both scores have closed forms, so we can check directly that this gradient pushes the student's distribution onto the teacher's:

```python
import torch

mu_d, sd_d = 2.0, 0.5                          # teacher distribution N(2, 0.5²)
a = torch.tensor(0.0, requires_grad=True)      # student generator G(z) = a + b·z
b = torch.tensor(1.5, requires_grad=True)
opt = torch.optim.SGD([a, b], lr=0.05)

def score(x, m, s, t):                         # score of N(m, s²) after noising to t
    mean, var = (1 - t) * m, (1 - t) ** 2 * s ** 2 + t ** 2
    return -(x - mean) / var

for step in range(2000):
    z = torch.randn(512)
    x = a + b * z                              # student samples
    t = torch.rand(512) * 0.98 + 0.01
    x_t = (1 - t) * x + t * torch.randn(512)   # add noise (straight path)
    with torch.no_grad():                      # no gradient through either score
        g = score(x_t, a, b.abs(), t) - score(x_t, mu_d, sd_d, t)   # s_fake − s_real
    # gradient w.r.t. θ = E[(s_fake − s_real) · ∂x_t/∂θ]
    loss = (g * x_t).mean()
    opt.zero_grad(); loss.backward(); opt.step()

print(a.item(), b.item())                      # about 2.0 and 0.5: student matches teacher
```

Here the student distribution's score (`s_fake`) is computed exactly from the current $$a, b$$. In real problems neither score has a closed form: the teacher's score comes from a pretrained diffusion model, and the student's score requires training another diffusion model on the student's samples. That is the "fake score network" of DMD ([Section 4.3](#43-the-two-score-networks)).

## 5. DMD2 and related methods

### 5.1 DMD's problem and DMD2's four improvements

With only the distribution matching loss, DMD's student is prone to **mode collapse** [[1]](#ref-1). DMD's fix is an additional **regression loss**: first run the teacher's ODE to generate a large number of "noise → image" pairs, then require the student's outputs on these pairs to be close (in LPIPS distance). This requires generating a lot of data offline, which is expensive, and it also caps the student's quality at the teacher's.

DMD2 [[2]](#ref-2) makes four improvements:

1. **Remove the regression loss**, so no offline paired data is needed.
2. **Two time-scale update rule (TTUR)**: update the fake score 5 times for every 1 student update, so the fake score always keeps up with the student. This is the key to stable training once the regression loss is gone.
3. **Add a GAN loss**: attach a discriminator head to the intermediate features of the fake score network and train it on **real images** and student samples. The student can then learn directly from real data and has a chance to surpass the teacher.
4. **Multi-step student + backward simulation**: the student can have 2–4 steps. During training, the inputs of the intermediate steps are produced by running the student itself, rather than by noising real images, which removes the train-inference mismatch. This idea is closely related to the Self-Forcing of [Section 7](#7-self-forcing-train-the-way-inference-runs).

### 5.2 Methods in the same family

The trick of "using the difference of two scores as the gradient for samples" first appeared in text-to-3D work:

| Method | Paper | Relation to DMD |
|---|---|---|
| SDS | DreamFusion, [arXiv:2209.14988](https://arxiv.org/abs/2209.14988) | Optimizes a 3D representation with the score of a 2D diffusion model. It has only the real score, which amounts to replacing the fake score with the added noise, and the results are blurry and oversaturated |
| VSD | ProlificDreamer, [arXiv:2305.16213](https://arxiv.org/abs/2305.16213) | Introduces an online-trained LoRA as the fake score, with the same two-score structure as DMD |
| Diff-Instruct | [arXiv:2305.18455](https://arxiv.org/abs/2305.18455) | Proposed around the same time; distills a one-step generator with an integral KL, with an objective nearly equivalent to DMD's |
| SiD | Score identity Distillation, [arXiv:2404.04057](https://arxiv.org/abs/2404.04057) | Uses the Fisher divergence for distribution matching and needs no real data; the Self-Forcing paper also tests the SiD objective |
| ADD | SDXL-Turbo, [arXiv:2311.17042](https://arxiv.org/abs/2311.17042) | Adversarial distillation: approximates the distribution with a discriminator instead of a score difference; DMD2's GAN loss is similar to it |

## 6. Causal video diffusion: Diffusion Forcing and CausVid

The previous two sections solved "steps and CFG". This section solves "streaming": how to make a video model generate block by block.

### 6.1 The problem: bidirectional models cannot stream

Mainstream video diffusion models (Movie Gen, Wan and others) are **bidirectional**: they generate the whole clip at once, and every frame can attend to all other frames, including future ones. This gives good quality, but the whole clip must be finished before playback, so the first-frame latency is tens of seconds to minutes.

Streaming generation needs a **causal** model: each block sees only the past, and blocks are generated one after another. The K and V of blocks that are already generated can be cached and reused, just like token-by-token generation in an LLM ([the efficient inference post, Section 3](/deep-learning/en/efficient-inference/#sec-3)). For Muse's block-causal attention and rolling KV cache, see [the Muse post, Section 6](/deep-learning/en/muse-realtime-avatar/#6-causal-blocks-kv-cache).

### 6.2 Diffusion Forcing

Diffusion Forcing [[3]](#ref-3) gives **each frame in the sequence its own independent noise level** and trains a causal model to denoise. In ordinary video diffusion the whole clip shares one noise level; in Diffusion Forcing, "clean history frames and a noisy current frame" is just one of many noise combinations, and the model sees all of them during training. This makes autoregressive diffusion generation possible and is the foundation of causal video diffusion.

### 6.3 CausVid: bidirectional teacher → causal student

CausVid [[4]](#ref-4), proposed by the authors of DMD, applies DMD to video:

- **Asymmetric distillation**: the teacher is a bidirectional multi-step model (good quality) and the student is a block-causal few-step model (fast), and DMD distills the former's distribution into the latter. The teacher can see the future and the student cannot; but the student learns the **overall distribution** and is not required to match frame by frame, so it can indirectly inherit the teacher's grasp of the whole video.
- **ODE initialization**: first use the teacher to generate a set of ODE trajectories and have the causal student regress them as a warm start, then move on to DMD training. Starting DMD directly from the bidirectional teacher's weights is unstable.
- At inference it uses the KV cache; the first-frame latency drops from 219 seconds for the bidirectional teacher to about 1.3 seconds, and it streams video at about 9.4 FPS on a single GPU [[4]](#ref-4).

Muse's "bidirectional teacher → causal student" follows the same framework as CausVid.

## 7. Self-Forcing: train the way inference runs

When CausVid's student is trained, its context comes from real video (or video generated by the teacher); at inference, the context is its own generated frames. Self-Forcing [[5]](#ref-5) removes this mismatch, and it is the second core technique named in the Muse blog post.

### 7.1 The problem: exposure bias

During training, an autoregressive model's context is real video (teacher forcing), or real video with noise added (diffusion forcing). At inference, the context is its own earlier frames, which carry errors. The model never saw its own errors during training, so at inference the errors accumulate block after block, and the video degrades toward the end: colors drift, identity changes, the picture gets blurry. This problem has long been known in NLP, and the classic mitigation is Scheduled Sampling ([arXiv:1506.03099](https://arxiv.org/abs/1506.03099)).

<figure class="fvd">
<svg viewBox="0 0 1040 290" role="img" aria-label="Comparison of Teacher Forcing, Diffusion Forcing and Self Forcing">
 <g>
  <text class="lbl" x="10" y="60">Teacher Forcing</text><text class="xs" x="10" y="78">Context = real frames</text>
  <rect class="io" x="200" y="40" width="60" height="44" rx="6"/><text class="xs" x="230" y="66" text-anchor="middle">Real 1</text>
  <rect class="io" x="270" y="40" width="60" height="44" rx="6"/><text class="xs" x="300" y="66" text-anchor="middle">Real 2</text>
  <rect class="io" x="340" y="40" width="60" height="44" rx="6"/><text class="xs" x="370" y="66" text-anchor="middle">Real 3</text>
  <rect class="blue" x="420" y="40" width="60" height="44" rx="6" style="stroke-width:2.2"/><text class="xs" x="450" y="66" text-anchor="middle">Gen. 4</text>
  <text class="sm" x="510" y="58">Sees real history in training, its own history at inference</text><text class="sm" x="510" y="76">→ train/inference distributions differ, errors accumulate</text>
 </g>
 <g>
  <text class="lbl" x="10" y="150">Diffusion Forcing</text><text class="xs" x="10" y="168">Context = noised real frames</text>
  <rect class="io dash" x="200" y="130" width="60" height="44" rx="6"/><text class="xs" x="230" y="156" text-anchor="middle">Real+noise</text>
  <rect class="io dash" x="270" y="130" width="60" height="44" rx="6"/><text class="xs" x="300" y="156" text-anchor="middle">Real+noise</text>
  <rect class="io dash" x="340" y="130" width="60" height="44" rx="6"/><text class="xs" x="370" y="156" text-anchor="middle">Real+noise</text>
  <rect class="blue" x="420" y="130" width="60" height="44" rx="6" style="stroke-width:2.2"/><text class="xs" x="450" y="156" text-anchor="middle">Gen. 4</text>
  <text class="sm" x="510" y="148">Noise imitates an "imperfect history", which helps somewhat</text><text class="sm" x="510" y="166">→ but noise ≠ the model's own errors</text>
 </g>
 <g>
  <text class="lbl" x="10" y="240">Self Forcing</text><text class="xs" x="10" y="258">Context = its own generated frames</text>
  <rect class="violet" x="200" y="220" width="60" height="44" rx="6"/><text class="xs" x="230" y="246" text-anchor="middle">Self-gen 1</text>
  <rect class="violet" x="270" y="220" width="60" height="44" rx="6"/><text class="xs" x="300" y="246" text-anchor="middle">Self-gen 2</text>
  <rect class="violet" x="340" y="220" width="60" height="44" rx="6"/><text class="xs" x="370" y="246" text-anchor="middle">Self-gen 3</text>
  <rect class="blue" x="420" y="220" width="60" height="44" rx="6" style="stroke-width:2.2"/><text class="xs" x="450" y="246" text-anchor="middle">Gen. 4</text>
  <path class="arr v" d="M402 242 H418" marker-end="url(#ah-v)"/>
  <text class="sm" x="510" y="238">Rolls out block by block as at inference, even in training (with KV cache)</text><text class="sm" x="510" y="256">→ DMD / GAN loss on the whole generated video, training = inference</text>
 </g>
</svg>
<figcaption><b>Figure 3. Three ways to train an autoregressive model.</b> In each case block 4 is generated given the first 3 blocks; the difference is where the first 3 blocks come from during training. Self Forcing makes the model face its own errors during training and learn to correct them.</figcaption>
</figure>

### 7.2 The method

- During training, the student **really generates the whole video block by block**: block 1 is generated from noise, then placed into the KV cache as the context for block 2, and so on, exactly as at inference.
- After generating the whole clip, the distribution matching loss (DMD, SiD or GAN all work) is computed on the **whole video**, instead of comparing frame by frame with real video. Such a loss is naturally video-level and can penalize long-range inconsistency.
- **Saving memory**: within each block's few-step denoising, one step is chosen at random as the last step and keeps gradients only there; the other steps run under `no_grad`, and the gradient through history blocks is also cut. This keeps the training cost of a full rollout affordable.
- **Rolling KV cache**: only the K and V of the most recent blocks are kept, so the model can generate videos longer than those seen in training.

The Muse blog post says the student is trained "with self-forcing and distribution matching distillation", which is this section plus [Section 4](#4-dmd-distribution-matching-distillation): roll out the Self-Forcing way, and update with the DMD gradient.

> **Pitfalls**
>
> 1. **Self-Forcing is not a new loss but a way of producing training samples.** The loss is still DMD (or SiD, GAN); what changes is that the context fed to the student comes from the student itself.
> 2. **Training cost grows with the rollout length.** Training rolls out a few seconds, and generating long videos still degrades gradually; see [Section 7.3](#73-follow-up-longer-videos).

### 7.3 Follow-up: longer videos

Self-Forcing rolls out only a few seconds during training, so longer videos still degrade. [Self-Forcing++](https://arxiv.org/abs/2510.02283) lets the student first generate videos far longer than the teacher's length, then cuts segments out of them for the teacher to correct, pushing stable generation to the minute scale. An avatar conversation may last tens of minutes, and Muse's "reference-image anchor + rolling window + memory-aware positional encoding" addresses the same problem. There are also many avatar-specific variants, such as [AvatarForcing](https://arxiv.org/abs/2603.14331) and [LiveTalk](https://arxiv.org/abs/2512.23576); for a comparison see [the Muse post, Section 9.6](/deep-learning/en/muse-realtime-avatar/#96-comparison).

## 8. Inference acceleration: 4-bit quantization, CUDA Graph and fused kernels

Distillation reduces the number of network calls; this section discusses how to make each call faster. For general inference optimizations such as quantization and FlashAttention, see [the efficient inference post](/deep-learning/en/efficient-inference/); here we only cover the parts related to diffusion models and Muse.

### 8.1 4-bit quantization-aware training (QAT)

- **PTQ and QAT**: post-training quantization (PTQ) compresses the weights directly to low precision; for the basics of quantization see [the efficient inference post, Section 6](/deep-learning/en/efficient-inference/#sec-6). At 4 bits, PTQ usually costs diffusion models noticeable image quality. Quantization-aware training (QAT) inserts "fake quantization" during training: the forward pass rounds to 4 bits, and the backward pass uses the straight-through estimator (STE) so that gradients bypass the rounding, and the model learns to adapt to the quantization error.
- **NVFP4**: a 4-bit floating-point format natively supported on Blackwell (B200 / GB200). Every 16 numbers share an FP8 scale factor, plus a tensor-level scale, which tolerates outliers better than integer INT4. NVIDIA's write-ups: [NVFP4 training](https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit) and [NVFP4 inference for FLUX.2](https://developer.nvidia.com/blog/scaling-nvfp4-inference-for-flux-2-on-nvidia-blackwell-data-center-gpus/).
- **Papers on diffusion model quantization**: Q-Diffusion ([arXiv:2302.04304](https://arxiv.org/abs/2302.04304), the classic PTQ work), SVDQuant ([arXiv:2411.05007](https://arxiv.org/abs/2411.05007), which absorbs outliers with a low-rank branch to get 4-bit diffusion models), and Attn-QAT ([arXiv:2603.00040](https://arxiv.org/abs/2603.00040), QAT for 4-bit attention).
- The Muse blog post reports an 8 times throughput gain over the "2-step BF16 baseline". 4-bit is likely the biggest part of it: memory bandwidth for weights and activations and tensor core throughput are both about 4 times those of BF16. This is an inference; the blog post gives no breakdown.

### 8.2 CUDA Graph and fused kernels

- **The problem**: in few-step, small-batch inference, one forward pass consists of thousands of small kernels, and the CPU overhead of launching them one by one (a few microseconds each) can take most of the total time while the GPU sits idle.
- **CUDA Graph**: record the whole forward pass as a graph and submit it in one go afterward, eliminating the per-launch overhead. It requires fixed input shapes, which matches the design of "a fixed 8 frames per block and a fixed-length KV cache". For an introduction, see NVIDIA's [Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/); PyTorch's `torch.compile(mode="reduce-overhead")` uses CUDA Graph automatically.
- **Fused kernels**: merge elementwise operations such as LayerNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)), adaLN modulation (see [the DiT post, Section 5.3](/deep-learning/en/dit/#53-adaln-letting-the-condition-control-each-layers-normalization)), activation functions and quantization / dequantization into one kernel to reduce memory reads and writes. For attention, use a fused implementation such as FlashAttention ([the efficient inference post, Section 4](/deep-learning/en/efficient-inference/#sec-4)).

> **Pitfalls**
>
> 1. **A CUDA Graph records fixed memory addresses.** Before each call, copy the new input into the buffer used during recording instead of passing a new tensor; if the shape changes, the graph must be recorded again.
> 2. **The benefit of quantization depends on the bottleneck.** With a small batch, inference is usually memory-bandwidth bound, and lowering the weight bit width helps most; with a large batch it is compute bound, and the activations must also be quantized and low-precision tensor cores used to get a benefit.

## 9. Summary

| Problem | Technique | Method | Cost | Role in Muse |
|---|---|---|---|---|
| Multiple calls per step | CFG distillation ([Section 3](#3-cfg-and-cfg-distillation)) | CFG on the teacher side; the student directly learns the guided distribution | Guidance strength is fixed at training time | Three-way CFG → no CFG |
| Too many steps | DMD / DMD2 ([Section 4](#4-dmd-distribution-matching-distillation), [Section 5](#5-dmd2-and-related-methods)) | Reverse-KL gradient = fake score − real score | Three networks in training; the fake score must keep up with the student | 40 steps → 2 steps |
| Must generate the whole clip | Diffusion Forcing, CausVid ([Section 6](#6-causal-video-diffusion-diffusion-forcing-and-causvid)) | Independent noise per frame; bidirectional teacher → causal student | A causal model cannot see the future | Bidirectional → block-causal + KV cache |
| Errors accumulate block by block | Self-Forcing ([Section 7](#7-self-forcing-train-the-way-inference-runs)) | Roll out block by block during training, loss on the whole video | Training cost grows with rollout length | Long-run stability |
| Each call is too slow | 4-bit QAT, CUDA Graph, fused kernels ([Section 8](#8-inference-acceleration-4-bit-quantization-cuda-graph-and-fused-kernels)) | Low-bit computation; no launch overhead; fewer memory reads and writes | Needs hardware support; fixed input shapes | Another 8 times throughput |

## 10. Self-check

1. What three difficulties does real-time video generation have on top of offline video generation? Which technique solves each?
2. How many network calls per step does the multi-condition CFG of [Eq. (2)](#eq-2) need? How should conditions be dropped during training?
3. Why does DMD compare distributions after adding noise instead of comparing $$p_{\text{fake}}$$ and $$p_{\text{real}}$$ directly?
4. Write down the DMD gradient, and explain why it needs only the difference of two scores.
5. What does the fake score network learn? Why must it be trained online?
6. When training the student, why must the gradient not pass through the two score networks?
7. DMD uses a regression loss to prevent mode collapse. After DMD2 removes it, what keeps training stable?
8. Why can a DMD student be better than its teacher?
9. Why can't a bidirectional video model stream? What does Diffusion Forcing change in training?
10. What is exposure bias? How does Self-Forcing remove it? Why is its training cost still affordable?
11. Why is CUDA Graph especially suitable for few-step inference with a fixed block size?

<details markdown="1">
<summary>Answers</summary>

1. Steps and CFG (DMD distillation, with CFG only on the teacher side); streaming (Diffusion Forcing and CausVid, block-causal + KV cache); long-run stability (Self-Forcing). In addition, each call must be fast enough (quantization, CUDA Graph).
2. 3 calls: $$v(\varnothing, \varnothing)$$, $$v(r, \varnothing)$$ and $$v(r, a)$$. During training, we must drop only the audio with some probability, and drop both audio and reference image with some probability, so that all three condition combinations are trained.
3. Both distributions are concentrated on a very thin layer of a high-dimensional space and barely overlap, so the KL divergence is meaningless and the gradient unusable. Noising spreads the two distributions out so they overlap, and the score after noising is exactly what a diffusion model can estimate.
4. [Eq. (4)](#eq-4): $$\nabla_\theta\mathcal{L} = \mathbb{E}[\lambda_t(s_{\text{fake}} - s_{\text{real}})^\top\partial x_t/\partial\theta]$$. Differentiate the reverse KL with the reparameterization trick (see [the math foundations post, Section 5.3](/deep-learning/en/math-foundation/#53-reparameterization)). The expectation of the direct derivative of $$\log p_\theta$$ with respect to the parameters is $$\nabla_\theta\int p_\theta = 0$$, which leaves only the $$\nabla_x(\log p_{\text{fake}} - \log p_{\text{real}})$$ term.
5. The score of the student's current output distribution (after noising). The student changes at every step, so the fake score must be updated along with it; otherwise it gives the score of an outdated distribution and the gradient direction is wrong.
6. The student should change its own samples to make them look more like the teacher distribution. If the gradient passed through the fake network, the student would instead influence "the estimate of the student distribution", and the optimization target would be broken. Both scores are treated as constants in this step.
7. TTUR (the fake score is updated 5 times per step, so it always tracks the student accurately), and the GAN loss (real images provide extra supervision).
8. It does not copy pointwise the errors of the teacher's multi-step sampling (especially with a high CFG); reverse KL favors high-density modes and trades diversity for the quality of individual samples; and the GAN loss lets the student learn directly from real data.
9. Each frame's attention must see all frames, including future ones, so the whole clip must be denoised together. Diffusion Forcing gives each frame an independent noise level and trains a causal model, so that autoregressive generation with "clean history and a noisy current frame" is a situation seen during training.
10. During training the context is real (or noised real) frames, while at inference it is the model's own generated frames with errors, so errors accumulate block by block at inference. Self-Forcing generates block by block during training the way inference does, and computes the distribution matching loss on the whole video. Each block keeps gradients at only one randomly chosen step and gradients through history blocks are cut, so the memory is affordable.
11. In few-step, small-batch inference, the CPU overhead of launching kernels one by one takes most of the time; CUDA Graph submits the whole forward pass at once. It requires fixed input shapes, and a fixed block size and a fixed-length KV cache satisfy that.

</details>

## 11. Key takeaways

- Real-time video must solve three problems at once, **steps and CFG**, **streaming generation** and **long-run stability**, on top of the speed of each network call. Muse's combination is: DMD + Self-Forcing to distill a 2-step, CFG-free, block-causal student, then 4-bit QAT, CUDA Graph and fused kernels for speed.
- **Multi-condition CFG** needs 3 calls per step; DMD puts CFG only on the teacher side, so the student directly learns the guided distribution and no CFG is needed at inference.
- **DMD**: minimizes the reverse KL on the noised distributions; the gradient is $$s_{\text{fake}} - s_{\text{real}}$$, equivalent to the difference between the denoising results of the fake network and the teacher; the fake score network fits the student's current samples online.
- **DMD2**: removes the regression loss, keeps the fake score accurate with TTUR, brings in real data with a GAN loss, and supports multi-step students.
- **Diffusion Forcing** gives each frame its own noise level, and **CausVid** uses DMD to distill a bidirectional teacher into a causal student.
- **Self-Forcing** rolls out block by block during training and trains with the student's own generated context, removing exposure bias.
