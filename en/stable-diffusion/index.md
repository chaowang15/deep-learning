---
date: 2026-11-26 19:47:00 -0800
tags: [Diffusion, LDM, CLIP, Transformer, Stable Diffusion]
keywords: >-
  Stable Diffusion 1.x, latent diffusion, CLIP tokenizer, CLIP text encoder, VAE, scaling factor, U-Net, cross-attention, TimeResBlock, DownBlock, UpBlock, scheduler, classifier-free guidance, training, inference, PyTorch.
summary: >-
  The classic Stable Diffusion 1.x pipeline, taken apart along the data flow: tokenizer and CLIP text encoder, VAE and the scaling factor, noise schedule and scheduler, the U-Net with time embedding and cross-attention, one training step and CFG inference. Each module comes with tensor shapes, runnable PyTorch code, pitfalls and hand-drawn diagrams.
layout: note
lang: en
title: "Stable Diffusion, module by module: from prompt to image"
description: "Classic Stable Diffusion 1.x module by module: CLIP text encoding, VAE latents, scheduler, the conditional U-Net with cross-attention, training, and CFG inference, with shapes, code and diagrams."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;fill:#475467}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.sd-img{margin:1.2em 0;text-align:center}
.sd-img img{max-width:100%;height:auto;border:1px solid #eaecf0;border-radius:6px}
.sd-img figcaption{color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Stable Diffusion, module by module: from prompt to image

The previous post, [the LDM post](/deep-learning/en/latent-diffusion/), covered the framework "compress the image with an autoencoder first (see [the neural network basics post, Section 12.1](/deep-learning/en/nn-basics/#121-autoencoder)), then run diffusion in the latent space". Stable Diffusion is that framework scaled up on large image-text datasets. The diffusion model itself (how to add noise, how to train a network that predicts the noise, how to sample step by step or with skipped steps) is a prerequisite; see [the DDPM post](/deep-learning/en/ddpm-from-scratch/) and [the DDIM post](/deep-learning/en/ddim/). Stable Diffusion does not change this math. It adds a few things around it:

- **Training objective**: identical to DDPM, an MSE on the predicted noise;
- **Diffusion in latent space**: a VAE (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)) compresses the image into a much smaller latent, and noise is added and removed in that latent (see [the LDM post](/deep-learning/en/latent-diffusion/));
- **Text conditioning**: the CLIP (see [the ViT and CLIP post, Section 4](/deep-learning/en/vit-clip/#4-clip)) text encoder turns the prompt into a sequence of vectors;
- **Cross-attention**: inside the U-Net, the image features "read" this sequence of text vectors;
- **CFG** (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)): at inference time, classifier-free guidance strengthens the effect of the text.

This post takes these modules apart one by one along the data flow. The goal is to **see how a prompt turns into an image step by step, what shape the tensor has at each step, and how the core code of each module is written**. We follow the classic **Stable Diffusion 1.x (1.4 / 1.5)** and generate $$512 \times 512$$ images; the changes in SD 2.x, SDXL and SD3 are mentioned briefly where they apply.

## References

This post mainly follows the Latent Diffusion paper [1] (SD is its version trained on large-scale image-text data) and the official repository [2]; for an intuitive illustrated walkthrough, see [5]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022. [arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752). The VAE latent, the cross-attention conditioning and the overall structure all come from this paper; see [the LDM post](/deep-learning/en/latent-diffusion/) for details.
- <a id="ref-2"></a>**[2] Official repository**: CompVis/stable-diffusion [github.com/CompVis/stable-diffusion](https://github.com/CompVis/stable-diffusion). The original SD 1.x code and configuration (`v1-inference.yaml` has all the U-Net hyperparameters).
- <a id="ref-3"></a>**[3] Diffusers documentation**: Hugging Face Diffusers [huggingface.co/docs/diffusers/en/index](https://huggingface.co/docs/diffusers/en/index). How to use `UNet2DConditionModel`, the scheduler and the pipeline in Sections 7 to 9.
- <a id="ref-4"></a>**[4] CLIP**: Radford et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. [arxiv.org/abs/2103.00020](https://arxiv.org/abs/2103.00020). The text encoder of [Section 3](#3-text-encoding-tokenizer--clip).
- <a id="ref-5"></a>**[5] Illustrated blog post (best to read first)**: Jay Alammar. *The Illustrated Stable Diffusion*. [jalammar.github.io/illustrated-stable-diffusion/](https://jalammar.github.io/illustrated-stable-diffusion/). It draws the data flow very clearly; read it first to get the overall picture.
- <a id="ref-6"></a>**[6] CFG**: Ho, Salimans. *Classifier-Free Diffusion Guidance*. 2022. [arxiv.org/abs/2207.12598](https://arxiv.org/abs/2207.12598). The guidance used at inference time in [Section 9](#9-full-inference-and-cfg).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | The problems of text-to-image generation; the two data flows for training and inference |
| 2 | Notation | Tensor shapes used throughout |
| 3 | Tokenizer + CLIP text encoder | prompt → per-token vectors `[B, 77, 768]`; why CLIP "understands the picture"; the tokenizer has no parameters, CLIP is frozen |
| 4 | VAE | image `[B, 3, 512, 512]` ↔ latent `[B, 4, 64, 64]`; frozen; multiply by 0.18215 after encoding |
| 5 | Noise schedule and scheduler | One-step noising in training; at inference the scheduler decides how to take the next step; no parameters |
| 6 | U-Net (teaching version) | $$(z_t, t, c) \to \hat\epsilon$$, time goes through ResBlocks, text goes through cross-attention (with a minimal example); **the only trained part** |
| 7 | The exact SD 1.5 U-Net | Spatial Transformer, 2 to 3 layers per block, 12 skip connections, parameter count equal to the official one |
| 8 | One training step | encode → add noise → predict the noise → MSE, 10% of captions set to empty |
| 9 | Full inference and CFG | Encode the prompt once, loop U-Net + scheduler, decode once at the end; run it directly with Diffusers; a worked example; code checks |
| 10–12 | Summary, self-check, key takeaways | |

The U-Net in [Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions) is a scaled-down teaching implementation (pure PyTorch, runnable as is) that keeps SD's interface and information flow. [Section 7](#7-the-exact-sd-15-u-net-module-by-module) then swaps every module for the real SD 1.5 structure and assembles a U-Net whose parameter count matches the official one exactly. The end-to-end code in [Section 8](#8-one-training-step) and [Section 9](#9-full-inference-and-cfg) uses the official Diffusers components directly, with input and output conventions identical to the earlier sections.

### Prerequisites

Stable Diffusion is assembled from several existing modules: a diffusion model, a VAE, the attention of the Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)), and CLIP. The table below lists the background each module needs, so the rest of the post does not repeat it. Readers who are familiar with this material can go straight to [Section 1](#1-background).

| Module | Role in SD | What you need to know | Details |
|---|---|---|---|
| Diffusion model (DDPM / DDIM) | The core of generation: denoise step by step from noise | Training is an MSE on the predicted noise; sampling calls the network in a loop starting from pure noise | [the DDPM post](/deep-learning/en/ddpm-from-scratch/), [the DDIM post](/deep-learning/en/ddim/) |
| Latent Diffusion | The overall SD framework | Train an autoencoder first and freeze it; diffusion runs in its latent; the latent is multiplied by a scaling factor | [the LDM post](/deep-learning/en/latent-diffusion/) |
| VAE | Compresses the image into a small latent | Encoder $$x \to z$$, decoder $$z \to x$$, both frozen | [the VAE post](/deep-learning/en/generative-models-1-vae/), [the LDM post, Section 5](/deep-learning/en/latent-diffusion/#5-stage-1-the-autoencoder-for-perceptual-compression) |
| Attention | Lets image features "read" the text | $$\operatorname{softmax}(QK^\top/\sqrt{d_h})\,V$$; Q and K, V can come from different sequences | [the Transformer post, Section 3.4](/deep-learning/en/transformer-study/#34-scaled-dot-product-attention-single-head), [Section 3.8.3](/deep-learning/en/transformer-study/#383-cross-attention) |
| CLIP | Turns the prompt into vectors | Its text vectors are aligned with image semantics | [Section 3.2](#32-clip-why-its-text-vectors-understand-the-picture) |

## 1. Background

The goal is simple: given a sentence such as "a red car on a snowy road", produce a $$512 \times 512$$ image. It looks like "a diffusion model plus a text input", but doing exactly that runs into several problems, and each module of Stable Diffusion exists to solve one of them.

### 1.1 What text-to-image generation has to solve

1. **Understanding the text.** A network cannot consume a string, so the prompt must first become numbers. These numbers should not only encode the literal words; they should line up with pictures: `red car` should correspond to what a red car looks like. SD first uses a tokenizer to cut the prompt into integer ids over 77 positions, then hands them to the CLIP text encoder, which returns per-token vectors of shape `[B, 77, 768]`. CLIP is trained on a huge number of image-text pairs, so its text vectors are already aligned with image semantics. The vector of every word is kept separately because different positions of the image will later read different words ([Section 3](#3-text-encoding-tokenizer--clip)).
2. **Which space to generate in.** Diffusion calls the denoising network many times. Doing that directly on $$512 \times 512$$ pixels means every step handles a tensor as large as `[B, 3, 512, 512]`, which is too expensive. SD first trains an autoencoder (a VAE) and freezes it, compresses the image into a latent of shape `[B, 4, 64, 64]`, runs diffusion only in the latent, and decodes back to an image at the end. The latent does not have unit variance, so it is multiplied by a scaling factor of 0.18215 to match the assumption of diffusion ([Section 4](#4-vae-diffusion-in-the-latent-space)).
3. **How to inject the text into the denoising network.** The denoiser originally sees only the noisy image and the time step. A naive idea is to squeeze the sentence into one vector and add it to the whole image, but then every position hears the same message, and the region of the car and the background cannot each take what they need. SD adds cross-attention inside the U-Net: every spatial position of the feature map acts as a query and reads the 77 text vectors, so each position decides for itself which word to listen to. The time step goes in separately through the ResBlocks ([Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions)).
4. **How to make the result follow the text more closely.** Even when the network sees the text, the image is often only "somewhat related". The remedy is classifier-free guidance (CFG): during training, the caption is replaced by an empty string with probability 10%, so the same U-Net learns both the conditional and the unconditional prediction; at inference the difference between the two is amplified by $$w = 7.5$$, extrapolating along "what the text adds" ([Section 9](#9-full-inference-and-cfg)).

Two more modules are not part of these four problems but support them: the scheduler decides how to go from the predicted noise to the next step at inference ([Section 5](#5-noise-schedule-and-scheduler)); the training and inference code are in [Section 8](#8-one-training-step) and [Section 9](#9-full-inference-and-cfg).

The figure below connects these modules along the two data flows for training and inference. It is the skeleton of every later section.

### 1.2 The overall flow: two data flows for training and inference

<figure class="ddpm-fig">
<svg viewBox="0 0 760 450" role="img" aria-label="Data flow of Stable Diffusion training and inference">
  <defs><marker id="sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="10" y="22" class="lane">Training (once per batch)</text>
  <rect x="10" y="40" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="60" text-anchor="middle">Real image</text><text x="65" y="76" text-anchor="middle" class="mono">[B,3,512,512]</text>
  <rect x="150" y="40" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="205" y="60" text-anchor="middle">VAE encoder</text><text x="205" y="76" text-anchor="middle" class="sm">frozen, × 0.18215</text>
  <rect x="290" y="40" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="345" y="60" text-anchor="middle">Clean latent</text><text x="345" y="76" text-anchor="middle" class="mono">[B,4,64,64]</text>
  <rect x="430" y="40" width="110" height="46" rx="8" fill="#fff7ed" stroke="#f79009"/><text x="485" y="60" text-anchor="middle">One-step noising</text><text x="485" y="76" text-anchor="middle" class="sm">random t and noise</text>
  <rect x="570" y="40" width="80" height="46" rx="8" fill="#eef4ff" stroke="#2a6fdb" stroke-width="2"/><text x="610" y="60" text-anchor="middle">U-Net</text><text x="610" y="76" text-anchor="middle" class="sm">trained</text>
  <rect x="675" y="40" width="75" height="46" rx="8" fill="#fef3f2" stroke="#d92d20"/><text x="712" y="60" text-anchor="middle">MSE</text><text x="712" y="76" text-anchor="middle" class="sm">vs. true noise</text>
  <line x1="120" y1="63" x2="148" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="260" y1="63" x2="288" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="400" y1="63" x2="428" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="540" y1="63" x2="568" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="650" y1="63" x2="673" y2="63" stroke="#475467" marker-end="url(#sa)"/>
  <rect x="10" y="120" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="140" text-anchor="middle">Image caption</text><text x="65" y="156" text-anchor="middle" class="sm">10% set to ""</text>
  <rect x="150" y="120" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="205" y="140" text-anchor="middle">Tokenizer</text><text x="205" y="156" text-anchor="middle" class="mono">[B,77]</text>
  <rect x="290" y="120" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="345" y="140" text-anchor="middle">CLIP text encoder</text><text x="345" y="156" text-anchor="middle" class="sm">frozen</text>
  <rect x="430" y="120" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="485" y="140" text-anchor="middle">Text condition</text><text x="485" y="156" text-anchor="middle" class="mono">[B,77,768]</text>
  <line x1="120" y1="143" x2="148" y2="143" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="260" y1="143" x2="288" y2="143" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="400" y1="143" x2="428" y2="143" stroke="#475467" marker-end="url(#sa)"/>
  <path d="M540,143 L610,143 L610,88" fill="none" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="10" y1="200" x2="750" y2="200" stroke="#eaecf0" stroke-width="2"/>
  <text x="10" y="232" class="lane">Inference (generating one image)</text>
  <rect x="10" y="250" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="270" text-anchor="middle">Two prompts</text><text x="65" y="286" text-anchor="middle" class="sm">positive, negative</text>
  <rect x="150" y="250" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="205" y="270" text-anchor="middle">CLIP encoding</text><text x="205" y="286" text-anchor="middle" class="sm">computed once</text>
  <rect x="290" y="250" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="345" y="270" text-anchor="middle">Two text conditions</text><text x="345" y="286" text-anchor="middle" class="mono">[2B,77,768]</text>
  <line x1="120" y1="273" x2="148" y2="273" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="260" y1="273" x2="288" y2="273" stroke="#475467" marker-end="url(#sa)"/>
  <rect x="10" y="340" width="110" height="46" rx="8" fill="#fff" stroke="#475467"/><text x="65" y="360" text-anchor="middle">Random latent noise</text><text x="65" y="376" text-anchor="middle" class="mono">[B,4,64,64]</text>
  <rect x="290" y="325" width="250" height="76" rx="10" fill="#eef4ff" stroke="#2a6fdb" stroke-width="2"/>
  <text x="415" y="350" text-anchor="middle">U-Net (doubled batch) → CFG combine</text>
  <text x="415" y="370" text-anchor="middle">→ scheduler updates the latent</text>
  <text x="415" y="390" text-anchor="middle" class="sm">repeat N steps (e.g. 50)</text>
  <line x1="120" y1="363" x2="288" y2="363" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="345" y1="296" x2="345" y2="323" stroke="#475467" marker-end="url(#sa)"/>
  <rect x="580" y="250" width="110" height="46" rx="8" fill="#f2f4f7" stroke="#98a2b3"/><text x="635" y="270" text-anchor="middle">VAE decoder</text><text x="635" y="286" text-anchor="middle" class="sm">divide by 0.18215 first</text>
  <rect x="580" y="340" width="110" height="46" rx="8" fill="#ecfdf3" stroke="#12b76a"/><text x="635" y="360" text-anchor="middle">Generated image</text><text x="635" y="376" text-anchor="middle" class="mono">[B,3,512,512]</text>
  <path d="M540,385 L560,385 L560,273 L578,273" fill="none" stroke="#475467" marker-end="url(#sa)"/>
  <line x1="635" y1="296" x2="635" y2="338" stroke="#475467" marker-end="url(#sa)"/>
  <text x="10" y="435" class="sm">Training does not use the VAE decoder; plain text-to-image inference does not use the VAE encoder. The negative prompt defaults to "".</text>
</svg>
<figcaption>Gray modules are frozen or parameter-free; the blue U-Net is the only module that is trained.</figcaption>
</figure>

During training, the image is encoded into a latent by the VAE and noised as in DDPM. The U-Net looks at the noisy latent and the time step, reads the text vectors from CLIP through cross-attention, predicts the noise, and we compute the MSE. During generation, we start from a random latent, the U-Net repeatedly denoises it under the guidance of the text (with a sampler such as DDIM), and finally the VAE decodes the result into an image.

Only the U-Net is trained in the whole system. The other modules either have no parameters (the tokenizer and the scheduler) or are pretrained and then frozen (the CLIP text encoder and the VAE). In formulas, inference is three lines [[1]](#ref-1)[[5]](#ref-5):

$$
\hat\epsilon = \epsilon_\theta(z_t, t, c),\qquad
z_{t'} = \operatorname{SchedulerStep}(z_t, \hat\epsilon, t),\qquad
\hat x = D(z_0 / 0.18215)
$$

Here $$z_t$$ is the noisy sample in latent space, $$c$$ is the text condition, $$t'$$ is the next time step chosen by the scheduler, and $$D$$ is the VAE decoder.

### 1.3 How the rest of the post unfolds

Only the U-Net is trained in the whole system, so the later sections first explain the frozen parts: text encoding ([Section 3](#3-text-encoding-tokenizer--clip)), the VAE ([Section 4](#4-vae-diffusion-in-the-latent-space)), and the noise schedule and scheduler ([Section 5](#5-noise-schedule-and-scheduler)). Then comes the bulk of the work, implementing the U-Net, first as a scaled-down teaching version ([Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions)) and then as the SD 1.5 version that matches the official one ([Section 7](#7-the-exact-sd-15-u-net-module-by-module)). Finally everything is wired into one training step ([Section 8](#8-one-training-step)) and inference with CFG ([Section 9](#9-full-inference-and-cfg)). After reading you should be able to say which modules a prompt passes through on its way to an image, what shape the tensor has at each step, and how the core code of each module is written.

## 2. Notation

We follow SD 1.x with $$512 \times 512$$ images:

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$x$$ | RGB image, normalized to $$[-1, 1]$$ | `images` | `[B, 3, 512, 512]` |
| $$z_0$$ | Clean latent (already multiplied by the scaling factor) | `latents` | `[B, 4, 64, 64]` |
| $$z_t$$ | Noisy latent at time step $$t$$ | `noisy_latents` | `[B, 4, 64, 64]` |
| $$t$$ | Time step, $$0 \dots 999$$ | `timesteps` | `[B]` |
| — | Token index | `input_ids` | `[B, 77]`, int64 |
| $$c$$ | Per-token text condition | `text_embeddings` | `[B, 77, 768]` |
| $$\epsilon,\ \hat\epsilon$$ | True noise, predicted noise | `noise`, `predicted_noise` | `[B, 4, 64, 64]` |
| $$d,\ h,\ d_h = d/h$$ | Attention width (the channel count $$C$$ of that layer), number of heads, dimension per head | `channels`, `num_heads`, `head_dim` | SD 1.5: $$h = 8$$, $$d_h$$ = 40 / 80 / 160 |
| $$w$$ | CFG strength | `guidance_scale` | Scalar, commonly 7.5 |

$$B$$ is the batch size (with CFG inference the U-Net batch is $$2B$$), and $$C, H, W$$ are the channels and the height and width of a feature map. Attention projections are written as right multiplication ($$Q = XW_Q$$, tokens are row vectors), and the scaling denominator is $$\sqrt{d_h}$$.

## 3. Text encoding: Tokenizer + CLIP

### 3.1 What it is and why there are two steps

A network cannot consume strings directly, so the text condition is built in two steps [[4]](#ref-4):

1. **Tokenizer**: splits the string into subwords (BPE), looks them up in the vocabulary to get integer indices, and pads to a fixed length of 77. It is a deterministic preprocessing algorithm with **no learnable parameters**.
2. **CLIP text encoder**: a 12-layer Transformer that turns each index into a 768-dimensional vector, and through self-attention (see [the Transformer post, Section 3.4](/deep-learning/en/transformer-study/#34-scaled-dot-product-attention-single-head)) lets each token's vector pick up context.

$$
\text{prompt list}\ \xrightarrow{\text{Tokenizer}}\ \text{token indices}\ [B, 77]\ \xrightarrow{\text{CLIP}}\ c\ [B, 77, 768]
$$

SD 1.x uses the **text part** of OpenAI CLIP ViT-L/14 (for its structure see [the ViT and CLIP post, Section 4.3](/deep-learning/en/vit-clip/#43-the-text-encoder)), about 120 million parameters. CLIP was originally a multimodal model trained by image-text contrastive learning, but Stable Diffusion borrows only its text encoder: the image encoder and the image-text similarity play no role in generation.

### 3.2 CLIP: why its text vectors "understand the picture"

CLIP [[4]](#ref-4) does contrastive learning on about 400 million web image-text pairs: within a batch, the vectors of a matching image and text should be as similar as possible, and those of non-matching pairs as dissimilar as possible. For the symmetric contrastive loss, the learnable temperature (see [the LLM basics post, Section 6.3](/deep-learning/llm-basics/#63-温度)) and the code, see [the ViT and CLIP post, Section 4.4](/deep-learning/en/vit-clip/#44-the-symmetric-contrastive-loss-and-the-learnable-temperature); for the structure of the text encoder, see [Section 4.3](/deep-learning/en/vit-clip/#43-the-text-encoder) of the same post.

For SD you only need to remember the conclusion: a text encoder trained this way outputs vectors that carry information about "what picture this text describes", which makes them better at guiding image generation than a language model trained on text alone. SD 1.x borrows only the **text encoder** of CLIP ViT-L/14 and keeps it frozen; it uses the per-token outputs at all 77 positions, not the single sentence vector used in contrastive training ([Section 3.4](#34-the-clip-text-encoder-keeping-all-77-vectors)).

### 3.3 Tokenizer: 77 positions

The 77 positions consist of one start token `<BOS>` (id 49406), at most 75 content tokens, and one end token `<EOS>` (id 49407); anything left over is filled with padding. Take `"a photo of a cat"` as an example:

```text
position:        0      1     2     3    4     5      6      7      8   ...  76
token:        <BOS>    a  photo   of    a   cat  <EOS>  <PAD>  <PAD> ... <PAD>
input_ids:    49406  320  1125   539  320  2368  49407  49407  49407 ... 49407
attention_mask:   1    1     1     1    1     1      1      0      0  ...     0
```

Two details:

- **A word is not necessarily one token.** BPE (see [the LLM basics post, Section 4.2](/deep-learning/llm-basics/#42-bpe-的训练)) splits rare words into several subwords, each taking one position, so "75 tokens" does not mean "75 words".
- **Padding and `<EOS>` use the same id, 49407.** This is the convention of the Hugging Face `CLIPTokenizer` (which SD 1.x uses); OpenAI's official `clip.tokenize` pads with 0 (see [the ViT and CLIP post, Section 4.3](/deep-learning/en/vit-clip/#43-the-text-encoder)). SD 1.x was trained with 49407, and the U-Net does see the outputs at padding positions (see Pitfall 3 below), so inference must stay consistent with that. You cannot tell the real end token from `input_ids` alone; look at `attention_mask`.

### 3.4 The CLIP text encoder: keeping all 77 vectors

Inside, the encoder is a standard Transformer:

$$
h_i^{(0)} = E_{\text{token}}[\,\text{id}_i\,] + p_i,\qquad
c = \operatorname{Transformer}\big(h^{(0)}\big)\ \in \mathbb{R}^{B \times 77 \times 768}
$$

The output at every position is a **contextual** vector: the same token `bank` gets different vectors in "river bank" and "investment bank".

Tasks such as text classification usually need only one sentence vector `[B, 768]`, but Stable Diffusion keeps the whole `[B, 77, 768]`. The reason lies in the cross-attention of the U-Net ([Section 6.5](#65-spatial-cross-attention-injecting-text-into-the-feature-map)): **every spatial position of the image must be able to "look at" different words**. When generating "a red car on a snowy road", the region where the car sits should attend more to `red` and `car`, and the background region should attend more to `snowy` and `road`. If we averaged everything into one vector beforehand, this ability to pick words by position would be lost.

That is why the code uses `last_hidden_state` rather than `pooler_output` (`[B, 768]`, taken only at the `<EOS>` position):

```python
@torch.no_grad()
def encode_prompts(prompts, tokenizer, text_encoder, device):
    batch = tokenizer(
        list(prompts),
        padding="max_length",                    # pad to 77
        max_length=tokenizer.model_max_length,   # 77
        truncation=True,                         # cut off anything beyond 77
        return_tensors="pt",
    )
    input_ids = batch.input_ids.to(device)                    # [B, 77] int64
    # The official SD 1.x pipeline passes only input_ids, not attention_mask
    text_embeddings = text_encoder(input_ids).last_hidden_state   # [B, 77, 768]
    return text_embeddings
```

Neither the tokenizer nor the text encoder returns a single tensor; each returns an object with several fields. What each field is for:

```text
tokenizer(prompts, ...)  →  BatchEncoding
├── input_ids          [B, 77]        ← actually used by SD
├── attention_mask     [B, 77]        ← not used by SD 1.x
└── ...

text_encoder(input_ids)  →  BaseModelOutputWithPooling
├── last_hidden_state  [B, 77, 768]   ← used by the U-Net's cross-attention
├── pooler_output      [B, 768]       ← sentence vector, for CLIP retrieval/classification
├── hidden_states      optional, every layer's output ("CLIP skip" takes one from here)
└── attentions         optional, attention weights of every layer
```

`pooler_output` is the vector of the last layer at the `<EOS>` position (after the final LayerNorm). One position can stand for the whole sentence because CLIP was trained with exactly this position for image-text contrast, and after many layers of attention `<EOS>` has already seen every token to its left.

> **Pitfalls**
>
> 1. **77 is the sequence length, 768 is the dimension of each token.** `input_ids` are integer indices, not embeddings and not one-hot vectors; the numeric size of an index carries no meaning.
> 2. **Over-long prompts are silently truncated.** Anything after 75 tokens never reaches the encoder and has no effect on generation. The "long prompt" support in many WebUIs splits the text into several chunks of 77, encodes them separately and concatenates the results; that is an extra engineering trick, not a capability of the model itself.
> 3. **The vectors at padding positions are not 0, and the U-Net sees them too.** The CLIP text encoder uses causal attention, where each position sees only the tokens to its left, so padding does not affect the vectors of the real tokens before it. But the output vector at a padding position carries information about the whole sentence, and the U-Net's cross-attention applies **no mask** over any of the 77 positions. This is also why the SD 1.x pipeline does not pass `attention_mask`: the model was trained without a mask, so inference should do the same.
> 4. **Text encoding runs only once per generation.** All denoising steps share the same $$c$$; only the U-Net runs repeatedly in the loop.
> 5. **`pooler_output` finds `<EOS>` by taking the argmax of `input_ids`.** The `<EOS>` id 49407 is the largest in the vocabulary, and padding is also 49407; argmax returns the position of the first maximum, which is exactly the real end token. This trick breaks if you change the tokenizer's padding id.
> 6. **Different versions use different text encoders.** SD 2.x switches to OpenCLIP ViT-H with dimension 1024 and takes the output of the **second to last layer**; SDXL uses two text encoders at once and concatenates their outputs to get dimension 2048. The "CLIP skip" setting in WebUIs refers to which layer from the end is taken.

## 4. VAE: diffusion in the latent space

### 4.1 What it is and why

Why we compress into a latent first, how the autoencoder is trained (L1 + LPIPS + PatchGAN + a very weak KL regularizer), and why it is frozen while the diffusion model is trained were all covered in [the LDM post, Sections 2 to 4](/deep-learning/en/latent-diffusion/#3-why-not-work-in-pixel-space) [[1]](#ref-1). The conclusion is: a separately trained autoencoder compresses the image into a much smaller latent that is perceptually almost lossless, and diffusion runs only in that latent. Here we list only the concrete settings of SD 1.x.

The VAE of SD 1.x (KL-f8) shrinks the spatial size by 8 times, has 4 channels, and has about 84 million parameters:

$$
x \in \mathbb{R}^{3 \times 512 \times 512}\ \xrightarrow{\ E\ }\ z \in \mathbb{R}^{4 \times 64 \times 64}\ \xrightarrow{\ D\ }\ \hat x \in \mathbb{R}^{3 \times 512 \times 512}
$$

The number of elements shrinks by 48 times. The VAE is frozen while the diffusion model is trained. Note that it sits **outside** the U-Net and does not replace the U-Net's own downsampling path.

### 4.2 Scaling factor

The latent produced by the VAE has a standard deviation of about 5.5, while the forward process of diffusion assumes roughly unit-variance data, so we multiply by a constant when going between the VAE latent and the diffusion latent (for the rationale see [the LDM post, Section 7.2](/deep-learning/en/latent-diffusion/#72-the-latent-scaling-factor)):

$$
z_0 = 0.18215 \cdot E(x),\qquad \hat x = D\big(z_0 / 0.18215\big)
$$

$$0.18215 \approx 1/5.49$$ is the reciprocal of the latent standard deviation estimated on the training data. In code you should read `vae.config.scaling_factor` and not hard-code it (SDXL uses 0.13025).

The `vae.encode(images).latent_dist` of Diffusers is not a tensor but a diagonal Gaussian distribution $$q(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$$. The convolutional encoder outputs 8 channels (`moments`, `[B, 8, 64, 64]`): the first 4 are $$\mu$$ and the last 4 are $$\log\sigma^2$$. `sample()` does one reparameterized (see [the math foundations post, Section 5.3](/deep-learning/en/math-foundation/#53-reparameterization)) draw $$z = \mu + \sigma \odot \xi$$, and `mode()` returns $$\mu$$ directly (for the KL regularization and how this distribution is written, see [the LDM post, Section 5.2](/deep-learning/en/latent-diffusion/#52-two-regularizers-kl-reg-and-vq-reg) and [Section 5.3](/deep-learning/en/latent-diffusion/#53-a-minimal-kl-autoencoder)).

```python
@torch.no_grad()
def encode_images(images, vae, sample_posterior=True):
    # images: [B, 3, H, W], range [-1, 1]
    # mean and variance are both [B, 4, H/8, W/8]
    posterior = vae.encode(images).latent_dist
    raw = posterior.sample() if sample_posterior else posterior.mode()
    return raw * vae.config.scaling_factor  # z0 = 0.18215 · E(x), [B, 4, H/8, W/8]

@torch.no_grad()
def decode_latents(latents, vae):
    # [B, 3, 8h, 8w], roughly in [-1, 1]
    decoded = vae.decode(latents / vae.config.scaling_factor).sample
    return (decoded / 2 + 0.5).clamp(0, 1)  # [-1, 1] → [0, 1], for display or saving
```

When to use the encoder and when the decoder:

| Stage | VAE encoder | VAE decoder |
|---|---|---|
| Training the diffusion model | Used (or latents are precomputed and cached), frozen | Not used |
| Text-to-image inference | **Not used**; start directly from a random latent | Used once at the end |
| Image-to-image, inpainting | Used to encode the input image | Used once at the end |

> **Pitfalls**
>
> 1. **Multiply by the scaling factor after encoding and divide before decoding.** If you forget to multiply, the variance of the training data is about 30 times too large and does not match the noise scale at all (in the worked example in the Background, the residual signal at $$t = 999$$ goes from 0.05 to 0.27); if you forget to divide, the decoded image is overexposed, gray, or full of color blocks. Neither mistake raises an error.
> 2. **`sample()` or `mode()`?** In training, `sample()` is the usual choice; for reconstruction checks and image editing, use `mode()` (the mean), whose result is deterministic. The KL weight is only of order $$10^{-6}$$, and the $$\sigma$$ of a trained VAE is very small, so the difference between the two is also small.
> 3. **The image size must be a multiple of 8** so the VAE divides it evenly. The U-Net then downsamples 3 more times. The `UNet2DConditionModel` of Diffusers aligns to the skip sizes (`upsample_size`) when upsampling, so the official pipeline only requires a multiple of 8. The teaching version in [Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions) simply upsamples by 2 and requires the latent to be divisible by 8, that is, the image to be a multiple of 64 ([Section 6.7](#67-assembling-the-full-u-net)).
> 4. **The 4 latent channels are not RGBA.** They are abstract features learned by the VAE; displayed directly as an image you can roughly make out the outlines, but the colors mean nothing.

## 5. Noise schedule and scheduler

### 5.1 Training: the same one-step noising as DDPM

In the latent space, the forward process is exactly the same as in DDPM ([the DDPM post, Section 5](/deep-learning/en/ddpm-from-scratch/#5-forward-noising-the-forward-process)):

$$
z_t = \sqrt{\bar\alpha_t}\,z_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon \sim \mathcal{N}(0, I)
$$

In Diffusers this step is called `scheduler.add_noise(z0, noise, t)`; it is the `q_sample` of the DDPM post. What differs is the noise table of SD 1.x: $$T = 1000$$ with a **scaled linear** schedule, which interpolates linearly in $$\sqrt\beta$$:

$$
\beta_t = \Big(\sqrt{0.00085} + \tfrac{t-1}{T-1}\big(\sqrt{0.012} - \sqrt{0.00085}\big)\Big)^2
$$

```python
T = 1000
# scaled_linear, [T]
betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T) ** 2
# ᾱ_t, [T]
alpha_bars = torch.cumprod(1 - betas, dim=0)
```

![The SD 1.x noise schedule](/deep-learning/assets/stable-diffusion/schedule.png)

Compared with the linear schedule of the original DDPM paper ($$10^{-4} \to 0.02$$), the $$\beta$$ of SD is smaller overall and the noising is gentler: at $$t = 500$$, $$\bar\alpha$$ is 0.28 (0.08 for DDPM). The price is that at the last step $$\sqrt{\bar\alpha_{1000}} \approx 0.068$$, so the data does not become fully pure noise (0.006 for DDPM); we come back to this in Pitfall 3.

### 5.2 Inference: the scheduler decides how to take the next step

At inference, the scheduler does three things: it picks the time steps to visit (for example 50 out of 1000), rescales the U-Net input when needed, and computes the next latent from the U-Net output.

```python
# e.g. [981, 961, ..., 1]
scheduler.set_timesteps(50)
# DDIM: 1; Euler family: σ_max
latents = latents * scheduler.init_noise_sigma
for t in scheduler.timesteps:
    # DDIM: unchanged; Euler family: scales the input
    model_input = scheduler.scale_model_input(latents, t)
    eps = unet(model_input, t, encoder_hidden_states=text_embeddings).sample
    # move to the next selected time step
    latents = scheduler.step(eps, t, latents).prev_sample
```

The U-Net decides "what to predict", and the scheduler decides "how to get to the next step". So the same U-Net can be used with different schedulers:

| Scheduler | What it is | Typical steps |
|---|---|---|
| DDPM | Stochastic Markov reverse process ([the DDPM post, Section 8](/deep-learning/en/ddpm-from-scratch/#8-sampling-the-reverse-process)) | 1000 |
| DDIM | With $$\eta = 0$$, the first-order Euler solver of the ODE ([the DDIM post](/deep-learning/en/ddim/)) | 20–50 |
| PNDM | Official default of SD 1.x, pseudo linear multistep method | 50 |
| Euler / Euler Ancestral | ODE / SDE solvers in the $$\sigma$$ parameterization | 20–30 |
| DPM-Solver++ | Higher-order solver for the diffusion ODE | 15–25 |

> **Pitfalls**
>
> 1. **`num_train_timesteps` and `num_inference_steps` are not the same thing.** The former is the $$T = 1000$$ of training; the latter is how many steps are actually taken at inference.
> 2. **The loop for one scheduler cannot be reused with another.** Euler-type schedulers require the initial latent to be multiplied by `init_noise_sigma` (about 14.6) and every step's input to go through `scale_model_input`; for DDIM both are the identity. If you write the loop for DDIM and then swap in an Euler scheduler, the generated image is pure noise. Always calling both interfaces is the safest.
> 3. **The end point of SD 1.x is not pure noise.** At the maximum noise level in training, about 7% of the signal still remains, yet inference starts from pure Gaussian noise. This makes it hard for the model to generate very bright or very dark images (the mean brightness is "locked" to the middle). Later work proposed changing the schedule so that the terminal signal-to-noise ratio is 0 (zero terminal SNR) and retraining with $$v$$-prediction.
> 4. **The prediction type must match the model.** SD 1.x and SD 2 base use $$\epsilon$$-prediction, and the 768 version of SD 2 uses $$v$$-prediction ([the DDPM post, Section 11](/deep-learning/en/ddpm-from-scratch/#11-what-the-network-should-predict-ε-x-or-v)). A wrong `prediction_type` in the scheduler raises no error; it just produces garbage images.

### 5.3 Without Diffusers: the prediction target and a hand-written reverse step

The scheduler has no learnable parameters, and writing one yourself takes only a few lines. There are three choices for the supervision target in training; the network structure stays the same and only the target differs:

| `prediction_type` | Target | Formula |
|---|---|---|
| `epsilon` (SD 1.5) | The noise that was added | $$\epsilon$$ |
| `v_prediction` (SD 2 768) | Velocity | $$v = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,z_0$$ |
| `sample` | The clean latent | $$z_0$$ |

```python
def training_target(z0, noise, t, alpha_bars, prediction_type="epsilon"):
    # ᾱ_t, broadcast to [B, 1, 1, 1]
    a = alpha_bars[t].view(-1, 1, 1, 1)
    if prediction_type == "epsilon":
        return noise                                           # ε
    if prediction_type == "v_prediction":
        return a.sqrt() * noise - (1 - a).sqrt() * z0          # v = √ᾱ ε − √(1−ᾱ) z0
    if prediction_type == "sample":
        return z0
    raise ValueError(prediction_type)
```

The simplest scheduler at inference is the adjacent-step update of DDPM (for the derivation see [the DDPM post, Section 8](/deep-learning/en/ddpm-from-scratch/#8-sampling-the-reverse-process)): first estimate $$\hat z_0$$ from $$\hat\epsilon$$, then plug it into the posterior mean and variance:

$$
\hat z_0 = \frac{z_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}},\qquad
\mu = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,\hat z_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,z_t,\qquad
z_{t-1} = \mu + \sqrt{\tilde\beta_t}\,\xi
$$

Here $$\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$$. Substituting $$\hat z_0$$ and simplifying, $$\mu$$ becomes the more familiar $$\frac{1}{\sqrt{\alpha_t}}\big(z_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon\big)$$ of the DDPM post.

```python
# t is an integer, z_t → z_{t-1}
def ddpm_step(z_t, eps, t, betas, alpha_bars, generator=None):
    beta, a_bar = betas[t], alpha_bars[t]
    a_bar_prev = alpha_bars[t - 1] if t > 0 else torch.tensor(1.0)
    z0_hat = (z_t - (1 - a_bar).sqrt() * eps) / a_bar.sqrt()                       # ẑ0
    mean = (a_bar_prev.sqrt() * beta / (1 - a_bar)) * z0_hat \
         + ((1 - beta).sqrt() * (1 - a_bar_prev) / (1 - a_bar)) * z_t  # μ, α_t = 1 − β_t
    if t == 0:
        return mean                              # no noise at the last step
    var = beta * (1 - a_bar_prev) / (1 - a_bar)  # β̃_t
    noise = torch.randn(z_t.shape, generator=generator, device=z_t.device, dtype=z_t.dtype)
    return mean + var.sqrt() * noise
```

Replace `scheduler.step` in the loop of [Section 9.2](#92-the-complete-generation-function) with this function and the time steps with `range(999, -1, -1)`, and you have a fully hand-written 1000-step DDPM sampler.

> **Pitfalls**
>
> 1. **This update applies only to adjacent time steps.** When skipping steps (50 steps), replace $$\bar\alpha_{t-1}$$ with the $$\bar\alpha$$ of the next selected time step, or use DDIM directly ([the DDIM post, Section 3](/deep-learning/en/ddim/#3-constructing-a-reverse-process-that-can-skip-steps)).
> 2. **The target, the loss and the sampler must use the same `prediction_type`.** You cannot swap it freely for a given checkpoint: a model trained with $$\epsilon$$ but interpreted as $$v$$ samples noise.

## 6. U-Net: the denoising network with time and text conditions

### 6.1 Three inputs, one output

The interface of the U-Net is "image in, image out", like the Tiny U-Net of the DDPM post, with the text condition added:

$$
\hat\epsilon = \epsilon_\theta(z_t, t, c):\qquad
[B, 4, 64, 64],\ [B],\ [B, 77, 768]\ \longrightarrow\ [B, 4, 64, 64]
$$

The three kinds of information enter the network in three places:

| Information | How it enters | Role |
|---|---|---|
| Noisy latent $$z_t$$ | The backbone of the convolutional encoder–decoder | The current image content |
| Time step $$t$$ | Sinusoidal embedding → MLP → added in every ResBlock | Tells the shared network how much noise there is |
| Text $$c$$ | Cross-attention at selected resolutions | Tells the network what to generate |

The output must have the same shape as the input: the network predicts the noise added to every element of $$z_0$$.

Below we first implement the basic modules and then assemble the full U-Net. All the code shares these imports and one GroupNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)) factory function:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def group_norm(num_channels):
    # Diffusion batches are often small, so use GroupNorm instead of BatchNorm:
    # it does not depend on batch statistics
    return nn.GroupNorm(num_groups=32, num_channels=num_channels)
```

### 6.2 Time step embedding

This is exactly the same sinusoidal embedding as in [the DDPM post, Section 6.2](/deep-learning/en/ddpm-from-scratch/#62-timestep-encoding-sinusoidal-timestep-embedding), followed by a two-layer MLP, producing one time vector shared by all ResBlocks:

$$
\operatorname{emb}(t) = \big[\cos(t\,\omega_0), \dots, \cos(t\,\omega_{D/2-1}),\ \sin(t\,\omega_0), \dots, \sin(t\,\omega_{D/2-1})\big],\qquad
\omega_i = 10000^{-i/(D/2)}
$$

```python
def sinusoidal_timestep_embedding(timesteps, dim, max_period=10_000):
    half = dim // 2
    # ω_i, [D/2]
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(half, device=timesteps.device) / half)
    angles = timesteps.float()[:, None] * freqs[None, :]  # t·ω_i, [B, D/2]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)  # [B, D]

class TimestepEncoder(nn.Module):
    def __init__(self, base_dim, time_dim):
        super().__init__()
        self.base_dim = base_dim
        self.mlp = nn.Sequential(nn.Linear(base_dim, time_dim), nn.SiLU(),
                                 nn.Linear(time_dim, time_dim))

    def forward(self, timesteps):                                  # [B]
        # [B, time_dim]
        return self.mlp(sinusoidal_timestep_embedding(timesteps, self.base_dim))
```

In SD 1.5, `base_dim = 320` and `time_dim = 1280` (4 times larger). Whether cos comes first or sin, and whether the frequency denominator is $$D/2$$ or $$D/2 - 1$$, differs between implementations; it makes no difference as long as training and inference agree, but **when loading someone else's weights you must copy it exactly**.

### 6.3 TimeResBlock: injecting time into the feature map

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/time_res_block.png"><img src="/deep-learning/assets/stable-diffusion/time_res_block.png" alt="TimeResBlock flow diagram"></a>
<figcaption>TimeResBlock: the time vector is projected to one bias per channel and added to the output of the first convolution; the input is added to the output through the skip projection.</figcaption>
</figure>

The ResBlock is the basic convolutional unit of the U-Net. The time vector `[B, time_dim]` goes through a linear layer that projects it to the number of output channels, is reshaped to `[B, C_out, 1, 1]`, and is broadcast-added to all spatial positions:

$$
h = \operatorname{Conv}_1\big(\operatorname{SiLU}(\operatorname{GN}(x))\big) + W_t\,\operatorname{SiLU}(\operatorname{emb}),\qquad
\text{out} = \operatorname{Conv}_2\big(\operatorname{SiLU}(\operatorname{GN}(h))\big) + \operatorname{skip}(x)
$$

```python
class TimeResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
        self.norm2 = group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        # Align channels with a 1×1 conv if they changed, otherwise identity
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels,
                out_channels, 1)

    # x: [B, C_in, H, W], time_embedding: [B, time_dim]
    def forward(self, x, time_embedding):
        h = self.conv1(F.silu(self.norm1(x)))  # [B, C_out, H, W]
        # + [B, C_out, 1, 1], broadcast
        h = h + self.time_projection(time_embedding)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))  # [B, C_out, H, W]
        return h + self.skip(x)                # residual
```

Compared with the TimeResBlock of the DDPM post, this one uses the **pre-activation** order (GroupNorm → SiLU → Conv), which is also the order SD actually uses.

### 6.4 Downsampling and upsampling

```python
class Downsample(nn.Module):              # [B, C_in, H, W] → [B, C_out, H/2, W/2]
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)

class Upsample(nn.Module):                # [B, C_in, H, W] → [B, C_out, 2H, 2W]
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x):
        # Nearest-neighbor upsampling then conv, avoiding the checkerboard
        # artifacts common with transposed convolutions
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))
```

### 6.5 Spatial cross-attention: injecting text into the feature map

#### Cross-attention: a minimal example

The only entry point through which text influences the image in SD is cross-attention. It is the same thing as the cross-attention in the Transformer decoder: **the query comes from the image features, the key and value come from the text**. We use a $$2 \times 2$$ feature map (4 positions) and 3 text tokens to show the shape at each step:

```python
import torch

torch.manual_seed(0)
# Feature channels, attention dim (single head; d_h is the dim of Q and K)
C, d_h = 8, 8
feat = torch.randn(1, C, 2, 2)                # image features [B, C, H, W]
# text tokens [B, 3, 16] (in SD this is [B, 77, 768])
text = torch.randn(1, 3, 16)

W_q, W_k, W_v = torch.randn(C, d_h), torch.randn(16, d_h), torch.randn(16, d_h)
# [B, HW, C] = [1, 4, 8]: each position is a token
x = feat.flatten(2).transpose(1, 2)
Q = x @ W_q                                    # [1, 4, 8]  queries of the 4 image positions
K, V = text @ W_k, text @ W_v                  # [1, 3, 8]  keys, values of the 3 text tokens
A = (Q @ K.transpose(1, 2) / d_h ** 0.5).softmax(dim=-1)  # [1, 4, 3]
# Each row sums to 1: how each position distributes over the 3 words
print(A[0].sum(dim=-1))
# [1, 4, 8]  each position gets a weighted mix of the text information
out = A @ V
# Turn it back into a feature map [B, d_h, H, W]
out = out.transpose(1, 2).reshape(1, d_h, 2, 2)
```

Row $$i$$ of the attention matrix `A` says "which words the $$i$$-th pixel position listens to". In SD this matrix has shape `[B, heads, HW, 77]`. If you take out the column of one particular word and reshape it back to $$H \times W$$, you can see which region of the image that word "controls". Image-editing methods such as Prompt-to-Prompt operate on exactly this map.

#### The full spatial cross-attention

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/spatial_cross_attention.png"><img src="/deep-learning/assets/stable-diffusion/spatial_cross_attention.png" alt="Spatial cross-attention flow diagram"></a>
<figcaption>Spatial cross-attention: the image features are flattened into H·W tokens that serve as queries, and the 77 text vectors serve as keys and values.</figcaption>
</figure>

This is the only entry point through which text controls the image. Every spatial position of the feature map is treated as a token and used as the **query**; the 77 text vectors are the **keys and values**:

$$
Q = X W_Q\ \ [B, HW, C],\qquad K = c\,W_K,\ \ V = c\,W_V\ \ [B, 77, C]
$$

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\Big(\frac{Q K^\top}{\sqrt{d_h}}\Big) V
$$

The attention matrix has shape `[B, heads, HW, 77]`: **for every spatial position, a probability distribution over the 77 words**, which determines which words this position draws information from. With multiple heads, $$C$$ is split into $$h$$ heads of $$d_h = C/h$$ dimensions each (`heads × head_dim` in the code), and the formula above is computed for each head separately.

```python
class SpatialCrossAttention(nn.Module):
    def __init__(self, channels, context_dim, num_heads=8):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads, self.head_dim = num_heads, channels // num_heads
        self.norm = group_norm(channels)
        self.to_q = nn.Linear(channels, channels, bias=False)       # image → Q
        self.to_k = nn.Linear(context_dim, channels, bias=False)    # text 768 → K
        self.to_v = nn.Linear(context_dim, channels, bias=False)    # text 768 → V
        self.to_out = nn.Linear(channels, channels)

    # x: [B, C, H, W], context: [B, L, D_text]
    def forward(self, x, context):
        B, C, H, W = x.shape
        L = context.shape[1]
        # [B, C, H, W] → [B, HW, C]
        tokens = self.norm(x).flatten(2).transpose(1, 2)

        # Split into heads:
        # [B, N, C] → [B, N, heads, head_dim] → [B, heads, N, head_dim]
        q = self.to_q(tokens).view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(context).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(context).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # QKᵀ/√d_h, [B, heads, HW, L]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        weights = scores.softmax(dim=-1)  # normalized over the L words at each position
        out = weights @ v                 # [B, heads, HW, head_dim]

        # Merge heads → [B, HW, C]
        out = out.transpose(1, 2).reshape(B, H * W, C)
        out = self.to_out(out)
        # First swap back to [B, C, HW], then reshape
        out = out.transpose(1, 2).reshape(B, C, H, W)
        return x + out                                 # residual, [B, C, H, W]
```

> **Pitfalls**
>
> 1. **Q comes from the image, K and V come from the text.** Writing it the other way round may still give matching shapes (if the dimensions happen to line up), but the meaning is completely different. The input dimension of `to_k` and `to_v` is the text's 768, not the image's channel count.
> 2. **Flattening needs `transpose` before `reshape`.** Calling `reshape(B, HW, C)` directly on `[B, C, H, W]` mixes channels with spatial positions: the shape is right but the result is wrong (the same trap as in [Section 6.5 of the DDPM post](/deep-learning/en/ddpm-from-scratch/#65-optional-self-attention-in-the-bottleneck)). The same goes for converting back.
> 3. **Softmax** (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)) **is taken over the last dimension (the 77 words).** For each spatial position, the weights over all words sum to 1, not the weights of each word over all positions.
> 4. **Cross-attention is much cheaper than self-attention.** The attention matrix is $$HW \times 77$$; self-attention at the same resolution is $$HW \times HW$$, which at $$64 \times 64$$ is $$4096^2 \approx 17$$ million elements per head. This is also why the highest-resolution attention of SD 1.5 uses the most GPU memory.
> 5. **The real SD uses a Spatial Transformer.** Each attention position is actually: GroupNorm → 1×1 projection → [LayerNorm (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)) → **self-attention** → LayerNorm → **cross-attention** → LayerNorm → feed-forward network (GEGLU)] → 1×1 projection → residual (see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)). Here we keep only the most essential part, the cross-attention.

### 6.6 DownBlock, MidBlock, UpBlock

We combine the modules above into three reusable blocks. Each block applies "ResBlock + cross-attention" at a fixed resolution; they differ in how data enters and leaves:

- **DownBlock**: after processing, it **saves a skip feature**, then downsamples if requested (`add_downsample`).
- **MidBlock**: "ResBlock → attention → ResBlock" at the lowest resolution, without changing the shape.
- **UpBlock**: it first **concatenates** the input with the skip of the matching resolution, then processes, and finally upsamples if requested (`add_upsample`).

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/down_block.png"><img src="/deep-learning/assets/stable-diffusion/down_block.png" alt="DownBlock flow diagram"></a>
</figure>

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/mid_block.png"><img src="/deep-learning/assets/stable-diffusion/mid_block.png" alt="MidBlock flow diagram"></a>
</figure>

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/up_block.png"><img src="/deep-learning/assets/stable-diffusion/up_block.png" alt="UpBlock flow diagram"></a>
<figcaption>Hand-drawn flow diagrams of DownBlock, MidBlock and UpBlock (click an image to enlarge).</figcaption>
</figure>

The figures and the code below differ in the order of operations in two places; the code is authoritative:

- **Where the channel count changes in the DownBlock.** In the figure the ResBlock keeps the channels and downsampling goes $$C \to 2C$$; in the code the ResBlock changes `C_in` into `C_out` and downsampling only changes the resolution. The overall shape change is the same, and the latter matches how Diffusers writes it.
- **Concatenate first or upsample first in the UpBlock.** The figure does "upsample first, then concatenate with the skip", and the output labeled `[B,2C,H/2,W/2]` there should also be `[B,C,H,W]`; the code does "concatenate with the skip of the **same resolution** and process first, then upsample at the end", which is also the order in Diffusers. Both work; the only difference is which resolution's features the skip is paired with.

```python
class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim, context_dim, num_heads,
                 add_downsample=True):
        super().__init__()
        self.res_block = TimeResBlock(in_channels, out_channels, time_dim)
        self.attention = SpatialCrossAttention(out_channels, context_dim, num_heads)
        # The last block does not downsample
        self.downsample = Downsample(out_channels, out_channels) if add_downsample else None

    def forward(self, x, time_embedding, text_embeddings):     # x: [B, C_in, H, W]
        x = self.res_block(x, time_embedding)   # [B, C_out, H, W]
        x = self.attention(x, text_embeddings)  # [B, C_out, H, W]
        # Saved before downsampling, for the UpBlock at the same resolution
        skip = x
        if self.downsample is not None:
            x = self.downsample(x)                             # [B, C_out, H/2, W/2]
        return x, skip

class MidBlock(nn.Module):
    def __init__(self, channels, time_dim, context_dim, num_heads):
        super().__init__()
        self.res_block1 = TimeResBlock(channels, channels, time_dim)
        self.attention = SpatialCrossAttention(channels, context_dim, num_heads)
        self.res_block2 = TimeResBlock(channels, channels, time_dim)

    def forward(self, x, time_embedding, text_embeddings):     # shape unchanged
        x = self.res_block1(x, time_embedding)
        x = self.attention(x, text_embeddings)
        return self.res_block2(x, time_embedding)

class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, time_dim, context_dim,
                 num_heads, add_upsample=True):
        super().__init__()
        # The input is the concatenated channel count
        self.res_block = TimeResBlock(in_channels + skip_channels, out_channels, time_dim)
        self.attention = SpatialCrossAttention(out_channels, context_dim, num_heads)
        # The last block does not upsample
        self.upsample = Upsample(out_channels, out_channels) if add_upsample else None

    # x and skip must have the same H, W
    def forward(self, x, skip, time_embedding, text_embeddings):
        x = torch.cat([x, skip], dim=1)                        # [B, C_in + C_skip, H, W]
        x = self.res_block(x, time_embedding)                  # [B, C_out, H, W]
        x = self.attention(x, text_embeddings)                 # [B, C_out, H, W]
        if self.upsample is not None:
            x = self.upsample(x)                               # [B, C_out, 2H, 2W]
        return x
```

### 6.7 Assembling the full U-Net

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/unet_overview.png"><img src="/deep-learning/assets/stable-diffusion/unet_overview.png" alt="Overall flow diagram of the Stable Diffusion U-Net"></a>
<figcaption>The complete U-Net, using 4 resolution levels as an example: the red dashed line is the time vector, the gray dashed line is the text condition, and the horizontal arrows are skip connections. In the figure, x_skip4 should have shape [B,4C,H/8,W/8] (DownBlock4 does not downsample, so its skip has the same resolution as its output).</figcaption>
</figure>

`channel_multipliers` decides both the number of levels and the channels at each level. $$N$$ resolution levels give $$N$$ DownBlocks and $$N$$ UpBlocks, but **only the first $$N-1$$ downsample or upsample**: the last DownBlock and the first UpBlock both sit at the lowest resolution.

```python
class ConditionalUNet(nn.Module):
    def __init__(self, latent_channels=4, base_channels=64, channel_multipliers=(1, 2, 4, 4),
                 context_dim=768, num_heads=8):
        super().__init__()
        chs = [base_channels * m for m in channel_multipliers]     # e.g. [64, 128, 256, 256]
        n = len(chs)
        self.num_sampling_operations = n - 1
        time_dim = base_channels * 4
        self.time_encoder = TimestepEncoder(base_channels, time_dim)
        self.input_conv = nn.Conv2d(latent_channels, chs[0], 3, padding=1)

        # Down path: block i outputs chs[i]; only the last one does not downsample
        self.down_blocks = nn.ModuleList([
            DownBlock(chs[max(i - 1, 0)], chs[i], time_dim, context_dim, num_heads,
                      add_downsample=i < n - 1)
            for i in range(n)
        ])
        self.mid_block = MidBlock(chs[-1], time_dim, context_dim, num_heads)
        # Up path, from low to high resolution: the input of level i comes from the
        # deeper level (the deepest from mid), the skip from the same level
        self.up_blocks = nn.ModuleList([
            UpBlock(chs[min(i + 1, n - 1)], chs[i], chs[i], time_dim, context_dim, num_heads,
                    add_upsample=i > 0)
            for i in reversed(range(n))
        ])
        self.output_norm = group_norm(chs[0])
        self.output_conv = nn.Conv2d(chs[0], latent_channels, 3, padding=1)

    def forward(self, noisy_latent, timesteps, text_embeddings):
        # noisy_latent: [B, 4, H, W], timesteps: [B], text_embeddings: [B, L, 768]
        factor = 2 ** self.num_sampling_operations
        assert noisy_latent.shape[-1] % factor == 0 and noisy_latent.shape[-2] % factor == 0
        t_emb = self.time_encoder(timesteps)  # [B, time_dim], shared by all blocks
        x = self.input_conv(noisy_latent)     # [B, chs[0], H, W]

        skips = []
        for block in self.down_blocks:                             # each stores one skip
            x, skip = block(x, t_emb, text_embeddings)
            skips.append(skip)
        x = self.mid_block(x, t_emb, text_embeddings)  # [B, chs[-1], H/2^(n-1), W/2^(n-1)]
        # Take skips in reverse order; resolutions match one to one
        for block, skip in zip(self.up_blocks, reversed(skips)):
            x = block(x, skip, t_emb, text_embeddings)
        return self.output_conv(F.silu(self.output_norm(x)))       # [B, 4, H, W]
```

With `base_channels=64`, `channel_multipliers=(1, 2, 4, 4)` and input `[B, 4, 64, 64]`, the shapes change as follows:

```text
input_conv          [B,   4, 64, 64] → [B,  64, 64, 64]
DownBlock 1         → skip1 [B,  64, 64, 64], downsample → [B,  64, 32, 32]
DownBlock 2         → skip2 [B, 128, 32, 32], downsample → [B, 128, 16, 16]
DownBlock 3         → skip3 [B, 256, 16, 16], downsample → [B, 256,  8,  8]
DownBlock 4         → skip4 [B, 256,  8,  8], no downsample → [B, 256,  8,  8]
MidBlock                                          → [B, 256,  8,  8]
UpBlock (+skip4)    cat [B, 512, 8, 8]   → [B, 256,  8,  8], upsample → [B, 256, 16, 16]
UpBlock (+skip3)    cat [B, 512, 16, 16] → [B, 256, 16, 16], upsample → [B, 256, 32, 32]
UpBlock (+skip2)    cat [B, 384, 32, 32] → [B, 128, 32, 32], upsample → [B, 128, 64, 64]
UpBlock (+skip1)    cat [B, 192, 64, 64] → [B,  64, 64, 64], no upsample
output_conv                                       → [B,   4, 64, 64]
```

> **Pitfalls**
>
> 1. **Skips must be taken in reverse order.** The first saved skip, skip1, has the highest resolution and must be kept for the last UpBlock. Use `reversed(skips)` or a stack's `pop()`.
> 2. **The input channels of an UpBlock are "output of the previous level + skip".** If you forget to count the skip's channels, the first convolution of `TimeResBlock` raises a channel mismatch error.
> 3. **The latent size must be divisible by $$2^{N-1}$$.** This teaching version always upsamples by exactly 2. When the size is not divisible, some downsampling rounds up, the upsampled result no longer matches the skip's size, and `torch.cat` raises an error, which is why `forward` starts with an assert. With this implementation, the 3 downsamplings of SD 1.5 require the latent to be divisible by 8, that is, the image size to be a multiple of 64. When the size is not divisible, the `UNet2DConditionModel` of Diffusers passes the skip's size to the upsampling layer (`upsample_size`) and interpolates directly to that size, so the official pipeline only requires the image to be a multiple of 8 ([Section 9.3](#93-running-it-directly-with-diffusers)).
> 4. **"The last block does not resample" does not mean "it does nothing".** It still has a ResBlock and attention; it just keeps the resolution.
> 5. **GroupNorm(32) requires the channel count to be divisible by 32**, and cross-attention requires it to be divisible by the number of heads. Do not choose `base_channels` arbitrarily.

### 6.8 Differences between the teaching version and the real SD 1.5 U-Net

The real SD 1.5 U-Net (about 860 million parameters) has the same topology as the one above; the main differences are the scale and the number of layers in each block (implemented module by module in [Section 7](#7-the-exact-sd-15-u-net-module-by-module)):

| | Teaching version in this post | SD 1.5 |
|---|---|---|
| Channels per level | `base × (1, 2, 4, 4)` | `(320, 640, 1280, 1280)` |
| Time vector dimension | `4 × base` | 1280 |
| Layers per block | 1 ResBlock + 1 attention | Down path: 2 groups of ResBlock + Transformer per block; up path: 3 groups per block |
| Which blocks have attention | All | DownBlock 4 and UpBlock 1 at the lowest resolution (8×8) have no cross-attention; the MidBlock has it |
| Number of skips | 1 per DownBlock, 4 in total | Every ResBlock output and every downsampling output is stored, plus the input convolution, 12 in total; the 12 ResBlocks of the up path take one each |
| Attention structure | Cross-attention only | Spatial Transformer: self-attention + cross-attention + feed-forward network |
| Attention heads | 8 heads | 8 heads (the config field is named `attention_head_dim=8`, but it actually means the number of heads, a well-known historical naming mistake) |

If you just want to use the pretrained U-Net, you do not need to write it yourself: call `UNet2DConditionModel.from_pretrained(..., subfolder="unet")`, and the calling convention is exactly the same as the teaching version above:

```python
predicted_noise = unet(
    sample=noisy_latents,                    # [B, 4, 64, 64]
    timestep=t,                              # [B] or a scalar
    encoder_hidden_states=text_embeddings,   # [B, 77, 768]
).sample                                     # [B, 4, 64, 64]
```

## 7. The exact SD 1.5 U-Net: module by module

The teaching version in [Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions) keeps only the information flow. This section replaces every module with the **real structure in SD 1.5**: the ResBlock gets dropout (see [the neural network basics post, Section 8](/deep-learning/en/nn-basics/#8-regularization-and-train--eval-modes)), the attention position becomes a full Spatial Transformer (self-attention + cross-attention + feed-forward network), each DownBlock has 2 layers, each UpBlock has 3 layers, for 12 skips in total. The assembled network has **859,520,964** parameters, digit for digit the same as the official SD 1.5 `UNet2DConditionModel` (verified at the end of [Section 7.8](#78-assembling-the-full-sd15unet)). [[2]](#ref-2)[[3]](#ref-3)

How the modules contain one another:

```text
SD15UNet
├── time embedding: sinusoidal [B,320] → MLP → temb [B,1280] (Section 6.2)
├── conv_in: [B,4,64,64] → [B,320,64,64]
├── 4 × SD15DownBlock ─┬─ ResnetBlock2D (6.1)
├── SD15MidBlock       ├─ SpatialTransformer (6.4)
├── 4 × SD15UpBlock    │    └─ BasicTransformerBlock (6.3)
│                      │         ├─ Attention: self (6.2)
│                      │         ├─ Attention: cross (6.2)
│                      │         └─ FeedForward (GEGLU, 6.3)
│                      └─ Downsample / Upsample (5.4)
└── GroupNorm → SiLU → conv_out: [B,320,64,64] → [B,4,64,64]
```

The code below reuses the imports, `sinusoidal_timestep_embedding`, `Downsample` and `Upsample` of [Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions); the class names get an `SD15` prefix to distinguish them from the teaching version of [Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions).

### 7.1 ResnetBlock2D

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_resnet_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_resnet_block.png" alt="ResnetBlock2D flow diagram"></a>
<figcaption>ResnetBlock2D. The dashed box above shows where the time embedding comes from (computed only once for the whole network); the orange box is the input of this block.</figcaption>
</figure>

It differs from the TimeResBlock of [Section 6.3](#63-timeresblock-injecting-time-into-the-feature-map) only by a dropout. The formulas are:

$$
h = \operatorname{Conv}_1\big(\operatorname{SiLU}(\operatorname{GN}_1(x))\big) + W_t\,\operatorname{SiLU}(\text{temb})
$$

$$
y = \operatorname{Conv}_2\big(\operatorname{Dropout}(\operatorname{SiLU}(\operatorname{GN}_2(h)))\big) + \operatorname{shortcut}(x)
$$

```python
class ResnetBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, temb_dim=1280, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-5)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        # W_t: 1280 → current channel count
        self.time_emb_proj = nn.Linear(temb_dim, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-5)
        self.dropout = nn.Dropout(dropout)                           # 0 in SD 1.5 training
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.conv_shortcut = (nn.Identity() if in_channels == out_channels
                              # use a 1×1 conv only when the channels change
                              else nn.Conv2d(in_channels, out_channels, 1))

    # x: [B, C_in, H, W], temb: [B, 1280]
    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))  # [B, C_out, H, W]
        # + W_t·SiLU(temb), broadcast to H×W
        h = h + self.time_emb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))           # [B, C_out, H, W]
        return h + self.conv_shortcut(x)                               # residual
```

> **Pitfalls**
>
> 1. **The 1280 dimensions of `temb` have nothing to do with the number of feature channels.** All ResBlocks share the same `temb [B, 1280]`, and each ResBlock projects it with its own `time_emb_proj` to its own 320 / 640 / 1280 channels.
> 2. **The time bias is added after the first convolution and before the second GroupNorm.** Adding it to the input or to the final residual also trains, but it is no longer SD's structure, and the weights cannot be loaded.
> 3. **Skip concatenation is not the ResBlock's job.** The UpBlock is responsible for "more channels after concatenation"; the ResBlock just sees an input with a larger `C_in` and aligns the residual with `conv_shortcut`.

### 7.2 Multi-head attention: self and cross are the same class

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_attention.png"><img src="/deep-learning/assets/stable-diffusion/sd15_attention.png" alt="Multi-head attention flow diagram"></a>
<figcaption>Multi-head attention (named CrossAttnBlock in the figure). x is N image tokens and context is M text tokens; when no context is passed, K and V also come from x, which is self-attention.</figcaption>
</figure>

[Section 6.5](#65-spatial-cross-attention-injecting-text-into-the-feature-map) put the GroupNorm, flattening and residual inside the attention. The real structure separates them: the `Attention` here handles only a token sequence `[B, N, C]`, and **self-attention and cross-attention use the same class**; the only difference is where K and V come from:

$$
Q = x W_Q\ [B, N, C],\qquad K = s W_K,\ V = s W_V\ [B, M, C],\qquad
s = \begin{cases} x & \text{self-attention}\ (M = N) \\ c & \text{cross-attention}\ (M = 77) \end{cases}
$$

```python
class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, num_heads=8):
        super().__init__()
        # If not given, this is self-attention
        context_dim = context_dim or query_dim
        self.num_heads, self.head_dim = num_heads, query_dim // num_heads
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, query_dim, bias=False)
        self.to_out = nn.Linear(query_dim, query_dim)

    def split_heads(self, t):  # [B, N, C] → [B, heads, N, head_dim]
        B, N, _ = t.shape
        return t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    # x: [B, N, C], context: [B, M, C_ctx] or None
    def forward(self, x, context=None):
        source = x if context is None else context
        q = self.split_heads(self.to_q(x))                     # Q, [B, h, N, d]
        k = self.split_heads(self.to_k(source))                # K, [B, h, M, d]
        v = self.split_heads(self.to_v(source))                # V, [B, h, M, d]
        # [B, h, N, M]
        weights = (q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)).softmax(dim=-1)
        # Merge heads → [B, N, C]
        out = (weights @ v).transpose(1, 2).reshape(x.shape)
        return self.to_out(out)
```

> **Pitfalls**
>
> 1. **SD 1.5 always has 8 heads, and `head_dim` varies with the channels.** 320 / 640 / 1280 channels correspond to `head_dim` of 40 / 80 / 160. The config calls it `attention_head_dim=8`, but it is really the number of heads ([Section 6.8](#68-differences-between-the-teaching-version-and-the-real-sd-15-u-net)); SD 2.x changed this to a fixed `head_dim=64`, with the number of heads varying with the channels.
> 2. **Q, K, V have no bias, the output projection does.** If key names do not match when loading weights, this is the likely cause.
> 3. **Self-attention at the highest resolution is the most expensive.** On a $$64 \times 64$$ feature map, $$N = 4096$$ and the attention matrix is $$4096^2$$ per head; cross-attention is only $$4096 \times 77$$. Accelerations such as xFormers and `scaled_dot_product_attention` mainly save here.

### 7.3 Feed-forward network (GEGLU) and BasicTransformerBlock

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_feedforward.png"><img src="/deep-learning/assets/stable-diffusion/sd15_feedforward.png" alt="FeedForward flow diagram"></a>
<figcaption>FeedForward: one linear layer outputs the value and the gate at the same time, the value is multiplied elementwise by GELU(gate), and the result is projected back to C.</figcaption>
</figure>

The feed-forward network uses **GEGLU** (GELU-gated linear unit). First, a recap of two activation functions:

- **GELU** (Gaussian Error Linear Unit, see [the neural network basics post, Section 3.3](/deep-learning/en/nn-basics/#33-common-activation-functions)): $$\operatorname{GELU}(x) = x\,\Phi(x)$$, where $$\Phi$$ is the CDF of the standard normal distribution. Unlike the hard cutoff of ReLU, it smoothly suppresses small or negative inputs and keeps large positive ones.
- **GLU** (Gated Linear Unit): one linear layer outputs two halves $$[v, g]$$, and the result is $$v \odot \sigma(g)$$. $$\sigma(g) \in (0, 1)$$ acts like a soft switch that decides how much of each dimension of the value passes through.

GEGLU replaces the sigmoid with GELU:

$$
[v, g] = W x + b,\qquad \operatorname{GEGLU}(x) = v \odot \operatorname{GELU}(g),\qquad
\operatorname{FF}(x) = W_2\,\operatorname{GEGLU}(x)
$$

The value is the content to pass on, and the gate decides for each dimension, based on the current input, whether to switch it off, keep it, or amplify it. For example, with value $$= [2, -1, 3]$$ and $$\operatorname{GELU}(g) \approx [0, 0, 1.95]$$, the output is about $$[0, 0, 5.85]$$: the first two dimensions are switched off and the third is amplified. Unlike a sigmoid gate, the GELU gate is not limited to $$(0, 1)$$; it can amplify, and it can also take small negative values (down to about $$-0.17$$).

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_transformer_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_transformer_block.png" alt="BasicTransformerBlock flow diagram"></a>
<figcaption>BasicTransformerBlock: the first attention is self-attention (context left empty in the figure), the second is cross-attention, followed by the feed-forward network; all three put LayerNorm first and the residual after (pre-norm).</figcaption>
</figure>

$$
x \leftarrow x + \operatorname{SelfAttn}(\operatorname{LN}_1(x)),\qquad
x \leftarrow x + \operatorname{CrossAttn}(\operatorname{LN}_2(x),\ c),\qquad
x \leftarrow x + \operatorname{FF}(\operatorname{LN}_3(x))
$$

```python
class GEGLU(nn.Module):
    def __init__(self, dim, inner_dim):
        super().__init__()
        self.proj = nn.Linear(dim, inner_dim * 2)            # computes [v, g] in one go

    def forward(self, x):                                   # [B, N, C] → [B, N, inner]
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * F.gelu(gate)                         # v ⊙ GELU(g)

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(GEGLU(dim, dim * mult), nn.Dropout(0.0),
                                 nn.Linear(dim * mult, dim))

    def forward(self, x):                                   # [B, N, C] → [B, N, C]
        return self.net(x)

class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, context_dim=768, num_heads=8):
        super().__init__()
        self.norm1, self.attn1 = nn.LayerNorm(dim), Attention(dim, None, num_heads)  # self
        # cross
        self.norm2, self.attn2 = nn.LayerNorm(dim), Attention(dim, context_dim, num_heads)
        self.norm3, self.ff = nn.LayerNorm(dim), FeedForward(dim)

    # x: [B, HW, C], context: [B, 77, 768]
    def forward(self, x, context):
        x = x + self.attn1(self.norm1(x))           # image tokens look at each other
        x = x + self.attn2(self.norm2(x), context)  # image tokens read the text
        x = x + self.ff(self.norm3(x))              # per-token nonlinear transform
        return x
```

> **Pitfalls**
>
> 1. **The linear layer of GEGLU outputs `2 × inner_dim`.** With `inner_dim = 4C`, `proj` is $$C \to 8C$$ and is then split with `chunk` into two halves; the second linear layer is $$4C \to C$$. Writing it as an ordinary MLP, $$C \to 4C$$, makes neither the parameter count nor the weight shapes match.
> 2. **GELU is not an abbreviation of "greater than or equal to"**; it stands for Gaussian Error Linear Unit.
> 3. **The feed-forward network is computed on each token independently**; information is exchanged between tokens only in the two attention layers.

### 7.4 SpatialTransformer: converting between feature maps and token sequences

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_spatial_transformer.png"><img src="/deep-learning/assets/stable-diffusion/sd15_spatial_transformer.png" alt="SpatialTransformer flow diagram"></a>
<figcaption>SpatialTransformer: after GroupNorm and a 1×1 projection, the map is flattened into H·W tokens, passed through one BasicTransformerBlock, then turned back into a feature map, projected, and added to the residual. The Linear in the figure is implemented as a 1×1 convolution in SD 1.5; the two are equivalent.</figcaption>
</figure>

```python
class SpatialTransformer(nn.Module):
    def __init__(self, channels, context_dim=768, num_heads=8):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels, eps=1e-6)
        # 1×1 conv = a per-position linear layer
        self.proj_in = nn.Conv2d(channels, channels, 1)
        self.transformer_blocks = nn.ModuleList([BasicTransformerBlock(channels, context_dim,
                                                                       num_heads)])
        self.proj_out = nn.Conv2d(channels, channels, 1)

    # x: [B, C, H, W], context: [B, 77, 768]
    def forward(self, x, context):
        B, C, H, W = x.shape
        h = self.proj_in(self.norm(x))                       # [B, C, H, W]
        # [B, HW, C]: one token per position
        h = h.flatten(2).transpose(1, 2)
        for block in self.transformer_blocks:
            h = block(h, context)                            # [B, HW, C]
        # First swap back to [B, C, HW], then reshape
        h = h.transpose(1, 2).reshape(B, C, H, W)
        return x + self.proj_out(h)                          # residual, [B, C, H, W]
```

> **Pitfalls**
>
> 1. **In SD 1.5 each SpatialTransformer has just 1 BasicTransformerBlock** (`transformer_layers_per_block=1`). SDXL stacks up to 10 at low resolutions, which is one of the main reasons for its larger parameter count.
> 2. **`proj_in`/`proj_out` are 1×1 convolutions in SD 1.5 and `nn.Linear` in SD 2.x** (`use_linear_projection=True`). They are mathematically equivalent, but the weight shapes differ (`[C, C, 1, 1]` versus `[C, C]`), so loading one into the other needs a reshape.
> 3. **The GroupNorm here has eps `1e-6`, while the one in the ResBlock has `1e-5`.** When copying weights, such details must match, or the output shows small deviations.

### 7.5 SD15DownBlock: 2 layers, stores 2 to 3 skips

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_down_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_down_block.png" alt="SD 1.5 DownBlock flow diagram"></a>
<figcaption>The SD 1.5 DownBlock: (ResnetBlock2D → SpatialTransformer) repeated 2 times, with the output of each repetition stored as a skip; then downsampling, whose output is stored too. The last block has no downsampling, hence no third skip. The figure writes the channels as C → 2C, but in fact only DownBlocks 2 and 3 double them (320→640→1280), while DownBlocks 1 and 4 keep them unchanged; DownBlock 4 has no SpatialTransformer.</figcaption>
</figure>

```python
class SD15DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, has_attention=True, add_downsample=True,
                 num_layers=2):
        super().__init__()
        # Only the first ResBlock changes the channels
        self.resnets = nn.ModuleList([
            ResnetBlock2D(in_channels if i == 0 else out_channels, out_channels)
            for i in range(num_layers)
        ])
        self.attentions = nn.ModuleList([
            SpatialTransformer(out_channels) for _ in range(num_layers)
        ]) if has_attention else None
        self.downsample = Downsample(out_channels, out_channels) if add_downsample else None

    def forward(self, x, temb, context):              # x: [B, C_in, H, W]
        skips = []
        for i, resnet in enumerate(self.resnets):
            x = resnet(x, temb)                                       # [B, C_out, H, W]
            if self.attentions is not None:
                x = self.attentions[i](x, context)
            skips.append(x)   # store every layer's output
        if self.downsample is not None:
            x = self.downsample(x)                                    # [B, C_out, H/2, W/2]
            skips.append(x)   # store the downsampled one too
        return x, skips
```

Including the output of `conv_in`, the encoder pushes **1 + 3 + 3 + 3 + 2 = 12** skips onto the stack (for a $$512 \times 512$$ input):

| Order | Source | Shape |
|---|---|---|
| 1 | `conv_in` | `[B, 320, 64, 64]` |
| 2, 3 | Layers 1 and 2 of DownBlock 1 | `[B, 320, 64, 64]` |
| 4 | Downsampling of DownBlock 1 | `[B, 320, 32, 32]` |
| 5, 6 | Layers 1 and 2 of DownBlock 2 | `[B, 640, 32, 32]` |
| 7 | Downsampling of DownBlock 2 | `[B, 640, 16, 16]` |
| 8, 9 | Layers 1 and 2 of DownBlock 3 | `[B, 1280, 16, 16]` |
| 10 | Downsampling of DownBlock 3 | `[B, 1280, 8, 8]` |
| 11, 12 | Layers 1 and 2 of DownBlock 4 (no attention) | `[B, 1280, 8, 8]` |

From another angle: **every resolution has 3 skips**: 1 is "the feature on entering this resolution" (`conv_in` or the downsampling output of the previous block), and 2 are the outputs of the two layers at this resolution. This is exactly what lets each UpBlock take 3 skips at one resolution.

### 7.6 SD15UpBlock: 3 layers, each takes 1 skip

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_up_block.png"><img src="/deep-learning/assets/stable-diffusion/sd15_up_block.png" alt="SD 1.5 UpBlock flow diagram"></a>
<figcaption>The SD 1.5 UpBlock: (concatenate one skip → ResnetBlock2D → SpatialTransformer) repeated 3 times, then upsampling (the last block does not upsample). The figure writes the channels as C → C/2, but in fact the two deepest UpBlocks keep 1280, and the last two go 1280→640 and 640→320; the deepest UpBlock has no SpatialTransformer.</figcaption>
</figure>

The UpBlock has one more layer than the DownBlock: each layer first `pop()`s one skip, concatenates it along the channels, then goes through the ResBlock and the SpatialTransformer. 4 UpBlocks × 3 layers use up exactly the 12 skips.

```python
class SD15UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, has_attention=True,
                 add_upsample=True):
        super().__init__()
        self.resnets = nn.ModuleList()
        # skip_channels: channels of the 3 pops
        for i, c_skip in enumerate(skip_channels):
            c_x = in_channels if i == 0 else out_channels
            # The input is the concatenated channel count
            self.resnets.append(ResnetBlock2D(c_x + c_skip, out_channels))
        self.attentions = nn.ModuleList([
            SpatialTransformer(out_channels) for _ in skip_channels
        ]) if has_attention else None
        self.upsample = Upsample(out_channels, out_channels) if add_upsample else None

    # skips: the encoder's stack, popped 3 times here
    def forward(self, x, skips, temb, context):
        for i, resnet in enumerate(self.resnets):
            skip = skips.pop()                                        # last in, first out
            # H, W must match; channels add up
            x = torch.cat([x, skip], dim=1)
            x = resnet(x, temb)                                       # [B, C_out, H, W]
            if self.attentions is not None:
                x = self.attentions[i](x, context)
        if self.upsample is not None:
            x = self.upsample(x)                                # upsample only at the end
        return x
```

The full process of the 12 `pop()` calls ("after concat" is the channel count fed into the ResBlock):

| UpBlock (resolution) | Skips taken, in order | After concat | After ResBlock |
|---|---|---|---|
| 1 (8×8) | 12, 11, 10: `1280, 1280, 1280` | 2560, 2560, 2560 | 1280 |
| 2 (16×16) | 9, 8, 7: `1280, 1280, 640` | 2560, 2560, 1920 | 1280 |
| 3 (32×32) | 6, 5, 4: `640, 640, 320` | 1920, 1280, 960 | 640 |
| 4 (64×64) | 3, 2, 1: `320, 320, 320` | 960, 640, 640 | 320 |

For example, layer 1 of UpBlock 3: its input comes from UpBlock 2 (1280 channels, already upsampled to 32×32); concatenating the 640-channel skip 6 gives 1920, and the ResBlock compresses it to 640. The inputs of the next two layers are both 640.

### 7.7 SD15MidBlock

ResBlock → SpatialTransformer → ResBlock at the lowest resolution, with the shape unchanged:

```python
class SD15MidBlock(nn.Module):
    def __init__(self, channels=1280):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(channels, channels),
                                      ResnetBlock2D(channels, channels)])
        self.attentions = nn.ModuleList([SpatialTransformer(channels)])

    def forward(self, x, temb, context):             # [B, 1280, 8, 8] → [B, 1280, 8, 8]
        x = self.resnets[0](x, temb)
        x = self.attentions[0](x, context)
        return self.resnets[1](x, temb)
```

> **Pitfalls**
>
> 1. **Skips use a stack, last in, first out.** The `conv_in` output, pushed first, is used last, by the last layer of the last UpBlock.
> 2. **Each concatenation only requires matching H and W; the channels may differ** (for example 1280 + 640). The `SD15UNet` here, like the teaching version, always upsamples by exactly 2, so a resolution mismatch usually means the latent size is not divisible by 8.
> 3. **A DownBlock stores a skip after every layer, and an UpBlock takes a skip before every layer.** Storing and taking them only at block boundaries (what the teaching version in [Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions) does) also trains, but the number of skips and the weight shapes then differ from SD.
> 4. **The deepest pair of blocks has no attention** (DownBlock 4 and UpBlock 1, called `DownBlock2D` and `UpBlock2D` in Diffusers); the ones with attention are called `CrossAttnDownBlock2D` and `CrossAttnUpBlock2D`. The MidBlock has attention.

### 7.8 Assembling the full SD15UNet

<figure class="sd-img">
<a href="/deep-learning/assets/stable-diffusion/sd15_unet.png"><img src="/deep-learning/assets/stable-diffusion/sd15_unet.png" alt="Flow diagram of the complete SD 1.5 U-Net"></a>
<figcaption>The complete SD 1.5 U-Net: the red dashed line is the time embedding (t_dim = 320 and 4·t_dim = 1280 in the figure), the gray dashed line is the text condition, and the horizontal arrows mark the grouping of the 12 skips. In the figure the UpBlocks are numbered by resolution (UpBlock4 is the deepest and runs first), the reverse of the execution-order numbering in the text.</figcaption>
</figure>

| Block | Channels (in → out) | Resolution | Attention | Ends with |
|---|---|---|---|---|
| DownBlock 1 | 320 → 320 | 64×64 | Yes | Downsample |
| DownBlock 2 | 320 → 640 | 32×32 | Yes | Downsample |
| DownBlock 3 | 640 → 1280 | 16×16 | Yes | Downsample |
| DownBlock 4 | 1280 → 1280 | 8×8 | No | — |
| MidBlock | 1280 → 1280 | 8×8 | Yes | — |
| UpBlock 1 | 1280 → 1280 | 8×8 | No | Upsample |
| UpBlock 2 | 1280 → 1280 | 16×16 | Yes | Upsample |
| UpBlock 3 | 1280 → 640 | 32×32 | Yes | Upsample |
| UpBlock 4 | 640 → 320 | 64×64 | Yes | — |

```python
class SD15UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_mlp = nn.Sequential(                        # sinusoidal 320 → temb 1280
            nn.Linear(320, 1280), nn.SiLU(), nn.Linear(1280, 1280))
        self.conv_in = nn.Conv2d(4, 320, 3, padding=1)
        self.down_blocks = nn.ModuleList([
            SD15DownBlock(320, 320),
            SD15DownBlock(320, 640),
            SD15DownBlock(640, 1280),
            SD15DownBlock(1280, 1280, has_attention=False, add_downsample=False),
        ])
        self.mid_block = SD15MidBlock(1280)
        self.up_blocks = nn.ModuleList([              # skip_channels in pop order
            SD15UpBlock(1280, 1280, [1280, 1280, 1280], has_attention=False),
            SD15UpBlock(1280, 1280, [1280, 1280, 640]),
            SD15UpBlock(1280, 640, [640, 640, 320]),
            SD15UpBlock(640, 320, [320, 320, 320], add_upsample=False),
        ])
        self.conv_norm_out = nn.GroupNorm(32, 320, eps=1e-5)
        self.conv_out = nn.Conv2d(320, 4, 3, padding=1)

    def forward(self, sample, timesteps, encoder_hidden_states):
        # sample: [B, 4, h, w], timesteps: [B] or scalar, encoder_hidden_states: [B, 77, 768]
        timesteps = torch.as_tensor(timesteps,
                                    device=sample.device).reshape(-1).expand(sample.shape[0])
        # [B, 1280]
        temb = self.time_mlp(sinusoidal_timestep_embedding(timesteps, 320).to(sample.dtype))

        x = self.conv_in(sample)                                       # [B, 320, h, w]
        skips = [x]                                                    # the first skip
        for block in self.down_blocks:
            x, new_skips = block(x, temb, encoder_hidden_states)
            skips.extend(new_skips)                                    # 3 + 3 + 3 + 2
        assert len(skips) == 12

        x = self.mid_block(x, temb, encoder_hidden_states)             # [B, 1280, h/8, w/8]
        for block in self.up_blocks:
            x = block(x, skips, temb, encoder_hidden_states)           # each block pops 3
        assert not skips                                               # exactly 12 used up
        return self.conv_out(F.silu(self.conv_norm_out(x)))           # [B, 4, h, w]
```

Running the full thing on a $$64 \times 64$$ latent takes a lot of memory (the highest-resolution self-attention). To check the structure, a smaller latent is enough, with the topology and channel counts unchanged:

```python
sd15 = SD15UNet().eval()
# 859520964, same as the official SD 1.5 U-Net
print(sum(p.numel() for p in sd15.parameters()))
with torch.no_grad():
    out = sd15(torch.randn(1, 4, 16, 16), torch.tensor([500]), torch.randn(1, 77, 768))
print(out.shape)                                            # torch.Size([1, 4, 16, 16])
```

The parameter count matching to the last digit shows that the layers, channels and biases of every module agree with the official ones; only the parameter names (the keys of the state dict) are not copied exactly, so the official weights cannot be loaded directly.

> **Pitfalls**
>
> 1. **Most parameters are at low resolutions.** The 1280-channel blocks (DownBlocks 3 and 4, the MidBlock, UpBlocks 1 and 2) hold most of the parameters; the computation is the opposite, concentrated in the 64×64 high-resolution attention.
> 2. **The time step must be expanded to the batch size.** At inference the scheduler gives a scalar `t`, while with CFG the batch is $$2B$$; here `reshape(-1).expand(B)` unifies it to `[B]`.
> 3. **The details of the sinusoidal embedding must match the weights.** SD 1.5 puts cos first and uses $$D/2$$ as the frequency denominator (`flip_sin_to_cos=True` and `freq_shift=0` in Diffusers), which is exactly what the function in [Section 6.2](#62-time-step-embedding) does.

## 8. One training step

Training updates only the U-Net, and the objective is exactly the same as DDPM, except that it works on latents with a text-conditioned network:

$$
\mathcal{L} = \mathbb{E}_{x,\,y,\,t,\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,z_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t,\ c(y)\big)\big\rVert^2\Big],\qquad z_0 = 0.18215 \cdot E(x)
$$

Here $$y$$ is the caption paired with the image. So that CFG can be used at inference, during training the caption is replaced by the empty string with probability 10%, so that the same U-Net learns both the conditional and the unconditional prediction ([the DDPM post, Section 10](/deep-learning/en/ddpm-from-scratch/#10-conditional-generation-and-classifier-free-guidance)).

```python
def stable_diffusion_training_step(images, prompts, tokenizer, text_encoder, vae, unet,
                                   noise_scheduler, optimizer, device,
                                   condition_dropout_prob=0.1):
    # 1. Frozen VAE: [B, 3, 512, 512] → z0 [B, 4, 64, 64] (already scaled)
    latents = encode_images(images, vae, sample_posterior=True)

    # 2. One random t and one noise sample per image, noised in one step:
    #    z_t = √ᾱ_t z0 + √(1−ᾱ_t) ε
    noise = torch.randn_like(latents)  # ε, [B, 4, 64, 64]
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                              (latents.shape[0],), device=latents.device)          # [B]
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)           # z_t

    # 3. Replace 10% of captions with "" (the unconditional branch of CFG),
    #    then encode with the frozen CLIP
    drop = torch.rand(len(prompts)) < condition_dropout_prob
    prompts = ["" if d else p for d, p in zip(drop.tolist(), prompts)]
    # c, [B, 77, 768]
    text_embeddings = encode_prompts(prompts, tokenizer, text_encoder, device)

    # 4. Predict the noise, MSE, update only the U-Net
    pred = unet(noisy_latents, timesteps, encoder_hidden_states=text_embeddings).sample  # ε̂
    loss = F.mse_loss(pred.float(), noise.float())  # ‖ε − ε̂‖²
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # Rescale all gradients if their norm exceeds 1
    torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()
```

| Component | State during training |
|---|---|
| VAE encoder / decoder | Pretrained, frozen (the decoder is not involved) |
| Tokenizer | No parameters |
| CLIP text encoder | Pretrained, frozen |
| U-Net | **Trained** |
| Scheduler | No parameters |

> **Pitfalls**
>
> 1. **Frozen modules need `eval()` and `requires_grad_(False)`, and the optimizer should contain only the U-Net's parameters.** Otherwise GPU memory fills up with the gradients of CLIP and the VAE, and they get silently modified.
> 2. **A dropped caption is replaced by the empty string `""`, not by an all-zero vector.** At inference the unconditional branch also uses `encode_prompts([""])`, and the two sides must agree. The encoding of the empty string is still `<BOS><EOS><PAD>...`, and the vectors are not zero.
> 3. **Compute the loss in float32.** In mixed-precision training (see [the large-scale training post, Section 3.2](/deep-learning/large-scale-training/#32-混合精度)) the U-Net output is fp16, and an MSE computed directly on it is not precise enough, so call `.float()` first.
> 4. **Training runs the U-Net only once; it does not run the reverse chain or the VAE decoder.** Large-scale training also precomputes and stores the latents of all images, so the VAE encoder does not even run during training.
> 5. **`clip_grad_norm_` is not required, but it is cheap.** When the gradient of a batch is occasionally very large, it rescales the overall norm to `max_norm`, avoiding a sudden loss spike or NaN. `zero_grad(set_to_none=True)` sets the gradients to `None` instead of 0, which saves memory and also makes the optimizer skip parameters that received no gradient.
> 6. **Separating "preparing the data" from "updating one step" makes testing easier.** Here everything is in one function to stay compact; real code is often split into three layers: `prepare_batch` (the frozen VAE, CLIP and caption dropout, under `no_grad`), `diffusion_loss` (noising, forward pass, MSE, no side effects) and `train_step` (backward pass and optimizer). That way the loss can be unit-tested on its own, and gradient accumulation (see [the large-scale training post, Section 3.3](/deep-learning/large-scale-training/#33-梯度累积)) and mixed precision only change the outermost layer.
> 7. **Full training also needs** mixed precision, gradient accumulation, EMA (see [the neural network basics post, Section 7.3](/deep-learning/en/nn-basics/#73-ema-a-moving-average-of-the-parameters)), multiple GPUs, resolution bucketing and so on; here we keep only the core path that determines the learning objective.

## 9. Full inference and CFG

### 9.1 Two helper functions for CFG

Inference is exactly the same CFG as in [the DDPM post, Section 10](/deep-learning/en/ddpm-from-scratch/#10-conditional-generation-and-classifier-free-guidance), except that the "unconditional" branch is replaced by the **negative prompt** (the empty string by default) [[6]](#ref-6):

$$
\hat\epsilon_{\text{cfg}} = \epsilon_\theta(z_t, t, c_{\text{neg}}) + w\,\big(\epsilon_\theta(z_t, t, c) - \epsilon_\theta(z_t, t, c_{\text{neg}})\big),\qquad w = 7.5
$$

In the implementation the two conditions are concatenated into one batch of `2B` and computed in a single forward pass:

```python
@torch.no_grad()
def encode_cfg_prompts(prompts, negative_prompts, tokenizer, text_encoder, device):
    # c_neg, [B, 77, 768]
    uncond = encode_prompts(negative_prompts, tokenizer, text_encoder, device)
    # c, [B, 77, 768]
    cond = encode_prompts(prompts, tokenizer, text_encoder, device)
    return torch.cat([uncond, cond], dim=0)  # unconditional first, [2B, 77, 768]

@torch.no_grad()
def predict_noise_with_cfg(latents, t, cfg_embeddings, unet, scheduler, guidance_scale):
    # Two copies of the same latent, [2B, 4, h, w]
    model_input = torch.cat([latents, latents], dim=0)
    model_input = scheduler.scale_model_input(model_input, t)
    # [2B, 4, h, w]
    noise = unet(model_input, t, encoder_hidden_states=cfg_embeddings).sample
    # Same order as the concatenation of cfg_embeddings
    eps_uncond, eps_cond = noise.chunk(2)
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)       # ε_cfg, [B, 4, h, w]
```

### 9.2 The complete generation function

```python
@torch.no_grad()
def generate_images(prompts, tokenizer, text_encoder, vae, unet, scheduler, device,
                    negative_prompts=None, height=512, width=512,
                    num_inference_steps=50, guidance_scale=7.5, seed=0):
    B = len(prompts)
    negative_prompts = negative_prompts or [""] * B

    # 1. Encode the text only once: [2B, 77, 768]
    cfg_embeddings = encode_cfg_prompts(prompts, negative_prompts, tokenizer, text_encoder,
                                        device)

    # 2. Start from random noise in latent space: [B, 4, height/8, width/8]
    generator = torch.Generator(device).manual_seed(seed)
    latents = torch.randn(B, unet.config.in_channels, height // 8, width // 8,
                          generator=generator, device=device, dtype=cfg_embeddings.dtype)
    scheduler.set_timesteps(num_inference_steps, device=device)
    latents = latents * scheduler.init_noise_sigma

    # 3. Loop: U-Net (2B) → CFG combine → one scheduler step
    for t in scheduler.timesteps:
        eps = predict_noise_with_cfg(latents, t, cfg_embeddings, unet, scheduler,
                                     guidance_scale)
        latents = scheduler.step(eps, t, latents).prev_sample          # [B, 4, h, w]

    # 4. Decode with the VAE only once: [B, 3, height, width], range [0, 1]
    return decode_latents(latents, vae)
```

How many times each module is called in one generation ($$N$$ is the number of sampling steps):

| Module | Calls |
|---|---|
| Tokenizer + CLIP | 1 (one copy each for positive and negative) |
| U-Net | $$N$$ times, with batch size $$2B$$ each time |
| Scheduler step | $$N$$ times |
| VAE encoder | 0 |
| VAE decoder | 1 |

Most of the time is spent in the U-Net, which is why few-step samplers (DDIM, DPM-Solver) and distillation methods speed up generation directly.

> **Pitfalls**
>
> 1. **The concatenation order and the `chunk` order must agree.** The convention here is unconditional first, conditional second; getting it backwards amounts to making $$w$$ point in the negative direction, and what is generated will be the exact "opposite" of the prompt.
> 2. **The negative prompt is simply the unconditional branch with the empty string replaced.** CFG pushes the result away from $$c_{\text{neg}}$$ and toward $$c$$, which is why writing "blurry, low quality" in the negative prompt works. It needs no extra model or training.
> 3. **A $$w$$ that is too large oversaturates.** 7 to 8 is the usual value for SD 1.x; above 15 the colors and contrast are visibly distorted. $$w = 1$$ is the same as not using CFG and saves half the computation.
> 4. **The dtype must be consistent.** In fp16 inference, the latent, the text condition, the U-Net and the VAE must all use the same precision; `torch.randn` defaults to float32, so specify the dtype.
> 5. **The random seed determines the initial latent.** The same seed, the same prompt and a deterministic scheduler (such as DDIM with $$\eta=0$$) give the same image; with a different scheduler or number of steps, the image changes even for the same seed.

### 9.3 Running it directly with Diffusers

If all you want is to generate images, `StableDiffusionPipeline` wraps all the steps of [Section 9.2](#92-the-complete-generation-function) above:

```python
import torch
from diffusers import StableDiffusionPipeline

if torch.cuda.is_available():
    device, dtype = "cuda", torch.float16          # fp16 on GPU halves memory
elif torch.backends.mps.is_available():
    device, dtype = "mps", torch.float32           # Apple silicon
else:
    device, dtype = "cpu", torch.float32           # works, but very slow

# The model ID is a whole repository: the weights and configs of the tokenizer,
# CLIP, VAE, U-Net and scheduler are all inside
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=dtype, use_safetensors=True,
).to(device)

image = pipe(
    prompt="a photo of a corgi wearing sunglasses, high detail",
    negative_prompt="blurry, low quality, distorted",   # push away from these, see 8.1
    height=512, width=512,
    num_inference_steps=30,
    guidance_scale=7.5,
    # Initial noise is generated on the CPU, so it reproduces across devices
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]                                             # PIL image
image.save("corgi.png")
```

Environment: `pip install -U torch diffusers transformers accelerate safetensors pillow`.

When you take the pipeline apart and call the components by hand (that is the `generate_images` of [Section 9.2](#92-the-complete-generation-function)), there are 5 conventions you must keep:

1. `scheduler.set_timesteps(N)` decides which time steps are actually visited; multiply the initial latent by `scheduler.init_noise_sigma`.
2. Call `scheduler.scale_model_input(latents, t)` before every U-Net call.
3. Pass the same `t` to both the U-Net and `scheduler.step`.
4. The scheduler's `prediction_type` matches the one the U-Net was trained with (`epsilon` for SD 1.5).
5. Divide by `vae.config.scaling_factor` before decoding.

Common parameters:

| Parameter | Typical value | Effect |
|---|---|---|
| `num_inference_steps` | 20–50 | How many steps the scheduler takes; more is slower, not necessarily better |
| `guidance_scale` | 7–8 | CFG strength $$w$$ |
| `negative_prompt` | `""` or "blurry, low quality" | Replaces the unconditional branch |
| `height`, `width` | 512 | The training resolution of SD 1.5; must be a multiple of 8 (not necessarily of 64, see Pitfall 3 in [Section 6.7](#67-assembling-the-full-u-net)); deviating too far from 512 easily produces repeated subjects |
| `generator` | A fixed seed | Determines the initial latent, for reproduction and comparison |

> **Pitfalls**
>
> 1. **The model ID refers to the whole repository**, not to one `.ckpt` / `.safetensors` file. Single-file weights must be loaded with `from_single_file`.
> 2. **The pipeline comes with a safety checker by default**; it is absent when you assemble the components by hand.
> 3. **Manage access tokens with `hf auth login`** (the old command is `huggingface-cli login`), and do not write them into scripts.

### 9.4 Worked example: training and one CFG step on a single latent element

We look at a single element of the latent and compute one step of training and one step of inference:

1. **Encode and scale.** The raw value from the VAE encoder is $$4.0$$ (the standard deviation of the SD VAE latent is about 5.5, so this is a very ordinary value). Multiplying by the scaling factor gives $$z_0 = 0.18215 \times 4.0 = 0.729$$.
2. **One-step noising.** Take a middle time step $$t = 499$$ (Diffusers time steps run over $$0 \dots 999$$). The SD 1.x noise table gives $$\bar\alpha_{499} = 0.278$$, that is, $$\sqrt{\bar\alpha} = 0.527$$ and $$\sqrt{1-\bar\alpha} = 0.850$$. If the sampled noise is $$\epsilon = 0.5$$, then $$z_t = 0.527 \times 0.729 + 0.850 \times 0.5 = 0.809$$. The training target of the U-Net is to predict $$0.5$$ from $$z_t$$.
3. **What happens if you forget to scale.** At the noisiest step $$t = 999$$, $$\sqrt{\bar\alpha} = 0.068$$. With the 0.18215 factor, the residual signal is $$0.068 \times 0.729 = 0.05$$, far smaller than the noise. Without it, it is $$0.068 \times 4.0 = 0.27$$: a sizable chunk of signal remains in the "pure noise", which does not match the assumption at inference time that we start from pure Gaussian noise.
4. **One CFG step.** At inference the U-Net gives an unconditional prediction $$\epsilon_u = 0.20$$ and a conditional prediction $$\epsilon_c = 0.30$$ for this element. With $$w = 7.5$$, $$\hat\epsilon = 0.20 + 7.5 \times (0.30 - 0.20) = 0.95$$: we extrapolate 7.5 times along "the difference the text makes".

The following lines of code reproduce these numbers:

```python
import torch

betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
# the index is the time step t = 0..999
abar = torch.cumprod(1 - betas, dim=0)
z0 = 0.18215 * 4.0
z_t = abar[499].sqrt() * z0 + (1 - abar[499]).sqrt() * 0.5
print(round(abar[499].item(), 3), round(z_t.item(), 3))     # 0.278 0.809
# prints 0.05 0.27
print(round((abar[-1].sqrt() * z0).item(), 2), round((abar[-1].sqrt() * 4.0).item(), 2))
eps_u, eps_c, w = 0.20, 0.30, 7.5
print(round(eps_u + w * (eps_c - eps_u), 2))                # 0.95
```

### 9.5 Code checks

Without downloading any weights, we use random latents and "fake" text conditions to check the U-Net of [Section 6](#6-u-net-the-denoising-network-with-time-and-text-conditions) and the CFG logic of [Section 9.1](#91-two-helper-functions-for-cfg) (the exact U-Net of [Section 7](#7-the-exact-sd-15-u-net-module-by-module) was checked separately at the end of [Section 7.8](#78-assembling-the-full-sd15unet)):

```python
torch.manual_seed(0)
B, L, D_text = 2, 77, 768

# 1. Time embedding: [B] → [B, D], values in [-1, 1]
emb = sinusoidal_timestep_embedding(torch.tensor([0, 999]), 320)
assert emb.shape == (2, 320) and emb.abs().max() <= 1

# 2. Cross-attention: shape unchanged, attention weights sum to 1 over the 77 words
attn = SpatialCrossAttention(channels=64, context_dim=D_text, num_heads=8)
x, context = torch.randn(B, 64, 16, 16), torch.randn(B, L, D_text)
assert attn(x, context).shape == x.shape
q = attn.to_q(attn.norm(x).flatten(2).transpose(1, 2)).view(B, 256, 8, 8).transpose(1, 2)
k = attn.to_k(context).view(B, L, 8, 8).transpose(1, 2)
w = (q @ k.transpose(-2, -1) / math.sqrt(8)).softmax(-1)
assert w.shape == (B, 8, 256, L) and torch.allclose(w.sum(-1), torch.ones(B, 8, 256))

# 3. Full U-Net: output has the same shape as the input; 4 levels, only 3 resamplings
unet = ConditionalUNet(base_channels=32, channel_multipliers=(1, 2, 4, 4))
z_t = torch.randn(B, 4, 32, 32)
eps = unet(z_t, torch.tensor([800, 250]), torch.randn(B, L, D_text))
assert eps.shape == z_t.shape
assert unet.down_blocks[-1].downsample is None and unet.up_blocks[-1].upsample is None

# 4. A size not divisible by 8 fails right away, instead of failing later at cat
try:
    unet(torch.randn(1, 4, 36, 36), torch.tensor([10]), torch.randn(1, L, D_text))
    raise RuntimeError("should have failed")
except AssertionError:
    pass

# 5. CFG concatenation order: w = 1 gives the conditional prediction,
#    w = 0 gives the unconditional one
# Output = latent + mean of the text condition, to tell the two branches apart
class FakeUNet:
    class Out:
        def __init__(self, sample): self.sample = sample
    def __call__(self, sample, t, encoder_hidden_states):
        return self.Out(sample + encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1))

class IdentityScheduler:
    def scale_model_input(self, x, t): return x

latents = torch.randn(B, 4, 8, 8)
c_neg, c = torch.zeros(B, L, D_text), torch.ones(B, L, D_text)
cfg_embeddings = torch.cat([c_neg, c])
for w, expected in [(1.0, latents + 1), (0.0, latents)]:
    out = predict_noise_with_cfg(latents, 0, cfg_embeddings, FakeUNet(), IdentityScheduler(),
                                 w)
    assert torch.allclose(out, expected)

# 6. The scaled_linear schedule of SD 1.x: terminal signal coefficient about 0.068, not 0
betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
assert abs(torch.cumprod(1 - betas, 0)[-1].sqrt().item() - 0.068) < 1e-3
```

## 10. Summary

The five modules of SD 1.x each do one thing, and only the U-Net needs to be trained:

| Module | Input → output | Parameters | In training | At inference |
|---|---|---|---|---|
| Tokenizer | prompt → `[B, 77]` indices | None | Once per batch, 10% of captions emptied | Once each for positive and negative |
| CLIP text encoder | `[B, 77]` → `[B, 77, 768]` | About 120 million, frozen | Once per batch | Computed once, shared by all steps |
| VAE | image ↔ `[B, 4, 64, 64]`, multiply / divide by 0.18215 | About 84 million, frozen | Encoder only (or cached latents) | Decoder only, once |
| U-Net | $$(z_t, t, c) \to \hat\epsilon$$ | About 860 million, **trained** | Once per image | Once per step, batch $$2B$$ |
| Scheduler | noising / taking the next step | None | One `add_noise` | One `step` per step |

Training versus inference:

| | Training | Text-to-image inference |
|---|---|---|
| Starting point | Real image $$x$$ | Random latent $$z_T$$ |
| VAE encoder | Used (or cached latents), multiply by 0.18215 after encoding | Not used |
| Noising | One `add_noise`, random $$t$$ | Not used |
| U-Net calls | Once per image | Once per step (batch doubled with CFG) |
| Text condition | 10% replaced by the empty string | Positive + negative, two copies |
| Target | The known noise $$\epsilon$$ | Unknown, obtained iteratively by the scheduler |
| Loss and gradients | MSE, backpropagation reaches only the U-Net | None |
| VAE decoder | Not used | Divide by 0.18215 first, then use once at the end |

The most important point: **in training we draw one random $$t$$ and build $$z_t$$ in a single step, with no need to walk the whole chain; at inference we do not know the clean latent, so we must walk backward step by step.** This is exactly the same as DDPM; Stable Diffusion just moves it into the latent space and adds the text condition.

## 11. Self-check

1. Which modules make up SD? Which have parameters, and which are trained?
2. Why does SD keep all 77 output vectors of CLIP instead of using only `pooler_output`?
3. Padding and `<EOS>` are both 49407. How do you find the real end position? Does the U-Net see the vectors at padding positions?
4. Where does the scaling factor 0.18215 come from? What happens if you forget to multiply after encoding, or forget to divide before decoding?
5. How does the scaled linear schedule of SD 1.x differ from the linear schedule of DDPM? What problem does "the end point is not pure noise" cause?
6. Where do the time step $$t$$ and the text condition $$c$$ each enter the U-Net?
7. Where do Q, K and V come from in cross-attention? What is the shape of the attention matrix? Over which dimension is the softmax taken?
8. Why is the first linear layer of the GEGLU feed-forward network $$C \to 8C$$?
9. Why does the SD 1.5 U-Net have exactly 12 skips? Why does each UpBlock have 3 layers?
10. Why is the caption replaced by the empty string with probability 10% during training? Why the empty string rather than an all-zero vector?
11. In one 50-step generation with CFG, how many times are the U-Net, CLIP and the VAE decoder called? What happens if the CFG concatenation order is written backwards?
12. Must the width and height of the generated image be multiples of 64?

<details markdown="1">
<summary>Answers</summary>

1. The tokenizer, the CLIP text encoder, the VAE, the U-Net and the scheduler. The tokenizer and the scheduler have no parameters; CLIP and the VAE are pretrained and then frozen; only the U-Net is trained.
2. Each spatial position of the U-Net must attend to different words through cross-attention (the car region looks at `red car`, the background at `snowy road`). If we average, or take only one sentence vector, this ability to pick words by position is lost.
3. argmax returns the position of the first maximum, which is the real `<EOS>`; alternatively, look at `attention_mask`. The U-Net does see them: SD 1.x applies no mask over any of the 77 positions, and the output at a padding position carries information about the whole sentence (causal attention lets it see all the real tokens).
4. It is the reciprocal of the standard deviation of the latent on the training data (about 5.49), which makes the latent close to unit variance, consistent with the data scale assumed by the noise schedule. If you forget to multiply, the training data is more than 5 times larger than the noise scale, and a lot of signal remains at the last step; if you forget to divide, the decoded image is overexposed, gray, or made of color blocks. Neither raises an error.
5. SD interpolates linearly in $$\sqrt\beta$$ from $$\sqrt{0.00085}$$ to $$\sqrt{0.012}$$, which is gentler overall than the $$10^{-4} \to 0.02$$ of DDPM; at the maximum noise level $$\sqrt{\bar\alpha} \approx 0.068$$, so about 7% of the signal remains. Inference nevertheless starts from pure Gaussian noise, and the model finds it hard to generate very bright or very dark images.
6. Time: sinusoidal embedding → MLP gives `temb` (1280 dimensions), and every ResBlock projects it into one bias per channel and adds it to the feature map. Text: it enters as K and V in the cross-attention of the Spatial Transformer.
7. Q comes from the image features (one token per spatial position), K and V come from the 77 text vectors. The attention matrix is `[B, heads, HW, 77]`, and the softmax is taken over the last dimension (the 77 words).
8. The linear layer must output the value and the gate halves at once, each of size `inner_dim = 4C`, so it is $$C \to 8C$$, then `chunk` splits it into two; the second linear layer is $$4C \to C$$.
9. The `conv_in` output gives 1; each of the first three DownBlocks gives 2 layer outputs plus 1 downsampling output, 3 in all; the last DownBlock does not downsample and gives only 2: $$1 + 3 + 3 + 3 + 2 = 12$$. Each resolution has exactly 3, so each UpBlock has 3 layers and each layer pops one.
10. So that the same U-Net learns both the conditional and the unconditional prediction, which makes CFG possible at inference. The unconditional branch at inference uses the CLIP encoding of the empty string (`<BOS><EOS><PAD>…`, which is not zero), and training must match it.
11. The U-Net 50 times (batch $$2B$$ each time); CLIP 1 time (positive and negative encoded together); the VAE decoder 1 time; the VAE encoder 0 times. Writing the order backwards amounts to pushing in the opposite direction of the prompt, and what is generated is the "opposite" of the prompt.
12. No. The official pipeline only requires a multiple of 8 (the VAE downsamples by 8); the U-Net in Diffusers upsamples to the skip's size when the size is not divisible. A multiple of 64 is only a requirement of the teaching version in Section 6 of this post, because it always upsamples by exactly 2.

</details>

## 12. Key takeaways

- **What are the parts of Stable Diffusion?** The tokenizer, the CLIP text encoder, the VAE, the U-Net and the scheduler. Only the U-Net is trained; the tokenizer and the scheduler have no parameters, and CLIP and the VAE are pretrained and then frozen.
- **How does it differ from DDPM?** The math and the training objective are the same. What differs is that diffusion runs in the VAE's $$4 \times 64 \times 64$$ latent, the condition is the per-token CLIP vectors injected through cross-attention, and inference uses CFG.
- **How does text enter the network?** Prompt → 77 tokens → CLIP → `[B, 77, 768]`. In the U-Net's cross-attention, the image features are the query and the text is the key/value, and each spatial position takes a weighted average over the 77 words. All 77 vectors are kept so that different positions can attend to different words.
- **How does time enter the network?** Sinusoidal embedding → MLP → in every ResBlock, projected into one bias per channel and added to the feature map.
- **Why the scaling factor?** The standard deviation of the VAE latent is about 5.5; multiplying by 0.18215 brings it close to 1, consistent with the data scale assumed by the diffusion process. Multiply after encoding, divide before decoding.
- **What is the structure of the U-Net?** $$N$$ DownBlocks (each stores one skip, the first $$N-1$$ downsample) → MidBlock → $$N$$ UpBlocks (concatenate skips in reverse order, the first $$N-1$$ upsample). SD 1.5 has 4 levels, channels 320/640/1280/1280, and about 860 million parameters.
- **What does the real SD 1.5 U-Net have beyond the teaching version?** The attention after the ResBlock becomes a Spatial Transformer (self-attention → cross-attention → GEGLU feed-forward, all pre-norm with residuals); 2 layers per DownBlock and 3 per UpBlock; every layer output, every downsampling and `conv_in` store a skip, 12 in total, and each UpBlock layer pops one. The parameter count is 859,520,964.
- **What does one training step do?** Encode the image → one-step noising with a random $$t$$ and noise → encode the text (10% emptied) → the U-Net predicts the noise → MSE → update only the U-Net.
- **What does one inference run do?** Encode the positive and negative prompts once → start from a random latent, and at each step U-Net (doubled batch) + CFG + scheduler → decode once with the VAE.
- **Pitfalls**: multiply by the scaling factor after encoding and divide before decoding; in cross-attention, Q comes from the image, K/V from the text, and the softmax is over the 77 words; the CFG concatenation order must match the `chunk` order; the scheduler's `prediction_type`, `init_noise_sigma` and `scale_model_input` must match the model; the official pipeline only requires width and height to be multiples of 8.

