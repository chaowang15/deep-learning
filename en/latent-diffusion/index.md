---
date: 2026-11-27 03:18:00 -0800
tags: [Diffusion, VAE, LDM, Stable Diffusion]
keywords: >-
  Latent Diffusion Model, LDM, perceptual compression, semantic compression, autoencoder, KL-reg, VQ-reg, LPIPS, PatchGAN, downsampling factor, scale factor, cross-attention, concatenation conditioning, Stable Diffusion, PyTorch.
summary: >-
  Why latent diffusion runs diffusion in an autoencoder's latent space: perceptual vs. semantic compression, the architecture in the paper's Figure 3, two-stage training, the full autoencoder loss, the downsampling factor f, latent scaling, and cross-attention vs. concatenation conditioning. Includes a runnable tiny LDM on FashionMNIST compared with pixel-space diffusion.
layout: note
lang: en
title: "Latent diffusion (LDM): moving diffusion into a latent space"
description: "Why latent diffusion runs DDPM inside an autoencoder's latent space: perceptual vs semantic compression, the LDM architecture, two-stage training, autoencoder losses, the downsampling factor, latent scaling, cross-attention and concat conditioning, plus a runnable tiny LDM on FashionMNIST."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig svg .it{font-style:italic;font-family:"Times New Roman",serif;font-size:16px}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.sd-img{margin:1.2em 0;text-align:center}
.sd-img img{max-width:100%;height:auto;border:1px solid #eaecf0;border-radius:6px}
.sd-img figcaption{color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Latent diffusion (LDM): moving diffusion into a latent space

[DDPM](/deep-learning/en/ddpm-from-scratch/) adds and removes noise on pixels. In theory there is nothing wrong with that, but at a resolution like $$512 \times 512$$ the U-Net has to process hundreds of thousands of pixels at every step, and sampling repeats this for dozens or hundreds of steps, so both training and inference are very expensive. The Latent Diffusion Model (LDM, Rombach et al., CVPR 2022, the paper *High-Resolution Image Synthesis with Latent Diffusion Models*) takes a direct approach:

1. First train a separate **autoencoder** (see [the neural network basics post, Section 12.1](/deep-learning/en/nn-basics/#121-autoencoder)) that compresses an image into a much smaller latent that is nearly lossless perceptually (for example $$512 \times 512 \times 3 \to 64 \times 64 \times 4$$).
2. Freeze it, and then run **completely standard DDPM in the latent space**.
3. At generation time, denoise in the latent space and decode once with the decoder at the end to get the image.

Not one of the diffusion formulas, the training objective or the samplers changes; what changes is only "the space in which we diffuse". [Stable Diffusion](/deep-learning/en/stable-diffusion/) is a scaled-up version of this paper. This post covers the paper's ideas, its architecture figure and the details of two-stage training, and then trains a Tiny LDM on a CPU as an experiment.

## References

This post mainly follows the original LDM paper [1] and the official repository [2]; the autoencoder training recipe comes from VQGAN [3]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022. [arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752). The architecture figure (the paper's Figure 3), the experiments on the downsampling factor f, the two regularizers and the conditioning mechanisms all come from this paper and its appendix.
- <a id="ref-2"></a>**[2] Official repository**: CompVis/latent-diffusion [github.com/CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion). The autoencoder and LDM configurations, and the loss function implementations.
- <a id="ref-3"></a>**[3] VQGAN**: Esser, Rombach, Ommer. *Taming Transformers for High-Resolution Image Synthesis*. CVPR 2021. [arxiv.org/abs/2012.09841](https://arxiv.org/abs/2012.09841). The L1 + LPIPS + PatchGAN autoencoder training recipe in [Section 5](#5-stage-1-the-autoencoder-for-perceptual-compression).
- <a id="ref-4"></a>**[4] LPIPS**: Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*. CVPR 2018. [arxiv.org/abs/1801.03924](https://arxiv.org/abs/1801.03924). The perceptual loss.

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: why diffuse in a small space | Compress first, then diffuse; skip the details the eye cannot see |
| 2 | Notation | |
| 3 | Why not work in pixel space: perceptual and semantic compression | Most bits are details the eye cannot see; leave them to the autoencoder |
| 4 | The paper's overall architecture (Figure 3), two-stage training | Train the autoencoder first and freeze it, then train diffusion in the latent space |
| 5 | Stage 1: how the autoencoder is trained (L1 + LPIPS + PatchGAN + KL/VQ regularization) | The KL weight is about $$10^{-6}$$ and only prevents scale drift |
| 6 | How to choose the downsampling factor $$f$$ | $$f = 4$$ or 8 works best |
| 7 | Stage 2: training diffusion in the latent space, the latent scaling factor | The formulas do not change; multiply by $$s$$ after encoding and divide by $$s$$ before decoding |
| 8 | Conditioning mechanisms: cross-attention and concatenation | Text and class labels go through cross-attention; spatially aligned conditions are concatenated directly |
| 9 | Experiment: a Tiny LDM on FashionMNIST, compared with pixel space | About 13 times faster per step, and better quality with the same number of steps |
| 10 | Results in the paper, from LDM to Stable Diffusion | SD swaps in a frozen CLIP text encoder |
| 11 | Costs and further developments | The autoencoder is the upper bound on quality |
| 12–14 | Summary, self-check, key takeaways | |

### Prerequisites

- **DDPM**: forward noising, training a network to predict the noise, and reverse step-by-step denoising; see [the DDPM post](/deep-learning/en/ddpm-from-scratch/). For DDIM sampling, see [the DDIM post](/deep-learning/en/ddim/).
- **VAE and VQ-VAE**: encoder, decoder, KL regularization and codebook; see [the VAE post](/deep-learning/en/generative-models-1-vae/).
- **PatchGAN and VQGAN**: an adversarial loss makes reconstructions sharper; see [the GAN post, Section 5.4](/deep-learning/en/generative-models-2-gan/#54-image-translation-pix2pix-patchgan-and-cyclegan) and [Section 5.6](/deep-learning/en/generative-models-2-gan/#56-vqgan).
- **cross-attention**: the queries come from one sequence and the keys / values from another; see [the Transformer post](/deep-learning/en/transformer-study/).
- **CFG**: compute both the conditional and the unconditional prediction and extrapolate along their difference; see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg).

## 1. Background

To draw a $$512 \times 512$$ image with a diffusion model, we start from noise of the same size and denoise it for dozens of steps; at every step the U-Net looks at all 786 thousand numbers, so both training and sampling are expensive. Worse, most of those numbers are tiny textures the eye can barely see, while the information that decides "what is being drawn" is far smaller. It is like painting: the composition and the objects can be settled on a small canvas first, and the details only need to be added once at the end, rather than being revised over and over on the full-size canvas.

### 1.1 Moving diffusion into a much smaller space

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="Denoising in pixel space vs. in latent space">
  <defs><marker id="bga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="150" y="24" text-anchor="middle" class="lane">Pixel-space diffusion (DDPM)</text>
  <rect x="40" y="40" width="220" height="220" fill="#fff4ec" stroke="#e0662b"/>
  <text x="150" y="145" text-anchor="middle">x: 512 × 512 × 3</text>
  <text x="150" y="165" text-anchor="middle" class="sm">786 thousand numbers</text>
  <text x="150" y="285" text-anchor="middle" class="sm">The U-Net runs on every pixel, for dozens of steps</text>
  <text x="530" y="24" text-anchor="middle" class="lane">Latent diffusion (LDM)</text>
  <rect x="330" y="100" width="100" height="100" fill="#fff4ec" stroke="#e0662b"/>
  <text x="380" y="155" text-anchor="middle" class="sm">image x</text>
  <path d="M432,150 L478,150" stroke="#667085" stroke-width="1.5" marker-end="url(#bga)"/>
  <text x="455" y="140" text-anchor="middle" class="sm">encode ℰ</text>
  <rect x="490" y="135" width="30" height="30" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="505" y="185" text-anchor="middle" class="sm">z: 64 × 64 × 4</text>
  <text x="505" y="201" text-anchor="middle" class="sm">16 thousand numbers (1/48)</text>
  <path d="M522,150 L560,150" stroke="#667085" stroke-width="1.5" marker-end="url(#bga)"/>
  <rect x="565" y="120" width="80" height="60" rx="6" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="605" y="145" text-anchor="middle">denoise</text>
  <text x="605" y="163" text-anchor="middle">z for N steps</text>
  <path d="M647,150 L685,150" stroke="#667085" stroke-width="1.5" marker-end="url(#bga)"/>
  <text x="666" y="140" text-anchor="middle" class="sm">decode 𝒟</text>
  <text x="712" y="155" text-anchor="middle" class="sm">image</text>
  <text x="530" y="285" text-anchor="middle" class="sm">Encoder used once in training; decoder runs once at generation</text>
</svg>
<figcaption>Generating the same 512×512 image: pixel-space diffusion processes about 786 thousand numbers at every step; the LDM first compresses to 64×64×4 (the SD setting), so each diffusion step handles only 1/48 of the data.</figcaption>
</figure>

On the left is ordinary pixel-space diffusion. On the right, an encoder first compresses the image into a much smaller latent, all the denoising steps run on this small map, and a decoder restores the image only once at the end. Compression and restoration each happen once, while the part repeated dozens of times gets smaller, so the savings apply to every step. The "compression" here is not a plain downscale: it is done by a trained autoencoder, which must make sure the decoded image is perceptually almost unchanged. Why this split is reasonable, and where to make it, is covered in [Section 3](#3-why-not-work-in-pixel-space).

### 1.2 What you should know after reading

- Why we can compress first and diffuse afterwards: the division of labor between perceptual and semantic compression ([Section 3](#3-why-not-work-in-pixel-space));
- How the compressor (the autoencoder) is trained and how much to compress ([Section 5](#5-stage-1-the-autoencoder-for-perceptual-compression), [Section 6](#6-how-to-choose-the-downsampling-factor-f));
- What changes in the formulas when we diffuse in the latent instead of in pixels ([Section 7](#7-stage-2-diffusion-in-the-latent-space));
- How conditions such as text and class labels are plugged in ([Section 8](#8-conditioning-mechanisms-cross-attention-and-concatenation)), and the results of the Tiny LDM experiment ([Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist)).

## 2. Notation

| Symbol | Meaning | Code variable | Shape (SD 1.x, 512×512) |
|---|---|---|---|
| $$x$$ | Image, normalized to $$[-1, 1]$$ | `x` | `[B, 3, 512, 512]` |
| $$\mathcal{E},\ \mathcal{D}$$ | Encoder and decoder of the autoencoder | `encoder`, `decoder` | — |
| $$f$$ | Spatial downsampling factor, $$f = H/h$$ | `2 ** num_down` | 8 |
| $$s$$ | Latent scaling factor, $$s = 1/\hat\sigma$$ | `scale` | Scalar; 0.18215 for SD 1.x |
| $$z_0 = s \cdot \mathcal{E}(x)$$ | Clean latent (already multiplied by the scaling factor $$s$$) | `z0` | `[B, 4, 64, 64]` |
| $$z_t$$ | Noisy latent at time step $$t$$ | `z_t` | `[B, 4, 64, 64]` |
| $$y,\ \tau_\theta(y)$$ | The condition (text, class, image, ...) and its encoding, $$M$$ tokens of $$d_\tau$$ dimensions each | `labels` / `context` | Text: `[B, 77, 768]` |
| $$\epsilon_\theta$$ | The denoising U-Net in the latent space | `unet` | Input and output have the same shape as $$z_t$$ |
| $$d,\ h,\ d_h = d/h$$ | Width, number of heads and per-head dimension of cross-attention | `channels`, `num_heads`, `head_dim` | SD 1.5 at the highest resolution: 320, 8, 40 |

$$B$$ is the batch size. As elsewhere on this site, cross-attention writes tokens as row vectors and multiplies the projection matrices on the right ($$Q = X W_Q$$); this differs from the paper's left-multiplication convention only by a transpose ([Section 8.1](#81-cross-attention-a-general-interface-for-conditions)).

## 3. Why not work in pixel space

### 3.1 Where the compute goes

A $$512 \times 512$$ RGB image has $$3 \times 512 \times 512 = 786{,}432$$ numbers. Pixel-space DDPM runs the U-Net at this resolution at every sampling step (convolution and attention costs both grow with the number of pixels, and self-attention grows quadratically), and during training it also has to store the activations of every layer for backpropagation (see [the neural network basics post, Section 5](/deep-learning/en/nn-basics/#5-backpropagation-and-autograd)). The latent of SD 1.x has $$4 \times 64 \times 64 = 16{,}384$$ numbers, **48 times fewer**. The U-Net does not become exactly 48 times faster (the channel counts and the number of layers stay), but the spatial size is 8 times smaller in each dimension, and the costs of both convolution and attention drop sharply. This is why an LDM can be trained on a single GPU and can generate $$512^2$$ or even larger images.

#### Worked example: where the savings come from

The SD 1.x setting: an image has $$512 \times 512 \times 3 = 786{,}432$$ numbers and the latent has $$64 \times 64 \times 4 = 16{,}384$$ numbers, 48 times fewer.

- The cost of **convolution** is roughly proportional to the number of spatial positions: $$512^2 / 64^2 = 64$$ times.
- The cost of **self-attention** (see [the Transformer post, Section 3.4](/deep-learning/en/transformer-study/#34-scaled-dot-product-attention-single-head)) is proportional to the square of the number of tokens. On a $$64 \times 64$$ latent every position is a token, 4096 in total, so one attention map has $$4096^2 \approx 1.7 \times 10^7$$ elements. Doing the same on $$512 \times 512$$ pixels gives $$262{,}144^2 \approx 6.9 \times 10^{10}$$ elements, 4096 times more, which is simply infeasible.
- With **50 sampling steps**, all of these costs are multiplied by 50, while the decoder runs only once at the end.

In the small experiment in [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist), a $$32 \times 32$$ image is compressed to $$4 \times 8 \times 8$$, and the same U-Net trains about 13 times faster per step.

### 3.2 Perceptual compression and semantic compression

The paper makes a deeper point: **most of the bits in a digital image correspond to details the human eye cannot perceive**. The authors analyzed the rate–distortion curve of a trained pixel-space diffusion model (the horizontal axis is "how many bits are used" and the vertical axis is "reconstruction error") and found that learning can be roughly divided into two stages [[1]](#ref-1):

- **Perceptual compression**: removing high-frequency details. The error drops a lot, but very little "semantics" is learned.
- **Semantic compression**: the part that a real generative model learns, namely the relations between objects, composition and concepts.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="Perceptual compression and semantic compression">
  <defs><marker id="fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <line x1="80" y1="250" x2="700" y2="250" stroke="#475467" marker-end="url(#fa)"/>
  <line x1="80" y1="250" x2="80" y2="30" stroke="#475467" marker-end="url(#fa)"/>
  <text x="700" y="275" text-anchor="end" class="sm">Rate: bits used (further right is closer to the original image)</text>
  <text x="70" y="40" text-anchor="end" class="sm">Distortion</text>
  <rect x="80" y="40" width="210" height="210" fill="#eef4ff" opacity=".8"/>
  <rect x="290" y="40" width="410" height="210" fill="#fff7ed" opacity=".8"/>
  <path d="M95,125 C150,165 210,192 290,206 C380,226 520,236 690,240" fill="none" stroke="#2a6fdb" stroke-width="2.5"/>
  <text x="185" y="70" text-anchor="middle" class="lane">Semantic compression</text>
  <text x="185" y="90" text-anchor="middle" class="sm">A few bits decide what is drawn</text>
  <text x="185" y="106" text-anchor="middle" class="sm">Left to diffusion (generation)</text>
  <text x="495" y="70" text-anchor="middle" class="lane">Perceptual compression</text>
  <text x="495" y="90" text-anchor="middle" class="sm">Many bits are just high-frequency details the eye cannot see</text>
  <text x="495" y="106" text-anchor="middle" class="sm">Left to the autoencoder (compression + reconstruction)</text>
  <line x1="290" y1="40" x2="290" y2="250" stroke="#d92d20" stroke-dasharray="5 4"/>
  <text x="298" y="150" class="sm" style="fill:#d92d20">The LDM cuts here:</text>
  <text x="298" y="166" class="sm" style="fill:#d92d20">it removes only the perceptually unimportant part</text>
</svg>
<figcaption>A sketch redrawn from the idea of the paper's Figure 2 (not the original data). Pixel-space diffusion learns both parts in a single model; the LDM uses an autoencoder to first absorb the big part on the right.</figcaption>
</figure>

A pixel-space diffusion model can, through its loss function, "not care much" about those imperceptible details, but **its gradients and network computation still have to cover every pixel**. The idea of the LDM is to separate the two parts: first use a gentle compression stage that removes only the perceptually unimportant information, and then let the diffusion model concentrate on semantics in the remaining, more compact space.

### 3.3 Why a 2D latent rather than a sequence of tokens

The "compress first, then generate" route existed before the LDM: VQ-VAE (see [the VAE post, Section 7](/deep-learning/en/generative-models-1-vae/#7-vq-vae-discrete-latents)), VQGAN (see [the GAN post, Section 5.6](/deep-learning/en/generative-models-2-gan/#56-vqgan)) and DALL·E compress an image into discrete tokens and then generate them with an autoregressive Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)). But an autoregressive model has to flatten the 2D latent into a 1D sequence, and the longer the sequence, the harder it is to train, so these methods are forced to **compress very aggressively** (for example $$f = 16$$ or even 32), which loses a lot of image detail.

The latent of an LDM is a **2D feature map that keeps the spatial structure**, and the generator is a convolutional U-Net, which is naturally good at 2D structure, so only a gentle compression ($$f = 4$$ or 8) is needed and much more detail is preserved. This also means the latent is not a "semantic vector": it is more like a low-resolution, multi-channel feature map that still carries local information such as position, contour and color.

> **Pitfalls**
>
> 1. **A latent is not a resize.** Shrinking an image to $$64 \times 64$$ loses information outright; the 4 channels output by the encoder are a learned compressed representation, from which the decoder can recover far more detail than a $$64 \times 64$$ image holds.
> 2. **A latent is not a purely semantic representation either.** It keeps strong spatial structure (in the experiment in [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist) you can recognize the outline of a garment just by looking at the latent channels). The semantics are what the diffusion model learns in this space.
> 3. **48 times is the element count, not the speedup.** The actual speedup depends on the U-Net architecture; the paper concludes that $$f = 4 \sim 16$$ gives the best balance between efficiency and generation quality ([Section 6](#6-how-to-choose-the-downsampling-factor-f)).

## 4. The paper's overall architecture

### 4.1 The architecture figure

Below is a redrawing of the structure in the paper's Figure 3: pixel space on the left, latent space in the middle, and conditioning on the right. [[1]](#ref-1)

<figure class="ddpm-fig">
<svg viewBox="0 0 760 470" role="img" aria-label="Overall LDM architecture, redrawn from Figure 3 of the paper">
  <defs>
    <marker id="la" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
    <marker id="lr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d92d20"/></marker>
    <marker id="lg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#12b76a"/></marker>
  </defs>
  <!-- regions -->
  <rect x="8" y="8" width="150" height="372" rx="10" fill="#fdf2f2" stroke="#f4b4b4"/>
  <text x="83" y="30" text-anchor="middle" class="lane">Pixel space</text>
  <rect x="168" y="8" width="420" height="372" rx="10" fill="#ecfdf3" stroke="#a6e9c5"/>
  <text x="378" y="30" text-anchor="middle" class="lane">Latent space</text>
  <rect x="598" y="8" width="154" height="372" rx="10" fill="#f2f4f7" stroke="#d0d5dd"/>
  <text x="675" y="30" text-anchor="middle" class="lane">Conditioning</text>
  <!-- pixel space: x, E, D, x~ -->
  <text x="40" y="85" text-anchor="middle" class="it">x</text>
  <polygon points="70,60 120,72 120,98 70,110" fill="#fff" stroke="#d92d20"/>
  <text x="95" y="90" text-anchor="middle" class="it">ℰ</text>
  <line x1="50" y1="85" x2="68" y2="85" stroke="#475467" marker-end="url(#la)"/>
  <polygon points="70,292 120,280 120,330 70,318" fill="#fff" stroke="#d92d20"/>
  <text x="95" y="310" text-anchor="middle" class="it">𝒟</text>
  <text x="40" y="310" text-anchor="middle" class="it">x̃</text>
  <line x1="68" y1="305" x2="52" y2="305" stroke="#475467" marker-end="url(#la)"/>
  <!-- latent: forward diffusion on top -->
  <text x="200" y="90" text-anchor="middle" class="it">z</text>
  <line x1="120" y1="85" x2="188" y2="85" stroke="#475467" marker-end="url(#la)"/>
  <rect x="225" y="66" width="250" height="38" rx="8" fill="#fff" stroke="#98a2b3"/>
  <text x="350" y="90" text-anchor="middle">Diffusion process (no parameters)</text>
  <line x1="210" y1="85" x2="223" y2="85" stroke="#475467" marker-end="url(#la)"/>
  <line x1="475" y1="85" x2="520" y2="85" stroke="#475467" marker-end="url(#la)"/>
  <text x="540" y="90" text-anchor="middle" class="it">z<tspan baseline-shift="sub" font-size="11">T</tspan></text>
  <!-- denoising U-Net -->
  <rect x="200" y="150" width="340" height="190" rx="10" fill="#fff" stroke="#2a6fdb" stroke-width="2"/>
  <text x="370" y="172" text-anchor="middle" class="lane">Denoising U-Net ε<tspan baseline-shift="sub" font-size="10">θ</tspan></text>
  <!-- encoder side boxes -->
  <rect x="220" y="190" width="40" height="120" rx="4" fill="#eef4ff" stroke="#2a6fdb"/>
  <rect x="275" y="210" width="34" height="80" rx="4" fill="#eef4ff" stroke="#2a6fdb"/>
  <rect x="324" y="228" width="30" height="44" rx="4" fill="#eef4ff" stroke="#2a6fdb"/>
  <rect x="386" y="228" width="30" height="44" rx="4" fill="#eef4ff" stroke="#2a6fdb"/>
  <rect x="431" y="210" width="34" height="80" rx="4" fill="#eef4ff" stroke="#2a6fdb"/>
  <rect x="480" y="190" width="40" height="120" rx="4" fill="#eef4ff" stroke="#2a6fdb"/>
  <!-- QKV mini blocks -->
  <g class="sm">
    <rect x="281" y="296" width="22" height="16" rx="3" fill="#fff7ed" stroke="#f79009"/><text x="292" y="308" text-anchor="middle" class="sm">QKV</text>
    <rect x="328" y="276" width="22" height="16" rx="3" fill="#fff7ed" stroke="#f79009"/><text x="339" y="288" text-anchor="middle" class="sm">QKV</text>
    <rect x="390" y="276" width="22" height="16" rx="3" fill="#fff7ed" stroke="#f79009"/><text x="401" y="288" text-anchor="middle" class="sm">QKV</text>
    <rect x="437" y="296" width="22" height="16" rx="3" fill="#fff7ed" stroke="#f79009"/><text x="448" y="308" text-anchor="middle" class="sm">QKV</text>
  </g>
  <line x1="260" y1="250" x2="273" y2="250" stroke="#475467" marker-end="url(#la)"/>
  <line x1="309" y1="250" x2="322" y2="250" stroke="#475467" marker-end="url(#la)"/>
  <line x1="354" y1="250" x2="384" y2="250" stroke="#475467" marker-end="url(#la)"/>
  <line x1="416" y1="250" x2="429" y2="250" stroke="#475467" marker-end="url(#la)"/>
  <line x1="465" y1="250" x2="478" y2="250" stroke="#475467" marker-end="url(#la)"/>
  <!-- skip connections -->
  <path d="M240,190 L240,182 L500,182 L500,188" fill="none" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#la)"/>
  <path d="M292,210 L292,200 L448,200 L448,208" fill="none" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#la)"/>
  <path d="M339,228 L339,218 L401,218 L401,226" fill="none" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#la)"/>
  <!-- z_T into unet, output z_{T-1} -->
  <path d="M540,96 L540,130 L180,130 L180,250 L218,250" fill="none" stroke="#475467" marker-end="url(#la)"/>
  <text x="190" y="122" class="sm">Training: z<tspan baseline-shift="sub" font-size="9">t</tspan>; sampling: start from z<tspan baseline-shift="sub" font-size="9">T</tspan></text>
  <line x1="520" y1="250" x2="556" y2="250" stroke="#475467" marker-end="url(#la)"/>
  <text x="572" y="255" text-anchor="middle" class="it">z<tspan baseline-shift="sub" font-size="10">t−1</tspan></text>
  <path d="M572,262 L572,360 L190,360 L190,272 L218,272" fill="none" stroke="#475467" stroke-dasharray="2 3" marker-end="url(#la)"/>
  <text x="380" y="354" text-anchor="middle" class="sm">Denoise T times (or N DDIM steps) to get z₀</text>
  <path d="M200,330 L150,330 L150,305 L122,305" fill="none" stroke="#475467" marker-end="url(#la)"/>
  <text x="160" y="345" class="sm">z₀</text>
  <!-- conditioning -->
  <rect x="612" y="50" width="126" height="28" rx="6" fill="#fff" stroke="#98a2b3"/><text x="675" y="69" text-anchor="middle">Semantic map</text>
  <rect x="612" y="86" width="126" height="28" rx="6" fill="#fff" stroke="#98a2b3"/><text x="675" y="105" text-anchor="middle">Text</text>
  <rect x="612" y="122" width="126" height="28" rx="6" fill="#fff" stroke="#98a2b3"/><text x="675" y="141" text-anchor="middle">Representations</text>
  <rect x="612" y="158" width="126" height="28" rx="6" fill="#fff" stroke="#98a2b3"/><text x="675" y="177" text-anchor="middle">Images</text>
  <polygon points="640,214 710,214 698,250 652,250" fill="#fff" stroke="#12b76a"/>
  <text x="675" y="237" text-anchor="middle" class="it">τ<tspan baseline-shift="sub" font-size="10">θ</tspan></text>
  <line x1="675" y1="188" x2="675" y2="212" stroke="#475467" marker-end="url(#la)"/>
  <path d="M652,240 L600,240 L600,320 L470,320 L460,314" fill="none" stroke="#12b76a" stroke-width="1.6" marker-end="url(#lg)"/>
  <path d="M600,320 L410,320 L404,294" fill="none" stroke="#12b76a" stroke-width="1.6" marker-end="url(#lg)"/>
  <path d="M600,320 L600,326 L340,326 L340,294" fill="none" stroke="#12b76a" stroke-width="1.6" marker-end="url(#lg)"/>
  <path d="M340,326 L292,326 L292,314" fill="none" stroke="#12b76a" stroke-width="1.6" marker-end="url(#lg)"/>
  <text x="675" y="272" text-anchor="middle" class="sm">cross-attention:</text>
  <text x="675" y="287" text-anchor="middle" class="sm">into K, V of each QKV</text>
  <path d="M612,64 L594,64 L594,142 L190,142 L190,236 L216,236" fill="none" stroke="#d92d20" stroke-dasharray="6 3" marker-end="url(#lr)"/>
  <!-- legend -->
  <line x1="20" y1="410" x2="50" y2="410" stroke="#475467" marker-end="url(#la)"/><text x="56" y="414" class="sm">Data flow</text>
  <rect x="175" y="402" width="22" height="16" rx="3" fill="#fff7ed" stroke="#f79009"/><text x="203" y="414" class="sm">cross-attention</text>
  <line x1="310" y1="410" x2="340" y2="410" stroke="#12b76a" stroke-width="1.6" marker-end="url(#lg)"/><text x="346" y="414" class="sm">Condition τθ(y)</text>
  <line x1="430" y1="410" x2="460" y2="410" stroke="#475467" stroke-dasharray="4 3"/><text x="466" y="414" class="sm">Skip link</text>
  <line x1="545" y1="410" x2="575" y2="410" stroke="#d92d20" stroke-dasharray="6 3"/><text x="581" y="414" class="sm">Concatenated to input</text>
  <text x="20" y="446" class="sm">The red trapezoids are the autoencoder trained in stage 1 and then frozen;<tspan x="20" dy="1.2em">the blue U-Net and the green τθ are trained together in stage 2.</tspan></text>
</svg>
<figcaption>Overall LDM architecture, redrawn following the layout of the paper's Figure 3. The top row is the forward noising used in training, and below it is the denoising U-Net. The condition is either encoded by τθ and injected through cross-attention (text, class labels), or concatenated directly to the U-Net input (conditions that are spatially aligned with the output, such as segmentation maps and low-resolution images).</figcaption>
</figure>

Each block in the figure:

| Component | Role | When it is trained |
|---|---|---|
| $$\mathcal{E}$$ | Image $$x$$ → latent $$z$$, spatial size reduced by a factor of $$f$$ | Stage 1, then frozen |
| $$\mathcal{D}$$ | Latent → image $$\tilde x$$ | Stage 1, then frozen |
| Diffusion process | $$z \to z_t$$, exactly the same noising formula as DDPM, no parameters | — |
| Denoising U-Net $$\epsilon_\theta$$ | Predicts the noise in $$z_t$$; the middle layers contain cross-attention | Stage 2 |
| $$\tau_\theta$$ | Encodes the condition $$y$$ into a token sequence (a Transformer for text, an embedding for class labels) | Stage 2, trained together with the U-Net (SD swaps in a frozen CLIP; see [Section 10.2](#102-what-stable-diffusion-changed)) |
| Concatenation (switch) | A spatially aligned condition is concatenated with $$z_t$$ along the channel dimension | — |

### 4.2 Two-stage training and inference

The whole system is trained in two stages, and the losses of the two stages are completely different:

| Stage | What is trained | Input | Loss |
|---|---|---|---|
| 1. Perceptual compression | $$\mathcal{E}$$, $$\mathcal{D}$$ (and the discriminator) | Images | Reconstruction + perceptual + adversarial + regularization ([Section 5](#5-stage-1-the-autoencoder-for-perceptual-compression)) |
| 2. Latent diffusion | $$\epsilon_\theta$$ (and $$\tau_\theta$$) | $$z_0 = s \cdot \mathcal{E}(x)$$, produced by the frozen encoder | MSE of noise prediction in the latent space ([Section 7](#7-stage-2-diffusion-in-the-latent-space)) |
| Inference: text to image | None | Random $$z_T$$ | Denoise → $$\mathcal{D}(z_0 / s)$$; the decoder runs only once |
| Inference: image to image, inpainting | None | The input image encoded by $$\mathcal{E}$$ | Same as above |

Why the autoencoder is frozen in stage 2:

- **Fixed target**: if the encoder kept changing, the latent of the same image would keep moving, and the diffusion model would be chasing a moving target.
- **Cacheable**: the whole training set can be encoded in advance and stored, so diffusion training never has to run the encoder.
- **Reusable**: the same autoencoder can serve many diffusion models (all the tasks in the paper share a few autoencoders, and the versions of SD 1.x share a single VAE).
- **Clear division of labor**: reconstruction quality and generation quality are optimized and evaluated separately.

This is an engineering choice, not a mathematical necessity; but joint training makes the latent space unstable, and most later work follows the "train the tokenizer first, then freeze it" recipe.

> **Pitfalls**
>
> 1. **"The VAE is used only at inference time" is wrong.** Diffusion training needs the encoder to turn every training image into $$z_0$$ (or the latents are cached in advance); it just receives no gradients. Only pure text-to-image inference does not need the encoder.
> 2. **The starting point is $$z_T \sim \mathcal{N}(0, I)$$; the end point is not.** The diffusion model turns Gaussian noise into "samples that look like real latents"; the decoder can only decode inputs that "look like real latents". Feeding a Gaussian sample directly to the decoder gives a meaningless blob of texture (there is a figure in [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist)).

## 5. Stage 1: the autoencoder for perceptual compression

### 5.1 The full training objective

The paper's autoencoder follows the VQGAN training recipe. With only a pixel-wise loss such as L1 or L2, the model "averages" the uncertain high-frequency details and the reconstructions come out blurry, so two more terms are added to make the reconstruction sharp **perceptually** [[3]](#ref-3)[[4]](#ref-4):

$$
\mathcal{L}_{\text{AE}} =
\underbrace{\| x - \tilde x \|_1}_{\text{reconstruction}}
+ \underbrace{\mathcal{L}_{\text{LPIPS}}(x, \tilde x)}_{\text{perceptual}}
+ \lambda_{\text{adv}} \underbrace{\mathcal{L}_{\text{GAN}}(\tilde x)}_{\text{adversarial}}
+ \underbrace{\mathcal{L}_{\text{reg}}}_{\text{regularization}},
\qquad \tilde x = \mathcal{D}(\mathcal{E}(x))
$$

- **LPIPS perceptual loss**: feed both $$x$$ and $$\tilde x$$ into a pretrained VGG and compare the distances between the features of several layers. It cares about the contours and textures that the human eye is sensitive to, and does not require every pixel to be identical.
- **PatchGAN** (see [the GAN post, Section 5.4](/deep-learning/en/generative-models-2-gan/#54-image-translation-pix2pix-patchgan-and-cyclegan)) **adversarial loss**: the discriminator does not give one score to the whole image, but scores every local patch (its output is a map of "real or fake"). This forces the decoder to produce realistic local textures instead of a blurry average. The discriminator uses the hinge loss, and it is switched on only after some training (so that the reconstruction stabilizes first).
- **Regularization term**: it prevents the scale of the latent space from drifting arbitrarily. There are two choices, described in [Section 5.2](#52-two-regularizers-kl-reg-and-vq-reg).

The weight $$\lambda_{\text{adv}}$$ of the adversarial term is not a constant. It is computed **adaptively** from the ratio of the sizes of the two gradients at the last layer of the decoder, so that the adversarial gradient and the reconstruction gradient stay on the same order of magnitude:

$$
\lambda_{\text{adv}} = \frac{\big\| \nabla_{G_L} \mathcal{L}_{\text{rec}} \big\|}{\big\| \nabla_{G_L} \mathcal{L}_{\text{GAN}} \big\| + \delta},
\qquad G_L = \text{weights of the last decoder layer},\ \delta = 10^{-4}
$$

```python
def adaptive_gan_weight(rec_loss, gan_loss, last_layer_weight, max_weight=1e4):
    # λ_adv = ‖∇ L_rec‖ / (‖∇ L_GAN‖ + δ); both gradients are taken
    # w.r.t. the weights of the decoder's last layer
    rec_grad = torch.autograd.grad(rec_loss, last_layer_weight, retain_graph=True)[0]
    gan_grad = torch.autograd.grad(gan_loss, last_layer_weight, retain_graph=True)[0]
    weight = rec_grad.norm() / (gan_grad.norm() + 1e-4)
    # just a coefficient; no gradient flows through it
    return weight.clamp(0.0, max_weight).detach()

def hinge_d_loss(logits_real, logits_fake):
    # Discriminator: push scores of real patches to >= 1, fake patches to <= -1
    return 0.5 * (F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean())

def generator_gan_loss(logits_fake):
    # Decoder (generator) side: make the discriminator score the reconstruction high
    return -logits_fake.mean()
```

### 5.2 Two regularizers: KL-reg and VQ-reg

The paper experiments with two regularizers, which correspond to two kinds of models (this is what KL / VQ in the names refer to) [[1]](#ref-1):

**KL-reg**: the encoder outputs a diagonal Gaussian $$q(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}\sigma^2)$$, samples from it with the reparameterization trick (see [the math foundations post, Section 5.3](/deep-learning/en/math-foundation/#53-reparameterization)), and adds a KL penalty toward $$\mathcal{N}(0, I)$$:

$$
z = \mu + \sigma \odot \xi,\ \ \xi \sim \mathcal{N}(0, I),\qquad
\mathcal{L}_{\text{reg}} = \lambda_{\text{KL}} \cdot \tfrac12 \sum \big( \mu^2 + \sigma^2 - 1 - \log \sigma^2 \big)
$$

Unlike the textbook VAE, $$\lambda_{\text{KL}}$$ is **very small** (about $$10^{-6}$$). It only keeps the latent's scale from running away; it does not require the latent distribution to be close to a standard normal, nor that the decoder turn an arbitrary Gaussian sample into a good image. So the trained $$\sigma$$ is small and the encoder is almost deterministic. SD uses this variant (KL-f8, 4 channels).

**VQ-reg**: a vector quantization layer is placed in the decoder and replaces the feature at each position with the nearest vector in the codebook:

$$
z_q[i, j] = e_k,\quad k = \arg\min_m \| z[i, j] - e_m \|_2
$$

The difference from VQGAN (see the VQ-VAE in [the VAE post, Section 7](/deep-learning/en/generative-models-1-vae/#7-vq-vae-discrete-latents) and [the GAN post, Section 5.6](/deep-learning/en/generative-models-2-gan/#56-vqgan)) is that **the quantization layer is "absorbed" into the decoder**. The diffusion model operates on the continuous latent $$z$$ **before** quantization, and quantization happens only at decoding time. In this way diffusion still takes place in a continuous space, while the quantization layer acts as a regularizer.

```python
class VectorQuantizer(nn.Module):
    """For VQ-reg: replace the continuous latent with the nearest codebook vector
    at the decoder's entrance"""
    def __init__(self, num_codes=8192, dim=4, beta=0.25):
        super().__init__()
        self.codebook = nn.Embedding(num_codes, dim)
        self.beta = beta

    def forward(self, z):                                          # z: [B, d, h, w]
        flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])       # [B·h·w, d]
        idx = torch.cdist(flat, self.codebook.weight).argmin(dim=1)
        z_q = self.codebook(idx).view(z.shape[0], z.shape[2], z.shape[3], -1).permute(0, 3,
                                                                                      1, 2)
        # codebook loss + commitment loss (β controls how hard the encoder is
        # pulled toward the codebook)
        loss = F.mse_loss(z_q, z.detach()) + self.beta * F.mse_loss(z, z_q.detach())
        z_q = z + (z_q - z).detach()  # straight-through: gradients pass straight through
        return z_q, loss
```

The paper's observation: models with VQ regularization have slightly worse reconstruction metrics but **sometimes better generation quality**; the paper used VQ-f4 for tasks such as super-resolution and inpainting, and the large text-to-image model used KL-f8.

### 5.3 A minimal KL autoencoder

Below is the autoencoder used in the experiment in [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist), with the KL-reg above written out in full. To finish training in a few minutes on a CPU, only L1 + KL is kept, and LPIPS and the discriminator are dropped ([Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist) shows the cost: blurrier reconstructions):

```python
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.block(x)

class TinyEncoder(nn.Module):
    """x [B, C, H, W] → (μ, log σ²), each [B, z_ch, H/f, W/f], f = 2 ** num_down"""
    def __init__(self, in_ch=1, ch=64, z_ch=4, num_down=2):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ch, 3, padding=1), ResBlock(ch)]
        for _ in range(num_down):
            # halve the resolution
            layers += [nn.Conv2d(ch, ch, 3, stride=2, padding=1), ResBlock(ch)]
        layers += [nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 2 * z_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # the first half of the channels is μ, the second half is log σ²
        mean, logvar = self.net(x).chunk(2, dim=1)
        return mean, logvar.clamp(-30.0, 20.0)

class TinyDecoder(nn.Module):
    """z [B, z_ch, h, w] → x̃ [B, C, h·f, w·f]"""
    def __init__(self, out_ch=1, ch=64, z_ch=4, num_down=2):
        super().__init__()
        layers = [nn.Conv2d(z_ch, ch, 3, padding=1), ResBlock(ch)]
        for _ in range(num_down):
            # double the resolution
            layers += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(ch, ch, 3, padding=1), ResBlock(ch)]
        layers += [nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, out_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)

class TinyAutoencoderKL(nn.Module):
    def __init__(self, in_ch=1, ch=64, z_ch=4, num_down=2):
        super().__init__()
        self.encoder = TinyEncoder(in_ch, ch, z_ch, num_down)
        self.decoder = TinyDecoder(in_ch, ch, z_ch, num_down)

    def encode(self, x, sample=True):
        mean, logvar = self.encoder(x)
        if not sample:
            # use the mean (the mode); the result is deterministic
            return mean, mean, logvar
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)   # z = μ + σ·ξ
        return z, mean, logvar

    def decode(self, z):
        return self.decoder(z)

def autoencoder_loss(model, x, kl_weight=1e-6):
    z, mean, logvar = model.encode(x)
    x_hat = model.decode(z)
    rec = (x - x_hat).abs().mean()                                        # ‖x − x̃‖₁
    kl = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=(1, 2, 3)).mean()
    return rec + kl_weight * kl, rec, kl
```

Compared with the VAE of SD, the structure is the same (convolutions + ResBlocks + downsampling, with $$2 \times$$ channels at the exit for $$\mu, \log\sigma^2$$). The SD version is deeper and wider (channels 128/256/512/512, $$f = 8$$, one self-attention layer at the lowest resolution, about 84 million parameters) and is trained with the full L1 + LPIPS + PatchGAN loss. For how to call the SD VAE in Diffusers (`latent_dist`, `scaling_factor`), see [the Stable Diffusion post, Section 4.2](/deep-learning/en/stable-diffusion/#42-scaling-factor).

> **Pitfalls (autoencoder)**
>
> 1. **L1/L2 alone gives blurry results.** A pixel-wise loss averages the uncertain details; the perceptual and adversarial losses are what make the reconstruction sharp. The price is more troublesome training (the GAN must be switched on later and needs an adaptive weight).
> 2. **Do not set the KL weight as in a textbook VAE.** With a weight of 1 the latent is forcibly pulled toward a standard normal, a lot of information is squeezed out and the reconstruction gets visibly worse; the LDM needs only a very weak constraint.
> 3. **In a VQ model, diffusion uses the latent before quantization.** Quantization is the first step of the decoder; do not quantize the diffusion training data beforehand.
> 4. **Clamp the log-variance.** `exp(logvar)` overflows easily, especially early in training.

## 6. How to choose the downsampling factor f

The larger $$f$$ is, the smaller the latent and the cheaper the diffusion; but the more aggressive the compression, the more information the autoencoder loses, and the lower the ceiling on generation quality. On class-conditional ImageNet, with the same number of parameters and training steps, the paper compared $$f \in \{1, 2, 4, 8, 16, 32\}$$ ($$f = 1$$ is pixel-space diffusion) [[1]](#ref-1):

- **$$f = 1, 2$$ train slowly**: most of the perceptual compression is still left to the diffusion model, and compute is spent on pixel-level details.
- **$$f = 32$$ stalls in quality**: stage 1 compresses too aggressively, the details are lost inside the autoencoder, and no diffusion model can recover them.
- **$$f = 4 \sim 16$$ gives the best balance between efficiency and quality**; after 2 million training steps, the FID (see [the evaluation metrics post, Section 5](/deep-learning/en/metrics/#5-fid)) of $$f = 8$$ is 38 lower than that of pixel space ($$f = 1$$).
- Conclusion: **$$f = 4$$ and $$f = 8$$** are the best choices. SD chose $$f = 8$$ with 4 channels.

The number of latent channels $$c$$ should be chosen together with $$f$$: the larger $$f$$ is, the more information each position has to carry, so more channels are needed (in the paper, $$f = 4$$ goes with 3 channels, $$f = 8$$ with 4 channels, $$f = 16$$ with 8 or 16 channels, and so on).

The small experiment in [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist) shows the same trend. We use the same autoencoder structure ([Section 5.3](#53-a-minimal-kl-autoencoder)), change only the number of downsampling steps, and train each for 2000 steps on FashionMNIST (padded to $$32 \times 32$$):

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/latent-diffusion/recon_by_f.png" alt="Autoencoder reconstructions at different downsampling factors">
  <figcaption>The first row is the original; the three rows below are the reconstructions for f = 2, 4 and 8 (the latent shape is in parentheses).</figcaption>
</figure>

| $$f$$ | Latent shape | Elements (original: 1024) | Test-set PSNR |
|---|---|---|---|
| 2 | $$4 \times 16 \times 16$$ | 1024 (no compression) | 37.6 dB |
| 4 | $$4 \times 8 \times 8$$ | 256 (4 times compression) | 26.0 dB |
| 8 | $$4 \times 4 \times 4$$ | 64 (16 times compression) | 22.1 dB |

$$f = 2$$ is nearly lossless, but the latent has as many elements as the original image, so no compute is saved. At $$f = 8$$ the "Lee" lettering and the grid texture are gone, and these details **cannot be generated no matter how good the diffusion model is**. $$f = 4$$ loses the finest textures (only the L1 loss is used here, so it is blurry) but keeps the shapes and most of the shading, and [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist) uses it.

#### A minimal example: compression and the scaling factor

Most of the information in natural images sits at low frequencies. Below we use average pooling as the "encoder" and bilinear upsampling as the "decoder" to show that compression with $$f = 4$$ loses very little information, and we compute the latent scaling factor ([Section 7.2](#72-the-latent-scaling-factor)):

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
# "Image": low-frequency content (8x8 random map upsampled to 32x32)
# plus very weak high-frequency detail
content = F.interpolate(torch.randn(256, 1, 8, 8), size=32, mode="bilinear",
                        align_corners=False)
x = content + 0.05 * torch.randn(256, 1, 32, 32)

def encode(x, f=4):                     # simplest "encoder": f x f average pooling
    return F.avg_pool2d(x, f)

# simplest "decoder": bilinear upsampling back to the original size
def decode(z, f=4):
    return F.interpolate(z, scale_factor=f, mode="bilinear", align_corners=False)

z = encode(x)
rel_err = ((decode(z) - x) ** 2).mean() / (x ** 2).mean()
# 1024 -> 64: 16 times fewer elements to process per step
print(x[0].numel(), z[0].numel())
# about 0.13: what is lost is mostly high-frequency detail and interpolation error
print(round(rel_err.item(), 3))
# latent scaling factor: the diffusion model sees a unit-variance latent
s = 1 / z.std()
print(round(s.item(), 2), round((s * z).std().item(), 2))
```

A real LDM replaces the pooling and interpolation here with a trained autoencoder ([Section 5](#5-stage-1-the-autoencoder-for-perceptual-compression)): it learns to keep edges and textures, and then a perceptual loss and an adversarial loss put the details back, so that with the same $$f = 8$$ the reconstruction is nearly lossless perceptually.

## 7. Stage 2: diffusion in the latent space

### 7.1 The formulas change by one letter

The training objective of DDPM ([the DDPM post](/deep-learning/en/ddpm-from-scratch/)) is

$$
\mathcal{L}_{\text{DM}} = \mathbb{E}_{x, \epsilon \sim \mathcal{N}(0, I), t}\Big[ \big\| \epsilon - \epsilon_\theta(x_t, t) \big\|_2^2 \Big]
$$

The LDM replaces $$x$$ with the encoded $$z$$ and changes nothing else:

$$
\mathcal{L}_{\text{LDM}} = \mathbb{E}_{\mathcal{E}(x), \epsilon \sim \mathcal{N}(0, I), t}\Big[ \big\| \epsilon - \epsilon_\theta(z_t, t) \big\|_2^2 \Big],
\qquad z_t = \sqrt{\bar\alpha_t}\, z_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon
$$

With a condition $$y$$ ([Section 8](#8-conditioning-mechanisms-cross-attention-and-concatenation)), $$\epsilon_\theta$$ takes one more input, $$\tau_\theta(y)$$, and $$\tau_\theta$$ is optimized together with $$\epsilon_\theta$$:

$$
\mathcal{L}_{\text{LDM}} = \mathbb{E}_{\mathcal{E}(x), y, \epsilon, t}\Big[ \big\| \epsilon - \epsilon_\theta\big(z_t, t, \tau_\theta(y)\big) \big\|_2^2 \Big]
$$

The noise schedule (see [the DDPM post, Section 4](/deep-learning/en/ddpm-from-scratch/#4-noise-schedule)), time step sampling, CFG (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)) and the DDPM/DDIM samplers (see [the DDIM post, Section 3](/deep-learning/en/ddim/#3-constructing-a-reverse-process-that-can-skip-steps)) are all carried over unchanged. At the code level only four things change:

1. Before training (or during training, without gradients), use the encoder to get $$z_0$$.
2. The input and output channels of the U-Net are the number of latent channels (for example 4), not the 3 of RGB.
3. Sampling produces a latent, which has to go through the decoder once at the end.
4. A scaling factor $$s$$ is applied between the encoder and diffusion ([Section 7.2](#72-the-latent-scaling-factor)).

### 7.2 The latent scaling factor

The forward process of diffusion assumes by default that the data has roughly **unit variance**: only then is $$z_T = \sqrt{\bar\alpha_T} z_0 + \sqrt{1 - \bar\alpha_T}\epsilon$$ close to $$\mathcal{N}(0, I)$$ at $$t = T$$, and only then does the signal-to-noise ratio (see [the DDPM post, Section 11.2](/deep-learning/en/ddpm-from-scratch/#112-signal-to-noise-ratio-snr-and-error-amplification)) of the noise schedule at each time step match its design for pixel space. But with such a small KL weight, the variance of the latent output by the encoder can be arbitrary (about $$5.5^2$$ for the SD VAE).

The paper's recipe (in the appendix, for KL models) is to estimate the standard deviation $$\hat\sigma$$ of the latent on the first batch of training data, and then use

$$
z_0 = s \cdot \mathcal{E}(x),\qquad \tilde x = \mathcal{D}(z_0 / s),\qquad s = 1 / \hat\sigma
$$

This is where the $$s = 0.18215 \approx 1 / 5.49$$ of SD 1.x comes from. The latent of a VQ model is naturally bounded, so this step is generally not needed.

```python
@torch.no_grad()
def estimate_scale_factor(autoencoder, images):
    # Estimate the standard deviation of the latent on a batch of training images; s = 1 / σ̂
    _, mean, _ = autoencoder.encode(images, sample=False)
    return 1.0 / mean.std().item()
```

### 7.3 One training step

```python
def ldm_training_step(unet, autoencoder, optimizer, x0, labels, sched, scale):
    # x0: [B, C, H, W] images; the autoencoder is frozen
    with torch.no_grad():
        z, _, _ = autoencoder.encode(x0)  # sample from q(z|x), [B, 4, H/f, W/f]
        z0 = z * scale                    # z0 = s · E(x)
    t = torch.randint(0, sched["betas"].shape[0], (z0.shape[0],), device=z0.device)
    noise = torch.randn_like(z0)
    a = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)
    b = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
    z_t = a * z0 + b * noise                                  # z_t = √ᾱ z0 + √(1−ᾱ) ε
    # drop 10% of the labels, for CFG
    labels = drop_labels_for_cfg(labels, unet.null_class_id)
    loss = F.mse_loss(unet(z_t, t, labels), noise)            # ‖ε − ε_θ(z_t, t, y)‖²
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()
```

`drop_labels_for_cfg` and the `predict_noise_cfg` below come from [the CFG section of the DDPM post](/deep-learning/en/ddpm-from-scratch/), and the U-Net is the `ClassConditionedTinyUNet` from there, just with `in_channels=4`. In large-scale training the whole dataset is usually encoded in advance into $$(\mu, \log\sigma^2)$$ and stored, and training runs only the part after the fourth line (this is how the experiment in [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist) does it).

### 7.4 Sampling

```python
@torch.no_grad()
def ldm_sample(unet, autoencoder, labels, sched, scale, latent_shape, num_steps=50, w=3.0):
    unet.eval()
    steps = ddim_timesteps(sched["betas"].shape[0], num_steps)        # from the DDIM post
    # z_T ~ N(0, I), in the latent space
    z = torch.randn(labels.shape[0], *latent_shape)
    for i, t_index in enumerate(steps):
        prev = steps[i + 1] if i + 1 < len(steps) else -1
        t = torch.full((z.shape[0],), t_index, dtype=torch.long)
        eps = predict_noise_cfg(unet, z, t, labels, w)                 # CFG
        abar_t = sched["alpha_bars"][t_index]
        abar_s = sched["alpha_bars"][prev] if prev >= 0 else abar_t.new_tensor(1.0)
        z0_hat = (z - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()
        z = abar_s.sqrt() * z0_hat + (1 - abar_s).sqrt() * eps        # one DDIM step, η = 0
    # divide by s before decoding; decode only once
    return autoencoder.decode(z / scale)
```

> **Pitfalls (latent diffusion)**
>
> 1. **Multiply by $$s$$ after encoding and divide by $$s$$ before decoding; neither can be left out.** Neither mistake raises an error: without the multiplication, the scale of the training data does not match the noise; without the division, the decoded colors and contrast are all wrong.
> 2. **$$s$$ is a property of the autoencoder, not a hyperparameter of the diffusion model.** A different autoencoder (for example the SDXL VAE, $$s = 0.13025$$) needs a different $$s$$; all diffusion models trained on the same autoencoder share one $$s$$.
> 3. **The channel count of the U-Net follows the latent.** `in_channels` and the output channels both equal the number of latent channels; the resolution must be divisible by $$2^{\text{number of U-Net downsampling steps}}$$ (this is why [Section 9](#9-experiment-a-tiny-ldm-on-fashionmnist) pads 28×28 to 32×32).
> 4. **Pixel-space tricks such as `clip_x0` do not apply.** Pixels lie in $$[-1, 1]$$, so $$\hat x_0$$ can be clipped; a latent has no such range, so do not clip.

## 8. Conditioning mechanisms: cross-attention and concatenation

### 8.1 Cross-attention: a general interface for conditions

To let the same architecture accept all kinds of conditions (text, class labels, image representations and so on), the LDM uses a **domain-specific encoder** $$\tau_\theta$$ to turn the condition $$y$$ into a sequence of tokens $$\tau_\theta(y) \in \mathbb{R}^{M \times d_\tau}$$, and injects it into the middle layers of the U-Net with cross-attention. Flatten the feature map $$\varphi_i(z_t)$$ of layer $$i$$ into $$hw$$ tokens of $$d_\epsilon^{(i)}$$ dimensions each (the number of channels of that layer), arranged as the rows of a matrix $$\varphi_i(z_t) \in \mathbb{R}^{hw \times d_\epsilon^{(i)}}$$ [[1]](#ref-1):

$$
Q = \varphi_i(z_t)\, W_Q^{(i)},\qquad
K = \tau_\theta(y)\, W_K^{(i)},\qquad
V = \tau_\theta(y)\, W_V^{(i)},\qquad
W_Q^{(i)} \in \mathbb{R}^{d_\epsilon^{(i)} \times d},\ W_K^{(i)}, W_V^{(i)} \in \mathbb{R}^{d_\tau \times d}
$$

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\Big( \frac{Q K^\top}{\sqrt{d_h}} \Big) V
$$

With multiple heads, the $$d$$ dimensions are split into $$h$$ heads of $$d_h = d/h$$ dimensions each; each head computes the formula above, and the results are concatenated and projected back to $$d_\epsilon^{(i)}$$ dimensions. With a single head, $$d_h = d$$. The attention matrix is $$hw \times M$$. The paper writes the projection as a left multiplication $$W_Q^{(i)} \cdot \varphi_i(z_t)$$; here we write it as a right multiplication, as elsewhere on this site, and the two differ only by a transpose.

**The query comes from the image features, and the key and value come from the condition**: every spatial position "looks up" the information it needs among the $$M$$ tokens of the condition. The output has the same shape as $$\varphi_i(z_t)$$ and is added back as a residual (see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)). In actual implementations it is part of a Transformer block (self-attention → cross-attention → feed-forward); for the full code see [the Stable Diffusion post, Section 6.5](/deep-learning/en/stable-diffusion/#65-spatial-cross-attention-injecting-text-into-the-feature-map) and [Sections 6.2–6.4](/deep-learning/en/stable-diffusion/#72-multi-head-attention-self-and-cross-are-the-same-class).

$$\tau_\theta$$ varies with the task:

| Condition | $$\tau_\theta$$ | What the paper / SD does |
|---|---|---|
| Text | Transformer | Paper: BERT tokenizer + a Transformer trained from scratch together with the U-Net; SD: a frozen CLIP ViT-L/14 text encoder |
| Class label | Embedding table | One token |
| Layout (bounding boxes) | Transformer | Each box is encoded as a token |

### 8.2 Concatenation: spatially aligned conditions

If the condition is itself an image that is **pixel-aligned** with the output (a semantic segmentation map, a low-resolution image, an image with masked regions), a simpler and more effective approach is to resize it to the latent resolution and **concatenate it to $$z_t$$ along the channel dimension**; the number of input channels of the U-Net increases accordingly:

$$
\hat\epsilon = \epsilon_\theta\big( [\, z_t,\ c\, ],\ t \big),\qquad c \in \mathbb{R}^{c' \times h \times w}
$$

```python
class ConcatConditionedUNet(nn.Module):
    """Concatenate a spatially aligned condition to z_t;
    U-Net input channels = latent channels + condition channels"""
    def __init__(self, unet_cls, latent_ch=4, cond_ch=1, **kw):
        super().__init__()
        self.unet = unet_cls(in_channels=latent_ch + cond_ch, **kw)
        # The output still predicts only the latent's noise:
        # replace the last layer with one that has latent_ch output channels
        self.unet.output = nn.Conv2d(self.unet.output.in_channels, latent_ch, 3, padding=1)

    def forward(self, z_t, t, cond):
        # align to the latent resolution
        cond = F.interpolate(cond, size=z_t.shape[-2:], mode="nearest")
        return self.unet(torch.cat([z_t, cond], dim=1), t)
```

Tasks in the paper that use concatenation:

| Task | Concatenated condition | Notes |
|---|---|---|
| Super-resolution (4×) | Low-resolution image | With $$f = 4$$ the latent is as large as the low-resolution image, so they are concatenated directly |
| Inpainting | Latent of the masked image + the mask | The inpainting version of SD follows this: 4 ($$z_t$$) + 4 (latent of the masked image) + 1 (mask) = 9 input channels |
| Semantic synthesis | Semantic segmentation map | Trained at $$256^2$$; at inference a larger segmentation map can be used directly to generate $$512^2$$ to $$1024^2$$ images convolutionally |

The last row shows a property of the LDM: the U-Net is fully convolutional, so a spatially aligned condition can have any size, and sampling can therefore take place on a canvas larger than the training resolution.

> **Pitfalls (conditioning)**
>
> 1. **In cross-attention, Q comes from the image and K/V from the condition; the other way around is wrong.** The output must have the same shape as the image features to be added back, so the query has to come from the image.
> 2. **With concatenation, change only the input channels, not the output channels.** The network still predicts only the noise of the latent; the condition channels get no noise.
> 3. **A concatenated condition must first be aligned to the latent resolution.** If the condition is a $$512^2$$ image and the latent is $$64^2$$, it must be downsampled first (or encoded into the latent space, as in inpainting).
> 4. **The "switch" is not a hard either-or rule.** One model can use both: for example, SD inpainting uses concatenation for the masked-image information and cross-attention for the text.

## 9. Experiment: a Tiny LDM on FashionMNIST

We train a complete small LDM in two stages, and then train a control group in pixel space with **the same U-Net architecture and the same number of steps**:

- Data: FashionMNIST, padded to $$32 \times 32$$ (so that the resolution is divisible by the downsampling factor), range $$[-1, 1]$$.
- Stage 1: the `TinyAutoencoderKL` of [Section 5.3](#53-a-minimal-kl-autoencoder), $$f = 4$$, 4 channels, L1 + $$10^{-6}$$ KL, Adam $$2 \times 10^{-4}$$, 2000 steps.
- Stage 2: the `ClassConditionedTinyUNet` of the DDPM post (base channels 64, about 780 thousand parameters), $$T = 300$$, AdamW (see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw)) $$2 \times 10^{-4}$$, batch 64, 3000 steps, 10% label dropout.
- Sampling: DDIM with 50 steps, CFG $$w = 3$$, 8 images per class, fixed initial noise.
- Control group: exactly the same U-Net and hyperparameters, only with `in_channels=1`, trained directly on $$32 \times 32$$ pixels.

All timings were measured on a 4-core CPU.

### 9.1 What the latent looks like

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/latent-diffusion/latent_channels.png" alt="The 4 channels of the autoencoder latent">
  <figcaption>On the left is the input image; on the right are the 4 channels of the encoder mean μ (8×8, red positive and blue negative).</figcaption>
</figure>

The latent is not some abstract semantic vector: each channel is an $$8 \times 8$$ "feature map" in which you can directly see the outline of a shoe, a top or a pair of trousers. This is the "2D latent that keeps the spatial structure" described in [Section 3.3](#33-why-a-2d-latent-rather-than-a-sequence-of-tokens), which is why the denoising network can still be a convolutional U-Net.

The standard deviation of the latent over the whole training set is 0.70, so the scaling factor is $$s = 1/0.70 \approx 1.43$$. Here the scale of the latent is small to begin with; the SD VAE has 5.5, so forgetting to multiply by $$s$$ there is an error of a whole order of magnitude.

### 9.2 Latent space vs. pixel space

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/latent-diffusion/pixel_vs_latent_samples.png" alt="Samples from pixel-space and latent-space diffusion">
  <figcaption>The same U-Net, trained for the same 3000 steps. One class per row (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot).</figcaption>
</figure>

| | Pixel space | Latent space |
|---|---|---|
| U-Net input | $$1 \times 32 \times 32$$ | $$4 \times 8 \times 8$$ |
| Time per training step | 0.42 s | **0.031 s (about 13 times faster)** |
| Total training time for 3000 steps | about 21 minutes | **about 1.6 minutes** |
| Generating 80 images (DDIM 50 steps + CFG) | 13.0 s | **1.1 s**, plus 0.16 s for decoding |

- **Speed**: the number of spatial positions the U-Net processes goes from 1024 to 64, and the same network is 13 times faster per step. The decoder runs only once at the end, so its cost is negligible.
- **Quality**: with the same 3000 steps, the latent version already produces clearly recognizable garments, trousers and shoes; the pixel version is still a pile of high-frequency stripes and speckles and is clearly undertrained. This is what [Section 3.2](#32-perceptual-compression-and-semantic-compression) means by "the autoencoder has already done the perceptual compression": in the latent space the diffusion model only needs to learn "which class and what shape", whereas the pixel version has to learn shapes and the texture of every pixel at the same time.
- **Cost**: the results of the latent version are smoother and have less texture detail, because the autoencoder (trained with L1 only) cannot reconstruct fine textures in the first place (see the $$f = 4$$ row in [Section 6](#6-how-to-choose-the-downsampling-factor-f)). This is exactly the "the autoencoder is the upper bound on quality" of [Section 11.1](#111-the-cost-the-autoencoder-is-the-upper-bound-on-quality); adding LPIPS and the adversarial loss would improve it a lot.

Note that the training losses of the two versions (about 0.19 at the end for the latent version and about 0.07 for the pixel version) **cannot be compared directly**: they are noise prediction errors in different spaces, and a pixel image has large areas of pure black background where the noise is easy to predict, so its value is lower. To compare, look at the generated results.

### 9.3 The decoder does not "generate" by itself

<figure class="ddpm-fig">
  <img src="/deep-learning/assets/latent-diffusion/decode_noise_vs_sample.png" alt="Decoding Gaussian noise directly vs. decoding a latent generated by diffusion">
  <figcaption>Top: random latents from N(0, I) fed directly to the decoder. Bottom: the diffusion model starts from noise with the same distribution, denoises it, and then the result is decoded.</figcaption>
</figure>

Decoding Gaussian noise directly gives only a meaningless blob of texture. The KL weight is only $$10^{-6}$$, the distribution of real latents is far from a standard normal, and the decoder only "knows" real latents. Turning noise into "something that looks like a real latent" is the job of the diffusion model; this is an intuitive version of Pitfall 2 in [Section 4.2](#42-two-stage-training-and-inference).

> **Pitfalls (experiment)**
>
> 1. **Align the resolutions first.** Downsampling 28×28 twice gives 7×7, and the U-Net's own downsampling is then no longer divisible; so we first pad to 32×32 and then encode. The Tiny U-Net here requires the side of the latent to be divisible by its downsampling factor, so the side of the image must be an integer multiple of "the autoencoder's downsampling factor × the U-Net's downsampling factor". The SD U-Net in Diffusers aligns the upsampled features to the size of the skip connections, and the official pipeline only requires the image side to be a multiple of 8 (see [the Stable Diffusion post, Section 6.7](/deep-learning/en/stable-diffusion/#67-assembling-the-full-u-net)).
> 2. **Cache the latents; do not re-encode at every step.** Here the $$(\mu, \log\sigma^2)$$ of all 60 thousand images are computed and stored in advance, and training only does one reparameterized sample; otherwise every step would also run the encoder, and a big part of the speed advantage of the latent version would be eaten up.
> 3. **Control the variables in the control group.** The same U-Net, the same number of steps and the same sampling settings, with only the input space changed; otherwise the differences in speed and quality prove nothing.

## 10. Results in the paper, from LDM to Stable Diffusion

### 10.1 Results in the paper

- **Unconditional generation**: on CelebA-HQ $$256^2$$, LDM-4 reaches an FID of 5.11, one of the best results at the time. [[1]](#ref-1)
- **Class-conditional ImageNet**: LDM-4 with classifier-free guidance (LDM-4-G) reaches an FID of 3.60, comparable to the strongest pixel-space diffusion model at the time (ADM) but with far fewer parameters and far less training compute.
- **Text-to-image**: a KL-f8 model with 1.45 billion parameters ($$\tau_\theta$$ is a Transformer trained from scratch) was trained on LAION-400M; with classifier-free guidance, it has an FID on MS-COCO comparable to that of much larger contemporary models (such as GLIDE and Make-A-Scene).
- **Super-resolution, inpainting, semantic synthesis**: all use concatenated conditions, and the same framework covers a variety of image-to-image tasks.
- **Sampling efficiency**: the paper compared the FID and throughput of models with different $$f$$ under 10 to 200 DDIM steps, and models with $$f = 4 \sim 8$$ have clearly better quality for the same sampling time.

### 10.2 What Stable Diffusion changed

Stable Diffusion 1.x is the scaled-up version of the text-to-image LDM built by the paper's authors together with Stability AI and Runway, and the architecture is almost unchanged:

| | Text-to-image LDM in the paper | Stable Diffusion 1.x |
|---|---|---|
| Autoencoder | KL-f8 | KL-f8, 4 channels, $$s = 0.18215$$ |
| Text encoder $$\tau_\theta$$ | BERT tokenizer + Transformer, trained together with the U-Net | **Frozen** CLIP ViT-L/14 text encoder, output `[77, 768]` |
| U-Net | About 1.45 billion parameters (including $$\tau_\theta$$) | About 860 million parameters |
| Training data | LAION-400M | A high-quality subset of LAION-5B |
| Resolution | $$256^2$$ | $$512^2$$ (latent $$64^2$$) |
| Sampling | DDIM + CFG | Same, and later a variety of faster schedulers |

The most important change is **swapping in the frozen CLIP text encoder** (see [the ViT and CLIP post, Section 4](/deep-learning/en/vit-clip/#4-clip)): it has already learned to map words to visual semantics from a huge number of image-text pairs, which is much better than training a Transformer from scratch, and it also saves the cost of training the text encoder. For a layer-by-layer implementation of each module, see [the Stable Diffusion post](/deep-learning/en/stable-diffusion/); for adding spatial control on top of a frozen SD, see [the ControlNet post](/deep-learning/controlnet/).

## 11. Costs and further developments

### 11.1 The cost: the autoencoder is the upper bound on quality

The whole LDM pipeline is $$x \to z \to \tilde x$$. Even if the diffusion model generates a perfect "real latent", the decoded image can be at best as good as the autoencoder's reconstruction:

- Details such as very small text, distant faces and fingers are easily lost under $$f = 8$$ compression.
- High-frequency textures get softer, local colors shift, and there are artifacts specific to the autoencoder.

In short: **pixel-space diffusion models every pixel directly but is expensive; latent diffusion gives up a little reconstruction fidelity in exchange for much greater efficiency and scalability.**

### 11.2 Later developments

- **Better autoencoders**: SDXL retrained the VAE; SD 3 and FLUX increased the latent channels from 4 to 16, which markedly improved the reconstruction of text and details.
- **Replacing the U-Net**: DiT (see [the DiT post, Section 3](/deep-learning/en/dit/#3-overall-structure-and-forward-pass)) and its successors (SD 3, FLUX, Sora-style video models) denoise with a Transformer in the same kind of latent space; the "compress first, then diffuse" framework is unchanged.
- **Video**: a spatiotemporal autoencoder compresses video in time and space together, and diffusion then runs in a 3D latent.
- **Back to pixel space**: some work uses better network architectures and training tricks to run high-resolution diffusion directly in pixel space, to avoid the bottleneck of the autoencoder.

## 12. Summary

| Stage | What it does | Key details |
|---|---|---|
| 1. Train the autoencoder | $$x \to z = \mathcal E(x) \to \tilde x = \mathcal D(z)$$, perceptual compression only | L1 + LPIPS + PatchGAN, a very weak KL (about $$10^{-6}$$) or VQ regularization; $$f = 4$$ or 8 |
| 2. Compute the scaling factor | $$s = 1 / \hat\sigma(z)$$ | 0.18215 for SD 1.x; forgetting to multiply breaks the noise schedule |
| 3. Train the diffusion model | Freeze $$\mathcal E$$ and run standard DDPM on $$z_0 = s\,\mathcal E(x)$$ | The formulas are unchanged; just replace $$x_t$$ with $$z_t$$ |
| 4. Add conditions | Text and class labels use $$\tau_\theta$$ + cross-attention; segmentation maps and low-resolution images use concatenation | Randomly drop the condition during training, for CFG |
| 5. Generate | Sample in the latent space with DDIM or similar, and finally $$\tilde x = \mathcal D(z_0 / s)$$ | The decoder runs only once |

| | Pixel-space diffusion | Latent diffusion |
|---|---|---|
| Data processed per step | All pixels | Compressed by a factor of $$f^2$$ (times the channel ratio) |
| Quality ceiling | Limited only by the diffusion model | Limited by the autoencoder's reconstruction (small text, faces, hands) |
| Experiment in this post (3000 steps) | 0.42 s per step, samples are still speckle | 0.031 s per step, samples are already clearly recognizable |

## 13. Self-check

1. Which DDPM formulas does the LDM change? What does it really change?
2. What are perceptual compression and semantic compression? Why does the LDM assign them to two different models?
3. Why is the latent of the LDM a 2D feature map rather than a vector or a sequence of 1D tokens? What does this mean for the downsampling factor?
4. Why does the autoencoder's training objective include LPIPS and PatchGAN instead of using L1 alone?
5. Why is the weight of the KL regularizer only about $$10^{-6}$$? What would happen if it were 1, as in an ordinary VAE?
6. What goes wrong when $$f$$ is too small, and when it is too large?
7. What does the latent scaling factor $$s$$ do? What happens if you forget to multiply by $$s$$ for the VAE of SD 1.x?
8. In the example in the Background, how many times larger is the attention map for self-attention on a $$64 \times 64$$ latent compared with $$512 \times 512$$ pixels?
9. How are a text condition and a segmentation-map condition each fed into the U-Net? Why do they differ?
10. In Section 9.3, why does feeding Gaussian noise directly into the decoder not give a sensible image?
11. Why is the autoencoder said to be the upper bound on the LDM's quality? How have later models mitigated this?

<details markdown="1">
<summary>Answers</summary>

1. None of them: the noising, the training objective and the samplers are all the same as in DDPM; only the diffusion variable changes from the pixels $$x_t$$ to the latent $$z_t$$. What really changes is "the space in which we diffuse", plus an additional pretrained and frozen autoencoder.
2. Perceptual compression removes the high-frequency details that the eye cannot perceive; it accounts for most of the bits but hardly involves semantics. Semantic compression is about learning objects, composition and concepts. The former is done once and for all by the autoencoder and the latter is left to the diffusion model, so the diffusion model does not have to pay compute for high-frequency details at every step.
3. A 2D feature map keeps the spatial structure, so the inductive biases of convolution and attention still apply, and the decoder only needs to restore details "locally"; so only a gentle compression ($$f = 4$$ or 8) is needed, and the reconstruction is nearly lossless. Compressing into 1D tokens needs stronger compression and a more complex prior.
4. With L1 / L2 alone, the model averages the uncertain details and the reconstruction is blurry. LPIPS compares deep features and penalizes perceptual differences; the PatchGAN discriminator penalizes "unrealistic" local textures. Together they make the decoder produce sharp details.
5. The goal here is a nearly lossless compressor, not sampling from a prior (sampling is the diffusion model's job). The KL only prevents the scale and variance of the latent from getting out of control. With a weight of 1, the KL pushes the latent toward the prior, carries less information, blurs the reconstruction, and lowers the quality ceiling of the diffusion model along with it.
6. Too small $$f$$ (1, 2): the latent is almost as large as the pixels, little compute is saved, and training is slow. Too large $$f$$ (16, 32): the compression is excessive, the reconstruction loses details, and no diffusion model can recover them.
7. It brings the latent close to unit variance, consistent with the data scale assumed by the noise schedule. The latent of the SD VAE has a standard deviation of about 5.5; without multiplying by $$s$$, the data is still far from pure noise at the last noising step, the signal-to-noise ratio is completely off, and both training and sampling go wrong.
8. On the latent there are 4096 tokens, so the attention map is $$4096^2$$; on pixels there are 262,144 tokens, so the attention map is $$262{,}144^2$$. The ratio is $$64^2 = 4096$$ times.
9. Conditions without spatial structure, such as text and class labels: first encode them with $$\tau_\theta$$ into a sequence of vectors, and then inject them into every layer through cross-attention. Conditions aligned with the image space, such as segmentation maps, low-resolution images and inpainting masks: downsample them directly to the latent size and concatenate them with $$z_t$$ along the channel dimension.
10. The autoencoder's KL regularization is extremely weak, so the distribution of the latent is not $$\mathcal N(0, I)$$, and the decoder has only seen latents encoded from real images. Random noise falls in a region it has never seen, and the decoded result is meaningless; a diffusion model is needed to turn the noise into a latent that "looks like a real one".
11. The generated image can be at best as good as the autoencoder's reconstruction: details such as small text, distant faces and fingers that are lost in compression cannot be recovered by the diffusion model. Later models retrained better VAEs and increased the latent channels from 4 to 16 (SD 3, FLUX).

</details>

## 14. Key takeaways

- The LDM does not change any DDPM formula; it only replaces the diffusion variable $$x_t$$ with $$z_t$$.
- Two stages: first train an autoencoder that does only **perceptual compression** (L1 + LPIPS + PatchGAN + a very weak KL or VQ regularization) and freeze it; then train the diffusion model in its latent space to learn the **semantics**.
- The latent is a 2D feature map that keeps the spatial structure, so only a gentle compression is needed; $$f = 4$$ or 8 is best: too small and training is slow, too large and quality cannot get up.
- After encoding, multiply by the scaling factor $$s = 1/\hat\sigma$$ so that the latent has roughly unit variance; divide it back before decoding.
- Two ways to attach conditions: $$\tau_\theta$$ + cross-attention (text, class labels), or concatenation directly to the input (segmentation maps, low-resolution images, inpainting).
- Training needs the encoder (or cached latents); text-to-image inference needs only the decoder, and runs it only once.
- The cost is the autoencoder's reconstruction ceiling: fine text, faces and hands are the old problems of latent diffusion.
- **Pitfalls**: multiply by $$s$$ after encoding and divide by $$s$$ before decoding; do not set the KL weight to 1 as in a textbook VAE; diffusion in a VQ model uses the latent before quantization; in cross-attention Q comes from the image and K/V from the condition; a concatenated condition changes only the input channels, not the output channels.

