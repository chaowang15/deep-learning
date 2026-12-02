---
date: 2026-11-26 17:35:00 -0800
tags: [Diffusion, DDPM]
keywords: >-
  DDPM from scratch, PyTorch, noise schedule, forward process, sinusoidal timestep embedding, U-Net, training, sampling, DDIM, classifier-free guidance, v-prediction, SNR.
summary: >-
  A complete DDPM in PyTorch, from scratch: data normalization, noise schedule, forward noising, timestep encoding and a Tiny U-Net, training, sampling, DDIM, classifier-free guidance, and the ε / x0 / v prediction targets. Each part gives formulas, matching code with tensor shapes, and pitfalls, with real FashionMNIST results.
layout: note
lang: en
title: "DDPM from scratch: from equations to code"
description: "A complete DDPM implementation from scratch in PyTorch, formula by formula: schedule, forward process, U-Net, training, sampling, DDIM, CFG, and prediction targets."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;fill:#475467}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# DDPM from scratch: from equations to code

This post starts from the formulas and builds, step by step, a DDPM that can be trained and can generate images. Each part follows the same order:

1. what it is, why it is needed, and the formulas;
2. the code, with variable names that match the formula symbols one to one;
3. pitfalls: places where the formula is right but the implementation easily goes wrong.

For the complete theoretical derivation (the ELBO and so on) see [the diffusion models post](/deep-learning/en/diffusion-study/); this post derives only what the implementation needs.

## References

The formulas and algorithms in this post mainly follow the original DDPM paper [1]; for an intuitive picture, Lilian Weng's blog [2] is recommended. The text marks specific sources with [n].

- <a id="ref-1"></a>**[1] Main paper**: Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. [arxiv.org/abs/2006.11239](https://arxiv.org/abs/2006.11239). The forward noising, the noise-prediction training objective and the sampling formula all come from this paper; the official code (TensorFlow) is at [hojonathanho/diffusion](https://github.com/hojonathanho/diffusion).
- <a id="ref-2"></a>**[2] A very clear blog post (best to read first)**: Lilian Weng. *What are Diffusion Models?* [lilianweng.github.io/posts/2021-07-11-diffusion-models/](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/). The complete derivation from the forward process to the training objective; read it first when the details of a formula are unclear.
- <a id="ref-3"></a>**[3] CFG**: Ho, Salimans. *Classifier-Free Diffusion Guidance*. 2022. [arxiv.org/abs/2207.12598](https://arxiv.org/abs/2207.12598). Dropping the label during training and extrapolating between two predictions during sampling, in [Section 10](#10-conditional-generation-and-classifier-free-guidance).
- <a id="ref-4"></a>**[4] v-prediction**: Salimans, Ho. *Progressive Distillation for Fast Sampling of Diffusion Models*. ICLR 2022. [arxiv.org/abs/2202.00512](https://arxiv.org/abs/2202.00512). The v parameterization of [Section 11](#11-what-the-network-should-predict-ε-x-or-v) comes from this paper.
- <a id="ref-5"></a>**[5] The most complete derivation tutorial**: Calvin Luo. *Understanding Diffusion Models: A Unified Perspective*. 2022. [arxiv.org/abs/2208.11970](https://arxiv.org/abs/2208.11970). It goes from VAEs to diffusion models and writes out every step of the ELBO; read it if you want to work through the theory, or see [the diffusion models post](/deep-learning/en/diffusion-study/).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | What problem generative models solve; why one-step generation in VAEs and GANs is hard; splitting generation into many small steps of "remove a little noise" |
| 2 | Notation | $$t$$ in the paper is numbered from 1 and code indices start from 0, off by one; this post uses $$T = 300$$ |
| 3 | Data normalization | Map pixels to $$[-1, 1]$$; keep the channel dimension for grayscale images |
| 4 | Noise schedule | Linear $$\beta_t$$; compute all coefficient tables once before training |
| 5 | Forward noising | Closed form $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$; broadcasting `[B] → [B, 1, 1, 1]` |
| 6 | Noise prediction network | Sinusoidal timestep encoding, residual blocks conditioned on time, Tiny U-Net, optional self-attention |
| 7 | Training | Draw a random $$t$$ for each image; MSE of the predicted noise |
| 8 | Sampling | Mean and variance of one reverse step; the complete training and sampling pipeline; a worked example on one pixel |
| 9 | Few-step DDIM sampling | No retraining; 50 steps give results close to 300-step DDPM |
| 10 | Conditional generation and CFG | Class embedding, dropping labels in training, extrapolating between two predictions in sampling |
| 11 | Prediction targets | Conversions among $$\epsilon$$, $$x_0$$, $$v$$ and error amplification; code checks for the whole post |
| 12–14 | Summary, self-check, key takeaways | |

DDPM has a training line and a sampling line, which share the same noise schedule table and the same network:

| | Start | Direction | What the network does | Sections |
|---|---|---|---|---|
| Training | Real image $$x_0$$ | $$x_0 \to x_t$$ (one-step closed-form noising) | Predicts the noise that was added | 3 data → 4 schedule → 5 forward → 6 network → 7 training |
| Sampling | Pure noise $$x_T$$ | $$x_T \to x_{T-1} \to \cdots \to x_0$$ | At each step predicts and removes part of the noise | 8 DDPM sampling → 9 DDIM → 10 conditional generation and CFG |

All result figures come from real runs of the code in this post on FashionMNIST (28×28 grayscale clothing images).

### Prerequisites

This post assumes you can write a simple network and training loop in PyTorch; for convolutions, residual connections and so on, see [the neural network basics post](/deep-learning/en/nn-basics/). [Section 1](#1-background) mentions [VAEs](/deep-learning/en/generative-models-1-vae/) and [GANs](/deep-learning/en/generative-models-2-gan/), but only uses their conclusions, so you do not need to have read those posts. Beyond that, the post keeps coming back to the following two basics:

**① The Gaussian distribution and "mean + standard deviation × standard noise".** $$\mathcal{N}(\mu, \sigma^2)$$ denotes a Gaussian with mean $$\mu$$ and variance $$\sigma^2$$. Sampling from it has a very common form (called the reparameterization trick in VAEs):

$$
x \sim \mathcal{N}(\mu, \sigma^2) \quad\Longleftrightarrow\quad x = \mu + \sigma\,\epsilon,\qquad \epsilon \sim \mathcal{N}(0, 1)
$$

That is, first draw a standard Gaussian noise $$\epsilon$$, then scale and shift it. All the noising formulas in this post are written in this form, which in code is `mu + sigma * torch.randn_like(x)`. For images, every pixel does this independently, written $$\mathcal{N}(\mu, \sigma^2 I)$$, where $$I$$ is the identity matrix, meaning the pixels are independent with the same variance.

**② Mean squared error (MSE).** $$\lVert y - \hat y \rVert^2$$: subtract the prediction from the target elementwise, square, and average, i.e. `F.mse_loss(pred, target)`. The training objective of DDPM is just one MSE: the MSE between the noise predicted by the network and the true noise that was added ([Section 7](#7-training)).

## 1. Background

This chapter has no code and no derivations. It only explains what problem diffusion models solve and why they go about it this way. Readers who already know the basic idea of diffusion models can skip to [Section 2](#2-notation).

### 1.1 What problem generative models solve

A classification model learns "given an image, output what it is". A **generative model** does the reverse: after seeing a large number of real images, it **draws new images that it has not seen but that look just as real**. In terms of probability, the training set consists of samples drawn from some unknown distribution $$p_{\text{data}}(x)$$, and a generative model has to learn to **sample** from this distribution.

The difficulty is that this distribution is extremely complex: a $$28 \times 28$$ grayscale image is a point in a 784-dimensional space, and "images that look like clothes" occupy only a very small region of that space with a very complicated shape. Writing down its probability density directly is almost impossible.

So instead of writing down the density, we want a machine that produces a new, realistic-looking clothing image every time we press a button. Behind the "button" there is usually a random number: first draw a very simple random input (for example, every component a standard Gaussian), then let a neural network turn it into an image. This turns "learning a complex distribution that cannot be written down" into "learning a function that turns simple random numbers into images". Generative models differ in what this function looks like and how it is trained.

### 1.2 Why one-step generation is hard

The most direct approach is to let one network do this transformation in a single step: random vector in, image out. VAEs and GANs both generate this way; diffusion models do not:

| Method | Idea | Pros | Cons |
|---|---|---|---|
| [VAE](/deep-learning/en/generative-models-1-vae/) | An encoder compresses the image into a simple Gaussian latent, and a decoder reconstructs from the latent | Stable training, clear probabilistic interpretation | Blurry samples |
| [GAN](/deep-learning/en/generative-models-2-gan/) | A generator and a discriminator are trained adversarially | Sharp samples, one-step sampling | Unstable training, prone to mode collapse (draws only a few kinds) |
| **Diffusion model** | Split "one-step generation" into many small steps of "remove a little noise" | Stable training (just an MSE), good quality and diversity | Sampling takes many steps and is slow |

The difficulties of VAEs and GANs both come from the "one step": in a single forward pass, the network must turn a blob of random numbers with no structure at all into an image in which every pixel makes sense, yet training provides no ground truth for "which image this blob should become", so some workaround is needed.

- A [VAE](/deep-learning/en/generative-models-1-vae/) uses an encoder to assign a latent to every training image, then trains the decoder with a per-pixel reconstruction error. Several different details may correspond to nearly the same latent, and the output with the smallest per-pixel error is their average, so the samples come out blurry.
- A [GAN](/deep-learning/en/generative-models-2-gan/) needs no pairing; instead it trains a discriminator to score the generated images. The two networks chase each other, which easily makes training unstable, and the generator may learn only a few kinds of images that fool the discriminator.

The end of [the GAN post](/deep-learning/en/generative-models-2-gan/) has a fuller comparison of VAEs, GANs and diffusion models, so we do not go further here.

### 1.3 The core idea: reversing "adding noise"

Take a drop of ink falling into clear water: it spreads out bit by bit, and in the end the whole glass becomes a uniform light gray. This process is easy, but "recovering the single drop of ink from a glass of uniform gray water" seems impossible.

The key observation of diffusion models is: **if each step diffuses only a little, then "going back one small step" can be learned**. For images:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 200" role="img" aria-label="Markov chain of forward noising and reverse denoising">
  <defs><marker id="bgb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2a6fdb"/></marker>
  <marker id="bgr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d92d20"/></marker></defs>
  <text x="380" y="38" text-anchor="middle" style="fill:#2a6fdb">Forward process q: add a little Gaussian noise at each step (fixed formula, nothing to learn)</text>
  <rect x="30" y="60" width="80" height="70" rx="8" fill="#ffffff" stroke="#475467"/><text x="70" y="90" text-anchor="middle">x<tspan baseline-shift="sub" font-size="10">0</tspan></text><text x="70" y="112" text-anchor="middle" class="sm">clean image</text>
  <rect x="150" y="60" width="80" height="70" rx="8" fill="#eef0f3" stroke="#475467"/><text x="190" y="90" text-anchor="middle">x<tspan baseline-shift="sub" font-size="10">1</tspan></text><text x="190" y="112" text-anchor="middle" class="sm">a little noise</text>
  <rect x="270" y="60" width="80" height="70" rx="8" fill="#dde1e7" stroke="#475467"/><text x="310" y="90" text-anchor="middle">x<tspan baseline-shift="sub" font-size="10">2</tspan></text><text x="310" y="112" text-anchor="middle" class="sm">a bit more</text>
  <text x="410" y="100" text-anchor="middle" style="font-size:20px">…</text>
  <rect x="470" y="60" width="80" height="70" rx="8" fill="#b9c0ca" stroke="#475467"/><text x="510" y="90" text-anchor="middle">x<tspan baseline-shift="sub" font-size="10">T−1</tspan></text><text x="510" y="112" text-anchor="middle" class="sm">mostly noise</text>
  <rect x="620" y="60" width="80" height="70" rx="8" fill="#98a2b3" stroke="#475467"/><text x="660" y="90" text-anchor="middle">x<tspan baseline-shift="sub" font-size="10">T</tspan></text><text x="660" y="112" text-anchor="middle" class="sm" style="fill:#202124">pure noise</text>
  <line x1="110" y1="76" x2="148" y2="76" stroke="#2a6fdb" marker-end="url(#bgb)"/>
  <line x1="230" y1="76" x2="268" y2="76" stroke="#2a6fdb" marker-end="url(#bgb)"/>
  <line x1="350" y1="76" x2="386" y2="76" stroke="#2a6fdb" marker-end="url(#bgb)"/>
  <line x1="434" y1="76" x2="468" y2="76" stroke="#2a6fdb" marker-end="url(#bgb)"/>
  <line x1="550" y1="76" x2="618" y2="76" stroke="#2a6fdb" marker-end="url(#bgb)"/>
  <line x1="148" y1="116" x2="112" y2="116" stroke="#d92d20" marker-end="url(#bgr)"/>
  <line x1="268" y1="116" x2="232" y2="116" stroke="#d92d20" marker-end="url(#bgr)"/>
  <line x1="386" y1="116" x2="352" y2="116" stroke="#d92d20" marker-end="url(#bgr)"/>
  <line x1="468" y1="116" x2="434" y2="116" stroke="#d92d20" marker-end="url(#bgr)"/>
  <line x1="618" y1="116" x2="552" y2="116" stroke="#d92d20" marker-end="url(#bgr)"/>
  <text x="380" y="165" text-anchor="middle" style="fill:#d92d20">Reverse process p<tspan baseline-shift="sub" font-size="10">θ</tspan>: remove a little noise at each step (learned by a neural network)</text>
  <text x="380" y="187" text-anchor="middle" class="sm">Training: make noisy x<tspan baseline-shift="sub" font-size="9">t</tspan> from x₀ and teach the network to find the noise; generation: start from noise x<tspan baseline-shift="sub" font-size="9">T</tspan> and walk left</text>
</svg>
<figcaption>The two directions of a diffusion model. The top row (blue) is the hand-designed noising process, and the bottom row (red) is the denoising process to be learned.</figcaption>
</figure>

- **Forward process** (blue): take a real image and add a little Gaussian noise step by step; after $$T$$ steps it becomes pure noise. This step is completely determined by formulas and has **no parameters to learn**.
- **Reverse process** (red): start from pure noise and remove a little noise step by step to end up with an image. How much to remove and what to remove at each step is decided by a neural network, which is the part to be trained.

After training, generating a new image takes only this: sample a Gaussian noise image $$x_T$$ at random, and let the network remove the noise from it step by step. Since the starting point is random, each run produces a different new image.

Why does splitting generation into many small steps make it easier?

1. **Each small step is a simple task.** After only a little noise is added, an image still looks much like it did before, so "going back one step" is just a light denoising: the network does not have to imagine a whole image from nothing, only to look at a slightly noisy image and judge what the noise in it roughly looks like. In theory, when the noise added at each step is small enough, the distribution of going back one step is also very close to a Gaussian, which is exactly why the process is split into many small steps (see [the diffusion models post, Section 4.1](/deep-learning/en/diffusion-study/#41-approximating-the-reverse-process-with-a-gaussian)).
2. **Training has ground truth.** We add the noise ourselves, so for every training image at every step we know "what was added". Training becomes ordinary supervised learning: show the network a noisy image, ask it to guess the noise that was added, and measure the guess with the mean squared error. No adversary as in a GAN, and no separate encoder to learn as in a VAE.
3. **One network is reused.** Every step does the same thing, "remove a little noise at some noise level"; only the amount of noise differs. So all steps share one network, which only needs to be told "which step this is".

The cost is just as clear: generating one image calls the network $$T$$ times (300 in this post, 1000 in the original DDPM paper), much slower than the single forward pass of a VAE or GAN. DDIM in [Section 9](#9-ddim-few-step-sampling) (see [the DDIM post](/deep-learning/en/ddim/)) exists to cut this number of steps.

### 1.4 What it roughly amounts to

- **A denoiser used over and over.** The trained network is essentially a denoiser that works at any noise level. Generation applies it to a pure-noise image: remove a little noise, treat the result as a slightly cleaner noisy image, remove a little more, and so on, until the image is clean.
- **Gradual refinement from outline to detail.** Like sketching a drawing first and refining it afterwards: most steps of the reverse process only settle the rough outline inside the noise, and the details appear only in the last few dozen steps ([Section 8.3](#83-results) shows how one sample actually changes during the reverse process).
- **A multi-layer VAE whose encoder is fixed and not learned.** If we view noising as "encoding" and denoising as "decoding", a diffusion model is like a VAE with $$T$$ layers of latents, except that the encoder is replaced by the fixed noising formula and every latent layer is as large as the image. Its training objective is indeed simplified from the same evidence lower bound as a VAE's (the ELBO; see [the math foundations post, Section 9.2](/deep-learning/en/math-foundation/#92-the-evidence-lower-bound-elbo)), and reference [[5]](#ref-5) follows exactly this route from VAEs to diffusion models.

### 1.5 What you should know after this chapter

A diffusion model learns to "generate images from random noise". It splits this into $$T$$ small steps of "remove a little noise": the noising direction is a fixed formula with nothing to learn, the denoising direction is learned by a neural network, and what the network does in training is guess the noise that was added.

The following chapters go in implementation order: [Section 2](#2-notation) first aligns formula symbols with code variables; [Sections 3–7](#3-data-normalization) are the training line, namely data normalization, the noise schedule, forward noising, the noise prediction network and training; [Section 8](#8-sampling-the-reverse-process) is sampling, ending with one training step and one sampling step worked out by hand on a single pixel; [Sections 9–11](#9-ddim-few-step-sampling) are three extensions built on top: few-step sampling, conditional generation and the choice of prediction target.

## 2. Notation

First, align the formula symbols with the code variable names; all later formulas and code follow this table.

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$T$$ | Total number of steps (this post uses 300) | `T` | scalar |
| $$t \in \{1, \dots, T\}$$ | Time step | `t` (**0-based index**, equal to $$t-1$$) | `[B]` |
| $$x_0$$ | Clean image | `x0` | `[B, C, H, W]` |
| $$x_t$$ | Noisy image at step $$t$$ | `xt` | `[B, C, H, W]` |
| $$\epsilon$$ | Standard Gaussian noise used for closed-form noising, also the training target | `noise` | `[B, C, H, W]` |
| $$\epsilon_t$$ | The new noise added at step $$t$$ ($$x_{t-1} \to x_t$$) in step-by-step noising; appears only in [Section 5.1](#51-what-it-is-and-why) | none | |
| $$\beta_t$$ | Noising strength at step $$t$$ | `betas[t-1]` | whole table `[T]` |
| $$\alpha_t = 1-\beta_t$$ | Fraction of signal kept at step $$t$$ | `alphas[t-1]` | `[T]` |
| $$\bar\alpha_t = \prod_{i=1}^{t}\alpha_i$$ | Cumulative fraction of signal kept | `alpha_bars[t-1]` | `[T]` |
| $$\bar\alpha_{t-1}$$, with $$\bar\alpha_0 = 1$$ | Cumulative fraction at the previous step | `alpha_bars_prev[t-1]` | `[T]` |
| $$\tilde\beta_t$$ | Variance of the reverse process ([Section 8](#8-sampling-the-reverse-process)) | `posterior_variance[t-1]` | `[T]` |
| $$\epsilon_\theta(x_t, t)$$ | Noise predicted by the network ([Section 6](#6-the-noise-prediction-network)) | `pred_noise` | `[B, C, H, W]` |
| $$s$$ | The target time step DDIM jumps to in [Section 9](#9-ddim-few-step-sampling), $$s < t$$ | `prev_index` (equal to $$s-1$$) | Python int |
| $$a_t,\ s_t$$ | Shorthand for $$\sqrt{\bar\alpha_t}$$ and $$\sqrt{1-\bar\alpha_t}$$ in [Section 11](#11-what-the-network-should-predict-ε-x-or-v); the subscripted $$s_t$$ is the noise coefficient and has nothing to do with the target time step $$s$$ | `a_t`, `s_t` | `[B, 1, 1, 1]` |
| $$w$$ | Guidance strength of CFG; $$w = 1$$ is plain conditional generation ([Section 10.2](#102-classifier-free-guidance-cfg)) | `w` | float |

Here $$B$$ is the batch size, and $$C, H, W$$ are the number of channels and the image size (`1, 28, 28` for 28×28 grayscale, `3, 32, 32` for 32×32 RGB).

**First, note the index convention**: in the paper $$t$$ counts from 1 to $$T$$ and $$x_0$$ is the clean image; in the code all tables are arrays of length $$T$$ with indices starting from 0. So **the `t` in the code is always 1 smaller than the $$t$$ in the paper**: `alpha_bars[0]` is $$\bar\alpha_1$$ and `alpha_bars[T-1]` is $$\bar\alpha_T$$. The clean image $$x_0$$ has no entry in the tables; its "$$\bar\alpha_0 = 1$$" appears only in `alpha_bars_prev`.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" role="img" aria-label="Data flow among data normalization, the noise schedule and forward noising">
  <defs>
    <marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  </defs>
  <rect x="20" y="30" width="190" height="78" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="115" y="56" text-anchor="middle">Data normalization</text>
  <text x="115" y="76" text-anchor="middle" class="sm">pixels [0,1] → [-1,1]</text>
  <text x="115" y="95" text-anchor="middle" class="sm">grayscale keeps channel dim</text>
  <rect x="20" y="200" width="190" height="78" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="115" y="226" text-anchor="middle">Noise schedule</text>
  <text x="115" y="246" text-anchor="middle" class="mono">make_beta_schedule(T)</text>
  <text x="115" y="265" text-anchor="middle" class="sm">coefficient tables per step</text>
  <rect x="250" y="125" width="130" height="50" rx="10" fill="#f8f9fa" stroke="#98a2b3"/>
  <text x="315" y="148" text-anchor="middle">random step t</text>
  <text x="315" y="166" text-anchor="middle" class="sm">one per image</text>
  <rect x="420" y="105" width="170" height="90" rx="10" fill="#fff4ec" stroke="#e0662b"/>
  <text x="505" y="133" text-anchor="middle">Forward noising</text>
  <text x="505" y="153" text-anchor="middle" class="mono">q_sample(x0, t, …)</text>
  <text x="505" y="176" text-anchor="middle" class="sm">mixes x0 and noise</text>
  <rect x="630" y="70" width="110" height="46" rx="10" fill="#fff" stroke="#475467"/>
  <text x="685" y="98" text-anchor="middle">noisy image xt</text>
  <rect x="630" y="185" width="110" height="46" rx="10" fill="#fff" stroke="#475467"/>
  <text x="685" y="213" text-anchor="middle">noise</text>
  <path d="M210,69 C330,69 330,120 418,135" fill="none" stroke="#475467" marker-end="url(#ar)"/>
  <text x="300" y="62" class="mono">x0 [B,C,H,W]</text>
  <path d="M210,239 C330,239 340,190 418,170" fill="none" stroke="#475467" marker-end="url(#ar)"/>
  <text x="228" y="296" class="mono">tables [T]</text>
  <path d="M380,150 L418,150" fill="none" stroke="#475467" marker-end="url(#ar)"/>
  <text x="399" y="195" text-anchor="middle" class="mono">t [B]</text>
  <path d="M590,135 L628,98" fill="none" stroke="#475467" marker-end="url(#ar)"/>
  <path d="M590,170 L628,205" fill="none" stroke="#475467" marker-end="url(#ar)"/>
  <text x="685" y="134" text-anchor="middle" class="mono">[B,C,H,W]</text>
  <text x="685" y="250" text-anchor="middle" class="mono">[B,C,H,W]</text>
  <text x="685" y="300" text-anchor="middle" class="sm">noise is the training target</text>
</svg>
<figcaption>Data flow and tensor shapes among the first three parts during training. The boxes use code variable names; the corresponding formula is below.</figcaption>
</figure>

The "forward noising" step in the figure does the following (derived in detail in [Section 5](#5-forward-noising-the-forward-process)):

$$
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon
$$

The two coefficients $$\sqrt{\bar\alpha_t}$$ and $$\sqrt{1-\bar\alpha_t}$$ come from the coefficient tables computed by the "noise schedule" and are looked up with the time step $$t$$ of each image; the output `xt` is $$x_t$$, and `noise` is $$\epsilon$$, the target the network will predict in training.

## 3. Data normalization

### 3.1 What it is and why

DDPM mixes the image with standard Gaussian noise $$\epsilon \sim \mathcal{N}(0, I)$$ in some proportion. The noise has mean 0 and variance 1, so the image must first be turned into numbers that are **centered at 0 and on a scale similar to the noise**, so that the two are evenly matched when mixed. This is done by mapping the pixels linearly from $$[0, 1]$$ to $$[-1, 1]$$:

$$
x_0 = 2u - 1,\quad u \in [0, 1] \qquad\Longleftrightarrow\qquad u = \frac{x_0 + 1}{2}
$$

The left is the normalization before feeding the model, and the right is the denormalization before plotting.

### 3.2 Code

```python
import torch
from torchvision import transforms


def scale_to_minus_one_one(x):
    # x0 = 2u - 1: [0, 1] → [-1, 1]
    return x * 2.0 - 1.0


def build_transform(image_size):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),          # uint8 0..255 → float u ∈ [0, 1], HWC → CHW
        scale_to_minus_one_one,         # u → x0 ∈ [-1, 1]
    ])


def denormalize(images):
    # u = (x0 + 1) / 2: back to [0, 1] before plotting
    return (images.clamp(-1.0, 1.0) + 1.0) / 2.0
```

Add this transform to torchvision's MNIST / FashionMNIST / CIFAR-10 and hand the dataset to a `DataLoader`; each batch is then `images: [B, C, H, W]` with values in $$[-1, 1]$$.

> **Pitfalls**
>
> 1. **Keep the channel dimension `C=1` for grayscale images too.** A batch of MNIST is `[B, 1, 28, 28]`, not `[B, 28, 28]`. All later code is written for `[B, C, H, W]` so that grayscale and RGB share one code path; the first convolution of the network also needs this `C`. `ToTensor` already outputs `[1, H, W]`; do not `squeeze` it away by hand.
> 2. **Do not write a `lambda` in the transform.** The natural form is `transforms.Lambda(lambda x: x * 2 - 1)`. But on macOS and Windows, `DataLoader(num_workers > 0)` starts worker processes with spawn, which has to pickle the whole transform, and a lambda cannot be pickled, so it fails immediately with `Can't get local object '...<lambda>'`. It does not show up with `num_workers=0`, and crashes as soon as multi-process loading is turned on. Write a plain module-level function instead.
> 3. **`clamp` before denormalizing.** The inputs are all within $$[-1, 1]$$ now, so it looks redundant; but at sampling time the model output may go slightly out of range, and without the clamp, plotting emits a warning or the colors are distorted.

## 4. Noise schedule

### 4.1 What it is and why

The forward process has $$T$$ steps in total, and how much noise each step adds is determined by $$\beta_t$$. DDPM uses the simplest **linear schedule**: $$\beta_t$$ increases linearly from a very small $$\beta_1 = 10^{-4}$$ to $$\beta_T = 0.02$$, adding little at the beginning and more later. [[1]](#ref-1)

From $$\beta_t$$ we can compute all the coefficients used by the later formulas:

$$
\beta_t = \beta_1 + \frac{t-1}{T-1}(\beta_T - \beta_1),\qquad
\alpha_t = 1 - \beta_t,\qquad
\bar\alpha_t = \prod_{i=1}^{t} \alpha_i
$$

- $$\alpha_t$$: the fraction of signal kept after a single step;
- $$\bar\alpha_t$$: the cumulative fraction of signal kept from $$x_0$$ to step $$t$$, which decreases monotonically with $$t$$.

The two quantities needed for reverse sampling in [Section 8](#8-sampling-the-reverse-process) are also computed here once. The mean and variance of one reverse step are:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\Big),\qquad
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t,\qquad \bar\alpha_0 = 1
$$

They do not depend on the data, so the whole table is computed once before training and then only looked up.

### 4.2 Code

```python
def make_beta_schedule(T, beta_start=1e-4, beta_end=0.02, device="cpu"):
    # Index convention: code index i = 0..T-1 corresponds to paper t = i + 1

    # β_t: linear from β_1 to β_T
    betas = torch.linspace(beta_start, beta_end, T, device=device)
    # α_t = 1 - β_t
    alphas = 1.0 - betas
    # ᾱ_t = α_1 · α_2 · … · α_t (cumprod includes the current term)
    alpha_bars = torch.cumprod(alphas, dim=0)

    # The two coefficients for forward noising: x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε
    sqrt_alpha_bars = torch.sqrt(alpha_bars)
    sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - alpha_bars)

    # For reverse sampling: μ = 1/√α_t · (x_t - β_t / √(1-ᾱ_t) · ε_θ)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

    # ᾱ_{t-1}: prepend ᾱ_0 = 1
    alpha_bars_prev = torch.cat([torch.ones(1, device=device), alpha_bars[:-1]])
    # β̃_t = (1 - ᾱ_{t-1}) / (1 - ᾱ_t) · β_t
    posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)

    # Every entry is a 1-D tensor of shape [T]
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "alpha_bars_prev": alpha_bars_prev,
        "sqrt_alpha_bars": sqrt_alpha_bars,
        "sqrt_one_minus_alpha_bars": sqrt_one_minus_alpha_bars,
        "sqrt_recip_alphas": sqrt_recip_alphas,
        "posterior_variance": posterior_variance,
    }
```

Values at several time steps for $$T = 300$$ (the column headers are the paper's $$t$$; the code index is $$t-1$$):

| | $$t=1$$ | $$t=25$$ | $$t=50$$ | $$t=100$$ | $$t=200$$ | $$t=300$$ |
|---|---|---|---|---|---|---|
| $$\beta_t$$ | 0.0001 | 0.0017 | 0.0034 | 0.0067 | 0.0133 | 0.0200 |
| $$\bar\alpha_t$$ | 0.9999 | 0.978 | 0.917 | 0.712 | 0.259 | 0.048 |
| $$\sqrt{\bar\alpha_t}$$ (coefficient of $$x_0$$) | 1.000 | 0.989 | 0.958 | 0.844 | 0.509 | 0.219 |
| $$\sqrt{1-\bar\alpha_t}$$ (coefficient of $$\epsilon$$) | 0.010 | 0.149 | 0.288 | 0.537 | 0.861 | 0.976 |
| $$\tilde\beta_t$$ | 0 | 0.0016 | 0.0032 | 0.0066 | 0.0133 | 0.0200 |

![Noise schedule curves](/deep-learning/assets/ddpm-from-scratch/schedule.png)

The right panel is the most important intuition for the forward process: as $$t$$ grows, the weight $$\sqrt{\bar\alpha_t}$$ of the image decreases and the weight $$\sqrt{1-\bar\alpha_t}$$ of the noise increases, and the two curves cross near $$t \approx 140$$.

> **Pitfalls**
>
> 1. **Off by one in the index.** See [Section 2](#2-notation). When writing the sampling loop, write `for i in reversed(range(T))` in the code, so that `i` goes from `T-1` down to `0`; writing `range(T, 0, -1)` goes out of range at `i = T`.
> 2. **`cumprod` includes the current term.** `alpha_bars[i]` $$= \alpha_1 \cdots \alpha_{i+1}$$ (in the code, `alphas[0] * … * alphas[i]`), not up to `alphas[i-1]`. When deriving by hand it is easy to multiply one term too few and end up one step off from the code.
> 3. **`alpha_bars_prev` needs a 1 prepended.** At $$t=1$$ the "previous step" is the clean image $$x_0$$, and the fraction of signal kept is 1. Note that `torch.cat` accepts only tensors, so write `torch.ones(1, device=device)` rather than Python's `1.0`, and keep it on the same device as `alpha_bars`, otherwise it raises an error.
> 4. **$$\tilde\beta_1 = 0$$ is intentional.** Since $$\bar\alpha_0 = 1$$, the numerator is 0: the last sampling step takes only the mean and adds no noise. The side effect is that if you later need $$\log \tilde\beta_t$$ (for example in the improved DDPM that learns the variance), you get `log(0) = -inf`; the usual fix is to replace the first entry with $$\tilde\beta_2$$ before taking the log.
> 5. **Compute the whole table only once.** Do not call `make_beta_schedule` again in every batch; compute it before training starts and look it up as a constant.

## 5. Forward noising (the forward process)

### 5.1 What it is and why

The forward process is a fixed Markov chain (see [the math foundations post, Section 3.5](/deep-learning/en/math-foundation/#35-markov-chains)), where each step adds a little Gaussian noise on top of the previous step [[1]](#ref-1)[[2]](#ref-2):

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\ \sqrt{\alpha_t}\,x_{t-1},\ \beta_t I\big)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t
$$

**First, a fact to recall: adding two independent Gaussians adds their variances.** If $$a \sim \mathcal{N}(0, \sigma_1^2)$$ and $$b \sim \mathcal{N}(0, \sigma_2^2)$$ are independent, then $$a + b \sim \mathcal{N}(0, \sigma_1^2 + \sigma_2^2)$$. This is what lets us merge "adding noise $$t$$ times" into "adding noise once" below. A few lines of code verify it:

```python
import torch

a = 0.6 * torch.randn(1_000_000)          # std 0.6, variance 0.36
b = 0.8 * torch.randn(1_000_000)          # std 0.8, variance 0.64
print((a + b).var())                       # about 1.0 = 0.36 + 0.64
```

If we added noise step by step, every training sample would need a loop of $$t$$ iterations, which is too slow. Fortunately the noises $$\epsilon_1, \dots, \epsilon_t$$ of the steps are independent Gaussians; substituting the single-step formula repeatedly, they can be merged into a single noise (the fact above), which gives the **closed form** (the complete derivation is in [the diffusion models post, Section 3.2](/deep-learning/en/diffusion-study/#32-the-closed-form-at-any-time)):

$$
\boxed{\,x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon,\qquad \epsilon \sim \mathcal{N}(0, I)\,}
$$

This one formula is the core of DDPM, and it has two direct consequences:

- **No loop in training**: draw a random $$t$$ and compute $$x_t$$ in one step.
- **The training target is $$\epsilon$$**: the network sees $$(x_t, t)$$ and predicts the noise $$\epsilon$$ that was added. So the implementation must return $$\epsilon$$ as well.

Note also that the squares of the two coefficients sum to exactly 1: $$(\sqrt{\bar\alpha_t})^2 + (\sqrt{1-\bar\alpha_t})^2 = 1$$. If the variance of $$x_0$$ is close to 1, the variance of $$x_t$$ stays near 1 at every time step and neither blows up nor collapses. This is another reason why [Section 3](#3-data-normalization) normalizes the data.

### 5.2 Code

In training, each image in a batch draws its own time step, so `t` is a vector of length $$B$$ and each image uses its own coefficients:

```python
def q_sample(x0, t, sqrt_alpha_bars, sqrt_one_minus_alpha_bars, noise=None):
    # x0: [B, C, H, W]   clean images
    # t:  [B]            per-image time steps (0-based indices)
    # sqrt_alpha_bars, sqrt_one_minus_alpha_bars: [T]  noise schedule tables
    #
    # x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε

    # ε ~ N(0, I), same shape, device and dtype as x0
    if noise is None:
        noise = torch.randn_like(x0)

    # Put the indices and tables on x0's device, and cast the coefficients to x0's dtype
    t = t.to(device=x0.device, dtype=torch.long)
    sqrt_alpha_bars = sqrt_alpha_bars.to(device=x0.device, dtype=x0.dtype)
    sqrt_one_minus_alpha_bars = sqrt_one_minus_alpha_bars.to(device=x0.device,
                                                             dtype=x0.dtype)

    # Per-image lookup: [T] --index t--> [B] --view--> [B, 1, 1, 1]
    sqrt_alpha_bar_t = sqrt_alpha_bars[t].view(-1, 1, 1, 1)                  # √ᾱ_t
    sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)  # √(1-ᾱ_t)

    # [B,1,1,1] and [B,C,H,W] broadcast-multiply: all pixels of one image share a coefficient
    xt = sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise
    return xt, noise   # noise is the training target ε
```

Usage in training ([Section 7](#7-training) writes it out in full):

```python
t = torch.randint(0, T, (x0.shape[0],))          # [B], one random time step per image
xt, noise = q_sample(x0, t, sched["sqrt_alpha_bars"], sched["sqrt_one_minus_alpha_bars"])
# loss = MSE(model(xt, t), noise)
```

> **Pitfalls**
>
> 1. **`[B]` must become `[B, 1, 1, 1]` before multiplying.** PyTorch broadcasting aligns from the **last dimension**: when `[B]` is multiplied directly with `[B, C, H, W]`, `B` is aligned with `W`. Most of the time this raises an error; but if `B == W` happens to hold (say the batch is 28 and the images are 28×28), it **does not raise an error and silently computes the wrong thing**: each column of pixels is multiplied by the coefficient of a different image. `.view(-1, 1, 1, 1)` makes all pixels of image $$i$$ be multiplied by the $$i$$-th coefficient.
> 2. **`t` is a vector, not a scalar.** Drawing the time step independently for each image lets one batch cover several noise levels, with lower gradient variance. `sqrt_alpha_bars[t]` indexes with an integer tensor and fetches $$B$$ coefficients at once.
> 3. **The index must be `long` and on the same device as the table.** The schedule tables are usually built on the CPU while the images are on the GPU / MPS; indexing a CPU table with a GPU `t` raises a device mismatch error. The code above moves everything to `x0.device` and casts the coefficients to `x0.dtype`, so that later training in half precision does not trigger type promotion from float32 × float16.
> 4. **Always return the same `noise`.** The training loss is $$\lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2$$, and the target must be **the noise that was used to produce this $$x_t$$**. If you draw another random noise outside as the target, the target has nothing to do with the input and the loss can never go down.
> 5. **Allow `noise` to be passed in.** When checking the code, passing a fixed noise lets you compare the result with the formula element by element (see [Section 11.3](#113-code-checks)).

### 5.3 Results

Forward noising on FashionMNIST, one image per row; the first column is $$x_0$$ and the following columns are $$t = 25, 50, 100, 200, 300$$:

![Forward noising on FashionMNIST](/deep-learning/assets/ddpm-from-scratch/forward_fashion_mnist.png)

A few observations:

1. For $$t \le 50$$ the image barely changes, and the noise takes over quickly only in the middle and later part, consistent with the curves in [Section 4](#4-noise-schedule).
2. **At $$T = 300$$ the last step is not pure noise**: $$\sqrt{\bar\alpha_{300}} \approx 0.22$$, and if you look closely the last column still shows a faint outline. The original DDPM paper uses $$T = 1000$$ with the same $$\beta$$ range, giving $$\sqrt{\bar\alpha_{1000}} \approx 0.006$$, which is close to pure noise. 300 is chosen here to make training and sampling faster on a small dataset; the cost is that the sampling start $$x_T \sim \mathcal{N}(0, I)$$ differs from the true distribution of $$x_T$$. This point is used again when [Section 11](#11-what-the-network-should-predict-ε-x-or-v) discusses error amplification.

### 5.4 A visualization trick: computing "every image × every time step" at once

The figure above needs the results of 3 images at 5 time steps each, all at once. The way to do it is to build two aligned batches of length 15, where element $$k$$ is "image $$\lfloor k/5 \rfloor$$ at time step $$k \bmod 5$$":

```python
paper_t = [25, 50, 100, 200, 300]
steps = torch.tensor([t - 1 for t in paper_t])        # convert to 0-based indices, [5]

x0_batch = x0.repeat_interleave(len(steps), dim=0)   # [3,1,28,28] → [15,1,28,28]
t_batch = steps.repeat(x0.shape[0])                   # [5] → [15]
xt, _ = q_sample(x0_batch, t_batch, sched["sqrt_alpha_bars"],
                 sched["sqrt_one_minus_alpha_bars"])
```

> **Pitfall: the difference between `repeat_interleave` and `repeat`**
>
> `repeat_interleave` copies **element by element**, while `repeat` copies **the whole tensor**. Take an RGB image `img` of shape `[3, 2, 2]` as an example:
>
> - `img.repeat_interleave(2, dim=0)` → `[R, R, G, G, B, B]`
> - `img.repeat(2, 1, 1)` → `[R, G, B, R, G, B]`
>
> Both outputs have exactly the same shape (`[6, 2, 2]`) and add no new dimension; only the order along dimension 0 differs. So **getting them backwards raises no error, it just misaligns images and time steps**. Here each image must "appear 5 times in a row", so use `repeat_interleave`; the time steps must "repeat as a whole 3 times", so use `repeat`. Then lay them out in rows with `torchvision.utils.make_grid(..., nrow=5)`, giving exactly one image per row.

## 6. The noise prediction network

### 6.1 What it is and why

For reverse generation we need a network $$\epsilon_\theta(x_t, t)$$: given the noisy image $$x_t$$ and the time step $$t$$, it outputs its estimate of "the noise contained in $$x_t$$", with exactly the same shape as $$x_t$$:

$$
\epsilon_\theta:\ \big(x_t \in \mathbb{R}^{B\times C\times H\times W},\ t \in \{1,\dots,T\}^B\big) \ \longmapsto\ \hat\epsilon \in \mathbb{R}^{B\times C\times H\times W}
$$

This is an "image in, image out" task, so image diffusion models almost all use a **U-Net**: the encoder downsamples step by step to capture the global structure, the decoder upsamples to restore the resolution, and skip connections send high-resolution details directly to the decoder. The one essential difference from an ordinary U-Net is that **the network must know which step it is at**. The same blurry image has very little noise at $$t=10$$ and needs only a light touch-up, but at $$t=290$$ it is almost all noise. So $$t$$ has to be encoded as a vector and injected into every layer of the network.

This section has three components: the timestep encoding, a residual block conditioned on time (see [the neural network basics post, Section 10](/deep-learning/en/nn-basics/#10-residual-connections)), and a Tiny U-Net that downsamples only once.

### 6.2 Timestep encoding (sinusoidal timestep embedding)

The integer $$t$$ is not suited to be fed to the network directly (its range is large, and adjacent steps have no "similar" structure). The common approach is the same as the positional encoding of the Transformer (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)): use a set of sin / cos at different frequencies to encode $$t$$ as a vector of length $$d$$ (called `time_dim` in the code). Let $$D = d/2$$:

$$
\omega_i = \exp\!\Big(-\frac{\ln 10000 \cdot i}{D-1}\Big),\quad i = 0,\dots,D-1
$$

$$
\operatorname{emb}(t) = \big[\sin(t\omega_0), \dots, \sin(t\omega_{D-1}),\ \cos(t\omega_0), \dots, \cos(t\omega_{D-1})\big] \in [-1, 1]^{d}
$$

$$\omega_0 = 1$$ is the highest frequency and $$\omega_{D-1} = 10^{-4}$$ is the lowest. The low-frequency dimensions tell "roughly early or late", and the high-frequency dimensions tell adjacent steps apart.

```python
import math

def sinusoidal_timestep_embedding(t, time_dim):
    # t: [B] long; time_dim = d, must be an even integer >= 4
    if time_dim < 4 or time_dim % 2 != 0:
        raise ValueError("time_dim must be an even integer >= 4")

    half_dim = time_dim // 2                                   # D
    # ω_i = exp(-ln(10000) · i / (D - 1)), shape [D]
    omegas = torch.exp(
        -math.log(10000.0) * torch.arange(half_dim, device=t.device) / (half_dim - 1)
    )
    # angles[b, i] = t_b · ω_i: [B, 1] * [1, D] → [B, D]
    angles = t.float().unsqueeze(1) * omegas.unsqueeze(0)
    # Concatenate [sin, cos]: [B, D] + [B, D] → [B, d]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
```

| Formula | Code | Shape |
|---|---|---|
| $$t$$ | `t` | `[B]` |
| $$D = d/2$$ | `half_dim` | scalar |
| $$\omega_i$$ | `omegas` | `[D]` |
| $$t\,\omega_i$$ | `angles` | `[B, D]` |
| $$\operatorname{emb}(t)$$ | return value | `[B, d]` |

> **Pitfalls**
>
> 1. **`time_dim` is not `T`.** $$T$$ is the total number of steps (300), and `time_dim` is the length of the vector each $$t$$ is encoded into (128). The two have nothing to do with each other, yet they are often confused.
> 2. **`time_dim` must be even and at least 4.** Half goes to sin and half to cos, so it must be even; the denominator is $$D-1$$, so `time_dim = 2` divides by 0. Some implementations use $$D$$ instead of $$D-1$$ in the denominator; both work, and only the lowest frequency differs slightly.
> 3. **Training and sampling must use the same numbering of $$t$$.** Here the 0-based index `t` (the paper's $$t$$ minus 1) is fed directly into the encoding. As long as training and sampling agree there is no problem; if training uses the index but sampling passes the paper's $$t$$, everything is shifted by one step.
> 4. **Call `t.float()` before multiplying.** `t` is long, and multiplying it directly with a float promotes the type automatically, but an explicit conversion is clearer and also avoids restrictions some backends place on integer tensors.

### 6.3 Residual block conditioned on time (TimeResBlock)

The residual block is the basic unit of the U-Net. Adding the time condition is simple: project the time vector with a linear layer to the same number of channels as the feature map, and add it to the features as a **per-channel bias**:

$$
h = \operatorname{Conv}_1(x) + W_t\,\operatorname{emb}(t),\qquad
\text{out} = \operatorname{SiLU}\big(\operatorname{Conv}_2(\operatorname{SiLU}(h)) + \operatorname{skip}(x)\big)
$$

Here $$W_t\,\operatorname{emb}(t)$$ has shape `[B, C_out]`; after expanding it to `[B, C_out, 1, 1]` it is broadcast to all pixels: for the same channel of the same image, every position gets the same number added.

```python
import torch.nn as nn
import torch.nn.functional as F

class TimeResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)                     # W_t
        # The residual sum needs matching channels: align with a 1x1 conv if they differ
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch,
                                                                    kernel_size=1)

    def forward(self, x, time_emb):
        # x: [B, in_ch, H, W]; time_emb: [B, time_dim]
        h = self.conv1(x)                                        # [B, out, H, W]
        time_bias = self.time_proj(time_emb)[:, :, None, None]   # [B, out] → [B, out, 1, 1]
        h = h + time_bias                                        # broadcast over H, W
        h = F.silu(h)
        h = self.conv2(h)                                        # [B, out, H, W]
        return F.silu(h + self.skip(x))                          # [B, out, H, W]
```

> **Pitfalls**
>
> 1. **Expand the time bias to `[B, C, 1, 1]`.** It is the same reason as the `[B] → [B, 1, 1, 1]` in forward noising: adding `[B, C]` directly to `[B, C, H, W]` aligns the last two dimensions and raises an error, or silently computes the wrong thing when `C == W`.
> 2. **When the number of channels changes, the skip must project.** When `in_ch != out_ch`, `x` and `h` cannot be added directly; use a 1×1 convolution to bring `x` to `out_ch` channels.
> 3. **Should there be a final SiLU** (see [the neural network basics post, Section 3.3](/deep-learning/en/nn-basics/#33-common-activation-functions))**?** What is written here is $$\operatorname{SiLU}(h + \operatorname{skip}(x))$$. In many diffusion implementations the residual block has no final activation and simply returns `h + skip(x)`, keeping the residual path linear. Both can be trained; it is just a design choice.
> 4. **The teaching version omits normalization.** A real diffusion U-Net usually has a GroupNorm before each convolution (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-four-kinds-of-normalization)) and dropout (see [the neural network basics post, Section 8](/deep-learning/en/nn-basics/#8-regularization-and-train--eval-modes)). They are removed here to keep the focus on "how the time condition is injected"; with a small model and simple data the effect is small.

### 6.4 Tiny U-Net

The smallest U-Net, with one downsampling and one upsampling. The time encoding is computed once at the start and passed through a small MLP, and then **the same** `time_emb` is fed into all residual blocks.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="Structure of the Tiny U-Net">
  <defs><marker id="ar3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="10" y="40" width="90" height="44" rx="8" fill="#fff" stroke="#475467"/><text x="55" y="60" text-anchor="middle">input x_t</text><text x="55" y="76" text-anchor="middle" class="mono">[B,C,H,W]</text>
  <rect x="130" y="40" width="110" height="44" rx="8" fill="#eef4ff" stroke="#2a6fdb"/><text x="185" y="60" text-anchor="middle">encoder</text><text x="185" y="76" text-anchor="middle" class="mono">[B,c,H,W]</text>
  <rect x="200" y="150" width="110" height="44" rx="8" fill="#f8f9fa" stroke="#98a2b3"/><text x="255" y="170" text-anchor="middle">down conv /2</text><text x="255" y="186" text-anchor="middle" class="mono">[B,2c,H/2,W/2]</text>
  <rect x="330" y="220" width="120" height="44" rx="8" fill="#eef4ff" stroke="#2a6fdb"/><text x="390" y="240" text-anchor="middle">bottleneck</text><text x="390" y="256" text-anchor="middle" class="sm">(optional: attention)</text>
  <rect x="470" y="150" width="110" height="44" rx="8" fill="#f8f9fa" stroke="#98a2b3"/><text x="525" y="170" text-anchor="middle">up convT ×2</text><text x="525" y="186" text-anchor="middle" class="mono">[B,c,H,W]</text>
  <rect x="530" y="40" width="110" height="44" rx="8" fill="#eef4ff" stroke="#2a6fdb"/><text x="585" y="60" text-anchor="middle">decoder</text><text x="585" y="76" text-anchor="middle" class="mono">in 2c → out c</text>
  <rect x="660" y="40" width="90" height="44" rx="8" fill="#fff4ec" stroke="#e0662b"/><text x="705" y="60" text-anchor="middle">pred_noise</text><text x="705" y="76" text-anchor="middle" class="mono">[B,C,H,W]</text>
  <path d="M100,62 L128,62" stroke="#475467" fill="none" marker-end="url(#ar3)"/>
  <path d="M200,84 L240,148" stroke="#475467" fill="none" marker-end="url(#ar3)"/>
  <path d="M290,194 L345,218" stroke="#475467" fill="none" marker-end="url(#ar3)"/>
  <path d="M435,218 L490,194" stroke="#475467" fill="none" marker-end="url(#ar3)"/>
  <path d="M545,148 L575,86" stroke="#475467" fill="none" marker-end="url(#ar3)"/>
  <path d="M640,62 L658,62" stroke="#475467" fill="none" marker-end="url(#ar3)"/>
  <path d="M240,52 L528,52" stroke="#2a6fdb" stroke-dasharray="5 4" fill="none" marker-end="url(#ar3)"/>
  <text x="384" y="44" text-anchor="middle" class="sm">skip: concatenate along channels</text>
  <rect x="300" y="100" width="170" height="34" rx="8" fill="#fff" stroke="#e0662b" stroke-dasharray="4 3"/>
  <text x="385" y="122" text-anchor="middle" class="sm">time_emb → each res block</text>
</svg>
<figcaption>The Tiny U-Net. c is base_channels. The blue boxes are residual blocks conditioned on time.</figcaption>
</figure>

```python
class TinyUNet(nn.Module):
    def __init__(self, in_channels=1, base_channels=32, time_dim=128, use_attention=False):
        super().__init__()
        self.time_dim = time_dim
        c = base_channels
        # After the time encoding, a small MLP lets the network learn how to use it
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(),
                                      nn.Linear(time_dim, time_dim))
        self.encoder = TimeResBlock(in_channels, c, time_dim)
        self.down = nn.Conv2d(c, 2 * c, kernel_size=4, stride=2, padding=1)  # H → H/2
        self.bottleneck = TimeResBlock(2 * c, 2 * c, time_dim)
        # See 6.5
        self.attention = SpatialSelfAttention(2 * c) if use_attention else nn.Identity()
        self.up = nn.ConvTranspose2d(2 * c, c, kernel_size=4, stride=2, padding=1)  # H/2 → H
        # Input is [up, skip] concatenated: 2c channels
        self.decoder = TimeResBlock(2 * c, c, time_dim)
        self.output = nn.Conv2d(c, in_channels, kernel_size=3, padding=1)

    def forward(self, x_t, t):
        # [B, time_dim]
        time_emb = self.time_mlp(sinusoidal_timestep_embedding(t, self.time_dim))
        skip = self.encoder(x_t, time_emb)            # [B, c, H, W]
        h = self.down(skip)                           # [B, 2c, H/2, W/2]
        h = self.bottleneck(h, time_emb)              # [B, 2c, H/2, W/2]
        h = self.attention(h)                         # [B, 2c, H/2, W/2]
        h = self.up(h)                                # [B, c, H, W]
        h = torch.cat([h, skip], dim=1)               # [B, 2c, H, W]
        h = self.decoder(h, time_emb)                 # [B, c, H, W]
        return self.output(h)                         # [B, C, H, W] = ε_θ(x_t, t)
```

> **Pitfalls**
>
> 1. **H and W must be divisible by 2.** A convolution with `kernel_size=4, stride=2, padding=1` turns 28 into 14, and a transposed convolution (see [the neural network basics post, Section 9.3](/deep-learning/en/nn-basics/#93-transposed-convolution)) turns 14 back into 28. If the input is odd (say 27), upsampling after downsampling does not return to the original size, and the sizes of the skip and `h` do not match at `torch.cat`. With several downsamplings the requirement is stricter: 28 can be downsampled only twice (28→14→7), and at the third time 7 is no longer divisible.
> 2. **The channel count doubles after concatenation.** `torch.cat([h, skip], dim=1)` gives `2c` channels, so the decoder's input channels must be `2c`, not `c`. Using concatenation rather than addition for the skip connection is standard for U-Nets.
> 3. **Do not put an activation on the output layer.** The noise $$\epsilon$$ is an unbounded Gaussian; `tanh` or `sigmoid` would squash the output to a finite interval, and the network could not express larger noise values. The last layer is just an ordinary convolution.
> 4. **The output channels equal the input channels.** The prediction is noise with the same shape as $$x_t$$, so the output channels of `self.output` are `in_channels` (1 for grayscale, 3 for RGB).

### 6.5 Optional: self-attention in the bottleneck

Convolutions see only local neighborhoods; self-attention (see [the Transformer post, Section 3.4](/deep-learning/en/transformer-study/#34-scaled-dot-product-attention-single-head)) lets every position see the whole feature map. The way to do it is to treat each pixel of the feature map as a token:

$$
[B, C, H, W] \xrightarrow{\text{flatten}} [B, HW, C] \xrightarrow{\ \operatorname{Attention}(Q,K,V) = \operatorname{softmax}\left(QK^\top/\sqrt{d}\right)V\ } [B, HW, C] \xrightarrow{\text{reshape}} [B, C, H, W]
$$

```python
class SpatialSelfAttention(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)           # [B, C, H*W] → [B, H*W, C]
        q = self.norm(tokens)
        attended, _ = self.attention(q, q, q, need_weights=False)   # Q = K = V: self-attention
        tokens = tokens + attended                      # residual
        return tokens.transpose(1, 2).reshape(B, C, H, W)
```

> **Pitfalls**
>
> 1. **Put it at the lowest resolution.** The cost of attention is proportional to the square of the number of tokens. 28×28 has 784 tokens and 14×14 has only 196, a 16× difference in cost. So attention is usually added only in the bottleneck or at low-resolution layers.
> 2. **`transpose` first and then `reshape`; the order cannot be skipped.** `[B, H*W, C]` cannot be `reshape`d directly to `(B, C, H, W)`: the shape is right, but the order of the data in memory is wrong and the result is scrambled. You must first `transpose(1, 2)` back to `[B, C, H*W]` and then reshape.
> 3. **`batch_first=True`.** The default input of `nn.MultiheadAttention` is `[seq, batch, dim]`; without this argument the batch and token dimensions get swapped, and no error is raised.
> 4. **`channels` must be divisible by `num_heads`.** Each head gets `C / num_heads` dimensions.

## 7. Training

### 7.1 What it is and why

Training does not need to run the whole chain. Each batch does only four things: draw random time steps, draw random noise, build $$x_t$$ in one step with the closed form of [Section 5](#5-forward-noising-the-forward-process), and have the network predict that noise [[1]](#ref-1):

$$
t \sim \operatorname{Uniform}\{1,\dots,T\},\qquad
\epsilon \sim \mathcal{N}(0, I),\qquad
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon
$$

$$
\mathcal{L}_{\text{simple}} = \mathbb{E}_{x_0,\,t,\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta(x_t, t) \big\rVert^2\Big]
$$

This is the entire training objective of DDPM: an ordinary MSE. It is simplified from the variational lower bound (ELBO); the derivation is in [the diffusion models post, Section 4.2](/deep-learning/en/diffusion-study/#42-the-evidence-lower-bound-elbo) and [Section 4.4](/deep-learning/en/diffusion-study/#44-from-kl-to-predicting-the-noise); to write the code you need only this one line.

Two common questions:

- **Why draw a random $$t$$ for each image?** The network has to denoise at all noise levels. Each image in a batch draws its own $$t$$, so a single forward pass covers many noise levels.
- **Why predict the noise rather than $$x_0$$ directly?** In training the true noise $$\epsilon$$ is known, and the target is always a standard Gaussian with variance 1, so the scale is stable; moreover, predicting the noise is equivalent to score matching, and it also worked best in the experiments of the DDPM paper. [Section 11](#11-what-the-network-should-predict-ε-x-or-v) compares the three targets $$\epsilon$$, $$x_0$$ and $$v$$ side by side.

### 7.2 Code

One training step on a batch:

```python
def ddpm_training_step(model, optimizer, x0, sched):
    model.train()
    T = sched["betas"].shape[0]
    # t ~ Uniform: one per image, 0-based index, [B]
    t = torch.randint(0, T, (x0.shape[0],), device=x0.device)
    # ε ~ N(0, I) and x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε (q_sample from Section 5)
    xt, noise = q_sample(x0, t, sched["sqrt_alpha_bars"], sched["sqrt_one_minus_alpha_bars"])
    # ε_θ(x_t, t)
    pred_noise = model(xt, t)                                # [B, C, H, W]
    # L = ||ε - ε_θ||²
    loss = F.mse_loss(pred_noise, noise)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()
```

The outer loop only iterates over epochs and batches:

```python
def train_ddpm(model, optimizer, dataloader, sched, num_epochs, device):
    losses = []
    for epoch in range(num_epochs):
        for images, _ in dataloader:
            x0 = images.to(device)                           # [B, C, H, W], in [-1, 1]
            loss = ddpm_training_step(model, optimizer, x0, sched)
            losses.append(loss.item())
    return losses
```

| Formula | Code | Shape |
|---|---|---|
| $$t \sim \operatorname{Uniform}$$ | `torch.randint(0, T, (B,))` | `[B]` |
| $$\epsilon$$ | `noise` (returned by `q_sample`) | `[B, C, H, W]` |
| $$x_t$$ | `xt` | `[B, C, H, W]` |
| $$\epsilon_\theta(x_t, t)$$ | `model(xt, t)` | `[B, C, H, W]` |
| $$\mathcal{L}_{\text{simple}}$$ | `F.mse_loss(pred_noise, noise)` | scalar |

> **Pitfalls**
>
> 1. **The loss target must be the `noise` returned by `q_sample`.** See [Section 5](#5-forward-noising-the-forward-process).
> 2. **The upper bound of `torch.randint(0, T, ...)` excludes `T`.** It gives `0 … T-1`, exactly all valid indices; writing `randint(1, T+1)` goes out of range.
> 3. **Record the loss with `.item()` or `.detach()`.** If you store the `loss` with its computation graph in a list directly, the graph is never freed and GPU (host) memory keeps growing.
> 4. **It is normal for the loss to drop fast and then stay flat.** The MSE of noise prediction is easy at large $$t$$ ($$x_t$$ is almost pure noise) and hard at small $$t$$ (the noise is weak and hard to tell apart); averaged, it drops quickly and then is almost flat (in the run of this post it is about 0.09 at step 1000 and about 0.077 at step 4000). The loss does not directly reflect generation quality; look at the samples.
> 5. **Real training usually also uses EMA** (see [the neural network basics post, Section 7.3](/deep-learning/en/nn-basics/#73-ema-a-moving-average-of-the-parameters))**.** Sampling with the exponential moving average (EMA) of the model parameters instead of the latest parameters gives more stable generation quality. The teaching version leaves it out for simplicity.

### 7.3 Results

Trained on FashionMNIST: Tiny U-Net (`base_channels=48`, about 460K parameters), $$T=300$$, batch 128, AdamW (see [the neural network basics post, Section 7.1](/deep-learning/en/nn-basics/#71-from-sgd-to-adamw)) with learning rate $$10^{-3}$$, 4000 steps, about 25 minutes on a CPU. What is trained here is actually the class-conditional version of [Section 10](#10-conditional-generation-and-classifier-free-guidance) (10% of the samples drop the class label), so the same model can generate both unconditionally and by class.

![Training loss](/deep-learning/assets/ddpm-from-scratch/loss.png)

The gray line is the loss at every step and the blue line is a 50-step moving average: it drops fast in the first 500 steps, then enters a plateau of slow decrease, ending at about 0.077.

## 8. Sampling (the reverse process)

### 8.1 What it is and why

At generation time there is no $$x_0$$; we can only start from pure noise $$x_T \sim \mathcal{N}(0, I)$$ and walk back step by step: $$x_T \to x_{T-1} \to \cdots \to x_0$$. Each step needs $$p(x_{t-1} \mid x_t)$$. [[1]](#ref-1)

The key fact: if we **know both** $$x_t$$ and $$x_0$$, the "reverse direction" of the forward process is a Gaussian that can be computed (the true posterior; derivation in [the diffusion models post, Section 4.3](/deep-learning/en/diffusion-study/#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0)):

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big(x_{t-1};\ \tilde\mu_t(x_t, x_0),\ \tilde\beta_t I\big)
$$

$$
\tilde\mu_t(x_t, x_0) = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t,
\qquad
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t
$$

At sampling time $$x_0$$ is unknown, but the network gives a noise estimate, and inverting the closed form of [Section 5](#5-forward-noising-the-forward-process) gives an estimate of $$x_0$$:

$$
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}}
$$

Substituting $$\hat x_0$$ into $$\tilde\mu_t$$ and simplifying gives a form containing only $$x_t$$ and $$\epsilon_\theta$$, which is the reverse step of DDPM:

$$
\boxed{\ \mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\Big),\qquad
x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z,\quad z \sim \mathcal{N}(0, I)\ }
$$

Here $$\sigma_t^2 = \tilde\beta_t$$ (the `posterior_variance` already computed in [Section 4](#4-noise-schedule)). At the last step $$t = 1$$, $$\tilde\beta_1 = 0$$ and no noise is added. $$z$$ is random noise **freshly drawn** at every step, not a network output, and it is what gives the generation its diversity.

### 8.2 Code

```python
@torch.no_grad()
def p_sample(model, x_t, t_index, sched):
    # t_index: Python int, 0-based (paper t = t_index + 1)
    # The network needs a [B] tensor of time steps: the whole batch shares the same t
    t = torch.full((x_t.shape[0],), t_index, device=x_t.device, dtype=torch.long)
    pred_noise = model(x_t, t)                               # ε_θ(x_t, t), [B, C, H, W]

    # The whole batch shares one t, so the coefficients are scalars and broadcast directly
    beta_t = sched["betas"][t_index]                                         # β_t
    sqrt_recip_alpha_t = sched["sqrt_recip_alphas"][t_index]                 # 1/√α_t
    sqrt_one_minus_alpha_bar_t = sched["sqrt_one_minus_alpha_bars"][t_index] # √(1-ᾱ_t)

    # μ_θ = 1/√α_t · (x_t − β_t / √(1-ᾱ_t) · ε_θ)
    mean = sqrt_recip_alpha_t * (x_t - beta_t / sqrt_one_minus_alpha_bar_t * pred_noise)
    if t_index == 0:                                         # last step: no noise
        return mean
    z = torch.randn_like(x_t)                                # z ~ N(0, I)
    # x_{t-1} = μ_θ + √(β̃_t) · z
    return mean + torch.sqrt(sched["posterior_variance"][t_index]) * z


@torch.no_grad()
def sample_ddpm(model, shape, sched, device):
    model.eval()
    sched = {k: v.to(device) for k, v in sched.items()}
    x_t = torch.randn(shape, device=device)                  # x_T ~ N(0, I)
    for t_index in reversed(range(sched["betas"].shape[0])): # T-1, …, 0
        x_t = p_sample(model, x_t, t_index, sched)
    return x_t                                               # x_0, roughly in [-1, 1]
```

| Formula | Code |
|---|---|
| $$\epsilon_\theta(x_t, t)$$ | `pred_noise` |
| $$1/\sqrt{\alpha_t}$$, $$\beta_t$$, $$\sqrt{1-\bar\alpha_t}$$ | `sqrt_recip_alpha_t`, `beta_t`, `sqrt_one_minus_alpha_bar_t` |
| $$\mu_\theta(x_t, t)$$ | `mean` |
| $$\sigma_t = \sqrt{\tilde\beta_t}$$ | `torch.sqrt(sched["posterior_variance"][t_index])` |
| $$z$$ | `z` |
| $$x_{t-1}$$ | return value |

> **Pitfalls**
>
> 1. **`posterior_variance` is a variance; take the square root before multiplying by $$z$$.** Multiplying by $$\tilde\beta_t$$ directly makes the added noise an order of magnitude smaller, so the samples are too smooth and lack detail, and no error is raised.
> 2. **The loop variable is a Python int, while the network wants a `[B]` tensor.** `p_sample` builds it with `torch.full`; when looking up the coefficient tables, index with the int directly, which gives a scalar and needs no `view(-1, 1, 1, 1)`.
> 3. **No noise at the last step.** When `t_index == 0`, return the mean directly. Even if you forget the check, it merely multiplies by 0 since $$\tilde\beta_1 = 0$$; but if you switch to $$\sigma_t^2 = \beta_t$$ (another common choice, with $$\beta_1 \ne 0$$), an extra layer of noise gets added at the last step.
> 4. **`@torch.no_grad()` and `model.eval()`.** Sampling runs $$T$$ forward passes; without turning gradients off, the computation graph of the whole chain is kept and memory blows up quickly.
> 5. **Slow sampling is inherent to DDPM.** Generating a batch of images needs $$T$$ network forward passes (300 here, 1000 in the original paper). The DDIM of [Section 9](#9-ddim-few-step-sampling) (see [the DDIM post, Section 3](/deep-learning/en/ddim/#3-constructing-a-reverse-process-that-can-skip-steps)) was designed to solve this problem.
> 6. **`clamp` and denormalize before displaying.** The output $$x_0$$ is roughly in $$[-1, 1]$$ but may go slightly out of range; process it with the `denormalize` of [Section 3](#3-data-normalization). Some implementations also clip $$\hat x_0$$ to $$[-1, 1]$$ at every step before computing the mean, which you will see in the unified formulation of [Section 11](#11-what-the-network-should-predict-ε-x-or-v).

### 8.3 Results

With the model trained in 7.3, passing the empty class $$\varnothing$$ for unconditional generation, 300 steps; generating 32 images at a time takes about 8 seconds on a CPU:

![Unconditional DDPM samples](/deep-learning/assets/ddpm-from-scratch/samples_ddpm.png)

What one sample looks like during the reverse process, with $$t$$ going from 300 down to 0 from left to right:

![The reverse process](/deep-learning/assets/ddpm-from-scratch/trajectory.png)

It is the exact opposite of the forward process: most of the early steps only settle the rough outline within the noise, and the details of the clothing appear only in the last few dozen steps.

This small model was trained for only 4000 steps; the unconditional samples can be recognized as clothes, shoes and bags, but the edges and textures are still messy. A larger network, longer training and EMA would all clearly improve it; after adding the class condition in [Section 10](#10-conditional-generation-and-classifier-free-guidance) below, the results are also much better.

### 8.4 Summary: the complete training and sampling pipeline

Now all the components of DDPM are in place. Map the two algorithms of the paper (Algorithm 1 and 2) [[1]](#ref-1) to the functions of this post:

| | Training (repeat for every batch) | Sampling (generate a batch of images) |
|---|---|---|
| 1 | Take a batch of real images $$x_0$$, normalized to $$[-1, 1]$$ (`build_transform`) | Draw $$x_T \sim \mathcal{N}(0, I)$$ (`torch.randn(shape)`) |
| 2 | Draw one $$t \sim \operatorname{Uniform}\{1, \dots, T\}$$ per image (`torch.randint`) | Loop over $$t = T, T-1, \dots, 1$$ (`for i in reversed(range(T))`) |
| 3 | Draw $$\epsilon \sim \mathcal{N}(0, I)$$ and compute $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ (`q_sample`) | The network predicts the noise $$\hat\epsilon = \epsilon_\theta(x_t, t)$$ |
| 4 | The network predicts $$\hat\epsilon = \epsilon_\theta(x_t, t)$$ (`model(xt, t)`) | Compute the mean $$\mu_\theta = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon\big)$$ |
| 5 | Loss $$= \lVert \epsilon - \hat\epsilon \rVert^2$$, backpropagate and update the parameters (`ddpm_training_step`) | $$x_{t-1} = \mu_\theta + \sigma_t z$$, no noise when $$t = 1$$ (`p_sample`) |
| 6 | | The loop ends with $$x_0$$; denormalize and save (`denormalize`) |

The two sides share only two things: the schedule tables of [Section 4](#4-noise-schedule) and the network of [Section 6](#6-the-noise-prediction-network). In training, the network sees only **one** random time step each time, while in sampling it is called $$T$$ times in sequence; training never runs the whole chain, and sampling must run all of it.

### 8.5 Working it out by hand: training and sampling on one pixel

With the formulas for both training and sampling in hand, here is one training step and one sampling step on a single pixel with concrete numbers (the numbers come from the schedule table for $$T = 300$$ in [Section 4](#4-noise-schedule), at step $$t = 100$$):

1. **Adding noise (training).** The clean pixel is $$x_0 = 0.6$$ and the noise drawn is $$\epsilon = -1.2$$. The two coefficients at step 100 are $$\sqrt{\bar\alpha_{100}} = 0.844$$ and $$\sqrt{1-\bar\alpha_{100}} = 0.537$$, so the noisy pixel is
   $$x_{100} = 0.844 \times 0.6 + 0.537 \times (-1.2) = -0.138$$.
2. **Network prediction (training target).** The network sees only $$x_{100} = -0.138$$ and "this is step 100", and has to guess the noise $$\epsilon = -1.2$$ that was added. Suppose it guesses $$\hat\epsilon = -1.1$$; the loss is $$(-1.2 - (-1.1))^2 = 0.01$$. Training makes this error as small as possible over all images, all pixels and all time steps.
3. **Recovering the clean image.** With $$\hat\epsilon$$, invert the formula of step 1: $$\hat x_0 = (x_{100} - 0.537 \times \hat\epsilon) / 0.844 = (-0.138 + 0.591) / 0.844 = 0.536$$, already not far from the true 0.6.
4. **Going back one step (sampling).** DDPM does not jump straight to $$\hat x_0$$ but goes back only one small step, getting the mean $$\mu = -0.125$$ of $$x_{99}$$ from the $$\mu_\theta$$ of [Section 8.1](#81-what-it-is-and-why), and then adds a little new random noise (standard deviation $$\sigma_{100} = 0.081$$). Repeating this 100 times returns to $$x_0$$.

These four steps are the single-pixel version of the two columns of the table in [Section 8.4](#84-summary-the-complete-training-and-sampling-pipeline): steps 1 and 2 correspond to rows 3–5 of training (`q_sample`, the network prediction and the loss), and steps 3 and 4 to rows 3–5 of sampling; the mean formula in `p_sample` is what you get by plugging the $$\hat x_0$$ of step 3 into the true posterior mean and simplifying ([Section 8.1](#81-what-it-is-and-why)).

## 9. DDIM: few-step sampling

### 9.1 What it is and why

The starting point of DDIM: the training objective uses only the marginal distribution $$q(x_t \mid x_0)$$ (the closed form of [Section 5](#5-forward-noising-the-forward-process)) and never the transition between "two adjacent steps". So we can **leave training unchanged and not retrain the model**, and switch to a different reverse process that jumps from $$t$$ directly to any earlier step $$s < t$$.

This section only gives the formulas, how to call it, and the results on this post's model. Why steps can be skipped, why it is still accurate after skipping (the ODE interpretation), the complete implementation and its pitfalls, DDIM inversion and more experiments are in a separate post, [DDIM: why it can skip steps, and how to implement it](/deep-learning/en/ddim/). The $$s$$ in this section denotes the target time step to jump to, and has nothing to do with the noise coefficient $$s_t$$ of [Section 11](#11-what-the-network-should-predict-ε-x-or-v).

First compute $$\hat x_0$$ from the network's noise estimate (as in 8.1), then "re-noise" it to step $$s$$. The noise direction used in the re-noising is the network's predicted $$\epsilon_\theta$$:

$$
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}}
$$

$$
x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\;\epsilon_\theta(x_t, t) + \sigma_{t\to s}\,z,
\qquad
\sigma_{t\to s} = \eta\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}\Big(1-\frac{\bar\alpha_t}{\bar\alpha_s}\Big)}
$$

- $$\eta = 0$$: no random term, **deterministic** sampling; the same initial noise always gives the same image.
- $$\eta = 1$$ and $$s = t-1$$: reduces to DDPM.
- The last step jumps to "$$s = 0$$", with the convention $$\bar\alpha_0 = 1$$, and then $$x_s = \hat x_0$$.

### 9.2 Code

The complete implementation is the three functions in [the DDIM post, Section 5](/deep-learning/en/ddim/#5-implementation): `ddim_timesteps` (choose the time steps), `ddim_step` (single-step update) and `sample_ddim` (sampling loop); they directly reuse this post's schedule tables `sched` and the network. The core of the single-step update is the two formulas above, which in `ddim_step` are these lines (`abar_t` and `abar_s` are $$\bar\alpha_t$$ and $$\bar\alpha_s$$):

```python
# x̂0 = (x_t − √(1−ᾱ_t) · ε_θ) / √ᾱ_t
x0_hat = (x_t - torch.sqrt(1 - abar_t) * pred_noise) / torch.sqrt(abar_t)
# σ² = η² · (1−ᾱ_s)/(1−ᾱ_t) · (1 − ᾱ_t/ᾱ_s)
sigma2 = eta**2 * (1 - abar_s) / (1 - abar_t) * (1 - abar_t / abar_s)
# √(1 − ᾱ_s − σ²); clamp keeps float error from making the radicand negative
dir_coef = torch.sqrt(torch.clamp(1 - abar_s - sigma2, min=0.0))
# x_s = √ᾱ_s · x̂0 + √(1−ᾱ_s−σ²) · ε_θ + σ · z
x_s = (torch.sqrt(abar_s) * x0_hat + dir_coef * pred_noise
       + torch.sqrt(sigma2) * torch.randn_like(x_t))
```

Calling it on the model trained in this post:

```python
# 50 steps, η = 0: only 50 network calls; the training procedure and the model are unchanged
samples = sample_ddim(model, (32, 1, 28, 28), sched, device, num_steps=50, eta=0.0)
```

DDIM replaces only the sampler; the network, the schedule and the training objective are all reused from DDPM, with no retraining. Implementation details such as how to choose the time steps and why the last step must jump to $$\bar\alpha = 1$$ are in the pitfalls of Section 6 of the DDIM post.

### 9.3 Results

With the same model, DDIM with 50 steps ($$\eta = 0$$) takes about 1.2 seconds for 32 images, 6 times faster than 300-step DDPM:

![DDIM, 50 steps](/deep-learning/assets/ddpm-from-scratch/samples_ddim.png)

The quality is about the same as 300-step DDPM, which shows that without retraining, just by changing the sampler, most of the time can be saved.

## 10. Conditional generation and classifier-free guidance

### 10.1 Class conditioning

To specify which class to generate (say, only "shoes"), the simplest way is to encode the class label as a vector too and **add** it to the time encoding, leaving the rest of the network entirely unchanged:

$$
\operatorname{cond}(t, y) = \operatorname{MLP}\big(\operatorname{emb}(t)\big) + E[y],\qquad y \in \{0,\dots,K-1\}
$$

$$E$$ is a learnable embedding table. For the CFG of the next section, we also reserve one extra "null class" $$y = \varnothing$$ (index $$K$$), meaning "no condition given".

```python
class ClassConditionedTinyUNet(TinyUNet):
    def __init__(self, num_classes, in_channels=1, base_channels=32, time_dim=128):
        super().__init__(in_channels, base_channels, time_dim)
        self.null_class_id = num_classes                              # index of ∅ = K
        self.class_embedding = nn.Embedding(num_classes + 1, time_dim)  # E, K+1 rows

    def forward(self, x_t, t, labels=None):
        if labels is None:                                            # no condition = use ∅
            labels = torch.full((x_t.shape[0],), self.null_class_id, device=x_t.device,
                                dtype=torch.long)
        time_emb = self.time_mlp(sinusoidal_timestep_embedding(t, self.time_dim))
        cond = time_emb + self.class_embedding(labels)                # [B, time_dim]
        # The rest is the same as TinyUNet, with time_emb replaced by cond
        skip = self.encoder(x_t, cond)
        h = self.attention(self.bottleneck(self.down(skip), cond))
        h = torch.cat([self.up(h), skip], dim=1)
        return self.output(self.decoder(h, cond))
```

### 10.2 Classifier-free guidance (CFG)

With the condition alone, the generated images are often "similar but not similar enough". At sampling time, CFG amplifies the difference between the **conditional prediction** and the **unconditional prediction** [[3]](#ref-3):

$$
\hat\epsilon_{\text{cfg}} = \epsilon_\theta(x_t, t, \varnothing) + w\,\big(\epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \varnothing)\big)
$$

- $$w = 0$$: unconditional generation; $$w = 1$$: plain conditional generation; $$w > 1$$: puts more emphasis on class features, but too large a value reduces diversity and oversaturates colors.

This is the convention used across the whole site. Ho & Salimans [[3]](#ref-3) write it as $$\tilde\epsilon = (1+w')\,\epsilon_\theta(x_t, t, y) - w'\,\epsilon_\theta(x_t, t, \varnothing)$$, which expands to the formula above with $$w = 1 + w'$$. So $$w' = 0$$ in the paper is plain conditional generation, and the $$w = 3$$ of this post corresponds to $$w' = 2$$ in the paper. When reading papers or calling libraries, first check which convention is used.

One model has to be able to make both "conditional" and "unconditional" predictions, so **during training** the true label is replaced by $$\varnothing$$ with some probability (10% is common); **during sampling**, each step computes two predictions and combines them with the formula above, replacing the `pred_noise` in `p_sample` / `ddim_step`:

```python
def drop_labels_for_cfg(labels, null_class_id, drop_prob=0.1):
    # For training: replace each sample's label with ∅ with probability drop_prob
    drop = torch.rand(labels.shape, device=labels.device) < drop_prob
    return torch.where(drop, torch.full_like(labels, null_class_id), labels)

# In training: pred_noise = model(xt, t, drop_labels_for_cfg(labels, model.null_class_id))


def predict_noise_cfg(model, x_t, t, labels, w):
    # For sampling: ε_cfg = ε(∅) + w · (ε(y) − ε(∅))
    eps_uncond = model(x_t, t, torch.full_like(labels, model.null_class_id))
    eps_cond = model(x_t, t, labels)
    return eps_uncond + w * (eps_cond - eps_uncond)
```

> **Pitfalls**
>
> 1. **The embedding table needs $$K+1$$ rows.** The null class takes its own index $$K$$; with `nn.Embedding(num_classes, …)`, one row short, passing $$K$$ goes out of range and raises an error.
> 2. **Labels must be dropped at random during training.** Otherwise the model has never seen $$\varnothing$$, the unconditional prediction is arbitrary, and the CFG difference is meaningless.
> 3. **Sampling needs two forward passes per step.** The speed is halved. Real implementations often concatenate the conditional and unconditional inputs into one batch of 2B and compute them in one pass, with the same result.
> 4. **A larger $$w$$ is not always better.** In this example $$w = 3$$ or so is already enough; when it is too large the image contrast gets too strong and samples of the same class become more and more alike.

### 10.3 Results

One class per row (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot), with $$w = 1$$ in the 4 columns on the left and $$w = 3$$ in the 4 columns on the right, generated with 50 DDIM steps:

![Class-conditional generation with CFG](/deep-learning/assets/ddpm-from-scratch/samples_cfg.png)

The left and right sides use the same initial noise at each position, so the cells can be compared one to one. At $$w = 1$$ each row is already roughly the right class, but the outlines are loose; at $$w = 3$$ the class features are much clearer, most obviously for the trousers (row 2), sandals (row 6), sneakers (row 8) and ankle boots (row 10). The cost is that samples in the same row are more alike and the diversity drops.

## 11. What the network should predict: ε, x₀ or v

### 11.1 Three prediction targets

So far the network has been asked to predict the noise $$\epsilon$$. But the U-Net is only an "image in, image out" structure, and it can also be trained to predict other quantities. For brevity, write [[4]](#ref-4)

$$
a_t = \sqrt{\bar\alpha_t},\qquad s_t = \sqrt{1-\bar\alpha_t},\qquad x_t = a_t x_0 + s_t \epsilon,\qquad a_t^2 + s_t^2 = 1
$$

| Prediction target | Target in training | Recover $$\hat x_0$$ from the network output |
|---|---|---|
| Noise $$\epsilon$$ (DDPM) | $$\epsilon$$ | $$\hat x_0 = (x_t - s_t\hat\epsilon)/a_t$$ |
| Clean image $$x_0$$ | $$x_0$$ | the output itself |
| Velocity $$v$$ | $$v_t = a_t\epsilon - s_t x_0$$ | $$\hat x_0 = a_t x_t - s_t \hat v$$ |

Where $$v$$ comes from: since $$a_t^2 + s_t^2 = 1$$, we can set $$a_t = \cos\phi_t$$ and $$s_t = \sin\phi_t$$, and the forward process is a "rotation" between $$x_0$$ and $$\epsilon$$: $$x_t = \cos\phi_t\,x_0 + \sin\phi_t\,\epsilon$$. Differentiating with respect to the angle gives the tangent direction of the rotation trajectory:

$$
v_t = \frac{\partial x_t}{\partial \phi_t} = -\sin\phi_t\,x_0 + \cos\phi_t\,\epsilon = a_t\epsilon - s_t x_0
$$

Whichever one is predicted, as long as it is first converted to $$\hat x_0$$, the true posterior mean $$\tilde\mu_t(x_t, \hat x_0)$$ of 8.1 can be used for the reverse step, and the second half of the sampler is entirely shared.

```python
def training_target(x0, noise, t, sched, prediction_type):
    a_t = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)               # a_t
    s_t = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)     # s_t
    if prediction_type == "epsilon":
        return noise                                                  # ε
    if prediction_type == "x0":
        return x0                                                     # x0
    if prediction_type == "v":
        return a_t * noise - s_t * x0                                 # v = a_t ε − s_t x0
    raise ValueError(prediction_type)


def output_to_x0(x_t, out, t, sched, prediction_type):
    a_t = sched["sqrt_alpha_bars"][t].view(-1, 1, 1, 1)
    s_t = sched["sqrt_one_minus_alpha_bars"][t].view(-1, 1, 1, 1)
    if prediction_type == "epsilon":
        return (x_t - s_t * out) / a_t  # x̂0 = (x_t − s_t ε̂) / a_t
    if prediction_type == "x0":
        return out
    if prediction_type == "v":
        return a_t * x_t - s_t * out  # x̂0 = a_t x_t − s_t v̂
    raise ValueError(prediction_type)

# Training: loss = F.mse_loss(model(xt, t),
#                            training_target(x0, noise, t, sched, prediction_type))
# Sampling: x0_hat = output_to_x0(...).clamp(-1, 1), then plug into μ̃_t(x_t, x0_hat) of 8.1
```

### 11.2 Signal-to-noise ratio (SNR) and error amplification

The quantity that measures "how noisy" a time step is is the signal-to-noise ratio:

$$
\operatorname{SNR}(t) = \frac{a_t^2}{s_t^2} = \frac{\bar\alpha_t}{1-\bar\alpha_t}
$$

When $$t$$ is small the SNR is high ($$x_t \approx x_0$$), and when $$t$$ is large the SNR tends to 0 ($$x_t \approx \epsilon$$). For different prediction targets, a small error in the network output is amplified by a different factor when it propagates to $$\hat x_0$$:

$$
\hat\epsilon = \epsilon + \delta \ \Rightarrow\ \hat x_0 - x_0 = -\frac{s_t}{a_t}\,\delta = -\frac{\delta}{\sqrt{\operatorname{SNR}(t)}},
\qquad
\hat v = v + \delta \ \Rightarrow\ \hat x_0 - x_0 = -s_t\,\delta
$$

- **Predicting $$\epsilon$$**: at the high-noise end $$a_t \to 0$$, and the error of $$\hat x_0$$ is amplified by a factor of $$1/a_t$$. In this example with $$T=300$$, $$a_T \approx 0.22$$, an amplification of about 4.5; with $$T=1000$$, $$a_T \approx 0.006$$, an amplification of about 160.
- **Predicting $$x_0$$**: no amplification, but at the high-noise end the input contains almost no information about $$x_0$$, so the task itself is hard.
- **Predicting $$v$$**: the coefficient is $$s_t \le 1$$, so the error is never amplified. At the low-noise end $$v \approx \epsilon$$, at the high-noise end $$v \approx -x_0$$, and it transitions smoothly in between.

> **Pitfalls**
>
> 1. **The interpretation of the training target and the sampler must agree.** If a model trained with $$v$$ has its output interpreted as $$\epsilon$$ during sampling, the result is completely wrong, but no error is raised. When loading someone else's checkpoint, confirm its prediction type.
> 2. **When predicting $$\epsilon$$, converting to $$\hat x_0$$ divides by $$a_t$$.** At the high-noise end $$a_t$$ is tiny, and $$\hat x_0$$ may go far outside $$[-1, 1]$$, so many implementations `clamp(-1, 1)` before computing the posterior mean.
> 3. **How to choose?** For learning from scratch, small datasets and reproducing classic papers, $$\epsilon$$ is enough, with the most material and the most stable behavior; $$v$$ is more common in few-step sampling, distillation, and high-resolution or video generation (for example progressive distillation and Imagen Video); $$x_0$$ is generally used together with a dedicated loss weighting.

### 11.3 Code checks

With all the code of the post written, a few assertions check the shapes and formulas (item 9 uses `sample_ddim` from [the DDIM post, Section 5](/deep-learning/en/ddim/#5-implementation)). These checks need no data download and run in under a second; you can run them again after changing the code:

```python
T = 300
sched = make_beta_schedule(T)

# 1. Every entry is [T], and ᾱ_t decreases monotonically
assert all(v.shape == (T,) for v in sched.values())
assert torch.all(sched["alpha_bars"][1:] < sched["alpha_bars"][:-1])

# 2. (√ᾱ_t)² + (√(1-ᾱ_t))² = 1
total = sched["sqrt_alpha_bars"] ** 2 + sched["sqrt_one_minus_alpha_bars"] ** 2
assert torch.allclose(total, torch.ones(T), atol=1e-6)

# 3. β̃_1 = 0, and β̃_t ≤ β_t
assert sched["posterior_variance"][0] == 0
assert torch.all(sched["posterior_variance"] <= sched["betas"])

# 4. Shapes are right for grayscale and RGB; with fixed noise it matches the formula
for shape in [(4, 1, 28, 28), (4, 3, 32, 32)]:
    x0 = torch.randn(shape)
    t = torch.randint(0, T, (shape[0],))
    noise = torch.randn_like(x0)
    xt, eps = q_sample(x0, t, sched["sqrt_alpha_bars"], sched["sqrt_one_minus_alpha_bars"],
                       noise)
    assert xt.shape == x0.shape and eps is noise
    for i in range(shape[0]):
        expected = (sched["sqrt_alpha_bars"][t[i]] * x0[i]
                    + sched["sqrt_one_minus_alpha_bars"][t[i]] * noise[i])
        assert torch.allclose(xt[i], expected)

# 5. The normalization transform can be pickled (needed by a multi-process DataLoader)
import pickle
pickle.dumps(build_transform(28))

# 6. Timestep encoding: shape is [B, d], and all sin/cos values are in [-1, 1]
emb = sinusoidal_timestep_embedding(torch.tensor([0, 10, 299]), 128)
assert emb.shape == (3, 128) and emb.abs().max() <= 1

# 7. The network output has the same shape as the input (with or without attention)
for use_attention in [False, True]:
    net = TinyUNet(in_channels=1, base_channels=32, use_attention=use_attention)
    x = torch.randn(4, 1, 28, 28)
    assert net(x, torch.randint(0, T, (4,))).shape == x.shape

# 8. All three prediction targets recover x0 exactly
x0, noise = torch.randn(4, 1, 28, 28), torch.randn(4, 1, 28, 28)
t = torch.randint(0, T, (4,))
xt, _ = q_sample(x0, t, sched["sqrt_alpha_bars"], sched["sqrt_one_minus_alpha_bars"], noise)
for kind in ["epsilon", "x0", "v"]:
    target = training_target(x0, noise, t, sched, kind)
    assert torch.allclose(output_to_x0(xt, target, t, sched, kind), x0, atol=1e-4)

# 9. An untrained network can also run sampling with the right output shape (flow only)
with torch.no_grad():
    assert sample_ddim(net, (2, 1, 28, 28), sched, "cpu", num_steps=10).shape == (2, 1, 28,
                                                                                  28)
```

## 12. Summary

Each component of DDPM, its formula and function, and where implementations most easily go wrong:

| Component | Formula | Code | Most common mistakes |
|---|---|---|---|
| Data normalization (Section 3) | $$x_0 = 2u - 1$$ | `build_transform`, `denormalize` | Losing the channel dimension for grayscale images; writing a lambda in the transform so that multi-process loading cannot pickle it |
| Noise schedule (Section 4) | $$\beta_t$$ linear; $$\bar\alpha_t = \prod_{i \le t} \alpha_i$$; $$\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$$ | `make_beta_schedule` | The code index is 1 smaller than the paper's $$t$$; `alpha_bars_prev` needs a 1 prepended |
| Forward noising (Section 5) | $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ | `q_sample` | The `[B]` coefficients must become `[B, 1, 1, 1]` before multiplying; the returned `noise` is the training target |
| Network (Section 6) | $$\epsilon_\theta(x_t, t)$$, time step with sinusoidal encoding | `TinyUNet` | Confusing `time_dim` with $$T$$; the time bias must be expanded to `[B, C, 1, 1]`; no activation on the output layer |
| Training (Section 7) | $$\lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2$$ | `ddpm_training_step` | The upper bound of `randint(0, T)` excludes $$T$$; record the loss with `.item()` |
| DDPM sampling (Section 8) | $$x_{t-1} = \mu_\theta + \sigma_t z$$, $$\sigma_t^2 = \tilde\beta_t$$ | `p_sample`, `sample_ddpm` | `posterior_variance` is a variance and needs a square root; no noise at the last step |
| DDIM sampling (Section 9) | $$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\,\epsilon_\theta + \sigma z$$ | `sample_ddim` (DDIM post) | The target time step is not $$t-1$$; the last step must jump to $$\bar\alpha = 1$$ |
| CFG (Section 10) | $$\epsilon_u + w(\epsilon_c - \epsilon_u)$$, $$w = 1$$ is plain conditional generation | `predict_noise_cfg` | Not dropping labels at random in training; the embedding table is one row short; the paper's $$(1+w)$$ convention needs conversion |
| Prediction target (Section 11) | $$\epsilon$$, $$x_0$$, $$v = a_t\epsilon - s_t x_0$$ | `training_target`, `output_to_x0` | Training and sampling interpret the output differently |

Training uses only the closed-form noising and one MSE, and never runs the Markov chain; sampling must walk from $$x_T$$ back to $$x_0$$ one step at a time, which takes $$T$$ steps for DDPM, while DDIM needs far fewer steps just by switching the sampler.

## 13. Self-check

1. Which quantity of the paper does `alpha_bars[0]` in the code correspond to? Why does `alpha_bars_prev` need a 1 prepended?
2. Why does `q_sample` turn `sqrt_alpha_bars[t]` into `[B, 1, 1, 1]`? What happens if you do not, when the batch size happens to equal the image width?
3. The numerical example in [Section 8.5](#85-working-it-out-by-hand-training-and-sampling-on-one-pixel): $$x_0 = 0.6$$, $$\epsilon = -1.2$$, $$t = 100$$ ($$\sqrt{\bar\alpha_{100}} = 0.844$$, $$\sqrt{1-\bar\alpha_{100}} = 0.537$$). What is $$x_{100}$$? When the network predicts $$\hat\epsilon = -1.1$$, what is $$\hat x_0$$?
4. Why does each image in a training batch draw its own $$t$$, instead of the whole batch sharing one $$t$$?
5. What happens if the loss target in training is another, separately drawn noise rather than the one returned by `q_sample`?
6. What is the difference between `time_dim` and $$T$$? Why is $$t$$ given a sinusoidal encoding first, instead of being fed directly as a scalar?
7. How should `posterior_variance` be used in sampling? Why is no noise added at the last step (`t_index == 0`)?
8. Why does DDIM need no retraining? On this post's model, how does 50-step DDIM compare with 300-step DDPM?
9. What does $$w = 1$$ mean in this post's CFG formula? How do you convert between the $$w$$ of Ho & Salimans and the $$w$$ of this post?
10. With $$T = 300$$ in this post, by what factor does a network predicting $$\epsilon$$ amplify the error at the highest-noise time step? And a network predicting $$v$$?

<details markdown="1">
<summary>Answers</summary>

1. `alpha_bars[0]` is $$\bar\alpha_1$$; the code index is always 1 smaller than the paper's $$t$$. `alpha_bars_prev[i]` is $$\bar\alpha_{t-1}$$; at $$t = 1$$ the "previous step" is the clean image with $$\bar\alpha_0 = 1$$, which has no entry in the table, so a 1 has to be prepended.
2. PyTorch broadcasting aligns from the last dimension, so when `[B]` is multiplied directly with `[B, C, H, W]`, `B` is aligned with `W`. Usually this raises an error; but when `B == W` it does not, and each column of pixels is multiplied by the coefficient of a different image, silently giving a wrong result.
3. $$x_{100} = 0.844 \times 0.6 + 0.537 \times (-1.2) = -0.138$$; $$\hat x_0 = (-0.138 - 0.537 \times (-1.1)) / 0.844 = 0.536$$.
4. The network has to learn to denoise at all noise levels. Each image drawing its own $$t$$ lets one forward pass cover many noise levels, with lower gradient variance.
5. The target then has nothing to do with the input $$x_t$$, the network has nothing to predict, and the loss cannot go down (it stays near the noise variance of 1).
6. $$T$$ is the total number of steps (300 in this post), and `time_dim` is the length of the vector each $$t$$ is encoded into (128 in this post). The sinusoidal encoding uses different frequencies to tell "roughly early or late" and adjacent steps apart; concatenating $$t$$ directly as a scalar usually works worse for image networks.
7. It is the variance $$\tilde\beta_t$$ and needs a square root before being multiplied by the random noise $$z$$. The output of the last step is the generated result, and $$\tilde\beta_1 = 0$$, so the mean is taken directly.
8. The training objective of DDPM uses only the marginal distribution $$q(x_t \mid x_0)$$; DDIM constructs a reverse process with the same marginals that can skip steps, so the network can be reused directly. In this post, 50-step DDIM has about the same quality as 300-step DDPM and is about 6 times faster.
9. $$w = 1$$ uses only the conditional prediction, i.e. plain conditional generation. The paper writes $$(1+w')\epsilon_c - w'\epsilon_u$$, so $$w = 1 + w'$$: the paper's $$w' = 0$$ corresponds to $$w = 1$$ in this post.
10. When predicting $$\epsilon$$, the error of $$\hat x_0$$ is amplified by $$s_t / a_t$$; at $$t = T$$, $$a_T \approx 0.22$$ and $$s_T \approx 0.98$$, about 4.5 times. When predicting $$v$$ the coefficient is $$s_t \le 1$$, so there is no amplification.

</details>

## 14. Key takeaways

- **Why can $$x_t$$ be obtained from $$x_0$$ in one step?** Each step is linear Gaussian, a linear combination of Gaussians is still Gaussian, the mean coefficients multiply up to $$\sqrt{\bar\alpha_t}$$, and the variances merge into $$1-\bar\alpha_t$$ (derivation in [the diffusion models post, Section 3.2](/deep-learning/en/diffusion-study/#32-the-closed-form-at-any-time)).
- **Does the forward process have learnable parameters?** No, $$\beta_t$$ is fixed in advance. Learning happens only in the reverse process, that is, in the network that predicts the noise.
- **Why normalize the data to $$[-1, 1]$$?** To match the scale of standard Gaussian noise, so that the variance of $$x_t$$ stays around 1; it also makes $$x_T$$ close to $$\mathcal{N}(0, I)$$, giving sampling a reasonable starting point.
- **Why does each image draw its own $$t$$ in training?** One forward pass covers several noise levels, with lower gradient variance. In the implementation, mind the `[B] → [B, 1, 1, 1]` broadcast.
- **What does the choice of $$T$$ affect?** If $$T$$ is too small, the last step keeps too much residual signal and the sampling start is inconsistent with the training distribution; if $$T$$ is large, sampling takes many steps and is slow (methods such as DDIM exist to solve this).
- **How is the time step given to the network?** First turn the integer $$t$$ into a $$d$$-dimensional vector with a sinusoidal encoding, pass it through an MLP, and in each residual block project it to `[B, C, 1, 1]` and add it to the feature map. Feeding $$t$$ directly as one scalar channel usually works worse, since the network can hardly tell adjacent time steps apart (the 2-D toy example in [the diffusion models post](/deep-learning/en/diffusion-study/#52-a-small-runnable-example) does this and it is enough there).
- **Why is the training objective so simple?** After simplifying the ELBO (see [the math foundations post, Section 9.2](/deep-learning/en/math-foundation/#92-the-evidence-lower-bound-elbo)), every step becomes an MSE on the predicted noise. Training does not walk the Markov chain, and $$x_t$$ for any $$t$$ can be built in one step.
- **Why does sampling have to go step by step?** The network has only learned to "remove a little noise at noise level $$t$$". DDPM also adds a little random noise back at each step (except the last), so it must run all $$T$$ steps.
- **Why can DDIM skip steps?** It shares the same trained network with DDPM and only switches to a non-Markovian reverse process: first estimate $$\hat x_0$$, then jump directly to any earlier time step. At $$\eta = 0$$ it is fully deterministic, and the same initial noise always gives the same image.
- **What does CFG cost?** In training you only replace the label with the null class with 10% probability; in sampling each step needs two network passes (conditional and unconditional), halving the speed, in exchange for stronger class consistency.
- **Which of $$\epsilon$$, $$x_0$$, $$v$$ to choose?** The three can be converted into one another, and the second half of the sampler is shared. The difference is how much the network error is amplified when it reaches $$\hat x_0$$: $$\epsilon$$ amplifies it by $$1/\sqrt{\bar\alpha_t}$$ at the high-noise end, and $$v$$ never amplifies it.
- **Pitfalls**: the code index is 1 smaller than the paper's $$t$$; the `[B]` coefficients must become `[B, 1, 1, 1]` before multiplying; the loss target must be the noise used to produce $$x_t$$; `posterior_variance` is a variance and needs a square root; the $$w$$ of CFG differs by 1 from the paper's $$(1+w)$$ convention.
