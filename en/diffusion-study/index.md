---
date: 2026-11-04 21:54:00 -0800
tags: [Diffusion, DDPM, Math]
keywords: >-
  Diffusion models, DDPM, forward process, reverse process, Markov chain, ELBO, KL divergence, posterior q(x_{t-1}|x_t,x_0), noise prediction, beta schedule, training loss, sampling.
summary: >-
  Derivation of diffusion models (DDPM): how the forward process adds noise step by step and has a closed form at any time, why the reverse process can be approximated by a Gaussian, two decompositions of the ELBO, the posterior mean and variance of one reverse step given x₀, and why the loss simplifies to noise-prediction MSE. Plus beta schedules, training and sampling algorithms, a runnable 2-D example and a summary table.
layout: note
lang: en
title: "Diffusion models from first principles: forward noising, reverse denoising and the ELBO"
description: "Diffusion models and DDPM from first principles: forward process, closed form q(x_t|x_0), reverse process, two ELBO decompositions, posterior mean and variance, the simplified noise-prediction loss, beta schedules, training and sampling."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Diffusion models from first principles: forward noising, reverse denoising and the ELBO

Diffusion models are currently the mainstream approach to image and video generation; Stable Diffusion (see [the Stable Diffusion post](/deep-learning/en/stable-diffusion/)), DALL·E 2/3, Sora and others are all built on them. The idea is to first define a **fixed** noising process that turns a real image into pure Gaussian noise step by step, and then train a neural network to learn the **reverse** denoising process. To generate, we start from pure noise and call this network repeatedly to denoise, which gives a new image.

This post covers the principles of diffusion models, and is the most complete treatment of the DDPM derivation on this site (the closed-form $$q(x_t \mid x_0)$$, the mean and variance of the posterior, the ELBO). The layout of the sections is in [Section 0](#0-roadmap).

For a complete PyTorch implementation (U-Net, training, sampling, experiments on FashionMNIST) see [the DDPM post](/deep-learning/en/ddpm-from-scratch/); for few-step sampling see [the DDIM post](/deep-learning/en/ddim/).

## References

This post mainly follows the DDPM paper [1] and Lilian Weng's survey blog [3]; for the details of the derivation see [4][5]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] The main DDPM paper**: Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. [arxiv.org/abs/2006.11239](https://arxiv.org/abs/2006.11239). The parameterization of the forward process, the simplified loss $$L_\text{simple}$$ and the training and sampling algorithms all come from this paper.
- <a id="ref-2"></a>**[2] The starting point of diffusion models**: Sohl-Dickstein et al. *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*. ICML 2015. [arxiv.org/abs/1503.03585](https://arxiv.org/abs/1503.03585). The first diffusion probabilistic model (DPM) built on "add noise step by step and learn the reverse process".
- <a id="ref-3"></a>**[3] The clearest survey blog**: Lilian Weng. [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) 2021. A complete derivation; most of the formulas in [Section 3](#3-the-forward-process-adding-noise-step-by-step) and [Section 4](#4-the-reverse-process-and-the-training-objective) can be checked against it.
- <a id="ref-4"></a>**[4] The most detailed long-form derivation**: Calvin Luo. *Understanding Diffusion Models: A Unified Perspective*. 2022. [arxiv.org/abs/2208.11970](https://arxiv.org/abs/2208.11970). The two decompositions of the ELBO ([Section 4.2](#42-the-evidence-lower-bound-elbo)) follow the approach of this paper.
- <a id="ref-5"></a>**[5] Introductory tutorials**: LearnOpenCV. [An In-Depth Guide to Denoising Diffusion Probabilistic Models](https://learnopencv.com/denoising-diffusion-probabilistic-models/); and Kemal Erdem. [Step by Step Visual Introduction to Diffusion Models](https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models). The former covers the motivation and the overall flow, and the latter illustrates every step with figures and the final formulas; it is a good place to start.
- <a id="ref-6"></a>**[6] A derivation in Chinese**: Zhenhu Zhang. [Diffusion probabilistic models (in Chinese)](https://www.zhangzhenhu.com/aigc/%E6%89%A9%E6%95%A3%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B.html). The most detailed formula derivation in Chinese; some of the statements about the forward and reverse processes in [Section 1.1](#11-what-a-diffusion-model-does) follow it.
- <a id="ref-7"></a>**[7] Improved DDPM**: Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021. [arxiv.org/abs/2102.09672](https://arxiv.org/abs/2102.09672). The cosine noise schedule ([Section 3.5](#35-choosing-the-noise-schedule)) and learned reverse variances ([Section 4.4](#44-from-kl-to-predicting-the-noise)) come from this paper.

Suggested reading order: start with [5] to build intuition, then read this post or [3] to follow the derivation, use [4] to look up derivation details, and finally read [1] and the code of [the DDPM post](/deep-learning/en/ddpm-from-scratch/).

## 0. Roadmap

The whole post revolves around four questions: how the forward noising is defined, why the reverse denoising can be learned, where the training objective comes from, and how to train and sample.

| Section | Content | Key points |
|---|---|---|
| 1 | Background | The coefficients and the loss in the code need a derivation to explain them; the main line: forward closed form → Gaussian approximation of one reverse step → ELBO → posterior given $$x_0$$ → predicting the noise |
| 2 | Notation | $$t$$ is numbered from 1, $$T = 1000$$; the single-step noise $$\epsilon_t$$ differs from the merged noise $$\epsilon$$ |
| 3 | The forward process: adding noise step by step | One step is $$\sqrt{\alpha_t}\,x_{t-1}$$ plus noise; the closed form $$q(x_t \mid x_0)$$ gives any $$x_t$$ in one step during training; a one-pixel worked example with code that checks it; the coefficients have square roots to preserve the variance; the choice of noise schedule |
| 4 | The reverse process and the training objective | For small steps one reverse step is approximately Gaussian; two decompositions of the ELBO derived from maximum likelihood (see [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-maximum-likelihood-estimation)); the mean and variance of the posterior $$q(x_{t-1} \mid x_t, x_0)$$; simplification to the noise-prediction MSE |
| 5 | Training and sampling | Algorithms 1 and 2 of DDPM; each step removes only about 0.6% to 2% of the noise estimate; a runnable 2-D example |
| 6–8 | Summary, self-check, key takeaways | |

### Prerequisites

The derivation only uses basic probability, and the facts below come up again and again; for more detailed derivations see [the math foundations post](/deep-learning/en/math-foundation/). The ELBO in [Section 4.2](#42-the-evidence-lower-bound-elbo) follows the same idea as the derivation for [the VAE](/deep-learning/en/generative-models-1-vae/); having read the VAE post makes it easier, but it is not required.

**1. The Gaussian distribution and reparameterization** (see [the math foundations post, Section 4.3](/deep-learning/en/math-foundation/#43-reparameterization))**.** If $$x \sim \mathcal{N}(\mu, \sigma^2 I)$$, it can be written as

$$
x = \mu + \sigma \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).
$$

So "sampling from a distribution" becomes "applying a deterministic linear transformation to standard noise".

**2. Scaling of the variance.** $$\mathrm{Var}(a x) = a^2 \mathrm{Var}(x)$$; the variance of a sum of independent variables is the sum of the variances.

**3. Bayes' rule.** $$p(a \mid b) = \dfrac{p(b \mid a)\,p(a)}{p(b)}$$, and with an extra condition $$c$$ it still holds: $$p(a \mid b, c) = \dfrac{p(b \mid a, c)\,p(a \mid c)}{p(b \mid c)}$$.

**4. Markov chains** (see [the math foundations post, Section 2.5](/deep-learning/en/math-foundation/#25-markov-chains))**.** If $$x_t$$ depends only on $$x_{t-1}$$, the joint distribution can be written as a product of conditional distributions of adjacent steps: $$q(x_{0:T}) = q(x_0)\prod_{t=1}^{T} q(x_t \mid x_{t-1})$$. Here $$x_{0:T}$$ is shorthand for $$x_0, x_1, \dots, x_T$$.

**5. KL divergence** (see [the math foundations post, Section 6.2](/deep-learning/en/math-foundation/#62-kl-divergence))**.** It measures the difference between two distributions $$q$$ and $$p$$, $$\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q}\big[\log \frac{q}{p}\big] \ge 0$$, and is 0 when the two are equal. The KL between two Gaussians has a closed form, which we give in [Section 4.4](#44-from-kl-to-predicting-the-noise) where it is needed.

## 1. Background

This chapter derives nothing; it only explains which questions the derivation answers and what its main line is. The intuition of diffusion models, "add noise, then learn to remove it", is already covered in [the DDPM from scratch post, Section 1](/deep-learning/en/ddpm-from-scratch/#1-background), so here we only recap it briefly and focus on the theory side.

### 1.1 What a diffusion model does

A $$256 \times 256$$ color image can be seen as a point in a space of $$256 \times 256 \times 3 \approx 200{,}000$$ dimensions. In this huge space, the vast majority of points are just messy noise, and the images that "look like a sunflower" occupy only a tiny region.

<figure><img src="/deep-learning/assets/diffusion-study/sunflower-example.png" alt="A photo of a sunflower"><figcaption>A 500×400 color photo is a point in a space of 600,000 dimensions; all the points that "look like a sunflower" occupy only a tiny region of this space. An example photo, original source not recorded.</figcaption></figure>

We can regard real images as samples drawn from some unknown distribution $$p_\text{data}(x)$$. What a **generative model** does is to learn, from a set of samples $$x^{(1)}, \dots, x^{(N)}$$ alone, a model $$p_\theta(x) \approx p_\text{data}(x)$$ that can be sampled from, where $$\theta$$ are the network parameters. The distribution is extremely complex and has no analytic form; having a network turn random noise into an image in one step (what GANs and VAEs do) runs into its own difficulties, see [the DDPM from scratch post, Section 1.2](/deep-learning/en/ddpm-from-scratch/#12-why-one-step-generation-is-hard).

Diffusion models take a different route: they consist of two Markov chains running in opposite directions [[1]](#ref-1):

- **The forward process (forward / diffusion process)**: $$x_0 \to x_1 \to \dots \to x_T$$. Starting from a real image $$x_0$$, each step adds a little Gaussian noise to the previous one, and after $$T$$ steps we have pure noise $$x_T$$. Each step is denoted $$q(x_t \mid x_{t-1})$$; it is fixed by hand and has **no trainable parameters**.
- **The reverse process**: $$x_T \to x_{T-1} \to \dots \to x_0$$, where each step removes a little noise, denoted $$p_\theta(x_{t-1} \mid x_t)$$, and is learned by a neural network. Generating a new image means running the reverse process from a random noise image, so it is also called the **sampling process**.

<figure><img src="/deep-learning/assets/diffusion-study/ddpm-markov-chain.png" alt="The forward and reverse Markov chains of DDPM"><figcaption>The two Markov chains of DDPM. The arrows labeled q(x_t | x_{t-1}) go from left to right and are the forward noising; the arrows labeled p(x_{t-1} | x_t) go from right to left and are the reverse denoising (the subscript θ is omitted in the figure). The three images below are x₀, some intermediate x_t and x_T. Source: Figure 2 of DDPM [1].</figcaption></figure>

Why splitting the job into many small steps makes it easy to learn, and why training comes with a ready-made "right answer", is explained in [the DDPM from scratch post, Section 1.3](/deep-learning/en/ddpm-from-scratch/#13-the-core-idea-reversing-adding-noise) with the analogy of ink spreading in water; we do not repeat it here.

### 1.2 Why derive anything

If you have read the code of [the DDPM post](/deep-learning/en/ddpm-from-scratch/), you will have noticed that training takes only a few lines: take an original image $$x_0$$ and a random noise sample, use a formula with square roots to build the noisy image $$x_t$$ of step $$t$$ directly, let the network guess which noise was added, and score the guess with the mean squared error (MSE). In sampling, each step uses a coefficient computed from $$\beta_t$$ (the noise variance added in step $$t$$) to subtract part of the predicted noise from the current image, and then adds back a little random noise.

The code runs, but almost every line hides a "why":

- Why do the coefficients in the noising formula have square roots? ([Section 3.4](#34-why-these-coefficients))
- Noise is added one step at a time, so why can training jump from $$x_0$$ straight to any step $$x_t$$? ([Section 3.2](#32-the-closed-form-at-any-time))
- The point of a generative model is to make $$p_\theta$$ as close to $$p_\text{data}$$ as possible, that is, to maximize the likelihood of the real data; so why is what we finally train a "guess the noise" MSE, and how are the two related? ([Section 4.2](#42-the-evidence-lower-bound-elbo) to [Section 4.4](#44-from-kl-to-predicting-the-noise))
- Why does the network predict the noise rather than the clean image directly? ([Section 4.4](#44-from-kl-to-predicting-the-noise))
- Where do the coefficient used to subtract the noise in sampling and the size of the random noise added back at each step come from? ([Section 4.3](#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0), [Section 4.4](#44-from-kl-to-predicting-the-noise))

This post answers these questions one by one. Knowing the answers is not just about knowing why: quite a few later methods build directly on the formulas derived here. For example, the step-skipping sampler of [DDIM](/deep-learning/en/ddim/) uses the formula that estimates $$x_0$$ from $$x_t$$ in one step, and switching the network to predict $$x_0$$ or the velocity $$v$$ relies on the same formulas to convert between them.

### 1.3 The main line of the derivation

The whole derivation is a chain, and each step solves the problem left by the previous one:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 290" role="img" aria-label="Flow chart of the main line of the derivation">
  <defs><marker id="dfa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="15" y="45" width="160" height="76" rx="8" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="95" y="72" text-anchor="middle" style="font-weight:600">One forward step</text>
  <text x="95" y="93" text-anchor="middle" class="sm">shrink a bit, add noise</text>
  <text x="95" y="111" text-anchor="middle" class="sm">Section 3.1</text>
  <rect x="205" y="45" width="160" height="76" rx="8" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="285" y="72" text-anchor="middle" style="font-weight:600">Closed form q(x<tspan baseline-shift="sub" font-size="10">t</tspan>|x<tspan baseline-shift="sub" font-size="10">0</tspan>)</text>
  <text x="285" y="93" text-anchor="middle" class="sm">x<tspan baseline-shift="sub" font-size="9">t</tspan> from x₀ in one step</text>
  <text x="285" y="111" text-anchor="middle" class="sm">Section 3.2</text>
  <rect x="395" y="45" width="160" height="76" rx="8" fill="#fff1f0" stroke="#d92d20"/>
  <text x="475" y="72" text-anchor="middle" style="font-weight:600">One reverse step</text>
  <text x="475" y="93" text-anchor="middle" class="sm">a Gaussian p<tspan baseline-shift="sub" font-size="9">θ</tspan></text>
  <text x="475" y="111" text-anchor="middle" class="sm">Section 4.1</text>
  <rect x="585" y="45" width="160" height="76" rx="8" fill="#fff1f0" stroke="#d92d20"/>
  <text x="665" y="72" text-anchor="middle" style="font-weight:600">Training objective</text>
  <text x="665" y="93" text-anchor="middle" class="sm">likelihood → ELBO</text>
  <text x="665" y="111" text-anchor="middle" class="sm">Section 4.2</text>
  <line x1="175" y1="83" x2="203" y2="83" stroke="#475467" marker-end="url(#dfa)"/>
  <line x1="365" y1="83" x2="393" y2="83" stroke="#475467" marker-end="url(#dfa)"/>
  <line x1="555" y1="83" x2="583" y2="83" stroke="#475467" marker-end="url(#dfa)"/>
  <path d="M665,121 L665,152 L95,152 L95,183" fill="none" stroke="#475467" marker-end="url(#dfa)"/>
  <rect x="15" y="185" width="160" height="76" rx="8" fill="#fff1f0" stroke="#d92d20"/>
  <text x="95" y="212" text-anchor="middle" style="font-weight:600">q(x<tspan baseline-shift="sub" font-size="10">t−1</tspan> | x<tspan baseline-shift="sub" font-size="10">t</tspan>, x<tspan baseline-shift="sub" font-size="10">0</tspan>)</text>
  <text x="95" y="233" text-anchor="middle" class="sm">answer key given x₀</text>
  <text x="95" y="251" text-anchor="middle" class="sm">Section 4.3</text>
  <rect x="205" y="185" width="160" height="76" rx="8" fill="#fff1f0" stroke="#d92d20"/>
  <text x="285" y="212" text-anchor="middle" style="font-weight:600">Simplify the KL</text>
  <text x="285" y="233" text-anchor="middle" class="sm">MSE on the noise</text>
  <text x="285" y="251" text-anchor="middle" class="sm">Section 4.4</text>
  <rect x="395" y="185" width="160" height="76" rx="8" fill="#f2f4f7" stroke="#475467"/>
  <text x="475" y="212" text-anchor="middle" style="font-weight:600">Train and sample</text>
  <text x="475" y="233" text-anchor="middle" class="sm">algorithms + a 2-D demo</text>
  <text x="475" y="251" text-anchor="middle" class="sm">Section 5</text>
  <line x1="175" y1="223" x2="203" y2="223" stroke="#475467" marker-end="url(#dfa)"/>
  <line x1="365" y1="223" x2="393" y2="223" stroke="#475467" marker-end="url(#dfa)"/>
  <text x="380" y="284" text-anchor="middle" class="sm">Blue: forward process (fixed, no parameters)   Red: reverse process and training objective   Gray: the final algorithms</text>
</svg>
<figcaption>The main line of the derivation. Each box is one result, and its last line is the section that derives it; an arrow means the later result uses the earlier one.</figcaption>
</figure>

1. **The forward process has a closed form.** Each noising step "shrinks the previous step a little and adds a little Gaussian noise". The noises of different steps are independent, and independent Gaussian noises can be merged into one, so no matter how many steps apart, $$x_t$$ can be written in one step from $$x_0$$ and a single noise sample. This is why training can draw a random $$t$$ and build $$x_t$$ directly.
2. **One reverse step is approximated by a Gaussian.** The true reverse step involves the whole data distribution and cannot be computed; but when the noise added at each step is small enough it is very close to a Gaussian, so we let the network produce a Gaussian $$p_\theta(x_{t-1} \mid x_t)$$ to approximate it.
3. **The ELBO replaces the likelihood.** Computing the log-likelihood of the data $$\log p_\theta(x_0)$$ directly requires integrating over all the intermediate steps $$x_1, \dots, x_T$$, which again cannot be done. As with the VAE, we maximize a computable lower bound instead, the evidence lower bound (ELBO); pushing the bound up pushes the likelihood up with it.
4. **Given $$x_0$$, one reverse step has an "answer key".** After splitting the ELBO in the right way, its main body becomes a series of comparisons: the reverse step produced by the network versus "the true reverse step when the original image $$x_0$$ is known", $$q(x_{t-1} \mid x_t, x_0)$$. The latter is exactly Gaussian, and both its mean and variance have closed forms.
5. **The comparison simplifies to guessing the noise.** Both Gaussians have fixed variances, so the comparison reduces to the difference of the means; and the only unknown in the mean of the "answer key" is the noise that was added, so the network only has to guess that noise, and the loss simplifies to an MSE on the noise.

Steps 4 and 5 can be pictured as a teacher grading homework. Whoever set the problem (the forward process) knows the original image $$x_0$$ and can compute exactly "where to step back to from $$x_t$$"; the student (the network) cannot see $$x_0$$, only the noisy $$x_t$$, and has to learn to give the same answer. The ELBO adds up "the gap between student and teacher" over all steps as the total score; after simplification it turns out that the two answers differ only in the term "the noise that was added", so grading only needs to check how well the noise was guessed.

Finally, [Section 5](#5-training-and-sampling) assembles these results into the training and sampling algorithms of DDPM and runs them end to end on a small 2-D example.

### 1.4 What it roughly amounts to

The common families of generative models take different approaches:

<figure><img src="/deep-learning/assets/diffusion-study/generative-model-families.png" alt="Structure comparison of GAN, VAE, normalizing flow and diffusion model"><figcaption>The structures of four families of generative models: GAN, VAE, normalizing flow and diffusion model, from top to bottom. The first three map between the data x and the latent z in one step, while a diffusion model splits this into many small steps x₀ → x₁ → … → z. Source: Lilian Weng [3].</figcaption></figure>

- **GAN**: the generator maps noise $$z$$ directly to an image and is trained adversarially against a discriminator; see [the GAN post](/deep-learning/en/generative-models-2-gan/).
- **VAE**: the encoder compresses $$x$$ into a latent $$z$$ and the decoder reconstructs it, trained by maximizing the evidence lower bound ELBO; see [the VAE post](/deep-learning/en/generative-models-1-vae/).
- **Normalizing flow**: a chain of invertible transformations turns the data distribution into a simple one, and generation runs it in reverse.
- **Diffusion model**: it splits "data → noise" into many small steps, each adding only a little noise; the network only has to learn the simple task of "removing a little noise", and doing this many times gets us from noise to data.

From the point of view of the derivation, diffusion models are closest to VAEs: both can be seen as "encode to a latent, then decode back", and both are trained on an ELBO. The differences are: the "encoder" of a diffusion model (the noising process) is fixed and has no parameters; the latents $$x_1, \dots, x_T$$ have the same size as the original image; and both encoding and decoding are split into many steps. So the derivation in [Section 4.2](#42-the-evidence-lower-bound-elbo) follows the same idea as the ELBO derivation of the VAE, except that the VAE's ELBO splits into two terms, reconstruction and KL, while the diffusion model's splits into $$T + 1$$ terms.

### 1.5 What you should know after this chapter

The coefficients and the MSE loss in diffusion-model code can all be derived step by step from "maximize the likelihood of the real data". The main line of the derivation is: the forward process has a closed form → one reverse step is approximated by a Gaussian → the ELBO replaces the likelihood → the posterior given $$x_0$$ provides the "answer key" for each step → comparing against the answer key simplifies to an MSE on the predicted noise.

The later chapters follow this line: [Section 2](#2-notation) fixes the notation; [Section 3](#3-the-forward-process-adding-noise-step-by-step) is the forward process, including the closed form, a one-pixel worked example with code that checks it, why the coefficients have square roots, and the choice of noise schedule; [Section 4](#4-the-reverse-process-and-the-training-objective) is the reverse process and the training objective, covering the Gaussian approximation, the two decompositions of the ELBO, the mean and variance of the posterior, and the simplification to predicting the noise; [Section 5](#5-training-and-sampling) is the training and sampling algorithms and a small runnable 2-D example.

## 2. Notation

This post follows the notation of the DDPM paper [[1]](#ref-1), which is also the default notation across this site. The code-variable column corresponds to the small example of [Section 5.2](#52-a-small-runnable-example).

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$T$$ | Total number of steps. The derivations and numbers in this post use $$T = 1000$$ as in DDPM; the small example of Section 5.2 uses 200; the experiments starting from [the DDPM post](/deep-learning/en/ddpm-from-scratch/) use $$T = 300$$ | `T` | scalar |
| $$t \in \{1, \dots, T\}$$ | Time step, numbered from 1; $$t = 0$$ denotes the original image $$x_0$$ | `t`, `i` (0-based index, equal to $$t-1$$) | `(N,)` |
| $$x_0$$ | The original image (real data) | `x0` | `(N, 2)` |
| $$x_t$$ | The noisy sample at step $$t$$; $$x_{0:T}$$ is shorthand for $$x_0, \dots, x_T$$ | `x_t` | `(N, 2)` |
| $$\beta_t$$ | The noise variance added in forward step $$t$$ (the noise schedule) | `betas[t-1]` | `(T,)` |
| $$\alpha_t = 1 - \beta_t$$ | The fraction of signal kept in one step | `alphas[t-1]` | `(T,)` |
| $$\bar\alpha_t = \prod_{i=1}^{t} \alpha_i$$ | The cumulative fraction of signal kept, with the convention $$\bar\alpha_0 = 1$$ | `alpha_bars[t-1]` | `(T,)` |
| $$\epsilon_t$$ | The standard Gaussian noise newly added in forward step $$t$$ (from $$x_{t-1}$$ to $$x_t$$), independent across steps | none | |
| $$\epsilon$$ | The merged noise in the closed form $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$, and also the target the network predicts | `eps` | `(N, 2)` |
| $$\epsilon_\theta(x_t, t)$$ | The noise predicted by the network | `model(x_t, t)` | `(N, 2)` |
| $$q(\cdot)$$, $$p_\theta(\cdot)$$ | The forward process (fixed, no parameters) and the reverse process (the network) | none | |
| $$\tilde\mu_t,\ \tilde\beta_t$$ | The mean and variance of the posterior $$q(x_{t-1} \mid x_t, x_0)$$ of one reverse step given $$x_0$$ ([Section 4.3](#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0)) | none | |
| $$\mu_\theta,\ \sigma_t^2$$ | The mean and variance of one reverse step $$p_\theta(x_{t-1} \mid x_t)$$ of the network. $$\sigma_t^2$$ is the **variance**, is not learned, and is taken as $$\beta_t$$ or $$\tilde\beta_t$$ | `mean`, `betas[i]` (the small example takes $$\sigma_t^2 = \beta_t$$) | |
| $$z$$ | The fresh standard Gaussian noise drawn at each sampling step | `z` | `(N, 2)` |

Here $$N$$ is the batch size and the data of the small example are 2-D points; the shape of image data is $$[B, C, H, W]$$. The $$x = \mu + \sigma\epsilon$$ in the Prerequisites is the general form of reparameterization, where $$\sigma$$ is the standard deviation of an arbitrary Gaussian and has nothing to do with the $$\sigma_t$$ of the reverse process.

## 3. The forward process: adding noise step by step

### 3.1 The single-step definition

DDPM defines each step as a linear Gaussian transformation [[1]](#ref-1):

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\ \sqrt{1 - \beta_t}\, x_{t-1},\ \beta_t I\big),
$$

which, written in the sampling form with reparameterization, is

$$
x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, I).
$$

- $$\beta_t \in (0, 1)$$ is the variance of the noise added in step $$t$$; it is a hyperparameter set by hand, called the **noise schedule**. It usually increases with $$t$$: less noise early, more noise later. DDPM uses $$T = 1000$$ with $$\beta_t$$ increasing linearly from $$10^{-4}$$ to $$0.02$$.
- The mean $$\sqrt{1 - \beta_t}\, x_{t-1}$$ is the previous step scaled down, and the variance $$\beta_t$$ does not depend on $$x_{t-1}$$.

For brevity, define

$$
\alpha_t = 1 - \beta_t, \qquad \bar\alpha_t = \prod_{i=1}^{t} \alpha_i .
$$

$$\bar\alpha_t$$ is the cumulative product, decreasing monotonically from $$\bar\alpha_1 \approx 1$$ to $$\bar\alpha_T \approx 0$$.

### 3.2 The closed form at any time

The forward process has an important property: **there is no need to iterate step by step; any $$x_t$$ can be computed directly from $$x_0$$** [[1]](#ref-1)[[3]](#ref-3). The derivation needs just one property of Gaussians: **the sum of independent Gaussians is Gaussian, and the variances add.** If $$\epsilon_1, \epsilon_2 \sim \mathcal{N}(0, I)$$ are independent, then

$$
a\,\epsilon_1 + b\,\epsilon_2 \sim \mathcal{N}\big(0, (a^2 + b^2) I\big),
$$

that is, it is equivalent to a single noise $$\sqrt{a^2 + b^2}\,\epsilon$$. Substituting the single-step formula repeatedly:

$$
\begin{aligned}
x_t &= \sqrt{\alpha_t}\, x_{t-1} + \sqrt{1 - \alpha_t}\, \epsilon_{t} \\
&= \sqrt{\alpha_t}\big(\sqrt{\alpha_{t-1}}\, x_{t-2} + \sqrt{1 - \alpha_{t-1}}\, \epsilon_{t-1}\big) + \sqrt{1 - \alpha_t}\, \epsilon_{t} \\
&= \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \underbrace{\sqrt{\alpha_t (1 - \alpha_{t-1})}\, \epsilon_{t-1} + \sqrt{1 - \alpha_t}\, \epsilon_{t}}_{\text{sum of two independent Gaussians}} \\
&= \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \sqrt{1 - \alpha_t \alpha_{t-1}}\, \bar\epsilon \\
&= \dots \\
&= \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon .
\end{aligned}
$$

From line 3 to line 4 we used exactly this property: the sum of the variances of the two noise terms is $$\alpha_t(1 - \alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t \alpha_{t-1}$$, and they merge into one noise $$\bar\epsilon$$. Continuing the expansion down to $$x_0$$, the pattern of the coefficients stays the same. Therefore

$$
\boxed{\ q(x_t \mid x_0) = \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I\big), \qquad x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon\ }
$$

This formula is the basis of training: during training we draw a random $$t$$ and construct $$x_t$$ directly with it, without running through the previous $$t-1$$ steps. $$\sqrt{\bar\alpha_t}$$ is called the signal coefficient and $$\sqrt{1 - \bar\alpha_t}$$ the noise coefficient, and the sum of their squares is always 1.

The figure below illustrates the step-by-step noising: each step adds a fresh Gaussian noise to the output of the previous step, which becomes the input of the next step, and after a few steps the information of the original image is drowned in noise.

<figure><img src="/deep-learning/assets/diffusion-study/forward-process-steps.png" alt="Illustration of step-by-step noising in the forward process"><figcaption>A few steps of the forward process. For the demonstration the figure uses only 10 steps, counted from t = 0 up to t = 10 (the "t = 0" panel in the figure is already the first noising), which differs from the convention of this post: here x₀ is the original image, the first noising gives x₁, and DDPM uses T = 1000. Source: Kemal Erdem [5].</figcaption></figure>

<div class="note-callout" markdown="1">
**Summary of the forward process**

$$
\begin{aligned}
q(x_t \mid x_{t-1}) &= \mathcal{N}\big(x_t;\ \sqrt{\alpha_t}\, x_{t-1},\ (1 - \alpha_t) I\big) \\
q(x_t \mid x_0) &= \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I\big) \\
x_t &= \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) \\
\alpha_t &= 1 - \beta_t, \qquad \bar\alpha_t = \textstyle\prod_{i=1}^{t} \alpha_i
\end{aligned}
$$

</div>

### 3.3 Worked example: adding noise to one pixel

Let us run step-by-step noising and the closed form above on the actual numbers of one pixel. After normalizing an image to $$[-1, 1]$$, take one pixel value $$x_0 = 0.6$$ (the same pixel as in the worked examples of [the DDPM post](/deep-learning/en/ddpm-from-scratch/) and [the DDIM post](/deep-learning/en/ddim/)). Let $$\beta = 0.1$$ at every step (in real models $$\beta_t$$ is much smaller; here it is only to make the change visible), and at each step do

$$
x_t = \sqrt{1 - \beta}\, x_{t-1} + \sqrt{\beta}\, \epsilon_t .
$$

If the noises in one sample are $$\epsilon_1 = 0.5,\ \epsilon_2 = -1.2,\ \epsilon_3 = 0.3$$ in turn, then ($$\sqrt{0.9} = 0.949$$, $$\sqrt{0.1} = 0.316$$, and the results are computed from the unrounded intermediate values)

| Step | Computation | Result |
|---|---|---|
| $$x_1$$ | $$0.949 \times 0.6 + 0.316 \times 0.5$$ | 0.727 |
| $$x_2$$ | $$0.949 \times 0.727 - 0.316 \times 1.2$$ | 0.311 |
| $$x_3$$ | $$0.949 \times 0.311 + 0.316 \times 0.3$$ | 0.389 |

The coefficient in front of the original signal 0.6 is multiplied by 0.949 at every step, leaving $$0.949^3 \approx 0.854$$ after three steps; the variance of the noise accumulates step by step and is $$1 - 0.9^3 = 0.271$$ after three steps. These are exactly the two coefficients of the closed form at $$\bar\alpha_3 = 0.9^3 = 0.729$$: $$\sqrt{\bar\alpha_3} \approx 0.854$$ and $$1 - \bar\alpha_3 = 0.271$$. So if we treat the noises of the three steps as random variables, $$x_3$$ follows $$\mathcal{N}(0.854 \times 0.6,\ 0.271) = \mathcal{N}(0.512,\ 0.271)$$, which can be written in a single step: $$x_3 = 0.854 \times 0.6 + \sqrt{0.271}\,\epsilon$$. For example, when the merged noise happens to be $$\epsilon = -1.2$$, $$x_3 = 0.512 + 0.521 \times (-1.2) = -0.112$$. With enough steps the coefficient of the original signal tends to 0 and the noise variance tends to 1, so $$x_T$$ becomes standard Gaussian noise.

**Checking it in code.** The few lines below (using only the Python standard library) first add noise step by step following the table above, and then repeat the three noising steps 200,000 times to check whether the mean and variance of $$x_3$$ agree with the closed form:

```python
import math
import random

random.seed(0)
beta, x0 = 0.1, 0.6

# the three steps in the table: the noises are 0.5, -1.2, 0.3 in turn
x = x0
for eps in [0.5, -1.2, 0.3]:
    x = math.sqrt(1 - beta) * x + math.sqrt(beta) * eps
print(f"x_3 = {x:.3f}")                                  # 0.389

# repeat many times: the mean and variance of x_3 agree with the closed form
def forward(x0, steps):
    x = x0
    for _ in range(steps):
        x = math.sqrt(1 - beta) * x + math.sqrt(beta) * random.gauss(0, 1)
    return x

xs = [forward(x0, 3) for _ in range(200_000)]
mean = sum(xs) / len(xs)
var = sum((v - mean) ** 2 for v in xs) / len(xs)
abar = (1 - beta) ** 3
print(f"simulated: mean {mean:.3f}, variance {var:.3f}")            # about 0.512, 0.271
print(f"closed form: mean {math.sqrt(abar) * x0:.3f}, variance {1 - abar:.3f}")  # 0.512, 0.271
```

### 3.4 Why these coefficients

**Why is there a coefficient smaller than 1 in front of $$x_{t-1}$$?** We want $$x_T$$ to be independent of the original image after $$T$$ steps and to follow the standard Gaussian $$\mathcal{N}(0, I)$$, so that generation can start from a standard Gaussian. Only if every step shrinks the previous one a little does the component of the original image, $$\sqrt{\bar\alpha_t}\, x_0$$, gradually tend to 0 as $$t$$ grows.

**Why is the coefficient $$\sqrt{1 - \beta_t}$$ rather than $$1 - \beta_t$$?** To keep the variance unchanged (variance preserving). Suppose the variance of $$x_{t-1}$$ is 1 (approximately true after normalizing the data), then

$$
\mathrm{Var}(x_t) = (1 - \beta_t)\,\mathrm{Var}(x_{t-1}) + \beta_t = 1 - \beta_t + \beta_t = 1 .
$$

The variance is 1 at every step, and finally $$x_T$$ is exactly a standard Gaussian with variance 1. If we drop the square root and write $$x_t = (1 - \beta_t)\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$, the variance becomes $$(1 - \beta_t)^2 + \beta_t < 1$$, shrinking at every step. Computing it with DDPM's linear schedule, after 1000 steps the variance is only about 0.50, so $$x_T$$ is no longer a standard Gaussian and does not match the sampling starting point $$\mathcal{N}(0, I)$$. At the same time the signal coefficient changes from $$\sqrt{\bar\alpha_t}$$ to $$\bar\alpha_t$$: for example, when $$\bar\alpha_t = 0.01$$ the signal coefficient with the square root is 0.1, and without it only 0.01; the information of the original image disappears too fast, and for most of the later time steps only noise is left, with very little signal to learn from.

### 3.5 Choosing the noise schedule

The $$\beta_t$$ of DDPM takes $$T = 1000$$ values spaced linearly and evenly over $$[10^{-4}, 0.02]$$ [[1]](#ref-1):

```python
import torch

T = 1000
betas = torch.linspace(1e-4, 0.02, T)          # beta_1 ... beta_T (code indices 0 ... T-1)
alphas = 1.0 - betas                            # alpha_t
alpha_bars = torch.cumprod(alphas, dim=0)       # bar alpha_t
```

Stable Diffusion uses another form, called scaled linear: take values linearly in $$\sqrt{\beta}$$ and then square them.

```python
beta_start, beta_end, T = 0.00085, 0.012, 1000
betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T, dtype=torch.float64) ** 2
```

The two end values stay the same, and in between $$\beta_t$$ is a quadratic function of $$t$$: it grows slowly early and quickly late, that is, less noise is added at each early step and the details of the original image are preserved longer. The figure below compares the two curves on $$[0.00085, 0.012]$$:

<figure><img src="/deep-learning/assets/diffusion-study/beta-schedule-linear-vs-scaled.png" alt="Comparison of the linear and scaled linear beta curves"><figcaption>Two ways to choose β_t on [0.00085, 0.012], with T = 1000. The orange line is the linear choice; the blue line, labeled "Non-linear Beta" in the legend, is the scaled linear schedule of the text (linear in √β, then squared). Both curves can be drawn with the two code snippets above; original source not recorded.</figcaption></figure>

Later, Improved DDPM [[7]](#ref-7) proposed the cosine noise schedule (the cosine schedule for the noise, which is not the same thing as the cosine schedule of the learning rate during training), which makes $$\bar\alpha_t$$ decrease smoothly from 1 to 0 along a $$\cos^2$$ curve and avoids the problem that the last few hundred steps of the linear schedule are almost entirely noise; Stable Diffusion 3, FLUX and others switch to the linear interpolation path of flow matching (see [the flow matching post](/deep-learning/en/flow-matching/)). The choice of schedule affects training efficiency and image quality but does not change the derivation in this post.

## 4. The reverse process and the training objective

### 4.1 Approximating the reverse process with a Gaussian

To go from $$x_T$$ to $$x_0$$ step by step during generation, we need the true reverse distribution $$q(x_{t-1} \mid x_t)$$. By Bayes' rule it equals $$q(x_t \mid x_{t-1})\, q(x_{t-1}) / q(x_t)$$, where $$q(x_{t-1})$$ and $$q(x_t)$$ require integrating over the whole data distribution and cannot be computed.

So we approximate it with a neural network. DDPM assumes that each reverse step is also Gaussian [[1]](#ref-1):

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big(x_{t-1};\ \mu_\theta(x_t, t),\ \Sigma_\theta(x_t, t)\big).
$$

The justification is that when the noise added at each step is small enough ($$\beta_t$$ is small), the true reverse distribution $$q(x_{t-1} \mid x_t)$$ is also very close to Gaussian [[2]](#ref-2). This is also why a diffusion model is split into many small steps: only with small steps is each reverse distribution simple.

The figure below shows this on 2-D data:

<figure><img src="/deep-learning/assets/diffusion-study/swiss-roll-forward-reverse.png" alt="Forward trajectory, reverse trajectory and drift direction on 2-D swiss-roll data"><figcaption>A diffusion model on 2-D swiss-roll data; the three columns are t = 0, T/2 and T. The first row is the forward process q(x_{0:T}), where the spiral gradually turns into noise; the second row is the learned reverse process p_θ(x_{0:T}), which recovers the spiral from noise; the third row is the drift direction μ_θ(x_t, t) − x_t learned by the network. Source: Figure 1 of Sohl-Dickstein et al. [2].</figcaption></figure>

Chaining the steps together, the joint distributions of the forward and reverse processes are

$$
q(x_{0:T}) = q(x_0) \prod_{t=1}^{T} q(x_t \mid x_{t-1}), \qquad
p_\theta(x_{0:T}) = p(x_T) \prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t),
$$

where $$q(x_0)$$ is the real data distribution and $$p(x_T) = \mathcal{N}(0, I)$$ is the starting point of the reverse process. The ELBO in the next section starts from these two products.

### 4.2 The evidence lower bound ELBO

The training goal is to maximize the log-likelihood $$\log p_\theta(x_0)$$ of the data. Only $$x_0$$ is observed, and $$x_{1:T}$$ are all latent variables, so

$$
p_\theta(x_0) = \int p_\theta(x_{0:T})\, dx_{1:T} ,
$$

and this integral cannot be computed directly. As with [the VAE](/deep-learning/en/generative-models-1-vae/), we introduce the forward process $$q(x_{1:T} \mid x_0)$$ as the distribution of the latents and use Jensen's inequality to get a lower bound [[4]](#ref-4):

$$
\begin{aligned}
\log p_\theta(x_0)
&= \log \int q(x_{1:T} \mid x_0)\, \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\, dx_{1:T} \\
&= \log \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\Big] \\
&\ge \mathbb{E}_{q(x_{1:T} \mid x_0)}\Big[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\Big] \;=:\; \text{ELBO} .
\end{aligned}
$$

Line 3 uses Jensen's inequality: $$\log$$ is concave, so $$\log \mathbb{E}[X] \ge \mathbb{E}[\log X]$$. Maximizing the ELBO thus maximizes the likelihood indirectly. Next we expand the ELBO into several terms, and there are two ways to decompose it.

#### The first decomposition: by adjacent forward steps

Expand the two joint distributions as Markov chains:

$$
\begin{aligned}
\text{ELBO}
&= \mathbb{E}_{q}\Big[\log \frac{p(x_T) \prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t)}{\prod_{t=1}^{T} q(x_t \mid x_{t-1})}\Big] \\
&= \mathbb{E}_{q}\Big[\log \frac{p(x_T)\, p_\theta(x_0 \mid x_1) \prod_{t=1}^{T-1} p_\theta(x_t \mid x_{t+1})}{q(x_T \mid x_{T-1}) \prod_{t=1}^{T-1} q(x_t \mid x_{t-1})}\Big] \\
&= \mathbb{E}_{q}\big[\log p_\theta(x_0 \mid x_1)\big]
 + \mathbb{E}_{q}\Big[\log \frac{p(x_T)}{q(x_T \mid x_{T-1})}\Big]
 + \sum_{t=1}^{T-1} \mathbb{E}_{q}\Big[\log \frac{p_\theta(x_t \mid x_{t+1})}{q(x_t \mid x_{t-1})}\Big] \\
&= \underbrace{\mathbb{E}_{q(x_1 \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]}_{\text{reconstruction term}}
 - \underbrace{\mathbb{E}_{q(x_{T-1} \mid x_0)}\big[\mathrm{KL}\big(q(x_T \mid x_{T-1}) \,\Vert\, p(x_T)\big)\big]}_{\text{prior matching term}} \\
&\quad - \sum_{t=1}^{T-1} \underbrace{\mathbb{E}_{q(x_{t-1}, x_{t+1} \mid x_0)}\big[\mathrm{KL}\big(q(x_t \mid x_{t-1}) \,\Vert\, p_\theta(x_t \mid x_{t+1})\big)\big]}_{\text{consistency term}} .
\end{aligned}
$$

Line 2 pulls one term out of each of the numerator and denominator products, and shifts the index in the numerator from $$t-1$$ to $$t$$ so that the terms of the two products match one to one. Line 3 splits the $$\log$$ of a product into a sum and exchanges the sum and the expectation.

Line 4 narrows the range of each expectation from $$q(x_{1:T} \mid x_0)$$ to the variables actually used. Take the first term as an example: $$\log p_\theta(x_0 \mid x_1)$$ depends only on $$x_1$$, and when integrating over the other variables their probabilities sum to 1, so they can simply be integrated out (marginalized):

$$
\mathbb{E}_{q(x_{1:T} \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]
= \int q(x_1 \mid x_0) \log p_\theta(x_0 \mid x_1) \Big[\int q(x_{2:T} \mid x_1)\, dx_{2:T}\Big] dx_1
= \mathbb{E}_{q(x_1 \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big].
$$

The other two terms work the same way, and we write $$\mathbb{E}\big[\log \frac{p}{q}\big]$$ as $$-\mathrm{KL}(q \,\Vert\, p)$$.

This decomposition is intuitive, but it has a practical problem: the consistency term takes an expectation over **two** random variables, $$x_{t-1}$$ and $$x_{t+1}$$, so its Monte Carlo estimate (see [the math foundations post, Section 3.4](/deep-learning/en/math-foundation/#34-monte-carlo-estimation)) has high variance and training is unstable [[4]](#ref-4). What DDPM actually uses is the second decomposition below.

#### The second decomposition: conditioning on $$x_0$$

The key step is to use the Markov property with $$x_0$$ as an extra condition, and then use Bayes' rule to "flip" a single forward step:

$$
q(x_t \mid x_{t-1}) = q(x_t \mid x_{t-1}, x_0) = \frac{q(x_{t-1} \mid x_t, x_0)\; q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)} .
$$

Substituting into the ELBO takes three steps [[1]](#ref-1)[[4]](#ref-4).

**Step 1: pull out the $$t = 1$$ term.** For $$t = 1$$ the denominator on the right-hand side above is $$q(x_0 \mid x_0)$$, which is meaningless, so we substitute only for $$t \ge 2$$. First take the $$t = 1$$ term out of the products in the numerator and denominator:

$$
\text{ELBO}
= \mathbb{E}_{q}\Big[\log \frac{p(x_T)\, p_\theta(x_0 \mid x_1) \prod_{t=2}^{T} p_\theta(x_{t-1} \mid x_t)}{q(x_1 \mid x_0) \prod_{t=2}^{T} q(x_t \mid x_{t-1})}\Big] .
$$

**Step 2: substitute Bayes' rule for the $$t \ge 2$$ terms.** The product in the denominator becomes a product of two products:

$$
\prod_{t=2}^{T} q(x_t \mid x_{t-1})
= \prod_{t=2}^{T} q(x_{t-1} \mid x_t, x_0) \cdot \prod_{t=2}^{T} \frac{q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)} .
$$

**Step 3: the products telescope.** In the second product, the numerator of each term equals the denominator of the next, so they cancel term by term and only the two ends remain:

$$
\prod_{t=2}^{T} \frac{q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)}
= \frac{q(x_2 \mid x_0)}{q(x_1 \mid x_0)} \cdot \frac{q(x_3 \mid x_0)}{q(x_2 \mid x_0)} \cdots \frac{q(x_T \mid x_0)}{q(x_{T-1} \mid x_0)}
= \frac{q(x_T \mid x_0)}{q(x_1 \mid x_0)} .
$$

The remaining $$1/q(x_1 \mid x_0)$$ then cancels the $$q(x_1 \mid x_0)$$ pulled out in Step 1, so the denominator is left with only $$q(x_T \mid x_0) \prod_{t=2}^{T} q(x_{t-1} \mid x_t, x_0)$$. Splitting the $$\log$$ of a product into a sum:

$$
\text{ELBO}
= \mathbb{E}_{q}\big[\log p_\theta(x_0 \mid x_1)\big]
+ \mathbb{E}_{q}\Big[\log \frac{p(x_T)}{q(x_T \mid x_0)}\Big]
+ \sum_{t=2}^{T} \mathbb{E}_{q}\Big[\log \frac{p_\theta(x_{t-1} \mid x_t)}{q(x_{t-1} \mid x_t, x_0)}\Big] .
$$

Finally, as in the first decomposition, we narrow each expectation to the variables used and write them as KLs. The third term involves $$x_t$$ and $$x_{t-1}$$; using $$q(x_t, x_{t-1} \mid x_0) = q(x_t \mid x_0)\, q(x_{t-1} \mid x_t, x_0)$$ we first take the expectation over $$x_{t-1}$$, which is exactly a KL. This gives

$$
\text{ELBO}
= \underbrace{\mathbb{E}_{q(x_1 \mid x_0)}\big[\log p_\theta(x_0 \mid x_1)\big]}_{-L_0\text{: reconstruction term}}
- \underbrace{\mathrm{KL}\big(q(x_T \mid x_0) \,\Vert\, p(x_T)\big)}_{L_T\text{: prior matching term}}
- \sum_{t=2}^{T} \underbrace{\mathbb{E}_{q(x_t \mid x_0)}\Big[\mathrm{KL}\big(q(x_{t-1} \mid x_t, x_0) \,\Vert\, p_\theta(x_{t-1} \mid x_t)\big)\Big]}_{L_{t-1}\text{: denoising matching term}} .
$$

The meaning of the three terms:

- **$$L_T$$** compares the end point of the forward process with the standard Gaussian; neither has trainable parameters, so it is a constant and is ignored in training.
- **$$L_{t-1}$$** asks the network's reverse step $$p_\theta(x_{t-1} \mid x_t)$$ to approximate "the true reverse step given $$x_0$$", $$q(x_{t-1} \mid x_t, x_0)$$. Now each term takes an expectation over only **one** random variable $$x_t$$, and $$x_t$$ can be sampled in one step with the closed form of [Section 3.2](#32-the-closed-form-at-any-time). This is the main body of training.
- **$$L_0$$** is the reconstruction term of the last step; DDPM handles it with a discrete decoder, and in the simplified loss it is merged with $$L_{t-1}$$ into the same form.

$$q(x_{t-1} \mid x_t)$$ cannot be computed, but $$q(x_{t-1} \mid x_t, x_0)$$ with the extra condition $$x_0$$ has a closed form, which is exactly why the second decomposition works. The next section derives it.

### 4.3 The mean and variance of the posterior $$q(x_{t-1} \mid x_t, x_0)$$

By the Bayes formula above, the three distributions on the right are all known and all Gaussian:

$$
q(x_{t-1} \mid x_t, x_0) = q(x_t \mid x_{t-1})\, \frac{q(x_{t-1} \mid x_0)}{q(x_t \mid x_0)} ,
$$

$$
q(x_t \mid x_{t-1}) = \mathcal{N}(\sqrt{\alpha_t}\, x_{t-1},\ \beta_t I), \quad
q(x_{t-1} \mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_{t-1}}\, x_0,\ (1 - \bar\alpha_{t-1}) I), \quad
q(x_t \mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I).
$$

A Gaussian density is $$\propto \exp\big(-\frac{(x - \mu)^2}{2\sigma^2}\big)$$, and multiplying and dividing the three means adding and subtracting the exponents ($$e^a e^b = e^{a+b}$$). Keeping only the terms that involve $$x_{t-1}$$ [[3]](#ref-3):

$$
\begin{aligned}
q(x_{t-1} \mid x_t, x_0)
&\propto \exp\Big(-\frac{1}{2}\Big(\frac{(x_t - \sqrt{\alpha_t}\, x_{t-1})^2}{\beta_t} + \frac{(x_{t-1} - \sqrt{\bar\alpha_{t-1}}\, x_0)^2}{1 - \bar\alpha_{t-1}} - \frac{(x_t - \sqrt{\bar\alpha_t}\, x_0)^2}{1 - \bar\alpha_t}\Big)\Big) \\
&= \exp\Big(-\frac{1}{2}\Big(\frac{x_t^2 - 2\sqrt{\alpha_t}\, x_t {\color{blue}{x_{t-1}}} + \alpha_t {\color{red}{x_{t-1}^2}}}{\beta_t} + \frac{ {\color{red}{x_{t-1}^2}} - 2\sqrt{\bar\alpha_{t-1}}\, x_0 {\color{blue}{x_{t-1}}} + \bar\alpha_{t-1} x_0^2}{1 - \bar\alpha_{t-1}} - \frac{(x_t - \sqrt{\bar\alpha_t}\, x_0)^2}{1 - \bar\alpha_t}\Big)\Big) \\
&= \exp\Big(-\frac{1}{2}\Big({\color{red}{\Big(\frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar\alpha_{t-1}}\Big)}}\, x_{t-1}^2 - {\color{blue}{\Big(\frac{2\sqrt{\alpha_t}}{\beta_t}\, x_t + \frac{2\sqrt{\bar\alpha_{t-1}}}{1 - \bar\alpha_{t-1}}\, x_0\Big)}}\, x_{t-1} + C(x_t, x_0)\Big)\Big)
\end{aligned}
$$

where $$C(x_t, x_0)$$ does not depend on $$x_{t-1}$$. This is a quadratic in $$x_{t-1}$$, so the posterior is still Gaussian, denoted $$\mathcal{N}(x_{t-1};\ \tilde\mu_t,\ \tilde\beta_t I)$$. Comparing coefficients with the standard form $$\exp\big(-\frac{1}{2}\big(\frac{1}{\tilde\beta_t} x_{t-1}^2 - \frac{2\tilde\mu_t}{\tilde\beta_t} x_{t-1} + \dots\big)\big)$$:

**Variance** (compare the coefficient of $$x_{t-1}^2$$ and use $$\alpha_t + \beta_t = 1$$):

$$
\tilde\beta_t = 1 \Big/ \Big(\frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar\alpha_{t-1}}\Big)
= \frac{\beta_t (1 - \bar\alpha_{t-1})}{\alpha_t - \bar\alpha_t + \beta_t}
= \color{blue}{\frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\, \beta_t} .
$$

**Mean** (compare the coefficient of $$x_{t-1}$$):

$$
\begin{aligned}
\tilde\mu_t(x_t, x_0)
&= \Big(\frac{\sqrt{\alpha_t}}{\beta_t}\, x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1 - \bar\alpha_{t-1}}\, x_0\Big)\, \tilde\beta_t \\
&= \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t + \frac{\sqrt{\bar\alpha_{t-1}}\, \beta_t}{1 - \bar\alpha_t}\, x_0 .
\end{aligned}
$$

The mean is a weighted combination of $$x_t$$ and $$x_0$$. Using the closed form of [Section 3.2](#32-the-closed-form-at-any-time) again, we express $$x_0$$ through $$x_t$$ and the noise:

$$
x_0 = \frac{1}{\sqrt{\bar\alpha_t}}\big(x_t - \sqrt{1 - \bar\alpha_t}\, \epsilon\big),
$$

and after substituting and simplifying we get

$$
\tilde\mu_t = \color{red}{\frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon\Big)} .
$$

Here $$\epsilon$$ is the very noise that was used when adding noise to $$x_0$$ to obtain $$x_t$$.

<div class="note-callout" markdown="1">
**Summary of the posterior**

$$
\begin{aligned}
q(x_{t-1} \mid x_t, x_0) &= \mathcal{N}\big(x_{t-1};\ \tilde\mu_t,\ \tilde\beta_t I\big) \\
\tilde\mu_t &= \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon\Big)
= \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t + \frac{\sqrt{\bar\alpha_{t-1}}\, \beta_t}{1 - \bar\alpha_t}\, x_0 \\
\tilde\beta_t &= \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\, \beta_t
\end{aligned}
$$

</div>

### 4.4 From KL to "predicting the noise"

$$L_{t-1}$$ is the KL between two Gaussians. DDPM fixes the variance of the reverse process to a constant $$\Sigma_\theta = \sigma_t^2 I$$ (not learned). The variance $$\tilde\beta_t$$ of the posterior is also a constant, so both variances are fixed. The KL between two Gaussians has a closed form; when both have the same variance it is proportional to the squared difference of the means:

$$
\mathrm{KL}\big(\mathcal{N}(\mu_1, \sigma^2 I) \,\Vert\, \mathcal{N}(\mu_2, \sigma^2 I)\big) = \frac{\Vert \mu_1 - \mu_2 \Vert^2}{2\sigma^2} .
$$

When the variances differ but are both fixed, the KL is the squared difference of the means times a coefficient plus a constant. So the only part of the KL that depends on the parameters is the difference of the means [[1]](#ref-1):

$$
L_{t-1} = \mathbb{E}_{q}\Big[\frac{1}{2\sigma_t^2}\big\Vert \tilde\mu_t(x_t, x_0) - \mu_\theta(x_t, t)\big\Vert^2\Big] + C .
$$

The network could output $$\mu_\theta$$ directly, but [Section 4.3](#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0) showed that the true mean has the form $$\frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon\big)$$, in which $$x_t$$ is the network input and known, and the only unknown is the noise $$\epsilon$$. So we let the network $$\epsilon_\theta(x_t, t)$$ predict the noise and assemble the mean in the same form:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\Big).
$$

After substituting, $$x_t$$ cancels and the difference of the means reduces to the difference of the noises:

$$
L_{t-1} = \mathbb{E}_{x_0, \epsilon}\Big[\frac{\beta_t^2}{2\sigma_t^2\, \alpha_t\, (1 - \bar\alpha_t)}\big\Vert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,\ t\big)\big\Vert^2\Big] + C .
$$

DDPM further found that **dropping the weight in front, which varies with $$t$$, and sampling $$t$$ uniformly** makes training simpler and gives better samples [[1]](#ref-1). This is the final training objective:

$$
\boxed{\ L_\text{simple} = \mathbb{E}_{t \sim \mathcal{U}\{1, T\},\ x_0,\ \epsilon \sim \mathcal{N}(0, I)}\Big[\big\Vert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,\ t\big)\big\Vert^2\Big]\ }
$$

That is, the **mean squared error between the true noise used when adding noise and the noise predicted by the network**. Note that it is the square of the difference (MSE), not the difference itself. Dropping the weight amounts to giving more weight to the noisier time steps, so the network spends its effort on the harder denoising tasks.

For the variance $$\sigma_t^2$$, DDPM tried $$\sigma_t^2 = \beta_t$$ and $$\sigma_t^2 = \tilde\beta_t$$ with similar results [[1]](#ref-1). Section 3.2 of the paper points out that the former is optimal when $$x_0 \sim \mathcal{N}(0, I)$$ and the latter when $$x_0$$ is fixed to a single point, and real data lies between the two. Improved DDPM [[7]](#ref-7) later let the network learn to interpolate between them.

Besides the noise $$\epsilon$$, the network can also predict $$x_0$$ or the velocity $$v = \sqrt{\bar\alpha_t}\, \epsilon - \sqrt{1 - \bar\alpha_t}\, x_0$$; the three can be converted into one another, see [the DDPM from scratch post, Section 11](/deep-learning/en/ddpm-from-scratch/#11-what-the-network-should-predict-ε-x-or-v).

## 5. Training and sampling

### 5.1 The two algorithms

Algorithms 1 and 2 of the DDPM paper [[1]](#ref-1):

**Training** (repeat until convergence):

1. Take an image $$x_0$$ from the dataset;
2. Pick a random time step $$t \sim \mathcal{U}\{1, \dots, T\}$$;
3. Sample noise $$\epsilon \sim \mathcal{N}(0, I)$$;
4. Construct $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$;
5. Take one gradient descent step on $$\big\Vert \epsilon - \epsilon_\theta(x_t, t)\big\Vert^2$$.

**Sampling**:

1. Sample $$x_T \sim \mathcal{N}(0, I)$$;
2. For $$t = T, T-1, \dots, 1$$:
   - if $$t > 1$$, sample $$z \sim \mathcal{N}(0, I)$$; otherwise $$z = 0$$;
   - $$x_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\Big(x_t - \dfrac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\Big) + \sigma_t z$$;
3. Return $$x_0$$.

Each sampling step is "compute the posterior mean $$\mu_\theta$$ with the network, then add random noise with variance $$\sigma_t^2$$". The last step ($$t = 1$$) adds no noise and takes the mean directly:

$$
x_0 = \frac{1}{\sqrt{\alpha_1}}\Big(x_1 - \frac{\beta_1}{\sqrt{1 - \bar\alpha_1}}\, \epsilon_\theta(x_1, 1)\Big).
$$

The figure below sketches a few steps of the reverse process: at each step the network predicts the noise, a small part of it is subtracted from the current image, and a little random noise is added back.

<figure><img src="/deep-learning/assets/diffusion-study/reverse-process-steps.png" alt="Sketch of step-by-step denoising in the reverse process"><figcaption>A few steps of the reverse process, one per cell: the network predicts all the noise from the current image, a part of it is subtracted according to the formula, and √β_t·ε is added back (not at the last step). The t in the figure is numbered in sampling order (t = 10 is the first step), the opposite direction of the t in this post. The wording in the figure does not match the computation in this post: the figure says "the first step subtracts only a small part, and later steps subtract more and more" and "because beta increases", but during sampling t goes from T down to 1 and β_t decreases; by the computation in the next paragraph, the fraction subtracted per step is actually larger early in sampling (about 0.020 at t = 1000) than late (about 0.006 at t = 10). In addition, the denominator √(1 − ᾱ) of the formula in the figure is missing the subscript t. Source: Kemal Erdem [5].</figcaption></figure>

**How much noise is removed at each step?** The $$\epsilon_\theta$$ predicted by the network is **all** the noise accumulated from $$x_0$$ to $$x_t$$, but each step subtracts only a small part of it, with coefficient $$\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}$$. With the linear schedule of DDPM, this coefficient is about 0.020 at $$t = 1000$$, about 0.011 at $$t = 500$$, about 0.006 to 0.007 between $$t = 100$$ and $$t = 10$$, and about 0.010 at $$t = 1$$. So each step removes only about 0.6% to 2% of the noise estimate, which is why a thousand steps are needed; simply computing $$x_t - \epsilon_\theta$$ does not give $$x_0$$, because the noise in $$x_t$$ is multiplied by the coefficient $$\sqrt{1 - \bar\alpha_t}$$ and the signal by $$\sqrt{\bar\alpha_t}$$. The correct one-step estimate of $$x_0$$ from $$x_t$$ is $$\hat x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\, \epsilon_\theta) / \sqrt{\bar\alpha_t}$$ from [Section 4.3](#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0), and [DDIM](/deep-learning/en/ddim/) uses exactly this estimate to implement step-skipping sampling.

### 5.2 A small runnable example

Below we train and sample a complete diffusion model on 2-D data (points on the unit circle), with a small MLP in place of the U-Net (see [the neural network basics post, Section 11.2](/deep-learning/en/nn-basics/#112-u-net)); it takes about 15 seconds on a CPU. The code corresponds line by line to the two algorithms above.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)

# Data: points on the unit circle, x0 has shape (N, 2)
def sample_data(n):
    theta = torch.rand(n) * 2 * math.pi
    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)

# Noise schedule (code indices 0..T-1 correspond to t = 1..T in the formulas)
T = 200
betas = torch.linspace(1e-4, 0.05, T)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

# Noise prediction network eps_theta(x_t, t): takes x_t and the normalized t,
# outputs noise with the same shape as x_t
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
        # Feed t/T directly as one scalar input; image models usually use a sinusoidal encoding
        t_in = (t.float() / T).unsqueeze(1)          # (B, 1)
        return self.net(torch.cat([x_t, t_in], dim=1))

model = EpsMLP()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)

# Training (Algorithm 1)
for step in range(4000):
    x0 = sample_data(512)                              # 1. take data
    t = torch.randint(0, T, (512,))                    # 2. t ~ U{1..T} (code: 0..T-1)
    eps = torch.randn_like(x0)                         # 3. eps ~ N(0, I)
    ab = alpha_bars[t].unsqueeze(1)                    # (B, 1), broadcast over the batch
    x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps       # 4. closed-form noising
    loss = ((eps - model(x_t, t)) ** 2).mean()         # 5. L_simple
    opt.zero_grad()
    loss.backward()
    opt.step()

# Sampling (Algorithm 2), sigma_t^2 = beta_t
@torch.no_grad()
def sample(n):
    x = torch.randn(n, 2)                              # x_T ~ N(0, I)
    for i in reversed(range(T)):                       # t = T..1
        t = torch.full((n,), i)
        eps_hat = model(x, t)
        mean = (x - betas[i] / (1 - alpha_bars[i]).sqrt() * eps_hat) / alphas[i].sqrt()
        z = torch.randn_like(x) if i > 0 else torch.zeros_like(x)   # no noise at the last step
        x = mean + betas[i].sqrt() * z
    return x

samples = sample(2000)
radius = samples.norm(dim=1)
print(f"final loss {loss.item():.3f}, "
      f"sample radius mean {radius.mean():.3f}, std {radius.std():.3f}")
```

The radius of the real data is always 1. After training, the mean radius of the sampled points is close to 1 (result of one run: mean radius 0.999, standard deviation 0.031), which shows that the model recovers the ring distribution from pure noise.

Here the network takes $$t/T$$ directly as a scalar concatenated with $$x_t$$. This is enough when the data are 2-D points and the network is a small MLP; image models usually first turn $$t$$ into a vector with a sinusoidal encoding and inject it into every layer of the network, see [the DDPM from scratch post, Section 6.2](/deep-learning/en/ddpm-from-scratch/#62-timestep-encoding-sinusoidal-timestep-embedding).

<blockquote markdown="1">
**Pitfalls**

- **Off-by-one in the time step index**: in the formulas $$t = 1, \dots, T$$, in the code it is $$0, \dots, T-1$$; `alpha_bars[i]` corresponds to $$\bar\alpha_{i+1}$$ in the formulas. The "no noise at the last step" in the sampling loop corresponds to `i == 0` in the code.
- **Broadcasting**: `alpha_bars[t]` has shape `(B,)` and must be `unsqueeze`d to a shape that can be multiplied with `x0`; for image data that is `(B, 1, 1, 1)`.
- **The loss is an MSE**: take the mean of $$\Vert \epsilon - \epsilon_\theta \Vert^2$$, not of $$\epsilon - \epsilon_\theta$$ itself.
- **Data range**: normalize images to $$[-1, 1]$$ first, to match the scale of $$\mathcal{N}(0, I)$$; after generation, map them back to $$[0, 1]$$ or $$[0, 255]$$.
- **Sampling coefficients**: the coefficient of the noise in the mean is $$\beta_t / \sqrt{1 - \bar\alpha_t}$$, whose denominator uses the cumulative product $$\bar\alpha_t$$, and the whole thing is then divided by $$\sqrt{\alpha_t}$$ (the single-step $$\alpha_t$$); the two $$\alpha$$'s are easy to mix up.

</blockquote>

## 6. Summary

| Step | Formula | Notes |
|---|---|---|
| noise schedule | $$\beta_t$$; $$\alpha_t = 1 - \beta_t$$; $$\bar\alpha_t = \prod_{i \le t} \alpha_i$$ | Set by hand; DDPM uses linear $$10^{-4} \to 0.02$$, $$T = 1000$$ |
| Forward single step | $$x_t = \sqrt{\alpha_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$ | Keeps the variance at 1 |
| Forward closed form | $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$ | Gets any $$x_t$$ in one step during training |
| Posterior | $$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}(\tilde\mu_t, \tilde\beta_t I)$$ | The ground truth of one reverse step given $$x_0$$ |
| Posterior variance | $$\tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\, \beta_t$$ | In sampling, $$\sigma_t^2 = \tilde\beta_t$$ or $$\beta_t$$ can be used |
| Reverse mean | $$\mu_\theta = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\big)$$ | The network predicts only the noise |
| Training objective | $$\mathbb{E}\Vert \epsilon - \epsilon_\theta(x_t, t)\Vert^2$$ | $$L_\text{simple}$$, the ELBO with the weights dropped |
| One sampling step | $$x_{t-1} = \mu_\theta + \sigma_t z$$, $$z = 0$$ when $$t = 1$$ | Loop $$T$$ steps from $$x_T \sim \mathcal{N}(0, I)$$ |

## 7. Self-check

1. Why is the single forward step written as $$x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$ rather than simply $$x_{t-1} + \sqrt{\beta_t}\, \epsilon_t$$?
2. Derive $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$. Which property of Gaussians is used?
3. In the one-pixel example of [Section 3.3](#33-worked-example-adding-noise-to-one-pixel), with $$x_0 = 0.6$$ and $$\beta = 0.1$$ at every step, what is the distribution of $$x_3$$ after three steps? (Ignore the specific noise values.)
4. Why can the true reverse step $$q(x_{t-1} \mid x_t)$$ not be computed, while $$q(x_{t-1} \mid x_t, x_0)$$ can?
5. Which terms does the ELBO decompose into? Which one is independent of the network parameters?
6. Why can "predicting the mean" be rewritten as "predicting the noise"? Write down the relation between $$\mu_\theta$$ and $$\epsilon_\theta$$.
7. What does $$L_\text{simple}$$ drop compared with the full ELBO? What is the effect?
8. What do one training step and one sampling step each do? Why can training pick a random $$t$$, while sampling has to walk from $$T$$ down to 1?
9. Why is no random noise added at the last sampling step ($$t = 1$$)?
10. What is the difference between taking $$\sigma_t^2$$ as $$\beta_t$$ and as $$\tilde\beta_t$$?
11. In the second decomposition of the ELBO, why is the $$t = 1$$ term pulled out separately? What is left in the denominator after the products telescope?
12. With the linear schedule of DDPM, is the fraction of noise subtracted per step larger early in sampling ($$t$$ near $$T$$) or late ($$t$$ near 1)?

<details markdown="1">
<summary>Answers</summary>

1. Multiplying by $$\sqrt{1 - \beta_t}$$ keeps the variance at 1: if $$x_{t-1}$$ has variance 1, the variance of $$x_t$$ is $$(1 - \beta_t) + \beta_t = 1$$. If we just add noise, the variance grows by $$\beta_t$$ at every step, and after $$T$$ steps it would not be a standard Gaussian.
2. Unroll the single-step formula recursively. The noise at each step is an independent zero-mean Gaussian, and a sum of independent Gaussians is still Gaussian with the variances adding; the product of the coefficients is $$\sqrt{\bar\alpha_t}$$ and the total variance of the noise is $$1 - \bar\alpha_t$$.
3. $$\bar\alpha_3 = 0.9^3 = 0.729$$, so $$x_3 \sim \mathcal N(\sqrt{0.729} \times 0.6,\ 1 - 0.729) = \mathcal N(0.512, 0.271)$$.
4. $$q(x_{t-1} \mid x_t) = q(x_t \mid x_{t-1})\,q(x_{t-1}) / q(x_t)$$ needs the marginal $$q(x_{t-1})$$ of the data, which contains the whole data distribution and cannot be computed. Once $$x_0$$ is known, all three distributions are known Gaussians, and Bayes' rule gives a Gaussian posterior in closed form.
5. The reconstruction term $$L_0$$, the KL terms $$L_{t-1}$$ of the individual time steps (the KL of the network's reverse step to the posterior), and the prior term $$L_T$$. $$L_T$$ depends only on the forward process and not on the network parameters.
6. The posterior mean can be written with $$x_t$$ and $$\epsilon$$: $$\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\epsilon\big)$$, where $$x_t$$ is known and only $$\epsilon$$ is unknown. So we let the network predict $$\epsilon$$ and compute $$\mu_\theta$$ with the same formula.
7. It drops the weight in front of each time step's KL term, which depends on $$t$$, and keeps only the MSE of the noise. This relatively increases the weight of large $$t$$ (more noise, harder), gives better sample quality in practice, and is simpler to implement.
8. Training: draw an image, a $$t$$ and a noise sample, get $$x_t$$ in one step with the closed form, let the network predict the noise, and compute the MSE. Sampling: start from $$x_T \sim \mathcal N(0, I)$$; at each step compute $$\mu_\theta$$ from the noise predicted by the network and add a little random noise to get $$x_{t-1}$$. In training the closed form lets us construct any $$t$$ directly; in sampling $$x_0$$ is unknown, so we can only walk back one step at a time.
9. The output of the last step is the generated result, and adding noise would only make the image dirty; at $$t = 1$$ we take the mean directly.
10. They are the two extremes for the reverse variance: $$\beta_t$$ is optimal when the data is a standard Gaussian, $$\tilde\beta_t$$ when the data is a single fixed point. DDPM found that the two give similar sample quality.
11. For $$t = 1$$ the denominator of the Bayes flip $$q(x_t \mid x_{t-1}) = q(x_{t-1} \mid x_t, x_0)\,q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ is $$q(x_0 \mid x_0)$$, which is meaningless, so we substitute only for $$t \ge 2$$. $$\prod_{t=2}^{T} q(x_t \mid x_0) / q(x_{t-1} \mid x_0)$$ telescopes to $$q(x_T \mid x_0) / q(x_1 \mid x_0)$$, and the $$q(x_1 \mid x_0)$$ in it cancels the pulled-out $$t = 1$$ term, so the denominator ends up as $$q(x_T \mid x_0) \prod_{t=2}^{T} q(x_{t-1} \mid x_t, x_0)$$.
12. The coefficient $$\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}}$$ is about 0.020 at $$t = 1000$$ and about 0.006 at $$t = 10$$, so early in sampling more is subtracted. In sampling $$t$$ goes from $$T$$ toward 1, and $$\beta_t$$ is decreasing.

</details>

## 8. Key takeaways

- **What does a diffusion model do?** It splits "noise → data" into many small steps, and the network learns to remove only a little noise at each step.
- **Why does the forward process need $$\sqrt{1 - \beta_t}$$?** It keeps the variance at 1, so that $$x_T$$ is exactly a standard Gaussian, while the information of the original image does not vanish too early.
- **Why can $$x_t$$ be obtained in one step?** The noise of each step is independent Gaussian and can be merged into one, giving $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$$.
- **Why can the reverse process be Gaussian?** When the noise per step is small, the true reverse step is approximately Gaussian; given $$x_0$$, the posterior $$q(x_{t-1} \mid x_t, x_0)$$ is exactly Gaussian and has a closed form.
- **Where does the training objective come from?** Maximize the ELBO; after decomposing it conditioned on $$x_0$$, the main body is a series of KLs between "the network's reverse step and the posterior", which simplify to an MSE on the noise, and dropping the weights gives $$L_\text{simple}$$.
- **Why does sampling need many steps?** Each step subtracts only about 0.6% to 2% of the noise estimate and adds back a little random noise; few-step sampling needs a deterministic sampler such as [DDIM](/deep-learning/en/ddim/) or a straighter path such as [flow matching](/deep-learning/en/flow-matching/).
- **Pitfalls**: $$t$$ is numbered from 1 in the formulas but code indices start from 0; $$\sigma_t^2$$ is a variance, so take the square root before multiplying by random noise; the denominator in the sampling mean is $$\sqrt{1 - \bar\alpha_t}$$ (cumulative) and the outer division is by $$\sqrt{\alpha_t}$$ (single step); the network predicts all the accumulated noise, and $$x_t - \epsilon_\theta$$ directly is not $$x_0$$.
