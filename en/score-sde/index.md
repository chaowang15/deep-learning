---
date: 2026-11-28 11:50:00 -0800
tags: [Diffusion, Score SDE, Sampling]
keywords: >-
  score function, score matching, denoising score matching, Tweedie, Langevin dynamics, NCSN, annealed Langevin, SDE, VP SDE, VE SDE, reverse-time SDE, probability flow ODE, Fokker-Planck, predictor-corrector, likelihood, Hutchinson, EDM, DDPM, DDIM, Flow Matching, PyTorch.
summary: >-
  Score-based generative models and SDEs: the network actually learns the gradient direction ∇log p of the data distribution. We derive why denoising score matching equals noise prediction, move to continuous time, and get the reverse SDE, probability flow ODE and exact likelihood. DDPM, NCSN, DDIM and flow matching are special cases. Includes 2-D and FashionMNIST experiments.
layout: note
lang: en
title: "Score-based generative models and SDEs: one framework for DDPM, DDIM and flow matching"
description: "Score-based generative modeling through SDEs from scratch: score matching, Langevin dynamics, NCSN, VP/VE SDEs, the reverse-time SDE, the probability flow ODE, predictor-corrector sampling, exact likelihood, and how DDPM, DDIM and flow matching fit in, with PyTorch experiments."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.ddpm-fig img{width:100%;max-width:760px;display:block;margin:0 auto}
</style>

# Score-based generative models and SDEs: one framework for DDPM, DDIM and flow matching

The earlier posts looked at diffusion-type models from three angles: [DDPM](/deep-learning/en/ddpm-from-scratch/) is a Markov chain that adds noise step by step and removes it step by step (see [the math foundations post, Section 3.5](/deep-learning/en/math-foundation/#35-markov-chains)), with a network that predicts the noise; [DDIM](/deep-learning/en/ddim/) found that deterministic sampling is solving an ODE; [flow matching](/deep-learning/en/flow-matching/) learns the velocity field of that ODE directly. The formulas in the three posts look quite different, yet they can be converted into one another.

The **score SDE** of Song et al. (2021) [[1]](#ref-1) gives a unified explanation. At its core is one quantity, the **score** of the data distribution:

$$
s(x, t) = \nabla_x \log p_t(x)
$$

It is a vector field that, at every position, points in "the direction in which the probability density increases fastest". If we know the score at every noise level $$t$$, we can:

1. Solve the **reverse SDE**, denoising while adding a little random perturbation, to generate data from noise (DDPM sampling is one discretization of it);
2. Solve the **probability flow ODE**, walking deterministically from noise to data (DDIM and the Euler sampler of flow matching are both discretizations of it);
3. Integrate along the ODE to **compute the exact likelihood** $$\log p(x)$$.

And a network that predicts noise is itself a score estimator: $$s_\theta(x_t, t) = -\epsilon_\theta(x_t, t)/\sigma_t$$. So the networks trained in the earlier posts can be used directly in the framework of this post.

## References

This post mainly follows the score SDE paper [[1]](#ref-1) and its predecessor NCSN [[2]](#ref-2); specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, Ben Poole. *Score-Based Generative Modeling through Stochastic Differential Equations*. ICLR 2021. [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)
- <a id="ref-2"></a>**[2] Predecessor, NCSN**: Yang Song, Stefano Ermon. *Generative Modeling by Estimating Gradients of the Data Distribution*. NeurIPS 2019. [arXiv:1907.05600](https://arxiv.org/abs/1907.05600)
- <a id="ref-3"></a>**[3] Source of denoising score matching**: Pascal Vincent. *A Connection Between Score Matching and Denoising Autoencoders*. Neural Computation, 2011.
- <a id="ref-4"></a>**[4] A very clear blog post by the author**: Yang Song. *Generative Modeling by Estimating Gradients of the Data Distribution*. 2021. [yang-song.net/blog/2021/score](https://yang-song.net/blog/2021/score/)
- <a id="ref-5"></a>**[5] A tidy account of the design space (EDM)**: Tero Karras, Miika Aittala, Timo Aila, Samuli Laine. *Elucidating the Design Space of Diffusion-Based Generative Models*. NeurIPS 2022. [arXiv:2206.00364](https://arxiv.org/abs/2206.00364)
- <a id="ref-6"></a>**[6] SDE sampling on straight paths (SiT)**: Nanye Ma, Mark Goldstein, Michael S. Albergo, Nicholas M. Boffi, Eric Vanden-Eijnden, Saining Xie. *SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers*. ECCV 2024. [arXiv:2401.08740](https://arxiv.org/abs/2401.08740)

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | Why learn the score, what the score is, a primer on SDEs | The difficulty is the normalizing constant, which disappears when the score takes the gradient with respect to $$x$$ |
| 2 | Notation | $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$; $$s_\theta = -\epsilon_\theta/\sigma_t$$ |
| 3 | Score and Langevin sampling | Denoising score matching = noise prediction; a single noise level has two problems |
| 4 | NCSN: multiple noise levels | From large noise to small noise, annealed Langevin |
| 5 | Continuous time: SDEs | Two kinds of forward SDE, VE / VP; the reverse SDE needs only the score |
| 6 | The probability flow ODE | Same marginal distributions, deterministic trajectories; DDIM and flow matching are both instances; exact likelihood |
| 7 | Samplers | Euler–Maruyama, predictor-corrector (PC), ODE solvers |
| 8 | Implementation | SDEs, loss, four samplers, likelihood |
| 9 | Experiments | 2-D (compared with the analytic score); ODE and SDE sampling with the same network on FashionMNIST |
| 10 | Conditional generation | Scores can be added: classifier guidance, CFG, inpainting |
| 11–13 | Summary, self-check, key takeaways | |

### Prerequisites

- **The forward noising of DDPM** $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ and the "predict the noise" training objective: see [the DDPM post, Section 5](/deep-learning/en/ddpm-from-scratch/#5-forward-noising-the-forward-process), [Section 6](/deep-learning/en/ddpm-from-scratch/#6-the-noise-prediction-network) and [Section 11](/deep-learning/en/ddpm-from-scratch/#11-what-the-network-should-predict-ε-x-or-v).
- **ODEs and the Euler method**, and "deterministic DDIM is an ODE": see the Background section of [the DDIM post](/deep-learning/en/ddim/), and [Section 6](#6-the-probability-flow-ode) of this post.
- **Velocity fields, probability paths and the continuity equation**: see [the flow matching post, Section 3](/deep-learning/en/flow-matching/#3-generating-data-with-an-ode) and [Section 4](/deep-learning/en/flow-matching/#4-flow-matching). [Section 6](#6-the-probability-flow-ode) of this post uses the same style of derivation and interprets the velocity field of flow matching as a probability flow ODE.
- **The score function, Langevin sampling, Tweedie's formula, and the basic concepts of ODEs and SDEs**: see [the math foundations post, Section 10](/deep-learning/en/math-foundation/#10-the-score-function) (score, Langevin, Tweedie) and [Section 11](/deep-learning/en/math-foundation/#11-odes-and-numerical-solvers) (ODEs and numerical methods). [Section 1](#1-background) briefly restates the parts used later.

## 1. Background

This section starts from the question of why to learn the score, explains what the score is, and introduces the stochastic differential equations used later. Readers who are familiar with these can go straight to [Section 2](#2-notation).

### 1.1 Why learn the score

The problem a generative model has to solve is: given a set of samples $$x \sim p_{\text{data}}$$, learn to draw new samples from $$p_{\text{data}}$$. The most direct idea is to represent a density with a network:

$$
p_\theta(x) = \frac{e^{-E_\theta(x)}}{Z_\theta},\qquad Z_\theta = \int e^{-E_\theta(x)}\,dx
$$

$$E_\theta$$ can be any network (called the energy function). The difficulty is the normalizing constant $$Z_\theta$$: it is an integral over the whole high-dimensional space and cannot be computed, so the likelihood $$\log p_\theta(x)$$ cannot be computed either, and we cannot train directly by maximum likelihood (see [the math foundations post, Section 8](/deep-learning/en/math-foundation/#8-maximum-likelihood-estimation)). Different families of generative models get around $$Z_\theta$$ in different ways:

| Method | How it avoids $$Z_\theta$$ | Cost |
|---|---|---|
| [VAE](/deep-learning/en/generative-models-1-vae/) | Introduces latent variables and optimizes a lower bound of the likelihood (the ELBO) | The bound is not tight, so samples are blurry |
| Normalizing flows | Restricts the network to an invertible transformation, so $$Z$$ is given by the Jacobian determinant | The architecture is restricted |
| [GAN](/deep-learning/en/generative-models-2-gan/) | Does not model the density; compares samples with a discriminator | Unstable training, mode collapse |
| **Score models** | Model only $$\nabla_x \log p(x)$$ | Sampling needs many iterations |

The key point of the last row: when we take the gradient with respect to $$x$$, the constant $$Z_\theta$$ disappears.

$$
\nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x) - \underbrace{\nabla_x \log Z_\theta}_{=\,0}
$$

So the score does not need to be normalized, and the network can directly output a vector with the same shape as $$x$$, with no structural restriction. Two problems remain: how to train this network without knowing the true score ([Section 3.2](#32-denoising-score-matching)), and how to sample when only the score is known ([Section 3.1](#31-langevin-dynamics)).

**Historical background.** Hyvärinen (2005) proposed score matching for training energy-based models; Vincent (2011) [[3]](#ref-3) proved that "denoising" is equivalent to score matching; Song and Ermon (2019) [[2]](#ref-2) used multiple noise levels together with annealed Langevin sampling to generate decent images with a score model for the first time (NCSN); the DDPM of Ho et al. (2020) started from variational inference and arrived at almost the same training objective; Song et al. (2021) [[1]](#ref-1) unified the two with SDEs and gave the probability flow ODE. EDM [[5]](#ref-5), flow matching and SD3 have all followed this continuous-time view since.

### 1.2 What is the score

The log density of a one-dimensional Gaussian $$\mathcal{N}(\mu, \sigma^2)$$ is $$\log p(x) = -\frac{(x-\mu)^2}{2\sigma^2} + \text{const}$$, so

$$
\nabla_x \log p(x) = -\frac{x - \mu}{\sigma^2}
$$

It points toward the mean $$\mu$$; the farther away, the longer the arrow, and the smaller the variance, the steeper the arrow. The score of a multimodal distribution points toward the nearest peak near each peak, and is zero in the valley between two peaks (figure below).

<figure class="ddpm-fig">
<svg viewBox="0 0 760 360" role="img" aria-label="Density and score of a one-dimensional bimodal distribution">
  <defs><marker id="sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e0662b"/></marker></defs>
  <line x1="60" y1="150" x2="700" y2="150" stroke="#98a2b3"/>
  <polyline points="60.0,149.5 62.1,149.4 64.3,149.3 66.4,149.2 68.6,149.1 70.7,149.0 72.8,148.9 75.0,148.8 77.1,148.7 79.3,148.6 81.4,148.4 83.5,148.2 85.7,148.1 87.8,147.9 90.0,147.7 92.1,147.4 94.2,147.2 96.4,146.9 98.5,146.6 100.7,146.3 102.8,146.0 104.9,145.6 107.1,145.3 109.2,144.9 111.4,144.4 113.5,144.0 115.7,143.5 117.8,143.0 119.9,142.5 122.1,141.9 124.2,141.3 126.4,140.7 128.5,140.0 130.6,139.3 132.8,138.6 134.9,137.8 137.1,137.0 139.2,136.2 141.3,135.4 143.5,134.5 145.6,133.6 147.8,132.6 149.9,131.7 152.0,130.7 154.2,129.7 156.3,128.6 158.5,127.6 160.6,126.5 162.7,125.4 164.9,124.3 167.0,123.2 169.2,122.1 171.3,120.9 173.4,119.8 175.6,118.7 177.7,117.5 179.9,116.4 182.0,115.3 184.1,114.2 186.3,113.1 188.4,112.1 190.6,111.0 192.7,110.0 194.8,109.1 197.0,108.1 199.1,107.3 201.3,106.4 203.4,105.6 205.6,104.9 207.7,104.2 209.8,103.5 212.0,102.9 214.1,102.4 216.3,102.0 218.4,101.6 220.5,101.2 222.7,101.0 224.8,100.8 227.0,100.7 229.1,100.6 231.2,100.7 233.4,100.8 235.5,100.9 237.7,101.2 239.8,101.5 241.9,101.8 244.1,102.3 246.2,102.8 248.4,103.3 250.5,104.0 252.6,104.6 254.8,105.4 256.9,106.2 259.1,107.0 261.2,107.9 263.3,108.8 265.5,109.8 267.6,110.7 269.8,111.8 271.9,112.8 274.0,113.9 276.2,115.0 278.3,116.1 280.5,117.2 282.6,118.3 284.7,119.5 286.9,120.6 289.0,121.7 291.2,122.9 293.3,124.0 295.5,125.1 297.6,126.2 299.7,127.3 301.9,128.3 304.0,129.4 306.2,130.4 308.3,131.4 310.4,132.4 312.6,133.3 314.7,134.2 316.9,135.1 319.0,136.0 321.1,136.8 323.3,137.6 325.4,138.3 327.6,139.0 329.7,139.7 331.8,140.4 334.0,141.0 336.1,141.6 338.3,142.2 340.4,142.7 342.5,143.2 344.7,143.7 346.8,144.1 349.0,144.5 351.1,144.8 353.2,145.2 355.4,145.5 357.5,145.7 359.7,146.0 361.8,146.2 363.9,146.3 366.1,146.4 368.2,146.5 370.4,146.6 372.5,146.6 374.6,146.6 376.8,146.6 378.9,146.5 381.1,146.3 383.2,146.2 385.4,145.9 387.5,145.7 389.6,145.3 391.8,144.9 393.9,144.5 396.1,144.0 398.2,143.5 400.3,142.8 402.5,142.1 404.6,141.4 406.8,140.5 408.9,139.6 411.0,138.6 413.2,137.5 415.3,136.3 417.5,135.0 419.6,133.7 421.7,132.2 423.9,130.6 426.0,129.0 428.2,127.2 430.3,125.3 432.4,123.4 434.6,121.3 436.7,119.1 438.9,116.8 441.0,114.4 443.1,112.0 445.3,109.4 447.4,106.8 449.6,104.1 451.7,101.3 453.8,98.4 456.0,95.5 458.1,92.5 460.3,89.5 462.4,86.5 464.5,83.5 466.7,80.5 468.8,77.4 471.0,74.4 473.1,71.5 475.3,68.6 477.4,65.8 479.5,63.0 481.7,60.3 483.8,57.8 486.0,55.4 488.1,53.1 490.2,50.9 492.4,49.0 494.5,47.1 496.7,45.5 498.8,44.1 500.9,42.9 503.1,41.9 505.2,41.1 507.4,40.5 509.5,40.1 511.6,40.0 513.8,40.1 515.9,40.4 518.1,41.0 520.2,41.8 522.3,42.7 524.5,43.9 526.6,45.3 528.8,46.9 530.9,48.7 533.0,50.7 535.2,52.8 537.3,55.1 539.5,57.5 541.6,60.0 543.7,62.7 545.9,65.4 548.0,68.3 550.2,71.2 552.3,74.1 554.4,77.1 556.6,80.1 558.7,83.1 560.9,86.2 563.0,89.2 565.2,92.2 567.3,95.2 569.4,98.1 571.6,100.9 573.7,103.8 575.9,106.5 578.0,109.1 580.1,111.7 582.3,114.2 584.4,116.6 586.6,118.9 588.7,121.1 590.8,123.2 593.0,125.2 595.1,127.1 597.3,128.9 599.4,130.6 601.5,132.2 603.7,133.7 605.8,135.1 608.0,136.4 610.1,137.6 612.2,138.7 614.4,139.8 616.5,140.8 618.7,141.7 620.8,142.5 622.9,143.2 625.1,143.9 627.2,144.6 629.4,145.2 631.5,145.7 633.6,146.2 635.8,146.6 637.9,147.0 640.1,147.3 642.2,147.6 644.3,147.9 646.5,148.2 648.6,148.4 650.8,148.6 652.9,148.8 655.1,148.9 657.2,149.1 659.3,149.2 661.5,149.3 663.6,149.4 665.8,149.5 667.9,149.6 670.0,149.6 672.2,149.7 674.3,149.7 676.5,149.8 678.6,149.8 680.7,149.8 682.9,149.9 685.0,149.9 687.2,149.9 689.3,149.9 691.4,149.9 693.6,149.9 695.7,149.9 697.9,150.0 700.0,150.0" fill="none" stroke="#2a6fdb" stroke-width="2"/>
  <text x="60" y="28">Density p(x): two peaks, the right one is higher</text>
  <g stroke="#e0662b" stroke-width="2"><line x1="97.6" y1="172" x2="128.8" y2="172" marker-end="url(#sa)"/><line x1="144.7" y1="172" x2="164.7" y2="172" marker-end="url(#sa)"/><line x1="191.8" y1="172" x2="200.7" y2="172" marker-end="url(#sa)"/><line x1="238.8" y1="172" x2="236.6" y2="172" marker-end="url(#sa)"/><line x1="285.9" y1="172" x2="272.6" y2="172" marker-end="url(#sa)"/><line x1="332.9" y1="172" x2="309.2" y2="172" marker-end="url(#sa)"/><line x1="380.0" y1="172" x2="393.3" y2="172" marker-end="url(#sa)"/><line x1="427.1" y1="172" x2="455.5" y2="172" marker-end="url(#sa)"/><line x1="474.1" y1="172" x2="486.9" y2="172" marker-end="url(#sa)"/><line x1="521.2" y1="172" x2="518.0" y2="172" marker-end="url(#sa)"/><line x1="568.2" y1="172" x2="549.0" y2="172" marker-end="url(#sa)"/><line x1="615.3" y1="172" x2="580.1" y2="172" marker-end="url(#sa)"/><line x1="662.4" y1="172" x2="622.4" y2="172" marker-end="url(#sa)"/></g>
  <text x="700" y="200" text-anchor="end" class="sm">Orange arrows: direction and size of the score (pointing toward higher density)</text>
  <line x1="60" y1="290" x2="700" y2="290" stroke="#98a2b3"/>
  <text x="52" y="294" text-anchor="end" class="sm">0</text>
  <polyline points="60.0,260.0 62.1,260.4 64.3,260.8 66.4,261.1 68.6,261.5 70.7,261.9 72.8,262.3 75.0,262.7 77.1,263.0 79.3,263.4 81.4,263.8 83.5,264.2 85.7,264.5 87.8,264.9 90.0,265.3 92.1,265.7 94.2,266.1 96.4,266.4 98.5,266.8 100.7,267.2 102.8,267.6 104.9,268.0 107.1,268.3 109.2,268.7 111.4,269.1 113.5,269.5 115.7,269.9 117.8,270.2 119.9,270.6 122.1,271.0 124.2,271.4 126.4,271.8 128.5,272.1 130.6,272.5 132.8,272.9 134.9,273.3 137.1,273.6 139.2,274.0 141.3,274.4 143.5,274.8 145.6,275.2 147.8,275.5 149.9,275.9 152.0,276.3 154.2,276.7 156.3,277.1 158.5,277.4 160.6,277.8 162.7,278.2 164.9,278.6 167.0,279.0 169.2,279.3 171.3,279.7 173.4,280.1 175.6,280.5 177.7,280.8 179.9,281.2 182.0,281.6 184.1,282.0 186.3,282.4 188.4,282.7 190.6,283.1 192.7,283.5 194.8,283.9 197.0,284.3 199.1,284.6 201.3,285.0 203.4,285.4 205.6,285.8 207.7,286.2 209.8,286.5 212.0,286.9 214.1,287.3 216.3,287.7 218.4,288.0 220.5,288.4 222.7,288.8 224.8,289.2 227.0,289.6 229.1,289.9 231.2,290.3 233.4,290.7 235.5,291.1 237.7,291.5 239.8,291.8 241.9,292.2 244.1,292.6 246.2,293.0 248.4,293.4 250.5,293.7 252.6,294.1 254.8,294.5 256.9,294.9 259.1,295.3 261.2,295.6 263.3,296.0 265.5,296.4 267.6,296.8 269.8,297.1 271.9,297.5 274.0,297.9 276.2,298.3 278.3,298.7 280.5,299.0 282.6,299.4 284.7,299.8 286.9,300.2 289.0,300.6 291.2,300.9 293.3,301.3 295.5,301.7 297.6,302.1 299.7,302.4 301.9,302.8 304.0,303.2 306.2,303.6 308.3,303.9 310.4,304.3 312.6,304.7 314.7,305.0 316.9,305.4 319.0,305.7 321.1,306.1 323.3,306.4 325.4,306.8 327.6,307.1 329.7,307.4 331.8,307.6 334.0,307.9 336.1,308.1 338.3,308.3 340.4,308.4 342.5,308.4 344.7,308.4 346.8,308.3 349.0,308.0 351.1,307.6 353.2,307.1 355.4,306.3 357.5,305.3 359.7,304.0 361.8,302.4 363.9,300.6 366.1,298.4 368.2,296.0 370.4,293.3 372.5,290.4 374.6,287.4 376.8,284.4 378.9,281.5 381.1,278.7 383.2,276.1 385.4,273.8 387.5,271.8 389.6,270.1 391.8,268.7 393.9,267.6 396.1,266.7 398.2,266.1 400.3,265.7 402.5,265.5 404.6,265.4 406.8,265.4 408.9,265.5 411.0,265.7 413.2,266.0 415.3,266.3 417.5,266.7 419.6,267.1 421.7,267.5 423.9,268.0 426.0,268.4 428.2,268.9 430.3,269.4 432.4,269.9 434.6,270.4 436.7,271.0 438.9,271.5 441.0,272.0 443.1,272.6 445.3,273.1 447.4,273.6 449.6,274.2 451.7,274.7 453.8,275.3 456.0,275.8 458.1,276.3 460.3,276.9 462.4,277.4 464.5,278.0 466.7,278.5 468.8,279.1 471.0,279.6 473.1,280.1 475.3,280.7 477.4,281.2 479.5,281.8 481.7,282.3 483.8,282.9 486.0,283.4 488.1,284.0 490.2,284.5 492.4,285.1 494.5,285.6 496.7,286.1 498.8,286.7 500.9,287.2 503.1,287.8 505.2,288.3 507.4,288.9 509.5,289.4 511.6,290.0 513.8,290.5 515.9,291.1 518.1,291.6 520.2,292.2 522.3,292.7 524.5,293.2 526.6,293.8 528.8,294.3 530.9,294.9 533.0,295.4 535.2,296.0 537.3,296.5 539.5,297.1 541.6,297.6 543.7,298.2 545.9,298.7 548.0,299.2 550.2,299.8 552.3,300.3 554.4,300.9 556.6,301.4 558.7,302.0 560.9,302.5 563.0,303.1 565.2,303.6 567.3,304.2 569.4,304.7 571.6,305.3 573.7,305.8 575.9,306.3 578.0,306.9 580.1,307.4 582.3,308.0 584.4,308.5 586.6,309.1 588.7,309.6 590.8,310.2 593.0,310.7 595.1,311.3 597.3,311.8 599.4,312.3 601.5,312.9 603.7,313.4 605.8,314.0 608.0,314.5 610.1,315.1 612.2,315.6 614.4,316.2 616.5,316.7 618.7,317.3 620.8,317.8 622.9,318.4 625.1,318.9 627.2,319.4 629.4,320.0 631.5,320.5 633.6,321.1 635.8,321.6 637.9,322.2 640.1,322.7 642.2,323.3 644.3,323.8 646.5,324.4 648.6,324.9 650.8,325.4 652.9,326.0 655.1,326.5 657.2,327.1 659.3,327.6 661.5,328.2 663.6,328.7 665.8,329.3 667.9,329.8 670.0,330.4 672.2,330.9 674.3,331.5 676.5,332.0 678.6,332.0 680.7,332.0 682.9,332.0 685.0,332.0 687.2,332.0 689.3,332.0 691.4,332.0 693.6,332.0 695.7,332.0 697.9,332.0 700.0,332.0" fill="none" stroke="#e0662b" stroke-width="2"/>
  <text x="60" y="232">Score ∇ₓ log p(x): equal to 0 at the peak tops and in the valley between the peaks</text>
  <text x="229" y="352" text-anchor="middle" class="sm">Left peak</text>
  <text x="512" y="352" text-anchor="middle" class="sm">Right peak</text>
  <text x="372" y="352" text-anchor="middle" class="sm">Valley</text>
</svg>
<figcaption>Density and score of a one-dimensional bimodal distribution (weights 0.35 / 0.65). The score only describes "which way to go to increase the density"; it contains no direct information about "how much probability each peak holds", which causes trouble in <a href="#33-two-problems-with-a-single-noise-level">Section 3.3</a>.</figcaption>
</figure>

### 1.3 A primer on stochastic differential equations

An ODE $$dx = f(x, t)\,dt$$ describes deterministic motion: each small step moves $$f\,\Delta t$$ along $$f$$. A **stochastic differential equation** (SDE) adds a random perturbation at every step on top of that:

$$
dx = f(x, t)\,dt + g(t)\,dw
$$

- $$f(x, t)$$ is called the **drift**; it determines where to go on average;
- $$g(t)$$ is called the **diffusion coefficient**; it determines how large the random perturbation is;
- $$w$$ is **Brownian motion** (the Wiener process): its increment over a time $$\Delta t$$ follows $$\mathcal{N}(0, \Delta t\, I)$$, and increments over different time intervals are independent.

Note that the standard deviation of the perturbation is $$\sqrt{\Delta t}$$, not $$\Delta t$$. Discretizing it gives the simplest numerical method, **Euler–Maruyama**:

<span id="eq-0"></span>

$$
x_{k+1} = x_k + f(x_k, t_k)\,\Delta t + g(t_k)\sqrt{\Delta t}\; z_k,\qquad z_k \sim \mathcal{N}(0, I)
\tag{0}
$$

An SDE describes not a single trajectory but **how the distribution $$p_t$$ of a crowd of particles evolves over time**. For example, take $$dx = -\tfrac12 x\,dt + dw$$: the drift pulls particles toward the origin, the diffusion pushes them apart, and when the two balance, the distribution settles at the standard Gaussian $$\mathcal{N}(0, 1)$$. Whatever the initial distribution, it becomes a standard Gaussian if we run long enough. This is exactly the continuous version of the forward process of a diffusion model ([Section 5.1](#51-writing-the-noising-process-as-an-sde)).

After this section you should know: the difficulty of generative modeling is the normalizing constant, which disappears when we take the gradient with respect to $$x$$; the score is a vector pointing toward higher density, and it is the same thing as the "denoised $$\hat x_0$$" and the "predicted noise $$\hat\epsilon$$" written in different ways ([Section 3.4](#34-a-worked-example-one-pixel) works through an example by hand); and an SDE describes how the distribution of a crowd of particles evolves over time. The later sections unfold in this order: [Section 3](#3-score-and-langevin-sampling) trains a score network and samples with Langevin dynamics, [Section 5](#5-continuous-time-sdes) moves to continuous-time SDEs, [Section 6](#6-the-probability-flow-ode) arrives at the deterministic probability flow ODE, and [Section 8](#8-implementation) gives the implementation.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$t \in [0, 1]$$ | Continuous time; $$t=0$$ is data, $$t=1$$ is noise | `t` | `[B]` |
| $$x_0 \sim p_{\text{data}}$$ | Clean data | `x0` | `[B, D]` |
| $$\epsilon \sim \mathcal{N}(0, I)$$ | Standard Gaussian noise | `eps` | `[B, D]` |
| $$\alpha_t,\ \sigma_t$$ | Noising coefficients: $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$ | `a`, `s` (from `sde.coef(t)`) | `[B]` |
| $$p_t$$ | Marginal distribution of $$x_t$$, $$p_0 \approx p_{\text{data}}$$ | none | |
| $$\nabla_x \log p_t(x)$$ | The (true) score at time $$t$$ | `true_score_fn` | `[B, D]` |
| $$\epsilon_\theta(x_t, t)$$ | Noise predicted by the network | `model(x_t, t, c_in)` | `[B, D]` |
| $$s_\theta(x_t, t) = -\epsilon_\theta/\sigma_t$$ | Score given by the network | `score(x, t)` | `[B, D]` |
| $$f(x, t),\ g(t)$$ | Drift and diffusion coefficients of the forward SDE | `sde.f_g2(x, t)` returns $$f$$ and $$g^2$$ | `[B, D]`, `[B]` |
| $$w,\ \bar w$$ | Brownian motion in forward and reverse time | `torch.randn_like(x)` | `[B, D]` |
| $$h$$ | Sampling step size (positive; time runs from 1 to 0) | `h` | float |
| $$\beta(t)$$ | Noise rate of the VP SDE; in discrete time $$\beta_i = \beta(t)\,h$$ | `sde.beta(t)` | `[B]` |
| $$\nu(t)$$ | Strength of the random term in a family of sampling processes (Eq. 11) | none | |
| $$\hat v$$ | Velocity predicted by the network on a straight path, estimating $$\epsilon - x_0$$ | `v` | `[B, C, H, W]` |

**Comparison with the site-wide notation and the earlier posts.** In the site-wide notation table, $$\alpha_t = 1 - \beta_t$$ is the single-step coefficient of DDPM and $$\bar\alpha_t$$ is its cumulative product; **in this post, $$\alpha_t$$ is the signal coefficient, equal to the site-wide $$\sqrt{\bar\alpha_t}$$**, and $$\sigma_t$$ equals $$\sqrt{1-\bar\alpha_t}$$. This post does not use the single-step $$1 - \beta_i$$ notation; when needed it writes $$1 - \beta_i$$ or $$a_i$$ directly. [The flow matching post](/deep-learning/en/flow-matching/) writes the noising coefficients as $$a_t, s_t$$; this post uses $$\alpha_t, \sigma_t$$ instead, to keep the letter $$s$$ for the score. They are the same quantities: $$\alpha_t = a_t$$ and $$\sigma_t = s_t$$. The $$\hat v$$ in this post is the same as in the flow matching post: it is the velocity $$\epsilon - x_0$$ of the straight path, not the $$a_t\epsilon - s_t x_0$$ of v-prediction in the DDPM post (see [the DDPM post, Section 11.1](/deep-learning/en/ddpm-from-scratch/#111-three-prediction-targets)). The $$\eta$$ in Section 9.4 is the coefficient of the strength of the random term and has nothing to do with the $$\eta$$ of DDIM.

**Comparison with the original paper.** The original paper [[1]](#ref-1) also has $$t = 0$$ for data and $$t = T$$ for noise, in the same direction as this series; this post takes $$T = 1$$. The original paper writes the noise standard deviation of the VE SDE as $$\sigma(t)$$, which is $$\sigma_t$$ in this post (with $$\alpha_t = 1$$).

## 3. Score and Langevin sampling

### 3.1 Langevin dynamics

Given the score $$\nabla_x \log p(x)$$, the following iteration is called (unadjusted) **Langevin dynamics**:

<span id="eq-1"></span>

$$
x_{k+1} = x_k + \delta\,\nabla_x \log p(x_k) + \sqrt{2\delta}\; z_k,\qquad z_k \sim \mathcal{N}(0, I)
\tag{1}
$$

The first term moves toward high density along the score (gradient ascent); the second term adds a random perturbation so that not all points crowd onto the peak. It can be shown that as the step size $$\delta \to 0$$ and the number of steps $$\to \infty$$, the distribution of $$x_k$$ converges to $$p(x)$$.

Compare [Eq. (1)](#eq-1) with [Eq. (0)](#eq-0): it is the Euler–Maruyama discretization of the SDE $$dx = \nabla_x \log p(x)\,dt + \sqrt{2}\,dw$$. This SDE has an important property: **$$p$$ is its stationary distribution**. If $$x$$ already follows $$p$$, it still follows $$p$$ no matter how many steps we run. [Section 6.2](#62-a-family-of-sampling-processes-between-the-ode-and-the-sde) and [Section 7.2](#72-predictor-corrector-pc-sampling) use this property.

The step size $$\delta$$ has to match the scale of the distribution: the narrower the distribution (the smaller its variance $$v$$), the steeper the score and the smaller $$\delta$$ must be, roughly $$\delta \ll v$$. In the minimal example of [Section 8.1](#81-a-minimal-version), the variances of the two components are $$0.6^2$$ and $$0.5^2$$, and $$\delta = 0.01$$ is small enough.

### 3.2 Denoising score matching

We do not know $$\nabla_x \log p_{\text{data}}$$; we only have samples. The most natural loss

$$
\mathbb{E}_{x \sim p}\,\big\lVert s_\theta(x) - \nabla_x \log p(x)\big\rVert^2
$$

contains the unknown true score and cannot be computed directly. Vincent's [[3]](#ref-3) approach is: **do not estimate the score of the data itself, but the score of "the data with noise added"**. Let

$$
\tilde x = x + \sigma\epsilon,\qquad p_\sigma(\tilde x) = \int p(x)\,\mathcal{N}(\tilde x;\ x,\ \sigma^2 I)\,dx
$$

The score of the conditional distribution $$\mathcal{N}(\tilde x;\ x,\ \sigma^2 I)$$ of a single sample is known:

$$
\nabla_{\tilde x} \log \mathcal{N}(\tilde x;\ x,\ \sigma^2 I) = -\frac{\tilde x - x}{\sigma^2} = -\frac{\epsilon}{\sigma}
$$

**Denoising score matching** (DSM) regresses this conditional score:

<span id="eq-2"></span>

$$
\mathcal{L}_{\text{DSM}} = \mathbb{E}_{x, \epsilon}\,\Big\lVert s_\theta(x + \sigma\epsilon) + \frac{\epsilon}{\sigma}\Big\rVert^2
\tag{2}
$$

**Why regressing the conditional score learns the marginal score.** The argument is exactly the same as in [the flow matching post, Section 4.3](/deep-learning/en/flow-matching/#43-the-conditional-flow-matching-loss): the optimum of the MSE is the conditional expectation,

$$
s^*(\tilde x) = \mathbb{E}\Big[-\frac{\epsilon}{\sigma}\ \Big|\ \tilde x\Big]
$$

and this conditional expectation happens to be $$\nabla_{\tilde x}\log p_\sigma(\tilde x)$$:

$$
\nabla \log p_\sigma(\tilde x) = \frac{\nabla p_\sigma(\tilde x)}{p_\sigma(\tilde x)}
= \frac{\int p(x)\,\mathcal{N}(\tilde x; x, \sigma^2 I)\,\nabla_{\tilde x}\log\mathcal{N}(\tilde x; x, \sigma^2 I)\,dx}{p_\sigma(\tilde x)}
= \mathbb{E}\big[\nabla_{\tilde x}\log\mathcal{N}(\tilde x; x, \sigma^2 I)\ \big|\ \tilde x\big]
$$

The middle step uses $$\nabla \mathcal{N} = \mathcal{N}\,\nabla \log \mathcal{N}$$, and the last step is Bayes' rule: $$p(x)\mathcal{N}(\tilde x; x, \sigma^2 I)/p_\sigma(\tilde x) = p(x \mid \tilde x)$$. So [Eq. (2)](#eq-2) and "regressing the marginal score directly" have the same gradient, differing only by a constant independent of $$\theta$$.

**Equivalence to noise prediction.** Let $$s_\theta(\tilde x) = -\epsilon_\theta(\tilde x)/\sigma$$ and substitute into [Eq. (2)](#eq-2):

$$
\mathcal{L}_{\text{DSM}} = \frac{1}{\sigma^2}\,\mathbb{E}\,\big\lVert \epsilon_\theta(x + \sigma\epsilon) - \epsilon\big\rVert^2
$$

The expression inside is exactly the DDPM loss. **A DDPM network that predicts the noise is equivalently learning the score of the noisy data distribution.** This is the source of the statement in the DDPM post that "noise prediction is equivalent to score matching".

**Tweedie's formula.** The optimum above can also be written as a conditional expectation of $$\epsilon$$ and $$x_0$$. In general, for $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$:

<span id="eq-3"></span>

$$
\mathbb{E}[\epsilon \mid x_t] = -\sigma_t\,\nabla \log p_t(x_t),\qquad
\mathbb{E}[x_0 \mid x_t] = \frac{x_t + \sigma_t^2\,\nabla \log p_t(x_t)}{\alpha_t}
\tag{3}
$$

The second equation is called **Tweedie's formula**; step 3 of the worked example in [Section 3.4](#34-a-worked-example-one-pixel) used it. It says that the score points toward "the most likely clean data", with a step size of $$\sigma_t^2$$.

> **Pitfalls**
> - DSM learns the **score of the noisy distribution $$p_\sigma$$**, not the score of $$p_{\text{data}}$$. The smaller $$\sigma$$ is, the closer the two are, but when $$\sigma$$ is too small the variance $$1/\sigma^2$$ of the target $$-\epsilon/\sigma$$ explodes and training becomes hard. This is one of the reasons why [Section 4](#4-ncsn-multiple-noise-levels) uses multiple noise levels.
> - When the network outputs the score directly, the scale of the target differs a lot across $$\sigma$$ ($$\propto 1/\sigma$$). Usually we let the network output $$\epsilon_\theta$$ (whose scale is always 1) and convert it to a score with $$-\epsilon_\theta/\sigma$$. This is the same as multiplying [Eq. (2)](#eq-2) by the weight $$\sigma^2$$.
> - Tweedie's formula has $$\sigma_t^2$$, not $$\sigma_t$$: "score to noise" multiplies by $$-\sigma_t$$; "score to $$x_0$$" multiplies by $$\sigma_t^2$$ and then divides by $$\alpha_t$$.

### 3.3 Two problems with a single noise level

The NCSN paper [[2]](#ref-2) points out that learning the score at one small noise level $$\sigma$$ and then sampling with Langevin runs into two problems. [Section 9.1](#91-the-two-problems-of-langevin) reproduces both on two-dimensional data; here we state the conclusions first.

**Problem 1: the score in low-density regions is not learned accurately.** The DSM loss is an expectation over $$p_\sigma$$, and the training samples lie almost entirely near the data. Regions far from the data have almost no training samples, so the network's output there is unconstrained. But Langevin sampling starts from a random initialization (often in a low-density region), so the very first steps go in the wrong direction. In the experiment of [Section 9.1](#91-the-two-problems-of-langevin), the relative error of the score is about 0.05 near the data and about 4.6 in the low-density region between the two peaks.

**Problem 2: Langevin sampling can hardly determine the proportions of the peaks.** Let $$p = \pi\,p_1 + (1-\pi)\,p_2$$, with the two components far apart. Near $$p_1$$, the contribution of $$p_2$$ is almost zero, so

$$
\nabla \log p(x) \approx \nabla \log\big(\pi\,p_1(x)\big) = \nabla \log p_1(x)
$$

**The weight $$\pi$$ disappears when we take the gradient.** Near each peak, the score only knows "go toward this peak"; it does not know how many samples this peak should get. Langevin sampling would have to hop back and forth between the two peaks several times to get the proportions right, but between them lies a low-density region, and the number of steps needed to cross it grows exponentially with the distance. In actual sampling, each point basically stays in the peak nearest to its initial position, so the proportion is determined by the initialization rather than by $$\pi$$. In the experiment of [Section 9.1](#91-the-two-problems-of-langevin), the true proportion is 0.2 / 0.8; starting from a uniform initialization and running 1000 steps of Langevin with the **exact** score gives a proportion of about 0.51.

### 3.4 A worked example: one pixel

Suppose the data is a single pixel with distribution $$\mathcal{N}(0.6,\ 0.1^2)$$. Add Gaussian noise with standard deviation $$\sigma = 0.5$$; the distribution of the noisy data is $$\mathcal{N}(0.6,\ 0.1^2 + 0.5^2) = \mathcal{N}(0.6,\ 0.26)$$.

1. **Add noise.** Clean pixel $$x_0 = 0.6$$, noise $$\epsilon = -1.2$$ (the same values as in the Background of the DDPM post), noisy pixel $$\tilde x = 0.6 + 0.5 \times (-1.2) = 0$$.
2. **Score of the noisy distribution.** $$\nabla \log p_\sigma(\tilde x) = -(0 - 0.6)/0.26 = 2.31$$, pointing toward 0.6, where the data is.
3. **Denoise with the score (Tweedie's formula, [Section 3.2](#32-denoising-score-matching)).** $$\mathbb{E}[x_0 \mid \tilde x] = \tilde x + \sigma^2 \nabla \log p_\sigma(\tilde x) = 0 + 0.25 \times 2.31 = 0.58$$. Seeing only $$\tilde x = 0$$, the best estimate of the clean pixel is 0.58, close to the true 0.6.
4. **Convert to "predicted noise".** $$\hat\epsilon = -\sigma \nabla \log p_\sigma(\tilde x) = -0.5 \times 2.31 = -1.15$$, close to the true $$-1.2$$.

Steps 3 and 4 show that **the score, the denoised $$\hat x_0$$ and the predicted noise $$\hat\epsilon$$ are three ways of writing the same thing**: knowing one gives the other two.

## 4. NCSN: multiple noise levels

Both problems come from "the noise being too small": with large noise, the noisy distribution $$p_\sigma$$ covers the whole space and the low-density regions disappear; the peaks are smeared out and joined together, and the score can also feel the weights of the peaks. But with large noise, $$p_\sigma$$ is far from the real data. The approach of NCSN [[2]](#ref-2) is to **learn multiple noise levels at the same time**:

$$
\sigma_1 > \sigma_2 > \cdots > \sigma_L
$$

They are usually chosen as a geometric sequence. $$\sigma_1$$ must be large enough (about the maximum distance between two data points) that $$p_{\sigma_1}$$ is close to a wide Gaussian; $$\sigma_L$$ must be small enough that $$p_{\sigma_L} \approx p_{\text{data}}$$.

**Training.** A single network $$s_\theta(x, \sigma)$$ is conditioned on the noise level, and the loss is the weighted sum of the DSM losses of all levels. The weight is $$\lambda(\sigma) = \sigma^2$$, which gives every level the same loss scale:

$$
\mathcal{L} = \sum_{i=1}^{L} \sigma_i^2\;\mathbb{E}\,\Big\lVert s_\theta(x + \sigma_i\epsilon,\ \sigma_i) + \frac{\epsilon}{\sigma_i}\Big\rVert^2
= \sum_{i=1}^{L} \mathbb{E}\,\big\lVert \epsilon_\theta(x + \sigma_i\epsilon,\ \sigma_i) - \epsilon\big\rVert^2
$$

**Sampling: annealed Langevin.** Start from $$\sigma_1$$, run $$K$$ steps of Langevin at each level, and use the result as the initialization of the next level:

$$
\text{for } i = 1, \dots, L:\quad \text{repeat } K \text{ times: }\ x \leftarrow x + \delta_i\, s_\theta(x, \sigma_i) + \sqrt{2\delta_i}\; z,\qquad \delta_i = c\cdot\sigma_i^2
$$

The step size $$\delta_i \propto \sigma_i^2$$ agrees with the statement in [Section 3.1](#31-langevin-dynamics) that "the step size must match the scale of the distribution". At large noise levels, the peaks merge into one, samples can move freely between peaks, and the proportions are determined by the weights of the peaks; as the noise decreases, each sample is gradually "frozen" into one peak. In the experiment of [Section 9.1](#91-the-two-problems-of-langevin), with the same initialization, using 10 noise levels and 100 steps per level changes the proportion of the right peak from 0.51 to 0.78 (true value 0.8).

DDPM and NCSN were developed independently in the same period, but they do almost the same thing: the $$T$$ time steps of DDPM are $$T$$ noise levels, and the "noise prediction" loss is the DSM weighted by $$\lambda = \sigma^2$$. The differences are the way noise is added (DDPM also shrinks the signal at every step) and the way of sampling (DDPM uses ancestral sampling, NCSN uses Langevin). The next section shows that they are two discretizations of the same continuous-time framework.
## 5. Continuous time: SDEs

### 5.1 Writing the noising process as an SDE

NCSN and DDPM both have a finite number of noise levels. The idea of the score SDE [[1]](#ref-1) is to let the number of levels go to infinity and write the noising process as a continuous-time SDE:

<span id="eq-4"></span>

$$
dx = f(x, t)\,dt + g(t)\,dw,\qquad t \in [0, 1]
\tag{4}
$$

with $$x(0) \sim p_{\text{data}}$$ and $$x(1)$$ close to a known simple distribution (the prior). Two common choices correspond to NCSN and DDPM:

**VE SDE (variance exploding, corresponding to NCSN).** Level $$i$$ of NCSN can be seen as adding a little more noise to level $$i-1$$: $$x_i = x_{i-1} + \sqrt{\sigma_i^2 - \sigma_{i-1}^2}\;z$$. As the number of levels goes to infinity this becomes

$$
dx = \sqrt{\frac{d\,[\sigma^2(t)]}{dt}}\;dw,\qquad \sigma(t) = \sigma_{\min}\Big(\frac{\sigma_{\max}}{\sigma_{\min}}\Big)^t
$$

There is no drift, only an ever larger diffusion, and the variance grows from $$\sigma_{\min}^2$$ to $$\sigma_{\max}^2$$, hence the name "variance exploding". The prior is $$\mathcal{N}(0, \sigma_{\max}^2 I)$$.

**VP SDE (variance preserving, corresponding to DDPM).** One step of DDPM is $$x_i = \sqrt{1-\beta_i}\,x_{i-1} + \sqrt{\beta_i}\,z$$. Let $$\beta_i = \beta(t)\,\Delta t$$ and use $$\sqrt{1 - \beta(t)\Delta t} \approx 1 - \tfrac12\beta(t)\Delta t$$:

$$
x_{t+\Delta t} - x_t \approx -\tfrac12\beta(t)\,x_t\,\Delta t + \sqrt{\beta(t)\,\Delta t}\;z
\quad\Longrightarrow\quad
dx = -\tfrac12\beta(t)\,x\,dt + \sqrt{\beta(t)}\;dw
$$

This is exactly the example $$dx = -\tfrac12 x\,dt + dw$$ from [Section 1.3](#13-a-primer-on-stochastic-differential-equations), with a time-varying speed $$\beta(t)$$ added. The linear schedule of DDPM, with $$\beta_i$$ from $$10^{-4}$$ to $$0.02$$ ($$N = 1000$$ steps), corresponds to $$\beta(t)$$ growing linearly from $$\beta_{\min} = 0.1$$ to $$\beta_{\max} = 20$$. When the data has variance 1, the variance of $$x_t$$ stays 1 throughout, hence the name "variance preserving". The prior is $$\mathcal{N}(0, I)$$.

### 5.2 The transition kernel: converting between two sets of coefficients

In both SDEs the drift is a linear function of $$x$$, $$f(x, t) = f(t)\,x$$. In this case, starting from $$x_0$$, $$x_t$$ is Gaussian:

<span id="eq-5"></span>

$$
x_t \mid x_0 \sim \mathcal{N}(\alpha_t x_0,\ \sigma_t^2 I),\qquad
\alpha_t = \exp\!\Big(\int_0^t f(\tau)\,d\tau\Big),\qquad
\sigma_t^2 = \alpha_t^2 \int_0^t \frac{g(\tau)^2}{\alpha_\tau^2}\,d\tau
\tag{5}
$$

That is, **we do not need to actually simulate the SDE during training**; as in DDPM, we add noise in one step, $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$. Conversely, given any pair $$(\alpha_t, \sigma_t)$$, we can also find the corresponding SDE:

<span id="eq-6"></span>

$$
f(t) = \frac{d \log \alpha_t}{dt},\qquad g(t)^2 = \frac{d\sigma_t^2}{dt} - 2\,\frac{d\log\alpha_t}{dt}\,\sigma_t^2
\tag{6}
$$

Check for VP: $$\alpha_t = e^{-\frac12\int_0^t\beta}$$, $$\sigma_t^2 = 1 - \alpha_t^2$$, $$\frac{d\sigma_t^2}{dt} = \beta\alpha_t^2$$, $$-2\frac{d\log\alpha_t}{dt}\sigma_t^2 = \beta(1-\alpha_t^2)$$, and the two terms add up to $$g^2 = \beta$$.

| | $$f(t)$$ | $$g(t)^2$$ | $$\alpha_t$$ | $$\sigma_t$$ | Prior |
|---|---|---|---|---|---|
| VE (NCSN) | 0 | $$\dfrac{d\sigma^2(t)}{dt}$$ | 1 | $$\sigma_{\min}(\sigma_{\max}/\sigma_{\min})^t$$ | $$\mathcal{N}(0, \sigma_{\max}^2 I)$$ |
| VP (DDPM) | $$-\tfrac12\beta(t)$$ | $$\beta(t)$$ | $$e^{-\frac12\int_0^t \beta}$$ | $$\sqrt{1-\alpha_t^2}$$ | $$\mathcal{N}(0, I)$$ |
| Straight path (flow matching, SD3) | $$-\dfrac{1}{1-t}$$ | $$\dfrac{2t}{1-t}$$ | $$1-t$$ | $$t$$ | $$\mathcal{N}(0, I)$$ |

The last row is computed from $$\alpha_t = 1-t$$ and $$\sigma_t = t$$ with [Eq. (6)](#eq-6): $$\frac{d\sigma_t^2}{dt} = 2t$$, $$-2\cdot\frac{-1}{1-t}\cdot t^2 = \frac{2t^2}{1-t}$$, and the sum is $$\frac{2t}{1-t}$$. So **the straight path of flow matching also corresponds to a forward SDE**. Its coefficients diverge as $$t \to 1$$, because $$\alpha_1 = 0$$: the signal is completely erased in finite time.

### 5.3 The reverse SDE

An important result (Anderson, 1982): the forward SDE of [Eq. (4)](#eq-4) has a **time-reversed** SDE which, starting from $$p_1$$ and running time from 1 to 0, produces exactly the same sequence of marginal distributions as the forward one:

<span id="eq-7"></span>

$$
dx = \big[f(x, t) - g(t)^2\,\nabla_x \log p_t(x)\big]\,dt + g(t)\,d\bar w
\tag{7}
$$

Here $$dt$$ is a **negative** time increment, and $$\bar w$$ is Brownian motion in reverse time. Discretizing in the way of [Eq. (0)](#eq-0), with step size $$h > 0$$ going from $$t$$ to $$t - h$$:

<span id="eq-8"></span>

$$
x_{t-h} = x_t - \big[f(x_t, t) - g(t)^2\, s_\theta(x_t, t)\big]\,h + g(t)\sqrt{h}\; z
\tag{8}
$$

Compared with the forward direction there is only one extra term, $$-g^2\nabla\log p_t$$: the forward diffusion spreads the distribution out, and in reverse the score term pulls it back together, with a strength exactly equal to the diffusion strength $$g^2$$ times the score. **The only unknown in the reverse SDE is the score.** Replacing it with a network $$s_\theta(x, t)$$ gives a generative model.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="Trajectories of the forward SDE, the reverse SDE and the probability flow ODE">
  <rect x="40" y="60" width="220" height="200" fill="#f8fafc" stroke="#d0d5dd"/>
  <text x="150.0" y="30" text-anchor="middle">Forward SDE: data → noise</text>
  <text x="150.0" y="48" text-anchor="middle" class="sm">dx = f dt + g dw (random)</text>
  <polyline points="39.8,260.0 39.8,258.3 39.7,256.6 39.6,255.0 39.5,253.3 39.4,251.6 39.2,249.9 39.0,248.2 38.8,246.6 38.5,244.9 38.1,243.2 37.7,241.5 37.3,239.8 36.8,238.2 36.2,236.5 35.6,234.8 34.9,233.1 34.1,231.4 33.3,229.7 32.5,228.1 31.6,226.4 30.7,224.7 29.9,223.0 29.0,221.3 28.2,219.7 27.4,218.0 26.7,216.3 26.1,214.6 25.6,212.9 25.2,211.3 24.9,209.6 24.8,207.9 24.8,206.2 24.9,204.5 25.2,202.9 25.6,201.2 26.1,199.5 26.7,197.8 27.4,196.1 28.2,194.5 29.0,192.8 29.9,191.1 30.7,189.4 31.6,187.7 32.5,186.1 33.3,184.4 34.1,182.7 34.9,181.0 35.6,179.3 36.2,177.6 36.7,176.0 37.3,174.3 37.7,172.6 38.1,170.9 38.4,169.2 38.6,167.6 38.8,165.9 38.9,164.2 39.0,162.5 38.9,160.8 38.8,159.2 38.6,157.5 38.3,155.8 37.9,154.1 37.4,152.4 36.7,150.8 35.8,149.1 34.8,147.4 33.6,145.7 32.1,144.0 30.5,142.4 28.7,140.7 26.7,139.0 24.6,137.3 22.3,135.6 20.0,133.9 17.6,132.3 15.3,130.6 13.1,128.9 11.1,127.2 9.4,125.5 7.9,123.9 6.9,122.2 6.2,120.5 6.0,118.8 6.2,117.1 6.9,115.5 7.9,113.8 9.4,112.1 11.1,110.4 13.1,108.7 15.3,107.1 17.6,105.4 20.0,103.7 22.3,102.0 24.6,100.3 26.7,98.7 28.7,97.0 30.5,95.3 32.2,93.6 33.6,91.9 34.8,90.3 35.9,88.6 36.8,86.9 37.5,85.2 38.1,83.5 38.6,81.8 38.9,80.2 39.2,78.5 39.4,76.8 39.6,75.1 39.7,73.4 39.8,71.8 39.9,70.1 39.9,68.4 39.9,66.7 40.0,65.0 40.0,63.4 40.0,61.7 40.0,60.0" fill="none" stroke="#98a2b3" stroke-width="1.5"/>
  <polyline points="260.1,260.0 260.1,258.3 260.2,256.6 260.2,255.0 260.2,253.3 260.3,251.6 260.3,249.9 260.4,248.2 260.4,246.6 260.5,244.9 260.6,243.2 260.7,241.5 260.8,239.8 261.0,238.2 261.2,236.5 261.3,234.8 261.5,233.1 261.8,231.4 262.0,229.7 262.3,228.1 262.6,226.4 263.0,224.7 263.4,223.0 263.8,221.3 264.3,219.7 264.9,218.0 265.4,216.3 266.0,214.6 266.7,212.9 267.4,211.3 268.2,209.6 269.0,207.9 269.9,206.2 270.8,204.5 271.7,202.9 272.7,201.2 273.8,199.5 274.8,197.8 275.9,196.1 277.1,194.5 278.2,192.8 279.4,191.1 280.6,189.4 281.8,187.7 282.9,186.1 284.1,184.4 285.2,182.7 286.3,181.0 287.4,179.3 288.4,177.6 289.3,176.0 290.2,174.3 291.0,172.6 291.7,170.9 292.3,169.2 292.9,167.6 293.3,165.9 293.7,164.2 293.9,162.5 294.0,160.8 294.0,159.2 293.9,157.5 293.7,155.8 293.4,154.1 292.9,152.4 292.4,150.8 291.8,149.1 291.1,147.4 290.3,145.7 289.4,144.0 288.4,142.4 287.4,140.7 286.4,139.0 285.3,137.3 284.2,135.6 283.0,133.9 281.9,132.3 280.7,130.6 279.5,128.9 278.3,127.2 277.2,125.5 276.0,123.9 274.9,122.2 273.8,120.5 272.8,118.8 271.8,117.1 270.8,115.5 269.9,113.8 269.1,112.1 268.2,110.4 267.5,108.7 266.8,107.1 266.1,105.4 265.5,103.7 264.9,102.0 264.4,100.3 263.9,98.7 263.4,97.0 263.0,95.3 262.7,93.6 262.3,91.9 262.1,90.3 261.8,88.6 261.6,86.9 261.3,85.2 261.2,83.5 261.0,81.8 260.9,80.2 260.7,78.5 260.6,76.8 260.5,75.1 260.5,73.4 260.4,71.8 260.3,70.1 260.3,68.4 260.2,66.7 260.2,65.0 260.2,63.4 260.1,61.7 260.1,60.0" fill="none" stroke="#98a2b3" stroke-width="1.5"/>
  <polyline points="40.2,218.8 41.3,219.0 42.4,218.4 43.5,219.3 44.6,222.4 45.7,222.3 46.8,223.3 47.9,221.6 49.0,221.9 50.1,222.1 51.2,222.5 52.3,222.6 53.4,221.9 54.5,222.1 55.6,223.5 56.7,221.2 57.8,220.2 58.9,220.8 60.0,223.8 61.1,226.3 62.2,227.9 63.3,227.8 64.4,218.6 65.5,214.7 66.6,217.0 67.7,213.5 68.8,214.4 69.9,217.8 71.0,216.3 72.1,220.8 73.2,214.6 74.3,209.8 75.4,211.4 76.5,207.3 77.6,205.5 78.7,202.3 79.8,197.1 80.9,203.5 82.0,201.4 83.1,195.7 84.2,190.9 85.3,191.7 86.4,189.8 87.5,188.0 88.6,188.4 89.7,187.6 90.8,186.2 91.9,190.5 93.0,192.7 94.1,192.5 95.2,192.9 96.3,189.6 97.4,190.9 98.5,190.6 99.6,196.3 100.7,194.5 101.8,191.4 102.9,187.5 104.0,190.8 105.1,189.2 106.2,194.5 107.3,197.0 108.4,191.7 109.5,196.9 110.5,195.0 111.6,200.6 112.7,204.6 113.8,209.4 114.9,206.8 116.0,203.3 117.1,197.2 118.2,191.1 119.3,189.8 120.4,183.1 121.5,182.4 122.6,186.7 123.7,183.2 124.8,183.5 125.9,183.2 127.0,176.6 128.1,174.2 129.2,176.1 130.3,177.4 131.4,172.4 132.5,172.0 133.6,166.6 134.7,159.5 135.8,158.3 136.9,152.9 138.0,157.5 139.1,167.1 140.2,169.2 141.3,161.7 142.4,168.5 143.5,159.4 144.6,157.6 145.7,159.9 146.8,157.2 147.9,153.5 149.0,147.6 150.1,151.5 151.2,140.3 152.3,135.9 153.4,136.9 154.5,131.3 155.6,129.6 156.7,135.2 157.8,126.2 158.9,122.9 160.0,113.4 161.1,113.9 162.2,114.3 163.3,118.0 164.4,124.6 165.5,127.6 166.6,132.3 167.7,131.4 168.8,124.0 169.9,123.6 171.0,116.7 172.1,109.4 173.2,115.1 174.3,117.1 175.4,127.6 176.5,138.0 177.6,133.7 178.7,133.1 179.8,120.4 180.9,122.6 182.0,116.9 183.1,126.9 184.2,122.8 185.3,118.4 186.4,128.8 187.5,115.6 188.6,120.8 189.7,110.0 190.8,105.2 191.9,103.1 193.0,120.1 194.1,133.5 195.2,122.6 196.3,115.2 197.4,117.4 198.5,118.2 199.6,115.6 200.7,111.7 201.8,128.1 202.9,130.7 204.0,139.5 205.1,139.9 206.2,150.1 207.3,140.3 208.4,142.6 209.5,133.9 210.5,133.5 211.6,126.9 212.7,123.7 213.8,116.7 214.9,125.0 216.0,128.6 217.1,124.2 218.2,130.9 219.3,120.9 220.4,123.5 221.5,118.2 222.6,118.2 223.7,116.8 224.8,115.4 225.9,116.9 227.0,112.9 228.1,109.2 229.2,108.3 230.3,118.2 231.4,136.6 232.5,131.5 233.6,145.1 234.7,139.4 235.8,144.0 236.9,130.1 238.0,113.9 239.1,111.4 240.2,102.4 241.3,103.5 242.4,105.5 243.5,122.2 244.6,113.7 245.7,114.0 246.8,111.2 247.9,130.5 249.0,135.3 250.1,135.5 251.2,130.3 252.3,144.7 253.4,150.0 254.5,152.3 255.6,147.6 256.7,147.4 257.8,142.5 258.9,146.8 260.0,138.7" fill="none" stroke="#667085" stroke-width="1.3" opacity="0.9"/>
  <polyline points="40.2,204.1 41.3,205.5 42.4,206.1 43.5,205.9 44.6,206.0 45.7,205.6 46.8,204.1 47.9,207.7 49.0,208.9 50.1,205.9 51.2,201.2 52.3,202.0 53.4,204.4 54.5,206.0 55.6,205.2 56.7,205.3 57.8,200.4 58.9,200.8 60.0,200.8 61.1,198.7 62.2,200.0 63.3,196.0 64.4,197.2 65.5,195.6 66.6,190.2 67.7,189.7 68.8,190.2 69.9,192.4 71.0,196.4 72.1,199.9 73.2,200.2 74.3,198.6 75.4,196.9 76.5,192.9 77.6,187.7 78.7,178.7 79.8,176.2 80.9,173.4 82.0,171.4 83.1,165.4 84.2,163.3 85.3,161.1 86.4,154.3 87.5,149.3 88.6,148.9 89.7,151.5 90.8,150.4 91.9,156.2 93.0,150.2 94.1,142.7 95.2,142.6 96.3,144.2 97.4,143.5 98.5,144.0 99.6,142.0 100.7,147.5 101.8,143.7 102.9,145.5 104.0,143.6 105.1,139.5 106.2,138.0 107.3,139.3 108.4,137.1 109.5,143.0 110.5,134.7 111.6,141.9 112.7,139.2 113.8,138.0 114.9,137.5 116.0,135.5 117.1,137.3 118.2,137.8 119.3,142.5 120.4,137.1 121.5,145.3 122.6,136.6 123.7,134.1 124.8,133.6 125.9,141.4 127.0,139.0 128.1,143.5 129.2,138.9 130.3,128.7 131.4,125.7 132.5,126.8 133.6,127.5 134.7,130.1 135.8,125.3 136.9,119.4 138.0,119.8 139.1,120.0 140.2,118.6 141.3,119.3 142.4,131.3 143.5,123.4 144.6,126.5 145.7,136.3 146.8,146.9 147.9,144.2 149.0,150.1 150.1,154.7 151.2,154.1 152.3,155.7 153.4,145.4 154.5,150.4 155.6,144.2 156.7,147.9 157.8,142.2 158.9,151.9 160.0,145.1 161.1,149.0 162.2,147.0 163.3,144.5 164.4,147.6 165.5,156.1 166.6,154.9 167.7,142.9 168.8,145.1 169.9,149.8 171.0,150.9 172.1,148.1 173.2,150.0 174.3,157.3 175.4,160.8 176.5,148.4 177.6,151.7 178.7,169.9 179.8,173.7 180.9,167.4 182.0,177.3 183.1,178.0 184.2,187.6 185.3,192.9 186.4,194.6 187.5,178.9 188.6,173.1 189.7,176.0 190.8,164.6 191.9,158.5 193.0,144.4 194.1,143.0 195.2,148.4 196.3,134.3 197.4,143.9 198.5,163.2 199.6,160.4 200.7,157.6 201.8,159.7 202.9,158.5 204.0,161.4 205.1,155.8 206.2,163.1 207.3,161.4 208.4,164.4 209.5,156.8 210.5,151.6 211.6,151.4 212.7,156.4 213.8,159.0 214.9,157.9 216.0,161.5 217.1,166.3 218.2,170.8 219.3,165.3 220.4,147.8 221.5,149.1 222.6,159.8 223.7,165.2 224.8,164.1 225.9,157.0 227.0,148.3 228.1,140.9 229.2,142.8 230.3,143.8 231.4,147.5 232.5,143.3 233.6,146.3 234.7,147.2 235.8,143.7 236.9,139.3 238.0,126.7 239.1,133.2 240.2,133.5 241.3,131.4 242.4,141.6 243.5,131.9 244.6,136.6 245.7,121.7 246.8,118.6 247.9,127.6 249.0,130.8 250.1,136.4 251.2,141.1 252.3,119.8 253.4,117.5 254.5,135.4 255.6,117.9 256.7,132.2 257.8,132.3 258.9,124.7 260.0,137.8" fill="none" stroke="#667085" stroke-width="1.3" opacity="0.9"/>
  <polyline points="40.2,192.4 41.3,192.7 42.4,193.3 43.5,190.9 44.6,191.8 45.7,191.7 46.8,195.3 47.9,192.7 49.0,193.4 50.1,193.4 51.2,194.5 52.3,191.6 53.4,190.6 54.5,192.5 55.6,192.6 56.7,191.3 57.8,191.2 58.9,189.3 60.0,191.9 61.1,190.8 62.2,190.3 63.3,186.8 64.4,185.0 65.5,180.5 66.6,178.1 67.7,179.2 68.8,183.4 69.9,184.5 71.0,184.7 72.1,185.3 73.2,185.3 74.3,188.6 75.4,189.1 76.5,184.8 77.6,186.2 78.7,190.1 79.8,188.0 80.9,195.9 82.0,199.9 83.1,201.6 84.2,205.8 85.3,209.8 86.4,207.0 87.5,205.1 88.6,210.9 89.7,209.8 90.8,214.3 91.9,204.0 93.0,203.5 94.1,191.1 95.2,190.5 96.3,193.2 97.4,187.4 98.5,181.7 99.6,180.5 100.7,184.8 101.8,186.1 102.9,178.1 104.0,172.6 105.1,168.1 106.2,184.4 107.3,184.3 108.4,183.5 109.5,179.0 110.5,177.1 111.6,181.3 112.7,185.6 113.8,182.7 114.9,182.4 116.0,177.9 117.1,186.6 118.2,185.8 119.3,188.2 120.4,194.8 121.5,188.4 122.6,192.0 123.7,193.8 124.8,191.6 125.9,185.8 127.0,176.4 128.1,180.5 129.2,170.3 130.3,173.1 131.4,177.3 132.5,185.5 133.6,191.4 134.7,188.3 135.8,184.6 136.9,193.0 138.0,192.4 139.1,186.7 140.2,182.4 141.3,186.8 142.4,183.2 143.5,178.4 144.6,178.1 145.7,179.1 146.8,173.4 147.9,167.6 149.0,169.7 150.1,167.7 151.2,154.8 152.3,148.8 153.4,155.7 154.5,160.4 155.6,162.2 156.7,170.6 157.8,171.8 158.9,161.7 160.0,162.9 161.1,159.2 162.2,162.5 163.3,155.4 164.4,154.0 165.5,145.4 166.6,152.2 167.7,154.2 168.8,160.4 169.9,159.4 171.0,162.0 172.1,157.7 173.2,161.2 174.3,153.6 175.4,154.3 176.5,152.0 177.6,146.6 178.7,143.2 179.8,137.4 180.9,136.6 182.0,152.3 183.1,140.3 184.2,134.8 185.3,135.2 186.4,134.1 187.5,147.5 188.6,159.4 189.7,156.5 190.8,139.8 191.9,134.3 193.0,131.0 194.1,123.6 195.2,106.2 196.3,92.4 197.4,102.1 198.5,97.7 199.6,101.0 200.7,104.9 201.8,100.6 202.9,110.8 204.0,104.4 205.1,124.5 206.2,129.2 207.3,129.8 208.4,140.2 209.5,128.1 210.5,127.8 211.6,128.2 212.7,126.8 213.8,124.5 214.9,123.1 216.0,129.7 217.1,128.4 218.2,129.9 219.3,130.1 220.4,142.2 221.5,164.7 222.6,173.8 223.7,181.2 224.8,174.0 225.9,181.7 227.0,183.6 228.1,180.0 229.2,163.9 230.3,173.3 231.4,182.7 232.5,183.3 233.6,174.5 234.7,167.1 235.8,144.1 236.9,130.1 238.0,125.8 239.1,123.6 240.2,124.5 241.3,129.4 242.4,131.4 243.5,120.1 244.6,104.1 245.7,106.5 246.8,111.5 247.9,126.9 249.0,136.7 250.1,153.5 251.2,166.4 252.3,171.0 253.4,158.6 254.5,170.4 255.6,166.5 256.7,147.3 257.8,156.5 258.9,151.2 260.0,166.5" fill="none" stroke="#667085" stroke-width="1.3" opacity="0.9"/>
  <polyline points="40.2,130.6 41.3,128.9 42.4,128.0 43.5,127.7 44.6,129.4 45.7,133.2 46.8,132.9 47.9,133.3 49.0,133.7 50.1,133.2 51.2,129.3 52.3,127.2 53.4,125.5 54.5,127.3 55.6,125.0 56.7,121.7 57.8,119.5 58.9,121.4 60.0,121.5 61.1,126.0 62.2,128.3 63.3,127.8 64.4,129.7 65.5,125.4 66.6,127.7 67.7,129.1 68.8,126.2 69.9,125.1 71.0,122.8 72.1,124.1 73.2,124.5 74.3,128.2 75.4,127.1 76.5,123.7 77.6,121.5 78.7,117.7 79.8,119.1 80.9,119.5 82.0,122.6 83.1,123.6 84.2,131.3 85.3,136.2 86.4,128.3 87.5,123.6 88.6,124.5 89.7,120.6 90.8,113.1 91.9,108.7 93.0,108.7 94.1,114.3 95.2,112.3 96.3,118.4 97.4,118.4 98.5,120.4 99.6,116.9 100.7,112.3 101.8,117.1 102.9,102.7 104.0,103.0 105.1,118.0 106.2,118.0 107.3,125.8 108.4,128.6 109.5,135.1 110.5,138.4 111.6,146.1 112.7,150.6 113.8,156.7 114.9,157.0 116.0,152.6 117.1,164.9 118.2,169.8 119.3,173.0 120.4,186.8 121.5,188.7 122.6,187.6 123.7,187.4 124.8,187.2 125.9,186.1 127.0,190.8 128.1,192.0 129.2,187.0 130.3,190.4 131.4,182.2 132.5,188.4 133.6,186.9 134.7,186.7 135.8,189.4 136.9,202.6 138.0,198.8 139.1,201.0 140.2,194.3 141.3,194.6 142.4,189.2 143.5,189.4 144.6,193.8 145.7,189.1 146.8,181.2 147.9,186.1 149.0,186.1 150.1,183.3 151.2,175.0 152.3,186.0 153.4,190.4 154.5,185.5 155.6,187.4 156.7,180.3 157.8,178.3 158.9,186.0 160.0,189.5 161.1,186.4 162.2,176.2 163.3,181.2 164.4,173.4 165.5,182.4 166.6,186.0 167.7,191.2 168.8,188.2 169.9,195.3 171.0,199.2 172.1,200.8 173.2,206.6 174.3,208.5 175.4,210.8 176.5,206.9 177.6,205.5 178.7,201.4 179.8,202.8 180.9,196.2 182.0,184.7 183.1,166.5 184.2,150.2 185.3,161.8 186.4,170.1 187.5,177.3 188.6,178.0 189.7,164.0 190.8,174.2 191.9,163.7 193.0,162.1 194.1,149.7 195.2,161.0 196.3,150.6 197.4,151.3 198.5,155.7 199.6,147.8 200.7,152.6 201.8,163.7 202.9,158.3 204.0,169.1 205.1,175.8 206.2,189.7 207.3,178.7 208.4,178.8 209.5,173.7 210.5,188.3 211.6,198.4 212.7,209.8 213.8,205.7 214.9,202.8 216.0,199.5 217.1,216.4 218.2,224.9 219.3,214.4 220.4,215.9 221.5,201.2 222.6,199.8 223.7,192.6 224.8,198.2 225.9,201.7 227.0,193.8 228.1,185.6 229.2,189.8 230.3,180.2 231.4,181.9 232.5,180.4 233.6,189.1 234.7,177.5 235.8,176.3 236.9,169.3 238.0,176.4 239.1,176.3 240.2,176.7 241.3,178.1 242.4,172.7 243.5,186.2 244.6,196.1 245.7,185.7 246.8,182.2 247.9,178.7 249.0,167.6 250.1,157.9 251.2,160.2 252.3,185.4 253.4,186.8 254.5,173.5 255.6,173.9 256.7,184.8 257.8,196.1 258.9,187.4 260.0,189.7" fill="none" stroke="#667085" stroke-width="1.3" opacity="0.9"/>
  <polyline points="40.2,120.3 41.3,120.4 42.4,119.7 43.5,119.8 44.6,118.2 45.7,116.9 46.8,118.9 47.9,116.3 49.0,116.2 50.1,117.0 51.2,118.5 52.3,113.2 53.4,109.8 54.5,109.3 55.6,111.7 56.7,111.1 57.8,112.2 58.9,111.7 60.0,112.4 61.1,116.6 62.2,119.8 63.3,121.1 64.4,121.5 65.5,121.2 66.6,118.3 67.7,119.6 68.8,117.7 69.9,120.5 71.0,122.8 72.1,115.7 73.2,115.5 74.3,120.9 75.4,120.6 76.5,122.4 77.6,122.4 78.7,122.1 79.8,120.0 80.9,124.6 82.0,125.1 83.1,123.3 84.2,122.7 85.3,118.8 86.4,115.0 87.5,115.8 88.6,111.9 89.7,114.1 90.8,118.8 91.9,126.5 93.0,126.9 94.1,136.9 95.2,133.9 96.3,130.9 97.4,130.2 98.5,123.0 99.6,125.0 100.7,124.9 101.8,130.8 102.9,130.0 104.0,137.0 105.1,138.7 106.2,130.3 107.3,129.9 108.4,135.4 109.5,135.5 110.5,132.8 111.6,125.3 112.7,120.3 113.8,133.6 114.9,137.2 116.0,136.6 117.1,139.9 118.2,136.7 119.3,134.6 120.4,131.6 121.5,132.0 122.6,129.8 123.7,128.7 124.8,133.0 125.9,136.7 127.0,125.5 128.1,116.3 129.2,112.2 130.3,112.9 131.4,118.6 132.5,121.4 133.6,123.6 134.7,138.4 135.8,139.1 136.9,143.3 138.0,138.4 139.1,134.0 140.2,132.0 141.3,126.2 142.4,128.3 143.5,134.7 144.6,136.8 145.7,128.4 146.8,129.3 147.9,134.5 149.0,134.6 150.1,139.5 151.2,138.4 152.3,140.8 153.4,146.2 154.5,142.5 155.6,139.6 156.7,142.4 157.8,139.4 158.9,150.7 160.0,149.0 161.1,141.2 162.2,129.6 163.3,127.6 164.4,127.2 165.5,122.8 166.6,125.5 167.7,111.2 168.8,110.8 169.9,119.8 171.0,117.9 172.1,122.8 173.2,126.2 174.3,122.5 175.4,130.4 176.5,131.0 177.6,120.9 178.7,121.0 179.8,123.2 180.9,124.0 182.0,125.8 183.1,131.0 184.2,123.7 185.3,130.5 186.4,132.9 187.5,145.2 188.6,149.8 189.7,135.1 190.8,129.8 191.9,134.7 193.0,129.0 194.1,133.4 195.2,136.2 196.3,144.1 197.4,154.7 198.5,157.8 199.6,144.6 200.7,146.0 201.8,148.5 202.9,156.0 204.0,157.3 205.1,140.6 206.2,145.0 207.3,147.0 208.4,143.2 209.5,154.4 210.5,155.0 211.6,163.9 212.7,174.6 213.8,177.3 214.9,178.3 216.0,180.4 217.1,180.9 218.2,186.2 219.3,193.1 220.4,175.3 221.5,171.4 222.6,152.7 223.7,151.8 224.8,146.3 225.9,147.0 227.0,139.9 228.1,132.2 229.2,140.4 230.3,136.2 231.4,133.2 232.5,127.7 233.6,127.7 234.7,132.2 235.8,137.9 236.9,137.9 238.0,150.5 239.1,143.6 240.2,156.9 241.3,155.0 242.4,151.4 243.5,158.5 244.6,163.3 245.7,170.1 246.8,155.8 247.9,162.7 249.0,158.2 250.1,158.7 251.2,173.8 252.3,173.6 253.4,182.3 254.5,196.5 255.6,199.8 256.7,191.0 257.8,176.7 258.9,182.3 260.0,175.8" fill="none" stroke="#667085" stroke-width="1.3" opacity="0.9"/>
  <polyline points="40.2,108.5 41.3,108.9 42.4,109.5 43.5,108.1 44.6,106.7 45.7,105.6 46.8,107.5 47.9,106.2 49.0,110.6 50.1,109.5 51.2,112.1 52.3,114.2 53.4,115.5 54.5,115.5 55.6,114.8 56.7,110.7 57.8,107.6 58.9,106.4 60.0,104.3 61.1,105.2 62.2,107.1 63.3,109.2 64.4,110.8 65.5,110.0 66.6,106.3 67.7,110.1 68.8,114.3 69.9,117.1 71.0,107.6 72.1,109.3 73.2,107.5 74.3,109.7 75.4,106.3 76.5,112.8 77.6,110.9 78.7,108.2 79.8,108.8 80.9,111.6 82.0,108.8 83.1,105.4 84.2,109.6 85.3,109.1 86.4,105.9 87.5,107.7 88.6,105.6 89.7,104.1 90.8,102.0 91.9,109.6 93.0,111.4 94.1,109.2 95.2,103.2 96.3,104.4 97.4,105.0 98.5,105.8 99.6,106.5 100.7,105.4 101.8,110.9 102.9,103.3 104.0,102.8 105.1,103.4 106.2,104.8 107.3,106.7 108.4,105.7 109.5,106.5 110.5,115.6 111.6,114.4 112.7,113.0 113.8,116.5 114.9,110.0 116.0,104.2 117.1,116.8 118.2,115.8 119.3,123.3 120.4,118.9 121.5,126.1 122.6,115.3 123.7,121.9 124.8,126.4 125.9,130.9 127.0,126.8 128.1,129.9 129.2,126.2 130.3,123.6 131.4,124.3 132.5,125.2 133.6,128.8 134.7,127.7 135.8,119.9 136.9,120.5 138.0,121.8 139.1,127.9 140.2,127.2 141.3,125.6 142.4,120.0 143.5,122.8 144.6,123.8 145.7,125.8 146.8,133.8 147.9,124.3 149.0,123.2 150.1,120.6 151.2,121.3 152.3,117.7 153.4,122.1 154.5,118.5 155.6,125.4 156.7,132.2 157.8,128.2 158.9,123.8 160.0,112.8 161.1,113.9 162.2,120.8 163.3,121.5 164.4,128.5 165.5,135.7 166.6,129.1 167.7,133.7 168.8,152.8 169.9,152.6 171.0,147.1 172.1,151.1 173.2,150.0 174.3,153.8 175.4,155.8 176.5,149.9 177.6,146.0 178.7,143.0 179.8,130.3 180.9,126.6 182.0,122.2 183.1,114.7 184.2,106.4 185.3,108.0 186.4,112.0 187.5,119.1 188.6,125.8 189.7,115.3 190.8,118.5 191.9,130.1 193.0,132.9 194.1,135.7 195.2,150.9 196.3,144.9 197.4,147.6 198.5,155.6 199.6,160.9 200.7,161.9 201.8,158.6 202.9,152.1 204.0,150.7 205.1,146.7 206.2,154.9 207.3,146.4 208.4,164.3 209.5,166.3 210.5,163.2 211.6,161.7 212.7,177.2 213.8,171.2 214.9,165.5 216.0,176.9 217.1,183.1 218.2,187.4 219.3,175.9 220.4,169.9 221.5,180.7 222.6,180.7 223.7,184.0 224.8,182.0 225.9,182.9 227.0,172.2 228.1,160.5 229.2,145.0 230.3,151.7 231.4,163.3 232.5,170.8 233.6,170.5 234.7,174.3 235.8,173.6 236.9,183.3 238.0,170.7 239.1,166.1 240.2,163.2 241.3,164.4 242.4,165.9 243.5,169.1 244.6,144.0 245.7,137.1 246.8,137.2 247.9,136.5 249.0,135.1 250.1,133.6 251.2,130.4 252.3,131.8 253.4,133.2 254.5,147.3 255.6,146.0 256.7,137.2 257.8,136.2 258.9,135.4 260.0,129.7" fill="none" stroke="#667085" stroke-width="1.3" opacity="0.9"/>
  <text x="40" y="278" class="sm">t = 0 (data)</text>
  <text x="260" y="278" text-anchor="end" class="sm">t = 1 (noise)</text>
  <rect x="290" y="60" width="220" height="200" fill="#f8fafc" stroke="#d0d5dd"/>
  <text x="400.0" y="30" text-anchor="middle">Reverse SDE: noise → data</text>
  <text x="400.0" y="48" text-anchor="middle" class="sm">Score cancels diffusion (random)</text>
  <polyline points="289.8,260.0 289.8,258.3 289.7,256.6 289.6,255.0 289.5,253.3 289.4,251.6 289.2,249.9 289.0,248.2 288.8,246.6 288.5,244.9 288.1,243.2 287.7,241.5 287.3,239.8 286.8,238.2 286.2,236.5 285.6,234.8 284.9,233.1 284.1,231.4 283.3,229.7 282.5,228.1 281.6,226.4 280.7,224.7 279.9,223.0 279.0,221.3 278.2,219.7 277.4,218.0 276.7,216.3 276.1,214.6 275.6,212.9 275.2,211.3 274.9,209.6 274.8,207.9 274.8,206.2 274.9,204.5 275.2,202.9 275.6,201.2 276.1,199.5 276.7,197.8 277.4,196.1 278.2,194.5 279.0,192.8 279.9,191.1 280.7,189.4 281.6,187.7 282.5,186.1 283.3,184.4 284.1,182.7 284.9,181.0 285.6,179.3 286.2,177.6 286.7,176.0 287.3,174.3 287.7,172.6 288.1,170.9 288.4,169.2 288.6,167.6 288.8,165.9 288.9,164.2 289.0,162.5 288.9,160.8 288.8,159.2 288.6,157.5 288.3,155.8 287.9,154.1 287.4,152.4 286.7,150.8 285.8,149.1 284.8,147.4 283.6,145.7 282.1,144.0 280.5,142.4 278.7,140.7 276.7,139.0 274.6,137.3 272.3,135.6 270.0,133.9 267.6,132.3 265.3,130.6 263.1,128.9 261.1,127.2 259.4,125.5 257.9,123.9 256.9,122.2 256.2,120.5 256.0,118.8 256.2,117.1 256.9,115.5 257.9,113.8 259.4,112.1 261.1,110.4 263.1,108.7 265.3,107.1 267.6,105.4 270.0,103.7 272.3,102.0 274.6,100.3 276.7,98.7 278.7,97.0 280.5,95.3 282.2,93.6 283.6,91.9 284.8,90.3 285.9,88.6 286.8,86.9 287.5,85.2 288.1,83.5 288.6,81.8 288.9,80.2 289.2,78.5 289.4,76.8 289.6,75.1 289.7,73.4 289.8,71.8 289.9,70.1 289.9,68.4 289.9,66.7 290.0,65.0 290.0,63.4 290.0,61.7 290.0,60.0" fill="none" stroke="#98a2b3" stroke-width="1.5"/>
  <polyline points="510.1,260.0 510.1,258.3 510.2,256.6 510.2,255.0 510.2,253.3 510.3,251.6 510.3,249.9 510.4,248.2 510.4,246.6 510.5,244.9 510.6,243.2 510.7,241.5 510.8,239.8 511.0,238.2 511.2,236.5 511.3,234.8 511.5,233.1 511.8,231.4 512.0,229.7 512.3,228.1 512.6,226.4 513.0,224.7 513.4,223.0 513.8,221.3 514.3,219.7 514.9,218.0 515.4,216.3 516.0,214.6 516.7,212.9 517.4,211.3 518.2,209.6 519.0,207.9 519.9,206.2 520.8,204.5 521.7,202.9 522.7,201.2 523.8,199.5 524.8,197.8 525.9,196.1 527.1,194.5 528.2,192.8 529.4,191.1 530.6,189.4 531.8,187.7 532.9,186.1 534.1,184.4 535.2,182.7 536.3,181.0 537.4,179.3 538.4,177.6 539.3,176.0 540.2,174.3 541.0,172.6 541.7,170.9 542.3,169.2 542.9,167.6 543.3,165.9 543.7,164.2 543.9,162.5 544.0,160.8 544.0,159.2 543.9,157.5 543.7,155.8 543.4,154.1 542.9,152.4 542.4,150.8 541.8,149.1 541.1,147.4 540.3,145.7 539.4,144.0 538.4,142.4 537.4,140.7 536.4,139.0 535.3,137.3 534.2,135.6 533.0,133.9 531.9,132.3 530.7,130.6 529.5,128.9 528.3,127.2 527.2,125.5 526.0,123.9 524.9,122.2 523.8,120.5 522.8,118.8 521.8,117.1 520.8,115.5 519.9,113.8 519.1,112.1 518.2,110.4 517.5,108.7 516.8,107.1 516.1,105.4 515.5,103.7 514.9,102.0 514.4,100.3 513.9,98.7 513.4,97.0 513.0,95.3 512.7,93.6 512.3,91.9 512.1,90.3 511.8,88.6 511.6,86.9 511.3,85.2 511.2,83.5 511.0,81.8 510.9,80.2 510.7,78.5 510.6,76.8 510.5,75.1 510.5,73.4 510.4,71.8 510.3,70.1 510.3,68.4 510.2,66.7 510.2,65.0 510.2,63.4 510.1,61.7 510.1,60.0" fill="none" stroke="#98a2b3" stroke-width="1.5"/>
  <polyline points="290.2,206.5 291.3,207.4 292.4,208.0 293.5,207.0 294.6,205.6 295.7,205.7 296.8,204.7 297.9,203.9 299.0,204.7 300.1,205.3 301.2,201.5 302.3,205.5 303.4,201.8 304.5,200.5 305.6,201.4 306.7,201.2 307.8,201.5 308.9,206.1 310.0,202.1 311.1,203.7 312.2,200.7 313.3,199.2 314.4,200.7 315.5,201.9 316.6,206.8 317.7,204.8 318.8,203.2 319.9,206.3 321.0,205.4 322.1,201.5 323.2,207.8 324.3,206.9 325.4,211.4 326.5,202.4 327.6,208.8 328.7,209.7 329.8,216.5 330.9,226.1 332.0,229.2 333.1,228.4 334.2,230.7 335.3,227.9 336.4,226.9 337.5,232.2 338.6,222.8 339.7,224.0 340.8,222.9 341.9,227.5 343.0,227.4 344.1,236.9 345.2,234.3 346.3,224.6 347.4,218.7 348.5,216.6 349.6,209.0 350.7,204.0 351.8,212.6 352.9,220.7 354.0,218.9 355.1,215.1 356.2,213.9 357.3,211.8 358.4,209.7 359.5,213.6 360.5,212.1 361.6,208.6 362.7,203.8 363.8,207.9 364.9,212.3 366.0,212.4 367.1,219.8 368.2,221.5 369.3,221.4 370.4,230.1 371.5,238.5 372.6,242.6 373.7,248.3 374.8,250.8 375.9,247.1 377.0,247.9 378.1,248.6 379.2,247.0 380.3,249.2 381.4,255.2 382.5,242.6 383.6,240.3 384.7,242.7 385.8,239.7 386.9,222.4 388.0,231.4 389.1,228.3 390.2,220.9 391.3,220.3 392.4,211.6 393.5,217.1 394.6,205.7 395.7,195.6 396.8,187.1 397.9,172.5 399.0,170.8 400.1,163.9 401.2,165.6 402.3,162.3 403.4,158.7 404.5,150.2 405.6,151.2 406.7,145.5 407.8,144.1 408.9,140.4 410.0,152.3 411.1,147.9 412.2,152.3 413.3,163.5 414.4,160.4 415.5,166.6 416.6,158.3 417.7,158.3 418.8,142.4 419.9,161.6 421.0,160.0 422.1,166.2 423.2,174.0 424.3,159.6 425.4,156.3 426.5,143.9 427.6,141.6 428.7,149.3 429.8,149.1 430.9,152.1 432.0,130.3 433.1,136.5 434.2,130.8 435.3,126.1 436.4,115.4 437.5,128.7 438.6,131.9 439.7,129.6 440.8,136.3 441.9,135.0 443.0,136.3 444.1,137.3 445.2,165.7 446.3,153.3 447.4,140.8 448.5,147.5 449.6,156.9 450.7,154.5 451.8,150.4 452.9,155.3 454.0,158.7 455.1,149.1 456.2,152.1 457.3,157.1 458.4,165.1 459.5,174.4 460.5,171.7 461.6,171.0 462.7,180.2 463.8,177.4 464.9,178.2 466.0,178.6 467.1,181.4 468.2,200.4 469.3,210.3 470.4,210.8 471.5,218.6 472.6,215.1 473.7,223.2 474.8,231.6 475.9,240.8 477.0,240.3 478.1,227.2 479.2,230.3 480.3,241.2 481.4,224.9 482.5,204.1 483.6,215.5 484.7,209.6 485.8,209.7 486.9,214.7 488.0,205.3 489.1,212.5 490.2,201.4 491.3,204.4 492.4,195.0 493.5,204.1 494.6,207.7 495.7,201.4 496.8,202.7 497.9,205.9 499.0,213.9 500.1,217.7 501.2,223.4 502.3,242.6 503.4,227.9 504.5,218.9 505.6,234.0 506.7,225.6 507.8,225.5 508.9,203.4 510.0,212.9" fill="none" stroke="#e0662b" stroke-width="1.3" opacity="0.9"/>
  <polyline points="290.2,199.2 291.3,200.2 292.4,201.3 293.5,201.0 294.6,201.0 295.7,205.9 296.8,207.3 297.9,206.0 299.0,207.4 300.1,203.4 301.2,204.0 302.3,204.2 303.4,207.5 304.5,204.4 305.6,210.8 306.7,209.4 307.8,209.7 308.9,213.2 310.0,210.5 311.1,213.8 312.2,218.7 313.3,222.5 314.4,226.3 315.5,221.9 316.6,221.1 317.7,222.8 318.8,223.4 319.9,221.3 321.0,227.1 322.1,226.8 323.2,224.6 324.3,222.3 325.4,224.5 326.5,227.6 327.6,227.5 328.7,222.5 329.8,230.2 330.9,223.2 332.0,218.1 333.1,217.7 334.2,218.9 335.3,211.9 336.4,209.6 337.5,207.4 338.6,209.6 339.7,210.1 340.8,203.5 341.9,205.7 343.0,204.1 344.1,201.8 345.2,194.7 346.3,201.5 347.4,204.0 348.5,215.6 349.6,218.8 350.7,214.9 351.8,227.5 352.9,227.2 354.0,224.1 355.1,215.0 356.2,212.9 357.3,204.2 358.4,205.4 359.5,193.1 360.5,201.6 361.6,204.0 362.7,191.5 363.8,196.5 364.9,188.2 366.0,192.1 367.1,207.6 368.2,207.5 369.3,212.2 370.4,210.1 371.5,210.4 372.6,214.7 373.7,203.7 374.8,216.6 375.9,218.4 377.0,203.6 378.1,194.6 379.2,189.4 380.3,182.3 381.4,182.5 382.5,184.2 383.6,190.4 384.7,194.1 385.8,198.4 386.9,187.2 388.0,191.0 389.1,187.7 390.2,182.3 391.3,182.4 392.4,189.7 393.5,201.6 394.6,198.7 395.7,194.8 396.8,188.4 397.9,193.9 399.0,200.3 400.1,199.0 401.2,190.5 402.3,180.9 403.4,180.6 404.5,188.1 405.6,185.2 406.7,186.8 407.8,180.1 408.9,183.1 410.0,181.5 411.1,181.6 412.2,178.3 413.3,182.6 414.4,182.2 415.5,177.7 416.6,183.5 417.7,169.6 418.8,167.8 419.9,168.2 421.0,162.3 422.1,150.2 423.2,155.2 424.3,149.8 425.4,145.9 426.5,148.5 427.6,141.0 428.7,148.2 429.8,151.7 430.9,165.4 432.0,169.8 433.1,167.0 434.2,170.2 435.3,158.2 436.4,159.1 437.5,165.5 438.6,184.0 439.7,193.1 440.8,195.1 441.9,200.0 443.0,208.0 444.1,212.0 445.2,208.6 446.3,218.2 447.4,224.3 448.5,223.8 449.6,222.2 450.7,215.2 451.8,218.6 452.9,212.4 454.0,208.0 455.1,202.8 456.2,202.4 457.3,204.6 458.4,197.3 459.5,185.5 460.5,178.3 461.6,187.4 462.7,195.9 463.8,190.5 464.9,201.5 466.0,227.5 467.1,229.0 468.2,242.7 469.3,244.8 470.4,245.2 471.5,238.2 472.6,234.1 473.7,239.3 474.8,247.2 475.9,241.2 477.0,230.1 478.1,240.4 479.2,219.1 480.3,225.4 481.4,237.5 482.5,240.5 483.6,232.6 484.7,214.0 485.8,212.1 486.9,219.8 488.0,221.5 489.1,230.6 490.2,235.5 491.3,237.5 492.4,236.3 493.5,218.1 494.6,212.8 495.7,212.3 496.8,219.4 497.9,219.5 499.0,202.9 500.1,197.0 501.2,202.1 502.3,196.4 503.4,203.3 504.5,200.7 505.6,183.6 506.7,180.6 507.8,176.3 508.9,190.6 510.0,189.4" fill="none" stroke="#e0662b" stroke-width="1.3" opacity="0.9"/>
  <polyline points="290.2,132.2 291.3,131.7 292.4,131.4 293.5,129.6 294.6,132.0 295.7,133.1 296.8,133.0 297.9,133.3 299.0,130.2 300.1,126.3 301.2,124.2 302.3,126.6 303.4,127.5 304.5,126.6 305.6,125.0 306.7,123.7 307.8,126.1 308.9,122.0 310.0,121.5 311.1,119.7 312.2,116.3 313.3,120.2 314.4,120.8 315.5,119.0 316.6,121.2 317.7,123.2 318.8,121.1 319.9,124.8 321.0,124.3 322.1,117.9 323.2,118.5 324.3,119.2 325.4,115.4 326.5,113.2 327.6,115.2 328.7,118.0 329.8,119.1 330.9,119.8 332.0,109.3 333.1,113.5 334.2,109.4 335.3,102.1 336.4,104.7 337.5,100.1 338.6,101.5 339.7,98.2 340.8,103.0 341.9,95.7 343.0,93.4 344.1,94.2 345.2,105.2 346.3,103.4 347.4,103.6 348.5,98.8 349.6,92.2 350.7,91.1 351.8,89.8 352.9,91.4 354.0,89.3 355.1,79.5 356.2,82.4 357.3,82.1 358.4,83.7 359.5,78.7 360.5,78.3 361.6,72.0 362.7,60.1 363.8,56.1 364.9,55.3 366.0,57.1 367.1,64.6 368.2,68.2 369.3,71.5 370.4,68.3 371.5,71.0 372.6,74.3 373.7,72.1 374.8,70.8 375.9,74.0 377.0,70.4 378.1,73.0 379.2,78.9 380.3,78.8 381.4,78.4 382.5,78.2 383.6,77.4 384.7,69.7 385.8,75.5 386.9,73.8 388.0,84.3 389.1,81.8 390.2,85.2 391.3,79.1 392.4,90.1 393.5,84.3 394.6,98.3 395.7,96.4 396.8,102.3 397.9,91.2 399.0,100.9 400.1,98.0 401.2,101.1 402.3,106.9 403.4,108.1 404.5,123.6 405.6,133.9 406.7,137.5 407.8,129.4 408.9,141.1 410.0,137.9 411.1,153.3 412.2,153.6 413.3,147.8 414.4,159.5 415.5,168.7 416.6,149.0 417.7,153.0 418.8,141.7 419.9,133.3 421.0,139.1 422.1,143.0 423.2,138.6 424.3,138.3 425.4,141.8 426.5,145.8 427.6,146.6 428.7,150.4 429.8,142.0 430.9,145.9 432.0,149.4 433.1,158.2 434.2,146.0 435.3,148.6 436.4,149.5 437.5,146.3 438.6,150.7 439.7,156.9 440.8,145.6 441.9,150.6 443.0,153.3 444.1,153.8 445.2,157.3 446.3,157.0 447.4,165.0 448.5,159.3 449.6,161.9 450.7,181.1 451.8,181.8 452.9,171.4 454.0,162.3 455.1,160.9 456.2,157.3 457.3,157.4 458.4,154.4 459.5,154.0 460.5,153.0 461.6,147.0 462.7,145.5 463.8,139.3 464.9,149.8 466.0,154.7 467.1,139.2 468.2,148.2 469.3,148.5 470.4,135.0 471.5,128.1 472.6,138.7 473.7,148.9 474.8,155.0 475.9,146.9 477.0,150.9 478.1,146.8 479.2,152.5 480.3,168.3 481.4,165.9 482.5,169.7 483.6,177.1 484.7,182.9 485.8,180.7 486.9,181.5 488.0,167.9 489.1,159.1 490.2,171.1 491.3,181.4 492.4,168.0 493.5,162.1 494.6,153.7 495.7,144.2 496.8,157.7 497.9,168.2 499.0,161.3 500.1,144.2 501.2,146.5 502.3,135.0 503.4,140.7 504.5,158.8 505.6,167.7 506.7,171.2 507.8,168.3 508.9,174.1 510.0,170.3" fill="none" stroke="#e0662b" stroke-width="1.3" opacity="0.9"/>
  <polyline points="290.2,201.2 291.3,200.6 292.4,201.4 293.5,200.7 294.6,201.7 295.7,197.8 296.8,198.5 297.9,199.2 299.0,201.9 300.1,201.4 301.2,199.0 302.3,202.9 303.4,204.5 304.5,204.8 305.6,207.1 306.7,207.1 307.8,207.3 308.9,206.7 310.0,209.4 311.1,206.1 312.2,203.4 313.3,201.5 314.4,199.5 315.5,197.3 316.6,199.1 317.7,200.1 318.8,202.1 319.9,194.2 321.0,195.9 322.1,195.6 323.2,197.9 324.3,196.7 325.4,196.2 326.5,197.0 327.6,195.4 328.7,196.3 329.8,189.9 330.9,189.9 332.0,188.2 333.1,182.2 334.2,179.8 335.3,176.9 336.4,176.2 337.5,176.1 338.6,181.3 339.7,180.6 340.8,174.3 341.9,173.5 343.0,177.1 344.1,177.3 345.2,177.6 346.3,182.2 347.4,183.2 348.5,182.2 349.6,179.2 350.7,172.0 351.8,173.5 352.9,175.1 354.0,177.2 355.1,173.8 356.2,177.4 357.3,181.6 358.4,179.7 359.5,178.4 360.5,169.4 361.6,162.8 362.7,162.8 363.8,160.6 364.9,155.9 366.0,160.9 367.1,163.9 368.2,160.0 369.3,169.2 370.4,172.0 371.5,172.9 372.6,174.7 373.7,168.7 374.8,167.1 375.9,168.3 377.0,165.4 378.1,165.8 379.2,177.5 380.3,178.8 381.4,180.4 382.5,181.1 383.6,184.5 384.7,184.5 385.8,182.4 386.9,166.4 388.0,163.1 389.1,158.3 390.2,157.5 391.3,149.2 392.4,152.8 393.5,147.4 394.6,131.3 395.7,131.2 396.8,129.0 397.9,128.1 399.0,134.4 400.1,139.5 401.2,144.1 402.3,155.8 403.4,157.1 404.5,155.2 405.6,161.6 406.7,158.1 407.8,151.6 408.9,158.8 410.0,154.5 411.1,143.6 412.2,164.0 413.3,155.2 414.4,156.3 415.5,157.4 416.6,149.6 417.7,159.4 418.8,164.4 419.9,165.6 421.0,170.1 422.1,174.8 423.2,181.6 424.3,175.6 425.4,171.0 426.5,155.6 427.6,155.3 428.7,163.7 429.8,157.8 430.9,169.1 432.0,171.5 433.1,170.1 434.2,171.4 435.3,176.3 436.4,160.8 437.5,161.9 438.6,161.7 439.7,176.4 440.8,165.9 441.9,152.7 443.0,145.7 444.1,136.9 445.2,138.1 446.3,132.0 447.4,145.1 448.5,145.0 449.6,137.9 450.7,126.8 451.8,122.7 452.9,117.5 454.0,125.5 455.1,130.8 456.2,127.8 457.3,140.9 458.4,148.8 459.5,153.4 460.5,160.8 461.6,160.7 462.7,147.8 463.8,149.9 464.9,150.3 466.0,153.6 467.1,142.0 468.2,147.2 469.3,137.7 470.4,137.2 471.5,141.8 472.6,127.5 473.7,131.9 474.8,118.1 475.9,122.8 477.0,119.8 478.1,129.7 479.2,132.8 480.3,128.1 481.4,127.8 482.5,119.1 483.6,125.5 484.7,139.3 485.8,149.9 486.9,150.3 488.0,152.6 489.1,169.7 490.2,173.2 491.3,161.6 492.4,164.2 493.5,171.2 494.6,163.9 495.7,177.5 496.8,185.2 497.9,192.1 499.0,195.3 500.1,181.5 501.2,178.7 502.3,193.0 503.4,196.6 504.5,192.2 505.6,183.0 506.7,174.2 507.8,172.2 508.9,162.6 510.0,151.2" fill="none" stroke="#e0662b" stroke-width="1.3" opacity="0.9"/>
  <polyline points="290.2,128.8 291.3,128.5 292.4,127.8 293.5,125.2 294.6,126.7 295.7,127.4 296.8,127.8 297.9,126.4 299.0,123.6 300.1,120.2 301.2,118.3 302.3,120.9 303.4,118.7 304.5,116.5 305.6,116.2 306.7,117.2 307.8,120.5 308.9,115.6 310.0,111.4 311.1,115.2 312.2,115.8 313.3,111.3 314.4,110.6 315.5,112.8 316.6,111.7 317.7,106.8 318.8,105.3 319.9,103.5 321.0,107.3 322.1,114.2 323.2,111.0 324.3,119.8 325.4,118.5 326.5,120.4 327.6,125.5 328.7,124.6 329.8,123.8 330.9,127.2 332.0,125.9 333.1,120.9 334.2,114.1 335.3,116.7 336.4,114.1 337.5,112.2 338.6,109.9 339.7,113.3 340.8,113.8 341.9,110.1 343.0,112.6 344.1,105.7 345.2,106.3 346.3,106.6 347.4,106.2 348.5,108.6 349.6,113.1 350.7,117.0 351.8,123.2 352.9,122.3 354.0,131.2 355.1,125.3 356.2,125.4 357.3,128.3 358.4,138.1 359.5,145.5 360.5,152.9 361.6,157.3 362.7,154.4 363.8,146.9 364.9,149.9 366.0,151.9 367.1,155.5 368.2,152.9 369.3,152.6 370.4,151.8 371.5,154.0 372.6,149.0 373.7,133.6 374.8,137.8 375.9,139.4 377.0,148.4 378.1,154.6 379.2,153.2 380.3,155.1 381.4,162.5 382.5,160.0 383.6,167.6 384.7,160.3 385.8,155.8 386.9,153.4 388.0,145.8 389.1,143.4 390.2,151.4 391.3,153.2 392.4,155.5 393.5,169.9 394.6,169.8 395.7,167.6 396.8,165.7 397.9,178.7 399.0,182.6 400.1,186.9 401.2,184.4 402.3,178.5 403.4,169.1 404.5,160.6 405.6,166.0 406.7,168.3 407.8,160.5 408.9,157.9 410.0,163.6 411.1,163.9 412.2,171.5 413.3,172.2 414.4,171.8 415.5,164.1 416.6,166.8 417.7,170.4 418.8,168.8 419.9,149.7 421.0,163.3 422.1,161.7 423.2,155.6 424.3,162.4 425.4,165.8 426.5,154.5 427.6,154.5 428.7,153.0 429.8,151.9 430.9,152.1 432.0,160.2 433.1,160.7 434.2,148.4 435.3,156.0 436.4,151.5 437.5,152.6 438.6,147.4 439.7,155.1 440.8,150.5 441.9,156.7 443.0,159.2 444.1,159.1 445.2,150.2 446.3,146.5 447.4,150.1 448.5,157.3 449.6,155.2 450.7,152.1 451.8,152.5 452.9,148.6 454.0,149.6 455.1,132.9 456.2,148.8 457.3,163.8 458.4,157.3 459.5,162.6 460.5,174.3 461.6,181.6 462.7,181.5 463.8,182.9 464.9,176.1 466.0,167.6 467.1,167.1 468.2,181.9 469.3,156.4 470.4,151.1 471.5,149.1 472.6,142.6 473.7,137.0 474.8,128.4 475.9,141.0 477.0,157.6 478.1,163.0 479.2,166.7 480.3,160.8 481.4,165.0 482.5,150.0 483.6,145.4 484.7,132.5 485.8,140.3 486.9,151.5 488.0,151.6 489.1,147.8 490.2,129.2 491.3,142.3 492.4,132.6 493.5,128.6 494.6,120.4 495.7,129.1 496.8,134.9 497.9,142.6 499.0,132.7 500.1,136.5 501.2,142.7 502.3,126.6 503.4,126.0 504.5,131.5 505.6,126.6 506.7,150.8 507.8,138.4 508.9,133.1 510.0,133.5" fill="none" stroke="#e0662b" stroke-width="1.3" opacity="0.9"/>
  <polyline points="290.2,203.9 291.3,202.7 292.4,201.1 293.5,201.3 294.6,202.9 295.7,205.2 296.8,203.9 297.9,200.6 299.0,203.4 300.1,202.7 301.2,204.3 302.3,210.2 303.4,210.1 304.5,208.5 305.6,206.5 306.7,204.0 307.8,204.9 308.9,205.1 310.0,200.0 311.1,200.2 312.2,199.2 313.3,198.3 314.4,195.7 315.5,195.5 316.6,195.2 317.7,192.2 318.8,196.7 319.9,192.1 321.0,190.7 322.1,192.3 323.2,197.3 324.3,197.8 325.4,199.6 326.5,196.5 327.6,195.8 328.7,205.0 329.8,206.3 330.9,205.9 332.0,193.8 333.1,194.6 334.2,198.3 335.3,194.1 336.4,189.3 337.5,193.5 338.6,196.5 339.7,195.0 340.8,197.6 341.9,187.8 343.0,195.1 344.1,190.9 345.2,190.2 346.3,191.6 347.4,198.1 348.5,202.9 349.6,199.8 350.7,198.0 351.8,188.9 352.9,179.4 354.0,180.7 355.1,182.4 356.2,186.0 357.3,185.1 358.4,182.9 359.5,184.7 360.5,182.8 361.6,184.9 362.7,181.9 363.8,178.6 364.9,178.4 366.0,184.2 367.1,181.2 368.2,181.6 369.3,177.5 370.4,173.1 371.5,174.7 372.6,171.7 373.7,181.1 374.8,183.1 375.9,185.5 377.0,188.6 378.1,194.4 379.2,195.0 380.3,189.1 381.4,186.3 382.5,189.5 383.6,192.4 384.7,188.7 385.8,196.9 386.9,190.5 388.0,194.6 389.1,198.2 390.2,198.4 391.3,197.0 392.4,198.1 393.5,197.0 394.6,182.6 395.7,185.6 396.8,184.1 397.9,190.2 399.0,184.7 400.1,185.8 401.2,187.8 402.3,190.9 403.4,185.1 404.5,189.9 405.6,178.1 406.7,191.2 407.8,193.6 408.9,195.6 410.0,197.8 411.1,205.1 412.2,189.1 413.3,179.9 414.4,179.4 415.5,180.7 416.6,188.3 417.7,184.5 418.8,180.0 419.9,188.8 421.0,183.2 422.1,184.4 423.2,187.0 424.3,186.3 425.4,188.0 426.5,172.4 427.6,164.4 428.7,167.3 429.8,161.8 430.9,155.0 432.0,163.1 433.1,162.3 434.2,170.2 435.3,162.8 436.4,158.8 437.5,161.2 438.6,152.7 439.7,152.8 440.8,161.4 441.9,157.1 443.0,161.0 444.1,164.7 445.2,157.5 446.3,162.4 447.4,163.9 448.5,162.1 449.6,165.4 450.7,173.8 451.8,163.2 452.9,156.3 454.0,158.2 455.1,153.4 456.2,147.5 457.3,165.4 458.4,170.8 459.5,151.5 460.5,152.7 461.6,159.0 462.7,170.3 463.8,172.8 464.9,164.1 466.0,157.7 467.1,166.1 468.2,161.1 469.3,164.2 470.4,162.7 471.5,162.0 472.6,154.6 473.7,133.0 474.8,125.9 475.9,125.4 477.0,119.6 478.1,132.3 479.2,139.9 480.3,136.0 481.4,137.0 482.5,146.9 483.6,131.7 484.7,134.6 485.8,118.7 486.9,109.7 488.0,112.6 489.1,116.8 490.2,122.2 491.3,133.4 492.4,129.9 493.5,150.9 494.6,143.9 495.7,148.5 496.8,145.3 497.9,139.1 499.0,134.2 500.1,139.7 501.2,129.0 502.3,127.6 503.4,124.6 504.5,120.2 505.6,118.7 506.7,126.3 507.8,117.3 508.9,116.2 510.0,110.0" fill="none" stroke="#e0662b" stroke-width="1.3" opacity="0.9"/>
  <text x="290" y="278" class="sm">t = 0 (data)</text>
  <text x="510" y="278" text-anchor="end" class="sm">t = 1 (noise)</text>
  <rect x="540" y="60" width="220" height="200" fill="#f8fafc" stroke="#d0d5dd"/>
  <text x="650.0" y="30" text-anchor="middle">Prob. flow ODE: noise → data</text>
  <text x="650.0" y="48" text-anchor="middle" class="sm">Same marginals (deterministic)</text>
  <polyline points="539.8,260.0 539.8,258.3 539.7,256.6 539.6,255.0 539.5,253.3 539.4,251.6 539.2,249.9 539.0,248.2 538.8,246.6 538.5,244.9 538.1,243.2 537.7,241.5 537.3,239.8 536.8,238.2 536.2,236.5 535.6,234.8 534.9,233.1 534.1,231.4 533.3,229.7 532.5,228.1 531.6,226.4 530.7,224.7 529.9,223.0 529.0,221.3 528.2,219.7 527.4,218.0 526.7,216.3 526.1,214.6 525.6,212.9 525.2,211.3 524.9,209.6 524.8,207.9 524.8,206.2 524.9,204.5 525.2,202.9 525.6,201.2 526.1,199.5 526.7,197.8 527.4,196.1 528.2,194.5 529.0,192.8 529.9,191.1 530.7,189.4 531.6,187.7 532.5,186.1 533.3,184.4 534.1,182.7 534.9,181.0 535.6,179.3 536.2,177.6 536.7,176.0 537.3,174.3 537.7,172.6 538.1,170.9 538.4,169.2 538.6,167.6 538.8,165.9 538.9,164.2 539.0,162.5 538.9,160.8 538.8,159.2 538.6,157.5 538.3,155.8 537.9,154.1 537.4,152.4 536.7,150.8 535.8,149.1 534.8,147.4 533.6,145.7 532.1,144.0 530.5,142.4 528.7,140.7 526.7,139.0 524.6,137.3 522.3,135.6 520.0,133.9 517.6,132.3 515.3,130.6 513.1,128.9 511.1,127.2 509.4,125.5 507.9,123.9 506.9,122.2 506.2,120.5 506.0,118.8 506.2,117.1 506.9,115.5 507.9,113.8 509.4,112.1 511.1,110.4 513.1,108.7 515.3,107.1 517.6,105.4 520.0,103.7 522.3,102.0 524.6,100.3 526.7,98.7 528.7,97.0 530.5,95.3 532.2,93.6 533.6,91.9 534.8,90.3 535.9,88.6 536.8,86.9 537.5,85.2 538.1,83.5 538.6,81.8 538.9,80.2 539.2,78.5 539.4,76.8 539.6,75.1 539.7,73.4 539.8,71.8 539.9,70.1 539.9,68.4 539.9,66.7 540.0,65.0 540.0,63.4 540.0,61.7 540.0,60.0" fill="none" stroke="#98a2b3" stroke-width="1.5"/>
  <polyline points="760.1,260.0 760.1,258.3 760.2,256.6 760.2,255.0 760.2,253.3 760.3,251.6 760.3,249.9 760.4,248.2 760.4,246.6 760.5,244.9 760.6,243.2 760.7,241.5 760.8,239.8 761.0,238.2 761.2,236.5 761.3,234.8 761.5,233.1 761.8,231.4 762.0,229.7 762.3,228.1 762.6,226.4 763.0,224.7 763.4,223.0 763.8,221.3 764.3,219.7 764.9,218.0 765.4,216.3 766.0,214.6 766.7,212.9 767.4,211.3 768.2,209.6 769.0,207.9 769.9,206.2 770.8,204.5 771.7,202.9 772.7,201.2 773.8,199.5 774.8,197.8 775.9,196.1 777.1,194.5 778.2,192.8 779.4,191.1 780.6,189.4 781.8,187.7 782.9,186.1 784.1,184.4 785.2,182.7 786.3,181.0 787.4,179.3 788.4,177.6 789.3,176.0 790.2,174.3 791.0,172.6 791.7,170.9 792.3,169.2 792.9,167.6 793.3,165.9 793.7,164.2 793.9,162.5 794.0,160.8 794.0,159.2 793.9,157.5 793.7,155.8 793.4,154.1 792.9,152.4 792.4,150.8 791.8,149.1 791.1,147.4 790.3,145.7 789.4,144.0 788.4,142.4 787.4,140.7 786.4,139.0 785.3,137.3 784.2,135.6 783.0,133.9 781.9,132.3 780.7,130.6 779.5,128.9 778.3,127.2 777.2,125.5 776.0,123.9 774.9,122.2 773.8,120.5 772.8,118.8 771.8,117.1 770.8,115.5 769.9,113.8 769.1,112.1 768.2,110.4 767.5,108.7 766.8,107.1 766.1,105.4 765.5,103.7 764.9,102.0 764.4,100.3 763.9,98.7 763.4,97.0 763.0,95.3 762.7,93.6 762.3,91.9 762.1,90.3 761.8,88.6 761.6,86.9 761.3,85.2 761.2,83.5 761.0,81.8 760.9,80.2 760.7,78.5 760.6,76.8 760.5,75.1 760.5,73.4 760.4,71.8 760.3,70.1 760.3,68.4 760.2,66.7 760.2,65.0 760.2,63.4 760.1,61.7 760.1,60.0" fill="none" stroke="#98a2b3" stroke-width="1.5"/>
  <polyline points="540.2,229.5 541.3,229.5 542.4,229.5 543.5,229.5 544.6,229.4 545.7,229.4 546.8,229.4 547.9,229.4 549.0,229.4 550.1,229.4 551.2,229.3 552.3,229.3 553.4,229.3 554.5,229.2 555.6,229.2 556.7,229.2 557.8,229.1 558.9,229.1 560.0,229.0 561.1,229.0 562.2,228.9 563.3,228.8 564.4,228.8 565.5,228.7 566.6,228.6 567.7,228.5 568.8,228.4 569.9,228.3 571.0,228.2 572.1,228.1 573.2,228.0 574.3,227.9 575.4,227.8 576.5,227.6 577.6,227.5 578.7,227.3 579.8,227.2 580.9,227.0 582.0,226.9 583.1,226.7 584.2,226.5 585.3,226.3 586.4,226.1 587.5,225.9 588.6,225.7 589.7,225.5 590.8,225.3 591.9,225.1 593.0,224.9 594.1,224.6 595.2,224.4 596.3,224.2 597.4,223.9 598.5,223.7 599.6,223.4 600.7,223.2 601.8,222.9 602.9,222.6 604.0,222.4 605.1,222.1 606.2,221.8 607.3,221.5 608.4,221.3 609.5,221.0 610.5,220.7 611.6,220.4 612.7,220.2 613.8,219.9 614.9,219.6 616.0,219.3 617.1,219.0 618.2,218.8 619.3,218.5 620.4,218.2 621.5,218.0 622.6,217.7 623.7,217.5 624.8,217.2 625.9,217.0 627.0,216.7 628.1,216.5 629.2,216.3 630.3,216.1 631.4,215.8 632.5,215.6 633.6,215.4 634.7,215.2 635.8,215.1 636.9,214.9 638.0,214.7 639.1,214.6 640.2,214.4 641.3,214.2 642.4,214.1 643.5,214.0 644.6,213.8 645.7,213.7 646.8,213.6 647.9,213.5 649.0,213.4 650.1,213.3 651.2,213.2 652.3,213.1 653.4,213.0 654.5,213.0 655.6,212.9 656.7,212.8 657.8,212.8 658.9,212.7 660.0,212.7 661.1,212.6 662.2,212.6 663.3,212.5 664.4,212.5 665.5,212.5 666.6,212.4 667.7,212.4 668.8,212.4 669.9,212.4 671.0,212.4 672.1,212.4 673.2,212.3 674.3,212.3 675.4,212.3 676.5,212.3 677.6,212.3 678.7,212.3 679.8,212.3 680.9,212.3 682.0,212.3 683.1,212.3 684.2,212.3 685.3,212.3 686.4,212.3 687.5,212.3 688.6,212.4 689.7,212.4 690.8,212.4 691.9,212.4 693.0,212.4 694.1,212.4 695.2,212.4 696.3,212.4 697.4,212.4 698.5,212.5 699.6,212.5 700.7,212.5 701.8,212.5 702.9,212.5 704.0,212.5 705.1,212.5 706.2,212.5 707.3,212.6 708.4,212.6 709.5,212.6 710.5,212.6 711.6,212.6 712.7,212.6 713.8,212.6 714.9,212.6 716.0,212.7 717.1,212.7 718.2,212.7 719.3,212.7 720.4,212.7 721.5,212.7 722.6,212.7 723.7,212.7 724.8,212.7 725.9,212.8 727.0,212.8 728.1,212.8 729.2,212.8 730.3,212.8 731.4,212.8 732.5,212.8 733.6,212.8 734.7,212.8 735.8,212.8 736.9,212.8 738.0,212.8 739.1,212.9 740.2,212.9 741.3,212.9 742.4,212.9 743.5,212.9 744.6,212.9 745.7,212.9 746.8,212.9 747.9,212.9 749.0,212.9 750.1,212.9 751.2,212.9 752.3,212.9 753.4,212.9 754.5,212.9 755.6,212.9 756.7,212.9 757.8,212.9 758.9,212.9 760.0,212.9" fill="none" stroke="#2a6fdb" stroke-width="1.3" opacity="0.9"/>
  <polyline points="540.2,209.2 541.3,209.2 542.4,209.1 543.5,209.1 544.6,209.1 545.7,209.0 546.8,208.9 547.9,208.8 549.0,208.7 550.1,208.6 551.2,208.5 552.3,208.4 553.4,208.2 554.5,208.1 555.6,207.9 556.7,207.8 557.8,207.6 558.9,207.4 560.0,207.2 561.1,207.0 562.2,206.8 563.3,206.6 564.4,206.3 565.5,206.1 566.6,205.8 567.7,205.6 568.8,205.3 569.9,205.0 571.0,204.7 572.1,204.4 573.2,204.1 574.3,203.8 575.4,203.5 576.5,203.2 577.6,202.9 578.7,202.5 579.8,202.2 580.9,201.8 582.0,201.5 583.1,201.1 584.2,200.8 585.3,200.4 586.4,200.0 587.5,199.6 588.6,199.3 589.7,198.9 590.8,198.5 591.9,198.1 593.0,197.8 594.1,197.4 595.2,197.0 596.3,196.6 597.4,196.3 598.5,195.9 599.6,195.5 600.7,195.2 601.8,194.8 602.9,194.5 604.0,194.2 605.1,193.8 606.2,193.5 607.3,193.2 608.4,192.9 609.5,192.6 610.5,192.4 611.6,192.1 612.7,191.8 613.8,191.6 614.9,191.4 616.0,191.1 617.1,190.9 618.2,190.7 619.3,190.5 620.4,190.3 621.5,190.2 622.6,190.0 623.7,189.9 624.8,189.7 625.9,189.6 627.0,189.5 628.1,189.3 629.2,189.2 630.3,189.1 631.4,189.0 632.5,188.9 633.6,188.9 634.7,188.8 635.8,188.7 636.9,188.6 638.0,188.6 639.1,188.5 640.2,188.5 641.3,188.4 642.4,188.4 643.5,188.4 644.6,188.3 645.7,188.3 646.8,188.3 647.9,188.3 649.0,188.2 650.1,188.2 651.2,188.2 652.3,188.2 653.4,188.2 654.5,188.2 655.6,188.2 656.7,188.2 657.8,188.2 658.9,188.2 660.0,188.2 661.1,188.2 662.2,188.2 663.3,188.2 664.4,188.2 665.5,188.2 666.6,188.3 667.7,188.3 668.8,188.3 669.9,188.3 671.0,188.3 672.1,188.3 673.2,188.4 674.3,188.4 675.4,188.4 676.5,188.4 677.6,188.4 678.7,188.5 679.8,188.5 680.9,188.5 682.0,188.5 683.1,188.5 684.2,188.6 685.3,188.6 686.4,188.6 687.5,188.6 688.6,188.7 689.7,188.7 690.8,188.7 691.9,188.7 693.0,188.7 694.1,188.8 695.2,188.8 696.3,188.8 697.4,188.8 698.5,188.8 699.6,188.9 700.7,188.9 701.8,188.9 702.9,188.9 704.0,188.9 705.1,188.9 706.2,189.0 707.3,189.0 708.4,189.0 709.5,189.0 710.5,189.0 711.6,189.0 712.7,189.1 713.8,189.1 714.9,189.1 716.0,189.1 717.1,189.1 718.2,189.1 719.3,189.1 720.4,189.2 721.5,189.2 722.6,189.2 723.7,189.2 724.8,189.2 725.9,189.2 727.0,189.2 728.1,189.2 729.2,189.2 730.3,189.3 731.4,189.3 732.5,189.3 733.6,189.3 734.7,189.3 735.8,189.3 736.9,189.3 738.0,189.3 739.1,189.3 740.2,189.3 741.3,189.3 742.4,189.3 743.5,189.3 744.6,189.3 745.7,189.4 746.8,189.4 747.9,189.4 749.0,189.4 750.1,189.4 751.2,189.4 752.3,189.4 753.4,189.4 754.5,189.4 755.6,189.4 756.7,189.4 757.8,189.4 758.9,189.4 760.0,189.4" fill="none" stroke="#2a6fdb" stroke-width="1.3" opacity="0.9"/>
  <polyline points="540.2,149.5 541.3,149.5 542.4,149.6 543.5,149.8 544.6,149.9 545.7,150.1 546.8,150.3 547.9,150.6 549.0,150.8 550.1,151.1 551.2,151.4 552.3,151.8 553.4,152.1 554.5,152.5 555.6,152.9 556.7,153.3 557.8,153.7 558.9,154.1 560.0,154.6 561.1,155.0 562.2,155.4 563.3,155.8 564.4,156.3 565.5,156.7 566.6,157.1 567.7,157.5 568.8,157.9 569.9,158.2 571.0,158.6 572.1,158.9 573.2,159.2 574.3,159.6 575.4,159.9 576.5,160.1 577.6,160.4 578.7,160.7 579.8,160.9 580.9,161.2 582.0,161.4 583.1,161.6 584.2,161.8 585.3,162.0 586.4,162.2 587.5,162.4 588.6,162.6 589.7,162.8 590.8,162.9 591.9,163.1 593.0,163.2 594.1,163.4 595.2,163.5 596.3,163.7 597.4,163.8 598.5,163.9 599.6,164.1 600.7,164.2 601.8,164.3 602.9,164.4 604.0,164.6 605.1,164.7 606.2,164.8 607.3,164.9 608.4,165.0 609.5,165.1 610.5,165.2 611.6,165.3 612.7,165.4 613.8,165.5 614.9,165.6 616.0,165.6 617.1,165.7 618.2,165.8 619.3,165.9 620.4,166.0 621.5,166.1 622.6,166.2 623.7,166.2 624.8,166.3 625.9,166.4 627.0,166.5 628.1,166.5 629.2,166.6 630.3,166.7 631.4,166.8 632.5,166.8 633.6,166.9 634.7,167.0 635.8,167.0 636.9,167.1 638.0,167.2 639.1,167.2 640.2,167.3 641.3,167.4 642.4,167.4 643.5,167.5 644.6,167.6 645.7,167.6 646.8,167.7 647.9,167.7 649.0,167.8 650.1,167.9 651.2,167.9 652.3,168.0 653.4,168.0 654.5,168.1 655.6,168.1 656.7,168.2 657.8,168.2 658.9,168.3 660.0,168.3 661.1,168.4 662.2,168.4 663.3,168.5 664.4,168.5 665.5,168.6 666.6,168.6 667.7,168.7 668.8,168.7 669.9,168.8 671.0,168.8 672.1,168.9 673.2,168.9 674.3,168.9 675.4,169.0 676.5,169.0 677.6,169.1 678.7,169.1 679.8,169.1 680.9,169.2 682.0,169.2 683.1,169.2 684.2,169.3 685.3,169.3 686.4,169.3 687.5,169.4 688.6,169.4 689.7,169.4 690.8,169.5 691.9,169.5 693.0,169.5 694.1,169.5 695.2,169.6 696.3,169.6 697.4,169.6 698.5,169.6 699.6,169.7 700.7,169.7 701.8,169.7 702.9,169.7 704.0,169.8 705.1,169.8 706.2,169.8 707.3,169.8 708.4,169.8 709.5,169.9 710.5,169.9 711.6,169.9 712.7,169.9 713.8,169.9 714.9,170.0 716.0,170.0 717.1,170.0 718.2,170.0 719.3,170.0 720.4,170.0 721.5,170.0 722.6,170.0 723.7,170.1 724.8,170.1 725.9,170.1 727.0,170.1 728.1,170.1 729.2,170.1 730.3,170.1 731.4,170.1 732.5,170.1 733.6,170.2 734.7,170.2 735.8,170.2 736.9,170.2 738.0,170.2 739.1,170.2 740.2,170.2 741.3,170.2 742.4,170.2 743.5,170.2 744.6,170.2 745.7,170.2 746.8,170.2 747.9,170.2 749.0,170.3 750.1,170.3 751.2,170.3 752.3,170.3 753.4,170.3 754.5,170.3 755.6,170.3 756.7,170.3 757.8,170.3 758.9,170.3 760.0,170.3" fill="none" stroke="#2a6fdb" stroke-width="1.3" opacity="0.9"/>
  <polyline points="540.2,122.1 541.3,122.1 542.4,122.2 543.5,122.2 544.6,122.3 545.7,122.4 546.8,122.5 547.9,122.6 549.0,122.7 550.1,122.8 551.2,122.9 552.3,123.1 553.4,123.2 554.5,123.4 555.6,123.6 556.7,123.8 557.8,124.0 558.9,124.2 560.0,124.4 561.1,124.7 562.2,124.9 563.3,125.2 564.4,125.4 565.5,125.7 566.6,126.0 567.7,126.3 568.8,126.6 569.9,126.9 571.0,127.2 572.1,127.5 573.2,127.8 574.3,128.2 575.4,128.5 576.5,128.8 577.6,129.2 578.7,129.6 579.8,129.9 580.9,130.3 582.0,130.7 583.1,131.0 584.2,131.4 585.3,131.8 586.4,132.2 587.5,132.6 588.6,133.0 589.7,133.4 590.8,133.7 591.9,134.1 593.0,134.5 594.1,134.9 595.2,135.3 596.3,135.7 597.4,136.1 598.5,136.5 599.6,136.8 600.7,137.2 601.8,137.6 602.9,137.9 604.0,138.3 605.1,138.7 606.2,139.0 607.3,139.3 608.4,139.7 609.5,140.0 610.5,140.3 611.6,140.6 612.7,141.0 613.8,141.3 614.9,141.5 616.0,141.8 617.1,142.1 618.2,142.4 619.3,142.7 620.4,142.9 621.5,143.2 622.6,143.4 623.7,143.6 624.8,143.9 625.9,144.1 627.0,144.3 628.1,144.5 629.2,144.7 630.3,144.9 631.4,145.1 632.5,145.3 633.6,145.5 634.7,145.7 635.8,145.9 636.9,146.0 638.0,146.2 639.1,146.3 640.2,146.5 641.3,146.6 642.4,146.8 643.5,146.9 644.6,147.1 645.7,147.2 646.8,147.3 647.9,147.4 649.0,147.6 650.1,147.7 651.2,147.8 652.3,147.9 653.4,148.0 654.5,148.1 655.6,148.2 656.7,148.3 657.8,148.4 658.9,148.5 660.0,148.6 661.1,148.7 662.2,148.8 663.3,148.8 664.4,148.9 665.5,149.0 666.6,149.1 667.7,149.1 668.8,149.2 669.9,149.3 671.0,149.3 672.1,149.4 673.2,149.5 674.3,149.5 675.4,149.6 676.5,149.6 677.6,149.7 678.7,149.7 679.8,149.8 680.9,149.8 682.0,149.9 683.1,149.9 684.2,150.0 685.3,150.0 686.4,150.1 687.5,150.1 688.6,150.2 689.7,150.2 690.8,150.2 691.9,150.3 693.0,150.3 694.1,150.3 695.2,150.4 696.3,150.4 697.4,150.4 698.5,150.5 699.6,150.5 700.7,150.5 701.8,150.5 702.9,150.6 704.0,150.6 705.1,150.6 706.2,150.6 707.3,150.7 708.4,150.7 709.5,150.7 710.5,150.7 711.6,150.8 712.7,150.8 713.8,150.8 714.9,150.8 716.0,150.8 717.1,150.8 718.2,150.9 719.3,150.9 720.4,150.9 721.5,150.9 722.6,150.9 723.7,150.9 724.8,150.9 725.9,151.0 727.0,151.0 728.1,151.0 729.2,151.0 730.3,151.0 731.4,151.0 732.5,151.0 733.6,151.0 734.7,151.0 735.8,151.1 736.9,151.1 738.0,151.1 739.1,151.1 740.2,151.1 741.3,151.1 742.4,151.1 743.5,151.1 744.6,151.1 745.7,151.1 746.8,151.1 747.9,151.1 749.0,151.1 750.1,151.1 751.2,151.1 752.3,151.1 753.4,151.2 754.5,151.2 755.6,151.2 756.7,151.2 757.8,151.2 758.9,151.2 760.0,151.2" fill="none" stroke="#2a6fdb" stroke-width="1.3" opacity="0.9"/>
  <polyline points="540.2,110.4 541.3,110.4 542.4,110.4 543.5,110.5 544.6,110.5 545.7,110.5 546.8,110.5 547.9,110.6 549.0,110.6 550.1,110.6 551.2,110.7 552.3,110.7 553.4,110.8 554.5,110.9 555.6,110.9 556.7,111.0 557.8,111.1 558.9,111.2 560.0,111.2 561.1,111.3 562.2,111.4 563.3,111.5 564.4,111.7 565.5,111.8 566.6,111.9 567.7,112.0 568.8,112.2 569.9,112.3 571.0,112.5 572.1,112.6 573.2,112.8 574.3,112.9 575.4,113.1 576.5,113.3 577.6,113.5 578.7,113.7 579.8,113.9 580.9,114.1 582.0,114.3 583.1,114.5 584.2,114.7 585.3,115.0 586.4,115.2 587.5,115.4 588.6,115.7 589.7,115.9 590.8,116.2 591.9,116.4 593.0,116.7 594.1,116.9 595.2,117.2 596.3,117.5 597.4,117.7 598.5,118.0 599.6,118.3 600.7,118.6 601.8,118.9 602.9,119.1 604.0,119.4 605.1,119.7 606.2,120.0 607.3,120.3 608.4,120.6 609.5,120.9 610.5,121.1 611.6,121.4 612.7,121.7 613.8,122.0 614.9,122.3 616.0,122.6 617.1,122.8 618.2,123.1 619.3,123.4 620.4,123.6 621.5,123.9 622.6,124.2 623.7,124.4 624.8,124.7 625.9,124.9 627.0,125.2 628.1,125.4 629.2,125.7 630.3,125.9 631.4,126.1 632.5,126.3 633.6,126.6 634.7,126.8 635.8,127.0 636.9,127.2 638.0,127.4 639.1,127.6 640.2,127.8 641.3,128.0 642.4,128.1 643.5,128.3 644.6,128.5 645.7,128.7 646.8,128.8 647.9,129.0 649.0,129.1 650.1,129.3 651.2,129.4 652.3,129.6 653.4,129.7 654.5,129.8 655.6,130.0 656.7,130.1 657.8,130.2 658.9,130.3 660.0,130.4 661.1,130.6 662.2,130.7 663.3,130.8 664.4,130.9 665.5,131.0 666.6,131.1 667.7,131.1 668.8,131.2 669.9,131.3 671.0,131.4 672.1,131.5 673.2,131.6 674.3,131.6 675.4,131.7 676.5,131.8 677.6,131.8 678.7,131.9 679.8,132.0 680.9,132.0 682.0,132.1 683.1,132.1 684.2,132.2 685.3,132.3 686.4,132.3 687.5,132.4 688.6,132.4 689.7,132.4 690.8,132.5 691.9,132.5 693.0,132.6 694.1,132.6 695.2,132.7 696.3,132.7 697.4,132.7 698.5,132.8 699.6,132.8 700.7,132.8 701.8,132.9 702.9,132.9 704.0,132.9 705.1,132.9 706.2,133.0 707.3,133.0 708.4,133.0 709.5,133.0 710.5,133.1 711.6,133.1 712.7,133.1 713.8,133.1 714.9,133.1 716.0,133.2 717.1,133.2 718.2,133.2 719.3,133.2 720.4,133.2 721.5,133.2 722.6,133.3 723.7,133.3 724.8,133.3 725.9,133.3 727.0,133.3 728.1,133.3 729.2,133.3 730.3,133.4 731.4,133.4 732.5,133.4 733.6,133.4 734.7,133.4 735.8,133.4 736.9,133.4 738.0,133.4 739.1,133.4 740.2,133.4 741.3,133.4 742.4,133.4 743.5,133.5 744.6,133.5 745.7,133.5 746.8,133.5 747.9,133.5 749.0,133.5 750.1,133.5 751.2,133.5 752.3,133.5 753.4,133.5 754.5,133.5 755.6,133.5 756.7,133.5 757.8,133.5 758.9,133.5 760.0,133.5" fill="none" stroke="#2a6fdb" stroke-width="1.3" opacity="0.9"/>
  <polyline points="540.2,97.0 541.3,97.0 542.4,97.0 543.5,96.9 544.6,96.9 545.7,96.9 546.8,96.8 547.9,96.8 549.0,96.7 550.1,96.7 551.2,96.6 552.3,96.6 553.4,96.5 554.5,96.5 555.6,96.4 556.7,96.3 557.8,96.3 558.9,96.2 560.0,96.1 561.1,96.1 562.2,96.0 563.3,95.9 564.4,95.9 565.5,95.8 566.6,95.8 567.7,95.7 568.8,95.7 569.9,95.6 571.0,95.6 572.1,95.5 573.2,95.5 574.3,95.5 575.4,95.5 576.5,95.5 577.6,95.5 578.7,95.4 579.8,95.5 580.9,95.5 582.0,95.5 583.1,95.5 584.2,95.5 585.3,95.6 586.4,95.6 587.5,95.7 588.6,95.7 589.7,95.8 590.8,95.9 591.9,95.9 593.0,96.0 594.1,96.1 595.2,96.2 596.3,96.3 597.4,96.4 598.5,96.6 599.6,96.7 600.7,96.8 601.8,96.9 602.9,97.1 604.0,97.2 605.1,97.4 606.2,97.5 607.3,97.7 608.4,97.9 609.5,98.0 610.5,98.2 611.6,98.4 612.7,98.6 613.8,98.7 614.9,98.9 616.0,99.1 617.1,99.3 618.2,99.5 619.3,99.7 620.4,99.9 621.5,100.1 622.6,100.3 623.7,100.5 624.8,100.7 625.9,100.9 627.0,101.1 628.1,101.3 629.2,101.5 630.3,101.7 631.4,101.9 632.5,102.2 633.6,102.4 634.7,102.6 635.8,102.8 636.9,102.9 638.0,103.1 639.1,103.3 640.2,103.5 641.3,103.7 642.4,103.9 643.5,104.1 644.6,104.3 645.7,104.4 646.8,104.6 647.9,104.8 649.0,104.9 650.1,105.1 651.2,105.3 652.3,105.4 653.4,105.6 654.5,105.7 655.6,105.9 656.7,106.0 657.8,106.2 658.9,106.3 660.0,106.4 661.1,106.6 662.2,106.7 663.3,106.8 664.4,106.9 665.5,107.0 666.6,107.1 667.7,107.3 668.8,107.4 669.9,107.5 671.0,107.6 672.1,107.6 673.2,107.7 674.3,107.8 675.4,107.9 676.5,108.0 677.6,108.1 678.7,108.2 679.8,108.2 680.9,108.3 682.0,108.4 683.1,108.4 684.2,108.5 685.3,108.6 686.4,108.6 687.5,108.7 688.6,108.7 689.7,108.8 690.8,108.8 691.9,108.9 693.0,108.9 694.1,109.0 695.2,109.0 696.3,109.1 697.4,109.1 698.5,109.2 699.6,109.2 700.7,109.2 701.8,109.3 702.9,109.3 704.0,109.3 705.1,109.4 706.2,109.4 707.3,109.4 708.4,109.4 709.5,109.5 710.5,109.5 711.6,109.5 712.7,109.5 713.8,109.6 714.9,109.6 716.0,109.6 717.1,109.6 718.2,109.7 719.3,109.7 720.4,109.7 721.5,109.7 722.6,109.7 723.7,109.7 724.8,109.8 725.9,109.8 727.0,109.8 728.1,109.8 729.2,109.8 730.3,109.8 731.4,109.8 732.5,109.8 733.6,109.8 734.7,109.9 735.8,109.9 736.9,109.9 738.0,109.9 739.1,109.9 740.2,109.9 741.3,109.9 742.4,109.9 743.5,109.9 744.6,109.9 745.7,109.9 746.8,109.9 747.9,110.0 749.0,110.0 750.1,110.0 751.2,110.0 752.3,110.0 753.4,110.0 754.5,110.0 755.6,110.0 756.7,110.0 757.8,110.0 758.9,110.0 760.0,110.0" fill="none" stroke="#2a6fdb" stroke-width="1.3" opacity="0.9"/>
  <text x="540" y="278" class="sm">t = 0 (data)</text>
  <text x="760" y="278" text-anchor="end" class="sm">t = 1 (noise)</text>
  <text x="380" y="296" text-anchor="middle" class="sm">Gray: data density (t = 0) and standard Gaussian (t = 1). Middle and right: same 6 start points, exact score.</text>
</svg>
<figcaption>VP SDE on one-dimensional bimodal data (exact score, 400 steps). Left: the forward SDE turns data into a standard Gaussian; middle: the reverse SDE starts from noise, and every trajectory is random; right: the probability flow ODE (<a href="#6-the-probability-flow-ode">Section 6</a>) starts from the same points, with smooth, deterministic trajectories. The endpoint distributions of the middle and right panels are the same, but the same starting point lands on different samples.</figcaption>
</figure>

**DDPM sampling is first-order equivalent to [Eq. (8)](#eq-8).** Substitute the VP SDE into [Eq. (8)](#eq-8), let $$\beta_i = \beta(t)h$$, and use $$s_\theta = -\epsilon_\theta/\sigma_t$$:

$$
x_{t-h} = \big(1 + \tfrac12\beta_i\big)\,x_t + \beta_i\, s_\theta + \sqrt{\beta_i}\; z
$$

DDPM ancestral sampling (taking the choice where the sampling variance of each step is $$\beta_i$$; the DDPM paper writes this sampling variance as $$\sigma_t^2$$, which is not the same quantity as the noise coefficient $$\sigma_t$$ in this post) is $$x_{t-1} = \frac{1}{\sqrt{1-\beta_i}}\big(x_t - \frac{\beta_i}{\sigma_t}\epsilon_\theta\big) + \sqrt{\beta_i}\,z = \frac{1}{\sqrt{1-\beta_i}}\big(x_t + \beta_i\,s_\theta\big) + \sqrt{\beta_i}\,z$$, where $$\sigma_t = \sqrt{1-\bar\alpha_t}$$. Since $$\frac{1}{\sqrt{1-\beta_i}} = 1 + \tfrac12\beta_i + O(\beta_i^2)$$, the two differ only in higher-order terms of $$\beta_i$$. So **DDPM ancestral sampling can be seen as a discretization of the VP reverse SDE**: it, the Euler–Maruyama of [Eq. (8)](#eq-8), and the "reverse diffusion sampler" of the original paper ([Section 7.1](#71-the-reverse-sde-eulermaruyama)) are all different discretizations, which agree only to first order in $$\beta_i$$ [[1]](#ref-1).

### 5.4 The training objective

In continuous time, the training objective is the DSM loss averaged over all $$t$$:

<span id="eq-9"></span>

$$
\mathcal{L} = \mathbb{E}_{t \sim \mathcal{U}(0,1)}\;\lambda(t)\;\mathbb{E}_{x_0, \epsilon}\,\Big\lVert s_\theta(x_t, t) + \frac{\epsilon}{\sigma_t}\Big\rVert^2,\qquad x_t = \alpha_t x_0 + \sigma_t\epsilon
\tag{9}
$$

Here $$-\epsilon/\sigma_t$$ is the score of the transition kernel $$\mathcal{N}(x_t;\ \alpha_t x_0,\ \sigma_t^2 I)$$, as in [Section 3.2](#32-denoising-score-matching). Taking $$\lambda(t) = \sigma_t^2$$ and letting the network output $$\epsilon_\theta$$, [Eq. (9)](#eq-9) becomes

$$
\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon}\,\big\lVert \epsilon_\theta(\alpha_t x_0 + \sigma_t\epsilon,\ t) - \epsilon\big\rVert^2
$$

This differs from the simplified DDPM loss only in that "$$t$$ is continuous". In practice $$t$$ is sampled from $$\mathcal{U}(t_\epsilon, 1)$$, where $$t_\epsilon$$ is a small positive number (such as $$10^{-3}$$ or $$10^{-5}$$), because as $$t \to 0$$, $$\sigma_t \to 0$$ and the scale $$1/\sigma_t$$ of the score diverges.

> **Pitfalls**
> - The drift of the reverse SDE is $$f - g^2\nabla\log p_t$$; the coefficient is $$g^2$$, not $$g$$, and there is no $$\tfrac12$$. The $$\tfrac12$$ appears in the probability flow ODE in the next section.
> - In [Eq. (8)](#eq-8) time runs backward, and the drift term has a minus sign in front: $$x_{t-h} = x_t - (\text{drift})\cdot h$$. The sign is the easiest thing to get wrong when writing code; the implementation in [Section 8](#8-implementation) consistently uses a positive step size $$h$$ and "subtract the drift".
> - The $$\sigma_{\max}$$ of the VE SDE must be large enough, otherwise $$p_1$$ does not match the prior $$\mathcal{N}(0, \sigma_{\max}^2 I)$$ and the starting point of sampling is wrong. NCSN's rule of thumb is to take the maximum Euclidean distance between two points in the dataset.
> - At $$t = 1$$ the VP SDE has $$\alpha_1 = e^{-\frac12\int_0^1\beta} = e^{-(0.1 + 20)/4} \approx 0.0066$$, which is almost pure noise; whereas the discrete schedule with $$T = 300$$ in the DDPM post still has 0.22 of residual signal at the last step. In the continuous-time framework the assumption "$$p_1 \approx$$ the prior" is easier to satisfy.
## 6. The probability flow ODE

### 6.1 Same marginal distributions, deterministic trajectories

[The flow matching post, Section 3.2](/deep-learning/en/flow-matching/#32-the-continuity-equation) showed that when particles move along a velocity field $$u_t$$, the change of the distribution satisfies the continuity equation $$\partial_t p_t = -\nabla\cdot(u_t\,p_t)$$. For an SDE, the corresponding equation is the **Fokker–Planck equation**, which has an extra second-derivative term for the diffusion:

$$
\frac{\partial p_t}{\partial t} = -\nabla\cdot\big(f\,p_t\big) + \frac{g^2}{2}\,\Delta p_t
$$

The key step is to write the diffusion term also as the divergence of "some velocity field times $$p_t$$". Use $$\nabla p_t = p_t\,\nabla \log p_t$$:

$$
\frac{g^2}{2}\,\Delta p_t = \nabla\cdot\Big(\frac{g^2}{2}\,\nabla p_t\Big) = \nabla\cdot\Big(\frac{g^2}{2}\,p_t\,\nabla\log p_t\Big)
$$

Substituting back:

$$
\frac{\partial p_t}{\partial t} = -\nabla\cdot\Big(\big[f - \tfrac12 g^2\,\nabla\log p_t\big]\,p_t\Big)
$$

This is exactly the continuity equation of the velocity field $$u_t = f - \tfrac12 g^2\nabla\log p_t$$. So the following ODE has **exactly the same marginal distributions $$p_t$$** as the SDE of [Eq. (4)](#eq-4), and is called the **probability flow ODE** [[1]](#ref-1):

<span id="eq-10"></span>

$$
\frac{dx}{dt} = f(x, t) - \tfrac12\,g(t)^2\,\nabla_x \log p_t(x)
\tag{10}
$$

Starting from $$x_1 \sim p_1$$ and integrating [Eq. (10)](#eq-10) from $$t=1$$ to $$t=0$$, we get an $$x_0$$ that follows $$p_0$$. Compared with the reverse SDE, the coefficient of the score term changes from $$g^2$$ to $$\tfrac12 g^2$$, and there is no random term.

Note that "the same marginal distributions" does not mean "the same trajectories". A single trajectory of the SDE is random and a single trajectory of the ODE is deterministic (the figure in [Section 5.3](#53-the-reverse-sde)); it is only that at any time $$t$$, the overall distribution of all particles is the same.

### 6.2 A family of sampling processes between the ODE and the SDE

The derivation above also shows something else: in reverse time, adding a "Langevin term" of any strength $$\nu(t)$$ to the ODE leaves the marginal distributions unchanged:

<span id="eq-11"></span>

$$
dx = \Big[f - \frac{g^2 + \nu^2}{2}\,\nabla\log p_t\Big]\,dt + \nu(t)\,d\bar w
\tag{11}
$$

The reason is what [Section 3.1](#31-langevin-dynamics) said: the Langevin dynamics $$\tfrac12\nu^2\nabla\log p_t\,d\tau + \nu\,dw$$ ($$\tau$$ is the reverse time) has $$p_t$$ as its stationary distribution, so adding it does not change the distribution; it only makes particles random-walk inside $$p_t$$. $$\nu = 0$$ is the probability flow ODE, and $$\nu = g$$ is the reverse SDE of [Eq. (7)](#eq-7). The larger $$\nu$$ is, the stronger the "error-correcting" ability during sampling (when a model error pushes a particle away from $$p_t$$, the Langevin term pulls it back), but the discretization error is also larger and more steps are needed. The stochastic sampler of EDM [[5]](#ref-5) and the SDE sampler of SiT [[6]](#ref-6) both tune this $$\nu$$. [Section 9.4](#94-fashionmnist-one-network-sampled-with-an-ode-and-with-an-sde) compares different $$\nu$$ on FashionMNIST.

### 6.3 DDIM, flow matching and EDM are all probability flow ODEs

Substitute $$s = -\hat\epsilon/\sigma_t$$ and $$x = \alpha_t\hat x_0 + \sigma_t\hat\epsilon$$ ($$\hat x_0, \hat\epsilon$$ are the estimates given by [Eq. (3)](#eq-3)) into [Eq. (10)](#eq-10), and use the $$f, g$$ of [Eq. (6)](#eq-6):

<span id="eq-12"></span>

$$
\begin{aligned}
\frac{dx}{dt}
&= \frac{\dot\alpha_t}{\alpha_t}\,x + \frac12\Big(\frac{d\sigma_t^2}{dt} - 2\frac{\dot\alpha_t}{\alpha_t}\sigma_t^2\Big)\frac{\hat\epsilon}{\sigma_t} \\
&= \frac{\dot\alpha_t}{\alpha_t}\big(\alpha_t\hat x_0 + \sigma_t\hat\epsilon\big) + \dot\sigma_t\,\hat\epsilon - \frac{\dot\alpha_t}{\alpha_t}\,\sigma_t\hat\epsilon \\
&= \dot\alpha_t\,\hat x_0 + \dot\sigma_t\,\hat\epsilon
\end{aligned}
\tag{12}
$$

($$\dot\alpha_t = d\alpha_t/dt$$.) The result is remarkably simple: **the velocity of the probability flow ODE is the velocity $$\dot\alpha_t x_0 + \dot\sigma_t\epsilon$$ of the conditional path $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$, with $$x_0, \epsilon$$ replaced by their posterior estimates.** This is exactly the marginal velocity field of [the flow matching post, Section 4.2](/deep-learning/en/flow-matching/#42-the-marginal-velocity-field-the-conditional-expectation-of-the-conditional-velocity). From it we can read off three known results:

- **Flow matching.** For the straight path $$\alpha_t = 1-t$$, $$\sigma_t = t$$, [Eq. (12)](#eq-12) gives $$dx/dt = \hat\epsilon - \hat x_0 = \hat v$$. The velocity field $$v_\theta$$ trained by flow matching is the probability flow ODE of this path, and its score is $$s_\theta = -\hat\epsilon/t = -(x_t + (1-t)v_\theta)/t$$ (Eq. (8) of the flow matching post).
- **DDIM.** One DDIM step keeps $$\hat x_0, \hat\epsilon$$ fixed and moves $$(\alpha, \sigma)$$ to the next time; [the DDIM post, Section 4.2](/deep-learning/en/ddim/#42-deterministic-ddim-is-eulers-method-for-an-ode) proved that this is equivalent to solving the same ODE in transformed coordinates. So DDIM is a first-order solver of the VP probability flow ODE, and DDPM and DDIM use the reverse SDE and the probability flow ODE of the same forward SDE.
- **EDM.** EDM [[5]](#ref-5) takes $$\alpha_t = 1$$, $$\sigma_t = t$$ (equivalent to VE), and [Eq. (12)](#eq-12) becomes $$dx/d\sigma = \hat\epsilon = (x - \hat x_0)/\sigma$$, which is the ODE $$dx/d\sigma = (x - D_\theta(x; \sigma))/\sigma$$ in the EDM paper, where $$D_\theta$$ is the denoiser.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" role="img" aria-label="The score SDE framework: noising paths, the score network and three kinds of samplers">
  <defs><marker id="ma" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <text x="105" y="24" text-anchor="middle">Forward SDE (noising paths)</text>
  <rect x="20" y="40" width="170" height="54" rx="8" fill="#fff4ec" stroke="#e0662b"/>
  <text x="105" y="62" text-anchor="middle">VE: α = 1, σ explodes</text>
  <text x="105" y="82" text-anchor="middle" class="sm">Continuous version of NCSN</text>
  <rect x="20" y="110" width="170" height="54" rx="8" fill="#fff4ec" stroke="#e0662b"/>
  <text x="105" y="132" text-anchor="middle">VP: α² + σ² = 1</text>
  <text x="105" y="152" text-anchor="middle" class="sm">Continuous version of DDPM</text>
  <rect x="20" y="180" width="170" height="54" rx="8" fill="#fff4ec" stroke="#e0662b"/>
  <text x="105" y="202" text-anchor="middle">Straight: α = 1 − t, σ = t</text>
  <text x="105" y="222" text-anchor="middle" class="sm">Flow matching, SD3</text>
  <text x="105" y="262" text-anchor="middle" class="sm">all: x_t = α_t x₀ + σ_t ε</text>
  <text x="105" y="280" text-anchor="middle" class="sm">(f, g) ↔ (α_t, σ_t): Eq. (5), (6)</text>
  <g stroke="#667085" stroke-width="1.4" fill="none" marker-end="url(#ma)">
    <path d="M190,67 C215,67 215,130 238,135"/><path d="M190,137 L238,137"/><path d="M190,207 C215,207 215,145 238,140"/>
  </g>
  <rect x="240" y="96" width="228" height="84" rx="8" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="354" y="122" text-anchor="middle">Score network s_θ(x, t)</text>
  <text x="354" y="144" text-anchor="middle" class="sm">Train: regress ε (denoising SM)</text>
  <text x="354" y="164" text-anchor="middle" class="sm">s = −ε̂/σ_t; convert to x̂₀, v̂</text>
  <g stroke="#667085" stroke-width="1.4" fill="none" marker-end="url(#ma)">
    <path d="M468,125 C488,120 488,62 505,62"/><path d="M468,138 L505,150"/><path d="M468,152 C488,160 488,238 505,238"/>
  </g>
  <rect x="507" y="30" width="235" height="62" rx="8" fill="#f8fafc" stroke="#98a2b3"/>
  <text x="624" y="52" text-anchor="middle">Reverse SDE: f − g²s, + noise</text>
  <text x="624" y="74" text-anchor="middle" class="sm">DDPM ancestral, Euler–Maruyama</text>
  <rect x="507" y="112" width="235" height="78" rx="8" fill="#f8fafc" stroke="#98a2b3"/>
  <text x="624" y="134" text-anchor="middle">Prob. flow ODE: f − ½g²s</text>
  <text x="624" y="155" text-anchor="middle" class="sm">DDIM, flow matching Euler</text>
  <text x="624" y="174" text-anchor="middle" class="sm">EDM Heun, DPM-Solver; likelihood</text>
  <rect x="507" y="210" width="235" height="62" rx="8" fill="#f8fafc" stroke="#98a2b3"/>
  <text x="624" y="232" text-anchor="middle">Langevin: s, + noise, fixed t</text>
  <text x="624" y="254" text-anchor="middle" class="sm">NCSN annealed Langevin; PC corrector</text>
  <text x="624" y="300" text-anchor="middle" class="sm">All three use only the score;</text>
  <text x="624" y="318" text-anchor="middle" class="sm">reverse SDE = ODE + Langevin (Eq. 11)</text>
</svg>
<figcaption>Several methods in the score SDE framework. Training is always the same thing (learn the score on some noising path, equivalent to predicting the noise, x₀ or the velocity); at sampling time we pick the reverse SDE, the probability flow ODE or Langevin correction, and then a discretization.</figcaption>
</figure>

### 6.4 Exact likelihood

The ODE defines an invertible map: $$x_0 \leftrightarrow x_1$$ is one-to-one. As with normalizing flows, we can compute densities with the change of variables formula. For an ODE $$dx/dt = u(x, t)$$, along a trajectory we have (the instantaneous change of variables formula):

<span id="eq-13"></span>

$$
\frac{d\log p_t(x_t)}{dt} = -\nabla\cdot u(x_t, t)
\quad\Longrightarrow\quad
\log p_0(x_0) = \log p_1(x_1) + \int_0^1 \nabla\cdot u(x_t, t)\,dt
\tag{13}
$$

How to compute it: starting from the data $$x_0$$, integrate [Eq. (10)](#eq-10) **forward** from $$t = 0$$ to $$t = 1$$, accumulating the divergence of the velocity field $$\nabla\cdot u = \sum_i \partial u_i/\partial x_i$$ along the way, and finally add the log density $$\log p_1(x_1)$$ of the prior.

- **The divergence.** In $$D$$ dimensions, computing it exactly takes $$D$$ backward passes **(see [the neural network basics post, Section 5](/deep-learning/en/nn-basics/#5-backpropagation-and-autograd))**. For high-dimensional data we use the **Hutchinson estimator**: $$\nabla\cdot u = \mathbb{E}_z\big[z^\top (\partial u/\partial x)\,z\big]$$, with $$z$$ a standard Gaussian or Rademacher vector; each estimate needs just one vector-Jacobian product (see [the GPT-2 manual backprop post, Section 3](/deep-learning/gpt2-backprop/#3-每一层的接口前向存缓存反向收梯度)).
- **Significance.** A diffusion model could originally only compute a lower bound of the likelihood (the ELBO of DDPM); the probability flow ODE lets it compute the exact likelihood (with respect to the model defined by this ODE). The original paper obtained 2.99 bits/dim on CIFAR-10 [[1]](#ref-1). [Section 9.3](#93-likelihood) verifies [Eq. (13)](#eq-13) on two-dimensional data.

> **Pitfalls**
> - The probability flow ODE is $$f - \tfrac12 g^2\nabla\log p_t$$ and the reverse SDE is $$f - g^2\nabla\log p_t$$. If the $$\tfrac12$$ is put in the wrong place, the samples deviate systematically from the data (too spread out or too concentrated).
> - "The same marginal distributions" holds only when the score is exact. With a network-estimated $$s_\theta$$, the distributions generated by the SDE and the ODE are no longer strictly identical, and the likelihood of the ODE is only the likelihood of "the model defined by this ODE".
> - To compute the likelihood we must integrate from $$t_\epsilon$$ rather than $$0$$ (the score diverges at $$t = 0$$); correspondingly, what we get is the likelihood of $$p_{t_\epsilon}$$. For images, the dequantization of discrete pixel values also has to be handled; the original paper gives a dedicated explanation.

## 7. Samplers

### 7.1 The reverse SDE: Euler–Maruyama

The most direct way is to discretize the reverse SDE with [Eq. (8)](#eq-8), using $$N$$ steps and one network call per step. The original paper also proposes a "reverse diffusion sampler", which builds the reverse step in the form of the forward discrete process; for the VP SDE it is $$x_{t-h} = \big(2 - \sqrt{1-\beta_i}\big)\,x_t + \beta_i\,s_\theta + \sqrt{\beta_i}\;z$$. It is a different discretization from DDPM ancestral sampling ([Section 5.3](#53-the-reverse-sde)); the coefficients $$2 - \sqrt{1-\beta_i}$$ and $$1/\sqrt{1-\beta_i}$$ agree only to first order in $$\beta_i$$. The differences among these discretizations are all of order $$O(h^2)$$, and with many steps they make no difference.

### 7.2 Predictor-corrector (PC) sampling

Every step of the reverse SDE has a discretization error; together with the error in the score estimate, the distribution of $$x_{t-h}$$ drifts away from $$p_{t-h}$$. [Section 3.1](#31-langevin-dynamics) said that Langevin dynamics targeting $$p_{t-h}$$ can pull it back. **PC sampling** [[1]](#ref-1) combines the two:

1. **Predictor**: use one step of the reverse SDE ([Eq. (8)](#eq-8)) to go from $$t$$ to $$t - h$$;
2. **Corrector**: at $$t - h$$, run $$M$$ steps of Langevin ([Eq. (1)](#eq-1)) with $$s_\theta(\cdot, t-h)$$.

The step size $$\delta$$ of the corrector is set automatically by a "signal-to-noise ratio" $$r$$:

$$
\delta = 2a_i\,\Big(\frac{r\,\lVert z\rVert}{\lVert s_\theta(x, t-h)\rVert}\Big)^2
$$

where $$\lVert\cdot\rVert$$ is the average norm over the whole batch, $$a_i = 1$$ for VE and $$a_i = 1 - \beta_i$$ for VP (the original paper writes it as $$\alpha_i$$, which is unrelated to the signal coefficient $$\alpha_t$$ in this post). $$r$$ controls the relative size of the "gradient step" and the "noise step"; the original paper uses $$r = 0.16$$ on CIFAR-10.

- Predictor only, no corrector: this is DDPM-style reverse SDE sampling;
- Corrector only, no predictor: this is the annealed Langevin of NCSN;
- Both: two network calls per step; the original paper obtained the best FID of the time on the VE SDE (see [the evaluation metrics post, Section 5](/deep-learning/en/metrics/#5-fid)).

### 7.3 The probability flow ODE: general ODE solvers

The probability flow ODE can be solved with any ODE solver: Euler (first order, which is the Euler of DDIM / flow matching), Heun (second order, two network calls per step, the default choice of EDM), and adaptive solvers such as RK45 (the original paper used scipy's RK45, with about 100–200 network calls). Later specialized solvers such as DPM-Solver exploit the structure in [Eq. (10)](#eq-10) that "$$f$$ is linear" to integrate exactly, and get good samples within 10–20 steps.

### 7.4 The complete training and sampling pipeline

| Step | What to do | Formula |
|---|---|---|
| Choose a path | Pick VP, VE or the straight path, determine $$\alpha_t, \sigma_t$$, and get $$f, g$$ from [Eq. (6)](#eq-6) | [Eq. (5)](#eq-5), (6) |
| Train | $$t \sim \mathcal{U}(t_\epsilon, 1)$$, $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$, regress $$\epsilon$$ | [Eq. (9)](#eq-9) |
| Convert | $$s_\theta = -\epsilon_\theta/\sigma_t$$ (or convert from $$\hat x_0$$, $$\hat v$$) | [Eq. (3)](#eq-3) |
| Sample (stochastic) | Start from the prior, Euler–Maruyama of the reverse SDE, optional Langevin correction | [Eq. (8)](#eq-8), (1) |
| Sample (deterministic) | Start from the prior, Euler / Heun of the probability flow ODE | [Eq. (10)](#eq-10), (12) |
| Likelihood | Integrate the ODE forward from the data, accumulating the divergence | [Eq. (13)](#eq-13) |
## 8. Implementation

The code in this section comes from the two-dimensional experiments of [Section 9](#9-experiments), with data dimension $$D = 2$$. The network is tiny (a three-layer MLP), but the SDEs, the loss and the samplers are written exactly as they would be for images.

### 8.1 A minimal version

Below we use **Langevin sampling** ([Section 3.1](#31-langevin-dynamics)) to sample from a one-dimensional bimodal distribution whose score is known, without training any network:

```python
import torch

w, mu, sd = torch.tensor([0.35, 0.65]), torch.tensor([-1.6, 1.4]), torch.tensor([0.6, 0.5])

def score(x):
    """∇ log p(x), where p is a mixture of two Gaussians. x: [N] -> [N]"""
    # [N, 2]: log(weight × density) of each component, dropping the common constant
    logc = torch.log(w) - 0.5 * ((x[:, None] - mu) / sd) ** 2 - torch.log(sd)
    r = torch.softmax(logc, dim=1)  # posterior p(component k | x)
    # weighted average of the component scores
    return (r * (-(x[:, None] - mu) / sd ** 2)).sum(1)

x = torch.randn(100_000)                       # arbitrary initialization
delta = 0.01                                   # step size
for _ in range(2000):
    # x ← x + δ∇log p + √(2δ) z
    x = x + delta * score(x) + (2 * delta) ** 0.5 * torch.randn_like(x)
print((x > 0).float().mean())                  # about 0.63, close to the right weight 0.65
```

Using only the score, and never the density itself, we get samples that approximately follow this distribution. The gap of 0.02 in the proportion comes from the finite number of steps: for the proportion to come out right, samples have to cross the valley between the two peaks, and in 2000 steps not enough of them cross. In real problems the score cannot be written down and must be fitted by a network $$s_\theta$$; and if the initialization is far from the data and the two peaks are far apart, this simple loop runs into trouble ([Section 3.3](#33-two-problems-with-a-single-noise-level)).

### 8.2 Two SDEs

Each SDE class provides three things: the noising coefficients $$(\alpha_t, \sigma_t)$$ (for training), the drift and $$g^2$$ (for sampling), and the prior (`prior`, the starting point of sampling, and `prior_logp`, the log density used for the likelihood).

```python
class VP:
    """dx = -1/2 β(t) x dt + √β(t) dw, β(t) = β_min + t (β_max − β_min).
    Continuous-time DDPM."""
    name, b0, b1, t_eps = "VP", 0.1, 20.0, 1e-3
    def beta(self, t): return self.b0 + t * (self.b1 - self.b0)
    def coef(self, t):             # Eq. (5): α_t = exp(−½∫β), σ_t = √(1 − α_t²)
        a = torch.exp(-0.5 * (self.b0 * t + 0.5 * (self.b1 - self.b0) * t * t))
        return a, (1 - a * a).sqrt()
    # f(x, t), g(t)²
    def f_g2(self, x, t): return -0.5 * self.beta(t)[:, None] * x, self.beta(t)
    def prior(self, n): return torch.randn(n, 2)           # N(0, I)
    def prior_logp(self, x):                               # log N(x; 0, I), D = 2
        return -0.5 * (x * x).sum(1) - math.log(2 * math.pi)


class VE:
    """dx = √(dσ²/dt) dw, σ(t) = σ_min (σ_max/σ_min)^t. Continuous-time NCSN."""
    name, smin, smax, t_eps = "VE", 0.01, 12.0, 1e-3
    def coef(self, t):                                     # α_t = 1, σ_t = σ(t)
        return torch.ones_like(t), self.smin * (self.smax / self.smin) ** t
    def f_g2(self, x, t):  # f = 0, g² = dσ²/dt = 2σ² ln(σ_max/σ_min)
        s = self.coef(t)[1]
        return torch.zeros_like(x), 2 * s * s * math.log(self.smax / self.smin)
    def prior(self, n): return self.smax * torch.randn(n, 2)   # N(0, σ_max² I)
    def prior_logp(self, x):                               # log N(x; 0, σ_max² I), D = 2
        var = self.smax ** 2
        return -0.5 * (x * x).sum(1) / var - math.log(2 * math.pi * var)
```

### 8.3 Training

```python
def train(model, sample_t, coef, data, steps=8000, bs=1024, lr=2e-3, var=9.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        x0 = data.sample(bs)[0]                            # [B, 2]
        t = sample_t(bs)                                   # t ~ U(t_eps, 1)
        a, s = coef(t)                                     # α_t, σ_t: [B]
        eps = torch.randn_like(x0)
        # x_t = α_t x0 + σ_t ε: one-step noising, no SDE simulation
        x_t = a[:, None] * x0 + s[:, None] * eps
        # input scaling: makes the variance of the network input about 1
        c_in = (a * a * var + s * s).rsqrt()
        # Eq. (9) with λ(t) = σ_t²: equivalent to noise prediction
        loss = ((model(x_t, t, c_in) - eps) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()


def score_fn(model, sde, var=9.0):
    def s(x, t):
        a, sg = sde.coef(t)
        # s_θ = −ε_θ / σ_t
        return -model(x, t, (a * a * var + sg * sg).rsqrt()) / sg[:, None]
    return s
```

`c_in` is the input scaling proposed by EDM [[5]](#ref-5): the standard deviation of $$x_t$$ in the VE SDE goes from 0.01 to 12, and feeding it to the network directly would make the input scales at different $$t$$ differ by three orders of magnitude. After multiplying by $$1/\sqrt{\alpha_t^2 v + \sigma_t^2}$$ ($$v$$ is the data variance), the variance of the input is always about 1.

### 8.4 Four samplers

```python
@torch.no_grad()
def sample(sde, score, n, steps, method, snr=0.16):
    """Integrate from t = 1 to t = t_eps. h > 0 is the step size; time runs backward."""
    x = sde.prior(n)
    ts = torch.linspace(1.0, sde.t_eps, steps + 1)
    for i in range(steps):
        t, h = ts[i].expand(n), float(ts[i] - ts[i + 1])
        f, g2 = sde.f_g2(x, t)                             # g2: [B] (also [B] for VE)
        if method == "sde":                       # Eq. (8): reverse SDE, Euler–Maruyama
            x = x - (f - g2[:, None] * score(x, t)) * h
            x = x + (g2 * h).sqrt()[:, None] * torch.randn_like(x)
        elif method == "ode":                     # Eq. (10): probability flow ODE, Euler
            x = x - (f - 0.5 * g2[:, None] * score(x, t)) * h
        elif method == "heun":               # prob. flow ODE, Heun: average of two slopes
            d1 = f - 0.5 * g2[:, None] * score(x, t)
            xe = x - d1 * h
            t2 = ts[i + 1].expand(n)
            f2, g22 = sde.f_g2(xe, t2)
            d2 = f2 - 0.5 * g22[:, None] * score(xe, t2)
            x = x - 0.5 * (d1 + d2) * h
        elif method == "pc":  # Section 7.2: predictor + one Langevin corrector step
            x = x - (f - g2[:, None] * score(x, t)) * h
            x = x + (g2 * h).sqrt()[:, None] * torch.randn_like(x)
            t2 = ts[i + 1].expand(n)
            sc = score(x, t2)
            z = torch.randn_like(x)
            # a_i = 1 − β_i ≈ e^{−βh} (equal to 1 for VE)
            a_i = 1.0 if sde.name == "VE" else math.exp(-float(sde.beta(t2[0])) * h)
            # the step size is set by the signal-to-noise ratio r; norms are batch averages
            step = 2 * a_i * (snr * z.norm(dim=1).mean() / sc.norm(dim=1).mean()) ** 2
            x = x + step * sc + (2 * step).sqrt() * z      # Eq. (1)
    return x
```

### 8.5 Likelihood

```python
def ode_logp(sde, score, x, steps=400):
    """Eq. (13): log p(x) = log p_1(x_1) + ∫ ∇·u dt, u = f − 1/2 g² s.
    In 2-D the divergence is computed exactly; integrate with RK4."""
    def u_and_div(x, t):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            f, g2 = sde.f_g2(x, t)
            u = f - 0.5 * g2[:, None] * score(x, t)        # velocity of the prob. flow ODE
            # divergence Σ ∂u_i/∂x_i: one gradient per output component, take the diagonal
            div = sum(torch.autograd.grad(u[:, i].sum(), x, retain_graph=True)[0][:, i]
                      for i in range(2))
        return u.detach(), div.detach()
    ts = torch.linspace(sde.t_eps, 1.0, steps + 1)         # forward: from data to noise
    acc = torch.zeros(len(x))
    for i in range(steps):
        t, h = ts[i], float(ts[i + 1] - ts[i])
        T = lambda v: v.expand(len(x))
        k1, d1 = u_and_div(x, T(t))
        k2, d2 = u_and_div(x + 0.5 * h * k1, T(t + 0.5 * h))
        k3, d3 = u_and_div(x + 0.5 * h * k2, T(t + 0.5 * h))
        k4, d4 = u_and_div(x + h * k3, T(t + h))
        # position and divergence use the same RK4 coefficients
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        acc = acc + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    return sde.prior_logp(x) + acc
```

> **Pitfalls**
> - `sample` and `ode_logp` run time in opposite directions: sampling goes from 1 to $$t_\epsilon$$ (`x - drift * h`), and the likelihood goes from $$t_\epsilon$$ to 1 (`x + h * u`).
> - `u[:, i].sum()` sums over the batch before taking the gradient, which gives each sample's own $$\partial u_i/\partial x_i$$; this holds only when samples do not influence each other (the network cannot contain layers such as BatchNorm that mix samples).
> - The step size of the PC corrector uses the batch-average norm. If it were computed per sample, a sample whose score happens to be tiny (say, between two peaks) would get a huge step size and fly off. This problem is especially visible on two-dimensional data.
## 9. Experiments

The data in all the two-dimensional experiments is a **Gaussian mixture**, so that the true score at every time has a closed form: $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$ is still a Gaussian mixture, where the mean of component $$k$$ becomes $$\alpha_t\mu_k$$ and its covariance becomes $$\alpha_t^2\Sigma_k + \sigma_t^2 I$$. We can then compare the "learned score" and the "true score" in the same sampler, separating the network error from the discretization error. All the two-dimensional experiments take about 8 minutes on a CPU.

### 9.1 The two problems of Langevin

**Data and setup.** Two isotropic Gaussians with means $$(-5, -5)$$ and $$(5, 5)$$, variance 1, and weights 0.2 and 0.8 (this is the example used in the NCSN paper [[2]](#ref-2)).

**Problem 2 (proportions).** 5000 points are initialized uniformly on $$[-8, 8]^2$$ and run for 1000 steps of Langevin with the **exact** score ($$\delta = 0.1$$); we then also run annealed Langevin, with 10 geometrically spaced noise levels from $$\sigma_1 = 10$$ to $$\sigma_{10} = 0.1$$, 100 steps per level, and step size $$\delta_i = 0.1\,\sigma_i^2$$.

![Langevin and annealed Langevin](/deep-learning/assets/score-sde/toy_langevin.png)

| | Proportion of samples in the upper-right peak |
|---|---|
| True distribution | 0.80 |
| Langevin (exact score, 1000 steps) | 0.51 |
| Annealed Langevin (10 levels × 100 steps) | 0.78 |

The proportion from plain Langevin is about 0.5, the proportion of points that start on each side of the diagonal under uniform initialization, which means the samples basically never moved between the two peaks. The score itself is exact, so the problem lies entirely in the sampling method. Annealed Langevin connects the two peaks at large noise levels, and the proportion comes out right.

**Problem 1 (low-density regions).** On the same data, we train a three-layer MLP at the single noise level $$\sigma = 0.3$$ (4000 steps) and compare the learned score with the exact score of $$p_\sigma$$:

![Score error at a single noise level](/deep-learning/assets/score-sde/toy_score_error.png)

Near the two peaks the arrows almost coincide, with an error of about 0.05; in the middle of the diagonal between the two peaks (where the absolute values of the coordinates are at most 1) there are almost no training samples, and the error is about 4.6, while the true score there has a magnitude of about 5.3, so the direction is basically wrong. In the right panel the error curve and the density curve are almost mirror images: the lower the density, the larger the error.

### 9.2 Samplers and step counts

**Data and setup.** Six elongated Gaussians arranged on a ring of radius 3, with weights from 0.30 to 0.08 (the data is shown as the gray points in the last figure of this subsection). We train one three-layer MLP each for VP ($$\beta_{\min} = 0.1$$, $$\beta_{\max} = 20$$) and VE ($$\sigma_{\min} = 0.01$$, $$\sigma_{\max} = 12$$), predicting $$\epsilon$$, 8000 steps, about 42 seconds each. Each sampler generates 20000 points, which are compared with 20000 real samples using the **sliced Wasserstein distance**: project the points onto 256 random directions, compute the distance between the one-dimensional distributions, and average; lower is better. Between two independent sets of real samples this distance is about 0.040 ± 0.011, and differences below it are statistical noise. Each sampler was also run once with the exact score, to separate "network error" from "error of the sampler itself".

![Samplers versus number of network calls](/deep-learning/assets/score-sde/toy_samplers.png)

Some numbers for the learned score (PC and Heun call the network twice per step, so at the same NFE they take half as many steps):

| Sampler | VP, NFE 10 | VP, NFE 20 | VP, NFE 100 | VE, NFE 10 | VE, NFE 20 | VE, NFE 100 |
|---|---|---|---|---|---|---|
| Reverse SDE (Euler–Maruyama) | 0.227 | 0.102 | 0.039 | 0.393 | 0.115 | 0.041 |
| Probability flow ODE (Euler) | 0.111 | 0.063 | 0.041 | 1.256 | 0.383 | 0.058 |
| Probability flow ODE (Heun) | 0.333 | 0.074 | 0.039 | 0.285 | 0.149 | 0.112 |
| PC (predictor + corrector) | 0.624 | 0.237 | 0.049 | 1.964 | 0.393 | 0.037 |

A few observations:

1. **With few steps, the ODE beats the SDE (VP).** At NFE = 10, the distance of the probability flow ODE (Euler) is about half that of the reverse SDE. The noise injected at each step of the SDE has to be "digested" by the later steps, and with few steps it cannot be fully digested. This is why DDIM can use far fewer steps than DDPM.
2. **With enough steps, the samplers make no difference.** On VP with NFE ≥ 50, all curves fall within the noise level; the solid lines (learned score) and the dotted lines (exact score) almost coincide, which shows that on this two-dimensional problem the error comes mainly from discretization, not from the network.
3. **On VE, the ODE has a bias that cannot be reduced, while the SDE and PC do not.** The VE ODE and Heun stall at 0.10–0.13 after NFE ≥ 100, and the same happens with the exact score. The reason is prior mismatch: $$p_1$$ is the data plus noise with standard deviation 12, so the actual standard deviation of each coordinate is about 12.19, while the sampling starts from $$\mathcal{N}(0, 12^2 I)$$. The ODE is a deterministic map, so the error in the starting distribution is carried over to the endpoint unchanged; the SDE has a Langevin-like correction at every step and gradually "forgets" the error in the starting point. When the starting point is replaced by the exact $$p_1$$, the ODE drops to 0.018 at NFE = 1000. This is the reason for "$$\sigma_{\max}$$ must be large enough" in the Pitfalls of [Section 5.4](#54-the-training-objective), and one of the reasons the original paper recommends PC sampling on VE.
4. **PC is not worthwhile with very few steps.** At the same NFE, PC has only half as many steps, and the step size of the corrector is set automatically by the signal-to-noise ratio, so with too few steps it pushes the samples too far (with VE, NFE = 10 and the exact score it simply diverges). The PC results in the original paper were all obtained with about 1000 steps or more.

The figure below shows the trajectories of the reverse SDE and the probability flow ODE on VP (learned score, 200 steps; hollow circles are the starting points and black dots are the endpoints). The SDE trajectories wander back and forth in the middle and finally land in some peak; the ODE trajectories are smooth curves, and the same starting point always reaches the same endpoint. The phenomenon in the one-dimensional sketch of [Section 5.3](#53-the-reverse-sde) also appears in two dimensions.

![Trajectories of the reverse SDE and the probability flow ODE](/deep-learning/assets/score-sde/toy_paths.png)

### 9.3 Likelihood

Using the code of [Section 8.5](#85-likelihood), we integrate the probability flow ODE forward from 2000 test points (RK4, 400 steps, exact divergence) and compute the average negative log likelihood by [Eq. (13)](#eq-13) (in nats, lower is better). The data is a Gaussian mixture, so the true $$-\log p_{t_\epsilon}(x)$$ can be computed directly as a reference.

| | True density | ODE + exact score | ODE + learned score |
|---|---|---|---|
| VP | 2.039 | 2.040 | 2.066 |
| VE | 2.038 | 2.042 | 2.065 |

"ODE + exact score" differs from the true value by less than 0.005 nat, which shows that [Eq. (13)](#eq-13) itself is correct; the small remaining error comes from numerical integration and prior mismatch (slightly larger for VE, for the same reason as in the previous subsection). With the learned score there is about 0.026 nat extra, which is the error of the model itself: the KL divergence between the data distribution and the model distribution defined by this ODE (see [the math foundations post, Section 7.2](/deep-learning/en/math-foundation/#72-kl-divergence)) is about this order of magnitude.

### 9.4 FashionMNIST: one network, sampled with an ODE and with an SDE

[Section 6.3](#63-ddim-flow-matching-and-edm-are-all-probability-flow-odes) said that the velocity field trained by flow matching is also a score model. Here we **do not train a new network**; we take the class-conditional Tiny U-Net of [the flow matching post](/deep-learning/en/flow-matching/) (see [the neural network basics post, Section 12.2](/deep-learning/en/nn-basics/#122-u-net)) directly and sample from it with the family of sampling processes of [Section 6.2](#62-a-family-of-sampling-processes-between-the-ode-and-the-sde). This network has 0.46M parameters and was trained further to 7500 steps in [the DiT post, Section 8.1](/deep-learning/en/dit/#81-dit-vs-u-net).

**Conversion.** On the straight path, $$\hat\epsilon = x_t + (1-t)\hat v$$ and $$s_\theta = -\hat\epsilon/t$$. Taking the strength of the random term as $$\nu(t)^2 = 2\eta\,t$$, one step of [Eq. (11)](#eq-11) (from $$t$$ to $$t-h$$) simplifies to

$$
x_{t-h} = x_t - h\,(\hat v + \eta\,\hat\epsilon) + \sqrt{2\eta\, t\, h}\; z
$$

Here $$\eta$$ is only the coefficient of the strength of the random term in this section; it is not the same quantity as the $$\eta$$ of [DDIM](/deep-learning/en/ddim/), and $$\eta = 1$$ does not correspond to DDPM sampling either. $$\eta = 0$$ is the Euler sampling of the flow matching post (that is, the probability flow ODE); $$\eta > 0$$ is an SDE, where the extra $$-h\eta\hat\epsilon$$ is the "move along the score" part of the Langevin term and $$\sqrt{2\eta t h}\,z$$ is its noise part. (The true reverse SDE of this path corresponds to $$\nu^2 = g^2 = 2t/(1-t)$$, which diverges as $$t \to 1$$; $$\eta = 1$$ agrees with it for small $$t$$ and is gentler when $$t$$ is close to 1.) The last step adds no noise.

```python
@torch.no_grad()
def sample_eta(model, eps, labels, n, eta):
    x = eps.clone()
    ts = torch.linspace(1.0, 0.0, n + 1)
    for i in range(n):
        t, h = float(ts[i]), float(ts[i] - ts[i + 1])
        v = model(x, torch.full((len(x),), t), labels)       # network velocity v̂
        e_hat = x + (1 - t) * v        # ε̂ = x_t + (1 − t) v̂; score = −ε̂/t
        x = x - h * (v + eta * e_hat)  # drift: ODE velocity + ηε̂
        if eta > 0 and i < n - 1:      # no noise in the last step
            x = x + (2 * eta * t * h) ** 0.5 * torch.randn_like(x)
    return x.clamp(-1, 1)
```

**Evaluation.** For each setting we generate 1000 images (100 per class, no CFG) and score them with a small CNN classifier (test accuracy 89.3%, [the DiT post, Section 8](/deep-learning/en/dit/#8-experiments-fashionmnist)): class accuracy, and the Fréchet distance on the classifier features ("feature FD", computed in the same way as FID, only with this small classifier in place of the Inception network, so the numbers cannot be compared with FIDs in papers). All 12 settings take about 15 minutes on a CPU.

![FashionMNIST: the same network, different η](/deep-learning/assets/score-sde/fmnist_eta.png)

| Steps | η = 0 (ODE) FD | η = 1 FD | η = 2 FD | η = 0 accuracy | η = 1 accuracy | η = 2 accuracy |
|---|---|---|---|---|---|---|
| 10 | 38.6 | 74.4 | 309.5 | 81.1% | 75.7% | 31.0% |
| 20 | 29.9 | 39.8 | 105.3 | 79.5% | 76.2% | 67.8% |
| 50 | 26.1 | 26.7 | 37.7 | 78.4% | 82.3% | 80.1% |
| 100 | 25.2 | 24.3 | 27.1 | 77.9% | 80.5% | 80.6% |

![FashionMNIST samples: ODE and SDE, 10 steps and 100 steps](/deep-learning/assets/score-sde/fmnist_grid.png)

The results agree with the two-dimensional experiments:

1. **With few steps the ODE is clearly better.** At 10 steps the feature FD of the ODE is 38.6, of η = 1 is 74.4, and of η = 2 is 309.5. In the sample figure, the 10-step SDE samples have visible grainy noise: the noise injected at each step does not have enough later steps to remove it. The larger η is, the more steps are needed.
2. **With many steps the SDE is slightly better.** At 100 steps, the FD (24.3) and accuracy (80.5%) of η = 1 are both slightly better than those of the ODE (25.2, 77.9%). This agrees with the analysis of [Section 6.2](#62-a-family-of-sampling-processes-between-the-ode-and-the-sde): the random term can correct the deviation caused by accumulated network error, but only if there are enough steps to keep the discretization error down. With a single random seed and 1000 images, the FD differences are around 1, so we cannot conclude that the same holds for larger models; SiT [[6]](#ref-6) reports the same trend on ImageNet (with enough steps, SDE sampling beats ODE sampling).
3. **The network did not change at all.** The same "velocity-prediction" network is both the velocity field of flow matching and a score model; choosing an ODE or an SDE is only a decision made at sampling time. This is also why, in the WebUI of Stable Diffusion (see [the overall flow in the Stable Diffusion post](/deep-learning/en/stable-diffusion/)), the same model can be switched freely among samplers such as Euler, Euler a (ancestral, that is, SDE-style sampling) and DPM++ SDE.

## 10. Conditional generation: scores can be added

Another benefit of the score is that conditional generation is easy. By Bayes' rule $$p_t(x \mid y) \propto p_t(x)\,p_t(y \mid x)$$; taking the log and then the gradient, the normalizing constant $$p(y)$$ disappears:

<span id="eq-14"></span>

$$
\nabla_x \log p_t(x \mid y) = \nabla_x \log p_t(x) + \nabla_x \log p_t(y \mid x)
\tag{14}
$$

- **Classifier guidance.** Train a classifier $$p_\phi(y \mid x_t, t)$$ on noisy data $$x_t$$ and add its gradient to the unconditional score to get the conditional score. We usually also multiply by a guidance scale $$w > 1$$: $$\nabla\log p_t(x) + w\,\nabla\log p_\phi(y \mid x_t)$$, which amounts to sampling from $$p(x)\,p(y \mid x)^w$$: samples fit the condition better and are less diverse.
- **Classifier-free guidance (CFG).** The same network learns both the conditional and the unconditional score. By [Eq. (14)](#eq-14), $$\nabla\log p(y \mid x) = \nabla\log p(x \mid y) - \nabla\log p(x)$$, so $$\nabla\log p(x) + w\big[\nabla\log p(x \mid y) - \nabla\log p(x)\big]$$ needs no separate classifier. Converted to noise prediction it is the familiar $$\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u)$$ from Stable Diffusion, and converted to velocity it is the $$v_u + w(v_c - v_u)$$ of the flow matching post.
- **Inpainting and other inverse problems.** Given some of the pixels $$y$$, the approach of the original paper is: at every step, replace the known region with the result of "noising $$y$$ to the current time", and let the model generate only the unknown region [[1]](#ref-1). No retraining is needed, and any unconditional score model can use it.

All these methods modify the score **at sampling time**, leaving the trained model untouched. This is also the starting point of a class of "control" ideas other than ControlNet (see [the ControlNet post, Section 4](/deep-learning/controlnet/#4-结构和公式)) and IP-Adapter (see [the IP-Adapter post, Section 4](/deep-learning/ip-adapter/#4-结构和公式)).

## 11. Summary

The score SDE puts the methods of the earlier posts into one framework: first choose a noising path, then learn the score at every time along this path, and finally choose a sampling process that uses only the score.

| Method | Noising path | Training target (all equivalent to a weighted DSM) | Sampling process | Discretization |
|---|---|---|---|---|
| NCSN | VE, finitely many $$\sigma_i$$ | $$\epsilon$$ ($$\lambda = \sigma^2$$) | Langevin, annealed level by level | $$K$$ Langevin steps per level |
| DDPM | VP, discrete $$\beta_i$$ | $$\epsilon$$ | Reverse SDE | Ancestral sampling (first-order equivalent to Euler–Maruyama) |
| Score SDE | VE / VP, continuous time | $$\epsilon$$, $$t \sim \mathcal{U}(t_\epsilon, 1)$$ | Reverse SDE, PC, probability flow ODE | Euler–Maruyama, reverse diffusion sampler, RK45 |
| DDIM | VP | $$\epsilon$$ | Probability flow ODE | Euler in transformed coordinates |
| Flow matching | Straight path $$\alpha_t = 1-t$$, $$\sigma_t = t$$ | Velocity $$\hat v$$ ($$\epsilon$$ loss times $$1/(1-t)^2$$) | Probability flow ODE; Section 9.4 of this post also uses an SDE | Euler, Heun |
| EDM | $$\alpha_t = 1$$, $$\sigma_t = t$$ | Denoiser $$D_\theta$$ | Probability flow ODE, optionally with a random term | Heun |

Several conclusions that run through the whole post:

1. **What the network learns is always the score.** Noise prediction, $$x_0$$ prediction and velocity prediction are converted into one another by [Eq. (3)](#eq-3) and $$s_\theta = -\hat\epsilon/\sigma_t$$; training one network gives all of these quantities at once.
2. **Paths and SDEs correspond one-to-one.** An SDE with linear drift is completely determined by $$(\alpha_t, \sigma_t)$$ ([Eq. (5)](#eq-5), (6)); VE, VP and the straight path are just three choices.
3. **Sampling is an independent choice.** The same score can be sampled with the reverse SDE, the probability flow ODE, or a family of processes between them ([Eq. (11)](#eq-11)), with the same marginal distributions. With few steps the ODE is better; with many steps a moderate random term can correct network errors; when the prior is mismatched, the SDE is more robust than the ODE.
4. **The ODE brings extra abilities.** The probability flow ODE is an invertible map and can compute the exact likelihood; the same starting point always reaches the same endpoint, which is the basis of few-step methods such as consistency models (see [the consistency models post, Section 3](/deep-learning/consistency-models/#3-一致性模型)).

## 12. Self-check

1. Why does a score model not need to compute the normalizing constant $$Z_\theta$$?
2. Write down the score of $$\mathcal{N}(\mu, \sigma^2 I)$$ and explain what its direction and magnitude mean.
3. What target does denoising score matching regress? Why is the optimum the score of the noisy distribution rather than the score of the data distribution?
4. How is a noise-predicting network $$\epsilon_\theta$$ converted into a score and $$\hat x_0$$?
5. What two problems does Langevin sampling at a single noise level have? Why does the score of a two-peak distribution contain no information about the weights of the peaks?
6. Why can the annealed Langevin of NCSN get the proportions of the peaks right? Why is the step size taken $$\propto \sigma_i^2$$?
7. Derive the VP SDE from one DDPM step $$x_i = \sqrt{1-\beta_i}\,x_{i-1} + \sqrt{\beta_i}\,z$$.
8. Given $$\alpha_t = 1 - t$$ and $$\sigma_t = t$$, find $$f$$ and $$g^2$$ using [Eq. (6)](#eq-6).
9. What are the drifts of the reverse SDE and of the probability flow ODE? Why do their score coefficients differ by $$\tfrac12$$?
10. Why does adding a Langevin term to the ODE in reverse time not change the marginal distributions?
11. Prove that the velocity of the probability flow ODE equals $$\dot\alpha_t\hat x_0 + \dot\sigma_t\hat\epsilon$$, and use it to show that the velocity field of flow matching is the probability flow ODE of the straight path.
12. How do we compute $$\log p(x)$$ with the probability flow ODE? How is the divergence estimated in high dimensions?
13. What do the predictor and the corrector of PC sampling each do? What methods do we get if we keep only one of them?
14. Derive the CFG formula $$\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u)$$ (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)) from [Eq. (14)](#eq-14).

<details markdown="1">
<summary>Answers</summary>

1. $$\log p_\theta = -E_\theta - \log Z_\theta$$, and $$Z_\theta$$ does not depend on $$x$$, so its gradient with respect to $$x$$ is zero.
2. $$-(x - \mu)/\sigma^2$$. The direction points toward the mean, and the magnitude is proportional to the distance from the mean and inversely proportional to the variance.
3. It regresses the conditional score $$-\epsilon/\sigma$$. The optimum of the MSE is the conditional expectation $$\mathbb{E}[-\epsilon/\sigma \mid \tilde x]$$, which [Section 3.2](#32-denoising-score-matching) proved equal to $$\nabla\log p_\sigma(\tilde x)$$, the score of the noisy distribution; it approaches the score of the data distribution only as $$\sigma \to 0$$.
4. $$s_\theta = -\epsilon_\theta/\sigma_t$$, and $$\hat x_0 = (x_t - \sigma_t\epsilon_\theta)/\alpha_t = (x_t + \sigma_t^2 s_\theta)/\alpha_t$$.
5. There are no training samples in low-density regions, so the score is not learned accurately; when the peaks are far apart, near one peak $$\nabla\log(\pi p_1 + (1-\pi)p_2) \approx \nabla\log p_1$$, the constant $$\pi$$ disappears when taking the gradient, and Langevin can hardly cross the low-density region between the peaks, so the proportions are determined by the initialization.
6. At large noise the peaks merge, samples can move between peaks, and the proportions are determined by the weights; as the noise decreases, the samples get fixed in peaks. The distribution scale at level $$i$$ is about $$\sigma_i$$ and the steepness of the score is about $$1/\sigma_i^2$$, so taking the step size $$\propto\sigma_i^2$$ gives every level the same relative step size.
7. $$\sqrt{1-\beta(t)\Delta t} \approx 1 - \tfrac12\beta(t)\Delta t$$, so $$x_{t+\Delta t} - x_t \approx -\tfrac12\beta x\Delta t + \sqrt{\beta\Delta t}\,z$$, and taking the limit gives $$dx = -\tfrac12\beta x\,dt + \sqrt\beta\,dw$$.
8. $$f = -1/(1-t)$$, $$g^2 = 2t + 2t^2/(1-t) = 2t/(1-t)$$.
9. Reverse SDE: $$f - g^2\nabla\log p_t$$ (plus the noise $$g\,d\bar w$$); ODE: $$f - \tfrac12 g^2\nabla\log p_t$$. In the Fokker–Planck equation the diffusion term $$\tfrac12 g^2\Delta p$$ can be written as transport with velocity $$-\tfrac12 g^2\nabla\log p$$; the reverse SDE additionally has to cancel its own diffusion, so it needs another $$\tfrac12 g^2$$.
10. Langevin dynamics has $$p_t$$ as its stationary distribution: acting alone, it does not change $$p_t$$, it only moves particles around inside the distribution.
11. See [Eq. (12)](#eq-12). For the straight path $$\dot\alpha = -1$$ and $$\dot\sigma = 1$$, so the velocity is $$\hat\epsilon - \hat x_0 = \hat v$$.
12. Integrate the ODE forward from the data point to $$t = 1$$, accumulating $$\nabla\cdot u$$, and finally add $$\log p_1(x_1)$$. In high dimensions use the Hutchinson estimator $$\mathbb{E}_z[z^\top(\partial u/\partial x)z]$$.
13. The predictor uses the reverse SDE to go to the next time; the corrector runs Langevin at the new time to pull the distribution back to $$p_t$$. With only the predictor it is DDPM-style sampling; with only the corrector it is the annealed Langevin of NCSN.
14. $$\nabla\log p(x) + w[\nabla\log p(x \mid y) - \nabla\log p(x)]$$; multiplying each term by $$-\sigma_t$$ converts it to a noise prediction, giving $$\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u)$$.

</details>

## 13. Key takeaways

- The **score** $$\nabla_x\log p(x)$$ does not need a normalizing constant, so a network can learn it without structural restrictions.
- **Denoising score matching**: regress $$-\epsilon/\sigma$$ to learn the score of the noisy distribution; letting the network output $$\epsilon$$ gives the DDPM loss. The score, $$\hat\epsilon$$ and $$\hat x_0$$ are converted into one another by [Eq. (3)](#eq-3).
- A **single noise level** has two problems: the score in low-density regions is not learned accurately, and the proportions of the peaks come out wrong. **NCSN** solves them with multiple noise levels from large to small and annealed Langevin.
- **Continuous time**: noising is the forward SDE $$dx = f\,dt + g\,dw$$. VE corresponds to NCSN and VP to DDPM; $$(f, g)$$ and $$(\alpha_t, \sigma_t)$$ are converted into each other by [Eq. (5)](#eq-5), (6), and the straight path of flow matching is one more choice.
- The **reverse SDE** $$dx = [f - g^2\nabla\log p_t]\,dt + g\,d\bar w$$: DDPM ancestral sampling is one discretization of it (first-order equivalent to Euler–Maruyama).
- The **probability flow ODE** $$dx/dt = f - \tfrac12 g^2\nabla\log p_t$$: same marginal distributions as the SDE, deterministic trajectories; its velocity equals $$\dot\alpha_t\hat x_0 + \dot\sigma_t\hat\epsilon$$, DDIM, flow matching and EDM are all discretizations of it, and it can also compute the exact likelihood.
- **Samplers**: the reverse SDE (Euler–Maruyama), PC (with Langevin correction), and the ODE (Euler / Heun / specialized solvers). Between the two there is a family of processes that share the marginal distributions, tuned by the strength $$\nu$$ of the random term.
- **Conditional generation**: scores can be added; classifier guidance, CFG and inpainting all modify the score at sampling time.
- **Pitfalls**: the score coefficient is $$g^2$$ for the reverse SDE and $$\tfrac12 g^2$$ for the probability flow ODE; in reverse time there is a minus sign in front of the drift; $$t$$ starts from $$t_\epsilon$$ rather than 0; a $$\sigma_{\max}$$ that is too small in VE gives ODE sampling a bias from prior mismatch; the $$\alpha_t$$ of this post is the site-wide $$\sqrt{\bar\alpha_t}$$.
- The later [consistency models post](/deep-learning/consistency-models/) will use the fact that the probability flow ODE "always takes the same starting point to the same endpoint": it trains a network that outputs the endpoint of the ODE directly, compressing sampling to one or two steps.

