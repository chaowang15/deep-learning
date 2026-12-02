---
date: 2026-11-26 19:12:00 -0800
tags: [Diffusion, DDIM, Sampling]
keywords: >-
  DDIM, denoising diffusion implicit models, fast sampling, non-Markovian, deterministic sampling, eta, probability flow ODE, Euler, DDIM inversion, timestep spacing, PyTorch.
summary: >-
  Why DDIM can cut DDPM sampling from hundreds of steps to a few dozen without retraining: training depends only on the marginal distributions, so a different reverse process that can skip steps can be used, and deterministic DDIM is an Euler solver for an ODE. From the derivation to a PyTorch implementation that matches the formulas line by line, then DDIM inversion, with FashionMNIST experiments on step count, convergence, η, interpolation and inversion.
layout: note
lang: en
title: "DDIM: why it can skip steps, and how to implement it"
description: "Why DDIM can sample in a few dozen steps with an unchanged DDPM model: derivation, ODE view, a formula-by-formula PyTorch implementation, inversion, and experiments."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# DDIM: why it can skip steps, and how to implement it

With the model trained in the previous post, [DDPM from scratch](/deep-learning/en/ddpm-from-scratch/), sampling one image with DDPM takes $$T = 300$$ steps, that is, 300 network calls. DDIM (Denoising Diffusion Implicit Models) **changes neither the model nor the training**; by switching only the sampler, it gets almost the same result in 20 to 50 steps.

This post is organized around three questions:

1. **Why can steps be skipped?** The key is that the training of DDPM uses only the marginal distribution $$q(x_t \mid x_0)$$.
2. **Why is the result still accurate after skipping steps?** Deterministic DDIM is equivalent to solving a smooth ODE with Euler's method (see [the math foundations post, Section 10.2](/deep-learning/en/math-foundation/#102-the-euler-and-heun-methods)), and the step size can be large.
3. **How is it implemented?** We give code for choosing time steps, the single-step update, the complete sampling loop and DDIM inversion, with variable names matching the formulas one to one, and list the pitfalls.

Finally, we run experiments with the very model trained on FashionMNIST in the previous post; all figures are real run results.

## References

This post mainly follows the original DDIM paper [1], which builds on DDPM [3]. The text marks specific sources with [n].

- <a id="ref-1"></a>**[1] Main paper**: Song, Meng, Ermon. *Denoising Diffusion Implicit Models*. ICLR 2021. [arxiv.org/abs/2010.02502](https://arxiv.org/abs/2010.02502). The non-Markovian reverse process, $$\eta$$, step-skipping sampling and inversion all come from this paper (Section 4 and the appendix).
- <a id="ref-2"></a>**[2] Official code**: ermongroup/ddim [github.com/ermongroup/ddim](https://github.com/ermongroup/ddim). A PyTorch implementation; its sampling part can be compared with [Section 5](#5-implementation).
- <a id="ref-3"></a>**[3] DDPM**: Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. [arxiv.org/abs/2006.11239](https://arxiv.org/abs/2006.11239). For the training objective and notation, see [the DDPM post](/deep-learning/en/ddpm-from-scratch/).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | Why DDPM is slow: the Gaussian approximation holds only for small steps, and fresh noise is injected at every step; the key observation: the training objective uses only the marginal distribution $$q(x_t \mid x_0)$$ |
| 2 | Notation | $$s$$ is the target time step to jump to; $$\eta$$ controls randomness |
| 3 | Constructing a reverse process that can skip steps | Marginals unchanged; first estimate $$\hat x_0$$, then re-noise; reduces to DDPM when $$\eta = 1$$ and $$s = t-1$$; a worked example on one pixel |
| 4 | Why the result is still accurate after skipping | Deterministic DDIM is Euler's method for an ODE |
| 5 | Implementation | Choosing time steps, single-step update, sampling loop |
| 6 | DDIM inversion | Solve the ODE backwards to recover the noise from an image; code checks for the whole post |
| 7 | Experiments | Step count, convergence speed, $$\eta$$, interpolation, inversion |
| 8 | Relation to other samplers | DDPM, DDIM, higher-order ODE samplers |
| 9–11 | Summary, self-check, key takeaways | |

### Prerequisites

- **DDPM forward noising, recovering $$\hat x_0$$, and one reverse step**: see [DDPM from scratch](/deep-learning/en/ddpm-from-scratch/). The three formulas used here are listed at the start of [Section 3.1](#31-the-formula), with the matching sections of the DDPM post.
- **Markov chains and marginal distributions** (see [the math foundations post, Section 2.5](/deep-learning/en/math-foundation/#25-markov-chains)): explained where they are used, in [Section 1.1](#11-why-ddpm-is-slow) and [Section 1.2](#12-the-key-observation-training-uses-only-the-marginal-distribution).
- **ODEs and Euler's method** (see [the math foundations post, Section 10.2](/deep-learning/en/math-foundation/#102-the-euler-and-heun-methods)): explained where they are used, in [Section 4.2](#42-deterministic-ddim-is-eulers-method-for-an-ode).

## 1. Background

This chapter is the starting point of the whole post: first why DDPM sampling is slow, then the fact that its training actually uses only a small part of the information. DDIM exploits exactly this to replace the sampler without retraining.

### 1.1 Why DDPM is slow

**Markov chain** (see [the math foundations post, Section 2.5](/deep-learning/en/math-foundation/#25-markov-chains)): a sequence of random variables $$x_0, x_1, \dots, x_T$$, each depending only on the previous one, that is, $$x_t$$ is determined by $$x_{t-1}$$ alone. The forward noising of DDPM is such a chain: each step adds a little noise to the result of the previous step.

The reverse process of DDPM is a Markov chain, and each step goes from $$x_t$$ to $$x_{t-1}$$:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\Big) + \sigma_t z,\qquad z \sim \mathcal{N}(0, I)
$$

It cannot skip steps, for two reasons:

- **The Gaussian approximation holds only for small steps.** The network learns $$p_\theta(x_{t-1} \mid x_t)$$, which is assumed to be Gaussian. This assumption is approximately valid when $$\beta_t$$ is small; if one step jumps from $$t$$ to $$t-50$$, the true $$q(x_{t-50} \mid x_t)$$ becomes multimodal (one noisy image may correspond to many different clean images), which a single Gaussian cannot describe.
- **Fresh noise is injected at every step.** DDPM adds $$\sigma_t z$$ at every step, and the later steps must remove this fresh noise. The trajectory is random and jagged, and can only move slowly in small steps.

So the cost of DDPM sampling is $$T$$ network forward passes.

### 1.2 The key observation: training uses only the marginal distribution

**Marginal distribution**: regardless of how we got there, look only at "what $$x_t$$ at step $$t$$ looks like". In DDPM it is the one that goes with the forward noising formula ([DDPM post, Section 5](/deep-learning/en/ddpm-from-scratch/#5-forward-noising-the-forward-process)), $$q(x_t \mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_t}\,x_0, (1-\bar\alpha_t) I)$$.

By analogy: going from the first floor to the tenth, "only one floor at a time" is one way to walk (a Markov chain) and "taking the elevator straight up" is another; but as long as each floor is in the same place (the marginal distributions are the same), the view from the 7th floor is the same. We will see below that DDPM training only ever saw "the view from each floor" and never required "you must go floor by floor"; DDIM exploits this by switching to a way of walking that can go straight there.

Look back at the training objective of DDPM [[3]](#ref-3):

$$
\mathcal{L}_{\text{simple}} = \mathbb{E}_{x_0,\,t,\,\epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big) \big\rVert^2\Big]
$$

Only the distribution at a **single time step**, $$q(x_t \mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_t}\,x_0, (1-\bar\alpha_t) I)$$, appears here; "what the relation between $$x_{t-1}$$ and $$x_t$$ is" is not used at all. That is:

> For any forward process, as long as the marginal distribution $$q(x_t \mid x_0)$$ at each $$t$$ is the same as in DDPM, training produces **the same** $$\epsilon_\theta$$.

The Markov chain of DDPM is just one process satisfying this condition. DDIM's approach is to switch to another process that satisfies the same condition but **allows jumping directly between any two time steps**, and then to sample with its reverse process. The network does not change.

After this chapter you should know: DDPM is slow because each step can only be small; and its training objective only requires the marginal distribution at each $$t$$, so we can switch to a reverse process that can skip steps without touching the network. The rest of the post: [Section 2](#2-notation) fixes the notation, [Section 3](#3-constructing-a-reverse-process-that-can-skip-steps) constructs the reverse process that can skip steps, [Section 4](#4-why-the-result-is-still-accurate-after-skipping-steps) explains why skipping is still accurate, [Section 5](#5-implementation) and [Section 6](#6-ddim-inversion-recovering-the-noise-from-an-image) give the implementation and inversion, and [Section 7](#7-experiments) verifies it with experiments.

## 2. Notation

We keep the notation of the previous post; the only additions are $$s$$ for "which step to jump to" and $$\eta$$ for controlling randomness. Note that in this post $$s$$ is the **target time step** ($$s < t$$); the subscripted $$s_t$$ in [the DDPM post, Section 10](/deep-learning/en/ddpm-from-scratch/#111-three-prediction-targets) and in [the flow matching post](/deep-learning/en/flow-matching/#2-notation) is the noise coefficient $$\sqrt{1-\bar\alpha_t}$$, and the two are unrelated.

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$t$$ | Current time step (paper notation, $$1 \dots T$$) | `t_index = t - 1` | Python int |
| $$s$$ | The earlier time step to jump to, $$s < t$$; $$s = 0$$ means the clean image | `prev_index = s - 1` (`-1` means the clean image) | Python int |
| $$\bar\alpha_t$$ | Cumulative product coefficient, the "retained fraction" of the signal in $$x_t$$ | `sched["alpha_bars"][t_index]` | scalar |
| $$\bar\alpha_0 = 1$$ | The clean image has no noise | `1.0` when `prev_index == -1` | scalar |
| $$\epsilon_\theta(x_t, t)$$ | Noise predicted by the network | `pred_noise` | `[B, C, H, W]` |
| $$\hat x_0$$ | Clean image recovered from the predicted noise | `x0_hat` | `[B, C, H, W]` |
| $$\sigma_{t \to s}$$ | Standard deviation of the random noise injected at this step | `torch.sqrt(sigma2)` | scalar |
| $$\eta$$ | Randomness switch: 0 is deterministic, 1 is DDPM-like | `eta` | float |
| $$N$$ | Number of sampling steps (network calls) | `num_steps` | int |
| $$\bar x,\ \lambda$$ | ODE variables of [Section 4.2](#42-deterministic-ddim-is-eulers-method-for-an-ode): $$\bar x = x / \sqrt{\bar\alpha}$$, $$\lambda = \sqrt{(1-\bar\alpha)/\bar\alpha}$$ | none | |

## 3. Constructing a reverse process that can skip steps

### 3.1 The formula

DDIM fully reuses the network $$\epsilon_\theta(x_t, t)$$ trained for DDPM and the same schedule $$\bar\alpha_t$$, and uses only the following three formulas (all derived in [the DDPM post](/deep-learning/en/ddpm-from-scratch/)):

| Formula | Meaning | DDPM post |
|---|---|---|
| $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ | Add noise from the clean image to step $$t$$ in one step | [Section 5](/deep-learning/en/ddpm-from-scratch/#5-forward-noising-the-forward-process) |
| $$\hat x_0 = \big(x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t, t)\big) / \sqrt{\bar\alpha_t}$$ | Recover the clean image from the predicted noise | [Section 8.1](/deep-learning/en/ddpm-from-scratch/#81-what-it-is-and-why) |
| $$x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z$$ | One reverse step of DDPM, which can only go back one step at a time | [Section 8](/deep-learning/en/ddpm-from-scratch/#8-sampling-the-reverse-process) |

The first row is the key to understanding DDIM: $$x_t$$ is just "one clean image" and "one noise sample" mixed in proportions that depend only on $$t$$.

For any $$s < t$$, DDIM defines the distribution of $$x_s$$ given $$x_t$$ and $$x_0$$ as [[1]](#ref-1):

$$
q_\sigma(x_s \mid x_t, x_0) = \mathcal{N}\Big(
\sqrt{\bar\alpha_s}\,x_0 + \sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\cdot\frac{x_t - \sqrt{\bar\alpha_t}\,x_0}{\sqrt{1-\bar\alpha_t}},\ \ 
\sigma_{t\to s}^2 I\Big)
$$

This expression can be understood as follows: $$\frac{x_t - \sqrt{\bar\alpha_t}\,x_0}{\sqrt{1-\bar\alpha_t}}$$ is exactly the noise $$\epsilon$$ in $$x_t$$. So the distribution means:

$$
x_s = \sqrt{\bar\alpha_s}\,x_0 \;+\; \sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\;\epsilon \;+\; \sigma_{t\to s}\,z
$$

**Recombine the same clean image $$x_0$$ and (mostly) the same noise $$\epsilon$$ in the proportions of time step $$s$$.**

### 3.2 Verification: the marginal distribution is unchanged

Given $$x_0$$, $$\epsilon$$ and $$z$$ are independent standard Gaussians, so $$x_s$$ is Gaussian with mean $$\sqrt{\bar\alpha_s}\,x_0$$ and variance

$$
\big(1-\bar\alpha_s-\sigma_{t\to s}^2\big) + \sigma_{t\to s}^2 = 1-\bar\alpha_s
$$

that is, $$q(x_s \mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_s}\,x_0, (1-\bar\alpha_s) I)$$, exactly the same as DDPM. This holds for **any** $$s < t$$ and does not require $$s = t-1$$, so the condition of [Section 1.2](#12-the-key-observation-training-uses-only-the-marginal-distribution) is satisfied, and skipping steps is supported naturally. $$\sigma_{t\to s}$$ can be chosen freely in $$[0, \sqrt{1-\bar\alpha_s}]$$, and every choice gives a valid process.

### 3.3 Replacing $$x_0$$ with $$\hat x_0$$ at sampling time

At sampling time $$x_0$$ is unknown, so we use the network's estimate. The network predicts the noise $$\epsilon_\theta(x_t, t)$$, and we invert $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$:

$$
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}}
$$

Substituting into 4.1 gives the update formula of DDIM:

$$
\boxed{\;x_s = \underbrace{\sqrt{\bar\alpha_s}\,\hat x_0}_{\text{clean image part}} \;+\; \underbrace{\sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\;\epsilon_\theta(x_t, t)}_{\text{noise direction pointing to } x_t} \;+\; \underbrace{\sigma_{t\to s}\,z}_{\text{random part}}\;}
$$

Every step does the same thing: **first guess the final clean image $$\hat x_0$$, then re-noise it to the earlier time step $$s$$, where what is added back is mainly the noise just predicted.**

### 3.4 $$\eta$$: switching between DDIM and DDPM

A common choice of $$\sigma_{t\to s}$$ is:

$$
\sigma_{t\to s} = \eta\,\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}\;\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}
$$

- **$$\eta = 0$$**: $$\sigma = 0$$, there is no random term, and the whole sampling is deterministic: the same initial noise $$x_T$$ always gives the same image. This is what is usually called DDIM.
- **$$\eta = 1$$ and $$s = t-1$$**: since $$\bar\alpha_t / \bar\alpha_{t-1} = \alpha_t = 1 - \beta_t$$,

$$
\sigma_{t\to t-1}^2 = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t = \tilde\beta_t
$$

  which is exactly the posterior variance of DDPM, so DDIM reduces to DDPM. Thus **DDPM is a special case of DDIM**, and $$\eta$$ controls the randomness continuously.
- **$$0 < \eta < 1$$**: in between.

> **Pitfalls**
>
> 1. **The $$\sigma$$ formula has $$\bar\alpha_t / \bar\alpha_s$$, not $$\beta_t$$.** When skipping steps, many $$\beta$$'s lie between the two steps, and the "effective $$\beta$$" of this jump is $$1 - \bar\alpha_t/\bar\alpha_s$$. Plugging in the DDPM $$\beta_t$$ directly makes the random term an order of magnitude smaller.
> 2. **The noise direction uses the predicted noise $$\epsilon_\theta$$, not newly sampled noise.** New noise appears only in the $$\sigma z$$ term. If the direction term is also replaced with `randn`, sampling is no longer deterministic: this amounts to taking $$\sigma$$ at its maximum $$\sqrt{1-\bar\alpha_s}$$ with the direction term's coefficient being 0; the marginals are still correct, so it is still a usable sampler, but each step throws away the noise information already in $$x_t$$, and quality drops noticeably with few steps.
> 3. **The determinism at $$\eta = 0$$ comes only from the sampler itself.** If the network has dropout (see [the neural network basics post, Section 7](/deep-learning/en/nn-basics/#7-regularization-and-train--eval-modes)) and you forget `model.eval()`, or the logic that randomly drops labels in training is also called at sampling time, the result for the same $$x_T$$ will still change.

### 3.5 Numerical example: skipping steps on one pixel

As in the DDPM post, here is one DDIM step on a single pixel with concrete numbers (the schedule table for $$T = 300$$, using the formulas derived above):

1. The clean pixel is $$x_0 = 0.6$$ and the noise is $$\epsilon = -1.2$$; at $$t = 300$$, $$\sqrt{\bar\alpha_{300}} = 0.219$$ and $$\sqrt{1-\bar\alpha_{300}} = 0.976$$, so $$x_{300} = 0.219 \times 0.6 + 0.976 \times (-1.2) = -1.039$$.
2. The network predicts the noise $$\hat\epsilon = -1.15$$ (off by only 0.05), and the recovered $$\hat x_0 = (-1.039 - 0.976 \times (-1.15)) / 0.219 = 0.378$$. The noise is guessed wrong by only 0.05, yet the clean pixel is off by 0.22: at high noise the error is amplified by $$0.976 / 0.219 \approx 4.5$$ times.
3. DDIM jumps directly to $$t = 200$$ ($$\sqrt{\bar\alpha_{200}} = 0.509$$, $$\sqrt{1-\bar\alpha_{200}} = 0.861$$): it mixes **the same** $$\hat x_0$$ and **the same** $$\hat\epsilon$$ again in the new proportions, $$x_{200} = 0.509 \times 0.378 + 0.861 \times (-1.15) = -0.798$$. One network call crosses 100 steps, where DDPM needs 100 calls.
4. At $$t = 200$$ the noise is smaller, the network gives a more accurate $$\hat\epsilon$$, and the error of $$\hat x_0$$ is amplified less, so the later steps gradually correct the deviation of step 2.

## 4. Why the result is still accurate after skipping steps

[Section 3](#3-constructing-a-reverse-process-that-can-skip-steps) showed that DDIM **allows** skipping steps. But after a big jump, why is the result still about the same as walking all 300 steps? [[1]](#ref-1)

### 4.1 If the noise prediction is perfect, one step is enough

Suppose the network's noise prediction for some image $$x_0$$ is exactly accurate, that is, $$\epsilon_\theta(x_t, t) = \epsilon$$. Then $$\hat x_0 = x_0$$ holds exactly, and at $$\eta = 0$$ one step from $$t = T$$ to $$s = 0$$ ($$\bar\alpha_0 = 1$$) gives:

$$
x_0^{\text{DDIM}} = \sqrt{1}\cdot\hat x_0 + \sqrt{1 - 1}\cdot\epsilon = x_0
$$

One step recovers it exactly. The code check of [Section 6.3](#63-code-checks) verifies this with a fake network that "knows the answer": whether the number of steps is 1, 5 or 50, the result agrees with $$x_0$$.

A real network cannot do this: on a very noisy $$x_T$$, the best it can do is predict **the average of all possible clean images** (what MSE training learns is the conditional expectation), so the $$\hat x_0$$ obtained in one step is a blurry average image (the first column of the experiment in [Section 7.1](#71-step-count-from-1-step-to-300-steps)). After moving to time steps with less noise, the network sees more information and $$\hat x_0$$ gets clearer and clearer. **Taking several steps is meant to let the network correct $$\hat x_0$$ repeatedly on increasingly clear inputs.** As long as $$\epsilon_\theta$$ changes smoothly along the trajectory, it does not need to be corrected at every time step.

### 4.2 Deterministic DDIM is Euler's method for an ODE

First, a review of the two concepts needed here: ordinary differential equations and Euler's method (see [the math foundations post, Section 10.2](/deep-learning/en/math-foundation/#102-the-euler-and-heun-methods)).

An **ordinary differential equation (ODE)** $$\frac{dy}{dx} = f(y, x)$$ describes "at each position, which direction and how fast $$y$$ should change". Knowing the starting point and the slope $$f$$ everywhere, we can follow the slopes to trace out the whole trajectory.

**Euler's method** is the simplest numerical solver: compute the slope once at the current point, assume the slope stays constant over this small segment, and take a step directly:

$$
y_{\text{next}} = y + (x_{\text{next}} - x)\cdot f(y, x)
$$

For example, with $$\frac{dy}{dx} = -y$$ and $$y(0) = 1$$, the exact solution is $$y(1) = e^{-1} \approx 0.368$$:

```python
def euler(num_steps):
    y, h = 1.0, 1.0 / num_steps      # start y(0) = 1, step size h
    for _ in range(num_steps):
        y = y + h * (-y)              # slope f(y) = -y
    return y

print(euler(1), euler(10), euler(100))   # 0.0  0.3487  0.3660, closer to 0.368 with more steps
```

Two points will be used later: **the larger the step size, the larger the error** (the error is roughly proportional to the step size); **the smoother the trajectory, the more accurate even a large step is**. The next part will show that deterministic DDIM is exactly Euler's method applied to an ODE about denoising, where the noise predicted by the network is the slope and "skipping steps" means "a large step size".

Now we write the update formula of DDIM in this form.

Divide both sides of the update formula at $$\eta = 0$$ by $$\sqrt{\bar\alpha_s}$$ and substitute $$\hat x_0$$:

$$
\frac{x_s}{\sqrt{\bar\alpha_s}}
= \frac{x_t}{\sqrt{\bar\alpha_t}} - \sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\,\epsilon_\theta + \sqrt{\frac{1-\bar\alpha_s}{\bar\alpha_s}}\,\epsilon_\theta
$$

Write $$\bar x = x / \sqrt{\bar\alpha}$$ (scaling the signal back to the original scale) and $$\lambda = \sqrt{(1-\bar\alpha)/\bar\alpha}$$ (the ratio of noise to signal, growing from 0 at $$t=0$$ to its maximum at $$t=T$$), and this becomes

$$
\bar x_s = \bar x_t + (\lambda_s - \lambda_t)\,\epsilon_\theta(x_t, t)
$$

This is exactly **Euler's method** for the ordinary differential equation

$$
\frac{d\bar x}{d\lambda} = \epsilon_\theta(x, t)
$$

namely the slope at the current point $$\times$$ the step size $$(\lambda_s - \lambda_t)$$. This explains why it can be accelerated:

- **The trajectory of an ODE is deterministic and smooth.** With no fresh noise injected at each step, the slope $$\epsilon_\theta$$ changes slowly along the trajectory, and a large step does not drift too far.
- **The error decreases linearly with the step size.** Euler's method is first-order: shrink the step size by 10 times and the error shrinks by about 10 times, the squared error by about 100 times. The convergence experiment of [Section 7.2](#72-convergence-speed) shows exactly this slope.
- **A faster sampler is just a better ODE solver.** DPM-Solver, Heun, UniPC and others solve the same ODE with higher-order methods and reach the same error with fewer steps ([Section 8](#8-relation-to-other-samplers)).

Here $$\lambda$$ is exactly $$1/\sqrt{\operatorname{SNR}}$$ (signal-to-noise ratio $$\operatorname{SNR} = \bar\alpha/(1-\bar\alpha)$$, see [the DDPM post, Section 11.2](/deep-learning/en/ddpm-from-scratch/#112-signal-to-noise-ratio-snr-and-error-amplification)). The $$\lambda$$ in papers such as DPM-Solver is another quantity: $$\lambda_{\text{DPM}} = \log\big(\sqrt{\bar\alpha}/\sqrt{1-\bar\alpha}\big) = \tfrac12 \log \operatorname{SNR}$$, i.e. half the log-SNR, which decreases as $$t$$ grows. The relation between the two is $$\lambda = e^{-\lambda_{\text{DPM}}}$$ in this post's notation; do not mix them up when reading those papers.

DDPM ($$\eta = 1$$) corresponds to an SDE with a random term (see [the Score SDE post, Section 5](/deep-learning/en/score-sde/#5-continuous-time-sdes)), and the random term can only be simulated accurately with small step sizes, so DDPM degrades faster than DDIM with few steps.

### 4.3 Geometric intuition: rotating along an arc

Since $$(\sqrt{\bar\alpha_t})^2 + (\sqrt{1-\bar\alpha_t})^2 = 1$$, we can think of $$x_t$$ as a point on the unit circle in the plane spanned by the directions of the clean image and the noise; the larger the angle, the more noise. One step at $$\eta = 0$$ **keeps the current estimates of the two directions, "clean image" and "noise", fixed, and rotates the angle from $$t$$ to $$s$$**:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" role="img" aria-label="Sketch of one DDIM step rotating along an arc">
  <defs><marker id="arA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="arB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2a6fdb"/></marker></defs>
  <line x1="80" y1="290" x2="320" y2="290" stroke="#475467" marker-end="url(#arA)"/>
  <line x1="80" y1="290" x2="80" y2="50" stroke="#475467" marker-end="url(#arA)"/>
  <text x="300" y="312" text-anchor="middle">estimate of the clean image</text>
  <text x="90" y="44">estimate of the noise</text>
  <path d="M80,90 A200,200 0 0,1 280,290" fill="none" stroke="#d0d5dd" stroke-width="2"/>
  <line x1="80" y1="290" x2="148.4" y2="102.1" stroke="#98a2b3" stroke-dasharray="4 3"/>
  <line x1="80" y1="290" x2="243.8" y2="175.3" stroke="#98a2b3" stroke-dasharray="4 3"/>
  <path d="M152,103.5 A200,200 0 0,1 239.5,171.5" fill="none" stroke="#2a6fdb" stroke-width="2.5" marker-end="url(#arB)"/>
  <circle cx="148.4" cy="102.1" r="6" fill="#e5484d"/>
  <circle cx="243.8" cy="175.3" r="6" fill="#2a6fdb"/>
  <circle cx="280" cy="290" r="6" fill="#12b76a"/>
  <circle cx="80" cy="90" r="5" fill="#98a2b3"/>
  <text x="158" y="92">current time t</text>
  <text x="258" y="168">jump to time s</text>
  <text x="290" y="282">clean image (angle 0)</text>
  <text x="72" y="94" class="sm" text-anchor="end">pure noise</text>
  <text x="430" y="95">One DDIM step (η = 0):</text>
  <text x="430" y="125" class="sm">1. Estimate the noise with the network; recover x̂0</text>
  <text x="430" y="150" class="sm">2. Keep both estimates, rotate the angle t → s</text>
  <text x="430" y="175" class="sm">3. Angle 0 is the clean image</text>
  <text x="430" y="215" class="sm">The more accurate the network's estimates,</text>
  <text x="430" y="238" class="sm">the larger the angle one step can cover.</text>
</svg>
<figcaption>Sketch: the horizontal and vertical axes are the directions of the clean image and the noise, and the distance from the point to the origin is always 1 (the squares of the signal and noise coefficients sum to 1).</figcaption>
</figure>

This is the same picture as the "rotation" of $$v$$-prediction in [Section 11 of the previous post](/deep-learning/en/ddpm-from-scratch/#11-what-the-network-should-predict-ε-x-or-v): $$v$$ is the tangent direction of this arc.

## 5. Implementation

### 5.1 Which time steps to choose

Training used $$T$$ time steps, and sampling picks only $$N$$ of them, in descending order. The simplest choice is to take $$N$$ evenly spaced points on $$[T-1, 0]$$ (0-based indices):

```python
def ddim_timesteps(T, num_steps):
    # 0-based indices in descending order; the first is always T-1 (pure noise x_T),
    # the last is 0
    if not 1 <= num_steps <= T:
        raise ValueError("num_steps must be in [1, T]")
    return torch.linspace(T - 1, 0, num_steps).round().long().tolist()

ddim_timesteps(300, 5)    # [299, 224, 150, 75, 0]
ddim_timesteps(300, 50)   # [299, 293, 287, ..., 6, 0]
```

After the last selected time step, there is one more jump to the "clean image" ($$\bar\alpha = 1$$), so the network is called $$N$$ times in total.

### 5.2 Single-step update

```python
@torch.no_grad()
def ddim_step(model, x_t, t_index, prev_index, sched, eta=0.0, clip_x0=False):
    # t_index = t - 1; prev_index = s - 1, and -1 means jumping to the clean image (ᾱ_0 = 1)
    t = torch.full((x_t.shape[0],), t_index, device=x_t.device, dtype=torch.long)   # [B]
    pred_noise = model(x_t, t)             # ε_θ(x_t, t)
    abar_t = sched["alpha_bars"][t_index]  # ᾱ_t
    # ᾱ_s
    abar_s = sched["alpha_bars"][prev_index] if prev_index >= 0 else abar_t.new_tensor(1.0)

    # x̂0 = (x_t − √(1−ᾱ_t) · ε_θ) / √ᾱ_t
    x0_hat = (x_t - torch.sqrt(1 - abar_t) * pred_noise) / torch.sqrt(abar_t)
    if clip_x0:
        # Optional: clip x̂0 to [-1, 1] and recompute ε from the clipped x̂0,
        # so that the two still satisfy the relation of x_t
        x0_hat = x0_hat.clamp(-1, 1)
        pred_noise = (x_t - torch.sqrt(abar_t) * x0_hat) / torch.sqrt(1 - abar_t)

    # σ² = η² · (1−ᾱ_s)/(1−ᾱ_t) · (1 − ᾱ_t/ᾱ_s)
    sigma2 = eta**2 * (1 - abar_s) / (1 - abar_t) * (1 - abar_t / abar_s)
    # √(1 − ᾱ_s − σ²); clamp keeps float error from making the radicand negative
    dir_coef = torch.sqrt(torch.clamp(1 - abar_s - sigma2, min=0.0))
    # x_s = √ᾱ_s · x̂0 + √(1−ᾱ_s−σ²) · ε_θ + σ · z
    return (torch.sqrt(abar_s) * x0_hat + dir_coef * pred_noise
            + torch.sqrt(sigma2) * torch.randn_like(x_t))
```

| Formula | Code | Shape |
|---|---|---|
| $$\epsilon_\theta(x_t, t)$$ | `pred_noise` | `[B, C, H, W]` |
| $$\bar\alpha_t,\ \bar\alpha_s$$ | `abar_t`, `abar_s` | scalar |
| $$\hat x_0$$ | `x0_hat` | `[B, C, H, W]` |
| $$\sigma_{t\to s}^2$$ | `sigma2` | scalar |
| $$\sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}$$ | `dir_coef` | scalar |
| $$z$$ | `torch.randn_like(x_t)` | `[B, C, H, W]` |
| $$x_s$$ | return value | `[B, C, H, W]` |

### 5.3 The complete sampling loop

```python
@torch.no_grad()
def sample_ddim(model, shape, sched, device, num_steps=50, eta=0.0, x_T=None, clip_x0=False):
    model.eval()
    sched = {k: v.to(device) for k, v in sched.items()}
    steps = ddim_timesteps(sched["betas"].shape[0], num_steps)  # e.g. [299, 293, ..., 0]
    # x_T ~ N(0, I); a fixed x_T can also be passed in, and at η = 0 the same x_T always
    # gives the same image
    x_t = torch.randn(shape, device=device) if x_T is None else x_T.to(device)
    for i, t_index in enumerate(steps):
        # The last step jumps to the clean image
        prev_index = steps[i + 1] if i + 1 < len(steps) else -1
        x_t = ddim_step(model, x_t, t_index, prev_index, sched, eta, clip_x0)
    return x_t                                                        # x_0
```

With classifier-free guidance, just replace the `model(x_t, t)` in `ddim_step` with the $$\epsilon_{\text{cfg}} = \epsilon_\theta(x_t, t, \varnothing) + w\,(\epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \varnothing))$$ of [Section 10 of the previous post](/deep-learning/en/ddpm-from-scratch/#10-conditional-generation-and-classifier-free-guidance); everything else stays the same.

> **Pitfalls**
>
> 1. **`linspace(...).long()` truncates; it does not round.** For example `linspace(299, 0, 4)` is `[299, 199.33, 99.67, 0]`, and `.long()` gives `[299, 199, 99, 0]`, whereas rounding should give `[299, 199, 100, 0]`. Truncation makes all the middle time steps systematically too small and the spacing uneven. Call `.round()` first and then `.long()`.
> 2. **The last step must jump to $$\bar\alpha = 1$$.** A common way to write it jumps only between the selected time steps (`for i in range(len(steps) - 1)`), stops at index 0, which is the paper's $$t = 1$$, and returns an $$x_1$$ that still has a little noise. In this example $$\bar\alpha_1 = 0.9999$$ and the difference is invisible, but with a larger $$\beta_1$$ or fewer steps residual noise is left.
> 3. **The first step must start from $$T-1$$.** The starting point $$x_T \sim \mathcal{N}(0, I)$$ holds only at $$t = T$$. Some implementations (for example `arange(0, T, T // N)` reversed) have $$T - T/N$$ as the first step, which treats pure noise as an $$x_t$$ with less noise, and the image comes out grayish with too little contrast.
> 4. **Apply `clamp` to the `1 - abar_s - sigma2` under the square root first.** At $$\eta \le 1$$ it is theoretically non-negative, but when jumping to $$\bar\alpha_s = 1$$ it is exactly 0, and float error can turn it into a tiny negative number; some implementations even allow $$\eta > 1$$, and then it really goes negative. Once `sqrt` gives `nan`, it propagates all the way to the end. Use `clamp(min=0)` before the square root.
> 5. **Recompute $$\epsilon$$ after clipping $$\hat x_0$$.** If you clip only $$\hat x_0$$ and still use the original $$\epsilon_\theta$$ for the direction term, the two terms no longer correspond to the same $$x_t$$. `clip_x0` is off by default; turning it on is more stable in pixel space with very few steps, and latent diffusion (see [the LDM post, Section 3](/deep-learning/en/latent-diffusion/#3-the-papers-overall-architecture)) generally does not clip.
> 6. **With too few steps, the last selected time step is wasted.** The evenly spaced choice always selects index 0, and jumping from 0 to the clean image does almost nothing. For example at $$N = 2$$ the selection is `[299, 0]`, only the first step is actually useful, and the result is the same as $$N = 1$$ (see 8.2). Switching to an "end-aligned" choice (for example `[299, 149]` for $$N=2$$) alleviates this, and for $$N \ge 20$$ the two choices are almost the same.

### 5.4 Summary: the complete DDIM sampling pipeline

| Step | Formula | Code |
|---|---|---|
| 1 | Choose $$N$$ time steps in descending order $$\tau_1 > \tau_2 > \dots > \tau_N$$ | `ddim_timesteps(T, N)` |
| 2 | Draw $$x_{\tau_1} \sim \mathcal{N}(0, I)$$ | `torch.randn(shape)` |
| 3 | For each pair of adjacent time steps $$(t, s)$$: the network predicts $$\hat\epsilon = \epsilon_\theta(x_t, t)$$ | `model(x_t, t)` |
| 4 | Recover $$\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon) / \sqrt{\bar\alpha_t}$$ | first half of `ddim_step` |
| 5 | Recombine $$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\,\hat\epsilon + \sigma z$$ ($$\sigma = 0$$ when $$\eta = 0$$) | second half of `ddim_step` |
| 6 | The last step jumps to $$\bar\alpha = 1$$ and outputs $$\hat x_0$$ | end of `sample_ddim` |

Compared with DDPM sampling, there are only two differences: the time steps are a selected subset; and each step first estimates $$\hat x_0$$ and recombines in the proportions of the target time step, rather than "going back one step". The network, the schedule table and the training procedure are completely unchanged.

## 6. DDIM inversion: recovering the noise from an image

### 6.1 Why inversion is possible

At $$\eta = 0$$, DDIM is a deterministic map $$x_T \mapsto x_0$$, and it solves an ODE ([Section 4.2](#42-deterministic-ddim-is-eulers-method-for-an-ode)). An ODE can be integrated backwards, so given a **real image** $$x_0$$ we can also find an $$x_T$$ such that DDIM, starting from this $$x_T$$, generates exactly $$x_0$$. This is called **DDIM inversion**, and it is the basis of many image editing methods: first invert a real image into noise, change the condition a little (for example swap the text prompt), and then generate back with DDIM. [[1]](#ref-1)

The update formula is exactly the same as in sampling, only with the direction reversed, going from a small time step $$s$$ to a large time step $$t$$:

$$
x_t = \sqrt{\bar\alpha_t}\,\hat x_0 + \sqrt{1-\bar\alpha_t}\;\epsilon_\theta(x_s, s),\qquad
\hat x_0 = \frac{x_s - \sqrt{1-\bar\alpha_s}\,\epsilon_\theta(x_s, s)}{\sqrt{\bar\alpha_s}}
$$

Note that there is an approximation here: exact inversion needs $$\epsilon_\theta(x_t, t)$$ at the end point, but $$x_t$$ is exactly what we are solving for, so $$\epsilon_\theta(x_s, s)$$ at the starting point is used instead. The smaller the step size, the closer the two are.

### 6.2 Code

```python
@torch.no_grad()
def ddim_invert(model, x0, sched, num_steps=50):
    model.eval()
    steps = ddim_timesteps(sched["betas"].shape[0], num_steps)[::-1]  # 0, ..., T-1 (ascending)
    seq = [-1] + steps  # -1 means the clean image (ᾱ = 1)
    x = x0
    for s_index, t_index in zip(seq[:-1], seq[1:]):
        # Approximate with ε_θ(x_s, s) at the start; the clean image has no time step,
        # so use index 0
        s = torch.full((x.shape[0],), max(s_index, 0), device=x.device, dtype=torch.long)
        eps = model(x, s)                                               # ε_θ(x_s, s)
        abar_s = sched["alpha_bars"][s_index] if s_index >= 0 else x.new_tensor(1.0)
        abar_t = sched["alpha_bars"][t_index]
        x0_hat = (x - torch.sqrt(1 - abar_s) * eps) / torch.sqrt(abar_s)   # x̂0
        # x_t = √ᾱ_t x̂0 + √(1−ᾱ_t) ε
        x = torch.sqrt(abar_t) * x0_hat + torch.sqrt(1 - abar_t) * eps
    return x                                                            # x_T

# Reconstruction: x_T = ddim_invert(model, x0, sched, 50)
#                 x0_rec = sample_ddim(model, x0.shape, sched, device, num_steps=50, x_T=x_T)
```

> **Pitfalls**
>
> 1. **Only $$\eta = 0$$ can be inverted.** At $$\eta > 0$$ every step has fresh random noise, the same $$x_T$$ generates a different image every time, and inversion is meaningless.
> 2. **Inversion and generation must use the same time steps and the same condition.** Inverting with 50 steps and generating with 20, or inverting with class A and generating with class B, will not recover the original image (the latter is exactly the effect "editing" wants).
> 3. **CFG breaks inversion.** At $$w > 1$$, $$\epsilon_{\text{cfg}}$$ is no longer a "consistent" noise estimate, the error is amplified at every step, and the reconstruction gets distorted (the last row of 8.5). Inverting with $$w = 1$$ (or without a condition) is more accurate; real editing methods (such as null-text inversion) deal with this problem specifically.
> 4. **The $$x_T$$ obtained by inversion does not look like standard Gaussian noise.** It often still shows the outline of the original image, and its statistics are not exactly $$\mathcal{N}(0, I)$$. When interpolating or editing on it, remember that it is "atypical" noise.

### 6.3 Code checks

A fake network that "knows the answer" (it returns the exact noise for a fixed $$x_0$$) is used to check the derivations and code of Sections 3–6, and it runs in a few seconds. `make_beta_schedule` comes from [the DDPM post, Section 4](/deep-learning/en/ddpm-from-scratch/#4-noise-schedule):

```python
T = 300
sched = make_beta_schedule(T)

class OracleNoise(torch.nn.Module):
    # Knows x0 and returns the exact noise ε = (x_t − √ᾱ_t x0) / √(1−ᾱ_t)
    def __init__(self, x0, alpha_bars):
        super().__init__()
        self.x0, self.alpha_bars = x0, alpha_bars
    def forward(self, x_t, t):
        abar = self.alpha_bars[t].view(-1, 1, 1, 1)
        return (x_t - torch.sqrt(abar) * self.x0) / torch.sqrt(1 - abar)

x0 = torch.rand(2, 1, 8, 8) * 2 - 1
oracle = OracleNoise(x0, sched["alpha_bars"])

# 1. Time steps: start from T-1, no repeats
for n in [1, 2, 10, 50, 300]:
    steps = ddim_timesteps(T, n)
    assert steps[0] == T - 1 and len(set(steps)) == n

# 2. At η = 1 and s = t−1, σ² is the DDPM posterior variance β̃_t (Section 3.4)
ab = sched["alpha_bars"]
for t in [1, 50, 299]:
    sigma2 = (1 - ab[t - 1]) / (1 - ab[t]) * (1 - ab[t] / ab[t - 1])
    assert torch.allclose(sigma2, sched["posterior_variance"][t], rtol=1e-4)

# 3. With a perfect noise prediction, 1, 5 and 50 steps all recover x0 exactly (Section 4.1)
for n in [1, 5, 50]:
    assert torch.allclose(sample_ddim(oracle, x0.shape, sched, "cpu", num_steps=n), x0,
                          atol=1e-4)

# 4. η = 0 is deterministic, and generating after inversion recovers x0 (Section 6)
x_T = ddim_invert(oracle, x0, sched, num_steps=20)
a = sample_ddim(oracle, x0.shape, sched, "cpu", num_steps=20, x_T=x_T)
b = sample_ddim(oracle, x0.shape, sched, "cpu", num_steps=20, x_T=x_T)
assert torch.equal(a, b) and torch.allclose(a, x0, atol=1e-4)
```

## 7. Experiments

All the results below use the same model trained in the previous post (FashionMNIST, $$T = 300$$, class-conditional Tiny U-Net), with no retraining at all. Unless stated otherwise, they use CFG $$w = 3$$ and $$\eta = 0$$, and the same row uses the same initial noise $$x_T$$.

### 7.1 Step count: from 1 step to 300 steps

One class per row (trouser, sneaker, bag, ankle boot, dress, pullover); all DDIM columns in the same row start from the same $$x_T$$:

![DDIM with different step counts](/deep-learning/assets/ddim/ddim_steps.png)

- **1 step** (and 2 steps, for the reason in pitfall 6): one jump all the way down gives the network's "average guess" of $$x_0$$, with the right outline but blurry details, consistent with the analysis of [Section 4.1](#41-if-the-noise-prediction-is-perfect-one-step-is-enough).
- **5 steps** already take shape, and **after 10 steps** it is hard to tell from 300 steps. The images in the same row have the same shape, which shows that they converge to the end point of the same ODE trajectory.
- **The last column, DDPM**, starts from the same $$x_T$$ but gets a different image: DDPM adds fresh random noise at every step, and the end point is not determined by $$x_T$$.

Generating 6 images on this machine's CPU: DDIM takes about 0.12 s with 10 steps and about 0.67 s with 50 steps, and DDPM with 300 steps about 4.0 s. The time is proportional to the number of network calls (CFG is used, so the network is called twice per step).

### 7.2 Convergence speed

With 64 different $$x_T$$, take the 300-step DDIM result as the "exact solution" and compute the mean squared error between the $$N$$-step result and it:

![DDIM convergence](/deep-learning/assets/ddim/ddim_convergence.png)

From 5 steps on, it is roughly a straight line with slope about $$-2$$ on log-log axes: 10 times more steps lowers the squared error by about two orders of magnitude (10 steps $$6.5 \times 10^{-3}$$, 100 steps $$4.3 \times 10^{-5}$$, about 150 times, slightly more than the 100 times that a slope of $$-2$$ corresponds to). This is exactly the signature of first-order Euler's method (the error is proportional to the step size, and the squared error to the square of the step size), confirming the ODE interpretation of [Section 4.2](#42-deterministic-ddim-is-eulers-method-for-an-ode).

The errors for 1 and 2 steps are the same, which is the waste described in pitfall 6. Switching the time steps to the end-aligned choice is clearly better with few steps, and the two are the same with more steps:

| Steps $$N$$ | Evenly spaced (includes 0) | Squared error | End-aligned | Squared error |
|---|---|---|---|---|
| 2 | `[299, 0]` | 0.183 | `[299, 149]` | 0.062 |
| 3 | `[299, 150, 0]` | 0.060 | `[299, 199, 99]` | 0.035 |
| 5 | `[299, 224, 150, 75, 0]` | 0.023 | `[299, 239, ..., 59]` | 0.017 |
| 10 | `[299, 266, ..., 0]` | 0.0065 | `[299, 269, ..., 29]` | 0.0057 |
| 20 | `[299, 283, ..., 0]` | 0.0018 | `[299, 284, ..., 14]` | 0.0018 |

### 7.3 $$\eta$$: determinism versus diversity

The same $$x_T$$, 50 steps, 5 runs for each $$\eta$$ (a different seed for the random term $$z$$ each time). The top three rows are trousers and the bottom three rows are sneakers:

![DDIM eta](/deep-learning/assets/ddim/ddim_eta.png)

- $$\eta = 0$$: the 5 results are exactly identical. The image is determined by $$x_T$$ alone, and all the diversity comes from the initial noise.
- $$\eta = 0.5$$ and $$1$$: every run is different; $$x_T$$ determines only the rough pose, and the details are decided by the random term at each step. The larger $$\eta$$ is, the larger the differences.

Use $$\eta = 0$$ when you need reproducibility, invertibility or interpolation; increase $$\eta$$ when you want more variations around the same $$x_T$$.

### 7.4 Interpolation in noise space

At $$\eta = 0$$, $$x_T \mapsto x_0$$ is a continuous map, so interpolating between two initial noises makes the generated images transition smoothly. Each row fixes one class (ankle boot, sneaker, T-shirt), and the columns are the interpolation coefficient $$u$$:

![DDIM interpolation](/deep-learning/assets/ddim/ddim_interp.png)

The interpolation must use **spherical interpolation (slerp)**, not linear interpolation:

$$
\operatorname{slerp}(a, b; u) = \frac{\sin((1-u)\theta)}{\sin\theta}\,a + \frac{\sin(u\theta)}{\sin\theta}\,b,\qquad \cos\theta = \frac{\langle a, b\rangle}{\lVert a\rVert\,\lVert b\rVert}
$$

The length of a high-dimensional standard Gaussian vector is almost always near $$\sqrt{d}$$ (here $$d = 784$$, about 28). Two independent noises are almost orthogonal, and the midpoint $$\tfrac12(a+b)$$ of linear interpolation has length only about $$\sqrt{d/2}$$, which no longer looks like a sample from $$\mathcal{N}(0, I)$$, and the generated image turns gray and blurry. Slerp walks along the sphere, and the length stays unchanged.

### 7.5 Inversion and reconstruction

Take 8 real images from the test set (unseen during model training), run DDIM inversion with their true classes and $$w = 1$$, and then generate back from the resulting $$x_T$$:

![DDIM inversion](/deep-learning/assets/ddim/ddim_inversion.png)

- The second row is the $$x_T$$ obtained by inversion (rescaled for display). It clearly carries the outline of the original image, and its standard deviation is about 0.6 rather than the 1 of a standard Gaussian, which is exactly the "atypical noise" of pitfall 4.
- The squared error of the 50-step reconstruction is about $$3.6 \times 10^{-4}$$, and of 300 steps about $$1.1 \times 10^{-5}$$, with no visible difference to the eye. The more steps, the smaller the error of "approximating the end point with the $$\epsilon$$ at the start".
- The last row inverts and reconstructs with $$w = 3$$ instead; the squared error rises to $$1.2 \times 10^{-2}$$, and the hem of the dress (column 4) is clearly deformed.

## 8. Relation to other samplers

| | DDPM | DDIM ($$\eta=0$$) | Higher-order ODE samplers |
|---|---|---|---|
| Training | MSE of noise prediction | The same model | The same model |
| Reverse process | Stochastic, Markov | Deterministic, non-Markovian | Deterministic |
| Mathematically equivalent to | SDE, simulated in small steps | ODE, first-order Euler | ODE, second order and above (Heun, DPM-Solver, UniPC, etc.) |
| Typical step count | $$T$$ (hundreds to 1000) | 20–100 | 10–25 |
| Same $$x_T$$ | Different result each time | Fixed result, invertible | Fixed result |

The `DDIMScheduler`, `EulerDiscreteScheduler` and `DPMSolverMultistepScheduler` in libraries such as Stable Diffusion (see [the overall flow in the Stable Diffusion post](/deep-learning/en/stable-diffusion/)) are exactly the different columns of this table: the U-Net (see [the neural network basics post, Section 11.2](/deep-learning/en/nn-basics/#112-u-net)) is the same, and only how to walk from $$\epsilon_\theta$$ to $$x_0$$ step by step changes. Once you understand DDIM's "predict $$\hat x_0$$, then re-noise" and its ODE interpretation, the other samplers all improve accuracy on top of it.

## 9. Summary

| Question | Conclusion | See |
|---|---|---|
| Why no retraining | The training objective of DDPM depends only on the marginal distribution $$q(x_t \mid x_0)$$; the reverse process of DDIM has the same marginals | Section 1.2, 3.2 |
| What one step does | Recover $$\hat x_0$$ from $$\epsilon_\theta$$, then recombine $$\hat x_0$$ and the same predicted noise in the proportions of the target time step $$s$$ | 4.3 |
| What $$\eta$$ does | $$\eta = 0$$ is deterministic; $$\eta = 1$$ with $$s = t-1$$ is DDPM | 4.4, 8.3 |
| Why skipping is still accurate | At $$\eta = 0$$ it is Euler's method for the ODE $$d\bar x / d\lambda = \epsilon_\theta$$ with a smooth trajectory; the squared error falls roughly as $$N^{-2}$$ with the number of steps | Section 4, 7.2 |
| Key points of the implementation | Round the time steps, start from $$T-1$$; jump to $$\bar\alpha = 1$$ at the end; `clamp` under the square root; recompute $$\epsilon$$ after clipping $$\hat x_0$$ | Section 5 |
| Inversion | A deterministic ODE can be solved backwards; use the same time steps and condition, and CFG with $$w > 1$$ makes the reconstruction worse | Section 6, 7.5 |
| Experimental conclusion | With the same model, 10 steps are already almost the same as 300 steps; 50 steps are about 6 times faster than 300-step DDPM | 8.1 |

DDPM, DDIM and the faster ODE samplers share the same network, and differ only in "how $$\epsilon_\theta$$ is used to walk from $$x_T$$ to $$x_0$$": DDPM simulates an SDE in small steps, DDIM is a first-order ODE solver, and DPM-Solver and others are higher-order ODE solvers.

## 10. Self-check

1. Does the training objective of DDPM use the relation between the two adjacent steps $$x_{t-1}$$ and $$x_t$$? What does this mean for DDIM?
2. Verify that the $$q_\sigma(x_s \mid x_t, x_0)$$ of DDIM gives the same $$q(x_s \mid x_0)$$ as DDPM: what are the mean and the variance?
3. What does $$\sigma_{t\to s}^2$$ equal when $$\eta = 1$$ and $$s = t-1$$?
4. The numerical example in the Background: $$x_{300} = -1.039$$, the network predicts $$\hat\epsilon = -1.15$$, and $$\hat x_0 = 0.378$$. At $$\eta = 0$$, jumping to $$t = 200$$ ($$\sqrt{\bar\alpha_{200}} = 0.509$$, $$\sqrt{1-\bar\alpha_{200}} = 0.861$$), what is $$x_{200}$$?
5. If the network's noise prediction is exactly accurate, how many steps does DDIM at $$\eta = 0$$ need? Why does a real network get a blurry image in one step?
6. If the $$\epsilon_\theta$$ in the direction term is replaced with freshly sampled `randn`, is the sampler still usable? What changes?
7. What is the difference between the $$\lambda$$ of this post and the $$\lambda$$ in DPM-Solver?
8. When choosing time steps, why `round()` before `long()`? Why must the first step be $$T-1$$?
9. With the evenly spaced choice, why is the error at $$N = 2$$ the same as at $$N = 1$$? How can it be improved?
10. Why can DDIM inversion be done only at $$\eta = 0$$? Which approximation is used in inversion?
11. Why must noise-space interpolation use slerp rather than linear interpolation?

<details markdown="1">
<summary>Answers</summary>

1. No. $$L_\text{simple}$$ uses only the marginal distribution $$q(x_t \mid x_0)$$ at a single time step. So any process with the same marginals trains to the same $$\epsilon_\theta$$, and DDIM can switch to a reverse process that can skip steps without retraining.
2. Given $$x_0$$, $$x_s = \sqrt{\bar\alpha_s}\,x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\,\epsilon + \sigma z$$ with $$\epsilon$$ and $$z$$ independent, so the mean is $$\sqrt{\bar\alpha_s}\,x_0$$ and the variance is $$(1-\bar\alpha_s-\sigma^2) + \sigma^2 = 1-\bar\alpha_s$$, the same as DDPM.
3. Since $$\bar\alpha_t / \bar\alpha_{t-1} = \alpha_t$$, $$\sigma^2 = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t = \tilde\beta_t$$, exactly the posterior variance of DDPM.
4. $$x_{200} = 0.509 \times 0.378 + 0.861 \times (-1.15) = 0.192 - 0.990 = -0.798$$.
5. One step. $$\hat x_0 = x_0$$, and jumping directly from $$t = T$$ to $$\bar\alpha = 1$$ gives $$x_0$$. On $$x_T$$ a real network can only predict the average of all possible clean images (the optimum of MSE is the conditional expectation), so one step gives the average image.
6. It is usable. This amounts to taking $$\sigma$$ at its maximum $$\sqrt{1-\bar\alpha_s}$$, and the marginals are still correct; but sampling is no longer deterministic, each step throws away the noise information already in $$x_t$$, and quality drops noticeably with few steps.
7. The $$\lambda = \sqrt{(1-\bar\alpha)/\bar\alpha} = 1/\sqrt{\operatorname{SNR}}$$ of this post increases with $$t$$; the $$\lambda = \tfrac12 \log \operatorname{SNR}$$ of DPM-Solver decreases as $$t$$ increases. This post's $$\lambda = e^{-\lambda_{\text{DPM}}}$$.
8. `.long()` truncates, which makes the middle time steps systematically too small and unevenly spaced. The starting point $$x_T \sim \mathcal{N}(0, I)$$ holds only at $$t = T$$ (index $$T-1$$); starting from a smaller time step treats pure noise as an $$x_t$$ with less noise, and the image comes out grayish.
9. At $$N = 2$$ the selection is `[299, 0]`, jumping from index 0 to the clean image does almost nothing, and only the first step is actually useful. Switch to the end-aligned choice (for example `[299, 149]`).
10. At $$\eta > 0$$ every step has fresh random noise, $$x_T \mapsto x_0$$ is not a deterministic map, and inversion is meaningless. The exact update in inversion needs $$\epsilon_\theta(x_t, t)$$ at the end point, but $$x_t$$ is exactly what we are solving for, so $$\epsilon_\theta(x_s, s)$$ at the start is used instead, and the smaller the step size the more accurate.
11. The length of a high-dimensional standard Gaussian vector is almost always near $$\sqrt{d}$$, two independent noises are almost orthogonal, and the midpoint of linear interpolation has length only about $$\sqrt{d/2}$$, which does not look like a sample from $$\mathcal{N}(0, I)$$, so the generated image turns gray and blurry. Slerp walks along the sphere, and the length stays unchanged.

</details>

## 11. Key takeaways

- **Why does DDIM need no retraining?** The training objective of DDPM depends only on the marginal distribution $$q(x_t \mid x_0)$$ at each $$t$$. DDIM constructs a process with the same marginals that can jump between any two time steps, so the training objective and the network are unchanged and only the sampler is replaced.
- **What does one DDIM step do?** First recover $$\hat x_0$$ from $$\epsilon_\theta$$, then recombine $$\hat x_0$$ and the same predicted noise in the proportions of time step $$s$$: $$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\,\epsilon_\theta + \sigma z$$.
- **Why is skipping steps still accurate?** At $$\eta = 0$$, DDIM is Euler's method for the ODE $$d\bar x / d\lambda = \epsilon_\theta$$, with a deterministic and smooth trajectory, and the error decreases linearly with the step size. In the experiments 10 steps are already almost the same as 300 steps.
- **What does $$\eta$$ control?** How much fresh noise is injected at each step. $$\eta = 0$$ is deterministic, and the same $$x_T$$ gives the same image; $$\eta = 1$$ without skipping is DDPM.
- **How are DDPM and DDIM related?** DDPM is the special case of DDIM with $$\eta = 1$$ and $$s = t-1$$.
- **What does DDIM inversion rely on?** A deterministic ODE can be integrated backwards. Inversion and generation must use the same time steps and condition, and CFG with $$w > 1$$ makes inversion worse.
- **Pitfalls**: round the time steps and start from $$T-1$$; jump to $$\bar\alpha = 1$$ at the end; $$\sigma$$ uses $$\bar\alpha_t/\bar\alpha_s$$; the direction term uses the predicted noise, not fresh noise; `clamp` under the square root; recompute $$\epsilon$$ after clipping $$\hat x_0$$.
