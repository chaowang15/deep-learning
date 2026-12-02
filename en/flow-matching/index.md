---
date: 2026-11-27 22:49:00 -0800
tags: [Diffusion, Flow Matching, Rectified Flow, Sampling]
keywords: >-
  Flow Matching, Rectified Flow, Reflow, conditional flow matching, velocity field, probability path, continuity equation, ODE, Euler, Heun, DDIM, v-prediction, logit-normal, timestep shift, Stable Diffusion 3, FLUX, PyTorch.
summary: >-
  Flow matching and rectified flow: why regressing a single velocity ε − x₀ is enough to learn to carry noise to data. From velocity fields and the continuity equation to the conditional loss, straight paths and reflow, the exact link to DDPM/DDIM, and the training details of SD3 and FLUX, with a 2-D reflow experiment and a FashionMNIST implementation.
layout: note
lang: en
title: "Flow matching and rectified flow: from velocity fields to SD3"
description: "Flow matching and rectified flow from scratch: velocity fields, the conditional flow matching loss, straight paths and reflow, the exact link to DDPM/DDIM, SD3/FLUX training details, and a PyTorch implementation with experiments."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Flow matching and rectified flow: from velocity fields to SD3

[DDPM](/deep-learning/en/ddpm-from-scratch/) splits generation into hundreds of small steps of "remove a little noise"; [DDIM](/deep-learning/en/ddim/) found that deterministic sampling is actually solving an ODE, so it can finish in a few dozen steps. **Flow matching** takes this observation to its conclusion: since an ODE is what we end up using, **learn the velocity field of this ODE directly**, without the wrapper of a "noising Markov chain" (see [the math foundations post, Section 2.5](/deep-learning/en/math-foundation/#25-markov-chains)) and "predicting the noise".

Its most common form (rectified flow) is just two lines:

$$
x_t = (1-t)\,x_0 + t\,\epsilon,\qquad \mathcal{L} = \mathbb{E}\,\big\lVert v_\theta(x_t, t) - (\epsilon - x_0)\big\rVert^2
$$

That is, draw a straight line between the data and the noise, and have the network predict the velocity of motion along the line. Stable Diffusion 3 (see [the overall flow in the Stable Diffusion post](/deep-learning/en/stable-diffusion/)), FLUX, and video models such as Movie Gen, Wan and HunyuanVideo are all trained with this objective.

The notation in this post is consistent with the earlier diffusion series: **$$t = 0$$ is data and $$t = 1$$ is noise**, and generation goes from $$t = 1$$ to $$t = 0$$. This is the same as the SD3 paper, but the opposite direction to the two original papers on flow matching and rectified flow; [Section 2](#2-notation) gives a comparison table.

## References

This post mainly follows the original flow matching paper [1] and the original rectified flow paper [2]; the training setup of SD3 comes from [3]. For systematic study see Meta's tutorial and codebase [4], and for the correspondence with diffusion models see the blog post [5]. The text marks specific sources with [n].

- <a id="ref-1"></a>**[1] Main flow matching paper**: Lipman, Chen, Ben-Hamu, Nickel, Le. *Flow Matching for Generative Modeling*. ICLR 2023. [arxiv.org/abs/2210.02747](https://arxiv.org/abs/2210.02747). The conditional flow matching loss and the proof of its equivalence to the marginal objective ([Section 4](#4-flow-matching)) come from this paper.
- <a id="ref-2"></a>**[2] Main rectified flow paper**: Liu, Gong, Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023. [arxiv.org/abs/2209.03003](https://arxiv.org/abs/2209.03003). Straight-line interpolation, reflow and its properties ([Section 5](#5-rectified-flow-straight-paths-and-reflow)) come from this paper.
- <a id="ref-3"></a>**[3] SD3**: Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*. ICML 2024. [arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206). Logit-normal time sampling and the resolution-dependent time shift ([Section 9](#9-flow-matching-in-sd3-and-flux)) come from this paper.
- <a id="ref-4"></a>**[4] The most systematic tutorial and code**: Lipman et al. *Flow Matching Guide and Code*. 2024. [arxiv.org/abs/2412.06264](https://arxiv.org/abs/2412.06264), codebase [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching). It has the definitions, proofs and many variants; look here when the details of a derivation are unclear.
- <a id="ref-5"></a>**[5] A blog post that explains the relation to diffusion**: Gao, Hoogeboom, Heek, Bortoli, Murphy, Salimans. *Diffusion Meets Flow Matching: Two Sides of the Same Coin*. 2024. [diffusionflow.github.io](https://diffusionflow.github.io/). More discussion of "one Euler step equals one DDIM step" ([Section 6](#6-relation-to-ddpm-and-ddim)) and of converting the loss weighting can be found here.
- <a id="ref-6"></a>**[6] Reflow on a large model**: Liu et al. *InstaFlow: One Step is Enough for High-Quality Diffusion-Based Text-to-Image Generation*. ICLR 2024. [arxiv.org/abs/2309.06380](https://arxiv.org/abs/2309.06380). Doing reflow on Stable Diffusion and then distilling gives a one-step generation model ([Section 5.4](#54-after-reflow-one-step-generation)).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | What diffusion leaves open; learning a velocity field directly; regressing only the conditional velocity; the overall pipeline |
| 2 | Notation | $$t=0$$ data, $$t=1$$ noise; the opposite direction to the original papers |
| 3 | Generating data with an ODE | Velocity fields, probability paths, the continuity equation |
| 4 | Flow matching | The marginal velocity field cannot be written down, but the conditional velocity field can be regressed, with the same gradient |
| 5 | Rectified flow | Straight paths; the marginal trajectories are still curved; reflow straightens them |
| 6 | Relation to DDPM / DDIM | Both are Gaussian paths; prediction targets and loss weightings are interchangeable; one Euler step is one DDIM step |
| 7 | Implementation | Training loss, time sampling, Euler / Heun sampling, CFG, code checks |
| 8 | FashionMNIST experiments | Step count, sampler order |
| 9 | What SD3 / FLUX do | Logit-normal time sampling, resolution-dependent time shift, guidance distillation |
| 10–12 | Summary, self-check, key takeaways | |

### Prerequisites

- **The forward noising of DDPM** $$x_t = a_t x_0 + s_t \epsilon$$ ($$a_t = \sqrt{\bar\alpha_t}$$, $$s_t = \sqrt{1-\bar\alpha_t}$$), and the three prediction targets ε / x₀ / v: see [DDPM from scratch, Section 5](/deep-learning/en/ddpm-from-scratch/#5-forward-noising-the-forward-process) and [Section 11](/deep-learning/en/ddpm-from-scratch/#11-what-the-network-should-predict-ε-x-or-v).
- **ODEs and Euler's method** (see [the math foundations post, Section 10.2](/deep-learning/en/math-foundation/#102-the-euler-and-heun-methods)), and "deterministic DDIM is Euler's method for an ODE": see the Background section of [DDIM](/deep-learning/en/ddim/) and [Section 6](#6-relation-to-ddpm-and-ddim) of this post.
- **The problem generative models solve** (turning sampling from a simple distribution into sampling from the data distribution): see [VAE](/deep-learning/en/generative-models-1-vae/) and [GAN](/deep-learning/en/generative-models-2-gan/). The 2-D experiment in this post uses the same "8 Gaussians" data as the GAN post, so the two can be compared.

## 1. Background

Diffusion models already generate very good images, but they are somewhat awkward to use. This chapter first says what problems they leave behind, then the idea of flow matching, and why it only needs to regress a very simple target. DDPM and DDIM themselves are not explained again; see [DDPM from scratch](/deep-learning/en/ddpm-from-scratch/) and [DDIM](/deep-learning/en/ddim/).

### 1.1 What diffusion models leave open

- **Curved trajectories, many steps.** DDPM splits generation into hundreds of small "remove a little noise" steps; DDIM found that deterministic sampling is actually solving an ODE, which can be finished in a few dozen steps. But the trajectories of this ODE are curved, and a numerical solver such as Euler's method walking along a curve makes a small error at every step; with large steps it drifts off, so the step count is hard to reduce further.
- **Too many differing design choices.** How to choose the [noise schedule](/deep-learning/en/ddpm-from-scratch/#4-noise-schedule), whether the network predicts $$\epsilon$$, $$x_0$$ or $$v$$, how the loss is weighted, whether to sample with DDPM or DDIM: each has several options, and they are entangled, so changing one often means retuning the others.
- **The training target is one layer removed.** The network predicts "the noise that was added", and the schedule has to convert it into a direction of motion before the sampler can use it. What is really needed is "where does this point go next".

### 1.2 Velocity fields and flows


Imagine a small arrow drawn at every position of the plane, indicating "when a particle arrives here, in which direction and how fast it moves next". Together these arrows are called a **velocity field** (vector field) $$u_t(x)$$, which can change with time $$t$$. Put a particle somewhere and let it follow the arrows all the time; the trajectory it traces satisfies the ODE

$$
\frac{dx_t}{dt} = u_t(x_t)
$$

Put **a whole crowd** of particles in at the same time, and their overall distribution changes accordingly. What flow matching does is find a velocity field such that: a crowd of particles following a standard Gaussian, placed at $$t = 1$$ and walked backwards along the arrows to $$t = 0$$, turns into exactly a crowd of points following the data distribution.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 280" role="img" aria-label="A velocity field carries one blob of Gaussian noise into two blobs of data">
  <defs><marker id="fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#98a2b3"/></marker>
  <marker id="fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e0662b"/></marker></defs>
  <circle cx="620" cy="140" r="70" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="620" y="236" text-anchor="middle">t = 1: standard Gaussian noise ε</text>
  <ellipse cx="130" cy="78" rx="42" ry="26" fill="#fff4ec" stroke="#e0662b"/>
  <ellipse cx="130" cy="202" rx="42" ry="26" fill="#fff4ec" stroke="#e0662b"/>
  <text x="130" y="258" text-anchor="middle">t = 0: data x₀ (two blobs)</text>
  <g stroke="#98a2b3" stroke-width="1.2" marker-end="url(#fa)">
    <line x1="520" y1="95" x2="485" y2="88"/><line x1="520" y1="140" x2="485" y2="140"/><line x1="520" y1="185" x2="485" y2="192"/>
    <line x1="420" y1="80" x2="385" y2="72"/><line x1="420" y1="125" x2="385" y2="112"/><line x1="420" y1="155" x2="385" y2="168"/><line x1="420" y1="200" x2="385" y2="208"/>
    <line x1="320" y1="70" x2="285" y2="70"/><line x1="320" y1="110" x2="285" y2="96"/><line x1="320" y1="170" x2="285" y2="184"/><line x1="320" y1="210" x2="285" y2="210"/>
    <line x1="230" y1="75" x2="195" y2="76"/><line x1="230" y1="205" x2="195" y2="203"/>
  </g>
  <path d="M600,120 C500,110 420,100 300,80 C240,72 200,76 160,78" fill="none" stroke="#e0662b" stroke-width="2.2" marker-end="url(#fb)"/>
  <path d="M640,165 C540,180 430,195 300,203 C240,206 200,204 160,202" fill="none" stroke="#e0662b" stroke-width="2.2" marker-end="url(#fb)"/>
  <circle cx="600" cy="120" r="4" fill="#2a6fdb"/><circle cx="640" cy="165" r="4" fill="#2a6fdb"/>
  <text x="380" y="30" text-anchor="middle" class="sm">Gray arrows: velocity field u_t(x), one direction per position and time</text>
  <text x="380" y="50" text-anchor="middle" class="sm">Orange curves: trajectory of one particle following the field (from t = 1 to t = 0)</text>
</svg>
<figcaption>Flow matching learns the gray arrows. To generate, draw a point from the Gaussian on the right and follow the arrows to the left to get a data sample.</figcaption>
</figure>

Compared with DDPM: DDPM learns "how much noise to subtract at each step", and the sampler then converts it into a direction of motion; flow matching learns the direction of motion itself, and the sampler is an ordinary ODE solver.

### 1.3 The core idea: learn a velocity field that flows from noise to data

Since an ODE is what we end up using, **learn the velocity field of this ODE directly**: an arrow at every position and every time, along which a cloud of standard Gaussian noise flows into data. Think of the noise as scattered sand and the data as an arranged pattern; the velocity field tells each grain which way to go.

The path can also be specified by hand, without the diffusion schedule. The simplest choice: take a clean data point $$x_0$$ and a standard Gaussian noise $$\epsilon$$, connect them with a straight line, and walk along it at constant speed:

$$
x_t = (1-t)\,x_0 + t\,\epsilon
$$

As $$t$$ goes from 0 to 1, the position moves from $$x_0$$ to $$\epsilon$$; the total displacement is $$\epsilon - x_0$$, so the velocity per unit time is constantly $$\epsilon - x_0$$. A line has a nice property: the velocity does not change along the trajectory, so one Euler step reaches the end point exactly, instead of drifting more and more as on a curve. Generation goes the other way, from noise at $$t=1$$ back to data at $$t=0$$.

### 1.4 What is clever: regressing only the conditional velocity is enough

What we would like the network to fit is the velocity field itself: the average velocity of all the paths that pass through position $$x$$. But this requires averaging over the unknown data distribution, so it cannot be written down and cannot be used directly as a training target.

The observation of flow matching is: **we do not need it.** At each training step, draw a random pair $$(x_0, \epsilon)$$; the velocity $$\epsilon - x_0$$ of the line connecting this pair is known in closed form, so let the network regress this velocity, which belongs to that one pair only, at $$x_t$$. The same $$x_t$$ is passed through by many pairs, the network cannot fit them all at once and can only output the average, and this average is exactly the velocity field we want (the reason is proved in [Section 4.3](#43-the-conditional-flow-matching-loss)). Training is then just an ordinary MSE regression: no ODE to solve, no likelihood to compute, and no noise schedule table.

The price is that averaging makes the generation trajectories curve again where the lines cross ([Section 5.2](#52-the-conditional-paths-are-straight-but-the-generation-trajectories-are-curved)), and reflow in [Section 5.3](#53-reflow-retraining-with-the-models-own-pairing) straightens them.

### 1.5 The overall pipeline

**Training**, at each step:

1. take a data sample $$x_0$$, draw a standard Gaussian noise $$\epsilon$$ and a time $$t \in [0, 1]$$;
2. take the point on the line, $$x_t = (1-t)x_0 + t\epsilon$$;
3. the network $$v_\theta(x_t, t)$$ predicts the velocity, with an MSE against $$\epsilon - x_0$$.

**Sampling**:

1. draw a point from the standard Gaussian as $$x$$ at $$t = 1$$;
2. integrate from $$t = 1$$ to $$t = 0$$ along $$v_\theta$$ with an ODE solver (Euler, Heun); the number of steps can be small;
3. the point at $$t = 0$$ is the generated sample.

After this chapter you should know: the curved paths and the many entangled choices of diffusion are the motivation, and flow matching simplifies them with straight lines and conditional velocity regression. The following chapters unfold it: [Section 3](#3-generating-data-with-an-ode) explains how to generate data with an ODE, [Section 4](#4-flow-matching) derives why the conditional regression is correct, [Section 5](#5-rectified-flow-straight-paths-and-reflow) covers the straight path and reflow, [Section 6](#6-relation-to-ddpm-and-ddim) maps it exactly to DDPM and DDIM, [Section 7](#7-implementation) and [Section 8](#8-experiments-fashionmnist) are the implementation and experiments, and [Section 9](#9-flow-matching-in-sd3-and-flux) is what SD3 and FLUX do.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$t \in [0, 1]$$ | Continuous time; $$t=0$$ data, $$t=1$$ noise | `t` | `[B]` |
| $$x_0 \sim p_{\text{data}}$$ | Clean data | `x0` | `[B, C, H, W]` |
| $$\epsilon \sim \mathcal{N}(0, I)$$ | Standard Gaussian noise, i.e. the sample at $$t=1$$ | `eps` | `[B, C, H, W]` |
| $$x_t$$ | Intermediate state at time $$t$$ | `x_t` | `[B, C, H, W]` |
| $$a_t,\ s_t$$ | The two coefficients of a general Gaussian path $$x_t = a_t x_0 + s_t \epsilon$$ | `a_t`, `s_t` | `[B, 1, 1, 1]` |
| $$p_t$$ | Marginal distribution of $$x_t$$ (probability path), $$p_0 = p_{\text{data}}$$, $$p_1 = \mathcal{N}(0, I)$$ | none | |
| $$u_t(x \mid x_0, \epsilon)$$ | Conditional velocity: the derivative of a single path $$x_t$$ with respect to $$t$$ | `u` | `[B, C, H, W]` |
| $$u_t(x)$$ | Marginal velocity field: the average of the velocities of all paths through $$x$$ | none (cannot be written down) | |
| $$v_\theta(x_t, t)$$ | Velocity predicted by the network | `model(x_t, t)`, `v` | `[B, C, H, W]` |
| $$\hat v$$ | Shorthand for $$v_\theta(x_t, t)$$: the estimate of the straight-path velocity $$\epsilon - x_0$$ | `v`, `v_hat` | `[B, C, H, W]` |
| $$\hat x_0,\ \hat\epsilon$$ | Estimates of the data and the noise converted from $$\hat v$$ (Eq. 8) | none | `[B, C, H, W]` |
| $$N$$ | Number of sampling steps | `num_steps` | int |

**Do not confuse the two "velocities".** The $$v$$ and $$\hat v$$ in this post both denote the velocity $$\epsilon - x_0$$ on the straight path, the derivative with respect to time $$t$$. The $$v$$ in [Section 10 of the DDPM post](/deep-learning/en/ddpm-from-scratch/#111-three-prediction-targets) is the v-prediction target $$a_t\epsilon - s_t x_0$$ (on the variance-preserving path, the derivative with respect to the "angle" $$\phi$$). They are different quantities with different directions; [Section 6.2](#62-the-prediction-targets-can-be-converted-into-one-another) gives the conversion.

**Comparison with the notation of the original papers.** Different papers use different conventions for the time direction and the variable names; this post unifies them to match the diffusion series and SD3:

| | Data at | Noise at | Straight path | Velocity target |
|---|---|---|---|---|
| This post, SD3 [[3]](#ref-3) | $$t = 0$$, $$x_0$$ | $$t = 1$$, $$\epsilon$$ | $$(1-t)x_0 + t\epsilon$$ | $$\epsilon - x_0$$ |
| Flow matching [[1]](#ref-1) | $$t = 1$$, $$x_1$$ | $$t = 0$$, $$x_0$$ | $$t x_1 + (1-t)x_0$$ (with $$\sigma_{\min}=0$$) | $$x_1 - x_0$$ |
| Rectified flow [[2]](#ref-2) | $$t = 1$$, $$X_1$$ | $$t = 0$$, $$X_0$$ | $$tX_1 + (1-t)X_0$$ | $$X_1 - X_0$$ |

In the original papers $$x_0$$ is the **noise** and $$x_1$$ is the data, exactly the opposite of DDPM; when comparing with the originals, replace $$t$$ with $$1-t$$ and flip the sign of the velocity.

## 3. Generating data with an ODE

### 3.1 Flows and probability paths

Given a velocity field $$u_t(x)$$, solving the ODE $$dx_t/dt = u_t(x_t)$$ from any starting point $$x_1$$ gives a trajectory. Write the map "starting point $$\mapsto$$ position at time $$t$$" as $$\psi_t$$, called the **flow**. If the starting points follow $$p_1 = \mathcal{N}(0, I)$$, then $$\psi_t(x_1)$$ follows some distribution $$p_t$$ that changes continuously with $$t$$, and this family of distributions is called a **probability path**.

The goal of a generative model can be stated as: **find a velocity field whose probability path equals $$p_{\text{data}}$$ at $$t = 0$$.** To sample, draw a point from $$\mathcal{N}(0, I)$$ and integrate with an ODE solver from $$t = 1$$ to $$t = 0$$.

### 3.2 The continuity equation

The relation between a velocity field and the probability path it produces is given by the **continuity equation**:

$$
\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big(p_t(x)\, u_t(x)\big) = 0
\tag{1}
$$

It expresses "conservation of probability mass": the change of density at a place equals the difference between the probability flowing in and flowing out at that point. $$p_t u_t$$ is the flux of probability, and $$\nabla\cdot$$ (the divergence) measures the net outflow. Whenever $$u_t$$ and $$p_t$$ satisfy Eq. (1), we say that **$$u_t$$ generates $$p_t$$**. [Section 4.2](#42-the-marginal-velocity-field-the-conditional-expectation-of-the-conditional-velocity) uses this equation to prove that the marginal velocity field is correct.

### 3.3 Where the difficulty lies

The idea of using an ODE as a generative model is older than flow matching, and is called a Continuous Normalizing Flow (CNF). CNFs are trained with maximum likelihood (see [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-maximum-likelihood-estimation)): to compute $$\log p_0(x)$$, the ODE has to be solved from start to end, and the divergence of the velocity field has to be integrated along the way. Every training sample needs one run of the ODE solver, so training is extremely slow and hard to scale to images.

Flow matching takes a different approach: **specify the probability path $$p_t$$ by hand first, then regress directly the velocity field that generates it**, with no ODE solving at all during training. The difficulty is that the marginal velocity field $$u_t(x)$$ on the path cannot be written down. [Section 4](#4-flow-matching) solves this problem.

## 4. Flow matching

### 4.1 First design a path for each pair of samples

Designing the marginal $$p_t$$ directly is hard, but designing a path for **one specific pair of samples** $$(x_0, \epsilon)$$ is easy, for example [[1]](#ref-1)

$$
x_t = a_t x_0 + s_t \epsilon,\qquad a_0 = 1,\ s_0 = 0,\qquad a_1 = 0,\ s_1 = 1
\tag{2}
$$

At $$t = 0$$ it is the data, and at $$t = 1$$ it is the noise. The velocity of this path (the **conditional path**) is obtained directly by differentiating:

$$
u_t(x_t \mid x_0, \epsilon) = \frac{dx_t}{dt} = \dot a_t\, x_0 + \dot s_t\, \epsilon
\tag{3}
$$

$$\dot a_t$$ and $$\dot s_t$$ denote derivatives with respect to $$t$$. Averaging over all pairs $$(x_0, \epsilon)$$ gives the marginal probability path:

$$
p_t(x) = \mathbb{E}_{x_0, \epsilon}\big[\, p_t(x \mid x_0, \epsilon)\,\big]
$$

This is the same as the forward process of DDPM: given $$x_0$$, $$x_t$$ is a Gaussian; averaging over $$x_0$$ gives the marginal distribution of $$x_t$$. $$p_0 = p_{\text{data}}$$ and $$p_1 = \mathcal{N}(0, I)$$, which meets the requirement of [Section 3](#3-generating-data-with-an-ode).

### 4.2 The marginal velocity field: the conditional expectation of the conditional velocity

The velocity field that generates the marginal path $$p_t$$ is

$$
u_t(x) = \mathbb{E}\big[\, u_t(x_t \mid x_0, \epsilon) \;\big|\; x_t = x \,\big]
= \mathbb{E}\big[\, \dot a_t x_0 + \dot s_t \epsilon \;\big|\; x_t = x \,\big]
\tag{4}
$$

That is: take all the conditional paths that happen to pass through position $$x$$ at time $$t$$, and average their velocities.

**Proof.** The velocity of each conditional path generates its own conditional distribution and satisfies the continuity equation:

$$
\frac{\partial p_t(x \mid z)}{\partial t} + \nabla\cdot\big(p_t(x \mid z)\, u_t(x \mid z)\big) = 0,\qquad z = (x_0, \epsilon)
$$

Take the expectation over $$z$$: the first term on the left becomes $$\partial p_t(x)/\partial t$$; for the second term, by Bayes' rule $$p_t(x \mid z)\,q(z) = p_t(x)\,q(z \mid x_t = x)$$:

$$
\mathbb{E}_z\big[p_t(x \mid z)\, u_t(x \mid z)\big] = p_t(x)\,\mathbb{E}\big[u_t(x \mid z) \mid x_t = x\big] = p_t(x)\, u_t(x)
$$

So $$\partial_t p_t + \nabla\cdot(p_t u_t) = 0$$, and $$u_t$$ generates $$p_t$$. $$\square$$

The 1-D Gaussian example in [Section 7.1](#71-a-minimal-version-a-1-d-gaussian) used exactly Eq. (4): $$x_t$$ and $$\epsilon - x_0$$ are jointly Gaussian, so the conditional expectation has a closed form. For a general data distribution there is no closed form, because we would have to average over all the $$x_0$$ that could pass through $$x$$, and the distribution of $$x_0$$ is exactly what we do not know.

### 4.3 The conditional flow matching loss

The objective we want is to make the network approximate the marginal velocity field (the flow matching loss):

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t,\, x_t \sim p_t}\big\lVert v_\theta(x_t, t) - u_t(x_t)\big\rVert^2
$$

$$u_t(x_t)$$ cannot be computed, so this loss cannot be used directly. The key result of flow matching is: replace the target with the **conditional velocity**, which gives the conditional flow matching (CFM) loss

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t,\, x_0,\, \epsilon}\big\lVert v_\theta(x_t, t) - u_t(x_t \mid x_0, \epsilon)\big\rVert^2
\tag{5}
$$

differs from $$\mathcal{L}_{\text{FM}}$$ **only by a constant independent of $$\theta$$**, so the gradients and the optimal solution are the same [[1]](#ref-1).

**Proof.** Write $$v = v_\theta(x_t, t)$$, $$u_c = u_t(x_t \mid x_0, \epsilon)$$, $$u = u_t(x_t)$$. Expand the square:

$$
\lVert v - u_c\rVert^2 = \lVert v\rVert^2 - 2\langle v, u_c\rangle + \lVert u_c\rVert^2
$$

First fix $$x_t$$ and take the conditional expectation over $$(x_0, \epsilon)$$. $$v$$ depends only on $$x_t$$, so $$\mathbb{E}[\langle v, u_c\rangle \mid x_t] = \langle v, \mathbb{E}[u_c \mid x_t]\rangle = \langle v, u\rangle$$ (Eq. 4). Then

$$
\mathcal{L}_{\text{CFM}} = \mathbb{E}\big[\lVert v\rVert^2 - 2\langle v, u\rangle\big] + \mathbb{E}\lVert u_c\rVert^2
= \mathcal{L}_{\text{FM}} + \underbrace{\mathbb{E}\lVert u_c\rVert^2 - \mathbb{E}\lVert u\rVert^2}_{\text{independent of }\theta}
\qquad\square
$$


This proof uses one fact: when a network $$f(x)$$ is trained with MSE to fit a random target $$y$$, the optimum is the **conditional expectation**:

$$
\arg\min_f\ \mathbb{E}\,\lVert f(x) - y \rVert^2 = \mathbb{E}[\,y \mid x\,]
$$

When one input $$x$$ corresponds to several possible targets, the network learns their average. This is why "one step gives a blurry average image" in [Section 4.1 of the DDIM post](/deep-learning/en/ddim/#41-if-the-noise-prediction-is-perfect-one-step-is-enough), and [Section 5.2](#52-the-conditional-paths-are-straight-but-the-generation-trajectories-are-curved) uses it again.

This is exactly the situation in the proof: regressing many different conditional velocities from the same input $$x_t$$, the network learns their average, which is the marginal velocity field of Eq. (4).

**This constant is not 0.** The same $$x_t$$ can be produced by many different $$(x_0, \epsilon)$$, whose conditional velocities all differ, and the network cannot fit all these targets at once. So the CFM loss **does not go down to 0**; it is normal for the training curve to stay near a fairly high value (the loss curve in [Section 8](#8-experiments-fashionmnist) ends at about 0.25), and you cannot conclude from it that the model is poorly trained.

### 4.4 Common choices of path

How $$a_t, s_t$$ in Eq. (2) are chosen determines which method it is. They are all **Gaussian paths**: given $$x_0$$, $$x_t \sim \mathcal{N}(a_t x_0, s_t^2 I)$$.

| Path | $$a_t$$ | $$s_t$$ | Conditional velocity $$\dot a_t x_0 + \dot s_t \epsilon$$ | Source |
|---|---|---|---|---|
| Straight line (rectified flow) | $$1 - t$$ | $$t$$ | $$\epsilon - x_0$$ | [[2]](#ref-2), SD3 [[3]](#ref-3) |
| The "optimal transport" path of flow matching | $$1 - t$$ | $$\sigma_{\min} + (1-\sigma_{\min})\,t$$ | $$(1-\sigma_{\min})\,\epsilon - x_0$$ | [[1]](#ref-1), $$\sigma_{\min}$$ such as $$10^{-4}$$ |
| Variance preserving (continuous version of DDPM) | $$\sqrt{\bar\alpha(t)}$$ | $$\sqrt{1-\bar\alpha(t)}$$ | Depends on the schedule; the trajectory is an arc | DDPM, DDIM |
| Cosine | $$\cos\frac{\pi t}{2}$$ | $$\sin\frac{\pi t}{2}$$ | $$\frac{\pi}{2}\big(\cos\tfrac{\pi t}{2}\,\epsilon - \sin\tfrac{\pi t}{2}\,x_0\big)$$ | Cosine schedule of improved DDPM |

The $$\sigma_{\min}$$ in the flow matching paper [[1]](#ref-1) keeps a little noise at $$t = 0$$; in practice it is almost always set directly to 0, which is the straight line of the first row. The difference between these paths is only "how much noise is added at what time", and [Section 6](#6-relation-to-ddpm-and-ddim) will show that they can be converted into one another.

> **Pitfalls**
>
> 1. **What the network learns is the marginal velocity, not the conditional velocity.** The training target is $$\epsilon - x_0$$, but at $$x_t$$ the network cannot see $$x_0$$ and $$\epsilon$$, and can only output the average of all possible targets. The trajectory obtained by following this average velocity at generation time is not the same thing as the straight lines used in training ([Section 5.2](#52-the-conditional-paths-are-straight-but-the-generation-trajectories-are-curved)).
> 2. **The CFM loss has a floor it cannot go below.** It equals the variance of the conditional velocity given $$x_t$$. Comparing the absolute values of the loss across different paths or datasets is meaningless.
> 3. **Time is continuous.** In training $$t \sim U(0, 1)$$ (or the logit-normal of [Section 9](#9-flow-matching-in-sd3-and-flux)); integers are not drawn from $$\{1, \dots, T\}$$. The time encoding of the network must accept fractions; this post keeps the sinusoidal encoding of DDPM and multiplies $$t$$ by 1000 before the input, scaling it to 0–1000, the same order of magnitude as integer time steps (the original DDPM paper has $$T = 1000$$; the DDPM post uses $$T = 300$$, with range 0–299).

## 5. Rectified flow: straight paths and reflow

### 5.1 Straight paths

Rectified flow [[2]](#ref-2) takes the simplest path: draw a straight line between $$x_0$$ and $$\epsilon$$ and traverse it at constant speed.

$$
x_t = (1-t)\,x_0 + t\,\epsilon,\qquad u_t(x_t \mid x_0, \epsilon) = \epsilon - x_0
\tag{6}
$$

The loss is simply

$$
\mathcal{L}_{\text{RF}}(\theta) = \mathbb{E}_{t \sim U(0,1),\, x_0,\, \epsilon}\big\lVert v_\theta\big((1-t)x_0 + t\epsilon,\ t\big) - (\epsilon - x_0)\big\rVert^2
\tag{7}
$$

The reason for choosing straight lines is that **a straight line is the trajectory that Euler's method integrates most accurately**. If all the trajectories of the ODE were straight lines, the velocity would be constant along the trajectory and one Euler step would reach the end point exactly.

### 5.2 The conditional paths are straight, but the generation trajectories are curved

In training, $$x_0$$ and $$\epsilon$$ are **paired independently at random**, so different lines cross a lot (panel a below). At a crossing point $$x_t$$, the network sees training targets that "go in several directions" and can only output their average (Eq. 4). The trajectories obtained by following the average velocity do not cross, but they **bend** (panel b below): a point starting from the center of the Gaussian first heads toward the average direction of all the data, and only becomes sure which mode to go to as it approaches the end.

![Trajectories of 2-D rectified flow and reflow](/deep-learning/assets/flow-matching/toy_paths.png)

The data in the figure are 8 Gaussians on a circle of radius 3 (the same as the 2-D experiment in the GAN post), and the network is a 4-layer MLP. (a) is the randomly paired straight lines of training; (b) is the trajectories obtained by solving the ODE with 100 Euler steps from the trained model, where the trajectories of points near the center clearly bend; (c) is the trajectories after reflow in [Section 5.3](#53-reflow-retraining-with-the-models-own-pairing).

The direct consequence of the bent trajectories is that **few-step sampling is inaccurate**. The top row of the figure below is the same model sampled with different step counts:

![2-D experiment: samples with different step counts](/deep-learning/assets/flow-matching/toy_steps.png)

- **1 step**: all the points land near the origin. At $$t = 1$$, $$x_1 = \epsilon$$ is completely unrelated to $$x_0$$, and the velocity the network learns is $$\mathbb{E}[\epsilon - x_0 \mid \epsilon] = \epsilon - \mathbb{E}[x_0]$$, so a full step lands on the mean of the data, $$\mathbb{E}[x_0] = 0$$. This is the same phenomenon as "one step gives the average image" in the DDIM post.
- **2 steps, 4 steps**: the points stop on the lines between the 8 modes and have not separated yet.
- **100 steps**: 96.6% of the points land within 0.5 of some mode, and all 8 modes are covered.

### 5.3 Reflow: retraining with the model's own pairing

Since the bending comes from "crossings caused by random pairing", switch to a pairing that does not cross. The approach of rectified flow is [[2]](#ref-2):

1. Train the first model (called 1-rectified flow);
2. Draw a large number of noise samples $$\epsilon$$ and solve the ODE with them to get the corresponding generated results $$\hat x_0 = \mathrm{ODE}(\epsilon)$$, giving pairs $$(\hat x_0, \epsilon)$$;
3. Retrain a model (2-rectified flow) on **these fixed pairs** with the same loss (7).

This operation is called **reflow** and can be repeated several times (k-rectified flow). It has three properties [[2]](#ref-2):

- **The marginal distributions are unchanged.** The ODE of the model from step 1 carries $$\mathcal{N}(0, I)$$ to the data distribution it learned, so in the new pairs $$\epsilon$$ still follows the standard Gaussian and $$\hat x_0$$ still follows the (model-learned) data distribution; only the pairing has changed.
- **The new straight lines almost do not cross.** The trajectories of an ODE do not cross, and the lines connecting the pairs it produces rarely cross either, so at each $$x_t$$ the training target is almost unique, the average velocity the network learns is the velocity of that line itself, and the trajectories straighten.
- **The transport cost does not increase.** For any convex cost function $$c$$, $$\mathbb{E}\,c(\hat x_0 - \epsilon)$$ does not become larger after reflow. Intuitively, the pairing becomes more "nearby".

In the 2-D experiment, 50,000 pairs $$(\hat x_0, \epsilon)$$ are generated with the 100-step ODE of 1-RF, and then a 2-RF with the same architecture is trained. In panel (c) above the trajectories are almost all straight lines, and the bottom row of the second figure already covers all 8 modes at **1 step**. We quantify it with the "straightness" $$S = \mathbb{E}_t\lVert v_\theta(x_t, t) - (\epsilon - \hat x_0)\rVert^2$$: along the model's own trajectory from $$\epsilon$$ to $$\hat x_0$$, measure the deviation of the velocity at each point from the direction of the line connecting the two ends; 0 means a perfectly straight line.

| | Straightness $$S$$ | 1 step | 2 steps | 4 steps | 8 steps | 100 steps |
|---|---|---|---|---|---|---|
| 1-RF: fraction near a mode | 2.23 | 0% | 17.8% | 78.5% | 90.6% | 96.6% |
| 1-RF: squared error vs. its own 100-step result | | 8.85 | 0.88 | 0.089 | 0.022 | 0 |
| 2-RF: fraction near a mode | 0.0027 | 78.9% | 81.4% | 84.9% | 88.0% | 91.4% |
| 2-RF: squared error vs. its own 100-step result | | 0.050 | 0.025 | 0.011 | 0.0033 | 0 |

Reflow lowers the straightness by about 800 times, and the 1-step error drops from 8.85 to 0.05. The price is that the quality of 2-RF at 100 steps (91.4%) is **lower** than that of 1-RF (96.6%): the second model learns the output of the first model, the first model's error is inherited, and the second training introduces new error. This is why papers and follow-up work usually do only one or two reflows and then distill.

### 5.4 After reflow: one-step generation

The trajectories of 2-RF are already very straight, and distilling "the result of the multi-step ODE" into a one-step model is then much easier. InstaFlow [[6]](#ref-6) did one reflow on Stable Diffusion 1.5 and then distilled, getting a text-to-image model that produces an image in one step. One-step distillation directly on the original SD works poorly, because the trajectories of the original model are bent, the "noise → image" mapping is too complex, and the student network cannot learn it.

Besides reflow, there are other ways to make the pairing more "nearby", for example re-pairing noise and data with optimal transport inside each batch (minibatch OT); the idea is the same and we do not go into it here.

> **Pitfalls**
>
> 1. **The reflow pairs must be fixed.** In the training of step 3, $$(\hat x_0, \epsilon)$$ are drawn together; you cannot pair $$\hat x_0$$ with newly drawn random noise, otherwise you are back to independent pairing and nothing has changed.
> 2. **Generate the pairs with the deterministic ODE.** With a stochastic sampler (such as an SDE that adds noise at each step), there is no definite correspondence between $$\hat x_0$$ and $$\epsilon$$, and the pairing is meaningless.
> 3. **Reflow is not free.** Each round first needs a large number of pairs generated with the ODE (50,000 pairs × 100 steps in the 2-D experiment) and then training from scratch; the quality of multi-step sampling may also drop. Its value lies in few-step and one-step generation.

### 5.5 Worked by hand: one pixel


Take the straight path of SD3, $$x_t = (1-t)x_0 + t\epsilon$$, with clean pixel $$x_0 = 0.6$$ and noise $$\epsilon = -1.2$$ (the same numbers as the numerical example in the Background of the DDPM post):

1. **Build a training sample.** Draw $$t = 0.5$$ at random; the noisy pixel is $$x_{0.5} = 0.5 \times 0.6 + 0.5 \times (-1.2) = -0.3$$.
2. **The training target.** The velocity of this line is $$\epsilon - x_0 = -1.2 - 0.6 = -1.8$$, independent of $$t$$. The network sees only $$x_{0.5} = -0.3$$ and $$t = 0.5$$; suppose it predicts $$\hat v = -1.7$$, and the loss is $$(-1.7 + 1.8)^2 = 0.01$$.
3. **Going back one step (sampling).** From $$t = 0.5$$ to $$t = 0.4$$ with Euler's method: $$x_{0.4} = x_{0.5} + (0.4 - 0.5)\times\hat v = -0.3 + 0.17 = -0.13$$.
4. **One step all the way.** Going directly from $$t = 0.5$$ to $$t = 0$$: $$\hat x_0 = -0.3 + 0.5 \times 1.7 = 0.55$$, not far from the true 0.6. When the path is a straight line and the velocity is estimated accurately, one step reaches the end point.

## 6. Relation to DDPM and DDIM

### 6.1 The same family

The table in [Section 4.4](#44-common-choices-of-path) shows that the forward process of DDPM, $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$, is also a Gaussian path, just with different $$a_t, s_t$$. **Diffusion models and flow matching use the same kind of conditional path, and differ in only three places**:

1. The path coefficients $$a_t, s_t$$ (the noise schedule);
2. What the network predicts ($$\epsilon$$, $$x_0$$ or the velocity);
3. The weight of the loss at different $$t$$.

Below we show that all three can be converted into one another [[5]](#ref-5).

### 6.2 The prediction targets can be converted into one another

On the straight path, $$x_t = (1-t)x_0 + t\epsilon$$ and $$u = \epsilon - x_0$$ are two linear equations in $$(x_0, \epsilon)$$; solving them gives:

$$
\hat x_0 = x_t - t\,\hat v,\qquad \hat\epsilon = x_t + (1-t)\,\hat v
\tag{8}
$$

Check: $$x_t - t(\epsilon - x_0) = (1-t)x_0 + t\epsilon - t\epsilon + tx_0 = x_0$$. So a network that predicts the velocity also gives $$\hat x_0$$ and $$\hat\epsilon$$, and the conversion between $$\hat\epsilon$$ and $$\hat x_0$$ in [Section 11 of the DDPM post](/deep-learning/en/ddpm-from-scratch/#11-what-the-network-should-predict-ε-x-or-v) holds here too (the $$v$$ of v-prediction is another quantity, see below).

**Relation to the v-prediction of the DDPM post.** The variance-preserving (VP) path $$x^{\text{VP}} = a\,x_0 + s\,\epsilon$$ satisfies $$a^2 + s^2 = 1$$ and can be written as $$a = \cos\phi$$, $$s = \sin\phi$$. The v-prediction target $$v^{\text{VP}} = a\epsilon - s x_0 = dx^{\text{VP}}/d\phi$$ is the derivative of the VP path itself with respect to the angle. If we regard the VP path as a function of time through some schedule $$\phi(t)$$, its derivative with respect to time, $$(d\phi/dt)\,v^{\text{VP}}$$, has the same direction as $$v^{\text{VP}}$$ and differs only by a factor; but this is the velocity of the VP path, not the velocity $$\epsilon - x_0$$ of the straight path.

The relation between the two paths is **scaling plus time reparameterization**. Divide $$x^{\text{VP}}$$ by $$a + s$$:

$$
\frac{x^{\text{VP}}}{a+s} = \frac{a}{a+s}\,x_0 + \frac{s}{a+s}\,\epsilon = x_t,\qquad t = \frac{s}{a+s} = \frac{\sin\phi}{\cos\phi + \sin\phi}
$$

That is, the point of the same pair $$(x_0, \epsilon)$$ on the VP path at angle $$\phi$$, shrunk by a factor of $$a + s$$, is exactly the point of the straight path at time $$t$$; conversely, given the time $$t$$ of the straight path, $$a = (1-t)\,c$$ and $$s = t\,c$$ with $$c = 1/\sqrt{(1-t)^2 + t^2}$$. The conversion between the velocities follows from $$\epsilon = a\,v^{\text{VP}} + s\,x^{\text{VP}}$$ and $$x_0 = a\,x^{\text{VP}} - s\,v^{\text{VP}}$$:

$$
u = \epsilon - x_0 = (a + s)\,v^{\text{VP}} + (s - a)\,x^{\text{VP}}
$$

The extra term $$(s-a)\,x^{\text{VP}}$$ depends on the current position and is 0 only when $$a = s$$ ($$\phi = \pi/4$$, $$t = 1/2$$), so in general the two "velocities" point in different directions. To use a v-prediction network as the velocity network of the straight path: at $$(x_t, t)$$ of the straight path compute $$a, s$$, feed $$x^{\text{VP}} = (a+s)\,x_t$$ and the corresponding time into the network to get $$v^{\text{VP}}$$, and then plug into the formula above.

### 6.3 The loss weights can be converted into one another

By Eq. (8), the relation between the prediction errors is

$$
\hat\epsilon - \epsilon = (1-t)(\hat v - u),\qquad \hat x_0 - x_0 = -t\,(\hat v - u)
$$

so

$$
\lVert \hat v - u\rVert^2 = \frac{1}{(1-t)^2}\,\lVert\hat\epsilon - \epsilon\rVert^2 = \frac{1}{t^2}\,\lVert\hat x_0 - x_0\rVert^2
\tag{9}
$$

That is, **the velocity loss of flow matching is equivalent to "the DDPM loss for predicting the noise, multiplied by the weight $$1/(1-t)^2$$"**. This weight grows as $$t \to 1$$ (the high-noise end), which amounts to making the model pay more attention to the high-noise end, whereas the weight of the original DDPM $$\epsilon$$ loss at the high-noise end is on the small side. The SD3 paper [[3]](#ref-3) compared a dozen or so combinations of "path × prediction target × weight" under exactly this unified view ([Section 9](#9-flow-matching-in-sd3-and-flux)).

### 6.4 On a linear path, one Euler step is one DDIM step

One step of DDIM ($$\eta = 0$$) is: estimate $$\hat x_0$$ and $$\hat\epsilon$$ with the network, keep them fixed, switch the time from $$t$$ to an earlier $$t' < t$$ (written $$s$$ in the DDIM post; here it is rewritten as $$t'$$ so as not to be confused with the noise coefficient $$s_t$$), and recombine:

$$
x_{t'}^{\text{DDIM}} = a_{t'}\,\hat x_0 + s_{t'}\,\hat\epsilon
$$

On the straight path $$a_{t'} = 1 - t'$$ and $$s_{t'} = t'$$; one Euler step is $$x_{t'} = x_t + (t' - t)\,\hat v$$. Substituting Eq. (8):

$$
(1-t')\,\hat x_0 + t'\,\hat\epsilon
= (1-t')(x_t - t\hat v) + t'(x_t + (1-t)\hat v)
= x_t + (t' - t)\,\hat v
$$

**The two are exactly the same.** The reason is direct: one DDIM step is "walk to $$t'$$ along the conditional path determined by the current $$\hat x_0$$ and $$\hat\epsilon$$"; the conditional path of the straight path is a straight line, and walking along a straight line equals multiplying the current velocity by the step size. The code in [Section 8](#8-experiments-fashionmnist) verifies this numerically on a trained network (the maximum error is of order $$10^{-7}$$, i.e. float error).

So on a model like SD3, the "Euler sampler" and the "DDIM sampler" are the same thing; the conclusion of [Section 4.2 of the DDIM post](/deep-learning/en/ddim/#42-deterministic-ddim-is-eulers-method-for-an-ode), "DDIM is Euler in the $$(\bar x, \lambda)$$ coordinates", becomes "Euler directly in the $$(x, t)$$ coordinates" on the straight path.

### 6.5 Comparison table

| | DDPM / DDIM (the previous two posts of this series) | Flow matching / rectified flow |
|---|---|---|
| Time | Discrete $$t \in \{1, \dots, T\}$$ | Continuous $$t \in [0, 1]$$ |
| Path | $$\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$ (arc) | $$(1-t)x_0 + t\epsilon$$ (straight line) |
| Network predicts | Noise $$\epsilon$$ | Velocity $$\epsilon - x_0$$ |
| Loss | $$\lVert\hat\epsilon - \epsilon\rVert^2$$ | $$\lVert\hat v - u\rVert^2 = \lVert\hat\epsilon-\epsilon\rVert^2/(1-t)^2$$ |
| Is the start ($$t = T$$ or $$t = 1$$) pure noise | No ($$\bar\alpha_T > 0$$, residual signal) | Yes ($$a_1 = 0$$) |
| Sampling | DDPM (SDE) or DDIM (ODE) | ODE: Euler, Heun, etc. |
| Few-step sampling | DDIM about 20–50 steps | Euler about 20–50 steps; 1–4 steps after reflow or distillation |

The row "is the start pure noise" is worth noting: in the DDPM post, with $$T = 300$$, $$\sqrt{\bar\alpha_T} \approx 0.22$$, the last step still has residual signal, and the start of training and sampling are inconsistent; the straight path at $$t = 1$$ has $$a_1 = 0$$, which is strictly pure noise, so this problem does not arise.

## 7. Implementation

### 7.1 A minimal version: a 1-D Gaussian


When the data is the 1-D Gaussian $$\mathcal{N}(2, 0.5^2)$$, the marginal velocity field ([Section 4.2](#42-the-marginal-velocity-field-the-conditional-expectation-of-the-conditional-velocity)) can be written exactly. Below we use it directly to carry a standard Gaussian into the data distribution, without training any network:

```python
import torch

mu, sigma = 2.0, 0.5                     # data distribution p_data = N(2, 0.5²)

def u(x, t):
    """Marginal velocity u_t(x) = E[ε − x0 | x_t = x], x_t = (1−t) x0 + t ε.
    Can be computed exactly for a 1-D Gaussian."""
    var = (1 - t) ** 2 * sigma ** 2 + t ** 2          # Var(x_t)
    cov = t - (1 - t) * sigma ** 2                    # Cov(ε − x0, x_t)
    return -mu + cov / var * (x - (1 - t) * mu)

x = torch.randn(100_000)                 # t = 1: standard Gaussian noise
N = 50
for i in range(N):                       # Euler's method, from t = 1 to t = 0
    t = 1 - i / N
    x = x + (-1 / N) * u(x, t)           # x_{t−Δt} = x_t − Δt · u_t(x_t)
print(x.mean(), x.std())                 # about 2.00, 0.48: noise became the data
```

The standard deviation is 0.48 rather than 0.5; the shortfall is the discretization error of Euler's method: with $$N = 200$$ it becomes 0.496. In real problems $$u_t$$ cannot be written down and has to be fitted by a neural network $$v_\theta$$, which is flow matching.


### 7.2 Training

Write Eq. (7) directly as code. The network keeps the class-conditional Tiny U-Net of the DDPM post (see [the neural network basics post, Section 11.2](/deep-learning/en/nn-basics/#112-u-net)), with only the time input changed from integer steps to fractions in $$[0, 1]$$:

```python
import torch
import torch.nn.functional as F

# The sinusoidal time encoding is designed for integer steps 0..T-1,
# so t ∈ [0,1] is first scaled to the same order of magnitude
TIME_SCALE = 1000.0


# Class-conditional U-Net from Section 9 of the DDPM post
class FlowUNet(ClassConditionedTinyUNet):
    """v_θ(x_t, t, y): t is continuous time in [0,1]; outputs a velocity shaped like x_t."""
    def forward(self, x_t, t, labels=None):
        return super().forward(x_t, t * TIME_SCALE, labels)


def fm_loss(model, x0, labels, p_drop=0.1):
    """Conditional flow matching loss (straight path), Eq. (7). x0: [B,C,H,W], in [-1,1]."""
    B = x0.shape[0]
    eps = torch.randn_like(x0)                         # ε ~ N(0, I)
    t = torch.rand(B, device=x0.device)                # t ~ U(0, 1), one per image
    tt = t.view(B, 1, 1, 1)                            # [B] -> [B,1,1,1] for broadcasting
    x_t = (1 - tt) * x0 + tt * eps                     # x_t = (1−t) x0 + t ε, Eq. (6)
    u = eps - x0                                       # target velocity u = ε − x0
    drop = torch.rand(B, device=x0.device) < p_drop    # CFG: drop the class for 10% of samples
    labels = torch.where(drop, torch.full_like(labels, model.null_class_id), labels)
    return F.mse_loss(model(x_t, t, labels), u)        # ‖v_θ(x_t, t, y) − u‖²
```

Compared with the DDPM training loop, there are only three changes: time is continuous; $$x_t$$ uses straight-line interpolation with no noise schedule table (see [Section 4 of the DDPM post](/deep-learning/en/ddpm-from-scratch/#4-noise-schedule)); and the target changes from `noise` to `eps - x0`.

The time $$t$$ can also be sampled non-uniformly. SD3 uses a logit-normal distribution ([Section 9.1](#91-logit-normal-time-sampling)), and the code differs by only one line:

```python
def sample_t(B, mode="uniform", m=0.0, s=1.0):
    if mode == "uniform":
        return torch.rand(B)                           # t ~ U(0, 1)
    if mode == "logit_normal":
        return torch.sigmoid(m + s * torch.randn(B))   # t = sigmoid(n), n ~ N(m, s²)
    raise ValueError(mode)
```

### 7.3 Sampling: Euler, Heun and CFG

Generation is solving the ODE $$dx/dt = v_\theta(x, t)$$ from $$t = 1$$ to $$t = 0$$. Split $$[0, 1]$$ into $$N$$ segments, with time points $$1 = t_0 > t_1 > \dots > t_N = 0$$ and step size $$\Delta = t_{i+1} - t_i < 0$$:

- **Euler (first order)**: $$x_{t_{i+1}} = x_{t_i} + \Delta\, v_\theta(x_{t_i}, t_i)$$. One network call per step.
- **Heun (second order)**: first predict a point with Euler, $$\tilde x = x_{t_i} + \Delta\, v_\theta(x_{t_i}, t_i)$$, then take a step with the average of the velocities at the start and the predicted point: $$x_{t_{i+1}} = x_{t_i} + \tfrac{\Delta}{2}\big(v_\theta(x_{t_i}, t_i) + v_\theta(\tilde x, t_{i+1})\big)$$. Two network calls per step, and the error falls with the square of the step size. The last step to $$t = 0$$ usually falls back to Euler, because the network is not very reliable near $$t = 0$$.

Classifier-free guidance acts directly on the velocity:

$$
\tilde v = v_\theta(x, t, \varnothing) + w\,\big(v_\theta(x, t, y) - v_\theta(x, t, \varnothing)\big)
$$

By Eq. (8), $$\hat\epsilon$$ is an affine function of $$\hat v$$, and the two branches share the same $$x_t$$, so doing CFG on the velocity and doing CFG on the noise are equivalent; the meaning of $$w$$ is the same as in [Section 10.2 of the DDPM post](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg).

```python
@torch.no_grad()
def velocity(model, x, t, labels, w):
    """Velocity after CFG: v = v_uncond + w (v_cond − v_uncond).
    The two branches are concatenated into one 2B batch and computed in a single pass."""
    B = x.shape[0]
    tb = torch.full((B,), float(t), device=x.device)
    null = torch.full_like(labels, model.null_class_id)
    v = model(torch.cat([x, x]), torch.cat([tb, tb]), torch.cat([labels, null]))
    v_c, v_u = v.chunk(2)
    return v_u + w * (v_c - v_u)


@torch.no_grad()
def sample(model, eps, labels, num_steps, w=3.0, solver="euler"):
    """Integrate from t=1 (x = ε) to t=0. eps: [B,C,H,W], labels: [B]."""
    x = eps.clone()
    ts = torch.linspace(1.0, 0.0, num_steps + 1)       # t_0 = 1 > t_1 > ... > t_N = 0
    for i in range(num_steps):
        t, t_next = ts[i], ts[i + 1]
        dt = t_next - t                                # Δ < 0
        v = velocity(model, x, t, labels, w)
        if solver == "euler" or t_next == 0:           # last Heun step falls back to Euler
            x = x + dt * v                             # Euler: x ← x + Δ·v
        else:
            x_pred = x + dt * v                        # Heun: predict first
            v_next = velocity(model, x_pred, t_next, labels, w)
            x = x + dt * 0.5 * (v + v_next)            # then use the average velocity
    return x                                           # roughly in [-1, 1]
```

### 7.4 The complete training and sampling pipeline

| Step | Training (each batch) | Sampling |
|---|---|---|
| 2 | Take data $$x_0$$, draw $$\epsilon \sim \mathcal{N}(0, I)$$ and $$t \sim U(0,1)$$ | Draw $$x \sim \mathcal{N}(0, I)$$, $$t = 1$$ |
| 3 | $$x_t = (1-t)x_0 + t\epsilon$$ | Choose time points $$1 = t_0 > \dots > t_N = 0$$ |
| 4 | Replace the class with the null class with probability 0.1 | At each step compute the conditional and unconditional velocities and apply CFG |
| 5 | Loss $$\lVert v_\theta(x_t, t, y) - (\epsilon - x_0)\rVert^2$$ | Euler: $$x \leftarrow x + (t_{i+1} - t_i)\,\tilde v$$ |
| 6 | Backpropagate, update $$\theta$$, update the EMA | Walk to $$t = 0$$ and output $$x$$ |

> **Pitfalls**
>
> 1. **Time direction and signs.** In this post $$t = 1$$ is noise, $$t$$ decreases during sampling, the step size $$\Delta$$ is negative, and the update is $$x + \Delta\cdot v$$. When writing code following the original flow matching paper ($$t = 1$$ is data), the velocity target is $$x_{\text{data}} - x_{\text{noise}}$$ and $$t$$ increases during sampling. Mixing the two conventions gives velocities pointing in exactly opposite directions; the model can be trained, but the samples are noise. Confirm the convention before loading someone else's weights.
> 2. **The target is $$\epsilon - x_0$$, not $$\epsilon$$.** This is the spot most easily missed when modifying DDPM code.
> 3. **$$t$$ must be broadcast to the shape of the image.** `t` is `[B]`, and before interpolating it needs `view(B, 1, 1, 1)`; writing `(1 - t) * x0` directly raises an error, or silently broadcasts wrongly when B happens to equal some dimension.
> 4. **The scale of the time encoding.** The frequencies of the sinusoidal encoding are designed for integers from 0 up to a few hundred; feeding $$t$$ in $$[0, 1]$$ directly leaves most frequencies almost unchanged, and the network can hardly tell different times apart. Multiply by 1000 (or change the frequency range of the encoding) before feeding.
> 5. **Numerical issues at the end points.** Recovering $$\hat x_0$$ from $$\hat v$$ with Eq. (8) involves no division, so it does not amplify errors at the high-noise end as in DDPM; but if your own conversion contains $$1/t$$ or $$1/(1-t)$$ (for example recovering the velocity from $$\hat\epsilon$$), clip $$t$$ near the end points, e.g. to $$[10^{-5}, 1 - 10^{-5}]$$.
> 6. **In CFG the two branches share the same $$t$$ and $$x$$.** When concatenating the conditional and unconditional branches into one 2B batch, the time and the input must both be duplicated, with half of the labels being the real class and half the null class.

### 7.5 Code checks

The checks below need no trained model, and let you quickly confirm that the formulas are written correctly after changing the code:

```python
import torch

x0, eps = torch.randn(4, 1, 28, 28), torch.randn(4, 1, 28, 28)
t = torch.rand(4).view(4, 1, 1, 1)
x_t = (1 - t) * x0 + t * eps
u = eps - x0

# 1. End points: t=0 is data, t=1 is noise
assert torch.allclose((1 - 0) * x0 + 0 * eps, x0) and torch.allclose(0 * x0 + 1 * eps, eps)

# 2. The velocity matches the numerical derivative of x_t with respect to t
h = 1e-3
x_th = (1 - (t + h)) * x0 + (t + h) * eps
assert torch.allclose((x_th - x_t) / h, u, atol=1e-3)

# 3. Eq. (8): x0 and ε are recovered exactly from the true velocity
assert torch.allclose(x_t - t * u, x0, atol=1e-5)
assert torch.allclose(x_t + (1 - t) * u, eps, atol=1e-5)

# 4. With a perfect velocity, one Euler step from t=1 to t=0 recovers x0 (straight path)
assert torch.allclose(eps + (0 - 1) * u, x0, atol=1e-5)

# 5. Eq. (9): converting between velocity error and noise error
dv = torch.randn_like(u)
eps_hat = x_t + (1 - t) * (u + dv)
assert torch.allclose(eps_hat - eps, (1 - t) * dv, atol=1e-5)

# 6. Section 6.4: for any velocity, one Euler step equals one DDIM step
v_hat, t_prev = torch.randn_like(u), 0.3
t1 = torch.full_like(t, 0.8); x1 = (1 - t1) * x0 + t1 * eps
euler = x1 + (t_prev - t1) * v_hat
ddim = (1 - t_prev) * (x1 - t1 * v_hat) + t_prev * (x1 + (1 - t1) * v_hat)
assert torch.allclose(euler, ddim, atol=1e-5)

# 7. Section 6.2: converting the straight-path velocity to the v-prediction target
c = 1 / torch.sqrt((1 - t) ** 2 + t ** 2)
a, s = (1 - t) * c, t * c                              # matching VP coefficients, a² + s² = 1
x_vp, v_vp = a * x0 + s * eps, a * eps - s * x0
assert torch.allclose(x_vp, (a + s) * x_t, atol=1e-5)
assert torch.allclose(u, (a + s) * v_vp + (s - a) * x_vp, atol=1e-4)
print("all checks passed")
```

## 8. Experiments: FashionMNIST

The network is the same as in the DDPM post (class-conditional Tiny U-Net, `base_channels = 48`, 460K parameters), trained with the loss of [Section 7.2](#72-training) for 2500 steps (batch 128, Adam, peak learning rate $$10^{-3}$$, EMA 0.999), about 19 minutes on a 4-core CPU. The training setup differs from the experiment in [Section 7.3 of the DDPM post](/deep-learning/en/ddpm-from-scratch/#73-results) (there it was AdamW, no EMA, 4000 steps), so the comparisons with the DDPM model below are only qualitative. All the sampling below uses the EMA weights (see [the neural network basics post, Section 6.3](/deep-learning/en/nn-basics/#63-ema-a-moving-average-of-the-parameters)) and CFG $$w = 3$$.

![Flow matching training loss](/deep-learning/assets/flow-matching/fmnist_curve.png)

The loss drops below 0.3 in the first 500 steps, then slowly decreases to about 0.25 and barely moves. As said in [Section 4.3](#43-the-conditional-flow-matching-loss), this is the floor set by the variance of the conditional velocity, and does not mean the model has stopped improving.

### 8.1 Step count

One class per row (trouser, sneaker, bag, ankle boot, dress, pullover); the same row starts from the same $$\epsilon$$ and only the number of Euler steps changes:

![FashionMNIST: different numbers of Euler steps](/deep-learning/assets/flow-matching/fmnist_steps.png)

- **1 step**: one step from $$t = 1$$ to $$t = 0$$ gives $$\hat x_0 = \epsilon - \hat v$$, which is the network's average guess of $$x_0$$ on pure noise: the outline and class are right but blurry, the same phenomenon as the 1 step of the 2-D experiment and the 1 step of the DDIM post.
- **2 steps** already show a concrete shape, **5 steps** basically take shape, and **after 10 steps** it is hard to tell from 50 steps. The images in the same row have the same shape, which shows they are approximations of the same ODE trajectory at different precisions.
- This model has not been through reflow, and its few-step behavior is similar to the DDPM model sampled with DDIM in the DDIM post (the training setups on the two sides differ, so only a qualitative comparison is possible), consistent with the conclusion of [Section 6.4](#64-on-a-linear-path-one-euler-step-is-one-ddim-step): on a linear path Euler is DDIM.

On this trained network, take $$t = 0.7$$ and $$t' = 0.4$$, and compare one Euler step with "first convert to $$\hat x_0, \hat\epsilon$$ by Eq. (8), then take one DDIM step"; the maximum difference between the two is $$3.6 \times 10^{-7}$$, i.e. float32 rounding error.

### 8.2 The order of the sampler

With 64 different $$\epsilon$$, using the result of 200-step Heun as the reference, compare the error of Euler and Heun at the same number of network calls:

![Convergence of Euler and Heun](/deep-learning/assets/flow-matching/fmnist_solvers.png)

- With very few network calls (3, 5), Heun can take only 2 or 3 steps, is about the same as Euler, and has no advantage.
- From 10 calls up, Heun is clearly more accurate: at about 20 calls, the error of Euler is $$1.7 \times 10^{-3}$$ and that of Heun is $$5.0 \times 10^{-4}$$, about 3.4 times smaller.
- The slope of Euler on log-log axes is about $$-2$$ (from 10 to 50 calls, the squared error drops from $$5.3 \times 10^{-3}$$ to $$3.0 \times 10^{-4}$$), the same as [Section 7.2 of the DDIM post](/deep-learning/en/ddim/#72-convergence-speed), the signature of a first-order method. The slope of Heun is steeper, but less than the theoretical $$-4$$, because the reference itself is only a 200-step approximate solution, and CFG makes the velocity field less smooth.

In real large models both are common: SD3 uses Euler by default, and EDM-style samplers use Heun. The more curved the trajectory, the bigger the advantage of higher-order methods; the straighter the trajectory (for example after reflow), the more Euler suffices.

## 9. Flow matching in SD3 and FLUX

SD3 [[3]](#ref-3) systematically compared many combinations of "path × prediction target × time sampling" on the same network architecture (the unified view of [Section 6](#6-relation-to-ddpm-and-ddim)), and finally chose rectified flow with logit-normal time sampling. Below are its main changes on top of [Section 7](#7-implementation).

### 9.1 Logit-normal time sampling

With uniform sampling of $$t$$, every time gets the same amount of training. But the task is relatively easy when $$t$$ is near 0 or 1: near 0, $$x_t \approx x_0$$, the image is already determined, and only a little noise is left to remove; near 1, $$x_t \approx \epsilon$$, the input has almost no image information, the optimal velocity is just $$\epsilon - \mathbb{E}[x_0]$$, and there is little for the network to learn. What decides the image structure is the middle range. SD3 lets $$t$$ follow a logit-normal distribution:

$$
t = \operatorname{sigmoid}(n),\quad n \sim \mathcal{N}(m, s^2),\qquad
\pi(t) = \frac{1}{s\sqrt{2\pi}}\,\frac{1}{t(1-t)}\exp\!\Big(-\frac{(\operatorname{logit}(t) - m)^2}{2s^2}\Big)
$$

With $$m = 0, s = 1$$ the density is highest near $$t = 0.5$$ and tends to 0 at both ends. In the ablation experiments of the paper, this setting (written rf/lognorm(0.00, 1.00)) performed best overall across different numbers of sampling steps. The code is the `logit_normal` branch of `sample_t` in [Section 7.2](#72-training).

By Eq. (9), non-uniform sampling of $$t$$ is equivalent to multiplying the loss by a weight that varies with $$t$$, so it is the same kind of adjustment as "different prediction targets correspond to different weights" in [Section 6.3](#63-the-loss-weights-can-be-converted-into-one-another).

### 9.2 Resolution-dependent time shift

For the same $$t$$, there is "not enough noise" for a high-resolution image: the larger the image, the more correlated adjacent pixels are, independent noise of the same strength is more easily averaged out, and the coarse structure is still visible at larger $$t$$. SD3 pushes the time toward the high-noise end [[3]](#ref-3):

$$
t' = \frac{\alpha\, t}{1 + (\alpha - 1)\, t},\qquad \alpha = \sqrt{\frac{m}{n}}
$$

Here $$n$$ is the number of pixels at the base resolution and $$m$$ is the number of pixels at the target resolution. At $$\alpha = 1$$ nothing changes; at $$\alpha > 1$$, $$t' \ge t$$, there is more noise at every time, and the two end points $$t' = 0, 1$$ stay fixed. SD3 uses $$\alpha = 3$$ at 1024×1024 and applies this shift in both training and sampling.

```python
def shift_t(t, alpha=3.0):
    """t' = α t / (1 + (α−1) t). α > 1 pushes the time toward the high-noise end."""
    return alpha * t / (1 + (alpha - 1) * t)

ts = shift_t(torch.linspace(1.0, 0.0, num_steps + 1))  # sampling time points are shifted too
```

FLUX uses the same function, written $$t' = e^{\mu}/(e^{\mu} + (1/t - 1))$$, i.e. $$\alpha = e^{\mu}$$, and lets $$\mu$$ grow linearly with the number of image tokens: the higher the resolution, the larger the shift.

### 9.3 Other points

- **Backbone.** SD3 and FLUX both replace the U-Net with a Transformer (MM-DiT, see [the DiT post, Section 8](/deep-learning/en/dit/#8-further-developments) and [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)), where text tokens and image tokens interact in the same attention. Flow matching decides only the training objective and the sampling method, and is independent of the network architecture; the Tiny U-Net of this post can be replaced by any network that takes $$x_t, t$$ and outputs a velocity of the same shape.
- **Latent space.** As in [LDM](/deep-learning/en/latent-diffusion/), $$x_0$$ is the latent of an autoencoder (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-autoencoder)), not pixels. The latent of SD3 has 16 channels (SD 1.5 has 4).
- **Sampling steps.** SD3 uses 28 Euler steps by default; on a linear path this is 28 DDIM steps ([Section 6.4](#64-on-a-linear-path-one-euler-step-is-one-ddim-step)).
- **Guidance distillation.** FLUX.1-dev distills the CFG $$w$$ into the network as an input (like the time $$t$$), so only one network call per step is needed instead of two; FLUX.1-schnell is distilled further to 1–4 steps.

## 10. Summary

Diffusion models and flow matching both specify a family of Gaussian paths $$x_t = a_t x_0 + s_t\epsilon$$ between the data and the noise, and then train a network to approximate the quantity needed for "walking back along the path". The differences between the various approaches can be attributed to the following items:

| | DDPM / DDIM | Flow matching (straight path, rectified flow) | After reflow |
|---|---|---|---|
| Path | Variance preserving, arc | $$(1-t)x_0 + t\epsilon$$, straight line | Same, but the pairing is given by the ODE |
| Network predicts | $$\epsilon$$ (or $$x_0$$, v-prediction) | Velocity $$\epsilon - x_0$$ | Velocity |
| Relation of the loss to the $$\epsilon$$ loss | It is the $$\epsilon$$ loss | $$\epsilon$$ loss times $$1/(1-t)^2$$ (Eq. 9) | Same |
| Sampling | DDPM (stochastic) or DDIM (ODE) | Euler / Heun solve the ODE; one Euler step is one DDIM step | Euler, 1–4 steps suffice |
| Generation trajectory | Curved | Still curved (the marginal velocity is an average) | Almost straight |
| Few-step behavior | 20–50 steps | 20–50 steps (in the 2-D experiment 1 step lands on the mean) | 1 step already covers all modes; multi-step quality drops slightly |

Three main threads:

1. **Why training is feasible.** The marginal velocity field equals the conditional expectation of the conditional velocity (Eq. 4), so MSE regression on the conditional velocity (Eq. 5) has the same gradient as regression on the marginal velocity; the price is a loss with a floor it cannot go below.
2. **Relation to diffusion models.** The prediction targets are converted into one another through Eq. (8), and the loss weights through Eq. (9); the velocity of the straight path and the v-prediction target point in different directions, but the two paths differ only by a scaling and a time reparameterization ([Section 6.2](#62-the-prediction-targets-can-be-converted-into-one-another)).
3. **Few-step generation comes from straightening the trajectories.** Straight conditional paths do not by themselves guarantee straight generation trajectories; reflow switches to a non-crossing pairing to straighten the trajectories, and distillation on top is what gives one-step generation. SD3 / FLUX add logit-normal time sampling and a resolution-dependent time shift on this framework.

## 11. Self-check

1. How does the time direction of this post differ from the original flow matching paper? What has to change when writing code following the original paper?
2. Why does regressing on the conditional velocity $$\epsilon - x_0$$ learn the marginal velocity field $$u_t(x)$$?
3. The CFM loss stops decreasing at around 0.25 at the end of training; does that mean the model is poorly trained?
4. The conditional paths are all straight lines; why are the generation trajectories of a trained rectified flow curved?
5. Why do all the points land near the origin when 1-RF is sampled with 1 Euler step?
6. What are the three steps of reflow? Why must the pairs be generated with the deterministic ODE and why can the noise not be redrawn during training?
7. The network predicts the velocity $$\hat v$$; how do we get $$\hat x_0$$ and $$\hat\epsilon$$?
8. Is the straight-path velocity $$\epsilon - x_0$$ the same quantity as the v-prediction target $$a_t\epsilon - s_t x_0$$ of the DDPM post? How do you convert between them?
9. Why is one Euler step on the straight path one DDIM step?
10. Writing the velocity loss of flow matching as an $$\epsilon$$ loss, what is the weight? Which end does it emphasize?
11. Why does SD3 sample $$t$$ with a logit-normal distribution? Why is the time shifted toward the high-noise end for high resolution?
12. What problem arises if the time $$t \in [0, 1]$$ is fed directly into the sinusoidal time encoding of DDPM?

<details markdown="1">
<summary>Answers</summary>

1. In this post $$t = 0$$ is data and $$t = 1$$ is noise, and the original paper is the opposite. When following the original paper, the velocity target is $$x_{\text{data}} - x_{\text{noise}}$$ (differing from this post by a minus sign), $$t$$ increases from 0 to 1 during sampling, and the time has to be replaced by $$1 - t$$.
2. At $$x_t$$ the network cannot see $$x_0$$ and $$\epsilon$$, and the optimum of MSE is the conditional expectation of the target, $$\mathbb{E}[\epsilon - x_0 \mid x_t]$$, which is exactly the marginal velocity field (Eq. 4). The CFM loss and the FM loss differ only by a constant independent of $$\theta$$, so the gradients are the same.
3. No. The same $$x_t$$ corresponds to many different conditional velocities, and the network can only output their average; the remaining variance is the floor of the loss, and the absolute value of the loss does not directly reflect generation quality.
4. In training $$x_0$$ and $$\epsilon$$ are paired at random and the lines cross a lot; at a crossing point the network learns the average of several directions. The trajectories obtained by following the average velocity do not cross but bend: they first head toward the data mean and only split toward the individual modes near the end.
5. At $$t = 1$$, $$x_1 = \epsilon$$ is independent of $$x_0$$ and the optimal velocity is $$\epsilon - \mathbb{E}[x_0]$$; one full step gives $$\epsilon - (\epsilon - \mathbb{E}[x_0]) = \mathbb{E}[x_0]$$, and the mean of the 8 Gaussians is the origin.
6. Train 1-RF; draw noise $$\epsilon$$ and get $$\hat x_0$$ with the ODE of 1-RF; train 2-RF with the same loss on the fixed pairs $$(\hat x_0, \epsilon)$$. A stochastic sampler gives no definite correspondence between $$\hat x_0$$ and $$\epsilon$$; redrawing the noise during training goes back to independent pairing, and the lines cross as before.
7. From $$x_t = (1-t)x_0 + t\epsilon$$ and $$\hat v = \hat\epsilon - \hat x_0$$ we solve $$\hat x_0 = x_t - t\hat v$$ and $$\hat\epsilon = x_t + (1-t)\hat v$$ (Eq. 8).
8. No, and in general the directions differ as well. Dividing a point of the VP path by $$a + s$$ gives the point of the straight path at $$t = s/(a+s)$$; the velocities satisfy $$\epsilon - x_0 = (a+s)\,v^{\text{VP}} + (s-a)\,x^{\text{VP}}$$, and the extra term depends on the current position and is 0 only when $$a = s$$.
9. One DDIM step keeps $$\hat x_0$$ and $$\hat\epsilon$$ fixed and walks to $$t'$$ along the conditional path they determine; on the straight path this conditional path is a straight line, and walking along it is the current velocity times the step size. Substituting Eq. (8) verifies directly that the two are equal.
10. $$\lVert\hat v - u\rVert^2 = \lVert\hat\epsilon - \epsilon\rVert^2/(1-t)^2$$; the weight $$1/(1-t)^2$$ grows as $$t \to 1$$, emphasizing the high-noise end.
11. When $$t$$ is near 0 or 1 the task is easy and there is little to learn; what decides the image structure is the middle range, and logit-normal concentrates the training there. Adjacent pixels of a high-resolution image are strongly correlated, so the same noise is more easily averaged out and the coarse structure is still visible at larger $$t$$; hence $$t' = \alpha t/(1 + (\alpha-1)t)$$ pushes it toward the high-noise end.
12. The frequencies of the sinusoidal encoding are designed for integers from 0 to a few hundred; with input in $$[0, 1]$$ most frequency components barely change, and the network can hardly tell different times apart; multiply by 1000 or change the frequency range of the encoding first.

</details>

## 12. Key takeaways

- **Flow matching learns a velocity field.** Generation starts from a standard Gaussian and solves the ODE $$dx/dt = v_\theta(x, t)$$, integrating from $$t = 1$$ to $$t = 0$$.
- **Why it can be trained.** The marginal velocity field cannot be written down, but it equals the conditional expectation of the conditional velocity (Eq. 4); MSE regression on the conditional velocity (Eq. 5) has exactly the same gradient as direct regression on the marginal velocity field.
- **Rectified flow uses straight paths.** $$x_t = (1-t)x_0 + t\epsilon$$ with target $$\epsilon - x_0$$, and the code is even shorter than DDPM's; $$t = 1$$ is strictly pure noise.
- **The generation trajectories are still curved.** Randomly paired straight lines cross, and at the crossings the network learns the average velocity; 1-step sampling lands on the data mean. Reflow retrains with the model's own pairing and straightens the trajectories, giving few-step generation, at the cost of a possible slight drop in multi-step quality.
- **The same thing as diffusion models, written differently.** Both are Gaussian paths; predicting $$\epsilon$$, $$x_0$$ or the velocity can be converted into one another (Eq. 8); the velocity loss is a weighted noise loss (Eq. 9); on a straight path one Euler step is one DDIM step.
- **The actual recipe of SD3 / FLUX.** Rectified flow + logit-normal time sampling + resolution-shifted time + Transformer backbone + Euler sampling.
- **Pitfalls.** The time direction and the sign of the velocity must agree with the convention of the weights; the target is $$\epsilon - x_0$$ rather than $$\epsilon$$; the straight-path velocity is not the $$v$$ of v-prediction; the CFM loss cannot reach 0; the reflow pairs must be fixed.
