---
date: 2026-11-04 21:50:00 -0800
updated: 2026-12-07 16:30:00 -0800
tags: [Math]
keywords: >-
  probability, Bayes rule, conditional expectation, Monte Carlo, Gaussian distribution, reparameterization, change of variables, Jacobian, entropy, cross entropy, KL divergence, maximum likelihood, Jensen inequality, ELBO, score function, Langevin dynamics, Tweedie formula, ODE, Euler method, trace, SVD, low rank.
summary: >-
  The math behind the VAE, GAN, diffusion, flow matching and Transformer posts, collected in one place: probability and Bayes' rule, expectation and variance, Monte Carlo, Gaussians, change of variables, KL divergence, maximum likelihood, the ELBO, score functions, ODE solvers and low-rank factorization. Every result comes with a runnable numerical check and a pointer to the posts that use it.
layout: note
lang: en
title: "Math foundations for deep learning"
description: "The math behind the generative-model posts: probability, expectation, Gaussians, change of variables, KL divergence, maximum likelihood, ELBO, score functions, Tweedie's formula, ODE solvers and linear algebra, each with a numerical check."
---

# Math foundations for deep learning

This post collects the mathematical tools that the other posts use again and again. Each section first explains what a tool is and what problem it solves, then gives the definition, the results and the derivations, and finally checks them numerically with a few lines of PyTorch. Important equations are numbered, so the text and other posts can link to them directly. The basics of neural networks themselves (activation functions, loss functions, optimizers, convolution, normalization and so on) are in [the neural network basics post](/deep-learning/en/nn-basics/).

## References

The probability and information theory parts of this post mainly follow Chapter 3 of the textbook by Goodfellow et al. [1] and Chapters 1 and 2 of Bishop [2]. The matrix formulas follow [3], score functions and Langevin sampling follow [4][5], and Tweedie's formula follows [6]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] An introduction to probability and information theory**: Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 3: Probability and Information Theory. MIT Press, 2016. [deeplearningbook.org](https://www.deeplearningbook.org/contents/prob.html). Random variables, expectation, common distributions, entropy and KL divergence. Short, and a good first read.
- <a id="ref-2"></a>**[2] Gaussians and Bayesian inference**: Bishop. *Pattern Recognition and Machine Learning*, Chapter 1–2. Springer, 2006. The most complete reference for the conditional and marginal distributions of a Gaussian and for completing the square.
- <a id="ref-3"></a>**[3] Matrix formulas at a glance**: Petersen, Pedersen. *The Matrix Cookbook*. 2012. [math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf). Formulas for the trace, the determinant, expectations of quadratic forms, the Gaussian KL and more can all be looked up here.
- <a id="ref-4"></a>**[4] Score functions and Langevin sampling**: Song. *Generative Modeling by Estimating Gradients of the Data Distribution*. Blog post, 2021. [yang-song.net/blog/2021/score](https://yang-song.net/blog/2021/score/). Goes from the score to score-based diffusion models, with intuitive figures.
- <a id="ref-5"></a>**[5] The original score matching paper**: Hyvärinen. *Estimation of Non-Normalized Statistical Models by Score Matching*. JMLR, 2005. Explains why the score can be learned without knowing the normalizing constant.
- <a id="ref-6"></a>**[6] Tweedie's formula**: Efron. *Tweedie's Formula and Selection Bias*. JASA, 2011. The source of the statement in [Section 10.4](#104-tweedies-formula-predicting-the-noise-is-equivalent-to-estimating-the-score) that "predicting the noise is equivalent to estimating the score".
- <a id="ref-7"></a>**[7] An intuitive explanation of KL divergence**: Count Bayesie. *Kullback-Leibler Divergence Explained*. 2017. [countbayesie.com](https://www.countbayesie.com/blog/2017/5/9/kullback-leibler-divergence-explained). Uses a concrete example to explain "how much information is lost when q approximates p".
- <a id="ref-8"></a>**[8] KL between two Gaussians**: *KL divergence between two univariate Gaussians*. Cross Validated. [stats.stackexchange.com/questions/7440](https://stats.stackexchange.com/questions/7440/kl-divergence-between-two-univariate-gaussians). The one-dimensional derivation in [Section 7.4](#74-kl-between-two-gaussians) follows the answer there.

## 0. Roadmap

| Section | Content | Key points | Used mainly in |
|---|---|---|---|
| [1. Background](#1-background) | The kinds of math generative models need | Four problems map to four groups of tools | The whole post |
| [3. Probability basics](#3-probability-basics) | Probability density, joint / marginal / conditional distributions, Bayes' rule, likelihood, Markov chains | In models with a latent variable, the difficulty always comes from the marginalization integral | the derivation in [the VAE post, Section 4.1](/deep-learning/en/generative-models-1-vae/#41-deriving-the-vae-and-the-evidence-lower-bound-elbo); the posterior in [the diffusion principles post, Section 4.3](/deep-learning/en/diffusion-study/#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0) |
| [4. Expectation and variance](#4-expectation-variance-and-covariance) | Linearity, when variances add, conditional expectation, Monte Carlo | The optimum of MSE is the conditional expectation | Every loss function is an expectation; [the flow matching post, Section 4.2](/deep-learning/en/flow-matching/#42-the-marginal-velocity-field-the-conditional-expectation-of-the-conditional-velocity) |
| [5. The Gaussian distribution](#5-the-gaussian-distribution) | Reparameterization, adding independent Gaussians, completing the square, the high-dimensional shell | Still Gaussian after linear maps, sums and products | the forward noising in [the DDPM post, Section 5](/deep-learning/en/ddpm-from-scratch/#5-forward-noising-the-forward-process); the posterior in [the diffusion principles post, Section 4.3](/deep-learning/en/diffusion-study/#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0) |
| [6. Change of variables](#6-change-of-variables-and-the-jacobian) | The Jacobian determinant | Divide the density by the factor by which the volume is stretched | Normalizing flows; the continuity equation in [the flow matching post, Section 3.2](/deep-learning/en/flow-matching/#32-the-continuity-equation) |
| [7. Information theory](#7-information-theory-entropy-cross-entropy-and-kl-divergence) | Entropy, cross-entropy, KL, forward vs. reverse KL, JS divergence | KL is nonnegative and asymmetric; forward KL covers modes, reverse KL locks onto one | the KL term in [the VAE post, Section 4.2](/deep-learning/en/generative-models-1-vae/#42-computing-the-vae-loss); the JS divergence in [the GAN post, Section 3.4](/deep-learning/en/generative-models-2-gan/#34-the-global-optimum-the-generators-objective-is-the-js-divergence); DMD in [the real-time video diffusion post](/deep-learning/fast-video-diffusion/) |
| [8. Maximum likelihood](#8-maximum-likelihood-estimation) | How MLE relates to KL, MSE and cross-entropy | The common losses are all negative log-likelihoods | Almost every training objective |
| [9. Jensen and the ELBO](#9-jensens-inequality-and-the-elbo) | Lower bound for latent-variable models | Log-likelihood = ELBO + KL | [the VAE post, Section 4.1](/deep-learning/en/generative-models-1-vae/#41-deriving-the-vae-and-the-evidence-lower-bound-elbo); [the diffusion principles post, Section 4.2](/deep-learning/en/diffusion-study/#42-the-evidence-lower-bound-elbo) |
| [10. The score function](#10-the-score-function) | Score, Langevin sampling, Tweedie's formula | Predicting the noise is equivalent to estimating the score | The score view of diffusion models, DMD |
| [11. Numerical ODE solvers](#11-odes-and-numerical-solvers) | Euler, Heun, SDEs | The error difference between first- and second-order methods | the samplers in [the DDIM post, Section 4.2](/deep-learning/en/ddim/#42-deterministic-ddim-is-eulers-method-for-an-ode) and [the flow matching post, Section 7.3](/deep-learning/en/flow-matching/#73-sampling-euler-heun-and-cfg) |
| [12. Linear algebra](#12-linear-algebra) | Dot product and cosine, trace, expectation of a quadratic form, SVD and low rank, and finally the code checks for the whole post | Cyclic permutation of the trace; the best low-rank approximation | attention in [the Transformer post](/deep-learning/en/transformer-study/); [the ViT and CLIP post, Section 4.4](/deep-learning/en/vit-clip/#44-the-symmetric-contrastive-loss-and-the-learnable-temperature); [the LoRA post, Section 3.3](/deep-learning/lora/#33-低秩假设) |
| [13](#13-summary)–[15](#15-key-takeaways) | Summary, self-check, key takeaways | | |

### Prerequisites

- **Calculus**: derivatives, integrals, the chain rule, integration by parts.
- **Linear algebra**: matrix multiplication, transpose, inverse, determinant.
- **PyTorch tensor operations**: all numerical checks in this post are written in PyTorch. The neural network material itself (loss functions, backpropagation, optimizers, convolution, normalization) is in [the neural network basics post](/deep-learning/en/nn-basics/).

## 1. Background

### 1.1 The kinds of math generative models need

A generative model starts with only a pile of samples $$x_1, \dots, x_n$$ drawn from an unknown data distribution $$p_{\text{data}}(x)$$. The model learns a distribution $$p_\theta(x)$$ that is close to $$p_{\text{data}}$$, and then samples new data from $$p_\theta$$. That sentence contains four questions, which correspond to the four groups of tools in this post:

1. **How to describe a distribution, and how to infer unknown quantities from observations**: probability, Bayes' rule, expectation, Gaussians and change of variables (Sections 3–6).
2. **How to measure how far apart two distributions are**: entropy, KL divergence and JS divergence (Section 7).
3. **How to turn "close" into a loss we can optimize**: maximum likelihood, Jensen's inequality and the ELBO (Sections 8 and 9).
4. **How to sample once training is done**: the score function, Langevin sampling and numerical ODE solvers (Sections 10 and 11).

Linear algebra (Section 12) runs through all of these, mainly for tensor shapes, the trace and low-rank factorization.

<figure>
<svg viewBox="0 0 760 170" width="100%" role="img" aria-label="The four problems of generative modeling and the math tools for each" style="max-width:760px;font-size:13px">
  <defs><marker id="mf-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="10" y="40" width="160" height="90" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="90" y="68" text-anchor="middle">Describe distributions</text>
  <text x="90" y="92" text-anchor="middle" font-size="11">Probability, Bayes, E[·]</text>
  <text x="90" y="110" text-anchor="middle" font-size="11">Gaussians, Jacobian</text>
  <rect x="200" y="40" width="160" height="90" rx="10" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="280" y="68" text-anchor="middle">Measure the gap</text>
  <text x="280" y="92" text-anchor="middle" font-size="11">Entropy, KL, JS</text>
  <text x="280" y="110" text-anchor="middle" font-size="11">KL(p_data ‖ p_θ)</text>
  <rect x="390" y="40" width="160" height="90" rx="10" fill="#fff4ec" stroke="#e0662b"/>
  <text x="470" y="68" text-anchor="middle">Training objective</text>
  <text x="470" y="92" text-anchor="middle" font-size="11">MLE, MSE, CE</text>
  <text x="470" y="110" text-anchor="middle" font-size="11">Jensen, ELBO</text>
  <rect x="580" y="40" width="170" height="90" rx="10" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="665" y="68" text-anchor="middle">Sampling</text>
  <text x="665" y="92" text-anchor="middle" font-size="11">score, Langevin</text>
  <text x="665" y="110" text-anchor="middle" font-size="11">ODEs: Euler, Heun</text>
  <line x1="170" y1="85" x2="198" y2="85" stroke="#475467" marker-end="url(#mf-ar)"/>
  <line x1="360" y1="85" x2="388" y2="85" stroke="#475467" marker-end="url(#mf-ar)"/>
  <line x1="550" y1="85" x2="578" y2="85" stroke="#475467" marker-end="url(#mf-ar)"/>
  <text x="380" y="22" text-anchor="middle">Samples x₁, …, xₙ ~ p_data  →  learn p_θ ≈ p_data  →  sample from p_θ</text>
  <text x="380" y="158" text-anchor="middle" font-size="11">Linear algebra (shapes, trace, quadratic forms, SVD) runs through all four steps</text>
</svg>
<figcaption>The four problems of generative modeling and the tools in this post that address them. From left to right: Sections 3–6, Section 7, Sections 8–9, Sections 10–11.</figcaption>
</figure>

This post is a reference, so you do not need to read it from start to finish: when a tool is unfamiliar, find the matching section in the roadmap in [Section 0](#0-roadmap) and look it up as needed; the notation is in [Section 2](#2-notation). The four problems above correspond to Sections 3–6, Section 7, Sections 8–9 and Sections 10–11, and the remaining sections follow that order.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$x, z$$ | A random variable or its value; $$z$$ usually denotes a latent. Boldface is omitted; vectors and scalars are told apart from context | `x`, `z` | Scalar, or `[N]`, `[N, d]` ($$N$$ samples) |
| $$d$$ | Vector dimension | `d` | Scalar |
| $$p(x)$$, $$p(x \mid y)$$ | Probability density (continuous) or probability mass (discrete); conditional distribution | `dist.log_prob(x)` gives $$\log p(x)$$ | Same as `x` without the last dimension |
| $$\mathbb{E}_{x \sim p}[f(x)]$$ | Expectation of $$f(x)$$ when $$x$$ follows $$p$$; abbreviated to $$\mathbb{E}[f(x)]$$ when there is no ambiguity | Sample mean `f(x).mean()` | Scalar |
| $$\mathcal{N}(\mu, \sigma^2)$$, $$\mathcal{N}(\mu, \Sigma)$$ | One-dimensional and multivariate Gaussian; the second parameter is the variance / covariance | `D.Normal(mu, sigma)` (**the second parameter is the standard deviation**), `D.MultivariateNormal(mu, Sigma)` | `mu`: `[d]`, `Sigma`: `[d, d]` |
| $$\epsilon$$ | Standard Gaussian noise, $$\epsilon \sim \mathcal{N}(0, I)$$ | `torch.randn(...)` | Same as `x` |
| $$\mathrm{KL}(p \Vert q)$$, $$\mathrm{JS}(p \Vert q)$$ | KL divergence, JS divergence | `D.kl_divergence(p, q)` | Scalar |
| $$s(x) = \nabla_x \log p(x)$$ | Score function | `score` | Same as `x` |
| $$a_t, \sigma_t$$ | Signal coefficient and noise standard deviation in the noising $$x_t = a_t x_0 + \sigma_t\epsilon$$; in DDPM, $$a_t = \sqrt{\bar\alpha_t}$$ and $$\sigma_t = \sqrt{1 - \bar\alpha_t}$$ | `a`, `s` | Scalar |
| $$h$$ | Step size of a numerical ODE solver | `h` | Scalar |
| $$\operatorname{tr}(A)$$, $$\lvert A \rvert$$ | Trace and determinant of a matrix | `torch.trace(A)`, `torch.linalg.det(A)` | Scalar |
| $$s_i$$ | The $$i$$-th singular value of a matrix (appears only in Section 12.4 and has nothing to do with the score $$s(x)$$) | `S[i]` | Scalar |

`D` is shorthand for `torch.distributions`. In the text, "Eq. (n)" refers to the n-th numbered equation in this post; click it to jump there.

## 3. Probability basics

The goal of a generative model is to learn the probability distribution of the data and sample from it. This section introduces the basic tools for describing a probability distribution: how to describe one random variable (3.1), how several variables relate to each other (3.2), how to infer one variable when another is known (3.3), two concepts that are often confused, "probability" and "likelihood" (3.4), and the Markov chains used in diffusion models (3.5).

### 3.1 Probability mass, probability density and the cumulative distribution

The value of a random variable is uncertain, so we need a function that describes how likely each value is. Discrete and continuous variables use different functions.

A **discrete random variable** is described by the **probability mass function** (PMF), which directly gives the probability of taking a value:

$$
p(x) = P(X = x), \qquad \sum_x p(x) = 1.
$$

A **continuous random variable** is described by the **probability density function** (PDF). The density itself is not a probability; the probability of falling in an interval is the integral of the density over that interval:

<span id="eq-1"></span>

$$
P(a \le X \le b) = \int_a^b p(x)\,dx, \qquad p(x) \ge 0, \qquad \int_{-\infty}^{\infty} p(x)\,dx = 1. \tag{1}
$$

Two easily confused consequences follow:

- The probability that a continuous variable takes **one exact value** is 0 (the interval has length 0, so the integral is 0), but the **density** $$p(x)$$ at that point is generally not 0.
- A density can be larger than 1. For example, the density of $$\mathcal{N}(0, 0.1^2)$$ at 0 is about 3.99. All that is required is that the area under the whole curve is 1.

The **cumulative distribution function** (CDF) gives the probability that the variable does not exceed a value. It is the integral of the density starting from negative infinity; conversely, differentiating the CDF gives the density:

$$
F(x) = P(X \le x) = \int_{-\infty}^{x} p(u)\,du, \qquad F'(x) = p(x).
$$

### 3.2 Joint, marginal and conditional distributions

A model usually has more than one random variable. A VAE, for example, has an image $$x$$ and a latent $$z$$ (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)). Describing several variables takes three kinds of distributions.

The **joint distribution** $$p(x, z)$$ of two variables describes how likely they are to take certain values at the same time. The other two kinds of distribution can be derived from it.

**Marginal distribution**: when we care about only one of the variables, we integrate out the other (sum, in the discrete case). This step is called **marginalization**:

<span id="eq-2"></span>

$$
p(x) = \int p(x, z)\,dz. \tag{2}
$$

**Conditional distribution**: the distribution of one variable once the value of another is fixed:

$$
p(z \mid x) = \frac{p(x, z)}{p(x)}.
$$

Writing the definition of the conditional distribution the other way around gives the **product rule**, and its extension to several variables is the **chain rule**:

<span id="eq-3"></span>

$$
p(x, z) = p(x \mid z)\,p(z), \qquad p(x_1, \dots, x_n) = p(x_1)\prod_{i=2}^{n} p(x_i \mid x_1, \dots, x_{i-1}). \tag{3}
$$

The chain rule is the basis of autoregressive models (PixelRNN, GPT): the probability of an image or a sentence is the product, over elements, of each element's probability conditioned on "the part generated so far".

**Independence** means that knowing $$x$$ gives no information about $$z$$. Mathematically, the joint distribution equals the product of the marginals, which is equivalent to the conditional distribution equaling the marginal:

$$
p(x, z) = p(x)\,p(z) \quad\Longleftrightarrow\quad p(z \mid x) = p(z).
$$

The core difficulty of latent-variable models (VAEs, diffusion models) comes from marginalization. The model defines a prior $$p(z)$$ and a generative process $$p(x \mid z)$$, but the probability of the data,

$$
p(x) = \int p(x \mid z)\,p(z)\,dz
$$

cannot be integrated when $$z$$ is high-dimensional. The ELBO in [Section 9](#9-jensens-inequality-and-the-elbo) is designed to get around this integral.

### 3.3 Bayes' rule

Bayes' rule answers the question "what does the distribution of $$z$$ become after we observe $$x$$?" It follows directly from the product rule $$p(x, z) = p(x \mid z)\,p(z) = p(z \mid x)\,p(x)$$:

<span id="eq-4"></span>

$$
\underbrace{p(z \mid x)}_{\text{posterior}} = \frac{\overbrace{p(x \mid z)}^{\text{likelihood}}\;\overbrace{p(z)}^{\text{prior}}}{\underbrace{p(x)}_{\text{evidence}}}. \tag{4}
$$

The formula still holds if we add one more condition $$c$$ to every distribution:

$$
p(z \mid x, c) = \frac{p(x \mid z, c)\,p(z \mid c)}{p(x \mid c)}.
$$

The posterior $$q(x_{t-1} \mid x_t, x_0)$$ in diffusion models is computed with this conditional version ($$c = x_0$$); see [the diffusion principles post, Section 4.3](/deep-learning/en/diffusion-study/#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0).

### 3.4 Probability versus likelihood

"Probability" and "likelihood" refer to the same expression $$p(x \mid \theta)$$. The difference is which quantity we treat as the variable:

- Fix the parameter $$\theta$$ and view it as a function of $$x$$: this is the **probability** (density), and it integrates to 1 over $$x$$.
- Fix the observed data $$x$$ and view it as a function of $$\theta$$: this is the **likelihood**, written $$L(\theta) = p(x \mid \theta)$$. Its integral over $$\theta$$ is generally not 1, so it is not a probability distribution over $$\theta$$.

"Maximum likelihood estimation" uses the second reading and looks for the $$\theta$$ that maximizes $$L(\theta)$$, that is, "which parameter best explains the data we have seen"; see [Section 8](#8-maximum-likelihood-estimation).

### 3.5 Markov chains

A sequence of random variables ordered in time is called a **Markov chain** if each step depends only on the previous step and not on earlier history. Each conditional distribution in the chain rule ([Eq. (3)](#eq-3)) then has just one condition, and the joint distribution simplifies greatly:

$$
q(x_{0:T}) = q(x_0)\prod_{t=1}^{T} q(x_t \mid x_{t-1}).
$$

The forward noising process of DDPM is a Markov chain; see [the DDPM post, Section 5](/deep-learning/en/ddpm-from-scratch/#5-forward-noising-the-forward-process).

## 4. Expectation, variance and covariance

The loss we minimize when training a neural network is almost always the **average** of some quantity under the data distribution, that is, an expectation. This section introduces the definitions and rules for expectation and variance (4.1, 4.2), and two results that matter especially for generative models: the conditional expectation is the optimum of MSE (4.3), and an expectation can be estimated by a sample average (4.4).

### 4.1 Expectation

The expectation is the probability-weighted average of a random variable:

$$
\mathbb{E}[X] = \int x\,p(x)\,dx \quad(\text{continuous}),\qquad \mathbb{E}[X] = \sum_i x_i\,p(x_i) \quad(\text{discrete}).
$$

To take the expectation of a function $$f(X)$$, we do not need the distribution of $$f(X)$$ first; we can weight directly by the distribution of $$X$$:

$$
\mathbb{E}[f(X)] = \int f(x)\,p(x)\,dx.
$$

**Expectation is linear.** This holds for any $$X, Y$$, with no independence needed:

<span id="eq-5"></span>

$$
\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c. \tag{5}
$$

A special case is the expectation of the constant 1, which equals 1 for any distribution:

$$
\mathbb{E}[1] = \int p(x)\,dx = 1.
$$

In derivations we often pull terms that do not depend on $$x$$ out of the expectation, and these two facts are what justify it.

**The expectation of a product** splits only under independence:

$$
X, Y \text{ independent} \quad\Longrightarrow\quad \mathbb{E}[XY] = \mathbb{E}[X]\,\mathbb{E}[Y].
$$

### 4.2 Variance and covariance

The variance measures how far a random variable deviates from its mean, and is defined as the expectation of the squared deviation. It also has a commonly used equivalent form:

<span id="eq-6"></span>

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big] = \mathbb{E}[X^2] - \mathbb{E}[X]^2. \tag{6}
$$

Derivation of the second equality: let $$m = \mathbb{E}[X]$$ (a constant), expand the square, and use the linearity of expectation ([Eq. (5)](#eq-5)):

$$
\mathbb{E}[X^2 - 2mX + m^2] = \mathbb{E}[X^2] - 2m\,\mathbb{E}[X] + m^2 = \mathbb{E}[X^2] - m^2.
$$

The variance has two commonly used properties. First, scaling and shifting:

$$
\operatorname{Var}(aX + b) = a^2\,\operatorname{Var}(X).
$$

Second, the variance of a sum of two variables:

<span id="eq-7"></span>

$$
\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y), \tag{7}
$$

where the covariance measures how much two variables vary together:

$$
\operatorname{Cov}(X, Y) = \mathbb{E}\big[(X - \mathbb{E}X)(Y - \mathbb{E}Y)\big].
$$

So **variances can be added directly only if the two variables are uncorrelated** (independent variables are always uncorrelated). The fact that "two noising steps merge into one" in DDPM works precisely because the noise at each step is independent.

For a multidimensional variable $$x \in \mathbb{R}^d$$, the variance generalizes to the **covariance matrix**. Its diagonal holds the variance of each dimension, and its off-diagonal entries hold the pairwise covariances:

$$
\operatorname{Cov}(x) = \mathbb{E}\big[(x - \mu)(x - \mu)^\top\big] \in \mathbb{R}^{d \times d}, \qquad \mu = \mathbb{E}[x].
$$

After a linear transformation of $$x$$, the mean and covariance change as follows:

<span id="eq-8"></span>

$$
\mathbb{E}[Ax + b] = A\mu + b, \qquad \operatorname{Cov}(Ax + b) = A\,\operatorname{Cov}(x)\,A^\top. \tag{8}
$$

```python
import torch
x = torch.randn(2_000_000)
y = 0.5 * x + 0.8 * torch.randn(2_000_000)          # y is correlated with x
cov = torch.cov(torch.stack([x, y]))[0, 1]
print((x + y).var(), x.var() + y.var() + 2 * cov)   # equal, about 2.89
print(x.var() + y.var())                            # about 1.89: wrong without cov
```

### 4.3 Conditional expectation

The conditional expectation is "the average value of $$X$$ given $$Y = y$$". Its result changes with $$y$$, so it is a function of $$y$$:

$$
\mathbb{E}[X \mid Y = y] = \int x\,p(x \mid y)\,dx.
$$

Two properties are used repeatedly later.

**(1) The law of total expectation** (tower property): averaging first within each condition and then over the conditions equals averaging directly:

$$
\mathbb{E}\big[\mathbb{E}[X \mid Y]\big] = \mathbb{E}[X].
$$

**(2) The conditional expectation is the best prediction in the MSE sense.** Predict $$X$$ with an arbitrary function $$g(Y)$$ of $$Y$$. The mean squared error then decomposes into two terms:

<span id="eq-9"></span>

$$
\mathbb{E}\big[(X - g(Y))^2\big] = \mathbb{E}\big[(X - \mathbb{E}[X \mid Y])^2\big] + \mathbb{E}\big[(\mathbb{E}[X \mid Y] - g(Y))^2\big]. \tag{9}
$$

To derive it, write $$X - g$$ as $$(X - \mathbb{E}[X \mid Y]) + (\mathbb{E}[X \mid Y] - g)$$ and expand the square; the cross term has expectation 0 given $$Y$$. The first term does not depend on $$g$$, and the second term is 0 when $$g = \mathbb{E}[X \mid Y]$$, so the optimal prediction is

$$
g^*(Y) = \mathbb{E}[X \mid Y].
$$

This property explains why diffusion models are trained with MSE. The network $$\epsilon_\theta(x_t, t)$$ is fit to the noise $$\epsilon$$ with MSE, and the optimum is $$\mathbb{E}[\epsilon \mid x_t]$$, "the best guess of the noise after seeing $$x_t$$". So what the model learns is an **average**, which produces blurry outputs where there is uncertainty. [Section 10.4](#104-tweedies-formula-predicting-the-noise-is-equivalent-to-estimating-the-score) connects this to the score.

```python
# The "Working it by hand" example below:
# x0 is ±1 with equal probability, xt = x0 + 0.5·noise.
# E[x0 | xt] = tanh(xt / 0.25)
N = 2_000_000
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1
xt = x0 + 0.5 * torch.randn(N)
print(((x0 - torch.tanh(xt / 0.25)) ** 2).mean())   # 0.068: the conditional expectation
print(((x0 - xt.clamp(-1, 1)) ** 2).mean())         # 0.125: another plausible prediction
```

#### Working it by hand: guessing the original value from a noisy observation

The following small worked example ties Bayes' rule and conditional expectation together. $$x_0$$ takes the value $$-1$$ or $$+1$$ with equal probability, and what we can observe is the noisy value $$x_t = x_0 + 0.5\,\epsilon$$, $$\epsilon \sim \mathcal{N}(0, 1)$$. Suppose we observe $$x_t = 0.5$$. What should $$x_0$$ be?

We use Bayes' rule ([Eq. (4)](#eq-4)). Both values have prior $$1/2$$. The likelihood is a Gaussian density $$\propto \exp\big(-(x_t - x_0)^2 / (2 \times 0.25)\big)$$, and the normalizing constant is the same in both cases, so it cancels in the ratio:

- $$x_0 = +1$$: $$\exp(-0.5^2 / 0.5) = e^{-0.5} \approx 0.6065$$;
- $$x_0 = -1$$: $$\exp(-1.5^2 / 0.5) = e^{-4.5} \approx 0.0111$$.

Therefore

$$
P(x_0 = +1 \mid x_t = 0.5) = \frac{0.6065}{0.6065 + 0.0111} \approx 0.982, \qquad \mathbb{E}[x_0 \mid x_t = 0.5] = 0.982 - 0.018 = 0.964.
$$

In general, $$\mathbb{E}[x_0 \mid x_t] = \tanh(x_t / 0.25)$$, and substituting $$x_t = 0.5$$ gives $$\tanh 2 \approx 0.964$$. This posterior mean is the best prediction of $$x_0$$ in the MSE sense shown above, which is exactly the quantity a diffusion model's denoising network learns. Tweedie's formula in [Section 10.4](#104-tweedies-formula-predicting-the-noise-is-equivalent-to-estimating-the-score) shows that it can be computed from the score of the noised distribution.

#### A minimal runnable example

We verify the result above by sampling. We generate many $$(x_0, x_t)$$ pairs and keep only the samples whose $$x_t$$ falls near 0.5. The average of their $$x_0$$ is the conditional expectation $$\mathbb{E}[x_0 \mid x_t = 0.5]$$.

```python
import math
import torch

N = 4_000_000
x0 = torch.randint(0, 2, (N,)).float() * 2 - 1     # +1 or -1 with equal probability
xt = x0 + 0.5 * torch.randn(N)
near = (xt - 0.5).abs() < 0.02                      # keep only samples with xt ≈ 0.5
print(x0[near].mean(), math.tanh(2.0))              # both are about 0.964
```

### 4.4 Monte Carlo estimation

An expectation is an integral, and in high dimensions it cannot be computed exactly. The idea of the Monte Carlo method is to draw a number of points from the distribution and replace the integral with the sample average:

<span id="eq-10"></span>

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{n}\sum_{i=1}^{n} f(x_i), \qquad x_i \sim p. \tag{10}
$$

This estimate is unbiased, and the standard deviation of its error shrinks as $$1/\sqrt{n}$$, independent of the dimension.

During training, the average loss of each mini-batch is a Monte Carlo estimate of "the expected loss over the whole dataset". A diffusion model draws just one random time step $$t$$ and one noise sample $$\epsilon$$ per example, which is the same idea.

```python
for n in [100, 10_000, 1_000_000]:
    print(n, (torch.randn(n) ** 2).mean())   # E[x²] = 1: 0.88, 1.0007, 0.999
```

## 5. The Gaussian distribution

The Gaussian (normal) distribution is the most commonly used distribution in generative models: the noise added by diffusion models, the latent prior of a VAE, and the starting point of flow matching (see [the flow matching post, Section 4](/deep-learning/en/flow-matching/#4-flow-matching)) are all standard Gaussians. It is so convenient because of a very clean set of properties: it stays Gaussian after a linear transformation, the sum of independent Gaussians is Gaussian, and the product of Gaussians is Gaussian. This section covers the definition (5.1), the mean and variance (5.2), reparameterization (5.3), two composition properties (5.4, 5.5), and a counterintuitive feature of high-dimensional Gaussians (5.6).

### 5.1 Definition

A one-dimensional Gaussian $$x \sim \mathcal{N}(\mu, \sigma^2)$$ is determined by its mean $$\mu$$ and variance $$\sigma^2$$, and its density is a bell-shaped curve centered at $$\mu$$:

<span id="eq-11"></span>

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\Big(-\frac{(x - \mu)^2}{2\sigma^2}\Big). \tag{11}
$$

A $$d$$-dimensional Gaussian $$x \sim \mathcal{N}(\mu, \Sigma)$$ is determined by a mean vector $$\mu \in \mathbb{R}^d$$ and a symmetric positive definite covariance matrix $$\Sigma \in \mathbb{R}^{d \times d}$$:

<span id="eq-12"></span>

$$
p(x) = \frac{1}{(2\pi)^{d/2}\lvert\Sigma\rvert^{1/2}} \exp\!\Big(-\frac12 (x - \mu)^\top \Sigma^{-1} (x - \mu)\Big). \tag{12}
$$

When $$\Sigma = \sigma^2 I$$, the dimensions are independent with the same variance, written $$\mathcal{N}(\mu, \sigma^2 I)$$. The noise in diffusion models is always of this kind.

What we use most later is the log density. When $$\Sigma = \sigma^2 I$$, it is a quadratic function of $$x$$:

<span id="eq-13"></span>

$$
\log p(x) = -\frac{1}{2\sigma^2}\lVert x - \mu \rVert^2 - \frac{d}{2}\log(2\pi\sigma^2). \tag{13}
$$

The first term is the mean squared error. This is where "Gaussian likelihood ⇔ MSE loss" comes from ([Section 8](#8-maximum-likelihood-estimation)).

### 5.2 Mean and variance of the standard Gaussian

This section verifies that $$\mathcal{N}(0, 1)$$ has mean 0 and variance 1, and then derives the mean and variance of a general Gaussian from this.

Write the density of $$x \sim \mathcal{N}(0, 1)$$ as

$$
\varphi(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}.
$$

The derivation uses the Gaussian integral, which guarantees that $$\int \varphi = 1$$:

$$
\int_{-\infty}^{\infty} e^{-x^2/2}\,dx = \sqrt{2\pi}.
$$

**The mean is 0.** $$x\,\varphi(x)$$ is an odd function ($$f(-x) = -f(x)$$), so its integral over a symmetric interval is 0. We can also find the antiderivative directly. Since

$$
\frac{d}{dx}\big(-e^{-x^2/2}\big) = x\,e^{-x^2/2},
$$

we have

$$
\mathbb{E}[x] = \frac{1}{\sqrt{2\pi}}\Big[-e^{-x^2/2}\Big]_{-\infty}^{\infty} = 0.
$$

**The variance is 1.** Use integration by parts with $$u = x$$ and $$dv = x\,e^{-x^2/2}dx$$, so that $$v = -e^{-x^2/2}$$:

$$
\int_{-\infty}^{\infty} x^2 e^{-x^2/2}\,dx = \Big[-x\,e^{-x^2/2}\Big]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx = 0 + \sqrt{2\pi}.
$$

The boundary term is 0 because $$e^{-x^2/2}$$ goes to 0 much faster than $$x$$ grows. Therefore

$$
\operatorname{Var}(x) = \mathbb{E}[x^2] - \mathbb{E}[x]^2 = \frac{\sqrt{2\pi}}{\sqrt{2\pi}} - 0 = 1.
$$

**The general case needs no further integration.** If $$\epsilon \sim \mathcal{N}(0, 1)$$ and $$x = \mu + \sigma\epsilon$$, then by [Eq. (5)](#eq-5) and the scaling property in [Section 4.2](#42-variance-and-covariance),

$$
\mathbb{E}[x] = \mu, \qquad \operatorname{Var}(x) = \sigma^2.
$$

The change-of-variables formula in [Section 6](#6-change-of-variables-and-the-jacobian) can further verify that the density of $$x$$ is exactly $$\mathcal{N}(\mu, \sigma^2)$$.

The multidimensional case is similar. The components of $$\epsilon \sim \mathcal{N}(0, I)$$ are independent with variance 1, so $$\mathbb{E}[\epsilon\epsilon^\top] = I$$. Take any matrix $$L$$ with $$LL^\top = \Sigma$$ (for example the Cholesky factor) and let $$x = \mu + L\epsilon$$. By [Eq. (8)](#eq-8):

$$
\mathbb{E}[x] = \mu, \qquad \operatorname{Cov}(x) = L\,I\,L^\top = \Sigma.
$$

### 5.3 Reparameterization

Using the result above in reverse gives **reparameterization**: sampling from $$\mathcal{N}(\mu, \sigma^2 I)$$ is equivalent to first drawing standard Gaussian noise and then scaling and shifting it:

<span id="eq-14"></span>

$$
x \sim \mathcal{N}(\mu, \sigma^2 I) \quad\Longleftrightarrow\quad x = \mu + \sigma\,\epsilon,\quad \epsilon \sim \mathcal{N}(0, I). \tag{14}
$$

Its significance is this: the step "sample from a distribution that depends on parameters" is itself not differentiable, but after the rewrite it becomes "apply a differentiable transformation to a fixed noise sample", so gradients can flow through $$\mu$$ and $$\sigma$$ back into the network. The encoder of a VAE ([the VAE post, Section 4.5](/deep-learning/en/generative-models-1-vae/#45-reparameterization)) and the noising of a diffusion model (`mu + sigma * torch.randn_like(x)`) are both written in this form.

```python
Sigma = torch.tensor([[2.0, 0.6], [0.6, 1.0]]); mu = torch.tensor([1.0, -2.0])
L = torch.linalg.cholesky(Sigma)                  # L @ L.T == Sigma
x = mu + torch.randn(2_000_000, 2) @ L.T
print(x.mean(0), torch.cov(x.T))                  # ≈ mu, ≈ Sigma
```

### 5.4 Adding independent Gaussians

The sum of two independent Gaussian variables is still Gaussian, with the means and variances added. If $$a \sim \mathcal{N}(\mu_1, \sigma_1^2)$$ and $$b \sim \mathcal{N}(\mu_2, \sigma_2^2)$$ are independent, then

<span id="eq-15"></span>

$$
a + b \sim \mathcal{N}(\mu_1 + \mu_2,\ \sigma_1^2 + \sigma_2^2). \tag{15}
$$

That the means and variances add follows from [Eq. (5)](#eq-5) and [Eq. (7)](#eq-7). "The sum is still Gaussian" is a special property of the Gaussian; for general distributions, the shape changes when they are added.

The form used most often in diffusion models is a linear combination of two independent noises:

$$
\alpha\,\epsilon_1 + \beta\,\epsilon_2 \sim \mathcal{N}\big(0, (\alpha^2 + \beta^2) I\big),
$$

that is, it is equivalent to a single noise with standard deviation $$\sqrt{\alpha^2 + \beta^2}$$. DDPM merges $$t$$ noising steps into one,

$$
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon,
$$

and it relies on exactly this property.

### 5.5 Multiplying two Gaussians: completing the square

In Bayesian inference, "Gaussian prior × Gaussian likelihood" comes up often. The result is still Gaussian, and its mean and variance can be read off directly by **completing the square**.

Let the prior be $$x \sim \mathcal{N}(m_0, v_0)$$ and the observation $$y \mid x \sim \mathcal{N}(x, v_1)$$. By Bayes' rule ([Eq. (4)](#eq-4)), the posterior is proportional to the product of the two Gaussian densities, and the exponent is a quadratic function of $$x$$:

$$
-\frac{(x - m_0)^2}{2v_0} - \frac{(y - x)^2}{2v_1} = -\frac12\Big(\frac{1}{v_0} + \frac{1}{v_1}\Big)x^2 + \Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big)x + \text{const}.
$$

Any density whose exponent has the form

$$
-\frac{1}{2v}x^2 + \frac{m}{v}x + \text{const}
$$

is $$\mathcal{N}(m, v)$$. Matching the coefficients in the two expressions gives the posterior variance and mean:

<span id="eq-16"></span>

$$
\frac{1}{v_{\text{post}}} = \frac{1}{v_0} + \frac{1}{v_1}, \qquad m_{\text{post}} = v_{\text{post}}\Big(\frac{m_0}{v_0} + \frac{y}{v_1}\Big). \tag{16}
$$

That is, the **precisions** (reciprocals of the variances) add, and the mean is an average weighted by precision. [The diffusion principles post, Section 4.3](/deep-learning/en/diffusion-study/#43-the-mean-and-variance-of-the-posterior-qx_t-1-mid-x_t-x_0) finds the mean and variance of $$q(x_{t-1} \mid x_t, x_0)$$ with the same completing-the-square steps, only with more coefficients.

```python
m0, v0, y, v1 = 0.0, 1.0, 2.0, 0.5
v_post = 1 / (1 / v0 + 1 / v1)                    # 0.333
m_post = v_post * (m0 / v0 + y / v1)               # 1.333
# numerical check: normalize directly on a grid
grid = torch.linspace(-6, 8, 200001)
w = torch.softmax(-(grid - m0)**2 / (2*v0) - (y - grid)**2 / (2*v1), 0)
print((w * grid).sum(), (w * (grid - m_post)**2).sum())   # 1.3333, 0.3333
```

### 5.6 High-dimensional Gaussians concentrate on a "shell"

Intuitively, Gaussian samples should concentrate near the origin, where the density is highest, but in high dimensions the opposite happens. The squared norm of $$\epsilon \sim \mathcal{N}(0, I_d)$$ is the sum of $$d$$ independent $$\epsilon_i^2$$, each with expectation 1, so

$$
\mathbb{E}\big[\lVert\epsilon\rVert^2\big] = d, \qquad \lVert\epsilon\rVert \approx \sqrt{d}.
$$

Moreover, the standard deviation of the norm is about $$1/\sqrt{2} \approx 0.71$$ and does not grow with $$d$$. In other words, almost all samples from a high-dimensional standard Gaussian lie on a thin shell of radius $$\sqrt{d}$$, and there are almost no samples near the origin:

| Dimension $$d$$ | Mean of $$\lVert\epsilon\rVert$$ | Std. dev. | $$\sqrt d$$ |
|---|---|---|---|
| 2 | 1.24 | 0.65 | 1.41 |
| 64 | 7.96 | 0.71 | 8.00 |
| 4096 | 64.00 | 0.71 | 64.00 |

This explains why [the DDIM post, Section 7.4](/deep-learning/en/ddim/#74-interpolation-in-noise-space) uses spherical interpolation (slerp) rather than straight-line interpolation when interpolating in noise space: the midpoint of the straight line between two noises has norm about $$\sqrt{d/2}$$, which falls in a region with almost no samples.

## 6. Change of variables and the Jacobian

What is the distribution of a random variable after a transformation? For example, a normalizing flow uses an invertible network to turn Gaussian noise into an image, so it needs the probability density of the transformed image. This section gives the general formula for this problem.

Let $$z$$ have density $$p_z$$, let $$x = f(z)$$, and let $$f$$ be invertible and differentiable. Then the density of $$x$$ is

<span id="eq-17"></span>

$$
p_x(x) = p_z\big(f^{-1}(x)\big)\,\Big\lvert \det \frac{\partial f^{-1}(x)}{\partial x} \Big\rvert = p_z(z)\,\Big\lvert \det \frac{\partial f(z)}{\partial z} \Big\rvert^{-1}. \tag{17}
$$

The intuition is conservation of probability mass: $$f$$ stretches a small volume around $$z$$ by a factor of $$\lvert\det J\rvert$$, the same amount of probability is spread over a larger volume, and so the density must be divided by that factor. In one dimension, $$\det J$$ is just the derivative $$f'(z)$$.

**Example 1 (linear transformation)**: $$z \sim \mathcal{N}(0, I)$$ and $$x = Az$$. By [Eq. (17)](#eq-17):

$$
p_x(x) = \frac{p_z(A^{-1}x)}{\lvert\det A\rvert},
$$

and the result is exactly $$\mathcal{N}(0, AA^\top)$$. This also confirms the conclusion of [Section 5.2](#52-mean-and-variance-of-the-standard-gaussian): the density of $$x = \mu + L\epsilon$$ is $$\mathcal{N}(\mu, \Sigma)$$, and the normalizing factor $$\lvert\Sigma\rvert^{1/2} = \lvert\det L\rvert$$ in [Eq. (12)](#eq-12) comes precisely from the Jacobian.

**Example 2 (nonlinear transformation)**: $$z \sim \mathcal{N}(0, 1)$$ and $$x = e^z$$. Here $$f'(z) = e^z = x$$, so

$$
p_x(x) = \frac{\varphi(\log x)}{x},
$$

which is the log-normal distribution.

```python
x = torch.tensor(1.7)
p_formula = torch.distributions.Normal(0., 1.).log_prob(torch.log(x)).exp() / x
p_true = torch.distributions.LogNormal(0., 1.).log_prob(x).exp()
print(p_formula, p_true)                           # both are 0.2039
```

This formula is the entire foundation of normalizing flows: use a chain of invertible networks $$f$$ to turn a Gaussian into data, compute $$\log p_x(x)$$ exactly with [Eq. (17)](#eq-17), and do maximum likelihood. Its continuous-time version is [the continuity equation in the flow matching post, Section 3.2](/deep-learning/en/flow-matching/#32-the-continuity-equation).

## 7. Information theory: entropy, cross-entropy and KL divergence

Training a generative model is, in essence, making the model distribution $$q$$ close to the data distribution $$p$$. This requires a quantity that measures "how far apart two distributions are", and information theory provides such tools. This section starts from entropy (7.1), which leads to the most commonly used KL divergence (7.2) and the difference between its two directions (7.3), derives the closed form of the KL between two Gaussians (7.4), and finally introduces the JS divergence (7.5), which is related to the training objective of the original GAN (see [the GAN post, Section 3](/deep-learning/en/generative-models-2-gan/#3-gan-theory-and-derivation)).

### 7.1 Entropy and cross-entropy

The less probable an event is, the more "information" it carries when it happens, defined as $$-\log p(x)$$. The expected information is the **entropy** of the distribution:

<span id="eq-18"></span>

$$
H(p) = -\mathbb{E}_{x \sim p}[\log p(x)]. \tag{18}
$$

Entropy measures the uncertainty of a distribution: the uniform distribution has the highest entropy, and a deterministic distribution has entropy 0.

**Cross-entropy** (see [the neural network basics post, Section 4.2](/deep-learning/en/nn-basics/#42-cross-entropy-and-one-hot)) is the average amount of information when "the data come from $$p$$ but we encode them with $$q$$":

<span id="eq-19"></span>

$$
H(p, q) = -\mathbb{E}_{x \sim p}[\log q(x)]. \tag{19}
$$

The cross-entropy loss for classification is exactly this quantity: $$p$$ is the one-hot true label and $$q$$ is the softmax probability output by the model (see [the neural network basics post, Section 4.1](/deep-learning/en/nn-basics/#41-logits-and-softmax)). Only the term for the correct class $$y$$ in the sum is nonzero:

$$
H(p, q) = -\log q(y),
$$

the negative log probability of the correct class.

### 7.2 KL divergence

The **KL divergence** measures the extra information paid when $$q$$ is used to approximate $$p$$ [[7]](#ref-7), and it equals the cross-entropy minus the entropy:

<span id="eq-20"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{x \sim p}\Big[\log\frac{p(x)}{q(x)}\Big] = H(p, q) - H(p). \tag{20}
$$

It has three properties:

1. **Nonnegative**: $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$, with equality if and only if $$p = q$$ (proved in [Section 9.1](#91-jensens-inequality)).
2. **Asymmetric**: in general $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$, so it is not a distance.
3. **Differs from the cross-entropy by only a constant**: $$H(p)$$ is determined by the data and has nothing to do with the model. So minimizing the cross-entropy $$H(p, q)$$ and minimizing $$\mathrm{KL}(p \,\Vert\, q)$$ are the same thing.

```python
p = torch.tensor([0.5, 0.25, 0.25]); q = torch.tensor([0.4, 0.4, 0.2])
H  = -(p * p.log()).sum()
CE = -(p * q.log()).sum()
KL = (p * (p / q).log()).sum()
print(CE, H + KL)                                  # both are 1.0896
print(KL, (q * (q / p).log()).sum())               # 0.0499 vs 0.0541: asymmetric
```

### 7.3 Forward KL versus reverse KL

Because KL is asymmetric, it makes a big difference which distribution goes first when we fit $$p$$ with $$q$$. Suppose we fit a complicated $$p$$ (say, bimodal) with a simple $$q$$ (say, a single Gaussian):

- **Forward KL** $$\mathrm{KL}(p \,\Vert\, q)$$: the expectation is taken under $$p$$. Wherever $$p > 0$$ but $$q \approx 0$$, $$\log(p/q)$$ becomes very large, so $$q$$ must **cover** all regions of $$p$$ (mode covering). The result is a very wide Gaussian spanning both peaks. Maximum likelihood training minimizes the forward KL ([Section 8](#8-maximum-likelihood-estimation)).
- **Reverse KL** $$\mathrm{KL}(q \,\Vert\, p)$$: the expectation is taken under $$q$$. $$q$$ only has to agree with $$p$$ wherever it has mass itself, and it can ignore the other peaks of $$p$$ entirely, so the result **locks onto** one of the peaks (mode seeking). The variational inference of a VAE and DMD in [the real-time video diffusion post](/deep-learning/fast-video-diffusion/) both minimize a reverse KL, which is why the latter generates sharp but less diverse results.

<figure>
<img src="/deep-learning/assets/math-foundation/kl-forward-reverse-en.png" alt="Fitting a bimodal distribution with a single Gaussian under forward KL and under reverse KL">
<figcaption>Fitting a bimodal distribution p with a single Gaussian. The forward KL solution (solid line) has mean 0 and standard deviation 2.57 and covers both peaks; the reverse KL solution (dashed line) has mean 2.50 and standard deviation 0.60 and sticks to a single peak.</figcaption>
</figure>

<figure class="viz-figure">
<div class="viz" data-viz="kl"><p class="viz-fallback">This is an interactive figure comparing forward KL and reverse KL; JavaScript must be enabled to display it. See the static figure above for the two optima.</p></div>
<figcaption>Interactive comparison of forward KL (mode covering) and reverse KL (mode seeking): switch target presets, adjust the single Gaussian q(x) = N(μ, σ²) with the sliders or by dragging horizontally on the chart, or run gradient descent for either direction.</figcaption>
</figure>

### 7.4 KL between two Gaussians

The regularization term of a VAE and every term in the ELBO of a diffusion model are KLs between two Gaussians. They have a closed form, derived below first in one dimension and then in several.

**One-dimensional case**, $$p = \mathcal{N}(\mu_1, \sigma_1^2)$$ and $$q = \mathcal{N}(\mu_2, \sigma_2^2)$$ [[8]](#ref-8). Substitute [Eq. (11)](#eq-11) into the log ratio:

$$
\log\frac{p(x)}{q(x)} = \log\frac{\sigma_2}{\sigma_1} - \frac{(x - \mu_1)^2}{2\sigma_1^2} + \frac{(x - \mu_2)^2}{2\sigma_2^2}.
$$

Take the expectation over $$x \sim p$$ term by term. In the second term, $$\mathbb{E}_p[(x - \mu_1)^2] = \sigma_1^2$$, so the term is $$-\frac12$$. For the third term, write $$x - \mu_2$$ as $$(x - \mu_1) + (\mu_1 - \mu_2)$$ and expand:

$$
\mathbb{E}_p[(x - \mu_2)^2] = \underbrace{\mathbb{E}_p[(x - \mu_1)^2]}_{\sigma_1^2} + 2(\mu_1 - \mu_2)\underbrace{\mathbb{E}_p[x - \mu_1]}_{0} + (\mu_1 - \mu_2)^2.
$$

Putting the three terms together:

<span id="eq-21"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12. \tag{21}
$$

**Multidimensional case**, $$p = \mathcal{N}(\mu_1, \Sigma_1)$$ and $$q = \mathcal{N}(\mu_2, \Sigma_2)$$. Substitute [Eq. (12)](#eq-12) into the log ratio:

$$
\log\frac{p(x)}{q(x)} = \frac12\log\frac{\lvert\Sigma_2\rvert}{\lvert\Sigma_1\rvert} - \frac12 (x - \mu_1)^\top\Sigma_1^{-1}(x - \mu_1) + \frac12 (x - \mu_2)^\top\Sigma_2^{-1}(x - \mu_2).
$$

The expectations of the last two terms need the formula for the expectation of a quadratic form, [Eq. (40)](#eq-40) (proved in [Section 12.3](#123-expectation-of-a-quadratic-form)): if $$x$$ has mean $$m$$ and covariance $$\Sigma$$, then

$$
\mathbb{E}\big[(x - c)^\top A (x - c)\big] = \operatorname{tr}(A\Sigma) + (m - c)^\top A (m - c).
$$

For $$x \sim p$$ (mean $$\mu_1$$, covariance $$\Sigma_1$$), substitute as follows:

- For the second term, take $$A = \Sigma_1^{-1}$$ and $$c = \mu_1$$, which gives $$\operatorname{tr}(\Sigma_1^{-1}\Sigma_1) = \operatorname{tr}(I) = d$$;
- For the third term, take $$A = \Sigma_2^{-1}$$ and $$c = \mu_2$$, which gives $$\operatorname{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_1 - \mu_2)^\top\Sigma_2^{-1}(\mu_1 - \mu_2)$$.

Together:

<span id="eq-22"></span>

$$
\mathrm{KL}(p \,\Vert\, q) = \frac12\Big[\log\frac{\lvert\Sigma_2\rvert}{\lvert\Sigma_1\rvert} - d + \operatorname{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_2 - \mu_1)^\top\Sigma_2^{-1}(\mu_2 - \mu_1)\Big]. \tag{22}
$$

When $$d = 1$$ it reduces to [Eq. (21)](#eq-21).

**The special case used by the VAE**: $$q = \mathcal{N}(0, I)$$ and $$p = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$$. Then $$\Sigma_2 = I$$ and $$\Sigma_1$$ is diagonal, and [Eq. (22)](#eq-22) simplifies to a sum over dimensions:

<span id="eq-23"></span>

$$
\mathrm{KL} = \frac12\sum_{j=1}^{d}\big(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2\big). \tag{23}
$$

```python
D = torch.distributions
m1, s1, m2, s2 = 0.3, 0.7, -0.5, 1.3
kl = math.log(s2 / s1) + (s1**2 + (m1 - m2)**2) / (2 * s2**2) - 0.5
print(kl, D.kl_divergence(D.Normal(m1, s1), D.Normal(m2, s2)))       # 0.4534, both equal

mu, logvar = torch.tensor([0.5, -1.0, 0.2]), torch.tensor([-0.3, 0.4, 0.0])
kl_vae = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum()
kl_torch = D.kl_divergence(D.Normal(mu, (0.5 * logvar).exp()), D.Normal(0., 1.)).sum()
print(kl_vae, kl_torch)   # both are 0.7113
```

### 7.5 JS divergence

KL is asymmetric, and it becomes infinite when the two distributions do not overlap. The JS divergence compares each of the two distributions with their average $$m = \frac12(p + q)$$, which gives a symmetric, bounded quantity:

<span id="eq-24"></span>

$$
\mathrm{JS}(p \,\Vert\, q) = \frac12\mathrm{KL}(p \,\Vert\, m) + \frac12\mathrm{KL}(q \,\Vert\, m), \qquad 0 \le \mathrm{JS} \le \log 2. \tag{24}
$$

When the discriminator of the original GAN is optimal, what the generator optimizes is exactly the JS divergence. When $$p$$ and $$q$$ barely overlap, JS is constantly $$\log 2$$ and does not change as the generated distribution moves, so the generator gets no gradient (see [the GAN post, Section 3.8](/deep-learning/en/generative-models-2-gan/#38-difficulties-in-training)). This is why WGAN switches to the Wasserstein distance; see [the GAN post, Section 3.4](/deep-learning/en/generative-models-2-gan/#34-the-global-optimum-the-generators-objective-is-the-js-divergence) and [Section 5.2](/deep-learning/en/generative-models-2-gan/#52-wgan-and-wgan-gp).

## 8. Maximum likelihood estimation

Given data and a parametric model, how do we choose the parameters? The most common principle is **maximum likelihood estimation** (MLE): choose the parameters under which the observed data are most probable. This section explains how it relates to the KL divergence, and shows that the common loss functions are special cases of it.

Given i.i.d. data $$x_1, \dots, x_n$$ and a model $$p_\theta(x)$$, the joint probability of all the data is the product of the individual probabilities, which becomes a sum after taking the logarithm:

<span id="eq-25"></span>

$$
\theta^* = \arg\max_\theta \sum_{i=1}^{n}\log p_\theta(x_i). \tag{25}
$$

**MLE is equivalent to minimizing the forward KL.** As $$n \to \infty$$, the average log-likelihood tends to the expectation under the data distribution:

$$
\frac1n\sum_{i=1}^{n}\log p_\theta(x_i) \;\to\; \mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)] = -H(p_{\text{data}}, p_\theta).
$$

By [Eq. (20)](#eq-20), $$H(p_{\text{data}})$$ does not depend on $$\theta$$, so

<span id="eq-26"></span>

$$
\arg\max_\theta \mathbb{E}_{p_{\text{data}}}[\log p_\theta(x)] = \arg\min_\theta H(p_{\text{data}}, p_\theta) = \arg\min_\theta \mathrm{KL}(p_{\text{data}} \,\Vert\, p_\theta). \tag{26}
$$

The common losses are all negative log-likelihoods under some distributional assumption:

| Assumed output distribution of the model | Negative log-likelihood (constants dropped) | Corresponding loss |
|---|---|---|
| Gaussian $$\mathcal{N}(\hat y, \sigma^2 I)$$, $$\sigma$$ fixed | $$\frac{1}{2\sigma^2}\lVert y - \hat y\rVert^2$$ | MSE |
| Bernoulli, $$P(y = 1) = \hat p$$ | $$-\big[y\log\hat p + (1 - y)\log(1 - \hat p)\big]$$ | BCE |
| Categorical, $$P(y = k) = \operatorname{softmax}(\text{logits})_k$$ | $$-\log\hat p_y$$ | Cross-entropy |

For example, the MLE of a Gaussian model is the sample mean and the sample standard deviation. Whether a VAE decoder uses MSE or BCE as the reconstruction loss depends on whether the pixels are assumed to be Gaussian or Bernoulli ([the VAE post, Section 4.3](/deep-learning/en/generative-models-1-vae/#43-the-final-form-of-the-vae-loss)).

```python
logits, y = torch.randn(10), torch.randint(0, 2, (10,)).float()
p = torch.sigmoid(logits)
bce = -(y * p.log() + (1 - y) * (1 - p).log()).mean()
print(bce, torch.nn.functional.binary_cross_entropy_with_logits(logits, y))   # equal
```

## 9. Jensen's inequality and the ELBO

[Section 3.2](#32-joint-marginal-and-conditional-distributions) pointed out that the likelihood $$\log p_\theta(x)$$ of a latent-variable model contains an integral that cannot be computed, so we cannot do maximum likelihood directly. This section first introduces Jensen's inequality (9.1), and then uses it to find a computable lower bound on the log-likelihood, the ELBO (9.2). Both VAEs and diffusion models are trained by maximizing the ELBO.

### 9.1 Jensen's inequality

Jensen's inequality describes the relation between a concave function (such as $$\log$$) and expectation: the expectation of the function does not exceed the function of the expectation.

<span id="eq-27"></span>

$$
\mathbb{E}[\log X] \le \log\mathbb{E}[X]. \tag{27}
$$

Intuitively, a chord of a concave function lies below the curve, so "average first, then take the log" is larger than "take the log first, then average". For a convex function the inequality reverses.

**Using it to prove that KL is nonnegative:**

$$
-\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_p\Big[\log\frac{q(x)}{p(x)}\Big] \le \log\mathbb{E}_p\Big[\frac{q(x)}{p(x)}\Big] = \log\int q(x)\,dx = \log 1 = 0.
$$

### 9.2 The evidence lower bound (ELBO)

To get around the integral $$\log p_\theta(x) = \log\int p_\theta(x, z)\,dz$$, we introduce an arbitrary distribution $$q(z)$$ over $$z$$ (in a VAE, this is the encoder $$q_\phi(z \mid x)$$), multiply and divide by it inside the integral, and then apply [Eq. (27)](#eq-27):

$$
\log p_\theta(x) = \log\mathbb{E}_{z \sim q}\Big[\frac{p_\theta(x, z)}{q(z)}\Big] \ge \mathbb{E}_{z \sim q}\Big[\log\frac{p_\theta(x, z)}{q(z)}\Big] =: \mathrm{ELBO}.
$$

The right-hand side is an expectation under $$q$$, which can be estimated by sampling ([Eq. (10)](#eq-10)). How large is the gap in the inequality? A direct computation gives an equality:

<span id="eq-28"></span>

$$
\log p_\theta(x) = \mathrm{ELBO} + \mathrm{KL}\big(q(z) \,\Vert\, p_\theta(z \mid x)\big). \tag{28}
$$

Three conclusions follow:

1. The ELBO is always a lower bound on the log-likelihood, because KL is nonnegative;
2. The closer $$q$$ is to the true posterior $$p_\theta(z \mid x)$$, the tighter the bound; when the two are equal, the ELBO equals $$\log p_\theta(x)$$;
3. Maximizing the ELBO does two things at once: it increases the likelihood and it pushes $$q$$ toward the posterior.

Substituting $$p_\theta(x, z) = p_\theta(x \mid z)\,p(z)$$ gives the loss form of the VAE:

<span id="eq-29"></span>

$$
\mathrm{ELBO} = \underbrace{\mathbb{E}_{z \sim q}[\log p_\theta(x \mid z)]}_{\text{reconstruction term}} - \underbrace{\mathrm{KL}\big(q(z) \,\Vert\, p(z)\big)}_{\text{prior regularization term}}. \tag{29}
$$

A diffusion model replaces $$z$$ with $$x_{1:T}$$ and $$q$$ with the fixed noising process, and the derivation is exactly the same; see [the diffusion principles post, Section 4.2](/deep-learning/en/diffusion-study/#42-the-evidence-lower-bound-elbo).

Below we verify [Eq. (28)](#eq-28) on a small example whose exact answer can be computed. Let

$$
z \sim \mathcal{N}(0, 1), \qquad x \mid z \sim \mathcal{N}(z, 0.5^2),
$$

Then $$p(x) = \mathcal{N}(0, 1.25)$$, and the true posterior is $$\mathcal{N}(0.8x, 0.2)$$.

```python
D = torch.distributions
x = torch.tensor(1.0)
log_px = D.Normal(0., 1.25 ** 0.5).log_prob(x)                       # -1.4305

def elbo(qm, qs, n=400_000):                                         # Monte Carlo ELBO
    z = qm + qs * torch.randn(n)
    log_joint = D.Normal(0., 1.).log_prob(z) + D.Normal(z, 0.5).log_prob(x)
    return (log_joint - D.Normal(qm, qs).log_prob(z)).mean()

print(elbo(0.0, 1.0))           # -4.22: q is the prior, the bound is very loose
print(elbo(0.8, 0.2 ** 0.5))    # -1.4305: q is the true posterior, the bound equals log p(x)
print(D.kl_divergence(D.Normal(0., 1.), D.Normal(0.8, 0.2 ** 0.5)))  # 2.79 = the gap
```

## 10. The score function

The previous sections all dealt with the probability density $$p(x)$$ directly. But for high-dimensional data such as images, the normalizing constant of $$p(x)$$ simply cannot be computed. The score function takes a different approach: instead of learning the density itself, it learns the gradient direction of the density. It is another way to understand diffusion models, and the basis of score-based models, the unified SDE framework (see [the score SDE post, Section 5](/deep-learning/en/score-sde/#5-continuous-time-sdes)) and DMD distillation. This section introduces its definition (10.1), how to sample using only the score (10.2), and its exact relation to the "noise prediction" of diffusion models (10.3, 10.4).

### 10.1 Definition

The **score** of a distribution $$p(x)$$ is the gradient of the log density with respect to $$x$$ [[4]](#ref-4):

<span id="eq-30"></span>

$$
s(x) = \nabla_x \log p(x). \tag{30}
$$

Note that the derivative is taken with respect to the **data** $$x$$, not the parameters. It is a vector field with the same shape as $$x$$, and at every location it points in the direction of "fastest density increase".

Two properties make it especially suitable for generative models.

**No normalizing constant is needed.** If $$p(x) = \tilde p(x)/Z$$, then

$$
\nabla_x\log p(x) = \nabla_x\log\tilde p(x) - \nabla_x\log Z = \nabla_x\log\tilde p(x),
$$

The constant $$Z$$ disappears after differentiation, and $$Z$$ is exactly the hardest part to compute [[5]](#ref-5).

**The score of a Gaussian is linear.** Taking the gradient of [Eq. (13)](#eq-13), for $$p = \mathcal{N}(\mu, \sigma^2 I)$$ we get

$$
\nabla_x\log p(x) = -\frac{x - \mu}{\sigma^2},
$$

which points from $$x$$ back toward the mean, and is larger the farther away we are.

```python
x = torch.tensor(0.4, requires_grad=True)
torch.distributions.Normal(1.5, 0.7).log_prob(x).backward()
print(x.grad, -(0.4 - 1.5) / 0.7**2)        # both are 2.2449
```

### 10.2 Langevin sampling: sampling with only the score

As long as we know the score, we can sample from $$p$$. **Langevin dynamics** starts from an arbitrary initial point and repeatedly applies

<span id="eq-31"></span>

$$
x \leftarrow x + \eta\,\nabla_x\log p(x) + \sqrt{2\eta}\,z, \qquad z \sim \mathcal{N}(0, I). \tag{31}
$$

The second term pushes the point toward high density, and the third term adds random perturbation so that all the points do not pile up at the peak. When the step size $$\eta$$ is small enough and the number of steps is large enough, the distribution of $$x$$ converges to $$p$$.

<figure>
<img src="/deep-learning/assets/math-foundation/score-langevin.png" alt="Score field of a two-dimensional Gaussian mixture and the result of Langevin sampling">
<figcaption>The score field of an equal-weight mixture of two Gaussians (gray arrows, with normalized length) and 2000 points (orange) after 1000 steps of Langevin sampling. The fraction of points in the right peak is 0.498, and the mean of the right-peak samples is (2.99, 2.00), in agreement with the true values 0.5 and (2, 1).</figcaption>
</figure>

```python
means = torch.tensor([[-2.0, 0.0], [2.0, 1.0]])
def log_p(x):                                          # mixture of two equal-weight Gaussians
    comp = torch.distributions.MultivariateNormal(means, 0.3 * torch.eye(2))
    return torch.logsumexp(comp.log_prob(x[:, None, :]), dim=1) + math.log(0.5)

def score(x):                                          # ∇x log p(x) via autograd
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(log_p(x).sum(), x)[0]

x, eta = torch.randn(2000, 2) * 3, 0.01
for _ in range(1000):
    x = x + eta * score(x) + (2 * eta) ** 0.5 * torch.randn_like(x)
print((x[:, 0] > 0).float().mean())                    # ≈ 0.5
```

The score of real data is unknown, so it has to be learned by a network $$s_\theta(x)$$. Learning it directly on the data has a problem: there are almost no samples in low-density regions, so the score is learned poorly there, yet Langevin starts exactly from such places. The fix is to first add noise of different strengths to the data and learn the score at each noise level, which is the starting point of score-based diffusion models.

### 10.3 The distribution after adding noise

The forward process of a diffusion model is

$$
x_t = a_t x_0 + \sigma_t\,\epsilon,
$$

In DDPM, $$a_t = \sqrt{\bar\alpha_t}$$ and $$\sigma_t = \sqrt{1 - \bar\alpha_t}$$. Given $$x_0$$, $$x_t \sim \mathcal{N}(a_t x_0, \sigma_t^2 I)$$, and by [Section 10.1](#101-definition) its score can be written down directly:

$$
\nabla_{x_t}\log p(x_t \mid x_0) = -\frac{x_t - a_t x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}.
$$

That is, when $$x_0$$ is known, the noise that was added determines the score.

### 10.4 Tweedie's formula: predicting the noise is equivalent to estimating the score

In actual sampling we do not know $$x_0$$, and what we need is the score of the **marginal distribution** after adding noise:

$$
p_t(x_t) = \int p(x_t \mid x_0)\,p(x_0)\,dx_0.
$$

Tweedie's formula relates it to the posterior mean [[6]](#ref-6):

<span id="eq-32"></span>

$$
\mathbb{E}[x_0 \mid x_t] = \frac{x_t + \sigma_t^2\,\nabla_{x_t}\log p_t(x_t)}{a_t}. \tag{32}
$$

Derivation: take the gradient of $$p_t(x_t)$$. The gradient can be moved inside the integral, and

$$
\nabla_{x_t} p(x_t \mid x_0) = p(x_t \mid x_0)\cdot\Big(-\frac{x_t - a_t x_0}{\sigma_t^2}\Big).
$$

Divide both sides by $$p_t(x_t)$$ and use Bayes' rule $$p(x_t \mid x_0)\,p(x_0)/p_t(x_t) = p(x_0 \mid x_t)$$:

$$
\nabla\log p_t(x_t) = \int p(x_0 \mid x_t)\Big(-\frac{x_t - a_t x_0}{\sigma_t^2}\Big)dx_0 = -\frac{x_t - a_t\,\mathbb{E}[x_0 \mid x_t]}{\sigma_t^2}.
$$

Rearranging gives [Eq. (32)](#eq-32). Substituting $$x_0 = (x_t - \sigma_t\epsilon)/a_t$$ then gives the conditional expectation of the noise:

<span id="eq-33"></span>

$$
\mathbb{E}[\epsilon \mid x_t] = -\sigma_t\,\nabla_{x_t}\log p_t(x_t). \tag{33}
$$

Combined with [Eq. (9)](#eq-9) (the optimum of MSE is the conditional expectation): the optimum of a noise-prediction network $$\epsilon_\theta(x_t, t)$$ trained with MSE is $$\mathbb{E}[\epsilon \mid x_t]$$, so

<span id="eq-34"></span>

$$
\nabla_{x_t}\log p_t(x_t) \approx -\frac{\epsilon_\theta(x_t, t)}{\sigma_t}. \tag{34}
$$

**The noise-prediction network learned by DDPM, multiplied by $$-1/\sigma_t$$, is a score network.** This is the key step that unifies DDPM, score-based models and SDEs. The "difference of two scores" in DMD in [the real-time video diffusion post](/deep-learning/fast-video-diffusion/) is the difference of the noise predictions of two diffusion models multiplied by this coefficient.

```python
# x0 is ±1 with equal probability, xt = a·x0 + s·ε.
# True posterior mean: E[x0|xt] = tanh(a·xt / s²)
a, s = 0.8, 0.6
xt = torch.tensor([0.3, -1.1, 2.0], requires_grad=True)
# the constant log 0.5 does not affect the score
log_pt = torch.logsumexp(torch.distributions.Normal(a * torch.tensor([-1., 1.]), s)
                         .log_prob(xt[:, None]), dim=1)
score = torch.autograd.grad(log_pt.sum(), xt)[0]
print((xt + s**2 * score) / a)                   # Tweedie
print(torch.tanh(a * xt / s**2))                 # exact value, the two agree
```

## 11. ODEs and numerical solvers

DDIM and flow matching both describe "generating an image from noise" as a process that changes continuously in time, that is, an ordinary differential equation (ODE), and sampling is numerically solving this ODE. This section introduces the basic concepts of ODEs (11.1), the two most common solvers and their difference in accuracy (11.2), and finally a brief look at SDEs, which have a random term (11.3).

### 11.1 ODEs

An ordinary differential equation describes the rate of change of a quantity over time:

<span id="eq-35"></span>

$$
\frac{dx}{dt} = f(x, t). \tag{35}
$$

$$f$$ is called the **velocity field**: at time $$t$$ and position $$x$$, in which direction and how fast does $$x$$ change. Given a starting point $$x(t_0)$$, the trajectory along the velocity field is unique (when $$f$$ is smooth enough). The deterministic sampling of DDIM and the generation process of flow matching both start from noise at $$t = 1$$ and follow a learned velocity field to $$t = 0$$.

### 11.2 The Euler and Heun methods

Most ODEs have no closed-form solution, so we can only discretize them and walk in small steps. Let the step size be $$h$$.

The **Euler method** (first order) takes a full step using the velocity at the current point:

<span id="eq-36"></span>

$$
x_{n+1} = x_n + h\,f(x_n, t_n). \tag{36}
$$

The **Heun method** (second order) first takes a trial Euler step, then uses the average of the velocities at the starting point and the trial endpoint:

<span id="eq-37"></span>

$$
\tilde x = x_n + h\,f(x_n, t_n), \qquad x_{n+1} = x_n + \frac{h}{2}\big[f(x_n, t_n) + f(\tilde x, t_{n+1})\big]. \tag{37}
$$

The total error of a method of order $$p$$ shrinks as $$h^p$$: when the number of steps doubles, the Euler error is halved, and the Heun error drops to a quarter. The price is that Heun evaluates $$f$$ twice per step, which in a diffusion model means two network forward passes.

```python
def solve(n, method):                    # dx/dt = -x, x(0)=1, exact solution x(1)=e^{-1}
    h, x = 1.0 / n, 1.0
    for _ in range(n):
        f = -x
        if method == "euler":
            x = x + h * f
        else:                            # heun
            x_try = x + h * f
            x = x + h * 0.5 * (f + (-x_try))
    return x
for n in [2, 4, 8, 16, 32]:
    print(n, abs(solve(n, "euler") - math.exp(-1)), abs(solve(n, "heun") - math.exp(-1)))
```

<figure>
<img src="/deep-learning/assets/math-foundation/euler-heun-en.png" alt="Error of Euler and Heun on dx/dt=-x as a function of the number of steps" style="max-width:520px">
<figcaption>On log-log axes, the Euler error has slope −1 (first order) and the Heun error has slope −2 (second order). At 32 steps the Euler error is 5.8e-3 and the Heun error is 6.1e-5.</figcaption>
</figure>

[The DDIM post, Section 4.2](/deep-learning/en/ddim/#42-deterministic-ddim-is-eulers-method-for-an-ode) shows that deterministic DDIM is exactly the Euler method for a certain ODE; [the flow matching post, Section 8.2](/deep-learning/en/flow-matching/#82-the-order-of-the-sampler) compares Euler and Heun on image generation; samplers such as EDM and DPM-Solver are higher-order solvers, or solvers that fit the structure of the diffusion ODE more closely.

### 11.3 A glimpse of SDEs

If we add random noise to the ODE at every step, we get a **stochastic differential equation** (SDE):

<span id="eq-38"></span>

$$
dx = f(x, t)\,dt + g(t)\,dw. \tag{38}
$$

$$dw$$ is the increment of Brownian motion, which after discretization is $$\sqrt{h}\,z$$ with $$z \sim \mathcal{N}(0, I)$$. The simplest solver is Euler–Maruyama:

$$
x_{n+1} = x_n + h\,f(x_n, t_n) + g(t_n)\sqrt{h}\,z.
$$

Langevin sampling ([Eq. (31)](#eq-31)) is an Euler–Maruyama discretization of an SDE, and so is the reverse sampling of DDPM. How the forward noising and reverse denoising of DDPM and the ODE of DDIM fit into the SDE framework is covered in [the score SDE post](/deep-learning/en/score-sde/).

## 12. Linear algebra

The computation in a neural network is almost entirely matrix operations, and many derivations (the Gaussian KL, the low-rank assumption of LoRA) also rely on a few results from linear algebra. This section covers the shapes and similarity measures most often encountered in code (12.1), properties of the trace (12.2), the expectation of a quadratic form (12.3), and low-rank factorization (12.4).

### 12.1 Shapes, dot products and cosine similarity

Linear algebra in deep learning code is mainly a matter of **shapes**. `A @ B` requires the last dimension of `A` to equal the second-to-last dimension of `B`; for tensors with more dimensions, the matrix product applies only to the last two dimensions, and the leading dimensions are treated as batch dimensions (aligned by the broadcasting rules). The $$QK^\top$$ in attention is a batched matrix product of shapes `(B, heads, N, d)` and `(B, heads, d, N)`, with result shape `(B, heads, N, N)`.

The **dot product** reflects both the direction and the length of two vectors:

$$
u^\top v = \lVert u\rVert\,\lVert v\rVert\cos\theta.
$$

Dividing out the lengths and keeping only the direction gives the **cosine similarity**:

<span id="eq-39"></span>

$$
\cos(u, v) = \frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert}. \tag{39}
$$

CLIP first normalizes the image and text vectors to unit length and then takes the dot product, which computes the cosine similarity ([the ViT and CLIP post, Section 4.4](/deep-learning/en/vit-clip/#44-the-symmetric-contrastive-loss-and-the-learnable-temperature)). Attention divides by $$\sqrt{d}$$ because the dot product of two independent standard Gaussian vectors in $$d$$ dimensions has variance $$d$$ (by [Eq. (7)](#eq-7)); after dividing by $$\sqrt d$$ the variance returns to 1, and the softmax does not saturate too early.

### 12.2 The trace

The **trace** of a square matrix is the sum of its diagonal entries [[3]](#ref-3):

$$
\operatorname{tr}(A) = \sum_i A_{ii}.
$$

It looks simple, but it lets us rewrite a "scalar-form quadratic form" as the "trace of a matrix product", so that the expectation and the matrix operations can be exchanged. This is the key to deriving the Gaussian KL. The commonly used properties are as follows.

**(1) Linearity:**

$$
\operatorname{tr}(A + B) = \operatorname{tr}(A) + \operatorname{tr}(B), \qquad \operatorname{tr}(cA) = c\,\operatorname{tr}(A).
$$

**(2) The factors of a product can be swapped.** As long as the product is square, even if $$A$$ is $$m \times n$$ and $$B$$ is $$n \times m$$,

$$
\operatorname{tr}(AB) = \operatorname{tr}(BA).
$$

**(3) Invariance under cyclic permutations:**

$$
\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA).
$$

But the order cannot be changed arbitrarily; in general $$\operatorname{tr}(ABC) \ne \operatorname{tr}(ACB)$$.

**(4) A scalar equals its own trace.** $$a^\top C b$$ is a $$1 \times 1$$ matrix, so with property (3):

$$
a^\top C b = \operatorname{tr}(a^\top C b) = \operatorname{tr}(C\,b\,a^\top), \qquad a^\top C a = \operatorname{tr}(C\,a a^\top).
$$

**(5) Expectation and trace commute.** The trace is a sum and the expectation is linear, so

$$
\mathbb{E}[\operatorname{tr}(X)] = \operatorname{tr}(\mathbb{E}[X]).
$$

**(6) Relation to eigenvalues.** The trace equals the sum of the eigenvalues, and the determinant equals their product:

$$
\operatorname{tr}(A) = \sum_i\lambda_i, \qquad \lvert A\rvert = \prod_i\lambda_i.
$$

```python
A, B = torch.randn(3, 4), torch.randn(4, 3)
print(torch.trace(A @ B), torch.trace(B @ A))                  # equal, even if not square
C, D, E = torch.randn(3, 3), torch.randn(3, 3), torch.randn(3, 3)
# the first two are equal, the third is different
print(torch.trace(C @ D @ E), torch.trace(E @ C @ D), torch.trace(C @ E @ D))
print(torch.trace(C), torch.linalg.eigvals(C).real.sum())      # trace = sum of eigenvalues
```

### 12.3 Expectation of a quadratic form

A scalar of the form $$z^\top A z$$ is called a **quadratic form**. The exponent of the Gaussian log density ([Eq. (12)](#eq-12)) is a quadratic form, so we often need this when computing expectations involving Gaussians.

Let $$x$$ have mean $$\mu$$ and covariance $$\Sigma$$ (not necessarily Gaussian), and let $$A$$ be a constant matrix. Let $$z = x - \mu$$ and use properties (4) and (5) from [Section 12.2](#122-the-trace):

$$
\mathbb{E}[z^\top A z] = \mathbb{E}[\operatorname{tr}(A\,z z^\top)] = \operatorname{tr}\big(A\,\mathbb{E}[z z^\top]\big) = \operatorname{tr}(A\Sigma).
$$

If the center is not the mean but an arbitrary constant $$c$$, write $$x - c$$ as $$z + (\mu - c)$$ and expand; the cross term has expectation 0:

<span id="eq-40"></span>

$$
\mathbb{E}\big[(x - c)^\top A (x - c)\big] = \operatorname{tr}(A\Sigma) + (\mu - c)^\top A (\mu - c). \tag{40}
$$

The derivation of the multidimensional Gaussian KL in [Section 7.4](#74-kl-between-two-gaussians) uses exactly this formula.

### 12.4 SVD and low-rank approximation

A large matrix can often be approximated by a few "directions", and the singular value decomposition (SVD) gives the optimal way to make such an approximation. Any matrix $$W \in \mathbb{R}^{m \times n}$$ can be decomposed as

<span id="eq-41"></span>

$$
W = U S V^\top = \sum_{i} s_i\,u_i v_i^\top, \qquad s_1 \ge s_2 \ge \dots \ge 0. \tag{41}
$$

The columns of $$U$$ and $$V$$ are mutually orthogonal, $$s_i$$ are the singular values, and each term $$s_i u_i v_i^\top$$ is a rank-1 matrix. The matrix $$W_r$$ obtained by keeping only the first $$r$$ terms is the closest matrix to $$W$$ among all matrices of rank at most $$r$$ (in the Frobenius norm; the Eckart–Young theorem).

A matrix of rank $$r$$ can be written as the product of two thin matrices:

$$
W_r = BA, \qquad B \in \mathbb{R}^{m \times r},\ A \in \mathbb{R}^{r \times n},
$$

which reduces the number of parameters from $$mn$$ to $$r(m + n)$$. The assumption in [the LoRA post, Section 3.3](/deep-learning/lora/#33-低秩假设) is that the **change** $$\Delta W$$ in the weights during fine-tuning is approximately low rank, so only $$\Delta W = BA$$ is trained. In the example below, $$W$$ itself is a rank-8 matrix plus a little noise, and keeping the first 8 singular values recovers it almost exactly:

```python
W = torch.randn(64, 8) @ torch.randn(8, 64) + 0.01 * torch.randn(64, 64)   # approx. rank 8
U, S, Vh = torch.linalg.svd(W)
for r in [1, 4, 8, 16]:
    Wr = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]
    print(r, ((W - Wr).norm() / W.norm()).item())   # 0.88, 0.52, 0.003, 0.002
```

### 12.5 Code checks

The `assert` statements below collect a few key numerical results from the earlier sections, and they can be run together (a few seconds on CPU). All numerical results in this post can be reproduced with `code/foundations/math_checks.py` in the repository.

```python
import math, torch
D = torch.distributions
# 1) variances add only if the variables are uncorrelated
x = torch.randn(10**6); y = 0.5 * x + 0.8 * torch.randn(10**6)
assert abs((x + y).var() - (x.var() + y.var())) > 0.5
# 2) closed-form KL between two Gaussians
kl = math.log(1.3 / 0.7) + (0.7**2 + 0.8**2) / (2 * 1.3**2) - 0.5
assert abs(kl - D.kl_divergence(D.Normal(0.3, 0.7), D.Normal(-0.5, 1.3))) < 1e-6
# 3) tr(AB) = tr(BA)
A, B = torch.randn(3, 4), torch.randn(4, 3)
assert abs(torch.trace(A @ B) - torch.trace(B @ A)) < 1e-4
# 4) Gaussian score
x = torch.tensor(0.4, requires_grad=True); D.Normal(1.5, 0.7).log_prob(x).backward()
assert abs(x.grad + (0.4 - 1.5) / 0.49) < 1e-5
print("ok")
```

## 13. Summary

| Tool | In one sentence | Equation | Typical use |
|---|---|---|---|
| Marginalization, Bayes | The marginal requires integrating out the latent, which is hard; posterior = likelihood × prior / evidence | [Eq. (2)](#eq-2), [Eq. (4)](#eq-4) | The difficulty of latent-variable models; the diffusion posterior |
| Linearity of expectation | Holds for any variables; adding variances requires uncorrelatedness | [Eq. (5)](#eq-5), [Eq. (7)](#eq-7) | Pulling out constants and splitting sums in derivations |
| Conditional expectation | The optimum of MSE | [Eq. (9)](#eq-9) | Why diffusion and flow matching are trained with MSE |
| Monte Carlo | A sample average replaces the integral; the error falls with the square root of the sample size | [Eq. (10)](#eq-10) | Mini-batch losses; random time-step sampling |
| Reparameterization | A sample = a scaled and shifted standard noise | [Eq. (14)](#eq-14) | VAE, diffusion noising |
| Adding independent Gaussians | Variances add, still Gaussian | [Eq. (15)](#eq-15) | The closed-form one-step noising of DDPM |
| Completing the square | Precisions add, the mean is precision-weighted | [Eq. (16)](#eq-16) | The diffusion posterior |
| Change of variables | Divide the density by the Jacobian determinant | [Eq. (17)](#eq-17) | Normalizing flows; the continuity equation |
| KL divergence | Nonnegative, asymmetric; forward covers modes, reverse locks onto one | [Eq. (20)](#eq-20)–[(23)](#eq-23) | VAE regularization term; DMD |
| Maximum likelihood | Equivalent to minimizing forward KL; MSE, BCE and CE are all negative log-likelihoods | [Eq. (26)](#eq-26) | Almost every training objective |
| ELBO | Log-likelihood = ELBO + KL between the approximate and true posterior | [Eq. (28)](#eq-28), [Eq. (29)](#eq-29) | Training objectives of VAEs and diffusion models |
| Score, Tweedie | Noise prediction times $$-1/\sigma_t$$ is the score | [Eq. (30)](#eq-30)–[(34)](#eq-34) | The score view of diffusion; Langevin, SDEs |
| Euler, Heun | First- and second-order ODE solvers | [Eq. (36)](#eq-36), [Eq. (37)](#eq-37) | Samplers for DDIM and flow matching |
| Expectation of a quadratic form | The expectation of a centered quadratic form is tr(AΣ) | [Eq. (40)](#eq-40) | Deriving the Gaussian KL |
| SVD | The best low-rank approximation | [Eq. (41)](#eq-41) | LoRA |

## 14. Self-check

1. The density of the one-dimensional Gaussian $$\mathcal{N}(0, 0.1^2)$$ at 0 is about 3.99, which is greater than 1. Does this contradict "a probability cannot exceed 1"?
2. When does $$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$$ hold? Which condition does DDPM use when it merges multiple noising steps into one?
3. If we train a network with MSE to predict $$x_0$$ from $$x_t$$, what does it output at the optimum? Why does the output become blurry where there is uncertainty?
4. What problem does the reparameterization $$x = \mu + \sigma\epsilon$$ solve? What happens to the gradient if we directly call "sample from $$\mathcal{N}(\mu, \sigma^2)$$"?
5. Let $$z \sim \mathcal{N}(0, 1)$$ and $$x = 3z$$. Write the density of $$x$$ using the change-of-variables formula, and explain why we divide by 3.
6. Why are minimizing the cross-entropy and minimizing $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ equivalent?
7. When we fit a bimodal distribution with a single Gaussian, what do the forward-KL and reverse-KL solutions look like? Which one corresponds to maximum likelihood?
8. By how much do the ELBO and $$\log p_\theta(x)$$ differ? When are they equal?
9. Why does the score $$\nabla_x \log p(x)$$ not need the normalizing constant? For $$\mathcal{N}(\mu, \sigma^2 I)$$, where does the score point?
10. By Tweedie's formula, what is the relation between the noise-prediction network $$\epsilon_\theta(x_t, t)$$ and the score?
11. What are the orders of the Euler and Heun methods? When the number of steps goes from 16 to 32, by roughly what factor does each one's error shrink?
12. Does $$\operatorname{tr}(ABC) = \operatorname{tr}(BCA)$$ always hold? What about $$\operatorname{tr}(ABC) = \operatorname{tr}(ACB)$$?

<details markdown="1">
<summary>Answers</summary>

1. No. A density is not a probability; a probability is the integral of the density over an interval ([Eq. (1)](#eq-1)). The curve of $$\mathcal{N}(0, 0.1^2)$$ is tall and narrow, and the total area under the curve is still 1.
2. It holds when the two variables are uncorrelated ([Eq. (7)](#eq-7)); independence is a sufficient condition. The noise added at each DDPM step is independent, so the variances can be added directly, and together with "the sum of independent Gaussians is Gaussian" ([Eq. (15)](#eq-15)), multiple noising steps merge into one.
3. It outputs the conditional expectation $$\mathbb{E}[x_0 \mid x_t]$$ ([Eq. (9)](#eq-9)). When one $$x_t$$ could have come from several different $$x_0$$, the conditional expectation is their weighted average, and an averaged image is blurry. In the example from the background, the optimal prediction at $$x_t = 0.5$$ is 0.964, not either of $$\pm 1$$.
4. The sampling step itself is not differentiable, so gradients cannot flow back to $$\mu$$ and $$\sigma$$. After rewriting it as a differentiable transformation of a fixed noise $$\epsilon$$, $$\partial x / \partial \mu = 1$$ and $$\partial x / \partial \sigma = \epsilon$$, and gradients can backpropagate normally ([Eq. (14)](#eq-14); see [the neural network basics post, Section 5](/deep-learning/en/nn-basics/#5-backpropagation-and-autograd)).
5. $$p_x(x) = \varphi(x/3) / 3$$, that is, $$\mathcal{N}(0, 9)$$. The transformation stretches lengths by a factor of 3, the same probability is spread over an interval 3 times as wide, and so the density must be divided by 3 ([Eq. (17)](#eq-17)).
6. By [Eq. (20)](#eq-20), $$\mathrm{KL}(p \Vert q) = H(p, q) - H(p)$$, and $$H(p_{\text{data}})$$ is determined only by the data and does not depend on the parameters, so the two have the same optimal parameters. Maximum likelihood is also equivalent to them ([Eq. (26)](#eq-26)).
7. Forward KL requires $$q$$ to cover all regions of $$p$$, and the solution is a wide Gaussian spanning both peaks; reverse KL allows $$q$$ to ignore part of $$p$$, and the solution is a narrow Gaussian sticking to one of the peaks. Maximum likelihood corresponds to the forward KL.
8. They differ by $$\mathrm{KL}\big(q(z) \Vert p_\theta(z \mid x)\big)$$ ([Eq. (28)](#eq-28)). KL is nonnegative, so the ELBO is a lower bound; when $$q$$ equals the true posterior the KL is 0, and the two are equal.
9. $$\log p = \log \tilde p - \log Z$$, and $$Z$$ does not depend on $$x$$, so it disappears after differentiating with respect to $$x$$. The score of a Gaussian is $$-(x - \mu)/\sigma^2$$, which points from $$x$$ back toward the mean and is larger the farther from the mean.
10. $$\nabla_{x_t} \log p_t(x_t) \approx -\epsilon_\theta(x_t, t) / \sigma_t$$ ([Eq. (34)](#eq-34)): the noise prediction times $$-1/\sigma_t$$ is the score.
11. Euler is first order and Heun is second order. When the number of steps doubles and the step size is halved, the Euler error becomes about 1/2 and the Heun error about 1/4.
12. The first always holds, since the trace is invariant under cyclic permutations; the second does not hold in general, because $$ACB$$ is not a cyclic permutation of $$ABC$$.

</details>

## 15. Key takeaways

- The density of a continuous variable is not a probability and can be larger than 1; the probability of taking one exact value is 0, but the density is generally not 0.
- Linearity of expectation holds for any variables; adding variances directly requires the two variables to be uncorrelated ([Eq. (7)](#eq-7)).
- A network trained with MSE learns the conditional expectation ([Eq. (9)](#eq-9)), so the noise prediction of a diffusion model is an "average noise".
- The three core properties of the Gaussian: reparameterization, variances add when independent Gaussians are added, and a Gaussian prior times a Gaussian likelihood is still Gaussian (completing the square).
- Under a change of variables, the density is divided by the absolute value of the Jacobian determinant ([Eq. (17)](#eq-17)).
- Minimizing cross-entropy, minimizing forward KL and maximum likelihood are equivalent; forward KL covers all peaks, and reverse KL locks onto one peak.
- The log-likelihood equals the ELBO plus a nonnegative KL ([Eq. (28)](#eq-28)), with equality when the approximate posterior equals the true posterior.
- The score does not depend on the normalizing constant; by Tweedie's formula, the noise-prediction network times $$-1/\sigma_t$$ is the score ([Eq. (34)](#eq-34)).
- Euler is first order and Heun is second order; when the number of steps doubles, the errors are halved and quartered, respectively.
- $$\operatorname{tr}(AB) = \operatorname{tr}(BA)$$ always holds; with three matrices only cyclic permutations are allowed.
- Pitfall: the second parameter of `torch.distributions.Normal(mu, sigma)` is the standard deviation, whereas the second parameter of $$\mathcal{N}(\mu, \sigma^2)$$ is the variance; the score is the gradient with respect to the data $$x$$, not the parameters.

