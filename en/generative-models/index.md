---
date: 2026-11-04 21:51:00 -0800
tags: [VAE, GAN, Diffusion]
keywords: >-
  generative models, density estimation, maximum likelihood, KL divergence, taxonomy of generative models, explicit density, implicit density, autoregressive model, FVBN, PixelRNN, PixelCNN, masked convolution, blind spot, normalizing flow, AutoEncoder, reconstruction loss, binary cross-entropy, PCA, VAE, GAN, diffusion.
summary: >-
  The first post in the generative models series: what a generative model learns (the data distribution, maximum likelihood and KL divergence), and a taxonomy of autoregressive models, normalizing flows, VAEs, GANs, diffusion and flow matching by explicit density, implicit density and learned vector fields. It then covers autoregressive models with exact likelihoods, from the chain rule to PixelCNN's masked convolution, with code and an experiment on binarized FashionMNIST, and ends with the AutoEncoder, why it cannot generate, and how that leads to the VAE.
layout: note
lang: en
title: "Generative models: a taxonomy, autoregressive models and autoencoders"
description: "What generative models learn (maximum likelihood and KL), a taxonomy comparing autoregressive models, normalizing flows, VAE, GAN, diffusion and flow matching, PixelRNN and PixelCNN with masked convolution code and an experiment, and the AutoEncoder as the bridge to VAE."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig svg .lane{font-size:14px;font-weight:600}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.sd-img{margin:1.2em 0;text-align:center}
.sd-img img{max-width:100%;height:auto;border:1px solid #eaecf0;border-radius:6px}
.sd-img figcaption{color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Generative models: a taxonomy, autoregressive models and autoencoders

A **generative model** learns the distribution of a set of training data. Once it has learned that distribution, we can sample from it and get new data that is not in the training set but looks like it belongs to the same "kind" as the training data. The VAE, GAN, diffusion models and flow matching later in this series, and LLMs that predict the next token, are all generative models.

This is the first post in the generative models series. It first explains what a generative model learns and how to tell whether it has learned it well ([Section 1](#1-background)), and then puts the main families of generative models side by side to classify and compare them ([Section 3](#3-a-taxonomy-of-generative-models)). After that it covers in detail the first family, which can compute the likelihood exactly: the autoregressive models PixelRNN and PixelCNN, with code and an experiment ([Section 4](#4-autoregressive-models-pixelrnn-and-pixelcnn)). Finally it introduces the AutoEncoder and explains why it cannot be used to generate directly, which leads to the VAE in the next post ([Section 5](#5-autoencoder-a-bridge-from-compression-to-generation)).

## References

The taxonomy and the PixelRNN / PixelCNN parts mainly follow the generative models lecture of Stanford CS231n [1] and Goodfellow's GAN tutorial [2]; for the details of PixelCNN see the original papers [3][4][5]; the AutoEncoder part follows [6][7][8]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Stanford CS231n Lecture 12: Generative Models**: [video (starting from the part before VAE)](https://youtu.be/5WoItGTWV54?t=26m32s), [slides](http://cs231n.stanford.edu/slides/2021/lecture_12.pdf). Several figures in Sections 2, 4 and 5 of this post come from these slides.
- <a id="ref-2"></a>**[2] The taxonomy of generative models**: Goodfellow. *NIPS 2016 Tutorial: Generative Adversarial Networks*. [arxiv.org/abs/1701.00160](https://arxiv.org/abs/1701.00160). The explicit / implicit density taxonomy tree in Section 3 comes from here.
- <a id="ref-3"></a>**[3] PixelRNN and PixelCNN**: van den Oord, Kalchbrenner, Kavukcuoglu. *Pixel Recurrent Neural Networks*. ICML 2016. [arxiv.org/abs/1601.06759](https://arxiv.org/abs/1601.06759). The A / B masks of masked convolution come from this paper.
- <a id="ref-4"></a>**[4] Gated PixelCNN**: van den Oord et al. *Conditional Image Generation with PixelCNN Decoders*. NeurIPS 2016. [arxiv.org/abs/1606.05328](https://arxiv.org/abs/1606.05328). Fixes the blind spot problem and adds conditioning.
- <a id="ref-5"></a>**[5] PixelCNN++**: Salimans et al. *PixelCNN++: Improving the PixelCNN with Discretized Logistic Mixture Likelihood and Other Modifications*. ICLR 2017. [arxiv.org/abs/1701.05517](https://arxiv.org/abs/1701.05517).
- <a id="ref-6"></a>**[6] AutoEncoder and PCA**: Toronto CSC 411 (Fall 2018), Lecture 12 [slides](http://www.cs.toronto.edu/~rgrosse/courses/csc411_f18/slides/lec12-slides.pdf), [course page](http://www.cs.toronto.edu/~rgrosse/courses/csc411_f18/). The two reconstruction losses in [Section 5.2](#52-reconstruction-loss) follow this lecture.
- <a id="ref-7"></a>**[7] Deep AutoEncoder**: Hinton, Salakhutdinov. *Reducing the Dimensionality of Data with Neural Networks*. Science 2006. [doi.org/10.1126/science.1127647](https://doi.org/10.1126/science.1127647). The comparison figure with PCA in [Section 5.3](#53-relation-to-pca) comes from this paper.
- <a id="ref-8"></a>**[8] A blog that illustrates AutoEncoders**: Naresh Nagabushan. *A Wizard's Guide to Adversarial Autoencoders: Part 1, Autoencoder?* [towardsdatascience.com](https://towardsdatascience.com/a-wizards-guide-to-adversarial-autoencoders-part-1-autoencoder-d9a5f8795af4); another post by the same author, [Auto-Encoder: What Is It? And What Is It Used For?](https://towardsdatascience.com/auto-encoder-what-is-it-and-what-is-it-used-for-part-1-3e5c6f017726). The structure diagrams in [Section 5.1](#51-structure-encoder-and-decoder) come from here.
- <a id="ref-9"></a>**[9] Normalizing flow**: Dinh, Sohl-Dickstein, Bengio. *Density Estimation using Real NVP*. ICLR 2017. [arxiv.org/abs/1605.08803](https://arxiv.org/abs/1605.08803); Kingma, Dhariwal. *Glow*. NeurIPS 2018. [arxiv.org/abs/1807.03039](https://arxiv.org/abs/1807.03039).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| [1](#1-background) | Background: generative models learn a distribution, how to tell whether it is learned well (maximum likelihood and KL divergence), and which problem each later family addresses | Maximum likelihood is equivalent to minimizing $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ |
| [2](#2-notation) | Notation | |
| [3](#3-a-taxonomy-of-generative-models) | Taxonomy: explicit density (exact / approximate), implicit density, learned vector fields; a comparison of the methods | Each family trades off "can the likelihood be computed" against "is sampling fast" |
| [4](#4-autoregressive-models-pixelrnn-and-pixelcnn) | Autoregressive models: the chain rule, PixelRNN, masked convolution in PixelCNN, code and an experiment | Exact likelihood; training is parallel and generation is serial |
| [5](#5-autoencoder-a-bridge-from-compression-to-generation) | AutoEncoder: structure, reconstruction loss, the relation to PCA, why it cannot generate directly | The latent distribution is not constrained, which leads to the VAE |
| [6](#6-generative-model-posts-on-this-site) | A guide to the generative model posts on this site | |
| [7](#7-summary)–[9](#9-key-takeaways) | Summary, self-check, key takeaways | |

### Prerequisites

| Topic | Where it is used | Detailed explanation |
|---|---|---|
| Conditional probability, the chain rule | The factorization in [Section 4](#4-autoregressive-models-pixelrnn-and-pixelcnn) | [The math foundations post, Section 3.2](/deep-learning/en/math-foundation/#32-joint-marginal-and-conditional-distributions) |
| Maximum likelihood, KL divergence | The training objective in [Section 1](#1-background) | [The math foundations post, Section 8](/deep-learning/en/math-foundation/#8-maximum-likelihood-estimation), [Section 7.2](/deep-learning/en/math-foundation/#72-kl-divergence) |
| Convolution, cross-entropy, BCE | PixelCNN in [Section 4](#4-autoregressive-models-pixelrnn-and-pixelcnn), the reconstruction loss in [Section 5](#5-autoencoder-a-bridge-from-compression-to-generation) | [The neural network basics post, Section 9](/deep-learning/en/nn-basics/#9-convolutional-neural-networks), [Section 4.3](/deep-learning/en/nn-basics/#43-bce-and-regression-losses) |


## 1. Background

A classification model learns $$p(y \mid x)$$: given an image, it says what the image is. A generative model learns $$p(x)$$ itself: which images are "common" and which are "impossible", and then we sample from it. The simplest case is a binary image with only two pixels: there are only 4 possible images, so $$p(x)$$ is just 4 probabilities.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 250" role="img" aria-label="The data distribution on two-pixel binary images, an independent-pixel model and an autoregressive model">
  <g font-size="12">
    <text x="130" y="22" text-anchor="middle" class="lane">Data distribution p_data</text>
    <text x="380" y="22" text-anchor="middle" class="lane">Independent pixels</text>
    <text x="630" y="22" text-anchor="middle" class="lane">Autoregressive p(x₁) p(x₂ | x₁)</text>
  </g>
  <g fill="#2a6fdb">
    <rect x="45" y="70" width="34" height="120"/><rect x="95" y="160" width="34" height="30"/><rect x="145" y="160" width="34" height="30"/><rect x="195" y="70" width="34" height="120"/>
  </g>
  <g fill="#e0662b">
    <rect x="295" y="115" width="34" height="75"/><rect x="345" y="115" width="34" height="75"/><rect x="395" y="115" width="34" height="75"/><rect x="445" y="115" width="34" height="75"/>
  </g>
  <g fill="#12b76a">
    <rect x="545" y="70" width="34" height="120"/><rect x="595" y="160" width="34" height="30"/><rect x="645" y="160" width="34" height="30"/><rect x="695" y="70" width="34" height="120"/>
  </g>
  <g stroke="#98a2b3"><path d="M35,190 L240,190"/><path d="M285,190 L490,190"/><path d="M535,190 L740,190"/></g>
  <g text-anchor="middle" class="sm">
    <text x="62" y="62">0.4</text><text x="112" y="152">0.1</text><text x="162" y="152">0.1</text><text x="212" y="62">0.4</text>
    <text x="312" y="107">0.25</text><text x="362" y="107">0.25</text><text x="412" y="107">0.25</text><text x="462" y="107">0.25</text>
    <text x="562" y="62">0.4</text><text x="612" y="152">0.1</text><text x="662" y="152">0.1</text><text x="712" y="62">0.4</text>
  </g>
  <g text-anchor="middle" font-family="Menlo,monospace" font-size="11">
    <text x="62" y="206">00</text><text x="112" y="206">01</text><text x="162" y="206">10</text><text x="212" y="206">11</text>
    <text x="312" y="206">00</text><text x="362" y="206">01</text><text x="412" y="206">10</text><text x="462" y="206">11</text>
    <text x="562" y="206">00</text><text x="612" y="206">01</text><text x="662" y="206">10</text><text x="712" y="206">11</text>
  </g>
  <g text-anchor="middle" class="sm">
    <text x="137" y="232">The two pixels usually match</text>
    <text x="387" y="232">NLL 1.386: misses that pixels match</text>
    <text x="637" y="232">NLL 1.194: matches the data exactly</text>
  </g>
</svg>
<figcaption>Two-pixel binary images (the horizontal axis is x₁x₂). In the data the two pixels usually match. Learning only the probability that each pixel is 1 (middle) makes all 4 images equally likely; learning one more factor p(x₂ | x₁) with the chain rule (right) recovers the data distribution exactly.</figcaption>
</figure>

Given training data drawn from some unknown distribution $$p_{\text{data}}$$, a generative model learns a distribution $$p_\theta$$ that is as close to $$p_{\text{data}}$$ as possible [[1]](#ref-1). Once it has learned this, sampling from $$p_\theta$$ gives new data.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/cs231n-pdata-pmodel.png" alt="A generative model: learn a distribution p_model that is close to the distribution of the training data">
<figcaption>On the left is the training data, which comes from p_data; on the right are samples generated by the model, which come from p_model (that is, p_θ in this post). A generative model wants the two to look like the same distribution. Source: CS231n [1].</figcaption>
</figure>

**How to measure "close".** The most common choice is **maximum likelihood estimation** (MLE, see [the math foundations post, Section 8](/deep-learning/en/math-foundation/#8-maximum-likelihood-estimation)): choose the parameters that make the training data most probable:

<span id="eq-1"></span>

$$
\theta^* = \arg\max_\theta \sum_{j=1}^{N}\log p_\theta\big(x^{(j)}\big). \tag{1}
$$

With enough data, this is equivalent to minimizing the **KL divergence** from the true distribution to the model distribution (a measure of how far apart two distributions are, see [the math foundations post, Section 7.2](/deep-learning/en/math-foundation/#72-kl-divergence)):

<span id="eq-2"></span>

$$
\arg\max_\theta\ \mathbb{E}_{x\sim p_{\text{data}}}\big[\log p_\theta(x)\big] = \arg\min_\theta\ \mathrm{KL}\big(p_{\text{data}} \,\Vert\, p_\theta\big). \tag{2}
$$

So "making the model give the training data higher probability" and "making the model distribution close to the data distribution" are the same thing. All the explicit-density models that follow (autoregressive models, VAE, diffusion models) are, at heart, optimizing [Eq. (1)](#eq-1) or a lower bound of it.

**Where the difficulty lies.** Take a 28×28 binary image: it has $$2^{784}$$ possible values, so we cannot store a separate probability for each one. A generative model has to represent this distribution with a network that has finitely many parameters, and it has to satisfy two requirements:

1. **Trainable**: we can compute $$\log p_\theta(x)$$ (or an approximation of it, or its gradient); otherwise [Eq. (1)](#eq-1) cannot be optimized;
2. **Samplable**: we can efficiently draw new samples from $$p_\theta$$.

Different generative models make different trade-offs between these two requirements. The next section classifies them from this angle.

Besides sampling, generative models have two other common uses: **density estimation** (judging whether a sample is "common" under the data distribution, for example for anomaly detection) and **representation learning** (a trained latent can be used as a feature for downstream tasks).

**What you should know after this section.** A generative model learns $$p_{\text{data}}$$, is trained by maximum likelihood, and needs to be able to compute $$\log p_\theta(x)$$ and to sample efficiently. The families that follow differ in how they trade off these two requirements, and each one tries to fix a problem left by the previous one:

- **Autoregressive models** ([Section 4](#4-autoregressive-models-pixelrnn-and-pixelcnn)) use the chain rule to split the likelihood into exactly computable conditionals. They solve "how do we compute the likelihood", at the price of serial, slow sampling;
- The **AutoEncoder** ([Section 5](#5-autoencoder-a-bridge-from-compression-to-generation)) cannot sample by itself, but its latent leads to the **VAE**, which approximates the likelihood with the ELBO (see [the math foundations post, Section 9.2](/deep-learning/en/math-foundation/#92-the-evidence-lower-bound-elbo)) and gets sampling in one forward pass;
- **GAN** does not write down $$p(x)$$ at all and uses adversarial training to get a generator that samples fast;
- **Diffusion models** and **flow matching** trade multi-step sampling for stable training and high-quality samples.

[Section 3](#3-a-taxonomy-of-generative-models) puts them side by side in one taxonomy, and [Section 6](#6-generative-model-posts-on-this-site) is a guide to the individual posts.

### 1.1 Worked example: what maximum likelihood compares

In the data of the two-pixel figure above, 00 and 11 account for 40% each, and 01 and 10 for 10% each. We compare two models using the average negative log-likelihood (NLL, [Eq. (1)](#eq-1) negated and divided by the number of samples):

- **Independent pixels**: the probability that each pixel is 1 is 0.5, so every image has probability 0.25, and NLL $$= -\ln 0.25 = 1.386$$ nats. Half of the samples drawn from it are 01 or 10, which are rare in the data.
- **Autoregressive**: $$p(x_1 = 1) = 0.5$$, $$p(x_2 = 1 \mid x_1 = 0) = 0.2$$ and $$p(x_2 = 1 \mid x_1 = 1) = 0.8$$, so $$p(00) = 0.5 \times 0.8 = 0.4$$, which matches the data. NLL $$= -(2 \times 0.4\ln 0.4 + 2 \times 0.1\ln 0.1) = 1.194$$ nats, which equals the entropy of the data distribution itself and cannot go any lower.

The lower the NLL, the closer the model is to the data distribution ([Eq. (2)](#eq-2)). [Section 4.5](#45-experiment-binarized-fashionmnist) does the same thing on images of 784 pixels: the difference between the independent-pixel baseline and PixelCNN is whether the model learns the dependencies between pixels.

## 2. Notation

| Symbol | Meaning | Code variable | Shape (the experiment in [Section 4.5](#45-experiment-binarized-fashionmnist)) |
|---|---|---|---|
| $$x = (x_1, \dots, x_n)$$ | A data sample, for example the $$n$$ pixels of an image | `x` | `[B, 1, 28, 28]`, $$n = 784$$ |
| $$x^{(j)}$$, $$N$$ | The $$j$$-th training sample, the number of training samples | — | — |
| $$p_{\text{data}}(x)$$ | The true data distribution, seen only through the training samples | — | — |
| $$p_\theta(x)$$ | The distribution represented by the model, with parameters $$\theta$$ | `model` | — |
| $$x_{<i}$$ | All pixels before pixel $$i$$, $$(x_1, \dots, x_{i-1})$$ | — | — |
| $$p(x_i = 1 \mid x_{<i})$$ | The conditional probability predicted by PixelCNN | `torch.sigmoid(model(x))` | `[B, 1, 28, 28]` |
| $$z$$ | The latent: the code of an AutoEncoder, the latent of a VAE | — | 2-dimensional in the MLP AutoEncoder of Section 5.1 |
| $$f_\phi$$, $$g_\theta$$ | The encoder and decoder of an AutoEncoder | — | — |
| $$\hat x$$ | The reconstruction | — | Same as $$x$$ |

Here $$B$$ is the batch size. In the text, "Eq. (n)" means the n-th numbered equation of this post.

## 3. A taxonomy of generative models

Goodfellow's tutorial [[2]](#ref-2) splits generative models into two big classes according to whether $$p_\theta(x)$$ is written down explicitly. The figure below adds diffusion models and flow matching, which came later, to the original taxonomy:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" role="img" aria-label="Taxonomy tree of generative models: explicit density (exact, approximate), implicit density, learned vector fields">
  <defs><marker id="ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#667085"/></marker></defs>
  <rect x="300" y="12" width="160" height="38" rx="6" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="380" y="36" text-anchor="middle" class="lane">Generative models</text>
  <rect x="40" y="88" width="250" height="38" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="165" y="112" text-anchor="middle" class="lane">Explicit density: models p(x)</text>
  <rect x="330" y="88" width="180" height="38" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="420" y="112" text-anchor="middle" class="lane">Implicit density</text>
  <rect x="545" y="88" width="195" height="38" rx="6" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="642" y="112" text-anchor="middle" class="lane">Learned vector fields</text>
  <g stroke="#667085" stroke-width="1.4" fill="none" marker-end="url(#ga)">
    <path d="M340,50 L180,86"/><path d="M390,50 L420,86"/><path d="M430,50 L630,86"/>
    <path d="M120,126 L95,166"/><path d="M210,126 L235,166"/><path d="M420,126 L420,166"/><path d="M642,126 L642,166"/>
  </g>
  <rect x="15" y="168" width="160" height="34" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="95" y="190" text-anchor="middle">Exact, tractable</text>
  <rect x="190" y="168" width="110" height="34" rx="6" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="245" y="190" text-anchor="middle">Approx.: bound</text>
  <rect x="345" y="168" width="150" height="34" rx="6" fill="#fff4ec" stroke="#e0662b"/>
  <text x="420" y="190" text-anchor="middle">Adversarial training</text>
  <rect x="555" y="168" width="175" height="34" rx="6" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="642" y="190" text-anchor="middle">Score or velocity field</text>
  <text x="95" y="226" text-anchor="middle">Autoregressive: PixelRNN,</text>
  <text x="95" y="244" text-anchor="middle">PixelCNN, GPT</text>
  <text x="95" y="268" text-anchor="middle">Normalizing flow:</text>
  <text x="95" y="286" text-anchor="middle">RealNVP, Glow</text>
  <text x="245" y="226" text-anchor="middle">VAE (ELBO)</text>
  <text x="245" y="250" text-anchor="middle">DDPM (ELBO)</text>
  <text x="420" y="226" text-anchor="middle">GAN, WGAN,</text>
  <text x="420" y="244" text-anchor="middle">StyleGAN</text>
  <text x="642" y="226" text-anchor="middle">Score SDE (score)</text>
  <text x="642" y="250" text-anchor="middle">Flow matching (velocity)</text>
  <text x="642" y="274" text-anchor="middle">DDPM fits here too</text>
  <text x="380" y="318" text-anchor="middle" class="sm">Section 4 covers autoregressive models (exact, tractable); the other classes are in the posts listed in Section 6</text>
</svg>
<figcaption>Redrawn from Goodfellow's [2] explicit / implicit density taxonomy, with the "learned vector fields" branch added for diffusion models and flow matching. DDPM appears twice because it can be derived either from the ELBO or viewed as learning the score.</figcaption>
</figure>

- **Explicit density, exact**: the model writes down $$p_\theta(x)$$ directly and can compute it exactly.
  - **Autoregressive models** use the chain rule of probability to split $$p(x)$$ into a product of one-dimensional conditional probabilities, and predict each factor with a network. Early on they were called FVBN (Fully Visible Belief Network: "all variables are visible", with no latent); the representatives are PixelRNN and PixelCNN [[3]](#ref-3), and LLMs belong to this class too. See [Section 4](#4-autoregressive-models-pixelrnn-and-pixelcnn).
  - **Normalizing flows** use a chain of **invertible** transformations to turn Gaussian noise $$z$$ into data $$x$$, and compute $$p(x)$$ exactly with the change of variables formula (see [the math foundations post, Section 6](/deep-learning/en/math-foundation/#6-change-of-variables-and-the-jacobian)) [[9]](#ref-9). The price is that every layer must be invertible and its Jacobian determinant must be cheap to compute, which restricts the architecture.
- **Explicit density, approximate**: $$p_\theta(x)$$ can be written down but not computed, so we can only optimize a lower bound of it.
  - **VAE** introduces a latent $$z$$; $$p(x) = \int p(z)\,p(x \mid z)\,dz$$ cannot be integrated, so it maximizes the **evidence lower bound (ELBO)** (see [the math foundations post, Section 9.2](/deep-learning/en/math-foundation/#92-the-evidence-lower-bound-elbo)). See [the VAE post](/deep-learning/en/generative-models-1-vae/).
  - **DDPM** treats each step of "adding noise gradually" as a latent, and its training objective is also the ELBO. See [the diffusion principles post](/deep-learning/en/diffusion-study/).
- **Implicit density**: $$p_\theta(x)$$ is not written down; we only learn a generator that can sample. A **GAN** trains a discriminator and a generator against each other, and the discriminator provides the signal of "does the generated sample look real". See [the GAN post](/deep-learning/en/generative-models-2-gan/).
- **Learned vector fields**: $$p(x)$$ is not represented directly; instead we learn a "direction" that moves noise step by step toward data. Score SDE learns the **score** ($$\nabla_x \log p(x)$$, see [the math foundations post, Section 10](/deep-learning/en/math-foundation/#10-the-score-function)) and flow matching learns a velocity field; generation solves an SDE or an ODE. See [the score SDE post](/deep-learning/en/score-sde/) and [the flow matching post](/deep-learning/en/flow-matching/).

A comparison of the methods:

| Family | Training objective | Can it compute $$p(x)$$? | Sampling speed | Typical problem |
|---|---|---|---|---|
| Autoregressive (PixelCNN, GPT) | Exact maximum likelihood | Yes, exactly | Slow: $$n$$ variables need $$n$$ forward passes | The generation order is imposed by hand, and sampling is serial |
| Normalizing flow | Exact maximum likelihood | Yes, exactly | Fast: one forward pass | The network must be invertible, which limits expressiveness |
| VAE | ELBO (a lower bound of the likelihood) | Only a lower bound | Fast: one forward pass | Samples tend to be blurry |
| GAN | Adversarial (the discriminator's classification loss) | No | Fast: one forward pass | Unstable training, mode collapse |
| Diffusion / score / flow matching | ELBO, denoising or regression of a vector field | Possible through the ODE, but expensive | Slow: tens to thousands of steps, 1–4 steps after distillation | Many sampling steps |

This table can be read as the roadmap of the whole generative models series: VAE and GAN fix the "slow sampling" of autoregressive models, but one gives blurry samples and the other trains unstably; diffusion models trade multi-step sampling for stable training and high-quality samples; and later work such as DDIM and consistency models (see [the DDIM post](/deep-learning/en/ddim/) and [the consistency models post](/deep-learning/consistency-models/)) tries to bring the number of steps back down.

## 4. Autoregressive models: PixelRNN and PixelCNN

Autoregressive models are the most direct explicit-density models: they use the chain rule to split the joint distribution of an image, and every factor is a classification problem, "given the previous pixels, predict the next pixel". This is exactly the same idea as how an LLM predicts the next token (see [the LLM basics post, Section 3.1](/deep-learning/llm-basics/#31-链式法则)).

### 4.1 The chain rule: splitting the joint distribution into conditionals

The probability $$p(x)$$ of an image $$x$$ is the joint probability $$p(x_1, x_2, \dots, x_n)$$ of all its pixels. Arrange the pixels in a fixed order (usually row by row starting from the top left corner, a raster scan); by the product rule of probability (see [the math foundations post, Section 3.2](/deep-learning/en/math-foundation/#32-joint-marginal-and-conditional-distributions)) it can then be written **exactly** as [[1]](#ref-1):

<span id="eq-3"></span>

$$
p(x) = \prod_{i=1}^{n} p\big(x_i \mid x_1, \dots, x_{i-1}\big) = \prod_{i=1}^{n} p\big(x_i \mid x_{<i}\big). \tag{3}
$$

There is no approximation in this step, and any distribution can be written this way. The difficulty is that every conditional distribution $$p(x_i \mid x_{<i})$$ is complicated, so we represent it with a neural network: the input is the previous pixels, and the output is the probability that the $$i$$-th pixel takes each value.

Each conditional distribution is a discrete distribution: for a binary image it is a Bernoulli distribution (the network outputs one probability), and for an 8-bit grayscale image it is a softmax over 256 classes. Therefore

$$
-\log p(x) = \sum_{i=1}^{n} -\log p\big(x_i \mid x_{<i}\big)
$$

is the sum of the cross-entropies of $$n$$ classification problems, which can be trained directly with [Eq. (1)](#eq-1) and gives the **exact** log-likelihood. This is the biggest advantage of autoregressive models over VAE and GAN: the likelihood can be used directly to compare different models.

### 4.2 PixelRNN: remembering earlier pixels with an RNN

The most direct approach is to read the pixels in scan order with an RNN / LSTM (a recurrent neural network: it reads a sequence in order and remembers what it has read with a hidden state; see [the neural network basics post, Section 13.2](/deep-learning/en/nn-basics/#132-rnn)), use the hidden state to remember "all the previous pixels", and then predict the next pixel [[3]](#ref-3).

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/pixelrnn-dependency.png" alt="PixelRNN: starting from the top left corner, an LSTM models the dependency on the earlier pixels">
<figcaption>PixelRNN generates pixels one by one starting from the top left corner (green pixels are already generated, and the arrows are the dependencies), and uses an LSTM to model the dependency on the earlier pixels. Its drawback is that both training and generation are serial and very slow. Source: CS231n [1].</figcaption>
</figure>

The problem is that an RNN has to compute in order: even at training time, when all pixels are known, the hidden state at position $$i$$ must wait for the first $$i-1$$ positions to finish. A 28×28 image needs 784 serial steps, so both training and generation are slow.

### 4.3 PixelCNN: parallel training with masked convolution

PixelCNN [[3]](#ref-3) uses convolution instead (see [the neural network basics post, Section 9](/deep-learning/en/nn-basics/#9-convolutional-neural-networks)): the output at position $$i$$ is computed only from the pixels in a window around it. To satisfy the requirement of [Eq. (3)](#eq-3) that only earlier pixels may be used, the weights of the kernel that correspond to pixels "after the current one" are **fixed to 0**. This is called **masked convolution**.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 220" role="img" aria-label="Two masks for a 5x5 convolution kernel: mask A does not see the center pixel, mask B can see the center pixel">
  <g transform="translate(110,30)">
    <text x="75" y="-8" text-anchor="middle" class="lane">mask A (first layer)</text>
    <g stroke="#98a2b3">
      <rect x="0" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="0" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="30" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="60" width="30" height="30" fill="#fff" stroke="#e0662b" stroke-width="2.5"/><rect x="90" y="60" width="30" height="30" fill="#fff"/><rect x="120" y="60" width="30" height="30" fill="#fff"/>
      <rect x="0" y="90" width="30" height="30" fill="#fff"/><rect x="30" y="90" width="30" height="30" fill="#fff"/><rect x="60" y="90" width="30" height="30" fill="#fff"/><rect x="90" y="90" width="30" height="30" fill="#fff"/><rect x="120" y="90" width="30" height="30" fill="#fff"/>
      <rect x="0" y="120" width="30" height="30" fill="#fff"/><rect x="30" y="120" width="30" height="30" fill="#fff"/><rect x="60" y="120" width="30" height="30" fill="#fff"/><rect x="90" y="120" width="30" height="30" fill="#fff"/><rect x="120" y="120" width="30" height="30" fill="#fff"/>
    </g>
  </g>
  <g transform="translate(330,30)">
    <text x="75" y="-8" text-anchor="middle" class="lane">mask B (later layers)</text>
    <g stroke="#98a2b3">
      <rect x="0" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="0" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="0" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="90" y="30" width="30" height="30" fill="#2a6fdb"/><rect x="120" y="30" width="30" height="30" fill="#2a6fdb"/>
      <rect x="0" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="30" y="60" width="30" height="30" fill="#2a6fdb"/><rect x="60" y="60" width="30" height="30" fill="#2a6fdb" stroke="#e0662b" stroke-width="2.5"/><rect x="90" y="60" width="30" height="30" fill="#fff"/><rect x="120" y="60" width="30" height="30" fill="#fff"/>
      <rect x="0" y="90" width="30" height="30" fill="#fff"/><rect x="30" y="90" width="30" height="30" fill="#fff"/><rect x="60" y="90" width="30" height="30" fill="#fff"/><rect x="90" y="90" width="30" height="30" fill="#fff"/><rect x="120" y="90" width="30" height="30" fill="#fff"/>
      <rect x="0" y="120" width="30" height="30" fill="#fff"/><rect x="30" y="120" width="30" height="30" fill="#fff"/><rect x="60" y="120" width="30" height="30" fill="#fff"/><rect x="90" y="120" width="30" height="30" fill="#fff"/><rect x="120" y="120" width="30" height="30" fill="#fff"/>
    </g>
  </g>
  <g transform="translate(540,60)">
    <rect x="0" y="0" width="18" height="18" fill="#2a6fdb" stroke="#98a2b3"/><text x="26" y="14">Weight kept (1)</text>
    <rect x="0" y="30" width="18" height="18" fill="#fff" stroke="#98a2b3"/><text x="26" y="44">Weight set to 0</text>
    <rect x="0" y="60" width="18" height="18" fill="#fff" stroke="#e0662b" stroke-width="2.5"/><text x="26" y="74">Current pixel (center)</text>
  </g>
  <text x="380" y="210" text-anchor="middle" class="sm">Mask A hides the current pixel in layer 1; later layers' centers hold only earlier pixels, so mask B may use it</text>
</svg>
<figcaption>Two masks for a 5×5 convolution kernel [3]. The center is the current pixel; only the weights in all the rows above it and to its left in the same row are kept.</figcaption>
</figure>

Why two masks: the first layer looks directly at the input image, and if the center weight were not 0, the output would "peek" at the very pixel it is supposed to predict, so the first layer uses **mask A** (the center is also set to 0). After the first layer, the feature at every position contains only information about the pixels before it, so a later layer can look at the center position without leaking anything, and uses **mask B** (the center is kept).

The key benefit of masked convolution is that **training can be parallel**: at training time the whole image is known, so one forward pass computes the conditional probabilities of all $$n$$ positions at once, and each position uses only the true pixels before it (this is the same idea as an LLM using a [causal mask](/deep-learning/llm-basics/#52-因果掩码) during training to compute the losses of all positions in one pass). But **generation is still serial**: the $$i$$-th pixel has to wait until all the earlier pixels have been sampled, so generating a 28×28 image still takes 784 forward passes [[1]](#ref-1).

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/pixelcnn-context-region.png" alt="PixelCNN: modeling dependencies over a context region with masked convolution">
<figcaption>PixelCNN uses convolution over the context region before the current pixel (the gray region, with the red dashed line marking the convolution window) to predict the current pixel (black). Training can be parallel, but generation still goes pixel by pixel. Source: CS231n [1], originally from [3].</figcaption>
</figure>

**The blind spot.** After stacking several layers of mask B convolutions, the receptive field does not cover "all the previous pixels": a triangular region to the upper right of the current pixel can never be seen [[4]](#ref-4). In the check of [Section 4.4](#44-code), there are 406 pixels before position (14, 14), and the 7-layer network actually sees only 159 of them; part of the reason is the limited receptive field and part of it is exactly the blind spot. Gated PixelCNN [[4]](#ref-4) removes the blind spot by splitting the convolution into a vertical and a horizontal branch, and adds gated activations; PixelCNN++ [[5]](#ref-5) further switches the output to a discretized logistic mixture, adds downsampling and skip connections across layers, and improves the likelihood again.

The strengths and weaknesses of PixelRNN and PixelCNN can be summarized as follows [[1]](#ref-1):

| Strengths | Weaknesses | Common improvements |
|---|---|---|
| The likelihood $$p(x)$$ can be computed exactly; the likelihood of the data can be used directly as an evaluation metric; sample quality is decent | Generation is serial and very slow | Gated convolutions, skip connections, discretized logistic loss, multiple scales, training tricks; see Gated PixelCNN [[4]](#ref-4) and PixelCNN++ [[5]](#ref-5) |

### 4.4 Code

#### Minimal version: two pixels

We first write a minimal version with the two-pixel example of [Section 1.1](#11-worked-example-what-maximum-likelihood-compares): estimate the parameters of the two models by counting (this is the maximum likelihood solution of both), then compute the NLL and sample:

```python
import numpy as np

rng = np.random.default_rng(0)
imgs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
data = imgs[rng.choice(4, size=10_000, p=[0.4, 0.1, 0.1, 0.4])]   # training data

# Model 1: independent pixels
p1 = data.mean(0)                                                  # fraction of 1s per pixel
nll_ind = -np.mean(np.log(np.where(data, p1, 1 - p1)).sum(1))

# Model 2: autoregressive, p(x1) p(x2 | x1)
q1 = data[:, 0].mean()
q2 = np.array([data[data[:, 0] == v, 1].mean() for v in (0, 1)])  # p(x2 = 1 | x1 = 0 / 1)
px1 = np.where(data[:, 0], q1, 1 - q1)
px2 = np.where(data[:, 1], q2[data[:, 0]], 1 - q2[data[:, 0]])
nll_ar = -np.mean(np.log(px1 * px2))
print(round(nll_ind, 3), round(nll_ar, 3))                         # about 1.386 and 1.194

x1 = rng.random(1000) < q1                                         # autoregressive sampling
x2 = rng.random(1000) < q2[x1.astype(int)]                         # x1 first, then x2
print(np.mean(x1 == x2))  # about 0.8: the fraction of matching pixels equals the data's
```

With more pixels, the conditional probabilities $$p(x_i \mid x_{<i})$$ can no longer be estimated by counting, so we represent them with a neural network. That is the PixelCNN of [Section 4](#4-autoregressive-models-pixelrnn-and-pixelcnn).

#### PixelCNN

Below is a minimal PixelCNN (the full code is in [code/pixelcnn/](https://github.com/chaowang15/deep-learning/tree/main/code/pixelcnn)). The input is a binary image, and each position outputs one logit, which represents the probability that the pixel is 1.

```python
class MaskedConv2d(nn.Conv2d):
    """mask 'A': hides the current pixel (first layer); mask 'B': can see it (later layers)."""
    def __init__(self, mask_type, *args, **kw):
        super().__init__(*args, **kw)
        kH, kW = self.kernel_size
        mask = torch.ones(kH, kW)
        # current row: zero the center (A) or the center and everything right of it (B)
        mask[kH // 2, kW // 2 + (mask_type == 'B'):] = 0
        mask[kH // 2 + 1:] = 0                          # zero all the rows below
        # [1, 1, kH, kW], broadcast over all input and output channels
        self.register_buffer('mask', mask[None, None])

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride, self.padding)

class PixelCNN(nn.Module):
    def __init__(self, c=64, n_layers=6):
        super().__init__()
        layers = [MaskedConv2d('A', 1, c, 7, padding=3), nn.ReLU()]
        for _ in range(n_layers):
            layers += [MaskedConv2d('B', c, c, 3, padding=1), nn.ReLU()]
        # a 1x1 conv does not mix positions, so it needs no mask
        layers += [nn.Conv2d(c, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # x: [B, 1, H, W], values 0/1
        return self.net(x)                      # [B, 1, H, W] logits: p(x_i = 1 | x_<i)

def nll(model, x):                              # training: one pass gives all conditionals
    return F.binary_cross_entropy_with_logits(model(x), x, reduction='sum') / x.shape[0]

@torch.no_grad()
def sample(model, n, H=28, W=28):               # generation: H*W passes, one pixel at a time
    x = torch.zeros(n, 1, H, W)
    for i in range(H):
        for j in range(W):
            p = torch.sigmoid(model(x)[:, :, i, j])
            x[:, :, i, j] = torch.bernoulli(p)
    return x
```

How the code corresponds to the formulas:

| Formula | Code | Explanation |
|---|---|---|
| $$p(x_i = 1 \mid x_{<i})$$ | `sigmoid(model(x))` | One forward pass gives the conditional probabilities of all positions; position $$(i, j)$$ is `[:, :, i, j]` |
| $$-\log p(x) = \sum_i -\log p(x_i \mid x_{<i})$$ | `nll()` | `binary_cross_entropy_with_logits(..., reduction='sum')`. Each pixel is a Bernoulli distribution, [BCE](/deep-learning/en/nn-basics/#43-bce-and-regression-losses) is its negative log-likelihood, and **summing** over pixels gives the NLL of the whole image |
| Depends only on $$x_{<i}$$ | `weight * mask` | The mask is multiplied in at every forward pass, so masked weights have no effect even if they receive gradients |
| Sampling in the order of [Eq. (3)](#eq-3) | `sample()` | A double loop that takes only the output at position $$(i, j)$$ each time and discards the outputs at all other positions |

A few places where mistakes are easy to make:

- **The first layer must be mask A.** If the first layer also uses mask B, the model can copy the current pixel of the input straight to the output, the training loss quickly drops close to 0, and the samples are pure noise. This is the most common bug when checking a PixelCNN implementation.
- **Check causality with gradients.** Take the gradient of the output at some position with respect to the input; the input pixels with nonzero gradient are the pixels it depends on. The result should be that it depends on no pixel at or after the current one. For the network above ([`check_mask.py`](https://github.com/chaowang15/deep-learning/blob/main/code/pixelcnn/check_mask.py)):

  ```text
  depends on current or later pixels: False
  earlier pixels actually seen: 159 / 406
  ```

- **At generation time, feed in the whole image.** When sampling pixel $$(i, j)$$, the positions after it have not been sampled yet and are 0, but because of the mask they do not affect the output at position $$(i, j)$$, so the whole "half-written" image can be fed into the network directly. The cost is that the whole image is recomputed at every step, which is one of the reasons generation is slow.

### 4.5 Experiment: binarized FashionMNIST

We train the PixelCNN above on binarized FashionMNIST (pixel values above 0.5 become 1, the rest 0): 64 channels, one 7×7 mask A layer and six 3×3 mask B layers, about 230,000 parameters, Adam with learning rate $$10^{-3}$$, batch size 128, 3 epochs, about 12 minutes on a 4-core CPU. As a reference we use the simplest baseline: a Bernoulli distribution with **independent pixels**, $$p(x) = \prod_i p_i^{x_i}(1-p_i)^{1-x_i}$$, where $$p_i$$ is the fraction of training images in which pixel $$i$$ is 1.

| Model | Test NLL (nats / image) | bits / dim |
|---|---|---|
| Independent pixels (baseline) | 383.1 | 0.705 |
| PixelCNN | 111.4 | 0.205 |

**bits / dim** is the NLL converted to base 2 and divided by the number of pixels. It says how many bits on average each pixel needs to be encoded, and it is a common unit for comparing the likelihoods of image generative models.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/pixelcnn_samples.png" alt="Binarized FashionMNIST: real images, samples from the independent-pixel baseline, and samples from PixelCNN">
<figcaption>Row 1: binarized test images. Row 2: samples from the independent-pixel baseline; each pixel is a separate coin flip, giving only a blurry "average outline" plus speckle. Row 3: samples from PixelCNN; they have locally coherent large black and white regions, and some show the outline of a shirt, trousers or a shoe, but the overall structure is often incomplete.</figcaption>
</figure>

A few observations:

- **Conditioning on earlier pixels helps a lot.** The NLL of PixelCNN drops from 383.1 for the baseline to 111.4 nats / image, a reduction of about 70%. Each pixel of the baseline knows only "how likely this position is to be 1 on average", while PixelCNN knows "what has already been drawn to the left and above", so it can continue edges and fill large regions. Likelihoods can be compared directly, which is exactly the advantage of explicit-density models.
- **Samples are locally plausible but globally weak.** This network has only 7 layers, and each pixel actually sees only 159 of the 406 earlier pixels ([Section 4.4](#44-code)); together with the blind spot, it has a hard time capturing global structure such as "this is a complete garment". A deeper network, Gated PixelCNN [[4]](#ref-4) to remove the blind spot, and longer training would all improve it.
- **Generation is slow.** Sampling 16 images of 28×28 takes 784 forward passes and took 12.9 seconds, while computing the training loss for a whole batch with the same network takes only one forward pass. The gap grows with image size: a 256×256 color image has about 200,000 sub-pixels, which means 200,000 forward passes.

### 4.6 Takeaway: the autoregressive idea keeps coming back

The strengths of autoregressive models are an exact likelihood and stable training (it is just classification); the weaknesses are serial sampling that gets slower as the image grows, and the fact that the "order" of the pixels is imposed by hand. This idea shows up again several times later:

- **LLMs** are autoregressive models over text, and the training of GPT is "parallel training, serial generation", just like PixelCNN; see [the LLM basics post](/deep-learning/llm-basics/);
- **The second stage of VQ-VAE** uses an autoregressive model (PixelCNN in the original paper) to learn the distribution of the discrete tokens as the prior for generation; see [the VAE post, Section 7.4](/deep-learning/en/generative-models-1-vae/#74-stage-2-learning-the-prior);
- Running the autoregressive model over latent tokens instead of pixels makes the sequence much shorter, and this is the approach of VQGAN + Transformer and of many later image and video generation models.

## 5. AutoEncoder: a bridge from compression to generation

An AutoEncoder is not a generative model by itself, but it is the starting point for understanding the VAE: the structure of a VAE is an AutoEncoder with a constraint on the latent in the middle. The basics of AutoEncoders (including a runnable small experiment comparing with PCA) are in [the neural network basics post, Section 12.1](/deep-learning/en/nn-basics/#121-autoencoder); here we cover only the parts that matter for generative models.

### 5.1 Structure: encoder and decoder

An AutoEncoder is a network trained so that its output reproduces its input as closely as possible [[8]](#ref-8). It needs no labels, because the training target is the input itself, so it is a kind of unsupervised learning.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/autoencoder-diagram.png" alt="AutoEncoder: the encoder compresses the input into a low-dimensional representation and the decoder reconstructs it">
<figcaption>The Encoder compresses the input (left) into a low-dimensional representation (the small block in the middle), and the Decoder reconstructs the input from it (right). Source: [8].</figcaption>
</figure>

It has two parts:

- **Encoder**: maps the input $$x$$ to a representation $$z$$, usually of much lower dimension, called the **latent** (the code).
- **Decoder**: reconstructs from $$z$$ an output $$\hat x$$ with the same shape as the input.

<span id="eq-4"></span>

$$
z = f_\phi(x), \qquad \hat x = g_\theta(z) = g_\theta\big(f_\phi(x)\big). \tag{4}
$$

Because the dimension of $$z$$ is much smaller than that of $$x$$ (for example 784 → 2 in the figure below), the network cannot simply "copy" the input, and has to learn to keep the most important information in the data.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/mlp-autoencoder-784-2.png" alt="An MLP AutoEncoder: 784 → 1000 → 1000 → 2 → 1000 → 1000 → 784">
<figcaption>An MLP AutoEncoder: a 28×28 image is flattened to 784 dimensions, compressed through two hidden layers of 1000 dimensions to a 2-dimensional latent, and then decoded symmetrically back to 784 dimensions. Source: [8].</figcaption>
</figure>

### 5.2 Reconstruction loss

The training goal is to make $$\hat x$$ as close to $$x$$ as possible. Depending on the type of data, two losses are commonly used [[6]](#ref-6): cross-entropy for binary inputs and squared error for continuous inputs.

**Binary inputs (for example binarized MNIST): cross-entropy (BCE).** The last layer of the decoder uses a sigmoid, and the output $$\hat x_k \in (0, 1)$$ is the probability that the $$k$$-th pixel is 1:

<span id="eq-5"></span>

$$
\ell(x, \hat x) = -\sum_{k}\Big[x_k \log \hat x_k + (1 - x_k)\log(1 - \hat x_k)\Big]. \tag{5}
$$

Term by term: when $$x_k = 1$$ the second term is 0 and the loss is $$-\log \hat x_k$$, which gets smaller the closer $$\hat x_k$$ is to 1; when $$x_k = 0$$ the first term is 0 and the loss is $$-\log(1 - \hat x_k)$$, which gets smaller the closer $$\hat x_k$$ is to 0. The output itself is a continuous probability, and when we need a binary result we apply a threshold (for example, values above 0.5 become 1).

**Continuous inputs: squared error (MSE).** The last layer of the decoder has no activation (a linear output):

<span id="eq-6"></span>

$$
\ell(x, \hat x) = \frac{1}{2}\sum_k (\hat x_k - x_k)^2. \tag{6}
$$

Both losses can be seen as negative log-likelihoods: BCE corresponds to "each pixel follows a Bernoulli distribution with parameter $$\hat x_k$$", and MSE corresponds to "each pixel follows a Gaussian distribution with mean $$\hat x_k$$". This view is very important in the VAE, because it determines the balance between the reconstruction term and the KL term; see [the VAE post, Section 4.2](/deep-learning/en/generative-models-1-vae/#42-computing-the-vae-loss).

### 5.3 Relation to PCA

**PCA** (principal component analysis) projects the data onto the $$k$$ directions of largest variance, and is the classic linear dimensionality reduction method. It can be shown that if the encoder and the decoder of an AutoEncoder are **both linear** and the loss is MSE, then the subspace spanned by its optimal solution is the first $$k$$ principal components of PCA [[6]](#ref-6) (for a numerical check see [the neural network basics post, Section 12.1](/deep-learning/en/nn-basics/#121-autoencoder)). With nonlinear activations added, an AutoEncoder can learn curved low-dimensional structures and reconstructs better at the same dimension:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/autoencoder-vs-pca-mnist.png" alt="Reconstructions on MNIST by a 30-dimensional deep AutoEncoder, logistic PCA and PCA">
<figcaption>Reconstructions on MNIST. From top to bottom: the real images, and the reconstructions by a 30-dimensional deep AutoEncoder, 30-dimensional logistic PCA and 30-dimensional PCA. Compressed to the same 30 dimensions, the deep AutoEncoder's reconstructions are much sharper. Source: [7].</figcaption>
</figure>

Another common use of AutoEncoders in the early days was **pretraining**: first train an AutoEncoder on a large amount of unlabeled data, then throw away the Decoder, attach a classifier to the latent output by the Encoder, and fine-tune with a small amount of labeled data [[1]](#ref-1).

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/encoder-pretraining.png" alt="Initializing a supervised model with a trained Encoder">
<figcaption>The trained Encoder maps the input x to a feature z, a classifier on top predicts the label, and the two are fine-tuned together on the downstream task. Source: CS231n [1].</figcaption>
</figure>

### 5.4 Why a plain AutoEncoder cannot generate directly

An AutoEncoder can reconstruct inputs very well, including inputs outside the training set. But to **generate** new data, we need to pick a latent $$z$$ directly, with no input, and feed it into the Decoder. The problems are:

- Training only requires that "encoding and then decoding reproduces the input", and puts no constraint on the shape of the latent space. The latents of the training data may be squeezed into a few very small regions of the space, with large empty areas between them;
- We do not know what distribution the latent follows, so we cannot sample from it. A randomly chosen $$z$$ will most likely fall in an empty area, the Decoder has never seen such an input, and what it decodes is often not a reasonable image.

In other words, the AutoEncoder learns only the Decoder (which corresponds to $$p(x \mid z)$$) and not the distribution $$p(z)$$ of the latent, so it cannot write down $$p(x)$$ and cannot sample.

The **VAE** adds a constraint on the latent: the distribution of the encoded latents is pulled toward a known prior (the standard Gaussian $$\mathcal{N}(0, I)$$), so at generation time we can sample $$z$$ directly from the standard Gaussian and decode it. To do this, the VAE changes the output of the Encoder into a distribution, and the training objective becomes the ELBO. See the next post, [the VAE post](/deep-learning/en/generative-models-1-vae/), whose [Section 1](/deep-learning/en/generative-models-1-vae/#1-background-the-gaps-in-the-latent-space) uses an example to show the problem with the latent space of a plain AutoEncoder.

## 6. Generative model posts on this site

| Post | Family | What it covers |
|---|---|---|
| [The VAE post](/deep-learning/en/generative-models-1-vae/) | Explicit density (approximate) | The ELBO derivation, reparameterization, code and experiments; VQ-VAE with discrete latents and its autoregressive prior |
| [The GAN post](/deep-learning/en/generative-models-2-gan/) | Implicit density | The value function, the optimal discriminator and JS divergence, DCGAN, WGAN-GP, StyleGAN, VQGAN |
| [The diffusion principles post](/deep-learning/en/diffusion-study/) | Explicit density (approximate) | DDPM forward noising, reverse denoising and the ELBO derivation |
| [The DDPM post](/deep-learning/en/ddpm-from-scratch/) | Explicit density (approximate) | Complete code for the noise schedule, the U-Net, training and sampling, and CFG |
| [The flow matching post](/deep-learning/en/flow-matching/) | Learned vector fields | Regressing a velocity field, straight paths, Reflow |
| [The score SDE post](/deep-learning/en/score-sde/) | Learned vector fields | The score, Langevin sampling, SDEs and the probability flow ODE |
| [The LLM basics post](/deep-learning/llm-basics/) | Autoregressive | Autoregressive models over text: tokenization, the decoder-only Transformer, decoding strategies |

## 7. Summary

| Concept | Formula / method | Conclusion of this post |
|---|---|---|
| Training objective | Maximum likelihood [Eq. (1)](#eq-1), equivalent to minimizing $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ [Eq. (2)](#eq-2) | All explicit-density models optimize it or a lower bound of it |
| Taxonomy | Explicit exact / explicit approximate / implicit / learned vector fields | Each family trades off "can the likelihood be computed" against "is sampling fast" |
| Autoregressive | The chain rule [Eq. (3)](#eq-3), every factor is a classification problem | Exact likelihood; training is parallel (masked convolution) and generation is serial |
| PixelCNN | Mask A in the first layer, mask B afterwards | On binarized FashionMNIST the NLL drops from 383.1 to 111.4 nats / image; has a blind spot |
| AutoEncoder | Encoder + Decoder, BCE or MSE reconstruction [Eq. (5)](#eq-5), [Eq. (6)](#eq-6) | Equivalent to PCA when linear; the latent distribution is not constrained, so it cannot be sampled directly, which leads to the VAE |

## 8. Self-check

1. Why is maximizing the log-likelihood of the training data equivalent to minimizing $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$?
2. In the two-pixel example of the Background, why can the NLL of the independent-pixel model not go below 1.386? Why can the NLL of the autoregressive model not go below 1.194?
3. Does the chain rule [Eq. (3)](#eq-3) make any approximation? Where does the "approximation" of autoregressive models happen?
4. Give one example each of explicit density, implicit density and learned vector fields, and say how they are trained and whether they can compute $$p(x)$$.
5. What happens in training and sampling if the first layer of PixelCNN also uses mask B?
6. Why can PixelCNN be trained in parallel but not generate in parallel?
7. What is the blind spot? How does Gated PixelCNN fix it?
8. What probabilistic assumption does each of the BCE and MSE reconstruction losses correspond to?
9. Why can a plain AutoEncoder not be used directly for generation? What does the VAE change?

<details markdown="1">
<summary>Answers</summary>

1. $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta) = \mathbb{E}_{p_{\text{data}}}[\log p_{\text{data}}] - \mathbb{E}_{p_{\text{data}}}[\log p_\theta]$$. The first term does not depend on $$\theta$$, so minimizing the KL is maximizing $$\mathbb{E}_{p_{\text{data}}}[\log p_\theta]$$; the average log-likelihood of the training data is its Monte Carlo estimate.
2. In the independent model the optimal probability that each pixel is 1 is 0.5, so every image can only have probability 0.25, and the NLL is $$\ln 4 = 1.386$$. The lower bound of the NLL is the entropy of the data distribution itself (reached when the KL is 0), which is 1.194 here; the autoregressive model can represent the data distribution exactly, so it reaches this lower bound.
3. No: any distribution can be factorized exactly this way. The approximation comes from representing each conditional distribution $$p(x_i \mid x_{<i})$$ with a network that has finitely many parameters, and from PixelCNN's limited receptive field and blind spot, which mean it actually uses only part of $$x_{<i}$$.
4. Explicit: PixelCNN (exact maximum likelihood, can compute $$p(x)$$), VAE (maximizes the ELBO, gives only a lower bound). Implicit: GAN (adversarial training, cannot compute $$p(x)$$). Learned vector fields: flow matching (regresses a velocity field; the likelihood can be computed through the ODE, but it is expensive).
5. The first layer can see the current pixel, so the network can copy the input to the output and the training loss quickly approaches 0; but at sampling time the current pixel has not been generated yet (it is 0), the model has never learned real prediction, and the samples are noise.
6. At training time the whole image is known, so one forward pass computes the conditional probabilities of all positions at once; at generation time the $$i$$-th pixel needs the previously sampled pixels as input, so they have to be generated one at a time, and a 28×28 image takes 784 forward passes.
7. After stacking several 3×3 mask B convolutions, a triangular region to the upper right of the current pixel can never enter the receptive field. Gated PixelCNN splits the convolution into a vertical and a horizontal branch: the vertical branch sees all the rows above and the horizontal branch sees the current row to the left, and together they leave no blind spot.
8. BCE corresponds to each pixel following a Bernoulli distribution with parameter $$\hat x_k$$; MSE corresponds to each pixel following a Gaussian distribution with mean $$\hat x_k$$ and fixed variance. Both are negative log-likelihoods.
9. It learns only the mapping from latent to data and not the distribution of the latent: the latents of the training data may be squeezed into a few small regions, so a randomly chosen latent will most likely fall somewhere the Decoder has never seen. The VAE makes the Encoder output a distribution and pulls it toward the standard Gaussian with a KL term, so at generation time we can simply sample from the standard Gaussian.

</details>

## 9. Key takeaways

- A generative model learns a distribution $$p_\theta$$ that approximates the data distribution $$p_{\text{data}}$$. Maximum likelihood [Eq. (1)](#eq-1) is equivalent to minimizing $$\mathrm{KL}(p_{\text{data}} \Vert p_\theta)$$ [Eq. (2)](#eq-2).
- By whether $$p(x)$$ can be written down: explicit exact (autoregressive, normalizing flow), explicit approximate (VAE, DDPM, which optimize the ELBO), implicit (GAN), and learned vector fields (Score SDE, flow matching). The families trade off "can the likelihood be computed" against "is sampling fast".
- Autoregressive models use the chain rule [Eq. (3)](#eq-3) to factorize $$p(x)$$ exactly, and every factor is a classification problem. PixelCNN uses masked convolution (mask A in the first layer, mask B afterwards) to train in parallel, but generation still has to go pixel by pixel.
- An AutoEncoder consists of an Encoder and a Decoder and reconstructs the input with BCE or MSE; the optimal solution of a linear AutoEncoder is PCA. It does not constrain the distribution of the latent, so it cannot generate by sampling directly; the VAE exists to fix exactly this.
