---
date: 2026-11-04 21:52:00 -0800
tags: [VAE, VQ-VAE]
keywords: >-
  VAE, ELBO derivation, reparameterization trick, VAE loss scaling, posterior collapse, Conv-VAE, VQ-VAE, vector quantization, straight-through estimator, codebook, autoregressive prior, VQGAN, FSQ.
summary: >-
  Starting from the limits of the AutoEncoder, we derive the VAE's evidence lower bound (ELBO) with its reconstruction and KL terms, and spell out the three details that turn the ELBO into the actual loss (a one-sample estimate, the coefficient set by the likelihood, summing over pixels). A full PyTorch implementation and a FashionMNIST experiment show posterior collapse when the loss is scaled wrongly. The second half covers VQ-VAE: vector quantization, the codebook and commitment loss, straight-through gradients, the autoregressive prior of the second stage, and follow-ups such as VQ-VAE-2, VQGAN and FSQ.
layout: note
lang: en
title: "VAE and VQ-VAE: from derivation to implementation"
description: "VAE derivation (ELBO, reconstruction and KL terms), how the ELBO becomes the training loss, PyTorch implementation and experiments, Conv-VAE, and VQ-VAE with codebook, straight-through gradients and an autoregressive prior."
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

# VAE and VQ-VAE: from derivation to implementation

VAE stands for Variational AutoEncoder. It improves on the plain AutoEncoder (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-autoencoder)) by making the latent code follow a known distribution, so that the model can both reconstruct its input and sample from this distribution to generate new data. VQ-VAE replaces the continuous Gaussian latent with a discrete codebook, and is the basis of VQGAN (see [the GAN post, Section 5.6](/deep-learning/en/generative-models-2-gan/#56-vqgan)), of the VQ version of Latent Diffusion (see [the LDM post, Section 3](/deep-learning/en/latent-diffusion/#3-the-papers-overall-architecture)), and of many image and video tokenizers.

This post starts from scratch with the problem the VAE solves and the idea behind it ([Section 1](#1-background-from-the-autoencoder-to-the-vae)), then explains mathematically why an Encoder is needed ([Section 3](#3-a-mathematical-primer)), derives the evidence lower bound ELBO (see [the math foundations post, Section 8.2](/deep-learning/en/math-foundation/#82-the-evidence-lower-bound-elbo)) and the final loss ([Section 4](#4-the-vae-derivation)), then gives complete code and experiments ([Section 5](#5-vae-implementation), [Section 6](#6-a-vae-variant-the-convolutional-vae)), and finally covers VQ-VAE in detail ([Section 7](#7-vq-vae-discrete-latents)) and the follow-up work ([Section 8](#8-follow-up-work)).

## References

The derivation mainly follows the original VAE paper [1], Doersch's tutorial [2] and Stanford CS231n [3]; the VQ-VAE part mainly follows the original paper [17]. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] The original VAE paper**: Kingma, Welling. *Auto-Encoding Variational Bayes*. ICLR 2014. [arxiv.org/abs/1312.6114](https://arxiv.org/abs/1312.6114). The ELBO, reparameterization and the closed-form Gaussian KL in Appendix B all come from this paper.
- <a id="ref-2"></a>**[2] The clearest tutorial paper**: Doersch. *Tutorial on Variational Autoencoders*. 2016. [arxiv.org/abs/1606.05908](https://arxiv.org/abs/1606.05908). It is long, but the first half explains the motivation and derivation of the VAE very clearly; the distribution-mapping figure in [Section 1.5](#15-generation-sample-from-the-prior-and-hand-it-to-the-decoder) is its Figure 2.
- <a id="ref-3"></a>**[3] Stanford CS231n Lecture 12**: [video (starting from the VAE part)](https://youtu.be/5WoItGTWV54?t=26m32s), [slides](http://cs231n.stanford.edu/slides/2021/lecture_12.pdf). Several figures in [Section 3](#3-a-mathematical-primer) and [Section 4.5](#45-reparameterization) come from these slides.
- <a id="ref-4"></a>**[4] A video with a very detailed derivation**: Ali Ghodsi, *Deep Learning, Variational Autoencoder*. [YouTube](https://www.youtube.com/watch?v=gErs0bAM63E).
- <a id="ref-5"></a>**[5] A comprehensive blog post**: Lilian Weng. *From Autoencoder to Beta-VAE*. [lilianweng.github.io/posts/2018-08-12-vae/](https://lilianweng.github.io/posts/2018-08-12-vae/). It also covers β-VAE, VQ-VAE and VQ-VAE-2; the flow chart in [Section 4.6](#46-the-final-flow-chart-of-the-vae) comes from here.
- <a id="ref-6"></a>**[6] A tutorial in Chinese**: Zhang Zhenhu, *Variational Autoencoder* (in Chinese). [zhangzhenhu.com](https://www.zhangzhenhu.com/aigc/%E5%8F%98%E5%88%86%E8%87%AA%E7%BC%96%E7%A0%81%E5%99%A8.html). Comprehensive, and it goes on to diffusion models; the derivation in [Section 4.1](#41-deriving-the-vae-and-the-evidence-lower-bound-elbo) follows it in part.
- <a id="ref-7"></a>**[7] An introductory blog post on variational inference**: Eric Jang. *A Beginner's Guide to Variational Methods: Mean-Field Approximation*. [blog.evjang.com](https://blog.evjang.com/2016/08/variational-bayes.html). Shows the derivation of the KL divergence and the ELBO with figures.
- <a id="ref-8"></a>**[8] A blog post**: *The Variational Autoencoder*. [dfdazac.github.io/01-vae.html](https://dfdazac.github.io/01-vae.html).
- <a id="ref-9"></a>**[9] A blog post with many intuitive examples**: Jeremy Jordan. *Variational autoencoders*. [jeremyjordan.me/variational-autoencoders/](https://www.jeremyjordan.me/variational-autoencoders/). The attribute distribution figures in [Section 1.2](#12-the-autoencoder-it-compresses-and-it-reconstructs) and [Section 1.4](#14-the-idea-of-the-vae-represent-attributes-with-distributions-then-pull-the-distributions-toward-a-prior) come from here.
- <a id="ref-10"></a>**[10] A blog post**: *Intuitively Understanding Variational Autoencoders*. [towardsdatascience.com](https://towardsdatascience.com/intuitively-understanding-variational-autoencoders-1bfe67eb5daf). The latent distribution examples in [Section 1.3](#13-why-the-autoencoder-cannot-generate-directly-the-latent-has-gaps) come from here.
- <a id="ref-11"></a>**[11] A blog post**: *A Wizard's Guide to Adversarial Autoencoders, Part 2*. [towardsdatascience.com](https://towardsdatascience.com/a-wizards-guide-to-adversarial-autoencoders-part-2-exploring-latent-space-with-adversarial-2d53a6f8a4f9). A post about GANs whose opening part introduces the principle of the VAE.
- <a id="ref-12"></a>**[12] A tutorial in Chinese**: *An introduction to the variational autoencoder, its derivation and implementation* (in Chinese). [zhuanlan.zhihu.com/p/83865427](https://zhuanlan.zhihu.com/p/83865427). Basically a write-up of the derivation in [4], with somewhat inconsistent notation.
- <a id="ref-13"></a>**[13] Why the reconstruction term is MSE / BCE**: two Q&As on Stack Exchange: [Help understanding reconstruction loss in VAE](https://stats.stackexchange.com/questions/323568/help-understanding-reconstruction-loss-in-variational-autoencoder) and [Why reconstruction term is same to square loss?](https://stats.stackexchange.com/questions/347378/variational-autoencoder-why-reconstruction-term-is-same-to-square-loss). There is also a derivation of the KL between two Gaussians: [KL divergence between two univariate Gaussians](https://stats.stackexchange.com/questions/7440/kl-divergence-between-two-univariate-gaussians).
- <a id="ref-14"></a>**[14] The multivariate Bernoulli distribution**: Dai et al. *Multivariate Bernoulli distribution*. [arxiv.org/abs/1206.1874](https://arxiv.org/abs/1206.1874). For a rigorous treatment of using BCE on grayscale images see Loaiza-Ganem, Cunningham. *The continuous Bernoulli*. NeurIPS 2019. [arxiv.org/abs/1907.06845](https://arxiv.org/abs/1907.06845).
- <a id="ref-15"></a>**[15] Code**: the official PyTorch example [pytorch/examples/vae](https://github.com/pytorch/examples/tree/main/vae), a reproduction of the original VAE paper; the code in [Section 5.2](#52-core-code) comes from here. Another implementation, [LiUzHiAn/VAE-Pytorch](https://github.com/LiUzHiAn/VAE-Pytorch), is almost identical to the official example.
- <a id="ref-16"></a>**[16] A Conv-VAE blog post**: *Building a Convolutional VAE in PyTorch*. [towardsdatascience.com](https://towardsdatascience.com/building-a-convolutional-vae-in-pytorch-a0f54c947f71). The structure diagram in [Section 6](#6-a-vae-variant-the-convolutional-vae) comes from here.
- <a id="ref-17"></a>**[17] The original VQ-VAE paper**: van den Oord, Vinyals, Kavukcuoglu. *Neural Discrete Representation Learning*. NeurIPS 2017. [arxiv.org/abs/1711.00937](https://arxiv.org/abs/1711.00937). Quantization, the three loss terms, straight-through gradients, the PixelCNN prior and the EMA codebook update (in the appendix) all come from this paper.
- <a id="ref-18"></a>**[18] VQ-VAE-2**: Razavi, van den Oord, Vinyals. *Generating Diverse High-Fidelity Images with VQ-VAE-2*. NeurIPS 2019. [arxiv.org/abs/1906.00446](https://arxiv.org/abs/1906.00446).
- <a id="ref-19"></a>**[19] VQGAN**: Esser, Rombach, Ommer. *Taming Transformers for High-Resolution Image Synthesis*. CVPR 2021. [arxiv.org/abs/2012.09841](https://arxiv.org/abs/2012.09841).
- <a id="ref-20"></a>**[20] Later visual tokenizers**: VideoGPT [arxiv.org/abs/2104.10157](https://arxiv.org/abs/2104.10157); MAGVIT-v2 (*Language Model Beats Diffusion: Tokenizer is Key to Visual Generation*) [arxiv.org/abs/2310.05737](https://arxiv.org/abs/2310.05737); FSQ (*Finite Scalar Quantization: VQ-VAE Made Simple*) [arxiv.org/abs/2309.15505](https://arxiv.org/abs/2309.15505).
- <a id="ref-21"></a>**[21] β-VAE**: Higgins et al. *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework*. ICLR 2017. [openreview.net/forum?id=Sy2fzU9gl](https://openreview.net/forum?id=Sy2fzU9gl).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: we want to generate new images; why the AutoEncoder falls short and how the VAE changes it | The Encoder outputs a distribution, a KL term pulls the distributions toward the prior $$\mathcal N(0, I)$$, the gaps in the latent get filled, and generation samples from the prior |
| 2 | Notation | How the formula symbols map to code variables |
| 3 | A mathematical primer: why the integral for $$p(x)$$ cannot be computed | The posterior $$p(z \mid x)$$ cannot be computed either, so we introduce an Encoder $$q_\phi(z \mid x)$$ to approximate it |
| 4 | The ELBO derivation, the reconstruction and KL terms, from the ELBO to the actual loss, the KL by hand, reparameterization | $$\log p_\theta(x) = \mathrm{ELBO} + \mathrm{KL}$$; the reconstruction and KL terms must both be summed per image |
| 5 | A minimal example, code, full training, experiments | A wrongly scaled loss (taking the mean for MSE) leads to posterior collapse |
| 6 | Convolutional VAE | Only the network changes; the loss stays the same |
| 7 | VQ-VAE: discrete latents, the three loss terms, straight-through gradients, the prior, experiments | No KL term; the prior is learned separately in a second stage |
| 8 | Follow-up work: β-VAE, VQ-VAE-2, VQGAN, FSQ, video tokenizers | |
| 9–11 | Summary, self-check, key takeaways | |

### Prerequisites

[Section 1](#1-background-from-the-autoencoder-to-the-vae) only needs to know what a generative model is trying to do, what an AutoEncoder is, and that the KL divergence (see [the math foundations post, Section 6.2](/deep-learning/en/math-foundation/#62-kl-divergence)) is "a measure of how different two distributions are"; the other items are needed only for the derivation and the implementation.

| Topic | Where it is used | Detailed explanation |
|---|---|---|
| What generative models learn, the taxonomy of generative models, FVBN | [Section 1.1](#11-what-we-want-generating-new-images), the starting point in [Section 3](#3-a-mathematical-primer) | [The generative models overview](/deep-learning/en/generative-models/) |
| AutoEncoder | [Section 1](#1-background-from-the-autoencoder-to-the-vae) | [The neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-autoencoder) |
| Jensen's inequality, ELBO | [Section 4.1](#41-deriving-the-vae-and-the-evidence-lower-bound-elbo) | [The math foundations post, Section 8](/deep-learning/en/math-foundation/#8-jensens-inequality-and-the-elbo) |
| Gaussian distribution, KL divergence, KL between two Gaussians | [Section 1.4](#14-the-idea-of-the-vae-represent-attributes-with-distributions-then-pull-the-distributions-toward-a-prior), [Section 4.2](#42-computing-the-vae-loss) | [The math foundations post, Section 6](/deep-learning/en/math-foundation/#6-information-theory-entropy-cross-entropy-and-kl-divergence) |
| Convolution, transposed convolution | [Section 6](#6-a-vae-variant-the-convolutional-vae), [Section 7](#7-vq-vae-discrete-latents) | [The neural network basics post, Section 8](/deep-learning/en/nn-basics/#8-convolutional-neural-networks) |

## 1. Background: from the AutoEncoder to the VAE

### 1.1 What we want: generating new images

Suppose we have tens of thousands of face photos, or the clothing and shoe images of FashionMNIST. We want a model that draws **new** images: images that are not in the training set but look just as real as the ones that are. This is what a generative model does: it learns from the training data the distribution of "what real images look like", and then samples from it. What a generative model learns, why that is hard, and what families of methods exist are covered in [the generative models overview](/deep-learning/en/generative-models/), so we will not repeat them here.

For this post, one point is enough: the distribution of "all real faces" is very complicated, and we do not know how to sample from it directly, but sampling from a simple distribution such as the standard normal is easy. So an ideal generator works like this: **draw a handful of simple random numbers, pass them through a network, and get an image**. The VAE is one way to train such a network.

### 1.2 The AutoEncoder: it compresses and it reconstructs

A natural starting point is the AutoEncoder (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-autoencoder)). It has two parts: the Encoder compresses an image $$x$$ into a much shorter vector $$z$$, called the latent or latent code, and the Decoder reconstructs an image $$\hat x$$ from $$z$$. There is only one training objective: $$\hat x$$ should be as close to $$x$$ as possible. A 28×28 image has 784 pixels, while $$z$$ often has only a few dozen dimensions or even 2, so the network cannot simply "copy" its input; it has to learn to squeeze the most important information into $$z$$.

You can think of $$z$$ as an "attribute sheet" [[9]](#ref-9). Ideally each of its dimensions corresponds to one core attribute of the image, for example smile, skin tone, gender, beard, glasses and hair color, and the Decoder draws the image from this sheet:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/vae-attributes-point.png" alt="An AutoEncoder encodes a face into a set of attribute values and decodes it back">
<figcaption>A plain AutoEncoder: the Encoder encodes a face into a set of fixed attribute values (Smile 0.99, Beard 0.85 and so on), and the Decoder reconstructs it. Source: <a href="#ref-9">[9]</a>.</figcaption>
</figure>

Seen this way, the Decoder already looks a lot like the generator we want: give it a set of attribute values and it draws a face. So can we fill in an arbitrary set of attribute values and have it draw a new face?

### 1.3 Why the AutoEncoder cannot generate directly: the latent has gaps

The trouble is the word "arbitrary". AutoEncoder training only asks that each training image be reconstructed after encoding and decoding; it never says where the latents should lie or what overall shape they should form. As a result, the latents of the training images are often squeezed into a few small regions of the space, separated by large gaps the Decoder has never seen (the generative models overview also discusses this in [Section 5.4](/deep-learning/en/generative-models/#54-why-a-plain-autoencoder-cannot-generate-directly)).

The figure below shows the actual distribution of one latent dimension while a plain AutoEncoder is trained on MNIST [[10]](#ref-10) (a different training run may give a different distribution):

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/ae-latent-histogram.png" alt="How the distribution of one latent dimension of an AutoEncoder changes during training">
<figcaption>Right: how the values of this dimension change with the training step (horizontal axis); early in training they are roughly centered at 0 with more negative values, and later drift increasingly toward negative numbers. Left: histograms at several times; most of the values are squeezed into one small region of negative numbers, leaving large gaps in the range of values. Source: <a href="#ref-10">[10]</a>.</figcaption>
</figure>

Generating by sampling from such a latent runs into two problems:

1. **We do not know where to draw values from.** The latent follows no known distribution; the range and center of each dimension shift during training, so there is nothing to sample from.
2. **A drawn value will probably land in a gap.** Even if we pick a value somewhere in the rough range, it will likely fall between two clusters of codes. The Decoder was never trained there, and what it decodes is usually not a sensible image.

When the latent is two-dimensional we can plot it directly. What we want looks like the left of the figure below: similar inputs are encoded to nearby positions, and the codes of all the data cover one region continuously. A latent like the one on the right, with gaps between the classes, has the problems above:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/latent-good-vs-bad.png" alt="Two kinds of two-dimensional latent distributions compared">
<figcaption>Two-dimensional latents of MNIST, with color showing the class. Left (Good): the classes sit next to each other and together cover a circular region continuously. Right (Bad): the classes are scattered in different directions with gaps between them. Source: <a href="#ref-10">[10]</a>.</figcaption>
</figure>

### 1.4 The idea of the VAE: represent attributes with distributions, then pull the distributions toward a prior

The VAE makes two changes to the AutoEncoder, one for each of the two problems above.

**First change: encode each image as a distribution rather than a point** [[9]](#ref-9). Back to the attribute sheet: an image's smile does not have to be recorded as one exact number; it is better represented by **a range**. An image with an unmistakable smile gets a narrow range; an image with an ambiguous expression gets a wider one.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/vae-smile-point-vs-distribution.png" alt="The smile attribute of four images: a single value and a probability distribution">
<figcaption>The smile attribute of four images. Left column: represented by a single value; right column: represented by a probability distribution, which is narrower the more clearly the image smiles. Source: <a href="#ref-9">[9]</a>.</figcaption>
</figure>

So the Encoder outputs a distribution for each attribute (for example a Gaussian, described by two numbers, a mean and a variance) rather than a value:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/vae-attributes-distribution.png" alt="The Encoder outputs a distribution for each attribute">
<figcaption>The Encoder of a VAE outputs a distribution for each attribute rather than a value. Source: <a href="#ref-9">[9]</a>.</figcaption>
</figure>

During training we draw a random set of attribute values from these distributions, hand them to the Decoder, and still require the decoded image to be close to the original. Since different values drawn from the same distributions must all reconstruct similar images, the Decoder cannot work well only at a few isolated points; it has to give sensible outputs over the whole region each distribution covers:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/vae-attributes-sample-decode.png" alt="Sampling twice from the attribute distributions and decoding each sample">
<figcaption>Sampling twice from the distribution of each attribute (yellow and red) gives two different sets of attribute values, and the decoded images should both be close to the original. Source: <a href="#ref-9">[9]</a>.</figcaption>
</figure>

**Second change: pull every distribution toward the same prior.** The first change alone is not enough: the Encoder is free to place the distributions of different images far apart and shrink their variances, so that they degenerate back into isolated points; the gaps remain, and we still do not know where to sample. So the VAE also fixes a "standard location" shared by all images, the **prior distribution**, chosen to be the standard normal $$\mathcal N(0, I)$$ (mean 0 and variance 1 in every dimension, with the dimensions independent), and adds a term to the loss that penalizes each image's distribution for being far from the prior. "How far" is measured with the KL divergence (a measure of how different two distributions are; see [the math foundations post, Section 6.2](/deep-learning/en/math-foundation/#62-kl-divergence)); the exact form of this term is derived in [Section 4.2](#42-computing-the-vae-loss).

The two requirements pull against each other. Reconstruction wants different images encoded to different places with narrow distributions, otherwise the Decoder cannot tell them apart; the KL term wants every distribution close to $$\mathcal N(0, I)$$. The compromise is that each image's distribution still carries information about that image, but the distributions of different images overlap and together cover the high-probability region of the prior, so the gaps get filled. The figure below compares the two with a one-dimensional latent:

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="One-dimensional latents of an AutoEncoder and a VAE compared">
  <text x="20" y="30" class="lane">AutoEncoder: each image is encoded as a point</text>
  <path d="M80,95 L680,95" stroke="#98a2b3"/>
  <circle cx="150.0" cy="95" r="5" fill="#2a6fdb"/>
  <circle cx="165.0" cy="95" r="5" fill="#2a6fdb"/>
  <circle cx="180.0" cy="95" r="5" fill="#2a6fdb"/>
  <circle cx="340.0" cy="95" r="5" fill="#e0662b"/>
  <circle cx="350.0" cy="95" r="5" fill="#e0662b"/>
  <circle cx="360.0" cy="95" r="5" fill="#e0662b"/>
  <circle cx="540.0" cy="95" r="5" fill="#12b76a"/>
  <circle cx="555.0" cy="95" r="5" fill="#12b76a"/>
  <circle cx="570.0" cy="95" r="5" fill="#12b76a"/>
  <path d="M460.0,67 L460.0,87" stroke="#b42318" stroke-width="1.5"/>
  <text x="460.0" y="61" text-anchor="middle" class="sm" fill="#b42318">z sampled from the prior: lands in a gap, the decoded result is meaningless</text>
  <text x="80.0" y="115" text-anchor="middle" class="sm">-3</text>
  <text x="180.0" y="115" text-anchor="middle" class="sm">-2</text>
  <text x="280.0" y="115" text-anchor="middle" class="sm">-1</text>
  <text x="380.0" y="115" text-anchor="middle" class="sm">0</text>
  <text x="480.0" y="115" text-anchor="middle" class="sm">1</text>
  <text x="580.0" y="115" text-anchor="middle" class="sm">2</text>
  <text x="680.0" y="115" text-anchor="middle" class="sm">3</text>
  <text x="20" y="150" class="lane">VAE: each image becomes a Gaussian q(z | x); the KL term pulls them toward N(0, 1)</text>
  <path d="M80,250 L680,250" stroke="#98a2b3"/>
  <path d="M80.0,249.4 L82.5,249.4 L85.0,249.3 L87.5,249.3 L90.0,249.2 L92.5,249.2 L95.0,249.1 L97.5,249.0 L100.0,249.0 L102.5,248.9 L105.0,248.8 L107.5,248.7 L110.0,248.6 L112.5,248.5 L115.0,248.4 L117.5,248.3 L120.0,248.2 L122.5,248.1 L125.0,248.0 L127.5,247.8 L130.0,247.7 L132.5,247.6 L135.0,247.4 L137.5,247.2 L140.0,247.1 L142.5,246.9 L145.0,246.7 L147.5,246.5 L150.0,246.3 L152.5,246.1 L155.0,245.8 L157.5,245.6 L160.0,245.4 L162.5,245.1 L165.0,244.8 L167.5,244.5 L170.0,244.2 L172.5,243.9 L175.0,243.6 L177.5,243.3 L180.0,242.9 L182.5,242.6 L185.0,242.2 L187.5,241.8 L190.0,241.4 L192.5,241.0 L195.0,240.6 L197.5,240.1 L200.0,239.7 L202.5,239.2 L205.0,238.7 L207.5,238.2 L210.0,237.7 L212.5,237.2 L215.0,236.6 L217.5,236.0 L220.0,235.5 L222.5,234.9 L225.0,234.3 L227.5,233.7 L230.0,233.0 L232.5,232.4 L235.0,231.7 L237.5,231.1 L240.0,230.4 L242.5,229.7 L245.0,229.0 L247.5,228.3 L250.0,227.6 L252.5,226.8 L255.0,226.1 L257.5,225.3 L260.0,224.6 L262.5,223.8 L265.0,223.0 L267.5,222.3 L270.0,221.5 L272.5,220.7 L275.0,219.9 L277.5,219.1 L280.0,218.3 L282.5,217.5 L285.0,216.7 L287.5,215.9 L290.0,215.2 L292.5,214.4 L295.0,213.6 L297.5,212.8 L300.0,212.1 L302.5,211.3 L305.0,210.6 L307.5,209.8 L310.0,209.1 L312.5,208.4 L315.0,207.7 L317.5,207.0 L320.0,206.4 L322.5,205.7 L325.0,205.1 L327.5,204.5 L330.0,203.9 L332.5,203.3 L335.0,202.8 L337.5,202.3 L340.0,201.8 L342.5,201.3 L345.0,200.9 L347.5,200.4 L350.0,200.0 L352.5,199.7 L355.0,199.4 L357.5,199.1 L360.0,198.8 L362.5,198.5 L365.0,198.3 L367.5,198.2 L370.0,198.0 L372.5,197.9 L375.0,197.8 L377.5,197.8 L380.0,197.8 L382.5,197.8 L385.0,197.8 L387.5,197.9 L390.0,198.0 L392.5,198.2 L395.0,198.3 L397.5,198.5 L400.0,198.8 L402.5,199.1 L405.0,199.4 L407.5,199.7 L410.0,200.0 L412.5,200.4 L415.0,200.9 L417.5,201.3 L420.0,201.8 L422.5,202.3 L425.0,202.8 L427.5,203.3 L430.0,203.9 L432.5,204.5 L435.0,205.1 L437.5,205.7 L440.0,206.4 L442.5,207.0 L445.0,207.7 L447.5,208.4 L450.0,209.1 L452.5,209.8 L455.0,210.6 L457.5,211.3 L460.0,212.1 L462.5,212.8 L465.0,213.6 L467.5,214.4 L470.0,215.2 L472.5,215.9 L475.0,216.7 L477.5,217.5 L480.0,218.3 L482.5,219.1 L485.0,219.9 L487.5,220.7 L490.0,221.5 L492.5,222.3 L495.0,223.0 L497.5,223.8 L500.0,224.6 L502.5,225.3 L505.0,226.1 L507.5,226.8 L510.0,227.6 L512.5,228.3 L515.0,229.0 L517.5,229.7 L520.0,230.4 L522.5,231.1 L525.0,231.7 L527.5,232.4 L530.0,233.0 L532.5,233.7 L535.0,234.3 L537.5,234.9 L540.0,235.5 L542.5,236.0 L545.0,236.6 L547.5,237.2 L550.0,237.7 L552.5,238.2 L555.0,238.7 L557.5,239.2 L560.0,239.7 L562.5,240.1 L565.0,240.6 L567.5,241.0 L570.0,241.4 L572.5,241.8 L575.0,242.2 L577.5,242.6 L580.0,242.9 L582.5,243.3 L585.0,243.6 L587.5,243.9 L590.0,244.2 L592.5,244.5 L595.0,244.8 L597.5,245.1 L600.0,245.4 L602.5,245.6 L605.0,245.8 L607.5,246.1 L610.0,246.3 L612.5,246.5 L615.0,246.7 L617.5,246.9 L620.0,247.1 L622.5,247.2 L625.0,247.4 L627.5,247.6 L630.0,247.7 L632.5,247.8 L635.0,248.0 L637.5,248.1 L640.0,248.2 L642.5,248.3 L645.0,248.4 L647.5,248.5 L650.0,248.6 L652.5,248.7 L655.0,248.8 L657.5,248.9 L660.0,249.0 L662.5,249.0 L665.0,249.1 L667.5,249.2 L670.0,249.2 L672.5,249.3 L675.0,249.3 L677.5,249.4 L680.0,249.4" fill="none" stroke="#667085" stroke-dasharray="5 4" stroke-width="1.5"/>
  <path d="M80.0,249.9 L82.5,249.9 L85.0,249.9 L87.5,249.9 L90.0,249.8 L92.5,249.8 L95.0,249.8 L97.5,249.7 L100.0,249.7 L102.5,249.6 L105.0,249.6 L107.5,249.5 L110.0,249.4 L112.5,249.3 L115.0,249.2 L117.5,249.0 L120.0,248.9 L122.5,248.7 L125.0,248.5 L127.5,248.2 L130.0,248.0 L132.5,247.7 L135.0,247.4 L137.5,247.0 L140.0,246.6 L142.5,246.2 L145.0,245.7 L147.5,245.2 L150.0,244.6 L152.5,244.0 L155.0,243.3 L157.5,242.6 L160.0,241.8 L162.5,240.9 L165.0,240.1 L167.5,239.1 L170.0,238.1 L172.5,237.0 L175.0,235.9 L177.5,234.8 L180.0,233.6 L182.5,232.4 L185.0,231.1 L187.5,229.8 L190.0,228.5 L192.5,227.1 L195.0,225.8 L197.5,224.5 L200.0,223.1 L202.5,221.8 L205.0,220.5 L207.5,219.3 L210.0,218.1 L212.5,216.9 L215.0,215.8 L217.5,214.8 L220.0,213.9 L222.5,213.0 L225.0,212.3 L227.5,211.6 L230.0,211.1 L232.5,210.7 L235.0,210.3 L237.5,210.2 L240.0,210.1 L242.5,210.2 L245.0,210.3 L247.5,210.7 L250.0,211.1 L252.5,211.6 L255.0,212.3 L257.5,213.0 L260.0,213.9 L262.5,214.8 L265.0,215.8 L267.5,216.9 L270.0,218.1 L272.5,219.3 L275.0,220.5 L277.5,221.8 L280.0,223.1 L282.5,224.5 L285.0,225.8 L287.5,227.1 L290.0,228.5 L292.5,229.8 L295.0,231.1 L297.5,232.4 L300.0,233.6 L302.5,234.8 L305.0,235.9 L307.5,237.0 L310.0,238.1 L312.5,239.1 L315.0,240.1 L317.5,240.9 L320.0,241.8 L322.5,242.6 L325.0,243.3 L327.5,244.0 L330.0,244.6 L332.5,245.2 L335.0,245.7 L337.5,246.2 L340.0,246.6 L342.5,247.0 L345.0,247.4 L347.5,247.7 L350.0,248.0 L352.5,248.2 L355.0,248.5 L357.5,248.7 L360.0,248.9 L362.5,249.0 L365.0,249.2 L367.5,249.3 L370.0,249.4 L372.5,249.5 L375.0,249.6 L377.5,249.6 L380.0,249.7 L382.5,249.7 L385.0,249.8 L387.5,249.8 L390.0,249.8 L392.5,249.9 L395.0,249.9 L397.5,249.9 L400.0,249.9 L402.5,249.9 L405.0,250.0 L407.5,250.0 L410.0,250.0 L412.5,250.0 L415.0,250.0 L417.5,250.0 L420.0,250.0 L422.5,250.0 L425.0,250.0 L427.5,250.0 L430.0,250.0 L432.5,250.0 L435.0,250.0 L437.5,250.0 L440.0,250.0 L442.5,250.0 L445.0,250.0 L447.5,250.0 L450.0,250.0 L452.5,250.0 L455.0,250.0 L457.5,250.0 L460.0,250.0 L462.5,250.0 L465.0,250.0 L467.5,250.0 L470.0,250.0 L472.5,250.0 L475.0,250.0 L477.5,250.0 L480.0,250.0 L482.5,250.0 L485.0,250.0 L487.5,250.0 L490.0,250.0 L492.5,250.0 L495.0,250.0 L497.5,250.0 L500.0,250.0 L502.5,250.0 L505.0,250.0 L507.5,250.0 L510.0,250.0 L512.5,250.0 L515.0,250.0 L517.5,250.0 L520.0,250.0 L522.5,250.0 L525.0,250.0 L527.5,250.0 L530.0,250.0 L532.5,250.0 L535.0,250.0 L537.5,250.0 L540.0,250.0 L542.5,250.0 L545.0,250.0 L547.5,250.0 L550.0,250.0 L552.5,250.0 L555.0,250.0 L557.5,250.0 L560.0,250.0 L562.5,250.0 L565.0,250.0 L567.5,250.0 L570.0,250.0 L572.5,250.0 L575.0,250.0 L577.5,250.0 L580.0,250.0 L582.5,250.0 L585.0,250.0 L587.5,250.0 L590.0,250.0 L592.5,250.0 L595.0,250.0 L597.5,250.0 L600.0,250.0 L602.5,250.0 L605.0,250.0 L607.5,250.0 L610.0,250.0 L612.5,250.0 L615.0,250.0 L617.5,250.0 L620.0,250.0 L622.5,250.0 L625.0,250.0 L627.5,250.0 L630.0,250.0 L632.5,250.0 L635.0,250.0 L637.5,250.0 L640.0,250.0 L642.5,250.0 L645.0,250.0 L647.5,250.0 L650.0,250.0 L652.5,250.0 L655.0,250.0 L657.5,250.0 L660.0,250.0 L662.5,250.0 L665.0,250.0 L667.5,250.0 L670.0,250.0 L672.5,250.0 L675.0,250.0 L677.5,250.0 L680.0,250.0" fill="#2a6fdb" fill-opacity="0.15" stroke="#2a6fdb" stroke-width="1.5"/>
  <path d="M80.0,250.0 L82.5,250.0 L85.0,250.0 L87.5,249.9 L90.0,249.9 L92.5,249.9 L95.0,249.9 L97.5,249.9 L100.0,249.9 L102.5,249.9 L105.0,249.8 L107.5,249.8 L110.0,249.8 L112.5,249.7 L115.0,249.7 L117.5,249.6 L120.0,249.6 L122.5,249.5 L125.0,249.4 L127.5,249.3 L130.0,249.2 L132.5,249.1 L135.0,249.0 L137.5,248.8 L140.0,248.6 L142.5,248.5 L145.0,248.2 L147.5,248.0 L150.0,247.8 L152.5,247.5 L155.0,247.2 L157.5,246.8 L160.0,246.5 L162.5,246.0 L165.0,245.6 L167.5,245.1 L170.0,244.6 L172.5,244.0 L175.0,243.4 L177.5,242.8 L180.0,242.1 L182.5,241.4 L185.0,240.6 L187.5,239.8 L190.0,238.9 L192.5,238.0 L195.0,237.0 L197.5,236.1 L200.0,235.0 L202.5,234.0 L205.0,232.9 L207.5,231.7 L210.0,230.6 L212.5,229.4 L215.0,228.2 L217.5,227.0 L220.0,225.8 L222.5,224.6 L225.0,223.4 L227.5,222.2 L230.0,221.0 L232.5,219.9 L235.0,218.8 L237.5,217.7 L240.0,216.7 L242.5,215.7 L245.0,214.8 L247.5,213.9 L250.0,213.2 L252.5,212.5 L255.0,211.9 L257.5,211.3 L260.0,210.9 L262.5,210.5 L265.0,210.3 L267.5,210.1 L270.0,210.1 L272.5,210.1 L275.0,210.3 L277.5,210.5 L280.0,210.9 L282.5,211.3 L285.0,211.9 L287.5,212.5 L290.0,213.2 L292.5,213.9 L295.0,214.8 L297.5,215.7 L300.0,216.7 L302.5,217.7 L305.0,218.8 L307.5,219.9 L310.0,221.0 L312.5,222.2 L315.0,223.4 L317.5,224.6 L320.0,225.8 L322.5,227.0 L325.0,228.2 L327.5,229.4 L330.0,230.6 L332.5,231.7 L335.0,232.9 L337.5,234.0 L340.0,235.0 L342.5,236.1 L345.0,237.0 L347.5,238.0 L350.0,238.9 L352.5,239.8 L355.0,240.6 L357.5,241.4 L360.0,242.1 L362.5,242.8 L365.0,243.4 L367.5,244.0 L370.0,244.6 L372.5,245.1 L375.0,245.6 L377.5,246.0 L380.0,246.5 L382.5,246.8 L385.0,247.2 L387.5,247.5 L390.0,247.8 L392.5,248.0 L395.0,248.2 L397.5,248.5 L400.0,248.6 L402.5,248.8 L405.0,249.0 L407.5,249.1 L410.0,249.2 L412.5,249.3 L415.0,249.4 L417.5,249.5 L420.0,249.6 L422.5,249.6 L425.0,249.7 L427.5,249.7 L430.0,249.8 L432.5,249.8 L435.0,249.8 L437.5,249.9 L440.0,249.9 L442.5,249.9 L445.0,249.9 L447.5,249.9 L450.0,249.9 L452.5,249.9 L455.0,250.0 L457.5,250.0 L460.0,250.0 L462.5,250.0 L465.0,250.0 L467.5,250.0 L470.0,250.0 L472.5,250.0 L475.0,250.0 L477.5,250.0 L480.0,250.0 L482.5,250.0 L485.0,250.0 L487.5,250.0 L490.0,250.0 L492.5,250.0 L495.0,250.0 L497.5,250.0 L500.0,250.0 L502.5,250.0 L505.0,250.0 L507.5,250.0 L510.0,250.0 L512.5,250.0 L515.0,250.0 L517.5,250.0 L520.0,250.0 L522.5,250.0 L525.0,250.0 L527.5,250.0 L530.0,250.0 L532.5,250.0 L535.0,250.0 L537.5,250.0 L540.0,250.0 L542.5,250.0 L545.0,250.0 L547.5,250.0 L550.0,250.0 L552.5,250.0 L555.0,250.0 L557.5,250.0 L560.0,250.0 L562.5,250.0 L565.0,250.0 L567.5,250.0 L570.0,250.0 L572.5,250.0 L575.0,250.0 L577.5,250.0 L580.0,250.0 L582.5,250.0 L585.0,250.0 L587.5,250.0 L590.0,250.0 L592.5,250.0 L595.0,250.0 L597.5,250.0 L600.0,250.0 L602.5,250.0 L605.0,250.0 L607.5,250.0 L610.0,250.0 L612.5,250.0 L615.0,250.0 L617.5,250.0 L620.0,250.0 L622.5,250.0 L625.0,250.0 L627.5,250.0 L630.0,250.0 L632.5,250.0 L635.0,250.0 L637.5,250.0 L640.0,250.0 L642.5,250.0 L645.0,250.0 L647.5,250.0 L650.0,250.0 L652.5,250.0 L655.0,250.0 L657.5,250.0 L660.0,250.0 L662.5,250.0 L665.0,250.0 L667.5,250.0 L670.0,250.0 L672.5,250.0 L675.0,250.0 L677.5,250.0 L680.0,250.0" fill="#2a6fdb" fill-opacity="0.15" stroke="#2a6fdb" stroke-width="1.5"/>
  <path d="M80.0,250.0 L82.5,250.0 L85.0,250.0 L87.5,250.0 L90.0,250.0 L92.5,250.0 L95.0,250.0 L97.5,250.0 L100.0,250.0 L102.5,250.0 L105.0,250.0 L107.5,250.0 L110.0,250.0 L112.5,250.0 L115.0,250.0 L117.5,250.0 L120.0,250.0 L122.5,250.0 L125.0,250.0 L127.5,250.0 L130.0,250.0 L132.5,250.0 L135.0,250.0 L137.5,250.0 L140.0,250.0 L142.5,250.0 L145.0,250.0 L147.5,250.0 L150.0,250.0 L152.5,250.0 L155.0,250.0 L157.5,250.0 L160.0,250.0 L162.5,250.0 L165.0,250.0 L167.5,250.0 L170.0,250.0 L172.5,250.0 L175.0,250.0 L177.5,250.0 L180.0,250.0 L182.5,250.0 L185.0,250.0 L187.5,250.0 L190.0,250.0 L192.5,250.0 L195.0,250.0 L197.5,249.9 L200.0,249.9 L202.5,249.9 L205.0,249.9 L207.5,249.9 L210.0,249.8 L212.5,249.8 L215.0,249.8 L217.5,249.7 L220.0,249.7 L222.5,249.6 L225.0,249.6 L227.5,249.5 L230.0,249.4 L232.5,249.3 L235.0,249.2 L237.5,249.0 L240.0,248.9 L242.5,248.7 L245.0,248.5 L247.5,248.2 L250.0,248.0 L252.5,247.7 L255.0,247.4 L257.5,247.0 L260.0,246.6 L262.5,246.2 L265.0,245.7 L267.5,245.2 L270.0,244.6 L272.5,244.0 L275.0,243.3 L277.5,242.6 L280.0,241.8 L282.5,240.9 L285.0,240.1 L287.5,239.1 L290.0,238.1 L292.5,237.0 L295.0,235.9 L297.5,234.8 L300.0,233.6 L302.5,232.4 L305.0,231.1 L307.5,229.8 L310.0,228.5 L312.5,227.1 L315.0,225.8 L317.5,224.5 L320.0,223.1 L322.5,221.8 L325.0,220.5 L327.5,219.3 L330.0,218.1 L332.5,216.9 L335.0,215.8 L337.5,214.8 L340.0,213.9 L342.5,213.0 L345.0,212.3 L347.5,211.6 L350.0,211.1 L352.5,210.7 L355.0,210.3 L357.5,210.2 L360.0,210.1 L362.5,210.2 L365.0,210.3 L367.5,210.7 L370.0,211.1 L372.5,211.6 L375.0,212.3 L377.5,213.0 L380.0,213.9 L382.5,214.8 L385.0,215.8 L387.5,216.9 L390.0,218.1 L392.5,219.3 L395.0,220.5 L397.5,221.8 L400.0,223.1 L402.5,224.5 L405.0,225.8 L407.5,227.1 L410.0,228.5 L412.5,229.8 L415.0,231.1 L417.5,232.4 L420.0,233.6 L422.5,234.8 L425.0,235.9 L427.5,237.0 L430.0,238.1 L432.5,239.1 L435.0,240.1 L437.5,240.9 L440.0,241.8 L442.5,242.6 L445.0,243.3 L447.5,244.0 L450.0,244.6 L452.5,245.2 L455.0,245.7 L457.5,246.2 L460.0,246.6 L462.5,247.0 L465.0,247.4 L467.5,247.7 L470.0,248.0 L472.5,248.2 L475.0,248.5 L477.5,248.7 L480.0,248.9 L482.5,249.0 L485.0,249.2 L487.5,249.3 L490.0,249.4 L492.5,249.5 L495.0,249.6 L497.5,249.6 L500.0,249.7 L502.5,249.7 L505.0,249.8 L507.5,249.8 L510.0,249.8 L512.5,249.9 L515.0,249.9 L517.5,249.9 L520.0,249.9 L522.5,249.9 L525.0,250.0 L527.5,250.0 L530.0,250.0 L532.5,250.0 L535.0,250.0 L537.5,250.0 L540.0,250.0 L542.5,250.0 L545.0,250.0 L547.5,250.0 L550.0,250.0 L552.5,250.0 L555.0,250.0 L557.5,250.0 L560.0,250.0 L562.5,250.0 L565.0,250.0 L567.5,250.0 L570.0,250.0 L572.5,250.0 L575.0,250.0 L577.5,250.0 L580.0,250.0 L582.5,250.0 L585.0,250.0 L587.5,250.0 L590.0,250.0 L592.5,250.0 L595.0,250.0 L597.5,250.0 L600.0,250.0 L602.5,250.0 L605.0,250.0 L607.5,250.0 L610.0,250.0 L612.5,250.0 L615.0,250.0 L617.5,250.0 L620.0,250.0 L622.5,250.0 L625.0,250.0 L627.5,250.0 L630.0,250.0 L632.5,250.0 L635.0,250.0 L637.5,250.0 L640.0,250.0 L642.5,250.0 L645.0,250.0 L647.5,250.0 L650.0,250.0 L652.5,250.0 L655.0,250.0 L657.5,250.0 L660.0,250.0 L662.5,250.0 L665.0,250.0 L667.5,250.0 L670.0,250.0 L672.5,250.0 L675.0,250.0 L677.5,250.0 L680.0,250.0" fill="#e0662b" fill-opacity="0.15" stroke="#e0662b" stroke-width="1.5"/>
  <path d="M80.0,250.0 L82.5,250.0 L85.0,250.0 L87.5,250.0 L90.0,250.0 L92.5,250.0 L95.0,250.0 L97.5,250.0 L100.0,250.0 L102.5,250.0 L105.0,250.0 L107.5,250.0 L110.0,250.0 L112.5,250.0 L115.0,250.0 L117.5,250.0 L120.0,250.0 L122.5,250.0 L125.0,250.0 L127.5,250.0 L130.0,250.0 L132.5,250.0 L135.0,250.0 L137.5,250.0 L140.0,250.0 L142.5,250.0 L145.0,250.0 L147.5,250.0 L150.0,250.0 L152.5,250.0 L155.0,250.0 L157.5,250.0 L160.0,250.0 L162.5,250.0 L165.0,250.0 L167.5,250.0 L170.0,250.0 L172.5,250.0 L175.0,250.0 L177.5,250.0 L180.0,250.0 L182.5,250.0 L185.0,250.0 L187.5,250.0 L190.0,250.0 L192.5,250.0 L195.0,250.0 L197.5,250.0 L200.0,250.0 L202.5,250.0 L205.0,250.0 L207.5,250.0 L210.0,250.0 L212.5,249.9 L215.0,249.9 L217.5,249.9 L220.0,249.9 L222.5,249.9 L225.0,249.9 L227.5,249.9 L230.0,249.8 L232.5,249.8 L235.0,249.8 L237.5,249.7 L240.0,249.7 L242.5,249.6 L245.0,249.6 L247.5,249.5 L250.0,249.4 L252.5,249.3 L255.0,249.2 L257.5,249.1 L260.0,249.0 L262.5,248.8 L265.0,248.6 L267.5,248.5 L270.0,248.2 L272.5,248.0 L275.0,247.8 L277.5,247.5 L280.0,247.2 L282.5,246.8 L285.0,246.5 L287.5,246.0 L290.0,245.6 L292.5,245.1 L295.0,244.6 L297.5,244.0 L300.0,243.4 L302.5,242.8 L305.0,242.1 L307.5,241.4 L310.0,240.6 L312.5,239.8 L315.0,238.9 L317.5,238.0 L320.0,237.0 L322.5,236.1 L325.0,235.0 L327.5,234.0 L330.0,232.9 L332.5,231.7 L335.0,230.6 L337.5,229.4 L340.0,228.2 L342.5,227.0 L345.0,225.8 L347.5,224.6 L350.0,223.4 L352.5,222.2 L355.0,221.0 L357.5,219.9 L360.0,218.8 L362.5,217.7 L365.0,216.7 L367.5,215.7 L370.0,214.8 L372.5,213.9 L375.0,213.2 L377.5,212.5 L380.0,211.9 L382.5,211.3 L385.0,210.9 L387.5,210.5 L390.0,210.3 L392.5,210.1 L395.0,210.1 L397.5,210.1 L400.0,210.3 L402.5,210.5 L405.0,210.9 L407.5,211.3 L410.0,211.9 L412.5,212.5 L415.0,213.2 L417.5,213.9 L420.0,214.8 L422.5,215.7 L425.0,216.7 L427.5,217.7 L430.0,218.8 L432.5,219.9 L435.0,221.0 L437.5,222.2 L440.0,223.4 L442.5,224.6 L445.0,225.8 L447.5,227.0 L450.0,228.2 L452.5,229.4 L455.0,230.6 L457.5,231.7 L460.0,232.9 L462.5,234.0 L465.0,235.0 L467.5,236.1 L470.0,237.0 L472.5,238.0 L475.0,238.9 L477.5,239.8 L480.0,240.6 L482.5,241.4 L485.0,242.1 L487.5,242.8 L490.0,243.4 L492.5,244.0 L495.0,244.6 L497.5,245.1 L500.0,245.6 L502.5,246.0 L505.0,246.5 L507.5,246.8 L510.0,247.2 L512.5,247.5 L515.0,247.8 L517.5,248.0 L520.0,248.2 L522.5,248.5 L525.0,248.6 L527.5,248.8 L530.0,249.0 L532.5,249.1 L535.0,249.2 L537.5,249.3 L540.0,249.4 L542.5,249.5 L545.0,249.6 L547.5,249.6 L550.0,249.7 L552.5,249.7 L555.0,249.8 L557.5,249.8 L560.0,249.8 L562.5,249.9 L565.0,249.9 L567.5,249.9 L570.0,249.9 L572.5,249.9 L575.0,249.9 L577.5,249.9 L580.0,250.0 L582.5,250.0 L585.0,250.0 L587.5,250.0 L590.0,250.0 L592.5,250.0 L595.0,250.0 L597.5,250.0 L600.0,250.0 L602.5,250.0 L605.0,250.0 L607.5,250.0 L610.0,250.0 L612.5,250.0 L615.0,250.0 L617.5,250.0 L620.0,250.0 L622.5,250.0 L625.0,250.0 L627.5,250.0 L630.0,250.0 L632.5,250.0 L635.0,250.0 L637.5,250.0 L640.0,250.0 L642.5,250.0 L645.0,250.0 L647.5,250.0 L650.0,250.0 L652.5,250.0 L655.0,250.0 L657.5,250.0 L660.0,250.0 L662.5,250.0 L665.0,250.0 L667.5,250.0 L670.0,250.0 L672.5,250.0 L675.0,250.0 L677.5,250.0 L680.0,250.0" fill="#e0662b" fill-opacity="0.15" stroke="#e0662b" stroke-width="1.5"/>
  <path d="M80.0,250.0 L82.5,250.0 L85.0,250.0 L87.5,250.0 L90.0,250.0 L92.5,250.0 L95.0,250.0 L97.5,250.0 L100.0,250.0 L102.5,250.0 L105.0,250.0 L107.5,250.0 L110.0,250.0 L112.5,250.0 L115.0,250.0 L117.5,250.0 L120.0,250.0 L122.5,250.0 L125.0,250.0 L127.5,250.0 L130.0,250.0 L132.5,250.0 L135.0,250.0 L137.5,250.0 L140.0,250.0 L142.5,250.0 L145.0,250.0 L147.5,250.0 L150.0,250.0 L152.5,250.0 L155.0,250.0 L157.5,250.0 L160.0,250.0 L162.5,250.0 L165.0,250.0 L167.5,250.0 L170.0,250.0 L172.5,250.0 L175.0,250.0 L177.5,250.0 L180.0,250.0 L182.5,250.0 L185.0,250.0 L187.5,250.0 L190.0,250.0 L192.5,250.0 L195.0,250.0 L197.5,250.0 L200.0,250.0 L202.5,250.0 L205.0,250.0 L207.5,250.0 L210.0,250.0 L212.5,250.0 L215.0,250.0 L217.5,250.0 L220.0,250.0 L222.5,250.0 L225.0,250.0 L227.5,250.0 L230.0,250.0 L232.5,250.0 L235.0,250.0 L237.5,250.0 L240.0,250.0 L242.5,250.0 L245.0,250.0 L247.5,250.0 L250.0,250.0 L252.5,250.0 L255.0,250.0 L257.5,250.0 L260.0,250.0 L262.5,250.0 L265.0,250.0 L267.5,250.0 L270.0,250.0 L272.5,250.0 L275.0,250.0 L277.5,250.0 L280.0,250.0 L282.5,250.0 L285.0,250.0 L287.5,250.0 L290.0,250.0 L292.5,250.0 L295.0,250.0 L297.5,249.9 L300.0,249.9 L302.5,249.9 L305.0,249.9 L307.5,249.9 L310.0,249.9 L312.5,249.9 L315.0,249.8 L317.5,249.8 L320.0,249.8 L322.5,249.7 L325.0,249.7 L327.5,249.6 L330.0,249.6 L332.5,249.5 L335.0,249.4 L337.5,249.3 L340.0,249.2 L342.5,249.1 L345.0,249.0 L347.5,248.8 L350.0,248.6 L352.5,248.5 L355.0,248.2 L357.5,248.0 L360.0,247.8 L362.5,247.5 L365.0,247.2 L367.5,246.8 L370.0,246.5 L372.5,246.0 L375.0,245.6 L377.5,245.1 L380.0,244.6 L382.5,244.0 L385.0,243.4 L387.5,242.8 L390.0,242.1 L392.5,241.4 L395.0,240.6 L397.5,239.8 L400.0,238.9 L402.5,238.0 L405.0,237.0 L407.5,236.1 L410.0,235.0 L412.5,234.0 L415.0,232.9 L417.5,231.7 L420.0,230.6 L422.5,229.4 L425.0,228.2 L427.5,227.0 L430.0,225.8 L432.5,224.6 L435.0,223.4 L437.5,222.2 L440.0,221.0 L442.5,219.9 L445.0,218.8 L447.5,217.7 L450.0,216.7 L452.5,215.7 L455.0,214.8 L457.5,213.9 L460.0,213.2 L462.5,212.5 L465.0,211.9 L467.5,211.3 L470.0,210.9 L472.5,210.5 L475.0,210.3 L477.5,210.1 L480.0,210.1 L482.5,210.1 L485.0,210.3 L487.5,210.5 L490.0,210.9 L492.5,211.3 L495.0,211.9 L497.5,212.5 L500.0,213.2 L502.5,213.9 L505.0,214.8 L507.5,215.7 L510.0,216.7 L512.5,217.7 L515.0,218.8 L517.5,219.9 L520.0,221.0 L522.5,222.2 L525.0,223.4 L527.5,224.6 L530.0,225.8 L532.5,227.0 L535.0,228.2 L537.5,229.4 L540.0,230.6 L542.5,231.7 L545.0,232.9 L547.5,234.0 L550.0,235.0 L552.5,236.1 L555.0,237.0 L557.5,238.0 L560.0,238.9 L562.5,239.8 L565.0,240.6 L567.5,241.4 L570.0,242.1 L572.5,242.8 L575.0,243.4 L577.5,244.0 L580.0,244.6 L582.5,245.1 L585.0,245.6 L587.5,246.0 L590.0,246.5 L592.5,246.8 L595.0,247.2 L597.5,247.5 L600.0,247.8 L602.5,248.0 L605.0,248.2 L607.5,248.5 L610.0,248.6 L612.5,248.8 L615.0,249.0 L617.5,249.1 L620.0,249.2 L622.5,249.3 L625.0,249.4 L627.5,249.5 L630.0,249.6 L632.5,249.6 L635.0,249.7 L637.5,249.7 L640.0,249.8 L642.5,249.8 L645.0,249.8 L647.5,249.9 L650.0,249.9 L652.5,249.9 L655.0,249.9 L657.5,249.9 L660.0,249.9 L662.5,249.9 L665.0,250.0 L667.5,250.0 L670.0,250.0 L672.5,250.0 L675.0,250.0 L677.5,250.0 L680.0,250.0" fill="#12b76a" fill-opacity="0.15" stroke="#12b76a" stroke-width="1.5"/>
  <path d="M80.0,250.0 L82.5,250.0 L85.0,250.0 L87.5,250.0 L90.0,250.0 L92.5,250.0 L95.0,250.0 L97.5,250.0 L100.0,250.0 L102.5,250.0 L105.0,250.0 L107.5,250.0 L110.0,250.0 L112.5,250.0 L115.0,250.0 L117.5,250.0 L120.0,250.0 L122.5,250.0 L125.0,250.0 L127.5,250.0 L130.0,250.0 L132.5,250.0 L135.0,250.0 L137.5,250.0 L140.0,250.0 L142.5,250.0 L145.0,250.0 L147.5,250.0 L150.0,250.0 L152.5,250.0 L155.0,250.0 L157.5,250.0 L160.0,250.0 L162.5,250.0 L165.0,250.0 L167.5,250.0 L170.0,250.0 L172.5,250.0 L175.0,250.0 L177.5,250.0 L180.0,250.0 L182.5,250.0 L185.0,250.0 L187.5,250.0 L190.0,250.0 L192.5,250.0 L195.0,250.0 L197.5,250.0 L200.0,250.0 L202.5,250.0 L205.0,250.0 L207.5,250.0 L210.0,250.0 L212.5,250.0 L215.0,250.0 L217.5,250.0 L220.0,250.0 L222.5,250.0 L225.0,250.0 L227.5,250.0 L230.0,250.0 L232.5,250.0 L235.0,250.0 L237.5,250.0 L240.0,250.0 L242.5,250.0 L245.0,250.0 L247.5,250.0 L250.0,250.0 L252.5,250.0 L255.0,250.0 L257.5,250.0 L260.0,250.0 L262.5,250.0 L265.0,250.0 L267.5,250.0 L270.0,250.0 L272.5,250.0 L275.0,250.0 L277.5,250.0 L280.0,250.0 L282.5,250.0 L285.0,250.0 L287.5,250.0 L290.0,250.0 L292.5,250.0 L295.0,250.0 L297.5,250.0 L300.0,250.0 L302.5,250.0 L305.0,250.0 L307.5,250.0 L310.0,250.0 L312.5,250.0 L315.0,250.0 L317.5,250.0 L320.0,250.0 L322.5,250.0 L325.0,250.0 L327.5,250.0 L330.0,250.0 L332.5,250.0 L335.0,250.0 L337.5,250.0 L340.0,250.0 L342.5,250.0 L345.0,250.0 L347.5,250.0 L350.0,250.0 L352.5,249.9 L355.0,249.9 L357.5,249.9 L360.0,249.9 L362.5,249.9 L365.0,249.8 L367.5,249.8 L370.0,249.8 L372.5,249.7 L375.0,249.7 L377.5,249.6 L380.0,249.6 L382.5,249.5 L385.0,249.4 L387.5,249.3 L390.0,249.2 L392.5,249.0 L395.0,248.9 L397.5,248.7 L400.0,248.5 L402.5,248.2 L405.0,248.0 L407.5,247.7 L410.0,247.4 L412.5,247.0 L415.0,246.6 L417.5,246.2 L420.0,245.7 L422.5,245.2 L425.0,244.6 L427.5,244.0 L430.0,243.3 L432.5,242.6 L435.0,241.8 L437.5,240.9 L440.0,240.1 L442.5,239.1 L445.0,238.1 L447.5,237.0 L450.0,235.9 L452.5,234.8 L455.0,233.6 L457.5,232.4 L460.0,231.1 L462.5,229.8 L465.0,228.5 L467.5,227.1 L470.0,225.8 L472.5,224.5 L475.0,223.1 L477.5,221.8 L480.0,220.5 L482.5,219.3 L485.0,218.1 L487.5,216.9 L490.0,215.8 L492.5,214.8 L495.0,213.9 L497.5,213.0 L500.0,212.3 L502.5,211.6 L505.0,211.1 L507.5,210.7 L510.0,210.3 L512.5,210.2 L515.0,210.1 L517.5,210.2 L520.0,210.3 L522.5,210.7 L525.0,211.1 L527.5,211.6 L530.0,212.3 L532.5,213.0 L535.0,213.9 L537.5,214.8 L540.0,215.8 L542.5,216.9 L545.0,218.1 L547.5,219.3 L550.0,220.5 L552.5,221.8 L555.0,223.1 L557.5,224.5 L560.0,225.8 L562.5,227.1 L565.0,228.5 L567.5,229.8 L570.0,231.1 L572.5,232.4 L575.0,233.6 L577.5,234.8 L580.0,235.9 L582.5,237.0 L585.0,238.1 L587.5,239.1 L590.0,240.1 L592.5,240.9 L595.0,241.8 L597.5,242.6 L600.0,243.3 L602.5,244.0 L605.0,244.6 L607.5,245.2 L610.0,245.7 L612.5,246.2 L615.0,246.6 L617.5,247.0 L620.0,247.4 L622.5,247.7 L625.0,248.0 L627.5,248.2 L630.0,248.5 L632.5,248.7 L635.0,248.9 L637.5,249.0 L640.0,249.2 L642.5,249.3 L645.0,249.4 L647.5,249.5 L650.0,249.6 L652.5,249.6 L655.0,249.7 L657.5,249.7 L660.0,249.8 L662.5,249.8 L665.0,249.8 L667.5,249.9 L670.0,249.9 L672.5,249.9 L675.0,249.9 L677.5,249.9 L680.0,250.0" fill="#12b76a" fill-opacity="0.15" stroke="#12b76a" stroke-width="1.5"/>
  <text x="610.0" y="210" class="sm">Dashed: prior N(0, 1)</text>
  <text x="80.0" y="270" text-anchor="middle" class="sm">-3</text>
  <text x="180.0" y="270" text-anchor="middle" class="sm">-2</text>
  <text x="280.0" y="270" text-anchor="middle" class="sm">-1</text>
  <text x="380.0" y="270" text-anchor="middle" class="sm">0</text>
  <text x="480.0" y="270" text-anchor="middle" class="sm">1</text>
  <text x="580.0" y="270" text-anchor="middle" class="sm">2</text>
  <text x="680.0" y="270" text-anchor="middle" class="sm">3</text>
</svg>
<figcaption>An illustration of a one-dimensional latent; the three colors are three kinds of images. Top: the AutoEncoder's code points leave large gaps between them. Bottom: each VAE code is a Gaussian, and the KL term pulls them toward the prior so that they overlap.</figcaption>
</figure>

### 1.5 Generation: sample from the prior and hand it to the Decoder

Once training is done, generating a new image takes two steps: draw a $$z$$ from the prior $$\mathcal N(0, I)$$ and decode it with the Decoder. The Encoder is not used at generation time. This works because training has made sure that the high-probability region of the prior is covered by the distributions of some training images; the Decoder has seen and learned that region, so the $$z$$ we draw decodes into a reasonable image. This is exactly the ideal generator of [Section 1.1](#11-what-we-want-generating-new-images): draw a handful of simple random numbers, pass them through a network, and get an image.

From another angle, what the Decoder of a VAE learns is **a mapping from the standard normal distribution to the data distribution**. That sounds hard, but a single deterministic function can already turn a simple distribution into one of a completely different shape:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/doersch-gaussian-to-ring.png" alt="A deterministic function maps two-dimensional Gaussian samples to a ring">
<figcaption>Left: samples of a two-dimensional Gaussian. Right: the same samples after the function g(z) = z/10 + z/‖z‖ form a ring. A deterministic function can turn a simple distribution into a distribution of a completely different shape; the Decoder of a VAE is such a function, learned from data. Source: Figure 2 of Doersch's tutorial <a href="#ref-2">[2]</a>.</figcaption>
</figure>

So the VAE is roughly **an AutoEncoder with randomness in the encoding and a constraint on the latent**. The structure is still Encoder + Decoder; the Encoder outputs a distribution and we sample from it, and besides the reconstruction error the loss has a KL term that constrains the overall distribution of the latent to $$\mathcal N(0, I)$$. After training, the Decoder on its own is a generator that takes standard normal noise as input.

### 1.6 Chapter summary and what comes next

After this chapter you should know: the VAE addresses the problem that an AutoEncoder can reconstruct but cannot generate by sampling; its solution is to let the Encoder output distributions and to pull them toward $$\mathcal N(0, I)$$ with a KL term, so that training trades off "reconstruct accurately" against "stay close to the prior"; and generation uses only the Decoder, fed with a $$z$$ sampled from the prior.

The following chapters turn these intuitive statements into precise math and code. [Section 2](#2-notation) fixes the notation. [Section 3](#3-a-mathematical-primer) starts from "maximize the probability of the data" and explains why we need an Encoder to approximate a posterior distribution that cannot be computed. [Section 4](#4-the-vae-derivation) derives the ELBO, which gives the "reconstruction + KL" loss and the reparameterization trick, and works out one KL value by hand. [Section 5](#5-vae-implementation) and [Section 6](#6-a-vae-variant-the-convolutional-vae) give the code and experiments, including the posterior collapse that happens when the loss is scaled wrongly and the KL term overwhelms the reconstruction term. [Section 7](#7-vq-vae-discrete-latents) replaces the continuous Gaussian latent with a discrete codebook, which gives VQ-VAE.

## 2. Notation

The table below gives the VAE notation of [Section 4](#4-the-vae-derivation) and [Section 5](#5-vae-implementation); the VQ-VAE notation of [Section 7](#7-vq-vae-discrete-latents) is listed separately in [Section 7.2](#72-structure-and-formulas).

| Symbol | Meaning | Code variable | Shape (the MLP VAE of [Section 5](#5-vae-implementation)) |
|---|---|---|---|
| $$x$$ | An image, with pixel values in $$[0, 1]$$ | `x` | `[B, 784]` |
| $$z$$ | The latent vector, of dimension $$d$$ | `z` | `[B, 20]` |
| $$p(z) = \mathcal{N}(0, I)$$ | The prior | `torch.randn` | — |
| $$q_\phi(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$$ | The Encoder, with parameters $$\phi$$, the approximate posterior | `encode` | — |
| $$\mu,\ \log\sigma^2$$ | The mean and log-variance output by the Encoder | `mu`, `logvar` | `[B, 20]` |
| $$p_\theta(x \mid z)$$ | The Decoder, with parameters $$\theta$$, the likelihood | `decode` | Output `[B, 784]` |
| $$\hat x$$ | The mean output by the Decoder (for a Bernoulli likelihood, the probability that each pixel is 1) | `recon_x` | `[B, 784]` |
| $$\epsilon \sim \mathcal{N}(0, I)$$ | The standard noise used for reparameterization | `eps` | `[B, 20]` |
| $$\mathrm{ELBO}$$ | The evidence lower bound, maximized during training | — | Scalar |
| $$\mathcal{L} = -\mathrm{ELBO}$$ | The loss, minimized during training | The return value of `loss_function` and `vae_loss` | Scalar |

The Decoder's parameters are $$\theta$$ and the Encoder's parameters are $$\phi$$ throughout (following the CS231n slides). When [Section 3](#3-a-mathematical-primer) explains the concepts it uses capital letters $$X, Z$$ for random variables and $$P, Q$$ for distributions; from [Section 4](#4-the-vae-derivation) on it uses lowercase throughout and no longer distinguishes a random variable from its value.

## 3. A mathematical primer

Like the FVBN introduced in [the generative models overview](/deep-learning/en/generative-models/), the VAE also wants to **estimate an explicit probability distribution** $$P(X)$$, but it starts from a different place [[3]](#ref-3). This section uses capital letters for random variables and lowercase letters for their values.

The starting point is a reasonable assumption: **the training data $$X$$ is generated from a latent, unobserved variable $$Z$$**. For example, when $$X$$ is a face image, $$Z$$ could be attributes such as hair, expression, age and orientation, as in the attribute sheet of [Section 1.2](#12-the-autoencoder-it-compresses-and-it-reconstructs).

Suppose $$Z$$ has a prior distribution $$P(Z)$$. A reasonable choice is the standard normal distribution $$\mathcal{N}(0, I)$$, which describes continuous attributes such as hair length, age and the size of a smile. The process that generates $$X$$ is: first sample a value $$z$$ from the prior, then feed it into a Decoder with parameters $$\theta$$ to get $$X$$.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/cs231n-vae-decoder-generative-process.png" alt="The assumed generative process: z is sampled from the prior and a Decoder network produces x">
<figcaption>The VAE's assumption about how the data is generated: first sample z from a simple prior (for example a Gaussian), then generate the image x from the conditional distribution p(x | z) represented by the Decoder network. The text on the right says: choose a simple Gaussian for the prior; the conditional distribution is complex, so represent it with a neural network. Source: CS231n slides <a href="#ref-3">[3]</a>.</figcaption>
</figure>

The final goal is to **make the $$X$$ generated by the model look as much as possible like real data**. In mathematical terms the goal is the same as for FVBN: maximize the likelihood $$P(X)$$, except that here it is determined by the Decoder's parameters $$\theta$$:

$$
P(X)=\int P(X,z)\,dz = \int P(z)\,P(X \mid z; \theta)\,dz
$$

An integral is needed because we observe only $$X$$ and do not know $$Z$$, so we have to integrate (marginalize) over all possible $$z$$. The second equality is the product rule of probability, $$P(X, z) = P(z)\,P(X \mid z)$$.

The problem is that, although we have assumed $$P(Z)$$ is Gaussian and can compute $$P(X \mid z;\theta)$$ with the Decoder, **this integral cannot be computed**: $$z$$ is a continuous high-dimensional variable, and we cannot enumerate all of its values. Even if we approximate it with Monte Carlo (see [the math foundations post, Section 3.4](/deep-learning/en/math-foundation/#34-monte-carlo-estimation)) by drawing many $$z$$ from $$P(Z)$$, for the great majority of $$z$$ the value $$P(X \mid z)$$ is almost 0 (an image decoded from a random $$z$$ has almost nothing to do with the given $$X$$), and the number of samples needed is unacceptably large.

Take another approach and use Bayes' formula:

$$
P(X)=\frac{P(X \mid Z)\,P(Z)}{P(Z \mid X)}
$$

The meaning of each quantity:

- $$P(X)$$: the probability distribution of the data, also called the **evidence**. We want to maximize it.
- $$P(X \mid Z)$$: the likelihood, that is, the probability of generating $$X$$ given $$Z$$, computed by the Decoder.
- $$P(Z)$$: the prior distribution, assumed directly to be $$\mathcal{N}(0, I)$$ in the VAE.
- $$P(Z \mid X)$$: the posterior distribution, that is, the distribution of $$Z$$ given $$X$$. It cannot be computed either, because its denominator needs exactly $$P(X)$$. How to approximate it is the heart of the VAE.

The approach is to **design another Encoder**, with parameters $$\phi$$, that predicts the distribution of $$Z$$ from $$X$$, written $$Q(Z \mid X;\phi)$$. The VAE uses $$Q(Z \mid X)$$ to approximate the true posterior $$P(Z \mid X)$$.

With this Encoder we can write down a **lower bound** of $$\log P(X)$$ that can be computed, and what the VAE actually maximizes is this lower bound. The next section gives the derivation; from the next section on, random variables and their values are both written in lowercase, and the distributions are written $$p$$ and $$q$$.

## 4. The VAE derivation

### 4.1 Deriving the VAE and the evidence lower bound ELBO

This derivation mainly follows [[6]](#ref-6); you can also compare it with Section 2 of [[1]](#ref-1) and with [[2]](#ref-2). [The math foundations post, Section 8.2](/deep-learning/en/math-foundation/#82-the-evidence-lower-bound-elbo) derived the ELBO for an arbitrary $$q(z)$$ (Eqs. (28) and (29)); here we derive it in full in the VAE's notation and explain what each of the two decompositions means.

Given a set of observed data $$\mathcal{D}$$, we want to maximize their probability. The VAE encodes $$x$$ into a latent variable $$z$$ and reconstructs $$x$$ from $$z$$. The probability of $$x$$ is the integral of the joint distribution $$p(x, z)$$ over all $$z$$:

$$
p(x) = \int_z p(x,z)\, dz
$$

The notation follows [Section 2](#2-notation):

- The Decoder's parameters are $$\theta$$. The Decoder decodes from $$z$$ to $$x$$, which corresponds to the likelihood $$p_\theta(x \mid z)$$;
- The Encoder's parameters are $$\phi$$. The Encoder encodes from $$x$$ to $$z$$, which corresponds to the approximate posterior $$q_\phi(z \mid x)$$.

By maximum likelihood (see [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-maximum-likelihood-estimation)), the model parameters can be found by **maximizing the probability of the observed samples**. If both $$x$$ and $$z$$ could be observed, that is, the dataset were $$\mathcal{D}=\{(z^{(1)},x^{(1)}),\cdots,(z^{(N)},x^{(N)})\}$$, the objective to maximize would be

$$
\ell(\theta;\mathcal{D}) = \sum_{i=1}^{N} \log p_{\theta}(x^{(i)},z^{(i)})
$$

Here $$\theta$$ is written as a subscript to show that this is a probability determined by the model parameters $$\theta$$.

But in fact $$z$$ cannot be observed (it is a **latent variable**), and the sample set is only $$\mathcal{D}=\{x^{(1)},\cdots,x^{(N)}\}$$. So the probability to maximize becomes an integral over all possible $$z$$:

<span id="eq-vae-1"></span>

$$
\ell(\theta;\mathcal{D}) = \sum_{i=1}^{N} \log p_{\theta}(x^{(i)})
= \sum_{i=1}^{N} \log  \int_z p_{\theta}(x^{(i)},z)\, dz \tag{1}
$$

This expression contains an integral, and maximizing it directly is hard. One idea is to find a surrogate function that can be computed and is always less than or equal to the expression above, and then maximize the surrogate. Since $$p(x)$$ is called the evidence, this lower bound is called the **Evidence Lower Bound (ELBO)**.

Now we derive this lower bound. To keep the formulas short, **we look only at a single sample $$x$$ of [Eq. (1)](#eq-vae-1)** (summing over all samples changes neither the procedure nor the conclusion). What we maximize is the log probability of $$x$$, $$\ell(\theta;x) = \log p_\theta(x)$$:

$$
\begin{aligned}
\ell(\theta;x) &=  \log  p_{\theta}(x)\\ &=  \log \int_{z} p_{\theta}(x,z)\,dz\\&=  \log \int_{z} q_{\phi}(z \mid x) \frac{p_{\theta}(x,z)}{q_{\phi}(z \mid x)}\,dz  \ \ \ ;\text{multiply and divide by } q_{\phi}(z \mid x)\text{, the value is unchanged}\\&=  \log \mathbb{E}_{q_{\phi}(z \mid x) } \left [ \frac{p_{\theta}(x,z)}{q_{\phi}(z \mid x)} \right ] \ \ \ ;\text{definition of expectation}\\
& \ge  \mathbb{E}_{q_{\phi}(z \mid x) } \log \left [ \frac{p_{\theta}(x,z)}{q_{\phi}(z \mid x)} \right ]
\ \ \ ;\text{Jensen's inequality}\\
&=  \int_{z} q_{\phi}(z \mid x) \log  p_{\theta}(x,z)\,dz
-   \int_{z} q_{\phi}(z \mid x) \log q_{\phi}(z \mid x)\,dz \\&\triangleq \mathrm{ELBO}
\end{aligned}
$$

Line 5 uses Jensen's inequality (Eq. (27) of [the math foundations post, Section 8.1](/deep-learning/en/math-foundation/#81-jensens-inequality)): $$\log$$ is a concave function, so for any positive random variable $$Y$$ we have $$\log \mathbb{E}[Y] \ge \mathbb{E}[\log Y]$$, and here $$Y = p_\theta(x, z) / q_\phi(z \mid x)$$. Writing the result in the form of expectations:

<span id="eq-vae-2"></span>

$$
\mathrm{ELBO} = \mathbb{E}_{z \sim q_{\phi}} [ \log  p_{\theta}(x,z) ]- \mathbb{E}_{z \sim q_{\phi}}[ \log q_{\phi}(z \mid x) ] \tag{2}
$$

Here the subscript of the expectation, $$z \sim q_{\phi}(z \mid x)$$, is abbreviated to $$z \sim q_{\phi}$$.

By the product rule, the joint probability $$p(x,z)$$ has two decompositions

$$
p(x,z) = p(z)\, p(x \mid z)=p(x)\,p(z \mid x)
$$

Below we expand [Eq. (2)](#eq-vae-2) with each of the two decompositions.

**(1) The first form: using $$p(x,z) = p(x)\, p(z \mid x)$$**

$$
\begin{aligned}
\mathrm{ELBO} &= \mathbb{E}_{z \sim q_{\phi}} \left [ \log  p_{\theta}(x) + \log  p_{\theta}(z \mid x) \right ] - \mathbb{E}_{z \sim q_{\phi}}[ \log q_{\phi}(z \mid x)]\\
&= \underbrace{\log  p_{\theta}(x)}_{\text{independent of } z \text{, so the expectation can be dropped}} + \underbrace{\mathbb{E}_{z \sim q_{\phi}} [ \log  p_{\theta}(z \mid x) ] - \mathbb{E}_{z \sim q_{\phi}}[ \log q_{\phi}(z \mid x)] }_{=\,-\mathrm{KL}(q_\phi(z \mid x)\,\Vert\, p_\theta(z \mid x))}\\
&= \ell(\theta;x) - \mathrm{KL}\big( q_{\phi}(z \mid x) \,\Vert\, p_{\theta}(z \mid x)\big)
\end{aligned}
$$

The second term in the second line applies the definition of the KL divergence, $$\mathrm{KL}(q \Vert p) = \mathbb{E}_{q}[\log q - \log p]$$ (Eq. (20) of [the math foundations post, Section 6.2](/deep-learning/en/math-foundation/#62-kl-divergence)); what is inside the braces is $$\mathbb{E}_q[\log p - \log q]$$, which differs by exactly a minus sign. Rearranging:

$$
\underbrace{ \ell(\theta;x)  }_{\text{log-likelihood (evidence)}}= \underbrace{ \mathrm{ELBO} }_{\text{evidence lower bound}}+  \underbrace{  \mathrm{KL}\big(q_{\phi}(z \mid x)\,\Vert\, p_{\theta}( z \mid x )\big)}_{\ge\ 0}
$$

This is Eq. (28) of the math foundations post. The KL divergence is always nonnegative, so the ELBO is a lower bound; and **the gap between the bound and the true value is exactly the KL divergence between the approximate posterior $$q_\phi(z \mid x)$$ and the true posterior $$p_\theta(z \mid x)$$**. The more accurate the Encoder, the tighter the bound.

**(2) The second form: using $$p(x,z) = p(z)\,p(x \mid z)$$**

<span id="eq-vae-3"></span>

$$
\begin{aligned}
\mathrm{ELBO} &= \mathbb{E}_{z \sim q_{\phi}} [ \log  p_{\theta}(x \mid z) + \log p(z)] - \mathbb{E}_{z \sim q_{\phi}}[ \log q_{\phi}(z \mid x)]\\
&= \mathbb{E}_{z \sim q_{\phi}} [\log  p_{\theta}(x \mid z) ] + \underbrace{\mathbb{E}_{z \sim q_{\phi}} [ \log  p(z) ] - \mathbb{E}_{z \sim q_{\phi}}[ \log q_{\phi}(z \mid x)] }_{=\,-\mathrm{KL}(q_\phi(z \mid x)\,\Vert\, p(z))}\\
&= \underbrace{\mathbb{E}_{z \sim q_{\phi}} [\log  p_{\theta}(x \mid z) ]}_{\text{reconstruction term}} - \underbrace{\mathrm{KL}\big(q_{\phi}(z \mid x)\,\Vert\, p(z)\big)}_{\text{regularizer}}
\end{aligned}\tag{3}
$$

This is Eq. (29) of the math foundations post: the ELBO consists of a reconstruction term and a KL regularization term. The reconstruction term is the expectation of $$\log p_\theta(x \mid z)$$ when $$z \sim q_\phi(z \mid x)$$; the regularization term is the KL divergence between the approximate posterior and the prior. The first form explains why the ELBO is a lower bound, while the second form is the one that **can be computed**: the Decoder gives the reconstruction term, and the regularization term has a closed form under the Gaussian assumption ([Section 4.2](#42-computing-the-vae-loss)). The second form is the one used in training.

### 4.2 Computing the VAE loss

To sum up the previous section: the $$\ell(\theta;x)$$ we want to maximize has been turned into maximizing the ELBO, that is, maximizing the sum of the two terms in [Eq. (3)](#eq-vae-3): the larger the reconstruction term the better, and the smaller the KL term the better. The two terms pull against each other, which [Section 4.3](#43-the-final-form-of-the-vae-loss) discusses in detail. Below we compute the two terms in turn.

**(1) The reconstruction term**

The first term is

$$
\mathbb{E}_{z \sim q_{\phi}} [\log p_{\theta}(x \mid z)]
$$

Given $$z$$, $$x$$ is still a random variable, and $$p_\theta(x \mid z)$$ is its distribution. The role of the Decoder is to output the parameters of this distribution from $$z$$. Usually the Decoder predicts only the **mean** $$\mu_x$$ of the distribution and not the variance $$\Sigma_x$$, and the variance is set to a constant (for example the identity $$I$$), which makes the model simpler; most regression models make the same assumption. That is,

$$
\mu_x = \mu_{\theta}(z) = \operatorname{decoder}_{\theta}(z)
$$

Here $$\mu_x$$ is the mean parameter of $$x$$, and $$\mu_\theta(z)$$ is the mapping from $$z$$ to $$\mu_x$$. (In the first CS231n figure of [Section 4.5](#45-reparameterization), the Decoder outputs both $$\mu_{x \mid z}$$ and $$\Sigma_{x \mid z}$$, which is the more general form; in practice almost everyone outputs only the mean.) Maximizing $$\log p_\theta(x \mid z)$$ is therefore the same as making the Decoder's output, the mean $$\hat{x}$$, close to the actual observation $$x$$, that is, minimizing a reconstruction loss.

The concrete form of the reconstruction loss depends on the assumed likelihood distribution. Let $$\hat{x}$$ be the Decoder's output, $$x$$ the observation, and $$x_i$$ the $$i$$-th pixel. The VAE paper [[1]](#ref-1) gives two common forms (consistent with the table at the end of [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-maximum-likelihood-estimation)):

(1) If $$x$$ is binary data (for example a binary image), the Decoder is usually designed as an MLP + Sigmoid. The Sigmoid restricts every output value $$\hat{x}_i$$ to $$[0,1]$$, meaning "the probability that the $$i$$-th pixel is 1". We can then take $$p_\theta(x \mid z)$$ to be a **multivariate Bernoulli distribution** [[14]](#ref-14), with the pixels independent of each other:

$$
p_\theta(x \mid z)=\prod_i \hat{x}_i^{x_i}(1-\hat{x}_i)^{1-x_i}
$$

Taking the logarithm turns the product into a sum:

$$
\log p_\theta(x \mid z)=\sum_i \Big[ x_i \log \hat{x}_i + (1-x_i) \log (1-\hat{x}_i) \Big]
$$

This is exactly the **negative of the binary cross-entropy (BCE, see [the neural network basics post, Section 3.2](/deep-learning/en/nn-basics/#32-cross-entropy-and-one-hot)) summed over all pixels**. Maximizing this term is therefore the same as minimizing the BCE. For the definition of BCE see the PyTorch documentation [BCELoss](https://pytorch.org/docs/stable/generated/torch.nn.BCELoss.html).

The pixels of MNIST and FashionMNIST are actually gray values in $$[0,1]$$, not strictly 0 or 1. In practice BCE is used all the same, treating the gray values as "soft labels", and it works very well; strictly speaking, though, it is then no longer a normalized probability distribution, and for a rigorous treatment see the continuous Bernoulli [[14]](#ref-14).

(2) If $$x$$ is ordinary continuous data (such as generic signals or natural images), we usually assume that, given $$z$$, $$x$$ follows a Gaussian distribution; the Decoder predicts the **mean** of this Gaussian, and the variance is a fixed hyperparameter $$\sigma^2$$ (the variance is not predicted to keep the model simple). That is, $$p_\theta(x \mid z) = \mathcal{N}(\hat{x}, \sigma^2 I)$$. This Gaussian is a **modeling assumption**: the Decoder is a nonlinear network, and the fact that its input $$z$$ is Gaussian does not mean its output is Gaussian too; the Gaussian is only an assumption about "how the real data fluctuates around $$\hat x$$ given $$z$$". By the formula of the $$k$$-dimensional Gaussian distribution ($$\Sigma = \sigma^2 I$$, where $$k$$ is the number of pixels):

$$
p_\theta(x \mid z) = \frac{1}{\big((2\pi)^k \lvert\Sigma\rvert\big)^{1/2}} \exp\Big(-\frac{1}{2 \sigma^2}(x-\hat{x})^\top(x-\hat{x})\Big)
$$

After taking the log:

$$
\log p_\theta(x \mid z) = -\frac{1}{2\sigma^2}(x-\hat{x})^\top(x-\hat{x}) + C, \qquad C = -\frac{k}{2}\log(2\pi\sigma^2)
$$

Here $$C$$ is a constant that does not depend on the parameters. $$(x-\hat{x})^\top(x-\hat{x}) = \sum_i (x_i - \hat x_i)^2$$ already includes the sum over all pixels, and it is the squared error between $$x$$ and $$\hat{x}$$ (the summed form of MSE). Note the minus sign in front of this term.

So maximizing this term is the same as minimizing the squared error. Note the coefficient $$\frac{1}{2\sigma^2}$$ in front, which is very important in [Section 4.3](#43-the-final-form-of-the-vae-loss).

**(2) The KL term**

The second term, $$\mathrm{KL}(q_{\phi}(z \mid x)\Vert p(z))$$, is the KL divergence between two distributions. In the VAE the prior is assumed to be $$p(z) = \mathcal{N} (0,I)$$. The form of the approximate posterior $$q_\phi(z \mid x)$$ is ours to choose, and the VAE also chooses a Gaussian (this is a design choice, the "variational family", and does not mean the posterior must be Gaussian because the prior is), with independent dimensions: $$q_\phi(z \mid x) =\mathcal{N} (\mu_z,\Sigma_z)$$, $$\Sigma_z = \operatorname{diag}(\sigma_{z,1}^2, \dots, \sigma_{z,d}^2)$$, where the mean and the variances are predicted from $$x$$ by the Encoder.

In a plain AutoEncoder, $$z$$ is a deterministic value, and the Encoder outputs the value of $$z$$ directly. In a VAE, $$z$$ is a random variable: the Encoder does not output $$z$$ directly but the mean and variance of the distribution of $$z$$, and $$z$$ is then sampled from this distribution.

The KL between two Gaussians has a closed form, derived in [the math foundations post, Section 6.4](/deep-learning/en/math-foundation/#64-kl-between-two-gaussians). Substituting $$q_\phi(z \mid x) = \mathcal{N} (\mu_z,\Sigma_z)$$ as the first distribution and $$p(z) = \mathcal{N} (0,I)$$ as the second into its multidimensional formula (Eq. (22)) [[13]](#ref-13):

$$
\mathrm{KL}\big(q_{\phi}(z \mid x)\,\Vert\, p(z)\big) = \frac{1}{2} \left( - \log \lvert\Sigma_z\rvert -d + \operatorname{tr}(\Sigma_z) + \mu_z^\top\mu_z \right)
$$

where $$d$$ is the dimension of $$z$$. If $$z$$ is one-dimensional, that is, $$q_\phi(z \mid x) = \mathcal{N} (\mu_z,\sigma_z^2)$$ and $$p(z) = \mathcal{N} (0,1)$$, the one-dimensional formula (Eq. (21)) gives:

$$
\mathrm{KL}\big(q_{\phi}(z \mid x)\,\Vert\, p(z)\big) =-\log \sigma_z+\frac{1}{2}(\sigma_z^2+\mu_z^2 - 1) =-\frac{1}{2}(1 + \log \sigma_z^2 - \sigma_z^2 - \mu_z^2)
$$

**The diagonal covariance case.** In the VAE $$\Sigma_z$$ is a diagonal matrix (independent dimensions), so $$\log\lvert\Sigma_z\rvert = \sum_j \log\sigma_{z,j}^2$$ and $$\operatorname{tr}(\Sigma_z) = \sum_j \sigma_{z,j}^2$$, and the multidimensional formula simplifies to exactly the sum of $$d$$ one-dimensional results (Eq. (23) of the math foundations post): $$\mathrm{KL} = -\frac12\sum_{j=1}^{d}\left(1 + \log\sigma_{z,j}^2 - \sigma_{z,j}^2 - \mu_{z,j}^2\right)$$. In code, we simply apply the one-dimensional formula to each dimension and then sum over the $$d$$ dimensions.

### 4.3 The final form of the VAE loss

In code we always minimize a loss, so we rewrite maximizing the ELBO as minimizing its negative:

<span id="eq-vae-4"></span>

$$
\mathcal{L}(x) = -\mathrm{ELBO} = \underbrace{-\mathbb{E}_{z \sim q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big]}_{\text{reconstruction loss}} + \underbrace{\mathrm{KL}\big(q_\phi(z \mid x)\,\Vert\, p(z)\big)}_{\text{KL loss}} \tag{4}
$$

So the VAE loss is the **reconstruction loss + the KL divergence**. But between this expression and a loss that can actually be written in code there are three details that need to be spelled out. Many implementations go wrong here, so the "loss derived in theory" and the "loss in the code" look as if they do not match.

**(1) The expectation is approximated with one sample.** The reconstruction term is an expectation over $$q_\phi(z \mid x)$$ and has no closed form. The VAE paper [[1]](#ref-1) uses a Monte Carlo estimate: draw $$L$$ samples from $$q_\phi(z \mid x)$$ and average,

$$
\mathbb{E}_{z \sim q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big] \approx \frac{1}{L}\sum_{l=1}^{L}\log p_\theta(x \mid z^{(l)}), \qquad z^{(l)} = \mu + \sigma \odot \epsilon^{(l)},\ \ \epsilon^{(l)} \sim \mathcal{N}(0, I)
$$

The paper points out that $$L = 1$$ is enough when the batch is large enough (for example 100), so the code draws just **one** $$z$$ per image and computes the reconstruction loss once. The sampling uses the reparameterization of [Section 4.5](#45-reparameterization). The KL term has a closed form and needs no sampling.

**(2) The form and coefficient of the reconstruction loss are set by the likelihood.** From [Section 4.2](#42-computing-the-vae-loss):

| Likelihood $$p_\theta(x \mid z)$$ | Reconstruction loss $$-\log p_\theta(x \mid z)$$ | Code |
|---|---|---|
| Bernoulli (the probability that each pixel is 1 is $$\hat x_i$$) | $$\sum_i \operatorname{BCE}(\hat x_i, x_i)$$, with no extra coefficient | `F.binary_cross_entropy(recon_x, x, reduction='sum')` |
| Gaussian $$\mathcal{N}(\hat x, \sigma^2 I)$$ | $$\frac{1}{2\sigma^2}\sum_i (x_i - \hat x_i)^2 + \text{constant}$$ | `((recon_x - x) ** 2).sum() / (2 * sigma2)` |

In the Gaussian case the constant can be dropped, but **the coefficient $$\frac{1}{2\sigma^2}$$ cannot be dropped casually**: it determines the relative weight of the reconstruction loss and the KL loss. Multiplying the loss by $$2\sigma^2$$ (which does not change the optimum) gives

$$
\sum_i (x_i - \hat x_i)^2 + 2\sigma^2 \cdot \mathrm{KL}\big(q_\phi(z \mid x)\,\Vert\, p(z)\big)
$$

That is, "squared error + KL" is only the special case $$\sigma^2 = \frac12$$. The larger $$\sigma^2$$ is, the noisier the data is assumed to be, the larger the weight of the KL, and the less willing the model is to write information into $$z$$. This is exactly the form of β-VAE [[21]](#ref-21), $$\text{reconstruction} + \beta \cdot \mathrm{KL}$$, with $$\beta = 2\sigma^2$$.

**(3) Sum over pixels and latent dimensions rather than averaging.** The ELBO is a lower bound on the log-likelihood of **one sample**: the reconstruction term sums over all the pixels of $$x$$ (784 here) and the KL term sums over all $$d$$ dimensions of $$z$$. Summing or averaging over the batch are both fine (they differ only by a constant factor, which amounts to changing the learning rate), but the reconstruction and KL terms must use the same way. The PyTorch `F.mse_loss` and `F.binary_cross_entropy` default to `reduction='mean'`, which also averages over pixels. If the KL still sums over the $$d$$ dimensions per image, the reconstruction term is shrunk by a factor of 784 relative to it, which is equivalent to $$\sigma^2 = 784 / 2 = 392$$: the model believes that the variance of the image noise is 392 (while pixel values lie only in $$[0, 1]$$), so it gives up reconstruction entirely and only satisfies the KL. The experiment in [Section 5.4](#54-experiment-the-correct-loss-and-a-wrongly-scaled-loss) shows that the KL then drops to 0, none of the latent dimensions carries any information, and the Decoder outputs the same "average image" for every input. This phenomenon is called **posterior collapse**.

**The two decompositions do not contradict each other.** Besides the three details above, there is another common question: the first form in [Section 4.1](#41-deriving-the-vae-and-the-evidence-lower-bound-elbo) says that maximizing the ELBO makes $$q_\phi(z \mid x)$$ close to the **true posterior** $$p_\theta(z \mid x)$$, while the second form has a term that makes $$q_\phi(z \mid x)$$ close to the **prior** $$p(z)$$. The two seem to conflict, but the KL term in the second form is never minimized on its own:

- If we minimized only $$\mathrm{KL}(q_\phi(z \mid x)\Vert p(z))$$, the optimum would be $$q_\phi(z \mid x) = p(z)$$ for all $$x$$, $$z$$ would be independent of $$x$$, and the reconstruction term would become very poor. This is exactly the posterior collapse above;
- If we maximized only the reconstruction term, the Encoder would squeeze the variance close to 0 and degenerate into a plain AutoEncoder, the latent space would develop the gaps described in [Section 1.3](#13-why-the-autoencoder-cannot-generate-directly-the-latent-has-gaps), and a $$z$$ sampled from the prior would decode into something strange;
- Only the sum of the two terms equals $$\log p_\theta(x) - \mathrm{KL}(q_\phi(z \mid x)\Vert p_\theta(z \mid x))$$ of the first form. The optimal $$q_\phi(z \mid x)$$ is the true posterior: for each $$x$$ it is "narrower" than the prior and carries information about $$x$$; but averaged over all the data, $$\int q_\phi(z \mid x)\,p_{\text{data}}(x)\,dx$$ is close to the prior $$\mathcal{N}(0, I)$$, which is why we can sample from the prior to generate.

**The final form.** For a Bernoulli Decoder (which is what the code in this post uses), the loss of a batch is

<span id="eq-vae-5"></span>

$$
\mathcal{L} = \frac{1}{B}\sum_{b=1}^{B}\left[\ \sum_{i=1}^{784}\operatorname{BCE}\big(\hat x_i^{(b)}, x_i^{(b)}\big)\ \underbrace{-\ \frac{1}{2}\sum_{j=1}^{d}\Big(1 + \log\sigma_{j}^{(b)2} - \mu_{j}^{(b)2} - \sigma_{j}^{(b)2}\Big)}_{\mathrm{KL}}\ \right],\qquad \hat x^{(b)} = \operatorname{decoder}_\theta(\mu^{(b)} + \sigma^{(b)} \odot \epsilon^{(b)}) \tag{5}
$$

The official PyTorch example [[15]](#ref-15) also sums over the batch (without dividing by $$B$$); the two differ only by a constant factor. The value of this loss has a meaning of its own: it is an upper bound on $$-\log p_\theta(x)$$, in nats (natural logarithm).

### 4.4 Worked example: the KL term for one image

The KL term in [Eq. (5)](#eq-vae-5) is the KL divergence from each image's code distribution $$\mathcal N(\mu, \sigma^2)$$ to the prior. Take the one-dimensional case and use the one-dimensional formula of [Section 4.2](#42-computing-the-vae-loss) (which is Eq. (23) of [the math foundations post, Section 6.4](/deep-learning/en/math-foundation/#64-kl-between-two-gaussians) with $$d = 1$$, where $$\log$$ is the natural logarithm):

$$
\mathrm{KL}\big(\mathcal N(\mu, \sigma^2)\,\Vert\,\mathcal N(0, 1)\big) = \tfrac12\big(\mu^2 + \sigma^2 - 1 - \log\sigma^2\big)
$$

Suppose the Encoder outputs $$\mu = 1$$ and $$\sigma = 0.5$$ for some image: KL $$= \tfrac12(1 + 0.25 - 1 + 1.386) = 0.818$$ nats. Two extremes:

- $$\mu = 0$$, $$\sigma = 1$$: KL = 0, but the code is independent of the input, $$z$$ carries no information, and the Decoder can only output the "average image". This is the posterior collapse in the experiment of [Section 5.4](#54-experiment-the-correct-loss-and-a-wrongly-scaled-loss).
- $$\sigma \to 0$$: the code degenerates to a point, which is the plain AutoEncoder again, and the KL goes to infinity.

Training is a trade-off between "reconstruct accurately" (which wants different $$\mu$$ and small $$\sigma$$) and "small KL" (which wants to stay close to the prior); these are the two requirements pulling against each other in [Section 1.4](#14-the-idea-of-the-vae-represent-attributes-with-distributions-then-pull-the-distributions-toward-a-prior).

### 4.5 Reparameterization

The flow of the VAE's Encoder + Decoder in code is:

1. Starting from $$x$$, use the Encoder to predict the parameters of the normal distribution $$q_\phi(z \mid x)$$, written $$\mathcal{N} (\mu, \sigma^2)$$;
2. Sample from the normal distribution $$\mathcal{N} (\mu, \sigma^2)$$ to get $$z$$;
3. Use $$z$$ as the input of the Decoder to reconstruct $$\hat{x}$$.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/cs231n-vae-forward.png" alt="The forward pass of a VAE: the Encoder outputs a distribution over z, z is sampled, and the Decoder outputs a distribution over x">
<figcaption>The forward pass of a VAE (bottom to top). The Encoder q<sub>φ</sub>(z | x) outputs the mean μ<sub>z|x</sub> and covariance Σ<sub>z|x</sub>, and z is sampled from this Gaussian; the Decoder p<sub>θ</sub>(x | z) outputs μ<sub>x|z</sub> and Σ<sub>x|z</sub> (in practice usually only the mean). Source: CS231n slides <a href="#ref-3">[3]</a>.</figcaption>
</figure>

There is a problem here: $$z$$ is obtained by **randomly sampling** from $$q_\phi(z \mid x)$$, and the "sampling" operation is not differentiable with respect to the distribution's parameters $$\mu, \sigma$$. The implementation requires every step to be differentiable so that backpropagation works (see [the neural network basics post, Section 4](/deep-learning/en/nn-basics/#4-backpropagation-and-autograd)) and the gradient of the reconstruction loss can be passed back to the Encoder.

The VAE solves this with the reparameterization trick, which uses a property of the Gaussian distribution [[1]](#ref-1):

- First use the Encoder network to predict the parameters $$\mu, \sigma^2$$;
- Then let $$z=\mu + \sigma \odot\epsilon$$, where $$\epsilon \sim \mathcal{N} (0,I)$$ is a random variable sampled from the standard normal distribution and independent of the Encoder's parameters.

Since $$\epsilon$$ does not depend on $$\phi$$, $$z = \mu_\phi + \sigma_\phi \odot \epsilon$$ is differentiable with respect to $$\phi$$: all the randomness comes from an "external input" $$\epsilon$$, and $$\mu$$ and $$\sigma$$ take part only in ordinary multiplication and addition. This guarantees that $$z$$ follows $$\mathcal{N} (\mu, \sigma^2)$$ and also makes this step differentiable, which solves the problem.

In fact, the standard way to sample from any Gaussian $$\mathcal{N} (\mu,\sigma^2)$$ has always been to sample $$\epsilon \sim \mathcal{N} (0,1)$$ first and then compute $$z=\mu + \sigma\epsilon$$. Reparameterization just writes this step explicitly into the computation graph.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/cs231n-vae-reparameterization.png" alt="Reparameterization: epsilon is an input of the computation graph">
<figcaption>Reparameterization: first sample ε ~ N(0, I), then compute z = μ<sub>z|x</sub> + ε σ<sub>z|x</sub>. The μ and σ in the blue box are part of the computation graph and can be differentiated; the ε in the red box is an input of the graph and needs no derivative. Source: CS231n slides <a href="#ref-3">[3]</a>.</figcaption>
</figure>

### 4.6 The final flow chart of the VAE

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/vae-full-picture.png" alt="The whole VAE pipeline: probabilistic Encoder, reparameterized sampling, probabilistic Decoder">
<figcaption>The whole VAE pipeline: the probabilistic Encoder q<sub>φ</sub>(z | x) outputs the mean μ and standard deviation σ, the latent is sampled as z = μ + σ ⊙ ε, and the probabilistic Decoder p<sub>θ</sub>(x | z) outputs the reconstruction x′; training wants x′ ≈ x. The "Probilistic Decoder" in the figure should read "Probabilistic Decoder". Source: Lilian Weng's blog <a href="#ref-5">[5]</a>.</figcaption>
</figure>

### 4.7 Summary: training and generation of the VAE

| | Training (each batch) | Generation |
|---|---|---|
| 1 | The Encoder outputs $$\mu,\ \log\sigma^2 = \operatorname{encoder}_\phi(x)$$ | Sample from the prior, $$z \sim \mathcal{N}(0, I)$$ |
| 2 | Sample $$\epsilon \sim \mathcal{N}(0, I)$$, $$z = \mu + \sigma \odot \epsilon$$ (reparameterization, $$L = 1$$) | The Decoder outputs $$\hat x = \operatorname{decoder}_\theta(z)$$ |
| 3 | The Decoder outputs $$\hat x = \operatorname{decoder}_\theta(z)$$ | Use $$\hat x$$ (the probability or mean of each pixel) directly as the generated image |
| 4 | Reconstruction loss: BCE summed over pixels (or squared error times $$\frac{1}{2\sigma^2}$$) | |
| 5 | KL loss: $$-\frac12\sum_j(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2)$$ | |
| 6 | Add the two terms, average over the batch, backpropagate, and update $$\phi$$ and $$\theta$$ together | |

Generation does not need the Encoder. The Encoder is used only at training time to approximate the posterior, so that the Decoder learns to map a $$z$$ from the prior to realistic data.

## 5. VAE implementation

### 5.1 A minimal version: the closed-form KL and reparameterization

We start with a few lines that check the KL computed by hand in [Section 4.4](#44-worked-example-the-kl-term-for-one-image) and demonstrate the reparameterization of [Section 4.5](#45-reparameterization): once the sampling is written as $$z = \mu + \sigma\epsilon$$, the gradient can flow through the sampling back to $$\mu$$ and $$\sigma$$:

```python
import torch

torch.manual_seed(0)
mu = torch.tensor(1.0, requires_grad=True)
log_sigma = torch.tensor(0.5).log().requires_grad_()       # sigma = 0.5
sigma = log_sigma.exp()

# closed form of KL(N(mu, sigma^2) || N(0, 1))
kl = 0.5 * (mu ** 2 + sigma ** 2 - 1 - 2 * log_sigma)
print(round(kl.item(), 3))                                 # 0.818

eps = torch.randn(200_000)
z = mu + sigma * eps                                       # reparameterization: noise in eps
log_q = torch.distributions.Normal(mu, sigma).log_prob(z)
log_p = torch.distributions.Normal(0.0, 1.0).log_prob(z)
print(round((log_q - log_p).mean().item(), 3))             # about 0.818, matches closed form

(z ** 2).mean().backward()                                 # E[z^2] = mu^2 + sigma^2
# about 2.0 and 0.5, that is, 2*mu and 2*sigma^2
print(round(mu.grad.item(), 2), round(log_sigma.grad.item(), 2))
```

The following sections give the full model, training and experiments.

### 5.2 Core code

Below are the core code of the VAE class and the VAE loss from the official PyTorch example [[15]](#ref-15); the comments mark the formula that each line corresponds to:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(784, 400)        # Encoder hidden layer
        self.fc21 = nn.Linear(400, 20)        # outputs μ, d = 20
        self.fc22 = nn.Linear(400, 20)        # outputs log σ²
        self.fc3 = nn.Linear(20, 400)         # Decoder hidden layer
        self.fc4 = nn.Linear(400, 784)        # outputs the logits of x̂

    def encode(self, x):                      # parameters of q_φ(z|x)
        h1 = F.relu(self.fc1(x))
        return self.fc21(h1), self.fc22(h1)   # μ, log σ²   [B, 20]

    def reparameterize(self, mu, logvar):     # z = μ + σ ⊙ ε
        std = torch.exp(0.5 * logvar)         # σ = exp(½ log σ²)
        eps = torch.randn_like(std)           # ε ~ N(0, I)
        return mu + eps * std

    def decode(self, z):                      # p_θ(x|z): probability x̂ that each pixel is 1
        h3 = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))    # [B, 784], in (0, 1)

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparameterize(mu, logvar)   # one z per image (L = 1)
        return self.decode(z), mu, logvar


# reconstruction term + KL term, both summed over all elements and the batch
def loss_function(recon_x, x, mu, logvar):
    # reconstruction: -log p_θ(x|z) = BCE summed over the 784 pixels (Bernoulli likelihood)
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')

    # KL (Appendix B of the VAE paper): -½ Σ_j (1 + log σ_j² - μ_j² - σ_j²),
    # summed over the d dimensions and the batch
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return BCE + KLD                          # = -ELBO (summed over the batch)
```

A few points to note:

- The Encoder of a VAE uses layers such as Linear or Conv to encode the input into a mean and a variance. In implementations the Encoder usually outputs $$\mu$$ and $$\log{\sigma^2}$$ rather than $$\sigma$$ or $$\sigma^2$$ themselves, for two reasons:
    1. **The variance must be positive, while the output of a network can be any real number.** Let the network output $$\log\sigma^2 \in (-\infty, +\infty)$$ and turn it back into $$\sigma^2$$ with $$\exp$$; this guarantees positivity automatically, with no extra constraint or clipping;
    2. **It is numerically more stable and makes the loss easier to compute.** The KL term already contains $$\log\sigma^2$$, so the network output can be used directly, without taking the log of a $$\sigma^2$$ that may be very close to 0; when $$\sigma^2$$ is needed, use `logvar.exp()`.
- Once the Encoder has predicted $$\log \sigma^2$$, the standard deviation is $$e^{0.5\cdot \log{\sigma^2}}=e^{\log (\sigma^2)^{0.5}}=\sigma$$, which is the `torch.exp(0.5 * logvar)` in the code.

### 5.3 Full training and generation

Below we train this VAE on FashionMNIST. The only difference from [Section 5.2](#52-core-code) is that the Decoder returns logits (without the sigmoid, see [the neural network basics post, Section 3.1](/deep-learning/en/nn-basics/#31-logits-and-softmax)) and the loss uses `binary_cross_entropy_with_logits`, which is numerically more stable (when the sigmoid output is close to 0 or 1, the $$\log$$ inside `binary_cross_entropy` can easily overflow):

```python
def vae_loss(logits, x, mu, logvar):
    """Eq. (5): returns the batch-mean -ELBO and its two parts. x: [B, 784], in [0, 1]"""
    B = x.shape[0]
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")   # Σ_b Σ_i BCE
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())            # Σ_b Σ_j KL_j
    return (rec + kl) / B, rec / B, kl / B


model = VAE()                     # decode now returns self.fc4(h3), that is, logits
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(15):
    for x, _ in train_loader:     # x: [B, 1, 28, 28], in [0, 1] after ToTensor()
        x = x.view(-1, 784)
        logits, mu, logvar = model(x)
        loss, rec, kl = vae_loss(logits, x, mu, logvar)
        opt.zero_grad()
        loss.backward()
        opt.step()

# generation: sample from the prior and use only the Decoder
with torch.no_grad():
    z = torch.randn(64, 20)                        # z ~ N(0, I)
    # [64, 784], per-pixel probabilities, used directly as a grayscale image
    samples = torch.sigmoid(model.decode(z))
    samples = samples.view(64, 1, 28, 28)
```

> **Pitfalls**
>
> 1. **Use `reduction='sum'`.** The reconstruction term must be summed over pixels (point 3 of [Section 4.3](#43-the-final-form-of-the-vae-loss)). The default `'mean'` shrinks the reconstruction term by a factor of 784 and the model immediately suffers posterior collapse, see [Section 5.4](#54-experiment-the-correct-loss-and-a-wrongly-scaled-loss). If you want to use averages, divide both the reconstruction term and the KL term by the same number (for example the batch size); do not average only one of them.
> 2. **The KL sums over the latent dimensions.** `torch.sum` adds up the $$d$$ dimensions and the batch. Writing `torch.mean` also changes the ratio of the two terms.
> 3. **`logvar` is $$\log\sigma^2$$, not $$\log\sigma$$.** The standard deviation is `exp(0.5 * logvar)`. Writing `exp(logvar)` raises no error, but the variance used for sampling will not match the variance used in the KL.
> 4. **At generation time, add no noise and do not use the Encoder.** Sample $$z$$ from $$\mathcal{N}(0, I)$$ and decode it directly; the output $$\hat x$$ is the mean of the Bernoulli distribution. Some implementations sample the pixels once more from the Bernoulli distribution, which gives noisy binary images and is generally not needed.
> 5. **Use $$\mu$$ for reconstruction.** To see "what this image is reconstructed as", use `decode(mu)` rather than `decode(z)`; the latter carries sampling noise, and the result differs slightly every time.
> 6. **`F.binary_cross_entropy` requires inputs in $$[0, 1]$$.** If the data goes through `Normalize((0.5,), (0.5,))`, the range becomes $$[-1, 1]$$ and the BCE formula no longer holds (PyTorch raises an error directly). When using BCE for a VAE, use only `ToTensor()`.

### 5.4 Experiment: the correct loss and a wrongly scaled loss

We train the model of [Section 5.3](#53-full-training-and-generation) on FashionMNIST ($$d = 20$$, batch size 128, Adam with learning rate $$10^{-3}$$, 15 epochs, less than 1 minute on a CPU) and compare two losses:

- **BCE(sum) + KL**: [Eq. (5)](#eq-vae-5), the correct $$-\mathrm{ELBO}$$;
- **MSE(mean) + KL**: the way many implementations write it. The reconstruction term uses the default `reduction='mean'` of `F.mse_loss(recon_x, x)`, which averages over the batch and the 784 pixels together; the KL is first summed over the $$d$$ dimensions of each image and then averaged over the batch. The loss per image is therefore equivalent to $$\frac{1}{784}\sum_i (x_i - \hat x_i)^2 + \mathrm{KL}$$, which is the Gaussian likelihood with $$\sigma^2 = 392$$ from [Section 4.3](#43-the-final-form-of-the-vae-loss).

On the test set we evaluate both with the two terms of [Eq. (5)](#eq-vae-5) (units: nats / image):

| Loss | Reconstruction term (BCE) | KL term | Latent dimensions carrying information |
|---|---|---|---|
| BCE(sum) + KL | 227.0 | 16.1 | 14 / 20 |
| MSE(mean) + KL | 385.3 | 0.0 | 0 / 20 |

"Dimensions carrying information" are the dimensions whose average KL on the test set is above 0.01: for a dimension with KL close to 0, $$q_\phi(z_j \mid x)$$ equals $$\mathcal{N}(0, 1)$$ for all $$x$$, and this dimension encodes nothing. With the correct loss, 14 of the 20 dimensions are used and the other 6 also "collapse" to the prior; this is normal for a VAE: when there are enough dimensions, the extra ones have no reason to pay a KL cost. With the wrongly scaled loss, **all 20 dimensions collapse**:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models-1-vae/vae_recon_samples.png" alt="Reconstructions and samples from the prior under the two losses">
<figcaption>Row 1: test images. Rows 2 and 3: the correct BCE(sum) + KL; the reconstructions keep the class and outline of every garment, and sampling from N(0, I) generates all kinds of classes. Rows 4 and 5: MSE(mean) + KL; the reconstructions and the samples are all the same blurry "average image", and the Decoder completely ignores z.</figcaption>
</figure>

To show the role of the coefficient $$\frac{1}{2\sigma^2}$$ (equivalently, $$\beta = 2\sigma^2$$), we change the Decoder to a Gaussian likelihood with fixed variance, with the loss $$\frac{1}{2\sigma^2}\lVert x - \hat x\rVert^2 + \mathrm{KL}$$ (summed over pixels and dimensions, then averaged over the batch), and sweep $$\sigma^2$$ (10 epochs each):

| $$\sigma^2$$ | Equivalent $$\beta = 2\sigma^2$$ | Reconstruction squared error (per image) | KL (nats) | Dimensions carrying information |
|---|---|---|---|---|
| 0.01 | 0.02 | 8.2 | 54.5 | 20 / 20 |
| 0.1 | 0.2 | 9.6 | 21.9 | 19 / 20 |
| 0.5 | 1 | 13.8 | 8.5 | 8 / 20 |
| 2 | 4 | 20.3 | 3.6 | 4 / 20 |
| 392 | 784 | 68.0 | 0.0 | 0 / 20 |

The smaller $$\sigma^2$$ is, the more accurate the reconstruction, the larger the KL, and the more dimensions are used; the larger $$\sigma^2$$ is, the more the model prefers to keep $$q_\phi(z \mid x)$$ close to the prior. $$\sigma^2 = 392$$ corresponds exactly to the "MSE with mean" way of writing it, and the result is the same complete collapse as in the table above. In practice $$\sigma^2$$ (or $$\beta$$) is a hyperparameter that needs tuning: too small, and the latent space is not continuous and sample quality is poor; too large, and the reconstructions are blurry or even collapse.

Finally, setting the latent dimension to $$d = 2$$ lets us plot the latent space directly:

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models-1-vae/vae_latent2d.png" alt="The two-dimensional latent space">
<figcaption>Left: the code mean μ(x) of every test image, colored by class. Images of the same class cluster together, and together they roughly fill the high-probability region of N(0, I), without the large gaps of <a href="#13-why-the-autoencoder-cannot-generate-directly-the-latent-has-gaps">Section 1.3</a>. Right: decoding on a grid in the z plane (the coordinates are quantiles of the standard normal). Neighboring positions change smoothly: footwear at the bottom, tops at the top, trousers on the left and bags on the right, consistent with the class distribution in the left plot.</figcaption>
</figure>

## 6. A VAE variant: the convolutional VAE

A convolutional VAE (Conv-VAE) is built very much like the plain VAE [[16]](#ref-16); the only difference is that it is designed specifically for images: the MLPs in the Encoder are replaced by convolutional layers, and the MLPs in the Decoder are replaced by transposed convolution layers (also called deconvolution, see [the neural network basics post, Section 8.3](/deep-learning/en/nn-basics/#83-transposed-convolution)). Everything else stays the same, for example the loss computation, the latent code dimension and reparameterization.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/conv-autoencoder.png" alt="Structure of a convolutional autoencoder">
<figcaption>The structure of a convolutional autoencoder: the Encoder compresses the input image step by step with convolutions, and the Decoder reconstructs it with transposed convolutions. The latent in the figure is drawn as a feature map; the code below instead flattens the features and uses fully connected layers to output μ and log σ². Source: <a href="#ref-16">[16]</a>.</figcaption>
</figure>

Take a $$28 \times 28$$ grayscale image as an example:

```python
class ConvVAE(nn.Module):
    def __init__(self, z_dim=20, ch=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.ReLU(),            # [B, 32, 14, 14]
            nn.Conv2d(ch, 2 * ch, 4, 2, 1), nn.ReLU(),       # [B, 64, 7, 7]
            nn.Flatten())                                    # [B, 3136]
        self.fc_mu = nn.Linear(2 * ch * 7 * 7, z_dim)        # μ
        self.fc_logvar = nn.Linear(2 * ch * 7 * 7, z_dim)    # log σ²
        self.fc_dec = nn.Linear(z_dim, 2 * ch * 7 * 7)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (2 * ch, 7, 7)), nn.ReLU(),
            nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1), nn.ReLU(),   # [B, 32, 14, 14]
            nn.ConvTranspose2d(ch, 1, 4, 2, 1))                   # [B, 1, 28, 28], logits

    def forward(self, x):                                    # x: [B, 1, 28, 28]
        h = self.enc(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        # the loss is the same as in Section 5.3; flatten before summing over pixels
        return self.dec(self.fc_dec(z)), mu, logvar
```

`ConvTranspose2d(k=4, s=2, p=1)` enlarges the side length by exactly a factor of 2, matching one-to-one the reduction of `Conv2d(k=4, s=2, p=1)`. Here the latent is still a $$d$$-dimensional vector: the convolutions only extract features, and in the end the features are still flattened and passed through fully connected layers to get $$\mu, \log\sigma^2$$. The VAEs in models such as Stable Diffusion (see the overall flow in [the Stable Diffusion post](/deep-learning/en/stable-diffusion/)) instead keep the latent as a small feature map (for example $$4 \times 64 \times 64$$), where every position has its own $$\mu, \log\sigma^2$$, and the KL sums over all positions and channels; see [the LDM post](/deep-learning/en/latent-diffusion/).

## 7. VQ-VAE: discrete latents

### 7.1 Why discrete latents

VQ-VAE (Vector Quantised-VAE) [[17]](#ref-17) replaces the continuous Gaussian latent of the VAE with a **discrete** one: every vector output by the Encoder is replaced by the nearest vector in a finite codebook, so an image is represented as a small grid of integer indices, like a piece of text made of "visual words". There are three motivations for this:

1. **Much data is naturally discrete.** Language is made of words, and an image can also be described with discrete concepts such as "a dog here, grass there". A discrete latent is easier for downstream models to use.
2. **It avoids posterior collapse.** [Section 4.3](#43-the-final-form-of-the-vae-loss) showed that when the Decoder is strong enough (for example an autoregressive Decoder such as PixelCNN or a Transformer), a VAE easily ignores $$z$$. The VQ-VAE loss has no KL term that pulls $$q(z \mid x)$$ toward the prior (for the reason see [Section 7.2](#72-structure-and-formulas)), so the latent is always used.
3. **Generation can be left to a powerful autoregressive model.** Once an image has become a sequence of tokens, "generating an image" becomes "generating a token sequence", and we can directly use models that are good at discrete sequences, such as PixelCNN and the Transformer (see [the Transformer post, Section 4.1](/deep-learning/en/transformer-study/#41-the-transformer-flow-chart)), and then use the Decoder to turn the tokens back into an image. DALL·E (the first version), VQGAN and the tokenizers used in video generation all follow this idea.

Another difference from the VAE is that **the prior of VQ-VAE is not fixed**. During training the prior is assumed to be uniform; after training, a separate autoregressive model is trained to learn the true distribution of the tokens, and it serves as the prior at generation time ([Section 7.4](#74-stage-2-learning-the-prior)).

### 7.2 Structure and formulas

<figure class="ddpm-fig">
<svg viewBox="0 0 760 330" role="img" aria-label="VQ-VAE structure diagram">
  <defs>
    <marker id="va" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
    <marker id="vr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#d92d20"/></marker>
  </defs>
  <!-- codebook -->
  <rect x="300" y="10" width="160" height="70" rx="6" fill="#fff7ed" stroke="#f79009"/>
  <text x="380" y="28" text-anchor="middle" class="lane">Codebook e ∈ ℝ^(K×D)</text>
  <rect x="318" y="38" width="124" height="10" fill="#fdb022"/><rect x="318" y="50" width="124" height="10" fill="#fec84b"/><rect x="318" y="62" width="124" height="10" fill="#fedf89"/>
  <text x="470" y="40" class="sm">e₁, …, e_K</text>
  <text x="470" y="55" class="sm">one D-dim codeword per row</text>
  <!-- x -->
  <rect x="14" y="140" width="64" height="64" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="46" y="177" text-anchor="middle" class="it">x</text>
  <text x="46" y="222" text-anchor="middle" class="sm">28×28</text>
  <!-- encoder -->
  <polygon points="92,132 152,150 152,194 92,212" fill="#eef4ff" stroke="#2a6fdb"/>
  <text x="122" y="176" text-anchor="middle">E</text>
  <text x="122" y="230" text-anchor="middle" class="sm">Encoder</text>
  <!-- z_e -->
  <g stroke="#2a6fdb" fill="#dbe7ff">
    <rect x="172" y="146" width="52" height="52"/>
  </g>
  <path d="M172,159 h52 M172,172 h52 M172,185 h52 M185,146 v52 M198,146 v52 M211,146 v52" stroke="#2a6fdb" stroke-width=".7"/>
  <text x="198" y="138" text-anchor="middle" class="it">z_e(x)</text>
  <text x="198" y="216" text-anchor="middle" class="sm">7×7×D</text>
  <!-- nearest neighbour -->
  <line x1="222" y1="146" x2="304" y2="78" stroke="#475467" marker-end="url(#va)"/>
  <text x="240" y="96" text-anchor="end" class="sm">nearest codeword</text>
  <text x="240" y="111" text-anchor="end" class="sm">k = argmin‖z_e − e_j‖</text>
  <!-- indices -->
  <rect x="330" y="146" width="52" height="52" fill="#fff" stroke="#f79009"/>
  <path d="M330,159 h52 M330,172 h52 M330,185 h52 M343,146 v52 M356,146 v52 M369,146 v52" stroke="#f79009" stroke-width=".7"/>
  <text x="336.5" y="157" text-anchor="middle" class="sm">3</text><text x="349.5" y="157" text-anchor="middle" class="sm">7</text><text x="362.5" y="157" text-anchor="middle" class="sm">7</text><text x="375.5" y="157" text-anchor="middle" class="sm">1</text>
  <text x="336.5" y="170" text-anchor="middle" class="sm">5</text><text x="349.5" y="170" text-anchor="middle" class="sm">2</text><text x="362.5" y="170" text-anchor="middle" class="sm">9</text><text x="375.5" y="170" text-anchor="middle" class="sm">4</text>
  <text x="356" y="216" text-anchor="middle" class="sm">indices k, 7×7 integers</text>
  <line x1="226" y1="172" x2="326" y2="172" stroke="#475467" marker-end="url(#va)"/>
  <!-- lookup -->
  <line x1="440" y1="80" x2="458" y2="142" stroke="#475467" marker-end="url(#va)"/>
  <text x="462" y="104" class="sm">look up e_k</text>
  <line x1="384" y1="172" x2="442" y2="172" stroke="#475467" marker-end="url(#va)"/>
  <!-- z_q -->
  <rect x="446" y="146" width="52" height="52" fill="#fef0c7" stroke="#f79009"/>
  <path d="M446,159 h52 M446,172 h52 M446,185 h52 M459,146 v52 M472,146 v52 M485,146 v52" stroke="#f79009" stroke-width=".7"/>
  <text x="474" y="138" class="it">z_q(x)</text>
  <text x="472" y="216" text-anchor="middle" class="sm">7×7×D</text>
  <!-- decoder -->
  <polygon points="518,150 578,132 578,212 518,194" fill="#ecfdf3" stroke="#12b76a"/>
  <text x="548" y="176" text-anchor="middle">D</text>
  <text x="548" y="230" text-anchor="middle" class="sm">Decoder</text>
  <line x1="500" y1="172" x2="516" y2="172" stroke="#475467" marker-end="url(#va)"/>
  <line x1="154" y1="172" x2="170" y2="172" stroke="#475467" marker-end="url(#va)"/>
  <line x1="80" y1="172" x2="90" y2="172" stroke="#475467" marker-end="url(#va)"/>
  <line x1="580" y1="172" x2="600" y2="172" stroke="#475467" marker-end="url(#va)"/>
  <rect x="604" y="140" width="64" height="64" fill="#f2f4f7" stroke="#98a2b3"/>
  <text x="636" y="177" text-anchor="middle" class="it">x̂</text>
  <!-- straight-through -->
  <path d="M472,200 C472,262 198,262 198,202" fill="none" stroke="#d92d20" stroke-dasharray="5 4" marker-end="url(#vr)"/>
  <text x="335" y="276" text-anchor="middle" class="sm" style="fill:#d92d20">Backward: ∂L/∂z_q is copied to z_e unchanged (straight-through)</text>
  <!-- losses -->
  <text x="690" y="150" class="sm">Recon. loss</text>
  <text x="690" y="166" class="sm">−log p(x|z_q)</text>
  <text x="380" y="305" text-anchor="middle" class="sm">Codebook loss ‖sg[z_e] − e‖² updates only the codebook; commitment loss β‖z_e − sg[e]‖² updates only the Encoder</text>
</svg>
<figcaption>Redrawn following the idea of Figure 1 of the VQ-VAE paper. Each D-dimensional vector output by the Encoder is replaced by the nearest one in the codebook; argmin is not differentiable, so the gradient jumps directly from z_q to z_e (red dashed line).</figcaption>
</figure>

| Symbol | Meaning | Code | Shape (the experiment in this post) |
|---|---|---|---|
| $$z_e(x)$$ | The continuous feature output by the Encoder | `z_e` | `[B, D, 7, 7]`, $$D = 16$$ |
| $$e \in \mathbb{R}^{K \times D}$$ | The codebook, $$K$$ codewords of $$D$$ dimensions | `codebook.weight` | `[64, 16]` |
| $$k$$ | The index of the codeword chosen at each position | `idx` | `[B, 7, 7]`, values $$0..K-1$$ |
| $$z_q(x) = e_k$$ | The quantized feature | `z_q` | `[B, D, 7, 7]` |
| $$\operatorname{sg}[\cdot]$$ | stop-gradient: unchanged in the forward pass, gradient 0 | `.detach()` | — |
| $$\beta$$ | The weight of the commitment loss | `beta` | 0.25 |

**Quantization.** For each spatial position of $$z_e(x)$$, find the codeword in the codebook with the smallest Euclidean distance:

$$
k = \arg\min_{j \in \{1,\dots,K\}} \lVert z_e(x) - e_j \rVert_2, \qquad z_q(x) = e_k
$$

In VAE terms, the approximate posterior is a one-hot distribution: $$q(z = k \mid x) = 1$$ and 0 elsewhere. This is deterministic, with no sampling and hence no need for reparameterization.

**Why there is no KL term.** During training we take a uniform prior $$p(z = k) = 1/K$$. For a one-hot $$q$$:

$$
\mathrm{KL}(q(z \mid x)\,\Vert\, p(z)) = \sum_k q(k \mid x)\log\frac{q(k \mid x)}{p(k)} = 1 \cdot \log\frac{1}{1/K} = \log K
$$

It is a constant independent of the parameters and has no effect on the optimization, so it is dropped from the loss. That is, the ELBO of VQ-VAE keeps only the reconstruction term.

**The three loss terms.** The training objective of [[17]](#ref-17) is

<span id="eq-vq-1"></span>

$$
\mathcal{L}_{\text{VQ}} = \underbrace{-\log p\big(x \mid z_q(x)\big)}_{\text{reconstruction loss}} + \underbrace{\big\lVert \operatorname{sg}[z_e(x)] - e \big\rVert_2^2}_{\text{codebook loss}} + \underbrace{\beta\,\big\lVert z_e(x) - \operatorname{sg}[e] \big\rVert_2^2}_{\text{commitment loss}} \tag{6}
$$

Here $$e$$ means the codeword $$e_k$$ chosen at each position. Each of the three terms has its own job:

- The **reconstruction loss** updates the Encoder and the Decoder (it reaches the Encoder through the straight-through gradient, see below). It **cannot update the codebook**: the forward pass uses $$e_k$$, but the straight-through gradient skips the quantization step, so the codebook receives no gradient from the reconstruction loss.
- The **codebook loss** updates only the codebook: it pulls the chosen codeword $$e_k$$ toward the Encoder's output $$z_e(x)$$. $$z_e$$ is under stop-gradient, so this term does not affect the Encoder. The effect is similar to k-means: each codeword moves to the center of the $$z_e$$ assigned to it.

- The **commitment loss** updates only the Encoder: it makes $$z_e(x)$$ stay close to the codeword it chose, "committing" to that codeword. Without this term, if the codebook moves more slowly than the Encoder, $$z_e$$ can keep growing and jump back and forth between codewords. The paper uses $$\beta = 0.25$$ and finds that the results are insensitive to $$\beta$$ between 0.1 and 2.0.

**The straight-through estimator.** $$\arg\min$$ is not differentiable, so the gradient of the reconstruction loss cannot pass from $$z_q$$ to $$z_e$$. VQ-VAE's solution is: use $$z_q$$ in the forward pass, and in the backward pass **pretend that quantization is the identity map**, taking $$\partial\mathcal{L}/\partial z_q$$ unchanged as $$\partial\mathcal{L}/\partial z_e$$. Because $$z_e$$ and $$z_q$$ are close in the $$D$$-dimensional space (which the commitment loss guarantees), the direction of this approximate gradient is reasonable: it tells the Encoder "if the output moves in this direction, the reconstruction gets better", and at the next quantization a more suitable codeword may be chosen. In code it takes one line:

$$
z_q^{\text{st}} = z_e + \operatorname{sg}[z_q - z_e]
$$

In the forward pass its value equals $$z_q$$; in the backward pass the $$\operatorname{sg}[\cdot]$$ part has gradient 0, and the derivative with respect to $$z_e$$ is the identity matrix.

### 7.3 Implementation

```python
class VectorQuantizer(nn.Module):
    def __init__(self, K=64, D=16, beta=0.25):
        super().__init__()
        self.K, self.D, self.beta = K, D, beta
        self.codebook = nn.Embedding(K, D)                    # e: [K, D]
        self.codebook.weight.data.uniform_(-1 / K, 1 / K)

    def forward(self, z_e):                                   # z_e: [B, D, H, W]
        B, D, H, W = z_e.shape
        z = z_e.permute(0, 2, 3, 1).reshape(-1, D)            # one vector per position
        e = self.codebook.weight                              # [K, D]
        # ||z - e_j||² = ||z||² - 2 z·e_j + ||e_j||²: all distances at once
        dist = z.pow(2).sum(1, keepdim=True) - 2 * z @ e.T + e.pow(2).sum(1)   # [BHW, K]
        idx = dist.argmin(1)                                  # k = argmin_j ||z_e - e_j||
        z_q = e[idx].view(B, H, W, D).permute(0, 3, 1, 2)     # z_q = e_k  [B, D, H, W]

        codebook_loss = F.mse_loss(z_q, z_e.detach())  # ||sg[z_e] - e||², codebook only
        commit_loss = F.mse_loss(z_e, z_q.detach())    # ||z_e - sg[e]||², Encoder only
        # straight-through: forward = z_q, backward ∂/∂z_e = I
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, codebook_loss + self.beta * commit_loss, idx.view(B, H, W)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.ReLU(), nn.Conv2d(c, c, 3, padding=1),
                                 nn.ReLU(), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x + self.net(x)


class VQVAE(nn.Module):
    def __init__(self, K=64, D=16, ch=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.ReLU(),             # 28 -> 14
            nn.Conv2d(ch, ch, 4, 2, 1),                       # 14 -> 7
            ResBlock(ch), ResBlock(ch), nn.ReLU(),
            nn.Conv2d(ch, D, 1))                              # z_e: [B, D, 7, 7]
        self.vq = VectorQuantizer(K, D)
        self.decoder = nn.Sequential(
            nn.Conv2d(D, ch, 3, padding=1),
            ResBlock(ch), ResBlock(ch), nn.ReLU(),
            nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.ReLU(),   # 7 -> 14
            nn.ConvTranspose2d(ch, 1, 4, 2, 1))               # 14 -> 28, outputs logits

    def forward(self, x):
        z_e = self.encoder(x)
        z_q, vq_loss, idx = self.vq(z_e)
        return self.decoder(z_q), vq_loss, idx

    def decode_indices(self, idx):                            # indices [B, 7, 7] -> image
        z_q = self.vq.codebook(idx).permute(0, 3, 1, 2)       # codebook lookup [B, D, 7, 7]
        return torch.sigmoid(self.decoder(z_q))


# one training step: Eq. (6)
logits, vq_loss, _ = model(x)  # x: [B, 1, 28, 28], in [0, 1]
# reconstruction loss per image
rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
# vq_loss is an element-wise mean; scale it back to "per image" to match rec
loss = rec + 784 * vq_loss
```

The structure matches the paper: two stride-2 convolutions, two residual blocks (see [the neural network basics post, Section 9](/deep-learning/en/nn-basics/#9-residual-connections)), and a symmetric Decoder; the codebook size $$K$$ and the codeword dimension $$D$$ are both far smaller than the ImageNet setting in the paper ($$K = 512$$), because FashionMNIST is much simpler.

> **Pitfalls**
>
> 1. **The position of `detach` decides who gets updated.** In the codebook loss it is `z_e` that is detached, and in the commitment loss it is `z_q`; if you swap them, the codebook chases itself and the Encoder chases itself, and neither side learns anything.
> 2. **Write the straight-through estimator as `z_e + (z_q - z_e).detach()`.** Writing `z_q.detach()` means the Encoder receives no reconstruction gradient at all; using `z_q` directly makes the gradient stop at the codebook (the gradient of `e[idx]` goes only to the codebook), so the Encoder again learns nothing from the reconstruction.
> 3. **`permute` first, then `reshape`.** `z_e` is `[B, D, H, W]`; first move $$D$$ to the last dimension so that there is "one $$D$$-dimensional vector per position"; a direct `view(-1, D)` mixes the channels of different positions, raising no error but giving wrong results.
> 4. **The scales of the loss terms must match.** `F.mse_loss` averages over all elements by default, while the reconstruction loss is summed over pixels. The ratio between the two changes the effective weights of the commitment and codebook losses, for the same reason as in [Section 4.3](#43-the-final-form-of-the-vae-loss). This post multiplies the VQ term by 784 to align it with the "per image" scale; you can also use means for everything, as long as the ratio stays consistent.
> 5. **Watch the codebook utilization.** Some codewords may never be chosen (dead codes); they receive no gradient from the codebook loss and are never updated. During training, monitor how many codewords are used and the perplexity ([Section 7.5](#75-experiment); see [the LLM basics post, Section 2.2](/deep-learning/llm-basics/#22-训练目标交叉熵和困惑度)). When utilization is too low, you can update the codebook with EMA (see [the neural network basics post, Section 6.3](/deep-learning/en/nn-basics/#63-ema-a-moving-average-of-the-parameters)), or reset long-unused codewords to random $$z_e$$ ([Section 7.6](#76-common-improvements)).
> 6. **The scale of the codebook initialization.** If the codewords are initialized too far from the distribution of $$z_e$$, all positions will choose the same one or two codewords at the start. The paper and most implementations initialize with a very small uniform distribution; you can also initialize with k-means on the $$z_e$$ of the first batch.

### 7.4 Stage 2: learning the prior

After VQ-VAE is trained, every training image can be turned into a $$7 \times 7$$ grid of indices. At this point the codebook and the Decoder are frozen, and a separate **autoregressive model** is trained to learn the distribution $$p(k_1, k_2, \dots, k_{49})$$ of these indices:

$$
p(k_1, \dots, k_{N}) = \prod_{n=1}^{N} p(k_n \mid k_1, \dots, k_{n-1})
$$

That is, the grid is unrolled in raster order (left to right, top to bottom) into a sequence of length 49; at each step the model predicts the categorical distribution of the next token from the preceding tokens, and it is trained with cross-entropy (see [the neural network basics post, Section 3.2](/deep-learning/en/nn-basics/#32-cross-entropy-and-one-hot)), exactly like a language model. The paper [[17]](#ref-17) used PixelCNN, and later work mostly uses Transformers. At generation time:

1. Sample the 49 indices one by one with the autoregressive model;
2. Look up the codebook to get $$z_q$$;
3. Decode into an image with the Decoder.

This post uses a small 3-layer Transformer (causal attention, the same structure as GPT):

```python
class TinyGPT(nn.Module):
    """Prior p(k_1..k_49): flatten the 7x7 index grid into a length-49 sequence
    and predict the next token"""
    def __init__(self, K=64, L=49, d=128, n_layer=3, n_head=4):
        super().__init__()
        self.K, self.L = K, L
        self.tok = nn.Embedding(K + 1, d)                     # extra id K = start token <BOS>
        self.pos = nn.Parameter(torch.zeros(1, L, d))         # learnable positional encoding
        layer = nn.TransformerEncoderLayer(d, n_head, 4 * d, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layer)
        self.head = nn.Linear(d, K)
        # causal mask: position n can only see the positions before it
        self.register_buffer("mask", torch.triu(torch.full((L, L), float("-inf")), 1))

    def forward(self, seq):                                   # seq: [B, 49], values 0..K-1
        # shift right by one: the input is <BOS>, k_1..k_48
        inp = torch.cat([torch.full_like(seq[:, :1], self.K), seq[:, :-1]], 1)
        h = self.tok(inp) + self.pos
        # [B, 49, K]: the n-th output predicts k_n
        return self.head(self.blocks(h, mask=self.mask))

    @torch.no_grad()
    def sample(self, n, temperature=1.0):
        seq = torch.zeros(n, self.L, dtype=torch.long)
        for i in range(self.L):                               # position by position, 49 passes
            logits = self(seq)[:, i] / temperature
            seq[:, i] = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
        return seq


# training: tokens are the indices [N, 49] of the training set under the frozen VQ-VAE
loss = F.cross_entropy(prior(tokens).reshape(-1, K), tokens.reshape(-1))

# generation
idx = prior.sample(64).view(64, 7, 7)
images = vqvae.decode_indices(idx)                            # [64, 1, 28, 28]
```

At generation step $$i$$ only the output at position $$i$$ is used: because of the causal mask (see [the LLM basics post, Section 4.2](/deep-learning/llm-basics/#42-因果掩码)), it depends only on the first $$i-1$$ tokens that have already been sampled, and the positions that are not yet filled (initially 0) do not affect the result.

### 7.5 Experiment

We train the VQ-VAE of [Section 7.3](#73-implementation) on FashionMNIST ($$K = 64$$, $$D = 16$$, latent $$7 \times 7$$, batch size 128, Adam with learning rate $$10^{-3}$$, 8 epochs), and then train the prior of [Section 7.4](#74-stage-2-learning-the-prior) on the indices of the training set (6 epochs). The total is about 16 minutes on a CPU.

Test-set metrics during training:

| epoch | Reconstruction BCE (nats / image) | Codewords used | perplexity |
|---|---|---|---|
| 1 | 222.0 | 42 / 64 | 25.0 |
| 2 | 212.4 | 63 / 64 | 44.9 |
| 4 | 207.5 | 64 / 64 | 46.2 |
| 8 | 205.1 | 64 / 64 | 48.2 |

The perplexity is defined as $$\exp\big(-\sum_k p_k \log p_k\big)$$, where $$p_k$$ is the frequency with which codeword $$k$$ is chosen over all positions of the test set. It can be read as "how many codewords are used, effectively uniformly": if all 64 codewords are used equally often, the perplexity is 64; if only one is ever used, it is 1. Here only 42 codewords are used in epoch 1, all of them are used afterwards, and the perplexity is about 48, so there are no dead codewords.

Some numbers for comparison:

- The raw size of an 8-bit $$28 \times 28$$ grayscale image is 6272 bits; VQ-VAE represents it as 49 indices, each $$\log_2 64 = 6$$ bits, 294 bits in total, a compression of about 21 times;
- The cross-entropy of the prior on the test set is 1.80 nats / token, that is, about 127 bits per image. In other words, the learned prior compresses the "combination of indices" further, to less than half of the uniform code (294 bits): it has learned which index combinations look like a garment;
- The reconstruction BCE of 205.1 is lower than the VAE's 227.0 in [Section 5.4](#54-experiment-the-correct-loss-and-a-wrongly-scaled-loss). But the comparison is not fair: the 20-dimensional latent of the VAE carries only the 16 nats of the KL term (about 23 bits), while the latent of VQ-VAE can carry up to 294 bits. The point here is that a discrete token grid preserves spatial structure and can represent far more detail than a single vector.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models-1-vae/vq_recon.png" alt="Reconstruction comparison of VAE and VQ-VAE">
<figcaption>Row 1: test images. Row 2: the VAE of <a href="#54-experiment-the-correct-loss-and-a-wrongly-scaled-loss">Section 5.4</a> reconstructing with the code mean μ; it keeps only the rough class and outline, so the sandal becomes a solid shoe and the print disappears. Row 3: VQ-VAE reconstructing with 7×7 indices; the open-work sandal, the pattern on the sweater and the handle of the bag are all preserved.</figcaption>
</figure>

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models-1-vae/vq_samples.png" alt="Samples from VQ-VAE">
<figcaption>Top: the 49 indices are sampled one by one with the Transformer prior of <a href="#74-stage-2-learning-the-prior">Section 7.4</a>, then looked up in the codebook and decoded, generating different classes such as trousers, tops, bags and sneakers. Bottom: each of the 49 indices is drawn uniformly at random from the 64 codewords; the decoded result is a meaningless collage of textures. The codebook and the Decoder are exactly the same; the only difference is the prior. This shows that VQ-VAE by itself cannot generate directly; it needs the stage-2 prior.</figcaption>
</figure>

### 7.6 Common improvements

**EMA update of the codebook.** The appendix of the paper [[17]](#ref-17) gives an alternative to the codebook loss: instead of gradients, it uses an exponential moving average (EMA) to set each codeword directly to the mean of the $$z_e$$ assigned to it. For the $$j$$-th codeword, suppose $$n_j$$ vectors $$\{z_{e,1}, \dots, z_{e,n_j}\}$$ in the current batch are assigned to it, with decay rate $$\gamma = 0.99$$:

$$
N_j \leftarrow \gamma N_j + (1-\gamma)\,n_j, \qquad m_j \leftarrow \gamma m_j + (1-\gamma)\sum_{i=1}^{n_j} z_{e,i}, \qquad e_j = \frac{m_j}{N_j}
$$

This is an online version of k-means. The loss then keeps only the reconstruction and commitment terms. EMA converges faster and more stably, and is the default in most open-source implementations:

```python
@torch.no_grad()
def ema_update(self, z, idx, gamma=0.99, eps=1e-5):  # z: [BHW, D], idx: [BHW]
    onehot = F.one_hot(idx, self.K).type(z.dtype)    # [BHW, K]
    # N_j: number of vectors assigned to each codeword (moving average)
    self.N.mul_(gamma).add_(onehot.sum(0), alpha=1 - gamma)
    # m_j: sum of the assigned vectors (moving average)  [K, D]
    self.m.mul_(gamma).add_(onehot.T @ z, alpha=1 - gamma)
    n = self.N.sum()
    N = (self.N + eps) / (n + self.K * eps) * n              # Laplace smoothing, avoids /0
    self.codebook.weight.copy_(self.m / N.unsqueeze(1))      # e_j = m_j / N_j
```

**Resetting dead codewords.** Periodically find the codewords that have rarely been chosen recently and replace them with randomly picked $$z_e$$ from the current batch; this can significantly improve codebook utilization.

**Improved distance and codebook dimension.** Later work (such as ViT-VQGAN) found that first L2-normalizing both $$z_e$$ and the codewords (that is, finding the nearest neighbor by cosine similarity) and doing the lookup in a low-dimensional space (for example 32 dimensions or even lower) gives much higher codebook utilization.

## 8. Follow-up work

### 8.1 Follow-ups to VQ-VAE: VQ-VAE-2, VQGAN, FSQ

| Method | Change relative to VQ-VAE | Effect |
|---|---|---|
| VQ-VAE-2 [[18]](#ref-18) | Two-level (top / bottom) latent hierarchy; the prior is a PixelCNN with self-attention | The top level handles the global structure and the bottom level the details; generation quality at $$256 \times 256$$ is close to BigGAN |
| VQGAN [[19]](#ref-19) | The reconstruction loss adds a perceptual loss (LPIPS) and a PatchGAN discriminator; the prior becomes a Transformer | Details stay sharp at higher compression rates; its autoencoder was later adopted by [Latent Diffusion](/deep-learning/en/latent-diffusion/) (the VQ-regularized version) |
| FSQ [[20]](#ref-20) | No codebook: bound each dimension of $$z_e$$ and round it directly to one of a few integers (for example $$\{-2,\dots,2\}$$); the combinations over the dimensions form an implicit codebook | No codebook loss, commitment loss or EMA needed, and there are almost no dead codewords |
| LFQ of MAGVIT-v2 [[20]](#ref-20) | The codeword dimension is reduced to 0: every dimension takes only $$\pm 1$$, with a codebook size of $$2^{18}$$ | Supports a very large codebook; together with a video tokenizer, it lets language-model-style generation beat diffusion models on images and videos |
| VideoGPT [[20]](#ref-20) | A VQ-VAE with 3D convolutions compresses video into spatio-temporal tokens, and GPT serves as the prior | Carries the two-stage VQ-VAE + autoregressive-prior idea directly over to video |

MAGVIT-v2 [[20]](#ref-20) summarizes visual tokenizers within the VQ-VAE framework, which makes a good summary of this section. For a video $$V \in \mathbb{R}^{T \times H \times W \times 3}$$, a CNN Encoder compresses it into features $$Z = \operatorname{Enc}(V) \in \mathbb{R}^{T' \times H' \times W' \times D}$$; every $$D$$-dimensional vector $$z$$ is replaced by the nearest codeword $$q(z)$$ in the codebook $$C \in \mathbb{R}^{K \times D}$$; and the Decoder reconstructs $$\hat V = \operatorname{Dec}(q(Z))$$ from the quantized features. Keeping only the indices of the codewords, the video becomes $$T' \times H' \times W'$$ discrete tokens with values in $$\{1, \dots, K\}$$, which can be handed to a language-model-style prior. This is exactly the same as the VQ-VAE of [Section 7.2](#72-structure-and-formulas), with only an added time dimension (here Enc and Dec stand for the Encoder and the Decoder, to avoid confusion with the codeword dimension $$D$$).

### 8.2 Variants of the VAE itself

| Method | Change | Key points |
|---|---|---|
| β-VAE [[21]](#ref-21) | The loss becomes $$\text{reconstruction} + \beta \cdot \mathrm{KL}$$ with $$\beta > 1$$ | Pushes the dimensions more strongly toward the independent prior and learns a more "disentangled" latent (each dimension corresponds to one attribute), at the cost of blurrier reconstructions; [Section 4.3](#43-the-final-form-of-the-vae-loss) explains the equivalence between $$\beta$$ and $$\sigma^2$$ of the Gaussian likelihood |
| Conditional VAE (CVAE) | Both the Encoder and the Decoder take an extra condition $$c$$ (such as the class): $$q_\phi(z \mid x, c)$$, $$p_\theta(x \mid z, c)$$ | At generation time, specifying $$c$$ generates the specified class |
| KL-VAE in SD | The latent is kept as a $$4 \times 64 \times 64$$ feature map, the KL weight is very small (about $$10^{-6}$$), and the reconstruction loss adds a perceptual loss and a GAN loss | The goal is not to sample from the prior but to build a nearly lossless compressor, leaving generation to the diffusion model; see [the LDM post](/deep-learning/en/latent-diffusion/) |

## 9. Summary

| | VAE | VQ-VAE |
|---|---|---|
| latent | Continuous vector, $$q_\phi(z \mid x) = \mathcal N(\mu, \operatorname{diag}(\sigma^2))$$ | Discrete index into the codebook (nearest neighbor) |
| Prior | Fixed $$\mathcal N(0, I)$$ | Learned separately in stage 2 (PixelCNN, Transformer) |
| loss | Reconstruction (summed over pixels) + KL (closed form) | Reconstruction + codebook loss + commitment loss |
| Non-differentiable step | Sampling: reparameterization $$z = \mu + \sigma \odot \epsilon$$ | argmin: straight-through estimator |
| Generation | $$z \sim \mathcal N(0, I)$$, one decoding pass | The prior samples the indices autoregressively, then decode |
| Common problems | Blurry samples; wrongly scaled loss causes posterior collapse | Low codebook utilization (dead codewords) |
| Later use | KL-VAE in SD (nearly lossless compressor) | VQGAN, video tokenizers |

## 10. Self-check

1. Why can't a plain AutoEncoder generate by sampling directly from the latent space? Which loss term of the VAE solves this problem?
2. Why can't $$p_\theta(x) = \int p(z)\,p_\theta(x \mid z)\,dz$$ be computed? Why can't we simply sample from $$p(z)$$ and do Monte Carlo (see [the math foundations post, Section 3.4](/deep-learning/en/math-foundation/#34-monte-carlo-estimation))?
3. Write down the difference between $$\log p_\theta(x)$$ and the ELBO. When is the lower bound tight?
4. In [Section 4.4](#44-worked-example-the-kl-term-for-one-image), what is the KL for $$\mu = 1$$, $$\sigma = 0.5$$? And for $$\mu = 0$$, $$\sigma = 1$$? What is the problem with the latter?
5. Why does reparameterization let the gradient flow back to the Encoder?
6. Why does `F.mse_loss(recon_x, x)` (mean by default) plus a summed KL make all latent dimensions carry no information? What is the corresponding $$\sigma^2$$?
7. What are the benefit and the cost of $$\beta > 1$$ in β-VAE?
8. Why is there no KL term in VQ-VAE? How does the gradient flow when argmin is not differentiable?
9. Why does VQ-VAE need a stage-2 prior? Why does the VAE not need one?

<details markdown="1">
<summary>Answers</summary>

1. It only requires that encoding followed by decoding recovers the input, and does not constrain the distribution of the latents; between the code points there are gaps the Decoder has never seen, and a randomly drawn latent often decodes to something meaningless. The KL term pulls the encoding distribution of every image toward $$\mathcal N(0, I)$$, so that the high-probability region of the prior is covered.
2. $$z$$ is a continuous high-dimensional variable and the integral has no closed form. When sampling from $$p(z)$$, for a given $$x$$ most $$z$$ have $$p_\theta(x \mid z)$$ close to 0, so a very large number of samples is needed for an accurate estimate; the VAE uses the Encoder $$q_\phi(z \mid x)$$ to sample only near the $$z$$ that "could generate $$x$$".
3. $$\log p_\theta(x) - \mathrm{ELBO} = \mathrm{KL}\big(q_\phi(z \mid x)\,\Vert\,p_\theta(z \mid x)\big) \ge 0$$. The bound is tight when the Encoder equals the true posterior.
4. 0.818 nats; 0. The latter's encoding is independent of the input, $$z$$ carries no information, and the Decoder can only output the average image (posterior collapse).
5. Sampling $$z \sim \mathcal N(\mu, \sigma^2)$$ itself is not differentiable; after writing $$z = \mu + \sigma\epsilon$$ with $$\epsilon \sim \mathcal N(0, 1)$$, $$z$$ is a deterministic function of $$\mu$$ and $$\sigma$$, the randomness comes from $$\epsilon$$, which does not depend on the parameters, and the chain rule can be applied directly.
6. The reconstruction term of a Gaussian likelihood is $$\frac{1}{2\sigma^2}\lVert x - \hat x\rVert^2$$. Averaging over the 784 pixels makes the coefficient $$\frac{1}{784}$$, that is, $$\sigma^2 = 392$$: the weight of the reconstruction term is too small, and the model finds it most worthwhile to make the KL 0 (all dimensions close to the prior).
7. The benefit is that the latent dimensions are more independent and more "disentangled"; the cost is blurrier reconstructions and fewer dimensions carrying information.
8. The posterior of VQ-VAE is a deterministic one-hot, and with a uniform prior the KL is the constant $$\log K$$, which has no effect on training, so it is dropped. The gradient of argmin uses the straight-through estimator: the forward pass uses the quantized $$z_q$$, and the backward pass copies the gradient of $$z_q$$ directly to $$z_e$$.
9. During training the prior of VQ-VAE is uniform, but the actual distribution of codeword usage is far from uniform and there are dependencies between positions, so sampling uniformly gives noise; therefore after training an autoregressive model learns the distribution of codeword sequences. The KL term of the VAE already pulls the encoding distribution toward $$\mathcal N(0, I)$$ during training, so we can sample from it directly.

</details>

## 11. Key takeaways

- **What does the VAE maximize?** The lower bound ELBO of the log-likelihood $$\log p_\theta(x)$$, $$\text{ELBO} = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - \mathrm{KL}(q_\phi(z \mid x)\Vert p(z))$$. The gap between the bound and the true value is $$\mathrm{KL}(q_\phi(z \mid x)\Vert p_\theta(z \mid x))$$.
- **How is the loss written?** $$-\mathrm{ELBO}$$ = reconstruction loss summed over pixels + KL summed over latent dimensions. The reconstruction expectation is approximated with one sample; the KL has the closed form $$-\frac12\sum_j(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2)$$.
- **Why is the MSE way of writing it error-prone?** The reconstruction term of a Gaussian likelihood is $$\frac{1}{2\sigma^2}\lVert x - \hat x\rVert^2$$, and the coefficient sets the trade-off with the KL ($$\beta = 2\sigma^2$$); averaging over pixels is equivalent to $$\sigma^2 = 392$$ and causes posterior collapse.
- **What does reparameterization solve?** Sampling is not differentiable; after writing $$z = \mu + \sigma\odot\epsilon$$, the randomness comes from the external input $$\epsilon$$, and the gradient can flow back to the Encoder.
- **How does VQ-VAE differ from the VAE?** The latent is a discrete index into the codebook; the posterior is a deterministic one-hot, and the KL is the constant $$\log K$$ and is dropped; the loss has three terms, reconstruction + codebook + commitment; argmin is not differentiable, so the straight-through estimator is used; the prior is learned separately in stage 2 with an autoregressive model.
- **Pitfalls:** using the default `reduction='mean'` for the reconstruction term while the KL is summed per image causes posterior collapse; `logvar` is $$\log\sigma^2$$, not $$\log\sigma$$; in VQ-VAE the position of `detach` decides which parameters the codebook loss and the commitment loss each update.
