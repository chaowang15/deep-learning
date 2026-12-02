---
date: 2026-11-04 21:53:00 -0800
tags: [GAN]
keywords: >-
  GAN, minimax objective, optimal discriminator, Jensen-Shannon divergence, non-saturating loss, mode collapse, DCGAN, conditional GAN, WGAN, WGAN-GP, spectral normalization, hinge loss, PatchGAN, Pix2Pix, CycleGAN, StyleGAN, VQGAN.
summary: >-
  A full derivation of GAN from the two-player game: the value function, the optimal discriminator, the JS-divergence optimum, vanishing gradients of the original generator loss versus the non-saturating loss, and training difficulties such as mode collapse. Line-by-line MLP GAN and DCGAN code with FashionMNIST and 8-Gaussians experiments, then cGAN, WGAN-GP, spectral norm, Pix2Pix, CycleGAN, StyleGAN and VQGAN.
layout: note
lang: en
title: "GAN: theory, derivation and implementation"
description: "GAN from the minimax objective to the optimal discriminator and JS divergence, the non-saturating loss, training pitfalls, MLP GAN and DCGAN code with experiments, and variants: cGAN, WGAN-GP, spectral norm, PatchGAN, StyleGAN and VQGAN."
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

# GAN: theory, derivation and implementation

A GAN (Generative Adversarial Network) [[1]](#ref-1) learns to generate data through the competition of two networks: the generator "forges" and the discriminator "tells real from fake". The two are trained in alternation and push each other forward, until the data the generator produces can no longer be told apart from real data even by the discriminator. Unlike [the VAE](/deep-learning/en/generative-models-1-vae/), a GAN writes down no probability density and does not maximize a likelihood; it learns to "sample" directly through a two-player game.

This post first explains from scratch what a generative model is after and why a GAN trains its generator against an "adversary" ([Section 1](#1-background-the-two-player-game)), then derives its objective function, the optimal discriminator and the global optimum in full, and analyzes the gradient problems and common difficulties in training ([Section 3](#3-gan-theory-and-derivation)); [Section 4](#4-implementation) gives the code and experiments for MLP GAN and DCGAN; [Section 5](#5-variants-of-gan) introduces the main later variants, including WGAN, Pix2Pix, StyleGAN and VQGAN. The prerequisites are listed at the end of [Section 0](#0-roadmap).

## References

The derivations in this post mainly follow the original GAN paper [1], Goodfellow's NIPS 2016 tutorial [2] and Lilian Weng's blog [4]; the code follows PyTorch-GAN [8] and the official PyTorch DCGAN tutorial [9]. Specific sources are marked with [n] in the text.

- <a id="ref-1"></a>**[1] The original GAN paper**: Goodfellow et al. *Generative Adversarial Nets*. NeurIPS 2014. [arxiv.org/abs/1406.2661](https://arxiv.org/abs/1406.2661). The value function, the optimal discriminator (Proposition 1), the global optimum (Theorem 1) and the training algorithm all come from this paper.
- <a id="ref-2"></a>**[2] A tutorial by the author himself**: Goodfellow. *NIPS 2016 Tutorial: Generative Adversarial Networks*. [arxiv.org/abs/1701.00160](https://arxiv.org/abs/1701.00160). It explains the non-saturating loss, examples of non-convergence and mode collapse very clearly.
- <a id="ref-3"></a>**[3] Stanford CS231n Lecture 12**: [Video (starting at the GAN part)](https://www.youtube.com/watch?v=5WoItGTWV54&t=1592s). The game diagram in [Section 1](#1-background-the-two-player-game) comes from these slides, and the structure diagram of the DCGAN generator in [Section 4.2](#42-architecture-tricks) (Figure 1 of the DCGAN paper) is also cropped from them.
- <a id="ref-4"></a>**[4] A blog with the complete derivation**: Lilian Weng. *From GAN to WGAN*. [lilianweng.github.io/posts/2017-08-20-gan/](https://lilianweng.github.io/posts/2017-08-20-gan/). For a Chinese version see [GAN principles and formula derivation (in Chinese)](https://www.cnblogs.com/jins-note/p/10848248.html).
- <a id="ref-5"></a>**[5] An introductory blog**: *GANs N' Roses*. [towardsdatascience.com](https://towardsdatascience.com/gans-n-roses-c6652d513260). The framework and examples are intuitive but there is no math; the diagrams in [Section 1](#1-background-the-two-player-game) come from here.
- <a id="ref-6"></a>**[6] DCGAN**: Radford, Metz, Chintala. *Unsupervised Representation Learning with Deep Convolutional GANs*. ICLR 2016. [arxiv.org/abs/1511.06434](https://arxiv.org/abs/1511.06434). The architecture guidelines for convolutional GANs.
- <a id="ref-7"></a>**[7] Theoretical analysis of training instability**: Arjovsky, Bottou. *Towards Principled Methods for Training GANs*. ICLR 2017. [arxiv.org/abs/1701.04862](https://arxiv.org/abs/1701.04862).
- <a id="ref-8"></a>**[8] A code collection**: eriklindernoren, [PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN). It has single-file implementations of almost all common GANs and is very good for beginners; the code in [Section 4.3](#43-the-simplest-gan-a-line-by-line-reading) comes from its [gan.py](https://github.com/eriklindernoren/PyTorch-GAN/blob/master/implementations/gan/gan.py).
- <a id="ref-9"></a>**[9] The official PyTorch DCGAN tutorial**: [DCGAN Tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html). Highly recommended: every part has an explanation that stays close to the code, and it uses the CelebA dataset.
- <a id="ref-10"></a>**[10] Course material**: University of Amsterdam, [UvA Deep Learning Tutorials](https://uvadlc-notebooks.readthedocs.io/en/latest/). Detailed, and also included in the PyTorch Lightning tutorials.
- <a id="ref-11"></a>**[11] Conditional GAN**: Mirza, Osindero. *Conditional Generative Adversarial Nets*. 2014. [arxiv.org/abs/1411.1784](https://arxiv.org/abs/1411.1784).
- <a id="ref-12"></a>**[12] WGAN**: Arjovsky, Chintala, Bottou. *Wasserstein GAN*. ICML 2017. [arxiv.org/abs/1701.07875](https://arxiv.org/abs/1701.07875).
- <a id="ref-13"></a>**[13] WGAN-GP**: Gulrajani et al. *Improved Training of Wasserstein GANs*. NeurIPS 2017. [arxiv.org/abs/1704.00028](https://arxiv.org/abs/1704.00028). The setup of the 8-Gaussians experiment in [Section 4.6](#46-experiments) follows this paper.
- <a id="ref-14"></a>**[14] Spectral normalization**: Miyato et al. *Spectral Normalization for Generative Adversarial Networks*. ICLR 2018. [arxiv.org/abs/1802.05957](https://arxiv.org/abs/1802.05957). Other losses: LSGAN [arxiv.org/abs/1611.04076](https://arxiv.org/abs/1611.04076); R1 regularization [arxiv.org/abs/1801.04406](https://arxiv.org/abs/1801.04406).
- <a id="ref-15"></a>**[15] Pix2Pix and CycleGAN**: Isola et al. *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR 2017. [arxiv.org/abs/1611.07004](https://arxiv.org/abs/1611.07004); Zhu et al. *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks*. ICCV 2017. [arxiv.org/abs/1703.10593](https://arxiv.org/abs/1703.10593).
- <a id="ref-16"></a>**[16] StyleGAN**: Karras, Laine, Aila. *A Style-Based Generator Architecture for GANs*. CVPR 2019. [arxiv.org/abs/1812.04948](https://arxiv.org/abs/1812.04948). Its predecessor ProGAN: [arxiv.org/abs/1710.10196](https://arxiv.org/abs/1710.10196).
- <a id="ref-17"></a>**[17] VQGAN**: Esser, Rombach, Ommer. *Taming Transformers for High-Resolution Image Synthesis*. CVPR 2021. [arxiv.org/abs/2012.09841](https://arxiv.org/abs/2012.09841), official code [CompVis/taming-transformers](https://github.com/CompVis/taming-transformers). The implementation of the adaptive weight λ is in `vqperceptual.py` there.
- <a id="ref-18"></a>**[18] The FID metric**: Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS 2017. [arxiv.org/abs/1706.08500](https://arxiv.org/abs/1706.08500).
- <a id="ref-19"></a>**[19] Resource collections**: [the-gan-zoo](https://github.com/hindupuravinash/the-gan-zoo) (a very complete collection of GAN papers); [gans-awesome-applications](https://github.com/nashory/gans-awesome-applications) (interesting applications of GANs); [GAN Playground](https://reiinakano.github.io/gan-playground) (train GANs online in the browser, with customizable layers, supporting MNIST and CIFAR10).

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background: why train the generator with a discriminator, and what the generator and the discriminator each do | The generator never looks at real data directly and learns only from the discriminator's signal |
| 2 | Notation | How the formula symbols map to code variables |
| 3 | Derivation: the value function, the optimal discriminator (with a worked example), JS divergence and the global optimum, the gradient of the generator loss, training difficulties | $$D^* = \frac{p_{\text{data}}}{p_{\text{data}} + p_g}$$; with an optimal discriminator the generator minimizes the JS divergence; in practice the non-saturating loss is used |
| 4 | Code: a minimal numerical example, architecture tricks, MLP GAN, the full training loop, DCGAN, two experiments | `detach` in the discriminator step, no `detach` in the generator step; use logits + `BCEWithLogits` |
| 5 | Variants: cGAN, WGAN / WGAN-GP, other losses and spectral normalization, Pix2Pix / CycleGAN, StyleGAN, VQGAN | The Wasserstein distance has gradients even when the distributions do not overlap; the adversarial loss makes reconstructions sharper |
| 6 | Comparing GAN, VAE and diffusion models | |
| 7–9 | Summary, self-check, key takeaways | |

### Prerequisites

[Section 1](#1-background-the-two-player-game) only requires knowing what a generative model is after and how a binary classifier is trained with cross-entropy (see [the neural network basics post, Section 3.2](/deep-learning/en/nn-basics/#32-cross-entropy-and-one-hot)); the other items are needed only for the derivation and the implementation.

| Topic | Where it is used | Detailed explanation |
|---|---|---|
| What a generative model learns, taxonomy of generative models (explicit density vs. implicit) | [Section 1](#1-background-the-two-player-game) | [The generative models overview](/deep-learning/en/generative-models/) |
| Cross-entropy, KL divergence, JS divergence | The derivation in [Section 3](#3-gan-theory-and-derivation) | [The math foundations post, Section 6](/deep-learning/en/math-foundation/#6-information-theory-entropy-cross-entropy-and-kl-divergence) |
| Convolution, transposed convolution, BatchNorm | DCGAN in [Section 4](#4-implementation) | [The neural network basics post, Section 8](/deep-learning/en/nn-basics/#8-convolutional-neural-networks), [Section 10](/deep-learning/en/nn-basics/#10-normalization) |
| VQ-VAE | VQGAN in [Section 5.6](#56-vqgan) | [The VAE post, Section 7](/deep-learning/en/generative-models-1-vae/#7-vq-vae-discrete-latents) |

## 1. Background: the two-player game

A generative model tries to learn the data distribution $$p_{\text{data}}$$ from training data and then sample new data from it (see [the generative models overview](/deep-learning/en/generative-models/)). The FVBN (autoregressive models) and [the VAE](/deep-learning/en/generative-models-1-vae/) introduced in the overview both optimize an explicit density function: the model can write down the probability $$p_\theta(x)$$ of every $$x$$ and is trained with maximum likelihood (see [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-maximum-likelihood-estimation)). The FVBN computes the likelihood exactly, and the VAE optimizes a lower bound of it.

The GAN starts from a different place: it defines no density function at all, and instead learns directly to "generate samples like the training data from random noise" [[3]](#ref-3). The generator turns noise $$z$$ into a sample $$G(z)$$; every new $$z$$ gives a new sample, and we denote the distribution of these samples by $$p_g$$. This $$p_g$$ is implicit: we can sample from it but cannot write down the value of $$p_g(x)$$, so no likelihood can be computed and maximum likelihood cannot be used for training. Then who tells the generator whether its samples are good and which way to improve? The GAN's answer: train a second network to act as its adversary.

A GAN consists of two networks, a generator and a discriminator, playing a two-player game [[3]](#ref-3) [[5]](#ref-5).

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/cs231n-gan-two-player-game.png" alt="The two-player game of GAN: the generator turns noise into fake images and the discriminator tells real from fake">
<figcaption>The generator turns random noise z into fake images; the discriminator sees both the fake images and the real images from the training set and outputs "real" or "fake". The generator wants to fool the discriminator, and the discriminator wants to tell real from fake. Source: CS231n slides <a href="#ref-3">[3]</a>.</figcaption>
</figure>

The **discriminator** is a binary classifier: it labels the real images from the training set as 1 and the images produced by the generator as 0.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/gan-discriminator-real-fake.png" alt="The discriminator labels real images as 1 and generated images as 0">
<figcaption>The input of the discriminator is real images from the dataset and fake images from the generator, and the output is real (1) or fake (0). Source: <a href="#ref-5">[5]</a>.</figcaption>
</figure>

The input of the **generator** is a random vector and its output is an image. Its structure is almost the same as the Decoder of an AutoEncoder (see [the neural network basics post, Section 11.1](/deep-learning/en/nn-basics/#111-autoencoder)); the difference lies in how it is trained: the Decoder is trained with a reconstruction loss, while the generator is trained entirely by the signal from the discriminator, and it never looks at real data directly. The Decoder of a VAE is also such a network; it is trained together with an Encoder on a "reconstruction + KL" loss (see [the VAE post](/deep-learning/en/generative-models-1-vae/)), so every training sample comes with an original image to compare against pixel by pixel. The GAN generator has no original image to compare against; all it learns from the discriminator is whether its images "look real".

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/gan-generator-noise-to-image.png" alt="The generator maps a random vector to a fake image">
<figcaption>The generator maps a random vector to a fake image. Source: <a href="#ref-5">[5]</a>.</figcaption>
</figure>

The two are trained in alternation, and both keep improving. A common analogy is a counterfeiter and the police: the counterfeiter (generator) keeps improving the craft, and the police (discriminator) keep sharpening their ability to detect fakes; each time the police spot a fake bill, the counterfeiter knows in which direction to improve. When the police can only guess (the probability of being right is 50%), the fake bills are indistinguishable from real ones. [Section 3](#3-gan-theory-and-derivation) turns this analogy into a rigorous mathematical conclusion: in the ideal case, the equilibrium of this game is exactly $$p_g = p_{\text{data}}$$ and $$D(x) = \frac12$$.

**The discriminator tells the generator where to go.** From the perspective of distributions, the discriminator $$D(x)$$ performs a "real or generated" binary classification. Wherever the discriminator is more certain, $$p_g$$ and $$p_{\text{data}}$$ differ more there; the generator updates in the direction that makes the discriminator err, and the distribution is thereby pushed toward the real data. The figure below is a one-dimensional example: the real data is $$\mathcal N(2, 1)$$ and the generator currently outputs $$\mathcal N(0, 1)$$. The discriminator's output (dashed line) rises from 0 to 1 from left to right, and most generated samples sit on the left, where they are judged "fake"; to be judged "real" they must move right, which is exactly the direction toward the real data.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 270" role="img" aria-label="The real distribution, the generated distribution and the optimal discriminator in one dimension">
  <path d="M70,220 L690,220" stroke="#98a2b3"/>
  <path d="M70,50 L690,50" stroke="#eaecf0" stroke-dasharray="3 3"/>
  <path d="M70,135.0 L690,135.0" stroke="#eaecf0" stroke-dasharray="3 3"/>
  <text x="62" y="54" text-anchor="end" class="sm">D* = 1</text>
  <text x="62" y="139.0" text-anchor="end" class="sm">0.5</text>
  <path d="M70.0,220.0 L71.9,220.0 L73.9,220.0 L75.8,220.0 L77.8,220.0 L79.7,220.0 L81.6,220.0 L83.6,220.0 L85.5,220.0 L87.4,220.0 L89.4,220.0 L91.3,220.0 L93.2,220.0 L95.2,220.0 L97.1,220.0 L99.1,220.0 L101.0,220.0 L102.9,220.0 L104.9,220.0 L106.8,220.0 L108.8,220.0 L110.7,220.0 L112.6,220.0 L114.6,220.0 L116.5,220.0 L118.4,220.0 L120.4,220.0 L122.3,220.0 L124.3,220.0 L126.2,220.0 L128.1,220.0 L130.1,220.0 L132.0,220.0 L133.9,220.0 L135.9,220.0 L137.8,220.0 L139.8,220.0 L141.7,220.0 L143.6,220.0 L145.6,220.0 L147.5,220.0 L149.4,219.9 L151.4,219.9 L153.3,219.9 L155.2,219.9 L157.2,219.9 L159.1,219.9 L161.1,219.9 L163.0,219.9 L164.9,219.9 L166.9,219.9 L168.8,219.9 L170.8,219.9 L172.7,219.8 L174.6,219.8 L176.6,219.8 L178.5,219.8 L180.4,219.8 L182.4,219.8 L184.3,219.7 L186.2,219.7 L188.2,219.7 L190.1,219.6 L192.1,219.6 L194.0,219.6 L195.9,219.5 L197.9,219.5 L199.8,219.5 L201.8,219.4 L203.7,219.4 L205.6,219.3 L207.6,219.3 L209.5,219.2 L211.4,219.1 L213.4,219.0 L215.3,219.0 L217.2,218.9 L219.2,218.8 L221.1,218.7 L223.1,218.6 L225.0,218.5 L226.9,218.4 L228.9,218.3 L230.8,218.1 L232.8,218.0 L234.7,217.8 L236.6,217.7 L238.6,217.5 L240.5,217.3 L242.4,217.1 L244.4,216.9 L246.3,216.7 L248.3,216.5 L250.2,216.2 L252.1,215.9 L254.1,215.7 L256.0,215.4 L257.9,215.1 L259.9,214.7 L261.8,214.4 L263.8,214.0 L265.7,213.7 L267.6,213.3 L269.6,212.8 L271.5,212.4 L273.4,211.9 L275.4,211.4 L277.3,210.9 L279.2,210.4 L281.2,209.8 L283.1,209.2 L285.1,208.6 L287.0,207.9 L288.9,207.3 L290.9,206.6 L292.8,205.8 L294.8,205.0 L296.7,204.2 L298.6,203.4 L300.6,202.5 L302.5,201.6 L304.4,200.7 L306.4,199.7 L308.3,198.7 L310.2,197.7 L312.2,196.6 L314.1,195.5 L316.1,194.3 L318.0,193.2 L319.9,191.9 L321.9,190.7 L323.8,189.4 L325.8,188.0 L327.7,186.6 L329.6,185.2 L331.6,183.8 L333.5,182.3 L335.4,180.8 L337.4,179.2 L339.3,177.6 L341.2,176.0 L343.2,174.3 L345.1,172.6 L347.1,170.9 L349.0,169.1 L350.9,167.3 L352.9,165.5 L354.8,163.6 L356.8,161.7 L358.7,159.8 L360.6,157.9 L362.6,155.9 L364.5,154.0 L366.4,152.0 L368.4,150.0 L370.3,148.0 L372.2,145.9 L374.2,143.9 L376.1,141.8 L378.1,139.8 L380.0,137.7 L381.9,135.7 L383.9,133.6 L385.8,131.6 L387.8,129.5 L389.7,127.5 L391.6,125.5 L393.6,123.5 L395.5,121.5 L397.4,119.5 L399.4,117.6 L401.3,115.7 L403.2,113.8 L405.2,112.0 L407.1,110.2 L409.1,108.4 L411.0,106.7 L412.9,105.0 L414.9,103.4 L416.8,101.8 L418.8,100.3 L420.7,98.8 L422.6,97.4 L424.6,96.1 L426.5,94.8 L428.4,93.6 L430.4,92.4 L432.3,91.3 L434.2,90.3 L436.2,89.4 L438.1,88.5 L440.1,87.7 L442.0,87.0 L443.9,86.4 L445.9,85.9 L447.8,85.4 L449.8,85.0 L451.7,84.7 L453.6,84.5 L455.6,84.4 L457.5,84.4 L459.4,84.4 L461.4,84.5 L463.3,84.7 L465.3,85.0 L467.2,85.4 L469.1,85.9 L471.1,86.4 L473.0,87.0 L474.9,87.7 L476.9,88.5 L478.8,89.4 L480.8,90.3 L482.7,91.3 L484.6,92.4 L486.6,93.6 L488.5,94.8 L490.4,96.1 L492.4,97.4 L494.3,98.8 L496.2,100.3 L498.2,101.8 L500.1,103.4 L502.1,105.0 L504.0,106.7 L505.9,108.4 L507.9,110.2 L509.8,112.0 L511.8,113.8 L513.7,115.7 L515.6,117.6 L517.6,119.5 L519.5,121.5 L521.4,123.5 L523.4,125.5 L525.3,127.5 L527.2,129.5 L529.2,131.6 L531.1,133.6 L533.1,135.7 L535.0,137.7 L536.9,139.8 L538.9,141.8 L540.8,143.9 L542.8,145.9 L544.7,148.0 L546.6,150.0 L548.6,152.0 L550.5,154.0 L552.4,155.9 L554.4,157.9 L556.3,159.8 L558.2,161.7 L560.2,163.6 L562.1,165.5 L564.1,167.3 L566.0,169.1 L567.9,170.9 L569.9,172.6 L571.8,174.3 L573.8,176.0 L575.7,177.6 L577.6,179.2 L579.6,180.8 L581.5,182.3 L583.4,183.8 L585.4,185.2 L587.3,186.6 L589.2,188.0 L591.2,189.4 L593.1,190.7 L595.1,191.9 L597.0,193.2 L598.9,194.3 L600.9,195.5 L602.8,196.6 L604.8,197.7 L606.7,198.7 L608.6,199.7 L610.6,200.7 L612.5,201.6 L614.4,202.5 L616.4,203.4 L618.3,204.2 L620.2,205.0 L622.2,205.8 L624.1,206.6 L626.1,207.3 L628.0,207.9 L629.9,208.6 L631.9,209.2 L633.8,209.8 L635.8,210.4 L637.7,210.9 L639.6,211.4 L641.6,211.9 L643.5,212.4 L645.4,212.8 L647.4,213.3 L649.3,213.7 L651.2,214.0 L653.2,214.4 L655.1,214.7 L657.1,215.1 L659.0,215.4 L660.9,215.7 L662.9,215.9 L664.8,216.2 L666.8,216.5 L668.7,216.7 L670.6,216.9 L672.6,217.1 L674.5,217.3 L676.4,217.5 L678.4,217.7 L680.3,217.8 L682.2,218.0 L684.2,218.1 L686.1,218.3 L688.1,218.4 L690.0,218.5" fill="#2a6fdb" fill-opacity="0.12" stroke="#2a6fdb" stroke-width="2"/>
  <path d="M70.0,218.5 L71.9,218.4 L73.9,218.3 L75.8,218.1 L77.8,218.0 L79.7,217.8 L81.6,217.7 L83.6,217.5 L85.5,217.3 L87.4,217.1 L89.4,216.9 L91.3,216.7 L93.2,216.5 L95.2,216.2 L97.1,215.9 L99.1,215.7 L101.0,215.4 L102.9,215.1 L104.9,214.7 L106.8,214.4 L108.8,214.0 L110.7,213.7 L112.6,213.3 L114.6,212.8 L116.5,212.4 L118.4,211.9 L120.4,211.4 L122.3,210.9 L124.3,210.4 L126.2,209.8 L128.1,209.2 L130.1,208.6 L132.0,207.9 L133.9,207.3 L135.9,206.6 L137.8,205.8 L139.8,205.0 L141.7,204.2 L143.6,203.4 L145.6,202.5 L147.5,201.6 L149.4,200.7 L151.4,199.7 L153.3,198.7 L155.2,197.7 L157.2,196.6 L159.1,195.5 L161.1,194.3 L163.0,193.2 L164.9,191.9 L166.9,190.7 L168.8,189.4 L170.8,188.0 L172.7,186.6 L174.6,185.2 L176.6,183.8 L178.5,182.3 L180.4,180.8 L182.4,179.2 L184.3,177.6 L186.2,176.0 L188.2,174.3 L190.1,172.6 L192.1,170.9 L194.0,169.1 L195.9,167.3 L197.9,165.5 L199.8,163.6 L201.8,161.7 L203.7,159.8 L205.6,157.9 L207.6,155.9 L209.5,154.0 L211.4,152.0 L213.4,150.0 L215.3,148.0 L217.2,145.9 L219.2,143.9 L221.1,141.8 L223.1,139.8 L225.0,137.7 L226.9,135.7 L228.9,133.6 L230.8,131.6 L232.8,129.5 L234.7,127.5 L236.6,125.5 L238.6,123.5 L240.5,121.5 L242.4,119.5 L244.4,117.6 L246.3,115.7 L248.3,113.8 L250.2,112.0 L252.1,110.2 L254.1,108.4 L256.0,106.7 L257.9,105.0 L259.9,103.4 L261.8,101.8 L263.8,100.3 L265.7,98.8 L267.6,97.4 L269.6,96.1 L271.5,94.8 L273.4,93.6 L275.4,92.4 L277.3,91.3 L279.2,90.3 L281.2,89.4 L283.1,88.5 L285.1,87.7 L287.0,87.0 L288.9,86.4 L290.9,85.9 L292.8,85.4 L294.8,85.0 L296.7,84.7 L298.6,84.5 L300.6,84.4 L302.5,84.4 L304.4,84.4 L306.4,84.5 L308.3,84.7 L310.2,85.0 L312.2,85.4 L314.1,85.9 L316.1,86.4 L318.0,87.0 L319.9,87.7 L321.9,88.5 L323.8,89.4 L325.8,90.3 L327.7,91.3 L329.6,92.4 L331.6,93.6 L333.5,94.8 L335.4,96.1 L337.4,97.4 L339.3,98.8 L341.2,100.3 L343.2,101.8 L345.1,103.4 L347.1,105.0 L349.0,106.7 L350.9,108.4 L352.9,110.2 L354.8,112.0 L356.8,113.8 L358.7,115.7 L360.6,117.6 L362.6,119.5 L364.5,121.5 L366.4,123.5 L368.4,125.5 L370.3,127.5 L372.2,129.5 L374.2,131.6 L376.1,133.6 L378.1,135.7 L380.0,137.7 L381.9,139.8 L383.9,141.8 L385.8,143.9 L387.8,145.9 L389.7,148.0 L391.6,150.0 L393.6,152.0 L395.5,154.0 L397.4,155.9 L399.4,157.9 L401.3,159.8 L403.2,161.7 L405.2,163.6 L407.1,165.5 L409.1,167.3 L411.0,169.1 L412.9,170.9 L414.9,172.6 L416.8,174.3 L418.8,176.0 L420.7,177.6 L422.6,179.2 L424.6,180.8 L426.5,182.3 L428.4,183.8 L430.4,185.2 L432.3,186.6 L434.2,188.0 L436.2,189.4 L438.1,190.7 L440.1,191.9 L442.0,193.2 L443.9,194.3 L445.9,195.5 L447.8,196.6 L449.8,197.7 L451.7,198.7 L453.6,199.7 L455.6,200.7 L457.5,201.6 L459.4,202.5 L461.4,203.4 L463.3,204.2 L465.3,205.0 L467.2,205.8 L469.1,206.6 L471.1,207.3 L473.0,207.9 L474.9,208.6 L476.9,209.2 L478.8,209.8 L480.8,210.4 L482.7,210.9 L484.6,211.4 L486.6,211.9 L488.5,212.4 L490.4,212.8 L492.4,213.3 L494.3,213.7 L496.2,214.0 L498.2,214.4 L500.1,214.7 L502.1,215.1 L504.0,215.4 L505.9,215.7 L507.9,215.9 L509.8,216.2 L511.8,216.5 L513.7,216.7 L515.6,216.9 L517.6,217.1 L519.5,217.3 L521.4,217.5 L523.4,217.7 L525.3,217.8 L527.2,218.0 L529.2,218.1 L531.1,218.3 L533.1,218.4 L535.0,218.5 L536.9,218.6 L538.9,218.7 L540.8,218.8 L542.8,218.9 L544.7,219.0 L546.6,219.0 L548.6,219.1 L550.5,219.2 L552.4,219.3 L554.4,219.3 L556.3,219.4 L558.2,219.4 L560.2,219.5 L562.1,219.5 L564.1,219.5 L566.0,219.6 L567.9,219.6 L569.9,219.6 L571.8,219.7 L573.8,219.7 L575.7,219.7 L577.6,219.8 L579.6,219.8 L581.5,219.8 L583.4,219.8 L585.4,219.8 L587.3,219.8 L589.2,219.9 L591.2,219.9 L593.1,219.9 L595.1,219.9 L597.0,219.9 L598.9,219.9 L600.9,219.9 L602.8,219.9 L604.8,219.9 L606.7,219.9 L608.6,219.9 L610.6,219.9 L612.5,220.0 L614.4,220.0 L616.4,220.0 L618.3,220.0 L620.2,220.0 L622.2,220.0 L624.1,220.0 L626.1,220.0 L628.0,220.0 L629.9,220.0 L631.9,220.0 L633.8,220.0 L635.8,220.0 L637.7,220.0 L639.6,220.0 L641.6,220.0 L643.5,220.0 L645.4,220.0 L647.4,220.0 L649.3,220.0 L651.2,220.0 L653.2,220.0 L655.1,220.0 L657.1,220.0 L659.0,220.0 L660.9,220.0 L662.9,220.0 L664.8,220.0 L666.8,220.0 L668.7,220.0 L670.6,220.0 L672.6,220.0 L674.5,220.0 L676.4,220.0 L678.4,220.0 L680.3,220.0 L682.2,220.0 L684.2,220.0 L686.1,220.0 L688.1,220.0 L690.0,220.0" fill="#e0662b" fill-opacity="0.12" stroke="#e0662b" stroke-width="2"/>
  <path d="M70.0,219.9 L71.9,219.9 L73.9,219.9 L75.8,219.9 L77.8,219.9 L79.7,219.9 L81.6,219.9 L83.6,219.9 L85.5,219.9 L87.4,219.9 L89.4,219.9 L91.3,219.9 L93.2,219.9 L95.2,219.9 L97.1,219.9 L99.1,219.9 L101.0,219.9 L102.9,219.9 L104.9,219.9 L106.8,219.9 L108.8,219.8 L110.7,219.8 L112.6,219.8 L114.6,219.8 L116.5,219.8 L118.4,219.8 L120.4,219.8 L122.3,219.8 L124.3,219.8 L126.2,219.8 L128.1,219.7 L130.1,219.7 L132.0,219.7 L133.9,219.7 L135.9,219.7 L137.8,219.7 L139.8,219.7 L141.7,219.6 L143.6,219.6 L145.6,219.6 L147.5,219.6 L149.4,219.6 L151.4,219.5 L153.3,219.5 L155.2,219.5 L157.2,219.5 L159.1,219.4 L161.1,219.4 L163.0,219.4 L164.9,219.3 L166.9,219.3 L168.8,219.3 L170.8,219.2 L172.7,219.2 L174.6,219.2 L176.6,219.1 L178.5,219.1 L180.4,219.0 L182.4,219.0 L184.3,218.9 L186.2,218.9 L188.2,218.8 L190.1,218.7 L192.1,218.7 L194.0,218.6 L195.9,218.5 L197.9,218.5 L199.8,218.4 L201.8,218.3 L203.7,218.2 L205.6,218.1 L207.6,218.0 L209.5,217.9 L211.4,217.8 L213.4,217.7 L215.3,217.6 L217.2,217.5 L219.2,217.4 L221.1,217.2 L223.1,217.1 L225.0,216.9 L226.9,216.8 L228.9,216.6 L230.8,216.5 L232.8,216.3 L234.7,216.1 L236.6,215.9 L238.6,215.7 L240.5,215.5 L242.4,215.3 L244.4,215.0 L246.3,214.8 L248.3,214.5 L250.2,214.2 L252.1,214.0 L254.1,213.7 L256.0,213.3 L257.9,213.0 L259.9,212.7 L261.8,212.3 L263.8,211.9 L265.7,211.5 L267.6,211.1 L269.6,210.7 L271.5,210.3 L273.4,209.8 L275.4,209.3 L277.3,208.8 L279.2,208.2 L281.2,207.7 L283.1,207.1 L285.1,206.5 L287.0,205.9 L288.9,205.2 L290.9,204.5 L292.8,203.8 L294.8,203.0 L296.7,202.3 L298.6,201.5 L300.6,200.6 L302.5,199.7 L304.4,198.8 L306.4,197.9 L308.3,196.9 L310.2,195.9 L312.2,194.8 L314.1,193.7 L316.1,192.6 L318.0,191.4 L319.9,190.2 L321.9,189.0 L323.8,187.7 L325.8,186.4 L327.7,185.0 L329.6,183.6 L331.6,182.1 L333.5,180.6 L335.4,179.1 L337.4,177.5 L339.3,175.9 L341.2,174.3 L343.2,172.6 L345.1,170.9 L347.1,169.1 L349.0,167.3 L350.9,165.5 L352.9,163.6 L354.8,161.7 L356.8,159.8 L358.7,157.8 L360.6,155.8 L362.6,153.8 L364.5,151.8 L366.4,149.7 L368.4,147.7 L370.3,145.6 L372.2,143.5 L374.2,141.4 L376.1,139.2 L378.1,137.1 L380.0,135.0 L381.9,132.9 L383.9,130.8 L385.8,128.6 L387.8,126.5 L389.7,124.4 L391.6,122.3 L393.6,120.3 L395.5,118.2 L397.4,116.2 L399.4,114.2 L401.3,112.2 L403.2,110.2 L405.2,108.3 L407.1,106.4 L409.1,104.5 L411.0,102.7 L412.9,100.9 L414.9,99.1 L416.8,97.4 L418.8,95.7 L420.7,94.1 L422.6,92.5 L424.6,90.9 L426.5,89.4 L428.4,87.9 L430.4,86.4 L432.3,85.0 L434.2,83.6 L436.2,82.3 L438.1,81.0 L440.1,79.8 L442.0,78.6 L443.9,77.4 L445.9,76.3 L447.8,75.2 L449.8,74.1 L451.7,73.1 L453.6,72.1 L455.6,71.2 L457.5,70.3 L459.4,69.4 L461.4,68.5 L463.3,67.7 L465.3,67.0 L467.2,66.2 L469.1,65.5 L471.1,64.8 L473.0,64.1 L474.9,63.5 L476.9,62.9 L478.8,62.3 L480.8,61.8 L482.7,61.2 L484.6,60.7 L486.6,60.2 L488.5,59.7 L490.4,59.3 L492.4,58.9 L494.3,58.5 L496.2,58.1 L498.2,57.7 L500.1,57.3 L502.1,57.0 L504.0,56.7 L505.9,56.3 L507.9,56.0 L509.8,55.8 L511.8,55.5 L513.7,55.2 L515.6,55.0 L517.6,54.7 L519.5,54.5 L521.4,54.3 L523.4,54.1 L525.3,53.9 L527.2,53.7 L529.2,53.5 L531.1,53.4 L533.1,53.2 L535.0,53.1 L536.9,52.9 L538.9,52.8 L540.8,52.6 L542.8,52.5 L544.7,52.4 L546.6,52.3 L548.6,52.2 L550.5,52.1 L552.4,52.0 L554.4,51.9 L556.3,51.8 L558.2,51.7 L560.2,51.6 L562.1,51.5 L564.1,51.5 L566.0,51.4 L567.9,51.3 L569.9,51.3 L571.8,51.2 L573.8,51.1 L575.7,51.1 L577.6,51.0 L579.6,51.0 L581.5,50.9 L583.4,50.9 L585.4,50.8 L587.3,50.8 L589.2,50.8 L591.2,50.7 L593.1,50.7 L595.1,50.7 L597.0,50.6 L598.9,50.6 L600.9,50.6 L602.8,50.5 L604.8,50.5 L606.7,50.5 L608.6,50.5 L610.6,50.4 L612.5,50.4 L614.4,50.4 L616.4,50.4 L618.3,50.4 L620.2,50.3 L622.2,50.3 L624.1,50.3 L626.1,50.3 L628.0,50.3 L629.9,50.3 L631.9,50.3 L633.8,50.2 L635.8,50.2 L637.7,50.2 L639.6,50.2 L641.6,50.2 L643.5,50.2 L645.4,50.2 L647.4,50.2 L649.3,50.2 L651.2,50.2 L653.2,50.1 L655.1,50.1 L657.1,50.1 L659.0,50.1 L660.9,50.1 L662.9,50.1 L664.8,50.1 L666.8,50.1 L668.7,50.1 L670.6,50.1 L672.6,50.1 L674.5,50.1 L676.4,50.1 L678.4,50.1 L680.3,50.1 L682.2,50.1 L684.2,50.1 L686.1,50.1 L688.1,50.1 L690.0,50.1" fill="none" stroke="#202124" stroke-width="2" stroke-dasharray="6 4"/>
  <text x="70.0" y="238" text-anchor="middle" class="sm">-3</text>
  <text x="147.5" y="238" text-anchor="middle" class="sm">-2</text>
  <text x="225.0" y="238" text-anchor="middle" class="sm">-1</text>
  <text x="302.5" y="238" text-anchor="middle" class="sm">0</text>
  <text x="380.0" y="238" text-anchor="middle" class="sm">1</text>
  <text x="457.5" y="238" text-anchor="middle" class="sm">2</text>
  <text x="535.0" y="238" text-anchor="middle" class="sm">3</text>
  <text x="612.5" y="238" text-anchor="middle" class="sm">4</text>
  <text x="690.0" y="238" text-anchor="middle" class="sm">5</text>
  <text x="569.9" y="169.0" style="fill:#2a6fdb">Real data p_data = N(2, 1)</text>
  <text x="190.1" y="169.0" text-anchor="end" style="fill:#e0662b">Generator p_g = N(0, 1)</text>
  <text x="620.2" y="44" text-anchor="middle">Optimal discriminator D*(x)</text>
  <text x="380.0" y="260" text-anchor="middle" class="sm">Densities cross at x = 1, where D* = 0.5; the generator pushes the orange curve right until D* = 0.5 everywhere</text>
</svg>
<figcaption>A one-dimensional example. The best a discriminator can do (the D* of <a href="#32-the-optimal-discriminator">Section 3.2</a>) is to compare the two densities at every x: D* is close to 1 where there is more real data and close to 0 where there is more generated data.</figcaption>
</figure>

**What makes it clever.** Judging whether generated samples "look real" would normally require comparing the two distributions $$p_g$$ and $$p_{\text{data}}$$, and neither can be written down: $$p_{\text{data}}$$ is available only as samples in the training set, and $$p_g$$ can only be sampled. The GAN hands this comparison to a binary classifier, and training a binary classifier only needs a batch of samples from each side and ordinary cross-entropy. What the discriminator learns is itself an estimate of "where the two distributions differ"; and since it is a differentiable network, gradients can flow through it back to the generator, telling the generator which way to move each sample. At no point does the generator need to know any probability density.

**The training pipeline in outline.** The two networks are updated in alternation, two steps per round:

1. Train the discriminator: take a batch of real images, let the generator turn a batch of random noise into fake images, and train the discriminator with cross-entropy to label the real images 1 and the fake ones 0; the generator stays fixed in this step;
2. Train the generator: with the discriminator fixed, update the generator so that the discriminator labels its fake images 1.

Repeat these two steps. After training, the discriminator is no longer needed and only the generator is kept: sample a random $$z$$, and $$G(z)$$ is a new image.

**Chapter summary and what follows.** A GAN replaces the likelihood it cannot write down with a discriminator: the discriminator learns to tell real from fake, the generator learns to fool it, and the ideal equilibrium is a generated distribution equal to the data distribution, with a discriminator that can only guess. [Section 3](#3-gan-theory-and-derivation) writes this game as an objective function, derives the optimal discriminator ([Section 3.2](#32-the-optimal-discriminator)) and the global optimum ([Section 3.4](#34-the-global-optimum-the-generators-objective-is-the-js-divergence)), then explains why the generator loss is written differently in practice ([Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating)) and why GANs are hard to train ([Section 3.8](#38-difficulties-in-training)); [Section 4](#4-implementation) gives the code and experiments, [Section 5](#5-variants-of-gan) introduces variants such as WGAN, StyleGAN and VQGAN, and [Section 6](#6-gan-vae-and-diffusion-models) compares GANs with VAEs and diffusion models.

## 2. Notation

| Symbol | Meaning | Code variable | Shape ([Section 4](#4-implementation)) |
|---|---|---|---|
| $$x \sim p_{\text{data}}$$ | Real data | `x` / `real_imgs` | `[B, 1, 28, 28]`, range $$[-1, 1]$$ |
| $$z \sim p_z = \mathcal{N}(0, I)$$ | Noise (latent) | `z` | `[B, 100]` |
| $$G(z)$$, parameters $$\theta_g$$ | Generator | `G` / `generator` | Output same as $$x$$ |
| $$p_g$$ | The distribution of the generator's output: the distribution of $$G(z)$$ when $$z \sim p_z$$ | — | — |
| $$D(x) \in (0, 1)$$, parameters $$\theta_d$$ | Discriminator: the probability that $$x$$ is real | `torch.sigmoid(D(x))` | `[B, 1]` |
| $$a(x)$$ | The discriminator's logit, $$D(x) = \sigma(a(x))$$, where $$\sigma$$ is the sigmoid | `D(x)` (in the code the network outputs the logit directly) | `[B, 1]` |
| $$V(D, G)$$ | Value function | — | Scalar |
| $$B$$ | Batch size | `B` | — |
| $$\lambda$$ | The weight of a loss term; its meaning and value are given in the section where it is used | `lam` | Scalar |

Note that `D(x)` in the code outputs a logit, and only after the sigmoid is it the probability $$D(x)$$ in the formulas; [Section 4.4](#44-the-full-training-loop) explains why it is written this way. In WGAN ([Section 5.2](#52-wgan-and-wgan-gp)), $$D$$ is a scoring function without a sigmoid (a critic), which is explained separately there.

## 3. GAN theory and derivation

### 3.1 The objective function

[Section 1](#1-background-the-two-player-game) introduced the GAN in the language of a game; this section writes it as an objective function. Specifically: starting from random noise $$z$$, the generator produces fake data $$G(z)$$; the discriminator is a binary classifier that must classify $$G(z)$$ as fake (0) and the real data $$x$$ as real (1).

The training objective of the discriminator is just the ordinary binary cross-entropy (see [the neural network basics post, Section 3.2](/deep-learning/en/nn-basics/#32-cross-entropy-and-one-hot)). For a real sample (label 1) the cross-entropy is $$-\log D(x)$$; for a generated sample (label 0) it is $$-\log(1 - D(G(z)))$$. Minimizing the cross-entropy is equivalent to maximizing

<span id="eq-gan-1"></span>

$$
V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}\big[\log D(x)\big] + \mathbb{E}_{z \sim p_z}\big[\log\big(1 - D(G(z))\big)\big] \tag{1}
$$

while the generator wants the discriminator to err, that is, to make $$V$$ as small as possible. A GAN is therefore a **minimax game** [[1]](#ref-1):

<span id="eq-gan-2"></span>

$$
\min_{G}\ \max_{D}\ V(D, G) \tag{2}
$$

The objective contains two opposite demands, from the discriminator and from the generator:

- The discriminator **maximizes** $$V$$: it makes the discriminator output $$D(x)$$ on real data close to 1 and the output $$D(G(z))$$ on generated data close to 0. That is, it labels real data as real and fake data as fake, which is what a good classifier does;
- The generator **minimizes** $$V$$. The generator affects only the second term, so it wants $$D(G(z))$$ close to 1, that is, it wants the discriminator to label the generated data as real. This is exactly the generator's ultimate goal: to generate very realistic data that the discriminator cannot distinguish.

Standard GAN training alternates:

1. Fix the generator and do gradient **ascent** on the discriminator, maximizing the sum of the two terms of $$V$$;
2. Fix the discriminator and do gradient **descent** on the generator, minimizing the second term of $$V$$, the only one that depends on the generator, $$\mathbb{E}_z\log(1 - D(G(z)))$$.

[Section 3.2](#32-the-optimal-discriminator) through [Section 3.5](#35-the-gap-between-the-theoretical-guarantee-and-real-training) answer two questions: what is the solution of this game, and why is the solution $$p_g = p_{\text{data}}$$? [Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating) then returns to actual training and explains why step 2 has to be written differently.

### 3.2 The optimal discriminator

First fix the generator $$G$$ and find the discriminator $$D^*$$ that maximizes $$V(D, G)$$.

Step 1: rewrite the expectation over $$z$$ in [Eq. (1)](#eq-gan-1) as an expectation over $$x$$. The generator maps $$z \sim p_z$$ to $$G(z)$$; denote the distribution of $$G(z)$$ by $$p_g$$, then for any function $$f$$ we have $$\mathbb{E}_{z \sim p_z}[f(G(z))] = \mathbb{E}_{x \sim p_g}[f(x)]$$ (this is only a change of notation: first sample $$z$$ and then compute $$G(z)$$ is just drawing an $$x$$ from $$p_g$$). Hence

$$
\begin{aligned}
V(D, G) &= \mathbb{E}_{x \sim p_{\text{data}}}\big[\log D(x)\big] + \mathbb{E}_{x \sim p_g}\big[\log(1 - D(x))\big] \\
&= \int_x \Big[\, p_{\text{data}}(x)\log D(x) + p_g(x)\log\big(1 - D(x)\big) \Big]\, dx
\end{aligned}
$$

Step 2: maximize pointwise. The discriminator $$D$$ can be any function, and its values at different $$x$$ do not affect each other, so we only need to maximize the integrand at every $$x$$. Fix an $$x$$, and write $$a = p_{\text{data}}(x)$$, $$b = p_g(x)$$, $$y = D(x) \in (0, 1)$$; we want to maximize

$$
f(y) = a \log y + b \log(1 - y)
$$

Take the derivative and set it to 0:

$$
f'(y) = \frac{a}{y} - \frac{b}{1 - y} = 0 \quad\Longrightarrow\quad y = \frac{a}{a + b}
$$

The second derivative $$f''(y) = -\frac{a}{y^2} - \frac{b}{(1-y)^2} < 0$$, so this is a maximum. Therefore, **the optimal discriminator for a fixed $$G$$** is (Proposition 1 of the paper) [[1]](#ref-1):

<span id="eq-gan-3"></span>

$$
D^*_G(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)} \tag{3}
$$

Its meaning is intuitive: at $$x$$, the fraction of the real-data density in the sum of the two densities is the probability that "this $$x$$ comes from the real data". If at some place there is only real data ($$p_g = 0$$), $$D^* = 1$$; if there is only generated data, $$D^* = 0$$; if the two densities are equal, $$D^* = \frac12$$.

### 3.3 Worked example: the optimal discriminator

Plug a few numbers into [Eq. (3)](#eq-gan-3). At some $$x$$:

- $$p_{\text{data}}(x) = 0.3$$, $$p_g(x) = 0.1$$: $$D^* = 0.3 / 0.4 = 0.75$$; there is more real data here, so the discriminator leans toward "real";
- $$p_{\text{data}}(x) = p_g(x)$$: $$D^* = 0.5$$, and the discriminator can only guess.

The generator's goal is to make $$p_g = p_{\text{data}}$$ at all $$x$$, at which point $$D^* \equiv 0.5$$. [Section 3.4](#34-the-global-optimum-the-generators-objective-is-the-js-divergence) substitutes $$D^*$$ back into the value function and obtains $$-\log 4 + 2\,\mathrm{JS}(p_{\text{data}} \Vert p_g)$$ (for the JS divergence see [the math foundations post, Section 6.5](/deep-learning/en/math-foundation/#65-js-divergence)), which attains its minimum $$-\log 4 \approx -1.386$$ when the two distributions are the same.

### 3.4 The global optimum: the generator's objective is the JS divergence

Substitute the optimal discriminator back into the value function to get the objective the generator is really minimizing, $$C(G) = \max_D V(D, G) = V(D^*_G, G)$$:

$$
C(G) = \mathbb{E}_{x \sim p_{\text{data}}}\left[\log\frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}\right] + \mathbb{E}_{x \sim p_g}\left[\log\frac{p_g(x)}{p_{\text{data}}(x) + p_g(x)}\right]
$$

Introduce the average of the two distributions, $$m = \frac{p_{\text{data}} + p_g}{2}$$. The denominators in both logarithms are $$2m$$, and we pull a $$\log\frac12$$ out of each:

$$
\begin{aligned}
C(G) &= \mathbb{E}_{x \sim p_{\text{data}}}\left[\log\frac{p_{\text{data}}(x)}{m(x)}\right] + \log\frac{1}{2} + \mathbb{E}_{x \sim p_g}\left[\log\frac{p_g(x)}{m(x)}\right] + \log\frac12\\
&= -\log 4 + \mathrm{KL}\big(p_{\text{data}} \,\Vert\, m\big) + \mathrm{KL}\big(p_g \,\Vert\, m\big)
\end{aligned}
$$

The sum of the two KLs is exactly twice the **Jensen-Shannon divergence** (JS divergence). The JS divergence (see [the math foundations post, Section 6.5](/deep-learning/en/math-foundation/#65-js-divergence)) is defined as $$\mathrm{JS}(p \Vert q) = \frac12 \mathrm{KL}(p \Vert m) + \frac12 \mathrm{KL}(q \Vert m)$$; it is symmetric, takes values in $$[0, \log 2]$$, and is 0 if and only if $$p = q$$. Hence (Theorem 1 of the paper) [[1]](#ref-1):

<span id="eq-gan-4"></span>

$$
C(G) = -\log 4 + 2\cdot \mathrm{JS}\big(p_{\text{data}} \,\Vert\, p_g\big) \tag{4}
$$

The conclusions:

- $$C(G) \ge -\log 4$$, and the minimum $$-\log 4$$ is attained if and only if $$p_g = p_{\text{data}}$$;
- At that point the optimal discriminator $$D^* = \frac{1}{2}$$ holds everywhere, and the discriminator can only guess;
- In other words, **provided the discriminator is always optimal, training the generator is minimizing the JS divergence between the generated distribution and the data distribution**. This is the theoretical basis for why a GAN can learn the data distribution.

Below, a small discrete-distribution example verifies [Eq. (3)](#eq-gan-3) and [Eq. (4)](#eq-gan-4):

```python
import numpy as np

p_data = np.array([0.5, 0.3, 0.2, 0.0])     # real distribution, 4 values
p_g    = np.array([0.1, 0.2, 0.3, 0.4])     # generated distribution

D = p_data / (p_data + p_g)                 # Eq. (3): optimal discriminator
print(D)                                    # [0.833 0.6 0.4 0.]

def xlogy(x, y):                            # convention: 0·log(0) = 0
    return np.where(x > 0, x * np.log(np.where(x > 0, y, 1)), 0.0)

V = xlogy(p_data, D).sum() + xlogy(p_g, 1 - D).sum()        # V(D*, G)
m = (p_data + p_g) / 2
jsd = 0.5 * xlogy(p_data, p_data / m).sum() + 0.5 * xlogy(p_g, p_g / m).sum()
print(V, -np.log(4) + 2 * jsd)              # -0.9433 -0.9433, the two are equal
```

### 3.5 The gap between the theoretical guarantee and real training

The paper also proves (Proposition 2) that if $$G$$ and $$D$$ have enough capacity, and at every step $$D$$ is first trained to optimality and then $$p_g$$ is updated along the gradient of $$C(G)$$, then $$p_g$$ converges to $$p_{\text{data}}$$. The reason is that $$C(G)$$ is convex as a function of $$p_g$$.

But this guarantee has three premises, none of which holds in real training:

1. **What is optimized is the network parameters $$\theta_g$$, not the distribution $$p_g$$ itself.** $$C$$ being convex in $$p_g$$ does not mean it is convex in $$\theta_g$$;
2. **The discriminator is not trained to optimality.** In practice only $$k$$ gradient steps (often $$k = 1$$) are taken on $$D$$ each time;
3. **The expectations are estimated with mini-batches**, so the gradients are noisy.

So the conclusion of [Section 3.4](#34-the-global-optimum-the-generators-objective-is-the-js-divergence) only says "where the equilibrium of the game is"; it does not guarantee that gradient descent will reach it. [Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating) and [Section 3.8](#38-difficulties-in-training) discuss the practical problems this causes.

### 3.6 The generator loss: why switch to non-saturating

According to [Eq. (2)](#eq-gan-2), the generator minimizes $$\log(1 - D(G(z)))$$. The blue line in the figure below is the curve of this function against $$D(G(z))$$: when $$D(G(z))$$ is small the curve is very flat and the gradient is tiny; only when $$D(G(z))$$ is close to 1 does the gradient become large. But early in training the generator outputs almost pure noise, the discriminator sees through it easily, and $$D(G(z))$$ is close to 0, right in the region where the gradient is tiny: **the worse the samples, the weaker the learning signal the generator gets**. This phenomenon is called saturation.

The fix is to change the generator's objective from "minimize $$\log(1 - D(G(z)))$$" to "maximize $$\log D(G(z))$$", called the **non-saturating loss** [[1]](#ref-1) [[2]](#ref-2). The two have the same goal, namely to make $$D(G(z))$$ larger, but $$-\log D(G(z))$$ has a large gradient when $$D(G(z))$$ is close to 0, which is the green line in the figure below.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 300" role="img" aria-label="The two generator losses as a function of D(G(z))">
  <path d="M90,140.0 L690,140.0" stroke="#98a2b3"/>
  <path d="M90,30 L90,250" stroke="#98a2b3"/>
  <text x="82" y="254.0" text-anchor="end" class="sm">-4</text>
  <text x="82" y="199.0" text-anchor="end" class="sm">-2</text>
  <text x="82" y="144.0" text-anchor="end" class="sm">0</text>
  <text x="82" y="89.0" text-anchor="end" class="sm">2</text>
  <text x="82" y="34.0" text-anchor="end" class="sm">4</text>
  <text x="90.0" y="268" text-anchor="middle" class="sm">0</text>
  <text x="210.0" y="268" text-anchor="middle" class="sm">0.2</text>
  <text x="330.0" y="268" text-anchor="middle" class="sm">0.4</text>
  <text x="450.0" y="268" text-anchor="middle" class="sm">0.6</text>
  <text x="570.0" y="268" text-anchor="middle" class="sm">0.8</text>
  <text x="690.0" y="268" text-anchor="middle" class="sm">1</text>
  <text x="390.0" y="290" text-anchor="middle" class="sm">D(G(z)): the probability the discriminator assigns to the generated sample being real</text>
  <path d="M91.5,140.1 L93.0,140.1 L94.5,140.2 L96.0,140.3 L97.5,140.3 L99.0,140.4 L100.5,140.5 L102.0,140.6 L103.5,140.6 L105.0,140.7 L106.5,140.8 L108.0,140.8 L109.5,140.9 L111.0,141.0 L112.5,141.1 L114.0,141.1 L115.5,141.2 L117.0,141.3 L118.5,141.3 L120.0,141.4 L121.5,141.5 L123.0,141.6 L124.5,141.6 L126.0,141.7 L127.5,141.8 L129.0,141.8 L130.5,141.9 L132.0,142.0 L133.5,142.1 L135.0,142.1 L136.5,142.2 L138.0,142.3 L139.5,142.4 L141.0,142.4 L142.5,142.5 L144.0,142.6 L145.5,142.7 L147.0,142.7 L148.5,142.8 L150.0,142.9 L151.5,143.0 L153.0,143.1 L154.5,143.1 L156.0,143.2 L157.5,143.3 L159.0,143.4 L160.5,143.4 L162.0,143.5 L163.5,143.6 L165.0,143.7 L166.5,143.8 L168.0,143.8 L169.5,143.9 L171.0,144.0 L172.5,144.1 L174.0,144.1 L175.5,144.2 L177.0,144.3 L178.5,144.4 L180.0,144.5 L181.5,144.6 L183.0,144.6 L184.5,144.7 L186.0,144.8 L187.5,144.9 L189.0,145.0 L190.5,145.0 L192.0,145.1 L193.5,145.2 L195.0,145.3 L196.5,145.4 L198.0,145.5 L199.5,145.5 L201.0,145.6 L202.5,145.7 L204.0,145.8 L205.5,145.9 L207.0,146.0 L208.5,146.1 L210.0,146.1 L211.5,146.2 L213.0,146.3 L214.5,146.4 L216.0,146.5 L217.5,146.6 L219.0,146.7 L220.5,146.7 L222.0,146.8 L223.5,146.9 L225.0,147.0 L226.5,147.1 L228.0,147.2 L229.5,147.3 L231.0,147.4 L232.5,147.5 L234.0,147.5 L235.5,147.6 L237.0,147.7 L238.5,147.8 L240.0,147.9 L241.5,148.0 L243.0,148.1 L244.5,148.2 L246.0,148.3 L247.5,148.4 L249.0,148.5 L250.5,148.6 L252.0,148.7 L253.5,148.7 L255.0,148.8 L256.5,148.9 L258.0,149.0 L259.5,149.1 L261.0,149.2 L262.5,149.3 L264.0,149.4 L265.5,149.5 L267.0,149.6 L268.5,149.7 L270.0,149.8 L271.5,149.9 L273.0,150.0 L274.5,150.1 L276.0,150.2 L277.5,150.3 L279.0,150.4 L280.5,150.5 L282.0,150.6 L283.5,150.7 L285.0,150.8 L286.5,150.9 L288.0,151.0 L289.5,151.1 L291.0,151.2 L292.5,151.3 L294.0,151.4 L295.5,151.5 L297.0,151.6 L298.5,151.7 L300.0,151.8 L301.5,152.0 L303.0,152.1 L304.5,152.2 L306.0,152.3 L307.5,152.4 L309.0,152.5 L310.5,152.6 L312.0,152.7 L313.5,152.8 L315.0,152.9 L316.5,153.0 L318.0,153.1 L319.5,153.3 L321.0,153.4 L322.5,153.5 L324.0,153.6 L325.5,153.7 L327.0,153.8 L328.5,153.9 L330.0,154.0 L331.5,154.2 L333.0,154.3 L334.5,154.4 L336.0,154.5 L337.5,154.6 L339.0,154.7 L340.5,154.9 L342.0,155.0 L343.5,155.1 L345.0,155.2 L346.5,155.3 L348.0,155.5 L349.5,155.6 L351.0,155.7 L352.5,155.8 L354.0,155.9 L355.5,156.1 L357.0,156.2 L358.5,156.3 L360.0,156.4 L361.5,156.6 L363.0,156.7 L364.5,156.8 L366.0,156.9 L367.5,157.1 L369.0,157.2 L370.5,157.3 L372.0,157.5 L373.5,157.6 L375.0,157.7 L376.5,157.9 L378.0,158.0 L379.5,158.1 L381.0,158.2 L382.5,158.4 L384.0,158.5 L385.5,158.7 L387.0,158.8 L388.5,158.9 L390.0,159.1 L391.5,159.2 L393.0,159.3 L394.5,159.5 L396.0,159.6 L397.5,159.8 L399.0,159.9 L400.5,160.0 L402.0,160.2 L403.5,160.3 L405.0,160.5 L406.5,160.6 L408.0,160.8 L409.5,160.9 L411.0,161.1 L412.5,161.2 L414.0,161.4 L415.5,161.5 L417.0,161.7 L418.5,161.8 L420.0,162.0 L421.5,162.1 L423.0,162.3 L424.5,162.4 L426.0,162.6 L427.5,162.7 L429.0,162.9 L430.5,163.0 L432.0,163.2 L433.5,163.4 L435.0,163.5 L436.5,163.7 L438.0,163.9 L439.5,164.0 L441.0,164.2 L442.5,164.4 L444.0,164.5 L445.5,164.7 L447.0,164.9 L448.5,165.0 L450.0,165.2 L451.5,165.4 L453.0,165.5 L454.5,165.7 L456.0,165.9 L457.5,166.1 L459.0,166.2 L460.5,166.4 L462.0,166.6 L463.5,166.8 L465.0,167.0 L466.5,167.2 L468.0,167.3 L469.5,167.5 L471.0,167.7 L472.5,167.9 L474.0,168.1 L475.5,168.3 L477.0,168.5 L478.5,168.7 L480.0,168.9 L481.5,169.1 L483.0,169.3 L484.5,169.5 L486.0,169.7 L487.5,169.9 L489.0,170.1 L490.5,170.3 L492.0,170.5 L493.5,170.7 L495.0,170.9 L496.5,171.1 L498.0,171.3 L499.5,171.6 L501.0,171.8 L502.5,172.0 L504.0,172.2 L505.5,172.4 L507.0,172.7 L508.5,172.9 L510.0,173.1 L511.5,173.3 L513.0,173.6 L514.5,173.8 L516.0,174.0 L517.5,174.3 L519.0,174.5 L520.5,174.8 L522.0,175.0 L523.5,175.3 L525.0,175.5 L526.5,175.8 L528.0,176.0 L529.5,176.3 L531.0,176.5 L532.5,176.8 L534.0,177.0 L535.5,177.3 L537.0,177.6 L538.5,177.8 L540.0,178.1 L541.5,178.4 L543.0,178.7 L544.5,179.0 L546.0,179.2 L547.5,179.5 L549.0,179.8 L550.5,180.1 L552.0,180.4 L553.5,180.7 L555.0,181.0 L556.5,181.3 L558.0,181.6 L559.5,182.0 L561.0,182.3 L562.5,182.6 L564.0,182.9 L565.5,183.2 L567.0,183.6 L568.5,183.9 L570.0,184.3 L571.5,184.6 L573.0,185.0 L574.5,185.3 L576.0,185.7 L577.5,186.0 L579.0,186.4 L580.5,186.8 L582.0,187.2 L583.5,187.5 L585.0,187.9 L586.5,188.3 L588.0,188.7 L589.5,189.1 L591.0,189.5 L592.5,190.0 L594.0,190.4 L595.5,190.8 L597.0,191.3 L598.5,191.7 L600.0,192.2 L601.5,192.6 L603.0,193.1 L604.5,193.6 L606.0,194.1 L607.5,194.6 L609.0,195.1 L610.5,195.6 L612.0,196.1 L613.5,196.6 L615.0,197.2 L616.5,197.7 L618.0,198.3 L619.5,198.9 L621.0,199.5 L622.5,200.1 L624.0,200.7 L625.5,201.3 L627.0,202.0 L628.5,202.6 L630.0,203.3 L631.5,204.0 L633.0,204.7 L634.5,205.5 L636.0,206.2 L637.5,207.0 L639.0,207.8 L640.5,208.6 L642.0,209.5 L643.5,210.3 L645.0,211.2 L646.5,212.2 L648.0,213.1 L649.5,214.1 L651.0,215.2 L652.5,216.2 L654.0,217.4 L655.5,218.5 L657.0,219.8 L658.5,221.0 L660.0,222.4 L661.5,223.8 L663.0,225.3 L664.5,226.9 L666.0,228.5 L667.5,230.3 L669.0,232.2 L670.5,234.2 L672.0,236.4 L673.5,238.8 L675.0,241.4 L676.5,244.3 L678.0,247.6" fill="none" stroke="#2a6fdb" stroke-width="2"/>
  <path d="M102.0,32.4 L103.5,35.7 L105.0,38.6 L106.5,41.2 L108.0,43.6 L109.5,45.8 L111.0,47.8 L112.5,49.7 L114.0,51.5 L115.5,53.1 L117.0,54.7 L118.5,56.2 L120.0,57.6 L121.5,59.0 L123.0,60.2 L124.5,61.5 L126.0,62.6 L127.5,63.8 L129.0,64.8 L130.5,65.9 L132.0,66.9 L133.5,67.8 L135.0,68.8 L136.5,69.7 L138.0,70.5 L139.5,71.4 L141.0,72.2 L142.5,73.0 L144.0,73.8 L145.5,74.5 L147.0,75.3 L148.5,76.0 L150.0,76.7 L151.5,77.4 L153.0,78.0 L154.5,78.7 L156.0,79.3 L157.5,79.9 L159.0,80.5 L160.5,81.1 L162.0,81.7 L163.5,82.3 L165.0,82.8 L166.5,83.4 L168.0,83.9 L169.5,84.4 L171.0,84.9 L172.5,85.4 L174.0,85.9 L175.5,86.4 L177.0,86.9 L178.5,87.4 L180.0,87.8 L181.5,88.3 L183.0,88.7 L184.5,89.2 L186.0,89.6 L187.5,90.0 L189.0,90.5 L190.5,90.9 L192.0,91.3 L193.5,91.7 L195.0,92.1 L196.5,92.5 L198.0,92.8 L199.5,93.2 L201.0,93.6 L202.5,94.0 L204.0,94.3 L205.5,94.7 L207.0,95.0 L208.5,95.4 L210.0,95.7 L211.5,96.1 L213.0,96.4 L214.5,96.8 L216.0,97.1 L217.5,97.4 L219.0,97.7 L220.5,98.0 L222.0,98.4 L223.5,98.7 L225.0,99.0 L226.5,99.3 L228.0,99.6 L229.5,99.9 L231.0,100.2 L232.5,100.5 L234.0,100.8 L235.5,101.0 L237.0,101.3 L238.5,101.6 L240.0,101.9 L241.5,102.2 L243.0,102.4 L244.5,102.7 L246.0,103.0 L247.5,103.2 L249.0,103.5 L250.5,103.7 L252.0,104.0 L253.5,104.2 L255.0,104.5 L256.5,104.7 L258.0,105.0 L259.5,105.2 L261.0,105.5 L262.5,105.7 L264.0,106.0 L265.5,106.2 L267.0,106.4 L268.5,106.7 L270.0,106.9 L271.5,107.1 L273.0,107.3 L274.5,107.6 L276.0,107.8 L277.5,108.0 L279.0,108.2 L280.5,108.4 L282.0,108.7 L283.5,108.9 L285.0,109.1 L286.5,109.3 L288.0,109.5 L289.5,109.7 L291.0,109.9 L292.5,110.1 L294.0,110.3 L295.5,110.5 L297.0,110.7 L298.5,110.9 L300.0,111.1 L301.5,111.3 L303.0,111.5 L304.5,111.7 L306.0,111.9 L307.5,112.1 L309.0,112.3 L310.5,112.5 L312.0,112.7 L313.5,112.8 L315.0,113.0 L316.5,113.2 L318.0,113.4 L319.5,113.6 L321.0,113.8 L322.5,113.9 L324.0,114.1 L325.5,114.3 L327.0,114.5 L328.5,114.6 L330.0,114.8 L331.5,115.0 L333.0,115.1 L334.5,115.3 L336.0,115.5 L337.5,115.6 L339.0,115.8 L340.5,116.0 L342.0,116.1 L343.5,116.3 L345.0,116.5 L346.5,116.6 L348.0,116.8 L349.5,117.0 L351.0,117.1 L352.5,117.3 L354.0,117.4 L355.5,117.6 L357.0,117.7 L358.5,117.9 L360.0,118.0 L361.5,118.2 L363.0,118.3 L364.5,118.5 L366.0,118.6 L367.5,118.8 L369.0,118.9 L370.5,119.1 L372.0,119.2 L373.5,119.4 L375.0,119.5 L376.5,119.7 L378.0,119.8 L379.5,120.0 L381.0,120.1 L382.5,120.2 L384.0,120.4 L385.5,120.5 L387.0,120.7 L388.5,120.8 L390.0,120.9 L391.5,121.1 L393.0,121.2 L394.5,121.3 L396.0,121.5 L397.5,121.6 L399.0,121.8 L400.5,121.9 L402.0,122.0 L403.5,122.1 L405.0,122.3 L406.5,122.4 L408.0,122.5 L409.5,122.7 L411.0,122.8 L412.5,122.9 L414.0,123.1 L415.5,123.2 L417.0,123.3 L418.5,123.4 L420.0,123.6 L421.5,123.7 L423.0,123.8 L424.5,123.9 L426.0,124.1 L427.5,124.2 L429.0,124.3 L430.5,124.4 L432.0,124.5 L433.5,124.7 L435.0,124.8 L436.5,124.9 L438.0,125.0 L439.5,125.1 L441.0,125.3 L442.5,125.4 L444.0,125.5 L445.5,125.6 L447.0,125.7 L448.5,125.8 L450.0,126.0 L451.5,126.1 L453.0,126.2 L454.5,126.3 L456.0,126.4 L457.5,126.5 L459.0,126.6 L460.5,126.7 L462.0,126.9 L463.5,127.0 L465.0,127.1 L466.5,127.2 L468.0,127.3 L469.5,127.4 L471.0,127.5 L472.5,127.6 L474.0,127.7 L475.5,127.8 L477.0,127.9 L478.5,128.0 L480.0,128.2 L481.5,128.3 L483.0,128.4 L484.5,128.5 L486.0,128.6 L487.5,128.7 L489.0,128.8 L490.5,128.9 L492.0,129.0 L493.5,129.1 L495.0,129.2 L496.5,129.3 L498.0,129.4 L499.5,129.5 L501.0,129.6 L502.5,129.7 L504.0,129.8 L505.5,129.9 L507.0,130.0 L508.5,130.1 L510.0,130.2 L511.5,130.3 L513.0,130.4 L514.5,130.5 L516.0,130.6 L517.5,130.7 L519.0,130.8 L520.5,130.9 L522.0,131.0 L523.5,131.1 L525.0,131.2 L526.5,131.3 L528.0,131.3 L529.5,131.4 L531.0,131.5 L532.5,131.6 L534.0,131.7 L535.5,131.8 L537.0,131.9 L538.5,132.0 L540.0,132.1 L541.5,132.2 L543.0,132.3 L544.5,132.4 L546.0,132.5 L547.5,132.5 L549.0,132.6 L550.5,132.7 L552.0,132.8 L553.5,132.9 L555.0,133.0 L556.5,133.1 L558.0,133.2 L559.5,133.3 L561.0,133.3 L562.5,133.4 L564.0,133.5 L565.5,133.6 L567.0,133.7 L568.5,133.8 L570.0,133.9 L571.5,133.9 L573.0,134.0 L574.5,134.1 L576.0,134.2 L577.5,134.3 L579.0,134.4 L580.5,134.5 L582.0,134.5 L583.5,134.6 L585.0,134.7 L586.5,134.8 L588.0,134.9 L589.5,135.0 L591.0,135.0 L592.5,135.1 L594.0,135.2 L595.5,135.3 L597.0,135.4 L598.5,135.4 L600.0,135.5 L601.5,135.6 L603.0,135.7 L604.5,135.8 L606.0,135.9 L607.5,135.9 L609.0,136.0 L610.5,136.1 L612.0,136.2 L613.5,136.2 L615.0,136.3 L616.5,136.4 L618.0,136.5 L619.5,136.6 L621.0,136.6 L622.5,136.7 L624.0,136.8 L625.5,136.9 L627.0,136.9 L628.5,137.0 L630.0,137.1 L631.5,137.2 L633.0,137.3 L634.5,137.3 L636.0,137.4 L637.5,137.5 L639.0,137.6 L640.5,137.6 L642.0,137.7 L643.5,137.8 L645.0,137.9 L646.5,137.9 L648.0,138.0 L649.5,138.1 L651.0,138.2 L652.5,138.2 L654.0,138.3 L655.5,138.4 L657.0,138.4 L658.5,138.5 L660.0,138.6 L661.5,138.7 L663.0,138.7 L664.5,138.8 L666.0,138.9 L667.5,138.9 L669.0,139.0 L670.5,139.1 L672.0,139.2 L673.5,139.2 L675.0,139.3 L676.5,139.4 L678.0,139.4 L679.5,139.5 L681.0,139.6 L682.5,139.7 L684.0,139.7 L685.5,139.8 L687.0,139.9 L688.5,139.9" fill="none" stroke="#12b76a" stroke-width="2"/>
  <text x="110.0" y="174.0" style="fill:#2a6fdb">Original: log(1 − D(G(z)))</text>
  <text x="186.0" y="67.5" style="fill:#12b76a">Non-saturating: −log D(G(z))</text>
  <text x="102.0" y="236.0" class="sm">Early in training the samples are poor, D(G(z)) ≈ 0: the blue line is flat, the green line is steep</text>
</svg>
<figcaption>The two generator losses (lower is better) as a function of D(G(z)). The original loss is almost flat when D(G(z)) is close to 0 and becomes steep only close to 1, that is, when the samples are already good; the non-saturating loss is the opposite, with larger gradients for worse samples. Redrawn from the curves in the CS231n slides <a href="#ref-3">[3]</a>.</figcaption>
</figure>

**It is clearer in terms of the logit.** The last layer of the discriminator is usually a sigmoid: $$D = \sigma(a)$$, where $$a$$ is the logit. Using $$\sigma'(a) = \sigma(a)(1 - \sigma(a))$$, the gradients of the two generator losses with respect to the logit are:

$$
\frac{\partial}{\partial a}\log\big(1 - \sigma(a)\big) = -\sigma(a) = -D, \qquad\qquad \frac{\partial}{\partial a}\Big(-\log \sigma(a)\Big) = -\big(1 - \sigma(a)\big) = -(1 - D)
$$

| | Generator minimizes | Gradient w.r.t. the logit | When $$D(G(z)) \approx 0$$ (early training) | When $$D(G(z)) \approx 1$$ |
|---|---|---|---|---|
| Original (saturating) | $$\log(1 - D(G(z)))$$ | $$-D$$ | $$\approx 0$$, hardly learns | $$\approx -1$$ |
| non-saturating | $$-\log D(G(z))$$ | $$-(1 - D)$$ | $$\approx -1$$, the strongest learning signal | $$\approx 0$$ |

The gradients point in the same direction (both increase the logit), but their magnitudes are exactly reversed. The non-saturating version gives the strongest signal when the samples are poor, which is exactly what we want, so it is the standard practice. In code, it is simply "set the label of the generated samples to 1 and compute the BCE" ([Section 4.3](#43-the-simplest-gan-a-line-by-line-reading)).

Note that after changing the generator loss, the conclusion of [Section 3.4](#34-the-global-optimum-the-generators-objective-is-the-js-divergence) that "it minimizes the JS divergence" no longer holds strictly. Arjovsky and Bottou [[7]](#ref-7) proved that when the discriminator is optimal, the gradient of the non-saturating loss corresponds to minimizing $$\mathrm{KL}(p_g \Vert p_{\text{data}}) - 2\,\mathrm{JS}(p_{\text{data}} \Vert p_g)$$. Here $$\mathrm{KL}(p_g \Vert p_{\text{data}})$$ penalizes heavily "generating samples that are not in the data" and penalizes very lightly "missing some modes of the data". This is one explanation for why GANs are prone to mode collapse ([Section 3.8](#38-difficulties-in-training)).

### 3.7 Summary: the GAN training algorithm

| Step | Formula (Algorithm 1 of the paper [[1]](#ref-1), batch size denoted $$B$$) | Code ([Section 4.4](#44-the-full-training-loop)) |
|---|---|---|
| 0 | Initialize $$G$$, $$D$$; normalize the data to $$[-1, 1]$$ | `weights_init`; `x / 127.5 - 1` |
| 1 | Sample $$B$$ noise vectors $$z^{(i)} \sim \mathcal{N}(0, I)$$ and $$B$$ real samples $$x^{(i)}$$ | `torch.randn(B, z_dim)`; take a batch |
| 2 | Discriminator gradient **ascent**: $$\nabla_{\theta_d}\frac1B\sum_i\big[\log D(x^{(i)}) + \log(1 - D(G(z^{(i)})))\big]$$, repeated $$k$$ times | The sum of the BCE with real label 1 and the BCE with generated label 0, `fake.detach()` |
| 3 | Sample $$B$$ noise vectors again | In practice the `fake` from step 1 is often reused directly |
| 4 | Generator gradient **ascent** (non-saturating): $$\nabla_{\theta_g}\frac1B\sum_i\log D(G(z^{(i)}))$$ | The BCE with the generated samples labeled 1, no detach |
| 5 | Repeat 1 to 4; after training keep only $$G$$, and generate with $$x = G(z)$$ | `G(torch.randn(n, z_dim))` |

There is no consensus on the choice of $$k$$: the original paper's experiments used $$k = 1$$, and some work found that $$k > 1$$ is more stable. WGAN-type methods usually use $$k = 5$$ ([Section 5.2](#52-wgan-and-wgan-gp)). After training only the generator is needed to generate data.

### 3.8 Difficulties in training

GANs generate high-quality samples but are notoriously hard to train. The common problems fall into four categories:

**(1) Vanishing gradients when the discriminator is too strong.** High-dimensional data such as images actually concentrates on a low-dimensional manifold, and early in training $$p_g$$ and $$p_{\text{data}}$$ barely overlap. When two distributions do not overlap, $$\mathrm{JS} = \log 2$$ is a constant, independent of how far $$p_g$$ is from $$p_{\text{data}}$$, so no gradient tells the generator "which way is closer" [[7]](#ref-7). The discriminator can then classify perfectly, and the generator gradient with the original loss tends to 0 (the saturation of [Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating)); the non-saturating loss does have gradients, but they have large variance and training is unstable. This is exactly the problem that WGAN ([Section 5.2](#52-wgan-and-wgan-gp)) sets out to solve.

**(2) Mode collapse.** The generator produces only a few kinds of samples (for example it can only draw one class of clothes), because as long as these few can fool the discriminator the loss is low enough. When the discriminator notices, it starts penalizing these, and the generator jumps wholesale to a few other kinds, and so on back and forth, never covering all the modes. The two-dimensional experiment in [Section 4.6](#46-experiments) shows this phenomenon directly.

**(3) Non-convergence and oscillation.** When a minimax game is solved with gradient descent, it does not necessarily converge to the equilibrium. Goodfellow's tutorial [[2]](#ref-2) gives the simplest example: $$\min_x\max_y\ xy$$, whose equilibrium is $$(0, 0)$$. When the two players update their gradients simultaneously, the trajectory circles around the equilibrium and spirals farther and farther away:

```python
x, y, lr = 1.0, 1.0, 0.1
for _ in range(100):
    # simultaneous: x minimizes xy (gradient y), y maximizes xy (gradient x)
    x, y = x - lr * y, y + lr * x
print((x ** 2 + y ** 2) ** 0.5)            # 2.33: ever farther away (initially 1.41)

x, y = 1.0, 1.0
for _ in range(100):
    x = x - lr * y                         # alternating: y uses the updated x
    y = y + lr * x
print((x ** 2 + y ** 2) ** 0.5)            # 1.39: circles, neither diverges nor converges
```

The alternating training of a GAN is the second kind. The loss curves in practice therefore often oscillate up and down rather than decreasing monotonically as in ordinary supervised learning, and **the value of the loss says nothing about the quality of the generation**.

**(4) Hard to evaluate.** A GAN has no likelihood, so models cannot be compared with the ELBO on a test set as with a VAE (see [the math foundations post, Section 8.2](/deep-learning/en/math-foundation/#82-the-evidence-lower-bound-elbo)). A commonly used metric is FID (see [the evaluation metrics post, Section 4](/deep-learning/en/metrics/#4-fid)) [[18]](#ref-18): extract the features of real and generated images with a pretrained Inception network, fit a Gaussian to each, and compute the Fréchet distance between the two Gaussians; smaller is better. FID reflects both sample quality and diversity.

## 4. Implementation

### 4.1 Minimal version: checking the optimal discriminator and the JS divergence numerically

Before writing any network, let us check the results of [Section 3.2](#32-the-optimal-discriminator) and [Section 3.4](#34-the-global-optimum-the-generators-objective-is-the-js-divergence) numerically on a grid with a few lines of numpy (the end of Section 3.4 checked the same identity on a discrete distribution; here we switch to continuous Gaussians and vary the generator's mean): the real data is $$\mathcal N(2, 1)$$, the generator outputs $$\mathcal N(\mu, 1)$$, and for several values of $$\mu$$ we compute the value function under the optimal discriminator:

```python
import numpy as np

x = np.linspace(-8, 12, 20001)
dx = x[1] - x[0]
def gauss(m, s=1.0):
    return np.exp(-(x - m) ** 2 / (2 * s * s)) / np.sqrt(2 * np.pi * s * s)

p_data = gauss(2.0)                                      # real data: N(2, 1)
for mu in (-2.0, 0.0, 1.0, 2.0):                         # generator's p_g = N(mu, 1)
    p_g = gauss(mu)
    d_star = p_data / (p_data + p_g + 1e-300)            # optimal discriminator
    v = np.sum(p_data * np.log(d_star + 1e-300) + p_g * np.log(1 - d_star + 1e-300)) * dx
    m = (p_data + p_g) / 2
    jsd = 0.5 * np.sum(p_data * np.log(p_data / m + 1e-300)
                       + p_g * np.log(p_g / m + 1e-300)) * dx
    d2 = d_star[np.argmin(abs(x - 2))]                   # D*(2)
    print(f"mu={mu:4.1f}  V={v:7.4f}  "
          f"-log4+2JSD={-np.log(4) + 2 * jsd:7.4f}  D*(2)={d2:.3f}")
```

The two columns in the output are exactly equal, and at $$\mu = 2$$ they reach $$-1.3863$$, with $$D^*(2) = 0.5$$. Note that at $$\mu = -2$$ the value is already close to 0 (the JS divergence is close to its upper bound $$\log 2$$), and moving $$\mu$$ further left hardly changes it: when the two distributions barely overlap, the JS divergence (see [the math foundations post, Section 6.5](/deep-learning/en/math-foundation/#65-js-divergence)) gives no signal about "which way to go". This is the training difficulty of [Section 3.8](#38-difficulties-in-training) and the starting point of [WGAN](#52-wgan-and-wgan-gp).

### 4.2 Architecture tricks

For images [[3]](#ref-3):

- The generator usually consists of upsampling modules, such as fractionally-strided convolution (that is, transposed convolution, also called deconvolution), which enlarges the size through convolution layers with suitably designed stride and other parameters;
- The discriminator is usually just a standard convolutional classification network.

DCGAN [[6]](#ref-6) summarized architecture guidelines for stably training convolutional GANs:

1. No pooling layers: the discriminator downsamples with strided convolutions and the generator upsamples with transposed convolutions (see [the neural network basics post, Section 8.3](/deep-learning/en/nn-basics/#83-transposed-convolution));
2. Use BatchNorm in both the generator and the discriminator (but not in the output layer of the generator and the input layer of the discriminator, see [the neural network basics post, Section 10.1](/deep-learning/en/nn-basics/#101-four-kinds-of-normalization));
3. Remove the fully connected hidden layers in deep networks;
4. The generator uses ReLU everywhere except the output layer, which uses Tanh (so the data must be normalized to $$[-1, 1]$$);
5. The discriminator uses LeakyReLU everywhere.

The paper also gives two training tips: initialize the weights from a Gaussian with mean 0 and standard deviation 0.02, $$\mathcal{N}(0, 0.02^2)$$; and use an Adam learning rate of $$2 \times 10^{-4}$$ with $$\beta_1$$ lowered from the default 0.9 to 0.5 to reduce oscillation. Below is the generator example from the DCGAN paper (for $$64 \times 64$$ LSUN images):

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models/dcgan-generator.png" alt="Structure of the DCGAN generator">
<figcaption>The DCGAN generator: the 100-dimensional z is projected by a fully connected layer and reshaped into 4×4×1024, then passes through 4 transposed convolutions with stride 2 (CONV 1 to CONV 4) to give the 64×64×3 image G(z). Source: Figure 1 of the DCGAN paper <a href="#ref-6">[6]</a>, cropped from the CS231n slides <a href="#ref-3">[3]</a>.</figcaption>
</figure>

With each transposed convolution, the side length doubles and the number of channels halves.

### 4.3 The simplest GAN: a line-by-line reading

Take [gan.py](https://github.com/eriklindernoren/PyTorch-GAN/blob/master/implementations/gan/gan.py) from PyTorch-GAN [[8]](#ref-8) as an example; both the generator and the discriminator are fully connected networks.

**(1) The generator**

- The input noise $$z$$ has shape `(batch_size, latent_dim)` and is sampled from the **standard normal distribution** $$\mathcal{N}(0, 1)$$; `latent_dim` is 100 by default;
- The whole generator is made of 4 Linear + BatchNorm1d + LeakyReLU blocks followed by a final Linear whose output dimension is the product $$C \times H \times W$$ of the image shape; it is limited to $$[-1, 1]$$ by Tanh and then reshaped to the image shape.

```python
img_shape = (opt.channels, opt.img_size, opt.img_size)      # (1, 28, 28)

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                # Note: the second positional argument is eps, not momentum. Writing 0.8
                # in the original code is most likely a typo for momentum=0.8; eps=0.8
                # makes the normalization deviate noticeably from standard BatchNorm
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(opt.latent_dim, 128, normalize=False),        # 100 -> 128, no BN in layer 1
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(img_shape))),            # 1024 -> 784
            nn.Tanh()                                # output in [-1, 1], like the real images
        )

    def forward(self, z):                                        # z: [B, 100]
        img = self.model(z)                                      # [B, 784]
        img = img.view(img.size(0), *img_shape)                  # [B, 1, 28, 28]
        return img
```

```python
# The original code uses the old PyTorch Variable style. Since PyTorch 0.4, Variable and
# Tensor have been merged and a plain tensor is enough. Real images need no gradient:
# real_imgs = imgs.to(device)
real_imgs = Variable(imgs.type(Tensor))

# Noise: standard normal N(0, 1), shape [B, latent_dim]. The equivalent new style:
# z = torch.randn(B, opt.latent_dim)
z = Variable(Tensor(np.random.normal(0, 1, (imgs.shape[0], opt.latent_dim))))

gen_imgs = generator(z)                                          # G(z): [B, 1, 28, 28]
```

**(2) The discriminator**

The discriminator is also a few Linear + LeakyReLU layers that finally output a scalar. Here a Sigmoid is attached at the end, limiting the output to $$[0, 1]$$ to represent "the probability of being real data", $$D(x)$$.

```python
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(int(np.prod(img_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),                                        # D(x) ∈ (0, 1)
        )

    def forward(self, img):
        img_flat = img.view(img.size(0), -1)  # flatten the image to [B, 784]
        validity = self.model(img_flat)       # [B, 1]
        return validity
```

**(3) The training loss**

In alternating training the losses fall into two kinds:

- The generator has only one loss: the discriminator's output on the generated samples should "look real", that is, the BCE against label 1 is minimized. This is the non-saturating loss of [Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating): $$\operatorname{BCE}(D(G(z)), 1) = -\log D(G(z))$$;
- The discriminator's loss has two parts:
    - Given generated samples, the output should say fake, that is, the BCE against label 0 is minimized: $$-\log(1 - D(G(z)))$$;
    - Given real data, the output should say real, that is, the BCE against label 1 is minimized: $$-\log D(x)$$.

    Adding the two parts gives the negative of [Eq. (1)](#eq-gan-1).

```python
adversarial_loss = torch.nn.BCELoss()

# Labels: imgs has shape (B, C, H, W), so valid and fake are both (B, 1)
valid = Variable(Tensor(imgs.size(0), 1).fill_(1.0), requires_grad=False)   # real: 1
fake = Variable(Tensor(imgs.size(0), 1).fill_(0.0), requires_grad=False)    # fake: 0

# ---------------- train the generator ----------------
optimizer_G.zero_grad()
z = Variable(Tensor(np.random.normal(0, 1, (imgs.shape[0], opt.latent_dim))))
gen_imgs = generator(z)
# The generator's goal: fool the discriminator. Label 1, i.e. -log D(G(z)) (non-saturating)
g_loss = adversarial_loss(discriminator(gen_imgs), valid)
g_loss.backward()
optimizer_G.step()

# ---------------- train the discriminator ----------------
optimizer_D.zero_grad()
real_loss = adversarial_loss(discriminator(real_imgs), valid)              # -log D(x)
# Note detach() here: when training the discriminator, stop the gradient from
# flowing back to the generator through gen_imgs
fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)  # -log(1 - D(G(z)))
d_loss = (real_loss + fake_loss) / 2
d_loss.backward()
optimizer_D.step()
```

Notes on the code:

- BCELoss computes the loss between the discriminator's output and the corresponding labels: the label of generated samples is 0 and that of real images is 1.
- **When computing the discriminator's loss on the generated samples (`fake_loss`), use `gen_imgs.detach()`.** `gen_imgs` is the generator's output, and the gradient can flow all the way back to the generator. The generator should be fixed while the discriminator is trained, so this path has to be cut. `real_imgs` needs no `detach()`, because it has nothing to do with the generator. This detail is crucial: without detach, `d_loss.backward()` also computes gradients for the generator's parameters (in the direction that makes the generator "easier to detect"); although `optimizer_D.step()` does not update the generator here, those gradients stay in the `.grad` of the generator's parameters, and an extra useless backward pass is done (see [the neural network basics post, Section 4](/deep-learning/en/nn-basics/#4-backpropagation-and-autograd)).
- Conversely, when training the generator you **must not** detach: the gradient of `g_loss` has to pass through the discriminator back to the generator. This step also leaves gradients on the discriminator's parameters, so `optimizer_D.zero_grad()` is required before the next discriminator update.
- The discriminator's final loss `d_loss` is half of the sum of `real_loss` and `fake_loss`. Dividing by 2 only puts the value on the same scale as the generator's loss and does not affect the optimum.
- This code trains the generator first and then the discriminator, the opposite of the order in the algorithm of [Section 3.7](#37-summary-the-gan-training-algorithm). Either order works, since the training alternates.

### 4.4 The full training loop

Below is a more modern and more robust way of writing it, and it is also the code used in the experiments of [Section 4.6](#46-experiments): the discriminator outputs the logit directly (no Sigmoid), and the loss uses `binary_cross_entropy_with_logits`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def weights_init(m):                                       # DCGAN: weights ~ N(0, 0.02²)
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0, 0.02)
    if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
        nn.init.normal_(m.weight, 1, 0.02); nn.init.zeros_(m.bias)

G, D = DCGenerator(), DCDiscriminator()                    # see Section 4.5; D outputs a(x)
G.apply(weights_init); D.apply(weights_init)
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

for epoch in range(10):
    for x, _ in train_loader:  # x: [B, 1, 28, 28], already normalized to [-1, 1]
        B = x.shape[0]
        fake = G(torch.randn(B, 100))                      # G(z)

        # ---- Discriminator: maximize log D(x) + log(1 - D(G(z))), i.e. minimize the two BCEs
        logit_real, logit_fake = D(x), D(fake.detach())    # detach: no update of G
        loss_D = F.binary_cross_entropy_with_logits(logit_real,
                                                    torch.ones_like(logit_real)) \
               + F.binary_cross_entropy_with_logits(logit_fake, torch.zeros_like(logit_fake))
        opt_D.zero_grad(); loss_D.backward(); opt_D.step()

        # ---- Generator (non-saturating): minimize -log D(G(z))
        logit_gen = D(fake)                                # no detach; uses the updated D
        loss_G = F.binary_cross_entropy_with_logits(logit_gen, torch.ones_like(logit_gen))
        opt_G.zero_grad(); loss_G.backward(); opt_G.step()

# generation
G.eval()
with torch.no_grad():
    samples = G(torch.randn(64, 100))          # in [-1, 1]; show (samples + 1) / 2
```

> **Pitfalls**
>
> 1. **Use logits + `binary_cross_entropy_with_logits`, not Sigmoid + `BCELoss`.** When the discriminator is very confident, the sigmoid output becomes exactly 0 or 1, the $$\log 0$$ in `BCELoss` is clamped, and the gradient vanishes or becomes NaN. The `with_logits` version computes the sigmoid and the log together ($$-\log\sigma(a) = \operatorname{softplus}(-a)$$) and is numerically stable.
> 2. **The data normalization must match the generator's output layer.** The generator outputs $$[-1, 1]$$ through Tanh, so the real images must be normalized to $$[-1, 1]$$ (`Normalize((0.5,), (0.5,))`). If the real images are in $$[0, 1]$$, the discriminator can tell real from fake just by looking at the pixel range.
> 3. **`detach` is used only in the discriminator step.** The discriminator step uses `fake.detach()`; the generator step uses `fake` without detach, otherwise `loss_G` cannot flow back to the generator.
> 4. **Call `zero_grad` before every step.** The backward pass of the generator step leaves gradients on the discriminator's parameters; if they are not cleared before the discriminator step, these gradients get accumulated.
> 5. **The label in the generator loss is 1, not 0.** Setting the label to 0 and negating (`-BCE(D(G(z)), 0)`) is the original saturating loss, which hardly learns early in training ([Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating), [Section 4.6](#46-experiments)).
> 6. **Switch to `G.eval()` for generation.** BatchNorm behaves differently in training and inference; generating in `train()` mode with a small batch makes the result depend on the other samples in the batch.
> 7. **Do not judge training by the loss.** In healthy training both `loss_D` and `loss_G` oscillate around some value; a discriminator loss that drops to nearly 0 quickly usually means the discriminator is too strong and the generator cannot learn. Look at the generated samples regularly.

### 4.5 DCGAN

Replacing the fully connected layers with convolutions gives DCGAN [[6]](#ref-6). Below is a small version adapted to $$28 \times 28$$ grayscale images, following the guidelines of [Section 4.2](#42-architecture-tricks):

```python
class DCGenerator(nn.Module):
    def __init__(self, z_dim=100, ch=64):
        super().__init__()
        self.ch = ch
        # project and reshape: 100 -> 128×7×7
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 2 * ch * 7 * 7,
                      bias=False), nn.BatchNorm1d(2 * ch * 7 * 7), nn.ReLU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1, bias=False),         # 7 -> 14
            nn.BatchNorm2d(ch), nn.ReLU(),
            nn.ConvTranspose2d(ch, 1, 4, 2, 1),  # 14 -> 28
            nn.Tanh())                           # output layer: Tanh, no BN

    def forward(self, z):                                                # z: [B, 100]
        return self.net(self.fc(z).view(-1, 2 * self.ch, 7, 7))          # [B, 1, 28, 28]


class DCDiscriminator(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.LeakyReLU(0.2),  # 28 -> 14, no BN in the input layer
            nn.Conv2d(ch, 2 * ch, 4, 2, 1, bias=False),    # 14 -> 7
            nn.BatchNorm2d(2 * ch), nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(2 * ch * 7 * 7, 1))  # outputs the logit, no Sigmoid

    def forward(self, x):                                                # x: [B, 1, 28, 28]
        return self.net(x)                                               # [B, 1]
```

`ConvTranspose2d(k=4, s=2, p=1)` enlarges the side length by exactly a factor of 2 and `Conv2d(k=4, s=2, p=1)` shrinks it by exactly a factor of 2, matching one-to-one. A convolution layer followed immediately by BatchNorm needs no bias, because BatchNorm subtracts the mean and the bias cancels out.

### 4.6 Experiments

**Experiment 1: MLP GAN and DCGAN on FashionMNIST.** Using the training loop of [Section 4.4](#44-the-full-training-loop) (non-saturating loss, Adam $$2 \times 10^{-4}$$, $$\beta_1 = 0.5$$, batch 128), we train the MLP GAN of [Section 4.3](#43-the-simplest-gan-a-line-by-line-reading) (BatchNorm with default parameters) and the DCGAN of [Section 4.5](#45-dcgan) for 10 epochs each.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models-2-gan/fmnist_samples.png" alt="Samples of the MLP GAN and DCGAN at different epochs">
<figcaption>Generations from the same fixed set of z at epochs 1, 3 and 10. By epoch 10 the MLP GAN can already draw the outlines of tops, trousers and shoes, but full of salt-and-pepper noise: a fully connected network has no prior that "neighboring pixels are correlated", and the discriminator also has trouble spotting this kind of pixel-wise noise. The DCGAN already has clear classes at epoch 3, and its samples at epoch 10 are smooth, with more detail and a diverse set of classes. The two have similar parameter counts (the MLP GAN's generator has about 1.5 million parameters, the DCGAN's about 770 thousand); the difference comes from the structural prior of convolution.</figcaption>
</figure>

The discriminator's output during training (the batch average recorded every 50 steps, then smoothed over 5 points):

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models-2-gan/fmnist_curves.png" alt="D(x) and D(G(z)) during training">
<figcaption>The ideal equilibrium is both lines equal to 0.5 (<a href="#34-the-global-optimum-the-generators-objective-is-the-js-divergence">Section 3.4</a>). Both lines of the MLP GAN quickly get close to 0.5; this does not mean the generator is already perfect, but that the discriminator is too weak and can no longer tell apart the noisy fake images. The DCGAN's discriminator is stronger: D(x) oscillates between 0.55 and 0.8 and D(G(z)) between 0.2 and 0.5 (<a href="#38-difficulties-in-training">Section 3.8</a>, point 3), but the generation quality improves steadily. So these curves can only be used to spot anomalies (for example D(G(z)) staying close to 0 means the generator cannot learn); they cannot replace looking at the samples.</figcaption>
</figure>

On a CPU, training the two models for 10 epochs each takes about 9 minutes in total.

**Experiment 2: three losses on the 2-D eight Gaussians.** To see the phenomena of [Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating) and [Section 3.8](#38-difficulties-in-training) directly, we use a two-dimensional toy distribution: 8 Gaussians arranged in a ring. The generator and the discriminator are both two-layer MLPs, and the three settings use exactly the same networks, optimizer (Adam $$10^{-4}$$) and 5 discriminator updates per round; only the loss differs: the original saturating loss, the non-saturating loss and WGAN-GP ([Section 5.2](#52-wgan-and-wgan-gp)). The "number of modes covered" counts a mode as covered when more than 2% of the samples fall within 0.3 of a Gaussian center.

<figure class="sd-img">
<img src="/deep-learning/assets/generative-models-2-gan/toy_8gaussians.png" alt="Training of three losses on the 2-D eight Gaussians">
<figcaption>Gray is the real data and red is the generated samples (the same fixed 2000 values of z). Row 1, the original loss: after 5 discriminator updates per round it easily sees through the generated samples, the generator gradient is tiny, the samples are still scattered at step 2000, and only half of the modes are covered at step 6000. Row 2, the non-saturating loss: it learns quickly, but from step 2000 it collapses to 2 modes and never recovers; this is mode collapse. Row 3, WGAN-GP: all 8 modes are already covered at step 2000.</figcaption>
</figure>

| loss | Step 500 | Step 2000 | Step 6000 | Fraction of samples near some mode at step 6000 |
|---|---|---|---|---|
| Original (saturating) | 0 / 8 | 2 / 8 | 4 / 8 | 38% |
| non-saturating | 2 / 8 | 2 / 8 | 2 / 8 | 96% |
| WGAN-GP | 0 / 8 | 8 / 8 | 8 / 8 | 64% |

With the non-saturating version, 96% of the samples fall near a mode; judged only by "do the samples look real" it is the best, but it covers only 2 modes. This matches the analysis of [Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating): it fears generating samples that "do not look real" more than it fears missing modes. Note that this is a small experiment: with only 1 discriminator update per round, or with the learning rate raised to $$10^{-3}$$, the first two losses can also cover all the modes of this simple distribution. What it shows is that these problems **can** appear when the discriminator is strong, not that they always do.

## 5. Variants of GAN

There is a great deal of follow-up work on GANs ([[19]](#ref-19) collects hundreds of them); here we introduce the main families, organized by "what problem they solve".

### 5.1 Conditional GAN (cGAN)

The original GAN cannot control which class is generated. The conditional GAN [[11]](#ref-11) feeds a condition $$y$$ (a class, text, another image, ...) into both the generator and the discriminator:

$$
\min_G\max_D\ \mathbb{E}_{x, y}\big[\log D(x \mid y)\big] + \mathbb{E}_{z, y}\big[\log\big(1 - D(G(z \mid y) \mid y)\big)\big]
$$

What the discriminator must decide becomes "is $$x$$ real data that **satisfies the condition $$y$$**", so the generator must produce not only realistic images but images that **match $$y$$**. The simplest implementation concatenates the class embedding to the input:

```python
class CondGenerator(nn.Module):
    def __init__(self, z_dim=100, n_classes=10, emb=10):
        super().__init__()
        self.embed = nn.Embedding(n_classes, emb)                # class -> 10-dim vector
        self.net = nn.Sequential(
            nn.Linear(z_dim + emb, 256), nn.LeakyReLU(0.2),      # the input is [z, embed(y)]
            nn.Linear(256, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 784), nn.Tanh())

    def forward(self, z, y):                                     # z: [B, 100], y: [B] class
        return self.net(torch.cat([z, self.embed(y)], dim=1)).view(-1, 1, 28, 28)


class CondDiscriminator(nn.Module):
    def __init__(self, n_classes=10, emb=10):
        super().__init__()
        self.embed = nn.Embedding(n_classes, emb)
        self.net = nn.Sequential(
            nn.Linear(784 + emb, 512), nn.LeakyReLU(0.2),        # the input is [x, embed(y)]
            nn.Linear(512, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 1))  # logit: is x "real data that matches y"

    def forward(self, x, y):
        return self.net(torch.cat([x.flatten(1), self.embed(y)], dim=1))

# In training, real samples use their own label y; generated samples use a random label y_fake
# fed to both G and D:
# logit_fake = D(G(z, y_fake).detach(), y_fake)
```

A more common choice later is the projection discriminator: the final output of the discriminator is augmented by $$\langle \text{embed}(y), \phi(x) \rangle$$, where $$\phi(x)$$ is the feature of the discriminator's penultimate layer. The generator often uses conditional BatchNorm, so that the scale and shift of the BN are determined by $$y$$.

### 5.2 WGAN and WGAN-GP

**The problem.** [Section 3.8](#38-difficulties-in-training) said that when $$p_g$$ and $$p_{\text{data}}$$ do not overlap, the JS divergence is constantly $$\log 2$$ and gives no information about "how far apart they still are". Consider an example [[12]](#ref-12): in the two-dimensional plane, $$p_{\text{data}}$$ is the uniform distribution on the vertical line $$x = 0$$ and $$p_g$$ is the uniform distribution on the vertical line $$x = \theta$$. As long as $$\theta \ne 0$$ the two do not overlap at all, $$\mathrm{JS} = \log 2$$, the gradient with respect to $$\theta$$ is 0, and the generator does not know which way to move the line.

**The Wasserstein distance.** WGAN switches to the Wasserstein-1 distance (also called the Earth Mover's distance):

$$
W(p_{\text{data}}, p_g) = \inf_{\gamma \in \Pi(p_{\text{data}}, p_g)} \mathbb{E}_{(x, y) \sim \gamma}\big[\lVert x - y \rVert\big]
$$

$$\Pi$$ is the set of all joint distributions whose marginals are $$p_{\text{data}}$$ and $$p_g$$. Intuitively, think of $$p_g$$ as a pile of earth and $$p_{\text{data}}$$ as the pit to be filled; $$\gamma$$ is a transport plan, and $$W$$ is the "amount of earth × distance" moved by the cheapest plan. In the example above $$W = \lvert\theta\rvert$$, which changes continuously with $$\theta$$ and has a gradient everywhere.

**The dual form.** The definition above cannot be computed directly. By Kantorovich-Rubinstein duality:

$$
W(p_{\text{data}}, p_g) = \sup_{\lVert f \rVert_L \le 1}\ \mathbb{E}_{x \sim p_{\text{data}}}\big[f(x)\big] - \mathbb{E}_{x \sim p_g}\big[f(x)\big]
$$

where $$\lVert f \rVert_L \le 1$$ means that $$f$$ is a 1-Lipschitz function, that is, $$\lvert f(x_1) - f(x_2) \rvert \le \lVert x_1 - x_2 \rVert$$. Representing $$f$$ by a neural network $$D$$ gives the WGAN objective:

$$
\min_G\ \max_{D:\ 1\text{-Lipschitz}}\ \mathbb{E}_{x \sim p_{\text{data}}}\big[D(x)\big] - \mathbb{E}_{z \sim p_z}\big[D(G(z))\big]
$$

Here $$D$$ is no longer a classifier: its output has no sigmoid and no log, and is an arbitrary real-valued "score", so the paper renames it the critic. The better the critic is trained, the closer its value is to the true Wasserstein distance, so **the WGAN critic loss correlates with generation quality** and can be used to monitor training, which the original GAN cannot do.

**How to enforce the Lipschitz constraint.** The original WGAN uses weight clipping: after every update all the weights of the critic are clipped to $$[-c, c]$$ ($$c = 0.01$$). This is crude: if $$c$$ is too large training is slow, if too small the gradients vanish, and it also degrades the critic into an overly simple function.

WGAN-GP [[13]](#ref-13) uses a **gradient penalty** instead. It can be shown that the optimal critic has gradient norm exactly 1 between $$p_{\text{data}}$$ and $$p_g$$ (on the lines connecting points paired by the optimal transport plan). So at random interpolation points between real and generated samples, the deviation of the gradient norm from 1 is penalized:

$$
L_D = \underbrace{\mathbb{E}_{\tilde x \sim p_g}\big[D(\tilde x)\big] - \mathbb{E}_{x \sim p_{\text{data}}}\big[D(x)\big]}_{\text{original critic loss}} + \lambda\, \mathbb{E}_{\hat x}\Big[\big(\lVert \nabla_{\hat x} D(\hat x) \rVert_2 - 1\big)^2\Big], \qquad \hat x = \epsilon x + (1 - \epsilon)\tilde x,\ \ \epsilon \sim U[0, 1]
$$

The paper uses $$\lambda = 10$$. The generator's loss is $$L_G = -\mathbb{E}_z\big[D(G(z))\big]$$. The code (this is exactly what Experiment 2 of [Section 4.6](#46-experiments) uses):

```python
def wgan_gp_d_loss(D, x_real, x_fake, lam=10.0):
    # the critic wants high scores on real samples and low scores on generated ones
    loss = D(x_fake).mean() - D(x_real).mean()
    # one ε per sample, [B, 1, 1, 1]
    eps = torch.rand(x_real.shape[0], *([1] * (x_real.dim() - 1)))
    x_hat = (eps * x_real + (1 - eps) * x_fake).requires_grad_(True)  # interpolation points
    grad = torch.autograd.grad(D(x_hat).sum(), x_hat, create_graph=True)[0]   # ∇_x̂ D(x̂)
    gp = ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()          # (||∇||₂ - 1)²
    return loss + lam * gp

def wgan_g_loss(D, x_fake):
    return -D(x_fake).mean()

# Training: for every generator update, update the critic n_critic = 5 times
# The experiments here use Adam(lr=1e-4, betas=(0.5, 0.9));
# the paper's default is lr=1e-4, betas=(0.0, 0.9)
```

> **Pitfalls**
>
> 1. **`create_graph=True`.** The gradient penalty itself has to be differentiated with respect to the critic's parameters, a "gradient of a gradient", so the computation graph must be kept.
> 2. **Do not use BatchNorm in the critic.** The gradient penalty is applied to **each sample** separately, and BatchNorm makes one sample's output depend on the other samples in the same batch, breaking this premise. The paper suggests LayerNorm instead (see [the neural network basics post, Section 10.1](/deep-learning/en/nn-basics/#101-four-kinds-of-normalization)) or no normalization.
> 3. **No sigmoid at the end of the critic, and no log in the loss.**
> 4. **`x_fake` must be detached.** When training the critic, the generated samples come from `G(z).detach()`; the interpolation points `x_hat` themselves need gradients (`requires_grad_(True)`).
> 5. **Take Adam's $$\beta_1$$ between 0 and 0.5, and update the critic several more times.** Too much momentum easily causes oscillation in this kind of game.

### 5.3 Other losses and spectral normalization

Besides WGAN-GP, there are several other commonly used losses and regularizers [[14]](#ref-14):

| Method | Discriminator loss | Generator loss | Notes |
|---|---|---|---|
| Original GAN (non-saturating) | $$-\log\sigma(a_r) - \log(1 - \sigma(a_f))$$ | $$-\log\sigma(a_f)$$ | [Section 3.6](#36-the-generator-loss-why-switch-to-non-saturating) |
| LSGAN | $$(a_r - 1)^2 + a_f^2$$ | $$(a_f - 1)^2$$ | Squared error instead of cross-entropy; samples far from the decision boundary still get gradients |
| WGAN | $$a_f - a_r$$ + Lipschitz constraint | $$-a_f$$ | [Section 5.2](#52-wgan-and-wgan-gp) |
| Hinge | $$\max(0, 1 - a_r) + \max(0, 1 + a_f)$$ | $$-a_f$$ | Used by SN-GAN, BigGAN and VQGAN; the discriminator stops pushing on samples that are already well separated |

In the table $$a_r = a(x)$$ and $$a_f = a(G(z))$$ are the raw outputs (logits) of the discriminator, and every term is averaged over the batch.

**Spectral normalization** is another way to control the Lipschitz constant of the discriminator: divide the weights of every layer by their largest singular value (the spectral norm) $$\sigma_{\max}(W)$$, that is, $$\bar W = W / \sigma_{\max}(W)$$, which makes every layer 1-Lipschitz, so the Lipschitz constant of the whole network does not exceed 1 either (activation functions such as ReLU and LeakyReLU are themselves 1-Lipschitz). $$\sigma_{\max}(W)$$ is estimated with power iteration, one iteration per step, at very small cost. In PyTorch it takes one line:

```python
from torch.nn.utils import spectral_norm

D = nn.Sequential(
    spectral_norm(nn.Conv2d(1, 64, 4, 2, 1)), nn.LeakyReLU(0.2),
    spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2),
    nn.Flatten(), spectral_norm(nn.Linear(128 * 7 * 7, 1)))

def hinge_d_loss(logit_real, logit_fake):
    return F.relu(1 - logit_real).mean() + F.relu(1 + logit_fake).mean()

def hinge_g_loss(logit_fake):
    return -logit_fake.mean()
```

Spectral normalization + hinge loss needs no extra gradient-penalty computation and is faster than WGAN-GP; it is the default choice of many later large-scale GANs. The StyleGAN family often uses R1 regularization instead: penalizing the discriminator's gradient only on real samples, $$\frac{\gamma}{2}\mathbb{E}_{x\sim p_{\text{data}}}\lVert\nabla_x D(x)\rVert^2$$.

### 5.4 Image translation: Pix2Pix, PatchGAN and CycleGAN

**Pix2Pix** [[15]](#ref-15) is the application of the conditional GAN to "image-to-image" tasks: the input is an image $$y$$ (for example an edge map, a semantic segmentation map or a black-and-white photo) and the output is the corresponding image $$x$$ (a photo, a color photo). The generator is a U-Net (see [the neural network basics post, Section 11.2](/deep-learning/en/nn-basics/#112-u-net)), and the loss is the conditional GAN loss plus an L1 reconstruction:

$$
G^* = \arg\min_G\max_D\ \mathcal{L}_{\text{cGAN}}(G, D) + \lambda\,\mathbb{E}_{x, y}\big[\lVert x - G(y) \rVert_1\big], \qquad \lambda = 100
$$

The two terms have a clear division of labor: L1 takes care of low frequencies (whether the overall colors and structure are right), but L1 alone gives blurry results (it tends to output the median of all possible outcomes); the GAN loss takes care of high frequencies (whether textures and edges are sharp).

To let the discriminator focus on high-frequency details, Pix2Pix proposed the **PatchGAN** discriminator: a fully convolutional network that outputs not a scalar but an $$N \times N$$ grid, where every position judges whether the corresponding local patch of the input image (for example a $$70 \times 70$$ receptive field) is real or fake, and the loss is averaged over all positions. The discriminator thus has fewer parameters, can handle images of any size, and penalizes only local texture, leaving the global structure to L1. VQGAN ([Section 5.6](#56-vqgan)) and the VAE training of Stable Diffusion (see the overall flow in [the Stable Diffusion post](/deep-learning/en/stable-diffusion/)) both adopt the PatchGAN discriminator.

**CycleGAN** [[15]](#ref-15) handles the case without paired data (for example horse ↔ zebra, photo ↔ Monet painting). It trains two generators $$G: X \to Y$$, $$F: Y \to X$$ and two discriminators, plus a **cycle-consistency** constraint: translating there and back must recover the original,

$$
\mathcal{L}_{\text{cyc}} = \mathbb{E}_x\big[\lVert F(G(x)) - x \rVert_1\big] + \mathbb{E}_y\big[\lVert G(F(y)) - y \rVert_1\big]
$$

Without this term, the generator could fool the discriminator by producing any image that "looks like a zebra", unrelated to the input horse.

### 5.5 StyleGAN

StyleGAN [[16]](#ref-16) is a representative work for generating high-resolution images such as faces; its main changes are in the structure of the generator:

1. **Mapping network.** An 8-layer MLP maps $$z \in \mathcal{Z}$$ to an intermediate vector $$w \in \mathcal{W}$$. $$z$$ must follow a fixed Gaussian distribution, while the distribution of $$w$$ can have any shape, so it is easier to "disentangle", that is, different directions of $$w$$ correspond to different attributes;
2. **Style injection.** The generator starts from a **learned constant tensor** (not from $$z$$), and at every resolution modulates the features with a "style" obtained from $$w$$ through an affine transformation. The first version uses AdaIN: $$\operatorname{AdaIN}(h, w) = \gamma(w)\frac{h - \operatorname{mean}(h)}{\operatorname{std}(h)} + \beta(w)$$, that is, each channel is first normalized and then scaled and shifted by amounts determined by $$w$$; StyleGAN2 changes this to modulating the convolution weights directly;
3. **Noise inputs.** Every layer adds per-pixel random noise, which is responsible for random details such as strands of hair and pores;
4. **Style mixing and the truncation trick.** Using one $$w$$ for the low-resolution layers and another $$w$$ for the high-resolution layers lets one control pose and face shape separately from color and fine detail; at generation time $$w$$ is pulled toward the mean $$\bar w$$ ($$w' = \bar w + \psi(w - \bar w)$$, $$\psi < 1$$), trading diversity for quality.

It inherits the progressive training of ProGAN (layers are added step by step from $$4 \times 4$$ up to $$1024 \times 1024$$; StyleGAN2 removes progressive training).

### 5.6 VQGAN

VQGAN [[17]](#ref-17) applies a GAN to the training of [VQ-VAE](/deep-learning/en/generative-models-1-vae/), aiming at an image tokenizer with a **very high compression rate but still sharp reconstructions**. It has two stages:

**Stage 1: train a VQ-VAE with an adversarial loss.** The structure is the same as VQ-VAE (Encoder, codebook, Decoder), and two terms are added to the loss:

$$
\mathcal{L} = \underbrace{\lVert x - \hat x \rVert_1 + \mathcal{L}_{\text{LPIPS}}(x, \hat x)}_{\text{reconstruction + perceptual}} + \underbrace{\lVert \operatorname{sg}[z_e] - z_q \rVert^2 + \beta\lVert z_e - \operatorname{sg}[z_q] \rVert^2}_{\text{VQ (same as VQ-VAE)}} + \lambda\,\mathcal{L}_{\text{GAN}}(\hat x)
$$

- **Perceptual loss (LPIPS)**: compares $$x$$ and $$\hat x$$ in the feature space of a pretrained VGG network, which matches human perception better than pixel error;
- **Adversarial loss**: a PatchGAN discriminator ([Section 5.4](#54-image-translation-pix2pix-patchgan-and-cyclegan)) + hinge loss, forcing the Decoder to produce sharp textures instead of the blur caused by L1/L2;
- **Adaptive weight $$\lambda$$**: the gradient magnitudes of the adversarial loss and the reconstruction loss can differ a lot, so a fixed weight is hard to tune. VQGAN makes the two have comparable gradient magnitudes at the **last layer** $$G_L$$ of the Decoder:

$$
\lambda = \frac{\lVert \nabla_{G_L}\mathcal{L}_{\text{rec}} \rVert}{\lVert \nabla_{G_L}\mathcal{L}_{\text{GAN}} \rVert + \delta}, \qquad \delta = 10^{-4}
$$

- **Delayed start of the discriminator**: first train for some steps with only the reconstruction and VQ losses (`disc_start` in the official code), and add the adversarial loss once the reconstruction is roughly usable; otherwise the discriminator wins easily from the start and disturbs the Decoder's learning.

**Stage 2: the Transformer prior.** Unlike VQ-VAE, which uses PixelCNN, VQGAN trains a GPT-style Transformer on the token sequences (see [the Transformer post, Section 3.1](/deep-learning/en/transformer-study/#31-the-transformer-flow-chart)) for next-token prediction; for conditional generation (class, segmentation map, etc.) the condition tokens are placed at the front of the sequence. For high-resolution images, a sliding window is used to sample block by block.

Because the adversarial and perceptual losses guarantee the reconstruction quality, VQGAN can compress a $$256 \times 256$$ image into $$16 \times 16$$ tokens (16× downsampling on each side), far more aggressive than VQ-VAE, so the Transformer's sequence length stays acceptable. Its stage 1 was later adopted directly by [Latent Diffusion](/deep-learning/en/latent-diffusion/): both the VQ-regularized and the KL-regularized autoencoders of LDM are trained with this "reconstruction + LPIPS + PatchGAN" loss.

Below is a simplified stage-1 training step: on the `VQVAE` of [the VAE post, Section 7.3](/deep-learning/en/generative-models-1-vae/#73-implementation) we add a PatchGAN discriminator, the hinge loss and the adaptive weight (omitting LPIPS, which needs pretrained VGG weights):

```python
class PatchDiscriminator(nn.Module):
    """Outputs a grid of logits; each position judges one local patch (no final pooling)"""
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.LeakyReLU(0.2),  # 28 -> 14
            nn.Conv2d(ch, 2 * ch, 4, 2, 1,
                      bias=False), nn.BatchNorm2d(2 * ch), nn.LeakyReLU(0.2),
            nn.Conv2d(2 * ch, 1, 3, 1, 1))                         # [B, 1, 7, 7]

    def forward(self, x):
        return self.net(x)


def hinge_d_loss_vqgan(logits_real, logits_fake):
    # Multiplied by an extra 0.5 compared with hinge_d_loss in Section 5.3 (as in the official
    # code); it only rescales the loss and does not change the optimum
    return 0.5 * (F.relu(1 - logits_real).mean() + F.relu(1 + logits_fake).mean())


def adaptive_weight(rec_loss, g_loss, last_layer, delta=1e-4):
    """λ = ||∇_{G_L} L_rec|| / (||∇_{G_L} L_GAN|| + δ); G_L = last Decoder layer"""
    g_rec = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    g_gan = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    return (g_rec.norm() / (g_gan.norm() + delta)).clamp(0, 1e4).detach()


def train_step(model, disc, opt_ae, opt_d, x, use_gan, disc_weight=0.5):
    """x: [B, 1, 28, 28], in [0, 1]; use_gan becomes True only after disc_start steps"""
    # ---- autoencoder (acting as the generator)
    logits, vq_loss, _ = model(x)
    x_rec = torch.sigmoid(logits)
    rec_loss = (x_rec - x).abs().mean()                    # L1 (full VQGAN adds LPIPS)
    loss = rec_loss + vq_loss
    if use_gan:
        # hinge generator loss; the discriminator input is in [-1, 1]
        g_loss = -disc(x_rec * 2 - 1).mean()
        lam = adaptive_weight(rec_loss, g_loss, model.decoder[-1].weight)
        loss = loss + disc_weight * lam * g_loss
    opt_ae.zero_grad(); loss.backward(); opt_ae.step()

    # ---- discriminator
    if use_gan:
        d_loss = hinge_d_loss_vqgan(disc(x * 2 - 1), disc(x_rec.detach() * 2 - 1))
        opt_d.zero_grad(); d_loss.backward(); opt_d.step()
```

To verify that this code runs, starting from the model trained in the VAE post (which is equivalent to being past the `disc_start` stage), we ran 40 steps with batch size 64: the discriminator's hinge loss (`hinge_d_loss_vqgan`, whose initial value is $$0.5 \times (1 + 1) = 1$$) decreased slowly from 1.00, and the adaptive weight $$\lambda$$ varied between 0.15 and 0.44; that is, the gradient of the adversarial loss at the Decoder's last layer is several times larger than that of the reconstruction loss, and $$\lambda$$ automatically scales it down to a level comparable to the reconstruction loss. This is only a run check and not a full training; in the $$28 \times 28$$ setting with only 4× downsampling on each side, VQ-VAE's reconstructions are already fairly sharp, and the effect of the adversarial loss only becomes obvious with high compression rates and large images.

> **Pitfalls**
>
> 1. **The adaptive weight needs `detach()`.** $$\lambda$$ is only a scaling coefficient and should not be differentiated again; `retain_graph=True` is there because the same graph is still needed later for `loss.backward()`.
> 2. **`last_layer` is the weight tensor of the Decoder's output layer** (`decoder.conv_out.weight` in the official code), not the whole module. With an earlier layer the meaning of the gradient ratio changes.
> 3. **In discriminator training `x_rec` must be detached, and in the generator step it must not**, exactly as in [Section 4.4](#44-the-full-training-loop).
> 4. **Do not add the adversarial loss right from the start.** The official configs usually have `disc_start` at a few thousand to a few tens of thousands of steps.

## 6. GAN, VAE and diffusion models

| | VAE | GAN | Diffusion models |
|---|---|---|---|
| Training objective | Maximize the lower bound ELBO of the likelihood | Two-player game; ideally minimizes the JS divergence (or the Wasserstein distance) | MSE of noise prediction (also a simplification of the ELBO) |
| Training stability | Stable | Unstable, needs many tricks | Stable |
| Sample quality | Blurry | Sharp | Sharp |
| Diversity | Good | Prone to mode collapse | Good |
| Sampling speed | One forward pass | One forward pass | Many iterative steps (DDIM etc. can reduce the number of steps) |
| Can estimate likelihood | Yes (lower bound) | No | Yes (lower bound) |

Today diffusion models have taken over from GANs as the dominant approach to high-quality image generation, but adversarial losses are still everywhere: the VAE of [Stable Diffusion](/deep-learning/en/stable-diffusion/) and tokenizers such as VQGAN are trained with a PatchGAN discriminator to keep reconstructions sharp; few-step distillation of diffusion models (for example adversarial diffusion distillation) also uses a discriminator to improve the quality of one-step or few-step generation.

## 7. Summary

| Step | What it does | Formula / code |
|---|---|---|
| 1. Discriminator step | Label 1 for real samples, label 0 for generated samples; binary classification | Maximize $$\log D(x) + \log(1 - D(G(z)))$$; `BCEWithLogits`, `detach()` the generated samples |
| 2. Generator step | Make the discriminator label the generated samples as real | Minimize $$-\log D(G(z))$$ (non-saturating); label set to 1, no `detach` |
| 3. Alternate | The two steps take turns, each with its own `zero_grad` | One batch of real data and one batch of fresh noise per step |
| Theory | With an optimal discriminator the generator minimizes the JS divergence | $$D^* = \frac{p_{\text{data}}}{p_{\text{data}} + p_g}$$, optimum $$p_g = p_{\text{data}}$$ |
| Difficulties | Non-convergence (oscillation), mode collapse, vanishing gradients when distributions do not overlap, hard to evaluate | Architecture tricks, WGAN-GP, spectral normalization; evaluate with FID |
| Variants | Conditioning, distances, architecture, applications | cGAN, WGAN, StyleGAN, Pix2Pix / CycleGAN, VQGAN |

## 8. Self-check

1. Why is a GAN called an "implicit density" model? What is the essential difference between its training objective and the VAE's?
2. Derive the optimal discriminator $$D^*(x)$$. What is it when $$p_{\text{data}}(x) = 0.3$$ and $$p_g(x) = 0.1$$, as in [Section 3.3](#33-worked-example-the-optimal-discriminator)?
3. After substituting $$D^*$$ back into the value function, what does the generator minimize? What is the minimum, and when is it attained?
4. In the example of [Section 4.1](#41-minimal-version-checking-the-optimal-discriminator-and-the-js-divergence-numerically), at $$\mu = -2$$ the value function hardly changes with $$\mu$$. What problem does this show? How does WGAN solve it?
5. Why should the generator loss be changed from $$\log(1 - D(G(z)))$$ to $$-\log D(G(z))$$? Explain with the gradient with respect to the logit.
6. Why `detach()` the generated samples in the discriminator step? Why must you not in the generator step?
7. What is mode collapse? Which metric can reveal it?
8. If the discriminator's loss falls close to 0, does that mean training is going well?
9. Why must the WGAN critic be 1-Lipschitz? How does WGAN-GP achieve this?
10. What does VQGAN add on top of VQ-VAE? Why does an adversarial loss make reconstructions sharper?

<details markdown="1">
<summary>Answers</summary>

1. It does not write down $$p_g(x)$$ and only learns a mapping from noise to samples; the distribution of the samples is implicit. The VAE maximizes a lower bound of the likelihood; the GAN uses the discriminator's classification result as the training signal and, in theory (when the discriminator is optimal), minimizes the JS divergence, without involving a likelihood.
2. For each $$x$$, maximize $$p_{\text{data}}\log D + p_g\log(1 - D)$$; take the derivative with respect to $$D$$ and set it to 0 to get $$D^* = \frac{p_{\text{data}}}{p_{\text{data}} + p_g}$$. Substituting gives 0.75.
3. It minimizes $$-\log 4 + 2\,\mathrm{JS}(p_{\text{data}} \Vert p_g)$$; the minimum is $$-\log 4$$, attained if and only if $$p_g = p_{\text{data}}$$, at which point $$D^* \equiv 0.5$$.
4. When the two distributions barely overlap, the JS divergence is close to the constant $$\log 2$$ and its gradient with respect to the generator's parameters is close to 0, so the generator does not know which way to move. WGAN switches to the Wasserstein distance, which changes continuously as the distribution moves and has gradients even without overlap.
5. The gradient of the original form with respect to the logit is $$-D$$; early in training the generated samples are poor, $$D \approx 0$$, and the gradient is almost 0; the gradient of $$-\log D$$ is $$-(1 - D)$$, which grows as the samples get worse. The two have the same fixed point.
6. The discriminator step updates only the discriminator, and `detach()` cuts the gradient to avoid computing extra gradients for the generator (and updating the generator by accident). The gradient of the generator step must pass through the discriminator back to the generator, so it cannot be cut (the discriminator's parameters are not updated in this step).
7. The generator produces only a few kinds of samples, and when the discriminator notices it jumps to a few other kinds. FID gets worse, but more direct is recall (see [the evaluation metrics post, Section 6](/deep-learning/en/metrics/#6-precision-and-recall)): the samples all look real but the recall is very low.
8. Not necessarily. When the discriminator completely dominates, the generator's gradient may vanish and training stalls. The loss curves of a GAN usually oscillate and cannot be used to judge generation quality; look at the samples and metrics such as FID.
9. The dual form of the Wasserstein distance takes the supremum over 1-Lipschitz functions; without the constraint, the critic's output can be scaled up without bound. WGAN-GP penalizes $$(\lVert\nabla_x D\rVert - 1)^2$$ at interpolation points between real and generated samples.
10. It adds the perceptual loss (LPIPS), the adversarial loss of a PatchGAN discriminator and the adaptive weight, and uses a Transformer to learn the token prior. With only pixel-level L1 / L2 losses, the model averages over uncertain details and the result is blurry; the discriminator penalizes blurry textures that "look unreal", forcing the decoder to generate sharp details.

</details>

## 9. Key takeaways

- **What does the GAN optimize?** $$\min_G\max_D\ \mathbb{E}_x\log D(x) + \mathbb{E}_z\log(1 - D(G(z)))$$. The discriminator does binary classification (BCE), and the generator tries to make the discriminator err.
- **What is the optimal discriminator?** $$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$$, obtained by pointwise maximization of $$a\log y + b\log(1-y)$$.
- **Why can it learn the data distribution?** After substituting $$D^*$$, the generator's objective is $$-\log 4 + 2\,\mathrm{JS}(p_{\text{data}}\Vert p_g)$$, minimized if and only if $$p_g = p_{\text{data}}$$, at which point $$D^* = \frac12$$. But this requires the discriminator to be optimal at every step and the optimization to happen in distribution space, neither of which holds in real training.
- **Why does the generator use $$-\log D(G(z))$$?** The gradient of the original $$\log(1 - D(G(z)))$$ with respect to the logit is $$-D$$, which vanishes when the samples are poor ($$D \approx 0$$); after switching to $$-\log D$$ the gradient is $$-(1 - D)$$, and the worse the samples the stronger the signal. In code this is simply "set the label of the generated samples to 1".
- **What does WGAN solve?** When distributions do not overlap, the JS divergence is a constant with no gradient; the Wasserstein distance changes continuously as the distribution moves. The critic must be 1-Lipschitz, which is implemented with a gradient penalty (WGAN-GP) or spectral normalization.
- **How are VQGAN and GAN related?** VQGAN = VQ-VAE + perceptual loss + PatchGAN adversarial loss + adaptive weight, with a Transformer learning the token prior; the adversarial loss keeps reconstructions sharp at high compression rates.
- **Pitfalls:** `fake.detach()` in the discriminator step but not in the generator step; `zero_grad` before every step; normalize the data to $$[-1, 1]$$ to match Tanh; use logits + `BCEWithLogits`.
