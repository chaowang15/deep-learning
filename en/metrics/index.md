---
date: 2026-11-29 15:54:00 -0800
tags: [GAN, Diffusion, Evaluation]
keywords: >-
  evaluation of generative models, Inception Score, IS, Frechet Inception Distance, FID, Kernel Inception Distance, KID, MMD, maximum mean discrepancy, polynomial kernel, precision and recall, improved precision and recall, k-nearest neighbours, density and coverage, CLIP score, CLIPScore, Inception-v3, pool3 features, 2-Wasserstein distance, sample-size bias, FID-50k, clean-fid, mode collapse, memorization, truncation trick, classifier-free guidance, FVD, LPIPS, DINOv2, FashionMNIST, PyTorch.
summary: >-
  Generative models have no ground truth, so we can only compare two piles of samples: generated and real. This post covers IS, FID, KID, precision and recall, and CLIP score: what each measures, how to compute it, and when it misleads. FashionMNIST experiments with controlled fake generators show what each metric catches.
layout: note
lang: en
title: "Evaluating generative models: FID, IS, precision and recall"
description: "How generative models are evaluated: Inception Score, FID, KID, improved precision and recall, and CLIP score, with derivations, code, and pitfalls. Controlled fake generators on FashionMNIST (noise, blur, dropped classes, 50 distinct images) show what each metric catches and misses, and how FID depends on the number of samples."
---

<style>
.lm-fig{margin:1.4em 0}
.lm-fig svg{width:100%;height:auto;display:block;max-width:780px;margin:0 auto}
.lm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.lm-fig svg .sm{font-size:11px;fill:#667085}
.lm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Evaluating generative models: FID, IS, precision and recall

Earlier posts kept citing one number when comparing generative models: FID. [The GAN post](/deep-learning/en/generative-models-2-gan/) uses it to compare GAN variants, [the LDM post](/deep-learning/en/latent-diffusion/) uses it to pick the downsampling factor, [the DiT post](/deep-learning/en/dit/) uses it to draw scaling curves, and [the consistency models post](/deep-learning/consistency-models/) uses it to compare one-step generation quality. This post is about those metrics themselves: what they measure, where the formulas come from, how to code them, and when they give misleading conclusions.

| Metric | Compares | Better | In one sentence |
|---|---|---|---|
| IS (Inception Score) | Generated samples only | Higher | Each image has a clear class, and the classes are evenly spread overall |
| FID (Fréchet Inception Distance) | Generated vs. real | Lower | Fit a Gaussian to each pile of features, then compute the distance between the two Gaussians |
| KID (Kernel Inception Distance) | Generated vs. real | Lower (about 0 is best) | Compare the two piles of features with a kernel; the estimator is unbiased |
| Precision / recall | Generated vs. real | Both higher | Measure "does it look real" and "how much of the real data is covered" separately |
| CLIP score | Generated image vs. text | Higher | Similarity between the generated image and the prompt in CLIP space |

The experiments run on FashionMNIST. We do not train a generator. Instead we build several "fake generators" from real images: adding noise, blurring, generating only half of the classes, and repeatedly outputting 50 images. We know each defect in advance, so we can check whether each metric detects it. All experiments take about 1 minute on a CPU.

## References

The formulas and implementations in this post follow the original papers for each metric. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] IS**: Tim Salimans et al. *Improved Techniques for Training GANs*. NeurIPS 2016. [arXiv:1606.03498](https://arxiv.org/abs/1606.03498). Section 4 introduces the Inception Score.
- <a id="ref-2"></a>**[2] FID**: Martin Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS 2017. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500). Introduces FID and tests it with degradations such as noise and blur.
- <a id="ref-3"></a>**[3] KID**: Mikołaj Bińkowski et al. *Demystifying MMD GANs*. ICLR 2018. [arXiv:1801.01401](https://arxiv.org/abs/1801.01401). Introduces KID and points out that the FID estimator is biased.
- <a id="ref-4"></a>**[4] Precision and recall**: Mehdi S. M. Sajjadi et al. *Assessing Generative Models via Precision and Recall*. NeurIPS 2018. [arXiv:1806.00035](https://arxiv.org/abs/1806.00035). The first work to split the quality and diversity of a generative model into two numbers.
- <a id="ref-5"></a>**[5] Improved precision and recall**: Tuomas Kynkäänniemi et al. *Improved Precision and Recall Metric for Assessing Generative Models*. NeurIPS 2019. [arXiv:1904.06991](https://arxiv.org/abs/1904.06991). The k-nearest-neighbor version implemented in this post.
- <a id="ref-6"></a>**[6] Bias of FID**: Min Jin Chong, David Forsyth. *Effectively Unbiased FID and Inception Score and Where to Find Them*. CVPR 2020. [arXiv:1911.07023](https://arxiv.org/abs/1911.07023). FID varies roughly as $$1/N$$ with the sample size $$N$$.
- <a id="ref-7"></a>**[7] Effect of preprocessing (clean-fid)**: Gaurav Parmar et al. *On Aliased Resizing and Surprising Subtleties in GAN Evaluation*. CVPR 2022. [arXiv:2104.11222](https://arxiv.org/abs/2104.11222). The resizing method and JPEG compression can change FID noticeably.
- <a id="ref-8"></a>**[8] FID and ImageNet classes**: Tuomas Kynkäänniemi et al. *The Role of ImageNet Classes in Fréchet Inception Distance*. ICLR 2023. [arXiv:2203.06026](https://arxiv.org/abs/2203.06026). FID can be pushed down without any improvement in image quality.
- <a id="ref-9"></a>**[9] CLIP score**: Jack Hessel et al. *CLIPScore: A Reference-free Evaluation Metric for Image Captioning*. EMNLP 2021. [arXiv:2104.08718](https://arxiv.org/abs/2104.08718).
- <a id="ref-10"></a>**[10] Density and coverage**: Muhammad Ferjad Naeem et al. *Reliable Fidelity and Diversity Metrics for Generative Models*. ICML 2020. [arXiv:2002.09797](https://arxiv.org/abs/2002.09797). Fixes the sensitivity of precision and recall to outliers.
- <a id="ref-11"></a>**[11] Changing the feature extractor**: George Stein et al. *Exposing Flaws of Generative Model Evaluation Metrics and Their Unfair Treatment of Diffusion Models*. NeurIPS 2023. [arXiv:2306.04675](https://arxiv.org/abs/2306.04675). Compares metrics against human judgment and recommends DINOv2 features instead of Inception.

Suggested reading order: read [[2]](#ref-2) first for FID, then [[5]](#ref-5) for precision and recall; look at [[6]](#ref-6) and [[7]](#ref-7) when you need to compute and report FID yourself.

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | Why evaluating generative models is hard; quality and diversity; the three failures in Figure 1 |
| 2 | Notation | Formula symbols and code variables |
| 3 | Comparing in feature space | Why use Inception features instead of pixels |
| 4 | Inception Score | Definition, implementation, problems of looking only at generated samples |
| 5 | FID | Fréchet distance between two Gaussians; bias from sample size; preprocessing and other pitfalls |
| 6 | KID | Unbiased estimation with a kernel |
| 7 | Precision and recall | k-nearest-neighbor balls; separating quality from diversity; the trade-off between them |
| 8 | CLIP score | Image-text consistency in text-to-image generation |
| 9 | Experiments: FashionMNIST | Noise, blur, dropped classes, 50 images: how each metric reacts; the effect of sample size |
| 10 | When reporting metrics in practice | A checklist and other metrics |
| 11–13 | Summary, self-check, key takeaways | |

### Prerequisites

- **Expectation, covariance and the Gaussian distribution**: see [the math foundations post, Section 3](/deep-learning/en/math-foundation/#3-expectation-variance-and-covariance) and [Section 4](/deep-learning/en/math-foundation/#4-the-gaussian-distribution).
- **KL divergence**: see [the math foundations post, Section 6.2](/deep-learning/en/math-foundation/#62-kl-divergence).
- **Softmax and classifiers**: see [the neural network basics post, Section 3.1](/deep-learning/en/nn-basics/#31-logits-and-softmax).
- **Wasserstein distance**: the minimum cost of "moving" one distribution into another; see [the GAN post, Section 5.2](/deep-learning/en/generative-models-2-gan/#52-wgan-and-wgan-gp).
- **CLIP**: a dual encoder that maps images and text into the same vector space; see [the ViT and CLIP post, Section 4](/deep-learning/en/vit-clip/#4-clip).

## 1. Background

### 1.1 Why evaluating generative models is hard

A classifier has a ground truth: compute accuracy on a test set and you are done. A generative model does not. "Generate a picture of a shoe" has countless correct answers, and we cannot compare a generated image pixel by pixel with some particular real image. All we can compare is **two piles of samples**: the pile the model generates and the pile of real data. A good generative model must satisfy two requirements at once:

- **Quality (fidelity)**: every generated image looks real;
- **Diversity**: taken together, the generated images cover the variety of the real data instead of producing only a few kinds.

Another route is to compute the likelihood the model assigns to a test set (see [the math foundations post, Section 7](/deep-learning/en/math-foundation/#7-maximum-likelihood-estimation)); the ELBO of a VAE (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)) is compared this way. But a GAN has no likelihood. A diffusion model's likelihood can be computed (see [the score SDE post](/deep-learning/en/score-sde/)), yet a high likelihood does not mean good-looking samples: the likelihood is dominated by pixel-level details the human eye does not care about. So in practice we compare samples directly.

<figure class="lm-fig">
<svg viewBox="0 0 780 235" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="102" y="18" text-anchor="middle" font-weight="600">① Close to real</text>
  <circle cx="87.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="69.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="60.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="42.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="55.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="67.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="61.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="53.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="70.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="150.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="140.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="146.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="138.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="161.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="137.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="130.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="149.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="141.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="73.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="94.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="108.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="100.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="105.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="120.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="107.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="102.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="111.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="62.6" cy="79.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="67.5" cy="60.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="72.6" cy="93.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="47.0" cy="88.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="54.4" cy="96.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="42.6" cy="77.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="72.8" cy="100.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="41.3" cy="82.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="68.6" cy="81.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="157.5" cy="69.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="143.9" cy="71.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="155.5" cy="82.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="135.9" cy="64.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="158.5" cy="91.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="148.3" cy="95.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="143.8" cy="76.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="131.2" cy="74.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="155.1" cy="66.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="98.4" cy="149.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="107.5" cy="159.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="91.3" cy="134.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="105.0" cy="166.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="113.3" cy="155.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="101.5" cy="156.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="102.3" cy="162.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="96.3" cy="154.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="103.8" cy="159.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="102" y="225" text-anchor="middle" class="sm">P high, R high</text>
  <rect x="203" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="296" y="18" text-anchor="middle" font-weight="600">② Poor quality: off the data</text>
  <circle cx="280.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="262.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="253.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="235.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="248.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="260.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="254.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="246.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="263.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="343.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="333.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="339.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="331.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="354.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="330.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="323.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="342.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="334.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="266.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="287.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="301.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="293.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="298.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="313.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="300.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="295.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="304.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="256.5" cy="137.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="291.2" cy="148.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="238.8" cy="97.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="254.7" cy="129.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="296.8" cy="77.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="289.1" cy="71.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="254.8" cy="115.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="266.2" cy="142.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="367.9" cy="141.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="351.7" cy="81.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="352.4" cy="90.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="315.6" cy="83.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="349.1" cy="132.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="312.4" cy="105.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="321.6" cy="50.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="304.3" cy="57.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="363.9" cy="107.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="296.2" cy="156.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="325.8" cy="165.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="312.4" cy="145.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="259.8" cy="174.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="253.9" cy="153.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="292.6" cy="183.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="287.6" cy="126.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="298.3" cy="134.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="302.7" cy="149.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="296" y="225" text-anchor="middle" class="sm">P low, R low too</text>
  <rect x="396" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="488" y="18" text-anchor="middle" font-weight="600">③ Low diversity: clumped</text>
  <circle cx="473.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="455.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="446.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="428.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="441.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="453.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="447.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="439.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="456.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="536.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="526.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="532.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="524.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="547.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="523.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="516.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="535.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="527.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="459.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="480.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="494.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="486.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="491.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="506.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="493.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="488.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="497.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="450.7" cy="87.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="448.9" cy="87.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="445.7" cy="87.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="448.0" cy="90.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="454.2" cy="83.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="451.4" cy="87.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="448.4" cy="89.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="449.8" cy="83.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="450.3" cy="87.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="526.3" cy="79.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="527.5" cy="84.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="523.1" cy="81.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="525.8" cy="81.6" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="530.4" cy="83.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="523.5" cy="81.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="525.9" cy="88.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="525.6" cy="83.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="527.3" cy="82.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="496.7" cy="151.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="492.9" cy="153.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="492.6" cy="150.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="495.4" cy="152.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="491.1" cy="150.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="489.2" cy="154.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="493.5" cy="154.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="494.0" cy="154.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="491.1" cy="155.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="488" y="225" text-anchor="middle" class="sm">P high, R low</text>
  <rect x="589" y="28" width="185" height="175" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="682" y="18" text-anchor="middle" font-weight="600">④ Missing a cluster</text>
  <circle cx="666.5" cy="59.9" r="3.2" fill="#98a2b3"/>
  <circle cx="648.6" cy="81.8" r="3.2" fill="#98a2b3"/>
  <circle cx="639.0" cy="85.6" r="3.2" fill="#98a2b3"/>
  <circle cx="621.8" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="634.5" cy="124.6" r="3.2" fill="#98a2b3"/>
  <circle cx="646.5" cy="84.1" r="3.2" fill="#98a2b3"/>
  <circle cx="640.9" cy="80.7" r="3.2" fill="#98a2b3"/>
  <circle cx="632.4" cy="83.7" r="3.2" fill="#98a2b3"/>
  <circle cx="649.3" cy="85.4" r="3.2" fill="#98a2b3"/>
  <circle cx="729.5" cy="80.8" r="3.2" fill="#98a2b3"/>
  <circle cx="719.3" cy="100.0" r="3.2" fill="#98a2b3"/>
  <circle cx="725.0" cy="77.4" r="3.2" fill="#98a2b3"/>
  <circle cx="717.0" cy="88.9" r="3.2" fill="#98a2b3"/>
  <circle cx="740.3" cy="80.0" r="3.2" fill="#98a2b3"/>
  <circle cx="716.3" cy="94.0" r="3.2" fill="#98a2b3"/>
  <circle cx="709.2" cy="79.8" r="3.2" fill="#98a2b3"/>
  <circle cx="728.7" cy="89.4" r="3.2" fill="#98a2b3"/>
  <circle cx="720.0" cy="90.4" r="3.2" fill="#98a2b3"/>
  <circle cx="652.9" cy="164.2" r="3.2" fill="#98a2b3"/>
  <circle cx="673.4" cy="134.6" r="3.2" fill="#98a2b3"/>
  <circle cx="687.0" cy="160.7" r="3.2" fill="#98a2b3"/>
  <circle cx="679.1" cy="141.2" r="3.2" fill="#98a2b3"/>
  <circle cx="684.3" cy="152.4" r="3.2" fill="#98a2b3"/>
  <circle cx="699.5" cy="161.2" r="3.2" fill="#98a2b3"/>
  <circle cx="686.1" cy="165.2" r="3.2" fill="#98a2b3"/>
  <circle cx="681.7" cy="142.8" r="3.2" fill="#98a2b3"/>
  <circle cx="690.4" cy="159.4" r="3.2" fill="#98a2b3"/>
  <circle cx="650.5" cy="86.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="652.0" cy="102.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="646.6" cy="84.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="651.9" cy="108.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="641.7" cy="87.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="642.5" cy="101.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="623.8" cy="92.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="657.1" cy="79.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="660.4" cy="93.9" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="638.0" cy="90.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="627.1" cy="81.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="664.1" cy="78.2" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="664.3" cy="87.1" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="654.9" cy="88.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="694.3" cy="76.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="721.1" cy="70.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="704.2" cy="87.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="711.9" cy="64.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="711.5" cy="92.5" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="713.8" cy="93.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="735.8" cy="83.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="706.6" cy="68.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="718.7" cy="92.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="722.0" cy="89.0" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="714.1" cy="86.3" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="713.8" cy="79.4" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="704.8" cy="65.7" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <circle cx="713.7" cy="70.8" r="3.2" fill="none" stroke="#b5651d" stroke-width="1.5"/>
  <text x="682" y="225" text-anchor="middle" class="sm">P high, R about 2/3</text>
</svg>
<figcaption>Figure 1: Gray dots are real data and orange circles are generated samples. In ②, no sample looks real; in ③, the samples all look real but cluster in a few places; in ④, the samples all look real but one cluster is missing. A single number (such as FID) can only say "how far off" the generator is, while precision P and recall R say where it goes wrong.</figcaption>
</figure>

Figure 1 shows three typical failures. Precision and recall in Section 7 are designed to tell them apart: low precision means the samples do not look real (②), and low recall means the diversity is insufficient or modes are missing (③, ④). The mode collapse of a GAN (see [the GAN post, Section 3.8](/deep-learning/en/generative-models-2-gan/#38-difficulties-in-training)) belongs to the ③, ④ type.

### 1.2 What you should know after this chapter

After this chapter you should know that evaluating a generative model can only compare "a pile of generated samples" with "a pile of real samples"; that a good model needs both quality and diversity; and that a single number such as FID cannot say where the difference lies, while precision and recall can. The later sections unfold this: [Section 3](#3-comparing-in-feature-space) explains why we compare in feature space, [Section 4](#4-inception-score) to [Section 6](#6-kid) cover IS, FID and KID, [Section 7](#7-precision-and-recall) covers precision and recall, [Section 8](#8-conditional-generation-clip-score) covers the CLIP score for text-to-image models, and [Section 9](#9-experiments-fashionmnist) tests the metrics on controlled fake generators on FashionMNIST.

## 2. Notation

| Symbol | Meaning | Code variable | Shape (experiments in this post) |
|---|---|---|---|
| $$\phi(\cdot)$$ | Feature extractor (the pool3 layer of Inception-v3; a small CNN in our experiments) | `net.features` | image → $$d$$ dims |
| $$d$$ | Feature dimension | `feats.shape[1]` | 2048 (Inception), 128 (this post) |
| $$\{x_i\}_{i=1}^{N}$$ | Features of generated samples | `fake`, `feats_a` | `[N, d]` |
| $$\{y_j\}_{j=1}^{M}$$ | Features of real samples | `real`, `feats_b` | `[M, d]` |
| $$p(y\mid x)$$ | Classifier's class probabilities for one image | `probs` | `[N, C]` |
| $$\mu_g, \Sigma_g$$ / $$\mu_r, \Sigma_r$$ | Mean and covariance of generated / real features | `mu1, s1` / `mu2, s2` | `[d]`, `[d, d]` |
| $$k(x, y)$$ | Kernel function of KID | `(x @ y.T / d + 1) ** 3` | |
| $$\text{NN}_k(x)$$ | The $$k$$-th nearest point to $$x$$ in the same pile | `_knn_radius` | |

## 3. Comparing in feature space

Comparing two piles of images directly in pixels works badly: shift an image by one pixel and the pixel distance becomes large, although to a person nothing has changed. So all these metrics first feed the images into a pretrained classification network and compare its intermediate features. Almost every paper uses **Inception-v3** trained on ImageNet:

- IS uses its final softmax output $$p(y\mid x)$$ (1000 classes);
- FID, KID, and precision and recall use the 2048-dimensional features of its last pooling layer (pool3).

These features are sensitive to semantics (what object, what texture) and insensitive to small pixel-level changes, which is closer to human perception. The price is that **the quality of the metric depends entirely on this network**. It cannot distinguish what it has never seen (such as fine facial details or medical images), and it overweights what it cares about (the ImageNet classes) [[8]](#ref-8). In recent years some work has switched to the features of the self-supervised model DINOv2 [[11]](#ref-11).

> **Pitfall**: the "Inception-v3" weights differ between implementations. The original FID used the TensorFlow weights, and `pytorch-fid` ported them to PyTorch; an FID computed with the Inception-v3 that ships with torchvision cannot be compared with the numbers in papers.

For the experiments here we cannot download the Inception weights, and FashionMNIST consists of 28×28 grayscale images, which do not suit an ImageNet network. So we train a small CNN classifier on FashionMNIST (two convolutional layers plus a 128-dimensional fully connected layer, 88.9% test accuracy), use its 128-dimensional features in place of pool3, and use its 10-class softmax in place of the 1000 classes of IS. The formulas are exactly the same as in the papers; only the numbers cannot be compared with FIDs in papers. The "feature FD" in [the score SDE post](/deep-learning/en/score-sde/) and [the DiT post](/deep-learning/en/dit/) is computed the same way, but its features come from a different, separately trained small classifier (89.3% test accuracy). The feature spaces differ, so the feature FD in those two posts cannot be compared with the FID here either.

## 4. Inception Score

### 4.1 Definition

IS [[1]](#ref-1) looks only at generated samples, not at real data. The idea is that good generated samples should satisfy two conditions:

1. **Each image has a clear class**: the classifier's prediction $$p(y\mid x)$$ for a single image is sharp (low entropy);
2. **The classes are diverse overall**: the average prediction over all images $$p(y) = \mathbb{E}_x[p(y\mid x)]$$ is flat (high entropy).

The gap between the two is measured with the KL divergence, and then exponentiated:

<span id="eq-1"></span>

$$
\text{IS} = \exp\Big(\mathbb{E}_x\, \mathrm{KL}\big(p(y\mid x)\,\Vert\, p(y)\big)\Big)
\tag{1}
$$

The expected KL equals $$H(y) - \mathbb{E}_x H(y\mid x)$$ (the entropy of the class minus the conditional entropy, that is, the mutual information between image and class). So IS is largest when "$$p(y)$$ is uniform and every $$p(y\mid x)$$ is one-hot", where it equals the number of classes $$C$$. The examples in the background section are exactly these three cases.

### 4.2 Implementation

```python
def inception_score(probs, splits=10, eps=1e-12):
    """probs: (N, C) softmax outputs. Averaged over `splits` chunks, as in the paper."""
    scores = []
    for p in np.array_split(probs, splits):
        # marginal distribution p(y)
        py = p.mean(0, keepdims=True)
        # per-image KL(p(y|x) || p(y))
        kl = (p * (np.log(p + eps) - np.log(py + eps))).sum(1)
        scores.append(np.exp(kl.mean()))
    return float(np.mean(scores)), float(np.std(scores))
```

The original paper splits 50,000 samples into 10 parts, computes one IS for each, and reports the mean and standard deviation.

### 4.3 Limitations

- **It ignores the real data.** A set of images with clear classes that look nothing like the training set can still get a high IS.
- **It cannot see diversity within a class.** As long as each class has about the same number of images and each image has a clear class, generating just one image per class (repeated 5000 times) still gives an IS close to the maximum. The "50 distinct images" in Section 9 is this case.
- **It is meaningful only for data with classes**, and it depends on the classifier's definition of the classes: on single-class data such as faces or bedrooms, IS carries almost no information.

So IS today is mostly an extra metric for ImageNet class-conditional generation; the main metric is FID.

## 5. FID

### 5.1 Definition

FID [[2]](#ref-2) compares generated samples with real samples: fit a Gaussian to each pile of features, $$\mathcal N(\mu_g, \Sigma_g)$$ and $$\mathcal N(\mu_r, \Sigma_r)$$, and compute the squared Fréchet distance between the two Gaussians:

<span id="eq-2"></span>

$$
\text{FID} = \lVert \mu_g - \mu_r \rVert^2 + \operatorname{Tr}\Big(\Sigma_g + \Sigma_r - 2\,(\Sigma_g \Sigma_r)^{1/2}\Big)
\tag{2}
$$

The Fréchet distance between two Gaussians is their 2-Wasserstein distance, and FID is its square: the minimum mean squared cost of "moving" one Gaussian into the other. The first term is the difference of the means (how far the whole distribution is shifted), and the second compares the covariances (whether the directions and magnitudes of variation are right). In one dimension the second term is $$\sigma_g^2 + \sigma_r^2 - 2\sigma_g\sigma_r = (\sigma_g - \sigma_r)^2$$, which is the formula in the background section. When the two distributions are identical, FID = 0.

FID is affected by both quality and diversity: if sample quality is poor, both the mean and the covariance drift; if diversity is insufficient, $$\Sigma_g$$ becomes "small". The price is that it gives a single number and cannot tell which problem occurred.

### 5.2 Implementation

```python
from scipy import linalg

def gaussian_stats(feats):
    feats = np.asarray(feats, dtype=np.float64)
    return feats.mean(0), np.cov(feats, rowvar=False)

def frechet_distance(mu1, s1, mu2, s2):
    # matrix square root (Σ1 Σ2)^{1/2}
    covmean = linalg.sqrtm(s1 @ s2)
    # product close to singular: add a small value to the diagonal and retry
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    # tiny imaginary part from numerical error
    covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))

def fid(feats_a, feats_b):
    return frechet_distance(*gaussian_stats(feats_a), *gaussian_stats(feats_b))
```

| [Eq. (2)](#eq-2) | Code |
|---|---|
| $$\mu, \Sigma$$ | `gaussian_stats`: `mean(0)`, `np.cov(..., rowvar=False)` |
| $$(\Sigma_g \Sigma_r)^{1/2}$$ | `linalg.sqrtm(s1 @ s2)` |
| $$\lVert \mu_g - \mu_r \rVert^2$$ | `diff @ diff` |
| $$\operatorname{Tr}(\cdot)$$ | `np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean)` |

> **Pitfalls**:
> - $$\Sigma_g\Sigma_r$$ is generally not symmetric, so the result of `sqrtm` may have a tiny imaginary part; just take `.real`. A large imaginary part means the covariance estimate has a problem (for example, fewer samples than feature dimensions, which makes the covariance matrix singular).
> - Compute in float64. With 2048-dimensional covariances, float32 errors visibly affect the result.
> - Compute the real data's $$\mu_r, \Sigma_r$$ only once, then save and reuse them.

### 5.3 Bias from the sample size

The $$\mu$$ and $$\Sigma$$ in [Eq. (2)](#eq-2) are estimated from finite samples. Even if the generated and real samples come from the same distribution, FID is greater than 0 for a finite sample size $$N$$, and the smaller $$N$$ is, the larger it gets [[3]](#ref-3): the covariance estimation error makes the matrix square root term systematically too small. Chong and Forsyth [[6]](#ref-6) found that FID is roughly a linear function of $$1/N$$:

$$
\text{FID}_N \approx \text{FID}_\infty + \frac{c}{N}
$$

Here $$c$$ depends on the generator. The statistics of the reference set are also estimated from finite samples. For a fixed reference set size $$M$$, its estimation error leaves FID a floor that does not shrink with $$N$$ (also varying roughly as $$1/M$$), so $$\text{FID}_\infty$$ should be read as the value "as $$N \to \infty$$ with the reference set fixed". The consequence: **FIDs computed with different $$N$$ cannot be compared**, and even at the same $$N$$ the ranking of two models with different $$c$$ can change with $$N$$. That is why papers agree on 50,000 generated samples (written FID-50k), with the reference statistics computed on the whole training set. In the experiment of Section 9.3, at $$N = 250$$ the FID of the "perfect generator" is worse than that of the generator with "slight noise" at $$N = 5000$$.

### 5.4 Other pitfalls

- **Preprocessing.** The method used to resize images to 299×299 (bilinear, bicubic, whether anti-aliased) and whether the images were first saved as JPEG can each change FID by several points [[7]](#ref-7). Generated and real images must go through exactly the same pipeline; the clean-fid library exists to standardize this.
- **Reference set.** Whether you use the training set or the test set, and how many images, must match the paper you compare with. FIDs on different datasets or resolutions cannot be compared.
- **Only the first two moments are used.** Two distributions with identical means and covariances but completely different shapes have an FID of 0.
- **It can be gamed.** FID is especially sensitive to Inception's ImageNet classes: making the "ImageNet class distribution" of the generated images closer to that of the real data lowers FID although the images themselves do not get better [[8]](#ref-8). Using FID to select hyperparameters is fine, but do not optimize it directly.
- **It cannot detect memorization.** Directly outputting training images gives an FID of almost 0 (the first row in Section 9). To check whether the training set is memorized, look separately for the nearest neighbor of each generated image in the training set.

### 5.5 Working it out by hand: FID in one dimension

FID treats each pile of samples as a Gaussian distribution and computes the distance between the two Gaussians. In one dimension the formula is simple. Let the real data be $$\mathcal N(\mu_1, \sigma_1^2)$$ and the generated data $$\mathcal N(\mu_2, \sigma_2^2)$$. Then

$$
\text{FID} = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2
$$

For example, with real data $$\mathcal N(0, 1)$$ and generated data $$\mathcal N(0.5, 0.8^2)$$, the mean difference contributes $$0.5^2 = 0.25$$ and the standard deviation difference contributes $$(1 - 0.8)^2 = 0.04$$, so FID = 0.29. The mean difference means "the generated data is shifted as a whole", and the standard deviation difference means "the spread is wrong" ($$\sigma_2 < \sigma_1$$ means not enough diversity). In high dimensions the mean becomes a vector and the standard deviation becomes a covariance matrix; see [Section 5.1](#51-definition).

### 5.6 A minimal runnable example

Below we verify the 1D FID with NumPy and compute IS on three classes ([Section 4](#4-inception-score)):

```python
import numpy as np

rng = np.random.default_rng(0)
real = rng.normal(0.0, 1.0, 100_000)
fake = rng.normal(0.5, 0.8, 100_000)
fid_1d = (real.mean() - fake.mean()) ** 2 + (real.std() - fake.std()) ** 2
print(round(fid_1d, 3))                                     # 0.291, theory: 0.29

def inception_score(p):  # p: (N, C), classifier softmax output for each image
    py = p.mean(0)       # marginal distribution p(y)
    kl = (p * (np.log(p + 1e-12) - np.log(py + 1e-12))).sum(1)
    return np.exp(kl.mean())

eye = np.eye(3)
# 3.0: every image is confident, all three classes equally common
print(round(inception_score(eye[[0, 1, 2] * 100]), 3))
# 1.0: every image is confident, but all are the same class
print(round(inception_score(eye[[0] * 300]), 3))
# 1.0: no image is confident
print(round(inception_score(np.full((300, 3), 1 / 3)), 3))
```

The maximum of IS is the number of classes (3 here). It is reached only when "each image has a clear class" and "all classes are equally common" both hold.

## 6. KID

KID [[3]](#ref-3) does not fit Gaussians. It compares the two piles of features with the maximum mean discrepancy (MMD): choose a kernel function $$k$$ and compare "the average similarity of two points within the same pile" with "the average similarity of two points across the two piles". KID uses a cubic polynomial kernel:

$$
k(x, y) = \Big(\frac{x^\top y}{d} + 1\Big)^3
$$

The unbiased estimate of MMD² (with $$N$$ generated features $$x_i$$ and $$M$$ real features $$y_j$$):

<span id="eq-3"></span>

$$
\widehat{\text{MMD}}^2 = \frac{1}{N(N-1)}\sum_{i\ne i'} k(x_i, x_{i'}) + \frac{1}{M(M-1)}\sum_{j\ne j'} k(y_j, y_{j'}) - \frac{2}{NM}\sum_{i,j} k(x_i, y_j)
\tag{3}
$$

The first two terms drop the diagonal $$i = i'$$ (the similarity of a point with itself), so the expectation of the estimator equals the true MMD² exactly: it is **unbiased**. When the two distributions are the same, its expectation is 0, and a single estimate can be negative.

```python
def kid(feats_a, feats_b, subsets=50, subset_size=1000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(feats_a, np.float64), np.asarray(feats_b, np.float64)
    d = a.shape[1]
    m = min(subset_size, len(a), len(b))
    vals = []
    # average over several random subsets
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        # drop the diagonal: unbiased
        mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
               + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
               - 2 * kxy.mean())
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))
```

Compared with FID, the advantage of KID is that it is unbiased, so it can compare models even with few samples (say, a small dataset of a few thousand images). The drawback is higher variance, so you must average over several subsets and report the standard deviation. KID values are usually very small, and papers often report them multiplied by $$10^3$$; the table in Section 9 gives the raw values, not multiplied by $$10^3$$.

## 7. Precision and recall

### 7.1 Definition

FID mixes quality and diversity into one number. Precision and recall [[4]](#ref-4)[[5]](#ref-5) borrow the terms from classification and separate them:

- **Precision**: the fraction of generated samples that fall on the "real data manifold". It measures quality: does what we generate look real.
- **Recall**: the fraction of real samples that fall on the "generated data manifold". It measures diversity: how much of the real data is covered.

The key question is how to estimate the "manifold" of a pile of samples. The improved version [[5]](#ref-5) uses k nearest neighbors: draw a ball around each sample, with radius equal to the distance to its $$k$$-th nearest neighbor in the same pile; the union of all balls is the region occupied by that pile ($$k = 3$$):

<span id="eq-4"></span>

$$
\text{precision} = \frac{1}{N}\sum_{i} \mathbb 1\Big[\exists\, j:\ \lVert x_i - y_j\rVert \le \lVert y_j - \text{NN}_k(y_j)\rVert\Big]
\tag{4}
$$

Recall swaps the roles of the two piles.

<figure class="lm-fig">
<svg viewBox="0 0 780 250" xmlns="http://www.w3.org/2000/svg">
  <rect x="15" y="30" width="360" height="185" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="195" y="20" text-anchor="middle" font-weight="600">Precision: generated samples in real balls?</text>
  <clipPath id="cp0"><rect x="15" y="30" width="360" height="185" rx="8"/></clipPath>
  <g clip-path="url(#cp0)">
  <circle cx="105.0" cy="115.0" r="30.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="135.0" cy="110.0" r="30.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="120.0" cy="145.0" r="20.6" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="150.0" cy="140.0" r="30.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="100.0" cy="150.0" r="35.4" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="130.0" cy="128.0" r="19.7" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="240.0" cy="115.0" r="26.2" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="270.0" cy="120.0" r="26.9" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="250.0" cy="150.0" r="20.6" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="280.0" cy="145.0" r="26.9" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="260.0" cy="132.0" r="20.6" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  <circle cx="235.0" cy="140.0" r="25.5" fill="#98a2b3" fill-opacity="0.12" stroke="#98a2b3" stroke-opacity="0.6"/>
  </g>
  <circle cx="105.0" cy="115.0" r="3" fill="#98a2b3"/>
  <circle cx="135.0" cy="110.0" r="3" fill="#98a2b3"/>
  <circle cx="120.0" cy="145.0" r="3" fill="#98a2b3"/>
  <circle cx="150.0" cy="140.0" r="3" fill="#98a2b3"/>
  <circle cx="100.0" cy="150.0" r="3" fill="#98a2b3"/>
  <circle cx="130.0" cy="128.0" r="3" fill="#98a2b3"/>
  <circle cx="240.0" cy="115.0" r="3" fill="#98a2b3"/>
  <circle cx="270.0" cy="120.0" r="3" fill="#98a2b3"/>
  <circle cx="250.0" cy="150.0" r="3" fill="#98a2b3"/>
  <circle cx="280.0" cy="145.0" r="3" fill="#98a2b3"/>
  <circle cx="260.0" cy="132.0" r="3" fill="#98a2b3"/>
  <circle cx="235.0" cy="140.0" r="3" fill="#98a2b3"/>
  <rect x="111.5" y="119.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="138.5" y="116.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="121.5" y="136.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="143.5" y="148.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="106.5" y="131.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="129.5" y="98.5" width="7" height="7" fill="#b5651d" stroke="#b5651d" stroke-width="1.5"/>
  <rect x="183.5" y="78.5" width="7" height="7" fill="white" stroke="#b5651d" stroke-width="1.5"/>
  <text x="195" y="236" text-anchor="middle" class="sm">Filled square = inside some ball: 6 / 7</text>
  <rect x="405" y="30" width="360" height="185" rx="8" fill="#fcfcfd" stroke="#d0d5dd"/>
  <text x="585" y="20" text-anchor="middle" font-weight="600">Recall: real samples in generated balls?</text>
  <clipPath id="cp1"><rect x="405" y="30" width="360" height="185" rx="8"/></clipPath>
  <g clip-path="url(#cp1)">
  <circle cx="505.0" cy="123.0" r="19.7" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="532.0" cy="120.0" r="26.2" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="515.0" cy="140.0" r="19.7" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="537.0" cy="152.0" r="32.4" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="500.0" cy="135.0" r="15.8" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="523.0" cy="102.0" r="27.7" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  <circle cx="577.0" cy="82.0" r="58.9" fill="#b5651d" fill-opacity="0.12" stroke="#b5651d" stroke-opacity="0.6"/>
  </g>
  <circle cx="505.0" cy="123.0" r="3" fill="#b5651d"/>
  <circle cx="532.0" cy="120.0" r="3" fill="#b5651d"/>
  <circle cx="515.0" cy="140.0" r="3" fill="#b5651d"/>
  <circle cx="537.0" cy="152.0" r="3" fill="#b5651d"/>
  <circle cx="500.0" cy="135.0" r="3" fill="#b5651d"/>
  <circle cx="523.0" cy="102.0" r="3" fill="#b5651d"/>
  <circle cx="577.0" cy="82.0" r="3" fill="#b5651d"/>
  <rect x="491.5" y="111.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="521.5" y="106.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="506.5" y="141.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="536.5" y="136.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="486.5" y="146.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="516.5" y="124.5" width="7" height="7" fill="#98a2b3" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="626.5" y="111.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="656.5" y="116.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="636.5" y="146.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="666.5" y="141.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="646.5" y="128.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <rect x="621.5" y="136.5" width="7" height="7" fill="white" stroke="#98a2b3" stroke-width="1.5"/>
  <text x="585" y="236" text-anchor="middle" class="sm">Filled square = inside some ball: 5 / 12</text>
</svg>
<figcaption>Figure 2: The two directions for k = 2. Left: draw balls around the real samples (gray); 6 of the 7 generated samples (squares) fall inside the balls, so precision is 6/7. Right: draw balls around the generated samples (orange); 5 of the 12 real samples fall inside the balls, so recall is 5/12: the cluster of real data on the right is not covered. The outlying generated sample at the top of the right panel has a very large ball, which is the weakness of the k-nearest-neighbor estimate.</figcaption>
</figure>

### 7.2 Implementation

```python
def _knn_radius(x, k):
    # pairwise distances within one pile
    d = torch.cdist(x, x)
    # k + 1: the smallest one is the distance to itself, 0
    return d.kthvalue(k + 1, dim=1).values

def precision_recall(real, fake, k=3):
    real = torch.as_tensor(np.asarray(real), dtype=torch.float32)
    fake = torch.as_tensor(np.asarray(fake), dtype=torch.float32)
    r_real, r_fake = _knn_radius(real, k), _knn_radius(fake, k)
    d = torch.cdist(fake, real)                                    # (N_fake, N_real)
    precision = (d <= r_real.unsqueeze(0)).any(1).float().mean().item()
    recall = (d.T <= r_fake.unsqueeze(0)).any(1).float().mean().item()
    return precision, recall
```

`torch.cdist` stores an $$N\times M$$ distance matrix, so with 50,000 against 50,000 samples you must compute it in blocks. The original paper uses VGG-16 features and 50,000 samples for each pile.

> **Pitfall**: the k-nearest-neighbor balls are very sensitive to outliers. Few points lie near an outlying real sample, so its ball is huge, and many bad generated samples fall inside it, which makes precision too high; likewise, outliers among the generated samples make recall too high (right panel of Figure 2). Density and coverage [[10]](#ref-10) are a correction aimed at exactly this.

### 7.3 The trade-off between quality and diversity

Many generative models have a knob that trades diversity for quality: the truncation trick of GANs (sampling only near the center of the latent distribution), the guidance strength of CFG in diffusion models (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)), and the sampling temperature of language models (see [the LLM basics post, Section 6.3](/deep-learning/llm-basics/#63-温度)). Turn it in one direction and precision rises while recall falls. FID is lowest somewhere in the middle, and FID alone can only find that point; to see the whole trade-off, plot the precision-recall curve.

## 8. Conditional generation: CLIP score

Besides producing good-looking images, a text-to-image model must produce images that **match the prompt**. FID looks only at the image distribution and cannot measure this. The common metric is CLIP score [[9]](#ref-9): feed the generated image and the prompt into the image encoder and the text encoder of CLIP respectively, and take the cosine similarity of the two vectors:

$$
\text{CLIP score}(I, T) = w \cdot \max\big(\cos(E_I(I), E_T(T)),\ 0\big)
$$

The CLIPScore paper uses $$w = 2.5$$; text-to-image papers more commonly use $$w = 100$$, averaged over a batch of images. It needs no reference images.

```python
# needs the CLIP weights to be downloaded; not run in this post
from torchmetrics.multimodal.clip_score import CLIPScore

metric = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16")
# images: (B, 3, H, W) uint8; prompts: a list of B strings
score = metric(images, prompts)        # returns the mean of 100 * cos
```

Text-to-image papers often plot "FID versus CLIP score" curves: the stronger the CFG guidance, the better the image-text agreement (CLIP score rises), but diversity drops and FID first falls and then rises, the same trade-off as in Section 7.3. A limitation of CLIP score: CLIP itself cannot count objects or tell spatial relations ("a cat on the left, a dog on the right"), so it cannot see such errors.

## 9. Experiments: FashionMNIST

### 9.1 Setup

- **Feature extractor**: a small CNN trained on the FashionMNIST training set for 2 epochs (88.9% test accuracy), using the 128-dimensional features and the 10-class softmax (Section 3).
- **Reference set**: 10,000 test images. Precision and recall use only 5000 of them (as many as the generated set).
- **"Generators"**: draw 5000 random images from the training set and degrade them as in the table below. The defect of each one is known in advance.

| Name | How it is built | Defect |
|---|---|---|
| real (train images) | 5000 training images, unprocessed | None (but an exact copy of the training set) |
| noise σ | Add Gaussian noise, σ = 0.05, 0.1, 0.2, 0.4 (pixel range 0–1) | Quality |
| blur σ | Gaussian blur, σ = 0.5, 1.0, 1.5, 2.0 pixels | Quality |
| 5 of 10 classes | Draw 5000 images from only the first 5 classes (T-shirt, trouser, pullover, dress, coat) | Missing modes |
| 50 distinct images | 50 training images, each repeated 100 times, with 0.01 noise added | Diversity (mode collapse) |

<figure><img src="/deep-learning/assets/metrics/sets.png" alt="Example images for each generated set" style="max-width:640px;width:100%"><figcaption>Example images from each "fake generator", one per row; the names are on the left.</figcaption></figure>

### 9.2 Results

| Generated set | FID ↓ | KID ↓ (raw, not multiplied by $$10^3$$) | IS ↑ | Precision ↑ | Recall ↑ |
|---|---|---|---|---|---|
| real (train images) | **0.28** | −0.07 | 7.23 | 0.879 | 0.879 |
| noise 0.05 | 3.84 | 2.61 | 6.93 | 0.870 | 0.779 |
| noise 0.1 | 17.9 | 9.54 | 6.39 | 0.704 | 0.408 |
| noise 0.2 | 78.4 | 37.9 | 4.70 | 0.558 | 0.036 |
| noise 0.4 | 250 | 209 | 2.40 | 0.586 | 0.000 |
| blur 0.5 | 21.1 | 21.1 | 6.60 | 0.899 | 0.518 |
| blur 1.0 | 148 | 93.3 | 4.59 | 0.607 | 0.014 |
| blur 1.5 | 260 | 128 | 3.11 | 0.200 | 0.000 |
| blur 2.0 | 339 | 145 | 2.39 | 0.090 | 0.000 |
| 5 of 10 classes | 261 | 81.3 | 3.92 | 0.889 | 0.555 |
| 50 distinct images | 22.1 | 6.25 | **7.12** | 0.897 | **0.000** |

The IS of the test set itself is 7.17 (the upper limit for 10 classes is 10). The KID values are much larger than in papers because the features here do not have the scale of Inception features; look only at relative sizes.

<figure><img src="/deep-learning/assets/metrics/precision_recall.png" alt="Precision and recall of each generated set" style="max-width:600px;width:100%"><figcaption>Recall (x axis) and precision (y axis) of each generated set; the values are those in the table above.</figcaption></figure>

A few observations:

1. **Even the "perfect generator" has precision and recall below 1**: 0.88. Training images and test images are different samples, and some fall outside the k-nearest-neighbor balls; this is an error of the estimation method itself. When comparing, look at relative values.
2. **Noise and blur: all metrics get worse, with roughly consistent monotonicity.** FID is sensitive even to very small degradations: noise with σ = 0.05 is almost invisible to the eye, yet FID already rises from 0.28 to 3.84. Recall drops faster than precision: the degraded images move to the edge of the real data manifold as a whole; some are still inside the real balls (precision is still acceptable), but their own balls do not cover most of the real data. Precision is not strictly monotonic (0.586 for noise 0.4 is slightly higher than 0.558 for noise 0.2); this is the outlier problem of k-nearest-neighbor balls (Section 7.2).
3. **5 of 10 classes: FID is very bad (261, about the same as blur 1.5), but precision is high (0.889) and recall is about half (0.555).** From FID alone you would think the image quality is poor; precision and recall show that the images themselves are fine and half of the classes are missing. IS also drops to 3.92 (the upper limit becomes 5).
4. **50 distinct images: IS is almost the same as for real data (7.12), FID is only moderate (22.1), and recall is 0.** Every class is present and every image is clear, so IS sees no problem; FID is about the same as blur 0.5 and equally cannot tell which problem it is; recall points straight at it: the diversity is gone.
5. **No metric can detect "copying the training set".** The first row is training images output directly: FID, KID, IS and recall are the best in the table, and precision (0.879) is only slightly below the highest value, 0.899.

### 9.3 The effect of sample size

Use the same "perfect generator" (training images) and vary the sample size $$N$$:

<figure><img src="/deep-learning/assets/metrics/sample_size.png" alt="FID and KID as a function of sample size" style="max-width:760px;width:100%"><figcaption>FID (left) and KID (right; error bars are the standard deviation over 20 subsets) of the same "perfect generator" (training images) at different sample sizes N. The x axis is logarithmic.</figcaption></figure>

| $$N$$ | 250 | 500 | 1000 | 2000 | 5000 | 10000 | 20000 |
|---|---|---|---|---|---|---|---|
| FID | 7.01 | 2.68 | 1.22 | 0.84 | 0.38 | 0.18 | 0.14 |
| KID (raw) | −0.43 | −0.64 | −0.31 | −0.02 | −0.05 | −0.05 | −0.08 |

- FID falls roughly as $$1/N$$ with $$N$$, consistent with Section 5.3: for $$N \le 10000$$, $$N \cdot \text{FID}$$ stays roughly between 1200 and 1900. At $$N = 20000$$, $$N \cdot \text{FID}$$ rises to 2800 and FID only drops from 0.18 to 0.14: the reference set is fixed at 10,000 test images, its own estimation error leaves FID a floor that does not fall with $$N$$, and once $$N$$ is as large as the reference set, this floor starts to dominate. At $$N = 250$$ the FID of the perfect generator (7.01) is higher than the FID of noise 0.05 at $$N = 5000$$ (3.84): FIDs cannot be compared across different sample sizes.
- KID is near 0 at every $$N$$, and the error bars (standard deviation over 20 subsets: about 0.5 for $$N \ge 500$$, about 1.4 for $$N = 250$$) all include 0. For $$N \ge 1000$$ the subset size is fixed at 1000, so the error bars no longer shrink. The feature dimension here is only 128; Inception's 2048-dimensional features need more samples to estimate the covariance well, which is where FID-50k comes from.

## 10. When reporting metrics in practice

- **Fix $$N$$.** Use 50,000 generated samples for FID, with reference statistics from the whole training set (or the set the paper specifies), and state which one.
- **Fix the preprocessing and weights.** Use the same library as the work you compare with (`pytorch-fid`, `torch-fidelity`, clean-fid); do not use torchvision's Inception yourself.
- **Run several random seeds** and report the mean and the spread; an FID difference below 1 is often not significant.
- **Besides FID, report at least one metric that separates quality from diversity** (precision and recall), and for conditional generation add a consistency metric such as CLIP score.
- **Look at samples.** Metrics are an aid; in the end you must look at the images and, when needed, run human evaluation. Check nearest neighbors to rule out copying the training set.

Other common metrics:

| Metric | Used for | How it works |
|---|---|---|
| FVD | Video generation | The same formula as FID, with features from an I3D video classification network |
| LPIPS | Reconstruction, editing, diversity | Distance between two images in VGG/AlexNet features, close to perceptual similarity |
| FD-DINOv2 | Image generation | The same formula as FID, with DINOv2 features [[11]](#ref-11) |
| Human evaluation / arena | Text-to-image, text-to-video | People compare pairs, and models are ranked with methods such as Elo |

## 11. Summary

| Metric | What it measures | Strengths | Main problems |
|---|---|---|---|
| IS | Clear class per image + even classes overall | No real data needed | Ignores real data; cannot see diversity within a class; only suits data with classes |
| FID | Squared 2-Wasserstein distance between two Gaussians | Reflects both quality and diversity; the most widely used | Biased and varies with $$N$$; sensitive to preprocessing; one number cannot show where the problem is |
| KID | MMD² with a polynomial kernel (unbiased) | Usable with few samples | High variance; needs averaging over subsets |
| Precision / recall | Fraction of generated samples on the real manifold / real samples on the generated manifold | Separates quality from diversity | k-NN is sensitive to outliers; needs a distance matrix |
| CLIP score | CLIP cosine similarity between image and prompt | Measures whether the condition is followed | Limited by CLIP itself (counting, spatial relations) |

All these metrics compare two piles of samples in the feature space of a pretrained network: differences the network cannot see are invisible to the metric, and no metric can detect a generator that copies the training set.

## 12. Self-check

1. Why not compare the distributions of generated and real images directly in pixel space?
2. What is the maximum of IS, and under what conditions is it reached?
3. A generator produces only one image per class (repeated many times). What happens to its IS, FID and recall?
4. Write the FID of the 1D Gaussians $$\mathcal N(\mu_1,\sigma_1^2)$$ and $$\mathcal N(\mu_2,\sigma_2^2)$$. What kind of generator does $$\sigma_2 \to 0$$ correspond to?
5. Why is FID too large when the sample size is finite? Two papers report FID with 10,000 and 50,000 samples respectively; can they be compared directly?
6. Why is the KID estimator unbiased? Why can it be negative?
7. Which failures in Figure 1 correspond to precision and to recall?
8. Why are the k-nearest-neighbor versions of precision and recall sensitive to outliers?
9. If you raise the CFG guidance strength from 1 to 10, roughly how do FID, precision, recall and CLIP score change?
10. In the experiments, "5 of 10 classes" has about the same FID as blur 1.5. How do their problems differ, and which metric tells us?
11. Why does no metric in Section 9 detect "copying the training set"? How should you check for it?
12. If you compute FID with Inception features in a new domain (say, medical images), what problems might arise?

<details markdown="1">
<summary>Answers</summary>

1. Pixel distance is very sensitive to changes the eye does not care about, such as shifts and slight deformations, and surprisingly insensitive to semantic changes; in the high-dimensional pixel space the samples are also too sparse to estimate statistics accurately. The features of a pretrained network are closer to semantics and have lower dimension.
2. The maximum is the number of classes $$C$$. Two things must hold at once: every image's $$p(y\mid x)$$ is one-hot (conditional entropy 0), and the average $$p(y)$$ over all images is uniform (entropy $$\log C$$).
3. IS is close to the maximum: every image has a clear class, and all classes have the same count. FID gets worse (the covariance is too small), but only moderately, about like slight blur (the 50 images in Section 9: 22.1). Recall is close to 0: the balls of the generated samples are almost zero (repeated points are at distance 0), so they cover none of the real data.
4. $$(\mu_1-\mu_2)^2 + (\sigma_1-\sigma_2)^2$$. $$\sigma_2 \to 0$$ is a generator that produces only a single value (complete mode collapse), and FID tends to $$(\mu_1-\mu_2)^2 + \sigma_1^2$$.
5. The covariance estimated from $$N$$ samples has random error, which makes the $$\operatorname{Tr}(\Sigma_g\Sigma_r)^{1/2}$$ term systematically too small and FID systematically too large, with a bias roughly proportional to $$1/N$$. FIDs from 10,000 and 50,000 samples cannot be compared directly, because the bias terms differ.
6. Every term of the estimator is an unbiased estimate of the corresponding expectation: the within-pile terms drop the diagonal $$i = i'$$ and use only pairs of different samples. When the two distributions are the same the expectation is 0, and with finite samples the estimate fluctuates around 0, so it can be negative.
7. Low precision corresponds to ② (samples do not look real). Low recall corresponds to ③ (insufficient diversity) and ④ (missing modes).
8. Near an outlier there are few points of the same pile, so the distance to the $$k$$-th nearest neighbor is large and its ball is large, "swallowing" many points that should not count as covered. Outliers in the real data make precision too high, and outliers in the generated data make recall too high.
9. Precision rises and recall falls; CLIP score rises (better image-text agreement); FID usually falls first and then rises, with the minimum at a moderate guidance strength.
10. Every image in "5 of 10 classes" is a real image, and the problem is that half of the classes are missing: precision is very high at 0.889 and recall is about half at 0.555. In blur 1.5 every image is blurred: precision is 0.200 and recall is 0. FID cannot tell these two cases apart; precision and recall can.
11. These metrics only compare whether "the generated distribution and the real distribution look alike", and the training set is a sample of the real distribution, so copying it naturally looks the most alike. Find the nearest neighbor of each generated image in the training set (in feature space or pixel space) and check whether they are almost identical.
12. Inception is trained on ImageNet natural images. The details that matter in medical images (the shape and texture of a lesion) may not register with it, while the ImageNet class features it cares about are meaningless here. FID may disagree with human judgment. You can switch to a feature extractor trained in that domain (as this post does) or to general self-supervised features.

</details>

## 13. Key takeaways

- Generative models have no ground truth, so we can only compare two piles of samples; quality and diversity are two different dimensions.
- All common metrics compare in the feature space of a pretrained network (usually Inception-v3), so a metric's power is limited by that network.
- IS looks only at generated samples: a clear class per image and even classes overall; it cannot see diversity within a class and ignores the real data.
- FID treats each pile of features as a Gaussian and computes the squared 2-Wasserstein distance; it is biased and varies roughly as $$1/N$$ with the sample size, so $$N$$ (usually 50,000), preprocessing and weights must be fixed for comparisons.
- KID uses MMD² with a polynomial kernel; it is unbiased and suits the few-sample case.
- Precision and recall separate quality from diversity with k-nearest-neighbor balls; they can distinguish problems FID cannot (missing modes, mode collapse, poor quality).
- For text-to-image, add CLIP score for image-text agreement; guidance strength, truncation and temperature all trade quality against diversity.
- No metric can detect copying the training set; in the end, look at samples and check nearest neighbors.
